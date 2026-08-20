"""HDF5 + XDMF writer for time-series field visualization in ParaView.

Layout (matches the 2D reference implementation, proven ParaView-compatible):
  H5:  /Mesh/Coordinates  (N, 3) float
       /Mesh/Topology     (Ne, K) int
       /Step_NNNN/<field> (N,)    float    -- one dataset per (step, field)
  XDMF: one <Grid> per step, plain <DataItem Format="HDF"> references
        (no HyperSlab -- much friendlier to ParaView/Visit).

Two file types, kept separate for storage efficiency:
  - "GT" h5/xdmf: heat_source, T_gt, dT_gt   (one per sim, model-independent)
  - "Pred" h5/xdmf: T_pred, dT_pred          (per model x sim)
                    pred xdmf references GT h5 (relative path) so ParaView
                    shows GT + pred attributes together when opening pred xdmf.
"""
import os
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np


def _ensure_3d_coords(coords: np.ndarray) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float32)
    if coords.shape[1] == 3:
        return coords
    if coords.shape[1] == 2:
        out = np.zeros((coords.shape[0], 3), dtype=np.float32)
        out[:, :2] = coords
        return out
    raise ValueError(f'coords must have 2 or 3 columns, got {coords.shape}')


def write_h5(h5_path: str,
             coords: np.ndarray,
             elements: np.ndarray,
             fields: Dict[str, np.ndarray],
             dt_array: Optional[np.ndarray] = None) -> None:
    """Write mesh + per-step field datasets.

    Args:
        h5_path:   target path
        coords:    (N, 2) or (N, 3) node coordinates
        elements:  (Ne, K) int connectivity
        fields:    dict name -> array of shape (T, N) [time-varying]
        dt_array:  optional (T-1,) timestep array, written to /time/dt
    """
    coords3 = _ensure_3d_coords(coords)
    elems = np.asarray(elements, dtype=np.int64)

    # Determine number of timesteps from any (T, N) field
    n_ts = None
    for arr in fields.values():
        a = np.asarray(arr)
        if a.ndim == 2:
            n_ts = a.shape[0]
            break
    if n_ts is None:
        raise ValueError('no time-varying field provided')

    with h5py.File(h5_path, 'w') as f:
        mg = f.create_group('Mesh')
        mg.create_dataset('Coordinates', data=coords3, compression='gzip')
        mg.create_dataset('Topology',    data=elems,   compression='gzip')

        for t in range(n_ts):
            sg = f.create_group(f'Step_{t:04d}')
            for name, arr in fields.items():
                a = np.asarray(arr, dtype=np.float32)
                sg.create_dataset(name, data=a[t], compression='gzip')

        if dt_array is not None:
            tg = f.create_group('time')
            tg.create_dataset('dt', data=np.asarray(dt_array, dtype=np.float32))


def _topology_type(n_per_elem: int) -> str:
    if n_per_elem == 3: return 'Triangle'
    if n_per_elem == 4: return 'Tetrahedron'
    raise ValueError(f'unsupported element type: {n_per_elem} nodes/elem')


def write_xdmf(xdmf_path: str,
               h5_path: str,
               n_ts: int,
               n_nodes: int,
               n_elements: int,
               n_per_elem: int,
               own_fields: List[Tuple[str, str]],
               ext_fields: Optional[List[Tuple[str, str, str]]] = None,
               times: Optional[np.ndarray] = None) -> None:
    """Write a Collection/Temporal XDMF that references per-step datasets.

    Args:
        own_fields:  list of (xdmf_attr_name, h5_dataset_name).
                     The dataset is read from `<h5_rel>:/Step_NNNN/<dset>`.
        ext_fields:  list of (xdmf_attr_name, ext_h5_relpath, dset_basename).
                     Read from `<ext_h5_relpath>:/Step_NNNN/<dset_basename>`.
        times:       optional (n_ts,) physical time values. None => [0..n_ts-1].
    """
    topo = _topology_type(n_per_elem)
    h5_rel = os.path.relpath(h5_path, os.path.dirname(os.path.abspath(xdmf_path)))
    h5_rel = h5_rel.replace(os.sep, '/')

    if times is None:
        times = np.arange(n_ts, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)

    L = ['<?xml version="1.0" encoding="UTF-8"?>',
         '<!DOCTYPE Xdmf SYSTEM "Xdmf.dtd" []>',
         '<Xdmf Version="3.0">',
         '  <Domain>',
         '    <Grid Name="TimeSeries" GridType="Collection" CollectionType="Temporal">']

    for t in range(n_ts):
        step = f'Step_{t:04d}'
        L.append(f'      <Grid Name="mesh_t{t:04d}">')
        L.append(f'        <Time Value="{float(times[t]):.6g}"/>')
        L.append(f'        <Topology TopologyType="{topo}" NumberOfElements="{n_elements}">')
        L.append(f'          <DataItem Format="HDF" Dimensions="{n_elements} {n_per_elem}" '
                 f'DataType="Int">{h5_rel}:/Mesh/Topology</DataItem>')
        L.append(f'        </Topology>')
        L.append(f'        <Geometry GeometryType="XYZ">')
        L.append(f'          <DataItem Format="HDF" Dimensions="{n_nodes} 3" '
                 f'DataType="Float" Precision="4">{h5_rel}:/Mesh/Coordinates</DataItem>')
        L.append(f'        </Geometry>')
        for fname, dset in own_fields:
            L.append(f'        <Attribute Name="{fname}" AttributeType="Scalar" Center="Node">')
            L.append(f'          <DataItem Format="HDF" Dimensions="{n_nodes}" '
                     f'DataType="Float" Precision="4">{h5_rel}:/{step}/{dset}</DataItem>')
            L.append(f'        </Attribute>')
        for fname, ext_relpath, dset in (ext_fields or []):
            L.append(f'        <Attribute Name="{fname}" AttributeType="Scalar" Center="Node">')
            L.append(f'          <DataItem Format="HDF" Dimensions="{n_nodes}" '
                     f'DataType="Float" Precision="4">{ext_relpath}:/{step}/{dset}</DataItem>')
            L.append(f'        </Attribute>')
        L.append(f'      </Grid>')

    L.append('    </Grid>')
    L.append('  </Domain>')
    L.append('</Xdmf>')

    with open(xdmf_path, 'w') as f:
        f.write('\n'.join(L))
