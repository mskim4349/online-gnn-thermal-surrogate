"""BSMS dataset: extends single-step dataset with multi-scale graph + elements.

Returns torch_geometric Data objects carrying:
    x          : (N, 3)   node features [T_norm, is_boundary, hf_norm]
    edge_index : (2, E)   level-0 (finest) edges (parity with PYG)
    pos        : (N, pos_dim)        raw node coords (for BSMS fiber)
    pos_norm   : (N, pos_dim)        z-score normalized coords (unused by BSMS, kept for API)
    T_curr     : (N, 1)              raw T[t] (for fiber dT and WFL)
    T_next     : (N, 1)              raw T[t+1] (for WFL ground truth)
    hf_next    : (N, 1)              raw heat_flux[t+1] (for WFL source term)
    y          : (N, 1)              dT target normalized (data loss)
    dt         : (1,)                 timestep
    ms_edges   : list of (D+1) edge_index tensors
    ms_ids     : list of (D)   pool-index tensors
    elements   : (Ne, 3)              triangle node connectivity (for WFL)
    sim_idx    : (1,)                 for sim-cached WFL operator lookup
"""
import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from dataset import compute_norm_stats, save_norm_stats, load_norm_stats
from bsms_graph import build_multi_scale


# --------------------------------------------------------------------
class SimStaticBSMS:
    """Per-sim static graph data: edges, normalized coords, is_boundary,
    multi-scale graph, elements (for WFL), and the raw coords (also for WFL)."""
    def __init__(self, sim_grp, stats, dim=2, num_pooling_layers=2):
        coords = sim_grp['mesh/node_coords'][:].astype(np.float32)   # (N, 3)
        ei = sim_grp['mesh/edge_index'][:].astype(np.int64)           # (2, E)
        n_nodes = coords.shape[0]

        # is_boundary
        is_b = np.zeros(n_nodes, dtype=np.float32)
        if 'mesh/boundary_nodes' in sim_grp:
            bn = sim_grp['mesh/boundary_nodes'][:]
            if len(bn) > 0:
                is_b[bn] = 1.0

        # Triangle connectivity (for WFL)
        elements = sim_grp['mesh/elements'][:].astype(np.int64)       # (Ne, 3)

        # Multi-scale graph. Wrap in try/except so the offending sim is
        # named explicitly instead of failing later inside a CUDA kernel.
        try:
            ms_edges, ms_ids = build_multi_scale(coords, ei, num_pooling_layers)
        except Exception as e:
            sim_name = sim_grp.name.split('/')[-1] if hasattr(sim_grp, 'name') else '?'
            raise RuntimeError(
                f'[dataset_bsms] {sim_name}: build_multi_scale failed '
                f'(N={n_nodes}, E={ei.shape[1]}, dim={dim}, levels={num_pooling_layers}): {e}'
            ) from e

        self.coords_raw = torch.from_numpy(coords[:, :dim])           # (N, dim) raw
        self.is_boundary = torch.from_numpy(is_b)                     # (N,)
        self.edge_index = torch.from_numpy(ei)                        # (2, E) finest
        self.ms_edges = ms_edges                                      # list len D+1
        self.ms_ids = ms_ids                                          # list len D
        self.elements = torch.from_numpy(elements)                    # (Ne, 3)
        self.coords_np = coords                                       # for WFL constructor
        self.elements_np = elements                                   # for WFL constructor
        self.n_nodes = n_nodes
        self.dim = dim


# --------------------------------------------------------------------
class SingleStepDatasetBSMS(Dataset):
    """Single-step (sim, t, t+1) dataset for BSMS training."""
    def __init__(self, h5_path, stats, dim=2, num_pooling_layers=2,
                 sim_keys=None, sim_idx_offset=0):
        self.h5_path = h5_path
        self.stats = stats
        self.dim = dim
        self.num_pooling_layers = num_pooling_layers
        self.sim_idx_offset = sim_idx_offset

        f = h5py.File(h5_path, 'r')
        if sim_keys is None:
            sim_keys = sorted(k for k in f.keys() if k.startswith('simulation_'))
        self.sim_keys = sim_keys

        self.statics = {}
        self.T_data = {}
        self.hf_data = {}
        self.dt_data = {}
        self.index = []
        for local_i, sk in enumerate(sim_keys):
            s = f[sk]
            self.statics[sk] = SimStaticBSMS(s, stats, dim=dim,
                                             num_pooling_layers=num_pooling_layers)
            T = s['outputs/temperature'][:].astype(np.float32)              # (TS, N)
            hf = s['outputs/heat_source'][:].astype(np.float32)             # (TS, N)
            dt = s['time/dt_array'][:].astype(np.float32)                   # (TS-1,)
            self.T_data[sk] = T
            self.hf_data[sk] = hf
            self.dt_data[sk] = dt
            sim_idx = sim_idx_offset + local_i
            for t in range(T.shape[0] - 1):
                self.index.append((sk, t, sim_idx))
        f.close()

        self._Tm = float(stats['T']['mean']);   self._Ts = float(stats['T']['std'])
        self._dTm = float(stats['dT']['mean']); self._dTs = float(stats['dT']['std'])
        self._hfm = float(stats['heat_flux']['mean']); self._hfs = float(stats['heat_flux']['std'])

        n_total = len(self.index)
        n_nodes = sum(v.n_nodes for v in self.statics.values()) // len(self.statics)
        n_elem = sum(v.elements.shape[0] for v in self.statics.values()) // len(self.statics)
        print(f"[dataset_bsms] {h5_path}: {len(sim_keys)} sims, "
              f"{n_total} samples, ~{n_nodes} nodes, ~{n_elem} tris, "
              f"dim={dim}, levels={num_pooling_layers}")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        sk, t, sim_idx = self.index[idx]
        st = self.statics[sk]
        T = self.T_data[sk]
        hf = self.hf_data[sk]
        dt_arr = self.dt_data[sk]

        T_t = T[t]
        T_next = T[t + 1]
        hf_next = hf[t + 1]
        dt = float(dt_arr[t])

        T_t_norm = ((T_t - self._Tm) / self._Ts).astype(np.float32)
        hf_next_norm = ((hf_next - self._hfm) / self._hfs).astype(np.float32)
        dT_target_norm = ((T_next - T_t - self._dTm) / self._dTs).astype(np.float32)

        x = torch.stack([
            torch.from_numpy(T_t_norm),
            st.is_boundary,
            torch.from_numpy(hf_next_norm),
        ], dim=1)                                                # (N, 3)

        T_curr_raw = torch.from_numpy(T_t).reshape(-1, 1)        # (N, 1) physical
        T_next_raw = torch.from_numpy(T_next).reshape(-1, 1)     # (N, 1) physical
        hf_next_raw = torch.from_numpy(hf_next).reshape(-1, 1)   # (N, 1) physical

        data = Data(
            x=x,
            edge_index=st.edge_index,
            pos=st.coords_raw,                  # raw coords for BSMS fiber
            T_curr=T_curr_raw,
            T_next=T_next_raw,
            hf_next=hf_next_raw,
            y=torch.from_numpy(dT_target_norm).reshape(-1, 1),
            dt=torch.tensor([dt], dtype=torch.float32),
            sim_idx=torch.tensor([sim_idx], dtype=torch.long),
        )
        # ms_edges / ms_ids: stored as python lists (PyG Batch.from_data_list
        # cannot collate variable-shape tensor lists, so we always use bs=1
        # in this trainer)
        data.ms_edges = st.ms_edges
        data.ms_ids = st.ms_ids
        data.elements = st.elements
        return data
