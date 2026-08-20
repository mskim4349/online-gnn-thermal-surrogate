"""Normalization statistics for the HDF5 datasets.

compute_norm_stats() walks every simulation in a training file and computes
z-score statistics for T, dT and the nodal heat flux; save/load round-trips
them as JSON (norm_params.json next to each checkpoint).
"""
import os
import json
import h5py
import numpy as np
import torch


# --------------------------------------------------------------------
# Stage 1: collect samples & compute normalization statistics
# --------------------------------------------------------------------

def _list_sim_keys(h5_path):
    with h5py.File(h5_path, 'r') as f:
        return sorted(k for k in f.keys() if k.startswith('simulation_'))


def compute_norm_stats(train_h5):
    """Pass 1 over the dataset to compute z-score statistics."""
    sim_keys = _list_sim_keys(train_h5)
    print(f"[norm] computing stats from {len(sim_keys)} sims in {train_h5}")

    T_sum = T_sq = 0.0
    dT_sum = dT_sq = 0.0
    hf_sum = hf_sq = 0.0
    n_T = n_dT = n_hf = 0

    coord_sum = np.zeros(3, dtype=np.float64)
    coord_sq = np.zeros(3, dtype=np.float64)
    n_coord = 0

    edge_len_sum = edge_len_sq = 0.0
    edge_vec_sum = np.zeros(3, dtype=np.float64)
    edge_vec_sq = np.zeros(3, dtype=np.float64)
    n_edge = 0

    with h5py.File(train_h5, 'r') as f:
        for sk in sim_keys:
            s = f[sk]
            T = s['outputs/temperature'][:]              # (TS, N)
            hf = s['outputs/heat_source'][:]             # (TS, N)
            coords = s['mesh/node_coords'][:]            # (N, 3)
            ei = s['mesh/edge_index'][:]                 # (2, E)

            dT = T[1:] - T[:-1]                          # (TS-1, N)

            T_sum += T.sum();     T_sq += (T**2).sum();   n_T += T.size
            dT_sum += dT.sum();   dT_sq += (dT**2).sum(); n_dT += dT.size
            hf_sum += hf.sum();   hf_sq += (hf**2).sum(); n_hf += hf.size

            coord_sum += coords.sum(axis=0)
            coord_sq += (coords**2).sum(axis=0)
            n_coord += coords.shape[0]

            src, dst = ei[0], ei[1]
            ev = coords[dst] - coords[src]               # (E, 3)
            elen = np.linalg.norm(ev, axis=1)            # (E,)
            edge_vec_sum += ev.sum(axis=0)
            edge_vec_sq += (ev**2).sum(axis=0)
            edge_len_sum += elen.sum()
            edge_len_sq += (elen**2).sum()
            n_edge += elen.size

    def _stats(s, sq, n):
        m = s / n
        v = sq / n - m * m
        sd = np.sqrt(np.maximum(v, 0.0))
        return float(m), float(sd + 1e-8)

    def _stats_vec(sv, sqv, n):
        m = sv / n
        v = sqv / n - m * m
        sd = np.sqrt(np.maximum(v, 0.0))
        return m.astype(float).tolist(), (sd + 1e-8).astype(float).tolist()

    Tm, Ts = _stats(T_sum, T_sq, n_T)
    dTm, dTs = _stats(dT_sum, dT_sq, n_dT)
    hfm, hfs = _stats(hf_sum, hf_sq, n_hf)
    cm, cs = _stats_vec(coord_sum, coord_sq, n_coord)
    evm, evs = _stats_vec(edge_vec_sum, edge_vec_sq, n_edge)
    elm, els = _stats(edge_len_sum, edge_len_sq, n_edge)

    stats = {
        'T':           {'mean': Tm,  'std': Ts},
        'dT':          {'mean': dTm, 'std': dTs},
        'heat_flux':   {'mean': hfm, 'std': hfs},
        'coords':      {'mean': cm,  'std': cs},
        'edge_vec':    {'mean': evm, 'std': evs},
        'edge_length': {'mean': elm, 'std': els},
    }
    print(f"[norm] T: mean={Tm:.3f} std={Ts:.3f}")
    print(f"[norm] dT: mean={dTm:.4f} std={dTs:.4f}")
    print(f"[norm] heat_flux: mean={hfm:.5f} std={hfs:.5f}")
    return stats


def save_norm_stats(stats, path):
    with open(path, 'w') as f:
        json.dump(stats, f, indent=2)


def load_norm_stats(path):
    with open(path) as f:
        return json.load(f)
