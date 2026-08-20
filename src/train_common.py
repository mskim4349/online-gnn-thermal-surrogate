"""Helpers shared by the single-step and rollout trainers.

Contains the LR schedule (plain and CUDA-graph-safe), the autoregressive
rollout validation loop, and the optional BSMS-fiber statistics precompute.
"""
import math

import h5py
import numpy as np
import torch
from tqdm import tqdm

from dataset_bsms import SimStaticBSMS


def cosine_then_const_factor(step, t_max_steps, lr_min_ratio):
    """Cosine decay from 1.0 to lr_min_ratio over t_max_steps, then constant."""
    if step >= t_max_steps:
        return lr_min_ratio
    frac = step / max(t_max_steps, 1)
    return lr_min_ratio + (1.0 - lr_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * frac))


class GraphLR:
    """LambdaLR replacement for CUDA-graph training.

    LambdaLR REPLACES param_group['lr'] with a new object every step, which
    breaks a captured graph (it keeps reading the tensor captured at record
    time). This controller instead fills a persistent 0-dim GPU lr tensor
    in-place with base_lr * cosine_then_const_factor(n) -- the exact same lr
    value sequence LambdaLR would produce.
    """

    def __init__(self, lr_buf, base_lr, t_max_steps, lr_min_ratio):
        self.lr_buf = lr_buf
        self.base_lr = base_lr
        self.t_max_steps = t_max_steps
        self.lr_min_ratio = lr_min_ratio
        self.n = 0
        self.lr_buf.fill_(base_lr * cosine_then_const_factor(
            0, t_max_steps, lr_min_ratio))

    def step(self):
        self.n += 1
        self.lr_buf.fill_(self.base_lr * cosine_then_const_factor(
            self.n, self.t_max_steps, self.lr_min_ratio))

    def state_dict(self):
        return {'n': self.n}

    def load_state_dict(self, sd):
        # accepts its own {'n': ...} or a LambdaLR state {'last_epoch': ...}
        # (cross-resume from a non-graph checkpoint)
        self.n = int(sd.get('n', sd.get('last_epoch', 0)))
        self.lr_buf.fill_(self.base_lr * cosine_then_const_factor(
            self.n, self.t_max_steps, self.lr_min_ratio))


# --------------------------------------------------------------------
@torch.no_grad()
def rollout_validate(model, val_h5_path, stats, device, dim=2,
                     num_pooling_layers=2, desc='val rollout'):
    """Autoregressive rollout MSE in physical T units (°C^2)."""
    model.eval()
    Tm = float(stats['T']['mean']);   Ts = float(stats['T']['std'])
    dTm = float(stats['dT']['mean']); dTs = float(stats['dT']['std'])
    hfm = float(stats['heat_flux']['mean']); hfs = float(stats['heat_flux']['std'])

    per_sim = []
    with h5py.File(val_h5_path, 'r') as f:
        sim_keys = sorted(k for k in f.keys() if k.startswith('simulation_'))
        pbar = tqdm(sim_keys, desc=desc, leave=False, ncols=100)
        for sk in pbar:
            s = f[sk]
            st = SimStaticBSMS(s, stats, dim=dim, num_pooling_layers=num_pooling_layers)
            ms_edges = [e.to(device) for e in st.ms_edges]
            ms_ids = [i.to(device) for i in st.ms_ids]
            edge_index = st.edge_index.to(device)
            pos = st.coords_raw.to(device)
            is_b = st.is_boundary.to(device)

            T_all = s['outputs/temperature'][:].astype(np.float32)              # (TS, N)
            hf_all = s['outputs/heat_source'][:].astype(np.float32)             # (TS, N)
            n_steps = T_all.shape[0] - 1

            T_current = torch.from_numpy(T_all[0]).to(device)                   # (N,) physical
            mse_accum = 0.0
            for t in range(n_steps):
                T_norm = (T_current - Tm) / Ts
                hf_next_norm = torch.from_numpy(
                    ((hf_all[t + 1] - hfm) / hfs).astype(np.float32)).to(device)
                x = torch.stack([T_norm, is_b, hf_next_norm], dim=1)
                T_in = T_current.unsqueeze(-1)                                  # (N, 1)

                pred_norm = model(x, edge_index, pos, T_in, ms_edges, ms_ids)   # (N,)
                dT_pred = pred_norm * dTs + dTm                                 # physical
                T_current = (T_current + dT_pred).clamp(min=15.0, max=4000.0)

                T_gt = torch.from_numpy(T_all[t + 1]).to(device)
                mse_accum += float(torch.mean((T_current - T_gt) ** 2).item())

                # Live update inside long sims (every 50 steps)
                if (t + 1) % 50 == 0:
                    avg_so_far = (np.mean(per_sim) if per_sim else float('nan'))
                    pbar.set_postfix({
                        'sim_mse': f'{mse_accum/(t+1):.2f}',
                        'avg': f'{avg_so_far:.2f}',
                    })

            sim_mse = mse_accum / max(n_steps, 1)
            per_sim.append(sim_mse)
            pbar.set_postfix({
                'last_sim': f'{sim_mse:.2f}',
                'avg': f'{np.mean(per_sim):.2f}',
            })

    return float(np.mean(per_sim)) if per_sim else float('nan')


# --------------------------------------------------------------------
def precompute_fiber_stats(statics, sim_keys, num_levels, device):
    """Aggregate dx, dy, dist values over ALL levels and ALL train sims into
    one global pool, then compute single stats. Same stats applied to every
    GMP block (level-agnostic global normalization).

    Pos at each level is obtained by deterministically simulating BSMS pos
    propagation (WeightedEdgeConv + pool by ms_ids); no model involvement.

    Returns: list of dict, length num_levels+1 -- but every entry is the SAME
    global stats (replicated for API compatibility with BSGMPProcessor which
    expects per-level dict).
    """
    from model_bsms import WeightedEdgeConv
    edge_conv = WeightedEdgeConv()
    all_dx, all_dy, all_dist = [], [], []

    for sk in sim_keys:
        st = statics[sk]
        pos = st['pos'].clone().to(device)
        ms_edges = [e.to(device) for e in st['ms_edges']]   # safe whether CPU or GPU
        ms_ids = [i.to(device) for i in st['ms_ids']]
        w = pos.new_ones((pos.shape[0], 1))

        # Walk through every level (down + bottom), pool global
        for lvl in range(num_levels):
            src, dst = ms_edges[lvl][0], ms_edges[lvl][1]
            dxy = pos[dst] - pos[src]
            dist = torch.norm(dxy, dim=-1)
            all_dx.append(dxy[:, 0].detach().cpu())
            all_dy.append(dxy[:, 1].detach().cpu())
            all_dist.append(dist.detach().cpu())

            with torch.no_grad():
                ew, w = edge_conv.cal_ew(w, ms_edges[lvl])
                pos = edge_conv(pos, ms_edges[lvl], ew, aggregating=True)
                pos = pos[ms_ids[lvl]]
                w = w[ms_ids[lvl]]

        # Bottom level (= num_levels)
        src, dst = ms_edges[num_levels][0], ms_edges[num_levels][1]
        dxy = pos[dst] - pos[src]
        dist = torch.norm(dxy, dim=-1)
        all_dx.append(dxy[:, 0].detach().cpu())
        all_dy.append(dxy[:, 1].detach().cpu())
        all_dist.append(dist.detach().cpu())

    dx_all = torch.cat(all_dx)
    dy_all = torch.cat(all_dy)
    ds_all = torch.cat(all_dist)
    global_stats = {
        'xy_std':    [float(dx_all.std() + 1e-8), float(dy_all.std() + 1e-8)],
        'dist_mean': float(ds_all.mean()),
        'dist_std':  float(ds_all.std() + 1e-8),
    }
    # Replicate so BSGMPProcessor sees the same stats at every level
    return [global_stats] * (num_levels + 1)
