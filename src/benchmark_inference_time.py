"""Inference-time benchmark for the BSMS-GNN surrogate on a validation H5.

For each simulation in --data_path the script runs the full autoregressive
rollout (no GT comparison -- pure forward pass timing). Each step's wall time
is recorded with torch.cuda.synchronize() bracketing so GPU async kernels are
fully accounted for. The first --warmup steps per sim are discarded.

Outputs (one of each per --output_dir):
  inference_times_raw.csv      : ckpt, sim, step, n_nodes, time_ms
  inference_times_summary.csv  : ckpt, sim, n_nodes, n_measured,
                                 mean_ms, std_ms, p50_ms, p95_ms, min_ms, max_ms

The model architecture is read from the checkpoint's 'args' dict.
"""
import argparse
import csv
import json
import os
import time

import h5py
import numpy as np
import torch
from tqdm import tqdm

torch.backends.cudnn.benchmark = True


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--norm_params', required=True)
    p.add_argument('--data_path', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--ckpt_label', default=None,
                   help='Short label written into CSV (default: ckpt dirname)')
    p.add_argument('--split', default='val',
                   help='Data split tag written into CSV '
                        '(e.g. val, x5, x10).')
    p.add_argument('--dim', type=int, default=2, choices=[2, 3])
    p.add_argument('--hidden_dim', type=int, default=128)
    p.add_argument('--num_mesh_levels', type=int, default=2)
    p.add_argument('--num_layers_bistride', type=int, default=2)
    p.add_argument('--num_layers_encoder', type=int, default=2)
    p.add_argument('--num_layers_decoder', type=int, default=2)
    p.add_argument('--activation', default='gelu',
                   choices=['gelu', 'relu', 'silu'])
    p.add_argument('--sim_indices', type=int, nargs='+', default=None)
    p.add_argument('--max_steps', type=int, default=None,
                   help='Cap rollout length per sim for time savings.')
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available()
                   else 'cpu')
    p.add_argument('--no_tf32', action='store_true',
                   help='Disable TF32 matmul (bit-exact fp32). Default: TF32 on.')
    p.add_argument('--cuda_graph', action='store_true',
                   help='bsms only: capture the per-step forward (normalize + '
                        'model + T update) as one manual CUDA graph per sim '
                        'and replay it. Removes per-kernel launch overhead '
                        '(the eager rollout is launch-bound on Windows WDDM). '
                        'Replay executes the exact recorded kernels -- '
                        'numerically identical to eager.')
    return p.parse_args()


def load_stats(path):
    with open(path, 'r') as f:
        return json.load(f)


def _sync(device):
    if device.startswith('cuda'):
        torch.cuda.synchronize()


def build_bsms(args, ckpt, device):
    """Delegate to inference_bsms.build_model_from_ckpt to keep the
    fiber/ln-affine handling logic in one place."""
    from inference_bsms import build_model_from_ckpt
    model = build_model_from_ckpt(args, ckpt, device)
    saved = ckpt.get('args', {}) if isinstance(ckpt, dict) else {}
    n_levels = int(saved.get('num_mesh_levels', args.num_mesh_levels))
    return model, n_levels


def time_bsms(args, model, stats, sim_grp, n_levels, device):
    from dataset_bsms import SimStaticBSMS
    st = SimStaticBSMS(sim_grp, stats, dim=args.dim,
                       num_pooling_layers=n_levels)
    edge_index = st.edge_index.to(device)
    pos = st.coords_raw.to(device)
    is_b = st.is_boundary.to(device)
    ms_edges = [e.to(device) for e in st.ms_edges]
    ms_ids = [i.to(device) for i in st.ms_ids]

    Tm = float(stats['T']['mean']);   Ts = float(stats['T']['std'])
    dTm = float(stats['dT']['mean']); dTs = float(stats['dT']['std'])
    hfm = float(stats['heat_flux']['mean'])
    hfs = float(stats['heat_flux']['std'])

    T_all = sim_grp['outputs/temperature'][:].astype(np.float32)
    hf_all = sim_grp['outputs/heat_source'][:].astype(np.float32)
    n_steps = T_all.shape[0] - 1
    if args.max_steps is not None:
        n_steps = min(n_steps, args.max_steps)

    T_current = torch.from_numpy(T_all[0]).to(device)
    times_ms = []
    pbar = tqdm(range(n_steps), desc='bsms', leave=False, ncols=80)
    with torch.no_grad():
        for t in pbar:
            hf_next = torch.from_numpy(
                ((hf_all[t + 1] - hfm) / hfs).astype(np.float32)).to(device)
            _sync(device)
            t0 = time.perf_counter()
            T_norm = (T_current - Tm) / Ts
            x = torch.stack([T_norm, is_b, hf_next], dim=1)
            T_in = T_current.unsqueeze(-1)
            pred_norm = model(x, edge_index, pos, T_in, ms_edges, ms_ids)
            dT_pred = pred_norm * dTs + dTm
            T_current = (T_current + dT_pred).clamp(min=15.0, max=4000.0)
            _sync(device)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)
    return times_ms, int(T_all.shape[1])


def time_bsms_graph(args, model, stats, sim_grp, n_levels, device, pool):
    """--cuda_graph: per-sim manual CUDA-graph rollout. Same measurement
    semantics as time_bsms (hf upload OUTSIDE the timed bracket; the timed
    bracket covers normalize + model fwd + T update). First 3 steps run
    eagerly (warmup; discarded anyway by --warmup >= 10), step 3 additionally
    records the graph, steps 4+ replay it.
    """
    from dataset_bsms import SimStaticBSMS
    st = SimStaticBSMS(sim_grp, stats, dim=args.dim,
                       num_pooling_layers=n_levels)
    edge_index = st.edge_index.to(device)
    pos = st.coords_raw.to(device)
    is_b = st.is_boundary.to(device)
    ms_edges = [e.to(device) for e in st.ms_edges]
    ms_ids = [i.to(device) for i in st.ms_ids]

    Tm = float(stats['T']['mean']);   Ts = float(stats['T']['std'])
    dTm = float(stats['dT']['mean']); dTs = float(stats['dT']['std'])
    hfm = float(stats['heat_flux']['mean'])
    hfs = float(stats['heat_flux']['std'])

    T_all = sim_grp['outputs/temperature'][:].astype(np.float32)
    hf_all = sim_grp['outputs/heat_source'][:].astype(np.float32)
    n_steps = T_all.shape[0] - 1
    if args.max_steps is not None:
        n_steps = min(n_steps, args.max_steps)

    T_cur_s = torch.from_numpy(T_all[0]).to(device)   # static state
    hf_s = torch.zeros_like(T_cur_s)                  # static input

    def _body():
        T_norm = (T_cur_s - Tm) / Ts
        x = torch.stack([T_norm, is_b, hf_s], dim=1)
        T_in = T_cur_s.unsqueeze(-1)
        pred_norm = model(x, edge_index, pos, T_in, ms_edges, ms_ids)
        dT_pred = pred_norm * dTs + dTm
        T_cur_s.copy_((T_cur_s + dT_pred).clamp(min=15.0, max=4000.0))

    gph = None
    times_ms = []
    pbar = tqdm(range(n_steps), desc='bsms-graph', leave=False, ncols=80)
    with torch.no_grad():
        for t in pbar:
            hf_s.copy_(torch.from_numpy(
                ((hf_all[t + 1] - hfm) / hfs).astype(np.float32)))
            if gph is None and t < 3:
                _sync(device)
                t0 = time.perf_counter()
                _body()
                _sync(device)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            elif gph is None:
                # final warmup on a side stream (executes step t), then record
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                _sync(device)
                t0 = time.perf_counter()
                with torch.cuda.stream(side):
                    _body()
                torch.cuda.current_stream().wait_stream(side)
                _sync(device)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
                gph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gph):   # private pool: only one graph
                    _body()                   # is alive at a time (per sim)
            else:
                _sync(device)
                t0 = time.perf_counter()
                gph.replay()
                _sync(device)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
    return times_ms, int(T_all.shape[1])


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = args.device
    if device.startswith('cuda') and not args.no_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    stats = load_stats(args.norm_params)
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)

    model, n_levels = build_bsms(args, ck, device)
    model.load_state_dict(ck['model'])
    model.to(device).eval()

    label = args.ckpt_label or os.path.basename(
        os.path.dirname(os.path.abspath(args.checkpoint)))

    raw_path = os.path.join(args.output_dir, 'inference_times_raw.csv')
    sum_path = os.path.join(args.output_dir, 'inference_times_summary.csv')
    raw_new = not os.path.exists(raw_path)
    sum_new = not os.path.exists(sum_path)

    with h5py.File(args.data_path, 'r') as f, \
            open(raw_path, 'a', newline='') as f_raw, \
            open(sum_path, 'a', newline='') as f_sum:
        w_raw = csv.writer(f_raw)
        w_sum = csv.writer(f_sum)
        if raw_new:
            w_raw.writerow(['ckpt', 'split', 'sim', 'step',
                            'n_nodes', 'time_ms'])
        if sum_new:
            w_sum.writerow(['ckpt', 'split', 'sim', 'n_nodes',
                            'n_measured', 'mean_ms', 'std_ms',
                            'p50_ms', 'p95_ms', 'min_ms', 'max_ms'])

        sims = sorted([k for k in f.keys() if k.startswith('simulation_')])
        if args.sim_indices is not None:
            sims = [f'simulation_{i:04d}' for i in args.sim_indices
                    if f'simulation_{i:04d}' in sims]

        graph_pool = None   # per-sim private pools: a shared pool cannot be
        # captured into after its earlier graph object is freed at sim end

        for sk in sims:
            sim_grp = f[sk]
            sim_idx = int(sk.split('_')[1])
            if args.cuda_graph:
                times_ms, n_nodes = time_bsms_graph(
                    args, model, stats, sim_grp, n_levels, device, graph_pool)
            else:
                times_ms, n_nodes = time_bsms(
                    args, model, stats, sim_grp, n_levels, device)
            arr = np.array(times_ms[args.warmup:], dtype=np.float64)
            if arr.size == 0:
                print(f'[skip] {sk}: only {len(times_ms)} steps, '
                      f'warmup={args.warmup}')
                continue
            for step_idx, t_ms in enumerate(times_ms[args.warmup:],
                                            start=args.warmup):
                w_raw.writerow([label, args.split,
                                sim_idx, step_idx,
                                n_nodes, f'{t_ms:.4f}'])
            w_sum.writerow([
                label, args.split, sim_idx, n_nodes, arr.size,
                f'{arr.mean():.4f}', f'{arr.std(ddof=1):.4f}',
                f'{np.percentile(arr, 50):.4f}',
                f'{np.percentile(arr, 95):.4f}',
                f'{arr.min():.4f}', f'{arr.max():.4f}',
            ])
            print(f'{sk}: n_nodes={n_nodes:5d}  '
                  f'mean={arr.mean():.3f} ms  '
                  f'std={arr.std(ddof=1):.3f}  '
                  f'p50={np.percentile(arr, 50):.3f}  '
                  f'n_measured={arr.size}')

    print(f'wrote raw     -> {raw_path}')
    print(f'wrote summary -> {sum_path}')


if __name__ == '__main__':
    main()
