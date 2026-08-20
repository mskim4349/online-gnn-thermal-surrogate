"""BSMS-GNN autoregressive rollout inference.

Runs the trained BSMSNet surrogate over a full transient with multi-scale
graphs. Auto-detects fiber normalization options from the saved checkpoint args.

Usage:
    python inference_bsms.py \
        --checkpoint <path/to/best.pt> \
        --norm_params <path/to/norm_params.json> \
        --data_path <path/to/heat_2d_validation.h5> \
        --output_dir <path/to/inference_dir>
"""
import argparse
import json
import os

import h5py
import numpy as np
import torch
from tqdm import tqdm

from dataset_bsms import SimStaticBSMS
from model_bsms import BSMSNet
from xdmf_utils import write_h5, write_xdmf


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--norm_params', required=True)
    p.add_argument('--data_path', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--sim_indices', type=int, nargs='+', default=None)
    p.add_argument('--max_timesteps', type=int, default=None)

    # Override model/architecture if needed (defaults match training defaults)
    p.add_argument('--dim', type=int, default=2, choices=[2, 3])
    p.add_argument('--hidden_dim', type=int, default=128)
    p.add_argument('--num_mesh_levels', type=int, default=2)
    p.add_argument('--num_layers_encoder', type=int, default=2)
    p.add_argument('--num_layers_decoder', type=int, default=2)
    p.add_argument('--num_layers_bistride', type=int, default=2)
    p.add_argument('--activation', default='gelu', choices=['gelu', 'relu', 'silu'])
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')

    # XDMF / HDF5 export for ParaView visualization
    p.add_argument('--save_xdmf', action='store_true',
                   help='Save per-sim pred xdmf+h5 (T_pred, dT_pred). '
                        'Pred xdmf references shared GT xdmf via relative path.')
    p.add_argument('--xdmf_sim_indices', type=int, nargs='+', default=None,
                   help='Subset of sim ids to export xdmf for (default = all '
                        'evaluated sims). Use to keep storage small.')
    p.add_argument('--gt_xdmf_dir', default=None,
                   help='Where to find pre-exported ground-truth xdmf/h5 '
                        'files. Default: <data_dir>/gt_xdmf/')
    return p.parse_args()


def detect_ln_affine(state_dict):
    """Inspect saved state_dict to decide whether the LayerNorm modules in the
    saved model used elementwise_affine=True (i.e. have learnable gamma/beta).

    Heuristic: in our model_bsms.make_mlp, Linear weight is 2-D and LayerNorm
    weight (when affine=True) is 1-D. If we find ANY '*.weight' tensor that's
    1-D in the encoder/processor MLPs, the saved model has affine LNs.
    """
    for k, v in state_dict.items():
        if not k.endswith('.weight'):
            continue
        if not hasattr(v, 'dim'):
            continue
        # node_decoder has no LN, so its '.weight's are all 2-D Linear.
        # Anywhere else (encoder/processor MLPs), 1-D '.weight' = LN affine.
        if v.dim() == 1:
            return True
    return False


def build_model_from_ckpt(args, ckpt, device):
    """Reconstruct BSMSNet with the same fiber-normalization shape used at
    training time AND the same LayerNorm affine setting (auto-detected from
    state_dict). Buffers/weights are then overwritten by load_state_dict."""
    saved = ckpt.get('args', {}) if isinstance(ckpt, dict) else {}
    norm_geom = bool(saved.get('bsms_normalize_fiber', False))
    norm_dT = norm_geom or bool(saved.get('bsms_normalize_fiber_dT_only', False))

    pos_dim = int(saved.get('dim', args.dim))
    num_levels = int(saved.get('num_mesh_levels', args.num_mesh_levels))

    # Dummy stats: shape matters (for buffer registration), values overwritten by state_dict
    fiber_stats_per_level = None
    if norm_geom:
        dummy = {'xy_std': [1.0] * pos_dim,
                 'dist_mean': 0.0, 'dist_std': 1.0}
        fiber_stats_per_level = [dummy] * (num_levels + 1)

    T_scale = 1.0 if norm_dT else None

    # Auto-detect LayerNorm affine from saved state_dict (handles both old
    # affine=True checkpoints and new affine=False ones transparently).
    ln_affine = detect_ln_affine(ckpt['model'])

    model = BSMSNet(
        input_dim_nodes=3, output_dim=1,
        hidden_dim=int(saved.get('hidden_dim', args.hidden_dim)),
        num_layers_encoder=int(saved.get('num_layers_encoder', args.num_layers_encoder)),
        num_layers_decoder=int(saved.get('num_layers_decoder', args.num_layers_decoder)),
        num_mesh_levels=num_levels,
        num_layers_bistride=int(saved.get('num_layers_bistride', args.num_layers_bistride)),
        pos_dim=pos_dim,
        activation=str(saved.get('activation', args.activation)),
        fiber_stats_per_level=fiber_stats_per_level,
        T_scale=T_scale,
        ln_affine=ln_affine,
    ).to(device)

    print(f"[model] BSMSNet hidden={saved.get('hidden_dim', args.hidden_dim)} "
          f"levels={num_levels}  fiber_norm: geom={norm_geom}, dT={norm_dT}  "
          f"ln_affine={ln_affine} (auto-detected)")
    return model


@torch.no_grad()
def rollout_one_sim(model, sim_grp, stats, device, dim=2,
                    num_pooling_layers=2, max_steps=None, sim_label='sim'):
    """Returns (T_pred_all, T_gt_all, dt_array). Physical units."""
    st = SimStaticBSMS(sim_grp, stats, dim=dim,
                       num_pooling_layers=num_pooling_layers)
    edge_index = st.edge_index.to(device)
    pos = st.coords_raw.to(device)
    is_b = st.is_boundary.to(device)
    ms_edges = [e.to(device) for e in st.ms_edges]
    ms_ids = [i.to(device) for i in st.ms_ids]

    Tm = float(stats['T']['mean']);   Ts = float(stats['T']['std'])
    dTm = float(stats['dT']['mean']); dTs = float(stats['dT']['std'])
    hfm = float(stats['heat_flux']['mean']); hfs = float(stats['heat_flux']['std'])

    T_all = sim_grp['outputs/temperature'][:].astype(np.float32)
    hf_all = sim_grp['outputs/heat_source'][:].astype(np.float32)
    n_steps = T_all.shape[0] - 1
    if max_steps is not None:
        n_steps = min(n_steps, max_steps)

    dt_array = None
    if 'time/dt_array' in sim_grp:
        dt_array = sim_grp['time/dt_array'][:n_steps].astype(np.float32)

    T_pred_all = np.zeros((n_steps + 1, T_all.shape[1]), dtype=np.float32)
    T_pred_all[0] = T_all[0]
    # dT_pred[k] = T_pred[k] - T_pred[k-1] (backward diff). dT_pred[0] = 0.
    dT_pred_all = np.zeros_like(T_pred_all)

    T_current = torch.from_numpy(T_all[0]).to(device)
    cum_sq = 0.0
    cum_n = 0
    pbar = tqdm(range(n_steps), desc=sim_label, leave=False, ncols=100)
    for t in pbar:
        T_norm = (T_current - Tm) / Ts
        hf_next_norm = torch.from_numpy(
            ((hf_all[t + 1] - hfm) / hfs).astype(np.float32)).to(device)
        x = torch.stack([T_norm, is_b, hf_next_norm], dim=1)
        T_in = T_current.unsqueeze(-1)

        pred_norm = model(x, edge_index, pos, T_in, ms_edges, ms_ids)
        dT_pred = pred_norm * dTs + dTm
        T_new = (T_current + dT_pred).clamp(min=15.0, max=4000.0)
        # store dT actually applied (post-clamp) at the ARRIVAL step t+1
        dT_pred_all[t + 1] = (T_new - T_current).detach().cpu().numpy()
        T_current = T_new
        T_pred_all[t + 1] = T_current.detach().cpu().numpy()

        T_gt_step = torch.from_numpy(T_all[t + 1]).to(device)
        step_mse = float(torch.mean((T_current - T_gt_step) ** 2).item())
        cum_sq += step_mse
        cum_n += 1
        if (t + 1) % 25 == 0 or t == n_steps - 1:
            pbar.set_postfix({
                'step_MSE': f'{step_mse:.2f}',
                'avg_MSE':  f'{cum_sq/cum_n:.2f}',
                'Tmax':     f'{float(T_current.max()):.1f}',
            })

    return T_pred_all, T_all[:n_steps + 1], dt_array, dT_pred_all, st


def _export_pred_xdmf(output_dir, sim_id, T_pred, dT_pred, coords, elements,
                      dt_array, gt_xdmf_dir):
    """Write per-sim pred h5 + xdmf. Pred xdmf references shared GT xdmf
    via relative path so ParaView shows GT + pred attributes together."""
    pred_h5   = os.path.join(output_dir, f'sim_{sim_id:04d}_pred.h5')
    pred_xdmf = os.path.join(output_dir, f'sim_{sim_id:04d}_pred.xdmf')
    n_ts = T_pred.shape[0]
    n_nodes = coords.shape[0]
    n_per_elem = elements.shape[1]

    # Cumulative time array (cumsum in float64 to avoid 0.1f32 drift)
    if dt_array is not None and len(dt_array) >= 1:
        time_arr = np.zeros(n_ts, dtype=np.float64)
        time_arr[1:1 + len(dt_array)] = np.cumsum(np.asarray(dt_array, dtype=np.float64))
    else:
        time_arr = None

    write_h5(pred_h5, coords, elements,
             {'T_pred': T_pred, 'dT_pred': dT_pred},
             dt_array=dt_array)

    # Reference shared GT h5 if it exists
    ext_fields = []
    gt_h5 = os.path.join(gt_xdmf_dir, f'sim_{sim_id:04d}_gt.h5') if gt_xdmf_dir else None
    if gt_h5 and os.path.exists(gt_h5):
        rel = os.path.relpath(gt_h5, output_dir).replace(os.sep, '/')
        ext_fields = [
            ('heat_source', rel, 'heat_source'),
            ('T_gt',        rel, 'T_gt'),
            ('dT_gt',       rel, 'dT_gt'),
        ]

    write_xdmf(
        pred_xdmf, pred_h5,
        n_ts=n_ts, n_nodes=n_nodes, n_elements=elements.shape[0],
        n_per_elem=n_per_elem,
        own_fields=[('T_pred', 'T_pred'), ('dT_pred', 'dT_pred')],
        ext_fields=ext_fields,
        times=time_arr,
    )


def compute_metrics(T_pred, T_gt):
    diff = T_pred - T_gt
    T_mse = float(np.mean(diff ** 2))
    T_rmse = float(np.sqrt(T_mse))
    T_mae = float(np.mean(np.abs(diff)))
    T_max = float(np.max(np.abs(diff)))

    dT_pred = T_pred[1:] - T_pred[:-1]
    dT_gt = T_gt[1:] - T_gt[:-1]
    dT_diff = dT_pred - dT_gt
    dT_rmse = float(np.sqrt(np.mean(dT_diff ** 2)))
    dT_mae = float(np.mean(np.abs(dT_diff)))

    rel_l2 = float(np.sqrt(np.sum(diff ** 2) / max(np.sum(T_gt ** 2), 1e-12)))

    return {
        'T_MSE': T_mse, 'T_RMSE': T_rmse, 'T_MAE': T_mae, 'T_MAX': T_max,
        'dT_RMSE': dT_rmse, 'dT_MAE': dT_mae, 'Rel_L2': rel_l2,
    }


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[device] {args.device}")
    print(f"[ckpt] {args.checkpoint}")
    print(f"[data] {args.data_path}")
    print(f"[out ] {args.output_dir}")

    with open(args.norm_params) as f:
        stats = json.load(f)
    print(f"[norm] T mean/std = {stats['T']['mean']:.3f}/{stats['T']['std']:.3f}")

    ck = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    model = build_model_from_ckpt(args, ck, args.device)
    model.load_state_dict(ck['model'])
    model.eval()
    print(f"[ckpt] loaded epoch={ck.get('epoch','?')} "
          f"best_val={ck.get('best_val', float('nan')):.4f}")

    saved_levels = int(ck.get('args', {}).get('num_mesh_levels', args.num_mesh_levels))
    saved_dim = int(ck.get('args', {}).get('dim', args.dim))

    with h5py.File(args.data_path, 'r') as f:
        all_sim_keys = sorted(k for k in f.keys() if k.startswith('simulation_'))
        if args.sim_indices is None:
            sim_keys = all_sim_keys
        else:
            sim_keys = [f'simulation_{i:04d}' for i in args.sim_indices
                        if f'simulation_{i:04d}' in all_sim_keys]
        print(f"[run ] {len(sim_keys)} sims")

        # Resolve gt_xdmf_dir (default: <data_dir>/gt_xdmf/)
        gt_xdmf_dir = args.gt_xdmf_dir
        if args.save_xdmf and gt_xdmf_dir is None:
            gt_xdmf_dir = os.path.join(os.path.dirname(os.path.abspath(args.data_path)),
                                       'gt_xdmf')
        xdmf_sim_set = set(args.xdmf_sim_indices) if args.xdmf_sim_indices else None

        per_sim = []
        outer = tqdm(sim_keys, desc='sims', ncols=100, position=0)
        for sk in outer:
            T_pred, T_gt, dt_arr, dT_pred, st_bsms = rollout_one_sim(
                model, f[sk], stats, args.device,
                dim=saved_dim, num_pooling_layers=saved_levels,
                max_steps=args.max_timesteps, sim_label=sk)
            metrics = compute_metrics(T_pred, T_gt)
            sim_id = int(sk.split('_')[1])
            metrics['sim'] = sim_id
            per_sim.append(metrics)

            # Optional XDMF / HDF5 export
            if args.save_xdmf and (xdmf_sim_set is None or sim_id in xdmf_sim_set):
                _export_pred_xdmf(
                    output_dir=args.output_dir,
                    sim_id=sim_id,
                    T_pred=T_pred,
                    dT_pred=dT_pred,
                    coords=st_bsms.coords_np[:, :saved_dim],
                    elements=st_bsms.elements_np,
                    dt_array=dt_arr,
                    gt_xdmf_dir=gt_xdmf_dir,
                )
            avg_rmse_so_far = float(np.mean([m['T_RMSE'] for m in per_sim]))
            outer.set_postfix({
                'this_RMSE': f'{metrics["T_RMSE"]:.3f}',
                'avg_RMSE':  f'{avg_rmse_so_far:.3f}',
                'this_RelL2': f'{metrics["Rel_L2"]:.4f}',
            })

    arr = lambda key: np.array([m[key] for m in per_sim])
    avg = {k: float(np.mean(arr(k))) for k in
           ['T_MSE', 'T_RMSE', 'T_MAE', 'T_MAX', 'dT_RMSE', 'dT_MAE', 'Rel_L2']}
    std = {k: float(np.std(arr(k))) for k in avg}

    summary_path = os.path.join(args.output_dir, 'summary.txt')
    with open(summary_path, 'w') as fout:
        fout.write(f"BSMS {saved_dim}D Inference Summary\n")
        fout.write("=" * 60 + "\n")
        fout.write(f"Checkpoint: {os.path.abspath(args.checkpoint)}\n")
        fout.write(f"Data: {os.path.abspath(args.data_path)}\n")
        fout.write(f"BSMS UNet depth: {saved_levels}, hidden: "
                   f"{ck.get('args', {}).get('hidden_dim', args.hidden_dim)}\n")
        fout.write(f"Simulations: {len(per_sim)}\n\n")

        fout.write(f"  {'Sim':>3}  {'T_MSE':>9}  {'T_RMSE':>9}  {'T_MAE':>9}  "
                   f"{'T_MAX':>9}  {'dT_RMSE':>11}  {'dT_MAE':>11}  {'Rel_L2':>11}\n")
        fout.write("-" * 88 + "\n")
        for m in per_sim:
            fout.write(f"  {m['sim']:>3d}  {m['T_MSE']:>9.4f}  {m['T_RMSE']:>9.4f}  "
                       f"{m['T_MAE']:>9.4f}  {m['T_MAX']:>9.4f}  "
                       f"{m['dT_RMSE']:>11.6f}  {m['dT_MAE']:>11.6f}  {m['Rel_L2']:>11.6f}\n")
        fout.write("-" * 88 + "\n")
        fout.write(f"  AVG  {avg['T_MSE']:>9.4f}  {avg['T_RMSE']:>9.4f}  "
                   f"{avg['T_MAE']:>9.4f}  {avg['T_MAX']:>9.4f}  "
                   f"{avg['dT_RMSE']:>11.6f}  {avg['dT_MAE']:>11.6f}  {avg['Rel_L2']:>11.6f}\n")
        fout.write(f"  STD  {std['T_MSE']:>9.4f}  {std['T_RMSE']:>9.4f}  "
                   f"{std['T_MAE']:>9.4f}  {std['T_MAX']:>9.4f}  "
                   f"{std['dT_RMSE']:>11.6f}  {std['dT_MAE']:>11.6f}  {std['Rel_L2']:>11.6f}\n")

    print(f"\n[done] summary -> {summary_path}")
    print(f"  AVG: T_RMSE={avg['T_RMSE']:.4f}, T_MAE={avg['T_MAE']:.4f}, "
          f"Rel_L2={avg['Rel_L2']:.6f}")


if __name__ == '__main__':
    main()
