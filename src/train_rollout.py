"""BSMS rollout training (K=1 truncated BPTT) with WFL loss.

Two modes:
    --rollout_mode --rollout_gt
        Use H5 ground-truth IC + heat source. Rollout from t=0 along
        the whole sim, single-step backward at each step, T_current
        carried autoregressively (detached between steps).

    --rollout_mode --grf_mode
        Generate IC + heat source on-the-fly each epoch using
        np.random.default_rng(grf_seed + epoch * 10000). Sims are
        processed in sorted order with a single rng so the IC/hf
        sequence is fully deterministic given grf_seed.

Loss: lambda_data * MSE(pred_norm, dT_gt_norm) + lambda_wfl * WeakFormLoss(...).
       MSE target is single-step GT dT in the same normalized space used by
       the supervised single-step trainer (train_singlestep.py). Data MSE
       requires --rollout_gt.

Validation: always autoregressive rollout against H5 GT (rollout_validate).

Reproducibility:
    base_seed = grf_seed + epoch * 10000
    rng        = np.random.default_rng(base_seed)
    for sk in sorted(sim_keys):                # deterministic order
        ic, hf = generate_grf_*(coords, ..., rng=rng)
"""
import argparse
import datetime
import math
import os
import signal
import socket
import sys
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

torch.backends.cudnn.benchmark = True


def _utc_iso():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _gpu_info_string():
    if not torch.cuda.is_available():
        return 'cpu (no CUDA)'
    p = torch.cuda.get_device_properties(0)
    return f'{torch.cuda.get_device_name(0)} ({p.total_memory // (1024 * 1024)} MiB)'


def _open_sta(args, start_epoch, resumed, resume_ckpt_epoch, resume_best_val):
    """Append-only training status file at <checkpoint_dir>/training.sta.

    Each session writes a SESSION START block (machine + args), then one line
    per completed epoch, then a SESSION END block (reason + final stats).
    Resume sessions accumulate in the same file so the full machine/timing
    history of a model is recoverable from this single file.
    """
    sta_path = os.path.join(args.checkpoint_dir, 'training.sta')
    is_first = not os.path.exists(sta_path)
    f = open(sta_path, 'a', encoding='utf-8')
    if is_first:
        f.write(f'# BSMS Training Status Log -- {os.path.basename(args.checkpoint_dir)}\n\n')

    kind = (f'resume from {os.path.basename(args.resume)} @ epoch {resume_ckpt_epoch}'
            if resumed else 'fresh')
    f.write(f'[{_utc_iso()}] ====== SESSION START ({kind}) ======\n')
    f.write(f'  hostname:     {socket.gethostname()}\n')
    f.write(f'  gpu:          {_gpu_info_string()}\n')
    cuda_v = torch.version.cuda if torch.cuda.is_available() else 'n/a'
    f.write(f'  versions:     cuda={cuda_v}  torch={torch.__version__}  '
            f'python={sys.version.split()[0]}\n')
    f.write(f'  total_epochs: {args.epochs}\n')
    f.write(f'  start_epoch:  {start_epoch}\n')
    f.write(f'  cmdline:      {" ".join(sys.argv)}\n')
    if resumed:
        f.write(f'  resume_ckpt:  {args.resume} '
                f'(epoch={resume_ckpt_epoch}, best_val={resume_best_val:.4f})\n')
    f.write('\n')
    f.flush()
    return f


def _log_sta_epoch(sta_f, epoch, L_tot, L_data, L_wfl, val_mse, lr, ep_time, is_best):
    if sta_f is None:
        return
    sta_f.write(
        f'[{_utc_iso()}] ep {epoch:3d}  '
        f'L_tot={L_tot:.3e}  L_data={L_data:.3e}  L_wfl={L_wfl:.3e}  '
        f'val={val_mse:.3e}  lr={lr:.2e}  '
        f'time={ep_time:.1f}s  best={"Y" if is_best else "N"}\n')
    sta_f.flush()
    try:
        os.fsync(sta_f.fileno())
    except OSError:
        pass


def _close_sta(sta_f, reason, last_epoch, best_val, best_epoch):
    if sta_f is None:
        return
    sta_f.write(f'[{_utc_iso()}] ====== SESSION END ({reason}) ======\n')
    sta_f.write(f'  last_epoch:  {last_epoch}\n')
    if best_val != float('inf'):
        sta_f.write(f'  best_epoch:  {best_epoch} (val={best_val:.4f})\n')
    sta_f.write('\n')
    sta_f.flush()
    try:
        sta_f.close()
    except Exception:
        pass

# Graceful shutdown on SIGTERM (cluster schedulers typically send SIGTERM
# shortly before killing a job). Training loop checks _shutdown_requested at
# the end of each epoch and exits cleanly so the latest checkpoint is flushed.
_shutdown_requested = False
def _on_shutdown_signal(signum, frame):
    global _shutdown_requested
    _shutdown_requested = True
    print(f"[shutdown] signal {signum} received; will exit after current epoch save",
          flush=True)
signal.signal(signal.SIGTERM, _on_shutdown_signal)
signal.signal(signal.SIGINT, _on_shutdown_signal)


def _atomic_torch_save(obj, path):
    """Write to path.tmp then rename to path. os.replace is atomic on POSIX
    so a partial write (e.g. SIGKILL mid-save) cannot leave a corrupted file."""
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)

from dataset import compute_norm_stats, save_norm_stats, load_norm_stats
from dataset_bsms import SimStaticBSMS
from model_bsms import BSMSNet, count_params
from grf_generator import generate_grf_ic, generate_grf_heat_source
from train_common import (rollout_validate, cosine_then_const_factor,
                          GraphLR, precompute_fiber_stats)


def _import_wfl(dim):
    """Pick the right WeakFormLoss based on mesh dimensionality."""
    if dim == 3:
        from weak_form_loss_3d import WeakFormLoss as WFL
    else:
        from weak_form_loss import WeakFormLoss as WFL
    return WFL


# --------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--train_path', required=True)
    p.add_argument('--val_path', required=True)
    p.add_argument('--checkpoint_dir', required=True)

    # Rollout / mode flags
    p.add_argument('--rollout_mode', action='store_true', default=True,
                   help='(always on for this script)')
    p.add_argument('--rollout_gt', action='store_true',
                   help='Use H5 IC + heat source for rollout')
    p.add_argument('--grf_mode', action='store_true',
                   help='Generate GRF IC + heat source each epoch')

    # Loss
    p.add_argument('--lambda_data', type=float, default=0.0,
                   help='Weight for single-step data MSE on normalized dT '
                        '(matches the train_singlestep.py data loss). Requires '
                        '--rollout_gt. Default 0.0 = WFL-only.')
    p.add_argument('--lambda_wfl', type=float, default=1.0)

    # Model
    p.add_argument('--dim', type=int, default=2, choices=[2, 3])
    p.add_argument('--hidden_dim', type=int, default=128)
    p.add_argument('--num_mesh_levels', type=int, default=2)
    p.add_argument('--num_layers_encoder', type=int, default=2)
    p.add_argument('--num_layers_decoder', type=int, default=2)
    p.add_argument('--num_layers_bistride', type=int, default=2)
    p.add_argument('--activation', default='gelu', choices=['gelu', 'relu', 'silu'])

    # Optim / sched
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--lr_min', type=float, default=1e-6)
    p.add_argument('--lr_T_max', type=int, default=20)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--beta1', type=float, default=0.9)
    p.add_argument('--beta2', type=float, default=0.999)
    p.add_argument('--grad_clip', type=float, default=100.0)

    # GRF generator (used only when --grf_mode)
    p.add_argument('--grf_seed', type=int, default=42)
    p.add_argument('--grf_steps', type=int, default=849,
                   help='Rollout length per mesh per epoch in GRF mode '
                        '(849 = paper setting, both 2D and 3D).')
    p.add_argument('--grf_dt', type=float, default=0.1)
    p.add_argument('--grf_L_min', type=float, default=25.0)
    p.add_argument('--grf_L_max', type=float, default=100.0)
    p.add_argument('--grf_T_min_lo', type=float, default=25.0)
    p.add_argument('--grf_T_min_hi', type=float, default=100.0)
    p.add_argument('--grf_T_max_lo', type=float, default=100.0)
    p.add_argument('--grf_T_max_hi', type=float, default=800.0)
    p.add_argument('--grf_n_modes', type=int, default=20)
    p.add_argument('--grf_alpha', type=float, default=1.0)
    p.add_argument('--grf_heat_prob', type=float, default=1.0)
    p.add_argument('--grf_refresh_ratio', type=float, default=1.0,
                   help='Fraction of sims to regenerate each epoch '
                        '(1.0=all). 0.0=only at epoch 1. '
                        'Default for both IC and heat refresh below.')
    p.add_argument('--grf_ic_refresh_ratio', type=float, default=None,
                   help='Override IC refresh ratio independently of heat. '
                        'If None, uses --grf_refresh_ratio.')
    p.add_argument('--grf_heat_refresh_ratio', type=float, default=None,
                   help='Override heat refresh ratio independently of IC. '
                        'If None, uses --grf_refresh_ratio.')

    # Physics-based normalization (data-independent, min-max to [0,1] / fixed scale)
    p.add_argument('--physics_norm', action='store_true',
                   help='Override z-score with data-independent physics norm: '
                        'T->(T-T_amb)/(T_clamp_upper-T_amb)  in [0,1], '
                        'hf->(hf-Q_min)/(Q_max-Q_min)  in [0,1], '
                        'dT->dT/dT_phys_scale.')
    p.add_argument('--T_amb', type=float, default=25.0)
    p.add_argument('--T_clamp_upper', type=float, default=1450.0)
    p.add_argument('--dT_phys_scale', type=float, default=1.0,
                   help='dT normalization scale (1.0 = paper setting; the '
                        'released checkpoints were trained with 1.0).')
    p.add_argument('--Q_min', type=float, default=0.0)
    p.add_argument('--Q_max', type=float, default=0.8)

    # BSMS fiber normalization (NEW)
    p.add_argument('--bsms_normalize_fiber', action='store_true',
                   help='Normalize ALL BSMS fiber components: global pool z-score for '
                        'dx/dy/dist (over all sims and all levels) AND spatial dT '
                        '(T_i - T_j) divided by T_std (default) or T_clamp_upper-T_amb '
                        '(with --physics_norm).')
    p.add_argument('--bsms_normalize_fiber_dT_only', action='store_true',
                   help='Normalize ONLY spatial dT in BSMS fiber; leave dx/dy/dist raw '
                        '(physical mm). Mutually exclusive with --bsms_normalize_fiber.')

    # Misc
    p.add_argument('--save_every', type=int, default=1)
    p.add_argument('--val_every', type=int, default=1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--resume', default=None)

    # FAST-benchmark flags (do not change training math)
    p.add_argument('--skip_val', action='store_true',
                   help='Skip autoregressive rollout validation. epoch_time '
                        'already excludes validation, so per-epoch timing '
                        'statistics are identical; this only cuts wall time.')
    p.add_argument('--no_tf32', action='store_true',
                   help='Disable TF32 matmul (bit-exact fp32). Default: TF32 on.')
    p.add_argument('--compile', action='store_true',
                   help='torch.compile(model, dynamic=True). Experimental on '
                        'Windows (needs triton-windows + MSVC vcvars). Off by default.')
    p.add_argument('--compile_mode', default='default',
                   choices=['default', 'reduce-overhead'],
                   help='torch.compile mode for --compile (model). '
                        'reduce-overhead = CUDA Graphs.')
    p.add_argument('--prefetch_grf', action='store_true',
                   help='Generate epoch N+1 GRF data in a background thread '
                        'while epoch N trains. Arrays are bit-identical '
                        '(same seed path); only wall time changes.')
    p.add_argument('--fused_adam', action='store_true',
                   help='AdamW(fused=True): single fused optimizer kernel. '
                        'Same fp32 math up to per-kernel accumulation order '
                        '(NOT bit-exact vs foreach). Off by default.')
    p.add_argument('--cuda_graph_fwdbwd', action='store_true',
                   help='WINNING ablation config: capture ONLY fwd+WFL+'
                        'backward+clip+state-update per sim; run a STOCK '
                        'AdamW + LambdaLR eagerly outside the graph. '
                        'Combine with --no_cudnn_benchmark for the '
                        'original-equivalent arithmetic.')
    p.add_argument('--no_cudnn_benchmark', action='store_true',
                   help='Force cudnn.benchmark OFF (original scripts never '
                        'enabled it; ablation identified benchmark=True as '
                        'the val-quality regressor).')
    p.add_argument('--cuda_graph_step', action='store_true',
                   help='Capture the ENTIRE training step (model fwd + WFL + '
                        'backward + clip + AdamW.step + autoregressive state '
                        'update) as one manual torch.cuda.CUDAGraph per sim '
                        'and replay it. Eager aten kernels only (Windows-'
                        'safe; no triton launcher). Requires lambda_data=0; '
                        'incompatible with --compile. Uses '
                        'AdamW(capturable=True) -- capture/replay itself is '
                        'at the atomic-noise floor; capturable-Adam is an '
                        'ulp-level kernel-path difference.')
    p.add_argument('--abort_on_nan', action='store_true',
                   help='Abort immediately (exit 3) if a per-sim loss is NaN/Inf, '
                        'so a diverging config does not waste wall time.')
    return p.parse_args()




# --------------------------------------------------------------------
def load_static_caches(h5_path, dim, num_pooling_layers, device):
    """Build SimStaticBSMS for every sim and move tensors to device.

    Returns:
        statics: dict sim_key -> dict with on-device tensors and CPU numpy
                 arrays needed for WFL.
        sim_keys: sorted list of keys
    """
    statics = {}
    with h5py.File(h5_path, 'r') as f:
        sim_keys = sorted(k for k in f.keys() if k.startswith('simulation_'))
        for sk in tqdm(sim_keys, desc='build statics', leave=False, ncols=100):
            st = SimStaticBSMS(f[sk], stats=None, dim=dim,
                               num_pooling_layers=num_pooling_layers)
            statics[sk] = {
                'edge_index': st.edge_index.to(device),
                'pos':        st.coords_raw.to(device),
                'is_boundary': st.is_boundary.to(device),
                'ms_edges': [e.to(device) for e in st.ms_edges],
                'ms_ids':   [i.to(device) for i in st.ms_ids],
                'coords_np': st.coords_np,           # for WFL ctor
                'elements_np': st.elements_np,       # for WFL ctor
                'n_nodes': st.n_nodes,
            }
    return statics, sim_keys


def load_h5_rollout_data(h5_path, sim_keys):
    """Load H5 (T, hf, dt) for every sim -- used in --rollout_gt mode."""
    out = {}
    with h5py.File(h5_path, 'r') as f:
        for sk in sim_keys:
            s = f[sk]
            T = s['outputs/temperature'][:].astype(np.float32)
            hf = s['outputs/heat_source'][:].astype(np.float32)
            dt = s['time/dt_array'][:].astype(np.float32)
            out[sk] = {
                'T_initial': T[0].copy(),
                'T_all':     T,                      # (TS, N) -- for data MSE target
                'heat_source_all': hf,                    # (TS, N)
                'dt_array':  dt,                     # (TS-1,)
                'n_steps':   T.shape[0] - 1,
            }
    return out


def regenerate_grf_data(args, statics, sim_keys, prev_data, epoch):
    """Generate GRF IC + heat source for refreshed sims; keep others.

    Independent refresh ratios for IC and heat (--grf_ic_refresh_ratio and
    --grf_heat_refresh_ratio). When either is None, falls back to
    --grf_refresh_ratio (backward-compatible: bundles them like before).

    Deterministic ordering: sorted(sim_keys), single rng for the epoch.
    """
    n_total = len(sim_keys)
    ic_ratio = args.grf_ic_refresh_ratio if args.grf_ic_refresh_ratio is not None \
                                          else args.grf_refresh_ratio
    heat_ratio = args.grf_heat_refresh_ratio if args.grf_heat_refresh_ratio is not None \
                                                else args.grf_refresh_ratio

    # Bootstrap-on-resume: if prev_data is missing (resume from ckpt with no
    # in-memory carry) AND we're in static-dataset mode (both refresh ratios
    # are 0), regenerate the data with epoch-1's seed so it matches what the
    # original continuous run was using. Without this special-case, ratio=0
    # resume diverges because epoch's seed (grf_seed + epoch*10000) produces
    # different data than what the continuous run carried forward from epoch 1.
    bootstrap_resume = (epoch > 1) and (prev_data is None or len(prev_data) == 0)
    static_mode = (ic_ratio == 0.0 and heat_ratio == 0.0)
    seed_epoch = 1 if (bootstrap_resume and static_mode) else epoch
    base_seed = args.grf_seed + seed_epoch * 10000
    rng = np.random.default_rng(base_seed)
    n_steps = args.grf_steps
    dt_array = np.full(n_steps, args.grf_dt, dtype=np.float32)

    def _n_refresh(ratio):
        # Initialize all sims at epoch 1 OR on resume when prev_data is missing
        if epoch == 1 or prev_data is None or len(prev_data) == 0:
            return n_total
        if ratio == 0.0:
            return 0
        return max(1, int(math.ceil(n_total * ratio)))

    n_ic = _n_refresh(ic_ratio)
    n_heat = _n_refresh(heat_ratio)

    def _make_set(n):
        if n == 0:
            return set()
        if n >= n_total:
            return set(sim_keys)
        chosen = list(rng.choice(sim_keys, size=n, replace=False))
        return set(chosen)

    ic_refresh_set = _make_set(n_ic)
    heat_refresh_set = _make_set(n_heat)

    out = dict(prev_data) if prev_data is not None else {}

    # Walk sim_keys in sorted order so rng state is deterministic
    for sk in sim_keys:
        ic_needed = sk in ic_refresh_set
        heat_needed = sk in heat_refresh_set
        if not (ic_needed or heat_needed):
            continue
        coords_full = statics[sk]['coords_np']                  # (N, 3)
        coords_np = coords_full[:, :args.dim]                   # 2D -> (N,2), 3D -> (N,3)
        prev_entry = out.get(sk, {})

        if ic_needed:
            L = rng.uniform(args.grf_L_min, args.grf_L_max)
            T_min = rng.uniform(args.grf_T_min_lo, args.grf_T_min_hi)
            T_max = rng.uniform(args.grf_T_max_lo, args.grf_T_max_hi)
            T_ic = generate_grf_ic(coords_np, T_min, T_max, L,
                                   n_modes=args.grf_n_modes, rng=rng,
                                   alpha=args.grf_alpha)
            ic_src_epoch = seed_epoch
        else:
            T_ic = prev_entry.get('T_initial')
            ic_src_epoch = prev_entry.get('ic_epoch')
            if T_ic is None:  # resume fallback (prev_data not carried)
                L = rng.uniform(args.grf_L_min, args.grf_L_max)
                T_min = rng.uniform(args.grf_T_min_lo, args.grf_T_min_hi)
                T_max = rng.uniform(args.grf_T_max_lo, args.grf_T_max_hi)
                T_ic = generate_grf_ic(coords_np, T_min, T_max, L,
                                       n_modes=args.grf_n_modes, rng=rng,
                                       alpha=args.grf_alpha)
                ic_src_epoch = seed_epoch

        if heat_needed:
            if rng.random() < args.grf_heat_prob:
                heat_source_all = generate_grf_heat_source(
                    coords_np, n_steps, args.grf_dt, rng,
                    dim=args.dim)                                # (n_steps+1, N)
            else:
                heat_source_all = np.zeros((n_steps + 1, coords_np.shape[0]),
                                      dtype=np.float32)
            heat_src_epoch = seed_epoch
        else:
            heat_source_all = prev_entry.get('heat_source_all')
            heat_src_epoch = prev_entry.get('heat_epoch')
            if heat_source_all is None:  # resume fallback
                if rng.random() < args.grf_heat_prob:
                    heat_source_all = generate_grf_heat_source(
                        coords_np, n_steps, args.grf_dt, rng, dim=args.dim)
                else:
                    heat_source_all = np.zeros((n_steps + 1, coords_np.shape[0]),
                                          dtype=np.float32)
                heat_src_epoch = seed_epoch

        out[sk] = {
            'T_initial': T_ic,
            'heat_source_all': heat_source_all,
            'dt_array':  dt_array,
            'n_steps':   n_steps,
            # provenance: which epoch's rng generated the current arrays.
            # Enables bit-exact reconstruction of sim_data on resume
            # (rebuild_grf_from_provenance), fixing the partial-refresh
            # resume divergence.
            'ic_epoch':   ic_src_epoch,
            'heat_epoch': heat_src_epoch,
        }

    print(f"  [GRF] epoch {epoch}: refreshed IC={n_ic}/{n_total}, heat={n_heat}/{n_total} "
          f"(seed={base_seed}, L={args.grf_L_min:.0f}-{args.grf_L_max:.0f}mm, "
          f"T_min∈[{args.grf_T_min_lo:.0f},{args.grf_T_min_hi:.0f}], "
          f"T_max∈[{args.grf_T_max_lo:.0f},{args.grf_T_max_hi:.0f}])")
    return out


def rebuild_grf_from_provenance(args, statics, sim_keys, provenance):
    """Bit-exact reconstruction of sim_data from checkpoint provenance.

    provenance: {sim_key: (ic_epoch, heat_epoch)}. For every distinct epoch
    referenced, the generation WALK of that epoch is replayed exactly as the
    continuous run executed it (same rng draw sequence), and the arrays of
    the sims whose provenance points at that epoch are taken from the replay.

    The dummy prev_data passed to the replay is POPULATED with placeholders:
    non-refreshed sims must NOT hit the None-fallback regeneration path,
    which would consume extra rng draws and shift the sequence for the
    remaining sims in the walk.
    """
    needed = sorted({e for pair in provenance.values() for e in pair
                     if e is not None})
    _ph = np.zeros(1, dtype=np.float32)   # placeholder (never read back)
    cache = {}
    for e in needed:
        dummy_prev = None
        if e > 1:
            dummy_prev = {sk: {'T_initial': _ph, 'heat_source_all': _ph,
                               'ic_epoch': None, 'heat_epoch': None}
                          for sk in sim_keys}
        cache[e] = regenerate_grf_data(args, statics, sim_keys, dummy_prev, e)

    n_steps = args.grf_steps
    dt_array = np.full(n_steps, args.grf_dt, dtype=np.float32)
    out = {}
    for sk in sim_keys:
        ic_e, heat_e = provenance[sk]
        out[sk] = {
            'T_initial':  cache[ic_e][sk]['T_initial'],
            'heat_source_all': cache[heat_e][sk]['heat_source_all'],
            'dt_array':   dt_array,
            'n_steps':    n_steps,
            'ic_epoch':   ic_e,
            'heat_epoch': heat_e,
        }
    print(f"  [GRF] resume: rebuilt sim_data from provenance "
          f"(replayed epochs {needed})")
    return out


class GRFPrefetcher:
    """Overlap next-epoch GRF generation (CPU/numpy) with current-epoch
    GPU training. Determinism unchanged: the exact same
    regenerate_grf_data(args, statics, sim_keys, prev_data, epoch) call is
    made with the exact same inputs (seed depends only on grf_seed+epoch),
    so the produced arrays are bit-identical; only WHEN they are computed
    changes. The training thread is GPU-bound, so GIL contention is minimal.
    """

    def __init__(self, args, statics, sim_keys):
        self.args = args
        self.statics = statics
        self.sim_keys = sim_keys
        self._thread = None
        self._result = None
        self._exc = None
        self._for_epoch = None

    def _work(self, prev_data, epoch):
        try:
            self._result = regenerate_grf_data(
                self.args, self.statics, self.sim_keys, prev_data, epoch)
        except BaseException as e:      # surface in get()
            self._exc = e

    def start(self, prev_data, epoch):
        """Kick off generation for `epoch` in the background."""
        import threading
        self._for_epoch = epoch
        self._result = None
        self._exc = None
        self._thread = threading.Thread(
            target=self._work, args=(prev_data, epoch), daemon=True)
        self._thread.start()

    def get(self, prev_data, epoch):
        """Return sim_data for `epoch` (join prefetch or compute inline)."""
        if self._thread is not None and self._for_epoch == epoch:
            self._thread.join()
            self._thread = None
            if self._exc is not None:
                raise self._exc
            return self._result
        return regenerate_grf_data(
            self.args, self.statics, self.sim_keys, prev_data, epoch)


# --------------------------------------------------------------------
# Manual whole-step CUDA graphs (--cuda_graph_step)
# --------------------------------------------------------------------
_GRAPH_CACHE = {}      # sim_key -> {graph, T_cur, hf, sum_wfl}
_GRAPH_POOL = None     # shared mempool; replay order == capture order


def train_one_sim_graph(model, optim, lr_ctl, args, stats, statics,
                        sim_data, sk, wfl_cache, wfl_class, device):
    """--cuda_graph_step path: warmup 3 real steps (epoch 1, per sim), then
    capture one full step and replay it for every remaining step. Graphs are
    cached per sim across epochs. Per replayed step the host does only:
    hf copy (D2D), dt fill, lr fill, graph.replay().
    """
    global _GRAPH_POOL
    st = statics[sk]
    sd = sim_data[sk]
    n_steps = sd['n_steps']
    hf_all = sd['heat_source_all']
    dt_arr = sd['dt_array']

    if sk not in wfl_cache:
        wfl_cache[sk] = wfl_class(
            st['coords_np'], st['elements_np'], device=device,
            dtype=torch.float32, verbose=False, use_compile=False)
    wfl_op = wfl_cache[sk]

    Tm = float(stats['T']['mean']);  Ts = float(stats['T']['std'])
    dTm = float(stats['dT']['mean']); dTs = float(stats['dT']['std'])
    hfm = float(stats['heat_flux']['mean'])
    hfs = float(stats['heat_flux']['std'])
    lam = args.lambda_wfl

    edge_index = st['edge_index']
    pos = st['pos']
    is_b = st['is_boundary']
    ms_edges = st['ms_edges']
    ms_ids = st['ms_ids']

    hf_all_dev = torch.from_numpy(hf_all).to(device, non_blocking=True)

    entry = _GRAPH_CACHE.get(sk)
    if entry is None:
        entry = {
            'graph': None,
            'T_cur': torch.empty(st['n_nodes'], device=device),
            'hf': torch.empty(st['n_nodes'], device=device),
            'sum_wfl': torch.zeros((), device=device),
        }
        _GRAPH_CACHE[sk] = entry
    T_cur_s = entry['T_cur']
    hf_s = entry['hf']
    sum_wfl_s = entry['sum_wfl']

    T_cur_s.copy_(torch.from_numpy(sd['T_initial']).to(device))
    sum_wfl_s.zero_()

    def one_step():
        T_norm = (T_cur_s - Tm) / Ts
        hf_norm = (hf_s - hfm) / hfs
        x = torch.stack([T_norm, is_b, hf_norm], dim=1)
        pred_norm = model(x, edge_index, pos, T_cur_s.unsqueeze(-1),
                          ms_edges, ms_ids)
        T_new = T_cur_s + (pred_norm * dTs + dTm)
        lw = wfl_op.compute_prefilled_dt(T_new, T_cur_s, hf_s)
        loss = lam * lw
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optim.step()
        with torch.no_grad():
            T_cur_s.copy_(T_new.detach().clamp(min=15.0, max=4000.0))
            sum_wfl_s.add_(lw.detach())

    start = 0
    if entry['graph'] is None:
        # 3 real warmup steps on a side stream (official capture recipe),
        # then record step 3. Capture does NOT execute -- step 3 runs via
        # the first replay below.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for step in range(3):
                hf_s.copy_(hf_all_dev[step + 1])
                wfl_op._dt_buf.fill_(float(dt_arr[step]))
                optim.zero_grad(set_to_none=True)
                one_step()
                lr_ctl.step()
        torch.cuda.current_stream().wait_stream(side)

        if _GRAPH_POOL is None:
            _GRAPH_POOL = torch.cuda.graph_pool_handle()
        gph = torch.cuda.CUDAGraph()
        optim.zero_grad(set_to_none=True)
        with torch.cuda.graph(gph, pool=_GRAPH_POOL):
            one_step()
        entry['graph'] = gph
        start = 3

    gph = entry['graph']
    for step in range(start, n_steps):
        hf_s.copy_(hf_all_dev[step + 1])
        wfl_op._dt_buf.fill_(float(dt_arr[step]))
        gph.replay()
        lr_ctl.step()

    sum_wfl = float(sum_wfl_s.item())
    nd = max(n_steps, 1)
    return (lam * sum_wfl / nd, 0.0, sum_wfl / nd, n_steps)


def train_one_sim_graph_fwdbwd(model, optim, sched, args, stats, statics,
                               sim_data, sk, wfl_cache, wfl_class, device):
    """WINNING ablation config: capture fwd+loss+backward+clip+state-update
    per sim; STOCK AdamW + LambdaLR step eagerly outside the graph. Combine
    with --no_cudnn_benchmark for original-equivalent arithmetic.

    Supports lambda_wfl (WFL, prefilled-dt) and lambda_data (single-step GT
    dT MSE, static T_gt buffer) in any combination.
    """
    global _GRAPH_POOL
    st = statics[sk]
    sd = sim_data[sk]
    n_steps = sd['n_steps']
    hf_all = sd['heat_source_all']
    dt_arr = sd['dt_array']
    T_all = sd.get('T_all', None)

    use_wfl = args.lambda_wfl > 0.0
    use_data = args.lambda_data > 0.0
    if use_data and T_all is None:
        raise SystemExit("lambda_data > 0 requires rollout_gt (T_all)")

    wfl_op = None
    if use_wfl:
        if sk not in wfl_cache:
            wfl_cache[sk] = wfl_class(
                st['coords_np'], st['elements_np'], device=device,
                dtype=torch.float32, verbose=False, use_compile=False)
        wfl_op = wfl_cache[sk]

    Tm = float(stats['T']['mean']);  Ts = float(stats['T']['std'])
    dTm = float(stats['dT']['mean']); dTs = float(stats['dT']['std'])
    hfm = float(stats['heat_flux']['mean'])
    hfs = float(stats['heat_flux']['std'])
    lam_w = args.lambda_wfl
    lam_d = args.lambda_data

    edge_index = st['edge_index']
    pos = st['pos']
    is_b = st['is_boundary']
    ms_edges = st['ms_edges']
    ms_ids = st['ms_ids']

    hf_all_dev = torch.from_numpy(hf_all).to(device, non_blocking=True)
    T_all_dev = (torch.from_numpy(T_all).to(device, non_blocking=True)
                 if use_data else None)

    entry = _GRAPH_CACHE.get(sk)
    if entry is None:
        entry = {
            'graph': None, 'grads': None,
            'T_cur': torch.empty(st['n_nodes'], device=device),
            'hf': torch.empty(st['n_nodes'], device=device),
            'Tgt': (torch.empty(st['n_nodes'], device=device)
                    if use_data else None),
            'sum_wfl': torch.zeros((), device=device),
            'sum_data': torch.zeros((), device=device),
        }
        _GRAPH_CACHE[sk] = entry
    T_cur_s = entry['T_cur']
    hf_s = entry['hf']
    Tgt_s = entry['Tgt']
    sum_wfl_s = entry['sum_wfl']
    sum_data_s = entry['sum_data']

    T_cur_s.copy_(torch.from_numpy(sd['T_initial']).to(device))
    sum_wfl_s.zero_()
    sum_data_s.zero_()

    def _fill_step_inputs(step):
        hf_s.copy_(hf_all_dev[step + 1])
        if use_wfl:
            wfl_op._dt_buf.fill_(float(dt_arr[step]))
        if use_data:
            Tgt_s.copy_(T_all_dev[step + 1])

    def fb_body():
        T_norm = (T_cur_s - Tm) / Ts
        hf_norm = (hf_s - hfm) / hfs
        x = torch.stack([T_norm, is_b, hf_norm], dim=1)
        pred_norm = model(x, edge_index, pos, T_cur_s.unsqueeze(-1),
                          ms_edges, ms_ids)
        T_new = T_cur_s + (pred_norm * dTs + dTm)
        loss = torch.zeros((), device=device)
        lw = ld = None
        if use_wfl:
            lw = wfl_op.compute_prefilled_dt(T_new, T_cur_s, hf_s)
            loss = loss + lam_w * lw
        if use_data:
            dT_target_norm = (Tgt_s - T_cur_s - dTm) / dTs
            ld = torch.mean((pred_norm - dT_target_norm) ** 2)
            loss = loss + lam_d * ld
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        with torch.no_grad():
            T_cur_s.copy_(T_new.detach().clamp(min=15.0, max=4000.0))
            if use_wfl:
                sum_wfl_s.add_(lw.detach())
            if use_data:
                sum_data_s.add_(ld.detach())

    start = 0
    if entry['graph'] is None:
        # 3 real warmup steps (side stream), each applied by the eager
        # optimizer; then record the graph (capture does not execute).
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        for step in range(3):
            _fill_step_inputs(step)
            with torch.cuda.stream(side):
                optim.zero_grad(set_to_none=True)
                fb_body()
            torch.cuda.current_stream().wait_stream(side)
            optim.step()
            sched.step()

        if _GRAPH_POOL is None:
            _GRAPH_POOL = torch.cuda.graph_pool_handle()
        gph = torch.cuda.CUDAGraph()
        optim.zero_grad(set_to_none=True)
        with torch.cuda.graph(gph, pool=_GRAPH_POOL):
            fb_body()
        entry['graph'] = gph
        entry['grads'] = [p.grad for p in model.parameters()]
        start = 3

    gph = entry['graph']
    for step in range(start, n_steps):
        _fill_step_inputs(step)
        gph.replay()
        # rebind: replay wrote THIS sim's capture-time grad buffers
        for p, gbuf in zip(model.parameters(), entry['grads']):
            p.grad = gbuf
        optim.step()
        sched.step()

    sum_wfl = float(sum_wfl_s.item()) if use_wfl else 0.0
    sum_data = float(sum_data_s.item()) if use_data else 0.0
    nd = max(n_steps, 1)
    return ((lam_w * sum_wfl + lam_d * sum_data) / nd,
            sum_data / nd, sum_wfl / nd, n_steps)


# --------------------------------------------------------------------
def train_one_sim(model, optim, sched, args, stats, statics, sim_data,
                  sk, wfl_cache, wfl_class, mse_loss_fn, device):
    """Rollout K=1 BPTT through one sim.

    Returns (avg_total, avg_data, avg_wfl, n_steps_done) -- data and wfl are
    the *unweighted* per-step loss values; total is the weighted sum that was
    actually backpropped.
    """
    st = statics[sk]
    sd = sim_data[sk]
    n_steps = sd['n_steps']
    T_ic = sd['T_initial']
    T_all = sd.get('T_all', None)        # only present in rollout_gt mode
    hf_all = sd['heat_source_all']
    dt_arr = sd['dt_array']

    use_data = args.lambda_data > 0.0
    use_wfl  = args.lambda_wfl  > 0.0

    if use_wfl and sk not in wfl_cache:
        wfl_cache[sk] = wfl_class(
            st['coords_np'], st['elements_np'], device=device,
            dtype=torch.float32, verbose=False,
        )
    wfl_op = wfl_cache.get(sk, None)

    Tm  = float(stats['T']['mean']);   Ts  = float(stats['T']['std'])
    dTm = float(stats['dT']['mean']);  dTs = float(stats['dT']['std'])
    hfm = float(stats['heat_flux']['mean']); hfs = float(stats['heat_flux']['std'])

    edge_index = st['edge_index']
    pos = st['pos']
    is_b = st['is_boundary']
    ms_edges = st['ms_edges']
    ms_ids = st['ms_ids']

    # FAST: upload the whole per-sim GRF sequence to the GPU ONCE, then index
    # on-device each step (removes one numpy->GPU host copy per step). Values
    # are identical fp32 to the original per-slice upload.
    hf_all_dev = torch.from_numpy(hf_all).to(device, non_blocking=True)   # (n_steps+1, N)
    T_all_dev = None
    if use_data and T_all is not None:
        T_all_dev = torch.from_numpy(T_all).to(device, non_blocking=True)

    T_current = torch.from_numpy(T_ic).to(device)            # (N,) physical

    # FAST: accumulate scalar losses on-device; sync (.item()) once per sim
    # instead of 1-3 host syncs per step. Training math is unchanged.
    sum_tot_t  = torch.zeros((), device=device)
    sum_data_t = torch.zeros((), device=device)
    sum_wfl_t  = torch.zeros((), device=device)
    n_done = 0
    for step in range(n_steps):
        hf_phys = hf_all_dev[step + 1]
        dt_val = float(dt_arr[step])

        T_norm = (T_current - Tm) / Ts
        hf_norm = (hf_phys - hfm) / hfs
        x = torch.stack([T_norm, is_b, hf_norm], dim=1)       # (N, 3)
        T_in = T_current.unsqueeze(-1)                        # (N, 1)

        optim.zero_grad(set_to_none=True)
        pred_norm = model(x, edge_index, pos, T_in, ms_edges, ms_ids)   # (N,)
        dT_pred_phys = pred_norm * dTs + dTm
        T_new = T_current + dT_pred_phys

        ld = torch.zeros((), device=device)
        lw = torch.zeros((), device=device)
        if use_data:
            # Target dT brings T_current (autoregressive state) to T_gt[step+1].
            # Equivalent to mse(T_new, T_gt[step+1]) up to a 1/dTs**2 scale --
            # evaluates the same rollout transition (T_current -> T_new) that
            # WFL does, just with a data-residual instead of physics-residual.
            T_gt_next = T_all_dev[step + 1]
            dT_target_norm = (T_gt_next - T_current - dTm) / dTs
            ld = mse_loss_fn(pred_norm, dT_target_norm)
        if use_wfl:
            lw = wfl_op.compute(
                T_new=T_new,
                T_old=T_current,
                dt_scalar=dt_val,
                heat_source=hf_phys,
                normalize=False,
                reduction='mse',
            )
        loss = args.lambda_data * ld + args.lambda_wfl * lw
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optim.step()
        sched.step()

        sum_tot_t  += loss.detach()
        if use_data:
            sum_data_t += ld.detach()
        if use_wfl:
            sum_wfl_t  += lw.detach()
        n_done += 1

        # Truncate gradient chain (K=1) and clamp for numerical safety
        T_current = T_new.detach().clamp(min=15.0, max=4000.0)

    nd = max(n_done, 1)
    return (float(sum_tot_t.item()) / nd,
            float(sum_data_t.item()) / nd,
            float(sum_wfl_t.item()) / nd,
            n_done)


# --------------------------------------------------------------------
def main():
    args = parse_args()
    if args.rollout_gt and args.grf_mode:
        raise SystemExit("Use --rollout_gt OR --grf_mode (not both).")
    if not args.rollout_gt and not args.grf_mode:
        raise SystemExit("Specify --rollout_gt or --grf_mode.")
    if args.lambda_data > 0.0 and not args.rollout_gt:
        raise SystemExit("--lambda_data > 0 requires --rollout_gt "
                         "(GT temperature sequence is needed for the MSE target).")
    if args.lambda_data == 0.0 and args.lambda_wfl == 0.0:
        raise SystemExit("Both lambda_data and lambda_wfl are 0 -- nothing to optimize.")
    if getattr(args, 'cuda_graph_step', False) and \
            getattr(args, 'cuda_graph_fwdbwd', False):
        raise SystemExit("--cuda_graph_step and --cuda_graph_fwdbwd are "
                         "mutually exclusive")
    if getattr(args, 'cuda_graph_step', False) or \
            getattr(args, 'cuda_graph_fwdbwd', False):
        if args.compile:
            raise SystemExit("--cuda_graph* captures the EAGER step; "
                             "drop --compile (triton launcher is not "
                             "capture-safe on Windows).")
    if getattr(args, 'cuda_graph_step', False) and args.lambda_data > 0.0:
        raise SystemExit("--cuda_graph_step supports WFL-only; use "
                         "--cuda_graph_fwdbwd for lambda_data > 0.")
    if getattr(args, 'no_cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = False
        print("[ablation] cudnn.benchmark: OFF (original-script condition)")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    print("[args]")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")

    device = torch.device(args.device)

    # FAST: TF32 matmul (default on). Only matmul precision changes; standard
    # for fp32 GNN/MLP training and applied equally to both benchmark configs.
    if not args.no_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("[fast] TF32 matmul: ON (use --no_tf32 for bit-exact fp32)")
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        print("[fast] TF32 matmul: OFF (bit-exact fp32)")

    # ---- norm stats ----
    norm_path = os.path.join(args.checkpoint_dir, 'norm_params.json')
    if os.path.exists(norm_path):
        stats = load_norm_stats(norm_path)
        print(f"[norm] loaded {norm_path}")
    else:
        if args.physics_norm:
            # physics_norm is data-independent, so compute_norm_stats() output
            # would be discarded anyway -- skip it and do NOT read train ground
            # truth. This lets --train_path be a mesh-only GRF file (no
            # outputs/temperature), which is the whole point of grf_mode.
            T_span = float(args.T_clamp_upper - args.T_amb)
            Q_span = float(args.Q_max - args.Q_min)
            stats = {
                'T':         {'mean': float(args.T_amb), 'std': T_span},
                'dT':        {'mean': 0.0,                'std': float(args.dT_phys_scale)},
                'heat_flux': {'mean': float(args.Q_min),  'std': Q_span},
            }
            print(f"[norm] physics_norm (data-independent; train GT not read):")
            print(f"  T:  (T - {args.T_amb}) / {T_span}")
            print(f"  dT: dT / {args.dT_phys_scale}")
            print(f"  hf: (hf - {args.Q_min}) / {Q_span}   (min-max -> [0,1])")
        else:
            stats = compute_norm_stats(args.train_path)
        save_norm_stats(stats, norm_path)
        print(f"[norm] saved   {norm_path}")

    # ---- static graphs ----
    statics, sim_keys = load_static_caches(
        args.train_path, args.dim, args.num_mesh_levels, device)
    print(f"[statics] {len(sim_keys)} train sims loaded")

    # ---- rollout data buffer ----
    if args.rollout_gt:
        sim_data = load_h5_rollout_data(args.train_path, sim_keys)
        n_total_steps = sum(sd['n_steps'] for sd in sim_data.values())
        print(f"[rollout-gt] total {n_total_steps:,} steps across "
              f"{len(sim_keys)} sims")
    else:
        sim_data = None      # built per-epoch by regenerate_grf_data
        n_total_steps = args.grf_steps * len(sim_keys)
        print(f"[grf-mode] {len(sim_keys)} sims x {args.grf_steps} steps = "
              f"{n_total_steps:,} steps/epoch")

    # ---- BSMS fiber normalization (optional) ----
    if args.bsms_normalize_fiber and args.bsms_normalize_fiber_dT_only:
        raise SystemExit("--bsms_normalize_fiber and --bsms_normalize_fiber_dT_only "
                         "are mutually exclusive.")
    norm_geom = args.bsms_normalize_fiber
    norm_dT   = args.bsms_normalize_fiber or args.bsms_normalize_fiber_dT_only

    fiber_stats = None
    T_scale_fiber = None
    if norm_geom:
        fiber_stats = precompute_fiber_stats(
            statics, sim_keys, args.num_mesh_levels, device)
        gs = fiber_stats[0]
        print(f"[fiber-norm] geom: global pool dx/dy/dist stats (every level):")
        print(f"  xy_std=({gs['xy_std'][0]:.3f}, {gs['xy_std'][1]:.3f})  "
              f"dist={gs['dist_mean']:.3f} +/- {gs['dist_std']:.3f}")
    else:
        print("[fiber-norm] geom: RAW (dx/dy/dist not normalized)")

    if norm_dT:
        if args.physics_norm:
            T_scale_fiber = float(args.T_clamp_upper - args.T_amb)
            print(f"[fiber-norm] spatial dT scale: T_span={T_scale_fiber:.1f} "
                  f"(physics_norm)")
        else:
            T_scale_fiber = float(stats['T']['std'])
            print(f"[fiber-norm] spatial dT scale: T_std={T_scale_fiber:.3f} "
                  f"(z-score default)")
    else:
        print("[fiber-norm] spatial dT: RAW (not normalized)")

    # ---- model ----
    model = BSMSNet(
        input_dim_nodes=3, output_dim=1,
        hidden_dim=args.hidden_dim,
        num_layers_encoder=args.num_layers_encoder,
        num_layers_decoder=args.num_layers_decoder,
        num_mesh_levels=args.num_mesh_levels,
        num_layers_bistride=args.num_layers_bistride,
        pos_dim=args.dim,
        activation=args.activation,
        fiber_stats_per_level=fiber_stats,
        T_scale=T_scale_fiber,
    ).to(device)
    n_params = count_params(model)
    print(f"[model] BSMSNet hidden={args.hidden_dim} unet_depth={args.num_mesh_levels} "
          f"params={n_params:,}")

    if args.compile:
        try:
            ckw = ({} if args.compile_mode == 'default'
                   else {'mode': args.compile_mode})
            model = torch.compile(model, dynamic=True, **ckw)
            print(f"[fast] torch.compile(dynamic=True, "
                  f"mode={args.compile_mode}): ON")
        except Exception as e:
            print(f"[fast] torch.compile unavailable ({e}); continuing eager")

    adam_kw = {'fused': True} if getattr(args, 'fused_adam', False) else {}
    if adam_kw:
        print("[fast] AdamW(fused=True): ON (accumulation-order-level "
              "difference vs foreach; NOT bit-exact)")
    t_max_steps = args.lr_T_max * n_total_steps
    lr_min_ratio = args.lr_min / args.lr
    if getattr(args, 'cuda_graph_step', False):
        # Capturable AdamW: lr lives in a persistent 0-dim GPU tensor that
        # the captured graph reads; GraphLR fills it in-place each step with
        # the exact lr sequence LambdaLR would produce.
        lr_buf = torch.full((), args.lr, device=device)
        optim = torch.optim.AdamW(model.parameters(), lr=lr_buf,
                                  betas=(args.beta1, args.beta2),
                                  weight_decay=args.weight_decay,
                                  capturable=True, **adam_kw)
        sched = GraphLR(lr_buf, args.lr, t_max_steps, lr_min_ratio)
        print("[fast] cuda_graph_step: AdamW(capturable=True) + GraphLR")
    else:
        optim = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  betas=(args.beta1, args.beta2),
                                  weight_decay=args.weight_decay, **adam_kw)
        sched = torch.optim.lr_scheduler.LambdaLR(
            optim,
            lr_lambda=lambda step: cosine_then_const_factor(step, t_max_steps, lr_min_ratio)
        )
    print(f"[lr-sched] cosine -> {args.lr_min:.0e} over {t_max_steps:,} steps "
          f"(={args.lr_T_max} epochs x {n_total_steps:,}), then const")

    # ---- WFL operator cache (keyed by sim_key) ----
    if getattr(args, 'cuda_graph_step', False) or \
            getattr(args, 'cuda_graph_fwdbwd', False):
        if args.dim == 3:
            from weak_form_loss_3d import WeakFormLossGraph as wfl_class
            print("[fast] cuda_graph_step (3D): whole-step manual CUDA "
                  "graph (eager aten kernels; Tet4 WFL, prefilled dt)")
        else:
            from weak_form_loss import WeakFormLossGraph as wfl_class
            print("[fast] cuda_graph_step: whole-step manual CUDA graph "
                  "(eager aten kernels; graph-safe WFL core)")
    else:
        wfl_class = _import_wfl(args.dim)
    print(f"[wfl] using {wfl_class.__module__}.{wfl_class.__name__} (dim={args.dim})")
    wfl_cache = {}

    # ---- loss config ----
    mse_loss_fn = nn.MSELoss()
    print(f"[loss] lambda_data={args.lambda_data}  lambda_wfl={args.lambda_wfl}")

    # ---- resume ----
    start_epoch = 1
    best_val = float('inf')
    best_epoch = 0
    resumed = False
    resume_ckpt_epoch = 0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck['model'])
        optim.load_state_dict(ck['optim'])
        # Cross-resume normalization: load_state_dict REPLACES param_group
        # hyperparams (incl. the 'capturable' flag) and keeps 'step' state on
        # whatever device the ckpt used. Force the loaded optimizer into the
        # mode THIS run needs.
        if getattr(args, 'cuda_graph_step', False):
            for pg in optim.param_groups:
                pg['capturable'] = True
                pg['lr'] = lr_buf          # persistent GPU lr tensor
            for st_o in optim.state.values():
                s = st_o.get('step')
                if torch.is_tensor(s) and not s.is_cuda:
                    st_o['step'] = s.to(device)
        else:
            for pg in optim.param_groups:
                pg['capturable'] = False
                if torch.is_tensor(pg.get('lr')):
                    pg['lr'] = float(pg['lr'])
            for st_o in optim.state.values():
                s = st_o.get('step')
                if torch.is_tensor(s) and s.is_cuda:
                    st_o['step'] = s.cpu()
        sd_sched = ck['sched']
        if not getattr(args, 'cuda_graph_step', False) and \
                'n' in sd_sched and 'last_epoch' not in sd_sched:
            # Cross-resume (GraphLR ckpt -> LambdaLR): synthesize the fields
            # LambdaLR.load_state_dict requires.
            sd_sched = {'last_epoch': int(sd_sched['n']),
                        'lr_lambdas': [None] * len(sched.lr_lambdas),
                        '_step_count': int(sd_sched['n']) + 1}
        sched.load_state_dict(sd_sched)
        start_epoch = ck['epoch'] + 1
        best_val = ck.get('best_val', float('inf'))
        resumed = True
        resume_ckpt_epoch = ck['epoch']
        print(f"[resume] from {args.resume} epoch {resume_ckpt_epoch}, best={best_val:.4f}")
        # GRF partial-refresh fix: rebuild sim_data bit-exactly from the
        # checkpoint's provenance so the resumed run continues the SAME data
        # sequence the continuous run would have used.
        if args.grf_mode and ck.get('grf_provenance'):
            sim_data = rebuild_grf_from_provenance(
                args, statics, sim_keys, ck['grf_provenance'])

    # ---- csv log ----
    csv_path = os.path.join(args.checkpoint_dir, 'training_log.csv')
    if not os.path.exists(csv_path):
        with open(csv_path, 'w') as f:
            f.write('epoch,loss_total,loss_data,loss_wfl,'
                    'val_rollout_mse,lr,epoch_time,is_best\n')

    # ---- .sta status log (machine info, per-epoch timing, resume history) ----
    sta_f = _open_sta(args, start_epoch, resumed, resume_ckpt_epoch, best_val)
    last_epoch = start_epoch - 1   # tracks last completed epoch for SESSION END
    end_reason = 'unknown'

    grf_prefetcher = None
    if args.grf_mode and getattr(args, 'prefetch_grf', False):
        grf_prefetcher = GRFPrefetcher(args, statics, sim_keys)
        print("[fast] GRF prefetch: ON (epoch N+1 generated during epoch N; "
              "arrays bit-identical)")

    try:
        # ---- training loop ----
        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            t_start = time.time()

            if args.grf_mode:
                if grf_prefetcher is not None:
                    sim_data = grf_prefetcher.get(sim_data, epoch)
                    if epoch + 1 <= args.epochs:
                        grf_prefetcher.start(sim_data, epoch + 1)
                else:
                    sim_data = regenerate_grf_data(
                        args, statics, sim_keys, sim_data, epoch)

            L_tot_sum = 0.0
            L_data_sum = 0.0
            L_wfl_sum = 0.0
            n_sim = 0
            pbar = tqdm(sim_keys, desc=f'ep {epoch}/{args.epochs}', leave=False, ncols=100)
            for sk in pbar:
                if getattr(args, 'cuda_graph_step', False):
                    avg_tot, avg_data, avg_wfl, n_done = train_one_sim_graph(
                        model, optim, sched, args, stats, statics, sim_data,
                        sk, wfl_cache, wfl_class, device)
                elif getattr(args, 'cuda_graph_fwdbwd', False):
                    avg_tot, avg_data, avg_wfl, n_done = \
                        train_one_sim_graph_fwdbwd(
                            model, optim, sched, args, stats, statics,
                            sim_data, sk, wfl_cache, wfl_class, device)
                else:
                    avg_tot, avg_data, avg_wfl, n_done = train_one_sim(
                        model, optim, sched, args, stats, statics, sim_data,
                        sk, wfl_cache, wfl_class, mse_loss_fn, device)
                if getattr(args, 'abort_on_nan', False) and not math.isfinite(avg_tot):
                    print(f"[abort] non-finite loss (L_tot={avg_tot}) at sim {sk}, "
                          f"epoch {epoch}; stopping to avoid wasted time.", flush=True)
                    _close_sta(sta_f, 'aborted (non-finite loss)',
                               last_epoch, best_val, best_epoch)
                    sys.exit(3)
                L_tot_sum  += avg_tot
                L_data_sum += avg_data
                L_wfl_sum  += avg_wfl
                n_sim += 1
                if n_sim % 5 == 0:
                    pbar.set_postfix({
                        'L': f'{L_tot_sum/n_sim:.3e}',
                        'lr': f'{optim.param_groups[0]["lr"]:.2e}',
                    })

            denom = max(n_sim, 1)
            L_tot  = L_tot_sum  / denom
            L_data = L_data_sum / denom
            L_wfl  = L_wfl_sum  / denom
            ep_time = time.time() - t_start
            cur_lr = float(optim.param_groups[0]['lr'])   # float or 0-dim tensor

            # ---- val ----
            val_mse = float('nan')
            if (not args.skip_val) and epoch % args.val_every == 0:
                val_mse = rollout_validate(
                    model, args.val_path, stats, device,
                    dim=args.dim, num_pooling_layers=args.num_mesh_levels,
                    desc=f'val ep{epoch}',
                )

            is_best = (not np.isnan(val_mse)) and val_mse < best_val
            if is_best:
                best_val = val_mse
                best_epoch = epoch

            print(f"epoch {epoch:3d} | L_tot={L_tot:.3e}  "
                  f"L_data={L_data:.3e}  L_wfl={L_wfl:.3e} | "
                  f"val_rollout_mse={val_mse:.3f} | lr={cur_lr:.2e} | "
                  f"{ep_time:.1f}s {'*' if is_best else ''}")

            with open(csv_path, 'a') as f:
                f.write(f'{epoch},{L_tot:.6e},{L_data:.6e},{L_wfl:.6e},'
                        f'{val_mse:.6e},{cur_lr:.6e},'
                        f'{ep_time:.1f},{int(is_best)}\n')

            _log_sta_epoch(sta_f, epoch, L_tot, L_data, L_wfl,
                           val_mse, cur_lr, ep_time, is_best)
            last_epoch = epoch

            if epoch % args.save_every == 0:
                ckpt = {
                    'epoch': epoch, 'model': model.state_dict(),
                    'optim': optim.state_dict(), 'sched': sched.state_dict(),
                    'best_val': best_val, 'args': vars(args),
                }
                if args.grf_mode and sim_data:
                    # tiny; enables bit-exact GRF data reconstruction on resume
                    ckpt['grf_provenance'] = {
                        sk: (sim_data[sk].get('ic_epoch'),
                             sim_data[sk].get('heat_epoch'))
                        for sk in sim_keys}
                _atomic_torch_save(ckpt, os.path.join(args.checkpoint_dir, 'latest.pt'))
                if is_best:
                    _atomic_torch_save(ckpt, os.path.join(args.checkpoint_dir, 'best.pt'))
                # Per-epoch immutable snapshot -- lets us rollback to any specific
                # epoch even if latest.pt was overwritten by a worse run. ~8 MB
                # each on BSMS-2D, 40 epochs → ~340 MB per experiment.
                _atomic_torch_save(
                    ckpt,
                    os.path.join(args.checkpoint_dir, f'epoch_{epoch:03d}.pt'))

            if _shutdown_requested:
                print(f"[shutdown] checkpoint at epoch {epoch} flushed; exiting cleanly",
                      flush=True)
                end_reason = 'SIGTERM/SIGINT'
                sys.exit(0)

        end_reason = 'completed'
        print(f"\n[done] best val_rollout_mse = {best_val:.4f} °C^2")
    except SystemExit:
        # graceful shutdown via sys.exit(0) -- preserve end_reason set above
        raise
    except BaseException as exc:
        end_reason = f'crashed ({type(exc).__name__}: {str(exc)[:120]})'
        raise
    finally:
        _close_sta(sta_f, end_reason, last_epoch, best_val, best_epoch)


if __name__ == '__main__':
    main()
