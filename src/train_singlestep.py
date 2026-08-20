"""BSMS single-step training with 3 loss-type options + rollout val.

Loss types:
    --loss_type data       : MSE on dT_norm (single-step supervised)
    --loss_type data_wfl   : λ_data * MSE + λ_wfl * WeakFormLoss
    --loss_type wfl        : WeakFormLoss only (no GT dT signal)

Validation (always autoregressive rollout in physical units, °C^2).

All hyperparameters at sensible defaults; see argparse for overrides.
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

torch.backends.cudnn.benchmark = True

from dataset import compute_norm_stats, save_norm_stats, load_norm_stats
from dataset_bsms import SingleStepDatasetBSMS, SimStaticBSMS
from model_bsms import BSMSNet, count_params
from weak_form_loss import WeakFormLoss
from train_common import (rollout_validate, cosine_then_const_factor,
                          GraphLR, precompute_fiber_stats)


# --------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--train_path', required=True)
    p.add_argument('--val_path', required=True)
    p.add_argument('--checkpoint_dir', required=True)

    p.add_argument('--loss_type', choices=['data', 'data_wfl', 'wfl'],
                   default='data')
    p.add_argument('--lambda_data', type=float, default=1.0)
    p.add_argument('--lambda_wfl', type=float, default=1.0)

    p.add_argument('--dim', type=int, default=2, choices=[2, 3])
    p.add_argument('--hidden_dim', type=int, default=128)
    p.add_argument('--num_mesh_levels', type=int, default=2)
    p.add_argument('--num_layers_encoder', type=int, default=2)
    p.add_argument('--num_layers_decoder', type=int, default=2)
    p.add_argument('--num_layers_bistride', type=int, default=2)
    p.add_argument('--activation', default='gelu', choices=['gelu', 'relu', 'silu'])

    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--lr_min', type=float, default=1e-6)
    p.add_argument('--lr_T_max', type=int, default=20)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--beta1', type=float, default=0.9)
    p.add_argument('--beta2', type=float, default=0.999)
    p.add_argument('--grad_clip', type=float, default=100.0)

    p.add_argument('--save_every', type=int, default=1)
    p.add_argument('--val_every', type=int, default=1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--resume', default=None)

    # Physics-based normalization (data-independent)
    p.add_argument('--physics_norm', action='store_true',
                   help='Override z-score with physics norm: T->(T-T_amb)/(T_clamp-T_amb), '
                        'hf->(hf-Q_min)/(Q_max-Q_min), dT->dT/dT_phys_scale.')
    p.add_argument('--T_amb', type=float, default=25.0)
    p.add_argument('--T_clamp_upper', type=float, default=1450.0)
    p.add_argument('--dT_phys_scale', type=float, default=1.0,
                   help='dT normalization scale (1.0 = paper setting).')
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
    p.add_argument('--cuda_graph_fwdbwd', action='store_true',
                   help='ABLATION V2: capture ONLY fwd+loss+backward+clip as '
                        'a CUDA graph; run a STOCK AdamW (capturable=False) '
                        'and LambdaLR eagerly outside the graph. Removes the '
                        'capturable-AdamW arithmetic difference (fp32-GPU '
                        'bias correction) while keeping most of the launch '
                        'saving.')
    p.add_argument('--no_cudnn_benchmark', action='store_true',
                   help='ABLATION: force cudnn.benchmark OFF (original '
                        'scripts never enabled it).')
    p.add_argument('--capturable_adam', action='store_true',
                   help='ABLATION V2b: EAGER training but with '
                        'AdamW(capturable=True) + GraphLR (isolates the '
                        'capturable arithmetic without any CUDA graph).')
    p.add_argument('--cuda_graph_step', action='store_true',
                   help='Capture the full training step (model fwd + MSE + '
                        'backward + clip + AdamW.step) as one manual CUDA '
                        'graph per sim and replay it. Because the (sim, step) '
                        'order is globally shuffled, each sim gets its OWN '
                        'graph mempool (replay order across graphs is random, '
                        'so pools cannot be shared). loss_type=data only; '
                        'incompatible with --compile. Sample order, data and '
                        'math are unchanged; AdamW(capturable=True) is an '
                        'ulp-level kernel-path difference.')

    return p.parse_args()




# --------------------------------------------------------------------
def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    print("[args]")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")

    # ---- norm stats ----
    norm_path = os.path.join(args.checkpoint_dir, 'norm_params.json')
    if os.path.exists(norm_path):
        stats = load_norm_stats(norm_path)
        print(f"[norm] loaded {norm_path}")
    else:
        stats = compute_norm_stats(args.train_path)
        if args.physics_norm:
            T_span = float(args.T_clamp_upper - args.T_amb)
            Q_span = float(args.Q_max - args.Q_min)
            stats = {
                'T':         {'mean': float(args.T_amb), 'std': T_span},
                'dT':        {'mean': 0.0,                'std': float(args.dT_phys_scale)},
                'heat_flux': {'mean': float(args.Q_min),  'std': Q_span},
            }
            print(f"[norm] physics_norm overrides:")
            print(f"  T:  (T - {args.T_amb}) / {T_span}")
            print(f"  dT: dT / {args.dT_phys_scale}")
            print(f"  hf: (hf - {args.Q_min}) / {Q_span}")
        save_norm_stats(stats, norm_path)
        print(f"[norm] saved   {norm_path}")

    # ---- dataset ----
    train_ds = SingleStepDatasetBSMS(args.train_path, stats, dim=args.dim,
                                     num_pooling_layers=args.num_mesh_levels)

    # ---- model ----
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

    # ---- BSMS fiber normalization (optional) ----
    if args.bsms_normalize_fiber and args.bsms_normalize_fiber_dT_only:
        raise SystemExit("--bsms_normalize_fiber and --bsms_normalize_fiber_dT_only "
                         "are mutually exclusive.")
    norm_geom = args.bsms_normalize_fiber
    norm_dT   = args.bsms_normalize_fiber or args.bsms_normalize_fiber_dT_only

    fiber_stats = None
    T_scale_fiber = None
    if norm_geom:
        # Build statics dict in the format precompute expects
        statics_dict = {
            sk: {
                'pos': train_ds.statics[sk].coords_raw,
                'ms_edges': train_ds.statics[sk].ms_edges,
                'ms_ids':   train_ds.statics[sk].ms_ids,
            }
            for sk in train_ds.sim_keys
        }
        fiber_stats = precompute_fiber_stats(
            statics_dict, train_ds.sim_keys, args.num_mesh_levels, device)
        gs = fiber_stats[0]
        print(f"[fiber-norm] geom: global pool dx/dy/dist stats (every level):")
        print(f"  xy_std=({gs['xy_std'][0]:.3f}, {gs['xy_std'][1]:.3f})  "
              f"dist={gs['dist_mean']:.3f} +/- {gs['dist_std']:.3f}")
    else:
        print("[fiber-norm] geom: RAW (dx/dy/dist not normalized)")

    if norm_dT:
        if args.physics_norm:
            T_scale_fiber = float(args.T_clamp_upper - args.T_amb)
            print(f"[fiber-norm] spatial dT scale: T_span={T_scale_fiber:.1f} (physics_norm)")
        else:
            T_scale_fiber = float(stats['T']['std'])
            print(f"[fiber-norm] spatial dT scale: T_std={T_scale_fiber:.3f} (z-score default)")
    else:
        print("[fiber-norm] spatial dT: RAW (not normalized)")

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
            model = torch.compile(model, dynamic=True)
            print("[fast] torch.compile(dynamic=True): ON")
        except Exception as e:
            print(f"[fast] torch.compile unavailable ({e}); continuing eager")

    # FAST: cache each sim's static graph tensors on the GPU ONCE so the inner
    # loop never re-uploads edge_index / pos / ms_edges / ms_ids (they are
    # identical for every timestep of a given sim). Values are unchanged.
    gpu_static = {}
    for sk, st in train_ds.statics.items():
        gpu_static[sk] = {
            'edge_index': st.edge_index.to(device),
            'pos':        st.coords_raw.to(device),
            'ms_edges':   [e.to(device) for e in st.ms_edges],
            'ms_ids':     [i.to(device) for i in st.ms_ids],
        }
    print(f"[fast] cached GPU statics for {len(gpu_static)} sims")

    use_graph = getattr(args, 'cuda_graph_step', False)
    use_graph_fb = getattr(args, 'cuda_graph_fwdbwd', False)
    if use_graph and use_graph_fb:
        raise SystemExit("--cuda_graph_step and --cuda_graph_fwdbwd are "
                         "mutually exclusive")
    if use_graph and args.loss_type != 'data':
        raise SystemExit("--cuda_graph_step supports --loss_type data only; "
                         "use --cuda_graph_fwdbwd for wfl/data_wfl")
    if use_graph or use_graph_fb:
        if args.compile:
            raise SystemExit("--cuda_graph* captures the EAGER step; "
                             "drop --compile")
    if getattr(args, 'no_cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = False
        print("[ablation] cudnn.benchmark: OFF (original-script condition)")

    steps_per_epoch = len(train_ds)   # batch size 1 only
    t_max_steps = args.lr_T_max * steps_per_epoch
    lr_min_ratio = args.lr_min / args.lr
    if use_graph or getattr(args, 'capturable_adam', False):
        lr_buf = torch.full((), args.lr, device=device)
        optim = torch.optim.AdamW(model.parameters(), lr=lr_buf,
                                  betas=(args.beta1, args.beta2),
                                  weight_decay=args.weight_decay,
                                  capturable=True)
        sched = GraphLR(lr_buf, args.lr, t_max_steps, lr_min_ratio)
        print("[fast] AdamW(capturable=True) + GraphLR "
              f"({'whole-step graph' if use_graph else 'EAGER (ablation V2b)'})")
    else:
        optim = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  betas=(args.beta1, args.beta2),
                                  weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.LambdaLR(
            optim,
            lr_lambda=lambda step: cosine_then_const_factor(step, t_max_steps, lr_min_ratio)
        )
    print(f"[lr-sched] cosine -> {args.lr_min:.0e} over {t_max_steps:,} steps "
          f"(={args.lr_T_max} epochs x {steps_per_epoch}), then const")

    # ---- WFL operator cache ----
    wfl_cache = {}   # sim_idx (int) -> WeakFormLoss
    if args.loss_type in ('data_wfl', 'wfl'):
        print(f"[wfl] enabled  λ_data={args.lambda_data} λ_wfl={args.lambda_wfl}")

    # ---- resume ----
    start_epoch = 1
    best_val = float('inf')
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck['model'])
        optim.load_state_dict(ck['optim'])
        # Cross-resume normalization (see train_rollout.py)
        if use_graph:
            for pg in optim.param_groups:
                pg['capturable'] = True
                pg['lr'] = lr_buf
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
        if not use_graph and 'n' in sd_sched and 'last_epoch' not in sd_sched:
            sd_sched = {'last_epoch': int(sd_sched['n']),
                        'lr_lambdas': [None] * len(sched.lr_lambdas),
                        '_step_count': int(sd_sched['n']) + 1}
        sched.load_state_dict(sd_sched)
        start_epoch = ck['epoch'] + 1
        best_val = ck.get('best_val', float('inf'))
        print(f"[resume] from {args.resume} epoch {ck['epoch']}, best={best_val:.4f}")

    # ---- csv log ----
    csv_path = os.path.join(args.checkpoint_dir, 'training_log.csv')
    if not os.path.exists(csv_path):
        with open(csv_path, 'w') as f:
            f.write('epoch,loss_total,loss_data,loss_wfl,'
                    'val_rollout_mse,lr,epoch_time,is_best\n')

    Tm = float(stats['T']['mean']);   Ts = float(stats['T']['std'])
    dTm = float(stats['dT']['mean']); dTs = float(stats['dT']['std'])

    mse_loss = nn.MSELoss()

    # --cuda_graph_step: per-sim graph cache with ONE SHARED mempool.
    # Private per-sim pools were tried first and exhausted VRAM (each pool
    # pins its own ~0.4 GB of activations; 40 sims > 16 GB -> WDDM sysmem
    # spill, ~100 ms/step). With a shared pool the allocator reuses earlier
    # graphs' regions, as in the rollout script (~max-of-graphs, not sum).
    # The documented shared-pool rule (replay in capture order) is safe to
    # relax here because every replay is SELF-CONTAINED: all pool data a
    # replay reads is written earlier in that same replay (activations:
    # fwd->bwd; grads: bwd->optimizer). Params, inputs, and accumulators
    # live outside the pool. Verified by the loss-trajectory gate.
    graph_cache = {}
    graph_pool = (torch.cuda.graph_pool_handle()
                  if (use_graph or use_graph_fb) else None)

    # ---- training loop ----
    indices = np.arange(len(train_ds))

    # Persistent accumulators, zeroed IN-PLACE each epoch: captured CUDA
    # graphs add into these exact tensor addresses, so they must never be
    # re-created once a graph has recorded them.
    L_tot_t  = torch.zeros((), device=device)
    L_data_t = torch.zeros((), device=device)
    L_wfl_t  = torch.zeros((), device=device)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        np.random.shuffle(indices)
        t_start = time.time()
        L_tot_t.zero_()
        L_data_t.zero_()
        L_wfl_t.zero_()
        n_batches = 0

        pbar = tqdm(indices, desc=f'ep {epoch}/{args.epochs}', leave=False, ncols=100)
        for idx in pbar:
            i = int(idx)
            sk = train_ds.index[i][0]
            data = train_ds[i]
            gs = gpu_static[sk]

            if use_graph_fb:
                # winning config: fwd+loss+bwd+clip captured; STOCK AdamW +
                # LambdaLR eager. Supports data / wfl / data_wfl.
                use_ld = args.loss_type in ('data', 'data_wfl')
                use_lw = args.loss_type in ('data_wfl', 'wfl')
                entry = graph_cache.get(sk)
                if entry is None:
                    entry = {
                        'graph': None, 'count': 0, 'grads': None, 'wfl': None,
                        'x': torch.empty(data.x.shape, device=device),
                        'y': torch.empty(data.y.shape, device=device),
                        'T': torch.empty(data.T_curr.shape, device=device),
                        'hf': (torch.empty(data.T_curr.shape[0],
                                           device=device) if use_lw else None),
                    }
                    if use_lw:
                        from weak_form_loss import WeakFormLossGraph
                        st_w = train_ds.statics[sk]
                        entry['wfl'] = WeakFormLossGraph(
                            st_w.coords_np, st_w.elements_np, device=device,
                            dtype=torch.float32, verbose=False,
                            use_compile=False)
                    graph_cache[sk] = entry
                entry['x'].copy_(data.x)
                entry['y'].copy_(data.y)
                entry['T'].copy_(data.T_curr)
                if use_lw:
                    entry['hf'].copy_(data.hf_next.squeeze(-1))
                    entry['wfl']._dt_buf.fill_(float(data.dt.item()))

                def _fb_body(e=entry, g=gs):
                    pred_norm = model(e['x'], g['edge_index'], g['pos'],
                                      e['T'], g['ms_edges'], g['ms_ids'])
                    loss = torch.zeros((), device=device)
                    ld = lw = None
                    if use_ld:
                        ld = mse_loss(pred_norm.unsqueeze(-1), e['y'])
                    if use_lw:
                        T_old_flat = e['T'].squeeze(-1)
                        T_new_pred = T_old_flat + (pred_norm * dTs + dTm)
                        lw = e['wfl'].compute_prefilled_dt(
                            T_new_pred, T_old_flat, e['hf'])
                    # replicate the original loss_type combination exactly
                    if args.loss_type == 'data':
                        loss = ld
                    elif args.loss_type == 'wfl':
                        loss = args.lambda_wfl * lw
                    else:
                        loss = args.lambda_data * ld + args.lambda_wfl * lw
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                   args.grad_clip)
                    with torch.no_grad():
                        L_tot_t.add_(loss.detach())
                        if ld is not None:
                            L_data_t.add_(ld.detach())
                        if lw is not None:
                            L_wfl_t.add_(lw.detach())

                if entry['graph'] is not None:
                    entry['graph'].replay()
                    # replay writes THIS sim's capture-time grad buffers;
                    # re-bind param.grad so the eager optimizer reads them
                    # (the python .grad attr still points at whichever
                    # graph's buffers were attached last)
                    for p, gbuf in zip(model.parameters(), entry['grads']):
                        p.grad = gbuf
                    optim.step()
                elif entry['count'] < 3:
                    entry['count'] += 1
                    optim.zero_grad(set_to_none=True)
                    _fb_body()
                    optim.step()
                else:
                    # final warmup executes THIS sample on a side stream;
                    # apply its step FIRST, then record the graph (capture
                    # does not execute, so no second step here).
                    side = torch.cuda.Stream()
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        optim.zero_grad(set_to_none=True)
                        _fb_body()
                    torch.cuda.current_stream().wait_stream(side)
                    optim.step()
                    g_obj = torch.cuda.CUDAGraph()
                    optim.zero_grad(set_to_none=True)
                    with torch.cuda.graph(g_obj, pool=graph_pool):
                        _fb_body()
                    entry['graph'] = g_obj
                    entry['grads'] = [p.grad for p in model.parameters()]

                sched.step()          # eager LambdaLR (every path, once)
                n_batches += 1
                if n_batches % 200 == 0:
                    pbar.set_postfix({
                        'L': f'{L_tot_t.item()/n_batches:.3e}',
                        'lr': f'{float(optim.param_groups[0]["lr"]):.2e}',
                    })
                continue

            if use_graph:
                entry = graph_cache.get(sk)
                if entry is None:
                    entry = {
                        'graph': None, 'count': 0,
                        'x': torch.empty(data.x.shape, device=device),
                        'y': torch.empty(data.y.shape, device=device),
                        'T': torch.empty(data.T_curr.shape, device=device),
                    }
                    graph_cache[sk] = entry
                entry['x'].copy_(data.x)
                entry['y'].copy_(data.y)
                entry['T'].copy_(data.T_curr)

                def _graph_body(e=entry, g=gs):
                    pred_norm = model(e['x'], g['edge_index'], g['pos'],
                                      e['T'], g['ms_edges'], g['ms_ids'])
                    ld = mse_loss(pred_norm.unsqueeze(-1), e['y'])
                    ld.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                   args.grad_clip)
                    optim.step()
                    with torch.no_grad():
                        L_tot_t.add_(ld.detach())
                        L_data_t.add_(ld.detach())

                if entry['graph'] is not None:
                    entry['graph'].replay()
                    sched.step()
                elif entry['count'] < 3:
                    entry['count'] += 1
                    optim.zero_grad(set_to_none=True)
                    _graph_body()
                    sched.step()
                else:
                    # final eager warmup on a side stream, then capture (the
                    # capture itself records without executing)
                    side = torch.cuda.Stream()
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        optim.zero_grad(set_to_none=True)
                        _graph_body()
                    torch.cuda.current_stream().wait_stream(side)
                    sched.step()
                    g_obj = torch.cuda.CUDAGraph()
                    optim.zero_grad(set_to_none=True)
                    with torch.cuda.graph(g_obj, pool=graph_pool):
                        _graph_body()
                    entry['graph'] = g_obj

                n_batches += 1
                if n_batches % 200 == 0:
                    pbar.set_postfix({
                        'L': f'{L_tot_t.item()/n_batches:.3e}',
                        'lr': f'{float(optim.param_groups[0]["lr"]):.2e}',
                    })
                continue

            # FAST: move only the per-step dynamic tensors; statics come from
            # the GPU cache built once above.
            x = data.x.to(device, non_blocking=True)
            y = data.y.to(device, non_blocking=True)
            T_in = data.T_curr.to(device, non_blocking=True)     # (N, 1) physical

            optim.zero_grad(set_to_none=True)
            pred_norm = model(x, gs['edge_index'], gs['pos'], T_in,
                              gs['ms_edges'], gs['ms_ids'])       # (N,)

            # ---- loss ----
            ld = lw = torch.zeros((), device=device)
            if args.loss_type in ('data', 'data_wfl'):
                ld = mse_loss(pred_norm.unsqueeze(-1), y)         # data MSE
            if args.loss_type in ('data_wfl', 'wfl'):
                # WeakFormLoss in physical units
                sim_i = int(data.sim_idx.item())
                if sim_i not in wfl_cache:
                    sk_w = train_ds.sim_keys[sim_i]
                    st = train_ds.statics[sk_w]
                    wfl_cache[sim_i] = WeakFormLoss(
                        st.coords_np, st.elements_np, device=device,
                        dtype=torch.float32, verbose=False,
                    )
                wfl_op = wfl_cache[sim_i]
                dT_pred_phys = pred_norm * dTs + dTm              # physical (N,)
                T_new_pred = T_in.squeeze(-1) + dT_pred_phys      # physical (N,)
                lw = wfl_op.compute(
                    T_new=T_new_pred,
                    T_old=T_in.squeeze(-1),
                    dt_scalar=float(data.dt.item()),
                    heat_source=data.hf_next.squeeze(-1).to(device, non_blocking=True),
                    normalize=False,
                    reduction='mse',
                )

            if args.loss_type == 'data':
                loss = ld
            elif args.loss_type == 'wfl':
                loss = args.lambda_wfl * lw
            else:  # data_wfl
                loss = args.lambda_data * ld + args.lambda_wfl * lw

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optim.step()
            sched.step()

            # FAST: accumulate on-device; host sync only every 200 steps for
            # the progress bar and once at epoch end.
            L_tot_t  += loss.detach()
            L_data_t += ld.detach()
            L_wfl_t  += lw.detach()
            n_batches += 1
            if n_batches % 200 == 0:
                pbar.set_postfix({
                    'L': f'{L_tot_t.item()/n_batches:.3e}',
                    'lr': f'{optim.param_groups[0]["lr"]:.2e}',
                })

        denom = max(n_batches, 1)
        L_tot  = float(L_tot_t.item())  / denom
        L_data = float(L_data_t.item()) / denom
        L_wfl  = float(L_wfl_t.item())  / denom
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

        print(f"epoch {epoch:3d} | L_tot={L_tot:.3e}  L_data={L_data:.3e}  L_wfl={L_wfl:.3e}"
              f" | val_rollout_mse={val_mse:.3f} | lr={cur_lr:.2e} | {ep_time:.1f}s "
              f"{'*' if is_best else ''}")

        with open(csv_path, 'a') as f:
            f.write(f'{epoch},{L_tot:.6e},{L_data:.6e},{L_wfl:.6e},'
                    f'{val_mse:.6e},{cur_lr:.6e},{ep_time:.1f},{int(is_best)}\n')

        if epoch % args.save_every == 0:
            ckpt = {
                'epoch': epoch, 'model': model.state_dict(),
                'optim': optim.state_dict(), 'sched': sched.state_dict(),
                'best_val': best_val, 'args': vars(args),
            }
            torch.save(ckpt, os.path.join(args.checkpoint_dir, 'latest.pt'))
            if is_best:
                torch.save(ckpt, os.path.join(args.checkpoint_dir, 'best.pt'))
            # per-epoch immutable snapshot (same policy as the rollout
            # script) so any epoch's weights can be evaluated later
            torch.save(ckpt, os.path.join(args.checkpoint_dir,
                                          f'epoch_{epoch:03d}.pt'))

    print(f"\n[done] best val_rollout_mse = {best_val:.4f} °C^2")


if __name__ == '__main__':
    main()
