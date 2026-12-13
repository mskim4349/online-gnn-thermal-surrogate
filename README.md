# Label-free online training of GNN thermal surrogates

Reference implementation for:

> Myung-Sung Kim and Hayoung Chung, "Label-Free Online Training of GNN
> Surrogates for Transient Heat Transfer with a Moving Heat Source,"
> *Applied Thermal Engineering* (under review), 2026.

Companion repository: [`transient-heat-transfer-fem`](https://github.com/mskim4349/transient-heat-transfer-fem)
— the FEM dataset generator used to produce the training and validation data.

Project page with figures and videos: <https://mskim4349.github.io/research/ai/>

A Bi-Stride Multi-Scale Graph Neural Network (BSMS-GNN) surrogate for transient
line-heating (flame / weld) heat conduction on steel plates, in 2D and 3D. The
surrogate predicts the full nodal temperature field autoregressively over time
and runs two to three orders of magnitude faster than the finite-element solver
it replaces.

The distinguishing feature of this release is **label-free training**: the model
can be trained directly on the discrete PDE residual of the heat equation
(a weak-form / physics loss), so that no pre-computed FEM temperature labels are
required. Supervised (data) and mixed configurations are also supported for
comparison.

This repository contains the training, inference, and benchmarking code, trained
checkpoints, and small sample datasets. It does **not** contain the FEM solver:
the datasets are generated separately (see [Data](#data)).

## What's included

```
src/                     all source (flat package, imports are sibling-relative)
  model_bsms.py          BSMSNet: the BSMS-GNN architecture
  bsms_graph.py          bi-stride multi-scale graph construction
  dataset.py             normalization statistics for the HDF5 datasets
  dataset_bsms.py        multi-scale graph precomputation per simulation
  weak_form_loss.py      discrete PDE-residual (weak-form) loss, 2D
  weak_form_loss_3d.py   discrete PDE-residual (weak-form) loss, 3D
  grf_generator.py       Gaussian-random-field online sample generation
  waypoint_generator.py  moving heat-source path parameterization
  physics_material.py    temperature-dependent steel properties
  train_common.py        shared trainer helpers (LR schedule, rollout validation)
  train_singlestep.py    single-step training (supervised / data)
  train_rollout.py       rollout training (weak-form / GRF, label-free)
  inference_bsms.py      autoregressive rollout inference (+ optional XDMF)
  benchmark_inference_time.py  per-step timing benchmark
checkpoints/
  bsms_2d_grf/           2D model (Online Path-GRF, label-free), best.pt + norm_params.json
  bsms_3d_grf/           3D model (Online Path-GRF, label-free)
sample_data/
  sample_2d.h5           one 2D simulation, first 80 steps (for a runnable demo)
  sample_3d.h5           one 3D simulation, first 80 steps
```

## Requirements

Python 3.11+ with PyTorch and PyTorch Geometric. Install PyTorch and PyG first,
following their official instructions for your CUDA version, then:

```bash
pip install -r requirements.txt
```

A CUDA GPU is recommended for training and for the timing benchmark; inference
and the sample demos also run on CPU. **DOLFINx, Gmsh, and Docker are not
required** — they are only used to generate FEM data (see below).

The paper's numbers were obtained with PyTorch 2.8.0 (CUDA 12.8), PyG 2.7.0,
Python 3.13, on an NVIDIA RTX 5070 Ti (16 GB).

## Quick start (no FEM data needed)

Run the shipped 2D checkpoint over the bundled sample simulation:

```bash
cd src
python inference_bsms.py \
    --checkpoint ../checkpoints/bsms_2d_grf/best.pt \
    --norm_params ../checkpoints/bsms_2d_grf/norm_params.json \
    --data_path  ../sample_data/sample_2d.h5 \
    --output_dir ../sample_data/_demo_2d \
    --dim 2 --sim_indices 0
```

The 3D equivalent uses `bsms_3d_grf`, `sample_3d.h5`, and `--dim 3`. Add
`--save_xdmf` to also write ParaView-readable fields.

## Data

Training and full validation use HDF5 datasets in which each simulation stores
the mesh (`mesh/node_coords`, `mesh/elements`, `mesh/edge_index`), the transient
temperature field (`outputs/temperature`), the moving-source heat input
(`outputs/heat_source`), the time steps (`time/dt_array`), and the
heat-source metadata. The bundled `sample_data/*.h5` files follow exactly this
layout (truncated to 80 time steps).

The paper's training sets comprise 40 simulations in 2D and 60 in 3D, each
with 10 in-distribution validation simulations.

The full datasets are not distributed here; they are generated with the
companion repository
[`transient-heat-transfer-fem`](https://github.com/mskim4349/transient-heat-transfer-fem),
which runs DOLFINx inside the `dolfinx/dolfinx:stable` Docker image and needs no
host-side FEM installation. Its README lists the exact `generate.py` commands for
every dataset used in the paper, and its in-distribution generators use fixed
Latin-hypercube seeds, so re-running those commands reproduces the paper datasets
sample-for-sample. The surrogate here simply reads the HDF5 files it produces.

## Training

All configurations in the paper use the same optimized launch flags, referred to
below as the **capture config**: `--cuda_graph_fwdbwd --no_cudnn_benchmark
--no_tf32` (manual CUDA-graph capture of the fwd/bwd step; deterministic).

Supervised baseline (Offline SD) — trains on FEM temperature labels:

```bash
cd src
python train_singlestep.py \
    --train_path <train.h5> --val_path <val.h5> \
    --checkpoint_dir ../runs/sd --dim 2 \
    --loss_type data --epochs 40 \
    --cuda_graph_fwdbwd --no_cudnn_benchmark --no_tf32
```

Label-free, online GRF (Online Path-GRF) — the proposed configuration, trains on
the discrete PDE residual with on-the-fly Gaussian-random-field samples and
needs no FEM labels:

```bash
cd src
python train_rollout.py \
    --train_path <train.h5> --val_path <val.h5> \
    --checkpoint_dir ../runs/grf --dim 2 \
    --grf_mode --prefetch_grf --grf_seed 42 --grf_steps 849 --grf_dt 0.1 \
    --lambda_wfl 1.0 --physics_norm --T_amb 25 --T_clamp_upper 1450 \
    --dT_phys_scale 1.0 --Q_min 0.0 --Q_max 0.8 --epochs 40 \
    --lr 1e-4 --lr_min 1e-6 --lr_T_max 20 --weight_decay 1e-4 --grad_clip 100.0 \
    --cuda_graph_fwdbwd --no_cudnn_benchmark --no_tf32 --abort_on_nan
```

For 3D, pass `--dim 3` and use `--Q_max 1.12` (the 3D heat-input scale). The
label-free rollout with ground-truth weak-form (Offline RPR) is obtained from
the same script with `--rollout_gt --lambda_data 0.0 --lambda_wfl 1.0` instead of
`--grf_mode`. See `python train_rollout.py --help` for the full option list.

## Inference timing benchmark

```bash
cd src
python benchmark_inference_time.py \
    --dim 2 --cuda_graph \
    --checkpoint ../checkpoints/bsms_2d_grf/best.pt \
    --norm_params ../checkpoints/bsms_2d_grf/norm_params.json \
    --data_path <val.h5> --output_dir ../runs/bench_2d --split val
```

`--cuda_graph` enables the CUDA-graph forward pass used for the per-step times
reported in the paper. Drop it to measure the plain eager forward pass.

## Checkpoints

Each checkpoint directory holds `best.pt` (model weights + the training args
needed to reconstruct the network shape) and `norm_params.json` (the temperature
/ heat-flux normalization statistics). The inference and benchmark scripts
auto-detect the normalization options from `best.pt`, so you only need to point
them at these two files. Both released checkpoints are the label-free
Online Path-GRF models (728,449 parameters in 2D, 729,089 in 3D).

Note on provenance: the released `best.pt` files were trained with an earlier
revision of `train_rollout.py` that predates the capture-config launch flags,
so those flag names do not appear in the `args` dict stored inside the
checkpoints. The flags configure how the training step is launched and are
read from the command line, not from checkpoints; inference and benchmarking
with these files are unaffected.

## License and citation

Code, checkpoints, and sample data are released under the MIT License
(`LICENSE`). The BSMS-GNN method and code attribution (parts of
`src/model_bsms.py` are adapted from the authors' Apache-2.0 reference
implementation) and the licenses of runtime dependencies are recorded in
`THIRD_PARTY.md`. If you use this software, please
cite it and the associated paper as described in `CITATION.cff`.
