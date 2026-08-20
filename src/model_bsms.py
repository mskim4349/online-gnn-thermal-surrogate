"""BSMS-GNN surrogate model.

Bi-Stride Multi-Scale GNN (Cao et al., ICML 2023) for transient
heat-conduction fields.

The message-passing and transition layers in this file (GMP block,
WeightedEdgeConv, Unpool, BSGMP processor) are adapted from the original
authors' reference implementation:
    https://github.com/Eydcao/BSMS-GNN  (Apache License 2.0)
with the top-level module API following NVIDIA PhysicsNeMo's
BiStrideMeshGraphNet (Apache License 2.0). This file has been substantially
modified from those sources: the code is rewritten unbatched on top of
torch_geometric.utils.scatter, a temperature-difference term is added to the
edge ("fiber") features, and optional per-level fiber normalization and
physics normalization are added. See THIRD_PARTY.md for the full attribution
and the Apache-2.0 license text.

Architecture:
    Node Encoder (MLP)
       -> BSGMP UNet processor (down + bottom + up, multi-scale)
       -> Node Decoder (MLP, no LayerNorm)

The BSGMP block uses "fiber" = [dx, dy, dz, distance, dT] as edge
geometric+thermodynamic feature, concatenated with x_i and x_j when
predicting the edge update.  This is the BSMS-with-temperature variant.
"""
from typing import List, Optional
import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.utils import scatter


# --------------------------------------------------------------------
# Common building block: MLP with optional tail LayerNorm
# --------------------------------------------------------------------
def make_mlp(in_dim, hidden_dim, out_dim, n_hidden_layers,
             layer_norm=True, activation=nn.GELU, ln_affine=False):
    """Standard MGN-style MLP: in -> [hidden -> act] x n -> out -> (LN).

    ln_affine: PyTorch LayerNorm elementwise_affine. Default False
    (standard BSMS scheme; ~2x faster and suppresses deep-MP rollout drift). If True,
    learnable gamma/beta are added (for backward compatibility with older ckpts).
    """
    layers = [nn.Linear(in_dim, hidden_dim), activation()]
    for _ in range(n_hidden_layers - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), activation()]
    layers.append(nn.Linear(hidden_dim, out_dim))
    if layer_norm:
        layers.append(nn.LayerNorm(out_dim, elementwise_affine=ln_affine))
    return nn.Sequential(*layers)


# --------------------------------------------------------------------
# GMP block with temperature difference in fiber
# --------------------------------------------------------------------
class GraphMessagePassingWithDT(nn.Module):
    """One round of MGN-style message passing with [dir, dist, dT] fiber.

    fiber_ij = [pi - pj, |pi - pj|, T_i - T_j]   shape (E, pos_dim + 2)
    edge MLP : [fiber, x_i, x_j] -> edge_emb        (in: pos_dim+2 + 2*latent)
    aggregate: sum_{i: (i,j)∈E} edge_emb_ij  ->  agg_j
    node MLP : [x, agg] -> dx                       (in: 2*latent)
    output   : x + dx                               (residual)
    """
    def __init__(self, latent_dim, n_mlp_layers, pos_dim,
                 activation=nn.GELU,
                 fiber_stats=None, T_scale=None,
                 ln_affine=False):
        """
        fiber_stats : dict or None.
            If dict: {'xy_std': [sx, sy], 'dist_mean': float, 'dist_std': float}
            for this level. Applied as:
                dir_vec_norm = dir_vec / xy_std        (per-axis)
                dist_norm    = (dist - dist_mean) / dist_std
            If None, raw geometry passed through.
        T_scale : float or None.
            If float: dT_norm = (T_i - T_j) / T_scale.
            If None, raw dT passed through.
        """
        super().__init__()
        edge_in = 2 * latent_dim + pos_dim + 1 + 1   # x_i, x_j, dir, dist, dT
        self.edge_mlp = make_mlp(edge_in, latent_dim, latent_dim,
                                 n_mlp_layers, layer_norm=True,
                                 activation=activation, ln_affine=ln_affine)
        self.node_mlp = make_mlp(2 * latent_dim, latent_dim, latent_dim,
                                 n_mlp_layers, layer_norm=True,
                                 activation=activation, ln_affine=ln_affine)
        self.pos_dim = pos_dim

        self._normalize_geom = fiber_stats is not None
        self._normalize_dT   = T_scale is not None
        if self._normalize_geom:
            xy_std = torch.tensor(fiber_stats['xy_std'][:pos_dim],
                                  dtype=torch.float32)         # (pos_dim,)
            self.register_buffer('xy_std',    xy_std)
            self.register_buffer('dist_mean', torch.tensor(
                float(fiber_stats['dist_mean']), dtype=torch.float32))
            self.register_buffer('dist_std',  torch.tensor(
                float(fiber_stats['dist_std']),  dtype=torch.float32))
        if self._normalize_dT:
            self.register_buffer('T_scale',
                torch.tensor(float(T_scale), dtype=torch.float32))

    def forward(self, x, edge_index, pos, T):
        i, j = edge_index[0], edge_index[1]
        x_i, x_j = x[i], x[j]
        pi, pj = pos[i], pos[j]
        Ti, Tj = T[i], T[j]

        dir_vec = pi - pj                                       # (E, pos_dim)
        dist = torch.norm(dir_vec, dim=-1, keepdim=True)        # (E, 1)
        dT = Ti - Tj                                            # (E, 1)

        if self._normalize_geom:
            dir_vec = dir_vec / self.xy_std                      # broadcast (pos_dim,)
            dist = (dist - self.dist_mean) / self.dist_std
        if self._normalize_dT:
            dT = dT / self.T_scale

        fiber = torch.cat([dir_vec, dist, dT], dim=-1)          # (E, pos_dim+2)

        edge_in = torch.cat([fiber, x_i, x_j], dim=-1)
        edge_emb = self.edge_mlp(edge_in)                       # (E, latent)
        agg = scatter(edge_emb, j, dim=0, dim_size=x.shape[0],  # (N, latent)
                      reduce='sum')

        node_in = torch.cat([x, agg], dim=-1)
        return self.node_mlp(node_in) + x                       # residual


# --------------------------------------------------------------------
# WeightedEdgeConv (pooling/un-pooling helper)
# --------------------------------------------------------------------
class WeightedEdgeConv(nn.Module):
    """Edge-weight aggregation/distribution used by BSMS pooling.

    aggregating=True : pull info from i to j  (downsampling step before pool)
    aggregating=False: push info from j to i  (after unpool, distribute)
    """
    def __init__(self):
        super().__init__()

    def forward(self, x, edge_index, ew, aggregating=True):
        i, j = edge_index[0], edge_index[1]
        weighted = (x[i] if aggregating else x[j]) * ew.unsqueeze(-1)
        target = j if aggregating else i
        return scatter(weighted, target, dim=0, dim_size=x.shape[0],
                       reduce='sum')

    @torch.no_grad()
    def cal_ew(self, w, edge_index):
        """Compute normalized edge weights for the next pooling step.

        Standard BSMS weighted-edge convolution (cal_ew).
        """
        i, j = edge_index[0], edge_index[1]
        deg = scatter(torch.ones_like(i, dtype=w.dtype), i, dim=0,
                      dim_size=w.shape[0], reduce='sum').clamp(min=1.0)
        normed_w = w.squeeze(-1) / deg
        w_to_send = normed_w[i]
        eps = 1e-12
        aggr_w = scatter(w_to_send, j, dim=0, dim_size=normed_w.size(0),
                         reduce='sum') + eps
        ec = w_to_send / aggr_w[j]
        return ec, aggr_w


# --------------------------------------------------------------------
# Unpooling
# --------------------------------------------------------------------
class Unpool(nn.Module):
    """Place coarse-level features back at their original (fine-level) positions."""
    def __init__(self):
        super().__init__()

    def forward(self, h, fine_n, idx):
        out = h.new_zeros((fine_n, h.shape[-1]))
        out[idx] = h
        return out


# --------------------------------------------------------------------
# BSMS UNet processor
# --------------------------------------------------------------------
class BSGMPProcessor(nn.Module):
    """Multi-scale UNet of GMP-with-dT blocks (BSMS architecture).

    For unet_depth = D and given:
        ms_edges : list of (D+1) edge_index, level 0..D
        ms_ids   : list of D pool-index tensors, level (l)->(l+1)
    Forward executes: down (D blocks) -> bottom (1 block) -> up (D blocks).
    """
    def __init__(self, unet_depth, latent_dim, n_mlp_layers, pos_dim,
                 activation=nn.GELU,
                 fiber_stats_per_level=None, T_scale=None,
                 ln_affine=False):
        """
        fiber_stats_per_level : list of dict (length unet_depth + 1), per-level
            fiber stats (xy_std, dist_mean, dist_std). None = no normalization.
        T_scale : float or None, applied to spatial dT (T_i - T_j) in fiber.
        """
        super().__init__()
        self.unet_depth = unet_depth

        def _stats(lvl):
            if fiber_stats_per_level is None:
                return None
            return fiber_stats_per_level[lvl]

        def _gmp(lvl):
            return GraphMessagePassingWithDT(
                latent_dim, n_mlp_layers, pos_dim, activation,
                fiber_stats=_stats(lvl), T_scale=T_scale,
                ln_affine=ln_affine)

        self.bottom_gmp = _gmp(unet_depth)
        self.down_gmps = nn.ModuleList([_gmp(lvl) for lvl in range(unet_depth)])
        # up_gmps[k] runs at depth_idx = unet_depth - 1 - k (matches forward())
        self.up_gmps = nn.ModuleList(
            [_gmp(unet_depth - 1 - k) for k in range(unet_depth)])
        self.unpools = nn.ModuleList([Unpool() for _ in range(unet_depth)])
        self.edge_conv = WeightedEdgeConv()

    def forward(self, h, ms_ids, ms_edges, pos, T):
        down_h = []
        down_pos = []
        down_T = []
        edge_w = []

        w = pos.new_ones((pos.shape[0], 1))   # (N, 1)

        # --- Down ---
        for lvl in range(self.unet_depth):
            h = self.down_gmps[lvl](h, ms_edges[lvl], pos, T)
            down_h.append(h)
            down_pos.append(pos)
            down_T.append(T)

            ew, w = self.edge_conv.cal_ew(w, ms_edges[lvl])
            h = self.edge_conv(h, ms_edges[lvl], ew, aggregating=True)
            pos = self.edge_conv(pos, ms_edges[lvl], ew, aggregating=True)
            T = self.edge_conv(T, ms_edges[lvl], ew, aggregating=True)
            edge_w.append(ew)

            # Pool: select surviving indices
            ids = ms_ids[lvl]
            h = h[ids]
            pos = pos[ids]
            T = T[ids]
            w = w[ids]

        # --- Bottom ---
        h = self.bottom_gmp(h, ms_edges[self.unet_depth], pos, T)

        # --- Up ---
        for k in range(self.unet_depth):
            j = self.unet_depth - k - 1
            fine_n = down_pos[j].shape[0]
            h = self.unpools[k](h, fine_n, ms_ids[j])
            # Distribute coarse value to fine-level neighbors using stored ew
            h = self.edge_conv(h, ms_edges[j], edge_w[j], aggregating=False)
            h = h + down_h[j]                                    # skip
            h = self.up_gmps[k](h, ms_edges[j], down_pos[j], down_T[j])
            pos = down_pos[j]
            T = down_T[j]

        return h


# --------------------------------------------------------------------
# Top-level BSMS model
# --------------------------------------------------------------------
class BSMSNet(nn.Module):
    """Encoder + BSGMP UNet + Decoder. Output is per-node scalar (dT_norm).

    Inputs (forward):
        node_feat  : (N, input_dim_nodes)   e.g. [T, is_boundary, hf]
        edge_index : (2, E)                 -- finest-level (level 0) edges (unused
                                              by the UNet; included for API parity).
        pos        : (N, pos_dim)           -- node coordinates (raw; for fiber).
        T          : (N, 1)                 -- node temperature for dT in fiber.
        ms_edges   : list of (D+1) edge_index tensors (level 0..D).
        ms_ids     : list of D pool-index tensors.
    """
    def __init__(self,
                 input_dim_nodes=3,
                 output_dim=1,
                 hidden_dim=128,
                 num_layers_encoder=2,
                 num_layers_decoder=2,
                 num_mesh_levels=2,        # = unet_depth
                 num_layers_bistride=2,    # mlp depth inside each GMP
                 pos_dim=2,                # 2 for 2D, 3 for 3D
                 activation='gelu',
                 fiber_stats_per_level=None,
                 T_scale=None,
                 ln_affine=False):
        """fiber_stats_per_level / T_scale: see BSGMPProcessor doc.
        ln_affine: PyTorch LayerNorm elementwise_affine flag (default False
        for current training; set True when loading old affine=True ckpts).
        """
        super().__init__()
        act = {'gelu': nn.GELU, 'relu': nn.ReLU, 'silu': nn.SiLU}[activation]

        self.node_encoder = make_mlp(input_dim_nodes, hidden_dim, hidden_dim,
                                     num_layers_encoder, layer_norm=True,
                                     activation=act, ln_affine=ln_affine)
        self.processor = BSGMPProcessor(
            unet_depth=num_mesh_levels,
            latent_dim=hidden_dim,
            n_mlp_layers=num_layers_bistride,
            pos_dim=pos_dim,
            activation=act,
            fiber_stats_per_level=fiber_stats_per_level,
            T_scale=T_scale,
            ln_affine=ln_affine,
        )
        # Decoder: NO LayerNorm at output (unbounded dT_norm)
        self.node_decoder = make_mlp(hidden_dim, hidden_dim, output_dim,
                                     num_layers_decoder, layer_norm=False,
                                     activation=act)

    def forward(self, node_feat, edge_index, pos, T, ms_edges, ms_ids):
        x = self.node_encoder(node_feat)
        x = self.processor(x, ms_ids, ms_edges, pos, T)
        x = self.node_decoder(x)
        return x.squeeze(-1)   # (N,)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------
if __name__ == '__main__':
    # quick smoke test
    import numpy as np
    from bsms_graph import build_multi_scale

    n = 30
    coords = np.random.rand(n, 3).astype(np.float32) * 100
    edges = []
    for i in range(n):
        for j in range(n):
            if i != j and np.linalg.norm(coords[i] - coords[j]) < 30:
                edges.append((i, j))
    edges = np.array(edges, dtype=np.int64).T

    ms_edges, ms_ids = build_multi_scale(coords, edges, num_pooling_layers=2)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    m = BSMSNet(input_dim_nodes=3, hidden_dim=64, num_mesh_levels=2,
                 num_layers_bistride=2, pos_dim=2).to(device)
    print(f"params: {count_params(m):,}")

    x = torch.randn(n, 3).to(device)
    pos = torch.from_numpy(coords[:, :2]).to(device)
    T = torch.randn(n, 1).to(device)
    ms_edges_dev = [e.to(device) for e in ms_edges]
    ms_ids_dev = [i.to(device) for i in ms_ids]

    out = m(x, ms_edges_dev[0], pos, T, ms_edges_dev, ms_ids_dev)
    print(f"output shape: {out.shape}  out: mean={out.mean():.3f} std={out.std():.3f}")
