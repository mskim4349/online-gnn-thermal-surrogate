"""Bi-stride multi-scale graph coarsening, from scratch.

Builds the bi-stride multi-scale graph hierarchy with a
self-contained implementation following the BSMS paper (Cao 2023):

  1. Pick a seed node (here: node closest to the centroid).
  2. BFS from seed → each node gets a discrete distance d.
  3. Pool nodes with EVEN d → next-level node set (~ half of original).
  4. Build next-level edges by 2-hop connectivity restricted to the pool.
  5. Repeat for L levels.

Returns lists of edge_index tensors and pool-id tensors per level
(matching the API expected by the BSMS UNet processor).
"""
import numpy as np
from collections import deque
import torch


# --------------------------------------------------------------------
def _bfs_distance(n_nodes, adj, seed):
    """Discrete BFS distance from seed; -1 if unreachable."""
    dist = np.full(n_nodes, -1, dtype=np.int64)
    dist[seed] = 0
    q = deque([seed])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def _adjacency(edge_index, n_nodes):
    """List-of-lists undirected adjacency from a (2, E) edge_index."""
    adj = [[] for _ in range(n_nodes)]
    src, dst = edge_index[0], edge_index[1]
    for s, d in zip(src.tolist(), dst.tolist()):
        adj[s].append(d)
        adj[d].append(s)
    # dedupe
    return [list(set(a)) for a in adj]


def _two_hop_edges(adj, pool_set):
    """For nodes in `pool_set`, build edges (i, j) iff i and j are within
    2 hops in the original graph (and i, j ∈ pool_set)."""
    pool_arr = np.asarray(sorted(pool_set), dtype=np.int64)
    pool_lookup = {n: i for i, n in enumerate(pool_arr.tolist())}

    edges = set()
    for u in pool_arr.tolist():
        # 1-hop neighbors of u
        for v in adj[u]:
            # If v also in pool, 1-hop edge
            if v in pool_lookup:
                a = pool_lookup[u]; b = pool_lookup[v]
                if a != b:
                    edges.add((min(a, b), max(a, b)))
            else:
                # 2-hop: v -> w (skip back to u)
                for w in adj[v]:
                    if w == u:
                        continue
                    if w in pool_lookup:
                        a = pool_lookup[u]; b = pool_lookup[w]
                        if a != b:
                            edges.add((min(a, b), max(a, b)))

    if not edges:
        return np.zeros((2, 0), dtype=np.int64), pool_arr

    # Convert to (2, E) directed (both directions)
    edges_arr = np.array(list(edges), dtype=np.int64)
    src = np.concatenate([edges_arr[:, 0], edges_arr[:, 1]])
    dst = np.concatenate([edges_arr[:, 1], edges_arr[:, 0]])
    return np.stack([src, dst], axis=0), pool_arr


# --------------------------------------------------------------------
def build_multi_scale(coords_np, edge_index_np, num_pooling_layers):
    """Build a multi-scale graph hierarchy by bi-stride coarsening.

    Bi-stride multi-scale graph construction convention:
    ms_edges has length (num_pooling_layers + 1) -- level 0 (original) plus
    one entry per pooling stage.  ms_ids has length num_pooling_layers -- one
    pool-index tensor per pooling stage.

    Args:
        coords_np         : (N, 2 or 3) float -- node positions for seed selection.
        edge_index_np     : (2, E)   int64 -- undirected edges of the finest graph.
        num_pooling_layers: number of pooling stages (= unet_depth).

    Returns:
        ms_edges : list of (2, E_l) torch.long tensors, length = num_pooling_layers + 1
                   ms_edges[0] = original input edges (level 0).
                   ms_edges[l] for l>=1 = pooled-level edge_index in the local
                   indexing of that level's surviving nodes.
        ms_ids   : list of (n_l,) torch.long tensors, length = num_pooling_layers
                   ms_ids[l] = indices within level-l that survive to level (l+1).
    """
    n_nodes = coords_np.shape[0]
    cur_edge_index = edge_index_np.astype(np.int64)
    cur_n = n_nodes
    cur_coords = coords_np.copy()

    # Validate input edge_index against node count (catches malformed sim meshes
    # where edge_index references node ids >= n_nodes -- root cause of the
    # "vectorized gather kernel index out of bounds" CUDA assert at training time).
    if cur_edge_index.size > 0:
        emax = int(cur_edge_index.max())
        if emax >= n_nodes:
            raise ValueError(
                f'[bsms_graph] input edge_index has node id {emax} >= n_nodes={n_nodes} '
                f'(level 0). Mesh is malformed.')
        if int(cur_edge_index.min()) < 0:
            raise ValueError(
                f'[bsms_graph] input edge_index has negative node id (level 0).')

    # Level-0 entry first (original input)
    ms_edges = [torch.from_numpy(cur_edge_index).long()]
    ms_ids = []
    n_per_level = [n_nodes]   # for assertion logging

    for lvl in range(num_pooling_layers):
        adj = _adjacency(torch.from_numpy(cur_edge_index), cur_n)

        # Seed: node closest to centroid
        centroid = cur_coords[:, :2].mean(axis=0)
        d2 = ((cur_coords[:, :2] - centroid) ** 2).sum(axis=1)
        seed = int(np.argmin(d2))

        # BFS distance from seed; pool nodes with even distance (alt. coloring)
        dist = _bfs_distance(cur_n, adj, seed)
        pool_mask = (dist % 2 == 0) | (dist < 0)   # unreachable -> keep
        pool_idx_local = np.where(pool_mask)[0].astype(np.int64)

        if pool_idx_local.size == 0:
            raise ValueError(
                f'[bsms_graph] level {lvl}: pool became empty (cur_n={cur_n}, '
                f'edges={cur_edge_index.shape[1]}). Mesh likely fully disconnected.')

        # Build coarser-level edges (2-hop connectivity restricted to pool)
        coarse_ei, _ = _two_hop_edges(adj, set(pool_idx_local.tolist()))

        n_pool = pool_idx_local.shape[0]

        # ms_ids[lvl] is indexed against the CURRENT level's node tensor (size cur_n).
        # Verify pool_idx_local stays in [0, cur_n).
        if pool_idx_local.max() >= cur_n:
            raise ValueError(
                f'[bsms_graph] level {lvl}: pool_idx max={pool_idx_local.max()} '
                f'>= cur_n={cur_n}.')

        # ms_edges[lvl+1] is indexed against the NEXT level's node tensor (size n_pool).
        # _two_hop_edges remaps via pool_lookup so values must be in [0, n_pool).
        # This is the assert that catches the bug we hit on 3D 60-sims.
        if coarse_ei.size > 0:
            cmax = int(coarse_ei.max())
            if cmax >= n_pool:
                raise ValueError(
                    f'[bsms_graph] level {lvl+1}: coarse_ei max={cmax} '
                    f'>= n_pool={n_pool}. Pool remapping is broken.')
            if int(coarse_ei.min()) < 0:
                raise ValueError(
                    f'[bsms_graph] level {lvl+1}: coarse_ei has negative id.')

        ms_edges.append(torch.from_numpy(coarse_ei).long())
        ms_ids.append(torch.from_numpy(pool_idx_local).long())
        n_per_level.append(n_pool)

        # Advance to next level
        cur_edge_index = coarse_ei
        cur_coords = cur_coords[pool_idx_local]
        cur_n = n_pool
        if cur_n < 2:
            break

    # Final cross-check: the model will index level lvl's tensors with
    # ms_ids[lvl] (which selects into level lvl, producing level lvl+1 size)
    # and edge_conv on ms_edges[lvl] (which references level lvl ids).
    for lvl, ei in enumerate(ms_edges):
        n_lvl = n_per_level[lvl] if lvl < len(n_per_level) else 0
        if ei.numel() == 0:
            continue
        if int(ei.max()) >= n_lvl:
            raise ValueError(
                f'[bsms_graph] post-check ms_edges[{lvl}] max={int(ei.max())} '
                f'>= n_per_level[{lvl}]={n_lvl}.')
    for lvl, ids in enumerate(ms_ids):
        n_lvl = n_per_level[lvl]
        if ids.numel() == 0:
            continue
        if int(ids.max()) >= n_lvl:
            raise ValueError(
                f'[bsms_graph] post-check ms_ids[{lvl}] max={int(ids.max())} '
                f'>= n_per_level[{lvl}]={n_lvl}.')

    return ms_edges, ms_ids


# --------------------------------------------------------------------
if __name__ == '__main__':
    # Quick sanity test on a 5x5 grid mesh
    n = 5
    coords = np.array([[i, j, 0] for i in range(n) for j in range(n)],
                      dtype=np.float32)
    edges = []
    for i in range(n):
        for j in range(n):
            u = i * n + j
            if i + 1 < n: edges.append((u, (i+1)*n + j))
            if j + 1 < n: edges.append((u, i*n + j+1))
    edges = np.array(edges, dtype=np.int64).T
    edges = np.concatenate([edges, edges[[1, 0]]], axis=1)  # symmetrize

    print(f"L0: {coords.shape[0]} nodes, {edges.shape[1]} edges")
    ms_edges, ms_ids = build_multi_scale(coords, edges, num_pooling_layers=2)
    print(f"len(ms_edges) = {len(ms_edges)}  (= num_pooling_layers+1 = 3)")
    print(f"len(ms_ids)   = {len(ms_ids)}    (= num_pooling_layers = 2)")
    for i, e in enumerate(ms_edges):
        n_l = (e.max().item() + 1) if e.numel() else 0
        print(f"  ms_edges[{i}]: {e.shape[1]} edges, max_node_id={n_l-1}")
    for i, ids in enumerate(ms_ids):
        print(f"  ms_ids[{i}]:   {ids.numel()} pool indices, first 5={ids[:5].tolist()}")
