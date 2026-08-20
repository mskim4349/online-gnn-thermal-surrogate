"""
L2 Weak-Form (Galerkin) Physics Loss for 2D Heat Equation (Tri3)
================================================================
Optimized GPU implementation for 2D linear triangular elements:
  - Constant dN_phys per element (Tri3) → K_geom precomputed once
  - 3-point Gauss quadrature (degree 2) for nonlinear k(T), cp(T)
  - Vectorized over all Gauss points (no Python loop)
  - Single scatter_add per call

Residual (matching DOLFINx thermal_solver_2d.py):
  R_i = integral_Omega [rho*cp*dT/dt*phi_i + k*grad(T)*grad(phi_i) - Q*phi_i] dA
      + integral_dOmega h_film(T)*(T - T_inf)*phi_i ds

Unit: [W/mm] (energy balance per node, per unit thickness)
"""

import numpy as np
import torch
from collections import Counter
from physics_material import (
    RHO, T_AMBIENT,
    k_of_T, cp_of_T, h_film_of_T,
)


# ============================================================
# Tri3 reference element: vertices (0,0), (1,0), (0,1)
# ============================================================
# Shape functions: N = [1-xi-eta, xi, eta]
# Gradients (constant w.r.t. xi,eta):
#   dN/dxi  = [-1, 1, 0]
#   dN/deta = [-1, 0, 1]

_TRI3_dN_REF = np.array([
    [-1.0, 1.0, 0.0],   # dN/dxi
    [-1.0, 0.0, 1.0],   # dN/deta
], dtype=np.float64)  # [2, 3]

# 3-point Gauss quadrature on reference triangle (exact for degree 2)
# Points: (1/6,1/6), (2/3,1/6), (1/6,2/3)   Weights: 1/6 each
# Sum of weights = 1/2 = area of reference triangle
_GP_TRI = np.array([
    [1.0 / 6, 1.0 / 6],
    [2.0 / 3, 1.0 / 6],
    [1.0 / 6, 2.0 / 3],
], dtype=np.float64)  # [3, 2]
_GW_TRI = np.array([1.0 / 6, 1.0 / 6, 1.0 / 6], dtype=np.float64)  # [3]


def _tri3_N(xi, eta):
    """Tri3 shape functions at (xi, eta)."""
    return np.array([1.0 - xi - eta, xi, eta])


# 1D 2-point Gauss quadrature for boundary edges (exact for degree 3)
_g1d = 1.0 / np.sqrt(3.0)
_GP_LINE = np.array([-_g1d, _g1d], dtype=np.float64)  # [2]
_GW_LINE = np.array([1.0, 1.0], dtype=np.float64)     # [2]


def _line2_N(s):
    """Line2 shape functions at s in [-1, 1]."""
    return np.array([(1.0 - s) / 2.0, (1.0 + s) / 2.0])


# Tri3 edge definitions: local node index pairs
_EDGE_LOCAL = [(0, 1), (1, 2), (2, 0)]


class WeakFormLoss:
    """
    L2 Weak-Form physics loss for 2D Tri3 elements.

    Residual (matching DOLFINx thermal_solver_2d.py):
      R_i = integral_Omega [rho*cp*dT/dt*phi_i + k*grad(T)*grad(phi_i) - Q*phi_i] dA
          + integral_dOmega h_film(T)*(T - T_inf)*phi_i ds

    Usage:
        wf = WeakFormLoss(coords_np, elements_np, device)
        loss = wf.compute(T_new, T_old, dt, heat_source)
    """

    def __init__(self, coords_np, elements_np, device, dtype=torch.float32, verbose=True):
        """
        Precompute all geometry (one-time per mesh).

        Args:
            coords_np: [N, 2] or [N, 3] node coordinates (numpy, float64)
                       If 3D, only x,y are used (z ignored).
            elements_np: [Ne, 3] tri3 element connectivity (numpy, int)
            device: torch device
            dtype: torch.float32 or torch.float64
        """
        self.device = device
        self.dtype = dtype
        self.verbose = verbose
        self.Nn = len(coords_np)
        self.Ne = len(elements_np)

        # Use only x, y
        coords_2d = coords_np[:, :2].copy() if coords_np.shape[1] >= 3 else coords_np.copy()

        # Elements as GPU tensor
        self.elements = torch.tensor(elements_np, dtype=torch.long, device=device)
        self.elem_flat = self.elements.reshape(-1)  # [Ne*3]

        # --- Volume geometry ---
        self._precompute_volume(coords_2d, elements_np, dtype)

        # --- Boundary geometry ---
        self._precompute_boundary_edges(coords_2d, elements_np, dtype)

        # --- Lumped-mass normalization weights ---
        self._precompute_patch_area(coords_2d, elements_np, dtype)

        # Print info
        if verbose:
            mem_vol = (self.K_geom.nelement() + self.Nw.nelement() + self.detJw.nelement()) \
                * (4 if dtype == torch.float32 else 8)
            mem_surf = 0
            if self.n_be > 0:
                mem_surf = (self.edge_Nw.nelement() + self.edge_gnodes.nelement() * 8) \
                    * (4 if dtype == torch.float32 else 8)
            print(f"[WeakFormLoss] Nn={self.Nn}, Ne={self.Ne}, "
                  f"n_boundary_edges={self.n_be}, "
                  f"dtype={'f32' if dtype == torch.float32 else 'f64'}, "
                  f"GPU mem={(mem_vol + mem_surf) / 1024:.1f} KB")

    # ----------------------------------------------------------
    # Volume precomputation
    # ----------------------------------------------------------
    def _precompute_volume(self, coords_2d, elements_np, dtype):
        """Precompute K_geom, Nw, detJw for Tri3 volume integration."""
        n_gp = len(_GP_TRI)
        ec = coords_2d[elements_np]  # [Ne, 3, 2]

        # Shape functions at each GP
        N_gp = np.zeros((n_gp, 3), dtype=np.float64)
        for g in range(n_gp):
            N_gp[g] = _tri3_N(_GP_TRI[g, 0], _GP_TRI[g, 1])

        # Jacobian (constant per element for Tri3)
        # J[e, a, b] = sum_i dN_ref[a, i] * ec[e, i, b]
        # dN_ref: [2, 3], ec: [Ne, 3, 2] → J: [Ne, 2, 2]
        J = np.einsum('ai, eib -> eab', _TRI3_dN_REF, ec)  # [Ne, 2, 2]
        detJ = np.linalg.det(J)       # [Ne]
        J_inv = np.linalg.inv(J)      # [Ne, 2, 2]
        abs_detJ = np.abs(detJ)       # [Ne]

        # Physical gradients of shape functions (constant per element)
        # dN_phys[e, i, d] = sum_a J_inv[e, d, a] * dN_ref[a, i]
        dN_phys = np.einsum('eda, ai -> eid', J_inv, _TRI3_dN_REF)  # [Ne, 3, 2]

        # Geometric stiffness: K_geom[e, i, j] = sum_d dN_phys[e,i,d] * dN_phys[e,j,d]
        K_geom = np.einsum('eid, ejd -> eij', dN_phys, dN_phys)  # [Ne, 3, 3]

        # Nw[g, e, i] = N_gp[g, i] * w_g * |detJ_e|
        Nw = N_gp[:, np.newaxis, :] * (_GW_TRI[:, np.newaxis] * abs_detJ[np.newaxis, :])[:, :, np.newaxis]
        # [n_gp, Ne, 3]

        # detJw[g, e] = w_g * |detJ_e|
        detJw = _GW_TRI[:, np.newaxis] * abs_detJ[np.newaxis, :]  # [n_gp, Ne]

        # To GPU
        self.N_gp = torch.tensor(N_gp, dtype=dtype, device=self.device)      # [n_gp, 3]
        self.K_geom = torch.tensor(K_geom, dtype=dtype, device=self.device)  # [Ne, 3, 3]
        self.Nw = torch.tensor(Nw, dtype=dtype, device=self.device)          # [n_gp, Ne, 3]
        self.detJw = torch.tensor(detJw, dtype=dtype, device=self.device)    # [n_gp, Ne]

    # ----------------------------------------------------------
    # Boundary precomputation
    # ----------------------------------------------------------
    def _precompute_boundary_edges(self, coords_2d, elements_np, dtype):
        """Detect boundary edges and precompute line quadrature geometry.

        Boundary edges appear exactly once across all elements.
        """
        edge_count = Counter()
        edge_info = {}

        for ei, el in enumerate(elements_np):
            for ln0, ln1 in _EDGE_LOCAL:
                gn = tuple(sorted([el[ln0], el[ln1]]))
                edge_count[gn] += 1
                edge_info[gn] = (ei, np.array([el[ln0], el[ln1]], dtype=np.int64))

        be_list = []
        for ek, cnt in edge_count.items():
            if cnt == 1:
                ei, gn = edge_info[ek]
                be_list.append((ei, gn))
        self.n_be = len(be_list)

        if self.n_be == 0:
            self.edge_gnodes = None
            self.edge_Nw = None
            self.edge_N = None
            return

        n_gp_line = len(_GP_LINE)

        # Line2 shape functions at GPs
        lN = np.zeros((n_gp_line, 2), dtype=np.float64)
        for g in range(n_gp_line):
            lN[g] = _line2_N(_GP_LINE[g])

        egn = np.zeros((self.n_be, 2), dtype=np.int64)
        edw = np.zeros((self.n_be, n_gp_line), dtype=np.float64)

        for bi, (ei, gnodes) in enumerate(be_list):
            egn[bi] = gnodes
            p0 = coords_2d[gnodes[0]]
            p1 = coords_2d[gnodes[1]]
            edge_len = np.linalg.norm(p1 - p0)
            # Mapping: physical ds = (edge_len / 2) * d(xi), xi in [-1, 1]
            for g in range(n_gp_line):
                edw[bi, g] = _GW_LINE[g] * edge_len / 2.0

        # edge_Nw[g, be, i] = lN[g, i] * edw[be, g]
        edge_Nw = lN[:, np.newaxis, :] * edw.T[:, :, np.newaxis]  # [n_gp_line, n_be, 2]

        self.edge_N = torch.tensor(lN, dtype=dtype, device=self.device)             # [n_gp_line, 2]
        self.edge_gnodes = torch.tensor(egn, dtype=torch.long, device=self.device)  # [n_be, 2]
        self.edge_Nw = torch.tensor(edge_Nw, dtype=dtype, device=self.device)       # [n_gp_line, n_be, 2]

        if self.verbose:
            print(f"[WeakFormLoss] Boundary: {self.n_be} edges")

    # ----------------------------------------------------------
    # Patch area (for lumped-mass normalization)
    # ----------------------------------------------------------
    def _precompute_patch_area(self, coords_2d, elements_np, dtype):
        """Precompute per-node patch area V_patch_i = sum_{adj elems} A_e / 3.

        Used for lumped-mass normalization: R_i / V_patch_i makes the residual
        scale-invariant w.r.t. mesh size (units become [W/mm^3] instead of [W/mm]).
        """
        patch_area = np.zeros(self.Nn, dtype=np.float64)
        for e in range(self.Ne):
            ns = elements_np[e]
            p0, p1, p2 = coords_2d[ns[0]], coords_2d[ns[1]], coords_2d[ns[2]]
            area = 0.5 * abs((p1[0] - p0[0]) * (p2[1] - p0[1])
                             - (p2[0] - p0[0]) * (p1[1] - p0[1]))
            for n in ns:
                patch_area[n] += area / 3.0

        patch_area = np.maximum(patch_area, 1e-30)
        self.patch_vol = torch.tensor(patch_area, dtype=dtype, device=self.device)  # [Nn]
        if self.verbose:
            print(f"[WeakFormLoss] Patch area: mean={patch_area.mean():.3f}, "
                  f"min={patch_area.min():.3f}, max={patch_area.max():.3f} mm^2")

    # ----------------------------------------------------------
    # Compute
    # ----------------------------------------------------------
    def compute(self, T_new, T_old, dt_scalar, heat_source, normalize=False, reduction='mse'):
        """
        Compute weak-form residual loss.

        Args:
            T_new: [N] predicted next temperature [deg C]
            T_old: [N] current temperature [deg C]
            dt_scalar: float, timestep size [s]
            heat_source: [N] volumetric heat source Q [W/mm^2]
                         (power per unit area, enters as body source in 2D)
            normalize: if True, divide each nodal residual R_i by its patch
                       area before squaring. Removes h^2 mesh-size dependence.

        Returns:
            loss: scalar, mean(R^2) or mean((R/V_patch)^2) if normalize=True
        """
        if dt_scalar == 0:
            return torch.tensor(0.0, device=self.device, dtype=self.dtype)

        dTdt = (T_new - T_old) / dt_scalar  # [N]

        # Cast to working dtype if needed
        if T_new.dtype != self.dtype:
            T_new = T_new.to(self.dtype)
            dTdt = dTdt.to(self.dtype)
            heat_source = heat_source.to(self.dtype)

        R = torch.zeros(self.Nn, dtype=self.dtype, device=self.device)

        # Gather element data: [Ne, 3]
        T_elem = T_new[self.elements]
        dTdt_elem = dTdt[self.elements]
        Q_elem = heat_source[self.elements]

        # === Volume integral (all 3 GPs vectorized) ===

        # Interpolate to GPs: [n_gp, Ne]
        T_gp = torch.einsum('gi, ei -> ge', self.N_gp, T_elem)
        dTdt_gp = torch.einsum('gi, ei -> ge', self.N_gp, dTdt_elem)
        Q_gp = torch.einsum('gi, ei -> ge', self.N_gp, Q_elem)

        # Material properties at GPs: [n_gp, Ne]
        k_gp = k_of_T(T_gp)
        cp_gp = cp_of_T(T_gp)

        # Stiffness dot: K_geom[e,i,j] @ T_elem[e,j] → [Ne, 3]
        # K_geom is constant per element (Tri3), same for all GPs
        stiff_dot = torch.einsum('eij, ej -> ei', self.K_geom, T_elem)  # [Ne, 3]

        # Mass: rho * cp * dTdt * Nw  →  [n_gp, Ne, 3]
        mass = RHO * cp_gp.unsqueeze(-1) * dTdt_gp.unsqueeze(-1) * self.Nw

        # Stiffness: k * (K_geom @ T) * detJw  →  [n_gp, Ne, 3]
        stiff = (k_gp * self.detJw).unsqueeze(-1) * stiff_dot.unsqueeze(0)

        # Heat source: -Q * Nw  →  [n_gp, Ne, 3]
        source = -Q_gp.unsqueeze(-1) * self.Nw

        # Sum over GPs → [Ne, 3], then scatter to global nodes
        contrib_vol = (mass + stiff + source).sum(dim=0)  # [Ne, 3]
        R.scatter_add_(0, self.elem_flat, contrib_vol.reshape(-1))

        # === Boundary integral: h_film(T) * (T - T_amb) ===
        if self.n_be > 0 and self.edge_gnodes is not None:
            T_edge = T_new[self.edge_gnodes]       # [n_be, 2]
            edge_flat = self.edge_gnodes.reshape(-1)  # [n_be*2]

            # Interpolate to edge GPs: [n_gp_line, n_be]
            T_gp_e = torch.einsum('gi, fi -> gf', self.edge_N, T_edge)

            # Combined convection + radiation film coefficient
            h_film = h_film_of_T(T_gp_e)                        # [n_gp_line, n_be]
            bc_flux = h_film * (T_gp_e - T_AMBIENT)             # [n_gp_line, n_be]

            # edge_Nw: [n_gp_line, n_be, 2], bc_flux: [n_gp_line, n_be]
            surf_contrib = (bc_flux.unsqueeze(-1) * self.edge_Nw).sum(dim=0)  # [n_be, 2]
            R.scatter_add_(0, edge_flat, surf_contrib.reshape(-1))

        if normalize:
            R = R / self.patch_vol

        if reduction == 'mae':
            return torch.mean(torch.abs(R))
        elif reduction == 'rmse':
            return torch.sqrt(torch.mean(R ** 2))
        else:  # mse
            return torch.mean(R ** 2)

    def compute_nodal_residual(self, T_new, T_old, dt_scalar, heat_source):
        """
        Compute per-node weak-form residual vector R_i.

        Same as compute() but returns the raw nodal residual [N] instead of mean(R^2).
        """
        if dt_scalar == 0:
            return torch.zeros(self.Nn, dtype=self.dtype, device=self.device)

        dTdt = (T_new - T_old) / dt_scalar

        if T_new.dtype != self.dtype:
            T_new = T_new.to(self.dtype)
            dTdt = dTdt.to(self.dtype)
            heat_source = heat_source.to(self.dtype)

        R = torch.zeros(self.Nn, dtype=self.dtype, device=self.device)

        T_elem = T_new[self.elements]
        dTdt_elem = dTdt[self.elements]
        Q_elem = heat_source[self.elements]

        T_gp = torch.einsum('gi, ei -> ge', self.N_gp, T_elem)
        dTdt_gp = torch.einsum('gi, ei -> ge', self.N_gp, dTdt_elem)
        Q_gp = torch.einsum('gi, ei -> ge', self.N_gp, Q_elem)

        k_gp = k_of_T(T_gp)
        cp_gp = cp_of_T(T_gp)

        stiff_dot = torch.einsum('eij, ej -> ei', self.K_geom, T_elem)

        mass = RHO * cp_gp.unsqueeze(-1) * dTdt_gp.unsqueeze(-1) * self.Nw
        stiff = (k_gp * self.detJw).unsqueeze(-1) * stiff_dot.unsqueeze(0)
        source = -Q_gp.unsqueeze(-1) * self.Nw

        contrib_vol = (mass + stiff + source).sum(dim=0)
        R.scatter_add_(0, self.elem_flat, contrib_vol.reshape(-1))

        if self.n_be > 0 and self.edge_gnodes is not None:
            T_edge = T_new[self.edge_gnodes]
            edge_flat = self.edge_gnodes.reshape(-1)

            T_gp_e = torch.einsum('gi, fi -> gf', self.edge_N, T_edge)
            h_film = h_film_of_T(T_gp_e)
            bc_flux = h_film * (T_gp_e - T_AMBIENT)

            surf_contrib = (bc_flux.unsqueeze(-1) * self.edge_Nw).sum(dim=0)
            R.scatter_add_(0, edge_flat, surf_contrib.reshape(-1))

        return R


# ============================================================
# CUDA-graph / torch.compile variant
# ============================================================
import physics_material as _pm


def _pwl_interp_bl(T_clamped_src, T_bp, V_bp):
    """Branchless piecewise-linear interp (constant extrapolation).

    Integer-exact equivalent of physics_material._pwl_interp: the
    comparison-sum index  idx = sum_{m=1..K-2} (T >= T_bp[m])  equals
    clamp(searchsorted(right=True) - 1, 0, K-2) for T clamped into
    [T_bp[0], T_bp[-1]]. searchsorted is an opaque extern kernel to
    inductor; the comparison-sum is pointwise and fuses with the
    surrounding ops. T_bp/V_bp are tiny [K] tensors (K=9).
    """
    T_clamped = torch.clamp(T_clamped_src, T_bp[0], T_bp[-1])
    idx = (T_clamped.unsqueeze(-1) >= T_bp[1:-1]).sum(dim=-1)   # [*] long
    T0 = T_bp[idx]
    T1 = T_bp[idx + 1]
    V0 = V_bp[idx]
    V1 = V_bp[idx + 1]
    return V0 + (T_clamped - T0) / (T1 - T0) * (V1 - V0)


def _full_core(T_new, T_old, dt_t, Q,
               N_gp, K_geom, Nw, detJw, elements, elem_flat,
               edge_N, edge_gnodes, edge_flat, edge_Nw,
               k_T_bp, k_V_bp, cp_T_bp, cp_V_bp, Nn):
    """Entire WFL residual -> scalar mean(R^2), one compilable graph.

    Same op-for-op fp32 math as WeakFormLoss.compute(normalize=False,
    reduction='mse'), with the PWL index computed branchlessly, so
    AOTAutograd can generate one fused backward for the whole residual.
    """
    dTdt = (T_new - T_old) / dt_t

    T_elem = T_new[elements]          # [Ne, 3]
    dTdt_elem = dTdt[elements]
    Q_elem = Q[elements]

    T_gp = torch.einsum('gi, ei -> ge', N_gp, T_elem)      # [n_gp, Ne]
    dTdt_gp = torch.einsum('gi, ei -> ge', N_gp, dTdt_elem)
    Q_gp = torch.einsum('gi, ei -> ge', N_gp, Q_elem)

    k_gp = _pwl_interp_bl(T_gp, k_T_bp, k_V_bp)
    cp_gp = _pwl_interp_bl(T_gp, cp_T_bp, cp_V_bp)

    stiff_dot = torch.einsum('eij, ej -> ei', K_geom, T_elem)   # [Ne, 3]

    mass = RHO * cp_gp.unsqueeze(-1) * dTdt_gp.unsqueeze(-1) * Nw
    stiff = (k_gp * detJw).unsqueeze(-1) * stiff_dot.unsqueeze(0)
    source = -Q_gp.unsqueeze(-1) * Nw
    contrib_vol = (mass + stiff + source).sum(dim=0)            # [Ne, 3]

    R = torch.zeros(Nn, dtype=T_new.dtype, device=T_new.device)
    R = R.scatter_add(0, elem_flat, contrib_vol.reshape(-1))

    # Boundary: h_film(T) * (T - T_amb), h_film math inlined (branchless).
    T_edge = T_new[edge_gnodes]                                 # [n_be, 2]
    T_gp_e = torch.einsum('gi, fi -> gf', edge_N, T_edge)       # [g, n_be]
    s = 1e-6
    h_low = 0.0668 * s * T_gp_e
    h_high = (0.231 * T_gp_e - 82.1) * s
    h_film = torch.clamp(torch.where(T_gp_e <= 500.0, h_low, h_high), min=0.0)
    bc_flux = h_film * (T_gp_e - T_AMBIENT)
    surf_contrib = (bc_flux.unsqueeze(-1) * edge_Nw).sum(dim=0)  # [n_be, 2]
    R = R.scatter_add(0, edge_flat, surf_contrib.reshape(-1))

    return torch.mean(R * R)


_COMPILED_FULL = {}          # keyed by compile mode
_COMPILE_DISABLED = False


def _get_compiled_full(mode='default'):
    if mode not in _COMPILED_FULL:
        kw = {} if mode == 'default' else {'mode': mode}
        _COMPILED_FULL[mode] = torch.compile(_full_core, dynamic=True, **kw)
    return _COMPILED_FULL[mode]


class WeakFormLossGraph(WeakFormLoss):
    """CUDA-graph-safe / optionally torch.compiled 2D WFL.

    Two additions over the parent, both numerically identical fp32 math:

    * The entire residual (forward AND backward) is expressed as one
      compilable graph (_full_core); if torch.compile is unavailable
      (e.g. missing MSVC cl on Windows) it falls back to the same eager
      core, which consists solely of capture-safe aten kernels.
    * compute_prefilled_dt() divides by a persistent 0-dim GPU dt buffer
      that the caller fills OUTSIDE a CUDA graph, so per-step-varying dt
      works under manual graph capture (a Python-float dt would be baked
      into the recorded kernels).

    Falls back to the parent for normalize=True, reduction != 'mse', or
    meshes with no boundary edges.
    """

    def __init__(self, coords_np, elements_np, device, dtype=torch.float32,
                 verbose=True, use_compile=True, compile_mode='default'):
        super().__init__(coords_np, elements_np, device, dtype=dtype,
                         verbose=verbose)
        # Material PWL breakpoint buffers on-device
        _pm._ensure_buffers(device, dtype)
        self.k_T_bp = _pm._k_T_bp
        self.k_V_bp = _pm._k_V_bp
        self.cp_T_bp = _pm._cp_T_bp
        self.cp_V_bp = _pm._cp_V_bp

        self.edge_flat = (self.edge_gnodes.reshape(-1)
                          if self.n_be > 0 else None)
        # Persistent 0-dim GPU dt buffer: avoids float-specialization
        # recompiles (GT mode has per-step-varying dt) and keeps the graph
        # input address stable (CUDA-graph friendly).
        self._dt_buf = torch.zeros((), dtype=dtype, device=device)

        self._core = _full_core
        global _COMPILE_DISABLED
        if use_compile and not _COMPILE_DISABLED and self.n_be > 0:
            try:
                core = _get_compiled_full(compile_mode)
                d = torch.zeros(self.Nn, dtype=dtype, device=device,
                                requires_grad=True)
                self._dt_buf.fill_(1.0)
                out = core(d, d.detach(), self._dt_buf, d.detach(),
                           self.N_gp, self.K_geom, self.Nw, self.detJw,
                           self.elements, self.elem_flat,
                           self.edge_N, self.edge_gnodes, self.edge_flat,
                           self.edge_Nw,
                           self.k_T_bp, self.k_V_bp,
                           self.cp_T_bp, self.cp_V_bp, self.Nn)
                out.backward()      # force backward compile too
                self._core = core
                if verbose:
                    print("[wfl-graph] torch.compile FULL core: ON")
            except Exception as e:
                _COMPILE_DISABLED = True
                print(f"[wfl-graph] torch.compile unavailable "
                      f"({type(e).__name__}: {str(e)[:100]}); eager core")

    def compute(self, T_new, T_old, dt_scalar, heat_source,
                normalize=False, reduction='mse'):
        if normalize or reduction != 'mse' or self.n_be == 0:
            return super().compute(T_new, T_old, dt_scalar, heat_source,
                                   normalize=normalize, reduction=reduction)
        if dt_scalar == 0:
            return torch.zeros((), device=self.device, dtype=self.dtype)

        if T_new.dtype != self.dtype:
            T_new = T_new.to(self.dtype)
            T_old = T_old.to(self.dtype)
            heat_source = heat_source.to(self.dtype)

        self._dt_buf.fill_(float(dt_scalar))
        return self._core(
            T_new, T_old, self._dt_buf, heat_source,
            self.N_gp, self.K_geom, self.Nw, self.detJw,
            self.elements, self.elem_flat,
            self.edge_N, self.edge_gnodes, self.edge_flat, self.edge_Nw,
            self.k_T_bp, self.k_V_bp, self.cp_T_bp, self.cp_V_bp, self.Nn)

    def compute_prefilled_dt(self, T_new, T_old, heat_source):
        """Same as compute(normalize=False, reduction='mse') but the caller
        has already set self._dt_buf. CUDA-graph-safe: no host-value bake-in
        -- a captured replay reads whatever dt the caller filled outside the
        graph, so per-step-varying dt works under capture.
        """
        return self._core(
            T_new, T_old, self._dt_buf, heat_source,
            self.N_gp, self.K_geom, self.Nw, self.detJw,
            self.elements, self.elem_flat,
            self.edge_N, self.edge_gnodes, self.edge_flat, self.edge_Nw,
            self.k_T_bp, self.k_V_bp, self.cp_T_bp, self.cp_V_bp, self.Nn)
