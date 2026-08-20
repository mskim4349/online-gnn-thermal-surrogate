"""
L2 Weak-Form (Galerkin) Physics Loss for 3D Heat Equation (Tet4)
================================================================
Optimized GPU implementation for 3D linear tetrahedral elements:
  - Constant dN_phys per element (Tet4) -> K_geom precomputed once
  - 4-point Gauss quadrature (degree 2) for nonlinear k(T), cp(T)
  - Vectorized over all Gauss points (no Python loop)
  - Single scatter_add per call

Residual (matching DOLFINx thermal_solver_3d.py):
  R_i = integral_Omega [rho*cp*dT/dt*phi_i + k*grad(T)*grad(phi_i) - Q*phi_i] dV
      + integral_dOmega h_film(T)*(T - T_inf)*phi_i dS

Unit: [W] (energy balance per node)
"""

import numpy as np
import torch
from collections import Counter
from physics_material import (
    RHO, T_AMBIENT,
    k_of_T, cp_of_T, h_film_of_T,
)


# ============================================================
# Tet4 reference element: vertices (0,0,0), (1,0,0), (0,1,0), (0,0,1)
# ============================================================
# Shape functions: N = [1-xi-eta-zeta, xi, eta, zeta]
# Gradients (constant w.r.t. xi, eta, zeta):
#   dN/dxi   = [-1, 1, 0, 0]
#   dN/deta  = [-1, 0, 1, 0]
#   dN/dzeta = [-1, 0, 0, 1]

_TET4_dN_REF = np.array([
    [-1.0, 1.0, 0.0, 0.0],   # dN/dxi
    [-1.0, 0.0, 1.0, 0.0],   # dN/deta
    [-1.0, 0.0, 0.0, 1.0],   # dN/dzeta
], dtype=np.float64)  # [3, 4]

# 4-point Gauss quadrature on reference tetrahedron (exact for degree 2)
# a = (5 - sqrt(5)) / 20,  b = (5 + 3*sqrt(5)) / 20
# Points: (a,a,a), (b,a,a), (a,b,a), (a,a,b)   Weights: 1/24 each
# Sum of weights = 4/24 = 1/6 = volume of reference tetrahedron
_a_tet = (5.0 - np.sqrt(5.0)) / 20.0
_b_tet = (5.0 + 3.0 * np.sqrt(5.0)) / 20.0

_GP_TET = np.array([
    [_a_tet, _a_tet, _a_tet],
    [_b_tet, _a_tet, _a_tet],
    [_a_tet, _b_tet, _a_tet],
    [_a_tet, _a_tet, _b_tet],
], dtype=np.float64)  # [4, 3]

_GW_TET = np.array([1.0 / 24.0, 1.0 / 24.0, 1.0 / 24.0, 1.0 / 24.0],
                    dtype=np.float64)  # [4]


def _tet4_N(xi, eta, zeta):
    """Tet4 shape functions at (xi, eta, zeta)."""
    return np.array([1.0 - xi - eta - zeta, xi, eta, zeta])


# ============================================================
# Tri3 boundary face quadrature (3-point Gauss on reference triangle)
# ============================================================
# Points: (1/6,1/6), (2/3,1/6), (1/6,2/3)   Weights: 1/6 each
# Sum of weights = 1/2 = area of reference triangle
_GP_TRI_FACE = np.array([
    [1.0 / 6, 1.0 / 6],
    [2.0 / 3, 1.0 / 6],
    [1.0 / 6, 2.0 / 3],
], dtype=np.float64)  # [3, 2]

_GW_TRI_FACE = np.array([1.0 / 6, 1.0 / 6, 1.0 / 6], dtype=np.float64)  # [3]


def _tri3_N(xi, eta):
    """Tri3 shape functions at (xi, eta)."""
    return np.array([1.0 - xi - eta, xi, eta])


# Tet4 face definitions: local node index triples
# Face i is the face opposite to vertex i (the face NOT containing vertex i)
# face 0 (opposite vertex 0): nodes (1,2,3)
# face 1 (opposite vertex 1): nodes (0,2,3)
# face 2 (opposite vertex 2): nodes (0,1,3)
# face 3 (opposite vertex 3): nodes (0,1,2)
_FACE_LOCAL = [(1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)]


class WeakFormLoss:
    """
    L2 Weak-Form physics loss for 3D Tet4 elements.

    Residual (matching DOLFINx thermal_solver_3d.py):
      R_i = integral_Omega [rho*cp*dT/dt*phi_i + k*grad(T)*grad(phi_i) - Q*phi_i] dV
          + integral_dOmega h_film(T)*(T - T_inf)*phi_i dS

    Usage:
        wf = WeakFormLoss(coords_np, elements_np, device)
        loss = wf.compute(T_new, T_old, dt, heat_source)
    """

    def __init__(self, coords_np, elements_np, device, dtype=torch.float32, verbose=True):
        """
        Precompute all geometry (one-time per mesh).

        Args:
            coords_np: [N, 3] node coordinates (numpy, float64)
            elements_np: [Ne, 4] tet4 element connectivity (numpy, int)
            device: torch device
            dtype: torch.float32 or torch.float64
        """
        self.device = device
        self.dtype = dtype
        self.verbose = verbose
        self.Nn = len(coords_np)
        self.Ne = len(elements_np)

        coords_3d = coords_np[:, :3].copy()

        # Elements as GPU tensor
        self.elements = torch.tensor(elements_np, dtype=torch.long, device=device)
        self.elem_flat = self.elements.reshape(-1)  # [Ne*4]

        # --- Volume geometry ---
        self._precompute_volume(coords_3d, elements_np, dtype)

        # --- Boundary geometry ---
        self._precompute_boundary_faces(coords_3d, elements_np, dtype)

        # --- Lumped-mass normalization weights ---
        self._precompute_patch_volume(coords_3d, elements_np, dtype)

        # Print info
        if verbose:
            mem_vol = (self.K_geom.nelement() + self.Nw.nelement() + self.detJw.nelement()) \
                * (4 if dtype == torch.float32 else 8)
            mem_surf = 0
            if self.n_bf > 0:
                mem_surf = (self.face_Nw.nelement() + self.face_gnodes.nelement() * 8) \
                    * (4 if dtype == torch.float32 else 8)
            print(f"[WeakFormLoss3D] Nn={self.Nn}, Ne={self.Ne}, "
                  f"n_boundary_faces={self.n_bf}, "
                  f"dtype={'f32' if dtype == torch.float32 else 'f64'}, "
                  f"GPU mem={(mem_vol + mem_surf) / 1024:.1f} KB")

    # ----------------------------------------------------------
    # Volume precomputation
    # ----------------------------------------------------------
    def _precompute_volume(self, coords_3d, elements_np, dtype):
        """Precompute K_geom, Nw, detJw for Tet4 volume integration."""
        n_gp = len(_GP_TET)
        ec = coords_3d[elements_np]  # [Ne, 4, 3]

        # Shape functions at each GP
        N_gp = np.zeros((n_gp, 4), dtype=np.float64)
        for g in range(n_gp):
            N_gp[g] = _tet4_N(_GP_TET[g, 0], _GP_TET[g, 1], _GP_TET[g, 2])

        # Jacobian (constant per element for Tet4)
        # J[e, a, b] = sum_i dN_ref[a, i] * ec[e, i, b]
        # dN_ref: [3, 4], ec: [Ne, 4, 3] -> J: [Ne, 3, 3]
        J = np.einsum('ai, eib -> eab', _TET4_dN_REF, ec)  # [Ne, 3, 3]
        detJ = np.linalg.det(J)       # [Ne]
        J_inv = np.linalg.inv(J)      # [Ne, 3, 3]
        abs_detJ = np.abs(detJ)       # [Ne]

        # Physical gradients of shape functions (constant per element)
        # dN_phys[e, i, d] = sum_a J_inv[e, d, a] * dN_ref[a, i]
        dN_phys = np.einsum('eda, ai -> eid', J_inv, _TET4_dN_REF)  # [Ne, 4, 3]

        # Geometric stiffness: K_geom[e, i, j] = sum_d dN_phys[e,i,d] * dN_phys[e,j,d]
        K_geom = np.einsum('eid, ejd -> eij', dN_phys, dN_phys)  # [Ne, 4, 4]

        # Nw[g, e, i] = N_gp[g, i] * w_g * |detJ_e|
        Nw = N_gp[:, np.newaxis, :] * (_GW_TET[:, np.newaxis] * abs_detJ[np.newaxis, :])[:, :, np.newaxis]
        # [n_gp, Ne, 4]

        # detJw[g, e] = w_g * |detJ_e|
        detJw = _GW_TET[:, np.newaxis] * abs_detJ[np.newaxis, :]  # [n_gp, Ne]

        # To GPU
        self.N_gp = torch.tensor(N_gp, dtype=dtype, device=self.device)      # [n_gp, 4]
        self.K_geom = torch.tensor(K_geom, dtype=dtype, device=self.device)  # [Ne, 4, 4]
        self.Nw = torch.tensor(Nw, dtype=dtype, device=self.device)          # [n_gp, Ne, 4]
        self.detJw = torch.tensor(detJw, dtype=dtype, device=self.device)    # [n_gp, Ne]

    # ----------------------------------------------------------
    # Boundary precomputation
    # ----------------------------------------------------------
    def _precompute_boundary_faces(self, coords_3d, elements_np, dtype):
        """Detect boundary faces and precompute triangle quadrature geometry.

        Boundary faces appear exactly once across all elements.
        """
        face_count = Counter()
        face_info = {}

        for ei, el in enumerate(elements_np):
            for ln0, ln1, ln2 in _FACE_LOCAL:
                gn = tuple(sorted([el[ln0], el[ln1], el[ln2]]))
                face_count[gn] += 1
                face_info[gn] = (ei, np.array([el[ln0], el[ln1], el[ln2]], dtype=np.int64))

        bf_list = []
        for fk, cnt in face_count.items():
            if cnt == 1:
                ei, gn = face_info[fk]
                bf_list.append((ei, gn))
        self.n_bf = len(bf_list)

        if self.n_bf == 0:
            self.face_gnodes = None
            self.face_Nw = None
            self.face_N = None
            return

        n_gp_face = len(_GP_TRI_FACE)

        # Tri3 shape functions at face GPs
        fN = np.zeros((n_gp_face, 3), dtype=np.float64)
        for g in range(n_gp_face):
            fN[g] = _tri3_N(_GP_TRI_FACE[g, 0], _GP_TRI_FACE[g, 1])

        fgn = np.zeros((self.n_bf, 3), dtype=np.int64)
        fdw = np.zeros((self.n_bf, n_gp_face), dtype=np.float64)

        for bi, (ei, gnodes) in enumerate(bf_list):
            fgn[bi] = gnodes
            p0 = coords_3d[gnodes[0]]
            p1 = coords_3d[gnodes[1]]
            p2 = coords_3d[gnodes[2]]
            # Triangle area = 0.5 * |cross(p1-p0, p2-p0)|
            v1 = p1 - p0
            v2 = p2 - p0
            cross = np.cross(v1, v2)
            face_area = 0.5 * np.linalg.norm(cross)
            # Mapping: physical dS = 2 * face_area * d(ref_area)
            # Since ref triangle has area 1/2 and GP weights sum to 1/2,
            # the physical weight is w_g * 2 * face_area
            for g in range(n_gp_face):
                fdw[bi, g] = _GW_TRI_FACE[g] * 2.0 * face_area

        # face_Nw[g, bf, i] = fN[g, i] * fdw[bf, g]
        face_Nw = fN[:, np.newaxis, :] * fdw.T[:, :, np.newaxis]  # [n_gp_face, n_bf, 3]

        self.face_N = torch.tensor(fN, dtype=dtype, device=self.device)             # [n_gp_face, 3]
        self.face_gnodes = torch.tensor(fgn, dtype=torch.long, device=self.device)  # [n_bf, 3]
        self.face_Nw = torch.tensor(face_Nw, dtype=dtype, device=self.device)       # [n_gp_face, n_bf, 3]

        if self.verbose:
            print(f"[WeakFormLoss3D] Boundary: {self.n_bf} faces")

    # ----------------------------------------------------------
    # Patch volume (for lumped-mass normalization)
    # ----------------------------------------------------------
    def _precompute_patch_volume(self, coords_3d, elements_np, dtype):
        """Precompute per-node patch volume V_patch_i = sum_{adj elems} V_e / 4.

        Used for lumped-mass normalization: R_i / V_patch_i makes the residual
        scale-invariant w.r.t. mesh size (units become [W/mm^3] instead of [W]).
        This removes the h^3 scaling that makes 3D WFL inherently larger than 2D.
        """
        patch_vol = np.zeros(self.Nn, dtype=np.float64)
        for e in range(self.Ne):
            ns = elements_np[e]
            p0, p1, p2, p3 = coords_3d[ns[0]], coords_3d[ns[1]], coords_3d[ns[2]], coords_3d[ns[3]]
            vol = abs(np.dot(p1 - p0, np.cross(p2 - p0, p3 - p0))) / 6.0
            for n in ns:
                patch_vol[n] += vol / 4.0

        # Clamp to avoid division by zero for degenerate elements
        patch_vol = np.maximum(patch_vol, 1e-30)
        self.patch_vol = torch.tensor(patch_vol, dtype=dtype, device=self.device)  # [Nn]
        if self.verbose:
            print(f"[WeakFormLoss3D] Patch volume: mean={patch_vol.mean():.3f}, "
                  f"min={patch_vol.min():.3f}, max={patch_vol.max():.3f} mm^3")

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
            heat_source: [N] volumetric heat source Q [W/mm^3]
                         (power per unit volume, enters as body source in 3D)
            normalize: if True, divide each nodal residual R_i by its patch
                       volume V_patch_i before squaring. This removes the h^3
                       mesh-size dependence and makes the loss scale comparable
                       to 2D (units become [W/mm^3]^2 instead of [W]^2).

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

        # Gather element data: [Ne, 4]
        T_elem = T_new[self.elements]
        dTdt_elem = dTdt[self.elements]
        Q_elem = heat_source[self.elements]

        # === Volume integral (all 4 GPs vectorized) ===

        # Interpolate to GPs: [n_gp, Ne]
        T_gp = torch.einsum('gi, ei -> ge', self.N_gp, T_elem)
        dTdt_gp = torch.einsum('gi, ei -> ge', self.N_gp, dTdt_elem)
        Q_gp = torch.einsum('gi, ei -> ge', self.N_gp, Q_elem)

        # Material properties at GPs: [n_gp, Ne]
        k_gp = k_of_T(T_gp)
        cp_gp = cp_of_T(T_gp)

        # Stiffness dot: K_geom[e,i,j] @ T_elem[e,j] -> [Ne, 4]
        # K_geom is constant per element (Tet4), same for all GPs
        stiff_dot = torch.einsum('eij, ej -> ei', self.K_geom, T_elem)  # [Ne, 4]

        # Mass: rho * cp * dTdt * Nw  ->  [n_gp, Ne, 4]
        mass = RHO * cp_gp.unsqueeze(-1) * dTdt_gp.unsqueeze(-1) * self.Nw

        # Stiffness: k * (K_geom @ T) * detJw  ->  [n_gp, Ne, 4]
        stiff = (k_gp * self.detJw).unsqueeze(-1) * stiff_dot.unsqueeze(0)

        # Heat source: -Q * Nw  ->  [n_gp, Ne, 4]
        source = -Q_gp.unsqueeze(-1) * self.Nw

        # Sum over GPs -> [Ne, 4], then scatter to global nodes
        contrib_vol = (mass + stiff + source).sum(dim=0)  # [Ne, 4]
        R.scatter_add_(0, self.elem_flat, contrib_vol.reshape(-1))

        # === Boundary integral: h_film(T) * (T - T_amb) ===
        if self.n_bf > 0 and self.face_gnodes is not None:
            T_face = T_new[self.face_gnodes]       # [n_bf, 3]
            face_flat = self.face_gnodes.reshape(-1)  # [n_bf*3]

            # Interpolate to face GPs: [n_gp_face, n_bf]
            T_gp_f = torch.einsum('gi, fi -> gf', self.face_N, T_face)

            # Combined convection + radiation film coefficient
            h_film = h_film_of_T(T_gp_f)                        # [n_gp_face, n_bf]
            bc_flux = h_film * (T_gp_f - T_AMBIENT)             # [n_gp_face, n_bf]

            # face_Nw: [n_gp_face, n_bf, 3], bc_flux: [n_gp_face, n_bf]
            surf_contrib = (bc_flux.unsqueeze(-1) * self.face_Nw).sum(dim=0)  # [n_bf, 3]
            R.scatter_add_(0, face_flat, surf_contrib.reshape(-1))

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

        if self.n_bf > 0 and self.face_gnodes is not None:
            T_face = T_new[self.face_gnodes]
            face_flat = self.face_gnodes.reshape(-1)

            T_gp_f = torch.einsum('gi, fi -> gf', self.face_N, T_face)
            h_film = h_film_of_T(T_gp_f)
            bc_flux = h_film * (T_gp_f - T_AMBIENT)

            surf_contrib = (bc_flux.unsqueeze(-1) * self.face_Nw).sum(dim=0)
            R.scatter_add_(0, face_flat, surf_contrib.reshape(-1))

        return R


# ============================================================
# CUDA-graph-safe variant
# ============================================================
class WeakFormLossGraph(WeakFormLoss):
    """CUDA-graph-safe 3D (Tet4) WFL.

    The parent compute() divides by a Python float dt, which a CUDA graph
    would BAKE into the recorded kernel. This subclass adds
    compute_prefilled_dt(): identical fp32 math, but dTdt divides by a
    persistent 0-dim GPU buffer the caller fills OUTSIDE the graph, so
    per-step-varying dt works under capture (rollout-GT mode). All ops are
    eager aten kernels -- capture-safe on Windows (no triton launcher).

    Geometry precompute is inherited verbatim from the parent.
    """

    def __init__(self, coords_np, elements_np, device, dtype=torch.float32,
                 verbose=True, **_ignored):     # accepts use_compile etc.
        super().__init__(coords_np, elements_np, device, dtype=dtype,
                         verbose=verbose)
        self._dt_buf = torch.zeros((), dtype=dtype, device=device)

    def compute_prefilled_dt(self, T_new, T_old, heat_source):
        """Parent compute(normalize=False, reduction='mse') with dt taken
        from self._dt_buf (filled by the caller before each replay)."""
        dTdt = (T_new - T_old) / self._dt_buf

        if T_new.dtype != self.dtype:
            T_new = T_new.to(self.dtype)
            dTdt = dTdt.to(self.dtype)
            heat_source = heat_source.to(self.dtype)

        R = torch.zeros(self.Nn, dtype=self.dtype, device=self.device)

        T_elem = T_new[self.elements]          # [Ne, 4]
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

        contrib_vol = (mass + stiff + source).sum(dim=0)   # [Ne, 4]
        R.scatter_add_(0, self.elem_flat, contrib_vol.reshape(-1))

        if self.n_bf > 0 and self.face_gnodes is not None:
            T_face = T_new[self.face_gnodes]               # [n_bf, 3]
            face_flat = self.face_gnodes.reshape(-1)
            T_gp_f = torch.einsum('gi, fi -> gf', self.face_N, T_face)
            h_film = h_film_of_T(T_gp_f)
            bc_flux = h_film * (T_gp_f - T_AMBIENT)
            surf_contrib = (bc_flux.unsqueeze(-1) * self.face_Nw).sum(dim=0)
            R.scatter_add_(0, face_flat, surf_contrib.reshape(-1))

        return torch.mean(R ** 2)
