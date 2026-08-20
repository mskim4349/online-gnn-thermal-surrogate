"""
Temperature-Dependent Material Properties (Piecewise Linear)

C-Mn Steel: 9-point data (0~1450C), piecewise linear interpolation.
k(T), cp(T), h_film(T) are safe at ALL temperatures:
  - Never goes negative
  - Extrapolation: constant beyond data range (last segment slope)

03 version used polynomial fits that go negative above 1224C (k) and 1500C (cp),
causing WFL divergence in rollout training.

Unit system: mm-based (W/(mm K), tonne/mm3, W/(mm2 K), etc.)
"""

import torch

# ============================================================
# Density [tonne/mm^3]
# ============================================================
RHO = 7.850e-6  # C-Mn steel, 7850 kg/m3

# ============================================================
# Boundary Condition Parameters
# ============================================================
T_AMBIENT = 25.0  # [deg C]


def h_film_of_T(T: torch.Tensor) -> torch.Tensor:
    """Combined convection+radiation film coefficient [W/(mm2 K)].
    Ghafouri (2020), Eq.6."""
    s = 1e-6
    h_low = 0.0668 * s * T
    h_high = (0.231 * T - 82.1) * s
    h = torch.where(T <= 500.0, h_low, h_high)
    return torch.clamp(h, min=0.0)


# ============================================================
# Piecewise Linear Interpolation Helper
# ============================================================
def _pwl_interp(T: torch.Tensor, T_bp: torch.Tensor, V_bp: torch.Tensor) -> torch.Tensor:
    """Piecewise linear interpolation with constant extrapolation.

    Args:
        T:    [*] temperature tensor
        T_bp: [K] sorted breakpoints (1D, on same device)
        V_bp: [K] values at breakpoints (1D, on same device)
    Returns:
        [*] interpolated values, clamped to V_bp[0]/V_bp[-1] outside range
    """
    # Clamp T to breakpoint range for safe indexing
    T_clamped = torch.clamp(T, T_bp[0], T_bp[-1])

    # Find segment index: searchsorted returns index where T would be inserted
    # We want the LEFT segment index, so subtract 1 and clamp
    idx = torch.searchsorted(T_bp, T_clamped, right=True) - 1
    idx = torch.clamp(idx, 0, len(T_bp) - 2)

    # Linear interpolation within segment
    T0 = T_bp[idx]
    T1 = T_bp[idx + 1]
    V0 = V_bp[idx]
    V1 = V_bp[idx + 1]

    frac = (T_clamped - T0) / (T1 - T0)
    return V0 + frac * (V1 - V0)


def _pwl_deriv(T: torch.Tensor, T_bp: torch.Tensor, V_bp: torch.Tensor) -> torch.Tensor:
    """Piecewise constant derivative (slope per segment).

    Outside breakpoint range: returns 0 (constant extrapolation).
    """
    in_range = (T >= T_bp[0]) & (T <= T_bp[-1])
    T_clamped = torch.clamp(T, T_bp[0], T_bp[-1])
    idx = torch.searchsorted(T_bp, T_clamped, right=True) - 1
    idx = torch.clamp(idx, 0, len(T_bp) - 2)

    slopes = (V_bp[1:] - V_bp[:-1]) / (T_bp[1:] - T_bp[:-1])  # [K-1]
    dv = slopes[idx]
    return torch.where(in_range, dv, torch.zeros_like(dv))


# ============================================================
# Data: C-Mn Steel -- 9 points
# ============================================================
_CMN_T = [0.0, 100.0, 300.0, 450.0, 550.0, 600.0, 720.0, 800.0, 1450.0]

# Thermal conductivity [W/(m K)] -> [W/(mm K)] via *1e-3
_CMN_k_SI = [51.9, 51.1, 46.1, 41.05, 37.5, 35.6, 30.64, 26.0, 29.45]
_CMN_k = [v * 1e-3 for v in _CMN_k_SI]

# Specific heat [J/(kg K)]
_CMN_cp = [450.0, 499.2, 565.5, 630.5, 705.5, 773.3, 1080.4, 931.0, 437.93]

# Pre-register as buffers (will be moved to device on first call)
_k_T_bp = None
_k_V_bp = None
_cp_T_bp = None
_cp_V_bp = None


def _ensure_buffers(device, dtype=torch.float32):
    global _k_T_bp, _k_V_bp, _cp_T_bp, _cp_V_bp
    if _k_T_bp is not None and _k_T_bp.device == device:
        return
    _k_T_bp = torch.tensor(_CMN_T, dtype=dtype, device=device)
    _k_V_bp = torch.tensor(_CMN_k, dtype=dtype, device=device)
    _cp_T_bp = torch.tensor(_CMN_T, dtype=dtype, device=device)
    _cp_V_bp = torch.tensor(_CMN_cp, dtype=dtype, device=device)


# ============================================================
# k(T): Thermal Conductivity [W/(mm K)]
# ============================================================
def k_of_T(T: torch.Tensor) -> torch.Tensor:
    """Thermal conductivity k(T) [W/(mm K)] -- piecewise linear, 9 points."""
    _ensure_buffers(T.device, T.dtype)
    return _pwl_interp(T, _k_T_bp, _k_V_bp)


def dk_dT_of_T(T: torch.Tensor) -> torch.Tensor:
    """dk/dT [W/(mm K C)] -- piecewise constant."""
    _ensure_buffers(T.device, T.dtype)
    return _pwl_deriv(T, _k_T_bp, _k_V_bp)


# ============================================================
# cp(T): Specific Heat [J/(kg K)]
# ============================================================
def cp_of_T(T: torch.Tensor) -> torch.Tensor:
    """Specific heat cp(T) [J/(kg K)] -- piecewise linear, 9 points."""
    _ensure_buffers(T.device, T.dtype)
    return _pwl_interp(T, _cp_T_bp, _cp_V_bp)


def dcp_dT_of_T(T: torch.Tensor) -> torch.Tensor:
    """dcp/dT [J/(kg K C)] -- piecewise constant."""
    _ensure_buffers(T.device, T.dtype)
    return _pwl_deriv(T, _cp_T_bp, _cp_V_bp)
