"""GRF initial-temperature and random heat-source generators.

Supports both 2D and 3D meshes:
  - 2D: surface heat source [W/mm^2] (Tri3 mesh)
  - 3D: volumetric heat source [W/mm^3] with Gaussian thickness decay (Tet4 mesh).
        Thickness axis is auto-detected as the smallest coordinate range so that
        rotated meshes (0 / 90 / 180 deg) are handled correctly.

Originally extracted from the 2D unsupervised-training reference for the
2D case, then unified with the 3D branch from the 3D reference
train_unsupervised.py.

Reproducibility convention:
    rng = np.random.default_rng(grf_seed + epoch * 10000 + sim_idx)
so each (epoch, sim) draws a deterministic IC + heat-source pair.
"""
import numpy as np

from waypoint_generator import compute_waypoints_v2


# --------------------------------------------------------------------
def generate_grf_ic(coords, T_min, T_max, length_scale, n_modes=50,
                    rng=None, alpha=1.0):
    """Generate a GRF temperature field on mesh nodes (2D or 3D).

    Args:
        coords: (N, 2) or (N, 3) node coordinates
        T_min, T_max: temperature range
        length_scale: correlation length [mm]
        n_modes: number of Fourier modes
        rng: numpy random generator
        alpha: power-law exponent (>1 -> wide T_min plateaus)

    Returns:
        (N,) temperature array
    """
    if rng is None:
        rng = np.random.default_rng()
    n_nodes = len(coords)
    dim = coords.shape[1]                                   # 2 or 3
    field = np.zeros(n_nodes, dtype=np.float32)
    for _ in range(n_modes):
        k_vec = rng.normal(0, 1.0 / length_scale, size=dim)
        phase = rng.uniform(0, 2 * np.pi)
        amp = rng.exponential(1.0)
        field += amp * np.cos(np.dot(coords, k_vec) + phase)
    f_min, f_max = field.min(), field.max()
    if f_max - f_min > 1e-12:
        field = (field - f_min) / (f_max - f_min)
    else:
        field[:] = 0.5
    if alpha != 1.0:
        field = field ** alpha
    field = T_min + field * (T_max - T_min)
    return field.astype(np.float32)


def _interpolate_waypoint(waypoints, t):
    """Interpolate (x, y, active) from 6D waypoints at time t."""
    times = [wp[0] for wp in waypoints]
    if t <= times[0]:
        return waypoints[0][1], waypoints[0][2], waypoints[0][5]
    if t >= times[-1]:
        return waypoints[-1][1], waypoints[-1][2], waypoints[-1][5]
    for i in range(len(times) - 1):
        if times[i] <= t <= times[i + 1]:
            dt_seg = times[i + 1] - times[i]
            a = (t - times[i]) / dt_seg if dt_seg > 0 else 0.0
            xc = (1 - a) * waypoints[i][1] + a * waypoints[i + 1][1]
            yc = (1 - a) * waypoints[i][2] + a * waypoints[i + 1][2]
            act = (1 - a) * waypoints[i][5] + a * waypoints[i + 1][5]
            return xc, yc, act
    return waypoints[-1][1], waypoints[-1][2], waypoints[-1][5]


def generate_grf_heat_source(coords, n_steps, dt, rng, dim=None):
    """Generate waypoint-based line heating heat source (DB generator settings).

    For 3D (dim=3): volumetric source [W/mm^3] with Gaussian decay along the
        thickness axis (auto-detected as the smallest coordinate range so that
        rotated meshes are handled correctly).
        Fixed:  sigma=10mm, Q_peak=14 W/mm^2 (-> Q_peak_vol via depth integration),
                sigma_z=5mm, ramp_time=2s
        (Matches the 3D reference implementation database_generator_rect_3d.py)

    For 2D (dim=2 or None): surface source [W/mm^2].
        Fixed:  sigma=10mm, Q_peak=0.8 W/mm^2, ramp_time=2s
        (Matches the 2D reference implementation database_generator_rect_2d.py)

    Random parameters (same for both):
        alpha(0-90 deg), n_lines(2-3), speed(5-10mm/s),
        cx_frac(0.4-0.6), beta_frac(-1~1),
        d_shorten(50% 0, else 0-0.45), jump_time(1-8s)

    Args:
        coords: (N, 2) or (N, 3) node coordinates
        n_steps, dt: time integration grid
        rng: numpy random generator
        dim: 2 or 3 (auto-inferred from coords.shape[1] if None)

    Returns:
        heat_source: (n_steps+1, N) heat source per node per timestep
                (W/mm^2 in 2D, W/mm^3 in 3D)
    """
    n_nodes = len(coords)
    if dim is None:
        dim = coords.shape[1]

    thick_decay = None
    if dim == 3:
        sigma = 10.0          # mm
        Q_peak = 14.0         # W/mm^2  (surface peak; converted to volumetric below)
        sigma_z = 5.0         # mm
        ramp_time = 2.0       # s

        # Auto-detect thickness axis (smallest coordinate range)
        ranges = [float(coords[:, i].max() - coords[:, i].min())
                  for i in range(3)]
        thick_axis = int(np.argmin(ranges))
        plate_axes = [i for i in range(3) if i != thick_axis]

        x = coords[:, plate_axes[0]]
        y = coords[:, plate_axes[1]]

        # Gaussian decay from thick_max surface
        t_coord = coords[:, thick_axis]
        t_max = float(t_coord.max())
        inv_2sigz2 = 1.0 / (2.0 * sigma_z ** 2)
        thick_decay = np.exp(-((t_max - t_coord) ** 2) * inv_2sigz2).astype(np.float32)

        # Convert Q_peak [W/mm^2] -> Q_peak_vol [W/mm^3]
        P = Q_peak * 2.0 * np.pi * sigma ** 2
        Q_peak_vol = P / (2.0 * np.pi * sigma ** 2 * np.sqrt(2.0 * np.pi) * sigma_z)
    else:
        sigma = 10.0          # mm
        Q_peak = 0.8          # W/mm^2
        Q_peak_vol = Q_peak   # 2D: same unit
        ramp_time = 2.0       # s
        x = coords[:, 0]
        y = coords[:, 1]

    x_min, y_min = float(x.min()), float(y.min())
    W = float(x.max()) - x_min
    H = float(y.max()) - y_min

    alpha_deg = rng.uniform(0.0, 90.0)
    cx_frac = rng.uniform(0.4, 0.6)
    beta_frac = rng.uniform(-1.0, 1.0)
    n_lines = int(rng.integers(2, 4))
    torch_speed = rng.uniform(5.0, 10.0)
    d_raw = rng.uniform(0.0, 1.0)
    d_shorten = 0.0 if d_raw < 0.5 else (d_raw - 0.5) * 2.0 * 0.45
    jump_time = rng.uniform(1.0, 8.0)

    waypoints, wp_meta = compute_waypoints_v2(
        W=W, H=H,
        alpha_deg=alpha_deg,
        cx_frac=cx_frac,
        beta_frac=beta_frac,
        n_lines=n_lines,
        d_shorten=d_shorten,
        torch_speed=torch_speed,
        ramp_time=ramp_time,
        jump_time=jump_time,
    )

    inv_2sig2 = 1.0 / (2.0 * sigma ** 2)
    T_weld_end = waypoints[-1][0]

    heat_source = np.zeros((n_steps + 1, n_nodes), dtype=np.float32)
    for ti in range(n_steps + 1):
        t = ti * dt
        if t > T_weld_end:
            break
        xc, yc, active = _interpolate_waypoint(waypoints, t)
        if active > 1e-6:
            r2 = (x - (xc + x_min)) ** 2 + (y - (yc + y_min)) ** 2
            q_xy = active * Q_peak_vol * np.exp(-r2 * inv_2sig2)
            if thick_decay is not None:
                heat_source[ti] = q_xy * thick_decay   # [W/mm^3]
            else:
                heat_source[ti] = q_xy                 # [W/mm^2]

    return heat_source
