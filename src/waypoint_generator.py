"""Waypoint geometry: PWL multi-line heating path generator (verbatim port).

Copied from the 2D and 3D reference generators
database_generator_rect_2d.py to keep clean baseline self-contained.
The math here is identical to the FEM database generator, so heat-source
distributions during training match the H5 dataset exactly.
"""
import numpy as np


# --------------------------------------------------------------------
def clip_line_to_rect(sx, sy, ex, ey, W, H):
    """Cohen-Sutherland: clip line segment to rect [0,W]x[0,H]."""
    INSIDE, LEFT, RIGHT, BOTTOM, TOP = 0, 1, 2, 4, 8

    def outcode(x, y):
        code = INSIDE
        if x < 0:    code |= LEFT
        elif x > W:  code |= RIGHT
        if y < 0:    code |= BOTTOM
        elif y > H:  code |= TOP
        return code

    x0, y0, x1, y1 = sx, sy, ex, ey
    code0, code1 = outcode(x0, y0), outcode(x1, y1)
    for _ in range(20):
        if not (code0 | code1):
            return x0, y0, x1, y1
        if code0 & code1:
            return None
        code_out = code0 if code0 else code1
        dx, dy = x1 - x0, y1 - y0
        if code_out & TOP:
            x = x0 + dx * (H - y0) / dy if abs(dy) > 1e-12 else x0; y = H
        elif code_out & BOTTOM:
            x = x0 + dx * (0 - y0) / dy if abs(dy) > 1e-12 else x0; y = 0.0
        elif code_out & RIGHT:
            y = y0 + dy * (W - x0) / dx if abs(dx) > 1e-12 else y0; x = W
        elif code_out & LEFT:
            y = y0 + dy * (0 - x0) / dx if abs(dx) > 1e-12 else y0; x = 0.0
        if code_out == code0:
            x0, y0 = x, y; code0 = outcode(x0, y0)
        else:
            x1, y1 = x, y; code1 = outcode(x1, y1)
    return None


def compute_fwd_bwd(mx, my, cos_a, sin_a, W, H):
    """Forward/backward reach from (mx,my) along (cos_a,sin_a) to rect bdry."""
    cands_f, cands_b = [], []
    if abs(cos_a) > 1e-12:
        t = (W - mx) / cos_a
        (cands_f if t > 0 else cands_b).append(abs(t))
        t = -mx / cos_a
        (cands_f if t > 0 else cands_b).append(abs(t))
    if abs(sin_a) > 1e-12:
        t = (H - my) / sin_a
        (cands_f if t > 0 else cands_b).append(abs(t))
        t = -my / sin_a
        (cands_f if t > 0 else cands_b).append(abs(t))
    t_fwd = min(cands_f) if cands_f else 0
    t_bwd = min(cands_b) if cands_b else 0
    return t_fwd, t_bwd


# --------------------------------------------------------------------
def compute_waypoints_v2(W, H, alpha_deg, cx_frac, beta_frac,
                         n_lines, d_shorten, torch_speed,
                         ramp_time=2.0, jump_time=3.0,
                         min_line_length=15.0):
    """6D waypoint generator (equation-based parameterization).

    Same as database_generator_rect_2d.compute_waypoints_v2.
    Returns waypoints list of [t, x, y, vx, vy, active] and metadata dict.
    """
    alpha = np.radians(alpha_deg)
    cx = cx_frac * W

    beta_max_ccw = np.arctan2(2 * cx, H)
    beta_max_cw  = np.arctan2(2 * (W - cx), H)
    beta = beta_frac * beta_max_ccw if beta_frac >= 0 else beta_frac * beta_max_cw

    dy_vec = np.array([-np.sin(beta), np.cos(beta)])
    dx_vec = np.array([np.cos(alpha), np.sin(alpha)])
    cos_a, sin_a = dx_vec

    O = np.array([cx, H / 2])

    if n_lines == 2:
        s_values = [-1/3, 1/3]
    else:
        s_values = [-1/4, 0, 1/4]

    raw_midpoints = []
    for s in s_values:
        M = O + s * H * dy_vec
        mx = float(np.clip(M[0], 2, W - 2))
        my = float(np.clip(M[1], 2, H - 2))
        raw_midpoints.append(np.array([mx, my]))

    fwd_bwd_list = [compute_fwd_bwd(M[0], M[1], cos_a, sin_a, W, H)
                    for M in raw_midpoints]

    line_segments = []
    for M, (t_fwd, t_bwd) in zip(raw_midpoints, fwd_bwd_list):
        if d_shorten == 0:
            start = M - t_bwd * dx_vec
            end   = M + t_fwd * dx_vec
        else:
            t_half_common = min(min(tf, tb) for tf, tb in fwd_bwd_list)
            actual_half = t_half_common * (1 - d_shorten)
            start = M - actual_half * dx_vec
            end   = M + actual_half * dx_vec

        clipped = clip_line_to_rect(start[0], start[1], end[0], end[1], W, H)
        if clipped is None:
            continue
        sx, sy, ex, ey = clipped
        seg_len = float(np.sqrt((ex - sx)**2 + (ey - sy)**2))
        if seg_len < min_line_length:
            continue
        line_segments.append((np.array([sx, sy]), np.array([ex, ey]), seg_len))

    if len(line_segments) == 0:
        cx_f, cy_f = W / 2, H / 2
        waypoints = [[0.0, cx_f, cy_f, 0.0, 0.0, 1.0],
                     [1.0, cx_f, cy_f, 0.0, 0.0, 0.0]]
        return waypoints, {
            'n_lines_actual': 0, 'T_weld_end': 1.0,
            'total_heated_distance': 0.0, 'line_lengths': [],
        }

    actual_n_lines = len(line_segments)
    ramp_dist = torch_speed * ramp_time

    waypoints = []
    current_time = 0.0
    total_heated_distance = 0.0
    line_lengths = []

    for line_idx, (start_xy, end_xy, seg_len) in enumerate(line_segments):
        travel_time = seg_len / torch_speed
        actual_ramp_dist = min(ramp_dist, seg_len / 4.0)
        actual_ramp_time = actual_ramp_dist / torch_speed

        direction = (end_xy - start_xy) / seg_len
        v = direction * torch_speed
        p_ramp_up_end = start_xy + direction * actual_ramp_dist
        p_ramp_down_start = end_xy - direction * actual_ramp_dist

        waypoints.append([current_time,
                          float(start_xy[0]), float(start_xy[1]),
                          float(v[0]), float(v[1]), 0.0])
        current_time += actual_ramp_time
        waypoints.append([current_time,
                          float(p_ramp_up_end[0]), float(p_ramp_up_end[1]),
                          float(v[0]), float(v[1]), 1.0])
        current_time += travel_time - 2.0 * actual_ramp_time
        waypoints.append([current_time,
                          float(p_ramp_down_start[0]), float(p_ramp_down_start[1]),
                          float(v[0]), float(v[1]), 1.0])
        current_time += actual_ramp_time
        waypoints.append([current_time,
                          float(end_xy[0]), float(end_xy[1]),
                          float(v[0]), float(v[1]), 0.0])

        total_heated_distance += seg_len
        line_lengths.append(seg_len)

        if line_idx < actual_n_lines - 1:
            next_start_xy, _, _ = line_segments[line_idx + 1]
            current_time += jump_time
            waypoints.append([current_time,
                              float(next_start_xy[0]), float(next_start_xy[1]),
                              0.0, 0.0, 0.0])

    metadata = {
        'n_lines_actual': actual_n_lines,
        'n_lines_requested': n_lines,
        'T_weld_end': current_time,
        'total_heated_distance': total_heated_distance,
        'line_lengths': line_lengths,
        'alpha_deg': alpha_deg,
        'beta_deg': float(np.degrees(beta)),
        'cx_frac': cx_frac,
        'd_shorten': d_shorten,
        'torch_speed': torch_speed,
        'jump_time': jump_time,
        'ramp_time': ramp_time,
    }
    return waypoints, metadata
