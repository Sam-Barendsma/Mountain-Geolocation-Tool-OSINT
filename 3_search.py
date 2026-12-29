#!/usr/bin/env python3
"""
Stage 3: Match a 1D photo skyline (`skyline.npy`) against a 360-degree DEM
horizon index (`dem_index.npz`) using parallel Numba 2.5D physics matching.

Includes:
  - Rectilinear-to-cylindrical wide-angle lens reprojection per tested FOV
  - Optional camera roll testing (`--rolls=-3,-1.5,0,1.5,3` for hand-held tilt)
  - Per-column confidence-weighted Pearson correlation (Weighted NCC) for
    elevation (`hNCC`), linear-detrended residual (`detrended_NCC`), and
    7-point smoothed 1st-derivative (`dNCC`)
  - Adaptive self-gating 2.5D atmospheric haze-to-log(distance) matching
  - Realistic camera-pitch plausibility penalty (`|pitch| > 12°`)
  - NaN cloud/obstacle masking support
  - Minimum terrain relief filter (`--min-relief 1.5°`) & amplitude ratio check
  - 3-tier Confidence indicator (HIGH / MEDIUM / LOW)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from numba import get_num_threads, njit, prange

R_EARTH_KM = 6371.0088
# Tight clean deadzone for log(dem_std / photo_std): 0.85x .. 1.18x gets zero penalty,
# while flatter hills or overly steep cliffs outside this band are firmly penalized.
AMP_RATIO_DEADZONE = math.log(1.18)

# Precomputed exact 3D pinhole pitch buckets (-22..+26 deg, 2 deg spacing -> <=1 deg max error).
PITCH_BUCKET_MIN_DEG = -22.0
PITCH_BUCKET_STEP_DEG = 2.0
PITCH_BUCKET_COUNT = 25


def parse_float_list(raw: str, name: str, lo: float, hi: float) -> list[float]:
    vals: list[float] = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        v = float(s)
        if v < lo or v > hi:
            raise ValueError(f"Invalid {name} ({v}): must be in [{lo}, {hi}].")
        vals.append(v)
    if not vals:
        raise ValueError(f"No valid {name} values provided.")
    return vals


def reproject_skyline_3d(
    skyline: np.ndarray,
    fov_deg: float,
    aspect_ratio: float,
    azi_step: float,
    n_azi: int,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    weights: np.ndarray | None = None,
    haze: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """
    Exact 3D rectilinear-to-cylindrical pinhole reprojection of a normalized 1D
    skyline `s(x)` (values in [0, 1], 0 = bottom, 1 = top; NaNs allowed) with
    explicit camera roll and pitch (`R_pitch @ R_roll`):

      dx_r = dx * cos(r) - dy * sin(r)
      dy_r = dx * sin(r) + dy * cos(r)
      X_w  = dx_r
      Y_w  = dy_r * cos(p) + f_px * sin(p)
      Z_w  = -dy_r * sin(p) + f_px * cos(p)
      alpha(x) = atan2(X_w, Z_w)
      theta(x) = atan2(Y_w, hypot(X_w, Z_w))

    Accounting for non-zero camera pitch eliminates the `p * (1 - cos(alpha))`
    parabolic bowing artifact (~3 deg at 70 deg FOV, +18 deg pitch) that occurs
    when pitch is approximated as a constant vertical offset.

    Optionally reprojects per-column `weights` and `haze` onto the exact same
    uniform cylindrical azimuth grid.
    """
    w = len(skyline)
    h = float(w) / max(0.25, float(aspect_ratio))
    half_w = 0.5 * float(w)
    half_fov_rad = math.radians(fov_deg * 0.5)
    f_px = half_w / math.tan(half_fov_rad)

    xs = np.arange(w, dtype=np.float64) + 0.5
    dx = xs - half_w
    dy = (skyline.astype(np.float64) - 0.5) * h
    finite = np.isfinite(dy)

    cr = math.cos(math.radians(roll_deg))
    sr = math.sin(math.radians(roll_deg))
    cp = math.cos(math.radians(pitch_deg))
    sp = math.sin(math.radians(pitch_deg))

    # Nominal frame azimuth bounds (using median finite dy if an edge pixel is NaN).
    dy_med = float(np.median(dy[finite])) if np.any(finite) else 0.0
    dy_edges = np.array(
        [dy[0] if finite[0] else dy_med, dy[-1] if finite[-1] else dy_med],
        dtype=np.float64,
    )
    dx_edges = np.array([dx[0], dx[-1]], dtype=np.float64)
    dx_e_r = dx_edges * cr - dy_edges * sr
    dy_e_r = dx_edges * sr + dy_edges * cr
    z_e = -dy_e_r * sp + f_px * cp
    a_edges = np.degrees(np.arctan2(dx_e_r, np.maximum(1e-6, z_e)))
    a_lo = float(min(a_edges[0], a_edges[1]))
    a_hi = float(max(a_edges[0], a_edges[1]))
    span = max(azi_step * 3.0, a_hi - a_lo)
    n_bins = max(4, min(n_azi - 1, int(round(span / azi_step)) + 1))
    alpha_grid_deg = np.linspace(a_lo, a_hi, n_bins, dtype=np.float64)

    if abs(roll_deg) > 1e-6:
        dx_r = dx * cr - dy * sr
        dy_r = dx * sr + dy * cr
    else:
        dx_r = dx
        dy_r = dy

    x_w = dx_r
    y_w = dy_r * cp + f_px * sp
    z_w = -dy_r * sp + f_px * cp

    valid_ray = finite & (z_w > 1e-6)
    alpha_x_deg = np.full(w, np.nan, dtype=np.float64)
    theta_x_deg = np.full(w, np.nan, dtype=np.float64)
    if np.any(valid_ray):
        alpha_x_deg[valid_ray] = np.degrees(np.arctan2(x_w[valid_ray], z_w[valid_ray]))
        theta_x_deg[valid_ray] = np.degrees(
            np.arctan2(y_w[valid_ray], np.hypot(x_w[valid_ray], z_w[valid_ray]))
        )

    theta_grid = np.full(n_bins, np.nan, dtype=np.float64)
    w_grid = np.zeros(n_bins, dtype=np.float64) if weights is not None else None
    hz_grid = np.full(n_bins, np.nan, dtype=np.float64) if haze is not None else None

    w_arr = weights.astype(np.float64) if weights is not None else None
    hz_arr = haze.astype(np.float64) if haze is not None else None

    if int(np.sum(valid_ray)) >= 2:
        padded = np.concatenate(([False], valid_ray, [False]))
        diff = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1) - 1
        for s_i, e_i in zip(starts, ends):
            if e_i - s_i < 1:
                continue
            seg_a = alpha_x_deg[s_i : e_i + 1]
            seg_t = theta_x_deg[s_i : e_i + 1]
            # Guarantee strictly non-decreasing azimuth order even at steep cliffs under roll.
            if np.any(np.diff(seg_a) < 0.0):
                order = np.argsort(seg_a, kind="mergesort")
                seg_a = seg_a[order]
                seg_t = seg_t[order]
                seg_w = w_arr[s_i : e_i + 1][order] if w_arr is not None else None
                seg_hz = hz_arr[s_i : e_i + 1][order] if hz_arr is not None else None
            else:
                seg_w = w_arr[s_i : e_i + 1] if w_arr is not None else None
                seg_hz = hz_arr[s_i : e_i + 1] if hz_arr is not None else None

            in_seg = (alpha_grid_deg >= float(seg_a[0])) & (alpha_grid_deg <= float(seg_a[-1]))
            if not np.any(in_seg):
                continue
            theta_grid[in_seg] = np.interp(alpha_grid_deg[in_seg], seg_a, seg_t)
            if w_grid is not None and seg_w is not None:
                w_grid[in_seg] = np.interp(alpha_grid_deg[in_seg], seg_a, np.nan_to_num(seg_w, nan=0.0))
            if hz_grid is not None and seg_hz is not None:
                hz_fin = np.isfinite(seg_hz)
                if np.all(hz_fin):
                    hz_grid[in_seg] = np.interp(alpha_grid_deg[in_seg], seg_a, seg_hz)
                elif int(np.sum(hz_fin)) >= 2:
                    hz_grid[in_seg] = np.interp(alpha_grid_deg[in_seg], seg_a[hz_fin], seg_hz[hz_fin])

    return (
        alpha_grid_deg.astype(np.float32),
        theta_grid.astype(np.float32),
        np.clip(w_grid, 0.0, 1.0).astype(np.float32) if w_grid is not None else None,
        hz_grid.astype(np.float32) if hz_grid is not None else None,
    )


def reproject_skyline_cylindrical(
    skyline: np.ndarray,
    fov_deg: float,
    aspect_ratio: float,
    n_bins: int,
    roll_deg: float = 0.0,
    pitch_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Rectilinear-to-cylindrical reprojection of a normalized 1D skyline `s(x)`
    (values in [0, 1], 0 = bottom, 1 = top; NaNs allowed) onto `n_bins` uniform
    azimuth bins, with exact 3D camera pitch and roll rotation.
    """
    azi_step = fov_deg / float(max(1, n_bins - 1))
    alpha_g, theta_g, _, _ = reproject_skyline_3d(
        skyline,
        fov_deg=fov_deg,
        aspect_ratio=aspect_ratio,
        azi_step=azi_step,
        n_azi=max(720, n_bins + 4),
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
    )
    if len(theta_g) == n_bins:
        return alpha_g, theta_g
    # Resample to exact requested n_bins if pitch shifted the horizontal azimuth span slightly.
    a_out = np.linspace(float(alpha_g[0]), float(alpha_g[-1]), n_bins, dtype=np.float64)
    fin = np.isfinite(theta_g)
    if np.all(fin):
        t_out = np.interp(a_out, alpha_g.astype(np.float64), theta_g.astype(np.float64))
    elif int(np.sum(fin)) >= 2:
        t_out = np.full(n_bins, np.nan, dtype=np.float64)
        padded = np.concatenate(([False], fin, [False]))
        diff = np.diff(padded.astype(np.int8))
        for s_i, e_i in zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1) - 1):
            if e_i - s_i < 1:
                continue
            seg_a = alpha_g[s_i : e_i + 1].astype(np.float64)
            seg_t = theta_g[s_i : e_i + 1].astype(np.float64)
            in_seg = (a_out >= float(seg_a[0])) & (a_out <= float(seg_a[-1]))
            if np.any(in_seg):
                t_out[in_seg] = np.interp(a_out[in_seg], seg_a, seg_t)
    else:
        t_out = np.full(n_bins, np.nan, dtype=np.float64)
    return a_out.astype(np.float32), t_out.astype(np.float32)


def reproject_array_cylindrical(
    arr_1d: np.ndarray,
    fov_deg: float,
    n_bins: int,
) -> np.ndarray:
    """
    Reproject any 1D per-column feature array (e.g. `skyline_weights.npy` or
    `skyline_haze.npy`) from rectilinear pixel columns onto the exact same
    uniform cylindrical azimuth grid `[-fov/2, +fov/2]` as `reproject_skyline_cylindrical`.
    Preserves NaN segments independently.
    """
    w = len(arr_1d)
    half_w = 0.5 * float(w)
    half_fov_rad = math.radians(fov_deg * 0.5)
    f_px = half_w / math.tan(half_fov_rad)

    xs = np.arange(w, dtype=np.float64) + 0.5
    dx = xs - half_w
    alpha_x_deg = np.degrees(np.arctan2(dx, f_px))
    alpha_grid_deg = np.linspace(-0.5 * fov_deg, 0.5 * fov_deg, n_bins, dtype=np.float64)

    vals = arr_1d.astype(np.float64)
    finite = np.isfinite(vals)
    if np.all(finite):
        out = np.interp(alpha_grid_deg, alpha_x_deg, vals)
    elif int(np.sum(finite)) >= 2:
        out = np.full(n_bins, np.nan, dtype=np.float64)
        padded = np.concatenate(([False], finite, [False]))
        diff = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1) - 1
        for s_i, e_i in zip(starts, ends):
            if e_i - s_i < 1:
                continue
            seg_a = alpha_x_deg[s_i : e_i + 1]
            seg_v = vals[s_i : e_i + 1]
            in_seg = (alpha_grid_deg >= float(seg_a[0])) & (alpha_grid_deg <= float(seg_a[-1]))
            if np.any(in_seg):
                out[in_seg] = np.interp(alpha_grid_deg[in_seg], seg_a, seg_v)
    else:
        out = np.full(n_bins, np.nan, dtype=np.float64)
    return out.astype(np.float32)


def reproject_sub_layer_on_grid(
    sub_skyline: np.ndarray,
    fov_deg: float,
    aspect_ratio: float,
    alpha_grid_deg: np.ndarray,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
) -> np.ndarray:
    """
    Reproject a normalized 1D sub-ridge curve (values in [0, 1], NaNs allowed)
    onto the exact cylindrical azimuth grid `alpha_grid_deg` produced for the
    main horizon under the same `(fov_deg, pitch_deg, roll_deg)`.
    """
    w = len(sub_skyline)
    n_bins = len(alpha_grid_deg)
    theta_grid = np.full(n_bins, np.nan, dtype=np.float64)
    finite = np.isfinite(sub_skyline)
    if int(np.sum(finite)) < 2:
        return theta_grid.astype(np.float32)

    h = float(w) / max(0.25, float(aspect_ratio))
    half_w = 0.5 * float(w)
    half_fov_rad = math.radians(fov_deg * 0.5)
    f_px = half_w / math.tan(half_fov_rad)

    xs = np.arange(w, dtype=np.float64) + 0.5
    dx = xs - half_w
    dy = (sub_skyline.astype(np.float64) - 0.5) * h

    cr = math.cos(math.radians(roll_deg))
    sr = math.sin(math.radians(roll_deg))
    cp = math.cos(math.radians(pitch_deg))
    sp = math.sin(math.radians(pitch_deg))

    if abs(roll_deg) > 1e-6:
        dx_r = dx * cr - dy * sr
        dy_r = dx * sr + dy * cr
    else:
        dx_r = dx
        dy_r = dy

    x_w = dx_r
    y_w = dy_r * cp + f_px * sp
    z_w = -dy_r * sp + f_px * cp

    valid_ray = finite & (z_w > 1e-6)
    if int(np.sum(valid_ray)) < 2:
        return theta_grid.astype(np.float32)

    alpha_x_deg = np.full(w, np.nan, dtype=np.float64)
    theta_x_deg = np.full(w, np.nan, dtype=np.float64)
    alpha_x_deg[valid_ray] = np.degrees(np.arctan2(x_w[valid_ray], z_w[valid_ray]))
    theta_x_deg[valid_ray] = np.degrees(
        np.arctan2(y_w[valid_ray], np.hypot(x_w[valid_ray], z_w[valid_ray]))
    )

    ag = alpha_grid_deg.astype(np.float64)
    padded = np.concatenate(([False], valid_ray, [False]))
    diff = np.diff(padded.astype(np.int8))
    for s_i, e_i in zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1) - 1):
        if e_i - s_i < 1:
            continue
        seg_a = alpha_x_deg[s_i : e_i + 1]
        seg_t = theta_x_deg[s_i : e_i + 1]
        if np.any(np.diff(seg_a) < 0.0):
            order = np.argsort(seg_a, kind="mergesort")
            seg_a = seg_a[order]
            seg_t = seg_t[order]
        in_seg = (ag >= float(seg_a[0])) & (ag <= float(seg_a[-1]))
        if np.any(in_seg):
            theta_grid[in_seg] = np.interp(ag[in_seg], seg_a, seg_t)

    return theta_grid.astype(np.float32)


def smooth_gaussian_segments(arr: np.ndarray, kernel_size: int = 7) -> np.ndarray:
    """
    Apply a binomial Gaussian smoothing kernel independently to each contiguous
    finite segment, preserving NaN cloud/obstacle gaps cleanly:
      - `kernel_size == 3`: [1,2,1]/4 (~1.0 deg on 0.5 deg grid, anti-jitter for manual detail)
      - `kernel_size == 5`: [1,4,6,4,1]/16 (~2.0 deg on 0.5 deg grid, narrow FOV)
      - `kernel_size == 7`: [1,6,15,20,15,6,1]/64 (~3.0 deg on 0.5 deg grid, wide FOV)
      - `kernel_size == 9`: [1,8,28,56,70,56,28,8,1]/256 (~4.0 deg baseline for bandpass detail)
    """
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float32)
    fin = np.isfinite(arr)
    if not np.any(fin):
        return out

    if kernel_size <= 3:
        kernel = np.array([1.0, 2.0, 1.0], dtype=np.float64) / 4.0
        pad_w = 1
    elif kernel_size <= 5:
        kernel = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64) / 16.0
        pad_w = 2
    elif kernel_size <= 7:
        kernel = np.array([1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0], dtype=np.float64) / 64.0
        pad_w = 3
    else:
        kernel = np.array([1.0, 8.0, 28.0, 56.0, 70.0, 56.0, 28.0, 8.0, 1.0], dtype=np.float64) / 256.0
        pad_w = 4
    padded_mask = np.concatenate(([False], fin, [False]))
    diff = np.diff(padded_mask.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1) - 1

    for s_i, e_i in zip(starts, ends):
        seg = arr[s_i : e_i + 1].astype(np.float64)
        if len(seg) < 3:
            out[s_i : e_i + 1] = seg.astype(np.float32)
            continue
        seg_pad = np.pad(seg, (pad_w, pad_w), mode="edge")
        sm = np.convolve(seg_pad, kernel, mode="valid")
        out[s_i : e_i + 1] = sm.astype(np.float32)
    return out


def compute_weighted_bandpass_query(
    q_deg: np.ndarray,
    w_norm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    Compute the weighted local-prominence bandpass residual (`sm3(q) - sm9(q)`)
    capturing fine peaks, saddles, and notches (~1.0..4.0 deg angular scale)
    while remaining insensitive to 1-2 px hand jitter.
    Returns `(hp_w_norm, hp_wq_unit, use_hp)`.
    """
    m = len(q_deg)
    zeros = np.zeros(m, dtype=np.float32)
    q3 = smooth_gaussian_segments(q_deg, kernel_size=3)
    q9 = smooth_gaussian_segments(q_deg, kernel_size=9)
    valid = np.isfinite(q3) & np.isfinite(q9) & (w_norm > 0.0)
    if int(np.sum(valid)) < 6:
        return zeros, zeros, False

    w = np.where(valid, w_norm.astype(np.float64), 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        return zeros, zeros, False
    w /= w_sum

    hp = np.where(valid, q3.astype(np.float64) - q9.astype(np.float64), 0.0)
    hp_mean = float(np.sum(w * hp))
    hp_c = np.where(valid, hp - hp_mean, 0.0)
    hp_norm = math.sqrt(float(np.sum(w * hp_c * hp_c)))
    if hp_norm <= 1e-5:
        return zeros, zeros, False

    hp_wq_unit = (w * hp_c / hp_norm).astype(np.float32)
    return w.astype(np.float32), hp_wq_unit, True


def compute_weighted_derivative_query(
    q_deg: np.ndarray,
    w_norm: np.ndarray,
    deriv_kernel_size: int = 7,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Compute the scale-consistent smoothed 1st derivative of `q_deg` strictly
    within contiguous finite segments and build normalized derivative weights
    `dw_norm` and zero-sum weighted query vector `dwq_unit` (so weighted
    Pearson NCC is simply `sum(dwq_unit * dh) / sqrt(d_wvar)`).
    Returns `(dw_norm, dwq_unit, n_dq_valid)`.
    """
    m = len(q_deg)
    md = max(1, m - 1)
    q_sm = smooth_gaussian_segments(q_deg, kernel_size=deriv_kernel_size)
    fin = np.isfinite(q_sm) & (w_norm > 0.0)
    dq_valid = fin[:-1] & fin[1:]
    n_valid = int(np.sum(dq_valid))
    if n_valid < 2:
        return np.zeros(md, dtype=np.float32), np.zeros(md, dtype=np.float32), 0

    dw = np.zeros(md, dtype=np.float64)
    dw[dq_valid] = 0.5 * (w_norm[:-1][dq_valid].astype(np.float64) + w_norm[1:][dq_valid].astype(np.float64))
    dw_sum = float(np.sum(dw))
    if dw_sum <= 1e-12:
        return np.zeros(md, dtype=np.float32), np.zeros(md, dtype=np.float32), 0
    dw /= dw_sum

    dq_raw = np.zeros(md, dtype=np.float64)
    dq_raw[dq_valid] = q_sm[1:][dq_valid].astype(np.float64) - q_sm[:-1][dq_valid].astype(np.float64)
    dq_wmean = float(np.sum(dw * dq_raw))
    dq_wc = np.zeros(md, dtype=np.float64)
    dq_wc[dq_valid] = dq_raw[dq_valid] - dq_wmean
    dq_wnorm = math.sqrt(float(np.sum(dw * dq_wc * dq_wc)))
    if dq_wnorm <= 1e-8:
        return np.zeros(md, dtype=np.float32), np.zeros(md, dtype=np.float32), 0

    dwq_unit = (dw * dq_wc / dq_wnorm).astype(np.float32)
    return dw.astype(np.float32), dwq_unit, n_valid


def compute_weighted_detrended_query(
    q_deg: np.ndarray,
    w_norm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    Build weighted orthonormal centered slope basis `wu_unit` and weighted
    linearly-detrended query residual `wrq_unit` over valid weighted bins.

    Under inner product `<a, b>_w = sum(w_norm * a * b)`:
      u_dot  = sum(wu_unit * h)
      r_wvar = h_wvar - u_dot^2
      detrended_NCC = sum(wrq_unit * h) / sqrt(r_wvar)

    Returns `(wu_unit, wrq_unit, use_detrend)`.
    """
    m = len(q_deg)
    valid = (w_norm > 0.0) & np.isfinite(q_deg)
    if int(np.sum(valid)) < 4:
        return np.zeros(m, dtype=np.float32), np.zeros(m, dtype=np.float32), False

    w = np.where(valid, w_norm.astype(np.float64), 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        return np.zeros(m, dtype=np.float32), np.zeros(m, dtype=np.float32), False
    w /= w_sum

    ks = np.arange(m, dtype=np.float64)
    k_wmean = float(np.sum(w * ks))
    u = np.where(valid, ks - k_wmean, 0.0)
    u_wnorm = math.sqrt(float(np.sum(w * u * u)))
    if u_wnorm <= 1e-8:
        return np.zeros(m, dtype=np.float32), np.zeros(m, dtype=np.float32), False
    u_hat = u / u_wnorm
    wu_unit = w * u_hat

    q_vals = np.where(valid, q_deg.astype(np.float64), 0.0)
    q_wmean = float(np.sum(w * q_vals))
    q_wc = np.where(valid, q_vals - q_wmean, 0.0)
    q_wnorm = math.sqrt(float(np.sum(w * q_wc * q_wc)))

    slope_proj = float(np.sum(wu_unit * q_wc))
    rq = np.where(valid, q_wc - slope_proj * u_hat, 0.0)
    rq_wnorm = math.sqrt(float(np.sum(w * rq * rq)))

    # If the query itself is nearly a straight line, disable detrended NCC safely.
    if rq_wnorm <= 1e-6 or (q_wnorm > 1e-8 and (rq_wnorm / q_wnorm) < 1e-3):
        return wu_unit.astype(np.float32), np.zeros(m, dtype=np.float32), False

    wrq_unit = w * (rq / rq_wnorm)
    return wu_unit.astype(np.float32), wrq_unit.astype(np.float32), True


def compute_haze_query_and_gate(
    haze_bins: np.ndarray,
    w_norm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Compute the adaptive self-gating haze confidence `haze_gate` in [0.0, 1.0]
    plus normalized weights `whz_norm` and zero-sum weighted query `whz_unit`.

    - Grayscale photos (`haze == 0`) or dry/flat-clarity scenes (span <= 0.09 or
      std <= 0.035) yield `haze_gate == 0.0` so matching is 100% unchanged.
    - Strong near-to-far atmospheric haze gradients yield `haze_gate -> 1.0`.
    """
    m = len(haze_bins)
    zeros = np.zeros(m, dtype=np.float32)
    valid = (w_norm > 0.0) & np.isfinite(haze_bins)
    if int(np.sum(valid)) < 8:
        return zeros, zeros, 0.0

    w = np.where(valid, w_norm.astype(np.float64), 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        return zeros, zeros, 0.0
    w /= w_sum

    hz_vals = np.where(valid, haze_bins.astype(np.float64), 0.0)
    hz_valid = haze_bins[valid].astype(np.float64)
    hz_p85 = float(np.percentile(hz_valid, 85.0))
    hz_span = float(np.percentile(hz_valid, 90.0) - np.percentile(hz_valid, 10.0))
    hz_wmean = float(np.sum(w * hz_vals))
    hz_wc = np.where(valid, hz_vals - hz_wmean, 0.0)
    hz_wstd = math.sqrt(float(np.sum(w * hz_wc * hz_wc)))

    gate_span = float(np.clip((hz_span - 0.09) / 0.16, 0.0, 1.0))
    gate_std = float(np.clip((hz_wstd - 0.035) / 0.065, 0.0, 1.0))
    # Require genuinely high atmospheric veil on the haziest ~15% of the ridge
    # so close-range scenes with minor shadow/lighting variation or a small edge
    # cloudlet never trigger distant-haze penalties.
    gate_level = float(np.clip((hz_p85 - 0.38) / 0.22, 0.0, 1.0))
    haze_gate = gate_span * gate_std * gate_level
    if haze_gate <= 1e-4 or hz_wstd <= 1e-6:
        return zeros, zeros, 0.0

    whz_unit = (w * hz_wc / hz_wstd).astype(np.float32)
    return w.astype(np.float32), whz_unit, float(haze_gate)


def build_valid_center_mask(
    n_azi: int, azi_step: float, n_bins: int, azi_min: float, azi_max: float
) -> np.ndarray:
    """
    Return a boolean mask (length `n_azi`) per window start index `s` indicating
    whether its center azimuth lies inside `[azi_min, azi_max]`.
    Supports wrap-around across North (e.g. `--azi-min 315 --azi-max 45`).
    """
    starts = np.arange(n_azi, dtype=np.float64) * azi_step
    centers = (starts + 0.5 * (n_bins - 1) * azi_step) % 360.0

    span = azi_max - azi_min
    if span >= 360.0 - 1e-6:
        return np.ones(n_azi, dtype=np.bool_)

    a_min = azi_min % 360.0
    a_max = azi_max % 360.0
    if a_min <= a_max:
        return (centers >= a_min - 1e-6) & (centers <= a_max + 1e-6)
    return (centers >= a_min - 1e-6) | (centers <= a_max + 1e-6)


@njit(parallel=True, fastmath=True, cache=True)
def match_batch_numba(
    horizons: np.ndarray,
    haze_phys: np.ndarray,
    sub_elevs: np.ndarray,
    sub_dists: np.ndarray,
    horizon_dists_u16: np.ndarray,
    p_vals: np.ndarray,
    q_fov_idx: np.ndarray,
    q_rolls: np.ndarray,
    q_prior_pen: np.ndarray,
    q_b0_idx: np.ndarray,
    q_q0_mean: np.ndarray,
    q_inv_slope_q: np.ndarray,
    q_use_5pt: np.ndarray,
    q_sub_sigma: np.ndarray,
    q_pos_pitch_dz: np.ndarray,
    q_valid_starts: np.ndarray,
    b_nbins: np.ndarray,
    b_q_wmean: np.ndarray,
    b_exp_std: np.ndarray,
    b_w_norm: np.ndarray,
    b_wq_unit: np.ndarray,
    b_wu_unit: np.ndarray,
    b_wrq_unit: np.ndarray,
    b_use_detrend: np.ndarray,
    b_all_valid: np.ndarray,
    detrend_weight: float,
    b_dw_norm: np.ndarray,
    b_dwq_unit: np.ndarray,
    b_use_deriv: np.ndarray,
    b_fdw_norm: np.ndarray,
    b_fdwq_unit: np.ndarray,
    b_use_fderiv: np.ndarray,
    b_hp_w_norm: np.ndarray,
    b_hp_wq_unit: np.ndarray,
    b_use_hp: np.ndarray,
    b_whz_norm: np.ndarray,
    b_whz_unit: np.ndarray,
    b_eff_haze_w: np.ndarray,
    b_haze_gate: np.ndarray,
    b_sub_q: np.ndarray,
    sub_layer_weights: np.ndarray,
    sub_ridge_weight: float,
    p_min: float,
    inv_p_step: float,
    min_relief_deg: float,
    amp_weight: float,
    amp_deadzone: float,
    deriv_weight: float,
    detail_weight: float,
    prox_pen_weight: float,
    pitch_deadzone_deg: float,
    pitch_pen_rate: float,
    best_scores: np.ndarray,
    best_starts: np.ndarray,
    best_fov_idx: np.ndarray,
    best_rolls: np.ndarray,
    best_pitches: np.ndarray,
    best_nbins: np.ndarray,
) -> None:
    """
    Evaluate all (FOV, roll) query combinations in a single parallel pass over
    observers with exact upper-bound pruning across height, detrend, derivative,
    manual fine-detail, 1D atmospheric haze, and multi-layer DEM occlusion ridges.
    """
    n_obs, n_azi = horizons.shape
    n_q = q_fov_idx.shape[0]
    n_p = p_vals.shape[0]
    max_m = b_w_norm.shape[2]
    max_md = b_dw_norm.shape[2]
    ext_len = n_azi + max_m
    d_ext_len = n_azi + max_md

    min_var_sum_lb = 0.5 * min_relief_deg * min_relief_deg
    has_haze_dem = haze_phys.shape[0] == n_obs and haze_phys.shape[1] == n_azi
    n_sub_q = sub_layer_weights.shape[0]
    has_sub_dem = (
        sub_ridge_weight > 0.0
        and n_sub_q > 0
        and sub_elevs.shape[0] == n_obs
        and sub_elevs.shape[1] == n_azi
        and sub_dists.shape[0] == n_obs
        and sub_dists.shape[1] == n_azi
    )
    n_dem_sub = sub_elevs.shape[2] if has_sub_dem else 0
    has_hdist = horizon_dists_u16.shape[0] == n_obs and horizon_dists_u16.shape[1] == n_azi

    need_5pt = False
    need_7pt = False
    need_detail = False
    any_haze_or_dist = has_haze_dem and prox_pen_weight > 0.0
    for qi in range(n_q):
        q_has_deriv = False
        for bi in range(n_p):
            if deriv_weight > 0.0 and b_use_deriv[qi, bi]:
                q_has_deriv = True
            if detail_weight > 0.0 and (b_use_fderiv[qi, bi] or b_use_hp[qi, bi]):
                need_detail = True
            if has_haze_dem and (b_eff_haze_w[qi, bi] > 0.0 or b_haze_gate[qi, bi] > 0.3):
                any_haze_or_dist = True
        if q_has_deriv:
            if q_use_5pt[qi]:
                need_5pt = True
            else:
                need_7pt = True

    k0 = 1.0 / 64.0
    k1 = 6.0 / 64.0
    k2 = 15.0 / 64.0
    k3 = 20.0 / 64.0
    k5_0 = 1.0 / 16.0
    k5_1 = 4.0 / 16.0
    k5_2 = 6.0 / 16.0
    k9_0 = 1.0 / 256.0
    k9_1 = 8.0 / 256.0
    k9_2 = 28.0 / 256.0
    k9_3 = 56.0 / 256.0
    k9_4 = 70.0 / 256.0

    for i in prange(n_obs):
        h_ext = np.empty(ext_len, dtype=np.float32)
        csum = np.empty(ext_len + 1, dtype=np.float64)
        csum2 = np.empty(ext_len + 1, dtype=np.float64)

        csum[0] = 0.0
        csum2[0] = 0.0
        s1 = 0.0
        s2 = 0.0
        for j in range(ext_len):
            idx = j if j < n_azi else j - n_azi
            val = float(horizons[i, idx])
            h_ext[j] = np.float32(val)
            s1 += val
            s2 += val * val
            csum[j + 1] = s1
            csum2[j + 1] = s2

        hz_ext = np.empty(ext_len if any_haze_or_dist else 1, dtype=np.float32)
        csum_hz = np.empty((ext_len + 1) if any_haze_or_dist else 1, dtype=np.float64)
        if any_haze_or_dist:
            csum_hz[0] = 0.0
            shz = 0.0
            for j in range(ext_len):
                idx = j if j < n_azi else j - n_azi
                hzv = float(haze_phys[i, idx])
                hz_ext[j] = np.float32(hzv)
                shz += hzv
                csum_hz[j + 1] = shz

        dh5_ext = np.empty(d_ext_len if need_5pt else 1, dtype=np.float32)
        if need_5pt:
            h_sm5 = np.empty(n_azi, dtype=np.float32)
            for j in range(n_azi):
                jm2 = j - 2 if j >= 2 else j - 2 + n_azi
                jm1 = j - 1 if j >= 1 else n_azi - 1
                jp1 = j + 1 if j + 1 < n_azi else 0
                jp2 = j + 2 if j + 2 < n_azi else j + 2 - n_azi
                h_sm5[j] = np.float32(
                    k5_0 * (float(horizons[i, jm2]) + float(horizons[i, jp2]))
                    + k5_1 * (float(horizons[i, jm1]) + float(horizons[i, jp1]))
                    + k5_2 * float(horizons[i, j])
                )
            for j in range(d_ext_len):
                j0 = j if j < n_azi else j - n_azi
                j1 = 0 if j0 == n_azi - 1 else j0 + 1
                dh5_ext[j] = np.float32(float(h_sm5[j1]) - float(h_sm5[j0]))

        dh7_ext = np.empty(d_ext_len if need_7pt else 1, dtype=np.float32)
        if need_7pt:
            h_sm7 = np.empty(n_azi, dtype=np.float32)
            for j in range(n_azi):
                jm3 = j - 3 if j >= 3 else j - 3 + n_azi
                jm2 = j - 2 if j >= 2 else j - 2 + n_azi
                jm1 = j - 1 if j >= 1 else n_azi - 1
                jp1 = j + 1 if j + 1 < n_azi else 0
                jp2 = j + 2 if j + 2 < n_azi else j + 2 - n_azi
                jp3 = j + 3 if j + 3 < n_azi else j + 3 - n_azi
                h_sm7[j] = np.float32(
                    k0 * (float(horizons[i, jm3]) + float(horizons[i, jp3]))
                    + k1 * (float(horizons[i, jm2]) + float(horizons[i, jp2]))
                    + k2 * (float(horizons[i, jm1]) + float(horizons[i, jp1]))
                    + k3 * float(horizons[i, j])
                )
            for j in range(d_ext_len):
                j0 = j if j < n_azi else j - n_azi
                j1 = 0 if j0 == n_azi - 1 else j0 + 1
                dh7_ext[j] = np.float32(float(h_sm7[j1]) - float(h_sm7[j0]))

        dh3_ext = np.empty(d_ext_len if need_detail else 1, dtype=np.float32)
        hp_ext = np.empty(ext_len if need_detail else 1, dtype=np.float32)
        if need_detail:
            h_sm3 = np.empty(n_azi, dtype=np.float32)
            h_hp = np.empty(n_azi, dtype=np.float32)
            for j in range(n_azi):
                jm4 = j - 4 if j >= 4 else j - 4 + n_azi
                jm3 = j - 3 if j >= 3 else j - 3 + n_azi
                jm2 = j - 2 if j >= 2 else j - 2 + n_azi
                jm1 = j - 1 if j >= 1 else n_azi - 1
                jp1 = j + 1 if j + 1 < n_azi else 0
                jp2 = j + 2 if j + 2 < n_azi else j + 2 - n_azi
                jp3 = j + 3 if j + 3 < n_azi else j + 3 - n_azi
                jp4 = j + 4 if j + 4 < n_azi else j + 4 - n_azi
                s3v = 0.25 * (float(horizons[i, jm1]) + float(horizons[i, jp1])) + 0.5 * float(horizons[i, j])
                s9v = (
                    k9_0 * (float(horizons[i, jm4]) + float(horizons[i, jp4]))
                    + k9_1 * (float(horizons[i, jm3]) + float(horizons[i, jp3]))
                    + k9_2 * (float(horizons[i, jm2]) + float(horizons[i, jp2]))
                    + k9_3 * (float(horizons[i, jm1]) + float(horizons[i, jp1]))
                    + k9_4 * float(horizons[i, j])
                )
                h_sm3[j] = np.float32(s3v)
                h_hp[j] = np.float32(s3v - s9v)
            for j in range(d_ext_len):
                j0 = j if j < n_azi else j - n_azi
                j1 = 0 if j0 == n_azi - 1 else j0 + 1
                dh3_ext[j] = np.float32(float(h_sm3[j1]) - float(h_sm3[j0]))
            for j in range(ext_len):
                idx = j if j < n_azi else j - n_azi
                hp_ext[j] = h_hp[idx]

        prev_sub_dist = np.empty(max_m if has_sub_dem else 1, dtype=np.float32)

        local_best = float(best_scores[i])
        local_best_2d = -2.0
        local_start = best_starts[i]
        local_fov = best_fov_idx[i]
        local_roll = best_rolls[i]
        local_pitch = best_pitches[i]
        local_nbins = best_nbins[i]

        for qi in range(n_q):
            fov_idx = q_fov_idx[qi]
            roll_deg = q_rolls[qi]
            prior_pen = float(q_prior_pen[qi])
            b0_idx = int(q_b0_idx[qi])
            q0_mean = float(q_q0_mean[qi])
            inv_slope_q = float(q_inv_slope_q[qi])
            use_5pt = q_use_5pt[qi]
            sub_sigma = float(q_sub_sigma[qi])
            pos_pitch_dz = float(q_pos_pitch_dz[qi])
            if pos_pitch_dz > pitch_deadzone_deg:
                pos_pitch_dz = pitch_deadzone_deg
            inv_2sig2 = 0.5 / (sub_sigma * sub_sigma)
            m_ref = int(b_nbins[qi, b0_idx])
            inv_m_ref = 1.0 / float(m_ref)

            for s in range(n_azi):
                if not q_valid_starts[qi, s]:
                    continue

                win_sum_full = csum[s + m_ref] - csum[s]
                win_sum2_full = csum2[s + m_ref] - csum2[s]
                var_sum_full = win_sum2_full - (win_sum_full * win_sum_full) * inv_m_ref
                if var_sum_full <= 1e-8 or var_sum_full < min_var_sum_lb:
                    continue

                h_mean_est = win_sum_full * inv_m_ref
                p_est = (h_mean_est - q0_mean) * inv_slope_q
                b = int(math.floor((p_est - p_min) * inv_p_step + 0.5))
                if b < 0:
                    b = 0
                elif b >= n_p:
                    b = n_p - 1
                best_diff = abs(h_mean_est - b_q_wmean[qi, b])
                if b + 1 < n_p and abs(h_mean_est - b_q_wmean[qi, b + 1]) < best_diff:
                    b = b + 1
                elif b - 1 >= 0 and abs(h_mean_est - b_q_wmean[qi, b - 1]) < best_diff:
                    b = b - 1

                m = int(b_nbins[qi, b])
                eff_detrend_w = detrend_weight if (b_use_detrend[qi, b] and detrend_weight > 0.0) else 0.0

                shift = np.float32(h_mean_est)
                hc_wmean_f = np.float32(0.0)
                hc_wsum2_f = np.float32(0.0)
                dot_f = np.float32(0.0)
                all_v = b_all_valid[qi, b]

                if all_v:
                    for k in range(m):
                        hv_c = h_ext[s + k] - shift
                        wk = b_w_norm[qi, b, k]
                        hc_wmean_f += wk * hv_c
                        hc_wsum2_f += wk * hv_c * hv_c
                        dot_f += b_wq_unit[qi, b, k] * hv_c
                else:
                    for k in range(m):
                        wk = b_w_norm[qi, b, k]
                        if wk > np.float32(0.0):
                            hv_c = h_ext[s + k] - shift
                            hc_wmean_f += wk * hv_c
                            hc_wsum2_f += wk * hv_c * hv_c
                            dot_f += b_wq_unit[qi, b, k] * hv_c

                h_wmean = h_mean_est + float(hc_wmean_f)

                if abs(h_wmean - b_q_wmean[qi, b]) > 1.8:
                    p_est2 = (h_wmean - q0_mean) * inv_slope_q
                    b2 = int(math.floor((p_est2 - p_min) * inv_p_step + 0.5))
                    if b2 < 0:
                        b2 = 0
                    elif b2 >= n_p:
                        b2 = n_p - 1
                    bd2 = abs(h_wmean - b_q_wmean[qi, b2])
                    if b2 + 1 < n_p and abs(h_wmean - b_q_wmean[qi, b2 + 1]) < bd2:
                        b2 = b2 + 1
                    elif b2 - 1 >= 0 and abs(h_wmean - b_q_wmean[qi, b2 - 1]) < bd2:
                        b2 = b2 - 1
                    if b2 != b:
                        b = b2
                        m = int(b_nbins[qi, b])
                        eff_detrend_w = detrend_weight if (b_use_detrend[qi, b] and detrend_weight > 0.0) else 0.0
                        all_v = b_all_valid[qi, b]
                        hc_wmean_f = np.float32(0.0)
                        hc_wsum2_f = np.float32(0.0)
                        dot_f = np.float32(0.0)
                        if all_v:
                            for k in range(m):
                                hv_c = h_ext[s + k] - shift
                                wk = b_w_norm[qi, b, k]
                                hc_wmean_f += wk * hv_c
                                hc_wsum2_f += wk * hv_c * hv_c
                                dot_f += b_wq_unit[qi, b, k] * hv_c
                        else:
                            for k in range(m):
                                wk = b_w_norm[qi, b, k]
                                if wk > np.float32(0.0):
                                    hv_c = h_ext[s + k] - shift
                                    hc_wmean_f += wk * hv_c
                                    hc_wsum2_f += wk * hv_c * hv_c
                                    dot_f += b_wq_unit[qi, b, k] * hv_c
                        h_wmean = h_mean_est + float(hc_wmean_f)

                hc_m = float(hc_wmean_f)
                h_wvar = float(hc_wsum2_f) - hc_m * hc_m
                if h_wvar <= 1e-8:
                    continue

                dem_std_deg = math.sqrt(h_wvar)
                height_ncc = float(dot_f) / dem_std_deg
                if height_ncc > 1.0:
                    height_ncc = 1.0
                elif height_ncc < -1.0:
                    height_ncc = -1.0

                use_deriv = deriv_weight > 0.0 and b_use_deriv[qi, b]
                eff_deriv_w = deriv_weight if use_deriv else 0.0
                use_fderiv = detail_weight > 0.0 and b_use_fderiv[qi, b]
                use_hp = detail_weight > 0.0 and b_use_hp[qi, b]
                eff_detail_w = detail_weight if (use_fderiv or use_hp) else 0.0
                h_weight = 1.0 - eff_deriv_w - eff_detrend_w - eff_detail_w
                if h_weight < 0.05:
                    h_weight = 0.05
                eff_haze_w = b_eff_haze_w[qi, b]
                haze_gate = b_haze_gate[qi, b]
                use_haze = eff_haze_w > 0.0 and has_haze_dem

                implied_pitch = p_vals[b] + (h_wmean - b_q_wmean[qi, b]) * inv_slope_q
                p_pen = 0.0
                if pitch_pen_rate > 0.0:
                    if implied_pitch > pos_pitch_dz:
                        p_pen = pitch_pen_rate * (implied_pitch - pos_pitch_dz)
                        if p_pen > 0.15:
                            p_pen = 0.15
                    elif implied_pitch < -pitch_deadzone_deg:
                        p_pen = pitch_pen_rate * (-implied_pitch - pitch_deadzone_deg)
                        if p_pen > 0.15:
                            p_pen = 0.15

                amp_pen = 0.0
                expected_std_deg = b_exp_std[qi, b]
                if amp_weight > 0.0 and expected_std_deg > 1e-4 and dem_std_deg > 1e-6:
                    log_ratio = abs(math.log(dem_std_deg / expected_std_deg))
                    if log_ratio > amp_deadzone:
                        excess = log_ratio - amp_deadzone
                        amp_pen = amp_weight * excess * excess

                prox_pen = 0.0
                if prox_pen_weight > 0.0 and any_haze_or_dist:
                    hz_mean_win = (csum_hz[s + m] - csum_hz[s]) / float(m)
                    # hz_phys = 1 - exp(-d_km / 22); 0.066 corresponds to ~1.50 km mean horizon distance.
                    if hz_mean_win < 0.066:
                        prox_def = (0.066 - hz_mean_win) / 0.059
                        if prox_def > 1.0:
                            prox_def = 1.0
                        prox_pen = prox_pen_weight * prox_def

                max_shape_0 = h_weight * height_ncc + eff_detrend_w + eff_deriv_w + eff_detail_w
                max_comb_0 = ((1.0 - eff_haze_w) * max_shape_0 + eff_haze_w) if use_haze else max_shape_0
                ub0_2d = max_comb_0 - prior_pen - p_pen - prox_pen - (amp_pen if local_best > 0.0 else 0.0)
                if has_sub_dem and local_best_2d > 0.55 and ub0_2d < local_best_2d - 0.055:
                    continue
                ub0 = ((1.0 - sub_ridge_weight) * ub0_2d + sub_ridge_weight) if has_sub_dem else ub0_2d
                if ub0 <= local_best - 1e-4:
                    continue

                h_min = np.float32(1e9)
                h_max = np.float32(-1e9)
                u_dot_f = np.float32(0.0)
                r_dot_f = np.float32(0.0)
                if all_v:
                    if eff_detrend_w > 0.0:
                        for k in range(m):
                            hv = h_ext[s + k]
                            hv_c = hv - shift
                            u_dot_f += b_wu_unit[qi, b, k] * hv_c
                            r_dot_f += b_wrq_unit[qi, b, k] * hv_c
                            if hv < h_min:
                                h_min = hv
                            if hv > h_max:
                                h_max = hv
                    else:
                        for k in range(m):
                            hv = h_ext[s + k]
                            if hv < h_min:
                                h_min = hv
                            if hv > h_max:
                                h_max = hv
                else:
                    if eff_detrend_w > 0.0:
                        for k in range(m):
                            if b_w_norm[qi, b, k] > np.float32(0.0):
                                hv = h_ext[s + k]
                                hv_c = hv - shift
                                u_dot_f += b_wu_unit[qi, b, k] * hv_c
                                r_dot_f += b_wrq_unit[qi, b, k] * hv_c
                                if hv < h_min:
                                    h_min = hv
                                if hv > h_max:
                                    h_max = hv
                    else:
                        for k in range(m):
                            if b_w_norm[qi, b, k] > np.float32(0.0):
                                hv = h_ext[s + k]
                                if hv < h_min:
                                    h_min = hv
                                if hv > h_max:
                                    h_max = hv

                if float(h_max - h_min) < min_relief_deg:
                    continue

                if eff_detrend_w > 0.0:
                    u_dot = float(u_dot_f)
                    r_wvar = h_wvar - u_dot * u_dot
                    if r_wvar > 1e-8 and r_wvar > 1e-6 * h_wvar:
                        detrend_ncc = float(r_dot_f) / math.sqrt(r_wvar)
                        if detrend_ncc > 1.0:
                            detrend_ncc = 1.0
                        elif detrend_ncc < -1.0:
                            detrend_ncc = -1.0
                        use_dt_here = True
                    else:
                        detrend_ncc = height_ncc
                        use_dt_here = False
                else:
                    detrend_ncc = height_ncc
                    use_dt_here = False

                if use_dt_here:
                    max_shape = h_weight * height_ncc + eff_detrend_w * detrend_ncc + eff_deriv_w + eff_detail_w
                else:
                    max_shape = (h_weight + eff_detrend_w) * height_ncc + eff_deriv_w + eff_detail_w
                max_comb = ((1.0 - eff_haze_w) * max_shape + eff_haze_w) if use_haze else max_shape
                ub_2d = max_comb - prior_pen - p_pen - prox_pen - (amp_pen if local_best > 0.0 else 0.0)
                if has_sub_dem and local_best_2d > 0.55 and ub_2d < local_best_2d - 0.055:
                    continue
                ub = ((1.0 - sub_ridge_weight) * ub_2d + sub_ridge_weight) if has_sub_dem else ub_2d
                if ub <= local_best - 1e-4:
                    continue

                if use_deriv:
                    md = m - 1
                    d_wmean = 0.0
                    d_wsum2 = 0.0
                    d_dot = 0.0
                    if use_5pt:
                        for k in range(md):
                            dwk = float(b_dw_norm[qi, b, k])
                            if dwk > 0.0:
                                dv = float(dh5_ext[s + k])
                                d_wmean += dwk * dv
                                d_wsum2 += dwk * dv * dv
                                d_dot += float(b_dwq_unit[qi, b, k]) * dv
                    else:
                        for k in range(md):
                            dwk = float(b_dw_norm[qi, b, k])
                            if dwk > 0.0:
                                dv = float(dh7_ext[s + k])
                                d_wmean += dwk * dv
                                d_wsum2 += dwk * dv * dv
                                d_dot += float(b_dwq_unit[qi, b, k]) * dv
                    d_wvar = d_wsum2 - d_wmean * d_wmean
                    if d_wvar > 1e-10:
                        deriv_ncc = d_dot / math.sqrt(d_wvar)
                        if deriv_ncc > 1.0:
                            deriv_ncc = 1.0
                        elif deriv_ncc < -1.0:
                            deriv_ncc = -1.0
                    else:
                        deriv_ncc = 0.0
                else:
                    deriv_ncc = 0.0

                detail_ncc = 0.0
                if eff_detail_w > 0.0:
                    fderiv_ncc = 0.0
                    if use_fderiv:
                        md = m - 1
                        fd_wmean = 0.0
                        fd_wsum2 = 0.0
                        fd_dot = 0.0
                        for k in range(md):
                            dwk = float(b_fdw_norm[qi, b, k])
                            if dwk > 0.0:
                                dv = float(dh3_ext[s + k])
                                fd_wmean += dwk * dv
                                fd_wsum2 += dwk * dv * dv
                                fd_dot += float(b_fdwq_unit[qi, b, k]) * dv
                        fd_wvar = fd_wsum2 - fd_wmean * fd_wmean
                        if fd_wvar > 1e-10:
                            fderiv_ncc = fd_dot / math.sqrt(fd_wvar)
                            if fderiv_ncc > 1.0:
                                fderiv_ncc = 1.0
                            elif fderiv_ncc < -1.0:
                                fderiv_ncc = -1.0
                    hp_ncc = 0.0
                    if use_hp:
                        hp_wmean = 0.0
                        hp_wsum2 = 0.0
                        hp_dot = 0.0
                        for k in range(m):
                            hwk = float(b_hp_w_norm[qi, b, k])
                            if hwk > 0.0:
                                hpv = float(hp_ext[s + k])
                                hp_wmean += hwk * hpv
                                hp_wsum2 += hwk * hpv * hpv
                                hp_dot += float(b_hp_wq_unit[qi, b, k]) * hpv
                        hp_wvar = hp_wsum2 - hp_wmean * hp_wmean
                        if hp_wvar > 1e-10:
                            hp_ncc = hp_dot / math.sqrt(hp_wvar)
                            if hp_ncc > 1.0:
                                hp_ncc = 1.0
                            elif hp_ncc < -1.0:
                                hp_ncc = -1.0
                    if use_fderiv and use_hp:
                        detail_ncc = 0.55 * fderiv_ncc + 0.45 * hp_ncc
                    elif use_fderiv:
                        detail_ncc = fderiv_ncc
                    else:
                        detail_ncc = hp_ncc

                if use_dt_here:
                    shape_ncc = (
                        h_weight * height_ncc
                        + eff_detrend_w * detrend_ncc
                        + eff_deriv_w * deriv_ncc
                        + eff_detail_w * detail_ncc
                    )
                else:
                    shape_ncc = (
                        (h_weight + eff_detrend_w) * height_ncc
                        + eff_deriv_w * deriv_ncc
                        + eff_detail_w * detail_ncc
                    )

                use_dist_check = haze_gate > 0.3 and has_haze_dem
                dist_pen = 0.0
                if use_haze or use_dist_check:
                    max_comb2 = ((1.0 - eff_haze_w) * shape_ncc + eff_haze_w) if use_haze else shape_ncc
                    ub2_2d = max_comb2 - prior_pen - p_pen - prox_pen - (amp_pen if local_best > 0.0 else 0.0)
                    ub2 = ((1.0 - sub_ridge_weight) * ub2_2d + sub_ridge_weight) if has_sub_dem else ub2_2d
                    if ub2 <= local_best - 1e-5:
                        continue

                    z_wmean = 0.0
                    z_wsum2 = 0.0
                    z_dot = 0.0
                    z_min = 1.0
                    z_max = 0.0
                    for k in range(m):
                        wzk = float(b_whz_norm[qi, b, k])
                        if wzk > 0.0:
                            zv = float(hz_ext[s + k])
                            z_wmean += wzk * zv
                            z_wsum2 += wzk * zv * zv
                            z_dot += float(b_whz_unit[qi, b, k]) * zv
                            if zv < z_min:
                                z_min = zv
                            if zv > z_max:
                                z_max = zv
                    z_wvar = z_wsum2 - z_wmean * z_wmean
                    if z_wvar < 0.0:
                        z_wvar = 0.0

                    if use_haze:
                        if z_wvar > 1e-6:
                            haze_ncc = z_dot / math.sqrt(z_wvar + 0.002)
                            if haze_ncc > 1.0:
                                haze_ncc = 1.0
                            elif haze_ncc < -1.0:
                                haze_ncc = -1.0
                        else:
                            haze_ncc = 0.0
                        combined_ncc = (1.0 - eff_haze_w) * shape_ncc + eff_haze_w * haze_ncc
                    else:
                        combined_ncc = shape_ncc

                    if use_dist_check:
                        z_std = math.sqrt(z_wvar)
                        z_p90 = z_wmean + 1.28 * z_std
                        if z_p90 > z_max:
                            z_p90 = z_max
                        if z_p90 > 0.995:
                            z_p90 = 0.995
                        z_p10 = z_wmean - 1.28 * z_std
                        if z_p10 < z_min:
                            z_p10 = z_min
                        if z_p10 < 0.0:
                            z_p10 = 0.0

                        p90_dist_km = -22.0 * math.log(1.0 - z_p90)
                        p10_dist_km = -22.0 * math.log(1.0 - z_p10)
                        dist_span_km = p90_dist_km - p10_dist_km

                        far_def = 0.0
                        if p90_dist_km < 15.0:
                            far_def = (15.0 - p90_dist_km) / 10.0
                            if far_def > 1.0:
                                far_def = 1.0
                        span_def = 0.0
                        if dist_span_km < 10.0:
                            span_def = (10.0 - dist_span_km) / 7.0
                            if span_def > 1.0:
                                span_def = 1.0
                        dist_pen = (0.10 * haze_gate) * (0.60 * far_def + 0.40 * span_def)
                else:
                    combined_ncc = shape_ncc

                score_2d = combined_ncc - dist_pen - prior_pen - p_pen - prox_pen
                if combined_ncc > 0.0:
                    score_2d -= amp_pen
                if score_2d > local_best_2d:
                    local_best_2d = score_2d

                if has_sub_dem:
                    if local_best_2d > 0.55 and score_2d < local_best_2d - 0.055:
                        continue
                    ub_sub = (1.0 - sub_ridge_weight) * score_2d + sub_ridge_weight
                    if ub_sub <= local_best - 1e-5:
                        continue

                    v_off = h_wmean - b_q_wmean[qi, b]
                    for k in range(m):
                        prev_sub_dist[k] = np.float32(1e9)

                    sub_w_tot = 0.0
                    sub_s_tot = 0.0
                    max_err_cut = 3.2 * sub_sigma
                    for li in range(n_sub_q):
                        lw = float(sub_layer_weights[li])
                        if lw <= 0.0:
                            continue
                        n_val = 0
                        prox_sum = 0.0
                        n_matched = 0
                        sum_p = 0.0
                        sum_d = 0.0
                        sum_pp = 0.0
                        sum_dd = 0.0
                        sum_pd = 0.0
                        for k in range(m):
                            qv = float(b_sub_q[qi, b, li, k])
                            if qv < -100.0:
                                continue
                            n_val += 1
                            pred_e = qv + v_off
                            best_eff_e2 = 1e9
                            best_ed = 0.0
                            best_dist_km = 1e9
                            best_err = 1e9
                            best_att = 1.0
                            idx_c = s + k
                            if idx_c >= n_azi:
                                idx_c -= n_azi
                            h_dkm = float(horizon_dists_u16[i, idx_c]) * 0.01 if has_hdist else 65.0
                            prev_d = float(prev_sub_dist[k])

                            for off in (-1, 0, 1):
                                a_idx = idx_c + off
                                if a_idx < 0:
                                    a_idx += n_azi
                                elif a_idx >= n_azi:
                                    a_idx -= n_azi
                                off_pen = 0.0 if off == 0 else 0.12
                                for dj in range(n_dem_sub):
                                    ed = float(sub_elevs[i, a_idx, dj])
                                    if ed < -100.0:
                                        break
                                    err = abs(ed - pred_e)
                                    if err >= max_err_cut:
                                        continue
                                    dkm = float(sub_dists[i, a_idx, dj]) * 0.01
                                    if dkm >= h_dkm + 0.15:
                                        continue
                                    order_pen = 1.20 if (li > 0 and prev_d < 1e8 and dkm > prev_d + 0.8) else 0.0
                                    eff_e2 = err * err * inv_2sig2 + off_pen + order_pen
                                    if eff_e2 < best_eff_e2:
                                        best_eff_e2 = eff_e2
                                        best_ed = ed
                                        best_dist_km = dkm
                                        best_err = err
                                        best_att = (1.0 if off == 0 else 0.94) * (0.55 if order_pen > 0.0 else 1.0)

                            if best_err < max_err_cut:
                                prox_sum += best_att * math.exp(-best_err * best_err * inv_2sig2)
                                if best_err < 2.5 * sub_sigma:
                                    n_matched += 1
                                    sum_p += pred_e
                                    sum_d += best_ed
                                    sum_pp += pred_e * pred_e
                                    sum_dd += best_ed * best_ed
                                    sum_pd += pred_e * best_ed
                                    if best_dist_km < prev_d:
                                        prev_sub_dist[k] = np.float32(best_dist_km)

                        if n_val >= 4:
                            layer_prox = prox_sum / float(n_val)
                            layer_score = layer_prox
                            if n_matched >= 6:
                                inv_nm = 1.0 / float(n_matched)
                                mp = sum_p * inv_nm
                                md_v = sum_d * inv_nm
                                vp = sum_pp * inv_nm - mp * mp
                                vd = sum_dd * inv_nm - md_v * md_v
                                if vp > 0.02 and vd > 0.02:
                                    cov = sum_pd * inv_nm - mp * md_v
                                    r_sub = cov / math.sqrt(vp * vd)
                                    if r_sub < 0.0:
                                        r_sub = 0.0
                                    elif r_sub > 1.0:
                                        r_sub = 1.0
                                    layer_score = 0.72 * layer_prox + 0.28 * r_sub
                            sub_w_tot += lw
                            sub_s_tot += lw * layer_score

                    if sub_w_tot > 1e-6:
                        sub_score = sub_s_tot / sub_w_tot
                        score = (1.0 - sub_ridge_weight) * score_2d + sub_ridge_weight * sub_score
                    else:
                        score = score_2d
                else:
                    score = score_2d

                if score > local_best:
                    local_best = score
                    local_start = np.int32(s)
                    local_fov = np.int32(fov_idx)
                    local_roll = np.float32(roll_deg)
                    local_pitch = np.float32(implied_pitch)
                    local_nbins = np.int32(m)

        best_scores[i] = np.float32(local_best)
        best_starts[i] = local_start
        best_fov_idx[i] = local_fov
        best_rolls[i] = local_roll
        best_pitches[i] = local_pitch
        best_nbins[i] = local_nbins


def prepare_query_batch(
    skyline: np.ndarray,
    sky_weights: np.ndarray | None,
    sky_haze: np.ndarray | None,
    fovs: list[float],
    rolls: list[float],
    aspect_ratio: float,
    n_azi: int,
    azi_min: float = 0.0,
    azi_max: float = 360.0,
    haze_weight: float = 0.055,
    fov_dof_weight: float = 1.6,
    roll_penalty: float = 0.0012,
    has_dem_haze: bool = True,
    trace_mode: str = "auto",
    sub_layers: list[dict] | None = None,
) -> dict | None:
    """
    Precompute all 3D pinhole pitch buckets across all (FOV, roll) pairs,
    including optional fine-detail manual features and N-layer sub-ridge curves.
    Orders roll=0 queries first so exact upper-bound pruning tightens early.
    """
    azi_step = 360.0 / float(n_azi)
    p_vals = (
        PITCH_BUCKET_MIN_DEG
        + np.arange(PITCH_BUCKET_COUNT, dtype=np.float64) * PITCH_BUCKET_STEP_DEG
    )
    b0_idx = int(np.argmin(np.abs(p_vals)))
    inv_p_step = 1.0 / PITCH_BUCKET_STEP_DEG
    is_manual = str(trace_mode).strip().lower() == "manual"

    std_equiv_hfov = math.degrees(
        2.0 * math.atan(min(1.0, float(aspect_ratio)) * math.tan(math.radians(32.5)))
    )
    fov_dof_ref = min(std_equiv_hfov, float(max(fovs)))
    use_haze_arr = sky_haze if has_dem_haze else None

    clean_sub_layers: list[tuple[np.ndarray, float]] = []
    if sub_layers:
        for L in sub_layers[:4]:
            yn = L.get("y_norm")
            if yn is None:
                continue
            arr = np.asarray(yn, dtype=np.float32)
            if arr.shape != skyline.shape or int(np.sum(np.isfinite(arr))) < 8:
                continue
            conf_l = float(L.get("confidence", 0.85 if L.get("source") == "manual" else 0.5))
            cov_l = float(np.mean(np.isfinite(arr)))
            # Weight sub-layers by confidence * sqrt(coverage) so wider/cleaner ridges count more.
            lw = max(0.05, conf_l * math.sqrt(max(0.05, cov_l)))
            clean_sub_layers.append((arr, lw))
    n_sub = len(clean_sub_layers)

    fov_n_bins: list[int] = []
    valid_starts_per_fov: list[np.ndarray] = []
    any_valid_azi = False
    for fov in fovs:
        n_bins_nom = max(4, min(n_azi - 1, int(round(fov / azi_step)) + 1))
        fov_n_bins.append(n_bins_nom)
        vs = build_valid_center_mask(n_azi, azi_step, n_bins_nom, azi_min, azi_max)
        valid_starts_per_fov.append(vs)
        if np.any(vs):
            any_valid_azi = True

    if not any_valid_azi:
        return None

    ordered_rolls = sorted(rolls, key=lambda r: (abs(r), r))
    query_items = []
    global_max_m = 4

    sky_fin_vals = skyline[np.isfinite(skyline)]
    sky_mean_y = float(np.mean(sky_fin_vals)) if len(sky_fin_vals) > 0 else 0.5

    for roll_deg in ordered_rolls:
        for f_idx, fov in enumerate(fovs):
            valid_starts = valid_starts_per_fov[f_idx]
            if not np.any(valid_starts):
                continue

            roll_scale = max(1.0, min(2.5, 55.0 / float(fov)))
            roll_pen = float(max(0.0, roll_penalty)) * roll_scale * (float(roll_deg) ** 2)

            deriv_kernel_size = 5 if (is_manual or fov < 0.85 * std_equiv_hfov) else 7
            sub_sigma_deg = max(0.70, 0.015 * float(fov))
            pos_pitch_dz = float(np.clip(12.0 + 80.0 * max(0.0, 0.45 - sky_mean_y), 10.0, 22.0))
            if len(fovs) > 1 and fov_dof_weight > 0.0 and float(fov) < 20.0 and float(max(fovs)) >= 22.0:
                if float(max(fovs)) > 30.0:
                    dof_pen = min(0.045, (float(fov_dof_weight) * 0.025) * math.log(20.0 / float(fov)))
                else:
                    dof_pen = min(0.012, (float(fov_dof_weight) * 0.008) * math.log(20.0 / float(fov)))
            else:
                dof_pen = 0.0
            prior_pen = dof_pen + roll_pen

            bucket_data = []
            valid_buckets = True
            for p_deg in p_vals:
                alpha_g, q_deg, w_proj, hz_proj = reproject_skyline_3d(
                    skyline,
                    fov_deg=fov,
                    aspect_ratio=aspect_ratio,
                    azi_step=azi_step,
                    n_azi=n_azi,
                    pitch_deg=float(p_deg),
                    roll_deg=float(roll_deg),
                    weights=sky_weights,
                    haze=use_haze_arr,
                )
                m_b = len(q_deg)
                if w_proj is None:
                    w_proj = np.ones(m_b, dtype=np.float32)

                q_valid_mask = np.isfinite(q_deg) & (w_proj > 0.0)
                n_q_valid = int(np.sum(q_valid_mask))
                if n_q_valid < 4:
                    valid_buckets = False
                    break

                w_raw = np.where(q_valid_mask, w_proj.astype(np.float64), 0.0)
                w_sum = float(np.sum(w_raw))
                if w_sum <= 1e-12:
                    valid_buckets = False
                    break
                w_norm = (w_raw / w_sum).astype(np.float32)

                q_vals = np.where(q_valid_mask, q_deg.astype(np.float64), 0.0)
                q_wmean = float(np.sum(w_norm.astype(np.float64) * q_vals))
                q_wc = np.where(q_valid_mask, q_vals - q_wmean, 0.0)
                expected_std_deg = math.sqrt(float(np.sum(w_norm.astype(np.float64) * q_wc * q_wc)))
                if expected_std_deg <= 1e-8:
                    valid_buckets = False
                    break
                wq_unit = (w_norm.astype(np.float64) * q_wc / expected_std_deg).astype(np.float32)

                wu_unit, wrq_unit, use_detrend = compute_weighted_detrended_query(q_deg, w_norm)
                dw_norm, dwq_unit, n_dq_valid = compute_weighted_derivative_query(
                    q_deg, w_norm, deriv_kernel_size=deriv_kernel_size
                )
                use_deriv_b = n_dq_valid >= 2

                if is_manual:
                    fdw_norm, fdwq_unit, n_fdq_valid = compute_weighted_derivative_query(
                        q_deg, w_norm, deriv_kernel_size=3
                    )
                    use_fderiv_b = n_fdq_valid >= 2
                    hp_w_norm, hp_wq_unit, use_hp_b = compute_weighted_bandpass_query(q_deg, w_norm)
                else:
                    md_b = max(1, m_b - 1)
                    fdw_norm = np.zeros(md_b, dtype=np.float32)
                    fdwq_unit = np.zeros(md_b, dtype=np.float32)
                    use_fderiv_b = False
                    hp_w_norm = np.zeros(m_b, dtype=np.float32)
                    hp_wq_unit = np.zeros(m_b, dtype=np.float32)
                    use_hp_b = False

                if hz_proj is not None and haze_weight > 0.0:
                    whz_norm, whz_unit, haze_gate = compute_haze_query_and_gate(hz_proj, w_norm)
                    eff_haze_w = float(np.clip(haze_weight, 0.0, 0.4)) * haze_gate
                else:
                    whz_norm = np.zeros(m_b, dtype=np.float32)
                    whz_unit = np.zeros(m_b, dtype=np.float32)
                    haze_gate = 0.0
                    eff_haze_w = 0.0

                sub_proj_list: list[np.ndarray] = []
                if n_sub > 0:
                    for sub_arr, _ in clean_sub_layers:
                        sub_proj_list.append(
                            reproject_sub_layer_on_grid(
                                sub_arr,
                                fov_deg=fov,
                                aspect_ratio=aspect_ratio,
                                alpha_grid_deg=alpha_g,
                                pitch_deg=float(p_deg),
                                roll_deg=float(roll_deg),
                            )
                        )

                if m_b > global_max_m:
                    global_max_m = m_b
                all_valid_b = n_q_valid == m_b
                bucket_data.append(
                    (
                        m_b,
                        q_wmean,
                        expected_std_deg,
                        w_norm,
                        wq_unit,
                        wu_unit,
                        wrq_unit,
                        use_detrend,
                        all_valid_b,
                        dw_norm,
                        dwq_unit,
                        use_deriv_b,
                        fdw_norm,
                        fdwq_unit,
                        use_fderiv_b,
                        hp_w_norm,
                        hp_wq_unit,
                        use_hp_b,
                        whz_norm,
                        whz_unit,
                        eff_haze_w,
                        haze_gate,
                        sub_proj_list,
                    )
                )

            if not valid_buckets or len(bucket_data) != PITCH_BUCKET_COUNT:
                continue

            q0_mean = float(bucket_data[b0_idx][1])
            slope_q = (float(bucket_data[-1][1]) - float(bucket_data[0][1])) / max(
                1e-6, float(p_vals[-1] - p_vals[0])
            )
            inv_slope_q = 1.0 / max(0.25, slope_q)
            query_items.append(
                (
                    f_idx,
                    float(roll_deg),
                    prior_pen,
                    b0_idx,
                    q0_mean,
                    inv_slope_q,
                    deriv_kernel_size <= 5,
                    sub_sigma_deg,
                    pos_pitch_dz,
                    valid_starts,
                    bucket_data,
                )
            )

    if not query_items:
        return None

    n_q = len(query_items)
    max_md = max(1, global_max_m - 1)

    q_fov_idx = np.empty(n_q, dtype=np.int32)
    q_rolls = np.empty(n_q, dtype=np.float32)
    q_prior_pen = np.empty(n_q, dtype=np.float64)
    q_b0_idx = np.empty(n_q, dtype=np.int32)
    q_q0_mean = np.empty(n_q, dtype=np.float64)
    q_inv_slope_q = np.empty(n_q, dtype=np.float64)
    q_use_5pt = np.empty(n_q, dtype=np.bool_)
    q_sub_sigma = np.empty(n_q, dtype=np.float64)
    q_pos_pitch_dz = np.empty(n_q, dtype=np.float64)
    q_valid_starts = np.zeros((n_q, n_azi), dtype=np.bool_)

    b_nbins = np.empty((n_q, PITCH_BUCKET_COUNT), dtype=np.int32)
    b_q_wmean = np.empty((n_q, PITCH_BUCKET_COUNT), dtype=np.float64)
    b_exp_std = np.empty((n_q, PITCH_BUCKET_COUNT), dtype=np.float64)
    b_w_norm = np.zeros((n_q, PITCH_BUCKET_COUNT, global_max_m), dtype=np.float32)
    b_wq_unit = np.zeros((n_q, PITCH_BUCKET_COUNT, global_max_m), dtype=np.float32)
    b_wu_unit = np.zeros((n_q, PITCH_BUCKET_COUNT, global_max_m), dtype=np.float32)
    b_wrq_unit = np.zeros((n_q, PITCH_BUCKET_COUNT, global_max_m), dtype=np.float32)
    b_use_detrend = np.zeros((n_q, PITCH_BUCKET_COUNT), dtype=np.bool_)
    b_all_valid = np.zeros((n_q, PITCH_BUCKET_COUNT), dtype=np.bool_)
    b_dw_norm = np.zeros((n_q, PITCH_BUCKET_COUNT, max_md), dtype=np.float32)
    b_dwq_unit = np.zeros((n_q, PITCH_BUCKET_COUNT, max_md), dtype=np.float32)
    b_use_deriv = np.zeros((n_q, PITCH_BUCKET_COUNT), dtype=np.bool_)
    b_fdw_norm = np.zeros((n_q, PITCH_BUCKET_COUNT, max_md), dtype=np.float32)
    b_fdwq_unit = np.zeros((n_q, PITCH_BUCKET_COUNT, max_md), dtype=np.float32)
    b_use_fderiv = np.zeros((n_q, PITCH_BUCKET_COUNT), dtype=np.bool_)
    b_hp_w_norm = np.zeros((n_q, PITCH_BUCKET_COUNT, global_max_m), dtype=np.float32)
    b_hp_wq_unit = np.zeros((n_q, PITCH_BUCKET_COUNT, global_max_m), dtype=np.float32)
    b_use_hp = np.zeros((n_q, PITCH_BUCKET_COUNT), dtype=np.bool_)
    b_whz_norm = np.zeros((n_q, PITCH_BUCKET_COUNT, global_max_m), dtype=np.float32)
    b_whz_unit = np.zeros((n_q, PITCH_BUCKET_COUNT, global_max_m), dtype=np.float32)
    b_eff_haze_w = np.zeros((n_q, PITCH_BUCKET_COUNT), dtype=np.float64)
    b_haze_gate = np.zeros((n_q, PITCH_BUCKET_COUNT), dtype=np.float64)
    b_sub_q = np.full((n_q, PITCH_BUCKET_COUNT, max(1, n_sub), global_max_m), -999.0, dtype=np.float32)
    sub_layer_weights = (
        np.array([lw for _, lw in clean_sub_layers], dtype=np.float32)
        if n_sub > 0
        else np.zeros(0, dtype=np.float32)
    )

    for qi, qitem in enumerate(query_items):
        (
            f_idx,
            roll_deg,
            prior_pen,
            b0_i,
            q0_m,
            inv_sq,
            u5,
            s_sig,
            pp_dz,
            vs,
            bdata,
        ) = qitem
        q_fov_idx[qi] = f_idx
        q_rolls[qi] = roll_deg
        q_prior_pen[qi] = prior_pen
        q_b0_idx[qi] = b0_i
        q_q0_mean[qi] = q0_m
        q_inv_slope_q[qi] = inv_sq
        q_use_5pt[qi] = u5
        q_sub_sigma[qi] = s_sig
        q_pos_pitch_dz[qi] = pp_dz
        q_valid_starts[qi, :] = vs

        for bi, item in enumerate(bdata):
            (
                m_b,
                q_wmean,
                expected_std_deg,
                w_norm,
                wq_unit,
                wu_unit,
                wrq_unit,
                use_detrend,
                all_valid_b,
                dw_norm,
                dwq_unit,
                use_deriv_b,
                fdw_norm,
                fdwq_unit,
                use_fderiv_b,
                hp_w_norm,
                hp_wq_unit,
                use_hp_b,
                whz_norm,
                whz_unit,
                eff_haze_w,
                haze_gate,
                sub_proj_list,
            ) = item
            md_b = m_b - 1
            b_nbins[qi, bi] = m_b
            b_q_wmean[qi, bi] = q_wmean
            b_exp_std[qi, bi] = expected_std_deg
            b_w_norm[qi, bi, :m_b] = w_norm
            b_wq_unit[qi, bi, :m_b] = wq_unit
            b_wu_unit[qi, bi, :m_b] = wu_unit
            b_wrq_unit[qi, bi, :m_b] = wrq_unit
            b_use_detrend[qi, bi] = use_detrend
            b_all_valid[qi, bi] = all_valid_b
            b_dw_norm[qi, bi, :md_b] = dw_norm
            b_dwq_unit[qi, bi, :md_b] = dwq_unit
            b_use_deriv[qi, bi] = use_deriv_b
            b_fdw_norm[qi, bi, :md_b] = fdw_norm
            b_fdwq_unit[qi, bi, :md_b] = fdwq_unit
            b_use_fderiv[qi, bi] = use_fderiv_b
            b_hp_w_norm[qi, bi, :m_b] = hp_w_norm
            b_hp_wq_unit[qi, bi, :m_b] = hp_wq_unit
            b_use_hp[qi, bi] = use_hp_b
            b_whz_norm[qi, bi, :m_b] = whz_norm
            b_whz_unit[qi, bi, :m_b] = whz_unit
            b_eff_haze_w[qi, bi] = eff_haze_w
            b_haze_gate[qi, bi] = haze_gate
            for li in range(n_sub):
                sp_arr = sub_proj_list[li]
                b_sub_q[qi, bi, li, :m_b] = np.where(np.isfinite(sp_arr), sp_arr, -999.0).astype(np.float32)

    return {
        "p_vals": p_vals,
        "inv_p_step": inv_p_step,
        "fovs": list(fovs),
        "fov_n_bins": fov_n_bins,
        "trace_mode": "manual" if is_manual else "auto",
        "n_sub_layers": n_sub,
        "q_fov_idx": q_fov_idx,
        "q_rolls": q_rolls,
        "q_prior_pen": q_prior_pen,
        "q_b0_idx": q_b0_idx,
        "q_q0_mean": q_q0_mean,
        "q_inv_slope_q": q_inv_slope_q,
        "q_use_5pt": q_use_5pt,
        "q_sub_sigma": q_sub_sigma,
        "q_pos_pitch_dz": q_pos_pitch_dz,
        "q_valid_starts": q_valid_starts,
        "b_nbins": b_nbins,
        "b_q_wmean": b_q_wmean,
        "b_exp_std": b_exp_std,
        "b_w_norm": b_w_norm,
        "b_wq_unit": b_wq_unit,
        "b_wu_unit": b_wu_unit,
        "b_wrq_unit": b_wrq_unit,
        "b_use_detrend": b_use_detrend,
        "b_all_valid": b_all_valid,
        "b_dw_norm": b_dw_norm,
        "b_dwq_unit": b_dwq_unit,
        "b_use_deriv": b_use_deriv,
        "b_fdw_norm": b_fdw_norm,
        "b_fdwq_unit": b_fdwq_unit,
        "b_use_fderiv": b_use_fderiv,
        "b_hp_w_norm": b_hp_w_norm,
        "b_hp_wq_unit": b_hp_wq_unit,
        "b_use_hp": b_use_hp,
        "b_whz_norm": b_whz_norm,
        "b_whz_unit": b_whz_unit,
        "b_eff_haze_w": b_eff_haze_w,
        "b_haze_gate": b_haze_gate,
        "b_sub_q": b_sub_q,
        "sub_layer_weights": sub_layer_weights,
    }


def load_ridges_bundle_for_search(ridges_json_path: Path | None) -> dict | None:
    """Load multi-layer ridge curves and 3D haze reliability metadata from ridges.json."""
    if ridges_json_path is None or not ridges_json_path.is_file():
        return None
    try:
        meta = json.loads(ridges_json_path.read_text(encoding="utf-8"))
        npz_path = ridges_json_path.parent / meta.get("npz_file", ridges_json_path.with_suffix(".npz").name)
        if not npz_path.is_file():
            return None
        sub_layers: list[dict] = []
        main_layer = None
        main_weights = None
        main_haze = None
        with np.load(str(npz_path)) as zf:
            for lm in meta.get("layers", []):
                key = lm.get("npz_key", f"layer_{lm.get('index', 0)}")
                if key not in zf:
                    continue
                arr = zf[key].astype(np.float32)
                if lm.get("index", 0) == 0 or lm.get("role") == "horizon":
                    main_layer = arr
                    if "weights_0" in zf:
                        main_weights = np.clip(np.nan_to_num(zf["weights_0"].astype(np.float32), nan=0.0), 0.0, 1.0)
                    if "haze_0" in zf:
                        main_haze = zf["haze_0"].astype(np.float32)
                else:
                    item = dict(lm)
                    item["y_norm"] = arr
                    sub_layers.append(item)
        return {
            "trace_mode": meta.get("trace_mode", "auto"),
            "haze_3d": meta.get("haze_3d", {}),
            "main_layer": main_layer,
            "main_weights": main_weights,
            "main_haze": main_haze,
            "sub_layers": sub_layers,
        }
    except Exception:
        return None


def load_skyline_bundle(
    sky_path: Path,
    weights_path: Path | None = None,
    haze_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Load skyline.npy plus optional per-column weights and atmospheric haze arrays."""
    skyline = np.load(str(sky_path)).astype(np.float32)
    sky_weights: np.ndarray | None = None
    if weights_path is None:
        auto_w = sky_path.with_name(f"{sky_path.stem}_weights.npy")
        weights_path = auto_w if auto_w.is_file() else None
    if weights_path is not None and weights_path.is_file():
        loaded_w = np.load(str(weights_path)).astype(np.float32)
        if loaded_w.shape == skyline.shape:
            sky_weights = np.clip(np.nan_to_num(loaded_w, nan=0.0), 0.0, 1.0)

    sky_haze: np.ndarray | None = None
    if haze_path is None:
        auto_hz = sky_path.with_name(f"{sky_path.stem}_haze.npy")
        haze_path = auto_hz if auto_hz.is_file() else None
    if haze_path is not None and haze_path.is_file():
        loaded_hz = np.load(str(haze_path)).astype(np.float32)
        if loaded_hz.shape == skyline.shape:
            sky_haze = loaded_hz
    return skyline, sky_weights, sky_haze


def search_index_arrays(
    lats: np.ndarray,
    lons: np.ndarray,
    elevations: np.ndarray,
    horizons_in: np.ndarray,
    horizon_dists: np.ndarray | None,
    batch: dict,
    top_k: int = 5,
    min_dist_km: float = 2.0,
    min_relief: float = 1.5,
    detrend_weight: float = 0.30,
    deriv_weight: float = 0.22,
    detail_weight: float | None = None,
    amp_weight: float = 0.65,
    pitch_deadzone: float = 22.0,
    pitch_penalty: float = 0.012,
    prox_pen_weight: float | None = None,
    use_haze: bool = True,
    sub_elevs: np.ndarray | None = None,
    sub_dists: np.ndarray | None = None,
    sub_ridge_weight: float = 0.0,
    return_all_scores: bool = False,
) -> tuple[list[dict], dict | None]:
    """Run batched 3D skyline search directly on in-memory DEM horizon arrays."""
    horizons = np.ascontiguousarray(horizons_in.astype(np.float32))
    n_obs, n_azi = horizons.shape
    azi_step = 360.0 / float(n_azi)

    has_dists = horizon_dists is not None and horizon_dists.shape == horizons.shape
    if has_dists:
        dists_km = horizon_dists.astype(np.float32) * 0.01
        haze_phys = np.ascontiguousarray((1.0 - np.exp(-dists_km / 22.0)).astype(np.float32))
        hdists_u16 = np.ascontiguousarray(horizon_dists.astype(np.uint16))
    else:
        haze_phys = np.empty((1, 1), dtype=np.float32)
        hdists_u16 = np.empty((1, 1), dtype=np.uint16)

    b_eff_haze_w = batch["b_eff_haze_w"] if use_haze else np.zeros_like(batch["b_eff_haze_w"])
    b_haze_gate = batch["b_haze_gate"] if use_haze else np.zeros_like(batch["b_haze_gate"])

    use_sub = (
        use_haze
        and sub_ridge_weight > 0.0
        and batch.get("n_sub_layers", 0) > 0
        and sub_elevs is not None
        and sub_dists is not None
        and sub_elevs.shape[0] == n_obs
        and sub_elevs.shape[1] == n_azi
    )
    if use_sub:
        se_arr = np.ascontiguousarray(np.where(np.isfinite(sub_elevs), sub_elevs, -999.0).astype(np.float32))
        sd_arr = np.ascontiguousarray(sub_dists.astype(np.uint16))
        eff_sub_w = float(np.clip(sub_ridge_weight, 0.0, 0.35))
    else:
        se_arr = np.empty((1, 1, 1), dtype=np.float32)
        sd_arr = np.empty((1, 1, 1), dtype=np.uint16)
        eff_sub_w = 0.0

    is_manual = batch.get("trace_mode", "auto") == "manual"
    if detail_weight is None:
        eff_detail_w = 0.18 if is_manual else 0.0
        eff_detrend_w = 0.25 if is_manual else float(detrend_weight)
        eff_deriv_w = 0.20 if is_manual else float(deriv_weight)
    else:
        eff_detail_w = float(max(0.0, detail_weight))
        eff_detrend_w = float(detrend_weight)
        eff_deriv_w = float(deriv_weight)

    if prox_pen_weight is None:
        eff_prox_w = 0.09 if has_dists else 0.0
    else:
        eff_prox_w = float(max(0.0, prox_pen_weight)) if has_dists else 0.0

    best_scores = np.full(n_obs, -2.0, dtype=np.float32)
    best_starts = np.zeros(n_obs, dtype=np.int32)
    best_fov_idx = np.full(n_obs, -1, dtype=np.int32)
    best_rolls = np.zeros(n_obs, dtype=np.float32)
    best_pitches = np.zeros(n_obs, dtype=np.float32)
    best_nbins = np.zeros(n_obs, dtype=np.int32)

    match_batch_numba(
        horizons,
        haze_phys,
        se_arr,
        sd_arr,
        hdists_u16,
        batch["p_vals"],
        batch["q_fov_idx"],
        batch["q_rolls"],
        batch["q_prior_pen"],
        batch["q_b0_idx"],
        batch["q_q0_mean"],
        batch["q_inv_slope_q"],
        batch["q_use_5pt"],
        batch["q_sub_sigma"],
        batch["q_pos_pitch_dz"],
        batch["q_valid_starts"],
        batch["b_nbins"],
        batch["b_q_wmean"],
        batch["b_exp_std"],
        batch["b_w_norm"],
        batch["b_wq_unit"],
        batch["b_wu_unit"],
        batch["b_wrq_unit"],
        batch["b_use_detrend"],
        batch["b_all_valid"],
        eff_detrend_w,
        batch["b_dw_norm"],
        batch["b_dwq_unit"],
        batch["b_use_deriv"],
        batch["b_fdw_norm"],
        batch["b_fdwq_unit"],
        batch["b_use_fderiv"],
        batch["b_hp_w_norm"],
        batch["b_hp_wq_unit"],
        batch["b_use_hp"],
        batch["b_whz_norm"],
        batch["b_whz_unit"],
        b_eff_haze_w,
        b_haze_gate,
        batch["b_sub_q"],
        batch["sub_layer_weights"],
        eff_sub_w,
        float(PITCH_BUCKET_MIN_DEG),
        float(batch["inv_p_step"]),
        float(min_relief),
        float(max(0.0, amp_weight)),
        float(AMP_RATIO_DEADZONE),
        eff_deriv_w,
        eff_detail_w,
        eff_prox_w,
        float(max(0.0, pitch_deadzone)),
        float(max(0.0, pitch_penalty)),
        best_scores,
        best_starts,
        best_fov_idx,
        best_rolls,
        best_pitches,
        best_nbins,
    )

    results = select_top_distinct(
        best_scores,
        best_starts,
        best_fov_idx,
        best_rolls,
        best_pitches,
        best_nbins,
        lats,
        lons,
        elevations,
        batch["fovs"],
        batch["fov_n_bins"],
        azi_step,
        top_k=top_k,
        min_dist_km=min_dist_km,
    )

    extra = None
    if return_all_scores:
        extra = {
            "best_scores": best_scores,
            "best_starts": best_starts,
            "best_fov_idx": best_fov_idx,
            "best_rolls": best_rolls,
            "best_pitches": best_pitches,
            "best_nbins": best_nbins,
            "horizons": horizons,
            "azi_step": azi_step,
        }
    return results, extra


def search_index_file(
    index_path: Path,
    batch: dict,
    top_k: int = 5,
    min_dist_km: float = 2.0,
    min_relief: float = 1.5,
    detrend_weight: float = 0.30,
    deriv_weight: float = 0.22,
    detail_weight: float | None = None,
    amp_weight: float = 0.65,
    pitch_deadzone: float = 22.0,
    pitch_penalty: float = 0.012,
    prox_pen_weight: float | None = None,
    use_haze: bool = True,
    sub_ridge_weight: float = 0.0,
    return_all_scores: bool = False,
) -> tuple[list[dict], dict | None]:
    """Load an .npz DEM index and run batched 3D skyline search in-memory."""
    with np.load(str(index_path)) as data:
        lats = data["lats"].astype(np.float64)
        lons = data["lons"].astype(np.float64)
        elevations = data["elevations"].astype(np.float32)
        horizons = data["horizons"]
        horizon_dists = data["horizon_dists"] if "horizon_dists" in data else None
        sub_elevs = data["sub_elevs"] if "sub_elevs" in data else None
        sub_dists = data["sub_dists"] if "sub_dists" in data else None
    return search_index_arrays(
        lats,
        lons,
        elevations,
        horizons,
        horizon_dists,
        batch=batch,
        top_k=top_k,
        min_dist_km=min_dist_km,
        min_relief=min_relief,
        detrend_weight=detrend_weight,
        deriv_weight=deriv_weight,
        detail_weight=detail_weight,
        amp_weight=amp_weight,
        pitch_deadzone=pitch_deadzone,
        pitch_penalty=pitch_penalty,
        prox_pen_weight=prox_pen_weight,
        use_haze=use_haze,
        sub_elevs=sub_elevs,
        sub_dists=sub_dists,
        sub_ridge_weight=sub_ridge_weight,
        return_all_scores=return_all_scores,
    )


@njit(parallel=True, fastmath=True, cache=True)
def match_fov_numba(
    horizons: np.ndarray,
    haze_phys: np.ndarray,
    p_vals: np.ndarray,
    b_nbins: np.ndarray,
    b_q_wmean: np.ndarray,
    b_exp_std: np.ndarray,
    b_w_norm: np.ndarray,
    b_wq_unit: np.ndarray,
    b_wu_unit: np.ndarray,
    b_wrq_unit: np.ndarray,
    b_use_detrend: np.ndarray,
    detrend_weight: float,
    b_dw_norm: np.ndarray,
    b_dwq_unit: np.ndarray,
    b_use_deriv: np.ndarray,
    b_whz_norm: np.ndarray,
    b_whz_unit: np.ndarray,
    b_eff_haze_w: np.ndarray,
    b_haze_gate: np.ndarray,
    b0_idx: int,
    q0_mean: float,
    inv_slope_q: float,
    p_min: float,
    inv_p_step: float,
    valid_starts: np.ndarray,
    min_relief_deg: float,
    amp_weight: float,
    amp_deadzone: float,
    deriv_weight: float,
    deriv_kernel_size: int,
    pitch_deadzone_deg: float,
    pitch_pen_rate: float,
    prior_pen: float,
    best_scores: np.ndarray,
    best_starts: np.ndarray,
    best_fov_idx: np.ndarray,
    best_rolls: np.ndarray,
    best_pitches: np.ndarray,
    best_nbins: np.ndarray,
    fov_idx: int,
    roll_deg: float,
) -> None:
    """
    Compute the best relief-filtered, 2.5D physics-weighted score across all
    grid points in parallel using Numba with self-consistent 3D camera pitch:
      - Selects in O(1) the exact precomputed 3D pinhole pitch bucket whose
        skyline mean matches the candidate DEM window elevation `h_wmean`,
        eliminating wide-angle pitch bowing (`p * (1 - cos(alpha))`) at zero
        extra runtime cost
      - Weighted Pearson NCC for elevation (`hNCC`), linear-detrended residual
        (`detrended_NCC`), and smoothed 1st derivative (`dNCC`)
      - Physically scaled Koschmieder haze-to-distance matching (`1 - exp(-d_km/22)`)
      - Vertical amplitude ratio penalty (`amp_pen`)
      - Realistic camera-pitch plausibility penalty (`|implied_pitch| > 22°`)
    """
    n_obs, n_azi = horizons.shape
    n_p = p_vals.shape[0]
    max_m = b_w_norm.shape[1]
    max_md = b_dw_norm.shape[1]
    m_ref = int(b_nbins[b0_idx])
    inv_m_ref = 1.0 / float(m_ref)
    ext_len = n_azi + max_m
    d_ext_len = n_azi + max_md

    min_var_sum_lb = 0.5 * min_relief_deg * min_relief_deg
    has_haze_dem = haze_phys.shape[0] == n_obs and haze_phys.shape[1] == n_azi

    any_deriv = False
    any_haze_or_dist = False
    for b_i in range(n_p):
        if deriv_weight > 0.0 and b_use_deriv[b_i]:
            any_deriv = True
        if has_haze_dem and (b_eff_haze_w[b_i] > 0.0 or b_haze_gate[b_i] > 0.3):
            any_haze_or_dist = True

    # Binomial Gaussian weights: 5-pt (~2.0 deg) for narrow FOV <= 50 deg,
    # 7-pt (~3.0 deg) for wider FOV > 50 deg, keeping relative bandwidth consistent.
    use_5pt = deriv_kernel_size <= 5
    k0 = 1.0 / 64.0
    k1 = 6.0 / 64.0
    k2 = 15.0 / 64.0
    k3 = 20.0 / 64.0
    k5_0 = 1.0 / 16.0
    k5_1 = 4.0 / 16.0
    k5_2 = 6.0 / 16.0

    for i in prange(n_obs):
        h_ext = np.empty(ext_len, dtype=np.float32)
        csum = np.empty(ext_len + 1, dtype=np.float64)
        csum2 = np.empty(ext_len + 1, dtype=np.float64)

        csum[0] = 0.0
        csum2[0] = 0.0
        s1 = 0.0
        s2 = 0.0

        for j in range(ext_len):
            idx = j if j < n_azi else j - n_azi
            val = float(horizons[i, idx])
            h_ext[j] = np.float32(val)
            s1 += val
            s2 += val * val
            csum[j + 1] = s1
            csum2[j + 1] = s2

        hz_ext = np.empty(ext_len if any_haze_or_dist else 1, dtype=np.float32)
        if any_haze_or_dist:
            for j in range(ext_len):
                idx = j if j < n_azi else j - n_azi
                hz_ext[j] = haze_phys[i, idx]

        dh_ext = np.empty(d_ext_len if any_deriv else 1, dtype=np.float32)
        if any_deriv:
            h_sm = np.empty(n_azi, dtype=np.float32)
            if use_5pt:
                for j in range(n_azi):
                    jm2 = j - 2 if j >= 2 else j - 2 + n_azi
                    jm1 = j - 1 if j >= 1 else n_azi - 1
                    jp1 = j + 1 if j + 1 < n_azi else 0
                    jp2 = j + 2 if j + 2 < n_azi else j + 2 - n_azi
                    h_sm[j] = np.float32(
                        k5_0 * (float(horizons[i, jm2]) + float(horizons[i, jp2]))
                        + k5_1 * (float(horizons[i, jm1]) + float(horizons[i, jp1]))
                        + k5_2 * float(horizons[i, j])
                    )
            else:
                for j in range(n_azi):
                    jm3 = j - 3 if j >= 3 else j - 3 + n_azi
                    jm2 = j - 2 if j >= 2 else j - 2 + n_azi
                    jm1 = j - 1 if j >= 1 else n_azi - 1
                    jp1 = j + 1 if j + 1 < n_azi else 0
                    jp2 = j + 2 if j + 2 < n_azi else j + 2 - n_azi
                    jp3 = j + 3 if j + 3 < n_azi else j + 3 - n_azi
                    h_sm[j] = np.float32(
                        k0 * (float(horizons[i, jm3]) + float(horizons[i, jp3]))
                        + k1 * (float(horizons[i, jm2]) + float(horizons[i, jp2]))
                        + k2 * (float(horizons[i, jm1]) + float(horizons[i, jp1]))
                        + k3 * float(horizons[i, j])
                    )

            for j in range(d_ext_len):
                j0 = j if j < n_azi else j - n_azi
                j1 = 0 if j0 == n_azi - 1 else j0 + 1
                dh_ext[j] = np.float32(float(h_sm[j1]) - float(h_sm[j0]))

        local_best = best_scores[i]
        local_start = best_starts[i]
        local_fov = best_fov_idx[i]
        local_roll = best_rolls[i]
        local_pitch = best_pitches[i]
        local_nbins = best_nbins[i]

        for s in range(n_azi):
            if not valid_starts[s]:
                continue

            # Fast O(1) lower-bound filter to reject flat windows immediately.
            win_sum_full = csum[s + m_ref] - csum[s]
            win_sum2_full = csum2[s + m_ref] - csum2[s]
            var_sum_full = win_sum2_full - (win_sum_full * win_sum_full) * inv_m_ref
            if var_sum_full <= 1e-8 or var_sum_full < min_var_sum_lb:
                continue

            # O(1) self-consistent pitch bucket lookup from the DEM window mean elevation.
            h_mean_est = win_sum_full * inv_m_ref
            p_est = (h_mean_est - q0_mean) * inv_slope_q
            b = int(math.floor((p_est - p_min) * inv_p_step + 0.5))
            if b < 0:
                b = 0
            elif b >= n_p:
                b = n_p - 1
            # Refine +-1 bucket against exact precomputed q_wmean[b].
            best_diff = abs(h_mean_est - b_q_wmean[b])
            if b + 1 < n_p and abs(h_mean_est - b_q_wmean[b + 1]) < best_diff:
                b = b + 1
            elif b - 1 >= 0 and abs(h_mean_est - b_q_wmean[b - 1]) < best_diff:
                b = b - 1

            m = int(b_nbins[b])
            eff_detrend_w = detrend_weight if (b_use_detrend[b] and detrend_weight > 0.0) else 0.0

            h_wmean = 0.0
            h_wsum2 = 0.0
            dot = 0.0
            u_dot = 0.0
            r_dot = 0.0
            h_min = 1e9
            h_max = -1e9

            if eff_detrend_w > 0.0:
                for k in range(m):
                    wk = float(b_w_norm[b, k])
                    if wk > 0.0:
                        hv = float(h_ext[s + k])
                        h_wmean += wk * hv
                        h_wsum2 += wk * hv * hv
                        dot += float(b_wq_unit[b, k]) * hv
                        u_dot += float(b_wu_unit[b, k]) * hv
                        r_dot += float(b_wrq_unit[b, k]) * hv
                        if hv < h_min:
                            h_min = hv
                        if hv > h_max:
                            h_max = hv
            else:
                for k in range(m):
                    wk = float(b_w_norm[b, k])
                    if wk > 0.0:
                        hv = float(h_ext[s + k])
                        h_wmean += wk * hv
                        h_wsum2 += wk * hv * hv
                        dot += float(b_wq_unit[b, k]) * hv
                        if hv < h_min:
                            h_min = hv
                        if hv > h_max:
                            h_max = hv

            # Safety re-bucket for heavily NaN-masked or unevenly weighted skylines on steep slopes.
            if abs(h_wmean - b_q_wmean[b]) > 1.8:
                p_est2 = (h_wmean - q0_mean) * inv_slope_q
                b2 = int(math.floor((p_est2 - p_min) * inv_p_step + 0.5))
                if b2 < 0:
                    b2 = 0
                elif b2 >= n_p:
                    b2 = n_p - 1
                bd2 = abs(h_wmean - b_q_wmean[b2])
                if b2 + 1 < n_p and abs(h_wmean - b_q_wmean[b2 + 1]) < bd2:
                    b2 = b2 + 1
                elif b2 - 1 >= 0 and abs(h_wmean - b_q_wmean[b2 - 1]) < bd2:
                    b2 = b2 - 1
                if b2 != b:
                    b = b2
                    m = int(b_nbins[b])
                    eff_detrend_w = detrend_weight if (b_use_detrend[b] and detrend_weight > 0.0) else 0.0
                    h_wmean = 0.0
                    h_wsum2 = 0.0
                    dot = 0.0
                    u_dot = 0.0
                    r_dot = 0.0
                    h_min = 1e9
                    h_max = -1e9
                    if eff_detrend_w > 0.0:
                        for k in range(m):
                            wk = float(b_w_norm[b, k])
                            if wk > 0.0:
                                hv = float(h_ext[s + k])
                                h_wmean += wk * hv
                                h_wsum2 += wk * hv * hv
                                dot += float(b_wq_unit[b, k]) * hv
                                u_dot += float(b_wu_unit[b, k]) * hv
                                r_dot += float(b_wrq_unit[b, k]) * hv
                                if hv < h_min:
                                    h_min = hv
                                if hv > h_max:
                                    h_max = hv
                    else:
                        for k in range(m):
                            wk = float(b_w_norm[b, k])
                            if wk > 0.0:
                                hv = float(h_ext[s + k])
                                h_wmean += wk * hv
                                h_wsum2 += wk * hv * hv
                                dot += float(b_wq_unit[b, k]) * hv
                                if hv < h_min:
                                    h_min = hv
                                if hv > h_max:
                                    h_max = hv

            if (h_max - h_min) < min_relief_deg:
                continue

            h_wvar = h_wsum2 - h_wmean * h_wmean
            if h_wvar <= 1e-8:
                continue

            dem_std_deg = math.sqrt(h_wvar)
            height_ncc = dot / dem_std_deg
            if height_ncc > 1.0:
                height_ncc = 1.0
            elif height_ncc < -1.0:
                height_ncc = -1.0

            # Weighted linear-detrended NCC (peaks & saddles after removing global slope)
            if eff_detrend_w > 0.0:
                r_wvar = h_wvar - u_dot * u_dot
                if r_wvar > 1e-8 and r_wvar > 1e-6 * h_wvar:
                    detrend_ncc = r_dot / math.sqrt(r_wvar)
                    if detrend_ncc > 1.0:
                        detrend_ncc = 1.0
                    elif detrend_ncc < -1.0:
                        detrend_ncc = -1.0
                    use_dt_here = True
                else:
                    detrend_ncc = height_ncc
                    use_dt_here = False
            else:
                detrend_ncc = height_ncc
                use_dt_here = False

            # Weighted smoothed 1st-derivative NCC
            use_deriv = deriv_weight > 0.0 and b_use_deriv[b]
            eff_deriv_w = deriv_weight if use_deriv else 0.0
            h_weight = 1.0 - eff_deriv_w - eff_detrend_w
            if use_deriv:
                md = m - 1
                d_wmean = 0.0
                d_wsum2 = 0.0
                d_dot = 0.0
                for k in range(md):
                    dwk = float(b_dw_norm[b, k])
                    if dwk > 0.0:
                        dv = float(dh_ext[s + k])
                        d_wmean += dwk * dv
                        d_wsum2 += dwk * dv * dv
                        d_dot += float(b_dwq_unit[b, k]) * dv
                d_wvar = d_wsum2 - d_wmean * d_wmean
                if d_wvar > 1e-10:
                    deriv_ncc = d_dot / math.sqrt(d_wvar)
                    if deriv_ncc > 1.0:
                        deriv_ncc = 1.0
                    elif deriv_ncc < -1.0:
                        deriv_ncc = -1.0
                else:
                    deriv_ncc = 0.0
            else:
                deriv_ncc = 0.0

            if use_dt_here:
                shape_ncc = h_weight * height_ncc + eff_detrend_w * detrend_ncc + eff_deriv_w * deriv_ncc
            else:
                shape_ncc = (h_weight + eff_detrend_w) * height_ncc + eff_deriv_w * deriv_ncc

            # Physically scaled Koschmieder haze-to-distance check (1 - exp(-d_km / 22))
            eff_haze_w = b_eff_haze_w[b]
            haze_gate = b_haze_gate[b]
            use_haze = eff_haze_w > 0.0 and has_haze_dem
            use_dist_check = haze_gate > 0.3 and has_haze_dem
            dist_pen = 0.0
            if use_haze or use_dist_check:
                z_wmean = 0.0
                z_wsum2 = 0.0
                z_dot = 0.0
                z_min = 1.0
                z_max = 0.0
                for k in range(m):
                    wzk = float(b_whz_norm[b, k])
                    if wzk > 0.0:
                        zv = float(hz_ext[s + k])
                        z_wmean += wzk * zv
                        z_wsum2 += wzk * zv * zv
                        z_dot += float(b_whz_unit[b, k]) * zv
                        if zv < z_min:
                            z_min = zv
                        if zv > z_max:
                            z_max = zv
                z_wvar = z_wsum2 - z_wmean * z_wmean
                if z_wvar < 0.0:
                    z_wvar = 0.0

                if use_haze:
                    if z_wvar > 1e-6:
                        # Regularization (+0.002 on [0,1] Koschmieder scale) sends flat-distance walls -> 0
                        haze_ncc = z_dot / math.sqrt(z_wvar + 0.002)
                        if haze_ncc > 1.0:
                            haze_ncc = 1.0
                        elif haze_ncc < -1.0:
                            haze_ncc = -1.0
                    else:
                        haze_ncc = 0.0
                    combined_ncc = (1.0 - eff_haze_w) * shape_ncc + eff_haze_w * haze_ncc
                else:
                    combined_ncc = shape_ncc

                # Physical distance-range check: strong depth haze in photo (haze_gate > 0.3)
                # requires genuinely distant peaks (p90 >= 15 km) and depth span (>= 10 km).
                if use_dist_check:
                    z_std = math.sqrt(z_wvar)
                    z_p90 = z_wmean + 1.28 * z_std
                    if z_p90 > z_max:
                        z_p90 = z_max
                    if z_p90 > 0.995:
                        z_p90 = 0.995
                    z_p10 = z_wmean - 1.28 * z_std
                    if z_p10 < z_min:
                        z_p10 = z_min
                    if z_p10 < 0.0:
                        z_p10 = 0.0

                    p90_dist_km = -22.0 * math.log(1.0 - z_p90)
                    p10_dist_km = -22.0 * math.log(1.0 - z_p10)
                    dist_span_km = p90_dist_km - p10_dist_km

                    far_def = 0.0
                    if p90_dist_km < 15.0:
                        far_def = (15.0 - p90_dist_km) / 10.0
                        if far_def > 1.0:
                            far_def = 1.0
                    span_def = 0.0
                    if dist_span_km < 10.0:
                        span_def = (10.0 - dist_span_km) / 7.0
                        if span_def > 1.0:
                            span_def = 1.0
                    dist_pen = (0.10 * haze_gate) * (0.60 * far_def + 0.40 * span_def)
            else:
                combined_ncc = shape_ncc

            score = combined_ncc - dist_pen - prior_pen
            expected_std_deg = b_exp_std[b]
            if amp_weight > 0.0 and expected_std_deg > 1e-4 and combined_ncc > 0.0 and dem_std_deg > 1e-6:
                log_ratio = abs(math.log(dem_std_deg / expected_std_deg))
                if log_ratio > amp_deadzone:
                    excess = log_ratio - amp_deadzone
                    score -= amp_weight * excess * excess

            # Realistic camera-pitch plausibility check (exact implied 3D pitch)
            implied_pitch = p_vals[b] + (h_wmean - b_q_wmean[b]) * inv_slope_q
            if pitch_pen_rate > 0.0:
                abs_pitch = abs(implied_pitch)
                if abs_pitch > pitch_deadzone_deg:
                    p_pen = pitch_pen_rate * (abs_pitch - pitch_deadzone_deg)
                    if p_pen > 0.15:
                        p_pen = 0.15
                    score -= p_pen

            if score > local_best:
                local_best = np.float32(score)
                local_start = np.int32(s)
                local_fov = np.int32(fov_idx)
                local_roll = np.float32(roll_deg)
                local_pitch = np.float32(implied_pitch)
                local_nbins = np.int32(m)

        best_scores[i] = local_best
        best_starts[i] = local_start
        best_fov_idx[i] = local_fov
        best_rolls[i] = local_roll
        best_pitches[i] = local_pitch
        best_nbins[i] = local_nbins


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two (lat, lon) points."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi * 0.5) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam * 0.5) ** 2
    return 2.0 * R_EARTH_KM * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def select_top_distinct(
    scores: np.ndarray,
    starts: np.ndarray,
    fov_indices: np.ndarray,
    rolls: np.ndarray,
    pitches: np.ndarray,
    nbins_arr: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    elevations: np.ndarray,
    fovs: list[float],
    fov_n_bins: list[int],
    azi_step: float,
    top_k: int,
    min_dist_km: float,
) -> list[dict]:
    """Select Top K matches separated by at least `min_dist_km`."""
    order = np.argsort(-scores)
    selected: list[dict] = []

    for idx in order:
        i = int(idx)
        score = float(scores[i])
        f_idx = int(fov_indices[i])
        if f_idx < 0 or score <= -1.5:
            break

        lat = float(lats[i])
        lon = float(lons[i])

        if min_dist_km > 0.0:
            too_close = False
            for item in selected:
                if haversine_km(lat, lon, item["lat"], item["lon"]) < min_dist_km:
                    too_close = True
                    break
            if too_close:
                continue

        start = int(starts[i])
        n_bins = int(nbins_arr[i]) if int(nbins_arr[i]) >= 4 else fov_n_bins[f_idx]
        azi_center = (start * azi_step + 0.5 * (n_bins - 1) * azi_step) % 360.0

        selected.append(
            {
                "grid_idx": i,
                "score": score,
                "lat": lat,
                "lon": lon,
                "elevation": float(elevations[i]),
                "start_idx": start,
                "n_bins": n_bins,
                "azi": azi_center,
                "fov": fovs[f_idx],
                "roll": float(rolls[i]),
                "pitch": float(pitches[i]),
            }
        )
        if len(selected) >= top_k:
            break

    return selected


def compute_confidence(
    top_scores: list[float],
    background_scores: list[float] | None = None,
) -> dict:
    """
    Evaluate 3-tier geolocation confidence (HIGH / MEDIUM / LOW) from Top-1 score,
    lead (`gap`) over #2, and Z-score against remaining candidates.
    """
    if not top_scores:
        return {
            "level": "LOW",
            "label": "LOW / AMBIGUOUS",
            "top1": 0.0,
            "gap": 0.0,
            "z_score": None,
            "tip": (
                "Skyline may be non-unique, occluded, or outside the search area — "
                "try manual trace, foreground ridge, or narrower region."
            ),
        }

    top1 = float(top_scores[0])
    gap = float(top1 - top_scores[1]) if len(top_scores) >= 2 else 0.03

    others = (
        [float(s) for s in background_scores if s > -1.5]
        if background_scores and len(background_scores) >= 2
        else [float(s) for s in top_scores[1:]]
    )
    z_score: float | None = None
    if len(others) >= 2:
        std_o = float(np.std(others))
        if std_o > 1e-5:
            z_score = (top1 - float(np.mean(others))) / std_o

    if (top1 >= 0.91 and gap >= 0.025) or (
        top1 >= 0.92 and gap >= 0.015 and z_score is not None and z_score >= 3.5
    ):
        level = "HIGH"
        label = "HIGH CONFIDENCE"
        tip = "Strong unique skyline match with a clear margin over runner-up candidates."
    elif (top1 >= 0.88 and gap >= 0.012) or (
        top1 >= 0.90 and gap >= 0.008 and z_score is not None and z_score >= 3.0
    ):
        level = "MEDIUM"
        label = "MEDIUM CONFIDENCE"
        tip = "Plausible match — verify peak alignment in PeakFinder and debug_top1_match.png."
    else:
        level = "LOW"
        label = "LOW / AMBIGUOUS"
        tip = (
            "Skyline may be non-unique, occluded, or outside the search area — "
            "try manual trace, cloud-masking (N), or a narrower region."
        )

    return {
        "level": level,
        "label": label,
        "top1": top1,
        "gap": gap,
        "z_score": z_score,
        "tip": tip,
    }


def save_match_plot(
    out_path: Path,
    match: dict,
    skyline: np.ndarray,
    aspect_ratio: float,
    dem_horizon_row: np.ndarray,
    azi_step: float,
) -> None:
    """
    Render an OpenCV comparison chart overlaying the reprojected & roll-corrected
    red photo skyline on top of the blue DEM horizon elevation profile (in degrees).
    """
    n_azi = len(dem_horizon_row)
    start = match["start_idx"]
    n_bins = match["n_bins"]
    fov = match["fov"]
    roll = float(match.get("roll", 0.0))
    pitch = float(match.get("pitch", 0.0))

    idxs = (start + np.arange(n_bins)) % n_azi
    dem_seg = dem_horizon_row[idxs].astype(np.float64)
    dem_relief = float(np.max(dem_seg) - np.min(dem_seg))

    _, q_deg = reproject_skyline_cylindrical(
        skyline, fov, aspect_ratio, n_bins, roll_deg=roll, pitch_deg=pitch
    )
    q = q_deg.astype(np.float64)
    q_fin = np.isfinite(q)
    pitch_offset = float(np.mean(dem_seg[q_fin]) - np.mean(q[q_fin])) if np.any(q_fin) else 0.0
    sky_fitted = q + pitch_offset

    img_w, img_h = 1400, 680
    ml, mr, mt, mb = 85, 45, 95, 75
    plot_w = img_w - ml - mr
    plot_h = img_h - mt - mb

    # Dark slate palette matching the web UI (BGR tuples for OpenCV)
    bg_outer = (23, 17, 13)      # #0d1117
    bg_plot = (32, 25, 20)       # #141920
    grid_minor = (54, 44, 38)    # #262c36
    grid_center = (82, 68, 56)   # #384452
    border_col = (68, 58, 49)    # #313a44
    text_main = (243, 237, 230)  # #e6edf3
    text_muted = (176, 165, 155) # #9ba5b0
    col_dem = (248, 189, 56)     # #38bdf8 (cyan-blue)
    col_sky = (73, 81, 248)      # #f85149 (coral-red)

    canvas = np.empty((img_h, img_w, 3), dtype=np.uint8)
    canvas[:, :] = bg_outer
    cv2.rectangle(canvas, (ml, mt), (ml + plot_w, mt + plot_h), bg_plot, -1)

    all_vals = [dem_seg]
    if np.any(q_fin):
        all_vals.append(sky_fitted[q_fin])

    y_min_val = float(min(np.min(v) for v in all_vals))
    y_max_val = float(max(np.max(v) for v in all_vals))
    y_span = max(1.0, y_max_val - y_min_val)
    y_lo = y_min_val - 0.12 * y_span
    y_hi = y_max_val + 0.12 * y_span

    def to_px(bin_i: np.ndarray, val: np.ndarray) -> np.ndarray:
        xs = ml + (bin_i / max(1, n_bins - 1)) * plot_w
        ys = mt + (1.0 - (val - y_lo) / (y_hi - y_lo)) * plot_h
        return np.stack([np.round(xs), np.round(ys)], axis=1).astype(np.int32).reshape(-1, 1, 2)

    font = cv2.FONT_HERSHEY_SIMPLEX

    for t in range(7):
        frac = t / 6.0
        y_val = y_lo + frac * (y_hi - y_lo)
        py = int(round(mt + (1.0 - frac) * plot_h))
        cv2.line(canvas, (ml, py), (ml + plot_w, py), grid_minor, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{y_val:+.1f} deg", (8, py + 5), font, 0.48, text_muted, 1, cv2.LINE_AA)

    az_start = start * azi_step
    for t in range(7):
        frac = t / 6.0
        az_val = (az_start + frac * (n_bins - 1) * azi_step) % 360.0
        px = int(round(ml + frac * plot_w))
        color_grid = grid_center if t == 3 else grid_minor
        cv2.line(canvas, (px, mt), (px, mt + plot_h), color_grid, 1, cv2.LINE_AA)
        label = f"{az_val:.1f} deg"
        (tw, _), _ = cv2.getTextSize(label, font, 0.48, 1)
        cv2.putText(canvas, label, (px - tw // 2, mt + plot_h + 26), font, 0.48, text_muted, 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (ml, mt), (ml + plot_w, mt + plot_h), border_col, 1)

    bins_arr = np.arange(n_bins, dtype=np.float64)

    pts_dem = to_px(bins_arr, dem_seg)
    cv2.polylines(canvas, [pts_dem], False, col_dem, 3, cv2.LINE_AA)
    if np.any(q_fin):
        padded = np.concatenate(([False], q_fin, [False]))
        diff = np.diff(padded.astype(np.int8))
        for s_i, e_i in zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1) - 1):
            if e_i - s_i >= 1:
                pts_sky = to_px(bins_arr[s_i : e_i + 1], sky_fitted[s_i : e_i + 1])
                cv2.polylines(canvas, [pts_sky], False, col_sky, 2, cv2.LINE_AA)

    roll_note = f" | Roll {roll:+.1f} deg" if abs(roll) > 1e-6 else ""
    title = (
        f"Top 1 Match | Score = {match['score']:.4f} | "
        f"Lat {match['lat']:.5f}, Lon {match['lon']:.5f} ({match['elevation']:.0f} m) | "
        f"Azi {match['azi']:.1f} deg | FOV {match['fov']:.0f} deg{roll_note} | Relief {dem_relief:.1f} deg"
    )
    cv2.putText(canvas, title, (ml, 36), font, 0.58, text_main, 2, cv2.LINE_AA)

    ly = 68
    cv2.line(canvas, (ml, ly), (ml + 35, ly), col_dem, 3, cv2.LINE_AA)
    cv2.putText(canvas, "DEM horizon (cyan)", (ml + 44, ly + 5), font, 0.50, text_muted, 1, cv2.LINE_AA)
    lx2 = ml + 235
    cv2.line(canvas, (lx2, ly), (lx2 + 35, ly), col_sky, 2, cv2.LINE_AA)
    cv2.putText(canvas, "Photo skyline (red, cylindrical)", (lx2 + 44, ly + 5), font, 0.50, text_muted, 1, cv2.LINE_AA)

    cv2.putText(
        canvas,
        "Viewing Direction / Azimuth (degrees)",
        (ml + plot_w // 2 - 155, img_h - 16),
        font,
        0.54,
        text_muted,
        1,
        cv2.LINE_AA,
    )

    if not cv2.imwrite(str(out_path), canvas):
        raise RuntimeError(f"Could not save comparison plot: {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 3: Match a 1D skyline against a DEM horizon index using Numba "
            "cylindrical reprojection, optional roll, and elevation + linear-detrended + "
            "1st-derivative NCC."
        )
    )
    parser.add_argument(
        "--skyline",
        type=str,
        default="skyline.npy",
        help="Path to 1D skyline (default: skyline.npy).",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Optional path to per-column weights (`skyline_weights.npy`; auto-detected next to --skyline, or 'none' to disable).",
    )
    parser.add_argument(
        "--haze",
        type=str,
        default=None,
        help="Optional path to 1D atmospheric haze index (`skyline_haze.npy`; auto-detected next to --skyline, or 'none' to disable).",
    )
    parser.add_argument(
        "--ridges",
        type=str,
        default=None,
        help="Optional path to multi-layer ridges.json bundle (auto-detected next to --skyline).",
    )
    parser.add_argument(
        "--no-haze-3d",
        action="store_true",
        help="Disable 3D atmospheric haze and multi-layer sub-ridge matching (pure 2D horizon mode).",
    )
    parser.add_argument(
        "--trace-mode",
        choices=["auto", "manual"],
        default=None,
        help="Skyline precision mode (default: read from ridges.json or 'auto'). 'manual' boosts fine local detail matching.",
    )
    parser.add_argument(
        "--sub-ridge-weight",
        type=float,
        default=None,
        help="Blend weight for multi-layer DEM sub-ridge matching in [0, 0.35] (default: auto-scaled by reliability/trace mode).",
    )
    parser.add_argument("--index", type=str, default="dem_index.npz", help="Path to DEM index (default: dem_index.npz).")
    parser.add_argument("--top", type=int, default=5, help="Number of top matches to display (default: 5).")
    parser.add_argument(
        "--fovs",
        type=str,
        default="45,50,55,60,65,70,75",
        help="Comma-separated horizontal FOVs in degrees (default: 45,50,55,60,65,70,75).",
    )
    parser.add_argument(
        "--rolls",
        type=str,
        default="0",
        help="Comma-separated camera roll angles in degrees to test (default: 0; e.g. --rolls=-3,-1.5,0,1.5,3).",
    )
    parser.add_argument("--azi-min", type=float, default=0.0, help="Min compass azimuth in degrees (default: 0).")
    parser.add_argument("--azi-max", type=float, default=360.0, help="Max compass azimuth in degrees (default: 360).")
    parser.add_argument("--min-dist-km", type=float, default=2.0, help="Min separation km between Top N (default: 2.0).")
    parser.add_argument("--min-relief", type=float, default=1.5, help="Min elevation span deg in FOV (default: 1.5).")
    parser.add_argument(
        "--detrend-weight",
        type=float,
        default=0.30,
        help="Weight of linear-detrended residual NCC in [0, 1] (default: 0.30 -> 0.48*hNCC + 0.30*detrend + 0.22*dNCC).",
    )
    parser.add_argument(
        "--deriv-weight",
        type=float,
        default=0.22,
        help="Weight of smoothed 1st-derivative NCC in [0, 1] (default: 0.22).",
    )
    parser.add_argument(
        "--haze-weight",
        type=float,
        default=0.055,
        help="Max adaptive weight of Koschmieder haze-to-distance NCC when haze_gate=1.0 (default: 0.055; 0 disables).",
    )
    parser.add_argument(
        "--fov-dof-weight",
        type=float,
        default=1.6,
        help="Statistical degrees-of-freedom shrinkage for narrow FOVs below the aspect-equivalent standard lens HFOV when wider FOVs are also searched (default: 1.6; 0 disables).",
    )
    parser.add_argument(
        "--roll-penalty",
        type=float,
        default=0.0012,
        help="Quadratic camera-roll prior penalty per deg^2 (scaled for narrow telephoto FOVs) to prevent ±3 deg slope cheating (default: 0.0012; 0 disables).",
    )
    parser.add_argument(
        "--pitch-deadzone",
        type=float,
        default=22.0,
        help="Camera pitch deadzone in degrees before applying pitch plausibility penalty (default: 22.0).",
    )
    parser.add_argument(
        "--pitch-penalty",
        type=float,
        default=0.012,
        help="Penalty per degree above --pitch-deadzone, capped at 0.15 (default: 0.012; 0 disables).",
    )
    parser.add_argument("--aspect", type=float, default=1.5, help="Photo aspect ratio W/H (default: 1.5).")
    parser.add_argument(
        "--amp-weight",
        type=float,
        default=0.65,
        help="Penalty weight for vertical amplitude mismatch outside 0.85x..1.18x (default: 0.65; 0 disables).",
    )
    parser.add_argument(
        "--plot",
        nargs="?",
        const="debug_top1_match.png",
        default=None,
        metavar="FILE",
        help="Save a visual overlay of the Top 1 match (default when flag set: debug_top1_match.png).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    t_total = time.perf_counter()

    sky_path = Path(args.skyline)
    idx_path = Path(args.index)

    if not sky_path.is_file():
        print(f"Error: skyline file not found: {sky_path}", file=sys.stderr)
        return 1
    if not idx_path.is_file():
        print(f"Error: DEM index file not found: {idx_path}", file=sys.stderr)
        return 1
    if (
        args.top < 1
        or args.min_relief < 0.0
        or not (0.0 <= args.deriv_weight <= 1.0)
        or not (0.0 <= args.detrend_weight <= 1.0)
        or (args.deriv_weight + args.detrend_weight) > 1.0 + 1e-6
        or args.aspect <= 0.1
    ):
        print("Error: invalid numeric CLI parameters.", file=sys.stderr)
        return 1

    try:
        fovs = parse_float_list(args.fovs, "FOV", 1.1, 169.9)
        rolls = parse_float_list(args.rolls, "roll", -15.0, 15.0)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    skyline = np.load(str(sky_path)).astype(np.float32)
    sky_fin = np.isfinite(skyline)
    if skyline.ndim != 1 or int(np.sum(sky_fin)) < 8:
        print(f"Error: invalid 1D skyline in {sky_path} (shape={skyline.shape}).", file=sys.stderr)
        return 1
    if float(np.std(skyline[sky_fin])) <= 1e-7:
        print("Error: skyline is completely flat (no ridge variation to match).", file=sys.stderr)
        return 1

    # Optional per-column confidence weights (`skyline_weights.npy`)
    sky_weights: np.ndarray | None = None
    if args.weights is None:
        auto_w = sky_path.with_name(f"{sky_path.stem}_weights.npy")
        w_candidate = auto_w if auto_w.is_file() else None
    elif args.weights.strip().lower() == "none":
        w_candidate = None
    else:
        w_candidate = Path(args.weights)
    if w_candidate is not None and w_candidate.is_file():
        loaded_w = np.load(str(w_candidate)).astype(np.float32)
        if loaded_w.shape == skyline.shape:
            sky_weights = np.clip(np.nan_to_num(loaded_w, nan=0.0), 0.0, 1.0)

    # Optional 1D atmospheric haze index (`skyline_haze.npy`)
    sky_haze: np.ndarray | None = None
    if not args.no_haze_3d:
        if args.haze is None:
            auto_hz = sky_path.with_name(f"{sky_path.stem}_haze.npy")
            hz_candidate = auto_hz if auto_hz.is_file() else None
        elif args.haze.strip().lower() == "none":
            hz_candidate = None
        else:
            hz_candidate = Path(args.haze)
        if hz_candidate is not None and hz_candidate.is_file():
            loaded_hz = np.load(str(hz_candidate)).astype(np.float32)
            if loaded_hz.shape == skyline.shape:
                sky_haze = loaded_hz

    ridges_path = Path(args.ridges) if args.ridges else sky_path.with_name("ridges.json")
    ridges_bundle = load_ridges_bundle_for_search(ridges_path if ridges_path.is_file() else None)
    trace_mode = args.trace_mode or (ridges_bundle["trace_mode"] if ridges_bundle else "auto")
    sub_layers = [] if args.no_haze_3d else (ridges_bundle["sub_layers"] if ridges_bundle else [])
    if args.sub_ridge_weight is not None:
        eff_sub_w = 0.0 if args.no_haze_3d else float(np.clip(args.sub_ridge_weight, 0.0, 0.35))
    elif not sub_layers or args.no_haze_3d:
        eff_sub_w = 0.0
    elif trace_mode == "manual":
        eff_sub_w = 0.14
    else:
        max_sub_conf = max((float(L.get("confidence", 0.5)) for L in sub_layers), default=0.5)
        tot_cov = sum(float(L.get("coverage_pct", 20.0)) for L in sub_layers) / 100.0
        cov_scale = max(0.80, min(1.0, tot_cov / 0.25))
        base_w = 0.070 if max_sub_conf >= 0.65 else 0.045
        eff_sub_w = round(base_w * cov_scale, 4)

    data = np.load(str(idx_path))
    lats = data["lats"].astype(np.float64)
    lons = data["lons"].astype(np.float64)
    elevations = data["elevations"].astype(np.float32)
    horizons = np.ascontiguousarray(data["horizons"].astype(np.float32))
    sub_elevs = data["sub_elevs"] if "sub_elevs" in data else None
    sub_dists = data["sub_dists"] if "sub_dists" in data else None

    raw_dem_dists = (
        data["horizon_dists"]
        if ("horizon_dists" in data and data["horizon_dists"].shape == horizons.shape)
        else None
    )
    has_dem_dists = (
        not args.no_haze_3d
        and raw_dem_dists is not None
        and args.haze_weight > 0.0
    )
    if has_dem_dists and sky_haze is not None:
        # `horizon_dists` is stored as uint16 in 10m increments -> km = dists * 0.01
        # Koschmieder atmospheric veil: 1 - exp(-dist_km / 22.0) (5km->0.20, 20km->0.60, 40km->0.84)
        dists_km = raw_dem_dists.astype(np.float32) * 0.01
        haze_phys = np.ascontiguousarray((1.0 - np.exp(-dists_km / 22.0)).astype(np.float32))
    else:
        haze_phys = np.empty((1, 1), dtype=np.float32)

    n_obs, n_azi = horizons.shape
    azi_step = 360.0 / float(n_azi)

    # Compute a representative haze gate for CLI summary logging.
    rep_haze_gate = 0.0
    if sky_haze is not None and haze_phys.shape == horizons.shape:
        w_rep = sky_weights if sky_weights is not None else np.where(sky_fin, 1.0, 0.0).astype(np.float32)
        w_rep_sum = float(np.sum(w_rep))
        if w_rep_sum > 1e-12:
            _, _, rep_haze_gate = compute_haze_query_and_gate(sky_haze, (w_rep / w_rep_sum).astype(np.float32))

    print(f"Skyline    : {sky_path} ({len(skyline)} columns, aspect={args.aspect:.2f})")
    print(
        f"DEM index  : {idx_path} ({n_obs} grid points x {n_azi} azimuths, "
        f"step {azi_step:.2f} deg, {get_num_threads()} threads)"
    )
    w_tag = "weighted" if sky_weights is not None else "uniform"
    hz_tag = (
        f"haze_gate={rep_haze_gate:.2f} (w={args.haze_weight * rep_haze_gate:.3f}, Koschmieder)"
        if (sky_haze is not None and haze_phys.shape == horizons.shape)
        else "haze=off"
    )
    print(
        f"Filters    : FOVs={','.join(f'{f:g}°' for f in fovs)} | "
        f"rolls={','.join(f'{r:g}°' for r in rolls)} | "
        f"azimuth={args.azi_min:g}°..{args.azi_max:g}° | "
        f"min-dist={args.min_dist_km:g} km | min-relief={args.min_relief:g}° | "
        f"detrend={args.detrend_weight:g} | deriv={args.deriv_weight:g} | "
        f"weights={w_tag} | {hz_tag} | pitch_dz={args.pitch_deadzone:g}°"
    )

    t_search = time.perf_counter()
    batch = prepare_query_batch(
        skyline=skyline,
        sky_weights=sky_weights,
        sky_haze=sky_haze,
        fovs=fovs,
        rolls=rolls,
        aspect_ratio=args.aspect,
        n_azi=n_azi,
        azi_min=args.azi_min,
        azi_max=args.azi_max,
        haze_weight=0.0 if args.no_haze_3d else args.haze_weight,
        fov_dof_weight=args.fov_dof_weight,
        roll_penalty=args.roll_penalty,
        has_dem_haze=(haze_phys.shape == horizons.shape),
        trace_mode=trace_mode,
        sub_layers=sub_layers,
    )
    if batch is None:
        print("Error: no azimuth bins fall within --azi-min .. --azi-max.", file=sys.stderr)
        return 1

    results, _ = search_index_arrays(
        lats=lats,
        lons=lons,
        elevations=elevations,
        horizons_in=horizons,
        horizon_dists=raw_dem_dists,
        batch=batch,
        top_k=args.top,
        min_dist_km=args.min_dist_km,
        min_relief=args.min_relief,
        detrend_weight=args.detrend_weight,
        deriv_weight=args.deriv_weight,
        amp_weight=args.amp_weight,
        pitch_deadzone=args.pitch_deadzone,
        pitch_penalty=args.pitch_penalty,
        use_haze=(not args.no_haze_3d and has_dem_dists and sky_haze is not None),
        sub_elevs=sub_elevs,
        sub_dists=sub_dists,
        sub_ridge_weight=eff_sub_w,
    )
    search_s = time.perf_counter() - t_search

    if not results:
        print(
            f"No matches found meeting the minimum terrain relief threshold ({args.min_relief:g}°)."
        )
        return 0

    conf = compute_confidence([m["score"] for m in results])
    z_str = f", Z={conf['z_score']:.2f}" if conf["z_score"] is not None else ""
    print(f"Search time: {search_s:.2f}s | total {time.perf_counter() - t_total:.2f}s")
    print(f"Confidence : {conf['label']} (top1={conf['top1']:.4f}, gap={conf['gap']:.4f}{z_str})\n")
    print(f"=== TOP {len(results)} MATCHES ===")
    for rank, m in enumerate(results, start=1):
        url = (
            f"https://www.peakfinder.com/?lat={m['lat']:.5f}&lng={m['lon']:.5f}"
            f"&azi={m['azi']:.1f}&fov={m['fov']:g}"
        )
        roll_str = f" | Roll: {m['roll']:+.1f}°" if abs(m["roll"]) > 1e-6 else ""
        print(
            f"#{rank}  NCC: {m['score']:.4f} | "
            f"Lat: {m['lat']:.5f}, Lon: {m['lon']:.5f} ({m['elevation']:.0f} m) | "
            f"Azi: {m['azi']:5.1f}° | FOV: {m['fov']:4.1f}°{roll_str}"
        )
        print(f"    PeakFinder: {url}")

    if len(results) < args.top:
        print(
            f"\nNote: only {len(results)} location(s) satisfied the {args.min_dist_km:g} km "
            f"spacing and {args.min_relief:g}° relief thresholds."
        )

    if args.plot is not None:
        plot_path = Path(args.plot)
        top1 = results[0]
        save_match_plot(
            plot_path,
            top1,
            skyline,
            args.aspect,
            horizons[top1["grid_idx"]],
            azi_step,
        )
        print(f"\nComparison plot saved: {plot_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
