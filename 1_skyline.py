#!/usr/bin/env python3
"""
Stage 1: Classical 1D mountain skyline extraction from a 2D photo (no AI).

Detects the mountain-sky boundary using classical OpenCV, NumPy, and SciPy
(mild Dark-Channel dehazing, multi-cluster Lab sky modeling from the top
border, CLAHE gradient enhancement, and highest-transition Dynamic Programming).
Saves the normalized 1D horizon profile as `skyline.npy` (float32 in [0, 1],
0 = bottom, 1 = top; optional NaN gaps for clouds/obstacles) and a visual
check image `debug_skyline.png` with a thick red line on the detected ridge.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import median_filter

try:
    from PIL import ExifTags, Image as PILImage, ImageOps
except ImportError:
    ExifTags = None  # type: ignore[assignment]
    PILImage = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]

try:
    from exif_utils import load_image_bgr
except ImportError:
    def load_image_bgr(image_path: Path | str) -> np.ndarray | None:
        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img is not None and img.size > 0 and img.ndim == 3 and img.shape[2] == 3:
            return img
        if PILImage is None:
            return None
        try:
            with PILImage.open(image_path) as pil_img:
                if ImageOps is not None:
                    pil_img = ImageOps.exif_transpose(pil_img)
                rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
                if rgb.size == 0 or rgb.ndim != 3 or rgb.shape[2] != 3:
                    return None
                return np.ascontiguousarray(rgb[:, :, ::-1])
        except Exception:
            return None


def _exif_to_float(val: object) -> float | None:
    """Safely convert an EXIF tag value (int, float, IFDRational, or (num, den)) to float."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, tuple) and len(val) == 2:
        try:
            den = float(val[1])
            return float(val[0]) / den if den != 0.0 else None
        except (TypeError, ValueError):
            return None
    try:
        return float(val)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def extract_exif_fov(image_path: Path, width: int, height: int) -> dict | None:
    """
    Read EXIF focal length metadata via Pillow and compute the estimated
    horizontal FOV in degrees + a tight [hfov-5, hfov, hfov+5] FOV list (clamped
    to 15..100 deg). Returns None if no usable 35mm-equivalent focal length is found.
    """
    if PILImage is None or ExifTags is None:
        return None

    try:
        with PILImage.open(image_path) as pil_img:
            exif = pil_img.getexif()
            if not exif:
                return None

            tags: dict[int, object] = dict(exif.items())
            # Merge Exif SubIFD (0x8769) where FocalLengthIn35mmFilm normally lives.
            try:
                exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
                if exif_ifd:
                    tags.update(exif_ifd.items())
            except Exception:
                pass
    except Exception:
        return None

    f35 = _exif_to_float(tags.get(41989))  # FocalLengthIn35mmFilm (0xA405)
    if f35 is not None and not (5.0 <= f35 <= 2000.0):
        f35 = None

    if f35 is None:
        # Fallback: derive 35mm equivalent from FocalLength + FocalPlaneXResolution if present.
        focal = _exif_to_float(tags.get(37386))  # FocalLength (0x920A)
        fp_x = _exif_to_float(tags.get(41486))  # FocalPlaneXResolution (0xA20E)
        fp_unit = tags.get(41488)  # FocalPlaneResolutionUnit (0xA210)
        unit_mm_map = {2: 25.4, 3: 10.0, 4: 1.0, 5: 0.001}
        unit_mm = unit_mm_map.get(int(fp_unit)) if isinstance(fp_unit, (int, float)) else None
        if focal and fp_x and fp_x > 0 and unit_mm:
            px_long = max(_exif_to_float(tags.get(40962)) or 0.0, float(max(width, height)))
            sensor_long_mm = (px_long / fp_x) * unit_mm
            if 2.0 <= sensor_long_mm <= 65.0 and 1.0 <= focal <= 2000.0:
                calc_f35 = focal * (36.0 / sensor_long_mm)
                if 5.0 <= calc_f35 <= 2000.0:
                    f35 = calc_f35

    if f35 is None:
        return None

    # Full-frame 35mm sensor: 36mm horizontal for landscape, <=24mm for portrait.
    if width >= height:
        sensor_w_mm = 36.0
        orientation = "landscape"
    else:
        sensor_w_mm = min(24.0, 36.0 * (float(width) / float(max(1, height))))
        orientation = "portrait"

    hfov_deg = math.degrees(2.0 * math.atan(sensor_w_mm / (2.0 * f35)))
    center = int(round(hfov_deg))
    fov_list = sorted(
        {
            max(15, min(100, center - 5)),
            max(15, min(100, center)),
            max(15, min(100, center + 5)),
        }
    )

    make = str(tags.get(271, "")).strip()
    model = str(tags.get(272, "")).strip()
    camera = model if (model and make.lower() in model.lower()) else f"{make} {model}".strip()

    return {
        "f35_mm": float(f35),
        "hfov_deg": float(hfov_deg),
        "fovs": fov_list,
        "fovs_str": ",".join(str(v) for v in fov_list),
        "camera": camera,
        "orientation": orientation,
    }


def make_odd(value: int) -> int:
    if value <= 1:
        return 1
    return value if value % 2 == 1 else value + 1


def _guided_filter_gray(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Fast classical O(N) Guided Filter (He et al., 2010) using OpenCV box filters."""
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_i = cv2.boxFilter(guide, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, ksize)
    corr_i = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize)
    corr_ip = cv2.boxFilter(guide * src, cv2.CV_32F, ksize)

    var_i = np.maximum(corr_i - mean_i * mean_i, 0.0)
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
    return mean_a * guide + mean_b


def apply_mild_dehaze(bgr: np.ndarray, omega: float = 0.62, t_min: float = 0.30) -> np.ndarray:
    """
    Classical Dark-Channel Prior mild dehazing with edge-preserving Guided Filter
    refinement. Pulls hazy distant light-blue mountain ridges down in luminance
    and boosts their separation from clouds/sky while leaving bright clouds and
    sky essentially intact.
    """
    h, w = bgr.shape[:2]
    img_f = bgr.astype(np.float32) / 255.0

    # Estimate atmospheric light A from the brightest 15% pixels in the top 14% sky strip.
    top_h = max(6, int(round(h * 0.14)))
    top_strip = img_f[:top_h, :, :]
    lum_top = 0.114 * top_strip[:, :, 0] + 0.587 * top_strip[:, :, 1] + 0.299 * top_strip[:, :, 2]
    thresh_top = float(np.percentile(lum_top, 85.0))
    bright_mask = lum_top >= thresh_top
    if np.any(bright_mask):
        atm = np.median(top_strip[bright_mask], axis=0).astype(np.float32)
    else:
        atm = np.array([0.85, 0.85, 0.85], dtype=np.float32)
    atm = np.clip(atm, 0.55, 1.0)

    # Dark channel on atmospherically normalized image.
    norm_img = img_f / atm[np.newaxis, np.newaxis, :]
    min_ch = np.min(norm_img, axis=2)
    patch = make_odd(max(5, int(round(min(h, w) * 0.012))))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    dark = cv2.erode(min_ch, kernel)

    t_raw = np.clip(1.0 - omega * dark, t_min, 1.0)
    guide = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gf_radius = max(8, int(round(min(h, w) * 0.025)))
    t_refined = _guided_filter_gray(guide, t_raw, radius=gf_radius, eps=1e-3)
    t_refined = np.clip(t_refined, t_min, 1.0)

    dehazed = (img_f - atm[np.newaxis, np.newaxis, :]) / t_refined[:, :, np.newaxis] + atm[
        np.newaxis, np.newaxis, :
    ]
    return np.clip(dehazed * 255.0, 0.0, 255.0).astype(np.uint8)


def compute_sky_channel(bgr: np.ndarray, channel: str) -> np.ndarray:
    """Compute a 2D float32 feature image [0..255] separating sky from terrain."""
    if channel == "blue":
        return bgr[:, :, 0].astype(np.float32)
    if channel == "gray":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if channel == "lab_l":
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        return lab[:, :, 0].astype(np.float32)

    # 'auto': blue channel penalized by warm/green terrain excess; falls back to
    # luminance L for warm red/orange sunset skies.
    h = bgr.shape[0]
    top_rows = max(3, int(round(h * 0.05)))
    b_ch = bgr[:, :, 0].astype(np.float32)
    g_ch = bgr[:, :, 1].astype(np.float32)
    r_ch = bgr[:, :, 2].astype(np.float32)

    if float(np.median(r_ch[:top_rows, :] - b_ch[:top_rows, :])) >= 15.0:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)

    warm_excess = np.maximum(0.0, 0.5 * (r_ch + g_ch) - b_ch)
    return np.clip(b_ch - 0.65 * warm_excess, 0.0, 255.0)


def compute_edge_map(
    bgr: np.ndarray,
    sky_feat: np.ndarray,
    canny_high: float | None = None,
    dehazed_bgr: np.ndarray | None = None,
) -> np.ndarray:
    """
    Compute a normalized edge map [0, 1] targeting sky-to-mountain transitions.
    Combines CLAHE-enhanced dehazed luminance, blue-warm contrast, and Lab color
    gradients so faint hazy or cloudy mountain ridges pop cleanly.
    """
    src_bgr = dehazed_bgr if dehazed_bgr is not None else bgr
    feat_u8 = np.clip(sky_feat, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
    feat_clahe = clahe.apply(feat_u8).astype(np.float32)

    # Vertical Sobel on CLAHE-enhanced sky channel: negative = bright sky above -> darker ridge below.
    gy_feat = cv2.Sobel(feat_clahe, cv2.CV_32F, 0, 1, ksize=3)
    downward_feat = np.maximum(-gy_feat, 0.0)

    # Dehazed Lab luminance + chroma vertical gradient (separates hazy ridges from clouds).
    lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB)
    lab_l_clahe = clahe.apply(lab[:, :, 0]).astype(np.float32)
    gy_l = cv2.Sobel(lab_l_clahe, cv2.CV_32F, 0, 1, ksize=3)
    downward_l = np.maximum(-gy_l, 0.0)
    gy_a = cv2.Sobel(lab[:, :, 1].astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    gy_b = cv2.Sobel(lab[:, :, 2].astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    color_grad = np.sqrt(gy_l * gy_l + 1.35 * (gy_a * gy_a + gy_b * gy_b))

    # Canny edge detection on CLAHE-enhanced dehazed luminance for crisp ridge snapping.
    l_u8 = np.clip(lab_l_clahe, 0, 255).astype(np.uint8)
    if canny_high is None:
        med = float(np.median(l_u8))
        high = max(28.0, min(210.0, 1.33 * med))
        low = max(8.0, 0.38 * high)
    else:
        high = float(np.clip(canny_high, 5.0, 255.0))
        low = max(2.0, 0.4 * high)

    canny = cv2.Canny(l_u8, low, high).astype(np.float32) / 255.0
    canny = cv2.GaussianBlur(canny, (3, 3), 0)

    def robust_norm(arr: np.ndarray) -> np.ndarray:
        p99 = float(np.percentile(arr, 99.0))
        if p99 <= 1e-6:
            return np.zeros_like(arr, dtype=np.float32)
        return np.clip(arr / p99, 0.0, 1.0)

    edge_score = (
        0.35 * robust_norm(downward_l)
        + 0.25 * robust_norm(downward_feat)
        + 0.25 * robust_norm(color_grad)
        + 0.15 * robust_norm(canny)
    )
    return np.clip(edge_score, 0.0, 1.0)


def auto_sky_threshold(feat_u8: np.ndarray) -> float:
    """
    Automatically determine a sky-vs-mountain threshold using Otsu with a
    secondary bright-layer Otsu check for hazy distant ridges.
    """
    h = feat_u8.shape[0]
    t1, _ = cv2.threshold(feat_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    used_t = float(t1)

    top_rows = max(3, int(round(h * 0.05)))
    top_p10 = float(np.percentile(feat_u8[:top_rows, :], 10.0))

    high_pixels = feat_u8[feat_u8 >= int(t1)]
    if high_pixels.size > 0:
        t2, _ = cv2.threshold(
            high_pixels.reshape(-1, 1),
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        t2_f = float(t2)
        mid_fraction = float(np.mean((feat_u8 >= t1) & (feat_u8 < t2)))
        if t2_f > used_t + 15.0 and t2_f < top_p10 - 5.0 and mid_fraction >= 0.04:
            used_t = t2_f

    return used_t


def compute_sky_probability_lab(
    bgr: np.ndarray,
    dehazed_bgr: np.ndarray,
    sky_feat: np.ndarray,
    threshold: float | None,
    return_cloud_mask: bool = False,
) -> tuple[np.ndarray, float] | tuple[np.ndarray, float, np.ndarray]:
    """
    Compute a smooth per-pixel sky probability map in [0, 1] using:
      - Multi-cluster CIE Lab modeling (cv2.kmeans, K=4) sampled from the top
        14% of the photo (capturing blue sky, bright clouds, and gray storm
        clouds simultaneously) and validated against the top 4% border.
      - Rayleigh/Mie horizon-brightening modeling so clear blue skies that
        brighten smoothly toward the horizon retain high sky probability.
      - Top-connected smooth, neutral (low-chroma, low-texture) gray/white
        cloud protection so overcast and wispy clouds connected to the top
        border always count as sky and receive zero ceiling penalty, while
        disconnected snowfields, glaciers, and hazy blue distant ridges stay
        classified as terrain.
      - Mild dehazed luminance consistency so hazy distant ridges sitting
        beneath bright clouds/sky drop cleanly in sky probability while smooth
        storm-cloud undersides remain high.
      - Warm/green terrain rejection computed on the original (non-dehazed)
        image so bluish atmospheric-light dehazing cannot tint neutral clouds
        yellow.
    Falls back cleanly to explicit threshold mode when `threshold` is set.
    """
    h, w = sky_feat.shape
    feat_u8 = np.clip(sky_feat, 0, 255).astype(np.uint8)
    used_threshold = (
        auto_sky_threshold(feat_u8)
        if threshold is None
        else float(np.clip(threshold, 0.0, 255.0))
    )

    if threshold is not None:
        # Respect explicit manual threshold directly.
        prob_manual = 0.5 * (1.0 + np.tanh((sky_feat - used_threshold) / 18.0))
        empty_cloud = np.zeros((h, w), dtype=np.bool_)
        if return_cloud_mask:
            return prob_manual.astype(np.float32), used_threshold, empty_cloud
        return prob_manual.astype(np.float32), used_threshold

    # Blend original Lab (keeps storm-cloud undersides close to sky) with mildly
    # dehazed Lab (pulls hazy distant mountains further away from sky).
    lab_orig = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_dh = cv2.cvtColor(dehazed_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab = 0.55 * lab_orig + 0.45 * lab_dh

    top_h = max(8, int(round(h * 0.14)))
    anchor_h = max(4, int(round(h * 0.04)))

    # Subsample top 14% deterministically for fast, repeatable K-means clustering.
    top_lab = lab[:top_h, :, :]
    step_y = max(1, top_h // 40)
    step_x = max(1, w // 160)
    samples = top_lab[::step_y, ::step_x, :].reshape(-1, 3).astype(np.float32)

    k_clusters = min(4, max(1, len(samples) // 25))
    if k_clusters >= 2:
        cv2.setRNGSeed(42)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
        _, _, centers = cv2.kmeans(
            samples, k_clusters, None, criteria, 3, cv2.KMEANS_PP_CENTERS
        )
    else:
        centers = np.median(samples, axis=0, keepdims=True).astype(np.float32)
        k_clusters = 1

    # Validate clusters against the top 4% border so tall peaks poking into rows 5..14%
    # cannot contaminate the sky model.
    anchor_flat = lab[:anchor_h, :, :].reshape(-1, 3)
    d_anchor = np.linalg.norm(
        anchor_flat[:, np.newaxis, :] - centers[np.newaxis, :, :], axis=2
    )
    anchor_nearest = np.argmin(d_anchor, axis=1)
    anchor_fracs = np.bincount(anchor_nearest, minlength=k_clusters).astype(np.float32) / float(
        max(1, len(anchor_nearest))
    )

    present_mask = anchor_fracs >= 0.04
    if not np.any(present_mask):
        present_mask[int(np.argmax(centers[:, 0]))] = True
    max_sky_l = float(np.max(centers[present_mask, 0]))

    kept_indices: list[int] = []
    for c_idx in range(k_clusters):
        c_l = float(centers[c_idx, 0])
        if anchor_fracs[c_idx] >= 0.04 and c_l >= max(55.0, max_sky_l - 105.0):
            kept_indices.append(c_idx)
    if kept_indices:
        base_centers = centers[kept_indices]
        for c_idx in range(k_clusters):
            if c_idx in kept_indices:
                continue
            min_cd = float(np.min(np.linalg.norm(base_centers - centers[c_idx], axis=1)))
            if min_cd <= 26.0 and float(centers[c_idx, 0]) >= max(55.0, max_sky_l - 105.0):
                kept_indices.append(c_idx)
    else:
        kept_indices = [int(np.argmax(centers[:, 0]))]

    sky_centers = centers[kept_indices]  # (K_s, 3)
    n_sky = len(sky_centers)

    top_d = np.linalg.norm(
        top_lab[:, :, np.newaxis, :] - sky_centers[np.newaxis, np.newaxis, :, :], axis=3
    )
    top_assign = np.argmin(top_d, axis=2)  # (top_h, W)
    sigma_x = max(12.0, w / 4.5)
    ksize_x = make_odd(int(round(sigma_x * 4.0)) + 1)

    L = lab[:, :, 0]
    A_ch = lab[:, :, 1]
    B_ch = lab[:, :, 2]

    L_orig = lab_orig[:, :, 0]
    A_orig = lab_orig[:, :, 1]
    B_orig = lab_orig[:, :, 2]
    top_lab_orig = lab_orig[:top_h, :, :]

    # Local grayscale texture (9x9 std) to separate smooth sky/clouds from rocky/snowy slopes.
    gray_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    loc_mean = cv2.boxFilter(gray_u8, cv2.CV_32F, (9, 9))
    loc_sq = cv2.boxFilter(gray_u8 * gray_u8, cv2.CV_32F, (9, 9))
    loc_std = np.sqrt(np.maximum(loc_sq - loc_mean * loc_mean, 0.0))

    # Running column-wise upper sky luminance (original) to verify Rayleigh horizon brightening
    # (clear sky brightens downward toward the horizon, whereas distant mountains darken).
    l_orig_smooth = cv2.GaussianBlur(L_orig, (make_odd(max(9, w // 30)), 7), 0)
    l_orig_above_max = np.maximum.accumulate(l_orig_smooth, axis=0)
    not_darkening = np.clip(1.0 - np.maximum(0.0, (l_orig_above_max - L_orig) - 6.0) / 14.0, 0.0, 1.0)
    ray_smooth_ok = np.clip(1.0 - np.maximum(0.0, loc_std - 6.0) / 8.0, 0.0, 1.0)
    ray_cool_ok = np.clip(1.0 - np.maximum(0.0, B_orig - 133.0) / 8.0, 0.0, 1.0)

    best_prob = np.zeros((h, w), dtype=np.float32)
    for k_i in range(n_sky):
        c_l = float(sky_centers[k_i, 0])
        c_a = float(sky_centers[k_i, 1])
        c_b = float(sky_centers[k_i, 2])

        c_mask = top_assign == k_i
        if int(np.sum(c_mask)) >= 12:
            c_dists = top_d[:, :, k_i][c_mask]
            c_spread = float(np.percentile(c_dists, 75.0))
            c_lo = float(np.median(top_lab_orig[:, :, 0][c_mask]))
            c_ao = float(np.median(top_lab_orig[:, :, 1][c_mask]))
            c_bo = float(np.median(top_lab_orig[:, :, 2][c_mask]))
        else:
            c_spread = 15.0
            c_lo, c_ao, c_bo = c_l, c_a, c_b
        sigma_c = float(np.clip(1.75 * max(c_spread, 9.0), 18.0, 34.0))

        col_frac = np.mean(c_mask.astype(np.float32), axis=0)
        col_presence = cv2.GaussianBlur(
            col_frac[np.newaxis, :], (ksize_x, 1), sigma_x
        )[0]
        # Mild horizontal weighting [0.72, 1.0] favors sky clusters seen above each column.
        horiz_w = np.clip(0.72 + 0.28 * np.minimum(1.0, col_presence / 0.12), 0.72, 1.0)

        dl_dark = np.maximum(0.0, c_l - L)
        dl_bright = np.maximum(0.0, L - c_l)
        da = A_ch - c_a
        db = B_ch - c_b
        dist_eff = np.sqrt(
            (1.15 * dl_dark) ** 2
            + (0.45 * dl_bright) ** 2
            + (1.20 * da) ** 2
            + (1.20 * db) ** 2
        )
        prob_k = np.exp(-0.5 * (dist_eff / sigma_c) ** 2) * horiz_w[np.newaxis, :]
        best_prob = np.maximum(best_prob, prob_k.astype(np.float32))

        # Rayleigh/Mie clear-sky horizon brightening: pixels brighter than this zenith
        # cluster whose chroma shifts smoothly toward neutral white (255, 128, 128)
        # without darkening below upper-column sky stay confidently classified as sky.
        if c_bo < 126.0:
            dl_b_o = np.maximum(0.0, L_orig - c_lo)
            t_ray = np.clip(dl_b_o / max(22.0, 255.0 - c_lo), 0.0, 1.0)
            ray_a = c_ao + t_ray * (128.0 - c_ao)
            ray_b = c_bo + t_ray * (128.0 - c_bo)
            dist_ray = np.hypot(1.20 * (A_orig - ray_a), 1.20 * (B_orig - ray_b))
            bright_gate = np.clip((L_orig - (c_lo - 4.0)) / 10.0, 0.0, 1.0)
            prob_ray = (
                np.exp(-0.5 * (dist_ray / max(sigma_c, 16.0)) ** 2)
                * bright_gate
                * not_darkening
                * ray_smooth_ok
                * ray_cool_ok
                * horiz_w[np.newaxis, :]
            )
            best_prob = np.maximum(best_prob, (0.94 * prob_ray).astype(np.float32))

    # Rayleigh/Mie horizon-sky luminance cue: clear sky brightens toward the horizon,
    # whereas hazy distant mountains drop sharply darker in dehazed luminance than
    # the horizontally smoothed horizon sky/clouds directly above them.
    l_dh = lab_dh[:, :, 0]
    kx_sky = make_odd(max(15, int(round(w / 10.0))))
    l_dh_horiz = cv2.GaussianBlur(l_dh, (kx_sky, 9), max(8.0, w / 20.0))
    l_dh_capped = np.minimum(l_dh_horiz, 215.0)
    l_above_max = np.maximum.accumulate(l_dh_capped, axis=0)
    drop_vs_above = np.maximum(0.0, l_above_max - l_dh)
    # Dampen pixels that drop >58 units below the smoothed upper sky/cloud ceiling:
    # keeps blue sky and storm-cloud bellies (~0-56) intact while cleanly separating
    # hazy distant light-blue mountains (~80-110) from zenith blue sky.
    haze_ridge_damp = np.clip(1.0 - np.maximum(0.0, drop_vs_above - 58.0) / 32.0, 0.08, 1.0)
    best_prob = best_prob * haze_ridge_damp.astype(np.float32)

    # Penalize obvious green/warm terrain pixels (grass, trees, sunlit rock) using
    # the ORIGINAL image colors (never dehazed_bgr, where bluish atmospheric light
    # can introduce a false warm/yellow cast onto neutral gray/white clouds).
    top6_h = max(4, int(round(h * 0.06)))
    b_o = bgr[:, :, 0].astype(np.float32)
    g_o = bgr[:, :, 1].astype(np.float32)
    r_o = bgr[:, :, 2].astype(np.float32)
    is_sunset = float(np.median(r_o[:top6_h, :] - b_o[:top6_h, :])) >= 15.0
    if not is_sunset:
        green_warm_excess = np.maximum(g_o - b_o - 4.0, 0.5 * (r_o + g_o) - b_o - 6.0)
        terrain_damp = np.exp(-np.maximum(0.0, green_warm_excess) / 14.0).astype(np.float32)
        best_prob = best_prob * terrain_damp
    else:
        green_warm_excess = np.zeros((h, w), dtype=np.float32)

    # Top-connected smooth, neutral (low-chroma, low-texture) gray/white cloud model:
    # captures sunlit cumulus, light-gray overcast, and wispy horizon clouds that are
    # physically connected to the top border, while excluding hazy blue distant peaks
    # (chroma ~23-35), warm rock, and disconnected snowfields/lakes below the ridge.
    sky_l_p25 = float(np.percentile(L_orig[:top_h, :], 25.0))
    pix_chroma = np.hypot(A_orig - 128.0, B_orig - 128.0)
    cloud_l_ok = np.clip((L_orig - max(105.0, sky_l_p25 - 45.0)) / 24.0, 0.0, 1.0)
    cloud_c_ok = np.clip(1.0 - np.maximum(0.0, pix_chroma - 12.0) / 8.0, 0.0, 1.0)
    cloud_cool_ok = np.clip(1.0 - np.maximum(0.0, B_orig - 134.0) / 8.0, 0.0, 1.0)
    cloud_smooth_ok = np.clip(1.0 - np.maximum(0.0, loc_std - 8.0) / 10.0, 0.0, 1.0)
    cloud_not_warm = np.clip(1.0 - np.maximum(0.0, green_warm_excess) / 6.0, 0.0, 1.0)
    raw_cloud_prob = (
        cloud_l_ok * cloud_c_ok * cloud_cool_ok * cloud_smooth_ok * cloud_not_warm
    ).astype(np.float32)

    # Verify connectivity to the top border through either sky or neutral smooth clouds.
    sky_or_cloud_u8 = ((best_prob >= 0.45) | (raw_cloud_prob >= 0.40)).astype(np.uint8)
    _, cc_labels = cv2.connectedComponents(sky_or_cloud_u8, connectivity=8)
    top_cc = np.unique(cc_labels[:anchor_h, :])
    top_cc = top_cc[top_cc > 0]
    if len(top_cc) > 0:
        top_connected = np.isin(cc_labels, top_cc)
    else:
        top_connected = np.zeros((h, w), dtype=np.bool_)

    top_cloud_mask = top_connected & (raw_cloud_prob >= 0.40)
    if np.any(top_cloud_mask):
        best_prob = np.where(
            top_cloud_mask,
            np.maximum(best_prob, 0.94 * raw_cloud_prob),
            best_prob,
        ).astype(np.float32)

    # Top-connected bright, smooth warm sunset/alpenglow clouds glowing brighter than
    # the upper 75th-percentile sky luminance (R > G > B, excluding green foliage, cool
    # snowy peaks, and sunlit limestone below zenith brightness).
    sky_l_p75 = float(np.percentile(L_orig[:top_h, :], 75.0))
    warm_l_floor = max(188.0, sky_l_p75 + 6.0)
    warm_l_ok = np.clip((L_orig - warm_l_floor) / 14.0, 0.0, 1.0)
    warm_b_ok = np.clip((B_orig - 134.0) / 6.0, 0.0, 1.0)
    warm_rb_ok = np.clip(((r_o - b_o) - 22.0) / 14.0, 0.0, 1.0)
    warm_rg_ok = np.clip(((r_o - g_o) - 4.0) / 8.0, 0.0, 1.0)
    warm_smooth_ok = np.clip((14.0 - loc_std) / 4.5, 0.0, 1.0)
    raw_warm_cloud = (warm_l_ok * warm_b_ok * warm_rb_ok * warm_rg_ok * warm_smooth_ok).astype(np.float32)

    if np.any(raw_warm_cloud >= 0.30):
        warm_bridge = (
            (L_orig >= max(182.0, sky_l_p75 + 2.0))
            & (loc_std <= 14.0)
            & (
                (best_prob >= 0.25)
                | (raw_warm_cloud >= 0.12)
                | ((B_orig >= 132.0) & ((r_o - b_o) >= 12.0) & ((r_o - g_o) >= 0.0))
            )
        )
        warm_conn_u8 = ((best_prob >= 0.45) | top_cloud_mask | (raw_warm_cloud >= 0.30) | warm_bridge).astype(np.uint8)
        _, w_cc = cv2.connectedComponents(warm_conn_u8, connectivity=8)
        w_top_cc = np.unique(w_cc[:anchor_h, :])
        w_top_cc = w_top_cc[w_top_cc > 0]
        if len(w_top_cc) > 0:
            warm_cloud_mask = np.isin(w_cc, w_top_cc) & (
                (raw_warm_cloud >= 0.30)
                | (warm_bridge & (B_orig >= 134.0) & ((r_o - b_o) >= 18.0) & (L_orig >= warm_l_floor))
            )
            if np.any(warm_cloud_mask):
                warm_boost = np.maximum(raw_warm_cloud, np.where(warm_cloud_mask, 0.85, 0.0)).astype(np.float32)
                best_prob = np.where(
                    warm_cloud_mask,
                    np.maximum(best_prob, 0.94 * warm_boost),
                    best_prob,
                ).astype(np.float32)
                top_cloud_mask = top_cloud_mask | warm_cloud_mask

    # Smooth gently to suppress JPEG/cloud micro-noise while keeping ridge edges crisp.
    sky_prob = cv2.GaussianBlur(best_prob, (5, 5), 0)
    sky_prob = np.clip(sky_prob, 0.0, 1.0).astype(np.float32)
    if return_cloud_mask:
        return sky_prob, used_threshold, top_cloud_mask
    return sky_prob, used_threshold


def dp_find_skyline(
    score_map: np.ndarray,
    y_min: int,
    y_max: int,
    max_step: int,
    smoothness: float,
) -> np.ndarray:
    """Find the globally optimal left-to-right path y(x) maximizing score_map under a step penalty."""
    h, w = score_map.shape
    roi = score_map[y_min : y_max + 1, :].astype(np.float32)
    roi_h = roi.shape[0]
    step = max(1, min(max_step, roi_h - 1))

    offsets = np.arange(-step, step + 1, dtype=np.int32)
    penalties = (smoothness * (np.abs(offsets) / float(step)) ** 2).astype(np.float32)
    num_offsets = len(offsets)

    dp_prev = roi[:, 0].copy()
    backptr = np.zeros((roi_h, w), dtype=np.int16)
    neg_inf = np.float32(-1e30)
    candidates = np.empty((num_offsets, roi_h), dtype=np.float32)

    for x in range(1, w):
        candidates.fill(neg_inf)
        for idx, dy in enumerate(offsets):
            pen = penalties[idx]
            if dy == 0:
                candidates[idx, :] = dp_prev - pen
            elif dy > 0:
                candidates[idx, dy:] = dp_prev[:-dy] - pen
            else:
                k = -dy
                candidates[idx, :-k] = dp_prev[k:] - pen

        best_idx = np.argmax(candidates, axis=0)
        best_val = candidates[best_idx, np.arange(roi_h)]
        dp_prev = roi[:, x] + best_val
        backptr[:, x] = offsets[best_idx].astype(np.int16)

    y_roi = np.empty(w, dtype=np.float32)
    curr = int(np.argmax(dp_prev))
    y_roi[w - 1] = float(curr)
    for x in range(w - 1, 0, -1):
        curr = int(curr - backptr[curr, x])
        curr = max(0, min(roi_h - 1, curr))
        y_roi[x - 1] = float(curr)

    return y_roi + float(y_min)


def detect_skyline_hybrid(
    bgr: np.ndarray,
    sky_feat: np.ndarray,
    threshold: float | None,
    edge_weight: float,
    smoothness: float,
    max_step: int,
    y_min: int,
    y_max: int,
    dehazed_bgr: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """
    Highest-transition Dynamic Programming skyline detector combining:
      1. Multi-cluster Lab sky probability (from mildly dehazed top-border model),
      2. Local vertical sky-to-terrain probability drop across each row,
      3. Dehazed + CLAHE vertical edge gradient,
      4. Non-sky ceiling penalty + gentle upward preference so the path hugs
         the highest distant mountain-sky ridge instead of plunging into valleys
         or dark foreground grass.
    """
    h, w = sky_feat.shape
    dh_bgr = dehazed_bgr if dehazed_bgr is not None else apply_mild_dehaze(bgr)
    sky_prob, used_t, top_cloud_mask = compute_sky_probability_lab(
        bgr, dh_bgr, sky_feat, threshold, return_cloud_mask=True
    )
    edge_map = compute_edge_map(bgr, sky_feat, canny_high=None, dehazed_bgr=dh_bgr)

    # 1. Cumulative sky-vs-terrain region score (signed around 0.52 so uncertain hazy
    #    mountains accumulate as terrain rather than sky).
    sky_signed = (sky_prob - 0.52) * 2.0
    csum = np.cumsum(sky_signed, axis=0)
    total = csum[-1:, :]
    csum_above = np.vstack([np.zeros((1, w), dtype=np.float32), csum[:-1, :]])
    region_raw = (2.0 * csum_above - total) / float(h)

    roi_reg = region_raw[y_min : y_max + 1, :]
    r_min = np.min(roi_reg, axis=0, keepdims=True)
    r_max = np.max(roi_reg, axis=0, keepdims=True)
    denom = np.maximum(r_max - r_min, 1e-4)
    region_norm = np.zeros_like(region_raw, dtype=np.float32)
    region_norm[y_min : y_max + 1, :] = (roi_reg - r_min) / denom

    # 2. Local vertical transition: mean sky_prob above y minus mean sky_prob below y.
    win = max(6, int(round(h * 0.025)))
    p_csum = np.vstack([np.zeros((1, w), dtype=np.float32), np.cumsum(sky_prob, axis=0)])
    rows = np.arange(h, dtype=np.int32)
    y_up = np.maximum(0, rows - win)
    y_dn = np.minimum(h, rows + win)
    cnt_up = np.maximum(1, rows - y_up).astype(np.float32)[:, np.newaxis]
    cnt_dn = np.maximum(1, y_dn - rows).astype(np.float32)[:, np.newaxis]
    mean_above = (p_csum[rows, :] - p_csum[y_up, :]) / cnt_up
    mean_below = (p_csum[y_dn, :] - p_csum[rows, :]) / cnt_dn
    local_drop = np.clip(mean_above - mean_below, 0.0, 1.0)

    # 3. Non-sky ceiling penalty: once we descend past clear terrain pixels
    #    (P_sky < 0.48), penalize lower rows strongly and dampen deep-terrain
    #    edges so DP stays on the upper distant ridge instead of dipping onto
    #    a darker foreground slope. Smooth neutral clouds connected to the top
    #    border are explicitly excluded so they never trigger a false ceiling.
    non_sky_ev = np.maximum(0.0, 0.48 - sky_prob)
    if np.any(top_cloud_mask):
        non_sky_ev = np.where(top_cloud_mask, 0.0, non_sky_ev).astype(np.float32)
    non_sky_cum = np.vstack([np.zeros((1, w), dtype=np.float32), np.cumsum(non_sky_ev, axis=0)[:-1, :]])
    ceiling_pen = np.tanh(non_sky_cum / float(max(6.0, 0.025 * h)))

    # Suppress raw edge strength deep below an already-crossed terrain boundary
    # while keeping 100% edge sharpness right on the upper sky-mountain border.
    edge_upper = edge_map * (1.0 - 0.65 * ceiling_pen)

    # 4. Gentle upward tie-breaker in [0, 0.06] inside the ROI.
    row_pref = np.zeros((h, 1), dtype=np.float32)
    row_pref[y_min : y_max + 1, 0] = np.linspace(0.06, 0.0, y_max - y_min + 1, dtype=np.float32)

    ew = float(np.clip(edge_weight, 0.0, 1.0))
    if threshold is None:
        combined_score = (
            (1.0 - ew) * (0.55 * region_norm + 0.45 * local_drop)
            + ew * edge_upper
            + row_pref
            - 0.55 * ceiling_pen
        )
    else:
        combined_score = (1.0 - ew) * region_norm + ew * edge_map + 0.5 * row_pref

    y_path = dp_find_skyline(combined_score, y_min, y_max, max_step, smoothness)
    return y_path, used_t


def detect_skyline_edge(
    bgr: np.ndarray,
    sky_feat: np.ndarray,
    threshold: float | None,
    smoothness: float,
    max_step: int,
    y_min: int,
    y_max: int,
    dehazed_bgr: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Pure edge-based Dynamic Programming detection on dehazed + CLAHE gradients."""
    h, _ = sky_feat.shape
    edge_map = compute_edge_map(bgr, sky_feat, canny_high=threshold, dehazed_bgr=dehazed_bgr)

    # Mild preference for upper ridges over foreground edges.
    row_prior = np.linspace(0.08, 0.0, h, dtype=np.float32)[:, np.newaxis]
    score = edge_map + row_prior
    y_path = dp_find_skyline(score, y_min, y_max, max_step, smoothness)
    used_t = float(threshold) if threshold is not None else -1.0
    return y_path, used_t


def detect_skyline_threshold(
    sky_feat: np.ndarray,
    threshold: float | None,
    y_min: int,
    y_max: int,
) -> tuple[np.ndarray, float]:
    """Binary threshold + top-connected component sky mask."""
    h, w = sky_feat.shape
    feat_u8 = np.clip(sky_feat, 0, 255).astype(np.uint8)

    if threshold is None:
        used_t = auto_sky_threshold(feat_u8)
        _, mask = cv2.threshold(feat_u8, used_t, 255, cv2.THRESH_BINARY)
    else:
        used_t = float(np.clip(threshold, 0.0, 255.0))
        _, mask = cv2.threshold(feat_u8, used_t, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # Keep only sky components touching the top border so lakes/snowfields below are ignored.
    num_labels, labels = cv2.connectedComponents(mask, connectivity=8)
    top_band = labels[: max(2, y_min + 2), :]
    top_labels = np.unique(top_band)
    top_labels = top_labels[top_labels > 0]

    if len(top_labels) > 0:
        sky_mask = np.isin(labels, top_labels)
    else:
        sky_mask = mask > 0

    y_path = np.full(w, np.nan, dtype=np.float32)
    for x in range(w):
        col = sky_mask[y_min : y_max + 1, x]
        sky_indices = np.flatnonzero(col)
        if len(sky_indices) > 0:
            y_path[x] = float(y_min + sky_indices[-1])

    valid = ~np.isnan(y_path)
    if np.any(valid):
        xs = np.arange(w, dtype=np.float32)
        y_path = np.interp(xs, xs[valid], y_path[valid]).astype(np.float32)
    else:
        y_path.fill(float((y_min + y_max) // 2))

    return y_path, float(used_t)


def extract_skyline(
    img: np.ndarray,
    blur: int = 5,
    threshold: float | None = None,
    method: str = "hybrid",
    channel: str = "auto",
    edge_weight: float = 0.42,
    smoothness: float = 0.35,
    max_step: int = 4,
    max_width: int = 1200,
    min_sky: float = 0.02,
    max_sky: float = 0.95,
    median_size: int = 5,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Extract the 1D skyline from a BGR image.

    Returns:
        y_orig: float32 array (length W_orig) of y-coordinates in original pixels.
        skyline_norm: float32 array (length W_orig) normalized to [0, 1]
                      (0.0 = image bottom, 1.0 = image top).
        used_threshold: applied or auto-selected threshold value.
    """
    h_orig, w_orig = img.shape[:2]

    if max_width > 0 and w_orig > max_width:
        scale = max_width / float(w_orig)
        work_w = max_width
        work_h = max(16, int(round(h_orig * scale)))
        work = cv2.resize(img, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        work = img.copy()
        work_h, work_w = h_orig, w_orig

    blur_k = make_odd(blur)
    if blur_k > 1:
        blurred = cv2.GaussianBlur(work, (blur_k, blur_k), 0)
    else:
        blurred = work

    dehazed = apply_mild_dehaze(blurred)
    sky_feat = compute_sky_channel(dehazed if threshold is None else blurred, channel)

    y_min = int(np.clip(round(min_sky * work_h), 0, work_h - 2))
    y_max = int(np.clip(round(max_sky * work_h), y_min + 1, work_h - 1))

    if method == "hybrid":
        y_work, used_t = detect_skyline_hybrid(
            blurred,
            sky_feat,
            threshold=threshold,
            edge_weight=edge_weight,
            smoothness=smoothness,
            max_step=max_step,
            y_min=y_min,
            y_max=y_max,
            dehazed_bgr=dehazed,
        )
    elif method == "edge":
        y_work, used_t = detect_skyline_edge(
            blurred,
            sky_feat,
            threshold=threshold,
            smoothness=smoothness,
            max_step=max_step,
            y_min=y_min,
            y_max=y_max,
            dehazed_bgr=dehazed,
        )
    elif method == "threshold":
        y_work, used_t = detect_skyline_threshold(
            sky_feat,
            threshold=threshold,
            y_min=y_min,
            y_max=y_max,
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    # Mild 1D median removes single-pixel spikes without rounding sharp summits.
    med_k = make_odd(median_size)
    if med_k > 1 and work_w >= med_k:
        y_work = median_filter(y_work, size=med_k, mode="nearest").astype(np.float32)

    if work_w != w_orig:
        x_work = np.linspace(0.0, float(w_orig - 1), work_w, dtype=np.float32)
        x_orig = np.arange(w_orig, dtype=np.float32)
        y_interp = np.interp(x_orig, x_work, y_work)
        y_orig = (y_interp * (float(h_orig - 1) / float(max(1, work_h - 1)))).astype(
            np.float32
        )
    else:
        y_orig = y_work.astype(np.float32)

    y_orig = np.clip(y_orig, 0.0, float(h_orig - 1))

    # Normalize to [0, 1] with 0 = bottom, 1 = top.
    skyline_norm = ((float(h_orig - 1) - y_orig) / float(max(1, h_orig - 1))).astype(
        np.float32
    )
    return y_orig, skyline_norm, used_t


def smooth_manual_skyline(y_orig: np.ndarray, width: int, height: int) -> np.ndarray:
    """
    Apply a subtle, shape-preserving 1D bilateral filter independently to each
    contiguous finite segment of a manually traced skyline. Suppresses 2-4 px
    hand-click jitter (restoring derivative correlation `dNCC`) while preserving
    sharp mountain peak vertices, steep cliffs, and `NaN` cloud/obstacle gaps.
    """
    out = y_orig.copy().astype(np.float32)
    sig_x = max(3.5, float(width) * 0.007)
    rad = max(4, int(round(sig_x * 2.5)))
    offsets = np.arange(-rad, rad + 1, dtype=np.float64)
    wx = np.exp(-0.5 * (offsets / sig_x) ** 2)

    for s_i, e_i in _contiguous_finite_runs(out):
        seg = out[s_i : e_i + 1].astype(np.float64)
        n = len(seg)
        if n < 12:
            continue
        seg_span = float(np.max(seg) - np.min(seg))
        # Tight range sigma keeps sharp cliffs & peaks crisp while smoothing small hand tremor.
        sig_y = float(np.clip(max(4.0, seg_span * 0.045), 4.0, max(6.0, float(height) * 0.012)))
        pad = np.pad(seg, (rad, rad), mode="edge")
        # Vectorized sliding-window 1D bilateral filter
        idx_mat = np.arange(n)[:, np.newaxis] + np.arange(2 * rad + 1)[np.newaxis, :]
        win = pad[idx_mat]
        wy = np.exp(-0.5 * ((win - seg[:, np.newaxis]) / sig_y) ** 2)
        wt = wx[np.newaxis, :] * wy
        wt_sum = np.sum(wt, axis=1)
        smoothed = np.where(wt_sum > 1e-12, np.sum(wt * win, axis=1) / np.maximum(wt_sum, 1e-12), seg)
        # Preserve exact segment endpoints so borders stay anchored.
        smoothed[0] = seg[0]
        smoothed[-1] = seg[-1]
        out[s_i : e_i + 1] = np.clip(smoothed, 0.0, float(height - 1)).astype(np.float32)

    return out


def interpolate_manual_points(
    points: list[tuple[float, float]],
    width: int,
    height: int,
    snap_radius: int = 0,
    edge_map: np.ndarray | None = None,
    smooth: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sort manually clicked `(x, y)` ridge points by x, interpolate across
    the full image width `[0 .. width - 1]`, optionally snap locally within
    `±snap_radius` pixels to the strongest vertical edge, apply subtle
    shape-preserving smoothing against click jitter, and return
    `(y_orig, skyline_norm)`.
    """
    if len(points) < 2:
        raise ValueError("At least 2 points are required to interpolate a skyline.")

    # Sort by x and collapse duplicate x values cleanly (keeping latest click at same x).
    by_x: dict[int, float] = {}
    for px, py in points:
        cx = int(np.clip(round(px), 0, width - 1))
        cy = float(np.clip(py, 0.0, float(height - 1)))
        by_x[cx] = cy

    sorted_xs = np.array(sorted(by_x.keys()), dtype=np.float64)
    sorted_ys = np.array([by_x[int(x)] for x in sorted_xs], dtype=np.float64)

    x_full = np.arange(width, dtype=np.float64)
    y_orig = np.interp(x_full, sorted_xs, sorted_ys).astype(np.float32)

    if snap_radius > 0 and edge_map is not None and edge_map.shape[:2] == (height, width):
        snapped = y_orig.copy()
        r = int(snap_radius)
        for x in range(width):
            yc = int(round(float(y_orig[x])))
            y0 = max(0, yc - r)
            y1 = min(height - 1, yc + r)
            col_slice = edge_map[y0 : y1 + 1, x]
            # Mild quadratic pull toward clicked curve so snap locks onto nearby ridge, not distant clutter.
            offsets = np.arange(y0, y1 + 1, dtype=np.float32) - float(yc)
            weighted = col_slice - 0.15 * (offsets / float(max(1, r))) ** 2
            best_y = y0 + int(np.argmax(weighted))
            if col_slice[best_y - y0] > 0.08:
                snapped[x] = float(best_y)
        if width >= 5:
            snapped = median_filter(snapped, size=5, mode="nearest").astype(np.float32)
        y_orig = snapped
    elif smooth and len(sorted_xs) >= 6:
        y_orig = smooth_manual_skyline(y_orig, width, height)

    y_orig = np.clip(y_orig, 0.0, float(height - 1))
    skyline_norm = ((float(height - 1) - y_orig) / float(max(1, height - 1))).astype(
        np.float32
    )
    return y_orig, skyline_norm


def _contiguous_finite_runs(arr: np.ndarray) -> list[tuple[int, int]]:
    """Return list of inclusive (start, end) index pairs for contiguous finite runs."""
    fin = np.isfinite(arr)
    if not np.any(fin):
        return []
    padded = np.concatenate(([False], fin, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1) - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def interpolate_segments(
    segments: list[list[tuple[float, float]]],
    width: int,
    height: int,
    snap_radius: int = 0,
    edge_map: np.ndarray | None = None,
    smooth: bool = True,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Interpolate multiple disconnected ridge segments independently.
    Each segment with >= 2 unique-x points is interpolated only across its own
    `[min_x .. max_x]` span; all columns outside or between segments remain `NaN`.
    Applies subtle shape-preserving smoothing to dense clicked segments (without
    bleeding across `NaN` gaps) and returns `(y_orig, skyline_norm)` or `None`.
    """
    y_out = np.full(width, np.nan, dtype=np.float32)
    sky_norm = np.full(width, np.nan, dtype=np.float32)
    any_valid = False
    smooth_spans: list[tuple[int, int]] = []

    for seg in segments:
        if len(seg) < 2:
            continue
        by_x: dict[int, float] = {}
        for px, py in seg:
            cx = int(np.clip(round(px), 0, width - 1))
            cy = float(np.clip(py, 0.0, float(height - 1)))
            by_x[cx] = cy
        if len(by_x) < 2:
            continue

        sorted_xs = np.array(sorted(by_x.keys()), dtype=np.float64)
        sorted_ys = np.array([by_x[int(x)] for x in sorted_xs], dtype=np.float64)
        x_min = int(sorted_xs[0])
        x_max = int(sorted_xs[-1])

        x_span = np.arange(x_min, x_max + 1, dtype=np.float64)
        y_span = np.interp(x_span, sorted_xs, sorted_ys).astype(np.float32)

        if snap_radius > 0 and edge_map is not None and edge_map.shape[:2] == (height, width):
            snapped = y_span.copy()
            r = int(snap_radius)
            for idx, x in enumerate(range(x_min, x_max + 1)):
                yc = int(round(float(y_span[idx])))
                y0 = max(0, yc - r)
                y1 = min(height - 1, yc + r)
                col_slice = edge_map[y0 : y1 + 1, x]
                offsets = np.arange(y0, y1 + 1, dtype=np.float32) - float(yc)
                weighted = col_slice - 0.15 * (offsets / float(max(1, r))) ** 2
                best_y = y0 + int(np.argmax(weighted))
                if col_slice[best_y - y0] > 0.08:
                    snapped[idx] = float(best_y)
            if len(snapped) >= 5:
                snapped = median_filter(snapped, size=5, mode="nearest").astype(np.float32)
            y_span = snapped
        elif smooth and len(sorted_xs) >= 6:
            smooth_spans.append((x_min, x_max))

        y_span = np.clip(y_span, 0.0, float(height - 1))
        y_out[x_min : x_max + 1] = y_span
        any_valid = True

    if not any_valid:
        return None

    if smooth and smooth_spans:
        y_sm = smooth_manual_skyline(y_out, width, height)
        for x_min, x_max in smooth_spans:
            y_out[x_min : x_max + 1] = y_sm[x_min : x_max + 1]

    valid = np.isfinite(y_out)
    sky_norm[valid] = (
        (float(height - 1) - y_out[valid]) / float(max(1, height - 1))
    ).astype(np.float32)
    return y_out, sky_norm


def interpolate_main_segments(
    segments: list[list[tuple[float, float]]],
    width: int,
    height: int,
    snap_radius: int = 0,
    edge_map: np.ndarray | None = None,
    smooth: bool = True,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Interpolate one or more main ridge segments (supporting cloud/obstacle NaN
    gaps via `N`). If a single segment spans >= 88% of the image width (within
    6% of both borders), it extends cleanly to `[0 .. width - 1]` for standard
    full-width tracing; otherwise un-traced regions and gaps stay `NaN`.
    """
    valid_segs = [seg for seg in segments if len(seg) >= 2]
    if not valid_segs:
        return None

    if len(valid_segs) == 1:
        xs_single = [int(np.clip(round(px), 0, width - 1)) for px, _ in valid_segs[0]]
        if len(set(xs_single)) < 2:
            return None
        if min(xs_single) <= int(0.06 * width) and max(xs_single) >= int(0.94 * width):
            return interpolate_manual_points(
                valid_segs[0],
                width,
                height,
                snap_radius=snap_radius,
                edge_map=edge_map,
                smooth=smooth,
            )

    return interpolate_segments(
        valid_segs,
        width,
        height,
        snap_radius=snap_radius,
        edge_map=edge_map,
        smooth=smooth,
    )


def run_manual_trace(
    img: np.ndarray,
    initial_snap: int = 0,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """
    Open a resizable OpenCV window (`cv2.WINDOW_NORMAL`) allowing the user to
    trace the mountain skyline (red) with optional cloud/obstacle gaps via `N`.

    Controls:
      - Left click:       Add point along the mountain ridge
      - Right click / Z:  Undo last point (steps back across segments)
      - N:                Start a new gap/segment (leave clouds/obstacles open as NaN)
      - S:                Toggle local edge-snap (OFF / ±8 px)
      - Enter / Space:    Confirm traced skyline
      - Esc / Q:          Cancel

    Returns `(y_main, sky_main, n_main)` or `None` if cancelled.
    """
    h, w = img.shape[:2]
    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    dehazed = apply_mild_dehaze(blurred)
    sky_feat = compute_sky_channel(dehazed, "auto")
    edge_map = compute_edge_map(blurred, sky_feat, dehazed_bgr=dehazed)

    main_segments: list[list[tuple[float, float]]] = [[]]
    snap_radius = max(0, int(initial_snap))
    status_flash = ""
    dirty = True

    def undo_point() -> None:
        nonlocal dirty, status_flash
        while len(main_segments) > 1 and not main_segments[-1]:
            main_segments.pop()
        if main_segments[-1]:
            main_segments[-1].pop()
            if not main_segments[-1] and len(main_segments) > 1:
                main_segments.pop()
            status_flash = ""
            dirty = True

    win_name = "Mountain OSINT - Manual Ridge Trace"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    scale_win = min(1.0, 1360.0 / float(w), 820.0 / float(h))
    cv2.resizeWindow(win_name, max(640, int(round(w * scale_win))), max(400, int(round(h * scale_win))))

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        nonlocal dirty, status_flash
        if event == cv2.EVENT_LBUTTONDOWN:
            pt = (float(np.clip(x, 0, w - 1)), float(np.clip(y, 0, h - 1)))
            main_segments[-1].append(pt)
            status_flash = ""
            dirty = True
        elif event == cv2.EVENT_RBUTTONDOWN:
            undo_point()

    cv2.setMouseCallback(win_name, on_mouse)

    thickness = max(3, int(round(max(h, w) / 300.0)))
    pt_radius = max(4, int(round(max(h, w) / 260.0)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, min(0.95, w / 1850.0))
    bar_h = max(44, int(round(58 * font_scale)))

    print("Manual ridge trace window opened:", flush=True)
    print("  Left-click        : add point on mountain ridge (left to right)", flush=True)
    print("  Right-click or Z  : undo last point", flush=True)
    print("  N                 : start a new gap/segment (skip clouds, trees, or buildings as NaN)", flush=True)
    print("  S                 : toggle local edge-snap (OFF / +-8 px)", flush=True)
    print("  Enter or Space    : confirm skyline", flush=True)
    print("  Esc or Q          : cancel", flush=True)

    result: tuple[np.ndarray, np.ndarray, int] | None = None

    try:
        while True:
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                result = None
                break

            if dirty:
                canvas = img.copy()

                # Draw main skyline segments (red), leaving cloud/obstacle gaps open
                main_res = interpolate_main_segments(
                    main_segments, w, h, snap_radius=snap_radius, edge_map=edge_map
                )
                if main_res is not None:
                    y_main_prev, _ = main_res
                    for s_i, e_i in _contiguous_finite_runs(y_main_prev):
                        if e_i - s_i >= 1:
                            xs_m = np.arange(s_i, e_i + 1, dtype=np.int32)
                            ys_m = np.clip(np.round(y_main_prev[s_i : e_i + 1]).astype(np.int32), 0, h - 1)
                            pts_m = np.stack([xs_m, ys_m], axis=1).reshape(-1, 1, 2)
                            cv2.polylines(canvas, [pts_m], False, (0, 0, 0), thickness + 2, cv2.LINE_AA)
                            cv2.polylines(canvas, [pts_m], False, (0, 0, 255), thickness, cv2.LINE_AA)

                total_main_pts = 0
                for seg in main_segments:
                    total_main_pts += len(seg)
                    for px, py in seg:
                        cx, cy = int(round(px)), int(round(py))
                        cv2.circle(canvas, (cx, cy), pt_radius + 2, (0, 0, 0), -1, cv2.LINE_AA)
                        cv2.circle(canvas, (cx, cy), pt_radius, (0, 235, 255), -1, cv2.LINE_AA)

                overlay = canvas.copy()
                cv2.rectangle(overlay, (0, 0), (w, bar_h), (20, 24, 30), -1)
                cv2.addWeighted(overlay, 0.76, canvas, 0.24, 0, canvas)

                snap_str = f"+-{snap_radius}px" if snap_radius > 0 else "OFF"
                n_m_seg = sum(1 for seg in main_segments if seg)
                bar_text = (
                    f"[SKYLINE (RED)] L-Click: add | R-Click/Z: undo | N: new gap/segment | "
                    f"S: snap({snap_str}) | Enter: OK  (Pts:{total_main_pts}/{max(1, n_m_seg)}seg)"
                )
                if status_flash:
                    bar_text = f"{status_flash}  |  {bar_text}"
                cv2.putText(
                    canvas,
                    bar_text,
                    (14, int(round(bar_h * 0.68))),
                    font,
                    font_scale,
                    (245, 248, 252),
                    max(1, int(round(font_scale * 2))),
                    cv2.LINE_AA,
                )

                cv2.imshow(win_name, canvas)
                dirty = False

            key = cv2.waitKey(30) & 0xFF
            if key == 255:
                continue
            if key in (27, ord("q"), ord("Q")):
                result = None
                break
            if key in (ord("n"), ord("N")):
                if main_segments[-1]:
                    main_segments.append([])
                    status_flash = f"New segment #{len(main_segments)} started"
                    dirty = True
            elif key in (ord("z"), ord("Z"), 8):
                undo_point()
            elif key in (ord("s"), ord("S")):
                snap_radius = 0 if snap_radius > 0 else 8
                status_flash = ""
                dirty = True
            elif key in (13, 10, 32):
                main_out = interpolate_main_segments(
                    main_segments, w, h, snap_radius=snap_radius, edge_map=edge_map
                )
                if main_out is None:
                    status_flash = "Click at least 2 ridge points first!"
                    dirty = True
                    continue
                y_final, sky_final = main_out
                n_main_pts_total = sum(len(seg) for seg in main_segments if len(seg) >= 2)
                result = (y_final, sky_final, n_main_pts_total)
                break
    finally:
        cv2.destroyAllWindows()

    return result


def _smooth_finite_1d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Apply 1D Gaussian smoothing strictly within contiguous finite segments."""
    out = arr.copy().astype(np.float32)
    if sigma <= 0.1:
        return out
    ksize = make_odd(max(3, int(round(sigma * 4.0)) + 1))
    for s_i, e_i in _contiguous_finite_runs(out):
        seg = out[s_i : e_i + 1]
        if len(seg) >= 3:
            k_eff = make_odd(min(ksize, len(seg)))
            if k_eff >= 3:
                out[s_i : e_i + 1] = cv2.GaussianBlur(
                    seg[np.newaxis, :], (k_eff, 1), sigma, borderType=cv2.BORDER_REPLICATE
                )[0]
    return out


RIDGE_LAYER_COLORS: list[dict] = [
    {"index": 0, "role": "horizon", "label": "Main horizon", "hex": "#ff3b30", "bgr": (48, 59, 255)},
    {"index": 1, "role": "sub_ridge", "label": "Ridge layer 2", "hex": "#00e5ff", "bgr": (255, 229, 0)},
    {"index": 2, "role": "sub_ridge", "label": "Ridge layer 3", "hex": "#34c759", "bgr": (89, 199, 52)},
    {"index": 3, "role": "sub_ridge", "label": "Ridge layer 4", "hex": "#ff9f0a", "bgr": (10, 159, 255)},
    {"index": 4, "role": "sub_ridge", "label": "Ridge layer 5", "hex": "#bf5af2", "bgr": (242, 90, 191)},
]


def detect_horizon_cloud_bank(img: np.ndarray, y_orig: np.ndarray) -> np.ndarray:
    """
    Detect localized bright, low-saturation, smooth stratus/cloud banks resting
    directly on top of the detected skyline while clear blue sky exists higher
    up or across the rest of the horizon.

    Returns a per-column probability in [0.0, 1.0]. Uniformly overcast/hazy
    skies and snowy peaks against deep blue sky return 0.0.
    """
    h, w = img.shape[:2]
    cloud_out = np.zeros(w, dtype=np.float32)
    valid = np.isfinite(y_orig)
    if int(np.sum(valid)) < 8:
        return cloud_out

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

    cs_l = np.vstack([np.zeros((1, w), dtype=np.float32), np.cumsum(lab[:, :, 0], axis=0)])
    cs_s = np.vstack([np.zeros((1, w), dtype=np.float32), np.cumsum(hsv[:, :, 1], axis=0)])
    cs_g = np.vstack([np.zeros((1, w), dtype=np.float32), np.cumsum(gray, axis=0)])
    cs_g2 = np.vstack([np.zeros((1, w), dtype=np.float64), np.cumsum(gray.astype(np.float64) ** 2, axis=0)])

    xs = np.flatnonzero(valid)
    ys = np.clip(np.round(y_orig[xs]).astype(np.int32), 0, h - 1)

    gap = max(2, int(round(h * 0.004)))
    band_u = max(8, int(round(h * 0.032)))
    band_d = max(8, int(round(h * 0.025)))

    u1 = np.clip(ys - gap, 1, h)
    u0 = np.clip(u1 - band_u, 0, u1 - 1)
    d0 = np.clip(ys + gap, 0, h - 2)
    d1 = np.clip(d0 + band_d, d0 + 1, h)
    uc = np.maximum(1, u1 - u0).astype(np.float32)
    dc = np.maximum(1, d1 - d0).astype(np.float32)

    l_up = (cs_l[u1, xs] - cs_l[u0, xs]) / uc
    s_up = (cs_s[u1, xs] - cs_s[u0, xs]) / uc
    g_up = (cs_g[u1, xs] - cs_g[u0, xs]) / uc
    g2_up = ((cs_g2[u1, xs] - cs_g2[u0, xs]) / uc.astype(np.float64)).astype(np.float32)
    std_up = np.sqrt(np.maximum(g2_up - g_up * g_up, 0.0))

    g_dn = (cs_g[d1, xs] - cs_g[d0, xs]) / dc
    g2_dn = ((cs_g2[d1, xs] - cs_g2[d0, xs]) / dc.astype(np.float64)).astype(np.float32)
    std_dn = np.sqrt(np.maximum(g2_dn - g_dn * g_dn, 0.0))

    # Require a genuine clear-blue-sky reference on the horizon so uniformly hazy
    # skies are never penalized.
    if float(np.percentile(s_up, 75.0)) < 42.0:
        return cloud_out

    su1 = np.clip(ys - int(round(h * 0.065)), 1, h)
    su0 = np.clip(ys - int(round(h * 0.22)), 0, su1 - 1)
    suc = np.maximum(1, su1 - su0).astype(np.float32)
    s_hi = (cs_s[su1, xs] - cs_s[su0, xs]) / suc
    l_hi = (cs_l[su1, xs] - cs_l[su0, xs]) / suc

    bright_white = np.clip((l_up - 210.0) / 14.0, 0.0, 1.0) * np.clip((30.0 - s_up) / 15.0, 0.0, 1.0)
    smooth_cloud = np.clip((9.5 - std_up) / 5.0, 0.0, 1.0)
    blue_above = np.clip((s_hi - s_up - 16.0) / 26.0, 0.0, 1.0) * np.clip((l_up - l_hi - 5.0) / 16.0, 0.0, 1.0)
    low_tex_dn = np.clip((10.0 - std_dn) / 5.0, 0.0, 1.0)

    raw_prob = bright_white * smooth_cloud * np.maximum(blue_above, 0.85 * low_tex_dn)
    # Sharpen confident stratus detections smoothly into [0, 1]
    raw_prob = np.clip((raw_prob - 0.12) / 0.52, 0.0, 1.0)

    cp_full = np.full(w, np.nan, dtype=np.float32)
    cp_full[xs] = raw_prob.astype(np.float32)
    cp_sm = _smooth_finite_1d(cp_full, sigma=max(4.0, w / 110.0))
    cp_vals = np.clip(cp_sm[xs], 0.0, 1.0)

    # Only suppress localized cloud banks covering under 45% of the skyline.
    if float(np.mean(cp_vals > 0.30)) > 0.45:
        return cloud_out

    cloud_out[xs] = cp_vals
    return cloud_out


def compute_skyline_weights(
    img: np.ndarray,
    y_orig: np.ndarray,
    cloud_prob: np.ndarray | None = None,
) -> np.ndarray:
    """
    Compute per-column ridge confidence weights in [0.10, 1.0] (0.0 on NaN gaps)
    from local CIE Lab luminance + chromatic contrast directly above vs. below
    the detected skyline, combined with automatic localized cloud-bank
    downweighting so low stratus banks do not pull the horizon match.
    """
    h, w = img.shape[:2]
    weights = np.zeros(w, dtype=np.float32)
    valid = np.isfinite(y_orig)
    if not np.any(valid):
        return weights

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Prefix sums along rows for O(1) vertical band averaging per column.
    cs_l = np.vstack([np.zeros((1, w), dtype=np.float32), np.cumsum(lab[:, :, 0], axis=0)])
    cs_a = np.vstack([np.zeros((1, w), dtype=np.float32), np.cumsum(lab[:, :, 1], axis=0)])
    cs_b = np.vstack([np.zeros((1, w), dtype=np.float32), np.cumsum(lab[:, :, 2], axis=0)])

    gap = max(2, int(round(h * 0.003)))
    band = max(6, int(round(h * 0.014)))

    xs = np.flatnonzero(valid)
    ys = np.clip(np.round(y_orig[xs]).astype(np.int32), 0, h - 1)

    up_y1 = np.clip(ys - gap, 1, h)
    up_y0 = np.clip(up_y1 - band, 0, up_y1 - 1)
    dn_y0 = np.clip(ys + gap, 0, h - 2)
    dn_y1 = np.clip(dn_y0 + band, dn_y0 + 1, h)

    up_cnt = np.maximum(1, up_y1 - up_y0).astype(np.float32)
    dn_cnt = np.maximum(1, dn_y1 - dn_y0).astype(np.float32)

    l_up = (cs_l[up_y1, xs] - cs_l[up_y0, xs]) / up_cnt
    a_up = (cs_a[up_y1, xs] - cs_a[up_y0, xs]) / up_cnt
    b_up = (cs_b[up_y1, xs] - cs_b[up_y0, xs]) / up_cnt

    l_dn = (cs_l[dn_y1, xs] - cs_l[dn_y0, xs]) / dn_cnt
    a_dn = (cs_a[dn_y1, xs] - cs_a[dn_y0, xs]) / dn_cnt
    b_dn = (cs_b[dn_y1, xs] - cs_b[dn_y0, xs]) / dn_cnt

    dl_down = np.maximum(0.0, l_up - l_dn)
    dl_up = np.maximum(0.0, l_dn - l_up)
    dl_eff = dl_down + 0.65 * dl_up
    dc = np.hypot(a_up - a_dn, b_up - b_dn)
    raw_contrast = np.hypot(dl_eff, 0.85 * dc)

    t_sat = np.clip((raw_contrast - 5.0) / 25.0, 0.0, 1.0)
    w_vals = 0.20 + 0.80 * (1.0 - (1.0 - t_sat) ** 2)

    w_arr = np.full(w, np.nan, dtype=np.float32)
    w_arr[xs] = w_vals.astype(np.float32)
    w_smooth = _smooth_finite_1d(w_arr, sigma=max(2.0, w / 220.0))

    base_w = np.clip(w_smooth[xs], 0.20, 1.0)
    cp = cloud_prob if (cloud_prob is not None and len(cloud_prob) == w) else detect_horizon_cloud_bank(img, y_orig)
    weights[xs] = np.clip(base_w * (1.0 - 0.88 * np.clip(cp[xs], 0.0, 1.0)), 0.10, 1.0)
    return weights


def compute_skyline_haze(img: np.ndarray, y_orig: np.ndarray) -> tuple[np.ndarray, bool]:
    """
    Sample a narrow terrain strip just beneath the red skyline (`8..35 px` scaled
    to image height) and compute a smooth physical 1D atmospheric haze index in
    [0.0, 1.0] (NaN on masked columns). Combines relative Lab luminance, blue
    atmospheric shift (`-b*` & `B - R`), and low local contrast.

    Returns `(skyline_haze, is_color)`. For grayscale / near-monochrome photos,
    valid columns are set to `0.0` so downstream haze gating stays disabled.
    """
    h, w = img.shape[:2]
    haze = np.full(w, np.nan, dtype=np.float32)
    valid = np.isfinite(y_orig)
    if not np.any(valid):
        return haze, False

    # Detect grayscale / monochrome photos via 90th-percentile inter-channel spread.
    b_ch = img[:, :, 0].astype(np.float32)
    g_ch = img[:, :, 1].astype(np.float32)
    r_ch = img[:, :, 2].astype(np.float32)
    ch_spread = np.maximum(np.maximum(np.abs(b_ch - g_ch), np.abs(g_ch - r_ch)), np.abs(b_ch - r_ch))
    is_color = float(np.percentile(ch_spread[:: max(1, h // 120), :: max(1, w // 120)], 90.0)) >= 6.0

    xs = np.flatnonzero(valid)
    if not is_color:
        haze[xs] = 0.0
        return haze, False

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray2 = gray * gray

    cs_l = np.vstack([np.zeros((1, w), dtype=np.float32), np.cumsum(lab[:, :, 0], axis=0)])
    cs_b_lab = np.vstack([np.zeros((1, w), dtype=np.float32), np.cumsum(lab[:, :, 2], axis=0)])
    cs_br = np.vstack([np.zeros((1, w), dtype=np.float32), np.cumsum(b_ch - r_ch, axis=0)])
    cs_g = np.vstack([np.zeros((1, w), dtype=np.float32), np.cumsum(gray, axis=0)])
    cs_g2 = np.vstack([np.zeros((1, w), dtype=np.float64), np.cumsum(gray2.astype(np.float64), axis=0)])

    # Scale 8..35 px gently with image height so strip stays physically consistent.
    scale_h = float(np.clip(h / 1000.0, 0.7, 2.5))
    d0 = max(6, int(round(8.0 * scale_h)))
    d1 = max(d0 + 12, int(round(35.0 * scale_h)))

    ys = np.clip(np.round(y_orig[xs]).astype(np.int32), 0, h - 1)
    y0 = np.clip(ys + d0, 0, h - 2)
    y1 = np.clip(ys + d1, y0 + 1, h)
    cnt = np.maximum(1, y1 - y0).astype(np.float32)

    l_mean = (cs_l[y1, xs] - cs_l[y0, xs]) / cnt
    b_lab_mean = (cs_b_lab[y1, xs] - cs_b_lab[y0, xs]) / cnt
    br_mean = (cs_br[y1, xs] - cs_br[y0, xs]) / cnt
    g_mean = (cs_g[y1, xs] - cs_g[y0, xs]) / cnt
    g2_mean = ((cs_g2[y1, xs] - cs_g2[y0, xs]) / cnt.astype(np.float64)).astype(np.float32)
    g_std = np.sqrt(np.maximum(g2_mean - g_mean * g_mean, 0.0))

    # Koschmieder atmospheric veil physics: I = J*t + A*(1-t).
    # True atmospheric haze requires BOTH lifted airlight brightness relative to
    # sky luminance (excluding dark blue-lit shadows in pine forests/gorges) AND
    # cool/blue Rayleigh scattering (excluding warm sunlit alpenglow/brown rock).
    top_sky_h = max(6, int(round(h * 0.14)))
    l_sky_ref = max(140.0, float(np.percentile(lab[:top_sky_h, :, 0], 50.0)))
    l_rel = l_mean / l_sky_ref
    airlight_gate = np.clip((l_rel - 0.52) / 0.28, 0.0, 1.0)

    l_norm = np.clip(l_mean / 255.0, 0.0, 1.0)
    blue_lab = np.clip((128.0 - b_lab_mean) / 42.0, 0.0, 1.0)
    blue_rgb = np.clip(br_mean / 105.0, 0.0, 1.0)
    blue_shift = 0.55 * blue_lab + 0.45 * blue_rgb
    low_contrast = np.clip(1.0 - g_std / 35.0, 0.0, 1.0)

    haze_vals = airlight_gate * blue_shift * (0.45 + 0.30 * l_norm + 0.25 * low_contrast)
    haze[xs] = np.clip(haze_vals, 0.0, 1.0).astype(np.float32)
    haze = _smooth_finite_1d(haze, sigma=max(4.0, w / 90.0))
    haze[xs] = np.clip(haze[xs], 0.0, 1.0)
    return haze, True


def extract_sub_ridges(
    img: np.ndarray,
    y_orig: np.ndarray,
    max_layers: int = 4,
) -> list[dict]:
    """
    Extract up to `max_layers` internal overlapping foreground/midground mountain
    ridge curves beneath the main horizon using classical Koschmieder atmospheric
    haze-drop + vertical luminance/chromatic gradient DP (no AI).

    Returns a list of layer dicts ordered from farthest (closest to main horizon)
    to nearest foreground, each containing `y_orig`, `y_norm` (with NaN gaps),
    `confidence`, `coverage_pct`, `mean_y_norm`, and `haze_mean`.
    """
    h_orig, w_orig = img.shape[:2]
    fin = np.isfinite(y_orig)
    if int(np.sum(fin)) < 16 or max_layers <= 0:
        return []

    scale = min(1.0, 900.0 / float(w_orig))
    w = max(120, int(round(w_orig * scale)))
    h = max(80, int(round(h_orig * scale)))
    work = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA) if scale < 0.999 else img.copy()

    xs_orig = np.linspace(0, w_orig - 1, w)
    y_work = np.interp(xs_orig, np.flatnonzero(fin), y_orig[fin]) * scale

    b_ch = work[:, :, 0].astype(np.float32)
    g_ch = work[:, :, 1].astype(np.float32)
    r_ch = work[:, :, 2].astype(np.float32)
    ch_spread = np.maximum(np.maximum(np.abs(b_ch - g_ch), np.abs(g_ch - r_ch)), np.abs(b_ch - r_ch))
    is_color = float(np.percentile(ch_spread[:: max(1, h // 80), :: max(1, w // 80)], 90.0)) >= 6.0

    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV).astype(np.float32)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY).astype(np.float32)
    br = b_ch - r_ch
    gr = g_ch - r_ch

    blur_k = make_odd(max(3, int(round(h * 0.008))))
    L_sm = cv2.GaussianBlur(lab[:, :, 0], (blur_k, blur_k), 0)
    b_lab_sm = cv2.GaussianBlur(lab[:, :, 2], (blur_k, blur_k), 0)
    br_sm = cv2.GaussianBlur(br, (blur_k, blur_k), 0)
    gr_sm = cv2.GaussianBlur(gr, (blur_k, blur_k), 0)
    S_sm = cv2.GaussianBlur(hsv[:, :, 1], (blur_k, blur_k), 0)
    g_sm = cv2.GaussianBlur(gray, (blur_k, blur_k), 0)

    g_mean_loc = cv2.boxFilter(gray, cv2.CV_32F, (9, 9))
    g2_mean_loc = cv2.boxFilter(gray * gray, cv2.CV_32F, (9, 9))
    g_std_loc = np.sqrt(np.maximum(g2_mean_loc - g_mean_loc * g_mean_loc, 0.0))

    band = max(5, int(round(h * 0.022)))
    gap = max(2, int(round(h * 0.004)))
    cs_L = np.vstack([np.zeros((1, w), dtype=np.float32), np.cumsum(L_sm, axis=0)])
    cs_bl = np.vstack([np.zeros((1, w), dtype=np.float32), np.cumsum(b_lab_sm, axis=0)])
    cs_br = np.vstack([np.zeros((1, w), dtype=np.float32), np.cumsum(br_sm, axis=0)])
    cs_gr = np.vstack([np.zeros((1, w), dtype=np.float32), np.cumsum(gr_sm, axis=0)])
    cs_S = np.vstack([np.zeros((1, w), dtype=np.float32), np.cumsum(S_sm, axis=0)])
    cs_std = np.vstack([np.zeros((1, w), dtype=np.float32), np.cumsum(g_std_loc, axis=0)])

    ys = np.arange(h, dtype=np.int32)
    u1 = np.clip(ys - gap, 1, h)
    u0 = np.clip(u1 - band, 0, u1 - 1)
    d0 = np.clip(ys + gap, 0, h - 2)
    d1 = np.clip(d0 + band, d0 + 1, h)
    uc = np.maximum(1, u1 - u0).astype(np.float32)[:, None]
    dc = np.maximum(1, d1 - d0).astype(np.float32)[:, None]

    L_up = (cs_L[u1] - cs_L[u0]) / uc
    L_dn = (cs_L[d1] - cs_L[d0]) / dc
    bl_up = (cs_bl[u1] - cs_bl[u0]) / uc
    bl_dn = (cs_bl[d1] - cs_bl[d0]) / dc
    br_up = (cs_br[u1] - cs_br[u0]) / uc
    br_dn = (cs_br[d1] - cs_br[d0]) / dc
    gr_dn = (cs_gr[d1] - cs_gr[d0]) / dc
    S_up = (cs_S[u1] - cs_S[u0]) / uc
    std_up = (cs_std[u1] - cs_std[u0]) / uc

    gx_g = cv2.Sobel(g_sm, cv2.CV_32F, 1, 0, ksize=3)
    gy_g = cv2.Sobel(g_sm, cv2.CV_32F, 0, 1, ksize=3)
    edge_l_raw = np.maximum(0.0, -gy_g)
    edge_l = edge_l_raw / (float(np.percentile(edge_l_raw, 98.5)) + 1e-3)
    align_l = np.clip((np.abs(gy_g) / (np.hypot(gx_g, gy_g) + 1e-4) - 0.42) / 0.40, 0.0, 1.0)

    if is_color:
        gx_b = cv2.Sobel(br_sm, cv2.CV_32F, 1, 0, ksize=3)
        gy_b = cv2.Sobel(br_sm, cv2.CV_32F, 0, 1, ksize=3)
        edge_b_raw = np.maximum(0.0, -gy_b)
        edge_b = edge_b_raw / max(12.0, float(np.percentile(edge_b_raw, 98.5)) + 1e-3)
        align_b = np.clip((np.abs(gy_b) / (np.hypot(gx_b, gy_b) + 1e-4) - 0.40) / 0.40, 0.0, 1.0)
        edge_norm = np.clip(np.maximum(edge_l * align_l, 0.85 * edge_b * align_b), 0.0, 1.0)
        dBlue_pos = np.clip(((br_up - br_dn) * 0.60 + (bl_dn - bl_up) * 1.10 - 3.5) / 28.0, 0.0, 1.0)
    else:
        edge_norm = np.clip(edge_l * align_l, 0.0, 1.0)
        dBlue_pos = np.zeros_like(L_up)

    dL_pos = np.clip((L_up - L_dn - 4.5) / 38.0, 0.0, 1.0)

    # Require illuminated/hazy background above (suppress dark shadow-to-shadow edges)
    # and suppress bright white snow-on-rock boundaries.
    bg_lit_gate = np.clip((L_up - 78.0) / 28.0, 0.0, 1.0)
    snow_mask_up = np.clip((L_up - 186.0) / 24.0, 0.0, 1.0) * np.clip((48.0 - S_up) / 24.0, 0.0, 1.0)
    tex_gate = np.clip((25.0 - std_up) / 14.0, 0.12, 1.0)
    not_snow_clutter = 1.0 - 0.90 * snow_mask_up

    haze_cue = np.maximum(0.55 * dL_pos + 0.45 * dBlue_pos, 0.85 * dBlue_pos) if is_color else dL_pos
    resp = (edge_norm ** 0.55) * (haze_cue ** 0.80) * bg_lit_gate * tex_gate * not_snow_clutter

    min_gap_px = max(8, int(round(h * 0.030)))
    max_y_px = int(round(h * 0.84))
    y_grid = np.arange(h, dtype=np.float32)[:, None]
    valid_zone = (y_grid >= (y_work[None, :] + min_gap_px)) & (y_grid <= max_y_px)
    resp = np.where(valid_zone, resp, 0.0).astype(np.float32)

    # Reject scenes heavily dominated by snow where internal rock/snow edges mimic ridges.
    terr_mask = (y_grid >= (y_work[None, :] + max(4, int(round(h * 0.015))))) & (y_grid <= int(round(h * 0.82)))
    if np.any(terr_mask):
        snow_frac = float(np.mean((L_sm[terr_mask] > 185.0) & (S_sm[terr_mask] < 42.0)))
        if snow_frac >= 0.24:
            return []

    work_resp = resp.copy()
    excl_r = max(8, int(round(h * 0.042)))
    min_span = max(22, int(round(w * 0.11)))
    layers: list[dict] = []

    for _ in range(max_layers):
        col_best_y = np.argmax(work_resp, axis=0)
        col_best_v = work_resp[col_best_y, np.arange(w)]
        if float(np.percentile(col_best_v, 90.0)) < 0.30:
            break

        cost = 1.0 - work_resp
        dp = np.full((h, w), 1e9, dtype=np.float32)
        ptr = np.zeros((h, w), dtype=np.int16)
        dp[:, 0] = cost[:, 0]
        pen_step = 0.055
        for x in range(1, w):
            prev = dp[:, x - 1]
            best_p = prev.copy()
            best_off = np.zeros(h, dtype=np.int16)
            for dy in (-3, -2, -1, 1, 2, 3):
                shifted = np.full(h, 1e9, dtype=np.float32)
                if dy > 0:
                    shifted[dy:] = prev[:-dy] + pen_step * abs(dy)
                else:
                    shifted[:dy] = prev[-dy:] + pen_step * abs(dy)
                better = shifted < best_p
                best_p[better] = shifted[better]
                best_off[better] = -dy
            dp[:, x] = best_p + cost[:, x]
            ptr[:, x] = best_off

        path_y = np.zeros(w, dtype=np.int32)
        path_y[w - 1] = int(np.argmin(dp[:, w - 1]))
        for x in range(w - 1, 0, -1):
            path_y[x - 1] = np.clip(path_y[x] + int(ptr[path_y[x], x]), 0, h - 1)

        path_v = work_resp[path_y, np.arange(w)]
        pv_sm = cv2.GaussianBlur(
            path_v[np.newaxis, :].astype(np.float32),
            (make_odd(max(5, w // 42)), 1),
            0,
        )[0]
        active = pv_sm >= 0.34
        padded = np.concatenate(([False], active, [False]))
        diff = np.diff(padded.astype(np.int8))
        runs = [
            (int(s), int(e))
            for s, e in zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1) - 1)
            if (e - s + 1) >= min_span
        ]
        if not runs:
            break

        y_layer = np.full(w, np.nan, dtype=np.float32)
        kept_any = False
        win_half_w = max(6, int(round(w * 0.028)))
        for s_i, e_i in runs:
            seg_v = path_v[s_i : e_i + 1]
            seg_y = path_y[s_i : e_i + 1].astype(np.float32)
            seg_len = e_i - s_i + 1
            seg_gr_col = gr_dn[path_y[s_i : e_i + 1], np.arange(s_i, e_i + 1)]

            # Trim per-column flat green grass/meadow tails before relief validation.
            keep_col = np.ones(seg_len, dtype=np.bool_)
            for k_c in range(seg_len):
                lo_c = max(0, k_c - win_half_w)
                hi_c = min(seg_len - 1, k_c + win_half_w)
                if hi_c - lo_c < 4:
                    continue
                loc_ys = seg_y[lo_c : hi_c + 1]
                loc_std_f = float(np.std(loc_ys)) / float(h)
                loc_rise_f = abs(float(seg_y[hi_c]) - float(seg_y[lo_c])) / float(h)
                loc_gr_m = float(np.median(seg_gr_col[lo_c : hi_c + 1]))
                if loc_gr_m > 11.0 and loc_std_f < 0.0085 and loc_rise_f < 0.014:
                    keep_col[k_c] = False

            sub_y_tmp = np.where(keep_col, seg_y, np.nan)
            for rs, re_i in _contiguous_finite_runs(sub_y_tmp):
                if (re_i - rs + 1) < min_span:
                    continue
                s_sub = s_i + rs
                e_sub = s_i + re_i
                sub_v = path_v[s_sub : e_sub + 1]
                sub_y = seg_y[rs : re_i + 1]
                sub_y_std_frac = float(np.std(sub_y)) / float(h)
                sub_mean_yn = 1.0 - float(np.mean(sub_y)) / float(h)
                sub_gr_med = float(np.median(seg_gr_col[rs : re_i + 1]))
                is_flat_floor = (
                    (sub_y_std_frac < 0.007)
                    or (sub_y_std_frac < 0.015 and sub_gr_med > 14.0)
                    or (sub_mean_yn < 0.25 and (sub_y_std_frac < 0.025 or sub_gr_med > 10.0))
                )
                if float(np.mean(sub_v)) >= 0.48 and not is_flat_floor:
                    y_layer[s_sub : e_sub + 1] = sub_y
                    kept_any = True

            for x in range(s_i, e_i + 1):
                ya = max(0, path_y[x] - excl_r)
                yb = min(h, path_y[x] + excl_r + 1)
                work_resp[ya:yb, x] = 0.0

        if not kept_any:
            continue

        y_layer_sm = _smooth_finite_1d(y_layer, sigma=max(2.0, w / 160.0))
        y_orig_sub = np.full(w_orig, np.nan, dtype=np.float32)
        for s_i, e_i in _contiguous_finite_runs(y_layer_sm):
            x0 = int(round(s_i / scale))
            x1 = min(w_orig - 1, int(round(e_i / scale)))
            if x1 > x0:
                xs_u = np.linspace(s_i, e_i, x1 - x0 + 1)
                y_orig_sub[x0 : x1 + 1] = np.interp(
                    xs_u, np.arange(s_i, e_i + 1), y_layer_sm[s_i : e_i + 1]
                ) / scale

        valid_u = np.isfinite(y_orig_sub)
        if int(np.sum(valid_u)) < max(16, int(0.08 * w_orig)):
            continue

        y_norm_sub = np.full(w_orig, np.nan, dtype=np.float32)
        y_norm_sub[valid_u] = np.clip(1.0 - (y_orig_sub[valid_u] / float(h_orig)), 0.0, 1.0)
        sub_haze, _ = compute_skyline_haze(img, y_orig_sub)
        hz_fin = sub_haze[np.isfinite(sub_haze)]
        haze_mean = float(np.mean(hz_fin)) if len(hz_fin) > 0 else 0.0

        mean_resp = float(np.mean(path_v[np.isfinite(y_layer)]))
        layers.append(
            {
                "y_orig": y_orig_sub,
                "y_norm": y_norm_sub,
                "coverage_pct": round(float(np.mean(valid_u)) * 100.0, 1),
                "mean_y_norm": round(float(np.nanmean(y_norm_sub)), 4),
                "haze_mean": round(haze_mean, 4),
                "confidence": round(float(np.clip(mean_resp, 0.0, 1.0)), 3),
                "source": "auto",
            }
        )

    # Order from farthest (highest y_norm / closest to main horizon) to closest foreground.
    layers.sort(key=lambda d: -d["mean_y_norm"])
    return layers


def assess_haze_3d_reliability(
    img: np.ndarray,
    y_orig: np.ndarray,
    skyline_haze: np.ndarray,
    is_color: bool,
    cloud_prob: np.ndarray,
    sub_layers: list[dict],
) -> dict:
    """
    Evaluate whether 3D atmospheric haze & multi-layer ridge depth cues are
    physically reliable on this photo and emit transparent warning reasons
    for CLI / Web UI presentation.
    """
    h, w = img.shape[:2]
    fin = np.isfinite(y_orig)
    hz_fin = skyline_haze[np.isfinite(skyline_haze)]
    haze_span = float(np.percentile(hz_fin, 90.0) - np.percentile(hz_fin, 10.0)) if len(hz_fin) >= 8 else 0.0
    haze_p85 = float(np.percentile(hz_fin, 85.0)) if len(hz_fin) >= 8 else 0.0
    haze_std = float(np.std(hz_fin)) if len(hz_fin) >= 8 else 0.0

    gate_span = float(np.clip((haze_span - 0.09) / 0.16, 0.0, 1.0))
    gate_std = float(np.clip((haze_std - 0.035) / 0.065, 0.0, 1.0))
    gate_level = float(np.clip((haze_p85 - 0.38) / 0.22, 0.0, 1.0))
    haze_gate = gate_span * gate_std * gate_level

    scale = min(1.0, 600.0 / float(w))
    ws = max(80, int(round(w * scale)))
    hs = max(60, int(round(h * scale)))
    small = cv2.resize(img, (ws, hs), interpolation=cv2.INTER_AREA) if scale < 0.999 else img
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)

    xs_s = np.linspace(0, w - 1, ws)
    y_s = np.interp(xs_s, np.flatnonzero(fin), y_orig[fin]) * scale if np.any(fin) else np.full(ws, hs * 0.5)
    yg = np.arange(hs, dtype=np.float32)[:, None]
    terr_mask = (yg >= (y_s[None, :] + max(3, int(round(hs * 0.015))))) & (yg <= int(round(hs * 0.84)))
    sky_mask = yg < np.maximum(3.0, y_s[None, :] - max(3, int(round(hs * 0.015))))

    snow_frac = float(np.mean((lab[:, :, 0][terr_mask] > 185.0) & (hsv[:, :, 1][terr_mask] < 42.0))) if np.any(terr_mask) else 0.0
    dark_terr_frac = float(np.mean(lab[:, :, 0][terr_mask] < 58.0)) if np.any(terr_mask) else 0.0
    sky_l_med = float(np.median(lab[:, :, 0][sky_mask])) if np.any(sky_mask) else 150.0
    backlit_score = float(np.clip((dark_terr_frac - 0.25) / 0.45, 0.0, 1.0) * np.clip((sky_l_med - 175.0) / 45.0, 0.0, 1.0))
    cloud_frac = float(np.mean(cloud_prob[fin] > 0.30)) if np.any(fin) else 0.0

    warnings: list[str] = []
    if not is_color:
        warnings.append("Monochrome/grayscale photo: color-based atmospheric haze cues are unavailable.")
    if snow_frac >= 0.22:
        warnings.append(f"Heavy snow cover ({snow_frac * 100:.0f}% of terrain): reduces atmospheric haze and sub-ridge separation.")
    if backlit_score >= 0.35:
        warnings.append("Strong backlighting / dark silhouette terrain: internal foreground ridges are poorly separated.")
    if cloud_frac >= 0.12:
        warnings.append(f"Low horizon cloud bank detected on {cloud_frac * 100:.0f}% of skyline (automatically downweighted).")

    n_sub = len(sub_layers)
    sub_strength = float(max((L["confidence"] * min(1.0, L["coverage_pct"] / 18.0) for L in sub_layers), default=0.0))
    if n_sub == 0 and haze_gate < 0.25 and is_color:
        warnings.append("Weak atmospheric depth separation (flat lighting or single-depth skyline); 2D silhouette carries primary weight.")

    # Compute transparent confidence score in [0, 1]
    if not is_color:
        conf = 0.0
    else:
        raw_signal = max(haze_gate, 0.85 * sub_strength)
        penalty = 0.65 * float(np.clip((snow_frac - 0.18) / 0.25, 0.0, 1.0)) + 0.55 * backlit_score
        conf = float(np.clip(raw_signal * (1.0 - 0.75 * min(1.0, penalty)), 0.0, 1.0))

    reliable = bool(is_color and conf >= 0.30 and snow_frac < 0.32 and backlit_score < 0.55)
    recommended_enabled = bool(is_color and (reliable or n_sub > 0 or haze_gate >= 0.20))

    return {
        "confidence_score": round(conf, 3),
        "reliable": reliable,
        "recommended_enabled": recommended_enabled,
        "warnings": warnings,
        "metrics": {
            "is_color": bool(is_color),
            "haze_span": round(haze_span, 4),
            "haze_p85": round(haze_p85, 4),
            "haze_gate": round(haze_gate, 3),
            "snow_fraction": round(snow_frac, 3),
            "backlit_score": round(backlit_score, 3),
            "cloud_bank_fraction": round(cloud_frac, 3),
            "n_sub_layers": n_sub,
            "sub_layer_coverages": [L["coverage_pct"] for L in sub_layers],
        },
    }


def _sample_polyline_norm(y_norm: np.ndarray, max_points: int = 120) -> list[list[float | None]]:
    """Downsample a 1D normalized ridge array into compact [x_norm, y_norm] polyline segments."""
    w = len(y_norm)
    if w == 0:
        return []
    pts: list[list[float | None]] = []
    runs = _contiguous_finite_runs(y_norm)
    for r_idx, (s_i, e_i) in enumerate(runs):
        if r_idx > 0:
            pts.append([None, None])
        seg_len = e_i - s_i + 1
        n_samp = max(2, min(seg_len, int(round(max_points * (seg_len / float(w)))) + 2))
        xs = np.linspace(s_i, e_i, n_samp)
        ys = np.interp(xs, np.arange(s_i, e_i + 1), y_norm[s_i : e_i + 1])
        for xv, yv in zip(xs, ys):
            pts.append([round(float(xv) / float(max(1, w - 1)), 5), round(float(yv), 5)])
    return pts


def save_ridges_bundle(
    ridges_json_path: Path,
    img_shape: tuple[int, int],
    skyline_norm: np.ndarray,
    skyline_weights: np.ndarray,
    skyline_haze: np.ndarray,
    sub_layers: list[dict],
    haze_3d_report: dict,
    trace_mode: str = "auto",
) -> tuple[Path, Path]:
    """
    Save the unified multi-layer ridge data structure (`ridges.json` + `ridges.npz`)
    shared by auto-extraction, manual tracing, 3_search.py, and the Web UI.
    """
    h, w = img_shape
    ridges_json_path.parent.mkdir(parents=True, exist_ok=True)
    npz_path = ridges_json_path.with_suffix(".npz")

    npz_payload: dict[str, np.ndarray] = {
        "layer_0": skyline_norm.astype(np.float32),
        "weights_0": skyline_weights.astype(np.float32),
        "haze_0": skyline_haze.astype(np.float32),
    }

    fin0 = np.isfinite(skyline_norm)
    hz0_fin = skyline_haze[np.isfinite(skyline_haze)]
    c0 = RIDGE_LAYER_COLORS[0]
    layers_meta: list[dict] = [
        {
            "index": 0,
            "role": "horizon",
            "label": c0["label"],
            "color_hex": c0["hex"],
            "source": "manual" if trace_mode == "manual" else "auto",
            "npz_key": "layer_0",
            "valid_cols": int(np.sum(fin0)),
            "coverage_pct": round(float(np.mean(fin0)) * 100.0, 1),
            "mean_y_norm": round(float(np.nanmean(skyline_norm)), 4) if np.any(fin0) else 0.5,
            "haze_mean": round(float(np.mean(hz0_fin)), 4) if len(hz0_fin) > 0 else 0.0,
            "confidence": round(float(np.mean(skyline_weights[fin0])), 3) if np.any(fin0) else 0.0,
            "polyline_norm": _sample_polyline_norm(skyline_norm),
        }
    ]

    for idx_sub, L in enumerate(sub_layers[: len(RIDGE_LAYER_COLORS) - 1], start=1):
        y_norm_k = np.asarray(L["y_norm"], dtype=np.float32)
        key = f"layer_{idx_sub}"
        npz_payload[key] = y_norm_k
        if "weights" in L and L["weights"] is not None:
            npz_payload[f"weights_{idx_sub}"] = np.asarray(L["weights"], dtype=np.float32)
        col_spec = RIDGE_LAYER_COLORS[idx_sub]
        fink = np.isfinite(y_norm_k)
        layers_meta.append(
            {
                "index": idx_sub,
                "role": "sub_ridge",
                "label": L.get("label", col_spec["label"]),
                "color_hex": L.get("color_hex", col_spec["hex"]),
                "source": L.get("source", "manual" if trace_mode == "manual" else "auto"),
                "npz_key": key,
                "valid_cols": int(np.sum(fink)),
                "coverage_pct": round(float(np.mean(fink)) * 100.0, 1),
                "mean_y_norm": round(float(np.nanmean(y_norm_k)), 4) if np.any(fink) else 0.0,
                "haze_mean": float(L.get("haze_mean", 0.0)),
                "confidence": float(L.get("confidence", 0.85 if trace_mode == "manual" else 0.5)),
                "polyline_norm": _sample_polyline_norm(y_norm_k),
            }
        )

    np.savez_compressed(str(npz_path), **npz_payload)

    meta = {
        "version": 2,
        "image_width": int(w),
        "image_height": int(h),
        "aspect_ratio": round(float(w) / float(max(1, h)), 5),
        "trace_mode": "manual" if trace_mode == "manual" else "auto",
        "npz_file": npz_path.name,
        "haze_3d": haze_3d_report,
        "layers": layers_meta,
    }
    ridges_json_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return ridges_json_path, npz_path


def load_ridges_bundle(ridges_json_path: Path) -> dict:
    """Load `ridges.json` + companion `ridges.npz` into a unified dict with layer arrays."""
    meta = json.loads(ridges_json_path.read_text(encoding="utf-8"))
    npz_path = ridges_json_path.parent / meta.get("npz_file", ridges_json_path.with_suffix(".npz").name)
    layers_out: list[dict] = []
    with np.load(str(npz_path)) as zf:
        for layer_meta in meta.get("layers", []):
            key = layer_meta["npz_key"]
            if key not in zf:
                continue
            item = dict(layer_meta)
            item["y_norm"] = zf[key].astype(np.float32)
            wkey = f"weights_{layer_meta['index']}"
            if wkey in zf:
                item["weights"] = zf[wkey].astype(np.float32)
            hkey = f"haze_{layer_meta['index']}"
            if hkey in zf:
                item["haze"] = zf[hkey].astype(np.float32)
            layers_out.append(item)
    meta["layers_data"] = layers_out
    return meta


def draw_debug_image(
    img: np.ndarray,
    y_orig: np.ndarray,
    sub_layers: list[dict] | None = None,
) -> np.ndarray:
    """Draw the main red skyline and optional multi-layer sub-ridges on top of the photo."""
    h, w = img.shape[:2]
    debug_img = img.copy()

    thickness = max(3, int(round(max(h, w) / 300.0)))
    if sub_layers:
        sub_th = max(2, thickness - 1)
        for idx_sub, L in enumerate(sub_layers[: len(RIDGE_LAYER_COLORS) - 1], start=1):
            arr = L.get("y_orig")
            if arr is None and "y_norm" in L:
                yn = np.asarray(L["y_norm"], dtype=np.float32)
                arr = np.where(np.isfinite(yn), (1.0 - yn) * float(h), np.nan)
            if arr is None:
                continue
            col_bgr = RIDGE_LAYER_COLORS[idx_sub]["bgr"]
            for s_i, e_i in _contiguous_finite_runs(arr):
                if e_i - s_i >= 1:
                    xs = np.arange(s_i, e_i + 1, dtype=np.int32)
                    ys = np.clip(np.round(arr[s_i : e_i + 1]).astype(np.int32), 0, h - 1)
                    pts = np.stack([xs, ys], axis=1).reshape(-1, 1, 2)
                    cv2.polylines(debug_img, [pts], isClosed=False, color=(0, 0, 0), thickness=sub_th + 2, lineType=cv2.LINE_AA)
                    cv2.polylines(debug_img, [pts], isClosed=False, color=col_bgr, thickness=sub_th, lineType=cv2.LINE_AA)

    for s_i, e_i in _contiguous_finite_runs(y_orig):
        if e_i - s_i >= 1:
            xs = np.arange(s_i, e_i + 1, dtype=np.int32)
            ys = np.clip(np.round(y_orig[s_i : e_i + 1]).astype(np.int32), 0, h - 1)
            pts = np.stack([xs, ys], axis=1).reshape(-1, 1, 2)
            cv2.polylines(debug_img, [pts], isClosed=False, color=(0, 0, 0), thickness=thickness + 2, lineType=cv2.LINE_AA)
            cv2.polylines(debug_img, [pts], isClosed=False, color=(0, 0, 255), thickness=thickness, lineType=cv2.LINE_AA)

    return debug_img


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 1: Extract the 1D mountain skyline from a 2D photo without AI."
    )
    parser.add_argument(
        "image",
        type=str,
        help="Path to input mountain photo (e.g. photo.jpg).",
    )
    parser.add_argument(
        "--blur",
        type=int,
        default=5,
        help="Gaussian blur kernel size (default: 5). Increase for clouds or noise.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=(
            "Manual sensitivity threshold 0-255 (default: automatic Otsu). "
            "Increase for hazy skies, decrease for dark clouds."
        ),
    )
    parser.add_argument(
        "--method",
        choices=["hybrid", "threshold", "edge"],
        default="hybrid",
        help="Detection method (default: hybrid). Use 'edge' for snowy peaks against white sky.",
    )
    parser.add_argument(
        "--channel",
        choices=["auto", "blue", "gray", "lab_l"],
        default="auto",
        help="Color channel for sky separation (default: auto).",
    )
    parser.add_argument(
        "--edge-weight",
        type=float,
        default=0.42,
        help="Edge strength weight in hybrid mode, 0.0-1.0 (default: 0.42).",
    )
    parser.add_argument(
        "--smoothness",
        type=float,
        default=0.35,
        help="Continuity penalty for vertical jumps in DP (default: 0.35).",
    )
    parser.add_argument(
        "--max-step",
        type=int,
        default=4,
        help="Maximum vertical pixel step per column in DP (default: 4).",
    )
    parser.add_argument(
        "--manual",
        action="store_true",
        help="Open an interactive OpenCV window to manually trace the mountain ridge by clicking points.",
    )
    parser.add_argument(
        "--snap",
        type=int,
        default=0,
        help="Optional local edge-snap radius in pixels for --manual mode (default: 0 = exact clicks; e.g. 8).",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=1200,
        help="Maximum working width during detection, 0 = original resolution (default: 1200).",
    )
    parser.add_argument(
        "--min-sky",
        type=float,
        default=0.02,
        help="Top margin fraction to ignore (default: 0.02).",
    )
    parser.add_argument(
        "--max-sky",
        type=float,
        default=0.95,
        help="Bottom margin fraction limit for horizon search (default: 0.95).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="skyline.npy",
        help="Output file for the normalized 1D skyline (default: skyline.npy).",
    )
    parser.add_argument(
        "--weights-output",
        type=str,
        default=None,
        help="Output file for per-column confidence weights (default: <output_dir>/skyline_weights.npy).",
    )
    parser.add_argument(
        "--haze-output",
        type=str,
        default=None,
        help="Output file for 1D atmospheric haze index (default: <output_dir>/skyline_haze.npy).",
    )
    parser.add_argument(
        "--ridges-output",
        type=str,
        default=None,
        help="Output JSON for multi-layer ridge bundle + 3D haze report (default: <output_dir>/ridges.json).",
    )
    parser.add_argument(
        "--max-sub-layers",
        type=int,
        default=4,
        help="Maximum number of internal foreground/midground sub-ridge layers to auto-extract (default: 4; 0 disables).",
    )
    parser.add_argument(
        "--trace-mode",
        choices=["auto", "manual"],
        default=None,
        help="Record trace precision mode in ridges.json (default: manual if --manual else auto).",
    )
    parser.add_argument(
        "--debug",
        type=str,
        default="debug_skyline.png",
        help="Output file for the visual verification image (default: debug_skyline.png).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    img_path = Path(args.image)

    if not img_path.is_file():
        print(f"Error: image file not found: {img_path}", file=sys.stderr)
        return 1
    if not (0.0 <= args.min_sky < args.max_sky <= 1.0):
        print("Error: --min-sky must be less than --max-sky within [0.0, 1.0].", file=sys.stderr)
        return 1

    img = load_image_bgr(img_path)
    if img is None:
        print(f"Error: could not decode image: {img_path}", file=sys.stderr)
        return 1

    if args.manual:
        manual_res = run_manual_trace(img, initial_snap=args.snap)
        if manual_res is None:
            print("Manual trace cancelled.", file=sys.stderr)
            return 2
        y_orig, skyline_norm, n_pts = manual_res
        method_label = f"manual ({n_pts} clicked points)"
    else:
        y_orig, skyline_norm, used_t = extract_skyline(
            img,
            blur=args.blur,
            threshold=args.threshold,
            method=args.method,
            channel=args.channel,
            edge_weight=args.edge_weight,
            smoothness=args.smoothness,
            max_step=args.max_step,
            max_width=args.max_width,
            min_sky=args.min_sky,
            max_sky=args.max_sky,
        )
        t_str = f"{used_t:.1f}" if used_t >= 0 else "auto"
        method_label = f"{args.method} (channel={args.channel}, blur={make_odd(args.blur)}, threshold={t_str})"

    out_path = Path(args.output)
    weights_path = (
        Path(args.weights_output)
        if args.weights_output
        else out_path.with_name(f"{out_path.stem}_weights.npy")
    )
    haze_path = (
        Path(args.haze_output)
        if args.haze_output
        else out_path.with_name(f"{out_path.stem}_haze.npy")
    )
    ridges_path = (
        Path(args.ridges_output)
        if args.ridges_output
        else out_path.with_name("ridges.json")
    )
    debug_path = Path(args.debug)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    haze_path.parent.mkdir(parents=True, exist_ok=True)
    ridges_path.parent.mkdir(parents=True, exist_ok=True)
    debug_path.parent.mkdir(parents=True, exist_ok=True)

    cloud_prob = detect_horizon_cloud_bank(img, y_orig)
    skyline_weights = compute_skyline_weights(img, y_orig, cloud_prob=cloud_prob)
    skyline_haze, is_color = compute_skyline_haze(img, y_orig)
    sub_layers = extract_sub_ridges(img, y_orig, max_layers=max(0, int(args.max_sub_layers)))
    haze_3d_report = assess_haze_3d_reliability(
        img, y_orig, skyline_haze, is_color, cloud_prob, sub_layers
    )
    trace_mode = args.trace_mode if args.trace_mode else ("manual" if args.manual else "auto")

    np.save(str(out_path), skyline_norm)
    np.save(str(weights_path), skyline_weights)
    np.save(str(haze_path), skyline_haze)
    save_ridges_bundle(
        ridges_path,
        img.shape[:2],
        skyline_norm,
        skyline_weights,
        skyline_haze,
        sub_layers,
        haze_3d_report,
        trace_mode=trace_mode,
    )

    debug_img = draw_debug_image(img, y_orig, sub_layers=sub_layers)
    if not cv2.imwrite(str(debug_path), debug_img):
        print(f"Error: could not save debug image: {debug_path}", file=sys.stderr)
        return 1

    h, w = img.shape[:2]
    exif_info = extract_exif_fov(img_path, w, h)
    print(f"Photo      : {img_path} ({w}x{h} px)")
    print(f"Method     : {method_label}")
    if exif_info is not None:
        cam_note = f" [{exif_info['camera']}]" if exif_info["camera"] else ""
        print(
            f"EXIF       : {exif_info['f35_mm']:.0f}mm (35mm eq.){cam_note} -> "
            f"HFOV {exif_info['hfov_deg']:.1f} deg (suggested FOVs: {exif_info['fovs_str']})"
        )
    else:
        print("EXIF       : No EXIF focal length found in photo.")
    n_valid = int(np.sum(np.isfinite(skyline_norm)))
    col_desc = f"{n_valid}/{len(skyline_norm)}" if n_valid < len(skyline_norm) else f"{len(skyline_norm)}"
    print(
        f"Skyline    : {col_desc} columns | "
        f"height min={float(np.nanmin(skyline_norm)):.3f}, max={float(np.nanmax(skyline_norm)):.3f}"
    )
    w_fin = skyline_weights[np.isfinite(skyline_norm)]
    hz_fin = skyline_haze[np.isfinite(skyline_haze)]
    haze_desc = (
        f"span={float(np.percentile(hz_fin, 90) - np.percentile(hz_fin, 10)):.3f} (color)"
        if (is_color and len(hz_fin) >= 4)
        else "grayscale/flat"
    )
    print(
        f"3D cues    : weights mean={float(np.mean(w_fin)):.2f} "
        f"(min={float(np.min(w_fin)):.2f}, max={float(np.max(w_fin)):.2f}) | "
        f"haze {haze_desc} | sub_layers={len(sub_layers)} | "
        f"haze_3d_conf={haze_3d_report['confidence_score']:.2f} "
        f"({'reliable' if haze_3d_report['reliable'] else 'caution'})"
    )
    for warn in haze_3d_report["warnings"]:
        print(f"3D warning : {warn}")
    print(f"Saved      : {out_path}, {weights_path.name}, {haze_path.name}, {ridges_path.name} & {debug_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
