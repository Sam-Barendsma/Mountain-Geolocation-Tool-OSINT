#!/usr/bin/env python3
"""
Local EXIF Inspector & Triage Module for Mountain OSINT.

100% offline — zero network requests, zero AI/ML dependencies.
Parses image EXIF metadata with Pillow and structures findings into:
  1. GPS Coordinates (strictly informational, never used to constrain DEM search)
  2. Actionable Signals (camera/lens FOV with crop detection, compass bearing,
     astronomical polar-night daylight check, opt-in timezone longitude band)
  3. Other / Forensic EXIF tags (collapsed table for manual analyst triage)
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

try:
    from PIL import ExifTags, Image as PILImage, ImageOps
except Exception:  # pragma: no cover
    PILImage = None
    ExifTags = None
    ImageOps = None


# ---------------------------------------------------------------------------
# Local Camera / Smartphone / Sensor Lookup Tables (100% offline)
# ---------------------------------------------------------------------------

# Multi-lens smartphones & drones: list of (model_patterns, display_name, lenses)
# Each lens: (physical_fl_mm, f35_equiv_mm, lens_label, tolerance_mm)
DEVICE_LENS_TABLE: list[tuple[tuple[str, ...], str, list[tuple[float, float, str, float]]]] = [
    # Samsung Galaxy S25 Ultra
    (
        ("sm-s938", "galaxy s25 ultra", "s25 ultra"),
        "Samsung Galaxy S25 Ultra",
        [
            (2.2, 13.0, "0.6x ultra-wide", 0.45),
            (6.3, 23.0, "1x wide", 0.6),
            (7.9, 69.0, "3x telephoto", 0.8),
            (18.6, 115.0, "5x periscope", 1.8),
        ],
    ),
    # Samsung Galaxy S24 Ultra
    (
        ("sm-s928", "galaxy s24 ultra", "s24 ultra"),
        "Samsung Galaxy S24 Ultra",
        [
            (2.2, 13.0, "0.6x ultra-wide", 0.45),
            (6.3, 23.0, "1x wide", 0.6),
            (7.9, 69.0, "3x telephoto", 0.8),
            (18.6, 115.0, "5x periscope", 1.8),
        ],
    ),
    # Samsung Galaxy S23 Ultra
    (
        ("sm-s918", "galaxy s23 ultra", "s23 ultra"),
        "Samsung Galaxy S23 Ultra",
        [
            (2.2, 13.0, "0.6x ultra-wide", 0.45),
            (6.3, 23.0, "1x wide", 0.6),
            (7.9, 69.0, "3x telephoto", 0.8),
            (27.2, 230.0, "10x periscope", 2.5),
        ],
    ),
    # Samsung Galaxy S22 Ultra
    (
        ("sm-s908", "galaxy s22 ultra", "s22 ultra"),
        "Samsung Galaxy S22 Ultra",
        [
            (2.2, 13.0, "0.6x ultra-wide", 0.45),
            (6.4, 23.0, "1x wide", 0.6),
            (7.9, 69.0, "3x telephoto", 0.8),
            (27.2, 230.0, "10x periscope", 2.5),
        ],
    ),
    # Samsung Galaxy S22 / S23 / S24 / S25 (base & Plus)
    (
        (
            "sm-s901", "sm-s906", "sm-s911", "sm-s916",
            "sm-s921", "sm-s926", "sm-s931", "sm-s936",
            "galaxy s22", "galaxy s23", "galaxy s24", "galaxy s25",
        ),
        "Samsung Galaxy S22-S25",
        [
            (2.2, 13.0, "0.6x ultra-wide", 0.45),
            (5.4, 23.0, "1x wide", 0.65),
            (7.0, 69.0, "3x telephoto", 0.8),
        ],
    ),
    # Apple iPhone 16 Pro / 16 Pro Max
    (
        ("iphone 16 pro",),
        "Apple iPhone 16 Pro",
        [
            (2.22, 13.0, "0.5x ultra-wide", 0.45),
            (6.77, 24.0, "1x main", 0.6),
            (15.66, 120.0, "5x tetraprism", 1.5),
        ],
    ),
    # Apple iPhone 15 Pro Max
    (
        ("iphone 15 pro max",),
        "Apple iPhone 15 Pro Max",
        [
            (2.22, 13.0, "0.5x ultra-wide", 0.45),
            (6.77, 24.0, "1x main", 0.6),
            (15.66, 120.0, "5x tetraprism", 1.5),
        ],
    ),
    # Apple iPhone 15 Pro
    (
        ("iphone 15 pro",),
        "Apple iPhone 15 Pro",
        [
            (2.22, 13.0, "0.5x ultra-wide", 0.45),
            (6.77, 24.0, "1x main", 0.6),
            (9.0, 77.0, "3x telephoto", 0.8),
        ],
    ),
    # Apple iPhone 14 Pro / 14 Pro Max
    (
        ("iphone 14 pro",),
        "Apple iPhone 14 Pro",
        [
            (2.22, 13.0, "0.5x ultra-wide", 0.45),
            (6.86, 24.0, "1x main", 0.6),
            (9.0, 77.0, "3x telephoto", 0.8),
        ],
    ),
    # Apple iPhone 13 Pro / 13 Pro Max
    (
        ("iphone 13 pro",),
        "Apple iPhone 13 Pro",
        [
            (1.57, 13.0, "0.5x ultra-wide", 0.4),
            (5.7, 26.0, "1x main", 0.6),
            (9.0, 77.0, "3x telephoto", 0.8),
        ],
    ),
    # Apple iPhone 13 / 14 / 15 / 16 (non-Pro)
    (
        ("iphone 16", "iphone 15", "iphone 14", "iphone 13"),
        "Apple iPhone 13-16",
        [
            (1.54, 13.0, "0.5x ultra-wide", 0.5),
            (5.96, 26.0, "1x main", 0.9),
        ],
    ),
    # Google Pixel 9 Pro / 9 Pro XL
    (
        ("pixel 9 pro",),
        "Google Pixel 9 Pro",
        [
            (1.95, 13.0, "0.5x ultra-wide", 0.45),
            (6.9, 24.0, "1x wide", 0.6),
            (18.0, 113.0, "5x telephoto", 1.6),
        ],
    ),
    # Google Pixel 8 Pro
    (
        ("pixel 8 pro",),
        "Google Pixel 8 Pro",
        [
            (1.95, 13.0, "0.5x ultra-wide", 0.45),
            (6.9, 25.0, "1x wide", 0.6),
            (18.0, 113.0, "5x telephoto", 1.6),
        ],
    ),
    # Google Pixel 7 Pro
    (
        ("pixel 7 pro",),
        "Google Pixel 7 Pro",
        [
            (1.95, 14.0, "0.5x ultra-wide", 0.45),
            (6.81, 25.0, "1x wide", 0.6),
            (19.0, 120.0, "5x telephoto", 1.6),
        ],
    ),
    # Google Pixel 7 / 8 / 9 (non-Pro)
    (
        ("pixel 9", "pixel 8", "pixel 7"),
        "Google Pixel 7-9",
        [
            (1.95, 14.0, "0.7x ultra-wide", 0.45),
            (6.81, 25.0, "1x wide", 0.6),
        ],
    ),
    # GoPro HERO 9-13 Black
    (
        ("hero13", "hero12", "hero11", "hero10", "hero9", "gopro"),
        "GoPro HERO",
        [
            (2.92, 16.0, "wide action lens", 0.8),
        ],
    ),
    # DJI Mavic 3 / Air 3 / Mini 3 / Mini 4
    (
        ("l2d-20c", "mavic 3", "fc8282", "fc8482", "air 3", "fc3582", "fc3682", "mini 3", "mini 4", "dji"),
        "DJI Aerial Camera",
        [
            (6.72, 24.0, "1x wide (1/1.3\")", 0.7),
            (12.29, 24.0, "1x wide (4/3\")", 0.9),
            (19.35, 70.0, "3x medium tele", 1.5),
            (36.0, 166.0, "7x tele", 2.5),
        ],
    ),
]

# Sensor crop-factor lookup for interchangeable-lens & compact cameras when
# FocalLengthIn35mmFilm is absent: (regex_pattern, crop_factor, sensor_label)
SENSOR_CROP_TABLE: list[tuple[str, float, str]] = [
    # Full-Frame (1.0x)
    (
        r"\b(ilce-7\w*|ilce-9\w*|ilce-1\w*|dsc-rx1\w*|a7\w*|a9\w*)\b|"
        r"\b(eos\s*r[13568]\b|eos\s*r\b|eos\s*rp\b|eos\s*5d\w*|eos\s*6d\w*|eos-1d\w*)\b|"
        r"\b(nikon\s*z\s*[56789]\w*|nikon\s*z\s*f\b|nikon\s*d(?:750|780|800|810|850|610|600|5|6)\b)\b|"
        r"\b(dc-s[15]\w*|leica\s*(?:m\d+|q\d*|sl\d*)|sigma\s*fp)\b",
        1.0,
        "Full-Frame (1.0x)",
    ),
    # Canon APS-C (1.6x)
    (
        r"\b(eos\s*r(?:7|10|50|100)\b|eos\s*m\d+\w*|eos\s*(?:7d|70d|77d|80d|90d|200d|250d|750d|800d|850d|1300d|2000d|4000d)\w*|rebel\s*\w+)\b",
        1.6,
        "Canon APS-C (1.6x)",
    ),
    # Standard APS-C (1.5x): Sony, Fujifilm, Nikon DX, Ricoh GR, Pentax
    (
        r"\b(ilce-6\d{3}|zv-e10\w*|nex-\w+)\b|"
        r"\b(x-t\d+\w*|x-s\d+\w*|x-e\d+\w*|x-h\d+\w*|x-pro\d+|x100\w*)\b|"
        r"\b(nikon\s*z\s*(?:50|30|fc)\b|nikon\s*d(?:3\d{3}|5\d{3}|7\d{3}|500)\b)\b|"
        r"\b(gr\s*iii\w*|gr\s*ii\b|pentax\s*k-\d+|pentax\s*kp)\b",
        1.5,
        "APS-C (1.5x)",
    ),
    # Micro Four Thirds (2.0x)
    (
        r"\b(om-[15]\w*|e-m\d+\w*|pen-f|dmc-g\w*|dc-g\w*|dc-gh\w*)\b",
        2.0,
        "Micro Four Thirds (2.0x)",
    ),
    # 1-inch compact cameras (2.7x)
    (
        r"\b(dsc-rx100\w*|dsc-rx10\w*|zv-1\w*|powershot\s*g[579]\s*x\w*|dmc-lx10\w*|dc-tz\d+|dmc-zs\d+)\b",
        2.7,
        "1-inch Sensor (2.7x)",
    ),
]

EDITING_SOFTWARE_KEYWORDS = (
    "photoshop",
    "lightroom",
    "snapseed",
    "gimp",
    "darktable",
    "rawtherapee",
    "affinity",
    "capture one",
    "pixelmator",
    "photomator",
    "canva",
    "pixlr",
    "paint.net",
    "imagemagick",
    "vsco",
    "polarr",
    "luminar",
    "acdsee",
    "fotor",
    "photoscape",
    "faststone",
    "irfanview",
    "preview",
    "photos ",
    "editor",
)

GPS_WARNING_TEXT = (
    "Informational only — never used to constrain DEM search "
    "(EXIF GPS is trivial to spoof or stale)."
)
CROP_WARNING_TEXT = "Possible crop detected — EXIF FOV may be wider than frame"
COMPASS_NOTE_TEXT = (
    "Phone magnetometers can drift or be spoofed; ±45° margin applied."
)
TIMEZONE_NOTE_TEXT = (
    "Opt-in only — travelers frequently leave camera clocks on their home timezone."
)

# Tags excluded from the collapsed forensic table (binary blobs or internal offsets)
_SKIP_FORENSIC_TAGS = {
    "MakerNote",
    "PrintImageMatching",
    "ExifOffset",
    "GPSInfo",
    "ExifInteroperabilityOffset",
    "InteroperabilityOffset",
    "JPEGInterchangeFormat",
    "JPEGInterchangeFormatLength",
    "InterColorProfile",
    "Padding",
    "OffsetSchema",
    "ComponentsConfiguration",
    "FileSource",
    "SceneType",
    "CFAPattern",
}

_PRIORITY_FORENSIC_ORDER = [
    "Make",
    "Model",
    "LensMake",
    "LensModel",
    "Software",
    "DateTimeOriginal",
    "DateTimeDigitized",
    "DateTime",
    "OffsetTimeOriginal",
    "OffsetTime",
    "ExposureTime",
    "FNumber",
    "ISOSpeedRatings",
    "PhotographicSensitivity",
    "FocalLength",
    "FocalLengthIn35mmFilm",
    "DigitalZoomRatio",
    "ExifImageWidth",
    "ExifImageHeight",
    "Orientation",
    "ColorSpace",
    "WhiteBalance",
    "ExposureBiasValue",
    "MeteringMode",
    "ExposureProgram",
    "Flash",
    "Artist",
    "Copyright",
    "ImageDescription",
]

CARDINAL_16 = (
    "N", "NNE", "NE", "ENE",
    "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW",
    "W", "WNW", "NW", "NNW",
)


# ---------------------------------------------------------------------------
# Low-level EXIF value helpers
# ---------------------------------------------------------------------------

def _to_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, tuple) and len(val) == 2:
        try:
            num, den = float(val[0]), float(val[1])
            if den == 0.0:
                return None
            f = num / den
            return f if math.isfinite(f) else None
        except (TypeError, ValueError):
            return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _to_int(val: Any) -> int | None:
    f = _to_float(val)
    if f is None:
        return None
    return int(round(f))


def _to_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bytes):
        for enc in ("utf-8", "latin-1"):
            try:
                return val.decode(enc, errors="ignore").replace("\x00", "").strip()
            except Exception:
                continue
        return ""
    return str(val).replace("\x00", "").strip()


def _dms_to_decimal(dms: Any, ref: Any) -> float | None:
    if not isinstance(dms, (tuple, list)) or len(dms) != 3:
        return None
    d = _to_float(dms[0])
    m = _to_float(dms[1])
    s = _to_float(dms[2])
    if d is None or m is None or s is None:
        return None
    dec = abs(d) + (m / 60.0) + (s / 3600.0)
    if d < 0:
        dec = -dec
    ref_s = _to_str(ref).upper()
    if ref_s in ("S", "W"):
        dec = -abs(dec)
    elif ref_s in ("N", "E"):
        dec = abs(dec)
    return dec if math.isfinite(dec) else None


def _bearing_to_cardinal(deg: float) -> str:
    idx = int(round((deg % 360.0) / 22.5)) % 16
    return CARDINAL_16[idx]


# ---------------------------------------------------------------------------
# Camera / Lens Lookup & FOV Estimation
# ---------------------------------------------------------------------------

def lookup_device_lens(
    make: str,
    model: str,
    lens_model: str,
    physical_fl: float | None,
    f35_tag: float | None,
) -> dict[str, Any] | None:
    """Match a camera/smartphone against the local offline lens & sensor table."""
    combined = f"{make} {model} {lens_model}".lower()
    if not combined.strip():
        return None

    for patterns, display_name, lenses in DEVICE_LENS_TABLE:
        if any(pat in combined for pat in patterns):
            # 1. Prefer physical focal length match if available
            if physical_fl is not None and physical_fl > 0.0:
                best_lens = None
                best_diff = 1e9
                for phys_mm, eq35_mm, label, tol_mm in lenses:
                    diff = abs(physical_fl - phys_mm)
                    if diff <= tol_mm and diff < best_diff:
                        best_diff = diff
                        best_lens = (phys_mm, eq35_mm, label)
                if best_lens is not None:
                    return {
                        "device": display_name,
                        "lens_label": best_lens[2],
                        "f35_mm": best_lens[1],
                        "source": "device_lens_table",
                    }
            # 2. Match by 35mm-eq tag if physical focal length was omitted
            if f35_tag is not None and f35_tag > 0.0:
                best_lens = None
                best_rel = 1e9
                for phys_mm, eq35_mm, label, _ in lenses:
                    rel = abs(f35_tag - eq35_mm) / max(1.0, eq35_mm)
                    if rel <= 0.16 and rel < best_rel:
                        best_rel = rel
                        best_lens = (phys_mm, eq35_mm, label)
                if best_lens is not None:
                    return {
                        "device": display_name,
                        "lens_label": best_lens[2],
                        "f35_mm": best_lens[1],
                        "source": "device_lens_table",
                    }
            break

    # 3. Sensor crop-factor table for DSLR / mirrorless / compact cameras
    if physical_fl is not None and physical_fl > 0.0:
        for regex_pat, crop_factor, sensor_label in SENSOR_CROP_TABLE:
            if re.search(regex_pat, combined):
                f35_calc = physical_fl * crop_factor
                if 5.0 <= f35_calc <= 2000.0:
                    return {
                        "device": f"{make} {model}".strip() or sensor_label,
                        "lens_label": sensor_label,
                        "f35_mm": f35_calc,
                        "crop_factor": crop_factor,
                        "source": "sensor_crop_table",
                    }
    return None


def _detect_crop_or_edit(
    width: int,
    height: int,
    exif_w: int | None,
    exif_h: int | None,
    software: str,
) -> tuple[bool, list[str]]:
    """Detect likely image cropping or post-processing that invalidates EXIF FOV."""
    reasons: list[str] = []

    if exif_w and exif_h and exif_w > 0 and exif_h > 0 and width > 0 and height > 0:
        actual_long = max(width, height)
        actual_short = min(width, height)
        exif_long = max(exif_w, exif_h)
        exif_short = min(exif_w, exif_h)

        actual_ar = actual_short / float(actual_long)
        exif_ar = exif_short / float(exif_long)
        ar_rel_diff = abs(actual_ar - exif_ar) / max(1e-6, exif_ar)

        if ar_rel_diff > 0.04:
            reasons.append(
                f"Aspect ratio ({width}x{height}) differs from EXIF dimensions ({exif_w}x{exif_h})"
            )
        elif actual_long < exif_long - 4 or actual_short < exif_short - 4:
            # Actual image is smaller than ExifImageWidth/Height (could be proportional crop)
            reasons.append(
                f"Resolution ({width}x{height}) is smaller than EXIF dimensions ({exif_w}x{exif_h})"
            )

    sw_low = software.lower().strip()
    if sw_low:
        for kw in EDITING_SOFTWARE_KEYWORDS:
            if kw in sw_low:
                reasons.append(f"Edited with {software}")
                break

    return bool(reasons), reasons


def _compute_fov_band(f35_mm: float, width: int, height: int) -> tuple[float, list[int], str]:
    """
    Compute horizontal FOV (deg) from the 35mm-equivalent diagonal (43.2666 mm)
    and true photo aspect ratio, capped at 36.0 mm horizontal width because
    widescreen modes (16:9, 18.5:9) crop vertically from a 3:2 or 4:3 sensor.
    Uses finer 2-degree steps around the EXIF estimate so the true lens FOV
    never falls between coarse 5-degree steps.
    """
    w = float(max(1, width))
    h = float(max(1, height))
    diag = math.hypot(w, h)
    orientation = "landscape" if width >= height else "portrait"

    # Full-frame 35mm diagonal is hypot(36, 24) = 43.2666153 mm.
    # For 4:3 landscape this gives 34.61 mm (~73.9 deg at 23 mm eq.);
    # for 3:2 landscape it gives 36.00 mm; for wider crops (> 3:2) cap at 36.0 mm.
    sensor_w_mm = min(36.0, 43.2666 * (w / diag))
    hfov_deg = math.degrees(2.0 * math.atan(sensor_w_mm / (2.0 * f35_mm)))
    center = int(round(hfov_deg))

    offsets = (-2, -1, 0, 1, 2) if center < 15 else (-4, -2, 0, 2, 4)
    fov_list = sorted({max(6, min(120, center + d)) for d in offsets})
    return float(hfov_deg), fov_list, orientation


# ---------------------------------------------------------------------------
# Offline Astronomy: Daylight & Polar-Night Check + Timezone Longitude Band
# ---------------------------------------------------------------------------

def solar_declination_deg(day_of_year: int) -> float:
    """
    Spencer (1971) offline approximation of solar declination in degrees
    (accurate within ~0.05 deg across the entire year).
    """
    n = max(1, min(366, int(day_of_year)))
    gamma = (2.0 * math.pi / 365.0) * (n - 1)
    decl_rad = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.00148 * math.sin(3.0 * gamma)
    )
    return math.degrees(decl_rad)


def max_solar_elevation_for_range(lat_min: float, lat_max: float, decl_deg: float) -> float:
    """
    Highest possible solar noon elevation (degrees) anywhere inside [lat_min, lat_max].
    Uses the latitude closest to the subsolar latitude so sunlit edges are never falsely excluded.
    """
    lo = min(lat_min, lat_max)
    hi = max(lat_min, lat_max)
    best_lat = min(max(decl_deg, lo), hi)
    return 90.0 - abs(best_lat - decl_deg)


def estimate_daylight_from_image(img_bgr: np.ndarray | None) -> tuple[bool | None, float | None]:
    """
    Simple classical pixel heuristic (no AI) on the top 25% sky band.
    Returns (is_daylight, p75_luma_0_to_255).
    """
    if img_bgr is None or img_bgr.size == 0:
        return None, None
    h = img_bgr.shape[0]
    top_h = max(1, int(round(h * 0.25)))
    band = img_bgr[:top_h]
    if band.ndim == 3 and band.shape[2] >= 3:
        # Standard Rec.601 luminance from BGR
        luma = (
            0.114 * band[:, :, 0].astype(np.float32)
            + 0.587 * band[:, :, 1].astype(np.float32)
            + 0.299 * band[:, :, 2].astype(np.float32)
        )
    else:
        luma = band.astype(np.float32)
    p75 = float(np.percentile(luma, 75))
    mean_v = float(np.mean(luma))
    is_daylight = (p75 >= 85.0) or (mean_v >= 65.0)
    return is_daylight, round(p75, 1)


def parse_exif_datetime(raw: str) -> datetime | None:
    s = raw.strip()
    if not s:
        return None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(s[:19], fmt)
        except ValueError:
            continue
    return None


def parse_utc_offset(raw: str) -> tuple[str, float] | None:
    s = raw.strip().upper()
    if not s:
        return None
    if s == "Z":
        return "+00:00", 0.0
    m = re.fullmatch(r"([+-])(\d{2}):?(\d{2})", s)
    if not m:
        return None
    sign = 1.0 if m.group(1) == "+" else -1.0
    hh = int(m.group(2))
    mm = int(m.group(3))
    if hh > 14 or mm >= 60:
        return None
    hours = sign * (hh + mm / 60.0)
    if not (-12.0 <= hours <= 14.0):
        return None
    canonical = f"{m.group(1)}{hh:02d}:{mm:02d}"
    return canonical, hours


def _angular_interval_distance_deg(center_lon: float, lon_min: float, lon_max: float) -> float:
    """Minimum angular distance in degrees between center_lon and [lon_min, lon_max] on a 360° circle."""
    # Sample endpoints and midpoint; also check if center lies directly inside interval
    def wrap180(x: float) -> float:
        return ((x + 180.0) % 360.0) - 180.0

    c = wrap180(center_lon)
    if lon_min <= c <= lon_max:
        return 0.0
    if lon_min <= c + 360.0 <= lon_max or lon_min <= c - 360.0 <= lon_max:
        return 0.0
    d_lo = abs(wrap180(c - lon_min))
    d_hi = abs(wrap180(c - lon_max))
    return min(d_lo, d_hi)


def evaluate_catalog_polar_night(
    day_of_year: int,
    catalog: list[dict[str, Any]],
) -> tuple[float, list[dict[str, Any]]]:
    """Return (solar_declination_deg, list of ranges in polar night on day_of_year)."""
    decl = solar_declination_deg(day_of_year)
    excluded: list[dict[str, Any]] = []
    for entry in catalog:
        lat_min = float(entry["lat_min"])
        lat_max = float(entry["lat_max"])
        max_elev = max_solar_elevation_for_range(lat_min, lat_max, decl)
        if max_elev < 0.0:
            excluded.append(
                {
                    "name": entry["name"],
                    "region": entry.get("region", ""),
                    "max_sun_elev_deg": round(max_elev, 1),
                    "reason": f"Polar night (max sun {max_elev:.1f}°)",
                }
            )
    return round(decl, 2), excluded


def evaluate_catalog_timezone_band(
    offset_hours: float,
    catalog: list[dict[str, Any]],
    half_band_deg: float = 30.0,
) -> tuple[float, list[str], list[dict[str, Any]]]:
    """
    Return (lon_center, matching_names, excluded_entries) for an opt-in UTC offset.
    Uses a generous ±30° (±2h) longitude band to tolerate DST and political zones.
    """
    raw_center = offset_hours * 15.0
    lon_center = ((raw_center + 180.0) % 360.0) - 180.0
    matching: list[str] = []
    excluded: list[dict[str, Any]] = []
    for entry in catalog:
        lon_min = float(entry["lon_min"])
        lon_max = float(entry["lon_max"])
        dist = _angular_interval_distance_deg(lon_center, lon_min, lon_max)
        if dist <= half_band_deg:
            matching.append(entry["name"])
        else:
            excluded.append(
                {
                    "name": entry["name"],
                    "region": entry.get("region", ""),
                    "reason": f"Outside UTC{offset_hours:+g} longitude band ({lon_center:+.0f}° ±{half_band_deg:.0f}°)",
                }
            )
    return round(lon_center, 1), matching, excluded


# ---------------------------------------------------------------------------
# Forensic Tag Formatting (Category 3)
# ---------------------------------------------------------------------------

def _format_forensic_value(tag_name: str, val: Any) -> str | None:
    if val is None or isinstance(val, dict):
        return None
    if isinstance(val, bytes):
        if len(val) > 64:
            return None
        s = _to_str(val)
        if not s or not all(32 <= ord(ch) < 127 or ch in "\t\n\r" for ch in s):
            return None
        return s[:160]

    if tag_name == "ExposureTime":
        f = _to_float(val)
        if f is not None and f > 0:
            if f < 0.5:
                return f"1/{int(round(1.0 / f))} s"
            return f"{f:.2f} s"
    elif tag_name == "FNumber":
        f = _to_float(val)
        if f is not None and f > 0:
            return f"f/{f:.1f}"
    elif tag_name == "FocalLength":
        f = _to_float(val)
        if f is not None and f > 0:
            return f"{f:.2f} mm"
    elif tag_name == "FocalLengthIn35mmFilm":
        f = _to_float(val)
        if f is not None and f > 0:
            return f"{int(round(f))} mm"
    elif tag_name == "DigitalZoomRatio":
        f = _to_float(val)
        if f is not None:
            return f"{f:.2f}x"
    elif tag_name == "ColorSpace":
        iv = _to_int(val)
        if iv == 1:
            return "sRGB"
        if iv == 65535:
            return "Uncalibrated"
    elif tag_name == "WhiteBalance":
        iv = _to_int(val)
        if iv == 0:
            return "Auto"
        if iv == 1:
            return "Manual"

    if isinstance(val, (tuple, list)):
        if len(val) > 8:
            return None
        formatted_items = []
        for item in val:
            fv = _to_float(item)
            formatted_items.append(f"{fv:g}" if fv is not None else _to_str(item))
        s = ", ".join(formatted_items)
    else:
        fv = _to_float(val)
        if fv is not None and not isinstance(val, str):
            s = f"{fv:g}"
        else:
            s = _to_str(val)

    if not s:
        return None
    return s[:160] + ("…" if len(s) > 160 else "")


def _collect_forensic_tags(
    ifd0: dict[int, Any],
    exif_ifd: dict[int, Any],
    gps_ifd: dict[int, Any],
) -> list[dict[str, str]]:
    if ExifTags is None:
        return []
    tag_map: dict[str, str] = {}

    for src in (ifd0, exif_ifd):
        for tag_id, val in src.items():
            name = ExifTags.TAGS.get(tag_id, f"Tag_{tag_id}")
            if name in _SKIP_FORENSIC_TAGS:
                continue
            formatted = _format_forensic_value(name, val)
            if formatted is not None:
                tag_map[name] = formatted

    for tag_id, val in gps_ifd.items():
        name = ExifTags.GPSTAGS.get(tag_id, f"GPSTag_{tag_id}")
        if name in {"GPSLatitude", "GPSLatitudeRef", "GPSLongitude", "GPSLongitudeRef", "GPSAltitude", "GPSAltitudeRef"}:
            continue
        formatted = _format_forensic_value(name, val)
        if formatted is not None:
            tag_map[name] = formatted

    priority_rank = {name: i for i, name in enumerate(_PRIORITY_FORENSIC_ORDER)}
    ordered_names = sorted(
        tag_map.keys(),
        key=lambda n: (0, priority_rank[n]) if n in priority_rank else (1, n.lower()),
    )
    return [{"tag": n, "value": tag_map[n]} for n in ordered_names]


# ---------------------------------------------------------------------------
# Safe Image Loading (OpenCV with Pillow EXIF-transpose fallback)
# ---------------------------------------------------------------------------

def _oriented_pil_size(pil_img: Any) -> tuple[int, int]:
    """Return (width, height) after applying EXIF Orientation without decoding pixels."""
    w, h = pil_img.size
    try:
        exif = pil_img.getexif()
        orient = int(exif.get(274, 1)) if exif else 1
    except Exception:
        orient = 1
    if orient in (5, 6, 7, 8):
        return h, w
    return w, h


def detect_image_format(image_path: Path | str) -> str | None:
    """Return the actual Pillow format name (e.g. 'JPEG', 'WEBP', 'AVIF', 'PNG') or None."""
    if PILImage is None:
        return None
    try:
        with PILImage.open(image_path) as pil_img:
            return str(pil_img.format).upper() if pil_img.format else None
    except Exception:
        return None


def load_image_bgr(image_path: Path | str) -> np.ndarray | None:
    """
    Load an image as a contiguous 3-channel uint8 BGR NumPy array.
    Tries OpenCV first and falls back to Pillow (`ImageOps.exif_transpose` + RGB->BGR)
    if OpenCV fails, returns a non-3-channel image, or disagrees on EXIF orientation.
    """
    path_str = str(image_path)
    img: np.ndarray | None = None
    try:
        import cv2

        img = cv2.imread(path_str, cv2.IMREAD_COLOR)
    except Exception:
        img = None

    valid_cv = (
        img is not None
        and img.size > 0
        and img.ndim == 3
        and img.shape[2] == 3
        and img.dtype == np.uint8
    )

    if valid_cv and PILImage is not None:
        try:
            with PILImage.open(path_str) as pil_img:
                exp_w, exp_h = _oriented_pil_size(pil_img)
            if img is not None and (img.shape[1] != exp_w or img.shape[0] != exp_h):
                valid_cv = False
        except Exception:
            pass

    if valid_cv:
        return img

    if PILImage is None:
        return None

    try:
        with PILImage.open(path_str) as pil_img:
            if ImageOps is not None:
                pil_img = ImageOps.exif_transpose(pil_img)
            rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
            if rgb.size == 0 or rgb.ndim != 3 or rgb.shape[2] != 3:
                return None
            return np.ascontiguousarray(rgb[:, :, ::-1])
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------

def inspect_photo_exif(
    image_path: Path,
    img_bgr: np.ndarray | None = None,
    width: int | None = None,
    height: int | None = None,
    catalog: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Read and triage all EXIF metadata from `image_path` locally (zero network).

    Returns a JSON-serializable dictionary structured into 3 categories:
      - `gps`: Category 1 (strictly informational, never used to constrain DEM search)
      - `actionable`: Category 2 (`fov`, `compass`, `polar_night`, `timezone`)
      - `other_tags`: Category 3 (collapsed forensic tag list)
    """
    empty_report: dict[str, Any] = {
        "has_exif": False,
        "gps": None,
        "actionable": {
            "fov": None,
            "compass": None,
            "polar_night": None,
            "timezone": None,
        },
        "other_tags": [],
        "summary": {
            "has_gps": False,
            "actionable_count": 0,
            "other_tag_count": 0,
        },
    }

    if PILImage is None or ExifTags is None:
        return empty_report

    ifd0: dict[int, Any] = {}
    exif_ifd: dict[int, Any] = {}
    gps_ifd: dict[int, Any] = {}
    pil_w, pil_h = 0, 0

    try:
        with PILImage.open(image_path) as pil_img:
            pil_w, pil_h = _oriented_pil_size(pil_img)
            exif = pil_img.getexif()
            if not exif:
                return empty_report
            ifd0 = dict(exif.items())
            try:
                sub = exif.get_ifd(ExifTags.IFD.Exif)
                if sub:
                    exif_ifd = dict(sub.items())
            except Exception:
                pass
            try:
                gsub = exif.get_ifd(ExifTags.IFD.GPSInfo)
                if gsub:
                    gps_ifd = dict(gsub.items())
            except Exception:
                pass
    except Exception:
        return empty_report

    if not ifd0 and not exif_ifd and not gps_ifd:
        return empty_report

    # Determine actual decoded image dimensions
    if img_bgr is not None and img_bgr.size > 0:
        actual_h, actual_w = int(img_bgr.shape[0]), int(img_bgr.shape[1])
    elif width and height:
        actual_w, actual_h = int(width), int(height)
    else:
        actual_w, actual_h = pil_w, pil_h

    tags: dict[int, Any] = {}
    tags.update(ifd0)
    tags.update(exif_ifd)

    # ------------------------------------------------------------------
    # Category 1: GPS Coordinates (STRICTLY INFORMATIONAL, NEVER FILTERED)
    # ------------------------------------------------------------------
    gps_info: dict[str, Any] | None = None
    lat = _dms_to_decimal(gps_ifd.get(2), gps_ifd.get(1))
    lon = _dms_to_decimal(gps_ifd.get(4), gps_ifd.get(3))
    if (
        lat is not None
        and lon is not None
        and -90.0 <= lat <= 90.0
        and -180.0 <= lon <= 180.0
        and not (abs(lat) < 1e-6 and abs(lon) < 1e-6)
    ):
        alt = _to_float(gps_ifd.get(6))
        if alt is not None:
            alt_ref = gps_ifd.get(5)
            is_below = (alt_ref == 1) or (alt_ref == b"\x01") or (_to_int(alt_ref) == 1)
            if is_below:
                alt = -abs(alt)
            alt = round(alt, 1)
        gps_info = {
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "altitude_m": alt,
            "formatted": f"{lat:.5f}, {lon:.5f}",
            "google_maps_url": f"https://www.google.com/maps?q={lat:.6f},{lon:.6f}",
            "osm_url": (
                f"https://www.openstreetmap.org/?mlat={lat:.6f}&mlon={lon:.6f}"
                f"#map=13/{lat:.6f}/{lon:.6f}"
            ),
            "warning": GPS_WARNING_TEXT,
        }

    # ------------------------------------------------------------------
    # Category 2A: Camera / Lens / Focal Length -> FOV + Crop Detection
    # ------------------------------------------------------------------
    make = _to_str(tags.get(271))
    model = _to_str(tags.get(272))
    lens_model = _to_str(tags.get(42036))
    software = _to_str(tags.get(305))
    camera = model if (model and make and make.lower() in model.lower()) else f"{make} {model}".strip()

    f35_tag = _to_float(tags.get(41989))  # FocalLengthIn35mmFilm
    if f35_tag is not None and not (5.0 <= f35_tag <= 2000.0):
        f35_tag = None

    phys_fl = _to_float(tags.get(37386))  # FocalLength
    if phys_fl is not None and not (0.5 <= phys_fl <= 2000.0):
        phys_fl = None

    dz_ratio = _to_float(tags.get(41988))  # DigitalZoomRatio
    if dz_ratio is not None and not (1.0 < dz_ratio <= 50.0):
        dz_ratio = None

    device_match = lookup_device_lens(make, model, lens_model, phys_fl, f35_tag)

    f35_eff: float | None = None
    fov_source = ""
    lens_label = device_match["lens_label"] if device_match else (lens_model or "")

    if f35_tag is not None:
        f35_eff = f35_tag
        fov_source = "EXIF 35mm eq."
        # Apply DigitalZoomRatio only if f35_tag still reflects the base unzoomed optical lens
        if dz_ratio is not None and dz_ratio > 1.05:
            if device_match and abs(f35_tag - device_match["f35_mm"]) / max(1.0, device_match["f35_mm"]) <= 0.15:
                f35_eff = f35_tag * dz_ratio
                fov_source = f"EXIF 35mm eq. × {dz_ratio:.2f}x digital zoom"
            elif not device_match and f35_tag <= 30.0:
                f35_eff = f35_tag * dz_ratio
                fov_source = f"EXIF 35mm eq. × {dz_ratio:.2f}x digital zoom"
    elif device_match is not None:
        f35_eff = float(device_match["f35_mm"])
        if dz_ratio is not None and dz_ratio > 1.05:
            f35_eff *= dz_ratio
            fov_source = f"Local sensor table ({device_match['lens_label']}) × {dz_ratio:.2f}x zoom"
        else:
            fov_source = f"Local sensor table ({device_match['lens_label']})"
    elif phys_fl is not None:
        # Fallback: FocalPlaneXResolution calculation
        fp_x = _to_float(tags.get(41486))
        fp_unit = _to_int(tags.get(41488))
        unit_mm = {2: 25.4, 3: 10.0, 4: 1.0, 5: 0.001}.get(fp_unit or 0)
        if fp_x and fp_x > 0 and unit_mm:
            px_long = max(_to_float(tags.get(40962)) or 0.0, float(max(actual_w, actual_h)))
            sensor_long_mm = (px_long / fp_x) * unit_mm
            if 2.0 <= sensor_long_mm <= 65.0:
                calc = phys_fl * (36.0 / sensor_long_mm)
                if dz_ratio is not None and dz_ratio > 1.05:
                    calc *= dz_ratio
                if 5.0 <= calc <= 2000.0:
                    f35_eff = calc
                    fov_source = "FocalPlaneXResolution"

    exif_w = _to_int(tags.get(40962))
    exif_h = _to_int(tags.get(40963))
    possible_crop, crop_reasons = _detect_crop_or_edit(actual_w, actual_h, exif_w, exif_h, software)

    fov_signal: dict[str, Any] | None = None
    if f35_eff is not None and 5.0 <= f35_eff <= 2000.0:
        hfov_deg, fov_list, orientation = _compute_fov_band(f35_eff, actual_w, actual_h)
        fov_signal = {
            "f35_mm": round(f35_eff, 1),
            "physical_focal_mm": round(phys_fl, 2) if phys_fl is not None else None,
            "digital_zoom_ratio": round(dz_ratio, 2) if dz_ratio is not None else None,
            "hfov_deg": round(hfov_deg, 1),
            "fovs": fov_list,
            "fovs_str": ",".join(str(v) for v in fov_list),
            "camera": camera or (device_match["device"] if device_match else ""),
            "lens_label": lens_label,
            "source": fov_source,
            "orientation": orientation,
            "possible_crop": possible_crop,
            "crop_reasons": crop_reasons,
            "warning": CROP_WARNING_TEXT if possible_crop else None,
            "default_enabled": not possible_crop,
        }

    # ------------------------------------------------------------------
    # Category 2B: Compass Bearing (GPSImgDirection / GPSImgDirectionRef)
    # ------------------------------------------------------------------
    compass_signal: dict[str, Any] | None = None
    img_dir = _to_float(gps_ifd.get(17))
    if img_dir is not None and 0.0 <= img_dir <= 360.0:
        bearing = round(img_dir % 360.0, 1)
        dir_ref = _to_str(gps_ifd.get(16)).upper()
        ref_label = {"T": "True North", "M": "Magnetic North"}.get(dir_ref, "Unspecified ref")
        margin_deg = 45.0
        azi_min = round((bearing - margin_deg) % 360.0, 1)
        azi_max = round((bearing + margin_deg) % 360.0, 1)
        compass_signal = {
            "bearing_deg": bearing,
            "cardinal": _bearing_to_cardinal(bearing),
            "ref": dir_ref,
            "ref_label": ref_label,
            "margin_deg": int(margin_deg),
            "azi_min": azi_min,
            "azi_max": azi_max,
            "note": COMPASS_NOTE_TEXT,
            "default_enabled": True,
        }

    # ------------------------------------------------------------------
    # Category 2C: Date, Time, Daylight / Polar-Night & Opt-in Timezone
    # ------------------------------------------------------------------
    dt_raw = _to_str(tags.get(36867)) or _to_str(tags.get(36868)) or _to_str(tags.get(306))
    dt_obj = parse_exif_datetime(dt_raw)
    polar_signal: dict[str, Any] | None = None
    if dt_obj is not None:
        doy = dt_obj.timetuple().tm_yday
        is_daylight, sky_luma = estimate_daylight_from_image(img_bgr)
        decl_deg, excluded_pn = evaluate_catalog_polar_night(doy, catalog or [])
        applicable = bool(is_daylight) if is_daylight is not None else True
        polar_signal = {
            "datetime_raw": dt_raw,
            "date_iso": dt_obj.strftime("%Y-%m-%d"),
            "datetime_display": dt_obj.strftime("%Y-%m-%d %H:%M:%S"),
            "day_of_year": doy,
            "solar_declination_deg": decl_deg,
            "is_daylight": is_daylight,
            "sky_brightness": sky_luma,
            "excluded_ranges": excluded_pn,
            "excluded_names": [e["name"] for e in excluded_pn],
            "applicable": applicable,
            "default_enabled": bool(applicable and len(excluded_pn) > 0),
            "note": (
                f"Daylight photo on {dt_obj.strftime('%Y-%m-%d')} (solar decl. {decl_deg:+.1f}°)."
                if applicable
                else "Photo appears dark/nighttime — polar-night daylight check disabled."
            ),
        }

    tz_raw = _to_str(tags.get(36881)) or _to_str(tags.get(36882)) or _to_str(tags.get(36880))
    tz_parsed = parse_utc_offset(tz_raw)
    timezone_signal: dict[str, Any] | None = None
    if tz_parsed is not None:
        offset_str, offset_hours = tz_parsed
        lon_center, matching_names, excluded_tz = evaluate_catalog_timezone_band(
            offset_hours, catalog or [], half_band_deg=30.0
        )
        timezone_signal = {
            "offset_str": offset_str,
            "offset_hours": round(offset_hours, 2),
            "lon_center": lon_center,
            "lon_half_band_deg": 30.0,
            "matching_names": matching_names,
            "excluded_ranges": excluded_tz,
            "excluded_names": [e["name"] for e in excluded_tz],
            "note": TIMEZONE_NOTE_TEXT,
            "default_enabled": False,  # Always opt-in
        }

    # ------------------------------------------------------------------
    # Category 3: Other / Forensic EXIF Tags
    # ------------------------------------------------------------------
    other_tags = _collect_forensic_tags(ifd0, exif_ifd, gps_ifd)

    actionable_count = sum(
        1 for sig in (fov_signal, compass_signal, polar_signal, timezone_signal) if sig is not None
    )

    return {
        "has_exif": True,
        "gps": gps_info,
        "actionable": {
            "fov": fov_signal,
            "compass": compass_signal,
            "polar_night": polar_signal,
            "timezone": timezone_signal,
        },
        "other_tags": other_tags,
        "summary": {
            "has_gps": gps_info is not None,
            "actionable_count": actionable_count,
            "other_tag_count": len(other_tags),
        },
    }
