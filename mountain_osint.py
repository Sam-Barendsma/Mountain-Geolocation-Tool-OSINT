#!/usr/bin/env python3
"""
Mountain OSINT — Skyline geolocation CLI (interactive and scripted).

Orchestrates the 3-stage classical CV + Copernicus DEM 30m pipeline
(`1_skyline.py`, `2_index_dem.py`, `3_search.py`) with a coarse / medium / fine
multi-pass search, OpenStreetMap Nominatim lookups, and a local 4 GB LRU tile cache.
No AI models or external AI APIs are used.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.prompt import Confirm, Prompt
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

import exif_utils

PROJECT_DIR = Path(__file__).resolve().parent
SCRIPT_SKYLINE = PROJECT_DIR / "1_skyline.py"
SCRIPT_INDEX = PROJECT_DIR / "2_index_dem.py"
SCRIPT_SEARCH = PROJECT_DIR / "3_search.py"
CATALOG_PATH = PROJECT_DIR / "mountain_ranges.json"
COUNTRY_CATALOG_PATH = PROJECT_DIR / "country_regions.json"
DEM_CACHE_DIR = PROJECT_DIR / "dem_cache"
RUNS_DIR = PROJECT_DIR / "runs"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".avif", ".bmp", ".tif", ".tiff"}
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "MountainOSINT-SkylineMatcher/1.0 (open-source non-commercial OSINT CLI)"
EXIT_OPEN_OCEAN = 2
EXIT_FLAT_TERRAIN = 3
EXIT_OUTSIDE_POLYGON = 4
EXIT_VANTAGE_EMPTY = 5
EXIT_LAKE_EMPTY = 6
LARGE_NOMINATIM_AREA_KM2 = 250_000.0

VANTAGE_CHOICES = ("any", "valley", "slope", "ridge")
VANTAGE_LABELS = {
    "any": "Any",
    "valley": "Valley / Flat",
    "slope": "Mid-Slope / Terrace",
    "ridge": "Ridge / Summit",
}
LAKE_FILTER_CHOICES = ("off", "shore", "visible")
LAKE_FILTER_LABELS = {
    "off": "Off",
    "shore": "Lake Shore (<=1.5 km)",
    "visible": "Lake Visible (<=5.0 km)",
}

R_EARTH_KM = 6371.0088
METERS_PER_DEG_LAT = 111195.08

# Multi-pass grid budget tuned for 4+ vCPU / 8 GB RAM
TARGET_COARSE_POINTS = 100_000
TARGET_COARSE_POINTS_8C = 175_000
MIN_COARSE_STEP_M = 500.0
MAX_COARSE_STEP_M = 8000.0
HARD_MAX_COARSE_STEP_M = 25000.0
MAX_CHUNK_LAT_DEG = 2.0
MAX_CHUNK_LON_DEG = 2.5

COARSE_TOP_CANDIDATES = 210
COARSE_TOP_CANDIDATES_LOW_RELIEF = 230
MIN_PER_REGION_QUOTA = 32
COARSE_MIN_DIST_KM = 3.0
COARSE_ROLLS = "-2,0,2"
FINE_BOX_KM = 6.0
FINE_GRID_STEP_M = 250.0
POLISH_BOX_KM = 1.0
POLISH_GRID_STEP_M = 50.0
FINAL_TOP_K = 5
FINAL_MIN_DIST_KM = 2.0

DEFAULT_FOVS = "40,45,50,55,60,65,70,75"
DEFAULT_WIDE_CROP_FOVS = "36,40,45,50,55,60,65,70,75"
DEFAULT_PORTRAIT_FOVS = "45,50,55,60,65"
FOV_PRESETS: dict[str, str] = {
    "ultrawide": "70,78,86,95,105,115",
    "standard": DEFAULT_FOVS,
    "portrait": DEFAULT_PORTRAIT_FOVS,
    "telephoto_mid": "25,28,31,35,40,45,50",
    "telephoto": "20,23,26,29,33,37,42",
    "heavy_tele": "10,12,14,16,18,20,23,26",
    "broad_safe": "25,30,36,43,51,60,70",
}
FOV_PRESET_META: list[dict] = [
    {
        "id": "ultrawide",
        "label": "Wide / Action",
        "range_label": "70°–115°",
        "min_deg": 70,
        "max_deg": 115,
        "fovs": FOV_PRESETS["ultrawide"],
        "equiv_mm": "14–22mm eq.",
        "desc": "Action cams and 0.5x phone lenses. Wide view where distant peaks look small.",
    },
    {
        "id": "standard",
        "label": "Standard / Phone 1x",
        "range_label": "40°–75°",
        "min_deg": 40,
        "max_deg": 75,
        "fovs": FOV_PRESETS["standard"],
        "equiv_mm": "24–45mm eq.",
        "desc": "Normal phone camera or standard lens. Natural perspective, similar to your own eyes.",
    },
    {
        "id": "telephoto_mid",
        "label": "Light Zoom / Crop",
        "range_label": "25°–50°",
        "min_deg": 25,
        "max_deg": 50,
        "fovs": FOV_PRESETS["telephoto_mid"],
        "equiv_mm": "40–80mm eq.",
        "desc": "2x–3x phone zoom or a lightly cropped photo. Distant ridges look a bit larger.",
    },
    {
        "id": "telephoto",
        "label": "Telephoto",
        "range_label": "20°–42°",
        "min_deg": 20,
        "max_deg": 42,
        "fovs": FOV_PRESETS["telephoto"],
        "equiv_mm": "50–100mm eq.",
        "desc": "Dedicated zoom lens or 3x–4x telephoto. Distant ridges look tall and stacked closer together.",
    },
    {
        "id": "heavy_tele",
        "label": "Heavy Telephoto",
        "range_label": "10°–26°",
        "min_deg": 10,
        "max_deg": 26,
        "fovs": FOV_PRESETS["heavy_tele"],
        "equiv_mm": "85–200mm+ eq.",
        "desc": "Long zoom (>5x) or tight crop. Peaks fill most of the frame with very little foreground.",
    },
]
FINE_ROLLS = "-3,-1.5,0,1.5,3"
DEFAULT_MAX_DIST_KM = 65.0
TELEPHOTO_MAX_DIST_KM = 90.0
TELEPHOTO_FOV_THRESH_DEG = 26.0
TELEPHOTO_MIN_RELIEF_DEG = 0.8
DEFAULT_MIN_RELIEF_DEG = 1.5
DEFAULT_DETREND_WEIGHT = 0.30
DEFAULT_DERIV_WEIGHT = 0.22
DEFAULT_MAX_SLOPE_DEG = 48.0
DEFAULT_MIN_CHUNK_RELIEF_M = 50.0
DEM_CACHE_MAX_GB = 4.0
DEFAULT_MAX_CACHE_MB = DEM_CACHE_MAX_GB * 1024.0

OPSEC_HELP_EPILOG = (
    "OPSEC & Network Footprint:\n"
    "  - 100% local image processing, zero AI/ML APIs. Input photos never leave the VM.\n"
    "  - Outbound network traffic is limited to:\n"
    "      1. Public Copernicus GLO-30 DEM tiles (AWS S3) and OpenStreetMap Nominatim\n"
    "         lookups (plus OSM map tiles in Web UI mode). DEM tiles are cached locally\n"
    "         in dem_cache/ up to 4 GB by default (override with --cache-gb).\n"
    "      2. PeakFinder and Google Maps URLs are printed/linked only and are never\n"
    "         contacted unless you open them yourself.\n"
)

BIDI_CONTROL_RE = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]")
RTL_AND_TIFINAGH_RE = re.compile(r"[\u0590-\u08ff\u2d30-\u2d7f\ufb50-\ufdff\ufe70-\ufeff]+")

console = Console()


@dataclass
class SkylineParams:
    method: str = "hybrid"
    channel: str = "auto"
    blur: int = 5
    threshold: float | None = None
    edge_weight: float = 0.42
    smoothness: float = 0.35


@dataclass
class SearchRegion:
    name: str
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    subtitle: str = ""
    polygon_geojson: dict | None = None

    @property
    def area_km2(self) -> float:
        lat_mid = 0.5 * (self.lat_min + self.lat_max)
        h_km = abs(self.lat_max - self.lat_min) * (METERS_PER_DEG_LAT / 1000.0)
        w_km = abs(self.lon_max - self.lon_min) * (
            METERS_PER_DEG_LAT * max(0.05, math.cos(math.radians(lat_mid))) / 1000.0
        )
        return max(1.0, h_km * w_km)


@dataclass
class SearchFilters:
    azi_min: float = 0.0
    azi_max: float = 360.0
    fovs: str = DEFAULT_FOVS
    min_relief: float = DEFAULT_MIN_RELIEF_DEG
    vantage: str = "any"
    lake_filter: str = "off"
    use_haze_3d: bool = True
    trace_mode: str = "auto"
    ridges_path: Path | None = None
    sub_ridge_weight: float | None = None


def set_cache_limit_gb(cache_gb: float) -> None:
    global DEM_CACHE_MAX_GB, DEFAULT_MAX_CACHE_MB
    DEM_CACHE_MAX_GB = max(0.0, float(cache_gb))
    DEFAULT_MAX_CACHE_MB = DEM_CACHE_MAX_GB * 1024.0


def get_python_executable() -> str:
    venv_py = PROJECT_DIR / "venv" / "bin" / "python"
    if venv_py.is_file():
        return str(venv_py)
    return sys.executable


def clean_display_text(text: str) -> str:
    """Strip bidi/RTL control marks and mixed non-Latin scripts when Latin text is present."""
    cleaned = BIDI_CONTROL_RE.sub("", text)
    if re.search(r"[A-Za-z]", cleaned):
        cleaned = RTL_AND_TIFINAGH_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+,", ",", cleaned)
    return " ".join(cleaned.split())


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi * 0.5) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam * 0.5) ** 2
    return 2.0 * R_EARTH_KM * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def print_web_ui_hint() -> None:
    console.print("[dim]Prefer the visual Web UI? Run [bold cyan]mountain-osint[/bold cyan].[/dim]")


def print_banner() -> None:
    print_web_ui_hint()
    header = Text()
    header.append("mountain-osint-lite", style="bold cyan")
    header.append("  |  Terminal Skyline & Copernicus DEM 30m Matcher (no AI)\n", style="dim")
    header.append(
        f"OPSEC: Local image processing only. External requests: Copernicus DEM S3 "
        f"(cache cap {DEM_CACHE_MAX_GB:g} GB) & OSM Nominatim; PeakFinder links are outbound-only.",
        style="dim",
    )
    console.print(Panel(header, box=box.ROUNDED, border_style="cyan", padding=(0, 2)))


def print_step_header(step_num: int, title: str, subtitle: str) -> None:
    console.print()
    console.print(Rule(f"[bold cyan]Step {step_num}/3 — {title}[/bold cyan]", style="cyan"))
    console.print(f"[dim]{subtitle}[/dim]\n")


def prompt_float(
    label: str,
    default: float,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    while True:
        raw = Prompt.ask(label, default=f"{default:g}").strip()
        try:
            val = float(raw)
        except ValueError:
            console.print("[red]Enter a valid number.[/red]")
            continue
        if min_val is not None and val < min_val:
            console.print(f"[red]Value must be >= {min_val:g}.[/red]")
            continue
        if max_val is not None and val > max_val:
            console.print(f"[red]Value must be <= {max_val:g}.[/red]")
            continue
        return val


def prompt_int(
    label: str,
    default: int,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    while True:
        raw = Prompt.ask(label, default=str(default)).strip()
        try:
            val = int(raw)
        except ValueError:
            console.print("[red]Enter a valid integer.[/red]")
            continue
        if min_val is not None and val < min_val:
            console.print(f"[red]Value must be >= {min_val}.[/red]")
            continue
        if max_val is not None and val > max_val:
            console.print(f"[red]Value must be <= {max_val}.[/red]")
            continue
        return val


def validate_fov_string(raw: str) -> str | None:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        return None
    cleaned: list[str] = []
    for p in parts:
        try:
            v = float(p)
            if v <= 1.0 or v >= 170.0:
                return None
            cleaned.append(f"{v:g}")
        except ValueError:
            return None
    return ",".join(cleaned)


def prompt_fov_list(default: str = DEFAULT_FOVS) -> str:
    while True:
        raw = Prompt.ask("Horizontal FOVs (degrees, comma-separated)", default=default).strip()
        cleaned = validate_fov_string(raw)
        if cleaned is not None:
            return cleaned
        console.print("[red]Enter comma-separated numbers between 1 and 170 degrees.[/red]")


def detect_photo_exif_fov(photo_path: Path, width: int, height: int) -> dict | None:
    report = inspect_photo_exif_report(photo_path, width, height)
    fov_sig = report["actionable"]["fov"]
    if fov_sig and fov_sig.get("default_enabled"):
        return fov_sig
    return None


def inspect_photo_exif_report(photo_path: Path, width: int, height: int) -> dict:
    img_bgr = exif_utils.load_image_bgr(photo_path)
    try:
        catalog = load_mountain_catalog()
    except Exception:
        catalog = []
    try:
        return exif_utils.inspect_photo_exif(
            photo_path,
            img_bgr=img_bgr,
            width=width,
            height=height,
            catalog=catalog,
        )
    except Exception:
        return {
            "has_exif": False,
            "gps": None,
            "actionable": {"fov": None, "compass": None, "polar_night": None, "timezone": None},
            "other_tags": [],
            "summary": {"has_gps": False, "actionable_count": 0, "other_tag_count": 0},
        }


def display_exif_triage_cli(
    exif_report: dict,
    applied_fov: bool = False,
    applied_compass: bool = False,
    applied_polar: bool = False,
    no_exif: bool = False,
) -> None:
    """Print a compact EXIF triage summary (GPS strictly informational, never constraining DEM)."""
    if not exif_report or not exif_report.get("has_exif"):
        return

    gps = exif_report.get("gps")
    act = exif_report.get("actionable", {})
    lines: list[str] = []

    if gps:
        alt_txt = f" ({gps['altitude_m']:.0f} m)" if gps.get("altitude_m") is not None else ""
        lines.append(
            f"[bold yellow]GPS (Reference only):[/bold yellow] {gps['formatted']}{alt_txt}"
        )
        lines.append(f"  [dim]Google Maps: {gps['google_maps_url']}[/dim]")
        lines.append(f"  [dim]OSM:         {gps['osm_url']}[/dim]")
        lines.append(f"  [yellow]Not used to filter the search area — GPS tags can be wrong or faked.[/yellow]")

    fov_sig = act.get("fov")
    if fov_sig:
        cam_str = f" ({fov_sig['camera']})" if fov_sig.get("camera") else ""
        if no_exif:
            status = "[dim]skipped (--no-exif)[/dim]"
        elif fov_sig.get("possible_crop") and not applied_fov:
            status = f"[yellow]skipped — {fov_sig['warning']}[/yellow]"
        elif applied_fov:
            status = f"[green]applied ({fov_sig['fovs_str']}°)[/green]"
        else:
            status = "[dim]not applied[/dim]"
        lines.append(
            f"[bold]EXIF FOV:[/bold]        {fov_sig['f35_mm']:.0f}mm eq.{cam_str} "
            f"-> ~{fov_sig['hfov_deg']:.1f}° HFOV | {status}"
        )

    compass_sig = act.get("compass")
    if compass_sig:
        if no_exif:
            status = "[dim]skipped (--no-exif)[/dim]"
        elif applied_compass:
            status = f"[green]applied ({compass_sig['azi_min']:g}°..{compass_sig['azi_max']:g}°, ±{compass_sig['margin_deg']}°)[/green]"
        else:
            status = "[dim]not applied[/dim]"
        lines.append(
            f"[bold]EXIF Bearing:[/bold]    {compass_sig['bearing_deg']:g}° {compass_sig['cardinal']} "
            f"({compass_sig['ref_label']}) | {status}"
        )

    polar_sig = act.get("polar_night")
    if polar_sig:
        excl = polar_sig.get("excluded_ranges") or []
        if excl and polar_sig.get("applicable"):
            names = ", ".join(f"{r['name']} ({r['max_sun_elev_deg']:.1f}°)" for r in excl[:3])
            st = "[green]active in catalog filter[/green]" if applied_polar else "[dim]noted[/dim]"
            lines.append(f"[bold]EXIF Daylight:[/bold]   {polar_sig['date_iso']} — polar night: {names} | {st}")
        else:
            lines.append(f"[bold]EXIF Date:[/bold]       {polar_sig['datetime_display']} ({polar_sig['note']})")

    tz_sig = act.get("timezone")
    if tz_sig:
        lines.append(
            f"[bold]EXIF Timezone:[/bold]   UTC{tz_sig['offset_str']} "
            f"(lon {tz_sig['lon_center']:+.0f}° ±{tz_sig['lon_half_band_deg']:.0f}°, opt-in only)"
        )

    if lines:
        title = "Photo Metadata (--no-exif)" if no_exif else "Photo Metadata (EXIF)"
        console.print(Panel("\n".join(lines), title=title, border_style="yellow" if gps else "cyan"))


def has_gui_viewer() -> bool:
    return bool(
        shutil.which("xdg-open")
        and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    )


def offer_open_image(image_path: Path, label: str) -> bool | None:
    """Return True if opened, False if declined, None if no GUI viewer is available."""
    if not image_path.is_file():
        return None
    if has_gui_viewer():
        if Confirm.ask(f"Open [bold]{label}[/bold] in image viewer?", default=False):
            try:
                subprocess.Popen(
                    ["xdg-open", str(image_path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                console.print(f"[dim]Opened {image_path}[/dim]")
                return True
            except OSError as exc:
                console.print(f"[yellow]Could not launch xdg-open: {exc}[/yellow]")
                return None
        return False
    console.print(f"[dim]Inspect visually at: {image_path}[/dim]")
    return None


# Step 1: Photo & skyline extraction

def prompt_photo_path() -> Path:
    while True:
        raw = console.input("[bold]Photo path:[/bold] ").strip()
        cleaned = raw.strip("'\"")
        if not cleaned:
            console.print("[red]Provide a path to a photo.[/red]")
            continue
        p = Path(cleaned).expanduser()
        if not p.is_file():
            console.print(f"[red]File not found:[/red] {p}")
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            console.print(f"[yellow]Unusual extension '{p.suffix}'; attempting to load anyway.[/yellow]")
        return p.resolve()


def parse_skyline_stdout(stdout: str) -> dict[str, str]:
    info: dict[str, str] = {}
    m_res = re.search(r"\((\d+)x(\d+)\s*px\)", stdout)
    if m_res:
        info["width"] = m_res.group(1)
        info["height"] = m_res.group(2)
        info["resolution"] = f"{m_res.group(1)}x{m_res.group(2)}"
    m_sky = re.search(
        r"Skyline\s*:\s*([\d/]+)\s*(?:columns|kolommen)\s*\|\s*(?:height|hoogte)\s*min=([\d.]+),\s*max=([\d.]+)",
        stdout,
    )
    if m_sky:
        info["columns"] = m_sky.group(1)
        info["min_h"] = m_sky.group(2)
        info["max_h"] = m_sky.group(3)
    return info


def create_run_dir(photo_path: Path) -> Path:
    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", photo_path.stem).strip("_")[:40] or "photo"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"{safe_stem}_{stamp}"
    run_dir = RUNS_DIR / base_name
    suffix = 2
    while run_dir.exists():
        run_dir = RUNS_DIR / f"{base_name}_{suffix}"
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def format_run_rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_DIR))
    except ValueError:
        return str(path)


def extract_skyline_headless(
    photo_path: Path,
    run_dir: Path,
    params: SkylineParams | None = None,
) -> tuple[bool, dict, str]:
    """Run Stage 1 (`1_skyline.py`) non-interactively into `run_dir`."""
    p = params or SkylineParams()
    skyline_out = run_dir / "skyline.npy"
    weights_out = run_dir / "skyline_weights.npy"
    haze_out = run_dir / "skyline_haze.npy"
    debug_out = run_dir / "debug_skyline.png"

    cmd = [
        get_python_executable(),
        str(SCRIPT_SKYLINE),
        str(photo_path),
        "--method",
        p.method,
        "--channel",
        p.channel,
        "--blur",
        str(p.blur),
        "--edge-weight",
        f"{p.edge_weight:g}",
        "--smoothness",
        f"{p.smoothness:g}",
        "--output",
        str(skyline_out),
        "--weights-output",
        str(weights_out),
        "--haze-output",
        str(haze_out),
        "--debug",
        str(debug_out),
    ]
    if p.threshold is not None:
        cmd.extend(["--threshold", f"{p.threshold:g}"])

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not skyline_out.is_file():
        return False, {}, (proc.stderr or proc.stdout).strip()

    info = parse_skyline_stdout(proc.stdout)
    w_px = int(info["width"]) if "width" in info else 1500
    h_px = int(info["height"]) if "height" in info else 1000
    aspect_ratio = w_px / float(max(1, h_px))
    exif_report = inspect_photo_exif_report(photo_path, w_px, h_px)
    fov_sig = exif_report["actionable"]["fov"]
    exif_info = fov_sig if (fov_sig and fov_sig.get("default_enabled")) else None
    ridges_out = run_dir / "ridges.json"
    haze_3d_info = None
    if ridges_out.is_file():
        try:
            haze_3d_info = json.loads(ridges_out.read_text(encoding="utf-8")).get("haze_3d")
        except Exception:
            haze_3d_info = None

    return (
        True,
        {
            "skyline_path": skyline_out,
            "ridges_path": ridges_out if ridges_out.is_file() else None,
            "haze_3d": haze_3d_info,
            "debug_path": debug_out,
            "width": w_px,
            "height": h_px,
            "resolution": f"{w_px}x{h_px}",
            "aspect_ratio": aspect_ratio,
            "exif": exif_info,
            "exif_report": exif_report,
            "stdout_info": info,
        },
        proc.stdout,
    )


def display_haze_3d_cli(haze_3d: dict | None, n_sub_layers: int = 0) -> None:
    """Print a short summary of 3D haze and overlapping ridge quality."""
    if not haze_3d:
        return
    conf = float(haze_3d.get("confidence_score", 0.0))
    reliable = bool(haze_3d.get("reliable", False))
    rec_on = bool(haze_3d.get("recommended_enabled", True))
    warnings = list(haze_3d.get("warnings") or [])

    if reliable:
        style = "green"
        status = f"Strong signal ({conf * 100:.0f}%, {n_sub_layers} lower ridge layer(s))"
    elif rec_on:
        style = "yellow"
        status = f"Moderate signal ({conf * 100:.0f}%, {n_sub_layers} lower ridge layer(s))"
    else:
        style = "yellow"
        status = f"Weak signal — off by default ({conf * 100:.0f}%)"

    lines = [f"[bold]3D Haze & Ridges:[/bold] [{style}]{status}[/{style}]"]
    for w in warnings:
        lines.append(f"  [yellow]Note:[/yellow] {w}")
    console.print(Panel("\n".join(lines), title="3D Haze & Layered Ridges", border_style=style))


def configure_skyline_for_photo(
    photo_path: Path,
    allow_change_photo: bool = True,
) -> tuple[Path, Path, Path, float, dict | None, dict, str, dict | None]:
    """Run Step 1 skyline extraction + EXIF triage with optional manual trace / tuning."""
    run_dir = create_run_dir(photo_path)
    skyline_out = run_dir / "skyline.npy"
    weights_out = run_dir / "skyline_weights.npy"
    haze_out = run_dir / "skyline_haze.npy"
    debug_out = run_dir / "debug_skyline.png"
    params = SkylineParams()
    py_exe = get_python_executable()

    while True:
        with console.status("[cyan]Extracting skyline...[/cyan]", spinner="dots"):
            ok, meta, raw_out = extract_skyline_headless(photo_path, run_dir, params)

        if not ok:
            console.print(Panel(f"[red]Extraction failed.[/red]\n{raw_out}", border_style="red"))
            if not allow_change_photo:
                try:
                    if run_dir.is_dir() and not any(run_dir.iterdir()):
                        run_dir.rmdir()
                except OSError:
                    pass
                raise RuntimeError(f"Skyline extraction failed for {photo_path.name}: {raw_out}")
            if not Confirm.ask("Try another photo or retry?", default=True):
                try:
                    if run_dir.is_dir() and not any(run_dir.iterdir()):
                        run_dir.rmdir()
                except OSError:
                    pass
                raise SystemExit(1)
            new_photo = prompt_photo_path()
            if new_photo != photo_path:
                try:
                    if run_dir.is_dir() and not any(run_dir.iterdir()):
                        run_dir.rmdir()
                except OSError:
                    pass
                photo_path = new_photo
                run_dir = create_run_dir(photo_path)
                skyline_out = run_dir / "skyline.npy"
                weights_out = run_dir / "skyline_weights.npy"
                haze_out = run_dir / "skyline_haze.npy"
                debug_out = run_dir / "debug_skyline.png"
            continue

        info = meta["stdout_info"]
        aspect_ratio = meta["aspect_ratio"]
        exif_info = meta["exif"]
        exif_report = meta["exif_report"]
        haze_3d = meta.get("haze_3d")
        n_sub = int((haze_3d or {}).get("metrics", {}).get("n_sub_layers", 0))

        t_label = "auto" if params.threshold is None else f"{params.threshold:g}"
        lines = [
            f"[bold]Photo:[/bold]    {photo_path.name} ({meta['resolution']} px)",
            f"[bold]Run dir:[/bold]  [cyan]{format_run_rel(run_dir)}/[/cyan]",
            f"[bold]Params:[/bold]   method={params.method}, channel={params.channel}, blur={params.blur}, threshold={t_label}",
        ]
        if exif_info is not None:
            cam_note = f" ({exif_info['camera']})" if exif_info.get("camera") else ""
            lines.append(
                f"[bold]EXIF:[/bold]     [green]{exif_info['f35_mm']:.0f}mm eq.{cam_note} "
                f"-> ~{exif_info['hfov_deg']:.1f}° HFOV[/green] [dim](FOVs: {exif_info['fovs_str']}°)[/dim]"
            )
        elif exif_report.get("actionable", {}).get("fov"):
            lines.append("[bold]EXIF:[/bold]     [yellow]FOV skipped (possible crop detected)[/yellow]")
        elif exif_report.get("has_exif"):
            lines.append("[bold]EXIF:[/bold]     [cyan]Metadata present (no focal length)[/cyan]")
        else:
            lines.append("[bold]EXIF:[/bold]     [dim]No EXIF metadata found[/dim]")
        if "columns" in info:
            lines.append(
                f"[bold]Skyline:[/bold]  {info['columns']} cols (norm y: {info['min_h']}..{info['max_h']})"
            )
        lines.append(f"[bold]Preview:[/bold]  [green]{format_run_rel(debug_out)}[/green]")
        console.print(Panel("\n".join(lines), title="Skyline Extracted", border_style="green"))

        if exif_report.get("has_exif"):
            act_r = exif_report.get("actionable", {})
            display_exif_triage_cli(
                exif_report,
                applied_fov=bool(exif_info),
                applied_compass=bool(act_r.get("compass") and act_r["compass"].get("default_enabled")),
                applied_polar=bool(act_r.get("polar_night") and act_r["polar_night"].get("default_enabled")),
            )

        if haze_3d:
            display_haze_3d_cli(haze_3d, n_sub_layers=n_sub)

        offer_open_image(debug_out, "skyline preview")
        if Confirm.ask("Use this skyline?", default=True):
            return run_dir, skyline_out, photo_path, aspect_ratio, exif_info, exif_report, "auto", haze_3d

        console.print("\n  [bold yellow]\\[1][/bold yellow] Manual trace (click points along the horizon)")
        console.print("  [bold yellow]\\[2][/bold yellow] Tune extraction parameters")
        fix_choice = Prompt.ask("Choice", choices=["1", "2"], default="1")

        if fix_choice == "1":
            if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
                console.print("[yellow]No GUI display available; switching to parameter tuning.[/yellow]")
            else:
                console.print(
                    "[dim]Trace the upper sky-terrain boundary (not a lower foreground ridge). "
                    "L-Click: add | R-Click/Z: undo | N: NaN gap | S: edge-snap | Enter: save | Esc: cancel[/dim]"
                )
                manual_cmd = [
                    py_exe,
                    str(SCRIPT_SKYLINE),
                    str(photo_path),
                    "--manual",
                    "--output",
                    str(skyline_out),
                    "--weights-output",
                    str(weights_out),
                    "--haze-output",
                    str(haze_out),
                    "--debug",
                    str(debug_out),
                ]
                m_proc = subprocess.run(manual_cmd, capture_output=True, text=True)
                if m_proc.returncode == 0:
                    console.print(f"[green]Manual trace saved:[/green] {format_run_rel(debug_out)}")
                    if Confirm.ask("Proceed with this trace?", default=True):
                        return run_dir, skyline_out, photo_path, aspect_ratio, exif_info, exif_report, "manual", haze_3d
                    continue
                if m_proc.returncode == 2:
                    console.print("[yellow]Manual trace cancelled.[/yellow]")
                else:
                    console.print(f"[red]Manual trace failed:[/red] {m_proc.stderr.strip() or m_proc.stdout.strip()}")
                continue

        console.print(
            "[dim]Hints: 'edge' for snow against bright clouds; raise threshold for haze; "
            "increase blur (9-15) to suppress cloud texture.[/dim]"
        )
        params.method = Prompt.ask("Method", choices=["hybrid", "threshold", "edge"], default=params.method)
        params.channel = Prompt.ask("Channel", choices=["auto", "blue", "gray", "lab_l"], default=params.channel)
        params.blur = prompt_int("Gaussian blur kernel", default=params.blur, min_val=1, max_val=99)

        cur_t = "auto" if params.threshold is None else f"{params.threshold:g}"
        while True:
            raw_t = Prompt.ask("Threshold (0-255, or 'auto')", default=cur_t).strip().lower()
            if raw_t in ("auto", "none", ""):
                params.threshold = None
                break
            try:
                v = float(raw_t)
                if 0.0 <= v <= 255.0:
                    params.threshold = v
                    break
            except ValueError:
                pass
            console.print("[red]Enter 'auto' or a number in 0..255.[/red]")


def run_step1_skyline() -> tuple[Path, Path, Path, float, dict | None, dict, str, dict | None]:
    print_step_header(1, "Photo & Skyline", "Extract the sky-terrain boundary with OpenCV.")
    photo_path = prompt_photo_path()
    return configure_skyline_for_photo(photo_path, allow_change_photo=True)


# Step 2: Catalog lookup, Nominatim geocoding, and terrain filter

def load_mountain_catalog() -> list[dict]:
    if not CATALOG_PATH.is_file():
        raise FileNotFoundError(f"Mountain catalog not found: {CATALOG_PATH}")
    with open(CATALOG_PATH, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list) or not data:
        raise ValueError("mountain_ranges.json must contain a non-empty JSON list.")
    return data


def load_country_catalog() -> list[dict]:
    if not COUNTRY_CATALOG_PATH.is_file():
        raise FileNotFoundError(f"Country regions catalog not found: {COUNTRY_CATALOG_PATH}")
    with open(COUNTRY_CATALOG_PATH, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list) or not data:
        raise ValueError("country_regions.json must contain a non-empty JSON list.")
    return data


def _bbox_iou(a: dict, b: dict) -> float:
    inter_lat = max(0.0, min(a["lat_max"], b["lat_max"]) - max(a["lat_min"], b["lat_min"]))
    inter_lon = max(0.0, min(a["lon_max"], b["lon_max"]) - max(a["lon_min"], b["lon_min"]))
    inter_area = inter_lat * inter_lon
    if inter_area <= 0.0:
        return 0.0
    area_a = max(1e-9, (a["lat_max"] - a["lat_min"]) * (a["lon_max"] - a["lon_min"]))
    area_b = max(1e-9, (b["lat_max"] - b["lat_min"]) * (b["lon_max"] - b["lon_min"]))
    return inter_area / max(1e-9, area_a + area_b - inter_area)


def _nominatim_priority(item_type: str, item_class: str) -> int:
    t = item_type.lower()
    c = item_class.lower()
    if t == "administrative" and c == "boundary":
        return 0
    if t == "administrative":
        return 1
    if t in {"mountain_range", "peak", "region", "state", "province", "country"}:
        return 2
    if "claimed" in t:
        return 5
    return 3


def query_nominatim(query: str) -> list[dict]:
    """Query OSM Nominatim in English with GeoJSON polygons and deduplicated boundaries."""
    params = urllib.parse.urlencode(
        {
            "q": query,
            "format": "json",
            "limit": 8,
            "accept-language": "en",
            "polygon_geojson": "1",
            "polygon_threshold": "0.003",
        }
    )
    url = f"{NOMINATIM_URL}?{params}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept-Language": "en"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    raw_results: list[dict] = []
    for order_idx, item in enumerate(payload):
        bb = item.get("boundingbox")
        if not bb or len(bb) != 4:
            continue
        lat_min, lat_max, lon_min, lon_max = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
        # Pad point/village features to a ~20x20 km window
        if (lat_max - lat_min) < 0.16:
            c_lat = 0.5 * (lat_min + lat_max)
            lat_min, lat_max = max(-89.0, c_lat - 0.10), min(89.0, c_lat + 0.10)
        if (lon_max - lon_min) < 0.16:
            c_lon = 0.5 * (lon_min + lon_max)
            lon_min, lon_max = max(-180.0, c_lon - 0.10), min(180.0, c_lon + 0.10)

        display_name = clean_display_text(str(item.get("display_name", query)))
        short_name = clean_display_text(display_name.split(",")[0].strip() or query)
        item_type = str(item.get("type", "place"))
        item_class = str(item.get("class", ""))
        raw_geo = item.get("geojson")
        polygon_geojson = (
            raw_geo
            if isinstance(raw_geo, dict) and raw_geo.get("type") in {"Polygon", "MultiPolygon"}
            else None
        )

        raw_results.append(
            {
                "short_name": short_name,
                "display_name": display_name,
                "type": item_type,
                "class": item_class,
                "priority": _nominatim_priority(item_type, item_class),
                "order": order_idx,
                "lat_min": lat_min,
                "lat_max": lat_max,
                "lon_min": lon_min,
                "lon_max": lon_max,
                "geojson": polygon_geojson,
            }
        )

    raw_results.sort(key=lambda r: (r["priority"], r["order"]))

    deduped: list[dict] = []
    for cand in raw_results:
        is_dup = False
        cand_short = cand["short_name"].lower()
        cand_disp = cand["display_name"].lower()
        cand_is_admin = "administrative" in cand["type"].lower() or cand["class"].lower() == "boundary"

        for kept in deduped:
            kept_short = kept["short_name"].lower()
            kept_disp = kept["display_name"].lower()
            kept_is_admin = "administrative" in kept["type"].lower() or kept["class"].lower() == "boundary"

            if cand_short == kept_short and cand_is_admin and kept_is_admin:
                is_dup = True
                break
            if (cand_disp == kept_disp or cand_short == kept_short) and _bbox_iou(cand, kept) > 0.35:
                is_dup = True
                break
        if not is_dup:
            deduped.append(cand)
        if len(deduped) >= 5:
            break

    return deduped


def prompt_custom_coordinates() -> list[SearchRegion]:
    console.print("\n[bold]Custom bounding box (decimal degrees):[/bold]")
    while True:
        lat_min = prompt_float("South latitude (lat-min)", default=46.50, min_val=-89.0, max_val=89.0)
        lat_max = prompt_float("North latitude (lat-max)", default=round(lat_min + 0.20, 4), min_val=-89.0, max_val=89.0)
        if lat_min < lat_max:
            break
        console.print("[red]lat-min must be smaller than lat-max.[/red]")
    while True:
        lon_min = prompt_float("West longitude (lon-min)", default=10.90, min_val=-180.0, max_val=180.0)
        lon_max = prompt_float("East longitude (lon-max)", default=round(lon_min + 0.20, 4), min_val=-180.0, max_val=180.0)
        if lon_min < lon_max:
            break
        console.print("[red]lon-min must be smaller than lon-max.[/red]")
    label = Prompt.ask("Label", default="Custom BBox").strip() or "Custom BBox"
    return [SearchRegion(name=label, lat_min=lat_min, lat_max=lat_max, lon_min=lon_min, lon_max=lon_max)]


def parse_index_selection(raw: str, total: int) -> list[int] | None:
    text = raw.strip().lower()
    if not text:
        return list(range(total))

    only_mode = False
    if text.startswith("only "):
        only_mode = True
        text = text[5:].strip()
    elif text.startswith("keep "):
        only_mode = True
        text = text[5:].strip()

    chosen: set[int] = set()
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            bounds = token.split("-", 1)
            try:
                lo, hi = int(bounds[0].strip()), int(bounds[1].strip())
            except ValueError:
                return None
            if lo < 1 or hi > total or lo > hi:
                return None
            for num in range(lo, hi + 1):
                chosen.add(num - 1)
        else:
            try:
                num = int(token)
            except ValueError:
                return None
            if num < 1 or num > total:
                return None
            chosen.add(num - 1)

    kept = sorted(chosen) if only_mode else [i for i in range(total) if i not in chosen]
    return kept if kept else None


VALID_CONTINENTS = {"africa", "asia", "europe", "north_america", "oceania", "south_america"}
VALID_CLIMATES = {"alpine", "alpine_glacier", "arid", "subarctic", "temperate", "tropical"}
VALID_ELEVATION_CLASSES = {"low", "medium", "high", "extreme"}
VALID_RELIEF_TYPES = {"jagged_peaks", "plateau_canyon", "rolling_ridges", "volcanic", "fjord_coastal"}
VALID_FEATURES = {
    "alpine_meadow",
    "barren",
    "canyon",
    "coastal",
    "fjord",
    "forested",
    "glacier_lake",
    "glaciated",
    "karst",
    "lakes",
    "plateau",
    "river_valley",
    "snow_peaks",
    "volcanic",
}


def _normalize_climate_tag(val: str) -> str:
    low = val.strip().lower()
    if low == "alpine_glacier":
        return "alpine"
    return low


def _parse_multi_filter(val: str | list[str] | set[str] | tuple[str, ...] | None) -> set[str]:
    if not val:
        return set()
    if isinstance(val, str):
        raw_items = val.split(",")
    else:
        raw_items = []
        for item in val:
            raw_items.extend(str(item).split(","))
    out: set[str] = set()
    for token in raw_items:
        cleaned = token.strip().lower()
        if cleaned and cleaned != "any":
            out.add(cleaned)
    return out


def _validate_multi_cli_values(raw: str | None, valid_values: set[str], flag_name: str) -> list[str] | None:
    if not raw:
        return None
    tokens = sorted(_parse_multi_filter(raw))
    if not tokens:
        return None
    invalid = [t for t in tokens if t not in valid_values]
    if invalid:
        allowed = ", ".join(sorted(v for v in valid_values if v != "alpine_glacier"))
        raise ValueError(f"Invalid value(s) for {flag_name}: {', '.join(invalid)}. Allowed: {allowed}.")
    return tokens


def filter_catalog_entries(
    catalog: list[dict],
    continent: str | list[str] | None = None,
    country: str | list[str] | None = None,
    hemisphere: str | list[str] | None = None,
    climate: str | list[str] | None = None,
    elevation_class: str | list[str] | None = None,
    relief_type: str | list[str] | None = None,
    features: str | list[str] | None = None,
    exif_excluded_names: set[str] | None = None,
) -> list[dict]:
    """Filter catalog entries (OR within continent/climate/elevation/relief; strict AND for features)."""
    sel_conts = _parse_multi_filter(continent)
    sel_countries = _parse_multi_filter(country)
    sel_hemis = _parse_multi_filter(hemisphere)
    sel_clims = {_normalize_climate_tag(c) for c in _parse_multi_filter(climate)}
    sel_elevs = _parse_multi_filter(elevation_class)
    sel_rtypes = _parse_multi_filter(relief_type)
    sel_feats = _parse_multi_filter(features)

    filtered: list[dict] = []
    for entry in catalog:
        if exif_excluded_names and entry["name"] in exif_excluded_names:
            continue

        if sel_clims:
            entry_clims = {_normalize_climate_tag(str(c)) for c in entry.get("climate", [])}
            if not (entry_clims & sel_clims):
                continue

        if sel_hemis and str(entry.get("hemisphere", "")).lower() not in sel_hemis:
            continue

        if sel_conts:
            entry_cont = str(entry.get("continent", "")).lower()
            entry_aliases_low = {str(a).lower() for a in entry.get("aliases", [])}
            if entry_cont not in sel_conts and not any(
                c.replace("_", " ") in entry_aliases_low for c in sel_conts
            ):
                continue

        if sel_countries:
            countries_low = [str(c).lower() for c in entry.get("countries", [])]
            region_low = str(entry.get("region", "")).lower()
            aliases_low = [str(a).lower() for a in entry.get("aliases", [])]
            if not any(
                sc in countries_low or sc in region_low or sc in aliases_low
                for sc in sel_countries
            ):
                continue

        if sel_elevs and str(entry.get("elevation_class", "")).lower() not in sel_elevs:
            continue

        if sel_rtypes:
            entry_rt = str(entry.get("relief_type", "")).lower()
            if entry_rt:
                if entry_rt not in sel_rtypes:
                    continue
            else:
                legacy_reliefs = entry.get("relief", [])
                if isinstance(legacy_reliefs, str):
                    legacy_reliefs = [legacy_reliefs]
                legacy_low = {str(r).lower() for r in legacy_reliefs}
                if not (legacy_low & sel_rtypes):
                    continue

        if sel_feats:
            entry_feats = {str(f).lower() for f in entry.get("features", [])}
            if not sel_feats.issubset(entry_feats):
                continue

        filtered.append(entry)
    return filtered


def _prompt_multi_numbered(label: str, mapping: dict[str, str | None]) -> list[str] | None:
    while True:
        raw = Prompt.ask(label, default="1").strip()
        if not raw or raw == "1":
            return None
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if "1" in parts:
            return None
        if all(p in mapping and mapping[p] is not None for p in parts):
            return list(dict.fromkeys(mapping[p] for p in parts if mapping[p] is not None))
        valid_keys = ", ".join(sorted(mapping.keys()))
        console.print(f"[red]Enter 1 for Any, or comma-separated choices from {valid_keys}.[/red]")


def run_unknown_location_funnel(
    catalog: list[dict],
    exif_excluded_names: set[str] | None = None,
    country_catalog: list[dict] | None = None,
    prefer_countries: bool = False,
) -> list[SearchRegion]:
    if country_catalog is None:
        try:
            country_catalog = load_country_catalog()
        except Exception:
            country_catalog = []

    console.print("[cyan]Filter Search Areas[/cyan] [dim](Enter = Any; use commas like 2,3 to pick multiple)[/dim]\n")

    if country_catalog and not prefer_countries:
        console.print(
            f"  [bold]Dataset:[/bold] [1] Mountain Ranges ({len(catalog)})  "
            f"[2] Countries & Regions ({len(country_catalog)})"
        )
        ds_choice = Prompt.ask("Dataset", choices=["1", "2"], default="1")
        use_countries = ds_choice == "2"
    else:
        use_countries = bool(prefer_countries and country_catalog)

    active_catalog = country_catalog if use_countries else catalog
    active_label = "Countries & Regions" if use_countries else "Mountain Ranges"

    console.print(
        "  [bold]1. Continent:[/bold] [1] Any  [2] Europe  [3] Africa  [4] Asia  "
        "[5] N. America  [6] S. America  [7] Oceania"
    )
    sel_continent = _prompt_multi_numbered(
        "Continent",
        {
            "1": None,
            "2": "europe",
            "3": "africa",
            "4": "asia",
            "5": "north_america",
            "6": "south_america",
            "7": "oceania",
        },
    )

    console.print("  [bold]2. Hemisphere:[/bold] [1] Any  [2] Northern  [3] Southern")
    h_choice = Prompt.ask("Hemisphere", choices=["1", "2", "3"], default="1")
    sel_hemi = {"1": None, "2": "north", "3": "south"}[h_choice]

    console.print(
        "  [bold]3. Climate:[/bold] [1] Any  [2] Alpine  [3] Temperate  [4] Arid  [5] Tropical  [6] Subarctic"
    )
    sel_climate = _prompt_multi_numbered(
        "Climate",
        {
            "1": None,
            "2": "alpine",
            "3": "temperate",
            "4": "arid",
            "5": "tropical",
            "6": "subarctic",
        },
    )

    console.print(
        "  [bold]4. Elevation:[/bold] [1] Any  [2] Low (<1800m)  [3] Medium  [4] High (3000-5000m)  [5] Extreme (>5000m)"
    )
    sel_elev = _prompt_multi_numbered(
        "Elevation",
        {"1": None, "2": "low", "3": "medium", "4": "high", "5": "extreme"},
    )

    console.print(
        "  [bold]5. Relief type:[/bold] [1] Any  [2] Jagged peaks  [3] Plateau/canyon  "
        "[4] Rolling ridges  [5] Volcanic  [6] Fjord/coastal"
    )
    sel_relief_type = _prompt_multi_numbered(
        "Relief type",
        {
            "1": None,
            "2": "jagged_peaks",
            "3": "plateau_canyon",
            "4": "rolling_ridges",
            "5": "volcanic",
            "6": "fjord_coastal",
        },
    )

    console.print(
        "  [bold]6. Features (optional, comma-separated, ALL must match — AND):[/bold] "
        "[dim]alpine_meadow, barren, canyon, coastal, fjord, forested, glacier_lake, glaciated, karst, lakes, plateau, river_valley, snow_peaks, volcanic[/dim]"
    )
    raw_feats = Prompt.ask("Features", default="").strip()
    sel_features = [f.strip().lower() for f in raw_feats.split(",") if f.strip()] if raw_feats else None

    filtered = filter_catalog_entries(
        active_catalog,
        continent=sel_continent,
        hemisphere=sel_hemi,
        climate=sel_climate,
        elevation_class=sel_elev,
        relief_type=sel_relief_type,
        features=sel_features,
        exif_excluded_names=None if use_countries else exif_excluded_names,
    )

    if not filtered:
        console.print(f"\n[yellow]No {active_label.lower()} match that combination. Resetting filters.[/yellow]\n")
        return run_unknown_location_funnel(
            catalog,
            exif_excluded_names=None,
            country_catalog=country_catalog,
            prefer_countries=use_countries,
        )

    regions = [_catalog_entry_to_region(e) for e in filtered]

    tbl = Table(
        title=f"Matching {active_label} ({len(filtered)}/{len(active_catalog)})",
        box=box.SIMPLE_HEAVY,
        header_style="bold cyan",
    )
    tbl.add_column("#", justify="right", style="yellow", no_wrap=True)
    tbl.add_column("Country / Region" if use_countries else "Range", style="bold")
    tbl.add_column("Est. Download" if use_countries else "Region", style="dim")
    tbl.add_column("Climate")
    tbl.add_column("Elev", justify="center", no_wrap=True)
    tbl.add_column("Relief", style="dim")
    tbl.add_column("Area", justify="right", no_wrap=True)

    for idx, (entry, reg) in enumerate(zip(filtered, regions), start=1):
        clim_str = ", ".join(c.replace("_", "/") for c in entry.get("climate", []))
        elev_str = str(entry.get("elevation_class", "-"))
        rtype_str = str(entry.get("relief_type", "-")).replace("_", " ")
        if use_countries:
            col3 = f"~{entry.get('est_tiles', 1)} tiles (~{entry.get('est_download_mb', 30)} MB)"
        else:
            col3 = str(entry.get("region", ""))
        tbl.add_row(
            str(idx),
            entry["name"],
            col3,
            clim_str,
            elev_str,
            rtype_str,
            f"{reg.area_km2:,.0f} km²",
        )

    console.print()
    console.print(tbl)

    while True:
        raw_sel = console.input(
            f"[bold]Enter=all {len(regions)}, exclude '2,5', or 'only 1,3':[/bold] "
        ).strip()
        kept_indices = parse_index_selection(raw_sel, len(regions))
        if kept_indices is not None:
            return [regions[i] for i in kept_indices]
        console.print(f"[red]Invalid selection (valid range: 1..{len(regions)}).[/red]")


def match_catalog_query(query: str, catalog: list[dict]) -> list[dict]:
    """Match query against range name, region, or alias with word-boundary precision."""
    q = re.sub(r"\s+", " ", query.strip().lower())
    if len(q) < 2:
        return []

    q_core = re.sub(r"\s+(mountains?|range|mtns?)$", "", q).strip() or q
    query_variants = {q, q_core}
    if "rockies" in q:
        query_variants.update({"rocky mountains", "rockies"})
    if q_core in ("himalaya", "himalayas"):
        query_variants.add("himalayas")
    if q_core in ("patagonia", "patagonian andes"):
        query_variants.add("patagonian andes")
    if q_core in ("carpathian", "carpathians"):
        query_variants.add("carpathians")
    if q_core in ("appalachian", "appalachians"):
        query_variants.add("appalachian")

    exact_name_hits: list[dict] = []
    region_alias_hits: list[dict] = []
    partial_name_hits: list[dict] = []
    q_word_patterns = [re.compile(rf"\b{re.escape(v)}\b") for v in query_variants if len(v) >= 2]

    for entry in catalog:
        name_low = entry["name"].lower()
        base_low = re.sub(r"\s*\([^)]*\)", "", name_low).strip()
        base_core = re.sub(r"\s+(mountains?|range)$", "", base_low).strip()

        if q in (name_low, base_low) or q_core in (base_low, base_core):
            exact_name_hits.append(entry)
            continue

        region_parts = [p.strip().lower() for p in re.split(r"[/,]", entry.get("region", "")) if p.strip()]
        country_vals = [str(c).strip().lower() for c in entry.get("countries", []) if str(c).strip()]
        alias_vals = [str(a).strip().lower() for a in entry.get("aliases", []) if str(a).strip()]
        if any(v in region_parts or v in country_vals or v in alias_vals for v in query_variants):
            region_alias_hits.append(entry)
            continue

        feature_vals = [str(f).strip().lower().replace("_", " ") for f in entry.get("features", [])]
        rtype_val = str(entry.get("relief_type", "")).strip().lower().replace("_", " ")
        if len(q) >= 4 and (
            any(v in name_low for v in query_variants if len(v) >= 4)
            or any(pat.search(entry.get("region", "").lower()) for pat in q_word_patterns)
            or any(pat.search(c) for pat in q_word_patterns for c in country_vals)
            or any(pat.search(a) for pat in q_word_patterns for a in alias_vals)
            or any(v == f or v == rtype_val for v in query_variants for f in feature_vals)
        ):
            partial_name_hits.append(entry)

    return exact_name_hits or region_alias_hits or partial_name_hits


def _catalog_entry_to_region(entry: dict) -> SearchRegion:
    region_sub = str(entry.get("region") or entry.get("country") or "").strip()
    name = str(entry["name"]).strip()
    if region_sub and region_sub.lower() != name.lower() and f"({region_sub.lower()})" not in name.lower():
        display = f"{name} ({region_sub})"
    else:
        display = name
    return SearchRegion(
        name=display,
        lat_min=float(entry["lat_min"]),
        lat_max=float(entry["lat_max"]),
        lon_min=float(entry["lon_min"]),
        lon_max=float(entry["lon_max"]),
        subtitle=region_sub,
    )


def run_step2_select_regions(exif_excluded_names: set[str] | None = None) -> list[SearchRegion]:
    print_step_header(
        2,
        "Search Area",
        "Enter a range, country/code, 'countries' to browse country presets, 'custom' for a bbox, or blank for terrain filter.",
    )
    catalog = load_mountain_catalog()
    try:
        country_catalog = load_country_catalog()
    except Exception:
        country_catalog = []

    while True:
        query = console.input("[bold]Location / range (Enter=filter, 'countries'=presets, 'custom'=bbox):[/bold] ").strip()
        if not query:
            return run_unknown_location_funnel(
                catalog, exif_excluded_names=exif_excluded_names, country_catalog=country_catalog
            )
        if query.lower() == "countries":
            return run_unknown_location_funnel(
                catalog,
                exif_excluded_names=exif_excluded_names,
                country_catalog=country_catalog,
                prefer_countries=True,
            )
        if query.lower() == "custom":
            return prompt_custom_coordinates()

        q_low = query.lower()
        exact_country_code = [e for e in country_catalog if str(e.get("code", "")).lower() == q_low]
        country_hits = exact_country_code or match_catalog_query(query, country_catalog)
        catalog_hits = match_catalog_query(query, catalog)

        if country_hits and (exact_country_code or not catalog_hits):
            tbl = Table(title=f"Countries & Regions for '{query}'", box=box.SIMPLE_HEAVY, header_style="bold cyan")
            tbl.add_column("#", justify="right", style="yellow", no_wrap=True)
            tbl.add_column("Country / Region", style="bold")
            tbl.add_column("Code", style="dim", no_wrap=True)
            tbl.add_column("Est. Download", style="dim", no_wrap=True)
            tbl.add_column("Area", justify="right", no_wrap=True)
            c_regs = [_catalog_entry_to_region(e) for e in country_hits]
            for i, (e, r) in enumerate(zip(country_hits, c_regs), start=1):
                tbl.add_row(
                    str(i),
                    e["name"],
                    str(e.get("code", "")),
                    f"~{e.get('est_tiles', 1)} tiles (~{e.get('est_download_mb', 30)} MB)",
                    f"{r.area_km2:,.0f} km²",
                )
            console.print(tbl)
            valid_c = {str(i) for i in range(1, len(country_hits) + 1)} | {"a", "n"}
            while True:
                sel = Prompt.ask(
                    f"Select 1..{len(country_hits)}, [a] all, or [n] OSM Nominatim",
                    default="1" if len(country_hits) == 1 else "a",
                ).strip().lower()
                if sel in valid_c:
                    break
                console.print("[red]Invalid choice.[/red]")
            if sel == "a":
                return c_regs
            if sel != "n":
                return [c_regs[int(sel) - 1]]

        if catalog_hits:
            if len(catalog_hits) == 1:
                entry = catalog_hits[0]
                region = _catalog_entry_to_region(entry)
                console.print(
                    Panel(
                        f"[bold]Range:[/bold]  {entry['name']} ({entry['region']})\n"
                        f"[bold]BBox:[/bold]   Lat {region.lat_min:.4f}..{region.lat_max:.4f}, "
                        f"Lon {region.lon_min:.4f}..{region.lon_max:.4f} ({region.area_km2:,.0f} km²)",
                        title="Catalog Match",
                        border_style="green",
                    )
                )
                sel = Prompt.ask("Use range [1] or query OSM Nominatim [n]", choices=["1", "n", "N"], default="1").lower()
                if sel == "1":
                    return [region]
            else:
                tbl = Table(title=f"Catalog Ranges for '{query}'", box=box.SIMPLE_HEAVY, header_style="bold cyan")
                tbl.add_column("#", justify="right", style="yellow", no_wrap=True)
                tbl.add_column("Range", style="bold")
                tbl.add_column("Region", style="dim")
                tbl.add_column("Area", justify="right", no_wrap=True)
                regs_tmp = [_catalog_entry_to_region(e) for e in catalog_hits]
                for i, (e, r) in enumerate(zip(catalog_hits, regs_tmp), start=1):
                    tbl.add_row(str(i), e["name"], e["region"], f"{r.area_km2:,.0f} km²")
                console.print(tbl)

                valid_opts = {str(i) for i in range(1, len(catalog_hits) + 1)} | {"a", "n"}
                while True:
                    sel = Prompt.ask(
                        f"Select 1..{len(catalog_hits)}, [a] all, or [n] OSM Nominatim",
                        default="a",
                    ).strip().lower()
                    if sel in valid_opts:
                        break
                    console.print("[red]Invalid choice.[/red]")

                if sel == "a":
                    return regs_tmp
                if sel != "n":
                    return [regs_tmp[int(sel) - 1]]

        nom_results: list[dict] = []
        nom_error: str | None = None
        with console.status(f"[cyan]Querying OSM Nominatim for '{query}'...[/cyan]", spinner="dots"):
            try:
                nom_results = query_nominatim(query)
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                nom_error = str(exc)

        if nom_results:
            if len(nom_results) == 1:
                pick = nom_results[0]
            else:
                tbl = Table(title=f"OSM Nominatim: '{query}'", box=box.SIMPLE_HEAVY, header_style="bold cyan")
                tbl.add_column("#", justify="right", style="yellow", no_wrap=True)
                tbl.add_column("Location", style="bold")
                tbl.add_column("Type", style="dim", no_wrap=True)
                tbl.add_column("Boundary", style="dim", no_wrap=True)
                tbl.add_column("Area", justify="right", no_wrap=True)
                for i, item in enumerate(nom_results, start=1):
                    reg_tmp = SearchRegion(
                        item["short_name"], item["lat_min"], item["lat_max"], item["lon_min"], item["lon_max"]
                    )
                    bnd = "Polygon" if item.get("geojson") else "BBox"
                    tbl.add_row(str(i), item["display_name"], item["type"], bnd, f"{reg_tmp.area_km2:,.0f} km²")
                console.print(tbl)
                idx = prompt_int("Select match", default=1, min_val=1, max_val=len(nom_results))
                pick = nom_results[idx - 1]

            region = SearchRegion(
                name=pick["short_name"],
                lat_min=pick["lat_min"],
                lat_max=pick["lat_max"],
                lon_min=pick["lon_min"],
                lon_max=pick["lon_max"],
                subtitle=pick["display_name"],
                polygon_geojson=pick.get("geojson"),
            )
            bnd_str = "GeoJSON polygon" if region.polygon_geojson is not None else "Bounding box"
            console.print(
                Panel(
                    f"[bold]Place:[/bold]    {pick['display_name']}\n"
                    f"[bold]Boundary:[/bold] {bnd_str} ({region.area_km2:,.0f} km²)\n"
                    f"[bold]BBox:[/bold]     Lat {region.lat_min:.4f}..{region.lat_max:.4f}, "
                    f"Lon {region.lon_min:.4f}..{region.lon_max:.4f}",
                    title="OSM Nominatim",
                    border_style="green",
                )
            )
            if region.area_km2 > LARGE_NOMINATIM_AREA_KM2:
                est_step = min(
                    HARD_MAX_COARSE_STEP_M,
                    max(
                        1500.0,
                        round(math.sqrt((region.area_km2 * 1_000_000.0) / float(TARGET_COARSE_POINTS)) / 250.0) * 250.0,
                    ),
                )
                console.print(
                    f"[yellow]Warning: Large area ({region.area_km2:,.0f} km²). Coarse pass uses ~{est_step:,.0f} m "
                    "spacing, which can miss narrow valley viewpoints. Consider narrowing to a range or province.[/yellow]"
                )
            if Confirm.ask("Use this search area?", default=True):
                return [region]
            continue

        if nom_error:
            console.print(f"[yellow]Nominatim unavailable: {nom_error}[/yellow]")
        else:
            console.print(f"[yellow]No results for '{query}'.[/yellow]")


# Step 3: FOV/azimuth filters & 3-pass matching engine

def default_fovs_for_aspect(photo_aspect: float) -> str:
    if photo_aspect < 0.95:
        return DEFAULT_PORTRAIT_FOVS
    if photo_aspect > 2.0:
        return DEFAULT_WIDE_CROP_FOVS
    return DEFAULT_FOVS


def resolve_telephoto_limits(fovs_list: list[float], requested_min_relief: float) -> tuple[float, float]:
    """Expand ray distance and relax relief floor automatically for telephoto lenses."""
    if fovs_list and min(fovs_list) <= TELEPHOTO_FOV_THRESH_DEG:
        return TELEPHOTO_MAX_DIST_KM, min(float(requested_min_relief), TELEPHOTO_MIN_RELIEF_DEG)
    return DEFAULT_MAX_DIST_KM, float(requested_min_relief)


def expand_local_fov_polish(
    base_fovs: list[float],
    winner_fovs: list[float],
    include_base: bool = True,
    max_added: int = 8,
) -> list[float]:
    """Add +-1 deg local FOV polish values around winning coarse/medium FOVs."""
    base_clean = sorted({round(float(f), 2) for f in base_fovs})
    lo_bound = max(5.0, min(base_clean) - 1.0) if base_clean else 5.0
    hi_bound = min(165.0, max(base_clean) + 1.0) if base_clean else 165.0

    result: set[float] = set(base_clean) if include_base else set()
    added: list[float] = []
    seen_winners: list[float] = []
    for wf in winner_fovs:
        r_wf = round(float(wf), 2)
        if r_wf not in seen_winners:
            seen_winners.append(r_wf)

    for wf in seen_winners:
        result.add(wf)
        for delta in (-1.0, 1.0):
            cand = round(wf + delta, 2)
            if cand < lo_bound or cand > hi_bound:
                continue
            if any(abs(cand - ex) < 0.45 for ex in result):
                continue
            if len(added) < max_added:
                result.add(cand)
                added.append(cand)

    return sorted(result)


def get_target_coarse_points() -> int:
    cores = os.cpu_count() or 4
    return TARGET_COARSE_POINTS_8C if cores >= 8 else TARGET_COARSE_POINTS


def prompt_vantage_point(default: str = "any") -> str:
    """Optional topographic vantage point selector (TPI filter)."""
    default_num = {"any": "1", "valley": "2", "slope": "3", "ridge": "4"}.get(default, "1")
    console.print("[cyan]Vantage Point (Optional, Enter=Any):[/cyan]")
    console.print("  [bold][1] Any[/bold] — Keep all viewpoints (recommended when unsure).")
    console.print(
        "  [bold][2] Valley / Flat[/bold] — Valley floor, basin, or flat plateau looking up at surrounding peaks."
    )
    console.print(
        "  [bold][3] Mid-Slope / Terrace[/bold] — Mountain flank, ski slope, cliff rim, or balcony with taller peaks nearby or behind you."
    )
    console.print(
        "  [bold][4] Ridge / Summit[/bold] — Highest local crest or peak (higher than terrain within ~2.5 km); "
        "not for ski slopes or viewpoints below taller peaks."
    )
    console.print(
        "[dim]Tip: Ski slopes and cliff rims are usually Mid-Slope, not Ridge. Leave on Any when unsure.[/dim]"
    )
    choice = Prompt.ask("Vantage", choices=["1", "2", "3", "4"], default=default_num)
    return {"1": "any", "2": "valley", "3": "slope", "4": "ridge"}[choice]


def prompt_lake_filter(default: str = "off") -> str:
    """Optional offline hybrid lake proximity filter selector."""
    default_num = {"off": "1", "shore": "2", "visible": "3"}.get(default, "1")
    console.print("[cyan]Lake Nearby? (Optional, Enter=Off):[/cyan]")
    console.print("  [bold][1] Off[/bold] — No lake filtering (leave Off for tiny ponds, rivers without lakes, or if unsure).")
    console.print("  [bold][2] Right by the shore (1.5 km)[/bold] — Standing right at the water's edge or a lakeside viewpoint.")
    console.print("  [bold][3] Lake visible nearby (5.0 km)[/bold] — Looking down at a lake from a slope/road or zoomed across a lake.")
    choice = Prompt.ask("Lake filter", choices=["1", "2", "3"], default=default_num)
    return {"1": "off", "2": "shore", "3": "visible"}[choice]


def prompt_step3_filters(current: SearchFilters, exif_info: dict | None, photo_aspect: float = 1.5) -> SearchFilters:
    print_step_header(3, "FOV & Azimuth", "Defaults to 360° azimuth with EXIF or standard lens FOVs.")

    if exif_info is not None:
        default_fovs = exif_info["fovs_str"]
        cam_note = f" ({exif_info['camera']})" if exif_info.get("camera") else ""
        console.print(
            f"[green]EXIF:[/green] {exif_info['f35_mm']:.0f}mm eq.{cam_note} -> ~{exif_info['hfov_deg']:.1f}° HFOV "
            f"(default FOVs: [bold]{default_fovs}°[/bold]).\n"
        )
    else:
        default_fovs = default_fovs_for_aspect(photo_aspect)
        orient = "portrait" if photo_aspect < 0.95 else "landscape"
        console.print(f"[dim]No EXIF focal length. Default ({orient}): {default_fovs}°.[/dim]")
        console.print(
            "[dim]FOV presets: ultrawide (70-115°), standard (45-75°), telephoto_mid (25-50°), "
            "telephoto (20-42°), heavy_tele (10-26°). When unsure, choose a slightly wider preset.[/dim]\n"
        )

    vantage_note = f", vantage={VANTAGE_LABELS.get(current.vantage, 'Any')}" if current.vantage != "any" else ""
    lake_note = f", lake={LAKE_FILTER_LABELS.get(current.lake_filter, 'Off')}" if current.lake_filter != "off" else ""
    haze_note = ", 3D-haze=ON" if current.use_haze_3d else ", 3D-haze=OFF"
    azi_desc = (
        f"{current.azi_min:g}°..{current.azi_max:g}°"
        if not (current.azi_min == 0.0 and current.azi_max == 360.0)
        else "360°"
    )
    prompt_text = (
        f"[bold]Enter=auto ({default_fovs}°, {azi_desc}{vantage_note}{lake_note}{haze_note}), "
        "preset name, custom FOVs (e.g. 25,35), or 'f' for filters:[/bold] "
    )
    while True:
        raw = console.input(prompt_text).strip()
        if not raw:
            return SearchFilters(
                azi_min=current.azi_min,
                azi_max=current.azi_max,
                fovs=default_fovs,
                min_relief=DEFAULT_MIN_RELIEF_DEG,
                vantage=current.vantage,
                lake_filter=current.lake_filter,
                use_haze_3d=current.use_haze_3d,
                trace_mode=current.trace_mode,
                ridges_path=current.ridges_path,
            )
        if raw.lower() in FOV_PRESETS:
            return SearchFilters(
                azi_min=current.azi_min,
                azi_max=current.azi_max,
                fovs=FOV_PRESETS[raw.lower()],
                min_relief=DEFAULT_MIN_RELIEF_DEG,
                vantage=current.vantage,
                lake_filter=current.lake_filter,
                use_haze_3d=current.use_haze_3d,
                trace_mode=current.trace_mode,
                ridges_path=current.ridges_path,
            )
        if raw.lower() == "f":
            console.print("[dim]Azimuth: 0=N, 90=E, 180=S, 270=W (wrap-around supported, e.g. 315 to 45).[/dim]")
            azi_min = prompt_float("Min azimuth (deg)", default=current.azi_min, min_val=0.0, max_val=360.0)
            azi_max = prompt_float("Max azimuth (deg)", default=current.azi_max, min_val=0.0, max_val=360.0)
            fovs = prompt_fov_list(default=default_fovs)
            min_relief = prompt_float("Min relief in FOV (deg)", default=current.min_relief, min_val=0.0, max_val=30.0)
            vantage = prompt_vantage_point(default=current.vantage)
            lake_filter = prompt_lake_filter(default=current.lake_filter)
            use_haze_3d = Confirm.ask("Enable 3D haze & multi-ridge matching?", default=current.use_haze_3d)
            return SearchFilters(
                azi_min=azi_min,
                azi_max=azi_max,
                fovs=fovs,
                min_relief=min_relief,
                vantage=vantage,
                lake_filter=lake_filter,
                use_haze_3d=use_haze_3d,
                trace_mode=current.trace_mode,
                ridges_path=current.ridges_path,
            )

        custom_fovs = validate_fov_string(raw)
        if custom_fovs is not None:
            return SearchFilters(
                azi_min=current.azi_min,
                azi_max=current.azi_max,
                fovs=custom_fovs,
                min_relief=DEFAULT_MIN_RELIEF_DEG,
                vantage=current.vantage,
                lake_filter=current.lake_filter,
                use_haze_3d=current.use_haze_3d,
                trace_mode=current.trace_mode,
                ridges_path=current.ridges_path,
            )
        console.print("[red]Invalid input. Press Enter, enter a preset name, comma-separated FOVs, or 'f'.[/red]")


def split_region_into_chunks(region: SearchRegion) -> list[SearchRegion]:
    """Split large regions into <= 2.0° x 2.5° chunks to bound peak RAM."""
    lat_span = region.lat_max - region.lat_min
    lon_span = region.lon_max - region.lon_min
    n_lat = max(1, math.ceil(lat_span / MAX_CHUNK_LAT_DEG))
    n_lon = max(1, math.ceil(lon_span / MAX_CHUNK_LON_DEG))
    if n_lat == 1 and n_lon == 1:
        return [region]

    chunks: list[SearchRegion] = []
    dlat = lat_span / n_lat
    dlon = lon_span / n_lon
    for i in range(n_lat):
        for j in range(n_lon):
            chunks.append(
                SearchRegion(
                    name=region.name,
                    lat_min=region.lat_min + i * dlat,
                    lat_max=region.lat_min + (i + 1) * dlat,
                    lon_min=region.lon_min + j * dlon,
                    lon_max=region.lon_min + (j + 1) * dlon,
                    subtitle=region.subtitle,
                    polygon_geojson=region.polygon_geojson,
                )
            )
    return chunks


def estimate_grid_points(region: SearchRegion, grid_step_m: float) -> int:
    lat_mid = 0.5 * (region.lat_min + region.lat_max)
    dlat = grid_step_m / METERS_PER_DEG_LAT
    dlon = grid_step_m / (METERS_PER_DEG_LAT * max(0.05, math.cos(math.radians(lat_mid))))
    n_lat = max(1, int(math.floor((region.lat_max - region.lat_min) / dlat)) + 1)
    n_lon = max(1, int(math.floor((region.lon_max - region.lon_min) / dlon)) + 1)
    return n_lat * n_lon


def estimate_scan_seconds(
    num_chunks: int,
    est_coarse_pts: int,
    total_area_km2: float,
    num_fovs: int = 6,
) -> float:
    cores = max(2, min(16, os.cpu_count() or 4))
    core_scale = (8.0 / float(min(12, cores))) ** 0.70
    fov_scale = max(0.65, min(2.2, 0.73 + 0.045 * max(1, int(num_fovs))))
    est_r1_s = num_chunks * 0.55 + (est_coarse_pts / 2600.0) * core_scale * fov_scale + 1.5
    est_cands = min(COARSE_TOP_CANDIDATES, max(4, int(round(total_area_km2 / 40.0))))
    est_r2_s = est_cands * 0.21 * core_scale * fov_scale + 2.0
    est_r3_s = FINAL_TOP_K * 0.65 * core_scale * fov_scale + 1.5
    return max(5.0, est_r1_s + est_r2_s + est_r3_s)


def choose_coarse_grid_step(
    chunks: list[SearchRegion],
    vantage: str = "any",
    lake_filter: str = "off",
) -> tuple[float, int, float]:
    total_area_km2 = sum(c.area_km2 for c in chunks)
    target_pts = get_target_coarse_points()

    # Scale effective area by expected point survival from vantage & lake filters
    # so filtered scans use sharper Pass-1 grids without exceeding the point budget.
    area_scale = 1.0
    min_step = MIN_COARSE_STEP_M
    if lake_filter == "shore":
        area_scale *= 0.12
        min_step = 400.0
    elif lake_filter == "visible":
        area_scale *= 0.32
    if vantage != "any":
        area_scale *= 0.52

    eff_area = total_area_km2 * area_scale
    if target_pts >= TARGET_COARSE_POINTS_8C:
        if lake_filter == "shore" and eff_area <= 28_000.0:
            step = 400.0
        elif eff_area <= 52_000.0:
            step = max(min_step, 500.0)
        elif eff_area <= 100_000.0:
            step = 750.0
        elif eff_area <= 185_000.0:
            step = 1000.0
        elif eff_area <= 290_000.0:
            step = 1250.0
        else:
            raw_step = math.sqrt((eff_area * 1_000_000.0) / float(target_pts))
            step = min(HARD_MAX_COARSE_STEP_M, max(1500.0, raw_step))
            step = round(step / 250.0) * 250.0
    else:
        if lake_filter == "shore" and eff_area <= 18_000.0:
            step = 400.0
        elif eff_area <= 35_000.0:
            step = max(min_step, 500.0)
        elif eff_area <= 55_000.0:
            step = 750.0
        elif eff_area <= 100_000.0:
            step = 1000.0
        elif eff_area <= 180_000.0:
            step = 1250.0
        else:
            raw_step = math.sqrt((eff_area * 1_000_000.0) / float(target_pts))
            step = min(HARD_MAX_COARSE_STEP_M, max(1500.0, raw_step))
            step = round(step / 250.0) * 250.0

    est_points = int(round(sum(estimate_grid_points(c, step) for c in chunks) * area_scale))
    return step, max(1, est_points), total_area_km2


def parse_search_results(stdout: str, region_name: str, index_path: Path) -> list[dict]:
    matches: list[dict] = []
    lines = stdout.splitlines()
    row_re = re.compile(
        r"^#(\d+)\s+NCC:\s*([-\d.]+)\s*\|\s*Lat:\s*([-\d.]+),\s*Lon:\s*([-\d.]+)\s*"
        r"\(([-\d.]+)\s*m\)\s*\|\s*Azi:\s*([\d.]+)°\s*\|\s*FOV:\s*([\d.]+)°"
        r"(?:\s*\|\s*Roll:\s*([+-]?[\d.]+)°)?"
    )
    url_re = re.compile(r"PeakFinder:\s*(https?://\S+)")

    i = 0
    while i < len(lines):
        m = row_re.match(lines[i].strip())
        if m:
            url = ""
            if i + 1 < len(lines):
                mu = url_re.search(lines[i + 1])
                if mu:
                    url = mu.group(1)
                    i += 1
            matches.append(
                {
                    "ncc": float(m.group(2)),
                    "lat": float(m.group(3)),
                    "lon": float(m.group(4)),
                    "elev": float(m.group(5)),
                    "azi": float(m.group(6)),
                    "fov": float(m.group(7)),
                    "roll": float(m.group(8)) if m.group(8) is not None else 0.0,
                    "url": url,
                    "region": region_name,
                    "index_path": index_path,
                }
            )
        i += 1
    return matches


def nms_top_matches(candidates: list[dict], top_k: int, min_dist_km: float) -> list[dict]:
    ordered = sorted(candidates, key=lambda item: item["ncc"], reverse=True)
    selected: list[dict] = []
    for cand in ordered:
        if min_dist_km > 0.0:
            if any(haversine_km(cand["lat"], cand["lon"], s["lat"], s["lon"]) < min_dist_km for s in selected):
                continue
        selected.append(dict(cand))
        if len(selected) >= top_k:
            break
    for rank, item in enumerate(selected, start=1):
        item["rank"] = rank
    return selected


def select_balanced_coarse_candidates(
    candidates: list[dict],
    region_names: list[str],
    top_k: int = COARSE_TOP_CANDIDATES,
    min_dist_km: float = COARSE_MIN_DIST_KM,
) -> list[dict]:
    """Select up to top_k distinct candidates with a per-region minimum quota."""
    unique_regions = list(dict.fromkeys(region_names))
    if len(unique_regions) <= 1:
        return nms_top_matches(candidates, top_k=top_k, min_dist_km=min_dist_km)

    per_region_quota = min(MIN_PER_REGION_QUOTA, max(2, top_k // len(unique_regions)))
    selected: list[dict] = []

    def can_add(cand: dict) -> bool:
        if min_dist_km <= 0.0:
            return True
        return all(haversine_km(cand["lat"], cand["lon"], s["lat"], s["lon"]) >= min_dist_km for s in selected)

    for r_name in unique_regions:
        reg_cands = sorted(
            (c for c in candidates if c["region"] == r_name),
            key=lambda item: item["ncc"],
            reverse=True,
        )
        added = 0
        for cand in reg_cands:
            if can_add(cand):
                selected.append(cand)
                added += 1
                if added >= per_region_quota or len(selected) >= top_k:
                    break
        if len(selected) >= top_k:
            break

    if len(selected) < top_k:
        for cand in sorted(candidates, key=lambda item: item["ncc"], reverse=True):
            if can_add(cand):
                selected.append(cand)
                if len(selected) >= top_k:
                    break

    selected.sort(key=lambda item: item["ncc"], reverse=True)
    for rank, item in enumerate(selected, start=1):
        item["rank"] = rank
    return selected


def run_index_subprocess(
    region: SearchRegion,
    grid_step_m: float,
    out_npz: Path,
    max_slope_deg: float = DEFAULT_MAX_SLOPE_DEG,
    polygon_file: Path | None = None,
    max_cache_mb: float | None = None,
    vantage: str = "any",
    on_status: Callable[[str], None] | None = None,
) -> tuple[int, str]:
    cache_mb = DEFAULT_MAX_CACHE_MB if max_cache_mb is None else max_cache_mb
    cmd = [
        get_python_executable(),
        "-u",
        str(SCRIPT_INDEX),
        "--lat-min",
        f"{region.lat_min:.6f}",
        "--lat-max",
        f"{region.lat_max:.6f}",
        "--lon-min",
        f"{region.lon_min:.6f}",
        "--lon-max",
        f"{region.lon_max:.6f}",
        "--grid-step",
        f"{grid_step_m:g}",
        "--max-dist",
        f"{DEFAULT_MAX_DIST_KM:g}",
        "--max-slope",
        f"{max_slope_deg:g}",
        "--vantage",
        vantage,
        "--min-chunk-relief",
        f"{DEFAULT_MIN_CHUNK_RELIEF_M:g}",
        "--cache-dir",
        str(DEM_CACHE_DIR),
        "--max-cache-mb",
        f"{cache_mb:g}",
        "--output",
        str(out_npz),
    ]
    if polygon_file is not None and polygon_file.is_file():
        cmd.extend(["--polygon-file", str(polygon_file)])

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if on_status:
        on_status("Checking DEM tiles...")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None and proc.stderr is not None

    stdout_lines: list[str] = []
    for line in proc.stdout:
        stdout_lines.append(line)
        s = line.strip()
        if on_status:
            if s.startswith("Downloading:"):
                on_status("Downloading Copernicus DEM tiles...")
            elif s.startswith("DEM loaded") or s.startswith("Computing"):
                on_status("Computing 360° horizon profiles...")

    stderr_out = proc.stderr.read()
    ret = proc.wait()
    if ret != 0:
        return ret, stderr_out.strip() or "".join(stdout_lines).strip()
    return 0, "".join(stdout_lines)


def run_search_subprocess(
    skyline_path: Path,
    index_path: Path,
    filters: SearchFilters,
    photo_aspect: float,
    top_k: int,
    min_dist_km: float,
    rolls: str = "0",
    weights_path: Path | None = None,
    haze_path: Path | None = None,
    plot_path: Path | None = None,
) -> tuple[bool, str]:
    cmd = [
        get_python_executable(),
        str(SCRIPT_SEARCH),
        "--skyline",
        str(skyline_path),
        "--index",
        str(index_path),
        "--top",
        str(top_k),
        "--fovs",
        filters.fovs,
        f"--rolls={rolls}",
        "--azi-min",
        f"{filters.azi_min:g}",
        "--azi-max",
        f"{filters.azi_max:g}",
        "--min-dist-km",
        f"{min_dist_km:g}",
        "--min-relief",
        f"{filters.min_relief:g}",
        "--detrend-weight",
        f"{DEFAULT_DETREND_WEIGHT:g}",
        "--deriv-weight",
        f"{DEFAULT_DERIV_WEIGHT:g}",
        "--aspect",
        f"{photo_aspect:.4f}",
    ]
    if weights_path is not None and weights_path.is_file():
        cmd.extend(["--weights", str(weights_path)])
    if haze_path is not None and haze_path.is_file():
        cmd.extend(["--haze", str(haze_path)])
    if plot_path is not None:
        cmd.extend(["--plot", str(plot_path)])

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return False, proc.stderr.strip() or proc.stdout.strip()
    return True, proc.stdout


def format_duration(seconds: float) -> str:
    sec = max(1, int(round(seconds)))
    if sec < 60:
        return f"~{sec}s"
    mins, rem = divmod(sec, 60)
    return f"~{mins}m {rem:02d}s"


def _format_live_status(stage_msg: str, best_ncc: float | None) -> str:
    score_txt = f"[bold green]{best_ncc:.4f}[/bold green]" if best_ncc is not None else "[dim]—[/dim]"
    return f"[dim]{stage_msg}[/dim]  [dim]|[/dim]  Best NCC: {score_txt}"


def compute_confidence_assessment(
    final_results: list[dict],
    candidate_pool: list[dict] | None = None,
    trace_mode: str = "auto",
    multi_layer: bool = False,
) -> dict:
    """Rate match confidence (HIGH / MEDIUM / LOW) from Top-1 score, gap to #2, and Z-score."""
    if not final_results:
        return {
            "level": "LOW",
            "label": "LOW / AMBIGUOUS",
            "top1": 0.0,
            "gap": 0.0,
            "z_score": None,
            "tip": (
                "No clear match found. The skyline may be blocked, too flat, or outside the search box. "
                "Try refining the ridge line, erasing clouds/trees with N, or widening the search area."
            ),
        }

    top1 = float(final_results[0]["ncc"])
    gap = float(top1 - final_results[1]["ncc"]) if len(final_results) >= 2 else 0.03

    bg_scores: list[float] = []
    if candidate_pool:
        distinct_bg = nms_top_matches(candidate_pool, top_k=25, min_dist_km=FINAL_MIN_DIST_KM)
        bg_scores = [float(c["ncc"]) for c in distinct_bg[1:]]
    if len(bg_scores) < 2:
        bg_scores = [float(c["ncc"]) for c in final_results[1:]]

    z_score: float | None = None
    if len(bg_scores) >= 2:
        mean_bg = sum(bg_scores) / float(len(bg_scores))
        var_bg = sum((x - mean_bg) ** 2 for x in bg_scores) / float(len(bg_scores))
        std_bg = math.sqrt(var_bg)
        if std_bg > 1e-5:
            z_score = (top1 - mean_bg) / std_bg

    is_strict_detail = (trace_mode == "manual") or bool(multi_layer)

    # HIGH requires both a high absolute score and a clear margin over #2.
    if (top1 >= 0.91 and gap >= 0.025) or (
        top1 >= 0.92 and gap >= 0.015 and z_score is not None and z_score >= 3.5
    ):
        level = "HIGH"
        label = "HIGH CONFIDENCE"
        tip = "High score with clear margin over #2."
    elif (
        (top1 >= 0.88 and gap >= 0.012)
        or (top1 >= 0.90 and gap >= 0.008 and z_score is not None and z_score >= 3.0)
        or (top1 >= 0.78 and gap >= 0.025 and z_score is not None and z_score >= 3.0)
        or (
            is_strict_detail
            and top1 >= 0.80
            and (gap >= 0.020 or (gap >= 0.015 and z_score is not None and z_score >= 2.5))
        )
    ):
        level = "MEDIUM"
        label = "MEDIUM CONFIDENCE"
        if top1 < 0.88:
            tip = (
                "Clear lead over #2 at a moderate score (normal in Manual or multi-ridge mode). "
                "Check the horizon overlay and PeakFinder to confirm."
            )
        else:
            tip = "Check the horizon overlay and PeakFinder to confirm."
    else:
        level = "LOW"
        label = "LOW / AMBIGUOUS"
        tip = (
            "Weak separation from other locations. The skyline may be blocked, generic, or outside the search area. "
            "Try refining the ridge line, erasing trees or clouds (N), or adjusting the search area."
        )

    return {
        "level": level,
        "label": label,
        "top1": top1,
        "gap": gap,
        "z_score": z_score,
        "tip": tip,
    }


_module_lock = threading.Lock()
_index_mod = None
_search_mod = None


def get_index_module():
    global _index_mod
    with _module_lock:
        if _index_mod is None:
            p_str = str(PROJECT_DIR)
            if p_str not in sys.path:
                sys.path.insert(0, p_str)
            _index_mod = importlib.import_module("2_index_dem")
        return _index_mod


def get_search_module():
    global _search_mod
    with _module_lock:
        if _search_mod is None:
            p_str = str(PROJECT_DIR)
            if p_str not in sys.path:
                sys.path.insert(0, p_str)
            _search_mod = importlib.import_module("3_search")
        return _search_mod


def format_search_hit(m: dict, region_name: str, index_path: Path | None = None, horizon_row=None) -> dict:
    lat = float(m["lat"])
    lon = float(m["lon"])
    azi = float(m["azi"])
    fov = float(m["fov"])
    hit = {
        "ncc": float(m["score"]),
        "lat": lat,
        "lon": lon,
        "elev": float(m["elevation"]),
        "azi": azi,
        "fov": fov,
        "roll": float(m.get("roll", 0.0)),
        "pitch": float(m.get("pitch", 0.0)),
        "start_idx": int(m.get("start_idx", 0)),
        "n_bins": int(m.get("n_bins", 0)),
        "grid_idx": int(m.get("grid_idx", 0)),
        "url": f"https://www.peakfinder.com/?lat={lat:.5f}&lng={lon:.5f}&azi={azi:.1f}&fov={fov:g}",
        "region": region_name,
        "index_path": index_path,
    }
    if horizon_row is not None:
        hit["horizon_row"] = horizon_row
    return hit


def cluster_candidates_spatially(
    candidates: list[dict],
    half_box_m: float,
    max_lat_span: float = 1.6,
    max_lon_span: float = 2.0,
) -> list[tuple[tuple[float, float, float, float], list[tuple[int, dict, SearchRegion]]]]:
    """
    Group candidate bounding boxes into compact spatial clusters (<= max_lat_span x max_lon_span)
    so each cluster loads a single DEM mosaic and block-max pyramid in memory.
    """
    items: list[tuple[int, dict, SearchRegion]] = []
    for idx, cand in enumerate(candidates):
        lat_c, lon_c = float(cand["lat"]), float(cand["lon"])
        dlat = half_box_m / METERS_PER_DEG_LAT
        dlon = half_box_m / (METERS_PER_DEG_LAT * max(0.05, math.cos(math.radians(lat_c))))
        box = SearchRegion(
            name=cand["region"],
            lat_min=max(-89.5, lat_c - dlat),
            lat_max=min(89.5, lat_c + dlat),
            lon_min=max(-179.9, lon_c - dlon),
            lon_max=min(179.9, lon_c + dlon),
        )
        items.append((idx, cand, box))

    # Order spatially so nearby boxes merge into minimal clusters.
    items_sorted = sorted(items, key=lambda t: (round(t[2].lat_min, 1), t[2].lon_min))
    clusters: list[tuple[list[float], list[tuple[int, dict, SearchRegion]]]] = []

    for item in items_sorted:
        _, _, box = item
        placed = False
        for bounds, members in clusters:
            n_lat_min = min(bounds[0], box.lat_min)
            n_lat_max = max(bounds[1], box.lat_max)
            n_lon_min = min(bounds[2], box.lon_min)
            n_lon_max = max(bounds[3], box.lon_max)
            if (n_lat_max - n_lat_min) <= max_lat_span and (n_lon_max - n_lon_min) <= max_lon_span:
                bounds[0] = n_lat_min
                bounds[1] = n_lat_max
                bounds[2] = n_lon_min
                bounds[3] = n_lon_max
                members.append(item)
                placed = True
                break
        if not placed:
            clusters.append(([box.lat_min, box.lat_max, box.lon_min, box.lon_max], [item]))

    return [((b[0], b[1], b[2], b[3]), members) for b, members in clusters]


def execute_coarse_to_fine(
    skyline_path: Path,
    photo_aspect: float,
    regions: list[SearchRegion],
    filters: SearchFilters,
    run_dir: Path,
    tmp_dir: Path,
    cached_coarse_chunks: list[tuple[SearchRegion, Path]] | None = None,
    quiet: bool = False,
    photo_label: str | None = None,
    skyline_mode: str | None = None,
) -> tuple[list[dict], list[tuple[SearchRegion, Path]], dict, Path]:
    """Run the 3-pass search: Coarse -> Medium (250 m, roll) -> Fine (50 m)."""
    t_start = time.perf_counter()
    plot_path = run_dir / "debug_top1_match.png"
    weights_path = run_dir / "skyline_weights.npy"
    haze_path = run_dir / "skyline_haze.npy"
    ridges_path = filters.ridges_path if filters.ridges_path is not None else (run_dir / "ridges.json")

    idx_mod = get_index_module()
    search_mod = get_search_module()

    skyline, sky_weights, sky_haze = search_mod.load_skyline_bundle(
        skyline_path,
        weights_path=weights_path if weights_path.is_file() else None,
        haze_path=haze_path if haze_path.is_file() else None,
    )
    ridges_bundle = (
        search_mod.load_ridges_bundle_for_search(ridges_path)
        if ridges_path.is_file()
        else None
    )
    if ridges_bundle is not None and ridges_bundle.get("main_layer") is not None:
        if filters.ridges_path is not None:
            skyline = ridges_bundle["main_layer"]
            if ridges_bundle.get("main_weights") is not None:
                sky_weights = ridges_bundle["main_weights"]
            if ridges_bundle.get("main_haze") is not None:
                sky_haze = ridges_bundle["main_haze"]

    use_haze_3d = bool(filters.use_haze_3d)
    eff_trace_mode = filters.trace_mode
    if eff_trace_mode == "auto" and ridges_bundle is not None and ridges_bundle.get("trace_mode") == "manual":
        eff_trace_mode = "manual"
    if skyline_mode == "manual" and eff_trace_mode == "auto":
        eff_trace_mode = "manual"

    haze_3d_meta = ridges_bundle.get("haze_3d", {}) if ridges_bundle is not None else {}
    raw_sub_layers = ridges_bundle.get("sub_layers", []) if ridges_bundle is not None else []
    sub_layers_active: list[dict] = []
    eff_sub_ridge_weight = 0.0
    if use_haze_3d and raw_sub_layers:
        has_manual_sub = any(L.get("source") == "manual" for L in raw_sub_layers) or eff_trace_mode == "manual"
        rec_enabled = bool(haze_3d_meta.get("recommended_enabled", True))
        if has_manual_sub or rec_enabled:
            sub_layers_active = raw_sub_layers
            if filters.sub_ridge_weight is not None:
                eff_sub_ridge_weight = float(np.clip(filters.sub_ridge_weight, 0.0, 0.35))
            elif has_manual_sub:
                eff_sub_ridge_weight = 0.14
            else:
                max_sub_conf = max((float(L.get("confidence", 0.5)) for L in raw_sub_layers), default=0.5)
                tot_cov = sum(float(L.get("coverage_pct", 20.0)) for L in raw_sub_layers) / 100.0
                cov_scale = max(0.80, min(1.0, tot_cov / 0.25))
                base_w = 0.070 if max_sub_conf >= 0.65 else 0.045
                eff_sub_ridge_weight = round(base_w * cov_scale, 4)

    eff_sky_haze = sky_haze if use_haze_3d else None
    fovs_list = search_mod.parse_float_list(filters.fovs, "FOV", 1.1, 169.9)
    eff_max_dist_km, eff_min_relief = resolve_telephoto_limits(fovs_list, filters.min_relief)
    coarse_rolls_list = search_mod.parse_float_list(COARSE_ROLLS, "roll", -15.0, 15.0)
    fine_rolls_list = search_mod.parse_float_list(FINE_ROLLS, "roll", -15.0, 15.0)

    # Adaptive Pass-1 shortlist: expand slightly for low-relief horizons where
    # many hills share high coarse correlation.
    sky_fin = skyline[np.isfinite(skyline)]
    sky_std = float(np.std(sky_fin)) if len(sky_fin) >= 8 else 0.05
    coarse_top_k = COARSE_TOP_CANDIDATES_LOW_RELIEF if sky_std < 0.022 else COARSE_TOP_CANDIDATES

    n_azi_default = 720
    coarse_batch = search_mod.prepare_query_batch(
        skyline=skyline,
        sky_weights=sky_weights,
        sky_haze=eff_sky_haze,
        fovs=fovs_list,
        rolls=coarse_rolls_list,
        aspect_ratio=photo_aspect,
        n_azi=n_azi_default,
        azi_min=filters.azi_min,
        azi_max=filters.azi_max,
        has_dem_haze=use_haze_3d,
        trace_mode=eff_trace_mode,
        sub_layers=None,
    )

    if cached_coarse_chunks is not None:
        chunks_with_paths = list(cached_coarse_chunks)
        reuse_coarse_dem = True
        coarse_step = MIN_COARSE_STEP_M
    else:
        all_chunks: list[SearchRegion] = []
        for reg in regions:
            all_chunks.extend(split_region_into_chunks(reg))
        coarse_step, est_coarse_pts, total_area_km2 = choose_coarse_grid_step(
            all_chunks, vantage=filters.vantage, lake_filter=filters.lake_filter
        )
        chunks_with_paths = [(chunk, Path("")) for chunk in all_chunks]
        reuse_coarse_dem = False

        if not quiet:
            total_est_s = estimate_scan_seconds(
                len(all_chunks), est_coarse_pts, total_area_km2, num_fovs=len(fovs_list)
            )
            area_summary = regions[0].name if len(regions) == 1 else f"{len(regions)} regions"
            plan_lines: list[str] = []
            if photo_label:
                mode_tag = f" ({skyline_mode})" if skyline_mode else ""
                plan_lines.append(f"[bold]Photo:[/bold]    {photo_label}{mode_tag}")
            plan_lines.extend(
                [
                    f"[bold]Area:[/bold]     {area_summary}  "
                    f"[dim]({len(all_chunks)} chunk(s), {total_area_km2:,.0f} km²)[/dim]",
                    f"[bold]Run dir:[/bold]  [cyan]{format_run_rel(run_dir)}/[/cyan]",
                    f"[bold]Passes:[/bold]   Coarse {coarse_step:.0f}m (~{est_coarse_pts:,} pts) -> "
                    f"Medium {FINE_GRID_STEP_M:.0f}m ({FINE_BOX_KM:g}km, roll {FINE_ROLLS}°) -> "
                    f"Fine {POLISH_GRID_STEP_M:.0f}m ({POLISH_BOX_KM:g}km)",
                    f"[bold]Filters:[/bold]  Vantage {VANTAGE_LABELS.get(filters.vantage, 'Any')} | "
                    f"Azimuth {filters.azi_min:g}°..{filters.azi_max:g}° | "
                    f"FOV {filters.fovs}° | 3D Haze {'ON' if use_haze_3d else 'OFF'} | "
                    f"Mode {eff_trace_mode} ({1 + len(sub_layers_active)} layer(s))",
                    f"[bold]Cache:[/bold]    {DEM_CACHE_MAX_GB:g} GB LRU cap  |  Est. {format_duration(total_est_s)}",
                ]
            )
            console.print(Panel("\n".join(plan_lines), title="Scan Summary", border_style="cyan"))

    if coarse_batch is None:
        if not quiet:
            console.print("[yellow]No azimuth bins fall within the selected azimuth range.[/yellow]")
        return [], chunks_with_paths, compute_confidence_assessment([]), plot_path

    def make_progress_pair() -> tuple[Progress, Progress]:
        bp = Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}"),
            BarColumn(bar_width=30),
            MofNCompleteColumn(),
            TextColumn("•"),
            TimeElapsedColumn(),
            TextColumn("ETA"),
            TimeRemainingColumn(),
            console=console,
        )
        sp = Progress(TextColumn("  {task.description}"), console=console)
        return bp, sp

    region_poly_files: dict[str, Path] = {}
    for r_idx, reg in enumerate(regions):
        if reg.polygon_geojson is not None and reg.name not in region_poly_files:
            pf = tmp_dir / f"region_poly_{r_idx:02d}.geojson"
            pf.write_text(json.dumps(reg.polygon_geojson), encoding="utf-8")
            region_poly_files[reg.name] = pf

    # Pass 1/3: Coarse pass with disk caching in dem_cache/
    coarse_pool: list[dict] = []
    failed_chunks = 0
    ocean_skipped = 0
    flat_skipped = 0
    poly_skipped = 0
    vantage_skipped = 0
    lake_skipped = 0
    cache_hits = 0
    best_r1_ncc: float | None = None
    chunk_top_k = min(
        coarse_top_k,
        max(40, math.ceil(coarse_top_k / max(1, len(chunks_with_paths))) + 35),
    )

    def run_coarse_loop(on_chunk_start: Callable[[int, SearchRegion], None], on_status: Callable[[str], None], on_advance: Callable[[], None]) -> None:
        nonlocal failed_chunks, ocean_skipped, flat_skipped, poly_skipped, vantage_skipped, lake_skipped, cache_hits, best_r1_ncc
        for idx, (chunk, existing_npz) in enumerate(chunks_with_paths):
            on_chunk_start(idx, chunk)
            npz_path: Path | None = existing_npz if (reuse_coarse_dem and existing_npz.is_file()) else None
            if npz_path is None:
                try:
                    rc, cached_path, hit = idx_mod.build_or_load_coarse_index(
                        chunk.lat_min,
                        chunk.lat_max,
                        chunk.lon_min,
                        chunk.lon_max,
                        coarse_step,
                        DEM_CACHE_DIR,
                        max_dist_km=eff_max_dist_km,
                        azi_steps=n_azi_default,
                        max_slope_deg=0.0,
                        vantage=filters.vantage,
                        lake_filter=filters.lake_filter,
                        min_chunk_relief_m=DEFAULT_MIN_CHUNK_RELIEF_M,
                        min_relief_deg=eff_min_relief,
                        max_cache_mb=DEFAULT_MAX_CACHE_MB,
                        polygon_file=region_poly_files.get(chunk.name),
                        on_status=on_status,
                    )
                except Exception as exc:
                    failed_chunks += 1
                    if not quiet:
                        console.print(f"[yellow]Skipped '{chunk.name}': {exc}[/yellow]")
                    on_advance()
                    continue

                if rc == EXIT_OPEN_OCEAN:
                    ocean_skipped += 1
                    on_advance()
                    continue
                if rc == EXIT_FLAT_TERRAIN:
                    flat_skipped += 1
                    on_advance()
                    continue
                if rc == EXIT_OUTSIDE_POLYGON:
                    poly_skipped += 1
                    on_advance()
                    continue
                if rc == EXIT_VANTAGE_EMPTY:
                    vantage_skipped += 1
                    on_advance()
                    continue
                if rc == EXIT_LAKE_EMPTY:
                    lake_skipped += 1
                    on_advance()
                    continue
                if rc != 0 or cached_path is None:
                    failed_chunks += 1
                    on_advance()
                    continue
                if hit:
                    cache_hits += 1
                npz_path = cached_path
                chunks_with_paths[idx] = (chunk, npz_path)

            if not npz_path.is_file():
                on_advance()
                continue

            on_status("Matching skyline against DEM...")
            try:
                raw_hits, _ = search_mod.search_index_file(
                    npz_path,
                    batch=coarse_batch,
                    top_k=chunk_top_k,
                    min_dist_km=COARSE_MIN_DIST_KM,
                    min_relief=eff_min_relief,
                    detrend_weight=DEFAULT_DETREND_WEIGHT,
                    deriv_weight=DEFAULT_DERIV_WEIGHT,
                    use_haze=use_haze_3d,
                )
                hits = [format_search_hit(m, chunk.name, npz_path) for m in raw_hits]
                coarse_pool.extend(hits)
                if hits:
                    chunk_best = max(h["ncc"] for h in hits)
                    if best_r1_ncc is None or chunk_best > best_r1_ncc:
                        best_r1_ncc = chunk_best
                        on_status("Matching skyline against DEM...")
            except Exception as exc:
                failed_chunks += 1
                if not quiet:
                    console.print(f"[yellow]Search failed on '{chunk.name}': {exc}[/yellow]")
            on_advance()

    if quiet:
        run_coarse_loop(lambda _i, _c: None, lambda _m: None, lambda: None)
    else:
        bar_r1, status_r1 = make_progress_pair()
        task_r1 = bar_r1.add_task("Pass 1/3 — Coarse", total=len(chunks_with_paths))
        task_r1_status = status_r1.add_task(_format_live_status("Starting coarse pass...", best_r1_ncc), total=None)

        def update_r1_status(msg: str) -> None:
            status_r1.update(task_r1_status, description=_format_live_status(msg, best_r1_ncc))

        def start_r1(_i: int, ch: SearchRegion) -> None:
            short = ch.name[:32] + ("..." if len(ch.name) > 32 else "")
            bar_r1.update(task_r1, description=f"Pass 1/3 — {short}")

        with Live(Group(bar_r1, status_r1), console=console, refresh_per_second=8):
            run_coarse_loop(start_r1, update_r1_status, lambda: bar_r1.advance(task_r1))

    region_names_ordered = [r.name for r in regions]
    top_coarse = select_balanced_coarse_candidates(
        coarse_pool,
        region_names_ordered,
        top_k=coarse_top_k,
        min_dist_km=COARSE_MIN_DIST_KM,
    )

    if not quiet and (ocean_skipped > 0 or flat_skipped > 0 or poly_skipped > 0 or vantage_skipped > 0 or lake_skipped > 0):
        skip_parts: list[str] = []
        if poly_skipped:
            skip_parts.append(f"{poly_skipped} outside polygon")
        if ocean_skipped:
            skip_parts.append(f"{ocean_skipped} ocean")
        if flat_skipped:
            skip_parts.append(f"{flat_skipped} flat (<{eff_min_relief:g}°)")
        if vantage_skipped:
            skip_parts.append(f"{vantage_skipped} no matching vantage")
        if lake_skipped:
            skip_parts.append(f"{lake_skipped} no lakes nearby")
        console.print(f"[dim]Skipped chunks: {', '.join(skip_parts)}.[/dim]")

    if not top_coarse:
        if not quiet:
            console.print(f"[yellow]No matches above {filters.min_relief:g}° relief threshold.[/yellow]")
        return [], chunks_with_paths, compute_confidence_assessment([]), plot_path

    if not quiet:
        cache_note = f", {cache_hits}/{len(chunks_with_paths)} cached" if cache_hits > 0 else ""
        console.print(
            f"[green]Pass 1 done:[/green] {len(top_coarse)} candidates "
            f"(best coarse NCC {top_coarse[0]['ncc']:.4f}, {top_coarse[0]['region']}{cache_note})."
        )
        if failed_chunks:
            console.print(f"[yellow]{failed_chunks} chunk(s) failed.[/yellow]")

    # Pass 2/3: Medium pass (6x6 km @ 250 m, roll -3..+3 deg, local +-1 deg FOV polish)
    fine_pool: list[dict] = []
    half_fine_m = (FINE_BOX_KM * 1000.0) * 0.5
    best_r2_ncc: float | None = None
    max_dist_m = eff_max_dist_km * 1000.0

    r1_winner_fovs = [float(c["fov"]) for c in top_coarse[:60]]
    fine_fovs_list = expand_local_fov_polish(fovs_list, r1_winner_fovs, include_base=True, max_added=8)
    fine_batch = search_mod.prepare_query_batch(
        skyline=skyline,
        sky_weights=sky_weights,
        sky_haze=eff_sky_haze,
        fovs=fine_fovs_list,
        rolls=fine_rolls_list,
        aspect_ratio=photo_aspect,
        n_azi=n_azi_default,
        azi_min=filters.azi_min,
        azi_max=filters.azi_max,
        has_dem_haze=use_haze_3d,
        trace_mode=eff_trace_mode,
        sub_layers=sub_layers_active if eff_sub_ridge_weight > 0.0 else None,
    )
    if fine_batch is None:
        return [], chunks_with_paths, compute_confidence_assessment([]), plot_path

    def run_clustered_refinement(
        candidates: list[dict],
        half_box_m: float,
        grid_step_m: float,
        top_k_per_cand: int,
        min_dist_km: float,
        keep_fallback_on_empty: bool,
        keep_horizon_row: bool,
        on_cand_start: Callable[[int, dict], None],
        on_status: Callable[[str], None],
        on_advance: Callable[[], None],
        out_pool: list[dict],
        on_best: Callable[[float], None],
        active_batch: dict | None = None,
    ) -> None:
        batch_use = active_batch if active_batch is not None else fine_batch
        clusters = cluster_candidates_spatially(candidates, half_box_m)
        done_idx = 0

        def _eval_member_with_dem(dem, b16_max, b64_max, global_dem_max, d_lat_min, d_lat_max, d_lon_min, d_lon_max, cand, box):
            rc, payload = idx_mod.compute_index_from_dem(
                dem,
                b16_max,
                b64_max,
                global_dem_max,
                d_lat_min,
                d_lat_max,
                d_lon_min,
                d_lon_max,
                box.lat_min,
                box.lat_max,
                box.lon_min,
                box.lon_max,
                grid_step_m,
                max_dist_km=eff_max_dist_km,
                azi_steps=n_azi_default,
                max_slope_deg=DEFAULT_MAX_SLOPE_DEG,
                vantage=filters.vantage,
                lake_filter=filters.lake_filter,
                polygon_file=region_poly_files.get(cand["region"]),
                compute_sub_ridges=(eff_sub_ridge_weight > 0.0),
            )
            if rc == 0 and payload is not None:
                raw_hits, _ = search_mod.search_index_arrays(
                    payload["lats"],
                    payload["lons"],
                    payload["elevations"],
                    payload["horizons"],
                    payload["horizon_dists"],
                    batch=batch_use,
                    top_k=top_k_per_cand,
                    min_dist_km=min_dist_km,
                    min_relief=eff_min_relief,
                    detrend_weight=DEFAULT_DETREND_WEIGHT,
                    deriv_weight=DEFAULT_DERIV_WEIGHT,
                    use_haze=use_haze_3d,
                    sub_elevs=payload.get("sub_elevs"),
                    sub_dists=payload.get("sub_dists"),
                    sub_ridge_weight=eff_sub_ridge_weight,
                )
                if raw_hits:
                    hits = [
                        format_search_hit(
                            m,
                            cand["region"],
                            index_path=None,
                            horizon_row=payload["horizons"][m["grid_idx"]].astype(np.float32)
                            if keep_horizon_row
                            else None,
                        )
                        for m in raw_hits
                    ]
                    out_pool.extend(hits)
                    on_best(max(h["ncc"] for h in hits))
                    return
            if keep_fallback_on_empty:
                out_pool.append(cand)

        for (c_lat_min, c_lat_max, c_lon_min, c_lon_max), members in clusters:
            lat_extreme = max(abs(c_lat_min), abs(c_lat_max))
            cos_extreme = max(0.1, math.cos(math.radians(lat_extreme)))
            buf_lat = (max_dist_m / METERS_PER_DEG_LAT) + 0.01
            buf_lon = (max_dist_m / (METERS_PER_DEG_LAT * cos_extreme)) + 0.01
            on_status("Loading DEM mosaic for refinement cluster...")
            try:
                dem, d_lat_min, d_lat_max, d_lon_min, d_lon_max = idx_mod.load_dem_mosaic(
                    max(-89.99, c_lat_min - buf_lat),
                    min(89.99, c_lat_max + buf_lat),
                    max(-179.99, c_lon_min - buf_lon),
                    min(179.99, c_lon_max + buf_lon),
                    DEM_CACHE_DIR,
                    max_cache_mb=DEFAULT_MAX_CACHE_MB,
                )
            except Exception:
                # Fall back to loading individual candidate boxes so one bad border tile never drops the cluster.
                for _, cand, box in members:
                    on_cand_start(done_idx, cand)
                    try:
                        b_ext = max(abs(box.lat_min), abs(box.lat_max))
                        b_cos = max(0.1, math.cos(math.radians(b_ext)))
                        bla = (max_dist_m / METERS_PER_DEG_LAT) + 0.01
                        blo = (max_dist_m / (METERS_PER_DEG_LAT * b_cos)) + 0.01
                        dem_s, dla0, dla1, dlo0, dlo1 = idx_mod.load_dem_mosaic(
                            max(-89.99, box.lat_min - bla),
                            min(89.99, box.lat_max + bla),
                            max(-179.99, box.lon_min - blo),
                            min(179.99, box.lon_max + blo),
                            DEM_CACHE_DIR,
                            max_cache_mb=DEFAULT_MAX_CACHE_MB,
                        )
                        b16_s, b64_s, gmax_s = idx_mod.build_dem_max_pyramid_numba(dem_s)
                        _eval_member_with_dem(dem_s, b16_s, b64_s, gmax_s, dla0, dla1, dlo0, dlo1, cand, box)
                        del dem_s, b16_s, b64_s
                    except Exception:
                        if keep_fallback_on_empty:
                            out_pool.append(cand)
                    done_idx += 1
                    on_advance()
                continue

            b16_max, b64_max, global_dem_max = idx_mod.build_dem_max_pyramid_numba(dem)

            for _, cand, box in members:
                on_cand_start(done_idx, cand)
                on_status(f"Computing & matching {int(grid_step_m)}m grid...")
                _eval_member_with_dem(dem, b16_max, b64_max, global_dem_max, d_lat_min, d_lat_max, d_lon_min, d_lon_max, cand, box)
                done_idx += 1
                on_advance()

            del dem, b16_max, b64_max

    def update_best_r2(val: float) -> None:
        nonlocal best_r2_ncc
        if best_r2_ncc is None or val > best_r2_ncc:
            best_r2_ncc = val

    if quiet:
        run_clustered_refinement(
            top_coarse,
            half_fine_m,
            FINE_GRID_STEP_M,
            FINAL_TOP_K,
            FINAL_MIN_DIST_KM,
            False,
            False,
            lambda _i, _c: None,
            lambda _m: None,
            lambda: None,
            fine_pool,
            update_best_r2,
        )
    else:
        bar_r2, status_r2 = make_progress_pair()
        task_r2 = bar_r2.add_task("Pass 2/3 — Medium (250m)", total=len(top_coarse))
        task_r2_status = status_r2.add_task(_format_live_status("Starting 250m pass...", best_r2_ncc), total=None)

        def update_r2_status(msg: str) -> None:
            status_r2.update(task_r2_status, description=_format_live_status(msg, best_r2_ncc))

        def start_r2(_i: int, c: dict) -> None:
            short = c["region"][:30] + ("..." if len(c["region"]) > 30 else "")
            bar_r2.update(task_r2, description=f"Pass 2/3 — {short}")

        with Live(Group(bar_r2, status_r2), console=console, refresh_per_second=8):
            run_clustered_refinement(
                top_coarse,
                half_fine_m,
                FINE_GRID_STEP_M,
                FINAL_TOP_K,
                FINAL_MIN_DIST_KM,
                False,
                False,
                start_r2,
                update_r2_status,
                lambda: bar_r2.advance(task_r2),
                fine_pool,
                update_best_r2,
            )

    top5_r2 = nms_top_matches(fine_pool, top_k=FINAL_TOP_K, min_dist_km=FINAL_MIN_DIST_KM)
    if not top5_r2:
        top5_r2 = nms_top_matches(top_coarse, top_k=FINAL_TOP_K, min_dist_km=FINAL_MIN_DIST_KM)

    if not quiet:
        console.print(f"[green]Pass 2 done:[/green] Top {len(top5_r2)} (best 250m NCC {top5_r2[0]['ncc']:.4f}).")

    # Pass 3/3: Fine pass (1x1 km @ 50 m around Top 5, with +-1 deg FOV polish)
    polish_pool: list[dict] = []
    half_polish_m = (POLISH_BOX_KM * 1000.0) * 0.5
    best_r3_ncc: float | None = None

    r2_winner_fovs = [float(c["fov"]) for c in top5_r2]
    polish_fovs_list = expand_local_fov_polish(fine_fovs_list, r2_winner_fovs, include_base=True, max_added=6)
    polish_batch = (
        fine_batch
        if polish_fovs_list == fine_fovs_list
        else search_mod.prepare_query_batch(
            skyline=skyline,
            sky_weights=sky_weights,
            sky_haze=eff_sky_haze,
            fovs=polish_fovs_list,
            rolls=fine_rolls_list,
            aspect_ratio=photo_aspect,
            n_azi=n_azi_default,
            azi_min=filters.azi_min,
            azi_max=filters.azi_max,
            has_dem_haze=use_haze_3d,
            trace_mode=eff_trace_mode,
            sub_layers=sub_layers_active if eff_sub_ridge_weight > 0.0 else None,
        )
    )
    if polish_batch is None:
        polish_batch = fine_batch

    def update_best_r3(val: float) -> None:
        nonlocal best_r3_ncc
        if best_r3_ncc is None or val > best_r3_ncc:
            best_r3_ncc = val

    if quiet:
        run_clustered_refinement(
            top5_r2,
            half_polish_m,
            POLISH_GRID_STEP_M,
            3,
            0.2,
            True,
            True,
            lambda _i, _c: None,
            lambda _m: None,
            lambda: None,
            polish_pool,
            update_best_r3,
            active_batch=polish_batch,
        )
    else:
        bar_r3, status_r3 = make_progress_pair()
        task_r3 = bar_r3.add_task("Pass 3/3 — Fine (50m)", total=len(top5_r2))
        task_r3_status = status_r3.add_task(_format_live_status("Starting 50m pass...", best_r3_ncc), total=None)

        def update_r3_status(msg: str) -> None:
            status_r3.update(task_r3_status, description=_format_live_status(msg, best_r3_ncc))

        def start_r3(_i: int, c: dict) -> None:
            short = c["region"][:30] + ("..." if len(c["region"]) > 30 else "")
            bar_r3.update(task_r3, description=f"Pass 3/3 — {short}")

        with Live(Group(bar_r3, status_r3), console=console, refresh_per_second=8):
            run_clustered_refinement(
                top5_r2,
                half_polish_m,
                POLISH_GRID_STEP_M,
                3,
                0.2,
                True,
                True,
                start_r3,
                update_r3_status,
                lambda: bar_r3.advance(task_r3),
                polish_pool,
                update_best_r3,
                active_batch=polish_batch,
            )

    final_top = nms_top_matches(polish_pool, top_k=FINAL_TOP_K, min_dist_km=FINAL_MIN_DIST_KM)
    if not final_top:
        final_top = top5_r2

    confidence = compute_confidence_assessment(
        final_top,
        candidate_pool=fine_pool + polish_pool,
        trace_mode=eff_trace_mode,
        multi_layer=(eff_sub_ridge_weight > 0.0 and len(sub_layers_active) > 0),
    )

    if final_top:
        top1 = final_top[0]
        h_row = top1.get("horizon_row")
        if h_row is not None:
            match_for_plot = {
                "score": top1["ncc"],
                "lat": top1["lat"],
                "lon": top1["lon"],
                "elevation": top1["elev"],
                "start_idx": top1["start_idx"],
                "n_bins": top1["n_bins"],
                "azi": top1["azi"],
                "fov": top1["fov"],
                "roll": top1.get("roll", 0.0),
                "pitch": top1.get("pitch", 0.0),
            }
            search_mod.save_match_plot(
                plot_path,
                match_for_plot,
                skyline,
                photo_aspect,
                h_row,
                360.0 / float(len(h_row)),
            )
        elif top1.get("index_path") is not None and top1["index_path"].is_file():
            run_search_subprocess(
                skyline_path,
                top1["index_path"],
                filters,
                photo_aspect=photo_aspect,
                top_k=1,
                min_dist_km=0.2,
                rolls=FINE_ROLLS,
                weights_path=weights_path,
                haze_path=haze_path,
                plot_path=plot_path,
            )

    if not quiet:
        elapsed = time.perf_counter() - t_start
        console.print(f"\n[bold green]Done in {elapsed:.1f}s.[/bold green]\n")
    return final_top, chunks_with_paths, confidence, plot_path


def display_final_results(results: list[dict], plot_path: Path, confidence: dict, interactive: bool = True) -> None:
    if not results:
        console.print("[yellow]No matches found.[/yellow]")
        return

    level = confidence.get("level", "LOW")
    badge_style = {"HIGH": "bold green", "MEDIUM": "bold yellow"}.get(level, "bold red")
    z_txt = f" | Z={confidence['z_score']:.2f}" if confidence.get("z_score") is not None else ""
    console.print(
        f"[{badge_style}]{confidence['label']}[/{badge_style}]  "
        f"Top #1={confidence['top1']:.4f} | Gap=+{confidence['gap']:.4f}{z_txt}"
    )
    console.print(f"[dim]{confidence['tip']}[/dim]\n")

    table = Table(box=box.SIMPLE_HEAVY, header_style="bold cyan")
    table.add_column("#", justify="right", style="bold", no_wrap=True)
    table.add_column("NCC", justify="right", no_wrap=True)
    table.add_column("Region")
    table.add_column("Lat, Lon", no_wrap=True)
    table.add_column("Elev", justify="right", no_wrap=True)
    table.add_column("Azi", justify="right", no_wrap=True)
    table.add_column("FOV", justify="right", no_wrap=True)
    table.add_column("Roll", justify="right", no_wrap=True)
    table.add_column("PeakFinder", justify="center", no_wrap=True)

    for m in results:
        ncc_style = "bold green" if m["ncc"] >= 0.90 else ("yellow" if m["ncc"] >= 0.75 else "red")
        url = m["url"]
        link_markup = f"[cyan underline link={url}]Open[/cyan underline link]"
        table.add_row(
            f"#{m['rank']}",
            f"[{ncc_style}]{m['ncc']:.4f}[/{ncc_style}]",
            m["region"],
            f"{m['lat']:.5f}, {m['lon']:.5f}",
            f"{m['elev']:.0f}m",
            f"{m['azi']:.1f}°",
            f"{m['fov']:.0f}°",
            f"{m.get('roll', 0.0):+.1f}°",
            link_markup,
        )

    console.print(table)
    for m in results:
        console.print(f"  #{m['rank']}  {m['url']}", soft_wrap=True)

    if plot_path.is_file():
        console.print(f"\n[dim]Top #1 overlay saved to: {format_run_rel(plot_path)}[/dim]")
        if interactive:
            offer_open_image(plot_path, "Top #1 horizon overlay")


def _dir_size_mb(directory: Path) -> tuple[int, float]:
    if not directory.is_dir():
        return 0, 0.0
    files = [p for p in directory.iterdir() if p.is_file()]
    total_b = sum(p.stat().st_size for p in files)
    return len(files), total_b / (1024.0 * 1024.0)


def _tree_size_mb(directory: Path) -> tuple[int, float]:
    if not directory.is_dir():
        return 0, 0.0
    files = [p for p in directory.rglob("*") if p.is_file()]
    total_b = sum(p.stat().st_size for p in files)
    return len(files), total_b / (1024.0 * 1024.0)


def prompt_exit_cleanup(
    session_run_dirs: list[Path],
    tmp_objs: list[tempfile.TemporaryDirectory],
) -> None:
    for tmp_obj in tmp_objs:
        tmp_obj.cleanup()
    tmp_objs.clear()

    active_runs = [d for d in dict.fromkeys(session_run_dirs) if d.is_dir()]
    all_runs = sorted([p for p in RUNS_DIR.iterdir() if p.is_dir()]) if RUNS_DIR.is_dir() else []
    active_set = {d.resolve() for d in active_runs}
    older_runs = [d for d in all_runs if d.resolve() not in active_set]
    cache_count, cache_mb = _dir_size_mb(DEM_CACHE_DIR)

    console.print()
    console.print(Rule("[bold cyan]Cleanup[/bold cyan]", style="cyan"))
    console.print(
        f"[dim]dem_cache/: {cache_count} files ({cache_mb:.1f} MB / {DEM_CACHE_MAX_GB:g} GB cap) — kept by default.[/dim]"
    )

    if active_runs or older_runs:
        if older_runs:
            total_runs_mb = sum(_tree_size_mb(d)[1] for d in all_runs)
            console.print("  [1] Delete current session run(s)  [2] Delete all runs/ "
                          f"({len(all_runs)}, {total_runs_mb:.1f} MB)  [3] Keep all")
            choice = Prompt.ask("Runs cleanup", choices=["1", "2", "3"], default="1")
            targets = active_runs if choice == "1" else (all_runs if choice == "2" else [])
        else:
            label = format_run_rel(active_runs[0]) + "/" if len(active_runs) == 1 else f"{len(active_runs)} run dirs"
            targets = active_runs if Confirm.ask(f"Delete {label}?", default=True) else []

        removed = 0
        for d in targets:
            try:
                shutil.rmtree(d)
                removed += 1
            except OSError as exc:
                console.print(f"[yellow]Could not remove {format_run_rel(d)}/: {exc}[/yellow]")
        if removed:
            console.print(f"[green]Removed {removed} run folder(s).[/green]")

    if cache_count > 0 and Confirm.ask(f"Also clear dem_cache/ ({cache_mb:.1f} MB)?", default=False):
        cleared = 0
        for p in DEM_CACHE_DIR.iterdir():
            if p.is_file():
                try:
                    p.unlink()
                    cleared += 1
                except OSError:
                    pass
        console.print(f"[green]Cleared {cleared} cached file(s).[/green]")


def verify_pipeline_files() -> bool:
    missing = [p for p in (SCRIPT_SKYLINE, SCRIPT_INDEX, SCRIPT_SEARCH, CATALOG_PATH) if not p.is_file()]
    if missing:
        print("Error: missing required project file(s):", file=sys.stderr)
        for p in missing:
            print(f"  - {p}", file=sys.stderr)
        return False
    return True


# Argument parsing & non-interactive execution

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mountain-osint-lite",
        description=(
            "Terminal / CLI interface for Mountain OSINT (Copernicus GLO-30 DEM 30m, no AI). "
            "Run with no arguments for interactive mode, --batch / --batch-queue for sequential "
            "multi-photo processing, or --image + area flags for scripted scans. "
            "Prefer the visual Web UI? Run `mountain-osint`."
        ),
        epilog=OPSEC_HELP_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    mode_grp = parser.add_argument_group("Execution mode")
    mode_grp.add_argument("--web", action="store_true", help="Start the local Web UI (same as `mountain-osint`).")
    mode_grp.add_argument("--host", default="127.0.0.1", help="Web server bind host (default: 127.0.0.1).")
    mode_grp.add_argument("--port", type=int, default=8080, help="Web server bind port (default: 8080).")
    mode_grp.add_argument(
        "--no-interactive",
        action="store_true",
        help="Disable prompts; fail with exit code 1 if required inputs are missing.",
    )
    mode_grp.add_argument("-q", "--quiet", action="store_true", help="Suppress progress bars and tables.")

    batch_grp = parser.add_argument_group("Batch queue (sequential processing)")
    batch_grp.add_argument(
        "--batch",
        nargs="+",
        metavar="PATH",
        default=None,
        help="One or more photo files or directories to configure and process one by one.",
    )
    batch_grp.add_argument(
        "--batch-queue",
        type=str,
        default=None,
        help="Load and execute a saved batch queue JSON file.",
    )
    batch_grp.add_argument(
        "--save-queue",
        type=str,
        default=None,
        help="Save the configured batch queue as JSON to this file.",
    )
    batch_grp.add_argument(
        "--batch-dry-run",
        action="store_true",
        help="Validate and display (and optionally save) the batch queue without running DEM scans.",
    )
    batch_grp.add_argument(
        "--batch-json",
        type=str,
        default=None,
        help="Write consolidated batch summary results as JSON.",
    )
    batch_grp.add_argument(
        "--batch-csv",
        type=str,
        default=None,
        help="Write consolidated batch summary results as CSV.",
    )

    input_grp = parser.add_argument_group("Scripted scan inputs")
    input_grp.add_argument("--image", type=str, help="Path to input mountain photo (triggers non-interactive mode).")
    input_grp.add_argument(
        "--bbox",
        type=str,
        help="Search bounding box as 'min_lat,min_lon,max_lat,max_lon' (decimal degrees).",
    )
    input_grp.add_argument(
        "--center",
        type=str,
        help="Search box center as 'lat,lon' (pair with --radius-km).",
    )
    input_grp.add_argument(
        "--radius-km",
        type=float,
        default=None,
        help="Half-width in km for --center square search box (e.g. 7.5 -> 15x15 km box; default: 15).",
    )
    input_grp.add_argument(
        "--range",
        dest="ranges",
        action="append",
        default=[],
        help="Catalog range or country name from mountain_ranges.json (repeatable).",
    )
    input_grp.add_argument(
        "--country",
        "--country-preset",
        dest="country_presets",
        action="append",
        default=[],
        help="Country or country sub-region preset name/code from country_regions.json (repeatable).",
    )
    input_grp.add_argument(
        "--continent",
        type=str,
        default=None,
        help="Filter catalog ranges by continent (comma-separated: africa,asia,europe,north_america,oceania,south_america).",
    )
    input_grp.add_argument(
        "--climate",
        type=str,
        default=None,
        help="Filter catalog ranges by climate (comma-separated: alpine,arid,subarctic,temperate,tropical).",
    )
    input_grp.add_argument(
        "--elevation-class",
        type=str,
        default=None,
        help="Filter catalog ranges by elevation class (comma-separated: low,medium,high,extreme).",
    )
    input_grp.add_argument(
        "--relief-type",
        type=str,
        default=None,
        help="Filter catalog ranges by relief type (comma-separated: jagged_peaks,plateau_canyon,rolling_ridges,volcanic,fjord_coastal).",
    )
    input_grp.add_argument(
        "--features",
        type=str,
        default=None,
        help="Filter catalog ranges by features (comma-separated, strict AND — entry must match ALL listed features: e.g. glacier_lake,fjord).",
    )

    filter_grp = parser.add_argument_group("Matching & cache options")
    filter_grp.add_argument(
        "--fov",
        type=str,
        default=None,
        help="Comma-separated horizontal FOVs in degrees (default: EXIF or orientation auto).",
    )
    filter_grp.add_argument(
        "--fov-preset",
        type=str,
        choices=list(FOV_PRESETS.keys()),
        default=None,
        help=(
            "Named FOV preset from FOV_PRESETS (overrides default if --fov is not set): "
            + ", ".join(f"{k} ({v}°)" for k, v in FOV_PRESETS.items())
        ),
    )
    filter_grp.add_argument(
        "--azimuth",
        type=float,
        default=None,
        help="Target compass azimuth in degrees (0=N, 90=E, 180=S, 270=W).",
    )
    filter_grp.add_argument(
        "--azimuth-tol",
        type=float,
        default=45.0,
        help="Half-width tolerance around --azimuth in degrees (default: 45).",
    )
    filter_grp.add_argument(
        "--min-relief",
        type=float,
        default=DEFAULT_MIN_RELIEF_DEG,
        help=f"Minimum DEM horizon relief in degrees (default: {DEFAULT_MIN_RELIEF_DEG:g}).",
    )
    filter_grp.add_argument(
        "--vantage",
        type=str,
        choices=VANTAGE_CHOICES,
        default="any",
        help=(
            "Optional topographic vantage point filter using 2.5 km local TPI: "
            "any (default — leave on Any when unsure), "
            "valley (valley floor, basin, or flat plateau), "
            "slope (mountain flank, ski slope, canyon rim, or balcony below nearby peaks), or "
            "ridge (highest local crest or peak within ~2.5 km — not for ski slopes)."
        ),
    )
    filter_grp.add_argument(
        "--lake-filter",
        type=str,
        choices=LAKE_FILTER_CHOICES,
        default="off",
        help=(
            "Optional 100%%-offline hybrid lake proximity filter: "
            "off (default), shore (within 1.5 km of a lake), or visible (within 5.0 km of a lake)."
        ),
    )
    filter_grp.add_argument(
        "--no-exif",
        action="store_true",
        help="Ignore all EXIF metadata (skip EXIF FOV, compass bearing, and date/timezone constraints).",
    )
    filter_grp.add_argument(
        "--no-haze-3d",
        action="store_true",
        help="Disable 3D atmospheric haze depth cues and multi-layer sub-ridge matching (pure 2D skyline mode).",
    )
    filter_grp.add_argument(
        "--trace-mode",
        type=str,
        choices=["auto", "manual"],
        default="auto",
        help="Skyline matching precision mode (default: auto). Use 'manual' for hand-traced ridges to weight fine local details higher.",
    )
    filter_grp.add_argument(
        "--ridges",
        type=str,
        default=None,
        help="Optional pre-built multi-layer ridges.json file (overrides auto skyline extraction).",
    )
    filter_grp.add_argument(
        "--cache-gb",
        type=float,
        default=4.0,
        help="Max local DEM cache size in GB with LRU eviction (default: 4.0; 0 disables eviction).",
    )
    filter_grp.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Write Top 5 matches, confidence, and scan metadata as JSON to this path.",
    )
    filter_grp.add_argument(
        "--cleanup",
        action="store_true",
        help="Remove the generated runs/<scan>/ folder after writing output.",
    )
    return parser


def _resolve_cli_regions(args: argparse.Namespace) -> list[SearchRegion]:
    regions: list[SearchRegion] = []

    if args.bbox:
        parts = [p.strip() for p in args.bbox.split(",")]
        if len(parts) != 4:
            raise ValueError("--bbox must be 'min_lat,min_lon,max_lat,max_lon'.")
        lat_min, lon_min, lat_max, lon_max = (float(x) for x in parts)
        if not (-89.5 <= lat_min < lat_max <= 89.5) or not (-180.0 <= lon_min < lon_max <= 180.0):
            raise ValueError("Invalid --bbox coordinates (require min_lat < max_lat and min_lon < max_lon).")
        regions.append(
            SearchRegion(
                name=f"BBox ({lat_min:.3f},{lon_min:.3f}..{lat_max:.3f},{lon_max:.3f})",
                lat_min=lat_min,
                lat_max=lat_max,
                lon_min=lon_min,
                lon_max=lon_max,
            )
        )

    if args.center:
        parts = [p.strip() for p in args.center.split(",")]
        if len(parts) != 2:
            raise ValueError("--center must be 'lat,lon'.")
        c_lat, c_lon = float(parts[0]), float(parts[1])
        if not (-89.0 <= c_lat <= 89.0) or not (-180.0 <= c_lon <= 180.0):
            raise ValueError("Invalid --center coordinates.")
        radius_km = 15.0 if args.radius_km is None else float(args.radius_km)
        if radius_km <= 0.0:
            raise ValueError("--radius-km must be positive.")
        half_m = radius_km * 1000.0
        dlat = half_m / METERS_PER_DEG_LAT
        dlon = half_m / (METERS_PER_DEG_LAT * max(0.05, math.cos(math.radians(c_lat))))
        side_km = radius_km * 2.0
        regions.append(
            SearchRegion(
                name=f"Center ({c_lat:.4f},{c_lon:.4f} ±{radius_km:g}km)",
                lat_min=max(-89.5, c_lat - dlat),
                lat_max=min(89.5, c_lat + dlat),
                lon_min=max(-180.0, c_lon - dlon),
                lon_max=min(180.0, c_lon + dlon),
                subtitle=f"{side_km:g}x{side_km:g} km box",
            )
        )

    if getattr(args, "country_presets", None):
        c_catalog = load_country_catalog()
        seen_c: set[str] = {r.name for r in regions}
        for raw_cq in args.country_presets:
            cq_low = raw_cq.strip().lower()
            exact_code = [e for e in c_catalog if str(e.get("code", "")).lower() == cq_low]
            hits = exact_code or match_catalog_query(raw_cq, c_catalog)
            if not hits:
                raise ValueError(f"No country preset matched --country '{raw_cq}'.")
            for h in hits:
                reg = _catalog_entry_to_region(h)
                if reg.name not in seen_c:
                    seen_c.add(reg.name)
                    regions.append(reg)

    if args.ranges:
        catalog = load_mountain_catalog()
        seen: set[str] = set()
        for raw_q in args.ranges:
            hits = match_catalog_query(raw_q, catalog)
            if not hits:
                raise ValueError(f"No catalog mountain range matched --range '{raw_q}'.")
            for h in hits:
                if h["name"] not in seen:
                    seen.add(h["name"])
                    regions.append(_catalog_entry_to_region(h))

    has_catalog_facets = any(
        getattr(args, attr, None)
        for attr in ("continent", "climate", "elevation_class", "relief_type", "features")
    )
    if has_catalog_facets:
        catalog = load_mountain_catalog()
        cont_vals = _validate_multi_cli_values(getattr(args, "continent", None), VALID_CONTINENTS, "--continent")
        clim_vals = _validate_multi_cli_values(getattr(args, "climate", None), VALID_CLIMATES, "--climate")
        elev_vals = _validate_multi_cli_values(
            getattr(args, "elevation_class", None), VALID_ELEVATION_CLASSES, "--elevation-class"
        )
        rtype_vals = _validate_multi_cli_values(
            getattr(args, "relief_type", None), VALID_RELIEF_TYPES, "--relief-type"
        )
        feat_list = _validate_multi_cli_values(getattr(args, "features", None), VALID_FEATURES, "--features")
        filtered = filter_catalog_entries(
            catalog,
            continent=cont_vals,
            climate=clim_vals,
            elevation_class=elev_vals,
            relief_type=rtype_vals,
            features=feat_list,
        )
        if not filtered:
            raise ValueError("No catalog mountain ranges matched the given filter flags.")
        seen_names = {r.name for r in regions}
        for h in filtered:
            reg = _catalog_entry_to_region(h)
            if reg.name not in seen_names:
                seen_names.add(reg.name)
                regions.append(reg)

    if not regions:
        raise ValueError(
            "Specify a search area using --bbox, --center (--radius-km), --range, --country, "
            "or catalog filters (--continent, --climate, --elevation-class, --relief-type, --features)."
        )
    return regions


def _resolve_cli_fov_override(args: argparse.Namespace) -> str | None:
    if args.fov is not None:
        fovs_override = validate_fov_string(args.fov)
        if fovs_override is None:
            raise ValueError("Invalid --fov value (expect comma-separated degrees in 1..170).")
        return fovs_override
    preset = getattr(args, "fov_preset", None)
    if preset:
        return FOV_PRESETS[preset]
    return None


def run_noninteractive(args: argparse.Namespace) -> int:
    if not args.quiet:
        print_web_ui_hint()

    if not args.image:
        print("Error: --image is required in non-interactive mode.", file=sys.stderr)
        return 1

    photo_path = Path(args.image).expanduser().resolve()
    if not photo_path.is_file():
        print(f"Error: image file not found: {photo_path}", file=sys.stderr)
        return 1

    try:
        regions = _resolve_cli_regions(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    try:
        fovs_override = _resolve_cli_fov_override(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.azimuth is not None:
        tol = max(1.0, min(180.0, float(args.azimuth_tol)))
        if tol >= 180.0:
            azi_min, azi_max = 0.0, 360.0
        else:
            azi_min = (float(args.azimuth) - tol) % 360.0
            azi_max = (float(args.azimuth) + tol) % 360.0
    else:
        azi_min, azi_max = 0.0, 360.0

    t0 = time.perf_counter()
    run_dir = create_run_dir(photo_path)
    tmp_obj = tempfile.TemporaryDirectory(prefix=".tmp_", dir=str(run_dir))

    try:
        ok, sky_meta, raw_out = extract_skyline_headless(photo_path, run_dir)
        if not ok:
            print(f"Error: skyline extraction failed: {raw_out}", file=sys.stderr)
            return 1

        aspect_ratio = sky_meta["aspect_ratio"]
        exif_report = sky_meta["exif_report"]
        act = exif_report.get("actionable", {})
        fov_sig = act.get("fov")
        compass_sig = act.get("compass")

        applied_exif_fov = False
        applied_exif_compass = False

        if fovs_override is not None:
            fovs = fovs_override
        elif not args.no_exif and fov_sig and fov_sig.get("default_enabled"):
            fovs = fov_sig["fovs_str"]
            applied_exif_fov = True
        else:
            fovs = default_fovs_for_aspect(aspect_ratio)

        if args.azimuth is None and not args.no_exif and compass_sig and compass_sig.get("default_enabled"):
            azi_min = float(compass_sig["azi_min"])
            azi_max = float(compass_sig["azi_max"])
            applied_exif_compass = True

        exif_info = fov_sig if applied_exif_fov else None

        if not args.quiet and exif_report.get("has_exif"):
            display_exif_triage_cli(
                exif_report,
                applied_fov=applied_exif_fov,
                applied_compass=applied_exif_compass,
                applied_polar=False,
                no_exif=bool(args.no_exif),
            )

        filters = SearchFilters(
            azi_min=azi_min,
            azi_max=azi_max,
            fovs=fovs,
            min_relief=max(0.0, float(args.min_relief)),
            vantage=args.vantage,
            lake_filter=args.lake_filter,
            use_haze_3d=not bool(args.no_haze_3d),
            trace_mode=args.trace_mode,
            ridges_path=Path(args.ridges).expanduser().resolve() if args.ridges else None,
        )

        results, _, confidence, plot_path = execute_coarse_to_fine(
            sky_meta["skyline_path"],
            aspect_ratio,
            regions,
            filters,
            run_dir=run_dir,
            tmp_dir=Path(tmp_obj.name),
            quiet=args.quiet,
            photo_label=photo_path.name,
            skyline_mode=args.trace_mode,
        )
        elapsed_s = round(time.perf_counter() - t0, 2)

        json_payload = {
            "status": "ok",
            "confidence": confidence,
            "top_matches": [
                {
                    "rank": m["rank"],
                    "score": round(float(m["ncc"]), 4),
                    "lat": round(float(m["lat"]), 5),
                    "lon": round(float(m["lon"]), 5),
                    "elevation_m": round(float(m["elev"]), 1),
                    "azimuth_deg": round(float(m["azi"]), 1),
                    "fov_deg": round(float(m["fov"]), 1),
                    "roll_deg": round(float(m.get("roll", 0.0)), 1),
                    "region": m["region"],
                    "peakfinder_url": m["url"],
                    "google_maps_url": f"https://www.google.com/maps?q={m['lat']:.5f},{m['lon']:.5f}",
                }
                for m in results
            ],
            "scan_metadata": {
                "image": str(photo_path),
                "resolution": sky_meta["resolution"],
                "aspect_ratio": round(aspect_ratio, 4),
                "exif": exif_info,
                "exif_report": exif_report,
                "exif_ignored": bool(args.no_exif),
                "regions": [
                    {
                        "name": r.name,
                        "bbox": [round(r.lat_min, 5), round(r.lon_min, 5), round(r.lat_max, 5), round(r.lon_max, 5)],
                        "area_km2": round(r.area_km2, 1),
                    }
                    for r in regions
                ],
                "fovs": fovs,
                "azimuth_range": [round(azi_min, 2), round(azi_max, 2)],
                "min_relief_deg": filters.min_relief,
                "vantage": filters.vantage,
                "vantage_label": VANTAGE_LABELS.get(filters.vantage, "Any"),
                "lake_filter": filters.lake_filter,
                "lake_filter_label": LAKE_FILTER_LABELS.get(filters.lake_filter, "Off"),
                "use_haze_3d": filters.use_haze_3d,
                "trace_mode": filters.trace_mode,
                "haze_3d": sky_meta.get("haze_3d"),
                "cache_gb": DEM_CACHE_MAX_GB,
                "elapsed_seconds": elapsed_s,
                "run_dir": None if args.cleanup else str(run_dir),
                "debug_skyline": None if args.cleanup else str(sky_meta["debug_path"]),
                "debug_top1_match": None if (args.cleanup or not plot_path.is_file()) else str(plot_path),
            },
        }

        if args.json_out:
            out_file = Path(args.json_out).expanduser()
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(json.dumps(json_payload, indent=2) + "\n", encoding="utf-8")

        if not args.quiet:
            display_final_results(results, plot_path, confidence, interactive=False)
            if args.json_out:
                console.print(f"[dim]JSON output: {args.json_out}[/dim]")

        return 0
    finally:
        tmp_obj.cleanup()
        if args.cleanup and run_dir.is_dir():
            shutil.rmtree(run_dir, ignore_errors=True)


def resolve_interactive_exif(exif_report: dict) -> tuple[dict | None, float, float, set[str]]:
    act = exif_report.get("actionable", {})
    has_actionable = any(
        sig and sig.get("default_enabled")
        for sig in (act.get("fov"), act.get("compass"), act.get("polar_night"))
    )
    use_exif = True
    if has_actionable:
        use_exif = Confirm.ask(
            "Apply default EXIF constraints (FOV / bearing / daylight)?",
            default=True,
        )
    if not use_exif:
        return None, 0.0, 360.0, set()

    fov_sig = act.get("fov")
    active_fov = fov_sig if (fov_sig and fov_sig.get("default_enabled")) else None
    comp_sig = act.get("compass")
    if comp_sig and comp_sig.get("default_enabled"):
        azi_lo, azi_hi = float(comp_sig["azi_min"]), float(comp_sig["azi_max"])
    else:
        azi_lo, azi_hi = 0.0, 360.0
    pn_sig = act.get("polar_night")
    excl_names = (
        set(pn_sig.get("excluded_names", []))
        if (pn_sig and pn_sig.get("default_enabled"))
        else set()
    )
    return active_fov, azi_lo, azi_hi, excl_names


# Batch Queue (sequential multi-photo processing)

def serialize_region(reg: SearchRegion) -> dict:
    return {
        "name": reg.name,
        "lat_min": round(float(reg.lat_min), 6),
        "lat_max": round(float(reg.lat_max), 6),
        "lon_min": round(float(reg.lon_min), 6),
        "lon_max": round(float(reg.lon_max), 6),
        "subtitle": reg.subtitle,
        "polygon_geojson": reg.polygon_geojson,
    }


def deserialize_region(raw: dict) -> SearchRegion:
    lat_min = float(raw["lat_min"])
    lat_max = float(raw["lat_max"])
    lon_min = float(raw["lon_min"])
    lon_max = float(raw["lon_max"])
    if not (-89.5 <= lat_min < lat_max <= 89.5) or not (-180.0 <= lon_min < lon_max <= 180.0):
        raise ValueError(f"Invalid bounding box in region '{raw.get('name', 'unnamed')}'.")
    return SearchRegion(
        name=str(raw.get("name") or "Custom Area"),
        lat_min=lat_min,
        lat_max=lat_max,
        lon_min=lon_min,
        lon_max=lon_max,
        subtitle=str(raw.get("subtitle", "")),
        polygon_geojson=raw.get("polygon_geojson"),
    )


def expand_batch_inputs(raw_paths: list[str]) -> list[Path]:
    """Expand files and directories into an ordered, deduplicated list of photo paths."""
    photos: list[Path] = []
    seen: set[Path] = set()
    skip_names = {"debug_skyline.png", "debug_top1_match.png"}

    for raw in raw_paths:
        p = Path(raw).expanduser()
        if not p.exists():
            raise ValueError(f"Batch input path not found: {p}")
        if p.is_dir():
            dir_imgs = sorted(
                (
                    child.resolve()
                    for child in p.iterdir()
                    if child.is_file()
                    and child.suffix.lower() in IMAGE_EXTS
                    and child.name.lower() not in skip_names
                ),
                key=lambda x: x.name.lower(),
            )
            for img_p in dir_imgs:
                if img_p not in seen:
                    seen.add(img_p)
                    photos.append(img_p)
        elif p.is_file():
            resolved = p.resolve()
            if resolved not in seen:
                seen.add(resolved)
                photos.append(resolved)

    if not photos:
        raise ValueError("No supported image files found in the given --batch path(s).")
    return photos


def save_batch_queue(queue_path: Path, items: list[dict]) -> None:
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "items": items,
    }
    queue_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_batch_queue(queue_path: Path) -> list[dict]:
    if not queue_path.is_file():
        raise ValueError(f"Batch queue file not found: {queue_path}")
    try:
        raw_data = json.loads(queue_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in batch queue '{queue_path}': {exc}") from exc

    raw_items = raw_data.get("items") if isinstance(raw_data, dict) else raw_data
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("Batch queue must contain a non-empty 'items' list.")

    validated: list[dict] = []
    for idx, item in enumerate(raw_items, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Queue item #{idx} must be a JSON object.")
        img_raw = item.get("image")
        if not img_raw:
            raise ValueError(f"Queue item #{idx} is missing 'image'.")
        img_path = Path(str(img_raw)).expanduser().resolve()
        if not img_path.is_file():
            raise ValueError(f"Queue item #{idx} image not found: {img_path}")

        raw_regions = item.get("regions")
        if not isinstance(raw_regions, list) or not raw_regions:
            raise ValueError(f"Queue item #{idx} ({img_path.name}) must specify at least one region.")
        regions = [deserialize_region(r) for r in raw_regions]

        raw_filters = item.get("filters") or {}
        vantage = str(raw_filters.get("vantage", "any")).strip().lower()
        if vantage not in VANTAGE_CHOICES:
            raise ValueError(f"Queue item #{idx} has invalid vantage '{vantage}'.")

        lake_filter = str(raw_filters.get("lake_filter", "off")).strip().lower()
        if lake_filter not in LAKE_FILTER_CHOICES:
            raise ValueError(f"Queue item #{idx} has invalid lake_filter '{lake_filter}'.")

        fovs_raw = raw_filters.get("fovs")
        fovs_clean: str | None
        if fovs_raw is None or str(fovs_raw).strip().lower() in ("", "auto"):
            fovs_clean = None
        else:
            fovs_clean = validate_fov_string(str(fovs_raw))
            if fovs_clean is None:
                raise ValueError(f"Queue item #{idx} has invalid FOV list '{fovs_raw}'.")

        trace_mode = str(raw_filters.get("trace_mode", item.get("skyline_mode", "auto"))).strip().lower()
        if trace_mode not in ("auto", "manual"):
            raise ValueError(f"Queue item #{idx} has invalid trace_mode '{trace_mode}'.")

        ridges_raw = raw_filters.get("ridges_path") or item.get("ridges_path")
        ridges_clean: str | None = None
        if ridges_raw:
            rp = Path(str(ridges_raw)).expanduser().resolve()
            if not rp.is_file():
                raise ValueError(f"Queue item #{idx} ridges file not found: {rp}")
            ridges_clean = str(rp)

        validated.append(
            {
                "image": str(img_path),
                "run_dir": item.get("run_dir"),
                "skyline_path": item.get("skyline_path"),
                "skyline_mode": str(item.get("skyline_mode", trace_mode)),
                "aspect_ratio": float(item["aspect_ratio"]) if item.get("aspect_ratio") is not None else None,
                "regions": [serialize_region(r) for r in regions],
                "filters": {
                    "azi_min": float(raw_filters.get("azi_min", 0.0)),
                    "azi_max": float(raw_filters.get("azi_max", 360.0)),
                    "fovs": fovs_clean,
                    "min_relief": max(0.0, float(raw_filters.get("min_relief", DEFAULT_MIN_RELIEF_DEG))),
                    "vantage": vantage,
                    "lake_filter": lake_filter,
                    "use_haze_3d": bool(raw_filters.get("use_haze_3d", True)),
                    "trace_mode": trace_mode,
                    "ridges_path": ridges_clean,
                },
                "no_exif": bool(item.get("no_exif", False)),
            }
        )
    return validated


def display_batch_queue_table(items: list[dict]) -> None:
    tbl = Table(title=f"Batch Queue ({len(items)} photo(s))", box=box.SIMPLE_HEAVY, header_style="bold cyan")
    tbl.add_column("#", justify="right", style="yellow", no_wrap=True)
    tbl.add_column("Photo", style="bold")
    tbl.add_column("Trace", no_wrap=True)
    tbl.add_column("3D Haze", no_wrap=True)
    tbl.add_column("Area")
    tbl.add_column("Vantage", no_wrap=True)
    tbl.add_column("Lake", no_wrap=True)
    tbl.add_column("FOV", no_wrap=True)
    tbl.add_column("Azimuth", no_wrap=True)

    for idx, item in enumerate(items, start=1):
        regs = item["regions"]
        area_txt = regs[0]["name"] if len(regs) == 1 else f"{len(regs)} regions"
        flt = item["filters"]
        azi_min, azi_max = float(flt["azi_min"]), float(flt["azi_max"])
        azi_txt = "360°" if (abs(azi_min) < 1e-6 and abs(azi_max - 360.0) < 1e-6) else f"{azi_min:g}°..{azi_max:g}°"
        fov_txt = f"{flt['fovs']}°" if flt.get("fovs") else "auto"
        haze_txt = "ON" if flt.get("use_haze_3d", True) else "OFF"
        trace_txt = str(flt.get("trace_mode", item.get("skyline_mode", "auto")))
        lake_txt = LAKE_FILTER_LABELS.get(str(flt.get("lake_filter", "off")), "Off")
        tbl.add_row(
            str(idx),
            Path(item["image"]).name,
            trace_txt,
            haze_txt,
            area_txt,
            VANTAGE_LABELS.get(flt.get("vantage", "any"), "Any"),
            lake_txt,
            fov_txt,
            azi_txt,
        )
    console.print(tbl)


def display_batch_results_table(rows: list[dict]) -> None:
    tbl = Table(title=f"Batch Results ({len(rows)} photo(s))", box=box.SIMPLE_HEAVY, header_style="bold cyan")
    tbl.add_column("#", justify="right", style="bold", no_wrap=True)
    tbl.add_column("Photo", style="bold")
    tbl.add_column("Status", no_wrap=True)
    tbl.add_column("Confidence", no_wrap=True)
    tbl.add_column("Top #1 NCC", justify="right", no_wrap=True)
    tbl.add_column("Region")
    tbl.add_column("Lat, Lon", no_wrap=True)
    tbl.add_column("Azi / FOV", no_wrap=True)
    tbl.add_column("Time", justify="right", no_wrap=True)

    for idx, row in enumerate(rows, start=1):
        status = row["status"]
        if status == "ok" and row.get("top1_ncc") is not None:
            st_markup = "[green]OK[/green]"
            conf_lvl = row.get("confidence", "LOW")
            conf_style = {"HIGH": "bold green", "MEDIUM": "yellow"}.get(conf_lvl, "red")
            conf_markup = f"[{conf_style}]{conf_lvl}[/{conf_style}]"
            ncc_txt = f"{row['top1_ncc']:.4f}"
            coords_txt = f"{row['lat']:.5f}, {row['lon']:.5f}"
            azi_fov_txt = f"{row['azimuth_deg']:.1f}° / {row['fov_deg']:.0f}°"
            reg_txt = str(row.get("region") or "—")
        elif status == "no_match":
            st_markup = "[yellow]NO MATCH[/yellow]"
            conf_markup = "[dim]LOW[/dim]"
            ncc_txt = "—"
            coords_txt = "—"
            azi_fov_txt = "—"
            reg_txt = "—"
        else:
            st_markup = "[red]ERROR[/red]"
            conf_markup = "[dim]—[/dim]"
            ncc_txt = "—"
            coords_txt = "—"
            azi_fov_txt = "—"
            reg_txt = str(row.get("error") or "failed")[:42]

        tbl.add_row(
            str(idx),
            row["photo"],
            st_markup,
            conf_markup,
            ncc_txt,
            reg_txt,
            coords_txt,
            azi_fov_txt,
            f"{row.get('elapsed_seconds', 0.0):.1f}s",
        )

    console.print()
    console.print(tbl)
    for idx, row in enumerate(rows, start=1):
        if row.get("peakfinder_url"):
            console.print(f"  [{idx}] {row['photo']}  ->  {row['peakfinder_url']}", soft_wrap=True)


def write_batch_summary_csv(csv_path: Path, rows: list[dict]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "photo",
        "image_path",
        "status",
        "confidence",
        "top1_ncc",
        "region",
        "lat",
        "lon",
        "elevation_m",
        "azimuth_deg",
        "fov_deg",
        "roll_deg",
        "peakfinder_url",
        "google_maps_url",
        "elapsed_seconds",
        "run_dir",
        "error",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _build_scripted_batch_items(photos: list[Path], args: argparse.Namespace) -> list[dict]:
    regions = _resolve_cli_regions(args)
    fovs_override = _resolve_cli_fov_override(args)

    if args.azimuth is not None:
        tol = max(1.0, min(180.0, float(args.azimuth_tol)))
        if tol >= 180.0:
            azi_min, azi_max = 0.0, 360.0
        else:
            azi_min = (float(args.azimuth) - tol) % 360.0
            azi_max = (float(args.azimuth) + tol) % 360.0
    else:
        azi_min, azi_max = 0.0, 360.0

    ridges_clean: str | None = None
    if args.ridges:
        rp = Path(args.ridges).expanduser().resolve()
        if not rp.is_file():
            raise ValueError(f"--ridges file not found: {rp}")
        ridges_clean = str(rp)

    ser_regions = [serialize_region(r) for r in regions]
    items: list[dict] = []
    for photo in photos:
        items.append(
            {
                "image": str(photo),
                "run_dir": None,
                "skyline_path": None,
                "skyline_mode": args.trace_mode,
                "aspect_ratio": None,
                "regions": ser_regions,
                "filters": {
                    "azi_min": round(azi_min, 2),
                    "azi_max": round(azi_max, 2),
                    "fovs": fovs_override,
                    "min_relief": max(0.0, float(args.min_relief)),
                    "vantage": args.vantage,
                    "lake_filter": args.lake_filter,
                    "use_haze_3d": not bool(args.no_haze_3d),
                    "trace_mode": args.trace_mode,
                    "ridges_path": ridges_clean,
                },
                "no_exif": bool(args.no_exif),
            }
        )
    return items


def _build_interactive_batch_items(photos: list[Path]) -> list[dict]:
    print_banner()
    console.print(
        f"[bold cyan]Batch Queue Setup[/bold cyan] — Configure {len(photos)} photo(s) up front; "
        "processing runs one by one afterward.\n"
    )

    items: list[dict] = []
    prev_regions: list[SearchRegion] | None = None
    prev_vantage: str = "any"
    prev_lake_filter: str = "off"

    for idx, photo_path in enumerate(photos, start=1):
        console.print()
        console.print(Rule(f"[bold cyan]Photo {idx}/{len(photos)} — {photo_path.name}[/bold cyan]", style="cyan"))
        run_dir, skyline_path, resolved_photo, aspect_ratio, _, exif_report, sky_mode, haze_3d = (
            configure_skyline_for_photo(photo_path, allow_change_photo=False)
        )
        exif_info, init_azi_min, init_azi_max, exif_excl = resolve_interactive_exif(exif_report)
        default_haze_3d = bool((haze_3d or {}).get("recommended_enabled", True))
        use_haze_3d = Confirm.ask("Enable 3D haze & multi-ridge depth cues?", default=default_haze_3d)

        reuse_prev = False
        if prev_regions is not None:
            prev_label = prev_regions[0].name if len(prev_regions) == 1 else f"{len(prev_regions)} regions"
            reuse_prev = Confirm.ask(
                f"Reuse previous search area ({prev_label}), vantage ({VANTAGE_LABELS.get(prev_vantage, 'Any')}) & lake ({LAKE_FILTER_LABELS.get(prev_lake_filter, 'Off')})?",
                default=True,
            )

        if reuse_prev and prev_regions is not None:
            regions = prev_regions
            vantage = prev_vantage
            lake_filter = prev_lake_filter
        else:
            vantage = prompt_vantage_point(default=prev_vantage)
            lake_filter = prompt_lake_filter(default=prev_lake_filter)
            regions = run_step2_select_regions(exif_excluded_names=exif_excl)
            prev_regions = regions
            prev_vantage = vantage
            prev_lake_filter = lake_filter

        init_filters = SearchFilters(
            azi_min=init_azi_min,
            azi_max=init_azi_max,
            fovs=exif_info["fovs_str"] if exif_info else default_fovs_for_aspect(aspect_ratio),
            vantage=vantage,
            lake_filter=lake_filter,
            use_haze_3d=use_haze_3d,
            trace_mode=sky_mode,
        )
        filters = prompt_step3_filters(init_filters, exif_info, photo_aspect=aspect_ratio)

        items.append(
            {
                "image": str(resolved_photo),
                "run_dir": str(run_dir),
                "skyline_path": str(skyline_path),
                "skyline_mode": sky_mode,
                "aspect_ratio": round(aspect_ratio, 5),
                "regions": [serialize_region(r) for r in regions],
                "filters": {
                    "azi_min": round(filters.azi_min, 2),
                    "azi_max": round(filters.azi_max, 2),
                    "fovs": filters.fovs,
                    "min_relief": filters.min_relief,
                    "vantage": filters.vantage,
                    "lake_filter": filters.lake_filter,
                    "use_haze_3d": filters.use_haze_3d,
                    "trace_mode": filters.trace_mode,
                    "ridges_path": str(filters.ridges_path) if filters.ridges_path else None,
                },
                "no_exif": False,
            }
        )
    return items


def run_batch_mode(args: argparse.Namespace) -> int:
    interactive_setup = False
    try:
        if args.batch_queue:
            if not args.quiet:
                print_web_ui_hint()
            items = load_batch_queue(Path(args.batch_queue).expanduser())
        else:
            photos = expand_batch_inputs(args.batch or [])
            has_cli_area = bool(
                args.bbox
                or args.center
                or args.ranges
                or args.country_presets
                or args.continent
                or args.climate
                or args.elevation_class
                or args.relief_type
                or args.features
            )
            if args.no_interactive or has_cli_area:
                if not args.quiet:
                    print_web_ui_hint()
                items = _build_scripted_batch_items(photos, args)
            else:
                interactive_setup = True
                items = _build_interactive_batch_items(photos)
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        console.print("\n[yellow]Batch setup aborted.[/yellow]")
        return 130

    if not args.quiet:
        console.print()
        display_batch_queue_table(items)

    if args.save_queue:
        q_path = Path(args.save_queue).expanduser()
        save_batch_queue(q_path, items)
        if not args.quiet:
            console.print(f"[green]Saved batch queue:[/green] {q_path}")
    elif interactive_setup and not args.batch_dry_run:
        if Confirm.ask("Save this batch queue as JSON before running?", default=False):
            default_q = f"batch_queue_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            raw_q = Prompt.ask("Queue JSON path", default=default_q).strip()
            if raw_q:
                q_path = Path(raw_q).expanduser()
                save_batch_queue(q_path, items)
                console.print(f"[green]Saved batch queue:[/green] {q_path}")

    if args.batch_dry_run:
        if not args.quiet:
            console.print(f"[green]Batch dry-run OK:[/green] {len(items)} photo(s) ready (no DEM scans started).")
        return 0

    if interactive_setup and not Confirm.ask(f"Start sequential processing of {len(items)} photo(s)?", default=True):
        console.print("[yellow]Batch cancelled (queue items preserved on disk).[/yellow]")
        return 0

    summary_rows: list[dict] = []
    batch_t0 = time.perf_counter()

    for idx, item in enumerate(items, start=1):
        photo_path = Path(item["image"])
        if not args.quiet:
            console.print()
            console.print(
                Rule(f"[bold cyan]Batch {idx}/{len(items)} — {photo_path.name}[/bold cyan]", style="cyan")
            )

        t_item = time.perf_counter()
        run_dir_raw = item.get("run_dir")
        run_dir = Path(run_dir_raw) if run_dir_raw else create_run_dir(photo_path)
        run_dir.mkdir(parents=True, exist_ok=True)
        tmp_obj = tempfile.TemporaryDirectory(prefix=".tmp_batch_", dir=str(run_dir))

        try:
            skyline_raw = item.get("skyline_path")
            skyline_path = Path(skyline_raw) if skyline_raw else (run_dir / "skyline.npy")
            aspect_ratio = item.get("aspect_ratio")
            exif_report: dict | None = None

            if not skyline_path.is_file() or aspect_ratio is None:
                ok, sky_meta, raw_out = extract_skyline_headless(photo_path, run_dir)
                if not ok:
                    raise RuntimeError(f"Skyline extraction failed: {raw_out}")
                skyline_path = sky_meta["skyline_path"]
                aspect_ratio = float(sky_meta["aspect_ratio"])
                exif_report = sky_meta["exif_report"]

            flt_cfg = item["filters"]
            fovs = flt_cfg.get("fovs")
            azi_min = float(flt_cfg.get("azi_min", 0.0))
            azi_max = float(flt_cfg.get("azi_max", 360.0))
            no_exif = bool(item.get("no_exif", False))

            if not fovs:
                if exif_report is None:
                    exif_report = inspect_photo_exif_report(photo_path, int(round(1000 * aspect_ratio)), 1000)
                fov_sig = exif_report.get("actionable", {}).get("fov")
                if not no_exif and fov_sig and fov_sig.get("default_enabled"):
                    fovs = fov_sig["fovs_str"]
                else:
                    fovs = default_fovs_for_aspect(aspect_ratio)

            if not no_exif and abs(azi_min) < 1e-6 and abs(azi_max - 360.0) < 1e-6 and exif_report is not None:
                comp_sig = exif_report.get("actionable", {}).get("compass")
                if comp_sig and comp_sig.get("default_enabled"):
                    azi_min = float(comp_sig["azi_min"])
                    azi_max = float(comp_sig["azi_max"])

            regions = [deserialize_region(r) for r in item["regions"]]
            ridges_item = flt_cfg.get("ridges_path")
            filters = SearchFilters(
                azi_min=azi_min,
                azi_max=azi_max,
                fovs=str(fovs),
                min_relief=max(0.0, float(flt_cfg.get("min_relief", DEFAULT_MIN_RELIEF_DEG))),
                vantage=str(flt_cfg.get("vantage", "any")),
                lake_filter=str(flt_cfg.get("lake_filter", "off")),
                use_haze_3d=bool(flt_cfg.get("use_haze_3d", True)),
                trace_mode=str(flt_cfg.get("trace_mode", item.get("skyline_mode", "auto"))),
                ridges_path=Path(ridges_item) if ridges_item else None,
            )

            results, _, confidence, plot_path = execute_coarse_to_fine(
                skyline_path,
                float(aspect_ratio),
                regions,
                filters,
                run_dir=run_dir,
                tmp_dir=Path(tmp_obj.name),
                quiet=args.quiet,
                photo_label=photo_path.name,
                skyline_mode=filters.trace_mode,
            )
            elapsed_item = round(time.perf_counter() - t_item, 2)

            per_photo_payload = {
                "status": "ok" if results else "no_match",
                "confidence": confidence,
                "top_matches": [
                    {
                        "rank": m["rank"],
                        "score": round(float(m["ncc"]), 4),
                        "lat": round(float(m["lat"]), 5),
                        "lon": round(float(m["lon"]), 5),
                        "elevation_m": round(float(m["elev"]), 1),
                        "azimuth_deg": round(float(m["azi"]), 1),
                        "fov_deg": round(float(m["fov"]), 1),
                        "roll_deg": round(float(m.get("roll", 0.0)), 1),
                        "region": m["region"],
                        "peakfinder_url": m["url"],
                        "google_maps_url": f"https://www.google.com/maps?q={m['lat']:.5f},{m['lon']:.5f}",
                    }
                    for m in results
                ],
                "scan_metadata": {
                    "image": str(photo_path),
                    "skyline_mode": filters.trace_mode,
                    "trace_mode": filters.trace_mode,
                    "use_haze_3d": filters.use_haze_3d,
                    "fovs": filters.fovs,
                    "azimuth_range": [round(filters.azi_min, 2), round(filters.azi_max, 2)],
                    "vantage": filters.vantage,
                    "lake_filter": filters.lake_filter,
                    "lake_filter_label": LAKE_FILTER_LABELS.get(filters.lake_filter, "Off"),
                    "cache_gb": DEM_CACHE_MAX_GB,
                    "elapsed_seconds": elapsed_item,
                    "run_dir": None if args.cleanup else str(run_dir),
                },
            }
            if not args.cleanup:
                (run_dir / "results.json").write_text(
                    json.dumps(per_photo_payload, indent=2) + "\n", encoding="utf-8"
                )

            if not args.quiet:
                display_final_results(results, plot_path, confidence, interactive=False)

            if results:
                top1 = results[0]
                summary_rows.append(
                    {
                        "photo": photo_path.name,
                        "image_path": str(photo_path),
                        "status": "ok",
                        "confidence": confidence.get("level", "LOW"),
                        "top1_ncc": round(float(top1["ncc"]), 4),
                        "region": top1["region"],
                        "lat": round(float(top1["lat"]), 5),
                        "lon": round(float(top1["lon"]), 5),
                        "elevation_m": round(float(top1["elev"]), 1),
                        "azimuth_deg": round(float(top1["azi"]), 1),
                        "fov_deg": round(float(top1["fov"]), 1),
                        "roll_deg": round(float(top1.get("roll", 0.0)), 1),
                        "peakfinder_url": top1["url"],
                        "google_maps_url": f"https://www.google.com/maps?q={top1['lat']:.5f},{top1['lon']:.5f}",
                        "elapsed_seconds": elapsed_item,
                        "run_dir": None if args.cleanup else format_run_rel(run_dir),
                        "error": "",
                    }
                )
            else:
                summary_rows.append(
                    {
                        "photo": photo_path.name,
                        "image_path": str(photo_path),
                        "status": "no_match",
                        "confidence": "LOW",
                        "top1_ncc": None,
                        "region": "",
                        "lat": None,
                        "lon": None,
                        "elevation_m": None,
                        "azimuth_deg": None,
                        "fov_deg": None,
                        "roll_deg": None,
                        "peakfinder_url": "",
                        "google_maps_url": "",
                        "elapsed_seconds": elapsed_item,
                        "run_dir": None if args.cleanup else format_run_rel(run_dir),
                        "error": "",
                    }
                )
        except KeyboardInterrupt:
            console.print("\n[yellow]Batch interrupted by user.[/yellow]")
            return 130
        except Exception as exc:
            elapsed_item = round(time.perf_counter() - t_item, 2)
            if not args.quiet:
                console.print(f"[red]Failed on {photo_path.name}: {exc}[/red]")
            summary_rows.append(
                {
                    "photo": photo_path.name,
                    "image_path": str(photo_path),
                    "status": "error",
                    "confidence": "",
                    "top1_ncc": None,
                    "region": "",
                    "lat": None,
                    "lon": None,
                    "elevation_m": None,
                    "azimuth_deg": None,
                    "fov_deg": None,
                    "roll_deg": None,
                    "peakfinder_url": "",
                    "google_maps_url": "",
                    "elapsed_seconds": elapsed_item,
                    "run_dir": None if args.cleanup else format_run_rel(run_dir),
                    "error": str(exc),
                }
            )
        finally:
            tmp_obj.cleanup()
            if args.cleanup and run_dir.is_dir():
                shutil.rmtree(run_dir, ignore_errors=True)

    total_elapsed = round(time.perf_counter() - batch_t0, 2)
    batch_report = {
        "status": "completed",
        "total_photos": len(summary_rows),
        "elapsed_seconds": total_elapsed,
        "results": summary_rows,
    }

    if not args.quiet:
        display_batch_results_table(summary_rows)
        console.print(f"\n[dim]Batch completed in {total_elapsed:.1f}s (dem_cache/ reused across photos).[/dim]")

    if args.batch_json:
        out_j = Path(args.batch_json).expanduser()
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(batch_report, indent=2) + "\n", encoding="utf-8")
        if not args.quiet:
            console.print(f"[dim]Batch JSON summary: {out_j}[/dim]")

    if args.batch_csv:
        out_c = Path(args.batch_csv).expanduser()
        write_batch_summary_csv(out_c, summary_rows)
        if not args.quiet:
            console.print(f"[dim]Batch CSV summary:  {out_c}[/dim]")

    if interactive_setup and not args.batch_json and not args.batch_csv:
        if Confirm.ask("Export batch summary to JSON or CSV?", default=False):
            fmt = Prompt.ask("Format", choices=["json", "csv", "both"], default="csv")
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            if fmt in ("json", "both"):
                p_j = Path(Prompt.ask("JSON path", default=f"batch_results_{stamp}.json").strip()).expanduser()
                p_j.parent.mkdir(parents=True, exist_ok=True)
                p_j.write_text(json.dumps(batch_report, indent=2) + "\n", encoding="utf-8")
                console.print(f"[green]Wrote {p_j}[/green]")
            if fmt in ("csv", "both"):
                p_c = Path(Prompt.ask("CSV path", default=f"batch_results_{stamp}.csv").strip()).expanduser()
                write_batch_summary_csv(p_c, summary_rows)
                console.print(f"[green]Wrote {p_c}[/green]")

    return 0


def run_interactive() -> int:
    print_banner()
    session_run_dirs: list[Path] = []
    tmp_objs: list[tempfile.TemporaryDirectory] = []

    def open_run_tmp(run_dir: Path) -> Path:
        t_obj = tempfile.TemporaryDirectory(prefix=".tmp_", dir=str(run_dir))
        tmp_objs.append(t_obj)
        return Path(t_obj.name)

    try:
        run_dir, skyline_path, photo_path, photo_aspect, _, exif_report, sky_mode, haze_3d = run_step1_skyline()
        session_run_dirs.append(run_dir)
        tmp_dir = open_run_tmp(run_dir)
        exif_info, init_azi_min, init_azi_max, exif_excl = resolve_interactive_exif(exif_report)
        default_haze_3d = bool((haze_3d or {}).get("recommended_enabled", True))
        use_haze_3d = Confirm.ask("Enable 3D haze & multi-ridge depth cues?", default=default_haze_3d)
        vantage = prompt_vantage_point(default="any")
        lake_filter = prompt_lake_filter(default="off")
        regions = run_step2_select_regions(exif_excluded_names=exif_excl)
        filters = SearchFilters(
            azi_min=init_azi_min,
            azi_max=init_azi_max,
            fovs=exif_info["fovs_str"] if exif_info else default_fovs_for_aspect(photo_aspect),
            vantage=vantage,
            lake_filter=lake_filter,
            use_haze_3d=use_haze_3d,
            trace_mode=sky_mode,
        )
        cached_coarse: list[tuple[SearchRegion, Path]] | None = None

        while True:
            prev_vantage = filters.vantage
            prev_lake = filters.lake_filter
            filters = prompt_step3_filters(filters, exif_info, photo_aspect=photo_aspect)
            if filters.vantage != prev_vantage or filters.lake_filter != prev_lake:
                cached_coarse = None
            results, cached_coarse, confidence, plot_path = execute_coarse_to_fine(
                skyline_path,
                photo_aspect,
                regions,
                filters,
                run_dir=run_dir,
                tmp_dir=tmp_dir,
                cached_coarse_chunks=cached_coarse,
                photo_label=photo_path.name,
                skyline_mode=filters.trace_mode,
            )
            display_final_results(results, plot_path, confidence, interactive=True)

            console.print("\n  [1] Re-run with new FOV/azimuth  [2] Change search area  [3] New photo  [q] Quit")
            action = Prompt.ask("Next", choices=["1", "2", "3", "q"], default="q").strip().lower()
            if action == "1":
                continue
            if action == "2":
                filters.vantage = prompt_vantage_point(default=filters.vantage)
                filters.lake_filter = prompt_lake_filter(default=filters.lake_filter)
                regions = run_step2_select_regions(exif_excluded_names=exif_excl)
                cached_coarse = None
                continue
            if action == "3":
                for t_obj in tmp_objs:
                    t_obj.cleanup()
                tmp_objs.clear()
                run_dir, skyline_path, photo_path, photo_aspect, _, exif_report, sky_mode, haze_3d = run_step1_skyline()
                session_run_dirs.append(run_dir)
                tmp_dir = open_run_tmp(run_dir)
                exif_info, init_azi_min, init_azi_max, exif_excl = resolve_interactive_exif(exif_report)
                default_haze_3d = bool((haze_3d or {}).get("recommended_enabled", True))
                use_haze_3d = Confirm.ask("Enable 3D haze & multi-ridge depth cues?", default=default_haze_3d)
                vantage = prompt_vantage_point(default="any")
                lake_filter = prompt_lake_filter(default="off")
                regions = run_step2_select_regions(exif_excluded_names=exif_excl)
                filters = SearchFilters(
                    azi_min=init_azi_min,
                    azi_max=init_azi_max,
                    fovs=exif_info["fovs_str"] if exif_info else default_fovs_for_aspect(photo_aspect),
                    vantage=vantage,
                    lake_filter=lake_filter,
                    use_haze_3d=use_haze_3d,
                    trace_mode=sky_mode,
                )
                cached_coarse = None
                continue
            prompt_exit_cleanup(session_run_dirs, tmp_objs)
            return 0
    except (KeyboardInterrupt, EOFError):
        console.print("\n[yellow]Aborted.[/yellow]")
        return 130
    finally:
        for t_obj in tmp_objs:
            try:
                t_obj.cleanup()
            except OSError:
                pass


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.cache_gb < 0.0:
        print("Error: --cache-gb must be >= 0.", file=sys.stderr)
        return 1
    set_cache_limit_gb(args.cache_gb)

    if not verify_pipeline_files():
        return 1

    if args.web:
        if str(PROJECT_DIR) not in sys.path:
            sys.path.insert(0, str(PROJECT_DIR))
        from web.app import run_server

        run_server(host=args.host, port=args.port, cache_gb=args.cache_gb)
        return 0

    if args.batch or args.batch_queue:
        return run_batch_mode(args)

    scripted_requested = bool(
        args.no_interactive
        or args.image
        or args.bbox
        or args.center
        or args.ranges
        or args.country_presets
        or args.continent
        or args.climate
        or args.elevation_class
        or args.relief_type
        or args.features
        or args.json_out
    )
    if scripted_requested:
        try:
            return run_noninteractive(args)
        except KeyboardInterrupt:
            print("\nAborted.", file=sys.stderr)
            return 130

    return run_interactive()


if __name__ == "__main__":
    raise SystemExit(main())
