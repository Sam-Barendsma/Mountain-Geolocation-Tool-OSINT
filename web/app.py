#!/usr/bin/env python3
"""
Mountain OSINT — Local Web Interface Backend (FastAPI + Uvicorn).

HTTP/SSE layer over the classical CV & Copernicus DEM 30m pipeline
(`1_skyline.py`, `2_index_dem.py`, `3_search.py`, and `mountain_osint.py`).
"""

from __future__ import annotations

import asyncio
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
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import exif_utils  # noqa: E402
import mountain_osint as mo  # noqa: E402

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"

ALLOWED_UPLOAD_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".avif", ".bmp", ".tif", ".tiff"}
_FORMAT_TO_EXT = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "AVIF": ".avif",
    "BMP": ".bmp",
    "TIFF": ".tif",
}
MAX_UPLOAD_BYTES = 40 * 1024 * 1024  # 40 MB safety cap
ALLOWED_CACHE_GB = (2.0, 4.0, 8.0)
WEB_LAKE_LABELS = {
    "off": "Off",
    "shore": "Shore (1.5 km)",
    "visible": "Visible (5.0 km)",
}


def _validate_cache_gb(raw: float | None) -> float:
    if raw is None:
        cur = float(mo.DEM_CACHE_MAX_GB)
        for opt in ALLOWED_CACHE_GB:
            if abs(cur - opt) < 1e-6:
                return opt
        return 4.0
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid cache_gb. Expected one of: 2, 4, 8.") from exc
    for opt in ALLOWED_CACHE_GB:
        if abs(val - opt) < 1e-6:
            return opt
    raise HTTPException(status_code=400, detail="Invalid cache_gb. Expected one of: 2, 4, 8.")

_skyline_mod_lock = threading.Lock()
_skyline_mod: Any | None = None


def get_skyline_module() -> Any:
    global _skyline_mod
    with _skyline_mod_lock:
        if _skyline_mod is None:
            p_str = str(PROJECT_DIR)
            if p_str not in sys.path:
                sys.path.insert(0, p_str)
            _skyline_mod = importlib.import_module("1_skyline")
        return _skyline_mod


def compute_relief_levels(entry: dict) -> list[int]:
    """Map catalog relief_type and elevation_class onto overlapping 1..4 slider levels."""
    rtype = str(entry.get("relief_type", "")).lower()
    elev_cls = str(entry.get("elevation_class", "")).lower()
    feats = {str(f).lower() for f in entry.get("features", [])}
    levels: set[int] = set()

    if rtype == "rolling_ridges":
        levels.update({1, 2})
        if elev_cls in ("high", "extreme"):
            levels.add(3)
    elif rtype == "plateau_canyon":
        levels.update({2, 3})
        if elev_cls == "low":
            levels.add(1)
        if elev_cls in ("high", "extreme") or "canyon" in feats:
            levels.add(4)
    elif rtype == "volcanic":
        levels.update({2, 3})
        if elev_cls in ("high", "extreme"):
            levels.add(4)
    elif rtype == "fjord_coastal":
        levels.update({3, 4})
        if elev_cls in ("low", "medium"):
            levels.add(2)
    elif rtype == "jagged_peaks":
        levels.update({3, 4})
        if elev_cls in ("low", "medium"):
            levels.add(2)
    else:
        reliefs = entry.get("relief", [])
        if isinstance(reliefs, str):
            reliefs = [reliefs]
        if "rolling_ridges" in reliefs:
            levels.update({1, 2})
        if "steep_peaks" in reliefs:
            levels.update({3, 4})

    if not levels:
        levels = {1, 2, 3, 4}
    return sorted(levels)


def enrich_catalog_entry(idx: int, entry: dict) -> dict:
    reg = mo.SearchRegion(
        name=entry["name"],
        lat_min=float(entry["lat_min"]),
        lat_max=float(entry["lat_max"]),
        lon_min=float(entry["lon_min"]),
        lon_max=float(entry["lon_max"]),
        subtitle=entry.get("region", ""),
    )
    raw_clim = [str(c).lower() for c in entry.get("climate", [])]
    # Expose both canonical 'alpine' and legacy 'alpine_glacier' for existing UI filters.
    compat_clim = list(raw_clim)
    if "alpine" in compat_clim and "alpine_glacier" not in compat_clim:
        compat_clim.append("alpine_glacier")
    return {
        "id": idx,
        "name": entry["name"],
        "region": entry.get("region", ""),
        "display_name": f"{entry['name']} ({entry.get('region', '')})",
        "lat_min": reg.lat_min,
        "lat_max": reg.lat_max,
        "lon_min": reg.lon_min,
        "lon_max": reg.lon_max,
        "center_lat": round(0.5 * (reg.lat_min + reg.lat_max), 5),
        "center_lon": round(0.5 * (reg.lon_min + reg.lon_max), 5),
        "area_km2": round(reg.area_km2, 1),
        "continent": entry.get("continent", ""),
        "countries": list(entry.get("countries", [])),
        "hemisphere": entry.get("hemisphere", "north"),
        "climate": compat_clim,
        "elevation_class": entry.get("elevation_class", ""),
        "relief_type": entry.get("relief_type", ""),
        "relief": list(entry.get("relief", [])),
        "relief_levels": compute_relief_levels(entry),
        "features": list(entry.get("features", [])),
        "aliases": list(entry.get("aliases", [])),
    }


def enrich_country_entry(idx: int, entry: dict) -> dict:
    reg = mo.SearchRegion(
        name=entry["name"],
        lat_min=float(entry["lat_min"]),
        lat_max=float(entry["lat_max"]),
        lon_min=float(entry["lon_min"]),
        lon_max=float(entry["lon_max"]),
        subtitle=entry.get("country", ""),
    )
    raw_clim = [str(c).lower() for c in entry.get("climate", [])]
    compat_clim = list(raw_clim)
    if "alpine" in compat_clim and "alpine_glacier" not in compat_clim:
        compat_clim.append("alpine_glacier")
    return {
        "id": int(entry.get("id", idx)),
        "code": str(entry.get("code", "")),
        "name": entry["name"],
        "country": entry.get("country", ""),
        "countries": list(entry.get("countries", [entry.get("country", "")])),
        "region": entry.get("region", entry.get("country", "")),
        "display_name": entry["name"],
        "is_whole_country": bool(entry.get("is_whole_country", True)),
        "subregion_group": entry.get("subregion_group", entry.get("country", "")),
        "lat_min": reg.lat_min,
        "lat_max": reg.lat_max,
        "lon_min": reg.lon_min,
        "lon_max": reg.lon_max,
        "bbox": list(entry.get("bbox", [reg.lat_min, reg.lon_min, reg.lat_max, reg.lon_max])),
        "center_lat": round(0.5 * (reg.lat_min + reg.lat_max), 5),
        "center_lon": round(0.5 * (reg.lon_min + reg.lon_max), 5),
        "area_km2": float(entry.get("area_km2", round(reg.area_km2, 1))),
        "est_tiles": int(entry.get("est_tiles", 1)),
        "est_download_mb": int(entry.get("est_download_mb", 30)),
        "overlap_km": int(entry.get("overlap_km", 0)),
        "continent": entry.get("continent", ""),
        "hemisphere": entry.get("hemisphere", "north"),
        "climate": compat_clim,
        "elevation_class": entry.get("elevation_class", ""),
        "relief_type": entry.get("relief_type", ""),
        "relief_levels": compute_relief_levels(entry),
        "features": list(entry.get("features", [])),
        "aliases": list(entry.get("aliases", [])),
    }


def get_enriched_catalog() -> list[dict]:
    raw = mo.load_mountain_catalog()
    return [enrich_catalog_entry(i, e) for i, e in enumerate(raw)]


# Project and scan state

def _safe_project_dir(project_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", project_id) or ".." in project_id:
        raise HTTPException(status_code=400, detail="Invalid project identifier.")
    target = (mo.RUNS_DIR / project_id).resolve()
    runs_root = mo.RUNS_DIR.resolve()
    if runs_root not in target.parents:
        raise HTTPException(status_code=400, detail="Invalid project path.")
    if not target.is_dir():
        raise HTTPException(status_code=404, detail="Project folder not found.")
    return target


def _load_project_meta(run_dir: Path) -> dict:
    meta_path = run_dir / "project_meta.json"
    if meta_path.is_file():
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _save_project_meta(run_dir: Path, meta: dict) -> None:
    meta_path = run_dir / "project_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _compute_skyline_stats(run_dir: Path) -> dict:
    sky_path = run_dir / "skyline.npy"
    w_path = run_dir / "skyline_weights.npy"
    h_path = run_dir / "skyline_haze.npy"
    if not sky_path.is_file():
        return {}
    sky = np.load(str(sky_path))
    finite = np.isfinite(sky)
    n_total = int(len(sky))
    n_valid = int(np.sum(finite))
    stats: dict[str, Any] = {
        "total_columns": n_total,
        "valid_columns": n_valid,
        "coverage_pct": round(100.0 * n_valid / max(1, n_total), 1),
        "min_height": round(float(np.nanmin(sky)), 3) if n_valid > 0 else 0.0,
        "max_height": round(float(np.nanmax(sky)), 3) if n_valid > 0 else 0.0,
        "has_gaps": n_valid < n_total,
    }
    if w_path.is_file() and n_valid > 0:
        w_arr = np.load(str(w_path))
        stats["weights_mean"] = round(float(np.mean(w_arr[finite])), 2)
    if h_path.is_file():
        hz = np.load(str(h_path))
        hz_fin = hz[np.isfinite(hz)]
        if len(hz_fin) >= 4:
            stats["haze_span"] = round(
                float(np.percentile(hz_fin, 90) - np.percentile(hz_fin, 10)), 3
            )
    return stats


def _find_input_photo(run_dir: Path, meta: dict) -> Path | None:
    fname = meta.get("photo_filename")
    if fname:
        p = run_dir / fname
        if p.is_file():
            return p
    for p in run_dir.iterdir():
        if p.is_file() and p.name.startswith("input_photo."):
            return p
    return None


def _downsample_y_norm(arr: np.ndarray, target_cols: int) -> list[float | None]:
    """Resample a 1D normalized ridge array to target_cols while preserving NaN gaps."""
    src = np.asarray(arr, dtype=np.float32)
    w = len(src)
    if w == 0 or target_cols <= 0:
        return []
    if w == target_cols:
        return [round(float(v), 4) if np.isfinite(v) else None for v in src]

    out: list[float | None] = [None] * target_cols
    xs_src = np.linspace(0.0, float(w - 1), target_cols)
    for ci, sx in enumerate(xs_src):
        lo = int(math.floor(sx))
        hi = min(w - 1, lo + 1)
        v_lo = src[lo]
        v_hi = src[hi]
        if np.isfinite(v_lo) and np.isfinite(v_hi):
            frac = sx - lo
            out[ci] = round(float((1.0 - frac) * v_lo + frac * v_hi), 4)
        elif np.isfinite(v_lo) and (sx - lo) < 0.5:
            out[ci] = round(float(v_lo), 4)
        elif np.isfinite(v_hi) and (sx - lo) >= 0.5:
            out[ci] = round(float(v_hi), 4)
    return out


def _upsample_y_norm(y_vals: list[float | None], target_w: int) -> np.ndarray:
    """Upsample an editor column array to full image width without bridging NaN gaps."""
    out = np.full(target_w, np.nan, dtype=np.float32)
    n = len(y_vals)
    if n == 0 or target_w <= 0:
        return out
    src = np.array([float(v) if v is not None else np.nan for v in y_vals], dtype=np.float32)
    if n == target_w:
        return np.clip(src, 0.0, 1.0)

    fin = np.isfinite(src)
    if not np.any(fin):
        return out

    # Find contiguous finite runs in editor space and interpolate each run independently.
    idx = 0
    scale = float(target_w - 1) / float(max(1, n - 1))
    while idx < n:
        if not fin[idx]:
            idx += 1
            continue
        start = idx
        while idx + 1 < n and fin[idx + 1]:
            idx += 1
        end = idx
        x_lo = max(0, int(round(start * scale)))
        x_hi = min(target_w - 1, int(round(end * scale)))
        if start == end or x_lo == x_hi:
            out[x_lo : x_hi + 1] = float(np.clip(src[start], 0.0, 1.0))
        else:
            xs_run = np.arange(x_lo, x_hi + 1, dtype=np.float32)
            xs_src = np.linspace(float(x_lo), float(x_hi), end - start + 1, dtype=np.float32)
            out[x_lo : x_hi + 1] = np.clip(
                np.interp(xs_run, xs_src, src[start : end + 1]).astype(np.float32),
                0.0,
                1.0,
            )
        idx += 1
    return out


def _load_editor_ridges_payload(run_dir: Path, editor_cols: int = 800) -> dict:
    """Load ridges.json + ridges.npz into compact editor-ready arrays for the Web UI."""
    sky_mod = get_skyline_module()
    ridges_path = run_dir / "ridges.json"
    colors = [
        {
            "index": int(c["index"]),
            "role": str(c["role"]),
            "label": str(c["label"]),
            "hex": str(c["hex"]),
        }
        for c in sky_mod.RIDGE_LAYER_COLORS
    ]

    if ridges_path.is_file():
        bundle = sky_mod.load_ridges_bundle(ridges_path)
        w = int(bundle.get("image_width", editor_cols))
        n_cols = min(w, editor_cols) if w > 0 else editor_cols
        layers_out: list[dict] = []
        for lm in bundle.get("layers_data", []):
            y_norm = lm["y_norm"]
            layers_out.append(
                {
                    "index": int(lm.get("index", 0)),
                    "role": str(lm.get("role", "horizon" if lm.get("index", 0) == 0 else "sub_ridge")),
                    "label": str(lm.get("label", colors[min(int(lm.get("index", 0)), len(colors) - 1)]["label"])),
                    "color_hex": str(lm.get("color_hex", colors[min(int(lm.get("index", 0)), len(colors) - 1)]["hex"])),
                    "source": str(lm.get("source", bundle.get("trace_mode", "auto"))),
                    "coverage_pct": float(lm.get("coverage_pct", 0.0)),
                    "confidence": float(lm.get("confidence", 0.0)),
                    "visible": True,
                    "y_norm": _downsample_y_norm(y_norm, n_cols),
                }
            )
        return {
            "editor_cols": n_cols,
            "trace_mode": str(bundle.get("trace_mode", "auto")),
            "haze_3d": bundle.get("haze_3d", {}),
            "layer_colors": colors,
            "layers": layers_out,
        }

    sky_path = run_dir / "skyline.npy"
    layers_fallback: list[dict] = []
    n_cols = editor_cols
    if sky_path.is_file():
        sky = np.load(str(sky_path)).astype(np.float32)
        n_cols = min(len(sky), editor_cols)
        fin = np.isfinite(sky)
        layers_fallback.append(
            {
                "index": 0,
                "role": "horizon",
                "label": colors[0]["label"],
                "color_hex": colors[0]["hex"],
                "source": "auto",
                "coverage_pct": round(float(np.mean(fin)) * 100.0, 1) if len(sky) else 0.0,
                "confidence": 1.0,
                "visible": True,
                "y_norm": _downsample_y_norm(sky, n_cols),
            }
        )
    return {
        "editor_cols": n_cols,
        "trace_mode": "auto",
        "haze_3d": {
            "confidence_score": 0.0,
            "reliable": False,
            "recommended_enabled": True,
            "warnings": [],
            "metrics": {},
        },
        "layer_colors": colors,
        "layers": layers_fallback,
    }


def _backup_auto_ridges(run_dir: Path) -> None:
    """Keep an untouched copy of auto-extracted ridges so Reset to Auto is instant."""
    for name in ("ridges.json", "ridges.npz", "skyline.npy", "skyline_weights.npy", "skyline_haze.npy", "debug_skyline.png"):
        src = run_dir / name
        if src.is_file():
            shutil.copy2(src, run_dir / f"auto_{name}")


@dataclass
class ScanJob:
    scan_id: str
    project_id: str
    run_dir: Path
    status: str = "queued"  # queued | running | completed | cancelled | failed
    round: int = 0
    round_label: str = "Preparing scan..."
    round_current: int = 0
    round_total: int = 0
    round_percent: float = 0.0
    overall_percent: float = 0.0
    status_message: str = "Initializing..."
    current_region: str = ""
    best_ncc: float | None = None
    best_region: str = ""
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    eta_seconds: float | None = None
    plan: dict = field(default_factory=dict)
    vantage: str = "any"
    scan_params: dict = field(default_factory=dict)
    skipped: dict = field(
        default_factory=lambda: {"ocean": 0, "flat": 0, "polygon": 0, "vantage": 0, "lake": 0, "failed": 0}
    )
    results: list[dict] = field(default_factory=list)
    confidence: dict | None = None
    plot_url: str | None = None
    error: str | None = None
    logs: list[str] = field(default_factory=list)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    active_proc: subprocess.Popen | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    version: int = 0

    def update(self, **kwargs: Any) -> None:
        with self.lock:
            for k, v in kwargs.items():
                setattr(self, k, v)
            self.version += 1

    def add_log(self, msg: str) -> None:
        with self.lock:
            ts = time.strftime("%H:%M:%S")
            self.logs.append(f"[{ts}] {msg}")
            if len(self.logs) > 25:
                self.logs = self.logs[-25:]
            self.version += 1

    def snapshot(self) -> dict:
        with self.lock:
            now = self.finished_at if self.finished_at is not None else time.time()
            elapsed = max(0.0, now - self.started_at)
            return {
                "scan_id": self.scan_id,
                "project_id": self.project_id,
                "status": self.status,
                "round": self.round,
                "round_label": self.round_label,
                "round_current": self.round_current,
                "round_total": self.round_total,
                "round_percent": round(self.round_percent, 1),
                "overall_percent": round(self.overall_percent, 1),
                "status_message": self.status_message,
                "current_region": self.current_region,
                "best_ncc": round(self.best_ncc, 4) if self.best_ncc is not None else None,
                "best_region": self.best_region,
                "elapsed_seconds": round(elapsed, 1),
                "eta_seconds": round(self.eta_seconds, 1) if self.eta_seconds is not None else None,
                "plan": self.plan,
                "vantage": self.vantage,
                "scan_params": dict(self.scan_params),
                "skipped": dict(self.skipped),
                "results": self.results,
                "confidence": self.confidence,
                "plot_url": self.plot_url,
                "error": self.error,
                "logs": list(self.logs),
                "version": self.version,
            }

    def request_cancel(self) -> None:
        self.cancel_event.set()
        with self.lock:
            proc = self.active_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass


_jobs_lock = threading.Lock()
_scan_jobs: dict[str, ScanJob] = {}


def _is_project_scanning(project_id: str) -> bool:
    with _jobs_lock:
        return any(
            j.project_id == project_id and j.status in ("queued", "running")
            for j in _scan_jobs.values()
        )


# Subprocess runners with cancellation support

def _run_cancellable_index(
    job: ScanJob,
    region: mo.SearchRegion,
    grid_step_m: float,
    out_npz: Path,
    max_slope_deg: float,
    polygon_file: Path | None,
    vantage: str = "any",
) -> tuple[int, str]:
    if job.cancel_event.is_set():
        return -1, "Cancelled"

    py_exe = mo.get_python_executable()
    cmd = [
        py_exe,
        "-u",
        str(mo.SCRIPT_INDEX),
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
        f"{mo.DEFAULT_MAX_DIST_KM:g}",
        "--max-slope",
        f"{max_slope_deg:g}",
        "--vantage",
        vantage,
        "--min-chunk-relief",
        f"{mo.DEFAULT_MIN_CHUNK_RELIEF_M:g}",
        "--cache-dir",
        str(mo.DEM_CACHE_DIR),
        "--max-cache-mb",
        f"{mo.DEFAULT_MAX_CACHE_MB:g}",
        "--output",
        str(out_npz),
    ]
    if polygon_file is not None and polygon_file.is_file():
        cmd.extend(["--polygon-file", str(polygon_file)])

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    job.update(status_message="Checking Copernicus 30m elevation tiles...")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )
    with job.lock:
        job.active_proc = proc

    stdout_lines: list[str] = []
    try:
        assert proc.stdout is not None and proc.stderr is not None
        for line in proc.stdout:
            if job.cancel_event.is_set():
                proc.terminate()
                break
            stdout_lines.append(line)
            s = line.strip()
            if s.startswith("Downloading:"):
                job.update(status_message="Downloading Copernicus 30m elevation tiles...")
            elif s.startswith("DEM loaded") or s.startswith("Computing"):
                job.update(status_message="Computing 360° horizon profiles on CPU...")
        if job.cancel_event.is_set():
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            return -1, "Cancelled"
        stderr_out = proc.stderr.read()
        ret = proc.wait()
        if ret != 0:
            return ret, stderr_out.strip() or "".join(stdout_lines).strip()
        return 0, "".join(stdout_lines)
    finally:
        with job.lock:
            if job.active_proc is proc:
                job.active_proc = None


def _run_cancellable_search(
    job: ScanJob,
    skyline_path: Path,
    index_path: Path,
    filters: mo.SearchFilters,
    photo_aspect: float,
    top_k: int,
    min_dist_km: float,
    rolls: str = "0",
    weights_path: Path | None = None,
    haze_path: Path | None = None,
    plot_path: Path | None = None,
) -> tuple[bool, str]:
    if job.cancel_event.is_set():
        return False, "Cancelled"

    py_exe = mo.get_python_executable()
    cmd = [
        py_exe,
        str(mo.SCRIPT_SEARCH),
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
        f"{mo.DEFAULT_DETREND_WEIGHT:g}",
        "--deriv-weight",
        f"{mo.DEFAULT_DERIV_WEIGHT:g}",
        "--aspect",
        f"{photo_aspect:.4f}",
    ]
    if weights_path is not None and weights_path.is_file():
        cmd.extend(["--weights", str(weights_path)])
    if haze_path is not None and haze_path.is_file():
        cmd.extend(["--haze", str(haze_path)])
    if plot_path is not None:
        cmd.extend(["--plot", str(plot_path)])

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    with job.lock:
        job.active_proc = proc

    try:
        while proc.poll() is None:
            if job.cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                return False, "Cancelled"
            time.sleep(0.08)
        out, err = proc.communicate()
        if proc.returncode != 0:
            return False, (err or out).strip()
        return True, out
    finally:
        with job.lock:
            if job.active_proc is proc:
                job.active_proc = None


def _format_match_for_web(m: dict) -> dict:
    lat = float(m["lat"])
    lon = float(m["lon"])
    azi = float(m["azi"])
    return {
        "rank": int(m.get("rank", 1)),
        "ncc": round(float(m["ncc"]), 4),
        "region": str(m["region"]),
        "lat": round(lat, 5),
        "lon": round(lon, 5),
        "elev": round(float(m["elev"]), 1),
        "azi": round(azi, 1),
        "fov": round(float(m["fov"]), 1),
        "roll": round(float(m.get("roll", 0.0)), 1),
        "peakfinder_url": m.get("url")
        or f"https://www.peakfinder.com/?lat={lat:.5f}&lng={lon:.5f}&azi={azi:.1f}&fov={float(m['fov']):g}",
        "google_maps_url": f"https://www.google.com/maps?q={lat:.5f},{lon:.5f}",
    }


def _estimate_plan(
    regions: list[mo.SearchRegion],
    num_fovs: int = 6,
    vantage: str = "any",
    lake_filter: str = "off",
) -> dict:
    all_chunks: list[mo.SearchRegion] = []
    for reg in regions:
        all_chunks.extend(mo.split_region_into_chunks(reg))
    coarse_step, est_coarse_pts, total_area_km2 = mo.choose_coarse_grid_step(
        all_chunks, vantage=vantage, lake_filter=lake_filter
    )
    total_est_s = mo.estimate_scan_seconds(
        len(all_chunks), est_coarse_pts, total_area_km2, num_fovs=num_fovs
    )

    warning: str | None = None
    warning_level: str | None = None
    if total_area_km2 > mo.LARGE_NOMINATIM_AREA_KM2:
        warning_level = "high"
        warning = (
            f"Large area ({total_area_km2:,.0f} km²). The first pass uses a {coarse_step:,.0f} m grid, "
            "which can miss narrow valley viewpoints — narrow the area if you can."
        )
    elif total_area_km2 > 60_000.0:
        warning_level = "medium"
        warning = (
            f"Large area ({total_area_km2:,.0f} km²) — scan time will be longer, "
            "especially on the first download of elevation tiles."
        )

    return {
        "num_regions": len(regions),
        "num_chunks": len(all_chunks),
        "total_area_km2": round(total_area_km2, 1),
        "coarse_step_m": int(round(coarse_step)),
        "est_coarse_points": int(est_coarse_pts),
        "est_seconds": int(round(total_est_s)),
        "est_duration_label": mo.format_duration(total_est_s),
        "warning": warning,
        "warning_level": warning_level,
    }


def _execute_web_scan(
    job: ScanJob,
    regions: list[mo.SearchRegion],
    filters: mo.SearchFilters,
    photo_aspect: float,
    cache_gb: float = 4.0,
) -> None:
    max_cache_mb = float(cache_gb) * 1024.0
    run_dir = job.run_dir
    skyline_path = run_dir / "skyline.npy"
    weights_path = run_dir / "skyline_weights.npy"
    haze_path = run_dir / "skyline_haze.npy"
    plot_path = run_dir / "debug_top1_match.png"
    tmp_obj = tempfile.TemporaryDirectory(prefix=".tmp_web_", dir=str(run_dir))
    tmp_dir = Path(tmp_obj.name)

    try:
        idx_mod = mo.get_index_module()
        search_mod = mo.get_search_module()
        n_azi_default = 720
        ridges_path = filters.ridges_path if filters.ridges_path is not None else (run_dir / "ridges.json")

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

        use_haze_3d = bool(filters.use_haze_3d)
        eff_trace_mode = filters.trace_mode
        if eff_trace_mode == "auto" and ridges_bundle is not None and ridges_bundle.get("trace_mode") == "manual":
            eff_trace_mode = "manual"

        haze_3d_meta = ridges_bundle.get("haze_3d", {}) if ridges_bundle is not None else {}
        raw_sub_layers = ridges_bundle.get("sub_layers", []) if ridges_bundle is not None else []
        sub_layers_active: list[dict] = []
        eff_sub_ridge_weight = 0.0
        if use_haze_3d and raw_sub_layers:
            has_manual_sub = any(L.get("source") == "manual" for L in raw_sub_layers) or eff_trace_mode == "manual"
            rec_enabled = bool(haze_3d_meta.get("recommended_enabled", True))
            if has_manual_sub or rec_enabled or use_haze_3d:
                sub_layers_active = raw_sub_layers
                if has_manual_sub:
                    eff_sub_ridge_weight = 0.14
                else:
                    max_sub_conf = max((float(L.get("confidence", 0.5)) for L in raw_sub_layers), default=0.5)
                    tot_cov = sum(float(L.get("coverage_pct", 20.0)) for L in raw_sub_layers) / 100.0
                    cov_scale = max(0.80, min(1.0, tot_cov / 0.25))
                    base_w = 0.070 if max_sub_conf >= 0.65 else 0.045
                    eff_sub_ridge_weight = round(base_w * cov_scale, 4)

        eff_sky_haze = sky_haze if use_haze_3d else None
        fovs_list = search_mod.parse_float_list(filters.fovs, "FOV", 1.1, 169.9)
        eff_max_dist_km, eff_min_relief = mo.resolve_telephoto_limits(fovs_list, filters.min_relief)
        coarse_rolls_list = search_mod.parse_float_list(mo.COARSE_ROLLS, "roll", -15.0, 15.0)
        fine_rolls_list = search_mod.parse_float_list(mo.FINE_ROLLS, "roll", -15.0, 15.0)

        sky_fin = skyline[np.isfinite(skyline)]
        sky_std = float(np.std(sky_fin)) if len(sky_fin) >= 8 else 0.05
        coarse_top_k = (
            mo.COARSE_TOP_CANDIDATES_LOW_RELIEF
            if sky_std < 0.022
            else mo.COARSE_TOP_CANDIDATES
        )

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
        if coarse_batch is None:
            conf = mo.compute_confidence_assessment([])
            job.update(
                status="completed",
                overall_percent=100.0,
                round_percent=100.0,
                eta_seconds=0.0,
                status_message="No azimuth bins fall within the selected azimuth range.",
                results=[],
                confidence=conf,
                finished_at=time.time(),
            )
            return

        all_chunks: list[mo.SearchRegion] = []
        for reg in regions:
            all_chunks.extend(mo.split_region_into_chunks(reg))
        coarse_step, est_coarse_pts, total_area_km2 = mo.choose_coarse_grid_step(
            all_chunks, vantage=filters.vantage, lake_filter=filters.lake_filter
        )
        plan = _estimate_plan(
            regions,
            num_fovs=len(fovs_list),
            vantage=filters.vantage,
            lake_filter=filters.lake_filter,
        )

        job.update(
            status="running",
            plan=plan,
            round=1,
            round_label="Pass 1/3 — Coarse",
            round_current=0,
            round_total=len(all_chunks),
            round_percent=0.0,
            overall_percent=2.0,
            status_message="Starting coarse pass...",
            eta_seconds=float(plan["est_seconds"]),
        )
        vantage_note = (
            f" | vantage={mo.VANTAGE_LABELS.get(filters.vantage, filters.vantage)}"
            if filters.vantage != "any"
            else ""
        )
        lake_note = (
            f" | lake={WEB_LAKE_LABELS.get(filters.lake_filter, filters.lake_filter)}"
            if filters.lake_filter != "off"
            else ""
        )
        job.add_log(
            f"Scan started: {len(regions)} region(s), {len(all_chunks)} chunk(s), "
            f"{total_area_km2:,.0f} km² @ {coarse_step:.0f}m coarse grid{vantage_note}{lake_note}."
        )

        region_poly_files: dict[str, Path] = {}
        for r_idx, reg in enumerate(regions):
            if reg.polygon_geojson is not None and reg.name not in region_poly_files:
                pf = tmp_dir / f"region_poly_{r_idx:02d}.geojson"
                pf.write_text(json.dumps(reg.polygon_geojson), encoding="utf-8")
                region_poly_files[reg.name] = pf

        # Pass 1/3: Coarse scan with disk cache in dem_cache/
        coarse_pool: list[dict] = []
        chunk_top_k = min(
            coarse_top_k,
            max(40, math.ceil(coarse_top_k / max(1, len(all_chunks))) + 35),
        )
        r1_start = time.time()
        cache_hits = 0

        for i, chunk in enumerate(all_chunks):
            if job.cancel_event.is_set():
                job.update(status="cancelled", status_message="Scan cancelled by user.", finished_at=time.time())
                job.add_log("Scan cancelled during Round 1.")
                return

            job.update(
                current_region=chunk.name,
                round_current=i,
                round_percent=(100.0 * i / max(1, len(all_chunks))),
                overall_percent=2.0 + 43.0 * (i / max(1, len(all_chunks))),
            )

            try:
                rc, npz_path, hit = idx_mod.build_or_load_coarse_index(
                    chunk.lat_min,
                    chunk.lat_max,
                    chunk.lon_min,
                    chunk.lon_max,
                    coarse_step,
                    mo.DEM_CACHE_DIR,
                    max_dist_km=eff_max_dist_km,
                    azi_steps=n_azi_default,
                    max_slope_deg=0.0,
                    vantage=filters.vantage,
                    lake_filter=filters.lake_filter,
                    min_chunk_relief_m=mo.DEFAULT_MIN_CHUNK_RELIEF_M,
                    min_relief_deg=eff_min_relief,
                    max_cache_mb=max_cache_mb,
                    polygon_file=region_poly_files.get(chunk.name),
                    on_status=lambda msg: job.update(status_message=msg),
                )
            except Exception:
                rc, npz_path, hit = 1, None, False

            if job.cancel_event.is_set():
                job.update(status="cancelled", status_message="Scan cancelled by user.", finished_at=time.time())
                job.add_log("Scan cancelled during Round 1.")
                return

            if rc == mo.EXIT_OPEN_OCEAN:
                job.skipped["ocean"] += 1
            elif rc == mo.EXIT_FLAT_TERRAIN:
                job.skipped["flat"] += 1
            elif rc == mo.EXIT_OUTSIDE_POLYGON:
                job.skipped["polygon"] += 1
            elif rc == mo.EXIT_VANTAGE_EMPTY:
                job.skipped["vantage"] += 1
            elif rc == mo.EXIT_LAKE_EMPTY:
                job.skipped["lake"] += 1
            elif rc != 0 or npz_path is None or not npz_path.is_file():
                job.skipped["failed"] += 1
            else:
                if hit:
                    cache_hits += 1
                job.update(status_message="Matching photo skyline against terrain...")
                try:
                    raw_hits, _ = search_mod.search_index_file(
                        npz_path,
                        batch=coarse_batch,
                        top_k=chunk_top_k,
                        min_dist_km=mo.COARSE_MIN_DIST_KM,
                        min_relief=eff_min_relief,
                        detrend_weight=mo.DEFAULT_DETREND_WEIGHT,
                        deriv_weight=mo.DEFAULT_DERIV_WEIGHT,
                        use_haze=use_haze_3d,
                    )
                    hits = [mo.format_search_hit(m, chunk.name, npz_path) for m in raw_hits]
                    coarse_pool.extend(hits)
                    if hits:
                        top_h = max(hits, key=lambda h: h["ncc"])
                        if job.best_ncc is None or top_h["ncc"] > job.best_ncc:
                            job.update(best_ncc=top_h["ncc"], best_region=top_h["region"])
                except Exception:
                    job.skipped["failed"] += 1

            done = i + 1
            elapsed_r1 = max(0.2, time.time() - r1_start)
            rem_r1 = (elapsed_r1 / done) * (len(all_chunks) - done)
            est_tail = min(mo.COARSE_TOP_CANDIDATES, max(5, len(coarse_pool))) * 0.25 + 4.0
            job.update(
                round_current=done,
                round_percent=100.0 * done / max(1, len(all_chunks)),
                overall_percent=2.0 + 43.0 * (done / max(1, len(all_chunks))),
                eta_seconds=rem_r1 + est_tail,
            )

        region_names_ordered = [r.name for r in regions]
        top_coarse = mo.select_balanced_coarse_candidates(
            coarse_pool,
            region_names_ordered,
            top_k=coarse_top_k,
            min_dist_km=mo.COARSE_MIN_DIST_KM,
        )

        if not top_coarse:
            conf = mo.compute_confidence_assessment([])
            job.update(
                status="completed",
                overall_percent=100.0,
                round_percent=100.0,
                eta_seconds=0.0,
                status_message="No terrain matches found above the minimum relief threshold.",
                results=[],
                confidence=conf,
                finished_at=time.time(),
            )
            job.add_log("Round 1 finished with 0 qualifying candidates.")
            return

        cache_note = f", {cache_hits}/{len(all_chunks)} cached" if cache_hits > 0 else ""
        job.add_log(
            f"Round 1 complete: shortlisted {len(top_coarse)} candidate(s) "
            f"(best coarse NCC {top_coarse[0]['ncc']:.4f}{cache_note})."
        )

        # Pass 2/3: Medium pass (250m) using spatial DEM clusters with local +-1 deg FOV polish
        fine_pool: list[dict] = []
        half_fine_m = (mo.FINE_BOX_KM * 1000.0) * 0.5
        max_dist_m = eff_max_dist_km * 1000.0
        r2_start = time.time()
        r2_best: float | None = None

        r1_winner_fovs = [float(c["fov"]) for c in top_coarse[:60]]
        fine_fovs_list = mo.expand_local_fov_polish(fovs_list, r1_winner_fovs, include_base=True, max_added=8)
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
            conf = mo.compute_confidence_assessment([])
            job.update(
                status="completed",
                overall_percent=100.0,
                round_percent=100.0,
                eta_seconds=0.0,
                status_message="No azimuth bins fall within the selected azimuth range.",
                results=[],
                confidence=conf,
                finished_at=time.time(),
            )
            return

        job.update(
            round=2,
            round_label=f"Pass 2/3 — Medium ({int(mo.FINE_GRID_STEP_M)}m)",
            round_current=0,
            round_total=len(top_coarse),
            round_percent=0.0,
            overall_percent=46.0,
            status_message=f"Refining {len(top_coarse)} candidates on 250m grid...",
        )

        r2_done = 0
        for (c_lat_min, c_lat_max, c_lon_min, c_lon_max), members in mo.cluster_candidates_spatially(
            top_coarse, half_fine_m
        ):
            if job.cancel_event.is_set():
                job.update(status="cancelled", status_message="Scan cancelled by user.", finished_at=time.time())
                job.add_log("Scan cancelled during Round 2.")
                return

            lat_extreme = max(abs(c_lat_min), abs(c_lat_max))
            cos_extreme = max(0.1, math.cos(math.radians(lat_extreme)))
            buf_lat = (max_dist_m / mo.METERS_PER_DEG_LAT) + 0.01
            buf_lon = (max_dist_m / (mo.METERS_PER_DEG_LAT * cos_extreme)) + 0.01
            job.update(status_message="Loading DEM mosaic for 250m refinement...")
            try:
                dem, d_lat_min, d_lat_max, d_lon_min, d_lon_max = idx_mod.load_dem_mosaic(
                    max(-89.99, c_lat_min - buf_lat),
                    min(89.99, c_lat_max + buf_lat),
                    max(-179.99, c_lon_min - buf_lon),
                    min(179.99, c_lon_max + buf_lon),
                    mo.DEM_CACHE_DIR,
                    max_cache_mb=max_cache_mb,
                )
            except Exception:
                r2_done += len(members)
                continue

            b16_max, b64_max, global_dem_max = idx_mod.build_dem_max_pyramid_numba(dem)

            for _, cand, fine_box in members:
                if job.cancel_event.is_set():
                    del dem, b16_max, b64_max
                    job.update(status="cancelled", status_message="Scan cancelled by user.", finished_at=time.time())
                    job.add_log("Scan cancelled during Round 2.")
                    return

                job.update(
                    current_region=cand["region"],
                    round_current=r2_done,
                    round_percent=100.0 * r2_done / max(1, len(top_coarse)),
                    overall_percent=46.0 + 39.0 * (r2_done / max(1, len(top_coarse))),
                    status_message="Matching 250m grid (roll -3°..+3°)...",
                )
                rc, payload = idx_mod.compute_index_from_dem(
                    dem,
                    b16_max,
                    b64_max,
                    global_dem_max,
                    d_lat_min,
                    d_lat_max,
                    d_lon_min,
                    d_lon_max,
                    fine_box.lat_min,
                    fine_box.lat_max,
                    fine_box.lon_min,
                    fine_box.lon_max,
                    mo.FINE_GRID_STEP_M,
                    max_dist_km=eff_max_dist_km,
                    azi_steps=n_azi_default,
                    max_slope_deg=mo.DEFAULT_MAX_SLOPE_DEG,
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
                        batch=fine_batch,
                        top_k=mo.FINAL_TOP_K,
                        min_dist_km=mo.FINAL_MIN_DIST_KM,
                        min_relief=eff_min_relief,
                        detrend_weight=mo.DEFAULT_DETREND_WEIGHT,
                        deriv_weight=mo.DEFAULT_DERIV_WEIGHT,
                        use_haze=use_haze_3d,
                        sub_elevs=payload.get("sub_elevs"),
                        sub_dists=payload.get("sub_dists"),
                        sub_ridge_weight=eff_sub_ridge_weight,
                    )
                    hits = [mo.format_search_hit(m, cand["region"]) for m in raw_hits]
                    fine_pool.extend(hits)
                    if hits:
                        top_h = max(hits, key=lambda h: h["ncc"])
                        if r2_best is None or top_h["ncc"] > r2_best:
                            r2_best = top_h["ncc"]
                            if job.best_ncc is None or r2_best >= job.best_ncc:
                                job.update(best_ncc=r2_best, best_region=top_h["region"])

                r2_done += 1
                elapsed_r2 = max(0.2, time.time() - r2_start)
                rem_r2 = (elapsed_r2 / r2_done) * (len(top_coarse) - r2_done)
                job.update(
                    round_current=r2_done,
                    round_percent=100.0 * r2_done / max(1, len(top_coarse)),
                    overall_percent=46.0 + 39.0 * (r2_done / max(1, len(top_coarse))),
                    eta_seconds=rem_r2 + 2.5,
                )

            del dem, b16_max, b64_max

        top5_r2 = mo.nms_top_matches(fine_pool, top_k=mo.FINAL_TOP_K, min_dist_km=mo.FINAL_MIN_DIST_KM)
        if not top5_r2:
            top5_r2 = mo.nms_top_matches(top_coarse, top_k=mo.FINAL_TOP_K, min_dist_km=mo.FINAL_MIN_DIST_KM)

        job.add_log(
            f"Round 2 complete: narrowed to Top {len(top5_r2)} "
            f"(best 250m NCC {top5_r2[0]['ncc']:.4f})."
        )

        # Pass 3/3: Fine pass (50m) with local +-1 deg FOV polish
        polish_pool: list[dict] = []
        half_polish_m = (mo.POLISH_BOX_KM * 1000.0) * 0.5
        r3_start = time.time()

        r2_winner_fovs = [float(c["fov"]) for c in top5_r2]
        polish_fovs_list = mo.expand_local_fov_polish(fine_fovs_list, r2_winner_fovs, include_base=True, max_added=6)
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

        job.update(
            round=3,
            round_label=f"Pass 3/3 — Fine ({int(mo.POLISH_GRID_STEP_M)}m)",
            round_current=0,
            round_total=len(top5_r2),
            round_percent=0.0,
            overall_percent=86.0,
            status_message=f"Refining Top {len(top5_r2)} locations on 50m grid...",
        )

        r3_done = 0
        for (c_lat_min, c_lat_max, c_lon_min, c_lon_max), members in mo.cluster_candidates_spatially(
            top5_r2, half_polish_m
        ):
            if job.cancel_event.is_set():
                job.update(status="cancelled", status_message="Scan cancelled by user.", finished_at=time.time())
                job.add_log("Scan cancelled during Round 3.")
                return

            lat_extreme = max(abs(c_lat_min), abs(c_lat_max))
            cos_extreme = max(0.1, math.cos(math.radians(lat_extreme)))
            buf_lat = (max_dist_m / mo.METERS_PER_DEG_LAT) + 0.01
            buf_lon = (max_dist_m / (mo.METERS_PER_DEG_LAT * cos_extreme)) + 0.01
            try:
                dem, d_lat_min, d_lat_max, d_lon_min, d_lon_max = idx_mod.load_dem_mosaic(
                    max(-89.99, c_lat_min - buf_lat),
                    min(89.99, c_lat_max + buf_lat),
                    max(-179.99, c_lon_min - buf_lon),
                    min(179.99, c_lon_max + buf_lon),
                    mo.DEM_CACHE_DIR,
                    max_cache_mb=max_cache_mb,
                )
            except Exception:
                for _, cand, _ in members:
                    polish_pool.append(cand)
                    r3_done += 1
                continue

            b16_max, b64_max, global_dem_max = idx_mod.build_dem_max_pyramid_numba(dem)

            for _, cand, polish_box in members:
                if job.cancel_event.is_set():
                    del dem, b16_max, b64_max
                    job.update(status="cancelled", status_message="Scan cancelled by user.", finished_at=time.time())
                    job.add_log("Scan cancelled during Round 3.")
                    return

                job.update(
                    current_region=cand["region"],
                    round_current=r3_done,
                    round_percent=100.0 * r3_done / max(1, len(top5_r2)),
                    overall_percent=86.0 + 11.0 * (r3_done / max(1, len(top5_r2))),
                    status_message="Matching 50m grid...",
                )
                rc, payload = idx_mod.compute_index_from_dem(
                    dem,
                    b16_max,
                    b64_max,
                    global_dem_max,
                    d_lat_min,
                    d_lat_max,
                    d_lon_min,
                    d_lon_max,
                    polish_box.lat_min,
                    polish_box.lat_max,
                    polish_box.lon_min,
                    polish_box.lon_max,
                    mo.POLISH_GRID_STEP_M,
                    max_dist_km=eff_max_dist_km,
                    azi_steps=n_azi_default,
                    max_slope_deg=mo.DEFAULT_MAX_SLOPE_DEG,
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
                        batch=polish_batch,
                        top_k=3,
                        min_dist_km=0.2,
                        min_relief=eff_min_relief,
                        detrend_weight=mo.DEFAULT_DETREND_WEIGHT,
                        deriv_weight=mo.DEFAULT_DERIV_WEIGHT,
                        use_haze=use_haze_3d,
                        sub_elevs=payload.get("sub_elevs"),
                        sub_dists=payload.get("sub_dists"),
                        sub_ridge_weight=eff_sub_ridge_weight,
                    )
                    if raw_hits:
                        hits = [
                            mo.format_search_hit(
                                m,
                                cand["region"],
                                horizon_row=payload["horizons"][m["grid_idx"]].astype(np.float32),
                            )
                            for m in raw_hits
                        ]
                        polish_pool.extend(hits)
                        top_h = max(hits, key=lambda h: h["ncc"])
                        if job.best_ncc is None or top_h["ncc"] > job.best_ncc:
                            job.update(best_ncc=top_h["ncc"], best_region=top_h["region"])
                    else:
                        polish_pool.append(cand)
                else:
                    polish_pool.append(cand)

                r3_done += 1
                elapsed_r3 = max(0.2, time.time() - r3_start)
                rem_r3 = (elapsed_r3 / r3_done) * (len(top5_r2) - r3_done)
                job.update(
                    round_current=r3_done,
                    round_percent=100.0 * r3_done / max(1, len(top5_r2)),
                    overall_percent=86.0 + 11.0 * (r3_done / max(1, len(top5_r2))),
                    eta_seconds=rem_r3 + 0.5,
                )

            del dem, b16_max, b64_max

        final_top = mo.nms_top_matches(polish_pool, top_k=mo.FINAL_TOP_K, min_dist_km=mo.FINAL_MIN_DIST_KM)
        if not final_top:
            final_top = top5_r2

        confidence = mo.compute_confidence_assessment(
            final_top,
            candidate_pool=fine_pool + polish_pool,
            trace_mode=eff_trace_mode,
            multi_layer=(eff_sub_ridge_weight > 0.0 and len(sub_layers_active) > 0),
        )

        plot_url: str | None = None
        if final_top:
            top1 = final_top[0]
            h_row = top1.get("horizon_row")
            if h_row is not None:
                job.update(
                    overall_percent=98.0,
                    status_message="Rendering Top-1 match plot...",
                    eta_seconds=0.5,
                )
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
                _run_cancellable_search(
                    job,
                    skyline_path,
                    top1["index_path"],
                    filters,
                    photo_aspect=photo_aspect,
                    top_k=1,
                    min_dist_km=0.2,
                    rolls=mo.FINE_ROLLS,
                    weights_path=weights_path,
                    haze_path=haze_path,
                    plot_path=plot_path,
                )
            if plot_path.is_file():
                plot_url = f"/api/projects/{job.project_id}/files/debug_top1_match.png?t={int(time.time() * 1000)}"

        web_results = [_format_match_for_web(m) for m in final_top]
        if web_results:
            job.update(best_ncc=web_results[0]["ncc"], best_region=web_results[0]["region"])

        job.update(
            status="completed",
            overall_percent=100.0,
            round_percent=100.0,
            eta_seconds=0.0,
            status_message="Scan complete.",
            results=web_results,
            confidence=confidence,
            plot_url=plot_url,
            finished_at=time.time(),
        )
        job.add_log(
            f"Finished: Top #1 NCC {web_results[0]['ncc']:.4f} ({web_results[0]['region']})"
            if web_results
            else "Finished with 0 matches."
        )
    except Exception as exc:
        job.update(
            status="failed",
            error=str(exc),
            status_message=f"Scan failed: {exc}",
            finished_at=time.time(),
        )
        job.add_log(f"Error: {exc}")
    finally:
        try:
            tmp_obj.cleanup()
        except OSError:
            pass


# Request schemas

class ManualSkylineRequest(BaseModel):
    segments: list[list[list[float]]] = Field(
        ..., description="List of ridge segments, each a list of [x, y] pixel coordinates."
    )
    snap: bool = Field(default=False, description="Enable ±8px local vertical edge snap.")


class RidgeLayerInput(BaseModel):
    index: int = Field(..., ge=0, le=4)
    y_norm: list[float | None]
    source: str = "manual"
    visible: bool = True
    color_hex: str | None = None
    label: str | None = None


class SaveRidgesRequest(BaseModel):
    layers: list[RidgeLayerInput]
    trace_mode: str = "manual"
    haze_3d_enabled: bool | None = None


class AutoSkylineRequest(BaseModel):
    method: str = "hybrid"
    channel: str = "auto"
    blur: int = 5
    threshold: float | None = None
    edge_weight: float = 0.42
    smoothness: float = 0.35


class RegionPayload(BaseModel):
    name: str
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    subtitle: str = ""
    polygon_geojson: dict | None = None


class AreaEstimateRequest(BaseModel):
    regions: list[RegionPayload]
    num_fovs: int | None = None
    vantage: str = "any"
    lake_filter: str = "off"


class StartScanRequest(BaseModel):
    project_id: str
    regions: list[RegionPayload]
    fovs: str | None = None
    azi_min: float = 0.0
    azi_max: float = 360.0
    min_relief: float = mo.DEFAULT_MIN_RELIEF_DEG
    vantage: str = "any"
    lake_filter: str = "off"
    cache_gb: float | None = None
    haze_3d_enabled: bool = True
    trace_mode: str | None = None


# FastAPI app & routes

app = FastAPI(
    title="Mountain OSINT Skyline Matcher",
    description="Classical CV & Copernicus DEM 30m Geolocation Web UI (No AI)",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health_check() -> dict:
    cache_count, cache_mb = mo._dir_size_mb(mo.DEM_CACHE_DIR)
    return {
        "status": "ok",
        "dem_cache_files": cache_count,
        "dem_cache_mb": round(cache_mb, 1),
        "dem_cache_max_gb": mo.DEM_CACHE_MAX_GB,
    }


# ---- Step 1: Upload & Skyline Extraction ----

@app.post("/api/projects/upload")
async def upload_photo(file: UploadFile = File(...)) -> JSONResponse:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Photo exceeds the 40 MB upload limit.")

    orig_name = file.filename or "clipboard_photo.png"
    ext = Path(orig_name).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTS:
        ct = (file.content_type or "").lower()
        if "jpeg" in ct or "jpg" in ct:
            ext = ".jpg"
        elif "webp" in ct:
            ext = ".webp"
        elif "avif" in ct:
            ext = ".avif"
        else:
            ext = ".png"

    stem_fake_path = Path(Path(orig_name).stem + ext)
    run_dir = mo.create_run_dir(stem_fake_path)
    project_id = run_dir.name
    photo_filename = f"input_photo{ext}"
    photo_path = run_dir / photo_filename
    photo_path.write_bytes(raw_bytes)

    detected_fmt = exif_utils.detect_image_format(photo_path)
    detected_ext = _FORMAT_TO_EXT.get(detected_fmt or "")
    if detected_ext and detected_ext != ext:
        new_filename = f"input_photo{detected_ext}"
        new_path = run_dir / new_filename
        photo_path.rename(new_path)
        photo_filename = new_filename
        photo_path = new_path

    img = exif_utils.load_image_bgr(photo_path)
    if img is None:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise HTTPException(
            status_code=400,
            detail="Could not decode image. Please upload a valid JPG, PNG, WebP, AVIF, or TIFF photo.",
        )

    h, w = img.shape[:2]
    aspect_ratio = w / float(max(1, h))
    orientation = "landscape" if w >= h else "portrait"

    browser_photo_filename = photo_filename
    if Path(photo_filename).suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        browser_photo_filename = "input_photo.preview.jpg"
        cv2.imwrite(str(run_dir / browser_photo_filename), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    skyline_out = run_dir / "skyline.npy"
    weights_out = run_dir / "skyline_weights.npy"
    haze_out = run_dir / "skyline_haze.npy"
    ridges_out = run_dir / "ridges.json"
    debug_out = run_dir / "debug_skyline.png"

    py_exe = mo.get_python_executable()
    cmd = [
        py_exe,
        str(mo.SCRIPT_SKYLINE),
        str(photo_path),
        "--method",
        "hybrid",
        "--channel",
        "auto",
        "--blur",
        "5",
        "--edge-weight",
        "0.42",
        "--smoothness",
        "0.35",
        "--output",
        str(skyline_out),
        "--weights-output",
        str(weights_out),
        "--haze-output",
        str(haze_out),
        "--ridges-output",
        str(ridges_out),
        "--debug",
        str(debug_out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not skyline_out.is_file() or not debug_out.is_file():
        err_msg = (proc.stderr or proc.stdout).strip() or "Skyline extraction failed."
        shutil.rmtree(run_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=err_msg)

    _backup_auto_ridges(run_dir)
    ridges_payload = _load_editor_ridges_payload(run_dir)
    haze_3d_report = ridges_payload.get("haze_3d") or {}

    exif_report = exif_utils.inspect_photo_exif(
        photo_path,
        img_bgr=img,
        width=w,
        height=h,
        catalog=mo.load_mountain_catalog(),
    )
    fov_sig = exif_report["actionable"]["fov"]
    exif_info = fov_sig if (fov_sig and fov_sig.get("default_enabled")) else None
    orientation_default_fovs = mo.default_fovs_for_aspect(aspect_ratio)
    default_fovs = fov_sig["fovs_str"] if exif_info else orientation_default_fovs
    skyline_stats = _compute_skyline_stats(run_dir)
    stamp = int(time.time() * 1000)

    meta = {
        "project_id": project_id,
        "original_filename": orig_name,
        "photo_filename": photo_filename,
        "width": w,
        "height": h,
        "aspect_ratio": round(aspect_ratio, 5),
        "orientation": orientation,
        "exif": exif_info,
        "exif_report": exif_report,
        "orientation_default_fovs": orientation_default_fovs,
        "default_fovs": default_fovs,
        "mode": "auto",
        "trace_mode": "auto",
        "haze_3d": haze_3d_report,
        "haze_3d_enabled": bool(haze_3d_report.get("recommended_enabled", True)),
        "active_layers": len(ridges_payload.get("layers", [])),
        "created_at": time.time(),
    }
    _save_project_meta(run_dir, meta)

    return JSONResponse(
        {
            **meta,
            "run_rel": mo.format_run_rel(run_dir),
            "skyline_stats": skyline_stats,
            "ridges": ridges_payload,
            "ridge_layer_colors": ridges_payload["layer_colors"],
            "photo_url": f"/api/projects/{project_id}/files/{browser_photo_filename}?t={stamp}",
            "debug_skyline_url": f"/api/projects/{project_id}/files/debug_skyline.png?t={stamp}",
        }
    )


@app.post("/api/projects/{project_id}/skyline/auto")
def rerun_auto_skyline(project_id: str, req: AutoSkylineRequest) -> dict:
    run_dir = _safe_project_dir(project_id)
    meta = _load_project_meta(run_dir)
    photo_path = _find_input_photo(run_dir, meta)
    if photo_path is None:
        raise HTTPException(status_code=404, detail="Original input photo not found in project.")

    if req.method not in {"hybrid", "threshold", "edge"}:
        raise HTTPException(status_code=400, detail="Invalid method.")
    if req.channel not in {"auto", "blue", "gray", "lab_l"}:
        raise HTTPException(status_code=400, detail="Invalid channel.")

    skyline_out = run_dir / "skyline.npy"
    weights_out = run_dir / "skyline_weights.npy"
    haze_out = run_dir / "skyline_haze.npy"
    debug_out = run_dir / "debug_skyline.png"

    py_exe = mo.get_python_executable()
    cmd = [
        py_exe,
        str(mo.SCRIPT_SKYLINE),
        str(photo_path),
        "--method",
        req.method,
        "--channel",
        req.channel,
        "--blur",
        str(max(1, min(99, req.blur))),
        "--edge-weight",
        f"{max(0.0, min(1.0, req.edge_weight)):g}",
        "--smoothness",
        f"{max(0.0, min(5.0, req.smoothness)):g}",
        "--output",
        str(skyline_out),
        "--weights-output",
        str(weights_out),
        "--haze-output",
        str(haze_out),
        "--debug",
        str(debug_out),
    ]
    if req.threshold is not None:
        cmd.extend(["--threshold", f"{max(0.0, min(255.0, req.threshold)):g}"])

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise HTTPException(status_code=500, detail=(proc.stderr or proc.stdout).strip())

    meta["mode"] = "auto"
    meta["trace_mode"] = "auto"
    _backup_auto_ridges(run_dir)
    ridges_payload = _load_editor_ridges_payload(run_dir)
    meta["haze_3d"] = ridges_payload.get("haze_3d") or {}
    meta["active_layers"] = len(ridges_payload.get("layers", []))
    _save_project_meta(run_dir, meta)
    stamp = int(time.time() * 1000)
    return {
        "project_id": project_id,
        "mode": "auto",
        "trace_mode": "auto",
        "haze_3d": meta["haze_3d"],
        "ridges": ridges_payload,
        "skyline_stats": _compute_skyline_stats(run_dir),
        "debug_skyline_url": f"/api/projects/{project_id}/files/debug_skyline.png?t={stamp}",
    }


@app.post("/api/projects/{project_id}/skyline/reset-auto")
def reset_skyline_to_auto(project_id: str) -> dict:
    run_dir = _safe_project_dir(project_id)
    meta = _load_project_meta(run_dir)
    auto_ridges = run_dir / "auto_ridges.json"

    if auto_ridges.is_file():
        for name in ("ridges.json", "ridges.npz", "skyline.npy", "skyline_weights.npy", "skyline_haze.npy", "debug_skyline.png"):
            src = run_dir / f"auto_{name}"
            if src.is_file():
                shutil.copy2(src, run_dir / name)
    else:
        return rerun_auto_skyline(project_id, AutoSkylineRequest())

    ridges_payload = _load_editor_ridges_payload(run_dir)
    haze_3d = ridges_payload.get("haze_3d") or {}
    meta["mode"] = "auto"
    meta["trace_mode"] = "auto"
    meta["haze_3d"] = haze_3d
    meta["haze_3d_enabled"] = bool(haze_3d.get("recommended_enabled", True))
    meta["active_layers"] = len(ridges_payload.get("layers", []))
    _save_project_meta(run_dir, meta)
    stamp = int(time.time() * 1000)
    return {
        "project_id": project_id,
        "mode": "auto",
        "trace_mode": "auto",
        "haze_3d": haze_3d,
        "ridges": ridges_payload,
        "active_layers": meta["active_layers"],
        "skyline_stats": _compute_skyline_stats(run_dir),
        "debug_skyline_url": f"/api/projects/{project_id}/files/debug_skyline.png?t={stamp}",
    }


@app.post("/api/projects/{project_id}/skyline/ridges")
def save_multi_layer_ridges(project_id: str, req: SaveRidgesRequest) -> dict:
    run_dir = _safe_project_dir(project_id)
    meta = _load_project_meta(run_dir)
    photo_path = _find_input_photo(run_dir, meta)
    if photo_path is None:
        raise HTTPException(status_code=404, detail="Original input photo not found in project.")

    img = exif_utils.load_image_bgr(photo_path)
    if img is None:
        raise HTTPException(status_code=500, detail="Could not read input photo.")
    h, w = img.shape[:2]

    trace_mode = "manual" if (req.trace_mode or "").strip().lower() == "manual" else "auto"
    main_layer_in = next((layer for layer in req.layers if layer.index == 0), None)
    if main_layer_in is None:
        raise HTTPException(status_code=400, detail="Main horizon layer (index 0) is required.")

    sky_mod = get_skyline_module()
    main_y_norm = _upsample_y_norm(main_layer_in.y_norm, w)
    valid_main = int(np.sum(np.isfinite(main_y_norm)))
    if valid_main < max(10, int(w * 0.02)):
        raise HTTPException(
            status_code=400,
            detail="The main horizon line needs at least 2% coverage across the photo.",
        )

    y_orig = np.where(np.isfinite(main_y_norm), (1.0 - main_y_norm) * float(h), np.nan).astype(np.float32)
    skyline_weights = sky_mod.compute_skyline_weights(img, y_orig)
    skyline_haze, _ = sky_mod.compute_skyline_haze(img, y_orig)

    sub_layers: list[dict] = []
    seen_sub_indices: set[int] = set()
    for layer_in in req.layers:
        if layer_in.index == 0 or layer_in.index in seen_sub_indices:
            continue
        seen_sub_indices.add(layer_in.index)
        if not layer_in.visible:
            continue
        sub_y_norm = _upsample_y_norm(layer_in.y_norm, w)
        fin_sub = np.isfinite(sub_y_norm)
        valid_sub = int(np.sum(fin_sub))
        if valid_sub < max(10, int(w * 0.015)):
            continue
        sub_y_orig = np.where(fin_sub, (1.0 - sub_y_norm) * float(h), np.nan).astype(np.float32)
        sub_haze_arr, _ = sky_mod.compute_skyline_haze(img, sub_y_orig)
        hz_fin = sub_haze_arr[np.isfinite(sub_haze_arr)]
        spec_idx = min(max(1, layer_in.index), len(sky_mod.RIDGE_LAYER_COLORS) - 1)
        col_spec = sky_mod.RIDGE_LAYER_COLORS[spec_idx]
        src_tag = "manual" if (layer_in.source == "manual" or trace_mode == "manual") else "auto"
        sub_layers.append(
            {
                "index": len(sub_layers) + 1,
                "label": layer_in.label or col_spec["label"],
                "color_hex": layer_in.color_hex or col_spec["hex"],
                "source": src_tag,
                "y_norm": sub_y_norm,
                "y_orig": sub_y_orig,
                "coverage_pct": round(float(np.mean(fin_sub)) * 100.0, 1),
                "haze_mean": round(float(np.mean(hz_fin)), 4) if len(hz_fin) > 0 else 0.0,
                "confidence": 0.90 if src_tag == "manual" else 0.65,
            }
        )
        if len(sub_layers) >= len(sky_mod.RIDGE_LAYER_COLORS) - 1:
            break

    existing_haze_3d = dict(meta.get("haze_3d") or {})
    if not existing_haze_3d:
        for cand_name in ("auto_ridges.json", "ridges.json"):
            cand_path = run_dir / cand_name
            if cand_path.is_file():
                try:
                    existing_haze_3d = dict(json.loads(cand_path.read_text(encoding="utf-8")).get("haze_3d") or {})
                    break
                except Exception:
                    pass
    metrics = dict(existing_haze_3d.get("metrics") or {})
    metrics["n_sub_layers"] = len(sub_layers)
    metrics["sub_layer_coverages"] = [L["coverage_pct"] for L in sub_layers]
    existing_haze_3d["metrics"] = metrics

    np.save(str(run_dir / "skyline.npy"), main_y_norm)
    np.save(str(run_dir / "skyline_weights.npy"), skyline_weights)
    np.save(str(run_dir / "skyline_haze.npy"), skyline_haze)
    sky_mod.save_ridges_bundle(
        run_dir / "ridges.json",
        (h, w),
        main_y_norm,
        skyline_weights,
        skyline_haze,
        sub_layers,
        existing_haze_3d,
        trace_mode=trace_mode,
    )
    debug_img = sky_mod.draw_debug_image(img, y_orig, sub_layers=sub_layers)
    if not cv2.imwrite(str(run_dir / "debug_skyline.png"), debug_img):
        raise HTTPException(status_code=500, detail="Could not save the updated skyline preview.")

    meta["mode"] = trace_mode
    meta["trace_mode"] = trace_mode
    meta["active_layers"] = 1 + len(sub_layers)
    if req.haze_3d_enabled is not None:
        meta["haze_3d_enabled"] = bool(req.haze_3d_enabled)
    _save_project_meta(run_dir, meta)

    ridges_payload = _load_editor_ridges_payload(run_dir)
    stamp = int(time.time() * 1000)
    return {
        "project_id": project_id,
        "mode": trace_mode,
        "trace_mode": trace_mode,
        "active_layers": meta["active_layers"],
        "haze_3d": existing_haze_3d,
        "ridges": ridges_payload,
        "skyline_stats": _compute_skyline_stats(run_dir),
        "debug_skyline_url": f"/api/projects/{project_id}/files/debug_skyline.png?t={stamp}",
    }


@app.post("/api/projects/{project_id}/skyline/manual")
def save_manual_skyline(project_id: str, req: ManualSkylineRequest) -> dict:
    run_dir = _safe_project_dir(project_id)
    meta = _load_project_meta(run_dir)
    photo_path = _find_input_photo(run_dir, meta)
    if photo_path is None:
        raise HTTPException(status_code=404, detail="Original input photo not found in project.")

    img = exif_utils.load_image_bgr(photo_path)
    if img is None:
        raise HTTPException(status_code=500, detail="Could not read input photo.")
    h, w = img.shape[:2]

    segments: list[list[tuple[float, float]]] = []
    for seg in req.segments:
        pts: list[tuple[float, float]] = []
        for pt in seg:
            if len(pt) >= 2:
                pts.append((float(pt[0]), float(pt[1])))
        if len(pts) >= 2:
            segments.append(pts)

    if not segments:
        raise HTTPException(
            status_code=400,
            detail="Place at least 2 points in a ridge segment before saving.",
        )

    sky_mod = get_skyline_module()
    edge_map = None
    snap_radius = 8 if req.snap else 0
    if snap_radius > 0:
        blurred = cv2.GaussianBlur(img, (5, 5), 0)
        dehazed = sky_mod.apply_mild_dehaze(blurred)
        sky_feat = sky_mod.compute_sky_channel(dehazed, "auto")
        edge_map = sky_mod.compute_edge_map(blurred, sky_feat, dehazed_bgr=dehazed)

    res = sky_mod.interpolate_main_segments(
        segments, w, h, snap_radius=snap_radius, edge_map=edge_map
    )
    if res is None:
        raise HTTPException(
            status_code=400,
            detail="Need at least 2 horizontally distinct points in a ridge segment.",
        )

    y_orig, skyline_norm = res
    skyline_weights = sky_mod.compute_skyline_weights(img, y_orig)
    skyline_haze, _ = sky_mod.compute_skyline_haze(img, y_orig)
    debug_img = sky_mod.draw_debug_image(img, y_orig)

    np.save(str(run_dir / "skyline.npy"), skyline_norm)
    np.save(str(run_dir / "skyline_weights.npy"), skyline_weights)
    np.save(str(run_dir / "skyline_haze.npy"), skyline_haze)
    sky_mod.save_ridges_bundle(
        run_dir / "ridges.json",
        (h, w),
        skyline_norm,
        skyline_weights,
        skyline_haze,
        [],
        dict(meta.get("haze_3d") or {}),
        trace_mode="manual",
    )
    if not cv2.imwrite(str(run_dir / "debug_skyline.png"), debug_img):
        raise HTTPException(status_code=500, detail="Could not save the updated skyline preview.")

    meta["mode"] = "manual"
    meta["trace_mode"] = "manual"
    meta["active_layers"] = 1
    _save_project_meta(run_dir, meta)
    stamp = int(time.time() * 1000)

    return {
        "project_id": project_id,
        "mode": "manual",
        "snap": req.snap,
        "segments_saved": len(segments),
        "points_saved": sum(len(s) for s in segments),
        "skyline_stats": _compute_skyline_stats(run_dir),
        "debug_skyline_url": f"/api/projects/{project_id}/files/debug_skyline.png?t={stamp}",
    }


@app.get("/api/projects/{project_id}/files/{filename}")
def serve_project_file(project_id: str, filename: str) -> FileResponse:
    run_dir = _safe_project_dir(project_id)
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    allowed_names = {"debug_skyline.png", "debug_top1_match.png"}
    if filename not in allowed_names and not filename.startswith("input_photo."):
        raise HTTPException(status_code=403, detail="File access not permitted.")
    target = (run_dir / filename).resolve()
    if run_dir not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(
        str(target),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


# ---- Step 2: Catalog, Search, Nominatim, Area Estimation ----

@app.get("/api/fov-presets")
def list_fov_presets() -> dict:
    return {
        "presets": list(mo.FOV_PRESET_META),
        "fov_presets_map": dict(mo.FOV_PRESETS),
    }


@app.get("/api/countries")
def list_country_regions(
    q: str | None = Query(default=None),
    continent: str | None = Query(default=None),
    country: str | None = Query(default=None),
    hemisphere: str | None = Query(default=None),
    climate: str | None = Query(default=None),
    elevation_class: str | None = Query(default=None),
    relief_type: str | None = Query(default=None),
    features: str | None = Query(default=None),
    whole_only: bool = Query(default=False),
) -> dict:
    raw = mo.load_country_catalog()
    feat_list = [f.strip() for f in features.split(",") if f.strip()] if features else None
    if any((continent, country, hemisphere, climate, elevation_class, relief_type, feat_list)):
        filtered_raw = mo.filter_catalog_entries(
            raw,
            continent=continent,
            country=country,
            hemisphere=hemisphere,
            climate=climate,
            elevation_class=elevation_class,
            relief_type=relief_type,
            features=feat_list,
        )
    else:
        filtered_raw = list(raw)

    if whole_only:
        filtered_raw = [e for e in filtered_raw if e.get("is_whole_country")]

    name_to_idx = {e["name"]: i for i, e in enumerate(raw)}
    entries = [enrich_country_entry(name_to_idx[e["name"]], e) for e in filtered_raw]

    if q and q.strip():
        q_low = q.strip().lower()
        entries = [
            item
            for item in entries
            if any(
                q_low in part
                for part in (
                    [item["name"].lower(), item["code"].lower(), item["country"].lower(), item["continent"].lower()]
                    + [c.lower() for c in item.get("countries", [])]
                    + [a.lower() for a in item.get("aliases", [])]
                    + [f.lower().replace("_", " ") for f in item.get("features", [])]
                )
            )
        ]

    return {
        "count": len(entries),
        "total_count": len(raw),
        "large_area_threshold_km2": mo.LARGE_NOMINATIM_AREA_KM2,
        "facets": {
            "continents": sorted({e.get("continent", "") for e in raw if e.get("continent")}),
            "climates": sorted({c for e in raw for c in e.get("climate", [])}),
            "elevation_classes": ["low", "medium", "high", "extreme"],
            "relief_types": sorted({e.get("relief_type", "") for e in raw if e.get("relief_type")}),
            "features": sorted({f for e in raw for f in e.get("features", [])}),
        },
        "countries": entries,
    }


@app.get("/api/catalog")
def list_catalog(
    continent: str | None = Query(default=None),
    country: str | None = Query(default=None),
    hemisphere: str | None = Query(default=None),
    climate: str | None = Query(default=None),
    elevation_class: str | None = Query(default=None),
    relief_type: str | None = Query(default=None),
    features: str | None = Query(default=None),
) -> dict:
    raw = mo.load_mountain_catalog()
    feat_list = [f.strip() for f in features.split(",") if f.strip()] if features else None
    if any((continent, country, hemisphere, climate, elevation_class, relief_type, feat_list)):
        filtered_raw = mo.filter_catalog_entries(
            raw,
            continent=continent,
            country=country,
            hemisphere=hemisphere,
            climate=climate,
            elevation_class=elevation_class,
            relief_type=relief_type,
            features=feat_list,
        )
        name_to_idx = {e["name"]: i for i, e in enumerate(raw)}
        entries = [enrich_catalog_entry(name_to_idx[e["name"]], e) for e in filtered_raw]
    else:
        entries = [enrich_catalog_entry(i, e) for i, e in enumerate(raw)]

    return {
        "count": len(entries),
        "total_count": len(raw),
        "large_area_threshold_km2": mo.LARGE_NOMINATIM_AREA_KM2,
        "facets": {
            "continents": sorted({e.get("continent", "") for e in raw if e.get("continent")}),
            "climates": sorted({c for e in raw for c in e.get("climate", [])}),
            "elevation_classes": ["low", "medium", "high", "extreme"],
            "relief_types": sorted({e.get("relief_type", "") for e in raw if e.get("relief_type")}),
            "features": sorted({f for e in raw for f in e.get("features", [])}),
        },
        "ranges": entries,
    }


@app.get("/api/catalog/search")
def search_catalog(
    q: str = Query(..., min_length=1, max_length=120),
    continent: str | None = Query(default=None),
    country: str | None = Query(default=None),
    hemisphere: str | None = Query(default=None),
    climate: str | None = Query(default=None),
    elevation_class: str | None = Query(default=None),
    relief_type: str | None = Query(default=None),
    features: str | None = Query(default=None),
) -> dict:
    raw_catalog = mo.load_mountain_catalog()
    feat_list = [f.strip() for f in features.split(",") if f.strip()] if features else None
    if any((continent, country, hemisphere, climate, elevation_class, relief_type, feat_list)):
        filtered_raw = mo.filter_catalog_entries(
            raw_catalog,
            continent=continent,
            country=country,
            hemisphere=hemisphere,
            climate=climate,
            elevation_class=elevation_class,
            relief_type=relief_type,
            features=feat_list,
        )
        name_to_idx = {e["name"]: i for i, e in enumerate(raw_catalog)}
        pool_raw = filtered_raw
        enriched = [enrich_catalog_entry(name_to_idx[e["name"]], e) for e in filtered_raw]
    else:
        pool_raw = raw_catalog
        enriched = get_enriched_catalog()

    by_name = {e["name"]: e for e in enriched}
    cli_hits = mo.match_catalog_query(q, pool_raw)
    seen: set[str] = set()
    ordered: list[dict] = []
    for h in cli_hits:
        item = by_name.get(h["name"])
        if item and item["name"] not in seen:
            seen.add(item["name"])
            ordered.append(item)

    q_low = q.strip().lower()
    if len(q_low) >= 2:
        for item in enriched:
            if item["name"] in seen:
                continue
            haystack_parts = (
                [item["name"].lower(), item["region"].lower(), item["continent"].lower()]
                + [c.lower() for c in item.get("countries", [])]
                + [a.lower() for a in item["aliases"]]
                + [f.lower().replace("_", " ") for f in item.get("features", [])]
                + [str(item.get("relief_type", "")).lower().replace("_", " ")]
            )
            if any(q_low in part for part in haystack_parts):
                seen.add(item["name"])
                ordered.append(item)

    return {"query": q, "results": ordered[:20]}


@app.get("/api/nominatim")
def search_nominatim(q: str = Query(..., min_length=2, max_length=160)) -> dict:
    try:
        hits = mo.query_nominatim(q.strip())
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=502, detail=f"OpenStreetMap Nominatim lookup failed: {exc}")

    results: list[dict] = []
    for item in hits:
        reg = mo.SearchRegion(
            name=item["short_name"],
            lat_min=float(item["lat_min"]),
            lat_max=float(item["lat_max"]),
            lon_min=float(item["lon_min"]),
            lon_max=float(item["lon_max"]),
            subtitle=item["display_name"],
            polygon_geojson=item.get("geojson"),
        )
        plan = _estimate_plan([reg])
        results.append(
            {
                "short_name": item["short_name"],
                "display_name": item["display_name"],
                "type": item["type"],
                "lat_min": reg.lat_min,
                "lat_max": reg.lat_max,
                "lon_min": reg.lon_min,
                "lon_max": reg.lon_max,
                "area_km2": round(reg.area_km2, 1),
                "has_polygon": reg.polygon_geojson is not None,
                "geojson": reg.polygon_geojson,
                "large_area_warning": reg.area_km2 > mo.LARGE_NOMINATIM_AREA_KM2,
                "coarse_step_m": plan["coarse_step_m"],
                "warning": plan["warning"],
            }
        )

    return {"query": q, "results": results}


@app.post("/api/area/estimate")
def estimate_area(req: AreaEstimateRequest) -> dict:
    if not req.regions:
        return {
            "num_regions": 0,
            "num_chunks": 0,
            "total_area_km2": 0.0,
            "coarse_step_m": int(mo.MIN_COARSE_STEP_M),
            "est_coarse_points": 0,
            "est_seconds": 0,
            "est_duration_label": "~0s",
            "warning": None,
            "warning_level": None,
        }
    regions = [
        mo.SearchRegion(
            name=r.name,
            lat_min=r.lat_min,
            lat_max=r.lat_max,
            lon_min=r.lon_min,
            lon_max=r.lon_max,
            subtitle=r.subtitle,
            polygon_geojson=r.polygon_geojson,
        )
        for r in req.regions
    ]
    num_fovs = req.num_fovs if (req.num_fovs is not None and req.num_fovs > 0) else 6
    vantage = (req.vantage or "any").strip().lower()
    if vantage not in mo.VANTAGE_CHOICES:
        vantage = "any"
    lake_filter = (req.lake_filter or "off").strip().lower()
    if lake_filter not in mo.LAKE_FILTER_CHOICES:
        lake_filter = "off"
    return _estimate_plan(regions, num_fovs=num_fovs, vantage=vantage, lake_filter=lake_filter)


# ---- Step 4: Scans, Live Progress SSE, Cancellation, Results ----

@app.post("/api/scans")
def start_scan(req: StartScanRequest) -> dict:
    run_dir = _safe_project_dir(req.project_id)
    skyline_path = run_dir / "skyline.npy"
    if not skyline_path.is_file():
        raise HTTPException(status_code=400, detail="Skyline not extracted yet for this project.")
    if not req.regions:
        raise HTTPException(status_code=400, detail="Select at least one search area.")

    meta = _load_project_meta(run_dir)
    aspect_ratio = float(meta.get("aspect_ratio", 1.5))

    raw_fovs = (req.fovs or "").strip()
    if raw_fovs:
        validated_fovs = mo.validate_fov_string(raw_fovs)
        if validated_fovs is None:
            raise HTTPException(
                status_code=400,
                detail="Invalid FOV list. Enter comma-separated numbers between 1 and 170 degrees.",
            )
    else:
        exif = meta.get("exif")
        validated_fovs = exif["fovs_str"] if exif else mo.default_fovs_for_aspect(aspect_ratio)

    azi_min = float(req.azi_min) % 360.0
    azi_max = 360.0 if abs(float(req.azi_max) - 360.0) < 1e-6 else (float(req.azi_max) % 360.0)
    min_relief = max(0.0, min(30.0, float(req.min_relief)))
    vantage = (req.vantage or "any").strip().lower()
    if vantage not in mo.VANTAGE_CHOICES:
        raise HTTPException(
            status_code=400,
            detail="Invalid vantage point. Expected one of: any, valley, slope, ridge.",
        )

    lake_filter = (req.lake_filter or "off").strip().lower()
    if lake_filter not in mo.LAKE_FILTER_CHOICES:
        raise HTTPException(
            status_code=400,
            detail="Invalid lake_filter. Expected one of: off, shore, visible.",
        )

    cache_gb = _validate_cache_gb(req.cache_gb)
    mo.set_cache_limit_gb(cache_gb)

    raw_trace_mode = (req.trace_mode or meta.get("trace_mode") or meta.get("mode") or "auto").strip().lower()
    if raw_trace_mode not in ("auto", "manual"):
        raise HTTPException(status_code=400, detail="Invalid trace_mode. Expected 'auto' or 'manual'.")

    use_haze_3d = bool(req.haze_3d_enabled)
    active_layers = int(meta.get("active_layers", 1))
    ridges_json_path = run_dir / "ridges.json"
    if ridges_json_path.is_file():
        try:
            rj = json.loads(ridges_json_path.read_text(encoding="utf-8"))
            active_layers = max(1, len(rj.get("layers", [])))
        except Exception:
            pass

    regions: list[mo.SearchRegion] = []
    for r in req.regions:
        if r.lat_min >= r.lat_max or r.lon_min >= r.lon_max:
            raise HTTPException(status_code=400, detail=f"Invalid bounding box for region '{r.name}'.")
        regions.append(
            mo.SearchRegion(
                name=r.name,
                lat_min=max(-89.5, min(89.5, float(r.lat_min))),
                lat_max=max(-89.5, min(89.5, float(r.lat_max))),
                lon_min=max(-180.0, min(180.0, float(r.lon_min))),
                lon_max=max(-180.0, min(180.0, float(r.lon_max))),
                subtitle=r.subtitle,
                polygon_geojson=r.polygon_geojson,
            )
        )

    filters = mo.SearchFilters(
        azi_min=azi_min,
        azi_max=azi_max,
        fovs=validated_fovs,
        min_relief=min_relief,
        vantage=vantage,
        lake_filter=lake_filter,
        use_haze_3d=use_haze_3d,
        trace_mode=raw_trace_mode,
        ridges_path=ridges_json_path if ridges_json_path.is_file() else None,
    )

    area_label = regions[0].name if len(regions) == 1 else f"{len(regions)} areas"
    if abs(azi_min) < 1e-6 and abs(azi_max - 360.0) < 1e-6:
        azi_label = "Full 360°"
    else:
        azi_label = f"{azi_min:g}° → {azi_max:g}°"
    scan_params = {
        "area_label": area_label,
        "region_count": len(regions),
        "vantage": vantage,
        "vantage_label": mo.VANTAGE_LABELS.get(vantage, "Any"),
        "lake_filter": lake_filter,
        "lake_filter_label": WEB_LAKE_LABELS.get(lake_filter, "Off"),
        "cache_gb": cache_gb,
        "fovs": validated_fovs,
        "azi_min": round(azi_min, 1),
        "azi_max": round(azi_max, 1),
        "azi_label": azi_label,
        "haze_3d_enabled": use_haze_3d,
        "trace_mode": raw_trace_mode,
        "active_layers": active_layers,
    }

    scan_id = uuid.uuid4().hex[:12]
    job = ScanJob(
        scan_id=scan_id,
        project_id=req.project_id,
        run_dir=run_dir,
        vantage=vantage,
        scan_params=scan_params,
    )
    with _jobs_lock:
        _scan_jobs[scan_id] = job

    worker = threading.Thread(
        target=_execute_web_scan,
        args=(job, regions, filters, aspect_ratio, cache_gb),
        daemon=True,
        name=f"scan-{scan_id}",
    )
    worker.start()

    return {
        "scan_id": scan_id,
        "project_id": req.project_id,
        "fovs": validated_fovs,
        "azi_min": azi_min,
        "azi_max": azi_max,
        "vantage": vantage,
        "lake_filter": lake_filter,
        "cache_gb": cache_gb,
        "scan_params": scan_params,
        "status": "queued",
    }


@app.get("/api/scans/{scan_id}")
def get_scan_status(scan_id: str) -> dict:
    with _jobs_lock:
        job = _scan_jobs.get(scan_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Scan job not found.")
    return job.snapshot()


@app.get("/api/scans/{scan_id}/events")
async def stream_scan_events(scan_id: str) -> StreamingResponse:
    with _jobs_lock:
        job = _scan_jobs.get(scan_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Scan job not found.")

    async def event_gen():
        last_version = -1
        last_emit = 0.0
        while True:
            snap = job.snapshot()
            now = time.time()
            if snap["version"] != last_version or (now - last_emit) >= 1.0:
                last_version = snap["version"]
                last_emit = now
                yield f"data: {json.dumps(snap)}\n\n"
            if snap["status"] in ("completed", "cancelled", "failed"):
                break
            await asyncio.sleep(0.25)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/scans/{scan_id}/cancel")
def cancel_scan(scan_id: str) -> dict:
    with _jobs_lock:
        job = _scan_jobs.get(scan_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Scan job not found.")
    if job.status in ("completed", "cancelled", "failed"):
        return {"scan_id": scan_id, "status": job.status}
    job.request_cancel()
    return {"scan_id": scan_id, "status": "cancelling"}


# ---- Run & Cleanup Management (never touches dem_cache/) ----

@app.get("/api/runs")
def list_runs() -> dict:
    runs: list[dict] = []
    if mo.RUNS_DIR.is_dir():
        for p in sorted(mo.RUNS_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            if not p.is_dir():
                continue
            f_cnt, mb = mo._tree_size_mb(p)
            runs.append(
                {
                    "project_id": p.name,
                    "files": f_cnt,
                    "size_mb": round(mb, 2),
                    "active": _is_project_scanning(p.name),
                }
            )
    cache_count, cache_mb = mo._dir_size_mb(mo.DEM_CACHE_DIR)
    return {
        "runs": runs,
        "total_runs": len(runs),
        "total_runs_mb": round(sum(r["size_mb"] for r in runs), 2),
        "dem_cache_files": cache_count,
        "dem_cache_mb": round(cache_mb, 1),
        "dem_cache_max_gb": mo.DEM_CACHE_MAX_GB,
    }


@app.delete("/api/runs/{project_id}")
def delete_run(project_id: str) -> dict:
    run_dir = _safe_project_dir(project_id)
    if _is_project_scanning(project_id):
        raise HTTPException(status_code=409, detail="Cannot delete a run folder while a scan is active.")
    _, mb = mo._tree_size_mb(run_dir)
    shutil.rmtree(run_dir)
    return {
        "deleted": project_id,
        "freed_mb": round(mb, 2),
        "dem_cache_preserved": True,
    }


@app.post("/api/runs/cleanup-all")
def cleanup_all_runs() -> dict:
    removed = 0
    freed_mb = 0.0
    skipped_active = 0
    if mo.RUNS_DIR.is_dir():
        for p in list(mo.RUNS_DIR.iterdir()):
            if not p.is_dir():
                continue
            if _is_project_scanning(p.name):
                skipped_active += 1
                continue
            _, mb = mo._tree_size_mb(p)
            try:
                shutil.rmtree(p)
                removed += 1
                freed_mb += mb
            except OSError:
                pass
    return {
        "removed_runs": removed,
        "freed_mb": round(freed_mb, 2),
        "skipped_active": skipped_active,
        "dem_cache_preserved": True,
    }


def _detect_local_ip() -> str | None:
    import socket

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("10.255.255.255", 1))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    return None


def format_server_urls(host: str, port: int) -> list[str]:
    if host in ("0.0.0.0", "::", ""):
        local_ip = _detect_local_ip()
        urls: list[str] = []
        if local_ip:
            urls.append(f"http://{local_ip}:{port}")
        urls.append(f"http://127.0.0.1:{port}")
        return urls
    return [f"http://{host}:{port}"]


def run_server(host: str = "127.0.0.1", port: int = 8080, cache_gb: float | None = None) -> None:
    import uvicorn

    if cache_gb is not None:
        mo.set_cache_limit_gb(cache_gb)

    urls = format_server_urls(host, port)
    print(f"Mountain OSINT Web UI: {urls[0]}", flush=True)
    for extra_url in urls[1:]:
        print(f"Local URL:             {extra_url}", flush=True)
    print("Prefer the terminal or batch queue? Run `mountain-osint-lite`.", flush=True)
    print(
        f"DEM cache cap: {mo.DEM_CACHE_MAX_GB:g} GB (LRU) | Local processing only (no AI). "
        "External traffic: Copernicus DEM S3, OSM tiles/Nominatim; PeakFinder/Google Maps on click only.",
        flush=True,
    )
    uvicorn.run(app, host=host, port=port, log_level="warning")


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="mountain-osint",
        description=(
            "Start the Mountain OSINT local Web UI (classical CV + Copernicus GLO-30 DEM, no AI). "
            "For terminal / scripting / batch queue mode, run `mountain-osint-lite`."
        ),
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1; use 0.0.0.0 for LAN/VM access).")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080).")
    parser.add_argument(
        "--cache-gb",
        type=float,
        default=4.0,
        help="Max local DEM cache size in GB with LRU eviction (default: 4.0).",
    )
    args = parser.parse_args(argv)
    if args.cache_gb < 0.0:
        print("Error: --cache-gb must be >= 0.", file=sys.stderr)
        return 1
    run_server(host=args.host, port=args.port, cache_gb=args.cache_gb)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
