#!/usr/bin/env python3
"""
Stage 2: Download Copernicus DEM 30m tiles and compute 360-degree horizon profiles.

Downloads free public Copernicus GLO-30 GeoTIFF tiles from AWS S3
(`copernicus-dem-30m`, no account or API key required) into `dem_cache/` with
automatic LRU disk cache eviction (default max 4 GB), reads only the required
sub-windows with `rasterio`, and computes 360-degree horizon elevation profiles
in parallel with Numba (`@njit(parallel=True, cache=True)`), accounting for
Earth curvature, atmospheric refraction, and observer height (default 2 m).

Exit codes:
  0: Success
  1: Invalid arguments or fatal I/O / network error
  2: No DEM tiles exist for the requested area (open ocean)
  3: Flat terrain below --min-chunk-relief threshold
  4: No observer points fall inside the --polygon-file boundary
  5: No observer points match the --vantage topographic position filter
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from numba import get_num_threads, njit, prange
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window
from rasterio.windows import from_bounds as window_from_bounds

S3_BASE_URL = "https://copernicus-dem-30m.s3.amazonaws.com"
R_EARTH_M = 6371008.8
METERS_PER_DEG_LAT = R_EARTH_M * math.pi / 180.0  # ~111195.08 m/deg
EXIT_OPEN_OCEAN = 2
EXIT_FLAT_TERRAIN = 3
EXIT_OUTSIDE_POLYGON = 4
EXIT_VANTAGE_EMPTY = 5
EXIT_LAKE_EMPTY = 6

VANTAGE_CHOICES = ("any", "valley", "slope", "ridge")
VANTAGE_RADIUS_M = 2500.0
VANTAGE_FLAT_SPAN_M = 80.0
LAKE_FILTER_CHOICES = ("off", "shore", "visible")
LAKE_FILTER_RADII_KM = {"off": 0.0, "shore": 1.5, "visible": 5.0}
DEFAULT_LAKES_INDEX_PATH = Path(__file__).resolve().parent / "mountain_lakes.npz"
COARSE_CACHE_VERSION = "v2"
COARSE_CACHE_PREFIX = "coarse_idx_"

_offline_lakes_cache: tuple[np.ndarray, np.ndarray] | None = None
_offline_lakes_loaded: bool = False


class OpenOceanAreaError(RuntimeError):
    """Raised when a bounding box contains zero land DEM tiles (open ocean)."""


class FlatTerrainError(RuntimeError):
    """Raised when the elevation span of a chunk is below --min-chunk-relief."""


def tile_name(lat_floor: int, lon_floor: int) -> str:
    """Build the official Copernicus GLO-30 tile name for (lat_floor, lon_floor)."""
    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lon_floor >= 0 else "W"
    return f"Copernicus_DSM_COG_10_{ns}{abs(lat_floor):02d}_00_{ew}{abs(lon_floor):03d}_00_DEM"


def touch_tile(path: Path) -> None:
    """Update access & modification times for reliable LRU tracking (even on noatime FS)."""
    try:
        os.utime(path, None)
    except OSError:
        pass


def enforce_cache_limit(
    cache_dir: Path,
    max_cache_mb: float = 4096.0,
    protect: set[Path] | None = None,
) -> tuple[int, float]:
    """Evict least-recently-used .tif tiles and coarse_idx_*.npz files until cache_dir <= max_cache_mb."""
    if max_cache_mb <= 0 or not cache_dir.is_dir():
        return 0, 0.0

    max_bytes = int(max_cache_mb * 1024 * 1024)
    protected_resolved = {p.resolve() for p in (protect or set())}

    cache_entries: list[tuple[float, int, Path]] = []
    total_bytes = 0
    for pattern in ("*.tif", f"{COARSE_CACHE_PREFIX}*.npz"):
        for p in cache_dir.glob(pattern):
            try:
                st = p.stat()
            except OSError:
                continue
            total_bytes += st.st_size
            lru_ts = max(st.st_atime, st.st_mtime)
            cache_entries.append((lru_ts, st.st_size, p))

    if total_bytes <= max_bytes:
        return 0, 0.0

    cache_entries.sort(key=lambda item: item[0])
    evicted = 0
    freed_bytes = 0

    for _, size_b, path in cache_entries:
        if total_bytes <= max_bytes:
            break
        if path.resolve() in protected_resolved:
            continue
        try:
            path.unlink()
            total_bytes -= size_b
            freed_bytes += size_b
            evicted += 1
        except OSError:
            continue

    return evicted, freed_bytes / (1024.0 * 1024.0)


def compute_coarse_cache_key(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    grid_step_m: float,
    max_dist_km: float,
    azi_steps: int,
    eye_height_m: float,
    refraction_k: float,
    max_slope_deg: float,
    vantage: str,
    min_chunk_relief_m: float,
    polygon_file: Path | None = None,
    min_relief_deg: float = 1.5,
    lake_filter: str = "off",
) -> str:
    """Build a deterministic SHA-256 cache key for a Pass-1 coarse horizon index."""
    poly_hash = ""
    if polygon_file is not None and polygon_file.is_file():
        poly_hash = hashlib.sha256(polygon_file.read_bytes()).hexdigest()[:16]
    payload = {
        "v": COARSE_CACHE_VERSION,
        "bbox": [round(lat_min, 6), round(lat_max, 6), round(lon_min, 6), round(lon_max, 6)],
        "grid_step_m": round(float(grid_step_m), 2),
        "max_dist_km": round(float(max_dist_km), 3),
        "azi_steps": int(azi_steps),
        "eye_height_m": round(float(eye_height_m), 2),
        "refraction_k": round(float(refraction_k), 4),
        "max_slope_deg": round(float(max_slope_deg), 2),
        "vantage": str(vantage),
        "min_chunk_relief_m": round(float(min_chunk_relief_m), 2),
        "min_relief_deg": round(float(min_relief_deg), 3),
        "lake_filter": str(lake_filter),
        "poly": poly_hash,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def coarse_cache_path(cache_dir: Path, cache_key: str) -> Path:
    return cache_dir / f"{COARSE_CACHE_PREFIX}{cache_key}.npz"


def save_index_npz_fast(out_path: Path, payload: dict[str, np.ndarray], compresslevel: int = 1) -> None:
    """Write a standard .npz archive using fast level-1 deflate compression atomically."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.part")
    try:
        with zipfile.ZipFile(
            tmp_path,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=compresslevel,
            allowZip64=True,
        ) as zf:
            for key, arr in payload.items():
                buf = io.BytesIO()
                np.save(buf, np.asanyarray(arr), allow_pickle=False)
                zf.writestr(f"{key}.npy", buf.getvalue())
        tmp_path.replace(out_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def download_tile(lat_floor: int, lon_floor: int, cache_dir: Path) -> Path | None:
    """
    Download one Copernicus DEM 30m GeoTIFF tile into `cache_dir` if not already cached.
    Returns `None` if the tile does not exist (open ocean, HTTP 404).
    """
    name = tile_name(lat_floor, lon_floor)
    tif_path = cache_dir / f"{name}.tif"
    missing_marker = cache_dir / f"{name}.missing"

    if tif_path.is_file() and tif_path.stat().st_size > 0:
        touch_tile(tif_path)
        return tif_path
    if missing_marker.is_file():
        return None

    url = f"{S3_BASE_URL}/{name}/{name}.tif"
    tmp_path = cache_dir / f"{name}.tif.part"

    print(f"  Downloading: {name}.tif ...", end=" ", flush=True)
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "mountain-osint/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        tmp_path.replace(tif_path)
        touch_tile(tif_path)
        size_mb = tif_path.stat().st_size / (1024 * 1024)
        print(f"OK ({size_mb:.1f} MB in {time.perf_counter() - t0:.1f}s)", flush=True)
        return tif_path
    except urllib.error.HTTPError as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        if exc.code == 404:
            missing_marker.touch()
            print("not found (404, treated as sea level 0 m)", flush=True)
            return None
        print(f"ERROR (HTTP {exc.code})", flush=True)
        raise
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        print("ERROR", flush=True)
        raise


def load_dem_mosaic(
    dem_lat_min: float,
    dem_lat_max: float,
    dem_lon_min: float,
    dem_lon_max: float,
    cache_dir: Path,
    max_cache_mb: float = 4096.0,
) -> tuple[np.ndarray, float, float, float, float]:
    """
    Download required DEM tiles and read only the overlapping sub-windows into a
    uniform lat/lon grid (row 0 = dem_lat_max, row H-1 = dem_lat_min).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)

    lat_start = math.floor(dem_lat_min)
    lat_end = math.floor(dem_lat_max)
    lon_start = math.floor(dem_lon_min)
    lon_end = math.floor(dem_lon_max)

    tile_paths: list[Path] = []
    cached_count = 0
    for lat_f in range(lat_start, lat_end + 1):
        for lon_f in range(lon_start, lon_end + 1):
            name = tile_name(lat_f, lon_f)
            already_cached = (cache_dir / f"{name}.tif").is_file()
            p = download_tile(lat_f, lon_f, cache_dir)
            if p is not None:
                tile_paths.append(p)
                if already_cached:
                    cached_count += 1

    if not tile_paths:
        raise OpenOceanAreaError("No DEM tiles exist for this bounding box (open ocean).")

    if cached_count > 0:
        print(f"  Loaded from cache: {cached_count} tile(s)", flush=True)

    # Enforce 4 GB LRU cache limit while protecting tiles needed for this run.
    evicted, freed_mb = enforce_cache_limit(
        cache_dir, max_cache_mb=max_cache_mb, protect=set(tile_paths)
    )
    if evicted > 0:
        print(
            f"  Cache cleanup: removed {evicted} oldest tile(s) ({freed_mb:.1f} MB freed, "
            f"limit {max_cache_mb:.0f} MB)",
            flush=True,
        )

    # Determine finest native resolution across loaded tiles (typically 1/3600 deg).
    res_x_list: list[float] = []
    res_y_list: list[float] = []
    for p in tile_paths:
        with rasterio.open(p) as src:
            rx, ry = src.res
            res_x_list.append(abs(rx))
            res_y_list.append(abs(ry))

    res_x = min(res_x_list)
    res_y = min(res_y_list)

    width = max(2, int(round((dem_lon_max - dem_lon_min) / res_x)))
    height = max(2, int(round((dem_lat_max - dem_lat_min) / res_y)))
    dst_transform = from_bounds(dem_lon_min, dem_lat_min, dem_lon_max, dem_lat_max, width, height)

    dem = np.zeros((height, width), dtype=np.float32)

    for p in tile_paths:
        with rasterio.open(p) as src:
            inter_left = max(dem_lon_min, src.bounds.left)
            inter_right = min(dem_lon_max, src.bounds.right)
            inter_bottom = max(dem_lat_min, src.bounds.bottom)
            inter_top = min(dem_lat_max, src.bounds.top)
            if inter_left >= inter_right or inter_bottom >= inter_top:
                continue

            # Read only the overlapping source window (+1 px margin for clean bilinear edges).
            win = window_from_bounds(
                inter_left, inter_bottom, inter_right, inter_top, transform=src.transform
            )
            win = win.round_offsets().round_lengths()
            col_off = max(0, int(win.col_off) - 1)
            row_off = max(0, int(win.row_off) - 1)
            win_w = min(src.width - col_off, int(win.width) + 2)
            win_h = min(src.height - row_off, int(win.height) + 2)
            if win_w <= 0 or win_h <= 0:
                continue

            read_win = Window(col_off, row_off, win_w, win_h)
            src_data = src.read(1, window=read_win).astype(np.float32)
            if src.nodata is not None:
                src_data = np.where(src_data == src.nodata, 0.0, src_data)
            src_data = np.nan_to_num(src_data, nan=0.0)
            src_transform = src.window_transform(read_win)

            # Reproject only into the overlapping destination sub-window (saves ~50% RAM & 2-3x time).
            dst_win = window_from_bounds(
                inter_left, inter_bottom, inter_right, inter_top, transform=dst_transform
            )
            dst_win = dst_win.round_offsets().round_lengths()
            d_col0 = max(0, int(dst_win.col_off))
            d_row0 = max(0, int(dst_win.row_off))
            d_col1 = min(width, d_col0 + int(dst_win.width) + 1)
            d_row1 = min(height, d_row0 + int(dst_win.height) + 1)
            sub_w = d_col1 - d_col0
            sub_h = d_row1 - d_row0
            if sub_w <= 0 or sub_h <= 0:
                continue

            sub_win = Window(d_col0, d_row0, sub_w, sub_h)
            sub_transform = rasterio.windows.transform(sub_win, dst_transform)
            tmp_sub = np.full((sub_h, sub_w), np.nan, dtype=np.float32)

            reproject(
                source=src_data,
                destination=tmp_sub,
                src_transform=src_transform,
                src_crs=src.crs,
                dst_transform=sub_transform,
                dst_crs=src.crs,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
                num_threads=max(1, os.cpu_count() or 1),
            )
            valid = ~np.isnan(tmp_sub)
            dem_slice = dem[d_row0:d_row1, d_col0:d_col1]
            dem_slice[valid] = tmp_sub[valid]

    return dem, dem_lat_min, dem_lat_max, dem_lon_min, dem_lon_max


def build_observer_grid(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    grid_step_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a regular observer coordinate grid spaced by `grid_step_m` meters."""
    lat_mid = 0.5 * (lat_min + lat_max)
    dlat = grid_step_m / METERS_PER_DEG_LAT
    dlon = grid_step_m / (METERS_PER_DEG_LAT * max(0.05, math.cos(math.radians(lat_mid))))

    n_lat = max(1, int(math.floor((lat_max - lat_min) / dlat)) + 1)
    n_lon = max(1, int(math.floor((lon_max - lon_min) / dlon)) + 1)

    lat_vals = np.linspace(lat_min, lat_max, n_lat, dtype=np.float64)
    lon_vals = np.linspace(lon_min, lon_max, n_lon, dtype=np.float64)
    lon_grid, lat_grid = np.meshgrid(lon_vals, lat_vals)
    return lat_grid.ravel(), lon_grid.ravel()


def _extract_geojson_polygons(obj: dict) -> list[list[np.ndarray]]:
    """
    Recursively extract GeoJSON Polygon rings as lists of (M, 2) float64
    arrays `[lon, lat]`, where index 0 is the exterior ring and indices 1+
    are interior holes.
    """
    gtype = obj.get("type")
    if gtype == "Polygon":
        coords = obj.get("coordinates") or []
        rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in coords if len(r) >= 3]
        return [rings] if rings else []
    if gtype == "MultiPolygon":
        polys: list[list[np.ndarray]] = []
        for poly_coords in obj.get("coordinates") or []:
            rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in poly_coords if len(r) >= 3]
            if rings:
                polys.append(rings)
        return polys
    if gtype == "Feature" and isinstance(obj.get("geometry"), dict):
        return _extract_geojson_polygons(obj["geometry"])
    if gtype == "FeatureCollection":
        polys = []
        for feat in obj.get("features") or []:
            if isinstance(feat, dict):
                polys.extend(_extract_geojson_polygons(feat))
        return polys
    return []


def filter_points_by_polygon(
    obs_lats: np.ndarray,
    obs_lons: np.ndarray,
    polygon_path: Path,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Filter observer grid points against a GeoJSON Polygon/MultiPolygon using
    fast vectorized `matplotlib.path.Path.contains_points` with per-polygon
    bounding-box pre-checks and interior hole subtraction.
    """
    n_total = len(obs_lats)
    if n_total == 0:
        return obs_lats, obs_lons, 0

    with open(polygon_path, "r", encoding="utf-8") as fh:
        geojson_obj = json.load(fh)

    polygons = _extract_geojson_polygons(geojson_obj)
    if not polygons:
        return obs_lats, obs_lons, 0

    try:
        os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
        from matplotlib.path import Path as MplPath
    except ImportError:
        print(
            "Warning    : matplotlib is not installed; skipping polygon boundary filter.",
            file=sys.stderr,
            flush=True,
        )
        return obs_lats, obs_lons, 0

    pts = np.column_stack((obs_lons, obs_lats))
    inside_any = np.zeros(n_total, dtype=np.bool_)

    for rings in polygons:
        ext = rings[0]
        lon_lo, lat_lo = float(np.min(ext[:, 0])), float(np.min(ext[:, 1]))
        lon_hi, lat_hi = float(np.max(ext[:, 0])), float(np.max(ext[:, 1]))

        cand_mask = (
            (~inside_any)
            & (obs_lons >= lon_lo)
            & (obs_lons <= lon_hi)
            & (obs_lats >= lat_lo)
            & (obs_lats <= lat_hi)
        )
        cand_idx = np.flatnonzero(cand_mask)
        if cand_idx.size == 0:
            continue

        in_ext = MplPath(ext).contains_points(pts[cand_idx])
        if not np.any(in_ext):
            continue

        poly_idx = cand_idx[in_ext]
        # Exclude points falling inside interior holes (e.g. enclaves / lakes)
        for hole in rings[1:]:
            h_lon_lo, h_lat_lo = float(np.min(hole[:, 0])), float(np.min(hole[:, 1]))
            h_lon_hi, h_lat_hi = float(np.max(hole[:, 0])), float(np.max(hole[:, 1]))
            h_cand = (
                (obs_lons[poly_idx] >= h_lon_lo)
                & (obs_lons[poly_idx] <= h_lon_hi)
                & (obs_lats[poly_idx] >= h_lat_lo)
                & (obs_lats[poly_idx] <= h_lat_hi)
            )
            if np.any(h_cand):
                in_hole = MplPath(hole).contains_points(pts[poly_idx[h_cand]])
                if np.any(in_hole):
                    keep_sub = np.ones(len(poly_idx), dtype=np.bool_)
                    keep_sub[np.flatnonzero(h_cand)[in_hole]] = False
                    poly_idx = poly_idx[keep_sub]
                    if poly_idx.size == 0:
                        break

        if poly_idx.size > 0:
            inside_any[poly_idx] = True

    skipped = n_total - int(np.sum(inside_any))
    return obs_lats[inside_any], obs_lons[inside_any], skipped


def build_ray_distances(max_dist_m: float) -> np.ndarray:
    """
    Build a tiered adaptive 1D distance schedule (in meters) along each ray:
      -  0 ..  5 km :  30 m step (full native DEM resolution for foreground ridges)
      -  5 .. 15 km :  60 m step
      - 15 .. 35 km : 120 m step
      - 35 .. 65 km : 250 m step
      - > 65 km     : 350 m step
    """
    dists: list[float] = []
    d = 30.0
    while d <= max_dist_m:
        dists.append(d)
        if d < 5000.0:
            step = 30.0
        elif d < 15000.0:
            step = 60.0
        elif d < 35000.0:
            step = 120.0
        elif d < 65000.0:
            step = 250.0
        else:
            step = 350.0
        d += step
    if not dists or dists[-1] < max_dist_m:
        dists.append(max_dist_m)
    return np.array(dists, dtype=np.float32)


@njit(inline="always")
def sample_dem_bilinear(dem: np.ndarray, row: float, col: float, h: int, w: int) -> float:
    """Fast bilinear interpolation on the 2D DEM grid."""
    if row < 0.0 or row >= h - 1 or col < 0.0 or col >= w - 1:
        r_c = int(round(row))
        c_c = int(round(col))
        if r_c < 0:
            r_c = 0
        elif r_c >= h:
            r_c = h - 1
        if c_c < 0:
            c_c = 0
        elif c_c >= w:
            c_c = w - 1
        return float(dem[r_c, c_c])

    r0 = int(row)
    c0 = int(col)
    dr = row - r0
    dc = col - c0
    v00 = dem[r0, c0]
    v01 = dem[r0, c0 + 1]
    v10 = dem[r0 + 1, c0]
    v11 = dem[r0 + 1, c0 + 1]
    top = v00 + dc * (v01 - v00)
    bot = v10 + dc * (v11 - v10)
    return float(top + dr * (bot - top))


def _separable_minmax_2d(
    arr_min: np.ndarray, arr_max: np.ndarray, rad_r: int, rad_c: int
) -> tuple[np.ndarray, np.ndarray]:
    """Exact separable 2D sliding-window min/max using zero-copy NumPy views."""
    from numpy.lib.stride_tricks import sliding_window_view

    win_r = 2 * rad_r + 1
    win_c = 2 * rad_c + 1

    min_r = sliding_window_view(np.pad(arr_min, ((rad_r, rad_r), (0, 0)), mode="edge"), win_r, axis=0).min(axis=-1)
    loc_min = sliding_window_view(np.pad(min_r, ((0, 0), (rad_c, rad_c)), mode="edge"), win_c, axis=1).min(axis=-1)

    max_r = sliding_window_view(np.pad(arr_max, ((rad_r, rad_r), (0, 0)), mode="edge"), win_r, axis=0).max(axis=-1)
    loc_max = sliding_window_view(np.pad(max_r, ((0, 0), (rad_c, rad_c)), mode="edge"), win_c, axis=1).max(axis=-1)
    return loc_min, loc_max


def compute_observer_relative_elevation(
    dem: np.ndarray,
    dem_lat_min: float,
    dem_lat_max: float,
    dem_lon_min: float,
    dem_lon_max: float,
    obs_lats: np.ndarray,
    obs_lons: np.ndarray,
    radius_m: float = VANTAGE_RADIUS_M,
    flat_span_m: float = VANTAGE_FLAT_SPAN_M,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute vectorized per-point relative local elevation (TPI) in [0, 1]
    within a ~`radius_m` (2.5 km) neighborhood using a block-minmax summary
    of the cropped observer DEM window and pure-NumPy separable filters.
    Very flat areas (local_max - local_min < flat_span_m) are assigned 0.0 so
    high plateaus are safely treated as valley/flat.
    """
    if len(obs_lats) == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)

    h, w = dem.shape
    deg_per_row = (dem_lat_max - dem_lat_min) / float(h)
    deg_per_col = (dem_lon_max - dem_lon_min) / float(w)

    obs_r = (dem_lat_max - obs_lats) / deg_per_row - 0.5
    obs_c = (obs_lons - dem_lon_min) / deg_per_col - 0.5

    lat_mid = 0.5 * (float(np.min(obs_lats)) + float(np.max(obs_lats)))
    cos_mid = max(0.05, math.cos(math.radians(lat_mid)))
    m_per_row = deg_per_row * METERS_PER_DEG_LAT
    m_per_col = deg_per_col * METERS_PER_DEG_LAT * cos_mid

    pad_r = int(math.ceil(radius_m / m_per_row)) + 4
    pad_c = int(math.ceil(radius_m / m_per_col)) + 4

    r0 = max(0, int(math.floor(float(np.min(obs_r)))) - pad_r)
    r1 = min(h, int(math.ceil(float(np.max(obs_r)))) + pad_r + 1)
    c0 = max(0, int(math.floor(float(np.min(obs_c)))) - pad_c)
    c1 = min(w, int(math.ceil(float(np.max(obs_c)))) + pad_c + 1)

    sub = dem[r0:r1, c0:c1]
    sh, sw = sub.shape
    b = 8 if (sh * sw > 4_000_000) else 4
    ph = ((sh + b - 1) // b) * b
    pw = ((sw + b - 1) // b) * b
    if ph != sh or pw != sw:
        sub_p = np.pad(sub, ((0, ph - sh), (0, pw - sw)), mode="edge")
    else:
        sub_p = sub

    reshaped = sub_p.reshape(ph // b, b, pw // b, b)
    bmin = reshaped.min(axis=(1, 3))
    bmax = reshaped.max(axis=(1, 3))

    rad_br = max(1, int(round(radius_m / (b * m_per_row))))
    rad_bc = max(1, int(round(radius_m / (b * m_per_col))))
    loc_min_grid, loc_max_grid = _separable_minmax_2d(bmin, bmax, rad_br, rad_bc)

    br = np.clip(((obs_r - r0) / b).astype(np.int64), 0, loc_min_grid.shape[0] - 1)
    bc = np.clip(((obs_c - c0) / b).astype(np.int64), 0, loc_min_grid.shape[1] - 1)

    rc = np.clip(obs_r, 0.0, max(0.0, float(h - 1) - 1e-4))
    cc = np.clip(obs_c, 0.0, max(0.0, float(w - 1) - 1e-4))
    ri = rc.astype(np.int64)
    ci = cc.astype(np.int64)
    ri1 = np.minimum(ri + 1, h - 1)
    ci1 = np.minimum(ci + 1, w - 1)
    fr = (rc - ri).astype(np.float32)
    fc = (cc - ci).astype(np.float32)
    elev = (
        dem[ri, ci] * (1.0 - fr) * (1.0 - fc)
        + dem[ri, ci1] * (1.0 - fr) * fc
        + dem[ri1, ci] * fr * (1.0 - fc)
        + dem[ri1, ci1] * fr * fc
    )

    lmin = np.minimum(loc_min_grid[br, bc], elev)
    lmax = np.maximum(loc_max_grid[br, bc], elev)
    span = (lmax - lmin).astype(np.float32)
    rel = np.where(
        span < flat_span_m,
        np.float32(0.0),
        np.clip((elev - lmin) / np.maximum(span, np.float32(1.0)), 0.0, 1.0),
    ).astype(np.float32)
    return rel, span


def filter_points_by_vantage(
    obs_lats: np.ndarray,
    obs_lons: np.ndarray,
    rel_elevs: np.ndarray,
    vantage: str,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Filter candidate observer points by local relative elevation (2.5 km TPI)
    using generous overlapping bands so borderline viewpoints are retained:
      - any    : keep all points
      - valley : rel_elev <= 0.40 (valleys, basins, flat plateaus)
      - slope  : 0.22 <= rel_elev <= 0.82 (flanks, ski slopes, canyon rims, terraces)
      - ridge  : rel_elev >= 0.60 (highest local crests and summits)
    """
    n_total = len(obs_lats)
    if vantage == "any" or n_total == 0:
        return obs_lats, obs_lons, 0

    if vantage == "valley":
        mask = rel_elevs <= 0.40
    elif vantage == "slope":
        mask = (rel_elevs >= 0.22) & (rel_elevs <= 0.92)
    elif vantage == "ridge":
        mask = rel_elevs >= 0.60
    else:
        raise ValueError(f"Unsupported vantage filter: {vantage}")

    skipped = n_total - int(np.sum(mask))
    return obs_lats[mask], obs_lons[mask], skipped


@njit(parallel=True, fastmath=True, cache=True)
def compute_observer_slopes_numba(
    dem: np.ndarray,
    dem_lat_min: float,
    dem_lat_max: float,
    dem_lon_min: float,
    dem_lon_max: float,
    obs_lats: np.ndarray,
    obs_lons: np.ndarray,
) -> np.ndarray:
    """
    Compute the local terrain slope (in degrees) at each candidate observer point
    using central differences over a 2-pixel (~60 m) baseline.
    """
    h, w = dem.shape
    n_obs = obs_lats.shape[0]
    deg_per_row = (dem_lat_max - dem_lat_min) / float(h)
    deg_per_col = (dem_lon_max - dem_lon_min) / float(w)
    inv_deg_per_row = 1.0 / deg_per_row
    inv_deg_per_col = 1.0 / deg_per_col
    deg_to_rad = math.pi / 180.0
    rad_to_deg = 180.0 / math.pi
    dy_2m = 2.0 * deg_per_row * METERS_PER_DEG_LAT

    slopes = np.empty(n_obs, dtype=np.float32)
    for i in prange(n_obs):
        lat = obs_lats[i]
        lon = obs_lons[i]
        r = (dem_lat_max - lat) * inv_deg_per_row - 0.5
        c = (lon - dem_lon_min) * inv_deg_per_col - 0.5

        z_n = sample_dem_bilinear(dem, r - 1.0, c, h, w)
        z_s = sample_dem_bilinear(dem, r + 1.0, c, h, w)
        z_w = sample_dem_bilinear(dem, r, c - 1.0, h, w)
        z_e = sample_dem_bilinear(dem, r, c + 1.0, h, w)

        cos_lat = max(0.05, math.cos(lat * deg_to_rad))
        dx_2m = 2.0 * deg_per_col * METERS_PER_DEG_LAT * cos_lat

        dz_dy = (z_n - z_s) / dy_2m
        dz_dx = (z_e - z_w) / dx_2m
        grad = math.sqrt(dz_dx * dz_dx + dz_dy * dz_dy)
        slopes[i] = math.atan(grad) * rad_to_deg

    return slopes


def filter_points_by_slope(
    obs_lats: np.ndarray,
    obs_lons: np.ndarray,
    slopes_deg: np.ndarray,
    max_slope_deg: float,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """
    Filter out steep cliff/flank observer points above `max_slope_deg`.
    Safe fallback: if >90% of points exceed `max_slope_deg`, relax to 40 deg
    (or disable filtering if still >90% steep) so a small steep canyon never
    yields zero points.

    Returns:
        (kept_lats, kept_lons, effective_max_slope, skipped_count)
    """
    n_total = len(obs_lats)
    if max_slope_deg <= 0.0 or max_slope_deg >= 90.0 or n_total == 0:
        return obs_lats, obs_lons, 90.0, 0

    min_keep = max(1, int(math.ceil(0.10 * n_total)))
    mask = slopes_deg <= max_slope_deg
    eff_slope = max_slope_deg

    if int(np.sum(mask)) < min_keep:
        relaxed = max(55.0, max_slope_deg + 8.0)
        mask_relaxed = slopes_deg <= relaxed
        if int(np.sum(mask_relaxed)) >= min_keep:
            mask = mask_relaxed
            eff_slope = relaxed
        else:
            # Extremely rugged canyon: disable slope filter rather than discarding points
            return obs_lats, obs_lons, 90.0, 0

    skipped = n_total - int(np.sum(mask))
    return obs_lats[mask], obs_lons[mask], eff_slope, skipped


@njit(parallel=True, cache=True)
def build_dem_max_pyramid_numba(dem: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Build an exact 2-level dilated block-max pyramid over `dem` (16x16 and 64x64).
    Each 16x16 cell covers [br*16 .. min(h, (br+1)*16 + 1)] x [bc*16 .. min(w, (bc+1)*16 + 1)]
    so every bilinear interpolation at r0 in [br*16, (br+1)*16 - 1] is strictly <= b16_max[br, bc].
    """
    h, w = dem.shape
    h16 = (h + 15) >> 4
    w16 = (w + 15) >> 4
    b16 = np.empty((h16, w16), dtype=np.float32)

    for br in prange(h16):
        r0 = br << 4
        r1 = r0 + 17
        if r1 > h:
            r1 = h
        for bc in range(w16):
            c0 = bc << 4
            c1 = c0 + 17
            if c1 > w:
                c1 = w
            mval = np.float32(-1e30)
            for r in range(r0, r1):
                for c in range(c0, c1):
                    v = dem[r, c]
                    if v > mval:
                        mval = v
            b16[br, bc] = mval

    h64 = (h16 + 3) >> 2
    w64 = (w16 + 3) >> 2
    b64 = np.empty((h64, w64), dtype=np.float32)
    row_max = np.empty(h64, dtype=np.float32)

    for br in prange(h64):
        r0 = br << 2
        r1 = r0 + 4
        if r1 > h16:
            r1 = h16
        rmax = np.float32(-1e30)
        for bc in range(w64):
            c0 = bc << 2
            c1 = c0 + 4
            if c1 > w16:
                c1 = w16
            mval = np.float32(-1e30)
            for r in range(r0, r1):
                for c in range(c0, c1):
                    v = b16[r, c]
                    if v > mval:
                        mval = v
            b64[br, bc] = mval
            if mval > rmax:
                rmax = mval
        row_max[br] = rmax

    gmax = -1e30
    for br in range(h64):
        if float(row_max[br]) > gmax:
            gmax = float(row_max[br])

    return b16, b64, gmax


@njit(parallel=True, fastmath=True, cache=True)
def compute_horizons_numba(
    dem: np.ndarray,
    b16_max: np.ndarray,
    b64_max: np.ndarray,
    global_dem_max: float,
    dem_lat_min: float,
    dem_lat_max: float,
    dem_lon_min: float,
    dem_lon_max: float,
    obs_lats: np.ndarray,
    obs_lons: np.ndarray,
    cos_az: np.ndarray,
    sin_az: np.ndarray,
    dists: np.ndarray,
    eye_height_m: float,
    curv_factor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute 360-degree horizon elevation profiles (in degrees) and physical peak
    distances (uint16 in 10m steps) in parallel via Numba using an exact 2-level
    block-max pyramid to skip DRAM bilinear reads that cannot beat max_slope.
    """
    h, w = dem.shape
    h_m1 = float(h - 1)
    w_m1 = float(w - 1)
    n_obs = obs_lats.shape[0]
    n_azi = cos_az.shape[0]
    n_dist = dists.shape[0]

    deg_per_row = (dem_lat_max - dem_lat_min) / float(h)
    deg_per_col = (dem_lon_max - dem_lon_min) / float(w)
    inv_deg_per_row = 1.0 / deg_per_row
    inv_deg_per_col = 1.0 / deg_per_col
    deg_to_rad = math.pi / 180.0
    rad_to_deg = 180.0 / math.pi

    curv_drop = np.empty(n_dist, dtype=np.float32)
    inv_dists = np.empty(n_dist, dtype=np.float32)
    for k in range(n_dist):
        d = float(dists[k])
        curv_drop[k] = np.float32(curv_factor * d * d)
        inv_dists[k] = np.float32(1.0 / d)

    elevations = np.empty(n_obs, dtype=np.float32)
    horizons = np.empty((n_obs, n_azi), dtype=np.float32)
    horizon_dists = np.empty((n_obs, n_azi), dtype=np.uint16)

    gmax_f = np.float32(global_dem_max)
    h_m1_f = np.float32(h - 1)
    w_m1_f = np.float32(w - 1)
    zero_f = np.float32(0.0)
    eps_z = np.float32(1e-3)

    for i in prange(n_obs):
        lat = obs_lats[i]
        lon = obs_lons[i]

        obs_row_d = (dem_lat_max - lat) * inv_deg_per_row - 0.5
        obs_col_d = (lon - dem_lon_min) * inv_deg_per_col - 0.5

        ground_z = sample_dem_bilinear(dem, obs_row_d, obs_col_d, h, w)
        elevations[i] = np.float32(ground_z)
        obs_z = np.float32(ground_z + eye_height_m)
        obs_row = np.float32(obs_row_d)
        obs_col = np.float32(obs_col_d)

        cos_lat = math.cos(lat * deg_to_rad)
        m_to_row = -inv_deg_per_row / METERS_PER_DEG_LAT
        m_to_col = inv_deg_per_col / (METERS_PER_DEG_LAT * cos_lat)

        for a in range(n_azi):
            dr_per_m = np.float32(cos_az[a] * m_to_row)
            dc_per_m = np.float32(sin_az[a] * m_to_col)

            max_slope = np.float32(-1e9)
            best_dist_m = np.float32(0.0)

            for k in range(n_dist):
                d = dists[k]
                cd = curv_drop[k]
                z_needed = obs_z + max_slope * d + cd

                if max_slope >= zero_f and z_needed >= gmax_f:
                    break

                r = obs_row + d * dr_per_m
                c = obs_col + d * dc_per_m

                if r < zero_f or r >= h_m1_f or c < zero_f or c >= w_m1_f:
                    break

                r0 = int(r)
                c0 = int(c)
                z_thresh = z_needed - eps_z

                if b64_max[r0 >> 6, c0 >> 6] <= z_thresh:
                    continue
                if b16_max[r0 >> 4, c0 >> 4] <= z_thresh:
                    continue

                fr = r - np.float32(r0)
                fc = c - np.float32(c0)
                v00 = dem[r0, c0]
                v01 = dem[r0, c0 + 1]
                v10 = dem[r0 + 1, c0]
                v11 = dem[r0 + 1, c0 + 1]
                top = v00 + fc * (v01 - v00)
                bot = v10 + fc * (v11 - v10)
                z = top + fr * (bot - top)

                if z > z_needed:
                    slope = (z - obs_z - cd) * inv_dists[k]
                    if slope > max_slope:
                        max_slope = slope
                        best_dist_m = d

            horizons[i, a] = np.float32(math.atan(float(max_slope)) * rad_to_deg)
            d10 = int(float(best_dist_m) * 0.1 + 0.5)
            if d10 < 0:
                d10 = 0
            elif d10 > 65535:
                d10 = 65535
            horizon_dists[i, a] = np.uint16(d10)

    return elevations, horizons, horizon_dists


MAX_DEM_SUB_RIDGES = 4


@njit(parallel=True, fastmath=True, cache=True)
def compute_horizons_subridges_numba(
    dem: np.ndarray,
    b16_max: np.ndarray,
    b64_max: np.ndarray,
    global_dem_max: float,
    dem_lat_min: float,
    dem_lat_max: float,
    dem_lon_min: float,
    dem_lon_max: float,
    obs_lats: np.ndarray,
    obs_lons: np.ndarray,
    cos_az: np.ndarray,
    sin_az: np.ndarray,
    dists: np.ndarray,
    eye_height_m: float,
    curv_factor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute 360-degree main horizon profiles AND up to 4 visible sub-horizon
    occlusion ridge crests per ray `(sub_elevs, sub_dists)`.

    Along each near-to-far ray, every running-maximum slope plateau that is
    subsequently overtaken by a significantly farther ridge crest corresponds
    to an unoccluded foreground/midground ridge silhouette below the main
    horizon. Results are sorted farthest-to-nearest per azimuth bin.
    """
    h, w = dem.shape
    n_obs = obs_lats.shape[0]
    n_azi = cos_az.shape[0]
    n_dist = dists.shape[0]
    max_sub = 4

    deg_per_row = (dem_lat_max - dem_lat_min) / float(h)
    deg_per_col = (dem_lon_max - dem_lon_min) / float(w)
    inv_deg_per_row = 1.0 / deg_per_row
    inv_deg_per_col = 1.0 / deg_per_col
    deg_to_rad = math.pi / 180.0
    rad_to_deg = 180.0 / math.pi

    curv_drop = np.empty(n_dist, dtype=np.float32)
    inv_dists = np.empty(n_dist, dtype=np.float32)
    for k in range(n_dist):
        d = float(dists[k])
        curv_drop[k] = np.float32(curv_factor * d * d)
        inv_dists[k] = np.float32(1.0 / d)

    elevations = np.empty(n_obs, dtype=np.float32)
    horizons = np.empty((n_obs, n_azi), dtype=np.float32)
    horizon_dists = np.empty((n_obs, n_azi), dtype=np.uint16)
    sub_elevs = np.full((n_obs, n_azi, max_sub), np.float32(-999.0), dtype=np.float32)
    sub_dists = np.zeros((n_obs, n_azi, max_sub), dtype=np.uint16)

    gmax_f = np.float32(global_dem_max)
    h_m1_f = np.float32(h - 1)
    w_m1_f = np.float32(w - 1)
    zero_f = np.float32(0.0)
    eps_z = np.float32(1e-3)
    min_sub_dist_f = np.float32(180.0)
    min_gap_abs_f = np.float32(260.0)
    min_gap_rel_f = np.float32(0.24)
    min_below_hor_f = np.float32(0.30)

    for i in prange(n_obs):
        lat = obs_lats[i]
        lon = obs_lons[i]

        obs_row_d = (dem_lat_max - lat) * inv_deg_per_row - 0.5
        obs_col_d = (lon - dem_lon_min) * inv_deg_per_col - 0.5

        ground_z = sample_dem_bilinear(dem, obs_row_d, obs_col_d, h, w)
        elevations[i] = np.float32(ground_z)
        obs_z = np.float32(ground_z + eye_height_m)
        obs_row = np.float32(obs_row_d)
        obs_col = np.float32(obs_col_d)

        cos_lat = math.cos(lat * deg_to_rad)
        m_to_row = -inv_deg_per_row / METERS_PER_DEG_LAT
        m_to_col = inv_deg_per_col / (METERS_PER_DEG_LAT * cos_lat)

        cand_elev = np.empty(16, dtype=np.float32)
        cand_dist = np.empty(16, dtype=np.float32)
        cand_jump = np.empty(16, dtype=np.float32)

        for a in range(n_azi):
            dr_per_m = np.float32(cos_az[a] * m_to_row)
            dc_per_m = np.float32(sin_az[a] * m_to_col)

            max_slope = np.float32(-1e9)
            best_dist_m = np.float32(0.0)
            n_cand = 0

            for k in range(n_dist):
                d = dists[k]
                cd = curv_drop[k]
                z_needed = obs_z + max_slope * d + cd

                if max_slope >= zero_f and z_needed >= gmax_f:
                    break

                r = obs_row + d * dr_per_m
                c = obs_col + d * dc_per_m

                if r < zero_f or r >= h_m1_f or c < zero_f or c >= w_m1_f:
                    break

                r0 = int(r)
                c0 = int(c)
                z_thresh = z_needed - eps_z

                if b64_max[r0 >> 6, c0 >> 6] <= z_thresh:
                    continue
                if b16_max[r0 >> 4, c0 >> 4] <= z_thresh:
                    continue

                fr = r - np.float32(r0)
                fc = c - np.float32(c0)
                v00 = dem[r0, c0]
                v01 = dem[r0, c0 + 1]
                v10 = dem[r0 + 1, c0]
                v11 = dem[r0 + 1, c0 + 1]
                top = v00 + fc * (v01 - v00)
                bot = v10 + fc * (v11 - v10)
                z = top + fr * (bot - top)

                if z > z_needed:
                    slope = (z - obs_z - cd) * inv_dists[k]
                    if slope > max_slope:
                        if best_dist_m >= min_sub_dist_f:
                            gap_m = d - best_dist_m
                            min_gap = min_gap_abs_f
                            rel_gap = min_gap_rel_f * best_dist_m
                            if rel_gap > min_gap:
                                min_gap = rel_gap
                            if gap_m >= min_gap:
                                j_score = gap_m / (best_dist_m + np.float32(500.0))
                                if n_cand < 16:
                                    cand_elev[n_cand] = max_slope
                                    cand_dist[n_cand] = best_dist_m
                                    cand_jump[n_cand] = j_score
                                    n_cand += 1
                                else:
                                    min_j = 0
                                    for j in range(1, 16):
                                        if cand_jump[j] < cand_jump[min_j]:
                                            min_j = j
                                    if j_score > cand_jump[min_j]:
                                        cand_elev[min_j] = max_slope
                                        cand_dist[min_j] = best_dist_m
                                        cand_jump[min_j] = j_score
                        max_slope = slope
                        best_dist_m = d

            hor_deg = np.float32(math.atan(float(max_slope)) * rad_to_deg)
            horizons[i, a] = hor_deg
            d10 = int(float(best_dist_m) * 0.1 + 0.5)
            if d10 < 0:
                d10 = 0
            elif d10 > 65535:
                d10 = 65535
            horizon_dists[i, a] = np.uint16(d10)

            valid_c = 0
            for j in range(n_cand):
                c_deg = np.float32(math.atan(float(cand_elev[j])) * rad_to_deg)
                if hor_deg - c_deg >= min_below_hor_f:
                    cand_elev[valid_c] = c_deg
                    cand_dist[valid_c] = cand_dist[j]
                    cand_jump[valid_c] = cand_jump[j]
                    valid_c += 1

            if valid_c > max_sub:
                for s_i in range(max_sub):
                    best_j = s_i
                    for j in range(s_i + 1, valid_c):
                        if cand_jump[j] > cand_jump[best_j]:
                            best_j = j
                    if best_j != s_i:
                        te = cand_elev[s_i]
                        cand_elev[s_i] = cand_elev[best_j]
                        cand_elev[best_j] = te
                        td = cand_dist[s_i]
                        cand_dist[s_i] = cand_dist[best_j]
                        cand_dist[best_j] = td
                        tj = cand_jump[s_i]
                        cand_jump[s_i] = cand_jump[best_j]
                        cand_jump[best_j] = tj
                valid_c = max_sub

            for s_i in range(valid_c):
                for j in range(s_i + 1, valid_c):
                    if cand_dist[j] > cand_dist[s_i]:
                        te = cand_elev[s_i]
                        cand_elev[s_i] = cand_elev[j]
                        cand_elev[j] = te
                        td = cand_dist[s_i]
                        cand_dist[s_i] = cand_dist[j]
                        cand_dist[j] = td

            for s_i in range(valid_c):
                sub_elevs[i, a, s_i] = cand_elev[s_i]
                sd10 = int(float(cand_dist[s_i]) * 0.1 + 0.5)
                if sd10 < 0:
                    sd10 = 0
                elif sd10 > 65535:
                    sd10 = 65535
                sub_dists[i, a, s_i] = np.uint16(sd10)

    return elevations, horizons, horizon_dists, sub_elevs, sub_dists


def chunk_has_land_tiles(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    cache_dir: Path,
) -> bool:
    """Return True if at least one Copernicus DEM tile overlaps the chunk interior."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    lat_start = math.floor(lat_min)
    lat_end = math.floor(max(lat_min, lat_max - 1e-9))
    lon_start = math.floor(lon_min)
    lon_end = math.floor(max(lon_min, lon_max - 1e-9))
    for lat_f in range(lat_start, lat_end + 1):
        for lon_f in range(lon_start, lon_end + 1):
            if download_tile(lat_f, lon_f, cache_dir) is not None:
                return True
    return False


def check_chunk_horizon_visibility(
    dem: np.ndarray,
    d_lat_min: float,
    d_lat_max: float,
    d_lon_min: float,
    d_lon_max: float,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    max_dist_km: float = 65.0,
    refraction_k: float = 0.13,
    min_relief_deg: float = 1.5,
    min_chunk_relief_m: float = 50.0,
) -> tuple[int, float, float]:
    """
    Evaluate whether a chunk can safely be skipped as open ocean or flat terrain.

    Computes a strict mathematical upper bound on the maximum achievable horizon
    elevation angle from `chunk_min_elev` to every surrounding DEM block within
    `max_dist_km` (including Earth curvature and refraction). A chunk is skipped
    as `EXIT_FLAT_TERRAIN` only when both this upper bound is below
    `min_relief_deg` AND its internal elevation span is below `min_chunk_relief_m`.

    Returns `(exit_code, max_possible_angle_deg, chunk_span_m)` where exit_code
    is 0 (keep), EXIT_OPEN_OCEAN, or EXIT_FLAT_TERRAIN.
    """
    h, w = dem.shape
    deg_per_row = (d_lat_max - d_lat_min) / float(h)
    deg_per_col = (d_lon_max - d_lon_min) / float(w)

    r_ch0 = max(0, min(h - 1, int(math.floor((d_lat_max - lat_max) / deg_per_row))))
    r_ch1 = max(r_ch0 + 1, min(h, int(math.ceil((d_lat_max - lat_min) / deg_per_row))))
    c_ch0 = max(0, min(w - 1, int(math.floor((lon_min - d_lon_min) / deg_per_col))))
    c_ch1 = max(c_ch0 + 1, min(w, int(math.ceil((lon_max - d_lon_min) / deg_per_col))))

    chunk_dem = dem[r_ch0:r_ch1, c_ch0:c_ch1]
    if float(np.max(np.abs(chunk_dem))) <= 0.5:
        return EXIT_OPEN_OCEAN, 0.0, 0.0

    chunk_min = float(np.min(chunk_dem))
    chunk_max = float(np.max(chunk_dem))
    chunk_span = chunk_max - chunk_min

    if min_chunk_relief_m <= 0.0 or min_relief_deg <= 0.0:
        return 0, 90.0, chunk_span

    if chunk_span >= min_chunk_relief_m:
        return 0, 90.0, chunk_span

    lat_mid = 0.5 * (lat_min + lat_max)
    cos_mid = max(0.05, math.cos(math.radians(lat_mid)))
    m_per_row = deg_per_row * METERS_PER_DEG_LAT
    m_per_col = deg_per_col * METERS_PER_DEG_LAT * cos_mid
    max_dist_m = max_dist_km * 1000.0
    curv_factor = (1.0 - refraction_k) / (2.0 * R_EARTH_M)

    blk = 256
    ph = ((h + blk - 1) // blk) * blk
    pw = ((w + blk - 1) // blk) * blk
    if ph != h or pw != w:
        dem_p = np.pad(dem, ((0, ph - h), (0, pw - w)), mode="edge")
    else:
        dem_p = dem
    bmax = dem_p.reshape(ph // blk, blk, pw // blk, blk).max(axis=(1, 3))
    nb_r, nb_c = bmax.shape

    best_ang = math.degrees(math.atan(chunk_span / 500.0)) if chunk_span > 0.0 else 0.0
    for br in range(nb_r):
        br0 = br * blk
        br1 = min(h, br0 + blk)
        dr_px = max(0, r_ch0 - br1, br0 - r_ch1)
        dy_m = dr_px * m_per_row
        if dy_m > max_dist_m:
            continue
        for bc in range(nb_c):
            bc0 = bc * blk
            bc1 = min(w, bc0 + blk)
            dc_px = max(0, c_ch0 - bc1, bc0 - c_ch1)
            dx_m = dc_px * m_per_col
            d_min_m = math.hypot(dy_m, dx_m)
            if d_min_m > max_dist_m:
                continue
            d_eff = max(500.0, d_min_m)
            dz = float(bmax[br, bc]) - chunk_min - curv_factor * d_eff * d_eff
            if dz > 0.0:
                ang = math.degrees(math.atan(dz / d_eff))
                if ang > best_ang:
                    best_ang = ang

    if best_ang < min_relief_deg:
        return EXIT_FLAT_TERRAIN, best_ang, chunk_span
    return 0, best_ang, chunk_span


def load_offline_lakes_index(
    lakes_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Load sorted (lat_deg, lon_deg) arrays from the bundled offline lake index."""
    global _offline_lakes_cache, _offline_lakes_loaded
    if lakes_path is None and _offline_lakes_loaded:
        return _offline_lakes_cache

    target = lakes_path if lakes_path is not None else DEFAULT_LAKES_INDEX_PATH
    if not target.is_file():
        if lakes_path is None:
            _offline_lakes_loaded = True
            _offline_lakes_cache = None
        return None

    with np.load(str(target)) as zf:
        lats = zf["lat_e4"].astype(np.float64) * 1e-4
        lons = zf["lon_e4"].astype(np.float64) * 1e-4
    res = (lats, lons)
    if lakes_path is None:
        _offline_lakes_cache = res
        _offline_lakes_loaded = True
    return res


def filter_points_by_lakes(
    dem: np.ndarray,
    dem_lat_min: float,
    dem_lat_max: float,
    dem_lon_min: float,
    dem_lon_max: float,
    obs_lats: np.ndarray,
    obs_lons: np.ndarray,
    lake_filter: str = "off",
    max_dz_m: float = 0.05,
    min_area_km2: float = 0.25,
    min_elev_m: float = 1.0,
    lakes_index_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Hybrid 100%-offline lake proximity filter combining:
      Layer 1: Local Copernicus GLO-30 hydro-flattening (dz <= 0.05 m, >= 0.25 km^2, elev >= 1 m)
      Layer 2: Compact bundled offline GeoNames lake/reservoir index (mountain_lakes.npz)

    Keeps observer points within `1.5 km` (`shore`) or `5.0 km` (`visible`) of any
    Layer-1 water body or Layer-2 indexed lake.
    """
    n_total = len(obs_lats)
    mode = (lake_filter or "off").strip().lower()
    if mode == "off" or n_total == 0:
        return obs_lats, obs_lons, 0
    if mode not in LAKE_FILTER_RADII_KM:
        raise ValueError(f"Unsupported lake_filter: {lake_filter}")

    from scipy import ndimage

    radius_km = LAKE_FILTER_RADII_KM[mode]
    h, w = dem.shape
    deg_per_row = (dem_lat_max - dem_lat_min) / float(h)
    deg_per_col = (dem_lon_max - dem_lon_min) / float(w)

    lat_lo = float(np.min(obs_lats))
    lat_hi = float(np.max(obs_lats))
    lon_lo = float(np.min(obs_lons))
    lon_hi = float(np.max(obs_lons))
    lat_mid = 0.5 * (lat_lo + lat_hi)
    cos_mid = max(0.05, math.cos(math.radians(lat_mid)))
    m_per_row = deg_per_row * METERS_PER_DEG_LAT
    m_per_col = deg_per_col * METERS_PER_DEG_LAT * cos_mid

    pad_m = (radius_km + 2.0) * 1000.0
    pad_r = int(math.ceil(pad_m / m_per_row)) + 4
    pad_c = int(math.ceil(pad_m / m_per_col)) + 4

    obs_r = (dem_lat_max - obs_lats) / deg_per_row - 0.5
    obs_c = (obs_lons - dem_lon_min) / deg_per_col - 0.5

    r0 = max(0, int(math.floor(float(np.min(obs_r)))) - pad_r)
    r1 = min(h, int(math.ceil(float(np.max(obs_r)))) + pad_r + 1)
    c0 = max(0, int(math.floor(float(np.min(obs_c)))) - pad_c)
    c1 = min(w, int(math.ceil(float(np.max(obs_c)))) + pad_c + 1)

    sub = dem[r0:r1, c0:c1]
    sh, sw = sub.shape
    sub_lat_max = dem_lat_max - r0 * deg_per_row
    sub_lat_min = dem_lat_max - r1 * deg_per_row
    sub_lon_min = dem_lon_min + c0 * deg_per_col
    sub_lon_max = dem_lon_min + c1 * deg_per_col

    # Layer 1: Copernicus GLO-30 hydro-flattening detection
    px_area_km2 = (m_per_row * m_per_col) / 1e6
    loc_max = ndimage.maximum_filter(sub, size=3, mode="nearest")
    loc_min = ndimage.minimum_filter(sub, size=3, mode="nearest")
    flat = (sub >= min_elev_m) & ((loc_max - loc_min) <= max_dz_m)

    lake_mask = np.zeros((sh, sw), dtype=np.bool_)
    if np.any(flat):
        labels, n_comp = ndimage.label(flat)
        if n_comp > 0:
            counts = np.bincount(labels.ravel())
            counts[0] = 0
            min_px = max(4, int(math.ceil(min_area_km2 / max(1e-9, px_area_km2))))
            keep_ids = np.flatnonzero(counts >= min_px)
            if len(keep_ids) > 0:
                keep_lut = np.zeros(n_comp + 1, dtype=np.bool_)
                keep_lut[keep_ids] = True
                lake_mask = keep_lut[labels]

    # Downsample mask to ~90 m blocks for fast Euclidean distance transform
    blk = 3 if (sh * sw > 2_000_000) else 1
    if blk > 1:
        ph = ((sh + blk - 1) // blk) * blk
        pw = ((sw + blk - 1) // blk) * blk
        if ph != sh or pw != sw:
            lm_p = np.pad(lake_mask, ((0, ph - sh), (0, pw - sw)), mode="constant", constant_values=False)
        else:
            lm_p = lake_mask
        coarse_mask = lm_p.reshape(ph // blk, blk, pw // blk, blk).any(axis=(1, 3))
    else:
        coarse_mask = lake_mask.copy()

    cm_h, cm_w = coarse_mask.shape
    blk_m_r = m_per_row * blk
    blk_m_c = m_per_col * blk

    # Layer 2: Merge bundled offline GeoNames lakes inside the padded sub-window
    idx_data = load_offline_lakes_index(lakes_index_path)
    if idx_data is not None:
        all_la, all_lo = idx_data
        i0 = int(np.searchsorted(all_la, sub_lat_min, side="left"))
        i1 = int(np.searchsorted(all_la, sub_lat_max, side="right"))
        if i1 > i0:
            cand_la = all_la[i0:i1]
            cand_lo = all_lo[i0:i1]
            in_lon = (cand_lo >= sub_lon_min) & (cand_lo <= sub_lon_max)
            if np.any(in_lon):
                l_la = cand_la[in_lon]
                l_lo = cand_lo[in_lon]
                lr = np.clip((((dem_lat_max - l_la) / deg_per_row - 0.5 - r0) / blk).astype(np.int64), 0, cm_h - 1)
                lc = np.clip((((l_lo - dem_lon_min) / deg_per_col - 0.5 - c0) / blk).astype(np.int64), 0, cm_w - 1)
                coarse_mask[lr, lc] = True

    if not np.any(coarse_mask):
        return obs_lats[:0], obs_lons[:0], n_total

    dist_m = ndimage.distance_transform_edt(~coarse_mask, sampling=(blk_m_r, blk_m_c))
    or_b = np.clip(((obs_r - r0) / blk).astype(np.int64), 0, cm_h - 1)
    oc_b = np.clip(((obs_c - c0) / blk).astype(np.int64), 0, cm_w - 1)
    tol_m = 0.5 * math.hypot(blk_m_r, blk_m_c)
    keep = dist_m[or_b, oc_b] <= (radius_km * 1000.0 + tol_m)

    skipped = n_total - int(np.sum(keep))
    return obs_lats[keep], obs_lons[keep], skipped


def compute_index_from_dem(
    dem: np.ndarray,
    b16_max: np.ndarray,
    b64_max: np.ndarray,
    global_dem_max: float,
    d_lat_min: float,
    d_lat_max: float,
    d_lon_min: float,
    d_lon_max: float,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    grid_step_m: float,
    max_dist_km: float = 65.0,
    azi_steps: int = 720,
    eye_height_m: float = 2.0,
    refraction_k: float = 0.13,
    max_slope_deg: float = 48.0,
    vantage: str = "any",
    lake_filter: str = "off",
    polygon_file: Path | None = None,
    compute_sub_ridges: bool = False,
) -> tuple[int, dict[str, np.ndarray] | None]:
    """Compute observer horizons in-memory against an already-loaded DEM mosaic and pyramid."""
    obs_lats, obs_lons = build_observer_grid(lat_min, lat_max, lon_min, lon_max, grid_step_m)
    if polygon_file is not None and polygon_file.is_file():
        obs_lats, obs_lons, _ = filter_points_by_polygon(obs_lats, obs_lons, polygon_file)
        if len(obs_lats) == 0:
            return EXIT_OUTSIDE_POLYGON, None

    if lake_filter != "off":
        obs_lats, obs_lons, _ = filter_points_by_lakes(
            dem, d_lat_min, d_lat_max, d_lon_min, d_lon_max, obs_lats, obs_lons, lake_filter=lake_filter
        )
        if len(obs_lats) == 0:
            return EXIT_LAKE_EMPTY, None

    if vantage != "any":
        rel_elevs, _ = compute_observer_relative_elevation(
            dem, d_lat_min, d_lat_max, d_lon_min, d_lon_max, obs_lats, obs_lons
        )
        obs_lats, obs_lons, _ = filter_points_by_vantage(obs_lats, obs_lons, rel_elevs, vantage)
        if len(obs_lats) == 0:
            return EXIT_VANTAGE_EMPTY, None

    if 0.0 < max_slope_deg < 90.0:
        slopes_deg = compute_observer_slopes_numba(
            dem, d_lat_min, d_lat_max, d_lon_min, d_lon_max, obs_lats, obs_lons
        )
        obs_lats, obs_lons, _, _ = filter_points_by_slope(
            obs_lats, obs_lons, slopes_deg, float(max_slope_deg)
        )

    azimuths = np.linspace(0.0, 360.0, azi_steps, endpoint=False, dtype=np.float32)
    az_rad = np.deg2rad(azimuths).astype(np.float64)
    cos_az = np.cos(az_rad)
    sin_az = np.sin(az_rad)
    dists = build_ray_distances(max_dist_km * 1000.0)
    curv_factor = (1.0 - refraction_k) / (2.0 * R_EARTH_M)

    sub_elevs_f32: np.ndarray | None = None
    sub_dists_u16: np.ndarray | None = None
    if compute_sub_ridges:
        elevations, horizons_f32, horizon_dists_u16, sub_elevs_f32, sub_dists_u16 = (
            compute_horizons_subridges_numba(
                dem,
                b16_max,
                b64_max,
                global_dem_max,
                d_lat_min,
                d_lat_max,
                d_lon_min,
                d_lon_max,
                obs_lats,
                obs_lons,
                cos_az,
                sin_az,
                dists,
                float(eye_height_m),
                float(curv_factor),
            )
        )
    else:
        elevations, horizons_f32, horizon_dists_u16 = compute_horizons_numba(
            dem,
            b16_max,
            b64_max,
            global_dem_max,
            d_lat_min,
            d_lat_max,
            d_lon_min,
            d_lon_max,
            obs_lats,
            obs_lons,
            cos_az,
            sin_az,
            dists,
            float(eye_height_m),
            float(curv_factor),
        )

    payload = dict(
        lats=obs_lats.astype(np.float64),
        lons=obs_lons.astype(np.float64),
        elevations=elevations.astype(np.float32),
        horizons=horizons_f32.astype(np.float16),
        horizon_dists=horizon_dists_u16,
        azimuths=azimuths,
        bbox=np.array([lat_min, lat_max, lon_min, lon_max], dtype=np.float64),
        grid_step_m=np.float32(grid_step_m),
        max_dist_km=np.float32(max_dist_km),
        eye_height_m=np.float32(eye_height_m),
        refraction_k=np.float32(refraction_k),
    )
    if sub_elevs_f32 is not None and sub_dists_u16 is not None:
        payload["sub_elevs"] = sub_elevs_f32
        payload["sub_dists"] = sub_dists_u16
    return 0, payload


def build_or_load_coarse_index(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    grid_step_m: float,
    cache_dir: Path,
    max_dist_km: float = 65.0,
    azi_steps: int = 720,
    eye_height_m: float = 2.0,
    refraction_k: float = 0.13,
    max_slope_deg: float = 0.0,
    vantage: str = "any",
    lake_filter: str = "off",
    min_chunk_relief_m: float = 50.0,
    min_relief_deg: float = 1.5,
    max_cache_mb: float = 4096.0,
    polygon_file: Path | None = None,
    on_status=None,
) -> tuple[int, Path | None, bool]:
    """
    Return `(exit_code, index_npz_path, cache_hit)` using disk caching inside `cache_dir`.
    Reuses existing `coarse_idx_<hash>.npz` entries and enforces the LRU limit across
    both GeoTIFF tiles and coarse index archives.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = compute_coarse_cache_key(
        lat_min,
        lat_max,
        lon_min,
        lon_max,
        grid_step_m,
        max_dist_km,
        azi_steps,
        eye_height_m,
        refraction_k,
        max_slope_deg,
        vantage,
        min_chunk_relief_m,
        polygon_file=polygon_file,
        min_relief_deg=min_relief_deg,
        lake_filter=lake_filter,
    )
    cpath = coarse_cache_path(cache_dir, key)
    if cpath.is_file() and cpath.stat().st_size > 0:
        try:
            with np.load(str(cpath)) as zf:
                if "horizons" in zf and "lats" in zf:
                    touch_tile(cpath)
                    if on_status:
                        on_status("Reusing cached coarse horizon index...")
                    return 0, cpath, True
        except Exception:
            try:
                cpath.unlink()
            except OSError:
                pass

    obs_lats, obs_lons = build_observer_grid(lat_min, lat_max, lon_min, lon_max, grid_step_m)
    if polygon_file is not None and polygon_file.is_file():
        obs_lats, obs_lons, _ = filter_points_by_polygon(obs_lats, obs_lons, polygon_file)
        if len(obs_lats) == 0:
            return EXIT_OUTSIDE_POLYGON, None, False

    if not chunk_has_land_tiles(lat_min, lat_max, lon_min, lon_max, cache_dir):
        return EXIT_OPEN_OCEAN, None, False

    max_dist_m = max_dist_km * 1000.0
    lat_extreme = max(abs(lat_min), abs(lat_max))
    cos_extreme = max(0.1, math.cos(math.radians(lat_extreme)))
    buf_lat = (max_dist_m / METERS_PER_DEG_LAT) + 0.01
    buf_lon = (max_dist_m / (METERS_PER_DEG_LAT * cos_extreme)) + 0.01

    dem_lat_min = max(-89.99, lat_min - buf_lat)
    dem_lat_max = min(89.99, lat_max + buf_lat)
    dem_lon_min = max(-179.99, lon_min - buf_lon)
    dem_lon_max = min(179.99, lon_max + buf_lon)

    if on_status:
        on_status("Loading Copernicus DEM tiles...")
    try:
        dem, d_lat_min, d_lat_max, d_lon_min, d_lon_max = load_dem_mosaic(
            dem_lat_min,
            dem_lat_max,
            dem_lon_min,
            dem_lon_max,
            cache_dir,
            max_cache_mb=max_cache_mb,
        )
    except OpenOceanAreaError:
        return EXIT_OPEN_OCEAN, None, False

    vis_rc, _, _ = check_chunk_horizon_visibility(
        dem,
        d_lat_min,
        d_lat_max,
        d_lon_min,
        d_lon_max,
        lat_min,
        lat_max,
        lon_min,
        lon_max,
        max_dist_km=max_dist_km,
        refraction_k=refraction_k,
        min_relief_deg=min_relief_deg,
        min_chunk_relief_m=min_chunk_relief_m,
    )
    if vis_rc != 0:
        return vis_rc, None, False

    if on_status:
        on_status("Computing 360° horizon profiles...")

    b16_max, b64_max, global_dem_max = build_dem_max_pyramid_numba(dem)
    rc, payload = compute_index_from_dem(
        dem,
        b16_max,
        b64_max,
        global_dem_max,
        d_lat_min,
        d_lat_max,
        d_lon_min,
        d_lon_max,
        lat_min,
        lat_max,
        lon_min,
        lon_max,
        grid_step_m,
        max_dist_km=max_dist_km,
        azi_steps=azi_steps,
        eye_height_m=eye_height_m,
        refraction_k=refraction_k,
        max_slope_deg=max_slope_deg,
        vantage=vantage,
        lake_filter=lake_filter,
        polygon_file=polygon_file,
    )
    del dem, b16_max, b64_max
    if rc != 0 or payload is None:
        return rc, None, False

    save_index_npz_fast(cpath, payload, compresslevel=1)
    touch_tile(cpath)
    enforce_cache_limit(cache_dir, max_cache_mb=max_cache_mb, protect={cpath})
    return 0, cpath, False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 2: Download Copernicus DEM 30m tiles and compute 360-degree "
            "horizon profiles on a regular grid with Numba."
        )
    )
    parser.add_argument("--lat-min", type=float, required=True, help="South latitude bound (degrees).")
    parser.add_argument("--lat-max", type=float, required=True, help="North latitude bound (degrees).")
    parser.add_argument("--lon-min", type=float, required=True, help="West longitude bound (degrees).")
    parser.add_argument("--lon-max", type=float, required=True, help="East longitude bound (degrees).")
    parser.add_argument(
        "--grid-step",
        type=float,
        default=500.0,
        help="Grid spacing in meters between observer points (default: 500).",
    )
    parser.add_argument(
        "--max-dist",
        type=float,
        default=65.0,
        help="Maximum viewing distance in kilometers (default: 65).",
    )
    parser.add_argument(
        "--azi-steps",
        type=int,
        default=720,
        help="Number of azimuth bins around 360 degrees (default: 720 = 0.5 deg step).",
    )
    parser.add_argument(
        "--eye-height",
        type=float,
        default=2.0,
        help="Observer eye height above terrain in meters (default: 2.0).",
    )
    parser.add_argument(
        "--refraction",
        type=float,
        default=0.13,
        help="Atmospheric refraction coefficient k (default: 0.13; 0.0 = pure geometry).",
    )
    parser.add_argument(
        "--max-slope",
        type=float,
        default=48.0,
        help=(
            "Skip steep cliff/flank grid points steeper than this local terrain slope "
            "in degrees (default: 48.0; 0 disables). Auto-relaxes if >90%% are steeper."
        ),
    )
    parser.add_argument(
        "--vantage",
        type=str,
        choices=VANTAGE_CHOICES,
        default="any",
        help=(
            "Optional topographic position filter using 2.5 km local relative elevation (TPI): "
            "any (default), valley (<=0.40), slope (0.22..0.92), or ridge (>=0.60)."
        ),
    )
    parser.add_argument(
        "--lake-filter",
        type=str,
        choices=LAKE_FILTER_CHOICES,
        default="off",
        help=(
            "Optional 100%%-offline hybrid lake proximity filter: "
            "off (default), shore (<=1.5 km from lake), or visible (<=5.0 km from lake)."
        ),
    )
    parser.add_argument(
        "--min-chunk-relief",
        type=float,
        default=50.0,
        help=(
            "Enable safe horizon-visibility flat-skip for flat chunks (< threshold m internal span "
            "and < --min-relief-deg max visible horizon angle) with exit code 3 (default: 50.0; 0 disables)."
        ),
    )
    parser.add_argument(
        "--min-relief-deg",
        type=float,
        default=1.5,
        help="Minimum visible horizon elevation angle (deg) for safe flat-chunk skipping (default: 1.5).",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="dem_cache",
        help="Local cache folder for downloaded DEM GeoTIFF tiles (default: dem_cache).",
    )
    parser.add_argument(
        "--max-cache-mb",
        type=float,
        default=4096.0,
        help="Maximum disk cache size in MB for dem_cache/ using LRU eviction (default: 4096 = 4 GB).",
    )
    parser.add_argument(
        "--polygon-file",
        type=str,
        default=None,
        help="Optional GeoJSON Polygon/MultiPolygon file to keep only observer points inside the boundary.",
    )
    parser.add_argument(
        "--use-index-cache",
        action="store_true",
        help="Reuse or store the computed horizon index inside --cache-dir under the LRU cache limit.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="dem_index.npz",
        help="Output path for the compressed horizon index (default: dem_index.npz).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.lat_min >= args.lat_max:
        print("Error: --lat-min must be smaller than --lat-max.", file=sys.stderr)
        return 1
    if args.lon_min >= args.lon_max:
        print("Error: --lon-min must be smaller than --lon-max.", file=sys.stderr)
        return 1
    if args.grid_step <= 0 or args.max_dist <= 0 or args.azi_steps < 36:
        print("Error: --grid-step, --max-dist, and --azi-steps must be valid positive numbers.", file=sys.stderr)
        return 1

    t_total = time.perf_counter()
    cache_dir = Path(args.cache_dir)
    out_path = Path(args.output)
    poly_path = Path(args.polygon_file) if args.polygon_file else None

    if args.use_index_cache:
        rc, cached_npz, hit = build_or_load_coarse_index(
            args.lat_min,
            args.lat_max,
            args.lon_min,
            args.lon_max,
            args.grid_step,
            cache_dir,
            max_dist_km=args.max_dist,
            azi_steps=args.azi_steps,
            eye_height_m=args.eye_height,
            refraction_k=args.refraction,
            max_slope_deg=args.max_slope,
            vantage=args.vantage,
            lake_filter=args.lake_filter,
            min_chunk_relief_m=args.min_chunk_relief,
            min_relief_deg=args.min_relief_deg,
            max_cache_mb=args.max_cache_mb,
            polygon_file=poly_path,
        )
        if rc != 0 or cached_npz is None:
            return rc
        if out_path.resolve() != cached_npz.resolve():
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.exists() or out_path.is_symlink():
                out_path.unlink()
            try:
                os.link(cached_npz, out_path)
            except OSError:
                import shutil
                shutil.copy2(cached_npz, out_path)
        tag = "cache hit" if hit else "computed & cached"
        size_mb = cached_npz.stat().st_size / (1024 * 1024)
        print(
            f"Saved      : {out_path} ({size_mb:.2f} MB, {tag}) | "
            f"total {time.perf_counter() - t_total:.2f}s",
            flush=True,
        )
        return 0

    max_dist_m = args.max_dist * 1000.0

    lat_extreme = max(abs(args.lat_min), abs(args.lat_max))
    cos_extreme = max(0.1, math.cos(math.radians(lat_extreme)))
    buf_lat = (max_dist_m / METERS_PER_DEG_LAT) + 0.01
    buf_lon = (max_dist_m / (METERS_PER_DEG_LAT * cos_extreme)) + 0.01

    dem_lat_min = max(-89.99, args.lat_min - buf_lat)
    dem_lat_max = min(89.99, args.lat_max + buf_lat)
    dem_lon_min = max(-179.99, args.lon_min - buf_lon)
    dem_lon_max = min(179.99, args.lon_max + buf_lon)

    print(
        f"Search box : lat [{args.lat_min:.4f}, {args.lat_max:.4f}], "
        f"lon [{args.lon_min:.4f}, {args.lon_max:.4f}]",
        flush=True,
    )
    print(
        f"Settings   : grid={args.grid_step:.0f}m, max_dist={args.max_dist:.1f}km, "
        f"azimuth={args.azi_steps} steps ({360.0 / args.azi_steps:.2f} deg), "
        f"eye_height={args.eye_height:.1f}m",
        flush=True,
    )

    obs_lats, obs_lons = build_observer_grid(
        args.lat_min, args.lat_max, args.lon_min, args.lon_max, args.grid_step
    )
    if args.polygon_file:
        poly_path = Path(args.polygon_file)
        if not poly_path.is_file():
            print(f"Error: polygon file not found: {poly_path}", file=sys.stderr)
            return 1
        n_before_poly = len(obs_lats)
        obs_lats, obs_lons, skipped_poly = filter_points_by_polygon(obs_lats, obs_lons, poly_path)
        if len(obs_lats) == 0:
            print(
                f"Skipped    : 0/{n_before_poly} grid points inside polygon boundary.",
                flush=True,
            )
            return EXIT_OUTSIDE_POLYGON
        pct_poly = 100.0 * skipped_poly / max(1, n_before_poly)
        print(
            f"Poly filt. : kept {len(obs_lats)}/{n_before_poly} points inside boundary "
            f"(excluded {pct_poly:.1f}% outside/sea)",
            flush=True,
        )

    t0 = time.perf_counter()
    try:
        dem, d_lat_min, d_lat_max, d_lon_min, d_lon_max = load_dem_mosaic(
            dem_lat_min,
            dem_lat_max,
            dem_lon_min,
            dem_lon_max,
            Path(args.cache_dir),
            max_cache_mb=args.max_cache_mb,
        )
    except OpenOceanAreaError as exc:
        print(f"Skipped    : {exc}", flush=True)
        return EXIT_OPEN_OCEAN

    dem_min = float(dem.min())
    dem_max = float(dem.max())
    dem_relief = dem_max - dem_min
    print(
        f"DEM loaded : {dem.shape[1]}x{dem.shape[0]} px "
        f"(elevation {dem_min:.0f}..{dem_max:.0f} m, span {dem_relief:.0f} m) in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )

    vis_rc, max_vis_ang, chunk_span = check_chunk_horizon_visibility(
        dem,
        d_lat_min,
        d_lat_max,
        d_lon_min,
        d_lon_max,
        args.lat_min,
        args.lat_max,
        args.lon_min,
        args.lon_max,
        max_dist_km=args.max_dist,
        refraction_k=args.refraction,
        min_relief_deg=args.min_relief_deg,
        min_chunk_relief_m=args.min_chunk_relief,
    )
    if vis_rc == EXIT_OPEN_OCEAN:
        print("Skipped    : Open ocean chunk (no inland terrain).", flush=True)
        return EXIT_OPEN_OCEAN
    if vis_rc == EXIT_FLAT_TERRAIN:
        print(
            f"Skipped    : Flat terrain (max visible horizon angle {max_vis_ang:.2f} deg < "
            f"{args.min_relief_deg:.1f} deg, internal span {chunk_span:.1f} m).",
            flush=True,
        )
        return EXIT_FLAT_TERRAIN

    if args.lake_filter != "off":
        t_lk = time.perf_counter()
        n_before_lake = len(obs_lats)
        obs_lats, obs_lons, skipped_lake = filter_points_by_lakes(
            dem, d_lat_min, d_lat_max, d_lon_min, d_lon_max, obs_lats, obs_lons, lake_filter=args.lake_filter
        )
        lk_ms = (time.perf_counter() - t_lk) * 1000.0
        if len(obs_lats) == 0:
            print(
                f"Skipped    : 0/{n_before_lake} points matched lake filter '{args.lake_filter}' ({lk_ms:.1f} ms).",
                flush=True,
            )
            return EXIT_LAKE_EMPTY
        pct_lk = 100.0 * skipped_lake / max(1, n_before_lake)
        print(
            f"Lake filt. : {args.lake_filter} — kept {len(obs_lats)}/{n_before_lake} points "
            f"(filtered {pct_lk:.1f}%, {lk_ms:.1f} ms)",
            flush=True,
        )

    if args.vantage != "any":
        t_v = time.perf_counter()
        n_before_vantage = len(obs_lats)
        rel_elevs, _ = compute_observer_relative_elevation(
            dem, d_lat_min, d_lat_max, d_lon_min, d_lon_max, obs_lats, obs_lons
        )
        obs_lats, obs_lons, skipped_vantage = filter_points_by_vantage(
            obs_lats, obs_lons, rel_elevs, args.vantage
        )
        v_ms = (time.perf_counter() - t_v) * 1000.0
        if len(obs_lats) == 0:
            print(
                f"Skipped    : 0/{n_before_vantage} points matched vantage '{args.vantage}' "
                f"({v_ms:.1f} ms).",
                flush=True,
            )
            return EXIT_VANTAGE_EMPTY
        pct_v = 100.0 * skipped_vantage / max(1, n_before_vantage)
        print(
            f"Vantage    : {args.vantage} — kept {len(obs_lats)}/{n_before_vantage} points "
            f"(filtered {pct_v:.1f}%, {v_ms:.1f} ms)",
            flush=True,
        )

    n_raw_pts = len(obs_lats)
    if args.max_slope > 0.0 and args.max_slope < 90.0:
        slopes_deg = compute_observer_slopes_numba(
            dem, d_lat_min, d_lat_max, d_lon_min, d_lon_max, obs_lats, obs_lons
        )
        obs_lats, obs_lons, eff_slope, skipped_steep = filter_points_by_slope(
            obs_lats, obs_lons, slopes_deg, float(args.max_slope)
        )
        if eff_slope >= 90.0:
            print(
                f"Slope filt.: >90% exceeded {args.max_slope:g} deg; disabled filter (kept all {n_raw_pts} points)",
                flush=True,
            )
        elif eff_slope > args.max_slope + 1e-6:
            print(
                f"Slope filt.: >90% exceeded {args.max_slope:g} deg; relaxed to {eff_slope:g} deg "
                f"(kept {len(obs_lats)}/{n_raw_pts} points)",
                flush=True,
            )
        else:
            pct = 100.0 * skipped_steep / max(1, n_raw_pts)
            print(
                f"Slope filt.: kept {len(obs_lats)}/{n_raw_pts} walkable points "
                f"(<= {eff_slope:g} deg, skipped {pct:.1f}% steep flanks)",
                flush=True,
            )
    azimuths = np.linspace(0.0, 360.0, args.azi_steps, endpoint=False, dtype=np.float32)
    az_rad = np.deg2rad(azimuths).astype(np.float64)
    cos_az = np.cos(az_rad)
    sin_az = np.sin(az_rad)
    dists = build_ray_distances(max_dist_m)
    curv_factor = (1.0 - args.refraction) / (2.0 * R_EARTH_M)

    print(
        f"Computing  : {len(obs_lats)} grid points x {args.azi_steps} azimuths "
        f"x {len(dists)} distance steps (Numba parallel, {get_num_threads()} threads)...",
        flush=True,
    )

    t_calc = time.perf_counter()
    b16_max, b64_max, global_dem_max = build_dem_max_pyramid_numba(dem)
    elevations, horizons_f32, horizon_dists_u16 = compute_horizons_numba(
        dem,
        b16_max,
        b64_max,
        global_dem_max,
        d_lat_min,
        d_lat_max,
        d_lon_min,
        d_lon_max,
        obs_lats,
        obs_lons,
        cos_az,
        sin_az,
        dists,
        float(args.eye_height),
        float(curv_factor),
    )
    calc_s = time.perf_counter() - t_calc
    rate = len(obs_lats) / max(calc_s, 1e-6)
    print(f"Finished   : {calc_s:.2f}s (~{rate:.1f} pts/s)", flush=True)

    out_path = Path(args.output)
    save_payload = dict(
        lats=obs_lats.astype(np.float64),
        lons=obs_lons.astype(np.float64),
        elevations=elevations.astype(np.float32),
        horizons=horizons_f32.astype(np.float16),
        horizon_dists=horizon_dists_u16,
        azimuths=azimuths,
        bbox=np.array([args.lat_min, args.lat_max, args.lon_min, args.lon_max], dtype=np.float64),
        grid_step_m=np.float32(args.grid_step),
        max_dist_km=np.float32(args.max_dist),
        eye_height_m=np.float32(args.eye_height),
        refraction_k=np.float32(args.refraction),
    )
    save_index_npz_fast(out_path, save_payload, compresslevel=1)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Saved      : {out_path} ({size_mb:.2f} MB) | "
        f"total {time.perf_counter() - t_total:.2f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
