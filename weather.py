"""The per-fire hourly weather cube (data/cases/<fire>/weather.zarr), and reading ERA5-Land.

Cube: float32 (T, 10, h, w), hourly from attrs['time_start'] (UTC), channels CUBE_CHANNELS. Winds are
components towards grid east (u) and grid north (v) of EPSG:3005. attrs['t_ign_hours'] is the ignition
time in hours from the first record. ERA5 (data/era5.zarr) is only read to build the fire weather codes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from fbp import settings as S
from fbp.grid import Grid, cell_centres, to_utc

ERA5_CHANNELS = ["t2m_c", "rh_pct", "u10_ms", "v10_ms", "wspd10_ms", "wdir10_from_deg", "precip_mm"]
CUBE_CHANNELS = ["u_ms", "v_ms", "t2m_c", "rh_pct", "precip_mm", "m1", "m10", "m100", "mlive_herb", "mlive_woody"]
ERA5_USE = ["t2m_c", "rh_pct", "u10_ms", "v10_ms", "precip_mm"]     # channels taken from era5.zarr
HOUR = pd.Timedelta(hours=1)
ERA5_EDGE_CLAMP_DEG = 1.0      # weather cells up to this far beyond the ERA5 download take its edge value


@dataclass
class WeatherCube:
    grid: Grid                  # weather grid (EPSG:3005)
    data: np.ndarray            # (T, C, h, w) float32 (a zarr array if loaded lazily)
    times: pd.DatetimeIndex     # UTC hours
    attrs: dict

    def channel(self, name: str) -> np.ndarray:
        return self.data[:, CUBE_CHANNELS.index(name)]


def load_weather(fire_id: str, cases_dir: str | Path = S.CASES_DIR, lazy: bool = False,
                 raw: bool = False) -> WeatherCube:
    """The fire's weather cube as the models use it. With ``S.GRASS_CURING == "cured"``
    live herbaceous moisture is replaced by ``S.GRASS_CURED_HERB`` (grass treated as
    cured; only grass has a live herb load in our crosswalk). ``raw=True`` (or ``lazy``)
    returns the stored values (GSI herb moisture) unchanged; ``attrs['live_herb']`` says which."""
    import zarr
    path = Path(cases_dir) / fire_id / "weather.zarr"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    arr = zarr.open_array(str(path), mode="r")
    attrs = dict(arr.attrs)
    times = pd.date_range(pd.Timestamp(attrs["time_start"]), periods=attrs["n_hours"], freq="h")
    if lazy:
        attrs["live_herb"] = "gsi (stored values; lazy load)"
        return WeatherCube(Grid.from_dict(attrs["grid"]), arr, times, attrs)
    data = np.asarray(arr[:])
    if S.GRASS_CURING == "cured" and not raw:
        data = data.copy()
        data[:, CUBE_CHANNELS.index("mlive_herb")] = np.float32(S.GRASS_CURED_HERB)
        attrs["live_herb"] = f"cured: fixed at {S.GRASS_CURED_HERB:.0%} (S.GRASS_CURING)"
    elif S.GRASS_CURING not in ("cured", "gsi"):
        raise ValueError(f"S.GRASS_CURING must be 'cured' or 'gsi', not {S.GRASS_CURING!r}")
    else:
        attrs["live_herb"] = "gsi (stored values)"
    return WeatherCube(Grid.from_dict(attrs["grid"]), data, times, attrs)


def grid_lonlat(grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """Lon/lat of cell centres, each (h, w)."""
    from pyproj import Transformer
    x, y = cell_centres(grid)
    lon, lat = Transformer.from_crs(grid.crs, 4326, always_xy=True).transform(x, y)
    return np.asarray(lon), np.asarray(lat)


def era5_coverage(era5_path: str | Path) -> tuple[pd.Timestamp, pd.Timestamp]:
    """(first hour, one past the last hour) of era5.zarr, UTC."""
    import zarr
    attrs = zarr.open_array(str(era5_path), mode="r").attrs
    t0 = pd.Timestamp(attrs["time_start"])
    t0 = t0.tz_localize("UTC") if t0.tzinfo is None else t0.tz_convert("UTC")
    return t0, t0 + int(attrs["n_hours"]) * HOUR


def read_window(zarr_path: str | Path, bounds: tuple[float, float, float, float], lead=()):
    """Read the part of a province-wide raster covering ``bounds`` (in the array's CRS).

    Returns (data, sub_grid). ``lead`` selects leading axes, e.g. (k,) for one MODIS composite.
    """
    import zarr
    arr = zarr.open_array(str(zarr_path), mode="r")
    grid = Grid.from_dict(arr.attrs["grid"])
    rows, cols, sub = grid.window(bounds)
    return np.asarray(arr[tuple(lead) + (slice(None), rows, cols)]), sub


def read_era5(era5_path: str | Path, lonlat_bounds: tuple[float, float, float, float], t0, t1,
              pad_cells: int = 2):
    """ERA5-Land (parsed) for ``lonlat_bounds`` and hours [t0, t1).

    Returns (data (T, 5, h, w) float32 in ERA5_USE order, sub_grid (EPSG:4326), times).
    """
    import zarr
    arr = zarr.open_array(str(era5_path), mode="r")
    if list(arr.attrs["bands"]) != ERA5_CHANNELS:
        raise RuntimeError(f"{era5_path} has bands {arr.attrs['bands']}; expected {ERA5_CHANNELS}")
    first, stop = era5_coverage(era5_path)
    t0, t1 = to_utc(t0), to_utc(t1)
    if t0 < first or t1 > stop or t1 <= t0:
        raise ValueError(f"ERA5 request {t0}–{t1} outside the downloaded period {first}–{stop}")
    i0, i1 = int((t0 - first) / HOUR), int((t1 - first) / HOUR)
    res = Grid.from_dict(arr.attrs["grid"]).res
    w, s, e, n = lonlat_bounds
    pad = pad_cells * res
    data, sub = read_window(era5_path, (w - pad, s - pad, e + pad, n + pad), lead=(slice(i0, i1),))
    keep = [ERA5_CHANNELS.index(c) for c in ERA5_USE]
    times = pd.date_range(t0, periods=i1 - i0, freq="h")
    return np.ascontiguousarray(data[:, keep], dtype=np.float32), sub, times


def fill_era5_gaps(data: np.ndarray) -> tuple[np.ndarray, int]:
    """Fill NaN in a (T, C, h, w) window.

    Cells with some values: missing hours linearly interpolated (ends held constant).
    Cells with none (ERA5-Land sea cells): value of the nearest cell that has data.
    Returns (filled copy, number of hours that had missing land values).
    """
    from scipy.ndimage import distance_transform_edt
    out = np.array(data, dtype=np.float32, copy=True)
    n_t = out.shape[0]
    land = np.isfinite(out[:, 0]).any(axis=0)
    gap_hours = int(np.isnan(out[:, :, land]).any(axis=(1, 2)).sum()) if land.any() else n_t
    t = np.arange(n_t, dtype=np.float64)
    for c in range(out.shape[1]):
        sub = out[:, c]
        partial = np.isnan(sub).any(axis=0) & np.isfinite(sub).any(axis=0)
        for r, q in zip(*np.nonzero(partial)):
            s = sub[:, r, q]
            ok = np.isfinite(s)
            sub[:, r, q] = np.interp(t, t[ok], s[ok])
        valid = np.isfinite(sub).all(axis=0)
        if not valid.any():
            raise RuntimeError(f"ERA5 window has no data for channel {ERA5_USE[c]}")
        if not valid.all():
            idx = distance_transform_edt(~valid, return_distances=False, return_indices=True)
            out[:, c] = sub[:, idx[0], idx[1]]
    return out, gap_hours


def outside_window(grid: Grid, shape: tuple[int, int], lon, lat) -> np.ndarray:
    """Distance (degrees) of each point beyond a (h, w) EPSG:4326 window; 0 inside."""
    h, w = shape
    lon, lat = np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
    west, east = grid.x0, grid.x0 + w * grid.res
    north, south = grid.y1, grid.y1 - h * grid.res
    dx = np.maximum(np.maximum(west - lon, lon - east), 0.0)
    dy = np.maximum(np.maximum(south - lat, lat - north), 0.0)
    return np.hypot(dx, dy)


def bilinear_lonlat(data: np.ndarray, grid: Grid, lon, lat, clamp_deg: float = 0.0) -> np.ndarray:
    """Bilinear values of a (T, C, h, w) EPSG:4326 window at points (lon, lat) → (T, C, *lon.shape).
    Points must lie inside the window; with ``clamp_deg`` > 0, points up to that far outside
    take the value at the window's nearest edge (fires that cross the BC border)."""
    lon, lat = np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
    h, w = data.shape[-2:]
    fc = (lon - grid.x0) / grid.res - 0.5
    fr = (grid.y1 - lat) / grid.res - 0.5
    out = outside_window(grid, (h, w), lon, lat)
    if (out > clamp_deg).any():
        raise ValueError(f"points outside the ERA5 window (up to {out.max():.2f}° beyond its edge)")
    fc, fr = np.clip(fc, 0, w - 1), np.clip(fr, 0, h - 1)
    c0, r0 = np.floor(fc).astype(int), np.floor(fr).astype(int)
    c1, r1 = np.minimum(c0 + 1, w - 1), np.minimum(r0 + 1, h - 1)
    wc, wr = fc - c0, fr - r0
    return ((1 - wr) * (1 - wc) * data[..., r0, c0] + (1 - wr) * wc * data[..., r0, c1]
            + wr * (1 - wc) * data[..., r1, c0] + wr * wc * data[..., r1, c1]).astype(np.float32)


def stations_near(stations: pd.DataFrame, lon: float, lat: float, radius_km: float,
                  max_n: int | None = None) -> pd.DataFrame:
    """Stations within ``radius_km`` of (lon, lat), nearest first, with ``dist_km``."""
    r = 6371.0088
    p1, p2 = np.radians(lat), np.radians(stations["lat"].to_numpy())
    dphi = p2 - p1
    dlmb = np.radians(stations["lon"].to_numpy() - lon)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    d = 2 * r * np.arcsin(np.sqrt(a))
    out = stations.assign(dist_km=d)
    out = out[out["dist_km"] <= radius_km].sort_values("dist_km")
    return out.head(max_n) if max_n else out


def nearby_stations(fire, stations_dir: str | Path) -> pd.DataFrame:
    """The weather stations for this fire (nearest ≤ STATION_MAX_PER_FIRE within
    STATION_RADIUS_KM of the ignition) that have an observation file."""
    stations_dir = Path(stations_dir)
    path = stations_dir / "stations.parquet"
    if not path.exists():
        return pd.DataFrame(columns=["station_code", "lon", "lat", "dist_km"])
    st = pd.read_parquet(path)
    st = st[np.isfinite(st["lon"]) & np.isfinite(st["lat"])]
    pt = gpd.GeoSeries([fire.geometry], crs=S.CRS_BC).to_crs(4326).iloc[0]
    near = stations_near(st, pt.x, pt.y, S.STATION_RADIUS_KM, S.STATION_MAX_PER_FIRE)
    has = near["station_code"].map(lambda c: (stations_dir / "obs" / f"{c}.parquet").exists())
    return near[has.astype(bool)].reset_index(drop=True)
