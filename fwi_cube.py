"""
fbp/fwi_cube.py – FWI System codes for each fire.

The FBP System needs the fine fuel moisture code (FFMC) and the buildup index (BUI), which
carry weeks to months of weather history: the drought code (DC) takes the whole season to
build up. A fire's weather cube (weather.zarr) starts only 14 days before ignition, so the
codes are run over the season from ERA5-Land, on the fire's own weather grid, and stored
for the cube's hours:

    data/cases/<fire>/fwi.zarr     float32 (T, 7, h, w), same hours and grid as weather.zarr
    channels FWI_CHANNELS: ffmc_h (hourly FFMC), ffmc_d, dmc, dc, bui, isi_d, fwi_d
    (the daily codes of the latest noon LST at or before each hour)

Weather. Inside the cube's hours the weather is the cube's own (2-m temperature, RH,
10-m wind speed, hourly rain). Before the cube, ERA5-Land is read and put on the weather grid the same way
weather.zarr was made (gap fill, bilinear, edge clamp, the cube's station correction if any). As a
check, the first CHECK_HOURS of the cube are recomputed from ERA5 too and must match the
cube within settings.CHECK_TOL; if they do not, the fire is redone with weather.zarr's exact
ERA5 window (stations included), and if that still differs the fire fails (a units or
alignment error, not something to work around).

Season. Daily maximum temperature (fire-mean, local standard time days) from 1 January
gives the Wotton & Flannigan (1993) season starts (fwi.wf93_season_starts). The
codes start from FFMC 85, DMC 6, DC 15 on the last start before the cube's first day; with
no start by then, on the day before the cube begins. They then run without stopping.
Daily codes use noon LST (settings.NOON_LST, LST = UTC − 8 h) weather and the rain of the
24 h ending at noon; the hourly FFMC (Van Wagner 1977) runs every hour from local midnight
of the start day, from FFMC 85.

ERA5 convention: the precipitation at hour t is the rain of the hour ending at t
(ERA5-Land total_precipitation_hourly), as weather.zarr uses it.

    python run_fbp.py fwi [--fires ID ...] [--overwrite]
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fbp import settings as S
from fbp.grid import Grid, to_utc

logger = logging.getLogger(__name__)

FWI_CHANNELS = ["ffmc_h", "ffmc_d", "dmc", "dc", "bui", "isi_d", "fwi_d"]
HOUR = pd.Timedelta(hours=1)
_DAILY_ORDER = ("ffmc_d", "dmc", "dc", "bui", "isi_d", "fwi_d")      # FWI_CHANNELS[1:]


@dataclass
class FWICube:
    grid: Grid                  # the weather grid (EPSG:3005), as weather.zarr
    data: np.ndarray            # (T, 7, h, w) float32
    times: pd.DatetimeIndex     # UTC hours, as weather.zarr
    attrs: dict

    def channel(self, name: str) -> np.ndarray:
        return self.data[:, FWI_CHANNELS.index(name)]


# ═══════════════════════════════════════════════════════════════════════════════
#  Time helpers
# ═══════════════════════════════════════════════════════════════════════════════

def to_local(times_utc) -> pd.DatetimeIndex:
    """UTC times → naive local standard time (UTC + LST_OFFSET_H)."""
    t = pd.DatetimeIndex(times_utc)
    t = t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")
    return (t + pd.Timedelta(hours=S.LST_OFFSET_H)).tz_localize(None)


def local_midnight_utc(day) -> pd.Timestamp:
    """UTC time of local-standard-time midnight starting ``day``."""
    return (pd.Timestamp(day).normalize() - pd.Timedelta(hours=S.LST_OFFSET_H)).tz_localize("UTC")


def series_start(cube_start_utc) -> pd.Timestamp:
    """First hour read for a fire: local midnight of 31 Dec before the year of the day before
    the cube begins (the season search runs from 1 January; one day before it gives the
    first noon its 24 h of rain)."""
    limit = to_local([cube_start_utc])[0].normalize() - pd.Timedelta(days=1)
    return local_midnight_utc(pd.Timestamp(year=limit.year, month=1, day=1) - pd.Timedelta(days=1))


# ═══════════════════════════════════════════════════════════════════════════════
#  The codes for one fire from its hourly series
# ═══════════════════════════════════════════════════════════════════════════════

def season_start_day(times_utc: pd.DatetimeIndex, tmax_source: np.ndarray, cube_start_utc) -> tuple[pd.Timestamp, dict]:
    """Local day the codes start, and what decided it. ``tmax_source``: (n_hours,) fire-mean
    2-m temperature over ``times_utc``."""
    from fbp.fwi import wf93_season_starts
    local = to_local(times_utc)
    limit = to_local([cube_start_utc])[0].normalize() - pd.Timedelta(days=1)
    jan1 = pd.Timestamp(year=limit.year, month=1, day=1)
    day = pd.Series(np.asarray(tmax_source, float), index=local).groupby(local.normalize()).max()
    day = day[(day.index >= jan1) & (day.index <= limit)]
    if len(day) and (day.index[0] != jan1 or len(day) != (limit - jan1).days + 1):
        raise ValueError("daily maximum temperatures are not complete from 1 January to the day before the cube")
    starts, ends = wf93_season_starts(day.to_numpy(), day.index.month.to_numpy(), day.index.day.to_numpy(),
                                      S.SEASON_START_C, S.SEASON_END_C)
    info = {"rule": f"WF93: start after 3 days with max T > {S.SEASON_START_C} °C (end < {S.SEASON_END_C} °C)",
            "starts_found": [str(day.index[k].date()) for k in starts],
            "ends_found": [str(day.index[k].date()) for k in ends]}
    if starts:
        start = day.index[starts[-1]]
        info["chosen"] = "last WF93 start before the cube"
        later_end = [day.index[k] for k in ends if day.index[k] > start]
        if later_end:
            info["note"] = f"the season ended on {later_end[0].date()} before the cube; codes continue regardless"
    else:
        start = limit
        info["chosen"] = "no WF93 start before the cube: the day before the cube"
    info["season_start_local"] = str(start.date())
    return start, info


def compute_fwi(times_utc: pd.DatetimeIndex, temp, rh, ws_ms, precip, lat, cube_start_utc, n_cube: int
                ) -> tuple[np.ndarray, dict]:
    """FWI codes for the cube's hours from an hourly series that starts at local midnight
    (``series_start``) and runs through the cube. temp, rh, ws_ms (10-m wind speed, m/s),
    precip: (n_hours, h, w); lat: (h, w). Returns ((n_cube, 7, h, w) float32, info)."""
    from fbp.fwi import DAILY_NAMES, run_codes
    times_utc = pd.DatetimeIndex(times_utc)
    n, h, w = np.shape(temp)
    if len(times_utc) != n or (n > 1 and not ((times_utc[1:] - times_utc[:-1]) == HOUR).all()):
        raise ValueError("the series must be hourly with one time per record")
    k_cube = int((to_utc(cube_start_utc) - times_utc[0]) / HOUR)
    if k_cube < 0 or k_cube + n_cube != n:
        raise ValueError("the series must run from its start through the end of the cube")
    if to_local(times_utc[:1])[0] != to_local(times_utc[:1])[0].normalize():
        raise ValueError("the series must start at local midnight")
    flat = lambda a: np.asarray(a, np.float64).reshape(n, h * w)              # noqa: E731
    t2, r2, p2 = flat(temp), np.clip(flat(rh), 0.0, 100.0), np.maximum(flat(precip), 0.0)
    ws_kmh = np.maximum(flat(ws_ms), 0.0) * 3.6
    start, info = season_start_day(times_utc[:k_cube], t2[:k_cube].mean(axis=1), cube_start_utc)
    local = to_local(times_utc)
    clock0 = int((local_midnight_utc(start) - times_utc[0]) / HOUR)
    if clock0 < 24:
        raise ValueError("less than one day of weather before the season start")
    is_noon = (local.hour == S.NOON_LST) & (local.minute == 0) & (np.arange(n) >= clock0)
    noon = np.flatnonzero(is_noon)
    daily, hourly = run_codes(t2, r2, ws_kmh, p2, np.asarray(lat, np.float64).ravel(), noon,
                              local.month.to_numpy()[noon], clock0)
    hours = np.arange(k_cube, n)
    j = np.searchsorted(noon, hours, side="right") - 1                         # latest noon at or before
    if np.any(j < 0):
        raise ValueError("cube hours before the first noon of the season")
    out = np.empty((n_cube, len(FWI_CHANNELS), h * w), np.float32)
    out[:, 0] = hourly[hours]
    for c, name in enumerate(_DAILY_ORDER, start=1):
        out[:, c] = daily[j, DAILY_NAMES.index(name)]
    if not np.isfinite(out).all():
        raise RuntimeError("FWI codes have non-finite values")
    info.update({"clock_start_utc": local_midnight_utc(start).isoformat(),
                 "first_noon_utc": str(times_utc[noon[0]]), "n_days": int(len(noon)),
                 "noon_lst_hour": S.NOON_LST, "lst_offset_h": S.LST_OFFSET_H,
                 "startup": {"ffmc": 85.0, "dmc": 6.0, "dc": 15.0}})
    return out.reshape(n_cube, len(FWI_CHANNELS), h, w), info


# ═══════════════════════════════════════════════════════════════════════════════
#  ERA5 before the cube
# ═══════════════════════════════════════════════════════════════════════════════

def _cells_from_window(raw: np.ndarray, sub: Grid, lon, lat, corr: dict) -> dict:
    """ERA5 window (T, 5, wh, ww) in ERA5_USE order → values at the weather cells, as
    weather.zarr was made (gap fill, bilinear, edge clamp, station correction)."""
    from fbp.weather import ERA5_EDGE_CLAMP_DEG, ERA5_USE, bilinear_lonlat, fill_era5_gaps
    raw, _ = fill_era5_gaps(raw)
    cells = bilinear_lonlat(raw, sub, lon, lat, clamp_deg=ERA5_EDGE_CLAMP_DEG)
    u = cells[:, ERA5_USE.index("u10_ms")] * corr.get("wind_factor", 1.0)
    v = cells[:, ERA5_USE.index("v10_ms")] * corr.get("wind_factor", 1.0)
    return {"t2m_c": cells[:, ERA5_USE.index("t2m_c")].astype(np.float64),
            "rh_pct": np.clip(cells[:, ERA5_USE.index("rh_pct")] + corr.get("rh_offset", 0.0), 0.0, 100.0),
            "wind_ms": np.hypot(u, v).astype(np.float64),
            "precip_mm": np.maximum(cells[:, ERA5_USE.index("precip_mm")], 0.0).astype(np.float64)}


def _window_bounds(lon, lat, res: float, pad_cells: int = 2) -> tuple[float, float, float, float]:
    """The lon/lat window read_era5 reads for these points (same padding)."""
    pad = pad_cells * res
    return (float(np.min(lon)) - pad, float(np.min(lat)) - pad, float(np.max(lon)) + pad, float(np.max(lat)) + pad)


def era5_batch(era5_path: str | Path, requests: list[dict]) -> dict:
    """ERA5 at the weather cells for many fires with one pass over the province file.

    Each request: key, lon, lat (h, w), t0, t1 (UTC, hourly, [t0, t1)), corr (station
    correction from the cube). Returns key → dict of (n_hours, h, w) arrays (_cells_from_window).
    """
    import zarr
    from fbp.weather import ERA5_CHANNELS
    from fbp.weather import ERA5_USE, era5_coverage
    arr = zarr.open_array(str(era5_path), mode="r")
    if list(arr.attrs["bands"]) != ERA5_CHANNELS:
        raise RuntimeError(f"{era5_path} has bands {arr.attrs['bands']}; expected {ERA5_CHANNELS}")
    egrid = Grid.from_dict(arr.attrs["grid"])
    first, stop = era5_coverage(era5_path)
    keep = [ERA5_CHANNELS.index(c) for c in ERA5_USE]
    plan = []
    for q in requests:
        t0, t1 = to_utc(q["t0"]), to_utc(q["t1"])
        if t0 < first or t1 > stop or t1 <= t0:
            raise ValueError(f"{q['key']}: ERA5 request {t0}–{t1} outside the downloaded period {first}–{stop}")
        rows, cols, sub = egrid.window(_window_bounds(q["lon"], q["lat"], egrid.res))
        i0, i1 = int((t0 - first) / HOUR), int((t1 - first) / HOUR)
        plan.append((q, rows, cols, sub, i0, i1, np.full((i1 - i0, len(keep), sub.height, sub.width), np.nan,
                                                         np.float32)))
    if not plan:
        return {}
    I0, I1 = min(p[4] for p in plan), max(p[5] for p in plan)
    R0, R1 = min(p[1].start for p in plan), max(p[1].stop for p in plan)
    C0, C1 = min(p[2].start for p in plan), max(p[2].stop for p in plan)
    step = int(arr.chunks[0])
    for b0 in range(I0 - I0 % step, I1, step):
        b1 = min(b0 + step, arr.shape[0])
        need = [p for p in plan if p[4] < b1 and p[5] > b0]
        if not need:
            continue
        block = np.asarray(arr[b0:b1, :, R0:R1, C0:C1])
        for q, rows, cols, sub, i0, i1, buf in need:
            a, b = max(b0, i0), min(b1, i1)
            buf[a - i0:b - i0] = block[a - b0:b - b0][:, keep][:, :, rows.start - R0:rows.stop - R0,
                                                                cols.start - C0:cols.stop - C0]
    return {q["key"]: _cells_from_window(buf, sub, q["lon"], q["lat"], q["corr"]) for q, _, _, sub, _, _, buf in plan}


def era5_exact(era5_path: str | Path, fire, lon, lat, t0, t1, corr: dict,
               stations_dir: str | Path = S.STATIONS_DIR) -> dict:
    """ERA5 at the weather cells read with weather.zarr's own window (weather cells and nearby
    stations), for fires whose fast-path check failed."""
    from fbp.weather import nearby_stations, read_era5
    stations = nearby_stations(fire, stations_dir)
    all_lon = np.concatenate([np.ravel(lon), stations["lon"].to_numpy(float)])
    all_lat = np.concatenate([np.ravel(lat), stations["lat"].to_numpy(float)])
    raw, sub, _ = read_era5(era5_path, (all_lon.min(), all_lat.min(), all_lon.max(), all_lat.max()), t0, t1)
    return _cells_from_window(raw, sub, lon, lat, corr)


def cube_series(weather) -> dict:
    """The cube's own hourly temperature, RH, 10-m wind speed and rain (n, h, w)."""
    ch = weather.channel
    return {"t2m_c": np.asarray(ch("t2m_c"), np.float64), "rh_pct": np.asarray(ch("rh_pct"), np.float64),
            "wind_ms": np.hypot(np.asarray(ch("u_ms"), np.float64), np.asarray(ch("v_ms"), np.float64)),
            "precip_mm": np.asarray(ch("precip_mm"), np.float64)}


def check_against_cube(era5: dict, cube: dict, n_check: int) -> dict:
    """Largest differences between recomputed ERA5 and the cube over the first n_check hours."""
    return {k: float(np.max(np.abs(era5[k][-n_check:] - cube[k][:n_check]))) for k in S.CHECK_TOL}


# ═══════════════════════════════════════════════════════════════════════════════
#  One fire, many fires
# ═══════════════════════════════════════════════════════════════════════════════

def fire_request(fire_id: str, weather) -> dict:
    """What to read from ERA5 for one fire: from series_start to CHECK_HOURS into the cube."""
    from fbp.weather import grid_lonlat
    lon, lat = grid_lonlat(weather.grid)
    cube0 = to_utc(weather.attrs["time_start"])
    n_check = min(S.CHECK_HOURS, int(weather.attrs["n_hours"]))
    return {"key": fire_id, "lon": lon, "lat": lat, "t0": series_start(cube0), "t1": cube0 + n_check * HOUR,
            "corr": dict(weather.attrs.get("station_correction") or {}), "n_check": n_check}


def build_fwi_cube(fire_id: str, weather, era5: dict, n_check: int, era5_retry=None) -> FWICube:
    """FWI cube for one fire from its weather cube and the ERA5 series of ``fire_request``.
    ``era5_retry``: callable returning the same series from weather.zarr's exact window, used if
    the check against the cube fails."""
    from fbp.weather import grid_lonlat
    cube = cube_series(weather)
    diffs = check_against_cube(era5, cube, n_check)
    path = "batched window"
    if any(diffs[k] > S.CHECK_TOL[k] for k in diffs) and era5_retry is not None:
        logger.info("%s: ERA5 check %s over tolerance; redoing with weather.zarr's exact window", fire_id, diffs)
        era5 = era5_retry()
        diffs = check_against_cube(era5, cube, n_check)
        path = "weather.zarr window"
    bad = {k: v for k, v in diffs.items() if v > S.CHECK_TOL[k]}
    if bad:
        raise RuntimeError(f"{fire_id}: ERA5 recomputed for the cube's first {n_check} h differs from weather.zarr "
                           f"by {bad} (tolerance {S.CHECK_TOL}); a units or alignment error")
    cube0 = to_utc(weather.attrs["time_start"])
    n_cube = int(weather.attrs["n_hours"])
    n_pre = era5["t2m_c"].shape[0] - n_check
    t0 = cube0 - n_pre * HOUR
    if t0 != series_start(cube0):
        raise RuntimeError(f"{fire_id}: ERA5 series does not start at {series_start(cube0)}")
    series = {k: np.concatenate([era5[k][:n_pre], cube[k]], axis=0) for k in cube}
    times = pd.date_range(t0, periods=n_pre + n_cube, freq="h")
    _, lat = grid_lonlat(weather.grid)
    data, info = compute_fwi(times, series["t2m_c"], series["rh_pct"], series["wind_ms"], series["precip_mm"], lat,
                             cube0, n_cube)
    attrs = {"fire_id": fire_id, "grid": weather.grid.to_dict(), "time_start": weather.attrs["time_start"],
             "n_hours": n_cube, "freq": "1h", "channels": FWI_CHANNELS,
             "units": ["FFMC (hourly)", "FFMC", "DMC", "DC", "BUI", "ISI (FWI System, no slope)", "FWI"],
             "daily_codes": "value of the latest noon LST at or before the hour",
             "era5_check_max_diff": diffs, "era5_read": path, "series_start_utc": t0.isoformat(),
             "weather_t_ign_hours": float(weather.attrs["t_ign_hours"]), **info}
    return FWICube(weather.grid, data, pd.date_range(cube0, periods=n_cube, freq="h"), attrs)


def write_fwi(cube: FWICube, path: str | Path) -> Path:
    """Write atomically (temporary folder, then rename)."""
    import zarr
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.zarr")
    if tmp.exists():
        shutil.rmtree(tmp)
    t = cube.data.shape[0]
    arr = zarr.open_array(str(tmp), mode="w", shape=cube.data.shape, chunks=(min(t, 744),) + cube.data.shape[1:],
                          dtype="float32", fill_value=np.nan)
    arr[:] = cube.data
    arr.attrs.update(cube.attrs)
    if path.exists():
        shutil.rmtree(path)
    tmp.rename(path)
    return path


def load_fwi(fire_id: str, cases_dir: str | Path = S.CASES_DIR) -> FWICube:
    import zarr
    path = Path(cases_dir) / fire_id / S.FWI_NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python run_fbp.py fwi --fires {fire_id}` first")
    arr = zarr.open_array(str(path), mode="r")
    attrs = dict(arr.attrs)
    times = pd.date_range(pd.Timestamp(attrs["time_start"]), periods=attrs["n_hours"], freq="h")
    return FWICube(Grid.from_dict(attrs["grid"]), np.asarray(arr[:]), times, attrs)


def check_matches_weather(fwi: FWICube, weather) -> None:
    """Raise unless the FWI cube has the weather cube's grid and hours."""
    if fwi.grid != weather.grid:
        raise ValueError("fwi.zarr and weather.zarr are on different grids; rebuild with `run_fbp.py fwi --overwrite`")
    if fwi.attrs["time_start"] != weather.attrs["time_start"] or int(fwi.attrs["n_hours"]) != int(weather.attrs["n_hours"]):
        raise ValueError("fwi.zarr and weather.zarr cover different hours (was weather.zarr rebuilt?); "
                         "rebuild with `run_fbp.py fwi --overwrite`")


def build_fwi_for_fires(fire_ids: list[str] | None = None, overwrite: bool = False,
                        cases_dir: str | Path = S.CASES_DIR,
                        era5_path: str | Path = S.ERA5_PATH) -> list[str]:
    """FWI codes for every Tier A fire with a weather cube (or ``fire_ids``). Finished fires are
    skipped unless ``overwrite``. Fires are done in groups of FIRES_PER_PASS that share one
    read of the province ERA5. Failures go to <cases_dir>/fwi_failures.csv and are raised at
    the end."""
    from fbp.fires import load_fire_table
    from fbp.grid import _report_failures
    from fbp.weather import load_weather
    cases_dir = Path(cases_dir)
    if not Path(era5_path).exists():
        raise FileNotFoundError(f"{era5_path} not found: it is needed to build the fire weather codes")
    tier = load_fire_table("tier_a")
    by_id = {str(r["year_firenumber"]): r for _, r in tier.iterrows()}
    ids = fire_ids or sorted(f for f in by_id if (cases_dir / f / "weather.zarr").exists())
    todo = [f for f in ids if overwrite or not (cases_dir / f / S.FWI_NAME).exists()]
    done = [f for f in ids if f not in todo]
    reqs = []
    for f in todo:
        if f not in by_id:
            raise SystemExit(f"{f} is not a Tier A fire")
        w = load_weather(f, cases_dir, lazy=True)
        reqs.append(fire_request(f, w))
    reqs.sort(key=lambda q: (q["t0"], q["t1"]))
    failed = []
    for g in range(0, len(reqs), S.FIRES_PER_PASS):
        group = reqs[g:g + S.FIRES_PER_PASS]
        logger.info("FWI: fires %d–%d of %d (one ERA5 pass)", g + 1, g + len(group), len(reqs))
        try:
            series = era5_batch(era5_path, group)
        except Exception as exc:                                    # e.g. outside the ERA5 period
            for q in group:
                failed.append({"fire_id": q["key"], "error": repr(exc)})
            continue
        for q in group:
            f = q["key"]
            try:
                weather = load_weather(f, cases_dir)
                retry = lambda q=q: era5_exact(era5_path, by_id[q["key"]], q["lon"], q["lat"], q["t0"],  # noqa: E731
                                               q["t1"], q["corr"])
                cube = build_fwi_cube(f, weather, series[f], q["n_check"], retry)
                write_fwi(cube, cases_dir / f / S.FWI_NAME)
                done.append(f)
            except Exception as exc:
                logger.error("FWI failed for %s: %s", f, exc)
                failed.append({"fire_id": f, "error": repr(exc)})
    _report_failures(cases_dir / "fwi_failures.csv", failed, "FWI codes")
    return done
