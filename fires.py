"""Loading one real fire (perimeter, ignition, weather, satellite detections) and scoring a simulated
fire against it."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from fbp import settings as S

FIRMS_FOOTPRINT_M = 375.0           # VIIRS I-band pixel at nadir
FIRMS_MIN_HOURS = 6.0               # cells detected sooner than this are left out of the timing ratio
IGNITION_SNAP_CELLS = 20            # look this far for a burnable cell if the ignition point is not one
OBS_END_QUANTILE = 0.99             # observed end: when this share of FIRMS pixels had first been seen
logger = logging.getLogger("fbp.fires")


def load_fire_table(name: str = "tier_a", out_dir: str | Path = S.FIRES_DIR) -> gpd.GeoDataFrame:
    """Read a table written by :func:`build_fire_tables` (``incidents``, ``perimeters``,
    ``linked`` or ``tier_a``)."""
    path = Path(out_dir) / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; it belongs in data/fires")
    return gpd.read_parquet(path)


def perimeter_mask(geom, grid) -> np.ndarray:
    """Cells whose centre is inside the perimeter."""
    from fbp.grid import rasterize_mask
    return rasterize_mask([geom], grid, all_touched=False)


def observed_arrival(grid, xy: np.ndarray, t_hours: np.ndarray, inside: np.ndarray,
                     footprint_m: float = FIRMS_FOOTPRINT_M) -> np.ndarray:
    """First FIRMS detection time (hours after ignition) over each cell, inside the
    perimeter only; +inf where never detected. Each detection covers a square of side
    ``footprint_m`` around its centre."""
    h, w = grid.height, grid.width
    T = np.full((h, w), np.inf, np.float32)
    half = footprint_m / 2.0
    order = np.argsort(t_hours)[::-1]                 # latest first, so earlier times overwrite
    for k in order:
        x, y, t = xy[k, 0], xy[k, 1], t_hours[k]
        c0 = max(int(math.floor((x - half - grid.x0) / grid.res)), 0)
        c1 = min(int(math.floor((x + half - grid.x0) / grid.res)), w - 1)
        r0 = max(int(math.floor((grid.y1 - (y + half)) / grid.res)), 0)
        r1 = min(int(math.floor((grid.y1 - (y - half)) / grid.res)), h - 1)
        if c0 > c1 or r0 > r1:
            continue
        T[r0:r1 + 1, c0:c1 + 1] = np.minimum(T[r0:r1 + 1, c0:c1 + 1], t)
    T[~inside] = np.inf
    return T


def first_detections(grid, xy: np.ndarray, t_hours: np.ndarray, T_obs: np.ndarray,
                     footprint_m: float = FIRMS_FOOTPRINT_M) -> np.ndarray:
    """Footprints (r0, r1, c0, c1, t) of the detections that are the first sighting of
    their pixel: the earliest detection over the pixel's centre cell, inside the perimeter.
    One row per pixel location (repeat detections of a still-burning pixel are dropped)."""
    half = footprint_m / 2.0
    out, seen = [], set()
    for k in np.argsort(t_hours):
        x, y, t = xy[k, 0], xy[k, 1], t_hours[k]
        c = int(math.floor((x - grid.x0) / grid.res))
        r = int(math.floor((grid.y1 - y) / grid.res))
        if not (0 <= r < grid.height and 0 <= c < grid.width) or (r, c) in seen:
            continue
        seen.add((r, c))
        if not np.isfinite(T_obs[r, c]) or T_obs[r, c] < t - 1e-6:
            continue                                      # outside the perimeter, or seen earlier by a neighbour pixel
        out.append((max(int(math.floor((grid.y1 - (y + half)) / grid.res)), 0),
                    min(int(math.floor((grid.y1 - (y - half)) / grid.res)), grid.height - 1),
                    max(int(math.floor((x - half - grid.x0) / grid.res)), 0),
                    min(int(math.floor((x + half - grid.x0) / grid.res)), grid.width - 1), t))
    return np.array(out, float).reshape(-1, 5)


def footprint_arrival(T_sim: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """Earliest simulated arrival anywhere in each footprint (+inf if never)."""
    return np.array([T_sim[int(a):int(b) + 1, int(c):int(d) + 1].min() for a, b, c, d, _ in fp], float)


def snap_ignition(burnable: np.ndarray, grid, xy) -> tuple[tuple[float, float], float]:
    """The ignition point, or the centre of the nearest burnable cell if its own cell is
    not burnable (lake shore, rock). Returns (x, y) and the distance moved (m)."""
    x, y = float(xy[0]), float(xy[1])
    c = int(math.floor((x - grid.x0) / grid.res))
    r = int(math.floor((grid.y1 - y) / grid.res))
    if not (0 <= r < grid.height and 0 <= c < grid.width):
        raise ValueError("the ignition point is outside the fire grid")
    if burnable[r, c]:
        return (x, y), 0.0
    n = IGNITION_SNAP_CELLS
    r0, r1, c0, c1 = max(r - n, 0), min(r + n + 1, grid.height), max(c - n, 0), min(c + n + 1, grid.width)
    rr, cc = np.nonzero(burnable[r0:r1, c0:c1])
    if not len(rr):
        raise ValueError(f"no burnable cell within {n} cells of the ignition point")
    d2 = (rr + r0 - r) ** 2 + (cc + c0 - c) ** 2
    k = int(np.argmin(d2))
    rn, cn = rr[k] + r0, cc[k] + c0
    xn, yn = grid.x0 + (cn + 0.5) * grid.res, grid.y1 - (rn + 0.5) * grid.res
    return (xn, yn), math.hypot(xn - x, yn - y)


def metrics(T_sim: np.ndarray, T_obs: np.ndarray, actual: np.ndarray, t_end: float, cell_ha: float,
            fp: np.ndarray | None = None) -> dict:
    """Comparison of simulated arrival times with the mapped perimeter and FIRMS.
    ``fp``: first-detection footprints from :func:`first_detections`."""
    sim = np.isfinite(T_sim) & (T_sim <= t_end)
    both = sim & actual
    n_sim, n_act, n_both = int(sim.sum()), int(actual.sum()), int(both.sum())
    union = n_sim + n_act - n_both
    edge = bool(sim[0].any() or sim[-1].any() or sim[:, 0].any() or sim[:, -1].any())
    fp = np.zeros((0, 5)) if fp is None else fp
    s_fp = np.where(footprint_arrival(T_sim, fp) <= t_end, footprint_arrival(T_sim, fp), np.inf) if len(fp) \
        else np.zeros(0)
    t_fp = fp[:, 4]
    timed = np.isfinite(s_fp) & (t_fp >= FIRMS_MIN_HOURS)
    ratio = s_fp[timed] / t_fp[timed]
    q = np.percentile(ratio, [25, 50, 75]) if len(ratio) else (np.nan,) * 3
    seen_t = np.sort(T_obs[np.isfinite(T_obs)])
    t95 = float(seen_t[int(0.95 * (len(seen_t) - 1))]) if len(seen_t) else np.nan
    sim95 = float((np.isfinite(T_sim) & (T_sim <= t95)).sum() * cell_ha) if len(seen_t) else np.nan
    return {
        "actual_ha": n_act * cell_ha, "sim_ha": n_sim * cell_ha,
        "area_ratio": n_sim / n_act if n_act else np.nan,
        "iou": n_both / union if union else np.nan,
        "actual_reached": n_both / n_act if n_act else np.nan,
        "sim_inside": n_both / n_sim if n_sim else np.nan,
        "firms_pixels": int(len(fp)), "firms_seen_ha": float(np.isfinite(T_obs).sum() * cell_ha),
        "firms_missed": float(np.mean(~np.isfinite(s_fp))) if len(fp) else np.nan,
        "timing_ratio": float(q[1]), "timing_q25": float(q[0]), "timing_q75": float(q[2]),
        "timing_pixels": int(len(ratio)), "sim_hits_grid_edge": edge,
        "firms_95_days": t95 / 24, "sim_ha_at_firms_95": sim95,
        "area_ratio_at_firms_95": sim95 / (n_act * cell_ha) if n_act else np.nan,
    }


def observed_end_time(t_first: np.ndarray, passes: np.ndarray, t_max: float,
                      q: float = OBS_END_QUANTILE) -> float:
    """When the real fire stopped growing (hours after ignition): the time by which a share
    ``q`` of the FIRMS pixels inside the perimeter had first been seen, plus half the gap to
    the next satellite pass over the fire (the pass that saw nothing new). A quantile, not the
    last sighting, so one stray late detection does not stretch the run. At most ``t_max``."""
    t_first = np.asarray(t_first, float)
    if not len(t_first):
        return float(t_max)
    tq = float(np.quantile(t_first, q))
    nxt = np.asarray(passes, float)
    nxt = nxt[nxt > tq + 1e-6]
    end = tq + 0.5 * (nxt[0] - tq) if len(nxt) else tq
    return float(min(end, t_max))


def firms_observation(inp, grid, actual: np.ndarray, t_window: float, end: str = "observed",
                      firms_dir: Path = S.FIRMS_DIR) -> dict:
    """FIRMS arrival map, first-sighting footprints and the comparison end time.

    ``end``: "observed" stops at :func:`observed_end_time`; "window" at the end of the
    weather window (48 h after the last detection near the perimeter, which smouldering
    can stretch weeks past the end of growth). Detections after the end are left out."""
    from fbp.observed import pass_times
    if end not in ("observed", "window"):
        raise ValueError("end must be 'observed' or 'window'")
    det = load_detections(inp.perimeter, inp.ignition_utc - pd.Timedelta(hours=12),
                          inp.ignition_utc + pd.Timedelta(hours=t_window), firms_dir)
    t_det = np.maximum(((det["t"] - inp.ignition_utc) / pd.Timedelta(hours=1)).to_numpy(float), 0.0)
    xy = det[["x", "y"]].to_numpy(float)
    fp_all = first_detections(grid, xy, t_det, observed_arrival(grid, xy, t_det, actual))
    t_obs_end = observed_end_time(fp_all[:, 4], pass_times(t_det), t_window)
    t_end = t_obs_end if end == "observed" else float(t_window)
    keep = t_det <= t_end
    T_obs = observed_arrival(grid, xy[keep], t_det[keep], actual)
    fp = first_detections(grid, xy[keep], t_det[keep], T_obs)
    return {"T_obs": T_obs, "fp": fp, "t_end": t_end, "t_obs_end": t_obs_end, "t_window": float(t_window),
            "end_rule": end, "n_detections": int(len(det))}


def growth(T: np.ndarray, t_hours: np.ndarray, cell_ha: float) -> np.ndarray:
    """Burned area (ha) at each time: cells with arrival ≤ t."""
    v = np.sort(T[np.isfinite(T)].ravel())
    return np.searchsorted(v, t_hours, side="right") * cell_ha


@dataclass
class FireInputs:
    fire_id: str
    response: str
    reported_ha: float
    ignition_utc: pd.Timestamp
    ignition_xy: tuple[float, float]
    perimeter: object
    static: object
    weather: object
    ignition_shift_h: float = 0.0     # hours the start was moved earlier by FIRMS (S.IGNITION_FROM_FIRMS)


def earliest_ignition(ignition_utc: pd.Timestamp, ignition_xy, early: pd.DataFrame, prior: pd.DataFrame,
                      radius_m: float = S.IGN_FIRMS_RADIUS_M,
                      persistent_m: float = S.IGN_PERSISTENT_M) -> tuple[pd.Timestamp, int]:
    """The fire's start: the first FIRMS detection before the reported ignition that lies
    within ``radius_m`` of the ignition point and is not near any detection in ``prior``
    (a steady heat source seen days earlier, e.g. a gas flare); otherwise the reported
    ignition. ``early`` / ``prior``: columns x, y, t (UTC). Returns (start, detections used)."""
    if not len(early):
        return ignition_utc, 0
    x, y = early["x"].to_numpy(float), early["y"].to_numpy(float)
    near = np.hypot(x - ignition_xy[0], y - ignition_xy[1]) <= radius_m
    near &= (early["t"] < ignition_utc).to_numpy()
    if len(prior) and near.any():
        px, py = prior["x"].to_numpy(float), prior["y"].to_numpy(float)
        for i in np.flatnonzero(near):
            if (np.hypot(px - x[i], py - y[i]) <= persistent_m).any():
                near[i] = False
    if not near.any():
        return ignition_utc, 0
    return min(pd.Timestamp(early["t"][near].min()), ignition_utc), int(near.sum())


def adjust_ignition(inp: "FireInputs", firms_dir: Path = S.FIRMS_DIR) -> "FireInputs":
    """Move the start to the first credible FIRMS detection before the reported ignition
    (S.IGN_*), shifting the weather cube's ignition hour to match."""
    look = pd.Timedelta(hours=S.IGN_FIRMS_LOOKBACK_H)
    p0, p1 = (pd.Timedelta(days=d) for d in S.IGN_PERSISTENT_DAYS)
    early = load_detections(inp.perimeter, inp.ignition_utc - look, inp.ignition_utc, firms_dir)
    if not len(early):
        return inp
    prior = load_detections(inp.perimeter, inp.ignition_utc - p0, inp.ignition_utc - p1, firms_dir)
    start, n = earliest_ignition(inp.ignition_utc, inp.ignition_xy, early, prior)
    shift = (inp.ignition_utc - start) / pd.Timedelta(hours=1)
    t_ign = float(inp.weather.attrs["t_ign_hours"])
    shift = min(shift, t_ign)                                   # never before the cube's first hour
    if shift <= 1e-9:
        return inp
    inp.weather.attrs["t_ign_hours"] = t_ign - shift
    inp.weather.attrs["ignition_shift_h"] = shift
    logger.info("%s: ignition moved %.1f h earlier to the first FIRMS detection (%d nearby before the report)",
                inp.fire_id, shift, n)
    return replace(inp, ignition_utc=inp.ignition_utc - pd.Timedelta(hours=shift), ignition_shift_h=shift)


def load_fire(fire_id: str) -> FireInputs:
    from fbp.fires import load_fire_table
    from fbp.grid import load_static
    from fbp.weather import load_weather
    tier = load_fire_table("tier_a")
    row = tier[tier["year_firenumber"] == fire_id]
    if row.empty:
        raise SystemExit(f"{fire_id} is not a Tier A fire")
    row = row.iloc[0]
    geom = row["perim_geometry"]
    if not hasattr(geom, "geom_type"):
        geom = gpd.GeoSeries.from_wkb([geom], crs=S.CRS_BC).iloc[0]
    for name in ("static.npz", "weather.zarr"):
        if not (S.CASES_DIR / fire_id / name).exists():
            raise SystemExit(f"{fire_id}: no {name} in {S.CASES_DIR / fire_id}")
    resp = next((c for c in row.index if "RESPONSE" in str(c).upper()), None)
    inp = FireInputs(fire_id, str(row[resp]) if resp else "unknown", float(row.get("fire_size_ha", np.nan)),
                     pd.Timestamp(row["ignition_utc"]).tz_convert("UTC"), (row.geometry.x, row.geometry.y), geom,
                     load_static(fire_id), load_weather(fire_id))
    return adjust_ignition(inp) if S.IGNITION_FROM_FIRMS else inp


def load_detections(perimeter, t0: pd.Timestamp, t1: pd.Timestamp,
                    firms_dir: Path = S.FIRMS_DIR) -> pd.DataFrame:
    """FIRMS detections over the perimeter (buffered by half a pixel) between t0 and t1,
    low-confidence detections left out. Reads only the months needed."""
    months = pd.period_range(t0.tz_localize(None).to_period("M"), t1.tz_localize(None).to_period("M"), freq="M")
    files = [firms_dir / f"{m.strftime('%Y-%m')}.parquet" for m in months]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        logger.warning("FIRMS files missing: %s", ", ".join(missing))
    zone = perimeter.buffer(FIRMS_FOOTPRINT_M / 2)
    parts = []
    for f in files:
        if not f.exists():
            continue
        g = gpd.read_parquet(f)
        if not len(g) or "acq_datetime_utc" not in g:
            continue
        g = g.iloc[g.sindex.query(zone, predicate="intersects")]
        if "confidence" in g:
            g = g[g["confidence"].astype("string").str.lower() != "l"]
        parts.append(g)
    if not parts:
        return pd.DataFrame({"x": [], "y": [], "t": pd.to_datetime([], utc=True)})
    g = pd.concat(parts, ignore_index=True)
    t = pd.to_datetime(g["acq_datetime_utc"], utc=True)
    keep = (t >= t0) & (t <= t1)
    return pd.DataFrame({"x": g.geometry.x[keep].to_numpy(), "y": g.geometry.y[keep].to_numpy(), "t": t[keep]})


def _outline(ax, geom, grid, **kw):
    for p in getattr(geom, "geoms", [geom]):
        for ring in [p.exterior, *p.interiors]:
            x, y = np.asarray(ring.xy)
            ax.plot((x - grid.x0) / grid.res - 0.5, (grid.y1 - y) / grid.res - 0.5, **({"color": "k", "lw": 0.8} | kw))


def save_summary(table: pd.DataFrame, path: Path) -> Path:
    """Append rows to summary.csv, replacing earlier rows for the same fire, model and multiplier."""
    table = table.copy()
    if path.exists():
        old = pd.read_csv(path)
        key = set(zip(table["fire_id"], table["model"], table["mult"]))
        old = old[[(f, mo, m) not in key for f, mo, m in zip(old["fire_id"], old["model"], old["mult"])]]
        table = pd.concat([old, table], ignore_index=True)
    table = table.sort_values(["fire_id", "model", "mult"])
    try:
        table.to_csv(path, index=False, float_format="%.4g")
    except PermissionError:                      # usually open in Excel, which locks the file
        alt = path.with_name(f"{path.stem}_{pd.Timestamp.now():%Y%m%d_%H%M%S}.csv")
        table.to_csv(alt, index=False, float_format="%.4g")
        logger.warning("%s is locked (open in Excel?); wrote %s instead. Close it before the next run.",
                       path.name, alt.name)
        return alt
    return path
