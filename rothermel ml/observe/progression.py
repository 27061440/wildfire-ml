"""
observe/progression.py – observed spread rates from FIRMS detections.

How a rate is measured:
  1. First sightings. Detections are binned into 375 m cells (the VIIRS pixel size);
     each cell keeps its earliest detection.
  2. Arrival time. Satellites pass a few times a day, so a cell first seen at time t
     caught fire somewhere between the previous pass over the fire and t. Its arrival
     is the midpoint of [previous pass, t], and the interval width is kept as its
     uncertainty. The ignition point is added at t = 0.
  3. Triangles. The arrival points are joined into a Delaunay triangulation; triangles
     whose centre is outside the final perimeter are dropped.
  4. Rate. In each triangle the arrival time is a plane T(x, y). Its gradient ∇T
     (hours per metre) points the way the front moved, and the front-normal spread
     rate is R_obs = 1 / |∇T| (m/h) in direction n̂ = ∇T / |∇T|.
  5. Filters. Triangles are dropped if an edge is over 3 km, the times span less than
     3 h (one pass cannot measure a rate), an angle is under 10° (very thin), or the
     rate is over 10 km/h (an artefact). Each dropped triangle keeps its reason.

The rates are averages over each triangle's time span. ``rothermel_normal`` gives the
matching Rothermel rate: the front-normal speed in direction n̂ at the triangle's
centre, averaged over the hours of that span (α = s = 1). Their ratio is the Stage 7
target y = log(R_obs / R_n^Rothermel).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

CELL_M = 375.0              # first sightings per VIIRS-sized cell
PASS_GAP_H = 0.25           # acquisition times closer than this are one satellite pass
MAX_EDGE_M = 3000.0
MIN_SPAN_H = 3.0
MIN_ANGLE_DEG = 10.0
MAX_RATE_M_H = 10_000.0


def first_sightings(xy: np.ndarray, t_hours: np.ndarray, cell_m: float = CELL_M) -> pd.DataFrame:
    """Earliest detection in each ``cell_m`` cell: columns x, y, t_det (hours after ignition)."""
    xy, t = np.asarray(xy, float).reshape(-1, 2), np.asarray(t_hours, float)
    if not len(t):
        return pd.DataFrame({"x": [], "y": [], "t_det": []})
    df = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "t_det": t,
                       "cx": np.floor(xy[:, 0] / cell_m).astype(np.int64),
                       "cy": np.floor(xy[:, 1] / cell_m).astype(np.int64)})
    df = df.sort_values("t_det").drop_duplicates(["cx", "cy"], keep="first")
    return df[["x", "y", "t_det"]].reset_index(drop=True)


def pass_times(t_hours: np.ndarray, gap_h: float = PASS_GAP_H) -> np.ndarray:
    """Distinct satellite passes over the fire: acquisition times grouped when closer than ``gap_h``."""
    t = np.sort(np.asarray(t_hours, float))
    if not len(t):
        return t
    starts = np.r_[True, np.diff(t) > gap_h]
    return t[starts]


def arrival_estimates(first: pd.DataFrame, passes: np.ndarray, ignition_xy=None) -> pd.DataFrame:
    """Arrival time per first sighting: midpoint of [previous pass, detection], interval
    width kept as ``t_width``; the ignition point is added at t = 0 (width 0). Sightings
    with no earlier pass start their interval at the ignition."""
    t = first["t_det"].to_numpy(float)
    k = np.searchsorted(passes, t - PASS_GAP_H / 2, side="left") - 1
    prev = np.where(k >= 0, passes[np.clip(k, 0, None)], 0.0) if len(passes) else np.zeros_like(t)
    prev = np.clip(np.minimum(prev, t), 0.0, None)
    out = pd.DataFrame({"x": first["x"].to_numpy(float), "y": first["y"].to_numpy(float),
                        "t": (prev + t) / 2.0, "t_width": t - prev, "source": "firms"})
    if ignition_xy is not None:
        out = pd.concat([pd.DataFrame({"x": [float(ignition_xy[0])], "y": [float(ignition_xy[1])], "t": [0.0],
                                       "t_width": [0.0], "source": ["ignition"]}), out], ignore_index=True)
    return out


def triangulate_front(points: pd.DataFrame, perimeter=None) -> np.ndarray:
    """Delaunay triangles (k, 3) of the arrival points, keeping those whose centre is
    inside ``perimeter`` (if given)."""
    from scipy.spatial import Delaunay
    xy = points[["x", "y"]].to_numpy(float)
    if len(xy) < 3:
        return np.zeros((0, 3), np.int64)
    try:
        tri = Delaunay(xy).simplices.astype(np.int64)
    except Exception:                                   # all points on a line
        return np.zeros((0, 3), np.int64)
    if perimeter is not None and len(tri):
        import shapely
        c = xy[tri].mean(axis=1)
        tri = tri[shapely.contains_xy(perimeter, c[:, 0], c[:, 1])]
    return tri


def triangle_rates(points: pd.DataFrame, tri: np.ndarray) -> pd.DataFrame:
    """Plane fit of arrival time in each triangle → observed front-normal rate and direction.

    Columns: cx, cy (centre), t_mean, t_min, t_max (h), gx, gy (∇T, h/m), rate_m_h,
    dir (radians clockwise from grid north, the way the front moved), max_edge_m,
    min_angle_deg, t_width (mean arrival uncertainty, h), has_ignition.
    """
    xy = points[["x", "y"]].to_numpy(float)
    t = points["t"].to_numpy(float)
    w = points["t_width"].to_numpy(float)
    ign = (points["source"] == "ignition").to_numpy()
    if not len(tri):
        cols = ["cx", "cy", "t_mean", "t_min", "t_max", "gx", "gy", "rate_m_h", "dir", "max_edge_m",
                "min_angle_deg", "t_width", "has_ignition"]
        return pd.DataFrame({c: [] for c in cols})
    p, tt = xy[tri], t[tri]                              # (k, 3, 2), (k, 3)
    d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    dt1, dt2 = tt[:, 1] - tt[:, 0], tt[:, 2] - tt[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        gx = (dt1 * d2[:, 1] - dt2 * d1[:, 1]) / det
        gy = (d1[:, 0] * dt2 - d2[:, 0] * dt1) / det
        gn = np.hypot(gx, gy)
        rate = 1.0 / gn
    edges = np.stack([np.linalg.norm(p[:, 1] - p[:, 0], axis=1), np.linalg.norm(p[:, 2] - p[:, 1], axis=1),
                      np.linalg.norm(p[:, 0] - p[:, 2], axis=1)], axis=1)
    a, b, c = edges[:, 1], edges[:, 2], edges[:, 0]      # sides opposite vertices 0, 1, 2
    with np.errstate(divide="ignore", invalid="ignore"):
        ang = np.degrees(np.stack([
            np.arccos(np.clip((b * b + c * c - a * a) / (2 * b * c), -1, 1)),
            np.arccos(np.clip((a * a + c * c - b * b) / (2 * a * c), -1, 1)),
            np.arccos(np.clip((a * a + b * b - c * c) / (2 * a * b), -1, 1))], axis=1))
    return pd.DataFrame({
        "cx": p[:, :, 0].mean(axis=1), "cy": p[:, :, 1].mean(axis=1),
        "t_mean": tt.mean(axis=1), "t_min": tt.min(axis=1), "t_max": tt.max(axis=1),
        "gx": gx, "gy": gy, "rate_m_h": rate, "dir": np.mod(np.arctan2(gx, gy), 2 * np.pi),
        "max_edge_m": edges.max(axis=1), "min_angle_deg": np.nan_to_num(ang.min(axis=1)),
        "t_width": w[tri].mean(axis=1), "has_ignition": ign[tri].any(axis=1),
        "v0": tri[:, 0], "v1": tri[:, 1], "v2": tri[:, 2],
    })


def filter_rates(rates: pd.DataFrame) -> pd.DataFrame:
    """Adds ``keep`` and ``drop_reason`` (first failing rule) to the triangle table."""
    r = rates.copy()
    reason = pd.Series("", index=r.index, dtype=object)
    rules = [
        ("edge over 3 km", r["max_edge_m"] > MAX_EDGE_M),
        ("times span under 3 h", (r["t_max"] - r["t_min"]) < MIN_SPAN_H),
        ("thin triangle", r["min_angle_deg"] < MIN_ANGLE_DEG),
        ("no gradient", ~np.isfinite(r["rate_m_h"])),
        ("rate over 10 km/h", r["rate_m_h"] > MAX_RATE_M_H),
    ]
    for name, bad in rules:
        reason[(reason == "") & bad.to_numpy()] = name
    r["drop_reason"] = reason
    r["keep"] = reason == ""
    # weight: precise arrival times count more (1 / (1 + mean interval width / span))
    span = (r["t_max"] - r["t_min"]).clip(lower=1e-6)
    r["weight"] = 1.0 / (1.0 + r["t_width"] / span)
    return r


def observed_rates(xy: np.ndarray, t_hours: np.ndarray, perimeter=None, ignition_xy=None
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All of Stage 6 for one fire: detections (EPSG:3005, hours after ignition) →
    (arrival points, triangle table with keep / drop_reason). Detections before the
    reported ignition are left out."""
    t = np.asarray(t_hours, float)
    ok = t >= 0
    first = first_sightings(np.asarray(xy, float).reshape(-1, 2)[ok], t[ok])
    pts = arrival_estimates(first, pass_times(t[ok]), ignition_xy)
    tri = triangulate_front(pts, perimeter)
    return pts, filter_rates(triangle_rates(pts, tri))


def rothermel_normal(packed, rates: pd.DataFrame) -> pd.DataFrame:
    """Rothermel front-normal rate (α = s = 1) for each triangle: at the cell holding its
    centre, in its direction n̂, averaged over the hours from t_min to t_max (hours where
    fuel is too wet count as 0). Adds rothermel_m_h, rothermel_head_m_h (mean head rate),
    fuel_model, and ratio = rate_m_h / rothermel_m_h."""
    from physics.spread_geometry import normal_speed
    from solver.mtt import _cell_state
    g, wg = packed.grid, packed.wgrid
    n_hours = packed.weather.shape[0]
    out_n = np.full(len(rates), np.nan)
    out_h = np.full(len(rates), np.nan)
    fm = np.full(len(rates), -1, np.int64)
    for k, row in enumerate(rates.itertuples(index=False)):
        c = int(math.floor((row.cx - g.x0) / g.res))
        r = int(math.floor((g.y1 - row.cy) / g.res))
        if not (0 <= r < g.height and 0 <= c < g.width):
            continue
        fm[k] = packed.fuel_model[r, c]
        if not packed.burnable[r, c]:
            out_n[k] = out_h[k] = 0.0
            continue
        h0 = int(math.floor(packed.t_ign_hours + row.t_min))
        h1 = int(math.floor(packed.t_ign_hours + row.t_max))
        h0, h1 = max(h0, 0), min(max(h1, h0), n_hours - 1)
        rn, rh = [], []
        for hour in range(h0, h1 + 1):
            st = _cell_state(r * g.width + c, hour, g.width, g.x0, g.y1, g.res, packed.fuel_table,
                             packed.fuel_model, packed.waf, packed.slope_tan, packed.aspect, packed.mult,
                             packed.weather, wg.x0, wg.y1, wg.res, packed.wind_limit)
            rate, head, ecc = st
            rh.append(rate)
            rn.append(normal_speed(rate, ecc, row.dir - head) if rate > 0 else 0.0)
        out_n[k], out_h[k] = float(np.mean(rn)), float(np.mean(rh))
    res = rates.copy()
    res["rothermel_m_h"] = out_n
    res["rothermel_head_m_h"] = out_h
    res["fuel_model"] = fm
    with np.errstate(divide="ignore", invalid="ignore"):
        res["ratio"] = res["rate_m_h"] / res["rothermel_m_h"]
    return res
