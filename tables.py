"""
Training tables: observed spread rates (FIRMS) next to the FBP rate, with every input a model
that builds on FBP could use. One pair of files per 2022–2024 fire, in additional data/training tables/:

  <fire>_rows.parquet   one row per observed rate (a FIRMS triangle, see observed.py): fire_id, year,
                        response, gate (0 Monitor, 1 Modified / Full), cx, cy, t_min, t_max, span_h,
                        dir, fbp (BC fuel type), rate_m_h (observed), fbp_m_h (mean FBP front-normal
                        rate), fbp_head_m_h, y = log(rate_m_h / fbp_m_h), weight (quality), n_hours
  <fire>_hours.npz      the hours each row spans (at most 24, evenly spread over the day):
                        seg (row), hour (cube hour), rn (FBP front-normal rate, m/h),
                        raw (RAW_COLUMNS), sup (SUP_COLUMNS), fbp (cells.FBP_COLUMNS)

raw, sup and fbp are all known to a solver at that cell and hour, so they may be model inputs.
rate_m_h, y, weight, span_h, t_min and t_max are observations and must never be inputs.

Left out: triangles dropped by observed.filter_rates, non-fuel centres, and triangles where FBP gives
no spread in any sampled hour. 2025 is refused everywhere (the one-time final test).

    python run_fbp.py table
    from fbp.tables import load_tables; d = load_tables((2022, 2023))
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from fbp import settings as S
from fbp.cells import FBP_COLUMNS, _bilinear, prepare_fbp, sample
from fbp.grid import FBP_CODES
from fbp.weather import CUBE_CHANNELS

logger = logging.getLogger("fbp.tables")

TABLE_DIR = S.TABLE_DIR
TABLE_VERSION = 2                   # 2: no Rothermel columns
MAX_HOURS_PER_ROW = 24
ROW_COLUMNS = ["fire_id", "year", "response", "gate", "cx", "cy", "t_min", "t_max", "span_h", "dir", "fbp",
               "rate_m_h", "fbp_m_h", "fbp_head_m_h", "y", "weight", "n_hours"]
RAW_COLUMNS = ("fuel_id", "crown_closure_pct", "canopy_height_m", "hansen_cover_pct", "pct_conifer", "slope_rad",
               "wind10_ms", "m1", "m10", "mlive_woody", "solar_hour")
SUP_COLUMNS = ("dist_road_m", "dist_community_m", "hours_since_ign")


def refuse_test_year(fire_id: str) -> None:
    if int(fire_id[:4]) in S.TEST_YEARS:
        raise SystemExit(f"{fire_id}: {fire_id[:4]} is the one-time test year; refused")


def suppression_gate(response) -> int:
    """g = 0 for Monitor fires, 1 for Modified, Full and missing response types."""
    return 0 if str(response).strip().lower() == "monitor" else 1


def sample_step(n: int, max_hours: int) -> int:
    """Step (hours) for sampling a span of n hours with at most ``max_hours`` samples: the
    smallest s ≥ ceil(n / max_hours) with gcd(s, 24) ≤ 3, so the samples fall on at least 8
    evenly spaced times of day (never the same hour every day)."""
    s = max(1, -(-n // max_hours))
    while s > 1 and math.gcd(s, 24) > 3:
        s += 1
    return s


def _hour_lists(h0: np.ndarray, h1: np.ndarray, max_hours: int) -> list[np.ndarray]:
    out = []
    for a, b in zip(h0, h1):
        n = int(b - a + 1)
        out.append(np.arange(a, b + 1, sample_step(n, max_hours), dtype=np.int64))
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  One fire
# ═══════════════════════════════════════════════════════════════════════════════

@njit(cache=True)
def _weather_samples(arr, hours, x, y, wx0, wy1, wres, out):
    for j in range(hours.shape[0]):
        for k in range(arr.shape[1]):
            out[j, k] = _bilinear(arr, hours[j], k, x[j], y[j], wx0, wy1, wres)


def fire_triangles(inp, firms_dir: Path = S.FIRMS_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(arrival points, triangle table) of one fire from its FIRMS detections."""
    from fbp.fires import load_detections
    from fbp.observed import observed_rates
    t_end = inp.weather.data.shape[0] - float(inp.weather.attrs["t_ign_hours"])
    det = load_detections(inp.perimeter, inp.ignition_utc - pd.Timedelta(hours=12),
                          inp.ignition_utc + pd.Timedelta(hours=t_end), firms_dir)
    t_det = ((det["t"] - inp.ignition_utc) / pd.Timedelta(hours=1)).to_numpy(float)
    return observed_rates(det[["x", "y"]].to_numpy(float), t_det, inp.perimeter, inp.ignition_xy)


def training_table(fire_id: str, response: str, fpk, static, weather, tri: pd.DataFrame
                   ) -> tuple[pd.DataFrame, dict, dict]:
    """Kept triangles of one fire → (rows, hours, counts of what was left out and why)."""
    from pyproj import Transformer
    g, wg = fpk.grid, fpk.wgrid
    k = tri[tri["keep"].astype(bool)].copy()
    counts = {"kept_triangles": len(k)}
    cell = lambda d: (np.clip(np.floor((g.y1 - d["cy"].to_numpy(float)) / g.res).astype(np.int64), 0, g.height - 1),   # noqa: E731
                      np.clip(np.floor((d["cx"].to_numpy(float) - g.x0) / g.res).astype(np.int64), 0, g.width - 1))
    burn = fpk.burnable[cell(k)]
    counts["non_burnable_centre"] = int((~burn).sum())
    k = k[burn & (k["rate_m_h"] > 0).to_numpy()].reset_index(drop=True)
    row, col = cell(k)
    n_hours = fpk.weather.shape[0]
    h0 = np.clip(np.floor(fpk.t_ign_hours + k["t_min"].to_numpy(float)).astype(np.int64), 0, n_hours - 1)
    h1 = np.clip(np.floor(fpk.t_ign_hours + k["t_max"].to_numpy(float)).astype(np.int64), h0, n_hours - 1)
    lists = _hour_lists(h0, h1, MAX_HOURS_PER_ROW)
    n = np.array([len(x) for x in lists], np.int64)
    seg = np.repeat(np.arange(len(k), dtype=np.int64), n)
    hours = np.concatenate(lists) if lists else np.zeros(0, np.int64)
    s = sample(fpk, row * g.width + col, hours, seg, k["dir"].to_numpy(float))

    r_, c_ = row[seg], col[seg]
    names = ["u_ms", "v_ms", "m1", "m10", "mlive_woody"]
    wx = np.ascontiguousarray(np.asarray(weather.data)[:, [CUBE_CHANNELS.index(c) for c in names]], np.float64)
    w = np.empty((len(hours), len(names)))
    _weather_samples(wx, hours, g.x0 + (c_ + 0.5) * g.res, g.y1 - (r_ + 0.5) * g.res, wg.x0, wg.y1, wg.res, w)
    lon = np.asarray(Transformer.from_crs(S.CRS_BC, "EPSG:4326", always_xy=True).transform(
        k["cx"].to_numpy(float), k["cy"].to_numpy(float))[0])
    t0 = pd.Timestamp(weather.attrs["time_start"])
    st = lambda name: static.channel(name)[r_, c_].astype(np.float64)                                    # noqa: E731
    raw = np.column_stack([
        static.fuel_id[r_, c_].astype(np.float64), st("crown_closure_pct"), st("canopy_height_m"),
        st("hansen_cover_pct"), st("pct_conifer"), st("slope_rad"), np.hypot(w[:, 0], w[:, 1]), w[:, 2], w[:, 3],
        w[:, 4], np.mod(t0.hour + t0.minute / 60.0 + hours + 0.5 + lon[seg] / 15.0, 24.0)])
    sup = np.column_stack([st("dist_road_m"), st("dist_community_m"), hours + 0.5 - fpk.t_ign_hours])

    mean = lambda v: np.bincount(seg, weights=v, minlength=len(k)) / np.maximum(n, 1)                     # noqa: E731
    fbp_mean = mean(s["rn"])
    good = fbp_mean > 0
    counts["fbp_zero"] = int((~good).sum())
    fid = static.fuel_id[row, col]
    rows = pd.DataFrame({
        "fire_id": fire_id, "year": int(fire_id[:4]), "response": str(response), "gate": suppression_gate(response),
        "cx": k["cx"], "cy": k["cy"], "t_min": k["t_min"], "t_max": k["t_max"], "span_h": k["t_max"] - k["t_min"],
        "dir": k["dir"], "fbp": [FBP_CODES[i] for i in fid], "rate_m_h": k["rate_m_h"], "fbp_m_h": fbp_mean,
        "fbp_head_m_h": mean(s["head"]), "weight": k["weight"], "n_hours": n})
    with np.errstate(divide="ignore"):
        rows["y"] = np.log(rows["rate_m_h"] / rows["fbp_m_h"])
    m = good[seg]
    out = {"seg": (np.cumsum(good) - 1)[seg[m]].astype(np.int64), "hour": hours[m]}
    out.update({a: v[m].astype(np.float32) for a, v in (("rn", s["rn"]), ("raw", raw), ("sup", sup), ("fbp", s["fbp"]))})
    counts["rows"] = int(good.sum())
    return rows[good].reset_index(drop=True)[ROW_COLUMNS], out, counts


def save_fire_table(fire_id: str, rows: pd.DataFrame, hours: dict, counts: dict, out_dir: Path = TABLE_DIR) -> None:
    refuse_test_year(fire_id)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {**counts, "fire_id": fire_id, "table_version": TABLE_VERSION, "fbp_columns": list(FBP_COLUMNS),
            "raw_columns": list(RAW_COLUMNS), "sup_columns": list(SUP_COLUMNS)}
    np.savez_compressed(out_dir / f"{fire_id}_hours.npz", **hours, meta=np.array(json.dumps(meta)))
    rows.to_parquet(out_dir / f"{fire_id}_rows.parquet", index=False)       # last: its presence marks the fire finished


def build_fire_table(fire_id: str, out_dir: Path = TABLE_DIR) -> dict:
    from fbp.fires import load_fire
    from fbp.fwi_cube import load_fwi
    refuse_test_year(fire_id)
    inp = load_fire(fire_id)
    fpk = prepare_fbp(inp.static, inp.weather, load_fwi(fire_id))
    rows, hours, counts = training_table(fire_id, inp.response, fpk, inp.static, inp.weather, fire_triangles(inp)[1])
    counts["ignition_shift_h"] = float(inp.ignition_shift_h)
    save_fire_table(fire_id, rows, hours, counts, out_dir)
    return counts


def default_fires(years=(2022, 2023, 2024)) -> list[str]:
    """Study fires of these years that have static, weather and FWI files."""
    from fbp.fires import load_fire_table
    ids = load_fire_table("tier_a")["year_firenumber"].astype(str)
    return sorted(f for f in ids if int(f[:4]) in years and all(
        (S.CASES_DIR / f / n).exists() for n in ("static.npz", "weather.zarr", S.FWI_NAME)))


def build_tables(fires: list[str] | None = None, overwrite: bool = False, out_dir: Path = TABLE_DIR) -> pd.DataFrame:
    """Tables for many fires; finished fires are skipped unless ``overwrite``. Returns one row of
    counts per fire (also written to table_log.csv)."""
    out_dir = Path(out_dir)
    fires = fires or default_fires()
    for f in fires:
        refuse_test_year(f)
    log = []
    for i, f in enumerate(fires, 1):
        if not overwrite and (out_dir / f"{f}_rows.parquet").exists():
            continue
        try:
            c = build_fire_table(f, out_dir)
            logger.info("[%d/%d] %s: %d rows (%d kept triangles; %d no FBP spread)", i, len(fires), f, c["rows"],
                        c["kept_triangles"], c["fbp_zero"])
            log.append({"fire_id": f, "status": "ok", **c})
        except Exception as e:                                   # keep going; report at the end
            logger.warning("[%d/%d] %s failed: %s", i, len(fires), f, e)
            log.append({"fire_id": f, "status": f"failed: {e}"})
    df = pd.DataFrame(log)
    if len(df):
        path = out_dir / "table_log.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            old = pd.read_csv(path)
            df = pd.concat([old[~old["fire_id"].isin(df["fire_id"])], df], ignore_index=True)
        df.to_csv(path, index=False)
        df = df[df["fire_id"].isin([r["fire_id"] for r in log])]
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  Loading
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class TrainingData:
    rows: pd.DataFrame          # one per observed rate (ROW_COLUMNS)
    seg: np.ndarray             # (H,) row of each hour
    rn: np.ndarray              # (H,) FBP front-normal rate, m/h
    raw: np.ndarray             # (H, len(RAW_COLUMNS))
    sup: np.ndarray             # (H, len(SUP_COLUMNS))
    fbp: np.ndarray             # (H, len(FBP_COLUMNS))
    hour: np.ndarray            # (H,) cube hour

    def fbp_col(self, name: str) -> np.ndarray:
        return self.fbp[:, FBP_COLUMNS.index(name)]

    def raw_col(self, name: str) -> np.ndarray:
        return self.raw[:, RAW_COLUMNS.index(name)]


def load_tables(years=(2022, 2023), in_dir: Path = TABLE_DIR) -> TrainingData:
    """All tables of ``years`` in one. 2025 is refused."""
    if any(int(y) in S.TEST_YEARS for y in years):
        raise SystemExit("2025 is the one-time test year and is never loaded for fitting")
    rows, parts, off = [], [], 0
    for p in sorted(Path(in_dir).glob("*_rows.parquet")):
        fid = p.name[: -len("_rows.parquet")]
        if int(fid[:4]) not in years:
            continue
        r = pd.read_parquet(p)
        if not len(r):
            continue
        with np.load(Path(in_dir) / f"{fid}_hours.npz") as h:
            meta = json.loads(str(h["meta"]))
            if (meta["fbp_columns"], meta["raw_columns"]) != (list(FBP_COLUMNS), list(RAW_COLUMNS)):
                raise SystemExit(f"{fid}: table built with other columns; run `python run_fbp.py table --overwrite`")
            parts.append((h["seg"] + off, h["rn"], h["raw"], h["sup"], h["fbp"], h["hour"]))
        rows.append(r)
        off += len(r)
    if not rows:
        raise SystemExit(f"No training tables for {', '.join(map(str, years))} in {in_dir}; "
                         "run `python run_fbp.py table`")
    return TrainingData(pd.concat(rows, ignore_index=True), *(np.concatenate(c) for c in zip(*parts)))


def summarise(d: TrainingData, by: str = "fbp") -> pd.DataFrame:
    """Observed ÷ FBP by group (``fbp`` = fuel type, or ``response``)."""
    out = []
    for name, g in [("all", d.rows)] + list(d.rows.groupby(by)):
        y, w = g["y"].to_numpy(float), g["weight"].to_numpy(float)
        o = np.argsort(y)
        cw = np.cumsum(w[o])
        out.append({by: name, "rows": len(g), "fires": g["fire_id"].nunique(),
                    "median_obs_m_h": float(g["rate_m_h"].median()), "median_fbp_m_h": float(g["fbp_m_h"].median()),
                    "median_ratio": float(np.exp(np.median(y))),
                    "weighted_median_ratio": float(np.exp(y[o][np.searchsorted(cw, cw[-1] / 2)])),
                    "share_obs_faster": float((y > 0).mean())})
    return pd.DataFrame(out)
