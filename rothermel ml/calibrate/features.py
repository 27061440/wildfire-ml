
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

import config
from data.fuel_tables import FBP_CODES

logger = logging.getLogger("calibrate.features")

CALIB_DIR = config.OUT_DIR / "calibrate"
TABLE_DIR = CALIB_DIR / "fires"

MAX_SPAN_H = float("inf")       # was 48.0 until 10 Nov 2026 (see above)
MAX_HOURS_PER_ROW = 24
TEST_YEARS = (2025,)

FIT_FUELS = [c for c in FBP_CODES if c not in ("N", "W")]          # one-hot order (10 types)
N_FUEL = len(FIT_FUELS)

# Raw inputs per hour, in this column order
RAW_COLUMNS = ("fuel_id", "crown_closure_pct", "canopy_height_m", "hansen_cover_pct", "pct_conifer",
               "slope_rad", "wind10_ms", "wind_mid_ms", "m1", "m10", "mlive_woody", "solar_hour")
SUP_COLUMNS = ("dist_road_m", "dist_community_m", "hours_since_ign")

FEATURES_VERSION = 1
FEATURE_NAMES = ([f"fuel={c}" for c in FIT_FUELS] +
                 ["crown_closure", "canopy_height", "hansen_cover", "pct_conifer", "tan_slope",
                  "wind10", "wind_mid", "m1", "m10", "mlive_woody", "hour_sin", "hour_cos"])
SUP_NAMES = ["dist_road", "dist_community", "log_days_since_ign"]
Z_DIM, ZSUP_DIM = len(FEATURE_NAMES), len(SUP_NAMES)

# Fixed scales (typical range → about 0–1 or −1–1); the whole contract with the solver
ROAD_CAP_M, COMMUNITY_CAP_M = config.ROAD_DIST_CAP_M, config.COMMUNITY_DIST_CAP_M
SCALES = {"crown_closure": 100.0, "canopy_height": 30.0, "hansen_cover": 100.0, "pct_conifer": 100.0,
          "wind10": 10.0, "wind_mid": 5.0, "m1": 0.10, "m10": 0.10, "mlive_woody": 1.0}
DAYS_SCALE = math.log1p(config.FIRE_MAX_DAYS)


# ═══════════════════════════════════════════════════════════════════════════════
#  Shared feature builder (fit and solver)
# ═══════════════════════════════════════════════════════════════════════════════

_FUEL_INDEX = np.array([FIT_FUELS.index(c) if c in FIT_FUELS else -1 for c in FBP_CODES], np.int64)
_S = np.array([SCALES[k] for k in ("crown_closure", "canopy_height", "hansen_cover", "pct_conifer")] +
              [SCALES[k] for k in ("wind10", "wind_mid", "m1", "m10", "mlive_woody")])


@njit(cache=True)
def z_row(raw, out):
    """Network input z for one hour from RAW_COLUMNS values (``out`` length Z_DIM)."""
    for k in range(N_FUEL):
        out[k] = 0.0
    f = int(raw[0])
    if 0 <= f < _FUEL_INDEX.shape[0] and _FUEL_INDEX[f] >= 0:
        out[_FUEL_INDEX[f]] = 1.0
    j = N_FUEL
    for k in range(4):                                   # canopy: cc, height, hansen, conifer
        v = raw[1 + k]
        out[j + k] = min(max(v if v == v else 0.0, 0.0), 2.0 * _S[k]) / _S[k]
    out[j + 4] = min(math.tan(min(max(raw[5], 0.0), 1.4)), 2.0)
    for k in range(5):                                   # wind10, wind_mid, m1, m10, live woody
        v = raw[6 + k]
        out[j + 5 + k] = min(max(v if v == v else 0.0, 0.0), 4.0 * _S[4 + k]) / _S[4 + k]
    a = 2.0 * math.pi * raw[11] / 24.0
    out[j + 10] = math.sin(a)
    out[j + 11] = math.cos(a)


@njit(cache=True)
def zsup_row(sup, out):
    """Suppression input z_sup for one hour from SUP_COLUMNS values (``out`` length ZSUP_DIM)."""
    out[0] = min(max(sup[0], 0.0), ROAD_CAP_M) / ROAD_CAP_M
    out[1] = min(max(sup[1], 0.0), COMMUNITY_CAP_M) / COMMUNITY_CAP_M
    out[2] = math.log1p(max(sup[2], 0.0) / 24.0) / DAYS_SCALE


@njit(cache=True)
def _rows_kernel(raw, out, sup_mode):
    tmp = np.empty(raw.shape[1])
    o = np.empty(out.shape[1])
    for i in range(raw.shape[0]):
        for k in range(raw.shape[1]):
            tmp[k] = raw[i, k]
        if sup_mode:
            zsup_row(tmp, o)
        else:
            z_row(tmp, o)
        for k in range(out.shape[1]):
            out[i, k] = o[k]


def build_features(raw) -> np.ndarray:
    """(n, len(RAW_COLUMNS)) raw values → (n, Z_DIM) float32 network inputs."""
    raw = np.ascontiguousarray(np.asarray(raw, np.float64).reshape(-1, len(RAW_COLUMNS)))
    out = np.empty((raw.shape[0], Z_DIM))
    _rows_kernel(raw, out, False)
    return out.astype(np.float32)


def build_sup_features(sup) -> np.ndarray:
    """(n, len(SUP_COLUMNS)) raw values → (n, ZSUP_DIM) float32 suppression inputs."""
    sup = np.ascontiguousarray(np.asarray(sup, np.float64).reshape(-1, len(SUP_COLUMNS)))
    out = np.empty((sup.shape[0], ZSUP_DIM))
    _rows_kernel(sup, out, True)
    return out.astype(np.float32)


def suppression_gate(response) -> int:
    """g = 0 for Monitor fires, 1 for Modified, Full and missing response types."""
    return 0 if str(response).strip().lower() == "monitor" else 1


# ═══════════════════════════════════════════════════════════════════════════════
#  Hourly samples per triangle
# ═══════════════════════════════════════════════════════════════════════════════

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


_KERNEL = None


def _sample_kernel():
    """Compiled per-hour sampler (built on first use, so the solver can import this module)."""
    global _KERNEL
    if _KERNEL is None:
        from physics.spread_geometry import normal_speed
        from solver.mtt import _cell_state, _weather_at

        @njit
        def kernel(cells, hours, seg, dirs, width, x0, y1, res, ft, fuel, waf, slope_tan, aspect, wx, wx0,
                   wy1, wres, limit, rn_out, wind_out):
            one = np.ones_like(waf)
            for j in range(hours.shape[0]):
                i = cells[seg[j]]
                h = hours[j]
                rate, head, ecc = _cell_state(i, h, width, x0, y1, res, ft, fuel, waf, slope_tan, aspect, one,
                                              wx, wx0, wy1, wres, limit)
                rn_out[j] = normal_speed(rate, ecc, dirs[seg[j]] - head) if rate > 0 else 0.0
                r, c = i // width, i % width
                w = _weather_at(wx, h, x0 + (c + 0.5) * res, y1 - (r + 0.5) * res, wx0, wy1, wres)
                for k in range(7):
                    wind_out[j, k] = w[k]
        _KERNEL = kernel
    return _KERNEL


def sample_hours(packed, static, rows: pd.DataFrame, utc0_hour: float, max_hours: int = MAX_HOURS_PER_ROW
                 ) -> dict:
    """Hourly Rothermel normal rate and raw inputs for each triangle in ``rows`` (columns
    cx, cy, t_min, t_max, dir). Returns arrays seg (row index), hour, rn, raw, sup."""
    from pyproj import Transformer
    g, wg = packed.grid, packed.wgrid
    col = np.floor((rows["cx"].to_numpy(float) - g.x0) / g.res).astype(np.int64)
    row = np.floor((g.y1 - rows["cy"].to_numpy(float)) / g.res).astype(np.int64)
    if ((col < 0) | (col >= g.width) | (row < 0) | (row >= g.height)).any():
        raise ValueError("triangle centre outside the fire grid")
    cells = row * g.width + col
    n_hours = packed.weather.shape[0]
    h0 = np.clip(np.floor(packed.t_ign_hours + rows["t_min"].to_numpy(float)).astype(np.int64), 0, n_hours - 1)
    h1 = np.clip(np.floor(packed.t_ign_hours + rows["t_max"].to_numpy(float)).astype(np.int64), h0, n_hours - 1)
    lists = _hour_lists(h0, h1, max_hours)
    seg = np.repeat(np.arange(len(rows), dtype=np.int64), [len(x) for x in lists])
    hours = np.concatenate(lists).astype(np.int64) if lists else np.zeros(0, np.int64)
    rn = np.empty(len(hours))
    wx7 = np.empty((len(hours), 7))
    _sample_kernel()(cells, hours, seg, rows["dir"].to_numpy(float), g.width, g.x0, g.y1, g.res, packed.fuel_table,
                   packed.fuel_model, packed.waf, packed.slope_tan, packed.aspect, packed.weather, wg.x0, wg.y1,
                   wg.res, packed.wind_limit, rn, wx7)

    lon = Transformer.from_crs(config.CRS_BC, "EPSG:4326", always_xy=True).transform(
        rows["cx"].to_numpy(float), rows["cy"].to_numpy(float))[0]
    r_, c_ = row[seg], col[seg]
    st = lambda name: static.channel(name)[r_, c_].astype(np.float64)        # noqa: E731
    speed = np.hypot(wx7[:, 0], wx7[:, 1])
    raw = np.column_stack([
        static.fuel_id[r_, c_].astype(np.float64), st("crown_closure_pct"), st("canopy_height_m"),
        st("hansen_cover_pct"), st("pct_conifer"), st("slope_rad"), speed,
        speed / 1.15 * packed.waf[r_, c_], wx7[:, 2], wx7[:, 3], wx7[:, 6],
        np.mod(utc0_hour + hours + 0.5 + lon[seg] / 15.0, 24.0)])
    sup = np.column_stack([st("dist_road_m"), st("dist_community_m"), hours + 0.5 - packed.t_ign_hours])
    return {"seg": seg, "hour": hours, "rn": rn, "raw": raw, "sup": sup}


# ═══════════════════════════════════════════════════════════════════════════════
#  Per-fire calibration table
# ═══════════════════════════════════════════════════════════════════════════════

ROW_COLUMNS = ["fire_id", "year", "response", "gate", "cx", "cy", "t_min", "t_max", "span_h", "dir", "fbp",
               "rate_m_h", "rothermel_m_h", "y", "weight", "n_hours"]


def calibration_table(fire_id: str, year: int, response: str, packed, static, tri: pd.DataFrame,
                      utc0_hour: float, max_span_h: float = MAX_SPAN_H) -> tuple[pd.DataFrame, dict, dict]:
    """Kept triangles of one fire → (rows, hours, counts of what was left out and why)."""
    k = tri[tri["keep"].astype(bool)].copy()
    counts = {"kept_triangles": len(k)}
    span = k["t_max"] - k["t_min"]
    ok = span <= max_span_h
    counts["span_over_max"] = int((~ok).sum())
    k = k[ok]
    g = packed.grid
    col = np.clip(np.floor((k["cx"] - g.x0) / g.res).astype(int), 0, g.width - 1)
    row = np.clip(np.floor((g.y1 - k["cy"]) / g.res).astype(int), 0, g.height - 1)
    burn = packed.burnable[row, col]
    counts["non_burnable_centre"] = int((~burn).sum())
    k = k[burn & (k["rate_m_h"] > 0)].reset_index(drop=True)
    if not len(k):
        return pd.DataFrame(columns=ROW_COLUMNS), _empty_hours(), counts
    hrs = sample_hours(packed, static, k, utc0_hour)
    n = np.bincount(hrs["seg"], minlength=len(k))
    rn_mean = np.bincount(hrs["seg"], weights=hrs["rn"], minlength=len(k)) / np.maximum(n, 1)
    good = rn_mean > 0
    counts["rothermel_zero"] = int((~good).sum())
    fid_codes = static.fuel_id[np.clip(np.floor((g.y1 - k["cy"]) / g.res).astype(int), 0, g.height - 1),
                               np.clip(np.floor((k["cx"] - g.x0) / g.res).astype(int), 0, g.width - 1)]
    rows = pd.DataFrame({
        "fire_id": fire_id, "year": int(year), "response": str(response), "gate": suppression_gate(response),
        "cx": k["cx"], "cy": k["cy"], "t_min": k["t_min"], "t_max": k["t_max"], "span_h": k["t_max"] - k["t_min"],
        "dir": k["dir"], "fbp": [FBP_CODES[i] if 0 <= i < len(FBP_CODES) else "?" for i in fid_codes],
        "rate_m_h": k["rate_m_h"], "rothermel_m_h": rn_mean, "weight": k["weight"], "n_hours": n})
    with np.errstate(divide="ignore"):
        rows["y"] = np.log(rows["rate_m_h"] / rows["rothermel_m_h"])
    keep_idx = np.flatnonzero(good)
    remap = np.full(len(k), -1, np.int64)
    remap[keep_idx] = np.arange(len(keep_idx))
    m = remap[hrs["seg"]] >= 0
    hours = {"seg": remap[hrs["seg"]][m], "hour": hrs["hour"][m], "rn": hrs["rn"][m].astype(np.float32),
             "raw": hrs["raw"][m].astype(np.float32), "sup": hrs["sup"][m].astype(np.float32)}
    counts["rows"] = len(keep_idx)
    return rows.iloc[keep_idx].reset_index(drop=True)[ROW_COLUMNS], hours, counts


def _empty_hours() -> dict:
    return {"seg": np.zeros(0, np.int64), "hour": np.zeros(0, np.int64), "rn": np.zeros(0, np.float32),
            "raw": np.zeros((0, len(RAW_COLUMNS)), np.float32), "sup": np.zeros((0, len(SUP_COLUMNS)), np.float32)}


def save_fire_table(fire_id: str, rows: pd.DataFrame, hours: dict, counts: dict, out_dir: Path = TABLE_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(out_dir / f"{fire_id}_rows.parquet", index=False)
    np.savez_compressed(out_dir / f"{fire_id}_hours.npz", **hours,
                        meta=np.array(pd.Series({**counts, "fire_id": fire_id, "max_span_h": MAX_SPAN_H,
                                                 "max_hours_per_row": MAX_HOURS_PER_ROW}).to_json()))


def build_fire_table(fire_id: str, out_dir: Path = TABLE_DIR) -> dict:
    """Stage 6 triangles for one fire (fire.fire_rates) → calibration table on disk."""
    from fire import fire_rates, load_fire
    if int(fire_id[:4]) in TEST_YEARS:
        raise SystemExit(f"{fire_id}: {fire_id[:4]} is the test year; it is never used in calibration")
    inp = load_fire(fire_id)
    _, tri, packed = fire_rates(inp)
    t0 = pd.Timestamp(inp.weather.attrs["time_start"])
    utc0 = t0.hour + t0.minute / 60.0
    rows, hours, counts = calibration_table(fire_id, int(fire_id[:4]), inp.response, packed, inp.static, tri, utc0)
    hours.update(fire_daily(inp.weather.data, inp.weather.attrs["time_start"]))
    counts["ignition_shift_h"] = float(getattr(inp, "ignition_shift_h", 0.0))
    save_fire_table(fire_id, rows, hours, counts, out_dir)
    return counts


def fire_daily(cube: np.ndarray, time_start) -> dict:
    """The fire's daily weather (calibrate.burning) and the local day of each cube hour,
    stored with its table so active / quiet days can be recomputed for any rule."""
    from calibrate.burning import DAILY_FEATURES, daily_weather, hour_days
    daily = daily_weather(cube, time_start)
    if not np.array_equal(daily.index.to_numpy(), np.arange(len(daily))):
        raise ValueError("daily weather days are not 0 … n−1")
    return {"daily": daily[DAILY_FEATURES].to_numpy(np.float32),
            "hour_day": hour_days(time_start, cube.shape[0]).astype(np.int32)}


def default_fires(years=(2022, 2023, 2024)) -> list[str]:
    from data.fires import load_fire_table
    t = load_fire_table("tier_a")
    t = t[t["WILDFIRE_YEAR"].isin(years)]
    have = [f for f in t["year_firenumber"] if (config.CASES_DIR / f / "weather.zarr").exists()
            and (config.CASES_DIR / f / "static.npz").exists()]
    return sorted(have)


def build_tables(fires: list[str] | None = None, overwrite: bool = False, out_dir: Path = TABLE_DIR) -> pd.DataFrame:
    """Calibration tables for many fires; finished fires are skipped unless ``overwrite``.
    Returns one row of counts per fire (also written to calibrate/table_log.csv)."""
    fires = fires or default_fires()
    log = []
    for i, f in enumerate(fires, 1):
        if not overwrite and (out_dir / f"{f}_rows.parquet").exists():
            continue
        try:
            c = build_fire_table(f, out_dir)
            logger.info("[%d/%d] %s: %d rows (%d kept triangles; %d over %g h)", i, len(fires), f, c.get("rows", 0),
                        c["kept_triangles"], c["span_over_max"], MAX_SPAN_H)
            log.append({"fire_id": f, "status": "ok", **c})
        except SystemExit:
            raise
        except Exception as e:                                   # keep going; report at the end
            logger.warning("[%d/%d] %s failed: %s", i, len(fires), f, e)
            log.append({"fire_id": f, "status": f"failed: {e}"})
    df = pd.DataFrame(log)
    if len(df):
        path = CALIB_DIR / "table_log.csv"
        if path.exists():
            old = pd.read_csv(path)
            df = pd.concat([old[~old["fire_id"].isin(df["fire_id"])], df], ignore_index=True)
        df.to_csv(path, index=False)
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  Loading for the fit
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class CalibData:
    rows: pd.DataFrame          # one per triangle
    seg: np.ndarray             # (H,) row index of each hour
    rn: np.ndarray              # (H,) Rothermel normal rate, m/h
    z: np.ndarray               # (H, Z_DIM)
    zsup: np.ndarray            # (H, ZSUP_DIM)
    raw: np.ndarray             # (H, len(RAW_COLUMNS)) for diagnostics
    sup: np.ndarray             # (H, len(SUP_COLUMNS))
    act: np.ndarray | None = None   # (H,) 1 on active days, 0 on quiet days (burning rule); None = no rule
    rule: dict | None = None        # the burning rule ``act`` was computed with

    def subset(self, mask) -> "CalibData":
        mask = np.asarray(mask, bool)
        new = np.full(len(mask), -1, np.int64)
        new[mask] = np.arange(mask.sum())
        h = mask[self.seg]
        return CalibData(self.rows[mask].reset_index(drop=True), new[self.seg[h]], self.rn[h], self.z[h],
                         self.zsup[h], self.raw[h], self.sup[h], None if self.act is None else self.act[h],
                         self.rule)

    @property
    def fire_weights(self) -> np.ndarray:
        """Quality weight scaled so every fire has total weight 1 (large fires don't dominate)."""
        w = self.rows["weight"].to_numpy(float)
        tot = self.rows.groupby("fire_id")["weight"].transform("sum").to_numpy(float)
        return w / tot


def load_tables(years=(2022, 2023), fires: list[str] | None = None, in_dir: Path = TABLE_DIR,
                rule: dict | None | str = "default") -> CalibData:
    """Concatenate per-fire tables. 2025 is refused. ``rule``: the burning rule that marks
    each hour active or quiet ("default" = output/calibrate/burning.json if it exists;
    None = no rule, every hour active)."""
    from calibrate.burning import active_days, load_rule
    if any(int(y) in TEST_YEARS for y in years):
        raise SystemExit("2025 is the one-time test year and is never loaded for calibration")
    if isinstance(rule, str):
        rule = load_rule()
    paths = sorted(in_dir.glob("*_rows.parquet"))
    rows_l, seg_l, rn_l, raw_l, sup_l, act_l, off = [], [], [], [], [], [], 0
    for p in paths:
        fid = p.name[: -len("_rows.parquet")]
        if int(fid[:4]) not in years or (fires is not None and fid not in fires):
            continue
        r = pd.read_parquet(p)
        if not len(r):
            continue
        with np.load(in_dir / f"{fid}_hours.npz") as h:
            seg_l.append(h["seg"] + off), rn_l.append(h["rn"]), raw_l.append(h["raw"]), sup_l.append(h["sup"])
            if rule is not None:
                if "daily" not in h.files:
                    raise SystemExit(f"{fid}: table built before the burning rule existed; "
                                     "run `python train.py table --overwrite`")
                act_day = active_days(h["daily"].astype(np.float64), rule)
                act_l.append(act_day[h["hour_day"][h["hour"]]].astype(np.float32))
        rows_l.append(r)
        off += len(r)
    if not rows_l:
        raise SystemExit(f"No calibration tables for years {years} in {in_dir}; run `python train.py table`")
    raw, sup = np.concatenate(raw_l), np.concatenate(sup_l)
    return CalibData(pd.concat(rows_l, ignore_index=True), np.concatenate(seg_l), np.concatenate(rn_l).astype(np.float32),
                     build_features(raw), build_sup_features(sup), raw, sup,
                     np.concatenate(act_l) if rule is not None else None, rule)


# ═══════════════════════════════════════════════════════════════════════════════
#  Pooled α (version 6): the suppression gate as one more input
# ═══════════════════════════════════════════════════════════════════════════════

GATE_INPUT_NAME = "gate"            # last input of a pooled α: 0 Monitor, 1 Modified / Full
POOLED_INPUT_NAMES = FEATURE_NAMES + [GATE_INPUT_NAME]


def with_gate_input(d: CalibData, gate: int | None = None) -> CalibData:
    """The same data with z extended by one column, the fire's suppression gate g, for the
    pooled α(z, g) fitted on every fire (version 6). ``gate`` forces one value for every
    hour (used to measure what the model gives g); None takes each row's own gate."""
    if d.z.shape[1] != Z_DIM:
        raise ValueError(f"z has {d.z.shape[1]} columns; expected the plain {Z_DIM} (already extended?)")
    if gate is None:
        g = d.rows["gate"].to_numpy(np.float32)[d.seg]
    elif gate in (0, 1):
        g = np.full(len(d.seg), float(gate), np.float32)
    else:
        raise ValueError("gate must be 0, 1 or None")
    z = np.concatenate([d.z, g.reshape(-1, 1).astype(d.z.dtype)], axis=1)
    return CalibData(d.rows, d.seg, d.rn, z, d.zsup, d.raw, d.sup, d.act, d.rule)
