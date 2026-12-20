"""
fbp/cells.py – the FBP rate of spread for any fire-grid cell and hour.

:func:`prepare_fbp` packs a fire's static layers, weather cube and fire weather codes into
plain arrays; :func:`cell_state`
(compiled) gives one cell's head rate (m/h), head direction and ellipse eccentricity at
one cube hour, exactly as a solver would use them; :func:`sample` evaluates many
(cell, hour) pairs at once and also returns the front-normal rate in a given direction
and the FBP quantities used as model inputs (FBP_COLUMNS).

Per cell and hour:
  - weather (u, v, live herbaceous moisture, temperature, RH, rain) and FWI codes
    (hourly FFMC, BUI, daily codes) bilinear from the 5-km weather grid at the cell
    centre;
  - fuel type from the BC fuel type layer and the season (settings.py: D-1 / M-1 leafless
    before green-up and after leaf fall, D-2 / M-2 between; O-1a before green-up, O-1b
    after); percent conifer from static.npz, where C-1/C-4/C-6 were folded into C-2/C-3;
  - 10-m wind speed (km/h) and the direction it blows towards (grid frame), slope (%) and
    upslope direction from static.npz, grass curing from the live herbaceous moisture
    (settings.py), D0 from the cell's latitude, longitude and elevation, the local day of
    year for foliar moisture;
  - equations.fbp_point → ROS (m/min) × 60 = head rate (m/h), RAZ, eccentricity from LB.
ROS at cffdrs' 1e-6 m/min floor (equations.NO_SPREAD_M_MIN) is reported as 0: no spread
(e.g. D-2 below BUI 80).

Front-normal rate in direction n̂: geometry.normal_speed(R_head, e, n̂ − RAZ), the
ellipse cffdrs uses for spread at an angle (see fbp/equations.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit

from fbp import settings as S
from fbp.grid import Grid
from fbp import equations as P
from fbp.geometry import normal_speed

WX_CHANNELS = ["u_ms", "v_ms", "mlive_herb", "t2m_c", "rh_pct", "precip_mm"]     # taken from weather.zarr
FWI_USED = ["ffmc_h", "ffmc_d", "dmc", "dc", "bui", "isi_d", "fwi_d"]             # from fwi.zarr (all channels)

# Seasonal FBP type for each BC fuel type code (grid.FBP_CODES):
# (before green-up, green-up to leaf fall, after leaf fall); −1 = non-burnable.
BC_TO_FBP = {"C-2": ("C2", "C2", "C2"), "C-3": ("C3", "C3", "C3"), "C-5": ("C5", "C5", "C5"),
             "C-7": ("C7", "C7", "C7"), "D-1/2": ("D1", "D2", "D1"), "M-1/2": ("M1", "M2", "M1"),
             "O-1a/b": ("O1A", "O1B", "O1B"), "S-1": ("S1", "S1", "S1"), "S-2": ("S2", "S2", "S2"),
             "S-3": ("S3", "S3", "S3"), "N": None, "W": None}

# Per-hour FBP quantities kept for the training tables (all known to a solver at that
# cell and hour; none uses the observed fire)
FBP_COLUMNS = ("fbp_type", "ffmc_h", "bui", "ffmc_d", "dmc", "dc", "isi_d", "fwi_d", "ws10_kmh", "wsv_kmh", "isi",
               "ros_head_m_h", "raz", "lb", "bros_m_h", "fros_m_h", "cfb", "sfc_kg_m2", "tfc_kg_m2", "hfi_kw_m",
               "fmc_pct", "curing_pct", "gs_pct", "t2m_c", "rh_pct", "precip_mm")
N_FBP_COLUMNS = len(FBP_COLUMNS)


@dataclass
class FBPPacked:
    """Everything the compiled FBP cell state needs, as plain arrays."""
    grid: Grid
    wgrid: Grid
    ft_phase: np.ndarray        # (3, h, w) int64 cffdrs_py fuel code per season phase; −1 non-burnable
    burnable: np.ndarray        # (h, w) bool
    pc: np.ndarray              # (h, w) percent conifer
    gs: np.ndarray              # (h, w) slope, %
    saz: np.ndarray             # (h, w) upslope direction, rad, grid frame
    d0: np.ndarray              # (h, w) day of year of minimum foliar moisture
    mult: np.ndarray            # (h, w) rate multiplier (1)
    weather: np.ndarray         # (T, 6, wh, ww) WX_CHANNELS
    fwi: np.ndarray             # (T, 7, wh, ww) FWI_USED
    hour_doy: np.ndarray        # (T,) local (LST) day of year of each cube hour
    hour_phase: np.ndarray      # (T,) 0 before green-up, 1 green, 2 after leaf fall
    t_ign_hours: float
    gfl: float


def season_phase(times_utc) -> tuple[np.ndarray, np.ndarray]:
    """(day of year, season phase) of each hour, in local standard time."""
    from fbp.fwi_cube import to_local
    local = to_local(times_utc)
    md = local.month.to_numpy() * 100 + local.day.to_numpy()
    g = S.GREENUP_MONTH_DAY[0] * 100 + S.GREENUP_MONTH_DAY[1]
    f = S.LEAF_OFF_MONTH_DAY[0] * 100 + S.LEAF_OFF_MONTH_DAY[1]
    if not g < f:
        raise ValueError("green-up must come before leaf fall in the year")
    phase = np.where(md < g, 0, np.where(md < f, 1, 2)).astype(np.int64)
    return local.dayofyear.to_numpy().astype(np.int64), phase


def fbp_type_raster(fuel_id: np.ndarray) -> np.ndarray:
    """(3, h, w) cffdrs_py fuel code per season phase from static.npz's fuel_id."""
    from fbp.grid import FBP_CODES
    lut = np.full((3, len(FBP_CODES)), -1, np.int64)
    for i, code in enumerate(FBP_CODES):
        m = BC_TO_FBP[code]
        if m is not None:
            lut[:, i] = [P.FUEL_CODE[n] for n in m]
    fid = np.asarray(fuel_id).astype(np.int64)
    out = np.full((3,) + fid.shape, -1, np.int64)
    ok = (fid >= 0) & (fid < len(FBP_CODES))
    for p in range(3):
        out[p][ok] = lut[p, fid[ok]]
    return out


@njit(cache=True)
def _d0_grid(lat, lon_w, elv):
    out = np.empty(lat.shape[0])
    for k in range(lat.shape[0]):
        out[k] = P.fmc_minimum_date(lat[k], lon_w[k], elv[k])
    return out


def pack_arrays(grid: Grid, fuel_id, pct_conifer, slope_rad, aspect_rad, elevation_m, weather6, fwi7, wgrid: Grid,
                times_utc, t_ign_hours: float, gfl: float = S.GRASS_FUEL_LOAD) -> FBPPacked:
    """Bundle raw arrays (used directly by the tests and by :func:`prepare_fbp`).
    weather6: (T, 6, wh, ww) in WX_CHANNELS order; fwi7: (T, 7, wh, ww) in FWI_USED order."""
    from pyproj import Transformer
    from fbp.grid import cell_centres
    shape = (grid.height, grid.width)
    ft = fbp_type_raster(fuel_id)
    if ft.shape[1:] != shape:
        raise ValueError(f"fuel_id shape {ft.shape[1:]} != grid {shape}")
    wx = np.ascontiguousarray(weather6, np.float64)
    fw = np.ascontiguousarray(fwi7, np.float64)
    if wx.ndim != 4 or wx.shape[1] != len(WX_CHANNELS) or wx.shape[2:] != (wgrid.height, wgrid.width):
        raise ValueError(f"weather must be (T, {len(WX_CHANNELS)}, {wgrid.height}, {wgrid.width}), got {wx.shape}")
    if fw.shape != (wx.shape[0], len(FWI_USED)) + wx.shape[2:]:
        raise ValueError(f"FWI codes must be {(wx.shape[0], len(FWI_USED)) + wx.shape[2:]}, got {fw.shape}")
    if not (np.isfinite(wx).all() and np.isfinite(fw).all()):
        raise ValueError("weather and FWI codes must be finite")
    doy, phase = season_phase(times_utc)
    if len(doy) != wx.shape[0]:
        raise ValueError("one time per cube hour")
    full = lambda a: np.ascontiguousarray(np.broadcast_to(np.asarray(a, np.float64), shape))   # noqa: E731
    pc = np.clip(np.nan_to_num(full(pct_conifer), nan=50.0), 0.0, 100.0)
    gs = 100.0 * np.tan(np.clip(full(slope_rad), 0.0, 1.5))
    saz = np.mod(full(aspect_rad) + math.pi, 2 * math.pi)
    x, y = cell_centres(grid)
    lon, lat = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True).transform(x, y)
    elv = np.maximum(np.nan_to_num(full(elevation_m), nan=0.0), 0.0)
    d0 = _d0_grid(np.ascontiguousarray(np.ravel(lat), np.float64), np.ascontiguousarray(-np.ravel(lon), np.float64),
                  np.ascontiguousarray(np.ravel(elv), np.float64)).reshape(shape)
    if not (d0 > 0).all():
        raise ValueError("D0 must be positive (northern hemisphere)")
    return FBPPacked(grid, wgrid, np.ascontiguousarray(ft), ft[1] >= 0, pc, gs, saz, np.ascontiguousarray(d0),
                     np.ones(shape), wx, fw, doy, phase, float(t_ign_hours), float(gfl))


def prepare_fbp(static, weather, fwi) -> FBPPacked:
    """FBPPacked for one fire from grid.load_static, weather.load_weather and
    fwi_cube.load_fwi. The ignition hour is the weather cube's (after fires.adjust_ignition,
    if that moved it)."""
    from fbp.fwi_cube import check_matches_weather
    from fbp.weather import CUBE_CHANNELS
    check_matches_weather(fwi, weather)
    wx = np.asarray(weather.data)[:, [CUBE_CHANNELS.index(c) for c in WX_CHANNELS]]
    fw = np.asarray(fwi.data)[:, [fwi.attrs["channels"].index(c) for c in FWI_USED]]
    ch = static.channel
    return pack_arrays(static.grid, static.fuel_id, ch("pct_conifer"), ch("slope_rad"), ch("aspect_rad"),
                       ch("elevation_m"), wx, fw, weather.grid, weather.times, weather.attrs["t_ign_hours"])


# ═══════════════════════════════════════════════════════════════════════════════
#  Compiled cell state
# ═══════════════════════════════════════════════════════════════════════════════

@njit(cache=True)
def _bilinear(arr, hour, k, x, y, wx0, wy1, wres):
    """Bilinear value of channel k at map point (x, y) for one hour; clamped at the edges."""
    wh, ww = arr.shape[2], arr.shape[3]
    fc = min(max((x - wx0) / wres - 0.5, 0.0), ww - 1.0)
    fr = min(max((wy1 - y) / wres - 0.5, 0.0), wh - 1.0)
    c0, r0 = int(math.floor(fc)), int(math.floor(fr))
    c1, r1 = min(c0 + 1, ww - 1), min(r0 + 1, wh - 1)
    a, b = fc - c0, fr - r0
    return ((1 - b) * ((1 - a) * arr[hour, k, r0, c0] + a * arr[hour, k, r0, c1])
            + b * ((1 - a) * arr[hour, k, r1, c0] + a * arr[hour, k, r1, c1]))


@njit(cache=True)
def curing_from_herb(m_herb):
    """Degree of curing (%) from live herbaceous moisture (fraction), the Scott & Burgan
    dynamic transfer: green share = clip(M/0.9 − 1/3, 0, 1)."""
    green = min(1.0, max(0.0, m_herb / 0.9 - 1.0 / 3.0))
    return 100.0 * (1.0 - green)


@njit(cache=True)
def _fbp_at(i, hour, width, x0, y1, res, ft_phase, pc, gs, saz, d0, wx, fw, wx0, wy1, wres, hour_doy, hour_phase,
            gfl, out, inp):
    """FBP for flat cell index i at a cube hour into ``out`` (equations.OUT_NAMES);
    ``inp`` receives [ft, ffmc_h, bui, ws10_kmh, curing, x, y]. Returns the fuel code."""
    r, c = i // width, i % width
    x = x0 + (c + 0.5) * res
    y = y1 - (r + 0.5) * res
    ft = ft_phase[hour_phase[hour], r, c]
    u = _bilinear(wx, hour, 0, x, y, wx0, wy1, wres)
    v = _bilinear(wx, hour, 1, x, y, wx0, wy1, wres)
    mh = _bilinear(wx, hour, 2, x, y, wx0, wy1, wres)
    ffmc = _bilinear(fw, hour, 0, x, y, wx0, wy1, wres)
    bui = _bilinear(fw, hour, 4, x, y, wx0, wy1, wres)
    ws = 3.6 * math.sqrt(u * u + v * v)
    waz = math.atan2(u, v) % (2.0 * math.pi)                  # towards; u grid east, v grid north
    cc = curing_from_herb(mh)
    P.fbp_point(ft, ffmc, bui, ws, waz, gs[r, c], saz[r, c], 0.0, 0.0, 0.0, float(hour_doy[hour]), pc[r, c], 35.0,
                cc, gfl, d0[r, c], 0.0, 0.0, out)
    inp[0] = ft
    inp[1] = ffmc
    inp[2] = bui
    inp[3] = ws
    inp[4] = cc
    inp[5] = x
    inp[6] = y
    return ft


@njit(cache=True)
def cell_state(i, hour, width, x0, y1, res, ft_phase, pc, gs, saz, d0, mult, wx, fw, wx0, wy1, wres, hour_doy,
               hour_phase, gfl):
    """(head rate m/h × mult, head direction rad, eccentricity) for flat cell index i at a
    cube hour; rate 0 where there is no spread (non-fuel, or ROS at the cffdrs floor)."""
    out = np.empty(P.N_OUT)
    inp = np.empty(7)
    ft = _fbp_at(i, hour, width, x0, y1, res, ft_phase, pc, gs, saz, d0, wx, fw, wx0, wy1, wres, hour_doy,
                 hour_phase, gfl, out, inp)
    if ft < 0 or not (out[P.O_ROS] > P.NO_SPREAD_M_MIN):
        return 0.0, 0.0, 0.0
    r, c = i // width, i % width
    return out[P.O_ROS] * 60.0 * mult[r, c], out[P.O_RAZ], out[P.O_ECC]


@njit(cache=True)
def _sample(cells, hours, seg, dirs, width, x0, y1, res, ft_phase, pc, gs, saz, d0, mult, wx, fw, wx0, wy1, wres,
            hour_doy, hour_phase, gfl, rn_out, head_out, diag):
    out = np.empty(P.N_OUT)
    inp = np.empty(7)
    for j in range(hours.shape[0]):
        i = cells[seg[j]]
        h = hours[j]
        ft = _fbp_at(i, h, width, x0, y1, res, ft_phase, pc, gs, saz, d0, wx, fw, wx0, wy1, wres, hour_doy,
                     hour_phase, gfl, out, inp)
        r, c = i // width, i % width
        spread = ft >= 0 and out[P.O_ROS] > P.NO_SPREAD_M_MIN
        rate = out[P.O_ROS] * 60.0 * mult[r, c] if spread else 0.0
        head_out[j] = rate
        rn_out[j] = normal_speed(rate, out[P.O_ECC], dirs[seg[j]] - out[P.O_RAZ]) if spread else 0.0
        x, y = inp[5], inp[6]
        diag[j, 0] = ft
        diag[j, 1] = inp[1]                                   # ffmc_h
        diag[j, 2] = inp[2]                                   # bui
        for k in range(3):                                    # ffmc_d, dmc, dc
            diag[j, 3 + k] = _bilinear(fw, h, 1 + k, x, y, wx0, wy1, wres)
        diag[j, 6] = _bilinear(fw, h, 5, x, y, wx0, wy1, wres)   # isi_d
        diag[j, 7] = _bilinear(fw, h, 6, x, y, wx0, wy1, wres)   # fwi_d
        diag[j, 8] = inp[3]                                   # ws10_kmh
        diag[j, 9] = out[P.O_WSV]
        diag[j, 10] = out[P.O_ISI]
        diag[j, 11] = rate
        diag[j, 12] = out[P.O_RAZ]
        diag[j, 13] = out[P.O_LB]
        diag[j, 14] = out[P.O_BROS] * 60.0 if spread else 0.0
        diag[j, 15] = out[P.O_FROS] * 60.0 if spread else 0.0
        diag[j, 16] = out[P.O_CFB]
        diag[j, 17] = out[P.O_SFC]
        diag[j, 18] = out[P.O_TFC]
        diag[j, 19] = out[P.O_HFI]
        diag[j, 20] = out[P.O_FMC]
        diag[j, 21] = inp[4]                                  # curing_pct
        diag[j, 22] = gs[r, c]
        diag[j, 23] = _bilinear(wx, h, 3, x, y, wx0, wy1, wres)  # t2m_c
        diag[j, 24] = _bilinear(wx, h, 4, x, y, wx0, wy1, wres)  # rh_pct
        diag[j, 25] = _bilinear(wx, h, 5, x, y, wx0, wy1, wres)  # precip_mm


def sample(packed: FBPPacked, cells: np.ndarray, hours: np.ndarray, seg: np.ndarray, dirs: np.ndarray) -> dict:
    """FBP at many (cell, hour) pairs: sample j is cell cells[seg[j]] at cube hour hours[j],
    with front-normal rate towards dirs[seg[j]]. Returns rn (front-normal m/h), head (m/h)
    and fbp ((n, N_FBP_COLUMNS), FBP_COLUMNS order)."""
    g, wg = packed.grid, packed.wgrid
    cells = np.ascontiguousarray(cells, np.int64)
    hours = np.ascontiguousarray(hours, np.int64)
    seg = np.ascontiguousarray(seg, np.int64)
    dirs = np.ascontiguousarray(dirs, np.float64)
    if len(hours) and (hours.min() < 0 or hours.max() >= packed.weather.shape[0]):
        raise ValueError("hours outside the cube")
    if len(cells) and (cells.min() < 0 or cells.max() >= g.width * g.height):
        raise ValueError("cells outside the grid")
    n = len(hours)
    rn, head, diag = np.empty(n), np.empty(n), np.empty((n, N_FBP_COLUMNS))
    _sample(cells, hours, seg, dirs, g.width, g.x0, g.y1, g.res, packed.ft_phase, packed.pc, packed.gs, packed.saz,
            packed.d0, packed.mult, packed.weather, packed.fwi, wg.x0, wg.y1, wg.res, packed.hour_doy,
            packed.hour_phase, packed.gfl, rn, head, diag)
    return {"rn": rn, "head": head, "fbp": diag}


def cell_rate(packed: FBPPacked, row: int, col: int, hour: int) -> tuple[float, float, float]:
    """(head rate m/h, head direction, eccentricity) of one cell at a cube hour."""
    g, wg = packed.grid, packed.wgrid
    return cell_state(row * g.width + col, int(hour), g.width, g.x0, g.y1, g.res, packed.ft_phase, packed.pc,
                      packed.gs, packed.saz, packed.d0, packed.mult, packed.weather, packed.fwi, wg.x0, wg.y1,
                      wg.res, packed.hour_doy, packed.hour_phase, packed.gfl)


def fbp_normal(packed: FBPPacked, rates: pd.DataFrame) -> pd.DataFrame:
    """For each triangle of observed.observed_rates, the FBP front-normal rate at the cell holding its centre, in its direction, averaged over
    every hour from t_min to t_max (no-spread hours count as 0). Adds fbp_m_h,
    fbp_head_m_h and fbp_ratio = rate_m_h / fbp_m_h."""
    g = packed.grid
    n_hours = packed.weather.shape[0]
    col = np.floor((rates["cx"].to_numpy(float) - g.x0) / g.res).astype(np.int64)
    row = np.floor((g.y1 - rates["cy"].to_numpy(float)) / g.res).astype(np.int64)
    inside = (col >= 0) & (col < g.width) & (row >= 0) & (row < g.height)
    h0 = np.floor(packed.t_ign_hours + rates["t_min"].to_numpy(float)).astype(np.int64)
    h1 = np.floor(packed.t_ign_hours + rates["t_max"].to_numpy(float)).astype(np.int64)
    h0 = np.maximum(h0, 0)
    h1 = np.minimum(np.maximum(h1, h0), n_hours - 1)
    idx = np.flatnonzero(inside)
    lists = [np.arange(h0[k], h1[k] + 1) for k in idx]
    seg = np.repeat(np.arange(len(idx)), [len(x) for x in lists])
    hrs = np.concatenate(lists) if lists else np.zeros(0, np.int64)
    s = sample(packed, row[idx] * g.width + col[idx], hrs, seg, rates["dir"].to_numpy(float)[idx])
    cnt = np.maximum(np.bincount(seg, minlength=len(idx)), 1)
    out_n = np.full(len(rates), np.nan)
    out_h = np.full(len(rates), np.nan)
    out_n[idx] = np.bincount(seg, weights=s["rn"], minlength=len(idx)) / cnt
    out_h[idx] = np.bincount(seg, weights=s["head"], minlength=len(idx)) / cnt
    res = rates.copy()
    res["fbp_m_h"] = out_n
    res["fbp_head_m_h"] = out_h
    with np.errstate(divide="ignore", invalid="ignore"):
        res["fbp_ratio"] = res["rate_m_h"] / res["fbp_m_h"]
    return res
