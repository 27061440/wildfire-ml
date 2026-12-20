from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

from calibrate.features import RAW_COLUMNS, SUP_COLUMNS, Z_DIM, ZSUP_DIM, z_row, zsup_row
from calibrate.forward import log_alpha_nb, log_s_nb
from data.common import Grid
from physics.rothermel import DEFAULT_WIND_LIMIT, FT_MIN_TO_M_H, M_S_TO_FT_MIN, WIND_LIMIT, surface_fire
from physics.spread_geometry import ray_speed

# 16-neighbour stencil (row, col) offsets; row increases southwards
OFFSETS = np.array([(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1),
                    (-1, -2), (-1, 2), (1, -2), (1, 2), (-2, -1), (-2, 1), (2, -1), (2, 1)], dtype=np.int64)
NON_BURNABLE = (91, 92, 93, 98, 99)
MAX_LINE_CELLS = 40                 # longest straight line from an anchor, in cells
MAX_WAIT_HOURS = 48.0               # longest a fire waits (smoulders) in a cell too wet to spread


@dataclass
class Packed:
    """Everything the compiled solver needs, as plain arrays."""
    grid: Grid
    fuel_table: np.ndarray        # (256, 15) from physics.rothermel.fuel_table
    fuel_model: np.ndarray        # (h, w) int64 fuel model numbers
    burnable: np.ndarray          # (h, w) bool
    waf: np.ndarray               # (h, w) wind adjustment factor (20-ft basis)
    slope_tan: np.ndarray         # (h, w) tan(slope)
    aspect: np.ndarray            # (h, w) radians, downslope direction, grid frame
    mult: np.ndarray              # (h, w) rate multiplier (α × s for static baselines)
    weather: np.ndarray           # (T, 7, wh, ww): u, v (m/s, grid frame), m1, m10, m100, m_herb, m_woody
    wgrid: Grid                   # weather grid
    t_ign_hours: float            # ignition time in hours from the cube's first record
    wind_limit: int
    corr: tuple | None = None     # Stage 7 corrections (with_corrections); None = α = s = 1
    corr_meta: dict | None = None # metadata of the attached corrections file (kinds, hash)


WEATHER_CHANNELS = ["u_ms", "v_ms", "m1", "m10", "m100", "mlive_herb", "mlive_woody"]


def pack_arrays(grid: Grid, fuel_table: np.ndarray, fuel_model, waf, slope_rad, aspect, weather, wgrid: Grid,
                t_ign_hours: float, mult=None, wind_limit: str = DEFAULT_WIND_LIMIT) -> Packed:
    """Bundle raw arrays for :func:`solve` (used directly by tests and by :func:`prepare`).

    ``weather``: (T, 7, wh, ww) in WEATHER_CHANNELS order.
    """
    fm = np.ascontiguousarray(fuel_model, dtype=np.int64)
    shape = (grid.height, grid.width)
    if fm.shape != shape:
        raise ValueError(f"fuel_model shape {fm.shape} != grid {shape}")
    wx = np.ascontiguousarray(weather, dtype=np.float64)
    if wx.ndim != 4 or wx.shape[1] != len(WEATHER_CHANNELS) or wx.shape[2:] != (wgrid.height, wgrid.width):
        raise ValueError(f"weather must be (T, {len(WEATHER_CHANNELS)}, {wgrid.height}, {wgrid.width}), got {wx.shape}")
    if wind_limit not in WIND_LIMIT:
        raise ValueError(f"wind_limit must be one of {list(WIND_LIMIT)}")
    burnable = (fm >= 0) & ~np.isin(fm, NON_BURNABLE) & (fm < fuel_table.shape[0])
    burnable &= np.nan_to_num(fuel_table[np.clip(fm, 0, fuel_table.shape[0] - 1), 13]) > 0.5
    full = lambda a, v: np.ascontiguousarray(np.broadcast_to(np.asarray(v if a is None else a, np.float64), shape))
    return Packed(grid, np.ascontiguousarray(fuel_table, np.float64), fm, burnable, full(waf, 0.0),
                  full(np.tan(np.asarray(slope_rad, float)), 0.0), full(aspect, 0.0), full(mult, 1.0), wx, wgrid,
                  float(t_ign_hours), WIND_LIMIT[wind_limit])


def prepare(static, weather, crosswalk, fuel_table: np.ndarray, mult=None,
            wind_limit: str = DEFAULT_WIND_LIMIT) -> Packed:
    """Packed inputs from Stage 2 (``data.grid.load_static``) and Stage 3 (``data.weather.load_weather``).

    ``crosswalk`` = ``fuel_tables.load_crosswalk()``; WAF from crown closure, canopy
    height and each cell's fuel bed depth (Andrews 2012).
    """
    from data.grid import fuel_model_raster, wind_adjustment
    from data.weather import CUBE_CHANNELS
    fm = fuel_model_raster(static.fuel_id, crosswalk).astype(np.int64)
    depth_m = np.nan_to_num(fuel_table[np.clip(fm, 0, 255), 0]) * 0.3048
    waf = wind_adjustment(static.channel("crown_closure_pct"), static.channel("canopy_height_m"), depth_m)
    idx = [CUBE_CHANNELS.index(c) for c in WEATHER_CHANNELS]
    wx = np.asarray(weather.data[:, idx])
    return pack_arrays(static.grid, fuel_table, fm, waf, static.channel("slope_rad"), static.channel("aspect_rad"),
                       wx, weather.grid, weather.attrs["t_ign_hours"], mult, wind_limit)


# ═══════════════════════════════════════════════════════════════════════════════
#  Compiled core
# ═══════════════════════════════════════════════════════════════════════════════

@njit(cache=True)
def _weather_at(wx, hour, x, y, wx0, wy1, wres):
    """Bilinear weather (7 channels) at map point (x, y) for one hour; clamped at the edges."""
    wh, ww = wx.shape[2], wx.shape[3]
    fc = min(max((x - wx0) / wres - 0.5, 0.0), ww - 1.0)
    fr = min(max((wy1 - y) / wres - 0.5, 0.0), wh - 1.0)
    c0, r0 = int(math.floor(fc)), int(math.floor(fr))
    c1, r1 = min(c0 + 1, ww - 1), min(r0 + 1, wh - 1)
    a, b = fc - c0, fr - r0
    out = np.empty(7)
    for k in range(7):
        out[k] = ((1 - b) * ((1 - a) * wx[hour, k, r0, c0] + a * wx[hour, k, r0, c1])
                  + b * ((1 - a) * wx[hour, k, r1, c0] + a * wx[hour, k, r1, c1]))
    return out


@njit(cache=True)
def _cell_state(i, hour, width, x0, y1, res, ft, fuel, waf, slope_tan, aspect, mult, wx, wx0, wy1, wres, limit):
    """(R_head m/h with corrections, head direction rad, eccentricity) for flat cell index i at an hour."""
    r, c = i // width, i % width
    x = x0 + (c + 0.5) * res
    y = y1 - (r + 0.5) * res
    w = _weather_at(wx, hour, x, y, wx0, wy1, wres)
    speed = math.sqrt(w[0] * w[0] + w[1] * w[1])
    wind_to = math.atan2(w[0], w[1])                      # towards; u east, v north
    u_mid = speed / 1.15 * waf[r, c] * M_S_TO_FT_MIN
    res7 = surface_fire(ft, fuel[r, c], w[2], w[3], w[4], w[5], w[6], u_mid, wind_to, slope_tan[r, c],
                        aspect[r, c], limit)
    return res7[1] * FT_MIN_TO_M_H * mult[r, c], res7[2], res7[5]


@njit(cache=True)
def _mlp_views(w, o, d_in, h):
    """(W0, b0, W1, b1, W2, b2) as views of the flat weight array from offset o."""
    W0 = w[o:o + d_in * h].reshape(d_in, h)
    o += d_in * h
    b0 = w[o:o + h]
    o += h
    W1 = w[o:o + h * h].reshape(h, h)
    o += h * h
    b1 = w[o:o + h]
    o += h
    W2 = w[o:o + h].reshape(h, 1)
    o += h
    b2 = w[o:o + 1]
    return W0, b0, W1, b1, W2, b2


@njit(cache=True)
def _corr_log_multiplier(i, hour, w, waf_rc, ci, cf, ccell, cw):
    """log(α · s) for flat cell i at an hour; ``w`` is the cell's weather (7 channels).
    ci = [active, gate, alpha kind, s kind, alpha hidden, s hidden, n alpha c, s offset],
    cf = [UTC hour of the cube's first record, ignition hour], ccell = (n, 9) per-cell
    inputs (6 static α inputs, 2 distances, longitude), cw = flat weights (α then s)."""
    raw = np.empty(12)
    for k in range(6):                                   # fuel id, cc, height, hansen, conifer, slope (rad)
        raw[k] = ccell[i, k]
    speed = math.sqrt(w[0] * w[0] + w[1] * w[1])
    raw[6] = speed
    raw[7] = speed / 1.15 * waf_rc
    raw[8] = w[2]
    raw[9] = w[3]
    raw[10] = w[6]
    sh = (cf[0] + hour + 0.5 + ccell[i, 8] / 15.0) % 24.0
    raw[11] = sh if sh >= 0.0 else sh + 24.0
    z = np.empty(Z_DIM)
    z_row(raw, z)
    a_kind, nc = ci[2], ci[6]
    c = cw[0:nc] if nc > 0 else cw[0:1]
    if a_kind == 3:
        W0, b0, W1, b1, W2, b2 = _mlp_views(cw, nc, Z_DIM, ci[4])
    else:
        W0, b0, W1, b1, W2, b2 = _mlp_views(cw, 0, 0, 0)
    out = log_alpha_nb(z, a_kind, c, W0, b0, W1, b1, W2, b2)
    if ci[1] == 1 and ci[3] != 0:
        sup = np.empty(3)
        sup[0] = ccell[i, 6]
        sup[1] = ccell[i, 7]
        sup[2] = hour + 0.5 - cf[1]
        zs = np.empty(ZSUP_DIM)
        zsup_row(sup, zs)
        V0, d0, V1, d1, V2, d2 = _mlp_views(cw, ci[7], ZSUP_DIM, ci[5])
        out += log_s_nb(zs, ci[3], V0, d0, V1, d1, V2, d2)
    return out


@njit(cache=True)
def _cell_state_corr(i, hour, width, x0, y1, res, ft, fuel, waf, slope_tan, aspect, mult, wx, wx0, wy1, wres, limit,
                     ci, cf, ccell, cw, cg):
    """:func:`_cell_state` with the Stage 7 corrections: head rate × α(z) · s(z_sup) × cg[hour]
    (cg: the hour's burning-period multiplier, 1 or ε, times the fire-scale factor k)."""
    rate, head, ecc = _cell_state(i, hour, width, x0, y1, res, ft, fuel, waf, slope_tan, aspect, mult, wx, wx0, wy1,
                                  wres, limit)
    if ci[0] == 0 or rate <= 0.0:
        return rate, head, ecc
    r, c = i // width, i % width
    w = _weather_at(wx, hour, x0 + (c + 0.5) * res, y1 - (r + 0.5) * res, wx0, wy1, wres)
    return rate * math.exp(_corr_log_multiplier(i, hour, w, waf[r, c], ci, cf, ccell, cw)) * cg[hour], head, ecc


@njit(cache=True)
def _state(k, hour, width, x0, y1, res, ft, fuel, waf, slope_tan, aspect, mult, wx, wx0, wy1, wres, limit,
           c_hour, c_rate, c_head, c_ecc, ci, cf, ccell, cw, cg):
    """Cached cell state at an hour (fills the cache arrays in place)."""
    if c_hour[k] != hour:
        if ci[0] == 0:                                   # no corrections: plain Rothermel × mult
            st = _cell_state(k, hour, width, x0, y1, res, ft, fuel, waf, slope_tan, aspect, mult, wx, wx0, wy1, wres,
                             limit)
        else:
            st = _cell_state_corr(k, hour, width, x0, y1, res, ft, fuel, waf, slope_tan, aspect, mult, wx, wx0, wy1,
                                  wres, limit, ci, cf, ccell, cw, cg)
        c_rate[k], c_head[k], c_ecc[k], c_hour[k] = st[0], st[1], st[2], hour


@njit(cache=True)
def _line_time(ra, ca, rb, cb, t_start, t_ign_hours, max_wait, width, x0, y1, res, ft, fuel, burnable, waf,
               slope_tan, aspect, mult, wx, wx0, wy1, wres, limit, c_hour, c_rate, c_head, c_ecc, ci, cf, ccell, cw,
               cg):
    """Arrival time (h) at the centre of (rb, cb) for fire leaving the centre of (ra, ca) at
    ``t_start`` along the straight line between them: each crossed cell adds segment length /
    ray speed in the line's direction (Huygens), using the weather of the hour the fire is in
    that cell. Where fuel is too wet to spread, the fire waits in that cell for the first hour
    it can (smouldering), at most ``max_wait`` hours in one cell. +inf if the line enters a
    non-burnable cell, waits too long, passes exactly through a corner between two
    non-burnable cells, or runs past the cube."""
    dc, dr = cb - ca, rb - ra
    length = res * math.sqrt(dc * dc + dr * dr)
    az = math.atan2(dc, -dr)                             # east = +col, north = -row
    step_c = 1 if dc > 0 else (-1 if dc < 0 else 0)
    step_r = 1 if dr > 0 else (-1 if dr < 0 else 0)
    big = 1e300
    t_dc = 1.0 / abs(dc) if dc != 0 else big
    t_dr = 1.0 / abs(dr) if dr != 0 else big
    t_max_c = 0.5 * t_dc if dc != 0 else big
    t_max_r = 0.5 * t_dr if dr != 0 else big
    n_hours = wx.shape[0]
    r, c, t, now = ra, ca, 0.0, t_start
    while True:
        t_next = min(t_max_c, t_max_r, 1.0)
        k = r * width + c
        hour = int(math.floor(t_ign_hours + now))
        if hour < 0:
            hour = 0
        if hour >= n_hours:
            return np.inf
        _state(k, hour, width, x0, y1, res, ft, fuel, waf, slope_tan, aspect, mult, wx, wx0, wy1, wres, limit,
               c_hour, c_rate, c_head, c_ecc, ci, cf, ccell, cw, cg)
        waited = 0.0
        while c_rate[k] <= 0.0:                          # too wet this hour: wait for the next one
            step = (hour + 1 - t_ign_hours) - now
            now += step
            waited += step
            hour += 1
            if waited > max_wait or hour >= n_hours:
                return np.inf
            _state(k, hour, width, x0, y1, res, ft, fuel, waf, slope_tan, aspect, mult, wx, wx0, wy1, wres,
                   limit, c_hour, c_rate, c_head, c_ecc, ci, cf, ccell, cw, cg)
        now += (t_next - t) * length / ray_speed(c_rate[k], c_ecc[k], az - c_head[k])
        if t_next >= 1.0 - 1e-12:
            return now
        if abs(t_max_c - t_max_r) < 1e-12:               # through a corner
            if not burnable[r, c + step_c] and not burnable[r + step_r, c]:
                return np.inf
            r += step_r
            c += step_c
            t_max_c += t_dc
            t_max_r += t_dr
        elif t_max_c < t_max_r:
            c += step_c
            t_max_c += t_dc
        else:
            r += step_r
            t_max_r += t_dr
        if not burnable[r, c]:
            return np.inf
        t = t_next


@njit(cache=True)
def _solve(src_cells, src_times, t_stop, width, height, x0, y1, res, ft, fuel, burnable, waf, slope_tan, aspect,
           mult, wx, wx0, wy1, wres, t_ign_hours, limit, offsets, max_line, max_wait, ci, cf, ccell, cw, cg):
    n = width * height
    T = np.full(n, np.inf)
    done = np.zeros(n, np.bool_)
    parent = np.full(n, -1, np.int64)
    c_hour = np.full(n, -1, np.int64)
    c_rate = np.zeros(n)
    c_head = np.zeros(n)
    c_ecc = np.zeros(n)
    n_hours = wx.shape[0]
    max_line2 = max_line * max_line

    heap = [(0.0, np.int64(0))]
    heap.pop()
    for s in range(src_cells.shape[0]):
        i = src_cells[s]
        if burnable[i // width, i % width] and src_times[s] < T[i]:
            T[i] = src_times[s]
            parent[i] = i
            heapq.heappush(heap, (src_times[s], np.int64(i)))

    while len(heap) > 0:
        t, i = heapq.heappop(heap)
        if done[i] or t > T[i]:
            continue
        if t > t_stop:
            break
        done[i] = True
        hour = int(math.floor(t_ign_hours + t))
        if hour < 0:
            hour = 0
        if hour >= n_hours:
            continue                                     # beyond the weather cube: not spread further
        r, c = i // width, i % width
        p = parent[i]
        pr, pc = p // width, p % width
        for k in range(offsets.shape[0]):
            rr, cc = r + offsets[k, 0], c + offsets[k, 1]
            if rr < 0 or rr >= height or cc < 0 or cc >= width:
                continue
            j = rr * width + cc
            if done[j] or not burnable[rr, cc]:
                continue
            cand = _line_time(r, c, rr, cc, t, t_ign_hours, max_wait, width, x0, y1, res, ft, fuel, burnable, waf,
                              slope_tan, aspect, mult, wx, wx0, wy1, wres, limit, c_hour, c_rate, c_head, c_ecc,
                              ci, cf, ccell, cw, cg)
            best_parent = i
            if p != i:
                # Anchor: i's own anchor p, or, once p is too far, the cell halfway along p → i
                # (reached straight from p, so its time is as good as p's).
                a = p
                if (rr - pr) * (rr - pr) + (cc - pc) * (cc - pc) > max_line2:
                    mr, mc = (pr + r) // 2, (pc + c) // 2
                    a = mr * width + mc
                    if not done[a] or a == i or (rr - mr) * (rr - mr) + (cc - mc) * (cc - mc) > max_line2:
                        a = -1
                if a >= 0:
                    ar, ac = a // width, a % width
                    cand2 = _line_time(ar, ac, rr, cc, T[a], t_ign_hours, max_wait, width, x0, y1, res, ft, fuel, burnable,
                                       waf, slope_tan, aspect, mult, wx, wx0, wy1, wres, limit, c_hour, c_rate,
                                       c_head, c_ecc, ci, cf, ccell, cw, cg)
                    if cand2 < cand:
                        cand = cand2
                        best_parent = a
            if cand < T[j]:
                T[j] = cand
                parent[j] = best_parent
                heapq.heappush(heap, (cand, np.int64(j)))
    calls = 0
    for i in range(n):
        if c_hour[i] >= 0:
            calls += 1
        if T[i] > t_stop:
            T[i] = np.inf
    return T, calls


# ═══════════════════════════════════════════════════════════════════════════════
#  Python API
# ═══════════════════════════════════════════════════════════════════════════════

NO_CORR = (np.zeros(8, np.int64), np.zeros(2), np.zeros((1, 9)), np.zeros(1), np.ones(1))


def _flat_weights(A: tuple, S: tuple) -> tuple[np.ndarray, list[int]]:
    """Flat weight array and the integer settings for ``_corr_log_multiplier``."""
    a_kind, a_c, *a_mlp = A
    s_kind, *s_mlp = S
    parts, nc, a_h, s_h = [], 0, 0, 0
    if a_kind in (1, 2):
        parts.append(np.ravel(a_c))
        nc = a_c.size
    if a_kind == 3:
        W0, b0, W1, b1, W2, b2 = a_mlp
        a_h = W0.shape[1]
        if W0.shape != (Z_DIM, a_h) or W1.shape != (a_h, a_h) or W2.shape != (a_h, 1):
            raise ValueError("α network shapes do not match the features")
        parts += [np.ravel(x) for x in a_mlp]
    s_off = int(sum(p.size for p in parts))
    if s_kind != 0:
        V0, d0, V1, d1, V2, d2 = s_mlp
        s_h = V0.shape[1]
        if V0.shape != (ZSUP_DIM, s_h) or V1.shape != (s_h, s_h) or V2.shape != (s_h, 1):
            raise ValueError("s network shapes do not match the features")
        parts += [np.ravel(x) for x in s_mlp]
    flat = np.ascontiguousarray(np.concatenate(parts) if parts else np.zeros(1), np.float64)
    return flat, [int(a_kind), int(s_kind), int(a_h), int(s_h), int(nc), s_off]


def _corr_tuple(packed: Packed) -> tuple:
    return NO_CORR if packed.corr is None else packed.corr


def with_corrections(packed: Packed, static, weather, corrections, gate: int, threshold: float | None = None,
                     k: float | None = None) -> Packed:
    import dataclasses

    import pandas as pd
    from pyproj import Transformer

    from calibrate.forward import fold_gate_input, load_corrections
    from data.grid import cell_centres
    if gate not in (0, 1):
        raise ValueError("gate must be 0 (Monitor) or 1 (Modified / Full)")
    g = packed.grid
    if (static.grid.width, static.grid.height, static.grid.x0, static.grid.y1, static.grid.res) != \
            (g.width, g.height, g.x0, g.y1, g.res):
        raise ValueError("static layers are not on the solver's grid")
    A, S, meta = load_corrections(corrections) if not isinstance(corrections, tuple) else corrections
    A = fold_gate_input(A, meta, gate)                     # pooled α(z, g): this fire's g into the first layer
    n = g.width * g.height
    ch = static.channel
    cell_raw = np.ascontiguousarray(np.stack([
        static.fuel_id.astype(np.float64).ravel(), ch("crown_closure_pct").astype(np.float64).ravel(),
        ch("canopy_height_m").astype(np.float64).ravel(), ch("hansen_cover_pct").astype(np.float64).ravel(),
        ch("pct_conifer").astype(np.float64).ravel(), ch("slope_rad").astype(np.float64).ravel()], axis=1))
    cell_sup = np.ascontiguousarray(np.stack([ch("dist_road_m").astype(np.float64).ravel(),
                                              ch("dist_community_m").astype(np.float64).ravel()], axis=1))
    x, y = cell_centres(g)
    lon = np.asarray(Transformer.from_crs(g.crs, "EPSG:4326", always_xy=True).transform(x, y)[0], np.float64)
    t0 = pd.Timestamp(weather.attrs["time_start"])
    utc0 = t0.hour + t0.minute / 60.0
    assert cell_raw.shape == (n, len(RAW_COLUMNS) - 6) and cell_sup.shape == (n, len(SUP_COLUMNS) - 1)
    cw, (a_kind, s_kind, a_h, s_h, nc, s_off) = _flat_weights(A, S)
    ci = np.array([1, int(gate), a_kind, s_kind, a_h, s_h, nc, s_off], np.int64)
    cf = np.array([float(utc0), float(packed.t_ign_hours)])
    ccell = np.ascontiguousarray(np.concatenate([cell_raw, cell_sup, lon.reshape(-1, 1)], axis=1))
    cg = hour_multipliers(packed, weather, meta, threshold, k)
    return dataclasses.replace(packed, corr=(ci, cf, ccell, cw, cg), corr_meta=meta)


def hour_multipliers(packed: Packed, weather, meta: dict, threshold: float | None = None, k: float | None = None
                     ) -> np.ndarray:
    """Per cube hour: k on active days, k·ε on quiet days (no rule: k every hour)."""
    from calibrate.burning import hour_multiplier
    fs = meta.get("fire_scale") or {}
    k = float(fs.get("k", 1.0)) if k is None else float(k)
    n = packed.weather.shape[0]
    burn = meta.get("burning")
    if not burn:
        return np.full(n, k)
    data = getattr(weather, "data", None)
    if data is None or data.shape[0] != n:
        raise ValueError("the weather cube (all channels, same hours as the solver) is needed for the burning rule")
    th = fs.get("theta") if threshold is None else threshold
    return np.ascontiguousarray(hour_multiplier(np.asarray(data), weather.attrs["time_start"], burn["rule"],
                                                burn["eps"], th, k), np.float64)


def with_hour_multipliers(packed: Packed, cg: np.ndarray) -> Packed:
    """The same corrected inputs with other hour multipliers (fire-scale tuning)."""
    import dataclasses
    if packed.corr is None:
        raise ValueError("attach corrections first (with_corrections)")
    cg = np.ascontiguousarray(cg, np.float64)
    if cg.shape != (packed.weather.shape[0],):
        raise ValueError("one multiplier per cube hour")
    return dataclasses.replace(packed, corr=packed.corr[:4] + (cg,))


def cell_rate(packed: Packed, row: int, col: int, hour: int) -> tuple[float, float, float]:
    """(head rate m/h with any corrections, head direction, eccentricity) of one cell at a
    cube hour, exactly as the solver computes it."""
    g, w = packed.grid, packed.wgrid
    return _cell_state_corr(row * g.width + col, int(hour), g.width, g.x0, g.y1, g.res, packed.fuel_table,
                            packed.fuel_model, packed.waf, packed.slope_tan, packed.aspect, packed.mult,
                            packed.weather, w.x0, w.y1, w.res, packed.wind_limit, *_corr_tuple(packed))


def source_cells(grid: Grid, xy) -> np.ndarray:
    """Flat cell indices of map points (x, y) in EPSG:3005; raises if any is outside the grid."""
    xy = np.atleast_2d(np.asarray(xy, float))
    c = np.floor((xy[:, 0] - grid.x0) / grid.res).astype(np.int64)
    r = np.floor((grid.y1 - xy[:, 1]) / grid.res).astype(np.int64)
    if (c < 0).any() or (c >= grid.width).any() or (r < 0).any() or (r >= grid.height).any():
        raise ValueError("an ignition source lies outside the grid")
    return r * grid.width + c


def solve(packed: Packed, sources_xy, sources_t_hours, t_stop_hours: float, max_line_cells: int = MAX_LINE_CELLS,
          max_wait_hours: float = MAX_WAIT_HOURS, return_stats: bool = False):
    """Arrival time (hours after the main ignition) on the fire grid; +inf where fire does
    not arrive by ``t_stop_hours``. ``sources_t_hours`` are each source's start time
    relative to the main ignition (negative allowed)."""
    g, w = packed.grid, packed.wgrid
    cells = source_cells(g, sources_xy)
    times = np.atleast_1d(np.asarray(sources_t_hours, float))
    if times.shape[0] != cells.shape[0]:
        raise ValueError("one start time per source")
    max_t = packed.weather.shape[0] - packed.t_ign_hours
    if t_stop_hours > max_t:
        raise ValueError(f"t_stop {t_stop_hours} h runs past the weather cube ({max_t:.1f} h after ignition)")
    T, calls = _solve(cells, times, float(t_stop_hours), g.width, g.height, g.x0, g.y1, g.res, packed.fuel_table,
                      packed.fuel_model, packed.burnable, packed.waf, packed.slope_tan, packed.aspect, packed.mult,
                      packed.weather, w.x0, w.y1, w.res, packed.t_ign_hours, packed.wind_limit, OFFSETS,
                      int(max_line_cells), float(max_wait_hours), *_corr_tuple(packed))
    T = T.reshape(g.height, g.width).astype(np.float32)
    return (T, {"cells_evaluated": int(calls), "cells_reached": int(np.isfinite(T).sum())}) if return_stats else T


def perimeter_at(T: np.ndarray, t_hours: float) -> np.ndarray:
    """Burned mask at a time: T ≤ t."""
    return np.isfinite(T) & (T <= t_hours)


def save_arrival(T: np.ndarray, grid: Grid, path: str | Path) -> Path:
    """Arrival times as a float32 GeoTIFF (EPSG:3005, nodata = −1 for never reached)."""
    import rasterio
    from rasterio.transform import Affine
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.where(np.isfinite(T), T, -1.0).astype(np.float32)
    with rasterio.open(path, "w", driver="GTiff", width=grid.width, height=grid.height, count=1, dtype="float32",
                       crs=grid.crs, transform=Affine(*grid.transform), nodata=-1.0, compress="deflate") as dst:
        dst.write(data, 1)
    return path
