"""Minimum-travel-time fire growth with FBP rates.

Dijkstra over a 16-cell stencil with any-angle straight lines from each cell's anchor. Each
cell's head rate, head direction and eccentricity come from cells.cell_state at the hour the
fire is there. Lines are blocked by non-burnable cells, so fire never hops a one-cell river.
``FBPPacked.mult`` multiplies every cell's head rate (1 = plain FBP).

FBP creeps at a tiny positive rate when fine fuel is wet, so a cell's rate is updated at every
hour boundary while fire crosses it. Where FBP gives no spread at all (e.g. green aspen D-2
below BUI 80) the fire waits in the cell for the first hour that can spread, at most
MAX_WAIT_HOURS.

Times are hours after the main ignition. Unreached cells are +inf.
"""

from __future__ import annotations

import heapq
import math
from pathlib import Path

import numpy as np
from numba import njit

from fbp.cells import FBPPacked, cell_state
from fbp.geometry import ray_speed
from fbp.grid import Grid

OFFSETS = np.array([(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1),
                    (-1, -2), (-1, 2), (1, -2), (1, 2), (-2, -1), (-2, 1), (2, -1), (2, 1)], dtype=np.int64)
MAX_LINE_CELLS = 40                 # longest straight line from an anchor, in cells
MAX_WAIT_HOURS = 48.0               # longest a fire waits (smoulders) in a cell too wet to spread


@njit(cache=True)
def _state(k, hour, width, x0, y1, res, ft_phase, pc, gs, saz, d0, mult, wx, fw, wx0, wy1, wres, hour_doy,
           hour_phase, gfl, c_hour, c_rate, c_head, c_ecc):
    """Cached FBP cell state at an hour (fills the cache arrays in place)."""
    if c_hour[k] != hour:
        st = cell_state(k, hour, width, x0, y1, res, ft_phase, pc, gs, saz, d0, mult, wx, fw, wx0, wy1, wres,
                        hour_doy, hour_phase, gfl)
        c_rate[k], c_head[k], c_ecc[k], c_hour[k] = st[0], st[1], st[2], hour


@njit(cache=True)
def _line_time(ra, ca, rb, cb, t_start, t_ign_hours, max_wait, t_stop, width, x0, y1, res, burnable, ft_phase, pc, gs, saz,
               d0, mult, wx, fw, wx0, wy1, wres, hour_doy, hour_phase, gfl, c_hour, c_rate, c_head, c_ecc):
    """Arrival time (h) at the centre of (rb, cb) for fire leaving (ra, ca) at ``t_start`` along
    the straight line between them, the rate updated at every hour boundary while the fire
    crosses a cell. +inf once past ``t_stop``."""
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
        _state(k, hour, width, x0, y1, res, ft_phase, pc, gs, saz, d0, mult, wx, fw, wx0, wy1, wres, hour_doy,
               hour_phase, gfl, c_hour, c_rate, c_head, c_ecc)
        waited = 0.0
        while c_rate[k] <= 0.0:                          # no spread this hour: wait for the next one
            step = (hour + 1 - t_ign_hours) - now
            now += step
            waited += step
            hour += 1
            if waited > max_wait or hour >= n_hours or now > t_stop:
                return np.inf
            _state(k, hour, width, x0, y1, res, ft_phase, pc, gs, saz, d0, mult, wx, fw, wx0, wy1, wres, hour_doy,
                   hour_phase, gfl, c_hour, c_rate, c_head, c_ecc)
        # Cross this cell's part of the line, hour by hour: the rate changes at each hour
        # boundary (FBP creeps at a tiny positive rate when wet instead of stopping, so a rate
        # frozen at the entry hour could book hundreds of hours for one cell).
        dist = (t_next - t) * length
        while True:
            sp = ray_speed(c_rate[k], c_ecc[k], az - c_head[k])
            t_hour_end = (hour + 1 - t_ign_hours) - now
            if sp * t_hour_end >= dist:
                now += dist / sp
                break
            dist -= sp * t_hour_end
            now += t_hour_end
            hour += 1
            if hour >= n_hours or now > t_stop:
                return np.inf
            _state(k, hour, width, x0, y1, res, ft_phase, pc, gs, saz, d0, mult, wx, fw, wx0, wy1, wres, hour_doy,
                   hour_phase, gfl, c_hour, c_rate, c_head, c_ecc)
            waited = 0.0
            while c_rate[k] <= 0.0:                      # stopped mid-cell: wait for an hour that spreads
                now += 1.0
                waited += 1.0
                hour += 1
                if waited > max_wait or hour >= n_hours or now > t_stop:
                    return np.inf
                _state(k, hour, width, x0, y1, res, ft_phase, pc, gs, saz, d0, mult, wx, fw, wx0, wy1, wres,
                       hour_doy, hour_phase, gfl, c_hour, c_rate, c_head, c_ecc)
        if now > t_stop:
            return np.inf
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
def _solve(src_cells, src_times, t_stop, width, height, x0, y1, res, burnable, ft_phase, pc, gs, saz, d0, mult, wx,
           fw, wx0, wy1, wres, hour_doy, hour_phase, gfl, t_ign_hours, offsets, max_line, max_wait):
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
            continue
        r, c = i // width, i % width
        p = parent[i]
        pr, pc_ = p // width, p % width
        for k in range(offsets.shape[0]):
            rr, cc = r + offsets[k, 0], c + offsets[k, 1]
            if rr < 0 or rr >= height or cc < 0 or cc >= width:
                continue
            j = rr * width + cc
            if done[j] or not burnable[rr, cc]:
                continue
            cand = _line_time(r, c, rr, cc, t, t_ign_hours, max_wait, t_stop, width, x0, y1, res, burnable, ft_phase, pc, gs,
                              saz, d0, mult, wx, fw, wx0, wy1, wres, hour_doy, hour_phase, gfl, c_hour, c_rate,
                              c_head, c_ecc)
            best_parent = i
            if p != i:
                a = p
                if (rr - pr) * (rr - pr) + (cc - pc_) * (cc - pc_) > max_line2:
                    mr, mc = (pr + r) // 2, (pc_ + c) // 2
                    a = mr * width + mc
                    if not done[a] or a == i or (rr - mr) * (rr - mr) + (cc - mc) * (cc - mc) > max_line2:
                        a = -1
                if a >= 0:
                    ar, ac = a // width, a % width
                    cand2 = _line_time(ar, ac, rr, cc, T[a], t_ign_hours, max_wait, t_stop, width, x0, y1, res, burnable,
                                       ft_phase, pc, gs, saz, d0, mult, wx, fw, wx0, wy1, wres, hour_doy, hour_phase,
                                       gfl, c_hour, c_rate, c_head, c_ecc)
                    if cand2 < cand:
                        cand = cand2
                        best_parent = a
            if cand < T[j]:
                T[j] = cand
                parent[j] = best_parent
                heapq.heappush(heap, (cand, np.int64(j)))
    for i in range(n):
        if T[i] > t_stop:
            T[i] = np.inf
    return T


def solve(packed: FBPPacked, sources_xy, sources_t_hours, t_stop_hours: float,
          max_line_cells: int = MAX_LINE_CELLS, max_wait_hours: float = MAX_WAIT_HOURS) -> np.ndarray:
    """Arrival time (hours after the main ignition) with FBP rates; +inf where fire does not
    arrive by ``t_stop_hours``. ``sources_t_hours``: each source's start time
    relative to the main ignition."""
    g, w = packed.grid, packed.wgrid
    cells = source_cells(g, sources_xy)
    times = np.atleast_1d(np.asarray(sources_t_hours, float))
    if times.shape[0] != cells.shape[0]:
        raise ValueError("one start time per source")
    max_t = packed.weather.shape[0] - packed.t_ign_hours
    if t_stop_hours > max_t:
        raise ValueError(f"t_stop {t_stop_hours} h runs past the weather cube ({max_t:.1f} h after ignition)")
    T = _solve(cells, times, float(t_stop_hours), g.width, g.height, g.x0, g.y1, g.res, packed.burnable,
               packed.ft_phase, packed.pc, packed.gs, packed.saz, packed.d0, packed.mult, packed.weather, packed.fwi,
               w.x0, w.y1, w.res, packed.hour_doy, packed.hour_phase, packed.gfl, float(packed.t_ign_hours), OFFSETS,
               int(max_line_cells), float(max_wait_hours))
    return T.reshape(g.height, g.width).astype(np.float32)


def source_cells(grid: Grid, xy) -> np.ndarray:
    """Flat cell indices of map points (x, y) in EPSG:3005; raises if any is outside the grid."""
    xy = np.atleast_2d(np.asarray(xy, float))
    c = np.floor((xy[:, 0] - grid.x0) / grid.res).astype(np.int64)
    r = np.floor((grid.y1 - xy[:, 1]) / grid.res).astype(np.int64)
    if (c < 0).any() or (c >= grid.width).any() or (r < 0).any() or (r >= grid.height).any():
        raise ValueError("an ignition source lies outside the grid")
    return r * grid.width + c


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
