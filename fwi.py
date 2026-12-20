"""
fbp/fwi.py – the Canadian Forest Fire Weather Index (FWI) System.

Van Wagner (1987), Van Wagner and Pickett (1985), and the hourly FFMC of Van Wagner (1977),
exactly as implemented in the Canadian Forest Service's ``cffdrs`` R package
(fine_fuel_moisture_code, duff_moisture_code, drought_code, buildup_index,
initial_spread_index, fire_weather_index, hourly_fine_fuel_moisture_code). Checked against
the package's reference outputs in test_fbp.py.

Inputs: temperature (°C), relative humidity (%), 10-m wind (km/h), rain (mm): for the
daily codes, noon local standard time values and the rain of the 24 hours ending at noon;
for the hourly FFMC, the hour's values and the rain of that hour.

``run_codes`` runs the whole season for many weather cells at once: daily FFMC, DMC, DC,
ISI, BUI and FWI at each noon, and the hourly FFMC every hour, from the startup values.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from fbp.equations import FFMC_COEFFICIENT, initial_spread_index

FFMC_START, DMC_START, DC_START = 85.0, 6.0, 15.0          # standard startup values (Van Wagner 1987; cffdrs)

# Day-length factors (cffdrs duff_moisture_code / drought_code)
_ELL01 = np.array([6.5, 7.5, 9, 12.8, 13.9, 13.9, 12.4, 10.9, 9.4, 8, 7, 6], np.float64)        # lat ≥ 30°N
_ELL02 = np.array([7.9, 8.4, 8.9, 9.5, 9.9, 10.2, 10.1, 9.7, 9.1, 8.6, 8.1, 7.8], np.float64)    # 10–30°N
_ELL03 = np.array([10.1, 9.6, 9.1, 8.5, 8.1, 7.8, 7.9, 8.3, 8.9, 9.4, 9.9, 10.2], np.float64)   # 10–30°S
_ELL04 = np.array([11.5, 10.5, 9.2, 7.9, 6.8, 6.2, 6.5, 7.4, 8.7, 10, 11.2, 11.8], np.float64)  # south of 30°S
_FL01 = np.array([-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5, 2.4, 0.4, -1.6, -1.6], np.float64)   # north of 20°S
_FL02 = np.array([6.4, 5, 2.4, 0.4, -1.6, -1.6, -1.6, -1.6, -1.6, 0.9, 3.8, 5.8], np.float64)   # south of 20°S


@njit(cache=True)
def ffmc_daily(ffmc_yda, temp, rh, ws, prec):
    """Daily FFMC (Van Wagner 1987 eqs 1–10; cffdrs fine_fuel_moisture_code)."""
    wmo = FFMC_COEFFICIENT * (101.0 - ffmc_yda) / (59.5 + ffmc_yda)
    if prec > 0.5:
        ra = prec - 0.5                                                          # eq 2
        add = 42.5 * ra * math.exp(-100.0 / (251.0 - wmo)) * (1.0 - math.exp(-6.93 / ra))
        if wmo > 150.0:                                                          # eq 3b
            wmo = wmo + 0.0015 * (wmo - 150.0) * (wmo - 150.0) * math.sqrt(ra) + add
        else:                                                                    # eq 3a
            wmo = wmo + add
    if wmo > 250.0:
        wmo = 250.0
    e = 0.18 * (21.1 - temp) * (1.0 - 1.0 / math.exp(rh * 0.115))
    ed = 0.942 * rh ** 0.679 + 11.0 * math.exp((rh - 100.0) / 10.0) + e          # eq 4
    ew = 0.618 * rh ** 0.753 + 10.0 * math.exp((rh - 100.0) / 10.0) + e          # eq 5
    wm = wmo
    if wmo < ed and wmo < ew:                                                    # wetting, eqs 6a, 6b, 9
        z = 0.424 * (1.0 - ((100.0 - rh) / 100.0) ** 1.7) + 0.0694 * math.sqrt(ws) * (1.0 - ((100.0 - rh) / 100.0) ** 8)
        x = z * 0.581 * math.exp(0.0365 * temp)
        wm = ew - (ew - wmo) / 10.0 ** x
    if wmo > ed:                                                                 # drying, eqs 7a, 7b, 8
        z = 0.424 * (1.0 - (rh / 100.0) ** 1.7) + 0.0694 * math.sqrt(ws) * (1.0 - (rh / 100.0) ** 8)
        x = z * 0.581 * math.exp(0.0365 * temp)
        wm = ed + (wmo - ed) / 10.0 ** x
    f = 59.5 * (250.0 - wm) / (FFMC_COEFFICIENT + wm)                            # eq 10
    return min(max(f, 0.0), 101.0)


@njit(cache=True)
def dmc_daily(dmc_yda, temp, rh, prec, lat, mon):
    """Daily DMC (eqs 11–16), latitude-adjusted day length as cffdrs (lat.adjust = TRUE).
    ``mon``: 1–12."""
    t = temp if temp >= -1.1 else -1.1
    if lat <= 30.0 and lat > 10.0:
        ell = _ELL02[mon - 1]
    elif lat <= -10.0 and lat > -30.0:
        ell = _ELL03[mon - 1]
    elif lat <= -30.0 and lat >= -90.0:
        ell = _ELL04[mon - 1]
    elif lat <= 10.0 and lat > -10.0:
        ell = 9.0
    else:
        ell = _ELL01[mon - 1]
    rk = 1.894 * (t + 1.1) * (100.0 - rh) * ell * 1e-4                          # eq 16
    if prec <= 1.5:
        pr = dmc_yda
    else:
        rw = 0.92 * prec - 1.27                                                  # eq 11
        wmi = 20.0 + 280.0 / math.exp(0.023 * dmc_yda)                           # eq 12 (as cffdrs)
        if dmc_yda <= 33.0:                                                      # eqs 13a–c
            b = 100.0 / (0.5 + 0.3 * dmc_yda)
        elif dmc_yda <= 65.0:
            b = 14.0 - 1.3 * math.log(dmc_yda)
        else:
            b = 6.2 * math.log(dmc_yda) - 17.2
        wmr = wmi + 1000.0 * rw / (48.77 + b * rw)                               # eq 14
        pr = 43.43 * (5.6348 - math.log(wmr - 20.0))                             # eq 15 (as cffdrs)
    if pr < 0.0:
        pr = 0.0
    d = pr + rk
    return d if d > 0.0 else 0.0


@njit(cache=True)
def dc_daily(dc_yda, temp, rh, prec, lat, mon):
    """Daily DC (eqs 18–23), latitude-adjusted as cffdrs. ``rh`` is not used (as in the
    equations); kept for a uniform signature."""
    t = temp if temp >= -2.8 else -2.8
    if lat <= -20.0:
        fl = _FL02[mon - 1]
    elif lat <= 20.0:
        fl = 1.4
    else:
        fl = _FL01[mon - 1]
    pe = (0.36 * (t + 2.8) + fl) / 2.0                                           # eq 22
    if pe < 0.0:
        pe = 0.0
    if prec <= 2.8:
        dr = dc_yda
    else:
        rw = 0.83 * prec - 1.27                                                  # eq 18
        smi = 800.0 * math.exp(-dc_yda / 400.0)                                  # eq 19
        dr = dc_yda - 400.0 * math.log(1.0 + 3.937 * rw / smi)                   # eq 21 (as cffdrs)
        if dr < 0.0:
            dr = 0.0
    d = dr + pe
    return d if d > 0.0 else 0.0


@njit(cache=True)
def buildup_index(dmc, dc):
    """BUI (eqs 27a, 27b)."""
    if dmc == 0.0 and dc == 0.0:
        bui1 = 0.0
    else:
        bui1 = 0.8 * dc * dmc / (dmc + 0.4 * dc)
    p = 0.0 if dmc == 0.0 else (dmc - bui1) / dmc
    cc = 0.92 + (0.0114 * dmc) ** 1.7
    bui0 = dmc - cc * p
    if bui0 < 0.0:
        bui0 = 0.0
    return bui0 if bui1 < dmc else bui1


@njit(cache=True)
def fire_weather_index(isi, bui):
    """FWI (eqs 28–30)."""
    if bui > 80.0:
        bb = 0.1 * isi * (1000.0 / (25.0 + 108.64 / math.exp(0.023 * bui)))
    else:
        bb = 0.1 * isi * (0.626 * bui ** 0.809 + 2.0)
    if bb <= 1.0:
        return bb
    return math.exp(2.72 * (0.434 * math.log(bb)) ** 0.647)


@njit(cache=True)
def ffmc_hourly(temp, rh, ws, prec, fo, t0):
    """Hourly FFMC (Van Wagner 1977; cffdrs hourly_fine_fuel_moisture_code). ``fo``: the
    FFMC t0 hours earlier; ``prec``: rain in those hours (mm)."""
    mo = FFMC_COEFFICIENT * (101.0 - fo) / (59.5 + fo)
    if prec > 0.0:
        rf = prec
        mr = mo + 42.5 * rf * math.exp(-100.0 / (251.0 - mo)) * (1.0 - math.exp(-6.93 / rf))
        if mo > 150.0:
            mr += 0.0015 * (mo - 150.0) ** 2 * rf ** 0.5
        mo = mr if mr < 250.0 else 250.0
    e = 0.18 * (21.1 - temp) * (1.0 - math.exp(-0.115 * rh))
    ed = 0.942 * rh ** 0.679 + 11.0 * math.exp((rh - 100.0) / 10.0) + e
    ew = 0.618 * rh ** 0.753 + 10.0 * math.exp((rh - 100.0) / 10.0) + e
    if mo > ed:                                                                  # drying
        ko = 0.424 * (1.0 - (rh / 100.0) ** 1.7) + 0.0694 * ws ** 0.5 * (1.0 - (rh / 100.0) ** 8)
        kd = ko * 0.0579 * math.exp(0.0365 * temp)
        m = ed + (mo - ed) * 10.0 ** (-kd * t0)
    elif mo < ew:                                                                # wetting
        k1 = 0.424 * (1.0 - ((100.0 - rh) / 100.0) ** 1.7) + 0.0694 * ws ** 0.5 * (1.0 - ((100.0 - rh) / 100.0) ** 8)
        kw = k1 * 0.0579 * math.exp(0.0365 * temp)
        m = ew - (ew - mo) * 10.0 ** (-kw * t0)
    else:                                                                        # between the equilibria
        m = mo
    f = 59.5 * (250.0 - m) / (FFMC_COEFFICIENT + m)
    return f if f > 0.0 else 0.0


# ═══════════════════════════════════════════════════════════════════════════════
#  A whole season for many cells
# ═══════════════════════════════════════════════════════════════════════════════

@njit(cache=True)
def _season(temp, rh, ws, prec, lat, noon, month, clock0, ffmc0, dmc0, dc0, daily, hourly):
    n_h, n_c = temp.shape
    n_d = noon.shape[0]
    for c in range(n_c):
        f, p, d = ffmc0, dmc0, dc0
        for j in range(n_d):
            h = noon[j]
            r24 = 0.0
            for k in range(h - 23, h + 1):
                r24 += prec[k, c]
            r = rh[h, c] if rh[h, c] < 100.0 else 99.9999                       # as cffdrs fwi()
            f = ffmc_daily(f, temp[h, c], r, ws[h, c], r24)
            p = dmc_daily(p, temp[h, c], r, r24, lat[c], month[j])
            d = dc_daily(d, temp[h, c], r, r24, lat[c], month[j])
            isi = initial_spread_index(f, ws[h, c], False)
            bui = buildup_index(p, d)
            daily[j, 0, c] = f
            daily[j, 1, c] = p
            daily[j, 2, c] = d
            daily[j, 3, c] = isi
            daily[j, 4, c] = bui
            daily[j, 5, c] = fire_weather_index(isi, bui)
        fo = ffmc0
        for h in range(n_h):
            if h < clock0:
                hourly[h, c] = math.nan
                continue
            r = min(max(rh[h, c], 0.0), 100.0)
            fo = ffmc_hourly(temp[h, c], r, ws[h, c], prec[h, c], fo, 1.0)
            hourly[h, c] = fo


DAILY_NAMES = ("ffmc_d", "dmc", "dc", "isi_d", "bui", "fwi_d")


def run_codes(temp, rh, ws_kmh, prec, lat, noon_index, month, clock0: int,
              start=(FFMC_START, DMC_START, DC_START)) -> tuple[np.ndarray, np.ndarray]:
    """FWI System over a season for n_c cells.

    temp, rh, ws_kmh, prec: (n_h, n_c) hourly series (rain = mm in the hour ending at that
    time). noon_index: (n_d,) hour index of each day's noon, ascending, each ≥ clock0 and
    ≥ 23 (the 24 h of rain before it must be in the series). month: (n_d,) 1–12 of each day.
    clock0: first hour of the hourly FFMC (its FFMC the hour before is the startup FFMC).
    Returns (daily (n_d, 6, n_c) in DAILY_NAMES order, hourly FFMC (n_h, n_c), NaN before clock0).
    """
    temp, rh, ws, prec = (np.ascontiguousarray(np.asarray(a, np.float64)) for a in (temp, rh, ws_kmh, prec))
    if not (temp.shape == rh.shape == ws.shape == prec.shape) or temp.ndim != 2:
        raise ValueError("temp, rh, ws_kmh and prec must be (hours, cells) arrays of one shape")
    noon = np.ascontiguousarray(np.asarray(noon_index, np.int64))
    month = np.ascontiguousarray(np.asarray(month, np.int64))
    lat = np.ascontiguousarray(np.broadcast_to(np.asarray(lat, np.float64), (temp.shape[1],)))
    if len(noon) != len(month):
        raise ValueError("one month per noon")
    if len(noon) and (noon.min() < max(23, clock0) or noon.max() >= temp.shape[0] or np.any(np.diff(noon) <= 0)):
        raise ValueError("noon indices must be ascending, ≥ max(23, clock0) and inside the series")
    if np.any((month < 1) | (month > 12)):
        raise ValueError("months must be 1–12")
    if np.any(prec < 0) or not np.isfinite(prec).all() or not np.isfinite(temp).all() or \
            not np.isfinite(rh).all() or not np.isfinite(ws).all() or np.any(ws < 0):
        raise ValueError("weather must be finite, with rain ≥ 0 and wind ≥ 0")
    daily = np.empty((len(noon), len(DAILY_NAMES), temp.shape[1]))
    hourly = np.empty(temp.shape)
    _season(temp, rh, ws, prec, lat, noon, month, int(clock0), float(start[0]), float(start[1]), float(start[2]),
            daily, hourly)
    return daily, hourly


def wf93_season_starts(tmax: np.ndarray, months: np.ndarray, days: np.ndarray, start_c: float = 12.0,
                       end_c: float = 5.0) -> tuple[list[int], list[int]]:
    """Fire season starts and ends by Wotton and Flannigan (1993), as cffdrs fire_season()
    (method "WF93", no snow): the season starts on a day when each of the 3 days before had
    a maximum temperature above ``start_c``, and ends on a day when each of the 3 days
    before was below ``end_c``. (cffdrs' calendar-year rule: a start found on 4 January is
    moved to 1 January.) Returns (start day indices, end day indices) into ``tmax``."""
    tmax = np.asarray(tmax, float)
    starts, ends, active = [], [], False
    for k in range(3, len(tmax)):
        prev = tmax[k - 3:k]
        if not active and np.all(prev > start_c):
            active = True
            starts.append(k - 3 if (months[k] == 1 and days[k] == 4) else k)
        if active and np.all(prev < end_c):
            active = False
            ends.append(k)
    return starts, ends
