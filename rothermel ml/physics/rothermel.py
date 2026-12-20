from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from numba import njit

import config
from physics.spread_geometry import FT_MIN_PER_MPH, eccentricity, length_to_breadth

# Unit conversions
FT_MIN_TO_M_H = 0.3048 * 60.0            # 18.288
M_S_TO_FT_MIN = 60.0 / 0.3048            # 196.85
BTU_FT2_MIN_TO_KW_M2 = 1055.05585 / 0.09290304 / 60.0 / 1000.0   # 0.18927
WIND_LIMIT = {"none": 0, "rothermel1972": 1, "ros_le_wind": 2}
DEFAULT_WIND_LIMIT = "ros_le_wind"

# Fuel table columns (row = fuel model number)
DEPTH, MX, HEAT, W1, W10, W100, WH, WW, S1, S10, S100, SH, SW, BURNABLE, DYNAMIC = range(15)
N_COLS = 15
RHO_P = 32.0          # lb/ft³
S_T = 0.0555
S_E = 0.010


def fuel_table(fuel_models_path: str | Path = config.TABLES_DIR / "fuel_models.csv") -> np.ndarray:
    """``tables/fuel_models.csv`` → float64 array (256, 15) indexed by fuel model number
    (imperial units). Rows for undefined numbers are NaN (treated as non-burnable)."""
    import pandas as pd
    fm = pd.read_csv(fuel_models_path)
    tab = np.full((256, N_COLS), np.nan)
    for _, r in fm.iterrows():
        n = int(r["number"])
        tab[n] = [r["depth_ft"], r["mx_dead_pct"] / 100.0, r["heat_btu_lb"],
                  r["w_1h_lb_ft2"], r["w_10h_lb_ft2"], r["w_100h_lb_ft2"], r["w_herb_lb_ft2"], r["w_woody_lb_ft2"],
                  r["sav_1h_per_ft"], r["sav_10h_per_ft"], r["sav_100h_per_ft"], r["sav_herb_per_ft"],
                  r["sav_woody_per_ft"], float(bool(r["burnable"])), float(bool(r["dynamic"]))]
    return tab


@njit(cache=True)
def _size_class(sav: float) -> int:
    if sav >= 1200.0:
        return 1
    if sav >= 192.0:
        return 2
    if sav >= 96.0:
        return 3
    if sav >= 48.0:
        return 4
    if sav >= 16.0:
        return 5
    return 6


@njit(cache=True)
def surface_fire(ft, model, m1, m10, m100, m_herb, m_woody, u_mid_ftmin, wind_to, slope_tan, aspect, limit_mode):
    """Rothermel surface fire for one cell.

    Moistures are fractions; ``u_mid_ftmin`` midflame wind (ft/min); directions in radians.
    Returns (R0 ft/min, R_head ft/min, head direction rad, U_E ft/min, LB, e, I_R Btu/ft²/min).
    Non-burnable or undefined models return zeros (LB 1).
    """
    zero = (0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    if model < 0 or model >= ft.shape[0]:
        return zero
    row = ft[model]
    if not (row[BURNABLE] > 0.5):           # also catches NaN rows
        return zero
    delta, mxd, h = row[DEPTH], row[MX], row[HEAT]
    if delta <= 0.0:
        return zero

    w = np.array([row[W1], row[W10], row[W100], 0.0, row[WH], row[WW]])
    sav = np.array([row[S1], row[S10], row[S100], 0.0, row[SH], row[SW]])
    mois = np.array([m1, m10, m100, 0.0, m_herb, m_woody])
    mx = np.array([mxd, mxd, mxd, 0.0, 0.0, 0.0])
    if row[DYNAMIC] > 0.5:
        green = min(1.0, max(0.0, m_herb / 0.9 - 1.0 / 3.0))
        w[3] = row[WH] * (1.0 - green)
        w[4] = row[WH] * green
        sav[3] = row[SH]
        mois[3] = m1
        mx[3] = mxd

    # 2. Weights
    a = sav * w / RHO_P
    a_dead = a[0] + a[1] + a[2] + a[3]
    a_live = a[4] + a[5]
    a_tot = a_dead + a_live
    if a_tot <= 1e-12:
        return zero
    f = np.zeros(6)
    if a_dead > 1e-12:
        for i in range(4):
            f[i] = a[i] / a_dead
    if a_live > 1e-12:
        for i in range(4, 6):
            f[i] = a[i] / a_live
    fd, fl = a_dead / a_tot, a_live / a_tot
    cls = np.empty(6, np.int64)
    for i in range(6):
        cls[i] = _size_class(sav[i])
    g = np.zeros(6)
    for i in range(6):
        lo, hi = (0, 4) if i < 4 else (4, 6)
        for j in range(lo, hi):
            if cls[j] == cls[i]:
                g[i] += f[j]

    # 3. Live moisture of extinction
    lf = np.zeros(6)
    for i in range(6):
        if sav[i] > 1e-6:
            lf[i] = w[i] * math.exp((-138.0 if i < 4 else -500.0) / sav[i])
    dead_lf = lf[0] + lf[1] + lf[2] + lf[3]
    live_lf = lf[4] + lf[5]
    mx_live = mxd
    if dead_lf > 1e-6 and live_lf > 1e-6:
        dead_m = (mois[0] * lf[0] + mois[1] * lf[1] + mois[2] * lf[2] + mois[3] * lf[3]) / dead_lf
        mx_live = max(mxd, 2.9 * (dead_lf / live_lf) * (1.0 - dead_m / mxd) - 0.226)
    mx[4] = mx_live
    mx[5] = mx_live

    # 4. Characteristic SAV and packing
    sig_d = f[0] * sav[0] + f[1] * sav[1] + f[2] * sav[2] + f[3] * sav[3]
    sig_l = f[4] * sav[4] + f[5] * sav[5]
    sigma = fd * sig_d + fl * sig_l
    w_sum = w[0] + w[1] + w[2] + w[3] + w[4] + w[5]
    beta = w_sum / RHO_P / delta
    beta_op = 3.348 * sigma ** -0.8189
    ratio = beta / beta_op

    # 5. Reaction velocity
    big_a = 133.0 * sigma ** -0.7913
    s15 = sigma ** 1.5
    gamma = s15 / (495.0 + 0.0594 * s15) * ratio ** big_a * math.exp(big_a * (1.0 - ratio))

    # 6–7. Damping, reaction intensity
    eta_s = 0.174 * S_E ** -0.19
    i_r = 0.0
    for c in range(2):
        lo, hi = (0, 4) if c == 0 else (4, 6)
        mf_c, mx_c, wn_c, ftot = 0.0, 0.0, 0.0, 0.0
        for i in range(lo, hi):
            mf_c += f[i] * mois[i]
            mx_c += f[i] * mx[i]
            wn_c += g[i] * w[i] * (1.0 - S_T)
            ftot += f[i]
        if ftot <= 0.0 or mx_c <= 0.0:
            continue
        r = mf_c / mx_c
        if r >= 1.0:                                     # at or above extinction (the cubic is 0 at r = 1)
            continue
        eta_m = 1.0 - 2.59 * r + 5.11 * r * r - 3.52 * r * r * r
        i_r += wn_c * h * eta_m * eta_s
    i_r *= gamma
    xi = math.exp((0.792 + 0.681 * math.sqrt(sigma)) * (beta + 0.1)) / (192.0 + 0.2595 * sigma)

    # 8. Heat sink and no-wind, no-slope spread
    rho_b = w_sum / delta
    q_d, q_l = 0.0, 0.0
    for i in range(6):
        if sav[i] > 1e-6 and mois[i] > 0.0:
            term = f[i] * math.exp(-138.0 / sav[i]) * (250.0 + 1116.0 * mois[i])
            if i < 4:
                q_d += term
            else:
                q_l += term
    sink = rho_b * (fd * q_d + fl * q_l)
    r0 = i_r * xi / sink if sink > 0.0 else 0.0
    if r0 <= 0.0:
        return (0.0, 0.0, 0.0, 0.0, 1.0, 0.0, i_r)

    # 9. Wind and slope factors
    big_b = 0.02526 * sigma ** 0.54
    big_c = 7.47 * math.exp(-0.133 * sigma ** 0.55)
    big_e = 0.715 * math.exp(-3.59e-4 * sigma)
    fac = ratio ** big_e                                    # (β/β_op)^E
    phi_w = big_c * u_mid_ftmin ** big_b / fac if u_mid_ftmin > 0.0 else 0.0
    phi_s = 5.275 * beta ** -0.3 * slope_tan * slope_tan

    # 10. Combine as vectors (horizontal plane, BehavePlus)
    up = aspect + math.pi
    d = wind_to - up
    x = phi_s + phi_w * math.cos(d)
    y = phi_w * math.sin(d)
    phi_e = math.sqrt(x * x + y * y)
    if phi_e > 1e-12:
        head = up + math.atan2(y, x)
    elif phi_s > 0.0:
        head = up
    else:
        head = wind_to
    head = head % (2.0 * math.pi)
    u_eff = (phi_e * fac / big_c) ** (1.0 / big_b) if phi_e > 1e-12 else 0.0

    # 11. Wind limit
    if limit_mode == 1:
        u_max = 0.9 * i_r
        if u_eff > u_max:
            u_eff = u_max
            phi_e = big_c * u_max ** big_b / fac
    r_head = r0 * (1.0 + phi_e)
    if limit_mode == 2 and u_eff > 0.0 and r_head > u_eff:
        r_head = max(u_eff, r0)

    # 12. Ellipse
    lb = length_to_breadth(u_eff / FT_MIN_PER_MPH)
    return (r0, r_head, head, u_eff, lb, eccentricity(lb), i_r)


@njit(cache=True)
def _surface_fire_loop(ft, model, m1, m10, m100, mh, mw, u, wto, slope_tan, aspect, limit_mode):
    n = model.shape[0]
    out = np.empty((7, n))
    for k in range(n):
        res = surface_fire(ft, model[k], m1[k], m10[k], m100[k], mh[k], mw[k], u[k], wto[k],
                           slope_tan[k], aspect[k], limit_mode)
        for j in range(7):
            out[j, k] = res[j]
    return out


def midflame_wind_ms(u10_ms, waf) -> np.ndarray:
    """10 m wind → midflame wind (m/s): ÷ 1.15 to 20 ft (Turner and Lawson 1978), × WAF."""
    return np.asarray(u10_ms, float) / 1.15 * np.asarray(waf, float)


def head_ros(ft: np.ndarray, model, m1, m10, m100, m_herb, m_woody, u_mid_ms, wind_to, slope_rad, aspect,
             wind_limit: str = DEFAULT_WIND_LIMIT) -> dict:
    """Rothermel surface fire for arrays of cells (inputs broadcast together).

    model: fuel model numbers; moistures: fractions; u_mid_ms: midflame wind (m/s);
    wind_to, aspect: radians clockwise from grid north; slope_rad: slope angle (radians).
    Returns dict of arrays: r0_m_h, r_head_m_h, head_dir, u_eff_m_s, lb, ecc, i_r_kw_m2.
    """
    if wind_limit not in WIND_LIMIT:
        raise ValueError(f"wind_limit must be one of {list(WIND_LIMIT)}")
    arrs = np.broadcast_arrays(np.asarray(model), *(np.asarray(v, float) for v in
                                                   (m1, m10, m100, m_herb, m_woody, u_mid_ms, wind_to, slope_rad, aspect)))
    shape = arrs[0].shape
    flat = [np.ascontiguousarray(a.ravel()) for a in arrs]
    out = _surface_fire_loop(np.ascontiguousarray(ft, dtype=np.float64), flat[0].astype(np.int64), flat[1], flat[2],
                             flat[3], flat[4], flat[5], flat[6] * M_S_TO_FT_MIN, flat[7], np.tan(flat[8]), flat[9],
                             WIND_LIMIT[wind_limit])
    return {"r0_m_h": (out[0] * FT_MIN_TO_M_H).reshape(shape),
            "r_head_m_h": (out[1] * FT_MIN_TO_M_H).reshape(shape),
            "head_dir": out[2].reshape(shape),
            "u_eff_m_s": (out[3] / M_S_TO_FT_MIN).reshape(shape),
            "lb": out[4].reshape(shape), "ecc": out[5].reshape(shape),
            "i_r_kw_m2": (out[6] * BTU_FT2_MIN_TO_KW_M2).reshape(shape)}
