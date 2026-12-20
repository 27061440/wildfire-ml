"""
fbp/equations.py – the Canadian Forest Fire Behaviour Prediction System.

Forestry Canada Fire Danger Group (1992), ST-X-3, with the updates of Wotton, Alexander and
Taylor (2009), GLC-X-10, exactly as implemented in the Canadian Forest Service's ``cffdrs``
R package (``fbp()``; github.com/cffdrs/cffdrs_r) and its Python port (cffdrs_py), which
adds D-2 green aspen (Alexander 2010). Every equation below carries the number it has in
those sources. ``test_fbp.py`` checks this module against the R package's own reference
outputs (tests/cffdrs/).

One compiled function, :func:`fbp_point`, computes FBP for one point; the FBP cell state
(fbp/cells.py) calls it for each cell and hour, and :func:`fbp_arrays` loops it over
arrays. Units are those of the FBP System: rates m/min, wind km/h, slope %, fuel
consumption kg/m², intensity kW/m, foliar moisture %, angles radians clockwise from north.

Equilibrium spread only (no acceleration from a point ignition: ACCEL = 0).
Crown fire is part of the FBP rate of spread (the C-type equations
are empirical totals); CFB, SFC and HFI are computed for the record and as possible
model inputs.

Steps for one point (fbp(), output "All", ACCEL = 0, BUIEFF = 1):
  1. CBH and CFL from the fuel type's defaults; D0 (date of minimum foliar moisture)
     and FMC from latitude, longitude, elevation and day of year (eqs 1–8); FMC = 0 for
     D-1, D-2, S-1–3 and O-1.
  2. SFC, surface fuel consumption (eqs 9–25).
  3. Slope: spread factor SF (eq 39), slope-equivalent ISI (eqs 41–43), slope-equivalent
     wind WSE (eq 44), net wind vector WSV and its direction RAZ (eqs 47–51). On flat
     ground WSV = WS and RAZ = the wind's direction.
  4. ISI from FFMC and WSV, with the high-wind function above 40 km/h (eq 53a).
  5. RSI (eqs 26–36), buildup effect BE (eq 54), ROS = BE · RSI; C-6 has its own
     surface / crown blend (eqs 59–65). ROS ≤ 0 is set to 1e-6 m/min (cffdrs).
  6. CSI, RSO, CFB (eqs 56–58); TFC = SFC + CFC (eqs 66–67); HFI = 300 TFC ROS (eq 69).
  7. Length-to-breadth LB (eqs 79–81), back rate BROS (eqs 75–77), flank rate
     FROS = (ROS + BROS) / LB / 2 (eq 89), eccentricity E = sqrt(1 − 1/LB²).

Spread in other directions. cffdrs gives the rate towards angle θ from the head as
TROS = ROS (1 − E) / (1 − E cos θ): an ellipse with the ignition at its rear focus, fixed
by ROS and LB. This is the same ellipse as fbp/geometry.py (normal_speed for
front-normal rates, ray_speed for the solver). BROS and FROS are FBP's own back and flank rates and are
reported, but they do not shape the ellipse (as in cffdrs' TROS).

Fuel type codes are the integer codes of cffdrs_py (cffdrs.constants.FUEL_TYPE_CODES),
so values can be compared one to one: C1 … O1B = 0 … 16, NF 17, WA 18, D2 19.

Directions: ``waz`` is the direction the wind blows towards and ``saz`` the upslope
direction (cffdrs' WAZ = WD + π and SAZ = ASPECT + π), radians clockwise from north (in
this project, grid north of EPSG:3005, the frame of every data layer). ``raz`` (the
head fire direction) is returned in the same frame, in [0, 2π).
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

# ── Fuel types (cffdrs_py codes) ─────────────────────────────────────────────
FUEL_NAMES = ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "D1", "M1", "M2", "M3", "M4", "S1", "S2", "S3",
              "O1A", "O1B", "NF", "WA", "D2")
(C1, C2, C3, C4, C5, C6, C7, D1, M1, M2, M3, M4, S1, S2, S3, O1A, O1B, NF, WA, D2) = range(len(FUEL_NAMES))
FUEL_CODE = {n: i for i, n in enumerate(FUEL_NAMES)}
N_TYPES = len(FUEL_NAMES)

_nan = math.nan
# Table 6 (FCFDG 1992): RSI = a (1 − e^{−b ISI})^c. D2 uses D1's coefficients × 0.2 (Alexander 2010).
ROS_A = np.array([90, 110, 110, 110, 30, 30, 45, 30, 0, 0, 120, 100, 75, 40, 55, 190, 250, _nan, _nan, 30], np.float64)
ROS_B = np.array([0.0649, 0.0282, 0.0444, 0.0293, 0.0697, 0.0800, 0.0305, 0.0232, 0, 0, 0.0572, 0.0404, 0.0297,
                  0.0438, 0.0829, 0.0310, 0.0350, _nan, _nan, 0.0232], np.float64)
ROS_C = np.array([4.5, 1.5, 3.0, 1.5, 4.0, 3.0, 2.0, 1.6, 0, 0, 1.4, 1.48, 1.3, 1.7, 3.2, 1.4, 1.7, _nan, _nan, 1.6],
                 np.float64)
# Table 7 (FCFDG 1992): buildup effect. BUIo, q
BUI_O = np.array([72, 64, 62, 66, 56, 62, 106, 32, 50, 50, 50, 50, 38, 63, 31, 1, 1, _nan, _nan, 32], np.float64)
BUI_Q = np.array([0.9, 0.7, 0.75, 0.8, 0.8, 0.8, 0.85, 0.9, 0.8, 0.8, 0.8, 0.8, 0.75, 0.75, 0.75, 1.0, 1.0, _nan,
                  _nan, 0.9], np.float64)
# cffdrs crown_base_height() / crown_fuel_load() defaults (m, kg/m²)
CBH_DEFAULT = np.array([2, 3, 8, 4, 18, 7, 10, 0, 6, 6, 6, 6, 0, 0, 0, 0, 0, 0, 0, 0], np.float64)
CFL_DEFAULT = np.array([0.75, 0.8, 1.15, 1.2, 1.2, 1.8, 0.5, 0, 0.8, 0.8, 0.8, 0.8, 0, 0, 0, 0, 0, 0, 0, 0],
                       np.float64)

FFMC_COEFFICIENT = 250.0 * 59.5 / 101.0      # 147.2772…, as in cffdrs
ROS_FLOOR = 1e-6                             # m/min: cffdrs' constraint on ROS (and on SFC)
NO_SPREAD_M_MIN = 2e-6                       # ROS at or below this is the floor (× at most BE ≈ 1.5): no spread
D2_BUI_THRESHOLD = 80.0                      # D-2 green aspen: no spread below BUI 80 (Alexander 2010)
GFL_DEFAULT = 0.35                           # grass fuel load, kg/m² (cffdrs default)

N_OUT = 17
OUT_NAMES = ("ros", "raz", "lb", "ecc", "bros", "fros", "cfb", "sfc", "tfc", "hfi", "wsv", "isi", "fmc", "d0",
             "be", "csi", "rso")
(O_ROS, O_RAZ, O_LB, O_ECC, O_BROS, O_FROS, O_CFB, O_SFC, O_TFC, O_HFI, O_WSV, O_ISI, O_FMC, O_D0, O_BE, O_CSI,
 O_RSO) = range(N_OUT)


def is_burnable(code: int) -> bool:
    return 0 <= int(code) < N_TYPES and int(code) not in (NF, WA)


# ═══════════════════════════════════════════════════════════════════════════════
#  FWI pieces used by FBP
# ═══════════════════════════════════════════════════════════════════════════════

@njit(cache=True)
def ffmc_function(ffmc):
    """f(F), the fine fuel moisture function of the ISI (eqs 45–46 FCFDG 1992)."""
    m = FFMC_COEFFICIENT * (101.0 - ffmc) / (59.5 + ffmc)
    return 91.9 * math.exp(-0.1386 * m) * (1.0 + m ** 5.31 / 4.93e7)


@njit(cache=True)
def initial_spread_index(ffmc, ws, fbp_mod):
    """ISI from FFMC and wind (km/h). ``fbp_mod``: the FBP high-wind function above
    40 km/h (eq 53a FCFDG 1992); False is the FWI System's ISI."""
    if ws >= 40.0 and fbp_mod:
        fw = 12.0 * (1.0 - math.exp(-0.0818 * (ws - 28.0)))
    else:
        fw = math.exp(0.05039 * ws)
    return 0.208 * fw * ffmc_function(ffmc)


# ═══════════════════════════════════════════════════════════════════════════════
#  Rate of spread
# ═══════════════════════════════════════════════════════════════════════════════

@njit(cache=True)
def _is_basic(ft):
    return ft == C1 or ft == C2 or ft == C3 or ft == C4 or ft == C5 or ft == C7 or ft == D1 or ft == S1 \
        or ft == S2 or ft == S3 or ft == D2


@njit(cache=True)
def _basic_rsi(ft, isi):
    """Eq 26: RSI of the 'basic' types (C-1–5, C-7, D-1, S-1–3); D-2 = 0.2 × D-1."""
    r = ROS_A[ft] * (1.0 - math.exp(-ROS_B[ft] * isi)) ** ROS_C[ft]
    return 0.2 * r if ft == D2 else r


@njit(cache=True)
def _floored(x):
    return x if x > 0.0 else ROS_FLOOR


@njit(cache=True)
def curing_factor(cc):
    """Grass curing function (eqs 35a, 35b Wotton et al. 2009); cc = degree of curing, %."""
    if cc < 58.8:
        return 0.005 * (math.exp(0.061 * cc) - 1.0)
    return 0.176 + 0.02 * (cc - 58.8)


@njit(cache=True)
def buildup_effect(ft, bui):
    """Eq 54. BUI ≤ 0 (cffdrs' 'no BUI' sentinel) → 1. D-2: 0 for 0 ≤ BUI < 80."""
    if ft == D2 and 0.0 <= bui < D2_BUI_THRESHOLD:
        return 0.0
    if bui > 0.0 and BUI_O[ft] > 0.0:
        return math.exp(50.0 * math.log(BUI_Q[ft]) * (1.0 / bui - 1.0 / BUI_O[ft]))
    return 1.0


@njit(cache=True)
def rsi_calc(ft, isi, pc, pdf, cc):
    """Initial rate of spread RSI (m/min) for every type except C-6 (eqs 26–36). The
    mixedwood parts use the C-2 / D-1 rates as cffdrs' rate_of_spread() returns them
    with the BUI effect off, i.e. floored at 1e-6 m/min."""
    if _is_basic(ft):
        return _basic_rsi(ft, isi)
    if ft == M1:                                                    # eq 27
        return pc / 100.0 * _floored(_basic_rsi(C2, isi)) + (100.0 - pc) / 100.0 * _floored(_basic_rsi(D1, isi))
    if ft == M2:                                                    # eq 27, green: 0.2 × D-1
        return (pc / 100.0 * _floored(_basic_rsi(C2, isi))
                + 0.2 * (100.0 - pc) / 100.0 * _floored(_basic_rsi(D1, isi)))
    if ft == M3:                                                    # eqs 29–30 (Wotton et al. 2009)
        r = ROS_A[M3] * (1.0 - math.exp(-ROS_B[M3] * isi)) ** ROS_C[M3]
        return pdf / 100.0 * r + (1.0 - pdf / 100.0) * _floored(_basic_rsi(D1, isi))
    if ft == M4:                                                    # eqs 30, 33
        r = ROS_A[M4] * (1.0 - math.exp(-ROS_B[M4] * isi)) ** ROS_C[M4]
        return pdf / 100.0 * r + 0.2 * (1.0 - pdf / 100.0) * _floored(_basic_rsi(D1, isi))
    if ft == O1A or ft == O1B:                                      # eq 36 with the curing factor
        return ROS_A[ft] * (1.0 - math.exp(-ROS_B[ft] * isi)) ** ROS_C[ft] * curing_factor(cc)
    return -1.0                                                     # NF, WA, unknown (cffdrs: RSI = −1)


@njit(cache=True)
def critical_surface_intensity(fmc, cbh):
    """Eq 56 (kW/m)."""
    return 0.001 * cbh ** 1.5 * (460.0 + 25.9 * fmc) ** 1.5


@njit(cache=True)
def surface_rate_for_crowning(csi, sfc):
    """Eq 57: RSO (m/min), the surface rate at which crowning starts. SFC = 0 (D-2 below
    BUI 80) gives +inf (no crowning)."""
    if sfc <= 0.0:
        return math.inf if csi > 0.0 else math.nan
    return csi / (300.0 * sfc)


@njit(cache=True)
def crown_fraction_burned(ros, rso):
    """Eq 58."""
    if ros > rso:
        return 1.0 - math.exp(-0.23 * (ros - rso))
    return 0.0


@njit(cache=True)
def ros_calc(ft, isi, bui, fmc, sfc, pc, pdf, cc, cbh):
    """cffdrs rate_of_spread_extended(): (ROS m/min, CFB, CSI, RSO). ``bui`` < 0 switches
    the buildup effect off (cffdrs' NoBUI sentinel)."""
    csi = critical_surface_intensity(fmc, cbh)
    rso = surface_rate_for_crowning(csi, sfc)
    if ft == C6:
        rsi = 30.0 * (1.0 - math.exp(-0.08 * isi)) ** 3.0                          # eq 62
        fme = (1.5 - 0.00275 * fmc) ** 4.0 / (460.0 + 25.9 * fmc) * 1000.0        # eq 61
        rsc = 60.0 * (1.0 - math.exp(-0.0497 * isi)) * fme / 0.778                 # eq 64
        rss = rsi * buildup_effect(C6, bui)                                         # eq 63
        cfb = crown_fraction_burned(rss, rso) if (rsc > rss and rss > rso) else 0.0
        ros = rss + cfb * (rsc - rss) if rsc > rss else rss                         # eq 65
    else:
        rss = buildup_effect(ft, bui) * rsi_calc(ft, isi, pc, pdf, cc)
        cfb = crown_fraction_burned(rss, rso)
        ros = rss
    if not (ros > 0.0):
        ros = ROS_FLOOR
    return ros, cfb, csi, rso


@njit(cache=True)
def _ros_only(ft, isi, bui, fmc, sfc, pc, pdf, cc, cbh):
    return ros_calc(ft, isi, bui, fmc, sfc, pc, pdf, cc, cbh)[0]


# ═══════════════════════════════════════════════════════════════════════════════
#  Fuel consumption, foliar moisture, shape
# ═══════════════════════════════════════════════════════════════════════════════

@njit(cache=True)
def surface_fuel_consumption(ft, ffmc, bui, pc, gfl):
    """SFC, kg/m² (eqs 9–25). Floored at 1e-6, except D-2 below BUI 80 (0)."""
    if ft == D2 and 0.0 <= bui < D2_BUI_THRESHOLD:
        return 0.0
    if ft == C1:                                                    # eqs 9a, 9b (Wotton et al. 2009)
        if ffmc > 84.0:
            s = 0.75 + 0.75 * (1.0 - math.exp(-0.23 * (ffmc - 84.0))) ** 0.5
        else:
            s = 0.75 - 0.75 * (1.0 - math.exp(-0.23 * (84.0 - ffmc))) ** 0.5
    elif ft == C2 or ft == M3 or ft == M4:                          # eq 10
        s = 5.0 * (1.0 - math.exp(-0.0115 * bui))
    elif ft == C3 or ft == C4:                                      # eq 11
        s = 5.0 * (1.0 - math.exp(-0.0164 * bui)) ** 2.24
    elif ft == C5 or ft == C6:                                      # eq 12
        s = 5.0 * (1.0 - math.exp(-0.0149 * bui)) ** 2.48
    elif ft == C7:                                                  # eqs 13–15
        s = (2.0 * (1.0 - math.exp(-0.104 * (ffmc - 70.0))) if ffmc > 70.0 else 0.0) \
            + 1.5 * (1.0 - math.exp(-0.0201 * bui))
    elif ft == D1 or ft == D2:                                      # eq 16
        s = 1.5 * (1.0 - math.exp(-0.0183 * bui))
    elif ft == M1 or ft == M2:                                      # eq 17
        s = pc / 100.0 * (5.0 * (1.0 - math.exp(-0.0115 * bui))) \
            + (100.0 - pc) / 100.0 * (1.5 * (1.0 - math.exp(-0.0183 * bui)))
    elif ft == O1A or ft == O1B:                                    # eq 18
        s = gfl
    elif ft == S1:                                                  # eqs 19, 20, 25
        s = 4.0 * (1.0 - math.exp(-0.025 * bui)) + 4.0 * (1.0 - math.exp(-0.034 * bui))
    elif ft == S2:                                                  # eqs 21, 22, 25
        s = 10.0 * (1.0 - math.exp(-0.013 * bui)) + 6.0 * (1.0 - math.exp(-0.060 * bui))
    elif ft == S3:                                                  # eqs 23, 24, 25
        s = 12.0 * (1.0 - math.exp(-0.0166 * bui)) + 20.0 * (1.0 - math.exp(-0.0210 * bui))
    else:
        s = -999.0
    return s if s > 0.0 else ROS_FLOOR


@njit(cache=True)
def _round_half_even(x):
    r = math.floor(x + 0.5)
    if r - x == 0.5 and r % 2.0 != 0.0:                             # exactly half-way: to even (as R's round)
        r -= 1.0
    return r


@njit(cache=True)
def fmc_minimum_date(lat, lon_w, elv):
    """D0, day of year of minimum foliar moisture (eqs 1–4 FCFDG 1992), rounded as R does.
    ``lon_w``: longitude in degrees west, positive (cffdrs' LONG)."""
    if elv <= 0.0:
        latn = 46.0 + 23.4 * math.exp(-0.0360 * (150.0 - lon_w))
        d0 = 151.0 * (lat / latn)
    else:
        latn = 43.0 + 33.7 * math.exp(-0.0351 * (150.0 - lon_w))
        d0 = 142.1 * (lat / latn) + 0.0172 * elv
    return _round_half_even(d0)


@njit(cache=True)
def foliar_moisture_content(dj, d0):
    """FMC (%) from the day of year and D0 (eqs 5–8)."""
    nd = abs(dj - d0)
    if nd < 30.0:
        return 85.0 + 0.0189 * nd * nd
    if nd < 50.0:
        return 32.9 + 3.17 * nd - 0.0288 * nd * nd
    return 120.0


@njit(cache=True)
def length_to_breadth(ft, wsv):
    """LB (eq 79; grass eqs 80a/80b Wotton et al. 2009)."""
    if ft == O1A or ft == O1B:
        return 1.1 * wsv ** 0.464 if wsv >= 1.0 else 1.0
    return 1.0 + 8.729 * (1.0 - math.exp(-0.030 * wsv)) ** 2.155


# ═══════════════════════════════════════════════════════════════════════════════
#  Slope and wind
# ═══════════════════════════════════════════════════════════════════════════════

@njit(cache=True)
def _isf_from(rsf, a, b, c):
    """Eqs 41a/41b: slope-equivalent ISI of one type."""
    x = 1.0 - (rsf / a) ** (1.0 / c) if a > 0.0 else -math.inf
    if x >= 0.01:
        return math.log(x) / (-b)
    return math.log(0.01) / (-b)


@njit(cache=True)
def slope_adjustment(ft, ffmc, ws, waz, gs, saz, fmc, sfc, pc, pdf, cc, cbh):
    """cffdrs slope_adjustment(): net effective wind speed WSV (km/h) and direction RAZ
    (rad, towards; [0, 2π)) from wind (ws, waz) and slope (gs %, upslope azimuth saz)."""
    sf = 10.0 if gs >= 70.0 else math.exp(3.533 * (gs / 100.0) ** 1.2)       # eq 39
    isz = initial_spread_index(ffmc, 0.0, False)                              # ISI, no wind, level
    if _is_basic(ft) or ft == C6:
        rsf = _ros_only(ft, isz, -1.0, fmc, sfc, pc, pdf, cc, cbh) * sf      # eq 40
        a = 0.2 * ROS_A[ft] if ft == D2 else ROS_A[ft]
        isf = _isf_from(rsf, a, ROS_B[ft], ROS_C[ft])
    elif ft == M1 or ft == M2:                                                # eq 42a (C-2 and D-1)
        isf_c2 = _isf_from(_ros_only(C2, isz, -1.0, fmc, sfc, pc, pdf, cc, cbh) * sf, ROS_A[C2], ROS_B[C2], ROS_C[C2])
        isf_d1 = _isf_from(_ros_only(D1, isz, -1.0, fmc, sfc, pc, pdf, cc, cbh) * sf, ROS_A[D1], ROS_B[D1], ROS_C[D1])
        isf = pc / 100.0 * isf_c2 + (1.0 - pc / 100.0) * isf_d1
    elif ft == M3 or ft == M4:                                                # eqs 42b, 42c
        isf_m = _isf_from(_ros_only(ft, isz, -1.0, fmc, sfc, pc, 100.0, cc, cbh) * sf, ROS_A[ft], ROS_B[ft],
                          ROS_C[ft])
        isf_d1 = _isf_from(_ros_only(D1, isz, -1.0, fmc, sfc, pc, 100.0, cc, cbh) * sf, ROS_A[D1], ROS_B[D1],
                           ROS_C[D1])
        isf = pdf / 100.0 * isf_m + (1.0 - pdf / 100.0) * isf_d1
    elif ft == O1A or ft == O1B:                                              # eqs 43a, 43b
        rsf = _ros_only(ft, isz, -1.0, fmc, sfc, pc, pdf, cc, cbh) * sf
        cf = curing_factor(cc)
        isf = _isf_from(rsf, cf * ROS_A[ft], ROS_B[ft], ROS_C[ft])
    else:
        return math.nan, math.nan
    ff = ffmc_function(ffmc)
    wse = 1.0 / 0.05039 * math.log(isf / (0.208 * ff))                       # eqs 44a, 44d
    if wse > 40.0:
        if isf < 0.999 * 2.496 * ff:                                          # eqs 44b, 44e
            wse = 28.0 - (1.0 / 0.0818 * math.log(1.0 - isf / (2.496 * ff)))
        else:                                                                 # eq 44c
            wse = 112.45
    wsx = ws * math.sin(waz) + wse * math.sin(saz)                            # eq 47
    wsy = ws * math.cos(waz) + wse * math.cos(saz)                            # eq 48
    wsv = math.sqrt(wsx * wsx + wsy * wsy)                                    # eq 49
    if wsv <= 0.0:
        return 0.0, saz % (2.0 * math.pi)
    raz = math.acos(min(max(wsy / wsv, -1.0), 1.0))                           # eq 50
    if wsx < 0.0:                                                             # eq 51
        raz = 2.0 * math.pi - raz
    return wsv, raz


# ═══════════════════════════════════════════════════════════════════════════════
#  One point
# ═══════════════════════════════════════════════════════════════════════════════

@njit(cache=True)
def fbp_point(ft, ffmc, bui, ws, waz, gs, saz, lat, lon_w, elv, dj, pc, pdf, cc, gfl, d0_in, cbh_in, cfl_in, out):
    """FBP for one point (cffdrs fbp(), output "All", ACCEL = 0, BUIEFF = 1), written into
    ``out`` (length N_OUT, order OUT_NAMES; rates m/min, raz rad).

    ft: cffdrs_py fuel code; ffmc, bui: FWI codes; ws: 10-m open wind (km/h); waz: wind
    towards (rad); gs: slope (%); saz: upslope direction (rad); lat (°N), lon_w (°W,
    positive), elv (m): for D0; dj: day of year; pc: % conifer (M-1/2); pdf: % dead fir
    (M-3/4); cc: degree of grass curing (%); gfl: grass fuel load (kg/m²); d0_in, cbh_in,
    cfl_in: overrides (≤ 0 = the FBP default / computed value).
    Non-fuel, water and unknown codes give ROS 0 and NaN elsewhere.
    """
    for k in range(N_OUT):
        out[k] = math.nan
    if ft < 0 or ft >= N_TYPES or ft == NF or ft == WA:
        out[O_ROS] = 0.0
        return
    cbh = cbh_in if (cbh_in > 0.0 and cbh_in <= 50.0) else CBH_DEFAULT[ft]
    if cbh < 0.0:
        cbh = 1e-7
    cfl = cfl_in if (cfl_in > 0.0 and cfl_in <= 2.0) else CFL_DEFAULT[ft]
    if elv < 0.0:
        elv = 0.0
    d0 = d0_in if d0_in > 0.0 else fmc_minimum_date(lat, lon_w, elv)
    fmc = foliar_moisture_content(dj, d0)
    if ft == D1 or ft == D2 or ft == S1 or ft == S2 or ft == S3 or ft == O1A or ft == O1B:
        fmc = 0.0
        d0 = 0.0
    sfc = surface_fuel_consumption(ft, ffmc, bui, pc, gfl)
    if gs > 0.0 and ffmc > 0.0:
        wsv, raz = slope_adjustment(ft, ffmc, ws, waz, gs, saz, fmc, sfc, pc, pdf, cc, cbh)
    else:
        wsv, raz = ws, waz % (2.0 * math.pi)
    isi = initial_spread_index(ffmc, wsv, True)
    ros, cfb, csi, rso = ros_calc(ft, isi, bui, fmc, sfc, pc, pdf, cc, cbh)
    if not (cfl > 0.0):
        cfb = 0.0
    cfc = cfl * cfb                                                           # eq 66a
    if ft == M1 or ft == M2:
        cfc *= pc / 100.0                                                     # eq 66b
    elif ft == M3 or ft == M4:
        cfc *= pdf / 100.0                                                    # eq 66c
    tfc = sfc + cfc                                                           # eq 67
    lb = length_to_breadth(ft, wsv)
    ff = ffmc_function(ffmc)
    bisi = 0.208 * math.exp(-0.05039 * wsv) * ff                              # eqs 75, 76
    bros = _ros_only(ft, bisi, bui, fmc, sfc, pc, pdf, cc, cbh)               # eq 77
    out[O_ROS] = ros
    out[O_RAZ] = raz % (2.0 * math.pi)
    out[O_LB] = lb
    out[O_ECC] = math.sqrt(1.0 - 1.0 / (lb * lb)) if lb > 1.0 else 0.0
    out[O_BROS] = bros
    out[O_FROS] = (ros + bros) / lb / 2.0                                     # eq 89
    out[O_CFB] = cfb
    out[O_SFC] = sfc
    out[O_TFC] = tfc
    out[O_HFI] = 300.0 * tfc * ros                                            # eq 69
    out[O_WSV] = wsv
    out[O_ISI] = isi
    out[O_FMC] = fmc
    out[O_D0] = d0
    out[O_BE] = buildup_effect(ft, bui)
    out[O_CSI] = csi
    out[O_RSO] = rso


@njit(cache=True)
def _fbp_loop(ft, ffmc, bui, ws, waz, gs, saz, lat, lon_w, elv, dj, pc, pdf, cc, gfl, d0, cbh, cfl):
    n = ft.shape[0]
    res = np.empty((N_OUT, n))
    o = np.empty(N_OUT)
    for k in range(n):
        fbp_point(ft[k], ffmc[k], bui[k], ws[k], waz[k], gs[k], saz[k], lat[k], lon_w[k], elv[k], dj[k], pc[k],
                  pdf[k], cc[k], gfl[k], d0[k], cbh[k], cfl[k], o)
        for j in range(N_OUT):
            res[j, k] = o[j]
    return res


def fbp_arrays(fuel, ffmc, bui, ws, waz=0.0, gs=0.0, saz=0.0, lat=55.0, lon_w=120.0, elv=0.0, dj=180, pc=50.0,
               pdf=35.0, cc=80.0, gfl=GFL_DEFAULT, d0=0.0, cbh=0.0, cfl=0.0) -> dict:
    """:func:`fbp_point` over arrays (inputs broadcast together). ``fuel``: cffdrs_py codes
    or names ("C2", "C-2", "O1b" …). Returns a dict of arrays keyed by OUT_NAMES (FBP units)."""
    fuel = np.asarray(fuel)
    if fuel.dtype.kind in "OUS":
        fuel = np.vectorize(fuel_code)(fuel)
    arrs = np.broadcast_arrays(fuel.astype(np.int64), *(np.asarray(v, np.float64) for v in
                                                         (ffmc, bui, ws, waz, gs, saz, lat, lon_w, elv, dj, pc, pdf,
                                                          cc, gfl, d0, cbh, cfl)))
    shape = arrs[0].shape
    flat = [np.ascontiguousarray(a.ravel()) for a in arrs]
    res = _fbp_loop(*flat)
    return {name: res[j].reshape(shape) for j, name in enumerate(OUT_NAMES)}


def fuel_code(name) -> int:
    """'C-2', 'c2', 'O-1b', 'D-2' → cffdrs_py code; unknown names raise."""
    key = str(name).upper().replace("-", "").replace(" ", "")
    if key not in FUEL_CODE:
        raise ValueError(f"unknown FBP fuel type {name!r}")
    return FUEL_CODE[key]
