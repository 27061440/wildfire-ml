"""
physics/spread_geometry.py – shape of the spread ellipse.

The fire spreads as an ellipse with the ignition at its rear focus (Anderson 1983;
Albini and Chase 1980). Two equivalent ways to read it:

    ray speed     R_ray(θ) = R_head (1 − e) / (1 − e cos θ)
                  speed along a straight line from the ignition, θ from the head
                  direction (used by the solver, Stage 8)
    normal speed  R_n(φ) = R_head / (1 + e) · (e cos φ + sqrt(1 − e² sin² φ))
                  speed of the front normal to itself, φ between the front normal and
                  the head direction (used for observed rates, Stage 6)

Both give R_head at the head and R_head (1 − e)/(1 + e) at the back. The normal form
is Catchpole et al. (1982) as used in BehavePlus; the ray form is BehavePlus's
"from ignition point" mode.

Length-to-breadth ratio: BehavePlus (firelab/behave, fireSize.cpp), effective wind
speed U in mi/h, capped at 8:
    LB = 0.936 e^{0.1147 U} + 0.461 e^{−0.0692 U} − 0.397        (LB = 1 when U = 0)
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

LB_MAX = 8.0
FT_MIN_PER_MPH = 88.0


@njit(cache=True)
def length_to_breadth(u_eff_mph: float) -> float:
    """BehavePlus surface fire length-to-breadth ratio from effective wind speed (mi/h)."""
    if u_eff_mph <= 1e-7:
        return 1.0
    lb = 0.936 * math.exp(0.1147 * u_eff_mph) + 0.461 * math.exp(-0.0692 * u_eff_mph) - 0.397
    return min(max(lb, 1.0), LB_MAX)


@njit(cache=True)
def eccentricity(lb: float) -> float:
    """e = sqrt(LB² − 1) / LB."""
    x = lb * lb - 1.0
    return math.sqrt(x) / lb if x > 0.0 else 0.0


@njit(cache=True)
def ray_speed(r_head: float, ecc: float, theta: float) -> float:
    """Spread rate along a ray from the ignition at angle ``theta`` (rad) from the head."""
    return r_head * (1.0 - ecc) / (1.0 - ecc * math.cos(theta))


@njit(cache=True)
def normal_speed(r_head: float, ecc: float, phi: float) -> float:
    """Spread rate of the front normal to itself, ``phi`` (rad) from the head direction."""
    s = math.sin(phi)
    return r_head / (1.0 + ecc) * (ecc * math.cos(phi) + math.sqrt(1.0 - ecc * ecc * s * s))


def ray_speed_np(r_head, ecc, theta) -> np.ndarray:
    """Array version of :func:`ray_speed`."""
    r_head, ecc, theta = np.asarray(r_head, float), np.asarray(ecc, float), np.asarray(theta, float)
    return r_head * (1.0 - ecc) / (1.0 - ecc * np.cos(theta))


def normal_speed_np(r_head, ecc, phi) -> np.ndarray:
    """Array version of :func:`normal_speed`."""
    r_head, ecc, phi = np.asarray(r_head, float), np.asarray(ecc, float), np.asarray(phi, float)
    return r_head / (1.0 + ecc) * (ecc * np.cos(phi) + np.sqrt(1.0 - (ecc * np.sin(phi)) ** 2))
