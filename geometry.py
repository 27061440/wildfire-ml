"""The spread ellipse, with the ignition at its rear focus. ``ecc`` is its eccentricity
(E = sqrt(1 − 1/LB²), from FBP's length-to-breadth ratio LB). Two equivalent forms:

    ray speed     R_ray(θ) = R_head (1 − e) / (1 − e cos θ)
                  along a straight line from the ignition, θ from the head direction (the solver)
    normal speed  R_n(φ) = R_head / (1 + e) · (e cos φ + sqrt(1 − e² sin² φ))
                  of the front normal to itself, φ from the head direction (observed rates)
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit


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
