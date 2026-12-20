

from __future__ import annotations

import math

import numpy as np
from numba import njit

from calibrate.features import Z_DIM
from calibrate.fit import LOG_HALF, LOG_MID, S_MIN, load_weights

KIND_CODE = {"none": 0, "global": 1, "fuel": 2, "mlp": 3}
_EMPTY2, _EMPTY1 = np.zeros((1, 1), np.float64), np.zeros(1, np.float64)


@njit(cache=True)
def _mlp2(x, W0, b0, W1, b1, W2, b2):
    """Two tanh layers and a linear output, as plain loops (no BLAS calls for one vector)."""
    h = W0.shape[1]
    h0 = np.empty(h)
    for j in range(h):
        acc = b0[j]
        for k in range(x.shape[0]):
            acc += x[k] * W0[k, j]
        h0[j] = math.tanh(acc)
    out = b2[0]
    for j in range(h):
        acc = b1[j]
        for k in range(h):
            acc += h0[k] * W1[k, j]
        out += math.tanh(acc) * W2[j, 0]
    return out


@njit(cache=True)
def log_alpha_nb(z, kind, c, W0, b0, W1, b1, W2, b2):
    """log α for one hour's z (``kind`` from KIND_CODE)."""
    if kind == 0:
        return 0.0
    if kind == 1:
        o = c[0]
    elif kind == 2:
        o = 0.0
        for k in range(c.shape[0]):
            o += z[k] * c[k]
    else:
        o = _mlp2(z, W0, b0, W1, b1, W2, b2)
    return LOG_MID + LOG_HALF * math.tanh(o)


@njit(cache=True)
def log_s_nb(zs, kind, W0, b0, W1, b1, W2, b2):
    """log s for one hour's z_sup (kind 0 = no suppression factor)."""
    if kind == 0:
        return 0.0
    o = _mlp2(zs, W0, b0, W1, b1, W2, b2)
    return math.log1p(-(1.0 - S_MIN) / (1.0 + math.exp(-o)))


def _arrays(p: dict, kind: str) -> tuple:
    f = lambda k, e: np.ascontiguousarray(p[k], np.float64) if k in p else e     # noqa: E731
    return (KIND_CODE[kind], f("c", _EMPTY1), f("W0", _EMPTY2), f("b0", _EMPTY1), f("W1", _EMPTY2), f("b1", _EMPTY1),
            f("W2", _EMPTY2), f("b2", _EMPTY1))


def load_corrections(path) -> tuple[tuple, tuple, dict]:
    """(α arrays, s arrays without c, meta) ready for the Numba calls above. A pooled α
    (meta "gate_input") still has its gate row: pass the α arrays through
    :func:`fold_gate_input` with the fire's gate before use (solver.mtt.with_corrections does)."""
    a, s, meta = load_weights(path)
    sa = _arrays(s, meta["s_kind"])
    return _arrays(a, meta["alpha_kind"]), (sa[0],) + sa[2:], meta


def fold_gate_input(A: tuple, meta: dict, gate: int) -> tuple:
    """α arrays for one fire. A pooled α(z, g) (version 6) takes the suppression gate g as
    its last input; g is constant over a fire, so its first-layer row is folded into the
    bias, b0 + g · W0[g], leaving an ordinary α(z) network the solver runs unchanged
    (exactly the same output). Other models are returned as they are."""
    if not meta.get("gate_input"):
        return A
    if gate not in (0, 1):
        raise ValueError("gate must be 0 (Monitor) or 1 (Modified / Full)")
    kind, c, W0, b0, W1, b1, W2, b2 = A
    if kind != KIND_CODE["mlp"]:
        raise ValueError("a gate input needs an mlp α")
    if W0.shape[0] != Z_DIM + 1:
        raise ValueError(f"pooled α has {W0.shape[0]} input rows; expected {Z_DIM + 1} (z and the gate, not folded)")
    W0f = np.ascontiguousarray(W0[:Z_DIM], np.float64)
    b0f = np.ascontiguousarray(b0 + float(gate) * W0[Z_DIM], np.float64)
    return (kind, c, W0f, b0f, W1, b1, W2, b2)
