

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import config

LOCAL_OFFSET_H = -8.0                 # Pacific standard time
DAILY_FEATURES = ["rh_min", "wind_max", "m1_min", "m10_mean", "precip_sum", "t_max"]
BURNING_PATH = config.OUT_DIR / "calibrate" / "burning.json"
DEFAULT_THRESHOLD = 0.5
EPS_MIN = 0.01                        # quiet-day multiplier ε lies in [EPS_MIN, 1]


def hour_days(time_start, n_hours: int) -> np.ndarray:
    """Local day index (0 = the local day holding the cube's first hour) of every cube hour."""
    t0 = pd.Timestamp(time_start)
    t0 = t0.tz_convert("UTC") if t0.tzinfo else t0.tz_localize("UTC")
    first = (t0.hour + t0.minute / 60.0 + LOCAL_OFFSET_H)                 # local clock hour of hour 0
    start_day = math.floor(first / 24.0)
    local = first + np.arange(n_hours, dtype=np.float64)
    return (np.floor(local / 24.0) - start_day).astype(np.int64)


def daily_weather(cube: np.ndarray, time_start, channels=None) -> pd.DataFrame:
    """Daily fire-wide weather (one row per local day, index = day index) from a
    (T, C, h, w) cube in data.weather.CUBE_CHANNELS order."""
    from data.weather import CUBE_CHANNELS
    ch = list(channels or CUBE_CHANNELS)
    c = lambda name: np.asarray(cube[:, ch.index(name)], np.float64)            # noqa: E731
    speed = np.hypot(c("u_ms"), c("v_ms")).mean(axis=(1, 2))
    hourly = pd.DataFrame({"rh": c("rh_pct").mean(axis=(1, 2)), "wind": speed, "m1": c("m1").mean(axis=(1, 2)),
                           "m10": c("m10").mean(axis=(1, 2)), "precip": c("precip_mm").mean(axis=(1, 2)),
                           "t": c("t2m_c").mean(axis=(1, 2))})
    hourly["day"] = hour_days(time_start, len(hourly))
    g = hourly.groupby("day")
    out = pd.DataFrame({"rh_min": g["rh"].min(), "wind_max": g["wind"].max(), "m1_min": g["m1"].min(),
                        "m10_mean": g["m10"].mean(), "precip_sum": g["precip"].sum(), "t_max": g["t"].max(),
                        "hours": g.size()})
    return out


def load_rule(path: Path = BURNING_PATH) -> dict | None:
    """The fitted rule (check_pauses.py), or None if there is none."""
    path = Path(path)
    if not path.exists():
        return None
    rule = json.loads(path.read_text(encoding="utf-8"))
    if rule.get("features") != DAILY_FEATURES:
        raise ValueError(f"{path} was fitted on features {rule.get('features')}, this code uses {DAILY_FEATURES}")
    return rule


def active_probability(daily: pd.DataFrame | np.ndarray, rule: dict) -> np.ndarray:
    """p(active) for each day (rows of ``daily`` in DAILY_FEATURES order or with those columns)."""
    x = np.asarray(daily[DAILY_FEATURES] if isinstance(daily, pd.DataFrame) else daily, np.float64)
    z = (x - np.asarray(rule["mean"])) / np.asarray(rule["sd"])
    eta = float(rule["intercept"]) + z @ np.asarray(rule["coef"], np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(eta, -50, 50)))


def active_days(daily, rule: dict, threshold: float | None = None) -> np.ndarray:
    th = rule.get("threshold", DEFAULT_THRESHOLD) if threshold is None else threshold
    return active_probability(daily, rule) >= th


def hour_multiplier(cube: np.ndarray, time_start, rule: dict, eps: float, threshold: float | None = None,
                    k: float = 1.0) -> np.ndarray:
    """Per cube hour: k on active days, k·ε on quiet days."""
    daily = daily_weather(cube, time_start)
    act = active_days(daily, rule, threshold)
    days = hour_days(time_start, cube.shape[0])
    return np.where(act[days], 1.0, float(eps)) * float(k)


def rule_hash(rule: dict | None) -> str:
    import hashlib
    if rule is None:
        return ""
    core = {k: rule[k] for k in ("features", "mean", "sd", "coef", "intercept")}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:16]


# ── fitting (used by check_pauses.py) ────────────────────────────────────────

def auc(score: np.ndarray, label: np.ndarray) -> float:
    """Area under the ROC curve (Mann–Whitney, ties counted half)."""
    s, y = np.asarray(score, float), np.asarray(label, bool)
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg):
        return float("nan")
    r = pd.Series(np.r_[pos, neg]).rank().to_numpy()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1e-2, iters: int = 50) -> tuple[np.ndarray, float]:
    """L2-penalised logistic regression by Newton steps on standardised x. Returns (coef, intercept)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    X = np.column_stack([np.ones(len(x)), x])
    w = np.zeros(X.shape[1])
    pen = np.r_[0.0, np.full(x.shape[1], l2)]
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -50, 50)))
        g = X.T @ (p - y) / len(y) + pen * w
        H = (X * (p * (1 - p))[:, None]).T @ X / len(y) + np.diag(pen + 1e-9)
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w[1:], float(w[0])


def make_rule(daily: pd.DataFrame, label: np.ndarray, l2: float = 1e-2) -> dict:
    """Fit the rule on daily rows (DAILY_FEATURES columns) with active / quiet labels."""
    x = daily[DAILY_FEATURES].to_numpy(float)
    mean, sd = x.mean(axis=0), x.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    coef, b = fit_logistic((x - mean) / sd, label, l2)
    return {"features": DAILY_FEATURES, "mean": mean.tolist(), "sd": sd.tolist(), "coef": coef.tolist(),
            "intercept": b, "threshold": DEFAULT_THRESHOLD}
