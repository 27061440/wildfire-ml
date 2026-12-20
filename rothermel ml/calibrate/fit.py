
from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from calibrate.features import FEATURE_NAMES, FEATURES_VERSION, N_FUEL, SUP_NAMES, CalibData

logger = logging.getLogger("calibrate.fit")

ALPHA_MIN, ALPHA_MAX = 0.2, 10.0
S_MIN = 0.05
HUBER_DELTA = 1.0
LOG_MID = 0.5 * (math.log(ALPHA_MIN) + math.log(ALPHA_MAX))
LOG_HALF = 0.5 * (math.log(ALPHA_MAX) - math.log(ALPHA_MIN))
O_AT_ONE = math.atanh(-LOG_MID / LOG_HALF)            # tanh output that gives α = 1
S_BIAS0 = -2.0                                       # sigmoid(−2) = 0.12 → s ≈ 0.89 at the start
from calibrate.burning import EPS_MIN                # quiet-day multiplier ε ∈ [EPS_MIN, 1]


def eps_of(params: dict) -> float:
    """Quiet-day multiplier ε from its parameter (ε = EPS_MIN + (1 − EPS_MIN)·sigmoid(e))."""
    return float(EPS_MIN + (1.0 - EPS_MIN) / (1.0 + math.exp(-float(np.asarray(params["e"]).ravel()[0]))))


def _gated(d: CalibData) -> bool:
    """True when the data carry a burning rule with at least one quiet hour."""
    return d.act is not None and bool((np.asarray(d.act) < 0.5).any())


@dataclass(frozen=True)
class FitConfig:
    kind: str = "mlp"            # alpha: none | global | fuel | mlp;  s: mlp
    hidden: int = 32
    wd: float = 1e-3
    lr: float = 3e-3
    max_steps: int = 4000
    eval_every: int = 50
    patience: int = 12           # evaluations without improvement before stopping
    seed: int = 0

    def label(self) -> str:
        return self.kind if self.kind in ("none", "global", "fuel") else f"{self.kind}_h{self.hidden}_wd{self.wd:g}"


ALPHA_GRID = [FitConfig("mlp", h, wd) for h in (16, 32) for wd in (1e-2, 1e-3, 1e-4)]
S_GRID = [FitConfig("mlp", h, wd) for h in (8, 16) for wd in (1e-2, 1e-3)]


def _jax():
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", False)
    return jax, jnp


def init_params(cfg: FitConfig, d_in: int, out_bias: float, seed: int | None = None) -> dict:
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    if cfg.kind == "none":
        return {}
    if cfg.kind == "global":
        return {"c": np.array([out_bias], np.float32)}
    if cfg.kind == "fuel":
        return {"c": np.full(N_FUEL, out_bias, np.float32)}
    h = cfg.hidden
    glorot = lambda a, b: rng.normal(0, math.sqrt(2.0 / (a + b)), (a, b)).astype(np.float32)   # noqa: E731
    return {"W0": glorot(d_in, h), "b0": np.zeros(h, np.float32), "W1": glorot(h, h), "b1": np.zeros(h, np.float32),
            "W2": glorot(h, 1) * 0.1, "b2": np.array([out_bias], np.float32)}


def _mlp(params, x, jnp):
    a = jnp.tanh(x @ params["W0"] + params["b0"])
    a = jnp.tanh(a @ params["W1"] + params["b1"])
    return (a @ params["W2"])[:, 0] + params["b2"][0]


def log_alpha_fn(kind: str):
    _, jnp = _jax()

    def f(params, z):
        if kind == "none":
            return jnp.zeros(z.shape[0], jnp.float32)
        if kind == "global":
            o = jnp.broadcast_to(params["c"][0], (z.shape[0],))
        elif kind == "fuel":
            o = z[:, :N_FUEL] @ params["c"]
        else:
            o = _mlp(params, z, jnp)
        return LOG_MID + LOG_HALF * jnp.tanh(o)
    return f


def log_s_fn(kind: str):
    import jax
    _, jnp = _jax()

    def f(params, zsup):
        if kind == "none":
            return jnp.zeros(zsup.shape[0], jnp.float32)
        return jnp.log1p(-(1.0 - S_MIN) * jax.nn.sigmoid(_mlp(params, zsup, jnp)))
    return f


def _penalty(params, jnp):
    return sum(jnp.sum(v * v) for k, v in params.items() if k.startswith("W"))



def _device_batch(d: CalibData, fixed_log: np.ndarray | None = None) -> dict:
    """Arrays for one data set; ``fixed_log`` is a frozen per-hour log-multiplier (α when fitting s)."""
    _, jnp = _jax()
    return {"seg": jnp.asarray(d.seg, jnp.int32), "rn": jnp.asarray(d.rn, jnp.float32),
            "z": jnp.asarray(d.z), "zsup": jnp.asarray(d.zsup),
            "y": jnp.asarray(d.rows["y"].to_numpy(np.float32)), "w": jnp.asarray(d.fire_weights.astype(np.float32)),
            "den": jnp.asarray(np.bincount(d.seg, weights=d.rn, minlength=len(d.rows)).astype(np.float32)),
            "fixed": jnp.asarray(np.zeros(len(d.rn), np.float32) if fixed_log is None else fixed_log, jnp.float32),
            "act": jnp.asarray(np.ones(len(d.rn), np.float32) if d.act is None else d.act, jnp.float32)}


def make_predict(target: str, kind: str, gated: bool = False):
    import jax
    _, jnp = _jax()
    la, ls = log_alpha_fn(kind), log_s_fn(kind)

    def predict(params, b):
        m = la(params, b["z"]) if target == "alpha" else ls(params, b["zsup"])
        if gated:
            log_eps = jnp.log(EPS_MIN + (1.0 - EPS_MIN) * jax.nn.sigmoid(params["e"][0]))
            m = m + (1.0 - b["act"]) * log_eps
        num = jax.ops.segment_sum(b["rn"] * jnp.exp(m + b["fixed"]), b["seg"], num_segments=b["den"].shape[0])
        return jnp.log(num) - jnp.log(b["den"])
    return predict


def _huber(r, jnp):
    a = jnp.abs(r)
    return jnp.where(a <= HUBER_DELTA, 0.5 * r * r, HUBER_DELTA * (a - 0.5 * HUBER_DELTA))


def make_loss(target: str, kind: str, wd: float, gated: bool = False):
    _, jnp = _jax()
    predict = make_predict(target, kind, gated)

    def data_loss(params, b):
        return jnp.sum(b["w"] * _huber(b["y"] - predict(params, b), jnp)) / jnp.sum(b["w"])

    def loss(params, b):
        return data_loss(params, b) + wd * _penalty(params, jnp)
    return loss, data_loss, predict


# ═══════════════════════════════════════════════════════════════════════════════
#  Fitting
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Fitted:
    target: str                  # alpha | s
    cfg: FitConfig
    params: dict
    best_step: int
    train_loss: float
    val_loss: float | None = None
    history: list = field(default_factory=list)

    def log_multiplier(self, d_or_z, zsup=None) -> np.ndarray:
        """Per-hour log α (target alpha, from z) or log s (target s, from z_sup)."""
        _, jnp = _jax()
        x = d_or_z if not isinstance(d_or_z, CalibData) else (d_or_z.z if self.target == "alpha" else d_or_z.zsup)
        f = log_alpha_fn(self.cfg.kind) if self.target == "alpha" else log_s_fn(self.cfg.kind)
        return np.asarray(f({k: jnp.asarray(v) for k, v in self.params.items()}, jnp.asarray(x)))

    @property
    def gated(self) -> bool:
        return "e" in self.params

    def log_gate(self, d: CalibData) -> np.ndarray:
        """Per-hour log of the quiet-day multiplier (0 on active days, or with no rule)."""
        if not self.gated or d.act is None:
            return np.zeros(len(d.rn), np.float32)
        return ((1.0 - np.asarray(d.act, np.float64)) * math.log(eps_of(self.params))).astype(np.float32)


def fit(train: CalibData, cfg: FitConfig, target: str = "alpha", val: CalibData | None = None,
        frozen_alpha: Fitted | None = None, steps: int | None = None) -> Fitted:
    """Fit α (on Monitor rows) or s (on suppressed rows, α frozen). With ``val`` it stops
    early on the held-out loss; with ``steps`` it runs exactly that many steps."""
    import jax
    import optax
    _, jnp = _jax()
    if target == "s" and frozen_alpha is None:
        raise ValueError("fitting s needs the frozen α model")
    if cfg.kind == "none":
        b = _device_batch(train)
        _, dl, _ = make_loss(target, "none", 0.0)
        return Fitted(target, cfg, {}, 0, float(dl({}, b)))
    fix = (lambda d: frozen_alpha.log_multiplier(d) + frozen_alpha.log_gate(d)) if target == "s" \
        else (lambda d: None)                                                                  # noqa: E731
    bt = _device_batch(train, fix(train))
    bv = _device_batch(val, fix(val)) if val is not None else None
    d_in = train.z.shape[1] if target == "alpha" else train.zsup.shape[1]   # α: Z_DIM, or Z_DIM + 1 pooled
    gated = target == "alpha" and _gated(train)
    p0 = init_params(cfg, d_in, O_AT_ONE if target == "alpha" else S_BIAS0)
    if gated:
        p0["e"] = np.zeros(1, np.float32)                                   # ε ≈ 0.5 at the start
    params = {k: jnp.asarray(v) for k, v in p0.items()}
    loss, data_loss, _ = make_loss(target, cfg.kind, cfg.wd, gated)
    opt = optax.adam(cfg.lr)
    state = opt.init(params)

    @jax.jit
    def run(params, state, b):
        def body(_, carry):
            p, s = carry
            g = jax.grad(loss)(p, b)
            u, s = opt.update(g, s, p)
            return optax.apply_updates(p, u), s
        return jax.lax.fori_loop(0, cfg.eval_every, body, (params, state))

    dl_train, dl_val = jax.jit(data_loss), jax.jit(data_loss)
    n_steps = steps if steps is not None else cfg.max_steps
    best, best_step, best_params, bad, hist = np.inf, 0, params, 0, []
    for k in range(1, n_steps // cfg.eval_every + 1):
        params, state = run(params, state, bt)
        tr = float(dl_train(params, bt))
        va = float(dl_val(params, bv)) if bv is not None else None
        hist.append((k * cfg.eval_every, tr, va))
        if bv is not None and steps is None:
            if va < best - 1e-6:
                best, best_step, best_params, bad = va, k * cfg.eval_every, params, 0
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
    if bv is None or steps is not None:
        best_params, best_step = params, n_steps
        best = float(dl_val(params, bv)) if bv is not None else None
    np_params = {k: np.asarray(v) for k, v in best_params.items()}
    return Fitted(target, cfg, np_params, best_step, float(dl_train(best_params, bt)), best, hist)


def score(d: CalibData, alpha: Fitted | None, s: Fitted | None = None) -> pd.DataFrame:
    """Per-row prediction and residual for a set of rows (α and/or s applied)."""
    la = alpha.log_multiplier(d) + alpha.log_gate(d) if alpha is not None and alpha.cfg.kind != "none" \
        else np.zeros(len(d.rn))
    ls = s.log_multiplier(d) if s is not None else np.zeros(len(d.rn))
    num = np.bincount(d.seg, weights=d.rn * np.exp(la + ls), minlength=len(d.rows))
    den = np.bincount(d.seg, weights=d.rn, minlength=len(d.rows))
    out = d.rows[["fire_id", "year", "response", "gate", "fbp", "y"]].copy()
    out["yhat"] = np.log(num) - np.log(den)
    out["resid"] = out["y"] - out["yhat"]
    out["w"] = d.fire_weights
    r = out["resid"].abs()
    out["huber"] = np.where(r <= HUBER_DELTA, 0.5 * r ** 2, HUBER_DELTA * (r - 0.5 * HUBER_DELTA))
    return out


def summarise_scores(sc: pd.DataFrame) -> dict:
    """Fire-weighted mean Huber loss, fire-weighted median |residual| (×-error), share within 2×."""
    w = sc["w"].to_numpy(float)
    a = sc["resid"].abs().to_numpy(float)
    o = np.argsort(a)
    cw = np.cumsum(w[o])
    med = float(a[o][np.searchsorted(cw, cw[-1] / 2)]) if len(a) else np.nan
    return {"rows": len(sc), "fires": sc["fire_id"].nunique(), "loss": float(np.sum(w * sc["huber"]) / np.sum(w)),
            "median_factor": float(np.exp(med)), "within_2x": float(np.sum(w * (a <= math.log(2))) / np.sum(w)),
            "bias": float(np.sum(w * sc["resid"]) / np.sum(w))}


# ═══════════════════════════════════════════════════════════════════════════════
#  Cross-validation, model choice, bootstrap
# ═══════════════════════════════════════════════════════════════════════════════

def fire_folds(d: CalibData, k: int = 5, seed: int = 0) -> list[np.ndarray]:
    """Row masks of k held-out folds, grouped by fire."""
    fires = np.array(sorted(d.rows["fire_id"].unique()))
    np.random.default_rng(seed).shuffle(fires)
    groups = np.array_split(fires, min(k, len(fires)))
    return [d.rows["fire_id"].isin(g).to_numpy() for g in groups]


def cross_validate(d: CalibData, grid: list[FitConfig], target: str = "alpha", k: int = 5,
                   frozen_alpha: Fitted | None = None) -> pd.DataFrame:
    """Held-out loss of every setting on every fold (early stopping on the held-out fold)."""
    out = []
    for f, m in enumerate(fire_folds(d, k)):
        tr, va = d.subset(~m), d.subset(m)
        for cfg in grid:
            r = fit(tr, cfg, target, val=va, frozen_alpha=frozen_alpha)
            out.append({"config": cfg.label(), "fold": f, "val_loss": r.val_loss, "best_step": r.best_step,
                        "hidden": cfg.hidden, "wd": cfg.wd, "kind": cfg.kind})
            logger.info("CV %s fold %d: val %.4f at step %d", cfg.label(), f, r.val_loss, r.best_step)
    return pd.DataFrame(out)


def one_se_choice(cv: pd.DataFrame, grid: list[FitConfig]) -> tuple[FitConfig, int, pd.DataFrame]:
    """Simplest setting within one standard error of the best mean CV loss; and its steps."""
    s = cv.groupby("config").agg(mean=("val_loss", "mean"), se=("val_loss", lambda v: v.std(ddof=1) / math.sqrt(len(v))),
                                 steps=("best_step", "median"))
    best = s["mean"].idxmin()
    ok = s.index[s["mean"] <= s.loc[best, "mean"] + s.loc[best, "se"]]
    by_label = {c.label(): c for c in grid}
    simplest = sorted(ok, key=lambda lab: (by_label[lab].hidden, -by_label[lab].wd))[0]
    s["chosen"] = s.index == simplest
    s["best"] = s.index == best
    return by_label[simplest], int(max(s.loc[simplest, "steps"], by_label[simplest].eval_every)), s.reset_index()


def bootstrap(d: CalibData, cfg: FitConfig, steps: int, n: int = 20, target: str = "alpha",
              frozen_alpha: Fitted | None = None, seed: int = 1) -> list[Fitted]:
    """Refits on fires resampled with replacement (a fire drawn twice counts twice)."""
    rng = np.random.default_rng(seed)
    fires = np.array(sorted(d.rows["fire_id"].unique()))
    out = []
    for b in range(n):
        draw = rng.choice(fires, len(fires), replace=True)
        mult = pd.Series(draw).value_counts()
        sub = _reweight_fires(d.subset(d.rows["fire_id"].isin(mult.index).to_numpy()), mult)
        out.append(fit(sub, replace(cfg, seed=cfg.seed + b + 1), target, frozen_alpha=frozen_alpha, steps=steps))
        logger.info("bootstrap %d/%d done", b + 1, n)
    return out


def _reweight_fires(d: CalibData, mult: pd.Series) -> CalibData:
    """Make a fire drawn k times count k times (fire_weights would otherwise give each fire 1)."""
    class _D(CalibData):
        @property
        def fire_weights(self):                                         # noqa: D401
            base = CalibData.fire_weights.fget(self)
            return base * self.rows["fire_id"].map(mult).to_numpy(float)
    import dataclasses
    return _D(**{f.name: getattr(d, f.name) for f in dataclasses.fields(CalibData)})


# ═══════════════════════════════════════════════════════════════════════════════
#  Export for the solver
# ═══════════════════════════════════════════════════════════════════════════════

def _content_hash(meta: dict, arrays: dict) -> str:
    h = hashlib.sha256(json.dumps({k: v for k, v in meta.items() if k != "sha256"}, sort_keys=True,
                                  default=str).encode())
    for k in sorted(arrays):
        h.update(k.encode()), h.update(np.ascontiguousarray(arrays[k], np.float32).tobytes())
    return h.hexdigest()


def export_weights(alpha: Fitted, s: Fitted | None, path: str | Path, extra: dict | None = None,
                   rule: dict | None = None) -> Path:
    """α and s as plain NumPy arrays (+ metadata and a content hash) for the solver. A gated
    α (fitted with a burning rule) needs ``rule``; the rule and ε go into the metadata, so
    the solver marks the same days quiet."""
    from calibrate.burning import rule_hash
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"alpha_{k}": v for k, v in alpha.params.items()}
    if s is not None:
        arrays.update({f"s_{k}": v for k, v in s.params.items()})
    burning = None
    if alpha.gated:
        if rule is None:
            raise ValueError("α was fitted with a burning rule: pass the rule to export_weights")
        burning = {"rule": {k: rule[k] for k in ("features", "mean", "sd", "coef", "intercept", "threshold")},
                   "eps": eps_of(alpha.params), "rule_hash": rule_hash(rule)}
    meta = {"features_version": FEATURES_VERSION, "feature_names": FEATURE_NAMES, "sup_names": SUP_NAMES,
            "alpha_kind": alpha.cfg.kind, "alpha_cfg": asdict(alpha.cfg), "alpha_steps": alpha.best_step,
            "s_kind": s.cfg.kind if s is not None else "none", "s_cfg": asdict(s.cfg) if s is not None else None,
            "s_steps": s.best_step if s is not None else 0,
            "alpha_min": ALPHA_MIN, "alpha_max": ALPHA_MAX, "s_min": S_MIN, "burning": burning,
            "fire_scale": None, **(extra or {})}
    meta["sha256"] = _content_hash(meta, arrays)
    np.savez(path, **arrays, meta=np.array(json.dumps(meta, default=str)))
    return path


def update_meta(path: str | Path, **fields) -> dict:
    """Change metadata fields of an exported file (e.g. fire_scale), arrays untouched; the
    content hash is recomputed."""
    path = Path(path)
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files if k != "meta"}
        meta = json.loads(str(z["meta"]))
    meta.update(fields)
    meta["sha256"] = _content_hash(meta, arrays)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays, meta=np.array(json.dumps(meta, default=str)))
    tmp.replace(path)
    return meta


def load_weights(path: str | Path) -> tuple[dict, dict, dict]:
    """(alpha params, s params, meta) from an exported file."""
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        a = {k[6:]: z[k] for k in z.files if k.startswith("alpha_")}
        s = {k[2:]: z[k] for k in z.files if k.startswith("s_")}
    if meta["features_version"] != FEATURES_VERSION:
        raise ValueError(f"{path} was fitted with features version {meta['features_version']}, "
                         f"this code builds version {FEATURES_VERSION}")
    return a, s, meta


def numpy_log_alpha(params: dict, kind: str, z: np.ndarray) -> np.ndarray:
    """Plain NumPy forward pass (reference for the Numba version in calibrate/forward.py)."""
    z = np.asarray(z, np.float32)
    if kind == "none":
        return np.zeros(len(z), np.float32)
    if kind == "global":
        o = np.full(len(z), params["c"][0])
    elif kind == "fuel":
        o = z[:, :N_FUEL] @ params["c"]
    else:
        a = np.tanh(np.tanh(z @ params["W0"] + params["b0"]) @ params["W1"] + params["b1"])
        o = (a @ params["W2"])[:, 0] + params["b2"][0]
    return (LOG_MID + LOG_HALF * np.tanh(o)).astype(np.float32)


def numpy_log_s(params: dict, kind: str, zsup: np.ndarray) -> np.ndarray:
    zsup = np.asarray(zsup, np.float32)
    if kind == "none" or not params:
        return np.zeros(len(zsup), np.float32)
    a = np.tanh(np.tanh(zsup @ params["W0"] + params["b0"]) @ params["W1"] + params["b1"])
    o = (a @ params["W2"])[:, 0] + params["b2"][0]
    return np.log1p(-(1.0 - S_MIN) / (1.0 + np.exp(-o))).astype(np.float32)
