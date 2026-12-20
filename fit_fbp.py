"""
fit_fbp.py – an example model that builds on FBP (JAX / Optax).

Learns a correction α that multiplies the FBP spread rate, from the observed satellite
(FIRMS) spread rates in additional data/training tables/:

    corrected rate = α(conditions) · FBP rate

Four versions are fitted, each a step up from the one before:
    1 plain FBP        α = 1
    2 one α            the same factor everywhere
    3 α by fuel type   one factor per BC fuel type
    4 α network        a small neural network of local conditions (2 hidden tanh layers)

An observed rate averages many hours, so α is applied hour by hour and then averaged, the
way a spread solver would use it (rn = FBP front-normal rate of each hour):

    predicted y = log( Σ α·rn / Σ rn ),     observed y = log( observed rate / mean rn )

Settings are chosen by cross-validation on 2022–23, with whole fires held out. 2024 is only
scored, never fitted. 2025 is refused by the table loader (the one-time final test).

Before this, in the main folder:  python run_fbp.py fwi   then   python run_fbp.py table

    python fit_fbp.py fit --quick       try-out: 3 folds, small grid, 200 rows per fire
    python fit_fbp.py fit               the full fit; if interrupted, run it again to resume
    python fit_fbp.py score             score the saved models again (no fitting)

Output, in results/ beside this file (a quick run goes to results/quick/):
    models/global.npz, fuel.npz, network.npz    fitted models (load_model, predict_alpha)
    scores.csv           error of every version, 2022–23 and 2024, by response type
    scores_by_fuel.csv   the same on 2024, by fuel type
    cv.csv, choice.json  cross-validation results and the setting chosen
    fit_check.png        predicted against observed, and what α learned
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                        # the fbp package is in the folder above

from fbp.cells import FBP_COLUMNS                            # noqa: E402
from fbp.equations import FUEL_CODE                          # noqa: E402
from fbp.grid import FBP_CODES                               # noqa: E402
from fbp.tables import RAW_COLUMNS, load_tables              # noqa: E402

logger = logging.getLogger("fit_fbp")

TRAIN_YEARS, TUNE_YEARS = (2022, 2023), (2024,)
OUT = HERE / "results"

# α is kept in [1/50, 50], centred on 1. It has to be this wide: on 2023_VA1381,
# 30 % of observed rates are below 0.2 × FBP and 10 % are above 10 × FBP.
ALPHA_LIMIT = 50.0
LOG_LIMIT = math.log(ALPHA_LIMIT)
HUBER = 1.0                                     # log units: larger misses count linearly, not squared


# ═══════════════════════════════════════════════════════════════════════════════
#  Inputs: only what a solver knows at a cell and hour, never an observation
# ═══════════════════════════════════════════════════════════════════════════════

FUELS = [c for c in FBP_CODES if c not in ("N", "W")]                   # the burnable BC fuel types
N_FUEL = len(FUELS)
BASE_NAMES = [f"fuel={c}" for c in FUELS] + ["crown_closure", "canopy_height", "hansen_cover", "pct_conifer", "tan_slope",
                                             "wind10", "m1", "m10", "mlive_woody", "hour_sin", "hour_cos"]
FBP_NAMES = ["ffmc", "bui", "dc", "isi", "log_fbp_head", "crown_fraction", "green_season", "temperature", "rh"]
INPUT_NAMES = BASE_NAMES + ["gate"] + FBP_NAMES                         # gate: 0 Monitor, 1 Modified / Full
INPUT_SETS = {"local": len(BASE_NAMES) + 1, "local+fbp": len(INPUT_NAMES)}     # each set = the first n inputs
_GREEN = [FUEL_CODE["D2"], FUEL_CODE["M2"], FUEL_CODE["O1B"]]


def build_inputs(raw: np.ndarray, fbp: np.ndarray, gate) -> np.ndarray:
    """(n, len(INPUT_NAMES)) network inputs from tables.RAW_COLUMNS values, FBP_COLUMNS
    values and the fire's gate (one number, or one per hour). Fixed scales: nothing is
    estimated from the data, so a new fire is treated exactly like a training fire."""
    raw, fbp = np.atleast_2d(raw), np.atleast_2d(fbp)
    c = lambda name: np.nan_to_num(fbp[:, FBP_COLUMNS.index(name)].astype(np.float64))      # noqa: E731
    q = lambda name, scale, top: np.clip(np.nan_to_num(                                     # noqa: E731
        raw[:, RAW_COLUMNS.index(name)].astype(np.float64)) / scale, 0, top)
    fuel = raw[:, RAW_COLUMNS.index("fuel_id")].astype(int)
    hour = 2 * np.pi * raw[:, RAW_COLUMNS.index("solar_hour")].astype(np.float64) / 24
    base = [fuel == FBP_CODES.index(f) for f in FUELS] + [
        q("crown_closure_pct", 100, 2), q("canopy_height_m", 30, 2), q("hansen_cover_pct", 100, 2),
        q("pct_conifer", 100, 2), np.minimum(np.tan(q("slope_rad", 1, 1.4)), 2), q("wind10_ms", 10, 4), q("m1", 0.1, 4),
        q("m10", 0.1, 4), q("mlive_woody", 1, 4), np.sin(hour), np.cos(hour)]
    extra = [np.clip(c("ffmc_h"), 0, 101) / 50 - 1, np.clip(c("bui"), 0, 300) / 100, np.clip(c("dc"), 0, 1200) / 500,
             np.clip(c("isi"), 0, 80) / 20, np.log1p(np.clip(c("ros_head_m_h"), 0, 2e4)) / 5, np.clip(c("cfb"), 0, 1),
             np.isin(c("fbp_type").astype(int), _GREEN), np.clip(c("t2m_c"), -30, 50) / 30,
             np.clip(c("rh_pct"), 0, 100) / 100]
    g = np.broadcast_to(np.asarray(gate, np.float64), (len(raw),))
    return np.column_stack(base + [g] + extra).astype(np.float32)


@dataclass
class Data:
    rows: pd.DataFrame      # one per observed rate
    seg: np.ndarray         # hour → row
    rn: np.ndarray          # FBP front-normal rate of each hour, m/h
    x: np.ndarray           # inputs of each hour

    def subset(self, mask) -> "Data":
        mask = np.asarray(mask, bool)
        h = mask[self.seg]
        return Data(self.rows[mask].reset_index(drop=True), (np.cumsum(mask) - 1)[self.seg[h]], self.rn[h], self.x[h])

    @property
    def weights(self) -> np.ndarray:
        """Quality weight, scaled so that every fire counts the same whatever its size."""
        w = self.rows["weight"].to_numpy(float)
        return w / self.rows.groupby("fire_id")["weight"].transform("sum").to_numpy(float)

    @property
    def n_fires(self) -> int:
        return self.rows["fire_id"].nunique()


def prepare(d) -> Data:
    """tables.TrainingData → Data. Hours without FBP spread add nothing to either sum: dropped."""
    k = d.rn > 0
    gate = d.rows["gate"].to_numpy(np.float32)[d.seg[k]]
    return Data(d.rows, d.seg[k].astype(np.int64), d.rn[k].astype(np.float32), build_inputs(d.raw[k], d.fbp[k], gate))


def cap_rows(d: Data, max_rows: int, seed: int = 0) -> Data:
    """At most ``max_rows`` random rows per fire, to keep the fit fast. Fires already count
    equally, so this mostly thins neighbouring triangles of the few giant fires."""
    if not max_rows:
        return d
    order = pd.Series(np.random.default_rng(seed).random(len(d.rows)))
    return d.subset((order.groupby(d.rows["fire_id"].to_numpy()).rank(method="first") <= max_rows).to_numpy())


# ═══════════════════════════════════════════════════════════════════════════════
#  Model and fit
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class Config:
    kind: str = "network"       # none | global | fuel | network
    inputs: str = "local+fbp"
    hidden: int = 16
    wd: float = 1e-3            # penalty on the network's weights
    lr: float = 3e-3
    max_steps: int = 3000
    eval_every: int = 50
    patience: int = 8           # checks without improvement before stopping
    seed: int = 0

    @property
    def label(self) -> str:
        return f"{self.inputs}_h{self.hidden}_wd{self.wd:g}" if self.kind == "network" else self.kind


BASELINES = [Config("global", wd=0.0, lr=2e-2), Config("fuel", wd=0.0, lr=2e-2)]
GRID = [Config(inputs=i, hidden=h, wd=w) for i in INPUT_SETS for h, w in ((16, 1e-2), (16, 1e-3), (32, 1e-3))]
QUICK_GRID = [Config(inputs=i, hidden=16, wd=1e-3, max_steps=1000) for i in INPUT_SETS]


def init_params(cfg: Config) -> dict:
    """Every kind starts at α = 1 (or very close, for the network)."""
    if cfg.kind == "none":
        return {}
    if cfg.kind in ("global", "fuel"):
        return {"c": np.zeros(1 if cfg.kind == "global" else N_FUEL, np.float32)}
    rng = np.random.default_rng(cfg.seed)
    n, h = INPUT_SETS[cfg.inputs], cfg.hidden
    w = lambda a, b: (rng.normal(size=(a, b)) * math.sqrt(2 / (a + b))).astype(np.float32)      # noqa: E731
    return {"W0": w(n, h), "b0": np.zeros(h, np.float32), "W1": w(h, h), "b1": np.zeros(h, np.float32),
            "W2": 0.1 * w(h, 1), "b2": np.zeros(1, np.float32)}


def log_alpha(p: dict, kind: str, x, xp=np):
    """log α of each hour; ``xp`` is numpy or jax.numpy, so fit and prediction share one formula."""
    if kind == "none":
        return xp.zeros(x.shape[0])
    if kind == "global":
        o = xp.broadcast_to(p["c"][0], (x.shape[0],))
    elif kind == "fuel":
        o = x[:, :N_FUEL] @ p["c"]
    else:
        a = xp.tanh(x[:, : p["W0"].shape[0]] @ p["W0"] + p["b0"])
        o = (xp.tanh(a @ p["W1"] + p["b1"]) @ p["W2"])[:, 0] + p["b2"][0]
    return LOG_LIMIT * xp.tanh(o)


def _huber(r, xp=np):
    a = xp.abs(r)
    return xp.where(a <= HUBER, 0.5 * a * a, HUBER * (a - 0.5 * HUBER))


@lru_cache(maxsize=None)
def _compiled(kind: str, lr: float, n: int):
    """(run n Adam steps, data loss, optimiser), compiled once per kind and data shape."""
    import jax
    import jax.numpy as jnp
    import optax
    opt = optax.adam(lr)

    def data_loss(p, b):
        num = jax.ops.segment_sum(b["share"] * jnp.exp(log_alpha(p, kind, b["x"], jnp)), b["seg"], b["y"].shape[0])
        return jnp.sum(b["w"] * _huber(b["y"] - jnp.log(num), jnp))

    def loss(p, b, wd):
        return data_loss(p, b) + wd * sum(jnp.sum(v * v) for k, v in p.items() if k.startswith("W"))

    @jax.jit
    def run(p, s, b, wd):
        def step(_, ps):
            u, s2 = opt.update(jax.grad(loss)(ps[0], b, wd), ps[1], ps[0])
            return optax.apply_updates(ps[0], u), s2
        return jax.lax.fori_loop(0, n, step, (p, s))
    return run, jax.jit(data_loss), opt


def _batch(d: Data) -> dict:
    import jax.numpy as jnp
    den = np.bincount(d.seg, weights=d.rn, minlength=len(d.rows))
    w = d.weights
    return {"x": jnp.asarray(d.x), "seg": jnp.asarray(d.seg, jnp.int32),
            "share": jnp.asarray((d.rn / den[d.seg]).astype(np.float32)),       # each hour's share of Σ rn
            "y": jnp.asarray(d.rows["y"].to_numpy(np.float32)), "w": jnp.asarray((w / w.sum()).astype(np.float32))}


@dataclass
class Model:
    cfg: Config
    params: dict
    steps: int = 0
    val_loss: float = float("nan")

    def alpha(self, x: np.ndarray) -> np.ndarray:
        """α of each hour from its inputs (build_inputs), in chunks to limit memory."""
        out = [np.exp(log_alpha(self.params, self.cfg.kind, x[i:i + 500_000])) for i in range(0, len(x), 500_000)]
        return np.concatenate(out) if out else np.zeros(0)


def fit(train: Data, cfg: Config, val: Data | None = None, steps: int | None = None) -> Model:
    """With ``val``: stop when the held-out loss stops improving and keep the best parameters.
    With ``steps``: run that many steps."""
    if cfg.kind == "none":
        return Model(cfg, {})
    if (val is None) == (steps is None):
        raise ValueError("give either held-out data or a number of steps")
    run, data_loss, opt = _compiled(cfg.kind, cfg.lr, cfg.eval_every)
    p, b = init_params(cfg), _batch(train)
    s = opt.init(p)
    if steps is not None:
        for _ in range(max(1, round(steps / cfg.eval_every))):
            p, s = run(p, s, b, cfg.wd)
        best = Model(cfg, {k: np.asarray(v) for k, v in p.items()}, steps)
    else:
        bv, best, bad = _batch(val), Model(cfg, p, 0, np.inf), 0
        for i in range(1, cfg.max_steps // cfg.eval_every + 1):
            p, s = run(p, s, b, cfg.wd)
            v = float(data_loss(p, bv))
            if v < best.val_loss - 1e-5:
                best, bad = Model(cfg, {k: np.asarray(a) for k, a in p.items()}, i * cfg.eval_every, v), 0
            else:
                bad += 1
                if bad >= cfg.patience or not math.isfinite(v):
                    break
    if not all(np.isfinite(v).all() for v in best.params.values()) or best.steps == 0:
        raise RuntimeError(f"{cfg.label}: the fit did not converge")
    return best


# ═══════════════════════════════════════════════════════════════════════════════
#  Choosing the setting
# ═══════════════════════════════════════════════════════════════════════════════

def fire_folds(d: Data, k: int, seed: int = 0) -> list[np.ndarray]:
    """k held-out row masks; a fire is never in both parts."""
    fires = np.array(sorted(d.rows["fire_id"].unique()))
    np.random.default_rng(seed).shuffle(fires)
    return [d.rows["fire_id"].isin(g).to_numpy() for g in np.array_split(fires, min(k, len(fires)))]


def _signature(d: Data, k: int) -> str:
    """Changes when the rows, inputs or folds change, so old cross-validation isn't reused."""
    h = hashlib.sha256(f"{k}|{INPUT_NAMES}|{ALPHA_LIMIT}|{HUBER}".encode())
    for a in (pd.util.hash_pandas_object(d.rows[["fire_id", "y", "weight"]], index=False).to_numpy(), d.seg, d.rn, d.x):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def cross_validate(d: Data, grid: list[Config], k: int, path: Path | None = None) -> pd.DataFrame:
    """Held-out loss of every setting on every fold. Saved to ``path`` after each fit; results
    already there for the same data and settings are reused (this is what makes `fit` resumable)."""
    sig, done = _signature(d, k), []
    if path is not None and path.exists():
        old = pd.read_csv(path, dtype={"data": str})
        done = old[(old["data"] == sig) & old["settings"].isin([str(c) for c in grid])].to_dict("records")
        if done:
            print(f"Reusing {len(done)} finished cross-validation fits from {path}")
    have = {(r["settings"], r["fold"]) for r in done}
    n, total, t0, new = len(have), len(grid) * min(k, d.n_fires), time.time(), 0
    for f, m in enumerate(fire_folds(d, k)):
        todo = [c for c in grid if (str(c), f) not in have]
        if not todo:
            continue
        tr, va = d.subset(~m), d.subset(m)
        for c in todo:
            r = fit(tr, c, val=va)
            done.append({"config": c.label, "fold": f, "val_loss": r.val_loss, "steps": r.steps, "data": sig,
                         "settings": str(c)})
            n, new = n + 1, new + 1
            if path is not None:
                pd.DataFrame(done).to_csv(path, index=False)
            left = (time.time() - t0) / new * (total - n) / 60
            print(f"  [{n}/{total}] fold {f + 1} {c.label}: held-out loss {r.val_loss:.4f} at step {r.steps}"
                  f"  (about {left:.0f} min left)", flush=True)
    return pd.DataFrame(done)


def choose(cv: pd.DataFrame, grid: list[Config]) -> tuple[Config, pd.DataFrame]:
    """The simplest network within one standard error of the best held-out loss (fewer inputs,
    then fewer units, then a stronger penalty count as simpler)."""
    t = cv.groupby("config").agg(loss=("val_loss", "mean"), se=("val_loss", "sem"), steps=("steps", "median"))
    nets = t.loc[[c.label for c in grid if c.kind == "network"]]
    best = nets["loss"].idxmin()
    ok = set(nets.index[nets["loss"] <= nets.loc[best, "loss"] + np.nan_to_num(nets.loc[best, "se"])])
    pick = min((c for c in grid if c.label in ok), key=lambda c: (INPUT_SETS[c.inputs], c.hidden, -c.wd))
    t["best"], t["chosen"] = t.index == best, t.index == pick.label
    return pick, t.reset_index()


# ═══════════════════════════════════════════════════════════════════════════════
#  Scores
# ═══════════════════════════════════════════════════════════════════════════════

def predict(d: Data, m: Model) -> np.ndarray:
    """Predicted y = log(corrected ÷ plain FBP rate) of each row."""
    den = np.bincount(d.seg, weights=d.rn, minlength=len(d.rows))
    return np.log(np.bincount(d.seg, weights=d.rn * m.alpha(d.x), minlength=len(d.rows)) / den)


def summarise(resid: np.ndarray, w: np.ndarray) -> dict:
    """loss; typical_error (2 = half the weight is within a factor 2); share within 2× and 3×;
    bias = typical observed ÷ predicted (above 1: predicted too slow)."""
    a, o = np.abs(resid), np.argsort(np.abs(resid))
    cw, wt = np.cumsum(w[o]), w / w.sum()
    return {"loss": float(wt @ _huber(resid)), "typical_error": float(np.exp(a[o][np.searchsorted(cw, cw[-1] / 2)])),
            "within_2x": float(wt @ (a <= math.log(2))), "within_3x": float(wt @ (a <= math.log(3))),
            "bias": float(np.exp(wt @ resid))}


VERSIONS = {"none": "1 plain FBP", "global": "2 one α", "fuel": "3 α by fuel type", "network": "4 α network"}


def score_table(sets: dict[str, Data], models: dict[str, Model]) -> tuple[pd.DataFrame, pd.DataFrame]:
    out, fuel = [], []
    for split, d in sets.items():
        w, g = d.weights, d.rows["gate"].to_numpy()
        groups = {"all": np.ones(len(g), bool), "Monitor": g == 0, "Modified/Full": g == 1}
        for k, m in models.items():
            r = d.rows["y"].to_numpy(float) - predict(d, m)
            for name, i in groups.items():
                if i.any():
                    out.append({"split": split, "response": name, "version": VERSIONS[k], "rows": int(i.sum()),
                                "fires": d.rows["fire_id"][i].nunique(), **summarise(r[i], w[i])})
            if split.startswith("2024"):
                for f in sorted(d.rows["fbp"].unique()):
                    i = (d.rows["fbp"] == f).to_numpy()
                    fuel.append({"fuel": f, "version": VERSIONS[k], "rows": int(i.sum()),
                                 "fires": d.rows["fire_id"][i].nunique(), **summarise(r[i], w[i])})
    return pd.DataFrame(out), pd.DataFrame(fuel)


def compare(d: Data, a: Model, b: Model, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Loss of ``a`` minus loss of ``b`` (below 0: a is better) and its 95 % interval, resampling fires."""
    y = d.rows["y"].to_numpy(float)
    diff = pd.Series(d.weights * (_huber(y - predict(d, a)) - _huber(y - predict(d, b))))
    per_fire = diff.groupby(d.rows["fire_id"].to_numpy()).sum().to_numpy()
    boot = np.random.default_rng(seed).choice(per_fire, (n, len(per_fire))).mean(axis=1)
    return float(per_fire.mean()), *map(float, np.percentile(boot, [2.5, 97.5]))


# ═══════════════════════════════════════════════════════════════════════════════
#  Saved models
# ═══════════════════════════════════════════════════════════════════════════════

def save_model(m: Model, path: Path, extra: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"config": asdict(m.cfg), "steps": m.steps, "input_names": INPUT_NAMES, "alpha_limit": ALPHA_LIMIT, **extra}
    np.savez(path, **m.params, meta=np.array(json.dumps(meta)))


def load_model(path: str | Path) -> Model:
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        params = {k: z[k] for k in z.files if k != "meta"}
    if (meta["input_names"], meta["alpha_limit"]) != (INPUT_NAMES, ALPHA_LIMIT):
        raise SystemExit(f"{path} was fitted with other inputs or limits than this code; run `python fit_fbp.py fit`")
    return Model(Config(**meta["config"]), params, meta["steps"])


def predict_alpha(model: Model, raw, fbp, gate) -> np.ndarray:
    """α for new cells and hours: ``raw`` in fbp.tables.RAW_COLUMNS order, ``fbp`` in
    fbp.cells.FBP_COLUMNS order, gate 0 (Monitor) or 1 (Modified / Full).
    Multiply the FBP head rate by it; direction and ellipse stay FBP's."""
    return model.alpha(build_inputs(raw, fbp, gate))


# ═══════════════════════════════════════════════════════════════════════════════
#  Figure
# ═══════════════════════════════════════════════════════════════════════════════

def plot_check(d: Data, plain: Model, net: Model, split: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    blue, ink, soft = "#257de0", "#191919", "#666666"
    cmap = LinearSegmentedColormap.from_list("blues", ["#dbe9fa", blue, "#0b2f5c"])
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": soft, "xtick.color": soft,
                         "ytick.color": soft, "axes.edgecolor": "#cccccc", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlelocation": "left"})
    fig, ax = plt.subplots(2, 3, figsize=(13, 8.2), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.12, h_pad=0.08)
    fig.suptitle(f"FBP correction, {split}: {d.n_fires} fires, {len(d.rows):,} observed rates", x=0.01, ha="left",
                 fontsize=13)
    obs, base, w = d.rows["rate_m_h"].to_numpy(float), d.rows["fbp_m_h"].to_numpy(float), d.weights
    for a, m, name in ((ax[0, 0], plain, "Plain FBP"), (ax[0, 1], net, "FBP × α network")):
        yh = predict(d, m)
        a.hexbin(np.clip(base * np.exp(yh), 0.1, 1e4), np.clip(obs, 0.1, 1e4), C=w, reduce_C_function=np.sum,
                 xscale="log", yscale="log", gridsize=38, extent=(-1, 4, -1, 4), cmap=cmap, bins="log", linewidths=0.2)
        a.plot([0.1, 1e4], [0.1, 1e4], color=ink, lw=1)
        e = summarise(d.rows["y"].to_numpy(float) - yh, w)
        a.set(title=f"{name}: typically off by {e['typical_error']:.1f}×", xlabel="Predicted rate (m/h)",
              ylabel="Observed rate (m/h)", xlim=(0.1, 1e4), ylim=(0.1, 1e4))
    al, hw = net.alpha(d.x), w[d.seg]
    col = lambda n: d.x[:, INPUT_NAMES.index(n)]                                    # noqa: E731

    def quart(i):
        o = np.flatnonzero(i)[np.argsort(al[i])]
        c = np.cumsum(hw[o])
        return al[o][np.searchsorted(c, np.array([.25, .5, .75]) * c[-1])]

    fuels = [(n, quart(d.x[:, j] == 1)) for j, n in enumerate(FUELS) if (d.x[:, j] == 1).sum() >= 50]
    fuels.sort(key=lambda t: t[1][1])
    for k, (_, q) in enumerate(fuels):
        ax[0, 2].plot(q[[0, 2]], [k, k], color=blue, lw=2, alpha=0.45, solid_capstyle="round")
        ax[0, 2].plot(q[1], k, "o", color=blue, ms=8)
    ax[0, 2].set_yticks(range(len(fuels)), [n for n, _ in fuels])
    ax[0, 2].set(xscale="log", title="α by fuel type (median, middle half)", xlabel="α")
    ax[0, 2].axvline(1, color=soft, lw=1)
    for a, v, name in ((ax[1, 0], 50 * (col("ffmc") + 1), "Hourly FFMC (higher = drier)"),
                       (ax[1, 1], 36 * col("wind10"), "10-m wind (km/h)"),
                       (ax[1, 2], np.maximum(np.expm1(5 * col("log_fbp_head")), 0.1), "FBP head rate (m/h)")):
        edges = np.unique(np.quantile(v, np.linspace(0, 1, 16)))
        b = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, max(len(edges) - 2, 0))
        ids = [i for i in range(len(edges) - 1) if (b == i).sum() >= 20]
        if ids:
            q, mid = np.array([quart(b == i) for i in ids]), [np.median(v[b == i]) for i in ids]
            a.fill_between(mid, q[:, 0], q[:, 2], color=blue, alpha=0.15, lw=0)
            a.plot(mid, q[:, 1], color=blue, lw=2)
        a.axhline(1, color=soft, lw=1)
        a.set(yscale="log", title="α by " + name.split(" (")[0] + " (median, middle half)", xlabel=name)
    ax[1, 2].set_xscale("log")
    for a in (ax[0, 2], *ax[1]):
        a.grid(True, color="#eeeeee", lw=0.8)
        a.set_axisbelow(True)
        (a.xaxis if a is ax[0, 2] else a.yaxis).set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _: f"{t:g}"))
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════════
#  Commands
# ═══════════════════════════════════════════════════════════════════════════════

def _load_2024() -> Data | None:
    try:
        return prepare(load_tables(TUNE_YEARS))
    except SystemExit as e:
        print(f"2024 not scored: {e}")
        return None


def report(models: dict[str, Model], train: Data, tune: Data | None, out: Path) -> pd.DataFrame:
    sets = {"2022-23 (fitted on)": train, **({"2024 (not fitted)": tune} if tune is not None else {})}
    scores, fuel = score_table(sets, models)
    scores.to_csv(out / "scores.csv", index=False, float_format="%.4g")
    if len(fuel):
        fuel.to_csv(out / "scores_by_fuel.csv", index=False, float_format="%.4g")
    split = list(sets)[-1]
    print("\nScores over all fires (full table: scores.csv). typical_error 2 = half within a factor of 2:")
    print(scores[scores["response"] == "all"].drop(columns="response").to_string(index=False,
                                                                               float_format=lambda v: f"{v:.3f}"))
    if tune is not None and tune.n_fires >= 5:
        print("\nIs the network better on 2024? Change in loss (below 0 = better), 95 % interval over fires:")
        for k in ("none", "global", "fuel"):
            m, lo, hi = compare(tune, models["network"], models[k])
            print(f"  vs {VERSIONS[k]:17s} {m:+.3f}  ({lo:+.3f} to {hi:+.3f})  "
                  + ("better" if hi < 0 else "worse" if lo > 0 else "not clear"))
    plot_check(sets[split], models["none"], models["network"], split, out / "fit_check.png")
    return scores


def cmd_fit(args) -> None:
    t0 = time.time()
    out = OUT / "quick" if args.quick else OUT
    out.mkdir(parents=True, exist_ok=True)
    full = prepare(load_tables(TRAIN_YEARS))
    if args.monitor_only:
        full = full.subset(full.rows["gate"] == 0)
    if full.n_fires < 5:
        raise SystemExit(f"Only {full.n_fires} fires have tables; at least 5 are needed. "
                         "In the main folder, run `python run_fbp.py fwi`, then `python run_fbp.py table`.")
    folds = 3 if args.quick else args.folds
    max_rows = 200 if args.quick else args.max_rows
    grid = BASELINES + (QUICK_GRID if args.quick else GRID)
    d = cap_rows(full, max_rows)
    print(f"2022–23: {full.n_fires} fires, {len(full.rows):,} observed rates; fitting on {len(d.rows):,} of them "
          f"({len(d.rn):,} hours)\nCross-validation: {len(grid)} settings × {folds} folds")
    cv = cross_validate(d, grid, folds, out / "cv.csv")
    pick, table = choose(cv, grid)
    print("\nHeld-out loss by setting:\n" + table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\nFinal fits on all 2022–23 fires ...", flush=True)
    models = {"none": Model(Config("none"), {})}
    extra = {"train_years": TRAIN_YEARS, "monitor_only": args.monitor_only, "max_rows": max_rows,
             "n_fires": full.n_fires}
    for c in BASELINES + [pick]:
        models[c.kind] = fit(d, c, steps=int(table.set_index("config").loc[c.label, "steps"]))
        save_model(models[c.kind], out / "models" / f"{c.kind}.npz", extra)
    (out / "choice.json").write_text(json.dumps({"chosen": asdict(pick), **extra, "folds": folds,
                                                 "table": json.loads(table.to_json(orient="records"))}, indent=2),
                                     encoding="utf-8")
    report(models, full, _load_2024(), out)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min → {out}")
    if args.quick:
        print("This was the quick try-out. For the real fit: python fit_fbp.py fit")


def cmd_score(args) -> None:
    out = OUT / "quick" if args.quick else OUT
    models = {"none": Model(Config("none"), {})}
    for k in ("global", "fuel", "network"):
        p = out / "models" / f"{k}.npz"
        if not p.exists():
            raise SystemExit(f"{p} not found; run `python fit_fbp.py fit{' --quick' if args.quick else ''}` first")
        models[k] = load_model(p)
    train = prepare(load_tables(TRAIN_YEARS))
    with np.load(out / "models" / "network.npz") as z:
        if json.loads(str(z["meta"]))["monitor_only"]:
            train = train.subset(train.rows["gate"] == 0)
    report(models, train, _load_2024(), out)


def main(argv=None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")        # α and → on a Windows console or in a log file
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("fit", help="cross-validate, fit and score")
    a.add_argument("--quick", action="store_true", help="try-out: 3 folds, small grid, 200 rows per fire")
    a.add_argument("--folds", type=int, default=5)
    a.add_argument("--max-rows", type=int, default=1000, help="rows per fire used in the fit (0 = all; default 1000)")
    a.add_argument("--monitor-only", action="store_true", help="fit only on fires that were not suppressed")
    a = sub.add_parser("score", help="score the saved models again")
    a.add_argument("--quick", action="store_true", help="the quick run's models")
    args = p.parse_args(argv)
    if args.cmd == "fit" and (args.folds < 2 or args.max_rows < 0):
        p.error("--folds must be at least 2 and --max-rows at least 0")
    logging.basicConfig(level=logging.WARNING)
    {"fit": cmd_fit, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
