"""
test_fit_fbp.py – checks of fit_fbp.py on made-up fires with a known correction (about a minute).
Writes only to a temporary folder. Ends with "ALL FBP FIT CHECKS PASSED".

    python test_fit_fbp.py
"""

from __future__ import annotations

import contextlib
import io
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import fit_fbp as M
from fbp import tables as T
from fbp.cells import FBP_COLUMNS
from fbp.grid import FBP_CODES


def check(name: str, ok: bool) -> None:
    print(("ok    " if ok else "FAIL  ") + name, flush=True)
    if not ok:
        raise SystemExit(f"FAILED: {name}")


def make_fire(fire_id: str, rng, true_log_alpha, n: int, noise: float = 0.3):
    """One made-up fire's table: random conditions, observed rate = true α applied hourly + noise."""
    nh = rng.integers(3, 12, n)
    seg = np.repeat(np.arange(n), nh)
    H = len(seg)
    fuel = rng.choice([FBP_CODES.index(c) for c in ("C-2", "C-3", "M-1/2", "O-1a/b")], n)[seg]
    raw = np.column_stack([fuel, rng.uniform(0, 80, H), rng.uniform(0, 25, H), rng.uniform(0, 80, H),
                           rng.uniform(0, 100, H), rng.uniform(0, .5, H), rng.uniform(0, 10, H),
                           rng.uniform(.03, .25, H), rng.uniform(.05, .25, H), rng.uniform(.6, 1.5, H),
                           rng.uniform(0, 24, H)])
    fbp = np.zeros((H, len(FBP_COLUMNS)))
    for k, (a, b) in {"fbp_type": (1, 3), "ffmc_h": (40, 95), "bui": (10, 120), "dc": (200, 600), "isi": (0, 15),
                      "ros_head_m_h": (1, 1500), "cfb": (0, 1), "t2m_c": (5, 32), "rh_pct": (15, 95)}.items():
        fbp[:, FBP_COLUMNS.index(k)] = rng.uniform(a, b, H)
    rn = fbp[:, FBP_COLUMNS.index("ros_head_m_h")] * rng.uniform(.3, 1, H)
    dry_start = np.r_[True, seg[1:] != seg[:-1]]
    rn[(rng.random(H) < .1) & ~dry_start] = 0.0                                 # some hours without spread
    gate = int(rng.random() < .7)
    mean = np.bincount(seg, weights=rn) / nh
    y = np.log(np.bincount(seg, weights=rn * np.exp(true_log_alpha(raw, fbp))) / np.bincount(seg, weights=rn))
    y = y + rng.normal(0, noise, n)
    rows = pd.DataFrame({"fire_id": fire_id, "year": int(fire_id[:4]), "response": ["Monitor", "Full"][gate],
                         "gate": gate, "cx": 0.0, "cy": 0.0, "t_min": 0.0, "t_max": nh.astype(float),
                         "span_h": nh.astype(float), "dir": 0.0, "fbp": [FBP_CODES[i] for i in fuel[dry_start]],
                         "rate_m_h": mean * np.exp(y), "fbp_m_h": mean, "fbp_head_m_h": mean,
                         "y": y, "weight": rng.uniform(.3, 1, n), "n_hours": nh})[T.ROW_COLUMNS]
    hours = {"seg": seg, "hour": np.arange(H), "rn": rn.astype(np.float32),
             "raw": raw.astype(np.float32), "sup": np.zeros((H, len(T.SUP_COLUMNS)), np.float32),
             "fbp": fbp.astype(np.float32)}
    return rows, hours


def make_set(folder: Path, years, n_fires: int, true, rng, n=(30, 120), noise=0.3):
    folder.mkdir(parents=True, exist_ok=True)
    for y in years:
        for i in range(n_fires):
            f = f"{y}_T{i:04d}"
            T.save_fire_table(f, *make_fire(f, rng, true, int(rng.integers(*n)), noise), {}, folder)


def true_net(raw, fbp):
    """α from 0.05 to about 8: depends on wind, FFMC and fuel type."""
    return (-1.5 + 0.2 * raw[:, 6] + 0.025 * (fbp[:, FBP_COLUMNS.index("ffmc_h")] - 70)
            + 0.8 * (raw[:, 0] == FBP_CODES.index("C-3")))


def test_inputs(tmp: Path):
    d0 = T.load_tables((2022, 2023), in_dir=tmp)
    d = M.prepare(d0)
    check("inputs: one column per name, all finite, no observation among them",
          d.x.shape[1] == len(M.INPUT_NAMES) and np.isfinite(d.x).all()
          and not {"y", "rate_m_h", "weight", "span_h"} & set(M.INPUT_NAMES))
    check("hours without FBP spread dropped, every row keeps at least one hour",
          (d.rn > 0).all() and len(d.rn) < len(d0.rn) and len(np.unique(d.seg)) == len(d.rows))
    m = M.Model(M.Config("none"), {})
    check("plain FBP predicts y = 0", np.allclose(M.predict(d, m), 0, atol=1e-6))
    mask = (d.rows["fire_id"] == d.rows["fire_id"].iloc[-1]).to_numpy()
    s = d.subset(mask)
    check("subset keeps each row's own hours",
          np.allclose(np.bincount(s.seg, weights=s.rn), np.bincount(d.seg, weights=d.rn)[mask]))
    check("every fire has the same total weight", np.allclose(pd.Series(d.weights).groupby(d.rows["fire_id"]).sum(), 1))
    c = M.cap_rows(d, 40)
    n0, n1 = d.rows["fire_id"].value_counts(), c.rows["fire_id"].value_counts()
    check("row cap: at most 40 per fire, small fires complete", (n1 == n0.clip(upper=40).reindex(n1.index)).all())
    folds = M.fire_folds(d, 5)
    check("folds: whole fires, each held out once", (np.sum(folds, axis=0) == 1).all() and all(
        not set(d.rows["fire_id"][m]) & set(d.rows["fire_id"][~m]) for m in folds))
    nan = d0.fbp[:3].copy()
    nan[:, FBP_COLUMNS.index("cfb")] = np.nan
    check("missing FBP values give finite inputs", np.isfinite(M.build_inputs(d0.raw[:3], nan, 0)).all())


def test_recovery(rng):
    with tempfile.TemporaryDirectory() as t:
        make_set(Path(t), (2022,), 12, lambda r, f: np.full(len(r), math.log(0.05)), rng, noise=0.05)
        d = M.prepare(T.load_tables((2022,), in_dir=Path(t)))
        a = M.fit(d, M.BASELINES[0], steps=1500).alpha(d.x[:1])[0]
        check(f"one α: a true factor of 0.05 comes back as {a:.4f} ",
              abs(a / 0.05 - 1) < 0.05)
    with tempfile.TemporaryDirectory() as t:
        codes = {FBP_CODES.index(c): v for c, v in {"C-2": .1, "C-3": 2., "M-1/2": .5, "O-1a/b": 6.}.items()}
        make_set(Path(t), (2022,), 12, lambda r, f: np.log([codes[int(v)] for v in r[:, 0]]), rng, noise=0.05)
        d = M.prepare(T.load_tables((2022,), in_dir=Path(t)))
        c = np.exp(M.LOG_LIMIT * np.tanh(M.fit(d, M.BASELINES[1], steps=1500).params["c"]))
        got = [c[M.FUELS.index(FBP_CODES[k])] for k in codes]
        check(f"α by fuel type: 0.1, 2, 0.5, 6 come back as {', '.join(f'{v:.2f}' for v in got)}",
              np.allclose(got, list(codes.values()), rtol=0.05))
    with tempfile.TemporaryDirectory() as t:
        make_set(Path(t), (2022,), 8, lambda r, f: np.full(len(r), math.log(1e5)), rng)
        d = M.prepare(T.load_tables((2022,), in_dir=Path(t)))
        a = M.fit(d, M.Config(inputs="local", max_steps=500), steps=500).alpha(d.x)
        check(f"α stays within 1/50 to 50 when the data ask for 100000 (largest {a.max():.1f})", a.max() <= 50.001)


def test_commands(tmp: Path):
    """fit --quick and score, end to end, with the output folder pointed at the temporary one."""
    load, out = M.load_tables, M.OUT
    M.OUT, M.load_tables = tmp / "out", lambda years: T.load_tables(years, in_dir=tmp)
    try:
        M.main(["fit", "--quick"])
        q = tmp / "out" / "quick"
        s = pd.read_csv(q / "scores.csv")
        t = s[s["split"].str.startswith("2024") & (s["response"] == "all")].set_index("version")["loss"]
        check("2024 (not fitted): the network beats α by fuel, one α and plain FBP on a known α(conditions)",
              t["4 α network"] < 0.7 * t.drop("4 α network").min())
        m = M.load_model(q / "models" / "network.npz")
        d0 = T.load_tables((2024,), in_dir=tmp)
        g = d0.rows["gate"].to_numpy()[d0.seg]
        al = M.predict_alpha(m, d0.raw, d0.fbp, g)
        r = np.corrcoef(np.log(al), true_net(d0.raw, d0.fbp))[0, 1]
        check(f"saved network reproduces the true α on new fires (correlation {r:.3f})", r > 0.95)
        import jax.numpy as jnp
        x = M.build_inputs(d0.raw, d0.fbp, g)
        j = np.asarray(M.log_alpha({k: jnp.asarray(v) for k, v in m.params.items()}, "network", jnp.asarray(x), jnp))
        check("saved model in NumPy = the fitted JAX network", np.allclose(np.log(al), j, atol=2e-5))
        check("figure, fuel scores, choice and all models written", all((q / f).exists() for f in (
            "fit_check.png", "scores_by_fuel.csv", "choice.json", "models/global.npz", "models/fuel.npz")))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            M.main(["fit", "--quick"])
        check("running fit again reuses the finished cross-validation", "Reusing 12 finished" in buf.getvalue())
        check("... and gives the same scores", s.equals(pd.read_csv(q / "scores.csv")))
        with contextlib.redirect_stdout(io.StringIO()):
            M.main(["score", "--quick"])
        check("score gives the same table as fit", s.equals(pd.read_csv(q / "scores.csv")))
    finally:
        M.OUT, M.load_tables = out, load
    try:
        M.load_tables((2025,))
        refused = False
    except SystemExit:
        refused = True
    check("2025 is refused", refused)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as t:
        make_set(Path(t), (2022, 2023, 2024), 20, true_net, rng)
        test_inputs(Path(t))
        test_recovery(rng)
        test_commands(Path(t))
    print("\nALL FBP FIT CHECKS PASSED")


if __name__ == "__main__":
    main()
