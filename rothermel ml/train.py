from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time

import numpy as np
import pandas as pd

import config


def _crosswalk_hash() -> str:
    p = config.TABLES_DIR / "fbp_crosswalk.csv"
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12] if p.exists() else "missing"


def make_tables(fires: list[str] | None = None, overwrite: bool = False) -> pd.DataFrame:
    """Calibration tables for the given fires (default: every 2022–24 fire with inputs)."""
    from calibrate.features import build_tables
    log = build_tables(fires or None, overwrite=overwrite)
    if not len(log):
        print("Nothing to do: every fire already has a table (use --overwrite to rebuild).")
        return log
    ok = log[log["status"] == "ok"]
    print(f"\n{len(ok)} fires built, {len(log) - len(ok)} failed (see output/calibrate/table_log.csv)")
    return log


def score(model, d_train) -> pd.DataFrame:
    """Rate-level scores of Rothermel alone and Rothermel × α, by split and response type."""
    from calibrate import fit as F
    from calibrate.features import load_tables, with_gate_input
    sets = {"2022-23 (fitted on)": d_train}
    try:
        sets["2024 (not fitted)"] = load_tables((2024,))
    except SystemExit:
        pass
    none = F.Fitted("alpha", F.FitConfig("none"), {}, 0, np.nan)
    rows = []
    for split, d in sets.items():
        for resp, mask in (("Monitor", d.rows["gate"] == 0), ("Modified/Full", d.rows["gate"] == 1)):
            if not mask.any():
                continue
            sub = d.subset(mask.to_numpy())
            for name, a, data in (("Rothermel alone", none, sub), ("Rothermel × α(z, g)", model, with_gate_input(sub))):
                rows.append({"split": split, "response": resp, "version": name,
                             **F.summarise_scores(F.score(data, a))})
    return pd.DataFrame(rows)


def train(folds: int = 5, quick: bool = False):
    """Fit the pooled α(z, g) on 2022–23 and save it. Returns the fitted model."""
    from calibrate import fit as F
    from calibrate.features import (CALIB_DIR, MAX_HOURS_PER_ROW, MAX_SPAN_H, POOLED_INPUT_NAMES, load_tables,
                                    with_gate_input)
    out = CALIB_DIR
    (out / "models").mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    d = load_tables((2022, 2023))
    g_row = d.rows["gate"].to_numpy()
    n_mon, n_sup = d.rows.loc[g_row == 0, "fire_id"].nunique(), d.rows.loc[g_row == 1, "fire_id"].nunique()
    print(f"2022–23: {d.rows['fire_id'].nunique()} fires ({n_mon} Monitor, {n_sup} Modified / Full), "
          f"{len(d.rows)} rows, {len(d.rn)} hours")
    if n_mon < 3 or n_sup < 3:
        raise SystemExit("Need at least 3 Monitor and 3 Modified / Full fires with tables")
    dp = with_gate_input(d)
    k = 3 if quick else folds
    grid = F.ALPHA_GRID[:2] if quick else F.ALPHA_GRID
    cv = F.cross_validate(dp, grid, "alpha", k)
    cv.to_csv(out / "cv_pooled.csv", index=False)
    choice, steps, tab = F.one_se_choice(cv, grid)
    print(f"setting: {choice.label()} ({steps} steps)\n{tab.to_string(index=False)}")
    model = F.fit(dp, choice, steps=steps)
    extra = {"crosswalk_sha": _crosswalk_hash(), "max_span_h": MAX_SPAN_H, "max_hours_per_row": MAX_HOURS_PER_ROW,
             "train_years": [2022, 2023], "n_monitor_fires": int(n_mon), "n_suppressed_fires": int(n_sup),
             "gate_input": True, "alpha_input_names": POOLED_INPUT_NAMES}
    path = F.export_weights(model, None, out / "models" / "pooled.npz", extra, rule=d.rule)

    # what the network gives the gate: α with g = 1 over α with g = 0, on the same hours
    ratio = np.exp(model.log_multiplier(with_gate_input(d, 1)) - model.log_multiplier(with_gate_input(d, 0)))
    la = model.log_multiplier(dp)
    lo, hi = np.log(F.ALPHA_MIN) + 1e-3, np.log(F.ALPHA_MAX) - 1e-3
    gate_effect = {"alpha_g1_over_g0_median": float(np.median(ratio)),
                   "share_at_lower_bound": float(np.mean(la <= lo)), "share_at_upper_bound": float(np.mean(la >= hi))}
    json.dump({"config": choice.label(), "steps": steps, "table": tab.to_dict("records"), "gate_effect": gate_effect,
               **extra}, open(out / "choice_pooled.json", "w", encoding="utf-8"), indent=2, default=str)

    sc = score(model, d)
    sc.to_csv(out / "scores_pooled.csv", index=False)
    print("\nScores (loss = fire-weighted Huber; median_factor = typical × error):\n"
          + sc.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min. Weights: {path}")
    return model


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("--fires", nargs="*", default=[])
    t.add_argument("--overwrite", action="store_true")
    f = sub.add_parser("fit")
    f.add_argument("--folds", type=int, default=5)
    f.add_argument("--quick", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("calibrate.fit").setLevel(logging.WARNING)
    if a.cmd == "table":
        make_tables(a.fires, a.overwrite)
    else:
        train(a.folds, a.quick)


if __name__ == "__main__":
    sys.exit(main())
