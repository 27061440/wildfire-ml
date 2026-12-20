from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import config

BLUE, INK, SOFT = "#257de0", "#191919", "#666666"
DEFAULT_MODEL = config.OUT_DIR / "calibrate" / "models" / "pooled.npz"


def _typical(r: np.ndarray, w: np.ndarray) -> float:
    """Weighted median of |log error|, as a factor."""
    a = np.abs(r)
    i = np.argsort(a)
    c = np.cumsum(w[i])
    return float(np.exp(a[i][np.searchsorted(c, c[-1] / 2)]))


def hourly_alpha(d, model_path: str | Path = DEFAULT_MODEL) -> tuple[np.ndarray, object]:
    """α for every hour of ``d`` from a saved network; returns (α, data with the gate input if the model uses it)."""
    from calibrate.features import with_gate_input
    from calibrate.fit import load_weights, numpy_log_alpha
    params, _, meta = load_weights(model_path)
    if meta.get("gate_input"):
        d = with_gate_input(d)
    return np.exp(numpy_log_alpha(params, meta["alpha_cfg"]["kind"], d.z).astype(np.float64)), d


def fit_check(years=(2024,), model_path: str | Path = DEFAULT_MODEL, out: str | Path = "fit_check_rothermel.png",
              in_dir: Path | None = None) -> dict:
    """Draw the six-panel figure. Returns the two typical errors and the fire and rate counts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    from calibrate.features import FIT_FUELS, RAW_COLUMNS, TABLE_DIR, load_tables
    from calibrate.fit import load_weights

    d = load_tables(tuple(years), in_dir=in_dir or TABLE_DIR, rule=None)
    al, d = hourly_alpha(d, model_path)
    n = len(d.rows)
    w = d.fire_weights
    den = np.bincount(d.seg, weights=d.rn, minlength=n)
    yh = np.log(np.bincount(d.seg, weights=d.rn * al, minlength=n) / den)   # log of the span-averaged α
    y = d.rows["y"].to_numpy(float)                                         # log(observed / Rothermel)
    obs, base = d.rows["rate_m_h"].to_numpy(float), d.rows["rothermel_m_h"].to_numpy(float)
    typ = {"Plain Rothermel": _typical(y, w), "Rothermel × α network": _typical(y - yh, w)}

    pos = d.rn > 0                                       # correction panels: hours with some spread
    seg, rn, z, raw, al_p = d.seg[pos], d.rn[pos].astype(float), d.z[pos], d.raw[pos], al[pos]
    hw = w[seg]

    def quart(m):
        k = np.flatnonzero(m)
        k = k[np.argsort(al_p[k])]
        c = np.cumsum(hw[k])
        return al_p[k][np.searchsorted(c, np.array([.25, .5, .75]) * c[-1])]

    cmap = LinearSegmentedColormap.from_list("blues", ["#dbe9fa", BLUE, "#0b2f5c"])
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT,
                         "ytick.color": SOFT, "axes.edgecolor": "#cccccc", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlelocation": "left"})
    fig, ax = plt.subplots(2, 3, figsize=(13, 8.2), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=.12, h_pad=.08)
    fitted = set(load_weights(model_path)[2].get("train_years", [])) & set(years)
    label = "–".join(str(v) for v in sorted({years[0], years[-1]}))
    fig.suptitle(f"Rothermel correction, {label} ({'fitted' if fitted else 'not fitted'}): "
                 f"{d.rows['fire_id'].nunique()} fires, {n:,} observed rates", x=.01, ha="left", fontsize=13)

    for a, v, name in ((ax[0, 0], np.zeros(n), "Plain Rothermel"), (ax[0, 1], yh, "Rothermel × α network")):
        a.hexbin(np.clip(base * np.exp(v), .1, 1e4), np.clip(obs, .1, 1e4), C=w, reduce_C_function=np.sum,
                 xscale="log", yscale="log", gridsize=38, extent=(-1, 4, -1, 4), cmap=cmap, bins="log", linewidths=.2)
        a.plot([.1, 1e4], [.1, 1e4], color=INK, lw=1)
        a.set(title=f"{name}: typically off by {typ[name]:.1f}×", xlabel="Predicted rate (m/h)",
              ylabel="Observed rate (m/h)", xlim=(.1, 1e4), ylim=(.1, 1e4))

    fuels = [(f, quart(z[:, j] == 1)) for j, f in enumerate(FIT_FUELS) if (z[:, j] == 1).sum() >= 50]
    fuels.sort(key=lambda t: t[1][1])
    for k, (_, q) in enumerate(fuels):
        ax[0, 2].plot(q[[0, 2]], [k, k], color=BLUE, lw=2, alpha=.45, solid_capstyle="round")
        ax[0, 2].plot(q[1], k, "o", color=BLUE, ms=8)
    ax[0, 2].set_yticks(range(len(fuels)), [f for f, _ in fuels])
    ax[0, 2].set(xscale="log", title="α by fuel type (median, middle half)", xlabel="α")
    ax[0, 2].axvline(1, color=SOFT, lw=1)

    col = lambda c: raw[:, RAW_COLUMNS.index(c)].astype(float)                     # noqa: E731
    for a, v, name in ((ax[1, 0], 100 * col("m1"), "1-hour fuel moisture, % (lower = drier)"),
                       (ax[1, 1], 3.6 * col("wind10_ms"), "10-m wind (km/h)"),
                       (ax[1, 2], np.maximum(rn, .1), "Rothermel rate (m/h)")):
        e = np.unique(np.quantile(v, np.linspace(0, 1, 16)))                       # 15 equal-count bins
        b = np.clip(np.searchsorted(e, v, side="right") - 1, 0, len(e) - 2)
        ids = [i for i in range(len(e) - 1) if (b == i).sum() >= 20]
        Q = np.array([quart(b == i) for i in ids])
        md = [np.median(v[b == i]) for i in ids]
        a.fill_between(md, Q[:, 0], Q[:, 2], color=BLUE, alpha=.15, lw=0)
        a.plot(md, Q[:, 1], color=BLUE, lw=2)
        a.axhline(1, color=SOFT, lw=1)
        a.set(yscale="log", title="α by " + name.split(" (")[0].split(",")[0] + " (median, middle half)", xlabel=name)
    ax[1, 2].set_xscale("log")

    fmt = FuncFormatter(lambda t, _: f"{t:g}")
    for a in (ax[0, 2], *ax[1]):
        a.grid(True, color="#eeeeee", lw=.8)
        a.set_axisbelow(True)
        axis = a.xaxis if a is ax[0, 2] else a.yaxis
        axis.set_major_locator(FixedLocator([.2, .5, 1, 2, 5, 10]))
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(fmt)
    ax[0, 2].set_xlim(.18, 11)
    for a in ax[1]:
        a.set_ylim(.18, 11)
    fig.savefig(out, dpi=140, facecolor="white")
    plt.close(fig)
    return {"fires": int(d.rows["fire_id"].nunique()), "rates": n, **{f"typical_{k}": v for k, v in typ.items()}}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--years", type=int, nargs="+", default=[2024])
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--out", default="fit_check_rothermel.png")
    a = p.parse_args(argv)
    r = fit_check(tuple(a.years), a.model, a.out)
    print(f"{a.out}: {r['fires']} fires, {r['rates']:,} rates; plain Rothermel off by "
          f"{r['typical_Plain Rothermel']:.2f}×, with the network {r['typical_Rothermel × α network']:.2f}×")


if __name__ == "__main__":
    sys.exit(main())
