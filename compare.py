"""Plain FBP grown across a real fire, and compared with what happened (`run_fbp.py map`).

The figure, results/<fire>_fbp_vs_actual.png:
  top row      FBP burned area vs the mapped perimeter · observed first FIRMS detection (days) ·
               FBP arrival (days), the two heat maps on one colour scale
  bottom row   growth over time · arrival time per FIRMS pixel · FBP fire type where it burned
               (crown fraction burned on arrival: surface < 0.1, intermittent crown 0.1–0.9,
               continuous crown ≥ 0.9)
Also <fire>_arrival_fbp.tif (hours after ignition), <fire>_firetype_fbp.tif (0 unburned,
1 surface, 2 intermittent, 3 continuous crown) and a row in summary.csv.

  iou             burned in both ÷ burned in either
  actual_reached  share of the mapped burned area the simulation also burned
  sim_inside      share of the simulated burned area inside the perimeter
  timing_ratio    simulated ÷ satellite arrival time, median over FIRMS pixels (> 1: FBP slower)

The run stops when FIRMS shows the real fire stopped growing (99 % of its pixels seen), or at
the end of the weather window with end="window". 2025 fires are refused.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fbp import settings as S

OUT = S.RESULTS_DIR
FIRE_TYPES = ["unburned", "surface", "intermittent crown", "continuous crown"]
CFB_CLASSES = (0.1, 0.9)            # FBP: surface < 0.1 ≤ intermittent crown < 0.9 ≤ continuous crown
COLOURS = {"fbp": "#1B7F5B"}
NAMES = {"fbp": "FBP"}
logger = logging.getLogger("fbp.compare")


# ═══════════════════════════════════════════════════════════════════════════════
#  Pieces that do not touch the disk
# ═══════════════════════════════════════════════════════════════════════════════

def fire_type(fpk, T: np.ndarray, t_end: float) -> np.ndarray:
    """(h, w) uint8 FBP fire type where the fire burned by ``t_end``, from the crown fraction
    burned at the hour it arrived: 0 unburned, 1 surface, 2 intermittent, 3 continuous crown."""
    from fbp.cells import FBP_COLUMNS, sample
    burned = np.isfinite(T) & (T <= t_end)
    out = np.zeros(T.shape, np.uint8)
    cells = np.flatnonzero(burned.ravel())
    if not len(cells):
        return out
    hours = np.clip(np.floor(fpk.t_ign_hours + T.ravel()[cells]).astype(np.int64), 0, fpk.weather.shape[0] - 1)
    s = sample(fpk, cells, hours, np.arange(len(cells)), np.zeros(len(cells)))
    cfb = s["fbp"][:, FBP_COLUMNS.index("cfb")]
    out.ravel()[cells] = 1 + (cfb >= CFB_CLASSES[0]).astype(np.uint8) + (cfb >= CFB_CLASSES[1]).astype(np.uint8)
    return out


def type_shares(ft: np.ndarray) -> dict:
    burned = ft > 0
    return {f"share_{n.replace(' ', '_')}": float((ft[burned] == i).mean()) if burned.any() else np.nan
            for i, n in enumerate(FIRE_TYPES) if i > 0}


# ═══════════════════════════════════════════════════════════════════════════════
#  Run one fire
# ═══════════════════════════════════════════════════════════════════════════════

def compare_fire(inp, fwi, hours: float | None = None, end: str = "observed",
                 firms_dir: Path = S.FIRMS_DIR, out_dir: Path = OUT, save_tif: bool = True
                 ) -> pd.DataFrame:
    """Run FBP to the end time, compare, plot.
    ``inp``: fires.load_fire; ``fwi``: fwi_cube.load_fwi for the same fire.
    ``end``: "observed" (when FIRMS shows growth ended, the default) or "window";
    ``hours`` caps it further."""
    from fbp import fires as cr
    from fbp.cells import prepare_fbp
    from fbp import solver
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = inp.static.grid
    cell_ha = grid.res ** 2 / 1e4
    actual = cr.perimeter_mask(inp.perimeter, grid)
    t_ign = float(inp.weather.attrs["t_ign_hours"])
    t_window = inp.weather.data.shape[0] - t_ign - 1e-3
    ob = cr.firms_observation(inp, grid, actual, t_window, end, firms_dir)
    t_end = ob["t_end"] if hours is None else min(ob["t_end"], float(hours))
    T_obs, fp = ob["T_obs"], ob["fp"]
    if hours is not None and hours < ob["t_end"]:
        fp = fp[fp[:, 4] <= t_end]
        T_obs = np.where(T_obs <= t_end, T_obs, np.inf).astype(np.float32)
    logger.info("%s: growth ended about day %.1f (weather window %.1f days); comparing at day %.1f",
                inp.fire_id, ob["t_obs_end"] / 24, t_window / 24, t_end / 24)

    fpk = prepare_fbp(inp.static, inp.weather, fwi)
    (ix, iy), moved = cr.snap_ignition(fpk.burnable, grid, inp.ignition_xy)
    if moved:
        logger.info("%s: ignition moved %.0f m to the nearest burnable cell", inp.fire_id, moved)
    t0 = time.time()
    runs = {"fbp": solver.solve(fpk, [(ix, iy)], [0.0], t_end)}
    secs = {"fbp": round(time.time() - t0, 1)}
    logger.info("%s: FBP run %.0f s", inp.fire_id, secs["fbp"])
    rows = []
    for model, T in runs.items():
        met = cr.metrics(T, T_obs, actual, t_end, cell_ha, fp)
        rows.append({"fire_id": inp.fire_id, "model": model, "response": inp.response, "mult": 1.0,
                     "end_rule": end if hours is None else f"{end}, capped at {hours:g} h",
                     "compare_days": t_end / 24, "observed_end_days": ob["t_obs_end"] / 24,
                     "window_days": t_window / 24, "live_herb": inp.weather.attrs.get("live_herb", ""),
                     "reported_ha": inp.reported_ha, "ignition_moved_m": moved if model == "fbp" else np.nan,
                     **met, "seconds": secs[model]})
        logger.info("%s %s: sim %.0f ha vs mapped %.0f ha, IoU %.2f, timing ratio %.2f", inp.fire_id, model,
                    met["sim_ha"], met["actual_ha"], met["iou"], met["timing_ratio"])
    ft = fire_type(fpk, runs["fbp"], t_end)
    rows[0].update(type_shares(ft))
    table = pd.DataFrame(rows)
    if save_tif:
        solver.save_arrival(runs["fbp"], grid, out_dir / f"{inp.fire_id}_arrival_fbp.tif")
        solver.save_arrival(ft.astype(np.float32), grid, out_dir / f"{inp.fire_id}_firetype_fbp.tif")
    plot(inp, runs, ft, T_obs, fp, actual, fpk.burnable, t_end, table, out_dir / f"{inp.fire_id}_fbp_vs_actual.png")
    return table


# ═══════════════════════════════════════════════════════════════════════════════
#  Figure
# ═══════════════════════════════════════════════════════════════════════════════

def plot(inp, runs: dict, ft, T_obs, fp, actual, burnable, t_end, table: pd.DataFrame, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from fbp.fires import _outline, footprint_arrival, growth

    grid = inp.static.grid
    cell_ha = grid.res ** 2 / 1e4
    days = t_end / 24
    T = runs["fbp"]
    sim = np.isfinite(T) & (T <= t_end)
    met = table.set_index("model")
    ign = ((inp.ignition_xy[0] - grid.x0) / grid.res - 0.5, (grid.y1 - inp.ignition_xy[1]) / grid.res - 0.5)

    fig = plt.figure(figsize=(19, 12.5), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.22])
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(2)])
    tax = fig.add_subplot(gs[2, :])
    tax.axis("off")

    # 1 · outcome map
    ax = axes[0, 0]
    cat = np.zeros(sim.shape, np.uint8)
    cat[~burnable] = 1
    cat[sim & actual] = 2
    cat[actual & ~sim] = 3
    cat[sim & ~actual] = 4
    ax.imshow(cat, cmap=ListedColormap(["#FFFFFF", "#D5D8DC", "#4A4F55", "#E07B39", "#9BD3B5"]), vmin=-0.5,
              vmax=4.5, interpolation="nearest")
    _outline(ax, inp.perimeter, grid)
    ax.plot(*ign, marker="*", ms=14, mec="k", mfc="#F2C14E")
    ax.legend(handles=[Patch(color="#4A4F55", label="burned in both"),
                       Patch(color="#E07B39", label="burned, FBP missed"),
                       Patch(color="#9BD3B5", label="FBP only (overshoot)"),
                       Patch(color="#D5D8DC", label="non-burnable (water, rock)")],
              loc="lower left", fontsize=8, framealpha=0.9)
    ax.set_title(f"FBP vs mapped perimeter after {days:.1f} days", fontsize=11)

    # 2–3 · arrival heat maps, same colour scale
    for ax, arr, title in ((axes[0, 1], T_obs, "Observed: first FIRMS detection (days)"),
                           (axes[0, 2], np.where(sim, T, np.inf), "FBP: simulated arrival (days)")):
        ax.imshow(np.where(burnable, np.nan, 1.0), cmap=ListedColormap(["#D5D8DC"]), interpolation="nearest")
        im = ax.imshow(np.where(np.isfinite(arr), arr / 24, np.nan), cmap="viridis", vmin=0, vmax=days,
                       interpolation="nearest")
        _outline(ax, inp.perimeter, grid)
        ax.plot(*ign, marker="*", ms=14, mec="k", mfc="#F2C14E")
        ax.set_title(title, fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="days after ignition")
    for ax in axes[0]:
        ax.set_xticks([]), ax.set_yticks([])

    # 4 · growth
    ax = axes[1, 0]
    th = np.linspace(0, t_end, 400)
    ax.plot(th / 24, growth(T_obs, th, cell_ha), color="#E07B39", lw=2, label="seen by FIRMS (inside perimeter)")
    for model, Tm in runs.items():
        ax.plot(th / 24, growth(Tm, th, cell_ha), color=COLOURS[model], lw=2.2 if model == "fbp" else 1.6,
                label=NAMES[model])
    ax.axhline(actual.sum() * cell_ha, color="k", ls="--", lw=1, label="final mapped perimeter")
    f95 = met.loc["fbp", "firms_95_days"]
    if np.isfinite(f95):
        ax.axvline(f95, color="#E07B39", ls=":", lw=1, label=f"FIRMS 95 % seen (day {f95:.0f})")
    ax.set_xlabel("days after ignition"), ax.set_ylabel("burned area (ha)")
    ax.set_title("Growth over time", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)

    # 5 · timing at FIRMS pixels
    ax = axes[1, 1]
    if len(fp):
        o = fp[:, 4] / 24
        for model, Tm in runs.items():
            s = footprint_arrival(Tm, fp)
            hit = np.isfinite(s) & (s <= t_end)
            ax.scatter(o[hit], s[hit] / 24, s=8, alpha=0.45, color=COLOURS[model], linewidths=0,
                       label=f"{NAMES[model]}: {met.loc[model, 'firms_missed']:.0%} never reached")
    xs = np.array([0, days])
    ax.plot(xs, xs, color="k", lw=1, label="same time")
    ax.plot(xs, 2 * xs, color="#888", lw=0.8, ls="--")
    ax.plot(xs, 0.5 * xs, color="#888", lw=0.8, ls=":")
    ax.set_xlim(0, days), ax.set_ylim(0, days)
    ax.set_xlabel("satellite first saw fire in the pixel (days)")
    ax.set_ylabel("model first reached the pixel (days)")
    ax.set_title(f"Arrival per FIRMS pixel ({len(fp)}; dashed 2× slower, dotted 2× faster)", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)

    # 6 · FBP fire type
    ax = axes[1, 2]
    tcol = ["#F2C14E", "#E07B39", "#8E2C0E"]
    ax.imshow(np.where(ft > 0, ft, np.nan), cmap=ListedColormap(tcol), vmin=0.5, vmax=3.5, interpolation="nearest")
    _outline(ax, inp.perimeter, grid)
    r0 = met.loc["fbp"]
    ax.legend(handles=[Patch(color=c, label=f"{n} ({r0.get('share_' + n.replace(' ', '_'), np.nan):.0%})")
                       for c, n in zip(tcol, FIRE_TYPES[1:])], loc="lower left", fontsize=8, framealpha=0.9)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title("FBP fire type where it burned", fontsize=11)

    # text
    lines = []
    for model in runs:
        m = met.loc[model]
        lines.append(f"{NAMES[model]:<27} area {m['sim_ha']:>10,.0f} ha (×{m['area_ratio']:.2f})   "
                     f"IoU {m['iou']:.2f}   mapped reached {m['actual_reached']:.0%}   inside {m['sim_inside']:.0%}   "
                     f"timing ratio {m['timing_ratio']:.2f} ({m['timing_q25']:.2f}–{m['timing_q75']:.2f})   "
                     f"on day {m['firms_95_days']:.0f}: {m['sim_ha_at_firms_95']:,.0f} ha")
    edge = "  ·  FBP fire reached the grid edge: its area is a lower bound" if met.loc["fbp", "sim_hits_grid_edge"] else ""
    lines.append(f"mapped perimeter {met.iloc[0]['actual_ha']:,.0f} ha · timing ratio = model ÷ satellite arrival "
                 f"(> 1 model slower), median and middle half")
    lines.append(f"FBP: equilibrium rate incl. crown fire, no acceleration, no spotting{edge}")
    txt = tax.text(0.0, 0.95, "\n".join(lines), fontsize=9.5, family="monospace", va="top", transform=tax.transAxes)
    txt.set_in_layout(False)                             # long lines must not squeeze the panels
    rule = "when growth ended" if str(met.iloc[0]["end_rule"]).startswith("observed") else "end of weather window"
    fig.suptitle(f"{inp.fire_id} · {inp.response} · FBP (α = 1) vs what happened · to day {days:.1f} ({rule}) · "
                 f"{grid.width}×{grid.height} cells at {grid.res:.0f} m", fontsize=13)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
