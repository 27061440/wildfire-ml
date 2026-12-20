from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

import config

DEFAULT_MODEL = config.OUT_DIR / "calibrate" / "models" / "pooled.npz"
OUT = config.OUT_DIR / "simulate"
logger = logging.getLogger("simulate")


def simulate(fire_id: str, hours: float | None = None, model_path: str | Path | None = DEFAULT_MODEL,
             out_dir: Path = OUT) -> tuple[np.ndarray, object]:
    """Arrival time map (hours after ignition; inf = not reached) and its grid. Also saves a GeoTIFF."""
    from calibrate.features import suppression_gate
    from data.fuel_tables import load_crosswalk
    from fire import load_fire, snap_ignition
    from physics.rothermel import fuel_table
    from solver import mtt
    inp = load_fire(fire_id)
    grid = inp.static.grid
    packed = mtt.prepare(inp.static, inp.weather, load_crosswalk(), fuel_table())
    if model_path is not None:
        packed = mtt.with_corrections(packed, inp.static, inp.weather, model_path, suppression_gate(inp.response))
    window = inp.weather.data.shape[0] - packed.t_ign_hours - 1e-3          # end of the weather cube
    t_stop = window if hours is None else min(float(hours), window)
    (ix, iy), moved = snap_ignition(packed.burnable, grid, inp.ignition_xy)
    if moved:
        logger.info("%s: ignition moved %.0f m to the nearest burnable cell", fire_id, moved)
    T = mtt.solve(packed, [(ix, iy)], [0.0], t_stop)
    out_dir.mkdir(parents=True, exist_ok=True)
    mtt.save_arrival(T, grid, out_dir / f"{fire_id}_arrival{'' if model_path else '_plain'}.tif")
    burned_ha = float(np.isfinite(T).sum() * grid.res ** 2 / 1e4)
    logger.info("%s: %.0f ha burned after %.0f h (mapped final size %.0f ha)", fire_id, burned_ha, t_stop,
                inp.reported_ha)
    return T, grid


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("fire_id")
    p.add_argument("--hours", type=float, help="stop this many hours after ignition (default: end of the weather)")
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--plain", action="store_true", help="Rothermel alone, no α network")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    simulate(a.fire_id, a.hours, None if a.plain else a.model)


if __name__ == "__main__":
    sys.exit(main())
