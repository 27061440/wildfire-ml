"""Map grids, BC fuel type codes, and the per-fire static layers (data/cases/<fire>/static.npz)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fbp import settings as S

# BC Wildfire fuel type codes; static.npz stores each cell's index in this list
FBP_CODES = ["C-2", "C-3", "C-5", "C-7", "D-1/2", "M-1/2", "O-1a/b", "S-1", "S-2", "S-3", "N", "W"]
FBP_DESCRIPTIONS = {
    "C-2": "Boreal spruce",
    "C-3": "Mature jack or lodgepole pine",
    "C-5": "Red and white pine",
    "C-7": "Ponderosa pine – Douglas-fir",
    "D-1/2": "Aspen, leafless (D-1) / green (D-2)",
    "M-1/2": "Boreal mixedwood, leafless (M-1) / green (M-2); uses percent conifer",
    "O-1a/b": "Grass, matted (O-1a) / standing (O-1b)",
    "S-1": "Jack or lodgepole pine slash",
    "S-2": "White spruce – balsam slash",
    "S-3": "Coastal cedar – hemlock – Douglas-fir slash",
    "N": "Non-fuel",
    "W": "Water",
}
STATIC_CHANNELS = [
    "elevation_m",          # Copernicus GLO-30, averaged to the grid
    "slope_rad",
    "aspect_rad",           # downslope direction, clockwise from grid north; 0 where flat
    "hansen_cover_pct",     # Hansen tree cover 2000 with loss before the fire year removed
    "crown_closure_pct",    # VRI crown closure; Hansen cover where VRI is missing or unreliable
    "canopy_height_m",      # VRI leading-species projected height
    "pct_conifer",          # fuel type layer percent conifer (defaults by fuel type when blank)
    "ndvi_pre",             # MODIS NDVI, latest composite ending before ignition
    "ndwi_pre",             # MODIS NDWI (NIR–SWIR2), same composite
    "dist_road_m",          # capped at ROAD_DIST_CAP_M
    "dist_community_m",     # capped at COMMUNITY_DIST_CAP_M
]


def to_utc(ts) -> pd.Timestamp:
    """Timestamp-like → tz-aware UTC Timestamp (naive input is taken as UTC)."""
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


@dataclass(frozen=True)
class Grid:
    """North-up raster grid; (x0, y1) is the top-left corner, res in CRS units."""
    crs: str
    x0: float
    y1: float
    res: float
    width: int
    height: int

    @property
    def transform(self) -> tuple[float, float, float, float, float, float]:
        """Affine (a, b, c, d, e, f) as used by rasterio / affine."""
        return (self.res, 0.0, self.x0, 0.0, -self.res, self.y1)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y1 - self.height * self.res, self.x0 + self.width * self.res, self.y1)

    def window(self, bounds: tuple[float, float, float, float]) -> tuple[slice, slice, "Grid"]:
        """Row/column slices and sub-grid covering ``bounds`` (xmin, ymin, xmax, ymax)."""
        xmin, ymin, xmax, ymax = bounds
        c0 = max(0, int(math.floor((xmin - self.x0) / self.res)))
        c1 = min(self.width, int(math.ceil((xmax - self.x0) / self.res)))
        r0 = max(0, int(math.floor((self.y1 - ymax) / self.res)))
        r1 = min(self.height, int(math.ceil((self.y1 - ymin) / self.res)))
        if c1 <= c0 or r1 <= r0:
            raise ValueError("bounds do not overlap the grid")
        sub = Grid(self.crs, self.x0 + c0 * self.res, self.y1 - r0 * self.res, self.res, c1 - c0, r1 - r0)
        return slice(r0, r1), slice(c0, c1), sub

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Grid":
        return Grid(**d)


def cell_centres(grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """(x, y) of cell centres, each (height, width)."""
    xs = grid.x0 + (np.arange(grid.width) + 0.5) * grid.res
    ys = grid.y1 - (np.arange(grid.height) + 0.5) * grid.res
    return np.meshgrid(xs, ys)


def _affine(grid: Grid):
    from rasterio.transform import Affine
    return Affine(*grid.transform)


def rasterize_mask(geoms, grid: Grid, all_touched: bool = True) -> np.ndarray:
    """Boolean (h, w): cells touched by any of ``geoms``."""
    from rasterio.features import rasterize
    shapes = [(g, 1) for g in geoms if g is not None and not g.is_empty]
    if not shapes:
        return np.zeros((grid.height, grid.width), bool)
    return rasterize(shapes, out_shape=(grid.height, grid.width), transform=_affine(grid), fill=0,
                     dtype="uint8", all_touched=all_touched).astype(bool)


@dataclass
class StaticLayers:
    grid: Grid
    static: np.ndarray          # (C, h, w) float32, STATIC_CHANNELS order
    fuel_id: np.ndarray         # (h, w) int16, index into FBP_CODES
    fuel_flag: np.ndarray       # (h, w) uint8, FUEL_FLAG
    leak: np.ndarray            # (h, w) bool
    meta: dict

    def channel(self, name: str) -> np.ndarray:
        return self.static[STATIC_CHANNELS.index(name)]


def load_static(fire_id: str, cases_dir: str | Path = S.CASES_DIR) -> StaticLayers:
    path = Path(cases_dir) / fire_id / "static.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        return StaticLayers(Grid.from_dict(meta["grid"]), z["static"], z["fuel_id"], z["fuel_flag"],
                            z["leak"], meta)


def _report_failures(path: Path, failed: list[dict], stage: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if failed:
        pd.DataFrame(failed).to_csv(path, index=False)
        raise RuntimeError(f"{stage} failed for {len(failed)} fire(s); see {path}")
    if path.exists():
        path.unlink()
