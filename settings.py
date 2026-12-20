"""Settings of the FBP model: where the data is, and the choices the model makes.

Every path is relative to the folder this package sits in, so the whole folder can be moved or renamed."""

from pathlib import Path

# ── Folders ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"                            # everything the base FBP model needs
CASES_DIR = DATA_DIR / "cases"                      # one folder per fire: static.npz, weather.zarr, fwi.zarr
FIRES_DIR = DATA_DIR / "fires"                      # tier_a.parquet: the 523 study fires
FIRMS_DIR = DATA_DIR / "firms"                      # satellite hotspots, one file per month
ERA5_PATH = DATA_DIR / "era5.zarr"                  # season-long weather, only to build fwi.zarr
EXTRA_DIR = ROOT / "additional data"                # not needed by the base model
STATIONS_DIR = EXTRA_DIR / "stations"
TABLE_DIR = EXTRA_DIR / "training tables"           # observed against FBP rates (run_fbp.py table)
RESULTS_DIR = ROOT / "results"                      # maps and figures of the base model
FWI_NAME = "fwi.zarr"

CRS_BC = "EPSG:3005"                                # BC Albers, metres
TEST_YEARS = (2025,)                                # the one-time test year: refused when building or loading tables

# ── Ignition time from FIRMS ─────────────────────────────────────────────────
IGNITION_FROM_FIRMS = True                  # start a fire at its first FIRMS detection when that comes before the
                                            # reported ignition (fires often burn a while before they are reported)
IGN_FIRMS_LOOKBACK_H = 72.0                 # detections up to this long before the reported ignition count
IGN_FIRMS_RADIUS_M = 2_000.0                # ... if within this distance of the ignition point
IGN_PERSISTENT_DAYS = (30.0, 3.0)           # ... and no detection within IGN_PERSISTENT_M of them in this window
IGN_PERSISTENT_M = 750.0                    #     before the reported ignition (gas flares, other steady sources)

# ── Grass ────────────────────────────────────────────────────────────────────
GRASS_CURING = "cured"                              # "cured": grass fully cured all season, as FBP treats it
                                                    # "gsi": the greenness-based moisture stored in weather.zarr
GRASS_CURED_HERB = 0.30                             # live grass moisture (fraction) that means fully cured
STATION_RADIUS_KM = 50.0                            # only for the ERA5 re-read in fwi_cube.era5_exact
STATION_MAX_PER_FIRE = 5

# ── FWI System ────────────────────────────────────────────────────
LST_OFFSET_H = -8                                   # local standard time = UTC − 8 h all year (PST)
NOON_LST = 12                                       # daily FWI codes use noon LST weather (20:00 UTC)
SEASON_START_C = 12.0                               # Wotton & Flannigan (1993): codes start after 3 days with
SEASON_END_C = 5.0                                  # daily max temperature > 12 °C (season ends after 3 days < 5 °C)
# The codes start from the standard values (FFMC 85, DMC 6, DC 15) on the last season
# start before the fire's weather cube begins, and run without stopping to the cube's end.
# If no season start comes before the cube, they start the day before the cube begins.
# No overwintering of the DC (ERA5 starts 1 Dec 2021, so 2022 could not be treated alike).
CHECK_HOURS = 72                                    # recomputed ERA5 vs weather.zarr over the cube's first hours
CHECK_TOL = {"t2m_c": 0.02, "rh_pct": 0.2, "wind_ms": 0.02, "precip_mm": 0.02}
FIRES_PER_PASS = 40                                 # fires sharing one read of the province ERA5 (memory vs speed)

# ── FBP fuel types ─────────────────────────────────────────────────
# BC fuel type layer → FBP fuel type, by season. Leafless (D-1, M-1) before green-up and
# after leaf fall; green (D-2, M-2) between. Grass is matted (O-1a) before green-up, and
# standing (O-1b) from green-up on. Local (PST) calendar dates, every year alike.
GREENUP_MONTH_DAY = (6, 1)                          # 1 June
LEAF_OFF_MONTH_DAY = (10, 1)                        # 1 October
# Grass curing (O-1) comes from the cube's live herbaceous moisture: green share = clip(M_herb / 0.9 − 1/3, 0, 1),
# curing = 100 (1 − green) %. With GRASS_CURING = "cured" (M_herb 30 %) that is
# 100 % cured, as the FBP System treats grass through the fire season.
GRASS_FUEL_LOAD = 0.35                              # kg/m², the FBP / cffdrs default
# Crown base height and crown fuel load: the FBP defaults per fuel type (cffdrs).
# Fuel types C-1, C-4 and C-6 were folded into C-2 / C-3 when static.npz was made,
# so they run as C-2 / C-3 here as well.
