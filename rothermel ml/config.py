import os
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "wildfire data"            # the four BC Wildfire KMZ files
OUT_DIR = ROOT / "output"                   # everything the pipeline writes
TABLES_DIR = ROOT / "tables"                # fuel model table and FBP crosswalk
CASES_DIR = OUT_DIR / "cases"               # one folder per Tier A fire (Stage 2–4 outputs)

KMZ_POINTS = [RAW_DIR / "BC Fire Points 2022-2024.kmz", RAW_DIR / "BC Fire Points 2025.kmz"]
KMZ_PERIMETERS = [RAW_DIR / "BC Fire Perimeters 2022-2024.kmz", RAW_DIR / "BC Fire Perimeters 2025.kmz"]

# ── Study period ─────────────────────────────────────────────────────────────
FIRST_FIRE_YEAR = 2022
LAST_FIRE_YEAR = 2025
# Downloads run from 1 Dec before the first fire year (spin-up, pre-fire greenness)
# to 1 Apr after the last one (BC fire years run into March).

# ── Coordinates and time ─────────────────────────────────────────────────────
CRS_BC = "EPSG:3005"                        # BC Albers, metres
LOCAL_TZ = "America/Vancouver"              # assumed zone of BCWS IGNITION DATE (verify against FIRMS)
BCWS_WX_TZ = "Etc/GMT+8"                    # BCWS weather timestamps: PST all year (UTC−8)
BC_LONLAT_BBOX = (-139.5, 48.0, -113.5, 60.5)   # generous BC extent (W, S, E, N) for FIRMS

# ── Training fires (Tier A) ──────────────────────────────────────────────────
TIER_A_MIN_HA = 100.0                       # perimeter, ≥ 100 ha, usable ignition time, not a holdover
FIRE_BUFFER_M = 10_000.0                    # vector layers are fetched for each fire's extent plus
FIRE_BUFFER_FRAC = 0.25                     # the larger of this distance or this fraction of its size

# ── NASA FIRMS ───────────────────────────────────────────────────────────────
FIRMS_MAP_KEY = os.environ.get("FIRMS_MAP_KEY", "")   # set the FIRMS_MAP_KEY environment variable (free key from NASA FIRMS)
FIRMS_BASE_URL = "https://firms.modaps.eosdis.nasa.gov/api"
FIRMS_SATELLITES = ("VIIRS_SNPP", "VIIRS_NOAA20", "VIIRS_NOAA21")
FIRMS_MAX_DAYS = 5                          # API limit per request (the live service rejects more than 5)

# ── Google Earth Engine ──────────────────────────────────────────────────────
GEE_PROJECT = os.environ.get("GEE_PROJECT", "")   # your Google Earth Engine cloud project id

# ── BC Wildfire weather stations ─────────────────────────────────────────────
BCWS_STATION_URL = "https://bcwsapi.nrs.gov.bc.ca/wfwx-datamart-api/v1"
BCWS_MAX_SPAN_DAYS = 30                     # API allows ≤ 31 days per request
STATION_RADIUS_KM = 50.0                    # stations used for each fire
STATION_MAX_PER_FIRE = 5
FIRE_SPINUP_DAYS = 14                       # weather needed before ignition
FIRE_MAX_DAYS = 120                         # upper bound on how long a fire can spread

# ── BC Geographic Warehouse (WFS) and Statistics Canada ──────────────────────
BC_WFS_URL = "https://openmaps.gov.bc.ca/geo/pub/wfs"
BC_WFS_PAGE = 10_000
STATCAN_PC_URL = ("https://geo.statcan.gc.ca/geo_wa/rest/services/2021/"
                  "Cartographic_boundary_files/MapServer/7/query")     # 2021 population centres

# ── Stage 2: per-fire grids ──────────────────────────────────────────────────
GRID_CELLS_ACROSS = 300                     # resolution = sqrt(perimeter area) / this, rounded up to 10 m,
GRID_RES_MIN_M = 30.0                       # then clipped to [min, max]
GRID_RES_MAX_M = 250.0
GRID_MAX_SIDE_CELLS = 2000                  # coarser grid if the extent would be longer than this
ROAD_DIST_CAP_M = FIRE_BUFFER_M             # roads were fetched only inside the fire extent
COMMUNITY_DIST_CAP_M = 50_000.0
VI_FALLBACK_COMPOSITES = 3                  # older composites used to fill cloud / snow gaps
CROWN_RATIO = 1.0                           # crown ratio for the sheltered wind adjustment (as pyretechnics)

# ── Stage 3: weather and fuel moisture ───────────────────────────────────────
WEATHER_RES_M = 5_000.0                     # per-fire weather grid (ERA5-Land is ~0.1°)
WEATHER_HISTORY_DAYS = 35                   # read before ignition: 21-day GSI average + 14-day spin-up
FIRMS_END_BUFFER_M = 2_000.0                # detections this close to the perimeter end the weather window
FIRMS_END_PAD_H = 48                        # hours kept after the last detection
STATION_MIN_HOURS = 72                      # matched hours needed before a station correction is applied
STATION_WIND_FACTOR_RANGE = (0.5, 2.0)
STATION_RH_OFFSET_MAX = 20.0                # percentage points
DAILY_OBS_HOUR_LST = 13                     # NFDRS daily observation hour, local standard time (PST)
USE_STATION_CORRECTION = False              # False: plain ERA5 for every fire (use if station data are
                                            # missing for some years, so all years are treated alike)
GRASS_CURING = "cured"                      # "cured": live herbaceous moisture fixed at GRASS_CURED_HERB when the
                                            # cube is loaded (FBP treats grass as cured through the fire season;
                                            # only grass, GR2, has a live herb load in our crosswalk).
                                            # "gsi": the NFDRS GSI value stored in the cube (stays green, ~120–230 %)
GRASS_CURED_HERB = 0.30                     # 30 % = fully cured in Scott & Burgan dynamic models

# ── Ignition time from FIRMS (all stages, through fire.load_fire) ──
IGNITION_FROM_FIRMS = True                  # start a fire at its first FIRMS detection when that comes before the
                                            # reported ignition (fires often burn a while before they are reported)
IGN_FIRMS_LOOKBACK_H = 72.0                 # detections up to this long before the reported ignition count
IGN_FIRMS_RADIUS_M = 2_000.0                # ... if within this distance of the ignition point
IGN_PERSISTENT_DAYS = (30.0, 3.0)           # ... and no detection within IGN_PERSISTENT_M of them in this window
IGN_PERSISTENT_M = 750.0                    #     before the reported ignition (gas flares, other steady sources)
