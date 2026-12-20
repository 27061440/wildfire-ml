## Repository layout

```
dataset.py        build the dataset (downloads, then per-fire grids and weather)
train.py          training tables and the network fit
figures.py        the six-panel fit check above
simulate.py       grow one fire with the solver
fire.py           load one fire, its hotspots and its observed spread rates
config.py         paths and settings

data/             downloaders, gridding, weather and fuel moisture
observe/          observed spread rates from FIRMS triangles
physics/          Rothermel spread rate and the spread ellipse
calibrate/        network inputs, training tables, fit and forward pass
solver/           minimum-travel-time spread solver
tables/           fuel models, BC fuel type → Rothermel fuel model crosswalk, BC outline
output/calibrate/models/pooled.npz    the trained network
```

## Setup

Python 3.10 or later:

```bash
pip install -r requirements.txt
```

To use a GPU for training, also install `jax[cuda12]`.

To download data, you need:

- `FIRMS_MAP_KEY`: an environment variable with a free [NASA FIRMS map key](https://firms.modaps.eosdis.nasa.gov/api/map_key/).
- `GEE_PROJECT`: an environment variable with your Google Earth Engine cloud project. Run `earthengine authenticate` once.
- The four BC Wildfire Service KMZ files (fire points and fire perimeters, for 2022–2024 and for 2025), placed in `wildfire data/`.

## Usage

The dataset and table steps can be stopped and restarted: finished fires are skipped.

```bash
# 1. Dataset
python dataset.py download          # fires, Earth Engine, FIRMS, BC map layers, weather stations
python dataset.py cases             # output/cases/<fire>/static.npz and weather.zarr

# 2. Training tables
python train.py table               # output/calibrate/fires/<fire>_rows.parquet, _hours.npz

# 3. Training
python train.py fit                 # output/calibrate/models/pooled.npz (a few hours on a CPU)
python train.py fit --quick         # 3 folds, 2 settings: a faster try-out

# 4. Fit check figure
python figures.py --years 2024      # fit_check_rothermel.png

# 5. Solver
python simulate.py 2023_VA1381                # arrival-time map, output/simulate/<fire>_arrival.tif
python simulate.py 2023_VA1381 --hours 72     # stop 72 h after ignition
python simulate.py 2023_VA1381 --plain        # Rothermel alone
```

The trained network is included, so steps 4 and 5 run without retraining once a fire's inputs (and, for step 4, the training tables) exist.

### Use from Python

```python
from simulate import simulate
from figures import fit_check

T, grid = simulate("2023_VA1381", hours=72)     # arrival time in hours after ignition (inf = not reached)
fit_check(years=(2024,), out="check.png")        # returns the typical errors
```

## Data sources

| Data | Source |
|---|---|
| Fire ignitions and perimeters | BC Wildfire Service |
| Active fire detections | NASA FIRMS, VIIRS 375 m |
| Hourly weather | ERA5-Land, via Google Earth Engine |
| Elevation | Copernicus GLO-30 |
| Tree cover | Hansen Global Forest Change |
| Greenness | MODIS MOD13Q1 NDVI and NDWI |
| Fuel types, forest inventory, fire history, cutblocks, roads | BC Geographic Warehouse |
| Population centres | Statistics Canada, 2021 |
| Weather stations | BC Wildfire Service |

## References

- Rothermel, R. C. (1972). *A mathematical model for predicting fire spread in wildland fuels.* USDA Forest Service Research Paper INT-115.
- Albini, F. A. (1976). *Estimating wildfire behavior and effects.* USDA Forest Service General Technical Report INT-30.
- Anderson, H. E. (1983). *Predicting wind-driven wild land fire size and shape.* USDA Forest Service Research Paper INT-305.
- Andrews, P. L. (2018). *The Rothermel surface fire spread model and associated developments: a comprehensive explanation.* USDA Forest Service General Technical Report RMRS-GTR-371.
- Scott, J. H., & Burgan, R. E. (2005). *Standard fire behavior fuel models.* USDA Forest Service General Technical Report RMRS-GTR-153.
