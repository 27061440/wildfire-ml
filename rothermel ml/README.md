## Repository Layout

### Main Scripts

| File | Description |
|---|---|
| `dataset.py` | Downloads data and prepares spatial grids and weather data for each fire. |
| `train.py` | Creates training datasets and trains the neural network. |
| `figures.py` | Generates a six-panel figure to evaluate model performance. |
| `simulate.py` | Simulates the spread of an individual wildfire. |
| `fire.py` | Loads wildfire data, hotspots, and observed spread rates. |
| `config.py` | Stores file paths and configuration settings. |

### Directories

| Directory | Description |
|---|---|
| `data/` | Data downloading, spatial processing, weather, and fuel moisture calculations. |
| `observe/` | Estimates observed fire spread rates using NASA FIRMS hotspot triangles. |
| `physics/` | Calculates fire spread using the Rothermel model and elliptical spread equations. |
| `calibrate/` | Prepares model inputs, trains the neural network, and generates predictions. |
| `solver/` | Simulates fire spread using a minimum-travel-time algorithm. |
| `tables/` | Contains fuel models, BC-to-Rothermel fuel type mappings, and BC boundaries. |
| `output/calibrate/models/` | Contains the trained neural network (`pooled.npz`). |

---

## Setup

### 1. Install Dependencies

Requires **Python 3.10 or later**.

```bash
pip install -r requirements.txt
```

For GPU-accelerated training, additionally install:

```bash
pip install "jax[cuda12]"
```

### 2. Configure Data Access

Before downloading data, complete the following requirements.

| Requirement | Instructions |
|---|---|
| NASA FIRMS | Obtain a free [NASA FIRMS API key](https://firms.modaps.eosdis.nasa.gov/api/map_key/) and set it as the `FIRMS_MAP_KEY` environment variable. |
| Google Earth Engine | Set your Google Cloud project ID as the `GEE_PROJECT` environment variable. |
| BC Wildfire Service | Download the four required KMZ files and place them in `wildfire data/`. |

Authenticate Google Earth Engine once using:

```bash
earthengine authenticate
```

The four required BC Wildfire Service files are:

- Fire ignition points (2022–2024)
- Fire perimeters (2022–2024)
- Fire ignition points (2025)
- Fire perimeters (2025)

---

## Usage

> [!NOTE]
> This repository includes a pretrained neural network. Simulations can be
> performed without retraining the model once the required input data has
> been prepared.

> [!TIP]
> Data preparation and training table generation can be interrupted and
> resumed. Completed fires are automatically skipped.

### Step 1 — Download and Prepare Data

Download wildfire records, satellite observations, weather data, and geographic information.

```bash
python dataset.py download
```

Prepare spatial grids and weather data for each wildfire.

```bash
python dataset.py cases
```

**Outputs**

- `output/cases/<fire>/static.npz`
- `output/cases/<fire>/weather.zarr`

### Step 2 — Prepare Training Data

Generate training tables for each wildfire.

```bash
python train.py table
```

**Outputs**

- `output/calibrate/fires/<fire>_rows.parquet`
- `output/calibrate/fires/<fire>_hours.npz`

### Step 3 — Train the Model (Optional)

Train the neural network using the prepared datasets. Full training typically
takes a few hours on a CPU.

```bash
python train.py fit
```

For a faster trial using three cross-validation folds and two model settings:

```bash
python train.py fit --quick
```

**Output**

- `output/calibrate/models/pooled.npz`

### Step 4 — Evaluate Model Performance

Generate a six-panel figure comparing model predictions with observed
fire spread rates for 2024.

```bash
python figures.py --years 2024
```

**Output**

- `fit_check_rothermel.png`

> [!IMPORTANT]
> This step requires the training tables generated in Step 2.

### Step 5 — Simulate Wildfire Spread

Simulate an individual wildfire using its fire ID.

**Run a full simulation**

```bash
python simulate.py 2023_VA1381
```

**Simulate the first 72 hours after ignition**

```bash
python simulate.py 2023_VA1381 --hours 72
```

**Run the original Rothermel model without neural network calibration**

```bash
python simulate.py 2023_VA1381 --plain
```

**Output**

- `output/simulate/<fire>_arrival.tif`

The resulting GeoTIFF shows the predicted time at which the fire reaches
each grid cell.

---

## Python Usage

Simulations and model evaluations can also be performed directly from Python.

```python
from simulate import simulate
from figures import fit_check

# Simulate wildfire spread for 72 hours
T, grid = simulate("2023_VA1381", hours=72)

# Evaluate model performance for 2024
errors = fit_check(years=(2024,), out="check.png")
```

| Variable | Description |
|---|---|
| `T` | Predicted fire arrival times in hours after ignition. A value of `inf` indicates that the fire did not reach the cell. |
| `grid` | Spatial grid used for the simulation. |
| `errors` | Typical model prediction errors. |

---

## Data Sources

| Data | Source |
|---|---|
| Fire ignitions and perimeters | BC Wildfire Service |
| Active fire detections | NASA FIRMS (VIIRS, 375 m resolution) |
| Hourly weather | ERA5-Land via Google Earth Engine |
| Elevation | Copernicus GLO-30 |
| Tree cover | Hansen Global Forest Change |
| Vegetation indices | MODIS MOD13Q1 (NDVI and NDWI) |
| Fuel types and forest inventory | BC Geographic Warehouse |
| Fire history, cutblocks, and roads | BC Geographic Warehouse |
| Population centres | Statistics Canada (2021) |
| Weather stations | BC Wildfire Service |

---

## References

- Rothermel, R. C. (1972). *A mathematical model for predicting fire spread in wildland fuels.* USDA Forest Service Research Paper INT-115.

- Albini, F. A. (1976). *Estimating wildfire behavior and effects.* USDA Forest Service General Technical Report INT-30.

- Anderson, H. E. (1983). *Predicting wind-driven wild land fire size and shape.* USDA Forest Service Research Paper INT-305.

- Andrews, P. L. (2018). *The Rothermel surface fire spread model and associated developments: a comprehensive explanation.* USDA Forest Service General Technical Report RMRS-GTR-371.

- Scott, J. H., & Burgan, R. E. (2005). *Standard fire behavior fuel models.* USDA Forest Service General Technical Report RMRS-GTR-153.
