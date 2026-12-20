"""
make_kaggle.py – pack the example model for Kaggle.

    python "example model\\make_kaggle.py"

Writes two files to example model/kaggle/:
    fbp_kaggle.zip      the training tables (2022–2024) and the code   → upload as a Kaggle dataset
    fbp_kaggle.ipynb    the notebook that trains the model             → import as a Kaggle notebook

The training tables must exist first (in the main folder: python run_fbp.py fwi, then python run_fbp.py table).
2025, the one-time test year, is never packed.
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from fbp import settings as S                                # noqa: E402

OUT = HERE / "kaggle"
YEARS = ("2022", "2023", "2024")
MIN_FIT_FIRES = 5                                            # what fit_fbp.py needs

INTRO = """# FBP example model: training

1. **Add Input** → your dataset made from `fbp_kaggle.zip`.
2. **Settings → Accelerator** → **GPU T4 x2**.
3. **Save Version → Save & Run All**. You can close the browser while it runs.
4. When it has finished, download `results.zip` from the version's **Output** and unzip it into `example model\\results`.

To try it out first, set `QUICK = True` in the next cell and press Run All."""

SETTINGS = """QUICK = False        # True: a short try-out (3 folds, small grid, 200 rows per fire)
MAX_ROWS = 1000      # observed rates used per fire (0 = all of them, slower)
FOLDS = 5            # cross-validation folds"""

SETUP = '''import shutil, subprocess, sys, zipfile
from pathlib import Path

INPUT, WORK, CODE = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/fbp")


def run(*cmd, check=True):
    """Run a command, showing its output as it comes; stop the notebook if it fails."""
    p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() and check:
        raise RuntimeError(f"failed: {' '.join(map(str, cmd))}")
    return p.returncode


# Find the dataset, whether Kaggle unpacked the zip or not
found = next(INPUT.rglob("fit_fbp.py"), None)
if found is None:
    z = next(INPUT.rglob("fbp_kaggle.zip"), None)
    if z is None:
        raise FileNotFoundError("Dataset not found. Use Add Input to attach the dataset made from fbp_kaggle.zip.")
    zipfile.ZipFile(z).extractall("/tmp/fbp_zip")
    found = next(Path("/tmp/fbp_zip").rglob("fit_fbp.py"))
src = found.parent.parent

# Rebuild the folder layout the code expects. Results go to /kaggle/working, which Kaggle keeps.
shutil.rmtree(CODE, ignore_errors=True)
shutil.copytree(src / "fbp", CODE / "fbp")
(CODE / "example model").mkdir()
shutil.copy(found, CODE / "example model")
(CODE / "additional data").mkdir()
(CODE / "additional data" / "training tables").symlink_to(src / "training_tables", target_is_directory=True)
RESULTS = WORK / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
(CODE / "example model" / "results").symlink_to(RESULTS, target_is_directory=True)
tables = sorted(p.name[:4] for p in (src / "training_tables").glob("*_rows.parquet"))
print("Fires:", {y: tables.count(y) for y in sorted(set(tables))})'''

GPU = '''import importlib.util

missing = [p for p in ("jax", "optax", "numba", "geopandas", "pyproj", "pyarrow") if importlib.util.find_spec(p) is None]
if missing:
    run(sys.executable, "-m", "pip", "install", "-q", *missing)


def backend():
    r = subprocess.run([sys.executable, "-c", "import jax; print(jax.default_backend())"], capture_output=True, text=True)
    return r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else "error"


device = backend()
if device != "gpu" and shutil.which("nvidia-smi"):           # there is a GPU, but this JAX cannot use it
    run(sys.executable, "-m", "pip", "install", "-q", "-U", "jax[cuda12]", check=False)
    device = backend()
print("JAX runs on:", device)
if device == "error":
    raise RuntimeError("JAX does not start. Turn on Settings > Internet and run again.")
if device != "gpu":
    print("WARNING: no GPU in use, so this will be slow. Settings > Accelerator > GPU T4 x2.")'''

TRAIN = '''args = ["--quick"] if QUICK else ["--folds", FOLDS, "--max-rows", MAX_ROWS]
run(sys.executable, "-u", CODE / "example model" / "fit_fbp.py", "fit", *args)'''

SHOW = '''import pandas as pd
from IPython.display import Image, display

out = RESULTS / "quick" if QUICK else RESULTS
scores = pd.read_csv(out / "scores.csv")
display(scores[scores["response"] == "all"].round(3))
display(Image(str(out / "fit_check.png")))
shutil.make_archive(str(WORK / "results"), "zip", RESULTS)
print("Download results.zip from the Output panel.")'''


def notebook() -> dict:
    cell = lambda kind, s: {"cell_type": kind, "metadata": {}, "source": s.splitlines(keepends=True),      # noqa: E731
                            **({"outputs": [], "execution_count": None} if kind == "code" else {})}
    cells = [cell("markdown", INTRO)] + [cell("code", c) for c in (SETTINGS, SETUP, GPU, TRAIN, SHOW)]
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 4,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


def main() -> None:
    fires = sorted(p.name for p in S.CASES_DIR.glob("*") if p.name[:4] in YEARS and (p / "weather.zarr").exists())
    codes = [f for f in fires if (S.CASES_DIR / f / S.FWI_NAME).exists()]
    tables = sorted(p.name[: -len("_rows.parquet")] for p in S.TABLE_DIR.glob("*_rows.parquet") if p.name[:4] in YEARS)
    tables = [f for f in tables if (S.TABLE_DIR / f"{f}_hours.npz").exists()]
    print(f"2022–2024 fires: {len(fires)}; with fire weather codes: {len(codes)}; with training tables: {len(tables)}")
    n_fit = sum(f[:4] != "2024" for f in tables)
    if n_fit < MIN_FIT_FIRES or n_fit == len(tables):
        raise SystemExit("\nThe training tables are not ready: 2022–23 fires are needed to fit and 2024 fires to score.\n"
                         "In the main folder run these first (both can be interrupted and run again):\n"
                         "    python run_fbp.py fwi\n    python run_fbp.py table")
    if len(tables) < len(fires):
        print(f"WARNING: {len(fires) - len(tables)} fires have no training table and are left out. If `fwi` or `table` "
              "has not finished, run them again and then repeat this.")

    OUT.mkdir(exist_ok=True)
    path, tmp = OUT / "fbp_kaggle.zip", OUT / "fbp_kaggle.zip.part"
    # No spaces in the names inside the zip; the notebook restores the real layout.
    with zipfile.ZipFile(tmp, "w") as z:
        for p in sorted((ROOT / "fbp").glob("*.py")):
            z.write(p, f"fbp/{p.name}", zipfile.ZIP_DEFLATED)
        z.write(HERE / "fit_fbp.py", "example_model/fit_fbp.py", zipfile.ZIP_DEFLATED)
        for f in tables:
            for end in ("_rows.parquet", "_hours.npz"):                     # already compressed
                z.write(S.TABLE_DIR / f"{f}{end}", f"training_tables/{f}{end}")
    tmp.replace(path)
    (OUT / "fbp_kaggle.ipynb").write_text(json.dumps(notebook(), indent=1), encoding="utf-8")
    print(f"\nPacked {len(tables)} fires:\n  {path}  ({path.stat().st_size / 1e6:,.0f} MB)\n  {OUT / 'fbp_kaggle.ipynb'}"
          "\n\nOn kaggle.com:\n  1. Create > New Dataset: upload fbp_kaggle.zip (keep it private)"
          "\n  2. Create > New Notebook, then File > Import Notebook: fbp_kaggle.ipynb"
          "\n  3. Follow the steps at the top of the notebook")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
