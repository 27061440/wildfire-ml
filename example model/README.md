# Example model

Learns a factor that multiplies the FBP spread rate so it matches the rates seen by satellite. It compares plain FBP, one factor for everything, one factor per fuel type, and a small neural network (JAX) of local conditions.

- `fit_fbp.py`: the model. How it works, its commands and its output files are described at the top of the file.
- `fit_fbp_explained.ipynb`: the same code as a lesson, with an explanation before every function. Runs on made-up practice fires, or on your own tables. If you change `fit_fbp.py`, the notebook does not follow.
- `pure_network.ipynb`: a network that predicts the spread rate with no FBP in it. Trains only that model and writes the same kind of files as `fit_fbp.py`, to `results_pure`. Import it into Kaggle with the `fbp_kaggle.zip` dataset attached.
- `test_fit_fbp.py`: checks on made-up fires.
- `make_kaggle.py`: packs the model to train on Kaggle.
- `results\`: created by the fit. **Empty until you run it**: the model has not been fitted on the full data yet.

It needs the training tables (`python run_fbp.py fwi`, then `python run_fbp.py table`, in the folder above).
