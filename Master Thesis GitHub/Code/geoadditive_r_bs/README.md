# Fit the R cubic spline simulation

Extract the ZIP to a fresh folder. Keep the included `geoadditive` folder next to
`run_geoadditive_r.py`. Open a new CMD window in that folder, or open that
folder in VS Code and start a fresh terminal. Use your existing environment
with scikit-sparse 0.5.0 and Dynesty 3.2.0.

## Check the design

Run the following command and choose the R data CSV.

```bat
python run_geoadditive_r.py --check-only
```

The check uses the saved `nonlinear_x2` column as the total effect, including
the slope. It fits an offset, a slope and a constrained spline without using
the response. For the reported 1,050-row example, look for a slope near 0.5,
RMSE near zero and roughness near 2.1427. The offset should be near zero if
R subtracted the sample mean of the evaluated spline. If R kept the raw
spline, set `center_splines = False` and check again. An offset does not
change the diagnostic slope or roughness.

## Fit the response

```bat
python run_geoadditive_r.py
```

Choose the same CSV. Both commands also accept a quoted CSV path after the
command. The default fit uses only Y, x1, x2 and the one-based row and col
coordinates. The saved true effect plays no role in the likelihood or priors.
The script infers grid dimensions from maximum row and col. If the last grid
row or column is unobserved, set `grid_shape` to the full dimensions manually.

The settings at the top of the runner use 1,000 static live points. Choose
`sampler = "dynamic"` or `"both"` for other runs. Change `RUN_NAME` for a new
experiment. Rerunning the same CSV and settings resumes a timed checkpoint or
reuses a completed sampler. The model fingerprint prevents mixing different
spline designs. Only open trusted checkpoint and result files.

## Read the results

Look under `results_r_bs` in the extracted folder. Each run has its own folder.

- `beta_summary.csv` gives the posterior mean, SD and 95% equal-tail limits for
  each coefficient. The x2 row estimates the linear part of the total effect.
- `hyperparameters.csv` gives weighted posterior summaries. The parameter
  `tau2_x2` is the variance of RW2 second differences. The observed roughness
  of one coefficient vector is a random quantity.
- `fitted_effects.csv` includes the fitted response mean and the smooth
  `f_x2`. Compare `total_x2` with `nonlinear_x2` to include the slope.
- `spline_check.csv` records the noiseless check when the true effect is available.
- `sampler.save` is the checkpoint. `results.pkl` stores the model, results and
  timing. Use the included package when loading the corrected fit.

## Spline convention

For 25 equally spaced positions from min(x2) to max(x2), R's
`splines::bs(..., intercept=TRUE, degree=3)` uses 23 internal knots and
4 copies of each endpoint, producing 27 columns. The implementation uses
a second-difference precision without a scaling multiplier. It removes the
constant and coefficient-index trend from the coefficient vector. The
centering option subtracts the training column means from the basis during
fitting and prediction. It leaves the x2 slope unchanged. Centering makes the
small spline block dense. The spatial matrices remain sparse.

To reuse the included model in a different script, add these arguments to
`GeoadditiveModel(...)` in this version.

```python
n_basis=27,
degree=3,
spline_basis="r_bs",
center_splines=True,
```

The package default remains the earlier extended basis for compatibility.
The supplied run file explicitly selects the R convention. The same spline
settings work with the package's polygon and adjacency-based spatial models.
The files in `tests/data` are small fixtures for the spatial tests.
