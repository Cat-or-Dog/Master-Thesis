# Replicate the 5 × 3 Poisson run

Keep Run.py and NonGaussian.zip together. Extract geoadditive_ns_python.zip into that same folder. You should see geoadditive_ns_python/fit_ns_inla.R and geoadditive_ns_python/geoadditive_laplace/. The code folder contains the simulated CSV.

## Use the supplied Stage 1 export

Set your R working directory to the folder containing Run.py. With INLA, Matrix and jsonlite installed, run

```r
library(INLA)
library(Matrix)
source("geoadditive_ns_python/fit_ns_inla.R")
fit <- fit_ns_inla("NonGaussian.zip", smooth_rows=TRUE)
effects <- recover_ns_effects(fit)
effects$fixed
effects$spatial
effects$spline_coefficients$x2
effects$smooth$x2
effects$observations
effects$diagnostics
```

The same function accepts the path to the extracted folder containing manifest.json. The corrected spatial term uses INLA's built-in generic3 for estimated anisotropy and CAR dependence, avoiding the embedded R callback. Fixed structures use generic0. The nonlinear smooth intervals come from INLA linear combinations. The observed x2 contribution in effects$observations also includes its linear slope in total_x2_mean.

To inspect the stored exposure-adjusted results without running either stage, use

```r
effects <- readRDS("geoadditive_ns_python/reference_5x3/latent_posterior.rds")
effects$spatial
effects$smooth$x2
```

This reference is for the supplied archive only. A new Python run leaves it unchanged.

## Generate a fresh Stage 1 export

From a shell in the folder containing Run.py, run

```sh
python -m pip install -r geoadditive_ns_python/requirements.txt
python Run.py
```

The script calls GeoadditiveModel, run_nested and export_inla directly. It prints the paths and the R commands for that run. It uses G:/Master Thesis Presentation/Results if the original Windows project exists and otherwise uses Results next to Run.py. For an explicit location, edit RESULTS_DIR at the top of Run.py.

Each run creates a NonGaussian directory and a matching NonGaussian.zip with inla_design.csv, weighted_theta.csv, manifest.json and structure/ at the archive root. The sampler checkpoint stays outside both. If the destination already contains a NonGaussian folder or archive, the script puts the new pair in a timestamped subdirectory. To use a new run, give fit_ns_inla the exact directory or ZIP path printed by Python.

## Settings and checks

- The provided export uses the log-exposure offset, the mean-only correction, a 5 × 3 anisotropic grid, a centered 27-coefficient cubic RW2 spline, 600 live points, dlogz 0.01 and seed 2026. All 4,832 design points have positive weight. Their normalized weights already include the correction.
- Set USE_OFFSET = False in Run.py for your original zero-offset specification. Regenerate the full export after changing any model settings. The CSV's offset column already equals log(E).
- BACKEND = "auto" uses the dense restricted solve for this 15-area example. The reference export used Dynesty 3.2.0, NumPy 2.3.5, SciPy 1.17.0 and pandas 2.2.3. To use CHOLMOD, install scikit-sparse 0.5.0 with SuiteSparse and set BACKEND = "cholmod". Different builds can yield small numerical differences.
- The full R fit was tested on Linux with R 4.5.0 and INLA 23.04.24. This version marks generic3 as experimental. The Windows build was not tested. If you see the old rgeneric error, check that you have sourced this copy of fit_ns_inla.R.
- INLA approximates marginal distributions separately. The spatial posterior means average 0.00936 in this fit, and the maximum difference between directly approximated log predictor means and their reconstruction from coefficient means is 0.225. The reference retains the raw summaries. For expected counts use effects$fitted.
