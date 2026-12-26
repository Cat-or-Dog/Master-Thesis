import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(
    r".\Python Code\Gaussian\geoadditive_r_bs"
)
sys.path.insert(0, str(CODE_DIR))

DATA_PATH = Path(
    r".\Simulated DGP\Gaussian\Geoadditive_Gaussian_25x30_1nonlinear.csv"
)

# DATA_PATH = Path(
#     r".\Simulated DGP\Gaussian\Geoadditive_Gaussian_25x30_2nonlinear.csv"
# )

OUT_DIR = Path(
    r".\Results\Gaussian\Jitter_Kriging\1nonlinear"
)

# OUT_DIR = Path(
#     r".\Results\Gaussian\Jitter_Kriging\2nonlinear"
# )


from geoadditive import (
    GeoadditiveModel,
    Spatial,
    Priors,
    VariancePrior,
    run_nested,
    posterior_weights,
    posterior_mean,
    summarize_theta,
    save_results,
    load_results,
)

from Analyze_geoadditive import analyze_fit

# %% 2. Read the data and define the spatial structure

df = pd.read_csv(DATA_PATH)

spatial = Spatial.grid(n_rows=5, n_cols=3, index_base=1)
region = ("row", "col")  # One-based coordinates in R CSV. We can also use "ID".

# For polygon data, use the matching CSV and replace the two grid lines above with
# spatial = Spatial.from_file("districts.gpkg", id_column="code", contiguity="rook",
#                             islands="iid")
# region = "district"  # Column in the CSV containing the matching polygon IDs.


###  Model settings and priors

response = "Y"
## Depending on which dataset to be used, Data with 1 nonlinear effect
linear = ("x1", "x2", )
nonlinear = ("x2", )
# Data with 2 nonlinear effect
# linear = ("x1", "x2", "x3")
# nonlinear = ("x2", "x3")

# Same spline settings for both nonlinear effects.
# n_basis = 25
# degree = 3

# To vary the settings, uncomment both lines below. The order is x2, then x3.
n_basis = (25, 35)
degree = (3, 3)

epsilon = 1e-7

# These log-uniform bounds apply to variances, as in the previous HyperPrior.
# priors = Priors(
#     beta_mean=0.0,
#     beta_sd=5.0,
#     noise=VariancePrior.log_uniform(1e-6, 10),     # sigma^2
#     smooth=VariancePrior.log_uniform(1e-6, 10),    # separate variance for each smooth
#     spatial=VariancePrior.log_uniform(1e-6, 10),   # tau_gamma^2
#     a_bounds=(0.01, 1.99),                         # uniform grid anisotropy
# )

a_ig, b_ig = 1.0, 0.005
ig_prior = VariancePrior.inverse_gamma(a_ig, b_ig)

priors = Priors(
    beta_mean=0.0,
    beta_sd=5.0,
    noise=ig_prior,     # sigma^2
    smooth=ig_prior,    # separate variance for each smooth
    spatial=ig_prior,   # tau_gamma^2
    a_bounds=(0.01, 1.99),                         # uniform grid anisotropy
)

model = GeoadditiveModel(
    df=df,
    spatial=spatial,
    region=region,
    response=response,
    linear=linear,
    nonlinear=nonlinear,
    n_basis=n_basis,
    degree=degree,
    priors=priors,
    epsilon=epsilon,
    jitter="absolute",
)

print("Fixed effects:", model.beta_names)
print("Hyperparameters:", model.theta_names)


### Choose which samplers to run and where to save their results

# RUN_STATIC = True
RUN_STATIC = False
RUN_DYNAMIC = False
ANALYZE = "static"  # Choose "static" or "dynamic" when running both or reloading a fit.
# RUN_NAME = "35x30"  # Change this for a new experiment or a different model.
RUN_NAME = "25x30"  # Change this for a new experiment or a different model.


nlive_static = 1000
nlive_dynamic = 300
nlive_batch = 300
n_effective = 5000
dlogz = 0.01
seed = 2026
checkpoint_every = 60  # seconds

STATIC_DIR = OUT_DIR / RUN_NAME / f"static_nlive_{nlive_static}"
DYNAMIC_DIR = OUT_DIR / RUN_NAME / f"dynamic_nlive_{nlive_dynamic}_batch_{nlive_batch}"

# Rerun this script unchanged to resume. A finished checkpoint reuses the fitted samples.
# Each fit is saved immediately, before the next sampler or the posterior calculations.


###     Static nested sampling

if RUN_STATIC:
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    static_checkpoint = STATIC_DIR / "sampler.save"
    if (STATIC_DIR / "results.pkl").exists() and not static_checkpoint.is_file():
        raise FileExistsError("Saved fit already present. Change RUN_NAME for a new run.")
    print("\nStatic results folder:", STATIC_DIR)

    results_static, timing_static = run_nested(
        model,
        sampler="static",
        nlive=nlive_static,
        dlogz=dlogz,
        bound="multi",
        sample="rslice",
        seed=seed,
        checkpoint_file=static_checkpoint,
        checkpoint_every=checkpoint_every,
        resume=static_checkpoint.is_file(),
    )

    save_results(STATIC_DIR / "results.pkl", model, results_static, timing_static)
    theta_static = summarize_theta(model, results_static)
    theta_static.to_csv(STATIC_DIR / "hyperparameters.csv")
    print(theta_static)

### Dynamic nested sampling

if RUN_DYNAMIC:
    DYNAMIC_DIR.mkdir(parents=True, exist_ok=True)
    dynamic_checkpoint = DYNAMIC_DIR / "sampler.save"
    if (DYNAMIC_DIR / "results.pkl").exists() and not dynamic_checkpoint.is_file():
        raise FileExistsError("Saved fit already present. Change RUN_NAME for a new run.")
    print("\nDynamic results folder:", DYNAMIC_DIR)

    results_dynamic, timing_dynamic = run_nested(
        model,
        sampler="dynamic",
        nlive=nlive_dynamic,
        nlive_batch=nlive_batch,
        dlogz=dlogz,
        n_effective=n_effective,
        bound="multi",
        sample="rslice",
        seed=seed,
        checkpoint_file=dynamic_checkpoint,
        checkpoint_every=checkpoint_every,
        resume=dynamic_checkpoint.is_file(),
    )

    save_results(DYNAMIC_DIR / "results.pkl", model, results_dynamic, timing_dynamic)
    theta_dynamic = summarize_theta(model, results_dynamic)
    theta_dynamic.to_csv(DYNAMIC_DIR / "hyperparameters.csv")
    print(theta_dynamic)


# Select one fit for posterior reconstruction
# When running only one sampler, use that sampler automatically.
# Set both RUN switches to False to reopen a saved fit without sampling.

if RUN_STATIC and not RUN_DYNAMIC:
    ANALYZE = "static"
elif RUN_DYNAMIC and not RUN_STATIC:
    ANALYZE = "dynamic"

if ANALYZE == "static":
    RESULT_DIR = STATIC_DIR
elif ANALYZE == "dynamic":
    RESULT_DIR = DYNAMIC_DIR
else:
    raise ValueError('Choose "static" or "dynamic" for ANALYZE.')

if not RUN_STATIC and not RUN_DYNAMIC:
    model, results, timing = load_results(RESULT_DIR / "results.pkl")
elif ANALYZE == "static":
    results, timing = results_static, timing_static
else:
    results, timing = results_dynamic, timing_dynamic

model, results_static, timing_static = load_results(
    STATIC_DIR / "results.pkl"
)
# %% 8. Weighted posterior means of the hyperparameters
weights = posterior_weights(results)
theta_mean = np.average(results.samples, weights=weights, axis=0)
theta_summary = pd.Series(theta_mean, index=model.theta_names, name="mean")

print("\nPosterior means for", ANALYZE)
print(theta_summary)
print("Likelihood calls:", timing["like_calls"])
print("Seconds per likelihood call:", timing["seconds_per_like"])

logz = results.logz[-1]
logzerr = results.logzerr[-1]
print(f"ln Z = {logz:.4f} ± {logzerr:.4f}")

# After running the code below all results including diagnostic plots, estimated latent and fixed parameters will be saved on STATIC_DIR / "analysis"
analysis_static = analyze_fit(
    model,
    results_static,

    df=df,
    timing=timing_static,

    output_dir=STATIC_DIR / "analysis",

    n_draws=5000,
    seed=2026,
    level=0.95,
    n_grid=200,

    center=True,

    plots=True,
    diagnostics=True,
    show=False
)

import matplotlib.pyplot as plt
from dynesty import plotting as dyplot

fig, axes = dyplot.runplot(
    results_static,
    logplot=True,
    lnz_error=True
)

fig.tight_layout()

plt.show()

fig.savefig(
    STATIC_DIR / "analysis" / "run_plot.png",
    dpi=300,
    bbox_inches="tight"
)


timing["logz"]
timing["logzerr"]

theta_summary = summarize_theta(model, results)
print(theta_summary)
print("Likelihood calls:", timing["like_calls"])
print("Seconds per likelihood call:", timing["seconds_per_like"])
