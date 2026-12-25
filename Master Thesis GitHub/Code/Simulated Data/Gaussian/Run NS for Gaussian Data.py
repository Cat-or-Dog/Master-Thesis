from pathlib import Path
import sys
import numpy as np
import pandas as pd
import scipy.sparse as sp

CODE_DIR = Path(
    r"G:\Master_Thesis_Python\Final\try2\geoadditive_r_bs")

sys.path.insert(0, str(CODE_DIR))


from geoadditive import (
    GeoadditiveModel,
    Priors,
    Spatial,
    VariancePrior,
    iter_latent_draws,
    latent_moments,
    posterior_mean,
    run_nested,
    save_results,
    load_results,
    summarize_theta,
)

DATA_DIR = Path(
    r"G:\Master Thesis Bayes\R Data\Geoaditive Gaussian")

df = pd.read_csv(
    DATA_DIR / "ZambiaNutrition.csv",
    dtype={"district": str}
)

adjacency = pd.read_csv(
    DATA_DIR / "adjacency.csv",
    index_col=0
)

adjacency.index = adjacency.index.astype(str)
adjacency.columns = adjacency.columns.astype(str)

ids = adjacency.index.tolist()

# Check ordering
assert adjacency.index.equals(adjacency.columns)

# Check district matching
assert set(df["district"]).issubset(set(ids))

W = sp.csr_matrix(
    adjacency.to_numpy(dtype=float)
)

spatial = Spatial.from_adjacency(
    ids=ids,
    W=W,
    islands="error"
)

print(spatial.table())

print("Number of regions:", spatial.g)
print("Spatial rank:", spatial.rank)

print(
    "Number of connected components:",
    np.unique(spatial.component).size
)

print(
    "Number of constraints:",
    spatial.constraints.shape[0]
)

print("Sample anisotropy:", spatial.sample_a)

# 2. Match R2BayesX priors and P-spline basis
# R2BayesX: nrknots=20, degree=3 -> m = nrknots + degree - 1 = 22 basis columns

a_ig, b_ig = 1.0, 0.01
ig_prior = VariancePrior.inverse_gamma(a_ig, b_ig)

priors = Priors(
    noise=VariancePrior.inverse_gamma(1.0, 0.005),
    smooth={
        "mbmi": VariancePrior.half_normal_sd(1.0),
        "agechild": VariancePrior.half_t_sd(df=3.0, scale=2.0),
    },
    spatial=VariancePrior.lognormal_sd(log_mean=-1.0, log_sd=1.0),
)


priors = Priors(
    beta_mean=0.0,
    beta_sd=10.0,       # wide proper prior approximating BayesX's flat p(beta)
    noise=ig_prior,
    smooth=ig_prior,
    spatial=ig_prior,
)

# log-uniform prior
# priors = Priors(
#     beta_mean=0.0,
#     beta_sd=5.0,

#     noise=VariancePrior.log_uniform(1e-4, 1),
#     smooth=VariancePrior.log_uniform(1e-4, .5),
#     spatial=VariancePrior.log_uniform(1e-4, .5),

#     # a_bounds=(0.01, 1.99)
# )


# Identify the pre-encoded linear dummy columns
reserved = {"stunting", "mbmi", "agechild", "district"}
linear_cols = [c for c in df.columns if c not in reserved]

model = GeoadditiveModel(
    df,
    spatial=spatial,
    response="stunting", # The response variable in Zambia Dataset is "stunting"
    region="district",
    linear=linear_cols,
    nonlinear=("mbmi", "agechild"),
    n_basis=22,                 # nrknots (20) + degree (3) - 1
    degree=3,
    spline_basis="extended",    # matches BayesX equidistant exterior knots
    center_splines=False,
    priors=priors,
    epsilon=1e-7,               # Specifies the magnitude of the diagonal perturbation
    jitter="absolute",          # etermines how the diagonal perturbation is calculated, "absolute": Adding epsilon to diagonal, "relative":10^-7 * tr(Q)/N
    stabilize="auto",           # Handle the potential degenracy of precision matrix Q
)


print(model.beta_names)
print(model.theta_names)
print(model.ndim)

# OUT_DIR = Path(
#     "G:/Master_Thesis_Python/Results/Zambia"
# )
OUT_DIR = Path(
    "G:/Master Thesis GitHub/Results/Zambia"
)

nlive_static = 100

# STATIC_DIR = OUT_DIR /f"loguniform_prior_static_nlive_{nlive_static}"
STATIC_DIR = OUT_DIR /f"inverse_gamma_prior_static_nlive_{nlive_static}"

STATIC_DIR.mkdir(
    parents=True,
    exist_ok=True
)

results_static, timing_static = run_nested(
    model,

    sampler="static",

    nlive=nlive_static,
    dlogz=0.01,

    bound="multi",
    sample="rslice",

    seed=2026,

    checkpoint_file=STATIC_DIR / "sampler.save",
    checkpoint_every=300
)

save_results(
    STATIC_DIR / "results.pkl",
    model,
    results_static,
    timing_static
)

theta_summary = summarize_theta(
    model,
    results_static
)

print(theta_summary)

theta_summary.to_csv(
    STATIC_DIR / "hyperparameters.csv"
)


from geoadditive import (
    posterior_mean,
    latent_moments,
    draw_moments
)

x_mean = posterior_mean(
    model,
    results_static
)

parts = model.components(
    x_mean,
    center=True
)

beta_summary = parts["beta"]
spatial_summary = parts["regions"]
observations = parts["observations"]

print(beta_summary)
print(spatial_summary.head())
print(observations.head())









##########
STATIC_DIR = OUT_DIR /f"static_nlive_{nlive_static}"
model, results_static, timing_static = load_results(
    STATIC_DIR / "results.pkl"
)
results, timing = results_static, timing_static

from run_geoadditive_flexible import analyze_fit

analysis = analyze_fit(
    model,
    results_static,

    df=df,
    timing=timing_static,

    output_dir=STATIC_DIR / "analysis",

    n_draws=5000,
    plots=True,
    diagnostics=True
)

fit_metrics = analysis["tables"]["fit_metrics"]

beta_summary = analysis["tables"]["beta_summary"]

theta_summary = analysis["tables"]["theta_summary"]

spatial_summary = analysis["tables"]["spatial_summary"]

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

































