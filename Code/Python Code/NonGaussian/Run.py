from pathlib import Path
import sys
import numpy as np
import pandas as pd

# CODE_DIR = Path(
#     r"G:\Master Thesis Presentation\Python Code\NonGaussian\geoadditive_ns_python"
# )
################
CODE_DIR = Path(
    r".\Python Code\NonGaussian\geoadditive_ns_python"
)

################

sys.path.insert(0, str(CODE_DIR))

from geoadditive_laplace import (
    GeoadditiveModel,
    Spatial,
    Priors,
    VariancePrior,
    run_nested,
    export_inla,
    weighted_hyperparameters,
)
DATA_DIR = Path(r".\Simulated DGP\NonGaussian\Geoadditive_Poisson_25x30_1nonlinear_offset.csv")


df = pd.read_csv(DATA_DIR)
# Define the grids
nr = 25
nc = 30


# spatial = Spatial.grid(
#     nr, nc,
#     kind="icar",
#     neighborhood="rook",
#     index_base=1,
# )

# spatial = Spatial.grid(
#     nr, nc,
#     kind="car",
#     neighborhood="rook",
#     index_base=1,
# )

# spatial = Spatial.grid(
#     nr, nc,
#     kind="car",
#     neighborhood="queen",
#     index_base=1,
# )

spatial = Spatial.grid(
    nr, nc,
    kind="anisotropic",
    index_base=1,
)
# # Anisotropical with fixed a
# spatial = Spatial.grid(
#     nr, nc,
#     kind="anisotropic",
#     fixed_a=1.6,
#     index_base=1,
# )

# model = GeoadditiveModel(
#     df,
#     spatial=spatial,
#     region="district",
#     response="Y",
#     family="poisson",
#     linear=("x1",),
#     nonlinear=("x2",),
#     n_basis=27,
#     degree=3,
#     scale_rw2=True,
#     trend="coefficient",
#     center_splines=True,
#     mean_only=True,
#     backend="cholmod",
# )

# # Alternatively, using edge
# ids = ["A", "B", "C", "D", "E"]

# edges = [
#     ("A", "B"),
#     ("A", "C"),
#     ("B", "C"),
#     ("C", "D"),
#     ("D", "E"),
# ]

# spatial = Spatial.from_edges(
#     ids=ids,
#     edges=edges,
#     kind="icar",
#     islands="error",
# )
priors = Priors(
    beta_mean=0.0,
    beta_sd=5.0,

    smooth=VariancePrior.half_normal_sd(3.0),
    spatial=VariancePrior.half_normal_sd(3.0),

    a_bounds=(0.01, 1.99),
    a_shape=(1, 1),

    rho_bounds=(0.0, 0.999),
    rho_shape=(1, 1),
)

# priors = Priors(
#     beta_mean=0.0,
#     beta_sd=5.0,

#     noise=VariancePrior.log_uniform(1e-4, 1),
#     smooth=VariancePrior.log_uniform(1e-4, .5),
#     spatial=VariancePrior.log_uniform(1e-4, .5),

#     a_bounds=(0.01, 1.99)
# )

model = GeoadditiveModel(
    df,

    # Observation model
    response="Y",
    family="poisson",
    exposure="E",

    # Linear effects
    linear=("x1",),

    # Nonlinear effects
    nonlinear=("x2",),
    n_basis=27,
    degree=3,
    spline_basis="r_bs",
    scale_rw2=True,
    trend="coefficient",
    center_splines=True,

    # Spatial effects
    spatial=spatial,
    region=("row", "col"),

    # Prior distributions
    priors=priors,

    # Mean-only Gaussian copula correction
    mean_only=True,

    # Numerical computation
    backend="cholmod",
    car_logdet="eigen",
)

# All constructed spline objects are stored in
print(model.theta_names)
print(model.beta_names)
print(model.priors)
# Save the results to 
OUT_DIR =  Path(r".\Results\NonGaussian")

results, timing = run_nested(
    model,
    sampler="static",
    nlive=600,
    dlogz=0.01,
    bound="multi",
    sample="rslice",
    seed=2026,
    checkpoint_file=OUT_DIR / "model.save",
    checkpoint_every=120,
)

key = model.spatial.sample_name

transforms = {key: "identity"} if key else {}

# Export weighted hyperparameters for INLA
theta, design = export_inla(
    OUT_DIR,
    model,
    results,
    timing,
    transforms=transforms,
    include_model=True,
    reweight=False,
)

import numpy as np
import pandas as pd

theta = weighted_hyperparameters(model, results, timing)  # or reweight=True
w = theta["weight"].to_numpy(float)

def summarize_theta(df, cols, weights, qs=(0.025, 0.5, 0.975)):
    out = {}
    for c in cols:
        x = df[c].to_numpy(float)
        mu = float(weights @ x)
        sd = float(np.sqrt(weights @ (x - mu) ** 2))
        idx = np.argsort(x)
        q = np.interp(qs, np.cumsum(weights[idx]) - 0.5 * weights[idx], x[idx])
        out[c] = {"mean": mu, "sd": sd, **{f"{p:g}": v for p, v in zip(qs, q)}}
    return pd.DataFrame(out).T

print(summarize_theta(theta, model.theta_names, w))

theta["sd_gamma"] = np.sqrt(theta["tau_gamma2"])
theta["prec_gamma"] = 1.0 / theta["tau_gamma2"]
theta["logprec_gamma"] = -np.log(theta["tau_gamma2"])
print(summarize_theta(theta, ["tau_gamma2", "sd_gamma", ], w))

timing