from pathlib import Path
import sys
import numpy as np
import pandas as pd

CODE_DIR = Path(
    r"G:\Master Thesis GitHub\Code\geoadditive_ns_python"
)

sys.path.insert(0, str(CODE_DIR))

from geoadditive_laplace import (
    GeoadditiveModel,
    Spatial,
    Priors,
    VariancePrior,
    run_nested,
    export_inla,
)

df = pd.read_csv(
    "G:/Master Thesis GitHub/DGP/Simulated DGP/NonGaussian/Geoadditive_Poisson_25x30_1nonlinear_offset.csv"
)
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

# spatial = Spatial.grid(
#     nr, nc,
#     kind="anisotropic",
#     index_base=1,
# )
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

# spatial = Spatial.from_edges(
#     ids=ids,
#     edges=edges,
#     kind="icar",
#     islands="error",
# )


# priors = Priors(
#     beta_mean=0.0,
#     beta_sd=5.0,

#     smooth=VariancePrior.half_normal_sd(3.0),
#     spatial=VariancePrior.half_normal_sd(3.0),

#     a_bounds=(0.01, 1.99),
#     a_shape=(1, 1),

#     rho_bounds=(0.0, 0.999),
#     rho_shape=(1, 1),
# )

priors = Priors(
    beta_mean=0.0,
    beta_sd=5.0,

    noise=VariancePrior.log_uniform(1e-4, 1),
    smooth=VariancePrior.log_uniform(1e-4, .5),
    spatial=VariancePrior.log_uniform(1e-4, .5),

    a_bounds=(0.01, 1.99)
)


model = GeoadditiveModel(
    df,

    # Observation model
    response="Y",
    family="poisson",
    offset=0.0,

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


print(model.theta_names)
print(model.beta_names)
# All constructed spline objects are stored in
model.splines

s = model.splines["x2"]

print("Full knot vector:")
print(s.knots)

print("Distinct knots:")
print(np.unique(s.knots))

print("Internal knots:")
print(np.unique(s.knots)[1:-1])

print("Boundary knots:")
print(np.unique(s.knots)[[0, -1]])

print("Full knot count:", len(s.knots))
print("Distinct knot count:", len(np.unique(s.knots)))
print("Internal knot count:", len(np.unique(s.knots)) - 2)
print("Basis functions:", s.B.shape[1])


B = s.B.toarray()

print(B.shape)
print(B[:5, :8])

print(model.theta_names)
print(model.beta_names)
print(model.priors)


results, timing = run_nested(
    model,
    sampler="static",
    nlive=600,
    dlogz=0.01,
    bound="multi",
    sample="rslice",
    seed=2026,
    checkpoint_file=CODE_DIR / "model.save",
    checkpoint_every=120,
)



OUT_DIR = Path(r"G:\Master Thesis GitHub\Results/Poisson Regular")

save_results(OUT_DIR / "results.pkl", model, results, timing)
print(
    f"logZ={timing['logz']:.4f} +/- {timing['logzerr']:.4f}, "
    f"calls={timing['like_calls']}, "
    f"failures={timing['failures']}"
)

# 6. Summarize posterior hyperparameters
theta = weighted_hyperparameters(model, results, timing)
post_means = theta[list(model.theta_names)].T @ theta["weight"]
print("Posterior mean variance(s):\n", post_means)
print("Weight ESS:", theta.attrs["weight_ess"])

# 7. Export design + exact structure matrices for INLA user.expert
theta_out, design = export_inla(
    OUT_DIR / "inla",
    model,
    results,
    timing,
    order=model.theta_names,    # ("tau_gamma2",) or ("tau2_X10", "tau_gamma2")
    include_model=True,
)
print("Exported design columns:", list(design.columns))

