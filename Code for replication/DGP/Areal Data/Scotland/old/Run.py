from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.io import mmread

# Point to the extracted package directory if not already on sys.path
CODE_DIR = Path(
    r"G:\Master_Thesis_Python\Final\geoadditive_ns_python")

sys.path.insert(0, str(CODE_DIR))

from geoadditive_laplace import (
    GeoadditiveModel,
    Priors,
    Spatial,
    VariancePrior,
    export_inla,
    run_nested,
    save_results,
    weighted_hyperparameters,
)

DATA_DIR = Path(r"G:\Master_Thesis_Python\Results\Scotland")
OUT_DIR = Path(r"G:\Master_Thesis_Python\Results/scotland_icar_scaled")

# 1. Load data, region IDs, and adjacency matrix
df = pd.read_csv(DATA_DIR / "scotland_data.csv")
ids = pd.read_csv(DATA_DIR / "scotland_ids.csv")["Region"].to_numpy()
W = mmread(DATA_DIR / "scotland_W.mtx").tocsc()

# 2. Construct ICAR precision (islands="iid" is required for the 3 isolated districts)
spatial = Spatial.from_adjacency(ids, W, kind="icar", islands="iid")
print("Number of areas:", spatial.g, "| Sum constraints:", spatial.A.shape[0])

# 3. Define priors and model
# To match INLA's Gamma(0.5, 0.0005) prior on precision (1 / tau_gamma2),
# use VariancePrior.inverse_gamma(0.5, 0.0005) on variance tau_gamma2.
from scipy.sparse.csgraph import connected_components
raw_spatial = Spatial.from_adjacency(ids, W, kind="icar", islands="iid")
K_scaled = raw_spatial.precision().toarray()

# Scale each non-singleton connected component to unit geometric-mean marginal variance
ncomp, labels = connected_components(W, directed=False)
for comp in range(ncomp):
    idx = np.flatnonzero(labels == comp)
    if len(idx) > 1:
        K_sub = K_scaled[np.ix_(idx, idx)]
        pinv_diag = np.diag(np.linalg.pinv(K_sub, hermitian=True))
        gv = float(np.exp(np.mean(np.log(pinv_diag))))
        K_scaled[np.ix_(idx, idx)] *= gv

spatial = Spatial.from_precision(ids, K_scaled, constraints=raw_spatial.A)

priors = Priors(
    beta_mean=0.0,
    beta_sd=5.0,
    spatial=VariancePrior.pc_sd(u=1.0, alpha=0.1),
)
# priors = Priors(
#     beta_mean=0.0,
#     beta_sd=5.0,

#     noise=VariancePrior.pc_sd(u=2.0, alpha=0.05),

#     smooth={
#         "x2": VariancePrior.pc_sd(u=1.0, alpha=0.01),
#         "x3": VariancePrior.pc_sd(u=1.5, alpha=0.01),
#     },

#     spatial=VariancePrior.pc_sd(u=2.0, alpha=0.01),

#     a_bounds=(0.01, 1.99),
#     a_shape=(1.0, 1.0),
# )

model = GeoadditiveModel(
    df,
    response="Counts",
    family="poisson",
    exposure="E",               # Adds log(E) to the linear predictor
    spatial=spatial,
    region="Region",
    linear=("X10",),
    nonlinear=(),               # Optional nonlinear smooth: use nonlinear=("X10",)
    # n_basis=12, degree=3,     # Optional nonlinear smooth
    priors=priors,
    mean_only=True,             # Fast on 56 areas (uses exact dense backend)
    zeta=10.0,
    backend="auto",
)

print("Fixed effects:", model.beta_names)
print("Hyperparameters:", model.theta_names)
print("Backend:", model.backend)

# 4. Single-point sanity check (compare baseline Laplace vs. mean-only corrected)
pt = model.prior_transform(np.full(model.ndim, 0.5))
ev = model.evaluate(pt)
print(
    f"loglike_la={ev.loglike_la:.4f}, "
    f"correction={ev.correction:.4f}, "
    f"loglike={ev.loglike:.4f}, "
    f"constraint_err={ev.constraint_error:.2e}"
)

# 5. Run nested sampling
results, timing = run_nested(
    model,
    sampler="static",
    nlive=500,
    dlogz=0.01,
    bound="multi",
    sample="rslice",
    seed=2026,
    checkpoint_file=OUT_DIR / "dynesty.save",
    checkpoint_every=60,
)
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

# active = theta_out[theta_out["weight"] > 0].reset_index(drop=True)
# w = active["weight"].to_numpy()
# w = w / w.sum()
# idx = min(int(np.searchsorted(np.cumsum(w), 0.5, side="right")), len(w) - 1)
# pt = active.loc[idx, list(model.theta_names)].to_numpy(dtype=float)

# ev = model.evaluate(pt)
# print("tau_gamma2:", pt[0], "| logprec:", -np.log(pt[0]))
# print("Fixed modes:", ev.mode[:model.p])
# print("First 5 spatial modes:", ev.mode[model.gamma][:5])


import numpy as np
import pandas as pd
from geoadditive_laplace import weighted_hyperparameters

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