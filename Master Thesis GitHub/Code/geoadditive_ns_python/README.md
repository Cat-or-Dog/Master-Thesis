# Geoadditive Laplace nested sampling

Use Python to integrate the intercept, regression coefficients, RW2 spline coefficients and spatial effects out of the likelihood. Dynesty samples the remaining hyperparameters. An optional mean-only Gaussian copula correction changes the hyperparameter weights. The package stops at the weighted hyperparameters so you can compute the conditional latent marginals in INLA.

**Start with [Quickstart.ipynb](Quickstart.ipynb).** Run the cells to fit a small Poisson example, compare the two likelihoods and inspect the files. [geo_demo.py](geo_demo.py) provides the same example through Python functions. [METHOD.md](METHOD.md) connects the implementation to the derivation and describes the numerical checks.

## 1. Start in Python

Extract the ZIP first. Use the directory containing `geo_demo.py` and the `geoadditive_laplace` folder. If your working directory is elsewhere, set the path once.

```python
from pathlib import Path
import sys

CODE_DIR = Path(r"G:\Master_Thesis_Python\geoadditive_ns_python")
sys.path.insert(0, str(CODE_DIR))
```

Use Python 3.10 or later. The dependency list pins Dynesty to 3.2.0. If dependencies are missing, run the following in the same Python environment, then restart that kernel and rerun the path cell.

```python
import subprocess

subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-r", str(CODE_DIR / "requirements.txt")]
)
```

The SciPy solver works with the required packages alone. For large fields, a compatible installation of `scikit-sparse==0.5.0` with SuiteSparse enables CHOLMOD. Numba can accelerate the selected inverse calculation. Both are optional. The first call with Numba can include compilation time.

### Test the workflow without a data file

```python
from geo_demo import run_example

folder, theta, design = run_example(mean_only=True)
print(theta.nlargest(5, "weight"))
print(design.columns)
print(folder / "inla")
```

Use `run_example(mean_only=False)` for the baseline. Each call creates a new folder. The example uses 40 live points and a loose stopping criterion to check that the workflow runs.

## 2. Fit your data

The following example assumes a Poisson data frame with one-based grid coordinates and positive exposure `E`. Remove `exposure="E"` for unit exposure. Any number of observations may share an area, and areas can be unobserved.

```python
import numpy as np
import pandas as pd
from geoadditive_laplace import (
    GeoadditiveModel,
    Spatial,
    Priors,
    VariancePrior,
    run_nested,
    resume_nested,
    save_results,
    load_results,
    weighted_hyperparameters,
    inla_design,
    export_inla,
)

df = pd.read_csv(r"G:\Master_Thesis_Python\data\poisson_15x10.csv")
OUT = Path(r"G:\Master_Thesis_Python\results\icar_corrected_01")

spatial = Spatial.grid(15, 10, kind="icar", index_base=1)
priors = Priors(
    beta_mean=0.0,
    beta_sd=5.0,
    smooth={
        "x2": VariancePrior.half_normal_sd(3.0),
        "x3": VariancePrior.half_normal_sd(3.0),
    },
    spatial=VariancePrior.half_normal_sd(3.0),
)
model = GeoadditiveModel(
    df,
    response="Y",
    family="poisson",
    exposure="E",
    spatial=spatial,
    region=("row", "col"),
    linear=("x1", "x2", "x3"),
    nonlinear=("x2", "x3"),
    n_basis={"x2": 27, "x3": 20},
    degree={"x2": 3, "x3": 2},
    trend="covariate",
    priors=priors,
    mean_only=True,
    zeta=10.0,
    backend="auto",
)
print(model.beta_names, model.theta_names, model.backend)

point = model.prior_transform(np.full(model.ndim, 0.5))
one = model.evaluate(point)
print(one.loglike_la, one.correction, one.loglike, one.constraint_error)
```

`model.loglikelihood(point)` returns the scalar passed to Dynesty. `model.evaluate` also accepts a dictionary indexed by `model.theta_names`. For a single comparison, pass `mean_only=True` or `False` to `evaluate`. The sampling target is set when constructing the model. Leave that model unchanged once you start a run.

| Family | Data and link | Additional input |
|---|---|---|
| `"poisson"` | Nonnegative counts, log link | Optional `exposure` on the original scale |
| `"bernoulli"` | Zero or one, logit link | One trial per row |
| `"binomial"` | Number of successes, logit link | Required `trials` with positive integer counts |
| `"gaussian"` | Continuous, identity link | Extra variance coordinate `sigma2`, correction zero |

`offset`, `exposure` and `trials` accept a column name, scalar or length-n vector. The offset is on the link scale. Exposure adds its logarithm, so avoid including it twice. Inputs must be finite. For categorical covariates, build the desired numeric contrast columns before fitting.

### Fixed terms, smooths and priors

- An intercept is included. Each smooth also gets one linear slope. Naming a variable in both `linear` and `nonlinear` creates one slope and one smooth. `nonlinear=()` omits all smooths.
- `n_basis` counts coefficients. `degree` and `n_basis` take a shared integer, a sequence in smooth order or a mapping. The default `spline_basis="r_bs"` uses clamped boundaries. For example, `knots={"x2": np.linspace(df.x2.min(), df.x2.max(), 25)}` specifies 25 breakpoints **including both boundaries**, giving 27 cubic coefficients. Explicit breakpoints override that term's basis count. `spline_basis="extended"` uses equally spaced extended knots.
- `trend="covariate"` imposes zero sample mean and zero sample linear trend on each fitted smooth. `trend="coefficient"` removes the constant and index trend from its coefficients. In the latter case `center_splines=True` also centers the basis columns. These choices affect the interpretation of slopes.
- Fixed coefficients have independent normal priors. Scalars or vectors for `beta_mean` and `beta_sd` follow `model.beta_names`. The defaults are 0 and 5. Smooth and spatial standard deviations default to half-normal scale 3, and Gaussian noise SD to half-normal scale 1.5. `Priors(smooth=...)` accepts one prior shared across terms or a mapping.
- `VariancePrior.half_normal_sd(scale)`, `half_t_sd(df, scale)` and `lognormal_sd(log_mean, log_sd)` place priors on standard deviations. `inverse_gamma(shape, scale)`, `uniform(low, high)` and `log_uniform(low, high)` act on variances. Dynesty always reports variance coordinates. Priors enter through `prior_transform` exactly once.

## 3. Select the spatial precision

Replace the `spatial` line before building the model. All structures are **unscaled**. The spatial precision is the specified matrix divided by `tau_gamma2`. Write $R$ for symmetric adjacency, $D$ for its degree matrix and $L=D-R$.

| Construction | Unscaled precision and constraints |
|---|---|
| `Spatial.grid(15, 10, kind="icar")` | First-order ICAR, $L$. One sum constraint per connected non-singleton component. |
| `Spatial.grid(15, 10, kind="anisotropic")` | Anisotropic ICAR, $a(I_c\otimes R_r)+(2-a)(R_c\otimes I_r)$, where $R_r,R_c$ are first-difference penalties. One sum constraint. |
| `Spatial.grid(15, 10, kind="icar2")` | Squared graph Laplacian $L^\top L$. Same null space as ICAR. |
| `Spatial.grid(15, 10, kind="rw2d")` | Row and column second-difference penalties plus twice the mixed first-difference penalty. Removes constant, row and column trends. |
| `Spatial.grid(15, 10, kind="car")` | Proper CAR, $D-\rho R$, $0\leq\rho<1$. No sum constraint. |

The two second-order choices have different null spaces and boundary behavior. Match the actual matrices to your chosen external model. Rook neighbors are the grid default. `neighborhood="queen"` adds diagonal neighbors for `icar`, `icar2` and `car`. Two-dimensional anisotropy follows the column-major convention with the factor $a$ on row differences.

`a` and `rho` are sampled when free. Set `fixed_a=1.8` or `fixed_rho=0.8` on the relevant structure to fix the coordinate and omit it from the table. Default priors are uniform on $(0.01,1.99)$ for $a$ and $(0,0.999)$ for $\rho$. Modify `a_bounds`, `a_shape`, `rho_bounds` and `rho_shape` on `Priors` to use a rescaled Beta distribution on the chosen interval.

For polygon regions choose **one** of these constructors and use `region="district_id"` in the model.

```python
# W has nonnegative edge weights and zero diagonal, in the order of ids.
spatial = Spatial.from_adjacency(ids, W, kind="icar", islands="iid")

# One row per undirected edge with optional third column for weight.
spatial = Spatial.from_edges(ids, edges, kind="car", fixed_rho=0.85)

# Q is an unscaled, fixed precision. Each row of A spans a null direction.
spatial = Spatial.from_precision(ids, Q, constraints=A)
```

For custom positive definite precision matrices omit `constraints`. For intrinsic matrices use a complete independent basis of the null space as constraint rows. Large custom matrices rely on correct constraints and sparse factorization. Adjacency constructors also accept `"icar2"`. Isolated areas raise an error by default. `islands="iid"` gives them independent variance `tau_gamma2`. Check imported ID types and order, especially for leading zeros.

For grids, `region=("row", "col")` maps observations by their coordinates. A single ID column is also allowed. IDs run down rows first, then across columns. With `region=None`, the frame must contain one observation per grid cell **already** in this order. A grid with zero-based IDs uses `index_base=0`.

## 4. Run, save and resume

```python
results, timing = run_nested(
    model,
    sampler="static",
    nlive=600,
    dlogz=0.01,
    bound="multi",
    sample="rslice",
    seed=2026,
    checkpoint_file=OUT / "dynesty.save",
    checkpoint_every=60,
)
save_results(OUT / "results.pkl", model, results, timing)
print(timing["logz"], timing["logzerr"])
print(timing["like_calls"], timing["seconds_per_like"], timing["failures"])
```

For dynamic sampling set `sampler="dynamic"` and optionally specify `nlive_batch=200, n_effective=5000`. Here `dlogz` controls the initial dynamic run. These are starting settings. Check the stability of posterior summaries and log evidence across seeds and live-point counts. The sampler runs serially. A model caches factorizations, so use separate instances for concurrent jobs.

Use a separate checkpoint path for every model, target and seed. A new run refuses to replace an existing checkpoint. After an interruption or restart use the relevant one of the following calls.

```python
# Continue the latest consistent checkpoint, or retrieve it if already finished.
model, results, timing = resume_nested(OUT / "dynesty.save")

# Alternatively, reload a completed results file.
model, results, timing = load_results(OUT / "results.pkl")
```

Checkpoints become available after initialization and a successful checkpoint write. They contain data and serialized Python objects. Reload only trusted files, using the same code and dependency versions. The default `on_failure="raise"` reports numerical errors. `on_failure="reject"` treats numerical failures as zero likelihood and can bias inference. Inspect `timing["failure_examples"]` and resolve failures before reporting results.

### With and without the adjustment

| Target | Model switch | Export setting |
|---|---|---|
| Baseline Laplace | `mean_only=False` (default) | `reweight=False` |
| Direct corrected run | `mean_only=True` | `reweight=False` |
| Correct a completed baseline | `mean_only=False` | `reweight=True` |

By default all fixed effects enter the adjustment, including the intercept and smooth slopes. Select a smaller set with `correction_terms=("Intercept", "x1")`. The soft threshold uses `zeta=10` per selected effect. Set `zeta=None` to use the raw quadratic correction.

Direct sampling incorporates the correction in every likelihood evaluation. Reweighting evaluates it once per finite-weight retained point, which can save work for a large spatial field. Check the effective sample size, largest weight and sensitivity to the target. Reweighting cannot recover regions missing from the baseline sample. The package rejects an attempt to apply the correction twice.

```python
theta = weighted_hyperparameters(model, results, timing)
print(theta.attrs)
means = theta[list(model.theta_names)].T @ theta["weight"]
print(means)

if not model.mean_only:
    revised = weighted_hyperparameters(model, results, timing, reweight=True)
    print(revised.attrs["run_weight_ess"], revised.attrs["weight_ess"])
    print(revised.attrs["largest_weight"])
```

`log_evidence` refers to the displayed target. `run_logzerr` is Dynesty's error estimate for the original run. It excludes reweighting error and approximation error. A correction can improve or worsen an estimate. Compare both targets on small data with a trusted reference.

## 5. Export the weighted hyperparameters

For the two-smooth ICAR example above, suppose INLA expects the smooth log precisions first, then the spatial log precision.

```python
theta, design = export_inla(
    OUT / "inla",
    model,
    results,
    timing,
    order=("tau2_x2", "tau2_x3", "tau_gamma2"),
    include_model=True,
)
print(design.columns)
print(design["weight"].sum())
```

| File | Contents |
|---|---|
| `weighted_theta.csv` | Natural-scale samples, target log likelihood, normalized log mass and posterior weight. Reweighting adds baseline weights and corrections. |
| `inla_design.csv` | Internal coordinates in the requested order, then final posterior mass. Exact zero numerical masses are omitted. Use the numeric data rows. |
| `manifest.json` | Parameter mapping, priors, spline knots, constraints, spatial specification, settings and diagnostics. |
| `structure/` | Optional exact matrices, observations including total offset, and region order. Created only with `include_model=True`. |

**Check the external model before using the design.** INLA's experimental `user.expert` design accepts weights that already incorporate the posterior density. These are the normalized Dynesty masses. Applying another likelihood, hyperprior, coordinate Jacobian or mean-only adjustment would change the target. The usual `user` strategy has a different weighting convention. See [Rue's integration design guide, second example](https://www.inla.r-inla-download.org/r-inla.org/doc/vignettes/int-design.pdf#page=5).

- Verify the free parameter **order and internal scale** for your specific INLA model. The default order follows `model.theta_names`. Each variance defaults to its log precision, $-\log(\tau^2)$. The code cannot infer the order in a separate R fit.
- A free `a` or `rho` needs an explicit rule in `transforms`. For example, `transforms={"a": "logit_half"}` is valid only when the external model uses $\log\{a/(2-a)\}$. The rule `{"rho": "logit"}` assumes $\log\{\rho/(1-\rho)\}$. Other choices are `"identity"`, `"log"`, `"log_precision"` or a vectorized Python callable. Use `inla_design(model, theta, order=..., transforms=...)` to build the design from an existing table without rerunning the sampler.
- Reproduce the response family, link, total offset, trials, fixed coefficient priors, spline basis, penalty scaling, spatial operator and constraints. The hyperparameter masses already reflect the Python hyperpriors. An INLA model name alone does not establish equivalence. In particular, [the documented Besag proper model](https://inla.r-inla-download.org/r-inla.org/doc/latent/besagproper.pdf) uses a different diagonal modification from $D-\rho R$.
- With `include_model=True`, `F.mtx` and `A.mtx` give the original design and constraints. The constraint file is omitted if there are no constraints. `K_smooth_1.mtx` and subsequent smooth files follow the nonlinear order. Combine `K_spatial_0.mtx` and, if present, `K_spatial_1.mtx` as $K_0+hK_1$ for $h=a$ or $\rho$, including fixed values. Divide penalties by their respective variance coordinates. `observations.csv` includes the log exposure inside the offset. `regions.csv` maps spatial columns to IDs. The manifest uses one-based column numbers.
- Use fresh export folders. `overwrite=True` permits replacement of the three table and metadata files only when no previous `structure/` directory is present. The optional structure includes observed data, so keep it private.

The Python tests check table content, scale conversions and weight normalization. They do not execute INLA. Test the mapping at a few known hyperparameter points before a large external run.

## 6. Run the tests inside Python

```python
import unittest

suite = unittest.defaultTestLoader.discover(str(CODE_DIR / "tests"))
report = unittest.TextTestRunner(verbosity=2).run(suite)
assert report.wasSuccessful()
```
