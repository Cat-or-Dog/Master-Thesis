"""Weighted hyperparameter tables and the user.expert integration design.

The hyperparameter coordinates of INLA depend on the exact latent model.
Posterior masses are already integrated weights. Changing coordinates never
multiplies these discrete masses by an extra density or Jacobian.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse as sp
from scipy.io import mmwrite
from scipy.special import logit, logsumexp
from threadpoolctl import threadpool_limits


def posterior_weights(results):
    """Normalized posterior masses computed from Dynesty logwt."""
    a = np.asarray(results.logwt, dtype=float)
    if a.ndim != 1 or not np.isfinite(logsumexp(a)):
        raise ValueError("Invalid nested sampling log weights")
    w = np.exp(a - logsumexp(a))
    return w / w.sum()


def weighted_hyperparameters(model, results, timing, *, reweight=False):
    """Return one natural-scale row per nested sampling point and final masses.

    reweight=True is for a completed baseline run only. It adds one correction
    evaluation per retained point (equation 47). Check the diagnostics in df.attrs.
    """
    if (
        model.fingerprint() != timing["fingerprint"]
        or timing["mean_only"] != model.mean_only
    ):
        raise ValueError("Use the original model and timing from this run")
    if results.samples.shape != (len(results.logwt), model.ndim):
        raise ValueError("Result dimensions do not match model")
    if not np.isclose(results.logz[-1], timing["logz"], rtol=0, atol=1e-10):
        raise ValueError("Results and timing do not refer to the same run")
    if reweight and model.mean_only:
        raise ValueError(
            "This run already includes the correction. Do not apply it twice."
        )
    table = pd.DataFrame(np.asarray(results.samples).copy(), columns=model.theta_names)
    w = posterior_weights(results)
    a = np.array(results.logwt, dtype=float, copy=True)
    a -= logsumexp(a)
    ll = np.array(results.logl, dtype=float, copy=True)
    change = 0.0
    if reweight:
        correction = np.zeros(len(w))
        with threadpool_limits(limits=1, user_api="blas"):
            for m, theta in enumerate(results.samples):
                if np.isfinite(a[m]):
                    c = model.evaluate(theta, mean_only=True)
                    if not np.isclose(c.loglike_la, ll[m], rtol=1e-9, atol=1e-7):
                        raise ValueError(
                            "The original log likelihood differs from this model"
                        )
                    correction[m] = c.correction
        a += correction
        change = float(logsumexp(a))
        a -= change
        ll += correction
        table["weight_baseline"] = w
        table["correction"] = correction
    out = np.exp(a)
    out /= out.sum()
    table["log_likelihood"] = ll
    table["log_weight"] = a
    table["weight"] = out
    table.attrs.update(
        target="mean_only" if model.mean_only or reweight else "baseline",
        reweighted=bool(reweight),
        log_evidence=float(results.logz[-1] + change),
        run_log_evidence=float(results.logz[-1]),
        run_logzerr=float(results.logzerr[-1]),
        run_weight_ess=float(1 / (w @ w)),
        weight_ess=float(1 / (out @ out)),
        largest_weight=float(out.max()),
        n_points=len(out),
    )
    if reweight and (out @ out > 4 * (w @ w) or out.max() > 0.2):
        warnings.warn(
            "Reweighting concentrated the posterior mass. Check overlap or run mean_only=True directly.",
            RuntimeWarning,
            stacklevel=2,
        )
    return table


def _coordinate(name, x, rule):
    if callable(rule):
        vals = np.asarray(rule(x.copy()), float)
        label = getattr(rule, "__name__", "custom")
    else:
        label = rule
        with np.errstate(divide="ignore", invalid="ignore"):
            if rule == "log_precision":
                vals = -np.log(x)
            elif rule == "log":
                vals = np.log(x)
            elif rule == "identity":
                vals = x
            elif rule == "logit":
                vals = logit(x)
            elif rule == "logit_half":
                vals = logit(x / 2.0)
            else:
                raise ValueError(f"Unknown transformation {rule!r} for {name}")
    if vals.shape != x.shape or not np.isfinite(vals).all():
        raise ValueError(
            f"Invalid transformed values for {name}. Check transform and support."
        )
    return vals, label


def inla_design(model, table, *, order=None, transforms=None):
    """Produce only ordered internal coordinates and the posterior mass last.

    Variances map to -log(variance). A free a or rho requires a transform
    chosen to match your R latent model, including an explicit 'identity'
    if it uses the natural coordinate. Each callable takes one NumPy vector.
    """
    order = model.theta_names if order is None else tuple(order)
    if len(order) != model.ndim or set(order) != set(model.theta_names):
        raise ValueError(f"order must be a permutation of {model.theta_names}")
    rules = {key: "log_precision" for key in model.variance_names}
    if transforms is not None:
        rules.update(transforms)
    if set(rules) != set(order):
        raise ValueError(
            f"Choose transforms for all free spatial shapes. Missing {set(order) - set(rules)}. Unknown {set(rules) - set(order)}."
        )
    if not set(order + ("weight",)).issubset(table.columns):
        raise ValueError("Required hyperparameters or weights are missing")
    w = table["weight"].to_numpy(float)
    if (
        not np.isfinite(w).all()
        or (w < 0).any()
        or not np.isclose(w.sum(), 1.0, atol=1e-10, rtol=1e-10)
    ):
        raise ValueError("Supply finite normalized posterior weights")
    active = w > 0
    data = {}
    specification = []
    for i, name in enumerate(order, 1):
        col = f"theta_{i}_{name}"
        data[col], rule = _coordinate(
            name, table[name].to_numpy(float)[active], rules[name]
        )
        specification.append({"column": col, "source": name, "transform": rule})
    data["weight"] = w[active] / w[active].sum()
    design = pd.DataFrame(data)
    design.attrs["coordinates"] = specification
    return design


def _save_structure(model, folder):
    """Machine-readable model specification, without R code."""
    folder.mkdir()

    def save(name, matrix):
        mmwrite(
            str(folder / name),
            sp.coo_matrix(matrix),
            field="real",
            symmetry="general",
            precision=17,
        )

    save("F.mtx", model.F)
    if model.A.shape[0]:
        save("A.mtx", model.A)
    for i, K in enumerate(model.spatial.terms):
        save(f"K_spatial_{i}.mtx", K)
    for i, smooth in enumerate(model.splines.values(), 1):
        save(f"K_smooth_{i}.mtx", smooth.K)
    pd.DataFrame(
        {
            "spatial_column_1based": np.arange(1, model.spatial.g + 1),
            "region_id": model.spatial.ids,
        }
    ).to_csv(folder / "regions.csv", index=False)
    obs = pd.DataFrame(
        {
            "y": model.y,
            "offset": model.obs.offset,
            "spatial_column_1based": model.area + 1,
        }
    )
    if model.obs.trials is not None:
        obs["trials"] = model.obs.trials
    obs.to_csv(folder / "observations.csv", index=False, float_format="%.17g")


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Cannot serialize {type(o)}")


def export_inla(
    directory,
    model,
    results,
    timing,
    *,
    order=None,
    transforms=None,
    reweight=False,
    include_model=False,
    overwrite=False,
):
    """Write weighted_theta.csv, inla_design.csv and manifest.json. Return both tables.

    Optional include_model adds the actual data, design, penalties and constraints
    under structure/. Use a fresh directory for each run.
    """
    out = Path(directory)
    if out.exists() and not out.is_dir():
        raise NotADirectoryError(out)
    paths = [
        out / x for x in ("weighted_theta.csv", "inla_design.csv", "manifest.json")
    ]
    if (out / "structure").exists():
        raise FileExistsError(
            "An existing model structure is present. Use a fresh output directory."
        )
    if not overwrite and any(p.exists() for p in paths):
        raise FileExistsError(
            "Export exists. Choose another directory or set overwrite=True."
        )
    table = weighted_hyperparameters(model, results, timing, reweight=reweight)
    design = inla_design(model, table, order=order, transforms=transforms)
    spatial = model.spatial
    metadata = {
        "format": "geoadditive-laplace-1",
        "model_id": model.fingerprint(),
        "family": model.family,
        "response": model.response,
        "hyperparameters": model.theta_names,
        "prior_variances": {
            k: asdict(p) for k, p in zip(model.variance_names, model._vp)
        },
        "fixed_effects": model.beta_names,
        "beta_mean": model.beta_mean,
        "beta_sd": model.beta_sd,
        "mean_only": {
            "enabled": model.mean_only or bool(reweight),
            "terms": model.correction_terms,
            "zeta": model.zeta,
        },
        "spatial": {
            "kind": spatial.kind,
            "n_areas": spatial.g,
            "grid": spatial.shape,
            "grid_index_base": spatial.index_base,
            "islands": spatial.islands,
            "parameter": spatial.parameter,
            "fixed_value": spatial.fixed,
            "bounds": getattr(model.priors, str(spatial.sample_name) + "_bounds", None),
            "beta_shapes": getattr(
                model.priors, str(spatial.sample_name) + "_shape", None
            ),
            "constraint_count": spatial.A.shape[0],
            "precision": "(K_spatial_0 + parameter * K_spatial_1) / tau_gamma2"
            if spatial.parameter
            else "K_spatial_0 / tau_gamma2",
        },
        "spline_basis": model.spline_basis,
        "trend": model.trend,
        "rw2_penalty_multipliers": model.rw2_scales,
        "center_splines": model.center_splines,
        "smooths": [
            {
                "name": t.name,
                "degree": t.degree,
                "knot_vector": t.knots,
                "n_basis": t.B.shape[1],
                "first_column_1based": t.coef.start + 1,
                "penalty": f"K_smooth_{i}.mtx",
                "variance": "tau2_" + t.name,
            }
            for i, t in enumerate(model.splines.values(), 1)
        ],
        "spatial_first_column_1based": model.gamma.start + 1,
        "latent_order": "beta, smooth blocks as listed, spatial effects in region order",
        "n_constraints": model.A.shape[0],
        "column_count": model.gamma.stop,
        "contains_observations_and_design": bool(include_model),
        "offset_convention": "total offset, including log exposure, excluding beta means",
        "model_scaling": "unscaled penalties, no extra spatial or RW2 scale normalization",
        "design_columns": design.attrs["coordinates"],
        "weight_column": "weight",
        "weight_meaning": "final normalized posterior mass for user.expert",
        "design_points": len(design),
        "diagnostics": table.attrs,
        "sampler": timing["settings"],
        "versions": timing["versions"],
        "numerics": {
            "tol": model.tol,
            "epsilon": model.epsilon,
            "backend": model.backend,
            "likelihood_failures": timing["failures"],
        },
    }
    text = json.dumps(metadata, default=_jsonable, indent=2, allow_nan=False)
    out.mkdir(parents=True, exist_ok=True)
    if include_model:
        _save_structure(model, out / "structure")
    table.to_csv(paths[0], index=False, float_format="%.17g")
    design.to_csv(paths[1], index=False, float_format="%.17g")
    paths[2].write_text(text + "\n", encoding="utf-8")
    return table, design
