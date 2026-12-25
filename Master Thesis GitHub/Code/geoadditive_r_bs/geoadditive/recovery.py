"""Compare saved R effects with the fitted spline design and summarize a fit."""

import numpy as np
import pandas as pd
from scipy.linalg import null_space
from scipy.optimize import brentq
from scipy.special import ndtr

from .posterior import posterior_weights


def check_curves(model, df):
    """Project the saved total effects onto the actual model design.

    The saved effects are used only here and for post-fit comparisons. The
    diagnostic offset allows for either centering convention in the CSV.
    """
    rows = []
    for name, term in model.splines.items():
        target = "nonlinear_" + name
        if target not in df:
            continue
        effect = df[target].to_numpy(dtype=float)
        if not np.isfinite(effect).all():
            print(f"Skipping {target} because it contains missing values.")
            continue
        x = model.Z[:, term.slope].toarray().ravel()
        basis = model.Z[:, term.coef]
        V = null_space(term.constraint.toarray())
        design = np.column_stack((np.ones(model.n), x, basis @ V))
        coeff, _, rank, _ = np.linalg.lstsq(design, effect, rcond=None)
        if rank < design.shape[1]:
            print(f"The data cannot identify a unique slope for {name} in this check.")
            continue
        b = V @ coeff[2:]
        rmse = float(np.sqrt(np.mean((effect - design @ coeff) ** 2)))
        roughness = float(np.mean(np.diff(b, n=2) ** 2))
        rows.append((name, term.m, term.degree, coeff[1], rmse, roughness, coeff[0]))
    return pd.DataFrame(
        rows, columns=["term", "m", "degree", "slope", "RMSE", "roughness", "offset"]
    ).set_index("term")


def _mixture_quantiles(weights, mu, scales):
    lo, hi = np.min(mu - 10 * scales), np.max(mu + 10 * scales)

    def quantile(p):
        return brentq(lambda z: weights @ ndtr((z - mu) / scales) - p, lo, hi)

    return quantile(0.025), quantile(0.5), quantile(0.975)


def _beta_summary(names, weights, means, variances):
    # Each hyperparameter gives a univariate conditional Gaussian for each
    # coefficient. Invert the CDF of this weighted mixture for equal-tail limits.
    rows = []
    for name, mu, var in zip(names, means.T, variances.T, strict=True):
        mean = float(weights @ mu)
        sd = float(np.sqrt(weights @ (var + (mu - mean) ** 2)))
        scales = np.sqrt(var)
        if not np.all(scales > 0):
            raise ArithmeticError(f"Nonpositive conditional variance for {name}")
        rows.append((name, mean, sd, *_mixture_quantiles(weights, mu, scales)))
    return pd.DataFrame(
        rows, columns=["parameter", "mean", "sd", "lower", "median", "upper"]
    ).set_index("parameter")


def reconstruct(model, results, df, folder):
    """One pass over weighted points. Store only fixed-effect moments per point."""
    w = posterior_weights(results)
    keep = np.flatnonzero(w > 0)
    latent = np.zeros(model.N)
    indices = np.arange(model.p)
    means = np.empty((len(keep), model.p))
    variances = np.empty_like(means)
    for i, j in enumerate(keep):
        c = model.conditional(results.samples[j])
        latent += w[j] * c.mean
        means[i] = c.mean[: model.p]
        variances[i] = c.variances(indices)
    beta = _beta_summary(model.beta_names, w[keep], means, variances)
    beta.to_csv(folder / "beta_summary.csv")
    beta[["mean"]].to_csv(folder / "beta_mean.csv")
    parts = model.components(latent)
    parts["regions"].to_csv(folder / "spatial_mean.csv", index=False)
    effects = parts["observations"]
    for col in ("ID", "row", "col", *model.beta_names[1:]):
        if col in df and col not in effects:
            effects[col] = df[col].to_numpy()
    for name, b in parts["b"].items():
        pd.DataFrame({"mean": b}).to_csv(folder / f"b_mean_{name}.csv", index=False)
        truth = "nonlinear_" + name
        if truth in df:
            effects[truth] = df[truth].to_numpy()
            delta = effects["total_" + name].to_numpy() - effects[truth].to_numpy(float)
            print(f"{name} total effect RMSE = {np.sqrt(np.mean(delta**2)):.6g}")
    effects.to_csv(folder / "fitted_effects.csv", index=False)
    return beta
