"""Weighted hyperparameter inference and memory-bounded reconstruction (Section 11)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logsumexp


def posterior_weights(results):
    """Normalized nested-sampling posterior weights, including the final live points."""
    logw = np.asarray(results.logwt, dtype=float)
    normalizer = logsumexp(logw)
    if logw.ndim != 1 or len(logw) != len(results.samples) or not np.isfinite(normalizer):
        raise ValueError("Invalid Dynesty weights")
    w = np.exp(logw - normalizer)
    return w / w.sum()


def summarize_theta(model, results, level=0.95):
    """Weighted marginal moments and equal-tail credible limits on the reported scales."""
    if not 0 < level < 1:
        raise ValueError("level must lie in (0,1)")
    w = posterior_weights(results)
    tail = (1.0 - level) / 2.0
    rows = []
    for name, x in zip(model.theta_names, results.samples.T, strict=True):
        mean = float(w @ x)
        order = np.argsort(x)
        cdf = np.cumsum(w[order])
        cdf[-1] = 1.0
        lo, median, hi = x[order[np.searchsorted(cdf, [tail, 0.5, 1.0 - tail])]]
        rows.append((name, mean, np.sqrt(w @ ((x - mean) ** 2)), lo, median, hi))
    return pd.DataFrame(
        rows, columns=["parameter", "mean", "sd", "lower", "median", "upper"]
    ).set_index("parameter")


def _positive_integer(n):
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("Use a positive integer count")


def _points(results, n_theta, seed):
    """All positive weights, or a systematic resample for cheaper post-processing."""
    w = posterior_weights(results)
    if n_theta is not None:
        _positive_integer(n_theta)
        u = (np.arange(n_theta) + np.random.default_rng(seed).random()) / n_theta
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        w = np.bincount(np.searchsorted(cdf, u, side="right"), minlength=len(w)) / n_theta
    for i in np.flatnonzero(w > 0):
        yield results.samples[i], w[i]


def posterior_mean(model, results, *, n_theta=None, seed=2026):
    """Eq. 97. Return the mean of x. Use model.components(x) to obtain the fitted effects."""
    mean = np.zeros(model.N)
    for theta, w in _points(results, n_theta, seed):
        mean += w * model.conditional(theta).mean
    return mean


def latent_moments(model, results, indices=None, *, n_theta=None, seed=2026, batch_size=8):
    """Eq. 99 for selected coordinates (default beta). Includes conditional uncertainty.

    Use simulation for a very large number of requested indices. This function
    performs one forward solve per requested coordinate per selected theta.
    """
    idx = np.arange(model.p) if indices is None else np.atleast_1d(indices)
    mean = np.zeros(len(idx))
    within = np.zeros(len(idx))
    between = np.zeros(len(idx))
    mass = 0.0
    for theta, w in _points(results, n_theta, seed):
        c = model.conditional(theta)
        within += w * c.variances(idx, batch_size=batch_size)
        delta = c.mean[idx] - mean
        mass += w
        mean += (w / mass) * delta
        between += w * delta * (c.mean[idx] - mean)
    index = model.beta_names if indices is None else idx
    return pd.DataFrame(
        {
            "mean": mean,
            "sd": np.sqrt(np.maximum(0, (within + between) / mass)),
            "within_variance": within / mass,
            "between_variance": between / mass,
        },
        index=index,
    )


def iter_latent_draws(model, results, n_draws, *, seed=2026, group=True):
    """Yield equally weighted joint draws. Reuse factors for repeated theta indices.

    Grouping sorts the chosen indices. Use group=False for iid order or to
    stop the iterator early. Consume each draw before refactorizing the same model.
    """
    _positive_integer(n_draws)
    w = posterior_weights(results)
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(w), size=n_draws, p=w)
    if group:
        ids.sort()
    last = -1
    for i in ids:
        if i != last:
            c = model.conditional(results.samples[i])
            last = i
        yield c.draw(rng)


def draw_moments(model, results, n_draws, *, seed=2026):
    """Online Monte Carlo means and SDs of the entire latent vector and joint predictor."""
    if n_draws < 2:
        raise ValueError("At least two draws are required for sample standard deviations")
    mx, sx = np.zeros(model.N), np.zeros(model.N)
    my, sy = np.zeros(model.n), np.zeros(model.n)
    for n, x in enumerate(iter_latent_draws(model, results, n_draws, seed=seed), 1):
        eta = model.Z @ x
        dx = x - mx
        mx += dx / n
        sx += dx * (x - mx)
        dy = eta - my
        my += dy / n
        sy += dy * (eta - my)
    return {
        "latent_mean": mx,
        "latent_sd": np.sqrt(sx / (n - 1)),
        "eta_mean": my,
        "eta_sd": np.sqrt(sy / (n - 1)),
    }
