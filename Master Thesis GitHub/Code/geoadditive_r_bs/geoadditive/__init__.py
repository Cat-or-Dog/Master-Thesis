"""Marginal Gaussian geoadditive fitting with scikit-sparse 0.5.0 and Dynesty 3.2.0."""

from importlib.metadata import version

for _package, _expected in (("scikit-sparse", "0.5.0"), ("dynesty", "3.2.0")):
    if version(_package) != _expected:
        raise ImportError(f"Install {_package}=={_expected}. Found {version(_package)}.")

from .model import Conditional, GeoadditiveModel, NumericalError
from .posterior import (
    draw_moments,
    iter_latent_draws,
    latent_moments,
    posterior_mean,
    posterior_weights,
    summarize_theta,
)
from .priors import Priors, VariancePrior
from .sampling import load_results, resume_nested, run_nested, save_results
from .spatial import Spatial

__all__ = [
    "Conditional",
    "GeoadditiveModel",
    "NumericalError",
    "Priors",
    "Spatial",
    "VariancePrior",
    "draw_moments",
    "iter_latent_draws",
    "latent_moments",
    "load_results",
    "posterior_mean",
    "posterior_weights",
    "resume_nested",
    "run_nested",
    "save_results",
    "summarize_theta",
]
