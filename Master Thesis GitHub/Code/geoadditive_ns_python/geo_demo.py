"""Small runnable example. Import run_example from a notebook or a Python session."""

from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd

from geoadditive_laplace import (
    GeoadditiveModel,
    Priors,
    Spatial,
    VariancePrior,
    export_inla,
    run_nested,
    save_results,
)


def make_data(nr=5, nc=4, seed=2026):
    """One low-count observation per grid cell, deliberately shuffled."""
    rng = np.random.default_rng(seed)
    n = nr * nc
    index = np.arange(n)
    row, col = 1 + index % nr, 1 + index // nr
    x1, x2 = rng.normal(size=n), rng.uniform(-1, 1, n)
    exposure = rng.uniform(0.6, 1.4, n)
    field = 0.12 * (row - row.mean()) + 0.15 * (col - col.mean())
    eta = -0.5 + 0.4 * x1 + 0.65 * np.sin(np.pi * x2) + field
    df = pd.DataFrame(
        {
            "row": row,
            "col": col,
            "x1": x1,
            "x2": x2,
            "E": exposure,
            "Y": rng.poisson(exposure * np.exp(eta)),
        }
    )
    return df.iloc[rng.permutation(n)].reset_index(drop=True)


def example_model(mean_only=True, kind="icar"):
    """Build the same example for any of the built-in grid structures."""
    return GeoadditiveModel(
        make_data(),
        response="Y",
        family="poisson",
        exposure="E",
        region=("row", "col"),
        spatial=Spatial.grid(5, 4, kind=kind),
        linear=("x1", "x2"),
        nonlinear=("x2",),
        n_basis=6,
        degree=3,
        priors=Priors(
            beta_sd=2.0,
            smooth=VariancePrior.half_normal_sd(1.0),
            spatial=VariancePrior.half_normal_sd(1.0),
        ),
        mean_only=mean_only,
    )


def run_example(directory=None, *, mean_only=True):
    """Run an ICAR demonstration. Return the folder and two hyperparameter tables.

    If no path is specified, create a unique folder in the working directory.
    Use a fresh directory whenever a path is supplied.
    """
    if directory is None:
        directory = mkdtemp(prefix="geo_demo_", dir=Path.cwd())
    out = Path(directory).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use an empty example folder or leave directory unset.")
    model = example_model(mean_only=mean_only)
    # Light settings for a workflow check. Increase nlive and tighten dlogz
    # when studying the posterior and checking repeatability.
    results, timing = run_nested(
        model,
        sampler="static",
        nlive=40,
        dlogz=0.6,
        sample="unif",
        seed=2026,
        print_progress=False,
        checkpoint_file=out / "dynesty.save",
    )
    save_results(out / "results.pkl", model, results, timing)
    # Here we assume an external model whose log precisions are ordered
    # smooth first and spatial second. Verify the order for your own model.
    theta, design = export_inla(
        out / "inla",
        model,
        results,
        timing,
        order=("tau2_x2", "tau_gamma2"),
        include_model=True,
    )
    print("Output folder", out)
    print("Log evidence estimate", round(timing["logz"], 4))
    print("Likelihood evaluations", timing["like_calls"])
    print("Sum of posterior weights", design["weight"].sum())
    return out, theta, design


if __name__ == "__main__":
    run_example()
