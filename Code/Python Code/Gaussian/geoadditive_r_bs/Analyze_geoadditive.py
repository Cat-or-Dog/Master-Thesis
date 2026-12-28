"""Independent entry points for the geoadditive package.

Import this module in a notebook or VS Code interactive session. No data are
read and no sampling is started at import. See the example cells at the end.
Run `python run_geoadditive_flexible.py --help` for optional CLI usage.
"""
# %% 1. Paths and imports (edit defaults if desired)
from pathlib import Path
import argparse
import importlib
import inspect
import sys

import numpy as np
import pandas as pd

MAIN_CODE_DIR = Path(r"G:\Master_Thesis_Python\Final\geoadditive_r_bs\geoadditive")
DATA_PATH = Path(r"G:\Master Thesis Bayes\R Data\Geoaditive Gaussian"
                 r"\Geoadditive_Gaussian_35x30_1nonlinear.csv")
OUT_DIR = Path(r"G:\Master_Thesis_Python\ThesisFiles\Results\Jitter_Kriging\1nonlinear")
RUN_NAME = "geoadditive_ns_35x30"
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()


def configure_package(code_dir=None):
    """Accept either the geoadditive directory itself or its parent.

    Call before importing geoadditive. Restart Python to change package versions.
    """
    base = Path(MAIN_CODE_DIR if code_dir is None else code_dir)
    candidates = (base, base / "geoadditive_ns", HERE, HERE / "geoadditive_ns")
    if code_dir is not None:
        candidates = candidates[:2]  # Never silently ignore an explicit path.
    for folder in candidates:
        parent = folder.parent if (folder.name == "geoadditive" and
                                   (folder / "__init__.py").is_file()) else folder
        target = parent / "geoadditive" / "__init__.py"
        if target.is_file():
            loaded = sys.modules.get("geoadditive")
            if loaded is not None and Path(loaded.__file__).resolve() != target.resolve():
                raise RuntimeError("Another geoadditive package is loaded; restart Python first.")
            sys.path.insert(0, str(parent.resolve()))
            return importlib.import_module("geoadditive")
    if code_dir is not None:
        raise FileNotFoundError(f"No geoadditive package found under {base}")
    return importlib.import_module("geoadditive")  # Also supports an installed package.


def _api():
    if "geoadditive" in sys.modules:
        return sys.modules["geoadditive"]
    return configure_package()


# %% 2. Data, priors and model construction

def read_data(path=None, **kwargs):
    """Load a CSV only when requested; alternatively supply your own DataFrame."""
    return pd.read_csv(DATA_PATH if path is None else path, **kwargs)


def make_priors(*, beta_mean=0.0, beta_sd=5.0, noise=None, smooth=None,
                spatial=None, a_bounds=(0.01, 1.99), a_shape=(1.0, 1.0)):
    """Original log-uniform variance priors, individually replaceable."""
    api = _api()
    default = api.VariancePrior.log_uniform(1e-4, 10)
    return api.Priors(beta_mean=beta_mean, beta_sd=beta_sd,
                      noise=default if noise is None else noise,
                      smooth=default if smooth is None else smooth,
                      spatial=default if spatial is None else spatial,
                      a_bounds=a_bounds, a_shape=a_shape)


def build_model(df, *, grid_shape=(35, 30), spatial=None, region=("row", "col"),
                index_base=1, fixed_a=None, response="Y", linear=("x1", "x2"),
                nonlinear=("x2",), n_basis=None, n_knots=None, degree=3,
                spline_basis=None, center_splines=None, priors=None,
                epsilon=1e-7, jitter="absolute", order="amd", stabilize="auto"):
    """Build a model without fitting. Default basis count is 27, degree 3.

    n_basis and degree accept scalars, sequences or dictionaries (per smooth).
    n_knots is an alternative to n_basis for the clamped R bs() convention
    only; it counts distinct knot positions INCLUDING both boundaries.
    Pass grid_shape=None to infer dimensions from the coordinate columns.
    Supply spatial=Spatial.from_... and region='id' for irregular geography.
    spline_basis/center_splines are forwarded only if explicitly supplied,
    because earlier model.py versions do not support these arguments.
    """
    api = _api()
    nonlinear = (nonlinear,) if isinstance(nonlinear, str) else tuple(nonlinear)
    if n_basis is not None and n_knots is not None:
        raise ValueError("Specify n_basis OR n_knots, not both.")
    if n_knots is not None:
        if spline_basis != "r_bs":
            raise ValueError("n_knots conversion requires spline_basis='r_bs'.")
        def per_term(value):
            if isinstance(value, dict):
                if set(value) != set(nonlinear):
                    raise ValueError("Spline dictionary keys must match nonlinear names.")
                return [value[name] for name in nonlinear]
            return [value] * len(nonlinear) if np.isscalar(value) else list(value)
        knots, degrees = per_term(n_knots), per_term(degree)
        if (len(knots) != len(nonlinear) or len(degrees) != len(nonlinear) or
                any(not isinstance(k, (int, np.integer)) or k < 2 for k in knots) or
                any(not isinstance(d, (int, np.integer)) or d < 1 for d in degrees)):
            raise ValueError("Supply integer knots >= 2 and degrees >= 1 for each smooth.")
        n_basis = dict(zip(nonlinear, [k + d - 1 for k, d in zip(knots, degrees)]))
    if n_basis is None:
        n_basis = 27
    if spatial is None:
        if grid_shape is None:
            if not isinstance(region, tuple) or len(region) != 2:
                raise ValueError("Grid inference requires region=(row_column, col_column).")
            rc = df.loc[:, list(region)].to_numpy(dtype=float)
            if (not len(rc) or not np.isfinite(rc).all() or
                    (rc < index_base).any() or (rc != np.floor(rc)).any()):
                raise ValueError("Invalid grid coordinates.")
            grid_shape = tuple((rc.max(axis=0) - index_base + 1).astype(int))
        spatial = api.Spatial.grid(*grid_shape, index_base=index_base, fixed_a=fixed_a)
    options = dict(df=df, spatial=spatial, region=region, response=response,
                   linear=linear, nonlinear=nonlinear, n_basis=n_basis, degree=degree,
                   priors=make_priors() if priors is None else priors,
                   epsilon=epsilon, jitter=jitter, order=order, stabilize=stabilize)
    signature = inspect.signature(api.GeoadditiveModel)
    for name, value in (("spline_basis", spline_basis), ("center_splines", center_splines)):
        if value is not None:
            if name not in signature.parameters:
                raise TypeError(f"Installed model.py does not support {name}. "
                                "Use the updated R-compatible package or omit this option.")
            options[name] = value
    return api.GeoadditiveModel(**options)


# %% 3. Fitting and result storage

def fit_model(model, *, sampler="static", output_dir=None, resume="auto",
              nlive=600, dlogz=0.01, bound="multi", sample="rslice", seed=2026,
              checkpoint_every=300, **sampler_options):
    """Return (results, timing). Save/checkpoint only when output_dir is given.

    resume='auto' continues an existing checkpoint, True requires one, False
    requires a fresh directory. No checkpoint is overwritten by a fresh run.
    Extra sampler options are passed directly to geoadditive.run_nested.
    """
    api = _api()
    if resume not in ("auto", True, False):
        raise ValueError("resume must be 'auto', True or False")
    checkpoint = None
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        checkpoint = out / "sampler.save"
        if not checkpoint.is_file() and (out / "results.pkl").exists():
            raise FileExistsError("Saved fit exists without checkpoint; load it or choose a new directory.")
        if resume is False and checkpoint.exists():
            raise FileExistsError("Checkpoint exists; resume it or choose a new directory.")
    continuing = checkpoint is not None and checkpoint.is_file()
    if resume is True and not continuing:
        raise FileNotFoundError("resume=True requires an existing checkpoint.")
    results, timing = api.run_nested(
        model, sampler=sampler, nlive=nlive, dlogz=dlogz, bound=bound,
        sample=sample, seed=seed, checkpoint_file=checkpoint,
        checkpoint_every=checkpoint_every, resume=continuing, **sampler_options)
    if output_dir is not None:
        save_fit(model, results, timing, output_dir)
    return results, timing


def fit_static(model, *, nlive=600, **kwargs):
    return fit_model(model, sampler="static", nlive=nlive, **kwargs)


def fit_dynamic(model, *, nlive=300, nlive_batch=300, n_effective=5000, **kwargs):
    return fit_model(model, sampler="dynamic", nlive=nlive,
                     nlive_batch=nlive_batch, n_effective=n_effective, **kwargs)


def save_fit(model, results, timing, output_dir):
    """Save a completed fit and hyperparameter summary explicitly."""
    api = _api()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    api.save_results(out / "results.pkl", model, results, timing)
    api.summarize_theta(model, results).to_csv(out / "hyperparameters.csv")
    return out / "results.pkl"


def load_fit(path):
    """Return model, results, timing from a results file or directory."""
    path = Path(path)
    return _api().load_results(path / "results.pkl" if path.is_dir() else path)


def resume_fit(checkpoint_file, *, output_dir=None, checkpoint_every=300, print_progress=True):
    """Resume without reconstructing the model or rereading the CSV."""
    model, results, timing = _api().resume_nested(
        checkpoint_file, checkpoint_every=checkpoint_every, print_progress=print_progress)
    if output_dir is not None:
        save_fit(model, results, timing, output_dir)
    return model, results, timing


# %% 4. Independent diagnostics and posterior reconstruction

def check_model(model, theta=None, *, epsilons=None):
    """Check likelihood/constraints at a named or ordered theta vector.

    If theta is omitted, use the prior median of each hyperparameter.
    """
    if theta is None:
        theta = model.prior_transform(np.full(model.ndim, 0.5))
    elif isinstance(theta, dict):
        if set(theta) != set(model.theta_names):
            raise ValueError(f"Supply exactly these hyperparameters: {model.theta_names}")
        theta = [theta[name] for name in model.theta_names]
    theta = np.asarray(theta, dtype=float)
    c = model.conditional(theta)
    report = dict(theta=pd.Series(theta, index=model.theta_names), loglike=c.loglike,
                  mean=c.mean.copy(), constraint_error=c.constraint_error)
    if epsilons is not None:
        report["sensitivity"] = model.sensitivity(theta, epsilons=epsilons)
    return report


def summarize_fit(model, results, timing=None, *, level=0.95, verbose=True):
    """Summarize hyperparameters/evidence without reconstructing latent effects."""
    theta = _api().summarize_theta(model, results, level=level)
    logz, logzerr = float(results.logz[-1]), float(results.logzerr[-1])
    if verbose:
        print(f"ln Z = {logz:.4f} ± {logzerr:.4f}")
        print(theta)
        if timing is not None:
            for key in ("like_calls", "seconds_per_like", "failures", "wall_seconds"):
                if key in timing:
                    print(f"{key}: {timing[key]}")
    return {"theta_summary": theta, "logz": logz, "logzerr": logzerr}


def recover_effects(model, results, *, output_dir=None, center=True, n_theta=None, seed=2026):
    """Fast posterior means only, using the model's own centering convention."""
    latent = _api().posterior_mean(model, results, n_theta=n_theta, seed=seed)
    post = model.components(latent, center=center)
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        post["beta"].to_csv(out / "beta_mean.csv", index_label="parameter")
        post["regions"].to_csv(out / "spatial_mean.csv", index=False)
        post["observations"].to_csv(out / "fitted_effects.csv", index=False)
        for name, b in post["b"].items():
            np.savetxt(out / f"b_mean_{name}.csv", b, header="mean", comments="")
    return post


def analyze_fit(model, results, *, df=None, timing=None, output_dir=None,
                n_draws=4000, seed=2026, level=0.95, n_grid=200, center=True,
                plots=True, diagnostics=True, show=False, **analysis_options):
    """Full analysis for any static, dynamic or reloaded fit; lazy import."""
    _api()
    from geoadditive.analyze import analyze_run
    return analyze_run(model, results, df=df, timing=timing, output_dir=output_dir,
                       n_draws=n_draws, seed=seed, level=level, n_grid=n_grid,
                       center=center, plots=plots, diagnostics=diagnostics,
                       show=show, **analysis_options)


# %% 5. Optional command-line interface (no fitting on import)
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-dir", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--output-dir", type=Path, help="Output directory (defaults to the saved fit directory when loading)")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--sampler", choices=("static", "dynamic", "both"))
    action.add_argument("--load", type=Path, help="Saved results file or directory")
    action.add_argument("--check-only", action="store_true")
    parser.add_argument("--grid", type=int, nargs=2, default=None, metavar=("ROWS", "COLS"))
    parser.add_argument("--n-basis", type=int, default=27)
    parser.add_argument("--degree", type=int, default=3)
    parser.add_argument("--spline-basis", choices=("r_bs",))
    parser.add_argument("--center-splines", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--nlive-static", type=int, default=600)
    parser.add_argument("--nlive-dynamic", type=int, default=300)
    parser.add_argument("--nlive-batch", type=int, default=300)
    parser.add_argument("--n-effective", type=int, default=5000)
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--n-draws", type=int, default=4000)
    args = parser.parse_args(argv)
    configure_package(args.code_dir)
    if args.load:
        model, results, timing = load_fit(args.load)
        df = read_data(args.csv) if args.csv is not None else None
        out = args.output_dir or (args.load if args.load.is_dir() else args.load.parent)
        fits = [(model, results, timing, out)]
    else:
        df = read_data(args.csv)
        model = build_model(df, grid_shape=args.grid, n_basis=args.n_basis,
                            degree=args.degree, spline_basis=args.spline_basis,
                            center_splines=args.center_splines)
        if args.check_only:
            report = check_model(model, epsilons=(1e-5, 1e-6, 1e-7, 1e-8))
            print(report["theta"], "\nloglike:", report["loglike"],
                  "\nconstraint error:", report["constraint_error"],
                  "\n", report["sensitivity"])
            return report
        fits = []
        base_out = args.output_dir or OUT_DIR / RUN_NAME
        if args.sampler in ("static", "both"):
            out = base_out / f"static_nlive_{args.nlive_static}"
            results, timing = fit_static(model, nlive=args.nlive_static, output_dir=out)
            fits.append((model, results, timing, out))
        if args.sampler in ("dynamic", "both"):
            out = base_out / f"dynamic_nlive_{args.nlive_dynamic}_batch_{args.nlive_batch}"
            results, timing = fit_dynamic(model, nlive=args.nlive_dynamic,
                nlive_batch=args.nlive_batch, n_effective=args.n_effective, output_dir=out)
            fits.append((model, results, timing, out))
    for model, results, timing, out in fits:
        summarize_fit(model, results, timing)
        if args.recover:
            recover_effects(model, results, output_dir=out)
        if args.analyze:
            analyze_fit(model, results, df=df, timing=timing,
                        output_dir=out / "analysis", n_draws=args.n_draws)
    return fits


# %% 6. Example interactive commands (uncomment only the cells you need)
# df = read_data()
# model = build_model(df, grid_shape=(35, 30), n_basis=27, degree=3)
# STATIC_DIR = OUT_DIR / RUN_NAME / "static_nlive_600"
# DYNAMIC_DIR = OUT_DIR / RUN_NAME / "dynamic_nlive_300_batch_300"
# %% Check only
# check = check_model(model, epsilons=(1e-5, 1e-6, 1e-7, 1e-8))
# %% Static fit only
# results_static, timing_static = fit_static(model, output_dir=STATIC_DIR)
# %% Dynamic fit only
# results_dynamic, timing_dynamic = fit_dynamic(model, output_dir=DYNAMIC_DIR)
# %% Reload without fitting
# model, results, timing = load_fit(STATIC_DIR)
# %% Summary only
# summary = summarize_fit(model, results, timing)
# %% Posterior means only
# post = recover_effects(model, results, output_dir=STATIC_DIR)
# %% Full analysis only
# analysis = analyze_fit(model, results, df=df, timing=timing,
#                        output_dir=STATIC_DIR / "analysis", n_draws=4000)


# %% CLI entry point. Skip when running cells in an IPython/VS Code kernel.
if __name__ == "__main__" and "ipykernel" not in sys.modules:
    main()
