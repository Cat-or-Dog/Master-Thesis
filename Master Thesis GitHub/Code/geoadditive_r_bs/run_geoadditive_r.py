"""Fit the R simulation using clamped B-splines and an unscaled RW2 prior.

In CMD, run python run_geoadditive_r.py --check-only to inspect the design.
Run python run_geoadditive_r.py to fit. Select your simulated CSV each time.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from geoadditive import (
    GeoadditiveModel,
    Priors,
    Spatial,
    VariancePrior,
    run_nested,
    save_results,
    summarize_theta,
)
from geoadditive.recovery import check_curves, reconstruct

# %% 1. Edit settings here if needed. None opens a file picker.
DATA_PATH = None  # Or use Path(r"G:\MyFolder\simulation.csv")
OUT_DIR = Path(__file__).resolve().parent / "results_r_bs"
RUN_NAME = "r_cubic_27"  # Choose a fresh name after changing model or sampler settings.

response = "Y"
linear = ("x1", "x2")
nonlinear = ("x2",)  # Keep the trailing comma for one smooth.
grid_shape = None  # Read the maximum one-based row and col, or set (n_rows, n_cols).

n_knots = 25  # Distinct positions including both endpoints in the R script.
degree = 3
n_basis = n_knots + degree - 1  # 27 columns in splines::bs(intercept=TRUE).
center_splines = True  # R uses beta2*x2 + (B*b - mean(B*b)).
epsilon = 1e-7

priors = Priors(
    beta_mean=0.0,
    beta_sd=5.0,
    noise=VariancePrior.log_uniform(1e-4, 1e3),
    smooth=VariancePrior.log_uniform(1e-4, 1e3),
    spatial=VariancePrior.log_uniform(1e-4, 1e3),
    a_bounds=(0.01, 1.99),
)

sampler = "static"  # "static", "dynamic", or "both"
nlive_static = 1000
nlive_dynamic = 300
nlive_batch = 300
n_effective = 5000
dlogz = 0.01
seed = 2026
checkpoint_every = 60  # Seconds. Rerun unchanged to resume.


# %% 2. File selection and model construction
def select_csv():
    if DATA_PATH is not None:
        return Path(DATA_PATH)
    try:
        import tkinter as tk
        from tkinter.filedialog import askopenfilename
    except ImportError:
        tk = None
    if tk is not None:
        try:
            root = tk.Tk()
            root.withdraw()
            try:
                path = askopenfilename(
                    parent=root,
                    title="Select the R data CSV with Y, row, col, x1 and x2",
                    filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
                )
            finally:
                root.destroy()
            if not path:
                raise SystemExit("No file selected.")
            return Path(path)
        except tk.TclError:
            pass
    return Path(input("Paste your simulation CSV path and press Enter > ").strip().strip('"'))


def build_model(df):
    missing = {response, "row", "col", *linear, *nonlinear}.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)}. Select the simulated data CSV.")
    if grid_shape is None:
        rc = df[["row", "col"]].to_numpy(dtype=float)
        if not np.isfinite(rc).all() or (rc < 1).any() or (rc != np.floor(rc)).any():
            raise ValueError("Expected positive, one-based integer row and col values.")
        nr, nc = map(int, rc.max(axis=0))
    else:
        nr, nc = grid_shape
    spatial = Spatial.grid(n_rows=nr, n_cols=nc, index_base=1)
    return GeoadditiveModel(
        df=df,
        spatial=spatial,
        region=("row", "col"),
        response=response,
        linear=linear,
        nonlinear=nonlinear,
        n_basis=n_basis,
        degree=degree,
        spline_basis="r_bs",
        center_splines=center_splines,
        priors=priors,
        epsilon=epsilon,
        jitter="absolute",
    )


# %% 3. Sampling, checkpoints and posterior summaries
def fit(model, df, csv_path, kind, diagnostics):
    if kind == "static":
        label = f"static_nlive_{nlive_static}"
        options = {"nlive": nlive_static}
    elif kind == "dynamic":
        label = f"dynamic_nlive_{nlive_dynamic}_batch_{nlive_batch}"
        options = {"nlive": nlive_dynamic, "nlive_batch": nlive_batch, "n_effective": n_effective}
    else:
        raise ValueError('Choose "static", "dynamic" or "both" for sampler.')
    out = OUT_DIR / csv_path.stem / RUN_NAME / label
    out.mkdir(parents=True, exist_ok=True)
    check = out / "sampler.save"
    if (out / "results.pkl").exists() and not check.is_file():
        raise FileExistsError("A fit is already present without a checkpoint. Change RUN_NAME.")
    print(f"\n{kind} output folder\n{out}", flush=True)
    results, timing = run_nested(
        model,
        sampler=kind,
        dlogz=dlogz,
        bound="multi",
        sample="rslice",
        seed=seed,
        checkpoint_file=check,
        checkpoint_every=checkpoint_every,
        resume=check.is_file(),
        **options,
    )
    save_results(out / "results.pkl", model, results, timing)
    if not diagnostics.empty:
        diagnostics.to_csv(out / "spline_check.csv")
    theta = summarize_theta(model, results)
    theta.to_csv(out / "hyperparameters.csv")
    print(f"\nln Z = {timing['logz']:.4f} +/- {timing['logzerr']:.4f}")
    print(f"Likelihood calls = {timing['like_calls']}, failures = {timing['failures']}")
    print("\nHyperparameters and 95% credible intervals\n", theta.to_string())
    print("\nReconstructing the integrated effects from the weighted samples...", flush=True)
    beta = reconstruct(model, results, df, out)
    print("\nFixed effects and 95% credible intervals\n", beta.to_string())
    print("\nSaved the fit and summaries in", out)
    return results, timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", help="Optional path to the R simulation CSV")
    parser.add_argument("--check-only", action="store_true", help="Inspect the spline and exit")
    args = parser.parse_args()
    csv_path = args.csv or select_csv()
    df = pd.read_csv(csv_path)
    model = build_model(df)
    print(f"\n{csv_path.name}   n = {len(df)}   grid = {model.spatial.shape}")
    print("Fixed effects", model.beta_names)
    print("Hyperparameters", model.theta_names)
    extra = {c[10:] for c in df.columns if c.startswith("nonlinear_")} - set(nonlinear)
    if extra:
        print(f"Warning, extra simulated curves {sorted(extra)} are outside this model.")
    print(f"R bs()   m = {n_basis}   degree = {degree}   centered = {center_splines}")
    diagnostics = check_curves(model, df)
    if diagnostics.empty:
        print("No matching simulated effect available for the check.")
    else:
        print("\nNoiseless check using the model design, separate from the fit to Y")
        print(diagnostics.to_string(float_format=lambda z: f"{z:.7g}"))
        print("A nonzero offset can indicate a different centering convention.")
        print("Roughness is the realized mean squared second difference.")
    if args.check_only:
        print("Finished checking. No sampling or file writes.")
        return
    for kind in ("static", "dynamic") if sampler == "both" else (sampler,):
        fit(model, df, csv_path, kind, diagnostics)


if __name__ == "__main__":
    main()
