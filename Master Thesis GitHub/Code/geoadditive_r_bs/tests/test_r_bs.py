"""Verify R's uniform, clamped bs() specification and posterior recovery."""

import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from geoadditive import GeoadditiveModel, Spatial, latent_moments, posterior_mean
from geoadditive.recovery import check_curves, reconstruct
from scipy.linalg import block_diag, null_space


def clamped(x, positions, degree):
    """Direct Cox-de Boor recursion, independent of the SciPy implementation."""
    lo, hi = x.min(), x.max()
    knots = np.r_[
        np.repeat(lo, degree + 1), np.linspace(lo, hi, positions)[1:-1], np.repeat(hi, degree + 1)
    ]
    z = ((x[:, None] >= knots[:-1]) & (x[:, None] < knots[1:])).astype(float)
    for k in range(1, degree + 1):
        nxt = np.zeros((len(x), z.shape[1] - 1))
        for j in range(nxt.shape[1]):
            left = knots[j + k] - knots[j]
            right = knots[j + k + 1] - knots[j + 1]
            if left:
                nxt[:, j] += z[:, j] * (x - knots[j]) / left
            if right:
                nxt[:, j] += z[:, j + 1] * (knots[j + k + 1] - x) / right
        z = nxt
    z[x == hi, -1] = 1.0
    return z


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_known_slope_and_increments(degree):
    rng = np.random.default_rng(349)
    x = rng.uniform(-1, 1, 1050)
    m = 25 + degree - 1
    B = clamped(x, 25, degree)
    increments = rng.normal(0, np.sqrt(3), m - 2)
    b = np.linalg.lstsq(np.diff(np.eye(m), 2, axis=0), increments, rcond=None)[0]
    effect = 0.5 * x + B @ b - np.mean(B @ b)
    df = pd.DataFrame({"Y": rng.normal(size=len(x)), "x2": x, "nonlinear_x2": effect})
    model = GeoadditiveModel(
        df,
        spatial=Spatial.grid(30, 35),
        nonlinear="x2",
        n_basis=m,
        degree=degree,
        spline_basis="r_bs",
        center_splines=True,
    )
    saved = check_curves(model, df).loc["x2"]
    assert saved.slope == pytest.approx(0.5, abs=1e-10)
    assert abs(saved.offset) < 1e-10 and saved.RMSE < 1e-10
    assert saved.roughness == pytest.approx(np.mean(increments**2), abs=1e-10)
    t = model.splines["x2"]
    np.testing.assert_allclose(t.design(x).toarray(), B - B.mean(0), atol=1e-13)
    latent = np.zeros(model.N)
    latent[t.slope], latent[t.coef] = 0.5, b
    # Prediction must use training means, even on a different subset of x.
    np.testing.assert_allclose(model.curve(latent, "x2", x[:4]), effect[:4], atol=1e-10)
    np.testing.assert_allclose(
        model.components(latent)["observations"].total_x2, effect, atol=1e-10
    )
    assert np.isfinite(model.loglike([1, 3, 3, 1.6]))
    rebuilt = pickle.loads(pickle.dumps(model))
    assert model.fingerprint() == rebuilt.fingerprint()
    assert (
        rebuilt.fingerprint()
        != GeoadditiveModel(
            df, spatial=model.spatial, nonlinear="x2", n_basis=m, degree=degree, spline_basis="r_bs"
        ).fingerprint()
    )


@pytest.mark.parametrize("kind", ["grid", "regional"])
def test_centered_dense_reference_and_posterior(tmp_path, kind):
    rng = np.random.default_rng(123)
    x = rng.normal(size=60)
    df = pd.DataFrame({"x": x, "Y": rng.normal(size=len(x)), "region": np.arange(60) % 6})
    grid = kind == "grid"
    s = (
        Spatial.grid(3, 2, index_base=0)
        if grid
        else Spatial.from_edges(range(6), [(0, 1), (1, 2), (2, 3), (0, 4), (0, 5)])
    )
    model = GeoadditiveModel(
        df,
        spatial=s,
        nonlinear="x",
        n_basis=8,
        degree=3,
        region="region",
        spline_basis="r_bs",
        center_splines=True,
    )
    B = clamped(x, 6, 3)
    Z = np.column_stack((np.ones(len(x)), x, B - B.mean(0), np.eye(6)[df.region.values]))
    D = np.diff(np.eye(8), 2, axis=0)
    a = 1.6 if grid else None
    Q = block_diag(np.diag(model.beta_sd**-2), D.T @ D / 2.8, s.precision(a).toarray() / 3)
    V = block_diag(
        np.eye(2), null_space(np.array([np.ones(8), np.arange(8)])), null_space(np.ones((1, 6)))
    )
    S = V.T @ Q @ V
    H = Z @ V
    P = S + H.T @ H / 1.3 + np.eye(S.shape[0]) * model.epsilon
    mean = V @ np.linalg.solve(P, H.T @ model.y / 1.3)
    loglike = 0.5 * (
        np.linalg.slogdet(S)[1]
        - np.linalg.slogdet(P)[1]
        - len(x) * np.log(2 * np.pi * 1.3)
        - np.sum((model.y - Z @ mean) ** 2) / 1.3
        - mean @ Q @ mean
    )
    theta = [1.3, 2.8, 3] + ([a] if grid else [])
    conditional = model.conditional(theta)
    assert conditional.loglike == pytest.approx(loglike, abs=1e-8)
    np.testing.assert_allclose(conditional.mean, mean, atol=1e-8)
    other = [0.8, 1.2, 2] + ([0.35] if grid else [])
    results = SimpleNamespace(samples=np.array([theta, other]), logwt=np.log([0.3, 0.7]))
    beta = reconstruct(model, results, df, tmp_path)
    ref = latent_moments(model, results)
    np.testing.assert_allclose(beta[["mean", "sd"]], ref[["mean", "sd"]], atol=1e-10)
    effects = pd.read_csv(tmp_path / "fitted_effects.csv")
    np.testing.assert_allclose(effects.eta, Z @ posterior_mean(model, results), atol=1e-10)
