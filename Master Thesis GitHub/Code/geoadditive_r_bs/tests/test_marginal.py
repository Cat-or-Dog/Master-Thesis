"""Small independent dense references. No dense latent basis is used by the fitter."""

import pickle

import numpy as np
import pandas as pd
import pytest
from geoadditive.model import GeoadditiveModel
from geoadditive.priors import Priors, VariancePrior
from geoadditive.spatial import Spatial
from scipy.linalg import block_diag, null_space
from scipy.stats import multivariate_normal


def small_model(kind="grid", jitter="absolute", epsilon=1e-7):
    rng = np.random.default_rng(349)
    df = pd.DataFrame(rng.normal(size=(28, 4)), columns=["Y", "x1", "x2", "x3"])
    if kind == "grid":
        s = Spatial.grid(4, 3)
    else:
        with pytest.warns(UserWarning, match="isolated"):
            s = Spatial.from_edges(
                [f"r{i}" for i in range(7)],
                [
                    ("r0", "r3", 1.3),
                    ("r3", "r4", 1.0),
                    ("r0", "r4", 0.6),
                    ("r1", "r2", 0.7),
                    ("r5", "r1", 1.4),
                ],
                islands=kind,
            )
    # Repeats, shuffled observations, and an unobserved node
    df["id"] = rng.choice(s.ids[1:], size=len(df))
    return GeoadditiveModel(
        df,
        spatial=s,
        region="id",
        linear=("x1", "x3"),
        nonlinear=("x2", "x3"),
        n_basis={"x2": 7, "x3": 5},
        degree=(3, 2),
        priors=Priors(beta_mean=(1.0, -0.1, -0.2, 0.3), beta_sd=(4.0, 2.0, 1.5, 2.1)),
        jitter=jitter,
        epsilon=epsilon,
    )


def reference(model, theta):
    # Equations 49 and 68 projected to ker(A), independent of Cholesky-QR and prior constants.
    s = model.spatial
    sig, v1, v2, vg, *a = theta
    if a:
        nr, nc = s.shape

        def rw(n):
            d = np.diff(np.eye(n), axis=0)
            return d.T @ d

        qg = a[0] * np.kron(np.eye(nc), rw(nr)) + (2 - a[0]) * np.kron(rw(nc), np.eye(nr))
    else:
        qg = s.precision().toarray()
    blocks = [np.diag(1 / model.beta_sd**2)]
    for m, variance in [(7, v1), (5, v2)]:
        d = np.diff(np.eye(m), n=2, axis=0)
        blocks.append(d.T @ d / variance)
    q = block_diag(*blocks, qg / vg)
    z = model.Z.toarray()
    v = null_space(model.A.toarray())
    qp = q + z.T @ z / sig
    eps = model.epsilon * (1 if model.jitter == "absolute" else np.trace(qp) / model.N)
    restrict = v.T @ qp @ v + eps * np.eye(model.rank)
    qr = v.T @ q @ v
    cov = v @ np.linalg.solve(restrict, v.T)
    m0 = np.zeros(model.N)
    m0[: model.p] = model.beta_mean
    mu = cov @ z.T @ (model.y - z @ m0) / sig
    residual = model.y - z @ (mu + m0)
    ldprior = np.linalg.slogdet(qr)[1]
    ldpost = np.linalg.slogdet(restrict)[1]
    ll = (
        ldprior
        - ldpost
        - model.n * np.log(2 * np.pi * sig)
        - residual @ residual / sig
        - mu @ q @ mu
    ) / 2
    exact = multivariate_normal.logpdf(
        model.y, mean=z @ m0, cov=sig * np.eye(model.n) + (z @ v) @ np.linalg.solve(qr, (z @ v).T)
    )
    return ll, mu + m0, cov, ldprior, ldpost, eps, exact


@pytest.mark.parametrize("kind", ["grid", "iid", "zero"])
@pytest.mark.parametrize("jitter", ["absolute", "relative"])
def test_dense_reference(kind, jitter):
    m = small_model(kind, jitter)
    assert m.beta_names == ("Intercept", "x1", "x2", "x3")
    assert m.A.shape[0] == {"grid": 5, "iid": 6, "zero": 7}[kind]
    assert ("a" in m.theta_names) == (kind == "grid")
    for a in [0.25, 1.81]:
        th = [1.35, 0.17, 2.8, 1.07] + ([a] if kind == "grid" else [])
        ll, mu, cov, ldprior, ldpost, eps, exact = reference(m, th)
        c = m.conditional(th)
        np.testing.assert_allclose(
            [c.loglike, c.logdet_prior, c.logdet_post + c.logdet_S],
            [ll, ldprior, ldpost],
            atol=2e-8,
            rtol=0.0,
        )
        np.testing.assert_allclose(c.mean, mu, atol=2e-8, rtol=0.0)
        np.testing.assert_allclose(c.variances(np.arange(m.N)), np.diag(cov), atol=2e-8, rtol=0.0)
        assert c.epsilon == pytest.approx(eps)
        assert abs(c.loglike - exact) < 2e-4
        np.testing.assert_allclose(m.A @ c.draw(np.random.default_rng(12)), 0.0, atol=1e-8)
        f = m._cache.factor
        # The next factorization must reuse the symbolic setup.
        assert abs(m.conditional(th, epsilon=1e-9).loglike - exact) < 1e-6
        assert m._cache.factor is f
        with pytest.raises(RuntimeError, match="changed"):
            c.draw(np.random.default_rng(49))
        restored = pickle.loads(pickle.dumps(m))
        assert restored._cache is None
        assert restored.fingerprint() == m.fingerprint()
        assert restored.loglike(th) == pytest.approx(ll, abs=1e-8)


def test_large_jitter_does_not_change_prior_penalty():
    m = small_model(epsilon=0.5)
    th = [1.0, 2.0, 1.0, 0.5, 1.4]
    expected = reference(m, th)[0]
    assert m.loglike(th) == pytest.approx(expected, abs=1e-9)


def test_conditional_draws_and_centering():
    m = small_model()
    th = np.array([0.5, 0.9, 1.1, 2.0, 1.7])
    _, mu, cov, *_ = reference(m, th)
    c = m.conditional(th)
    rng = np.random.default_rng(19)
    draws = np.array([c.draw(rng) for _ in range(7000)])
    np.testing.assert_allclose(draws.mean(0), mu, atol=0.06)
    np.testing.assert_allclose(np.cov(draws.T), cov, atol=0.07, rtol=0.1)
    for center in (True, False):
        obs = m.components(c.mean, center=center)["observations"]
        np.testing.assert_allclose(obs.fixed + obs.f_x2 + obs.f_x3 + obs.spatial, obs.eta)
        if center:
            assert abs(obs.f_x2.mean()) < 1e-12
        else:
            x = m.Z[:, 2].toarray().ravel()
            np.testing.assert_allclose(m.curve(c.mean, "x2", x), obs.total_x2)
            np.testing.assert_allclose(m.curve(c.mean, "x2", x, total=False), obs.f_x2)
            z = m.splines["x2"].design(x)
            trend = z @ np.arange(7)
            design = np.column_stack((np.ones(m.n), x))
            np.testing.assert_allclose(
                trend, design @ np.linalg.lstsq(design, trend, rcond=None)[0]
            )


def test_priors_and_spline_options():
    import scipy.stats as st

    V = VariancePrior
    for prior, ref in [
        (V.half_normal_sd(3.0), st.halfnorm(scale=3.0).ppf(0.42) ** 2),
        (V.inverse_gamma(2.0, 4.0), st.invgamma(2.0, scale=4.0).ppf(0.42)),
        (V.lognormal_sd(0.1, 0.7), st.lognorm(0.7, scale=np.exp(0.1)).ppf(0.42) ** 2),
        (V.uniform(0.1, 2.0), 0.1 + 0.42 * 1.9),
        (V.log_uniform(0.5, 2.0), st.loguniform(0.5, 2.0).ppf(0.42)),
        (V.half_t_sd(3.0, 1.5), (1.5 * st.t(3.0).ppf(0.71)) ** 2),
    ]:
        assert prior.quantile(0.42) == pytest.approx(ref)
    df = pd.DataFrame({"Y": [1.0, 3.0, 5.0, -0.2], "x": [0.0, 1.0, 0.0, 1.0]})
    model = GeoadditiveModel(
        df,
        spatial=Spatial.grid(2, 2, fixed_a=1.0),
        nonlinear="x",
        n_basis=3,
        degree=2,
        priors=Priors(smooth={"x": V.uniform(1.0, 3.0)}),
    )
    assert model.theta_names == ("sigma2", "tau2_x", "tau_gamma2")
    assert model.prior_transform([0.4, 0.5, 0.5])[1] == 2.0
    assert np.isfinite(model.loglike([1.0, 2.0, 1.0]))
    with pytest.raises(ValueError):
        GeoadditiveModel(df, spatial=Spatial.grid(2, 2), nonlinear="x", n_basis=3, degree=3)


@pytest.mark.parametrize("kind", ["grid", "zero", "iid"])
def test_auxiliary_stabilization_preserves_restricted_posterior(kind):
    m = small_model(kind, jitter="relative")
    m.stabilize = "always"
    th = [1.35, 0.17, 2.8, 1.07] + ([0.35] if kind == "grid" else [])
    ll, mu, cov, _, ldpost, eps, _ = reference(m, th)
    c = m.conditional(th)
    assert c.stabilized
    assert c.epsilon == pytest.approx(eps)
    assert abs(c.loglike - ll) < 1e-8
    assert abs(c.logdet_post + c.logdet_S - ldpost) < 1e-8
    np.testing.assert_allclose(c.mean, mu, atol=1e-8)
    np.testing.assert_allclose(c.variances(np.arange(m.N)), np.diag(cov), atol=1e-8)
    np.testing.assert_allclose(m.A @ c.draw(np.random.default_rng(42)), 0.0, atol=1e-8)


def test_scaled_beta_anisotropy():
    from scipy.stats import beta

    m = GeoadditiveModel(
        pd.DataFrame({"Y": [1.0, 2.0, 3.0, 4.0]}),
        spatial=Spatial.grid(2, 2),
        priors=Priors(a_bounds=(0.2, 1.3), a_shape=(1.5, 2.4)),
    )
    assert m.prior_transform([0.5, 0.1, 0.7])[-1] == pytest.approx(
        0.2 + 1.1 * beta(1.5, 2.4).ppf(0.7)
    )
