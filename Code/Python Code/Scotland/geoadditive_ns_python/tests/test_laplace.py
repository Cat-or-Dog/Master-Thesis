"""Independent small-matrix checks and an end-to-end sampling / export test."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from scipy import linalg as la
from scipy.io import mmread
from scipy.special import expit, logsumexp
from scipy.stats import binom, multivariate_normal, poisson

from geoadditive_laplace import (
    GeoadditiveModel,
    Priors,
    Spatial,
    VariancePrior,
    export_inla,
    inla_design,
    load_results,
    resume_nested,
    run_nested,
    save_results,
    weighted_hyperparameters,
)
from geoadditive_laplace._solver import SparseFactor, SpatialSystem

BACKENDS = ["dense", "scipy"]
try:
    from sksparse.cholmod import CholeskyFactor  # noqa: F401
except ImportError:
    pass
else:
    BACKENDS.append("cholmod")


def small(backend="scipy", correct=False):
    df = pd.DataFrame(
        {"Y": [0, 1, 0, 0, 2, 1], "x": [-1, 0, 1] * 2, "area": [1, 1, 1, 2, 2, 2]}
    )
    return GeoadditiveModel(
        df,
        spatial=Spatial.grid(1, 2),
        region="area",
        nonlinear="x",
        degree=2,
        n_basis=3,
        mean_only=correct,
        priors=Priors(beta_sd=1),
        backend=backend,
    )


def reference(m, theta):
    """Full coefficient-space computation without whitening or Schur elimination."""
    p = dict(zip(m.theta_names, theta))
    F = m.F.toarray()
    # Keep beta separate to avoid mixing O(1) precision with O(1e13)
    # spatial precision in the near-zero variance case.
    V = la.block_diag(np.eye(m.p), la.null_space(m.A.toarray()[:, m.p :]))
    Q = la.block_diag(
        np.diag(m.beta_sd**-2),
        *(term.K / p["tau2_" + name] for name, term in m.splines.items()),
        m.spatial.precision(p.get(m.spatial.sample_name)).toarray() / p["tau_gamma2"],
    )
    P = V.T @ Q @ V
    Z = F @ V
    b = np.r_[m.beta_mean, np.zeros(F.shape[1] - m.p)]
    offset = m.obs.offset + F @ b
    u = np.zeros(len(P))
    y = m.y
    for _ in range(60):
        eta = offset + Z @ u
        if m.family == "poisson":
            r = np.exp(eta)
            ll = poisson.logpmf(y, r).sum()
            g = y - r
            w = r
            third = -r
        elif m.family == "gaussian":
            v = p["sigma2"]
            ll = -0.5 * np.sum(np.log(2 * np.pi * v) + (y - eta) ** 2 / v)
            g = (y - eta) / v
            w = np.full(len(y), 1 / v)
            third = np.zeros(len(y))
        else:
            prob = expit(eta)
            n = m.obs.trials
            ll = binom.logpmf(y, n, prob).sum()
            g = y - n * prob
            w = n * prob * (1 - prob)
            third = -w * (1 - 2 * prob)
        H = P + Z.T @ (w[:, None] * Z)
        du = la.solve(H, Z.T @ g - P @ u)
        if max(abs(du)) < 1e-12:
            break
        u += du
    else:
        raise AssertionError("dense reference failed to converge")
    H = H + m.epsilon * np.eye(len(P))
    ld = lambda a: np.linalg.slogdet(a)[1]
    ell = ll - 0.5 * u @ P @ u + 0.5 * (ld(P) - ld(H))
    Sig = V @ np.linalg.solve(H, V.T)
    J = [m.beta_names.index(t) for t in m.correction_terms]
    var = np.diag(F @ Sig @ F.T)
    k = F @ Sig[:, J]
    shift = np.array(
        [
            0.5 * np.sum(third * k[:, j] * (var - k[:, j] ** 2 / Sig[i, i]))
            for j, i in enumerate(J)
        ]
    )
    cov = Sig[np.ix_(J, J)]
    raw = 0.5 * shift @ la.solve(cov, shift)
    correction = (
        raw if m.zeta is None else len(J) * m.zeta * np.tanh(raw / (len(J) * m.zeta))
    )
    return ell, correction, shift, cov, V @ u + b


class NumericalTests(unittest.TestCase):
    def test_derivation_example(self):
        for backend in BACKENDS:
            m = small(backend, True)
            for s, l, c, shift in [
                (0.25, -7.56488478795414, 0.0306614137330854, -0.1066133),
                (2.0, -7.787511156579965, 0.0566833948530552, -0.1482822),
            ]:
                r = m.evaluate({"tau2_x": 4.0, "tau_gamma2": s})
                assert_allclose(
                    [r.loglike_la, r.correction, r.loglike],
                    [l, c, l + c],
                    atol=2e-9,
                    rtol=0,
                )
                assert_allclose(r.fixed_shift[0], shift, atol=1e-7)
                self.assertLess(r.constraint_error, 1e-10)
            self.assertEqual(m.theta_names, ("tau2_x", "tau_gamma2"))

    def test_likelihoods_against_independent_reference(self):
        rng = np.random.default_rng(2026)
        df = pd.DataFrame(
            {
                "region": np.repeat(np.arange(1, 10), 2),
                "x": rng.normal(size=18),
                "z": rng.normal(size=18),
                "E": rng.uniform(0.25, 1.3, 18),
                "offset": rng.normal(0, 0.1, 18),
                "n": rng.integers(1, 7, 18),
            }
        )
        for family in ["poisson", "binomial", "bernoulli", "gaussian"]:
            extra = {}
            if family == "poisson":
                df["Y"] = rng.poisson(0.7, 18)
                extra["exposure"] = "E"
            elif family == "binomial":
                df["Y"] = rng.binomial(df.n, 0.35)
                extra["trials"] = "n"
            elif family == "bernoulli":
                df["Y"] = rng.binomial(1, 0.4, 18)
            else:
                df["Y"] = rng.normal(size=18)
            for kind in ["icar", "car", "anisotropic", "icar2", "rw2d"]:
                for backend in BACKENDS:
                    with self.subTest(family=family, kind=kind, backend=backend):
                        m = GeoadditiveModel(
                            df,
                            family=family,
                            spatial=Spatial.grid(3, 3, kind=kind),
                            region="region",
                            linear="x",
                            nonlinear=("x", "z"),
                            n_basis={"x": 6, "z": 5},
                            degree={"x": 3, "z": 2},
                            priors=Priors(
                                beta_mean=[0.3, -0.25, 0.1], beta_sd=[2, 1.5, 0.9]
                            ),
                            mean_only=True,
                            correction_terms=("z", "Intercept"),
                            zeta=0.07,
                            offset="offset",
                            backend=backend,
                            variance_method="selected",
                            **extra,
                        )
                        theta = m.prior_transform([0.4] * m.ndim)
                        r = m.evaluate(theta)
                        ell, cor, delta, cov, mode = reference(m, theta)
                        assert_allclose(
                            [r.loglike_la, r.correction], [ell, cor], atol=1e-7, rtol=0
                        )
                        assert_allclose(r.mode, mode, atol=2e-7)
                        if family != "gaussian":
                            assert_allclose(r.fixed_shift, delta, atol=1e-7)
                            assert_allclose(r.fixed_covariance, cov, atol=1e-7)
                        else:
                            self.assertEqual(r.correction, 0.0)
                        self.assertLess(r.constraint_error, 1e-8)

    def test_exact_gaussian_in_observation_space(self):
        rng = np.random.default_rng(3)
        df = pd.DataFrame({"Y": rng.normal(size=12), "x": rng.uniform(-1, 1, 12)})
        m = GeoadditiveModel(
            df,
            family="gaussian",
            nonlinear="x",
            n_basis=5,
            mean_only=True,
            spatial=Spatial.grid(4, 3),
            backend="scipy",
            priors=Priors(beta_sd=2.0),
        )
        t = m.splines["x"]
        F = m.F.toarray()
        V = la.null_space(m.A.toarray())
        Q = la.block_diag(
            np.eye(2) / 4, t.K / 0.5, m.spatial.precision().toarray() / 0.75
        )
        for sig in (0.7, 1.0e-13):
            cov = F @ V @ np.linalg.solve(V.T @ Q @ V, V.T @ F.T) + sig * np.eye(
                len(df)
            )
            exact = multivariate_normal.logpdf(df.Y, cov=cov)
            assert_allclose(m.loglikelihood([sig, 0.5, 0.75]), exact, atol=2e-8, rtol=0)

    def test_spatial_conventions(self):
        r, c = 4, 3
        R = lambda n: np.diff(np.eye(n), axis=0).T @ np.diff(np.eye(n), axis=0)
        obj = Spatial.grid(r, c, kind="anisotropic")
        assert_allclose(
            obj.precision(a=0.3).toarray(),
            0.3 * np.kron(np.eye(c), R(r)) + 1.7 * np.kron(R(c), np.eye(r)),
        )
        df = pd.DataFrame({"row": [1, 2, 4, 4], "col": [3, 3, 2, 1]})
        assert_allclose(obj.locate(df, ("row", "col")), [8, 9, 7, 3])
        self.assertEqual(
            Spatial.grid(3, 3, neighborhood="queen").precision().diagonal()[4], 8
        )
        self.assertEqual(Spatial.grid(3, 3, kind="rw2d").A.shape[0], 3)
        self.assertIsNone(Spatial.grid(r, c, kind="car", fixed_rho=0.8).sample_name)

    def test_disconnected_islands_unobserved_and_custom(self):
        ids = list("abcdef")
        edges = [("a", "b", 1.3), ("b", "c", 1.0), ("e", "f", 1.0)]
        s = Spatial.from_edges(ids, edges, islands="iid")
        custom = Spatial.from_precision(ids, s.precision(), constraints=s.A)
        self.assertEqual(s.A.shape, (2, 6))
        df = pd.DataFrame({"Y": [1, 0, 0, 1], "id": list("aacd")})
        for model in [s, custom]:
            for backend in BACKENDS:
                m = GeoadditiveModel(
                    df, spatial=model, region="id", mean_only=True, backend=backend
                )
                for scale in [0.025, 2.0, 1e-13]:
                    e = m.evaluate([scale])
                    ell, c, *_ = reference(m, [scale])
                    assert_allclose([e.loglike_la, e.correction], [ell, c], atol=1e-7)

    def test_diagonal_and_switch(self):
        for backend in BACKENDS:
            m = small(backend)
            with patch.object(
                SparseFactor, "diag", side_effect=AssertionError("Unnecessary diagonal")
            ):
                self.assertEqual(m.evaluate([4, 0.25]).correction, 0.0)
            self.assertGreater(m.evaluate([4, 0.25], mean_only=True).correction, 0.0)
            self.assertFalse(m.mean_only)
        s = Spatial.grid(7, 8)
        K = s.precision()
        w = np.linspace(0.1, 2.0, s.g)
        ref = None
        for backend in BACKENDS:
            for meth in ["selected", "solve"]:
                system = SpatialSystem(s.A, backend, meth, 5)
                system.prepare(K)
                f = system.factor(w)
                if ref is None:
                    ref = f.diag()
                assert_allclose(f.diag(), ref, atol=1e-10)

    def test_spline_choices_and_jitter(self):
        rng = np.random.default_rng(6)
        df = pd.DataFrame({"x": np.linspace(-1.0, 1.0, 12), "Y": rng.poisson(1.0, 12)})
        m = GeoadditiveModel(
            df,
            spatial=Spatial.grid(3, 4),
            backend=BACKENDS[-1],  # CHOLMOD if installed, otherwise SciPy
            nonlinear="x",
            knots={"x": np.linspace(-1, 1, 6)},
            trend="coefficient",
            center_splines=True,
            epsilon=1e-6,
            zeta=None,
            mean_only=True,
        )
        self.assertEqual(m.splines["x"].B.shape, (12, 8))
        assert_allclose(np.asarray(m.splines["x"].B.sum(axis=0)), 0, atol=1e-13)
        r = m.evaluate([0.5, 0.8])
        assert_allclose(
            [r.loglike_la, r.correction], reference(m, [0.5, 0.8])[:2], atol=1e-7
        )

    def test_validation(self):
        with self.assertRaises(ValueError):
            Spatial.from_adjacency([1, 2], [[1, -1], [-1, 1]])
        with self.assertRaises(ValueError):
            Spatial.from_edges([1, 2, 3], [(1, 2)])
        with self.assertRaises(ValueError):
            Spatial.from_precision([1, 2], np.eye(2), constraints=[[1, 1]])
        with self.assertRaises(ValueError):
            Spatial.from_precision([1, 2], [[1, -1], [-1, 1]])
        with self.assertRaises(ValueError):
            Spatial.from_edges([1, 2], [], kind="car", islands="iid")
        with self.assertRaises(ValueError):
            small().evaluate([1.0, 0.0])
        for options in [
            {"exposure": 0.0},
            {"family": "binomial"},
            {"family": "bernoulli"},
        ]:
            with self.assertRaises(ValueError):
                GeoadditiveModel(
                    pd.DataFrame({"Y": [0, 2]}), spatial=Spatial.grid(1, 2), **options
                )
        self.assertAlmostEqual(VariancePrior.uniform(1, 5).quantile(0.5), 3.0)


class PipelineTests(unittest.TestCase):
    def test_sampling_checkpoint_reweight_and_export(self):
        for kind in ("static", "dynamic"):
            with self.subTest(sampler=kind), tempfile.TemporaryDirectory() as d:
                m = small(correct=kind == "dynamic")
                path = Path(d) / "dynesty.save"
                opts = {"maxbatch": 0} if kind == "dynamic" else {}
                r, t = run_nested(
                    m,
                    sampler=kind,
                    nlive=25,
                    dlogz=0.8,
                    sample="unif",
                    checkpoint_file=path,
                    print_progress=False,
                    **opts,
                )
                self.assertEqual(t["failures"], 0)
                m2, r2, t2 = resume_nested(path, print_progress=False)
                assert_allclose(r.samples, r2.samples)
                saved = Path(d) / "results.pkl"
                save_results(saved, m2, r2, t2)
                model, results, timing = load_results(saved)
                natural, design = export_inla(
                    Path(d) / "out",
                    model,
                    results,
                    timing,
                    order=("tau_gamma2", "tau2_x"),
                    include_model=True,
                    reweight=not model.mean_only,
                )
                assert_allclose(natural.weight.sum(), 1.0)
                assert_allclose(design.weight.sum(), 1.0)
                self.assertEqual(design.columns[-1], "weight")
                ix = natural.weight > 0
                assert_allclose(design.iloc[:, 0], -np.log(natural.tau_gamma2[ix]))
                assert_allclose(design.iloc[:, 1], -np.log(natural.tau2_x[ix]))
                if model.mean_only:
                    with self.assertRaises(ValueError):
                        weighted_hyperparameters(model, results, timing, reweight=True)
                    assert_allclose(
                        natural.weight, np.exp(r.logwt - logsumexp(r.logwt))
                    )
                else:
                    a = r.logwt + natural.correction.to_numpy()
                    assert_allclose(natural.weight, np.exp(a - logsumexp(a)))
                    assert_allclose(
                        natural.attrs["log_evidence"],
                        r.logz[-1] + logsumexp(a) - logsumexp(r.logwt),
                    )
                assert_allclose(
                    mmread(Path(d) / "out/structure/F.mtx").toarray(), model.F.toarray()
                )
                assert_allclose(
                    mmread(Path(d) / "out/structure/A.mtx").toarray(), model.A.toarray()
                )
                manifest = json.loads((Path(d) / "out/manifest.json").read_text())
                self.assertTrue(manifest["mean_only"]["enabled"])
                self.assertEqual(manifest["design_points"], len(design))
                with self.assertRaises(FileExistsError):
                    export_inla(Path(d) / "out", model, results, timing)

    def test_resume_after_interrupted_checkpoint(self):
        real = GeoadditiveModel.evaluate
        for kind in ("static", "dynamic"):
            with self.subTest(sampler=kind), tempfile.TemporaryDirectory() as d:
                model = small(correct=True)
                settings = {
                    "sampler": kind,
                    "nlive": 25,
                    "sample": "unif",
                    "dlogz": 0.6,
                    "seed": 2026,
                    "print_progress": False,
                }
                if kind == "dynamic":
                    settings.update(nlive_batch=20, maxbatch=1, n_effective=1000)
                expected, _ = run_nested(model, **settings)
                path = Path(d) / "interrupt.save"
                calls = 0

                def interrupted(self, *args, **kwargs):
                    nonlocal calls
                    calls += 1
                    if calls == 40:
                        raise KeyboardInterrupt
                    return real(self, *args, **kwargs)

                with (
                    patch.object(GeoadditiveModel, "evaluate", interrupted),
                    redirect_stderr(io.StringIO()),
                    redirect_stdout(io.StringIO()),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    run_nested(
                        model, **settings, checkpoint_file=path, checkpoint_every=0
                    )
                _, resumed, _ = resume_nested(path, print_progress=False)
                assert_allclose(expected.samples, resumed.samples)
                assert_allclose(expected.logwt, resumed.logwt)

    def test_free_spatial_coordinates_are_explicit(self):
        df = pd.DataFrame({"Y": [0, 1, 0, 1]})
        model = GeoadditiveModel(df, spatial=Spatial.grid(2, 2, kind="anisotropic"),
                                 backend=BACKENDS[-1])
        tab = pd.DataFrame(
            {"tau_gamma2": [1.0, 4.0], "a": [1.0, 1.5], "weight": [0.7, 0.3]}
        )
        with self.assertRaises(ValueError):
            inla_design(model, tab)
        d = inla_design(
            model, tab, order=["a", "tau_gamma2"], transforms={"a": "logit_half"}
        )
        assert_allclose(d.iloc[:, 0], [0.0, np.log(3.0)])
        assert_allclose(d.weight, tab.weight)


if __name__ == "__main__":
    unittest.main()
