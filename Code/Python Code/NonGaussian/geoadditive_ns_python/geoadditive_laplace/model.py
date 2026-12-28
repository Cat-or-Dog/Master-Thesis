"""Constrained Laplace marginal likelihood and fixed-effect mean-only adjustment."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import linalg as la
from scipy import sparse as sp
from scipy.special import betaincinv

from ._design import Observations, Smooth, column, names, per_term
from ._solver import (
    NumericalError,
    SpatialSystem,
    chol,
    choose_backend,
    logdet,
    solve,
    sym,
)
from .priors import Priors
from .spatial import Spatial


@dataclass(frozen=True)
class Evaluation:
    """One hyperparameter point. No conditional posterior samples are generated."""

    loglike: float
    loglike_la: float
    correction: float
    correction_raw: float
    iterations: int
    constraint_error: float
    mode: np.ndarray
    fixed_shift: np.ndarray | None
    fixed_covariance: np.ndarray | None
    logdet_ratio: float


def _correction(fac, B, L, area, spatial_sd, d3, beta_sd, indices, zeta):
    """Equations (25), (39), (42) and (44), without fitting marginal densities."""
    # Conditional on the small coefficients, areas have covariance P. The
    # transformed predictor has slope B and independent residual variance
    # spatial_sd**2 * diag(P)[area]. L L.T is the small Schur complement.
    pv = fac.diag()
    if not np.all(np.isfinite(pv)) or np.min(pv) < -1e-8 * max(1.0, np.max(pv)):
        raise NumericalError("Invalid spatial variance after conditioning")
    variances = spatial_sd**2 * np.maximum(pv[area], 0.0)
    # U = B L^{-T}, V = L^{-1} E_J diag(beta_sd[J])
    U = la.solve_triangular(L, B.T, lower=True, check_finite=False).T
    V = la.solve_triangular(
        L, np.eye(len(L))[:, indices] * beta_sd[indices], lower=True, check_finite=False
    )
    variances += np.einsum("ij,ij->i", U, U)
    cov = V.T @ V
    k = U @ V
    residual = variances[:, None] - k**2 / np.diag(cov)
    if np.min(residual) < -1e-8 * max(1.0, np.max(variances)):
        raise NumericalError("Negative conditional predictor variance")
    shifts = 0.5 * (d3 @ (k * np.maximum(residual, 0.0)))
    z = la.solve_triangular(chol(cov), shifts, lower=True, check_finite=False)
    raw = 0.5 * float(z @ z)
    if not np.isfinite(raw):
        raise NumericalError("Nonfinite mean-only correction")
    cap = len(indices) * zeta if zeta is not None else None
    adjustment = raw if cap is None else float(cap * np.tanh(raw / cap))
    return adjustment, raw, shifts, cov


class GeoadditiveModel:
    """Stage 1 and optional mean-only correction for one data set.

    Use a separate instance per concurrent worker. Inputs are copied from df.
    Every nonlinear variable also has a fixed linear term, included once.
    Hyperparameters are variances followed by any free a or rho. Inspect
    theta_names before supplying positional values. No Gaussian predictor noise.
    """

    def __init__(
        self,
        df,
        *,
        spatial: Spatial,
        response="Y",
        family="poisson",
        region=None,
        linear=(),
        nonlinear=(),
        n_basis=25,
        degree=3,
        spline_basis="r_bs",
        knots=None,
        trend="covariate",
        center_splines=False,
        priors=None,
        offset=0.0,
        exposure=None,
        trials=None,
        mean_only=False,
        correction_terms=None,
        zeta=10.0,
        backend="cholmod",
        scale_rw2=False,
        car_logdet="eigen",
        variance_method="auto",
        rhs_batch=32,
        epsilon=0.0,
        tol=1e-8,
        max_iter=70,
    ):
        if not isinstance(spatial, Spatial):
            raise TypeError("Pass a Spatial object")
        if not isinstance(df, pd.DataFrame) or df.empty or not df.columns.is_unique:
            raise ValueError("df must be a nonempty DataFrame with unique column names")
        if not isinstance(response, str) or response not in df:
            raise ValueError("Specify a response column in df")
        if not isinstance(mean_only, (bool, np.bool_)) or not isinstance(
            center_splines, (bool, np.bool_)
        ):
            raise TypeError("mean_only and center_splines must be boolean")
        if zeta is not None and not (np.isfinite(zeta) and zeta > 0):
            raise ValueError("Use zeta>0 or None for no soft threshold")
        if not (
            np.isfinite(epsilon)
            and epsilon >= 0
            and 0 < tol < 1
            and isinstance(max_iter, int)
            and max_iter >= 1
        ):
            raise ValueError("Use epsilon>=0, 0<tol<1 and a positive integer max_iter")
        self.response, self.n, self.spatial = response, len(df), spatial
        self.obs = Observations(df, response, family, offset, exposure, trials)
        self.family = self.obs.family
        self.y = self.obs.y
        self.region = region
        self.area = spatial.locate(df, region)
        self.W = sp.csr_matrix(
            (np.ones(self.n), (np.arange(self.n), self.area)), shape=(self.n, spatial.g)
        )
        self.linear, self.nonlinear = names(linear), names(nonlinear)
        fixed = self.linear + tuple(k for k in self.nonlinear if k not in self.linear)
        if response in fixed or "Intercept" in fixed:
            raise ValueError("Response and Intercept cannot be covariates")
        self.beta_names = ("Intercept",) + fixed
        self.p = len(self.beta_names)
        self.X = np.column_stack([np.ones(self.n)] + [column(df, v, v) for v in fixed])
        self.mean_only = bool(mean_only)
        self.zeta = None if zeta is None else float(zeta)
        self.correction_terms = (
            self.beta_names if correction_terms is None else names(correction_terms)
        )
        if not self.correction_terms or not set(self.correction_terms) <= set(
            self.beta_names
        ):
            raise ValueError(
                f"Select a nonempty subset of fixed effects from {self.beta_names}"
            )
        self._indices = np.array(
            [self.beta_names.index(t) for t in self.correction_terms]
        )
        self.priors = Priors() if priors is None else priors
        self.beta_mean, self.beta_sd, variances = self.priors.resolve(
            self.p, self.nonlinear
        )
        self._offset = self.obs.offset + self.X @ self.beta_mean
        self._vp = variances if self.family == "gaussian" else variances[1:]
        self.variance_names = (
            (("sigma2",) if self.family == "gaussian" else ())
            + tuple(f"tau2_{n}" for n in self.nonlinear)
            + ("tau_gamma2",)
        )
        self.theta_names = self.variance_names + (
            (spatial.sample_name,) if spatial.sample_name else ()
        )
        self.ndim = len(self.theta_names)
        self.splines = {}
        self.spline_basis, self.trend, self.center_splines = (
            spline_basis,
            trend,
            bool(center_splines),
        )
        if knots is None:
            knots = {}
        if not isinstance(knots, Mapping) or set(knots) - set(self.nonlinear):
            raise ValueError(
                "knots must map smooth names to breakpoints including both boundaries"
            )
        mlist = per_term(n_basis, self.nonlinear, "n_basis")
        dlist = per_term(degree, self.nonlinear, "degree")
        if not isinstance(scale_rw2, (bool, np.bool_)):
            raise TypeError("scale_rw2 must be boolean")
        self.scale_rw2 = bool(scale_rw2)
        self.rw2_scales = dict.fromkeys(self.nonlinear, 1.0)
        design = [self.X * self.beta_sd]
        self._base_jitter = [np.diag(self.beta_sd**2)]
        pos = white = self.p
        for key, m, d in zip(self.nonlinear, mlist, dlist):
            smooth = Smooth.make(
                key,
                self.X[:, self.beta_names.index(key)],
                m,
                d,
                spline_basis,
                trend,
                self.center_splines,
                knots.get(key),
                pos,
                white,
            )
            if self.scale_rw2:
                # Geometric mean of diagonal of the unconstrained RW2 pseudoinverse.
                vals, vecs = la.eigh(smooth.K)
                diag = (vecs[:, 2:]**2) @ (1 / vals[2:])
                scale = float(np.exp(np.log(diag).mean()))
                smooth.K *= scale
                smooth.transform /= np.sqrt(scale)
                self.rw2_scales[key] = scale
            self.splines[key] = smooth
            design.append(smooth.B @ smooth.transform)
            self._base_jitter.append(smooth.transform.T @ smooth.transform)
            pos, white = smooth.coef.stop, smooth.white.stop
        self.gamma = slice(pos, pos + spatial.g)
        self._design = np.column_stack(design)
        self._dim = white
        self.epsilon, self.tol, self.max_iter = float(epsilon), float(tol), max_iter
        self.backend = choose_backend(backend, spatial.g)
        self.variance_method, self.rhs_batch = variance_method, rhs_batch
        self._sys = SpatialSystem(spatial.A, self.backend, variance_method, rhs_batch)
        self._fixed_ld = None
        if car_logdet not in ("eigen", "sparse"):
            raise ValueError("car_logdet must be eigen or sparse")
        self.car_logdet = car_logdet
        self.car_eigenvalues = None
        if spatial.kind == "car" and car_logdet == "eigen":
            degrees = spatial.terms[0].diagonal()
            inv = sp.diags(1.0 / np.sqrt(degrees))
            normalized = inv @ (-spatial.terms[1]) @ inv
            self.car_eigenvalues = la.eigvalsh(normalized.toarray(), overwrite_a=True)
            self.car_eigenvalues.setflags(write=False)
            self._logD = float(np.log(degrees).sum())
        if not spatial.sample_name:
            self._sys.prepare(spatial.precision())
            self._fixed_ld = (self._car_ld(spatial.fixed) if self.car_eigenvalues is not None
                              else self._sys.factor(np.zeros(spatial.g)).ld)
        if spatial.kind == "anisotropic":
            nr, nc = spatial.shape
            self._lam = tuple(
                4 * np.sin(np.pi * np.arange(n) / (2 * n)) ** 2 for n in (nr, nc)
            )

    @property
    def F(self):
        """Sparse design on original coordinates, including the spatial incidence block."""
        return sp.hstack(
            [sp.csr_matrix(self.X), *(t.B for t in self.splines.values()), self.W],
            format="csr",
        )

    @property
    def A(self):
        """Constraint rows on original coefficients, in model.F column order."""
        return sp.block_diag(
            [
                sp.csr_matrix((0, self.p)),
                *(sp.csr_matrix(t.A) for t in self.splines.values()),
                self.spatial.constraints,
            ],
            format="csr",
        )

    def prior_transform(self, u):
        u = np.asarray(u, dtype=float)
        if u.shape != (self.ndim,) or not np.all((0 <= u) & (u <= 1)):
            raise ValueError(f"Expected {self.ndim} coordinates on [0,1]")
        values = [p.quantile(t) for p, t in zip(self._vp, u)]
        name = self.spatial.sample_name
        if name:
            lo, hi = getattr(self.priors, name + "_bounds")
            a, b = getattr(self.priors, name + "_shape")
            t = u[-1] if a == b == 1.0 else betaincinv(a, b, u[-1])
            val = lo + (hi - lo) * t
            values.append(min(np.nextafter(hi, lo), max(np.nextafter(lo, hi), val)))
        return np.array(values)

    def _parse(self, theta):
        if isinstance(theta, Mapping):
            if set(theta) != set(self.theta_names):
                raise ValueError(f"Supply exactly {self.theta_names}")
            theta = [theta[k] for k in self.theta_names]
        theta = np.asarray(theta, dtype=float)
        if (
            theta.shape != (self.ndim,)
            or not np.isfinite(theta).all()
            or np.any(theta[: len(self._vp)] <= 0)
        ):
            raise ValueError(
                f"Expected {self.theta_names} with finite positive variances"
            )
        return dict(zip(self.theta_names, theta))

    def fingerprint(self):
        """Identify the design, prior, likelihood and correction across saved runs."""
        h = hashlib.sha256()

        def add(a):
            if isinstance(a, np.ndarray):
                h.update(str((a.shape, a.dtype.str)).encode())
                h.update(np.ascontiguousarray(a).view(np.uint8))
            else:
                h.update(repr(a).encode("utf-8"))
            h.update(b"\0")

        for a in (
            "laplace-v2", self.scale_rw2, self.car_logdet,
            self.response,
            self.family,
            self.beta_names,
            self.nonlinear,
            self.beta_mean,
            self.beta_sd,
            self._vp,
            self.priors.a_bounds,
            self.priors.a_shape,
            self.priors.rho_bounds,
            self.priors.rho_shape,
            self.theta_names,
            self.spatial.kind,
            self.spatial.fixed,
            self.spatial.shape,
            self.spatial.index_base,
            self.spatial.A,
            self.mean_only,
            self.correction_terms,
            self.zeta,
            self.backend,
            self.variance_method,
            self.rhs_batch,
            self.epsilon,
            self.tol,
            self.max_iter,
            self.obs.offset,
            self.obs.trials,
            self.y,
            self.X,
            self.area,
            self.spline_basis,
            self.trend,
            self.center_splines,
        ):
            add(a)
        for key in self.spatial.ids:
            add(key)
        for t in self.splines.values():
            add(t.knots)
            add(t.degree)
        for K in self.spatial.terms:
            for a in (K.indptr, K.indices, K.data):
                add(a)
        return h.hexdigest()

    def _car_ld(self, rho):
        return self._logD + float(np.log1p(-rho * self.car_eigenvalues).sum())

    def _blocks(self, theta):
        shape = theta.get(self.spatial.sample_name)
        K = self.spatial.precision(shape)
        ld = self._fixed_ld
        if self.spatial.sample_name:
            self._sys.prepare(K)
            if self.spatial.kind == "anisotropic":
                row, col = self._lam
                eig = shape * row[:, None] + (2.0 - shape) * col[None, :]
                ld = float(np.log(eig.ravel()[1:]).sum())
            elif self.car_eigenvalues is not None:
                ld = self._car_ld(shape)
            else:
                ld = self._sys.factor(np.zeros(self.spatial.g)).ld
        D = self._design.copy()
        prior = np.eye(self._dim)
        if self.epsilon:
            prior[: self.p, : self.p] += self.epsilon * self._base_jitter[0]
        for j, t in enumerate(self.splines.values(), 1):
            var = theta["tau2_" + t.name]
            D[:, t.white] *= np.sqrt(var)
            if self.epsilon:
                prior[t.white, t.white] += self.epsilon * var * self._base_jitter[j]
        return K, ld, D, prior

    def loglikelihood(self, theta):
        """Scalar for dynesty. The hyperprior belongs in prior_transform only."""
        return self.evaluate(theta).loglike

    def evaluate(self, theta, *, mean_only=None):
        """Evaluate at natural-scale theta. Pass a mapping or follow theta_names.

        mean_only overrides the model switch for this evaluation only.
        """
        if mean_only is not None and not isinstance(mean_only, (bool, np.bool_)):
            raise TypeError("mean_only must be boolean")
        use = self.mean_only if mean_only is None else bool(mean_only)
        pars = self._parse(theta)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                return self._fit(pars, use)
        except (FloatingPointError, np.linalg.LinAlgError) as e:
            raise NumericalError(f"Numerical failure at {pars}: {e}") from e

    def _fit(self, theta, use):
        K, ld0, D, prior = self._blocks(theta)
        sd = np.sqrt(theta["tau_gamma2"])
        noise = theta.get("sigma2")
        if (
            noise is not None
            and noise < 1e-7
            and not self.epsilon
            and max(self.n, self.gamma.stop) <= 512
        ):
            return self._small_gaussian(theta, K, D, sd, noise)
        a = self.area
        g = self.spatial.g
        z = np.zeros(self._dim)
        field = np.zeros(g)
        if self.family == "poisson":
            # Safe intercept start even for very heterogeneous known exposures.
            from scipy.special import logsumexp

            z[0] = (
                np.log(self.y.sum() + 0.5) - logsumexp(self._offset)
            ) / self.beta_sd[0]
        s2 = sd * sd
        for it in range(self.max_iter + 1):
            eta = self._offset + D @ z + sd * field[a]
            ll, score, c, d3 = self.obs.stats(eta, noise)
            if not np.isfinite(ll):
                raise NumericalError(f"Nonfinite observation likelihood at {theta}")
            Kg = K @ field
            h = ll - 0.5 * (z @ z + field @ Kg)
            # P in the documentation is the constrained inverse of K + diag(w).
            w = s2 * (np.bincount(a, weights=c, minlength=g) + self.epsilon)
            fac = self._sys.factor(w)
            T = sd * (self.W.T @ (c[:, None] * D))
            rg = sd * np.bincount(a, weights=score, minlength=g) - Kg
            solved = fac.solve(np.column_stack((T, rg)))
            U = solved[:, :-1]
            B = D - sd * U[a]
            # Equivalent to I+D'CD-T'PT. Positive sum avoids cancellation.
            S = prior + B.T @ (c[:, None] * B) + U.T @ (K @ U)
            if self.epsilon:
                S += self.epsilon * s2 * (U.T @ U)
            L = chol(sym(S))
            # Equivalent to D.T@score - z - U.T@rg, without subtracting
            # large nearly equal likelihood scores at small Gaussian noise.
            dz = solve(L, B.T @ score - z + U.T @ Kg)
            dg = solved[:, -1] - U @ dz
            # Compute the Newton decrement from a sum of squares. Also bound
            # the change in each linear predictor in low-curvature tails.
            deta = D @ dz + sd * dg[a]
            decrement = float(dz @ dz + dg @ (K @ dg) + c @ (deta * deta))
            step_size = max(
                np.max(np.abs(deta)), np.max(np.abs(dz)), np.max(np.abs(dg))
            )
            if (
                np.isfinite(decrement)
                and decrement <= self.tol**2
                and step_size <= self.tol * (1 + np.max(np.abs(eta)))
            ):
                break
            if (
                it
                and self.family == "gaussian"
                and step_size <= self.tol * (1 + np.max(np.abs(eta)))
            ):
                # The Gaussian Hessian is constant. The last Newton increment
                # is a direct error estimate even if 1/sigma2 magnifies roundoff.
                break
            if it == self.max_iter:
                raise NumericalError(
                    f"Newton iteration limit at {theta}. Last step {step_size:g}. Check data scaling and tolerance."
                )
            scale = 1.0
            for _ in range(50):
                zn, gn = z + scale * dz, field + scale * dg
                trial = self.obs.stats(eta + scale * deta, noise, False)
                hn = trial - 0.5 * (zn @ zn + gn @ (K @ gn))
                if np.isfinite(hn) and hn >= h + 1e-4 * scale * max(
                    0.0, decrement
                ) - 32 * np.finfo(float).eps * (1 + abs(h)):
                    z, field = zn, gn
                    break
                scale *= 0.5
            else:
                raise NumericalError(f"Damped Newton line search failed at {theta}")
        # In prior-standardized coordinates the small block has unit prior
        # precision. Its normalization is therefore already in the determinant ratio.
        ld_ratio = ld0 - fac.ld - logdet(L)
        baseline = float(h + 0.5 * ld_ratio)
        if not np.isfinite(baseline):
            raise NumericalError("Nonfinite Laplace log likelihood")
        adjustment = raw = 0.0
        shifts = cov = None
        if use and self.family != "gaussian":
            adjustment, raw, shifts, cov = _correction(
                fac, B, L, a, sd, d3, self.beta_sd, self._indices, self.zeta
            )
        return self._result(
            theta, z, field, baseline, adjustment, raw, it, shifts, cov, ld_ratio
        )

    def _small_gaussian(self, theta, K, D, sd, noise):
        """Stable reference path for near-zero Gaussian noise on small data.

        Singular values of the prior-whitened design avoid forming a normal
        equation with eigenvalues of order 1 / noise beside unit eigenvalues.
        """
        V = la.null_space(self.spatial.A)
        L = chol(sym(V.T @ (K @ V)))
        G = la.solve_triangular(L, V.T, lower=True, check_finite=False).T
        X = np.column_stack((D, sd * G[self.area]))
        left, singular, right = la.svd(X, full_matrices=False, check_finite=False)
        # Truncate roundoff-only null directions of an exactly deficient design.
        singular[singular < singular[0] * max(X.shape) * np.finfo(float).eps] = 0.0
        centered = self.y - self._offset
        prior_mode = right.T @ (
            (singular / (singular**2 + noise)) * (left.T @ centered)
        )
        residual = centered - X @ prior_mode
        ratio = -np.log1p(singular**2 / noise).sum()
        ll = -0.5 * (
            self.n * (np.log(2 * np.pi) + np.log(noise))
            + residual @ residual / noise
            + prior_mode @ prior_mode
            - ratio
        )
        return self._result(
            theta,
            prior_mode[: self._dim],
            G @ prior_mode[self._dim :],
            float(ll),
            0.0,
            0.0,
            1,
            None,
            None,
            ratio,
        )

    def _result(
        self, theta, z, field, baseline, adjustment, raw, it, shifts, cov, ld_ratio
    ):
        sd = np.sqrt(theta["tau_gamma2"])
        mode = np.empty(self.gamma.stop)
        mode[: self.p] = self.beta_mean + self.beta_sd * z[: self.p]
        err = float(np.max(np.abs(self.spatial.A @ field), initial=0.0)) * sd
        for t in self.splines.values():
            mode[t.coef] = np.sqrt(theta["tau2_" + t.name]) * (t.transform @ z[t.white])
            err = max(err, float(np.max(np.abs(t.A @ mode[t.coef]))))
        mode[self.gamma] = sd * field
        return Evaluation(
            baseline + adjustment,
            baseline,
            adjustment,
            raw,
            it,
            err,
            mode,
            shifts,
            cov,
            float(ld_ratio),
        )
