"""Gaussian geoadditive marginalization on the stacked latent vector."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import linalg
from scipy.interpolate import BSpline
from scipy.special import betaincinv

from ._solver import NumericalError, Workspace, project
from .priors import Priors
from .spatial import Spatial


def _names(names):
    if isinstance(names, str):
        names = (names,)
    names = tuple(names)
    if any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names):
        raise ValueError("Provide unique, nonempty column names")
    return names


def _per_term(value, names, what):
    if isinstance(value, Mapping):
        if set(value) != set(names):
            raise ValueError(f"{what} keys must match nonlinear names {names}")
        vals = [value[n] for n in names]
    elif np.isscalar(value):
        vals = [value] * len(names)
    else:
        vals = list(value)
    if len(vals) != len(names) or any(not isinstance(v, (int, np.integer)) for v in vals):
        raise ValueError(f"Supply an integer {what} or one integer per smooth")
    return tuple(map(int, vals))


@dataclass
class Spline:
    name: str
    coef: slice
    slope: int
    degree: int
    knots: np.ndarray
    K: sp.csc_matrix
    constraint: sp.csr_matrix
    logdet: float
    column_means: np.ndarray | None = None

    @property
    def m(self):
        return self.coef.stop - self.coef.start

    @classmethod
    def make(cls, name, x, start, slope, m, d, basis="extended", center=False):
        if d < 0 or m < max(3, d + 1):
            raise ValueError(f"{name} requires degree >= 0 and n_basis >= max(3,degree+1)")
        lo, hi = x.min(), x.max()
        if lo >= hi:
            raise ValueError(f"{name} must vary for a spline")
        if basis == "r_bs":
            # splines::bs(intercept=TRUE) with equally spaced interior knots.
            # m-d+1 positions include both endpoints. Each endpoint occurs d+1 times.
            if d < 1:
                raise ValueError("r_bs requires degree >= 1")
            grid = np.linspace(lo, hi, m - d + 1)
            if not (np.diff(grid) > 0).all():
                raise ValueError(f"Rescale {name} to give distinct breakpoints")
            knots = np.r_[np.repeat(lo, d), grid, np.repeat(hi, d)]
        elif basis == "extended":
            knots = lo + (hi - lo) * np.arange(-d, m + 1, dtype=float) / (m - d)
            knots[d], knots[m] = lo, hi
            if not (np.diff(knots) > 0).all():
                raise ValueError(f"Rescale {name} to give distinct knots")
        else:
            raise ValueError("Choose spline_basis='r_bs' or 'extended'")
        d2 = sp.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(m - 2, m), format="csc")
        K = (d2.T @ d2).tocsc()
        t = np.arange(m) - (m - 1.0) / 2.0
        a = sp.csr_matrix(np.vstack((np.full(m, 1 / math.sqrt(m)), t / np.linalg.norm(t))))
        # Lower bands of D2 D2' for the nonzero determinant of K.
        bands = np.zeros((3, m - 2))
        bands[0, :] = 6.0
        bands[1, :-1] = -4.0
        bands[2, :-2] = 1.0
        logdet = 2.0 * np.log(linalg.cholesky_banded(bands, lower=True)[0]).sum()
        term = cls(name, slice(start, start + m), slope, d, knots, K, a, float(logdet))
        if center:
            # Center B*b over the training observations *during* fitting.
            # The slope times x stays on its original scale.
            term.column_means = np.asarray(term.design(x).sum(axis=0)).ravel() / len(x)
        return term

    def design(self, values):
        x = np.atleast_1d(np.asarray(values, dtype=float))
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError("Supply finite one-dimensional spline values")
        z = sp.csr_matrix(BSpline.design_matrix(x, self.knots, self.degree, extrapolate=False))
        if self.column_means is not None:
            # Only the small spline block becomes dense. Reuse training means
            # even if values is a single point or a different prediction grid.
            centered = z.toarray()
            centered -= self.column_means
            return sp.csr_matrix(centered)
        z.eliminate_zeros()
        return z


@dataclass
class Conditional:
    """One conditional posterior. Solve methods are valid until the next factorization."""

    mean: np.ndarray
    loglike: float
    epsilon: float
    logdet_prior: float
    logdet_post: float
    logdet_S: float
    constraint_error: float
    stabilized: bool
    _cache: Workspace = field(repr=False)
    _generation: int = field(repr=False)
    _q: np.ndarray = field(repr=False)

    def _check(self):
        if self._generation != self._cache.generation:
            raise RuntimeError("Factorization has changed. Recompute model.conditional(theta).")

    def draw(self, rng):
        """One joint draw, in beta, spline coefficient and spatial order."""
        self._check()
        noise = project(self._q, rng.standard_normal(len(self.mean)))
        return self.mean + self._cache.backward(noise)

    def variances(self, indices, *, batch_size=8):
        """Conditional variances at selected latent indices via batched forward solves."""
        self._check()
        idx = np.atleast_1d(indices)
        if (
            idx.ndim != 1
            or idx.dtype.kind not in "iu"
            or (idx < 0).any()
            or (idx >= len(self.mean)).any()
            or batch_size < 1
        ):
            raise ValueError("Expected valid zero-based indices and a positive batch_size")
        return np.concatenate(
            [
                self._cache.variances(self._q, idx[i : i + batch_size])
                for i in range(0, len(idx), batch_size)
            ]
        )


class GeoadditiveModel:
    """All data and model settings are supplied by the caller. One instance per worker.

    Use spline_basis="r_bs" to match R bs(..., intercept=TRUE) with equally
    spaced interior knots over the data range. n_basis counts columns. For
    K positions including both endpoints use n_basis=K+degree-1. Set
    center_splines=True if the R signal uses B*b minus its training mean.
    """

    def __init__(
        self,
        df,
        *,
        spatial: Spatial,
        response="Y",
        region=None,
        linear=(),
        nonlinear=(),
        n_basis=25,
        degree=3,
        spline_basis="extended",
        center_splines=False,
        priors=None,
        epsilon=1e-7,
        jitter="absolute",
        order="amd",
        stabilize="auto",
    ):
        if not isinstance(spatial, Spatial):
            raise TypeError("Pass a Spatial.grid(...) or Spatial.from_... object")
        if not np.isfinite(epsilon) or epsilon <= 0 or jitter not in {"absolute", "relative"}:
            raise ValueError("Use finite epsilon > 0 and jitter='absolute' or 'relative'")
        if not isinstance(df, pd.DataFrame) or not df.columns.is_unique or df.empty:
            raise ValueError("df must be a nonempty DataFrame with unique column names")
        self.spatial, self.response = spatial, response
        self.epsilon, self.jitter, self.order = float(epsilon), jitter, order
        if stabilize not in {"auto", "always", "off"}:
            raise ValueError("stabilize must be 'auto', 'always' or 'off'")
        self.stabilize = stabilize
        if spline_basis not in ("extended", "r_bs"):
            raise ValueError("Choose spline_basis='r_bs' or 'extended'")
        if not isinstance(center_splines, (bool, np.bool_)):
            raise TypeError("Use True or False for center_splines")
        self.spline_basis, self.center_splines = spline_basis, bool(center_splines)
        self.linear, self.nonlinear = _names(linear), _names(nonlinear)
        fixed = tuple(n for n in self.linear if n not in self.nonlinear) + self.nonlinear
        if response in fixed or "Intercept" in fixed:
            raise ValueError("The response and reserved name Intercept cannot be predictors")
        self.beta_names = ("Intercept",) + fixed
        self.p, self.n = len(self.beta_names), len(df)
        self.y = df[response].to_numpy(dtype=float, copy=True)
        x = np.column_stack([np.ones(self.n), df.loc[:, list(fixed)].to_numpy(dtype=float)])
        if not (np.isfinite(x).all() and np.isfinite(self.y).all()):
            raise ValueError(
                "Remove or impute missing/nonfinite responses or predictors before fitting"
            )
        self.priors = Priors() if priors is None else priors
        self.beta_mean, self.beta_sd, self._priors, self._bounds = self.priors.resolve(
            self.p, self.nonlinear
        )
        self.y0 = self.y - x @ self.beta_mean
        self.obs_region = spatial.locate(df, region)
        self.splines = {}
        mlist = _per_term(n_basis, self.nonlinear, "n_basis")
        dlist = _per_term(degree, self.nonlinear, "degree")
        design = [sp.csr_matrix(x)]
        constraints = [sp.csr_matrix((0, self.p))]
        cursor = self.p
        for name, m, d in zip(self.nonlinear, mlist, dlist):
            j = self.beta_names.index(name)
            term = Spline.make(name, x[:, j], cursor, j, m, d, spline_basis, center_splines)
            self.splines[name] = term
            design.append(term.design(x[:, j]))
            constraints.append(term.constraint)
            cursor += m
        self.gamma = slice(cursor, cursor + spatial.g)
        design.append(
            sp.csr_matrix(
                (np.ones(self.n), (np.arange(self.n), self.obs_region)), shape=(self.n, spatial.g)
            )
        )
        self.Z = sp.hstack(design, format="csr")
        self.Z.sum_duplicates()
        self.Z.sort_indices()
        self.gy = self.Z.T @ self.y0
        self.N = self.Z.shape[1]
        constraints.append(spatial.constraints)
        self.A = sp.block_diag(constraints, format="csr")
        self.k = self.A.shape[0]
        self.rank = self.N - self.k
        self._log_base = -2.0 * np.log(self.beta_sd).sum() + sum(
            t.logdet for t in self.splines.values()
        )
        self.theta_names = (
            ("sigma2",) + tuple(f"tau2_{n}" for n in self.nonlinear) + ("tau_gamma2",)
        )
        if spatial.sample_a:
            self.theta_names += ("a",)
        self.ndim = len(self.theta_names)
        self._check_constraints()
        self._cache = None

    def _blocks(self):
        yield 0, sp.diags(self.beta_sd**-2, format="csc")
        for t in self.splines.values():
            yield t.coef.start, t.K
        for q in self.spatial.terms:
            yield self.gamma.start, q

    def _check_constraints(self):
        err = self.A @ self.A.T - sp.eye(self.k, format="csr")
        if np.max(np.abs(err.data), initial=0) > 1e-9:
            raise ArithmeticError("Constraint rows are not orthonormal")
        for start, q in self._blocks():
            err = self.A[:, start : start + q.shape[0]] @ q
            if np.max(np.abs(err.data), initial=0) > 1e-10 * max(
                1.0, np.max(np.abs(q.data), initial=0)
            ):
                raise ArithmeticError("Constraint outside the precision null space")

    def __getstate__(self):
        # A CHOLMOD C object is neither portable nor pickleable.
        return {**self.__dict__, "_cache": None}

    def fingerprint(self):
        """Detect changed data, spatial ID order, basis, priors or jitter on resume."""
        h = hashlib.sha256()

        def record(item):
            h.update(repr(item).encode("utf-8") + b"\0")

        def array(a):
            record((a.shape, a.dtype.str))
            h.update(np.ascontiguousarray(a).view(np.uint8))

        def sparse(q):
            record(q.shape)
            for a in (q.indptr, q.indices, q.data):
                array(a)

        record(
            (
                "stacked-1",
                self.response,
                self.beta_names,
                self.theta_names,
                self._priors,
                self._bounds,
                self.priors.a_shape,
                self.spatial.shape,
                self.spatial.fixed_a,
                self.spatial.islands,
                self.epsilon,
                self.jitter,
                self.order,
                self.stabilize,
            )
        )
        for key in self.spatial.ids:
            record(key)
        for t in self.splines.values():
            record((t.name, t.m, t.degree))
            array(t.knots)
            if t.column_means is not None:
                record("observation-centered")
                array(t.column_means)
        for a in (self.y, self.beta_mean, self.beta_sd):
            array(a)
        for q in (self.Z, self.A, *self.spatial.terms):
            sparse(q)
        return h.hexdigest()

    def prior_transform(self, u):
        """Map the Dynesty unit cube to the variance vector and optional anisotropy."""
        u = np.asarray(u, dtype=float)
        if u.shape != (self.ndim,) or not ((u >= 0) & (u <= 1)).all():
            raise ValueError(f"Expected {self.ndim} coordinates in [0,1]")
        values = [pr.quantile(u[j]) for j, pr in enumerate(self._priors)]
        if self.spatial.sample_a:
            lo, hi = self._bounds
            alpha, beta = self.priors.a_shape
            prob = u[-1] if alpha == beta == 1.0 else betaincinv(alpha, beta, u[-1])
            values.append(lo + (hi - lo) * prob)
        return np.asarray(values)

    def _parse(self, theta):
        t = np.asarray(theta, dtype=float)
        if t.shape != (self.ndim,) or not np.isfinite(t).all() or (t <= 0).any():
            raise ValueError(f"Expected finite positive parameters {self.theta_names}")
        a = float(t[-1]) if self.spatial.sample_a else self.spatial.fixed_a
        if a is not None and not 0 < a < 2:
            raise ValueError("Anisotropy must lie in (0,2)")
        return t[0], t[1 : 1 + len(self.splines)], t[1 + len(self.splines)], a

    def _evaluate(self, theta, epsilon):
        sigma2, variances, taug2, a = self._parse(theta)
        spatial_w = self.spatial.weights(a)
        scales = [1.0, *(1.0 / variances), *(w / taug2 for w in spatial_w)]
        log_prior = self._log_base + self.spatial.log_pdet(a) - self.spatial.rank * math.log(taug2)
        for term, var in zip(self.splines.values(), variances):
            log_prior -= (term.m - 2) * math.log(var)
        if self._cache is None:
            self._cache = Workspace(
                self.Z,
                self.gy,
                self.A,
                self._blocks(),
                self.order,
                self.splines.values(),
                self.stabilize,
            )
        centered, q, ld, lds, eps = self._cache.solve(
            1.0 / sigma2, scales, epsilon, self.jitter == "relative"
        )
        err = float(np.max(np.abs(self.A @ centered), initial=0))
        if err > 1e-7 * (1.0 + np.max(np.abs(centered))):
            raise NumericalError(f"Excessive constraint residual {err:g}")
        # Eq. 86 uses the original penalty. The jitter affects only the solve and determinant.
        residual = self.y0 - self.Z @ centered
        beta = centered[: self.p] / self.beta_sd
        penalty = beta @ beta
        for term, var in zip(self.splines.values(), variances):
            second = np.diff(centered[term.coef], n=2)
            penalty += (second @ second) / var
        gamma = centered[self.gamma]
        for w, unit in zip(spatial_w, self.spatial.terms):
            penalty += (w / taug2) * (gamma @ (unit @ gamma))
        ll = 0.5 * (
            log_prior
            - ld
            - lds
            - self.n * (math.log(2 * math.pi) + math.log(sigma2))
            - residual @ residual / sigma2
            - penalty
        )
        if not np.isfinite(ll):
            raise NumericalError("Nonfinite marginal likelihood")
        centered[: self.p] += self.beta_mean
        return Conditional(
            centered,
            float(ll),
            eps,
            float(log_prior),
            ld,
            lds,
            err,
            self._cache.scale is not None,
            self._cache,
            self._cache.generation,
            q,
        )

    def conditional(self, theta, *, epsilon=None):
        """Equation 86 and its conditional posterior. Override epsilon only for sensitivity checks."""
        eps = self.epsilon if epsilon is None else float(epsilon)
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError("epsilon must be finite and positive")
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                return self._evaluate(theta, eps)
        except (NumericalError, FloatingPointError, np.linalg.LinAlgError) as exc:
            raise NumericalError(
                f"{exc}. theta={np.asarray(theta).tolist()}, "
                f"epsilon={eps:g} ({self.jitter}). Check jitter and prior ranges."
            ) from exc

    def loglike(self, theta):
        return self.conditional(theta).loglike

    def sensitivity(self, theta, epsilons=(1e-5, 1e-6, 1e-7, 1e-8)):
        """Compare finite-jitter results at a representative point, leaving settings unchanged."""
        rows = []
        first = None
        for value in epsilons:
            try:
                c = self.conditional(theta, epsilon=value)
                if first is None:
                    first = c.mean
                rows.append(
                    {
                        "setting": value,
                        "epsilon": c.epsilon,
                        "loglike": c.loglike,
                        "logdet_restricted": c.logdet_post + c.logdet_S,
                        "max_change_from_first": np.max(np.abs(c.mean - first)),
                        "max_constraint_error": c.constraint_error,
                        "stabilized": c.stabilized,
                        "error": "",
                    }
                )
            except NumericalError as exc:
                rows.append({"setting": value, "error": str(exc)})
        return pd.DataFrame(rows)

    def curve(self, latent, name, values, *, total=True):
        """Evaluate f(u) or beta_u*u+f(u) with the original knots."""
        t = self.splines[name]
        latent = np.asarray(latent)
        values = np.atleast_1d(values)
        smooth = t.design(values) @ latent[t.coef]
        return smooth + latent[t.slope] * values if total else smooth

    def components(self, latent, *, center=False):
        """Decompose a mean or draw. Optional observation centering preserves eta."""
        latent = np.asarray(latent)
        if latent.shape != (self.N,):
            raise ValueError("Wrong length for the stacked latent vector")
        beta = latent[: self.p].copy()
        gamma = latent[self.gamma]
        out = {
            "y": self.y,
            "region_id": self.spatial.ids.take(self.obs_region),
            "spatial": gamma[self.obs_region],
            "eta": self.Z @ latent,
        }
        for t in self.splines.values():
            f = self.Z[:, t.coef] @ latent[t.coef]
            if center:
                shift = f.mean()
                f = f - shift
                beta[0] += shift
            out[f"f_{t.name}"] = f
            out[f"total_{t.name}"] = f + self.Z[:, t.slope].toarray().ravel() * beta[t.slope]
        out["fixed"] = self.Z[:, : self.p] @ beta
        regions = self.spatial.table()
        regions["gamma"] = gamma
        return {
            "beta": pd.Series(beta, index=self.beta_names, name="beta"),
            "b": {t.name: latent[t.coef].copy() for t in self.splines.values()},
            "regions": regions,
            "observations": pd.DataFrame(out),
        }
