"""Data validation, observation models, and constrained RW2 coordinates."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy import linalg as la
from scipy import sparse as sp
from scipy.interpolate import BSpline
from scipy.special import expit, gammaln

from .spatial import orthorows


def names(items):
    items = (items,) if isinstance(items, str) else tuple(items)
    if any(not isinstance(n, str) or not n for n in items) or len(set(items)) != len(
        items
    ):
        raise ValueError("Provide unique, nonempty predictor names")
    return items


def per_term(value, keys, label):
    if isinstance(value, Mapping):
        if set(value) != set(keys):
            raise ValueError(f"{label} keys must match nonlinear names {keys}")
        out = [value[k] for k in keys]
    elif np.isscalar(value):
        out = [value] * len(keys)
    else:
        out = list(value)
    if len(out) != len(keys) or not all(isinstance(z, (int, np.integer)) for z in out):
        raise ValueError(f"{label} requires an integer or one integer per smooth")
    return list(map(int, out))


def column(df, spec, label):
    if isinstance(spec, str):
        if spec not in df:
            raise ValueError(f"Unknown column {spec!r} for {label}")
        spec = df[spec]
    a = np.asarray(spec, dtype=float)
    if a.ndim == 0:
        a = np.full(len(df), float(a))
    if a.shape != (len(df),) or not np.isfinite(a).all():
        raise ValueError(f"{label} requires one finite value per observation")
    return a.copy()


@dataclass
class Smooth:
    name: str
    degree: int
    knots: np.ndarray
    B: sp.csr_matrix
    K: np.ndarray
    A: np.ndarray
    transform: np.ndarray
    coef: slice
    white: slice

    @classmethod
    def make(cls, name, x, m, degree, basis, trend, center, breaks, start, white):
        d = degree
        if d < 1 or np.ptp(x) <= 0:
            raise ValueError(f"{name} must vary and degree must be positive")
        if breaks is not None:
            grid = np.asarray(breaks, dtype=float)
            if (
                basis != "r_bs"
                or grid.ndim != 1
                or grid.size < 2
                or not np.isfinite(grid).all()
                or np.any(np.diff(grid) <= 0)
                or grid[0] > x.min()
                or grid[-1] < x.max()
            ):
                raise ValueError(
                    "Explicit knots require r_bs and strictly increasing breakpoints including both boundaries"
                )
            m = len(grid) + d - 1
        else:
            if m < max(3, d + 1):
                raise ValueError(
                    f"Invalid n_basis for {name}. Need at least max(3,degree+1)"
                )
            grid = np.linspace(x.min(), x.max(), m - d + 1)
        if m < 3 or np.any(np.diff(grid) <= 0):
            raise ValueError(f"Too few distinct breakpoints for {name}")
        if basis == "r_bs":
            knots = np.r_[np.repeat(grid[0], d), grid, np.repeat(grid[-1], d)]
        elif basis == "extended":
            knots = x.min() + np.ptp(x) * np.arange(-d, m + 1, dtype=float) / (m - d)
            knots[d], knots[m] = x.min(), x.max()
        else:
            raise ValueError("spline_basis must be r_bs or extended")
        B = sp.csr_matrix(BSpline.design_matrix(x, knots, d, extrapolate=False))
        B.eliminate_zeros()
        if trend == "covariate":
            # The centered x row spans the same constraint space as the raw row.
            if center:
                raise ValueError(
                    "With trend='covariate' the smooth is already centered. Use center_splines=False."
                )
            A = orthorows(
                np.vstack((np.asarray(B.sum(axis=0)).ravel(), B.T @ (x - x.mean())))
            )
        elif trend == "coefficient":
            A = orthorows(np.vstack((np.ones(m), np.arange(m) - (m - 1.0) / 2)))
            if center:
                B = sp.csr_matrix(B.toarray() - np.asarray(B.mean(axis=0)))
        else:
            raise ValueError("trend must be covariate or coefficient")
        D2 = np.diff(np.eye(m), n=2, axis=0)
        # alpha = sqrt(tau2) N z. Enforcing D2 N = I and A N = 0 gives
        # a normalized N(0,I) prior in z even for non-null-space constraints.
        stacked = np.vstack((D2, A))
        if np.linalg.matrix_rank(stacked) != m:
            raise ValueError(
                f"Constraints on {name} do not remove both RW2 null directions"
            )
        N = la.solve(stacked, np.eye(m)[:, : m - 2], check_finite=False)
        return cls(
            name,
            d,
            knots,
            B,
            D2.T @ D2,
            A,
            N,
            slice(start, start + m),
            slice(white, white + m - 2),
        )


class Observations:
    def __init__(self, df, response, family, offset, exposure, trials):
        self.family = family = family.lower()
        if family not in ("poisson", "binomial", "bernoulli", "gaussian"):
            raise ValueError("Use poisson, bernoulli, binomial or gaussian")
        self.y = y = column(df, response, "response")
        self.offset = column(df, offset, "offset")
        if family != "gaussian" and (np.any(y < 0) or np.any(y != np.floor(y))):
            raise ValueError("Counts must be nonnegative integers")
        if exposure is not None:
            if family != "poisson":
                raise ValueError("Only Poisson uses exposure")
            e = column(df, exposure, "exposure")
            if np.any(e <= 0):
                raise ValueError("Poisson exposure must be strictly positive")
            self.offset += np.log(e)
        if trials is not None and family != "binomial":
            raise ValueError("trials is only used for binomial responses")
        self.trials = None
        if family == "poisson":
            self.constant = -float(gammaln(y + 1).sum())
        elif family != "gaussian":
            if trials is None and family == "binomial":
                raise ValueError("Specify trials for binomial or choose bernoulli")
            self.trials = N = column(df, 1 if trials is None else trials, "trials")
            if np.any(N <= 0) or np.any(N != np.floor(N)) or np.any(y > N):
                raise ValueError("Require integer trials >= 1 and 0 <= y <= trials")
            self.constant = float(
                (gammaln(N + 1) - gammaln(y + 1) - gammaln(N - y + 1)).sum()
            )

    def stats(self, t, noise, derivatives=True):
        """Return log likelihood, score, curvature, and third derivative in eta."""
        y = self.y
        if self.family == "poisson":
            with np.errstate(over="ignore", invalid="ignore"):
                lam = np.exp(t)
                ll = self.constant + float(y @ t - lam.sum())
            if not derivatives:
                return ll
            return ll, y - lam, lam, -lam
        if self.family == "gaussian":
            e = y - t
            ll = -0.5 * (len(y) * (np.log(2 * np.pi) + np.log(noise)) + e @ e / noise)
            if not derivatives:
                return ll
            return ll, e / noise, np.full(len(t), 1 / noise), np.zeros_like(t)
        N = self.trials
        # Stable for both tails, including all-success and zero-success rows.
        ll = self.constant - float(
            y @ np.logaddexp(0.0, -t) + (N - y) @ np.logaddexp(0.0, t)
        )
        if not derivatives:
            return ll
        p = expit(t)
        q = expit(-t)
        c = N * p * q
        return ll, y * q - (N - y) * p, c, -c * (q - p)
