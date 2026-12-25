"""Equations 70-85 and 89-92. This module owns all mutable CHOLMOD state."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy import linalg
from sksparse.cholmod import CholeskyFactor, CholmodNotPositiveDefiniteError


class NumericalError(ArithmeticError):
    """The requested numerical likelihood could not be evaluated."""


def _entries(matrix, offset, n):
    """Map lower triangular coordinates to monotonically indexed CSC keys."""
    part = sp.tril(matrix, format="coo")
    part.sum_duplicates()
    keys = (part.col.astype(np.int64) + offset) * n + (part.row.astype(np.int64) + offset)
    return keys, part.data


def project(q, v):
    """Apply I-QQ' twice to suppress roundoff without allocating an N by N projector."""
    if not q.shape[1]:
        return v
    result = v - q @ (q.T @ v)
    return result - q @ (q.T @ result)


class Workspace:
    """One symbolic analysis for a fixed union pattern, plus a reusable RHS buffer."""

    def __init__(self, z, gy, constraints, blocks, order, splines, stabilize):
        n = z.shape[1]
        self.n = n
        self.k = constraints.shape[0]
        self.generation = 0
        self.stabilize = stabilize
        # The union must survive exact numeric cancellations in Z'Z + Q.
        gkeys, gdata = _entries(z.T @ z, 0, n)
        terms = [_entries(q, offset, n) for offset, q in blocks]
        diagonal = np.arange(n, dtype=np.int64) * (n + 1)
        # Optional auxiliary extension only for small spline blocks. No dense
        # region-by-region matrix is introduced, even on a retry.
        boosts = []
        if stabilize != "off":
            for term in splines:
                if term.m <= 256:
                    c = term.constraint
                    key, value = _entries(c.T @ c, term.coef.start, n)
                    boosts.append((key, value, term.coef))
        keys = np.unique(
            np.concatenate([gkeys, diagonal] + [key for key, _ in terms] + [b[0] for b in boosts])
        )
        pattern = sp.csc_matrix((np.ones(keys.size), (keys % n, keys // n)), shape=(n, n))
        pattern.sort_indices()
        self.matrix = pattern
        self.gram = np.zeros(keys.size)
        self.gram[np.searchsorted(keys, gkeys)] = gdata
        self.terms = [(np.searchsorted(keys, key), value) for key, value in terms]
        self.boosts = [(np.searchsorted(keys, key), value, sl) for key, value, sl in boosts]
        self.diagonal = np.searchsorted(keys, diagonal)
        self.factor = CholeskyFactor(pattern, lower=True, order=order)
        self.perm = np.asarray(self.factor.perm).copy()
        self.rhs = np.empty((n, self.k + 1), order="F")
        if self.k:
            constraints[:, self.perm].T.toarray(out=self.rhs[:, : self.k])
        self.gy_perm = gy[self.perm]

    def _factorize(self, eps):
        self.scale = None
        if self.stabilize != "always":
            try:
                self.factor.factorize(self.matrix, ldl=False, beta=eps)
                if self.stabilize == "off" or self.factor.rcond >= self.n * np.finfo(float).eps:
                    return
            except CholmodNotPositiveDefiniteError:
                if self.stabilize == "off":
                    raise
        # V' A' H A V=0. Lifting only removed spline directions improves
        # conditioning of the auxiliary system without changing V' Q_eps V.
        data = self.matrix.data
        data[self.diagonal] += eps
        for ind, value, sl in self.boosts:
            data[ind] += value * data[self.diagonal[sl]].mean()
        # Symmetric equilibration. Use P D for the RHS and D P' after backsolves.
        d = 1.0 / np.sqrt(data[self.diagonal])
        self.scale = d
        data *= d[self.matrix.indices]
        data *= np.repeat(d, np.diff(self.matrix.indptr))
        self.factor.factorize(self.matrix, ldl=False, beta=0.0)
        if self.factor.rcond < self.n * np.finfo(float).eps:
            raise NumericalError(
                f"Auxiliary precision still nearly singular after scaling "
                f"(CHOLMOD rcond={self.factor.rcond:.3g})"
            )

    def solve(self, inv_noise, weights, epsilon, relative):
        self.generation += 1
        data = self.matrix.data
        np.multiply(self.gram, inv_noise, out=data)
        for (ind, values), scale in zip(self.terms, weights, strict=True):
            data[ind] += values * scale
        eps = float(epsilon * data[self.diagonal].mean()) if relative else float(epsilon)
        self.last_eps = eps
        if not (np.isfinite(data).all() and np.isfinite(eps) and eps > 0):
            raise NumericalError("Nonfinite precision or invalid epsilon")
        # CHOLMOD adds beta I in the numeric factorization. It never enters the prior.
        try:
            self._factorize(eps)
            if not self.factor.is_ll:
                raise NumericalError("Expected an LL' factor")
            logdet = float(self.factor.logdet())
            self.rhs[:, -1] = self.gy_perm * inv_noise
            rhs = self.rhs
            if self.scale is not None:
                logdet -= 2.0 * float(np.log(self.scale).sum())
                rhs = rhs * self.scale[self.perm, None]
            u_v = self.factor.solve(rhs, system="L").reshape(self.rhs.shape)
        except CholmodNotPositiveDefiniteError as exc:
            raise NumericalError("CHOLMOD failed to find a positive pivot") from exc
        if not np.isfinite(logdet) or not np.isfinite(u_v).all():
            raise NumericalError("Nonfinite factor or forward solve")
        if self.k:
            q, r = linalg.qr(u_v[:, :-1], mode="economic", overwrite_a=True, check_finite=False)
            diag = np.abs(np.diag(r))
            if not (np.isfinite(diag).all() and (diag > 0).all()):
                raise NumericalError("Transformed constraints lost rank")
            logdet_s = 2.0 * float(np.log(diag).sum())
        else:
            q = np.empty((self.n, 0))
            logdet_s = 0.0
        mean = self.backward(project(q, u_v[:, -1]))
        return mean, q, logdet, logdet_s, eps

    def backward(self, v):
        out = np.empty_like(v)
        out[self.perm] = self.factor.solve(v, system="Lt").reshape(v.shape)
        if self.scale is not None:
            out *= self.scale
        if not np.isfinite(out).all():
            raise NumericalError("Nonfinite backward solve")
        return out

    def variances(self, q, indices):
        # ||Pi L^{-1} P e_i||^2 for a small requested subset, avoiding cancellation.
        rhs = np.zeros((self.n, len(indices)), order="F")
        inv_perm = np.empty_like(self.perm)
        inv_perm[self.perm] = np.arange(self.n)
        rhs[inv_perm[indices], np.arange(len(indices))] = (
            1.0 if self.scale is None else self.scale[indices]
        )
        v = self.factor.solve(rhs, system="L").reshape(rhs.shape)
        v = project(q, v)
        return np.einsum("ij,ij->j", v, v)
