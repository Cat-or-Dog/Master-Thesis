"""Restricted spatial solves, determinants and diagonal entries.

All factorizations here have the dimension of the spatial block or less.
Use direct restricted coordinates for small matrices. For sparse matrices
eliminate the unconstrained free nodes first, retaining a small dense border.
No geographic covariance matrix is materialized in a sparse backend.
"""

from __future__ import annotations

import numpy as np
from scipy import linalg as la
from scipy import sparse as sp
from scipy.sparse.linalg import splu


class NumericalError(ArithmeticError):
    """A numerical problem. The default sampler policy is to stop and report it."""


def sym(x):
    return (x + x.T) * 0.5


def chol(a):
    if not np.all(np.isfinite(a)):
        raise NumericalError("A nonfinite Hessian was encountered")
    try:
        return la.cholesky(a, lower=True, check_finite=False)
    except la.LinAlgError as e:
        raise NumericalError("Restricted precision lost positive definiteness") from e


def solve(L, b):
    return la.cho_solve((L, True), b, check_finite=False)


def logdet(L):
    return float(2.0 * np.log(L.diagonal()).sum())


def _diagonal(indptr, indices, values, scales):
    """Takahashi recursion in sorted CSC order, for L diag(scales) L'.

    Z contains the inverse entries on the lower filled pattern. For J the
    children of i, Z[J,i] = -Z[J,J] L[J,i] / L[i,i]. Detect structural
    cancellations which would invalidate a selected-entry recursion.
    """
    n = len(indptr) - 1
    Z = np.zeros_like(values)
    answer = np.empty(n)
    where = np.full(n, -1, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        a, b = indptr[i], indptr[i + 1]
        if a >= b or indices[a] != i or values[a] <= 0.0:
            raise ValueError("Invalid triangular factor")
        diag = values[a]
        for j in range(a + 1, b):
            where[indices[j]] = j
        for j in range(a + 1, b):
            col = indices[j]
            count = 0
            for k in range(indptr[col], indptr[col + 1]):
                r = where[indices[k]]
                if r >= 0:
                    count += 1
                    Z[j] -= Z[k] * values[r] / diag
                    if r != j:
                        Z[r] -= Z[k] * values[j] / diag
            if count != b - j:
                raise ValueError("Factor lacks the full symbolic clique")
        Z[a] = 1.0 / (diag * diag * scales[i])
        for j in range(a + 1, b):
            Z[a] -= Z[j] * values[j] / diag
            where[indices[j]] = -1
        answer[i] = Z[a]
    return answer


_compiled = None


def _selected():
    global _compiled
    if _compiled is None:
        try:
            from numba import njit

            _compiled = njit(cache=True)(_diagonal)
        except (ImportError, AttributeError, OSError, RuntimeError):
            # Incompatible optional runtimes and read-only installations
            # can still use the same numerical recursion in plain Python.
            _compiled = _diagonal
    return _compiled


def _cholmod_class():
    try:
        from sksparse.cholmod import CholeskyFactor
    except ImportError as exc:
        raise ImportError("Use scikit-sparse 0.5.0 or select backend='scipy'.") from exc
    from importlib.metadata import version
    if version("scikit-sparse") != "0.5.0":
        raise ImportError("This solver requires scikit-sparse==0.5.0")
    return CholeskyFactor


def choose_backend(backend, g):
    if backend == "auto":
        if g <= 128:
            return "dense"
        try:
            _cholmod_class()
        except ImportError:
            return "scipy"
        return "cholmod"
    if backend == "cholmod":
        _cholmod_class()
    if backend not in ("dense", "cholmod", "scipy"):
        raise ValueError("backend must be auto, scipy, cholmod or dense")
    return backend


class SparseFactor:
    """Numeric sparse factor. A CHOLMOD analysis can be reused by its owner."""

    def __init__(self, mat, owner):
        self.n = mat.shape[0]
        self.owner = owner
        self.cholmod = owner.backend == "cholmod"
        if self.cholmod:
            # Analyze again only if the pattern changes, e.g. rho exactly zero.
            from sksparse.cholmod import CholmodNotPositiveDefiniteError

            old = owner.cache
            if (
                old is None
                or not np.array_equal(old[0], mat.indptr)
                or not np.array_equal(old[1], mat.indices)
            ):
                fac = _cholmod_class()(mat, lower=True, order="amd")
                owner.analyses += 1
                owner.cache = (mat.indptr.copy(), mat.indices.copy(), fac)
            self.fac = owner.cache[2]
            try:
                self.fac.factorize(mat, ldl=False)
            except CholmodNotPositiveDefiniteError as exc:
                raise NumericalError(
                    "Nonpositive spatial pivot. Check the spatial precision and constraints."
                ) from exc
            self.ld = float(self.fac.logdet())
        else:
            try:
                self.fac = splu(
                    mat,
                    permc_spec="MMD_AT_PLUS_A",
                    diag_pivot_thresh=0.0,
                    options={"SymmetricMode": True},
                )
            except RuntimeError as exc:
                raise NumericalError(
                    "Sparse spatial factorization failed. Check rank and constraints."
                ) from exc
            self.pivots = self.fac.U.diagonal()
            if np.any(self.pivots <= 0) or not np.array_equal(
                self.fac.perm_r, self.fac.perm_c
            ):
                raise NumericalError("Expected a positive definite spatial minor")
            self.ld = float(np.log(self.pivots).sum())
        if not np.isfinite(self.ld):
            raise NumericalError("Invalid spatial log determinant")

    def solve(self, rhs):
        return np.asarray(self.fac.solve(np.asfortranarray(rhs))).reshape(rhs.shape)

    def diag(self):
        method = self.owner.method
        if method != "solve":
            if self.cholmod:
                L = self.fac.get_factor(kind="LL", lower=True).tocsc()
                perm = np.asarray(self.fac.perm)
                scales = np.ones(self.n)
            else:
                L = self.fac.L
                perm = np.argsort(self.fac.perm_c)
                scales = self.pivots
            L.sort_indices()
            try:
                rec = _selected()
                if rec is _diagonal and method == "auto" and self.n < 512:
                    return self._batch_diag()
                d = rec(L.indptr, L.indices, L.data, scales)
                result = np.empty_like(d)
                result[perm] = d
                if not np.all(np.isfinite(result)) or np.any(result <= 0):
                    raise ValueError("Invalid inverse diagonal")
                return result
            except ValueError:
                pass
                # A numerical zero removed from a sparse factor can break closure.
                # Direct solves still give the requested diagonal exactly.
        return self._batch_diag()

    def _batch_diag(self):
        n = self.n
        batch = self.owner.batch
        d = np.empty(n)
        for start in range(0, n, batch):
            idx = np.arange(start, min(n, start + batch))
            k = np.arange(len(idx))
            rhs = np.zeros((n, len(idx)), order="F")
            rhs[idx, k] = 1.0
            d[idx] = self.solve(rhs)[idx, k]
        return d


class SpatialSystem:
    """Prepare K+diag(w) for varying w and fixed row-orthonormal constraints A."""

    def __init__(self, A, backend, method, batch):
        self.A = np.asarray(A)
        self.r, self.g = A.shape
        self.backend, self.method, self.batch = backend, method, batch
        self.cache = None
        self.analyses = 0
        if (
            method not in ("auto", "selected", "solve")
            or not isinstance(batch, int)
            or batch < 1
        ):
            raise ValueError(
                "Use variance_method='auto', 'selected' or 'solve' and rhs_batch >= 1"
            )
        if backend == "dense":
            self.V = la.null_space(A) if self.r else np.eye(self.g)
        elif self.r:
            # A[:, anchors] is invertible. For these IGMRFs A spans ker(K).
            self.anchors = la.qr(A, mode="economic", pivoting=True, check_finite=False)[
                2
            ][: self.r]
            self.free = np.setdiff1d(np.arange(self.g), self.anchors)

    def __getstate__(self):
        return {**self.__dict__, "cache": None}

    def prepare(self, K):
        """One per hyperparameter configuration. The spatial off-diagonals stay fixed."""
        if self.backend == "dense":
            self.base = sym(self.V.T @ (K @ self.V))
        elif self.r:
            f, a = self.free, self.anchors
            self.base = K[:, f][f, :].tocsc()
            self.cross = np.column_stack((K[:, a][f, :].toarray(), self.A[:, f].T))
            self.border = np.zeros((2 * self.r, 2 * self.r))
            self.border[: self.r, : self.r] = K[:, a][a, :].toarray()
            self.border[self.r :, : self.r] = self.A[:, a]
            self.border[: self.r, self.r :] = self.A[:, a].T
        else:
            self.base = K

    def factor(self, w):
        if self.backend == "dense":
            return DenseRestricted(self.V, self.base, w)
        return SparseRestricted(self, w)


class DenseRestricted:
    def __init__(self, V, base, w):
        self.V = V
        self.L = chol(base + V.T @ (w[:, None] * V))
        self.ld = logdet(self.L)

    def solve(self, rhs):
        return self.V @ solve(self.L, self.V.T @ rhs)

    def diag(self):
        x = la.solve_triangular(self.L, self.V.T, lower=True, check_finite=False)
        return np.einsum("ij,ij->j", x, x)


class SparseRestricted:
    """Exact constrained block elimination, including singular unrestricted K.

    For H=K+diag(w), the upper-left block of [H A'; A 0]^{-1} is the
    kriging covariance, and abs(det) is det_S(H) since AA'=I. Eliminate
    the free nodes first. Only the remaining 2r by 2r border is indefinite.
    If H is singular, these identities follow by continuity as jitter -> 0.
    """

    def __init__(self, system, w):
        self.sys = s = system
        f = s.free if s.r else slice(None)
        # Updating the stored diagonal retains structural zeros at rho=0.
        B = s.base.copy()
        B.setdiag(B.diagonal() + w[f])
        B.sort_indices()
        self.base = SparseFactor(B, s)
        self.ld = self.base.ld
        if s.r:
            e, r = s.anchors, s.r
            H = s.border.copy()
            H[np.arange(r), np.arange(r)] += w[e]
            U = self.base.solve(s.cross)
            small = sym(H - s.cross.T @ U)
            sign, val = np.linalg.slogdet(small)
            if sign != (-1) ** r or not np.isfinite(val):
                raise NumericalError("Singular constraint border")
            self.ld += val
            self.T = np.zeros((s.g, 2 * r))
            self.T[f, :] = -U
            self.T[e, :r] = np.eye(r)
            self.lu = la.lu_factor(small, check_finite=False)

    def solve(self, rhs):
        if not self.sys.r:
            return self.base.solve(rhs)
        f = self.sys.free
        out = self.T @ la.lu_solve(self.lu, self.T.T @ rhs, check_finite=False)
        out[f] += self.base.solve(rhs[f])
        return out

    def diag(self):
        d = self.base.diag()
        if not self.sys.r:
            return d
        v = la.lu_solve(self.lu, self.T.T, check_finite=False)
        out = np.einsum("ij,ji->i", self.T, v)
        out[self.sys.free] += d
        return out
