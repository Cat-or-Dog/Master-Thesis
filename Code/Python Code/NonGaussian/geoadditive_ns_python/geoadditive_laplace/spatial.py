"""Spatial precision choices. All precision matrices below are unscaled."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


def _index(ids):
    idx = pd.Index(ids, tupleize_cols=False)
    if not len(idx) or idx.hasnans or not idx.is_unique:
        raise ValueError("Spatial IDs must be unique, nonempty and nonmissing")
    return idx


def _lookup(ids, obs):
    out = ids.get_indexer(obs)
    if (out < 0).any():
        raise ValueError(
            f"Unknown region IDs {pd.Index(obs)[out < 0].unique()[:5].tolist()}. Check types and index_base."
        )
    return out


def _matrix(ids, W):
    if isinstance(W, pd.DataFrame) and not (
        W.index.equals(ids) and W.columns.equals(ids)
    ):
        raise ValueError("Both matrix axes must be in ids order")
    mat = sp.csc_matrix(W, dtype=float, copy=True)
    mat.sum_duplicates()
    mat.eliminate_zeros()
    if mat.shape != (len(ids), len(ids)) or not np.isfinite(mat.data).all():
        raise ValueError("Provide a finite square matrix in spatial ID order")
    if (mat != mat.T).nnz:
        raise ValueError("Use symmetric weights or a symmetric precision")
    return mat


def _path(n):
    if n == 1:
        return sp.csc_matrix((1, 1))
    d = sp.diags([-1.0, 1.0], [0, 1], shape=(n - 1, n))
    return (d.T @ d).tocsc()


def _rw2(n):
    if n < 3:
        return sp.csc_matrix((n, n))
    d = sp.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    return (d.T @ d).tocsc()


def orthorows(A):
    if A.shape[0] == 0:
        return A
    scales = np.linalg.norm(A, axis=1)
    if not (np.all(np.isfinite(A)) and np.all(scales > 0)):
        raise ValueError("Invalid constraints")
    scaled = A / scales[:, None]
    if np.linalg.matrix_rank(scaled) != A.shape[0]:
        raise ValueError("Dependent constraints")
    return np.linalg.qr(scaled.T, mode="reduced")[0].T.copy()


@dataclass
class Spatial:
    """Use grid, from_edges, from_adjacency or from_precision.

    terms always give K = terms[0] + shape_parameter * terms[1] when
    a second term exists. For kind='anisotropic', the order is column-major.
    """

    ids: pd.Index
    kind: str
    terms: tuple
    A: np.ndarray
    parameter: str | None = None
    fixed: float | None = None
    shape: tuple | None = None
    index_base: int = 1
    islands: str | None = None

    @property
    def g(self):
        return len(self.ids)

    @property
    def sample_name(self):
        return self.parameter if self.fixed is None else None

    @property
    def constraints(self):
        return sp.csr_matrix(self.A)

    @classmethod
    def from_adjacency(cls, ids, W, *, kind="icar", fixed_rho=None, islands="error"):
        """Symmetric, nonnegative, zero-diagonal adjacency. Repeated observations are allowed."""
        kind = kind.lower()
        ids = _index(ids)
        if kind not in {"icar", "icar2", "car"}:
            raise ValueError("Adjacency supports icar, icar2 and car")
        if fixed_rho is not None and (kind != "car" or not 0 <= fixed_rho < 1):
            raise ValueError("fixed_rho is for proper CAR and must be in [0,1)")
        if islands not in {"iid", "error"}:
            raise ValueError("Use islands='iid' or 'error'")
        W = _matrix(ids, W)
        if W.diagonal().any() or (W.data < 0).any():
            raise ValueError(
                "Adjacency must have zero diagonal and nonnegative entries. Use from_precision for a precision matrix."
            )
        degree = np.asarray(W.sum(1)).ravel()
        alone = degree == 0
        if alone.any() and islands == "error":
            raise ValueError(
                f"Isolated areas {ids[alone][:5].tolist()}. Check W or set islands='iid'."
            )
        D = sp.diags(np.where(alone, 1.0, degree), format="csc")
        if kind == "car":
            if alone.all() and fixed_rho is None:
                raise ValueError(
                    "An all-island graph cannot identify rho. Use fixed_rho=0."
                )
            return cls(
                ids,
                kind,
                (D, -W),
                np.empty((0, len(ids))),
                "rho",
                fixed_rho,
                islands=islands,
            )
        ncomp, label = connected_components(W, directed=False)
        sizes = np.bincount(label, minlength=ncomp)
        used = sizes > 1
        loc = np.flatnonzero(~alone)
        A = np.zeros((int(used.sum()), len(ids)))
        A[(np.cumsum(used) - 1)[label[loc]], loc] = 1 / np.sqrt(sizes[label[loc]])
        K = D - W
        if kind == "icar2":
            K = K.T @ K
        return cls(ids, kind, (K.tocsc(),), A, islands=islands)

    @classmethod
    def from_edges(cls, ids, edges, **options):
        """One (left ID, right ID[, weight]) per undirected edge."""
        ids = _index(ids)
        edges = pd.DataFrame(edges)
        if len(edges) == 0:
            return cls.from_adjacency(
                ids, sp.csc_matrix((len(ids), len(ids))), **options
            )
        if edges.shape[1] not in (2, 3):
            raise ValueError("Provide two ID columns and optional weights")
        i, j = (_lookup(ids, edges.iloc[:, k]) for k in (0, 1))
        w = (
            np.ones(len(i))
            if edges.shape[1] == 2
            else edges.iloc[:, 2].to_numpy(dtype=float)
        )
        if np.any(i == j) or np.any(w <= 0):
            raise ValueError("Use strictly positive edge weights and no self-loops")
        half = sp.csr_matrix(
            (w, (np.minimum(i, j), np.maximum(i, j))), shape=(len(ids), len(ids))
        )
        if half.nnz != len(i):
            raise ValueError("List each undirected edge exactly once")
        return cls.from_adjacency(ids, half + half.T, **options)

    @classmethod
    def grid(
        cls,
        n_rows,
        n_cols,
        *,
        kind=None,
        index_base=1,
        fixed_a=None,
        fixed_rho=None,
        neighborhood="rook",
    ):
        """Choose icar (default), anisotropic, icar2, rw2d or car.

        Passing fixed_a without kind selects the anisotropic family.
        Spatial.grid(nr, nc, kind="anisotropic") estimates a.
        """
        if any(
            not isinstance(n, (int, np.integer)) or n <= 0 for n in (n_rows, n_cols)
        ):
            raise ValueError("Positive integer grid dimensions required")
        nr, nc = int(n_rows), int(n_cols)
        g = nr * nc
        if g < 2 or index_base not in (0, 1) or neighborhood not in {"rook", "queen"}:
            raise ValueError(
                "Use >=2 cells, index_base=0 or 1, and rook or queen neighbors"
            )
        kind = (
            ("anisotropic" if fixed_a is not None else "icar")
            if kind is None
            else kind.lower()
        )
        if fixed_a is not None and (kind != "anisotropic" or not 0 < fixed_a < 2):
            raise ValueError("fixed_a is for an anisotropic grid and must lie in (0,2)")
        ids = pd.RangeIndex(index_base, index_base + g)
        I, J = sp.eye(nr), sp.eye(nc)
        R, C = _path(nr), _path(nc)
        qr = sp.kron(J, R, format="csc")
        qc = sp.kron(C, I, format="csc")
        if kind in {"anisotropic", "rw2d"}:
            if neighborhood != "rook" or fixed_rho is not None:
                raise ValueError(
                    "This grid uses its own difference operator. Omit fixed_rho and queen contiguity."
                )
            if kind == "anisotropic":
                if min(nr, nc) == 1 and fixed_a is None:
                    raise ValueError("Fix a on a one-dimensional lattice")
                # a*(I_nc kron R_nr) + (2-a)*(R_nc kron I_nr)
                obj = cls(
                    ids,
                    kind,
                    (2 * qc, (qr - qc).tocsc()),
                    np.full((1, g), 1 / np.sqrt(g)),
                    "a",
                    fixed_a,
                )
            else:
                if min(nr, nc) < 2:
                    raise ValueError("rw2d needs at least two rows and two columns")
                # Sum of squared second differences and twice the squared mixed difference.
                K = sp.kron(J, _rw2(nr)) + sp.kron(_rw2(nc), I) + 2 * sp.kron(C, R)
                t = np.arange(g)
                A = orthorows(np.vstack((np.ones(g), t % nr, t // nr)))
                obj = cls(ids, kind, (K.tocsc(),), A)
        else:
            Q = qr + qc
            W = sp.diags(Q.diagonal()) - Q
            if neighborhood == "queen":
                W += sp.kron(
                    sp.diags(C.diagonal()) - C, sp.diags(R.diagonal()) - R, format="csc"
                )
            obj = cls.from_adjacency(ids, W, kind=kind, fixed_rho=fixed_rho)
        obj.shape = (nr, nc)
        obj.index_base = int(index_base)
        return obj

    @classmethod
    def from_precision(cls, ids, Q, *, constraints=None):
        """Fixed unscaled structure. Rows of constraints must span ker(Q).

        Use no constraints for an SPD matrix. Positive definiteness on
        the allowed subspace is also checked by the model factorization.
        """
        ids = _index(ids)
        K = _matrix(ids, Q)
        A = (
            np.zeros((0, len(ids)))
            if constraints is None
            else (
                constraints.toarray()
                if sp.issparse(constraints)
                else np.atleast_2d(np.asarray(constraints, dtype=float))
            )
        )
        if A.ndim != 2 or A.shape[1] != len(ids) or A.shape[0] >= len(ids):
            raise ValueError(
                "Provide one constraint per null direction and at least one free area effect"
            )
        A = orthorows(A.astype(float))
        scale = np.max(np.abs(K.data), initial=0.0)
        if scale == 0:
            raise ValueError("Custom spatial precision is zero")
        if np.max(np.abs(K @ A.T), initial=0) > 1e-10 * scale:
            raise ValueError(
                "Constraint rows must span the null space of the custom precision"
            )
        # A tiny roundoff pivot can otherwise make an incomplete null space
        # look positive definite. Check numerical rank directly for small inputs.
        if len(ids) <= 512:
            eig = np.linalg.eigvalsh(K.toarray() / scale)
            threshold = np.finfo(float).eps * len(ids) * np.max(np.abs(eig))
            if eig[0] < -threshold or np.count_nonzero(eig <= threshold) != len(A):
                raise ValueError(
                    "Custom precision must be positive semidefinite with one constraint per null direction"
                )
        return cls(ids, "custom", (K,), A)

    def locate(self, df, region):
        if region is None:
            if self.shape is None or len(df) != self.g:
                raise ValueError(
                    "Supply region=column or a (row, col) pair. Implicit ordering requires a complete grid."
                )
            return np.arange(self.g)
        if isinstance(region, tuple):
            if self.shape is None or len(region) != 2:
                raise ValueError("A pair of region columns requires a grid")
            ij = df.loc[:, list(region)].to_numpy(dtype=float) - self.index_base
            if not (
                np.isfinite(ij).all()
                and (np.floor(ij) == ij).all()
                and (ij >= 0).all()
                and (ij < self.shape).all()
            ):
                raise ValueError("Grid indices invalid. Check index_base, nr, nc.")
            return (ij[:, 0] + self.shape[0] * ij[:, 1]).astype(np.int64)
        return _lookup(self.ids, df[region])

    def precision(self, value=None, *, a=None, rho=None):
        """Unscaled precision, for inspection or matching the external model."""
        if a is not None or rho is not None:
            if (
                value is not None
                or a is not None
                and self.parameter != "a"
                or rho is not None
                and self.parameter != "rho"
            ):
                raise ValueError("Wrong spatial parameter")
            value = a if a is not None else rho
        if self.parameter is None:
            if value is not None:
                raise ValueError("This spatial structure has no shape parameter")
            return self.terms[0].copy()
        if self.fixed is not None:
            if value is not None and value != self.fixed:
                raise ValueError("Inconsistent fixed spatial parameter")
            value = self.fixed
        if value is None or not (
            0 < value < 2 if self.parameter == "a" else 0 <= value < 1
        ):
            raise ValueError("Supply a in (0,2) or rho in [0,1) as appropriate")
        if self.kind == "car":
            K = self.terms[1].astype(float, copy=True)
            K.data *= value
            K.setdiag(self.terms[0].diagonal())
            K.sort_indices()
            return K
        return (self.terms[0] + value * self.terms[1]).tocsc()
