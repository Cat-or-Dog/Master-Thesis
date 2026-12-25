"""Spatial indexing, intrinsic precision components and generalized determinants."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sksparse.cholmod import CholeskyFactor


def _index(ids):
    labels = pd.Index(ids, tupleize_cols=False)
    if not len(labels) or not labels.is_unique or labels.hasnans:
        raise ValueError("Spatial IDs must be nonempty, unique and nonmissing")
    return labels


def _lookup(ids, obs):
    loc = ids.get_indexer(obs)
    if (loc < 0).any():
        missing = pd.Index(obs)[loc < 0].unique()[:5].tolist()
        raise ValueError(f"Unknown spatial IDs {missing}. Check ID types and index_base.")
    return loc


def _path(k):
    if k == 1:
        return sp.csc_matrix((1, 1))
    d = sp.diags([-1.0, 1.0], [0, 1], shape=(k - 1, k), format="csc")
    return (d.T @ d).tocsc()


def _cofactor_logdet(q, labels, sizes):
    """Delete one vertex per component, then apply the weighted matrix tree theorem."""
    _, roots = np.unique(labels, return_index=True)
    keep = np.ones(q.shape[0], dtype=bool)
    keep[roots] = False
    if not keep.any():
        return 0.0
    minor = q[:, keep].tocsr()[keep, :].tocsc()
    factor = CholeskyFactor(minor, lower=True, order="amd")
    factor.factorize(minor, ldl=False)
    value = float(factor.logdet() + np.log(sizes).sum())
    if not np.isfinite(value):
        raise ArithmeticError("Nonfinite spatial log determinant. Check graph weights.")
    return value


@dataclass
class Spatial:
    """Construct via grid(), from_file(), from_polygons(), from_edges() or from_adjacency()."""

    ids: pd.Index
    terms: tuple
    constraints: sp.csr_matrix
    component: np.ndarray
    degree: np.ndarray
    shape: tuple[int, int] | None = None
    index_base: int = 1
    eigen: tuple | None = None
    graph_logdet: float | None = None
    islands: str | None = None
    fixed_a: float | None = None

    @property
    def g(self):
        return len(self.ids)

    @property
    def rank(self):
        return self.g - self.constraints.shape[0]

    @property
    def sample_a(self):
        return self.shape is not None and self.fixed_a is None

    @classmethod
    def grid(cls, n_rows, n_cols, *, index_base=1, fixed_a=None):
        """Column-major R/spam indexing. Use fixed_a=1 for an isotropic grid."""
        if any(not isinstance(t, (int, np.integer)) or t < 1 for t in (n_rows, n_cols)):
            raise ValueError("Grid dimensions must be positive integers")
        nr, nc = int(n_rows), int(n_cols)
        g = nr * nc
        if g < 2 or index_base not in (0, 1):
            raise ValueError("Use at least two cells and index_base=0 or 1")
        if fixed_a is not None and not 0 < fixed_a < 2:
            raise ValueError("fixed_a must be in (0,2)")
        if min(nr, nc) == 1 and fixed_a is None:
            fixed_a = 1.0  # one direction only, confounded with spatial scale
        qr = sp.kron(sp.eye(nc), _path(nr), format="csc")
        qc = sp.kron(_path(nc), sp.eye(nr), format="csc")
        lam = tuple(4 * np.sin(np.pi * np.arange(k) / (2 * k)) ** 2 for k in (nr, nc))
        ac = sp.csr_matrix(np.full((1, g), 1 / np.sqrt(g)))
        ids = pd.RangeIndex(index_base, index_base + g)
        return cls(
            ids,
            (qr, qc),
            ac,
            np.zeros(g, dtype=int),
            qr.diagonal() + qc.diagonal(),
            (nr, nc),
            index_base,
            eigen=lam,
            fixed_a=fixed_a,
        )

    @classmethod
    def from_adjacency(cls, ids, W, *, islands="iid"):
        """Undirected nonnegative weights. One ICAR constraint per non-singleton component.

        islands='iid' gives each singleton an independent N(0,tau_gamma2).
        'zero' fixes singleton effects at 0. 'error' rejects isolates.
        """
        ids = _index(ids)
        g = len(ids)
        if islands not in {"iid", "zero", "error"}:
            raise ValueError("islands must be 'iid', 'zero' or 'error'")
        if isinstance(W, pd.DataFrame) and not (W.index.equals(ids) and W.columns.equals(ids)):
            raise ValueError("Labeled adjacency rows and columns must match ids in order")
        w = sp.csr_matrix(W, dtype=float, copy=True)
        w.sum_duplicates()
        w.eliminate_zeros()
        if w.shape != (g, g) or not np.isfinite(w.data).all() or (w.data < 0).any():
            raise ValueError("W must be a finite nonnegative g by g matrix in spatial ID order")
        if w.diagonal().any() or (w != w.T).nnz:
            raise ValueError("W must be symmetric with a zero diagonal. Avoid row standardization.")
        ncomp, labels = connected_components(w, directed=False)
        sizes = np.bincount(labels, minlength=ncomp)
        isolated = sizes[labels] == 1
        if isolated.any():
            info = f"{isolated.sum()} isolated region(s) including {ids[isolated][:5].tolist()}"
            if islands == "error":
                raise ValueError(info)
            warnings.warn(
                f"{info}. Using islands={islands!r}. Check boundaries and IDs.", stacklevel=2
            )
        degree = np.diff(w.indptr)
        q = sp.diags(np.asarray(w.sum(axis=1)).ravel(), format="csc") - w.tocsc()
        logdet = _cofactor_logdet(q, labels, sizes)
        if islands == "iid" and isolated.any():
            q = q + sp.diags(isolated.astype(float), format="csc")
        active = (sizes > 1) | (islands == "zero")
        nodes = np.flatnonzero(active[labels])
        rows = (np.cumsum(active) - 1)[labels[nodes]]
        ac = sp.csr_matrix(
            (1 / np.sqrt(sizes[labels[nodes]]), (rows, nodes)), shape=(int(active.sum()), g)
        )
        if ac.shape[0] == g:
            raise ValueError(
                "All effects would be fixed at zero. Check polygons or use islands='iid'."
            )
        return cls(ids, (q.tocsc(),), ac, labels, degree, graph_logdet=logdet, islands=islands)

    @classmethod
    def from_edges(cls, ids, edges, *, islands="iid"):
        """Rows (id1,id2) or (id1,id2,weight). Supply each undirected edge once."""
        ids = _index(ids)
        e = pd.DataFrame(edges)
        if not len(e):
            return cls.from_adjacency(ids, sp.csr_matrix((len(ids), len(ids))), islands=islands)
        if e.shape[1] not in (2, 3):
            raise ValueError("Edges need two ID columns and an optional weight column")
        i, j = (_lookup(ids, e.iloc[:, k]) for k in (0, 1))
        w = e.iloc[:, 2].to_numpy(dtype=float) if e.shape[1] == 3 else np.ones(len(i))
        if (w <= 0).any() or (i == j).any():
            raise ValueError("Provide positive edge weights and no self-loops")
        half = sp.csr_matrix((w, (np.minimum(i, j), np.maximum(i, j))), shape=(len(ids), len(ids)))
        if half.nnz != len(i):
            raise ValueError("Duplicate edge. Provide each undirected pair once.")
        return cls.from_adjacency(ids, half + half.T, islands=islands)

    @classmethod
    def from_polygons(cls, ids, geometries, *, contiguity="rook", islands="iid"):
        """Binary contiguity for Shapely Polygon or MultiPolygon objects, e.g. gdf.geometry."""
        from shapely import STRtree

        ids = _index(ids)
        geoms = list(geometries)
        if len(geoms) != len(ids) or contiguity not in {"rook", "queen"}:
            raise ValueError("Supply one polygon per ID and contiguity='rook' or 'queen'")
        for key, geom in zip(ids, geoms):
            if (
                getattr(geom, "geom_type", "") not in {"Polygon", "MultiPolygon"}
                or geom.is_empty
                or not geom.is_valid
            ):
                raise ValueError(f"Invalid, empty or non-polygon geometry for {key!r}")
        tree = STRtree(geoms)
        rows, cols = [], []
        for i, geom in enumerate(geoms):
            for j in tree.query(geom, predicate="intersects"):
                if j <= i:
                    continue
                other = geoms[j]
                if not geom.touches(other):
                    raise ValueError(f"Overlapping polygon interiors for {ids[i]!r} and {ids[j]!r}")
                # DE-9IM position 5 is boundary/boundary. Dimension 1 means a shared line.
                if contiguity == "queen" or geom.relate_pattern(other, "****1****"):
                    rows.append(i)
                    cols.append(j)
        half = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(ids), len(ids)))
        return cls.from_adjacency(ids, half + half.T, islands=islands)

    @classmethod
    def from_file(cls, path, *, id_column, contiguity="rook", islands="iid", layer=None):
        """GeoJSON via Shapely. Other vector files (e.g. .gpkg, .shp) via GeoPandas."""
        path = Path(path)
        if path.suffix.lower() in {".json", ".geojson"} and layer is None:
            from shapely.geometry import shape

            with path.open(encoding="utf-8-sig") as src:
                features = json.load(src)["features"]
            ids = [f["properties"][id_column] for f in features]
            geoms = [shape(f["geometry"]) if f.get("geometry") else None for f in features]
        else:
            import geopandas as gpd

            gdf = gpd.read_file(path, **({} if layer is None else {"layer": layer}))
            ids, geoms = gdf[id_column], gdf.geometry
        return cls.from_polygons(ids, geoms, contiguity=contiguity, islands=islands)

    def locate(self, df, region):
        """Observation -> spatial column. Duplicates and unobserved areas are supported."""
        if region is None:
            if self.shape is None or len(df) != self.g:
                raise ValueError("Specify region. Implicit ordering requires a complete grid.")
            return np.arange(self.g)
        if isinstance(region, tuple):
            if self.shape is None or len(region) != 2:
                raise ValueError("A (row_column, col_column) pair requires a grid")
            coords = df.loc[:, list(region)].to_numpy(dtype=float) - self.index_base
            if (
                not np.isfinite(coords).all()
                or (np.floor(coords) != coords).any()
                or (coords < 0).any()
                or (coords >= self.shape).any()
            ):
                raise ValueError("Invalid grid coordinates. Check n_rows, n_cols and index_base.")
            row, col = coords.astype(np.int64).T
            return row + self.shape[0] * col
        return _lookup(self.ids, df[region])

    def weights(self, a=None):
        if self.shape is None:
            if a is not None:
                raise ValueError("Grid anisotropy a is undefined for the regional ICAR")
            return (1.0,)
        if a is None:
            a = self.fixed_a
        if a is None or not 0 < a < 2 or (self.fixed_a is not None and a != self.fixed_a):
            raise ValueError("Specify a valid grid anisotropy in (0,2) consistent with fixed_a")
        return (a, 2.0 - a)

    def precision(self, a=None):
        """Unscaled precision, for inspection."""
        return sum(w * q for w, q in zip(self.weights(a), self.terms))

    def log_pdet(self, a=None):
        w = self.weights(a)
        if self.shape is None:
            return self.graph_logdet
        lr, lc = self.eigen
        positive = (w[0] * lr[:, None] + w[1] * lc[None, :]).ravel()[1:]
        return float(np.log(positive).sum())

    def table(self):
        out = pd.DataFrame(
            {
                "region_id": self.ids,
                "component": self.component + 1,
                "neighbors": self.degree.astype(int),
            }
        )
        if self.shape is not None:
            out["row"] = np.arange(self.g) % self.shape[0] + self.index_base
            out["col"] = np.arange(self.g) // self.shape[0] + self.index_base
        return out
