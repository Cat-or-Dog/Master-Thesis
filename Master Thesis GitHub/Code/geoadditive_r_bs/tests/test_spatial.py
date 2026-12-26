from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from geoadditive import GeoadditiveModel, Spatial
from shapely.geometry import Polygon, box


@pytest.mark.parametrize("base", [0, 1])
def test_spam_order_and_repeated_observations(base):
    grid = Spatial.grid(4, 3, index_base=base)
    a = 0.3
    q = grid.precision(a)
    assert q[0, 1] == pytest.approx(-a) and q[0, 4] == pytest.approx(-(2 - a)) and q[3, 4] == 0
    df = pd.DataFrame({"r": [0, 3, 1, 1], "c": [1, 2, 0, 0], "id": [4, 11, 1, 1]}) + base
    loc = grid.locate(df, ("r", "c"))
    np.testing.assert_array_equal(loc, [4, 11, 1, 1])
    np.testing.assert_array_equal(loc, grid.locate(df, "id"))
    with pytest.raises(ValueError):
        grid.locate(df, None)
    with pytest.raises(ValueError):
        grid.locate(df.assign(r=0.5), ("r", "c"))
    with pytest.raises(ValueError):
        grid.locate(df.assign(id=13), "id")
    with pytest.raises(ValueError):
        grid.precision(2.0)


def test_weighted_components_and_cofactor():
    labels = [33, 52, 10, 49, 88, 77]
    e = [(33, 49, 0.5), (33, 10, 1.5), (10, 49, 3.0), (52, 88, 0.8)]
    for policy in ["zero", "iid"]:
        with pytest.warns(UserWarning):
            s = Spatial.from_edges(labels, e, islands=policy)
        q = s.precision().toarray()
        eig = np.linalg.eigvalsh(q)
        assert s.log_pdet() == pytest.approx(np.log(eig[eig > 1e-10]).sum(), abs=1e-12)
        assert s.rank == (3 if policy == "zero" else 4)
        np.testing.assert_allclose(s.constraints @ q, 0.0, atol=1e-12)
        assert q[5, 5] == (policy == "iid")
        with pytest.raises(ValueError):
            s.precision(1.0)
    with pytest.raises(ValueError, match="isolated"):
        Spatial.from_edges(labels, e, islands="error")


def test_geometries_and_corner_contact():
    geoms = [box(0, 0, 1, 1), box(1, 0.2, 2, 1), box(1, 1, 2, 2)]
    ids = ["A", "B", "C"]
    rook = Spatial.from_polygons(ids, geoms)
    queen = Spatial.from_polygons(ids, geoms, contiguity="queen")
    assert rook.degree.tolist() == [1, 2, 1]
    assert queen.degree.tolist() == [2, 2, 2]
    assert queen.precision()[0, 2] == -1
    assert rook.precision()[0, 2] == 0
    with pytest.raises(ValueError, match="Overlapping"):
        Spatial.from_polygons(ids[:2], [geoms[0], box(0.5, 0.5, 2, 2)])
    with pytest.raises(ValueError, match="Invalid"):
        Spatial.from_polygons(["A"], [Polygon([(0, 0), (1, 1), (0, 1), (1, 0)])])


def test_geojson_repeats_and_unobserved():
    data = Path(__file__).resolve().parent / "data"
    with pytest.warns(UserWarning):
        s = Spatial.from_file(data / "districts.geojson", id_column="code", islands="iid")
    df = pd.read_csv(data / "regions.csv")
    m = GeoadditiveModel(df, spatial=s, region="district", linear="x1", nonlinear="x2", n_basis=8)
    np.testing.assert_array_equal(s.ids.take(m.obs_region), df.district)
    assert s.g == 9 and m.n == 40 and "R06" not in set(df.district)
    assert m.Z[:, m.gamma].getnnz(axis=0)[s.ids.get_loc("R06")] == 0
    assert m.theta_names == ("sigma2", "tau2_x2", "tau_gamma2")
    assert np.isfinite(m.loglike([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError):
        s.locate(df, None)


@pytest.mark.parametrize("ext", [".gpkg", ".shp"])
def test_vector_io(tmp_path, ext):
    gpd = pytest.importorskip("geopandas")
    gdf = gpd.GeoDataFrame(
        {"CODE": ["a", "z", "b"]}, crs="EPSG:3857", geometry=[box(i, 0, i + 1, 1) for i in range(3)]
    )
    path = tmp_path / ("map" + ext)
    gdf.to_file(path)
    s = Spatial.from_file(path, id_column="CODE")
    assert list(s.ids) == ["a", "z", "b"]
    np.testing.assert_array_equal(s.degree, [1, 2, 1])


def test_no_constraints_all_iid_and_no_smooth():
    with pytest.warns(UserWarning):
        spatial = Spatial.from_adjacency(["a", "b"], sp.csr_matrix((2, 2)))
    df = pd.DataFrame({"Y": [1.0, 2.0, 1.0], "r": ["b", "b", "a"]})
    m = GeoadditiveModel(df, spatial=spatial, region="r")
    assert m.k == 0 and m.rank == m.N
    assert np.isfinite(m.loglike([1.0, 2.0]))


@pytest.mark.parametrize(
    "w", [[[0, 1], [0, 0]], [[1, 1], [1, 1]], [[0, -2], [-2, 0]], [[0, np.nan], [np.nan, 0]]]
)
def test_bad_graphs(w):
    with pytest.raises(ValueError):
        Spatial.from_adjacency(["a", "b"], w)
    with pytest.raises(ValueError):
        Spatial.from_edges(["a", "b"], [("a", "b"), ("b", "a")])
    with pytest.raises(ValueError):
        Spatial.from_adjacency(["a", "a"], np.zeros((2, 2)))
