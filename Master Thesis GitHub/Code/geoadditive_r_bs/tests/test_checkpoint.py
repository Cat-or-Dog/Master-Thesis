"""Interrupt just after an actual timed checkpoint, then restore and compare to a full run."""

from pathlib import Path

import dynesty
import numpy as np
import pandas as pd
import pytest
from geoadditive.model import GeoadditiveModel
from geoadditive.sampling import load_results, resume_nested, run_nested, save_results
from geoadditive.spatial import Spatial


def make_model(kind):
    rng = np.random.default_rng(92)
    df = pd.DataFrame(
        {"Y": rng.normal(size=15), "x": rng.uniform(size=15), "id": np.arange(15) % 5}
    )
    if kind == "static":
        return GeoadditiveModel(df, spatial=Spatial.grid(3, 5), nonlinear="x", n_basis=5)
    spatial = Spatial.from_edges(range(5), [(0, 1), (1, 3), (3, 2), (4, 1), (4, 2)])
    return GeoadditiveModel(df, spatial=spatial, region="id", nonlinear="x", n_basis=5)


@pytest.mark.parametrize("kind", ["static", "dynamic"])
def test_crash_and_restore(tmp_path, monkeypatch, kind):
    model = make_model(kind)
    options = {
        "sampler": kind,
        "nlive": 18,
        "dlogz": 1.2,
        "seed": 4321,
        "bound": "single",
        "sample": "rslice",
        "print_progress": False,
    }
    if kind == "dynamic":
        options.update(nlive_batch=14, n_effective=180, maxbatch=1)
    whole, stats = run_nested(model, **options)
    cp = tmp_path / "nested.save"
    cls = dynesty.sampler.Sampler if kind == "static" else dynesty.DynamicNestedSampler
    save = cls.save

    def interrupt(self, fname):
        save(self, fname)
        if self.it >= 10:
            raise KeyboardInterrupt("simulated failure")

    with monkeypatch.context() as patch:
        patch.setattr(cls, "save", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run_nested(model, **options, checkpoint_file=cp, checkpoint_every=0.0)
    assert cp.is_file() and not Path(str(cp) + ".tmp").exists()
    with pytest.raises(FileExistsError):
        run_nested(model, **options, checkpoint_file=cp)
    changed = make_model(kind)
    changed.epsilon *= 2.0
    with pytest.raises(ValueError, match="changed"):
        run_nested(changed, **options, checkpoint_file=cp, resume=True)
    m2, restored, t = resume_nested(cp, print_progress=False)
    assert t["versions"] == {"dynesty": "3.2.0", "scikit-sparse": "0.5.0"}
    assert t["failures"] == 0 and t["like_calls"] == stats["like_calls"]
    np.testing.assert_array_equal(restored.samples, whole.samples)
    np.testing.assert_allclose(restored.logz, whole.logz, atol=1e-10)
    r2, t2 = run_nested(model, **options, checkpoint_file=cp, resume=True)
    np.testing.assert_array_equal(r2.samples, whole.samples)
    file = tmp_path / "final.pkl"
    save_results(file, m2, r2, t2)
    m3, r3, t3 = load_results(file)
    assert t3 == t2 and model.fingerprint() == m3.fingerprint()
    np.testing.assert_array_equal(r3.samples, whole.samples)
    assert m3.loglike(r3.samples[5]) == pytest.approx(r3.logl[5])


def test_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        resume_nested(tmp_path / "missing.save")
