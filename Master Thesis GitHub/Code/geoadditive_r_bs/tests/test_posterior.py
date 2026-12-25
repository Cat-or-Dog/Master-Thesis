from types import SimpleNamespace

import numpy as np
import pandas as pd
from geoadditive import (
    GeoadditiveModel,
    Spatial,
    draw_moments,
    iter_latent_draws,
    latent_moments,
    posterior_mean,
    posterior_weights,
    summarize_theta,
)


def example():
    model = GeoadditiveModel(
        pd.DataFrame({"Y": [0.9, -1.0, 0.5, 1.1]}), spatial=Spatial.grid(2, 2, fixed_a=1.0)
    )
    r = SimpleNamespace(
        samples=np.array([[0.4, 0.15], [1.8, 2.3]]), logwt=np.log([0.25, 0.75]) - 1000.0
    )
    return model, r


def test_total_variance_and_weights():
    m, r = example()
    w = posterior_weights(r)
    np.testing.assert_allclose(w, [0.25, 0.75])
    means, vars_ = [], []
    for theta in r.samples:
        cond = m.conditional(theta)
        means.append(cond.mean)
        vars_.append(cond.variances(np.arange(m.N)))
    mean = w @ np.asarray(means)
    var = w @ np.asarray(vars_) + w @ ((means - mean) ** 2)
    stats = latent_moments(m, r, np.arange(m.N))
    np.testing.assert_allclose(stats["mean"], mean)
    np.testing.assert_allclose(stats["sd"] ** 2, var)
    np.testing.assert_allclose(posterior_mean(m, r), mean)
    np.testing.assert_allclose(posterior_mean(m, r, n_theta=100), mean)
    np.testing.assert_allclose(summarize_theta(m, r)["mean"], w @ r.samples)


def test_online_joint_draws():
    m, r = example()
    x = np.stack(list(iter_latent_draws(m, r, 100, seed=12)))
    obs = (m.Z @ x.T).T
    s = draw_moments(m, r, 100, seed=12)
    np.testing.assert_allclose(s["latent_mean"], x.mean(axis=0))
    np.testing.assert_allclose(s["latent_sd"], x.std(axis=0, ddof=1))
    np.testing.assert_allclose(s["eta_mean"], obs.mean(axis=0))
    np.testing.assert_allclose(s["eta_sd"], obs.std(axis=0, ddof=1))
