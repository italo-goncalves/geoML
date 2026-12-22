"""The node protocol: propagate stamps, simulate draws, predict pairs them.

Simulations originate at GP nodes and are carried pathwise by the operation
nodes above them, so the moment path must generate no random draws at all --
a `LinearCombination` used to draw one simulation per parent inside its
`propagate` and throw it away, which is the regression the counting test
exists to catch. The other tests pin the protocol's guards: `simulate`
without its paired `propagate` refuses, and `predict` no longer has an
`n_sim=0` shape.
"""
import numpy as np
import pandas as pd
import pytest
import tensorflow as tf

import geoml
import geoml.latent as latent
import geoml.latent.network as network


COLS = ["X", "Y"]


def _points(n=10, seed=42):
    rng = np.random.default_rng(seed)
    return geoml.data.PointData(
        pd.DataFrame(rng.uniform(0, 100, (n, 2)), columns=COLS), COLS)


def _network():
    """A GP whose moments propagate through a LinearCombination."""
    geoml.set_seed(1234)
    root = latent.BasicInput(_points(),
                             transform=geoml.transform.Isotropic(40))
    combined = latent.LinearCombination(
        latent.BasicGP(root, size=2), latent.BasicGP(root, size=2))
    top = latent.BasicGP(combined, size=1)
    top.refresh(1e-6)
    return top


def _locations(n=7):
    rng = np.random.default_rng(0)
    return tf.constant(rng.uniform(0, 100, (n, 2)), tf.float64)


def test_moment_path_draws_no_normals(monkeypatch):
    top = _network()

    calls = []
    original = network._simulation_normals

    def counting(shape, seed, key=None):
        calls.append(tuple(shape))
        return original(shape, seed, key=key)

    monkeypatch.setattr(network, "_simulation_normals", counting)

    top.propagate(_locations())
    assert calls == []

    top.predict(_locations(), n_sim=3)
    assert len(calls) > 0


def test_simulate_before_propagate_raises():
    geoml.set_seed(1234)
    root = latent.BasicInput(_points(),
                             transform=geoml.transform.Isotropic(40))
    gp = latent.BasicGP(root, size=1)
    gp.refresh(1e-6)

    with pytest.raises(RuntimeError, match="propagate"):
        gp.simulate(3)


def test_zero_simulations_are_refused():
    top = _network()
    with pytest.raises(ValueError, match="n_sim"):
        top.predict(_locations(), n_sim=0)


def test_predict_returns_four_values():
    top = _network()
    out = top.predict(_locations(5), n_sim=2)

    assert len(out) == 4
    mu, var, sims, exp_var = out
    assert tuple(sims.shape) == (1, 5, 2)
    assert tuple(mu.shape) == (1, 5, 1)
    assert tuple(var.shape) == (1, 5)
    assert tuple(exp_var.shape) == (1, 5)


def test_a_linear_head_on_the_input_trains_finite():
    """`Linear.refresh` used to build the inducing variance from the
    parent's inducing *points*, so a Linear node straight on an input fed
    coordinates to the kernel as variances and the bound was NaN from the
    first iteration."""
    import geoml.kernels as kr
    import geoml.likelihood as lk
    import geoml.transform as tr
    coords = np.asarray(geoml.data.Grid2D(start=[-5, -5], end=[5, 5],
                                          n=[6, 6]).coordinates, dtype=float)
    data = geoml.data.PointData.from_array(coords, ["X", "Y"])
    data.add_continuous_variable("v", coords[:, 1])
    root = geoml.latent.BasicInput(
        geoml.data.Grid2D(start=[-5, -5], end=[5, 5], n=[7, 7]),
        tr.Isotropic(3.0))
    head = geoml.latent.Linear(root, size=3)
    gp = geoml.latent.BasicGP(head, kernel=kr.Matern52())
    model = geoml.models.VGPNetwork(
        data, "v", lk.Gaussian(), gp,
        options=geoml.models.GPOptions(verbose=False))
    model.train_full(max_iter=3)
    assert np.all(np.isfinite(model.training_log))
    gp.refresh()  # eagerly, so the attribute is a value rather than a graph tensor
    assert np.all(np.isfinite(np.asarray(head.inducing_points_variance[0])))


def test_exponentiation_takes_the_log_normal_moments():
    """`exp(sqrt(amp_scale) f + amp_mean)` of a Gaussian `f` is log-normal:
    its mean and variance are the node's, against draws and in closed form,
    where the parent is as uncertain as its prior."""
    geoml.set_seed(1234)
    root = latent.BasicInput(_points(),
                             transform=geoml.transform.Isotropic(20))
    node = latent.Exponentiation(latent.BasicGP(root, size=1))
    node.parameters["amp_mean"].set_value(0.7)
    node.parameters["amp_scale"].set_value(0.3)
    node.refresh(1e-6)
    x = tf.constant(np.random.default_rng(0).uniform(-100, 200, (50, 2)))

    parent_mean, parent_var = node.parent.propagate(x)
    mean, variance = node.propagate(x)
    f_mean = np.asarray(parent_mean).ravel()
    f_var = np.asarray(parent_var).ravel()
    mean, variance = np.asarray(mean).ravel(), np.asarray(variance).ravel()
    assert np.median(f_var) > 0.5

    m, v = np.sqrt(0.3) * f_mean + 0.7, 0.3 * f_var
    np.testing.assert_allclose(mean, np.exp(m + v / 2), rtol=1e-10)
    np.testing.assert_allclose(variance, np.exp(2 * m + v) * np.expm1(v),
                               rtol=1e-10)

    draws = np.random.default_rng(1).standard_normal((200000, 50))
    values = np.exp(np.sqrt(0.3) * (f_mean + np.sqrt(f_var) * draws) + 0.7)
    np.testing.assert_allclose(mean, values.mean(0), rtol=2e-2)
    np.testing.assert_allclose(variance, values.var(0), rtol=2e-2)
