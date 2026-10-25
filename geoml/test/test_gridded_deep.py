"""`GriddedVGP` on a network with a hidden node: a gridded node the leaf
reads beside the coordinates, propagated realization by realization.

The construction and its refusals; the hidden node's realizations at its
prior; a pinned hidden node reducing the bound to the dense marginal
likelihood of the leaf it leaves; the derivatives the Gauss-Newton grid
sites read, against finite differences; the E-step raising the bound and
moving the hidden node; training; a prediction mixing the realizations;
a sample-based extent through a `Scale`; and a save keeping the lot.
"""
import numpy as np
import pytest
import tensorflow as tf

import geoml
import geoml.gridded as gridded
from geoml.gridded.interpolation import HiddenReading, Interpolation

SPACING = 1.0 / 12.0


def _field(x):
    # a band folded along a sinusoid: what a hidden coordinate unfolds
    s = x[:, 1] - 0.5 - 0.15 * np.sin(2 * np.pi * x[:, 0])
    return np.sin(2 * np.pi * s / 0.5)


def _data(n=80, seed=0, noise=0.1):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, (n, 2))
    data = geoml.data.PointData.from_array(x)
    data.add_continuous_variable("V", _field(x)
                                 + noise * rng.standard_normal(n))
    return data


def _network(scaled=False, hidden_points=9):
    coordinates = gridded.Coordinates([SPACING, SPACING],
                                      extent=[[0.0, 0.0], [1.0, 1.0]])
    hidden = gridded.GP(coordinates)
    reads = gridded.Scale(hidden) if scaled else hidden
    leaf = gridded.GP(gridded.Concatenate(coordinates, reads),
                      hidden_points=hidden_points)
    return leaf, hidden


def _model(data=None, likelihood=None, **kwargs):
    geoml.set_seed(7)
    leaf, hidden = _network(**kwargs)
    likelihood = likelihood or geoml.likelihood.Gaussian(
        geoml.warping.Identity(1))
    model = gridded.GriddedVGP(data or _data(), {"V": likelihood}, leaf,
                               options=geoml.models._ModelOptions(
                                   verbose=False))
    likelihood.parameters["noise"].set_value(np.full([1, 1, 1], 0.01))
    return model, leaf, hidden


def test_the_network_is_deep_and_the_hidden_node_has_unit_variance():
    model, leaf, hidden = _model()
    assert model.deep and model.n_realizations == gridded.model.REALIZATIONS
    assert model._hidden == [hidden] and model.members == [leaf]
    assert hidden.parameters["amplitude"].fixed
    assert not leaf.parameters["amplitude"].fixed
    size = hidden.grid.size
    assert model.parameters["grid_location_0"].shape == (size,)
    np.testing.assert_allclose(
        model.parameters["hidden_extent_0"].get_value(),
        [[-4.0], [4.0]])
    # a hidden range is three to four and a half of its axis's spacings
    ranges = np.asarray(leaf.parameters["ranges"].get_value())
    spacing = 8.0 / 8
    assert 3.0 * spacing <= ranges[2] <= 4.5 * spacing


def test_a_network_reads_one_coordinate_grid():
    a = gridded.Coordinates([SPACING, SPACING])
    b = gridded.Coordinates([SPACING, SPACING])
    leaf = gridded.GP(gridded.Concatenate(a, gridded.GP(b)))
    with pytest.raises(ValueError):
        gridded.GriddedVGP(_data(), {"V": geoml.likelihood.Gaussian()}, leaf)
    with pytest.raises(ValueError):
        gridded.GP(gridded.Concatenate(a, b))


def test_the_hidden_realizations_follow_its_prior():
    model, leaf, hidden = _model()
    outputs, units, inputs = model._forward(refresh=True)
    draws = np.asarray(outputs[id(hidden)])
    assert draws.shape == (model.n_realizations, hidden.grid.size, 1)
    np.testing.assert_allclose(inputs[id(leaf)], draws)
    # prior sites: a unit-variance field, its realizations independent
    assert 0.4 < np.var(draws) < 1.8
    assert abs(np.corrcoef(draws[0, :, 0], draws[1, :, 0])[0, 1]) < 0.5


def _pin(model, hidden, values):
    # grid sites so precise that the hidden node is these values, to a
    # hundredth, in every realization (float32 holds a site matrix of this
    # condition, not much more)
    model.parameters["grid_location_0"].set_value(values * 1e4)
    model.parameters["grid_precision_0"].set_value(np.full(len(values), 1e4))


def test_a_pinned_hidden_node_leaves_the_leafs_marginal_likelihood():
    model, leaf, hidden = _model()
    points = hidden.grid.points()
    values = np.cos(3.0 * points[:, 0]) + points[:, 1] - 0.5
    _pin(model, hidden, values)
    model.e_step(sweeps=2, refresh=False)
    outputs, units, inputs = model._forward()
    np.testing.assert_allclose(np.asarray(outputs[id(hidden)])[..., 0],
                               np.broadcast_to(values, (model.n_realizations,
                                                 len(values))),
                               atol=0.05)
    # the leaf against the dense model at those hidden values: y ~ N(μ,
    # W Σ Wᵀ + noise + τ²), one realization's rows standing for all
    w = model._interpolations[0]
    reading = HiddenReading(w, values[None, :, None], model._axes(leaf),
                            np.asarray(leaf.parameters["ranges"]
                                       .get_value())[2:], tf.float32)
    rows = reading.to_dense().numpy().astype(float)
    prior = leaf.prior(tf.float64)
    k = prior.matvec(tf.eye(prior.size, dtype=tf.float64)).numpy()
    cross = rows @ k @ rows.T
    residual = np.maximum(prior.amplitude ** 2 - np.diag(cross), 0.0)
    y = model.y[0][:, 0]
    mean = float(model._means()[0])
    covariance = cross + np.diag(0.01 + residual)
    _, logdet = np.linalg.slogdet(covariance)
    r = y - mean
    dense = -0.5 * (r @ np.linalg.solve(covariance, r) + logdet
                    + len(y) * np.log(2 * np.pi))
    leaf_unit = model._leaf_unit(inputs)
    value, _, _, (mu, var) = model._unit_bound(leaf_unit, [1, 2])
    expected = model._expected(y, mu + mean, var,
                               np.asarray(leaf_unit.residual, float))
    leaf_bound = value + np.sum(expected) / model.n_realizations
    assert abs(leaf_bound - dense) <= 0.05 * max(1.0, abs(dense)) + 0.5


def test_the_hidden_derivative_is_a_finite_difference():
    model, leaf, hidden = _model()
    outputs, units, inputs = model._forward(refresh=True)
    leaf_unit = model._leaf_unit(inputs)
    grid = model._member_grid_mean(leaf_unit, leaf)
    values = inputs[id(leaf)].astype(float)
    derivative = model._derivative(leaf, values, grid, None)
    points = model._points(leaf)
    ranges = np.asarray(leaf.parameters["ranges"].get_value())[2:]
    h = 1e-3
    for j in (50, 140, 200):
        bumped = []
        for sign in (1, -1):
            v = values.copy()
            v[:, j, 0] += sign * h
            reading = HiddenReading(points, v, model._axes(leaf), ranges,
                                    tf.float64)
            bumped.append(reading.apply(tf.constant(grid, tf.float64))
                          .numpy().reshape(model.n_realizations, -1)[:, j])
        np.testing.assert_allclose(derivative[:, j, 0],
                                   (bumped[0] - bumped[1]) / (2 * h),
                                   rtol=2e-2, atol=2e-3)


def test_the_gauss_newton_gradient_is_the_linearized_fits_slope():
    model, leaf, hidden = _model()
    outputs, units, inputs = model._forward(refresh=True)
    leaf_unit = model._leaf_unit(inputs)
    rng = np.random.default_rng(1)
    a = rng.standard_normal(leaf_unit.link.n_rows)
    b = -np.abs(rng.standard_normal(leaf_unit.link.n_rows))
    g, _ = model._gauss_newton(hidden, outputs, units, inputs, leaf_unit,
                               a, b)
    # Σ_rows a μ_rows / S, μ the leaf's mean read with the hidden values
    # moved at one grid point
    grid = model._member_grid_mean(leaf_unit, leaf)
    ranges = np.asarray(leaf.parameters["ranges"].get_value())[2:]
    values = inputs[id(leaf)].astype(float)
    w = model._interpolations[0]

    def fit(v):
        reading = HiddenReading(w, v, model._axes(leaf), ranges, tf.float64)
        mu = reading.apply(tf.constant(grid, tf.float64)).numpy()
        rows = np.concatenate([s * w.n_rows + model._site_location
                               for s in range(model.n_realizations)])
        return np.sum(a * mu[rows]) / model.n_realizations

    h = 1e-3
    for j in np.argsort(-np.abs(g))[:3]:
        up, down = values.copy(), values.copy()
        up[:, j, 0] += h
        down[:, j, 0] -= h
        np.testing.assert_allclose(g[j], (fit(up) - fit(down)) / (2 * h),
                                   rtol=3e-2, atol=1e-3)


def test_the_e_step_raises_the_bound_and_moves_the_hidden_node():
    model, leaf, hidden = _model()
    model.e_step(sweeps=1)
    start, _ = model.log_likelihood()
    record = model.e_step(sweeps=8)
    end, _ = model.log_likelihood()
    assert end > start
    precision = np.asarray(model.parameters["grid_precision_0"].get_value())
    assert np.max(precision) > 10 * gridded.model.SITE_START
    assert record["clipped"] == 0


def test_training_raises_the_bound_and_prediction_mixes_the_realizations():
    model, leaf, hidden = _model()
    model.e_step()
    start, _ = model.log_likelihood()
    model.train(evaluations=12, epochs=2)
    end, _ = model.log_likelihood()
    assert end > start
    target = geoml.data.PointData.from_array(
        np.random.default_rng(4).uniform(0.05, 0.95, (30, 2)))
    model.predict(target, n_sim=8)
    variable = target.variables["V"]
    latent = np.asarray(variable.latent_variance.values, float)
    sims = np.asarray(variable.simulations)
    assert np.all(np.isfinite(sims)) and np.all(latent > 0)
    # the mixture's variance is each realization's plus the spread of
    # their means, so no realization's latent variance exceeds it
    state, inputs = model._prediction(0)
    x = np.asarray(target.coordinates, float)
    readings = [model._reading(leaf, Interpolation(
        leaf.grid, leaf.to_frame(x), model.dtype), inputs[id(leaf)])]
    at = state["unit"].link.at(readings, n_sim=model.n_realizations)
    _, per, _, _ = model._read(state, at)
    per = np.asarray(per).reshape(model.n_realizations, -1)
    assert np.all(latent >= per.mean(axis=0) - 1e-5)


def test_a_scaled_hidden_axis_takes_its_extent_from_the_realizations():
    model, leaf, hidden = _model(scaled=True)
    scale = model.leaf.parent.parents[1]
    scale.parameters["scale"].set_value([0.3])
    outputs, _, inputs = model._forward(refresh=True)
    extent = np.asarray(model.parameters["hidden_extent_0"].get_value())
    values = inputs[id(leaf)]
    lo, hi = np.quantile(values, [0.001, 0.999])
    assert extent[0, 0] < lo and extent[1, 0] > hi
    assert extent[1, 0] - extent[0, 0] < 4.0
    np.testing.assert_allclose(leaf.hidden_extent, extent)


def test_a_reopened_deep_model_predicts_the_same(tmp_path):
    model, leaf, hidden = _model(scaled=True)
    model.e_step(sweeps=4)
    first = geoml.data.PointData.from_array(
        np.random.default_rng(5).uniform(0.1, 0.9, (20, 2)))
    model.predict(first, n_sim=4)
    model.save(tmp_path / "deep")
    reopened = geoml.models.VGPNetwork.open(tmp_path / "deep")
    assert reopened.deep
    second = geoml.data.PointData.from_array(
        np.random.default_rng(5).uniform(0.1, 0.9, (20, 2)))
    reopened.predict(second, n_sim=4)
    np.testing.assert_allclose(
        np.asarray(second.variables["V"].latent_mean.values, float),
        np.asarray(first.variables["V"].latent_mean.values, float),
        atol=1e-4)
    np.testing.assert_allclose(np.asarray(second.variables["V"].simulations),
                               np.asarray(first.variables["V"].simulations),
                               atol=1e-4)


def test_the_cooperative_blocks_are_the_nodes():
    model, leaf, hidden = _model(scaled=True)
    names = model._names()
    blocks = [[names[i] for i in block] for block in model._blocks()]
    assert sorted(map(sorted, blocks)) == sorted(map(sorted, [
        ["GP.ranges", "GP.ranges"],
        ["Scale.scale"],
        ["GP.ranges"] * 3 + ["GP.amplitude", "Gaussian.noise",
                             "GriddedVGP.mean"]]))
    model.e_step(sweeps=2)
    start, _ = model.log_likelihood()
    model.train(evaluations=24, epochs=1, cooperative=True)
    end, _ = model.log_likelihood()
    assert end > start
