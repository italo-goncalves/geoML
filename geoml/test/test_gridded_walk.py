"""`gridded.Walk`: the coordinate grid's points moved along a gridded vector
field, read by a gridded node on a grid of its own.

The walk's reading against the same rows built by hand, with its quadratic
forms and cross-covariances against dense ``W Σ Wᵀ``; the Keys gradient
against finite differences; a constant field walking as a translation;
Euler's first order as the step shrinks; the walk starting as the
identity, every realization walking the field's mean and the field's
ranges capped; the adjoint gradient the field's sites read against finite
differences, and their diagonal Gauss-Newton curvature against the exact
diagonal; no fold under the step's bound on a field at its prior, and the
search refusing a step past it; the E-step, training, prediction and a
save; a walk alone taking one realization, four copies of it giving its
bound and prediction.
"""
import numpy as np
import pytest
import tensorflow as tf

import geoml
import geoml.gridded as gridded
import geoml.gridded.model as gm
from geoml.gridded.grid import InducingGrid
from geoml.gridded.interpolation import (Interpolation, WalkReading,
                                         keys_gradient)
from geoml.gridded.link import Link
from geoml.gridded.prior import KroneckerPrior

SPACING = 1.0 / 12.0


def _data(n=80, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, (n, 2))
    s = x[:, 1] - 0.5 - 0.15 * np.sin(2 * np.pi * x[:, 0])
    data = geoml.data.PointData.from_array(x)
    data.add_continuous_variable("V", np.sin(2 * np.pi * s / 0.5)
                                 + 0.1 * rng.standard_normal(n))
    return data


def _model(step=0.02, n_steps=5, reach=None):
    geoml.set_seed(3)
    coordinates = gridded.Coordinates([SPACING, SPACING],
                                      extent=[[0.0, 0.0], [1.0, 1.0]])
    field = gridded.GP(coordinates, size=2)
    walk = gridded.Walk(field, step=step, n_steps=n_steps, reach=reach)
    leaf = gridded.GP(walk, isotropic=True)
    likelihood = geoml.likelihood.Gaussian(geoml.warping.Identity(1))
    model = gridded.GriddedVGP(_data(), {"V": likelihood}, leaf,
                               options=geoml.models._ModelOptions(
                                   verbose=False))
    likelihood.parameters["noise"].set_value(np.full([1, 1, 1], 0.01))
    return model, field, walk, leaf


def _pin(model, field, values):
    # grid sites so precise that the field is these values, to a hundredth
    for d in range(field.size):
        model._set_grid_sites(field, d, values[:, d] * 1e4,
                              np.full(len(values), 1e4))


def test_the_walk_reading_is_the_hand_built_one():
    rng = np.random.default_rng(1)
    coord = InducingGrid.from_extent([0.0, 0.0], [1.0, 1.0], [0.1, 0.1])
    leaf_grid = InducingGrid.from_extent([-0.1, -0.1], [1.1, 1.1],
                                         [0.08, 0.08])
    x = rng.uniform(0.0, 1.0, (25, 2))
    end = coord.points()[None] + 0.05 * rng.standard_normal(
        (2, coord.size, 2))
    data = Interpolation(coord, x, tf.float64)
    reading = WalkReading(data, end, leaf_grid, tf.float64)
    w = data.to_dense().numpy()
    rows = np.zeros((2 * 25, leaf_grid.size))
    for s in range(2):
        at = Interpolation(leaf_grid, end[s], tf.float64).to_dense().numpy()
        rows[s * 25:(s + 1) * 25] = w @ at
    np.testing.assert_allclose(reading.to_dense().numpy(), rows, atol=1e-12)
    prior = KroneckerPrior(leaf_grid, geoml.kernels.Matern32(), 0.5, 1.2,
                           tf.float64)
    k = prior.matvec(tf.eye(prior.size, dtype=tf.float64)).numpy()
    link = Link.single(prior, reading)
    expected = rows @ k @ rows.T
    np.testing.assert_allclose(link.diagonal().numpy(), np.diag(expected),
                               rtol=1e-8)
    np.testing.assert_allclose(link.cross_covariance().numpy(), expected,
                               rtol=1e-8, atol=1e-10)


def test_the_keys_gradient_is_a_finite_difference():
    rng = np.random.default_rng(2)
    grid = InducingGrid.from_extent([0.0, 0.0], [1.0, 1.0], [0.1, 0.1])
    values = rng.standard_normal(grid.size)
    x = rng.uniform(0.1, 0.9, (10, 2))
    gradient = keys_gradient(grid, x, values)
    h = 1e-6
    for e in range(2):
        step = np.zeros(2)
        step[e] = h
        up = Interpolation(grid, x + step, tf.float64).apply(
            tf.constant(values)).numpy()
        down = Interpolation(grid, x - step, tf.float64).apply(
            tf.constant(values)).numpy()
        np.testing.assert_allclose(gradient[:, e], (up - down) / (2 * h),
                                   atol=1e-6)


def test_a_walk_starts_as_the_identity():
    # the field's grid sites pinned at zero
    model, field, walk, leaf = _model()
    location, precision = model._grid_sites(field, 1)
    assert np.all(location == 0)
    assert np.all(precision == gm.WALK_START_PRECISION)
    _, hidden, _ = model._forward()
    end = model._walk(walk, hidden)
    assert np.max(np.abs(end - field.grid.points()[None])) < 0.1 * SPACING


def test_a_constant_field_walks_as_a_translation():
    model, field, walk, leaf = _model()
    constant = np.array([0.3, -0.2])
    _pin(model, field, np.tile(constant, (field.grid.size, 1)))
    _, hidden, _ = model._forward()
    end = model._walk(walk, hidden)
    expected = field.grid.points() + walk.n_steps * walk.step \
        * walk.amplitude * constant
    displacement = walk.n_steps * walk.step * walk.amplitude \
        * np.linalg.norm(constant)
    assert np.max(np.abs(end - expected[None])) < 0.05 * displacement


def test_the_walk_converges_at_first_order():
    model, field, walk, leaf = _model()
    points = field.grid.points()
    values = 0.2 * np.stack([np.sin(2 * np.pi * points[:, 1]),
                             np.cos(2 * np.pi * points[:, 0])], axis=1)
    _pin(model, field, values)
    _, hidden, _ = model._forward()
    reach = 0.5

    def end(n_steps):
        walk.n_steps, walk.step = n_steps, reach / n_steps
        walk.parameters["amp"].set_value(1.0)
        return model._walk(walk, hidden)

    reference = end(256)
    errors = [np.max(np.abs(end(k) - reference)) for k in (8, 16, 32)]
    ratios = np.array(errors[:-1]) / np.array(errors[1:])
    assert np.all((ratios > 1.6) & (ratios < 2.6)), errors


def _fit(model, hidden, walk, leaf, grid, weights):
    # Σ_j A_s[j] F_j / S: the leaf's mean read where the walk carries the
    # grid points, weighed by the data's derivatives there
    end = model._walk(walk, hidden)
    reading = [Interpolation(leaf.own_grid(), end[s], tf.float64)
               for s in range(model.n_realizations)]
    return np.mean([np.sum(weights[s] * r.apply(tf.constant(grid)).numpy())
                    for s, r in enumerate(reading)])


def _bumped(hidden, field, d, i, h):
    out = dict(hidden)
    columns = list(out[id(field)])
    unit, state, values = columns[d]
    state = dict(state)
    state.pop("realized", None)
    state["grid_mean"] = state["grid_mean"] + h * tf.one_hot(
        i, int(state["grid_mean"].shape[0]), dtype=state["grid_mean"].dtype)
    columns[d] = (unit, state, values)
    out[id(field)] = columns
    return out


def test_the_adjoint_gradient_is_a_finite_difference():
    model, field, walk, leaf = _model()
    walk.parameters["amp"].set_value(2.0)
    # sites that fit the data, so the leaf's mean has a slope to follow
    model.e_step(sweeps=4)
    outputs, hidden, inputs = model._forward()
    unit = model._leaf_unit(inputs)
    rng = np.random.default_rng(3)
    a = rng.standard_normal(unit.link.n_rows)
    b = -np.abs(rng.standard_normal(unit.link.n_rows))
    statistics = model._walk_gauss_newton(walk, hidden, inputs, unit, a, b)
    grid = model._member_grid_mean(unit, leaf).astype(float)
    at, _ = model._data_statistics(a, b)
    weights = at[..., 0]
    h = 1e-3
    for d in range(2):
        g = statistics[d][0]
        for i in np.argsort(-np.abs(g))[:3]:
            up = _fit(model, _bumped(hidden, field, d, i, h), walk, leaf,
                      grid, weights)
            down = _fit(model, _bumped(hidden, field, d, i, -h), walk, leaf,
                        grid, weights)
            assert abs(g[i]) > 1e-2
            np.testing.assert_allclose(g[i], (up - down) / (2 * h),
                                       rtol=5e-2, atol=1e-4)


def test_the_gauss_newton_curvature_against_the_exact_diagonal():
    model, field, walk, leaf = _model()
    walk.parameters["amp"].set_value(2.0)
    # sites that fit the data, so the leaf's mean has a slope to follow
    model.e_step(sweeps=4)
    outputs, hidden, inputs = model._forward()
    unit = model._leaf_unit(inputs)
    n = unit.link.n_rows
    a = np.zeros(n)
    b = -0.5 * np.ones(n)
    statistics = model._walk_gauss_newton(walk, hidden, inputs, unit, a, b)
    grid = model._member_grid_mean(unit, leaf).astype(float)
    w = model._interpolations[0].to_dense().numpy().astype(float)
    sites = model._site_location
    h = 1e-3
    ours, exact = [], []
    for d in range(2):
        curvature = statistics[d][1]
        for i in np.argsort(-curvature)[:4]:
            slopes = []
            for sign in (1, -1):
                end = model._walk(walk, _bumped(hidden, field, d, i,
                                                sign * h))
                f = np.stack([Interpolation(leaf.own_grid(), end[s],
                                            tf.float64).apply(
                    tf.constant(grid)).numpy()
                    for s in range(model.n_realizations)])
                slopes.append((w @ f.T).T[:, sites])
            derivative = (slopes[0] - slopes[1]) / (2 * h)
            # κ = max(-2b, 0) = 1 at every site
            exact.append(np.mean(np.sum(derivative ** 2, axis=1)))
            ours.append(curvature[i])
    ratio = np.array(ours) / np.array(exact)
    # the exact diagonal, as the sparse products give it (the spec's
    # approximation, cross terms dropped, read 0.3 to 1.1 of it here)
    assert np.all((ratio > 0.95) & (ratio < 1.05)), ratio


def _determinants(end, grid):
    # det ∂x_K/∂t at the interior grid points, by central differences
    shape = grid.shape
    x = end.reshape(end.shape[0], shape[0], shape[1], 2)
    dx0 = (x[:, 2:, 1:-1] - x[:, :-2, 1:-1]) / (2 * grid.spacing[0])
    dx1 = (x[:, 1:-1, 2:] - x[:, 1:-1, :-2]) / (2 * grid.spacing[1])
    return dx0[..., 0] * dx1[..., 1] - dx0[..., 1] * dx1[..., 0]


def test_no_fold_under_the_bound_and_the_search_refuses_past_it():
    model, field, walk, leaf = _model()
    model.n_realizations = 2
    shortest = float(np.min(field.parameters["ranges"].get_value()))
    bound = shortest / (walk.step * gm.LIPSCHITZ)
    walk.parameters["amp"].set_value(0.95 * bound)
    assert not model._folds()
    # a field at its prior: two of its draws pinned as its mean
    _, hidden, _ = model._forward()
    unit, state, _ = hidden[id(field)][0]
    draws = np.asarray(model._prior_draws(
        field.grid.points() - field.grid.origin, state["features"][0],
        unit.link.priors[0].amplitude), float)
    _pin(model, field, draws[:, :2])
    _, hidden, _ = model._forward()
    end = model._walk(walk, hidden)
    assert np.all(_determinants(end, field.grid) > 0)
    walk.parameters["amp"].set_value(1.05 * bound)
    assert model._folds()


def test_the_e_step_training_prediction_and_a_save(tmp_path):
    model, field, walk, leaf = _model()
    model.e_step(sweeps=2)
    start, _ = model.log_likelihood()
    model.e_step(sweeps=6, refresh=False)
    after, _ = model.log_likelihood()
    assert after > start
    precision = np.asarray(model.parameters["grid_precision_0"].get_value())
    assert precision.shape == (field.grid.size, 2)
    assert np.max(precision) > 10 * gm.SITE_START
    first = geoml.data.PointData.from_array(
        np.random.default_rng(5).uniform(0.1, 0.9, (20, 2)))
    model.predict(first, n_sim=4)
    assert np.all(np.isfinite(np.asarray(first.variables["V"].simulations)))
    model.save(tmp_path / "walk")
    reopened = geoml.models.VGPNetwork.open(tmp_path / "walk")
    assert type(reopened.leaf.walk) is gridded.Walk
    second = geoml.data.PointData.from_array(
        np.random.default_rng(5).uniform(0.1, 0.9, (20, 2)))
    reopened.predict(second, n_sim=4)
    np.testing.assert_allclose(
        np.asarray(second.variables["V"].latent_mean.values, float),
        np.asarray(first.variables["V"].latent_mean.values, float),
        atol=1e-4)


def test_a_walks_nodes_are_refused_where_they_cannot_go():
    coordinates = gridded.Coordinates([SPACING, SPACING])
    with pytest.raises(ValueError):
        gridded.Walk(gridded.GP(coordinates), step=0.01)
    hidden = gridded.GP(coordinates)
    with pytest.raises(TypeError):
        gridded.Walk(gridded.GP(gridded.Concatenate(coordinates, hidden),
                                size=2))
    with pytest.raises(ValueError):
        gridded.GP(gridded.Concatenate(coordinates, hidden), isotropic=True)


def test_every_realization_walks_the_fields_mean():
    model, field, walk, leaf = _model()
    model.n_realizations = 4
    walk.parameters["amp"].set_value(2.0)
    model.e_step(sweeps=3)
    _, hidden, _ = model._forward()
    end = model._walk(walk, hidden)
    assert np.max(np.abs(end - field.grid.points()[None])) > 1e-4
    assert np.max(np.abs(end - end[:1])) == 0.0


def test_a_walk_alone_takes_one_realization_its_copies_being_one_model():
    model, field, walk, leaf = _model()
    assert model.deep and model.n_realizations == 1
    # in float64: float32 rounds the copies' sums apart by 2e-4 here
    model.dtype = tf.float64
    walk.parameters["amp"].set_value(2.0)
    model.e_step(sweeps=3)
    x = np.random.default_rng(5).uniform(0.1, 0.9, (20, 2))
    bounds, means = [], []
    for n_sim in (1, 4):
        model.n_realizations = n_sim
        bounds.append(model.log_likelihood()[0])
        target = geoml.data.PointData.from_array(x)
        model.predict(target, n_sim=4)
        means.append(np.asarray(target.variables["V"].latent_mean.values,
                                float))
    np.testing.assert_allclose(bounds[1], bounds[0], rtol=1e-10)
    np.testing.assert_allclose(means[1], means[0], atol=1e-9)


def test_the_fields_ranges_stay_under_half_the_grid():
    model, field, walk, leaf = _model()
    ranges = field.parameters["ranges"]
    width = (np.array(field.grid.shape) - 1.0) * field.spacing
    upper = np.asarray(ranges._back_transform(ranges.max_transformed))
    np.testing.assert_allclose(upper, gm.WALK_RANGE_SHARE * width, rtol=1e-6)
    assert np.all(np.asarray(ranges.get_value()) < gm.WALK_RANGE_SHARE * width)
