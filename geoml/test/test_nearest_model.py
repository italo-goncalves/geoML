# geoML - machine learning models for geospatial data
# Copyright (C) 2026  Ítalo Gomes Gonçalves
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR a PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""NearestGP: the model of nearest-data conditioning."""
import os
import tempfile
import warnings

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import optimize
from scipy import spatial

import geoml
import geoml.kernels as kr
import geoml.models as md
import geoml.transform as tr
import geoml.warping as warping
from geoml.data import neighbours

RANGE = 40.0
NOISE = 0.2


def _points(n, seed, values=True):
    """`n` points in a 100 by 100 square, a smooth field and some noise."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"X": rng.uniform(0, 100, n),
                       "Y": rng.uniform(0, 100, n)})
    df["V"] = (np.sin(df.X / 20) + np.cos(df.Y / 25)
               + 0.2 * rng.normal(size=n)) if values else 0.0
    points = geoml.data.PointData(df, ["X", "Y"])
    points.add_continuous_variable("V", df["V"].values)
    return points


def _model(cls=md.NearestGP, data=None, kernel=kr.Matern32, noise=NOISE,
           **kwargs):
    geoml.set_seed(11)
    data = _points(80, 3) if data is None else data
    covariance = kr.Covariance(kernel(), tr.Isotropic(RANGE))
    model = cls(data, "V", covariance,
                options=md.GPOptions(verbose=False), **kwargs)
    model.parameters["noise"].set_value(noise)
    return model


def _field(model, newdata, name):
    return getattr(newdata.variables["V"], name).values.to_numpy()


def _simulations(newdata):
    return np.asarray(newdata.variables["V"].simulations.to_numpy(),
                      dtype=float)


def _latent(model, raw):
    """Realizations in latent units, the ZScore taken back."""
    mean = model.warping.parameters["mean"].get_value().numpy()[0]
    std = model.warping.parameters["std"].get_value().numpy()[0]
    return (raw - mean) / std


def _raw(model, latent):
    """Latent values taken back through the warping."""
    return model.warping.backward(tf.constant(
        np.reshape(latent, [-1, 1]), tf.float64)).numpy().reshape(
        np.shape(latent))


def _brute_expectation(model, location, variance, order=200):
    """`E[g(z)]`, `z ~ N(location, variance)`, by Gauss-Hermite quadrature
    of `order` nodes, `location` `(m, s)` and `variance` a scalar or `(m, 1)`:
    more nodes than the 64 the model has."""
    roots, weights = np.polynomial.hermite.hermgauss(order)
    nodes = location[..., None] + np.sqrt(2 * variance)[..., None] * roots
    return (_raw(model, nodes) * weights).sum(-1) / np.sqrt(np.pi)


def _table(model):
    """The earlier-neighbour table by brute force, in the transform's
    coordinates now: a set of data a position, `None` for the first."""
    x = model._transform(model._x).numpy()
    order = neighbours.coarse_to_fine(x, seed=model.options.seed)
    k = model._earlier.shape[1]
    return {int(order[p]): set(order[:p][np.argsort(np.linalg.norm(
        x[order[:p]] - x[order[p]], axis=1))[:k]]) for p in range(1, len(x))}


def _same_table(model):
    found = np.asarray(model._earlier)
    n = model._n_data
    return all(set(found[i]) - {n} == want
               for i, want in _table(model).items())


def _raises(error, call, text):
    try:
        call()
    except error as caught:
        assert text in str(caught), str(caught)
        return
    raise AssertionError("no %s raised" % error.__name__)


# --------------------------------------------------------------------------- #
# (a) with every datum in the neighbourhood it is the exact model
# --------------------------------------------------------------------------- #
def test_all_the_data_is_the_exact_model():
    exact = _model(md.GP)
    near = _model(n_near=80)
    assert abs(float(near.log_likelihood())
               - float(exact.log_likelihood())) < 1e-6
    # N - 1 earlier data is the whole chain rule
    assert abs(float(_model(n_near=79).log_likelihood())
               - float(exact.log_likelihood())) < 1e-6

    places = _points(25, 9, values=False)
    other = _points(25, 9, values=False)
    exact.predict(places, n_sim=50)
    near.predict(other, n_sim=50)
    # every field, `prediction` included (the expectation of the back-map)
    # and `noise_variance`, which `GP` writes as `NearestGP` does
    for name in ("latent_mean", "latent_variance", "prediction",
                 "noise_variance"):
        gap = np.abs(_field(exact, places, name) - _field(near, other, name))
        assert gap.max() < 1e-8, (name, gap.max())
    # and the realizations, draw for draw: the same prior and noise draws
    gap = np.abs(_simulations(places) - _simulations(other))
    assert gap.max() < 1e-6, gap.max()
    gap = np.abs(_field(near, other, "prediction")
                 - _raw(exact, _field(exact, places, "latent_mean")))
    assert gap.max() < 1e-8, gap.max()


def test_a_minibatch_estimates_the_whole_likelihood():
    model = _model(n_near=16)
    whole = float(model.log_likelihood())
    # a batch of every datum is the whole, in any order
    assert abs(float(model.log_likelihood(np.arange(80)[::-1])) - whole) < 1e-8
    estimates = [float(model.log_likelihood(
        np.random.default_rng(s).choice(80, 40, replace=False)))
        for s in range(60)]
    assert abs(np.mean(estimates) - whole) < 4 * np.std(estimates) / 60 ** .5


def test_a_minibatch_takes_the_jacobian_of_its_own_rows():
    # ZScore has the same log-derivative at every datum, so only a warping
    # with a different one at each tells a right gather from a wrong one
    model = _model(n_near=16, warping=warping.Arcsinh(1))
    whole = float(model.log_likelihood())
    assert abs(float(model.log_likelihood(np.arange(80)[::-1])) - whole) < 1e-8
    rows = np.arange(40)
    a = float(model.log_likelihood(rows))
    b = float(model.log_likelihood(rows[::-1] + 40))
    # each estimate is twice its half, so the two add up to twice the whole
    assert abs(a + b - 2 * whole) < 1e-8, (a, b, whole)
    reference = _model(md.GP, warping=warping.Arcsinh(1))
    assert abs(_model(n_near=80, warping=warping.Arcsinh(1))
               .log_likelihood().numpy()
               - reference.log_likelihood().numpy()) < 1e-6


def test_neighbourhoods_are_searched_in_the_transformed_coordinates():
    # an isotropic transform cannot tell: scaling never reorders neighbours
    data = _points(300, 5)
    geoml.set_seed(11)
    covariance = kr.Covariance(kr.Matern32(), tr.Anisotropy2D(80.0, 0.1, 0))
    model = md.NearestGP(data, "V", covariance, n_near=12,
                         options=md.GPOptions(verbose=False))
    places = _points(60, 9, values=False)
    other = _points(60, 9, values=False)
    model.predict(places)
    model.predict(other, n_near=300)
    gap = (_field(model, places, "latent_mean")
           - _field(model, other, "latent_mean"))
    # 0.03 with the right coordinates, 0.14 with raw ones
    assert np.sqrt(np.mean(gap ** 2)) < 0.06, np.sqrt(np.mean(gap ** 2))

    # the training neighbours of a datum are its nearest earlier data in
    # the same coordinates, brute force
    xt = model._transform(model._x).numpy()
    order = neighbours.coarse_to_fine(xt, seed=model.options.seed)
    table = np.asarray(model._earlier)
    for position in range(40, 300, 20):
        d = np.linalg.norm(xt[order[:position]] - xt[order[position]], axis=1)
        expected = set(order[:position][np.argsort(d)[:12]])
        assert set(table[order[position]]) == expected, position


def _anisotropic(n_near=8, **kwargs):
    geoml.set_seed(11)
    covariance = kr.Covariance(kr.Matern32(), tr.Anisotropy2D(60.0, 0.2, 20))
    return md.NearestGP(_points(150, 5), "V", covariance, n_near=n_near,
                        options=md.GPOptions(verbose=False), **kwargs)


def test_the_table_follows_the_transform():
    model = _anisotropic()
    model.log_likelihood()  # traced with the first table
    assert _same_table(model)
    before = np.asarray(model._earlier).copy()

    # another direction of anisotropy: other neighbours, found again
    model.covariance.transform.parameters["azimuth"].set_value(100.0)
    model.log_likelihood()
    assert _same_table(model)
    assert not np.array_equal(np.asarray(model._earlier), before)
    # and the compiled likelihood reads it: the value is that of a model
    # built in the new coordinates
    geoml.set_seed(11)
    fresh = md.NearestGP(
        _points(150, 5), "V",
        kr.Covariance(kr.Matern32(), tr.Anisotropy2D(60.0, 0.2, 100)),
        n_near=8, options=md.GPOptions(verbose=False))
    assert abs(float(model.log_likelihood())
               - float(fresh.log_likelihood())) < 1e-9

    # a call of train takes the table of the coordinates it starts in, and
    # keeps it however far the step moves the transform
    model.covariance.transform.parameters["minrange_fct"].set_value(0.5)
    model.set_learning_rate(0.5)
    start = _table(model)
    model.train(3)
    found = np.asarray(model._earlier)
    n = model._n_data
    assert all(set(found[i]) - {n} == want for i, want in start.items())


def test_a_change_of_scale_keeps_the_table():
    model = _model(n_near=12)
    table = np.asarray(model._earlier).copy()
    built = model._built
    for value in (RANGE * 1.7, RANGE * 0.3):
        model.covariance.transform.parameters["range"].set_value(value)
        model.log_likelihood()
        assert model._built is built
        assert np.array_equal(np.asarray(model._earlier), table)
    assert _same_table(model)


def test_a_saved_anisotropic_model_has_the_likelihood_it_had():
    model = _anisotropic()
    model.set_learning_rate(0.5)
    model.train(6)
    assert model.covariance.transform.parameters["azimuth"].get_value() \
        .numpy() != 20
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model")
        model.save(path)
        loaded = md.NearestGP.open(path)
    # the table is refreshed lazily, by the first train or log_likelihood
    assert abs(float(loaded.log_likelihood())
               - float(model.log_likelihood())) < 1e-9
    assert np.array_equal(np.asarray(loaded._earlier),
                          np.asarray(model._earlier))


# --------------------------------------------------------------------------- #
# (b) training finds the exact maximum-likelihood kernel
# --------------------------------------------------------------------------- #
def test_training_reaches_the_exact_optimum_on_walker():
    walker, _ = geoml.datasets.walker()

    def build(cls, **kwargs):
        geoml.set_seed(2)
        covariance = kr.Covariance(kr.Matern32(), tr.Isotropic(30.0))
        model = cls(walker, "V", covariance,
                    options=md.GPOptions(verbose=False), **kwargs)
        for parameter in model.warping.parameters.values():
            parameter.fix()
        return model

    def values(model):
        return np.array([
            model.covariance.transform.parameters["range"].get_value().numpy(),
            model.parameters["noise"].get_value().numpy()])

    exact = build(md.GP)

    def negative(theta):
        exact.covariance.transform.parameters["range"].set_value(
            np.exp(theta[0]))
        exact.parameters["noise"].set_value(np.exp(theta[1]))
        return -float(exact.log_likelihood())

    best = optimize.minimize(negative, np.log([30.0, 0.1]),
                             method="Nelder-Mead",
                             options=dict(xatol=1e-4, fatol=1e-6))
    model = build(md.NearestGP, n_near=32)
    model.set_learning_rate(0.1)
    model.train(400)
    assert len(model.training_log) == 400
    assert model.training_log[-1] > model.training_log[0]
    ratio = values(model) / np.exp(best.x)
    assert np.all(np.abs(ratio - 1) < 0.05), ratio

    # minibatches of the conditionals run, and improve the likelihood
    batched = build(md.NearestGP, n_near=32)
    batched.set_learning_rate(0.1)
    start = float(batched.log_likelihood())
    batched.train(100, batch_size=100)
    assert float(batched.log_likelihood()) > start

    # and, given time, reach the optimum: a wrong N / B scale shows in the
    # log, a draw repeated every step in the spread of its estimates
    batched = build(md.NearestGP, n_near=32)
    batched.set_learning_rate(0.1)
    batched.train(600, batch_size=200)
    log = np.array(batched.training_log)
    assert log[-100:].std() > 1e-3
    assert abs(log[-100:].mean() - float(batched.log_likelihood())) \
        < 0.02 * abs(float(batched.log_likelihood()))
    ratio = values(batched) / np.exp(best.x)
    assert np.all(np.abs(ratio - 1) < 0.15), ratio


# --------------------------------------------------------------------------- #
# (c) realizations
# --------------------------------------------------------------------------- #
def _rule_covariance(model, x, near_index, a_weights, i, j):
    """Covariance between the realizations at rows i and j under Matheron's
    rule, from the kernel and the weights alone."""
    def k(p, q):
        d = np.linalg.norm(p[:, None] - q[None], axis=-1) / RANGE
        return (1 + 5 * d) * np.exp(-5 * d)

    rows, data = x[0], x[1]
    gi, gj = near_index[i], near_index[j]
    ai, aj = a_weights[i], a_weights[j]
    cov = k(rows[i:i + 1], rows[j:j + 1])[0, 0]
    cov -= aj @ k(data[gj], rows[i:i + 1])[:, 0]
    cov -= ai @ k(data[gi], rows[j:j + 1])[:, 0]
    cov += ai @ k(data[gi], data[gj]) @ aj
    shared = {g: n for n, g in enumerate(gj)}
    cov += NOISE * sum(ai[n] * aj[shared[g]]
                       for n, g in enumerate(gi) if g in shared)
    return cov


def test_realizations_have_the_predicted_moments_and_increments():
    model = _model(n_near=14)
    data = model.data.coordinates
    rng = np.random.default_rng(4)
    left = rng.uniform(10, 90, [14, 2])
    step = np.array([3.0, 0.0])
    rows = np.concatenate([left, left + step])
    frame = pd.DataFrame({"X": rows[:, 0], "Y": rows[:, 1], "V": 0.0})
    newdata = geoml.data.PointData(frame, ["X", "Y"])
    newdata.add_continuous_variable("V", frame["V"].values)
    n_sim = 4000
    model.predict(newdata, n_sim=n_sim)
    sims = _latent(model, _simulations(newdata))
    assert sims.shape == (28, n_sim)

    mean = _field(model, newdata, "latent_mean")
    variance = _field(model, newdata, "latent_variance") - NOISE
    z = (sims.mean(axis=1) - mean) / np.sqrt(variance / n_sim)
    assert np.abs(z).max() < 4.5, np.abs(z).max()
    ratio = sims.var(axis=1, ddof=1) / variance
    assert np.abs(ratio - 1).max() < 5 * np.sqrt(2 / (n_sim - 1)) + 0.03, \
        ratio

    # the rule's own covariance, from NumPy
    near = neighbours.nearest(data, rows, 14)
    weights = []
    for r in range(len(rows)):
        g = data[near[r]]
        kk = np.linalg.norm(g[:, None] - g[None], axis=-1) / RANGE
        kk = (1 + 5 * kk) * np.exp(-5 * kk) + NOISE * np.eye(14)
        d = np.linalg.norm(g - rows[r], axis=-1) / RANGE
        weights.append(np.linalg.solve(kk, (1 + 5 * d) * np.exp(-5 * d)))
    errors = []
    for i in range(14):
        j = i + 14
        want = (_rule_covariance(model, (rows, data), near, weights, i, i)
                + _rule_covariance(model, (rows, data), near, weights, j, j)
                - 2 * _rule_covariance(model, (rows, data), near, weights,
                                       i, j))
        got = np.var(sims[j] - sims[i], ddof=1)
        errors.append(got / want - 1)
    errors = np.array(errors)
    # sampling error alone is sqrt(2 / (n_sim - 1)) = 2.2% a pair
    assert np.sqrt(np.mean(errors ** 2)) < 0.06, errors
    assert np.abs(errors).max() < 0.12, errors


def test_the_prediction_is_the_warped_mean():
    places = _points(30, 9, values=False)
    model = _model(n_near=14, warping=warping.Arcsinh(1))
    model.predict(places)
    mean = _field(model, places, "latent_mean")
    variance = _field(model, places, "latent_variance")
    got = _field(model, places, "prediction")
    # E[g(z)], z ~ N(mean, field variance + noise), against 200 nodes
    want = _brute_expectation(model, mean[:, None], variance[:, None])[:, 0]
    assert np.abs(got - want).max() < 1e-7, np.abs(got - want).max()
    # and against a large Monte Carlo, at six standard errors
    z = np.random.default_rng(1).normal(size=200_000)
    draws = _raw(model, mean[:, None] + np.sqrt(variance)[:, None] * z)
    error = draws.std(axis=1) / np.sqrt(z.size)
    assert np.all(np.abs(got - draws.mean(axis=1)) < 6 * error)
    # the warping is far from linear here
    assert np.abs(got - _raw(model, mean)).max() > 0.1

    # the ZScore's is the back-map of the mean
    model = _model(n_near=14)
    model.predict(places)
    got = _field(model, places, "prediction")
    mean = _field(model, places, "latent_mean")
    assert np.abs(got - _raw(model, mean)).max() < 1e-9


def test_realizations_integrate_the_noise():
    model = _model(n_near=14, warping=warping.Arcsinh(1))
    places = _points(12, 9, values=False)
    model.predict(places, n_sim=3000)
    sims = _simulations(places)

    # the latent realizations, the back-map left out: the same draws
    # through the identity give f, with nothing else changed
    plain = _points(12, 9, values=False)
    model.warping.backward = lambda latent: latent
    model.predict(plain, n_sim=3000)
    del model.warping.backward
    latent = _simulations(plain)
    want = _brute_expectation(model, latent, np.float64(NOISE))
    assert np.abs(sims - want).max() < 1e-6 * np.abs(want).max(), \
        np.abs(sims - want).max()
    # the noise is in the values: g(f) is another number
    assert np.abs(want - _raw(model, latent)).max() > 1e-3

    # the realizations average to the prediction
    mean = sims.mean(axis=1)
    error = sims.std(axis=1, ddof=1) / np.sqrt(sims.shape[1])
    gap = np.abs(mean - _field(model, places, "prediction"))
    assert np.all(gap < 5 * error), (gap / error).max()

    # with a linear warping the values are g(f), the noise adding nothing
    linear = _model(n_near=14)
    other = _points(12, 9, values=False)
    linear.predict(other, n_sim=20)
    linear.warping.backward = lambda latent: latent
    again = _points(12, 9, values=False)
    linear.predict(again, n_sim=20)
    mean_, std_ = (linear.warping.parameters[k].get_value().numpy()[0]
                   for k in ("mean", "std"))
    # (realizations are stored in single precision)
    assert np.abs(_simulations(other)
                  - (mean_ + std_ * _simulations(again))).max() < 1e-6


def test_realizations_do_not_depend_on_the_blocks():
    model = _model(n_near=10)
    results = []
    for size in (5, 1000, 7):
        model.options.prediction_batch_size = size
        newdata = _points(40, 12, values=False)
        model.predict(newdata, n_sim=6)
        results.append((_simulations(newdata),
                        _field(model, newdata, "latent_mean")))
    for sims, mean in results[1:]:
        assert np.allclose(sims, results[0][0], atol=1e-5)
        assert np.allclose(mean, results[0][1], atol=1e-10)
    # and the call is repeatable
    again = _points(40, 12, values=False)
    model.predict(again, n_sim=6)
    assert np.allclose(_simulations(again), results[0][0], atol=1e-5)


def test_two_rows_share_a_datum_s_noise():
    """Rows a hair apart, with the same neighbours, differ by their prior
    draw alone: the noise draws cancel, which independent draws per row
    would not do."""
    model = _model(n_near=10)
    frame = pd.DataFrame({"X": [50.0, 50.001], "Y": [50.0, 50.0], "V": 0.0})
    newdata = geoml.data.PointData(frame, ["X", "Y"])
    newdata.add_continuous_variable("V", frame["V"].values)
    model.predict(newdata, n_sim=200)
    sims = _simulations(newdata)
    assert np.abs(sims[0] - sims[1]).max() < 0.02 * np.abs(sims).max()


# --------------------------------------------------------------------------- #
# (d) save and load
# --------------------------------------------------------------------------- #
def test_a_saved_model_predicts_as_it_did():
    model = _model(n_near=12)
    model.set_learning_rate(0.1)
    model.train(5)
    before = _points(30, 6, values=False)
    model.predict(before, n_sim=8)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model")
        model.save(path)
        loaded = md.NearestGP.open(path)
    assert isinstance(loaded, md.NearestGP)
    assert loaded.n_near == 12
    assert loaded.options.seed == model.options.seed
    assert len(loaded.training_log) == 5
    for a, b in zip(model.all_parameters, loaded.all_parameters):
        assert np.allclose(a.variable.numpy(), b.variable.numpy())
    assert abs(float(loaded.log_likelihood())
               - float(model.log_likelihood())) < 1e-9
    after = _points(30, 6, values=False)
    loaded.predict(after, n_sim=8)
    for name in ("prediction", "latent_mean", "latent_variance"):
        assert np.allclose(_field(model, before, name),
                           _field(loaded, after, name), atol=1e-10), name
    assert np.allclose(_simulations(before), _simulations(after), atol=1e-5)


# --------------------------------------------------------------------------- #
# (e) refusals
# --------------------------------------------------------------------------- #
def test_what_the_model_refuses():
    for bad in (0, -3, 2.5):
        _raises(ValueError, lambda: _model(n_near=bad), "n_near")
    _raises(ValueError, lambda: _model(data=_points(1, 1)), "at least 2")
    _raises(ValueError, lambda: _model(kernel=kr.Constant), "Covariance")
    model = _model(n_near=10)
    _raises(ValueError, lambda: model.predict(_points(5, 1), n_near=0),
            "n_near")
    _raises(ValueError, lambda: model.predict(_points(5, 1), n_sim=-1),
            "n_sim")
    _raises(ValueError, lambda: model.train(1, batch_size=0), "batch_size")

    # no random features: realizations fail early, moments still work
    for kernel in (kr.Spherical, kr.Cubic):
        model = _model(kernel=kernel, n_near=10)
        places = _points(5, 1, values=False)
        _raises(ValueError, lambda: model.predict(places, n_sim=3),
                "random features")
        model.predict(places)
        assert np.all(np.isfinite(_field(model, places, "latent_mean")))
        assert np.all(_field(model, places, "latent_variance") >= NOISE)


# --------------------------------------------------------------------------- #
# (f) kriging is exact
# --------------------------------------------------------------------------- #
def test_a_datum_is_reproduced_where_there_is_no_noise():
    model = _model(n_near=20, noise=1e-6)
    model.parameters["noise"].fix()
    data = model.data
    frame = pd.DataFrame({"X": data.coordinates[:, 0],
                          "Y": data.coordinates[:, 1], "V": 0.0})
    newdata = geoml.data.PointData(frame, ["X", "Y"])
    newdata.add_continuous_variable("V", frame["V"].values)
    model.predict(newdata, n_sim=5)
    warped = model.warping.forward(model._y)[0].numpy()[:, 0]
    assert np.abs(_field(model, newdata, "latent_mean") - warped).max() < 1e-4
    assert _field(model, newdata, "latent_variance").max() < 1e-4
    raw = data.variables["V"].measurements.values.to_numpy()
    assert np.abs(_simulations(newdata) - raw[:, None]).max() < 1e-2


def test_the_model_reads_the_data_that_has_a_value():
    data = _points(50, 8)
    values = data.variables["V"].measurements.values.to_numpy().copy()
    values[:5] = np.nan
    gaps = geoml.data.PointData(pd.DataFrame({
        "X": data.coordinates[:, 0], "Y": data.coordinates[:, 1],
        "V": values}), ["X", "Y"])
    gaps.add_continuous_variable("V", values)
    model = _model(data=gaps, n_near=8)
    assert model._n_data == 45
    assert np.isfinite(float(model.log_likelihood()))


def _interpolating(cls, **kwargs):
    geoml.set_seed(11)
    covariance = kr.Covariance(kr.Matern32(), tr.Isotropic(RANGE))
    return cls(_points(80, 3), "V", covariance, interpolation=True,
               options=md.GPOptions(verbose=False), **kwargs)


def test_interpolation_fixes_the_noise_as_gp_does():
    exact = _interpolating(md.GP)
    model = _interpolating(md.NearestGP, n_near=80)
    for each in (exact, model):
        noise = each.parameters["noise"]
        assert noise.fixed
        assert abs(float(noise.get_value()) - 1e-6) < 1e-12
    assert abs(float(model.log_likelihood())
               - float(exact.log_likelihood())) < 1e-5

    # the noise is not trained, the rest is
    small = _interpolating(md.NearestGP, n_near=16)
    start = float(small.covariance.transform.parameters["range"]
                  .get_value())
    small.set_learning_rate(0.5)
    small.train(5)
    assert abs(float(small.parameters["noise"].get_value()) - 1e-6) < 1e-12
    assert float(small.covariance.transform.parameters["range"]
                 .get_value()) != start

    # it honours the data, and at every datum agrees with `GP`
    places = _points(80, 3, values=False)
    other = _points(80, 3, values=False)
    exact.predict(places, n_sim=0)
    model.predict(other, n_sim=0)
    warped = model.warping.forward(model._y)[0].numpy()[:, 0]
    assert np.abs(_field(model, other, "latent_mean") - warped).max() < 1e-3
    assert np.abs(_field(model, other, "latent_mean")
                  - _field(exact, places, "latent_mean")).max() < 1e-5

    # saved and opened, it is still an interpolator
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model")
        small.save(path)
        loaded = md.NearestGP.open(path)
    assert loaded.parameters["noise"].fixed
    assert abs(float(loaded.parameters["noise"].get_value()) - 1e-6) < 1e-12


def test_the_noise_variance_is_that_of_a_fresh_measurement():
    places = _points(20, 9, values=False)
    # a linear warping: the noise, in data units squared
    model = _model(n_near=14)
    std = model.warping.parameters["std"].get_value().numpy()[0]
    for n_sim in (0, 15):
        model.predict(places, n_sim=n_sim)
        assert np.abs(_field(model, places, "noise_variance")
                      - NOISE * std ** 2).max() < 1e-9

    # a curved one, by the nested quadrature: the spread of g(f + eps) over
    # eps, averaged over f, which with realizations is their average
    model = _model(n_near=14, warping=warping.Arcsinh(1))
    model.predict(places)
    mean = _field(model, places, "latent_mean")
    field_sd = np.sqrt(_field(model, places, "latent_variance") - NOISE)
    roots, weights = np.polynomial.hermite.hermgauss(60)
    f = mean[:, None] + np.sqrt(2) * field_sd[:, None] * roots
    raw = _raw(model, f[..., None] + np.sqrt(2 * NOISE) * roots)
    inner = (raw * weights).sum(-1) / np.sqrt(np.pi)
    spread = (raw ** 2 * weights).sum(-1) / np.sqrt(np.pi) - inner ** 2
    want = (spread * weights).sum(-1) / np.sqrt(np.pi)
    got = _field(model, places, "noise_variance")
    assert np.abs(got / want - 1).max() < 3e-3, np.abs(got / want - 1).max()
    assert np.abs(want / NOISE - 1).max() > 0.05    # not the noise itself
    other = _points(20, 9, values=False)
    model.predict(other, n_sim=6000)
    # (the sinh-like tail makes it a noisy mean: 4% here, 31% at 1500)
    assert np.abs(_field(model, other, "noise_variance") / got - 1).max() \
        < 0.15


# --------------------------------------------------------------------------- #
# (g) tiles on regular grids, and blocks
# --------------------------------------------------------------------------- #
def _cloud(n, seed, dim):
    """`n` points in a cube of side 100 in `dim` dimensions, a smooth field
    and some noise."""
    rng = np.random.default_rng(seed)
    names = list("XYZ")[:dim]
    df = pd.DataFrame(rng.uniform(0, 100, (n, dim)), columns=names)
    df["V"] = (sum(np.sin(df[c] / (18 + 4 * i)) for i, c in
                   enumerate(names)) + 0.2 * rng.normal(size=n))
    data = geoml.data.PointData(df, names)
    data.add_continuous_variable("V", df["V"].values)
    return data


def _grids():
    """Regular grids of every kind, with edges the tiles cut short."""
    return [
        (1, geoml.data.Grid1D(start=0.0, n=41, step=2.5)),
        (2, geoml.data.Grid2D(start=[0, 0], n=[23, 17], step=[4, 5])),
        (3, geoml.data.Grid3D(start=[0, 0, 0], n=[13, 11, 9],
                              step=[8, 9, 10])),
        (3, geoml.data.RotatedGrid3D(start=[0, 0, 0], n=[13, 11, 9],
                                     step=[8, 9, 10], azimuth=30, dip=20,
                                     rake=10)),
        (3, geoml.data.GridND(start=[0, 0, 0], n=[9, 8, 7],
                              step=[5, 6, 7])),
        (2, geoml.data.Blocks2D(start=[0, 0], n=[19, 14], step=[5, 7],
                                discretization=[2, 2])),
    ]


def _cells(model, grid):
    tree = spatial.cKDTree(model._transform(model._x).numpy())
    return model._tile_cells(grid, tree, model.n_near)


def _answer(newdata):
    return {name: _field(None, newdata, name).copy() for name in
            ("latent_mean", "latent_variance", "prediction",
             "noise_variance")}, _simulations(newdata).copy()


def test_tiles_with_all_the_data_are_the_exact_model():
    """With every datum in the neighbourhood a tile loses nothing: its
    rows have the answer a neighbourhood of their own gives, on every kind
    of grid, edges cut short included."""
    for dim, grid in _grids():
        model = _model(data=_cloud(60, 4, dim), n_near=60)
        assert _cells(model, grid).max() > 1, type(grid).__name__
        model.predict(grid, n_sim=4)
        tiled, tiled_sims = _answer(grid)
        model.predict(grid, n_sim=4, tiles=False)
        rows, row_sims = _answer(grid)
        for name in tiled:
            assert np.allclose(tiled[name], rows[name], atol=1e-9), \
                (type(grid).__name__, name)
        assert np.allclose(tiled_sims, row_sims, atol=1e-5), \
            type(grid).__name__


def test_a_tile_is_a_tile_and_the_rows_do_not_depend_on_the_blocks():
    model = _model(data=_cloud(150, 4, 3), n_near=12)
    for dim, grid in _grids()[2:5]:
        model.predict(grid, n_sim=3)
        first = _answer(grid)
        # tiles are in use: a neighbourhood of 24 for a tile is not 12 per
        # row
        model.predict(grid, n_sim=3, tiles=False)
        assert np.abs(_answer(grid)[0]["latent_mean"]
                      - first[0]["latent_mean"]).max() > 1e-3
        for size in (5, 100, 1000000):
            model.options.prediction_batch_size = size
            model.predict(grid, n_sim=3)
            again = _answer(grid)
            for name in first[0]:
                assert np.allclose(again[0][name], first[0][name],
                                   atol=1e-10), (type(grid).__name__, name)
            assert np.allclose(again[1], first[1], atol=1e-5)
        model.options.prediction_batch_size = 20000


def test_a_row_is_the_same_wherever_the_grid_ends():
    """A tile's neighbourhood belongs to the tile, so a cell has the same
    answer on a grid that stops at the next tile and on one that goes on."""
    model = _model(data=_cloud(150, 4, 2), n_near=12)
    big = geoml.data.Grid2D(start=[0, 0], n=[40, 40], step=[2, 2])
    model.predict(big, n_sim=2)
    cells = _cells(model, big)
    assert cells.min() > 2
    small = geoml.data.Grid2D(start=[0, 0], n=[int(cells[0]) + 3,
                                               int(cells[1]) + 3],
                              step=[2, 2])
    model.predict(small, n_sim=2)
    # the first tile is whole on both and the same
    pick = [i for i in range(small.n_data)
            if i % small.grid_size[0] < cells[0]
            and i // small.grid_size[0] < cells[1]]
    twin = [i % small.grid_size[0] + 40 * (i // small.grid_size[0])
            for i in pick]
    for name in ("latent_mean", "latent_variance"):
        assert np.allclose(_field(model, small, name)[pick],
                           _field(model, big, name)[twin], atol=1e-10)
    assert np.allclose(_simulations(small)[pick], _simulations(big)[twin],
                       atol=1e-5)


def test_a_tile_at_the_edge_is_centred_on_the_cells_inside_the_grid():
    """Fewer data than the tile has in its neighbourhood, so the centre
    matters: an edge tile cut short takes the data nearest the mean of its
    cells that exist, and the padding does not pull it outwards. Checked
    against a kriging written out here."""
    model = _model(data=_points(60, 3), n_near=4)
    step = [3, 3]
    # the last tile of each axis is cut at half; the cells
    # follow the grid a little, so the size is found by iteration
    cells = np.array([8, 8])
    for _ in range(6):
        grid = geoml.data.Grid2D(start=[0, 0], n=list(2 * cells + cells // 2),
                                 step=step)
        cells = _cells(model, grid)
    assert cells.min() > 2
    grid = geoml.data.Grid2D(start=[0, 0], n=list(2 * cells + cells // 2),
                             step=step)
    assert np.array_equal(_cells(model, grid), cells)
    model.predict(grid)
    mean = _field(model, grid, "latent_mean")
    variance = _field(model, grid, "latent_variance")

    def k(p, q):
        d = np.linalg.norm(p[:, None] - q[None], axis=-1) / RANGE
        return (1 + 5 * d) * np.exp(-5 * d)

    data = model._x.numpy()
    y = model.warping.forward(model._y)[0][:, 0].numpy()
    index = np.arange(grid.n_data)
    nx = grid.grid_size[0]
    tile = (index % nx) // cells[0] + 1000 * ((index // nx) // cells[1])
    n_near = 2 * 4
    edge = 0
    for label in np.unique(tile):
        rows = grid.coordinates[tile == label]
        near = np.argsort(np.linalg.norm(data - rows.mean(axis=0),
                                         axis=1))[:n_near]
        matrix = k(data[near], data[near]) + NOISE * np.eye(n_near)
        cross = k(rows, data[near])
        solved = np.linalg.solve(matrix, cross.T)
        want = (solved * y[near, None]).sum(axis=0)
        left = 1 - (cross * solved.T).sum(axis=1) + NOISE
        assert np.allclose(mean[tile == label], want, atol=1e-6), label
        assert np.allclose(variance[tile == label], left, atol=1e-6), label
        edge += (tile == label).sum() < cells[0] * cells[1]
    assert edge > 0


def test_a_tile_is_never_larger_than_a_block_of_distances():
    """Sparse data against a long range would make one tile of the whole
    grid; the tile is halved until its distances fit `_BLOCK`."""
    model = _model(data=_points(30, 3), n_near=8)
    grid = geoml.data.Grid2D(start=[0, 0], n=[60, 50], step=[2, 2])
    big = md.NearestGP._BLOCK
    try:
        md.NearestGP._BLOCK = 1000
        rows_seen = []
        original = neighbours.tile_units

        def watch(shape, cells, first, count):
            rows_seen.append(int(np.prod(cells)))
            return original(shape, cells, first, count)

        neighbours.tile_units = watch
        model.predict(grid)
    finally:
        neighbours.tile_units = original
        md.NearestGP._BLOCK = big
    # 16 data in a tile's neighbourhood, 2 dimensions: 31 rows at most
    assert 1 < max(rows_seen) <= 1000 // (16 * 2)
    assert np.isfinite(_field(model, grid, "latent_mean")).all()


def test_a_support_set_is_refused():
    model = _model(data=_points(30, 3), n_near=8)
    points = geoml.data.PointData(pd.DataFrame(
        {"X": [10.0, 20.0], "Y": [10.0, 20.0]}), ["X", "Y"])
    points.set_support(np.array([[[0.0, 0.0], [5.0, 0.0]]] * 2))
    _raises(ValueError, lambda: model.predict(points), "support")


def test_a_tile_is_cut_in_the_transformed_coordinates():
    grid = geoml.data.Grid2D(start=[0, 0], n=[60, 60], step=[1, 1])
    # a long range along the first axis (azimuth 90, east), short across
    geoml.set_seed(11)
    covariance = kr.Covariance(kr.Matern32(), tr.Anisotropy2D(80.0, 0.25, 90))
    model = md.NearestGP(_points(150, 5), "V", covariance, n_near=8,
                         options=md.GPOptions(verbose=False))
    along, across = _cells(model, grid)
    assert along >= 3 * across, (along, across)

    # denser data shrink the tile, so that its neighbourhood covers it; dense
    # enough, a tile is a cell and the grid goes row by row
    sizes = []
    for n in (80, 1500, 20000):
        sparse = _model(data=_points(n, 3), n_near=8)
        sizes.append(_cells(sparse, grid))
    assert sizes[0].min() > sizes[1].min() >= 1
    assert sizes[2].max() == 1
    dense = _model(data=_points(20000, 3), n_near=8)
    dense.predict(grid)
    tiled = _answer(grid)[0]["latent_mean"]
    dense.predict(grid, tiles=False)
    assert np.array_equal(_answer(grid)[0]["latent_mean"], tiled)


def test_tiles_are_as_accurate_as_rows_and_do_not_jump():
    """Walker Lake, a 60 by 50 window, Matern32 at the package's default
    reach: against the exact GP a tile (64 neighbours) is closer than 32
    neighbours a row, and its mean steps across a tile's edge no more than
    a row's does where its neighbourhood changes."""
    walker, _ = geoml.datasets.walker()
    geoml.set_seed(2)
    covariance = kr.Covariance(kr.Matern32(), tr.Isotropic(30.0))
    model = md.NearestGP(walker, "V", covariance, n_near=32,
                         options=md.GPOptions(verbose=False))
    model.parameters["noise"].set_value(0.1)
    grid = geoml.data.Grid2D(start=[100.5, 120.5], n=[60, 50], step=[1, 1])
    cells = _cells(model, grid)
    assert cells.min() > 8

    def run(**kwargs):
        model.predict(grid, **kwargs)
        return (_field(model, grid, "latent_mean").copy(),
                _field(model, grid, "latent_variance").copy())

    exact, exact_var = run(n_near=model._n_data)
    field_sd = np.sqrt(exact_var - 0.1)
    tiled, tiled_var = run()
    rows, rows_var = run(tiles=False)
    rms = lambda a: np.sqrt(np.mean(((a - exact) / field_sd) ** 2))
    assert rms(tiled) < 0.01 and rms(tiled) < rms(rows), (rms(tiled),
                                                          rms(rows))
    assert (tiled_var / exact_var).min() > 0.999
    assert (tiled_var / exact_var).max() < 1.01

    # steps of the mean between horizontal neighbours, against the exact
    # field's, in units of its own, at a tile's edge and where a row's
    # neighbourhood changes
    width = grid.grid_size[0]
    first = np.flatnonzero(np.arange(grid.n_data) % width < width - 1)
    second = first + 1
    edge = (first % width + 1) % cells[0] == 0
    x = model._transform(tf.constant(grid.coordinates[first])).numpy()
    y = model._transform(tf.constant(grid.coordinates[second])).numpy()
    tree = spatial.cKDTree(model._transform(model._x).numpy())
    changed = (np.sort(tree.query(x, k=32)[1], axis=1)
               != np.sort(tree.query(y, k=32)[1], axis=1)).any(axis=1)
    assert edge.sum() > 20 and changed.sum() > 20

    def jump(mean, pairs):
        step = (mean[second] - mean[first]) - (exact[second] - exact[first])
        scale = field_sd[first]
        return np.sqrt(np.mean((step[pairs] / scale[pairs]) ** 2))
    assert jump(tiled, edge) < jump(rows, changed), (jump(tiled, edge),
                                                     jump(rows, changed))
    assert jump(tiled, ~edge) < jump(tiled, edge)


def _block_fixture(warp=None, **kwargs):
    model = _model(n_near=80, warping=warp, **kwargs)
    blocks = geoml.data.Blocks2D(start=[5, 5], n=[9, 7], step=[10, 12],
                                 discretization=[3, 2])
    coordinates = blocks.get_batched_coordinates(
        np.arange(blocks.n_data))[0]
    frame = pd.DataFrame(coordinates, columns=["X", "Y"])
    points = geoml.data.PointData(frame, ["X", "Y"])
    return model, blocks, points


def test_a_block_is_the_mean_of_its_sub_points():
    """`VGPNetwork`'s block: the latent moments and the value are means
    over the sub-points, so are the noise variance and the realizations;
    `dispersion` is the variance among them of the realization, averaged
    over the realizations. With every datum in the neighbourhood the
    sub-points have the answers of points at their places."""
    model, blocks, points = _block_fixture(warping.Arcsinh(1))
    per = int(np.prod(blocks.discretization))
    for tiles in (True, False):
        model.predict(blocks, n_sim=30, tiles=tiles)
        block, block_sims = _answer(blocks)
        model.predict(points, n_sim=30, tiles=False)
        sub, sub_sims = _answer(points)
        mean = lambda a: a.reshape(blocks.n_data, per, *a.shape[1:]).mean(1)
        for name in block:
            assert np.allclose(block[name], mean(sub[name]), atol=1e-9), name
        assert np.allclose(block_sims, mean(sub_sims), atol=1e-4)
        within = sub_sims.reshape(blocks.n_data, per, -1).var(axis=1)
        assert np.allclose(_field(model, blocks, "dispersion"),
                           within.mean(axis=1), rtol=1e-5)
        # a place has no interior, and neither does a call without
        # realizations
        assert np.isnan(_field(model, points, "dispersion")).all()
        model.predict(blocks)
        assert np.isnan(_field(model, blocks, "dispersion")).all()
        assert np.allclose(_field(model, blocks, "prediction"),
                           block["prediction"], atol=1e-9)

    # a block of one sub-point is a point, and has no dispersion
    model, blocks, points = _block_fixture()
    single = geoml.data.Blocks2D(start=[5, 5], n=[9, 7], step=[10, 12])
    model.predict(single, n_sim=4)
    model.predict(points, n_sim=4)
    assert np.isnan(_field(model, single, "dispersion")).all()


def test_the_sub_points_of_a_block_have_the_joint_law_of_the_field():
    """The dispersion of a linear warping is known from the exact
    posterior: the spread of the sub-points' means plus their mean variance
    less the variance of their mean. Blocks that share a tile's
    neighbourhood must have it."""
    geoml.set_seed(3)
    model = _model(n_near=80)
    blocks = geoml.data.Blocks2D(start=[36, 36], n=[2, 2], step=[8, 8],
                                 discretization=[3, 3])
    assert _cells(model, blocks).prod() == 4      # one tile holds them all
    model.predict(blocks, n_sim=2000)
    std = model.warping.parameters["std"].get_value().numpy()[0]

    x = model._transform(model._x).numpy()
    noise = float(model.parameters["noise"].get_value())
    variance = float(model.covariance.point_variance(model._x[:1])[0])

    def kernel(a, b):
        distance = np.linalg.norm(a[:, None] - b[None], axis=-1)
        return variance * model._kernel.kernelize(
            tf.constant(distance)).numpy()

    coordinates = blocks.get_batched_coordinates(
        np.arange(blocks.n_data))[0]
    rows = model._transform(tf.constant(coordinates)).numpy()
    cross = kernel(rows, x)
    posterior = kernel(rows, rows) - cross @ np.linalg.solve(
        kernel(x, x) + noise * np.eye(len(x)), cross.T)
    mean = _field(model, blocks, "latent_mean")
    sub_mean = np.linalg.solve(kernel(x, x) + noise * np.eye(len(x)),
                               model.warping.forward(model._y)[0].numpy()[:, 0]
                               )
    sub_mean = cross @ sub_mean
    assert np.allclose(sub_mean.reshape(4, 9).mean(1), mean, atol=1e-8)
    want = []
    for b in range(4):
        part = slice(9 * b, 9 * b + 9)
        sigma = posterior[part, part]
        want.append(std ** 2 * (np.var(sub_mean[part])
                                + np.trace(sigma) / 9 - sigma.sum() / 81))
    got = _field(model, blocks, "dispersion")
    assert np.allclose(got, want, rtol=0.08), (got, want)


# --------------------------------------------------------------------------- #
# (h) a search ellipsoid with octants
# --------------------------------------------------------------------------- #
def _search(**kwargs):
    kwargs.setdefault("maxrange", 10.0)
    return neighbours.SearchEllipsoid(**kwargs)


def _caught(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [str(w.message) for w in caught]


def test_a_search_wide_enough_changes_nothing():
    """With every datum inside the ellipsoid and no limit per octant, in the
    kernel's own metric, the model is the one without a search: the
    training likelihood, rows, tiles, realizations."""
    plain = _model(data=_cloud(150, 4, 2), n_near=12)
    wide = _model(data=_cloud(150, 4, 2), n_near=12,
                  search=neighbours.SearchEllipsoid(1e6))
    assert np.array_equal(plain._earlier.numpy(), wide._earlier.numpy())
    assert abs(float(plain.log_likelihood())
               - float(wide.log_likelihood())) < 1e-10
    grid = geoml.data.Grid2D(start=[0, 0], n=[23, 17], step=[4, 5])
    other = geoml.data.Grid2D(start=[0, 0], n=[23, 17], step=[4, 5])
    for tiles in (True, False):
        plain.predict(grid, n_sim=3, tiles=tiles)
        assert not _caught(lambda: wide.predict(other, n_sim=3, tiles=tiles))
        for name in ("latent_mean", "latent_variance", "prediction",
                     "noise_variance"):
            assert np.allclose(_field(plain, grid, name),
                               _field(wide, other, name), atol=1e-10), name
        assert np.allclose(_simulations(grid), _simulations(other),
                           atol=1e-5)
        assert np.all(_field(wide, other, "unconditioned") == 0.0)
    # and the plain model leaves the flag missing, as it was
    assert np.all(np.isnan(_field(plain, grid, "unconditioned")))


def test_a_row_with_no_data_inside_is_the_prior_and_is_flagged():
    model = _model(n_near=12, search=_search(max_per_octant=2))
    places = _points(150, 6, values=False)
    n_sim = 4
    seen = _caught(lambda: model.predict(places, n_sim=n_sim))
    flag = _field(model, places, "unconditioned")
    empty = flag == 1.0
    assert set(np.unique(flag)) == {0.0, 1.0}
    assert 10 < empty.sum() < 140
    # one warning, with the number of rows
    assert len(seen) == 1 and seen[0].startswith("%d of 150 rows"
                                                  % empty.sum())

    # the rows with no data in their ellipsoid, by looking at every datum
    near = np.linalg.norm(
        places.coordinates[:, None] - model.data.coordinates[None], axis=-1)
    assert np.array_equal(empty, np.all(near > model.search.maxrange, axis=1))

    variance = float(model.covariance.point_variance(model._x[:1])[0])
    noise = float(model.parameters["noise"].get_value())
    assert np.all(_field(model, places, "latent_mean")[empty] == 0.0)
    assert np.allclose(_field(model, places, "latent_variance")[empty],
                       variance + noise)
    assert np.all(_field(model, places, "latent_variance")[~empty]
                  < variance + noise)
    # the realization there is the unconditioned draw of the prior
    mixture = md._kernel_mixture(model._kernel)
    x = model._transform(tf.constant(places.coordinates))
    draw = md._prior_draw(mixture, 2, n_sim, model.options.seed)
    prior = md._prior_at(x, draw, tf.constant(variance, tf.float64)).numpy()
    assert np.allclose(_simulations(places)[empty],
                       _raw(model, prior[empty]), atol=1e-4)
    assert not np.allclose(_simulations(places)[~empty],
                           _raw(model, prior[~empty]), atol=1e-2)
    # and the prediction is what the prior says through the warping
    assert np.allclose(_field(model, places, "prediction")[empty],
                       _brute_expectation(
                           model, np.zeros([empty.sum(), 1]),
                           np.full([empty.sum(), 1], variance + noise),
                           64).ravel(), rtol=1e-4)

    # no warning where every row has data
    full = _model(n_near=12, search=_search(maxrange=80.0))
    assert not _caught(lambda: full.predict(_points(30, 6, values=False)))


def test_a_search_selects_by_octant():
    """Data crowded on one side of a row do not crowd out the other sides:
    with a limit per octant the neighbourhood reaches across them."""
    rng = np.random.default_rng(8)
    df = pd.DataFrame({"X": np.concatenate([rng.uniform(40, 45, 40),
                                            rng.uniform(56, 60, 4)]),
                       "Y": np.concatenate([rng.uniform(48, 52, 40),
                                            rng.uniform(48, 52, 4)])})
    df["V"] = np.sin(df.X / 10) + 0.1 * rng.normal(size=len(df))
    data = geoml.data.PointData(df, ["X", "Y"])
    data.add_continuous_variable("V", df["V"].values)
    place = geoml.data.PointData(pd.DataFrame({"X": [50.0], "Y": [50.0]}),
                                 ["X", "Y"])
    answers = []
    for cap in (None, 2):
        model = _model(data=data, n_near=6, search=_search(
            maxrange=30.0, max_per_octant=cap))
        found = neighbours.nearest(model._x.numpy(), np.array([[50., 50.]]),
                                   6, model._search_tree, model.search)[0]
        x = model._x.numpy()[found[found < len(df)]]
        answers.append(np.sum(x[:, 0] > 50.0))
        model.predict(place)
    # without the limit the six nearest are all on the crowded side
    assert answers == [0, 2]


def test_rows_and_tiles_with_a_search():
    """A tile has the neighbourhood of its centre, enlarged: a row it
    leaves with no data has none in the tile's either, and rows and tiles
    stay near each other where both have data."""
    data = _cloud(200, 5, 2)
    model = _model(data=data, n_near=12, search=_search(
        maxrange=9.0, minrange=5.0, azimuth=40.0, max_per_octant=3))
    grid = geoml.data.Grid2D(start=[0, 0], n=[40, 40], step=[2.5, 2.5])
    model.predict(grid, n_sim=2, tiles=True)
    tiled = _answer(grid), _field(model, grid, "unconditioned").copy()
    model.predict(grid, n_sim=2, tiles=False)
    rows = _answer(grid), _field(model, grid, "unconditioned").copy()
    # left out, `tiles` is off for a model with a search
    model.predict(grid, n_sim=2)
    assert np.array_equal(
        _field(model, grid, "unconditioned"), rows[1], equal_nan=True)
    assert _cells(model, grid).max() > 1
    # a tile's ellipsoid holds the row's, so a flagged tile row is flagged
    # by rows too, and there are rows of both kinds
    assert np.all(rows[1][tiled[1] == 1.0] == 1.0)
    assert 0 < (tiled[1] == 1.0).sum() <= (rows[1] == 1.0).sum() \
        < grid.n_data
    both = (tiled[1] == 0.0) & (rows[1] == 0.0)
    diff = _answer_difference(tiled[0][0], rows[0][0], both)
    assert diff < 0.35, diff


def _answer_difference(a, b, where):
    """The RMS difference of two means, in units of their spread."""
    d = a["latent_mean"][where] - b["latent_mean"][where]
    return float(np.sqrt(np.mean(d ** 2)) / np.std(b["latent_mean"][where]))


def test_a_block_has_the_search_of_its_sub_points():
    model = _model(n_near=10, search=_search(max_per_octant=3))
    blocks = geoml.data.Blocks2D(start=[0, 0], n=[19, 14], step=[5, 7],
                                 discretization=[2, 2])
    seen = _caught(lambda: model.predict(blocks, n_sim=3, tiles=False))
    flag = _field(model, blocks, "unconditioned")
    assert len(seen) == 1 and set(np.unique(flag)) == {0.0, 1.0}
    assert np.all(_field(model, blocks, "latent_variance")[flag == 1.0]
                  > _field(model, blocks, "latent_variance")[flag == 0.0]
                  .min())


def test_the_search_trains_on_ragged_neighbourhoods():
    model = _model(data=_cloud(200, 5, 2), n_near=10,
                   search=_search(maxrange=14.0, max_per_octant=2))
    count = (model._earlier.numpy() < model._n_data).sum(axis=1)
    assert count.min() == 0 and count.max() == 8 and count.mean() > 3
    assert len(model._earlier.numpy()) == model._n_data

    # the likelihood, written out: each datum's term from its own parents
    x, y = model._x.numpy(), model._y.numpy()[:, 0]
    mean = float(model.warping.parameters["mean"].get_value()[0])
    std = float(model.warping.parameters["std"].get_value()[0])
    z = (y - mean) / std
    noise = float(model.parameters["noise"].get_value())
    kernel = lambda a, b: model._kernel.kernelize(tf.constant(
        np.linalg.norm(a[:, None] - b[None], axis=-1) / RANGE)).numpy()
    total = -len(y) * np.log(std)
    for i, near in enumerate(model._earlier.numpy()):
        near = near[near < model._n_data]
        m, v = 0.0, 1.0
        if len(near):
            w = np.linalg.solve(
                kernel(x[near], x[near]) + noise * np.eye(len(near)),
                kernel(x[near], x[i:i + 1])[:, 0])
            m, v = w @ z[near], 1.0 - w @ kernel(x[near], x[i:i + 1])[:, 0]
        total += -0.5 * ((z[i] - m) ** 2 / (v + noise) + np.log(v + noise)
                         + np.log(2 * np.pi))
    assert abs(float(model.log_likelihood()) - total) < 1e-7

    # training works, moves the likelihood, and a batch estimates it
    before = float(model.log_likelihood())
    model.set_learning_rate(0.05)
    model.train(8)
    assert np.all(np.isfinite(model.training_log))
    assert float(model.log_likelihood()) > before
    model.train(2, batch_size=50)
    assert np.isfinite(model.training_log[-1])


def test_a_model_with_a_search_is_saved_with_it():
    model = _model(n_near=12, search=_search(
        maxrange=20.0, minrange=12.0, azimuth=40.0, max_per_octant=3,
        min_data=2))
    model.train(3)
    before = _points(60, 6, values=False)
    model.predict(before, n_sim=3)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model")
        model.save(path)
        loaded = md.NearestGP.open(path)
    assert repr(loaded.search) == repr(model.search)
    assert abs(float(loaded.log_likelihood())
               - float(model.log_likelihood())) < 1e-9
    after = _points(60, 6, values=False)
    loaded.predict(after, n_sim=3)
    for name in ("prediction", "latent_mean", "latent_variance",
                 "unconditioned"):
        assert np.allclose(_field(model, before, name),
                           _field(loaded, after, name), atol=1e-10), name
    assert np.allclose(_simulations(before), _simulations(after), atol=1e-5)


def test_what_a_search_refuses():
    _raises(ValueError, lambda: _model(search=3.0), "SearchEllipsoid")
    _raises(ValueError, lambda: _model(n_near=2, search=_search(min_data=3)),
            "at least 3")
    _raises(ValueError, lambda: _model(search=neighbours.SearchEllipsoid(
        10.0, 8.0, 5.0)), "midrange")
    _raises(ValueError, lambda: _model(search=neighbours.SearchEllipsoid(
        10.0, dip=20.0)), "dip")
    model = _model(search=_search())
    try:
        model.predict(_points(5, 1), search=_search())
    except TypeError:
        return
    raise AssertionError("predict took a search")


def test_the_search_leaves_the_parameters_as_they_were():
    plain, searched = _model(), _model(search=_search())
    assert [p.variable.shape for p in plain.all_parameters] \
        == [p.variable.shape for p in searched.all_parameters]


def test_a_later_prediction_without_a_search_clears_the_flag():
    places = _points(60, 8, values=False)
    searched = _model(n_near=12, search=_search(max_per_octant=2))
    searched.predict(places)
    assert np.any(_field(searched, places, "unconditioned") == 1.0)
    plain = _model(n_near=12)
    assert not _caught(lambda: plain.predict(places))
    assert np.all(np.isnan(_field(plain, places, "unconditioned")))


def test_predict_refuses_a_neighbourhood_smaller_than_min_data():
    model = _model(n_near=12, search=_search(min_data=2))
    _raises(ValueError, lambda: model.predict(
        _points(10, 9, values=False), n_near=1), "at least 2 data")
