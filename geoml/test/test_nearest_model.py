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

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import optimize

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
