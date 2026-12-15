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
"""GP: the exact model, with the conventions of NearestGP.

Each test is a reproduction from the roadmap's "Findings on the exact GP
model" (2026-12-14), written to fail on the model of that day, or a check
of what the fix makes true: the fit term against an independent NumPy
Gaussian density, `prediction` as an expectation, realizations by
Matheron's rule against the analytic posterior (with a trend and with
directional data), the noise variance, the cut-offs and the replayed seed.
"""
import numpy as np
import pandas as pd
import tensorflow as tf

import geoml
import geoml.kernels as kr
import geoml.models as md
import geoml.transform as tr
import geoml.warping as warping

RANGE = 40.0
NOISE = 0.2


def _frame(n, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"X": rng.uniform(0, 100, n),
                         "Y": rng.uniform(0, 100, n)})


def _points(n=40, seed=3, values=True):
    df = _frame(n, seed)
    points = geoml.data.PointData(df, ["X", "Y"])
    if values:
        rng = np.random.default_rng(seed + 1)
        points.add_continuous_variable(
            "V", np.sin(df.X / 20) + np.cos(df.Y / 25)
            + 0.2 * rng.normal(size=n))
    return points


def _line(n=41):
    """`n` places along a line, 2.5 apart, among the data's."""
    return geoml.data.PointData(pd.DataFrame(
        {"X": np.linspace(10, 10 + 2.5 * (n - 1), n), "Y": np.full(n, 50.0)}),
        ["X", "Y"])


def _gp(data=None, covariance=None, noise=NOISE, **kwargs):
    geoml.set_seed(11)
    data = _points() if data is None else data
    if covariance is None:
        covariance = kr.Covariance(kr.Matern32(), tr.Isotropic(RANGE))
    kwargs.setdefault("options", md.GPOptions(verbose=False))
    model = md.GP(data, "V", covariance, **kwargs)
    model.parameters["noise"].set_value(noise)
    return model


def _field(newdata, name):
    return getattr(newdata.variables["V"], name).values.to_numpy()


def _simulations(newdata):
    return np.asarray(newdata.variables["V"].simulations.to_numpy(),
                      dtype=float)


def _latent(model, raw):
    mean = model.warping.parameters["mean"].get_value().numpy()[0]
    std = model.warping.parameters["std"].get_value().numpy()[0]
    return (raw - mean) / std


def _raw(model, latent):
    return model.warping.backward(tf.constant(
        np.reshape(latent, [-1, 1]), tf.float64)).numpy().reshape(
        np.shape(latent))


def _matrix(model, x, y):
    return model.covariance.covariance_matrix(
        tf.constant(x, tf.float64), tf.constant(y, tf.float64)).numpy()


def _gaussian_density(y, cov):
    """`log N(y; 0, cov)`, in NumPy."""
    chol = np.linalg.cholesky(cov)
    z = np.linalg.solve(chol, y)
    return (-0.5 * z @ z - np.log(np.diag(chol)).sum()
            - 0.5 * len(y) * np.log(2 * np.pi))


def _raises(error, call, text):
    try:
        call()
    except error as caught:
        assert text in str(caught), str(caught)
        return
    raise AssertionError("no %s raised" % error.__name__)


def _posterior(model, x_new, trend=False):
    """The posterior mean and covariance of the latent field at `x_new`
    (noise not included) by the textbook formulas, in NumPy: simple
    kriging, or universal kriging with a flat prior on the coefficients of
    `1, x, y` when `trend`. Point data only."""
    x = model.data.coordinates
    y = model.warping.forward(tf.constant(
        model.data.variables["V"].measurements.values.to_numpy()[:, None],
        tf.float64))[0].numpy()[:, 0]
    noise = model.parameters["noise"].get_value().numpy()
    cov = _matrix(model, x, x) + noise * np.eye(len(x))
    cross = _matrix(model, x_new, x)
    prior = _matrix(model, x_new, x_new)
    solve = np.linalg.solve(cov, np.column_stack([y, cross.T]))
    mean = cross @ solve[:, 0]
    post = prior - cross @ solve[:, 1:]
    if trend:
        design = np.column_stack([np.ones(len(x)), x])
        design_new = np.column_stack([np.ones(len(x_new)), x_new])
        inv = np.linalg.inv(design.T @ np.linalg.solve(cov, design))
        resid = design_new - cross @ np.linalg.solve(cov, design)
        mean = mean + resid @ inv @ design.T @ solve[:, 0]
        post = post + resid @ inv @ resid.T
    return mean, post


# --------------------------------------------------------------------------- #
# (a) the fit term, whatever the covariance's diagonal
# --------------------------------------------------------------------------- #
def test_the_log_likelihood_is_the_gaussian_density_under_scale():
    for amplitude in (0.25, 1.0, 4.0, 9.0):
        covariance = kr.Scale(kr.Covariance(kr.Matern32(),
                                            tr.Isotropic(RANGE)))
        model = _gp(covariance=covariance)
        covariance.parameters["amplitude"].set_value(amplitude)
        x = model.data.coordinates
        y, log_derivative = model.warping.forward(tf.constant(
            model.data.variables["V"].measurements.values.to_numpy()[:, None],
            tf.float64))
        # the jitter enters in the units of the correlation
        cov = _matrix(model, x, x) \
            + (NOISE + 1e-9 * amplitude) * np.eye(len(x))
        want = _gaussian_density(y.numpy()[:, 0], cov) \
            + float(tf.reduce_sum(log_derivative))
        got = float(model.log_likelihood(1e-9))
        assert abs(got - want) < 1e-6, (amplitude, got, want)


def test_the_trend_likelihood_is_the_restricted_one():
    # REML: log N(y; 0, C) + b' A^-1 b / 2 - log|A| / 2 + 3 log(2 pi) / 2,
    # with A = T' C^-1 T and b = T' C^-1 y
    for amplitude in (0.25, 1.0, 4.0):
        covariance = kr.Scale(kr.Covariance(kr.Matern32(),
                                            tr.Isotropic(RANGE)))
        model = _gp(covariance=covariance, use_trend=True)
        covariance.parameters["amplitude"].set_value(amplitude)
        x = model.data.coordinates
        y, log_derivative = model.warping.forward(tf.constant(
            model.data.variables["V"].measurements.values.to_numpy()[:, None],
            tf.float64))
        y = y.numpy()[:, 0]
        cov = _matrix(model, x, x) \
            + (NOISE + 1e-9 * amplitude) * np.eye(len(x))
        design = np.column_stack([np.ones(len(x)), x])
        mat_a = design.T @ np.linalg.solve(cov, design)
        b = design.T @ np.linalg.solve(cov, y)
        want = (_gaussian_density(y, cov) + 0.5 * b @ np.linalg.solve(mat_a, b)
                - 0.5 * np.linalg.slogdet(mat_a)[1] + 1.5 * np.log(2 * np.pi)
                + float(tf.reduce_sum(log_derivative)))
        got = float(model.log_likelihood(1e-9))
        assert abs(got - want) < 1e-5, (amplitude, got, want)


def test_the_log_likelihood_is_the_gaussian_density_with_gradients():
    df = _frame(30, 8)
    data = geoml.data.PointData(df, ["X", "Y"])
    data.add_continuous_variable("V", np.sin(df.X / 20) + np.cos(df.Y / 25))
    slopes = _frame(6, 9)
    slopes["dx"], slopes["dy"] = np.cos(0.4), np.sin(0.4)
    directional = geoml.data.DirectionalData(
        slopes, ["X", "Y"], ["dx", "dy"])
    directional.add_continuous_variable("V", 0.01 * np.arange(6.0))
    model = _gp(data, kr.Covariance(kr.Matern52(), tr.Isotropic(RANGE)),
                warping=warping.Identity(1), directional_data=directional)
    x, x_dir = data.coordinates, directional.coordinates
    d = directional.directions
    cov = model.covariance
    c0 = cov.self_covariance_matrix(tf.constant(x)).numpy()
    c1 = cov.covariance_matrix_d1(tf.constant(x), tf.constant(x_dir),
                                  tf.constant(d)).numpy()
    c2 = cov.self_covariance_matrix_d2(tf.constant(x_dir),
                                       tf.constant(d)).numpy()
    full = np.block([[c0, c1], [c1.T, c2]]) \
        + np.diag(np.r_[np.full(30, NOISE), np.zeros(6)] + 1e-9 * np.r_[
            np.ones(30), np.diag(c2)])
    y = np.r_[data.variables["V"].measurements.values.to_numpy(),
              0.01 * np.arange(6.0)]
    want = _gaussian_density(y, full)
    got = float(model.log_likelihood(1e-9))
    # a derivative row's variance is not 1 (here about 5e-4)
    assert abs(c2[0, 0] - 1) > 0.5
    assert abs(got - want) < 1e-6, (got, want)


def test_the_amplitude_is_not_driven_to_its_bound():
    """Under the old fit term the likelihood peaked at the lower edge of
    the amplitude's grid for data of variance 1 and a unit Matern."""
    data = _points(60, 4)
    values = np.empty(0)
    for amplitude in (0.1, 0.3, 0.6, 1.0, 3.0):
        covariance = kr.Scale(kr.Covariance(kr.Matern32(),
                                            tr.Isotropic(RANGE)))
        model = _gp(data, covariance)
        covariance.parameters["amplitude"].set_value(amplitude)
        values = np.append(values, float(model.log_likelihood(1e-9)))
    assert 0 < np.argmax(values) < len(values) - 1, values


# --------------------------------------------------------------------------- #
# (b) `prediction` is an expectation
# --------------------------------------------------------------------------- #
def test_prediction_is_the_expectation_of_the_back_map():
    places = _points(25, 9, values=False)
    for n_sim in (0, 30):
        model = _gp()
        model.predict(places, n_sim=n_sim)
        mean = _field(places, "latent_mean")
        var = _field(places, "latent_variance")
        # a linear warping: the back-map of the mean, with no bias
        assert np.abs(_field(places, "prediction")
                      - _raw(model, mean)).max() < 1e-9

    # a curved one, against 200 Gauss-Hermite nodes
    df = _frame(50, 5)
    data = geoml.data.PointData(df, ["X", "Y"])
    data.add_continuous_variable(
        "V", np.exp(0.7 * np.sin(df.X / 20) + 0.2 * np.cos(df.Y / 25)))
    chained = warping.ChainedWarping(warping.Log(1), warping.ZScore(1))
    model = _gp(data, warping=chained)
    model.predict(places, n_sim=0)
    mean = _field(places, "latent_mean")
    var = _field(places, "latent_variance")
    roots, weights = np.polynomial.hermite.hermgauss(200)
    nodes = mean[:, None] + np.sqrt(2 * var)[:, None] * roots
    want = (_raw(model, nodes) * weights).sum(-1) / np.sqrt(np.pi)
    assert np.abs(_field(places, "prediction") / want - 1).max() < 1e-4
    # and it is not the back-map of the mean
    assert np.abs(_field(places, "prediction") / _raw(model, mean) - 1
                  ).max() > 1e-2


# --------------------------------------------------------------------------- #
# (c) realizations
# --------------------------------------------------------------------------- #
def test_distant_rows_are_not_perfectly_correlated():
    """At HEAD of 2026-12-14 every row was a monotone function of the same
    normals: a rank correlation of 1 at any distance."""
    model = _gp(_points(60, 4))
    line = _line()
    model.predict(line, n_sim=400)
    sims = _latent(model, _simulations(line))
    correlation = np.corrcoef(sims)
    assert abs(correlation[0, -1]) < 0.2, correlation[0, -1]
    # 2.5 apart on a range of 40: close to the posterior's
    _, post = _posterior(model, line.coordinates)
    want = post[0, 1] / np.sqrt(post[0, 0] * post[1, 1])
    assert abs(correlation[0, 1] - want) < 0.08, (correlation[0, 1], want)


def test_realizations_do_not_depend_on_the_batches():
    model = _gp()
    one, many = _line(), _line()
    model.predict(one, n_sim=12)
    model.options.prediction_batch_size = 7
    model.predict(many, n_sim=12)
    assert np.abs(_simulations(one) - _simulations(many)).max() < 1e-12
    for name in ("latent_mean", "prediction", "noise_variance"):
        assert np.abs(_field(one, name) - _field(many, name)).max() < 1e-12


def test_realizations_have_the_posterior_moments():
    n_sim = 2000
    model = _gp(_points(60, 4))
    line = _line()
    model.predict(line, n_sim=n_sim)
    sims = _latent(model, _simulations(line))
    mean, post = _posterior(model, line.coordinates)
    sd = np.sqrt(np.diag(post))
    # the sample mean within 5 standard errors, the variances within 4
    assert np.abs((sims.mean(1) - mean) / sd).max() < 5 / np.sqrt(n_sim)
    assert np.abs(sims.var(1) / np.diag(post) - 1).max() \
        < 4 * np.sqrt(2 / n_sim)
    # increments between neighbouring rows
    want = np.diag(post)[:-1] + np.diag(post)[1:] - 2 * np.diag(post, 1)
    got = np.diff(sims, axis=0).var(1)
    assert np.abs(got / want - 1).max() < 0.12, np.abs(got / want - 1).max()


def test_realizations_with_a_trend_have_the_universal_kriging_posterior():
    n_sim = 2000
    model = _gp(_points(60, 4), use_trend=True)
    line = _line()
    model.predict(line, n_sim=n_sim)
    sims = _latent(model, _simulations(line))
    mean, post = _posterior(model, line.coordinates, trend=True)
    assert np.abs(_field(line, "latent_mean") - mean).max() < 1e-6
    # the model's variance is the field's and the noise
    assert np.abs(_field(line, "latent_variance") - NOISE
                  - np.diag(post)).max() < 1e-6
    sd = np.sqrt(np.diag(post))
    assert np.abs((sims.mean(1) - mean) / sd).max() < 5 / np.sqrt(n_sim)
    assert np.abs(sims.var(1) / np.diag(post) - 1).max() \
        < 4 * np.sqrt(2 / n_sim)
    want = np.diag(post)[:-1] + np.diag(post)[1:] - 2 * np.diag(post, 1)
    got = np.diff(sims, axis=0).var(1)
    assert np.abs(got / want - 1).max() < 0.12, np.abs(got / want - 1).max()


def _gradient_model():
    data = _points(25, 8)
    slopes = _frame(5, 9)
    slopes["dx"], slopes["dy"] = np.cos(0.4), np.sin(0.4)
    directional = geoml.data.DirectionalData(
        slopes, ["X", "Y"], ["dx", "dy"])
    directional.add_continuous_variable("V", 0.01 * np.arange(5.0))
    return _gp(data, kr.Covariance(kr.Matern52(), tr.Isotropic(RANGE)),
               warping=warping.Identity(1), directional_data=directional)


def test_realizations_with_gradients_have_the_posterior_moments():
    n_sim = 2000
    model = _gradient_model()
    line = _line()
    model.predict(line, n_sim=n_sim)
    sims = _simulations(line)

    # the posterior from the full covariance, in NumPy
    cov, d = model.covariance, model.directional_data
    x, x_dir = model.data.coordinates, d.coordinates
    y = np.r_[model.data.variables["V"].measurements.values.to_numpy(),
              d.variables["V"].measurements.values.to_numpy()]
    c0 = cov.self_covariance_matrix(tf.constant(x)).numpy()
    c1 = cov.covariance_matrix_d1(tf.constant(x), tf.constant(x_dir),
                                  tf.constant(d.directions)).numpy()
    c2 = cov.self_covariance_matrix_d2(tf.constant(x_dir),
                                       tf.constant(d.directions)).numpy()
    full = np.block([[c0, c1], [c1.T, c2]]) \
        + np.diag(np.r_[np.full(len(x), NOISE), np.zeros(len(x_dir))])
    new = line.coordinates
    cross = np.column_stack([
        cov.covariance_matrix(tf.constant(new), tf.constant(x)).numpy(),
        cov.covariance_matrix_d1(tf.constant(new), tf.constant(x_dir),
                                 tf.constant(d.directions)).numpy()])
    prior = cov.covariance_matrix(tf.constant(new), tf.constant(new)).numpy()
    solve = np.linalg.solve(full, np.column_stack([y, cross.T]))
    mean, post = cross @ solve[:, 0], prior - cross @ solve[:, 1:]

    assert np.abs(_field(line, "latent_mean") - mean).max() < 1e-5
    sd = np.sqrt(np.diag(post))
    assert np.abs((sims.mean(1) - mean) / sd).max() < 5 / np.sqrt(n_sim)
    assert np.abs(sims.var(1) / np.diag(post) - 1).max() \
        < 4 * np.sqrt(2 / n_sim)
    want = np.diag(post)[:-1] + np.diag(post)[1:] - 2 * np.diag(post, 1)
    got = np.diff(sims, axis=0).var(1)
    assert np.abs(got / want - 1).max() < 0.12, np.abs(got / want - 1).max()


def test_gp_realizations_are_nearest_gps_with_every_datum():
    """The same prior draw and noise draws: draw for draw, and every field."""
    exact = _gp()
    near = md.NearestGP(
        exact.data, "V", kr.Covariance(kr.Matern32(), tr.Isotropic(RANGE)),
        n_near=40, options=exact.options)
    near.parameters["noise"].set_value(NOISE)
    for n_sim in (0, 20):
        a, b = _points(25, 9, values=False), _points(25, 9, values=False)
        exact.predict(a, n_sim=n_sim)
        near.predict(b, n_sim=n_sim)
        for name in ("latent_mean", "latent_variance", "prediction",
                     "noise_variance"):
            assert np.abs(_field(a, name) - _field(b, name)).max() < 1e-8, \
                (n_sim, name)
        if n_sim:
            assert np.abs(_simulations(a) - _simulations(b)).max() < 1e-6


def test_the_amplitude_of_a_scale_reaches_the_realizations():
    """Under `Scale` the prior draw, the correction and the moments all
    carry the amplitude: `GP` and `NearestGP` still agree."""
    def build(cls, **kwargs):
        covariance = kr.Scale(kr.Covariance(kr.Matern32(),
                                            tr.Isotropic(RANGE)))
        geoml.set_seed(11)
        model = cls(_points(), "V", covariance,
                    options=md.GPOptions(verbose=False), **kwargs)
        covariance.parameters["amplitude"].set_value(4.0)
        model.parameters["noise"].set_value(NOISE)
        return model

    exact, near = build(md.GP), build(md.NearestGP, n_near=40)
    a, b = _points(25, 9, values=False), _points(25, 9, values=False)
    exact.predict(a, n_sim=30)
    near.predict(b, n_sim=30)
    for name in ("latent_mean", "latent_variance", "prediction",
                 "noise_variance"):
        assert np.abs(_field(a, name) - _field(b, name)).max() < 1e-8, name
    assert np.abs(_simulations(a) - _simulations(b)).max() < 1e-6


def test_realizations_without_random_features_are_refused():
    places = _points(10, 9, values=False)
    spherical = kr.Covariance(kr.Spherical(), tr.Isotropic(RANGE))
    model = _gp(covariance=spherical)
    _raises(ValueError, lambda: model.predict(places, n_sim=5),
            "random features")
    summed = kr.Sum(kr.Covariance(kr.Matern32(), tr.Isotropic(RANGE)),
                    kr.Covariance(kr.Exponential(), tr.Isotropic(RANGE)))
    model = _gp(covariance=summed)
    _raises(ValueError, lambda: model.predict(places, n_sim=5),
            "alone or under Scale")
    # the moments still work
    for model in (_gp(covariance=spherical), _gp(covariance=summed)):
        places = _points(10, 9, values=False)
        model.predict(places, n_sim=0)
        assert np.all(np.isfinite(_field(places, "latent_mean")))
        assert np.all(np.isfinite(_field(places, "prediction")))


# --------------------------------------------------------------------------- #
# (d) cut-offs on the training variable
# --------------------------------------------------------------------------- #
def test_predict_with_cutoffs_on_the_training_variable():
    data = _points()
    data.variables["V"].set_cutoffs([0.0, 0.5])
    model = _gp(data)
    places = _points(10, 9, values=False)
    model.predict(places, n_sim=5)
    assert np.all(np.isfinite(_field(places, "latent_mean")))
    assert places.variables["V"].cutoffs == [0.0, 0.5]


# --------------------------------------------------------------------------- #
# E2: the noise variance
# --------------------------------------------------------------------------- #
def test_noise_variance_is_the_spread_of_a_measurement():
    places = _points(15, 9, values=False)
    # a linear warping: the noise, in data units squared
    model = _gp()
    model.predict(places, n_sim=0)
    std = model.warping.parameters["std"].get_value().numpy()[0]
    assert np.abs(_field(places, "noise_variance")
                  - NOISE * std ** 2).max() < 1e-9
    model.predict(places, n_sim=20)
    assert np.abs(_field(places, "noise_variance")
                  - NOISE * std ** 2).max() < 1e-9

    # a curved one: the spread of g(f + eps) over eps, averaged over f
    df = _frame(50, 5)
    data = geoml.data.PointData(df, ["X", "Y"])
    data.add_continuous_variable(
        "V", np.exp(0.7 * np.sin(df.X / 20) + 0.2 * np.cos(df.Y / 25)))
    chained = warping.ChainedWarping(warping.Log(1), warping.ZScore(1))
    model = _gp(data, warping=chained)
    model.predict(places, n_sim=0)
    mean = _field(places, "latent_mean")
    field_sd = np.sqrt(_field(places, "latent_variance") - NOISE)
    roots, weights = np.polynomial.hermite.hermgauss(60)
    f = mean[:, None] + np.sqrt(2) * field_sd[:, None] * roots
    e = f[..., None] + np.sqrt(2 * NOISE) * roots
    raw = _raw(model, e)
    inner = (raw * weights).sum(-1) / np.sqrt(np.pi)
    spread = (raw ** 2 * weights).sum(-1) / np.sqrt(np.pi) - inner ** 2
    want = (spread * weights).sum(-1) / np.sqrt(np.pi)
    got = _field(places, "noise_variance")
    assert np.abs(got / want - 1).max() < 3e-3, np.abs(got / want - 1).max()

    # with realizations, their average of the same spread
    other = _points(15, 9, values=False)
    model.predict(other, n_sim=3000)
    assert np.abs(_field(other, "noise_variance") / got - 1).max() < 0.15


# --------------------------------------------------------------------------- #
# (e) a model built without options replays its seed
# --------------------------------------------------------------------------- #
def _vgp(**kwargs):
    geoml.set_seed(21)
    coords = _frame(40, 6)
    point = geoml.data.PointData(coords, ["X", "Y"])
    point.add_continuous_variable("v", np.sin(coords.X / 25.0))
    inducing = geoml.data.PointData(_frame(6, 7), ["X", "Y"])
    root = geoml.latent.BasicInput(inducing, transform=tr.Isotropic(40))
    gp = geoml.latent.BasicGP(root, size=1, kernel=kr.Gaussian())
    model = md.VGPNetwork(point, "v", geoml.likelihood.Gaussian(), gp,
                          **kwargs)
    model.options.verbose = False
    model.train_full(max_iter=3)
    return model


def test_a_model_built_without_options_replays_its_seed(tmp_path):
    places = lambda: _points(12, 9, values=False)
    builders = {
        "GP": lambda: _gp(options=None),
        "NearestGP": lambda: md.NearestGP(
            _points(), "V", kr.Covariance(kr.Matern32(), tr.Isotropic(RANGE))),
        "VGPNetwork": lambda: _vgp()}
    for name, build in builders.items():
        model = build()
        model.options.verbose = False
        path = str(tmp_path / (name + ".zarr"))
        model.save(path)
        # another draw of the generator in between
        geoml.set_seed(999)
        opened = type(model).open(path)
        assert opened.options.seed == model.options.seed, name
        variable = "v" if name == "VGPNetwork" else "V"
        a, b = places(), places()
        model.predict(a, n_sim=5)
        opened.options.verbose = False
        opened.predict(b, n_sim=5)
        gap = np.abs(np.asarray(a.variables[variable].simulations.to_numpy(),
                                dtype=float)
                     - np.asarray(b.variables[variable].simulations
                                  .to_numpy(), dtype=float)).max()
        assert gap < 1e-9, (name, gap)


def test_a_model_saved_without_the_options_still_opens(tmp_path):
    """What an older save holds: the call as made, `options=None`."""
    model = _gp(options=None)
    model.options.verbose = False
    model._init_kwargs = dict(model._init_kwargs, options=None)
    path = str(tmp_path / "old.zarr")
    model.save(path)
    opened = md.GP.open(path)
    places = _points(8, 9, values=False)
    opened.options.verbose = False
    opened.predict(places, n_sim=3)
    assert np.all(np.isfinite(_field(places, "latent_mean")))
