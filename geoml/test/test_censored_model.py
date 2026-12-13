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
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""`likelihood.CensoredSimplex` in a model.

The row forms themselves are `test_censored_simplex.py`'s. Pinned here:
the warping it takes and refuses; a start with zeros, which `PowerSimplex`
refuses under `Gaussian`; training on a `MassFractionVariable` with zeros
and rows missing parts, with only the rows missing too many left out;
predictions closed and holding exact zeros; a likelihood that does not
depend on how the rows are batched; and a save.
"""
import warnings

import numpy as np
import pytest
import tensorflow as tf

import geoml
import geoml.likelihood as lk
import geoml.persistence as persistence
import geoml.warping as wp

D = 4


def _fractions(n, seed):
    """Compositions drawn from the family at a power of one half, with
    zeros where the latent row leaves the simplex."""
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0.0, 100.0, (n, 2))
    d2 = ((coords[:, None] - coords[None]) ** 2).sum(-1)
    chol = np.linalg.cholesky(np.exp(-d2 / (2 * 25.0 ** 2))
                              + 1e-6 * np.eye(n))
    latent = chol @ rng.standard_normal((n, D)) \
        + 0.6 * rng.standard_normal((n, D))
    warping = wp.PowerSimplex(D, alpha=0.5)
    warping.scale = tf.constant([[0.4, 0.3, 0.2, 0.1]], tf.float64)
    x = warping.backward(tf.constant(latent, tf.float64)).numpy()
    x[x < 1e-12] = 0.0
    return coords, x


def _model(x, coords, likelihood, variable="mass_fraction",
           censoring=None):
    point = geoml.data.PointData.from_array(coords, ["x", "y"])
    if variable == "mass_fraction":
        point.add_mass_fraction_variable("m", list("abcd"), x,
                                         censoring=censoring)
    else:
        point.add_compositional_variable("m", list("abcd"), x)
    inducing = geoml.data.PointData.from_array(
        np.random.default_rng(1).uniform(0.0, 100.0, (12, 2)), ["x", "y"])
    geoml.set_seed(1234)
    gp = geoml.latent.BasicGP(geoml.latent.BasicInput(
        inducing, transform=geoml.transform.Isotropic(30.0)), size=D)
    return point, geoml.models.VGPNetwork(
        point, "m", likelihood, gp,
        options=geoml.models.GPOptions(verbose=False, training_samples=8))


def _censored(alpha=0.5, **kwargs):
    return lk.CensoredSimplex(wp.ChainedWarping(
        wp.PowerSimplex(D, alpha=alpha), wp.ZScore(D)), **kwargs)


# --------------------------------------------------------------------------- #
# the warping
# --------------------------------------------------------------------------- #
def test_the_warping_starts_with_a_simplex_warping():
    lk.CensoredSimplex(wp.PowerSimplex(D))
    lk.CensoredSimplex(wp.ScaledSimplex(D))
    lk.CensoredSimplex(wp.ChainedWarping(
        wp.PowerSimplex(D), wp.SinhArcsinh(D), wp.ZScore(D)))
    with pytest.raises(TypeError, match="start with PowerSimplex"):
        lk.CensoredSimplex(wp.ZScore(D))


class _Narrowing(wp.Identity):
    """A link from D columns to fewer that does not say what it drops."""

    def __init__(self):
        super().__init__(D)
        self._size_out = D - 1
        self._mixes = True


@pytest.mark.parametrize("link", [lambda: wp.BoxCox(D), lambda: wp.Log(D),
                                  lambda: wp.Softplus(D), _Narrowing])
def test_a_link_off_the_whole_line_or_projecting_blindly_is_refused(link):
    made = link()
    with pytest.raises(TypeError, match=type(made).__name__):
        lk.CensoredSimplex(wp.ChainedWarping(wp.PowerSimplex(D), made))


def test_a_pca_dropping_directions_is_taken():
    likelihood = lk.CensoredSimplex(wp.ChainedWarping(
        wp.PowerSimplex(D), wp.PCA(D, D - 1)))
    assert not likelihood.em_exact()


def test_a_power_of_zero_takes_no_zero():
    coords, x = _fractions(60, 0)
    assert (x == 0).any()
    with pytest.raises(wp.DomainError, match="power of zero"):
        _model(x, coords, _censored(alpha=0.0))


def test_categories_read_as_fractions_train_through_a_zscore():
    """A category read as a mass fraction is all of one part in every row,
    so each part's positive values are all the whole: a ZScore after the
    simplex warping starts from no spread, which counts as a standard
    deviation of one (it divided by zero, and the bound read -5e31 on
    Assen)."""
    rng = np.random.default_rng(3)
    coords = rng.uniform(0.0, 100.0, (60, 2))
    x = np.eye(D)[rng.integers(0, D, 60)]
    _, model = _model(x, coords, _censored(alpha=0.5))
    std = model.likelihoods[0].warping.warpings[-1].parameters["std"]
    np.testing.assert_allclose(std.get_value(), 1.0)
    model.train_full(max_iter=5)
    assert np.all(np.isfinite(model.training_log))
    assert model.training_log[-1] > -1e4


# --------------------------------------------------------------------------- #
# training and prediction
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def trained():
    coords, x = _fractions(80, 2)
    x[:6, 1] = np.nan
    x[6:9, 2:] = np.nan
    x[9, :3] = np.nan                     # three missing, beyond the limit
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        point, model = _model(x, coords, _censored(max_hidden=2))
    model.train_full(max_iter=30)
    return point, model, x, [str(w.message) for w in caught]


def test_only_the_rows_missing_too_many_parts_are_left_out(trained):
    _, model, x, messages = trained
    assert any("1 row(s) cannot be scored" in m and "more than 2" in m
               for m in messages)
    assert (model.has_value[9] == 0).all()
    np.testing.assert_array_equal(model.has_value[0], [1, 0, 1, 1])
    np.testing.assert_array_equal(model.has_value[7], [1, 1, 0, 0])


def test_it_trains_and_the_bound_rises(trained):
    _, model, _, _ = trained
    log = np.asarray(model.training_log)
    assert np.isfinite(log).all()
    assert log[-1] > log[0]


def test_predictions_are_closed_and_hold_exact_zeros(trained):
    _, model, _, _ = trained
    query = geoml.data.PointData.from_array(
        np.random.default_rng(3).uniform(0.0, 100.0, (40, 2)), ["x", "y"])
    model.predict(query, n_sim=16)
    sims = np.stack([np.asarray(query.values(f"m/{k}/simulations"))
                     for k in "abcd"], axis=2)
    np.testing.assert_allclose(sims.sum(axis=2), 1.0, atol=1e-10)
    assert (sims >= 0.0).all()
    assert type(query.variables["m"]) is geoml.data.MassFractionVariable
    # the zeros are the noise's: a measurement of the ground leaves the
    # simplex where the ground itself seldom does
    samples = np.asarray(model.predict_measurements(query, n_sim=8)["m"])
    assert (samples == 0.0).any()


def test_the_likelihood_does_not_depend_on_the_batch(trained):
    _, model, x, _ = trained
    lik = model.likelihoods[0]
    y, has_value = model.y, model.has_value
    samples = tf.constant(np.random.default_rng(4).normal(
        0.0, 1.0, (len(y), D, 3)), tf.float64)
    whole = lik.log_lik(None, None, tf.constant(y), tf.constant(has_value),
                        samples=samples)
    halves = sum(lik.log_lik(None, None, tf.constant(y[i]),
                             tf.constant(has_value[i]),
                             samples=tf.gather(samples, i))
                 for i in (np.arange(0, 37), np.arange(37, len(y))))
    assert float(whole) == pytest.approx(float(halves), rel=1e-12)


LIMIT = 0.03


def _below_limit(x):
    """`x` with every positive share under `LIMIT` reported as below it."""
    codes = np.where((x > 0) & (x < LIMIT), -1.0, 0.0)
    return np.where(codes < 0, LIMIT, x), codes


def test_detection_limits_are_scored_by_the_exact_route():
    coords, x = _fractions(80, 2)
    reported, codes = _below_limit(x)
    assert 5 < (codes != 0).sum()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        point, model = _model(reported, coords, _censored(),
                              censoring=codes)
    # every entry held, the limits with their side, nothing left out
    assert not [w for w in caught if "leaves them out" in str(w.message)]
    np.testing.assert_array_equal(model.censoring, codes)
    assert (model.has_value == 1.0).all()
    assert model.likelihoods[0].em_exact()
    model.train_full(max_iter=20)
    log = np.asarray(model.training_log)
    assert np.isfinite(log).all() and log[-1] > log[0]


def test_a_limit_says_more_than_a_part_not_assayed():
    coords, x = _fractions(60, 7)
    reported, codes = _below_limit(x)
    _, limits = _model(reported, coords, _censored(), censoring=codes)
    _, missing = _model(np.where(codes != 0, np.nan, x), coords, _censored())
    lik = limits.likelihoods[0]
    samples = tf.constant(np.random.default_rng(4).normal(
        0.0, 1.0, (len(x), D, 3)), tf.float64)
    with_limits = float(lik.log_lik(
        None, None, tf.constant(limits.y), tf.constant(limits.has_value),
        samples=samples, censoring=tf.constant(limits.censoring)))
    without = float(lik.log_lik(
        None, None, tf.constant(missing.y), tf.constant(missing.has_value),
        samples=samples))
    # the same rows, each censored part now confined to its side
    assert with_limits < without


def test_a_row_hiding_too_many_parts_counts_its_limits():
    coords, x = _fractions(40, 9)
    codes = np.zeros_like(x)
    x[0, 0] = np.nan
    codes[0, 1:3] = -1.0
    x[0, 1:3] = LIMIT
    with pytest.warns(UserWarning, match="hold censored, more than 2"):
        _, model = _model(x, coords, _censored(max_hidden=2),
                          censoring=codes)
    assert (model.has_value[0] == 0).all()
    assert (model.censoring[0] == 0).all()


def test_a_censored_row_is_not_closed_with_its_limit():
    coords, x = _fractions(10, 3)
    x[0] = [0.5, 0.48, LIMIT, 0.0]
    codes = np.zeros_like(x)
    codes[0, 2] = -1.0
    point = geoml.data.PointData.from_array(coords, ["x", "y"])
    point.add_mass_fraction_variable("m", list("abcd"), x, censoring=codes)
    stored = np.stack([point.variables["m"].components[k].measurements
                       .values.to_numpy() for k in "abcd"], axis=1)
    np.testing.assert_array_equal(stored[0], x[0])
    assert point.variables["m"].get_measurements()[1][0].all()


def test_a_composition_trains_too():
    coords, x = _fractions(50, 5)
    x = np.where(x <= 0, 1e-3, x)
    x = x / x.sum(axis=1, keepdims=True)
    _, model = _model(x, coords, _censored(), variable="compositional")
    model.train_full(max_iter=5)
    assert np.isfinite(model.training_log).all()


def test_a_save_keeps_the_likelihood(trained, tmp_path):
    _, model, _, _ = trained
    query = geoml.data.PointData.from_array(
        np.random.default_rng(6).uniform(0.0, 100.0, (10, 2)), ["x", "y"])
    model.predict(query, n_sim=4)
    before = np.asarray(query.values("m/a/prediction"), dtype=float).copy()
    persistence.save_model(model, tmp_path / "model")
    restored = persistence.load_model(tmp_path / "model")
    assert type(restored.likelihoods[0]) is lk.CensoredSimplex
    assert restored.likelihoods[0].max_hidden == 2
    restored.predict(query, n_sim=4)
    np.testing.assert_allclose(np.asarray(query.values("m/a/prediction")),
                               before, rtol=1e-10)


def test_a_nuggets_variance_is_scored_as_noise(trained):
    # the nugget's variance on a row is added to the noise's, part by part
    _, model, _, _ = trained
    y, has_value = model.y[:20], model.has_value[:20]
    samples = tf.constant(np.random.default_rng(7).normal(
        0.0, 1.0, (20, D, 3)), tf.float64)
    lik = model.likelihoods[0]
    noise = lik.parameters["noise"].get_value().numpy()
    extra = np.full([20, D], 0.07)
    got = lik.log_lik(None, None, tf.constant(y), tf.constant(has_value),
                      samples=samples, nugget_variance=tf.constant(extra))
    lik.parameters["noise"].set_value(noise + 0.07)
    try:
        want = lik.log_lik(None, None, tf.constant(y),
                           tf.constant(has_value), samples=samples)
    finally:
        lik.parameters["noise"].set_value(noise)
    assert float(got) == pytest.approx(float(want), rel=1e-12)


def test_a_nugget_trains_predicts_and_saves(tmp_path):
    coords, x = _fractions(50, 8)
    x[:4, 1] = np.nan
    point, model = _model(x, coords, _censored(nugget=0.1,
                                               nugget_range=5.0))
    model.train_full(max_iter=5)
    assert np.isfinite(model.training_log).all()
    query = geoml.data.PointData.from_array(
        np.random.default_rng(9).uniform(0.0, 100.0, (8, 2)), ["x", "y"])
    model.predict(query, n_sim=4)
    before = np.asarray(query.values("m/a/prediction"), dtype=float).copy()
    assert np.isfinite(before).all()
    persistence.save_model(model, tmp_path / "model")
    restored = persistence.load_model(tmp_path / "model")
    assert restored.likelihoods[0]._nugget() is not None
    restored.predict(query, n_sim=4)
    np.testing.assert_allclose(np.asarray(query.values("m/a/prediction")),
                               before, rtol=1e-10)


@pytest.mark.parametrize("method", ["train_full", "train_svi",
                                    "train_by_expert"])
def test_a_step_out_of_memory_names_what_to_make_smaller(method,
                                                         monkeypatch):
    coords, x = _fractions(40, 3)
    _, model = _model(x, coords, _censored(max_hidden=3))

    def exhausted(*args, **kwargs):
        raise tf.errors.ResourceExhaustedError(None, None, "OOM")

    monkeypatch.setattr(model.likelihoods[0], "log_lik", exhausted)
    with pytest.raises(MemoryError) as raised:
        getattr(model, method)(1)
    message = str(raised.value)
    assert "max_hidden (now 3" in message and "on the CPU" in message
    assert {"train_full": "train_svi or train_by_expert",
            "train_svi": "training_batch_size",
            "train_by_expert": "visits (now 1)"}[method] in message
    assert isinstance(raised.value.__cause__,
                      tf.errors.ResourceExhaustedError)
