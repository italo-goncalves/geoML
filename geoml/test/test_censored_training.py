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
"""Training on censored and partly missing measurements: the exact route.

A continuous likelihood whose warping keeps the columns apart scores a row
column by column: a partial row holds what it holds, and a censored entry
scores the probability of its side of the warped limit (the Tobit term)
under the same latent expectation. Checked against a numerical integral,
against the whole-row bound it must reproduce, by additivity over the
columns, in the noise laws' log-CDFs, and through the model: batch
invariance, training that stays finite under every trainer, initialization
without the limits, and a model told nothing that trains as it did.
Design record `docs/censoring-and-em.md`.
"""
import warnings

import numpy as np
import pytest
import scipy.integrate as si
import scipy.stats as st
import tensorflow as tf

import geoml
import geoml.likelihood as lk
import geoml.stats.probability as gp
import geoml.warping as wp


def _t(a):
    return tf.constant(np.asarray(a, dtype=float), tf.float64)


# --------------------------------------------------------------------------- #
# the noise laws' probabilities
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("law", [
    gp.EpsilonInsensitive(_t(0.3), _t(2.0), _t(0.5)),
    gp.Huber(_t(0.3), _t(1.5), _t(1.2))])
def test_the_log_cdf_is_the_cdf_and_stays_finite_in_the_tails(law):
    x = _t(np.linspace(-4.0, 4.0, 81))
    np.testing.assert_allclose(law.log_cdf(x).numpy(),
                               np.log(law.cdf(x).numpy()), atol=1e-12)
    np.testing.assert_allclose(
        np.exp(law.log_survival_function(x).numpy()),
        1.0 - law.cdf(x).numpy(), atol=1e-12)
    far = _t([-400.0, 400.0])
    with tf.GradientTape() as tape:
        tape.watch(far)
        both = law.log_cdf(far) + law.log_survival_function(far)
    assert np.all(np.isfinite(both.numpy()))
    assert np.all(np.isfinite(tape.gradient(both, far).numpy()))


@pytest.mark.parametrize("law", [
    gp.EpsilonInsensitive(_t(0.3), _t(2.0), _t(0.5)),
    gp.Huber(_t(0.3), _t(1.5), _t(1.2)),
    gp.Huber(_t(-1.0), _t(0.2), _t(0.7))])
def test_the_density_integrates_to_one_and_is_the_cdfs_derivative(law):
    """Huber's density left out its scale's Jacobian until 0.11.0, and
    integrated to the scale."""
    def density(x):
        return float(np.exp(law.log_prob(_t(x)).numpy()))
    total = si.quad(density, -np.inf, np.inf, epsabs=1e-12)[0]
    # to the `thr + 1e-6` guard in the normalizer
    np.testing.assert_allclose(total, 1.0, rtol=1e-6)
    x = _t(np.linspace(-3.0, 3.0, 13))
    with tf.GradientTape() as tape:
        tape.watch(x)
        cdf = law.cdf(x)
    np.testing.assert_allclose(tape.gradient(cdf, x).numpy(),
                               np.exp(law.log_prob(x).numpy()), rtol=1e-5)


def test_a_mixture_takes_the_probability_of_its_components():
    mixture = lk.Mixture(wp.Identity(1), n_components=2)
    weights = mixture.parameters["weights"].get_value().numpy()
    loc = _t(np.zeros([1, 1, 1]))
    density = mixture._make_distribution(loc)
    point = _t([[[0.7]]])
    expected = sum(w * np.exp(c._make_distribution(loc).log_cdf(point).numpy())
                   for w, c in zip(weights, mixture.components))
    np.testing.assert_allclose(np.exp(density.log_cdf(point).numpy()),
                               expected, rtol=1e-12)


# --------------------------------------------------------------------------- #
# the term against a numerical integral
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("side", [-1.0, 1.0])
@pytest.mark.parametrize("warping, limit", [
    (lambda: wp.Identity(1), 0.4), (lambda: wp.Log(1), 1.5)])
def test_the_tobit_term_is_the_expected_log_probability(side, warping, limit):
    likelihood = lk.Gaussian(warping())
    noise = float(likelihood.parameters["noise"].get_value().numpy().ravel()[0])
    mu, var = 0.2, 0.3
    got = likelihood.log_lik(
        _t([[mu]]), _t([[var]]), _t([[limit]]), _t([[1.0]]),
        censoring=_t([[side]]), per_column=True).numpy()

    warped = float(likelihood.warping.forward(_t([[limit]]))[0].numpy()[0, 0])
    law = st.norm(scale=np.sqrt(noise))

    def integrand(f):
        tail = law.logcdf(warped - f) if side < 0 else law.logsf(warped - f)
        return st.norm.pdf(f, mu, np.sqrt(var)) * tail
    expected = si.quad(integrand, mu - 12 * np.sqrt(var),
                       mu + 12 * np.sqrt(var), epsabs=1e-13)[0]
    np.testing.assert_allclose(got, expected, rtol=1e-8)


def test_a_decreasing_warping_puts_the_limit_on_the_other_side():
    """`Rotation` of one column may be a sign: below the limit in the
    data is above it in the warped space."""
    flip = wp.Identity(1)
    flip.forward = lambda x: (-x, tf.reduce_sum(tf.zeros_like(x), axis=1))
    likelihood = lk.Gaussian(flip)
    args = (_t([[0.0]]), _t([[0.5]]), _t([[0.3]]), _t([[1.0]]))
    flipped = likelihood.log_lik(*args, censoring=_t([[-1.0]]),
                                 per_column=True).numpy()

    plain = lk.Gaussian(wp.Identity(1))
    plain.parameters["noise"].set_value(
        likelihood.parameters["noise"].get_value().numpy())
    expected = plain.log_lik(_t([[0.0]]), _t([[0.5]]), _t([[-0.3]]),
                             _t([[1.0]]), censoring=_t([[1.0]]),
                             per_column=True).numpy()
    np.testing.assert_allclose(flipped, expected, rtol=1e-12)


# --------------------------------------------------------------------------- #
# column by column, the whole row as before
# --------------------------------------------------------------------------- #
def _vector_likelihood():
    rng = np.random.default_rng(7)
    y = np.exp(rng.standard_normal((30, 3)))
    likelihood = lk.Gaussian(wp.ChainedWarping(
        wp.BoxCox(3), wp.ZScore(3), wp.SinhArcsinh(3)))
    likelihood.initialize(y)
    mu = rng.standard_normal((30, 3)) * 0.5
    var = rng.uniform(0.1, 0.6, (30, 3))
    return likelihood, _t(y), _t(mu), _t(var)


def test_a_complete_row_scores_as_the_whole_row_did():
    likelihood, y, mu, var = _vector_likelihood()
    held = _t(np.ones([30, 3]))
    variables = [p.variable for p in likelihood._all_parameters]
    with tf.GradientTape(persistent=True) as tape:
        whole = likelihood.log_lik(mu, var, y, held)
        columns = likelihood.log_lik(mu, var, y, held, per_column=True)
    np.testing.assert_allclose(columns.numpy(), whole.numpy(), rtol=1e-12)
    # the log-derivative read off a gradient carries the warping's
    # parameters as the row's own log-derivative does
    for a, b in zip(tape.gradient(columns, variables),
                    tape.gradient(whole, variables)):
        if b is None:
            assert a is None or np.all(np.asarray(a) == 0)
        else:
            np.testing.assert_allclose(np.asarray(a), np.asarray(b),
                                       rtol=1e-9, atol=1e-12)


def test_a_partial_row_is_its_columns_marginal():
    """Columns apart, a row's density is the product of its columns', so
    the row with a column left out plus that column alone is the row."""
    likelihood, y, mu, var = _vector_likelihood()
    mask = np.random.default_rng(2).uniform(size=(30, 3)) < 0.6
    part = likelihood.log_lik(mu, var, y, _t(mask), per_column=True)
    rest = likelihood.log_lik(mu, var, y, _t(~mask), per_column=True)
    whole = likelihood.log_lik(mu, var, y, _t(np.ones([30, 3])))
    np.testing.assert_allclose(part.numpy() + rest.numpy(), whole.numpy(),
                               rtol=1e-12)


def test_a_partial_row_is_the_scalar_likelihood_of_what_it_holds():
    rng = np.random.default_rng(4)
    y = np.exp(rng.standard_normal((20, 2)))
    vector = lk.Gaussian(wp.ChainedWarping(wp.Log(2), wp.ZScore(2)))
    vector.initialize(y)
    scalar = lk.Gaussian(wp.ChainedWarping(wp.Log(1), wp.ZScore(1)))
    scalar.initialize(y[:, :1])
    scalar.parameters["noise"].set_value(
        vector.parameters["noise"].get_value().numpy()[:, :1, :])
    mu, var = rng.standard_normal((20, 2)), rng.uniform(0.1, 1.0, (20, 2))
    held = np.c_[np.ones(20), np.zeros(20)]
    np.testing.assert_allclose(
        vector.log_lik(_t(mu), _t(var), _t(y), _t(held),
                       per_column=True).numpy(),
        scalar.log_lik(_t(mu[:, :1]), _t(var[:, :1]), _t(y[:, :1]),
                       _t(held[:, :1])).numpy(), rtol=1e-12)


# --------------------------------------------------------------------------- #
# through the model
# --------------------------------------------------------------------------- #
def _walker(fraction=0.3):
    """Walker Lake's V, every value under its `fraction` quantile reported
    as the quantile: a detection limit (D7)."""
    point, _ = geoml.datasets.walker()
    values = np.asarray(point.variables["V"].measurements.values, dtype=float)
    limit = np.quantile(values, fraction)
    below = values < limit
    point.add_continuous_variable(
        "Vc", np.where(below, limit, values), censoring=-(below * 1.0))
    return point, limit, below


def _model(point, variable="Vc", experts=1, **options):
    geoml.set_seed(1234)
    inducing = geoml.data.inducing.from_kmeans(point, 40, seed=1)
    if experts > 1:
        inducing = geoml.data.inducing.experts(inducing, experts)
    gp_ = geoml.latent.BasicGP(geoml.latent.BasicInput(
        inducing, transform=geoml.transform.Isotropic(30.0)))
    return geoml.models.VGPNetwork(
        point, variable, lk.Gaussian(wp.ChainedWarping(
            wp.BoxCox(1, shift=1.0), wp.ZScore(1))), gp_,
        options=geoml.models.GPOptions(verbose=False, **options))


def test_the_model_scores_a_censored_variable_column_by_column():
    point, limit, below = _walker()
    model = _model(point)
    assert model._per_column == [True]
    np.testing.assert_array_equal(model.censoring[:, 0], -(below * 1.0))
    # the warping started from the whole column, each limit scored on its
    # side: the ZScore's mean is the censored fit's, below the values'
    held = np.asarray(point.variables["Vc"].measurements.values, float)
    box = model.likelihoods[0].warping.warpings[0]
    z = model.likelihoods[0].warping.warpings[1]
    start = box.forward(_t(held[:, None]))[0].numpy().ravel()
    w = np.full(len(held), 1.0 / len(held))
    _, mean, _ = wp._censored_normal(start, w, -(below * 1.0))
    started = z.parameters["mean"].get_value().numpy().ravel()[0]
    np.testing.assert_allclose(started, mean, rtol=1e-6)
    assert started < start[~below].mean()


# --------------------------------------------------------------------------- #
# the warping's start
# --------------------------------------------------------------------------- #
def _censored_box_cox(n=2000, exponent=0.5, fraction=0.5, seed=0):
    """Values Gaussian in the Box-Cox space of `exponent` (shift 1),
    every one under the `fraction` quantile reported as the quantile, and
    the values themselves."""
    z = np.random.default_rng(seed).normal(6.0, 2.0, n)
    base = 1.0 + exponent * z
    x = base[base > 0] ** (1.0 / exponent) - 1.0
    limit = np.quantile(x, fraction)
    below = x < limit
    return (np.where(below, limit, x)[:, None], -(below * 1.0)[:, None],
            x[:, None])


def test_the_box_cox_start_reads_the_limits():
    """Censored at its median, a skewed column's upper half alone puts the
    exponent on its bound at zero; read with its limits, the start lands
    near the one the values themselves give."""
    held, codes, values = _censored_box_cox()

    def start(**censoring):
        box = wp.BoxCox(1, shift=1.0)
        box.initialize(**censoring)
        return box.parameters["exponent"].get_value().numpy()[0]
    told = start(x=held, censoring=codes)
    blind = start(x=held[codes[:, 0] == 0])
    full = start(x=values)
    assert blind == 0.0
    assert abs(told - full) < 0.15


def test_the_zscore_start_reads_the_limits():
    x = np.random.default_rng(1).normal(3.0, 2.0, (4000, 1))
    limit = np.quantile(x, 0.4)
    codes = -1.0 * (x < limit)
    z = wp.ZScore(1)
    z.initialize(np.where(codes < 0, limit, x), censoring=codes)
    np.testing.assert_allclose(z.parameters["mean"].get_value().numpy(),
                               x.mean(), rtol=0.03)
    np.testing.assert_allclose(z.parameters["std"].get_value().numpy(),
                               x.std(), rtol=0.03)


def test_a_start_with_nothing_censored_is_the_old_start():
    held, _, _ = _censored_box_cox(fraction=0.0)
    one, two = wp.BoxCox(1, shift=1.0), wp.BoxCox(1, shift=1.0)
    one.initialize(held)
    wp._initialize_link(two, held, censoring=np.zeros_like(held))
    assert one.parameters["exponent"].get_value().numpy()[0] == \
        two.parameters["exponent"].get_value().numpy()[0]


def test_past_a_mixing_link_the_start_takes_the_uncensored_rows():
    rng = np.random.default_rng(2)
    x = np.exp(rng.multivariate_normal([1.0, 0.0], [[1, 0.5], [0.5, 1]], 300))
    codes = np.zeros_like(x)
    codes[:40, 0] = -1
    chain = wp.ChainedWarping(wp.Log(2), wp.PCA(2), wp.ZScore(2))
    chain.initialize(x, censoring=codes)
    reference = wp.ChainedWarping(wp.Log(2), wp.PCA(2), wp.ZScore(2))
    reference.initialize(x[40:])
    for a, b in zip(chain.warpings[1:], reference.warpings[1:]):
        for name in a.parameters:
            np.testing.assert_allclose(
                a.parameters[name].get_value().numpy(),
                b.parameters[name].get_value().numpy(), atol=1e-10)


def test_a_variable_with_nothing_censored_trains_as_it_did():
    point, _, _ = _walker()
    point.add_continuous_variable(
        "V0", np.asarray(point.variables["V"].measurements.values),
        censoring=np.zeros(point.n_data))
    told = _model(point, "V0")
    told.train_full(3)
    plain = _model(point, "V")
    plain.train_full(3)
    assert told._per_column == [False]
    assert told.training_log == plain.training_log


def test_the_bound_is_a_sum_over_rows_whatever_the_batch():
    point, _, _ = _walker()
    model = _model(point)
    model._refresh(model.options.jitter)
    rows = np.arange(point.n_data)

    def bound(idx):
        return float(model._data_log_lik(
            _t(point.coordinates[idx]), _t(model.y[idx]),
            _t(model.has_value[idx]), model._training_inputs(),
            x_var=_t(point.get_batched_variance(idx)[0]),
            samples=4, censoring=_t(model.censoring[idx])))

    halves = bound(rows[::2]) + bound(rows[1::2])
    np.testing.assert_allclose(halves, bound(rows), rtol=1e-10)


@pytest.mark.parametrize("trainer", ["full", "svi", "expert"])
def test_every_trainer_trains_on_the_limits(trainer):
    point, _, _ = _walker()
    model = _model(point, experts=4 if trainer == "expert" else 1,
                   training_batch_size=100)
    if trainer == "full":
        model.train_full(10)
    elif trainer == "svi":
        model.train_svi(2)
    else:
        model.train_by_expert(1)
    assert len(model.training_log) > 0
    assert np.all(np.isfinite(model.training_log))
    assert all(np.all(np.isfinite(p.get_value().numpy()))
               for p in model._all_parameters)


def test_a_likelihood_that_mixes_its_columns_leaves_the_limits_out():
    rng = np.random.default_rng(3)
    coords = rng.uniform(0.0, 100.0, (40, 2))
    values = np.exp(rng.standard_normal((40, 2)))
    point = geoml.data.PointData.from_array(coords, ["x", "y"])
    codes = np.zeros((40, 2))
    codes[[2, 5], 0] = -1
    point.add_vector_variable("V", ["a", "b"], values, censoring=codes)
    geoml.set_seed(1234)
    gp_ = geoml.latent.BasicGP(geoml.latent.BasicInput(
        geoml.data.inducing.from_kmeans(point, 8, seed=1),
        transform=geoml.transform.Isotropic(30.0)), size=2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = geoml.models.VGPNetwork(
            point, "V", lk.Gaussian(wp.ChainedWarping(
                wp.Log(2), wp.PCA(2))), gp_,
            options=geoml.models.GPOptions(verbose=False))
    assert any("2 censored entries cannot be scored" in str(w.message)
               for w in caught)
    assert model._per_column == [False]
    assert np.all(model.has_value[[2, 5]] == 0)
    assert np.all(model.censoring == 0)
