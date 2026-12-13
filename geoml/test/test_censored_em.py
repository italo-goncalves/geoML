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
"""Stochastic EM's E-step and its bare driver.

A continuous likelihood completes a row at the point of its chain before
the first mixing link (`geoml.stats.completion`): a censored entry is drawn
below its warped limit, a missing one over the whole line, given a draw of
the latent. Checked against the exact conditionals -- a truncated normal
through an affine rest, a rejection sample under Laplace noise, a Gaussian
conditional through a PCA -- and through the driver: which likelihoods it
takes, the E-step seeded and batch-invariant, and the data's own rows put
back however the loop ends. Design record `docs/censoring-and-em.md`.
"""
import numpy as np
import pytest
import scipy.stats as st
import tensorflow as tf

import geoml
import geoml.likelihood as lk
import geoml.warping as wp


def _rejection(log_density, low, high, bound, n, rng):
    out = []
    while len(out) < n:
        x = rng.uniform(low, high, 4 * n)
        keep = np.log(rng.uniform(size=4 * n)) < log_density(x) - bound
        out.extend(x[keep].tolist())
    return np.array(out[:n])


# --------------------------------------------------------------------------- #
# the conditionals
# --------------------------------------------------------------------------- #
def test_a_censored_entry_is_drawn_from_its_truncated_normal():
    """Gaussian noise through an affine rest: exact Gibbs, a truncated
    normal at the completion point, mapped back through the prefix."""
    n = 4000
    likelihood = lk.Gaussian(wp.ChainedWarping(wp.Log(1), wp.ZScore(1)))
    likelihood.initialize(np.exp(np.random.default_rng(0).normal(
        1.0, 0.5, (200, 1))))
    noise = float(likelihood.parameters["noise"].get_value().numpy().ravel()[0])
    zscore = likelihood.warping.warpings[1]
    mean = float(zscore.parameters["mean"].get_value().numpy().ravel()[0])
    sd = float(zscore.parameters["std"].get_value().numpy().ravel()[0])

    limit, f = 2.0, 0.3
    state = likelihood.em_start(np.full((n, 1), limit), np.ones((n, 1)),
                                -np.ones((n, 1)))
    y = likelihood.em_complete(state, np.full((n, 1), f),
                               np.random.default_rng(1))
    assert np.all(y < limit)
    # u = log(y), z = (u - mean) / sd ~ N(f, noise): u ~ N(mean + sd f, sd^2
    # noise) below log(limit)
    loc, scale = mean + sd * f, sd * np.sqrt(noise)
    reference = st.truncnorm(-np.inf, (np.log(limit) - loc) / scale,
                             loc=loc, scale=scale)
    assert st.kstest(np.log(y[:, 0]), reference.cdf).pvalue > 0.01


def test_a_censored_entry_under_laplace_noise_is_drawn_by_metropolis():
    n = 3000
    likelihood = lk.Laplace(wp.Identity(1))
    scale = float(likelihood.parameters["scale"].get_value().numpy().ravel()[0])
    limit, f = 0.2, 0.5
    state = likelihood.em_start(np.full((n, 1), limit), np.ones((n, 1)),
                                -np.ones((n, 1)))
    rng = np.random.default_rng(2)
    for _ in range(40):
        y = likelihood.em_complete(state, np.full((n, 1), f), rng, sweeps=3)
    assert np.all(y <= limit)
    np.testing.assert_allclose(state.rate[0], 0.44, atol=0.1)

    def log_density(x):
        return -np.abs(x - f) / scale
    reference = _rejection(log_density, limit - 40 * scale, limit,
                           log_density(limit), n, np.random.default_rng(3))
    assert st.ks_2samp(y[:, 0], reference).pvalue > 0.01


def test_a_missing_component_is_drawn_from_its_gaussian_conditional():
    """Through a PCA (affine, mixing) a missing column of a Gaussian row is
    the joint normal's conditional given the column held."""
    n = 4000
    rng = np.random.default_rng(4)
    data = rng.multivariate_normal([0.0, 1.0], [[1.0, 0.6], [0.6, 2.0]], 300)
    likelihood = lk.Gaussian(wp.PCA(2))
    likelihood.initialize(data)
    noise = np.broadcast_to(
        likelihood.parameters["noise"].get_value().numpy().ravel(), 2)
    # the PCA's affine map, read off its forward
    probe = likelihood.warping.forward(
        tf.constant(np.vstack([np.zeros(2), np.eye(2)]), tf.float64))[0]
    probe = probe.numpy()
    w = probe[1:] - probe[0]
    m = -np.linalg.solve(w.T, probe[0])

    f = np.array([0.4, -0.2])
    y = np.c_[np.full(n, 0.5), np.ones(n)]
    held = np.c_[np.ones(n), np.zeros(n)]
    state = likelihood.em_start(y, held, np.zeros((n, 2)))
    out = likelihood.em_complete(state, np.tile(f, (n, 1)), rng)
    np.testing.assert_array_equal(out[:, 0], 0.5)

    # z = (y - m) w ~ N(f, diag(noise)), so y ~ N(m + f w^-1, cov)
    w_inv = np.linalg.inv(w)
    mean = m + f @ w_inv
    cov = w_inv.T @ np.diag(noise) @ w_inv
    cond_mean = mean[1] + cov[1, 0] / cov[0, 0] * (0.5 - mean[0])
    cond_sd = np.sqrt(cov[1, 1] - cov[1, 0] ** 2 / cov[0, 0])
    assert st.kstest(out[:, 1], st.norm(cond_mean, cond_sd).cdf).pvalue > 0.01


def test_a_missing_component_behind_a_narrowing_pca_is_the_ppca_conditional():
    """A PCA from three columns to two drops a direction; the completion
    gives it the spread the data left there (probabilistic PCA's), so a
    missing column is the conditional of that joint normal."""
    n = 4000
    rng = np.random.default_rng(4)
    cov = np.array([[1.0, 0.6, 0.2], [0.6, 2.0, 0.5], [0.2, 0.5, 0.8]])
    data = rng.multivariate_normal([0.0, 1.0, -1.0], cov, 500)
    likelihood = lk.Gaussian(wp.PCA(3, 2))
    likelihood.initialize(data)
    pca = likelihood.warping
    noise = np.broadcast_to(
        likelihood.parameters["noise"].get_value().numpy().ravel(), 2)
    mean = np.asarray(pca.mean).ravel()
    axes = np.asarray(pca.eigvecs) * np.sqrt(np.asarray(pca.eigvals))
    u = pca.dropped_directions()[0]
    residual = float(pca.residual_variance()[0])

    f = np.array([0.4, -0.2])
    y = np.c_[np.full(n, 0.5), np.zeros(n), np.full(n, -0.7)]
    held = np.c_[np.ones(n), np.zeros(n), np.ones(n)]
    assert likelihood.completion_coordinates() \
        == "the measurements as they are"
    state = likelihood.em_start(y, held, np.zeros((n, 3)))
    out = likelihood.em_complete(state, np.tile(f, (n, 1)), rng)
    np.testing.assert_array_equal(out[:, [0, 2]], y[:, [0, 2]])

    # y = mean + axes z + u r, z ~ N(f, noise), r ~ N(0, residual)
    m = mean + axes @ f
    c = axes @ np.diag(noise) @ axes.T + residual * np.outer(u, u)
    h, k = [0, 2], 1
    gain = np.linalg.solve(c[np.ix_(h, h)], c[h, k])
    cond_mean = m[k] + gain @ (y[0, h] - m[h])
    cond_sd = np.sqrt(c[k, k] - gain @ c[h, k])
    assert st.kstest(out[:, k], st.norm(cond_mean, cond_sd).cdf).pvalue \
        > 0.01


def test_a_narrowing_link_that_says_nothing_of_what_it_drops_is_refused():
    from geoml.stats.completion import Discarded

    class Narrowing(wp.Identity):
        def __init__(self):
            super().__init__(3)
            self._size_out = 2

    with pytest.raises(TypeError, match="does not"):
        Discarded([Narrowing()])


# --------------------------------------------------------------------------- #
# through the model
# --------------------------------------------------------------------------- #
def _walker(fraction=0.3):
    point, _ = geoml.datasets.walker()
    values = np.asarray(point.variables["V"].measurements.values, float)
    limit = np.quantile(values, fraction)
    below = values < limit
    point.add_continuous_variable(
        "Vc", np.where(below, limit, values), censoring=-(below * 1.0))
    return point, limit, below


def _model(point, variable="Vc", likelihood=None, **options):
    geoml.set_seed(1234)
    gp = geoml.latent.BasicGP(geoml.latent.BasicInput(
        geoml.data.inducing.from_kmeans(point, 30, seed=1),
        transform=geoml.transform.Isotropic(30.0)),
        size=point.variables[variable].length)
    if likelihood is None:
        likelihood = lk.Gaussian(wp.ChainedWarping(
            wp.BoxCox(1, shift=1.0), wp.ZScore(1)))
    return geoml.models.VGPNetwork(
        point, variable, likelihood, gp,
        options=geoml.models.GPOptions(verbose=False, **options))


def test_the_exact_route_is_left_alone_unless_forced():
    point, _, _ = _walker()
    model = _model(point)
    assert model.likelihoods[0].em_exact()
    with pytest.raises(ValueError, match="already scores its censored"):
        model._stochastic_em(1, 1)
    model._stochastic_em(1, 2, force=True)
    assert np.all(np.isfinite(model.training_log))


def test_a_mixing_chain_is_completed_and_its_rows_trained():
    rng = np.random.default_rng(3)
    coords = rng.uniform(0.0, 100.0, (60, 2))
    values = np.exp(rng.standard_normal((60, 2)))
    values[[3, 8, 15], 1] = np.nan
    point = geoml.data.PointData.from_array(coords, ["x", "y"])
    point.add_vector_variable("V", ["a", "b"], values)
    model = _model(point, "V", lk.Gaussian(wp.ChainedWarping(
        wp.Log(2), wp.PCA(2))))
    assert not model.likelihoods[0].em_exact()
    before = model.has_value.copy()
    seen = []
    model._stochastic_em(
        2, 3, callback=lambda c, m: seen.append(
            (m.has_value.copy(), m.y.copy())))
    # completed rows are trained whole, and the data's own rows come back
    assert np.all(seen[0][0][[3, 8, 15]] == 1.0)
    assert np.all(seen[0][1][[3, 8, 15], 1] > 0)
    np.testing.assert_array_equal(model.has_value, before)
    assert np.all(np.isfinite(model.training_log))


def test_the_completions_stay_on_their_side_of_the_limit():
    point, limit, below = _walker()
    model = _model(point)
    seen = []
    model._stochastic_em(2, 2, force=True,
                         callback=lambda c, m: seen.append(m.y[:, 0].copy()))
    values = np.asarray(point.variables["Vc"].measurements.values, float)
    for y in seen:
        assert np.all(y[below] <= limit)
        np.testing.assert_array_equal(y[~below], values[~below])
    assert not np.array_equal(seen[0][below], seen[1][below])
    np.testing.assert_array_equal(model.y[:, 0], values)
    np.testing.assert_array_equal(model.censoring[:, 0], -(below * 1.0))


def test_the_e_step_replays_and_does_not_depend_on_its_batches():
    point, _, below = _walker()
    runs = []
    for batch in (470, 37):
        model = _model(point, training_batch_size=batch)
        rows = np.flatnonzero(below)
        means, variances = model._row_moments(rows)
        seen = []
        model._stochastic_em(1, 0, force=True,
                             callback=lambda c, m: seen.append(m.y.copy()))
        runs.append((means[0], variances[0], seen[0]))
    np.testing.assert_allclose(runs[0][0], runs[1][0], rtol=1e-10)
    np.testing.assert_allclose(runs[0][1], runs[1][1], rtol=1e-10)
    np.testing.assert_allclose(runs[0][2], runs[1][2], rtol=1e-10)


def test_copies_ride_as_rows_weighted_to_count_once():
    point, _, below = _walker()
    model = _model(point)
    n = point.n_data
    seen = []
    model._stochastic_em(
        1, 2, n_imp=3, force=True,
        callback=lambda c, m: seen.append((m.has_value.copy(), m.data.n_data,
                                           float(m.total_data.numpy()))))
    has_value, rows, total = seen[0]
    assert rows == n + 2 * below.sum()
    np.testing.assert_allclose(total, n)
    np.testing.assert_allclose(has_value[np.flatnonzero(below)], 1.0 / 3)
    assert model.data is point
    np.testing.assert_allclose(float(model.total_data.numpy()), n)


# --------------------------------------------------------------------------- #
# train_sem
# --------------------------------------------------------------------------- #
def _mixing():
    rng = np.random.default_rng(3)
    coords = rng.uniform(0.0, 100.0, (60, 2))
    values = np.exp(rng.standard_normal((60, 2)))
    values[[3, 8, 15], 1] = np.nan
    point = geoml.data.PointData.from_array(coords, ["x", "y"])
    point.add_vector_variable("V", ["a", "b"], values)
    return _model(point, "V", lk.Gaussian(wp.ChainedWarping(
        wp.Log(2), wp.PCA(2))))


def test_calls_in_chunks_take_the_steps_of_one_call():
    whole, split = _mixing(), _mixing()
    whole.train_sem(4, 3)
    split.train_sem(2, 3)
    split.train_sem(2, 3)
    np.testing.assert_array_equal(whole.training_log, split.training_log)
    assert whole.sem_cycles == split.sem_cycles == [0, 3, 6, 9]


def test_new_data_start_the_chains_afresh():
    model = _mixing()
    model.train_sem(1, 2)
    assert model._sem.cycle == 1
    model._set_data(model.data)
    assert model._sem is None


def test_a_cancel_leaves_a_trainable_model_with_its_own_rows():
    model = _mixing()
    y, has_value = model.y.copy(), model.has_value.copy()

    class Stop(Exception):
        pass

    def cancel(event):
        if event.task == "sem" and event.done == 2:
            raise Stop

    with pytest.raises(Stop), geoml.progress(cancel):
        model.train_sem(5, 2)
    assert len(model.sem_cycles) == 2
    np.testing.assert_array_equal(model.y, y)
    np.testing.assert_array_equal(model.has_value, has_value)
    assert model._sem is None
    model.train_full(2)
    assert np.isfinite(model.training_log).all()


def test_the_parameters_are_averaged_and_the_chain_goes_on_from_the_last():
    model = _mixing()
    kept = []
    model.train_sem(3, 2, average=2,
                    callback=lambda c, m: kept.append(m._parameter_values()))
    for got, a, b in zip(model._parameter_values(), kept[-2], kept[-1]):
        np.testing.assert_allclose(got, (a + b) / 2, rtol=1e-12, atol=1e-14)
    # a later call starts from the last cycle's parameters, as one call would
    other = _mixing()
    other.train_sem(4, 2, average=2)
    model.train_sem(1, 2, average=2)
    np.testing.assert_array_equal(model.training_log, other.training_log)


@pytest.mark.parametrize("method", ["svi", "expert"])
def test_every_trainer_takes_the_m_step(method):
    model = _mixing()
    model.train_sem(2, 1, method=method, reset_optimizer=True)
    assert len(model.sem_cycles) == 2
    assert np.isfinite(model.training_log).all()


def test_copies_are_refused_to_training_by_expert():
    with pytest.raises(ValueError, match="n_imp=1"):
        _mixing().train_sem(1, 1, method="expert", n_imp=2)
