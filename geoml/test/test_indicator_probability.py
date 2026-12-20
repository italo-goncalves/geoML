"""What `CategoricalGaussianIndicator` reports as a category's probability.

A category holds a location where its own latent value is positive and every
other category's is negative. Both are probabilities of a sign under the
latent marginals, so a density has no place in the formula: before 0.10.0 the
negative side was one, which left a `log(sd)` in the winner's score.
"""
import numpy as np
import pytest
import tensorflow as tf
from scipy.special import log_ndtr, softmax

import geoml.likelihood as lk


def _predicted(mu, sd, **kwargs):
    mu = tf.constant(mu, tf.float64)
    var = tf.constant(np.asarray(sd) ** 2, tf.float64)
    sims = tf.zeros(mu.shape + [5], tf.float64)
    return lk.CategoricalGaussianIndicator(
        mu.shape[1], **kwargs).predict(mu, var, sims, var)


def test_the_probability_is_of_a_sign_in_every_column():
    """Each category's positive column and the others' negative ones, against
    the same expression written with SciPy's normal CDF."""
    mu = np.array([[1.0, -0.5, 0.2], [-1.0, -2.0, -0.1], [0.3, 0.4, -3.0]])
    sd = np.array([[0.5, 1.0, 0.8], [0.3, 0.9, 1.0], [1.0, 0.2, 0.6]])
    tol = 1e-3

    negative = log_ndtr((-tol - mu) / sd)
    positive = log_ndtr((mu - tol) / sd)
    reference = softmax(negative.sum(axis=1, keepdims=True) - negative
                        + positive, axis=1)

    np.testing.assert_allclose(_predicted(mu, sd)["probability"], reference)


def test_the_more_uncertain_category_gets_no_credit_for_it():
    """Category 0 stands further above zero in its own units than category 1,
    and category 1 has twice its standard deviation. The density's `log(sd)`
    handed the location to category 1."""
    out = _predicted([[0.05, -0.1]], [[0.5, 1.0]])
    assert np.argmax(out["probability"], axis=1)[0] == 0
    assert float(out["indicators"][0, 0]) > 0.0


@pytest.mark.parametrize("sd", [0.2, 1.0])
def test_a_clear_call_reads_as_one(sd):
    """Both columns several standard deviations the right way: the density's
    term cancelled the evidence of the column saying no."""
    out = _predicted([[3 * sd, -3 * sd]], [[sd, sd]])
    assert float(out["probability"][0, 0]) > 0.9999


# --------------------------------------------------------------------------- #
# the hierarchical indicator: the lowest category takes what no later one
# claims
# --------------------------------------------------------------------------- #
def _hierarchical_rows(seed=20261219, n=12, k=4):
    rng = np.random.default_rng(seed)
    mu = rng.normal(0.0, 1.5, size=(n, k))
    sd = rng.uniform(0.3, 1.5, size=(n, k))
    # the points the gap was measured at, the last all three well below zero
    mu[:3, :3] = [[0.0, 0.0, 0.0], [1.0, -1.0, 0.5], [-2.0, -1.0, -1.5]]
    return mu, sd


def _hierarchical_predicted(mu, sd, sims):
    var = np.asarray(sd) ** 2
    return lk.HierarchicalGaussianIndicator(mu.shape[1]).predict(
        tf.constant(mu), tf.constant(var), tf.constant(sims),
        tf.constant(var))


def test_every_hierarchical_realization_holds_one_category():
    """Each realization puts exactly one category at every location: where
    every later draw is negative, the lowest category, whatever its own
    draw -- which the rule used to leave to none."""
    rng = np.random.default_rng(5)
    draws = rng.normal(-0.5, 1.0, size=(2000, 4, 3))
    fields = lk.HierarchicalGaussianIndicator(4)._category_draws(
        tf.constant(draws)).numpy()
    assert ((fields > 0).sum(axis=1) == 1).all()
    winner = fields.argmax(axis=1)
    later = draws[:, 1:, :]
    lowest = (later < 0).all(axis=1)
    assert (winner[lowest] == 0).all()
    assert (winner[~lowest] > 0).all()


def test_the_hierarchical_probabilities_are_the_rules_own():
    """P(k) = P(z_k > 0) * prod_{j > k} P(z_j < 0) for every category but
    the lowest, which takes P(every later z < 0): the K terms add up to one."""
    mu, sd = _hierarchical_rows()
    out = _hierarchical_predicted(mu, sd, np.zeros(mu.shape + (3,)))
    prob = np.asarray(out["probability"])
    positive = np.exp(log_ndtr(mu / sd))
    negative = np.exp(log_ndtr(-mu / sd))
    expected = np.empty_like(mu)
    for k in range(mu.shape[1]):
        later = np.prod(negative[:, k + 1:], axis=1)
        expected[:, k] = later if k == 0 else positive[:, k] * later
    np.testing.assert_allclose(prob.sum(axis=1), 1.0, atol=1e-12)
    # the latent sd carries the likelihood's jitter of 1e-6 in variance
    np.testing.assert_allclose(prob, expected, atol=1e-6)


def test_the_hierarchical_probabilities_are_the_realizations_shares():
    """The reported probability is the share of the realizations each
    category holds, to Monte Carlo error. Before, a softmax over a product
    that took the categories as independent reported 0.957 for a category
    its realizations held 0.822 of the time."""
    mu, sd = _hierarchical_rows()
    n_sim = 40_000
    sims = mu[:, :, None] + sd[:, :, None] * np.random.default_rng(
        7).standard_normal(mu.shape + (n_sim,))
    out = _hierarchical_predicted(mu, sd, sims)
    prob = np.asarray(out["probability"])
    fields = lk.HierarchicalGaussianIndicator(mu.shape[1])._category_draws(
        tf.constant(sims)).numpy()
    shares = np.stack([(fields.argmax(axis=1) == k).mean(axis=1)
                       for k in range(mu.shape[1])], axis=1)
    error = np.sqrt(prob * (1 - prob) / n_sim) + 1e-9
    assert (np.abs(shares - prob) < 4.5 * error).all()


def test_a_mesh_sets_priority_rule_is_the_likelihoods():
    """The mesh set's numpy twin reads the draws the same way, the gap
    included, so a priority set's bodies cover the ground."""
    from geoml.data.meshsets import _category_fields
    draws = np.random.default_rng(11).normal(-0.5, 1.0, size=(500, 4))
    fields = _category_fields(draws, "priority")
    assert ((fields > 0).sum(axis=1) == 1).all()
    np.testing.assert_allclose(
        fields, lk.HierarchicalGaussianIndicator(4)._category_draws(
            tf.constant(draws[:, :, None])).numpy()[:, :, 0])
