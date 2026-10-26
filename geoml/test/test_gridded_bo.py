"""The Bayesian optimization `GriddedVGP` searches its hyperparameters with,
ported from the research prototype with its tests: the surrogate against a
dense solve, its gradients and the acquisition's against finite
differences, the warp, BO beating random search on noisy functions in two
and five dimensions, and the guard choosing the better re-evaluated point.
"""
import numpy as np
import pytest
from scipy.optimize import minimize

import geoml.gridded.bo as bo

SEED = 20261013


def _surrogate():
    rng = np.random.default_rng(SEED)
    u = rng.random((12, 3))
    z = np.sin(3 * u[:, 0]) + u[:, 1] ** 2 - u[:, 2]
    return bo.Surrogate(u, (z - z.mean()) / z.std(), np.full(12, 1e-4),
                        np.array([0.4, 0.7, 1.2]), 1.3, 1e-3)


def test_the_surrogate_is_the_dense_posterior():
    s = _surrogate()
    q = np.random.default_rng(1).random((5, 3))
    k = bo.matern52(s.u, s.u, s.lengths, s.signal) \
        + np.eye(12) * (1e-4 + 1e-3 + 1e-10)
    ks = bo.matern52(q, s.u, s.lengths, s.signal)
    one = np.ones(12)
    m = one @ np.linalg.solve(k, s.z) / (one @ np.linalg.solve(k, one))
    mu = m + ks @ np.linalg.solve(k, s.z - m)
    var = s.signal - np.einsum("ij,ji->i", ks, np.linalg.solve(k, ks.T))
    mu2, var2 = s.predict(q)
    np.testing.assert_allclose(mu2, mu, atol=1e-9)
    np.testing.assert_allclose(var2, var, atol=1e-9)


def test_the_gradients_are_finite_differences():
    s, u, e = _surrogate(), np.array([0.3, 0.6, 0.2]), 1e-6
    _, _, g_mu, g_var = s.predict_gradient(u)
    _, g_ei = bo._expected_improvement(u, s, 0.5)
    for j in range(3):
        d = np.zeros(3)
        d[j] = e
        mp, vp = s.predict(u + d)
        mm, vm = s.predict(u - d)
        assert abs(g_mu[j] - (mp[0] - mm[0]) / (2 * e)) < 1e-5
        assert abs(g_var[j] - (vp[0] - vm[0]) / (2 * e)) < 1e-5
        fd = (bo._expected_improvement(u + d, s, 0.5)[0]
              - bo._expected_improvement(u - d, s, 0.5)[0]) / (2 * e)
        assert abs(g_ei[j] - fd) < 1e-5


def test_the_surrogates_likelihood_gradient_is_finite_differences():
    rng = np.random.default_rng(3)
    u, z = rng.random((15, 3)), rng.standard_normal(15)
    noise = rng.random(15) * 0.05
    d2 = bo._squared_differences(u)
    p = np.array([-0.5, -1.0, 0.3, 0.2, -4.0])
    _, g = bo._negative_log_likelihood(p, d2, z, noise, 3)
    for j in range(5):
        d = np.zeros(5)
        d[j] = 1e-6
        fd = (bo._negative_log_likelihood(p + d, d2, z, noise, 3)[0]
              - bo._negative_log_likelihood(p - d, d2, z, noise, 3)[0]) / 2e-6
        assert abs(g[j] - fd) < 1e-4


def test_the_warp_keeps_the_order_and_shrinks_far_noise():
    f = np.array([-3000.0, -50.0, -5.0, 0.0, -1.0])
    _, noise, w = bo.warp(f, np.full(5, 1.0))
    assert np.all(np.diff(w[np.argsort(f)]) > 0)
    assert 0 < noise[0] < noise[3]


def test_a_search_whose_every_evaluation_fails_says_so():
    with pytest.raises(RuntimeError, match="every one of the 6"):
        bo.maximize(lambda x, independent: (-np.inf, 0.0), np.array([0.5]),
                    np.array([[0.0, 1.0]]), 6, np.random.default_rng(0))


def _noisy2(x, rng, sd=0.05):
    return -((x[0] - 0.3) ** 2 + 2 * (x[1] + 0.2) ** 2) \
        + sd * rng.standard_normal()


def _noisy5(x, rng, sd=0.05):
    return -np.sum((x - np.array([0.2, -0.3, 0.5, 0.0, -0.6])) ** 2
                   * np.array([1, 2, 1, 3, 1.0])) \
        + 0.3 * np.sum(np.cos(6 * x)) / 5 + sd * rng.standard_normal()


def _regrets(fn, n_dim, budget, best_value, repeats=3):
    bounds = np.tile([-1.0, 1.0], (n_dim, 1))
    ours, random = [], []
    for rep in range(repeats):
        noise = np.random.default_rng(SEED + rep)
        search = bo.bayes_opt(lambda x: (fn(x, noise), 0.05), np.zeros(n_dim),
                              bounds, budget, np.random.default_rng(rep))
        i, _ = bo.best_point(search, bounds, np.random.default_rng(rep))
        truth = lambda x: fn(x, np.random.default_rng(0), 0.0)
        ours.append(best_value - truth(search.x[i]))
        xr = np.random.default_rng(100 + rep).uniform(-1, 1, (budget, n_dim))
        random.append(best_value - max(truth(x) for x in xr))
    return np.mean(ours), np.mean(random)


def test_bo_beats_random_search_in_two_dimensions():
    ours, random = _regrets(_noisy2, 2, 30, 0.0)
    assert ours < 0.02 and ours < random


def test_bo_beats_random_search_in_five_dimensions():
    def truth(x):
        return -_noisy5(x, np.random.default_rng(0), 0.0)
    best = -min(minimize(truth, np.random.default_rng(k).uniform(-1, 1, 5),
                         bounds=[(-1, 1)] * 5).fun for k in range(10))
    ours, random = _regrets(_noisy5, 5, 60, best)
    assert ours < 0.15 and ours < random


def test_the_guard_reports_and_ranks_by_the_second_values():
    # the first key flatters x > 0.5 by a constant, the second tells the
    # truth: what comes back is the best of the truthful values among the
    # re-evaluated points, and its own truthful value
    calls = []

    def function(x, independent):
        if independent:
            calls.append(x[0])
        bonus = 0.0 if independent or x[0] <= 0.5 else 0.5
        return -(x[0] - 0.4) ** 2 + bonus, 0.01

    choice = bo.maximize(function, np.array([0.0]), np.array([[0.0, 1.0]]),
                         20, np.random.default_rng(0), guard=5)
    assert 0.0 in calls and len(calls) <= 6
    assert np.isclose(choice.value, -(choice.x[0] - 0.4) ** 2)
    assert choice.value == max(-(x - 0.4) ** 2 for x in calls)


def test_the_cooperative_search_climbs_block_by_block():
    centre = np.array([0.3, -0.2, 0.5, 0.8, -0.6, 0.1])
    seen = []

    def function(x, independent):
        return -float(np.sum((x - centre) ** 2)), 0.0

    choice = bo.maximize_cooperative(
        function, np.zeros(6), np.tile([[-1.0, 1.0]], (6, 1)),
        [[0, 1, 2], [3, 4, 5]], 80, np.random.default_rng(SEED), guard=0,
        callback=lambda n, v: seen.append(n))
    assert np.max(np.abs(choice.x - centre)) < 0.1
    # counted across the blocks and rounds, the budget shared out
    assert seen == list(range(1, 81))
