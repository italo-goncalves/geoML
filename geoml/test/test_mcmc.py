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
"""The samplers of `geoml.stats.mcmc`, each against an exact reference --
SciPy's truncated normal or rejection sampling -- with fixed seeds."""
import numpy as np
import pytest
import scipy.stats as st

import geoml.stats.mcmc as mc


@pytest.mark.parametrize("a, b", [(-1.0, 2.0), (3.0, np.inf), (8.0, 9.0),
                                  (-np.inf, -10.0), (-40.0, -39.5)])
def test_the_truncated_normal_is_scipys_and_keeps_far_tails(a, b):
    rng = np.random.default_rng(1)
    draws = mc.truncated_normal(np.full(4000, 2.0), 3.0, 2.0 + 3.0 * a,
                                2.0 + 3.0 * b, rng)
    assert np.all(np.isfinite(draws))
    assert np.all((draws >= 2.0 + 3.0 * a) & (draws <= 2.0 + 3.0 * b))
    reference = st.truncnorm(a, b, loc=2.0, scale=3.0)
    assert st.kstest(draws, reference.cdf).pvalue > 0.01


def test_the_truncated_normal_replays_from_its_generator():
    one = mc.truncated_normal(0.0, 1.0, -np.inf, np.zeros(5),
                              np.random.default_rng(3))
    two = mc.truncated_normal(0.0, 1.0, -np.inf, np.zeros(5),
                              np.random.default_rng(3))
    np.testing.assert_array_equal(one, two)


def _rejection(log_density, low, high, bound, n, rng):
    out = []
    while len(out) < n:
        x = rng.uniform(low, high, n)
        keep = np.log(rng.uniform(size=n)) < log_density(x) - bound
        out.extend(x[keep].tolist())
    return np.array(out[:n])


def test_the_grid_sampler_draws_a_skewed_density():
    def log_f(x):
        return 1.5 * np.log(x) - 2.0 * x
    rng = np.random.default_rng(5)
    n = 5000
    draws = mc.grid_sample(log_f, np.full(n, 0.05), np.full(n, 4.0), rng)
    assert np.all((draws >= 0.05) & (draws <= 4.0))
    bound = log_f(0.75)            # the mode
    reference = _rejection(log_f, 0.05, 4.0, bound, n,
                           np.random.default_rng(6))
    assert st.ks_2samp(draws, reference).pvalue > 0.01


def test_the_grid_sampler_takes_a_different_interval_per_row():
    rng = np.random.default_rng(2)
    lower = np.repeat([0.0, 10.0], 2000)
    draws = mc.grid_sample(lambda x: np.zeros_like(x), lower, lower + 1.0, rng)
    assert np.all((draws >= lower) & (draws <= lower + 1.0))
    assert st.kstest(draws[:2000], "uniform").pvalue > 0.01


# a correlated pair, the first column bounded above by zero
_COV = np.array([[1.0, 0.8], [0.8, 2.0]])
_MEAN = np.array([0.5, -1.0])


def _box_reference(n, rng):
    out = rng.multivariate_normal(_MEAN, _COV, 4 * n)
    return out[out[:, 0] < 0.0][:n]


def _box(n):
    lower = np.full((n, 2), -np.inf)
    upper = np.c_[np.zeros(n), np.full(n, np.inf)]
    return lower, upper


def test_gibbs_leaves_the_bounded_normal_invariant():
    n = 4000
    rng = np.random.default_rng(7)
    lower, upper = _box(n)
    x = np.c_[np.full(n, -0.5), np.zeros(n)]
    x = mc.gaussian_gibbs(x, np.tile(_MEAN, (n, 1)), np.linalg.inv(_COV),
                          lower, upper, np.ones((n, 2), bool), rng, sweeps=40)
    assert np.all(x[:, 0] <= 0.0)
    reference = _box_reference(n, np.random.default_rng(8))
    for j in range(2):
        assert st.ks_2samp(x[:, j], reference[:, j]).pvalue > 0.01
    np.testing.assert_allclose(np.corrcoef(x.T)[0, 1],
                               np.corrcoef(reference.T)[0, 1], atol=0.05)


def test_gibbs_holds_what_is_not_hidden():
    n = 50
    rng = np.random.default_rng(9)
    lower, upper = _box(n)
    x = np.c_[np.full(n, -0.5), np.arange(n, dtype=float)]
    hidden = np.c_[np.ones(n, bool), np.zeros(n, bool)]
    out = mc.gaussian_gibbs(x, np.tile(_MEAN, (n, 1)), np.linalg.inv(_COV),
                            lower, upper, hidden, rng, sweeps=3)
    np.testing.assert_array_equal(out[:, 1], x[:, 1])
    assert np.all(out[:, 0] <= 0.0)


def test_metropolis_within_gibbs_reaches_the_bounded_normal():
    n = 4000
    precision = np.linalg.inv(_COV)

    def log_density(x):
        c = x - _MEAN
        return -0.5 * np.einsum("ni,ij,nj->n", c, precision, c)

    rng = np.random.default_rng(11)
    lower, upper = _box(n)
    x = np.c_[np.full(n, -0.5), np.zeros(n)]
    step = None
    for _ in range(30):
        x, step, rate = mc.metropolis_within_gibbs(
            x, log_density, lower, upper, np.ones((n, 2), bool), rng,
            step=step, sweeps=5)
    assert np.all(x[:, 0] <= 0.0)
    np.testing.assert_allclose(rate, 0.44, atol=0.06)
    reference = _box_reference(n, np.random.default_rng(12))
    for j in range(2):
        assert st.ks_2samp(x[:, j], reference[:, j]).pvalue > 0.01


def test_metropolis_within_gibbs_replays_from_its_generator():
    def log_density(x):
        return -0.5 * np.sum(x ** 2, axis=1)
    lower, upper = np.full((10, 2), -1.0), np.full((10, 2), 1.0)
    runs = [mc.metropolis_within_gibbs(
        np.zeros((10, 2)), log_density, lower, upper,
        np.ones((10, 2), bool), np.random.default_rng(4), sweeps=3)[0]
        for _ in range(2)]
    np.testing.assert_array_equal(*runs)
