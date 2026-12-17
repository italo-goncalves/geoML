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

"""The random features the realizations are drawn through
(`latent.network._lattice_frequencies`, `_feature_values`)."""
import numpy as np
import pytest
import tensorflow as tf

import geoml
import geoml.latent.network as _net


def _basis(kernel, d, pairs=512, seed=(3, 1)):
    rates, weights, constant = _net._kernel_components(kernel)
    seeds = [_net._node_seed(list(seed), "test/%s" % part)
             for part in ("strata", "lattice", "directions")]
    frequencies, amplitudes = _net._lattice_frequencies(
        rates, weights, d, pairs, seeds)
    return frequencies, amplitudes, tf.convert_to_tensor(constant,
                                                         tf.float64)


def _covariance_error(kernel, d, basis, lags):
    """The features' covariance at `lags` along random directions against
    the kernel's: the largest absolute error over the lags."""
    rng = np.random.default_rng(0)
    x = rng.uniform(-3, 3, [200, d])
    u = rng.normal(size=[200, d])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    worst = 0.0
    for lag in lags:
        y = x + lag * u
        fx = _net._feature_values(tf.constant(x), *basis).numpy()
        fy = _net._feature_values(tf.constant(y), *basis).numpy()
        got = np.sum(fx * fy, axis=1)
        want = kernel.kernelize(tf.constant(np.full(200, lag))).numpy()
        worst = max(worst, np.abs(got - want).max())
    return worst


@pytest.mark.parametrize("kernel", ["Gaussian", "Matern52", "Matern32",
                                    "Exponential", "RationalQuadratic"])
def test_the_importance_weights_sum_to_the_sill(kernel):
    kernel = getattr(geoml.kernels, kernel)()
    _, weights, constant = _net._kernel_components(kernel)
    _, amplitudes, _ = _basis(kernel, 2)
    np.testing.assert_allclose(np.sum(amplitudes) + float(constant), 1.0,
                               rtol=1e-10)
    np.testing.assert_allclose(np.sum(amplitudes), np.sum(weights),
                               rtol=1e-10)
    assert np.all(np.asarray(amplitudes) > 0)


@pytest.mark.parametrize("d, tolerance", [(1, 0.005), (2, 0.01), (3, 0.02),
                                          (5, 0.08)])
@pytest.mark.parametrize("kernel", ["Gaussian", "Matern52", "Exponential"])
def test_the_features_reproduce_the_kernel_at_short_lags(kernel, d,
                                                         tolerance):
    kernel = getattr(geoml.kernels, kernel)()
    basis = _basis(kernel, d)
    # every point against itself is the sill exactly, a cosine and a sine
    # of one frequency adding to its weight (against the weights, not
    # `kernelize(0)`: the exponential's carries an epsilon at the origin)
    x = tf.constant(np.random.default_rng(1).uniform(-3, 3, [50, d]))
    phi = _net._feature_values(x, *basis).numpy()
    np.testing.assert_allclose(np.sum(phi ** 2, axis=1), 1.0, rtol=1e-12)
    # the exponential's spectrum has the heaviest tail, so a fixed count of
    # frequencies reaches its short lags least (measured 0.013, 0.039 and
    # 0.095 at d = 2, 3, 5)
    if isinstance(kernel, geoml.kernels.Exponential):
        tolerance = 2.5 * tolerance
    assert _covariance_error(kernel, d, basis, [0.05, 0.2, 0.5]) < tolerance


def test_the_lattice_beats_plain_draws_where_the_realizations_need_it():
    # what the lattice is for: the covariance near the origin, where plain
    # draws leave an error of a few hundredths whatever the lag
    kernel = geoml.kernels.Matern52()
    rates, weights, constant = _net._kernel_components(kernel)
    rng = np.random.default_rng(7)
    pick = rng.choice(len(weights), 512, p=np.asarray(weights)
                      / np.sum(weights))
    plain = rng.normal(size=[512, 2]) * np.sqrt(2 * np.asarray(rates)[pick])[
        :, None]
    plain_basis = (tf.constant(plain), tf.fill([512], tf.reduce_sum(
        weights) / 512), tf.convert_to_tensor(constant, tf.float64))
    lags = [0.05, 0.1, 0.2]
    lattice = _covariance_error(kernel, 2, _basis(kernel, 2), lags)
    assert lattice < 0.2 * _covariance_error(kernel, 2, plain_basis, lags)


def test_the_rational_quadratic_keeps_its_constant_as_a_feature():
    kernel = geoml.kernels.RationalQuadratic()
    _, _, constant = _net._kernel_components(kernel)
    basis = _basis(kernel, 2)
    phi = _net._feature_values(tf.constant(np.zeros([3, 2])), *basis).numpy()
    np.testing.assert_allclose(phi[:, -1], np.sqrt(float(constant)))
    assert _covariance_error(kernel, 2, basis, [0.05, 0.2]) < 0.01


def test_the_basis_is_fixed_by_its_seed_compiled_or_not():
    kernel = geoml.kernels.Matern32()
    first = _basis(kernel, 3)
    again = _basis(kernel, 3)
    for a, b in zip(first, again):
        np.testing.assert_array_equal(a, b)

    @tf.function(jit_compile=True)
    def compiled():
        return _basis(kernel, 3)[:2]

    for a, b in zip(compiled(), first[:2]):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
    other = _basis(kernel, 3, seed=(3, 2))
    assert not np.allclose(other[0], first[0])


def test_single_precision_features_keep_the_phase_far_away():
    kernel = geoml.kernels.Gaussian()
    basis = _basis(kernel, 2)
    x = np.array([[2.8e6, 1e3]]) + np.random.default_rng(0).normal(
        size=[10, 2])
    double = _net._feature_values(tf.constant(x), *basis).numpy()
    single = _net._feature_values(tf.constant(x), *basis,
                                  dtype=tf.float32).numpy()
    np.testing.assert_allclose(single, double, atol=1e-5)
