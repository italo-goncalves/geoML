"""Reading a gridded node through hidden axes.

The kernel interpolation weights of a hidden axis (exact at the axis's own
points, their derivative a finite difference); the composite rows of
`HiddenReading` against the same rows built by hand; their quadratic forms,
residuals and cross-covariances against dense ``W Σ Wᵀ``; and the site
posterior's dense and iterative routes agreeing on a hidden block.
"""
import numpy as np
import pytest
import tensorflow as tf

import geoml.gridded.posterior as gp
import geoml.kernels as kr
from geoml.gridded.grid import InducingGrid
from geoml.gridded.interpolation import (GridPoints, HiddenReading,
                                         Interpolation, kernel_weights)
from geoml.gridded.link import Link
from geoml.gridded.prior import KroneckerPrior

AXIS = np.linspace(-4.0, 4.0, 9)


def _setup(dtype=tf.float64, n_sim=2, n=30, seed=0):
    rng = np.random.default_rng(seed)
    coord = InducingGrid.from_extent([0.0, 0.0], [3.0, 2.0], [0.5, 0.5])
    own = InducingGrid(np.concatenate([coord.origin, [AXIS[0]]]),
                       np.concatenate([coord.spacing, [AXIS[1] - AXIS[0]]]),
                       tuple(coord.shape) + (len(AXIS),))
    prior = KroneckerPrior(own, kr.Gaussian(), [1.5, 1.2, 2.5], 1.3, dtype)
    hidden = rng.normal(0.0, 1.5, (n_sim, coord.size, 1))
    x = rng.uniform([0.0, 0.0], [3.0, 2.0], (n, 2))
    data = Interpolation(coord, x, dtype)
    reading = HiddenReading(data, hidden, [AXIS], [2.5], dtype)
    return coord, own, prior, hidden, x, data, reading


def _dense_rows(coord, own, hidden, data):
    """The composite rows built by hand: each neighbour's coordinate weight
    times the hidden axis's kernel weights at the neighbour's value."""
    w = data.to_dense().numpy()
    n_sim = hidden.shape[0]
    rows = np.zeros((n_sim * data.n_rows, own.size))
    g = len(AXIS)
    for s in range(n_sim):
        v, _, _ = kernel_weights(tf.constant(hidden[s, :, 0]), AXIS, 2.5)
        v = v.numpy()
        for i in range(data.n_rows):
            for j in np.flatnonzero(w[i]):
                rows[s * data.n_rows + i, j * g:(j + 1) * g] += w[i, j] * v[j]
    return rows


def test_kernel_weights_are_exact_at_the_axis_points():
    w, _, clamped = kernel_weights(tf.constant(AXIS), AXIS, 2.5)
    np.testing.assert_allclose(w.numpy(), np.eye(len(AXIS)), atol=1e-6)
    assert not np.any(clamped.numpy())


def test_kernel_weights_derivative_is_a_finite_difference():
    z = np.array([-2.3, 0.1, 1.7])
    _, dw, _ = kernel_weights(tf.constant(z), AXIS, 2.5)
    h = 1e-6
    wp, _, _ = kernel_weights(tf.constant(z + h), AXIS, 2.5)
    wm, _, _ = kernel_weights(tf.constant(z - h), AXIS, 2.5)
    np.testing.assert_allclose(dw.numpy(), (wp - wm).numpy() / (2 * h),
                               atol=1e-5)


def test_values_outside_the_axis_are_clamped_and_flat():
    w, dw, clamped = kernel_weights(tf.constant([-7.0, 6.0]), AXIS, 2.5)
    assert np.all(clamped.numpy())
    np.testing.assert_allclose(dw.numpy(), 0.0)
    ends, _, _ = kernel_weights(tf.constant([-4.0, 4.0]), AXIS, 2.5)
    np.testing.assert_allclose(w.numpy(), ends.numpy())


def test_the_composite_rows_are_the_hand_built_ones():
    coord, own, prior, hidden, x, data, reading = _setup()
    np.testing.assert_allclose(reading.to_dense().numpy(),
                               _dense_rows(coord, own, hidden, data),
                               atol=1e-10)
    assert reading.n_rows == 2 * data.n_rows


def test_grid_points_read_the_grid_itself():
    coord = InducingGrid.from_extent([0.0, 0.0], [3.0, 2.0], [0.5, 0.5])
    points = GridPoints(coord, tf.float64)
    np.testing.assert_allclose(points.to_dense().numpy(), np.eye(coord.size))
    np.testing.assert_allclose(points.points + coord.origin, coord.points())


def test_the_composite_link_is_the_dense_covariance():
    coord, own, prior, hidden, x, data, reading = _setup()
    rows = reading.to_dense().numpy()
    k = prior.matvec(tf.eye(prior.size, dtype=tf.float64)).numpy()
    link = Link.single(prior, reading)
    expected = rows @ k @ rows.T
    np.testing.assert_allclose(link.diagonal().numpy(), np.diag(expected),
                               rtol=1e-8)
    np.testing.assert_allclose(link.cross_covariance().numpy(), expected,
                               rtol=1e-8, atol=1e-10)
    residual, _ = link.residual()
    np.testing.assert_allclose(residual.numpy(),
                               np.maximum(1.3 ** 2 - np.diag(expected), 0.0),
                               atol=1e-10)
    # at other locations, every realization, against the training rows
    other = HiddenReading(Interpolation(coord, x[:7] + 0.1, tf.float64),
                          hidden, [AXIS], [2.5], tf.float64)
    at = link.at([other], n_sim=2)
    o = other.to_dense().numpy()
    np.testing.assert_allclose(
        link.cross_covariance(other=at).numpy(),
        rows @ k @ o[at.block_location[0]].T,
        rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("dtype", [tf.float64, tf.float32])
def test_the_iterative_route_agrees_on_a_hidden_block(dtype, monkeypatch):
    coord, own, prior, hidden, x, data, reading = _setup(dtype, n_sim=3,
                                                         n=200)
    link = Link.single(prior, reading)
    beta = tf.constant(np.full(link.n_rows, 4.0), dtype)
    y = np.random.default_rng(3).standard_normal(link.n_rows)
    dense = gp.SitePosterior(link, beta)
    b = tf.constant(y[:, None], dtype)
    x_dense, _ = dense.solve(b)
    monkeypatch.setattr(gp, "DENSE_MAX", 100)
    iterative = gp.SitePosterior(link, beta)
    assert not iterative.dense
    x_iter, converged = iterative.solve(b)
    assert converged
    tolerance = {tf.float64: 1e-6, tf.float32: 1e-3}[dtype]
    np.testing.assert_allclose(x_iter.numpy(), x_dense.numpy(),
                               atol=tolerance)
