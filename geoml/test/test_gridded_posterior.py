"""The gridded GP's site posterior and its Gaussian marginal likelihood.

The marginal against the research prototype (`kgp`, float64) on its own
fixture, at a fixed prior mean: in float64 to rounding, in float32 to a
fraction of a nat. Without an oracle: the dense site matrix against the
dense prior, the profiled mean maximizing the likelihood, and the large-n
route -- preconditioned conjugate gradients and stochastic Lanczos
quadrature -- against the dense one on the same problem.
"""
import os

import numpy as np
import pytest
import tensorflow as tf

import geoml.gridded.posterior as gp
import geoml.kernels as kr
from geoml.gridded.grid import InducingGrid
from geoml.gridded.interpolation import Interpolation
from geoml.gridded.link import Link
from geoml.gridded.prior import KroneckerPrior

FIXTURES = np.load(os.path.join(os.path.dirname(__file__), "fixtures",
                                "gridded_kgp.npz"))
DTYPES = [tf.float64, tf.float32]


def _model(dtype, x=None):
    grid = InducingGrid.from_extent([0.0, 0.0], [10.0, 6.0], [0.5, 0.4])
    x = FIXTURES["marginal/x"] if x is None else x
    w = Interpolation(grid, x, dtype)
    prior = KroneckerPrior(grid, kr.Matern32(), [2.0, 3.0], 1.5, dtype)
    return prior, w


@pytest.mark.parametrize("dtype", DTYPES)
def test_the_marginal_is_the_prototypes(dtype):
    prior, w = _model(dtype)
    out = gp.gaussian_marginal(Link.single(prior, w), FIXTURES["marginal/y"], 0.05,
                               [1, 2], mean=0.3)
    tolerance = {tf.float64: 1e-8, tf.float32: 0.05}[dtype]
    assert out.converged and out.log_determinant.method == "dense"
    assert abs(out.value - float(FIXTURES["marginal/value"])) <= tolerance
    assert abs(out.log_determinant.value
               - float(FIXTURES["marginal/logdet"])) <= tolerance
    assert abs(out.quadratic - float(FIXTURES["marginal/quadratic"])) \
        <= tolerance


def test_the_site_matrix_is_the_dense_one():
    prior, w = _model(tf.float64, FIXTURES["marginal/x"][:60])
    beta = tf.constant(np.linspace(1.0, 20.0, 60))
    posterior = gp.SitePosterior(Link.single(prior, w), beta)
    rows = w.to_dense().numpy()
    k = prior.matvec(tf.eye(prior.size, dtype=tf.float64)).numpy()
    sb = np.sqrt(beta.numpy())
    expected = np.eye(60) + sb[:, None] * (rows @ k @ rows.T) * sb[None, :]
    np.testing.assert_allclose(posterior.dense_matrix().numpy(), expected,
                               atol=1e-12)
    v = np.random.default_rng(0).standard_normal([60, 3])
    np.testing.assert_allclose(posterior.matvec(tf.constant(v)).numpy(),
                               expected @ v, atol=1e-12)


def test_the_profiled_mean_maximizes_the_likelihood():
    prior, w = _model(tf.float64)
    y = FIXTURES["marginal/y"]
    best = gp.gaussian_marginal(Link.single(prior, w), y, 0.05, [1, 2])
    again = gp.gaussian_marginal(Link.single(prior, w), y, 0.05, [1, 2], mean=best.mean)
    assert abs(best.value - again.value) <= 1e-8
    for step in (-0.05, 0.05):
        other = gp.gaussian_marginal(Link.single(prior, w), y, 0.05, [1, 2],
                                     mean=best.mean + step)
        assert other.value < best.value


@pytest.mark.parametrize("dtype", DTYPES)
def test_the_iterative_route_agrees_with_the_dense_one(dtype, monkeypatch):
    rng = np.random.default_rng(3)
    x = rng.uniform([0.0, 0.0], [10.0, 6.0], (4500, 2))
    y = np.sin(x[:, 0] / 2.0) + 0.5 * np.cos(x[:, 1]) \
        + 0.3 * rng.standard_normal(4500)
    prior, w = _model(dtype, x)
    iterative = gp.gaussian_marginal(Link.single(prior, w), y, 0.09, [5, 6])
    monkeypatch.setattr(gp, "DENSE_MAX", 10000)
    dense = gp.gaussian_marginal(Link.single(prior, w), y, 0.09, [5, 6])
    assert iterative.log_determinant.method == "slq"
    assert dense.log_determinant.method == "dense"
    assert iterative.converged
    error = iterative.log_determinant.standard_error
    assert abs(iterative.log_determinant.value
               - dense.log_determinant.value) <= max(4 * error, 0.1)
    assert abs(iterative.quadratic - dense.quadratic) \
        <= 1e-3 * abs(dense.quadratic)
    assert np.all(np.abs(iterative.mean - dense.mean) <= 1e-3)
