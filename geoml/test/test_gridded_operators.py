"""The gridded GP's operators: the inducing grid, Keys interpolation and
the Kronecker-mixture prior.

Two kinds of check. Against the research prototype (`kgp`, NumPy, float64)
through `fixtures/gridded_kgp.npz`: in float64 the port must give its
numbers to rounding, in float32 to float32's rounding. And without an
oracle, the properties the prototype's verification established: weights
summing to one and reproducing quadratics, ``W`` and its transposes against
a dense matrix, ``L Lᵀ = σ² K``, ``wᵀ K w`` against the dense product, and a
residual that plain Keys rows never drive below zero.
"""
import os

import numpy as np
import pytest
import tensorflow as tf

import geoml.kernels as kr
from geoml.gridded.grid import InducingGrid
from geoml.gridded.interpolation import Interpolation
from geoml.gridded.prior import KroneckerPrior, kernel_mixture

FIXTURES = np.load(os.path.join(os.path.dirname(__file__), "fixtures",
                                "gridded_kgp.npz"))
KERNELS = {"gaussian": kr.Gaussian, "exponential": kr.Exponential,
           "matern32": kr.Matern32, "matern52": kr.Matern52}
CASES = {
    "2d": dict(lower=[0.0, 0.0], upper=[10.0, 6.0], spacing=[0.5, 0.4],
               ranges=[2.0, 3.0], kernels=["gaussian", "matern32"]),
    "3d": dict(lower=[0.0, 0.0, 0.0], upper=[2.0, 1.5, 1.0],
               spacing=[0.5, 0.5, 0.5], ranges=[1.5, 2.0, 1.2],
               kernels=["matern52", "exponential"]),
}
AMPLITUDE = 1.5
# relative tolerance against the float64 prototype, per precision
TOLERANCE = {tf.float64: 1e-10, tf.float32: 2e-5}
DTYPES = [tf.float64, tf.float32]


def _test_vector(n):
    # as `make_gridded_kgp.test_vector`
    i = np.arange(n)[:, None]
    return np.sin(0.37 * i + 1.3 * np.arange(2)[None, :]) \
        + np.cos(0.11 * i ** 2)


def _grid(case):
    c = CASES[case]
    return InducingGrid.from_extent(c["lower"], c["upper"], c["spacing"])


def _close(actual, expected, dtype):
    actual = np.asarray(actual, dtype=np.float64)
    scale = np.max(np.abs(expected))
    assert np.max(np.abs(actual - expected)) <= TOLERANCE[dtype] * scale


def _dense_prior(prior):
    out = 0.0
    for q in range(prior.n_components):
        k = np.ones([1, 1])
        for f in prior.factors:
            k = np.kron(k, f[q].numpy().astype(np.float64))
        out = out + prior.weights[q].numpy() * k
    return AMPLITUDE ** 2 * out


@pytest.mark.parametrize("case", CASES)
def test_the_grid_is_the_prototypes(case):
    grid = _grid(case)
    np.testing.assert_allclose(grid.origin, FIXTURES[case + "/origin"])
    assert grid.shape == tuple(FIXTURES[case + "/shape"])
    assert grid.points().shape == (grid.size, grid.n_dim)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", CASES)
def test_the_weights_are_the_prototypes(case, dtype):
    w = Interpolation(_grid(case), FIXTURES[case + "/x"], dtype)
    np.testing.assert_array_equal(w.index.numpy(), FIXTURES[case + "/index"])
    _close(w.weight, FIXTURES[case + "/weight"], dtype)


def test_weights_sum_to_one_and_reproduce_quadratics():
    grid = _grid("2d")
    x = np.random.default_rng(1).uniform([0, 0], [10, 6], (200, 2))
    w = Interpolation(grid, x, tf.float64)
    assert np.allclose(w.weight.numpy().sum(axis=1), 1.0, atol=1e-13)
    points = grid.points()
    for f in (lambda p: 2.0 + p[:, 0] - 3.0 * p[:, 1],
              lambda p: p[:, 0] ** 2 - p[:, 0] * p[:, 1] + 0.5 * p[:, 1] ** 2):
        read = w.apply(tf.constant(f(points))).numpy()
        assert np.allclose(read, f(x), atol=1e-11)


def test_a_location_outside_the_padded_box_is_counted_as_clamped():
    grid = _grid("2d")
    inside = Interpolation(grid, [[0.0, 0.0], [10.0, 6.0], [3.0, 2.0]])
    assert inside.clamped_fraction == 0.0
    outside = Interpolation(grid, [[3.0, 2.0], [-5.0, 2.0]])
    assert outside.clamped_fraction == 0.5
    np.testing.assert_allclose(outside.clamped_per_axis, [0.5, 0.0])


@pytest.mark.parametrize("dtype", DTYPES)
def test_the_products_match_the_dense_matrix(dtype):
    grid = _grid("3d")
    x = FIXTURES["3d/x"]
    w = Interpolation(grid, x, dtype)
    dense = w.to_dense().numpy().astype(np.float64)
    u = _test_vector(grid.size)
    y = _test_vector(len(x))
    _close(w.apply(tf.constant(u, dtype)), dense @ u, dtype)
    _close(w.apply(tf.constant(u[:, 0], dtype)), dense @ u[:, 0], dtype)
    _close(w.apply_transpose(tf.constant(y, dtype)), dense.T @ y, dtype)
    _close(w.apply_transpose_squared(tf.constant(y, dtype)),
           (dense ** 2).T @ y, dtype)


def test_the_mixtures_are_the_expected_kernels():
    rates, weights = kernel_mixture(kr.Matern32())
    assert len(rates) == 8 and np.isclose(weights.sum(), 1.0)
    assert kernel_mixture(kr.Gaussian())[0][0] == 3.0
    with pytest.raises(NotImplementedError):
        kernel_mixture(kr.Spherical())


def _priors(case, dtype):
    c = CASES[case]
    for name in c["kernels"]:
        yield name, KroneckerPrior(_grid(case), KERNELS[name](), c["ranges"],
                                   AMPLITUDE, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", CASES)
def test_the_prior_products_are_the_prototypes(case, dtype):
    for name, prior in _priors(case, dtype):
        key = case + "/" + name
        v = tf.constant(_test_vector(prior.size), dtype)
        z = tf.constant(_test_vector(prior.latent_size), dtype)
        _close(prior.matvec(v), FIXTURES[key + "/matvec"], dtype)
        # a square root of a near-singular factor is good to the square
        # root of the precision: an eigenvalue off by eps reads sqrt(eps)
        eps = np.finfo(dtype.as_numpy_dtype).eps
        actual = prior.sqrt_matvec(z).numpy().astype(np.float64)
        expected = FIXTURES[key + "/sqrt_matvec"]
        assert np.max(np.abs(actual - expected)) <= \
            10 * np.sqrt(eps) * np.max(np.abs(expected))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", CASES)
def test_the_quadratic_forms_and_residuals_are_the_prototypes(case, dtype):
    w = Interpolation(_grid(case), FIXTURES[case + "/x"], dtype)
    for name, prior in _priors(case, dtype):
        key = case + "/" + name
        _close(prior.row_quadratic_form(w), FIXTURES[key + "/quadratic_form"],
               dtype)
        residual, report = prior.residual(w)
        expected = FIXTURES[key + "/residual"]
        assert np.max(np.abs(residual.numpy() - expected)) <= \
            TOLERANCE[dtype] * AMPLITUDE ** 2
        assert np.all(residual.numpy() >= 0.0)


def test_the_root_and_the_quadratic_form_agree_with_the_dense_prior():
    grid = _grid("3d")
    w = Interpolation(grid, FIXTURES["3d/x"], tf.float64)
    for name, prior in _priors("3d", tf.float64):
        dense = _dense_prior(prior)
        np.testing.assert_allclose(prior.matvec(tf.eye(grid.size, dtype=
                                                       tf.float64)).numpy(),
                                   dense, atol=1e-12)
        root = prior.sqrt_matvec(tf.eye(prior.latent_size,
                                        dtype=tf.float64)).numpy()
        clipped = prior.clipping()["mass"]
        assert np.max(np.abs(root @ root.T - dense)) <= 1e-10 + 10 * clipped
        rows = w.to_dense().numpy()
        np.testing.assert_allclose(prior.row_quadratic_form(w).numpy(),
                                   np.einsum("nu,uv,nv->n", rows, dense, rows),
                                   atol=1e-12)


def test_the_transposed_root_is_the_roots_adjoint():
    for name, prior in _priors("2d", tf.float64):
        z = tf.constant(_test_vector(prior.latent_size))
        v = tf.constant(_test_vector(prior.size)[::-1].copy())
        left = tf.reduce_sum(prior.sqrt_matvec(z) * v)
        right = tf.reduce_sum(z * prior.sqrt_transpose_matvec(v))
        assert np.isclose(left.numpy(), right.numpy(), rtol=1e-12)


def test_plain_keys_rows_never_exceed_the_prior_variance():
    grid = _grid("2d")
    x = np.random.default_rng(2).uniform([0, 0], [10, 6], (2000, 2))
    w = Interpolation(grid, x, tf.float64)
    for name in ("gaussian", "exponential", "matern32", "matern52"):
        prior = KroneckerPrior(grid, KERNELS[name](), [0.6, 0.9], AMPLITUDE,
                               tf.float64)
        _, report = prior.residual(w)
        assert report.max_excess <= 1e-12
