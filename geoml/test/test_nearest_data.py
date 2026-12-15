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
# MERCHANTABILITY or FITNESS FOR a PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""Nearest-data conditioning: neighbourhoods and the algebra on them."""
import numpy as np
import tensorflow as tf

import geoml
from geoml.data import neighbours
from geoml.latent import nearest
from geoml.latent import network as _net

NOISE = 0.1


def _problem(n=120, dim=2, seed=5, side=3.0):
    """Data in ranges, a draw of an exact GP with noise on them, and the
    covariance it was drawn from."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, side, [n, dim])
    kernel = geoml.kernels.Matern32()
    dist = np.linalg.norm(x[:, None] - x[None], axis=-1)
    cov = kernel.kernelize(tf.constant(dist)).numpy() + NOISE * np.eye(n)
    y = np.linalg.cholesky(cov) @ rng.normal(size=n)
    return kernel, x, y, cov


def _gathered(x, y, index):
    """A neighbourhood's arrays from its indices, an empty place filled
    with the first datum and marked absent."""
    present = index < len(x)
    safe = np.where(present, index, 0)
    return (tf.constant(x[safe]), tf.constant(y[safe]),
            tf.constant(np.full(index.shape, NOISE)), tf.constant(present))


def test_ordering_and_earlier_neighbours():
    rng = np.random.default_rng(2)
    for n, dim, k in ((1, 2, 3), (5, 2, 8), (300, 2, 12), (400, 3, 9)):
        x = rng.uniform(size=[n, dim])
        order = neighbours.coarse_to_fine(x, head=64, seed=3)
        assert sorted(order) == list(range(n))
        assert np.array_equal(order, neighbours.coarse_to_fine(
            x, head=64, seed=3))
        found = neighbours.earlier_nearest(x, order, k)
        position = np.empty(n, int)
        position[order] = np.arange(n)
        for i in range(n):
            earlier = np.flatnonzero(position < position[i])
            dist = np.linalg.norm(x[earlier] - x[i], axis=1)
            wanted = earlier[np.argsort(dist, kind="stable")][:k]
            got = found[i][found[i] < n]
            assert set(got) == set(wanted)
            assert np.all(found[i][len(got):] == n)


def test_farthest_first_is_nested():
    x = np.random.default_rng(4).uniform(size=[200, 2])
    order = neighbours.coarse_to_fine(x, head=200)
    gaps = [np.min(np.linalg.norm(x[order[:j]] - x[order[j]], axis=1))
            for j in range(1, 200)]
    assert np.all(np.diff(gaps) <= 1e-12)


def test_all_the_data_is_the_exact_posterior():
    kernel, x, y, cov = _problem()
    n = len(x)
    rows = np.random.default_rng(8).uniform(0.0, 3.0, [40, 2])
    index = neighbours.nearest(x, rows, n)
    mean, var, _ = nearest.local_moments(
        kernel, *_gathered(x, y, index), tf.constant(rows), jitter=0.0)
    cross = kernel.kernelize(tf.constant(
        np.linalg.norm(rows[:, None] - x[None], axis=-1))).numpy()
    solved = np.linalg.solve(cov, cross.T)
    np.testing.assert_allclose(mean, y @ solved, atol=1e-10)
    np.testing.assert_allclose(var, 1.0 - np.sum(cross.T * solved, axis=0),
                               atol=1e-10)


def test_a_smaller_neighbourhood_never_lowers_the_variance():
    kernel, x, y, _ = _problem()
    rows = np.random.default_rng(9).uniform(0.0, 3.0, [60, 2])
    previous = None
    for k in (4, 16, 64, len(x) + 7):
        index = neighbours.nearest(x, rows, k)
        _, var, _ = nearest.local_moments(
            kernel, *_gathered(x, y, index), tf.constant(rows))
        if previous is not None:
            assert np.all(var.numpy() <= previous + 1e-9)
        previous = var.numpy()


def test_all_the_earlier_data_is_the_exact_likelihood():
    kernel, x, y, cov = _problem(n=90)
    n = len(x)
    order = neighbours.coarse_to_fine(x, head=32, seed=1)
    index = neighbours.earlier_nearest(x, order, n - 1)
    terms = nearest.conditional_log_density(
        kernel, *_gathered(x, y, index), tf.constant(x), tf.constant(y),
        tf.constant(np.full(n, NOISE)), jitter=0.0)
    _, logdet = np.linalg.slogdet(cov)
    exact = -0.5 * (y @ np.linalg.solve(cov, y) + logdet
                    + n * np.log(2 * np.pi))
    np.testing.assert_allclose(tf.reduce_sum(terms), exact, atol=1e-8)
    # with few neighbours it stays close: the screening effect
    index = neighbours.earlier_nearest(x, order, 20)
    terms = nearest.conditional_log_density(
        kernel, *_gathered(x, y, index), tf.constant(x), tf.constant(y),
        tf.constant(np.full(n, NOISE)))
    assert abs(float(tf.reduce_sum(terms)) - exact) < 0.5


def test_lattice_features_reproduce_the_kernel():
    for name, dim in (("Matern32", 2), ("Matern52", 3), ("Exponential", 2),
                      ("Gaussian", 1)):
        kernel = getattr(geoml.kernels, name)()
        rates, weights, constant = _net._kernel_components(kernel)
        freq, amp = nearest.lattice_frequencies(
            rates.numpy(), weights.numpy(), dim, 512, seed=[7, 0])
        assert freq.shape == (512, dim) and np.all(amp > 0)
        np.testing.assert_allclose(amp.sum(), weights.numpy().sum())
        again, _ = nearest.lattice_frequencies(
            rates.numpy(), weights.numpy(), dim, 512, seed=[7, 0])
        assert np.array_equal(freq, again)
        x = np.random.default_rng(3).uniform(0.0, 2.0, [80, dim])
        phi = nearest.lattice_features(tf.constant(x), freq, amp, constant)
        dist = np.linalg.norm(x[:, None] - x[None], axis=-1)
        exact = kernel.kernelize(tf.constant(dist)).numpy()
        # the worst entry of 6 400 at 512 frequencies: about 0.01 in the
        # plane and 0.05 in space
        error = (phi @ tf.transpose(phi)).numpy() - exact
        assert np.sqrt(np.mean(error ** 2)) < 0.02, name
        assert np.abs(error).max() < 0.1, name


def test_draws_have_the_moments():
    """Realizations from a lattice prior draw, corrected on the
    neighbourhoods: their mean and variance are the moments', and two
    neighbouring rows covary as the neighbourhood rule says."""
    kernel, x, y, _ = _problem(n=150)
    n, count, sims = len(x), 512, 6000
    base = np.random.default_rng(10).uniform(0.5, 2.5, [25, 2])
    rows = np.concatenate([base, base + [0.03, 0.0]])
    index = neighbours.nearest(x, rows, 24)
    x_near, y_near, noise_near, present = _gathered(x, y, index)
    mean, var, weights = nearest.local_moments(
        kernel, x_near, y_near, noise_near, present, tf.constant(rows))

    rates, mix, constant = _net._kernel_components(kernel)
    freq, amp = nearest.lattice_frequencies(
        rates.numpy(), mix.numpy(), 2, count, seed=[11, 0])
    w = tf.random.stateless_normal([2 * count, sims], seed=[1, 2],
                                   dtype=tf.float64)
    prior_data = nearest.lattice_features(tf.constant(x), freq, amp) @ w
    prior_rows = nearest.lattice_features(tf.constant(rows), freq, amp) @ w
    normals = tf.random.stateless_normal([n, sims], seed=[3, 4],
                                         dtype=tf.float64)
    draws = nearest.local_draws(
        weights, y_near, noise_near, present, prior_rows,
        tf.gather(prior_data, index), tf.gather(normals, index)).numpy()

    sd = np.sqrt(var.numpy())
    assert np.abs(draws.mean(axis=1) - mean.numpy()).max() \
        < 5 * sd.max() / np.sqrt(sims)
    np.testing.assert_allclose(draws.var(axis=1), var.numpy(), rtol=0.12)

    # the covariance between a row and its neighbour 0.03 ranges away,
    # from the rule itself: prior covariance, minus what each row's
    # weights take away, plus what they put back through the shared data
    a = np.zeros([len(rows), n])
    np.put_along_axis(a, index, weights.numpy(), axis=1)
    k_xx = kernel.kernelize(tf.constant(
        np.linalg.norm(x[:, None] - x[None], axis=-1))).numpy()
    k_rx = kernel.kernelize(tf.constant(
        np.linalg.norm(rows[:, None] - x[None], axis=-1))).numpy()
    k_rr = kernel.kernelize(tf.constant(
        np.linalg.norm(rows[:, None] - rows[None], axis=-1))).numpy()
    rule = (k_rr - a @ k_rx.T - k_rx @ a.T
            + a @ (k_xx + NOISE * np.eye(n)) @ a.T)
    pair = np.arange(25)
    increment = draws[pair] - draws[pair + 25]
    wanted = (rule[pair, pair] + rule[pair + 25, pair + 25]
              - 2 * rule[pair, pair + 25])
    np.testing.assert_allclose(increment.var(axis=1), wanted, rtol=0.15)


def test_an_empty_place_takes_no_part():
    kernel, x, y, _ = _problem(n=10)
    rows = np.random.default_rng(12).uniform(0.0, 3.0, [6, 2])
    full = nearest.local_moments(
        kernel, *_gathered(x, y, neighbours.nearest(x, rows, 10)),
        tf.constant(rows))
    padded = nearest.local_moments(
        kernel, *_gathered(x, y, neighbours.nearest(x, rows, 16)),
        tf.constant(rows))
    np.testing.assert_allclose(full[0], padded[0], atol=1e-12)
    np.testing.assert_allclose(full[1], padded[1], atol=1e-12)


def test_a_tile_shares_one_neighbourhood_among_its_rows():
    """`tile_moments` and `tile_draws` are `local_moments` and `local_draws`
    with the neighbourhood repeated for each row of the tile."""
    kernel, x, y, _ = _problem(n=90)
    rng = np.random.default_rng(3)
    tiles, per = 4, 7
    rows = rng.uniform(0.5, 2.5, [tiles, per, 2])
    index = neighbours.nearest(x, rows.mean(axis=1), 20)
    x_near, y_near, noise_near, present = _gathered(x, y, index)
    mean, var, weights = nearest.tile_moments(
        kernel, x_near, y_near, noise_near, present, tf.constant(rows))
    assert mean.shape == (tiles, per) and weights.shape == (tiles, per, 20)

    repeat = lambda a: tf.repeat(a, per, axis=0)
    one = nearest.local_moments(
        kernel, repeat(x_near), repeat(y_near), repeat(noise_near),
        repeat(present), tf.constant(rows.reshape(-1, 2)))
    for tiled, single in zip((mean, var, weights), one):
        np.testing.assert_allclose(
            tiled.numpy().reshape(single.shape), single.numpy(), atol=1e-12)

    s = 5
    prior_rows = tf.constant(rng.normal(size=[tiles, per, s]))
    prior_near = tf.constant(rng.normal(size=[tiles, 20, s]))
    normals = tf.constant(rng.normal(size=[tiles, 20, s]))
    draws = nearest.tile_draws(weights, y_near, noise_near, present,
                               prior_rows, prior_near, normals)
    single = nearest.local_draws(
        tf.reshape(weights, [-1, 20]), repeat(y_near), repeat(noise_near),
        repeat(present), tf.reshape(prior_rows, [-1, s]),
        repeat(prior_near), repeat(normals))
    np.testing.assert_allclose(draws.numpy().reshape(-1, s), single.numpy(),
                               atol=1e-12)


def test_tiles_cover_a_grid_once():
    for shape, cells in (([23, 17], [5, 4]), ([13, 11, 9], [3, 3, 2]),
                         ([41], [8]), ([6, 6], [1, 1]), ([4, 5], [9, 9])):
        count = neighbours.tile_count(shape, cells)
        flat, valid = neighbours.tile_units(shape, cells, 0, count)
        assert flat.shape == (count, int(np.prod(cells)))
        assert np.array_equal(np.sort(flat[valid]), np.arange(np.prod(shape)))
        assert flat.min() >= 0 and flat.max() < np.prod(shape)
        # the pieces of a call are the same tiles as the whole
        pieces = [neighbours.tile_units(shape, cells, first, 3)
                  for first in range(0, count, 3)]
        assert np.array_equal(np.concatenate([p[0] for p in pieces]), flat)
        assert np.array_equal(np.concatenate([p[1] for p in pieces]), valid)
        # a tile is a box: its cells span `cells` on each axis at most
        index = np.stack(np.unravel_index(flat[valid.all(axis=1)], shape,
                                          order="F"), axis=-1)
        assert np.all(index.max(axis=1) - index.min(axis=1)
                      == np.asarray(cells) - 1)


def test_the_likelihood_has_a_gradient():
    kernel, x, y, _ = _problem(n=60)
    order = neighbours.coarse_to_fine(x, seed=1)
    index = neighbours.earlier_nearest(x, order, 12)
    x_near, y_near, _, present = _gathered(x, y, index)
    log_range = tf.Variable(0.0, dtype=tf.float64)
    log_noise = tf.Variable(np.log(NOISE))
    with tf.GradientTape() as tape:
        scale = tf.exp(-log_range)
        noise = tf.exp(log_noise)
        total = tf.reduce_sum(nearest.conditional_log_density(
            kernel, x_near * scale, y_near,
            noise * tf.ones_like(y_near), present, tf.constant(x) * scale,
            tf.constant(y), noise * tf.ones([len(x)], tf.float64)))
    grads = tape.gradient(total, [log_range, log_noise])
    assert all(g is not None and np.isfinite(g.numpy()) for g in grads)
