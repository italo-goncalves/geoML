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
from scipy import spatial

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


def _brute(points, rows, n_near, search, radius=1.0, per_octant=None,
           earlier=None):
    """The search neighbourhoods by looking at every datum of every row;
    with `earlier`, the position of each datum in an ordering, the rows are
    the data and a row has the data before it."""
    u, r = search.unit_coordinates(points), search.unit_coordinates(rows)
    cap = search.max_per_octant if per_octant is None else per_octant
    radius = np.broadcast_to(radius, (len(rows),))
    out = np.full((len(rows), n_near), len(points))
    for i in range(len(rows)):
        dist = np.linalg.norm(u - r[i], axis=1)
        inside = dist <= radius[i]
        if earlier is not None:
            inside &= earlier < earlier[i]
        order = np.flatnonzero(inside)
        order = order[np.argsort(dist[order], kind="stable")]
        sector = ((u[order] - r[i] >= 0) << np.arange(u.shape[1])).sum(axis=1)
        kept = [j for pos, j in enumerate(order)
                if cap is None or np.sum(sector[:pos] == sector[pos]) < cap]
        kept = kept[:n_near]
        if len(kept) >= search.min_data:
            out[i, :len(kept)] = kept
    return out


def _clustered(n, dim, seed):
    """Data along a few lines, as drillholes lie, plus a scatter."""
    rng = np.random.default_rng(seed)
    holes = rng.uniform(0.0, 100.0, [6, dim])
    depth = rng.uniform(0.0, 80.0, [n - n // 5, 1])
    x = holes[rng.integers(0, 6, len(depth))] + 0.5 * rng.normal(
        size=[len(depth), dim])
    x[:, -1] = depth[:, 0]
    return np.concatenate([x, rng.uniform(0.0, 100.0, [n // 5, dim])])


def test_the_search_ellipsoid_states_the_anisotropy_transforms_conventions():
    x = np.random.default_rng(1).uniform(-50.0, 50.0, [30, 3])
    for azimuth, dip, rake in ((0, 0, 0), (35, 0, 0), (120, 40, 0),
                               (300, 65, -30)):
        search = neighbours.SearchEllipsoid(80.0, 50.0, 20.0, azimuth, dip,
                                            rake)
        transform = geoml.transform.Anisotropy3D(
            80.0, 50.0 / 80.0, 20.0 / 50.0, azimuth, dip, rake)
        np.testing.assert_allclose(
            search.unit_coordinates(x),
            transform(tf.constant(x)).numpy(), atol=1e-10)
    for azimuth in (0, 33, 90, 150):
        search = neighbours.SearchEllipsoid(80.0, minrange=20.0,
                                            azimuth=azimuth)
        transform = geoml.transform.Anisotropy2D(80.0, 0.25, azimuth)
        np.testing.assert_allclose(
            search.unit_coordinates(x[:, :2]),
            transform(tf.constant(x[:, :2])).numpy(), atol=1e-10)
    # north is the long axis at azimuth 0
    north = neighbours.SearchEllipsoid(50.0, minrange=10.0)
    near = north.unit_coordinates(np.array([[0.0, 0.0], [0.0, 40.0],
                                            [9.0, 0.0]]))
    assert np.linalg.norm(near[1]) < 1.0 and np.linalg.norm(near[2]) < 1.0
    one = neighbours.SearchEllipsoid(5.0)
    np.testing.assert_allclose(one.unit_coordinates(x[:, :1]), x[:, :1] / 5)


def test_a_search_ellipsoid_refuses_what_it_cannot_mean():
    for call in (lambda: neighbours.SearchEllipsoid(0.0),
                 lambda: neighbours.SearchEllipsoid(10.0, 20.0),
                 lambda: neighbours.SearchEllipsoid(10.0, 5.0, 8.0),
                 lambda: neighbours.SearchEllipsoid(10.0, max_per_octant=0),
                 lambda: neighbours.SearchEllipsoid(10.0, min_data=0),
                 lambda: neighbours.SearchEllipsoid(np.inf)):
        try:
            call()
        except ValueError:
            continue
        raise AssertionError("accepted")
    x = np.zeros([3, 3])
    for search, dim in ((neighbours.SearchEllipsoid(10.0, 5.0, 2.0), 2),
                        (neighbours.SearchEllipsoid(10.0, dip=20.0), 2),
                        (neighbours.SearchEllipsoid(10.0, minrange=2.0), 1),
                        (neighbours.SearchEllipsoid(10.0), 4)):
        try:
            search.unit_coordinates(x[:, :1] if dim == 1 else
                                    np.zeros([3, dim]))
        except ValueError:
            continue
        raise AssertionError("accepted")


def test_search_neighbourhoods_are_the_brute_force_ones():
    rng = np.random.default_rng(6)
    cases = (  # dimension, search, n_near
        (1, neighbours.SearchEllipsoid(8.0, max_per_octant=3), 5),
        (2, neighbours.SearchEllipsoid(30.0), 12),
        (2, neighbours.SearchEllipsoid(40.0, minrange=12.0, azimuth=30.0,
                                       max_per_octant=2), 12),
        (3, neighbours.SearchEllipsoid(35.0, 25.0, 8.0, 40.0, 30.0, 10.0,
                                       max_per_octant=3), 16),
        (3, neighbours.SearchEllipsoid(60.0, 60.0, 15.0, max_per_octant=1,
                                       min_data=3), 16),
        (3, neighbours.SearchEllipsoid(500.0, max_per_octant=4), 20),
    )
    for dim, search, n_near in cases:
        for x in (rng.uniform(0.0, 100.0, [400, dim]),
                  _clustered(400, dim, 3)):
            rows = np.concatenate([rng.uniform(-20.0, 120.0, [120, dim]),
                                   x[:30] + 0.01])
            got = neighbours.nearest(x, rows, n_near, search=search)
            assert got.shape == (len(rows), n_near)
            assert np.array_equal(got, _brute(x, rows, n_near, search))
            # a tile: one enlarged radius per row, and a wider cap
            radius = rng.uniform(0.5, 2.5, len(rows))
            wide = 3 if search.max_per_octant is None else \
                2 * search.max_per_octant
            got = neighbours.nearest(x, rows, n_near, search=search,
                                     radius=radius, per_octant=wide)
            assert np.array_equal(got, _brute(
                x, rows, n_near, search, radius, wide))
            # the data's own neighbourhoods among those before them
            order = neighbours.coarse_to_fine(x, head=64, seed=1)
            got = neighbours.earlier_nearest(x, order, n_near, search)
            position = np.empty(len(x), int)
            position[order] = np.arange(len(x))
            want = _brute(x, x, n_near, search, earlier=position)
            assert np.array_equal(got, want)
            # a prebuilt tree changes nothing
            tree = spatial.cKDTree(search.unit_coordinates(x))
            assert np.array_equal(
                neighbours.nearest(x, rows, n_near, tree, search),
                _brute(x, rows, n_near, search))


def test_a_search_with_no_data_inside_leaves_every_place_empty():
    x = np.random.default_rng(2).uniform(0.0, 10.0, [50, 2])
    search = neighbours.SearchEllipsoid(2.0)
    rows = np.array([[100.0, 100.0], [5.0, 5.0], [-30.0, 4.0]])
    got = neighbours.nearest(x, rows, 8, search=search)
    assert np.all(got[0] == len(x)) and np.all(got[2] == len(x))
    assert np.any(got[1] < len(x))
    # a search wide enough for everything, with no limit per sector, is
    # the plain neighbourhood in the ellipsoid's metric
    wide = neighbours.nearest(x, rows, 8, search=neighbours.SearchEllipsoid(
        1e6))
    plain = neighbours.nearest(x, rows, 8)
    assert np.array_equal(wide, plain)


def _unpadded(kernel, x, y, rows, index, variance=1.0):
    """The moments of a neighbourhood by solving with its present data
    alone, in plain NumPy."""
    mean, var, weights = [], [], []
    for i, row in enumerate(rows):
        got = index[i][index[i] < len(x)]
        if len(got) == 0:
            mean.append(0.0)
            var.append(variance)
            weights.append(np.zeros(0))
            continue
        k = lambda a, b: variance * kernel.kernelize(tf.constant(
            np.linalg.norm(a[:, None] - b[None], axis=-1))).numpy()
        cov = k(x[got], x[got]) + NOISE * np.eye(len(got))
        cross = k(row[None], x[got])[0]
        w = np.linalg.solve(cov, cross)
        mean.append(w @ y[got])
        var.append(variance - w @ cross)
        weights.append(w)
    return np.array(mean), np.array(var), weights


def test_ragged_neighbourhoods_contribute_exactly_what_their_data_do():
    """A padded place and a place with no data at all change no mean,
    variance, weight, likelihood term or realization: each equals the
    solution on the present data alone."""
    kernel, x, y, _ = _problem(n=80, side=6.0)
    search = neighbours.SearchEllipsoid(1.0, max_per_octant=2)
    rows = np.random.default_rng(4).uniform(-1.0, 7.0, [60, 2])
    index = neighbours.nearest(x, rows, 9, search=search)
    count = (index < len(x)).sum(axis=1)
    assert count.min() == 0 and 0 < count.max() <= 8 and len(set(count)) > 3

    mean, var, weights = nearest.local_moments(
        kernel, *_gathered(x, y, index), tf.constant(rows), jitter=0.0)
    want_mean, want_var, want_weights = _unpadded(kernel, x, y, rows, index)
    np.testing.assert_allclose(mean, want_mean, atol=1e-11)
    np.testing.assert_allclose(var, want_var, atol=1e-11)
    for i, w in enumerate(want_weights):
        np.testing.assert_allclose(weights.numpy()[i][:len(w)], w, atol=1e-11)
        assert np.all(weights.numpy()[i][len(w):] == 0.0)
    assert np.all(mean.numpy()[count == 0] == 0.0)
    assert np.all(var.numpy()[count == 0] == 1.0)

    # realizations: Matheron's rule on the present data alone
    s = 7
    rng = np.random.default_rng(5)
    prior_rows = rng.normal(size=[len(rows), s])
    prior_data = rng.normal(size=[len(x), s])
    normals = rng.normal(size=[len(x), s])
    x_near, y_near, noise_near, present = _gathered(x, y, index)
    draws = nearest.local_draws(
        weights, y_near, noise_near, present, tf.constant(prior_rows),
        tf.gather(prior_data, index.clip(0, len(x) - 1)),
        tf.gather(normals, index.clip(0, len(x) - 1))).numpy()
    for i, w in enumerate(want_weights):
        got = index[i][index[i] < len(x)]
        residual = (y[got, None] - prior_data[got]
                    - np.sqrt(NOISE) * normals[got])
        np.testing.assert_allclose(
            draws[i], prior_rows[i] + (w @ residual if len(w) else 0.0),
            atol=1e-11)

    # likelihood: a datum with no parent is its marginal density
    order = neighbours.coarse_to_fine(x, head=16, seed=2)
    earlier = neighbours.earlier_nearest(x, order, 9, search)
    assert (earlier < len(x)).sum(axis=1).min() == 0
    terms = nearest.conditional_log_density(
        kernel, *_gathered(x, y, earlier), tf.constant(x), tf.constant(y),
        tf.constant(np.full(len(x), NOISE)), jitter=0.0).numpy()
    for i in range(len(x)):
        got = earlier[i][earlier[i] < len(x)]
        if len(got) == 0:
            m, v = 0.0, 1.0
        else:
            cov = kernel.kernelize(tf.constant(np.linalg.norm(
                x[got][:, None] - x[got][None], axis=-1))).numpy() \
                + NOISE * np.eye(len(got))
            cross = kernel.kernelize(tf.constant(np.linalg.norm(
                x[got] - x[i], axis=1))).numpy()
            w = np.linalg.solve(cov, cross)
            m, v = w @ y[got], 1.0 - w @ cross
        total = v + NOISE
        np.testing.assert_allclose(
            terms[i], -0.5 * ((y[i] - m) ** 2 / total + np.log(total)
                              + np.log(2 * np.pi)), atol=1e-10)


def test_points_on_the_surface_and_on_sector_planes_do_not_depend_on_roundoff():
    """On an integer grid with an axis-aligned circle, the data on the
    surface are inside, and those due east or west of a row are on the
    positive side of the plane between sectors, at azimuth 0 as at 90."""
    side = np.arange(40.0)
    points = np.array([[a, b] for a in side for b in side])
    interior = np.array([[a, b] for a in (15.0, 20.0, 23.0)
                         for b in (14.0, 19.0, 25.0)])
    for azimuth in (0.0, 90.0):
        search = neighbours.SearchEllipsoid(5.0, azimuth=azimuth)
        found = neighbours.nearest(points, interior, 200, search=search)
        # the 81 integer points inside a circle of radius 5, (3, 4) included
        assert np.all((found < len(points)).sum(axis=1) == 81)

        capped = neighbours.SearchEllipsoid(5.0, azimuth=azimuth,
                                            max_per_octant=1)
        rows = interior + 0.0
        points_without = points[~np.any(
            np.all(points[:, None] == rows[None], axis=2), axis=1)]
        found = neighbours.nearest(points_without, rows, 8, search=capped)
        for i, row in enumerate(rows):
            unit = capped.unit_coordinates(
                points_without[found[i][found[i] < len(points_without)]]
                - row)
            # a coordinate of zero (to roundoff) belongs to the positive side
            sector = (unit[:, 0] >= -1e-9) * 1 + (unit[:, 1] >= -1e-9) * 2
            assert sorted(sector) == [0, 1, 2, 3], (azimuth, row, unit)
