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
"""
Nearest-data conditioning: the algebra, with no model around it.

A Gaussian process conditioned, at each location, on the `n_near` data
nearest it (its *neighbourhood*, from `geoml.data.neighbours`) instead of
on inducing points. Three things are computed, each on a stack of
neighbourhoods of one size so that a single stacked Cholesky serves a
batch:

- `local_moments`: the mean and the variance at each row, which is simple
  kriging in a moving neighbourhood; `tile_moments` is the same for a tile
  of rows that share one neighbourhood, and so one factorization;
- `local_draws`: realizations by Matheron's rule, one prior draw over the
  whole domain corrected on each row's neighbourhood (`tile_draws`, a
  tile's). The prior draw and the noise draws are per datum, shared by
  every row that uses the datum, which is what keeps neighbouring rows
  consistent;
- `conditional_log_density`: the terms of a nearest-neighbour (Vecchia
  1988) likelihood, each datum given its neighbourhood among the data
  before it in an ordering.

The prior draw comes from random Fourier features whose frequencies are
placed by `lattice_frequencies` and evaluated by `lattice_features`.

A neighbourhood's data can be of three kinds. Plain data are values of the
field at a point. `Slopes` are derivatives of the field along a direction
(a structural datum: a dip, a normal), whose covariances with the values
and with each other are the kernel's derivatives. `Supports` are averages
of the field over a few support points, each a ball of its own variance,
whose covariances are the expected kernel's (`docs/support.md`). The
functions below take the kind of the neighbourhood's data, and of the rows,
as `kinds_near` and `kinds_rows`; left out, every datum is a plain value and
nothing changes.

Conventions: coordinates arrive already transformed and divided by the
ranges, so distances are in ranges and `kernel.kernelize` applies
directly; the field has variance `variance`; `noise` is a variance. An
empty place in a neighbourhood (fewer data than `n_near`) is marked False
in `present` and takes no part.

`models.NearestGP` is what reaches this; see `docs/subset-conditioning.md`.

References
----------
Vecchia, A. V. (1988). Estimation and model identification for continuous
spatial processes. *Journal of the Royal Statistical Society B* 50(2),
297-312.

Wilson, J. T., Borovitskiy, V., Terenin, A., Mostowsky, P. and Deisenroth,
M. P. (2021). Pathwise conditioning of Gaussian processes. *Journal of
Machine Learning Research* 22(105), 1-47.
"""

__all__ = ["local_moments", "local_draws", "tile_moments", "tile_draws",
           "conditional_log_density", "mixed_moments", "mixed_draws",
           "mixed_log_density", "Slopes", "Supports",
           "lattice_frequencies", "lattice_features",
           "lattice_features_d1", "lattice_features_support"]

import collections as _collections

import numpy as _np
import tensorflow as _tf
from scipy import stats as _stats

import geoml.kernels as _kr
import geoml.latent.network as _network

# the data of a neighbourhood that are not plain values (`_cov`): `tangent`
# `[b, n, d]` the direction of each datum carried through the coordinates'
# transform (so its length is in ranges, and zero for a value) and `flag`
# `[b, n]` 1 for a slope and 0 for a value; and `points` `[b, n, m, d]` the
# support points in ranges, `variance` `[b, n, m, d]` each one's ball in
# squared ranges along each coordinate, `weights` `[b, n, m]` summing to one
# over the points of a datum
Slopes = _collections.namedtuple("Slopes", ["tangent", "flag"])
Supports = _collections.namedtuple("Supports",
                                   ["points", "variance", "weights"])

# the golden ratio's fractional part and the plastic number: the steps of
# the lattices over a circle's angle and over a sphere
_GOLDEN = (_np.sqrt(5.0) - 1.0) / 2.0
_PLASTIC = 1.324717957244746
# how far the proposal's components are tempered: a component of weight p
# is drawn in proportion to p ** _TEMPER, which sends more frequencies to
# the high-rate components, where the data leave the prior uncorrected
_TEMPER = 0.25


def _distance(x, y):
    """Distances `[..., n, m]` between point sets `[..., n, d]` and
    `[..., m, d]`; the square root is kept away from zero so that its
    gradient stays finite on the diagonal."""
    square = _tf.reduce_sum(
        (x[..., :, None, :] - y[..., None, :, :]) ** 2, axis=-1)
    safe = _tf.maximum(square, 1e-30)
    return _tf.where(square > 1e-30, _tf.sqrt(safe), _tf.zeros_like(square))


def _slope_covariance(kernel, x, y, kx, ky):
    """The unit-variance covariance `[..., n, m]` between data that are
    values or slopes (`Slopes`; None is values): with `K = f(r)`, `r` the
    distance, `phi = f'(r) / r` and `psi = (f''(r) - phi) / r ** 2`, `a`
    the slope of `y` along its direction times `x - y`, `b` that of `x`,
    `c` the product of the two directions,

        value-value  f,        value-slope  -phi a,
        slope-value  phi b,    slope-slope  -(psi a b + phi c),

    the same expressions `kernels.Covariance` writes for its own
    derivatives, here on stacks of neighbourhoods. `phi` and `psi` have
    removable singularities at the origin, where `phi` is `f''(0)` and the
    terms that carry `psi` vanish."""
    if kx is None:
        kx = Slopes(_tf.zeros_like(x), _tf.zeros_like(x[..., 0]))
    if ky is None:
        ky = Slopes(_tf.zeros_like(y), _tf.zeros_like(y[..., 0]))
    h = x[..., :, None, :] - y[..., None, :, :]
    r = _distance(x, y)
    first, second = _kr._kernel_derivatives(kernel, r)
    apart = r > 0.0
    safe = _tf.where(apart, r, _tf.ones_like(r))
    phi = _tf.where(apart, first / safe, second)
    psi = _tf.where(apart, (second - phi) / safe ** 2, _tf.zeros_like(r))
    a = _tf.einsum("...nmd,...md->...nm", h, ky.tangent)
    b = _tf.einsum("...nmd,...nd->...nm", h, kx.tangent)
    c = _tf.einsum("...nd,...md->...nm", kx.tangent, ky.tangent)
    value_x = 1.0 - kx.flag[..., :, None]
    value_y = 1.0 - ky.flag[..., None, :]
    return (value_x * value_y * kernel.kernelize(r) - value_x * phi * a
            + value_y * phi * b - psi * a * b - phi * c)


def _support_covariance(kernel, x, y, kx, ky):
    """The unit-variance covariance `[..., n, m]` between data that are
    averages over support points (`Supports`; None is a point): the
    weighted sum over the two data's points of the expected kernel
    (`latent.network._expected_kernel`) of balls of the points' variances,
    the variance of the difference being the two balls' sum, as `BasicGP`
    reads a support's covariance with itself and with other rows."""
    def as_support(z, k):
        if k is not None:
            return k
        return Supports(z[..., :, None, :], _tf.zeros_like(z[..., :, None, :]),
                        _tf.ones_like(z[..., :, None, 0]))
    kx, ky = as_support(x, kx), as_support(y, ky)
    n, m = kx.points.shape[-3], ky.points.shape[-3]
    p, q = kx.points.shape[-2], ky.points.shape[-2]

    def flat(a):
        return _tf.reshape(a, _tf.concat([_tf.shape(a)[:-3], [-1, a.shape[-1]]],
                                         axis=0))
    full = _network._expected_kernel(
        kernel, _tf.ones([kx.points.shape[-1]], _tf.float64),
        flat(kx.points), flat(kx.variance), flat(ky.points),
        flat(ky.variance))
    full = _tf.reshape(full, _tf.concat(
        [_tf.shape(full)[:-2], [n, p, m, q]], axis=0))
    return _tf.einsum("...npmq,...np,...mq->...nm", full, kx.weights,
                      ky.weights)


def _cov(kernel, x, y, kx=None, ky=None):
    """The unit-variance covariance `[..., n, m]` between the data `x`
    `[..., n, d]` and `y` `[..., m, d]` of the kinds `kx` and `ky` (see the
    module's note): the kernel at the distance for plain data."""
    if kx is None and ky is None:
        return kernel.kernelize(_distance(x, y))
    if isinstance(kx, Supports) or isinstance(ky, Supports):
        return _support_covariance(kernel, x, y, kx, ky)
    return _slope_covariance(kernel, x, y, kx, ky)


def _factor(kernel, x_near, noise_near, present, variance, jitter,
            kinds_near=None):
    """The Cholesky factor `[b, n, n]` of each neighbourhood's covariance,
    noise included; an empty place is a unit diagonal entry tied to
    nothing. The jitter is a share of each datum's own variance, which is
    not `variance` for a slope."""
    both = _tf.cast(present[:, :, None] & present[:, None, :], _tf.float64)
    cov = variance * _cov(kernel, x_near, x_near, kinds_near, kinds_near) \
        * both
    there = _tf.cast(present, _tf.float64)
    scale = variance if kinds_near is None \
        else _tf.linalg.diag_part(cov)
    diagonal = there * (noise_near + jitter * scale) + (1.0 - there)
    return _tf.linalg.cholesky(cov + _tf.linalg.diag(diagonal))


def tile_moments(kernel, x_near, y_near, noise_near, present, x_rows,
                 variance=1.0, jitter=1e-9, kinds_near=None, kinds_rows=None):
    """
    The mean and variance of the field at each of a tile's rows, given the
    tile's one neighbourhood: one factorization for all of them.

    Parameters
    ----------
    kernel
        A `geoml.kernels` kernel; only `kernelize` is used.
    x_near
        `[b, n, d]`, each tile's neighbouring data, in ranges.
    y_near
        `[b, n]`, their values, the mean already taken out.
    noise_near
        `[b, n]`, their noise variances.
    present
        `[b, n]` booleans, False at an empty place.
    x_rows
        `[b, m, d]`, the rows of each tile, in ranges.
    variance
        The field's variance.
    jitter
        Added to the diagonal, as a share of each datum's own variance.
    kinds_near, kinds_rows
        The kinds of the neighbouring data and of the rows (`Slopes` or
        `Supports`), None where they are plain values. A slope's or a
        support's `y` and `noise` are its own measurement's.

    Returns
    -------
    mean, variance, weights
        `[b, m]`, `[b, m]` and `[b, m, n]`. The variance is the field's,
        without noise, and is never above the rows' own (`variance`, for a
        value): a datum left out can only raise it. The weights are what
        `tile_draws` takes.
    """
    chol = _factor(kernel, x_near, noise_near, present, variance, jitter,
                   kinds_near)
    there = _tf.cast(present, _tf.float64)
    cross = variance * _cov(kernel, x_rows, x_near, kinds_rows, kinds_near) \
        * there[:, None, :]
    weights = _tf.linalg.matrix_transpose(_tf.linalg.cholesky_solve(
        chol, _tf.linalg.matrix_transpose(cross)))
    mean = _tf.einsum("bmn,bn->bm", weights, y_near * there)
    prior = variance if kinds_rows is None else variance * _tf.linalg.diag_part(
        _cov(kernel, x_rows, x_rows, kinds_rows, kinds_rows))
    var = _tf.maximum(prior - _tf.reduce_sum(weights * cross, axis=2), 0.0)
    return mean, var, weights


def local_moments(kernel, x_near, y_near, noise_near, present, x_rows,
                  variance=1.0, jitter=1e-9, kinds_near=None, kinds_rows=None):
    """
    `tile_moments` with one row to a neighbourhood: `x_rows` is `[b, d]`
    and the three results are `[b]`, `[b]` and `[b, n]`; the row's kind,
    where it has one, is shaped for one row (`[b, 1, ...]`).
    """
    mean, var, weights = tile_moments(
        kernel, x_near, y_near, noise_near, present, x_rows[:, None, :],
        variance, jitter, kinds_near, kinds_rows)
    return mean[:, 0], var[:, 0], weights[:, 0]


def tile_draws(weights, y_near, noise_near, present, prior_rows,
               prior_near, normals_near):
    """
    Realizations at each of a tile's rows: a prior draw corrected on the
    tile's neighbourhood.

    Matheron's rule, `f(x) + a (y - f(X) - e)`, with `a` the kriging
    weights, `f` one draw of the prior at the row and at the neighbours,
    and `e` a draw of the neighbours' noise. `prior_near` and
    `normals_near` are gathered from arrays held per datum, so two tiles
    that share a datum read the same numbers there. The rows of a tile
    share the one correction `y - f(X) - e`, so their joint law is the
    posterior's given the neighbourhood.

    Parameters
    ----------
    weights
        `[b, m, n]`, from `tile_moments`.
    y_near, noise_near, present
        As in `tile_moments`.
    prior_rows
        `[b, m, s]`, the prior draws at the rows.
    prior_near
        `[b, n, s]`, the same draws at the neighbours.
    normals_near
        `[b, n, s]`, standard normals, one per datum and realization.

    Returns
    -------
    `[b, m, s]` realizations of the field, without noise.
    """
    there = _tf.cast(present, _tf.float64)[:, :, None]
    residual = (y_near[:, :, None] - prior_near
                - _tf.sqrt(noise_near)[:, :, None] * normals_near) * there
    return prior_rows + _tf.einsum("bmn,bns->bms", weights, residual)


def local_draws(weights, y_near, noise_near, present, prior_rows,
                prior_near, normals_near):
    """
    `tile_draws` with one row to a neighbourhood: `weights` is `[b, n]`,
    `prior_rows` `[b, s]`, and the result `[b, s]`.
    """
    return tile_draws(weights[:, None, :], y_near, noise_near, present,
                      prior_rows[:, None, :], prior_near,
                      normals_near)[:, 0]


def conditional_log_density(kernel, x_near, y_near, noise_near, present,
                            x_rows, y_rows, noise_rows, variance=1.0,
                            jitter=1e-9, kinds_near=None, kinds_rows=None):
    """
    `log p(y_row | y_near)` for each row: one term of a nearest-neighbour
    likelihood.

    With the neighbourhoods of `geoml.data.neighbours.earlier_nearest` the
    terms of all the data sum to an approximation of the log likelihood,
    exact when every datum's neighbourhood is all the data before it.

    Parameters
    ----------
    kernel, x_near, y_near, noise_near, present, x_rows, variance, jitter,
    kinds_near, kinds_rows
        As in `local_moments`.
    y_rows
        `[b]`, the values at the rows.
    noise_rows
        `[b]`, their noise variances.

    Returns
    -------
    `[b]` log densities.
    """
    mean, var, _ = local_moments(kernel, x_near, y_near, noise_near,
                                 present, x_rows, variance, jitter,
                                 kinds_near, kinds_rows)
    total = var + noise_rows
    return -0.5 * ((y_rows - mean) ** 2 / total + _tf.math.log(total)
                   + _np.log(2.0 * _np.pi))


def _mixed_covariance(kernels, scales, weights, x, y):
    """The covariance `[b, n M, m M]` between the outputs of a linear model
    of coregionalization at the points `x` `[b, n, d]` and `y` `[b, m, d]`,
    in ranges of the first latent: `sum_l w_l w_l^T k_l`, the entries
    ordered point-major (entry `i M + p` is output `p` at point `i`). The
    latents' coordinates are `x * scales[l]`."""
    k = _tf.stack([kernel.kernelize(_distance(x * s, y * s))
                   for kernel, s in zip(kernels, _tf.unstack(scales))])
    c = _tf.einsum("lbnm,pl,ql->bnpmq", k, weights, weights)
    return _tf.reshape(c, [-1, x.shape[1] * weights.shape[0],
                           y.shape[1] * weights.shape[0]])


def _mixed_factor(kernels, scales, weights, x_near, taken, noise, jitter):
    """The Cholesky factor `[b, n M, n M]` of the covariance of a
    neighbourhood's data, noise included, and the mask `[b, n M]` of the
    entries that are there; an empty entry is a unit diagonal term tied to
    nothing."""
    flat = _tf.reshape(taken, [-1, x_near.shape[1] * weights.shape[0]])
    both = flat[:, :, None] * flat[:, None, :]
    cov = _mixed_covariance(kernels, scales, weights, x_near, x_near) * both
    diagonal = flat * (_tf.tile(noise, [x_near.shape[1]]) + jitter) \
        + (1.0 - flat)
    return _tf.linalg.cholesky(cov + _tf.linalg.diag(diagonal)), flat


def _mixed_solve(kernels, scales, weights, x_near, z_near, taken, noise,
                 x_rows, jitter):
    """`mixed_moments`, and the cross-covariance `[b, m M, n M]` of the rows
    with the neighbourhood's entries that are there."""
    chol, flat = _mixed_factor(kernels, scales, weights, x_near, taken,
                               noise, jitter)
    cross = _mixed_covariance(kernels, scales, weights, x_rows, x_near) \
        * flat[:, None, :]
    kriging = _tf.linalg.matrix_transpose(_tf.linalg.cholesky_solve(
        chol, _tf.linalg.matrix_transpose(cross)))
    z = _tf.reshape(z_near * taken, [-1, x_near.shape[1] * weights.shape[0]])
    shape = [-1, x_rows.shape[1], weights.shape[0]]
    mean = _tf.reshape(_tf.einsum("bkn,bn->bk", kriging, z), shape)
    prior = _tf.reduce_sum(weights ** 2, axis=1)
    var = _tf.maximum(
        prior - _tf.reshape(_tf.reduce_sum(kriging * cross, axis=2), shape),
        0.0)
    return mean, var, kriging, cross


def mixed_moments(kernels, scales, weights, x_near, z_near, taken, noise,
                  x_rows, jitter=1e-9):
    """
    The mean and variance of each output at a tile's rows given the tile's
    one neighbourhood, for outputs that are linear mixtures of independent
    unit-variance latent fields: cokriging in a moving neighbourhood.

    Output `p` is `sum_l weights[p, l] g_l` with `g_l` a Gaussian process of
    kernel `kernels[l]` of the coordinates `x * scales[l]`, plus noise of
    variance `noise[p]` at a datum. Every output is a datum's possible
    value: `taken` says which of them are there.

    Parameters
    ----------
    kernels
        `L` `geoml.kernels` kernels; only `kernelize` is used.
    scales
        `[L, d]`, what multiplies the coordinates for each latent.
    weights
        `[M, L]`.
    x_near
        `[b, n, d]`, the neighbouring locations.
    z_near
        `[b, n, M]`, their values, with anything where `taken` is False.
    taken
        `[b, n, M]` floats, 1 where the datum has a value of the output
        and is in the neighbourhood, 0 elsewhere.
    noise
        `[M]`, the noise variance of each output.
    x_rows
        `[b, m, d]`, the rows.
    jitter
        Added to the neighbours' diagonal.

    Returns
    -------
    mean, variance, kriging
        `[b, m, M]`, `[b, m, M]` and `[b, m M, n M]`. The variance is the
        field's, without noise. The kriging weights are what `mixed_draws`
        takes.
    """
    mean, var, kriging, _ = _mixed_solve(
        kernels, scales, weights, x_near, z_near, taken, noise, x_rows,
        jitter)
    return mean, var, kriging


def mixed_draws(kriging, z_near, taken, noise, prior_rows, prior_near,
                normals_near):
    """
    Realizations of the outputs at a tile's rows by Matheron's rule on the
    joint neighbourhood: the prior draw of every output at the rows plus the
    kriging weights times `z - f(X) - e`, the same correction for all the
    outputs, so that the cross-covariance of the draws is the model's.

    Parameters
    ----------
    kriging
        `[b, m M, n M]`, from `mixed_moments`.
    z_near, taken, noise
        As in `mixed_moments`.
    prior_rows
        `[b, m, M, s]`, the prior draws of the outputs at the rows.
    prior_near, normals_near
        `[b, n, M, s]`, the prior draws at the neighbours, and standard
        normals, one per datum, output and realization.

    Returns
    -------
    `[b, m, M, s]`, without noise.
    """
    residual = (z_near[..., None] - prior_near
                - _tf.sqrt(noise)[None, None, :, None] * normals_near) \
        * taken[..., None]
    n_out = _tf.shape(prior_rows)[2]
    flat = _tf.reshape(residual, [-1, _tf.shape(residual)[1] * n_out,
                                  _tf.shape(residual)[3]])
    correction = _tf.einsum("bkn,bns->bks", kriging, flat)
    return prior_rows + _tf.reshape(correction, _tf.shape(prior_rows))


def mixed_log_density(kernels, scales, weights, x_near, z_near, taken, noise,
                      x_row, z_row, there, jitter=1e-9):
    """
    `log p(z_row | z_near)` for each row: one term of the nearest-neighbour
    likelihood of outputs that are linear mixtures of latent fields, the
    row's own outputs given jointly (`mixed_moments` for the model).

    Parameters
    ----------
    kernels, scales, weights, x_near, z_near, taken, noise, jitter
        As in `mixed_moments`.
    x_row
        `[b, d]`.
    z_row
        `[b, M]`, the row's values, anything where `there` is 0.
    there
        `[b, M]` floats, 1 for each output the row has a value of.

    Returns
    -------
    `[b]` log densities of the values the row has. A row with no value of
    any output has the density one.
    """
    mean, _, kriging, cross = _mixed_solve(
        kernels, scales, weights, x_near, z_near, taken, noise,
        x_row[:, None], jitter)
    cov = _tf.matmul(weights, weights, transpose_b=True) \
        - _tf.matmul(kriging, cross, transpose_b=True)
    both = there[:, :, None] * there[:, None, :]
    cov = (cov + _tf.linalg.diag(noise)) * both \
        + _tf.linalg.diag(1.0 - there)
    chol = _tf.linalg.cholesky(cov)
    residual = ((z_row - mean[:, 0]) * there)[:, :, None]
    quad = _tf.reduce_sum(residual * _tf.linalg.cholesky_solve(chol, residual),
                          axis=[1, 2])
    logdet = 2.0 * _tf.reduce_sum(
        _tf.math.log(_tf.linalg.diag_part(chol)), axis=1)
    return -0.5 * (quad + logdet
                   + _tf.reduce_sum(there, axis=1) * _np.log(2.0 * _np.pi))


def _modulus(rates, share, u, dim):
    """The modulus at which a share `u` of a mixture's frequencies lie
    below: component q has squared modulus `2 rates[q]` times a chi-square
    of `dim` degrees, and the mixture's distribution is inverted by
    bisection in the logarithm."""
    lo = _np.full(len(u), -14.0)
    hi = _np.full(len(u), 14.0)
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        above = _stats.chi2.sf(
            _np.multiply.outer(_np.exp(2.0 * mid), 0.5 / rates), dim) @ share
        inside = above > 1.0 - u
        lo, hi = _np.where(inside, mid, lo), _np.where(inside, hi, mid)
    return _np.exp(0.5 * (lo + hi))


def _log_density(rates, share, modulus, dim):
    """The log density of a mixture's frequency vector at a modulus."""
    terms = (_np.log(share) - 0.5 * dim * _np.log(4.0 * _np.pi * rates)
             - _np.multiply.outer(modulus ** 2, 0.25 / rates))
    peak = terms.max(axis=1, keepdims=True)
    return peak[:, 0] + _np.log(_np.exp(terms - peak).sum(axis=1))


def _directions(count, dim, rng):
    """Unit vectors `[count, dim]` spread evenly: a golden-angle lattice
    on the circle, a plastic-number lattice on the sphere under a random
    rotation, and independent draws in more dimensions."""
    j = _np.arange(count)
    if dim == 1:
        return _np.ones((count, 1))
    if dim == 2:
        angle = 2.0 * _np.pi * ((rng.uniform() + j * _GOLDEN) % 1.0)
        return _np.stack([_np.cos(angle), _np.sin(angle)], axis=1)
    if dim == 3:
        z = 1.0 - 2.0 * ((rng.uniform() + j / _PLASTIC) % 1.0)
        azimuth = 2.0 * _np.pi * ((rng.uniform() + j / _PLASTIC ** 2) % 1.0)
        flat = _np.sqrt(1.0 - z ** 2)
        d = _np.stack([flat * _np.cos(azimuth), flat * _np.sin(azimuth), z],
                      axis=1)
        q, r = _np.linalg.qr(rng.standard_normal((3, 3)))
        return d @ (q * _np.sign(_np.diag(r))).T
    d = rng.standard_normal((count, dim))
    return d / _np.linalg.norm(d, axis=1, keepdims=True)


def lattice_frequencies(rates, weights, dim, count, seed, temper=_TEMPER):
    """
    Frequencies and their weights for a kernel that is a mixture of
    Gaussians, `sum_q weights[q] exp(-rates[q] d ** 2)` of the distance in
    ranges (`geoml.latent.network._kernel_components` gives the mixture).

    Three choices set these apart from independent draws from the
    kernel's spectrum, each measured on the increments of realizations
    near data, which is where independent draws fail (errors of 10-30% at
    1 024 features, against 1-2%):

    - the frequencies come from a heavier-tailed proposal, the mixture
      with its weights raised to `temper`, and carry importance weights
      that keep the kernel right on average;
    - their moduli are stratified, one in each of `count` equal shares of
      the proposal;
    - their directions follow a lattice (`dim` up to 3).

    Parameters
    ----------
    rates, weights
        The mixture's components.
    dim
        The number of coordinates.
    count
        The number of frequencies; `lattice_features` makes two features
        of each.
    seed
        Integers that seed the stratified draws and the lattice's
        rotation. The same seed gives the same frequencies.
    temper
        1 draws from the kernel's own spectrum; smaller values favour the
        high frequencies.

    Returns
    -------
    frequencies, amplitudes
        `(count, dim)` and `(count,)` NumPy arrays; the amplitudes sum to
        `sum(weights)`.
    """
    rates = _np.asarray(rates, dtype=float).reshape(-1)
    weights = _np.asarray(weights, dtype=float).reshape(-1)
    keep = weights > 0
    rates, weights = rates[keep], weights[keep]
    rng = _np.random.Generator(_np.random.Philox(
        [abs(int(s)) for s in _np.atleast_1d(seed)]))
    share = weights / weights.sum()
    proposal = share ** temper
    proposal = proposal / proposal.sum()
    u = (_np.arange(count) + rng.uniform(size=count)) / count
    modulus = _modulus(rates, proposal, u, dim)
    log_ratio = (_log_density(rates, share, modulus, dim)
                 - _log_density(rates, proposal, modulus, dim))
    ratio = _np.exp(log_ratio - log_ratio.max())
    amplitudes = weights.sum() * ratio / ratio.sum()
    return modulus[:, None] * _directions(count, dim, rng), amplitudes


def lattice_features(points, frequencies, amplitudes, constant=0.0):
    """
    The features of `lattice_frequencies` at points `[..., p, d]` in
    ranges: a cosine and a sine of each frequency, scaled so that the
    product of two points' features approximates the kernel between them.
    Cosine-sine pairs rather than a cosine with a random phase: a phase
    adds an error to the covariance that no choice of frequencies removes.

    Returns
    -------
    `[..., p, 2 count]`, or one column more when the kernel has a
    `constant` part.
    """
    frequencies = _tf.convert_to_tensor(frequencies, _tf.float64)
    scale = _tf.sqrt(_tf.convert_to_tensor(amplitudes, _tf.float64))
    phase = _tf.linalg.matmul(points, frequencies, transpose_b=True)
    columns = [scale * _tf.cos(phase), scale * _tf.sin(phase)]
    if constant:
        columns.append(_tf.sqrt(_tf.cast(constant, _tf.float64))
                       * _tf.ones_like(phase[..., :1]))
    return _tf.concat(columns, axis=-1)


def lattice_features_support(points, variance, weights, frequencies,
                             amplitudes, constant=0.0):
    """
    The features of a support's average of the field: the weighted sum over
    its points of the features of a point that is a ball, which is the
    features at the point times `exp(-w' V w / 2)` for a frequency `w` and
    the ball's variance `V` along each coordinate (the expectation of a
    cosine and of a sine over a Gaussian). A product of two supports'
    features is then the weighted sum of the expected kernel over their
    points, with the two balls' variances added, which is `Supports`'
    covariance.

    Parameters
    ----------
    points, variance
        `[m, p, d]`, the support points and their balls, in ranges.
    weights
        `[m, p]`.
    frequencies, amplitudes, constant
        As in `lattice_features`.

    Returns
    -------
    `[m, 2 count]`, or one column more where the kernel has a `constant`
    part.
    """
    frequencies = _tf.convert_to_tensor(frequencies, _tf.float64)
    scale = _tf.sqrt(_tf.convert_to_tensor(amplitudes, _tf.float64))
    phase = _tf.einsum("mpd,kd->mpk", points, frequencies)
    decay = _tf.exp(-0.5 * _tf.einsum("mpd,kd->mpk", variance,
                                      frequencies ** 2))
    w = weights[:, :, None] * decay
    columns = [scale * _tf.reduce_sum(w * _tf.cos(phase), axis=1),
               scale * _tf.reduce_sum(w * _tf.sin(phase), axis=1)]
    if constant:
        columns.append(_tf.sqrt(_tf.cast(constant, _tf.float64))
                       * _tf.reduce_sum(weights, axis=1, keepdims=True))
    return _tf.concat(columns, axis=-1)


def lattice_features_d1(points, tangents, frequencies, amplitudes,
                        constant=0.0):
    """
    The derivative of `lattice_features` along a direction at each point,
    for the field's slope where a directional datum measures it.

    Parameters
    ----------
    points
        `[m, d]`, in ranges.
    tangents
        `[m, d]`, each point's direction already carried through the
        coordinates' transform (`kernels._transform_jvp`), so that its
        length is in ranges.
    frequencies, amplitudes, constant
        As in `lattice_features`.

    Returns
    -------
    `[m, 2 count]`, or one column more, of zeros, when the kernel has a
    `constant` part.
    """
    frequencies = _tf.convert_to_tensor(frequencies, _tf.float64)
    scale = _tf.sqrt(_tf.convert_to_tensor(amplitudes, _tf.float64))
    phase = _tf.linalg.matmul(points, frequencies, transpose_b=True)
    slope = _tf.linalg.matmul(tangents, frequencies, transpose_b=True)
    columns = [-scale * _tf.sin(phase) * slope,
               scale * _tf.cos(phase) * slope]
    if constant:
        columns.append(_tf.zeros_like(phase[..., :1]))
    return _tf.concat(columns, axis=-1)
