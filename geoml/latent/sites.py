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
The nodes of the per-datum site model, and what it measures of a
neighbourhood.

`models`' `SiteVGP` takes a tree of these as `VGPNetwork` takes one of
`geoml.latent.network`'s, and is written to be read the same way: a root
that reads the locations, a latent node that is a Gaussian process on them.
They differ in what the Gaussian process is conditioned on. `BasicGP`
holds inducing points and a variational state for each; `SiteGP` holds
nothing of the kind: the model conditions every location on the data
nearest it (`geoml.latent.nearest`), so the node is a kernel, the ranges
that scale the coordinates to it, and nothing else. The nodes are not for
`VGPNetwork`, which would ask them for inducing points they do not have.

See `docs/subset-conditioning.md`.
"""

__all__ = ["SiteInput", "SiteGP", "neighbour_radius", "site_moments",
           "site_targets", "expected_log_lik", "site_step", "SITE_FLOOR"]

import numpy as _np
import tensorflow as _tf
from scipy import spatial as _spatial

import geoml.data as _data
import geoml.kernels as _kr
import geoml.likelihood as _lk
import geoml.parameter as _gpr
import geoml.transform as _tr
from geoml.latent import nearest as _nearest
from geoml.latent import network as _network

# the smallest site precision of a log-concave likelihood: a site that
# carries no information is held here, not at zero, so that its
# pseudo-observation `eta / lam` stays defined
SITE_FLOOR = 1e-8


class SiteInput(_network._RootLatentVariable):
    """
    Root of a site model: the data's coordinates, transformed.

    The role of `BasicInput`, with the data themselves where it has
    inducing points: the model conditions on the data, so there is no set
    of points to choose.
    """
    def __init__(self, data: "_data.PointData",
                 transform: "_tr._Transform | None" = None,
                 fix_transform: bool = False, name: "str | None" = None):
        """
        Initializer for SiteInput.

        Parameters
        ----------
        data
            The `PointData` object the model is built on, which sets the
            limits of the transform's parameters.
        transform
            An object from the `transform` module that carries the
            coordinates to the space the kernel reads; the identity if left
            out.
        fix_transform : bool
            Whether to fix the transform's parameters, which then stay as
            given during training.
        name : str
            A name for this node, shown in the printed network and accepted
            by `get_node`. Numbered automatically if omitted.
        """
        super().__init__(name=name)
        if transform is None:
            transform = _tr.Identity()
        self._size = transform(_np.ones([1, data.n_dim])).shape[1]
        self.transform = self._register(transform)
        if fix_transform:
            for parameter in self.transform.all_parameters:
                parameter.fix()
        self.transform.set_limits(data)


class SiteGP(_network._FunctionalLatentVariable):
    """
    Gaussian process node of a site model.

    A zero-mean field of unit variance and the covariance `kernel` of the
    distance between locations in ranges: the root's transform, then each
    coordinate divided by `ranges`. Its variance is fixed at one, as a
    `BasicGP`'s is; the scale of the data is the likelihood's warping and
    its noise. The ranges start at one and lie between 1e-6 and 10, as in
    `BasicGP`: either the root's transform brings the coordinates to a scale
    of order one, or the ranges are held (`fix_range`) and the transform,
    an `Isotropic` or an `Anisotropy`, carries the scale. Not a node of
    `VGPNetwork`.
    """
    _GAUSSIAN = True

    def __init__(self, parent: "SiteInput", size: int = 1,
                 kernel: "_kr._Kernel | None" = None,
                 fix_range: bool = False, isotropic: bool = False,
                 name: "str | None" = None):
        """
        Initializer for SiteGP.

        Parameters
        ----------
        parent
            Parent node, a `SiteInput`.
        size
            Number of output latent variables; one, until the model takes
            several (design record, step V4).
        kernel
            A `kernels` kernel that is a function of the distance alone
            (the model refuses the others). A fresh `Matern32` if omitted:
            the Gaussian kernel, `BasicGP`'s default, is not served by
            neighbourhoods.
        fix_range : bool
            Whether to hold every range at one.
        isotropic : bool
            If `True`, one range for all the input dimensions.
        name : str
            A name for this node, shown in the printed network and accepted
            by `get_node`. Numbered automatically if omitted.
        """
        if size != 1:
            raise NotImplementedError(
                "SiteGP: a node of %r latent variables; the site model "
                "serves one latent variable until step V4 of "
                "docs/subset-conditioning.md" % (size,))
        if not isinstance(parent, SiteInput):
            raise ValueError("SiteGP: the parent must be a SiteInput, got %s"
                             % type(parent).__name__)
        super().__init__(parent, name=name)
        self._size = size
        if kernel is None:
            kernel = _kr.Matern32()
        self.kernel = self._register(kernel)
        shape = [1, 1, 1] if isotropic else [1, 1, parent.size]
        self._add_parameter(
            "ranges",
            _gpr.PositiveParameter(
                _np.ones(shape), _np.ones(shape) * 1e-6,
                _np.ones(shape) * 10, fixed=fix_range))

    def in_ranges(self, x):
        """The locations `x` `[n, d]` in ranges of the kernel `[n, d']`: the
        root's transform, then each coordinate over its range."""
        return self.root.transform(x) \
            / self.parameters["ranges"].get_value()[0]


def neighbour_radius(x, n_near):
    """
    The median over the rows of the distance to the `n_near`-th nearest
    other row.

    A neighbourhood of `n_near` data reaches this far: in ranges, if `x`
    is, and so how much of the kernel's reach it covers. It is a measure of
    the data's density against the range, whatever the model.

    Parameters
    ----------
    x
        `[n, d]`, locations in ranges.
    n_near
        The neighbourhood's size; at most `n - 1` is used.

    Returns
    -------
    float
        In the units of `x`.
    """
    if int(n_near) < 1:
        raise ValueError("n_near must be at least 1, got %r" % (n_near,))
    k = min(int(n_near), len(x) - 1)
    return float(_np.median(_spatial.cKDTree(x).query(x, k=k + 1)[0][:, -1]))


def site_moments(kernel, x_near, lam_near, eta_near, present, x_rows,
                 variance=1.0, jitter=1e-9, signed=False):
    """
    The mean and variance of the field at each of a tile's rows, given the
    sites of the tile's one neighbourhood: the local marginal of the
    site model.

    A site is a precision `lam` and a natural mean `eta`: the datum's
    contribution `exp(eta f - lam f^2 / 2)` to the posterior. With the
    neighbours' covariance `K` and `W = diag(sqrt(lam))`, `B = I + W K W`,
    the posterior mean at a row with cross covariance `k` is
    `k (eta - W B^-1 W K eta)` and its variance
    `k_rr - |L^-1 W k|^2`, `L L' = B`: one Cholesky factor of a matrix
    that is positive definite whatever the sites, as long as `lam >= 0`.
    A site of zero precision takes no part, which is where every site
    starts. With `lam > 0` this is the conditioning of `tile_moments` on the
    pseudo-observations `eta / lam` of noise `1 / lam`, and the weights
    that returns are `tile_draws`'s.

    Parameters
    ----------
    kernel
        A `geoml.kernels` kernel; only `kernelize` is used.
    x_near
        `[b, n, d]`, each tile's neighbouring data, in ranges.
    lam_near, eta_near
        `[b, n]`, their sites' precisions and natural means.
    present
        `[b, n]` booleans, False at an empty place.
    x_rows
        `[b, m, d]`, the rows of each tile, in ranges.
    variance
        The field's variance.
    jitter
        Added to the covariance's diagonal, as a share of `variance`.
    signed
        Allow negative `lam` (a likelihood that is not log-concave): the
        factorization is then that of `I + L' diag(lam) L`, `L L' = K`,
        which is positive definite while the sites' posterior is; when it
        is not, the factor is NaN and so are the results of that batch row.

    Returns
    -------
    mean, variance, weights
        `[b, m]`, `[b, m]` and `[b, m, n]`. The variance is never below
        zero. The weights multiply `eta / lam`, and are None where `signed`.
    """
    there = _tf.cast(present, _tf.float64)
    both = there[:, :, None] * there[:, None, :]
    cov = variance * kernel.kernelize(
        _nearest._distance(x_near, x_near)) * both
    cov = cov + _tf.linalg.diag(there * jitter * variance)
    cross = variance * kernel.kernelize(
        _nearest._distance(x_rows, x_near)) * there[:, None, :]
    lam = lam_near * there
    eta = eta_near * there
    eye = _tf.eye(int(x_near.shape[1]), batch_shape=[_tf.shape(x_near)[0]],
                  dtype=_tf.float64)
    if signed:
        chol_k = _tf.linalg.cholesky(cov + _tf.linalg.diag(1.0 - there))
        inner = eye + _tf.linalg.matmul(
            chol_k, lam[:, :, None] * chol_k, transpose_a=True)
        chol_c = _tf.linalg.cholesky(inner)
        back = _tf.einsum("bji,bj->bi", chol_k, eta)
        a = eta - lam * _tf.einsum("bij,bj->bi", chol_k, _tf.squeeze(
            _tf.linalg.cholesky_solve(chol_c, back[:, :, None]), 2))
        mean = _tf.einsum("bmn,bn->bm", cross, a)
        reduced = _tf.linalg.triangular_solve(chol_c, _tf.linalg.matmul(
            chol_k, lam[:, :, None] * _tf.linalg.matrix_transpose(cross),
            transpose_a=True))
        var = variance - (_tf.einsum("bmn,bn->bm", cross ** 2, lam)
                          - _tf.reduce_sum(reduced ** 2, axis=1))
        return mean, _tf.maximum(var, 0.0), None
    w = _tf.sqrt(lam)
    chol = _tf.linalg.cholesky(eye + w[:, :, None] * cov * w[:, None, :])
    wcross = w[:, :, None] * _tf.linalg.matrix_transpose(cross)
    solved = _tf.linalg.cholesky_solve(chol, _tf.concat(
        [(w * _tf.einsum("bij,bj->bi", cov, eta))[:, :, None], wcross],
        axis=2))
    a = eta - w * solved[:, :, 0]
    mean = _tf.einsum("bmn,bn->bm", cross, a)
    var = variance - _tf.reduce_sum(wcross * solved[:, :, 1:], axis=1)
    weights = _tf.linalg.matrix_transpose(w[:, :, None] * solved[:, :, 1:])
    return mean, _tf.maximum(var, 0.0), weights


def _closed_form(likelihood, y, m, v):
    """`d ell / d m` and `d ell / d v` of `ell(m, v) = E log p(y | f)`,
    `f ~ N(m, v)`, for the likelihoods whose log-density has a kink:
    Laplace, Huber and epsilon-insensitive. `y` is on the latent scale.

    By Bonnet's theorem `d ell / d v = 1/2 E[(log p)'']`, which at a kink is
    a Dirac delta of known weight, so that the answer is a normal density
    or a normal cdf of the distance to the kinks; and `d ell / d m =
    E[(log p)']`, a normal cdf and a truncated moment. Written in
    TensorFlow, so that it carries gradients (to `m` and `v` through
    the cdfs) where a caller wants them.
    """
    sd = _tf.sqrt(v)
    cdf = lambda x: 0.5 * _tf.math.erfc(-x / _np.sqrt(2.0))
    pdf = lambda x: _tf.exp(-0.5 * x ** 2) / _np.sqrt(2.0 * _np.pi)

    def value(name):
        return likelihood.parameters[name].get_value()[0, 0, 0]
    if isinstance(likelihood, _lk.Laplace):
        scale = value("scale")
        delta = (m - y) / sd
        return (-(2.0 * cdf(delta) - 1.0) / scale,
                -pdf(delta) / (sd * scale))
    if isinstance(likelihood, _lk.Huber):
        scale, reach = value("std"), value("threshold") * value("std")
    else:
        rate, reach = value("c_rate"), value("epsilon")
    alpha, beta = (y - reach - m) / sd, (y + reach - m) / sd
    outside = (1.0 - cdf(beta)) - cdf(alpha)
    if isinstance(likelihood, _lk.Huber):
        inside = (m - y) * (cdf(beta) - cdf(alpha)) \
            - sd * (pdf(beta) - pdf(alpha))
        return (-inside / scale ** 2 - reach / scale ** 2 * outside,
                -(cdf(beta) - cdf(alpha)) / (2.0 * scale ** 2))
    return (-rate * outside,
            -0.5 * rate * (pdf(beta) + pdf(alpha)) / sd)


_CLOSED_FORM = (_lk.Laplace, _lk.Huber, _lk.EpsilonInsensitive)
# the likelihoods whose log-density is concave in the latent value: a site's
# precision is then never below zero
LOG_CONCAVE = (_lk.Bernoulli,) + _CLOSED_FORM


def site_targets(likelihood, y, m, v):
    """
    What the site step reads of the likelihood at the local marginals:
    `g = d ell / d m` and `d ell / d v` of
    `ell_i(m, v) = E_{N(m, v)} log p(y_i | f)`.

    The Bernoulli (probit) and Student-t expectations are the likelihood's
    own `log_lik`, by 64-node Gauss-Hermite quadrature, differentiated by
    autodiff, which is exact for them. Laplace, Huber and epsilon-
    insensitive have a kink in the density, where the quadrature's
    derivative in `v` is wrong, so their
    derivatives are the closed forms of `_closed_form`.

    Parameters
    ----------
    likelihood
        A `geoml.likelihood` likelihood of one component.
    y
        `[n, 1]`, the measurements as the variable holds them.
    m, v
        `[n]`, the means and variances to take the expectation at.

    Returns
    -------
    g, dv
        `[n]` and `[n]`.
    """
    if isinstance(likelihood, _CLOSED_FORM):
        likelihood.warping.refresh()
        return _closed_form(likelihood, likelihood.warping.forward(y)[0][:, 0],
                            m, v)
    with _tf.GradientTape() as tape:
        tape.watch([m, v])
        total = likelihood.log_lik(m[:, None], v[:, None], y,
                                   _tf.ones_like(y))
    g, dv = tape.gradient(total, [m, v])
    return g, dv


def expected_log_lik(likelihood, y, m, v):
    """
    `sum_i ell_i(m_i, v_i)`, a scalar whose gradient in `m` and `v` is
    `site_targets`'s: the likelihood's `log_lik` where that is
    differentiable, and for the kinked ones its value with the closed-form
    derivatives (the likelihood's own parameters get none).

    Parameters
    ----------
    likelihood, y, m, v
        As in `site_targets`.
    """
    total = likelihood.log_lik(m[:, None], v[:, None], y, _tf.ones_like(y))
    if not isinstance(likelihood, _CLOSED_FORM):
        return total
    g, dv = site_targets(likelihood, y, _tf.stop_gradient(m),
                         _tf.stop_gradient(v))
    return _tf.stop_gradient(total) \
        + _tf.reduce_sum(_tf.stop_gradient(g) * (m - _tf.stop_gradient(m))) \
        + _tf.reduce_sum(_tf.stop_gradient(dv) * (v - _tf.stop_gradient(v)))


def site_step(lam, eta, m, g, dv, damping=0.5, signed=False):
    """
    One damped step of the sites towards the fixed point of the
    conditional-variational-inference (natural-gradient) updates: with
    `h = -2 d ell / d v`,
    `lam <- (1 - b) lam + b h` and `eta <- (1 - b) eta + b (g + h m)`,
    `b` the damping. Each site is moved from its local marginal `(m, v)`
    alone, so a sweep over many sites is one batch.

    Parameters
    ----------
    lam, eta
        `[n]`, the sites.
    m
        `[n]`, the local means.
    g, dv
        `[n]`, `site_targets`'s.
    damping
        `b`, in `(0, 1]`.
    signed
        Leave a negative precision as it comes; otherwise it is held at
        `SITE_FLOOR`.

    Returns
    -------
    lam, eta
        `[n]`, the new sites.
    """
    h = -2.0 * dv
    new_lam = (1.0 - damping) * lam + damping * h
    new_eta = (1.0 - damping) * eta + damping * (g + h * m)
    if not signed:
        new_lam = _tf.maximum(new_lam, SITE_FLOOR)
    return new_lam, new_eta
