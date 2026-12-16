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

__all__ = ["SiteInput", "SiteGP", "SiteMixing", "neighbour_radius",
           "site_moments", "gram_moments", "gram_row_moments", "second_moment_rows",
           "parent_law",
           "expected_gram", "gram_log_density", "site_targets",
           "expected_log_lik", "indicator_targets", "site_step", "SITE_FLOOR"]

import types as _types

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

    A second layer is built as `VGPNetwork`'s is: a `SiteGP` `inner` on the
    `SiteInput` `root`, and a child `SiteGP(Concatenate(root, inner))` on
    the coordinates and the inner node's output together. Its `ranges` then
    hold one more value than the root has dimensions (one shared value if
    isotropic), the last of them the range of the inner node's output. The
    child reads the coordinates, which is what localises it (`SiteVGP`, "A
    second layer"); a child on the inner node's output alone is not built.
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
            Parent node, a `SiteInput`; or, for a second layer, a
            `geoml.latent.Concatenate` of a `SiteInput` and a `SiteGP` that
            reads it.
        size
            Number of output latent variables: one, or, for a categorical
            variable, the number of its categories, as in `BasicGP`. The
            latents are independent, with one kernel and one set of ranges
            between them; a site model of them is `SiteVGP`'s indicator
            likelihoods. Not for a second layer.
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
        if int(size) != size or size < 1:
            raise ValueError("SiteGP: size must be an integer of at least "
                             "1, got %r" % (size,))
        deep = isinstance(parent, _network.Concatenate)
        if deep and size != 1:
            raise NotImplementedError(
                "SiteGP: a second layer of %r latent variables; the "
                "second layer serves one (step V4 of "
                "docs/subset-conditioning.md)" % (size,))
        if deep:
            joined = parent.parents
            if len(joined) != 2 or not isinstance(joined[0], SiteInput) \
                    or not isinstance(joined[1], SiteGP) \
                    or joined[1].deep or joined[1].parent is not joined[0] \
                    or joined[1].size != 1:
                raise ValueError(
                    "SiteGP: a second layer reads Concatenate(root, inner), "
                    "the SiteInput and a SiteGP of one layer that reads it; "
                    "got Concatenate of %s" % ", ".join(
                        type(p).__name__ for p in joined))
        elif not isinstance(parent, SiteInput):
            raise ValueError("SiteGP: the parent must be a SiteInput (or a "
                             "Concatenate of one and a SiteGP), got %s"
                             % type(parent).__name__)
        super().__init__(parent, name=name)
        self.deep = deep
        self.inner = parent.parents[1] if deep else None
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
        root's transform, then each coordinate over its range. A second
        layer's are the coordinates alone, over their ranges: where its
        neighbourhoods are found."""
        if self.deep:
            return self.root.transform(x) / self.parameters[
                "ranges"].get_value()[0][:, :self.root.size]
        return self.root.transform(x) \
            / self.parameters["ranges"].get_value()[0]

    def parent_range(self):
        """The range of the inner node's output, a scalar: the last of a
        second layer's `ranges`."""
        return self.parameters["ranges"].get_value()[0, 0, -1]


class SiteMixing(_network._Operation):
    """
    Linear mixing of independent `SiteGP` latents into several outputs.

    The linear model of coregionalization: output `p` is `sum_l w[p, l]
    g_l`, `g_l` the `l`-th latent (a zero-mean field of unit variance with
    a kernel and ranges of its own) and `w` a learned weight matrix of
    shape `[size, number of latents]`. Two outputs that lean on a latent in
    common are correlated through it. The node is the leaf of a
    `CoregionalGP` (`site_models`): one output for each of its variables.
    Not a node of `VGPNetwork`, whose `Linear` it resembles.

    The weights start near `1 / sqrt(L)` and are free (bounded by 10 in
    absolute value); the sign of a latent is not identified, so a column
    may come out negated. The coordinates a neighbourhood is searched in
    are the root's, over the smallest range of the latents along each axis
    (`in_ranges`).
    """
    _GAUSSIAN = True

    def __init__(self, *latents: "SiteGP", size: int,
                 name: "str | None" = None):
        """
        Initializer for SiteMixing.

        Parameters
        ----------
        latents
            The `SiteGP` nodes to mix, each of one latent variable, none a
            second layer, all on one `SiteInput`.
        size
            The number of outputs.
        name : str
            A name for this node, shown in the printed network and accepted
            by `get_node`. Numbered automatically if omitted.
        """
        if int(size) != size or size < 1:
            raise ValueError("SiteMixing: size must be an integer of at "
                             "least 1, got %r" % (size,))
        for node in latents:
            if not isinstance(node, SiteGP) or node.deep or node.size != 1:
                raise ValueError(
                    "SiteMixing mixes SiteGP nodes of one latent variable "
                    "that read the SiteInput directly; got %s" % (
                        type(node).__name__ if not isinstance(node, SiteGP)
                        else "a SiteGP of size %d%s" % (
                            node.size, " in a second layer"
                            if node.deep else "")))
        if len({id(node) for node in latents}) != len(latents):
            raise ValueError("SiteMixing: a latent is given twice")
        super().__init__(*latents, name=name)
        if not self.same_root:
            raise ValueError("SiteMixing: the latents must read one "
                             "SiteInput")
        self._size = int(size)
        rng = _np.random.Generator(_np.random.Philox(
            [self._size, len(latents)]))
        start = (1.0 + 0.3 * rng.standard_normal(
            [self._size, len(latents)])) / _np.sqrt(len(latents))
        self._add_parameter(
            "weights",
            _gpr.RealParameter(start, -10.0 * _np.ones_like(start),
                               10.0 * _np.ones_like(start)))

    def ranges(self):
        """The ranges of the latents, `[L, d]`, one row each."""
        ones = _tf.ones([1, self.root.size], _tf.float64)
        return _tf.concat([node.parameters["ranges"].get_value()[0] * ones
                           for node in self.parents], axis=0)

    def scales(self):
        """What multiplies `in_ranges` to give each latent's own
        coordinates, `[L, d]`: the smallest range over the latent's."""
        ranges = self.ranges()
        return _tf.reduce_min(ranges, axis=0)[None] / ranges

    def in_ranges(self, x):
        """The locations `x` `[n, d]` in the unit the neighbourhoods are
        searched in `[n, d']`: the root's transform, each coordinate over
        the smallest range of the latents along it."""
        return self.root.transform(x) / _tf.reduce_min(self.ranges(), axis=0)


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
    return gram_moments(cov, cross, variance, lam_near, eta_near, there,
                        signed)


def gram_moments(cov, cross, kdiag, lam_near, eta_near, there, signed=False):
    """
    `site_moments` from the covariances themselves, for a covariance that
    is not a kernel of the distance: the second layer's expected kernel.

    Parameters
    ----------
    cov
        `[b, n, n]`, the neighbouring data's covariance, zero at an empty
        place and with the jitter on the diagonal.
    cross
        `[b, m, n]`, the rows' covariance with the neighbours, zero at an
        empty place.
    kdiag
        `[b, m]` (or a scalar), the rows' prior variance.
    lam_near, eta_near
        `[b, n]`, the neighbours' sites.
    there
        `[b, n]` float, 1 where a neighbour is present, else 0.
    signed
        As in `site_moments`.

    Returns
    -------
    mean, variance, weights
        As `site_moments`.
    """
    lam = lam_near * there
    eta = eta_near * there
    eye = _tf.eye(int(cov.shape[1]), batch_shape=[_tf.shape(cov)[0]],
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
        var = kdiag - (_tf.einsum("bmn,bn->bm", cross ** 2, lam)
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
    var = kdiag - _tf.reduce_sum(wcross * solved[:, :, 1:], axis=1)
    weights = _tf.linalg.matrix_transpose(w[:, :, None] * solved[:, :, 1:])
    return mean, _tf.maximum(var, 0.0), weights


def parent_law(kernel, x_points, x_sites, lam_sites, eta_sites, present,
               variance=1.0, jitter=1e-9):
    """
    The joint Gaussian law of a field at some points, given sites: the
    second layer's parent, solved afresh on the points a neighbourhood
    needs.

    With the sites' covariance `K`, `W = diag(sqrt(lam))` and
    `B = I + W K W`, the mean at the points is `k (eta - W B^-1 W K eta)`
    and the covariance `K_pp - (W k')' B^-1 (W k')`, the algebra of
    `site_moments` with every covariance of the points among themselves
    kept, not only their variances. The points need not be among the sites.

    Parameters
    ----------
    kernel
        The parent's kernel; only `kernelize` is used.
    x_points
        `[b, q, d]`, the points, in the parent's ranges.
    x_sites
        `[b, g, d]`, the sites' locations, in the parent's ranges.
    lam_sites, eta_sites
        `[b, g]`, the sites' precisions (not below zero) and natural means.
    present
        `[b, g]` booleans, False at an empty place.
    variance
        The parent's field variance.
    jitter
        Added to the sites' covariance diagonal, as a share of `variance`.

    Returns
    -------
    mean, covariance
        `[b, q]` and `[b, q, q]`, the latter symmetric and, in exact
        arithmetic, positive semi-definite.
    """
    there = _tf.cast(present, _tf.float64)
    both = there[:, :, None] * there[:, None, :]
    k_ss = variance * kernel.kernelize(
        _nearest._distance(x_sites, x_sites)) * both
    k_ss = k_ss + _tf.linalg.diag(there * jitter * variance)
    k_ps = variance * kernel.kernelize(
        _nearest._distance(x_points, x_sites)) * there[:, None, :]
    k_pp = variance * kernel.kernelize(_nearest._distance(x_points, x_points))
    lam = lam_sites * there
    eta = eta_sites * there
    eye = _tf.eye(int(x_sites.shape[1]), batch_shape=[_tf.shape(x_sites)[0]],
                  dtype=_tf.float64)
    w = _tf.sqrt(lam)
    chol = _tf.linalg.cholesky(eye + w[:, :, None] * k_ss * w[:, None, :])
    wk = w[:, :, None] * _tf.linalg.matrix_transpose(k_ps)
    solved = _tf.linalg.cholesky_solve(chol, _tf.concat(
        [(w * _tf.einsum("bij,bj->bi", k_ss, eta))[:, :, None], wk], axis=2))
    mean = _tf.einsum("bpg,bg->bp", k_ps, eta - w * solved[:, :, 0])
    cov = k_pp - _tf.linalg.matmul(wk, solved[:, :, 1:], transpose_a=True)
    return mean, 0.5 * (cov + _tf.linalg.matrix_transpose(cov))


def expected_gram(kernel, x, mean, covariance):
    """
    `E[k(u_a, u_b)]` for inputs `u = (x, h)` of a coordinate vector `x` and
    one uncertain value `h`, over the joint Gaussian law of the values at
    the points: the covariance of a second layer's child.

    A pair's expectation needs the variance of `h_a - h_b`, that is both
    variances and their covariance, so the law is given jointly; the
    kernel's closed forms are `geoml.latent.network._expected_kernel`'s (the
    Gaussian kernel exactly, the others as its scale mixtures, which are
    approximations: the Exponential kernel is the least accurate).

    Parameters
    ----------
    kernel
        A kernel of the distance in ranges: the `Gaussian`, `Exponential`,
        `Matern32`, `Matern52` or `RationalQuadratic`.
    x
        `[b, q, d]`, the coordinates, in ranges.
    mean
        `[b, q]`, the values' means, in ranges of the value.
    covariance
        `[b, q, q]`, their covariance, in squared ranges.

    Returns
    -------
    `[b, q, q]`, symmetric, with a diagonal of one where the variance of
    `h` leaves nothing uncertain between a point and itself.
    """
    dim = int(x.shape[-1])
    mean_u = _tf.concat([x, mean[..., None]], axis=-1)
    var_u = _tf.concat([_tf.zeros_like(x), _tf.linalg.diag_part(
        covariance)[..., None]], axis=-1)
    cov_u = _tf.concat([_tf.zeros(_tf.concat(
        [_tf.shape(covariance), [dim]], 0), _tf.float64),
        covariance[..., None]], axis=-1)
    return _network._expected_kernel(
        kernel, _tf.ones([dim + 1], _tf.float64), mean_u, var_u, mean_u,
        var_u, cov_u)


def gram_row_moments(gram, n_rows, present, lam_near, eta_near,
                     jitter=1e-9):
    """
    The latent mean and variance at some rows from the Gram matrix of the
    rows and their neighbours: `site_moments` for the second layer.

    Parameters
    ----------
    gram
        `[b, m + n, m + n]`, the covariance of the `m` rows (first) and the
        `n` neighbours.
    n_rows
        `m`.
    present
        `[b, n]` booleans, False at an empty place.
    lam_near, eta_near
        `[b, n]`, the neighbours' sites.
    jitter
        Added to the neighbours' diagonal.

    Returns
    -------
    mean, variance
        `[b, m]` each.
    """
    there = _tf.cast(present, _tf.float64)
    both = there[:, :, None] * there[:, None, :]
    cov = gram[:, n_rows:, n_rows:] * both + _tf.linalg.diag(there * jitter)
    cross = gram[:, :n_rows, n_rows:] * there[:, None, :]
    mean, var, _ = gram_moments(
        cov, cross, _tf.linalg.diag_part(gram)[:, :n_rows], lam_near,
        eta_near, there)
    return mean, var


# CLAUDE: `second_moment_rows` hands the network's private
# `BasicGP._deep_moments` a stand-in node carrying only `kernel`, `_deep_form`
# and `ranges`; a change there that reads another attribute breaks it (the
# second-moment tests catch it).
def second_moment_rows(kernel, x, mean, covariance, n_rows, present,
                       lam_near, eta_near, jitter=1e-9,
                       return_gaussian=False):
    """
    The latent mean and variance at some rows from their neighbours' sites,
    under the expected kernel and the second moment of the kernel's
    uncertain input: `gram_row_moments` completed as `VGPNetwork` completes
    a node that reads an uncertain input and has uncertain inducing points,
    by the network's own `BasicGP._deep_moments` in the form its
    `GPOptions.deep_moments` has by default, `"hinge"`.

    With `l = E[k]` the expected covariance of a row with the neighbours,
    `M = (K + diag(1 / lam))^-1`, `K` the neighbours' expected Gram, and
    `alpha = M eta / lam`, the posterior's mean is `l alpha`, as in
    `gram_row_moments`; its variance, which that function leaves at `1 - l'
    M l`, is the mean over the uncertain input of `1 - k' M k` (`k` the
    covariance of the row's input with the neighbours' at a value of the
    input) plus the variance over it of the mean `k' alpha`. The network
    takes both to first order about the input's mean (the covariance of the
    input with the inducing points entering as a gain), so that `1 - k' M k`
    is the Gaussian `E max(., 0)` of a quadratic form; with `M` the matrix
    of the neighbourhood, it is the term written `E[k M k]` in
    `docs/expected-kernel.md`.

    Parameters
    ----------
    kernel
        A kernel with an expected kernel (`network._expected_kernel`).
    x
        `[b, m + n, d]`, the coordinates of the `m` rows (first) and the `n`
        neighbours, in ranges of the kernel.
    mean
        `[b, m + n]`, the parent's means there, in ranges of its output.
    covariance
        `[b, m + n, m + n]`, their covariance, in squared ranges.
    n_rows
        `m`.
    present, lam_near, eta_near, jitter
        As in `gram_row_moments`.
    return_gaussian
        Also return the variance without the second moment, `1 - l' M l`,
        which `gram_row_moments` gives.

    Returns
    -------
    mean, variance
        `[b, m]` each; with `return_gaussian`, `mean, variance, gaussian`.
    """
    gram = expected_gram(kernel, x, mean, covariance)
    there = _tf.cast(present, _tf.float64)
    both = there[:, :, None] * there[:, None, :]
    cov = gram[:, n_rows:, n_rows:] * both + _tf.linalg.diag(there * jitter)
    cross = gram[:, :n_rows, n_rows:] * there[:, None, :]
    mean_rows, gaussian, _ = gram_moments(
        cov, cross, _tf.linalg.diag_part(gram)[:, :n_rows], lam_near,
        eta_near, there)

    # M = W B^-1 W and alpha = eta - W B^-1 W K eta, as `gram_moments` has
    lam, eta = lam_near * there, eta_near * there
    w = _tf.sqrt(lam)
    eye = _tf.eye(int(cov.shape[1]), batch_shape=[_tf.shape(cov)[0]],
                  dtype=_tf.float64)
    chol = _tf.linalg.cholesky(eye + w[:, :, None] * cov * w[:, None, :])
    inverse = w[:, :, None] * _tf.linalg.cholesky_solve(
        chol, _tf.linalg.diag(w))
    alpha = eta - w * _tf.squeeze(_tf.linalg.cholesky_solve(
        chol, (w * _tf.einsum("bij,bj->bi", cov, eta))[:, :, None]), 2)

    # the coordinates are certain, the parent's output not: the last of the
    # kernel's inputs carries the law
    dim = int(x.shape[-1])
    mean_u = _tf.concat([x, mean[..., None]], axis=-1)
    var_u = _tf.concat([_tf.zeros_like(x), _tf.linalg.diag_part(
        covariance)[..., None]], axis=-1)

    def with_last(c):
        return _tf.concat([_tf.zeros_like(c)] * dim + [c], axis=-1)
    node = _types.SimpleNamespace(
        kernel=kernel, _deep_form=lambda: "hinge",
        parameters={"ranges": _types.SimpleNamespace(
            get_value=lambda: _tf.ones([dim + 1], _tf.float64))})
    total, _, _, _ = _network.BasicGP._deep_moments(
        node, mean_u[:, :n_rows], var_u[:, :n_rows],
        with_last(covariance[:, :n_rows, n_rows:, None]),
        mean_u[:, n_rows:], var_u[:, n_rows:],
        with_last(covariance[:, n_rows:, n_rows:, None]),
        inverse[:, None], alpha[:, None, :, None],
        _tf.einsum("bmn,bn->bm", cross, alpha)[:, None, :], cross, None)
    if return_gaussian:
        return mean_rows, _tf.maximum(total[:, 0], 0.0), gaussian
    return mean_rows, _tf.maximum(total[:, 0], 0.0)


def gram_log_density(gram, present, y_near, noise_near, y_rows, noise_rows,
                     jitter=1e-9):
    """
    `log p(y_row | y_near)` for each row, the covariance given as a Gram
    matrix: `geoml.latent.nearest.conditional_log_density` for a
    covariance that is not a kernel of the distance.

    Parameters
    ----------
    gram
        `[b, 1 + n, 1 + n]`, the covariance of the row (first) and its
        neighbours.
    present
        `[b, n]` booleans, False at an empty place.
    y_near, noise_near
        `[b, n]`, the neighbours' values and noise variances.
    y_rows, noise_rows
        `[b]`, the row's.
    jitter
        Added to the neighbours' diagonal.

    Returns
    -------
    `[b]` log densities.
    """
    there = _tf.cast(present, _tf.float64)
    both = there[:, :, None] * there[:, None, :]
    cov = gram[:, 1:, 1:] * both + _tf.linalg.diag(
        there * (noise_near + jitter) + (1.0 - there))
    cross = gram[:, 0, 1:] * there
    weights = _tf.linalg.cholesky_solve(
        _tf.linalg.cholesky(cov), cross[:, :, None])[:, :, 0]
    mean = _tf.reduce_sum(weights * y_near * there, axis=1)
    var = _tf.maximum(gram[:, 0, 0] - _tf.reduce_sum(weights * cross, axis=1),
                      0.0)
    total = var + noise_rows
    return -0.5 * ((y_rows - mean) ** 2 / total + _tf.math.log(total)
                   + _np.log(2.0 * _np.pi))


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


def _closed_form_loss(likelihood, y, m, v):
    """`E[loss(f)]`, `f ~ N(m, v)`, of the Laplace and epsilon-insensitive
    likelihoods, whose log-density is `peak - loss(f)` with `loss = rate
    max(|f - y| - reach, 0)` (`reach` zero for the Laplace, `rate` its
    scale's inverse): `rate sd [phi(t) + t Phi(t) + phi(u) + u Phi(u)]`, `t
    = (m - y - reach) / sd` and `u = (y - reach - m) / sd`, the two tails'
    `E (f - b)_+`. `y` on the latent scale; `[n]`, like `m` and `v`."""
    sd = _tf.sqrt(v)
    cdf = lambda x: 0.5 * _tf.math.erfc(-x / _np.sqrt(2.0))
    pdf = lambda x: _tf.exp(-0.5 * x ** 2) / _np.sqrt(2.0 * _np.pi)
    if isinstance(likelihood, _lk.Laplace):
        rate = 1.0 / likelihood.parameters["scale"].get_value()[0, 0, 0]
        reach = 0.0
    else:
        rate = likelihood.parameters["c_rate"].get_value()[0, 0, 0]
        reach = likelihood.parameters["epsilon"].get_value()[0, 0, 0]
    t, u = (m - y - reach) / sd, (y - reach - m) / sd
    return rate * sd * (pdf(t) + t * cdf(t) + pdf(u) + u * cdf(u))


_CLOSED_FORM = (_lk.Laplace, _lk.Huber, _lk.EpsilonInsensitive)
# the likelihoods whose expected log-density has a closed form in the mean
# and variance (`_closed_form_loss`), not only its derivatives
_EXACT_VALUE = (_lk.Laplace, _lk.EpsilonInsensitive)
# the likelihoods whose log-density is concave in the latent value: a site's
# precision is then never below zero (the Gaussian's, and the probability of
# a side of a limit, `Phi`, which a censored datum's site stands for)
LOG_CONCAVE = (_lk.Gaussian, _lk.Bernoulli) + _CLOSED_FORM


def _log_lik(likelihood, y, m, v, censoring):
    """The likelihood's `log_lik` at the means and variances `m`, `v` `[n]`:
    one column at a time, each entry that `censoring` `[n]` marks scoring
    the probability of its side of the limit held in `y` (the Tobit term),
    when it is given."""
    if censoring is None:
        return likelihood.log_lik(m[:, None], v[:, None], y, _tf.ones_like(y))
    return likelihood.log_lik(m[:, None], v[:, None], y, _tf.ones_like(y),
                              censoring=censoring[:, None], per_column=True)


def site_targets(likelihood, y, m, v, censoring=None):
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
    censoring
        `[n]`, the data's codes as `ContinuousVariable.get_censoring` has
        them (-1 where `y` is a limit the value lies below, +1 above it, 0
        where it is the value), for a `Gaussian` likelihood: a censored
        datum's `ell` is `E log Phi((c - f) / s)`, `c` the limit on the
        latent scale and `s` the noise's standard deviation (`1 - Phi` for a
        limit the value lies above), by the likelihood's own 64-node
        Gauss-Hermite quadrature, differentiated by autodiff. Left out, every
        datum is a value.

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
        total = _log_lik(likelihood, y, m, v, censoring)
    g, dv = tape.gradient(total, [m, v])
    return g, dv


def indicator_targets(likelihood, y, m, v):
    """
    `site_targets` of an indicator likelihood: `g = d ell / d m` and
    `d ell / d v` of `ell(m, v) = log_lik(m, v)` at the local marginals of
    each of its latents.

    The likelihood is a sum over the categories of a function of that
    category's latent alone, so each derivative is that of one latent's
    term and a site of a datum moves from its own latent's marginal.
    `log_lik` is the likelihood's own function of the mean and variance
    (it already integrates the latent out), differentiated by autodiff.

    Parameters
    ----------
    likelihood
        A `geoml.likelihood.CategoricalGaussianIndicator`.
    y
        `[n, L]`, the indicators as the variable holds them.
    m, v
        `[n, L]`, the means and variances.

    Returns
    -------
    g, dv
        `[n, L]` and `[n, L]`.
    """
    with _tf.GradientTape() as tape:
        tape.watch([m, v])
        total = likelihood.log_lik(m, v, y, _tf.ones_like(y))
    return tape.gradient(total, [m, v])


def expected_log_lik(likelihood, y, m, v, censoring=None, exact=False):
    """
    `sum_i ell_i(m_i, v_i)`, a scalar whose gradient in `m` and `v` is
    `site_targets`'s: the likelihood's `log_lik` where that is
    differentiable, and for the kinked ones its value with the closed-form
    derivatives (the likelihood's own parameters get none).

    Parameters
    ----------
    likelihood, y, m, v, censoring
        As in `site_targets`.
    exact
        For the Laplace and epsilon-insensitive likelihoods, take the value
        in closed form as well (`_closed_form_loss`). The quadrature of
        `log_lik` is off the closed form at a kink, and its derivative is
        not the closed form's: a bound evaluated with it is not the function
        the sites' steps climb (`docs/subset-conditioning.md`, V4i). A Gaussian expectation of a likelihood's
        sharpness other than one is not handled, here as in the derivatives.
    """
    if not isinstance(likelihood, _CLOSED_FORM):
        return _log_lik(likelihood, y, m, v, censoring)
    if exact and isinstance(likelihood, _EXACT_VALUE):
        likelihood.warping.refresh()
        warped, log_derivative = likelihood.warping.forward(y)
        peak = likelihood._noise_log_terms(warped[:, :, None],
                                           warped[:, :, None])
        total = _tf.reduce_sum(peak) + _tf.reduce_sum(log_derivative) \
            - _tf.reduce_sum(_closed_form_loss(
                likelihood, warped[:, 0], m, v))
    else:
        total = _log_lik(likelihood, y, m, v, censoring)
    g, dv = site_targets(likelihood, y, _tf.stop_gradient(m),
                         _tf.stop_gradient(v))
    return _tf.stop_gradient(total) \
        + _tf.reduce_sum(_tf.stop_gradient(g) * (m - _tf.stop_gradient(m))) \
        + _tf.reduce_sum(_tf.stop_gradient(dv) * (v - _tf.stop_gradient(v)))


def site_step(lam, eta, m, g, dv, damping=0.5, signed=False,
              projected=False):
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
    projected
        For a likelihood whose `h` can be negative where it is not concave
        in the variance (the indicators'), hold `h` itself at `SITE_FLOOR`
        before both updates: the natural mean then agrees with the
        precision. Without it the natural mean takes the unheld `h m`,
        which is unbounded where the mean is on the wrong side of a datum
        and makes the sweeps diverge.

    Returns
    -------
    lam, eta
        `[n]`, the new sites.
    """
    h = -2.0 * dv
    if projected:
        h = _tf.maximum(h, SITE_FLOOR)
    new_lam = (1.0 - damping) * lam + damping * h
    new_eta = (1.0 - damping) * eta + damping * (g + h * m)
    if not signed:
        new_lam = _tf.maximum(new_lam, SITE_FLOOR)
    return new_lam, new_eta
