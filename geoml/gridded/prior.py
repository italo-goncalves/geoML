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

"""The prior of a gridded node's inducing values, ``u ~ N(0, σ² K)``, as
an operator.

Every kernel is a positive mixture of Gaussians in the distance in ranges,
``k(d) = sum_q w_q exp(-ρ_q d²)`` -- the Gaussian itself, or the fitted
tables the expected kernel uses for the Matérn family -- and each component
is separable along the axes, so

    K = sum_q w_q  K_q0 ⊗ K_q1 ⊗ ... ,   K_qd = [exp(-ρ_q (t_i - t_j)² / r_d²)]

with ``t`` the grid points of axis ``d`` and ``r_d`` its range. Products
with ``K`` cost ``Q U sum_d g_d``, and the whitened square root

    L = σ [sqrt(w_1) ⊗_d R_1d, ..., sqrt(w_Q) ⊗_d R_Qd],    L Lᵀ = σ² K,

``R_qd`` the symmetric square root of ``K_qd``, draws from the prior
exactly, with no circulant embedding.
"""

from typing import NamedTuple

import numpy as _np
import tensorflow as _tf

import geoml.kernels as _kr
import geoml.latent.network as _net
from geoml.math.linalg import kronecker as _kron

# the Gaussian kernel's rate: exp(-3 d²), a correlation of 0.05 at one range
GAUSSIAN_RATE = 3.0


def kernel_mixture(kernel):
    """A kernel as a positive mixture of Gaussians.

    Parameters
    ----------
    kernel : geoml.kernels._Kernel
        ``Gaussian``, ``Exponential``, ``Matern32`` or ``Matern52``.

    Returns
    -------
    rates, weights : ndarray
        ``ρ_q`` and ``w_q``, the weights summing to one.
    """
    if type(kernel) is _kr.Gaussian:
        return _np.array([GAUSSIAN_RATE]), _np.array([1.0])
    if type(kernel) in _net._KERNEL_MIXTURES:
        rates, weights = _net._KERNEL_MIXTURES[type(kernel)]
        return _np.array(rates), _np.array(weights)
    raise NotImplementedError(
        "a gridded node takes the Gaussian, Exponential, Matern32 or "
        "Matern52 kernel, not %s" % type(kernel).__name__)


def cross_covariance(factors, weights, amplitude, index_a, weight_a,
                     index_b, weight_b):
    """`KroneckerPrior.cross_covariance` as a function of tensors alone, for
    the compiled loops that read it (``factors`` the prior's, ``weights``
    the mixture's, ``amplitude`` a scalar tensor)."""
    form = 1.0
    for d in range(len(factors)):
        rows = _tf.gather(factors[d], index_a[d], axis=1)
        half = _tf.reduce_sum(rows * weight_a[d][None, :, :, None], axis=2)
        columns = _tf.gather(half, index_b[d], axis=2)
        form = form * _tf.reduce_sum(
            columns * weight_b[d][None, None, :, :], axis=3)
    return amplitude ** 2 * _tf.reduce_sum(weights[:, None, None] * form,
                                           axis=0)


class ResidualReport(NamedTuple):
    """What `KroneckerPrior.residual` clipped.

    Attributes
    ----------
    n_clipped : int
        Rows whose ``wᵀ K w`` exceeded one.
    clipped_mass : float
        The negative residual variance set to zero, summed.
    max_excess : float
        The largest of those.
    """
    n_clipped: int
    clipped_mass: float
    max_excess: float


class KroneckerPrior:
    """``σ² K`` over an inducing grid, applied without forming it.

    Parameters
    ----------
    grid : InducingGrid
    kernel : geoml.kernels._Kernel
        See `kernel_mixture`.
    ranges : array_like
        A scalar, or one range per axis.
    amplitude : float
        ``σ``, the field's standard deviation.
    dtype : tf.DType

    Attributes
    ----------
    factors : list of Tensor
        ``[Q, g_d, g_d]`` per axis, ``K_qd``.
    """

    def __init__(self, grid, kernel, ranges, amplitude=1.0,
                 dtype=_tf.float32):
        rates, weights = kernel_mixture(kernel)
        ranges = _np.broadcast_to(_np.asarray(ranges, dtype=_np.float64),
                                  [grid.n_dim])
        if _np.any(ranges <= 0) or amplitude <= 0:
            raise ValueError("ranges and amplitude must be positive")
        self.grid = grid
        self.ranges = ranges
        self.amplitude = float(amplitude)
        self.dtype = dtype
        self.weights = _tf.constant(weights, dtype)
        self.factors = []
        for d, g in enumerate(grid.shape):
            # lags from whole numbers of spacings, scaled in float64
            lag = _np.arange(g)[:, None] - _np.arange(g)[None, :]
            scaled = (lag * grid.spacing[d] / ranges[d]) ** 2
            self.factors.append(_tf.exp(_tf.constant(
                -rates[:, None, None] * scaled[None, :, :], dtype)))
        self._roots = None

    @property
    def n_components(self):
        """``Q``."""
        return int(self.weights.shape[0])

    @property
    def size(self):
        """``U``, the grid's size."""
        return self.grid.size

    @property
    def latent_size(self):
        """``Q U``, the length of the whitened vector ``z`` in ``u = L z``."""
        return self.n_components * self.size

    def _component(self, factors, q):
        return [f[q] for f in factors]

    @property
    def roots(self):
        """``[Q, g_d, g_d]`` per axis, the symmetric roots ``R_qd``,
        computed on first use."""
        if self._roots is None:
            self._roots, self._eigenvalues = zip(
                *[_kron.symmetric_root(f) for f in self.factors])
        return self._roots

    def clipping(self):
        """The negative eigenvalues the square roots set to zero.

        Returns
        -------
        dict
            ``n_clipped``, their number; ``mass``, their summed magnitude;
            ``min_eigenvalue``, the smallest before clipping. ``L Lᵀ``
            differs from ``σ² K`` only through these.
        """
        _ = self.roots
        values = _np.concatenate([e.numpy().reshape(-1)
                                  for e in self._eigenvalues])
        negative = _np.maximum(-values, 0.0)
        return {"n_clipped": int(_np.sum(negative > 0)),
                "mass": float(negative.sum()),
                "min_eigenvalue": float(values.min())}

    def matvec(self, v):
        """``σ² K v`` for ``v`` of shape ``[U]`` or ``[U, B]``."""
        out = 0.0
        for q in range(self.n_components):
            out = out + self.weights[q] * _kron.kron_matvec(
                self._component(self.factors, q), v)
        return self.amplitude ** 2 * out

    def sqrt_matvec(self, z):
        """``L z`` for ``z`` of shape ``[QU]`` or ``[QU, B]``, block ``q``
        of ``U`` rows belonging to component ``q``."""
        u = self.size
        out = 0.0
        for q in range(self.n_components):
            out = out + _tf.sqrt(self.weights[q]) * _kron.kron_matvec(
                self._component(self.roots, q), z[q * u:(q + 1) * u])
        return self.amplitude * out

    def sqrt_transpose_matvec(self, v):
        """``Lᵀ v`` for ``v`` of shape ``[U]`` or ``[U, B]``: the blocks
        ``σ sqrt(w_q) ⊗_d R_qd v`` stacked, the roots being symmetric."""
        return _tf.concat(
            [self.amplitude * _tf.sqrt(self.weights[q]) * _kron.kron_matvec(
                self._component(self.roots, q), v)
             for q in range(self.n_components)], axis=0)

    def row_quadratic_form(self, interpolation):
        """``σ² wᵀ K w`` for every row of an interpolation matrix.

        Each row being a Kronecker product of per-axis weights,
        ``wᵀ K w = sum_q w_q prod_d w_dᵀ K_qd w_d``, which reads a 4 x 4
        block of each factor per row.

        A row through hidden axes (an `interpolation.HiddenReading`'s) is no
        such product, the hidden weights differing from one coordinate
        neighbour to the next; its form is summed over the pairs of
        neighbours instead (`_hidden_quadratic_form`).

        Parameters
        ----------
        interpolation : Interpolation or HiddenReading
            Or rows gathered from one (`link.Rows`).

        Returns
        -------
        Tensor
            ``[N]``.
        """
        if getattr(interpolation, "neighbour_index", None):
            return self._composed_quadratic_form(interpolation)
        if getattr(interpolation, "hidden_weight", None):
            return self._hidden_quadratic_form(interpolation)
        form = 1.0
        for d, g in enumerate(self.grid.shape):
            index = interpolation.index_by_axis[d]
            weight = interpolation.weight_by_axis[d]
            flat = _tf.reshape(self.factors[d], [self.n_components, g * g])
            block = _tf.gather(flat, index[:, :, None] * g
                               + index[:, None, :], axis=1)
            form = form * _tf.einsum("na,qnab,nb->qn", weight, block, weight)
        return self.amplitude ** 2 * _tf.einsum("q,qn->n", self.weights,
                                                form)

    def _hidden_quadratic_form(self, rows, chunk=512):
        # Σ_{c,c'} α_c α_c' K_coord(j_c, j_c') Π_k v_kcᵀ K_k v_kc' per row
        # and component: the coordinate part from the per-axis blocks, the
        # hidden part from each neighbour's hidden weights
        n_coord = len(rows.index_by_axis)
        out = []
        n = int(rows.index_by_axis[0].shape[0])
        for lo in range(0, n, chunk):
            part = slice(lo, min(lo + chunk, n))
            pair = None
            for d in range(n_coord):
                g = self.grid.shape[d]
                index = rows.index_by_axis[d][part]
                weight = rows.weight_by_axis[d][part]
                flat = _tf.reshape(self.factors[d], [self.n_components, g * g])
                block = _tf.gather(flat, index[:, :, None] * g
                                   + index[:, None, :], axis=1)
                block = block * weight[None, :, :, None] \
                    * weight[None, :, None, :]
                pair = block if pair is None else _tf.reshape(
                    _tf.einsum("qnab,qncd->qnacbd", pair, block),
                    [self.n_components, -1, pair.shape[2] * block.shape[2],
                     pair.shape[3] * block.shape[3]])
            for k, v in enumerate(rows.hidden_weight):
                v = v[part]
                factor = self.factors[n_coord + k]
                mapped = _tf.einsum("ncg,qgh->qnch", v, factor)
                pair = pair * _tf.einsum("qnch,ndh->qncd", mapped, v)
            out.append(_tf.einsum("q,qncd->n", self.weights, pair))
        return self.amplitude ** 2 * _tf.concat(out, axis=0)

    def _composed_quadratic_form(self, rows, chunk=128):
        # Σ_{c,c'} α_c α_c' Π_d w_cdᵀ K_qd w_c'd per row and component, a
        # row being a weighted sum of separable rows (a walk's reading)
        n = int(rows.alpha.shape[0])
        out = []
        for lo in range(0, n, chunk):
            part = slice(lo, min(lo + chunk, n))
            pair = 1.0
            for d, g in enumerate(self.grid.shape):
                index = rows.neighbour_index[d][part]
                weight = rows.neighbour_weight[d][part]
                flat = _tf.reshape(self.factors[d], [self.n_components, g * g])
                block = _tf.gather(
                    flat, index[:, :, :, None, None] * g
                    + index[:, None, None, :, :], axis=1)
                pair = pair * _tf.einsum("nca,qncadb,ndb->qncd", weight,
                                         block, weight)
            alpha = rows.alpha[part]
            out.append(_tf.einsum("q,nc,qncd,nd->n", self.weights, alpha,
                                  pair, alpha))
        return self.amplitude ** 2 * _tf.concat(out, axis=0)

    def cross_covariance(self, index_a, weight_a, index_b, weight_b):
        """``σ² w_aᵀ K w_b`` for every pair of rows of two interpolations.

        Read per axis from the factors' rows that the rows touch, so the cost
        is ``Q n_a n_b`` per axis and nothing of the grid's size is formed.

        Parameters
        ----------
        index_a, weight_a : list of Tensor
            ``[n_a, 4]`` per axis (an `Interpolation`'s ``index_by_axis``
            and ``weight_by_axis``, or rows gathered from them).
        index_b, weight_b : list of Tensor
            ``[n_b, 4]`` per axis.

        Returns
        -------
        Tensor
            ``[n_a, n_b]``.
        """
        return cross_covariance(self.factors, self.weights,
                                _tf.constant(self.amplitude, self.dtype),
                                index_a, weight_a, index_b, weight_b)

    def residual(self, interpolation):
        """The variance the interpolation cannot represent,
        ``σ² (1 - wᵀ K w)``, per row, clipped at zero.

        Plain Keys rows were found never to exceed one beyond rounding
        (``wᵀ K w`` is one at the grid points and below between them), so
        the clipping is reported rather than expected.

        Parameters
        ----------
        interpolation : Interpolation

        Returns
        -------
        residual : Tensor
            ``[N]``.
        report : ResidualReport
        """
        raw = self.amplitude ** 2 - self.row_quadratic_form(interpolation)
        excess = _np.maximum(-raw.numpy(), 0.0)
        report = ResidualReport(
            n_clipped=int(_np.sum(excess > 0)),
            clipped_mass=float(excess.sum()),
            max_excess=float(excess.max()) if len(excess) else 0.0)
        return _tf.maximum(raw, 0.0), report
