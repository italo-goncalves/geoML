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

"""The low-rank preconditioner ``P = shift I + F Fᵀ`` and the pivoted
Cholesky that builds ``F``.

References
----------
Gardner, J. R., Pleiss, G., Bindel, D., Weinberger, K. Q. & Wilson, A. G.
(2018). GPyTorch: blackbox matrix-matrix Gaussian process inference with
GPU acceleration. NeurIPS.

Harbrecht, H., Peters, M. & Schneider, R. (2012). On the low-rank
approximation by the pivoted Cholesky decomposition. Applied Numerical
Mathematics 62(4), 428-440.
"""

from typing import NamedTuple

import tensorflow as _tf


class PivotedCholesky(NamedTuple):
    """Output of `pivoted_cholesky`, ``K ≈ F Fᵀ``.

    Attributes
    ----------
    factor : Tensor
        ``[n, rank]``.
    pivots : Tensor
        ``[rank]``, the rows chosen, in order.
    rank : Tensor
        Fewer than asked for where the residual diagonal vanished first.
    residual_trace : Tensor
        ``tr(K - F Fᵀ)``, the approximation's error.
    """
    factor: _tf.Tensor
    pivots: _tf.Tensor
    rank: _tf.Tensor
    residual_trace: _tf.Tensor


def pivoted_cholesky(diagonal, row, rank, tolerance=1e-12):
    """Greedy pivoted Cholesky of a positive semi-definite ``K`` that is
    never formed.

    Each step takes the largest residual diagonal entry ``i`` as pivot and
    adds the column ``(K[i, :] - F F[i]ᵀ) / sqrt(d_i)``. It stops after
    ``rank`` steps, or once the residual diagonal is at most ``tolerance``
    times the largest diagonal entry of ``K``.

    Parameters
    ----------
    diagonal : Tensor
        ``[n]``, the diagonal of ``K``, with static ``n``.
    row : callable
        ``i -> K[i, :]``, taking a scalar integer tensor.
    rank : int
        The most columns.
    tolerance : float

    Returns
    -------
    PivotedCholesky
    """
    n = int(diagonal.shape[0])
    rank = int(min(rank, n))
    dtype = diagonal.dtype
    largest = _tf.reduce_max(diagonal)

    def cond(m, d, factor, pivots):
        top = _tf.reduce_max(d)
        return (top > tolerance * largest) & (top > 0.0)

    def body(m, d, factor, pivots):
        i = _tf.argmax(d, output_type=_tf.int32)
        column = (row(i) - _tf.linalg.matvec(factor, factor[i])) \
            / _tf.sqrt(d[i])
        slot = _tf.one_hot(m, rank, dtype=dtype)
        factor = factor + column[:, None] * slot[None, :]
        d = (d - column ** 2) * (1.0 - _tf.one_hot(i, n, dtype=dtype))
        pivots = pivots + _tf.one_hot(m, rank, dtype=_tf.int32) * i
        return m + 1, d, factor, pivots

    state = (_tf.constant(0), diagonal, _tf.zeros([n, rank], dtype),
             _tf.zeros([rank], _tf.int32))
    m, d, factor, pivots = _tf.while_loop(cond, body, state,
                                          maximum_iterations=rank)
    return PivotedCholesky(factor=factor[:, :m], pivots=pivots[:m], rank=m,
                           residual_trace=_tf.reduce_sum(
                               _tf.maximum(d, 0.0)))


class LowRankPreconditioner:
    """``P = shift I + F Fᵀ``, positive definite, applied in ``O(n r)``.

    ``P⁻¹`` by the Woodbury identity and ``log|P|`` by the matrix
    determinant lemma, both through the Cholesky factor of the capacitance
    ``C = shift I_r + Fᵀ F``.

    Parameters
    ----------
    factor : Tensor
        ``F``, ``[n, r]``, with static shape.
    shift : float
        Positive.

    Attributes
    ----------
    logdet : Tensor
        ``log|P| = (n - r) log(shift) + log|C|``.
    """

    def __init__(self, factor, shift=1.0):
        self.factor = factor
        self.shift = _tf.cast(shift, factor.dtype)
        n, r = int(factor.shape[0]), int(factor.shape[1])
        if r == 0:
            self.capacitance_cholesky = None
            self.logdet = n * _tf.math.log(self.shift)
            return
        capacitance = self.shift * _tf.eye(r, dtype=factor.dtype) \
            + _tf.matmul(factor, factor, transpose_a=True)
        self.capacitance_cholesky = _tf.linalg.cholesky(capacitance)
        self.logdet = (n - r) * _tf.math.log(self.shift) + 2.0 \
            * _tf.reduce_sum(_tf.math.log(
                _tf.linalg.diag_part(self.capacitance_cholesky)))

    def solve(self, v):
        """``P⁻¹ V`` for ``V`` of shape ``[n, t]``:
        ``(V - F C⁻¹ Fᵀ V) / shift``."""
        if self.capacitance_cholesky is None:
            return v / self.shift
        coefficients = _tf.linalg.cholesky_solve(
            self.capacitance_cholesky,
            _tf.matmul(self.factor, v, transpose_a=True))
        return (v - _tf.matmul(self.factor, coefficients)) / self.shift

    def matvec(self, v):
        """``P V = shift V + F (Fᵀ V)`` for ``V`` of shape ``[n, t]``."""
        return self.shift * v + _tf.matmul(
            self.factor, _tf.matmul(self.factor, v, transpose_a=True))

    def sample(self, normals_rank, normals_n):
        """Draws from ``N(0, P)``: ``F ξ_r + sqrt(shift) ξ_n``.

        Parameters
        ----------
        normals_rank : Tensor
            ``[r, s]`` standard normals.
        normals_n : Tensor
            ``[n, s]`` standard normals, independent of the first.

        Returns
        -------
        Tensor
            ``[n, s]``, with covariance exactly ``P``.
        """
        return _tf.matmul(self.factor, normals_rank) \
            + _tf.sqrt(self.shift) * normals_n
