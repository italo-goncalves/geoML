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

    # the factor is held transposed, ``[rank, n]``, a new column written as
    # a row; each step reads the m rows written so far, which makes the
    # whole O(n rank²) -- `block_pivoted_cholesky` reads it once a block
    def body(m, d, factor_t, pivots):
        i = _tf.argmax(d, output_type=_tf.int32)
        done = factor_t[:m]
        column = (row(i) - _tf.linalg.matvec(done, done[:, i],
                                             transpose_a=True)) \
            / _tf.sqrt(d[i])
        factor_t = _tf.tensor_scatter_nd_update(factor_t, [[m]],
                                                column[None, :])
        d = _tf.tensor_scatter_nd_update(d - column ** 2, [[i]],
                                         _tf.zeros([1], dtype))
        pivots = _tf.tensor_scatter_nd_update(pivots, [[m]], [i])
        return m + 1, d, factor_t, pivots

    state = (_tf.constant(0), diagonal, _tf.zeros([rank, n], dtype),
             _tf.zeros([rank], _tf.int32))
    m, d, factor_t, pivots = _tf.while_loop(cond, body, state,
                                            maximum_iterations=rank)
    return PivotedCholesky(factor=_tf.transpose(factor_t[:m]),
                           pivots=pivots[:m], rank=m,
                           residual_trace=_tf.reduce_sum(
                               _tf.maximum(d, 0.0)))


def block_pivoted_cholesky(diagonal, rows, rank, block=16,
                           tolerance=1e-12):
    """Pivoted Cholesky taking ``block`` pivots at a time.

    Each block takes the largest residual diagonal entries as its pivots,
    reads their rows of ``K`` at once and removes what the factor already
    explains with one matrix product, then eliminates within the block one
    pivot after another, a pivot whose residual has fallen to the tolerance
    giving a column of zeros. The pivots differ from the greedy order's
    where a block's later pivots are explained by its earlier ones, which
    is what the elimination catches; the factor is read once per block
    rather than once per pivot.

    Parameters
    ----------
    diagonal : Tensor
        ``[n]``, the diagonal of ``K``, with static ``n``.
    rows : callable
        ``I -> K[I, :]``, ``[b, n]`` for a vector of ``b`` indices.
    rank : int
        The most columns, a multiple of ``block``.
    block : int
    tolerance : float

    Returns
    -------
    PivotedCholesky
        Its factor may hold columns of zeros, harmless to a preconditioner.
    """
    n = int(diagonal.shape[0])
    block = int(min(block, n))
    rank = int(min(rank, n)) // block * block
    dtype = diagonal.dtype
    largest = _tf.reduce_max(diagonal)
    floor = tolerance * largest

    def cond(m, d, factor_t, pivots):
        top = _tf.reduce_max(d)
        return (top > floor) & (top > 0.0)

    def body(m, d, factor_t, pivots):
        index = _tf.math.top_k(d, block).indices
        done = factor_t[:m]
        residual = rows(index) - _tf.matmul(
            _tf.gather(done, index, axis=1), done, transpose_a=True)
        columns = []
        for j in range(block):
            for c in columns:
                residual = _tf.tensor_scatter_nd_sub(
                    residual, [[j]], (_tf.gather(c, index[j]) * c)[None, :])
            pivot = residual[j, index[j]]
            valid = pivot > floor
            columns.append(_tf.where(valid, residual[j] / _tf.sqrt(
                _tf.maximum(pivot, floor)), _tf.zeros([n], dtype)))
        new = _tf.stack(columns)
        d = d - _tf.reduce_sum(new ** 2, axis=0)
        d = _tf.tensor_scatter_nd_update(d, index[:, None],
                                         _tf.zeros([block], dtype))
        at = m + _tf.range(block)
        factor_t = _tf.tensor_scatter_nd_update(factor_t, at[:, None], new)
        pivots = _tf.tensor_scatter_nd_update(pivots, at[:, None], index)
        return m + block, d, factor_t, pivots

    state = (_tf.constant(0), diagonal, _tf.zeros([rank, n], dtype),
             _tf.zeros([rank], _tf.int32))
    m, d, factor_t, pivots = _tf.while_loop(cond, body, state,
                                            maximum_iterations=rank // block)
    return PivotedCholesky(factor=_tf.transpose(factor_t[:m]),
                           pivots=pivots[:m], rank=m,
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
