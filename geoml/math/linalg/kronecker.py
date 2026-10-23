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

"""Products with Kronecker-structured matrices, never forming them.

A vector on a regular grid of shape ``(g_0, ..., g_{D-1})`` is flattened in
C order (axis 0 slowest), which is the order of ``F_0 ⊗ ... ⊗ F_{D-1}``.
"""

import tensorflow as _tf


def kron_matvec(factors, v):
    """The product ``(F_0 ⊗ F_1 ⊗ ... ⊗ F_{D-1}) v``.

    Each factor is contracted along its own axis of ``v`` reshaped to the
    grid, so the cost is ``U B sum_d g_d`` rather than ``U² B``.

    Parameters
    ----------
    factors : list of Tensor
        Square matrices ``F_d`` of size ``g_d``, with static shapes.
    v : Tensor
        ``[U]`` or ``[U, B]``, ``U = prod_d g_d``, flattened in C order.

    Returns
    -------
    Tensor
        The product, shaped like ``v``.
    """
    shape = [int(f.shape[0]) for f in factors]
    n_axes = len(shape)
    vector = len(v.shape) == 1
    x = _tf.reshape(v, shape + [-1])
    for d, factor in enumerate(factors):
        # the contracted axis comes out first, and goes back to its place
        x = _tf.tensordot(factor, x, axes=[[1], [d]])
        perm = list(range(1, d + 1)) + [0] + list(range(d + 1, n_axes + 1))
        x = _tf.transpose(x, perm)
    x = _tf.reshape(x, [-1, _tf.shape(x)[-1]])
    return x[:, 0] if vector else x


def symmetric_root(matrices):
    """Symmetric square roots of symmetric positive semi-definite matrices.

    ``R = V diag(sqrt(max(lambda, 0))) Vᵀ`` from ``M = V diag(lambda) Vᵀ``.
    The negative eigenvalues rounding gives an almost singular matrix are
    clipped to zero, never flipped, so ``R R = M`` up to that clipping.

    Parameters
    ----------
    matrices : Tensor
        ``[..., g, g]``.

    Returns
    -------
    root : Tensor
        ``[..., g, g]``.
    eigenvalues : Tensor
        ``[..., g]``, ascending, before clipping, for reporting it.
    """
    eigenvalues, vectors = _tf.linalg.eigh(matrices)
    scale = _tf.sqrt(_tf.maximum(eigenvalues, 0.0))
    root = _tf.matmul(vectors * scale[..., None, :], vectors,
                      transpose_b=True)
    return root, eigenvalues
