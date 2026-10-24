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

"""How a location off the inducing grid reads the field held on it.

The matrix ``W`` (``N x U``) has one row per location, and each row is a
Kronecker product of one weight vector per axis -- which is what keeps
``wᵀ K w`` cheap for a Kronecker-structured ``K``. Along an axis the
weights are Keys cubic convolution's: four grid points, weights summing to
one and reproducing polynomials up to degree two.

References
----------
Keys, R. (1981). Cubic convolution interpolation for digital image
processing. IEEE Transactions on Acoustics, Speech, and Signal Processing
29(6), 1153-1160.
"""

import numpy as _np
import tensorflow as _tf

# Keys's free parameter: -1/2 reproduces quadratics
KEYS_A = -0.5


def keys_kernel(t):
    """Keys cubic convolution kernel ``phi(t)``, zero beyond two grid
    points."""
    a = KEYS_A
    t = _tf.abs(t)
    inner = (a + 2.0) * t ** 3 - (a + 3.0) * t ** 2 + 1.0
    outer = a * t ** 3 - 5.0 * a * t ** 2 + 8.0 * a * t - 4.0 * a
    return _tf.where(t <= 1.0, inner,
                     _tf.where(t < 2.0, outer, _tf.zeros_like(t)))


def keys_weights(position, n_points):
    """Keys weights along one axis.

    Parameters
    ----------
    position : Tensor
        ``[N]`` locations in grid units, ``(x - origin) / spacing``; those
        outside ``[1, n_points - 2]`` are clamped to it.
    n_points : int
        Grid points along the axis, at least four.

    Returns
    -------
    index : Tensor
        ``[N, 4]`` int64, the grid points read, ascending.
    weight : Tensor
        ``[N, 4]``, in the precision of ``position``.
    """
    position = _tf.clip_by_value(position, 1.0, n_points - 2.0)
    first = _tf.clip_by_value(
        _tf.cast(_tf.floor(position), _tf.int64) - 1, 0, n_points - 4)
    index = first[:, None] + _tf.range(4, dtype=_tf.int64)[None, :]
    weight = keys_kernel(position[:, None]
                         - _tf.cast(index, position.dtype))
    return index, weight


class Interpolation:
    """The interpolation matrix ``W`` reading an inducing grid at a set of
    locations.

    The locations are put in grid units in float64 and only the weights are
    cast, so the precision of ``W`` does not depend on the size of the
    coordinates.

    Parameters
    ----------
    grid : InducingGrid
    x : array_like
        ``[N, n_dim]`` locations, in the grid's frame.
    dtype : tf.DType
        Precision of the weights and of every product.

    Attributes
    ----------
    index_by_axis, weight_by_axis : list of Tensor
        ``[N, 4]`` per axis.
    index, weight : Tensor
        ``[N, C]``, ``C = 4 ** n_dim``: the rows flattened, the indices
        ascending within each row.
    clamped_fraction : float
        Share of the locations clamped to the readable range on some axis.
    clamped_per_axis : ndarray
        The same share, axis by axis.
    """

    def __init__(self, grid, x, dtype=_tf.float32):
        x = _np.asarray(x, dtype=_np.float64)
        if x.ndim != 2 or x.shape[1] != grid.n_dim:
            raise ValueError("x must be [N, %d]" % grid.n_dim)
        self.grid = grid
        self.dtype = dtype
        clamped = grid.clamped(x)
        self.clamped_per_axis = clamped.mean(axis=0) if len(x) \
            else _np.zeros(grid.n_dim)
        self.clamped_fraction = float(clamped.any(axis=1).mean()) \
            if len(x) else 0.0

        position = (x - grid.origin) / grid.spacing
        self.index_by_axis, self.weight_by_axis = [], []
        for d, g in enumerate(grid.shape):
            index, weight = keys_weights(
                _tf.constant(position[:, d], _tf.float64), g)
            self.index_by_axis.append(index)
            self.weight_by_axis.append(_tf.cast(weight, dtype))

        # flattened rows: the axes' combinations in C order, which keeps
        # the indices ascending within a row
        n = x.shape[0]
        index = _tf.zeros([n] + [1] * grid.n_dim, _tf.int64)
        weight = _tf.ones([n] + [1] * grid.n_dim, dtype)
        for d, stride in enumerate(grid.strides):
            view = [n] + [4 if e == d else 1 for e in range(grid.n_dim)]
            index = index + _tf.reshape(self.index_by_axis[d], view) * stride
            weight = weight * _tf.reshape(self.weight_by_axis[d], view)
        self.index = _tf.reshape(index, [n, -1])
        self.weight = _tf.reshape(weight, [n, -1])

        rows = _tf.repeat(_tf.range(n, dtype=_tf.int64),
                          self.index.shape[1])
        entries = _tf.stack([rows, _tf.reshape(self.index, [-1])], axis=1)
        self._matrix = _tf.sparse.SparseTensor(
            entries, _tf.reshape(self.weight, [-1]), [n, grid.size])
        self._squared = _tf.sparse.map_values(_tf.square, self._matrix)

    @property
    def matrix(self):
        """``W`` as a `tf.sparse.SparseTensor`, ``[N, U]``."""
        return self._matrix

    @property
    def n_rows(self):
        """Number of locations."""
        return int(self.index.shape[0])

    def apply(self, u):
        """``W u``.

        Parameters
        ----------
        u : Tensor
            ``[U]`` or ``[U, B]``.

        Returns
        -------
        Tensor
            ``[N]`` or ``[N, B]``.
        """
        return _sparse_product(self._matrix, u, False)

    def apply_transpose(self, y):
        """``Wᵀ y``, for ``y`` of shape ``[N]`` or ``[N, B]``."""
        return _sparse_product(self._matrix, y, True)

    def apply_transpose_squared(self, y):
        """``(W ∘ W)ᵀ y``, ``∘`` the elementwise product: the diagonal of
        ``Wᵀ diag(y) W``, a row reading no grid point twice."""
        return _sparse_product(self._squared, y, True)

    def to_dense(self):
        """``W`` as a dense ``[N, U]`` matrix, for small problems."""
        return _tf.sparse.to_dense(self._matrix)


def _sparse_product(matrix, v, transpose):
    vector = len(v.shape) == 1
    v2 = v[:, None] if vector else v
    out = _tf.sparse.sparse_dense_matmul(matrix, v2, adjoint_a=transpose)
    return out[:, 0] if vector else out
