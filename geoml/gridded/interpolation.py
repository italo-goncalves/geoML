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


def _keys_numpy(t):
    a = KEYS_A
    u = _np.abs(t)
    return _np.where(u <= 1.0, (a + 2.0) * u ** 3 - (a + 3.0) * u ** 2 + 1.0,
                     _np.where(u < 2.0, a * u ** 3 - 5.0 * a * u ** 2
                               + 8.0 * a * u - 4.0 * a, 0.0))


def _keys_slope_numpy(t):
    a = KEYS_A
    u = _np.abs(t)
    return _np.sign(t) * _np.where(
        u <= 1.0, 3.0 * (a + 2.0) * u ** 2 - 2.0 * (a + 3.0) * u,
        _np.where(u < 2.0, 3.0 * a * u ** 2 - 10.0 * a * u + 8.0 * a, 0.0))


def keys_rows(grid, x, slope_axis=None):
    """Keys rows in NumPy, float64, for the walk's many small readings:
    ``(index, weight)``, ``[N, 4^n_dim]`` each, with the weights'
    derivative along ``slope_axis`` in their place if it is given (zero
    where that coordinate is clamped)."""
    x = _np.asarray(x, dtype=_np.float64)
    n = x.shape[0]
    position = (x - grid.origin) / grid.spacing
    index = _np.zeros([n] + [1] * grid.n_dim, dtype=_np.int64)
    weight = _np.ones([n] + [1] * grid.n_dim)
    for d, g in enumerate(grid.shape):
        p = _np.clip(position[:, d], 1.0, g - 2.0)
        first = _np.clip(_np.floor(p).astype(_np.int64) - 1, 0, g - 4)
        taps = first[:, None] + _np.arange(4)[None, :]
        offset = p[:, None] - taps
        if d == slope_axis:
            inside = (position[:, d] >= 1.0) & (position[:, d] <= g - 2.0)
            w = _keys_slope_numpy(offset) * inside[:, None] / grid.spacing[d]
        else:
            w = _keys_numpy(offset)
        view = [n] + [4 if e == d else 1 for e in range(grid.n_dim)]
        index = index + taps.reshape(view) * grid.strides[d]
        weight = weight * w.reshape(view)
    return index.reshape(n, -1), weight.reshape(n, -1)


def keys_read(grid, x, values):
    """The Keys reading of grid values at locations, in NumPy:
    ``values`` ``[U]`` or ``[U, B]``, the result ``[N]`` or ``[N, B]``."""
    index, weight = keys_rows(grid, x)
    values = _np.asarray(values, dtype=_np.float64)
    if values.ndim == 1:
        return _np.einsum("nc,nc->n", weight, values[index])
    return _np.einsum("nc,ncb->nb", weight, values[index])


def keys_gradient(grid, x, values):
    """The gradient of the Keys reading of grid values at locations,
    float64.

    Parameters
    ----------
    grid : InducingGrid
    x : array_like
        ``[N, n_dim]`` locations; a coordinate clamped to the readable
        range has no slope along its axis.
    values : array_like
        ``[U]`` or ``[U, B]``.

    Returns
    -------
    ndarray
        ``[N, n_dim]`` or ``[N, B, n_dim]``.
    """
    values = _np.asarray(values, dtype=_np.float64)
    vector = values.ndim == 1
    values = values[:, None] if vector else values
    n = _np.asarray(x).shape[0]
    out = _np.zeros((n, values.shape[1], grid.n_dim))
    for d in range(grid.n_dim):
        index, weight = keys_rows(grid, x, slope_axis=d)
        out[:, :, d] = _np.einsum("nc,ncb->nb", weight, values[index])
    return out[:, 0, :] if vector else out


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
    points : ndarray
        ``[N, n_dim]``, float64: the locations from the grid's first point.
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

        # where the locations are, from the grid's first point: what a prior
        # draw is evaluated at
        self.points = x - grid.origin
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


class GridPoints:
    """A grid read at its own points: ``W`` the identity, in the form of an
    `Interpolation` (one weight per axis, equal to one).

    Parameters
    ----------
    grid : InducingGrid
    dtype : tf.DType
    """

    def __init__(self, grid, dtype=_tf.float32):
        self.grid = grid
        self.dtype = dtype
        n = grid.size
        flat = _np.arange(n)
        multi = _np.stack(_np.unravel_index(flat, grid.shape), axis=1)
        self.index_by_axis = [_tf.constant(multi[:, d:d + 1], _tf.int64)
                              for d in range(grid.n_dim)]
        self.weight_by_axis = [_tf.ones([n, 1], dtype)
                               for _ in range(grid.n_dim)]
        self.index = _tf.constant(flat[:, None], _tf.int64)
        self.weight = _tf.ones([n, 1], dtype)
        self.points = grid.points() - grid.origin
        self.clamped_fraction = 0.0
        self.clamped_per_axis = _np.zeros(grid.n_dim)
        entries = _tf.stack([self.index[:, 0], self.index[:, 0]], axis=1)
        self._matrix = _tf.sparse.SparseTensor(entries, self.weight[:, 0],
                                               [n, n])
        self._squared = self._matrix

    matrix = Interpolation.matrix
    n_rows = Interpolation.n_rows
    apply = Interpolation.apply
    apply_transpose = Interpolation.apply_transpose
    apply_transpose_squared = Interpolation.apply_transpose_squared
    to_dense = Interpolation.to_dense


# the kernel interpolation of a hidden axis (the research prototype's): a
# Gaussian factor at this rate in the distance in ranges, and the jitter
# of its system
KERNEL_RATE = 3.0
KERNEL_JITTER = 1e-8


def kernel_weights(z, nodes, length):
    """Kernel interpolation along a hidden axis, ``w(z) = (K + εI)⁻¹ k(z)``,
    ``K`` and ``k`` a Gaussian factor in ``(z - z') / length`` at
    `KERNEL_RATE`: every grid point read, which a hidden axis -- a few
    points, a range of three or four spacings -- needs where Keys weights
    would err by percents.

    Parameters
    ----------
    z : Tensor
        ``[N]`` hidden values, float64; those outside the axis are clamped
        to its ends.
    nodes : array_like
        ``[g]`` the axis's grid points.
    length : float or Tensor
        The axis's range.

    Returns
    -------
    weight, derivative : Tensor
        ``[N, g]``: the weights and their derivative in ``z``, zero where
        ``z`` was clamped.
    clamped : Tensor
        ``[N]``, boolean.
    """
    nodes = _tf.constant(_np.asarray(nodes, dtype=_np.float64))
    z = _tf.cast(z, _tf.float64)
    length = _tf.cast(length, _tf.float64)
    clamped = (z < nodes[0]) | (z > nodes[-1])
    z = _tf.clip_by_value(z, nodes[0], nodes[-1])
    lag = (nodes[:, None] - nodes[None, :]) / length
    system = _tf.exp(-KERNEL_RATE * lag ** 2) \
        + KERNEL_JITTER * _tf.eye(int(nodes.shape[0]), dtype=_tf.float64)
    chol = _tf.linalg.cholesky(system)
    offset = (z[:, None] - nodes[None, :]) / length
    k = _tf.exp(-KERNEL_RATE * offset ** 2)
    dk = -2.0 * KERNEL_RATE * offset / length * k
    solved = _tf.linalg.cholesky_solve(chol, _tf.transpose(
        _tf.concat([k, dk], axis=0)))
    n = _tf.shape(z)[0]
    weight = _tf.transpose(solved[:, :n])
    derivative = _tf.transpose(solved[:, n:]) \
        * _tf.cast(~clamped, _tf.float64)[:, None]
    return weight, derivative, clamped


class HiddenReading:
    """Rows reading a gridded node's own grid -- the coordinate grid times
    its hidden axes -- through a reading of the coordinate grid, one set of
    rows per realization of the node's hidden inputs.

    A row is ``Σ_c α_c e_{j_c} ⊗ v(h_{s, j_c})``: ``α_c`` the coordinate
    reading's weight on its neighbour ``j_c``, and ``v`` the hidden axes'
    kernel weights at the hidden values realization ``s`` holds at that
    neighbour -- the hidden inputs are known at the coordinate grid's points
    only, so a location between them reads them there (the research's
    ADR-0002). Rows are realization-major, row ``s n + i``.

    Parameters
    ----------
    coordinate : Interpolation or GridPoints
        ``n`` rows reading the coordinate grid.
    hidden : array_like
        ``[S, U_c, n_hidden]``: the hidden inputs at the coordinate grid's
        points, realization by realization.
    axes : list of array_like
        Each hidden axis's grid points.
    ranges : array_like
        Each hidden axis's range.
    dtype : tf.DType

    Attributes
    ----------
    index, weight : Tensor
        ``[S n, K]``, ``K = C G``: the rows over the node's grid, ``C`` the
        coordinate neighbours and ``G`` the hidden grid's size.
    index_by_axis, weight_by_axis : list of Tensor
        The coordinate reading's, repeated for each realization.
    hidden_weight, hidden_derivative : list of Tensor
        ``[S n, C, g_k]`` per hidden axis, at each neighbour.
    points : ndarray
        ``[S n, n_dim + n_hidden]``: each row's location and its hidden
        values interpolated there, from the grid's first point -- what a
        prior draw is evaluated at.
    clamped_fraction : float
        Share of the hidden values read outside their axes.
    """

    def __init__(self, coordinate, hidden, axes, ranges, dtype=_tf.float32):
        hidden = _tf.cast(hidden, _tf.float64)
        n_sim = int(hidden.shape[0])
        n = coordinate.n_rows
        neighbours = coordinate.index
        alpha = _tf.cast(coordinate.weight, _tf.float64)
        c = int(neighbours.shape[1])
        sizes = [len(a) for a in axes]
        size = int(_np.prod(sizes))
        self.dtype = dtype
        self.n_sim = n_sim
        self.n_coordinate_rows = n
        self.hidden_weight, self.hidden_derivative = [], []
        # the hidden values at every row's neighbours, [S, n, C, n_hidden]
        at = _tf.gather(hidden, neighbours, axis=1)
        clamped = _tf.zeros([n_sim, n, c], _tf.bool)
        combined = _tf.ones([n_sim, n, c, 1], _tf.float64)
        ranges = _np.ravel(_np.asarray(ranges, dtype=_np.float64))
        for k, nodes in enumerate(axes):
            w, dw, out = kernel_weights(_tf.reshape(at[..., k], [-1]), nodes,
                                        ranges[k])
            g = sizes[k]
            self.hidden_weight.append(_tf.cast(
                _tf.reshape(w, [n_sim * n, c, g]), dtype))
            self.hidden_derivative.append(_tf.cast(
                _tf.reshape(dw, [n_sim * n, c, g]), dtype))
            clamped = clamped | _tf.reshape(out, [n_sim, n, c])
            combined = _tf.reshape(combined[..., :, None]
                                   * _tf.reshape(w, [n_sim, n, c, 1, g]),
                                   [n_sim, n, c, -1])
        weight = alpha[None, :, :, None] * combined
        index = neighbours[None, :, :, None] * size \
            + _tf.range(size, dtype=_tf.int64)[None, None, None, :]
        index = _tf.broadcast_to(index, [n_sim, n, c, size])
        self.index = _tf.reshape(index, [n_sim * n, c * size])
        self.weight = _tf.cast(_tf.reshape(weight, [n_sim * n, c * size]),
                               dtype)
        self.index_by_axis = [_tf.tile(i, [n_sim, 1])
                              for i in coordinate.index_by_axis]
        self.weight_by_axis = [_tf.tile(x, [n_sim, 1])
                               for x in coordinate.weight_by_axis]
        self.neighbour_weight = _tf.cast(_tf.tile(alpha, [n_sim, 1]), dtype)
        reading = alpha[None, :, :, None] * at
        mean = _tf.reduce_sum(reading, axis=2).numpy()
        lower = _np.array([a[0] for a in axes])
        self.points = _np.concatenate(
            [_np.tile(coordinate.points, [n_sim, 1]),
             mean.reshape(n_sim * n, -1) - lower[None, :]], axis=1)
        live = (alpha > 0)[None, :, :] & _tf.ones([n_sim, 1, 1], _tf.bool)
        self.clamped_fraction = float(_tf.reduce_mean(_tf.cast(
            _tf.reduce_any(clamped & live, axis=2), _tf.float64)))
        self.clamped_per_axis = None
        entries = _tf.stack([
            _tf.repeat(_tf.range(n_sim * n, dtype=_tf.int64), c * size),
            _tf.reshape(self.index, [-1])], axis=1)
        total = int(coordinate.grid.size) * size
        self._matrix = _tf.sparse.reorder(_tf.sparse.SparseTensor(
            entries, _tf.reshape(self.weight, [-1]),
            [n_sim * n, total]))
        self._squared = _tf.sparse.map_values(_tf.square, self._matrix)

    matrix = Interpolation.matrix
    n_rows = Interpolation.n_rows
    apply = Interpolation.apply
    apply_transpose = Interpolation.apply_transpose
    apply_transpose_squared = Interpolation.apply_transpose_squared
    to_dense = Interpolation.to_dense


class WalkReading:
    """Rows reading a gridded node's own grid at the end points of a walk,
    through a reading of the coordinate grid, one set of rows per
    realization of the walk.

    A row is ``Σ_c α_c w(x_s(t_{j_c}))``: ``α_c`` the coordinate reading's
    weight on its neighbour ``j_c`` and ``w`` the node grid's Keys row at
    the point the walk carried that neighbour to -- the walk is known at
    the coordinate grid's points only, so a location between them reads
    it there, as a hidden node is read. Rows are realization-major, row
    ``s n + i``.

    Parameters
    ----------
    coordinate : Interpolation or GridPoints
        ``n`` rows reading the coordinate grid.
    end : array_like
        ``[S, U_c, n_dim]``: where the walk carries each coordinate grid
        point, realization by realization, in the coordinates' frame.
    grid : InducingGrid
        The node's own grid.
    dtype : tf.DType

    Attributes
    ----------
    index, weight : Tensor
        ``[S n, C 4^n_dim]``: the rows over the node's grid, ``C`` the
        coordinate neighbours (an index may repeat across them).
    neighbour_index, neighbour_weight : list of Tensor
        ``[S n, C, 4]`` per axis: each neighbour's Keys row, axis by axis.
    alpha : Tensor
        ``[S n, C]``, the neighbours' weights.
    points : ndarray
        ``[S n, n_dim]``: each row's end point interpolated over its
        neighbours, from the grid's first point -- what a prior draw is
        evaluated at.
    clamped_fraction : float
        Share of the rows reading an end point outside the grid.
    """

    def __init__(self, coordinate, end, grid, dtype=_tf.float32):
        end = _np.asarray(end, dtype=_np.float64)
        n_sim, n_points, n_dim = end.shape
        n = coordinate.n_rows
        neighbours = _np.asarray(coordinate.index)
        alpha = _np.asarray(coordinate.weight, dtype=_np.float64)
        c = neighbours.shape[1]
        self.grid = grid
        self.dtype = dtype
        self.n_sim = n_sim
        self.n_coordinate_rows = n
        flat = end.reshape(-1, n_dim)
        reading = Interpolation(grid, flat, _tf.float64)
        out = grid.clamped(flat).any(axis=1).reshape(n_sim, n_points)
        taps = 4 ** n_dim
        # each realization's Keys rows at the neighbours' end points
        rows = (_np.arange(n_sim)[:, None, None] * n_points
                + neighbours[None, :, :]).reshape(-1)
        index = _np.asarray(reading.index)[rows].reshape(n_sim * n, c * taps)
        weight = (_np.asarray(reading.weight, dtype=_np.float64)[rows]
                  .reshape(n_sim * n, c, taps)
                  * _np.tile(alpha, [n_sim, 1])[:, :, None]) \
            .reshape(n_sim * n, c * taps)
        self.index = _tf.constant(index, _tf.int64)
        self.weight = _tf.constant(weight, dtype)
        self.neighbour_index = [
            _tf.constant(_np.asarray(i)[rows].reshape(n_sim * n, c, 4),
                         _tf.int64) for i in reading.index_by_axis]
        self.neighbour_weight = [
            _tf.constant(_np.asarray(w, dtype=_np.float64)[rows]
                         .reshape(n_sim * n, c, 4), dtype)
            for w in reading.weight_by_axis]
        self.alpha = _tf.constant(_np.tile(alpha, [n_sim, 1]), dtype)
        at = flat[rows].reshape(n_sim * n, c, n_dim)
        self.points = _np.einsum("nc,ncd->nd", _np.tile(alpha, [n_sim, 1]),
                                 at) - grid.origin
        live = _np.tile(alpha > 0, [n_sim, 1])
        clamped = out.reshape(-1)[rows].reshape(n_sim * n, c)
        self.clamped_fraction = float(_np.mean(_np.any(clamped & live,
                                                       axis=1)))
        self.clamped_per_axis = None
        # the readings other code takes per-axis rows from: none here
        self.index_by_axis, self.weight_by_axis = [], []
        # the matrix with each row's repeated indices summed
        flat_index = _np.repeat(_np.arange(n_sim * n, dtype=_np.int64),
                                c * taps) * grid.size + index.reshape(-1)
        unique, inverse = _np.unique(flat_index, return_inverse=True)
        summed = _np.bincount(inverse, weights=weight.reshape(-1))
        entries = _np.stack([unique // grid.size, unique % grid.size], axis=1)
        self._matrix = _tf.sparse.SparseTensor(
            entries, _tf.constant(summed, dtype), [n_sim * n, grid.size])

    matrix = Interpolation.matrix
    n_rows = Interpolation.n_rows
    apply = Interpolation.apply
    apply_transpose = Interpolation.apply_transpose
    to_dense = Interpolation.to_dense


def _sparse_product(matrix, v, transpose):
    vector = len(v.shape) == 1
    v2 = v[:, None] if vector else v
    out = _tf.sparse.sparse_dense_matmul(matrix, v2, adjoint_a=transpose)
    return out[:, 0] if vector else out
