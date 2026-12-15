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
Neighbourhoods of the data, for nearest-data conditioning.

A *neighbourhood* is the `n_near` data nearest a location. Two kinds are
built here, both with a k-d tree and neither with an array of every pair
of data:

- `nearest` gives each prediction row, or the centre of a tile of rows, its
  neighbourhood among all the data (`tile_units` cuts a regular grid into
  the tiles);
- `earlier_nearest` gives each datum its neighbourhood among the data that
  come before it in an *ordering*, which is what a nearest-neighbour
  (Vecchia 1988) likelihood conditions on.

`coarse_to_fine` makes the ordering: the data farthest first, so that the
first data are spread over the whole domain and each one's earlier
neighbours surround it (the max-min ordering of Guinness 2018).

Everything is NumPy and SciPy, to run once outside any traced function;
the indices go into a trace as tensors. Distances are measured in the
coordinates handed in, so an anisotropic kernel wants them transformed
first.

References
----------
Vecchia, A. V. (1988). Estimation and model identification for continuous
spatial processes. *Journal of the Royal Statistical Society B* 50(2),
297-312.

Guinness, J. (2018). Permutation and grouping methods for sharpening
Gaussian process approximations. *Technometrics* 60(4), 415-429.
"""

__all__ = ["coarse_to_fine", "nearest", "earlier_nearest",
           "tile_count", "tile_units"]

import numpy as _np
import scipy.spatial as _spatial

# how many data `coarse_to_fine` orders farthest first by default
_HEAD = 4096


def _as_coordinates(coordinates):
    coordinates = _np.asarray(coordinates, dtype=float)
    if coordinates.ndim != 2:
        raise ValueError("coordinates must be an (n_data, n_dim) array, got "
                         "shape %r" % (coordinates.shape,))
    return coordinates


def coarse_to_fine(coordinates, head=_HEAD, seed=0):
    """
    An ordering of the data that starts spread out and fills in.

    The first `head` positions are taken farthest first among a random
    draw of `head` data: the first is the one nearest their mean, and each
    one after it is the one farthest from all those already taken. The
    remaining data follow in random order. With `head` at least the number
    of data this is the max-min ordering of all of them.

    Farthest first costs one pass over its candidates per datum taken,
    `head ** 2` distances in all, which is why it stops at `head`: past
    the first few thousand data a random order was measured to serve a
    nearest-neighbour likelihood about as well (2 048 data in the plane,
    16 earlier neighbours: the kernel's parameters within a few percent of
    the exact maximum-likelihood ones under either order).

    Parameters
    ----------
    coordinates
        An `(n_data, n_dim)` array.
    head
        How many data are ordered farthest first.
    seed
        Seeds the random draw and the random order; the ordering is the
        same on every call with the same seed.

    Returns
    -------
    numpy.ndarray
        `(n_data,)` integers: `order[j]` is the datum at position `j`.
    """
    coordinates = _as_coordinates(coordinates)
    n_data = coordinates.shape[0]
    if n_data == 0:
        return _np.zeros(0, dtype=_np.int64)
    shuffled = _np.random.Generator(
        _np.random.Philox(seed)).permutation(n_data)
    head = int(min(max(head, 1), n_data))
    pool = shuffled[:head]
    points = coordinates[pool]

    first = int(_np.argmin(_np.sum((points - points.mean(axis=0)) ** 2,
                                   axis=1)))
    taken = _np.empty(head, dtype=_np.int64)
    taken[0] = first
    gap = _np.linalg.norm(points - points[first], axis=1)
    gap[first] = -1.0
    for j in range(1, head):
        far = int(_np.argmax(gap))
        taken[j] = far
        _np.minimum(gap, _np.linalg.norm(points - points[far], axis=1),
                    out=gap)
        gap[far] = -1.0
    return _np.concatenate([pool[taken], shuffled[head:]]).astype(_np.int64)


def nearest(coordinates, rows, n_near, tree=None):
    """
    Each row's `n_near` nearest data.

    Parameters
    ----------
    coordinates
        `(n_data, n_dim)`, the data.
    rows
        `(n_rows, n_dim)`, the locations to find neighbourhoods for.
    n_near
        The size of a neighbourhood.
    tree
        A `scipy.spatial.cKDTree` of `coordinates`, when one is already
        built.

    Returns
    -------
    numpy.ndarray
        `(n_rows, n_near)` indices into the data, nearest first. With fewer
        than `n_near` data the last columns hold `n_data`, which is not an
        index: the mark of an empty place.
    """
    coordinates = _as_coordinates(coordinates)
    rows = _as_coordinates(rows)
    if n_near < 1:
        raise ValueError("n_near must be at least 1, got %r" % (n_near,))
    if tree is None:
        tree = _spatial.cKDTree(coordinates)
    _, found = tree.query(rows, k=int(n_near))
    return _np.asarray(found, dtype=_np.int64).reshape(rows.shape[0], -1)


def earlier_nearest(coordinates, order, n_near):
    """
    Each datum's `n_near` nearest data among those before it in `order`.

    The data are taken in blocks whose size doubles. For the data at
    positions `[start, stop)` a tree of the first `stop` data is queried
    for more neighbours than wanted, and those not earlier are dropped;
    where fewer than `n_near` are left the query is repeated with twice as
    many, so the result is exact.

    Parameters
    ----------
    coordinates
        `(n_data, n_dim)`, the data.
    order
        `(n_data,)`, the datum at each position, as `coarse_to_fine` gives.
    n_near
        The size of a neighbourhood.

    Returns
    -------
    numpy.ndarray
        `(n_data, n_near)` indices into the data: row `i` holds the
        neighbourhood of datum `i`, nearest first. A datum with fewer than
        `n_near` earlier data has `n_data` in its last columns, the mark of
        an empty place; the first datum of the ordering has nothing else.
    """
    coordinates = _as_coordinates(coordinates)
    order = _np.asarray(order, dtype=_np.int64)
    n_data = coordinates.shape[0]
    if _np.any(_np.sort(order) != _np.arange(n_data)):
        raise ValueError("order must hold every datum once")
    if n_near < 1:
        raise ValueError("n_near must be at least 1, got %r" % (n_near,))
    n_near = int(n_near)
    ordered = coordinates[order]
    found = _np.full((n_data, n_near), n_data, dtype=_np.int64)

    start = 1
    while start < n_data:
        stop = min(max(2 * start, n_near + 1), n_data)
        tree = _spatial.cKDTree(ordered[:stop])
        pending = _np.arange(start, stop)
        k = min(2 * n_near + 1, stop)
        while pending.size:
            _, near = tree.query(ordered[pending], k=k)
            near = _np.asarray(near).reshape(pending.size, -1)
            earlier = near < pending[:, None]
            # the earlier ones first, each side keeping its order by distance
            rank = _np.argsort(~earlier, axis=1, kind="stable")
            near = _np.take_along_axis(near, rank, axis=1)
            count = earlier.sum(axis=1)
            wanted = _np.minimum(n_near, pending)
            done = (count >= wanted) | (k >= stop)
            width = min(n_near, near.shape[1])
            kept = _np.minimum(count[done], n_near)
            filled = _np.arange(width)[None, :] < kept[:, None]
            found[order[pending[done]], :width] = _np.where(
                filled, order[near[done, :width]], n_data)
            pending = pending[~done]
            k = min(2 * k, stop)
        start = stop
    return found


def tile_count(shape, cells):
    """How many tiles of `cells` cells per axis cover a grid of `shape`
    cells per axis (the last tile of an axis may be cut short)."""
    shape = _np.asarray(shape, dtype=_np.int64)
    cells = _np.asarray(cells, dtype=_np.int64)
    return int(_np.prod(-(-shape // cells)))


def tile_units(shape, cells, first, count):
    """
    The cells of tiles `first` to `first + count - 1` of a regular grid.

    A tile is a box of `cells` cells per axis; the tiles are numbered with
    the first axis fastest, as the cells are. A tile cut short by the
    grid's edge is padded with copies of its last cell on each axis, marked
    not valid, so that every tile has the same number of cells and a block
    of tiles is one regular array.

    Parameters
    ----------
    shape
        The number of cells along each axis.
    cells
        The cells per tile along each axis; all ones makes every cell a
        tile.
    first, count
        The first tile and how many, fewer at the end of the grid.

    Returns
    -------
    flat, valid
        `(n_tiles, prod(cells))`: the cells' numbers in the grid's own
        order (first axis fastest) and whether each is inside the grid.
    """
    shape = _np.asarray(shape, dtype=_np.int64)
    cells = _np.asarray(cells, dtype=_np.int64)
    per_axis = -(-shape // cells)
    last = min(int(first) + int(count), int(_np.prod(per_axis)))
    tiles = _np.arange(first, last)
    origin = _np.stack(_np.unravel_index(tiles, per_axis, order="F"),
                       axis=-1) * cells
    offsets = _np.indices(tuple(cells)).reshape(len(cells), -1).T
    cell = origin[:, None, :] + offsets[None, :, :]
    valid = _np.all(cell < shape, axis=2)
    flat = _np.ravel_multi_index(
        tuple(_np.minimum(cell, shape - 1).transpose(2, 0, 1)),
        tuple(shape), order="F")
    return flat, valid
