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

A *neighbourhood* is the data a location conditions on: the `n_near` data
nearest it, or, with a `SearchEllipsoid`, the nearest of those inside an
ellipsoid centred on it, at most a given number in each octant of the
ellipsoid's own axes. Two kinds are built here, both with a k-d tree and
neither with an array of every pair of data:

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
the indices go into a trace as tensors. Without a search ellipsoid
distances are measured in the coordinates handed in, so an anisotropic
kernel wants them transformed first; with one the coordinates are the
data's own, and distances are measured in the ellipsoid's metric.

References
----------
Vecchia, A. V. (1988). Estimation and model identification for continuous
spatial processes. *Journal of the Royal Statistical Society B* 50(2),
297-312.

Guinness, J. (2018). Permutation and grouping methods for sharpening
Gaussian process approximations. *Technometrics* 60(4), 415-429.
"""

__all__ = ["SearchEllipsoid", "coarse_to_fine", "nearest",
           "earlier_nearest", "tile_count", "tile_units"]

import numpy as _np
import scipy.spatial as _spatial

import geoml.parameter as _gpr

# how many data `coarse_to_fine` orders farthest first by default
_HEAD = 4096
# the most numbers a query of a neighbourhood holds at once
_BUDGET = 1 << 22
# rotating by an angle leaves roundoff of this size in the ellipsoid's units:
# a point on the surface counts as inside, and one on a sector's boundary
# plane goes to the positive side, whatever the angle
_EDGE_TOLERANCE = 1e-9
_EDGE = 1.0 + _EDGE_TOLERANCE


def _as_coordinates(coordinates):
    coordinates = _np.asarray(coordinates, dtype=float)
    if coordinates.ndim != 2:
        raise ValueError("coordinates must be an (n_data, n_dim) array, got "
                         "shape %r" % (coordinates.shape,))
    return coordinates


class SearchEllipsoid(_gpr.Parametric):
    """
    The ellipsoid that limits a neighbourhood, as a kriging plan states it.

    A datum is a candidate for a location only if it lies inside the
    ellipsoid centred on the location. The ellipsoid's own axes cut the
    candidates into sectors, the octants in three dimensions, the quadrants
    in two and the two halves in one; at most `max_per_octant` of each
    sector's candidates are kept, those nearest the location, and then at
    most `n_near` of all, nearest first. A neighbourhood may hold fewer than
    `n_near` data, or none.

    The ellipsoid's shape is stated as the `Anisotropy2D` and
    `Anisotropy3D` transforms state a kernel's: `azimuth` is measured
    clockwise from north and is aligned with `maxrange`, and in three
    dimensions `dip` and `rake` turn the axes as the transform's do
    (`geoml.transform`). The radii are in the data's own coordinates, not
    in multiples of a range. Distances, here and in the choice of the
    nearest data of a sector, are measured in the ellipsoid's metric, the
    distance in units of the radii along its axes (the usual search of
    kriging programs, not the kernel's metric).

    Parameters
    ----------
    maxrange
        The radius along the longest axis. In one dimension, the only radius.
    midrange
        The radius along the intermediate axis, in three dimensions only;
        `maxrange` if left out.
    minrange
        The radius along the shortest axis, in two or three dimensions;
        the intermediate radius if left out, so that two dimensions search
        a circle and three a disc or a sphere. At most the one before it.
    azimuth
        Degrees, clockwise from north, of the longest axis, in two or three
        dimensions.
    dip
        Degrees, in three dimensions only, as `Anisotropy3D`.
    rake
        Degrees, in three dimensions only, as `Anisotropy3D`.
        `azimuth`, `dip` and `rake` are used as given: the `Anisotropy`
        transforms clip theirs to their ranges (azimuth 0 to 180 in two
        dimensions, dip 0 to 90, rake -90 to 90), so the two agree only
        inside them.
    max_per_octant
        How many data at most are kept in each sector; `None` sets no limit.
    min_data
        A location with fewer data than this inside its ellipsoid, once the
        limit per sector is applied, is treated as having none.

    Raises
    ------
    ValueError
        For a radius that is not positive and finite, radii out of order,
        `max_per_octant` or `min_data` below 1, or, when the ellipsoid meets
        data, one stated for another number of dimensions than theirs.

    Notes
    -----
    A datum on a sector's boundary, or at the location itself, belongs to
    the positive side of the axis. Finding a neighbourhood costs
    `O(2^d max_per_octant log N)` per location while every sector holds
    that many candidates; a location near the edge of the data, with an
    empty sector, looks at every datum inside its ellipsoid, `O(c)` of them.
    """
    _catalogue = {}

    def __init__(self, maxrange: float, midrange: "float | None" = None,
                 minrange: "float | None" = None, azimuth: float = 0.0,
                 dip: float = 0.0, rake: float = 0.0,
                 max_per_octant: "int | None" = None, min_data: int = 1):
        super().__init__()
        given = [r for r in (maxrange, midrange, minrange) if r is not None]
        if not all(_np.isfinite(r) and r > 0 for r in given):
            raise ValueError("the radii must be positive and finite, got %r"
                             % ((maxrange, midrange, minrange),))
        if (midrange is not None and midrange > maxrange) or (
                minrange is not None
                and minrange > (maxrange if midrange is None else midrange)):
            raise ValueError("the radii must satisfy maxrange >= midrange >= "
                             "minrange, got %r"
                             % ((maxrange, midrange, minrange),))
        if max_per_octant is not None and (
                int(max_per_octant) != max_per_octant or max_per_octant < 1):
            raise ValueError("max_per_octant must be None or an integer of "
                             "at least 1, got %r" % (max_per_octant,))
        if int(min_data) != min_data or min_data < 1:
            raise ValueError("min_data must be an integer of at least 1, "
                             "got %r" % (min_data,))
        self.maxrange = float(maxrange)
        self.midrange = None if midrange is None else float(midrange)
        self.minrange = None if minrange is None else float(minrange)
        self.azimuth = float(azimuth)
        self.dip = float(dip)
        self.rake = float(rake)
        self.max_per_octant = None if max_per_octant is None \
            else int(max_per_octant)
        self.min_data = int(min_data)

    def __repr__(self):
        return "SearchEllipsoid(%s)" % ", ".join(
            "%s=%r" % (name, getattr(self, name)) for name in (
                "maxrange", "midrange", "minrange", "azimuth", "dip", "rake",
                "max_per_octant", "min_data"))

    def _axes(self, n_dim):
        """The matrix whose columns are the ellipsoid's axes, scaled by
        their radii, `[d, d]`, in the data's coordinates: the product of
        rotations and radii the `Anisotropy` transforms build (their `anis`
        is its transpose)."""
        if n_dim not in (1, 2, 3):
            raise ValueError("a search ellipsoid works in 1, 2 or 3 "
                             "dimensions, the data have %d" % n_dim)
        stated = {"midrange": self.midrange, "minrange": self.minrange,
                  "azimuth": self.azimuth, "dip": self.dip,
                  "rake": self.rake}
        # what a dimension does not have must be left at its default
        absent = {1: ("midrange", "minrange", "azimuth", "dip", "rake"),
                  2: ("midrange", "dip", "rake"), 3: ()}[n_dim]
        wrong = [name for name in absent if stated[name] not in (None, 0.0)]
        if wrong:
            raise ValueError("this search ellipsoid states %s, which %d "
                             "dimension(s) do not have"
                             % (", ".join(wrong), n_dim))
        mid = self.maxrange if self.midrange is None else self.midrange
        low = mid if self.minrange is None else self.minrange
        azimuth = _np.radians(self.azimuth)
        if n_dim == 1:
            return _np.array([[self.maxrange]])
        if n_dim == 2:
            angle = _np.pi / 2 - azimuth
            rot = _np.array([[_np.cos(angle), -_np.sin(angle)],
                             [_np.sin(angle), _np.cos(angle)]])
            return rot @ _np.diag([self.maxrange, low])
        dip, rake = -_np.radians(self.dip), _np.radians(self.rake)
        rx = _np.array([[_np.cos(rake), 0, _np.sin(rake)],
                        [0, 1, 0],
                        [-_np.sin(rake), 0, _np.cos(rake)]])
        ry = _np.array([[1, 0, 0],
                        [0, _np.cos(dip), -_np.sin(dip)],
                        [0, _np.sin(dip), _np.cos(dip)]])
        rz = _np.array([[_np.cos(azimuth), _np.sin(azimuth), 0],
                        [-_np.sin(azimuth), _np.cos(azimuth), 0],
                        [0, 0, 1]])
        # the transform's x and y axes are switched: the longest radius is
        # the second column
        return rz @ ry @ rx @ _np.diag([mid, self.maxrange, low])

    def unit_coordinates(self, coordinates):
        """
        Coordinates in the ellipsoid's own frame, in units of its radii.

        Parameters
        ----------
        coordinates
            `(n, n_dim)`, in the data's coordinates; only differences of
            rows are read.

        Returns
        -------
        numpy.ndarray
            `(n, n_dim)`. The distance between two rows is their distance
            in the ellipsoid's metric: at most 1 where one lies inside the
            ellipsoid centred on the other. These are the coordinates
            `Anisotropy2D` and `Anisotropy3D` give with the same radii and
            angles.
        """
        coordinates = _as_coordinates(coordinates)
        return coordinates @ _np.linalg.inv(
            self._axes(coordinates.shape[1])).T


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


def _within(tree, rows, n_near, radius, per_octant, min_data, earlier=None):
    """
    The neighbourhoods `nearest` and `earlier_nearest` both choose with.

    Each row's candidates are the points of `tree` within `radius` of it
    (and, with `earlier`, before it); in each sector of the axes at most
    `per_octant` of them are kept, the nearest; then at most `n_near` of all
    are, nearest first. Exact: a row's query is repeated, asking for twice as
    many points, until it holds `n_near` kept points or reaches the edge of
    the ball, since every point not yet seen is farther than those kept.
    A row left with fewer than `min_data` is left with none.

    Parameters
    ----------
    tree
        A `cKDTree` of the points, `tree.data` being the points themselves.
    rows
        `(n_rows, n_dim)`, in the points' coordinates.
    n_near
        At most this many are kept.
    radius
        A number, or `(n_rows,)`; `numpy.inf` for none.
    per_octant
        The most in a sector, or `None`.
    min_data
        The fewest a neighbourhood may hold.
    earlier
        `(n_rows,)` positions: only the points before it count for a row.

    Returns
    -------
    numpy.ndarray
        `(n_rows, n_near)` indices into the points, nearest first, and the
        number of points in the last columns where there are fewer.
    """
    points = tree.data
    n_points, dim = points.shape
    n_rows = rows.shape[0]
    found = _np.full((n_rows, n_near), n_points, dtype=_np.int64)
    radius = _np.broadcast_to(_np.asarray(radius, dtype=float), (n_rows,))
    n_sector = 2 ** dim
    # a ball is searched a little wider, and cut where `radius` says
    bound = radius.max() * _EDGE if n_rows else 0.0
    k = 2 * n_near + 1
    if per_octant is not None:
        k = max(k, 2 * n_sector * per_octant)
    k = min(k, n_points)
    pending = _np.arange(n_rows)
    while pending.size:
        still = []
        step = max(1, _BUDGET // (k * (dim + 2)))
        for first in range(0, pending.size, step):
            part = pending[first:first + step]
            reach = radius[part]
            distance, near = tree.query(rows[part], k=k,
                                        distance_upper_bound=bound)
            distance = distance.reshape(part.size, -1)
            near = near.reshape(part.size, -1)
            keep = (distance <= reach[:, None] * _EDGE) & (near < n_points)
            if earlier is not None:
                keep &= near < earlier[part][:, None]
            if per_octant is not None:
                delta = points[_np.minimum(near, n_points - 1)] \
                    - rows[part][:, None, :]
                sector = ((delta >= -_EDGE_TOLERANCE) << _np.arange(dim)
                          ).sum(axis=2)
                capped = _np.zeros_like(keep)
                for s in range(n_sector):
                    here = keep & (sector == s)
                    capped |= here & (_np.cumsum(here, axis=1) <= per_octant)
                keep = capped
            keep &= _np.cumsum(keep, axis=1) <= n_near
            # whatever is not seen is farther than all that is
            done = (keep.sum(axis=1) >= n_near) \
                | (distance[:, -1] > reach * _EDGE) | (k >= n_points)
            slot = _np.cumsum(keep, axis=1) - 1
            row, column = _np.nonzero(keep & done[:, None])
            found[part[row], slot[row, column]] = near[row, column]
            still.append(part[~done])
        pending = _np.concatenate(still)
        k = min(2 * k, n_points)
    found[(found < n_points).sum(axis=1) < min_data] = n_points
    return found


def nearest(coordinates, rows, n_near, tree=None, search=None, radius=1.0,
            per_octant=None):
    """
    Each row's neighbourhood: its `n_near` nearest data, or, with a
    `search`, the nearest of those inside the search ellipsoid.

    Parameters
    ----------
    coordinates
        `(n_data, n_dim)`, the data.
    rows
        `(n_rows, n_dim)`, the locations to find neighbourhoods for.
    n_near
        The size of a neighbourhood, at most.
    tree
        A `scipy.spatial.cKDTree` of `coordinates`, when one is already
        built; of `search.unit_coordinates(coordinates)` with a `search`.
    search
        A `SearchEllipsoid`. Then `coordinates` and `rows` are the data's
        own, not transformed, and distances are those of the ellipsoid.
    radius
        With a `search`, the ellipsoid's size in its own units, 1 being the
        ellipsoid itself, as a number or one per row: a tile of rows takes
        the neighbourhood of its centre with the ellipsoid enlarged by the
        tile's half-diagonal.
    per_octant
        With a `search`, the most data in a sector, in place of the
        search's own `max_per_octant` (a tile takes a multiple of it).

    Returns
    -------
    numpy.ndarray
        `(n_rows, n_near)` indices into the data, nearest first. Where
        there are fewer than `n_near` the last columns hold `n_data`, which
        is not an index: the mark of an empty place. A row with no data
        inside its ellipsoid is all empty places.
    """
    coordinates = _as_coordinates(coordinates)
    rows = _as_coordinates(rows)
    if n_near < 1:
        raise ValueError("n_near must be at least 1, got %r" % (n_near,))
    if search is None:
        if tree is None:
            tree = _spatial.cKDTree(coordinates)
        _, found = tree.query(rows, k=int(n_near))
        return _np.asarray(found, dtype=_np.int64).reshape(rows.shape[0], -1)
    if tree is None:
        tree = _spatial.cKDTree(search.unit_coordinates(coordinates))
    return _within(
        tree, search.unit_coordinates(rows), int(n_near), radius,
        search.max_per_octant if per_octant is None else per_octant,
        search.min_data)


def earlier_nearest(coordinates, order, n_near, search=None):
    """
    Each datum's neighbourhood among the data before it in `order`: the
    `n_near` nearest, or, with a `search`, the nearest of those inside the
    search ellipsoid centred on it.

    The data are taken in blocks whose size doubles. For the data at
    positions `[start, stop)` a tree of the first `stop` data is queried
    for more neighbours than wanted, and those not earlier are dropped;
    where fewer than `n_near` are left the query is repeated with twice as
    many, so the result is exact.

    Parameters
    ----------
    coordinates
        `(n_data, n_dim)`, the data; the data's own, not transformed, with
        a `search`.
    order
        `(n_data,)`, the datum at each position, as `coarse_to_fine` gives.
    n_near
        The size of a neighbourhood, at most.
    search
        A `SearchEllipsoid`, which limits the neighbourhood as it does a
        prediction row's.

    Returns
    -------
    numpy.ndarray
        `(n_data, n_near)` indices into the data: row `i` holds the
        neighbourhood of datum `i`, nearest first. A datum with fewer than
        `n_near` earlier data, or with fewer inside its ellipsoid, has
        `n_data` in its last columns, the mark of an empty place; the first
        datum of the ordering has nothing else.
    """
    coordinates = _as_coordinates(coordinates)
    order = _np.asarray(order, dtype=_np.int64)
    n_data = coordinates.shape[0]
    if _np.any(_np.sort(order) != _np.arange(n_data)):
        raise ValueError("order must hold every datum once")
    if n_near < 1:
        raise ValueError("n_near must be at least 1, got %r" % (n_near,))
    n_near = int(n_near)
    if search is None:
        ordered, radius, per_octant, min_data = coordinates[order], \
            _np.inf, None, 1
    else:
        ordered, radius, per_octant, min_data = \
            search.unit_coordinates(coordinates[order]), 1.0, \
            search.max_per_octant, search.min_data
    found = _np.full((n_data, n_near), n_data, dtype=_np.int64)

    start = 1
    while start < n_data:
        stop = min(max(2 * start, n_near + 1), n_data)
        block = _within(_spatial.cKDTree(ordered[:stop]),
                        ordered[start:stop], n_near, radius, per_octant,
                        min_data, earlier=_np.arange(start, stop))
        found[order[start:stop]] = _np.where(
            block < stop, order[_np.minimum(block, stop - 1)], n_data)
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
