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

"""The inducing grid: the regular, axis-aligned set of locations at which a
gridded node holds its inducing values.

Its geometry is a handful of numbers kept in float64, whatever precision the
node computes in: a location is turned into its position in grid units,
``(x - origin) / spacing``, before anything is cast, which is what keeps
mine coordinates exact.
"""

import numpy as _np

# grid points read on each side of a location by Keys cubic interpolation,
# and so the padding that keeps every location inside the grid
KEYS_SUPPORT = 2

# how far outside the readable range (in spacings) a location may lie
# before it counts as clamped, so that rounding at the border does not
CLAMP_TOLERANCE = 1e-9


class InducingGrid:
    """A regular, axis-aligned grid, flattened in C order (axis 0 slowest).

    Parameters
    ----------
    origin : array_like
        The first grid point, one coordinate per axis.
    spacing : array_like
        The distance between neighbouring grid points along each axis.
    shape : sequence of int
        Grid points along each axis.

    See Also
    --------
    InducingGrid.from_extent : The usual constructor.
    """

    def __init__(self, origin, spacing, shape):
        self.origin = _np.array(origin, dtype=_np.float64).reshape(-1)
        self.spacing = _np.array(spacing, dtype=_np.float64).reshape(-1)
        self.shape = tuple(int(g) for g in shape)
        if not len(self.origin) == len(self.spacing) == len(self.shape):
            raise ValueError("origin, spacing and shape need one entry per "
                             "axis")
        if _np.any(self.spacing <= 0):
            raise ValueError("the spacing must be positive")
        if any(g < 2 * KEYS_SUPPORT for g in self.shape):
            raise ValueError("Keys interpolation needs at least %d grid "
                             "points along every axis" % (2 * KEYS_SUPPORT))

    @classmethod
    def from_extent(cls, lower, upper, spacing, pad=KEYS_SUPPORT):
        """The grid covering a box, padded by ``pad`` grid points.

        Parameters
        ----------
        lower, upper : array_like
            The box's corners.
        spacing : array_like
            A scalar, or one spacing per axis.
        pad : int
            Grid points added beyond the box on each side; the default is
            what Keys interpolation reads, so every location in the box
            reads real grid points.

        Returns
        -------
        InducingGrid
            Its first point at ``lower - pad * spacing`` and its last at or
            just beyond ``upper + pad * spacing``.
        """
        lower = _np.array(lower, dtype=_np.float64).reshape(-1)
        upper = _np.array(upper, dtype=_np.float64).reshape(-1)
        spacing = _np.broadcast_to(
            _np.array(spacing, dtype=_np.float64), lower.shape)
        if _np.any(upper < lower):
            raise ValueError("upper must not be below lower")
        intervals = _np.ceil((upper - lower) / spacing - 1e-9).astype(int)
        return cls(lower - pad * spacing, spacing, intervals + 1 + 2 * pad)

    @property
    def n_dim(self):
        """Number of axes."""
        return len(self.shape)

    @property
    def size(self):
        """Number of grid points."""
        return int(_np.prod(self.shape, dtype=_np.int64))

    @property
    def strides(self):
        """C-order strides, in grid points."""
        return tuple(int(_np.prod(self.shape[d + 1:], dtype=_np.int64))
                     for d in range(self.n_dim))

    @property
    def axes(self):
        """The coordinates of the grid points along each axis."""
        return [self.origin[d] + self.spacing[d] * _np.arange(g)
                for d, g in enumerate(self.shape)]

    def points(self):
        """All the grid points, ``[size, n_dim]``, in C order.

        Holds ``size * n_dim`` numbers: for small grids.
        """
        mesh = _np.meshgrid(*self.axes, indexing="ij")
        return _np.stack([m.reshape(-1) for m in mesh], axis=1)

    def readable_range(self):
        """The box Keys interpolation can read without clamping: one
        spacing inside the grid on each side.

        Returns
        -------
        lower, upper : ndarray
        """
        g = _np.array(self.shape, dtype=_np.float64)
        return (self.origin + self.spacing,
                self.origin + (g - 2.0) * self.spacing)

    def clamped(self, x):
        """Which coordinates lie outside the readable range.

        Parameters
        ----------
        x : array_like
            ``[N, n_dim]`` locations.

        Returns
        -------
        ndarray
            ``[N, n_dim]``, boolean.
        """
        x = _np.asarray(x, dtype=_np.float64)
        lower, upper = self.readable_range()
        tolerance = CLAMP_TOLERANCE * self.spacing
        return (x < lower - tolerance) | (x > upper + tolerance)
