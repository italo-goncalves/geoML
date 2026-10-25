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

"""The nodes of a gridded network.

So far `GP`, a gridded node reading the coordinates, and the two operations
a leaf mixing several of them needs: `Concatenate`, which sets them side by
side, and `Linear`, which mixes them into the outputs. Hidden axes and the
walk come with the stages that use them (`docs/gridded-gp.md`).
"""

import numpy as _np

import geoml.kernels as _kr
import geoml.math.geometry as _gmt
import geoml.parameter as _gpr
from geoml.gridded import grid as _grid
from geoml.gridded import prior as _prior

# the shortest range a grid can represent, in spacings: the ratio at which
# the interpolated covariance errs by 1% (the research's E2), except the
# exponential's, whose 1% needs 176 and which was usable at 50 to 100 on
# sparse data (its E10b)
RANGE_IN_SPACINGS = {_kr.Gaussian: 6.1, _kr.Matern52: 9.8,
                     _kr.Matern32: 15.0, _kr.Exponential: 50.0}


class GP(_gpr.Parametric):
    """A gridded node: a Gaussian process whose inducing values sit on a
    regular grid, so that their number can match or exceed the data's.

    The grid is laid out over the data in a frame turned by fixed angles,
    so that its axes can lie along the geology, and the ranges are trained
    along those axes. A range cannot be shorter than the grid can represent,
    which sets its lower bound: `RANGE_IN_SPACINGS` spacings, by kernel.

    Parameters
    ----------
    spacing : array_like
        The distance between neighbouring grid points along each axis of
        the turned frame; its length is the number of dimensions.
    kernel : geoml.kernels._Kernel, optional
        `Gaussian` (the default), `Exponential`, `Matern32` or `Matern52`.
    azimuth, dip, rake : float
        The frame's angles in degrees, as everywhere in geoML; dip and rake
        are for three dimensions.
    extent : array_like, optional
        ``[2, n_dim]``: the box the grid covers, in the turned frame,
        before padding. By default the training data's; a location outside
        it reads the grid's edge, and a prediction there says so.

    See Also
    --------
    geoml.gridded.GriddedVGP : The model built on it.
    """

    def __init__(self, spacing, kernel=None, azimuth=0.0, dip=0.0,
                 rake=0.0, extent=None):
        super().__init__()
        self.spacing = _np.array(spacing, dtype=float).reshape(-1)
        self.n_dim = len(self.spacing)
        if self.n_dim not in (1, 2, 3):
            raise ValueError("a gridded node has one to three dimensions")
        if self.n_dim < 3 and (dip != 0.0 or rake != 0.0):
            raise ValueError("dip and rake are for three dimensions")
        self.kernel = _kr.Gaussian() if kernel is None else kernel
        _prior.kernel_mixture(self.kernel)
        self.angles = (float(azimuth), float(dip), float(rake))
        self.extent = None if extent is None \
            else _np.array(extent, dtype=float).reshape(2, self.n_dim)
        self.grid = None
        self._add_parameter("ranges", _gpr.PositiveParameter(
            _np.ones(self.n_dim), _np.full(self.n_dim, 1e-9),
            _np.full(self.n_dim, 1e9)))
        self._add_parameter("amplitude", _gpr.PositiveParameter(
            1.0, 0.05, 5.0))

    @property
    def rotation(self):
        """The frame's rotation, ``[n_dim, n_dim]``: frame coordinates are
        ``x @ rotation.T``."""
        matrix = _gmt.rotation_matrix(*self.angles)
        return matrix[:self.n_dim, :self.n_dim]

    def to_frame(self, x):
        """Locations in the node's turned frame, in float64."""
        return _np.asarray(x, dtype=_np.float64) @ self.rotation.T

    def build(self, x):
        """Lays the grid out over the locations ``x`` (or the given
        extent) and bounds the ranges by it.

        The lower bound is what the spacing can represent, the upper three
        times the grid's extent, and a range starts at their geometric mean
        unless it was already set inside them.
        """
        frame = self.to_frame(x)
        lower, upper = (frame.min(axis=0), frame.max(axis=0)) \
            if self.extent is None else self.extent
        self.grid = _grid.InducingGrid.from_extent(lower, upper, self.spacing)
        shortest = RANGE_IN_SPACINGS[type(self.kernel)] * self.spacing
        width = (_np.array(self.grid.shape) - 1.0) * self.spacing
        longest = _np.maximum(3.0 * width, 2.0 * shortest)
        ranges = self.parameters["ranges"]
        start = _np.asarray(ranges.get_value())
        outside = (start < shortest) | (start > longest)
        ranges.set_limits(shortest, longest)
        if _np.all(start == 1.0) or _np.any(outside):
            ranges.set_value(_np.sqrt(shortest * longest))

    def prior(self, dtype):
        """The prior over the grid at the current parameters."""
        return _prior.KroneckerPrior(
            self.grid, self.kernel,
            _np.asarray(self.parameters["ranges"].get_value()),
            float(self.parameters["amplitude"].get_value()), dtype)


class Concatenate(_gpr.Parametric):
    """Gridded nodes side by side, one output each, independent in the
    prior.

    Parameters
    ----------
    *parents : GP
        The nodes, each on its own grid with its own kernel and ranges.

    See Also
    --------
    Linear : What mixes them into a leaf's outputs.
    """

    def __init__(self, *parents):
        super().__init__()
        if not parents or not all(isinstance(p, GP) for p in parents):
            raise TypeError("a gridded Concatenate takes gridded GP nodes")
        self.parents = list(parents)
        for parent in self.parents:
            self._register(parent)

    @property
    def size(self):
        """The number of outputs."""
        return len(self.parents)

    @property
    def members(self):
        """The gridded nodes, in order."""
        return list(self.parents)


class Linear(_gpr.Parametric):
    """The linear model of coregionalization: ``size`` outputs, each a
    weighted sum of the parent's,

        φ_o(x) = Σ_l M_lo u_l(x),

    with one joint site per measured output at each location. The parents'
    amplitudes are fixed at one, the weights carrying the scale.

    The weights start as the identity -- output ``o`` reading parent
    ``o`` -- which is the right start where the warping has whitened the
    outputs; initialization belongs to the warping.

    Parameters
    ----------
    parent : GP or Concatenate
    size : int
        The number of outputs.

    See Also
    --------
    geoml.latent.Linear : The scattered model's counterpart, a different
        class.
    """

    def __init__(self, parent, size=1):
        super().__init__()
        if not isinstance(parent, (GP, Concatenate)):
            raise TypeError("a gridded Linear takes a gridded GP or "
                            "Concatenate")
        self.parent = parent
        self._size = int(size)
        self._register(parent)
        n_in = len(self.members)
        self._add_parameter("weights", _gpr.RealParameter(
            _np.eye(n_in, self._size), _np.full([n_in, self._size], -10.0),
            _np.full([n_in, self._size], 10.0)))

    @property
    def size(self):
        """The number of outputs."""
        return self._size

    @property
    def members(self):
        """The gridded nodes it reads, in order."""
        return [self.parent] if isinstance(self.parent, GP)             else self.parent.members

    @property
    def mixing(self):
        """``M``, ``[n_members, size]``."""
        return _np.asarray(self.parameters["weights"].get_value(),
                           dtype=_np.float64)
