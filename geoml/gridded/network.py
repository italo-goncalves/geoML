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

`Coordinates` holds the coordinate grid: the frame, the spacing, the box. A
`GP` reads it -- alone, or set beside other nodes' outputs by `Concatenate`,
each such column a hidden axis of the GP's own grid -- and every node of a
network is read at the coordinate grid's points, which is where the data
meet the network (`docs/gridded-gp.md`). `Scale`, `Bias` and `Linear` act
point by point on what they read; a `Linear` at the leaf mixes gridded
nodes into the outputs instead. `Walk` moves the coordinate grid's points
along a gridded vector field, and a `GP` reading it reads the moved
points.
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

# a hidden axis's range, in its own spacings: the research's bounds, the
# lower one raised from 2 to 3 by its E11
HIDDEN_RANGE_IN_SPACINGS = (3.0, 4.5)

# the extent of a hidden axis fed straight by a gridded node, whose output
# has unit variance in the prior
UNIT_EXTENT = (-4.0, 4.0)


class Coordinates(_gpr.Parametric):
    """The coordinate grid of a gridded network: a regular grid laid over the
    data in a frame turned by fixed angles, at whose points every node of the
    network is read.

    Parameters
    ----------
    spacing : array_like
        The distance between neighbouring grid points along each axis of
        the turned frame; its length is the number of dimensions.
    azimuth, dip, rake : float
        The frame's angles in degrees, as everywhere in geoML; dip and rake
        are for three dimensions.
    extent : array_like, optional
        ``[2, n_dim]``: the box the grid covers, in the turned frame,
        before padding. By default the training data's; a location outside
        it reads the grid's edge, and a prediction there says so.

    See Also
    --------
    GP : The node that reads it.
    """

    def __init__(self, spacing, azimuth=0.0, dip=0.0, rake=0.0, extent=None):
        super().__init__()
        self.spacing = _np.array(spacing, dtype=float).reshape(-1)
        self.n_dim = len(self.spacing)
        if self.n_dim not in (1, 2, 3):
            raise ValueError("a coordinate grid has one to three dimensions")
        if self.n_dim < 3 and (dip != 0.0 or rake != 0.0):
            raise ValueError("dip and rake are for three dimensions")
        self.angles = (float(azimuth), float(dip), float(rake))
        self.extent = None if extent is None \
            else _np.array(extent, dtype=float).reshape(2, self.n_dim)
        self.grid = None

    @property
    def size(self):
        """The number of columns it gives a node reading it."""
        return self.n_dim

    @property
    def rotation(self):
        """The frame's rotation, ``[n_dim, n_dim]``: frame coordinates are
        ``x @ rotation.T``."""
        matrix = _gmt.rotation_matrix(*self.angles)
        return matrix[:self.n_dim, :self.n_dim]

    def to_frame(self, x):
        """Locations in the turned frame, in float64."""
        return _np.asarray(x, dtype=_np.float64) @ self.rotation.T

    def build(self, x):
        """Lays the grid out over the locations ``x``, or the given
        extent."""
        frame = self.to_frame(x)
        lower, upper = (frame.min(axis=0), frame.max(axis=0)) \
            if self.extent is None else self.extent
        self.grid = _grid.InducingGrid.from_extent(lower, upper, self.spacing)


class GP(_gpr.Parametric):
    """A gridded node: a Gaussian process whose inducing values sit on a
    regular grid, so that their number can match or exceed the data's.

    Its grid is the coordinate grid of the `Coordinates` it reads, times
    one *hidden axis* per column it reads from another node, each of
    ``hidden_points`` points. Reading a `Walk`, its grid is one of the
    coordinates' spacing over the box the walk's end points occupy. The
    ranges are trained along every axis: a coordinate range cannot be
    shorter than the grid can represent, `RANGE_IN_SPACINGS` spacings by
    kernel, and a hidden range lies within `HIDDEN_RANGE_IN_SPACINGS` of
    its axis's spacing. Only a node a likelihood reads directly keeps its
    amplitude; any other has unit variance in the prior, the scale being
    for `Scale`, a `Linear` leaf or a walk's amplitude to set.

    Parameters
    ----------
    parent : Coordinates, Concatenate or Walk
        The coordinates alone, set beside other nodes' outputs, or walked.
    kernel : geoml.kernels._Kernel, optional
        `Gaussian` (the default), `Exponential`, `Matern32` or `Matern52`.
    hidden_points : int
        Grid points along each hidden axis.
    size : int
        Independent outputs sharing the hyperparameters: a walk's field has
        one per dimension.
    isotropic : bool
        One range for every axis, which the GP reading a walk should have:
        the walk already bends the space, and a range per axis would say
        the same thing a second way (see `geoml.latent.GPWalk`). Not with
        hidden axes.

    See Also
    --------
    geoml.gridded.GriddedVGP : The model built on it.
    """

    def __init__(self, parent, kernel=None, hidden_points=13, size=1,
                 isotropic=False):
        super().__init__()
        self.parent = parent
        self._register(parent)
        self.walk = parent if isinstance(parent, Walk) else None
        self.coordinates, self.hidden_sources = _sources(parent)
        if hidden_points < 2 * _grid.KEYS_SUPPORT:
            raise ValueError("a hidden axis needs at least %d points"
                             % (2 * _grid.KEYS_SUPPORT))
        if isotropic and self.hidden_sources:
            raise ValueError("an isotropic gridded GP reads no hidden axis")
        self.hidden_points = int(hidden_points)
        self._size = int(size)
        self.isotropic = bool(isotropic)
        self.kernel = _kr.Gaussian() if kernel is None else kernel
        _prior.kernel_mixture(self.kernel)
        n_axes = 1 if self.isotropic else self.n_dim + self.n_hidden
        self._add_parameter("ranges", _gpr.PositiveParameter(
            _np.ones(n_axes), _np.full(n_axes, 1e-9), _np.full(n_axes, 1e9)))
        self._add_parameter("amplitude", _gpr.PositiveParameter(
            1.0, 0.05, 5.0))
        self.walk_extent = None

    @property
    def size(self):
        """The number of outputs."""
        return self._size

    @property
    def n_dim(self):
        """The coordinate axes."""
        return self.coordinates.n_dim

    @property
    def n_hidden(self):
        """The hidden axes."""
        return len(self.hidden_sources)

    @property
    def spacing(self):
        return self.coordinates.spacing

    @property
    def grid(self):
        """The coordinate grid."""
        return self.coordinates.grid

    def to_frame(self, x):
        """Locations in the coordinates' turned frame, in float64."""
        return self.coordinates.to_frame(x)

    def fixed_extent(self):
        """Which hidden axes have the fixed extent `UNIT_EXTENT`: those fed
        straight by a gridded node."""
        return [isinstance(node, GP) for node, _ in self.hidden_sources]

    def build(self, x):
        """Bounds the coordinate ranges by the coordinate grid (built over
        ``x`` if it is not yet) and the hidden ranges by `UNIT_EXTENT`.

        The lower bound of a coordinate range is what the spacing can
        represent, the upper three times the grid's extent, and a range
        starts at their geometric mean unless it was already set inside
        them.
        """
        if self.coordinates.grid is None:
            self.coordinates.build(x)
        grid = self.coordinates.grid
        shortest = RANGE_IN_SPACINGS[type(self.kernel)] * self.spacing
        width = (_np.array(grid.shape) - 1.0) * self.spacing
        longest = _np.maximum(3.0 * width, 2.0 * shortest)
        if self.isotropic:
            shortest = shortest.max(keepdims=True)
            longest = longest.max(keepdims=True)
        if self.walk is not None and self.walk_extent is None:
            # where an identity walk leaves the points: the coordinate grid
            points = grid.points()
            self.walk_extent = _np.stack([points.min(axis=0),
                                          points.max(axis=0)])
        self.set_hidden_extent(_np.tile(_np.array(UNIT_EXTENT)[:, None],
                                        [1, self.n_hidden]),
                               coordinates=(shortest, longest))

    def set_hidden_extent(self, extent, coordinates=None):
        """Sets the hidden axes' extent, ``[2, n_hidden]``, and with it the
        hidden ranges' bounds; a range outside its new bounds is moved to
        their geometric mean. ``coordinates`` gives the coordinate ranges'
        bounds when they are being set too."""
        self.hidden_extent = _np.array(extent, dtype=float).reshape(
            2, self.n_hidden)
        spacing = (self.hidden_extent[1] - self.hidden_extent[0]) \
            / (self.hidden_points - 1.0)
        lower = HIDDEN_RANGE_IN_SPACINGS[0] * spacing
        upper = HIDDEN_RANGE_IN_SPACINGS[1] * spacing
        ranges = self.parameters["ranges"]
        start = _np.array(ranges.get_value().numpy(), dtype=float)
        bounds = (_np.array(ranges._back_transform(
                      ranges.min_transformed).numpy(), dtype=float).reshape(-1),
                  _np.array(ranges._back_transform(
                      ranges.max_transformed).numpy(), dtype=float).reshape(-1))
        n_coordinate = 1 if self.isotropic else self.n_dim
        if coordinates is not None:
            bounds[0][:n_coordinate], bounds[1][:n_coordinate] = coordinates
        bounds[0][n_coordinate:], bounds[1][n_coordinate:] = lower, upper
        fresh = _np.all(start == 1.0)
        outside = (start < bounds[0]) | (start > bounds[1])
        ranges.set_limits(bounds[0], bounds[1])
        if fresh or _np.any(outside):
            middle = _np.sqrt(bounds[0] * bounds[1])
            ranges.set_value(_np.where(fresh | outside, middle, start))

    def own_grid(self):
        """The node's grid: the coordinate grid times the hidden axes, or,
        reading a walk, a grid of the coordinates' spacing over the end
        points' box."""
        grid = self.coordinates.grid
        if self.walk is not None:
            return _grid.InducingGrid.from_extent(
                self.walk_extent[0], self.walk_extent[1], self.spacing)
        if self.n_hidden == 0:
            return grid
        lower, upper = self.hidden_extent
        spacing = (upper - lower) / (self.hidden_points - 1.0)
        return _grid.InducingGrid(
            _np.concatenate([grid.origin, lower]),
            _np.concatenate([grid.spacing, spacing]),
            tuple(grid.shape) + (self.hidden_points,) * self.n_hidden)

    def prior(self, dtype):
        """The prior over the node's grid at the current parameters."""
        return _prior.KroneckerPrior(
            self.own_grid(), self.kernel,
            _np.asarray(self.parameters["ranges"].get_value()),
            float(self.parameters["amplitude"].get_value()), dtype)


class Concatenate(_gpr.Parametric):
    """Nodes' outputs side by side.

    Read by a `GP`, it holds the `Coordinates` and the columns that become
    the GP's hidden axes; at a `Linear` leaf, the gridded nodes it mixes.

    Parameters
    ----------
    *parents
        `Coordinates` or gridded nodes.

    See Also
    --------
    Linear : What mixes gridded nodes into a leaf's outputs.
    """

    def __init__(self, *parents):
        super().__init__()
        if not parents or not all(isinstance(p, _NODES) for p in parents):
            raise TypeError("a gridded Concatenate takes gridded nodes")
        self.parents = list(parents)
        for parent in self.parents:
            self._register(parent)

    @property
    def size(self):
        """The number of outputs."""
        return sum(p.size for p in self.parents)

    @property
    def members(self):
        """The gridded GP nodes, in order."""
        return [p for p in self.parents if isinstance(p, GP)]


class Scale(_gpr.Parametric):
    """Each of a node's outputs times a positive factor of its own, trained.

    Parameters
    ----------
    parent
        A gridded node.
    """

    def __init__(self, parent):
        super().__init__()
        if not isinstance(parent, _NODES) or isinstance(parent, Coordinates):
            raise TypeError("a gridded Scale takes a gridded node")
        self.parent = parent
        self._register(parent)
        self._add_parameter("scale", _gpr.PositiveParameter(
            _np.ones(parent.size), _np.full(parent.size, 0.1),
            _np.full(parent.size, 10.0)))

    @property
    def size(self):
        return self.parent.size


class Bias(_gpr.Parametric):
    """Each of a node's outputs plus an offset of its own, trained.

    Parameters
    ----------
    parent
        A gridded node.
    """

    def __init__(self, parent):
        super().__init__()
        if not isinstance(parent, _NODES) or isinstance(parent, Coordinates):
            raise TypeError("a gridded Bias takes a gridded node")
        self.parent = parent
        self._register(parent)
        self._add_parameter("bias", _gpr.RealParameter(
            _np.zeros(parent.size), _np.full(parent.size, -3.0),
            _np.full(parent.size, 3.0)))

    @property
    def size(self):
        return self.parent.size


class Linear(_gpr.Parametric):
    """Linear combinations of a node's outputs, ``φ_o = Σ_l M_lo u_l``.

    At the leaf it is the linear model of coregionalization: it mixes
    gridded nodes -- a `GP`, or several set side by side by `Concatenate`
    -- into the outputs, with one joint site per measured output at each
    location, the nodes' amplitudes fixed at one and the weights carrying
    the scale. Anywhere else it acts point by point on what it reads.

    The weights start as the identity -- output ``o`` reading input ``o``
    -- which is the right start where the warping has whitened the outputs;
    initialization belongs to the warping.

    Parameters
    ----------
    parent
        A gridded node.
    size : int
        The number of outputs.

    See Also
    --------
    geoml.latent.Linear : The scattered model's counterpart, a different
        class.
    """

    def __init__(self, parent, size=1):
        super().__init__()
        if not isinstance(parent, _NODES):
            raise TypeError("a gridded Linear takes a gridded node")
        self.parent = parent
        self._size = int(size)
        self._register(parent)
        n_in = parent.size
        self._add_parameter("weights", _gpr.RealParameter(
            _np.eye(n_in, self._size), _np.full([n_in, self._size], -10.0),
            _np.full([n_in, self._size], 10.0)))

    @property
    def size(self):
        """The number of outputs."""
        return self._size

    @property
    def members(self):
        """The gridded nodes it mixes at a leaf, in order."""
        if isinstance(self.parent, GP):
            return [self.parent]
        if isinstance(self.parent, Concatenate) \
                and len(self.parent.members) == len(self.parent.parents):
            return self.parent.members
        raise TypeError("a Linear leaf mixes gridded GP nodes, alone or set "
                        "side by side by Concatenate")

    @property
    def mixing(self):
        """``M``, ``[n_inputs, size]``."""
        return _np.asarray(self.parameters["weights"].get_value(),
                           dtype=_np.float64)


class Walk(_gpr.Parametric):
    """A walk along a gridded vector field: the coordinate grid's points
    moved ``n_steps`` Euler steps of ``step`` times the field, times a
    trained amplitude, the field read afresh where each step lands,

        x_{k+1} = x_k + step · amp · v(x_k),

    along the field's posterior mean: every realization of the network
    walks the same path. A `GP` reading the walk reads the end points, on a
    grid of its own over the box they occupy. The gridded counterpart of
    `geoml.latent.GPWalk`; ``step * n_steps * amp`` is the walk's reach.

    The field's ranges are bounded above by half its grid's width along
    each axis (`model.WALK_RANGE_SHARE`), so that it bends the space
    locally rather than turning it whole, and its grid sites start pinned
    at zero, an identity walk the E-step releases.

    A step is invertible while ``step · amp`` times the field's slope stays
    below one, and the model refuses, during a search, any candidate whose
    step passes that bound on the field's shortest range
    (`model.LIPSCHITZ`): the walk bends the space without folding it, a
    fold being allowed only as the composite of many small steps.

    Parameters
    ----------
    field : GP
        The vector field: a gridded node reading the coordinates alone, with
        one output per dimension.
    step : float
        The step, in the coordinates' units.
    n_steps : int
        The steps.
    reach : float, optional
        How far the walk can carry a point, ``step * n_steps * amp``: given,
        the amplitude is set to ``reach / (step * n_steps)`` and held there;
        left out, it is searched from one.

    See Also
    --------
    geoml.latent.GPWalk : The scattered model's counterpart.
    """

    def __init__(self, field, step=0.01, n_steps=5, reach=None):
        super().__init__()
        if not isinstance(field, GP) or field.hidden_sources \
                or field.walk is not None:
            raise TypeError("a gridded walk's field is a gridded GP reading "
                            "the coordinates alone")
        if field.size != field.n_dim:
            raise ValueError("the field needs one output per dimension (%d), "
                             "not %d" % (field.n_dim, field.size))
        self.field = field
        self._register(field)
        self.step = float(step)
        self.n_steps = int(n_steps)
        self._add_parameter("amp", _gpr.PositiveParameter(1.0, 1e-4, 1e4))
        if reach is not None:
            self.parameters["amp"].set_value(reach / (step * n_steps))
            self.parameters["amp"].fix()

    @property
    def size(self):
        return self.field.n_dim

    @property
    def coordinates(self):
        return self.field.coordinates

    @property
    def amplitude(self):
        return float(self.parameters["amp"].get_value())


_NODES = (Coordinates, GP, Concatenate, Scale, Bias, Linear, Walk)


def _sources(parent):
    """The `Coordinates` a GP reads and the ``(node, column)`` of each of its
    hidden columns, in order."""
    if isinstance(parent, Coordinates):
        return parent, []
    if isinstance(parent, Walk):
        return parent.coordinates, []
    if not isinstance(parent, Concatenate):
        raise TypeError("a gridded GP reads a Coordinates, alone or set "
                        "beside other nodes by Concatenate")
    coordinates = [p for p in parent.parents if isinstance(p, Coordinates)]
    if len(coordinates) != 1:
        raise ValueError("a gridded GP reads exactly one Coordinates")
    hidden = [(p, c) for p in parent.parents
              if not isinstance(p, Coordinates) for c in range(p.size)]
    return coordinates[0], hidden


# the catalogue lists these as internal while the gridded GP is unreleased:
# a gridded network trains without gradients, which GeoScape's workflow
# has no step for yet (`geoml.catalogue`; `docs/gridded-gp.md`, stage 7)
for _category, _classes in (
        ("input", (Coordinates,)),
        ("latent", (GP,)),
        ("function", (Scale, Bias, Linear, Walk)),
        ("operation", (Concatenate,))):
    for _class in _classes:
        _class._catalogue = {"category": _category, "stability": "internal"}
