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

"""`GriddedVGP`, the model whose latent network is a gridded one.

A model of its own beside `VGPNetwork`, sharing its containers and
likelihoods but no bound, and fitted without gradients: its
hyperparameters are searched by Bayesian optimization (`bo`), and with a
Gaussian likelihood on a shallow network its sites follow from them in
closed form.

A network with hidden nodes is propagated realization by realization: each
hidden node's posterior, carried by one *grid site* per point of the
coordinate grid, is drawn `REALIZATIONS` times, and every node reading it
is read once per draw -- its sites shared across the draws, each read with
a weight of one over their number (the research's spec, §8). The leaf's
sites follow from the data by CVI, the hidden nodes' from the leaf's
by the diagonal of the Gauss-Newton matrix (`docs/gridded-gp.md`).
"""

import warnings as _warnings
import zlib as _zlib

import numpy as _np
import scipy.linalg as _la
import scipy.sparse as _sparse
import tensorflow as _tf

import geoml._progress as _progress
import geoml.likelihood as _lk
import geoml.models as _models
import geoml.parameter as _gpr
import geoml.warping as _warp
from geoml.gridded import bo as _bo
from geoml.gridded import expectations as _ex
from geoml.gridded import interpolation as _interp
from geoml.gridded import link as _link
from geoml.gridded import network as _network
from geoml.gridded import posterior as _post
from geoml.gridded import prior as _prior

# the box BO searches: each parameter's bounds, narrowed to this many
# transformed units either side of its starting value
BOX_WIDTH = 3.0

# random Fourier features per realization, and the realizations the
# variance estimate reads beside the ones stored
FEATURES = 2048
VARIANCE_DRAWS = 32

# Lanczos steps of the variance's exact part, past the dense range
VARIANCE_STEPS = 100

# a row takes the corrected variance only where its Monte Carlo part is at
# most this share of the pathwise estimate (the research's hybrid rule)
_HYBRID_SHARE = 0.5

# prediction rows whose exact variance is computed at once
_EXACT_CHUNK = 256

# the E-step: a site's starting precision, the floor a precision is
# clipped to, the step and its warm-up (the research's defaults, its E6),
# the damped step, the most sweeps and the change at which they stop, and
# the share of clipped sites that calls for damping: a quarter, a share the
# research's diverging runs passed (96-100%) and its converging ones did not
# (Walker's Student's t converged with 5% clipped, 16% at the peak; its E6)
SITE_START = 1e-2
SITE_FLOOR = 1e-8
STEP, WARM_UP, DAMPED_STEP = 0.5, 5, 0.1
SWEEPS, SWEEP_TOLERANCE = 30, 1e-6
CLIPPED_SHARE = 0.25

# the hidden nodes' realizations a network is propagated with: on E11, 4
# predict as 16 do on average but their scores spread over seeds 8 to 14
# times as much and their bound by ten nats, where 8 bring both close to
# 16's at a third of their cost (`docs/benchmarks/gridded_realizations.py`)
REALIZATIONS = 8

# a hidden axis read from anything but a gridded node spans these quantiles
# of the values it reads, widened by this share of their spread each side
HIDDEN_QUANTILES = (0.001, 0.999)
HIDDEN_PADDING = 0.1

# a walk's step is invertible while step * amp * slope < 1, and the slope of
# a unit-variance field over its range is bounded by this (the spec's c_L):
# the slope matrix's largest 2-norm over a grid, times the range, measured
# 8 to 11 on prior draws of the Gaussian, Matern 5/2 and 3/2 alike, so 18
# keeps a step's slope at 0.6 at most (stage 6's gate 1; the standard
# deviation's three times was 7.4 for the Gaussian, and 5% of the grid's
# cells folded at 95% of the bound it gave)
LIPSCHITZ = 18.0

# a walk's field starts pinned at zero by grid sites of this precision, an
# identity walk the E-step releases: at the field's prior each realization
# deformed the space at random and the search took the amplitude to zero
# (E11's walk at amp 0.00075), where the field's statistics vanish with it
WALK_START_PRECISION = 1e4

# the walk's experimental remedies (stage 6, after its second gate failed):
# ``mean`` walks the field's posterior mean rather than each realization's
# draw; ``longest`` caps the field's ranges at that share of the grid's
# width; ``accept`` keeps a field update only where the bound rises,
# halving the step up to `WALK_BACKTRACKS` times; ``newton`` steps the
# field by the full Gauss-Newton matrix rather than its diagonal. Read at
# construction; a model keeps its own copy, `GriddedVGP.walk_options`
WALK_OPTIONS = dict(mean=False, longest=None, accept=False, newton=False)
WALK_BACKTRACKS = 4


def _cap_ranges(field, share):
    """Bounds a field's ranges above by ``share`` of its grid's width along
    each axis, the range restarted at the geometric mean of its bounds."""
    ranges = field.parameters["ranges"]
    lower = _np.array(ranges._back_transform(ranges.min_transformed).numpy(),
                      dtype=float).reshape(-1)
    upper = _np.array(ranges._back_transform(ranges.max_transformed).numpy(),
                      dtype=float).reshape(-1)
    width = (_np.array(field.grid.shape) - 1.0) * field.spacing
    upper = _np.maximum(_np.minimum(upper, share * width), 1.01 * lower)
    ranges.set_limits(lower, upper)
    ranges.set_value(_np.sqrt(lower * upper))


def _zscores(warping):
    links = list(warping.warpings) if isinstance(
        warping, _warp.ChainedWarping) else [warping]
    return [w for w in links if isinstance(w, _warp.ZScore)]


def _topological(leaf):
    """The nodes the leaf reads, parents before children, each once."""
    order, seen = [], set()

    def visit(node):
        if id(node) in seen:
            return
        seen.add(id(node))
        for parent in _parents(node):
            visit(parent)
        order.append(node)

    visit(leaf)
    return order


def _parents(node):
    if isinstance(node, _network.Concatenate):
        return list(node.parents)
    if isinstance(node, _network.Coordinates):
        return []
    if isinstance(node, _network.Walk):
        return [node.field]
    return [node.parent]


class _Unit:
    """One posterior over gridded values, carried by sites: the leaf's (data
    sites) or one column of a hidden node's (grid sites), with what reading
    it needs."""

    def __init__(self, link, beta, ytilde, keys, key, node=None, column=0):
        self.link = link
        self.beta = beta
        self.ytilde = ytilde
        self.keys = keys
        self.key = key
        self.node = node
        self.column = column
        self.residual, _ = link.residual()
        self.posterior = _post.SitePosterior(link, beta)


class GriddedVGP(_models._GPModel):
    """A Gaussian process on a regular grid of inducing values, fitted
    without gradients.

    The hyperparameters -- the nodes' ranges and amplitudes, the weights of
    `Linear` and `Scale` nodes, the offsets of `Bias` nodes, the noise and
    whatever the warpings train -- are searched by Bayesian optimization of
    the log marginal likelihood under Gaussian likelihoods on a shallow
    network, and of the evidence lower bound at sites updated by CVI
    otherwise; the variance the interpolation cannot represent is collapsed
    into the likelihood. A `ZScore` in a warping is fixed once initialized,
    its scale being the amplitude's and the noise's to set, and a constant
    prior mean per output takes its place, profiled out in closed form
    where the marginal likelihood is.

    The data meet the model as they meet `VGPNetwork`: each likelihood
    reads its variable's columns through its warping, and one site stands
    for each warped column measured at each location. A vector variable
    whose warping mixes its columns (a PCA, say) is read the same way, the
    noise being independent between the warped columns.

    A network with hidden nodes -- gridded nodes another reads -- is
    propagated with `REALIZATIONS` draws of each, read at the points of the
    one coordinate grid they share, and a prediction mixes the draws.

    TensorFlow's TF32 matmuls are switched off when the model is built:
    they would cost float32 three of its digits on a GPU, and no float64
    code reads the setting.

    Parameters
    ----------
    data : geoml.data.PointData
        The training data.
    variables : dict
        ``{name: likelihood}``; the likelihoods' columns, in order, are the
        leaf's outputs.
    latent_network : geoml.gridded.GP or geoml.gridded.Linear
        A `GP` for one output; a `Linear` over one or several `GP` nodes,
        of the outputs' number, for several.
    options : geoml.models._ModelOptions, optional
        Verbosity, prediction batch size and the seed.

    Examples
    --------
    .. code-block:: python

        node = geoml.gridded.GP(geoml.gridded.Coordinates([5.0, 5.0]),
                                kernel=geoml.kernels.Matern32())
        model = geoml.gridded.GriddedVGP(
            data, {"V": geoml.likelihood.Gaussian()}, node)
        model.train(evaluations=100)
        model.predict(grid)

    Two latent fields mixed into three metals:

    .. code-block:: python

        coordinates = geoml.gridded.Coordinates([0.01, 0.01])
        a = geoml.gridded.GP(coordinates)
        b = geoml.gridded.GP(coordinates)
        leaf = geoml.gridded.Linear(geoml.gridded.Concatenate(a, b), size=3)
        model = geoml.gridded.GriddedVGP(
            data, {"Metals": geoml.likelihood.Gaussian(warping)}, leaf)

    A hidden node the leaf reads beside the coordinates:

    .. code-block:: python

        coordinates = geoml.gridded.Coordinates([0.04, 0.04])
        hidden = geoml.gridded.GP(coordinates)
        leaf = geoml.gridded.GP(geoml.gridded.Concatenate(coordinates, hidden),
                                hidden_points=9)
    """

    def __init__(self, data, variables, latent_network, options=None):
        super().__init__(options=_models._ModelOptions() if options is None
                         else options)
        _tf.config.experimental.enable_tensor_float_32_execution(False)
        if not isinstance(variables, dict) or not variables:
            raise ValueError("a gridded model takes its variables as "
                             "{name: likelihood}")
        for likelihood in variables.values():
            _ex.check(likelihood)
        if not isinstance(latent_network, (_network.GP, _network.Linear)):
            raise TypeError("the latent network must be a geoml.gridded.GP "
                            "or Linear")
        self.data = data
        self.variables = list(variables.keys())
        self.likelihoods = list(variables.values())
        self.leaf = latent_network
        self.members = [latent_network] \
            if isinstance(latent_network, _network.GP) \
            else latent_network.members
        self._nodes = _topological(latent_network)
        member_ids = {id(m) for m in self.members}
        self._hidden = [n for n in self._nodes if isinstance(n, _network.GP)
                        and id(n) not in member_ids]
        # members first, so a shallow model keys its draws as it always did
        self._gps = self.members + self._hidden
        self._walks = [n for n in self._nodes
                       if isinstance(n, _network.Walk)]
        for member in self.members:
            if member.size != 1:
                raise ValueError("a node the likelihoods read has one output")
        for node in self._gps:
            if node.walk is not None and id(node) not in member_ids:
                raise ValueError("a walk is read by the leaf, or a member "
                                 "of a Linear leaf, for now")
        self.deep = any(g.n_hidden or g.walk is not None for g in self._gps)
        if self.deep and len({id(g.coordinates) for g in self._gps}) != 1:
            raise ValueError("a gridded network with hidden nodes is read on "
                             "one coordinate grid: every node must read the "
                             "same Coordinates")
        sizes = [lik.size for lik in self.likelihoods]
        self._columns = _np.cumsum([0] + sizes)
        self.n_outputs = int(self._columns[-1])
        leaf_size = 1 if isinstance(latent_network, _network.GP) \
            else latent_network.size
        if leaf_size != self.n_outputs:
            raise ValueError("the leaf has %d outputs and the likelihoods %d "
                             "columns" % (leaf_size, self.n_outputs))
        for member in self._gps:
            if data.n_dim != member.n_dim:
                raise ValueError("a node has %d dimensions and the data %d"
                                 % (member.n_dim, data.n_dim))
        self._n_dim = data.n_dim
        self.dtype = _tf.float32
        self.n_realizations = REALIZATIONS if self.deep else 1
        self._gaussian = all(_ex.family(lik) is _lk.Gaussian
                             for lik in self.likelihoods)
        # the marginal likelihood is closed only on a shallow network
        self._closed = self._gaussian and not self.deep
        unit_amplitude = self._hidden if isinstance(
            latent_network, _network.GP) else self._gps
        for node in unit_amplitude:
            # the weights or a Scale carry the scale
            node.parameters["amplitude"].set_value(1.0)
            node.parameters["amplitude"].fix()

        # which locations each likelihood measures, and the sites: one per
        # measured output at each location, location-major
        measured = []
        for name in self.variables:
            y, has_value = data.variables[name].get_measurements()
            measured.append((_np.asarray(y, dtype=float),
                             _np.all(_np.asarray(has_value) == 1.0, axis=1)))
        rows = _np.any([m for _, m in measured], axis=0)
        self._rows = _np.flatnonzero(rows)
        self._measured = [m[rows] for _, m in measured]
        self.y = [y[rows][m] for (y, _), m in zip(measured, self._measured)]
        locations, outputs = [], []
        for k, m in enumerate(self._measured):
            for c in range(sizes[k]):
                locations.append(_np.flatnonzero(m))
                outputs.append(_np.full(m.sum(), self._columns[k] + c))
        locations = _np.concatenate(locations)
        outputs = _np.concatenate(outputs)
        order = _np.lexsort([outputs, locations])
        self._site_location = locations[order]
        self._site_output = outputs[order]
        # each output's sites in location order, the order of its
        # likelihood's measured rows
        self._output_sites = [_np.flatnonzero(self._site_output == o)
                              for o in range(self.n_outputs)]
        n_sites = len(self._site_location)

        coordinates = _np.asarray(data.coordinates, dtype=float)[self._rows]
        for node in self._gps:
            node.build(coordinates)
        self.walk_options = dict(WALK_OPTIONS)
        if self.walk_options["longest"] is not None:
            for walk in self._walks:
                _cap_ranges(walk.field, self.walk_options["longest"])

        # the leaf, then the likelihoods, then the means, then the sites: a
        # save stores the parameters by registration order
        self._register(self.leaf)
        for likelihood in self.likelihoods:
            self._register(likelihood)
        # a constant mean per output: profiled out where the marginal
        # likelihood is closed, searched otherwise, but a probit's, whose
        # shift is already one
        self._mean_names = []
        for name, likelihood in zip(self.variables, self.likelihoods):
            key = "mean" if len(self.variables) == 1 else "mean_" + name
            shape = [] if likelihood.size == 1 else [likelihood.size]
            self._add_parameter(key, _gpr.RealParameter(
                _np.zeros(shape), _np.full(shape, -1e300),
                _np.full(shape, 1e300),
                fixed=self._closed or not hasattr(likelihood, "warping")))
            self._mean_names.append(key)
        if not self._closed:
            # one site per measurement: its location times its precision,
            # and its precision, updated by the E-step and saved with the
            # model so that a reloaded one predicts at once
            self._add_parameter("site_location", _gpr.RealParameter(
                _np.zeros(n_sites), _np.full(n_sites, -1e300),
                _np.full(n_sites, 1e300), fixed=True))
            self._add_parameter("site_precision", _gpr.RealParameter(
                _np.full(n_sites, SITE_START), _np.zeros(n_sites),
                _np.full(n_sites, 1e300), fixed=True))
        # each hidden node's grid sites, at its prior to start with (a column
        # each where it has several outputs) and a walk's field pinned at
        # zero, each hidden axis's extent and each walk reader's box, all
        # saved so that a reloaded model reads its hidden nodes where it
        # left them
        fields = [id(w.field) for w in self._walks]
        for i, node in enumerate(self._hidden):
            shape = [node.grid.size] if node.size == 1 \
                else [node.grid.size, node.size]
            start = WALK_START_PRECISION if id(node) in fields \
                else SITE_START
            self._add_parameter("grid_location_%d" % i, _gpr.RealParameter(
                _np.zeros(shape), _np.full(shape, -1e300),
                _np.full(shape, 1e300), fixed=True))
            self._add_parameter("grid_precision_%d" % i, _gpr.RealParameter(
                _np.full(shape, start), _np.zeros(shape),
                _np.full(shape, 1e300), fixed=True))
        for i, node in enumerate(self._gps):
            if node.n_hidden:
                self._add_parameter("hidden_extent_%d" % i, _gpr.RealParameter(
                    node.hidden_extent, _np.full([2, node.n_hidden], -1e300),
                    _np.full([2, node.n_hidden], 1e300), fixed=True))
            if node.walk is not None:
                self._add_parameter("walk_extent_%d" % i, _gpr.RealParameter(
                    node.walk_extent, _np.full([2, node.n_dim], -1e300),
                    _np.full([2, node.n_dim], 1e300), fixed=True))

        stored = data.metadata.get("declustering")
        for likelihood, y, m in zip(self.likelihoods, self.y,
                                    self._measured):
            weights = None if stored is None else _np.asarray(
                stored.values, dtype=float).ravel()[self._rows][m]
            likelihood.initialize(y, weights=weights)
            if hasattr(likelihood, "warping"):
                for zscore in _zscores(likelihood.warping):
                    for parameter in zscore.parameters.values():
                        parameter.fix()
        self.e_step_log = []

        self._interpolations = [_interp.Interpolation(
            m.grid, m.to_frame(coordinates), self.dtype)
            for m in self.members]
        self._grid_points = {}
        clamped = max(w.clamped_fraction for w in self._interpolations)
        if clamped > 0:
            _warnings.warn("%.1f%% of the training data lie outside the grid "
                           "and read its edge" % (100 * clamped))
        self.training_log = []
        self._train_calls = 0

    def __repr__(self):
        variables = "\n".join(" \t%s (%s)" % (v, type(lik).__name__)
                              for v, lik in zip(self.variables,
                                                self.likelihoods))
        grids = "\n".join(" \t%s points, spacing %s%s"
                          % (m.grid.shape, list(m.spacing),
                             ", %d hidden axes" % m.n_hidden
                             if m.n_hidden else "")
                          for m in self._gps)
        return "Gridded variational GP model\n\nVariables:\n%s\n\nGrids:\n%s" \
            "\n" % (variables, grids)

    # ---- parameters ---------------------------------------------------------
    def _searched(self):
        """The unfixed parameters, in registration order."""
        return [p for p in self._all_parameters if not p.fixed]

    def _theta(self):
        return _np.concatenate([_np.asarray(p.variable).ravel()
                                for p in self._searched()])

    def _set_theta(self, theta):
        at = 0
        for p in self._searched():
            n = int(_np.prod(p.shape))
            p.variable.assign(_np.reshape(theta[at:at + n], p.shape))
            p.refresh()
            at += n

    def _box(self):
        """``[n, 2]``: each parameter's bounds, in its transformed units,
        narrowed to `BOX_WIDTH` either side of where it stands."""
        rows = []
        for p in self._searched():
            v = _np.asarray(p.variable).ravel()
            lo = _np.broadcast_to(_np.asarray(p.min_transformed), p.shape) \
                .ravel()
            hi = _np.broadcast_to(_np.asarray(p.max_transformed), p.shape) \
                .ravel()
            rows.append(_np.stack([_np.maximum(lo, v - BOX_WIDTH),
                                   _np.minimum(hi, v + BOX_WIDTH)], axis=1))
        return _np.concatenate(rows, axis=0)

    def _names(self):
        """One name per searched number, ``Owner.parameter``."""
        owners = {}

        def walk(obj):
            for key, p in obj.parameters.items():
                owners.setdefault(id(p), "%s.%s" % (type(obj).__name__, key))
            for child in obj._children:
                walk(child)

        walk(self)
        return [owners[id(p)] for p in self._searched()
                for _ in range(int(_np.prod(p.shape)))]

    def _mixing(self):
        return _np.ones([1, 1]) if isinstance(self.leaf, _network.GP) \
            else self.leaf.mixing

    def _means(self):
        """The constant prior mean of each output, ``[O]``."""
        return _np.concatenate([_np.ravel(
            self.parameters[key].get_value()) for key in self._mean_names])

    def _set_means(self, values):
        for k, key in enumerate(self._mean_names):
            part = values[self._columns[k]:self._columns[k + 1]]
            self.parameters[key].set_value(
                _np.reshape(part, self.parameters[key].shape))

    def _groups(self):
        """``(likelihood, column, sites)`` for every output."""
        for k, likelihood in enumerate(self.likelihoods):
            for c in range(likelihood.size):
                yield likelihood, c, self._output_sites[self._columns[k] + c]

    def _measurements(self):
        """Each site's measurement as its likelihood reads it -- warped, for
        a continuous one -- and the warpings' log-Jacobians, summed over the
        measured rows."""
        y_sites = _np.zeros(len(self._site_location))
        jacobian = 0.0
        for k, (likelihood, y) in enumerate(zip(self.likelihoods, self.y)):
            if hasattr(likelihood, "warping"):
                likelihood.warping.refresh()
                y_warped, log_derivative = likelihood.warping.forward(y)
                y = _np.asarray(y_warped)
                jacobian += float(_np.sum(_np.asarray(log_derivative)))
            for c in range(likelihood.size):
                y_sites[self._output_sites[self._columns[k] + c]] = y[:, c]
        return y_sites, jacobian

    def _noise(self):
        """Each site's noise variance, under Gaussian likelihoods."""
        per_output = _np.concatenate(
            [_np.ravel(lik.parameters["noise"].get_value())
             for lik in self.likelihoods])
        return per_output[self._site_output]

    # ---- the network ----------------------------------------------------------
    def _points(self, node):
        """The coordinate grid read at its own points, kept."""
        grid = node.grid
        if id(grid) not in self._grid_points:
            self._grid_points[id(grid)] = _interp.GridPoints(grid, self.dtype)
        return self._grid_points[id(grid)]

    def _extent_parameter(self, node):
        return self.parameters["hidden_extent_%d" % self._gps.index(node)]

    def _hidden_inputs(self, node, outputs, refresh):
        """A node's hidden inputs at the coordinate grid's points, ``[S, U_c,
        n_hidden]``, its axes' extent set (from these values where
        ``refresh`` and an axis is not fixed) and its prior's ranges bounded
        by it."""
        values = _np.stack([_np.asarray(outputs[id(source)])[..., c]
                            for source, c in node.hidden_sources], axis=-1)
        parameter = self._extent_parameter(node)
        extent = _np.array(parameter.get_value().numpy(), dtype=float)
        if refresh:
            fixed = node.fixed_extent()
            for k in range(node.n_hidden):
                if fixed[k]:
                    extent[:, k] = _network.UNIT_EXTENT
                    continue
                lo, hi = _np.quantile(values[..., k], HIDDEN_QUANTILES)
                if hi <= lo:
                    lo, hi = lo - 0.5, hi + 0.5
                pad = HIDDEN_PADDING * (hi - lo)
                extent[:, k] = lo - pad, hi + pad
            parameter.set_value(extent)
        node.set_hidden_extent(extent)
        return values

    def _axes(self, node):
        grid = node.own_grid()
        return grid.axes[node.n_dim:]

    def _reading(self, node, coordinate, inputs):
        """``node``'s rows through a reading of the coordinate grid: through
        its hidden axes where it has any (``inputs`` its hidden values), at
        a walk's end points where it reads one (``inputs`` the end points),
        as the coordinate reading itself otherwise."""
        if node.walk is not None:
            return _interp.WalkReading(coordinate, inputs, node.own_grid(),
                                       self.dtype)
        if not node.n_hidden:
            return coordinate
        ranges = _np.asarray(node.parameters["ranges"].get_value())
        return _interp.HiddenReading(coordinate, inputs, self._axes(node),
                                     ranges[node.n_dim:], self.dtype)

    def _walk_extent(self, node, end, refresh):
        """Sets a walk reader's box from the end points where ``refresh`` (the
        quantiles of `HIDDEN_QUANTILES`), from its saved one otherwise."""
        parameter = self.parameters["walk_extent_%d" % self._gps.index(node)]
        if refresh:
            flat = _np.asarray(end).reshape(-1, node.n_dim)
            parameter.set_value(_np.quantile(flat, HIDDEN_QUANTILES, axis=0))
        node.walk_extent = _np.array(parameter.get_value().numpy(),
                                     dtype=float)

    def _walk(self, walk, hidden, path=False):
        """The walk's end points, ``[S, U_c, n_dim]``: the coordinate grid's
        points moved along each realization of the field, read afresh at
        every step; with ``path`` every step's points, ``[K + 1, S, U_c,
        n_dim]``."""
        field = walk.field
        x = _np.broadcast_to(field.grid.points()[None],
                             (self.n_realizations, field.grid.size,
                              field.n_dim)).copy()
        steps = [x]
        scale = walk.step * walk.amplitude
        for _ in range(walk.n_steps):
            x = x + scale * self._field_values(field, hidden[id(field)], x)
            steps.append(x)
        return _np.stack(steps) if path else x

    def _field_grid(self, field, columns):
        """Each realization of the field at its grid points, ``[S, U_c,
        n_dim]``: the prior draw there plus the posterior's correction,
        Matheron's rule at the points where it is exact."""
        rows = self._own_rows(columns[0][0], self.n_realizations)
        out = []
        for unit, state, _ in columns:
            if "realized" not in state and self.walk_options["mean"]:
                # every realization walks the posterior mean
                state["realized"] = _np.broadcast_to(
                    self._grid_mean(unit, state)[None],
                    rows.shape).copy()
            elif "realized" not in state:
                # once per pass: the state is the pass's
                _, _, draws, _ = self._read(state, unit.link, variance=False)
                draws = _np.asarray(draws, float)
                state["realized"] = _np.stack(
                    [draws[rows[s], s] for s in range(self.n_realizations)])
            out.append(state["realized"])
        return _np.stack(out, axis=-1)

    def _field_values(self, field, columns, x):
        """Each realization of the field at its own points, ``[S, n,
        n_dim]``: its grid values read by Keys -- the walk of the research's
        spec, §8.1, the field's own sub-grid residual left out, a percent of
        its covariance at the spacing rule. A point beyond the grid's
        readable box reads the box's edge, so the field holds its edge value
        outside."""
        n_sim = x.shape[0]
        values = self._field_grid(field, columns)
        clipped = _np.clip(x, *field.grid.readable_range())
        return _np.stack([_interp.keys_read(field.grid, clipped[s], values[s])
                          for s in range(n_sim)])

    def _field_slopes(self, field, columns, x):
        """The field's derivatives at each realization's points, ``[S, n,
        n_dim (component), n_dim (direction)]``, from its Keys reading:
        none along an axis where the point is beyond the readable box."""
        n_sim = x.shape[0]
        values = self._field_grid(field, columns)
        lower, upper = field.grid.readable_range()
        clipped = _np.clip(x, lower, upper)
        inside = (x >= lower) & (x <= upper)
        return _np.stack([_interp.keys_gradient(field.grid, clipped[s],
                                                values[s])
                          * inside[s][:, None, :] for s in range(n_sim)])

    def _folds(self):
        """Whether some walk's step could fold the space: ``step · amp`` times
        the field's slope bound, `LIPSCHITZ` over its shortest range, at one
        or more."""
        for walk in self._walks:
            field = walk.field
            shortest = float(_np.min(field.parameters["ranges"].get_value()))
            if walk.step * walk.amplitude * LIPSCHITZ >= shortest:
                return True
        return False

    def _forward(self, refresh=False):
        """Realization-wise propagation at the current parameters and sites.

        Returns
        -------
        outputs : dict
            ``id(node) -> [S, U_c, size]``: every node but the leaf at the
            coordinate grid's points, realization by realization.
        hidden : dict
            ``id(node) -> [(unit, state, inputs)]`` of each hidden node, a
            triple per output.
        inputs : dict
            ``id(member) -> [S, U_c, n_hidden]``, the hidden inputs of each
            of the leaf's members that has any, or the end points of the
            walk it reads.
        """
        n_sim = self.n_realizations
        outputs, hidden, inputs = {}, {}, {}
        if not self.deep:
            return outputs, hidden, inputs
        member_ids = {id(m) for m in self.members}
        for node in self._nodes:
            if node is self.leaf and isinstance(node, _network.Linear):
                continue
            if isinstance(node, _network.Coordinates):
                frame = node.grid.points()
                outputs[id(node)] = _np.broadcast_to(
                    frame[None], (n_sim,) + frame.shape)
            elif isinstance(node, _network.Concatenate):
                outputs[id(node)] = _np.concatenate(
                    [_np.asarray(outputs[id(p)]) for p in node.parents],
                    axis=-1)
            elif isinstance(node, _network.Scale):
                outputs[id(node)] = _np.asarray(outputs[id(node.parent)]) \
                    * _np.asarray(node.parameters["scale"].get_value())
            elif isinstance(node, _network.Bias):
                outputs[id(node)] = _np.asarray(outputs[id(node.parent)]) \
                    + _np.asarray(node.parameters["bias"].get_value())
            elif isinstance(node, _network.Linear):
                outputs[id(node)] = _np.asarray(outputs[id(node.parent)]) \
                    @ node.mixing
            elif isinstance(node, _network.Walk):
                outputs[id(node)] = self._walk(node, hidden)
            elif id(node) in member_ids:
                if node.walk is not None:
                    inputs[id(node)] = outputs[id(node.walk)]
                    self._walk_extent(node, inputs[id(node)], refresh)
                elif node.n_hidden:
                    inputs[id(node)] = self._hidden_inputs(node, outputs,
                                                           refresh)
            else:
                values = self._hidden_inputs(node, outputs, refresh) \
                    if node.n_hidden else None
                columns, out = [], []
                for c in range(node.size):
                    unit = self._hidden_unit(node, values, c)
                    state = self._unit_state(unit, n_sim, variance=False)
                    _, _, draws, _ = self._read(state, unit.link,
                                                variance=False)
                    rows = self._own_rows(unit, n_sim)
                    draws = _np.asarray(draws)
                    out.append(_np.stack([draws[rows[s], s]
                                          for s in range(n_sim)]))
                    columns.append((unit, state, values))
                outputs[id(node)] = _np.stack(out, axis=-1)
                hidden[id(node)] = columns
        return outputs, hidden, inputs

    def _own_rows(self, unit, n_sim):
        """``[S, U_c]``: the row of a hidden unit that reads each grid point
        for each realization."""
        size = self._points(unit.node).n_rows
        stacked = unit.link.n_rows == n_sim * size
        base = _np.arange(size)
        return _np.stack([base + (s * size if stacked else 0)
                          for s in range(n_sim)])

    def _grid_sites(self, node, column):
        """A hidden node's grid sites for one output: ``(location times
        precision, precision)``, ``[U_c]`` each."""
        i = self._hidden.index(node)
        location = _np.asarray(self.parameters[
            "grid_location_%d" % i].get_value())
        precision = _np.asarray(self.parameters[
            "grid_precision_%d" % i].get_value())
        size = node.grid.size
        return location.reshape(size, -1)[:, column], \
            precision.reshape(size, -1)[:, column]

    def _set_grid_sites(self, node, column, location, precision):
        i = self._hidden.index(node)
        for name, value in (("grid_location_%d" % i, location),
                            ("grid_precision_%d" % i, precision)):
            parameter = self.parameters[name]
            current = _np.array(parameter.get_value().numpy())
            shaped = current.reshape(node.grid.size, -1)
            shaped[:, column] = value
            parameter.set_value(shaped.reshape(current.shape))

    def _hidden_unit(self, node, values, column=0):
        """One output of a hidden node's posterior: its grid sites, read at
        the coordinate grid's points, once per realization of its inputs if
        it has any -- the sites shared across them, each with a weight of
        one over their number."""
        i = self._hidden.index(node)
        n_sim = self.n_realizations
        reading = self._reading(node, self._points(node), values)
        link = _link.Link([node.prior(self.dtype)], [reading], [[1.0]],
                          location=_np.arange(reading.n_rows),
                          output=_np.zeros(reading.n_rows, dtype=int))
        location, precision = self._grid_sites(node, column)
        if reading.n_rows != len(precision):
            location = _np.tile(location, n_sim) / n_sim
            precision = _np.tile(precision, n_sim) / n_sim
        # draws keyed by the node and the output, the first output's as a
        # node with one has always been keyed
        key = len(self.members) + i + 1000 * column
        return _Unit(link, _tf.constant(precision, self.dtype),
                     _tf.constant(location / precision, self.dtype),
                     [key], key, node=node, column=column)

    def _leaf_link(self, inputs):
        """The leaf's link: each member's reading of the data, through its
        hidden axes at every realization where it has any, the sites
        realization-major then."""
        readings = [self._reading(m, w, inputs.get(id(m)))
                    for m, w in zip(self.members, self._interpolations)]
        priors = [m.prior(self.dtype) for m in self.members]
        stacked = [m.n_hidden > 0 or m.walk is not None
                   for m in self.members]
        if not any(stacked):
            return _link.Link(priors, readings, self._mixing(),
                              self._site_location, self._site_output)
        n_sim, n = self.n_realizations, self._interpolations[0].n_rows
        s = _np.repeat(_np.arange(n_sim), len(self._site_location))
        location = _np.tile(self._site_location, n_sim)
        return _link.Link(
            priors, readings, self._mixing(), location,
            _np.tile(self._site_output, n_sim),
            block_location=[s * n + location if h else location
                            for h in stacked])

    def _link(self):
        """The leaf's link at the current parameters and sites."""
        return self._leaf_link(self._forward()[2])

    def _sites(self, link, residual):
        """``β`` and ``ỹ``, the leaf's site precisions and pseudo-observations
        of ``φ`` on its link's rows, in the model's precision: in closed form
        under Gaussian likelihoods on a shallow network (the noise and the
        residual, the centred measurements), as the E-step left them
        otherwise -- each over the number of realizations where the rows
        repeat for each."""
        if self._closed:
            y_warped, _ = self._measurements()
            centred = y_warped - self._means()[self._site_output]
            return 1.0 / (_tf.constant(self._noise(), self.dtype) + residual), \
                _tf.constant(centred, self.dtype)
        beta = _np.asarray(self.parameters["site_precision"].get_value())
        location = _np.asarray(self.parameters["site_location"].get_value())
        repeats = link.n_rows // len(beta)
        return _tf.constant(_np.tile(beta, repeats) / repeats, self.dtype), \
            _tf.constant(_np.tile(location / beta, repeats), self.dtype)

    def _leaf_unit(self, inputs):
        link = self._leaf_link(inputs)
        residual, _ = link.residual()
        beta, ytilde = self._sites(link, residual)
        return _Unit(link, beta, ytilde, list(range(len(self.members))), 0)

    def _marginal(self, seed):
        y_warped, jacobian = self._measurements()
        _, _, inputs = self._forward()
        out = _post.gaussian_marginal(self._leaf_link(inputs), y_warped,
                                      self._noise(), seed)
        return out, jacobian

    def _marginals(self, unit):
        """The posterior of a unit's values at its link's rows, ``(μ, v)``,
        float64 numpy: exact by the dense factor up to
        `posterior.DENSE_MAX` sites, the prediction's hybrid estimate
        beyond."""
        posterior = unit.posterior
        sb = posterior.sqrt_beta
        if posterior.dense:
            cross = posterior.cross_matrix()
            chol = posterior.cholesky
            mean = _tf.linalg.matvec(cross, sb * _tf.linalg.cholesky_solve(
                chol, (sb * unit.ytilde)[:, None])[:, 0])
            half = _tf.linalg.triangular_solve(chol, sb[:, None] * cross)
            variance = _tf.linalg.diag_part(cross) \
                - _tf.reduce_sum(half ** 2, axis=0)
            return _np.asarray(mean, float), \
                _np.maximum(_np.asarray(variance, float), 0.0)
        state = self._unit_state(unit, 0)
        mean, variance, _, _ = self._read(state, unit.link)
        return _np.asarray(mean, float), _np.maximum(
            _np.asarray(variance, float) - _np.asarray(unit.residual, float),
            0.0)

    def _expected(self, y, mu, var, tau2):
        """Each leaf row's expected log-likelihood, by its own likelihood
        and column; the rows repeat the sites once per realization."""
        repeats = len(mu) // len(y)
        out = _np.zeros(len(mu))
        for likelihood, c, sites in self._groups():
            rows = (sites[None, :] + len(y) * _np.arange(repeats)[:, None]) \
                .ravel()
            out[rows] = _ex.expected_log_likelihood(
                likelihood, _tf.constant(_np.tile(y[sites], repeats)),
                *(_tf.constant(t[rows]) for t in (mu, var, tau2)), column=c)
        return out

    def _unit_bound(self, unit, seed):
        """A unit's share of the bound in site form, ``log Z_t - Σ E_q[log
        t]``, with the log-determinant's standard error, whether it
        converged, and the unit's marginals at its rows.

        ``log Z_t = -½ [log|A| + q] + ½ Σ β ỹ²``, the last two taken together
        as ``½ (A⁻¹ b)ᵀ B½ W Σ Wᵀ λ₁``: a clipped site's two huge terms (a tiny
        precision, a location kept) never meet."""
        link, posterior = unit.link, unit.posterior
        sb = posterior.sqrt_beta
        location = unit.beta * unit.ytilde
        solved, converged = posterior.solve((sb * unit.ytilde)[:, None])
        image = sb * link.apply(link.prior_matvec(link.apply_transpose(
            location)))
        half_fit = 0.5 * float(_tf.reduce_sum(solved[:, 0] * image))
        log_det = posterior.log_determinant(seed)
        mean, variance = self._marginals(unit)
        beta = _np.asarray(unit.beta, float)
        sites = _np.sum(_np.asarray(location, float) * mean
                        - 0.5 * beta * (mean ** 2 + variance))
        value = -0.5 * log_det.value + half_fit - sites
        return value, log_det.standard_error, \
            converged and log_det.converged, (mean, variance)

    def _elbo(self, seed):
        """The site-form evidence lower bound at the current parameters and
        sites: the leaf's expected log-likelihood (averaged over the
        realizations), the warping's log-Jacobian, and every unit's
        ``log Z_t - Σ E_q[log t]``.

        Returns
        -------
        value : float
        standard_error : float
            The log-determinants', zero where they are exact.
        converged : bool
        """
        y_warped, jacobian = self._measurements()
        _, hidden, inputs = self._forward()
        leaf = self._leaf_unit(inputs)
        value, error, converged, (mean, variance) = self._unit_bound(leaf,
                                                                     seed)
        errors = [error ** 2]
        repeats = leaf.link.n_rows // len(y_warped)
        expected = self._expected(
            y_warped, mean + _np.tile(self._means()[self._site_output],
                                      repeats),
            variance, _np.asarray(leaf.residual, float))
        value += float(_np.sum(expected)) / repeats + jacobian
        for unit, _, _ in (column for columns in hidden.values()
                           for column in columns):
            v, e, c, _ = self._unit_bound(unit, seed)
            value += v
            errors.append(e ** 2)
            converged = converged and c
        return value, float(_np.sqrt(sum(errors))), converged

    def log_likelihood(self):
        """The objective at the current parameters, and its standard error
        (zero where it is computed exactly): the log marginal likelihood
        where it is closed, the evidence lower bound at the current sites
        otherwise."""
        if not self._closed:
            value, error, _ = self._elbo([self.options.seed, 0])
            return value, error
        out, jacobian = self._marginal([self.options.seed, 0])
        return out.value + jacobian, out.log_determinant.standard_error

    # ---- the E-step -----------------------------------------------------------
    def e_step(self, sweeps=SWEEPS, tolerance=SWEEP_TOLERANCE, update="cvi",
               refresh=True):
        """Update the sites at fixed hyperparameters, by conjugate-
        computation variational inference.

        Each sweep reads the leaf's posterior at every site, ``N(μ_n, v_n)``
        -- once per realization of the hidden nodes, where there are any --
        and the expected log-likelihood's derivatives there, ``a_n`` and
        ``b_n`` (`geoml.gridded.expectations`), and moves the sites' natural
        parameters a step towards ``(a_n - 2 b_n μ_n, b_n)``, averaged over
        the realizations; a precision below `SITE_FLOOR` is clipped to it.
        The step ramps up over `WARM_UP` sweeps to `STEP`; a Gaussian
        likelihood's sites take the whole step, their targets being exact.
        Where more than `CLIPPED_SHARE` of the sites clip, or the posterior
        moves more from one sweep to the next three times running, the step
        drops to `DAMPED_STEP`; where that fails too, the sweeps go on by
        the Gauss-Newton update, whose precision is a Fisher information and
        never clips (`expectations.gauss_newton_precision`).

        A hidden node's grid sites take the same step towards the diagonal
        of the Gauss-Newton matrix of the leaf's expected log-likelihood in
        the node's values at the coordinate grid's points: with ``J`` the
        derivative of the leaf's reading there in the node's value (through
        the operations between them, and through each gridded node that
        reads it by the derivative of its hidden axes' weights),
        ``g = Σ Wᵀ a J`` and ``h = Σ (W∘W)ᵀ max(-2b, 0) J²``, the targets are
        ``(g + h μ, -h/2)``, averaged over the realizations (the research's
        GGN grid sites; the variance's dependence on the hidden values is
        ignored).

        Each call appends what it did to `e_step_log`.

        Parameters
        ----------
        sweeps : int
            The most sweeps.
        tolerance : float
            The largest change of a marginal's mean or variance, relative
            to the amplitude, at which the sweeps stop.
        update : str
            The update to start with: ``"cvi"``, or ``"gauss-newton"`` to
            use it throughout.
        refresh : bool
            Whether the first sweep sets the hidden axes' extents afresh
            from the realizations it reads; they hold through the rest.

        Returns
        -------
        dict
            ``sweeps`` taken, ``converged``, ``update`` (``"cvi"``,
            ``"damped"`` or ``"gauss-newton"``, the last used), ``clipped``
            sites at the last sweep, and ``change``, the last sweep's.
        """
        if self._closed:
            return {"sweeps": 0, "converged": True, "update": "closed form",
                    "clipped": 0, "change": 0.0}
        if update not in ("cvi", "gauss-newton"):
            raise ValueError("update must be 'cvi' or 'gauss-newton'")
        y_warped, _ = self._measurements()
        n_sites = len(y_warped)
        n_sim = self.n_realizations
        location = _np.asarray(self.parameters["site_location"].get_value())
        beta = _np.asarray(self.parameters["site_precision"].get_value())
        gaussian = _np.zeros(n_sites, dtype=bool)
        for likelihood, _, sites in self._groups():
            gaussian[sites] = _ex.family(likelihood) is _lk.Gaussian
        growing, previous, last = 0, _np.inf, None
        change = _np.inf
        clipped, converged, taken = 0, False, 0
        walk_steps = []
        for sweep in range(sweeps):
            self.parameters["site_location"].set_value(location)
            self.parameters["site_precision"].set_value(beta)
            outputs, hidden, inputs = self._forward(refresh=refresh
                                                    and sweep == 0)
            leaf = self._leaf_unit(inputs)
            mean, variance = self._marginals(leaf)
            scale = max(1.0, float(_np.sqrt(_np.max(_np.asarray(
                leaf.link.prior_variance(), float)))))
            hidden_means = {(k, c): self._grid_mean(u, s)
                            for k, columns in hidden.items()
                            for c, (u, s, _) in enumerate(columns)}
            if last is not None:
                change = max(_np.max(_np.abs(mean - last[0])),
                             _np.max(_np.abs(variance - last[1])),
                             *[_np.max(_np.abs(hidden_means[k]
                                               - last[2][k]))
                               for k in hidden_means]) / scale
                if change < tolerance:
                    converged = True
                    break
                # the warm-up's growing step makes the change grow by design
                warmed = sweep > WARM_UP or update != "cvi"
                growing = growing + 1 if warmed and change > previous else 0
                previous = change
            last = (mean, variance, hidden_means)
            offset = _np.tile(self._means()[self._site_output], n_sim)
            mu = mean + offset
            tau2 = _np.asarray(leaf.residual, float)
            a, b = _np.zeros(len(mu)), _np.zeros(len(mu))
            precision = _np.zeros(len(mu))
            for likelihood, c, sites in self._groups():
                rows = (sites[None, :] + n_sites
                        * _np.arange(n_sim)[:, None]).ravel()
                args = [_tf.constant(_np.tile(y_warped[sites], n_sim))] \
                    + [_tf.constant(t[rows]) for t in (mu, variance, tau2)]
                _, a_g, b_g = _ex.site_derivatives(likelihood, *args,
                                                   column=c)
                a[rows], b[rows] = _np.asarray(a_g), _np.asarray(b_g)
                if update == "gauss-newton":
                    precision[rows] = _np.asarray(
                        _ex.gauss_newton_precision(likelihood, *args[1:],
                                                   column=c))
            if update == "gauss-newton":
                t1, t2 = a + precision * mean, -0.5 * precision
            else:
                t1, t2 = a - 2.0 * b * mean, b
            targets = (t1.reshape(n_sim, n_sites).mean(axis=0),
                       t2.reshape(n_sim, n_sites).mean(axis=0))
            step = DAMPED_STEP if update == "damped" else \
                STEP * min(1.0, (sweep + 1) / (WARM_UP + 1))
            if update == "gauss-newton":
                step = DAMPED_STEP
            steps = _np.where(gaussian, 1.0, step)
            location = (1.0 - steps) * location + steps * targets[0]
            raw = -2.0 * ((1.0 - steps) * (-0.5 * beta) + steps * targets[1])
            clipped = int(_np.sum(raw < SITE_FLOOR))
            beta = _np.maximum(raw, SITE_FLOOR)
            # the hidden nodes' grid sites, from the same pass: a walk's
            # field by the adjoint through the walk, any other node through
            # the operations and nodes that read it
            grid_step = step if update != "gauss-newton" else DAMPED_STEP
            statistics, walked = {}, []
            for walk in self._walks:
                stats, blocks = self._walk_gauss_newton(walk, hidden, inputs,
                                                        leaf, a, b)
                for c, (g, h) in enumerate(stats):
                    statistics[(id(walk.field), c)] = (g, h)
                if self.walk_options["accept"] \
                        or self.walk_options["newton"]:
                    walked.append((walk, stats, blocks))
            fields = {id(w.field) for w, _, _ in walked}
            for key in hidden_means:
                if key[0] in fields:
                    continue
                node = next(h for h in self._hidden if id(h) == key[0])
                if key not in statistics:
                    statistics[key] = self._gauss_newton(
                        node, outputs, hidden, inputs, leaf, a, b,
                        column=key[1])
                g, h = statistics[key]
                old_location, old_beta = self._grid_sites(node, key[1])
                new_location = (1.0 - grid_step) * old_location \
                    + grid_step * (g + h * hidden_means[key])
                new_beta = _np.maximum((1.0 - grid_step) * old_beta
                                       + grid_step * h, SITE_FLOOR)
                self._set_grid_sites(node, key[1], new_location, new_beta)
            for walk, stats, blocks in walked:
                walk_steps.append(self._walk_update(
                    walk, hidden, hidden_means, stats, blocks, grid_step,
                    location, beta))
            taken = sweep + 1
            if clipped > CLIPPED_SHARE * len(beta) or growing >= 3:
                if update == "cvi":
                    update = "damped"
                elif update == "damped":
                    update = "gauss-newton"
                growing, previous = 0, _np.inf
        self.parameters["site_location"].set_value(location)
        self.parameters["site_precision"].set_value(beta)
        record = {"sweeps": taken, "converged": converged, "update": update,
                  "clipped": clipped, "change": float(change)}
        if walk_steps:
            record["walk_steps"] = walk_steps
        self.e_step_log.append(record)
        return record

    def _walk_update(self, walk, hidden, hidden_means, statistics, blocks,
                     grid_step, location, beta):
        """A walk field's grid sites moved by `WALK_OPTIONS`: towards the
        diagonal Gauss-Newton targets by ``grid_step``, or by the full
        Gauss-Newton step from ``t = 1``; with ``accept``, the step halved
        until the bound at the leaf's new sites (``location``, ``beta``) is
        no lower than with the field's old ones, the old ones kept after
        `WALK_BACKTRACKS` halvings. Returns the step taken, zero where none
        was."""
        field = walk.field
        old = [self._grid_sites(field, c) for c in range(field.size)]
        if self.walk_options["newton"]:
            proposal, t = self._walk_newton(walk, hidden, statistics,
                                            blocks), 1.0
        else:
            means = [hidden_means[(id(field), c)] for c in range(field.size)]

            def proposal(t):
                return [((1.0 - t) * o_loc + t * (g + h * m),
                         _np.maximum((1.0 - t) * o_beta + t * h, SITE_FLOOR))
                        for (o_loc, o_beta), (g, h), m in zip(old, statistics,
                                                              means)]
            t = grid_step

        def put(sites):
            for c, (loc, prec) in enumerate(sites):
                self._set_grid_sites(field, c, loc, prec)

        if not self.walk_options["accept"]:
            put(proposal(t))
            return t
        self.parameters["site_location"].set_value(location)
        self.parameters["site_precision"].set_value(beta)
        seed = [self.options.seed, 0]
        base, _, _ = self._elbo(seed)
        for _ in range(WALK_BACKTRACKS + 1):
            put(proposal(t))
            value, _, _ = self._elbo(seed)
            if _np.isfinite(value) and value >= base:
                return t
            t /= 2.0
        put(old)
        return 0.0

    def _grid_mean(self, unit, state):
        """A hidden node's posterior mean at the coordinate grid's points,
        ``[U_c]``, averaged over the realizations it is read at."""
        rows = self._own_rows(unit, self.n_realizations)
        mean = _np.asarray(unit.link.apply(state["grid_mean"]))
        return mean[rows].mean(axis=0)

    def _data_derivatives(self, a, b):
        """The data's derivatives at each location, output and realization,
        ``a`` and ``max(-2b, 0)``, ``[S, n, O]`` each, zero where an output
        is not measured."""
        n_sim = self.n_realizations
        n_sites = len(self._site_location)
        n = self._interpolations[0].n_rows
        a_rows = _np.zeros([n_sim, n, self.n_outputs])
        k_rows = _np.zeros([n_sim, n, self.n_outputs])
        kappa = _np.maximum(-2.0 * b, 0.0)
        for s in range(n_sim):
            part = slice(s * n_sites, (s + 1) * n_sites)
            a_rows[s, self._site_location, self._site_output] = a[part]
            k_rows[s, self._site_location, self._site_output] = kappa[part]
        return a_rows, k_rows

    def _data_statistics(self, a, b):
        """The data's derivatives gathered at the coordinate grid's points,
        ``Wᵀ a`` and ``(W∘W)ᵀ max(-2b, 0)``, ``[S, U_c, O]`` each."""
        n_sim = self.n_realizations
        w = self._interpolations[0]
        a_rows, k_rows = self._data_derivatives(a, b)
        at = _np.stack([_np.asarray(w.apply_transpose(_tf.constant(
            a_rows[s], self.dtype))) for s in range(n_sim)])
        kt = _np.stack([_np.asarray(w.apply_transpose_squared(_tf.constant(
            k_rows[s], self.dtype))) for s in range(n_sim)])
        return at, kt

    def _walk_gauss_newton(self, walk, hidden, inputs, leaf, a, b):
        """The Gauss-Newton statistics of a walk's field at its grid points,
        one ``(g, h)`` per component, averaged over the realizations, by the
        adjoint recursion through the walk (the research's spec, §8.1).

        With ``F_j = w_leaf(x_K(t_j))ᵀ m`` the leaf's posterior mean read
        where the walk carried grid point ``j``, ``p_K = ∇F_j`` there and
        ``p_k = (I + Δa J_v(x_k))ᵀ p_{k+1}``, the field's value at grid point
        ``i`` moves ``F_j`` by ``T_ji = Δa Σ_k p_{k+1}(j) w_i(x_k(j))``, and
        a datum's mean by ``(W T)_ni``: the gradient is ``(W T)ᵀ a`` and the
        curvature the Gauss-Newton matrix's exact diagonal, ``(W T ∘ W T)ᵀ
        max(-2b, 0)`` -- two sparse products. The spec's approximation, the
        cross terms between steps and grid points dropped, was measured at a
        third of it at some grid points (stage 6's gate 1).

        Returns the statistics, and the Jacobian's blocks ``(W T, a, κ)``,
        one a realization and member: ``W T`` ``[n, n_dim * U_c]`` sparse,
        the components side by side, the data's weights over the
        realizations' number."""
        field = walk.field
        columns = hidden[id(field)]
        path = self._walk(walk, hidden, path=True)
        scale = walk.step * walk.amplitude
        a_rows, k_rows = self._data_derivatives(a, b)
        mixing = self._mixing()
        n_sim = self.n_realizations
        size = field.grid.size
        data = self._interpolations[0]
        w = _csr((_np.asarray(data.index), _np.asarray(data.weight)), size)
        g = _np.zeros([field.n_dim, size])
        h = _np.zeros([field.n_dim, size])
        blocks = []
        for l, member in enumerate(self.members):
            if member.walk is not walk:
                continue
            grid = self._member_grid_mean(leaf, member)
            leaf_grid = member.own_grid()
            # each location's derivatives through this member
            weight_a = _np.einsum("sno,o->sn", a_rows, mixing[l])
            weight_k = _np.einsum("sno,o->sn", k_rows, mixing[l] ** 2)
            p = _np.stack([_interp.keys_gradient(leaf_grid, path[-1, s], grid)
                           for s in range(n_sim)])
            moves = [[0.0] * field.n_dim for _ in range(n_sim)]
            for k in range(walk.n_steps - 1, -1, -1):
                for s in range(n_sim):
                    reading = _csr(_interp.keys_rows(field.grid, path[k, s]),
                                   size)
                    for d in range(field.n_dim):
                        moves[s][d] = moves[s][d] + _sparse.diags(
                            scale * p[s, :, d]) @ reading
                if k:
                    slopes = self._field_slopes(field, columns, path[k])
                    p = p + scale * _np.einsum("sjde,sjd->sje", slopes, p)
            for s in range(n_sim):
                reaches = [w @ moves[s][d] for d in range(field.n_dim)]
                for d, reach in enumerate(reaches):
                    g[d] += reach.T @ weight_a[s] / n_sim
                    h[d] += reach.multiply(reach).T @ weight_k[s] / n_sim
                blocks.append((_sparse.hstack(reaches).tocsr(),
                               weight_a[s] / n_sim, weight_k[s] / n_sim))
        return [(g[d], h[d]) for d in range(field.n_dim)], blocks

    def _walk_newton(self, walk, hidden, statistics, blocks):
        """The full Gauss-Newton step of a walk's field, from its current
        posterior mean ``m``: ``Δ = (Σ⁻¹ + H)⁻¹ (g - Σ⁻¹ m)`` with ``H = Jᵀ K
        J`` over every realization's Jacobian, by Woodbury in the data's
        space, ``Δ = Σ r - Σ Jᵀ K½ (I + K½ J Σ Jᵀ K½)⁻¹ K½ J Σ r``, ``r = g -
        Σ⁻¹ m`` -- dense, for the small cases this is built for. ``Σ`` is the
        field's prior at its rows, where its sites sit.

        Returns a function of the step ``t`` giving each component's grid
        sites ``(location times precision, precision)`` whose posterior mean
        is ``m + t Δ`` -- the precision the diagonal of ``H``, the location
        ``Σ⁻¹ (m + t Δ) + h (m + t Δ)``."""
        columns = hidden[id(walk.field)]
        n_dim = len(columns)

        def prior(c, v):
            link = columns[c][0].link
            return _np.asarray(link.apply(link.prior_matvec(
                link.apply_transpose(_tf.constant(v, self.dtype)))), float)

        jacobian = _sparse.vstack([j for j, _, _ in blocks]).tocsr()
        sqrt_k = _np.sqrt(_np.concatenate([k for _, _, k in blocks]))
        size = jacobian.shape[1] // n_dim
        parts = [slice(d * size, (d + 1) * size) for d in range(n_dim)]
        coefficients = [state["site_coefficients"] for _, state, _ in columns]
        means = [self._grid_mean(unit, state) for unit, state, _ in columns]
        r = _np.concatenate([g - c for (g, _), c in zip(statistics,
                                                        coefficients)])
        prior_r = _np.concatenate([prior(d, r[parts[d], None])[:, 0]
                                   for d in range(n_dim)])
        # Σ Jᵀ K½, a component's rows at a time
        cross = _np.concatenate(
            [prior(d, (jacobian[:, parts[d]].T.toarray() * sqrt_k[None]))
             for d in range(n_dim)])
        inner = _np.eye(len(sqrt_k)) + sqrt_k[:, None] * (jacobian @ cross)
        u = _la.cho_solve(_la.cho_factor(0.5 * (inner + inner.T)),
                          sqrt_k * (jacobian @ prior_r))
        delta = prior_r - cross @ u
        z = r - jacobian.T @ (sqrt_k * u)

        def sites(t):
            out = []
            for d in range(n_dim):
                precision = _np.maximum(statistics[d][1], SITE_FLOOR)
                target = means[d] + t * delta[parts[d]]
                out.append((coefficients[d] + t * z[parts[d]]
                            + precision * target, precision))
            return out
        return sites

    def _gauss_newton(self, target, outputs, hidden, inputs, leaf, a, b,
                      column=0):
        """The Gauss-Newton statistics of one output of a hidden node at the
        coordinate grid's points, ``(g, h)``, averaged over the realizations:
        the gradient and the diagonal curvature of the leaf's expected
        log-likelihood in the node's value there, the data read through
        the coordinate grid (`e_step`)."""
        n_sim = self.n_realizations
        size = target.grid.size
        start = _np.zeros([n_sim, size, target.size])
        start[..., column] = 1.0
        jacobian = {id(target): start}
        started = False
        member_ids = {id(m) for m in self.members}
        for node in self._nodes:
            if node is target:
                started = True
                continue
            if not started or (node is self.leaf
                               and isinstance(node, _network.Linear)):
                continue
            parents = _parents(node)
            if not any(id(p) in jacobian for p in parents):
                continue
            if isinstance(node, _network.Concatenate):
                jacobian[id(node)] = _np.concatenate(
                    [jacobian.get(id(p), _np.zeros([n_sim, size, p.size]))
                     for p in parents], axis=-1)
            elif isinstance(node, _network.Scale):
                jacobian[id(node)] = jacobian[id(node.parent)] * _np.asarray(
                    node.parameters["scale"].get_value())
            elif isinstance(node, _network.Bias):
                jacobian[id(node)] = jacobian[id(node.parent)]
            elif isinstance(node, _network.Linear):
                jacobian[id(node)] = jacobian[id(node.parent)] @ node.mixing
            elif isinstance(node, _network.GP) and node.n_hidden:
                incoming = _np.stack(
                    [jacobian.get(id(source), _np.zeros(
                        [n_sim, size, source.size]))[..., c]
                     for source, c in node.hidden_sources], axis=-1)
                if not _np.any(incoming):
                    continue
                if id(node) in member_ids:
                    values = inputs[id(node)]
                    grid = self._member_grid_mean(leaf, node)
                    derivative = self._derivative(node, values, grid, None)
                else:
                    unit, state, values = hidden[id(node)][0]
                    derivative = self._derivative(node, values, None, state)
                jacobian[id(node)] = _np.sum(derivative * incoming, axis=-1,
                                             keepdims=True)
        # the leaf's reading at the grid's points, output by output
        mixing = self._mixing()
        reading = _np.zeros([n_sim, size, self.n_outputs])
        for l, member in enumerate(self.members):
            if id(member) in jacobian:
                reading += jacobian[id(member)] * mixing[l][None, None, :]
        # the data's derivatives at each grid point, output and realization
        at, kt = self._data_statistics(a, b)
        g = _np.sum(at * reading, axis=(0, 2)) / n_sim
        h = _np.sum(kt * reading ** 2, axis=(0, 2)) / n_sim
        return g, h

    def _member_grid_mean(self, leaf, member):
        """A member's posterior mean on its own grid, from the leaf's
        sites."""
        posterior, link = leaf.posterior, leaf.link
        sb = posterior.sqrt_beta
        solved, _ = posterior.solve((sb * leaf.ytilde)[:, None])
        grid = link.prior_matvec(link.apply_transpose(sb * solved[:, 0]))
        return _np.asarray(link._split(grid)[self.members.index(member)])

    def _derivative(self, node, values, grid, state):
        """``[S, U_c, n_hidden]``: the derivative of a node's reading at the
        coordinate grid's points in each of its hidden inputs there,
        realization by realization -- of its posterior mean on its grid
        (``grid``) for the leaf's members, of each realization (``state``)
        for a hidden node."""
        n_sim = self.n_realizations
        reading = self._reading(node, self._points(node), values)
        size = node.grid.size
        rows = reading.n_rows
        counts = [node.hidden_points] * node.n_hidden
        if grid is not None:
            fields = _np.broadcast_to(_np.asarray(grid)[:, None],
                                      (len(grid), n_sim))
        else:
            fields = _np.asarray(state["grid_mean"])[:, None] \
                - _np.asarray(state["grid_draws"])[:, :n_sim]
        out = _np.zeros([n_sim, size, node.n_hidden])
        weights = [_np.asarray(v)[:, 0, :] for v in reading.hidden_weight]
        derivatives = [_np.asarray(v)[:, 0, :]
                       for v in reading.hidden_derivative]
        for s in range(n_sim):
            field = fields[:, s].reshape([size] + counts)
            part = slice(s * size, (s + 1) * size) if rows > size \
                else slice(0, size)
            for k in range(node.n_hidden):
                t = field
                for kk in range(node.n_hidden):
                    w = derivatives[kk][part] if kk == k \
                        else weights[kk][part]
                    t = _np.einsum("ug...,ug->u...", t, w)
                out[s, :, k] = t
        if state is not None:
            # the prior draw's own slope in each hidden value
            features = state["features"][0]
            prior = state["unit"].link.priors[0]
            points = reading.points
            for k in range(node.n_hidden):
                slope = _np.asarray(self._prior_gradient(
                    points, features, prior.amplitude, node.n_dim + k))
                for s in range(n_sim):
                    part = slice(s * size, (s + 1) * size) if rows > size \
                        else slice(0, size)
                    out[s, :, k] += slope[part, s]
        return out

    def train(self, evaluations=100, guard=5, epochs=3, cooperative=False):
        """Search the hyperparameters by Bayesian optimization.

        ``epochs`` searches, each starting where the last one ended, its
        box centred there: a search's box reaches `BOX_WIDTH` transformed
        units either side of its start, and one search from a poor start
        can stop on the box's edge short of the optimum. Where the marginal
        likelihood is closed each evaluation is it, at one candidate, the
        sites following in closed form. Otherwise the sites are updated
        (`e_step`) before each search and held during it, each evaluation
        the evidence lower bound; a last E-step follows. A candidate whose
        solve did not converge counts as having failed. Each search ends at
        the evaluated point its surrogate rates best, checked against the
        next best with independent probes when the objective is estimated
        (see `geoml.gridded.bo.maximize`).

        Parameters
        ----------
        evaluations : int
            Evaluations of the objective per search, the first design
            included.
        guard : int
            Points re-evaluated with independent probes; ignored where the
            objective is exact.
        epochs : int
            Searches, each centred where the last ended (and, where the
            marginal likelihood is not closed, after an E-step).
        cooperative : bool
            Whether each search goes one node's parameters at a time, the
            others held (`geoml.gridded.bo.maximize_cooperative`): a block
            for each gridded node and operation, the likelihoods and the
            means with the leaf's.

        Warns
        -----
        UserWarning
            Where the last search's chosen point lies on the edge of its
            box, naming the parameter: the likelihood wants it further.
        """
        epochs = int(epochs)
        total = epochs * evaluations
        with _progress.reporting("train", total, "evaluation") as report:
            for epoch in range(epochs):
                if not self._closed:
                    self.e_step()
                # an edge before the last search is where the next starts
                self._search(evaluations, guard, report,
                             epoch * evaluations, warn=epoch == epochs - 1,
                             cooperative=cooperative)
            if not self._closed:
                self.e_step(refresh=False)
        if self.options.verbose:
            print("\n")

    def _blocks(self):
        """The searched numbers' indices, one block per node: each gridded
        node's and operation's own parameters, everything else (the
        likelihoods, their warpings, the means) with the leaf's."""
        owner = {}
        for node in self._nodes:
            for p in node.parameters.values():
                owner[id(p)] = id(node)
        groups, at = {}, 0
        for p in self._searched():
            n = int(_np.prod(p.shape))
            key = owner.get(id(p), id(self.leaf))
            groups.setdefault(key, []).extend(range(at, at + n))
            at += n
        return [_np.array(v) for v in groups.values()]

    def _search(self, evaluations, guard, report, offset, warn=True,
                cooperative=False):
        call = self._train_calls
        self._train_calls += 1
        exact = len(self._site_location) * self.n_realizations \
            <= _post.DENSE_MAX and all(
                g.grid.size * (self.n_realizations if g.n_hidden else 1)
                <= _post.DENSE_MAX for g in self._hidden)
        names, box, start = self._names(), self._box(), self._theta()
        rng = _np.random.default_rng(
            [self.options.seed, _zlib.crc32(b"bo"), call])

        def objective(theta, independent):
            self._set_theta(theta)
            seed = [self.options.seed, 2 * call + 1 + int(independent)]
            if self._folds():
                # a step that could fold the space: refused, as a failure
                return -_np.inf, 0.0
            try:
                if self._closed:
                    out, jacobian = self._marginal(seed)
                    value = out.value + jacobian
                    error = out.log_determinant.standard_error
                    converged = out.converged
                else:
                    value, error, converged = self._elbo(seed)
            except _tf.errors.InvalidArgumentError:
                return -_np.inf, 0.0
            if not converged or not _np.isfinite(value):
                return -_np.inf, 0.0
            return value, error

        def callback(done, value):
            self.training_log.append(value)
            if self.options.verbose:
                print("\rEvaluation %d | objective: %s"
                      % (offset + done, value), end="")
            report(offset + done, bound=value)

        if cooperative:
            choice = _bo.maximize_cooperative(
                objective, start, box, self._blocks(), evaluations, rng,
                guard=0 if exact else guard, callback=callback)
        else:
            choice = _bo.maximize(objective, start, box, evaluations, rng,
                                  guard=0 if exact else guard,
                                  callback=callback)
        self._set_theta(choice.x)
        if self._closed:
            out, _ = self._marginal([self.options.seed, 2 * call + 1])
            self._set_means(out.mean)
        edge = (_np.isclose(choice.x, box[:, 0]) | _np.isclose(
            choice.x, box[:, 1])) & (box[:, 1] > box[:, 0]) & warn
        for i in _np.flatnonzero(edge):
            _warnings.warn("%s ended on the edge of its searched box (%.4g "
                           "in its transformed units): the likelihood wants "
                           "it further" % (names[i], choice.x[i]))

    # ---- prediction ---------------------------------------------------------
    def _features(self, n_draws, key, prior):
        """Random Fourier features of a node's prior, ``n_draws`` sets of
        `FEATURES`: exact for a mixture of Gaussians, whose spectral
        density is a mixture of Gaussians -- a component drawn by its weight,
        then a frequency of variance ``2 ρ_q / r_d²`` along each axis of the
        node's grid. ``key`` names the node (its place among the members and
        then the hidden nodes).

        Returns
        -------
        frequencies : ndarray
            ``[n_draws, FEATURES, n_axes]``, in the node's frame.
        weights : ndarray
            ``[n_draws, FEATURES, 2]``, the cosines' and the sines'.
        """
        node = self._gps[key % 1000]
        rates, mixture = _prior.kernel_mixture(node.kernel)
        rng = _np.random.default_rng(
            [self.options.seed, _zlib.crc32(b"fourier features"), key])
        component = rng.choice(len(rates), size=(n_draws, FEATURES),
                               p=mixture / mixture.sum())
        scale = _np.sqrt(2.0 * rates[component])[:, :, None] \
            / prior.ranges[None, None, :]
        frequencies = rng.standard_normal(
            (n_draws, FEATURES, len(prior.ranges))) * scale
        return frequencies, rng.standard_normal((n_draws, FEATURES, 2))

    def _prior_draws(self, points, features, amplitude):
        """A node's prior draws at points of its grid's space (from the
        grid's first point, float64), ``[n, n_draws]``: every phase stays
        within the grid's extent times a frequency."""
        frequencies, weights = features
        return amplitude / _np.sqrt(FEATURES) * _fourier_draws(
            _tf.constant(points, self.dtype),
            _tf.constant(frequencies, self.dtype),
            _tf.constant(weights, self.dtype))

    def _prior_gradient(self, points, features, amplitude, axis):
        """The prior draws' derivative along one axis, ``[n, n_draws]``."""
        frequencies, weights = features
        return amplitude / _np.sqrt(FEATURES) * _fourier_slopes(
            _tf.constant(points, self.dtype),
            _tf.constant(frequencies, self.dtype),
            _tf.constant(weights, self.dtype), axis)

    def _site_draws(self, link, features):
        """The prior draws at a link's sites, ``[n, n_draws]``: each block's
        at its reading's points, mixed."""
        out = 0.0
        for prior, reading, block, c, f in zip(
                link.priors, link.readings, link.block_location,
                link.coefficients, features):
            draws = self._prior_draws(reading.points, f, prior.amplitude)
            out = out + c[:, None] * _tf.gather(draws, block)
        return out

    def _unit_state(self, unit, n_sim, variance=True):
        """Everything a reading of a unit needs, solved once: the posterior
        mean on the grids, each draw's correction on the grids, and the
        variance's caches. Realization ``s`` at a row ``w*`` is ``w*ᵀ (m -
        h_s) + f_s(x*)``, Matheron's rule with the prior draw ``f_s`` from
        random Fourier features and ``h_s`` the grids' image of ``A⁻¹ b_s``,
        ``b_s = B½ (f_s(X) + ε_s) ~ N(0, A)``."""
        link, posterior = unit.link, unit.posterior
        sb = posterior.sqrt_beta
        dense = posterior.dense
        n_draws = n_sim + (0 if dense or not variance else VARIANCE_DRAWS)
        features = [self._features(max(n_draws, 1), key, prior)
                    for key, prior in zip(unit.keys, link.priors)]
        at_data = self._site_draws(link, features)[:, :n_draws]
        # what a site says beyond the residual, which the prior draw already
        # carries at every scale, so that b_s has A's covariance: the noise
        # under a Gaussian likelihood, B⁻¹ = noise + τ²
        spread = _tf.sqrt(_tf.maximum(1.0 / sb ** 2 - unit.residual, 0.0))
        noise_draws = spread[:, None] * _tf.random.stateless_normal(
            [posterior.n, n_draws],
            [self.options.seed, _zlib.crc32(b"site noise") + unit.key],
            dtype=self.dtype)
        b0 = sb * unit.ytilde
        rhs = _tf.concat([b0[:, None], sb[:, None] * (at_data + noise_draws)],
                         axis=1)
        solved, converged = posterior.solve(rhs)
        if not converged:
            _warnings.warn("the prediction's solve did not converge in 1000 "
                           "iterations; its answer is not to be trusted")
        on_grid = link.prior_matvec(link.apply_transpose(sb[:, None] * solved))
        state = dict(unit=unit, posterior=posterior,
                     grid_mean=on_grid[:, 0], grid_draws=on_grid[:, 1:],
                     features=features, n_sim=n_sim,
                     site_coefficients=_np.asarray(sb * solved[:, 0],
                                                   float))
        if variance and not dense:
            # the variance's exact part from a Lanczos basis of A, and the
            # draws deflated by it for the Monte Carlo remainder
            q, alpha, beta = _krylov_basis(posterior, b0)
            root = _post._krylov.lanczos_inverse_root(q, alpha, beta)
            state["grid_root"] = link.prior_matvec(link.apply_transpose(
                sb[:, None] * root))
            draws = rhs[:, 1 + n_sim:]
            deflated = solved[:, 1 + n_sim:] \
                - _post._krylov.lanczos_solve(q, alpha, beta, draws)
            state["grid_deflated"] = link.prior_matvec(link.apply_transpose(
                sb[:, None] * deflated))
        return state

    def _read(self, state, at, variance=True):
        """Mean, latent variance and realizations at the sites of a link
        ``at`` reading the same blocks as the state's unit, ``[n]``, ``[n]``
        (`None` without ``variance``) and ``[n, n_sim]``, and the share
        clamped; the means of the outputs are not added."""
        train, n_sim = state["unit"].link, state["n_sim"]
        mean = at.apply(state["grid_mean"])
        corrections = at.apply(state["grid_draws"])
        at_x = self._site_draws(at, state["features"])
        deviations = at_x[:, :corrections.shape[1]] - corrections
        realizations = mean[:, None] + deviations[:, :n_sim]
        if not variance:
            return mean, None, realizations, at.clamped_fraction
        variance_prior = at.prior_variance()
        if "grid_root" not in state:
            # exact: σ² - cᵀ A⁻¹ c, c = B½ W Σ w*, a chunk of rows at a time
            posterior = state["posterior"]
            reduction = []
            for lo in range(0, at.n_rows, _EXACT_CHUNK):
                rows = _tf.range(lo, min(lo + _EXACT_CHUNK, at.n_rows))
                cross = posterior.sqrt_beta[:, None] * train.cross_covariance(
                    other=at, other_rows=rows)
                reduction.append(_tf.reduce_sum(
                    cross * _tf.linalg.cholesky_solve(posterior.cholesky,
                                                      cross), axis=0))
            variance = variance_prior - _tf.concat(reduction, axis=0)
        else:
            exact_part = _tf.reduce_sum(at.apply(state["grid_root"]) ** 2,
                                        axis=1)
            monte_carlo = _tf.reduce_mean(
                at.apply(state["grid_deflated"]) ** 2, axis=1)
            corrected = variance_prior - exact_part - monte_carlo
            pathwise = _tf.reduce_mean(deviations[:, n_sim:] ** 2, axis=1)
            use = (monte_carlo <= _HYBRID_SHARE * pathwise) \
                & (corrected >= 0.0)
            variance = _tf.where(use, corrected, pathwise)
        return mean, _tf.maximum(variance, 0.0), realizations, \
            at.clamped_fraction

    def _prediction(self, n_sim):
        """The leaf's state for a prediction, and the hidden inputs it is
        read with."""
        _, _, inputs = self._forward()
        return self._unit_state(self._leaf_unit(inputs), n_sim), inputs

    def _predict_rows(self, state, x, inputs=None):
        """Mean, latent variance and realizations of every output at
        locations ``x``, ``[n, O]``, ``[n, O]`` and ``[n, O, n_sim]``, and the
        share clamped. Where the leaf reads hidden nodes, each of their
        realizations reads it once: the moments mix the realizations (the
        law of total variance) and realization ``k`` reads hidden
        realization ``k`` modulo their number."""
        inputs = inputs or {}
        train, n_sim = state["unit"].link, state["n_sim"]
        readings = [self._reading(m, _interp.Interpolation(
            m.grid, m.to_frame(x), self.dtype), inputs.get(id(m)))
            for m in self.members]
        repeats = self.n_realizations if any(
            m.n_hidden or m.walk is not None for m in self.members) else 1
        at = train.at(readings, n_sim=repeats)
        mean, variance, realizations, clamped = self._read(state, at)
        n, o = x.shape[0], self.n_outputs
        means = _tf.constant(self._means()[at.output], self.dtype)
        mean = _tf.reshape(mean + means, [repeats, n, o])
        variance = _tf.reshape(variance, [repeats, n, o])
        realizations = _tf.reshape(realizations + means[:, None],
                                   [repeats, n, o, -1])
        mixed_mean = _tf.reduce_mean(mean, axis=0)
        mixed_variance = _tf.reduce_mean(variance, axis=0) + _tf.reduce_mean(
            (mean - mixed_mean[None]) ** 2, axis=0)
        k = int(realizations.shape[-1])
        picked = _tf.stack([realizations[j % repeats, :, :, j]
                            for j in range(k)], axis=-1) if k \
            else realizations[0]
        return mixed_mean, mixed_variance, picked, clamped

    def predict(self, newdata, n_sim=None, include_noise=True, where=None):
        """Predict at new locations, writing the answer into the container.

        As `VGPNetwork.predict`: the variables are created on `newdata` if
        absent and filled in place -- prediction, latent moments,
        realizations and the columns each kind adds. The latent variance
        includes what the grid cannot represent, and every realization
        carries it as a correlated field. The measurement checks
        `VGPNetwork` writes beside a prediction come with a later stage.

        Parameters
        ----------
        newdata : geoml.data._SpatialData
        n_sim : int, optional
            Realizations per location; `None` takes what `newdata` holds, or
            20.
        include_noise : bool
            Whether the noise is integrated out of the answer.
        where : optional
            The locations to visit, as in `VGPNetwork.predict`.

        Warns
        -----
        UserWarning
            Where some locations lie outside the grid and read its edge.
        """
        if self.data.n_dim != newdata.n_dim:
            raise ValueError("dimension of newdata is incompatible with model")
        where = _models._where_mask(newdata, where)
        n_sim = _models._simulation_count(newdata, self.variables, n_sim,
                                          keep=where is not None)
        inputs = []
        for name in self.variables:
            fresh = name not in newdata.variables.keys()
            if fresh:
                self.data.variables[name].copy_to(newdata)
            if where is None or fresh \
                    or _models._stored_n_sim(newdata.variables[name]) is None:
                newdata.variables[name].allocate_simulations(n_sim)
            inputs.append(self.data.variables[name].prediction_input())

        state, hidden = self._prediction(n_sim)
        batch_size = max(1, self.options.prediction_batch_size
                         // newdata.rows_per_location)
        rows = _np.arange(newdata.n_data) if where is None \
            else _np.flatnonzero(where)
        batches = [rows[b] for b in self.options.batch_index(
            len(rows), batch_size=batch_size)]
        clamped = 0.0
        for i, batch in enumerate(batches):
            _progress.emit("predict", i, len(batches), "batch")
            if self.options.verbose:
                print("\rProcessing batch %d of %d       "
                      % (i + 1, len(batches)), end="")
            x, splits = newdata.get_batched_coordinates(batch)
            mean, variance, realizations, fraction = self._predict_rows(
                state, _np.asarray(x, dtype=float), hidden)
            clamped = max(clamped, fraction)
            mean = _tf.cast(mean, _tf.float64)
            variance = _tf.cast(variance, _tf.float64)
            realizations = _tf.cast(realizations, _tf.float64)
            for k, (name, likelihood) in enumerate(zip(self.variables,
                                                       self.likelihoods)):
                cols = slice(self._columns[k], self._columns[k + 1])
                out = likelihood.predict(
                    mean[:, cols], variance[:, cols], realizations[:, cols, :],
                    variance[:, cols], include_noise=include_noise,
                    n_splits=splits, **inputs[k])
                # as `VGPNetwork`: a component takes the latent moments only
                # when column i is its own
                elementwise = likelihood._SINGLE_WARPING \
                    and likelihood.warping.elementwise
                newdata.variables[name].update(batch, elementwise=elementwise,
                                               **out)
        _progress.emit("predict", len(batches), len(batches), "batch")
        if self.options.verbose:
            print("\n")
        if clamped > 0:
            _warnings.warn("some locations lie outside the grid and read its "
                           "edge (up to %.1f%% of a batch)" % (100 * clamped))


@_tf.function(reduce_retracing=True)
def _fourier_draws(centred, frequencies, weights):
    # one draw at a time, ``[n, draws]``: sum_f a_f cos(ω_f·x) + b_f sin(ω_f·x)
    def draw(arguments):
        omega, w = arguments
        phase = _tf.matmul(centred, omega, transpose_b=True)
        return _tf.linalg.matvec(_tf.cos(phase), w[:, 0]) \
            + _tf.linalg.matvec(_tf.sin(phase), w[:, 1])

    return _tf.transpose(_tf.map_fn(
        draw, (frequencies, weights),
        fn_output_signature=_tf.TensorSpec([None], centred.dtype)))


@_tf.function(reduce_retracing=True)
def _fourier_slopes(centred, frequencies, weights, axis):
    # the draws' derivative along one axis: sum_f ω_fd (b_f cos - a_f sin)
    def draw(arguments):
        omega, w = arguments
        phase = _tf.matmul(centred, omega, transpose_b=True)
        slope = (_tf.cos(phase) * w[None, :, 1]
                 - _tf.sin(phase) * w[None, :, 0]) * omega[None, :, axis]
        return _tf.reduce_sum(slope, axis=1)

    return _tf.transpose(_tf.map_fn(
        draw, (frequencies, weights),
        fn_output_signature=_tf.TensorSpec([None], centred.dtype)))


def _csr(rows, size):
    """Rows, ``(index, weight)`` ``[n, C]`` each, as a SciPy sparse matrix,
    ``[n, size]``, float64."""
    index, weight = rows
    weight = _np.asarray(weight, dtype=_np.float64)
    rows = _np.repeat(_np.arange(index.shape[0]), index.shape[1])
    return _sparse.csr_matrix((weight.ravel(), (rows, index.ravel())),
                              shape=(index.shape[0], size))


def _krylov_basis(posterior, start):
    """A Lanczos basis of ``A`` from ``start``: ``(Q, alpha, beta)``."""
    result = posterior.lanczos(start[:, None], VARIANCE_STEPS)
    taken = int(result.steps_taken.numpy()[0])
    return (result.basis[:, :taken, 0], result.alpha[:taken, 0],
            result.beta[:max(taken - 1, 0), 0])
