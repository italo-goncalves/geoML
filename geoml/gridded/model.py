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
Gaussian likelihood its sites follow from them in closed form.
"""

import warnings as _warnings
import zlib as _zlib

import numpy as _np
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


def _zscores(warping):
    links = list(warping.warpings) if isinstance(
        warping, _warp.ChainedWarping) else [warping]
    return [w for w in links if isinstance(w, _warp.ZScore)]


class GriddedVGP(_models._GPModel):
    """A Gaussian process on a regular grid of inducing values, fitted
    without gradients.

    The hyperparameters -- the nodes' ranges and amplitudes, a `Linear`
    leaf's weights, the noise and whatever the warpings train -- are
    searched by Bayesian optimization of the log marginal likelihood under
    Gaussian likelihoods, and of the evidence lower bound at sites updated
    by CVI under any other; the variance the interpolation cannot represent
    is collapsed into the likelihood. A `ZScore` in a warping is fixed once
    initialized, its scale being the amplitude's and the noise's to set,
    and a constant prior mean per output takes its place, profiled out in
    closed form under Gaussian likelihoods.

    The data meet the model as they meet `VGPNetwork`: each likelihood
    reads its variable's columns through its warping, and one site stands
    for each warped column measured at each location. A vector variable
    whose warping mixes its columns (a PCA, say) is read the same way, the
    noise being independent between the warped columns.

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

        node = geoml.gridded.GP(spacing=[5.0, 5.0],
                                kernel=geoml.kernels.Matern32())
        model = geoml.gridded.GriddedVGP(
            data, {"V": geoml.likelihood.Gaussian()}, node)
        model.train(evaluations=100)
        model.predict(grid)

    Two latent fields mixed into three metals:

    .. code-block:: python

        a = geoml.gridded.GP(spacing=[0.01, 0.01])
        b = geoml.gridded.GP(spacing=[0.01, 0.01])
        leaf = geoml.gridded.Linear(geoml.gridded.Concatenate(a, b), size=3)
        model = geoml.gridded.GriddedVGP(
            data, {"Metals": geoml.likelihood.Gaussian(warping)}, leaf)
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
        sizes = [lik.size for lik in self.likelihoods]
        self._columns = _np.cumsum([0] + sizes)
        self.n_outputs = int(self._columns[-1])
        leaf_size = 1 if isinstance(latent_network, _network.GP) \
            else latent_network.size
        if leaf_size != self.n_outputs:
            raise ValueError("the leaf has %d outputs and the likelihoods %d "
                             "columns" % (leaf_size, self.n_outputs))
        for member in self.members:
            if data.n_dim != member.n_dim:
                raise ValueError("a node has %d dimensions and the data %d"
                                 % (member.n_dim, data.n_dim))
        self._n_dim = data.n_dim
        self.dtype = _tf.float32
        self._gaussian = all(_ex.family(lik) is _lk.Gaussian
                             for lik in self.likelihoods)
        if isinstance(latent_network, _network.Linear):
            # the weights carry the scale
            for member in self.members:
                member.parameters["amplitude"].set_value(1.0)
                member.parameters["amplitude"].fix()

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

        # the leaf, then the likelihoods, then the means, then the sites: a
        # save stores the parameters by registration order
        self._register(self.leaf)
        for likelihood in self.likelihoods:
            self._register(likelihood)
        # a constant mean per output: profiled out under Gaussian
        # likelihoods, searched under the others, but a probit's, whose
        # shift is already one
        self._mean_names = []
        for name, likelihood in zip(self.variables, self.likelihoods):
            key = "mean" if len(self.variables) == 1 else "mean_" + name
            shape = [] if likelihood.size == 1 else [likelihood.size]
            self._add_parameter(key, _gpr.RealParameter(
                _np.zeros(shape), _np.full(shape, -1e300),
                _np.full(shape, 1e300),
                fixed=self._gaussian or not hasattr(likelihood, "warping")))
            self._mean_names.append(key)
        if not self._gaussian:
            # one site per measurement: its location times its precision,
            # and its precision, updated by the E-step and saved with the
            # model so that a reloaded one predicts at once
            self._add_parameter("site_location", _gpr.RealParameter(
                _np.zeros(n_sites), _np.full(n_sites, -1e300),
                _np.full(n_sites, 1e300), fixed=True))
            self._add_parameter("site_precision", _gpr.RealParameter(
                _np.full(n_sites, SITE_START), _np.zeros(n_sites),
                _np.full(n_sites, 1e300), fixed=True))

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

        coordinates = _np.asarray(data.coordinates, dtype=float)[self._rows]
        self._interpolations = []
        for member in self.members:
            member.build(coordinates)
            self._interpolations.append(_interp.Interpolation(
                member.grid, member.to_frame(coordinates), self.dtype))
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
        grids = "\n".join(" \t%s points, spacing %s"
                          % (m.grid.shape, list(m.spacing))
                          for m in self.members)
        return "Gridded variational GP model\n\nVariables:\n%s\n\nGrids:\n%s" \
            "\n" % (variables, grids)

    # ---- the objective ------------------------------------------------------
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

    def _link(self):
        """The sites' link at the current parameters."""
        return _link.Link([m.prior(self.dtype) for m in self.members],
                          self._interpolations, self._mixing(),
                          self._site_location, self._site_output)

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

    def _marginal(self, seed):
        y_warped, jacobian = self._measurements()
        out = _post.gaussian_marginal(self._link(), y_warped, self._noise(),
                                      seed)
        return out, jacobian

    def _sites(self, link, residual):
        """``β`` and ``ỹ``, the sites' precisions and pseudo-observations of
        ``φ``, in the model's precision: in closed form under Gaussian
        likelihoods (the noise and the residual, the centred measurements),
        as the E-step left them otherwise."""
        if self._gaussian:
            y_warped, _ = self._measurements()
            centred = y_warped - self._means()[self._site_output]
            return 1.0 / (_tf.constant(self._noise(), self.dtype) + residual), \
                _tf.constant(centred, self.dtype)
        beta = _np.asarray(self.parameters["site_precision"].get_value())
        location = _np.asarray(self.parameters["site_location"].get_value())
        return _tf.constant(beta, self.dtype), \
            _tf.constant(location / beta, self.dtype)

    def _data_marginals(self, posterior, ytilde, residual):
        """The posterior of ``φ`` at the sites, ``(μ, v)``, float64 numpy:
        exact by the dense factor up to `posterior.DENSE_MAX` sites, the
        prediction's hybrid estimate beyond."""
        sb = posterior.sqrt_beta
        if posterior.dense:
            cross = posterior.cross_matrix()
            chol = posterior.cholesky
            mean = _tf.linalg.matvec(cross, sb * _tf.linalg.cholesky_solve(
                chol, (sb * ytilde)[:, None])[:, 0])
            half = _tf.linalg.triangular_solve(chol, sb[:, None] * cross)
            variance = _tf.linalg.diag_part(cross) \
                - _tf.reduce_sum(half ** 2, axis=0)
            return _np.asarray(mean, float), \
                _np.maximum(_np.asarray(variance, float), 0.0)
        state = self._prediction_state(0, posterior=posterior, ytilde=ytilde)
        coordinates = _np.asarray(self.data.coordinates,
                                  dtype=float)[self._rows]
        mean, variance, _, _ = self._predict_rows(state, coordinates)
        at = (self._site_location, self._site_output)
        mean = _np.asarray(mean, float)[at] - state["mean"][self._site_output]
        return mean, _np.maximum(_np.asarray(variance, float)[at]
                                 - _np.asarray(residual, float), 0.0)

    def _expected(self, y, mu, var, tau2):
        """Each site's expected log-likelihood, by its own likelihood and
        column."""
        out = _np.zeros(len(y))
        for likelihood, c, sites in self._groups():
            out[sites] = _ex.expected_log_likelihood(
                likelihood, *(_tf.constant(t[sites]) for t in
                              (y, mu, var, tau2)), column=c)
        return out

    def _elbo(self, seed):
        """The site-form evidence lower bound at the current parameters and
        sites, ``sum_n E_n - sum_n E_q[log t_n] + log Z_t`` with the
        warping's log-Jacobian, ``log Z_t = -½ [log|A| + q] + ½ sum β ỹ²``,
        the last two taken together as ``½ (A⁻¹ b)ᵀ B½ W Σ Wᵀ λ₁``.

        Returns
        -------
        value : float
        standard_error : float
            The log-determinant's, zero where it is exact.
        converged : bool
        """
        y_warped, jacobian = self._measurements()
        link = self._link()
        residual, _ = link.residual()
        beta, ytilde = self._sites(link, residual)
        posterior = _post.SitePosterior(link, beta)
        sb = posterior.sqrt_beta
        location = _np.asarray(self.parameters["site_location"].get_value())
        # ½ Σ β ỹ² - ½ bᵀ A⁻¹ b, b = B½ ỹ, is ½ (A⁻¹ b)ᵀ (A - I) b and
        # (A - I) b = B½ W Σ Wᵀ λ₁: the two huge terms a clipped site makes
        # (a tiny precision, a location kept) never meet
        solved, converged = posterior.solve((sb * ytilde)[:, None])
        lam = _tf.constant(location, self.dtype)
        image = sb * link.apply(link.prior_matvec(link.apply_transpose(lam)))
        half_fit = 0.5 * float(_tf.reduce_sum(solved[:, 0] * image))
        log_det = posterior.log_determinant(seed)
        mean, variance = self._data_marginals(posterior, ytilde, residual)
        expected = self._expected(
            y_warped, mean + self._means()[self._site_output], variance,
            _np.asarray(residual, float))
        beta64 = _np.asarray(beta, float)
        sites = _np.sum(location * mean - 0.5 * beta64 * (mean ** 2
                                                          + variance))
        log_zt = -0.5 * log_det.value + half_fit
        value = float(_np.sum(expected)) - sites + log_zt + jacobian
        return value, log_det.standard_error, converged and log_det.converged

    def log_likelihood(self):
        """The objective at the current parameters, and its standard error
        (zero where it is computed exactly): the log marginal likelihood
        under Gaussian likelihoods, the evidence lower bound at the current
        sites under any other."""
        if not self._gaussian:
            value, error, _ = self._elbo([self.options.seed, 0])
            return value, error
        out, jacobian = self._marginal([self.options.seed, 0])
        return out.value + jacobian, out.log_determinant.standard_error

    # ---- the E-step -----------------------------------------------------------
    def e_step(self, sweeps=SWEEPS, tolerance=SWEEP_TOLERANCE, update="cvi"):
        """Update the sites at fixed hyperparameters, by conjugate-
        computation variational inference.

        Each sweep reads the posterior of ``φ`` at every site,
        ``N(μ_n, v_n)``, and the expected log-likelihood's derivatives there,
        ``a_n`` and ``b_n`` (`geoml.gridded.expectations`), and moves the
        sites' natural parameters a step towards ``(a_n - 2 b_n μ_n, b_n)``;
        a precision below `SITE_FLOOR` is clipped to it. The step ramps up
        over `WARM_UP` sweeps to `STEP`. Where more than `CLIPPED_SHARE` of
        the sites clip, or the posterior moves more from one sweep to the
        next three times running, the step drops to `DAMPED_STEP`; where
        that fails too, the sweeps go on by the Gauss-Newton update, whose
        precision is a Fisher information and never clips
        (`expectations.gauss_newton_precision`). Each call appends what it
        did to `e_step_log`.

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

        Returns
        -------
        dict
            ``sweeps`` taken, ``converged``, ``update`` (``"cvi"``,
            ``"damped"`` or ``"gauss-newton"``, the last used), ``clipped``
            sites at the last sweep, and ``change``, the last sweep's.
        """
        if self._gaussian:
            return {"sweeps": 0, "converged": True, "update": "closed form",
                    "clipped": 0, "change": 0.0}
        y_warped, _ = self._measurements()
        offset = self._means()[self._site_output]
        link = self._link()
        residual, _ = link.residual()
        tau2 = _np.asarray(residual, float)
        scale = max(1.0, float(_np.sqrt(_np.max(_np.asarray(
            link.prior_variance(), float)))))
        location = _np.asarray(self.parameters["site_location"].get_value())
        beta = _np.asarray(self.parameters["site_precision"].get_value())
        if update not in ("cvi", "gauss-newton"):
            raise ValueError("update must be 'cvi' or 'gauss-newton'")
        growing, previous, last = 0, _np.inf, None
        change = _np.inf
        clipped, converged, taken = 0, False, 0
        for sweep in range(sweeps):
            posterior = _post.SitePosterior(link,
                                            _tf.constant(beta, self.dtype))
            mean, variance = self._data_marginals(
                posterior, _tf.constant(location / beta, self.dtype),
                residual)
            if last is not None:
                change = max(_np.max(_np.abs(mean - last[0])),
                             _np.max(_np.abs(variance - last[1]))) / scale
                if change < tolerance:
                    converged = True
                    break
                # the warm-up's growing step makes the change grow by design
                warmed = sweep > WARM_UP or update != "cvi"
                growing = growing + 1 if warmed and change > previous else 0
                previous = change
            last = (mean, variance)
            mu = mean + offset
            a, b = _np.zeros(len(mu)), _np.zeros(len(mu))
            precision = _np.zeros(len(mu))
            for likelihood, c, sites in self._groups():
                args = [_tf.constant(t[sites]) for t in
                        (y_warped, mu, variance, tau2)]
                _, a_g, b_g = _ex.site_derivatives(likelihood, *args,
                                                   column=c)
                a[sites], b[sites] = _np.asarray(a_g), _np.asarray(b_g)
                if update == "gauss-newton":
                    precision[sites] = _np.asarray(_ex.gauss_newton_precision(
                        likelihood, *args[1:], column=c))
            if update == "gauss-newton":
                targets = (a + precision * mean, -0.5 * precision)
            else:
                targets = (a - 2.0 * b * mean, b)
            step = DAMPED_STEP if update == "damped" else \
                STEP * min(1.0, (sweep + 1) / (WARM_UP + 1))
            if update == "gauss-newton":
                step = DAMPED_STEP
            location = (1.0 - step) * location + step * targets[0]
            raw = -2.0 * ((1.0 - step) * (-0.5 * beta) + step * targets[1])
            clipped = int(_np.sum(raw < SITE_FLOOR))
            beta = _np.maximum(raw, SITE_FLOOR)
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
        self.e_step_log.append(record)
        return record

    def train(self, evaluations=100, guard=5, epochs=3):
        """Search the hyperparameters by Bayesian optimization.

        ``epochs`` searches, each starting where the last one ended, its
        box centred there: a search's box reaches `BOX_WIDTH` transformed
        units either side of its start, and one search from a poor start
        can stop on the box's edge short of the optimum. Under Gaussian
        likelihoods each evaluation is the log marginal likelihood at one
        candidate, the sites following in closed form. Under any other, the
        sites are updated (`e_step`) before each search and held during it,
        each evaluation the evidence lower bound; a last E-step follows. A
        candidate whose solve did not converge counts as having failed.
        Each search ends at the evaluated point its surrogate rates best,
        checked against the next best with independent probes when the
        objective is estimated (see `geoml.gridded.bo.maximize`).

        Parameters
        ----------
        evaluations : int
            Evaluations of the objective per search, the first design
            included.
        guard : int
            Points re-evaluated with independent probes; ignored where the
            objective is exact.
        epochs : int
            Searches, each centred where the last ended (and, under a
            likelihood that is not Gaussian, after an E-step).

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
                if not self._gaussian:
                    self.e_step()
                # an edge before the last search is where the next starts
                self._search(evaluations, guard, report,
                             epoch * evaluations, warn=epoch == epochs - 1)
            if not self._gaussian:
                self.e_step()
        if self.options.verbose:
            print("\n")

    def _search(self, evaluations, guard, report, offset, warn=True):
        call = self._train_calls
        self._train_calls += 1
        exact = len(self._site_location) <= _post.DENSE_MAX
        names, box, start = self._names(), self._box(), self._theta()
        rng = _np.random.default_rng(
            [self.options.seed, _zlib.crc32(b"bo"), call])

        def objective(theta, independent):
            self._set_theta(theta)
            seed = [self.options.seed, 2 * call + 1 + int(independent)]
            try:
                if self._gaussian:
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

        choice = _bo.maximize(objective, start, box, evaluations, rng,
                              guard=0 if exact else guard, callback=callback)
        self._set_theta(choice.x)
        if self._gaussian:
            out, _ = self._marginal([self.options.seed, 2 * call + 1])
            self._set_means(out.mean)
        edge = (_np.isclose(choice.x, box[:, 0]) | _np.isclose(
            choice.x, box[:, 1])) & (box[:, 1] > box[:, 0]) & warn
        for i in _np.flatnonzero(edge):
            _warnings.warn("%s ended on the edge of its searched box (%.4g "
                           "in its transformed units): the likelihood wants "
                           "it further" % (names[i], choice.x[i]))

    # ---- prediction ---------------------------------------------------------
    def _features(self, n_draws, l, prior):
        """Random Fourier features of member ``l``'s prior, ``n_draws``
        sets of `FEATURES`: exact for a mixture of Gaussians, whose
        spectral density is a mixture of Gaussians -- a component drawn by
        its weight, then a frequency of variance ``2 ρ_q / r_d²`` along each
        axis.

        Returns
        -------
        frequencies : ndarray
            ``[n_draws, FEATURES, n_dim]``, in the node's frame.
        weights : ndarray
            ``[n_draws, FEATURES, 2]``, the cosines' and the sines'.
        """
        member = self.members[l]
        rates, mixture = _prior.kernel_mixture(member.kernel)
        rng = _np.random.default_rng(
            [self.options.seed, _zlib.crc32(b"fourier features"), l])
        component = rng.choice(len(rates), size=(n_draws, FEATURES),
                               p=mixture / mixture.sum())
        scale = _np.sqrt(2.0 * rates[component])[:, :, None] \
            / prior.ranges[None, None, :]
        frequencies = rng.standard_normal(
            (n_draws, FEATURES, member.n_dim)) * scale
        return frequencies, rng.standard_normal((n_draws, FEATURES, 2))

    def _prior_draws(self, l, x, features, amplitude):
        """Member ``l``'s prior draws at locations ``x``, ``[n, n_draws]``.
        The locations are put in the node's frame and centred on its grid in
        float64 before anything is cast, which keeps every phase within the
        grid's extent times a frequency."""
        member = self.members[l]
        frequencies, weights = features
        centred = _tf.constant(member.to_frame(x) - member.grid.origin,
                               self.dtype)
        return amplitude / _np.sqrt(FEATURES) * _fourier_draws(
            centred, _tf.constant(frequencies, self.dtype),
            _tf.constant(weights, self.dtype))

    def _site_draws(self, link, x, features):
        """The prior draws at the link's sites, ``[n, n_draws]``: each
        member's at the sites' locations ``x``, mixed."""
        out = 0.0
        for l, (prior, c) in enumerate(zip(link.priors, link.coefficients)):
            draws = self._prior_draws(l, x, features[l], prior.amplitude)
            out = out + c[:, None] * _tf.gather(draws, link.location)
        return out

    def _prediction_state(self, n_sim, posterior=None, ytilde=None):
        """Everything a batch reads, solved once: the posterior mean on the
        grids, each draw's correction on the grids, and the variance's
        caches. Realization ``s`` at ``x*`` is ``μ + w*ᵀ (m - h_s) +
        f_s(x*)``, Matheron's rule with the prior draw ``f_s`` from random
        Fourier features and ``h_s`` the grids' image of ``A⁻¹ b_s``,
        ``b_s = B½ (f_s(X) + ε_s) ~ N(0, A)``. ``posterior`` and ``ytilde``
        override the model's own sites (the E-step's large-n marginals)."""
        means = self._means()
        if posterior is None:
            link = self._link()
            residual, _ = link.residual()
            beta, ytilde = self._sites(link, residual)
            posterior = _post.SitePosterior(link, beta)
        else:
            link = posterior.link
            residual, _ = link.residual()
        sb = posterior.sqrt_beta
        dense = posterior.dense
        n_draws = n_sim + (0 if dense else VARIANCE_DRAWS)
        features = [self._features(max(n_draws, 1), l, prior)
                    for l, prior in enumerate(link.priors)]
        coordinates = _np.asarray(self.data.coordinates,
                                  dtype=float)[self._rows]
        at_data = self._site_draws(link, coordinates, features)[:, :n_draws]
        # what a site says beyond the residual, which the prior draw already
        # carries at every scale, so that b_s has A's covariance: the noise
        # under a Gaussian likelihood, B⁻¹ = noise + τ²
        spread = _tf.sqrt(_tf.maximum(1.0 / sb ** 2 - residual, 0.0))
        noise_draws = spread[:, None] * _tf.random.stateless_normal(
            [posterior.n, n_draws],
            [self.options.seed, _zlib.crc32(b"site noise")], dtype=self.dtype)
        b0 = sb * ytilde
        rhs = _tf.concat([b0[:, None], sb[:, None] * (at_data + noise_draws)],
                         axis=1)
        solved, converged = posterior.solve(rhs)
        if not converged:
            _warnings.warn("the prediction's solve did not converge in 1000 "
                           "iterations; its answer is not to be trusted")
        on_grid = link.prior_matvec(link.apply_transpose(sb[:, None] * solved))
        state = dict(link=link, posterior=posterior, mean=means,
                     grid_mean=on_grid[:, 0], grid_draws=on_grid[:, 1:],
                     features=features, n_sim=n_sim)
        if not dense:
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

    def _predict_rows(self, state, x):
        """Mean, latent variance and realizations of every output at
        locations ``x``, ``[n, O]``, ``[n, O]`` and ``[n, O, n_sim]``, and
        the share clamped."""
        train, n_sim = state["link"], state["n_sim"]
        at = train.at([_interp.Interpolation(m.grid, m.to_frame(x),
                                             self.dtype)
                       for m in self.members])
        n, o = x.shape[0], self.n_outputs
        mean = _tf.constant(state["mean"][at.output], self.dtype) \
            + at.apply(state["grid_mean"])
        corrections = at.apply(state["grid_draws"])
        at_x = self._site_draws(at, x, state["features"])
        deviations = at_x[:, :corrections.shape[1]] - corrections
        realizations = mean[:, None] + deviations[:, :n_sim]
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
        return _tf.reshape(mean, [n, o]), \
            _tf.reshape(_tf.maximum(variance, 0.0), [n, o]), \
            _tf.reshape(realizations, [n, o, -1]), at.clamped_fraction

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

        state = self._prediction_state(n_sim)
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
                state, _np.asarray(x, dtype=float))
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


def _krylov_basis(posterior, start):
    """A Lanczos basis of ``A`` from ``start``: ``(Q, alpha, beta)``."""
    result = posterior.lanczos(start[:, None], VARIANCE_STEPS)
    taken = int(result.steps_taken.numpy()[0])
    return (result.basis[:, :taken, 0], result.alpha[:taken, 0],
            result.beta[:max(taken - 1, 0), 0])
