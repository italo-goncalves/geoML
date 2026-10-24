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
from geoml.gridded import interpolation as _interp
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


def _zscores(warping):
    links = list(warping.warpings) if isinstance(
        warping, _warp.ChainedWarping) else [warping]
    return [w for w in links if isinstance(w, _warp.ZScore)]


class GriddedVGP(_models._GPModel):
    """A Gaussian process on a regular grid of inducing values, fitted
    without gradients.

    The hyperparameters -- the node's ranges and amplitude, the noise and
    whatever the warping trains -- are searched by Bayesian optimization of
    the log marginal likelihood, the variance the interpolation cannot
    represent collapsed into the noise. A `ZScore` in the warping is fixed
    once initialized, its scale being the amplitude's and the noise's to
    set, and a constant prior mean takes its place, profiled out in closed
    form. Single variables with a Gaussian likelihood for now.

    TensorFlow's TF32 matmuls are switched off when the model is built:
    they would cost float32 three of its digits on a GPU, and no float64
    code reads the setting.

    Parameters
    ----------
    data : geoml.data.PointData
        The training data.
    variables : dict
        ``{name: likelihood}``, one variable.
    latent_network : geoml.gridded.GP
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
    """

    def __init__(self, data, variables, latent_network, options=None):
        super().__init__(options=_models._ModelOptions() if options is None
                         else options)
        _tf.config.experimental.enable_tensor_float_32_execution(False)
        if not isinstance(variables, dict) or len(variables) != 1:
            raise ValueError("a gridded model takes one variable, as "
                             "{name: likelihood}")
        (name, likelihood), = variables.items()
        if type(likelihood) is not _lk.Gaussian:
            raise NotImplementedError(
                "a gridded model takes a Gaussian likelihood for now, not %s"
                % type(likelihood).__name__)
        if likelihood.size != 1:
            raise NotImplementedError("a gridded model takes a single "
                                      "column for now")
        if not isinstance(latent_network, _network.GP):
            raise TypeError("the latent network must be a geoml.gridded.GP")
        if data.n_dim != latent_network.n_dim:
            raise ValueError("the node has %d dimensions and the data %d"
                             % (latent_network.n_dim, data.n_dim))
        self.data = data
        self.variables = [name]
        self.likelihoods = [likelihood]
        self.leaf = latent_network
        self._n_dim = data.n_dim
        self.dtype = _tf.float32
        # the leaf, then the likelihood, then the mean: a save stores the
        # parameters by registration order
        self._register(self.leaf)
        self._register(likelihood)
        self._add_parameter("mean", _gpr.RealParameter(
            0.0, -1e300, 1e300, fixed=True))

        y, has_value = data.variables[name].get_measurements()
        rows = _np.all(_np.asarray(has_value) == 1.0, axis=1)
        self._rows = _np.flatnonzero(rows)
        self.y = _np.asarray(y, dtype=float)[rows]
        stored = data.metadata.get("declustering")
        weights = None if stored is None \
            else _np.asarray(stored.values, dtype=float).ravel()[rows]
        likelihood.initialize(self.y, weights=weights)
        for zscore in _zscores(likelihood.warping):
            for parameter in zscore.parameters.values():
                parameter.fix()

        coordinates = _np.asarray(data.coordinates, dtype=float)[rows]
        self.leaf.build(coordinates)
        self._interpolation = _interp.Interpolation(
            self.leaf.grid, self.leaf.to_frame(coordinates), self.dtype)
        if self._interpolation.clamped_fraction > 0:
            _warnings.warn("%.1f%% of the training data lie outside the grid "
                           "and read its edge"
                           % (100 * self._interpolation.clamped_fraction))
        self.training_log = []
        self._train_calls = 0

    def __repr__(self):
        return "Gridded variational GP model\n\nVariables:\n \t%s (%s)\n" \
            "\nGrid: %s points, spacing %s\n" % (
                self.variables[0], type(self.likelihoods[0]).__name__,
                self.leaf.grid.shape, list(self.leaf.spacing))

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

    def _marginal(self, seed):
        likelihood = self.likelihoods[0]
        likelihood.warping.refresh()
        y_warped, log_derivative = likelihood.warping.forward(self.y)
        noise = float(_np.asarray(likelihood.parameters["noise"].get_value())
                      .ravel()[0])
        out = _post.gaussian_marginal(
            self.leaf.prior(self.dtype), self._interpolation,
            _np.asarray(y_warped)[:, 0], noise, seed)
        return out, float(_np.sum(_np.asarray(log_derivative)))

    def log_likelihood(self):
        """The log marginal likelihood at the current parameters, and its
        standard error (zero where it is computed exactly)."""
        out, jacobian = self._marginal([self.options.seed, 0])
        return out.value + jacobian, out.log_determinant.standard_error

    def train(self, evaluations=100, guard=5):
        """Search the hyperparameters by Bayesian optimization.

        Each evaluation is the log marginal likelihood at one candidate; a
        candidate whose solve did not converge counts as having failed. The
        search starts where the parameters stand, and ends at the evaluated
        point the search's surrogate rates best, checked against the next
        best with independent probes when the likelihood is estimated (see
        `geoml.gridded.bo.maximize`).

        Parameters
        ----------
        evaluations : int
            Evaluations of the likelihood, the first design included.
        guard : int
            Points re-evaluated with independent probes; ignored where every
            log-determinant is exact.

        Warns
        -----
        UserWarning
            Where the chosen point lies on the edge of the searched box,
            naming the parameter: the likelihood wants it further.
        """
        call = self._train_calls
        self._train_calls += 1
        exact = self._interpolation.n_rows <= _post.DENSE_MAX
        names, box, start = self._names(), self._box(), self._theta()
        rng = _np.random.default_rng(
            [self.options.seed, _zlib.crc32(b"bo"), call])

        def objective(theta, independent):
            self._set_theta(theta)
            try:
                out, jacobian = self._marginal(
                    [self.options.seed, 2 * call + 1 + int(independent)])
            except _tf.errors.InvalidArgumentError:
                return -_np.inf, 0.0
            if not out.converged or not _np.isfinite(out.value):
                return -_np.inf, 0.0
            return out.value + jacobian, out.log_determinant.standard_error

        with _progress.reporting("train", evaluations, "evaluation") \
                as report:
            def callback(done, value):
                self.training_log.append(value)
                if self.options.verbose:
                    print("\rEvaluation %d | log likelihood: %s"
                          % (done, value), end="")
                report(done, bound=value)

            choice = _bo.maximize(objective, start, box, evaluations, rng,
                                  guard=0 if exact else guard,
                                  callback=callback)
        if self.options.verbose:
            print("\n")
        self._set_theta(choice.x)
        out, _ = self._marginal([self.options.seed, 2 * call + 1])
        self.parameters["mean"].set_value(out.mean)
        edge = (_np.isclose(choice.x, box[:, 0]) | _np.isclose(
            choice.x, box[:, 1])) & (box[:, 1] > box[:, 0])
        for i in _np.flatnonzero(edge):
            _warnings.warn("%s ended on the edge of its searched box (%.4g "
                           "in its transformed units): the likelihood wants "
                           "it further" % (names[i], choice.x[i]))

    # ---- prediction ---------------------------------------------------------
    def _features(self, n_draws, prior):
        """Random Fourier features of the prior, ``n_draws`` sets of
        `FEATURES`: exact for a mixture of Gaussians, whose spectral
        density is a mixture of Gaussians -- a component drawn by its weight,
        then a frequency of variance ``2 ρ_q / r_d²`` along each axis.

        Returns
        -------
        frequencies : ndarray
            ``[n_draws, FEATURES, n_dim]``, in the node's frame.
        weights : ndarray
            ``[n_draws, FEATURES, 2]``, the cosines' and the sines'.
        """
        rates, mixture = _prior.kernel_mixture(self.leaf.kernel)
        rng = _np.random.default_rng(
            [self.options.seed, _zlib.crc32(b"fourier features")])
        component = rng.choice(len(rates), size=(n_draws, FEATURES),
                               p=mixture / mixture.sum())
        scale = _np.sqrt(2.0 * rates[component])[:, :, None] \
            / prior.ranges[None, None, :]
        frequencies = rng.standard_normal(
            (n_draws, FEATURES, self.leaf.n_dim)) * scale
        return frequencies, rng.standard_normal((n_draws, FEATURES, 2))

    def _prior_draws(self, frame, frequencies, weights, amplitude):
        """The prior draws at locations in the node's frame, ``[n,
        n_draws]``. The locations are centred on the grid in float64 before
        anything is cast, which keeps every phase within the grid's extent
        times a frequency."""
        centred = _tf.constant(frame - self.leaf.grid.origin, self.dtype)
        return amplitude / _np.sqrt(FEATURES) * _fourier_draws(
            centred, _tf.constant(frequencies, self.dtype),
            _tf.constant(weights, self.dtype))

    def _prediction_state(self, n_sim):
        """Everything a batch reads, solved once: the posterior mean on the
        grid, each draw's correction on the grid, and the variance's
        caches. Realization ``s`` at ``x*`` is ``μ + w*ᵀ (m - h_s) +
        f_s(x*)``, Matheron's rule with the prior draw ``f_s`` from random
        Fourier features and ``h_s`` the grid image of ``A⁻¹ b_s``,
        ``b_s = ε_s + B½ f_s(X) ~ N(0, A)``."""
        likelihood = self.likelihoods[0]
        likelihood.warping.refresh()
        y_warped = _np.asarray(likelihood.warping.forward(self.y)[0])[:, 0]
        noise = float(_np.asarray(likelihood.parameters["noise"].get_value())
                      .ravel()[0])
        mean = float(self.parameters["mean"].get_value())
        prior = self.leaf.prior(self.dtype)
        w = self._interpolation
        residual, _ = prior.residual(w)
        posterior = _post.SitePosterior(prior, w, 1.0 / (noise + residual))
        sb = posterior.sqrt_beta
        dense = posterior.dense
        n_draws = n_sim + (0 if dense else VARIANCE_DRAWS)
        frequencies, weights = self._features(n_draws, prior)
        at_data = self._prior_draws(
            self.leaf.to_frame(_np.asarray(self.data.coordinates,
                                           dtype=float)[self._rows]),
            frequencies, weights, prior.amplitude)
        # the measurement noise alone: the residual is in the prior draw,
        # which reads the kernel at every scale, so that b_s has A's
        # covariance, B⁻¹ = noise + τ²
        noise_draws = _np.sqrt(noise) * _tf.random.stateless_normal(
            [posterior.n, n_draws],
            [self.options.seed, _zlib.crc32(b"site noise")], dtype=self.dtype)
        b0 = sb * _tf.constant(y_warped - mean, self.dtype)
        rhs = _tf.concat([b0[:, None], sb[:, None] * (at_data + noise_draws)],
                         axis=1)
        solved, converged = posterior.solve(rhs)
        if not converged:
            _warnings.warn("the prediction's solve did not converge in 1000 "
                           "iterations; its answer is not to be trusted")
        on_grid = prior.matvec(w.apply_transpose(sb[:, None] * solved))
        state = dict(prior=prior, posterior=posterior, mean=mean,
                     grid_mean=on_grid[:, 0], grid_draws=on_grid[:, 1:],
                     frequencies=frequencies, weights=weights, n_sim=n_sim)
        if not dense:
            # the variance's exact part from a Lanczos basis of A, and the
            # draws deflated by it for the Monte Carlo remainder
            q, alpha, beta = _krylov_basis(posterior, b0)
            root = _post._krylov.lanczos_inverse_root(q, alpha, beta)
            state["grid_root"] = prior.matvec(w.apply_transpose(
                sb[:, None] * root))
            draws = rhs[:, 1 + n_sim:]
            deflated = solved[:, 1 + n_sim:] \
                - _post._krylov.lanczos_solve(q, alpha, beta, draws)
            state["grid_deflated"] = prior.matvec(w.apply_transpose(
                sb[:, None] * deflated))
        return state

    def _predict_rows(self, state, x):
        """Mean, latent variance and realizations at locations ``x``,
        ``[n]``, ``[n]`` and ``[n, n_sim]``, and the share clamped."""
        prior, n_sim = state["prior"], state["n_sim"]
        frame = self.leaf.to_frame(x)
        w = _interp.Interpolation(self.leaf.grid, frame, self.dtype)
        mean = state["mean"] + w.apply(state["grid_mean"])
        corrections = w.apply(state["grid_draws"])
        at_x = self._prior_draws(frame, state["frequencies"],
                                 state["weights"], prior.amplitude)
        deviations = at_x - corrections
        realizations = mean[:, None] + deviations[:, :n_sim]
        variance_prior = prior.amplitude ** 2
        if "grid_root" not in state:
            # exact: σ² - cᵀ A⁻¹ c, c = B½ W Σ w*, a chunk of rows at a time
            posterior = state["posterior"]
            train = posterior.interpolation
            reduction = []
            for lo in range(0, w.n_rows, _EXACT_CHUNK):
                rows = _tf.range(lo, min(lo + _EXACT_CHUNK, w.n_rows))
                cross = posterior.sqrt_beta[:, None] * prior.cross_covariance(
                    train.index_by_axis, train.weight_by_axis,
                    [_tf.gather(i, rows) for i in w.index_by_axis],
                    [_tf.gather(v, rows) for v in w.weight_by_axis])
                reduction.append(_tf.reduce_sum(
                    cross * _tf.linalg.cholesky_solve(posterior.cholesky,
                                                      cross), axis=0))
            variance = variance_prior - _tf.concat(reduction, axis=0)
        else:
            exact_part = _tf.reduce_sum(w.apply(state["grid_root"]) ** 2,
                                        axis=1)
            monte_carlo = _tf.reduce_mean(
                w.apply(state["grid_deflated"]) ** 2, axis=1)
            corrected = variance_prior - exact_part - monte_carlo
            pathwise = _tf.reduce_mean(deviations[:, n_sim:] ** 2, axis=1)
            use = (monte_carlo <= _HYBRID_SHARE * pathwise) \
                & (corrected >= 0.0)
            variance = _tf.where(use, corrected, pathwise)
        return mean, _tf.maximum(variance, 0.0), realizations, \
            w.clamped_fraction

    def predict(self, newdata, n_sim=None, include_noise=True, where=None):
        """Predict at new locations, writing the answer into the container.

        As `VGPNetwork.predict`: the variable is created on `newdata` if
        absent and filled in place -- prediction, latent moments,
        realizations and the columns its kind adds. The latent variance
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
        name, likelihood = self.variables[0], self.likelihoods[0]
        fresh = name not in newdata.variables.keys()
        if fresh:
            self.data.variables[name].copy_to(newdata)
        if where is None or fresh \
                or _models._stored_n_sim(newdata.variables[name]) is None:
            newdata.variables[name].allocate_simulations(n_sim)
        inputs = self.data.variables[name].prediction_input()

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
            mean = _tf.cast(mean, _tf.float64)[:, None]
            variance = _tf.cast(variance, _tf.float64)[:, None]
            out = likelihood.predict(
                mean, variance,
                _tf.cast(realizations, _tf.float64)[:, None, :], variance,
                include_noise=include_noise, n_splits=splits, **inputs)
            newdata.variables[name].update(batch, elementwise=True, **out)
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
