# geoML - machine learning models for geospatial data
# Copyright (C) 2019  Ítalo Gomes Gonçalves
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
# along with this program. If not, see <https://www.gnu.org/licenses/>.

# ProjectedVGP stays out on purpose: importable for old saves, unadvertised
# until its latent side (geoml.latent.fourier) earns tests.
__all__ = ["GP", "NearestGP", "GPEnsemble", "Normalizer", "StructuralField",
           "GPOptions", "VGPNetwork", "refine", "cross_validate",
           "score_measurements", "conformalize",
           "ConformalCalibration"]

import numpy as np
from collections.abc import Sequence
from typing import Any as _Any, Literal as _Literal, cast as _cast

import geoml._progress as _progress
import geoml._types as _types
import geoml.data as _data
import geoml.data.neighbours as _neighbours
import geoml.kernels as _kr
import geoml.parameter as _gpr
import geoml.latent as _latent
import geoml.latent.nearest as _nearest
import geoml.likelihood as _lk
import geoml.warping as _warp
import geoml.math.tf as _tftools
import geoml.metrics as _metrics
import geoml.persistence as _persistence
import geoml.stats.random as _srandom
import geoml

import contextlib as _contextlib
import dataclasses as _dataclasses
import hashlib as _hashlib
import inspect as _inspect
import numpy as _np
import pandas as _pd
import scipy.spatial as _spatial
import tensorflow as _tf
import copy as _copy
import itertools as _iter
import os as _os
import shutil as _shutil
import tempfile as _tempfile
import time as _time
import warnings

import tensorflow_probability as _tfp
_tfd = _tfp.distributions

# How much `predict_measurements` will hold in RAM before it refuses. It
# returns the whole answer as one array per variable, and the answer is
# `n_sim * n_nodes` values a row for each column: 5 KB a row at the
# defaults, measured. The peak was twice that while the batches were kept
# in a list and concatenated at the end (a 92 MB answer cost 182 MB of
# resident memory); since 0.9.11 each batch is placed into the whole by
# its rows, which a prediction by expert needs, its groups coming in no
# order of rows, and the whole and one batch are live at once. Ungoverned, a
# cross-validation fold over a few million rows asks for tens of gigabytes
# and the Linux OOM killer ends the session, which is what happened on
# 2026-09-04 (63 GB resident, the notebook's kernel killed outright).
# A fixed ceiling rather than a share of free memory: a limit that moves
# with the machine makes the same script fail in one place and not another,
# and there is no portable way to ask. Generous on purpose -- 400 000 rows
# of a scalar variable at the defaults -- since the point is to stop the
# catastrophe, not to police ordinary use.
MEASUREMENT_LIMIT = 2 * 1024 ** 3

# The rows a prediction by expert carries the data's expert weights to at
# once (`_expert_groups`): `rows x neighbours x experts` doubles, 134 MB at
# 8 neighbours and 32 experts
_CARRIED_ROWS = 1 << 16

# What XLA raises for a graph it will not compile (an operation it has no
# kernel for, a shape it cannot settle): a prediction under `jit_predict`
# then runs the plain graph (`VGPNetwork._with_xla`). Running out of memory
# is not among them -- that is the batch's size, not XLA's refusal
_XLA_REFUSALS = (_tf.errors.InvalidArgumentError,
                 _tf.errors.UnimplementedError, _tf.errors.InternalError)


class _ModelOptions:
    def __init__(self, verbose=True, prediction_batch_size=20000,
                 training_batch_size=2000):
        self.verbose = verbose
        self.training_batch_size = training_batch_size
        self.prediction_batch_size = prediction_batch_size
        # Drawn, not taken: `geoml.set_seed` is the one knob, so the same call
        # that fixes the initial parameters must fix training's Monte Carlo
        # draws and the simulation stream, which read this number through
        # stateless TensorFlow sampling. A saved model keeps the number it
        # drew (`persistence` restores the options `vars` wholesale, skipping
        # this constructor), so its simulations replay exactly on reload.
        self.seed = int(_srandom.rng().integers(2 ** 31 - 1))

    def __repr__(self):
        return "%s(%s)" % (self.__class__.__name__, ", ".join(
            "%s=%r" % item for item in vars(self).items()))

    def batch_index(self, n_data, batch_size=None):
        if batch_size is None:
            batch_size = self.training_batch_size

        return _data.batch_index(n_data, batch_size)


class GPOptions(_ModelOptions):
    # Class defaults, so that a model saved before these options existed still
    # opens: `persistence` rebuilds options with `__new__` plus a `vars()`
    # update, never calling `__init__`, so the instance dict has no entry and
    # the lookup falls through to here.
    jit_predict = False
    qmc_simulations = False
    # What the catalogue says of the options under `propagation="joint"`,
    # beside what the nodes and kernels declare: the one other option it
    # needs (`VGPNetwork._check_expected_kernel`, checked in
    # `test_catalogue.py`).
    _catalogue = {
        "joint": {"requires": {"expert_propagation": "independent"}}}
    # what a model saved before 0.9.0 was trained under; a new one takes the
    # `__init__` defaults below
    expert_propagation = "consensus"
    propagation = "marginal"
    training_tolerance = None
    # a model saved before 0.9.3 trained on one fixed set of draws
    fresh_training_draws = False
    # the conditioned quadrature's memory budget, new in 0.9.4, the same for
    # a model saved before
    quadrature_memory = 2e9
    # a model saved before 0.9.4 keeps the moments and realizations of 0.9.3
    full_variance = False
    # a model saved before 0.9.8 computes its quadrature in double precision
    quadrature_precision = "float64"
    # a model saved before 0.10.0 takes the conditioned quadrature
    deep_moments = "quadrature"
    # a model saved before 0.10.6 weights its experts by their variances
    expert_weights = "variance"
    expert_temperature = 1.0
    expert_blend = "moments"

    def __init__(self, verbose: bool = True,
                 prediction_batch_size: int = 20000, jitter: float = 1e-9,
                 training_batch_size: int = 2000, training_samples: int = 20,
                 jit_predict: bool = True, qmc_simulations: bool = False,
                 expert_propagation: _Literal["consensus", "independent"]
                 = "independent",
                 training_tolerance: float | None = None,
                 propagation: _Literal["joint", "marginal"] = "joint",
                 fresh_training_draws: bool = True,
                 quadrature_memory: float | None = None,
                 full_variance: bool = True,
                 quadrature_precision: _Literal["float64", "float32"]
                 | None = None,
                 deep_moments: _Literal["hinge", "blur", "bound",
                                        "quadrature"] = "hinge",
                 expert_weights: _Literal["variance", "coverage"]
                 | None = None,
                 expert_temperature: float = 1.0,
                 expert_blend: _Literal["moments", "balanced"] = "moments"):
        """
        Configuration of Gaussian process models.

        This object can be passed on to models based on the Gaussian process in order to
        control their behavior.

        The `seed` that training and the simulations read is not a parameter:
        it is drawn from the package generator when the object is built, so
        `geoml.set_seed` before construction governs it the way it already
        governs parameter initialization, and a saved model keeps the number
        it drew.

        Parameters
        ----------
        verbose
            Whether to show the training process on screen.
        prediction_batch_size : int
            The most rows a prediction batch carries. Under `full_variance`
            a network with a GP node reading an uncertain input takes fewer
            where its quadrature and realizations would not fit
            `quadrature_memory` otherwise; the batching never changes the
            answer.
        jitter : float
            Small value added to covariance matrices for numerical stability.
        training_batch_size : int
            Number of data points per batch during training.
        training_samples : int
            Number of Monte Carlo samples to be drawn when training requires it.
        jit_predict : bool
            Whether to compile the prediction graph with XLA (the default for
            a new model since 0.9.11; a model saved before keeps what it was
            saved with, off unless it was set). Worth 3-5x on a grid of any
            size, and 1.6x on a GPU on a network of 32 experts, whose batches
            it also holds in a third of the memory; it agrees with the plain
            graph to rounding, realizations included. XLA compiles per
            distinct batch shape, so a grid that `prediction_batch_size` does
            not divide pays that cost twice. A graph XLA will not compile is
            predicted without it, with a warning, and the model stays without
            it for the rest of the process. On a GPU a network whose nodes
            read an uncertain input through the conditioned quadrature
            predicts without XLA whatever this says, an XLA-compiled
            quadrature having crashed the CUDA driver there. Prediction only:
            the same treatment makes training both slower and unstable.
        qmc_simulations : bool
            Whether to draw the posterior simulations from a seeded-scramble
            Sobol sequence instead of pseudo-random normals, so the same
            number of them covers the predictive distribution evenly rather
            than by chance. Measured on the Walker Lake model at 16-256
            simulations: the ensemble mean lands 7-37x closer to the exact
            posterior mean, proportions below a cut-off and the outer
            quantiles about a quarter closer -- the accuracy of half again to
            twice the simulations -- while the ensemble's own spread and the
            correlation between locations gain nothing, and the cost is not
            measurable. Deterministic given `seed`, batch-invariant either
            way. The sequence covers at most 21201 dimensions (`size` times
            the inducing points of a node), beyond which scipy refuses.
        expert_propagation : str
            How a deep network's experts see each other's inducing sets,
            for every `BasicGP` in the network at once. `"independent"`
            (the default since 0.9.0) lets each expert speak for its own
            set alone -- O(K) in the expert count -- so duplicated points
            in overlapping sets may disagree, and the data-side weighting
            arbitrates. `"consensus"` (the default before, and what a model
            saved before 0.9.0 keeps) predicts every expert's set from
            every other and combines by precision weighting -- O(K^2).
            Measured (Walker deep model and a 3000-point synthetic,
            K = 5-40): training 1.6x to 6.3x faster and prediction up to 8x
            as K grows; quality within a few percent of consensus and
            sometimes ahead, the consensus coupling appearing to slow
            optimization at large K. Only deep (multi-layer) networks are
            affected: below a terminal node the propagation never runs. An
            operation over GP nodes -- `Add`, `LinearCombination` -- still
            makes one layer: the answer and the time are the same under
            both rules until a GP node sits on top. The expected kernel
            (`propagation="joint"`) takes the independent rule only.
        training_tolerance : float, optional
            When to stop training before its iteration count runs out, as a
            fraction. The bound is smoothed, and training stops once its
            gain over the last twenty iterations falls below this share of
            everything gained since the call began. `None` (the default)
            trains for exactly as long as it is told, which is what every
            version before 0.6.5 did. 0.01 is a reasonable setting.

            The count passed to `train_full`/`train_svi` remains the cap,
            and the criterion only ever ends training sooner. It is
            deliberately unable to stop a model that begins the call already
            converged: with nothing gained, there is nothing to take a
            fraction of, and the run goes to its cap. Training in phases is
            the pattern this protects -- a smaller learning rate makes
            progress the previous phase could not, and each phase is judged
            against its own starting point.
        propagation : str
            How a GP node reads an input that is another node's uncertain
            output. `"joint"` (the default since 0.9.0) averages the
            node's kernel over its input's distribution -- the expected
            kernel -- each node handing its children the covariance between
            locations along with the variances, so two locations whose
            inputs move together stay correlated. `"marginal"` (what a
            model saved before 0.9.0 keeps) hands on each location's
            variance alone and widens the range by half of it, which
            understates a deep model's uncertainty by orders of magnitude
            and lets training buy a small noise with it. Only a GP node
            above another GP node, or above an uncertain input, is
            affected. Under `"joint"` the expert propagation must be
            `"independent"`, and a GP node reading an uncertain input takes
            the Gaussian, exponential, Matérn or rational quadratic kernel.
        fresh_training_draws : bool
            Whether the `training_samples` realizations a Monte Carlo bound
            averages over are drawn afresh at every training step (the
            default since 0.9.3), or the same set at every step (what every
            version before it did, and what a model saved before it keeps).
            Only a model that trains on realizations is
            affected -- a leaf that is not Gaussian, such as a
            `GaussianMixture`, or a warping that mixes components; a
            Gaussian leaf under a likelihood that integrates by quadrature
            reads none. With the same set, the bound is an average over
            those draws, which the parameters can partly fit; drawn afresh
            it is an unbiased, noisier estimate of the bound itself. The
            draws follow the step count, so training split into chunks
            replays one call exactly, and a new optimizer starts the count
            again. Measured: fixed draws leave the training log 10-20 nats
            above the bound the parameters actually reach, the predictions
            move 2.5-5x more with the draw seed, and a sampled deep bound
            settles in the worse basin; drawn afresh, none of that, at no
            cost per step.
        quadrature_memory : float
            The memory, in bytes, a GP node reading an uncertain input may
            hold at once for its quadrature over the input and for its
            realizations. Within it every node of the quadrature is taken
            at once and differentiated plainly, which is fastest; past it,
            the largest chunk it holds, in a loop recomputed in the
            backward pass, which keeps one chunk alive at a time. `None`
            (the default for a new model) takes a fifth of the device's
            memory -- the GPU's where TensorFlow sees one, else the host's,
            rounded down to a whole GiB -- divided among the GP nodes that
            take the quadrature, and never more than 2e9; a model saved
            before 0.9.7 keeps 2e9. The capacity rather than the memory
            free at the time, so that a model chunks, and so rounds, the
            same way in every process on one machine.
        full_variance : bool
            Whether the moments and the realizations carry the full variance
            (the default since 0.9.4; a model saved before it keeps what it
            was trained under). A GP node reading another node's output --
            a deep layer, a `GPWalk` -- takes the second moment of its input
            with its own inducing inputs uncertain too, by the form
            `deep_moments` names, and draws its
            realizations through its parent's; every GP node's realizations
            carry the variance its inducing points leave out, by random
            features, and every expert of a node draws from one prior draw,
            so the ensemble's variance is the reported one where the
            realizations used to carry the explained part alone. The
            prediction integrates that residual analytically, and an
            objective trained on realizations draws each location's
            marginal. Off,
            the moments and realizations of 0.9.3. The residual is drawn by
            random features of the node's kernel, which the Gaussian,
            rational quadratic, exponential and Matérn kernels have; the
            spherical and cubic have none, so their realizations carry
            only the explained part, and the model warns. The residual is
            large where a rough kernel meets a coarse set of inducing
            points: put inducing points where the model will be asked,
            the data's own locations among them. Measured: a deep model's
            realizations at 1.00 of the reported variance against 0.35-0.59
            before; on Walker Lake's GP on a GP a held-out RMSE of 160
            against 174-188, at 13-17x the training time with the old
            quadrature.
        quadrature_precision : {"float64", "float32"} or None
            The precision of the large arrays in the quadrature a GP node
            takes over an uncertain input and in its realizations' kernel:
            `"float32"` computes them in single precision, from offsets,
            gains and conditional variances taken in double, and returns
            the kernel in double, every product and sum after it in double
            too; in the realizations, the random features at the realized
            input and their products with the inducing points as well, the
            features' phase reduced in double first and the realizations
            assembled in double. Faster where single precision is, on a GPU
            above all, at a relative error of about single precision in the
            kernel and of a few parts in a million in the realizations --
            up to about a percent on a GPU whose single-precision products
            run on TensorFloat-32 cores, as TensorFlow lets them by default,
            the realizations then depending slightly on the batch they are
            computed in. The rational quadratic
            kernel's quadrature stays in double. `None`
            takes `"float32"` where TensorFlow sees a GPU and `"float64"`
            elsewhere, decided where the model runs.
        deep_moments : {"hinge", "blur", "bound", "quadrature"}
            How a GP node whose own inducing inputs are uncertain -- a deep
            layer, the reader of a `GPWalk` -- takes the variance of its
            output, under `full_variance` and the expected kernel.
            `"quadrature"` (what a model saved before 0.10.0 keeps) averages
            the conditional variance, clamped at zero, over 49 to 64 nodes
            of the input. The other three take no nodes. `"hinge"` (the
            default) averages the same clamped variance in closed form, the
            variance taken as Gaussian over the input. `"blur"` takes `1 - l
            (K + D)^-1 lᵀ` at the expected kernel `l` and adds the spread of
            the mean to first order. `"bound"` takes the same residual and
            the spread of the mean exactly, with the KL divergence replaced
            by an upper bound on it, so that under a Gaussian likelihood,
            two layers and one expert the training objective is a lower
            bound on the evidence; elsewhere it is a closure, as the other
            forms are. The exact spread is taken over every pair of inducing
            points, elementwise, at every location and for every pair of the
            kernel's Gaussian components -- one for the Gaussian kernel, 36
            for the exponential and the Matérn kernels -- so `"bound"` is
            the slowest form, and with those kernels slower than the
            quadrature by far; the model warns. Measured on the Walker Lake
            GP on a GP, 16 experts of 100 inducing points, the Gaussian
            kernel: a training step of 0.5 s under `"hinge"` and `"blur"`,
            1.3 s under the quadrature, 2.8 s under `"bound"`. The
            realizations follow the form: under the closed forms every draw
            takes the residual the form reports, so the ensemble carries the
            reported variance -- under `"bound"` short of it by the inducing
            points' own spread given the input, which the bound counts and a
            draw at the conditioned kernel does not (measured 0.88 and 0.95
            of the reported variance on a GP on a GP and on a GP reading the
            coordinates beside one). The bound charges for uncertain inducing
            inputs, and a walk is what makes its reader's uncertain: under
            `"bound"` a walk may train to nothing (on the manual's folded
            vein its reach went to 0.02, and the deep map to the stationary
            one). The rational quadratic kernel and
            `AdditiveGP` keep the quadrature under `"bound"`, with a
            warning, and `AdditiveGP` refuses `"hinge"` and `"blur"`.
        expert_weights : {"variance", "coverage"} or None
            How a GP node weights its experts where they meet. `None` (the
            default) takes `"coverage"` wherever the network can, and
            `"variance"` under the marginal rule or with an
            `UncertainInputGP` or a `GradientConstrainedInput`. `"variance"`
            (what a model saved before 0.10.6 keeps) weights each by the
            variance it explains there, `(1 - v) / v`, normalized over the
            experts, so the weights move with training and every expert is
            computed at every location. `"coverage"` weights each by the
            same formula at a fixed reference posterior: `v` is one less the
            coverage of a Gaussian kernel over the expert's inducing points,
            its length four times the points' median spacing, in the input's
            own coordinates, so a weight depends on the location alone and is
            the same for every GP node of the input. A weight under a
            hundredth of the largest at its location is zero, and the
            expert is not computed there: where a GP node reads an
            uncertain input, `predict` then computes each group of locations
            with only its own experts. Needs
            `propagation="joint"` and inputs that are a `BasicInput` or a
            `GaussianInput` (weighted at its mean); `UncertainInputGP` and
            `GradientConstrainedInput` refuse it.
        expert_temperature : float
            The power the raw weights are raised to before they are
            normalized, under either rule: above one, each location leans
            further toward the expert that knows it best.
        expert_blend : {"moments", "balanced"}
            Under `"moments"` the weights sum to one and the blend reports
            `sum w mu` and `sum w v`. Under `"balanced"`, taken with
            `expert_weights="coverage"`, they are normalized to a unit sum of
            squares and the blend reports `sum w mu` and `sum w² v`: the
            moments of the weighted sum of independent experts, a model
            whose prior variance is one everywhere and whose training
            objective is its exact bound. Each expert is then a part of the
            field rather than a prediction of it, which a GP node reading
            another's output, a walk or a `GaussianInput` cannot take.
        """
        if expert_weights is not None and expert_weights \
                not in _latent.network._EXPERT_WEIGHT_RULES:
            raise ValueError(
                "expert_weights must be 'variance', 'coverage' or None, "
                "got %r" % (expert_weights,))
        if expert_blend not in _latent.network._EXPERT_BLENDS:
            raise ValueError(
                "expert_blend must be 'moments' or 'balanced', got %r"
                % (expert_blend,))
        if expert_blend == "balanced" and expert_weights == "variance":
            raise ValueError(
                "the balanced blend takes fixed weights: pass "
                "expert_weights='coverage'")
        if not expert_temperature > 0:
            raise ValueError("expert_temperature must be positive, got %r"
                             % (expert_temperature,))
        if expert_weights == "coverage" and propagation != "joint":
            raise ValueError(
                "fixed expert weights (expert_weights='coverage') are read "
                "at each location's own coordinates, which the marginal "
                "rule's walk does not carry: pass propagation='joint'")
        if quadrature_precision not in (None, "float64", "float32"):
            raise ValueError(
                "quadrature_precision must be 'float64', 'float32' or None, "
                "got %r"
                % (quadrature_precision,))
        if expert_propagation not in ("consensus", "independent"):
            raise ValueError(
                "expert_propagation must be 'consensus' or 'independent', "
                "got %r" % (expert_propagation,))
        if propagation not in ("joint", "marginal"):
            raise ValueError(
                "propagation must be 'joint' or 'marginal', got %r"
                % (propagation,))
        if propagation == "joint" and expert_propagation == "consensus":
            raise ValueError(
                "the expected kernel (propagation='joint') takes each "
                "expert's own chain, which is the independent rule; pass "
                "expert_propagation='independent', or propagation='marginal' "
                "for the consensus")
        if deep_moments not in _latent.network._DEEP_MOMENT_FORMS:
            raise ValueError(
                "deep_moments must be 'bound', 'hinge', 'blur' or "
                "'quadrature', got %r" % (deep_moments,))
        super().__init__(verbose, prediction_batch_size,
                         training_batch_size)
        self.jitter = jitter
        self.training_samples = training_samples
        self.jit_predict = jit_predict
        self.qmc_simulations = qmc_simulations
        self.expert_propagation = expert_propagation
        self.training_tolerance = training_tolerance
        self.propagation = propagation
        self.fresh_training_draws = fresh_training_draws
        self.quadrature_memory = quadrature_memory
        self.full_variance = full_variance
        self.quadrature_precision = quadrature_precision
        self.deep_moments = deep_moments
        self.expert_weights = expert_weights
        self.expert_temperature = float(expert_temperature)
        self.expert_blend = expert_blend


class _Convergence:
    """Has the bound stopped improving? The rule behind `training_tolerance`.

    Smooths the bound with an exponential moving average and compares its
    gain over the last window against the gain since training started,
    stopping when the first is a small enough fraction of the second.

    Two things about that ratio are deliberate. Measuring progress from the
    **start of the phase** -- the calls one optimizer makes on one set of
    trained parameters, which a model carries from call to call
    (`VGPNetwork._training_phase`) -- keeps the phased pattern working: a
    model trained, given a smaller learning rate and trained again plateaus
    and then improves, and each phase is judged on its own terms, while
    training split into chunks stops where one call would. And measuring
    the recent gain against the total one rather than against the bound's
    value is the only scale-free choice available: an ELBO's magnitude means
    nothing on its own, since it grows with the number of data points and
    with whatever normalization the likelihood carries.

    The comparison is over a window rather than between consecutive
    iterations, which matters more than it sounds. For a bound approaching
    its limit with time constant `tau`, a per-iteration test fires once
    `exp(-t/tau) < tolerance * tau` -- so a slowly converging fit stops
    almost at once, and how early depends on `tau`, which nobody knows in
    advance. Over a window of `w`, it fires at
    `t > tau * log((exp(w/tau) - 1) / tolerance)`, which for `w` near `tau`
    is a few time constants whatever `tau` is.
    """

    # The window, in iterations (full batch) or epochs (SVI), used both as
    # the average's span and as how far back the comparison reaches.
    _WINDOW = 20

    def __init__(self, tolerance, window=None):
        self.tolerance = tolerance or 0.0
        self.window = self._WINDOW if window is None else int(window)
        self.start = None
        self.trail = []

    def stop(self, value):
        """Whether to stop, having seen `value` as the latest bound."""
        if self.tolerance <= 0.0:
            return False

        if self.start is None:
            self.start, smoothed = value, value
        else:
            weight = 2.0 / (self.window + 1.0)
            smoothed = weight * value + (1.0 - weight) * self.trail[-1]
        self.trail.append(smoothed)
        return self.settled()

    def settled(self):
        """Whether the bounds seen so far say stop, without adding one."""
        # nothing to look back at yet, which is the burn-in: a flat stretch
        # before any real progress has a small numerator and a small
        # denominator, and their ratio is not evidence of anything
        if self.tolerance <= 0.0 or len(self.trail) <= self.window:
            return False

        recent = abs(self.trail[-1] - self.trail[-1 - self.window])
        total = abs(self.trail[-1] - self.start)
        return recent < self.tolerance * total


# What `GP` and `NearestGP` share in the way they report a prediction: the
# prior draw behind the realizations, and the warping's back-map integrated
# over a normal, which is what `prediction`, the realizations and
# `noise_variance` are.

# frequencies of a random-feature prior draw (two features each)
_FREQUENCIES = 1024
# the key of the noise draws, one per datum, as `_location_normals` takes it
_NOISE_KEY = "GP.noise"


def _kernel_mixture(kernel):
    """The kernel as `(rates, weights, constant)` NumPy arrays and a float
    (`latent.network._kernel_components`), or an error where it has no
    random-feature form."""
    try:
        rates, weights, constant = _latent.network._kernel_components(kernel)
    except NotImplementedError:
        raise ValueError(
            "realizations need random features, which %s does not have: "
            "ask for n_sim=0, or use Exponential, Matern32, Matern52 or "
            "Gaussian" % type(kernel).__name__) from None
    return rates.numpy(), weights.numpy(), float(constant)


def _prior_draw(mixture, dim, n_sim, seed):
    """The random-feature prior draw of `n_sim` realizations, over the whole
    domain: `(frequencies, amplitudes, constant, weights)`, with the
    features of `latent.nearest.lattice_features` times the draw's weights
    `[2 count (+ 1), n_sim]`. A function of the seed alone."""
    rates, mixture_weights, constant = mixture
    frequencies, amplitudes = _nearest.lattice_frequencies(
        rates, mixture_weights, dim, _FREQUENCIES, seed=[seed, 1])
    weights = _tf.random.stateless_normal(
        [2 * _FREQUENCIES + int(constant > 0), n_sim], seed=[seed, 2],
        dtype=_tf.float64, alg="philox")
    return (_tf.constant(frequencies), _tf.constant(amplitudes), constant,
            weights)


def _prior_at(points, draw, variance, chunk=2048):
    """The prior draw `[m, s]` at `points` `[m, d]`, in ranges, of a field
    of variance `variance`; the features go in chunks of points."""
    frequencies, amplitudes, constant, weights = draw
    values = [_nearest.lattice_features(
        points[i:i + chunk], frequencies, amplitudes, constant) @ weights
        for i in range(0, int(points.shape[0]), chunk)]
    return _tf.sqrt(variance) * _tf.concat(values, axis=0)


def _integrate_back(warping, latent, sd, roots, weights):
    """The warping's back-map `g` integrated over a normal, by Gauss-Hermite
    quadrature with the `roots` and `weights` of `likelihood`: `latent` is
    `[b, s]`, `sd` a scalar or `[b, 1]`.

    Returns
    -------
    value, spread
        Both `[b, s]`: `E[g(latent + sd z)]`, `z` standard normal, and the
        variance `E[g^2] - E[g]^2` of `g` over the same `z`. With a linear
        `g` the value is `g(latent)` to rounding.
    """
    warping.refresh()
    sd = _tf.convert_to_tensor(sd, _tf.float64)
    nodes = latent[..., None] + _np.sqrt(2.0) * sd[..., None] * roots
    raw = _tf.reshape(warping.backward(_tf.reshape(nodes, [-1, 1])),
                      _tf.shape(nodes))
    value = _tf.reduce_sum(raw * weights, axis=-1)
    second = _tf.reduce_sum(_tf.square(raw) * weights, axis=-1)
    return value, _tf.maximum(second - value ** 2, 0.0)


def _noise_variance(warping, mean, field_sd, noise_sd, chunk=2048):
    """`noise_variance` of a prediction with no realizations: how far a
    fresh measurement of the field falls about the value reported there, in
    data units squared, as `VGPNetwork` defines it -- the spread of
    `g(f + eps)` over the noise `eps` (8 nodes), about its integral over
    `eps`, averaged over the field `f` normal with the latent `mean` `[b]`
    and standard deviation `field_sd` `[b]` (64 nodes). With realizations it
    is the average of that spread over them instead. The rows go in chunks,
    since each makes 512 values."""
    out = []
    for i in range(0, int(mean.shape[0]), chunk):
        nodes = mean[i:i + chunk, None] + _np.sqrt(2.0) \
            * field_sd[i:i + chunk, None] * _lk._ROOTS_64
        spread = _integrate_back(warping, nodes, noise_sd, _lk._ROOTS_8,
                                 _lk._WEIGHTS_8)[1]
        out.append(_tf.reduce_sum(spread * _lk._WEIGHTS_64, axis=-1))
    return _tf.concat(out, axis=0)


class _GPModel(_gpr.Parametric):
    def __init__(self, options=None):
        super().__init__()
        # Not a default argument: one `GPOptions()` would then be built at
        # import time and shared by every model that did not bring its own,
        # so setting an option on one model would set it on all of them.
        self.options = GPOptions() if options is None else options
        if options is None:
            self._record_options()
        self._pre_computations = {}
        self._n_dim = None
        self._compiled = {}

    def _record_options(self):
        """Write the options this model drew into the arguments it was built
        with, in place of the `None` it was given. A save writes those
        arguments, and `open` would otherwise build other options and draw
        another seed, which orders the data and draws the realizations."""
        names = list(_inspect.signature(type(self).__init__).parameters)[1:]
        args = self.__dict__.get("_init_args")
        if args is None or "options" not in names:
            return
        at = names.index("options")
        if at < len(args):
            self._init_args = args[:at] + (self.options,) + args[at + 1:]
        else:
            self._init_kwargs = dict(self._init_kwargs, options=self.options)

    def __str__(self):
        # a model is summarized, not written as a call: `pretty_print()` is
        # still there for the parameter tree
        return self.__repr__()

    @property
    def n_dim(self):
        return self._n_dim

    def set_learning_rate(self, rate):
        """
        Resets the model's optimizer with the provided learning rate. Will erase the optimizer's memory.

        Parameters
        ----------
        rate : float
            The learning rate to use.
        """
        raise NotImplementedError

    def save(self, path: _types.PathLike) -> _types.PathLike:
        """Save the model's structure, parameters and training data.

        The model is written as the constructor calls that built it, with
        their arguments, and the parameters' values, so `open` rebuilds the
        same model -- its seed included, so its simulations replay.

        Parameters
        ----------
        path
            Directory to write to, overwritten if it already exists.

        Returns
        -------
        path
            The location written to.

        See Also
        --------
        geoml.persistence.save_model
        """
        import geoml.persistence as _persistence
        return _persistence.save_model(self, path)

    @classmethod
    def open(cls, path: _types.PathLike,
             data: "_data._SpatialData | None" = None) -> "_GPModel":
        """Load a model saved with :meth:`save`.

        The model comes back with its variables and their types, ready to
        predict or to be trained further.

        Parameters
        ----------
        path
            A directory written by :meth:`save`.
        data
            A data object to build the model around, in place of the one it
            was trained on. Used to refit the same structure on a subset,
            as cross-validation does.

        Returns
        -------
        _GPModel
            The reopened model.

        See Also
        --------
        geoml.persistence.load_model
        """
        import geoml.persistence as _persistence
        return _persistence.load_model(path, data=data)


class GP(_GPModel):
    """
    Basic Gaussian process model.
    """
    def __init__(self, data, variable, covariance, warping=None,
                 directional_data=None, interpolation=False,
                 use_trend=False, options=None):
        """
        Basic Gaussian process model.

        This model is based on the standard Gaussian process for a single output variable. It supports warping
        for non-Gaussian variables and directional data as gradients of the modelled field, but not both simultaneously.

        Parameters
        ----------
        data
            A `PointData` object from the ´data´ module.
        variable : str
            The name of the variable to be modelled. Must be a continuous variable.
        covariance
            The covariance function to build the covariance matrices.
        warping
            An object from the `warping` module. If None, the data is assumed to have zero mean and unit variance.
        directional_data
            A `DirectionalData` object from the ´data´ module. The corresponding variable will be used as the gradient
            of the modelled field.
        interpolation : bool
            If `True`, will assume that the data is noiseless and try to honor the data points.
        use_trend : bool
            If `True`, will model a linear trend in the data in addition to the GP.
        options : GPOptions
            Additional configurations.
        """
        super().__init__(options)

        self.data = data
        self.variable = variable
        self.covariance = self._register(covariance)
        self.covariance.set_limits(data)

        if warping is None:
            warping = _warp.ZScore(1)
        self.warping = self._register(warping)

        keep = ~ _np.isnan(self.data.variables[self.variable].measurements.values)
        if _np.sum(keep) > 0:
            self.warping.initialize(
                self.data.variables[self.variable]
                    .measurements.values.to_numpy()[keep, None])

        self.directional_data = directional_data
        self.use_trend = use_trend

        self._add_parameter("noise", _gpr.PositiveParameter(0.1, 1e-6, 10))
        if interpolation:
            self.parameters["noise"].set_value(1e-6)
            self.parameters["noise"].fix()

        self.training_log = []
        self.optimizer = _tf.keras.optimizers.Adam(
            _tf.keras.optimizers.schedules.ExponentialDecay(1e-2, 1, 0.999),
            amsgrad=True
        )

        self._pre_computations.update({
            "log_likelihood": _tf.Variable(_tf.constant(0.0, _tf.float64)),
        })

        # Everything `refresh()` computes, cleared here so that a model whose
        # parameters changed cannot be predicted from a stale factorization.
        self.cov: _Any = None
        self.cov_chol: _Any = None
        self.cov_inv: _Any = None
        self.scale: _Any = None
        self.alpha: _Any = None
        self.x: _Any = None
        self.y: _Any = None
        self.x_dir: _Any = None
        self.y_dir: _Any = None
        self.directions: _Any = None
        self.y_warped: _Any = None
        self.log_derivative: _Any = None
        self.trend: _Any = None
        self.mat_a_inv: _Any = None
        self.trend_chol = None
        self.beta = None

    def __repr__(self):
        s = "Gaussian process model\n\n"
        s += "Variable: " + self.variable + "\n\n"
        s += "Kernel:\n"
        s += str(self.covariance)
        s += "\nWarping:\n"
        s += str(self.warping)
        return s

    def set_learning_rate(self, rate):
        self.optimizer = _tf.keras.optimizers.Adam(
            _tf.keras.optimizers.schedules.ExponentialDecay(rate, 1, 0.999),
            amsgrad=True
        )

    def refresh(self, jitter=1e-9):
        """
        Updates the model's internal state.

        If called within TensorFlow's eager mode, will allow inspection of the internal tensors.

        Parameters
        ----------
        jitter : float
            Small value added to the covariance matrices for numerical stability.
        """
        keep = ~ _np.isnan(
            self.data.variables[self.variable].measurements.values)

        with _tf.name_scope("GP_refresh"):
            self.y = _tf.constant(self.data.variables[self.variable]
                                  .measurements.values.to_numpy()[keep, None],
                                  _tf.float64)
            self.x = _tf.constant(self.data.coordinates[keep, :],
                                  _tf.float64)

            if self.directional_data is not None:
                self.x_dir = _tf.constant(self.directional_data.coordinates,
                                          _tf.float64)
                self.directions = _tf.constant(self.directional_data.directions,
                                               _tf.float64)

                cov = self.covariance.self_covariance_matrix(self.x)
                cov_d1 = self.covariance.covariance_matrix_d1(
                    self.x, self.x_dir, self.directions)
                cov_d2 = self.covariance.self_covariance_matrix_d2(
                    self.x_dir, self.directions)

                self.cov = _tf.concat([
                    _tf.concat([cov, cov_d1], axis=1),
                    _tf.concat([_tf.transpose(cov_d1), cov_d2], axis=1)
                ], axis=0)

                self.y_dir = _tf.constant(
                    self.directional_data.variables[self.variable]
                        .measurements.values.to_numpy(),
                    _tf.float64
                )
                self.y_warped = _tf.concat([
                    # self.warping.forward(self.y),
                    self.y,
                    self.y_dir[:, None]
                ], axis=0)
                self.log_derivative = _tf.constant(0.0, _tf.float64)

                eye = _tf.eye(_np.sum(keep) + self.directional_data.n_data,
                              dtype=_tf.float64)
                noise = _tf.concat([
                    _tf.ones([_np.sum(keep)], _tf.float64),
                    _tf.zeros([self.directional_data.n_data], _tf.float64)
                ], axis=0)
            else:
                self.cov = self.covariance.self_covariance_matrix(self.x)
                self.y_warped, self.log_derivative = self.warping.forward(self.y)

                eye = _tf.eye(_np.sum(keep), dtype=_tf.float64)
                noise = _tf.ones([_np.sum(keep)], _tf.float64)

            self.scale = _tf.sqrt(_tf.linalg.diag_part(self.cov))
            self.cov = self.cov / self.scale[:, None] / self.scale[None, :]
            noise = self.parameters["noise"].get_value() * noise
            noise = noise / self.scale**2

            self.cov_chol = _tf.linalg.cholesky(
                self.cov + _tf.linalg.diag(noise + jitter))
            self.cov_inv = _tf.linalg.cholesky_solve(self.cov_chol, eye)
            self.alpha = _tf.matmul(
                self.cov_inv, self.y_warped / self.scale[:, None])

            if self.use_trend:
                self.trend = _tf.concat([
                    _tf.ones([_np.sum(keep), 1], _tf.float64), self.x
                ], axis=1)

                if self.directional_data is not None:
                    trend_grad = _tf.concat([
                        _tf.zeros([self.directional_data.n_data, 1], _tf.float64),
                        self.directions
                    ], axis=1)
                    self.trend = _tf.concat([self.trend, trend_grad], axis=0)

                self.trend = self.trend / self.scale[:, None]
                mat_a = _tf.matmul(
                    self.trend, _tf.matmul(self.cov_inv, self.trend), True)
                eye = _tf.eye(self.data.n_dim + 1, dtype=_tf.float64)
                mat_a_inv = _tf.linalg.inv(mat_a + eye * jitter)
                self.mat_a_inv = mat_a_inv
                self.trend_chol = _tf.linalg.cholesky(mat_a_inv)
                self.beta = _tf.matmul(
                    mat_a_inv, _tf.matmul(self.trend, self.alpha, True))

    @_tf.function
    def log_likelihood(self, jitter=1e-9):
        """
        Computes the model's log-likelihood with the current parameters.

        Parameters
        ----------
        jitter : float
            Small value added to the covariance matrices for numerical stability.
        """
        self.refresh(jitter)

        with _tf.name_scope("GP_log_likelihood"):
            # `alpha` solves the system in units of `scale`, so the data it
            # multiplies are divided by it too
            fit = -0.5 * _tf.reduce_sum(
                self.y_warped / self.scale[:, None] * self.alpha)
            det = - _tf.reduce_sum(_tf.math.log(
                _tf.linalg.diag_part(self.cov_chol))) \
                  - _tf.reduce_sum(_tf.math.log(self.scale))
            const = -0.5 * _tf.cast(_tf.shape(self.cov)[0], _tf.float64)\
                    * _np.log(2 * _np.pi)
            log_lik = fit + det + const

            # log_derivative = self.warping.log_derivative(self.y)
            log_lik = log_lik + _tf.reduce_sum(self.log_derivative)

            if self.use_trend:
                det_2 = _tf.reduce_sum(_tf.math.log(
                    _tf.linalg.diag_part(self.trend_chol)))
                fit_2 = 0.5 * _tf.reduce_sum(
                    _tf.matmul(self.trend_chol,
                               _tf.matmul(self.trend, self.alpha, True),
                               True)**2)
                const_2 = 0.5 * _tf.constant(self.data.n_dim + 1, _tf.float64) \
                          * _np.log(2 * _np.pi)
                log_lik = log_lik + det_2 + fit_2 + const_2

            self._pre_computations["log_likelihood"].assign(log_lik)
            return log_lik

    @_tf.function
    def predict_raw(self, x_new, jitter=1e-9, prior=None):
        """
        The prediction at `x_new`: the latent moments, `average_sim`, and
        the realizations if a prior draw is given.

        Parameters
        ----------
        x_new
            `[m, d]` coordinates.
        jitter : float
            Small value added to the covariance matrices for numerical
            stability.
        prior
            `_prior_draw`'s tuple for the realizations to make, one column
            of its weights each; none if left out.
        """
        self.refresh(jitter)

        with _tf.name_scope("Prediction"):
            noise = self.parameters["noise"].get_value()

            # covariance
            cov_new = self.covariance.covariance_matrix(x_new, self.x)
            if self.directional_data is not None:
                cov_new_d1 = self.covariance.covariance_matrix_d1(
                    x_new, self.x_dir, self.directions)
                cov_new = _tf.concat([cov_new, cov_new_d1], axis=1)
            cov_new = cov_new / self.scale[None, :]

            # prediction
            mu = _tf.matmul(cov_new, self.alpha)

            point_var = self.covariance.point_variance(x_new)[:, None]
            gain = _tf.matmul(cov_new, self.cov_inv)
            explained_var = _tf.reduce_sum(gain * cov_new,
                                           axis=1, keepdims=True)
            var = _tf.maximum(point_var - explained_var, 0.0) + noise

            # trend
            if self.use_trend:
                trend_new = _tf.concat([
                    _tf.ones([_tf.shape(x_new)[0], 1], _tf.float64), x_new
                ], axis=1)

                trend_pred = trend_new - _tf.matmul(
                    cov_new, _tf.matmul(self.cov_inv, self.trend))
                mu = mu + _tf.matmul(trend_pred, self.beta)

                trend_var = _tf.reduce_sum(
                    _tf.matmul(trend_pred, self.mat_a_inv) * trend_pred,
                    axis=1, keepdims=True
                )
                var = var + trend_var

            # weights
            weights = (explained_var / (noise + 1e-6)) ** 2

            # `prediction` is E[g(z)], z ~ N(mu, var), noise included
            out = {"mean": mu[:, 0],
                   "variance": var[:, 0],
                   "weights": _tf.squeeze(weights),
                   "average_sim": _integrate_back(
                       self.warping, mu, _tf.sqrt(var),
                       _lk._ROOTS_64, _lk._WEIGHTS_64)[0][:, 0]}

            if prior is None:
                out["noise_variance"] = _noise_variance(
                    self.warping, mu[:, 0],
                    _tf.sqrt(_tf.maximum(var[:, 0] - noise, 0.0)),
                    _tf.sqrt(noise))
            else:
                # Matheron's rule, `f(x) + w (y - f(X) - e)`: the prior draw
                # `f` at the rows and at the data, `e` the data's noise, and
                # `w` the weights that give the posterior mean from the data.
                # With a trend `w` is the universal kriging predictor, linear
                # and unbiased for the trend, so the correction leaves the
                # error of that predictor, which is the posterior's.
                if self.use_trend:
                    gain = gain + _tf.matmul(
                        _tf.matmul(trend_pred, self.mat_a_inv),
                        _tf.matmul(self.trend, self.cov_inv, transpose_a=True))
                n_sim = int(prior[3].shape[1])
                base = self.covariance.base_covariance \
                    if isinstance(self.covariance, _kr.Scale) else self.covariance
                variance = self.covariance.point_variance(self.x[:1])[0]
                prior_rows = _prior_at(base.transform(x_new), prior, variance)
                prior_data = _prior_at(base.transform(self.x), prior, variance)
                data_noise = _tf.ones([_tf.shape(self.x)[0]], _tf.float64)
                if self.directional_data is not None:
                    # the field's slope along each direction; a slope is read
                    # with no noise
                    point, tangent = _kr._transform_jvp(
                        base.transform, self.x_dir, self.directions)
                    prior_data = _tf.concat([prior_data, _tf.sqrt(variance) * (
                        _nearest.lattice_features_d1(
                            point, tangent, *prior[:3]) @ prior[3])], axis=0)
                    data_noise = _tf.concat([
                        data_noise,
                        _tf.zeros([self.directional_data.n_data], _tf.float64)],
                        axis=0)
                # one noise draw per datum, a function of its number
                normals = _latent.network._location_normals(
                    _tf.cast(_tf.range(_tf.shape(self.y_warped)[0])[:, None],
                             _tf.float64),
                    n_sim, [self.options.seed, 3], _NOISE_KEY)
                residual = (self.y_warped - prior_data
                            - _tf.sqrt(noise) * data_noise[:, None] * normals) \
                    / self.scale[:, None]
                draws = prior_rows + _tf.matmul(gain, residual)

                # with the noise integrated out, as `VGPNetwork` stores them
                out["simulations"], spread = _integrate_back(
                    self.warping, draws, _tf.sqrt(noise),
                    _lk._ROOTS_8, _lk._WEIGHTS_8)
                out["noise_variance"] = _tf.reduce_mean(spread, axis=1)

            #
            # def prob_fn(q):
            #     p = distribution.cdf(self.warping.forward(q))
            #     return p
            #
            # if quantiles is not None:
            #     prob = _tf.map_fn(prob_fn, quantiles)
            #     prob = _tf.transpose(prob)
            #
            #     # single point case
            #     prob = _tf.cond(
            #         _tf.less(_tf.rank(prob), 2),
            #         lambda: _tf.expand_dims(prob, 0),
            #         lambda: prob)
            #
            #     out["probabilities"] = _tf.squeeze(prob)
            #
            # def quant_fn(p):
            #     q = self.warping.backward(distribution.quantile(p))
            #     return q
            #
            # if probabilities is not None:
            #     quant = _tf.map_fn(quant_fn, probabilities)
            #     quant = _tf.transpose(quant)
            #
            #     # single point case
            #     quant = _tf.cond(
            #         _tf.less(_tf.rank(quant), 2),
            #         lambda: _tf.expand_dims(quant, 0),
            #         lambda: quant)
            #
            #     out["quantiles"] = _tf.squeeze(quant)

            return out

    def predict(self, newdata, n_sim=50):
        """
        Makes a prediction on the specified coordinates.

        The mean and variance are the posterior's, in latent (warped)
        units, the variance with the noise. `prediction` is the expectation
        `E[g(z)]` of the warping's back-map `g` over `z` normal with that
        mean and variance, by 64-node Gauss-Hermite quadrature; it is
        written whatever `n_sim` is. The realizations are of the latent
        field, taken back through the warping with the noise integrated out
        as `VGPNetwork` does (`E[g(f + eps)]`, 8-node quadrature), by
        Matheron's rule: one random-feature prior draw over the whole
        domain, corrected with the weights of the exact posterior and one
        noise draw per datum. They have the posterior's covariance, and a
        realization is a function of the model's seed and the row alone,
        whatever the batches. `noise_variance` is how far a fresh
        measurement scatters about the reported value, in data units
        squared: the spread of `g(f + eps)` over the noise `eps`, averaged
        over the realizations, or over the latent field's normal law where
        there are none (`n_sim=0`).

        Cut-offs set on the variable are not used: `GP` stores no
        proportions.

        Parameters
        ----------
        newdata :
            A reference to a spatial points object of compatible dimension.
            The object's variables will be updated.
        n_sim : int
            The number of realizations to store.

        Raises
        ------
        ValueError
            For realizations under a covariance that is not a `Covariance`,
            alone or under `Scale`, of a kernel with random features
            (`Exponential`, `Matern32`, `Matern52`, `Gaussian`,
            `RationalQuadratic`). The mean and variance still work.
        """
        if self.data.n_dim != newdata.n_dim:
            raise ValueError("dimension of newdata is incompatible with model")

        prior = None
        if n_sim > 0:
            base = self.covariance.base_covariance \
                if isinstance(self.covariance, _kr.Scale) else self.covariance
            if not isinstance(base, _kr.Covariance):
                raise ValueError(
                    "realizations need a Covariance, alone or under Scale, "
                    "of a kernel with random features: ask for n_sim=0; got "
                    "%s" % type(base).__name__)
            mixture = _kernel_mixture(base.kernel)
            dim = int(base.transform(
                _tf.constant(self.data.coordinates[:1], _tf.float64)).shape[1])
            prior = _prior_draw(mixture, dim, int(n_sim), self.options.seed)

        if self.variable not in newdata.variables.keys():
            self.data.variables[self.variable].copy_to(newdata)

        # prediction in batches
        newdata.variables[self.variable].allocate_simulations(n_sim)
        batch_id = self.options.batch_index(newdata.n_data,
                                            self.options.prediction_batch_size)
        n_batches = len(batch_id)

        for i, batch in enumerate(batch_id):
            if self.options.verbose:
                print("\rProcessing batch %s of %s       "
                      % (str(i + 1), str(n_batches)), end="")

            output = self.predict_raw(
                _tf.constant(newdata.coordinates[batch], _tf.float64),
                jitter=self.options.jitter, prior=prior)

            newdata.variables[self.variable].update(batch, **output)

        if self.options.verbose:
            print("\n")

    def train(self, max_iter=1000):
        """
        Model training.

        The standard GP does not support batches of data, allways using the full data instead. This is feasible for
        up to a few thousand data points.

        Parameters
        ----------
        max_iter : int
            The number of iterations to train.
        """

        model_variables = [pr.variable for pr in self._all_parameters
                           if not pr.fixed]

        def loss():
            return - self.log_likelihood(self.options.jitter)

        for i in range(max_iter):
            # self.optimizer.minimize(loss, model_variables)
            _tftools.training_step(self.optimizer, loss, model_variables)

            for pr in self._all_parameters:
                pr.refresh()

            current_log_lik = self._pre_computations["log_likelihood"].numpy()
            self.training_log.append(current_log_lik)

            if self.options.verbose:
                print("\rIteration %s | Log-likelihood: %s" %
                      (str(i + 1), str(current_log_lik)), end="")

        if self.options.verbose:
            print("\n")


class _DataKinds:
    """
    The data of a nearest-data model that are not plain values, in the
    model's own units: directional data (slopes of the field), or data that
    average the field over a support. A model holds one, beside its data
    `x` `[n, d]` (every kind in one list of `n`, the values first). It
    gathers the data of a neighbourhood in the transform's coordinates, in
    the form `latent.nearest` takes them (`Slopes`, `Supports`).

    Parameters
    ----------
    n
        The number of data.
    noisy
        `[n]`, 1 for the data that carry the model's noise and 0 for those
        that are read without it (a slope).
    tangent
        `[n, d]`, each datum's direction, zero for a value; or None.
    offsets, extents, weights
        `[n, m, d]`, `[n, m]` and `[n, m]`, the support of each datum as
        `PointData.get_batched_support` gives it; or None.
    """
    def __init__(self, noisy, tangent=None, offsets=None, extents=None,
                 weights=None):
        self.noisy = _tf.constant(noisy, _tf.float64)
        self.slopes = tangent is not None
        if self.slopes:
            self.tangent = _tf.constant(tangent, _tf.float64)
        else:
            self.offsets = _tf.constant(offsets, _tf.float64)
            self.extents = _tf.constant(extents, _tf.float64)
            self.weights = _tf.constant(weights, _tf.float64)

    @staticmethod
    def _ball(transform, points, extent):
        """A ball of variance `extent` `[b]` at `points` `[b, d]`, carried
        through the transform as the diagonal of `J diag(var) J^T`, as
        `BasicInput` does (`latent.network._input_jacobian_squared`): the
        Jacobian is read off one probe point where the transform is affine."""
        if transform.linear:
            squares = _latent.network._input_jacobian_squared(
                transform, _tf.zeros([1, points.shape[1]], _tf.float64))[0]
            return extent[:, None] * _tf.reduce_sum(squares, axis=0)[None, :]
        return extent[:, None] * _tf.reduce_sum(
            _latent.network._input_jacobian_squared(transform, points),
            axis=1)

    def at(self, transform, x, index):
        """The data numbered `index` (any shape `s`) in the transform's
        coordinates: their locations `[*s, d]` and their kind, `Slopes` or
        `Supports` with a leading shape `s`."""
        lead = _tf.shape(index)
        flat = _tf.reshape(index, [-1])
        rows = _tf.gather(x, flat)
        if self.slopes:
            moved, pushed = _kr._transform_jvp(
                transform, rows, _tf.gather(self.tangent, flat))
            width = moved.shape[1]
            shape = _tf.concat([lead, [width]], axis=0)
            return _tf.reshape(moved, shape), _nearest.Slopes(
                _tf.reshape(pushed, shape),
                _tf.reshape(_tf.gather(1.0 - self.noisy, flat), lead))
        offsets = _tf.gather(self.offsets, flat)
        count = int(offsets.shape[1])
        points = _tf.reshape(rows[:, None, :] + offsets,
                             [-1, int(rows.shape[1])])
        moved = transform(points)
        width = moved.shape[1]
        ball = self._ball(transform, points, _tf.reshape(
            _tf.gather(self.extents, flat), [-1]))
        shape = _tf.concat([lead, [count, width]], axis=0)
        return _tf.reshape(transform(rows), _tf.concat([lead, [width]], 0)), \
            _nearest.Supports(
                _tf.reshape(moved, shape), _tf.reshape(ball, shape),
                _tf.reshape(_tf.gather(self.weights, flat),
                            _tf.concat([lead, [count]], axis=0)))


class _NearestConditioning:
    """
    What a model of nearest-data conditioning does once it holds its data:
    the training likelihood, `train` and `predict` (tiles, blocks, search
    ellipsoid, realizations), written once for `NearestGP` and `SiteVGP`.

    A class that mixes it in sets `data`, `variable`, `n_near`, `warping`,
    `options`, `optimizer`, `training_log`, `_x` and `_y` (the data with a
    value, `[n, d]` and `[n, 1]`), `_n_data` and `_kernel`; has a callable
    `_transform` from coordinates to ranges; calls `_check_neighbours`
    before and `_build_neighbourhoods` after those are set; and defines
    `_noise`, `_field_variance` and, where it differs from `n_near`,
    `_predict_neighbours`.
    """
    # kernels that are a function of the distance alone, which is what a
    # neighbourhood measures
    _KERNELS = (_kr.Gaussian, _kr.Spherical, _kr.Exponential, _kr.Cubic,
                _kr.Matern32, _kr.Matern52, _kr.RationalQuadratic)
    # doubles in the largest array a block of prediction rows makes
    _BLOCK = 1 << 22
    # a tile of a regular grid: its side in ranges of the transformed
    # coordinates, its neighbourhood as a multiple of a row's, and its
    # half-diagonal as a share of the distance to a row's `n_near`-th
    # nearest datum (measured in `docs/subset-conditioning.md`)
    _TILE_SIDE = 0.5
    _TILE_NEIGHBOURS = 2
    _TILE_REACH = 0.6
    # the data that are slopes or supports (`_DataKinds`), where a model has
    # them; and what `predict` makes of them once a call (`_prediction_kinds`)
    _kinds = None
    _data_kinds = None

    @staticmethod
    def _check_neighbours(n_near, search):
        """Refuses a neighbourhood size or a search that cannot be used."""
        if int(n_near) != n_near or n_near < 1:
            raise ValueError("n_near must be an integer of at least 1, got "
                             "%r" % (n_near,))
        if search is not None:
            if not isinstance(search, _neighbours.SearchEllipsoid):
                raise ValueError("search must be a SearchEllipsoid or None, "
                                 "got %s" % type(search).__name__)
            if search.min_data > n_near:
                raise ValueError("the search wants at least %d data in a "
                                 "neighbourhood, which holds %d at most"
                                 % (search.min_data, n_near))

    def _build_neighbourhoods(self, search):
        """Takes the search and builds the table of training
        neighbourhoods."""
        # the search's metric is the ellipsoid's, not the kernel's: its k-d
        # tree is of the data in the ellipsoid's units (and this is where a
        # search that does not fit the data's dimension is refused)
        self.search = search
        if search is not None:
            self._search_tree = _spatial.cKDTree(
                search.unit_coordinates(self._x.numpy()))
        # the training neighbourhoods are a table of fixed shape that a
        # compiled likelihood reads through a variable, so that rebuilding
        # it (`_refresh_neighbourhoods`) needs no retracing
        self._earlier = _tf.Variable(
            _tf.zeros([self._n_data, min(self.n_near, self._n_data - 1)],
                      _tf.int64), trainable=False)
        # the transformed coordinates the table was built in
        self._built = None
        self._refresh_neighbourhoods()

    def _noise(self):
        """The noise variance of every datum, a scalar, latent units
        squared."""
        raise NotImplementedError

    def _field_variance(self):
        """The field's variance, a scalar, latent units squared."""
        raise NotImplementedError

    def _predict_neighbours(self):
        """The neighbourhood size `predict` takes where it is not given
        one."""
        return self.n_near

    def _realization_mixture(self):
        """What `_prior_draw` needs of the kernel, or an error where it has
        no random features."""
        return _kernel_mixture(self._kernel)

    def _prior_draw(self, mixture, dim, n_sim):
        """The prior draw of a prediction's realizations."""
        return _prior_draw(mixture, dim, n_sim, self.options.seed)

    def _declare_outputs(self, newdata, n_sim):
        """Gives `newdata` the variable `predict` writes, with room for
        `n_sim` realizations."""
        if self.variable not in newdata.variables.keys():
            self.data.variables[self.variable].copy_to(newdata)
        newdata.variables[self.variable].allocate_simulations(n_sim)

    def _store_outputs(self, newdata, rows, output):
        """Writes a block's answers `output` at the `rows` of `newdata`."""
        newdata.variables[self.variable].update(rows, **output)

    def _noise_at(self, index, noise):
        """The noise variance of the data numbered `index`: `noise` for all
        of them, and none for a slope."""
        if self._kinds is None:
            return _tf.fill(_tf.shape(index), noise)
        return noise * _tf.gather(self._kinds.noisy, index)

    def _near_kinds(self, safe):
        """The kinds of the data of each neighbourhood `safe` `[tiles, n]`,
        as `predict` holds them, or None where they are plain values."""
        if self._data_kinds is None:
            return None
        return type(self._data_kinds)(
            *[_tf.gather(field, safe) for field in self._data_kinds])

    def _prior_items(self, x_data, used, prior, variance):
        """The prior draw `[len(used), s]` at the data numbered `used`:
        the field's value at a plain datum, its slope at a slope and its
        average over the support's points at a support (the cosine-sine
        features of a ball scaled by the ball's decay,
        `latent.nearest.lattice_features_support`), by the same random
        features as the rows'."""
        if self._data_kinds is None:
            return _prior_at(_tf.constant(x_data[used]), prior, variance)
        if isinstance(self._data_kinds, _nearest.Slopes):
            x = _tf.constant(x_data[used])
            flag = _tf.gather(self._data_kinds.flag, used)[:, None]
            slope = _tf.sqrt(variance) * (_nearest.lattice_features_d1(
                x, _tf.gather(self._data_kinds.tangent, used), *prior[:3])
                @ prior[3])
            return (1.0 - flag) * _prior_at(x, prior, variance) \
                + flag * slope
        points, ball, weights = (_tf.gather(field, used)
                                 for field in self._data_kinds)
        # a chunk of data at a time: each makes a feature per frequency and
        # support point
        chunk = max(1, 4096 // int(points.shape[1]))
        return _tf.sqrt(variance) * _tf.concat([
            _nearest.lattice_features_support(
                points[i:i + chunk], ball[i:i + chunk], weights[i:i + chunk],
                *prior[:3]) @ prior[3]
            for i in range(0, int(points.shape[0]), chunk)], axis=0)

    def _refresh_neighbourhoods(self):
        """Order the data and find each one's earlier neighbours in the
        transform's current coordinates, unless the table already stands for
        them. A change of scale moves no neighbour and no step of the
        max-min ordering, so the table is kept when the coordinates are the
        ones it was built in times a constant."""
        x_now = self._transform(self._x).numpy()
        if self._built is not None:
            with _np.errstate(all="ignore"):
                scale = _np.sum(x_now * self._built) \
                    / _np.sum(self._built ** 2)
                if _np.abs(x_now - scale * self._built).max() \
                        <= 1e-9 * _np.abs(x_now).max():
                    return
        order = _neighbours.coarse_to_fine(x_now, seed=self.options.seed)
        # with a search the ellipsoid is in the data's own coordinates
        self._earlier.assign(_neighbours.earlier_nearest(
            x_now if self.search is None else self._x.numpy(), order,
            int(self._earlier.shape[1]), self.search))
        self._built = x_now

    @_tf.function
    def _log_likelihood(self, rows, jitter):
        """Sum over the data `rows` of `log p(y_i | y_G(i))` plus the
        warping's log-derivative, times the number of data over the rows."""
        self.warping.refresh()
        earlier = _tf.gather(self._earlier, rows)
        present = earlier < self._n_data
        safe = _tf.where(present, earlier, 0)
        width = int(self._earlier.shape[1])

        y_warped, log_derivative = self.warping.forward(self._y)
        y_warped = y_warped[:, 0]
        if self._kinds is None:
            x_near = _tf.reshape(
                self._transform(_tf.reshape(_tf.gather(self._x, safe),
                                            [-1, self._x.shape[1]])),
                [_tf.size(rows), width, -1])
            x_rows = self._transform(_tf.gather(self._x, rows))
            kinds_near = kinds_rows = None
        else:
            x_near, kinds_near = self._kinds.at(self._transform, self._x,
                                                safe)
            x_rows, kinds_rows = self._kinds.at(self._transform, self._x,
                                                rows[:, None])
            x_rows = x_rows[:, 0]
        noise = self._noise()
        variance = self._field_variance()

        terms = _nearest.conditional_log_density(
            self._kernel, x_near, _tf.gather(y_warped, safe),
            self._noise_at(safe, noise), present, x_rows,
            _tf.gather(y_warped, rows), self._noise_at(rows, noise),
            variance, jitter, kinds_near, kinds_rows)
        total = _tf.reduce_sum(terms + _tf.gather(log_derivative, rows))
        return total * (self._n_data / _tf.cast(_tf.size(rows), _tf.float64))

    def log_likelihood(self, rows=None):
        """
        The nearest-neighbour log likelihood with the current parameters.
        The neighbourhoods are refreshed here, so call it eagerly, not
        inside a `tf.function`.

        Parameters
        ----------
        rows
            `(b,)` integers, the data whose terms are summed, rescaled by
            the number of data over `b`; all the data, exactly, if left
            out. The data are numbered as `data` holds them, rows with no
            value left out; directional data come after them, in their
            order.

        Returns
        -------
        tensorflow.Tensor
            A scalar. With `n_near` of at least the number of data less one
            it is the exact log likelihood of `GP`.
        """
        if rows is None:
            rows = _np.arange(self._n_data)
        self._refresh_neighbourhoods()
        return self._log_likelihood(_tf.constant(rows, _tf.int64),
                                    self.options.jitter)

    def train(self, max_iter: int = 1000, batch_size: "int | None" = None):
        """
        Model training, by the nearest-neighbour likelihood.

        Adam with the optimizer and learning rate of `GP`
        (`set_learning_rate`) on the negative log likelihood, the kernel's,
        the transform's, the warping's and the noise's parameters together.
        A call continues where the last stopped, and appends to
        `training_log`. The ordering and the neighbourhoods are found at the
        start of the call in the transform's current coordinates, and stay
        fixed through it.

        Parameters
        ----------
        max_iter
            The number of iterations to train.
        batch_size
            How many data's terms each iteration sums, a random set drawn
            without replacement and scaled by the number of data over
            `batch_size`. The draw is a function of the model's seed and
            the iteration. `None` is the full batch (see
            `docs/subset-conditioning.md` for the size it suits).
        """
        n_data = self._n_data
        if batch_size is not None and int(batch_size) < 1:
            raise ValueError("batch_size must be at least 1, got %r"
                             % (batch_size,))
        # the table of this call, in the coordinates the transform has now
        self._refresh_neighbourhoods()
        size = n_data if batch_size is None else min(int(batch_size), n_data)
        everything = _tf.range(n_data, dtype=_tf.int64)
        model_variables = [pr.variable for pr in self._all_parameters
                           if not pr.fixed]
        seen = []

        def loss():
            seen.append(self._log_likelihood(rows, self.options.jitter))
            return - seen[-1]

        for i in range(max_iter):
            if size == n_data:
                rows = everything
            else:
                rng = _np.random.Generator(_np.random.Philox(
                    [self.options.seed, len(self.training_log)]))
                rows = _tf.constant(rng.choice(n_data, size, replace=False),
                                    _tf.int64)
            _tftools.training_step(self.optimizer, loss, model_variables)

            for pr in self._all_parameters:
                pr.refresh()

            current_log_lik = float(seen[-1].numpy())
            self.training_log.append(current_log_lik)

            if self.options.verbose:
                print("\rIteration %s | Log-likelihood: %s" %
                      (str(i + 1), str(current_log_lik)), end="")

        if self.options.verbose:
            print("\n")

    def _prediction_inputs(self):
        """What `predict` reads of the model once per call: the data's
        values on the latent scale `[n]`, the noise variance and the field's
        variance (scalars). `_tile_answers` is what reads them."""
        self.warping.refresh()
        return (self.warping.forward(self._y)[0][:, 0], self._noise(),
                self._field_variance())

    def _tile_answers(self, x_data, safe, present, x_rows, n_here, n_rows,
                      n_sub, valid, n_sim, dim, y_data, noise, variance,
                      jitter, prior):
        """The fields `predict` writes for a block of tiles, as a mapping
        for `update`: the neighbourhoods `safe` and `present`
        (`[tiles, n]`), the rows `x_rows` (`[tiles, rows, d]`, in ranges),
        `valid` the rows that lie inside the grid, and `prior` the prior
        draw's weights (None without realizations)."""
        y_near = _tf.gather(y_data, safe)
        noise_near = self._noise_at(safe, noise)
        mean, var, weights = _nearest.tile_moments(
            self._kernel, _tf.constant(x_data[safe]), y_near,
            noise_near, _tf.constant(present), x_rows, variance, jitter,
            self._near_kinds(safe))
        total = var + noise
        mean_flat = _tf.reshape(mean, [-1])
        total_flat = _tf.reshape(total, [-1])

        # the prediction is E[g(z)], z ~ N(mean, field variance + noise)
        average = _integrate_back(
            self.warping, mean_flat[:, None],
            _tf.sqrt(total_flat)[:, None],
            _lk._ROOTS_64, _lk._WEIGHTS_64)[0][:, 0]
        if n_sim == 0:
            spread = _noise_variance(
                self.warping, mean_flat,
                _tf.sqrt(_tf.reshape(var, [-1])), _tf.sqrt(noise))
        else:
            draws = self._tile_realizations(
                x_data, safe, present, x_rows, n_here, n_rows, n_sim, dim,
                variance, prior, weights, y_near, noise_near)
            # with the noise integrated out, as `VGPNetwork` stores
            # them: E[g(f + eps)] over eps ~ N(0, noise)
            draws, spread = _integrate_back(
                self.warping, _tf.reshape(draws, [-1, n_sim]),
                _tf.sqrt(noise), _lk._ROOTS_8, _lk._WEIGHTS_8)
            spread = _tf.reduce_mean(spread, axis=1)

        # a location's answer is that of its sub-points, averaged
        def by_location(x):
            x = _tf.reshape(x, [n_here * n_rows // n_sub, n_sub, -1])
            return _tf.boolean_mask(x, valid.ravel())

        output = {
            "mean": _tf.reduce_mean(by_location(mean_flat), axis=1)[:, 0],
            "variance": _tf.reduce_mean(by_location(total_flat),
                                        axis=1)[:, 0],
            "average_sim": _tf.reduce_mean(by_location(average),
                                           axis=1)[:, 0],
            "noise_variance": _tf.reduce_mean(by_location(spread),
                                              axis=1)[:, 0]}
        if n_sim > 0:
            within = by_location(draws)                 # [loc, sub, s]
            output["simulations"] = _tf.reduce_mean(within, axis=1)
        if n_sub > 1:
            # a block's own spread, over the realizations; missing
            # without them, as `VGPNetwork` leaves a point's
            output["dispersion"] = _tf.reduce_mean(
                _tf.math.reduce_variance(within, axis=1), axis=1) \
                if n_sim > 0 else _tf.fill(
                    [int(_np.sum(valid))],
                    _tf.constant(_np.nan, _tf.float64))
        return output

    def _tile_realizations(self, x_data, safe, present, x_rows, n_here,
                           n_rows, n_sim, dim, variance, prior, weights,
                           y_near, noise_near, seed=None):
        """The latent realizations `[tiles, rows, n_sim]` of a block of
        tiles by Matheron's rule (`geoml.latent.nearest.tile_draws`), with
        one prior draw and one noise draw per datum, shared by every row
        that uses it. The noise draws are a function of `seed`, the
        model's if left out (the prior's is the `prior` given)."""
        seed = self.options.seed if seed is None else seed
        # the data the block's neighbourhoods use, once each
        used, back = _np.unique(safe, return_inverse=True)
        back = back.reshape(safe.shape)
        prior_used = self._prior_items(x_data, used, prior, variance)
        # one noise draw per datum, a function of its number
        normals_used = _latent.network._location_normals(
            _tf.constant(used[:, None], _tf.float64), n_sim,
            [seed, 3], _NOISE_KEY)
        return _nearest.tile_draws(
            weights, y_near, noise_near, _tf.constant(present),
            _tf.reshape(_prior_at(
                _tf.reshape(x_rows, [-1, dim]), prior, variance),
                [n_here, n_rows, n_sim]),
            _tf.gather(prior_used, back),
            _tf.gather(normals_used, back))

    def _tile_cells(self, grid, tree, k):
        """The cells per tile along each axis of a regular grid: boxes of
        `_TILE_SIDE` ranges in the transformed coordinates, measured by
        the step along each axis at the grid's middle, and no wider than
        `_TILE_REACH` of the distance to the `k`-th nearest datum (the
        median over a sample of cells), so that a tile's neighbourhood
        covers it however dense the data. With a `search` that distance is
        to the farthest datum of the row's neighbourhood, over the sampled
        rows that have one. All ones where a tile would be no larger than a
        cell."""
        size = _np.asarray(grid.grid_size)
        base = _np.minimum(size // 2, _np.maximum(size - 2, 0))
        cells = _np.vstack([base, _np.minimum(base + _np.eye(
            len(size), dtype=_np.int64), size - 1)])
        x = self._transform(_tf.constant(grid.coordinates[
            _np.ravel_multi_index(tuple(cells.T), tuple(size), order="F")],
            _tf.float64)).numpy()
        step = _np.linalg.norm(x[1:] - x[:1], axis=1)
        sample = _np.linspace(0, grid.n_data - 1,
                              min(512, grid.n_data)).astype(_np.int64)
        x_sample = self._transform(_tf.constant(
            grid.coordinates[sample], _tf.float64)).numpy()
        if self.search is None:
            near = tree.query(x_sample, k=k)[0]
            reach = _np.median(_np.reshape(near, (len(sample), -1))[:, -1])
        else:
            found = _neighbours.nearest(
                self._x.numpy(), grid.coordinates[sample], k,
                self._search_tree, self.search)
            present = found < self._n_data
            far = _np.where(present, _np.linalg.norm(
                tree.data[_np.minimum(found, self._n_data - 1)]
                - x_sample[:, None, :], axis=2), -1.0).max(axis=1)
            # no row has data: no tile is wider than a cell
            reach = _np.median(far[present.any(axis=1)]) \
                if present.any() else 0.0
        side = min(self._TILE_SIDE,
                   2.0 * self._TILE_REACH * reach / _np.sqrt(len(size)))
        with _np.errstate(divide="ignore"):
            whole = _np.minimum(_np.floor(side / step), size)
        return _np.maximum(whole, 1).astype(_np.int64)

    def predict(self, newdata, n_sim: int = 0, n_near: "int | None" = None,
                tiles: "bool | None" = None):
        """
        Makes a prediction on the specified coordinates.

        Each row conditions on its `n_near` nearest data, found with a k-d
        tree of the data in the transformed coordinates as trained, in
        blocks of rows bounded in memory. The mean and variance are those
        of `GP`: the variance is in latent (warped) units and includes the
        noise, and `prediction` is the expectation `E[g(z)]` of the warping's
        back-map `g` over `z` normal with that mean and variance, by 64-node
        Gauss-Hermite quadrature (the warped mean; `backward(mean)` for a
        linear warping; exact to about 1e-5 relative for smooth warpings,
        1e-3 for a spline); it is written when `n_sim` is zero.

        **Tiles.** On a regular grid (`Grid1D`, `Grid2D`, `Grid3D`,
        `GridND`, `RotatedGrid3D` and the block grids built on them) the
        rows are grouped into *tiles*, boxes of cells about half a range on
        a side, cut in the kernel's transformed coordinates so that an
        anisotropy is respected. A tile has one neighbourhood, twice
        `n_near` data nearest its centre, and one factorization for all its
        rows: the mean, the variance and the realizations of the rows come
        from the same Cholesky factor by matrix products. The answer
        differs from that of a neighbourhood per row by the tile's effect,
        which is small beside the neighbourhood's own error and shows as a
        slight step of the mean at the tile's edges (measured in
        `docs/subset-conditioning.md`). A tile's half-diagonal is never
        more than 0.6 of the distance to the `n_near`-th nearest datum, so
        that its neighbourhood covers it, and a tile holds at most one block
        of rows (`_BLOCK`) of distances; where that leaves a tile of one
        cell the grid is predicted row by row. Any other container, and any grid
        with `tiles=False`, has a neighbourhood per row, or per block. A
        row's answer depends on its tile alone, never on the blocks the
        call is split into.

        **Search ellipsoid.** With a `search` a row's neighbourhood is the
        data inside the ellipsoid centred on it, at most `max_per_octant`
        of them nearest it in each octant of the ellipsoid's axes, and at
        most `n_near` of all, nearest first, the distances being the
        ellipsoid's (`SearchEllipsoid`). A tile's neighbourhood is the one
        of its centre with the ellipsoid enlarged by the tile's
        half-diagonal (the farthest of its rows from the centre, in the
        ellipsoid's own units: the radius is `1 + half-diagonal`), the
        octants taken about the centre, twice `n_near` data and twice
        `max_per_octant` in each octant, as without a search. A block, with
        `tiles` off, is treated as a tile of its sub-points. So a row of a
        tile may condition on data a little outside its own ellipsoid, and
        a row may be given data or none by the tile it falls in. The tile's
        size follows from the distance to the farthest datum of a row's
        neighbourhood, over the rows that have one. A neighbourhood with
        no data (or fewer than the search's `min_data`) leaves a row at the
        prior: `latent_mean` 0, `latent_variance` the prior variance plus
        the noise, `prediction` and `noise_variance` accordingly, and each
        realization the draw of the random-feature prior, unconditioned. Such
        rows are flagged in `unconditioned` (1.0 where the row had no data,
        0.0 where it had, missing where not predicted), and one warning
        per call says how many.

        **Blocks.** A container whose locations are blocks (`Blocks1D`,
        `Blocks2D`, `Blocks3D`, `RotatedBlocks3D`, `BlockSet3D`) is read
        at each block's sub-points (its `discretization`) and the answer is
        the block's, as `VGPNetwork` writes it: `latent_mean` and
        `latent_variance` the means over the sub-points of the sub-points'
        own, `prediction` the mean over them of the back-transformed value,
        `noise_variance` the mean of their noise variances, and each
        realization the mean of the sub-points' realizations. The
        sub-points of a block share one neighbourhood (the tile's, or the
        block's own where `tiles` is off), so their realizations have the
        joint law of the field given it. `dispersion` is the variance
        among a block's sub-points of the back-transformed realization,
        averaged over the realizations, in data units squared; it needs
        them, so it is written with `n_sim` above zero, and elsewhere, as
        for a container of points, it stays missing.

        With `n_sim` above zero it also stores realizations of the latent
        field taken back through the warping with the noise integrated out,
        as `VGPNetwork` does: `E[g(f + eps)]`, `eps` normal with the noise
        variance, by 8-node Gauss-Hermite quadrature, not drawn. The latent
        field `f` is one draw of
        a random-feature prior over the whole domain, corrected on each
        row's neighbourhood by Matheron's rule with one noise draw per
        datum, shared by every row and every block. A realization is thus
        a function of the model's seed, the row and the neighbourhood alone,
        and does not depend on how the rows are split into blocks. Their
        increments between neighbouring rows follow the rule's own
        covariance for the Matern kernels (`docs/subset-conditioning.md`);
        across the edge of a tile the prior draw is continuous and the
        correction is not. The prior draw's weights are drawn once per
        call, so the same call gives the same realizations; draw `j`
        depends on `n_sim`, so changing it changes every draw. With
        `n_near` at least the number of data they are those of `GP`, draw
        for draw.

        `noise_variance` is how far a fresh measurement scatters about the
        reported value, in data units squared, as `VGPNetwork` defines it:
        the spread of `g(f + eps)` over the noise `eps`, averaged over the
        realizations, or over the latent field's normal law (mean and
        variance without the noise, 64 and 8 nodes) where there are none.

        Parameters
        ----------
        newdata
            A spatial points object of compatible dimension. The object's
            variables will be updated.
        n_sim
            The number of realizations to store; none by default.
        n_near
            The size of a row's neighbourhood, at most; the model's `n_near`
            if left out, and at most the number of data. Larger is more
            accurate and costs `O(n_near^3)` a row, or a tile.
        tiles
            Whether a regular grid is predicted in tiles; with `False` each
            row, or each block, has a neighbourhood of its own. Left out, it
            is `True` for a model without a `search` and `False` for a model
            with one: only row by row is a row's neighbourhood within its own
            ellipsoid, and its flag its own. `True` with a `search` trades
            that for speed.

        Raises
        ------
        ValueError
            For `n_near` below 1 or below the search's `min_data`, a negative
            `n_sim`, a container with a
            support set, or realizations under a kernel with no random
            features (`Spherical`, `Cubic`).

        Warns
        -----
        UserWarning
            Once per call, when the model has a `search` and some rows have
            no data inside it: they are the prior, and `unconditioned` says
            which.
        """
        if self.data.n_dim != newdata.n_dim:
            raise ValueError("dimension of newdata is incompatible with model")
        if getattr(newdata, "_support", None) is not None:
            raise ValueError("NearestGP predicts at points and at the blocks "
                             "of a grid, not on a support set with "
                             "`set_support`")
        k = self._predict_neighbours() if n_near is None else n_near
        if int(k) != k or k < 1:
            raise ValueError("n_near must be an integer of at least 1, got "
                             "%r" % (n_near,))
        if self.search is not None and self.search.min_data > k:
            raise ValueError("the search wants at least %d data in a "
                             "neighbourhood, n_near=%d holds fewer"
                             % (self.search.min_data, k))
        k = min(int(k), self._n_data)
        if int(n_sim) != n_sim or n_sim < 0:
            raise ValueError("n_sim must be an integer, 0 or more, got %r"
                             % (n_sim,))
        n_sim = int(n_sim)
        if n_sim > 0:
            mixture = self._realization_mixture()

        self._declare_outputs(newdata, n_sim)

        x_data = self._transform(self._x).numpy()
        tree = _spatial.cKDTree(x_data)
        if self._kinds is not None:
            self._data_kinds = self._kinds.at(
                self._transform, self._x,
                _tf.range(self._n_data, dtype=_tf.int64))[1]
        y_data, noise, variance = self._prediction_inputs()
        jitter = self.options.jitter
        prior = None
        if n_sim > 0:
            # the prior draw's weights, once for every row of the call
            prior = self._prior_draw(mixture, x_data.shape[1], n_sim)

        # a tile is a box of cells of a regular grid, and otherwise one
        # location, a block with its sub-points or a point alone
        dim = x_data.shape[1]
        n_sub = newdata.rows_per_location
        shape, cells, n_tile = [newdata.n_data], _np.ones(1, _np.int64), k
        if tiles is None:
            # a tile's rows share the data of the tile's enlarged ellipsoid,
            # so a search is only honoured row by row
            tiles = self.search is None
        if tiles and isinstance(newdata, _data.grids._GriddedData):
            grid_cells = self._tile_cells(newdata, tree, k)
            n_big = min(self._TILE_NEIGHBOURS * k, self._n_data)
            # the distances of one tile are held at once: halve its longest
            # side until they fit a block, however sparse the data
            while grid_cells.max() > 1 and _np.prod(grid_cells) * n_sub \
                    * n_big * dim > self._BLOCK:
                axis = _np.argmax(grid_cells)
                grid_cells[axis] = (grid_cells[axis] + 1) // 2
            if grid_cells.max() > 1:
                shape, cells, n_tile = newdata.grid_size, grid_cells, n_big
        n_rows = int(_np.prod(cells)) * n_sub

        # the largest arrays a block makes, per tile: the distances
        # [rows, n, d], the factors and the draws [n, max(n, n_sim)], the
        # rows' draws [rows, n_sim]
        per_tile = n_rows * (n_tile * dim + n_sim) \
            + n_tile * max(n_tile, n_sim)
        if self._kinds is not None and not self._kinds.slopes:
            # the neighbourhood's expected kernel, over every pair of the
            # support points of its data
            per_tile += (n_tile * int(self._kinds.weights.shape[1])) ** 2 * dim
        tiles_per_block = max(1, min(
            self._BLOCK // per_tile,
            self.options.prediction_batch_size // n_rows))
        n_tiles = _neighbours.tile_count(shape, cells)
        n_blocks = -(-n_tiles // tiles_per_block)
        n_unconditioned = 0
        for i, first in enumerate(range(0, n_tiles, tiles_per_block)):
            if self.options.verbose:
                print("\rProcessing batch %s of %s       "
                      % (str(i + 1), str(n_blocks)), end="")

            flat, valid = _neighbours.tile_units(shape, cells, first,
                                                 tiles_per_block)
            n_here = len(flat)
            rows, _ = newdata.get_batched_coordinates(flat.ravel())
            x_rows = self._transform(_tf.constant(rows, _tf.float64))
            x_rows = _tf.reshape(x_rows, [n_here, n_rows, dim])
            # a tile's neighbourhood is that of its centre: the mean of its
            # rows that lie inside the grid
            inside = _np.repeat(valid, n_sub, axis=1)[:, :, None]
            if self.search is None:
                centre = (x_rows.numpy() * inside).sum(axis=1) \
                    / inside.sum(axis=1)
                found = _neighbours.nearest(x_data, centre, n_tile, tree)
            else:
                # the search's own coordinates are the data's, and the
                # ellipsoid grows by how far the tile's rows are from its
                # centre, in the ellipsoid's units
                here = rows.reshape(n_here, n_rows, dim)
                centre = (here * inside).sum(axis=1) / inside.sum(axis=1)
                unit = self.search.unit_coordinates(rows).reshape(
                    n_here, n_rows, dim)
                half = _np.where(inside[:, :, 0], _np.linalg.norm(
                    unit - self.search.unit_coordinates(centre)[:, None],
                    axis=2), 0.0).max(axis=1)
                cap = self.search.max_per_octant
                found = _neighbours.nearest(
                    self._x.numpy(), centre, n_tile, self._search_tree,
                    self.search, 1.0 + half,
                    None if cap is None else cap * max(1, n_tile // k))
            present = found < self._n_data
            safe = _np.where(present, found, 0)
            output = self._tile_answers(
                x_data, safe, present, x_rows, n_here, n_rows, n_sub, valid,
                n_sim, dim, y_data, noise, variance, jitter, prior)
            if self.search is not None:
                # a tile with no data leaves every one of its locations at
                # the prior
                empty = _np.broadcast_to(~present.any(axis=1)[:, None],
                                         valid.shape)[valid]
                n_unconditioned += int(empty.sum())
                output["unconditioned"] = _tf.constant(empty, _tf.float64)
            else:
                # a flag left by an earlier prediction with a search is stale
                output["unconditioned"] = _tf.fill(
                    [int(_np.sum(valid))],
                    _tf.constant(_np.nan, _tf.float64))
            self._store_outputs(newdata, flat[valid], output)

        if self.options.verbose:
            print("\n")
        if n_unconditioned:
            warnings.warn(
                "%d of %d rows have no data inside the search ellipsoid "
                "(or fewer than its min_data): their prediction is the "
                "prior, their realizations are unconditioned draws of it, "
                "and `unconditioned` is 1 there"
                % (n_unconditioned, newdata.n_data), stacklevel=2)


class NearestGP(_NearestConditioning, _GPModel):
    """
    Gaussian process conditioned on the nearest data.

    One continuous variable, a Gaussian likelihood and no inducing points:
    each prediction row conditions on the `n_near` data nearest it, its
    *neighbourhood*, which is simple kriging in a moving neighbourhood.
    The kernel, the noise and the warping are trained on the
    nearest-neighbour (Vecchia 1988) likelihood, each datum given its
    `n_near` nearest earlier data in a coarse-to-fine *ordering*. Design
    record: `docs/subset-conditioning.md`.

    The latent model is the one of `GP`: `warping.forward(V)` is a noisy
    observation of a field with zero mean and the covariance given, with
    one noise variance for every datum.

    Parameters
    ----------
    data
        A `PointData` object from the `data` module. Rows with no value of
        `variable` are left out.
    variable
        The name of the variable to be modelled. Must be continuous.
    covariance
        A `kernels.Covariance`, alone or under `kernels.Scale`, whose
        kernel depends on the distance alone: `Exponential`, `Matern32`,
        `Matern52`, `Gaussian`, `RationalQuadratic`, `Spherical` or
        `Cubic`. A neighbourhood is the nearest data in the coordinates the
        covariance's transform gives. The training neighbourhoods are found
        again at the start of each call of `train` (and by
        `log_likelihood`) in the coordinates the transform has then, when
        it has changed them by more than a scale; `predict` uses the
        transform as trained.
    warping
        An object from the `warping` module; `ZScore` if left out.
    n_near
        The size of a neighbourhood, for training and, unless `predict` is
        given another, for prediction. 32 to 64 serve both (see
        `docs/subset-conditioning.md`). With `n_near` at least the number of
        data everything is exact and the cost is that of `GP`.
    options
        Additional configurations; only `verbose`, `jitter`,
        `prediction_batch_size` and `seed` are read.
    interpolation
        If `True`, the noise is fixed at a small value (1e-6, latent
        units squared) and not trained, as in `GP`: the prediction honours
        the data.
    search
        A `geoml.data.neighbours.SearchEllipsoid` that limits a
        neighbourhood to the data inside an ellipsoid centred on the row,
        at most a given number in each octant of the ellipsoid's axes, and
        at most `n_near` in all. It is the model's, used by `train` and by
        every `predict`, and saved with it; `predict` cannot replace it.
        `None`, the default, is the `n_near` nearest data. A neighbourhood
        then holds fewer than `n_near` data, or none: see `predict`.
    directional_data
        A `DirectionalData` whose `variable` holds the slope of the field
        along each datum's direction, as in `GP`. Its data join the values
        in one list, and a neighbourhood is the `n_near` nearest of both
        kinds together; a slope has no noise. The values are read in the
        field's own units, as `GP` reads them with directional data, so
        `warping` must be `Identity` or left out (then `Identity`), and the
        kernel one whose field has a derivative (not `Exponential` or
        `Spherical`). Not together with data that have a support.

    Attributes
    ----------
    training_log : list of float
        The nearest-neighbour log likelihood at each training step. With
        `batch_size` it is the minibatch estimate of it.

    Raises
    ------
    ValueError
        At construction, for `n_near` below 1, fewer than two data with a
        value, a covariance or kernel that is not supported, a `search`
        that does not fit the data's dimension, or one whose `min_data` is
        more than `n_near`; for directional data with a warping, a kernel
        with no derivative, or data that have a support too; and for data
        with a support under a kernel the expected kernel does not take
        (`Spherical`, `Cubic`).

    Notes
    -----
    Cost: a step of `train` is `O(N n_near^3)` for all the data, and a
    prediction row `O(n_near^3)` plus `O(log N)` to find its neighbourhood,
    whatever the number of data; on a regular grid the rows of a tile share
    one neighbourhood and factorization (`predict`). Memory is
    `O(N n_near)` for the neighbourhoods of the training data. With a
    `search` a row's neighbourhood costs `O(2^d max_per_octant log N)` while
    every octant holds that many data inside the ellipsoid, and `O(c)` for
    the `c` data inside it where one holds fewer (`SearchEllipsoid`).

    The **Gaussian kernel is not served**: its smoothness makes a
    neighbourhood a poor stand-in for all the data, and more neighbours
    help little: it wants a global set of inducing points. Prefer the Matern
    kernels or the exponential. The rational quadratic is untested.

    The data are read when the model is built. Realizations need random
    features, which `Spherical` and `Cubic` do not have: `predict` refuses
    them with `n_sim` above zero, and the mean and variance still work.

    **Support.** A `PointData` with a support (`set_support`) is read as
    its rows are: each datum is the average of the field over its support
    points, each a ball of its own variance, and the covariance of two data,
    and of a datum with a place, is the weighted sum of the expected kernel
    over the points (`BasicGP`'s own reading of a support,
    `docs/support.md`). The noise is the one of every datum, the
    measurement error and the nugget together as in a model with no nugget
    declared; the neighbourhoods are found at the data's reference
    locations. Predictions are of the field at points (and at a grid's
    blocks, by their sub-points): a container with a support of its own is
    refused by `predict`. Realizations are at the same support, averaged
    over the support's points in the prior draw. The covariance of a
    neighbourhood costs memory as (`n_near` times the support points)
    squared per row, so give `train(batch_size=)` when data have a support.

    References
    ----------
    Vecchia, A. V. (1988). Estimation and model identification for
    continuous spatial processes. *Journal of the Royal Statistical
    Society B* 50(2), 297-312.

    Guinness, J. (2018). Permutation and grouping methods for sharpening
    Gaussian process approximations. *Technometrics* 60(4), 415-429.

    Wilson, J. T., Borovitskiy, V., Terenin, A., Mostowsky, P. and
    Deisenroth, M. P. (2021). Pathwise conditioning of Gaussian processes.
    *Journal of Machine Learning Research* 22(105), 1-47.
    """

    def __init__(self, data: _data.PointData, variable: str,
                 covariance: _kr.Covariance,
                 warping: "_warp._Warping | None" = None,
                 n_near: int = 32, options: "GPOptions | None" = None,
                 interpolation: bool = False,
                 search: "_neighbours.SearchEllipsoid | None" = None,
                 directional_data: "_data.DirectionalData | None" = None):
        self._check_neighbours(n_near, search)
        base = covariance.base_covariance \
            if isinstance(covariance, _kr.Scale) else covariance
        if not isinstance(base, _kr.Covariance) \
                or not isinstance(base.kernel, self._KERNELS):
            raise ValueError(
                "NearestGP takes a Covariance, alone or under Scale, of one "
                "of %s; got %s" % (
                    ", ".join(k.__name__ for k in self._KERNELS),
                    covariance.pretty_print().splitlines()[0]))
        if variable not in data.variables:
            raise ValueError("%r is not a variable of the data" % variable)
        measured = data.variables[variable].measurements.values.to_numpy()
        keep = ~_np.isnan(measured)
        if keep.sum() < 2:
            raise ValueError("NearestGP needs at least 2 data with a value "
                             "of %r, got %d" % (variable, keep.sum()))
        support = data.get_batched_support(_np.flatnonzero(keep))
        if directional_data is not None:
            if not isinstance(directional_data, _data.DirectionalData):
                raise ValueError(
                    "directional_data must be a DirectionalData, got %s"
                    % type(directional_data).__name__)
            if support is not None:
                raise ValueError(
                    "NearestGP does not read data with a support and "
                    "directional data together: give one or the other")
            if directional_data.n_dim != data.n_dim \
                    or variable not in directional_data.variables:
                raise ValueError(
                    "the directional data must have the data's %d "
                    "coordinates and a variable %r" % (data.n_dim, variable))
            if isinstance(base.kernel, (_kr.Exponential, _kr.Spherical)):
                raise ValueError(
                    "directional data need a field with a derivative, which "
                    "%s has not: use Matern32, Matern52, Gaussian, "
                    "RationalQuadratic or Cubic" % type(base.kernel).__name__)
            if warping is None:
                warping = _warp.Identity(1)
            elif not isinstance(warping, _warp.Identity):
                raise ValueError(
                    "directional data are read in the field's own units, as "
                    "in `GP`: the warping must be Identity or left out, got "
                    "%s" % type(warping).__name__)
            slopes = directional_data.variables[variable] \
                .measurements.values.to_numpy()
            if _np.isnan(slopes).any():
                raise ValueError("the directional data have rows with no "
                                 "value of %r" % variable)
        if support is not None \
                and not _latent.network._expected_kernel_supported(
                    base.kernel):
            raise ValueError(
                "data with a support need a kernel the expected kernel "
                "takes: Gaussian, Exponential, Matern32, Matern52 or "
                "RationalQuadratic, not %s" % type(base.kernel).__name__)

        super().__init__(options)

        self.data = data
        self.variable = variable
        self.n_near = int(n_near)
        self.covariance = self._register(covariance)
        self.covariance.set_limits(data)
        if warping is None:
            warping = _warp.ZScore(1)
        self.warping = self._register(warping)
        self.warping.initialize(measured[keep, None])
        self._add_parameter("noise", _gpr.PositiveParameter(0.1, 1e-6, 10))
        if interpolation:
            self.parameters["noise"].set_value(1e-6)
            self.parameters["noise"].fix()

        self.training_log = []
        self.optimizer = _tf.keras.optimizers.Adam(
            _tf.keras.optimizers.schedules.ExponentialDecay(1e-2, 1, 0.999),
            amsgrad=True
        )

        self._kernel = base.kernel
        self._transform = base.transform
        self._n_data = int(keep.sum())
        x, y = data.coordinates[keep, :], measured[keep, None]
        if directional_data is not None:
            # one list of data, the values first: a neighbourhood is the
            # nearest of both kinds
            n_values = self._n_data
            self._n_data += directional_data.n_data
            x = _np.concatenate([x, _np.asarray(directional_data.coordinates)])
            y = _np.concatenate([y, slopes[:, None]])
            self._kinds = _DataKinds(
                _np.r_[_np.ones(n_values), _np.zeros(directional_data.n_data)],
                tangent=_np.concatenate([
                    _np.zeros([n_values, x.shape[1]]),
                    _np.asarray(directional_data.directions)]))
        elif support is not None:
            self._kinds = _DataKinds(
                _np.ones(self._n_data), offsets=support[0], weights=support[1],
                extents=support[2])
        self._x = _tf.constant(x, _tf.float64)
        self._y = _tf.constant(y, _tf.float64)
        self._build_neighbourhoods(search)

    def __repr__(self):
        s = "Nearest-data Gaussian process model\n\n"
        s += "Variable: " + self.variable + "\n"
        s += "Neighbourhood: %d data\n" % self.n_near
        if self.search is not None:
            s += "Search: %r\n" % (self.search,)
        s += "\n"
        s += "Kernel:\n"
        s += str(self.covariance)
        s += "\nWarping:\n"
        s += str(self.warping)
        return s

    def set_learning_rate(self, rate):
        self.optimizer = _tf.keras.optimizers.Adam(
            _tf.keras.optimizers.schedules.ExponentialDecay(rate, 1, 0.999),
            amsgrad=True
        )

    def _noise(self):
        return self.parameters["noise"].get_value()

    def _field_variance(self):
        return self.covariance.point_variance(self._x[:1])[0]


@_dataclasses.dataclass
class _SemState:
    """What a call of `VGPNetwork.train_sem` leaves for the next: the
    arguments that shape the chains, the likelihoods completed with a chain
    state per copy, the cycles taken, the parameters of the last cycles
    when they are averaged, and the last cycle's own while the average is
    in place."""
    key: tuple
    targets: list
    cycle: int = 0
    kept: list = _dataclasses.field(default_factory=list)
    last: "list | None" = None


class VGPNetwork(_GPModel):
    """Variational Gaussian process network.

    A generalization of the standard Gaussian process: variables of any kind
    (continuous, categorical, compositional, directional) are modelled
    through a network of latent Gaussian processes, fitted by maximizing the
    evidence lower bound on inducing points.

    Parameters
    ----------
    data
        The training data, a container from the :mod:`geoml.data` module.
    variables
        The name of a variable in `data` to model, a list of names, or a
        mapping from each name to its likelihood -- in which case
        `likelihoods` is left out.
    likelihoods
        A likelihood from :mod:`geoml.likelihood`, or a list of one per
        variable, in the same order as `variables`.
    latent_network
        The tree's leaves, from :mod:`geoml.latent`: a list of nodes, one
        per likelihood and in the same order, each sized as its likelihood;
        or a single node serving every likelihood, sized as their sizes
        summed and split among them in order. Several leaves may share
        parents, or sit on separate trees with roots of their own.
    directional_data
        Structural measurements, whose variable is taken as the gradient of
        the modelled field.
    options
        Training and prediction settings.

    Attributes
    ----------
    leaves : list
        The tree's output nodes, one per likelihood or one for all.
    latent_network
        The single leaf, where there is one. A model with several leaves
        raises here and points at `leaves`.
    training_log : list of float
        The evidence lower bound at each iteration of the last training run.

    Examples
    --------
    >>> import geoml
    >>> geoml.set_seed(1234)
    >>> walker, grid = geoml.datasets.walker()
    >>> inducing = geoml.data.inducing.from_kmeans(walker, 100, seed=0)
    >>> gp = geoml.latent.BasicGP(
    ...     geoml.latent.BasicInput(inducing), size=1)
    >>> model = geoml.models.VGPNetwork(
    ...     walker, "V", geoml.likelihood.Gaussian(), gp)
    >>> model.train_full(max_iter=100)
    >>> model.predict(grid, n_sim=20)
    """

    def __init__(self, data: "_data.PointData",
                 variables: "str | Sequence[str] | dict",
                 likelihoods: "_lk._Likelihood | Sequence[_lk._Likelihood] | None" = None,
                 latent_network: "_latent.network._LatentVariable | Sequence[_latent.network._LatentVariable] | None" = None,
                 directional_data: "_data.DirectionalData | None" = None,
                 options: "GPOptions | None" = None):
        super().__init__(options=options)

        self.data = data
        # whether the warpings' tails were looked at before training
        self._tails_checked = False

        # `variables={"Rock": lik, ...}` names each likelihood beside its
        # variable, which is the spelling that cannot get the order wrong
        if isinstance(variables, dict):
            if likelihoods is not None:
                raise ValueError(
                    "the likelihoods were given twice: once beside each "
                    "variable and once as `likelihoods`; give one or the "
                    "other")
            names, likelihoods = list(variables.keys()), list(variables.values())
        else:
            names = [variables] if isinstance(variables, str) \
                else list(variables)
            if likelihoods is None:
                raise ValueError(
                    "no likelihoods: pass one per variable, or name each "
                    "beside its variable as `variables={name: likelihood}`")
            if isinstance(likelihoods, _lk._Likelihood):
                likelihoods = [likelihoods]
            likelihoods = list(likelihoods)
        self.variables: list[str] = names
        self.likelihoods: "list[_lk._Likelihood]" = likelihoods
        if len(self.likelihoods) != len(self.variables):
            raise ValueError(
                "%d variable(s) but %d likelihood(s); each variable takes "
                "exactly one" % (len(self.variables), len(self.likelihoods)))
        self.lik_sizes = [lik.size for lik in self.likelihoods]

        # The tree's leaves, and which likelihoods each one serves. A list
        # is one leaf per likelihood; a single node serves them all and is
        # split among them by size, which is the shape every model had before
        # a list was accepted. Nothing in between: a leaf serving some of
        # the likelihoods but not others would need the join this replaces.
        if latent_network is None:
            raise ValueError("no latent network: pass the tree's leaves")
        self.leaves: "list[_latent.network._LatentVariable]"
        if isinstance(latent_network, (list, tuple)):
            self.leaves = list(latent_network)
            if len(self.leaves) != len(self.likelihoods):
                raise ValueError(
                    "%d leaves for %d likelihood(s); a list of leaves takes "
                    "one per likelihood, in the same order, or pass a single "
                    "node to serve them all"
                    % (len(self.leaves), len(self.likelihoods)))
            self._leaf_groups = [[i] for i in range(len(self.likelihoods))]
        else:
            self.leaves = [_cast(_latent.network._LatentVariable,
                                 latent_network)]
            self._leaf_groups = [list(range(len(self.likelihoods)))]
        for leaf, group in zip(self.leaves, self._leaf_groups):
            self._register(leaf)
            wanted = sum(self.lik_sizes[i] for i in group)
            if leaf.size != wanted:
                raise ValueError(
                    "leaf %s has size %d where its likelihood%s need%s %d"
                    % (leaf.name, leaf.size,
                       "s" if len(group) > 1 else "",
                       "" if len(group) > 1 else "s", wanted))
        self._settle_names()
        # The likelihoods are registered AFTER the tree. A save file stores
        # the parameters by position in `all_parameters`, which is
        # registration order, so this order is part of the format: every
        # model saved since the first release put the tree's parameters
        # first, and registering the likelihoods before the leaves (as the
        # leaves refactor briefly did) made every older save refuse to open.
        for likelihood in self.likelihoods:
            self._register(likelihood)
        # A leaf that is not Gaussian -- a mixture, a product, an
        # exponential -- has a mean and variance the training quadrature
        # would read as a Gaussian's, blurring what makes it not one; its
        # likelihoods train on its realizations instead, where they can.
        self._latent_gaussian = [True] * len(self.likelihoods)
        for leaf, group in zip(self.leaves, self._leaf_groups):
            if getattr(leaf, "gaussian", True):
                continue
            for i in group:
                self._latent_gaussian[i] = False
                if not self.likelihoods[i]._MONTE_CARLO:
                    warnings.warn(
                        "leaf %s is not Gaussian, but %s can only train on "
                        "its mean and variance; it will be trained as if "
                        "it were Gaussian"
                        % (leaf.name, type(self.likelihoods[i]).__name__),
                        stacklevel=2)
        # the cached refresh trace lives on the model, there being no single
        # node to hang it on once there are several leaves
        self._refresh_graph = None
        if getattr(self.options, "propagation", "marginal") == "joint":
            self._check_expected_kernel()
        if self._expert_weights() == "coverage":
            self._check_fixed_weights(self._setting())
        if self._full_variance():
            self._warn_explained_only()

        self.var_lengths = [data.variables[v].length for v in self.variables]

        self._check_support(data)
        self.y, self.has_value, self.censoring, self._per_column = \
            self._stacked_measurements(data)
        # a variable rather than a number: the traced bound scales a batch
        # by it, and `_set_data` changes it in place so the trace stays valid
        self.total_data = _tf.Variable(
            float(_np.sum(self.has_value)), dtype=_tf.float64, trainable=False)
        # the one traced training step this model reuses -- see
        # `_training_step`
        self._step = None
        # the steps taken in the current phase, which fresh training draws
        # are keyed by -- see `_training_seed`
        self._draw_count = _tf.Variable(0, dtype=_tf.int64, trainable=False)
        # what the next training call goes on with -- see `_training_phase`
        self._phase = None

        # initializing likelihoods -- declustered where the data carries
        # the column `container.decluster()` keeps, so the warpings start
        # on the field's distribution rather than the sampling's
        stored = data.metadata.get("declustering")
        stored = None if stored is None \
            else _np.asarray(stored.values, dtype=float).ravel()
        for i, v in enumerate(self.variables):
            self.likelihoods[i]._bind(data.variables[v])
            y, has_value = data.variables[v].get_measurements()
            codes = _censoring_codes(data.variables[v])
            # the complete rows; a limit is not a value, so it goes only to
            # a likelihood whose start reads it with its side
            has_value = _np.all(has_value == 1.0, axis=1)
            reads = "censoring" in _inspect.signature(
                self.likelihoods[i].initialize).parameters
            if not reads:
                has_value = has_value & ~_np.any(codes != 0, axis=1)
            extra = {"censoring": codes[has_value]} \
                if reads and _np.any(codes[has_value] != 0) else {}
            y = y[has_value, :]
            try:
                self.likelihoods[i].initialize(
                    y, weights=None if stored is None else stored[has_value],
                    **extra)
            except _warp.DomainError as error:
                raise _warp.DomainError(
                    f"Variable {v!r}{_data_column(self.likelihoods[i], error, data.variables[v])}: {error}",
                    error.warping, error.column, error.count) from error

        # directions
        self.directional_likelihood = _lk.GradientIndicator()
        # self.directional_likelihood = _lk.Gaussian()
        # self.directional_likelihood.parameters["noise"].set_value(1e-6)
        self.directional_data = directional_data
        self.total_data_dir = 0
        self.y_dir = None
        self.has_value_dir = None
        self.var_lengths_dir = None

        if directional_data is not None:
            if self.data.n_dim != directional_data.n_dim:
                raise ValueError("the directional data must have the"
                                 "same number of dimensions as the"
                                 "point data")

            self.var_lengths_dir = [1] * sum(self.var_lengths)

            y_dir, has_value_dir = [], []
            for v, s in zip(self.variables, self.var_lengths):
                if v in directional_data.variables.keys():
                    y_v, h_v = directional_data.variables[v].get_measurements()
                    y_dir.append(_np.tile(y_v, [1, s]))
                    has_value_dir.append(_np.tile(h_v, [1, s]))
                else:
                    y_dir.append(_np.zeros([directional_data.n_data, s]))
                    has_value_dir.append(_np.ones([directional_data.n_data, s]))
            y_dir = _np.concatenate(y_dir, axis=1)
            has_value_dir = _np.concatenate(has_value_dir, axis=1)

            self.y_dir = y_dir.copy()
            self.has_value_dir = has_value_dir.copy()
            self.total_data_dir = _np.sum(self.has_value_dir)

        # optimizer
        self.training_log = []
        # where each cycle of stochastic EM began in the log, and the state
        # a later call of `train_sem` goes on from
        self.sem_cycles = []
        self._sem = None
        self.optimizer = _tf.keras.optimizers.Adam(
            _tf.keras.optimizers.schedules.ExponentialDecay(1e-2, 1, 0.999),
            amsgrad=True
        )

        # intermediate tensors
        self.elbo = _tf.Variable(_tf.constant(0.0, _tf.float64))
        self.kl_div = _tf.Variable(_tf.constant(0.0, _tf.float64))

    def __repr__(self):
        s = "Variational Gaussian process model\n\n"
        s += "Variables:\n "
        for v, lik in zip(self.variables, self.likelihoods):
            s += "\t" + v + " (" + lik.__class__.__name__ + ")\n"
        s += "\nLatent layer:\n"
        if len(self.leaves) == 1:
            s += str(self.leaves[0])
        else:
            # one leaf per likelihood, each written under the variable it
            # serves; a parent two leaves share appears under both, which is
            # what the tree looks like from either leaf
            for v, leaf in zip(self.variables, self.leaves):
                s += "[%s]\n%s\n" % (v, str(leaf))
        return s

    def to_dot(self, legend=True, rankdir="BT"):
        """
        Writes the model as a Graphviz diagram: coordinates, latent network,
        warpings and output variables.

        See `geoml.viz.graphviz.to_dot`.
        """
        # imported here because that module reads the modules this one needs
        import geoml.viz.graphviz as _gv
        return _gv.to_dot(self, legend=legend, rankdir=rankdir)

    def set_learning_rate(self, rate):
        self.optimizer = _tf.keras.optimizers.Adam(
            _tf.keras.optimizers.schedules.ExponentialDecay(rate, 1, 0.999),
            amsgrad=True
        )

    @property
    def latent_network(self):
        """The tree's single leaf, where there is one.

        Every model built before a list of leaves was accepted has exactly
        one, and everything that read it keeps working. A model with several
        leaves has no single output node to hand back, and says so rather
        than returning sometimes a node and sometimes a list.
        """
        if len(self.leaves) == 1:
            return self.leaves[0]
        raise AttributeError(
            "this model has %d leaves, one per likelihood; read `leaves`"
            % len(self.leaves))

    def _settle_names(self):
        """Gives every node of the model a name of its own.

        A node left unnamed is numbered among the nodes connected to it, so
        two trees built apart both hold a `BasicGP_1`, and a GP node's
        realizations are keyed by its name: the two would draw the same
        normals. The first node sighted keeps its name and a later one with
        a generated name takes the next number free in the whole model. A
        name the user gave is kept, with a warning where it is repeated.
        """
        nodes = self._nodes()
        taken = set()
        for node in nodes:
            if not (node.name in taken
                    and getattr(node, "_generated_name", False)):
                taken.add(node.name)
        seen = set()
        for node in nodes:
            if node.name not in seen:
                seen.add(node.name)
            elif getattr(node, "_generated_name", False):
                index = 1
                while "%s_%d" % (type(node).__name__, index) in taken:
                    index += 1
                node.name = "%s_%d" % (type(node).__name__, index)
                taken.add(node.name)
                seen.add(node.name)
            else:
                warnings.warn(
                    "two nodes of this model are named %r: GP nodes of one "
                    "name draw the same realizations, so give each a name "
                    "of its own" % (node.name,), stacklevel=3)

    def _nodes(self):
        """Every node of the tree, each once, leaves included.

        The union over the leaves' ancestors: a parent shared by two leaves
        is one node, and must be refreshed, priced in the KL and reset by
        cross-validation exactly once. Order is fixed by first sighting so
        that anything zipped against it lines up from one call to the next.
        """
        seen, nodes = set(), []
        for leaf in self.leaves:
            for node in [leaf] + leaf.get_unique_parents():
                if id(node) not in seen:
                    seen.add(id(node))
                    nodes.append(node)
        return nodes

    def _propagation(self, rows=None, qmc=None):
        """The context every training and prediction call runs under: the
        model's setting (`_setting`) in force. The network is checked
        against the expected kernel's refusals each time, since the options
        can be changed on a live model."""
        value = self._setting(rows, qmc)
        if value.joint:
            self._check_expected_kernel()
        if value.expert_weights == "coverage":
            self._check_fixed_weights(value)
        return _latent.network.setting(value)

    def _expert_weights(self):
        """The expert weights in force (`GPOptions.expert_weights`): a
        model saved before 0.10.6 keeps `"variance"`, and `None` takes
        `"coverage"` wherever the network can -- not under the marginal
        rule, nor with an `UncertainInputGP` or a
        `GradientConstrainedInput` -- and `"variance"` there; the balanced
        blend has no such fallback."""
        rule = getattr(self.options, "expert_weights", "variance")
        if rule is not None:
            return rule
        network = _latent.network
        if getattr(self.options, "propagation", "marginal") == "joint" \
                and not any(isinstance(node, (
                    network.GradientConstrainedInput,
                    network.UncertainInputGP)) for node in self._nodes()):
            return "coverage"
        if getattr(self.options, "expert_blend", "moments") == "balanced":
            raise ValueError(
                "the balanced blend takes fixed weights, which this network "
                "cannot: it takes the marginal rule, an UncertainInputGP or "
                "a GradientConstrainedInput")
        return "variance"

    def _check_fixed_weights(self, value):
        """Refuses what fixed expert weights cannot weight: a location with
        no coordinates of its own to read them at (the marginal rule, a
        `GradientConstrainedInput`, `UncertainInputGP`'s nodes), and under
        the balanced blend an expert that is read as a prediction of the
        field rather than a part of it."""
        network = _latent.network
        if not value.joint:
            raise ValueError(
                "fixed expert weights (expert_weights='coverage') are read "
                "at each location's own coordinates, which the marginal "
                "rule's walk does not carry: set propagation='joint'")
        for node in self._nodes():
            name = "%s (%s)" % (node.name, type(node).__name__)
            if isinstance(node, (network.GradientConstrainedInput,
                                 network.UncertainInputGP)):
                raise ValueError(
                    "%s weights its experts at locations of its own, and "
                    "takes expert_weights='variance'" % name)
            if value.expert_blend != "balanced":
                continue
            if isinstance(node, network.GaussianInput) or (
                    isinstance(node, (network._GPNode, network.GPWalk))
                    and any(isinstance(p, (network._GPNode, network.GPWalk,
                                           network.GaussianInput))
                            for p in node.get_unique_parents())):
                raise ValueError(
                    "%s: under the balanced blend each expert is a part of "
                    "the field, and a GP node reading an uncertain input "
                    "reads each expert's own chain as a prediction of it; "
                    "take expert_blend='moments'" % name)

    def _setting(self, rows=None, qmc=None):
        """What the model's options put in force for a call
        (`network._Setting`, every cache of traced functions keyed on it):
        how the experts propagate, whether uncertainty travels with its
        covariance between locations (`GPOptions.propagation`), whether the
        moments and realizations carry the full variance, the quadrature's
        budget and precision -- the rest as the module holds it. `rows` is
        the most rows a call carries, `qmc` whether its simulations are
        drawn by quasi-Monte Carlo; None keeps what is in force."""
        current = _latent.network._current()
        return _dataclasses.replace(
            current,
            qmc=current.qmc if qmc is None else bool(qmc),
            expert_propagation=self.options.expert_propagation,
            joint=getattr(self.options, "propagation", "marginal")
            == "joint",
            full_variance=self._full_variance(),
            memory=self._quadrature_memory(),
            precision=self._quadrature_precision(),
            deep_moments=getattr(self.options, "deep_moments", "quadrature"),
            expert_weights=self._expert_weights(),
            expert_temperature=float(getattr(
                self.options, "expert_temperature", 1.0)),
            expert_blend=getattr(self.options, "expert_blend", "moments"),
            rows=current.rows if rows is None else int(rows))

    def _full_variance(self):
        """Whether the moments and realizations carry the full variance
        (`GPOptions.full_variance`; off for a model saved before 0.9.4)."""
        return bool(getattr(self.options, "full_variance", False))

    def _quadrature_precision(self):
        """The quadrature's precision (`GPOptions.quadrature_precision`):
        `None` is float32 where TensorFlow sees a GPU, whose float64 is the
        slow kind, and float64 elsewhere; a model saved before 0.9.8 takes
        float64."""
        precision = getattr(self.options, "quadrature_precision", "float64")
        if precision is None:
            precision = "float32" if _latent.network._gpu_visible()                 else "float64"
        return precision

    def _quadrature_memory(self):
        """The quadrature's memory budget, in bytes. With it, each call
        says the most rows it carries (`_propagation(rows=)`), which sizes
        the quadrature's chunks where the traced shape does not: the
        training data for `train_full`, a batch for `train_svi` and
        `train_by_expert`, a prediction batch for a prediction; a call
        nested in another keeps the outer one's (`rows=None`). The rows
        steer the chunking only, never the answer. `None` in the options
        is computed once, from the device's memory and the GP nodes that
        take the quadrature (`network._automatic_budget`)."""
        budget = getattr(self.options, "quadrature_memory", 2e9)
        if budget is None:
            budget = self.__dict__.get("_automatic_quadrature_memory")
            if budget is None:
                nodes = [n for n in self._nodes()
                         if getattr(n, "_takes_quadrature", None) is not None
                         and n._takes_quadrature()]
                budget = _latent.network._automatic_budget(
                    len(nodes) if self._full_variance() else 0)
                self._automatic_quadrature_memory = budget
        return float(budget)

    def _prediction_rows(self, one_expert=False):
        """How many rows a prediction batch carries: the options'
        `prediction_batch_size`, or fewer where a GP node reading an
        uncertain input would exceed the quadrature's memory budget at its
        smallest chunk (`BasicGP._row_bytes`), or where the GP nodes'
        arrays for the experts they compute at once -- the slots under
        `predict_by_expert` -- would exceed a share of the device's
        (`BasicGP._expert_row_bytes`, `network._expert_budget`) -- each
        model its own batch, bounded by the budget whatever its size. Measured on chapter 17's
        walked model: at 20000 rows a batch held 24 GB, four realizations
        of the reader's pathwise draw at 3-4 GB each. The batching never
        changes the answer. With `one_expert`, the rows a pass computing a
        single expert carries, as the weight sweep does."""
        rows = int(self.options.prediction_batch_size)
        with self._propagation():
            cost = max([node._row_bytes()
                        / (len(node.root.n_ip) if one_expert else 1)
                        for node in self._nodes()
                        if hasattr(node, "_row_bytes")] + [0])
            # what every GP node holds per row for the experts it computes
            # at once, read under the slots a call by expert has entered
            # (GeoScape's item 44)
            spread = sum(node._expert_row_bytes(one_expert)
                         for node in self._nodes()
                         if hasattr(node, "_expert_row_bytes"))
        if cost > 0:
            rows = max(1, min(rows, int(self._quadrature_memory() // cost)))
        if spread > 0:
            rows = max(1, min(
                rows, int(_latent.network._expert_budget() // spread)))
        return rows

    def _step_rule(self):
        """What a cached training step's trace depends on beyond its
        variables: the setting, and whether its draws are fresh."""
        return (self._setting(),
                bool(getattr(self.options, "fresh_training_draws", False)))

    def _training_seed(self):
        """The seed of one training step's draws, read inside the step.

        The options' seed, the same at every step -- or, with
        `fresh_training_draws`, that seed moved by the steps the phase has
        taken, counted on the model so that a traced step reads a new value
        every call without being traced again. Counting and reading happen
        together here, once a step.
        """
        if not getattr(self.options, "fresh_training_draws", False):
            return self.options.seed
        count = self._draw_count.read_value()
        with _tf.control_dependencies([count]):
            self._draw_count.assign_add(1)
        return self.options.seed + count

    def _warn_explained_only(self):
        """Warns, under `GPOptions(full_variance=True)`, of every GP node
        whose kernel is the spherical or the cubic, and of every
        `MultiStructureGP`: neither kernel has a random-feature form, and a
        node combining kernels of its own draws none, so its realizations
        carry only the variance its inducing points explain, never the gap
        `1 - k K^-1 kᵀ` the moments also report, and its ensemble is
        narrower than the variance the model states."""
        for node in self._nodes():
            if isinstance(node, _latent.MultiStructureGP):
                warnings.warn(
                    "%s is a MultiStructureGP, which combines its kernels "
                    "and draws no random-feature residual: its "
                    "realizations carry only the variance its inducing "
                    "points explain, not the rest of the variance the "
                    "model reports, so they are narrower than the "
                    "prediction says away from the inducing points. A "
                    "LinearCombination of BasicGP nodes with the "
                    "exponential, Matern or Gaussian kernels carries it "
                    "all." % node.name, stacklevel=3)
                continue
            kernel = getattr(node, "kernel", None)
            if type(kernel) in (_kr.Spherical, _kr.Cubic):
                warnings.warn(
                    "%s uses the %s kernel, which has no random-feature "
                    "form: its realizations carry only the variance its "
                    "inducing points explain, not the rest of the variance "
                    "the model reports, so they are narrower than the "
                    "prediction says. The exponential kernel is as rough "
                    "at the origin and its realizations carry it all."
                    % (node.name, type(kernel).__name__.lower()),
                    stacklevel=3)

    def _check_expected_kernel(self):
        """Refuses, under `GPOptions(propagation="joint")`, what the expected
        kernel cannot read: the consensus rule; a GP node on an uncertain
        input whose kernel is no scale mixture of Gaussians; `Cosine` in any
        GP node; and the nodes with no expected-kernel path where a random
        input or a GP node above would need one."""
        network = _latent.network
        if self.options.expert_propagation != "independent":
            raise ValueError(
                "the expected kernel (propagation='joint') takes each "
                "expert's own chain, which is the independent rule; set "
                "expert_propagation='independent', or propagation='marginal' "
                "for the consensus")
        random = (network._GPNode, network.GPWalk,
                  network.GradientConstrainedInput, network.GaussianInput)

        def uncertain(node):
            return any(isinstance(p, random)
                       for p in node.get_unique_parents())

        for node in self._nodes():
            name = "%s (%s)" % (node.name, type(node).__name__)
            if isinstance(node, network._GPNode):
                kernel = node.kernel
                if isinstance(kernel, _kr.Cosine):
                    raise ValueError(
                        "%s: a Cosine kernel is a covariance along one axis "
                        "only, and is refused in a network under the "
                        "expected kernel" % name)
                if isinstance(node, network.UncertainInputGP):
                    if any(isinstance(p, random[:3])
                           for p in node.get_unique_parents()) \
                            or network._feeds_gp(node):
                        raise ValueError(
                            "%s integrates over its own input's marginal; "
                            "under the expected kernel it reads an input or "
                            "a GaussianInput and no GP node reads it -- a "
                            "BasicGP takes the rest" % name)
                elif uncertain(node) \
                        and not network._expected_kernel_supported(kernel):
                    raise ValueError(
                        "%s reads an uncertain input, and its %s kernel is "
                        "no scale mixture of Gaussians, which the expected "
                        "kernel needs: take Gaussian, Exponential, Matern32, "
                        "Matern52 or RationalQuadratic"
                        % (name, type(kernel).__name__))
                elif self._full_variance() and node._READS_CHAIN \
                        and getattr(node, "_CONDITIONED_SECOND_MOMENT",
                                    False) \
                        and any(isinstance(p, (network._GPNode,
                                               network.GPWalk))
                                for p in node.get_unique_parents()):
                    # its own inducing points are uncertain
                    self._check_deep_moments(node, name)
            elif isinstance(node, network.GPWalk) and not \
                    network._expected_kernel_supported(node.field.kernel):
                # the walk reads its field where the walkers have been
                # carried, which is uncertain whatever the field's input
                raise ValueError(
                    "%s reads its field at uncertain positions, and the "
                    "field's %s kernel is no scale mixture of Gaussians, "
                    "which the expected kernel needs: take Gaussian, "
                    "Exponential, Matern32, Matern52 or RationalQuadratic"
                    % (name, type(node.field.kernel).__name__))
            elif isinstance(node, network.RadialTrend) and uncertain(node):
                raise ValueError(
                    "%s drops its input's variance, and under the expected "
                    "kernel takes a certain input only" % name)
            elif isinstance(node, network.GradientConstrainedInput) \
                    and network._feeds_gp(node):
                raise ValueError(
                    "%s is a random input whose covariance between "
                    "locations the expected kernel does not carry; a GP "
                    "node may not read it under propagation='joint'" % name)

    def _check_deep_moments(self, node, name):
        """Refuses `GPOptions.deep_moments` "hinge" and "blur" at an
        `AdditiveGP` whose inducing points are uncertain, and warns where
        "bound" falls back on the quadrature (`BasicGP._deep_form`) or
        takes a kernel of several components."""
        form = getattr(self.options, "deep_moments", "quadrature")
        if form in ("hinge", "blur") \
                and isinstance(node, _latent.network.AdditiveGP):
            raise ValueError(
                "%s averages its kernels over the dimensions, which the "
                "%r deep moments do not take: set deep_moments='bound' or "
                "'quadrature'" % (name, form))
        if form == "bound" and node._form_for(form) == "quadrature":
            warnings.warn(
                "%s has no closed form for the bound's deep moments "
                "(deep_moments='bound'), %s, and takes the quadrature"
                % (name, "its kernels being averaged"
                   if isinstance(node, _latent.network.AdditiveGP)
                   else "its %s kernel's components moving with a trained "
                        "parameter" % type(node.kernel).__name__),
                stacklevel=4)
        elif form == "bound" and type(node.kernel) is not _kr.Gaussian:
            # 36 pairs of components against the Gaussian's one: measured
            # on chapter 5's model with the Matern32 kernel, a step over 8x
            # the quadrature's on the CPU and over 75x on the GPU
            warnings.warn(
                "%s takes the bound's deep moments (deep_moments='bound') "
                "with the %s kernel, whose exact spread runs over 36 pairs "
                "of its Gaussian components at every pair of inducing "
                "points: training is many times slower than under the "
                "quadrature. The Gaussian kernel takes one pair; "
                "deep_moments='hinge' takes none"
                % (name, type(node.kernel).__name__), stacklevel=4)

    def _refresh(self, jitter):
        # a parent several leaves share is refreshed once
        with _latent.once_per_pass():
            for leaf in self.leaves:
                leaf.refresh(jitter)

    def _jitter_by_likelihood(self, per_leaf, like):
        """`_by_likelihood` for the leaves' latent jitters, `[n, size]` or
        None each: zeros shaped as `like` for a leaf with none, and None for
        every likelihood where no leaf has any -- the path a model with
        certain inputs has always taken."""
        if all(j is None for j in per_leaf):
            return [None] * len(self.likelihoods)
        return self._by_likelihood(
            [_tf.zeros_like(l) if j is None else j
             for j, l in zip(per_leaf, like)])

    def _by_likelihood(self, per_leaf, axis=1):
        """Per-likelihood tensors from per-leaf ones, in likelihood order.

        A leaf serving one likelihood hands its tensor straight over; one
        serving several is split among them by size along `axis` -- the
        split every model used to make of its single node, now made only
        where a leaf actually serves more than one.
        """
        out: "list[_Any]" = [None] * len(self.likelihoods)
        for tensor, group in zip(per_leaf, self._leaf_groups):
            if len(group) == 1:
                out[group[0]] = tensor
                continue
            sizes = [self.lik_sizes[i] for i in group]
            for i, piece in zip(group, _tf.split(tensor, sizes, axis=axis)):
                out[i] = piece
        return out

    # traced by the training step's own `tf.function` of it
    # (`_training_step`), rebuilt when the setting changes; one `tf.function`
    # for the model kept the first setting's graph and answered under every
    # later one
    def _training_elbo(self, x, y, has_value, training_inputs,
                       x_dir=None, directions=None, y_dir=None,
                       has_value_directions=None, x_var=None,
                       samples=20, seed=0, jitter=1e-6, censoring=None,
                       support=None):
        self._refresh(jitter)

        # ELBO
        elbo = self._log_lik(x, y, has_value, training_inputs,
                             x_var=x_var, samples=samples, seed=seed,
                             censoring=censoring, support=support)

        # ELBO for directions
        if x_dir is not None:
            elbo = elbo + self._log_lik_directions(
                x_dir, directions, y_dir, has_value_directions)

        # KL-divergence, over every node once: a parent two leaves share
        # is one distribution and pays one price
        kl = _tf.add_n([node.kl_divergence() for node in self._nodes()])

        # The MAP term: point-estimated parameters that declare a prior pay
        # its log-density here, making the objective a bound on
        # `log p(y, theta)`. Zero unless something declares one, so a model
        # without priors trains on exactly the objective it always did.
        log_prior = self.log_prior()

        self.elbo.assign(elbo - kl + log_prior)
        self.kl_div.assign(kl)
        return elbo - kl + log_prior

    def _log_lik(self, x, y, has_value, training_inputs, x_var=None,
                 samples=20, seed=0, censoring=None, support=None):
        with _tf.name_scope("batched_elbo"):
            elbo = self._data_log_lik(x, y, has_value, training_inputs,
                                      x_var=x_var, samples=samples, seed=seed,
                                      censoring=censoring, support=support)

            # batch weight
            batch_size = _tf.reduce_sum(has_value)
            elbo = elbo * self.total_data / batch_size

            return elbo

    def _data_log_lik(self, x, y, has_value, training_inputs, x_var=None,
                      samples=20, seed=0, censoring=None, support=None):
        """The expected log-likelihood summed over the rows given, unscaled;
        `_log_lik` scales it to the whole data set. Not traced on its own,
        so a caller tracing it under an expert subset gets that subset.
        `censoring` holds the rows' codes beside `y` (`_censoring_codes`),
        read by the likelihoods scored column by column. `support`, the
        rows' `(offsets, weights, extents)`, makes every row the average of
        its support points: the leaves answer point by point and each
        likelihood scores the average (`row_latent`)."""
        if support is not None:
            support = _latent.inputs._Support(*support)
        with _tf.name_scope("data_log_lik"):
            # prediction, one leaf at a time, then handed to the likelihoods
            # each leaf serves
            mus, vars_, simss = [], [], []
            # a bound summed over rows reads each row's realizations
            # alone: drawn from the marginal (`marginal_draws`), where they
            # carry the full variance
            with _latent.once_per_pass(),                     (_latent.marginal_draws() if self._full_variance()
                     else _contextlib.nullcontext()):
                predicted = [leaf.predict(x, x_var=x_var, n_sim=samples,
                                          seed=[seed, 0], support=support)
                             for leaf in self.leaves]
            for mu, var, sims, _ in predicted:
                mus.append(_tf.transpose(mu[:, :, 0]))
                vars_.append(_tf.transpose(var))
                simss.append(_tf.transpose(sims, [1, 0, 2]))

            # likelihood
            y_s = _tf.split(y, self.var_lengths, axis=1)
            mu = self._by_likelihood(mus)
            var = self._by_likelihood(vars_)
            hv = _tf.split(has_value, self.var_lengths, axis=1)
            sims = self._by_likelihood(simss)
            codes = [None] * len(self.variables) if censoring is None \
                else _tf.split(censoring, self.var_lengths, axis=1)

            elbo = _tf.constant(0.0, _tf.float64)
            for k, (likelihood, mu_i, var_i, y_i, hv_i, sim_i, inp,
                    gaussian, c_i) in enumerate(zip(
                        self.likelihoods, mu, var, y_s, hv, sims,
                        training_inputs, self._latent_gaussian, codes)):
                if support is not None and likelihood._SUPPORT_MOMENTS:
                    # the likelihood reads the support's points' moments
                    inp = dict(inp, support=support)
                elif support is not None \
                        or likelihood._nugget() is not None:
                    # the row's latent, on a support averaged over its
                    # points: realizations, read as samples whatever the
                    # leaf; the nugget's variance on it integrated inside
                    # the density, as the noise is (`row_latent`)
                    sim_i, nugget_var = likelihood.row_latent(
                        sim_i, support, seed=[seed, k + 1])
                    mu_i = _tf.reduce_mean(sim_i, axis=2)
                    var_i = _tf.math.reduce_variance(sim_i, axis=2)
                    inp = dict(inp, latent_gaussian=False,
                               nugget_variance=nugget_var)
                elif not gaussian and likelihood._MONTE_CARLO:
                    inp = dict(inp, latent_gaussian=False)
                if inp.get("per_column") and c_i is not None:
                    inp = dict(inp, censoring=c_i)
                elbo = elbo + likelihood.log_lik(
                    mu_i, var_i, y_i, hv_i, samples=sim_i, **inp)

            return elbo

    @_tf.function
    def _log_lik_directions(self, x_dir, directions, y_dir, has_value):
        with _tf.name_scope("batched_elbo_directions"):
            # prediction, per leaf; the directional likelihood is one column
            # at a time, so the leaves' columns are joined and split by
            # column rather than by likelihood
            mus, vars_ = [], []
            for leaf in self.leaves:
                mu, var, _ = leaf.predict_directions(x_dir, directions)
                mus.append(_tf.transpose(mu[:, :, 0]))
                vars_.append(_tf.transpose(var))
            mu = _tf.concat(mus, axis=1) if len(mus) > 1 else mus[0]
            var = _tf.concat(vars_, axis=1) if len(vars_) > 1 else vars_[0]

            # likelihood
            y_s = _tf.split(y_dir, self.var_lengths_dir, axis=1)
            mu = _tf.split(mu, self.var_lengths_dir, axis=1)
            var = _tf.split(var, self.var_lengths_dir, axis=1)
            hv = _tf.split(has_value, self.var_lengths_dir, axis=1)
            elbo = _tf.constant(0.0, _tf.float64)
            for mu_i, var_i, y_i, hv_i in zip(mu, var, y_s, hv):
                elbo = elbo + self.directional_likelihood.log_lik(
                    mu_i, var_i, y_i, hv_i)

            # batch weight
            batch_size = _tf.cast(_tf.shape(x_dir)[0], _tf.float64)
            elbo = elbo * self.total_data_dir / batch_size

            return elbo

    def _check_support(self, data):
        """Refuses a supported container where the model cannot read it.

        A support is read by the likelihoods that score a value through a
        warping and by `CategoryMapIndicator`, whose categories over a
        support are the shares a mass fraction holds (`_TAKES_SUPPORT`);
        the other categorical likelihoods read labels, which a support has
        none of, and a mixture of likelihoods picks a population per point
        (docs/support.md, D13-D14).
        """
        self._check_nugget(data)
        if data.get_batched_support([0] if data.n_data else []) is None:
            return
        refused = [type(lik).__name__ for lik in self.likelihoods
                   if not lik._TAKES_SUPPORT]
        if refused:
            raise ValueError(
                "the data carry a support, which %s cannot read: model "
                "them as points (a container without a support)"
                % ", ".join(refused))

    def _check_nugget(self, data):
        """Fixes a declared nugget where the data cannot tell it apart.

        On supports of one size the nugget and a Gaussian measurement error
        are one sum, and the optimizer would split it arbitrarily; the
        nugget is then held at its start. A support's size is its points'
        spread about their mean, extents included; a bare point's is zero.
        """
        for lik in self.likelihoods:
            for part in getattr(lik, "components", ()):
                if part._nugget() is not None:
                    raise ValueError(
                        "a nugget is read on a likelihood's own rows, not "
                        "on a LikelihoodMixture's populations")
        nugget = [lik.parameters["nugget"] for lik in self.likelihoods
                  if lik._nugget() is not None]
        if not nugget:
            return
        support = data.get_batched_support()
        if support is None:
            sizes = _np.zeros(1)
        else:
            offsets, weights, extents = support
            centre = _np.einsum("nm,nmd->nd", weights, offsets)
            spread = _np.sum((offsets - centre[:, None, :]) ** 2, axis=2) \
                + offsets.shape[2] * extents
            sizes = _np.einsum("nm,nm->n", weights, spread)
        scale = max(float(_np.max(_np.abs(sizes))), 1e-300)
        varied = _np.ptp(sizes) > 1e-6 * scale
        if not varied:
            for parameter in nugget:
                parameter.fix()
            warnings.warn(
                "the training data hold supports of one size, where the "
                "nugget and the measurement error are one sum: the nugget "
                "is held at its start", stacklevel=3)

    def _batch_support(self, rows=None):
        """The training rows' support as tensors, or None for points."""
        support = self.data.get_batched_support(rows)
        if support is None:
            return None
        return tuple(_tf.constant(a, _tf.float64) for a in support)

    def _refuse_support(self, what):
        if self.data.get_batched_support([0] if self.data.n_data else []) \
                is not None:
            raise NotImplementedError(
                "%s does not read a support yet: train with train_full or "
                "train_svi" % what)

    def _stacked_measurements(self, data):
        """The measurements of every modelled variable side by side, the
        mask of which cells hold one, their censoring codes, and which
        variables the likelihoods score column by column.

        A variable is scored column by column (`per_column`) where its
        likelihood can (`_scores_censoring`) and its rows need it: a
        partial row, or a censored entry. Censored entries a likelihood
        cannot score are left out, and said so, before `_whole_rows`
        leaves out the rows it cannot score.
        """
        y, has_value, censoring, per_column = [], [], [], []
        for v, lik in zip(self.variables, self.likelihoods):
            y_v, h_v = data.variables[v].get_measurements()
            c_v = _censoring_codes(data.variables[v]) * (h_v == 1.0)
            if _np.any(c_v != 0) and not lik._scores_censoring():
                warnings.warn(
                    f"Variable {v!r}: {int(_np.sum(c_v != 0))} censored "
                    f"entr{'y' if _np.sum(c_v != 0) == 1 else 'ies'} cannot "
                    f"be scored by {type(lik).__name__}, which needs a "
                    f"warping that keeps the components apart; the model "
                    f"leaves them out{_completed_by_sem(lik)}")
                h_v = _np.where(c_v != 0, 0.0, h_v)
                c_v = _np.zeros_like(c_v)
            y_v, h_v, c_v = _whole_rows(v, lik, y_v, h_v, c_v)
            held = h_v == 1.0
            partial = _np.any(held, axis=1) & ~_np.all(held, axis=1)
            columns = lik._scores_censoring() \
                and bool(partial.any() or _np.any(c_v != 0))
            if columns:
                # an entry the row does not hold is read through the
                # warping all the same, and left out by its weight; a value
                # the column holds keeps a log or a power finite there
                for j in range(y_v.shape[1]):
                    if held[:, j].any():
                        y_v[~held[:, j], j] = _np.median(y_v[held[:, j], j])
            y.append(y_v)
            has_value.append(h_v)
            censoring.append(c_v)
            per_column.append(columns)
        return (_np.concatenate(y, axis=1), _np.concatenate(has_value, axis=1),
                _np.concatenate(censoring, axis=1).astype(float), per_column)

    def _training_inputs(self, data_inputs=True):
        """What each likelihood's `log_lik` is given beside the moments:
        the variable's own `training_input()` (or nothing, `data_inputs`
        False, as the minibatch trainers give), and `per_column` where
        the likelihood scores the variable column by column."""
        inputs = [dict(self.data.variables[v].training_input())
                  if data_inputs else {} for v in self.variables]
        return [dict(inp, per_column=True) if columns else inp
                for inp, columns in zip(inputs, self._per_column)]

    def _set_data(self, data, keep_sem=False):
        """Point the model at another container of the same variables.

        For a workflow that trains one model on several subsets of its data
        -- cross-validation swaps the training rows in fold by fold --
        without rebuilding it, so the traced training step, the refresh and
        the prediction graphs are all reused. Replaces exactly what the
        constructor derived from the data: the container, the stacked
        measurements and their mask, and the count the minibatch bound
        scales by. The likelihoods are not re-initialized: the warpings
        keep their state, as a reloaded model keeps it.
        """
        if data.n_dim != self.data.n_dim:
            raise ValueError(
                "the new data has %d dimensions where the model's has %d"
                % (data.n_dim, self.data.n_dim))
        lengths = [data.variables[v].length for v in self.variables]
        if lengths != self.var_lengths:
            raise ValueError(
                "the new data's variables have lengths %s where the model's "
                "have %s" % (lengths, self.var_lengths))
        self._check_support(data)
        self.data = data
        self.y, self.has_value, self.censoring, per_column = \
            self._stacked_measurements(data)
        # once scored column by column, always: a fold without a partial
        # row is scored the same either way, and the traced steps need not
        # be built again
        per_column = [a or b for a, b in zip(self._per_column, per_column)]
        if per_column != self._per_column:
            self._per_column = per_column
            self._step = None
            self.__dict__.pop("_expert_steps", None)
        self.total_data.assign(float(_np.sum(self.has_value)))
        # its active sets were formed on the old rows
        self._by_expert = None
        if not keep_sem:
            # the chains of stochastic EM were the old rows'
            self._sem = None

    def _row_moments(self, rows):
        """The latent's mean and variance at rows of the training data, per
        likelihood, as the bound reads them: one `(len(rows), size)` pair
        per likelihood, in batches of the training batch size."""
        rows = _np.asarray(rows)
        x = _np.asarray(self.data.coordinates)[rows]
        x_var = self.data.get_batched_variance(rows)[0]
        batch = int(self.options.training_batch_size)
        means, variances = [], []
        with self._propagation(rows=min(batch, max(len(rows), 1))):
            self._refresh(self.options.jitter)
            for start in range(0, len(rows), batch):
                sl = slice(start, start + batch)
                mus, vars_ = [], []
                with _latent.once_per_pass():
                    for leaf in self.leaves:
                        mu, var, _, _ = leaf.predict(
                            _tf.constant(x[sl], _tf.float64),
                            x_var=_tf.constant(x_var[sl], _tf.float64),
                            n_sim=1, seed=[0, 0])
                        mus.append(_tf.transpose(mu[:, :, 0]))
                        vars_.append(_tf.transpose(var))
                means.append([m.numpy() for m in self._by_likelihood(mus)])
                variances.append(
                    [v.numpy() for v in self._by_likelihood(vars_)])
        return ([_np.concatenate([b[i] for b in means])
                 for i in range(len(self.likelihoods))],
                [_np.concatenate([b[i] for b in variances])
                 for i in range(len(self.likelihoods))])

    def train_sem(self, cycles: int = 10, iterations: int = 100,
                  method: str = "full", n_imp: int = 1, sweeps: int = 1,
                  average: int = 5, reset_optimizer: bool = False,
                  force: bool = False, callback=None) -> None:
        """Train by stochastic EM, completing what the data do not show.

        Each cycle draws the entries a likelihood cannot score -- a
        measurement known only to lie below or above a detection limit, a
        component not assayed, and for `likelihood.CensoredSimplex` the
        latent row behind a zero -- from the model as it stands (E-step),
        then trains `iterations` steps of `method` on the completed rows
        (M-step). The model's own measurements are put back when the call
        ends, however it ends.

        Only likelihoods that cannot score their rows exactly are completed:
        those whose warping mixes the columns, and `CensoredSimplex` with
        links that mix the parts, which trains only this way. The others
        keep the exact route inside the same M-steps; with `force` they are
        completed too, which is how the two routes are compared.

        Consecutive calls continue each other: `train_sem(10)` twice takes
        the steps of `train_sem(20)`. The cycle count, the chains' state and
        the E-step's seed (the model's seed and the cycle) carry over;
        changing the data starts afresh.

        Parameters
        ----------
        cycles
            The number of E- and M-steps.
        iterations
            Steps of the trainer per cycle: iterations of `train_full`,
            epochs of `train_svi` or `train_by_expert`.
        method
            The M-step's trainer: ``"full"``, ``"svi"`` or ``"expert"``.
        n_imp
            Completions of each row a cycle, each counted ``1 / n_imp``;
            not with ``method="expert"``. Measured no better than
            averaging, at more time and memory.
        sweeps
            Sampler sweeps per cycle over each row's hidden entries.
        average
            Leave the parameters at their mean over this many last cycles,
            which smooths the jitter of the completions; 0 for the last
            cycle's.
        reset_optimizer
            Start each M-step with a fresh optimizer state, its learning
            rate's decay included, instead of carrying it over the cycles.
            Measured worse: the noise trains to several times its value.
        force
            Complete every likelihood that can, including those the exact
            route scores.
        callback
            ``callback(cycle, model)``, after each M-step.

        Raises
        ------
        ValueError
            Where no likelihood has entries to complete, or where `n_imp`
            copies are asked of training by expert.

        See Also
        --------
        train_full, train_svi, train_by_expert : the M-step's trainers.

        Notes
        -----
        Every M-step's bounds go to `training_log` as the trainer writes
        them, and `sem_cycles` records where each cycle's begin. The bound
        jumps at every cycle, since the completions change, so it says how
        each M-step went and not whether the cycles have settled: read that
        off the parameters. `options.training_tolerance` applies within an
        M-step, its rule starting afresh each cycle. A cancel through
        `geoml.progress` leaves a trainable model holding the data's own
        measurements; the chains' state is dropped.

        References
        ----------
        Celeux, G. and Diebolt, J. (1985). The SEM algorithm: a
        probabilistic teacher algorithm derived from the EM algorithm for
        the mixture problem. *Computational Statistics Quarterly* 2, 73-82.

        Nielsen, S. F. (2000). The stochastic EM algorithm: estimation and
        asymptotic results. *Bernoulli* 6(3), 457-489.
        doi:10.2307/3318671.
        """
        self._refuse_support("train_sem")
        if method not in ("full", "svi", "expert"):
            raise ValueError("method is 'full', 'svi' or 'expert', not %r"
                             % (method,))
        if n_imp > 1 and method == "expert":
            raise ValueError("training by expert samples rows without "
                             "regard to their weight, so it would count "
                             "each of n_imp copies once: use n_imp=1")
        state = self._sem
        key = (n_imp, bool(force))
        if state is None or state.key != key:
            state = self._sem = _SemState(
                key, self._sem_targets(n_imp, force))
        targets = state.targets
        if not targets:
            self._sem = None
            raise ValueError(self._nothing_to_complete(force))
        if state.last is not None:
            # the previous call left the average in place; the chain goes on
            # from the last cycle
            self._set_parameter_values(state.last)
            state.last = None

        data = self.data
        n = data.n_data
        saved = (self.y.copy(), self.has_value.copy(),
                 self.censoring.copy())
        completed = _np.unique(_np.concatenate(
            [states[0].rows for _, _, states in targets]))
        where = {r: k for k, r in enumerate(completed)}

        def positions(rows, copy):
            if copy == 0:
                return rows
            return n + (copy - 1) * completed.size \
                + _np.array([where[r] for r in rows])

        seed = int(self.options.seed)
        retrace = False
        finished = False
        try:
            if n_imp > 1:
                self._set_data(data[_np.concatenate(
                    [_np.arange(n)] + [completed] * (n_imp - 1))],
                    keep_sem=True)
            for i, _, _ in targets:
                retrace = self.likelihoods[i].em_training(True) or retrace
            if retrace:
                self._forget_steps()
            weight = _np.ones(self.y.shape[0])
            weight[_np.concatenate([positions(completed, k)
                                    for k in range(n_imp)])] = 1.0 / n_imp
            with _progress.reporting("sem", cycles, "cycle") as report:
                for c in range(cycles):
                    cycle = state.cycle
                    self._sem_e_step(targets, positions, n_imp, sweeps,
                                     _np.random.default_rng([seed, cycle]))
                    self.has_value = self.has_value * _np.where(
                        _np.any(self.has_value > 0, axis=1), weight,
                        1.0)[:, None]
                    self.has_value = _np.minimum(self.has_value,
                                                 weight[:, None])
                    self.total_data.assign(float(_np.sum(self.has_value)))
                    if reset_optimizer:
                        self._reset_optimizer()
                    # each M-step judges its own settling
                    self._phase = None
                    self.sem_cycles.append(len(self.training_log))
                    if method == "full":
                        self.train_full(iterations)
                    elif method == "svi":
                        self.train_svi(iterations)
                    else:
                        self.train_by_expert(iterations)
                    state.cycle = cycle + 1
                    if average > 0:
                        state.kept = (state.kept + [
                            self._parameter_values()])[-average:]
                    if callback is not None:
                        callback(cycle, self)
                    report(c + 1, bound=float(self.training_log[-1])
                           if self.training_log else None)
            finished = True
        finally:
            for i, _, _ in targets:
                self.likelihoods[i].em_training(False)
            if retrace:
                self._forget_steps()
            if n_imp > 1:
                self._set_data(data, keep_sem=True)
            self.y, self.has_value, self.censoring = saved
            self.total_data.assign(float(_np.sum(self.has_value)))
            self._phase = None
            if not finished:
                # a cancelled chain is not resumed
                self._sem = None
        if average > 0 and state.kept:
            state.last = self._parameter_values()
            kept = state.kept
            self._set_parameter_values(
                [_np.mean([k[j] for k in kept], axis=0)
                 for j in range(len(kept[0]))])

    def _sem_targets(self, n_imp, force):
        """The likelihoods stochastic EM completes: `(index, columns,
        states)`, a chain state per copy."""
        targets = []
        offsets = _np.cumsum([0] + self.var_lengths)
        for i, (v, lik) in enumerate(zip(self.variables, self.likelihoods)):
            if not lik._EM_COMPLETES or (lik.em_exact() and not force):
                continue
            y, has_value = self.data.variables[v].get_measurements()
            codes = _censoring_codes(self.data.variables[v])
            states = [lik.em_start(y, has_value, codes)
                      for _ in range(n_imp)]
            if states[0].n_hidden > 0:
                targets.append((i, slice(offsets[i], offsets[i + 1]),
                                states))
        return targets

    def _nothing_to_complete(self, force):
        """Why `train_sem` found no entry to complete, variable by
        variable."""
        reasons = []
        for v, lik in zip(self.variables, self.likelihoods):
            name = type(lik).__name__
            if not lik._EM_COMPLETES:
                reasons.append("%r: %s does not complete rows" % (v, name))
            elif lik.em_exact() and not force:
                reasons.append(
                    "%r: %s already scores its censored entries and partial "
                    "rows exactly, so train_full or train_svi trains it "
                    "(force=True completes them anyway)" % (v, name))
            else:
                reasons.append("%r holds no censored or missing entry" % v)
        return "train_sem has nothing to complete -- " + "; ".join(reasons)

    def _sem_e_step(self, targets, positions, n_imp, sweeps, rng):
        """One E-step: latent draws at the completed rows, then their
        completion, written into `y`."""
        needed = _np.unique(_np.concatenate(
            [positions(states[0].rows, k)
             for _, _, states in targets for k in range(n_imp)]))
        index = {r: k for k, r in enumerate(needed)}
        means, variances = self._row_moments(needed)
        for i, cols, states in targets:
            for k, chain in enumerate(states):
                pos = positions(chain.rows, k)
                at = [index[r] for r in pos]
                # a draw of the latent, not its mean (the mean-field
                # fixed point), which measured worse (docs/censoring-and-em.md)
                f = means[i][at] + _np.sqrt(variances[i][at]) \
                    * rng.standard_normal(means[i][at].shape)
                values = self.likelihoods[i].em_complete(
                    chain, f, rng, sweeps=sweeps)
                self.y[pos, cols] = values
                self.censoring[pos, cols] = 0.0
                self.has_value[pos, cols] = 1.0

    def _parameter_values(self):
        return [p.variable.numpy().copy() for p in self._all_parameters]

    def _set_parameter_values(self, values):
        for p, v in zip(self._all_parameters, values):
            p.variable.assign(v)
        for p in self._all_parameters:
            p.refresh()

    def _stochastic_em(self, cycles, iterations, n_imp=1, sweeps=1,
                       method="full", force=False, callback=None):
        """`train_sem` under the name the experiments of
        `docs/censoring-and-em.md` called it by; each call starts
        afresh."""
        self._sem = None
        self.train_sem(cycles, iterations, method=method, n_imp=n_imp,
                       sweeps=sweeps, average=0, force=force,
                       callback=callback)
        self._sem = None

    def _forget_steps(self):
        """Drops the traced training steps, which a likelihood that scores
        its rows another way needs built again."""
        self._step = None
        self._by_expert = None
        self.__dict__.pop("_expert_steps", None)

    def _reset_optimizer(self):
        """Zero the optimizer's memory in place -- its moment estimates and
        the step count its learning-rate schedule reads -- leaving the
        optimizer object, and so the traced step that captured it, where
        they are. `set_learning_rate` replaces the object instead, which a
        new rate needs and which costs a retrace. Either way the next
        training call starts a phase of its own (`_training_phase`)."""
        for variable in self.optimizer.variables:
            variable.assign(_tf.zeros(variable.shape, variable.dtype))
        self._phase = None
        self._by_expert = None

    @_contextlib.contextmanager
    def _training_memory(self, what, smaller):
        """Turns a training step that runs out of the device's memory into
        a `MemoryError` naming what to make smaller."""
        try:
            yield
        except _tf.errors.ResourceExhaustedError as error:
            # TensorFlow retries each allocation before it gives up, and its
            # own message names an operation deep in the graph; what the
            # caller can change is the size of what a step reads
            censored = [lik.max_hidden for lik in self.likelihoods
                        if isinstance(lik, _lk.CensoredSimplex)
                        and lik.max_hidden > 1]
            raise MemoryError(
                "a training step over %s ran out of the device's memory; "
                "%s%s, or train on the CPU"
                % (what, smaller,
                   ", or give CensoredSimplex a smaller max_hidden (now %d: "
                   "each hidden part beyond two nests one more integral)"
                   % max(censored) if censored else "")) from error

    def _check_tails(self):
        """Warns, once per model and before its first training call, of a
        warping whose way back carries a latent draw far past the data."""
        if getattr(self, "_tails_checked", True):
            return
        self._tails_checked = True
        for v, likelihood in zip(self.variables, self.likelihoods):
            if not isinstance(likelihood, _lk._ContinuousLikelihood):
                continue
            y, has_value = self.data.variables[v].get_measurements()
            values = _np.all(has_value == 1.0, axis=1) & ~_np.any(
                _censoring_codes(self.data.variables[v]) != 0, axis=1)
            _lk._warn_tail_reach(likelihood, y[values], v)

    def _training_phase(self, variables, kind):
        """The stopping rule and the minibatch order a training call goes on
        with.

        A phase is the run of `kind` calls ("full" or "svi") one optimizer
        makes on one set of trained parameters. Training in chunks -- how a
        caller reports progress or honours a cancel between them -- then
        takes the steps one call would and stops where it would: the
        optimizer's state and the seed carry over by themselves, and the
        rule's trail and the batch order are carried here. A new optimizer
        (`set_learning_rate`), `_reset_optimizer`, other trained parameters
        or the other trainer start a new phase, judged from its own start.
        """
        if self._phase is not None:
            cached, optimizer, cached_kind, converged, rng = self._phase
            if optimizer is self.optimizer and cached_kind == kind \
                    and len(cached) == len(variables) \
                    and all(a is b for a, b in zip(cached, variables)):
                # read afresh, so that a lowered tolerance trains on
                converged.tolerance = self.options.training_tolerance or 0.0
                return converged, rng

        converged = _Convergence(self.options.training_tolerance)
        # fresh training draws start their count again with the phase, so a
        # run replays from its own start whatever came before it
        self._draw_count.assign(0)
        # a generator of its own, so the batch order is reproducible from
        # options.seed without reaching any draw made outside training
        rng = _np.random.default_rng(self.options.seed)
        self._phase = (tuple(variables), self.optimizer, kind, converged, rng)
        return converged, rng

    @property
    def converged(self) -> bool:
        """Whether the bound has settled in the current phase of training.

        True once `options.training_tolerance` has stopped a call, and until
        the optimizer is replaced or reset or other parameters are trained.
        A training call made while it holds returns without a step.
        """
        if self._phase is None:
            return False
        cached, optimizer, _, converged, _ = self._phase
        variables = self.get_unfixed_variables()
        return optimizer is self.optimizer and len(cached) == len(variables) \
            and all(a is b for a, b in zip(cached, variables)) \
            and converged.settled()

    def _training_step(self, variables, training_inputs):
        """
        One traced training step: the ELBO, its gradient and the update.

        Keeping all three inside a single `tf.function` matters more than it
        looks. Run eagerly — as it is when the tape and `apply_gradients` sit
        outside a graph — Adam issues its update variable by variable, at a
        cost of roughly 1.5 ms each whatever the variable's size. A GP node
        holds three parameters *per expert*, so a network of 40 experts spends
        more time in the optimizer than in the model itself: 278 ms a step
        against 98 ms traced.

        Built once per model and kept on it, so `train_full` and `train_svi`
        calls -- and the folds of a cross-validation, which swap the data in
        under one model -- share a trace. A trace is never returned to the
        process: TensorFlow's graph machinery for a step with gradients
        stays resident after the function dies (its concrete functions,
        their gradient rewrites and the optimizer's branch graphs hold
        each other in cycles the garbage collector cannot break), measured
        at 200 MB a step trace and 1.5-2.6 GB a model on the Tom v6 model,
        so a new one per call is a leak. The step is rebuilt only when the
        variables or the optimizer object change (`set_learning_rate`
        replaces the optimizer, and a new rate is baked into the trace).
        The variables' training inputs ride the trace as constants, so they
        must be the same for every data set a step serves -- none sends
        any today. `reduce_retracing` lets the last, shorter batch
        of an epoch and the folds' differing row counts share one relaxed
        trace instead of a static trace each.
        """
        if self._step is not None:
            cached_variables, optimizer, rule, step = self._step
            if optimizer is self.optimizer and rule == self._step_rule() \
                    and len(cached_variables) == len(variables) \
                    and all(a is b for a, b in zip(cached_variables, variables)):
                return step

        directions = {}
        if self.directional_data is not None:
            directions = dict(
                x_dir=_tf.constant(
                    self.directional_data.coordinates, _tf.float64),
                directions=_tf.constant(
                    self.directional_data.directions, _tf.float64),
                y_dir=_tf.constant(self.y_dir, _tf.float64),
                has_value_directions=_tf.constant(
                    self.has_value_dir, _tf.float64))

        # the objective as a function of this step's own: a step whose first
        # call creates the optimizer's slots is traced twice, and the
        # objective once for both; built anew with the step, so a new setting
        # traces it afresh
        objective = _tf.function(self._training_elbo)

        @_tf.function(reduce_retracing=True)
        def step(x, y, has_value, censoring, x_var, support=None):
            with _tf.GradientTape() as tape:
                loss = - objective(
                    x, y, has_value, training_inputs, x_var=x_var,
                    censoring=censoring, support=support,
                    samples=self.options.training_samples,
                    jitter=self.options.jitter,
                    seed=self._training_seed(),
                    **directions)
            self.optimizer.apply_gradients(
                zip(tape.gradient(loss, variables), variables))

        self._step = (tuple(variables), self.optimizer, self._step_rule(),
                      step)
        return step

    def train_full(self, max_iter: int = 1000) -> None:
        """Train on the whole data set at every iteration.

        Feasible while the data and the latent network fit in memory
        together; past that, use :meth:`train_svi`. The evidence lower bound
        of each iteration is appended to `training_log`.

        Consecutive calls with one optimizer on the same trained parameters
        continue each other: `train_full(100)` twice takes the steps of
        `train_full(200)` and stops where it would. `set_learning_rate`
        starts afresh.

        Parameters
        ----------
        max_iter
            Number of iterations, and a cap rather than a count when
            `options.training_tolerance` asks training to stop once the
            bound settles; a call made once it has settled (`converged`)
            takes none.

        See Also
        --------
        train_svi : minibatch training, for larger data sets.
        """
        self._check_tails()
        training_inputs = self._training_inputs()

        model_variables = self.get_unfixed_variables()
        step = self._training_step(model_variables, training_inputs)
        converged, _ = self._training_phase(model_variables, "full")
        if converged.settled():
            if self.options.verbose:
                print("The bound has settled; nothing to train.")
            return

        # the whole data set every iteration, so it is converted once
        x = _tf.constant(self.data.coordinates, _tf.float64)
        y = _tf.constant(self.y, _tf.float64)
        has_value = _tf.constant(self.has_value, _tf.float64)
        censoring = _tf.constant(self.censoring, _tf.float64)
        x_var = _tf.constant(self.data.get_batched_variance()[0], _tf.float64)
        support = self._batch_support()

        # the propagation rule is read when the step traces (and re-traces),
        # which happens inside the loop
        with self._training_memory(
                "all %d rows" % self.data.n_data,
                "train in batches (train_svi or train_by_expert)"), \
                self._propagation(rows=self.data.n_data), \
                _progress.reporting("train", max_iter, "iteration") as report:
            for i in range(max_iter):
                step(x, y, has_value, censoring, x_var, support)

                for pr in self._all_parameters:
                    pr.refresh()

                current_elbo = self.elbo.numpy()
                self.training_log.append(current_elbo)

                if self.options.verbose:
                    print("\rIteration %s | ELBO: %s" %
                          (str(i+1), str(current_elbo)), end="")

                # after the log and the refresh, so a callback that cancels
                # leaves the model at a completed iteration
                report(i + 1, bound=float(current_elbo))

                if converged.stop(current_elbo):
                    if self.options.verbose:
                        print("\nStopped at iteration %s: the bound has "
                              "settled" % str(i + 1), end="")
                    break

        if self.options.verbose:
            print("\n")

    def train_svi(self, epochs: int = 100) -> None:
        """Train in minibatches, by stochastic variational inference.

        Each epoch visits the data once, in batches of
        `options.training_batch_size`, drawn in an order reproducible from
        the model's seed. The bound of each epoch, the mean over its
        batches, is appended to `training_log`; a batch's own moves with the
        batch drawn, and reaches a :func:`geoml.progress` callback as
        `bound`, the epoch's as `epoch_bound`.

        Consecutive calls with one optimizer on the same trained parameters
        continue each other, the batch order included: `train_svi(5)` twice
        takes the steps of `train_svi(10)` and stops where it would.
        `set_learning_rate` starts afresh.

        Parameters
        ----------
        epochs
            Number of passes over the data, and a cap rather than a count
            when `options.training_tolerance` asks training to stop once the
            bound settles; a call made once it has settled (`converged`)
            takes none. The criterion reads one value an epoch, the mean
            over its batches.

        See Also
        --------
        train_full : one gradient step per iteration on all the data.
        """
        self._check_tails()
        model_variables = self.get_unfixed_variables()

        step = self._training_step(
            model_variables, self._training_inputs(data_inputs=False))

        # judged once an epoch, on the mean over its batches: a single
        # batch's bound is an estimate with noise of its own, and smoothing
        # that would only measure how the batches were drawn
        converged, rng = self._training_phase(model_variables, "svi")
        if converged.settled():
            if self.options.verbose:
                print("The bound has settled; nothing to train.")
            return

        # an epoch is many gradient steps, and a caller watching a long run
        # wants to hear from it oftener than once a pass; the batch count is
        # the same every epoch, so the total is known before the first
        n_batches = len(self.options.batch_index(self.data.n_data))
        done = 0
        epoch_bound = None

        with self._training_memory(
                "a batch of %d rows" % self.options.training_batch_size,
                "set a smaller GPOptions(training_batch_size=...)"), \
                self._propagation(rows=self.options.training_batch_size), \
                _progress.reporting(
                    "train", epochs * n_batches, "batch") as report:
            for i in range(epochs):
                current_elbo = []

                shuffled = rng.choice(
                    self.data.n_data, self.data.n_data, replace=False)
                batches = self.options.batch_index(self.data.n_data)

                for b, batch in enumerate(batches):
                    idx = shuffled[batch]
                    step(_tf.constant(self.data.coordinates[idx], _tf.float64),
                         _tf.constant(self.y[idx], _tf.float64),
                         _tf.constant(self.has_value[idx], _tf.float64),
                         _tf.constant(self.censoring[idx], _tf.float64),
                         _tf.constant(self.data.get_batched_variance(idx)[0],
                                      _tf.float64),
                         self._batch_support(idx))

                    for pr in self._all_parameters:
                        pr.refresh()

                    current_elbo.append(self.elbo.numpy())
                    if b + 1 == len(batches):
                        # logged before the epoch's last report, so a cancel
                        # raised there leaves the epoch the caller was told of
                        epoch_bound = float(_np.mean(current_elbo))
                        self.training_log.append(epoch_bound)

                    done += 1
                    report(done, bound=float(current_elbo[-1]),
                           epoch_bound=epoch_bound)

                total_elbo = epoch_bound
                if self.options.verbose:
                    print("\rEpoch %s | ELBO: %s" %
                          (str(i + 1), str(total_elbo)), end="")

                if converged.stop(total_elbo):
                    if self.options.verbose:
                        print("\nStopped at epoch %s: the bound has settled"
                              % str(i + 1), end="")
                    break

        if self.options.verbose:
            print("\n")

    def predict_raw(self, *args, **kwargs):
        """`_predict_raw` in a graph, XLA-compiled when the options ask for it.

        `jit_compile` is settled when a `tf.function` is built, and the
        simulation draws are baked into the graph, so honouring either option
        means holding one function per combination of settings rather than a
        flag on a single one. Each is traced at most once per model, and
        `None` (rather than `False`) leaves the uncompiled path exactly as it
        was. The setting (`_propagation`) wraps the call rather than the
        trace because a retrace (a new batch shape, a new `n_sim`) can
        happen on any call, and has to see the setting the cache key
        promised.
        """
        qmc = bool(self.options.qmc_simulations)
        # an expert subset is read at trace time too; `None` (every expert)
        # keeps the key every other caller has always used
        subset = _latent.network._subset_key()
        slots = _latent.network._slots_key()

        def traced_for(jit):
            setting = _latent.network._current()
            key = (jit, setting) if subset is None and slots is None \
                else (jit, setting, subset, slots)
            traced = self._compiled.get(key)
            if traced is None:
                # `reduce_retracing` relaxes the batch shape, which is the
                # one thing that varies without meaning anything: a grid
                # divides into equal batches and a short last one, and every
                # container of a different size starts the count again.
                # Measured on eight predictions of differing size: eight
                # traces and 7.6 s become two and 2.2 s, bit-identical, and
                # XLA agrees either way. What remains keyed on the value --
                # `n_sim`, `include_noise` -- is baked into the graph and has
                # to retrace.
                traced = _tf.function(self._predict_raw,
                                      jit_compile=jit or None,
                                      reduce_retracing=True)
                self._compiled[key] = traced
            return traced

        with self._propagation(qmc=qmc):
            return self._with_xla(traced_for, *args, **kwargs)

    def _with_xla(self, traced_for, *args, **kwargs):
        """`traced_for(jit)(*args, **kwargs)`, compiled with XLA where
        `options.jit_predict` asks for it, and without where XLA refuses the
        graph: the plain graph answers instead, the model warns once and
        predicts without XLA from then on in this process. An error the
        plain graph raises too is not XLA's, and is raised as it is. On a
        GPU a model whose nodes take the conditioned quadrature predicts
        without XLA whatever the options say: an XLA-compiled quadrature
        chunk took the CUDA driver down there (`_quadrature_xla`), and a
        crash is no refusal to fall back from."""
        if not (self.options.jit_predict
                and not self.__dict__.get("_xla_refused", False)) or (
                _latent.network._gpu_visible() and self._chunked_by_rows()):
            return traced_for(False)(*args, **kwargs)
        try:
            return traced_for(True)(*args, **kwargs)
        except _XLA_REFUSALS as error:
            refusal = str(error).strip().splitlines()[0] if str(error) \
                else type(error).__name__
        answer = traced_for(False)(*args, **kwargs)
        self._xla_refused = True
        warnings.warn(
            "XLA could not compile this model's prediction (%s); it predicts "
            "without XLA from now on, as GPOptions(jit_predict=False) would"
            % refusal)
        return answer

    def _forward(self, x, x_var, n_sim, seed, support=None):
        """The leaves at `x`, per likelihood: `(mu, var, sim, exp_var,
        jitter, smooth, own)`, each a list in likelihood order, `smooth` and
        `own` lists of None where no node has a residual of its own. What
        the prediction reads, and the measurement samples. With `support`,
        the rows' `(offsets, weights, extents)`, every row answers at each
        of its support points, support-major, as a block's sub-blocks
        always came."""
        mus, vars_, sims, exp_vars, jitters = [], [], [], [], []
        if support is not None:
            support = _latent.inputs._Support(*support)
        with _latent.once_per_pass():
            per_leaf = [leaf.predict(x, x_var=x_var, n_sim=n_sim,
                                     seed=[seed, 0], support=support)
                        for leaf in self.leaves]
            # the realizations carry each node's own residual; the
            # prediction integrates it analytically from the same draws
            # without it (the user's choice 2(b))
            owns = [leaf._own_noise for leaf in self.leaves]
            smooth = None
            if any(o is not None for o in owns):
                with _latent.network.smooth_draws():
                    smooth = [_tf.transpose(leaf.simulate(
                        n_sim, [seed, 0]), [1, 0, 2])
                        for leaf in self.leaves]
        for predicted in per_leaf:
            mu, var, sim, exp_var = predicted
            mus.append(_tf.transpose(mu[:, :, 0]))
            vars_.append(_tf.transpose(var))
            sims.append(_tf.transpose(sim, [1, 0, 2]))
            exp_vars.append(_tf.transpose(exp_var))
            jitters.append(None if predicted.jitter is None
                           else _tf.transpose(predicted.jitter))

        # what the realizations leave out at an uncertain input, which a
        # likelihood integrates beside its noise; a model with certain
        # inputs passes nothing, as it always has
        pred_jitter = self._jitter_by_likelihood(jitters, exp_vars)
        pred_smooth = [None] * len(self.likelihoods)
        pred_own = [None] * len(self.likelihoods)
        if smooth is not None:
            pred_smooth = self._by_likelihood(smooth)
            pred_own = self._jitter_by_likelihood(
                [None if o is None else _tf.transpose(o) for o in owns],
                exp_vars)
        return (self._by_likelihood(mus), self._by_likelihood(vars_),
                self._by_likelihood(sims), self._by_likelihood(exp_vars),
                pred_jitter, pred_smooth, pred_own)

    def _measured_draws(self, forward, support=None):
        """What the measurement samples are drawn from, one `(sim, jitter,
        nugget)` per likelihood that carries a warping: the realizations
        without the nodes' own residual where some node has one, its
        variance then joining the latent jitter, so that the samples average
        back to the prediction rather than to `n_sim` draws of it. On a
        `support` each row's points are reduced to the row as a measurement
        of the row reads them (`support_row`), with the nugget the average
        keeps; the jitter is averaged by the weights, as if the same at
        every point, which it is to first order across a support short
        against the ranges. `nugget` is None at points."""
        _, _, sims, _, jitters, smooths, owns = forward
        if support is not None:
            support = _latent.inputs._Support(*support)
            w = support.weights
            n, m = _tf.shape(w)[0], _tf.shape(w)[1]

            def averaged(v):
                return None if v is None else _tf.einsum(
                    "nm,nms->ns", w, _tf.reshape(v, [n, m, -1]))
        draws = []
        for sim, jitter, smooth, own, lik in zip(
                sims, jitters, smooths, owns, self.likelihoods):
            if not lik.warped:
                continue
            if smooth is not None:
                sim = smooth
                jitter = own if jitter is None else jitter + own
            nugget = None
            if support is not None:
                sim, nugget = lik.support_row(sim, support)
                jitter = averaged(jitter)
            draws.append((sim, jitter, nugget))
        return draws

    def _predict_raw(self, x_new, variable_inputs, x_var=None,
                     n_sim=1, seed=0, include_noise=True, n_splits=None,
                     draws=False, support=None):
        # The posterior is refreshed once by `predict` and snapshotted into
        # Variables; this cached graph reads that state, so it is not recomputed
        # per batch. Under `draws`, the answer comes with what the
        # measurement samples are drawn from (`_measured_draws`), so that
        # `predict` checks the measured rows without a second pass. Under
        # `support` the leaves answer at the support points and the
        # likelihoods reduce them over `n_splits` rows.
        with _tf.name_scope("Prediction"):
            forward = self._forward(x_new, x_var, n_sim, seed, support)
            output = []
            for mu, var, sim, exp_var, jitter, smooth_sim, own, lik, \
                    v_inp in zip(*forward, self.likelihoods,
                                 variable_inputs):
                extra = {} if jitter is None else {"jitter": jitter}
                if smooth_sim is not None and own is not None:
                    extra = {"smooth": smooth_sim, "own": own}
                output.append(
                    lik.predict(
                        mu, var, sim, exp_var,
                        include_noise=include_noise,
                        n_splits=n_splits, **v_inp, **extra
                    )
                )
            if draws:
                return output, self._measured_draws(forward, support)
            return output

    def predict(self, newdata: "_data._SpatialData",
                n_sim: "int | None" = None,
                include_noise: bool = True,
                where: _types.Where = None) -> None:
        """Predict at new locations, writing the answer into the container.

        The variables the model was trained on are created on `newdata` if
        absent and filled in place: prediction, latent moments, simulations,
        and the columns each variable kind adds to those.

        Parameters
        ----------
        newdata
            The locations to predict, of the same dimension as the training
            data. Modified in place.
        n_sim
            Number of realizations to draw per location. `None` takes the
            number `newdata` already holds, or 20 where it holds none.
        include_noise
            Whether to integrate the likelihood noise out of the answer. The
            prediction then reports the value the ground would show once
            measurement error and sub-resolution variability are averaged
            over -- a deterministic correction, and a large one on a skewed
            variable. Turn it off to see the latent field alone.
        where
            One boolean per location, the indices of the locations to visit,
            the name of a boolean metadata column holding the same, or `None`
            for all of them. Locations left out keep whatever they hold,
            including their simulations, and a location never visited stays
            missing.

        Raises
        ------
        ValueError
            If `where` names some locations of a variable that already holds
            simulations, and `n_sim` asks for a different number of them.

        Notes
        -----
        A location's simulated values do not depend on what else is in its
        batch, so predicting a subset gives the same answer as predicting
        everything and reading that subset back.

        Where `newdata` holds measurements -- the training data, a
        validation set -- two things are written beside the prediction as
        metadata, one column per variable component, for the figures that
        compare a model with its data to read without the model:
        `pit_<variable>[_<component>]`, where each measurement falls in the
        predictive distribution of a measurement (0 to 1; uniform on data
        the model did not see, if it is well calibrated), and
        `warped_<variable>_<i>`, the measurements through the likelihood's
        warping, as the model sees them. A block model, whose locations are
        not points, gets neither.

        Under fixed expert weights (`GPOptions(expert_weights="coverage")`)
        on more than one expert, in a network where a GP node reads an
        uncertain input -- a GP on a GP, a walk's reader -- the locations
        are grouped by the experts of nonzero weight there and each group
        is computed with its own experts alone, as :meth:`predict_by_expert`
        computes them: the same answer as computing every expert
        everywhere, at a fraction of the cost. A GP on the coordinates
        computes every expert, which costs less than a group's overhead.
        """
        if self._groups_by_expert():
            self._predict_by_expert(newdata, n_sim, include_noise=include_noise,
                                    where=where)
            return
        self._predict(newdata, n_sim, include_noise, where)

    def _groups_by_expert(self):
        """Whether `predict` computes each group of locations with its own
        experts: under fixed weights, on an input of several experts, where
        an expert is dear -- a GP node reads an uncertain input. Measured
        on a GeoScape walk network (32 experts), a first prediction in 127
        s instead of 655, a second in 33 instead of 206, at 7.3 GB instead
        of 15.9; on Tom East's GP on the coordinates (20 experts) the
        groups cost more than the experts they leave out, 1.5 s against
        0.9 and, under XLA, a compilation per batch shape."""
        if not self._fixed_weights() or not self._chunked_by_rows():
            return False
        try:
            blocks = self._expert_blocks()
        except ValueError:
            # a network with no expert-by-expert path (directional data, a
            # node `_expert_structure` refuses) computes every expert
            return False
        return any(count > 1 for _, _, count in blocks)

    def predict_node(self, node: "_latent.network._LatentVariable",
                     newdata: "_data._SpatialData",
                     n_sim: "int | None" = None,
                     name: "str | None" = None,
                     labels: "Sequence[str] | None" = None,
                     where: _types.Where = None,
                     by_expert: bool = False,
                     expert_options: "dict[str, _Any] | None" = None
                     ) -> "_data.LatentVariable":
        """Predict what a node inside the tree says, into a container.

        The same prediction :meth:`predict` makes, stopped at `node` instead
        of carried on to the likelihoods: the node's mean and variance at
        every location, and its realizations, written as a
        :class:`~geoml.data.LatentVariable` with one part per output of the
        node. Where a `GPWalk` moved the coordinates, what a shared parent
        says before two leaves diverge, what a `Linear` trend adds.

        Realization `s` of the node is the one realization `s` of the first
        leaf above it was built from, wherever operation nodes (`Add`,
        `Linear`, `Scale`, ...) are all that stand between them; a GP node
        above reads the node's mean and variance, never its realizations.

        Parameters
        ----------
        node
            A node of this model's tree, above its input.
        newdata
            The locations to predict, of the same dimension as the training
            data: points, a grid, a section or a mesh. Modified in place.
        n_sim
            Number of realizations per location. `None` takes the number the
            variable already holds, or 20.
        name
            The variable to write, the node's own name by default. A
            `LatentVariable` of that name is written into; any other
            variable of that name is refused.
        labels
            One name per output of the node, `"0"`, `"1"`, ... by default.
        where
            One boolean per location, the indices of the locations to visit,
            the name of a boolean metadata column holding the same, or `None`
            for all of them. Locations left out keep what they hold.
        by_expert
            Predict each group of locations with only the experts active
            there, as :meth:`predict_by_expert` groups them, so that memory
            does not grow with the experts.
        expert_options
            Keywords for the grouping under `by_expert` -- `coverage`,
            `neighbours`, `grouping`, `slots`, `pack`, as
            :meth:`predict_by_expert` takes them.

        Returns
        -------
        LatentVariable
            The variable written, as held by `newdata`.

        Raises
        ------
        ValueError
            If `node` is an input or not in this model's tree, if `newdata`
            is a block model, if `labels` is not one per output, if `name`
            is held by another kind of variable or one with other labels,
            or if `where` names some locations of a variable holding a
            different number of realizations.

        See Also
        --------
        predict : the prediction carried on to the likelihoods.

        Notes
        -----
        Point support only. A block's value is the mean over its sub-blocks
        taken by the likelihood, and a node has none; predict on a
        `Grid3D` over the same ground instead.
        """
        if not any(n is node for n in self._nodes()):
            raise ValueError("%s is not a node of this model's tree"
                             % getattr(node, "name", node))
        if isinstance(node, _latent.network._RootLatentVariable):
            raise ValueError(
                "%s is an input, whose output is the transformed coordinates; "
                "apply its transform to the coordinates instead" % node.name)
        if isinstance(newdata, (_data.Blocks1D, _data.Blocks2D,
                                _data.Blocks3D, _data.RotatedBlocks3D,
                                _data.BlockSet3D)):
            raise ValueError(
                "a node predicts at points, and %s is a block model: a "
                "block's value is the mean over its sub-blocks, which a "
                "likelihood takes and a node has not; predict on a Grid3D "
                "over the same ground instead" % type(newdata).__name__)
        if self.data.n_dim != newdata.n_dim:
            raise ValueError("dimension of newdata is incompatible with model")

        called = str(node.name) if name is None else name
        labels = [str(i) for i in range(node.size)] if labels is None \
            else [str(label) for label in labels]
        if len(labels) != node.size:
            raise ValueError("%s has %d output(s) and %d label(s) were given"
                             % (node.name, node.size, len(labels)))
        variable = newdata.variables.get(called)
        if variable is not None and (
                not isinstance(variable, _data.LatentVariable)
                or variable.labels != labels):
            raise ValueError(
                "%r is already a %s with labels %s; name the node's variable "
                "otherwise" % (called, type(variable).__name__,
                               getattr(variable, "labels", None)))

        where = _where_mask(newdata, where)
        n_sim = _simulation_count(newdata, [called], n_sim,
                                  keep=where is not None)
        if variable is None:
            variable = _data.LatentVariable(called, newdata, labels)
            newdata.variables[called] = variable
            variable.allocate_simulations(n_sim)
        elif where is None or _stored_n_sim(variable) is None:
            variable.allocate_simulations(n_sim)

        seed = [self.options.seed + self._seed_offset(node), 0]

        def call(x, x_var, n_splits):
            with self._propagation(
                    qmc=bool(self.options.qmc_simulations)):
                return self._with_xla(
                    lambda jit: self._node_function(node, jit),
                    x, x_var, n_sim, seed)

        def visit(rows):
            for batch, (mean, variance, sims) in self._over_batches(
                    newdata, call, rows):
                variable.update(batch, latent_mean=mean.numpy(),
                                latent_variance=variance.numpy(),
                                simulations=sims.numpy())

        if not by_expert:
            visit(where)
            return variable
        groups, entered, _, _ = self._expert_groups(
            newdata, where, **(expert_options or {}))
        with _progress.reporting("predict_by_expert", len(groups),
                                 "group") as report:
            for done, (key, locs) in enumerate(groups):
                with entered(key):
                    visit(locs)
                report(done + 1)
        return variable

    def _node_function(self, node, jit):
        """`node.predict` in a graph, one per node and setting, as
        `predict_raw` holds one for the leaves; compiled with XLA under
        `jit`."""
        # the experts a call by expert computes are read at trace time, as
        # `predict_raw`'s are
        key = ("node", id(node), jit, _latent.network._current(),
               _latent.network._subset_key(), _latent.network._slots_key())
        traced = self._compiled.get(key)
        if traced is None:
            def body(x, x_var, n_sim, seed):
                mu, var, sims, _ = node.predict(x, x_var=x_var, n_sim=n_sim,
                                                seed=seed)
                return (_tf.transpose(mu[:, :, 0]), _tf.transpose(var),
                        _tf.transpose(sims, [1, 0, 2]))
            traced = _tf.function(body, jit_compile=jit or None,
                                  reduce_retracing=True)
            self._compiled[key] = traced
        return traced

    def _measure_function(self, jit):
        """`_measure_raw` in a graph, one per setting, as `predict_raw`
        holds one for the prediction; compiled with XLA under `jit` where
        TensorFlow sees no GPU.

        Run eagerly, the measurement pass built a `tf.function` for every
        quadrature and pathwise chunk on every batch, and on the CPU
        compiled each with XLA and kept it: on a GeoScape walk network 2.8
        to 3.9 GB more a call, and a prediction at its 4429 data locations
        out of a 28 GB cap (2026-10-28)."""
        # on the GPU the pass compiled with XLA took 118 s more to compile
        # and 5.5 s more a call than the plain graph, on Walker's exhaustive
        # grid behind a single-expert model, where the prediction compiled
        # with it was faster (2026-10-28)
        jit = jit and not _latent.network._gpu_visible()
        key = ("measure", jit, _latent.network._current(),
               _latent.network._subset_key(), _latent.network._slots_key())
        traced = self._compiled.get(key)
        if traced is None:
            traced = _tf.function(self._measure_raw, jit_compile=jit or None,
                                  reduce_retracing=True)
            self._compiled[key] = traced
        return traced

    def _measure_raw(self, x, x_var, shifts, jitter_shifts, n_sim, n_nodes,
                     seed, support=None):
        """The measurement samples at `x`: one `[n, size, n_sim *
        n_nodes]` tensor per likelihood that carries a warping, each
        likelihood's noise nodes rotated by its `shifts` and its jitter's
        by its `jitter_shifts` (see `measurement_batches`); on a `support`,
        of each row's average."""
        draws = self._measured_draws(
            self._forward(x, x_var, n_sim, seed, support), support)
        return self._samples_raw(draws, shifts, jitter_shifts, n_nodes)

    def _samples_function(self, jit):
        """`_samples_raw` in a graph, one per setting, compiled with XLA
        under `jit` where TensorFlow sees no GPU, as the measured rows' pass
        is (`_measure_function`)."""
        jit = jit and not _latent.network._gpu_visible()
        key = ("samples", jit, _latent.network._current())
        traced = self._compiled.get(key)
        if traced is None:
            traced = _tf.function(self._samples_raw, jit_compile=jit or None,
                                  reduce_retracing=True)
            self._compiled[key] = traced
        return traced

    def _samples_raw(self, draws, shifts, jitter_shifts, n_nodes):
        """The measurement samples from `draws` (`_measured_draws`): one
        `[n, size, n_sim * n_nodes]` tensor per likelihood that carries a
        warping, its noise nodes rotated by its `shifts` and its jitter's by
        its `jitter_shifts`."""
        measured = [lik for lik in self.likelihoods if lik.warped]
        return [lik.measurement_samples(
                    sim, n_nodes, shift=shift,
                    **({} if jitter is None else {
                        "jitter": jitter, "jitter_shift": jitter_shift}),
                    **({} if nugget is None else {
                        "nugget_variance": nugget}))
                for (sim, jitter, nugget), lik, shift, jitter_shift
                in zip(draws, measured, shifts, jitter_shifts)]

    def _rotations(self, rows, n_sim):
        """The noise and jitter rotations of the measurement samples at
        `rows` (`measurement_batches`), one tensor per likelihood that
        carries a warping each."""
        measured = [lik for lik in self.likelihoods if lik.warped]
        shifts = [_tf.constant(self._rotation(k, lik.size, rows, n_sim),
                               _tf.float64)
                  for k, lik in enumerate(measured)]
        jitter_shifts = [_tf.constant(self._rotation(k, 1, rows, n_sim,
                                                     stream=2), _tf.float64)
                         for k in range(len(measured))]
        return shifts, jitter_shifts

    def _rotation(self, k, size, rows, n_sim, stream=1):
        """The rows' slice of the k-th warped likelihood's `(n_data, size,
        n_sim)` stream of uniforms, drawn without generating what comes
        before it: PCG64 spends exactly one 64-bit output per double, so
        advancing by the rows' offset lands where a whole draw would.
        Stream 1 rotates the noise, stream 2 the latent jitter."""
        first, last = int(rows[0]), int(rows[-1])
        # the generator `default_rng` would build, named so that its
        # `advance` is on the type
        bits = _np.random.PCG64(
            _np.random.SeedSequence([self.options.seed, stream, k]))
        bits.advance(first * size * n_sim)
        block = _np.random.Generator(bits).random(
            (last - first + 1, size, n_sim))
        return block[_np.asarray(rows) - first]

    def _moments_function(self, jit):
        """`_moments_raw` in a graph, one per setting, compiled with XLA
        under `jit`."""
        key = ("moments", jit, _latent.network._current(),
               _latent.network._subset_key(), _latent.network._slots_key())
        traced = self._compiled.get(key)
        if traced is None:
            traced = _tf.function(self._moments_raw, jit_compile=jit or None,
                                  reduce_retracing=True)
            self._compiled[key] = traced
        return traced

    def _moments_raw(self, x, x_var, seed):
        """The latent mean and variance at `x` of every likelihood that is
        a mixture, `[(n, size), (n, size)]` each (`responsibilities`)."""
        mixtures = (_lk.Mixture, _lk.LikelihoodMixture)
        mus, vars_ = [], []
        with _latent.once_per_pass():
            per_leaf = [leaf.predict(x, x_var=x_var, n_sim=1, seed=[seed, 0])
                        for leaf in self.leaves]
        for mu, var, _, _ in per_leaf:
            mus.append(_tf.transpose(mu[:, :, 0]))
            vars_.append(_tf.transpose(var))
        mu = self._by_likelihood(mus)
        var = self._by_likelihood(vars_)
        return [(m, v) for m, v, lik in zip(mu, var, self.likelihoods)
                if isinstance(lik, mixtures)]

    def _seed_offset(self, node):
        """What the model adds to its seed on the way from the first leaf
        that reaches `node` down to it: parent `i` of an operation that
        shifts its parents' seeds draws at `seed + i`."""
        def search(current, offset):
            if current is node:
                return offset
            parents = getattr(current, "parents", None)
            if parents is None:
                parent = getattr(current, "parent", None)
                parents = [] if parent is None else [parent]
            shifts = current._SHIFTS_PARENT_SEEDS
            for i, parent in enumerate(parents):
                found = search(parent, offset + (i if shifts else 0))
                if found is not None:
                    return found
            return None

        for leaf in self.leaves:
            found = search(leaf, 0)
            if found is not None:
                return found
        raise ValueError("%s is not a node of this model's tree" % node.name)

    # ------------------------------------------------------------------ #
    # expert by expert
    # ------------------------------------------------------------------ #
    def _expert_structure(self):
        """The inputs whose experts an expert-by-expert pass visits, in the
        network's order, and each one's GP nodes, after refusing what it
        cannot handle: directional data, an input other than a
        `BasicInput`, and the nodes with no expert-by-expert path --
        `AdditiveGP`, `UncertainInputGP`, `GradientConstrainedInput`,
        `RadialTrend`, `GaussianMixture`."""
        network = _latent.network
        if self.directional_data is not None:
            raise ValueError("training and predicting by expert does not "
                             "take directional data")
        nodes = self._nodes()
        refused = (network.AdditiveGP, network.UncertainInputGP,
                   network.GradientConstrainedInput, network.RadialTrend,
                   network.GaussianMixture)
        for node in nodes:
            if isinstance(node, refused):
                raise ValueError("training and predicting by expert does not "
                                 "take a %s (%s)"
                                 % (type(node).__name__, node.name))
        roots = [n for n in nodes
                 if isinstance(n, network._RootLatentVariable)]
        for root in roots:
            if not isinstance(root, network.BasicInput):
                raise ValueError("training and predicting by expert needs a "
                                 "BasicInput at every root, and %s is a %s"
                                 % (root.name, type(root).__name__))
        gp = {id(r): [n for n in nodes if isinstance(n, network.BasicGP)
                      and n.root is r] for r in roots}
        return roots, gp

    def _expert_blocks(self):
        """Each input with the first column of its experts in the weight
        table and their number: the table holds every input's experts side
        by side, in the network's order."""
        roots, _ = self._expert_structure()
        blocks, start = [], 0
        for root in roots:
            # every root here is a BasicInput, whose count is set when it
            # is built
            count = _cast(int, root.n_experts)
            blocks.append((root, start, count))
            start += count
        return blocks

    def _transformed(self, container, rows=None, root=None, centres=False):
        """The locations of `container` (every row of a block's sub-blocks, or
        with `centres` the locations themselves) in an input's transformed
        space, the space its kernels measure; the first input by default."""
        if root is None:
            root = self._expert_structure()[0][0]
        rows = _np.arange(container.n_data) if rows is None else rows
        coords = container.coordinates[rows] if centres             else container.get_batched_coordinates(rows)[0]
        out = []
        for band in self.options.batch_index(
                len(coords), batch_size=self.options.prediction_batch_size):
            x = _tf.constant(coords[band], _tf.float64)
            out.append(_np.asarray(root.propagate(x)[0]))
        return _np.concatenate(out, axis=0)

    def expert_weights(self, container: "_data._SpatialData | None" = None
                       ) -> _types.FloatArray:
        """Each location's weight for each expert, as the model blends them.

        One sweep, an expert at a time, so that memory holds one expert's
        computation whatever their number: at every location the expert's
        explained variance gives its raw weight, the raw weights are
        normalized over the experts as the prediction normalizes them, and
        averaged over the outputs of every GP node on the expert's input. A
        node that reads another reads, in the sweep, what the one expert
        alone gives below it -- which is the blend wherever that expert
        carries weight.

        Parameters
        ----------
        container
            The locations, the training data by default.

        Returns
        -------
        ndarray
            Of shape `(n, n_experts)`, rows summing to one -- on a network
            of several inputs, every input's experts side by side in the
            network's order, each input's summing to one.
        """
        if container is None:
            # a copy: the table held between calls is the model's own
            return self._training_weights()["table"].copy()
        return self._weight_table(container)

    def _fixed_weights(self):
        """Whether the experts are weighted by their fixed weights
        (`GPOptions.expert_weights="coverage"`)."""
        return self._expert_weights() == "coverage"

    def _fixed_table(self, container, rows=None, centres=False):
        """The fixed weights at `rows` of `container` (every row of a
        block's sub-blocks, or with `centres` the locations themselves), every
        input's experts side by side, `(rows,
        experts)` -- under the balanced blend their squares, the share of
        the variance, so that a row sums to one either way. Read at the
        locations' own coordinates, in bands of as many rows as a batch's
        coverage, `[experts, rows, inducing points]`, holds at the
        prediction's batch size."""
        rows = _np.arange(container.n_data) if rows is None else rows
        coords = container.coordinates[rows] if centres             else container.get_batched_coordinates(rows)[0]
        network = _latent.network
        blocks = []
        with self._propagation():
            balanced = network._EXPERT_BLEND == "balanced"
            for root, _, count in self._expert_blocks():
                size = max(1, self.options.prediction_batch_size // count)
                parts = []
                for band in self.options.batch_index(len(coords),
                                                     batch_size=size):
                    weights = _np.asarray(network._fixed_weights(
                        root, _tf.constant(coords[band], _tf.float64),
                        tuple(range(count)))).T
                    parts.append(weights ** 2 if balanced else weights)
                blocks.append(_np.concatenate(parts, axis=0)
                              if parts else _np.zeros([0, count]))
        return _np.concatenate(blocks, axis=1)

    def _weight_table(self, container):
        """The body of :meth:`expert_weights`, for any container."""
        if self._fixed_weights():
            return self._fixed_table(container)
        _, gp = self._expert_structure()
        # every container holding locations is point-based
        data = _cast("_data.containers._PointBased", container)
        n_rows = data.n_data
        # an expert at a time: its rows cost one expert's memory, where a
        # prediction's carry every expert's (32 times fewer rows a band on
        # the GeoScape network, each band a refresh of the expert's nodes)
        band_rows = self._prediction_rows(one_expert=True)
        bands = self.options.batch_index(n_rows, batch_size=band_rows)
        blocks = []
        # under the model's setting: a prediction by expert asks for the
        # weights outside any, and the sweep traced under the module's
        # defaults (the consensus and marginal rules) until 0.9.12
        with self._propagation(rows=band_rows):
            for root, _, count in self._expert_blocks():
                nodes = gp[id(root)]
                n_out = sum(n.size for n in nodes)
                raw = _np.zeros([n_rows, count, n_out])
                # one trace for every expert, the expert in the input's
                # single slot: run eagerly, the sweep issued millions of
                # small ops one at a time (6.2 million on a GeoScape network
                # of three GP nodes reading a GPWalk, 260-415 s an epoch of
                # train_by_expert)
                sweep = self._weight_sweep(root, nodes)
                ids, filled = self._slot_variables(root, 1)
                filled.assign([1.0])
                for j in range(count):
                    ids.assign([j])
                    for band in bands:
                        rows = _np.arange(n_rows)[band]
                        coords, _ = data.get_batched_coordinates(rows)
                        variance, _ = data.get_batched_variance(rows)
                        var = _np.asarray(sweep(
                            _tf.constant(coords, _tf.float64),
                            _tf.constant(variance, _tf.float64)))
                        raw[band, j, :] = (1 - var) / (var + 1e-6) + 1e-6
                weights = raw / raw.sum(axis=1, keepdims=True)
                blocks.append(weights.mean(axis=2))
        return _np.concatenate(blocks, axis=1)

    def _weights_fingerprint(self):
        """What the training data's weight table depends on, as a digest:
        every parameter's value, the data's locations, their variance and
        which rows are measured, and the setting the sweep runs under."""
        digest = _hashlib.blake2b(digest_size=16)
        for parameter in self.all_parameters:
            digest.update(_np.ascontiguousarray(
                parameter.variable.numpy()).tobytes())
        data = _cast("_data.containers._PointBased", self.data)
        rows = _np.arange(data.n_data)
        for array in (*data.get_batched_coordinates(rows)[:1],
                      data.get_batched_variance(rows)[0], self.has_value):
            digest.update(_np.ascontiguousarray(array).tobytes())
        setting = _dataclasses.replace(self._setting(), rows=0, qmc=False)
        digest.update(repr((setting, self.options.jitter)).encode())
        return digest.digest()

    def _training_weights(self):
        """The training data's weight table and what is read off it alone,
        held between calls while :meth:`_weights_fingerprint` stays the
        same: `table`, `measured` (the rows holding any measurement),
        `overlap` (the measured weights' `w.T @ w`) and `trees`, a KD-tree
        of the data in each input's transformed space, built when first
        asked for. The sweep behind the table takes 29 s on a GPU and 70 s
        on a CPU on a 32-expert network, and every prediction or refinement
        pass by expert asked for it afresh."""
        fingerprint = self._weights_fingerprint()
        held = self.__dict__.get("_held_weights")
        if held is not None and held["fingerprint"] == fingerprint:
            return held
        table = self._weight_table(self.data)
        measured = _np.any(self.has_value > 0, axis=1)
        w = table * measured[:, None]
        held = dict(fingerprint=fingerprint, table=table, measured=measured,
                    overlap=w.T @ w, trees={})
        self.__dict__["_held_weights"] = held
        return held

    def _data_tree(self, root):
        """The KD-tree of the training data in `root`'s transformed
        space, held with the weight table."""
        trees = self._training_weights()["trees"]
        if id(root) not in trees:
            trees[id(root)] = _spatial.cKDTree(
                self._transformed(self.data, root=root))
        return trees[id(root)]

    def _weight_sweep(self, root, nodes):
        """The traced pass of `expert_weights` for one input: its GP
        `nodes` refreshed and read at a band of rows for the expert in the
        input's single slot (`_slot_variables(root, 1)`), each node's
        variance as columns, `(rows, outputs)`. Kept on the model per input
        and per setting, which is read at trace time."""
        network = _latent.network
        key = (id(root), network._current(), self.options.jitter)
        sweeps = self.__dict__.setdefault("_weight_sweeps", {})
        if key in sweeps:
            return sweeps[key]
        ids, filled = self._slot_variables(root, 1)
        jitter = self.options.jitter

        @_tf.function
        def sweep(x, x_var):
            with network.expert_slots(
                    {root: network._Slots(1, ids, filled)}):
                for node in nodes:
                    node.refresh(jitter)
                columns = []
                for node in nodes:
                    _, var = node.interpolate(
                        *node.parent.propagate(x, x_var))
                    columns.append(_tf.transpose(var))
            return _tf.concat(columns, axis=1)

        sweeps[key] = sweep
        return sweep

    @staticmethod
    def _expert_sets(overlap, coverage, blocks):
        """Each expert's active sets, one per input: the experts of that
        input holding `coverage` of the weight the expert's ground carries,
        `overlap[g, h]` being the weight expert `h` has where expert `g`
        has it (the data's weights, multiplied and summed); an expert is in
        its own set. Returns the sets, as tuples of local indices per input,
        and the largest share any of them leaves out."""
        sets, dropped = [], []
        for g in range(overlap.shape[0]):
            per_input, worst = [], 0.0
            for _, start, count in blocks:
                row = overlap[g, start:start + count]
                order = _np.argsort(-row)
                share = _np.cumsum(row[order]) / row.sum()
                n = int(_np.searchsorted(share, coverage)) + 1
                keep = set(order[:n].tolist())
                if start <= g < start + count:
                    keep.add(g - start)
                keep = tuple(sorted(keep))
                per_input.append(keep)
                worst = max(worst, 1.0 - row[list(keep)].sum() / row.sum())
            sets.append(tuple(per_input))
            dropped.append(worst)
        return sets, _np.asarray(dropped)

    def _expert_plan(self, coverage, sets=None):
        """The weight table of the training data, and from it each expert's
        batch distribution, active sets and shares of the KL terms. Given
        `sets`, the active sets are kept and only the share of weight each
        leaves out is measured afresh."""
        blocks = self._expert_blocks()
        held = self._training_weights()
        table, measured, overlap =             held["table"], held["measured"], held["overlap"]
        total = (table * measured[:, None]).sum(axis=0)
        formed, dropped = self._expert_sets(overlap, coverage, blocks)
        if sets is None:
            sets = formed
        else:
            dropped = _np.asarray([
                max(1.0 - overlap[g, start:start + count][list(s)].sum()
                    / overlap[g, start:start + count].sum()
                    for s, (_, start, count) in zip(per_input, blocks))
                for g, per_input in enumerate(sets)])
        # each expert's KL split among the batches it is active on, by the
        # weight it carries there, so an epoch counts it once
        carried = _np.zeros_like(overlap)
        for g, per_input in enumerate(sets):
            for s, (_, start, _) in zip(per_input, blocks):
                columns = [start + k for k in s]
                carried[g, columns] = overlap[g, columns]
        shares = carried / carried.sum(axis=0, keepdims=True)
        return dict(table=table, measured=measured, total=total,
                    sets=sets, dropped=dropped, shares=shares,
                    blocks=blocks)

    @staticmethod
    def _partition(table, rows, order, rng, coverage, blocks,
                   quotas="equal"):
        """An epoch's batches under `sampling="partition"`: the experts, in
        `order`, each draw their share of the rows still unused this epoch,
        by their weight and without replacement, so that the batches split
        the rows and every row is read once. A row an expert's quota leaves
        behind falls to a later expert's batch. The shares are equal, or
        under `quotas="weight"` proportional to the weight each expert
        carries over the rows. Each batch's active sets are formed from the
        rows it drew: on each input, the experts holding `coverage` of the
        weight the batch carries, its own expert always. Returns, per batch,
        the expert, the rows, the sets, each row's share of weight its sets
        hold (the least over the inputs), the mean weight the rows have for
        the expert and the share of the expert's KL the batch carries."""
        left = _np.ones(len(rows), dtype=bool)
        order = _np.asarray(order)
        if quotas == "weight":
            mass = table[rows][:, order].sum(axis=0)
            exact = mass / mass.sum() * len(rows)
            counts = _np.floor(exact).astype(int)
            # the rows rounding leaves over go to the largest remainders
            short = len(rows) - counts.sum()
            counts[_np.argsort(counts - exact)[:short]] += 1
        else:
            counts = [len(part) for part in
                      _np.array_split(_np.arange(len(rows)), len(order))]
        batches = []
        for g, quota in zip(order, counts):
            available = _np.flatnonzero(left)
            weight = table[rows[available], g]
            if _np.count_nonzero(weight) < quota:
                # fixed weights are zero away from an expert: the quota is
                # filled from the rows it has no weight for, which its
                # batch's sets compute with their own experts, so that
                # every row is still read once an epoch
                weight = weight + 1e-12 * max(weight.sum(), 1.0) \
                    / len(weight)
            pick = available[rng.choice(len(available), quota, replace=False,
                                        p=weight / weight.sum())]
            left[pick] = False
            batches.append(VGPNetwork._batch(
                table, rows[pick], g, coverage, blocks,
                1.0 / _np.sum(order == g)))
        return batches

    @staticmethod
    def _assignment(table, rows, rng, coverage, blocks, target):
        """An epoch's batches under `sampling="assignment"`: every row draws
        one expert from its own weights, so that a row lands in an expert's
        batch with the probability its weight for the expert gives, and is
        read once. An expert's rows are split into as many batches as
        `target` rows each makes, rounded, at least one, so that a crowded
        expert steps more often; an expert that drew no rows takes no step,
        and its KL is left out of the epoch. The batches come in a random
        order, as `_partition` returns them."""
        weight = table[rows]
        cumulative = _np.cumsum(weight, axis=1)
        drawn = rng.random(len(rows)) * cumulative[:, -1]
        chosen = _np.minimum((cumulative < drawn[:, None]).sum(axis=1),
                             weight.shape[1] - 1)
        batches = []
        for g in _np.unique(chosen):
            mine = rows[rng.permutation(_np.flatnonzero(chosen == g))]
            k = max(1, int(round(len(mine) / target)))
            batches.extend(VGPNetwork._batch(table, part, g, coverage,
                                             blocks, 1.0 / k)
                           for part in _np.array_split(mine, k))
        return [batches[i] for i in rng.permutation(len(batches))]

    @staticmethod
    def _batch(table, idx, g, coverage, blocks, kl):
        """Expert `g`'s batch of rows `idx` under a partition or an
        assignment: on each input, the active experts are those holding
        `coverage` of the weight the batch carries, its own expert always.
        `kl` is the share of the expert's KL the batch carries."""
        sets, cover = [], []
        for _, start, count in blocks:
            block = table[idx, start:start + count]
            carried = block.sum(axis=0)
            ranked = _np.argsort(-carried)
            share = _np.cumsum(carried[ranked]) / carried.sum()
            keep = set(ranked[:int(_np.searchsorted(share, coverage)) + 1]
                       .tolist())
            if start <= g < start + count:
                keep.add(int(g - start))
            keep = tuple(sorted(keep))
            sets.append(keep)
            cover.append(block[:, list(keep)].sum(axis=1))
        return dict(expert=int(g), rows=idx, sets=tuple(sets),
                    cover=_np.min(cover, axis=0),
                    own=float(table[idx, g].mean()), kl=kl)

    @staticmethod
    def _active_shares(table, batches, blocks):
        """Under `stepping="active"`: each expert's KL shared among the
        epoch's batches it is active on, by the weight it carries in each,
        so that an epoch counts it once. Returns, per batch, an array per
        input over its active experts."""
        carried = []
        total = _np.zeros(table.shape[1])
        for b in batches:
            per_input = []
            for s, (_, start, _) in zip(b["sets"], blocks):
                columns = [start + k for k in s]
                weight = table[b["rows"]][:, columns].sum(axis=0)
                total[columns] += weight
                per_input.append((columns, weight))
            carried.append(per_input)
        return [[weight / total[columns] for columns, weight in per_input]
                for per_input in carried]

    @staticmethod
    def _expert_adam():
        """The optimizer training by expert gives the shared parameters (and
        each expert, on the path that traces a step per set): `train_svi`'s
        rate, decaying 0.999 a step, with AMSGrad."""
        return _tf.keras.optimizers.Adam(
            _tf.keras.optimizers.schedules.ExponentialDecay(1e-2, 1, 0.999),
            amsgrad=True)

    def _by_expert_state(self, roots, gp, slots, decay="steps"):
        """What training by expert keeps between calls -- the optimizers,
        the batch generator, the active sets, the stopping rule -- made
        afresh when the trained parameters or the path change, and dropped
        by new data or a reset optimizer. The working copy and the traced
        steps outlive it, on the model."""
        local_ids = set()
        local = []
        for root in roots:
            for k in range(root.n_experts):
                variables = []
                for node in gp[id(root)]:
                    for name in ("alpha_white_%d", "delta_%d", "bias_%d"):
                        parameter = node.parameters[name % k]
                        local_ids.add(id(parameter.variable))
                        if not parameter.fixed:
                            variables.append(parameter.variable)
                local.append(variables)
        shared = [v for v in self.get_unfixed_variables()
                  if id(v) not in local_ids]
        key = (bool(slots), tuple(id(v) for vs in local for v in vs),
               tuple(id(v) for v in shared), decay)
        state = self.__dict__.get("_by_expert")
        if state is not None and state["key"] == key:
            # read afresh, so that a lowered tolerance trains on
            state["converged"].tolerance = \
                self.options.training_tolerance or 0.0
            return state
        held = {id(v) for v in shared}
        state = dict(
            key=key, local=local, shared=shared,
            shared_parameters=[pr for pr in self._all_parameters
                               if id(pr.variable) in held],
            shared_optimizer=self._expert_adam(),
            # the steps train_svi would have taken by now, which sets both
            # rates under decay="epochs"
            clock=_tf.Variable(0.0, dtype=_tf.float64, trainable=False),
            rng=_np.random.default_rng(self.options.seed),
            converged=_Convergence(self.options.training_tolerance),
            sets=None)
        if decay == "epochs":
            # the shared parameters on train_svi's clock too: on their own
            # steps, one an epoch, they kept moving at the full rate while
            # the experts' had decayed to nothing, and the fit went back
            clock = state["clock"]
            state["shared_optimizer"] = _tf.keras.optimizers.Adam(
                lambda: 1e-2 * _tf.pow(_tf.constant(0.999, _tf.float32),
                                       _tf.cast(clock, _tf.float32)),
                amsgrad=True)
        if shared:
            state["shared_optimizer"].build(shared)
        if slots:
            store = self._expert_store(roots, gp)
            for name, entry in store.items():
                if isinstance(name, tuple):
                    entry.assign(_tf.zeros_like(entry))
                    continue
                for kind in ("alpha", "delta", "bias"):
                    for prefix in ("m_", "v_", "vh_"):
                        moment = entry[prefix + kind]
                        moment.assign(_tf.zeros_like(moment))
            state["store"] = store
        else:
            optimizers = [self._expert_adam() for _ in local]
            for optimizer, variables in zip(optimizers, local):
                optimizer.build(variables)
            state.update(optimizers=optimizers, steps={})
        self._by_expert = state
        return state

    def _expert_store(self, roots, gp):
        """The working copy training by expert steps under slots: each GP
        node's `alpha_white`, `delta` and `bias` as raw values stacked over
        its input's experts and padded, one padding expert after the last,
        beside their bounds, which experts may move them, and AMSGrad's
        moments; and each expert's step count, per input (`("t", id)`).
        Keyed by the nodes' ids: two trees may number their nodes alike.
        Made once per model, so that the traced steps reading it stay valid;
        `_sync_expert_store` fills it from the parameters and writes it
        back."""
        store = self.__dict__.get("_expert_store_vars")
        if store is not None:
            return store
        store = {}
        for root in roots:
            n_experts = root.n_experts
            m = max(root.n_ip)
            store[("t", id(root))] = _tf.Variable(
                _np.zeros(n_experts + 1), trainable=False, dtype=_tf.float64)
            for node in gp[id(root)]:
                shapes = dict(alpha=[n_experts + 1, node.size, m, 1],
                              delta=[n_experts + 1, node.size, m],
                              bias=[n_experts + 1])
                entry = {}
                for kind, shape in shapes.items():
                    entry[kind] = _tf.Variable(_np.zeros(shape),
                                               dtype=_tf.float64)
                    for prefix in ("m_", "v_", "vh_", "lo_", "hi_"):
                        entry[prefix + kind] = _tf.Variable(
                            _np.zeros(shape), trainable=False,
                            dtype=_tf.float64)
                    entry["free_" + kind] = _tf.Variable(
                        _np.zeros(n_experts + 1), trainable=False,
                        dtype=_tf.float64)
                store[id(node)] = entry
        self._expert_store_vars = store
        return store

    @staticmethod
    def _sync_expert_store(roots, gp, store, back=False):
        """Fills the working copy from the parameters -- values, bounds and
        which experts may move -- or, with `back`, writes it into them."""
        names = (("alpha", "alpha_white_%d"), ("delta", "delta_%d"),
                 ("bias", "bias_%d"))
        for root in roots:
            for node in gp[id(root)]:
                entry = store[id(node)]
                for kind, name in names:
                    if back:
                        values = entry[kind].numpy()
                        for i, n in enumerate(root.n_ip):
                            value = values[i] if kind == "bias" \
                                else values[i, :, :n]
                            node.parameters[name % i].variable.assign(value)
                        continue
                    value = _np.zeros(entry[kind].shape)
                    lo, hi = _np.zeros_like(value), _np.zeros_like(value)
                    free = _np.zeros(root.n_experts + 1)
                    for i, n in enumerate(root.n_ip):
                        parameter = node.parameters[name % i]
                        at = i if kind == "bias" \
                            else (i, slice(None), slice(0, n))
                        value[at] = parameter.variable.numpy()
                        lo[at] = parameter.min_transformed.numpy()
                        hi[at] = parameter.max_transformed.numpy()
                        free[i] = 0.0 if parameter.fixed else 1.0
                    entry[kind].assign(value)
                    entry["lo_" + kind].assign(lo)
                    entry["hi_" + kind].assign(hi)
                    entry["free_" + kind].assign(free)

    @staticmethod
    def _expert_amsgrad(store, names, steps, ids, mask, grads, clock=None):
        """One step on the slots' rows of one input's working copy: Keras'
        Adam with `amsgrad=True` at a rate decaying 0.999 a step, the steps
        counted per expert (`steps`) as each expert's own optimizer would
        count them -- or, given a `clock`, as many as `train_svi` would have
        taken by now. A row in an empty slot, or one whose parameter is
        fixed, keeps what it holds; a padded entry has no gradient, and
        stays where it is."""
        t = _tf.gather(steps, ids)
        decayed = t if clock is None else clock + 0.0 * t
        # the rate and the betas raised to the step in single precision,
        # as Keras computes them: in double precision the steps come out
        # 6.7e-6 longer, and the two paths drift apart
        rate = _tf.cast(_tf.constant(1e-2, _tf.float32) * _tf.pow(
            _tf.constant(0.999, _tf.float32),
            _tf.cast(decayed, _tf.float32)), _tf.float64)
        step = t + 1.0
        beta_1 = _tf.cast(_tf.constant(0.9, _tf.float32), _tf.float64)
        beta_2 = _tf.cast(_tf.constant(0.999, _tf.float32), _tf.float64)
        alpha = rate * _tf.sqrt(1.0 - _tf.pow(beta_2, step)) \
            / (1.0 - _tf.pow(beta_1, step))
        index = ids[:, None]
        grads = iter(grads)
        for name in names:
            entry = store[name]
            for kind in ("alpha", "delta", "bias"):
                grad = next(grads)
                variable = entry[kind]
                if grad is None:
                    grad = _tf.zeros_like(variable)
                grad = _tf.gather(_tf.convert_to_tensor(grad), ids)
                shape = [-1] + [1] * (len(variable.shape) - 1)
                moving = _tf.reshape(
                    mask * _tf.gather(entry["free_" + kind], ids), shape) > 0
                x0 = _tf.gather(variable, ids)
                m0 = _tf.gather(entry["m_" + kind], ids)
                v0 = _tf.gather(entry["v_" + kind], ids)
                vh0 = _tf.gather(entry["vh_" + kind], ids)
                m1 = m0 + (grad - m0) * (1.0 - 0.9)
                v1 = v0 + (_tf.square(grad) - v0) * (1.0 - 0.999)
                vh1 = _tf.maximum(vh0, v1)
                x1 = x0 - m1 * _tf.reshape(alpha, shape) \
                    / (_tf.sqrt(vh1) + 1e-7)
                x1 = _tf.clip_by_value(
                    x1, _tf.gather(entry["lo_" + kind], ids),
                    _tf.gather(entry["hi_" + kind], ids))
                for target, new, old in ((variable, x1, x0),
                                         (entry["m_" + kind], m1, m0),
                                         (entry["v_" + kind], v1, v0),
                                         (entry["vh_" + kind], vh1, vh0)):
                    target.scatter_nd_update(index,
                                             _tf.where(moving, new, old))
        steps.scatter_nd_update(index, t + mask)

    def train_by_expert(self, epochs: int = 10,
                        batch_size: "int | None" = None,
                        coverage: float = 0.99,
                        global_update: str = "epoch",
                        weights_every: int = 1,
                        visits: int = 1,
                        slots: bool = True,
                        decay: str = "steps",
                        sampling: str = "assignment",
                        quotas: str = "equal",
                        stepping: str = "active"
                        ) -> "dict[str, _Any]":
        """Train an expert at a time, so memory does not grow with their
        number.

        Each epoch every data row draws one expert from its own weights, so
        that a row lands in an expert's batch with the probability its
        weight for the expert gives and is read once an epoch. An expert's
        rows are split into batches of about N / (J x `visits`) rows, so a
        crowded expert takes more of them, and the batches come in a random
        order. The experts active on a batch -- on each input, those holding
        `coverage` of the weight the batch carries, its own expert always --
        are the only ones computed, and each takes a step on the batch's
        bound: its data term as it stands, less each active expert's share
        of its KL divergence, shared among the batches the expert is active
        on by the weight it carries in each, and a share of the priors. An
        epoch's batches add up to the bound. A network on several inputs
        assigns each row to one expert among every input's.

        Under `sampling="replacement"` an epoch is `visits` rounds instead,
        each visiting every expert once in an order of its own: for expert
        `j` a batch of `batch_size` rows is drawn with probability
        proportional to their weight for `j`, and the batch's data term is
        `W_j` times its mean log-likelihood, `W_j` the expert's total weight,
        over the number of inputs, so that the experts' terms add up to the
        whole data term over an epoch in expectation. Under
        `sampling="partition"` the experts, in a random order, each draw
        their share of the rows still unused -- by their weight, without
        replacement -- so that a row a dense expert's quota leaves behind
        falls to a later expert's batch. Under either split of the rows,
        `stepping="own"` steps the batch's own expert alone, its KL counted
        whole in its own batches.

        Under `options.training_tolerance` training stops once the epochs'
        bound settles, as `train_svi`'s does, and a call made after that
        takes no step.

        Parameters
        ----------
        epochs
            Number of epochs.
        batch_size
            Rows per batch under `sampling="replacement"`,
            `options.training_batch_size` by default; the other samplings
            size their batches from `visits`.
        coverage
            The share of a batch's expert weight its active experts hold;
            the rest are left out of its blend.
        global_update
            How the parameters every expert shares step: `"batch"` on each
            batch's gradient; `"round"` once a round, on the gradients
            added up over it; `"epoch"` once an epoch.
        weights_every
            Epochs between sweeps of the weight table, which sets the batch
            distributions, the KL shares and, in slots, the active sets;
            without slots the sets are formed from the first sweep and kept.
        visits
            About how many batches an expert takes an epoch: under an
            assignment or a partition the batches hold N / (J x `visits`)
            rows; under `"replacement"` the rounds per epoch, which with
            `batch_size` divided by as much read as many rows in `visits`
            times the steps.
        slots
            Compute the active experts in as many slots as the largest set
            holds, so that one traced step serves every set; `False` traces
            a step per set.
        decay
            How the learning rates decay, 0.999 a step: `"steps"` counts
            each expert's own steps and the shared parameters' own, as an
            optimizer of their own would; `"epochs"` counts, for both, the
            steps `train_svi` would have taken by the same point, batches
            of `options.training_batch_size` over the whole data an epoch,
            so that the two decay together as they do there. Each expert
            steps on every batch whose set it is in and the shared
            parameters as `global_update` says, so on their own counts the
            first falls faster than `train_svi`'s rate and the second
            slower; on `train_svi`'s count both have decayed before
            training by expert, which needs more epochs, has converged.
            `"epochs"` needs slots.
        sampling
            `"assignment"` has each row choose its expert, an epoch as many
            batches as the experts' rows make, and no rounds for
            `global_update="round"`; `"replacement"` draws each expert's
            batch from every row; `"partition"` has the experts split the
            rows among themselves, as above.
        quotas
            Under `"partition"`, how many rows each expert draws: `"equal"`
            shares, or by `"weight"`, each expert's share of the weight the
            rows carry, so that a dense expert leaves fewer rows behind.
        stepping
            Under `"partition"` or `"assignment"`, which experts step on a
            batch: its `"own"` expert alone, its KL counted whole in its
            own batches, or every `"active"` one, each expert's KL shared
            among the batches it is active on by the weight it carries
            there.

        Returns
        -------
        dict
            The run's record: the bound per epoch, seconds per epoch, the
            active sets (on a network of several inputs, one per input
            for each expert), the weight they drop, and the traces the
            steps took; under `"partition"` and `"assignment"` also, per
            epoch, the batches, the fewest and most an expert stepped on,
            the active sets' sizes, the fewest and most rows a batch drew,
            the share of each row's weight its batch's sets hold, and the
            weight the first and the last quarter of the batches have for
            their own expert.
        """
        if global_update not in ("batch", "round", "epoch"):
            raise ValueError("global_update is 'batch', 'round' or 'epoch', "
                             "got %r" % (global_update,))
        self._check_tails()
        if decay not in ("steps", "epochs"):
            raise ValueError("decay is 'steps' or 'epochs', got %r"
                             % (decay,))
        if decay == "epochs" and not slots:
            raise ValueError("decay='epochs' needs slots: without, each "
                             "expert's optimizer keeps its own schedule")
        if sampling not in ("replacement", "partition", "assignment"):
            raise ValueError("sampling is 'replacement', 'partition' or "
                             "'assignment', got %r" % (sampling,))
        if quotas not in ("equal", "weight"):
            raise ValueError("quotas is 'equal' or 'weight', got %r"
                             % (quotas,))
        if stepping not in ("own", "active"):
            raise ValueError("stepping is 'own' or 'active', got %r"
                             % (stepping,))
        assignment = sampling == "assignment"
        if assignment and global_update == "round":
            raise ValueError("sampling='assignment' has no rounds; "
                             "global_update is 'batch' or 'epoch'")
        # the rows split among the batches, the batch's own expert stepping
        partition = sampling != "replacement"
        network = _latent.network
        roots, gp = self._expert_structure()
        n_experts = sum(count for _, _, count in self._expert_blocks())
        batch_size = batch_size or self.options.training_batch_size
        state = self._by_expert_state(roots, gp, slots, decay)

        def readable(sets):
            # one input: its set alone, as a single-input record reads
            return sets if sets is None or len(roots) > 1 \
                else [s[0] for s in sets]

        record: "dict[str, _Any]" = dict(
            bound=[], seconds=[], subsets=readable(state["sets"]),
            dropped=None, traces=0, partition=[])
        if state["converged"].settled():
            if self.options.verbose:
                print("The bound has settled; nothing to train.")
            return record
        local, shared = state["local"], state["shared"]
        rng = state["rng"]
        nodes = self._nodes()
        # the nodes whose KL is a term per expert, shared out among the
        # batches each expert is active on: the GP nodes and the walks
        per_expert = {
            id(r): [n for n in nodes if getattr(n, "root", None) is r
                    and isinstance(n, (network.BasicGP, network.GPWalk))]
            for r in roots}
        held = {id(n) for ns in per_expert.values() for n in ns}
        others = [n for n in nodes if id(n) not in held]
        names = {id(r): [id(node) for node in gp[id(r)]] for r in roots}
        # the batches of an epoch, among which the KL of the rest and the
        # priors are shared out (`n_batches`: under an assignment the count
        # changes from epoch to epoch); every row's weights sum to one per
        # input
        per_epoch = n_experts * visits
        n_inputs = len(roots)

        def objective(x, y, has_value, censoring, x_var, scale, shares,
                      n_batches, support=None):
            self._refresh(self.options.jitter)
            data = self._data_log_lik(
                x, y, has_value, self._training_inputs(data_inputs=False),
                x_var=x_var, samples=self.options.training_samples,
                seed=self._training_seed(), censoring=censoring,
                support=support)
            kl = _tf.constant(0.0, _tf.float64)
            for root, share in zip(roots, shares):
                for node in per_expert[id(root)]:
                    terms = node.expert_kl_terms()
                    if isinstance(terms, list):
                        terms = _tf.stack(terms)
                    kl = kl + _tf.reduce_sum(terms * share)
            for node in others:
                kl = kl + node.kl_divergence() / n_batches
            return scale * data - kl + self.log_prior() / n_batches

        def slot_step(sizes):
            # kept on the model across calls: one trace serves every set of
            # experts, and a trace with gradients is never given back
            steps = self.__dict__.setdefault("_expert_steps", {})
            key = (sizes, visits, state["key"][2], decay)
            if key in steps:
                return steps[key]
            store = state["store"]
            stacks = {n: (store[n]["alpha"], store[n]["delta"],
                          store[n]["bias"])
                      for r in roots for n in names[id(r)]}
            copies = [store[n][k] for r in roots for n in names[id(r)]
                      for k in ("alpha", "delta", "bias")]

            @_tf.function(reduce_retracing=True)
            def step(ids, mask, moving, x, y, has_value, censoring, x_var,
                     scale, shares, n_batches, clock, support=None):
                context = {root: network._Slots(size, i, m, stacks)
                           for root, size, i, m in zip(roots, sizes, ids,
                                                       mask)}
                with network.expert_slots(context):
                    with _tf.GradientTape() as tape:
                        # negated inside the tape, which records only what
                        # is computed under it
                        loss = - objective(x, y, has_value, censoring,
                                           x_var, scale, shares, n_batches,
                                           support)
                    grads = tape.gradient(loss, copies + shared)
                start = 0
                # the slots that step: every active expert, or the batch's
                # own alone under a partition
                for root, i, m in zip(roots, ids, moving):
                    count = 3 * len(names[id(root)])
                    self._expert_amsgrad(
                        store, names[id(root)], store[("t", id(root))], i,
                        m, grads[start:start + count],
                        None if decay == "steps" else clock)
                    start += count
                shared_grads = [
                    _tf.zeros_like(v) if g is None
                    else _tf.convert_to_tensor(g)
                    for g, v in zip(grads[len(copies):], shared)]
                return - loss, shared_grads

            steps[key] = step
            return step

        def set_step(sets, own=None):
            key = (sets, visits, own)
            if key in state["steps"]:
                return state["steps"][key]
            experts = [start + k for s, (_, start, _) in
                       zip(sets, plan["blocks"]) for k in s]
            if own is not None:
                experts = [own]
            variables = [v for g in experts for v in local[g]]
            counts = [len(local[g]) for g in experts]
            optimizers = state["optimizers"]

            @_tf.function(reduce_retracing=True)
            def step(x, y, has_value, censoring, x_var, scale, shares,
                     n_batches, support=None):
                with _tf.GradientTape() as tape:
                    loss = - objective(x, y, has_value, censoring, x_var,
                                       scale, shares, n_batches, support)
                grads = tape.gradient(loss, variables + shared)
                grads = [_tf.zeros_like(v) if g is None else g
                         for g, v in zip(grads, variables + shared)]
                start = 0
                for g, count in zip(experts, counts):
                    optimizers[g].apply_gradients(zip(
                        grads[start:start + count],
                        variables[start:start + count]))
                    start += count
                return - loss, grads[len(variables):]

            state["steps"][key] = step
            return step

        converged = state["converged"]
        store = state.get("store")
        state.setdefault("batches", 0)
        svi_steps = self.data.n_data / self.options.training_batch_size
        used = {}
        plan: "dict[str, _Any]" = {}
        rows = _np.zeros(0, int)
        sizes: "tuple[int, ...]" = ()
        done = 0
        epoch_bound = None
        try:
            if slots:
                self._sync_expert_store(roots, gp, store)
            with self._training_memory(
                    "an expert's batch",
                    "pass a smaller batch_size" if sampling == "replacement"
                    else "pass a larger visits (now %d), which splits each "
                    "expert's rows into more, smaller batches" % visits), \
                    self._propagation(rows=batch_size), \
                    _progress.reporting(
                        "train", None if assignment else epochs * per_epoch,
                        "batch") as report:
                for epoch in range(epochs):
                    start_time = _time.perf_counter()
                    if not plan or epoch % weights_every == 0:
                        if slots:
                            # the sweep reads the parameters
                            self._sync_expert_store(roots, gp, store,
                                                    back=True)
                        # in slots the active sets are formed afresh with
                        # every weight table, and follow the weights as the
                        # ranges grow; the slots only ever widen, since a
                        # new number of them is a new trace. On the path
                        # tracing a step per set they are formed once and
                        # kept: re-formed, a 16-expert run traced 76 steps
                        # and grew 6.6 GB
                        plan = self._expert_plan(
                            coverage, None if slots else state["sets"])
                        state["sets"] = plan["sets"]
                        rows = _np.flatnonzero(plan["measured"])
                        if not partition:
                            widest = [max(len(sets[r])
                                          for sets in plan["sets"])
                                      for r in range(n_inputs)]
                            previous = state.get("sizes") or [0] * n_inputs
                            state["sizes"] = sizes = tuple(
                                max(a, b) for a, b in zip(previous, widest))
                        record["subsets"] = readable(plan["sets"])
                        record["dropped"] = plan["dropped"]
                    total = 0.0
                    summed = None
                    if assignment:
                        batches = self._assignment(
                            plan["table"], rows, rng, coverage,
                            plan["blocks"], len(rows) / per_epoch)
                        order = [b["expert"] for b in batches]
                    else:
                        order = _np.concatenate([rng.permutation(n_experts)
                                                 for _ in range(visits)])
                    if sampling == "partition":
                        batches = self._partition(
                            plan["table"], rows, order, rng, coverage,
                            plan["blocks"], quotas)
                    n_batches = _tf.constant(float(len(order)),
                                             _tf.float64)
                    # an assignment draws each epoch's count, so the total
                    # is this epoch's count over the epochs left, revised
                    # every epoch (GeoScape's item 42)
                    counted = {"total": done + len(order) * (epochs - epoch)} \
                        if assignment else {}
                    if partition:
                        widest = [max(len(b["sets"][r]) for b in batches)
                                  for r in range(n_inputs)]
                        previous = state.get("sizes") or [0] * n_inputs
                        state["sizes"] = sizes = tuple(
                            max(a, b) for a, b in zip(previous, widest))
                        quarter = max(1, len(batches) // 4)
                        cover = _np.concatenate([b["cover"] for b in batches])
                        if stepping == "active":
                            active = self._active_shares(
                                plan["table"], batches, plan["blocks"])
                            steps = _np.zeros(n_experts, int)
                            for b in batches:
                                for s, (_, start, _) in zip(b["sets"],
                                                            plan["blocks"]):
                                    steps[[start + k for k in s]] += 1
                        else:
                            steps = _np.bincount(order, minlength=n_experts)
                        record["partition"].append(dict(
                            batches=len(batches),
                            steps=[int(steps.min()), int(steps.max())],
                            set_mean=[float(_np.mean(
                                [len(b["sets"][r]) for b in batches]))
                                for r in range(n_inputs)],
                            set_max=list(widest),
                            rows=[min(len(b["rows"]) for b in batches),
                                  max(len(b["rows"]) for b in batches)],
                            cover_mean=float(cover.mean()),
                            cover_p01=float(_np.quantile(cover, 0.01)),
                            own_first=float(_np.mean(
                                [b["own"] for b in batches[:quarter]])),
                            own_last=float(_np.mean(
                                [b["own"] for b in batches[-quarter:]]))))
                    for position, g in enumerate(order):
                        if partition:
                            batch = batches[position]
                            idx, sets = batch["rows"], batch["sets"]
                            if stepping == "active":
                                # every active expert steps on the batch's
                                # sum, its KL shared by the weight it carries
                                shares = active[position]
                                moving = [_np.ones(len(s)) for s in sets]
                            else:
                                # the batch's own expert alone steps, and its
                                # KL is counted whole in its own batches
                                shares = [_np.asarray(
                                    [batch["kl"] if start + k == g else 0.0
                                     for k in s])
                                    for s, (_, start, _)
                                    in zip(sets, plan["blocks"])]
                                moving = [_np.asarray(
                                    [1.0 if start + k == g else 0.0
                                     for k in s])
                                    for s, (_, start, _)
                                    in zip(sets, plan["blocks"])]
                            scale = _tf.constant(1.0, _tf.float64)
                        else:
                            p = plan["table"][rows, g] \
                                / plan["table"][rows, g].sum()
                            idx = rows[rng.choice(len(rows), batch_size, p=p)]
                            sets = plan["sets"][g]
                            shares = [plan["shares"][g, [start + k for k in s]]
                                      / visits for s, (_, start, _)
                                      in zip(sets, plan["blocks"])]
                            moving = [_np.ones(len(s)) for s in sets]
                            scale = _tf.constant(
                                plan["total"][g]
                                / (batch_size * visits * n_inputs),
                                _tf.float64)
                        inputs = (
                            _tf.constant(self.data.coordinates[idx],
                                         _tf.float64),
                            _tf.constant(self.y[idx], _tf.float64),
                            _tf.constant(self.has_value[idx], _tf.float64),
                            _tf.constant(self.censoring[idx], _tf.float64),
                            _tf.constant(
                                self.data.get_batched_variance(idx)[0],
                                _tf.float64))
                        # a row rides in the batch of the expert its centre
                        # drew, its support with it (docs/support.md, D20)
                        support = self._batch_support(idx)
                        if slots:
                            pads = [size - len(s)
                                    for size, s in zip(sizes, sets)]
                            step = slot_step(sizes)
                            bound, grads = step(
                                [_tf.constant(list(s) + [r.n_experts] * pad,
                                              _tf.int32)
                                 for s, r, pad in zip(sets, roots, pads)],
                                [_tf.constant([1.0] * len(s) + [0.0] * pad,
                                              _tf.float64)
                                 for s, pad in zip(sets, pads)],
                                [_tf.constant(_np.concatenate(
                                    [m, _np.zeros(pad)]), _tf.float64)
                                 for m, pad in zip(moving, pads)],
                                *inputs, scale,
                                [_tf.constant(_np.concatenate(
                                    [share, _np.zeros(pad)]), _tf.float64)
                                 for share, pad in zip(shares, pads)],
                                n_batches,
                                # the steps train_svi would have taken
                                _tf.constant(
                                    state["batches"] * svi_steps / per_epoch,
                                    _tf.float64), support=support)
                        else:
                            with _latent.expert_subset(
                                    dict(zip(roots, sets))):
                                step = set_step(
                                    sets, int(g) if partition
                                    and stepping == "own" else None)
                                bound, grads = step(
                                    *inputs, scale,
                                    [_tf.constant(share, _tf.float64)
                                     for share in shares], n_batches,
                                    support=support)
                            for pr in self._all_parameters:
                                pr.refresh()
                        used[id(step)] = step
                        total += float(bound)
                        summed = grads if summed is None else \
                            [a + b for a, b in zip(summed, grads)]
                        if global_update == "batch" or position + 1 == len(
                                order) or (global_update == "round" and
                                           (position + 1) % n_experts == 0):
                            if shared:
                                state["clock"].assign(
                                    state["batches"] * svi_steps / per_epoch)
                                state["shared_optimizer"].apply_gradients(
                                    zip(summed, shared))
                                for pr in state["shared_parameters"]:
                                    pr.refresh()
                            summed = None
                        done += 1
                        state["batches"] += 1
                        if position + 1 == len(order):
                            # logged before the epoch's last report, so a
                            # cancel raised there leaves the epoch the
                            # caller was told of
                            self.training_log.append(total)
                            epoch_bound = total
                        report(done, bound=float(bound),
                               epoch_bound=epoch_bound, **counted)
                    record["bound"].append(total)
                    record["seconds"].append(_time.perf_counter() - start_time)
                    if self.options.verbose:
                        print("\rEpoch %d | bound: %s" % (epoch + 1, total),
                              end="")
                    if converged.stop(total):
                        if self.options.verbose:
                            print("\nStopped at epoch %d: the bound has "
                                  "settled" % (epoch + 1), end="")
                        break
        finally:
            # what training got to, cancelled or not
            if slots:
                self._sync_expert_store(roots, gp, store, back=True)
        if self.options.verbose:
            print("\n")
        record["traces"] = sum(int(f.experimental_get_tracing_count())
                               for f in used.values())
        return record

    def _slot_variables(self, root, size):
        """The Variables a prediction's cached traces read an input's slots
        from, one pair per input and number of slots, kept so that the
        traces stay valid. The ids are int64: TensorFlow keeps an int32
        Variable in host memory, which an XLA-compiled prediction on a GPU
        cannot read."""
        held = self.__dict__.setdefault("_slot_vars", {})
        key = (id(root), size)
        if key not in held:
            held[key] = (
                _tf.Variable(_np.zeros(size, _np.int64), trainable=False),
                _tf.Variable(_np.zeros(size), trainable=False,
                             dtype=_tf.float64))
        return held[key]

    def predict_by_expert(self, newdata: "_data._SpatialData",
                          n_sim: "int | None" = None,
                          coverage: float = 0.99, neighbours: int = 8,
                          include_noise: bool = True,
                          grouping: str = "home",
                          where: _types.Where = None,
                          slots: "bool | int" = True,
                          pack: bool = True) -> "dict[str, _Any]":
        """Predict with only the experts active at each location.

        The training data's expert weights are carried to the locations by
        an inverse-distance average of the `neighbours` nearest data, in
        each input's transformed space. A location's own experts, on each
        input, are those holding `coverage` of its weight, a block's the
        union over its sub-blocks. Each group of locations is predicted
        with only its experts, the rest left out of the blend.

        Under `slots` every group is computed in as many slots, on each
        input, as the largest active set training forms from the data, so
        that one traced refresh and one traced prediction serve them all and
        memory stays where training's was. A location takes its own
        experts, or its leading ones where it needs more than there are
        slots -- the weight that leaves out is in `left_out`. With `pack`,
        groups are merged wherever the experts of both fit in the slots,
        which costs nothing a padded slot would not; a location then blends
        experts beyond its own, so its answer depends, within the weight
        `coverage` leaves out, on what is predicted beside it. Without, it
        depends on the location alone.

        Without slots each group is a trace of its own, and `grouping`
        keeps them few: under `"exact"` the locations are grouped by their
        own experts; under `"home"` a location takes, on each input, the
        active set training forms for the first of its leading experts
        whose set holds `coverage` of its weight, then the union of its
        leading experts' sets, and its own only where neither does.

        Where `newdata` holds measurements, the `pit_*` and `warped_*`
        metadata are written at the locations visited, as by `predict`.

        Parameters
        ----------
        newdata
            The locations to predict. Modified in place, as by `predict`.
        n_sim
            Number of realizations, as for `predict`.
        coverage
            The share of a location's expert weight its experts must hold.
        neighbours
            Data averaged into a location's weights.
        include_noise
            As for `predict`.
        grouping
            `"home"` or `"exact"`, without slots.
        where
            The locations to predict, as for `predict`; the rest keep what
            they hold.
        slots
            Compute the groups in a fixed number of slots -- `True` for as
            many as training's largest active set on each input, or a
            number for every input, memory growing with it times
            `options.prediction_batch_size`; `False` traces one prediction
            per group.
        pack
            Under `slots`, merge groups whose experts fit the slots
            together.

        Returns
        -------
        dict
            The groups (their active experts -- on a network of several
            inputs, one set per input -- and sizes), the number of slots,
            and the largest share of weight left out at each location, NaN
            where none was predicted.
        """
        return self._predict_by_expert(newdata, n_sim, coverage, neighbours,
                                       include_noise, grouping, where, slots,
                                       pack)

    def _predict_by_expert(self, newdata, n_sim=None, coverage=0.99,
                           neighbours=8, include_noise=True, grouping="home",
                           where=None, slots: "bool | int" = True,
                           pack=True, check_measurements=True):
        """The body of :meth:`predict_by_expert`; `cross_validate` calls it
        with the check off, taking its own at its own node count."""
        mask = _where_mask(newdata, where)
        groups, entered, sizes, left_out = self._expert_groups(
            newdata, mask, coverage, neighbours, grouping, slots, pack)
        n_sim = _simulation_count(newdata, self.variables, n_sim,
                                  keep=mask is not None)
        # the batch size the first group measures serves the rest
        self.__dict__.pop("_grouped_batch", None)
        try:
            with _progress.reporting("predict_by_expert", len(groups),
                                     "group") as report:
                for done, (key, locs) in enumerate(groups):
                    with entered(key):
                        self._predict(newdata, n_sim, include_noise, locs,
                                      check_measurements=check_measurements,
                                      grouped=bool(slots))
                    report(done + 1)
        finally:
            self.__dict__.pop("_grouped_batch", None)
        single = len(sizes) == 1
        return dict(subsets=[g[0][0] if single else g[0] for g in groups],
                    sizes=[len(g[1]) for g in groups],
                    slots=(sizes[0] if single else tuple(sizes))
                    if slots else None,
                    left_out=left_out)

    def _expert_groups(self, newdata, mask, coverage=0.99, neighbours=8,
                       grouping="home", slots: "bool | int" = True,
                       pack=True):
        """The groups of locations a prediction by expert visits, and how to
        enter one, as :meth:`predict_by_expert` describes them.

        Returns `(groups, entered, sizes, left_out)`: each group its
        experts -- one set per input -- and its locations, sorted, among
        those `mask` names; `entered(experts)`, a context in which the GP
        nodes compute those experts alone; the slots per input; and the
        largest share of weight left out at each location, NaN where none is
        visited.
        """
        if grouping not in ("home", "exact"):
            raise ValueError("grouping is 'home' or 'exact', got %r"
                             % (grouping,))
        blocks = self._expert_blocks()
        roots = [root for root, _, _ in blocks]
        locations = _np.arange(newdata.n_data) if mask is None \
            else _np.flatnonzero(mask)
        held = self._training_weights()
        table = held["table"]
        # a location read over its support is blended at its centre, and
        # goes to the experts its centre needs (docs/support.md, D20)
        centres = self._predicted_support(newdata, locations[:1])             is not None
        rows_per = 1 if centres else newdata.rows_per_location
        home, _ = self._expert_sets(held["overlap"], coverage, blocks)
        fixed = self._fixed_weights()
        exact = self._fixed_table(newdata, locations, centres)             if fixed else None

        # per input: the locations' weights, carried from the data in that
        # input's own transformed space, and its training sets
        per_input = []
        for r, (root, start, count) in enumerate(blocks):
            if exact is not None:
                # the locations' own weights, exactly: no carrying from the
                # data, and an expert of zero weight is never needed
                weights = exact[:, start:start + count].reshape(
                    [len(locations), rows_per, -1])
            else:
                tree = self._data_tree(root)
                targets = self._transformed(newdata, locations, root=root,
                                            centres=centres)
                own = table[:, start:start + count]
                weights = _np.empty((len(targets), count))
                # a chunk of rows at a time: the neighbours' weights are
                # rows x neighbours x experts, and taken whole on the third
                # pass of a GeoScape Run's refinement (millions of
                # sub-blocks, 32 experts) they took the process past 24 GB
                for first in range(0, len(targets), _CARRIED_ROWS):
                    part = slice(first, first + _CARRIED_ROWS)
                    distance, nearest = tree.query(targets[part],
                                                   k=neighbours)
                    inverse = 1.0 / (distance ** 2 + 1e-12)
                    weights[part] = _np.einsum(
                        "rn,rnj->rj", inverse, own[nearest]) \
                        / inverse.sum(axis=1, keepdims=True)
                weights = weights.reshape([len(locations), rows_per, -1])
            home_sets = [sets[r] for sets in home[start:start + count]]
            # in slots, as many as training's largest active set, so that
            # prediction holds what training held, or as many as asked for;
            # under fixed weights at least as many as any location's own
            size = max(len(s) for s in home_sets) if slots is True \
                else int(slots)
            if fixed and slots is True and len(locations):
                size = max(size, int(_np.max(_np.sum(
                    _np.any(weights > 0, axis=1), axis=1))))
            per_input.append((weights, home_sets, size))

        def own_set(weights, at):
            if fixed:
                return tuple(_np.flatnonzero(
                    _np.any(weights[at] > 0, axis=0)).tolist())
            keep = set()
            for row in weights[at]:
                order = _np.argsort(-row)
                n = int(_np.searchsorted(_np.cumsum(row[order]),
                                         coverage)) + 1
                keep |= set(order[:n].tolist())
            return tuple(sorted(keep))

        def lost(weights, at, subset):
            return 1.0 - weights[at][:, list(subset)].sum(axis=1).min()

        def choose(weights, home_sets, size, at):
            mean = weights[at].mean(axis=0)
            subset = None
            if fixed:
                # exactly the experts of nonzero weight, which every group
                # holding them answers alike -- its leading ones only where
                # fewer slots were asked for
                subset = own_set(weights, at)
                if slots and len(subset) > size:
                    subset = tuple(sorted(_np.argsort(-mean)[:size].tolist()))
                return subset
            if slots:
                # a location's own experts -- grouping into few sets only
                # ever saved traces, and in slots there is one -- its
                # leading ones where it needs more than there are slots
                subset = own_set(weights, at)
                if len(subset) > size:
                    subset = tuple(sorted(_np.argsort(-mean)[:size].tolist()))
            elif grouping == "home":
                # the first of its own leading experts whose set holds
                # `coverage` of the location's weight
                leading = _np.argsort(-mean)[:4]
                for k in leading:
                    if lost(weights, at, home_sets[k]) <= 1.0 - coverage:
                        subset = home_sets[k]
                        break
                # then the union of the leading experts' sets, a family of
                # few members many locations share -- between drillholes a
                # block blends experts no one set covers, and its own set
                # was a group of its own nearly every time
                for n in (2, 3):
                    if subset is not None:
                        break
                    union = tuple(sorted(set().union(
                        *(home_sets[k] for k in leading[:n]))))
                    if lost(weights, at, union) <= 1.0 - coverage:
                        subset = union
            if subset is None:
                subset = own_set(weights, at)
            return subset

        groups = {}
        left_out = _np.full(newdata.n_data, _np.nan)
        for at, loc in enumerate(locations):
            key = tuple(choose(weights, home_sets, size, at)
                        for weights, home_sets, size in per_input)
            groups.setdefault(key, []).append(loc)
            left_out[loc] = max(lost(weights, at, subset)
                                for (weights, _, _), subset
                                in zip(per_input, key))

        sizes = [size for _, _, size in per_input]
        groups = sorted(groups.items(), key=lambda g: -len(g[1]))
        if slots and pack:
            packed = []
            for key, locs in groups:
                for entry in packed:
                    unions = [a.union(b) for a, b in zip(entry[0], key)]
                    if all(len(u) <= size for u, size in zip(unions, sizes)):
                        entry[0] = unions
                        entry[1] = entry[1] + locs
                        break
                else:
                    packed.append([[set(s) for s in key], list(locs)])
            groups = [(tuple(tuple(sorted(s)) for s in e[0]), e[1])
                      for e in packed]
        groups = [(key, _np.sort(_np.asarray(locs))) for key, locs in groups]

        network = _latent.network

        def entered(key):
            if not slots:
                return _latent.expert_subset(dict(zip(roots, key)))
            context = {}
            for root, subset, size in zip(roots, key, sizes):
                ids, filled = self._slot_variables(root, size)
                pad = size - len(subset)
                ids.assign(list(subset) + [root.n_experts] * pad)
                filled.assign([1.0] * len(subset) + [0.0] * pad)
                context[root] = network._Slots(size, ids, filled)
            return network.expert_slots(context)

        return groups, entered, sizes, left_out

    def _predict(self, newdata, n_sim, include_noise, where,
                 check_measurements=True, grouped=False):
        if self.data.n_dim != newdata.n_dim:
            raise ValueError("dimension of newdata is incompatible with model")
        # before anything is allocated, so a refusal leaves newdata as it was
        self._check_predicted_support(newdata)
        where = _where_mask(newdata, where)
        n_sim = _simulation_count(newdata, self.variables, n_sim,
                                  keep=where is not None)

        # managing variables
        variable_inputs = []
        for v in self.variables:
            fresh = v not in newdata.variables.keys()
            if fresh:
                self.data.variables[v].copy_to(newdata)
            else:
                # the shares are computed at the training variable's cut-offs
                # and filed by position under the target's, so a target that
                # declares others takes the model's first
                for path, old, new in newdata.variables[v]._adopt_cutoffs(
                        self.data.variables[v]):
                    warnings.warn(
                        "%s declared the cut-offs %s, and the model computes "
                        "its shares at %s; it declares the model's now, and "
                        "the shares of the ones it gave up were dropped"
                        % (path, old, new))
            # Allocate when the variable is new, whether or not only some
            # locations are being visited: what is not visited stays NaN,
            # which is what `unpredicted` reads and what the reporting layer
            # already skips. Never reallocate an existing one under `where` --
            # that would wipe the simulations the untouched locations hold,
            # which is the whole point of naming only some.
            if where is None or fresh \
                    or _stored_n_sim(newdata.variables[v]) is None:
                newdata.variables[v].allocate_simulations(n_sim)
            variable_inputs.append(self.data.variables[v].prediction_input())

        # where the target holds measurements, every batch of the call
        # hands back its draws, so that one trace serves it, and the PITs
        # come from the realizations the prediction reports: the second
        # pass over the measured rows this replaced held a trace of the
        # network of its own, 6.6 GB on a GeoScape walk network (item S)
        check = self._measurement_check(newdata, where) \
            if check_measurements else None

        def batch_pred(x, x_var, n_splits, rows, support=None):
            answer = self.predict_raw(
                x,
                variable_inputs,
                x_var=x_var,
                seed=self.options.seed,
                n_sim=n_sim,
                include_noise=include_noise,
                n_splits=n_splits,
                **({} if check is None else {"draws": True}),
                **({} if support is None else {"support": support})
            )
            if check is None:
                return answer, None
            output, draws = answer
            shifts, jitter_shifts = self._rotations(rows, n_sim)
            with self._propagation():
                samples = self._with_xla(
                    lambda jit: self._samples_function(jit), draws, shifts,
                    jitter_shifts, _lk._MEASUREMENT_NODES)
            return output, samples

        for batch, (output, samples) in self._over_batches(
                newdata, batch_pred, where, with_rows=True,
                grouped=grouped):
            if check is not None:
                check.add(batch, samples)
            for v, lik, upd in zip(self.variables, self.likelihoods, output):
                # A vector variable hands the latent moments to its
                # components only when column i is component i's own, which
                # an elementwise warping guarantees; under a rotation or a
                # projection no latent column belongs to any one component,
                # and storing one under a component's name would be wrong
                # in a way nobody would catch.
                elementwise = lik._SINGLE_WARPING \
                    and lik.warping.elementwise
                newdata.variables[v].update(batch, elementwise=elementwise,
                                            **upd)

    def _measurement_check(self, newdata, where):
        """What writes `pit_*` and `warped_*` where `newdata` holds
        measurements (see `predict`), at the locations `where` names, or
        None where it holds none there: `add(rows, samples)` takes a
        prediction batch's measurement samples, in model units as the
        graph gives them, and writes the batch's columns, so that a
        cancelled prediction keeps those of the batches that landed. A
        column already there keeps its values elsewhere, so a prediction
        finished in parts fills it in parts. A support the container holds
        is checked by its average, as a measurement of it reads."""
        if newdata.rows_per_location != 1                 and getattr(newdata, "_support", None) is None:
            return None
        visit = _np.ones(newdata.n_data, dtype=bool) if where is None \
            else where
        truths = {v: _measured_truth(newdata.variables[v])
                  for v, _ in self._measured_variables()}
        codes = {v: _censoring_codes(newdata.variables[v]).reshape(
                     truths[v][0].shape) for v in truths}
        rows = visit & _np.any(
            [has.any(axis=1) | (codes[v] != 0).any(axis=1)
             for v, (_, has, _) in truths.items()] or
            [_np.zeros(newdata.n_data, dtype=bool)], axis=0)
        if not rows.any():
            return None
        return _MeasurementCheck(self, newdata, truths, rows, codes)

    def _write_warped(self, newdata, rows, column):
        """The `warped_*` columns at `rows` (see `predict`), `column(name)`
        giving what a column holds already."""
        for v, lik in self._measured_variables():
            values, has_value = newdata.variables[v].get_measurements()
            values = _np.asarray(values, dtype=float)
            if values.ndim == 1:
                values = values[:, None]
            has_value = _np.asarray(has_value)
            if has_value.ndim == 1:
                has_value = has_value[:, None]
            if not lik._SINGLE_WARPING:
                # a mixture of likelihoods has a warped space per component
                # and no one to store
                continue
            # the whole row or nothing: a warping may mix the columns, and
            # a censored entry's number is a limit, not a value
            full = rows & _np.all(has_value == 1.0, axis=1) & _np.all(
                _censoring_codes(newdata.variables[v]).reshape(
                    values.shape) == 0, axis=1)
            if not full.any():
                continue
            warped, _ = lik.warping.forward(values[full])
            warped = _np.asarray(warped, dtype=float)
            for i in range(warped.shape[1]):
                key = "warped_%s_%d" % (v, i)
                stored = column(key)
                stored[full] = warped[:, i]
                newdata.add_metadata(key, stored)

    def _over_batches(self, newdata, call, where=None, with_rows=False,
                      grouped=False):
        """Runs `call(coordinates, variance, n_splits)` over `newdata` --
        `call(coordinates, variance, n_splits, rows)` under `with_rows`, for
        a caller that keeps something per location and must hand each
        batch its own slice.

        `grouped` is one group of a prediction by expert, of which there
        may be dozens, each its own call: every batch is then padded, with
        copies of its last row, to a power of two locations, the size a
        measured batch takes rounded down to one, and the size measured on
        the first group kept for the rest, so that the groups share a few
        shapes -- each new shape is a trace and, under XLA, a compilation
        (33 groups of Tom East's 20 experts took 1384 s to compile a first
        prediction, 1.6 s to run the second). A copy's answer is its row's,
        and only the batch's own rows are handed back.

        A block or a supported location answers at each of its support
        points, so the batch is measured in those rows: otherwise
        `prediction_batch_size` would mean `prod(discretization)` times as much
        work here as it does on a grid of points.

        Yields `(rows, result)`, the rows being indices into `newdata` so that
        a caller can write each result back to the location it came from.
        """
        prediction_rows = self._prediction_rows()
        per_location = newdata.rows_per_location
        batch_size = max(1, prediction_rows // per_location)
        rows = _np.arange(newdata.n_data)
        if where is not None:
            where = _np.asarray(where)
            rows = _np.flatnonzero(where) if where.dtype == bool else where
        # on a GPU the estimate is checked against what a batch holds
        # (`network._PROBE_FRACTION`), wherever the rows make more than one
        # probe batch -- a call the estimate takes whole too: each group of a
        # prediction by expert is a call of its own, and on the Run behind
        # GeoScape's item 45 every one of them fitted the estimate and ran
        # out of memory as one batch
        network = _latent.network
        probe = max(1, batch_size // network._PROBE_FRACTION)
        measure = network._device_limit() is not None and len(rows) > probe
        size = probe if measure else batch_size
        held = self.__dict__.get("_grouped_batch") if grouped else None
        if held is not None:
            measure, size = False, held
        if grouped:
            size = _power_below(size)
        # what a measured batch may grow to: past the estimate, up to the
        # options' batch size, wherever no node sizes a chunk by the rows a
        # call states (`quadrature_rule`); the estimate cannot see what XLA
        # saves, a third of the memory on a GeoScape network. Under the
        # quadrature a batch keeps to the estimate: growing it ten times on a
        # GeoScape walk network bought 3% a block -- the cost there is per
        # row -- for twice the device's memory (2026-10-27)
        cap = batch_size if self._chunked_by_rows() else max(
            batch_size,
            int(self.options.prediction_batch_size) // per_location)

        # Refresh the posterior once (the parameters are fixed during
        # prediction) and snapshot each node's state into Variables, so the
        # cached `predict_raw` graph reads current values without recomputing the
        # posterior (Cholesky factorizations, etc.) on every batch. The refresh
        # itself is traced -- see `latent.refresh_cached`.
        with self._propagation(rows=prediction_rows):
            if all(hasattr(leaf, "cache_prediction_state")
                   for leaf in self.leaves):
                _latent.refresh_cached(self.leaves, self.options.jitter,
                                       owner=self)
            else:
                self._refresh(self.options.jitter)

        start, i = 0, 0
        while start < len(rows):
            batch = rows[start:start + size]
            own = len(batch)
            if grouped:
                padded = min(size, _power_above(own))
                batch = _np.concatenate(
                    [batch, _np.repeat(batch[-1:], padded - own)])
            # revised once the batches are measured
            total = i + int(_np.ceil((len(rows) - start) / size))
            if self.options.verbose:
                print("\rProcessing batch %s of %s       "
                      % (str(i + 1), str(total)), end="")

            # `i` batches are done, and what `done` counts is what a cancel
            # here would leave written: the consumer writes each batch back
            # before asking for the next, so the report for batch `i` is made
            # once batch `i - 1` has landed in the container.
            _progress.emit("predict", i, total, "batch")

            extra = {}
            support = self._predicted_support(newdata, batch)
            if support is None:
                data_coords, splits = newdata.get_batched_coordinates(batch)
                data_var, _ = newdata.get_batched_variance(batch)
                x_var = _tf.constant(data_var, _tf.float64)
                n_rows = len(data_coords)
            else:
                # the centres, each answering at its support points
                data_coords = _np.asarray(newdata.coordinates[batch])
                # a container's own support is reduced by its weights,
                # which may differ; a block model's sub-blocks weigh alike
                splits, x_var = len(batch), None
                if getattr(newdata, "_support", None) is not None:
                    splits = _tf.constant(support[1], _tf.float64)
                n_rows = len(batch) * support[1].shape[1]
                extra["support"] = tuple(
                    _tf.constant(a, _tf.float64) for a in support)

            x = _tf.constant(data_coords, _tf.float64)
            # the second batch, the first carrying the call's setup, and the
            # third, at the size the second gave: a small batch's peak counts
            # its fixed part as if it were per row, and on a GeoScape network
            # under XLA batches sized from the probe alone held a third of
            # the room
            measuring = measure and i in (1, 2)
            if measuring:
                _tf.config.experimental.reset_memory_stats("GPU:0")
                base = _tf.config.experimental.get_memory_info(
                    "GPU:0")["current"]
            # under the rule the state was refreshed under: a caller that
            # reads the leaves itself (`measurement_batches`,
            # `responsibilities`) would otherwise run them under the module's
            # default against a refresh made under the model's
            try:
                with self._propagation(rows=prediction_rows):
                    out = call(x, x_var, splits, batch, **extra) \
                        if with_rows else call(x, x_var, splits, **extra)
            except _tf.errors.ResourceExhaustedError as error:
                # TensorFlow has retried each allocation before failing, which
                # on a graph of many branches can take minutes; what the
                # caller needs is the size that failed
                by_expert = network._EXPERT_SLOTS is not None \
                    or network._EXPERT_SUBSET is not None
                raise MemoryError(
                    "a prediction batch of %d locations (%d rows) ran out of "
                    "the device's memory; set a smaller "
                    "GPOptions(prediction_batch_size=...)%s"
                    % (len(batch), n_rows,
                       "" if by_expert else ", or predict by expert")
                ) from error
            if measuring:
                size = self._measured_batch(base, n_rows,
                                            cap, per_location)
                measure = i < 2
                if grouped:
                    size = _power_below(size)
                    if not measure:
                        self.__dict__["_grouped_batch"] = size
            if grouped and len(batch) > own:
                out = _first_rows(out, own, len(batch), per_location)
                batch = batch[:own]
            yield batch, out
            start += len(batch)
            i += 1

        _progress.emit("predict", i, i, "batch")

        if self.options.verbose:
            print("\n")

    def _support_refusal(self):
        """Why the network cannot average over a support, or None.

        Every GP node reads a support by its kernel (`docs/support.md`)
        except under the marginal rule, where a GP node reading a walk or
        another GP node has no covariance among a row's points to average
        with; `UncertainInputGP` and `GradientConstrainedInput` read none.
        Until 0.11.0 such a network predicted a block model by fanning its
        blocks out into their sub-blocks as points; it now refuses one.
        """
        network = _latent.network
        joint = getattr(self.options, "propagation", "marginal") == "joint"
        for node in self._nodes():
            name = "%s (%s)" % (node.name, type(node).__name__)
            if isinstance(node, network.GradientConstrainedInput):
                return ("%s reads directional data, which are points: a "
                        "network holding one predicts no block or support; "
                        "predict at points" % name)
            if not isinstance(node, network._GPNode):
                continue
            if isinstance(node, network.UncertainInputGP):
                return ("%s, deprecated since 0.9.0, reads no support: "
                        "take a BasicGP on a GaussianInput, or predict at "
                        "points" % name)
            if type(node)._supported is network._GPNode._supported:
                return ("%s reads no support: predict at points" % name)
            if not joint and any(
                    isinstance(p, (network._GPNode, network.GPWalk))
                    for p in node.get_unique_parents()):
                return (
                    "this model takes the marginal rule (a save from before "
                    "0.9.0), under which %s, reading a GP node or a walk, "
                    "cannot average over a block or a support. Switch it to "
                    "the joint rule -- model.options.propagation = 'joint' "
                    "and model.options.expert_propagation = 'independent' "
                    "-- and train it a little before predicting: its "
                    "parameters were fitted under the other rule" % name)
        return None

    def _check_predicted_support(self, newdata):
        """Refuses a block model or a supported container that the network
        cannot read a support for (`_support_refusal`)."""
        if getattr(newdata, "_support", None) is None                 and newdata.rows_per_location == 1:
            return
        reason = self._support_refusal()
        if reason is not None:
            raise ValueError(reason)

    def _predicted_support(self, newdata, rows):
        """The support `predict` reads at `rows` of `newdata`, or None at
        bare points.

        A block model's comes from its sub-blocks, a supported container's
        from what it holds (reduced by its weights, which may differ; a
        block's sub-blocks weigh alike). A network that cannot read one
        refuses (`_check_predicted_support`).
        """
        if getattr(newdata, "_support", None) is None                 and newdata.rows_per_location == 1:
            return None
        self._check_predicted_support(newdata)
        return newdata.get_batched_support(rows)

    def _chunked_by_rows(self):
        """Whether a GP node sizes a quadrature or pathwise chunk by the
        rows a prediction call states (`BasicGP._row_bytes`): such a model's
        batches keep to the estimate, and on a GPU it predicts without XLA
        (`_with_xla`)."""
        with self._propagation():
            return any(node._row_bytes() > 0 for node in self._nodes()
                       if hasattr(node, "_row_bytes"))

    @staticmethod
    def _measured_batch(base, n_rows, cap, per_location):
        """The locations a prediction batch takes once one batch of `n_rows`
        rows has been measured on the GPU from `base` bytes held: as many as
        fit `network._MEASURED_SHARE` of the device's limit beside what it
        holds now, never more than `cap` locations."""
        info = _tf.config.experimental.get_memory_info("GPU:0")
        per_row = (info["peak"] - base) / max(1, n_rows)
        if per_row <= 0:
            return cap
        network = _latent.network
        limit = network._device_limit()
        if limit is None:
            return cap
        room = network._MEASURED_SHARE * limit - info["current"]
        return max(1, min(cap, int(room // per_row) // per_location))

    def predict_measurements(self, newdata: "_data._SpatialData",
                             n_sim: int = 20,
                             n_nodes: int = 32,
                             by_expert: bool = False,
                             expert_options: "dict[str, _Any] | None" = None
                             ) -> "dict[str, _np.ndarray]":
        """Draw the predictive distribution of a measurement per location.

        :meth:`predict` reports the ground, with the likelihood noise
        integrated out, so its simulations describe a quantity no sample
        observes. This keeps the noise instead, giving `n_sim * n_nodes`
        equally likely readings per location -- the distribution to compare
        against measured data, as an accuracy plot or a cross-validation
        does.

        A reading is a number wherever it falls, a detection limit
        included: the model describes what a laboratory measures before it
        censors, and how a reading below a limit would be reported is the
        laboratory's rule, not the model's.

        Nothing is stored: `newdata` is not modified.

        Parameters
        ----------
        newdata
            Locations to ask about, of the same dimension as the training
            data. Intended for the locations that carry measurements, not
            for a block model.
        n_sim
            Latent realizations per location.
        n_nodes
            Equal-share noise values per realization, so that the two axes
            pool into one sample. The nodes are rotated at random per
            location and realization from the model's seed, so the sample
            is unbiased in every moment, reaches the tails, and is
            independent between locations.
        by_expert
            Ask each group of locations of only the experts active there, as
            :meth:`predict_by_expert` groups them, so that memory does not
            grow with the experts.
        expert_options
            Keywords for the grouping under `by_expert` -- `coverage`,
            `neighbours`, `grouping`, `slots`, `pack`, as
            :meth:`predict_by_expert` takes them.

        Returns
        -------
        dict of str to ndarray
            One `(n_data, columns, n_sim * n_nodes)` array per variable whose
            likelihood carries a warping, one column per column of the
            variable. Categorical variables are skipped:
            their noise lives in the probabilities, leaving no value for a
            measurement to scatter around.

        Raises
        ------
        MemoryError
            If the answer would not fit. It is held whole, by design, and
            costs `n_sim * n_nodes * 8` bytes a row for each column of each
            variable -- 5 KB a row at the defaults, and a batch more at the
            peak, while a batch is placed into the whole.
            The ceiling is `models.MEASUREMENT_LIMIT`, and the message names
            the ways under it.

        See Also
        --------
        predict : the ground, with the noise integrated out.
        """
        wanted = self._measured_variables()

        # Refused before any work rather than discovered part way through:
        # this door holds the answer whole, and its size is known from the
        # shapes alone. Sized in bytes rather than rows because a vector
        # variable costs a column each and the two node counts multiply.
        wanted_bytes = sum(newdata.n_data * lik.data_size * n_sim * n_nodes * 8
                           for _, lik in wanted)
        if wanted_bytes > MEASUREMENT_LIMIT:
            raise MemoryError(
                "measurement samples for %d location(s) at n_sim=%d and "
                "n_nodes=%d come to %.1f GB, past the %.1f GB "
                "`models.MEASUREMENT_LIMIT` holds. Ask about fewer "
                "locations -- more cross-validation folds make each one "
                "smaller -- or lower n_sim or n_nodes, which multiply: the "
                "sample is their product. `measurement_batches` has no "
                "ceiling: it hands the same samples over a batch at a time"
                % (newdata.n_data, n_sim, n_nodes,
                   wanted_bytes / 1024 ** 3,
                   MEASUREMENT_LIMIT / 1024 ** 3))

        # placed by their rows: by expert the batches come group by group.
        # One column per column of the variable, which a projection or a
        # mixture of likelihoods keeps apart from the latent `size`
        samples = {v: _np.full((newdata.n_data, lik.data_size,
                                n_sim * n_nodes),
                               _np.nan) for v, lik in wanted}
        for rows, batch in self.measurement_batches(
                newdata, n_sim, n_nodes, by_expert=by_expert,
                expert_options=expert_options):
            for v, values in batch.items():
                samples[v][rows] = values
        return samples

    def _measured_variables(self):
        """The variables a measurement can be described for, with their
        likelihoods. A likelihood with no warping has none -- a categorical
        one's noise lives in the probabilities -- so it is passed over
        rather than asked."""
        return [(v, lik) for v, lik in zip(self.variables, self.likelihoods)
                if lik.warped]

    def measurement_batches(self, newdata: "_data._SpatialData",
                            n_sim: int = 20, n_nodes: int = 32,
                            where: _types.Where = None,
                            by_expert: bool = False,
                            expert_options: "dict[str, _Any] | None" = None):
        """The measurement samples, a batch of locations at a time.

        What :meth:`predict_measurements` returns whole, yielded in the
        pieces it assembles it from. The samples are the largest thing this
        model produces -- `n_sim * n_nodes` values a row for each column,
        5 KB a row at the defaults -- and every statistic taken of them
        (coverage, CRPS, the point errors, a PIT) reduces the sample axis
        one row at a time, so a caller that accumulates as it goes never
        holds more than a batch. That is what :func:`cross_validate` does,
        and it is why this door carries no size ceiling where the other one
        must.

        Parameters
        ----------
        newdata
            Locations to ask about, as for :meth:`predict_measurements`.
        n_sim
            Latent realizations per location.
        n_nodes
            Equal-share noise values per realization.
        where
            One boolean per location, or the indices of the locations to
            ask about; all of them by default. A location's sample does not
            depend on which others are asked about with it.
        by_expert
            Ask each group of locations of only the experts active there, as
            :meth:`predict_by_expert` groups them, so that memory does not
            grow with the experts. The batches then come group by group,
            each in order within its group.
        expert_options
            Keywords for the grouping under `by_expert` -- `coverage`,
            `neighbours`, `grouping`, `slots`, `pack`, as
            :meth:`predict_by_expert` takes them.

        Yields
        ------
        rows : ndarray
            Indices into `newdata` of the locations in this batch.
        samples : dict of str to ndarray
            One `(len(rows), columns, n_sim * n_nodes)` array per variable
            whose likelihood carries a warping, in the variable's own
            units, one column per column of the variable.

        See Also
        --------
        predict_measurements : the same samples, assembled and returned.
        """
        # a support the container holds is measured by its average; a
        # block model's sub-blocks are not something an assay reads
        if newdata.rows_per_location != 1                 and getattr(newdata, "_support", None) is None:
            raise ValueError(
                "a measurement is of a point, and %s fans each location out "
                "into %d rows; ask this of the data the model was trained "
                "from, or of a validation set"
                % (type(newdata).__name__, newdata.rows_per_location))
        if self.data.n_dim != newdata.n_dim:
            raise ValueError("dimension of newdata is incompatible with model")

        wanted = self._measured_variables()

        # One uniform per location, component and realization, from a
        # stream seeded by the model, so a location's sample is the same
        # whatever batch computed it -- and drawn a batch at a time rather
        # than held whole, this door having promised never to hold more
        # than a batch. It rotates the equal-share noise nodes (see
        # `_Likelihood._measurement_nodes`): without it every location in a
        # column carried the same noise value, and the strata's midpoints
        # carried 0.89 of a Laplace's noise variance in warped space, 35-47%
        # of the `noise_variance` column through Jura's spline in data
        # units, at the default n_nodes -- measured 2026-09-09,
        # `docs/cross-validation.md`. The stream restarts from the seed on
        # every call, so two containers of one size get the same uniforms
        # row for row: nothing to a per-row score, and a caller reading
        # samples jointly across calls should know (`_rotation`).
        def batch_measure(x, x_var, n_splits, rows, support=None):
            # the rotations are the batch's rows' slices of seeded streams,
            # drawn here and handed to the graph; the jitter's whether or
            # not a likelihood has one, which only the trace can tell
            shifts, jitter_shifts = self._rotations(rows, n_sim)
            qmc = bool(self.options.qmc_simulations)
            with self._propagation(qmc=qmc):
                return self._with_xla(
                    lambda jit: self._measure_function(jit),
                    x, x_var, shifts, jitter_shifts, n_sim, n_nodes,
                    self.options.seed, support)

        def passes(where):
            for rows, output in self._over_batches(
                    newdata, batch_measure, where=where, with_rows=True):
                # in the variable's own units, here rather than at the end: a
                # composition's parts reach the model as fractions of the
                # whole, and a streaming caller compares them against assays
                # batch by batch, so the conversion cannot wait for an
                # assembly that never happens
                yield rows, {
                    v: self.data.variables[v].from_model_units(
                        _np.asarray(values))
                    for (v, _), values in zip(wanted, output)}

        if not by_expert:
            yield from passes(where)
            return
        groups, entered, _, _ = self._expert_groups(
            newdata, _where_mask(newdata, where), **(expert_options or {}))
        for done, (key, locs) in enumerate(groups):
            batches = passes(locs)
            while True:
                # the group's experts entered only while its pass runs: held
                # across a yield, they would reach whatever the caller does
                # between batches
                with entered(key):
                    batch = next(batches, None)
                if batch is None:
                    break
                yield batch
            _progress.emit("predict_by_expert", done + 1, len(groups),
                           "group")

    def responsibilities(self, newdata: "_data._SpatialData",
                         store: bool = True, where: _types.Where = None,
                         by_expert: bool = False,
                         expert_options: "dict[str, _Any] | None" = None
                         ) -> "dict[str, _np.ndarray]":
        """Posterior probability that each measurement came from each noise
        component of a mixture likelihood.

        One answer per location: a :class:`~geoml.likelihood.Mixture` is a
        mixture over the row, so a measurement wrong in one component of a
        vector variable is a wrong measurement.

        Parameters
        ----------
        newdata
            Point data carrying the variables' measurements -- the training
            data or a validation set. Modified in place if `store`. For
            answers out of fold, ask :func:`cross_validate` with
            `responsibilities=True`: asked of the out-of-fold container
            afterwards, this model reads every location with the model
            trained on all of them.
        store
            Whether to file the answer on each variable, as
            `<variable>/responsibilities/<component>`, as well as return it.
        where
            The locations to answer for: a boolean mask, row indices, or the
            name of a boolean metadata column. Every other row is missing in
            the answer and, if `store`, keeps what it held. All of them by
            default.
        by_expert
            Whether to read the moments a group of locations at a time, each
            group with only the experts that cover it, as
            :meth:`predict_by_expert` does.
        expert_options
            Keywords for the grouping under `by_expert`, as
            :meth:`predict_by_expert` takes them.

        Returns
        -------
        dict of str to ndarray
            One `(n_data, n_components)` array per variable whose likelihood
            is a mixture, rows summing to one, and missing at locations
            without a measurement.

        Raises
        ------
        ValueError
            If no variable has a mixture likelihood, if `newdata` lacks one
            of those variables, or if it fans each location into several
            rows, as a block model does.

        Notes
        -----
        Read out of fold. At a training location the model interpolates its
        own measurement, so an outlier is partly absorbed into the fit and
        its responsibility understates it.
        """
        if newdata.rows_per_location != 1:
            raise ValueError(
                "a measurement is of a point, and %s fans each location out "
                "into %d rows; ask this of the data the model was trained "
                "from, or of a validation set"
                % (type(newdata).__name__, newdata.rows_per_location))
        if self.data.n_dim != newdata.n_dim:
            raise ValueError("dimension of newdata is incompatible with model")

        mixtures = (_lk.Mixture, _lk.LikelihoodMixture)
        wanted = [(v, lik) for v, lik in zip(self.variables, self.likelihoods)
                  if isinstance(lik, mixtures)]
        if not wanted:
            raise ValueError(
                "no variable in this model has a mixture likelihood, and "
                "responsibilities are a mixture's answer: with one noise "
                "mechanism every measurement came from it")
        absent = [v for v, _ in wanted if v not in newdata.variables.keys()]
        if absent:
            raise ValueError(
                "responsibilities are of measurements, and %s carries no %s"
                % (type(newdata).__name__, ", ".join(str(v) for v in absent)))

        def batch_moments(x, x_var, n_splits, rows):
            with self._propagation():
                return self._with_xla(
                    lambda jit: self._moments_function(jit),
                    x, x_var, self.options.seed)

        mask = _where_mask(newdata, where)
        chunks = {v: ([], [], []) for v, _ in wanted}

        def gather(locations):
            for rows, output in self._over_batches(
                    newdata, batch_moments, where=locations,
                    with_rows=True):
                for (v, _), (mu, var) in zip(wanted, output):
                    chunks[v][0].append(_np.asarray(rows))
                    chunks[v][1].append(_np.asarray(mu))
                    chunks[v][2].append(_np.asarray(var))

        if not by_expert:
            gather(mask)
        else:
            groups, entered, _, _ = self._expert_groups(
                newdata, mask, **(expert_options or {}))
            for done, (key, locations) in enumerate(groups):
                with entered(key):
                    gather(locations)
                _progress.emit("predict_by_expert", done + 1, len(groups),
                               "group")

        out = {}
        for v, lik in wanted:
            rows = _np.concatenate(chunks[v][0])
            y, has_value = newdata.variables[v].get_measurements()
            answered = lik.responsibilities(
                _np.concatenate(chunks[v][1], axis=0),
                _np.concatenate(chunks[v][2], axis=0), y[rows])
            answered[~_np.all(has_value[rows] == 1.0, axis=1)] = _np.nan
            answer = _np.full((newdata.n_data, answered.shape[1]), _np.nan)
            answer[rows] = answered
            if store:
                variable = newdata.variables[v]
                held = variable.responsibilities
                if mask is not None and held                         and len(held) == answer.shape[1]:
                    # the rows not asked about keep what they hold
                    for k, attribute in held.items():
                        attribute.values[rows] = answered[:, k]
                else:
                    variable.set_responsibilities(answer)
            out[v] = answer
        return out


def _censoring_codes(variable):
    """The censoring codes of a variable's measurements, laid out as
    `get_measurements` lays out its values: -1 below the limit held there,
    +1 above it, 0 at a measurement and for every kind that holds no
    codes."""
    labels = getattr(variable, "labels", None)
    if isinstance(variable, _data.VectorVariable) and labels is not None:
        return _np.stack([variable.components[label].get_censoring()
                          for label in labels], axis=1).astype(float)
    if isinstance(variable, _data.ContinuousVariable):
        return variable.get_censoring()[:, None].astype(float)
    return _np.zeros([variable.coordinates.n_data, variable.length])


def _completed_by_sem(likelihood):
    """What a leave-out warning adds where stochastic EM would keep the
    rows."""
    if not likelihood._EM_COMPLETES:
        return ""
    if likelihood.em_exact():
        return " -- train_sem(force=True) completes them instead"
    return " -- train_sem completes them instead"


def _whole_rows(name, likelihood, y, has_value, censoring):
    """`y`, `has_value` and `censoring` with every row `likelihood` cannot
    score left out.

    A vector variable and a `MassFractionVariable` hand over rows holding
    some of their components and not others. A likelihood that weighs a row
    whole would score the missing ones at their placeholder, and
    `CensoredSimplex` scores a row only up to a number of missing parts, so
    a row it cannot score is marked missing throughout -- its values too, a
    placeholder being something every warping can transform -- and the
    count is reported.
    """
    held = _np.asarray(has_value) == 1.0
    contradicted = likelihood._contradicted_rows(y, has_value, censoring)
    if contradicted is not None and contradicted.any():
        warnings.warn(
            f"Variable {name!r}: {int(contradicted.sum())} row(s) hold "
            f"censored parts whose limits the assayed parts rule out: the "
            f"unseen parts of a closed row share what the others leave, and "
            f"no shares on the limits' sides add up to it (a lone censored "
            f"part is the number held itself). Their censored parts are "
            f"read as not assayed. Curate these rows before modelling: check "
            f"the codes and limits, or give the composition a rest the "
            f"limits can share with (rest=True)")
        entries = contradicted[:, None] & (_np.asarray(censoring) != 0)
        y = _np.where(entries, 1.0, y)
        has_value = _np.where(entries, 0.0, has_value)
        censoring = _np.where(entries, 0.0, censoring)
    left = _np.any(held, axis=1) \
        & ~likelihood._scored_rows(has_value, censoring)
    if not left.any():
        return y, has_value, censoring
    warnings.warn(
        f"Variable {name!r}: {int(left.sum())} row(s) cannot be scored by "
        f"{type(likelihood).__name__}, as {likelihood._unscored()}; the "
        f"model leaves them out{_completed_by_sem(likelihood)}")
    y = _np.where(left[:, None], 1.0, y)
    has_value = _np.where(left[:, None], 0.0, has_value)
    return y, has_value, _np.where(left[:, None], 0.0, censoring)


def _data_column(likelihood, error, variable):
    """`", column 'Hg'"` where a warping's refusal is of a column of the
    data -- the first link of the likelihood's own warping sees the data's
    columns as they are; any later link sees transformed ones."""
    if not likelihood._SINGLE_WARPING:
        return ""
    first = likelihood.warping
    if isinstance(first, _warp.ChainedWarping):
        first = first.warpings[0]
    labels = getattr(variable, "labels", None)
    if error.warping is not first or error.column is None:
        return ""
    if labels is None:
        return ""
    return f", column {labels[error.column]!r}"


def _power_below(n):
    """The largest power of two not above `n`, one at least."""
    return 1 << max(0, int(n).bit_length() - 1)


def _power_above(n):
    """The smallest power of two not below `n`."""
    return 1 << max(0, int(n - 1).bit_length())


def _first_rows(out, own, padded, per_location):
    """A padded batch's answer cut to its own `own` locations: every array
    whose leading axis holds the `padded` locations, or their rows."""
    def cut(value):
        if value is None or not hasattr(value, "shape") \
                or len(value.shape) == 0:
            return value
        if value.shape[0] == padded:
            return value[:own]
        if value.shape[0] == padded * per_location:
            return value[:own * per_location]
        return value
    return _tf.nest.map_structure(cut, out)


def _where_mask(container, where):
    """`where` as one boolean per location, or None for all of them.

    A string names a boolean metadata column -- a stored filter, which is
    what a block model has instead of being subsettable -- and indices
    become the mask they select.
    """
    return container._where_mask(where)


def _stored_n_sim(variable):
    """How many realizations `variable` holds, or None if it holds none.
    A vector or categorical variable keeps them on its components."""
    stores = [variable.simulations] \
        if getattr(variable, "simulations", None) is not None else []
    stores += [c.simulations
               for c in getattr(variable, "components", {}).values()
               if getattr(c, "simulations", None) is not None]
    return stores[0].shape[1] if stores else None


def _simulation_count(container, names, n_sim, keep):
    """The number of realizations a prediction into `container` draws.

    `None` takes the number the container's variables already hold, or 20.
    Under `keep` -- some locations visited, the rest keeping what they
    hold -- an existing store is written into, never reallocated, so a
    different number is refused before any batch runs: it would otherwise
    fail part way through, or with one realization be copied into every
    column without a word.
    """
    stored = {name: _stored_n_sim(container.variables[name])
              for name in names if name in container.variables}
    stored = {name: n for name, n in stored.items() if n is not None}
    if n_sim is None:
        return next(iter(stored.values()), 20)
    if keep:
        for name, count in stored.items():
            if count != n_sim:
                raise ValueError(
                    "%s holds %d realization(s) and the prediction was asked "
                    "for %d; predicting some locations writes into the "
                    "realizations the others keep, so the numbers must agree "
                    "(pass n_sim=None to take the stored one)"
                    % (name, count, n_sim))
    return n_sim


def refine(model, blocks: "_data.BlockSet3D", n_sim: "int | None" = None,
           split_on: "str | Sequence[str] | None" = None,
           tolerance: "float | None" = None, include_noise: bool = True,
           where: _types.Where = None,
           meshes: "Sequence[_data.Mesh3D] | None" = None,
           verbose: bool = False,
           by_expert: bool = False,
           expert_options: "dict[str, _Any] | None" = None,
           coherence: "float | None" = None
           ) -> "_data.BlockSet3D":
    """Predict on a block model, cutting finer wherever it cannot decide.

    Predicts on the coarse blocks, splits the ones still in doubt, predicts
    only what the split created, and repeats. Three criteria mark a block for
    splitting: the prediction at its sub-blocks falls on both sides of a
    cut-off or a category boundary, with realizations coherent enough to say
    the model places the boundary there
    (:meth:`~geoml.data.BlockSet3D.needs_splitting`);
    a neighbour is more
    than one level finer than it (:meth:`~geoml.data.BlockSet3D.unbalanced`);
    or a mesh passes through it (:meth:`~geoml.data.BlockSet3D.crossed_by`).

    The loop ends by itself. Each pass takes the blocks it splits one level
    finer, and no criterion marks a block already at the lattice's
    `max_levels`, so within that many passes every block is either settled or
    as fine as the block model was built to go.

    Parameters
    ----------
    model
        A trained model with a `predict` method, normally a
        :class:`VGPNetwork`.
    blocks
        The coarse block model to start from. Not modified: each pass builds
        a new one.
    n_sim
        Realizations to draw at every pass. `None` takes the number `blocks`
        already holds, or 20 where it holds none.
    split_on
        Which variables have a say in the decision. All of them by default.
    tolerance
        Deprecated, and without effect: a block is divided or it is not. It
        was the share of realizations that had to find a block divided, and
        will be removed.
    include_noise
        Passed to :meth:`VGPNetwork.predict`.
    where
        One boolean per block, the indices of the blocks worth modelling, or
        the name of a boolean metadata column holding the same. The rest are
        never predicted and never cut, and keep their missing values. Given
        once, against the blocks as they stand: the mask is carried across
        each split.
    meshes
        Surfaces and closed bodies whose crossings force a split. Costs a
        side test per sub-block of every splittable block, each pass.
    verbose
        Print what each pass cut.
    by_expert
        Predict each pass with :meth:`VGPNetwork.predict_by_expert`, so
        that memory does not grow with the number of experts.
    expert_options
        Keywords for :meth:`VGPNetwork.predict_by_expert` under
        `by_expert` -- `coverage`, `neighbours`, `grouping`, `slots`,
        `pack`.
    coherence
        The coherence a block needs to be cut, at least 0.2, in place of the
        threshold :meth:`~geoml.data.BlockSet3D.needs_splitting` works out
        from the realizations.

    Returns
    -------
    BlockSet3D
        The refined model, predicted throughout.

    Notes
    -----
    What decides a split carries no noise: the likelihood noise is
    integrated out rather than drawn, so a block never straddles a cut-off on
    account of spread that splitting cannot resolve.

    Only the blocks a pass creates are predicted. A block that was not split
    is the same block on the same support, and its value still stands.

    Written out, the loop is three calls -- predict, ask, split -- which is
    the way to stop part way and inspect a pass. See
    `docs/variable-block-models.md`.
    """
    keep = _where_mask(blocks, where)
    _data.blocks._check_coherence(coherence)
    if tolerance is not None:
        warnings.warn(
            "`tolerance` has no effect since 0.8.5 -- a block is divided "
            "where the prediction's sub-blocks straddle a cut-off, which is "
            "yes or no -- and will be removed", FutureWarning, stacklevel=2)

    # No total: the passes are not bounded by `max_levels`, since each one
    # marks a different set and a block still at level 0 can be marked by
    # any later pass -- as the field sharpens around its neighbours,
    # `unbalanced` reaches it. The loop stops when nothing is marked, and
    # there is no honest count to promise before that.
    with _progress.reporting("refine", None, "pass") as report:
        return _refine_passes(model, blocks, n_sim, split_on,
                              include_noise, keep, meshes, verbose, report,
                              by_expert, expert_options, coherence)


def _refine_passes(model, blocks, n_sim, split_on, include_noise,
                   keep, meshes, verbose, report, by_expert=False,
                   expert_options=None, coherence=None):
    """The body of :func:`refine`, one pass at a time. Separate only so that
    the reporting block can wrap a function that returns from its middle."""
    predict = model.predict
    if by_expert:
        def predict(*args, **kwargs):
            return model.predict_by_expert(*args, **kwargs,
                                           **(expert_options or {}))
    predict(blocks, n_sim=n_sim, include_noise=include_noise, where=keep)
    report(0, detail={"blocks": blocks.n_data})

    step = 0
    while True:
        undecided = blocks.needs_splitting(split_on, coherence=coherence)
        uneven = blocks.unbalanced()
        crossed = _np.zeros(blocks.n_data, dtype=bool)
        for mesh in (meshes or []):
            crossed |= blocks.crossed_by(mesh)
        mask = undecided | uneven | crossed
        if keep is not None:
            # a block nobody asked for holds nothing to decide and draws no
            # surface, so cutting it would only make more of nothing
            mask = mask & keep
        if not _np.any(mask):
            return blocks

        step += 1
        # what the pass cuts, each block under the first reason that holds
        # (the reasons overlap), so the three add up to the cut
        detail = {"cut": int(_np.count_nonzero(mask)),
                  "undecided": int(_np.count_nonzero(mask & undecided)),
                  "crossed": int(_np.count_nonzero(
                      mask & crossed & ~undecided)),
                  "levelled": int(_np.count_nonzero(
                      mask & uneven & ~undecided & ~crossed))}
        # `split` keeps the unsplit blocks first, then each parent's children
        # in sub-block order, which is how the mask follows them across
        children = blocks.rows_per_location
        blocks = blocks.split(mask)
        visit = blocks.unpredicted()
        if keep is not None:
            keep = _np.concatenate(
                [keep[~mask], _np.repeat(keep[mask], children)])
            visit = visit & keep
        predict(blocks, n_sim=n_sim, include_noise=include_noise,
                where=visit)
        detail["blocks"] = blocks.n_data
        report(step, detail=detail)
        if verbose:
            print("pass %d: cut %d block(s) (%d undecided, %d crossed by a "
                  "mesh, %d to level a jump), %d now"
                  % (step, detail["cut"], detail["undecided"],
                     detail["crossed"], detail["levelled"],
                     detail["blocks"]))


# What encodes the data in a trained VGP, and how each piece starts over.
# Every node of the latent network registers these per inducing set (see
# `BasicGP._set_parameters`); everything else is a hyperparameter.
_VARIATIONAL_STATE = {
    "alpha_white_": lambda shape: _srandom.rng().normal(scale=1e-3,
                                                        size=shape),
    "delta_": _np.ones,
    "bias_": _np.zeros,
}


def _terminal_gp_nodes(model):
    """The GP nodes nearest the likelihoods: from each leaf down through
    operation nodes, stopping at the first GP node.

    A leaf is often an operation node with no variational state of its own
    -- `Linear(cat, size=2)` over a rock GP, `LinearCombination(trend,
    metal_gp)` -- so the state that conditions on a likelihood's data is
    found below it. A node can be terminal for one likelihood and interior
    for another; it counts once.
    """
    found = []

    def visit(node):
        if isinstance(node, _latent.network._GPNode):
            if not any(node is seen for seen in found):
                found.append(node)
        elif isinstance(node, _latent.network._Operation):
            for parent in node.parents:
                visit(parent)
        elif isinstance(node, _latent.network._FunctionalLatentVariable):
            visit(node.parent)
        # a root has no state to free

    for leaf in model.leaves:
        visit(leaf)
    return found


def _fresh_variational_state(model, nodes=None):
    """Freeze what one fold cannot change; forget what it can.

    The variational state -- `alpha_white_*`, `delta_*` and `bias_*` on every
    node of the latent network -- is where the data lives in a trained VGP, so
    a fold model gets it factory-fresh: re-initialized, it is structurally
    ignorant of the held-out rows, and no iterations are spent forgetting
    them. Everything else (kernels, warpings, likelihood noise) is fixed where
    it stands -- the concession kriging cross-validation makes when it keeps
    the fitted variogram, made once and said out loud in `cross_validate`'s
    docstring. The fresh values are drawn from the package generator, so
    `geoml.set_seed` makes the whole procedure reproducible.

    `nodes` restricts the forgetting to those nodes (`refit="leaves"` passes
    the terminal GP nodes); every other node's state is frozen with the rest.
    A part of the state the model holds fixed stays where it is, fixed: a
    bias is, unless the node was given `bias=True`.
    """
    free = {id(parameter) for parameter in model._all_parameters
            if not parameter.fixed}
    for parameter in model._all_parameters:
        parameter.fix()

    for node in model._nodes() if nodes is None else nodes:
        for name, parameter in node.parameters.items():
            for prefix, init in _VARIATIONAL_STATE.items():
                if name.startswith(prefix) and id(parameter) in free:
                    shape = _np.asarray(parameter.get_value()).shape
                    parameter.set_value(init(shape))
                    parameter.unfix()
                    break


def cross_validate(model: VGPNetwork, folds: str = "fold",
                   refit: str = "variational", iterations: int = 200,
                   method: str = "full", epochs: int = 50,
                   n_sim: int = 20, n_nodes: int = 32,
                   path: _types.PathLike | None = None,
                   expert_options: "dict[str, _Any] | None" = None,
                   responsibilities: bool = False
                   ) -> "tuple[_data._SpatialData, _pd.DataFrame]":
    """Score a model on folds it never saw, with one short refit per fold.

    The trained model is saved once and one fold model is rebuilt from the
    file, around the data with the first fold removed; every later fold
    swaps its own training rows into that same model, restores the file's
    parameters and zeroes the optimizer's memory, all in place, so each
    fold starts exactly where a reloaded model would while the graphs
    traced for the first serve them all (a model rebuilt per fold leaves
    its graph machinery resident for the life of the process -- see
    Notes). Under `refit="variational"` the variational state -- the part
    of a trained model that encodes the data -- is re-initialized and every
    other parameter frozen, so the fold model starts ignorant of the
    held-out rows, and only that state is refitted. The fold model then
    predicts its held-out rows, and only those, into one shared copy of
    the training data. Folds partition the data, so every location ends up
    predicted by a model that never saw it.

    Scores are of *measurements*: the held-out values are samples, so each
    fold model is asked through :meth:`VGPNetwork.predict_measurements`.
    Categorical variables get no rows -- subset the returned container by
    fold and use the variable's own `compute_metrics`.

    Parameters
    ----------
    model
        A trained model. It is saved and copied; the original is untouched.
    folds
        Name of the metadata column holding the fold labels, as
        :meth:`~geoml.data.PointData.spatial_k_fold` writes. Any labelling
        works: a hole-id column gives leave-one-hole-out.
    refit
        `"variational"` to refit the variational state alone, re-initialized
        on every node; `"leaves"` to re-initialize and refit it on the
        terminal GP nodes only -- the GP nearest each likelihood, found from
        the leaf down through operation nodes -- keeping the interior (a
        `GPWalk`'s field, a shared parent) as all the data taught it --
        measured to score 20% past the honest reference on Jura, the
        interior remembering the held-out rows, so a diagnostic of that
        memory rather than a score (E2 in `docs/cross-validation.md`); or
        `"all"` to warm-start every trainable parameter from its trained
        value and continue on the reduced data.
    iterations
        Training iterations per fold, under `method="full"`. Ignored under
        `method="svi"`, which counts in `epochs`.
    method
        `"full"` to refit each fold on all its data at every iteration, or
        `"svi"` to refit in minibatches of
        `options.training_batch_size`, or `"by_expert"` to refit with
        :meth:`VGPNetwork.train_by_expert`, predict the held-out rows with
        :meth:`VGPNetwork.predict_by_expert` and draw their measurements by
        expert too -- the same choice as
        :meth:`VGPNetwork.train_full` against
        :meth:`VGPNetwork.train_svi`, and worth making for the same
        reason: a fold refit costs the whole reduced data set per
        iteration whatever is frozen, so a model too large to train
        full-batch is too large to cross-validate that way.
    epochs
        Passes over each fold's data, under `method="svi"` or
        `method="by_expert"`. A separate
        argument from `iterations` because the two count different things:
        an epoch is one visit to the data in batches, so it is many
        gradient steps, and the numbers that make sense for one are wrong
        for the other.
    n_sim
        Latent realizations, for the out-of-fold predictions and the
        measurement samples alike.
    n_nodes
        Noise values per realization in the measurement samples.
    path
        Where to keep the saved model and its fold copies. A temporary
        directory, removed at the end, unless one is given.
    expert_options
        Keywords for :meth:`VGPNetwork.train_by_expert` under
        `method="by_expert"`.
    responsibilities
        Whether each fold model also gives its held-out measurements their
        responsibilities (:meth:`VGPNetwork.responsibilities`), filed on
        the out-of-fold container as
        `<variable>/responsibilities/<component>` for every variable whose
        likelihood is a mixture -- the answer read out of fold, which is
        the only honest one.

    Returns
    -------
    oof : container
        A copy of the training data -- every variable and metadata column,
        the fold labels included -- carrying out-of-fold predictions and
        simulations, plus one metadata column per scored component
        (`pit_<variable>`, or `pit_<variable>_<component>`) holding where
        each measurement fell inside its own predictive distribution, and
        the out-of-fold responsibilities if asked for. It
        saves with `to_zarr` and opens with `open` like any container.
    scores : pandas.DataFrame
        One row per scored component and fold, in the folds' sorted order,
        then one per component pooled over every fold, whose `fold` is
        `"all"`. The columns: `n`, the held-out measurements scored;
        `rmse`, `mae` and `bias` of the mean of the measurement samples
        against them, the bias being that mean minus the measurement;
        `r_squared`, that mean's coefficient of determination against
        them (:func:`geoml.metrics.r_squared`, the pooled row's against
        every fold's measurements together); `crps`, from the samples; `goodness`, of the samples' interval
        coverage; `variable`; `component`, the variable's own name for a
        scalar one; and `fold`, the fold's label.

    See Also
    --------
    conformalize : calibrate interval widths on the PIT columns.
    geoml.data.PointData.spatial_k_fold : folds that mimic a prediction task.

    Notes
    -----
    The hyperparameters and the warping were fitted on all the data,
    including each fold's -- the concession kriging cross-validation also
    makes when it keeps the variogram fixed. Design record and measurements:
    `docs/cross-validation.md`.

    Under `method="svi"` the convergence rule, if `options.training_tolerance`
    is set, reads one value an epoch -- the mean bound over its batches --
    rather than one an iteration, so it needs a few epochs before it can
    fire at all. On a short refit that is worth knowing: too few epochs and
    the rule never speaks; the cap does the stopping.

    Memory is flat across folds by construction. TensorFlow keeps the graph
    machinery of a differentiated function resident after the function
    dies, so a fold model built and dropped per fold cost 2.6 GB a fold on
    a 5000-row copy of a real model and took a five-fold run on the full
    data past a 62 GB machine; one model with its rows swapped costs one
    model, and the same run measured 3.2 GB in total and 3.8x faster, the
    rebuild, the retrace and any XLA compilation being paid once.
    """
    data = model.data
    labels = _np.asarray(data.get_metadata(folds))
    if _pd.isna(labels).any():
        raise ValueError(
            "every location needs a fold; column '%s' has missing entries"
            % folds)
    fold_names = _np.unique(labels)
    if fold_names.size < 2:
        raise ValueError(
            "cross-validation needs at least 2 folds; column '%s' holds %d"
            % (folds, fold_names.size))
    if refit not in ("variational", "leaves", "all"):
        raise ValueError(
            "refit must be 'variational', 'leaves' or 'all', got %r"
            % (refit,))
    if method not in ("full", "svi", "by_expert"):
        raise ValueError(
            "method must be 'full', 'svi' or 'by_expert', got %r"
            % (method,))
    if responsibilities and not any(
            isinstance(lik, (_lk.Mixture, _lk.LikelihoodMixture))
            for lik in model.likelihoods):
        raise ValueError(
            "no variable in this model has a mixture likelihood, and "
            "responsibilities are a mixture's answer")

    cleanup = path is None
    if cleanup:
        path = _tempfile.mkdtemp(prefix="geoml_cv_")
    saved = _os.path.join(path, "model")

    # one shared answer sheet: every fold writes only the rows it held out,
    # and the folds partition the data, so nothing stale survives the loop
    oof = data[_np.ones(data.n_data, dtype=bool)]
    for v in model.variables:
        oof.variables[v].allocate_simulations(n_sim)

    rows = []
    acc = {}
    pit = {}
    with _progress.reporting("cross_validate", len(fold_names),
                             "fold") as report:
        try:
            _persistence.save_model(model, saved)
            fold_model = None
            for done, fold in enumerate(fold_names):
                report(done)
                held = labels == fold
                if fold_model is None:
                    # Rebuilt from the file once, around the first fold's rows.
                    # Every later fold swaps its rows in, restores the file's
                    # parameters and zeroes the optimizer's memory, all in
                    # place, so it starts exactly where a reloaded model would
                    # while the graphs traced for the first fold serve it. A
                    # model rebuilt per fold left 2.6 GB of graph machinery
                    # behind each time (TensorFlow never returns it; see
                    # `_training_step`), which is what took a five-fold run on
                    # the Tom v6 model past the machine's memory.
                    fold_model = _cast(
                        VGPNetwork,
                        _persistence.load_model(saved, data=data[~held]))
                    value, shape, position, _, _ = \
                        fold_model.get_parameter_values(complete=True)
                else:
                    fold_model._set_data(data[~held])
                    fold_model.update_parameters(value, shape, position)
                    fold_model._reset_optimizer()
                if refit == "variational":
                    _fresh_variational_state(fold_model)
                elif refit == "leaves":
                    _fresh_variational_state(
                        fold_model, nodes=_terminal_gp_nodes(fold_model))
                # the batch size rides in the model's own options, so the fold
                # copy already has whatever the original was trained with
                if method == "svi":
                    fold_model.train_svi(epochs=epochs)
                elif method == "by_expert":
                    fold_model.train_by_expert(epochs=epochs,
                                               **(expert_options or {}))
                else:
                    fold_model.train_full(max_iter=iterations)
                if method == "by_expert":
                    fold_model._predict_by_expert(
                        oof, n_sim, where=held, check_measurements=False)
                else:
                    fold_model._predict(oof, n_sim, True, held,
                                        check_measurements=False)
                if responsibilities:
                    # grouped as the prediction above is
                    fold_model.responsibilities(
                        oof, where=held, by_expert=method == "by_expert")

                held_points = oof[held]
                held_rows = _np.flatnonzero(held)

                # the truth is small -- one value a row per column -- so
                # it is read once for the fold and indexed per batch; only
                # the samples are large enough to be worth streaming
                truths = {v: _measured_truth(held_points.variables[v])
                          for v, _ in fold_model._measured_variables()}

                # One pass over the fold's samples, a batch at a time, folding
                # each into sufficient statistics -- counts and sums, never
                # means of means, since batches differ in size. The samples are
                # the only large thing here and this way none of them outlives
                # its batch.
                fold_acc = {}
                for batch, samples in fold_model.measurement_batches(
                        held_points, n_sim=n_sim, n_nodes=n_nodes,
                        by_expert=method == "by_expert"):
                    for v, sample in samples.items():
                        y_true, has_value, components = truths[v]
                        for c, component in enumerate(components):
                            measured = has_value[batch, c]
                            if not measured.any():
                                continue
                            truth = y_true[batch, c][measured]
                            draw = sample[measured, c, :]
                            _accumulate(fold_acc.setdefault(
                                (v, component), _fresh_scores()), truth, draw)

                            # what `conformalize` calibrates on
                            stored = pit.setdefault(
                                (v, component),
                                _np.full(data.n_data, _np.nan))
                            stored[held_rows[batch][measured]] = _pit(
                                draw, truth)

                for key, a in fold_acc.items():
                    v, component = key
                    rows.append(dict(_scores_from(a), variable=v,
                                     component=component, fold=fold))
                    pooled = acc.setdefault(key, _fresh_scores())
                    _merge(pooled, a)
            report(len(fold_names))
        finally:
            if cleanup:
                _shutil.rmtree(path, ignore_errors=True)

    for (v, component), a in acc.items():
        rows.append(dict(_scores_from(a), variable=v, component=component,
                         fold="all"))

    for (v, component), column in pit.items():
        oof.add_metadata(_pit_column(v, component), column)

    return oof, _pd.DataFrame(rows)


def score_measurements(model: VGPNetwork, data: "_data._SpatialData",
                       n_sim: int = 20, n_nodes: int = 32,
                       where: _types.Where = None, by_expert: bool = False,
                       expert_options: "dict[str, _Any] | None" = None
                       ) -> _pd.DataFrame:
    """Score a model's measurement samples against the measurements a
    container holds.

    The samples are drawn a batch of locations at a time, as
    :meth:`VGPNetwork.measurement_batches` yields them, and folded into
    counts and sums as they come, so no more than a batch of them is held
    whatever the size of `data`. The scores are those
    :func:`cross_validate` reports, with the same arithmetic: on data the
    model was trained from they are in-sample, on data it never saw they
    are held out. Only the measured locations are drawn. Categorical
    variables get no rows, nor does a variable `data` does not hold, nor a
    component measured at none of the locations scored.

    Parameters
    ----------
    model
        The trained model.
    data
        Locations holding measurements of the model's variables, as points.
    n_sim
        Latent realizations per location.
    n_nodes
        Equal-share noise values per realization.
    where
        The locations to score -- one boolean per location, their indices,
        or the name of a boolean metadata column; all of them by default.
    by_expert
        Draw each group of locations from only the experts active there,
        as :meth:`VGPNetwork.predict_by_expert` groups them.
    expert_options
        Keywords for the grouping under `by_expert`, as
        :meth:`VGPNetwork.measurement_batches` takes them.

    Returns
    -------
    pandas.DataFrame
        One row per scored component: `n` (the measurements scored),
        `rmse`, `mae`, `bias` (the samples' mean minus the measurement),
        `r_squared` (that mean's coefficient of determination), `crps`,
        `goodness`, `variable` and `component`.

    See Also
    --------
    cross_validate : the same scores, out of fold.
    VGPNetwork.predict_measurements : the samples, returned whole.
    """
    truths = {v: _measured_truth(data.variables[v])
              for v, _ in model._measured_variables() if v in data.variables}
    # only the measured rows are drawn: the rest have nothing to score
    mask = _where_mask(data, where)
    measured = _np.any([has.any(axis=1) for _, has, _ in truths.values()]
                       or [_np.zeros(data.n_data, dtype=bool)], axis=0)
    mask = measured if mask is None else mask & measured
    columns = ["n", "rmse", "mae", "bias", "r_squared", "crps", "goodness",
               "variable", "component"]
    if not mask.any():
        return _pd.DataFrame(columns=columns)
    acc = {}
    for batch, samples in model.measurement_batches(
            data, n_sim=n_sim, n_nodes=n_nodes, where=mask,
            by_expert=by_expert, expert_options=expert_options):
        for v, sample in samples.items():
            if v not in truths:
                continue
            y_true, has_value, components = truths[v]
            for c, component in enumerate(components):
                here = has_value[batch, c]
                if not here.any():
                    continue
                _accumulate(acc.setdefault((v, component), _fresh_scores()),
                            y_true[batch, c][here], sample[here, c, :])
    return _pd.DataFrame([dict(_scores_from(a), variable=v,
                               component=component)
                          for (v, component), a in acc.items()],
                         columns=columns)

def _fresh_scores():
    """An empty accumulator for one component's held-out scores.

    Sufficient statistics rather than the scores themselves, so that a fold
    read in batches and a pooling read fold by fold are the same arithmetic:
    sums and a count, never a mean of means, which would weight a short
    batch like a long one. The truth's spread, which `r_squared` divides
    by, is carried as its mean and the sum of squares about it
    (`truth_mean`, `truth_m2`) and pooled by Chan's rule, a raw sum of
    squares losing its digits to cancellation where the values are large.
    """
    return {"n": 0, "sse": 0.0, "sae": 0.0, "se": 0.0, "crps": 0.0,
            "truth_mean": 0.0, "truth_m2": 0.0,
            "observed": None, "nominal": None}


def _pool_spread(a, n, mean, m2):
    """Fold `n` values of mean `mean` and squares about it `m2` into the
    truth's spread `a` holds, before `a["n"]` counts them."""
    total = a["n"] + n
    if total == 0:
        return
    delta = mean - a["truth_mean"]
    a["truth_m2"] += m2 + delta ** 2 * a["n"] * n / total
    a["truth_mean"] += delta * n / total


def _accumulate(a, truth, draw):
    """Fold one batch of measured rows into an accumulator."""
    point = draw.mean(axis=1)
    n = int(truth.size)
    nominal, observed = _metrics.coverage(truth, draw)

    mean = float(truth.mean())
    _pool_spread(a, n, mean, float(((truth - mean) ** 2).sum()))
    a["n"] += n
    a["sse"] += float(((point - truth) ** 2).sum())
    a["sae"] += float(_np.abs(point - truth).sum())
    a["se"] += float((point - truth).sum())
    a["crps"] += float(_metrics.crps(truth, draw)) * n
    a["nominal"] = nominal
    a["observed"] = observed * n if a["observed"] is None \
        else a["observed"] + observed * n


def _merge(into, other):
    """Fold one accumulator into another -- a fold into the pooled row."""
    _pool_spread(into, other["n"], other["truth_mean"], other["truth_m2"])
    for key in ("n", "sse", "sae", "se", "crps"):
        into[key] += other[key]
    into["nominal"] = other["nominal"]
    into["observed"] = other["observed"] if into["observed"] is None \
        else into["observed"] + other["observed"]


def _scores_from(a):
    """The reported scores of one accumulator."""
    n = a["n"]
    return {
        "n": n,
        "rmse": float(_np.sqrt(a["sse"] / n)),
        "mae": a["sae"] / n,
        "bias": a["se"] / n,
        # as `metrics.r_squared`, NaN where the measurements do not vary
        "r_squared": 1 - a["sse"] / a["truth_m2"] if a["truth_m2"] > 0
        else float("nan"),
        "crps": a["crps"] / n,
        "goodness": _metrics.goodness(a["nominal"], a["observed"] / n),
    }


def _measured_truth(variable):
    """`(values, measured, components)` of a variable's measurements: the
    values `(n_data, n_columns)` in the variable's own units, as the
    measurement samples come, a boolean per value, and a name per column.

    `get_measurements` is the model's door, and hands a composition's parts
    over as fractions of the whole; compared with samples in the parts'
    own units, a composition declared in percent was scored against numbers
    a hundred times too small.

    A censored entry is not a value: its number is a limit, and scoring
    samples against it as if it were measured would reward a model for
    putting the ground at the limit. It counts as unmeasured here, for every
    score, PIT and calibration this feeds; `predict` writes it a
    `plimit_*` column instead (`_MeasurementCheck`).
    """
    values, has_value = variable.get_measurements()
    values = _np.asarray(variable.from_model_units(
        _np.asarray(values, dtype=float)), dtype=float)
    has_value = _np.asarray(has_value)
    if values.ndim == 1:
        values = values[:, None]
    if has_value.ndim == 1:
        has_value = has_value[:, None]
    has_value = _np.broadcast_to(has_value == 1, values.shape) \
        & (_censoring_codes(variable).reshape(values.shape) == 0)
    parts = getattr(variable, "labels", None)
    return values, has_value, [variable.name] if parts is None \
        else list(parts)


def _pit(draws, truth):
    """Where each value of `truth` falls among its row of `draws`, as a
    share -- mid-rank, so ties split evenly."""
    return (draws < truth[:, None]).mean(axis=1) \
        + 0.5 * (draws == truth[:, None]).mean(axis=1)


class _MeasurementCheck:
    """The PITs and the warped values of a prediction's measured rows,
    written batch by batch (`VGPNetwork._measurement_check`)."""

    def __init__(self, model, newdata, truths, rows, codes):
        self.model = model
        self.newdata = newdata
        self.truths = truths
        self.rows = rows
        self.codes = codes
        self.pit = {}

    def column(self, name):
        """The metadata column `name`, or one of missing values."""
        if name in self.newdata.metadata:
            return _np.asarray(self.newdata.get_metadata(name),
                               dtype=float).copy()
        return _np.full(self.newdata.n_data, _np.nan)

    def add(self, batch, samples):
        """Writes the PITs of `batch`'s measured rows, from its samples,
        their warped values, and for a censored entry the probability the
        samples give the side of its limit the report names."""
        for (v, _), values in zip(self.model._measured_variables(), samples):
            sample = self.model.data.variables[v].from_model_units(
                _np.asarray(values))
            truth, has, components = self.truths[v]
            for c, component in enumerate(components):
                measured = has[batch, c] & self.rows[batch]
                if not measured.any():
                    continue
                key = _pit_column(v, component)
                if key not in self.pit:
                    self.pit[key] = self.column(key)
                self.pit[key][batch[measured]] = _pit(
                    sample[measured, c, :], truth[batch, c][measured])
                self.newdata.add_metadata(key, self.pit[key])
            for c, component in enumerate(components):
                side = self.codes[v][batch, c] * self.rows[batch]
                censored = side != 0
                if not censored.any():
                    continue
                key = _pit_column(v, component).replace("pit_", "plimit_", 1)
                if key not in self.pit:
                    self.pit[key] = self.column(key)
                draws = sample[censored, c, :]
                limit = truth[batch, c][censored][:, None]
                below = _np.mean(draws < limit, axis=1)
                self.pit[key][batch[censored]] = _np.where(
                    side[censored] < 0, below, 1.0 - below)
                self.newdata.add_metadata(key, self.pit[key])
        here = _np.zeros(self.newdata.n_data, dtype=bool)
        here[batch] = True
        self.model._write_warped(self.newdata, self.rows & here,
                                 self.column)


def _pit_column(name, component):
    """The metadata column a component's PITs are kept in, by `predict`
    and, out of fold, by `cross_validate`."""
    if component is None or component == name:
        return "pit_%s" % name
    return "pit_%s_%s" % (name, component)


class ConformalCalibration:
    """Interval coverage repaired from out-of-fold PIT values.

    Split conformal prediction on the score :math:`|u - 1/2|`, where `u` is
    where a held-out measurement fell inside its own predictive
    distribution. :meth:`nominal` answers: at what level must a central
    interval be cut so that it covers a given share of fresh measurements?
    For a calibrated model that is the share itself; an overconfident model
    is told to cut wider and a hedging one narrower. The conformal quantile
    carries the finite-sample guarantee -- coverage at least the share asked
    for -- under exchangeability of the calibration scores with the
    prediction's.

    Parameters
    ----------
    pit
        Probability integral transform values, one per calibration
        measurement, as :func:`cross_validate` stores them.

    Raises
    ------
    ValueError
        If no finite PIT values are given.

    Notes
    -----
    Spatial data is not exchangeable point by point, which is what the folds
    are for: built to mimic the prediction task, they draw the calibration
    scores from conditions like deployment's. The intervals are of
    measurements -- the ground is never observed.

    The repair is bounded by the ensemble: an interval cut from samples
    cannot reach past their range, so `nominal(q) == 1.0` means the model was
    too sure for its samples to say how much wider the interval should be.
    Raise `n_sim` or `n_nodes`, or reconsider the model.

    References
    ----------
    Vovk, V., Gammerman, A. and Shafer, G. (2005) *Algorithmic Learning in a
    Random World*. Springer.
    """

    def __init__(self, pit: _types.ArrayLike):
        pit = _np.asarray(pit, dtype=float).ravel()
        pit = pit[_np.isfinite(pit)]
        if pit.size == 0:
            raise ValueError("there are no PIT values to calibrate on")
        self._scores = _np.sort(_np.abs(pit - 0.5))

    def nominal(self, coverage: float) -> float:
        """The level to cut a central interval at, to cover `coverage`.

        Parameters
        ----------
        coverage
            The share of fresh measurements the interval should contain.

        Returns
        -------
        float
            The level to pass to :meth:`interval`, between 0 and 1. A value
            of 1 means the calibration data cannot say how much wider the
            interval must be.
        """
        n = self._scores.size
        k = int(_np.ceil((n + 1) * float(coverage)))
        if k > n:
            return 1.0
        return min(1.0, 2.0 * float(self._scores[k - 1]))

    def interval(self, samples: _types.ArrayLike, coverage: float = 0.9
                 ) -> "tuple[_types.FloatArray, _types.FloatArray]":
        """A calibrated central interval per row of measurement samples.

        Parameters
        ----------
        samples
            One component's measurement samples, of shape
            `(n_data, n_samples)`, as :meth:`VGPNetwork.predict_measurements`
            returns them once sliced to the component.
        coverage
            The share of fresh measurements the interval should cover.

        Returns
        -------
        lower, upper : ndarray
            One bound per location, of shape `(n_data,)`.
        """
        level = self.nominal(coverage)
        samples = _np.asarray(samples, dtype=float)
        lower = _np.quantile(samples, max(0.0, 0.5 - level / 2), axis=-1)
        upper = _np.quantile(samples, min(1.0, 0.5 + level / 2), axis=-1)
        return lower, upper


def conformalize(oof: "_data._SpatialData", name: str,
                 component: str | None = None) -> ConformalCalibration:
    """Build a conformal calibration from a cross-validation.

    Reads the out-of-fold PIT column :func:`cross_validate` left on its
    container.

    Parameters
    ----------
    oof
        The container :func:`cross_validate` returned.
    name
        The variable.
    component
        Which component, when the variable is a vector or compositional one.

    Returns
    -------
    ConformalCalibration
        Calibrated on that component's out-of-fold measurements.

    Examples
    --------
    >>> oof, scores = geoml.models.cross_validate(model)
    >>> calibration = geoml.models.conformalize(oof, "grade")
    >>> samples = model.predict_measurements(new_points)["grade"]
    >>> lower, upper = calibration.interval(samples[:, 0, :], coverage=0.9)
    """
    return ConformalCalibration(oof.get_metadata(_pit_column(name, component)))


class StructuralField(_GPModel):
    """Structural field modeling based on gradient data."""
    def __init__(self, tangents, covariance, normals=None, mean_vector=None,
                 options=None):
        super().__init__(options=options)

        self.tangents = tangents
        self.normals = normals
        self.covariance = self._register(covariance)
        self.covariance.set_limits(self.tangents)

        if mean_vector is None:
            # initialized as vertical
            mean_vector = _np.zeros(self.tangents.n_dim)
            mean_vector[-1] = 1

        self.training_log = []
        self.optimizer = _tf.keras.optimizers.Adam(
            _tf.keras.optimizers.schedules.ExponentialDecay(1e-2, 1, 0.999),
            amsgrad=True
        )

        self._add_parameter(
            "mean_vector",
            _gpr.UnitColumnNormParameter(
                _np.array(mean_vector, ndmin=2).T,
                - _np.ones([self.tangents.n_dim, 1]),
                _np.ones([self.tangents.n_dim, 1]))
        )
        self._add_parameter("noise",
                            _gpr.PositiveParameter(1e-4, 1e-6, 10, fixed=True))

        if self.normals is None:
            # noise not used
            self.parameters["noise"].fix()

        # pre_computations
        self._pre_computations.update({
            "log_likelihood": _tf.Variable(_tf.constant(0.0, _tf.float64)),
        })

        # cleared here and filled by `refresh()`, as in `GP`
        self.cov: _Any = None
        self.cov_chol: _Any = None
        self.cov_inv: _Any = None
        self.scale: _Any = None
        self.alpha: _Any = None
        self.y: _Any = None
        self.all_coordinates: _Any = None
        self.all_directions: _Any = None

    def __repr__(self):
        s = "Gaussian process structural field model\n\n"
        s += "Kernel:\n"
        s += str(self.covariance)
        return s

    def set_learning_rate(self, rate):
        self.optimizer = _tf.keras.optimizers.Adam(
            _tf.keras.optimizers.schedules.ExponentialDecay(rate, 1, 0.999),
            amsgrad=True
        )

    def refresh(self, jitter=1e-9):
        with _tf.name_scope("structural_field_refresh"):
            mean_vector = self.parameters["mean_vector"].get_value()

            all_coordinates = self.tangents.coordinates
            all_directions = self.tangents.directions
            all_data = self.tangents.n_data

            noise = _tf.zeros([self.tangents.n_data], dtype=_tf.float64)
            y = _tf.zeros([self.tangents.n_data], dtype=_tf.float64)

            if self.normals is not None:
                all_coordinates = _np.concatenate([
                    all_coordinates, self.normals.coordinates
                ], axis=0)
                all_directions = _np.concatenate([
                    all_directions, self.normals.directions
                ], axis=0)
                all_data += self.normals.n_data

                noise = _tf.concat([
                    noise,
                    _tf.ones([self.normals.n_data], dtype=_tf.float64)
                ], axis=0) * self.parameters["noise"].get_value()

                y = _tf.concat([
                    y, _tf.ones([self.normals.n_data], dtype=_tf.float64)
                ], axis=0)

            self.all_coordinates = _tf.constant(all_coordinates, _tf.float64)
            self.all_directions = _tf.constant(all_directions, _tf.float64)

            self.cov = self.covariance.self_covariance_matrix_d2(
                self.all_coordinates, self.all_directions
            )
            self.scale = _tf.reduce_max(_tf.linalg.diag_part(self.cov))
            self.cov = self.cov / self.scale

            eye = _tf.eye(all_data, dtype=_tf.float64)
            noise = _tf.linalg.diag(noise + jitter)

            self.cov_chol = _tf.linalg.cholesky(self.cov + noise)
            self.cov_inv = _tf.linalg.cholesky_solve(self.cov_chol, eye)

            y = y[:, None] - _tf.matmul(all_directions, mean_vector)
            # y = y / _tf.sqrt(self.scale)
            self.alpha = _tf.matmul(self.cov_inv, y)
            self.y = y

    @_tf.function
    def log_likelihood(self, jitter=1e-9):
        self.refresh(jitter)

        with _tf.name_scope("structural_field_log_likelihood"):
            fit = -0.5 * _tf.reduce_sum(self.y * self.alpha)
            det = - _tf.reduce_sum(_tf.math.log(
                _tf.linalg.diag_part(self.cov_chol)))
            const = -0.5 * _tf.constant(
                self.tangents.n_data * self.tangents.n_dim * _np.log(2*_np.pi),
                _tf.float64)
            log_lik = fit + det + const

            self._pre_computations["log_likelihood"].assign(log_lik)
            return log_lik

    def train(self, max_iter=1000):
        model_variables = [pr.variable for pr in self._all_parameters
                           if not pr.fixed]

        def loss():
            return - self.log_likelihood(self.options.jitter)

        for i in range(max_iter):
            # self.optimizer.minimize(loss, model_variables)
            _tftools.training_step(self.optimizer, loss, model_variables)

            for pr in self._all_parameters:
                pr.refresh()

            current_log_lik = self._pre_computations["log_likelihood"].numpy()
            self.training_log.append(current_log_lik)

            if self.options.verbose:
                print("\rIteration %s | Log-likelihood: %s" %
                      (str(i + 1), str(current_log_lik)), end="")

        if self.options.verbose:
            print("\n")

    @_tf.function
    def predict_raw(self, x_new, jitter=1e-9):
        self.refresh(jitter)

        with _tf.name_scope("Prediction"):
            mean_vector = self.parameters["mean_vector"].get_value()

            # mean of field
            cov_new = self.covariance.covariance_matrix_d1(
                x_new, self.all_coordinates, self.all_directions) / self.scale

            mu = _tf.matmul(cov_new, self.alpha)
            mu = mu + _tf.matmul(x_new, mean_vector)

            # variance of gradient along mean direction
            cov_new = self.covariance.covariance_matrix_d2(
                x_new, self.all_coordinates,
                _tf.transpose(mean_vector), self.all_directions
            ) / self.scale

            point_var = self.covariance.point_variance(x_new)[:, None]
            explained_var = _tf.reduce_sum(
                _tf.matmul(cov_new, self.cov_inv) * cov_new,
                axis=1, keepdims=True)
            var = _tf.maximum(point_var - explained_var, 0.0)

            return mu, var

    @_tf.function
    def predict_raw_directions(self, x_new, x_new_dir, jitter=1e-9):
        self.refresh(jitter)

        with _tf.name_scope("Prediction"):
            mean_vector = self.parameters["mean_vector"].get_value()

            cov_new = self.covariance.covariance_matrix_d2(
                x_new, self.all_coordinates,
                x_new_dir, self.all_directions) / self.scale

            mu = _tf.matmul(cov_new, self.alpha)
            mu = mu + _tf.matmul(x_new_dir, mean_vector)

            point_var = self.covariance.point_variance(x_new)[:, None]
            explained_var = _tf.reduce_sum(
                _tf.matmul(cov_new, self.cov_inv) * cov_new,
                axis=1, keepdims=True)
            var = _tf.maximum(point_var - explained_var, 0.0)

            return mu, var

    def predict(self, newdata, variable):
        """
        Makes a prediction on the specified coordinates.

        Parameters
        ----------
        newdata :
            A reference to a spatial points object of compatible dimension.
            The object's variables are updated.
        variable : str
            Name of output variable.
        """
        if self.tangents.n_dim != newdata.n_dim:
            raise ValueError("dimension of newdata is incompatible with model")

        # managing variables
        newdata.add_continuous_variable(variable)

        # prediction in batches
        batch_id = self.options.batch_index(newdata.n_data)
        n_batches = len(batch_id)

        for i, batch in enumerate(batch_id):
            if self.options.verbose:
                print("\rProcessing batch %s of %s       "
                      % (str(i + 1), str(n_batches)), end="")

            if isinstance(newdata, _data.DirectionalData):
                mu, var = self.predict_raw_directions(
                    _tf.constant(newdata.coordinates[batch], _tf.float64),
                    _tf.constant(newdata.directions[batch], _tf.float64),
                    jitter=self.options.jitter
                )
            else:
                mu, var = self.predict_raw(
                    _tf.constant(newdata.coordinates[batch], _tf.float64),
                    jitter=self.options.jitter)
            # `update` names the columns the way the likelihoods fill them:
            # `average_sim` is the prediction and `mean`/`variance` the
            # latent pair. This model has no likelihood and no warping to
            # separate them -- the potential field is the latent value --
            # so the prediction is the mean itself.
            output = {"average_sim": _tf.squeeze(mu),
                      "mean": _tf.squeeze(mu),
                      "variance": _tf.squeeze(var)}

            newdata.variables[variable].update(batch, **output)

        if self.options.verbose:
            print("\n")


class _EnsembleModel(_GPModel):
    def __init__(self, options=None):
        super().__init__(options)
        self.models = []
        self.variable = None

    def set_learning_rate(self, rate):
        for model in self.models:
            model.set_learning_rate(rate)

    def predict(self, newdata):
        """
        Makes a prediction on the specified coordinates.

        Parameters
        ----------
        newdata :
            A reference to a spatial points object of compatible dimension.
            The object's variables are updated.
        """
        if self.n_dim != newdata.n_dim:
            raise ValueError("dimension of newdata is incompatible with model")

        if self.variable not in newdata.variables.keys():
            self.models[0].data.variables[self.variable].copy_to(newdata)
        prediction_input = self.models[0].data \
            .variables[self.variable].prediction_input()

        # prediction in batches
        batch_id = self.options.batch_index(newdata.n_data,
                                            self.options.prediction_batch_size)
        n_batches = len(batch_id)

        for i, batch in enumerate(batch_id):
            if self.options.verbose:
                print("\rProcessing batch %s of %s       "
                      % (str(i + 1), str(n_batches)), end="")

            outputs = [model.predict_raw(
                _tf.constant(newdata.coordinates[batch], _tf.float64),
                jitter=self.options.jitter, **prediction_input)
                for model in self.models]

            output = self.combine(outputs)

            newdata.variables[self.variable].update(batch, **output)

        if self.options.verbose:
            print("\n")

    @staticmethod
    def combine(outputs):
        weights = _tf.stack([out["weights"] for out in outputs], axis=1)
        # weights = 1 / (1 - weights + 1e-6)
        weights = weights / _tf.reduce_sum(weights, axis=1, keepdims=True)

        mu = _tf.stack([out["mean"] for out in outputs], axis=1)
        mu = _tf.reduce_sum(weights * mu, axis=1)

        var = _tf.stack([out["variance"] for out in outputs], axis=1)
        var = _tf.reduce_sum(weights ** 2 * var, axis=1)

        combined = {"mean": mu, "variance": var}

        if "probabilities" in outputs[0].keys():
            prob = _tf.stack([out["probabilities"] for out in outputs], axis=2)
            prob = _tf.reduce_sum(weights[:, None, :] * prob, axis=2)
            combined["probabilities"] = prob

        if "quantiles" in outputs[0].keys():
            quant = _tf.stack([out["quantiles"] for out in outputs], axis=2)
            quant = _tf.reduce_sum(weights[:, None, :] * quant, axis=2)
            combined["quantiles"] = quant

        return combined


class GPEnsemble(_EnsembleModel):
    """An ensemble of Gaussian processes."""
    def __init__(self, data, variable, covariance, warping=None, directional_data=None,
                 use_trend=False, options=None):
        """
        An ensemble of Gaussian processes.

        This model combines independent GPs into a consolidated prediction using the Product of Experts approach.
        It is preferable to divide the data spatially instead of randomly, so that each expert can focus on a
        specific region of the space.

        Parameters
        ----------
        data
            A list or tuple of `PointData` objects.
        variable : str
            The name of the variable to be modelled. Must be present in all data objects.
        covariance
            The covariance function to build the covariance matrices.
        warping
            An object from the `warping` module. If None, the data is assumed to have zero mean and unit variance.
        directional_data
            A `DirectionalData` object from the ´data´ module. The corresponding variable will be used as the gradient
            of the modelled field.
        use_trend : bool
            If `True`, will model a linear trend in the data in addition to the GP.
        options : GPOptions
            Additional configurations.
        """
        super().__init__(options)
        if not isinstance(data, (tuple, list)):
            raise ValueError("data must be a list or tuple containing"
                             "data objects")
        if directional_data is None:
            directional_data = [None for _ in data]
        elif not isinstance(directional_data, (tuple, list)):
            raise ValueError("directional_data must be a list or tuple containing"
                             "data objects or None")

        dims = set([d.n_dim for d in data])
        if len(dims) != 1:
            raise Exception("all data objects must have the same dimension")
        self._n_dim = list(dims)[0]

        self.models = [GP(
            data=d,
            variable=variable,
            covariance=_copy.deepcopy(covariance),
            warping=_copy.deepcopy(warping),
            directional_data=dd,
            use_trend=use_trend,
            options=options)
            for d, dd in zip(data, directional_data)]
        for model in self.models:
            self._register(model)

        self.variable = variable

    def __repr__(self):
        s = "Gaussian process ensemble\n\n" \
            "Models: %d\n\n" % len(self.models)
        s += "Variable: " + self.variable + "\n"
        return s

    def train(self, max_iter=1000):
        for i, model in enumerate(self.models):
            if self.options.verbose:
                print("Training model %d of %d" % (i + 1, len(self.models)))

            model.train(max_iter=max_iter)


# class VGPNetworkEnsemble(_EnsembleModel):
#     def __init__(self, data, variables, likelihoods, latent_networks,
#                  directional_data=None, options=GPOptions()):
#         super().__init__(options)
#         if not isinstance(data, (tuple, list)):
#             raise ValueError("data must be a list or tuple containing"
#                              "data objects")
#         if not isinstance(latent_networks, (tuple, list)):
#             raise ValueError("latent_trees must be a list or tuple containing"
#                              "latent variable objects")
#         if directional_data is None:
#             directional_data = [None for _ in data]
#         elif not isinstance(directional_data, (tuple, list)):
#             raise ValueError("directional_data must be a list or tuple"
#                              "containing data objects or None")
#
#         dims = set([d.n_dim for d in data])
#         if len(dims) != 1:
#             raise Exception("all data objects must have the same dimension")
#         self._n_dim = list(dims)[0]
#
#         self.models = [VGPNetwork(
#             data=d,
#             variables=variables,
#             likelihoods=_copy.deepcopy(likelihoods),
#             # likelihoods=lik,
#             latent_network=l,
#             directional_data=dd,
#             options=options)
#             # for d, l, dd, lik in zip(
#             #     data, latent_networks, directional_data, likelihoods)
#             for d, l, dd in zip(
#                 data, latent_networks, directional_data)
#         ]
#         for model in self.models:
#             self._register(model)
#
#         if not (isinstance(variables, (list, tuple))):
#             variables = [variables]
#         self.variables = variables
#
#     def __repr__(self):
#         s = "Gaussian process ensemble\n\n" \
#             "Models: %d\n\n" % len(self.models)
#         s += "Variables:\n "
#         for v, lik in zip(self.variables, self.models[0].likelihoods):
#             s += "\t" + v + " (" + lik.__class__.__name__ + ")\n"
#         return s
#
#     # def train_full(self, cycles=10, max_iter_per_model=100):
#     #     for c in range(cycles):
#     #         for i, model in enumerate(self.models):
#     #             if self.options.verbose:
#     #                 print("Cycle %d of %d - training model %d of %d" %
#     #                       (c + 1, cycles, i + 1, len(self.models)))
#     #
#     #             model.train_full(max_iter=max_iter_per_model)
#     #
#     # def train_svi(self, cycles=10, epochs_per_model=10):
#     #     for c in range(cycles):
#     #         for i, model in enumerate(self.models):
#     #             if self.options.verbose:
#     #                 print("Cycle %d of %d - training model %d of %d" %
#     #                       (c + 1, cycles, i + 1, len(self.models)))
#     #
#     #             model.train_svi(epochs=epochs_per_model)
#
#     def train_full(self, max_iter=1000):
#         for model in self.models:
#             model.train_full(max_iter)
#
#     def train_svi(self, epochs=100):
#         for model in self.models:
#             model.train_svi(epochs)
#
#     def predict(self, newdata, n_sim=20):
#         """
#         Makes a prediction on the specified coordinates.
#
#         Parameters
#         ----------
#         newdata :
#             A reference to a spatial points object of compatible dimension.
#             The object's variables are updated.
#         n_sim : int
#             Number of predictive samples to draw.
#         """
#         if self.n_dim != newdata.n_dim:
#             raise ValueError("dimension of newdata is incompatible with model")
#
#         # managing variables
#         variable_inputs = []
#         for v in self.variables:
#             if v not in newdata.variables.keys():
#                 self.models[0].data.variables[v].copy_to(newdata)
#             newdata.variables[v].allocate_simulations(n_sim)
#             variable_inputs.append(
#                 self.models[0].data.variables[v].prediction_input())
#
#         # prediction in batches
#         batch_id = self.options.batch_index(
#             newdata.n_data, batch_size=self.options.prediction_batch_size)
#         n_batches = len(batch_id)
#
#         def batch_pred(model, x):
#             out = model.predict_raw(
#                 x,
#                 variable_inputs,
#                 seed=self.options.seed,
#                 n_sim=n_sim,
#                 jitter=self.options.jitter
#             )
#             return out
#
#         @_tf.function
#         def combined_pred(x):
#             outputs = [batch_pred(model, x) for model in self.models]
#             return self.combine(outputs)
#
#         for i, batch in enumerate(batch_id):
#             if self.options.verbose:
#                 print("\rProcessing batch %s of %s       "
#                       % (str(i + 1), str(n_batches)), end="")
#
#             # outputs = [batch_pred(
#             #     model,
#             #     _tf.constant(newdata.coordinates[batch], _tf.float64))
#             #     for model in self.models]
#             #
#             # output = self.combine(outputs)
#
#             output = combined_pred(
#                 _tf.constant(newdata.coordinates[batch], _tf.float64))
#
#             for v, upd in zip(self.variables, output):
#                 newdata.variables[v].update(batch, **upd)
#
#         if self.options.verbose:
#             print("\n")
#
#     @_tf.function
#     def combine(self, outputs):
#         combined = [{} for _ in self.variables]
#         for i, variable in enumerate(self.variables):
#             var_keys = outputs[0][i].keys()
#
#             weights = _tf.stack([out[i]["weights"] for out in outputs], axis=1)
#             weights = weights + 1e-6
#             weights = weights / _tf.reduce_sum(weights, axis=1, keepdims=True)
#
#             for key in var_keys:
#                 if key != "weights":
#                     tensor = _tf.stack([out[i][key] for out in outputs], axis=1)
#                     if "variance" in key:
#                         w = weights**2
#                     else:
#                         w = weights
#
#                     w = _tf.cond(_tf.greater_equal(_tf.rank(tensor), 3),
#                                  lambda: _tf.expand_dims(w, axis=-1),
#                                  lambda: w)
#                     w = _tf.cond(_tf.greater_equal(_tf.rank(tensor), 4),
#                                  lambda: _tf.expand_dims(w, axis=-1),
#                                  lambda: w)
#
#                     tensor = _tf.reduce_sum(w * tensor, axis=1)
#                     combined[i][key] = tensor
#
#         return combined


class Normalizer(_GPModel):
    """Trainable data normalizer."""
    def __init__(self, warping, options=None):
        """
        Trainable data normalizer.

        This model will fit a `warping` object to a data vector, allowing its transformation to a Gaussian
        distribution with zero mean and unit variance.

        Parameters
        ----------
        warping
            An object from the `warping` module.
        options : GPOptions
            Additional configurations.
        """
        super().__init__(options)
        self.warping = self._register(warping)

        self.training_log = []
        # self.optimizer = _tf.keras.optimizers.Nadam(
        #     _tf.keras.optimizers.schedules.ExponentialDecay(1e-1, 1, 0.99),
        # )
        self.optimizer = _tf.keras.optimizers.Adam(
            _tf.keras.optimizers.schedules.ExponentialDecay(1e-1, 1, 0.999),
            amsgrad=True#, clipvalue=0.001
        )

        self.objective = _tf.Variable(_tf.constant(0.0, _tf.float64))

    def normalize(self, x, max_iter=250):
        """
        Model training.

        Parameters
        ----------
        x : array-like
            The data vector to train on.
        max_iter : int
            The number of iterations to run.
        """
        if len(self.all_parameters) == 0:
            warnings.warn("No trainable parameters.")
            return None

        model_variables = self.get_unfixed_variables()
        if len(model_variables) == 0:
            warnings.warn("All parameters are fixed. Unfix one or more"
                          "parameters to continue.")
            return None

        self.warping.initialize(x)

        def loss():
            x_warp = self.warping.forward(x)
            mean = _tf.reduce_mean(x_warp, axis=0, keepdims=True)
            var = _tf.math.reduce_variance(x_warp, axis=0, keepdims=True)
            std = _tf.sqrt(var)
            log_derivative = self.warping.log_derivative(x)

            # kl = _tf.reduce_sum(_tf.math.log(std) + (1 + mean ** 2) / (2 * var) - 0.5)
            kl = _tf.reduce_sum(var + mean**2 - 1 - _tf.math.log(var)) * 0.5
            density = _tf.reduce_mean(_tf.reduce_sum(-x_warp**2 / 2, axis=1, keepdims=True) + log_derivative)
            obj = density #- kl

            self.objective.assign(obj)
            return -obj

        for i in range(max_iter):
            # self.optimizer.minimize(loss, model_variables)
            _tftools.training_step(self.optimizer, loss, model_variables)

            for pr in self._all_parameters:
                pr.refresh()

            current_elbo = self.objective.numpy()
            self.training_log.append(current_elbo)

            if self.options.verbose:
                print("\rIteration %s | Objective: %s" %
                      (str(i + 1), str(current_elbo)), end="")


class ProjectedVGP(VGPNetwork):
    def _log_lik(self, x, y, has_value, training_inputs, x_var=None,
                 samples=20, seed=0, censoring=None, support=None):
        if support is not None:
            raise NotImplementedError("ProjectedVGP does not read a support")
        with _tf.name_scope("batched_elbo"):
            # prediction, per leaf
            per_leaf = [leaf.predict(x, n_sim=samples, seed=[seed, 0])
                        for leaf in self.leaves]
            sims = self._by_likelihood(per_leaf)
            mu = [s[:, :, 0] for s in sims]          # dummy
            var = [s[:, :, 0] ** 2 for s in sims]    # dummy

            # likelihood
            y_s = _tf.split(y, self.var_lengths, axis=1)
            hv = _tf.split(has_value, self.var_lengths, axis=1)
            codes = [None] * len(self.variables) if censoring is None \
                else _tf.split(censoring, self.var_lengths, axis=1)

            elbo = _tf.constant(0.0, _tf.float64)
            for likelihood, mu_i, var_i, y_i, hv_i, sim_i, inp, c_i in zip(
                    self.likelihoods, mu, var, y_s,
                    hv, sims, training_inputs, codes):
                if inp.get("per_column") and c_i is not None:
                    inp = dict(inp, censoring=c_i)
                elbo = elbo + likelihood.log_lik(
                    mu_i, var_i, y_i, hv_i, samples=sim_i, **inp)

            # batch weight
            batch_size = _tf.reduce_sum(has_value)
            elbo = elbo * self.total_data / batch_size

            return elbo

    def predict_node(self, node, newdata, n_sim=None, name=None,
                     labels=None, where=None):
        # a projected node's `predict` returns realizations alone
        raise NotImplementedError(
            "predict_node is for inducing-point networks; a ProjectedVGP's "
            "nodes report realizations only")

    def _predict_raw(self, x_new, variable_inputs, x_var=None,
                     n_sim=1, seed=0, jitter=1e-6, include_noise=True):
        # `predict_raw` is inherited: it compiles this the way the options ask.
        self._refresh(jitter)

        with _tf.name_scope("Prediction"):
            per_leaf = [leaf.predict(x_new, n_sim=n_sim, seed=[seed, 0])
                        for leaf in self.leaves]
            pred_sim = self._by_likelihood(per_leaf)
            pred_mu = [s[:, :, 0] for s in pred_sim]         # dummy
            pred_var = [s[:, :, 0] ** 2 for s in pred_sim]   # dummy
            pred_exp_var = pred_var                          # dummy

            output = []
            for mu, var, sim, exp_var, lik, v_inp in zip(
                    pred_mu, pred_var, pred_sim, pred_exp_var,
                    self.likelihoods, variable_inputs):
                output.append(lik.predict(mu, var, sim, exp_var, include_noise=include_noise, **v_inp))
            return output


def search_throw(model: "VGPNetwork", fault: "_gpr.Parametric",
                 throws: _types.ArrayLike, iterations: int = 50,
                 learning_rate: float = 0.1, parameter: str = "throw",
                 refine: int = 0) -> "tuple[float, list]":
    """
    Chooses a fault's throw among candidates, on the bound.

    A fault's throw does not always train from zero: the bound is flat
    in it away from the right value, with a categorical likelihood or with
    several faults it was measured not to move at all. This is the search
    that gradient descent cannot do. For each candidate the model is
    restored to the state it started in, the throw set, a short burst of
    training run with a fresh optimizer, and the bound at its end recorded;
    the best candidate is set on the restored model, which is then trained
    as usual. A workflow rather than something a model is, like `refine`
    and `cross_validate`.

    Parameters
    ----------
    model
        The model, built and possibly trained; left in its starting state
        with the chosen throw set and a fresh optimizer at
        `learning_rate`.
    fault
        The `FaultDisplacement` (any transform holding the parameter).
    throws
        The candidate values.
    iterations
        Training iterations per candidate.
    learning_rate
        The rate of the bursts, and of the optimizer the model is left
        with.
    parameter
        The parameter searched, `"throw"` or `"strike_slip"`.
    refine
        Further passes, each over five candidates spanning one step of the
        previous pass either side of its best.

    Returns
    -------
    best : float
        The candidate chosen.
    passes : list of (candidates, scores)
        One pair of arrays per pass, the score being the bound each
        candidate reached, mean of its burst's last fifth.
    """
    candidates = _np.asarray(throws, dtype=float).ravel()
    value, shape, position, _, _ = model.get_parameter_values(complete=True)
    start = len(model.training_log)
    passes = []
    best = float(candidates[0])
    for level in range(refine + 1):
        scores = []
        for throw in candidates:
            model.update_parameters(value, shape, position)
            fault.parameters[parameter].set_value(float(throw))
            model.set_learning_rate(learning_rate)
            model.train_full(max_iter=iterations)
            burst = model.training_log[-max(1, iterations // 5):]
            scores.append(float(_np.mean(burst)))
        scores = _np.asarray(scores)
        passes.append((candidates, scores))
        best = float(candidates[int(_np.nanargmax(scores))])
        if level < refine:
            spacing = (candidates.max() - candidates.min()) \
                / max(len(candidates) - 1, 1)
            candidates = _np.linspace(best - spacing, best + spacing, 5)
    del model.training_log[start:]
    model.update_parameters(value, shape, position)
    fault.parameters[parameter].set_value(best)
    model.set_learning_rate(learning_rate)
    return best, passes
