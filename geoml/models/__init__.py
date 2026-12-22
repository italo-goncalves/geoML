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
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

__all__ = ["GP", "GPEnsemble", "StructuralField", "GPOptions",
           "VGPNetwork", "refine", "cross_validate", "score_measurements",
           "conformalize",
           "ConformalCalibration"]

from collections.abc import Sequence
from typing import Any as _Any, Literal as _Literal, cast as _cast

import geoml._progress as _progress
import geoml._types as _types
import geoml.data as _data
import geoml.parameter as _gpr
import geoml.latent as _latent
import geoml.likelihood as _lk
import geoml.metrics as _metrics
import geoml.persistence as _persistence
import geoml.stats.random as _srandom

import numpy as _np
import pandas as _pd
import os as _os
import shutil as _shutil
import tempfile as _tempfile
import warnings

import tensorflow_probability as _tfp
_tfd = _tfp.distributions
# How much `predict_measurements` will hold in RAM before it refuses, unless
# the model's options say otherwise (`GPOptions(measurement_limit=)`). It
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
_MEASUREMENT_LIMIT = 2 * 1024 ** 3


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
    # What the catalogue says of the options the expected kernel needs,
    # beside what the nodes and kernels declare: none since 1.0, the
    # consensus and marginal rules being gone. The key stays for the
    # programs that read it.
    _catalogue = {"joint": {"requires": {}}}
    # What a model saved before 0.9.0 was trained under: the two rules
    # removed in 1.0. Options rebuilt from such a save have no entry of
    # their own, read these, and `VGPNetwork` refuses them
    # (`_check_rules`); a new one sets the only rules there are.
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
    measurement_limit = _MEASUREMENT_LIMIT

    def __init__(self, verbose: bool = True,
                 prediction_batch_size: int = 20000, jitter: float = 1e-9,
                 training_batch_size: int = 2000, training_samples: int = 20,
                 jit_predict: bool = True, qmc_simulations: bool = False,
                 training_tolerance: float | None = None,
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
                 expert_blend: _Literal["moments", "balanced"] = "moments",
                 measurement_limit: float = _MEASUREMENT_LIMIT):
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
            one). The rational quadratic kernel keeps the quadrature
            under `"bound"`, with a warning.
        expert_weights : {"variance", "coverage"} or None
            How a GP node weights its experts where they meet. `None` (the
            default) takes `"coverage"` wherever the network can, and
            `"variance"` with a `GradientConstrainedInput`. `"variance"`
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
            with only its own experts. Needs inputs that are a
            `BasicInput` or a `GaussianInput` (weighted at its mean);
            a `GradientConstrainedInput` refuses it.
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
        measurement_limit : float
            The bytes `predict_measurements` may hold before it refuses, 2
            GB by default: it returns its whole answer as one array per
            variable.
        """
        if not measurement_limit > 0:
            raise ValueError("measurement_limit must be positive, got %r"
                             % (measurement_limit,))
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
        if quadrature_precision not in (None, "float64", "float32"):
            raise ValueError(
                "quadrature_precision must be 'float64', 'float32' or None, "
                "got %r"
                % (quadrature_precision,))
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
        self.expert_propagation = "independent"
        self.training_tolerance = training_tolerance
        self.propagation = "joint"
        self.fresh_training_draws = fresh_training_draws
        self.quadrature_memory = quadrature_memory
        self.full_variance = full_variance
        self.quadrature_precision = quadrature_precision
        self.deep_moments = deep_moments
        self.expert_weights = expert_weights
        self.expert_temperature = float(expert_temperature)
        self.expert_blend = expert_blend
        self.measurement_limit = float(measurement_limit)


class _GPModel(_gpr.Parametric):
    def __init__(self, options=None):
        super().__init__()
        # Not a default argument: one `GPOptions()` would then be built at
        # import time and shared by every model that did not bring its own,
        # so setting an option on one model would set it on all of them.
        self.options = GPOptions() if options is None else options
        self._pre_computations = {}
        self._n_dim = None
        self._compiled = {}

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


# The models themselves live in the package's submodules and are imported
# here, below the options and the base class they are built on: `vgp` and
# `gp` import those from this module, so they must exist first. A save
# records a model's class by `__module__`, and the catalogue keys on the
# same path, so the classes keep saying `geoml.models`
from geoml.models.gp import GP, StructuralField, GPEnsemble  # noqa: E402
from geoml.models.vgp import (  # noqa: E402
    VGPNetwork, _Convergence, _measured_truth, _pit, _pit_column,
    _where_mask)

for _model in (GP, StructuralField, GPEnsemble, VGPNetwork):
    _model.__module__ = __name__
del _model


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
    for another; it counts once. A root that carries variational state of
    its own -- a `GradientConstrainedInput` -- is reached the same way and
    counts as one of them.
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
        elif any(name.startswith(tuple(_VARIATIONAL_STATE))
                 for name in node.parameters):
            # a root conditioned on data of its own, as a
            # `GradientConstrainedInput` is on its directions
            if not any(node is seen for seen in found):
                found.append(node)
        # any other root has no state to free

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
    if n == 0:
        # a fold with no measurement of this component
        nan = float("nan")
        return {"n": 0, "rmse": nan, "mae": nan, "bias": nan,
                "r_squared": nan, "crps": nan, "goodness": nan}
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
