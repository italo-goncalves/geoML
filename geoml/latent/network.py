# geoML - machine learning models for geospatial data
# Copyright (C) 2021  Ítalo Gomes Gonçalves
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
import numpy as np

import geoml.parameter as _gpr
import geoml.math.tf as _tftools
import geoml.kernels as _kr
import geoml.transform as _tr
import geoml.math.interpolate as _gint
import geoml.data as _data
import geoml.stats.random as _rnd
import geoml.latent.inputs as _inputs

import numpy as _np
import tensorflow as _tf
import tensorflow_probability as _tfp
import collections as _collections
import contextlib as _contextlib
import dataclasses as _dataclasses
import functools as _functools
import warnings as _warnings
import zlib as _zlib
from scipy import spatial as _spatial
from scipy import special as _special
from tensorflow.python.eager import record as _record

_tfd = _tfp.distributions


def _gamma_mode_one(concentration, mode=1.0):
    """A Gamma prior peaking at `mode`, for a MAP penalty on a range.

    MAP pulls toward the density's *mode*, not its mean, so the mode is what
    gets centered: `Gamma(c, (c - 1) / mode)` peaks exactly at `mode`, its
    log-density falls to minus infinity as the value approaches zero (a range
    collapsing to nothing is the failure this discourages most), and decays
    linearly on the long side, where a large range merely says the field is
    smooth. `concentration` must exceed one or the peak sits at zero.
    """
    if concentration <= 1.0:
        raise ValueError(
            "concentration must be greater than 1 for the prior to peak "
            "away from zero, got %r" % (concentration,))
    return _tfd.Gamma(
        concentration=_tf.constant(concentration, _tf.float64),
        rate=_tf.constant((concentration - 1.0) / mode, _tf.float64))


class _ColumnwiseDirichlet:
    """A Dirichlet over each column of a `[n_parents, size]` weight matrix.

    `UnitColumnSumParameter` keeps every *column* on the simplex, while
    `tfd.Dirichlet` reads the *last* axis as the event -- so the value is
    transposed on the way in, giving one log-density per column, which
    `RealParameter.log_prior` then sums.
    """

    def __init__(self, concentration):
        self._dirichlet = _tfd.Dirichlet(concentration)

    def log_prob(self, value):
        return self._dirichlet.log_prob(_tf.transpose(value))


# Which rule draws the posterior simulations. Set through `simulation_rule`
# by the model around its prediction call, never directly: the choice lives
# in `GPOptions`, and threading it through every node's `predict` signature
# would touch each of them to serve three draw sites.
_QMC_SIMULATIONS = False


@_contextlib.contextmanager
def simulation_rule(qmc):
    """Chooses how the posterior simulations are drawn while active."""
    with setting(_dataclasses.replace(_current(), qmc=bool(qmc))):
        yield


# How a deep network's experts see each other's inducing sets. Set through
# `propagation_rule` by the model around training and prediction, never
# directly: the choice lives in `GPOptions.expert_propagation`, and it is
# read at trace time by `BasicGP.refresh`.
_EXPERT_PROPAGATION = "consensus"

# How the experts are weighted where they meet (`GPOptions.expert_weights`,
# `expert_temperature`, `expert_blend`, new in 0.10.6), read at trace time
# like the rule above: "variance", each expert by the variance it explains
# there, which moves with the variational state; "coverage", by the prior
# coverage of a reference kernel over its inducing points in the input's
# own coordinates, a function of the location alone (`_fixed_weights`).
# The temperature raises the raw weights to a power; the blend is
# "moments" (the weights sum to one, the moments `sum w mu`, `sum w v`) or
# "balanced" (they are normalized in L2, the moments those of `sum w f_e`).
_EXPERT_WEIGHTS = "variance"
_EXPERT_TEMPERATURE = 1.0
_EXPERT_BLEND = "moments"

# Whether a GP node reads an uncertain input through the expected kernel,
# its parent handing on the covariance between locations, or through the
# marginal rule of the versions before 0.9.0. Set with the rule above, from
# `GPOptions.propagation`, and read at trace time like it.
_JOINT_PROPAGATION = False

# Whether the moments and the realizations carry the full variance
# (`GPOptions.full_variance`, new in 0.9.4): a GP node reading another
# node's output takes the second moment with its inducing inputs uncertain
# too, and every GP node's realizations carry what its inducing points
# leave out. Off, the moments and realizations of 0.9.3. Set with the rule
# above and read at trace time like it; on outside a model's context.
_FULL_VARIANCE = True


@_contextlib.contextmanager
def propagation_rule(rule, joint=False, full=True):
    """Chooses how experts propagate their inducing sets, whether
    uncertainty travels with its covariance between locations, and whether
    the moments and realizations carry the full variance, while active."""
    with setting(_dataclasses.replace(
            _current(), expert_propagation=rule, joint=bool(joint),
            full_variance=bool(full))):
        yield


# Which experts the GP nodes compute, or None for all of them. Set through
# `expert_subset` by the model's expert-by-expert training and prediction,
# never directly; read at trace time, so it keys every traced function that
# reads it, as the propagation rule does. A tuple applies to every input; a
# dict maps an input's id to its own, for a network on several inputs.
_EXPERT_SUBSET = None


@_contextlib.contextmanager
def expert_subset(experts):
    """Computes only the given experts, by index, while active: a sequence
    for every input, or a mapping from an input node to its experts."""
    global _EXPERT_SUBSET
    previous = _EXPERT_SUBSET
    if experts is None:
        _EXPERT_SUBSET = None
    elif isinstance(experts, dict):
        _EXPERT_SUBSET = {id(root): tuple(sorted(int(e) for e in subset))
                          for root, subset in experts.items()}
    else:
        _EXPERT_SUBSET = tuple(sorted(int(e) for e in experts))
    try:
        yield
    finally:
        _EXPERT_SUBSET = previous


def _subset_of(root):
    """The experts `root`'s GP nodes compute under a subset, or None."""
    if _EXPERT_SUBSET is None or root is None:
        return None
    if isinstance(_EXPERT_SUBSET, dict):
        return _EXPERT_SUBSET.get(id(root))
    return _EXPERT_SUBSET


def _subset_key():
    """What the subset adds to a trace's key."""
    if isinstance(_EXPERT_SUBSET, dict):
        return tuple(sorted(_EXPERT_SUBSET.items()))
    return _EXPERT_SUBSET


def _active_experts(root):
    """The indices of the experts `root`'s GP nodes compute: all, or the
    subset."""
    subset = _subset_of(root)
    return tuple(range(root.n_experts)) if subset is None else subset


class _Slots:
    """The experts an expert-by-expert pass computes, as a fixed number of
    slots, so that one traced function serves every set of experts.

    `ids` holds the expert in each slot -- the padding expert, numbered
    `n_experts`, in a slot left empty -- and `mask` one where a slot holds
    a real expert: tensors when they are a traced step's arguments,
    Variables when a prediction's cached traces read them. `stacks`, when
    given, maps each GP node's id to the raw values of its own
    parameters (`alpha_white`, `delta`, `bias`) stacked over the experts
    and padded, which training steps in place of the parameters; otherwise
    they are stacked from the parameters."""

    def __init__(self, size, ids, mask, stacks=None):
        self.size = int(size)
        self.ids = ids
        self.mask = mask
        self.stacks = stacks


# The slots an expert-by-expert pass computes, or None. Set through
# `expert_slots` by the model, never directly. Read at trace time like the
# subset, but the experts in the slots are tensors, so only the number of
# slots keys a trace. One `_Slots` applies to every input; a dict maps an
# input's id to its own.
_EXPERT_SLOTS = None


@_contextlib.contextmanager
def expert_slots(slots):
    """Computes only the experts in `slots` while active: a `_Slots` for
    every input, or a mapping from an input node to its own."""
    global _EXPERT_SLOTS
    previous = _EXPERT_SLOTS
    _EXPERT_SLOTS = {id(root): value for root, value in slots.items()} \
        if isinstance(slots, dict) else slots
    try:
        yield
    finally:
        _EXPERT_SLOTS = previous


def _slots_of(root):
    """The slots `root`'s nodes compute under, or None."""
    if _EXPERT_SLOTS is None or root is None:
        return None
    if isinstance(_EXPERT_SLOTS, dict):
        return _EXPERT_SLOTS.get(id(root))
    return _EXPERT_SLOTS


def _slots_key():
    """What the active slots add to a trace's key: their number, per
    input."""
    if _EXPERT_SLOTS is None:
        return None
    if isinstance(_EXPERT_SLOTS, dict):
        return ("slots",) + tuple(sorted(
            (key, value.size) for key, value in _EXPERT_SLOTS.items()))
    return ("slots", _EXPERT_SLOTS.size)


def padded_inducing_points(root):
    """An input's inducing points stacked over its experts and padded to the
    largest set, with one padding expert after the last:
    `[n_experts + 1, m, d]`, and the mask of the real points
    `[n_experts + 1, m]`. A padded entry repeats its expert's first point,
    so the transform only ever sees places it has seen."""
    cached = root.__dict__.get("_padded_points")
    if cached is None:
        base = [_np.asarray(p) for p in root.base_inducing_points]
        m = max(len(p) for p in base)
        points = _np.zeros([len(base) + 1, m, base[0].shape[1]])
        mask = _np.zeros([len(base) + 1, m])
        for i, p in enumerate(base):
            points[i, :len(p)] = p
            points[i, len(p):] = p[0]
            mask[i, :len(p)] = 1.0
        points[-1] = base[0][0]
        cached = (points, mask)
        root._padded_points = cached
    return cached


def _inducing_groups(root):
    """Which of an input's inducing points are one place: integers laid out
    as `padded_inducing_points`' `[n_experts + 1, m]`, equal where two
    entries hold the same coordinates to the bit -- a point two experts
    share. A padded entry repeats its expert's first point, and so its
    number. The noise at the inducing points is drawn one value per number
    (`_site_noise`), and its blend across experts needs to know which of
    their draws are one."""
    cached = root.__dict__.get("_inducing_groups")
    if cached is None:
        points, _ = padded_inducing_points(root)
        _, inverse = _np.unique(points.reshape(-1, points.shape[2]), axis=0,
                                return_inverse=True)
        cached = _np.reshape(inverse, points.shape[:2]).astype(_np.int64)
        root._inducing_groups = cached
    return cached


def _compact_groups(groups):
    """For each entry of `groups` `[p]`, a number below `p` that the entries
    equal to it share and no other: the segments of a sum over the groups,
    in a count known when traced (`p`), found by a sort -- the slots' points
    are tensors, and comparing every pair cost `[p, p]` in every batch."""
    order = _tf.argsort(groups, stable=True)
    ordered = _tf.gather(groups, order)
    starts = _tf.concat([[True], _tf.not_equal(ordered[1:], ordered[:-1])],
                        0)
    runs = _tf.cumsum(_tf.cast(starts, _tf.int32)) - 1
    return _tf.gather(runs, _tf.math.invert_permutation(order))


def _noise_held(coefs, segments, count):
    """The variance a blend of the experts' draws carries from the noise at
    their inducing points: `|sum over the experts of their coefficients on
    e|^2` per location, the coefficients `[..., P]` summed first over the
    entries that are one point of the input (`segments`, `count` of
    them)."""
    flat = _tf.transpose(_tf.reshape(coefs, [-1, _tf.shape(coefs)[-1]]))
    summed = _tf.math.unsorted_segment_sum(flat, segments, count)
    return _tf.reshape(_tf.reduce_sum(summed ** 2, 0), _tf.shape(coefs)[:-1])


def _slot_inputs(root):
    """The input's own points for its active slots, before the transform,
    flattened over the slots: `[slots * m, d]`."""
    points, _ = padded_inducing_points(root)
    base = _tf.gather(_tf.constant(points, _tf.float64),
                      _slots_of(root).ids)
    return _tf.reshape(base, [-1, points.shape[2]])


def _slot_mask(root):
    """Which of the active slots' inducing points are real: `[slots, m]`."""
    _, mask = padded_inducing_points(root)
    return _tf.gather(_tf.constant(mask, _tf.float64), _slots_of(root).ids)


def _slot_points(node):
    """The inducing points `node` hands on under slots, `[slots, m, d]`, and
    their variances. Under slots every node holds them as one tensor
    flattened over the slots -- a one-element tuple -- so that a node
    working row by row (a `Linear`, a `Bias`, a `SelectInput`) needs nothing
    of its own."""
    m = padded_inducing_points(node.root)[0].shape[1]
    size = _slots_of(node.root).size
    return (_tf.reshape(node.inducing_points[0], [size, m, -1]),
            _tf.reshape(node.inducing_points_variance[0], [size, m, -1]))


def _points_of(node, ids):
    """The inducing points `node` hands on for the experts `ids`, in that
    order, and their variances. A node holds every expert's -- the input,
    and whatever is computed from the input alone -- or, refreshed under a
    subset downstream of a GP node, the active experts' only, in their
    order; the number held tells which. (Read off the node rather than
    stamped on it: a cached refresh replays its trace without running this
    code.)"""
    if len(node.inducing_points) == node.root.n_experts:
        positions = ids
    else:
        subset = _subset_of(node.root)
        positions = [subset.index(i) for i in ids]
    return ([node.inducing_points[p] for p in positions],
            [node.inducing_points_variance[p] for p in positions])


# The fixed weights' reference kernel: a Gaussian whose length is this many
# times the median spacing of the expert's own inducing points, in the
# input's coordinates before its transform -- where `inducing.experts`
# divides them -- and the jitter its inducing matrix takes, the reference
# posterior's `delta`: without it, a location inside two overlapping
# experts would be decided by the last digits of two coverages near one.
# Four spacings measured best of 1, 2 and 4 on Tom East and on the folded
# section's walk, and within a percent either way on Walker Lake and Jura
# (`docs/benchmarks/fixed_expert_weights.py`).
_REFERENCE_LENGTH = 4.0
_REFERENCE_JITTER = 1e-2
# A raw weight under this share of the largest at its location is zero, and
# the expert is not computed there (`_fixed_weights`): a hundredth scored as
# a thousandth did on the four models above and cut a second prediction of
# a GeoScape walk network from 67 s to 51; a tenth began to cost accuracy
_WEIGHT_FLOOR = 1e-2


@_tf.autograph.experimental.do_not_convert
def _reference(root):
    """What the fixed weights read of an input, made once from its inducing
    points and padded as `padded_inducing_points` pads them: the points'
    centre `[d]`, the points less it `[E + 1, m, d]`, their mask, each
    expert's reference length `[E + 1]`, and the inverse of the Cholesky
    factor of each expert's reference matrix `K + delta I` `[E + 1, m, m]`,
    zero where padded."""
    cached = root.__dict__.get("_reference_coverage")
    if cached is not None:
        return cached
    points, mask = padded_inducing_points(root)
    base = [_np.asarray(p, dtype=_np.float64)
            for p in root.base_inducing_points]
    centre = _np.concatenate(base).mean(axis=0)
    spacings = []
    for p in base:
        spacing = _np.nan
        if len(p) > 1:
            distance, _ = _spatial.cKDTree(p).query(p, k=2)
            spacing = float(_np.median(distance[:, 1]))
        spacings.append(spacing if spacing > 0 else _np.nan)
    known = [s for s in spacings if _np.isfinite(s)]
    fallback = float(_np.median(known)) if known else 1.0
    lengths = _np.full(len(base) + 1, fallback * _REFERENCE_LENGTH)
    inverse = _np.zeros([len(base) + 1, points.shape[1], points.shape[1]])
    for i, p in enumerate(base):
        if _np.isfinite(spacings[i]):
            lengths[i] = spacings[i] * _REFERENCE_LENGTH
        sq = _np.sum((p[:, None, :] - p[None, :, :]) ** 2, axis=-1)
        k = _np.exp(-0.5 * sq / lengths[i] ** 2) \
            + _REFERENCE_JITTER * _np.eye(len(p))
        inverse[i, :len(p), :len(p)] = _np.linalg.inv(_np.linalg.cholesky(k))
    cached = (centre, points - centre, mask, lengths, inverse)
    root._reference_coverage = cached
    return cached


def _coverage(root, coords, ids):
    """The reference coverage `k(x, Z) (K + delta I)^-1 k(Z, x)` of each
    expert in `ids` at `coords`, the input's own coordinates: `[len(ids),
    n]`, between zero and one, zero for the padding expert."""
    centre, points, mask, lengths, inverse = _reference(root)
    pick = (lambda a: _tf.gather(_tf.constant(a, _tf.float64), ids))
    pts, own, length, inv = pick(points), pick(mask), pick(lengths), \
        pick(inverse)
    x = _tf.cast(coords, _tf.float64) - _tf.constant(centre, _tf.float64)
    sq = _tf.reduce_sum(x ** 2, axis=1)[None, :, None] \
        + _tf.reduce_sum(pts ** 2, axis=-1)[:, None, :] \
        - 2.0 * _tf.einsum("nd,amd->anm", x, pts)
    scaled = _tf.maximum(sq, 0.0) / length[:, None, None] ** 2
    k = _tf.exp(-0.5 * scaled) * own[:, None, :]
    white = _tf.einsum("aij,anj->ani", inv, k)
    # the nearest expert by its own length, for where no coverage is left
    # to compare (beyond some 38 lengths of every expert, the kernel
    # underflows)
    far = _tf.reduce_min(scaled + (1.0 - own[:, None, :]) * 1e300, axis=-1)
    return _tf.reduce_sum(white ** 2, axis=-1), far


def _fixed_weights(root, coords, ids, mask=None):
    """The experts `ids`'s fixed weights at `coords`, the input's own
    coordinates, `[len(ids), n]`: each expert's reference coverage `c`
    raised to the raw weight `(c / (1 - c))^T` -- geoML's weight with the
    reference posterior in place of the expert's -- then zero where under
    `_WEIGHT_FLOOR` of the largest, and normalized to sum to one, or to a
    unit sum of squares under the balanced blend. Where every coverage has
    underflowed, the nearest expert takes the whole weight.

    A location's weights are the same under any `ids` holding its experts
    of nonzero weight -- the largest among them -- which is what lets a
    prediction compute each group of locations with their own experts
    alone. `mask` zeroes the padded slots."""
    covered, far = _coverage(root, coords, ids)
    raw = covered / (1.0 - covered + 1e-6)
    if mask is not None:
        raw = raw * _tf.cast(mask, _tf.float64)[:, None]
        far = far + (1.0 - _tf.cast(mask, _tf.float64))[:, None] * 1e300
    if _EXPERT_TEMPERATURE != 1.0:
        raw = raw ** _EXPERT_TEMPERATURE
    top = _tf.reduce_max(raw, axis=0, keepdims=True)
    raw = _tf.where(raw >= _WEIGHT_FLOOR * top, raw, _tf.zeros_like(raw))
    nearest = _tf.one_hot(_tf.argmin(far, axis=0), _tf.shape(raw)[0],
                          axis=0, dtype=_tf.float64)
    raw = _tf.where(top > 0.0, raw, nearest)
    if _EXPERT_BLEND == "balanced":
        return raw / _tf.sqrt(_tf.reduce_sum(raw ** 2, axis=0,
                                             keepdims=True))
    return raw / _tf.reduce_sum(raw, axis=0, keepdims=True)


def _variance_weights(weights):
    """What the experts' variances are blended by: the weights, or their
    squares under the balanced blend, whose moments are those of the
    independent experts' weighted sum."""
    return weights ** 2 if _EXPERT_BLEND == "balanced" else weights


def _raw_variance_weights(variances):
    """geoML's raw weights from the experts' variances, tempered."""
    raw = (1.0 - variances) / (variances + 1e-6) + 1e-6
    if _EXPERT_TEMPERATURE != 1.0:
        raw = raw ** _EXPERT_TEMPERATURE
    return raw


def _aligned_points(parents, root):
    """The parents' inducing points, expert by expert: one row per expert
    the node will hold -- every one, the active ones under a subset, or
    under slots the one tensor flattened over them -- and in each row one
    `(points, variances)` per parent."""
    if _slots_of(root) is not None:
        return [[(p.inducing_points[0], p.inducing_points_variance[0])
                 for p in parents]]
    ids = _active_experts(root)
    held = [_points_of(p, ids) for p in parents]
    return [[(h[0][k], h[1][k]) for h in held] for k in range(len(ids))]


# --------------------------------------------------------------------------- #
# what a node hands its children
# --------------------------------------------------------------------------- #
class _Joint(_collections.namedtuple(
        "_Joint", "mean variance covariance within", defaults=(None,))):
    """One expert's chain at the data, under the expected kernel.

    `mean` is `[n, size]`; `variance` the same, or None where the node is
    certain; `covariance` `[n, m, size]`, between the node's outputs at the
    data and at the expert's `m` inducing points, or None where there is
    none; `within`, on a support of `k` points a row (the data's rows being
    the rows' points), `[rows, k, k, size]`, the covariance between the
    node's outputs at a row's points -- the part of the variance two reads
    of one point share, so an input's balls, read independently, hold none
    (`docs/support.md`, D18) -- or None where there is none. Under slots a leading slot axis comes first -- of length one
    where every slot holds the same, as an input's output does -- and the
    inducing points are the slot's, padded.

    Each output is taken as independent of the others: a node mixing its
    parent's outputs (`Linear`, `LinearCombination`) gives each output the
    covariance its rule gives a variance, and drops the covariance between
    outputs it creates.
    """


class _Second(_collections.namedtuple("_Second", "left jitter own",
                                       defaults=(None,))):
    """What the second moment adds to an expert's moments: `left`, the
    variance its inducing points leave, `1 - explained` -- what the experts
    are weighted by, the variance less the spread of the mean -- `jitter`,
    the latent variance the 0.9.3 realizations leave out, and `own`, the
    variance of the residual the pathwise realizations draw (each node's
    unexplained part past the draw of its inducing values); None where not
    asked for."""


class _Moments(tuple):
    """What `propagate` hands on: ``(mean, variance)``, each `[n, size]` and
    blended over the experts, unpacking as the pair it always was -- and
    `experts`, one `_Joint` per active expert (one for all of them under
    slots), where a GP node under the expected kernel reads this node's
    output, and None elsewhere."""

    def __new__(cls, mean, variance, experts=None):
        moments = super().__new__(cls, (mean, variance))
        moments.experts = experts
        return moments

    @property
    def mean(self):
        return self[0]

    @property
    def variance(self):
        return self[1]


class _Predicted(tuple):
    """What `predict` returns: ``(mu, var, sims, explained_var)``,
    unpacking as the four it always was, and `jitter`, `[size, n]` or
    None: the latent variance the realizations leave out because a GP
    node's input is uncertain (see `BasicGP._mixture_moments`), which a
    likelihood integrates out beside its noise."""

    jitter: "_tf.Tensor | None"

    def __new__(cls, mu, var, sims, explained_var, jitter=None):
        predicted = super().__new__(cls, (mu, var, sims, explained_var))
        predicted.jitter = jitter
        return predicted


def _residual_scale(target, held):
    """The factor taking a residual of variance `held` to `target`, zero
    where the target is below 1e-10: at an inducing point both are
    rounding, and their ratio an arbitrary number that changes with the
    batch. The gradient finite on both branches."""
    kept = (target > 1e-10) & (held > 0.0)
    return _tf.where(kept, _tf.sqrt(_tf.where(kept, target, 1.0)
                                    / _tf.where(kept, held, 1.0)),
                     _tf.zeros_like(target))


def _expert_key(name, expert):
    """The key an expert's normals are drawn under: the node's name for the
    first expert, as a single-expert model has always drawn them, and the
    expert's own for the others -- so the experts' draws are independent and
    their blend's variance known (`_blend_scale`). Without the full
    variance every expert draws under the node's name, as in 0.9.3."""
    if int(expert) == 0 or not _FULL_VARIANCE:
        return name
    return "%s/expert%d" % (name, int(expert))


def _held(cov_cross, root):
    """`|k R|^2` per row, output and location: the variance the realizations
    drawn through the whitened root `root` `[..., size, m, m]` carry at
    locations whose covariance with the inducing points is `cov_cross`
    `[..., n, m]`, `[..., size, n]`."""
    return _tf.reduce_sum(
        _tf.einsum("...nm,...smj->...snj", cov_cross, root) ** 2, axis=-1)


def _blend_scale(agree, actual):
    """The factor taking a blend of the experts' independent draws, of
    variance `actual` (`sum w_e² v_e`), to `agree` (`sum w_e v_e`), what
    the moments report: experts drawn independently lose variance in the
    blend wherever two carry weight (half of it on a folded section's three
    experts). One where a single expert holds all the weight, exactly; the
    gradient finite on both branches."""
    kept = actual > 0.0
    return _tf.where(kept, _tf.sqrt(_tf.where(kept, agree, 1.0)
                                    / _tf.where(kept, actual, 1.0)),
                     _tf.ones_like(actual))


def _owns(parents):
    """The parents' own-residual variances, `[size, n]` each, zeros for a
    parent with none -- or None where no parent has any."""
    held = [p._own_noise for p in parents]
    if all(g is None for g in held):
        return None
    return [_tf.zeros_like(p._explained_var) if g is None else g
            for p, g in zip(parents, held)]


def _gaps(parents):
    """The parents' realization gaps, `[size, n]` each, zeros for a parent
    with none -- or None where no parent has any."""
    held = [p._realization_gap for p in parents]
    if all(g is None for g in held):
        return None
    return [_tf.zeros_like(p._explained_var) if g is None else g
            for p, g in zip(parents, held)]


def _jitters(parents):
    """The parents' latent jitters, `[size, n]` each, zeros for a parent
    with none -- or None where no parent has any."""
    held = [p._input_jitter for p in parents]
    if all(j is None for j in held):
        return None
    return [_tf.zeros_like(p._explained_var) if j is None else j
            for p, j in zip(parents, held)]


def _feeds_gp(node):
    """Whether a GP node reads this node's output: directly, or through
    nodes that pass the inducing points on."""
    for child in node.children:
        if isinstance(child, _GPNode):
            return True
        if child.propagates_inducing_points and _feeds_gp(child):
            return True
    return False


def _wants_joint(node):
    """Whether `node` hands its children the expected kernel's chain."""
    return _JOINT_PROPAGATION and _feeds_gp(node)


def _certain(experts):
    """Whether a chain carries no uncertainty at all, as an input's does:
    a GP node above it takes the plain kernel."""
    return all(e.variance is None and e.covariance is None for e in experts)


def _held_by_all(node, mean, variance=None):
    """The chain of an output that no expert gives -- an input's: the same
    for every expert, with no covariance with the inducing points."""
    if _slots_of(node.root) is not None:
        return (_Joint(mean[None], None if variance is None
                       else variance[None], None),)
    return tuple(_Joint(mean, variance, None)
                 for _ in _active_experts(node.root))


def _map_chain(experts, mean, spread):
    """Each expert's chain through a node acting output by output: `mean`
    applied to the means, `spread` to the variances and the covariances."""
    if experts is None:
        return None
    return tuple(_Joint(mean(e.mean),
                        None if e.variance is None else spread(e.variance),
                        None if e.covariance is None
                        else spread(e.covariance),
                        None if e.within is None else spread(e.within))
                 for e in experts)


def _chain_of(moments):
    """The chain a parent's `propagate` handed on, or None."""
    return getattr(moments, "experts", None)


def _added(values, weights=None, power=1):
    """Tensors added up, each times its weight to `power` where weights
    are given (one per value, broadcasting over the last axis); a None is
    zero, and the sum is None where every value is."""
    kept = [v if weights is None else v * weights[i] ** power
            for i, v in enumerate(values) if v is not None]
    if not kept:
        return None
    return _tf.add_n(_broadcast_all(kept))


def _side_by_side(values, sizes):
    """Tensors joined along their last axis, one per parent of the sizes
    given; a None is zero, shaped as the others but for its own size, and
    the result is None where every value is."""
    if all(v is None for v in values):
        return None
    shape = _tf.shape(next(v for v in values if v is not None))
    filled = [_tf.zeros(_tf.concat([shape[:-1], [size]], 0), _tf.float64)
              if v is None else v for v, size in zip(values, sizes)]
    return _tf.concat(_broadcast_leading(filled), axis=-1)


def _combined_covariances(rows, combine):
    """A node's covariances at the inducing points from its parents', one
    row per expert, `combine` applied to each: None where no parent holds
    any."""
    if all(c is None for row in rows for c in row):
        return None
    return tuple(combine(row) for row in rows)


def _sum_chains(chains, weights=None):
    """The chains of several parents added, expert by expert -- each times
    its weight and its spreads times the square, where weights are given --
    the parents taken as independent, as their variances are."""
    if any(c is None for c in chains):
        return None
    return tuple(_Joint(_added([p.mean for p in parts], weights, 1),
                        _added([p.variance for p in parts], weights, 2),
                        _added([p.covariance for p in parts], weights, 2),
                        _added([p.within for p in parts], weights, 2))
                 for parts in zip(*chains))


def _broadcast_all(values):
    """Tensors brought to one shape, for adding up."""
    if len(values) < 2:
        return values
    shape = _tf.shape(values[0])
    for v in values[1:]:
        shape = _tf.broadcast_dynamic_shape(shape, _tf.shape(v))
    return [_tf.broadcast_to(v, shape) for v in values]


def _joined_chains(chains, sizes):
    """The chains of several parents side by side, output after output,
    as `Concatenate` joins them; a part one parent lacks is zero."""
    if any(c is None for c in chains):
        return None
    return tuple(_Joint(
        _tf.concat(_broadcast_leading([p.mean for p in parts]), axis=-1),
        _side_by_side([p.variance for p in parts], sizes),
        _side_by_side([p.covariance for p in parts], sizes),
        _side_by_side([p.within for p in parts], sizes))
        for parts in zip(*chains))


def _broadcast_leading(values):
    """Tensors brought to one shape on every axis but the last, which is
    what they are to be joined along."""
    if len(values) < 2:
        return values
    shape = _tf.shape(values[0])[:-1]
    for v in values[1:]:
        shape = _tf.broadcast_dynamic_shape(shape, _tf.shape(v)[:-1])
    return [_tf.broadcast_to(v, _tf.concat([shape, _tf.shape(v)[-1:]], 0))
            for v in values]


def _covariances_of(node, ids):
    """The covariances between `node`'s outputs at the inducing points of
    the experts `ids`, `[m, m, size]` each, or None for each where the node
    holds none (see `_points_of`)."""
    held = node.inducing_points_covariance
    if held is None:
        return [None] * len(ids)
    if len(held) == node.root.n_experts:
        positions = ids
    else:
        subset = _subset_of(node.root)
        positions = [subset.index(i) for i in ids]
    return [held[p] for p in positions]


def _aligned_covariances(parents, root):
    """`_aligned_points` for the covariances: one row per expert the node
    will hold, one entry per parent, None where a parent holds none."""
    if _slots_of(root) is not None:
        return [[None if p.inducing_points_covariance is None
                 else p.inducing_points_covariance[0] for p in parents]]
    ids = _active_experts(root)
    held = [_covariances_of(p, ids) for p in parents]
    return [[h[k] for h in held] for k in range(len(ids))]


def _slot_covariance(node):
    """The covariances `node` hands on under slots, `[slots, m, m, size]`,
    or None (see `_slot_points`)."""
    if node.inducing_points_covariance is None:
        return None
    m = padded_inducing_points(node.root)[0].shape[1]
    size = _slots_of(node.root).size
    return _tf.reshape(node.inducing_points_covariance[0], [size, m, m, -1])


def _node_seed(seed, key):
    """The seed for one node's draw: the sweep's seed with the node's name
    folded into its second entry.

    Every draw in a sweep is handed the same seed, so without the fold two
    GP nodes of one size on one root drew the same numbers -- measured
    2026-09-08: the latent realizations of Jura's rock and metal leaves
    correlated at 0.995, component for component, a coupling nobody
    modelled. A node's name is numbered within its tree and replayed by a
    save, so the fold is stable across a reload; a CRC rather than `hash`,
    which Python salts per process. A node with no name yet (one drawn
    outside a model) keeps the bare seed.
    """
    if key is None:
        return seed
    digest = _zlib.crc32(str(key).encode("utf-8")) & 0x7FFFFFFF
    return [seed[0], seed[1] + digest]


def _pcg32(x):
    """The PCG hash (Jarzynski & Olano 2020) on 32-bit words held in
    int64, masked so that no product overflows."""
    mask = _tf.constant(0xFFFFFFFF, _tf.int64)
    state = _tf.bitwise.bitwise_and(x * 747796405 + 2891336453, mask)
    word = _tf.bitwise.bitwise_and(_tf.bitwise.bitwise_xor(
        _tf.bitwise.right_shift(state, _tf.bitwise.right_shift(state, 28)
                                + 4), state) * 277803737, mask)
    return _tf.bitwise.bitwise_and(_tf.bitwise.bitwise_xor(
        _tf.bitwise.right_shift(word, 22), word), mask)


def _location_normals(coords, count, seed, key):
    """Standard normals `[n, count]`, row `r` a function of the location
    `coords[r]` alone, with the seed, `key` (a node's name and purpose) and
    the column: the same at a location whatever batch holds it, which is
    what keeps a realization independent of the batching.

    Two 32-bit states hashed over the coordinates' bits (two locations
    share their draws only where both collide), then each column's pair of
    uniforms hashed from both and turned normal by Box and Muller. Checked
    2026-10-18 on 640 000 draws (mean, variance, a Kolmogorov-Smirnov test,
    the largest correlation between columns, neighbouring rows) and on
    grids of steps from 1e-9 to 1e6 at a northing of 2.8e6, each variance
    within about one standard error of one."""
    mask = _tf.constant(0xFFFFFFFF, _tf.int64)
    bits = _tf.bitcast(_tf.cast(coords, _tf.float64), _tf.int64)
    lo = _tf.bitwise.bitwise_and(bits, mask)
    hi = _tf.bitwise.bitwise_and(_tf.bitwise.right_shift(bits, 32), mask)
    digest = _zlib.crc32(str(key).encode("utf-8")) & 0x7FFFFFFF
    s0 = _tf.bitwise.bitwise_and(_tf.cast(seed[0], _tf.int64), mask)
    s1 = _tf.bitwise.bitwise_and(_tf.cast(seed[1], _tf.int64) + digest, mask)
    start = _tf.fill(_tf.shape(coords)[:1],
                     _pcg32(_tf.bitwise.bitwise_xor(_pcg32(s0), s1)))
    h1, h2 = start, _pcg32(start + 0x5BD1E995)
    for j in range(int(coords.shape[-1])):
        h1 = _pcg32(_tf.bitwise.bitwise_xor(h1, lo[:, j]))
        h1 = _pcg32(_tf.bitwise.bitwise_xor(h1, hi[:, j]))
        h2 = _pcg32(_tf.bitwise.bitwise_xor(h2, hi[:, j]))
        h2 = _pcg32(_tf.bitwise.bitwise_xor(h2, lo[:, j]))
    pairs = (count + 1) // 2
    idx = _pcg32(_tf.range(2 * pairs, dtype=_tf.int64))
    word = _pcg32(_tf.bitwise.bitwise_xor(
        _pcg32(_tf.bitwise.bitwise_xor(h1[:, None], idx[None])),
        h2[:, None]))
    u = (_tf.cast(word, _tf.float64) + 0.5) / 4294967296.0
    radius = _tf.sqrt(-2.0 * _tf.math.log(u[:, 0::2]))
    angle = 2.0 * _np.pi * u[:, 1::2]
    return _tf.concat([radius * _tf.cos(angle), radius * _tf.sin(angle)],
                      axis=1)[:, :count]


# the most dimensions SciPy's Sobol sequence has direction numbers for
_SOBOL_DIMENSIONS = 21201


def _simulation_normals(shape, seed, key=None):
    """Standard normals shaped `[size, n, n_sim]` for the posterior draws.

    Monte Carlo is a stateless draw. Under `simulation_rule(True)` the same
    numbers come instead from a seeded-scramble Sobol sequence pushed through
    the normal quantile: each simulation is one point of a `size * n`-
    dimensional sequence, so the ensemble covers the posterior evenly rather
    than by chance. `shape` and `seed` are Python values at trace time, which
    is what lets the points be computed once and embedded as a constant.
    Either way the numbers are fixed by the seed, so a value does not depend
    on the batch that computed it. `key` -- the drawing node's name -- is
    folded into the seed (`_node_seed`), so two nodes handed one seed draw
    different numbers. Under the Sobol rule a different scramble is not
    enough: SciPy's is a linear matrix scramble, whose leading bit stays a
    linear function of the base digits, so two scrambles of one sequence
    keep their points paired (measured: the leaves' latent realizations
    still correlated at 0.37). So the realizations are also put in an order
    of the node's own, drawn from the same seed: each node keeps its evenly
    spread set, and realization k of one node no longer sits beside
    realization k of another. A draw of more dimensions than SciPy's Sobol
    sequence has (`_SOBOL_DIMENSIONS`) -- the noise at the inducing points
    of a large model -- stays Monte Carlo.
    """
    seed = _node_seed(seed, key)
    if not _QMC_SIMULATIONS or int(shape[0]) * int(shape[1]) > _SOBOL_DIMENSIONS:
        # Philox named rather than left to `auto_select`, which picks
        # another generator under XLA (`jit_predict`)
        return _tf.random.stateless_normal(
            shape=shape, seed=seed, dtype=_tf.float64, alg="philox")

    size, n, n_sim = (int(s) for s in shape)
    rng = _np.random.default_rng([abs(int(s)) for s in seed])
    with _warnings.catch_warnings():
        # scipy warns unless n_sim is a power of two; the balance it asks
        # for helps but is not required
        _warnings.simplefilter("ignore")
        points = _rnd.sobol_engine(size * n, rng).random(n_sim)
    normals = _special.ndtri(_np.clip(points, 1e-6, 1 - 1e-6))
    if key is not None:
        normals = normals[rng.permutation(n_sim)]
    return _tf.constant(
        normals.reshape([n_sim, size, n]).transpose([1, 2, 0]), _tf.float64)


# --------------------------------------------------------------------------- #
# the expected kernel
# --------------------------------------------------------------------------- #
# A GP node whose input is another node's uncertain output takes, under
# `GPOptions(propagation="joint")`, the covariance E[k(h(x), h(y))] over the
# input's joint distribution -- which needs the variance of the difference
# h(x) - h(y), so the covariance between the two locations as well as their
# variances. For the Gaussian kernel the expectation is closed. The kernels
# that are scale mixtures of Gaussians, k(d) = E_w[exp(-w d^2)], take it
# component by component, over a fixed set of components with positive
# weights: a positive sum of expected Gaussian kernels is a covariance
# whatever its nodes, so the inducing points' matrix stays positive definite,
# where nodes placed pair by pair (measured first: Laplace-Hermite about each
# pair's tilted measure) err by 7e-3 on the exponential and guarantee
# nothing. Derivation and measurements: `docs/expected-kernel.md`.

# the Matern family read through 8 fitted Gaussians each, sum_q w_q
# exp(-r_q d^2) over the distance in ranges, the weights summing to one so
# that a covariance's diagonal stays one: fitted by
# `docs/benchmarks/kernel_mixtures.py`, the largest error over [0, 6] ranges
# 5.32e-4 (exponential), 1.03e-5 (Matern32) and 9.15e-6 (Matern52), the
# supremum over 2.6 million distances (the fit's own distances read 5.1e-4,
# 9.8e-6 and 9.1e-6) -- which bounds the expected kernel's at any range and
# any uncertainty, the expectation being linear in the mixture. The bound
# is per entry: as a matrix over certain inputs the mixture differs from
# the closed form by about a nugget in 2-D and more in 3-D, which is why
# it serves uncertain inputs only. Measured against the trapezoid
# over each kernel's own mixing measure they replace (52, 32 and 28
# components, 1e-7): 3.5 to 6.5 times fewer evaluations
_KERNEL_MIXTURES = {
    _kr.Exponential: (
        (0.99353925727621273, 3.3888193300513523, 12.918190801234061,
         57.032592822643089, 305.13453091903932, 2169.502626707987,
         24917.497245652659, 921566.41220288316),
        (0.10583563086085193, 0.30159085568923139, 0.278218876296772,
         0.16919913539835968, 0.086494459885879116, 0.039068092644517549,
         0.015136513506592337, 0.0044564357177960439)),
    _kr.Matern32: (
        (1.0880466624657978, 2.2363121733574021, 4.7231391881645335,
         10.67412121993307, 26.587831672090051, 76.258839280320188,
         275.93676370152588, 1671.1712412119864),
        (0.036588330279395669, 0.23342241322629709, 0.35523711836715716,
         0.24168940845966788, 0.09897435763757878, 0.027991020429147327,
         0.0054965623174983106, 0.00060078928325784677)),
    _kr.Matern52: (
        (1.2580597454939826, 2.4331415607782336, 4.8849517861830112,
         10.770000331335869, 27.79264531658427, 67.822283244787457,
         113.55171525815763, 14964.867586466944),
        (0.054071122242525964, 0.32679209607345494, 0.40374906109805481,
         0.1782403835619305, 0.034268505964559853, 0.0010506800096522499,
         0.0018281490507311728, 1.9990905547959023e-09)),
}
# the rational quadratic's components, on a grid that follows its trained
# `scale` (narrow and far up when it is large, long when it is small):
# 4e-5 or better for scales from 1e-3 to 100
_RQ_NODES = 48


def _expected_kernel_supported(kernel):
    """Whether a GP node can read an uncertain input with `kernel`: the
    Gaussian, and the scale mixtures of Gaussians."""
    return type(kernel) in (_kr.Gaussian, _kr.RationalQuadratic) \
        or type(kernel) in _KERNEL_MIXTURES


def _kernel_components(kernel):
    """`kernel` as a positive mixture of Gaussians in the distance in
    ranges, `constant + sum_q w_q exp(-r_q d^2)`: the rates and the weights
    as tensors, and the constant part -- one component for the Gaussian, the
    fitted table for the Matern family, the rational quadratic's grid."""
    if type(kernel) is _kr.Gaussian:
        return (_tf.constant([3.0], _tf.float64),
                _tf.constant([1.0], _tf.float64), 0.0)
    if type(kernel) is _kr.RationalQuadratic:
        omega, weights, below, _ = _rq_components(
            kernel.parameters["scale"].get_value())
        return omega, weights, below
    if type(kernel) in _KERNEL_MIXTURES:
        rates, weights = _KERNEL_MIXTURES[type(kernel)]
        return (_tf.constant(rates, _tf.float64),
                _tf.constant(weights, _tf.float64), 0.0)
    raise NotImplementedError(
        "the expected kernel takes the Gaussian kernel or a scale mixture of "
        "Gaussians (Exponential, Matern32, Matern52, RationalQuadratic); %s "
        "is neither" % type(kernel).__name__)


def _rq_components(alpha):
    """The rational quadratic's components at `scale` alpha, as tensors:
    w = 3 g / alpha, g ~ Gamma(alpha, 1), on a trapezoid in log g placed
    about the mode and wide enough for the tail a small alpha has."""
    q = _RQ_NODES
    centre = _tf.math.log(alpha)
    width = 8.0 / _tf.sqrt(alpha)
    lo = _tf.maximum(_tf.math.log(1e-7 * alpha / 3.0), centre - width)
    hi = _tf.minimum(_tf.math.log(1e9 * alpha / 3.0),
                     centre + _tf.maximum(width, 4.0))
    step = (hi - lo) / (q - 1)
    y = lo + step * _tf.range(q, dtype=_tf.float64)
    ends = _tf.constant([0.5] + [1.0] * (q - 2) + [0.5], _tf.float64)
    weights = ends * step * _tf.exp(
        alpha * y - _tf.exp(y) - _tf.math.lgamma(alpha))
    below = _tf.math.igamma(alpha, _tf.exp(lo))
    above = _tf.math.igammac(alpha, _tf.exp(hi))
    weights = weights * (1.0 - below - above) / _tf.reduce_sum(weights)
    return 3.0 * _tf.exp(y) / alpha, weights, below, above


# The random features' frequencies (`_lattice_frequencies`). A component is
# drawn with a share going as its weight to `_FEATURE_TEMPER`, which draws
# the high-rate components -- the high frequencies, all that is left of the
# prior draw near the inducing points -- more often than their weight, the
# importance weights putting the covariance back; the golden-ratio
# conjugate and the plastic number generate the directions' lattices.
_FEATURE_TEMPER = 0.25
_GOLDEN = (5.0 ** 0.5 - 1.0) / 2.0
_PLASTIC = 1.324717957244746
# the table the modulus is inverted on, in log r, and the Newton steps that
# polish each value inside its interval of the table
_MODULUS_GRID = (-20.0, 20.0, 4097)
_MODULUS_STEPS = 4


def _log_modulus_survival(log_r, rates, shares, d):
    """`log P(|omega| > r)` and its derivative in `log r` for a frequency
    drawn from the mixture with `shares` of Gaussians of variance `2 rates`
    per coordinate: `|omega|² / 2c ~ chi²(d)` for each, so the survival is
    `sum_q shares_q Q(d/2, r² / 4 c_q)`. `log_r` `[...]`."""
    half = _tf.constant(0.5 * d, _tf.float64)
    x = _tf.exp(2.0 * log_r)[..., None] / (2.0 * rates)       # r² / 2c
    survival = _tf.reduce_sum(shares * _tf.math.igammac(half, 0.5 * x), -1)
    # the chi-square density of x times dx / dlog r = 2x: the density of
    # log r, which is what the Newton step divides by
    log_density = (half - 1.0) * _tf.math.log(x) - 0.5 * x \
        - half * _np.log(2.0) - _tf.math.lgamma(half) + _tf.math.log(2.0 * x)
    density = _tf.reduce_sum(shares * _tf.exp(log_density), -1)
    survival = _tf.maximum(survival, 1e-300)
    return _tf.math.log(survival), -density / survival


def _lattice_frequencies(rates, weights, d, pairs, seeds):
    """`pairs` frequencies of the kernel `sum_q weights_q exp(-rates_q r²)`
    and their importance weights: `[pairs, d]`, `[pairs]` summing to the
    weights' total.

    A frequency is drawn from the mixture with shares `weights^temper` (the
    proposal), its modulus stratified -- one uniform per stratum `[j, j +
    1) / pairs`, inverted through the proposal's survival on a table in log
    r and polished by Newton steps -- and its direction from a lattice that
    shares the stratum's index, so that modulus and direction are jointly
    spread (a rank-1 lattice): the golden angle in 2-D, the plastic number's
    lattice on the sphere turned by one random rotation in 3-D, plain
    directions beyond. Each frequency is marginally from the proposal, so
    the weights `target / proposal`, normalized, make the features'
    covariance the kernel's in expectation. `seeds` names the three draws:
    the strata, the lattice's shifts, the rotation or plain directions."""
    shares = weights / _tf.reduce_sum(weights)
    tempered = weights ** _FEATURE_TEMPER
    tempered = tempered / _tf.reduce_sum(tempered)
    j = _tf.range(pairs, dtype=_tf.float64)
    u = (j + _tf.random.stateless_uniform(
        [pairs], seeds[0], dtype=_tf.float64, alg="philox")) / pairs
    target = _tf.math.log1p(-u)                       # log P(|omega| > r)

    # the table: survival decreasing in log r, so its negation is sorted
    lo, hi, count = _MODULUS_GRID
    grid = _tf.cast(_tf.linspace(lo, hi, count), _tf.float64)
    table, _ = _log_modulus_survival(grid, rates, tempered, d)
    k = _tf.clip_by_value(_tf.searchsorted(-table, -target, side="left"),
                          1, count - 1)
    left, right = _tf.gather(grid, k - 1), _tf.gather(grid, k)
    s_left, s_right = _tf.gather(table, k - 1), _tf.gather(table, k)
    gap = s_right - s_left
    frac = _tf.where(gap < 0.0, (target - s_left)
                     / _tf.where(gap < 0.0, gap, -1.0), 0.0)
    log_r = left + _tf.clip_by_value(frac, 0.0, 1.0) * (right - left)
    for _ in range(_MODULUS_STEPS):
        value, slope = _log_modulus_survival(log_r, rates, tempered, d)
        step = _tf.where(slope < 0.0, (value - target)
                         / _tf.where(slope < 0.0, slope, -1.0), 0.0)
        log_r = _tf.clip_by_value(log_r - step, left, right)
    r = _tf.exp(log_r)

    if d == 1:
        # cosine and sine together: the sign of a frequency changes nothing
        directions = _tf.ones([pairs, 1], _tf.float64)
    elif d == 2:
        shift = _tf.random.stateless_uniform(
            [1], seeds[1], dtype=_tf.float64, alg="philox")
        angle = 2.0 * _np.pi * _tf.math.floormod(shift[0] + j * _GOLDEN,
                                                 1.0)
        directions = _tf.stack([_tf.cos(angle), _tf.sin(angle)], 1)
    elif d == 3:
        # the polar coordinate and the azimuth jointly spread with the
        # modulus; one with the modulus' order alone was worse than plain
        # draws (`subset_lattice_geoml.py` of the research)
        shift = _tf.random.stateless_uniform(
            [2], seeds[1], dtype=_tf.float64, alg="philox")
        z = 1.0 - 2.0 * _tf.math.floormod(shift[0] + j / _PLASTIC, 1.0)
        azimuth = 2.0 * _np.pi * _tf.math.floormod(
            shift[1] + j / _PLASTIC ** 2, 1.0)
        ring = _tf.sqrt(_tf.maximum(1.0 - z ** 2, 0.0))
        directions = _tf.stack([ring * _tf.cos(azimuth),
                                ring * _tf.sin(azimuth), z], 1)
        q, r_q = _tf.linalg.qr(_tf.random.stateless_normal(
            [3, 3], seeds[2], dtype=_tf.float64, alg="philox"))
        q = q * _tf.sign(_tf.linalg.diag_part(r_q))[None, :]
        directions = _tf.matmul(directions, q, transpose_b=True)
    else:
        g = _tf.random.stateless_normal([pairs, d], seeds[2],
                                        dtype=_tf.float64, alg="philox")
        directions = g / _tf.norm(g, axis=1, keepdims=True)

    def log_density(mix):
        # the d-dimensional density at the frequency, up to the factor the
        # target and the proposal share
        return _tf.reduce_logsumexp(
            _tf.math.log(mix) - 0.5 * d * _tf.math.log(rates)
            - (r ** 2)[:, None] / (4.0 * rates), -1)

    log_w = log_density(shares) - log_density(tempered)
    a = _tf.exp(log_w - _tf.reduce_max(log_w))
    a = _tf.reduce_sum(weights) * a / _tf.reduce_sum(a)
    return r[:, None] * directions, a


def _feature_values(scaled, frequencies, amplitudes, constant, spread=None,
                    dtype=_tf.float64):
    """The random features at `scaled` `[..., p, d]` (coordinates in
    ranges): `[..., p, 2 J + 1]`, a cosine and a sine per frequency
    weighted by the square root of its importance weight `amplitudes`, then
    the constant's. `spread`, a variance per coordinate in ranges squared,
    damps each frequency by `exp(-½ ωᵀ diag(v) ω)`: the feature averaged
    over an uncertain point. The phase is taken in double and reduced
    modulo 2 pi before a cast to `dtype`: far from the origin it is large,
    and single precision would keep none of its fraction."""
    phase = _tf.einsum("...pd,jd->...pj", scaled, frequencies)
    scale = _tf.sqrt(amplitudes)
    if spread is not None:
        scale = scale * _tf.exp(-0.5 * _tf.einsum(
            "...pd,jd->...pj", spread, frequencies ** 2))
    if dtype != _tf.float64:
        phase = _tf.cast(phase - 2.0 * _np.pi * _tf.round(
            phase / (2.0 * _np.pi)), dtype)
    scale = _tf.cast(scale, dtype)
    cosines = scale * _tf.cos(phase)
    sines = scale * _tf.sin(phase)
    flat = _tf.ones_like(cosines[..., :1]) * _tf.cast(_tf.sqrt(constant),
                                                       dtype)
    return _tf.concat([cosines, sines, flat], axis=-1)


def _recomputed(fn, *args):
    """`fn(*args)`, its intermediates recomputed in the backward pass rather
    than stored (`tf.recompute_grad`); the arguments that are not tensors --
    None, numbers, flags -- are held aside, since only tensors may cross
    into it. Variables `fn` reads are differentiated as usual."""
    keep = [i for i, a in enumerate(args) if _tf.is_tensor(a)]

    def inner(*tensors):
        full = list(args)
        for i, t in zip(keep, tensors):
            full[i] = t
        return fn(*full)

    return _tf.recompute_grad(inner)(*[args[i] for i in keep])


def _mixture_terms(omega, weights, constant, dif2, v, dif, r2, gradient):
    """The expected kernel's sum over its Gaussian components, and with
    `gradient` its slope, as `_expected_kernel` defines them; every
    component's terms are kept for the backward pass."""
    total = constant + _tf.zeros_like(dif2[..., 0])
    slope = _tf.zeros_like(dif2) if gradient else None
    for i in range(int(omega.shape[0])):
        w = omega[i]
        inflated = 1.0 + 2.0 * w * v
        term = weights[i] * _tf.exp(
            -0.5 * _tf.reduce_sum(_tf.math.log1p(2.0 * w * v), -1)
            - w * _tf.reduce_sum(dif2 / inflated, -1))
        total = total + term
        if gradient:
            slope = slope - term[..., None] * 2.0 * w * dif                 / (r2 * inflated)
    return total, slope


def _summed_to(g, shape):
    """`g` summed over the axes along which `shape` was broadcast to it."""
    _, axes = _tf.raw_ops.BroadcastGradientArgs(s0=_tf.shape(g), s1=shape)
    return _tf.reshape(_tf.reduce_sum(g, axes), shape)


def _chunked_sums(fn, inputs, n_chunks):
    """`sum_c fn(c, *inputs)` for `c` in `range(n_chunks)`, a tuple of
    tensors, with one chunk's intermediates alive at a time in both passes.

    A `while_loop` alone keeps every iteration's intermediates for the
    backward pass, so the gradient is a loop of its own: each chunk
    recomputed under a local tape, its vector-Jacobian product added in.
    `fn` must read no variable -- whatever it differentiates arrives in
    `inputs`, all tensors."""
    inputs = tuple(inputs)
    if _quadrature_xla():
        fn = _tf.function(fn, jit_compile=True)
    if n_chunks == 1:
        # one chunk holds everything: no loop, no recomputation, and
        # TensorFlow's own gradient
        return tuple(fn(_tf.constant(0), *inputs))

    @_tf.custom_gradient
    def run(*xs):
        first = fn(_tf.constant(0), *xs)

        def forward(c, *acc):
            return (c + 1,) + tuple(a + y for a, y in zip(acc, fn(c, *xs)))

        out = _tf.while_loop(lambda c, *_: c < n_chunks, forward,
                             (_tf.constant(1),) + tuple(first),
                             parallel_iterations=1)[1:]

        def backward(*upstream):
            upstream = [_tf.zeros_like(o) if g is None else g
                        for g, o in zip(upstream, out)]

            def step(c, *acc):
                with _tf.GradientTape() as tape:
                    tape.watch(xs)
                    ys = fn(c, *xs)
                gs = tape.gradient(
                    ys, xs, output_gradients=upstream,
                    unconnected_gradients=_tf.UnconnectedGradients.ZERO)
                return (c + 1,) + tuple(a + g for a, g in zip(acc, gs))

            return _tf.while_loop(
                lambda c, *_: c < n_chunks, step,
                (_tf.constant(0),) + tuple(_tf.zeros_like(x) for x in xs),
                parallel_iterations=1)[1:]

        return out, backward

    return run(*inputs)


def _chunked_map(fn, inputs, n_chunks):
    """`fn(c, *inputs)` for `c` in `range(n_chunks)`, each `[chunk, ...]`,
    stacked along the first axis, with one chunk's intermediates alive at a
    time in both passes: the forward pass a `while_loop` writing a
    `TensorArray`, the backward pass a loop of its own recomputing each
    chunk under a local tape (`_chunked_sums` is the same for a sum). `fn`
    must read no variable; whatever it differentiates arrives in
    `inputs`, all tensors."""
    inputs = tuple(inputs)
    if _realization_xla():
        fn = _tf.function(fn, jit_compile=True)
    if n_chunks == 1:
        return fn(_tf.constant(0), *inputs)

    @_tf.custom_gradient
    def run(*xs):
        def forward(c, out):
            return c + 1, out.write(c, fn(c, *xs))

        # the first chunk outside the loop, for its static shape: a
        # TensorArray filled in a while_loop concatenates to an unknown
        # leading size, and a LikelihoodMixture places each realization by
        # their count, which it reads off the shape
        first = fn(_tf.constant(0), *xs)
        _, out = _tf.while_loop(
            lambda c, _: c < n_chunks, forward,
            (_tf.constant(1),
             _tf.TensorArray(_tf.float64, n_chunks).write(0, first)),
            parallel_iterations=1)
        result = out.concat()
        if first.shape.rank is not None and first.shape[0] is not None:
            result.set_shape([n_chunks * first.shape[0]] + first.shape[1:])

        def backward(upstream):
            chunk = _tf.shape(upstream)[0] // n_chunks

            def step(c, *acc):
                with _tf.GradientTape() as tape:
                    tape.watch(xs)
                    y = fn(c, *xs)
                gs = tape.gradient(
                    y, xs, output_gradients=upstream[c * chunk:
                                                     (c + 1) * chunk],
                    unconnected_gradients=_tf.UnconnectedGradients.ZERO)
                return (c + 1,) + tuple(a + g for a, g in zip(acc, gs))

            return _tf.while_loop(
                lambda c, *_: c < n_chunks, step,
                (_tf.constant(0),) + tuple(_tf.zeros_like(x) for x in xs),
                parallel_iterations=1)[1:]

        return result, backward

    return run(*inputs)


def _conditioned_kernel(h, mean, var, cov, points, points_var, r2, omega,
                        weights, constant, rational):
    """The kernel between realizations of an input, `h` `[..., n, S, d]`,
    and inducing points conditioned on each through the input's chain --
    mean `[..., n, d]`, variance, covariance with the points `[..., n, m,
    d]` -- averaged over what is left of the points' spread: `[..., n, S,
    m]`. The ranges squared and the kernel's components are arguments, so
    that a chunked map can differentiate them."""
    gain = _tf.math.divide_no_nan(cov, var[..., :, None, :])
    dev = h - mean[..., :, None, :]
    left = _tf.maximum(points_var[..., None, :, :] - gain * cov,
                       0.0)[..., :, None, :, :]
    if _QUADRATURE_DTYPE != _tf.float64 and not rational:
        # as in `_conditioned_sums`: `h - points - gain dev` written as the
        # offset of the means plus the deviation's share, each part in
        # double and scaled by the ranges before the `[.., n, S, m, d]`
        # arrays are made in single precision
        ranges = _tf.sqrt(r2)
        offset_s, dev_s, gain_s, v, omega_s, weights_s = _lowered(
            ((mean[..., :, None, :] - points[..., None, :, :]) / ranges)[
                ..., :, None, :, :],
            (dev / ranges)[..., :, :, None, :], gain[..., :, None, :, :],
            left / r2, omega, weights)
        dif = offset_s + dev_s * (1.0 - gain_s)
        return _tf.cast(_mixture_sum(omega_s, weights_s,
                                     _tf.cast(constant, _QUADRATURE_DTYPE),
                                     dif ** 2, v), _tf.float64)
    dif = h[..., :, :, None, :] - points[..., None, None, :, :] \
        - gain[..., :, None, :, :] * dev[..., :, :, None, :]
    dif2 = dif ** 2 / r2
    v = left / r2
    if rational:
        return _mixture_terms(omega, weights, constant, dif2, v, None, None,
                              False)[0]
    return _mixture_sum(omega, weights, constant, dif2, v)


def _mixture_sum(omega, weights, constant, dif2, v):
    """The total of `_mixture_terms`, the same arithmetic in the same order,
    with a gradient of its own: the backward pass keeps only `dif2` and `v`
    and rebuilds each component's terms from them, one at a time.

    Kept by automatic differentiation, every component's intermediates --
    several `[..., n, m, d]` arrays each, eight components for an
    exponential or a Matern kernel -- stayed alive until the backward pass,
    and an unrolled backward built every component's terms at once, since
    each depends only on the inputs: on a GeoScape network of three such
    readers over a `GPWalk` (17 experts of 227 points on a batch) that was
    about 2 GB of a 10 GB step. In a `while_loop` one component's terms are
    alive at a time. The slope (`gradient=True`, read by `GPWalk` at every
    step) keeps automatic differentiation: given the same treatment it
    needs four accumulators of that size, and measured 1 GB more on the
    same network with its single Gaussian component.
    """
    n_q = int(omega.shape[0])

    def component(q, a2, b):
        w = _tf.gather(omega, q)
        inflated = 1.0 + 2.0 * w * b
        term = _tf.gather(weights, q) * _tf.exp(
            -0.5 * _tf.reduce_sum(_tf.math.log1p(2.0 * w * b), -1)
            - w * _tf.reduce_sum(a2 / inflated, -1))
        return w, inflated, term

    @_tf.custom_gradient
    def mixture(a2, b):
        def forward(q, total):
            return q + 1, total + component(q, a2, b)[2]

        _, total = _tf.while_loop(
            lambda q, _: q < n_q, forward,
            (_tf.constant(0), constant + _tf.zeros(_tf.broadcast_dynamic_shape(
                _tf.shape(a2), _tf.shape(b))[:-1], a2.dtype)),
            parallel_iterations=1)

        def backward(g):
            def step(q, ga, gb):
                w, inflated, term = component(q, a2, b)
                t = (g * term)[..., None]
                da = -w / inflated
                return (q + 1, ga + t * da,
                        gb + t * (da + 2.0 * w ** 2 * a2 / inflated ** 2))

            # the two may broadcast against each other -- a node's offsets
            # against variances that do not depend on the node -- so the
            # sums run in the shape they make and return to each input's
            zeros = _tf.zeros(_tf.broadcast_dynamic_shape(
                _tf.shape(a2), _tf.shape(b)), a2.dtype)
            _, ga, gb = _tf.while_loop(
                lambda q, *_: q < n_q, step, (_tf.constant(0), zeros, zeros),
                parallel_iterations=1)
            return _summed_to(ga, _tf.shape(a2)), _summed_to(gb, _tf.shape(b))

        return total, backward

    return mixture(dif2, v)


def _expected_kernel(kernel, ranges, mean_x, var_x, mean_y, var_y, cov=None,
                     gradient=False):
    """E[k(h(x), h(y))] over jointly Gaussian inputs.

    `mean_x` is `[..., n, d]` and `mean_y` `[..., m, d]`; the variances are
    shaped alike, or None for none; `cov` is the covariance between the two,
    `[..., n, m, d]`, or None for independent inputs. Each input dimension
    is taken as independent of the others. Returns `[..., n, m]`, and with
    `gradient` also its derivative in `mean_x` at fixed variances,
    `[..., n, m, d]` -- in closed form, component by component.
    """
    with _tf.name_scope("expected_kernel"):
        r2 = ranges ** 2
        dif = mean_x[..., :, None, :] - mean_y[..., None, :, :]
        dif2 = dif ** 2 / r2
        # the variance of the difference, in squared ranges
        v = _tf.zeros_like(dif2)
        if var_x is not None:
            v = v + var_x[..., :, None, :]
        if var_y is not None:
            v = v + var_y[..., None, :, :]
        if cov is not None:
            v = v - 2.0 * cov
        v = _tf.maximum(v / r2, 0.0)

        omega, weights, constant = _kernel_components(kernel)
        if gradient or type(kernel) is _kr.RationalQuadratic:
            # the rational quadratic's components move with a trained
            # parameter, which `_mixture_sum`'s gradient does not carry
            total, slope = _mixture_terms(omega, weights, constant, dif2, v,
                                          dif, r2, gradient)
        else:
            total, slope = _mixture_sum(omega, weights, constant, dif2,
                                        v), None
        # a pair at one place with nothing uncertain between them, where
        # every component reads one, is one exactly, as the diagonal of the
        # inducing points' matrix must be, rather than the weights' sum to
        # rounding
        same = _tf.logical_and(_tf.equal(_tf.reduce_sum(dif2, -1), 0.0),
                               _tf.equal(_tf.reduce_sum(v, -1), 0.0))
        total = _tf.where(same, _tf.ones_like(total), total)
        return (total, slope) if gradient else total


def _kernel_items(kernel, ranges, weight=1.0):
    """`kernel` at `ranges` as the Gaussians the second moment pairs up:
    `(weight, rates)` per component, `weight * w_q exp(-sum rates d²)` over
    the offsets in the input's own units, `rates` `[d]` (or `[1]`)."""
    omega, weights, constant = _kernel_components(kernel)
    if not isinstance(constant, float) or constant != 0.0:
        raise NotImplementedError(
            "the second moment takes the Gaussian kernel and the Matern "
            "family's tables, not %s" % type(kernel).__name__)
    r2 = _tf.reshape(ranges, [-1]) ** 2
    return [(weight * weights[q], omega[q] / r2)
            for q in range(int(omega.shape[0]))]


def _second_moment_supported(kernel):
    """Whether a GP node reading an uncertain input with `kernel` takes the
    second moment: every kernel the expected kernel takes -- in closed form
    for the Gaussian, by quadrature over the input for the others."""
    return _expected_kernel_supported(kernel)


# the scale mixtures' second moment by quadrature over the input: in closed
# form a table of eight Gaussians pairs into 36 terms, each an [n, m, m]
# array, measured 100 times a first-moment training iteration at 100
# inducing points and out of 45 GB at 300 (Matern32, 1000 locations). On
# Walker Lake 32 nodes came within 4.2% of the mixture and 64 within 1.8%
# for the exponential and the Matern32 at every input variance tried
_QUADRATURE_NODES = 64
_QUADRATURE_SEED = 20261009
_QUADRATURE = {}


def _plain_distance(x, y, ranges):
    """The distance in ranges between certain points, `[..., n, m]`, through
    the expansion `|x|² + |y|² - 2 x yᵀ` -- one product of matrices, where
    the differences make an array with the dimensions on it, measured 3.7
    times slower with its gradient. The points are taken about the mean of
    `y`, so that coordinates far from the origin (a mine grid's) do not
    cancel away the digits a short distance needs."""
    scale = _tf.reshape(ranges, [-1])
    ys = y / scale
    origin = _tf.reduce_mean(ys, axis=-2, keepdims=True)
    xs, ys = x / scale - origin, ys - origin
    square = _tf.reduce_sum(xs ** 2, -1)[..., :, None] \
        + _tf.reduce_sum(ys ** 2, -1)[..., None, :] \
        - 2.0 * _tf.matmul(xs, ys, transpose_b=True)
    return _tf.sqrt(_tf.maximum(square, 1e-30))


def _input_rule(dimension):
    """The conditioned quadrature's nodes `[q, dimension]` and weights
    `[q]` (summing to one), or None for equal weights: up to two
    dimensions under the Gauss-Hermite rule (`_QUADRATURE_RULE`, the
    default), the tensor grid of `_HERMITE_POINTS` probabilists'
    Gauss-Hermite points a dimension; else the 64 symmetric Sobol points of
    `_input_nodes`."""
    if _QUADRATURE_RULE == "hermite" and dimension <= 2:
        x, w = _np.polynomial.hermite_e.hermegauss(_HERMITE_POINTS)
        w = w / w.sum()
        grids = _np.meshgrid(*([x] * dimension), indexing="ij")
        weights = _np.prod(_np.meshgrid(*([w] * dimension), indexing="ij"),
                           axis=0)
        return (_np.stack([g.ravel() for g in grids], axis=-1),
                weights.ravel())
    return _input_nodes(dimension), None


def _input_nodes(dimension):
    """Standard normal points for an input of `dimension` coordinates,
    `[q, dimension]`: half of them scrambled Sobol through the normal
    quantile, the other half their negatives, the set whitened to unit
    covariance -- so that its first two moments are the Gaussian's exactly
    and the rule is exact for a quadratic (raw Sobol missed by 4.5% at small
    input variances, through a mean that is not quite zero); fixed by a
    seed of their own, so that a moment depends on nothing else."""
    if dimension not in _QUADRATURE:
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            points = _rnd.sobol_engine(dimension, _QUADRATURE_SEED).random(
                _QUADRATURE_NODES // 2)
        half = _special.ndtri(_np.clip(points, 1e-6, 1 - 1e-6))
        nodes = _np.concatenate([half, -half])
        root = _np.linalg.cholesky(nodes.T @ nodes / len(nodes))
        _QUADRATURE[dimension] = _np.linalg.solve(root, nodes.T).T
    return _QUADRATURE[dimension]


def _second_moment(items, mean, var, points, weights):
    """`sum_ij W_kij E[k(x, z_i) k(x, z_j)]` over `x ~ N(mean, var)` and
    certain points `z`, the kernel given as `_kernel_items`.

    `mean` and `var` are `[..., n, d]`, `points` `[..., m, d]` and `weights`
    a list of stacks `[..., k, m, m]`, each matrix symmetric. Returns one
    `[..., k, n]` per stack -- separate contractions sharing each pair's
    exponential, so that a stack nothing reads costs nothing in a graph.

    Each pair of components `(a, b)` gives, per input dimension,
    `exp(-ab/(a+b) (z_i - z_j)²)` times the expectation of
    `exp(-(a+b) (x - z_ij)²)` about their weighted midpoint `z_ij`, which is
    `(1 + 2(a+b)var)^(-1/2) exp(-(a e_i + b e_j)² / ((a+b)(1 + 2(a+b)var)))`
    in the offsets `e = mean - z`. Expanded, the part tying `i`, `j` and the
    location together is one bilinear form in the offsets, so the whole
    exponent is one product of matrices, `[..., n, m, m]`, and never an
    array with the dimensions on it as well.
    """
    with _tf.name_scope("second_moment"):
        e = mean[..., :, None, :] - points[..., None, :, :]
        gaps = (points[..., :, None, :] - points[..., None, :, :]) ** 2
        ones = _tf.ones_like(e[..., :1])
        totals = [None] * len(weights)
        for p in range(len(items)):
            for q in range(p, len(items)):
                (wa, a), (wb, b) = items[p], items[q]
                c = a + b
                inflated = 1.0 + 2.0 * c * var                 # [..., n, d]
                scaled = e / (c * inflated)[..., :, None, :]
                # the bilinear form with the squares and the normalization
                # folded in as two more coordinates: left [2ab e/(c s), u + h,
                # 1], right [e, 1, v], so one product gives every term
                own = _tf.reduce_sum(a ** 2 * e * scaled, -1, keepdims=True) \
                    + 0.5 * _tf.reduce_sum(_tf.math.log(inflated), -1)[
                        ..., :, None, None]
                other = _tf.reduce_sum(b ** 2 * e * scaled, -1, keepdims=True)
                left = _tf.concat([2.0 * a * b * scaled, own, ones], -1)
                right = _tf.concat([e, ones, other], -1)
                exponent = _tf.matmul(left, right, transpose_b=True) \
                    + _tf.reduce_sum(a * b / c * gaps, -1)[..., None, :, :]
                moment = _tf.exp(-exponent)
                # the pair (b, a) is the transpose of (a, b), and the weights
                # are symmetric
                factor = wa * wb * (1.0 if p == q else 2.0)
                for k, w in enumerate(weights):
                    term = _tf.einsum("...nij,...kij->...kn", moment, w) \
                        * factor
                    totals[k] = term if totals[k] is None \
                        else totals[k] + term
        return totals


def _pair_items(kernel, ranges, d):
    """`kernel` at `ranges` as `_pair_terms` takes it: the scales
    `[Q, d]`, each component `w_q exp(-|h - z|² / (2 s_q))` per dimension,
    and the static pairs `(p, q, weight)`, each once, the weight `w_p w_q`
    doubled where `p != q` -- the pair `(q, p)` being the transpose of
    `(p, q)`, which a quadratic form cannot tell apart."""
    omega, weights, constant = _kernel_components(kernel)
    if not isinstance(constant, float) or constant != 0.0:
        raise NotImplementedError(
            "the deep moments' bound takes the Gaussian kernel and the "
            "Matern family's tables, not %s" % type(kernel).__name__)
    r2 = _tf.reshape(ranges, [-1]) ** 2 * _tf.ones([d], _tf.float64)
    scales = r2[None, :] / (2.0 * omega[:, None])
    w = [float(x) for x in _tf.get_static_value(weights)]
    pairs = tuple((p, q, w[p] * w[q] * (1.0 if p == q else 2.0))
                  for p in range(len(w)) for q in range(p, len(w)))
    return scales, pairs


def _pair_body(scales, mean, var, cov, points, points_var, points_cov,
               alpha, pairs):
    """`alphaᵀ Psi alpha`, `[..., size, n]`, with `Psi = E[k(h, Z)ᵀ k(h,
    Z)]` over a jointly Gaussian input `h` -- mean and variance `[..., n,
    d]`, covariance with the inducing points `[..., n, m, d]` -- and
    inducing points `Z` -- mean and variance `[..., m, d]`, covariance among
    themselves `[..., m, m, d]`. `alpha` is `[..., size, m]`; `scales` and
    `pairs` as `_pair_items` gives them.

    Per dimension the pair `(h - Z_i, h - Z_j)` is Gaussian, with means `e`
    and covariance `S`, and `E exp(-a²/(2 s_p) - b²/(2 s_q))` is `sqrt(s_p
    s_q / |A|) exp(-eᵀ A^-1 e / 2)` with `A = diag(s_p, s_q) + S`; the
    dimensions multiply, so their logarithms are summed and the sum
    exponentiated once."""
    off = mean[..., :, None, :] - points[..., None, :, :]        # [.., n, m, d]
    spread = _tf.maximum(var[..., :, None, :] + points_var[..., None, :, :]
                         - 2.0 * cov, 0.0)
    shared = var[..., :, None, None, :] - cov[..., :, :, None, :] \
        - cov[..., :, None, :, :] + points_cov[..., None, :, :, :]
    oi, oj = off[..., :, :, None, :], off[..., :, None, :, :]
    total = None
    for p, q, weight in pairs:
        sp, sq = scales[p], scales[q]
        a11 = sp + spread[..., :, :, None, :]
        a22 = sq + spread[..., :, None, :, :]
        det = _tf.maximum(a11 * a22 - shared ** 2, 1e-12 * sp * sq)
        quad = (a22 * oi ** 2 - 2.0 * shared * oi * oj + a11 * oj ** 2) / det
        log_pair = _tf.reduce_sum(
            0.5 * _tf.math.log(sp * sq) - 0.5 * _tf.math.log(det) - 0.5 * quad,
            -1)
        term = weight * _tf.einsum("...si,...nij,...sj->...sn", alpha,
                                   _tf.exp(log_pair), alpha)
        total = term if total is None else total + term
    return total


# `_pair_body`'s two passes, compiled or not, by its pairs: built once each
_PAIR_FUNCTIONS = {}
# the bytes a row of `_pair_body` holds per element of its `[..., m, m, d]`
# arrays and per pair of components, both passes: the pair's covariances,
# determinant and exponent and their temporaries
_PAIR_BYTES = 64


def _to_front(x, axis):
    """`x` with `axis` moved to the front."""
    rank = len(x.shape)
    axis = axis % rank
    return _tf.transpose(x, [axis] + [i for i in range(rank) if i != axis])


def _from_front(x, axis):
    """`_to_front` undone: the front axis put back at `axis`."""
    rank = len(x.shape)
    axis = axis % rank
    return _tf.transpose(x, list(range(1, axis + 1)) + [0]
                         + list(range(axis + 1, rank)))


def _pair_terms(scales, mean, var, cov, points, points_var, points_cov,
                alpha, pairs, parallel=1):
    """`_pair_body` with a gradient of its own, a chunk of rows at a time.

    The backward pass keeps the inputs alone and recomputes the terms under
    a tape, and both passes are one XLA kernel where the quadrature's chunks
    are compiled (`_quadrature_xla`). Left to TensorFlow, every `[..., n, m,
    m, d]` intermediate stays alive for the backward pass, and the backward
    pass of a compiled function runs uncompiled: in the report's prototype a
    step of the bound took 8.5 ms against 6.0 this way. The rows are taken
    as many at a time as the quadrature's memory budget holds, `parallel`
    calls of this sharing it (the experts of a node, independent branches of
    one graph): on chapter 5's sixteen experts the rows taken all at once ran
    a 16 GB GPU out of memory."""
    xla = _quadrature_xla()
    if (pairs, xla) not in _PAIR_FUNCTIONS:
        def value(*args):
            return _pair_body(*args, pairs)

        def vjp(upstream, *args):
            with _tf.GradientTape() as tape:
                tape.watch(args)
                total = _tf.reduce_sum(value(*args) * upstream)
            return tape.gradient(
                total, args,
                unconnected_gradients=_tf.UnconnectedGradients.ZERO)

        if xla:
            value = _tf.function(value, jit_compile=True,
                                 reduce_retracing=True)
            vjp = _tf.function(vjp, jit_compile=True, reduce_retracing=True)
        _PAIR_FUNCTIONS[(pairs, xla)] = (value, vjp)
    value, vjp = _PAIR_FUNCTIONS[(pairs, xla)]

    @_tf.custom_gradient
    def terms(*args):
        def grad(upstream):
            return list(vjp(upstream, *args))

        return value(*args), grad

    lead = 1
    for dim in mean.shape[:-2]:
        lead *= _static(dim, 1)
    m, d = _static(points.shape[-2], 1), _static(points.shape[-1], 1)
    rows = max(1, int(_QUADRATURE_MEMORY // (
        _PAIR_BYTES * len(pairs) * parallel * lead * m * m * d)))
    if _static(mean.shape[-2], _QUADRATURE_ROWS) <= rows:
        return terms(scales, mean, var, cov, points, points_var, points_cov,
                     alpha)
    # the rows padded to a whole number of chunks, so that every chunk has
    # one shape, which XLA compiles once; a padded row is a certain input at
    # the origin, finite, and its terms are dropped
    n = _tf.shape(mean)[-2]
    count = (n + rows - 1) // rows

    def padded(x, axis):
        pads = [[0, 0]] * len(x.shape)
        pads[axis % len(x.shape)] = [0, count * rows - n]
        return _tf.pad(x, pads)

    mean_p, var_p, cov_p = padded(mean, -2), padded(var, -2), padded(cov, -3)

    def chunk(c, out):
        rows_c = c * rows + _tf.range(rows)
        part = terms(scales,
                     _tf.gather(mean_p, rows_c, axis=len(mean.shape) - 2),
                     _tf.gather(var_p, rows_c, axis=len(var.shape) - 2),
                     _tf.gather(cov_p, rows_c, axis=len(cov.shape) - 3),
                     points, points_var, points_cov, alpha)
        return c + 1, out.write(c, _to_front(part, -1))

    _, out = _tf.while_loop(
        lambda c, _: c < count, chunk,
        (_tf.constant(0), _tf.TensorArray(_tf.float64, count)),
        parallel_iterations=1)
    return _from_front(out.concat(), -1)[..., :n]


def _hinge(mean, var):
    """`E max(X, 0)` for a Gaussian `X` of `mean` and `var`, smooth in both:
    `mean Phi(z) + sd phi(z)`, `z = mean / sd`."""
    sd = _tf.sqrt(var + 1e-12)
    z = mean / sd
    return mean * 0.5 * _tf.math.erfc(-z / _np.sqrt(2.0)) \
        + sd * _tf.exp(-0.5 * z ** 2) / _np.sqrt(2.0 * _np.pi)


def _graph_state(node):
    """
    The attributes a node holds as tensors, which a traced refresh must return.

    An attribute written while a `tf.function` is tracing keeps a symbolic
    tensor, which is unusable once the trace is over. Reading them off the node
    rather than listing them per class means a new node needs nothing new here.
    """
    graph = _tf.compat.v1.get_default_graph()

    def usable(value):
        # eager, or written by this trace: a symbolic tensor another trace
        # left behind -- a training step's slots after a prediction of the
        # whole model, say -- belongs to a graph that is gone
        return isinstance(value, _tf.Tensor) and (
            not _tf.is_symbolic_tensor(value) or value.graph is graph)

    state = {}
    for name, value in vars(node).items():
        if name.startswith("_"):
            continue
        if usable(value):
            state[name] = value
        elif (isinstance(value, (tuple, list)) and len(value) > 0
                and all(usable(v) for v in value)):
            state[name] = tuple(value)
    return state


def refresh_cached(network, jitter=1e-6, owner=None):
    """
    Refreshes a network once and snapshots it for prediction.

    `refresh` is pure arithmetic over parameters that do not move during
    prediction, but running it eagerly pays Python overhead for each of the
    K x K covariance blocks a multi-expert network builds -- at 32 experts that
    is most of a `predict` call. Tracing it collapses those into one graph
    call. The trace is kept -- on `owner`, or on the node -- so predicting
    again does not rebuild it, and it reads the parameters live, so it also
    follows further training.

    Parameters
    ----------
    network
        The output node of a latent network, or a list of its leaves -- a
        model with one leaf per likelihood, whose leaves may share parents
        or sit on separate trees. Every node is refreshed and snapshotted
        once whichever way it is reached.
    jitter : float
        Small value added to the covariance matrices for numerical stability.
    owner
        Where to keep the trace. A list of leaves has no single node to hang
        it on, so the model passes itself.
    """
    leaves = list(network) if isinstance(network, (list, tuple)) \
        else [network]
    holder = owner if owner is not None else leaves[0]

    # the setting and the expert subset are Python-level branches inside
    # `refresh`, so they are baked into the trace and key the cache
    key = (jitter, _current(), _subset_key(), _slots_key())
    # every expert: one trace, replaced when the key changes; a subset of
    # them, or a number of slots: one trace each, kept, since a prediction
    # by expert visits several in turn and comes back to them
    subsets = None
    if _EXPERT_SUBSET is not None or _EXPERT_SLOTS is not None:
        subsets = holder.__dict__.setdefault("_subset_refresh_graphs", {})
        cached = subsets.get(key)
    else:
        cached = holder._refresh_graph
    if cached is None or cached[0] != key:
        # fixed once, so that the values coming back keep lining up with the
        # nodes they belong to; a parent two leaves share is listed once
        seen, nodes = set(), []
        for leaf in leaves:
            for node in [leaf] + leaf.get_unique_parents():
                if id(node) not in seen:
                    seen.add(id(node))
                    nodes.append(node)

        def traced():
            with once_per_pass():
                for leaf in leaves:
                    leaf.refresh(jitter)
            return [_graph_state(node) for node in nodes]

        cached = (key, _tf.function(traced), nodes)
        if subsets is not None:
            subsets[key] = cached
        else:
            holder._refresh_graph = cached

    _, traced_refresh, nodes = cached
    for node, state in zip(nodes, traced_refresh()):
        for name, value in state.items():
            setattr(node, name, value)

    for node in nodes:
        node.cache_prediction_state()


# Within one pass over a model's leaves -- a refresh, or the propagation of
# one batch -- a node that several children read is refreshed, and
# propagated from given inputs, once: every path from a leaf down to the
# root used to repeat it. On a GeoScape network of three GPs and a `Linear`
# reading one `GPWalk`, a training step walked seven times where two walks
# (the data and the inducing points) were needed. Outside a pass every call
# runs, as it always did.
_ONCE = None

# Whether a GP node reading another node's output -- a deep layer, a
# `GPWalk` -- takes the second moment, its inducing inputs conditioned on
# each quadrature node of the input (the roadmap's plan of 2026-10-18,
# step 1). Off gives the 0.9.3 moments; kept switchable while measured.
_UNCERTAIN_POINTS_SECOND_MOMENT = True

# How that second moment is taken (`GPOptions.deep_moments`): "quadrature",
# the conditioned quadrature over the input's nodes; "hinge", "blur" and
# "bound", the closed forms of the report on the closure of the expected
# kernel, which take no nodes. Set from the options in a model's context and
# read at trace time; the quadrature outside one, as before the option.
_DEEP_MOMENTS = "quadrature"

# Whether a GP node that takes the second moment at an uncertain input
# draws its realizations through its parent's (step 2 of the same plan):
# each realization at the parent's realization, the variance those leave
# out added as noise keyed by location, the inducing inputs conditioned on
# the draw, and the node's own unexplained variance added the same way --
# so the ensemble carries the variance the moments report, and the latent
# jitter the likelihood integrated separately is folded in.
_PATHWISE_REALIZATIONS = True


def _pathwise():
    """Whether realizations are drawn pathwise, carrying the full variance:
    under `GPOptions.full_variance`, unless a test has switched it off."""
    return _FULL_VARIANCE and _PATHWISE_REALIZATIONS

# Inside the training data term (`marginal_draws`): a node drawing its
# realizations through its parent's draws them from each location's own
# marginal instead -- its mean plus its standard deviation times normals
# keyed by location. A bound summed over rows reads each row's realizations
# alone, so the marginal is all it needs, and it costs neither the parent's
# realizations nor their gradient: a `LikelihoodMixture`'s latent shares,
# trained on realizations of a reader on a `GPWalk`, walked the field at
# every realization with its gradient and ran a 16 GB card out of memory.
_MARGINAL_DRAWS = False


# Inside `smooth_draws`: realizations leave out each GP node's own residual
# -- the part its inducing points do not explain, drawn by random features
# or as noise -- which the prediction then integrates analytically from the
# variance the nodes report as `_own_noise` (the user's choice 2(b): the
# realizations carry everything, the prediction stays free of Monte Carlo
# noise in that part).
_SMOOTH_DRAWS = False

# How much memory the conditioned quadrature and the pathwise draws may
# hold at once, in bytes (`GPOptions.quadrature_memory`), and the most rows
# a call carries where the traced shape does not say. Set through
# `quadrature_rule` by the model, read at trace time and keyed like the
# propagation rule. Within the budget a chunk is every node at once,
# differentiated plainly; past it, the largest chunk the budget holds, in a
# loop recomputed in the backward pass. Measured on Walker's GP on a GP
# (`chunk_memory.py`): four nodes a chunk 245 ms a step on the CPU and 130
# on the GPU, all 64 plainly 147 and 60, the bound the same to 1e-8.
_QUADRATURE_MEMORY = 2e9
# the fewest units a looped chunk takes: the four nodes every model ran at
# before the budget, which a network the estimate calls large keeps --
# what else is resident beside a quadrature (sibling readers, a walk) is
# invisible to the estimate, and on GeoScape's network a chunk of 32 it
# allowed ran out of a 24 GB device
_FEWEST_PER_CHUNK = 4
_QUADRATURE_ROWS = 20000
# bytes a node of the quadrature holds per element of its `[n, m, d]`
# arrays, both passes, plainly differentiated (43 measured on Walker's GP
# on a GP on the GPU, `chunk_memory.py`), and a realization of a reader's
# draw per element of its `[n, m, d]` and `[n, size (J + 1)]` arrays, for
# every expert: the experts' arrays are made in one function, branches
# TensorFlow may run together (taken as the quadrature's: at 16 a chunk of
# a hundred realizations on GeoScape's 32 experts ran out of the device)
_NODE_BYTES = 48
# the precision of the conditioned quadrature's large arrays
# (`GPOptions.quadrature_precision`): float32 for the `[..., n, nodes, m, d]`
# arrays and the mixture's components, the offsets, gains and conditional
# variances computed in float64 first and the kernel returned in float64,
# every product and reduction after it in float64 -- except, in a pathwise
# draw, the random features and their products with the inducing points,
# which are float32 too and return to float64 reduced. Set through
# `quadrature_rule` by the model, read at trace time
_QUADRATURE_DTYPE = _tf.float64
_REALIZATION_BYTES = 48
# the quadrature's rule: "hermite", a Gauss-Hermite tensor grid of
# `_HERMITE_POINTS` a dimension up to two dimensions and Sobol beyond (7x7
# measured as close as 1024 Sobol points, `gate_nodes.py`), or "sobol"
# everywhere. And XLA on the body of a quadrature or pathwise chunk: its
# elementwise chains fused, the numbers the same -- on the folded-ore model
# a training step 1.53 -> 1.15 s and a grid prediction 69 -> 46 s
# (`fold_regression/fold_cost.py`); 1.1-1.3x on Walker's GP on a GP. It
# compiles once per batch shape
_QUADRATURE_RULE = "hermite"
_HERMITE_POINTS = 7
_QUADRATURE_XLA = True


@_functools.lru_cache(maxsize=None)
def _gpu_visible():
    """Whether TensorFlow sees a GPU, which a process does not change."""
    return bool(_tf.config.list_logical_devices("GPU"))


def _broadcast_walk():
    """Whether a `GPWalk` writes its d x d updates as broadcast sums and
    carries `h R^T` for the Stein term: on a GPU, where the gradient of a
    batch of 2 x 2 products is slow in float64 (4.7 ms against 0.9 for the
    `h` update of the folded section's walk), and not on a CPU, where the
    broadcast's temporary costs more than the product (`walk_ops.py`)."""
    return _gpu_visible()


def _mixed(jac, x):
    """`sum_j jac[..., i, j] x[..., j, *rest]`, the small axis summed over
    by broadcasting rather than as a batch of matrix products."""
    trailing = len(x.shape) - len(jac.shape) + 1
    for _ in range(trailing):
        jac = jac[..., None]
    return _tf.reduce_sum(jac * _tf.expand_dims(x, -trailing - 2),
                          axis=-trailing - 1)


def _on_diagonal(g, eye):
    """`g` `[..., s, n, q]` on the `d == s` blocks of `[..., n, d, s, q]`."""
    rank = len(g.shape)
    perm = list(range(rank - 3)) + [rank - 2, rank - 3, rank - 1]
    return eye[:, :, None] * _tf.transpose(g, perm)[..., None, :, :]


# the quadrature's budget where a model sets none (`GPOptions(
# quadrature_memory=None)`): this share of the device's memory, divided among
# the GP nodes that take the quadrature, and never more than the fixed 2e9 of
# 0.9.4-0.9.6. A step runs those nodes' loops as independent branches, which
# TensorFlow may run together: on a GeoScape network of three such nodes on
# a 16 GB GPU a step peaked at 4.5-7.6 GB for 465 batches and then, on an
# ordinary batch, at 14.3 GB, out of memory (2026-10-23)
_BUDGET_SHARE = 0.2
_FIXED_BUDGET = 2e9

# the share of the device's memory a training step may spend keeping the
# steps of its walks for the backward pass rather than recomputing them,
# divided among the walks of a tree and the experts each one walks
# (`GPWalk._keeps_steps`); zero recomputes always, as before 0.10.3
_WALK_SHARE = 0.2


@_functools.lru_cache(maxsize=None)
def _device_bytes():
    """The memory TensorFlow can use on the device a model runs on -- the
    GPU's where one is visible, else the host's -- rounded down to a whole
    GiB, or None where it cannot be read."""
    # the capacity, never what is free at the time, and rounded: a few
    # hundred MB more or less free when the process started must not move
    # the budget, which sets the chunks and so the rounding. Down, never to
    # the nearest power of two, which read a 16 GB card's 14.35 GB as
    # 17.2 and let a training step plan for memory it did not have
    # (2026-12-13)
    size = None
    if _gpu_visible():
        from tensorflow.python.client import device_lib
        limits = [d.memory_limit for d in device_lib.list_local_devices()
                  if d.device_type == "GPU"]
        size = limits[0] if limits else None
    else:
        try:
            import os
            size = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (AttributeError, ValueError, OSError):
            size = None
    if not size:
        return None
    return float(max(size // 2 ** 30, 1) * 2 ** 30)


def _automatic_budget(n_nodes):
    """The quadrature's memory budget for a model with `n_nodes` GP nodes
    taking it, from the device's memory."""
    device = _device_bytes()
    if device is None:
        return _FIXED_BUDGET
    return min(_FIXED_BUDGET, _BUDGET_SHARE * device / max(1, n_nodes))


# what a GP node holds for each row of a prediction batch outside the
# quadrature: `covariance_matrix`'s distance arrays and the products made
# of them, `[width, rows, m, d]` and `[width, rows, m, size]`, for every
# expert it computes at once -- the slots of `predict_by_expert`, every
# active expert otherwise. Nothing counted them, so a network of GP nodes
# reading the input took `prediction_batch_size` rows a batch whatever its
# experts. Measured on a stand-in for a GeoScape Run that ran out of a 16 GB
# GPU by expert (four GP nodes over 32 experts of 209-257 points in 3-D):
# 23-26 bytes an element by expert in 13 slots and with every expert, over
# about 1 GB held throughout; out of memory at 10000 rows by expert and
# 5000 with every expert (GeoScape's item 44, 2026-10-26). The constant
# keeps a margin, and the share is for every GP node together. The shared
# prior draw's `[rows, features]` arrays are counted at the same rate: on
# the Run that prompted item 45, by expert in 19 slots, a row held 11.5 MB
# where the covariances alone said 3.0, and 15.0 with the draw counted
_EXPERT_ELEMENT_BYTES = 32
_EXPERT_SHARE = 0.4


def _expert_budget():
    """The bytes a prediction batch's expert arrays may take, every GP node
    together: a share of the device's memory (16 GiB where it cannot be
    read)."""
    device = _device_bytes()
    return _EXPERT_SHARE * (device if device is not None else 2.0 ** 34)


# A prediction on a GPU measures what a batch holds rather than trusting
# the estimate (`_expert_budget`, the quadrature's): the estimate counts
# the GP nodes' covariances, chunks and, since 0.9.11, the realizations
# drawn at certain inputs (`_shared_prior_simulate`, a `[rows, size *
# (J + 1)]` array per expert and per draw), and nothing else a batch holds
# -- the operation nodes, a likelihood mixture's populations. Before the
# realizations were counted, on a GeoScape network (four GP
# nodes, `Multiply`, a `LikelihoodMixture`, 32 experts) a row held 15.5 MB
# where the estimate said 4.6, and a batch of 1477 rows ran a 16 GB GPU
# out of memory (GeoScape's item 45, 2026-10-26). The first batches take
# `1 / _PROBE_FRACTION` of the estimate -- it was a third of the truth
# there -- the second of them is measured, the first carrying the call's
# setup, and the rest take the rows that fit `_MEASURED_SHARE` of the
# device's limit beside what it holds -- never more than the estimate where
# a node sizes a chunk by the rows a call states, else up to the options'
# batch size (since 0.9.11; the estimate cannot see what XLA saves). Every
# call of more than one probe batch is measured, one the estimate takes
# whole included: a prediction by expert is a call per group, and on the
# next Run every group fitted the estimate and ran out as one batch
_PROBE_FRACTION = 4
_MEASURED_SHARE = 0.7


@_functools.lru_cache(maxsize=None)
def _device_limit():
    """The memory TensorFlow can use on the GPU, as it reports it, or None
    where no GPU is visible."""
    if not _gpu_visible():
        return None
    from tensorflow.python.client import device_lib
    limits = [d.memory_limit for d in device_lib.list_local_devices()
              if d.device_type == "GPU"]
    return float(limits[0]) if limits else None


def _quadrature_xla():
    """Whether a quadrature or pathwise chunk is compiled with XLA."""
    # On the CPU only. On the GPU an XLA-compiled chunk read a null pointer
    # inside the CUDA driver (libcuda, WSL, driver 610.88, TensorFlow 2.21)
    # on the 19th expert batch of a GeoScape network's `train_by_expert`
    # and took the process down, at the same instruction every time, where
    # the same chunk compiled for the CPU, or left to TensorFlow on the GPU,
    # trained on with the same bounds (2026-10-22); and on the GPU it bought
    # nothing, the uncompiled run reaching batch 16 as fast
    return _QUADRATURE_XLA and not _gpu_visible()


def _realization_xla():
    """Whether a chunk of realizations (`_chunked_map`: a reader's pathwise
    draw, a walk's realizations) is compiled with XLA: as a quadrature
    chunk on the CPU, and on a GPU too where no tape records it -- a
    prediction. The crash `_quadrature_xla` keeps XLA off a GPU for was in
    training. Read at trace time."""
    return _QUADRATURE_XLA and (not _gpu_visible()
                                or not _record.could_possibly_record())


@_contextlib.contextmanager
def quadrature_rule(memory=None, rows=None, precision=None):
    """The quadrature's memory budget, in bytes, the most rows a call
    carries, and the precision of its large arrays (`"float64"` or
    `"float32"`), while active (None keeps what is set)."""
    current = _current()
    with setting(_dataclasses.replace(
            current,
            memory=current.memory if memory is None else float(memory),
            rows=current.rows if rows is None else int(rows),
            precision=current.precision if precision is None
            else precision)):
        yield


@_dataclasses.dataclass(frozen=True)
class _Setting:
    """What a traced graph reads from this module when it is traced, as one
    value: what a model's options choose, and the switches a test or a
    benchmark flips. Every cache of traced functions keys on it, so a graph
    traced under one setting never answers under another. `rows` sizes the
    quadrature's chunks where a traced shape does not say; it steers the
    chunking only, and keys nothing."""
    qmc: bool
    expert_propagation: str
    joint: bool
    full_variance: bool
    memory: float
    precision: str
    second_moment: bool
    deep_moments: str
    pathwise: bool
    rule: str
    hermite_points: int
    quadrature_nodes: int
    xla: bool
    walk_share: float
    expert_weights: str
    expert_temperature: float
    expert_blend: str
    rows: int = _dataclasses.field(compare=False)


# what `GPOptions.deep_moments` takes
_DEEP_MOMENT_FORMS = ("quadrature", "hinge", "blur", "bound")
# what `GPOptions.expert_weights` and `expert_blend` take
_EXPERT_WEIGHT_RULES = ("variance", "coverage")
_EXPERT_BLENDS = ("moments", "balanced")


def _current():
    """The setting in force."""
    return _Setting(
        qmc=_QMC_SIMULATIONS, expert_propagation=_EXPERT_PROPAGATION,
        joint=_JOINT_PROPAGATION, full_variance=_FULL_VARIANCE,
        memory=_QUADRATURE_MEMORY,
        precision="float32" if _QUADRATURE_DTYPE == _tf.float32
        else "float64",
        second_moment=_UNCERTAIN_POINTS_SECOND_MOMENT,
        deep_moments=_DEEP_MOMENTS,
        pathwise=_PATHWISE_REALIZATIONS, rule=_QUADRATURE_RULE,
        hermite_points=_HERMITE_POINTS, quadrature_nodes=_QUADRATURE_NODES,
        xla=_QUADRATURE_XLA, walk_share=_WALK_SHARE,
        expert_weights=_EXPERT_WEIGHTS,
        expert_temperature=_EXPERT_TEMPERATURE, expert_blend=_EXPERT_BLEND,
        rows=_QUADRATURE_ROWS)


@_contextlib.contextmanager
def setting(value):
    """Puts the `_Setting` `value` in force while active."""
    global _QMC_SIMULATIONS, _EXPERT_PROPAGATION, _JOINT_PROPAGATION, \
        _FULL_VARIANCE, _QUADRATURE_MEMORY, _QUADRATURE_ROWS, \
        _QUADRATURE_DTYPE, _UNCERTAIN_POINTS_SECOND_MOMENT, _DEEP_MOMENTS, \
        _PATHWISE_REALIZATIONS, _QUADRATURE_RULE, _HERMITE_POINTS, \
        _QUADRATURE_NODES, _QUADRATURE_XLA, _WALK_SHARE, _EXPERT_WEIGHTS,         _EXPERT_TEMPERATURE, _EXPERT_BLEND
    if value.precision not in ("float64", "float32"):
        raise ValueError("the quadrature's precision is 'float64' or "
                         "'float32', got %r" % (value.precision,))
    if value.expert_weights not in _EXPERT_WEIGHT_RULES:
        raise ValueError("the expert weights are one of %s, got %r"
                         % (", ".join(map(repr, _EXPERT_WEIGHT_RULES)),
                            value.expert_weights))
    if value.expert_blend not in _EXPERT_BLENDS:
        raise ValueError("the expert blend is one of %s, got %r"
                         % (", ".join(map(repr, _EXPERT_BLENDS)),
                            value.expert_blend))
    if not value.expert_temperature > 0:
        raise ValueError("the expert temperature is positive, got %r"
                         % (value.expert_temperature,))
    if value.deep_moments not in _DEEP_MOMENT_FORMS:
        raise ValueError("the deep moments are one of %s, got %r"
                         % (", ".join(map(repr, _DEEP_MOMENT_FORMS)),
                            value.deep_moments))
    previous = (_QMC_SIMULATIONS, _EXPERT_PROPAGATION, _JOINT_PROPAGATION,
                _FULL_VARIANCE, _QUADRATURE_MEMORY, _QUADRATURE_ROWS,
                _QUADRATURE_DTYPE, _UNCERTAIN_POINTS_SECOND_MOMENT,
                _DEEP_MOMENTS, _PATHWISE_REALIZATIONS, _QUADRATURE_RULE,
                _HERMITE_POINTS, _QUADRATURE_NODES, _QUADRATURE_XLA,
                _WALK_SHARE, _EXPERT_WEIGHTS, _EXPERT_TEMPERATURE,
                _EXPERT_BLEND)
    _QMC_SIMULATIONS = bool(value.qmc)
    _EXPERT_PROPAGATION = value.expert_propagation
    _JOINT_PROPAGATION = bool(value.joint)
    _FULL_VARIANCE = bool(value.full_variance)
    _QUADRATURE_MEMORY = float(value.memory)
    _QUADRATURE_ROWS = int(value.rows)
    _QUADRATURE_DTYPE = _tf.float32 if value.precision == "float32" \
        else _tf.float64
    _UNCERTAIN_POINTS_SECOND_MOMENT = value.second_moment
    _DEEP_MOMENTS = value.deep_moments
    _PATHWISE_REALIZATIONS = value.pathwise
    _QUADRATURE_RULE = value.rule
    _HERMITE_POINTS = value.hermite_points
    _QUADRATURE_NODES = value.quadrature_nodes
    _QUADRATURE_XLA = value.xla
    _WALK_SHARE = float(value.walk_share)
    _EXPERT_WEIGHTS = value.expert_weights
    _EXPERT_TEMPERATURE = float(value.expert_temperature)
    _EXPERT_BLEND = value.expert_blend
    # TensorFloat-32 off while a model runs, the caller's choice restored
    # after: a float32 product taken in TF32 keeps 10 bits of mantissa, and
    # XLA's GPU autotuner picks a TF32 algorithm or not by timing, so a
    # GeoScape walk network's predictions at the float32 quadrature moved by
    # 2.5e-3 from one process to the next, and as far from the float64
    # answer; with it off, 1e-9 and 3e-6, at the same speed (2026-12-03)
    tf32 = _tf.config.experimental.tensor_float_32_execution_enabled()
    _tf.config.experimental.enable_tensor_float_32_execution(False)
    try:
        yield
    finally:
        _tf.config.experimental.enable_tensor_float_32_execution(tf32)
        (_QMC_SIMULATIONS, _EXPERT_PROPAGATION, _JOINT_PROPAGATION,
         _FULL_VARIANCE, _QUADRATURE_MEMORY, _QUADRATURE_ROWS,
         _QUADRATURE_DTYPE, _UNCERTAIN_POINTS_SECOND_MOMENT, _DEEP_MOMENTS,
         _PATHWISE_REALIZATIONS, _QUADRATURE_RULE, _HERMITE_POINTS,
         _QUADRATURE_NODES, _QUADRATURE_XLA, _WALK_SHARE, _EXPERT_WEIGHTS,
         _EXPERT_TEMPERATURE, _EXPERT_BLEND) = previous


def _node_bytes(kernel):
    """The bytes an element of a quadrature node's `[..., n, m, d]` arrays
    holds, both passes: half under float32, which the rational quadratic
    does not take."""
    single = _QUADRATURE_DTYPE == _tf.float32 \
        and type(kernel) is not _kr.RationalQuadratic
    return _NODE_BYTES * (0.5 if single else 1.0)


def _lowered(*tensors):
    """`tensors` in the quadrature's precision (`_QUADRATURE_DTYPE`)."""
    return [_tf.cast(t, _QUADRATURE_DTYPE) for t in tensors]


def _static(value, fallback):
    """A traced dimension where the shape says it, `fallback` where not."""
    return int(value) if value is not None else int(fallback)


def _chunk_of(units, unit_bytes, override=None):
    """How many of `units` (nodes, realizations) a chunk takes: all of them
    where their `unit_bytes` fit the budget -- one chunk, differentiated
    plainly -- else the largest divisor of `units` the budget holds, and
    never fewer than the four a chunk took before the budget. `override` (a class's `_NODES_PER_CHUNK`, set by a benchmark)
    takes the largest divisor at most that."""
    units = int(units)
    if override is not None:
        cap = min(int(override), units)
    elif units * unit_bytes <= _QUADRATURE_MEMORY:
        return units
    else:
        # the loop holds about what the plain path holds a node (47 bytes
        # an element against 43, measured): no allowance for its backward
        cap = max(min(_FEWEST_PER_CHUNK, units),
                  min(units, int(_QUADRATURE_MEMORY // unit_bytes)))
    return max(c for c in range(1, cap + 1) if units % c == 0)


@_contextlib.contextmanager
def smooth_draws():
    """Draw realizations without the nodes' own residuals in this block."""
    global _SMOOTH_DRAWS
    previous = _SMOOTH_DRAWS
    _SMOOTH_DRAWS = True
    try:
        yield
    finally:
        _SMOOTH_DRAWS = previous


@_contextlib.contextmanager
def marginal_draws():
    """Draw pathwise realizations from each location's marginal in this
    block (see `_MARGINAL_DRAWS`)."""
    global _MARGINAL_DRAWS
    previous = _MARGINAL_DRAWS
    _MARGINAL_DRAWS = True
    try:
        yield
    finally:
        _MARGINAL_DRAWS = previous


@_contextlib.contextmanager
def once_per_pass():
    """Refresh each node, and propagate it from given inputs, once in this
    block (nested blocks share the outer one)."""
    global _ONCE
    previous = _ONCE
    if previous is None:
        _ONCE = {}
    try:
        yield
    finally:
        _ONCE = previous


def _key_part(value):
    """An argument as part of a call's key: tensors and arrays by identity
    (the call's arguments are kept with its result, so no other object can
    take their identity during the pass), anything else by value."""
    if _tf.is_tensor(value) or isinstance(value, _np.ndarray):
        return ("id", id(value))
    if isinstance(value, _inputs._Inputs):
        # bundled twice (once by each leaf's `predict`), the same tensors
        # are one input
        return ("inputs",) + value.key()
    try:
        hash(value)
    except TypeError:
        return ("id", id(value))
    return value


def _once(method):
    """`method` run once per node and arguments inside `once_per_pass`."""
    @_functools.wraps(method)
    def wrapped(self, *args, **kwargs):
        if _ONCE is None:
            return method(self, *args, **kwargs)
        key = (id(self), method) + tuple(_key_part(a) for a in args)             + tuple(sorted((k, _key_part(v)) for k, v in kwargs.items()))
        if key not in _ONCE:
            _ONCE[key] = (method(self, *args, **kwargs), args, kwargs)
        return _ONCE[key][0]
    return wrapped


def _bundled(method):
    """`propagate` taking an `_Inputs`, or the locations and their
    uncertainty, bundled on the way in: the one place the old two-argument
    call is still taken."""
    @_functools.wraps(method)
    def wrapped(self, inputs, x_var=None):
        return method(self, _inputs.as_inputs(inputs, x_var))
    return wrapped


class NodeIncompatibilityError(Exception):
    """Exception raised for incompatibilities between a node and its parents/children."""
    pass


class BrokenPropagationError(NodeIncompatibilityError):
    """Exception raised when inducing points can't be propagated through nodes."""
    pass


class SizeIncompatibilityError(NodeIncompatibilityError):
    """Exception raised for incompatibilities in the number of latent variables in nodes."""
    pass


class _LatentVariable(_gpr.Parametric):
    def __init_subclass__(cls, **kwargs):
        # each class's own `refresh` and `propagate`, run once a pass
        # (`once_per_pass`); a `super()` call reaches the parent class's,
        # which is a different method and runs
        super().__init_subclass__(**kwargs)
        for name in ("refresh", "propagate"):
            if name in cls.__dict__:
                setattr(cls, name, _once(cls.__dict__[name]))
        if "propagate" in cls.__dict__:
            cls.propagate = _bundled(cls.__dict__["propagate"])

    def __init__(self):
        super().__init__()
        self._size = 0

        # These attributes must be defined by subclasses. The `root` is a reference to the object's root
        # traced along the tree. Nodes whose parents have different inducing point sets do not have a
        # traceable root.
        self.children = []
        self.root = None
        self.propagates_inducing_points = None

        # Filled in by `_set_name`, once the node is wired to its neighbors.
        self.name = None

        # The traced refresh built by `refresh_cached`, kept so that repeated
        # predictions reuse it instead of tracing again. Holds (jitter, fn).
        self._refresh_graph = None

        # These are TensorFlow attributes, defined at graph execution time
        self.inducing_points = None
        self.inducing_points_variance = None
        # under the expected kernel, the covariance between the outputs at
        # an expert's inducing points, `[m, m, size]` per expert (a tuple
        # like the points), or None where the outputs there are certain
        self.inducing_points_covariance = None

        # Non-trainable Variables holding a snapshot of the prediction state, so
        # a cached (tf.function) prediction graph reads current values instead of
        # baking them in at tracing time. Keyed by name, created on first use.
        self._state_vars = {}

        # The sweep state: `propagate` stamps, `simulate` draws, `predict`
        # pairs them. These are per-batch tensors alive only within one
        # traced call -- underscore-named on purpose, so `_graph_state`
        # never snapshots them across traces. Internal moment queries at
        # other locations (`interpolate`, a refresh) must never stamp.
        self._sim_state = None
        self._explained_var = None
        # the latent variance the realizations leave out where a GP node's
        # input is uncertain, `[size, n]`, carried up by the nodes acting
        # linearly and dropped by the others; None elsewhere
        self._input_jitter = None
        # the variance of the node's own residual in its realizations,
        # `[size, n]`, carried up as the jitter is: what the prediction
        # integrates analytically from realizations drawn without it
        # (`smooth_draws`); None where there is none
        self._own_noise = None
        # the variance the node's realizations leave out, `[size, n]`, read
        # by a GP node drawing its realizations through this node's (the
        # pathwise realizations); None where they leave out nothing, or
        # where the node does not say
        self._realization_gap = None

    # Whether the node's output is Gaussian: True, False, or "parents",
    # Gaussian exactly when every parent is. The training quadrature reads
    # a leaf's mean and variance as a Gaussian's, so a model trains the
    # likelihood of a leaf that is not on its realizations instead.
    _GAUSSIAN = "parents"

    # Whether `simulate` hands parent i the seed `[seed[0] + i, seed[1]]`
    # rather than its own. `VGPNetwork.predict_node` replays the shifts
    # along the path from a leaf, so that a node's realization s is the
    # one the leaf's realization s was built from.
    _SHIFTS_PARENT_SEEDS = False

    @property
    def gaussian(self):
        """Whether the node's output is a Gaussian random variable."""
        if self._GAUSSIAN != "parents":
            return self._GAUSSIAN
        parents = getattr(self, "parents", None)
        if parents is None:
            parents = [self.parent]
        return all(p.gaussian for p in parents)

    def _summary_line(self):
        name = self.name or self.__class__.__name__
        if not name.startswith(self.__class__.__name__):
            # a name of the user's choosing says nothing about the node's type
            name = "%s '%s'" % (self.__class__.__name__, name)
        return "%s (size %d)" % (name, self.size)

    def __repr__(self):
        return _gpr.describe(self, size=self.size)

    def _connected_nodes(self):
        """
        Every other node reachable from this one, in either direction.

        Walking upwards alone is not enough to name a node: a new node's
        siblings are not among its ancestors. They are reachable through the
        `children` list every node keeps of the nodes built on top of it, which
        is what this follows in the other direction.
        """
        found, stack = {}, [self]
        while len(stack) > 0:
            node = stack.pop()
            if id(node) in found:
                continue
            found[id(node)] = node
            stack.extend(node.children)
            stack.extend(node.get_unique_parents())
        return [node for node in found.values() if node is not self]

    def _set_name(self, name):
        """
        Names the node. Called once its parents and children are wired.

        A node left unnamed takes the first `Class_k` that no node it is
        connected to is using, so the branches of a network can be told apart
        without the user naming anything. Two subnetworks built separately and
        joined only later are the exception — while they are being numbered
        they cannot see each other, so they may repeat a name, which `get_node`
        reports if it is ever asked for one.
        """
        # a model renumbers a generated name another of its trees repeats
        self._generated_name = name is None
        if name is None:
            taken = {node.name for node in self._connected_nodes()}
            index = 1
            while "%s_%d" % (self.__class__.__name__, index) in taken:
                index += 1
            name = "%s_%d" % (self.__class__.__name__, index)
        self.name = name

    def to_dot(self, legend=True, rankdir="BT"):
        """
        Writes this node and everything feeding it as a Graphviz diagram.

        See `geoml.viz.graphviz.to_dot`, which draws a whole model when given one.
        """
        # imported here because that module reads this one
        import geoml.viz.graphviz as _gv
        return _gv.to_dot(self, legend=legend, rankdir=rankdir)

    def get_node(self, name):
        """
        Finds a node by name, among this node and everything feeding it.

        Parameters
        ----------
        name : str
            The node's name, as it appears in `str(network)`.

        Returns
        -------
        node
            The node with that name.
        """
        nodes = [self] + self.get_unique_parents()
        found = [node for node in nodes if node.name == name]

        if len(found) > 1:
            raise KeyError(
                "%d nodes are named %r; name them explicitly to tell them "
                "apart" % (len(found), name))
        if len(found) == 0:
            raise KeyError(
                "no node named %r; found %s"
                % (name, ", ".join(sorted(node.name for node in nodes))))
        return found[0]

    @property
    def size(self):
        return self._size

    # @property
    # def is_deterministic(self):
    #     return self._is_deterministic

    def set_parameter_limits(self, data):
        pass

    def refresh(self, jitter=1e-6):
        """
        Updates the model's internal state.

        If called within TensorFlow's eager mode, will allow inspection of the internal tensors.

        Parameters
        ----------
        jitter : float
            Small value added to the covariance matrices for numerical stability.
        """
        pass

    def _state_var(self, name, value):
        """
        Store `value` in a non-trainable tf.Variable and return it.

        The Variable is created on first use (the shape is unknown when the node
        is built) and reassigned afterwards. A cached prediction graph that reads
        the returned Variable sees the value written by the latest call, so the
        posterior can be refreshed once per prediction rather than per batch.

        The Variable takes the shape of the first value it receives. It must not
        be left shapeless: a graph reading a shapeless Variable gets a tensor of
        unknown rank, which spreads through the whole prediction and breaks any
        operation that needs a static rank (`tf.nn.softmax` on a given axis, for
        one). These values are sized by the network's structure -- the number of
        inducing points and the node's size -- so they do not change from one
        prediction to the next.
        """
        var = self._state_vars.get(name)
        if var is None:
            var = _tf.Variable(value, dtype=_tf.float64, trainable=False)
            self._state_vars[name] = var
        else:
            var.assign(value)
        return var

    def _cache_tuple(self, name, values):
        # by position, or, where the node holds a subset's active experts
        # only, by expert: each Variable keeps the one shape its expert
        # gives it
        root = getattr(self, "root", None)
        subset = _subset_of(root)
        ids = range(len(values)) if subset is None \
            or len(values) == root.n_experts else subset
        return tuple(self._state_var(name + "_" + str(i), v)
                     for i, v in zip(ids, values))

    def _cache_slot_state(self):
        """Under slots, snapshots the `slots_*` state and the inducing points
        handed on (one tensor flattened over the slots), named by the number
        of slots: their shapes are fixed by that number, so one prediction
        trace reads them whichever experts fill the slots."""
        prefix = "slots%d_" % _slots_of(self.root).size
        for name, value in list(vars(self).items()):
            if name.startswith("slots_") and isinstance(value, _tf.Tensor) \
                    and name not in self._TRAINING_STATE:
                setattr(self, name, self._state_var(prefix + name, value))
        for name in ("inducing_points", "inducing_points_variance",
                     "inducing_points_covariance"):
            value = getattr(self, name, None)
            if isinstance(value, tuple) and len(value) == 1 \
                    and isinstance(value[0], _tf.Tensor):
                setattr(self, name,
                        (self._state_var(prefix + name, value[0]),))

    # the state a refresh leaves that only training reads (the KL
    # divergence's), which a prediction does not snapshot
    _TRAINING_STATE = frozenset()

    def cache_prediction_state(self):
        """
        Snapshot the propagated state into Variables (see `_state_var`).

        Called once per prediction (after `refresh`) for every node in the
        network. Subclasses holding additional prediction state extend this.
        """
        if _slots_of(getattr(self, "root", None)) is not None:
            self._cache_slot_state()
            return
        if self.inducing_points is not None:
            self.inducing_points = self._cache_tuple(
                "inducing_points", self.inducing_points)
        if self.inducing_points_variance is not None:
            self.inducing_points_variance = self._cache_tuple(
                "inducing_points_variance", self.inducing_points_variance)
        if self.inducing_points_covariance is not None:
            self.inducing_points_covariance = self._cache_tuple(
                "inducing_points_covariance", self.inducing_points_covariance)

    def get_unique_parents(self):
        raise NotImplementedError

    def predict(self, x, x_var=None, n_sim=1, seed=(0, 0), support=None):
        """
        Prediction on this node's latent variables.

        The one composer of the node protocol: `propagate` carries the
        moments (and stamps whatever its node's `simulate` will need),
        `simulate` draws from that state, and this method pairs them.

        Parameters
        ----------
        x : Tensor
            The locations, `[n, d]` (or an `_Inputs` carrying everything).
        x_var : Tensor
            Their location uncertainty, a variance per coordinate.
        n_sim : int
            Number of simulations to draw. At least 1.
        seed : tuple
            A set of two seeds for the random number generator.
        support : _Support
            The locations' supports, or None for points.

        Returns
        -------
        mu
            Mean of the output.
        var
            Variance of the output.
        sims
            A set of simulations generated from the predictive distribution.
        explained_var
            Amount of variance "explained away" by conditioning on the inducing points.
        """
        if n_sim < 1:
            raise ValueError(
                "n_sim must be at least 1: the moments alone come from "
                "propagate(), and simulations are what predict adds to them")
        mu, var = self.propagate(_inputs.as_inputs(x, x_var, support))
        sims = self.simulate(n_sim, seed)
        mu = _tf.transpose(mu)[:, :, None]
        var = _tf.transpose(var)
        return _Predicted(mu, var, sims, self._explained_var,
                          self._input_jitter)

    def predict_directions(self, x, dir_x, step=1e-3):
        raise NotImplementedError

    def kl_divergence(self):
        raise NotImplementedError

    def propagate(self, inputs):
        """
        Propagates mean and variance to the next node.

        Also stamps the node's sweep state: `_explained_var` always, and
        `_sim_state` wherever the node's own `simulate` draws rather than
        transforms -- simulations originate at GP nodes and are carried
        pathwise by the operation nodes above them, so an operation node's
        `simulate` calls its parents' instead of reading a stash.

        Parameters
        ----------
        inputs : _Inputs
            What the root reads: the locations, their location uncertainty
            and their supports. Locations alone (and their uncertainty
            beside them) are bundled on the way in. Only the input nodes and
            the GP nodes open it; every other node passes it on.

        Returns
        -------
        _Moments
            The mean and the variance of the output, `[n, size]` each, which
            unpack as a pair; and, under the expected kernel and where a GP
            node reads the output, each expert's chain in `experts`: the
            output's moments as that expert alone gives them, and its
            covariance with the expert's inducing points.
        """
        raise NotImplementedError

    def simulate(self, n_sim, seed=(0, 0)):
        """
        Draws from the state the same sweep's `propagate` stamped.

        Parameters
        ----------
        n_sim : int
            Number of simulations to draw.
        seed : tuple
            A set of two seeds for the random number generator.

        Returns
        -------
        sims
            Simulations of shape `[size, n_data, n_sim]`.
        """
        raise NotImplementedError

    def _swept(self):
        """The stamped sim state, refusing to draw from a sweep that never
        ran. A stale stash from another trace fails on its own -- TensorFlow
        refuses tensors across graphs -- so the guard's job is the None."""
        if self._sim_state is None:
            raise RuntimeError(
                "%s.simulate() before propagate(): predict() pairs them -- "
                "simulate draws from the state the same sweep's propagate "
                "wrote" % self.name)
        return self._sim_state

    @staticmethod
    def add_offset(x):
        ones = _tf.ones([_tf.shape(x)[0], 1], _tf.float64)
        return _tf.concat([ones, x], axis=1)

    @staticmethod
    def add_offset_grad(x):
        zeros = _tf.zeros([_tf.shape(x)[0], 1], _tf.float64)
        return _tf.concat([zeros, x], axis=1)


class _RootLatentVariable(_LatentVariable):
    """
    Root latent variable.

    A root latent variable node processes an input, passing it along to other nodes as a Gaussian random variable.
    """
    _GAUSSIAN = True

    def __init__(self, name=None):
        super().__init__()
        self.root = self
        self.propagates_inducing_points = True
        self._n_experts = None
        self._set_name(name)

    def get_unique_parents(self):
        return []

    def get_root_inducing_points(self):
        return NotImplementedError

    @property
    def n_experts(self):
        return self._n_experts


class _FunctionalLatentVariable(_LatentVariable):
    """
    Functional latent variable.

    A functional latent variable node applies a function to its input, returning a new random variable
    that may or not be Gaussian.

    """
    def __init__(self, parent, name=None):
        """
        Initializer for _FunctionalLatentVariable.

        Parameters
        ----------
        parent
            Parent node.
        name : str
            A name for this node.
        """
        super().__init__()
        self.parent = self._register(parent)
        parent.children.append(self)
        self.root = parent.root
        self.propagates_inducing_points = self.parent.propagates_inducing_points
        self._set_name(name)

    def get_unique_parents(self):
        return [self.parent] + self.parent.get_unique_parents()

    def set_parameter_limits(self, data):
        self.parent.set_parameter_limits(data)

    def refresh(self, jitter=1e-6):
        self.parent.refresh(jitter)


class _Operation(_LatentVariable):
    """
    Operation node.

    An operation node combines multiple latent variables in some form (sum, linear combination, concatenation, etc.).

    """
    def __init__(self, *latent_variables, name=None):
        super().__init__()
        if len(latent_variables) == 0:
            raise ValueError("%s needs at least one parent"
                             % type(self).__name__)
        self.parents = list(latent_variables)

        self.same_root = all(node.root is latent_variables[0].root for node in latent_variables)
        if self.same_root:
            self.root = latent_variables[0].root

        for node in latent_variables:
            self._register(node)
            node.children.append(self)

        self._set_name(name)

    def get_unique_parents(self):
        all_parents = self.parents.copy()
        for p in self.parents:
            all_parents.extend(p.get_unique_parents())
        # by identity, each kept where it was first met: a set of nodes
        # iterates by memory address, so the tree came out in a different
        # order in every process -- and that order is what the KL is summed
        # in (`VGPNetwork._nodes`)
        unique, seen = [], set()
        for node in all_parents:
            if id(node) not in seen:
                seen.add(id(node))
                unique.append(node)
        return unique

    def _common_size(self):
        """The parents' size, which the combining nodes require to be shared."""
        sizes = [p.size for p in self.parents]
        if not all(s == sizes[0] for s in sizes):
            raise SizeIncompatibilityError(
                "%s: all parents must have the same size. Found %s."
                % (self.name, ", ".join("%s (size %d)" % (p.name, p.size)
                                        for p in self.parents)))
        return sizes[0]

    def set_parameter_limits(self, data):
        for p in self.parents:
            p.set_parameter_limits(data)


class _GPNode(_FunctionalLatentVariable):
    _GAUSSIAN = True

    # set by `BasicGP`, from which every GP node descends
    kernel: "_kr._Kernel"

    # Whether the node reads its parent's chain under the expected kernel.
    # `UncertainInputGP` integrates over its input's marginal itself.
    _READS_CHAIN = True

    def __init__(self, parent, name=None):
        super().__init__(parent, name=name)
        if not self.propagates_inducing_points:
            # the parent took this node as a child on the way up; a node
            # that never got built must not stay among its children
            parent.children.remove(self)
            raise BrokenPropagationError(
                '%s: GP nodes require their parent to propagate inducing '
                'points, and %s does not.' % (self.name, parent.name))

    def _moments(self, x, x_var=None):
        """The conditional moments at already-propagated locations.

        Returns the per-expert internals (`cov_cross`, `mu`, the expert
        `weights`) alongside the weighted moments: the simulation draws
        combine the internals, not the weighted outputs, which is why
        `propagate` stamps them rather than its return values.
        """
        raise NotImplementedError

    def propagate(self, inputs):
        with _tf.name_scope("gp_prediction"):
            coords = inputs.x
            parent = self.parent.propagate(inputs)
            if inputs.support is not None:
                return self._supported(inputs.support, parent, coords)
            self._support_state = None
            return self._stamp_points(parent, coords)

    def _stamp_points(self, parent, coords):
        """The moments at plain points, the parent's output there, with
        the state their realizations are drawn from stamped on the node:
        `propagate` at points, and the points of a support where its
        realizations are drawn as at points (`_support_simulate`)."""
        with _tf.name_scope("gp_points"):
            x, x_var = parent
            jitter = None
            if not self._READS_CHAIN:
                cov_cross, mu, weights, w_mu, w_var, w_exp_var = \
                    self._moments(x, x_var)
                experts = None
            else:
                # the parent's chain, where it carries any uncertainty;
                # otherwise the plain kernel, as before the expected kernel
                chain = _chain_of(parent) if _JOINT_PROPAGATION else None
                if chain is not None and _certain(chain):
                    chain = None
                cov_cross, mu, var, explained, second = \
                    self._expert_moments(x, x_var, chain, with_second=True)
                weights, w_mu, w_var, w_exp_var = self._blend(
                    mu, var, explained,
                    None if second is None else second.left, coords)
                experts = self._chain(cov_cross, mu, var) \
                    if _wants_joint(self) else None
                if second is not None:
                    # blended as the variances are; nothing reads it in
                    # training, so the graph there prunes it
                    jitter = _tf.reduce_sum(
                        (_tf.stack(second.jitter, axis=0)
                         if isinstance(second.jitter, list)
                         else second.jitter) * _variance_weights(weights),
                        axis=0)
            self._sim_state = (cov_cross, mu, weights)
            self._explained_var = w_exp_var
            self._input_jitter = jitter
            self._path_state = None
            self._realization_gap = None
            self._own_noise = None
            self._residual_state = None
            # what a draw from each location's marginal needs (training's
            # draws, `marginal_draws`)
            self._moment_state = (coords, w_mu, w_var)
            if self._READS_CHAIN and second is not None \
                    and _pathwise():
                # the realizations are drawn through the parent's and carry
                # the whole variance: no gap, and no jitter left to add
                self._path_state = (coords, chain, weights, w_mu, w_var,
                                    x, x_var, second.left)
                self._input_jitter = None
                # the variance of the residual the realizations draw, for
                # the prediction to integrate (`smooth_draws`)
                own = second.own
                if isinstance(own, list):
                    own = None if any(o is None for o in own) \
                        else _tf.stack(own, axis=0)
                self._own_noise = None if own is None \
                    else _tf.reduce_sum(own * _variance_weights(weights),
                                        axis=0)
            elif self._READS_CHAIN and chain is None:
                gap = self._certain_gap(cov_cross, var, weights)
                if _pathwise() and self._feature_kernel():
                    # the realizations carry what the inducing points leave
                    # out as a random-feature residual: smooth, the kernel's
                    # correlation, its variance exact at every point
                    self._residual_state = x
                    self._own_noise = gap
                else:
                    self._realization_gap = gap
            return _Moments(_tf.transpose(w_mu[:, :, 0]),
                            _tf.transpose(w_var), experts)

    def _certain_gap(self, cov_cross, var, weights):
        """The variance the realizations leave out at a certain input,
        blended as the variances are: each expert's variance less the
        variance its draws `k R eta` carry, `1 - k K^-1 kᵀ`."""
        return None

    def _feature_kernel(self):
        """Whether the node draws its residual by random features."""
        return False

    def _supported(self, support, parent, coords):
        """The moments at a support's points, the kernel averaged over
        them (`BasicGP`); nodes that cannot refuse."""
        raise NotImplementedError(
            "%s (%s) does not take a support" % (self.name,
                                                 type(self).__name__))

    def simulate(self, n_sim, seed=(0, 0)):
        if getattr(self, "_support_state", None) is not None:
            return self._support_simulate(n_sim, seed)
        return self._row_draws(n_sim, seed)

    def _support_simulate(self, n_sim, seed):
        """Realizations at every support point: the support's average
        drawn as a row is (`_row_draws`), then the points inside it given
        that average (`docs/support.md`, D2) --
        `z_p = mu_p + r_p (U - mu_S) + V_p`, `V` a draw at the points from
        the covariance the inducing points leave there (`_supported`'s
        `C`), less what it says of their average (Matheron's rule). Each row's
        normals are keyed by its location, so a support's realizations do
        not depend on its batch. `[size, n * m, n_sim]`."""
        if not _MARGINAL_DRAWS and _pathwise():
            drawn = self._support_point_draws(n_sim, seed)
            if drawn is not None:
                return drawn
        mu_pt, mu_s, gap, r, chol, w, coords = self._support_state
        # r [size, n, m], chol [size, n, m, m]: the posterior among the
        # support's points, per output
        size = self.size
        n, m = _tf.shape(w)[0], _tf.shape(w)[1]
        with _tf.name_scope("gp_support_simulation"):
            u = self._row_draws(n_sim, seed)                   # [size, n, S]
            if not _MARGINAL_DRAWS:
                # what the row's realizations leave out of its variance,
                # added as noise of its own (marginal draws carry it all)
                noise = _tf.reshape(_location_normals(
                    coords, size * n_sim, seed, "%s/support-gap" % self.name),
                    [-1, size, n_sim])
                u = u + _tf.sqrt(_tf.maximum(gap, 0.0))[:, :, None] \
                    * _tf.transpose(noise, [1, 0, 2])
            eps = _tf.reshape(_location_normals(
                coords, size * m * n_sim, seed, "%s/support" % self.name),
                [-1, size, m, n_sim])                          # [n, s, m, S]
            f = _tf.einsum("snpq,nsqk->nspk", chol, eps)
            f_s = _tf.einsum("nm,nsmk->nsk", w, f)
            v = f - _tf.transpose(r, [1, 0, 2])[:, :, :, None] \
                * f_s[:, :, None, :]
            z = mu_pt[:, :, :, None] \
                + r[:, :, :, None] * (u - mu_s[:, :, None])[:, :, None, :] \
                + _tf.transpose(v, [1, 0, 2, 3])
            return _tf.reshape(z, [size, n * m, n_sim])

    # what `_stamp_points` sets on the node, put back after a support's
    # points are drawn through it
    _STAMPED = ("_sim_state", "_explained_var", "_input_jitter",
                "_path_state", "_realization_gap", "_own_noise",
                "_residual_state", "_moment_state")

    def _support_point_draws(self, n_sim, seed):
        """A prediction's realizations at a support's points, drawn as at
        plain points -- through the parent's realizations, or with the
        random-feature residual -- so that what the inducing points leave
        unexplained keeps the kernel's correlation between supports: drawn
        a support at a time, keyed by its location, neighbouring blocks
        came out independent in that part (Assen 0.17, Run 8). None where
        points draw that part as noise of their own; the support's draw
        then stands. The node's state is the support's again afterwards.
        `[size, n * m, n_sim]`."""
        parent, points = self._support_points
        kept = {name: getattr(self, name, None) for name in self._STAMPED}
        try:
            self._stamp_points(parent, points)
            if self._path_state is None and self._residual_state is None:
                return None
            # the realizations carry the residual: nothing is left for the
            # prediction to integrate beside them, as on any support
            self._own_noise = None
            return self._row_draws(n_sim, seed)
        finally:
            for name, value in kept.items():
                setattr(self, name, value)

    def _row_draws(self, n_sim, seed=(0, 0)):
        state = getattr(self, "_moment_state", None)
        if _MARGINAL_DRAWS and state is not None:
            # a bound summed over rows reads each row alone: its marginal
            coords, w_mu, w_var = state
            normals = _tf.transpose(_tf.reshape(_location_normals(
                coords, self.size * n_sim, seed, "%s/marginal" % self.name),
                [-1, self.size, n_sim]), [1, 0, 2])
            return w_mu + _tf.sqrt(_tf.maximum(w_var, 0.0))[:, :, None] \
                * normals
        if getattr(self, "_path_state", None) is not None:
            return self._pathwise_simulate(n_sim, seed)
        if getattr(self, "_residual_state", None) is not None:
            return self._shared_prior_simulate(n_sim, seed)
        if _slots_of(self.root) is not None:
            sims = self._slot_simulate(n_sim, seed)
        else:
            cov_cross, mu, weights = self._swept()
            with _tf.name_scope("gp_simulation"):
                rnd = [
                    _simulation_normals([self.size, self.root.n_ip[i],
                                         n_sim], seed,
                                        key=_expert_key(self.name, i))
                    for i in _active_experts(self.root)
                ]
                if not _FULL_VARIANCE:
                    # 0.9.3's blend, the experts sharing their normals
                    return _tf.reduce_sum(_tf.stack([
                        _tf.einsum("ab,sbc->sac", a, _tf.matmul(b, c)) + d
                        for a, b, c, d in zip(cov_cross, self.chol_r, rnd,
                                              mu)], axis=0)
                        * weights[:, :, :, None], axis=0)
                draws = _tf.stack([
                    _tf.einsum("ab,sbc->sac", a, _tf.matmul(b, c))
                    for a, b, c in zip(cov_cross, self.chol_r, rnd)], 0)
                held = _tf.stack([_held(a, b) for a, b
                                  in zip(cov_cross, self.chol_r)], 0)
                scale = _blend_scale(
                    _tf.reduce_sum(_variance_weights(weights) * held, 0),
                    _tf.reduce_sum(weights ** 2 * held, 0))
                sims = _tf.reduce_sum(
                    _tf.stack(mu, axis=0) * weights[:, :, :, None], axis=0) \
                    + scale[:, :, None] * _tf.reduce_sum(
                        draws * weights[:, :, :, None], axis=0)
        return sims

    def interpolate(self, x, x_var=None):
        """Stash-free moments at arbitrary already-propagated locations.

        The door for internal queries -- `GPWalk`'s stepping asks the field
        at the walked coordinates -- which must never stamp the sweep state
        a shared node's `simulate` will read.
        """
        _, _, _, w_mu, w_var, _ = self._moments(x, x_var)
        return w_mu, w_var

    @staticmethod
    def get_expert_weights(variances):
        # variances is [n_experts, ...]
        weights = _raw_variance_weights(variances)
        weights = weights / _tf.reduce_sum(weights, axis=0, keepdims=True)

        return weights

    def _weights_at(self, coords, ids, mask, like):
        """The fixed weights of the experts `ids` at `coords`, broadcast to
        the shape of `like`, `[experts, size, n]`."""
        if coords is None and like.shape[0] == 1:
            # one expert takes the whole weight wherever it is
            return _tf.ones_like(like)
        if coords is None:
            raise ValueError(
                "%s: fixed expert weights are read at the locations' own "
                "coordinates, and this call has none" % self.name)
        weights = _fixed_weights(self.root, coords, ids, mask)
        return _tf.broadcast_to(weights[:, None, :], _tf.shape(like))


class BasicInput(_RootLatentVariable):
    """
    Basic input node.

    Converts a deterministic input (usually spatial coordinates) into Gaussian latent variables with zero variance,
    after applying a transform for normalization. Also defines the inducing points that will be propagated to other
    nodes.

    """
    def __init__(self, inducing_points, transform=None,
                 fix_transform=False,
                 center=False, name=None):
        """
        Initializer for BasicInput.

        Parameters
        ----------
        inducing_points
            A `PointData` object, or a list of these objects.
        transform
            An object from the `transform` module for normalization; the
            identity if left out.
        fix_transform : bool
            Whether to fix the transform parameters to prevent them from changing during training.
        center : bool
            Whether to center the data, based on the inducing points' bounding box.
        name : str
            A name for this node, shown in the printed network and accepted by
            `get_node`. Numbered automatically if omitted.
        """
        super().__init__(name=name)
        if transform is None:
            transform = _tr.Identity()

        if not isinstance(inducing_points, (list, tuple)):
            inducing_points = (inducing_points, )
        self._n_experts = len(inducing_points)

        test_point = _np.ones([1, inducing_points[0].n_dim], dtype=_np.float64)
        test_point = transform(test_point)
        self._size = test_point.shape[1]

        all_coords = _np.concatenate([ip.coordinates for ip in inducing_points])

        self.bounding_box = _data.BoundingBox.from_array(_data.bounding_box(all_coords)[0])

        self.transform = self._register(transform)
        if fix_transform:
            for p in self.transform.all_parameters:
                p.fix()
        self.transform.set_limits(_data.PointData.from_array(all_coords))

        self.n_ip = tuple(ip.coordinates.shape[0] for ip in inducing_points)

        self.base_inducing_points = tuple(_tf.constant(ip.coordinates, dtype=_tf.float64) for ip in inducing_points)
        self.inducing_points_variance = tuple(_tf.zeros([n, self.size], _tf.float64) for n in self.n_ip)
        # kept, made once and eagerly: under slots the variances are swapped
        # for the slots' own, and a refresh puts these back -- never fresh
        # zeros, which a trace would leave behind as symbolic tensors
        self._zero_variances = self.inducing_points_variance

        # self.center = _np.zeros_like(transform(self.bounding_box.max.astype(_np.float64)))
        self.center = _np.zeros_like(self.bounding_box.max.astype(_np.float64))
        if center:
            self.center = 0.5 * (self.bounding_box.min + self.bounding_box.max)

    def get_root_inducing_points(self):
        # under slots the active slots' points, flattened over them
        if _slots_of(self) is not None:
            base = _slot_inputs(self)
            return (base,), (_tf.zeros([base.shape[0], self.size],
                                       _tf.float64),)
        return self.base_inducing_points, self._zero_variances

    def refresh(self, jitter=1e-6):
        with _tf.name_scope("basic_input_refresh"):
            self.transform.refresh()
            base, variance = self.get_root_inducing_points()
            self.inducing_points = tuple(self.transform(ip - self.center)
                                         for ip in base)
            self.inducing_points_variance = variance

    # whether the node reads the location uncertainty: `GaussianInput`
    # does; this node reads the coordinates alone, as it always has, so a
    # model on a `GaussianData` container keeps what it computed (to be
    # turned on here at 1.0, `GaussianInput` deprecated)
    _READS_UNCERTAINTY = False

    def propagate(self, inputs):
        x = inputs.x
        x_var = inputs.uncertainty if self._READS_UNCERTAINTY else None
        support = inputs.support
        if support is not None:
            if x_var is not None:
                raise NotImplementedError(
                    "%s: a support with a location uncertainty is not "
                    "available yet -- give one or the other" % self.name)
            # every support point a row, block-major (row r's points are
            # rows r*m to (r+1)*m); each a ball, its extent the same
            # variance along every coordinate
            n_dim = x.shape[1]
            x = _tf.reshape(x[:, None, :] + support.offsets, [-1, n_dim])
            x_var = _tf.reshape(support.extents, [-1, 1]) \
                * _tf.ones_like(x)
            return self._propagate_uncertain(x, x_var, gap=False)
        if x_var is None:
            x_tr = self.transform(x - self.center)
            self._sim_state = (x_tr,)
            self._explained_var = _tf.zeros_like(_tf.transpose(x_tr))
            self._realization_gap = None
            return _Moments(x_tr, _tf.zeros_like(x_tr),
                            _held_by_all(self, x_tr) if _wants_joint(self)
                            else None)
        return self._propagate_uncertain(x, x_var, gap=True)

    def _propagate_uncertain(self, x, x_var, gap):
        """The moments at locations with a variance per coordinate,
        carried through the transform as the diagonal of `J diag(var) Jᵀ`
        -- exactly for an affine transform, and for a ball (a support
        point's extent) under any rotation and scaling, whose image is
        diagonal. `gap`: whether the realizations leave the variance out (a
        location uncertainty, which the realizations, drawn at the mean, do
        not carry) or not (a support's extents, which the GP node reading
        them averages over itself)."""
        x_c = x - self.center
        x_tr = self.transform(x_c)
        if self.transform.linear:
            # an affine map has one Jacobian everywhere: read it off a
            # single probe point and the variance maps in one product. Read
            # here rather than stashed by `refresh`: a tensor made inside the
            # traced refresh cannot be used from another graph, and the
            # probe costs `n_dim` passes on one row
            probe = _tf.zeros([1, x.shape[1]], _tf.float64)
            jacobian_sq = _input_jacobian_squared(self.transform, probe)[0]
            var_tr = _tf.matmul(x_var, jacobian_sq)
        else:
            var_tr = _tf.reduce_sum(
                _input_jacobian_squared(self.transform, x_c)
                * x_var[:, :, None], axis=1)
        self._sim_state = (x_tr,)
        self._explained_var = _tf.zeros_like(_tf.transpose(x_tr))
        # the realizations are the mean: they leave out the whole variance
        self._realization_gap = _tf.transpose(var_tr) if gap else None
        experts = None
        if _wants_joint(self):
            # each location's own uncertainty, unrelated to any other's
            # and to the inducing points, which are exact
            experts = _held_by_all(self, x_tr, var_tr)
        return _Moments(x_tr, var_tr, experts)

    def simulate(self, n_sim, seed=(0, 0)):
        (x_tr,) = self._swept()
        x_t = _tf.transpose(x_tr)
        return _tf.tile(x_t[:, :, None], [1, 1, n_sim])

    def kl_divergence(self):
        return _tf.constant(0.0, _tf.float64)

    def set_parameter_limits(self, data):
        self.transform.set_limits(data)

    def predict_directions(self, x, dir_x, step=1e-3):
        x_plus = self.transform(x - self.center + dir_x*step/2)
        x_minus = self.transform(x - self.center - dir_x * step / 2)

        mu = _tf.transpose((x_plus - x_minus) / step)
        return mu[:, :, None], _tf.zeros_like(mu), _tf.zeros_like(mu)


def _input_jacobian_squared(transform, x):
    """`(d x_tr_j / d x_i)^2` at every row of `x`, as [n, n_dim, size].

    One forward-mode pass per input coordinate -- never nested, which is the
    combination that crashes (see the kernels row of CLAUDE.md) -- squared,
    so that a per-coordinate input variance maps to the transformed space as
    the diagonal of `J diag(var) J^T`.
    """
    n_dim = x.shape[1]
    columns = []
    for i in range(n_dim):
        tangent = _tf.ones_like(x) * _tf.one_hot(i, n_dim, dtype=_tf.float64)
        with _tf.autodiff.ForwardAccumulator(x, tangent) as acc:
            x_tr = transform(x)
        columns.append(_tf.square(acc.jvp(x_tr)))
    return _tf.stack(columns, axis=1)


class GaussianInput(BasicInput):
    """
    Input node for uncertain inputs.

    Takes each input as a Gaussian -- a mean and a variance per coordinate,
    which is what a `GaussianData` container holds -- and hands the network
    both, where `BasicInput` hands it the mean alone. The case it is built
    for is a high-dimensional input with missing entries: an entry that is
    not known is given the mean and variance it could have, and the expected
    kernel the GP nodes carry integrates over it, so the row is used for what
    it says rather than dropped or imputed. An uncertain location in space is
    the same mechanism in three coordinates.

    The variance is carried through the transform as the diagonal of
    ``J diag(var) J^T``: exactly for an affine transform (the ellipsoids,
    projections, ARD, selections -- `transform.linear`), where the Jacobian
    is read off one probe point and applied as one matrix product, and to
    first order through a nonlinear one (`Periodic`, the faults), where it is
    measured at every point. Inducing points are exact. Given no variance the
    node is `BasicInput` to the last bit.

    Parameters
    ----------
    inducing_points
        A `PointData` object, or a list of these objects.
    transform
        An object from the `transform` module for normalization.
    fix_transform
        Whether to fix the transform parameters to prevent them from
        changing during training.
    center
        Whether to center the data, based on the inducing points' bounding
        box.
    name
        A name for this node, shown in the printed network and accepted by
        `get_node`. Numbered automatically if omitted.

    Notes
    -----
    `BasicInput` holds the code, and this class only turns its reading of
    the location uncertainty on. At 1.0 `BasicInput` reads it as well and
    this class is deprecated; it stays importable, since saved models name
    it.

    See Also
    --------
    BasicInput : the deterministic input.
    geoml.data.GaussianData : the container carrying a variance per
        coordinate.
    """
    _READS_UNCERTAINTY = True


class Stack(_Operation):
    """
    Latent variable stacking.

    Consolidates a list of latent variables into a single object.

    Parameters
    ----------
    latent_variables
        The latent variables to join, their outputs side by side in the
        order given. They may come from separate trees.
    name : str
        A name for the node. Numbered from its class when omitted.
    """
    def __init__(self, *latent_variables, name=None):
        super().__init__(*latent_variables, name=name)
        self._size = sum([p.size for p in self.parents])

    def propagate(self, inputs):
        means, variances, exp_vars, chains = [], [], [], []
        for lat in self.parents:
            moments = lat.propagate(inputs)
            m, v = moments
            means.append(m)
            variances.append(v)
            exp_vars.append(lat._explained_var)
            chains.append(_chain_of(moments))

        mean = _tf.concat(means, axis=1)
        var = _tf.concat(variances, axis=1)
        self._explained_var = _tf.concat(exp_vars, axis=0)
        jitters = _jitters(self.parents)
        self._input_jitter = None if jitters is None \
            else _tf.concat(jitters, axis=0)
        gaps = _gaps(self.parents)
        self._realization_gap = None if gaps is None \
            else _tf.concat(gaps, axis=0)
        owns = _owns(self.parents)
        self._own_noise = None if owns is None else _tf.concat(owns, axis=0)
        # a `Concatenate` hands its parents' chains on side by side
        experts = None
        if self.propagates_inducing_points and _wants_joint(self):
            experts = _joined_chains(chains, [p.size for p in self.parents])
        return _Moments(mean, var, experts)

    def simulate(self, n_sim, seed=(0, 0)):
        return _tf.concat([lat.simulate(n_sim, seed)
                           for lat in self.parents], axis=0)

    def refresh(self, jitter=1e-6):
        for lat in self.parents:
            lat.refresh(jitter)

    def kl_divergence(self):
        return _tf.constant(0.0, _tf.float64)


class Concatenate(Stack):
    """
    Latent variable concatenation.

    Consolidates a list of latent variables into a single object. This operation requires all its parent nodes to
    be able to propagate inducing points.

    Parameters
    ----------
    latent_variables
        The latent variables to join, their outputs side by side in the
        order given. All must descend from the same input.
    name : str
        A name for the node. Numbered from its class when omitted.
    """
    def __init__(self, *latent_variables, name=None):
        super().__init__(*latent_variables, name=name)
        # the parents' inducing points are concatenated, so each must have
        # some to give, as `Add` and `LinearCombination` ask
        self.propagates_inducing_points = self.same_root and all(
            p.propagates_inducing_points for p in self.parents)

    def refresh(self, jitter=1e-6):
        for lat in self.parents:
            lat.refresh(jitter)
        # a parent that hands on none (a `Multiply`) leaves none to join, as
        # in `Add`: such a `Concatenate` can only be a leaf
        if not self.propagates_inducing_points:
            return
        # every expert, the active ones under a subset, or the slots as one
        rows = _aligned_points(self.parents, self.root)
        self.inducing_points = tuple(
            _tf.concat([p for p, _ in row], axis=1) for row in rows)
        self.inducing_points_variance = tuple(
            _tf.concat([v for _, v in row], axis=1) for row in rows)
        sizes = [p.size for p in self.parents]
        self.inducing_points_covariance = _combined_covariances(
            _aligned_covariances(self.parents, self.root),
            lambda row: _side_by_side(row, sizes))


class BasicGP(_GPNode):
    """
    Standard Gaussian process node.

    In this module, GP nodes are able to work with inputs that may be
    Gaussian, having an associated variance. This variance is integrated by considering it as a squared range and
    applying the non-stationary covariance.
    """
    def __init__(self, parent, size=1, kernel=None,
                 fix_range=False, isotropic=False, range_prior=2.0,
                 name=None, bias=False):
        """
        Initializer for BasicGP.

        Parameters
        ----------
        parent
            Parent node.
        size
            Number of output latent variables
        kernel
            The kernel to use for the covariance matrices. A fresh
            `Gaussian` if omitted.
        fix_range : bool
            Whether to force a unit range for all input dimensions.
        isotropic : bool
            If `True`, forces the same range for all input dimensions.
        range_prior : float, optional
            Strength of the Gamma prior that regularizes the ranges, which
            stay point estimates -- the prior's log-density joins the
            training objective. It peaks at 1, the natural scale of the
            whitened space every node works in, falls hard as a range
            collapses toward zero and gently as it grows. Larger values
            hold on tighter; `None` removes it, leaving the ranges to the
            data alone as in versions before 0.6.5.
        name : str
            A name for this node, shown in the printed network and accepted by
            `get_node`. Numbered automatically if omitted.
        bias : bool
            Whether the node's prior mean -- one constant per expert and
            output -- is trained. Off by default: the mean is zero, so a
            field returns to zero away from its data. A trained constant
            lets it return to any level instead, which for an indicator is
            the majority category, and the model can then explain the data
            with blobs around the samples where it would otherwise have to
            connect them.
        """
        super().__init__(parent, name=name)
        self._size = size
        self.trains_bias = bool(bias)
        # each node gets its own kernel object -- a shared default would
        # couple every node built without one the day a kernel gains a
        # trainable parameter
        if kernel is None:
            kernel = _kr.Gaussian()
        self.kernel = self._register(kernel)
        self.range_prior = range_prior

        self.cov = None
        self.cov_chol = None
        self.cov_smooth_chol = None
        self.cov_smooth_inv = None
        self.chol_r = None
        self.alpha = None
        self.joint_gain = None

        self.prior_cov = None
        self.prior_cov_inv = None
        self.prior_cov_chol = None

        self.fix_range = fix_range
        self.isotropic = isotropic
        self._set_parameters()

    def _set_parameters(self):
        for i, n in enumerate(self.root.n_ip):
            self._add_parameter(
                f"alpha_white_{i}",
                _gpr.RealParameter(
                    _rnd.rng().normal(
                        scale=1e-3,
                        size=[self.size, n, 1]
                    ),
                    _np.zeros([self.size, n, 1]) - 10,
                    _np.zeros([self.size, n, 1]) + 10
                ))
            self._add_parameter(
                f"delta_{i}",
                _gpr.PositiveParameter(
                    _np.ones([self.size, n]),
                    _np.ones([self.size, n]) * 1e-6,
                    _np.ones([self.size, n]) * 1e2
                ))
            self._add_parameter(
                f"bias_{i}",
                # A point estimate, deliberately: no KL prices it and none is
                # needed -- one bounded scalar per expert, the level the data
                # sets. `cross_validate` still re-initializes it along with
                # the variational state, because it encodes the data. Fixed
                # at zero unless `bias=True` (0.9.4): free since v0.3.5, it
                # returned the folded-ore example's indicator to "waste"
                # away from the drillholes, and the fold the walk found at
                # zero mean became five blobs at a better bound. Registered
                # either way, so a save's parameters keep their places; a
                # save restores the flag it was made with
                _gpr.RealParameter(0, -5, 5, fixed=not self.trains_bias))

        if self.isotropic:
            self._add_parameter(
                "ranges",
                _gpr.PositiveParameter(
                    _np.ones([1, 1, 1]),
                    _np.ones([1, 1, 1]) * 1e-6,
                    _np.ones([1, 1, 1]) * 10,
                    fixed=self.fix_range
                )
            )
        else:
            self._add_parameter(
                "ranges",
                _gpr.PositiveParameter(
                    _np.ones([1, 1, self.parent.size]),
                    _np.ones([1, 1, self.parent.size]) * 1e-6,
                    _np.ones([1, 1, self.parent.size]) * 10,
                    fixed=self.fix_range
                )
            )
        if self.range_prior is not None:
            self.parameters["ranges"].prior = _gamma_mode_one(self.range_prior)

    def covariance_matrix(self, x, y, var_x=None, var_y=None):
        with _tf.name_scope("basic_covariance_matrix"):
            ranges = self.parameters["ranges"].get_value()
            if var_x is None:
                var_x = _tf.zeros_like(x)
            if var_y is None:
                var_y = _tf.zeros_like(y)
            # leading axes broadcast, so the slots' sets of inducing
            # points go through at once; on matrices this is the same as
            # ever
            var_x = var_x[..., :, None, :]
            var_y = var_y[..., None, :, :]

            # [..., n_data, n_data, n_dim]
            dif = x[..., :, None, :] - y[..., None, :, :]

            total_var = ranges**2 + (var_x + var_y) / 2
            dist = _tf.sqrt(_tf.reduce_sum(dif ** 2 / total_var, axis=-1))
            cov = self.kernel.kernelize(dist)

            # normalization
            det_x = _tf.reduce_prod(var_x + ranges**2, axis=-1) ** (1 / 4)
            det_y = _tf.reduce_prod(var_y + ranges**2, axis=-1) ** (1 / 4)
            det_2 = _tf.sqrt(_tf.reduce_prod(total_var, axis=-1))

            norm = det_x * det_y / det_2

            # output
            cov = cov * norm
            return cov

    # what only the KL divergence reads of a refresh under slots (the
    # factor of `K + D` and `delta` the realizations read too)
    _TRAINING_STATE = frozenset({
        "slots_cov", "slots_alpha_white", "slots_input_mask"})

    @staticmethod
    def _whitened_root(chol, delta, eye):
        """`L^-T chol(W)`, `W = (I + L^T D^-1 L)^-1`, per output: a square
        root of `K^-1 - (K+D)^-1` that never forms the difference. `chol`
        is `[..., m, m]`, `delta` `[..., size, m]`, `eye` `[..., size, m,
        m]`."""
        lower = chol[..., None, :, :]
        scaled = _tf.linalg.matrix_transpose(chol)[..., None, :, :] \
            / delta[..., :, None, :]
        inner = eye + _tf.matmul(scaled, lower)
        w = _tf.linalg.cholesky_solve(_tf.linalg.cholesky(inner), eye)
        root = _tf.linalg.cholesky(w)
        return _tf.linalg.triangular_solve(lower, root, lower=True,
                                           adjoint=True)

    @classmethod
    def _posterior_factors(cls, cov, delta, alpha_white, jitter,
                           root_delta=None):
        """The posterior's factors from the prior covariance at the
        inducing points `cov` `[..., m, m]`, its jitter included, the
        variational variances `delta` `[..., size, m]` and the whitened
        means `alpha_white` `[..., size, m, 1]`: `(chol, smooth_chol,
        smooth_inv, chol_r, alpha)`, `smooth` being `K + D`. One expert's,
        or every slot's at once. `root_delta`, where given, stands for
        `delta` in the simulations' root, which divides by it: what a
        node whose `delta` holds zeros puts there instead."""
        eye = _tf.eye(cov.shape[-1], dtype=_tf.float64)
        chol = _tf.linalg.cholesky(cov)
        eye_s = _tf.broadcast_to(
            eye, _tf.concat([_tf.shape(delta), _tf.shape(delta)[-1:]], 0))
        smooth = cov[..., None, :, :] + _tf.linalg.diag(delta)
        smooth_chol = _tf.linalg.cholesky(smooth + eye_s * jitter)
        smooth_inv = _tf.linalg.cholesky_solve(smooth_chol, eye_s)
        # the square root the simulations draw through, with
        # chol_r chol_r^T = K^-1 - (K+D)^-1, in the whitened form
        # L^-T chol(W) with W = (I + L^T D^-1 L)^-1 rather than as the
        # Cholesky of the difference itself: that difference cancels
        # catastrophically once K is ill-conditioned -- inducing points
        # 0.03 apart behind a fault displacement put K^-1 at 1e9 against
        # (K+D)^-1 at 1e3, and the Cholesky came back NaN in graph mode
        # while it passed eagerly, so every simulation and the prediction
        # built on them was NaN -- where W has its eigenvalues in (0, 1]
        # whatever K does
        chol_r = cls._whitened_root(
            chol, delta if root_delta is None else root_delta, eye_s)
        # `K^-1 L alpha_white`, which is `L^-T alpha_white`: one triangular
        # solve where the inverse of `K` and two products were
        alpha = _tf.linalg.triangular_solve(
            chol[..., None, :, :], alpha_white, lower=True, adjoint=True)
        return chol, smooth_chol, smooth_inv, chol_r, alpha

    def refresh(self, jitter=1e-6):
        with _tf.name_scope("basic_refresh"):
            self.parent.refresh(jitter)
            # what the bound's divergence adds to `delta`, as the factors do
            # (`expert_kl_terms`)
            self._kl_jitter = jitter
            if _slots_of(self.root) is not None:
                self._slot_refresh(jitter)
                return

            # prior
            # ip = self.parent.inducing_points
            # ip_var = self.parent.inducing_points_variance

            # every expert, or the subset an expert-by-expert pass asks for;
            # the tuples below hold the active experts in that order
            ids = _active_experts(self.root)
            ips, ipvs = self._parent_points(ids)

            eye = tuple(_tf.eye(self.root.n_ip[i], dtype=_tf.float64)
                        for i in ids)

            # under the expected kernel, where the parent's outputs at the
            # inducing points are uncertain, their covariance is what the
            # kernel is averaged over
            ipcs = _covariances_of(self.parent, ids)
            raw = None
            if self._READS_CHAIN and _JOINT_PROPAGATION \
                    and any(c is not None for c in ipcs):
                raw = tuple(
                    self.expected_covariance(ip, ip_var, ip, ip_var, c)
                    for ip, ip_var, c in zip(ips, ipvs, ipcs))
                cov = tuple(r + e * jitter for r, e in zip(raw, eye))
            else:
                cov = tuple(
                        self.covariance_matrix(ip, ip, ip_var, ip_var) + e * jitter
                        for ip, ip_var, e in zip(ips, ipvs, eye)
                )
            delta = tuple(self.parameters[f"delta_{i}"].get_value() for i in ids)
            alpha_white = tuple(self.parameters[f"alpha_white_{i}"].get_value() for i in ids)
            factors = [self._posterior_factors(c, d, a, jitter)
                       for c, d, a in zip(cov, delta, alpha_white)]
            self.cov = cov
            (self.cov_chol, self.cov_smooth_chol, self.cov_smooth_inv,
             self.chol_r, self.alpha) = (
                tuple(part) for part in zip(*factors))
            # the factor that turns a covariance with the inducing points
            # into the posterior's: `(K + D)^-1 D`, per output
            self.joint_gain = tuple(
                inv * d[:, None, :]
                for inv, d in zip(self.cov_smooth_inv, delta)
            ) if _wants_joint(self) else None

            # inducing points, for whatever is built on top of this node.
            # Under the default rule every expert's set is predicted from
            # every other and combined by precision weighting -- the one
            # quadratic step in the network; with a terminal node it is pure
            # waste, since nothing ever reads the result. Under
            # `GPOptions(expert_propagation="independent")` each expert
            # speaks for its own set alone: duplicated points in overlapping
            # sets are then free to disagree (measured at several latent
            # standard deviations), and the data-side weighting in
            # `interpolate` arbitrates. That trades the consensus for O(K)
            # cost -- measured 6.3x training and 8x prediction at 40 experts,
            # with quality within a few percent either way. Under an expert
            # subset the sets are those of the active experts, in their
            # order, and only the active experts are consulted.
            self.inducing_points_covariance = None
            if len(self.children) > 0:
                bias = [self.parameters[f'bias_{i}'].get_value() for i in ids]

                self.inducing_points = []
                self.inducing_points_variance = []
                if _JOINT_PROPAGATION:
                    # each expert speaks for its own set, as under the
                    # independent rule, and where a GP node reads the
                    # result, hands on the covariance between its outputs
                    # there -- `K (K + D)^-1 D`, made symmetric -- whose
                    # diagonal is the variance, exactly
                    covariances = []
                    for p in range(len(ids)):
                        k = raw[p] if raw is not None else \
                            self.covariance_matrix(ips[p], ips[p], ipvs[p],
                                                   ipvs[p])
                        mean = _tf.einsum(
                            "ab,sbc->sac", k, self.alpha[p]) + bias[p]
                        self.inducing_points.append(
                            _tf.transpose(mean[:, :, 0]))
                        if self.joint_gain is None:
                            pred_var = 1.0 - _tf.reduce_sum(
                                _tf.einsum("ab,sbc->sac", k,
                                           self.cov_smooth_inv[p])
                                * k[None, :, :], axis=2)
                            self.inducing_points_variance.append(
                                _tf.transpose(pred_var))
                            continue
                        c = _tf.einsum("ab,sbc->sac", k, self.joint_gain[p])
                        c = 0.5 * (c + _tf.transpose(c, [0, 2, 1]))
                        self.inducing_points_variance.append(
                            _tf.transpose(_tf.linalg.diag_part(c)))
                        covariances.append(_tf.transpose(c, [1, 2, 0]))
                    if covariances:
                        self.inducing_points_covariance = tuple(covariances)
                elif _EXPERT_PROPAGATION == "independent":
                    for p in range(len(ids)):
                        ip_i = ips[p]
                        ipv_i = ipvs[p]
                        cov = self.covariance_matrix(ip_i, ip_i, ipv_i, ipv_i)
                        mean = _tf.einsum(
                            "ab,sbc->sac", cov, self.alpha[p]) + bias[p]
                        pred_var = 1.0 - _tf.reduce_sum(
                            _tf.einsum("ab,sbc->sac", cov,
                                       self.cov_smooth_inv[p])
                            * cov[None, :, :],
                            axis=2, keepdims=False
                        )
                        self.inducing_points.append(
                            _tf.transpose(mean[:, :, 0]))
                        self.inducing_points_variance.append(
                            _tf.transpose(pred_var))
                else:
                    for p in range(len(ids)):
                        ip_i = ips[p]
                        ipv_i = ipvs[p]
                        means = []
                        pred_vars = []
                        for q in range(len(ids)):
                            ip_j = ips[q]
                            ipv_j = ipvs[q]
                            cov = self.covariance_matrix(ip_i, ip_j, ipv_i, ipv_j)
                            means.append(_tf.einsum("ab,sbc->sac", cov, self.alpha[q]) + bias[q])
                            pred_vars.append(
                                1.0 - _tf.reduce_sum(
                                    _tf.einsum("ab,sbc->sac", cov, self.cov_smooth_inv[q]) * cov[None, :, :],
                                    axis=2, keepdims=False
                                )
                            )
                        means = _tf.stack(means, axis=0)  # [n_experts, n_latent, n_data, 1]
                        pred_vars = _tf.stack(pred_vars, axis=0)  # [n_experts, n_latent, n_data]
                        weights = _GPNode.get_expert_weights(pred_vars)
                        self.inducing_points.append(
                            _tf.transpose(_tf.reduce_sum(means[:, :, :, 0] * weights, axis=0))
                        )
                        self.inducing_points_variance.append(
                            _tf.transpose(_tf.reduce_sum(pred_vars * weights, axis=0))
                        )

    def _parent_points(self, ids):
        """The parent's inducing points and their variances for the experts
        `ids`, in that order (see `_points_of`)."""
        return _points_of(self.parent, ids)

    def _slot_locals(self):
        """The active slots' own parameters -- `alpha_white` `[slots, size,
        m, 1]`, `delta` `[slots, size, m]`, `bias` `[slots]` -- with alpha
        zero and delta one where an expert has fewer points than `m`."""
        slots = _slots_of(self.root)
        if slots.stacks is not None:
            alpha, delta, bias = slots.stacks[id(self)]
        else:
            m = max(self.root.n_ip)
            n = self.root.n_ip
            alpha = _tf.stack(
                [_tf.pad(self.parameters["alpha_white_%d" % i].variable,
                         [[0, 0], [0, m - n[i]], [0, 0]])
                 for i in range(self.root.n_experts)]
                + [_tf.zeros([self.size, m, 1], _tf.float64)])
            delta = _tf.stack(
                [_tf.pad(self.parameters["delta_%d" % i].variable,
                         [[0, 0], [0, m - n[i]]])
                 for i in range(self.root.n_experts)]
                + [_tf.zeros([self.size, m], _tf.float64)])
            bias = _tf.stack(
                [self.parameters["bias_%d" % i].variable
                 for i in range(self.root.n_experts)]
                + [_tf.zeros([], _tf.float64)])
        # the raw values pad with zeros, which each of the three parameters
        # reads back as the padding wants: alpha zero, delta one, bias zero
        return (self.parameters["alpha_white_0"]._back_transform(
                    _tf.gather(alpha, slots.ids)),
                self.parameters["delta_0"]._back_transform(
                    _tf.gather(delta, slots.ids)),
                self.parameters["bias_0"]._back_transform(
                    _tf.gather(bias, slots.ids)))

    def _slot_refresh(self, jitter):
        """`refresh` under slots: the active experts' matrices at once,
        batched over the slots. A padded point's row and column of the
        covariance are the identity's and its alpha is zero, so it adds
        nothing to any expert, and an empty slot is masked out of every
        blend."""
        slots = _slots_of(self.root)
        ips, ipvs = _slot_points(self.parent)
        pmask = _slot_mask(self.root)
        alpha_white, delta, bias = self._slot_locals()
        m = pmask.shape[1]
        eye = _tf.eye(m, dtype=_tf.float64)
        outer = pmask[:, :, None] * pmask[:, None, :]
        ipcs = _slot_covariance(self.parent)
        if self._READS_CHAIN and _JOINT_PROPAGATION and ipcs is not None:
            raw = self.expected_covariance(ips, ipvs, ips, ipvs, ipcs) \
                * outer
        else:
            raw = self.covariance_matrix(ips, ips, ipvs, ipvs) * outer
        cov = raw + eye[None] * (1.0 - pmask)[:, None, :] \
            + eye[None] * jitter
        chol, smooth_chol, smooth_inv, chol_r, alpha = \
            self._posterior_factors(cov, delta, alpha_white, jitter)

        self.slots_cov = cov
        self.slots_cov_chol = chol
        self.slots_cov_smooth_chol = smooth_chol
        self.slots_cov_smooth_inv = smooth_inv
        self.slots_chol_r = chol_r
        self.slots_alpha = alpha
        self.slots_bias = bias
        self.slots_alpha_white = alpha_white
        self.slots_delta = delta
        self.slots_input_mask = pmask
        # `(K + D)^-1 D`, as `refresh` keeps it per expert
        self.slots_joint_gain = smooth_inv * delta[:, :, None, :] \
            if _wants_joint(self) else None

        self.inducing_points_covariance = None
        if len(self.children) == 0:
            return
        if _JOINT_PROPAGATION:
            # each slot speaks for its own set, and hands on the covariance
            # of its outputs there where a GP node reads them, as `refresh`
            mean = _tf.einsum("pab,psbc->psac", raw, alpha) \
                + bias[:, None, None, None]
            points = _tf.transpose(mean[:, :, :, 0], [0, 2, 1])
            if self.slots_joint_gain is None:
                pred_var = 1.0 - _tf.reduce_sum(
                    _tf.einsum("pab,psbc->psac", raw, smooth_inv)
                    * raw[:, None, :, :], axis=3)
            else:
                c = _tf.einsum("pab,psbc->psac", raw, self.slots_joint_gain)
                c = 0.5 * (c + _tf.transpose(c, [0, 1, 3, 2]))
                pred_var = _tf.linalg.diag_part(c)
                self.inducing_points_covariance = (_tf.reshape(
                    _tf.transpose(c, [0, 2, 3, 1]), [-1, m, self.size]),)
            points_var = _tf.transpose(pred_var, [0, 2, 1])
        elif _EXPERT_PROPAGATION == "independent":
            mean = _tf.einsum("pab,psbc->psac", raw, alpha) \
                + bias[:, None, None, None]
            pred_var = 1.0 - _tf.reduce_sum(
                _tf.einsum("pab,psbc->psac", raw, smooth_inv)
                * raw[:, None, :, :], axis=3)
            points = _tf.transpose(mean[:, :, :, 0], [0, 2, 1])
            points_var = _tf.transpose(pred_var, [0, 2, 1])
        else:
            # every active expert's set predicted from every other's and
            # blended by precision, as `refresh` blends them; an empty slot
            # is masked out of each blend
            cov_pq = self.covariance_matrix(
                ips[:, None], ips[None], ipvs[:, None], ipvs[None]) \
                * (pmask[:, None, :, None] * pmask[None, :, None, :])
            means = _tf.einsum("pqab,qsbc->pqsac", cov_pq, alpha)[..., 0] \
                + bias[None, :, None, None]
            pred_vars = 1.0 - _tf.reduce_sum(
                _tf.einsum("pqab,qsbc->pqsac", cov_pq, smooth_inv)
                * cov_pq[:, :, None, :, :], axis=-1)
            raw_w = ((1.0 - pred_vars) / (pred_vars + 1e-6) + 1e-6) \
                * slots.mask[None, :, None, None]
            weights = raw_w / _tf.reduce_sum(raw_w, axis=1, keepdims=True)
            points = _tf.transpose(
                _tf.reduce_sum(means * weights, axis=1), [0, 2, 1])
            points_var = _tf.transpose(
                _tf.reduce_sum(pred_vars * weights, axis=1), [0, 2, 1])
        # handed on as every node hands them on under slots: one tensor,
        # flattened over the slots
        self.inducing_points = (_tf.reshape(points, [-1, self.size]),)
        self.inducing_points_variance = (
            _tf.reshape(points_var, [-1, self.size]),)

    def _slot_expert_moments(self, x, x_var=None, chain=None,
                             with_second=False):
        """`_expert_moments` under slots, batched over them; `_blend`
        masks an empty slot out."""
        ips, ipvs = _slot_points(self.parent)
        pmask = _slot_mask(self.root)
        if chain is None:
            cov_cross = self.covariance_matrix(x, ips, x_var, ipvs)
        else:
            (e,) = chain
            cov_cross = self.expected_covariance(e.mean, e.variance, ips,
                                                 ipvs, e.covariance)
        cov_cross = cov_cross * pmask[:, None, :]
        mu = _tf.einsum("pab,psbc->psac", cov_cross, self.slots_alpha) \
            + self.slots_bias[:, None, None, None]
        points_cov = _slot_covariance(self.parent)
        if chain is not None and self._takes_second_moment(
                chain, [points_cov]):
            # a padded point reaches nothing: its row and column of every
            # matrix the moments are read through are zero
            outer = pmask[:, None, :, None] * pmask[:, None, None, :]
            var, explained_var, jitter, own = self._mixture_moments(
                chain[0], ips, self.slots_cov_smooth_inv * outer,
                self.slots_alpha, mu[..., 0]
                - self.slots_bias[:, None, None], cov_cross,
                self.slots_chol_r * outer if with_second else None, ipvs,
                points_cov)
            second = _Second(_tf.maximum(1.0 - explained_var, 0.0), jitter,
                             own)
            return (cov_cross, mu, var, explained_var) \
                + ((second,) if with_second else ())
        explained_var = _tf.reduce_sum(
            _tf.einsum("pab,psbc->psac", cov_cross, self.slots_cov_smooth_inv)
            * cov_cross[:, None, :, :], axis=3)
        var = _tf.maximum(1.0 - explained_var, 0.0)
        return (cov_cross, mu, var, explained_var) \
            + ((None,) if with_second else ())

    def _slot_simulate(self, n_sim, seed):
        """`simulate` under slots: the normals each expert draws in
        `simulate`, gathered into the slots."""
        slots = _slots_of(self.root)
        cov_cross, mu, weights = self._swept()
        with _tf.name_scope("gp_simulation"):
            # the padded size; read at run time where a relaxed trace has
            # lost it
            m = cov_cross.shape[-1]
            if m is None:
                m = _tf.shape(cov_cross)[-1]
            # each expert's normals drawn at its own size, as `simulate`
            # draws them, and padded: a draw fills its array in order, so
            # one draw at the padded size gives a smaller expert's second
            # output other numbers. A padded point's normals reach nothing,
            # its covariance with every location being masked to zero
            drawn = [_tf.pad(_simulation_normals(
                [self.size, n, n_sim], seed, key=_expert_key(self.name, i)),
                [[0, 0], [0, m - n], [0, 0]])
                for i, n in enumerate(self.root.n_ip)]
            drawn.append(_tf.zeros([self.size, m, n_sim], _tf.float64))
            rnd = _tf.gather(_tf.stack(drawn), slots.ids)
            draws = _tf.einsum(
                "pab,psbc->psac", cov_cross,
                _tf.matmul(self.slots_chol_r, rnd))
            if not _FULL_VARIANCE:
                # 0.9.3's blend, the experts sharing their normals
                return _tf.reduce_sum((draws + mu) * weights[:, :, :, None],
                                      axis=0)
            held = _held(cov_cross, self.slots_chol_r)
            scale = _blend_scale(
                _tf.reduce_sum(_variance_weights(weights) * held, 0),
                _tf.reduce_sum(weights ** 2 * held, 0))
            return _tf.reduce_sum(mu * weights[:, :, :, None], axis=0) \
                + scale[:, :, None] * _tf.reduce_sum(
                    draws * weights[:, :, :, None], axis=0)

    def cache_prediction_state(self):
        if _slots_of(self.root) is not None:
            self._cache_slot_state()
            return
        if _subset_of(self.root) is None:
            super().cache_prediction_state()
            self.alpha = self._cache_tuple("alpha", self.alpha)
            self.cov_chol = self._cache_tuple("cov_chol", self.cov_chol)
            self.cov_smooth_chol = self._cache_tuple(
                "cov_smooth_chol", self.cov_smooth_chol)
            self.cov_smooth_inv = self._cache_tuple(
                "cov_smooth_inv", self.cov_smooth_inv)
            self.chol_r = self._cache_tuple("chol_r", self.chol_r)
            if self.joint_gain is not None:
                self.joint_gain = self._cache_tuple("joint_gain",
                                                    self.joint_gain)
            return
        # under a subset the tuples hold the active experts only, so each
        # snapshot is named after its expert rather than its position, and
        # a Variable keeps the one shape its expert gives it
        ids = _active_experts(self.root)

        def by_expert(name, values):
            return tuple(self._state_var("%s_%d" % (name, i), v)
                         for i, v in zip(ids, values))

        if self.inducing_points is not None:
            self.inducing_points = by_expert(
                "inducing_points", self.inducing_points)
        if self.inducing_points_variance is not None:
            self.inducing_points_variance = by_expert(
                "inducing_points_variance", self.inducing_points_variance)
        if self.inducing_points_covariance is not None:
            self.inducing_points_covariance = by_expert(
                "inducing_points_covariance", self.inducing_points_covariance)
        if self.joint_gain is not None:
            self.joint_gain = by_expert("joint_gain", self.joint_gain)
        self.alpha = by_expert("alpha", self.alpha)
        self.cov_chol = by_expert("cov_chol", self.cov_chol)
        self.cov_smooth_chol = by_expert("cov_smooth_chol",
                                         self.cov_smooth_chol)
        self.cov_smooth_inv = by_expert("cov_smooth_inv", self.cov_smooth_inv)
        self.chol_r = by_expert("chol_r", self.chol_r)

    def _moments(self, x, x_var=None):
        with _tf.name_scope("basic_interpolation"):
            cov_cross, mu, var, explained = self._expert_moments(x, x_var)
            weights, w_mu, w_var, w_exp_var = self._blend(mu, var, explained)
            return cov_cross, mu, weights, w_mu, w_var, w_exp_var

    def expected_covariance(self, mean_x, var_x, mean_y, var_y, cov=None,
                            gradient=False):
        """The covariance between two sets of uncertain inputs under the
        expected kernel: `mean_x` `[..., n, d]`, `mean_y` `[..., m, d]`,
        their variances alike or None, and their covariance
        `[..., n, m, d]` or None. Returns `[..., n, m]`, and with
        `gradient` its derivative in `mean_x`, `[..., n, m, d]`."""
        return _expected_kernel(self.kernel,
                                self.parameters["ranges"].get_value(),
                                mean_x, var_x, mean_y, var_y, cov, gradient)

    def _expert_moments(self, x, x_var=None, chain=None, with_second=False):
        """Each active expert's moments at already-propagated locations:
        the covariance with its inducing points, its mean `[size, n, 1]`,
        and its variance and the variance it explains `[size, n]` -- lists
        over the experts, the variances stacked, or under slots tensors
        with a leading slot axis. `chain`, the parent's chain under the
        expected kernel, takes the place of `x` and `x_var`. With
        `with_second`, also a `_Second` where the second moment is taken
        (the variances in it stacked or batched as the variance), and None
        where it is not."""
        with _tf.name_scope("basic_interpolation"):
            if _slots_of(self.root) is not None:
                return self._slot_expert_moments(x, x_var, chain,
                                                 with_second)
            ids = _active_experts(self.root)
            ips, ipvs = self._parent_points(ids)
            if chain is None:
                cov_cross = [
                    self.covariance_matrix(x, ip, x_var, ip_var)
                    for ip, ip_var in zip(ips, ipvs)
                ]
            else:
                cov_cross = [
                    self.expected_covariance(e.mean, e.variance, ip, ip_var,
                                             e.covariance)
                    for e, ip, ip_var in zip(chain, ips, ipvs)
                ]

            bias = [self.parameters[f'bias_{i}'].get_value() for i in ids]
            mu = [
                _tf.einsum("ab,sbc->sac", mat, vec) + b
                for mat, vec, b in zip(cov_cross, self.alpha, bias)
            ]

            ipcs = _covariances_of(self.parent, ids)
            if chain is not None and self._takes_second_moment(chain, ipcs):
                moments = [
                    self._mixture_moments(e, ip, inv, a, m[..., 0] - b, l,
                                          r if with_second else None, ipv,
                                          ipc)
                    for e, ip, ipv, ipc, inv, a, m, b, l, r in zip(
                        chain, ips, ipvs, ipcs, self.cov_smooth_inv,
                        self.alpha, mu, bias, cov_cross, self.chol_r)]
                var = _tf.stack([v for v, _, _, _ in moments], axis=0)
                explained_var = [x for _, x, _, _ in moments]
                second = _Second(_tf.maximum(
                    1.0 - _tf.stack(explained_var, axis=0), 0.0),
                    [j for _, _, j, _ in moments] if with_second else None,
                    [o for _, _, _, o in moments] if with_second else None)
                return (cov_cross, mu, var, explained_var) \
                    + ((second,) if with_second else ())

            explained_var = [
                _tf.reduce_sum(
                    _tf.einsum("ab,sbc->sac", m1, m2) * m1[None, :, :],
                    axis=2, keepdims=False
                )
                for m1, m2 in zip(cov_cross, self.cov_smooth_inv)
            ]
            var = _tf.stack([_tf.maximum(1.0 - v, 0.0) for v in explained_var], axis=0)
            return (cov_cross, mu, var, explained_var) \
                + ((None,) if with_second else ())

    # the jitter on a support's own covariance at its points, which is
    # nearly singular where the points are close against the range
    _SUPPORT_JITTER = 1e-8

    def _supported(self, support, parent, coords):
        """The moments at every support point of `support`, `[n * m,
        size]`, with the kernel averaged over each row's points.

        The posterior is taken once per row, at the support's average `U`:
        its covariance with the inducing points is the weighted mean of its
        points' (each point a ball, read through the expected kernel), and
        its prior variance `k(S, S)` the weighted double sum over its
        points. A point's own value is then `mu_p + r_p (U - mu_S) + V_p`,
        the variation inside the support following the posterior given the
        average (`docs/support.md`, D2): with `C` the posterior covariance
        among the support's points, `k_pq - k_p S k_q` blended over the
        experts as a variance is, `r = C w / w'C w` and `V` a draw of `C`
        less what it says of the average (Matheron's rule). Its marginal is
        what is returned: the point's posterior mean and variance.
        `_support_simulate` draws it. Under slots the experts are the
        active slots, batched as `_slot_expert_moments` batches them, each
        row blended over its experts as a point is (D20).
        """
        slots = _slots_of(self.root)
        deep = [p.name for p in self.get_unique_parents()
                if isinstance(p, (_GPNode, GPWalk))]
        if deep and not _JOINT_PROPAGATION:
            raise NotImplementedError(
                "%s reads %s on a support, which needs the joint propagation "
                "(GPOptions(propagation='joint'))"
                % (self.name, ", ".join(deep)))
        with _tf.name_scope("gp_support"):
            x, ext = parent
            w = support.weights
            # a graph traced for one count of support points serves another
            # (`reduce_retracing` relaxes it), so the count is read at run time
            n, m = _tf.shape(w)[0], _tf.shape(w)[1]
            # the input at the support's points: balls of the support's
            # extent, read independently, or a GP node's output there, its
            # points correlated (D18) -- each expert's own chain
            chain = _chain_of(parent)
            if chain is None or all(e.covariance is None
                                    and e.within is None for e in chain):
                chain = None
            # each point against the inducing points, then the support's
            # average against them: the mean and the variances per expert,
            # every point's mean, and each expert's covariance among the
            # support's points and what its inducing points explain there
            if slots is None:
                k_pts, k_bar, mu, explained, var, point_means, k_pq, seen = \
                    self._support_experts(x, ext, chain, w)
            else:
                k_pts, k_bar, mu, explained, var, point_means, k_pq, seen = \
                    self._support_slots(x, ext, chain, w)
            weights, w_mu, w_var, w_exp_var = self._blend(
                mu, var, explained, None, coords)

            # every point's posterior mean, blended by its row's weights
            mu_pt = _tf.reduce_sum(point_means * _tf.repeat(weights, m, axis=2),
                                   axis=0)
            mu_pt = _tf.reshape(mu_pt, [self.size, n, m])
            # the posterior covariance among the points: each expert's, the
            # prior's less what its inducing points explain, blended as the
            # variances are
            held = _variance_weights(weights)               # [E, s, n]
            post_e = k_pq[:, None] - seen                   # [E, s, n, m, m]
            post = _tf.reduce_sum(held[:, :, :, None, None] * post_e, axis=0)
            post_s = _tf.einsum("snpq,nq->snp", post, w)
            r = post_s / _tf.maximum(
                _tf.einsum("snp,np->sn", post_s, w), 1e-300)[:, :, None]
            explained_pt = _tf.reduce_sum(
                held[:, :, :, None] * _tf.linalg.diag_part(seen), axis=0)
            var_pt = _tf.maximum(_tf.linalg.diag_part(post), 0.0)
            chol = _tf.linalg.cholesky(
                post + self._SUPPORT_JITTER * _tf.eye(m, dtype=_tf.float64))

            experts = None
            if _wants_joint(self):
                # what a GP node above reads: each expert's point moments,
                # their covariance with its inducing points, and the
                # covariance among a row's points
                var_e = _tf.reshape(_tf.maximum(
                    _tf.linalg.diag_part(post_e), 0.0),
                    [-1, self.size, n * m])
                if slots is None:
                    experts = tuple(
                        e._replace(within=_tf.transpose(post_e[i],
                                                        [1, 2, 3, 0]))
                        for i, e in enumerate(self._chain(
                            k_pts, [point_means[i][..., None]
                                    for i in range(len(k_pts))], var_e)))
                else:
                    e, = self._chain(k_pts, point_means[..., None], var_e)
                    experts = (e._replace(
                        within=_tf.transpose(post_e, [0, 2, 3, 4, 1])),)

            self._sim_state = (k_bar, mu, weights)
            self._moment_state = (coords, w_mu, w_var)
            self._explained_var = _tf.reshape(explained_pt, [self.size, -1])
            self._input_jitter = None
            self._path_state = None
            self._residual_state = None
            self._realization_gap = None
            self._own_noise = None
            self._support_state = (
                mu_pt, w_mu[:, :, 0], self._certain_gap(k_bar, var, weights),
                r, chol, w, coords)
            # the support's points as plain points, for realizations drawn
            # as at points (`_support_simulate`): the parent's output there,
            # or the bare points where it is certain but for the balls, and
            # each point's own coordinates, which fixed expert weights read
            points = _tf.reshape(coords[:, None, :] + support.offsets,
                                 [-1, _tf.shape(coords)[1]])
            if chain is None:
                parent = _Moments(x, _tf.zeros_like(x), None)
            self._support_points = (parent, points)
            return _Moments(_tf.transpose(_tf.reshape(mu_pt,
                                                      [self.size, -1])),
                            _tf.transpose(_tf.reshape(var_pt,
                                                      [self.size, -1])),
                            experts)

    def _support_experts(self, x, ext, chain, w):
        """`_supported`'s per-expert part, one expert at a time, the input
        the balls `x`, `ext` or, where given, each expert's `chain`: the
        covariances with the inducing points `k_pts` and the averaged
        kernel `k_bar` (lists), each expert's mean (a list), explained
        variance (a list) and variance (stacked), every point's mean
        `[E, size, n * m]`, the prior covariance among each row's points
        `[E or 1, n, m, m]`, and what the inducing points explain there,
        `[E, size, n, m, m]`."""
        n, m = _tf.shape(w)[0], _tf.shape(w)[1]
        ids = _active_experts(self.root)
        ips, ipvs = self._parent_points(ids)
        if chain is None:
            # every expert reads the same balls, read independently
            x_r = _tf.reshape(x, [n, m, -1])
            e_r = _tf.reshape(ext, [n, m, -1])
            k_pq = self.expected_covariance(x_r, e_r, x_r, e_r)[None]
            k_pts = [self.expected_covariance(x, ext, ip, ip_var)
                     for ip, ip_var in zip(ips, ipvs)]
        else:
            k_pq = _tf.stack([self._support_pairs(e, n, m) for e in chain])
            k_pts = [self.expected_covariance(e.mean, e.variance, ip, ip_var,
                                              e.covariance)
                     for e, ip, ip_var in zip(chain, ips, ipvs)]
        k_ss = _tf.einsum("enp,np->en",
                          _tf.einsum("enpq,nq->enp", k_pq, w), w)
        k_bar = [_tf.einsum("nm,nmj->nj", w, _tf.reshape(k, [n, m, -1]))
                 for k in k_pts]
        bias = [self.parameters[f'bias_{i}'].get_value() for i in ids]
        mu = [_tf.einsum("ab,sbc->sac", k, a) + b
              for k, a, b in zip(k_bar, self.alpha, bias)]
        explained = [
            _tf.reduce_sum(_tf.einsum("ab,sbc->sac", k, inv) * k[None],
                           axis=2)
            for k, inv in zip(k_bar, self.cov_smooth_inv)]
        var = _tf.maximum(k_ss[:, None, :] - _tf.stack(explained, axis=0),
                          0.0)
        point_means = _tf.stack(
            [_tf.einsum("ab,sbc->sac", k, a)[..., 0] + b
             for k, a, b in zip(k_pts, self.alpha, bias)], axis=0)
        seen = _tf.stack([
            _tf.einsum("npj,sjk,nqk->snpq", _tf.reshape(k, [n, m, -1]), inv,
                       _tf.reshape(k, [n, m, -1]))
            for k, inv in zip(k_pts, self.cov_smooth_inv)], axis=0)
        return k_pts, k_bar, mu, explained, var, point_means, k_pq, seen

    def _support_slots(self, x, ext, chain, w):
        """`_support_experts` under slots, batched over them with a leading
        slot axis; a padded point is masked out of every covariance with
        the support's points, so it explains nothing."""
        n, m = _tf.shape(w)[0], _tf.shape(w)[1]
        ips, ipvs = _slot_points(self.parent)
        pmask = _slot_mask(self.root)
        if chain is None:
            x_r = _tf.reshape(x, [n, m, -1])
            e_r = _tf.reshape(ext, [n, m, -1])
            k_pq = self.expected_covariance(x_r, e_r, x_r, e_r)[None]
            k_pts = self.expected_covariance(x, ext, ips, ipvs)
        else:
            e, = chain
            k_pq = self._support_pairs(e, n, m)             # [P or 1, ...]
            k_pts = self.expected_covariance(e.mean, e.variance, ips, ipvs,
                                             e.covariance)
        k_pts = k_pts * pmask[:, None, :]                   # [P, n*m, M]
        k_4 = _tf.reshape(k_pts, [_tf.shape(k_pts)[0], n, m, -1])
        k_ss = _tf.einsum("enp,np->en",
                          _tf.einsum("enpq,nq->enp", k_pq, w), w)
        k_bar = _tf.einsum("nm,pnmj->pnj", w, k_4)
        alpha, inv = self.slots_alpha, self.slots_cov_smooth_inv
        bias = self.slots_bias[:, None, None, None]
        mu = _tf.einsum("pab,psbc->psac", k_bar, alpha) + bias
        explained = _tf.reduce_sum(
            _tf.einsum("pab,psbc->psac", k_bar, inv) * k_bar[:, None],
            axis=3)                                         # [P, s, n]
        var = _tf.maximum(k_ss[:, None, :] - explained, 0.0)
        point_means = _tf.einsum("pab,psbc->psac", k_pts, alpha)[..., 0] \
            + bias[..., 0]
        seen = _tf.einsum("pnaj,psjk,pnbk->psnab", k_4, inv, k_4)
        return k_pts, k_bar, mu, explained, var, point_means, k_pq, seen

    def _support_pairs(self, joint, n, m):
        """`E[k(h_p, h_q)]` between every two points of each row, the input
        an expert's chain on a support: the points' difference is Gaussian,
        its variance `v_p + v_q - 2 W_pq` with `W` the chain's `within`
        (D18). `[..., n, m, m]`, a leading slot axis kept."""
        lead = _tf.shape(joint.mean)[:-2]
        shape = _tf.concat([lead, [n, m, -1]], axis=0)
        h = _tf.reshape(joint.mean, shape)
        v = None if joint.variance is None \
            else _tf.reshape(joint.variance, shape)
        return self.expected_covariance(h, v, h, v, joint.within)

    def _blend(self, mu, var, explained_var, left=None, coords=None):
        """The experts' moments blended by their weights: the weights, the
        mean `[size, n, 1]`, the variance and the explained variance.

        An expert is weighted by the variance its inducing points leave:
        the variance itself, or `left` where the second moment adds to the
        variance the spread of the mean over an uncertain input, which says
        nothing of how well the expert knows the ground there. Under fixed
        weights, by its reference coverage at `coords`, the locations in
        the input's own coordinates (`_fixed_weights`)."""
        weigh = var if left is None else left
        slots = _slots_of(self.root)
        if slots is not None:
            if _EXPERT_WEIGHTS == "coverage":
                weights = self._weights_at(coords, slots.ids, slots.mask,
                                           weigh)
            else:
                raw_w = _raw_variance_weights(weigh) \
                    * slots.mask[:, None, None]
                weights = raw_w / _tf.reduce_sum(raw_w, axis=0,
                                                 keepdims=True)
            held = _variance_weights(weights)
            w_mu = _tf.reduce_sum(mu * weights[:, :, :, None], axis=0)
            w_var = _tf.reduce_sum(var * held, axis=0)
            w_exp_var = _tf.reduce_sum(explained_var * held, axis=0)
            return weights, w_mu, w_var, w_exp_var

        if _EXPERT_WEIGHTS == "coverage":
            weights = self._weights_at(
                coords, _active_experts(self.root), None,
                _tf.stack(weigh, axis=0) if isinstance(weigh, list)
                else weigh)
        else:
            weights = _GPNode.get_expert_weights(weigh)
        held = _variance_weights(weights)

        w_mu = _tf.reduce_sum(_tf.stack(mu, axis=0) * weights[:, :, :, None], axis=0)
        w_var = _tf.reduce_sum(_tf.stack(var, axis=0) * held, axis=0)
        w_exp_var = _tf.reduce_sum(_tf.stack(explained_var, axis=0) * held, axis=0)
        return weights, w_mu, w_var, w_exp_var

    def _takes_second_moment(self, chain, covariances):
        """Whether the moments at an uncertain input are completed by the
        second moment: under the expected kernel, where the input is
        uncertain and its inducing points are not -- an input's own output,
        through nodes acting row by row -- and the kernel is one the second
        moment takes."""
        certain = all(e.covariance is None for e in chain) \
            and all(c is None for c in covariances)
        return (self._READS_CHAIN
                and (certain or (_FULL_VARIANCE
                                 and _UNCERTAIN_POINTS_SECOND_MOMENT
                                 and self._CONDITIONED_SECOND_MOMENT))
                and _second_moment_supported(self.kernel))

    def _kernel_items(self):
        """The kernel as the Gaussians `_second_moment` pairs up."""
        return _kernel_items(self.kernel,
                             self.parameters["ranges"].get_value())

    def _closed_second_moment(self):
        """Whether the second moment is taken in closed form -- the Gaussian
        kernel, one pair of components -- rather than by quadrature over
        the input."""
        return type(self.kernel) is _kr.Gaussian

    def _plain_covariance(self, x, y):
        """`covariance_matrix` between certain points, `[..., n, m]`: the
        kernel at the plain distance, the uncertain-input normalization
        being exactly one there (`_plain_distance`)."""
        return self.kernel.kernelize(_plain_distance(
            x, y, self.parameters["ranges"].get_value()))

    def _at_input_nodes(self, mean, var, points):
        """The node's own kernel between `points` and each location's input
        at the quadrature nodes, `[..., n, q, m]`."""
        nodes = _tf.constant(_input_nodes(int(self.parent.size)), _tf.float64)
        # the standard deviation with a finite gradient at zero, both
        # branches of a `where` being differentiated
        positive = var > 0.0
        sd = _tf.where(positive, _tf.sqrt(_tf.where(positive, var, 1.0)),
                       _tf.zeros_like(var))
        draws = mean[..., :, None, :] + sd[..., :, None, :] * nodes
        shape = _tf.shape(draws)
        flat = _tf.reshape(draws, _tf.concat(
            [shape[:-3], [shape[-3] * shape[-2]], shape[-1:]], 0))
        k = self._plain_covariance(flat, points)
        return _tf.reshape(k, _tf.concat(
            [_tf.shape(k)[:-2], shape[-3:-1], _tf.shape(k)[-1:]], 0))

    # whether the node's kernel is its one kernel, which the conditioned
    # second moment reads (`_conditioned_sums`, `_conditioned_kernel`); a
    # node combining kernels of its own does not say yet
    _CONDITIONED_SECOND_MOMENT = True

    # random features per node for the residual: the error of a residual's
    # covariance falls as one over their square root
    _FEATURES = 1024

    def _feature_kernel(self):
        # a node combining kernels of its own (`AdditiveGP`,
        # `MultiStructureGP`) keeps the gap, as the second moment does
        return self._READS_CHAIN and self._CONDITIONED_SECOND_MOMENT \
            and type(self.kernel) in (
            _kr.Gaussian, _kr.RationalQuadratic) + tuple(_KERNEL_MIXTURES)

    def _feature_count(self):
        """The most inducing points any expert holds, active or not: the
        basis must not change with the experts a call computes, or a
        prediction by expert would draw from another prior."""
        return max(int(n) for n in self.root.n_ip)

    def _takes_quadrature(self):
        """Whether the node reads an uncertain input through the
        conditioned quadrature, under the full variance."""
        return bool(self._READS_CHAIN and self._CONDITIONED_SECOND_MOMENT
                    and self.parent is not self.root)

    def _row_bytes(self):
        """The bytes a row of a prediction batch costs the node at its
        smallest chunk -- `_FEWEST_PER_CHUNK` nodes of the conditioned
        quadrature, or as many pathwise realizations, every expert at once
        as `_conditioned_sums` and `_pathwise_simulate` count them -- or 0
        where it reads a certain input and takes neither. What sizes a
        model's prediction batches (`VGPNetwork._prediction_rows`): a
        budget the floor overrules no longer bounds anything. On a GPU the
        experts are those a call computes -- the slots of a prediction by
        expert, or the active ones -- since the measured batches check the
        estimate there; elsewhere every expert, as before."""
        if not (_FULL_VARIANCE and self._takes_quadrature()):
            return 0
        m, d = self._feature_count(), int(self.parent.size)
        # by expert in 19 slots of 32 experts a GeoScape walk network took
        # batches of 24 rows, the fixed cost of a call then nearly all of a
        # batch's time (2026-10-27)
        slots = _slots_of(self.root)
        experts = len(self.root.n_ip) if not _gpu_visible() \
            else slots.size if slots is not None \
            else len(_active_experts(self.root))
        cost = _node_bytes(self.kernel) * m * d
        if self._node_free():
            # the closed forms hold about one node's arrays, and the bound's
            # pairs take their own rows a chunk at a time (`_pair_terms`)
            cost = cost // _FEWEST_PER_CHUNK
        if _pathwise() and self._feature_kernel():
            features = max(self._FEATURES, 2 * m) + 1
            cost = max(cost, _REALIZATION_BYTES * (m * d + self.size
                                                   * features))
        return _FEWEST_PER_CHUNK * experts * cost

    def _node_free(self):
        """Whether the node takes its moments over uncertain inducing points
        without nodes of the input: its own inducing points come through a
        GP node or a walk, and `GPOptions.deep_moments` is not the
        quadrature (`_deep_form`)."""
        return self._deep_form() != "quadrature" and any(
            isinstance(p, (_GPNode, GPWalk))
            for p in self.get_unique_parents())

    def _expert_row_bytes(self, one_expert=False):
        """The bytes a row of a prediction batch costs the node outside the
        quadrature (`_EXPERT_ELEMENT_BYTES`): its inducing points, times
        the width of its input and its own, for every expert it computes
        at once -- the slots, padded to the largest set, or every active
        expert; with `one_expert`, the largest one alone. Where it draws
        its realizations at a certain input from the shared prior draw
        (`_shared_prior_simulate`), also that draw's arrays: `[rows,
        features]` per expert for the residual and per expert and output
        for the draw, and the blend's per output."""
        slots = _slots_of(self.root)
        if one_expert:
            experts = 1
            points = max(int(m) for m in self.root.n_ip)
        elif slots is not None:
            experts = slots.size
            points = slots.size * max(int(m) for m in self.root.n_ip)
        else:
            active = _active_experts(self.root)
            experts = len(active)
            points = sum(int(self.root.n_ip[e]) for e in active)
        elements = points * (int(self.parent.size) + self.size)
        if _pathwise() and self._feature_kernel() \
                and not self._takes_quadrature():
            features = max(self._FEATURES, 2 * self._feature_count()) + 1
            elements += features * (experts * (self.size + 2)
                                    + 2 * self.size + 1)
        return _EXPERT_ELEMENT_BYTES * elements

    def _feature_basis(self, d, seed, count=0):
        """Random Fourier features of the node's kernel, as the expected
        kernel writes it -- `constant + sum_q w_q exp(-rate_q r²)` over the
        distance in ranges: `J / 2` frequencies on a tempered, stratified
        lattice with importance weights (`_lattice_frequencies`), each a
        cosine and a sine, and the constant a feature of its own.
        Frequencies `[J / 2, d]`, their weights `[J / 2]` and the
        constant's variance, fixed by the seed and the node's name. `J` is
        at least twice `count`, the most inducing points an expert holds,
        so that their features' Gram matrix has full rank
        (`_whitened_prior`)."""
        rates, weights, constant = _kernel_components(self.kernel)
        n_features = max(self._FEATURES, 2 * int(count))
        # every draw on Philox, named: `auto_select` picks another
        # generator under XLA, and a compiled prediction drew another basis
        frequencies, amplitudes = _lattice_frequencies(
            rates, weights, d, n_features // 2,
            [_node_seed(seed, "%s/%s" % (self.name, part))
             for part in ("strata", "lattice", "directions")])
        return frequencies, amplitudes, _tf.convert_to_tensor(constant,
                                                              _tf.float64)

    @staticmethod
    def _basis_size(basis):
        """The features a basis gives, the constant's included: `J + 1`."""
        return 2 * int(basis[0].shape[0]) + 1

    def _features(self, points, basis):
        """The features at `points` `[..., p, d]`, scaled by the ranges:
        `[..., p, J + 1]`, the last column the constant's."""
        scaled = points / _tf.reshape(
            self.parameters["ranges"].get_value(), [-1])
        return _feature_values(scaled, *basis)

    def _feature_draws(self, n_sim, seed):
        """The shared prior draw: the basis and the feature weights `w`
        `[size, J + 1, S]`, fixed by the seed and the node's name."""
        basis = self._feature_basis(int(self.parent.size), seed,
                                    self._feature_count())
        draws = _simulation_normals(
            [self.size, self._basis_size(basis), n_sim], seed,
            key="%s/feature_weights" % self.name)
        return basis, draws

    def _site_noise(self, groups, n_sim, seed):
        """`e`, standard normals `[..., size, m, S]` at the inducing points
        whose numbers in `_inducing_groups` are `groups` `[..., m]`: one
        draw per point of the input, so that two experts holding one point
        draw one value there, and from `_simulation_normals`, so that under
        `simulation_rule(True)` they are a Sobol set as the feature weights
        are."""
        count = int(_np.max(_inducing_groups(self.root))) + 1
        table = _tf.transpose(_simulation_normals(
            [self.size, count, n_sim], seed,
            key="%s/site_noise" % self.name), [1, 0, 2])  # [count, size, S]
        return _tf.einsum("...msS->...smS", _tf.gather(table, groups))

    def _slot_groups(self):
        """The active slots' inducing points' numbers in `_inducing_groups`,
        `[slots, m]`."""
        return _tf.gather(_tf.constant(_inducing_groups(self.root)),
                          _slots_of(self.root).ids)

    def _expert_groups(self, i):
        """Expert `i`'s inducing points' numbers in `_inducing_groups`,
        `[m]`."""
        return _tf.constant(
            _inducing_groups(self.root)[i, :self.root.n_ip[i]])

    def _update_parts(self, points, groups, chol, root_r, smooth_chol,
                      delta, basis, n_sim, seed, mask=None):
        """What the direct update reads at one expert's inducing points, or
        at every slot's at once: `points` `[..., m, d]` as the kernel reads
        them, `groups` their numbers in `_inducing_groups` `[..., m]` (the
        noise's key), `chol` and `smooth_chol` the Cholesky factors `L` of
        `K` and of `K + D`, `root_r` the whitened root `R` (`R Rᵀ = K^-1 -
        (K + D)^-1`), `delta` `[..., size, m]`.

        Returns `L^-1 Phi(Z)` `[..., m, J + 1]` and `Rᵀ Phi(Z)` `[...,
        size, m, J + 1]` -- the update's coefficients on `w` are `k K^-1
        Phi(Z) = (k L^-T)(L^-1 Phi(Z))` and `k (K^-1 - (K + D)^-1) Phi(Z)
        = (k R)(Rᵀ Phi(Z))`, every factor bounded whatever the conditioning
        of K (the features nearly reproduce it, so `L^-1 Phi(Z)` has nearly
        orthonormal rows; `|k L^-T|² = k K^-1 kᵀ <= 1`), where `K^-1
        Phi(Z)` grows with it and lost the residual its products cancel
        down to in single precision -- then `(K + D)^-1 D^½` `[..., size, m,
        m]`, `(K + D)^-1 D^½ e` `[..., size, m, S]`, `e` one draw per point
        of the input (`_site_noise`), and the features `Phi(Z)`. A masked
        point's row is zero."""
        phi_z = self._features(points, basis)
        kept = delta > 0.0
        root_d = _tf.where(kept, _tf.sqrt(_tf.where(kept, delta, 1.0)),
                           _tf.zeros_like(delta))
        if mask is not None:
            phi_z = phi_z * mask[..., None]
            root_d = root_d * mask[..., None, :]
        noise = self._site_noise(groups, n_sim, seed)
        whitened = _tf.linalg.triangular_solve(chol, phi_z, lower=True)
        rooted = _tf.matmul(root_r, phi_z[..., None, :, :], transpose_a=True)
        noise_map = _tf.linalg.cholesky_solve(smooth_chol,
                                              _tf.linalg.diag(root_d))
        return (whitened, rooted, noise_map, _tf.matmul(noise_map, noise),
                phi_z)

    def _field_coefficients(self, n_sim, seed):
        """The realizations of this node as functions, for a walk riding
        them: per expert -- or for every slot at once -- the coefficients
        `alpha - (K + D)^-1 [Phi(Z) w + D^½ e]` `[..., size, m, S]` its
        inducing points' kernel takes, so that realization `s` at `x` is
        `k(x, Z) c_s + phi(x) w_s + bias` (`_shared_prior_simulate`'s, but
        for its rescale), with the basis and the feature weights `w`."""
        basis, draws = self._feature_draws(n_sim, seed)
        slots = _slots_of(self.root)
        def coefficients(alpha, smooth_chol, parts):
            # `(K + D)^-1 Phi(Z)` solved directly: the walk reads it in
            # double, and the difference of the two halves would cost the
            # conditioning of K rather than of K + D
            *_, noise, phi_z = parts
            conditioned = _tf.linalg.cholesky_solve(
                smooth_chol, _tf.broadcast_to(
                    phi_z[..., None, :, :], _tf.concat(
                        [_tf.shape(smooth_chol)[:-1], _tf.shape(phi_z)[-1:]],
                        0)))
            return alpha - _tf.einsum("...smj,sjS->...smS", conditioned,
                                      draws) - noise

        if slots is not None:
            points, _ = _slot_points(self.parent)
            mask = _slot_mask(self.root)
            outer = mask[:, None, :, None] * mask[:, None, None, :]
            return coefficients(
                self.slots_alpha, self.slots_cov_smooth_chol,
                self._update_parts(
                    points, self._slot_groups(), self.slots_cov_chol,
                    self.slots_chol_r * outer, self.slots_cov_smooth_chol,
                    self.slots_delta, basis, n_sim, seed, mask)), \
                basis, draws
        ids = _active_experts(self.root)
        ips, _ = self._parent_points(ids)
        coefs = []
        for p, i in enumerate(ids):
            coefs.append(coefficients(
                self.alpha[p], self.cov_smooth_chol[p], self._update_parts(
                    ips[p], self._expert_groups(i), self.cov_chol[p],
                    self.chol_r[p], self.cov_smooth_chol[p],
                    self.parameters["delta_%d" % i].get_value(), basis,
                    n_sim, seed)))
        return coefs, basis, draws

    @staticmethod
    def _whitened_prior(phi_z, mask=None):
        """`G^-1 Phi(Z)`, `G` the Cholesky of the features' Gram matrix at
        the inducing points, `[..., m, J + 1]`: with `w` the prior draw's
        feature weights, `G^-1 Phi(Z) w` is exactly standard whatever the
        features, and `L G^-1 Phi(Z) w` has covariance K exactly. A padded
        point's row is zero."""
        if mask is not None:
            phi_z = phi_z * mask[..., None]
        gram = _tf.matmul(phi_z, phi_z, transpose_b=True)
        eye = _tf.eye(_tf.shape(phi_z)[-2], dtype=_tf.float64)
        if mask is not None:
            gram = gram + _tf.linalg.diag(1.0 - mask)
        return _tf.linalg.triangular_solve(
            _tf.linalg.cholesky(gram + 1e-9 * eye), phi_z, lower=True)

    def _shared_prior_simulate(self, n_sim, seed):
        """Realizations at a certain input, every expert's from one prior
        draw `f = phi(·) w`.

        Each expert's realization is Matheron's update of the prior draw on
        its own pseudo-observations, whose noise is its variational
        variance `D`: `mu + f(x) - k (K + D)^-1 [f(Z) + D^½ e]`, written
        through the Cholesky factors of `K + D` and `K`, never an inverse,
        and exact for the expert's posterior whatever the features, but for
        their error in the prior's own covariance. `e` is one draw per
        number in `_inducing_groups` (`_site_noise`, following the
        simulation rule as `w` does), so experts holding one point draw one
        value there. The smooth part -- the realization less the prior
        draw's residual `f(x) - k K^-1 f(Z)` -- is a function of the
        inducing values alone. The experts are blended by their weights,
        and the blend -- linear in `w` and `e`, so of a variance known
        exactly -- rescaled to the variance the moments report. Under
        `smooth_draws` the realizations without the residual, scaled alike.
        `[size, n, S]`.

        Until 0.12.2 an expert drew its inducing values through the
        features whitened at its inducing points (`_whitened_prior`, still
        `_pathwise_simulate`'s at uncertain inducing points), exact for the
        values but not the `f(Z)` the residual subtracts: neighbouring
        locations' increments carried the wrong variance near the inducing
        points, by 38-50% a quarter of a range apart (`docs/benchmarks/shared_prior_increments.py`)."""
        key = None
        if _ONCE is not None:
            # one computation serves the realizations and the prediction's
            # smooth pass, as the pathwise draw's does
            key = (id(self), "shared prior", n_sim) + tuple(
                _key_part(v) for v in seed)
            if key in _ONCE:
                full, smooth = _ONCE[key][0]
                return smooth if _SMOOTH_DRAWS else full
        x = self._residual_state
        cov_cross, mu, weights = self._swept()
        w_var = self._moment_state[2]
        with _tf.name_scope("gp_shared_prior_simulation"):
            slots = _slots_of(self.root)
            basis, draws = self._feature_draws(n_sim, seed)
            phi_x = self._features(x, basis)                  # [n, J + 1]

            def coefficients(k, points, groups, chol, root_r, smooth_chol,
                             delta, mask=None):
                """The realization's coefficients on `w` -- the smooth
                part `(k R)(Rᵀ Phi(Z))` and the residual `phi(x) - (k
                L^-T)(L^-1 Phi(Z))` (`_update_parts`) -- its coefficients
                on `e`, `-k (K + D)^-1 D^½`, and its part in `e` itself."""
                whitened, rooted, noise_map, noise, _ = self._update_parts(
                    points, groups, chol, root_r, smooth_chol, delta, basis,
                    n_sim, seed, mask)
                white = _tf.linalg.triangular_solve(
                    chol, _tf.linalg.matrix_transpose(k), lower=True)
                residual = phi_x - _tf.matmul(white, whitened,
                                              transpose_a=True)
                drawn = _tf.einsum(
                    "...sni,...sij->...snj",
                    _tf.einsum("...nm,...smi->...sni", k, root_r), rooted)
                return (drawn, residual,
                        -_tf.einsum("...nm,...smi->...sni", k, noise_map),
                        -_tf.einsum("...nm,...smS->...snS", k, noise))

            groups = _inducing_groups(self.root)
            if slots is not None:
                ips, _ = _slot_points(self.parent)
                pmask = _slot_mask(self.root)
                outer = pmask[:, None, :, None] * pmask[:, None, None, :]
                drawn, residual, on_e, sampled = coefficients(
                    cov_cross, ips, self._slot_groups(), self.slots_cov_chol,
                    self.slots_chol_r * outer, self.slots_cov_smooth_chol,
                    self.slots_delta, pmask)
                mean = _tf.reduce_sum(mu[..., 0] * weights, 0)
                smooth = _tf.einsum("psn,psnj->snj", weights, drawn)
                total = smooth + _tf.einsum("psn,pnj->snj", weights,
                                            residual)
                noise = _tf.einsum("psn,psnS->snS", weights, sampled)
                # [p, s, n, m] -> [s, n, p * m], the points in slot order
                on_e = _tf.reshape(
                    _tf.transpose(weights[..., None] * on_e, [1, 2, 0, 3]),
                    _tf.concat([_tf.shape(on_e)[1:3], [-1]], 0))
                count = int(pmask.shape[0]) * int(pmask.shape[1])
                held = _noise_held(on_e, _compact_groups(_tf.reshape(
                    self._slot_groups(), [-1])), count)
            else:
                ids = _active_experts(self.root)
                ips, _ = self._parent_points(ids)
                mean = smooth = total = noise = 0.0
                on_e = []
                for p, i in enumerate(ids):
                    drawn, residual, coefs, sampled = coefficients(
                        cov_cross[p], ips[p], self._expert_groups(i),
                        self.cov_chol[p], self.chol_r[p],
                        self.cov_smooth_chol[p],
                        self.parameters["delta_%d" % i].get_value())
                    w = weights[p][..., None]
                    mean = mean + mu[p][..., 0] * weights[p]
                    smooth = smooth + drawn * w
                    total = total + (drawn + residual[None]) * w
                    noise = noise + sampled * w
                    on_e.append(coefs * w)
                # which of the experts' points are one, known when traced
                _, segments = _np.unique(_np.concatenate(
                    [groups[i, :self.root.n_ip[i]] for i in ids]),
                    return_inverse=True)
                held = _noise_held(_tf.concat(on_e, axis=-1),
                                  _np.reshape(segments, [-1]),
                                  int(_np.max(segments)) + 1)
            # each part rescaled to its own variance: the whole to what the
            # moments report, the smooth part to that less the residual's
            # (`_own_noise`), so that the smooth realizations and the
            # residual integrated beside them add up to the whole exactly
            own = self._own_noise if self._own_noise is not None \
                else _tf.zeros_like(w_var)

            def scaled(part, variance):
                factor = _residual_scale(
                    variance, _tf.reduce_sum(part ** 2, -1) + held)
                return mean[..., None] + factor[..., None] * (_tf.einsum(
                    "snj,sjS->snS", part, draws) + noise)

            full = scaled(total, w_var)
            smooth = scaled(smooth, _tf.maximum(w_var - own, 0.0))
            if key is not None:
                _ONCE[key] = ((full, smooth), (), {})
            return smooth if _SMOOTH_DRAWS else full

    def _certain_gap(self, cov_cross, var, weights):
        if _slots_of(self.root) is not None:
            seen = _held(cov_cross, self.slots_chol_r)
            return _tf.reduce_sum(_tf.maximum(var - seen, 0.0)
                                  * _variance_weights(weights), 0)
        seen = _tf.stack([_held(k, r) for k, r
                          in zip(cov_cross, self.chol_r)], axis=0)
        return _tf.reduce_sum(_tf.maximum(var - seen, 0.0)
                              * _variance_weights(weights), 0)

    # realizations a chunk of `_pathwise_simulate` draws: None for the
    # memory budget's choice (`_chunk_of`), a number to force it; its
    # arrays are `[..., n, chunk, m, d]` and `[..., size, n, chunk, J + 1]`
    _REALIZATIONS_PER_CHUNK = None

    def _pathwise_simulate(self, n_sim, seed):
        """Realizations through the parent's: realization `s` at the
        parent's realization `s` (paired with the parent's own), plus the
        variance those leave out as noise keyed by location; the inducing
        inputs conditioned on the draw; each expert's realization `k alpha +
        bias` plus its draw and residual from one shared prior draw --
        Matheron's update where the inducing points are certain, as
        `_shared_prior_simulate` writes it, so that a zero variance draws
        what a certain input draws; the whitened prior where they are not,
        the damped features at the inducing points; blended over the
        experts and rescaled,
        draw by draw, to the conditional variance `max(1 - k (K + D)^-1 kᵀ,
        0)` blended alike -- or, where the expert's inducing points are
        uncertain and `GPOptions.deep_moments` is a closed form, to the
        residual that form reports (`_deep_moments`), the same for every
        draw. The ensemble then
        carries the variance the second moment reports. Every random number
        is drawn first, as the other nodes draw them; the realizations are
        then computed a chunk at a time in both passes (`_chunked_map`),
        memory going with the chunk."""
        coords, chain, weights, w_mu, w_var, x, x_var, left = \
            self._path_state
        key = None
        if _ONCE is not None:
            # one draw serves the realizations and the prediction's smooth
            # pass: the smooth realizations are this draw less its residual,
            # never a fresh draw at the parent's smooth realizations
            key = (id(self), "pathwise", n_sim) + tuple(
                _key_part(v) for v in seed)
            if key in _ONCE:
                full, smooth = _ONCE[key][0]
                return smooth if _SMOOTH_DRAWS else full
        with _tf.name_scope("gp_pathwise_simulation"):
            h = _tf.transpose(self.parent.simulate(n_sim, seed),
                              [1, 2, 0])                       # [n, S, d]
            gap = self.parent._realization_gap
            if gap is not None:
                d = int(self.parent.size)
                noise = _tf.reshape(_location_normals(
                    coords, d * n_sim, seed, "%s/input" % self.name),
                    [-1, n_sim, d])
                h = h + _tf.sqrt(_tf.maximum(_tf.transpose(gap), 0.0)
                                 )[:, None, :] * noise
            # the parent's realization standardized against its blended
            # moments: each expert reads it rescaled to its own view of the
            # parent (its chain's mean and variance), so that every expert's
            # input has the marginal its moments were taken over -- read
            # whole by every expert, the blended realization put the experts'
            # means off on three experts of the folded section
            positive = x_var > 0.0
            scale = _tf.where(positive, _tf.sqrt(_tf.where(positive, x_var,
                                                           1.0)), 1.0)
            z = _tf.where(positive[:, None, :],
                          (h - x[:, None, :]) / scale[:, None, :], 0.0)
            # one prior draw for every expert: one basis for the node,
            # feature weights per realization
            slots = _slots_of(self.root)
            basis = self._feature_basis(int(self.parent.size), seed,
                                        self._feature_count())
            frequencies, amplitudes, constant = basis
            n_features = self._basis_size(basis)
            fweights = _simulation_normals(
                [self.size, n_features, n_sim], seed,
                key="%s/feature_weights" % self.name)
            ranges = _tf.reshape(self.parameters["ranges"].get_value(), [-1])
            omega, kweights, _ = _kernel_components(self.kernel)
            rational = type(self.kernel) is _kr.RationalQuadratic
            r2 = self.parameters["ranges"].get_value() ** 2

            def damped_features(points, points_var):
                """The features at uncertain inducing points, each averaged
                over the point's own spread: `exp(-½ ωᵀ diag(v / r²) ω)`
                times the feature at its mean; `[..., m, J + 1]`."""
                return _feature_values(
                    points / ranges, frequencies, amplitudes, constant,
                    None if points_var is None else points_var / ranges ** 2)

            def chain_parts(e, points, points_var):
                var = e.variance if e.variance is not None \
                    else _tf.zeros_like(e.mean)
                spread = points_var if points_var is not None \
                    else _tf.zeros_like(points)
                # certain inducing points (a `GaussianInput`'s) are
                # uncorrelated with the input: no conditioning
                cov = e.covariance if e.covariance is not None \
                    else _tf.zeros_like(e.mean)[..., :, None, :] \
                    * _tf.zeros_like(points)[..., None, :, :]
                return [e.mean, var, cov, points, spread]

            # certain inducing points (an input's, or computed from it
            # alone) take Matheron's update, as at a certain input
            # (`_shared_prior_simulate`): the same realizations where the
            # input's variance is zero; uncertain ones (a GP reading a GP)
            # keep the whitened prior, the update untested there
            direct = all(e.covariance is None for e in chain)

            def prior_parts(points, points_var, root_r, chol, mask=None,
                            update=None):
                """What the draw multiplies `k` by, once, `[..., size + 1,
                m, J + 1]`: under the whitened prior `R G^-1 Phi(Z)` for
                each output and `L^-T G^-1 Phi(Z)` after them -- the
                inducing draw and the prior's projection in one product,
                where solving the triangle for every row's `k` cost a
                quarter of the draw; under the update (`update`: the
                points' groups, `chol(K + D)` and `D`) the bounded factors
                `L^-1 Phi(Z)` `[..., m, J + 1]`, then `Rᵀ Phi(Z)`, `-(K +
                D)^-1 D^½`, `-(K + D)^-1 D^½ e`, `R` and `L`, what the
                draw's products, the noise's part and the smooth part's
                variance read (`_update_parts`)."""
                if update is not None:
                    groups, smooth_chol, delta = update
                    whitened, rooted, noise_map, noise, _ = \
                        self._update_parts(points, groups, chol, root_r,
                                           smooth_chol, delta, basis, n_sim,
                                           seed, mask)
                    return [whitened, rooted, -noise_map, -noise, root_r,
                            chol]
                prior = self._whitened_prior(
                    damped_features(points, points_var), mask)
                projection = _tf.linalg.triangular_solve(
                    chol, prior, lower=True, adjoint=True)
                return [_tf.concat([
                    _tf.matmul(root_r, prior[..., None, :, :]),
                    projection[..., None, :, :]], axis=-3)]

            if slots is not None:
                ips, ipvs = _slot_points(self.parent)
                pmask = _slot_mask(self.root)
                outer = pmask[:, None, :, None] * pmask[:, None, None, :]
                parts = prior_parts(
                    ips, ipvs, self.slots_chol_r * outer, self.slots_cov_chol,
                    pmask, (self._slot_groups(), self.slots_cov_smooth_chol,
                            self.slots_delta) if direct else None)
                groups = [chain_parts(chain[0], ips, ipvs) + [
                    self.slots_cov_smooth_inv * outer] + parts[:1]
                    + [self.slots_alpha[..., 0],
                       self.slots_bias[:, None, None, None], pmask, weights,
                       left] + parts[1:]]
                frees = [chain[0].covariance is not None]
                if direct:
                    # the noise's coefficients `[size, n, c, slots * m]`,
                    # the points in slot order
                    segments = _compact_groups(_tf.reshape(
                        self._slot_groups(), [-1]))
                    n_points = int(pmask.shape[0]) * int(pmask.shape[1])
            else:
                ids = _active_experts(self.root)
                ips, ipvs = self._parent_points(ids)
                groups = []
                for p, i in enumerate(ids):
                    parts = prior_parts(
                        ips[p], ipvs[p], self.chol_r[p], self.cov_chol[p],
                        update=(self._expert_groups(i),
                                self.cov_smooth_chol[p],
                                self.parameters["delta_%d" % i].get_value())
                        if direct else None)
                    groups.append(
                        chain_parts(chain[p], ips[p], ipvs[p])
                        + [self.cov_smooth_inv[p]] + parts[:1]
                        + [self.alpha[p][..., 0],
                           _tf.reshape(
                               self.parameters["bias_%d" % i].get_value(),
                               [1, 1, 1]),
                           _tf.ones([int(self.root.n_ip[i])], _tf.float64),
                           weights[p], left[p]] + parts[1:])
                frees = [chain[p].covariance is not None
                         for p in range(len(ids))]
                if direct:
                    # which of the experts' points are one, known when
                    # traced
                    numbers = _inducing_groups(self.root)
                    _, segments = _np.unique(_np.concatenate(
                        [numbers[i, :self.root.n_ip[i]] for i in ids]),
                        return_inverse=True)
                    segments = _np.reshape(segments, [-1])
                    n_points = int(_np.max(segments)) + 1
            # the closed forms' residual is one for every draw
            frees = [f and self._deep_form() != "quadrature" for f in frees]
            per_group = len(groups[0])
            sliced = slots is not None

            lead = 1
            for dim in z.shape[:-3] if sliced else ():
                lead *= _static(dim, 1)
            if sliced:
                lead *= int(_slot_mask(self.root).shape[0])
            # the features' arrays, `[.., n, c, J + 1]`, in the quadrature's
            # precision (`GPOptions.quadrature_precision`), read at trace time
            features = _QUADRATURE_DTYPE
            m_max = max(int(m) for m in self.root.n_ip)
            per_draw = _REALIZATION_BYTES * lead * len(groups) * _static(
                z.shape[0], _QUADRATURE_ROWS) * (
                m_max * int(self.parent.size)
                + self.size * n_features
                * (0.5 if features == _tf.float32 else 1.0)
                # the noise's coefficients, `k R` and `k L^-T`
                + ((2 * self.size + 1) * m_max if direct else 0))
            chunk = _chunk_of(n_sim, per_draw, self._REALIZATIONS_PER_CHUNK)
            n_chunks = n_sim // chunk

            def draw(c, z, fweights, frequencies, amplitudes, ranges,
                     constant, r2, omega, kweights, *flat):
                # a gather of a static count, not a slice from a traced
                # start: under XLA the slice's size is only bounded, by
                # every realization, and the loop's TensorArray refused
                # the bound against the chunk it was given
                taken = c * chunk + _tf.range(chunk)
                z_c = _tf.gather(z, taken, axis=1)
                if sliced:
                    z_c = z_c[None]
                sims = smooth = resid = target = smooth_target = 0.0
                noise_value = 0.0
                noise_coefs = []
                w_c = _tf.gather(fweights, taken, axis=-1)  # [size, J + 1, c]
                for g in range(len(groups)):
                    (mean, var, cov, points, spread, smooth_inv, joined,
                     alpha, bias, mask, w, residual) = \
                        flat[g * per_group:g * per_group + 12]
                    # the standard deviation with a finite gradient at zero
                    held = var > 0.0
                    sd = _tf.where(held, _tf.sqrt(_tf.where(held, var, 1.0)),
                                   _tf.zeros_like(var))
                    h_e = mean[..., :, None, :] + sd[..., :, None, :] * z_c
                    k = _conditioned_kernel(
                        h_e, mean, var, cov, points,
                        spread, r2, omega, kweights, constant, rational) \
                        * mask[..., None, None, :]          # [.., n, c, m]
                    part = _tf.einsum("...nSm,...sm->...snS", k, alpha) \
                        + bias
                    if frees[g]:
                        conditional = _tf.broadcast_to(residual[..., None],
                                                       _tf.shape(part))
                    else:
                        ksk = _tf.einsum("...nSi,...sij,...nSj->...snS", k,
                                         smooth_inv, k)
                        conditional = _tf.maximum(1.0 - ksk, 0.0)
                    if direct:
                        rooted, noise_map, noise, root_r, chol = \
                            flat[g * per_group + 12:(g + 1) * per_group]
                        # `k R` and `k L^-T`, in double: every product the
                        # features take is then of bounded factors
                        # (`_update_parts`)
                        k_r = _tf.einsum("...nSm,...smi->...snSi", k, root_r)
                        k_rows = _tf.reshape(k, _tf.concat(
                            [_tf.shape(k)[:-3], [-1, _tf.shape(k)[-1]]], 0))
                        k_l = _tf.reshape(_tf.linalg.matrix_transpose(
                            _tf.linalg.triangular_solve(
                                chol, _tf.linalg.matrix_transpose(k_rows),
                                lower=True)), _tf.shape(k))
                        drawn = _tf.einsum(
                            "...snSi,...sij->...snSj", _tf.cast(k_r, features),
                            _tf.cast(rooted, features))
                        projection = _tf.einsum(
                            "...nSi,...ij->...nSj", _tf.cast(k_l, features),
                            _tf.cast(joined, features))
                    else:
                        # the expert's draw of its inducing values from the
                        # shared prior, `k R G^-1 Phi(Z) w` as coefficients
                        # of w, and the prior draw's projection on the
                        # inducing points, `k L^-T G^-1 Phi(Z)`, in one
                        # product
                        # [.., size + 1, n, c, J + 1]
                        product = _tf.einsum(
                            "...nSm,...smj->...snSj", _tf.cast(k, features),
                            _tf.cast(joined, features))
                        drawn = product[..., :-1, :, :, :]
                        projection = product[..., -1, :, :, :]
                    # the residual: the prior draw at the realized input
                    # less that projection
                    phi_h = _feature_values(h_e / ranges, frequencies,
                                            amplitudes, constant,
                                            dtype=features)
                    # the projection carries the slots `k` does, where the
                    # input's mean (a `GaussianInput`'s) may not
                    res = phi_h - projection
                    if direct:
                        # the update's noise at the inducing points: its
                        # coefficients on `e` and its value
                        on_e = _tf.einsum("...nSm,...smi->...snSi", k,
                                          noise_map)
                        value = _tf.einsum("...nSm,...smS->...snS", k,
                                           _tf.gather(noise, taken, axis=-1))
                        # the smooth part's own variance: the conditional
                        # less the residual's, `max(conditional - |k R|²,
                        # 0)`
                        seen = _tf.minimum(conditional,
                                           _tf.reduce_sum(k_r ** 2, -1))
                    else:
                        # the same, the rows of `G^-1 Phi` orthonormal, so
                        # that `|k R|²` is the drawn coefficients' squared
                        # norm
                        seen = _tf.minimum(conditional, _tf.cast(
                            _tf.reduce_sum(drawn ** 2, -1), _tf.float64))
                    wv = w[..., None]                     # [.., size, n, 1]
                    part = part * wv
                    conditional = conditional * wv
                    seen = seen * wv
                    wf = _tf.cast(wv[..., None], features)
                    drawn = drawn * wf
                    res = res[..., None, :, :, :] * wf
                    if direct:
                        on_e = on_e * wv[..., None]
                        value = value * wv
                    if sliced:
                        part = _tf.reduce_sum(part, 0)
                        conditional = _tf.reduce_sum(conditional, 0)
                        seen = _tf.reduce_sum(seen, 0)
                        drawn = _tf.reduce_sum(drawn, 0)
                        res = _tf.reduce_sum(res, 0)
                        if direct:
                            value = _tf.reduce_sum(value, 0)
                            # [p, size, n, c, m] -> [size, n, c, p * m]
                            on_e = _tf.reshape(
                                _tf.transpose(on_e, [1, 2, 3, 0, 4]),
                                _tf.concat([_tf.shape(on_e)[1:4], [-1]], 0))
                    if direct:
                        noise_value = noise_value + value
                        noise_coefs.append(on_e)
                    sims, target = sims + part, target + conditional
                    smooth_target = smooth_target + seen
                    smooth, resid = smooth + drawn, resid + res
                # the blend, linear in w, rescaled draw by draw to the
                # blended conditional variance, and its smooth part to that
                # less the residual's, so the two differ by what the
                # prediction integrates (`own`)
                # the features' sums and products in their precision, the
                # rescale and the realizations in double
                total = smooth + resid
                w_f = _tf.cast(w_c, features)

                def norm(x):
                    return _tf.cast(_tf.reduce_sum(x ** 2, -1), _tf.float64)

                def along(x):
                    return _tf.cast(_tf.einsum("snSj,sjS->snS", x, w_f),
                                    _tf.float64)

                if direct:
                    # the noise's part, linear in `e`: its variance known
                    # exactly over the points the experts share
                    held = _noise_held(_tf.concat(noise_coefs, axis=-1),
                                       segments, n_points)
                    factor = _residual_scale(target, norm(total) + held)
                    full = sims + factor * (along(total) + noise_value)
                    factor = _residual_scale(smooth_target,
                                             norm(smooth) + held)
                    smooth = sims + factor * (along(smooth) + noise_value)
                else:
                    factor = _residual_scale(target, norm(total))
                    full = sims + factor * along(total)
                    factor = _residual_scale(smooth_target, norm(smooth))
                    smooth = sims + factor * along(smooth)
                # [c, 2, size, n]: the realization and its smooth part
                return _tf.transpose(_tf.stack([full, smooth]), [3, 0, 1, 2])

            flat = [x for group in groups for x in group]
            out = _chunked_map(
                draw, [z, fweights, frequencies, amplitudes, ranges,
                       constant, r2, omega, kweights] + flat, n_chunks)
            full = _tf.transpose(out[:, 0], [1, 2, 0])
            smooth = _tf.transpose(out[:, 1], [1, 2, 0])
            if key is not None:
                _ONCE[key] = ((full, smooth), (), {})
            return smooth if _SMOOTH_DRAWS else full

    # nodes of the input a chunk of the conditioned quadrature takes: None
    # for the memory budget's choice (`_chunk_of`), a number to force it
    _NODES_PER_CHUNK = None

    def _conditioned_sums(self, mean, var, cov, points, points_var,
                          smooth_inv, alpha, root_r=None):
        """The conditioned quadrature's sums over the nodes of the input,
        a chunk of nodes at a time (`_chunked_sums`): of `k`, `[..., n,
        m]`; of `k (K + D)^-1 kᵀ`, of `f = k alpha`, of `f²` and of the
        conditional variance `max(1 - k (K + D)^-1 kᵀ, 0)`, `[..., size,
        n]`; and with `root_r` of `g = k R`, `[..., size, n, m]`, and of
        `|g|²`. `k` is the kernel at each node, the points conditioned
        on it (`_at_input_nodes`)."""
        d = int(self.parent.size)
        nodes, node_weights = _input_rule(d)
        # a chunk as large as the memory budget holds: every array a node
        # makes is `[..., n, m, d]`
        lead = 1
        for dim in mean.shape[:-2]:
            lead *= _static(dim, 1)
        per_node = _node_bytes(self.kernel) * lead * _static(
            mean.shape[-2], _QUADRATURE_ROWS) * _static(
            points.shape[-2], 1) * d
        if len(mean.shape) == 2:
            # one call per expert, independent branches of one graph that
            # TensorFlow may run together: the budget is theirs to share (a
            # slot axis counts its experts in `lead`); on GeoScape's network
            # 32 experts' quadratures, each within the budget, ran out of a
            # 24 GB device together
            per_node *= len(_active_experts(self.root))
        chunk = _chunk_of(len(nodes), per_node, self._NODES_PER_CHUNK)
        n_chunks = len(nodes) // chunk
        nodes = _tf.constant(nodes.reshape(n_chunks, chunk, -1), _tf.float64)
        node_weights = None if node_weights is None else _tf.constant(
            node_weights.reshape(n_chunks, chunk), _tf.float64)
        omega, weights, constant = _kernel_components(self.kernel)
        rational = type(self.kernel) is _kr.RationalQuadratic
        if points_var is None:
            points_var = _tf.zeros_like(points)
        with_root = root_r is not None

        def kernel_at(c, mean, var, cov, points, points_var, r2, omega,
                      weights):
            positive = var > 0.0
            sd = _tf.where(positive, _tf.sqrt(_tf.where(positive, var, 1.0)),
                           _tf.zeros_like(var))
            # new axes by `expand_dims`, whose gradient is a reshape: a
            # `[..., None, ...]` slice is a strided slice, whose gradient
            # writes a tensor of the whole shape on every chunk
            gain = _tf.math.divide_no_nan(cov, _tf.expand_dims(var, -2))
            step = _tf.expand_dims(sd, -2) * _tf.gather(nodes, c)  # [.., n, q, d]
            offset = _tf.expand_dims(mean, -2) - _tf.expand_dims(points, -3)
            left = _tf.expand_dims(_tf.maximum(
                _tf.expand_dims(points_var, -3) - gain * cov, 0.0), -3)
            if _QUADRATURE_DTYPE != _tf.float64 and not rational:
                # the `[.., n, q, m, d]` arrays in single precision, from
                # parts taken in double and scaled by the ranges first
                ranges = _tf.sqrt(r2)
                offset_s, step_s, gain_s, v, omega_s, weights_s = _lowered(
                    _tf.expand_dims(offset / ranges, -3),
                    _tf.expand_dims(step / ranges, -2),
                    _tf.expand_dims(gain, -3), left / r2, omega, weights)
                dif = offset_s + step_s * (1.0 - gain_s)
                return _tf.cast(_mixture_sum(
                    omega_s, weights_s, _tf.cast(constant, _QUADRATURE_DTYPE),
                    dif ** 2, v), _tf.float64)
            dif = _tf.expand_dims(offset, -3) + _tf.expand_dims(step, -2) \
                * (1.0 - _tf.expand_dims(gain, -3))
            dif2 = dif ** 2 / r2
            v = left / r2
            if rational:
                return _mixture_terms(omega, weights, constant, dif2, v,
                                      None, None, False)[0]
            return _mixture_sum(omega, weights, constant, dif2, v)

        def weighted(c, x, axis):
            """The sum over a chunk's nodes, each by its weight."""
            if node_weights is None:
                return _tf.reduce_sum(x, axis)
            w = _tf.gather(node_weights, c)
            shape = [-1] + [1] * (-axis - 1)
            return _tf.reduce_sum(x * _tf.reshape(w, shape), axis)

        def sums(c, mean, var, cov, points, points_var, smooth_inv, alpha,
                 r2, omega, weights):
            k = kernel_at(c, mean, var, cov, points, points_var, r2, omega,
                          weights)                          # [..., n, q, m]
            ksk = _tf.einsum("...nqi,...sij,...nqj->...snq", k, smooth_inv,
                             k)
            f = _tf.einsum("...nqm,...sm->...snq", k, alpha[..., 0])
            return (weighted(c, k, -2), weighted(c, ksk, -1),
                    weighted(c, f, -1), weighted(c, f ** 2, -1),
                    weighted(c, _tf.maximum(1.0 - ksk, 0.0), -1))

        def root_sums(c, mean, var, cov, points, points_var, r2, omega,
                      weights, root_r, smooth_inv):
            k = kernel_at(c, mean, var, cov, points, points_var, r2, omega,
                          weights)
            g = _tf.einsum("...nqm,...smj->...snqj", k, root_r)
            kr = _tf.reduce_sum(g ** 2, -1)
            ksk = _tf.einsum("...nqi,...sij,...nqj->...snq", k, smooth_inv,
                             k)
            # what each node's realization adds past its draw of the
            # inducing values: the residual's variance, `own`
            rest = _tf.maximum(_tf.maximum(1.0 - ksk, 0.0) - kr, 0.0)
            return (weighted(c, g, -2), weighted(c, kr, -1),
                    weighted(c, rest, -1))

        r2 = self.parameters["ranges"].get_value() ** 2
        out = _chunked_sums(sums, [mean, var, cov, points, points_var,
                                   smooth_inv, alpha, r2, omega, weights],
                            n_chunks)
        if with_root:
            # a call of its own, so that training, which never reads the
            # jitter, leaves it out of the graph
            out = out + _chunked_sums(
                root_sums, [mean, var, cov, points, points_var, r2, omega,
                            weights, root_r, smooth_inv], n_chunks)
        # the sums divide by the count of equal-weight nodes; weighted
        # nodes sum to one already
        return out, (n_chunks * chunk if node_weights is None else 1.0)

    def _second_moments(self, mean, var, points, weights):
        """`sum_ij W_kij E[k(x, z_i) k(x, z_j)]`, `[..., k, n]`, for each
        stack `W` in the list `weights`: see `_second_moment`."""
        return _second_moment(self._kernel_items(), mean, var, points,
                              weights)

    # whether `GPOptions.deep_moments="bound"` has a closed form for the
    # node; `AdditiveGP` averages its kernels over the dimensions where the
    # closed form multiplies them, and keeps the quadrature
    _CLOSED_BOUND = True

    def _deep_form(self):
        """The form the node takes its moments by where its own inducing
        points are uncertain: `GPOptions.deep_moments`, or the quadrature
        where `"bound"` has no closed form for the node -- the rational
        quadratic kernel, whose components move with a trained parameter,
        and `AdditiveGP`."""
        return self._form_for(_DEEP_MOMENTS)

    def _form_for(self, form):
        """`_deep_form` under the option `form`."""
        if form == "bound" and not (
                self._CLOSED_BOUND
                and (type(self.kernel) is _kr.Gaussian
                     or type(self.kernel) in _KERNEL_MIXTURES)):
            return "quadrature"
        return form

    def _deep_moments(self, mean, var, cov, points, points_var, points_cov,
                      smooth_inv, alpha, offset, cov_cross, root_r):
        """`_mixture_moments` over uncertain inducing points without nodes:
        the variance, the explained variance, the latent jitter and the
        residual's variance, `[..., size, n]` each, by the form in force.

        Given the input `h`, the inducing points are Gaussian about `z + g
        (h - m)`, `g = cov / var` the gain, with what is left of their
        variance, and the kernel averaged over them, `k_q(h)`, is taken to
        first order about the mean, `k_m + (h - m) a` with `a = (1 - g)
        dk_m / dh`. Under `"hinge"` the conditional variance `X = 1 - k_q B
        k_qᵀ` is then quadratic in `h`; its mean and variance are taken and
        `E max(X, 0)` read as a Gaussian's. Under `"blur"` and `"bound"` it
        is `1 - l B lᵀ` at the expected kernel `l`, clamped at zero. The
        spread of the mean over the input is `sum_d var_d (a_d alpha)²`
        under `"hinge"` and `"blur"`, and under `"bound"` `alphaᵀ Psi alpha
        - (l alpha)²` exactly (`_pair_terms`). Where `root_r` is given the
        latent jitter is taken to first order too, and the variance of the
        residual the realizations draw by the hinge, with `R Rᵀ` about the
        residual reported, which every draw takes."""
        form = self._deep_form()
        ranges = self.parameters["ranges"].get_value()
        if points_var is None:
            points_var = _tf.zeros_like(points)
        gain = _tf.math.divide_no_nan(cov, var[..., :, None, :])
        left = _tf.maximum(points_var[..., None, :, :] - gain * cov, 0.0)
        # the conditioned kernel at the mean and its slope, `[..., n, m]`
        # and `[..., n, m, d]`: the expected kernel takes a variance that
        # differs by row as a covariance of minus half of it
        k_m, slope = _expected_kernel(self.kernel, ranges, mean, None,
                                      points, None, -0.5 * left, True)
        a = (1.0 - gain) * slope
        v = var[..., None, :, :]
        explained = _tf.einsum("...ni,...sij,...nj->...sn", cov_cross,
                               smooth_inv, cov_cross)
        spread = _tf.reduce_sum(v * _tf.einsum(
            "...nid,...si->...snd", a, alpha[..., 0]) ** 2, -1)

        def hinge(inv, l_inv_l):
            """`E max(1 - k_q inv k_qᵀ, 0)` over the input, `l_inv_l` being
            `l inv lᵀ`."""
            a_inv = _tf.einsum("...nid,...sij->...snjd", a, inv)
            a_k = _tf.einsum("...snjd,...nj->...snd", a_inv, k_m)
            a_a = _tf.einsum("...snjd,...nje->...snde", a_inv, a)
            mean_x = 1.0 - l_inv_l \
                - _tf.reduce_sum(v * _tf.linalg.diag_part(a_a), -1)
            var_x = 4.0 * _tf.reduce_sum(v * a_k ** 2, -1) + 2.0 * _tf.einsum(
                "...nd,...ne,...snde->...sn", var, var, a_a ** 2)
            return _hinge(mean_x, var_x)

        if form == "hinge":
            conditional = hinge(smooth_inv, explained)
            total, explained = conditional + spread, 1.0 - conditional
        else:
            if form == "bound":
                if points_cov is None:
                    # no covariance among the points: each with its own
                    # variance alone
                    points_cov = points_var[..., :, None, :] * _tf.eye(
                        _tf.shape(points)[-2], dtype=_tf.float64)[..., None]
                scales, pairs = _pair_items(self.kernel, ranges,
                                            int(self.parent.size))
                # one call per expert, which share the budget; a slot axis
                # counts its experts in the call's own shape
                parallel = len(_active_experts(self.root)) \
                    if len(mean.shape) == 2 else 1
                spread = _tf.maximum(_pair_terms(
                    scales, mean, var, cov, points, points_var, points_cov,
                    alpha[..., 0], pairs, parallel) - offset ** 2, 0.0)
            total = _tf.maximum(1.0 - explained, 0.0) + spread
        jitter = own = None
        if root_r is not None:
            jitter = _tf.einsum("...nd,...snjd->...sn", var, _tf.einsum(
                "...nid,...sij->...snjd", a, root_r) ** 2) + spread
            # the realizations' residual, `max(r - k R Rᵀ kᵀ, 0)` at the
            # residual `r` the form reports (`_pathwise_simulate`)
            drawn = _tf.matmul(root_r, root_r, transpose_b=True)
            own = hinge(drawn, _tf.einsum(
                "...ni,...sij,...nj->...sn", cov_cross, drawn, cov_cross)
                + 1.0 - _tf.maximum(1.0 - explained, 0.0))
        return total, explained, jitter, own

    def _mixture_moments(self, chain, points, smooth_inv, alpha, offset,
                         cov_cross=None, root_r=None, points_var=None,
                         points_cov=None):
        """One expert's variance, explained variance and latent jitter at
        an uncertain input. Over certain inducing points the mixture's: in
        closed form for the Gaussian kernel, over 64 points of the input for
        the others. Over uncertain inducing points -- `points_var` their
        variances, `points_cov` their covariances `[..., m, m, d]` -- under
        `GPOptions.deep_moments="quadrature"` the conditioned quadrature,
        whose clamp node by node makes it other than the mixture's
        (`_conditioned_sums`), and otherwise the closed form the option
        names (`_deep_moments`).

        With `L = E[k(x, z) k(x, z)ᵀ]` and `l = E[k(x, z)]` (`cov_cross`),
        the posterior's variance averaged over the input is
        `1 - tr((K + D)^-1 L)`, the variance of its mean `alphaᵀ L alpha -
        (l alpha)²` (Girard's second moment), and the variance explained is
        the first trace. `offset` is the expected kernel's mean less the
        bias, `l alpha`, `[..., size, n]`. The realizations, `l (alpha + R
        eps)`, carry `l R Rᵀ lᵀ` where the mixture's carry `tr(R Rᵀ L)` and
        the spread of the mean: the difference, `tr((R Rᵀ + alpha
        alphaᵀ)(L - l lᵀ))`, never negative, is the jitter -- computed
        where `root_r`, `R`, is given, and None otherwise. In closed form
        for the Gaussian kernel (`_second_moment`); for the others `L` and
        `l` are averages of the node's own kernel over 64 scrambled Sobol
        points of the input (`_input_nodes`), so that the spread and the
        jitter are variances over them."""
        var = chain.variance
        if var is None:
            var = _tf.zeros_like(chain.mean)
        if chain.covariance is not None and self._deep_form() != "quadrature":
            return self._deep_moments(chain.mean, var, chain.covariance,
                                      points, points_var, points_cov,
                                      smooth_inv, alpha, offset, cov_cross,
                                      root_r)
        if chain.covariance is not None:
            # over uncertain inducing points, conditioned on each node of
            # the input, the nodes summed a chunk at a time: the same
            # quantities as below, each variance over the nodes written as
            # a mean of squares less the square of the mean
            sums, q = self._conditioned_sums(
                chain.mean, var, chain.covariance, points, points_var,
                smooth_inv, alpha, root_r)
            # the conditional variance clamped node by node, as each
            # realization carries it (`_pathwise_simulate`): conditioned on
            # a node the inducing points sit closer than the expected kernel
            # among them allows for, and `k (K + D)^-1 kᵀ` can pass one --
            # at half the draws of a folded-section model after 500 steps
            conditional = sums[4] / q
            explained = 1.0 - conditional
            spread = _tf.maximum(sums[3] / q - (sums[2] / q) ** 2, 0.0)
            jitter = own = None
            if root_r is not None:
                jitter = _tf.maximum(sums[6] / q - _tf.reduce_sum(
                    (sums[5] / q) ** 2, -1), 0.0) + spread
                own = sums[7] / q
            return conditional + spread, explained, jitter, own
        if not self._closed_second_moment():
            # the same quantities over the quadrature nodes, each a variance
            # over them where it is one, so never negative
            k = self._at_input_nodes(chain.mean, var, points)
            # L = l lᵀ + Cov k: the first part from the expected kernel,
            # exact, the quadrature asked only for the covariance, which is
            # small where the input variance is
            spread_k = k - _tf.reduce_mean(k, axis=-2, keepdims=True)
            explained = _tf.einsum(
                "...ni,...sij,...nj->...sn", cov_cross, smooth_inv, cov_cross)                 + _tf.reduce_mean(_tf.einsum(
                    "...nqi,...sij,...nqj->...snq", spread_k, smooth_inv,
                    spread_k), axis=-1)
            f = _tf.einsum("...nqm,...sm->...snq", k, alpha[..., 0])
            spread = _tf.reduce_mean(
                (f - _tf.reduce_mean(f, -1, keepdims=True)) ** 2, axis=-1)
            jitter = own = None
            if root_r is not None:
                g = _tf.einsum("...nqm,...smj->...snqj", k, root_r)
                jitter = _tf.reduce_mean(_tf.reduce_sum(
                    (g - _tf.reduce_mean(g, -2, keepdims=True)) ** 2, -1),
                    -1) + spread
                # the residual's variance: `1 - k K^-1 kᵀ` over the input
                own = _tf.maximum(1.0 - explained - _tf.reduce_mean(
                    _tf.reduce_sum(g ** 2, -1), -1), 0.0)
            return _tf.maximum(1.0 - explained, 0.0) + spread, explained, \
                jitter, own
        weights = [smooth_inv, alpha * _tf.linalg.matrix_transpose(alpha)]
        if root_r is not None:
            weights.append(_tf.matmul(root_r, root_r, transpose_b=True))
        moments = self._second_moments(chain.mean, var, points, weights)
        explained = moments[0]
        spread = _tf.maximum(moments[1] - offset ** 2, 0.0)
        jitter = own = None
        if root_r is not None:
            seen = _held(cov_cross, root_r)
            jitter = _tf.maximum(moments[2] - seen, 0.0) + spread
            # the residual's variance: `1 - k K^-1 kᵀ` over the input
            own = _tf.maximum(1.0 - explained - moments[2], 0.0)
        return _tf.maximum(1.0 - explained, 0.0) + spread, explained, \
            jitter, own

    def _chain(self, cov_cross, mu, var):
        """What this node hands a GP node above it under the expected
        kernel: each expert's mean and variance at the data, and the
        covariance between its outputs there and at its inducing points --
        the posterior's own, `k_x (K + D)^-1 D`."""
        if _slots_of(self.root) is not None:
            return (_Joint(_tf.transpose(mu[:, :, :, 0], [0, 2, 1]),
                           _tf.transpose(var, [0, 2, 1]),
                           _tf.einsum("pnb,psbc->pncs", cov_cross,
                                      self.slots_joint_gain)),)
        return tuple(
            _Joint(_tf.transpose(mu[p][:, :, 0]), _tf.transpose(var[p]),
                   _tf.einsum("nb,sbc->ncs", cov_cross[p],
                              self.joint_gain[p]))
            for p in range(len(mu)))

    def kl_divergence(self):
        with _tf.name_scope("basic_KL_divergence"):
            if _slots_of(self.root) is not None:
                return _tf.reduce_sum(self.expert_kl_terms()
                                      * _slots_of(self.root).mask)
            return _tf.add_n(self.expert_kl_terms())

    def expert_kl_terms(self):
        """Each active expert's KL divergence, in the order of the active
        experts -- what `kl_divergence` adds up. Under slots a tensor over
        the slots, to which a padded point adds nothing."""
        if _slots_of(self.root) is not None:
            pmask = self.slots_input_mask
            fit = _tf.reduce_sum(self.slots_alpha_white ** 2, axis=[1, 2, 3])
            if self._bounded_kl(_slot_covariance(self.parent)):
                delta = self.slots_delta + self._kl_jitter
                # a padded point's row and column hold its diagonal alone,
                # so its factor's entry leaves the others' determinant be
                det_e = 2 * _tf.reduce_sum(_tf.math.log(_tf.linalg.diag_part(
                    _tf.linalg.cholesky(self.slots_cov[:, None, :, :]
                                        + _np.e * _tf.linalg.diag(delta))))
                    * pmask[:, None, :], axis=[1, 2])
                det_d = _tf.reduce_sum(_tf.math.log(delta)
                                       * pmask[:, None, :], axis=[1, 2])
                count = self.size * _tf.reduce_sum(pmask, axis=1)
                return 0.5 * (fit - count + det_e - det_d)
            outer = pmask[:, :, None] * pmask[:, None, :]
            tr = _tf.reduce_sum(self.slots_cov_smooth_inv
                                * (self.slots_cov * outer)[:, None, :, :],
                                axis=[1, 2, 3])
            det_1 = 2 * _tf.reduce_sum(_tf.math.log(_tf.linalg.diag_part(
                self.slots_cov_smooth_chol)) * pmask[:, None, :], axis=[1, 2])
            det_2 = _tf.reduce_sum(_tf.math.log(self.slots_delta)
                                   * pmask[:, None, :], axis=[1, 2])
            return 0.5 * (- tr + fit + det_1 - det_2)
        all_kl = []
        ids = _active_experts(self.root)
        for p, (i, ipc) in enumerate(zip(ids, _covariances_of(self.parent,
                                                              ids))):
            delta = self.parameters[f"delta_{i}"].get_value()
            alpha_white = self.parameters[f"alpha_white_{i}"].get_value()
            fit = _tf.reduce_sum(alpha_white**2)
            if self._bounded_kl(ipc):
                all_kl.append(self._majorant_kl(self.cov[p], delta, fit))
                continue

            tr = _tf.reduce_sum(self.cov_smooth_inv[p] * self.cov[p][None, :, :])
            det_1 = 2 * _tf.reduce_sum(_tf.math.log(
                _tf.linalg.diag_part(self.cov_smooth_chol[p])))
            det_2 = _tf.reduce_sum(_tf.math.log(delta))
            kl = 0.5 * (- tr + fit + det_1 - det_2)

            all_kl.append(kl)
        return all_kl

    def _bounded_kl(self, covariance):
        """Whether the divergence of an expert whose inducing points have
        `covariance` among them is the bound's majorant (`_majorant_kl`):
        where the node takes its moments over uncertain inducing points by
        `GPOptions.deep_moments="bound"`."""
        return (covariance is not None and self._READS_CHAIN
                and _JOINT_PROPAGATION and _FULL_VARIANCE
                and _UNCERTAIN_POINTS_SECOND_MOMENT
                and self._CONDITIONED_SECOND_MOMENT
                and self._deep_form() == "bound")

    def _majorant_kl(self, cov, delta, fit):
        """An expert's divergence as the bound takes it over uncertain
        inducing points: `[alphaᵀ K alpha - M + log|K + e D| - log|D|] / 2`
        per output, with `K` the expected covariance at the inducing points,
        its jitter included, and `D` the variational variances with the
        jitter `(K + D)^-1` adds. `log(e + x)` majorizes the divergence's
        `1 / (1 + x) + log(1 + x)` eigenvalue by eigenvalue and is concave,
        so its trace at the expected `K` bounds the expected divergence;
        `fit` is `alphaᵀ K alpha`, the whitened means' squared norm."""
        delta = delta + self._kl_jitter
        det_e = 2 * _tf.reduce_sum(_tf.math.log(_tf.linalg.diag_part(
            _tf.linalg.cholesky(cov[None, :, :]
                                + _np.e * _tf.linalg.diag(delta)))))
        count = float(delta.shape[0] * delta.shape[1])
        return 0.5 * (fit - count + det_e - _tf.reduce_sum(_tf.math.log(delta)))

    # def covariance_matrix_d1(self, y, dir_y, step=1e-3):
    #     with _tf.name_scope("basic_covariance_matrix_d1"):
    #         x_pr = self.parent.inducing_points
    #         x_var = self.parent.inducing_points_variance
    #         y_pr_plus, y_var_plus = self.parent.propagate(
    #             y + 0.5 * step * dir_y)
    #         y_pr_minus, y_var_minus = self.parent.propagate(
    #             y - 0.5 * step * dir_y)
    #
    #         cov_1 = self.covariance_matrix(x_pr, y_pr_plus, x_var, y_var_plus)
    #         cov_2 = self.covariance_matrix(x_pr, y_pr_minus, x_var,
    #                                        y_var_minus)
    #
    #         return (cov_1 - cov_2) / step
    #
    # def point_variance_d2(self, x, dir_x, step=1e-3):
    #     with _tf.name_scope("basic_point_variance_d2"):
    #         mu_1, var_1 = self.parent.propagate(x + 0.5 * dir_x * step)
    #         mu_2, var_2 = self.parent.propagate(x - 0.5 * dir_x * step)
    #
    #         ranges = self.parameters["ranges"].get_value()[0, :, :]
    #         var_1 = var_1 + ranges ** 2
    #         var_2 = var_2 + ranges ** 2
    #
    #         dif = mu_1 - mu_2
    #         avg_var = 0.5 * (var_1 + var_2)
    #         dist_sq = _tf.reduce_sum(dif ** 2 / avg_var, axis=1, keepdims=True)
    #
    #         cov_step = self.kernel.kernelize(_tf.sqrt(dist_sq))
    #
    #         det_avg = _tf.reduce_prod(avg_var, axis=1, keepdims=True) ** (1/2)
    #         det_1 = _tf.reduce_prod(var_1, axis=1, keepdims=True) ** (1/4)
    #         det_2 = _tf.reduce_prod(var_2, axis=1, keepdims=True) ** (1/4)
    #
    #         # norm = _tf.reduce_prod(ranges) / det_avg
    #         norm = det_1 * det_2 / det_avg
    #         cov_step = cov_step * norm
    #
    #         point_var = 2 * (1.0 - cov_step) / step ** 2
    #         point_var = _tf.tile(point_var, [1, self.size])
    #         point_var = _tf.transpose(point_var)
    #
    #         return point_var
    #
    # def predict_directions(self, x, dir_x, step=1e-3):
    #     with _tf.name_scope("basic_prediction_directions"):
    #
    #         cov_cross = self.covariance_matrix_d1(x, dir_x, step)
    #         cov_cross = _tf.transpose(cov_cross)
    #
    #         mu = _tf.einsum("ab,sbc->sac", cov_cross, self.alpha)
    #
    #         explained_var = _tf.reduce_sum(
    #             _tf.einsum("ab,sbc->sac", cov_cross, self.cov_smooth_inv)
    #             * cov_cross[None, :, :],
    #             axis=2, keepdims=False)
    #
    #         point_var = self.point_variance_d2(x, dir_x, step)
    #         var = _tf.maximum(point_var - explained_var, 0.0)
    #
    #         return mu, var, explained_var


class AdditiveGP(BasicGP):
    """
    Additive GP node. Deprecated.

    This node is similar to the `BasicGP`, with the difference that is covariance matrices are computed separately for
    each input dimension and then averaged. It makes more sense to use it on high-dimensional non-spatial inputs.

    Deprecated since 0.10.17, and to be removed: under
    `GPOptions(full_variance=True)`, the default for a new model, its
    realizations draw what the inducing points leave out from the random
    features of `BasicGP`'s kernel over all the dimensions together, so
    they have the variance the moments report but not the averaged
    kernel's correlation. A `LinearCombination` of `BasicGP` nodes, each
    on a `SelectInput` of one dimension, is the additive model at the
    level of the latent variables.
    """
    # its kernels are averaged, which the bound's closed form does not take
    _CLOSED_BOUND = False

    def __init__(self, parent, size=1, kernel=None,
                 fix_range=False, isotropic=False, range_prior=2.0,
                 name=None, bias=False):
        _warnings.warn(
            "AdditiveGP is deprecated since 0.10.17 and will be removed: "
            "its realizations draw the residual its inducing points leave "
            "out with the correlation of BasicGP's kernel, not of its own "
            "averaged one; combine BasicGP nodes on a SelectInput of one "
            "dimension each with a LinearCombination instead",
            FutureWarning, stacklevel=2)
        super().__init__(parent, size=size, kernel=kernel,
                         fix_range=fix_range, isotropic=isotropic,
                         range_prior=range_prior, name=name, bias=bias)

    def covariance_matrix(self, x, y, var_x=None, var_y=None):
        with _tf.name_scope("basic_covariance_matrix"):
            ranges = self.parameters["ranges"].get_value()
            if var_x is None:
                var_x = _tf.zeros_like(x)
            if var_y is None:
                var_y = _tf.zeros_like(y)
            var_x = var_x[:, None, :]
            var_y = var_y[None, :, :]

            # [n_data, n_data, n_dim]
            dif = x[:, None, :] - y[None, :, :]

            total_var = ranges**2 + (var_x + var_y) / 2
            # a distance, so never negative: the Matern kernels read a
            # negative one as a growing exponential
            dist = _tf.abs(dif) / _tf.sqrt(total_var)
            cov = self.kernel.kernelize(dist)

            # normalization
            det_x = (var_x + ranges**2) ** (1 / 4)
            det_y = (var_y + ranges**2) ** (1 / 4)
            det_2 = _tf.sqrt(total_var)

            norm = det_x * det_y / det_2

            # output
            cov = cov * norm
            cov = _tf.reduce_mean(cov, axis=-1)
            return cov

    def expected_covariance(self, mean_x, var_x, mean_y, var_y, cov=None,
                            gradient=False):
        # one dimension at a time, as the covariance is built
        ranges = self.parameters["ranges"].get_value() \
            * _tf.ones([1, 1, self.parent.size], _tf.float64)

        def column(t, d):
            return None if t is None else t[..., d:d + 1]

        parts = [_expected_kernel(self.kernel, ranges[..., d:d + 1],
                                  mean_x[..., d:d + 1], column(var_x, d),
                                  mean_y[..., d:d + 1], column(var_y, d),
                                  column(cov, d), gradient)
                 for d in range(self.parent.size)]
        if not gradient:
            return _tf.reduce_mean(_tf.stack(parts, axis=-1), axis=-1)
        # each dimension's kernel moves with its own coordinate only
        return (_tf.reduce_mean(_tf.stack([p[0] for p in parts], -1), -1),
                _tf.concat([p[1] for p in parts], axis=-1) / self.parent.size)

    def _plain_covariance(self, x, y):
        ranges = _tf.reshape(self.parameters["ranges"].get_value(), [-1]) \
            * _tf.ones([self.parent.size], _tf.float64)
        dist = _tf.abs(x[..., :, None, :] - y[..., None, :, :]) / ranges
        return _tf.reduce_mean(self.kernel.kernelize(dist), axis=-1)

    def _second_moments(self, mean, var, points, weights):
        # the mean of one kernel per dimension: two dimensions' kernels are
        # independent over an input whose dimensions are, so a pair of them
        # is the product of their first moments, and a dimension with
        # itself its own second moment --
        # L = (s sᵀ - sum_d l_d l_dᵀ + sum_d L_d) / D², s = sum_d l_d
        size = self.parent.size
        ranges = self.parameters["ranges"].get_value() \
            * _tf.ones([1, 1, size], _tf.float64)
        own, firsts = [], []
        for d in range(size):
            column = slice(d, d + 1)
            own.append(_second_moment(
                _kernel_items(self.kernel, ranges[..., column]),
                mean[..., column], var[..., column], points[..., column],
                weights))
            firsts.append(_expected_kernel(
                self.kernel, ranges[..., column], mean[..., column],
                var[..., column], points[..., column], None))

        def form(first, w):                    # first [..., n, m]
            return _tf.einsum("...ni,...kij,...nj->...kn", first, w, first)

        total = _tf.add_n(firsts)
        return [(form(total, w) - _tf.add_n([form(f, w) for f in firsts])
                 + _tf.add_n([o[k] for o in own])) / size ** 2
                for k, w in enumerate(weights)]


class UncertainInputGP(BasicGP):
    """
    GP node that integrates over the uncertainty of its input by
    quadrature. Deprecated.

    Deprecated since 0.9.0, and to be removed: under the expected kernel
    (`GPOptions(propagation="joint")`, the default for a new model) a
    `BasicGP` on an uncertain input takes the mixture's moments in closed
    form, more closely than this node's quadrature, and the likelihood
    integrates what its realizations leave out. Under the old rule
    `BasicGP` reads an uncertain input through an inflated covariance --
    Paciorek's nonstationary form -- and takes its moments as if the input
    were one point under that kernel, which understates the predictive
    variance several times over and misplaces the mean once the input
    variance reaches a tenth of the squared range. This node computes the
    mixture instead: `n_nodes`
    scrambled Sobol points of the input's Gaussian, the deterministic
    posterior at each of them, and the mixture's moments out -- the mean of
    the means, the mean of the variances plus the variance of the means.
    Each realization is drawn at a node of its own, so the simulations
    carry the mixture as well. Nothing depends on the kernel.

    Parameters
    ----------
    parent
        The node whose output is the input. Its variance is what is
        integrated over: a `GaussianInput` root, or any GP node above.
    size
        Number of latent variables.
    kernel
        A kernel object from `geoml.kernels`.
    fix_range
        Whether to fix the range parameters.
    isotropic
        Whether to use a single range for every input dimension.
    range_prior
        As in `BasicGP`.
    n_nodes
        Quadrature points per input. A power of two keeps the Sobol
        sequence balanced.
    name
        A name for this node, shown in the printed network and accepted by
        `get_node`. Numbered automatically if omitted.
    bias
        Whether the prior mean is trained, as in `BasicGP`. Off by default.

    See Also
    --------
    BasicGP : the node this extends.
    GaussianInput : the root that supplies an input variance.

    Notes
    -----
    The cost is `n_nodes` cross-covariances per prediction or training step
    where `BasicGP` computes one, and the same factor in memory for them.
    Given an input with no variance the node is `BasicGP`.
    """
    _READS_CHAIN = False

    # its kernels are combined: no conditioned second moment yet
    _CONDITIONED_SECOND_MOMENT = False

    def __init__(self, parent, size=1, kernel=None, fix_range=False,
                 isotropic=False, range_prior=2.0, n_nodes=32, name=None,
                 bias=False):
        _warnings.warn(
            "UncertainInputGP is deprecated since 0.9.0 and will be removed: "
            "a BasicGP takes the mixture's moments at an uncertain input in "
            "closed form under the expected kernel "
            "(GPOptions(propagation='joint'), the default)", FutureWarning,
            stacklevel=2)
        super().__init__(parent, size=size, kernel=kernel,
                         fix_range=fix_range, isotropic=isotropic,
                         range_prior=range_prior, name=name, bias=bias)
        self.n_nodes = int(n_nodes)
        # the input's Gaussian sampled once: scrambled Sobol through the
        # normal quantile, the scramble drawn from the package RNG so that
        # `set_seed` fixes it, and kept as a fixed parameter so that a saved
        # model replays the same nodes
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            points = _rnd.sobol_engine(self.parent.size, _rnd.rng()) \
                .random(self.n_nodes)
        nodes = _special.ndtri(points)
        self._add_parameter("nodes", _gpr.RealParameter(
            nodes, _np.full_like(nodes, -10.0), _np.full_like(nodes, 10.0),
            fixed=True))

    def _supported(self, support, parent, coords):
        raise NotImplementedError(
            "%s integrates over its own input's marginal and does not take "
            "a support; a BasicGP does" % self.name)

    def _feature_kernel(self):
        # deprecated, and its `simulate` is its own: the 0.9.3 realizations
        return False

    def _moments(self, x, x_var=None):
        with _tf.name_scope("uncertain_input_moments"):
            nodes = self.parameters["nodes"].get_value()       # [q, d]
            q = self.n_nodes
            if x_var is None:
                x_var = _tf.zeros_like(x)
            # the standard deviation, with a finite gradient at zero: the
            # root's derivative is infinite there and, multiplied by a zero
            # from an exact input, turns every gradient NaN; both branches
            # of a `where` are differentiated, so the unselected one must be
            # finite too
            positive = x_var > 0.0
            sd = _tf.where(positive, _tf.sqrt(_tf.where(positive, x_var, 1.0)),
                           _tf.zeros_like(x_var))
            # every node of every point, stacked along the batch axis, and
            # the deterministic posterior at all of them in one pass
            at_nodes = x[None, :, :] + sd[None, :, :] * nodes[:, None, :]  # [q, n, d]
            stacked = _tf.reshape(at_nodes, [-1, x.shape[1]])
            cov_cross, mu, weights, w_mu, w_var, w_exp_var = \
                super()._moments(stacked, None)

            # the mixture's moments over the nodes
            mean_q = _tf.reshape(w_mu[:, :, 0], [self.size, q, -1])
            var_q = _tf.reshape(w_var, [self.size, q, -1])
            exp_q = _tf.reshape(w_exp_var, [self.size, q, -1])
            mean = _tf.reduce_mean(mean_q, axis=1)
            spread = _tf.reduce_mean((mean_q - mean[:, None, :]) ** 2, axis=1)
            var = _tf.reduce_mean(var_q, axis=1) + spread
            exp_var = _tf.reduce_mean(exp_q, axis=1)
            return cov_cross, mu, weights, mean[:, :, None], var, exp_var

    def simulate(self, n_sim, seed=(0, 0)):
        cov_cross, mu, weights = self._swept()
        q = self.n_nodes
        with _tf.name_scope("uncertain_input_simulation"):
            # each realization sits at a node of its own, so the ensemble
            # samples the input's uncertainty as well as the posterior's
            which = _tf.range(n_sim) % q
            rnd = [
                _simulation_normals([self.size, m, n_sim], seed,
                                    key=self.name)
                for m in self.root.n_ip
            ]
            sims = []
            for a, b, c, d, m in zip(cov_cross, self.chol_r, rnd, mu,
                                     self.root.n_ip):
                a_sel = _tf.gather(_tf.reshape(a, [q, -1, m]), which)
                d_sel = _tf.gather(
                    _tf.reshape(d[:, :, 0], [self.size, q, -1]), which, axis=1)
                draws = _tf.matmul(b, c)                            # [size, m, n_sim]
                sims.append(_tf.einsum("snm,zms->zns", a_sel, draws)
                            + _tf.transpose(d_sel, [0, 2, 1]))
            w_sel = _tf.gather(
                _tf.reshape(weights, [self.root.n_experts, self.size, q, -1]),
                which, axis=2)
            w_sel = _tf.transpose(w_sel, [0, 1, 3, 2])              # [E, size, n, n_sim]
            return _tf.reduce_sum(_tf.stack(sims, axis=0) * w_sel, axis=0)


class Linear(_FunctionalLatentVariable):
    """
    Linear node.

    This node outputs one or more linear combinations of the inputs. Its role in a network depends on its position.
    Close to a root node it induces rotation in the coordinates. At the end it induces correlations between the
    outputs, and in the middle it can serve as an information bottleneck.
    """
    def __init__(self, parent, size=1, unit_norm=True, weight_prior=1.0,
                 name=None):
        """
        Initializer for Linear.

        Parameters
        ----------
        parent
            Parent node
        size
            Number of output latent variables.
        unit_norm : bool
            Whether the weights should form a unit norm vector. If `False`,
            the weights are free and regularized by `weight_prior`.
        weight_prior : float, optional
            Standard deviation of the zero-mean Gaussian prior on the free
            weights (`unit_norm=False` only -- the unit norm is constraint
            enough on its own). The weights stay point estimates; the
            prior's log-density joins the training objective, so a weight
            grows only while the data pays for it, which matters because
            this is the parameter whose count scales with the network
            (`parent.size` times `size`) and no KL prices it. The standard
            deviation of 1 matches the whitened scale the network works in.
            `None` removes the prior and restores the hard [-1, 1] walls of
            versions before 0.6.5.
        name : str
            A name for this node.
        """
        super().__init__(parent, name=name)
        self._size = size

        if unit_norm:
            rnd = _rnd.rng().normal(size=(parent.size, self.size))
            rnd = rnd / _np.sqrt(_np.sum(rnd ** 2, axis=0, keepdims=True))
            self._add_parameter(
                "weights",
                _gpr.UnitColumnNormParameter(
                    rnd, - _np.ones_like(rnd), _np.ones_like(rnd)
                )
            )
        else:
            rnd = _rnd.rng().normal(size=(parent.size, self.size), scale=1e-4)
            # with a prior the walls step back to a safety net: the prior is
            # what holds the weights now, and it can be out-argued by the
            # data where a wall cannot
            wall = 1.0 if weight_prior is None else 10.0
            self._add_parameter(
                "weights",
                _gpr.RealParameter(
                    _np.zeros([parent.size, self.size]) + rnd + 1/parent.size,
                    _np.zeros([parent.size, self.size]) - wall,
                    _np.zeros([parent.size, self.size]) + wall
                )
            )
            if weight_prior is not None:
                self.parameters["weights"].prior = _tfd.Normal(
                    _tf.constant(0.0, _tf.float64),
                    _tf.constant(float(weight_prior), _tf.float64))

        # binary classification
        if (parent.size == 1) & (self.size == 2):
            self.parameters["weights"].set_value([[1, -1]])
            self.parameters["weights"].fix()

    def refresh(self, jitter=1e-6):
        weights = self.parameters["weights"].get_value()

        self.parent.refresh(jitter)

        if self.propagates_inducing_points:
            self.inducing_points = tuple(
                _tf.matmul(ip, weights)
                for ip in self.parent.inducing_points
            )
            self.inducing_points_variance = tuple(
                _tf.matmul(ip_var, weights**2)
                for ip_var in self.parent.inducing_points_variance
            )
            held = self.parent.inducing_points_covariance
            self.inducing_points_covariance = None if held is None \
                else tuple(_tf.einsum("...s,st->...t", c, weights ** 2)
                           for c in held)

    def kl_divergence(self):
        return _tf.constant(0.0, _tf.float64)

    def propagate(self, inputs):
        weights = self.parameters["weights"].get_value()

        parent = self.parent.propagate(inputs)
        mean, var = parent
        mu = _tf.einsum("xab,xy->yab", _tf.transpose(mean)[:, :, None],
                        weights)
        var = _tf.einsum("xa,xy->ya", _tf.transpose(var), weights ** 2)
        self._explained_var = _tf.einsum(
            "xa,xy->ya", self.parent._explained_var, weights ** 2)
        jitter = self.parent._input_jitter
        self._input_jitter = None if jitter is None \
            else _tf.einsum("xa,xy->ya", jitter, weights ** 2)
        gap = self.parent._realization_gap
        self._realization_gap = None if gap is None \
            else _tf.einsum("xa,xy->ya", gap, weights ** 2)
        own = self.parent._own_noise
        self._own_noise = None if own is None \
            else _tf.einsum("xa,xy->ya", own, weights ** 2)
        experts = _map_chain(
            _chain_of(parent),
            lambda m: _tf.einsum("...s,st->...t", m, weights),
            lambda v: _tf.einsum("...s,st->...t", v, weights ** 2)) \
            if _wants_joint(self) else None
        return _Moments(_tf.transpose(mu[:, :, 0]), _tf.transpose(var),
                        experts)

    def simulate(self, n_sim, seed=(0, 0)):
        weights = self.parameters["weights"].get_value()
        sims = self.parent.simulate(n_sim, seed)
        return _tf.einsum("xab,xy->yab", sims, weights)

    # def predict_directions(self, x, dir_x, step=1e-3):
    #     mu, var, explained_var = self.parent.predict_directions(x, dir_x, step)
    #
    #     weights = self.parameters["weights"].get_value()
    #
    #     mu = _tf.einsum("xab,xy->yab", mu, weights)
    #     var = _tf.einsum("xa,xy->ya", var, weights ** 2)
    #     explained_var = _tf.einsum("xa,xy->ya", explained_var, weights ** 2)
    #
    #     return mu, var, explained_var


class SelectInput(_FunctionalLatentVariable):
    """
    Variable selection.

    Returns the specified columns of the input, discarding the others.
    """
    def __init__(self, parent, columns, name=None):
        """
        Initializer for SelectInput.

        Parameters
        ----------
        parent
            Parent node.
        columns : list
            List of indices to retain.
        name : str
            A name for this node.
        """
        super().__init__(parent, name=name)
        self.columns = _tf.constant(columns)
        self._size = len(columns)

    def propagate(self, inputs):
        parent = self.parent.propagate(inputs)
        mean, var = parent
        mean = _tf.gather(mean, self.columns, axis=1)
        var = _tf.gather(var, self.columns, axis=1)
        self._explained_var = _tf.gather(
            self.parent._explained_var, self.columns, axis=0)
        jitter = self.parent._input_jitter
        self._input_jitter = None if jitter is None \
            else _tf.gather(jitter, self.columns, axis=0)
        gap = self.parent._realization_gap
        self._realization_gap = None if gap is None \
            else _tf.gather(gap, self.columns, axis=0)
        own = self.parent._own_noise
        self._own_noise = None if own is None \
            else _tf.gather(own, self.columns, axis=0)

        def pick(t):
            return _tf.gather(t, self.columns, axis=-1)

        experts = _map_chain(_chain_of(parent), pick, pick) \
            if _wants_joint(self) else None
        return _Moments(mean, var, experts)

    def simulate(self, n_sim, seed=(0, 0)):
        return _tf.gather(self.parent.simulate(n_sim, seed),
                          self.columns, axis=0)

    def refresh(self, jitter=1e-6):
        self.parent.refresh(jitter)

        if self.propagates_inducing_points:
            self.inducing_points = tuple(
                _tf.gather(ip, self.columns, axis=1)
                for ip in self.parent.inducing_points
            )
            self.inducing_points_variance = tuple(
                _tf.gather(ip_var, self.columns, axis=1)
                for ip_var in self.parent.inducing_points_variance
            )
            held = self.parent.inducing_points_covariance
            self.inducing_points_covariance = None if held is None \
                else tuple(_tf.gather(c, self.columns, axis=-1) for c in held)

    def kl_divergence(self):
        return _tf.constant(0.0, _tf.float64)

class LinearCombination(_Operation):
    """
    Linear combination.

    This node combines the inputs linearly with positive weights.
    """
    _SHIFTS_PARENT_SEEDS = True

    def __init__(self, *latent_variables, unit_variance=True,
                 per_component=False, weight_concentration=2.0, name=None):
        """
        Initializer for LinearCombination.

        Parameters
        ----------
        latent_variables
            Nodes to combine. They must all have the same number of variables.
        unit_variance : bool
            If `True`, constrains the weights to unit sum to control the variance of the output.
        per_component : bool
            One set of mixing weights per output component instead of one
            for the whole node, so each component takes its own share of
            each parent -- one element can lean on a trend that another
            ignores. Requires `unit_variance`, and multiplies the weight
            count by `size`, which is why the prior below comes with it.
        weight_concentration : float, optional
            Concentration of the symmetric Dirichlet prior on each
            component's weights (`per_component=True` only -- the shared
            weights are few enough to need none). The weights stay point
            estimates; the prior's log-density joins the training
            objective, holding each component's shares near equal until its
            data argues otherwise. Must exceed 1 for the pull to point at
            equal shares; `None` removes it.
        name : str
            A name for this node.
        """
        super().__init__(*latent_variables, name=name)
        self._size = self._common_size()
        self.propagates_inducing_points = self.same_root and all([p.propagates_inducing_points for p in self.parents])
        self.per_component = per_component

        n_parents = len(latent_variables)
        if per_component:
            if not unit_variance:
                raise ValueError(
                    "per_component weights are compositional; they require "
                    "unit_variance=True")
            self._add_parameter(
                "weights",
                _gpr.UnitColumnSumParameter(
                    _np.ones([n_parents, self._size]) / n_parents)
            )
            if weight_concentration is not None:
                if weight_concentration <= 1.0:
                    raise ValueError(
                        "weight_concentration must be greater than 1 for "
                        "the prior to peak at equal shares, got %r"
                        % (weight_concentration,))
                self.parameters["weights"].prior = _ColumnwiseDirichlet(
                    _tf.constant(
                        _np.full(n_parents, float(weight_concentration)),
                        _tf.float64))
        elif unit_variance:
            self._add_parameter(
                "weights",
                _gpr.CompositionalParameter(
                    _np.ones(n_parents) / n_parents)
            )
        else:
            self._add_parameter(
                "weights",
                _gpr.PositiveParameter(
                    _np.ones(n_parents) / n_parents,
                    _np.ones(n_parents) * 0.01,
                    _np.ones(n_parents) * 100
                )
            )

    def _weights_for(self, stacked):
        """The weights, broadcast-ready for one `[size, ..., n_parents]`
        stack. Shared weights ride the trailing axis at any rank; the
        per-component ones need their `size` axis leading and ones between,
        and the stacks do not agree on rank (a mean carries a simulation
        axis, a variance does not), so the shape is read off each stack."""
        weights = self.parameters["weights"].get_value()
        if not self.per_component:
            return weights
        shape = [self.size] + [1] * (len(stacked.shape) - 2) \
            + [len(self.parents)]
        return _tf.reshape(_tf.transpose(weights), shape)

    def refresh(self, jitter=1e-6):
        for lat in self.parents:
            lat.refresh(jitter)

        if self.propagates_inducing_points:
            weights = self.parameters["weights"].get_value()
            if self.per_component:
                # against the [n_parents, n_ip, size] stacking below
                weights = weights[:, None, :]
            else:
                weights = weights[:, None, None]

            all_ip, all_ip_var = [], []
            # every expert, the active ones under a subset, or the slots as
            # one
            for row in _aligned_points(self.parents, self.root):
                ip = _tf.stack([p for p, _ in row], axis=0)
                ip = _tf.reduce_sum(ip * weights, axis=0)
                all_ip.append(ip)

                ip_var = _tf.stack([v for _, v in row], axis=0)
                ip_var = _tf.reduce_sum(ip_var * weights**2, axis=0)
                all_ip_var.append(ip_var)

            self.inducing_points = tuple(all_ip)
            self.inducing_points_variance = tuple(all_ip_var)
            per_parent = self._parent_weights()
            self.inducing_points_covariance = _combined_covariances(
                _aligned_covariances(self.parents, self.root),
                lambda row: _added(row, per_parent, 2))

    def _parent_weights(self):
        """Each parent's weight, as a scalar or one per output, to act on
        a last axis of outputs."""
        weights = self.parameters["weights"].get_value()
        return [weights[i] for i in range(len(self.parents))]

    def propagate(self, inputs):
        all_mu = []
        all_var = []
        all_explained_var = []
        chains = []

        for v in self.parents:
            moments = v.propagate(inputs)
            mean, var = moments
            chains.append(_chain_of(moments))
            all_mu.append(_tf.transpose(mean)[:, :, None])
            all_var.append(_tf.transpose(var))
            all_explained_var.append(v._explained_var)

        all_mu = _tf.stack(all_mu, axis=-1)
        all_var = _tf.stack(all_var, axis=-1)
        all_explained_var = _tf.stack(all_explained_var, axis=-1)

        all_mu = _tf.reduce_sum(
            all_mu * self._weights_for(all_mu), axis=-1)
        all_var = _tf.reduce_sum(
            all_var * self._weights_for(all_var) ** 2, axis=-1)
        self._explained_var = _tf.reduce_sum(
            all_explained_var * self._weights_for(all_explained_var) ** 2,
            axis=-1)
        jitters = _jitters(self.parents)
        if jitters is None:
            self._input_jitter = None
        else:
            jitters = _tf.stack(jitters, axis=-1)
            self._input_jitter = _tf.reduce_sum(
                jitters * self._weights_for(jitters) ** 2, axis=-1)
        gaps = _gaps(self.parents)
        if gaps is None:
            self._realization_gap = None
        else:
            gaps = _tf.stack(gaps, axis=-1)
            self._realization_gap = _tf.reduce_sum(
                gaps * self._weights_for(gaps) ** 2, axis=-1)
        owns = _owns(self.parents)
        if owns is None:
            self._own_noise = None
        else:
            owns = _tf.stack(owns, axis=-1)
            self._own_noise = _tf.reduce_sum(
                owns * self._weights_for(owns) ** 2, axis=-1)

        experts = _sum_chains(chains, self._parent_weights()) \
            if self.propagates_inducing_points and _wants_joint(self) \
            else None
        return _Moments(_tf.transpose(all_mu[:, :, 0]),
                        _tf.transpose(all_var), experts)

    def simulate(self, n_sim, seed=(0, 0)):
        all_sims = _tf.stack(
            [v.simulate(n_sim, [seed[0] + i, seed[1]])
             for i, v in enumerate(self.parents)], axis=-1)
        return _tf.reduce_sum(
            all_sims * self._weights_for(all_sims), axis=-1)

    def predict_directions(self, x, dir_x, jitter=1e-6):
        all_mu = []
        all_var = []
        all_explained_var = []

        for i, v in enumerate(self.parents):
            mu, var, explained_var = v.predict_directions(x, dir_x, jitter)
            all_mu.append(mu)
            all_var.append(var)
            all_explained_var.append(explained_var)

        all_mu = _tf.stack(all_mu, axis=-1)
        all_var = _tf.stack(all_var, axis=-1)
        all_explained_var = _tf.stack(all_explained_var, axis=-1)

        all_mu = _tf.reduce_sum(
            all_mu * self._weights_for(all_mu), axis=-1)
        all_var = _tf.reduce_sum(
            all_var * self._weights_for(all_var) ** 2, axis=-1)
        all_explained_var = _tf.reduce_sum(
            all_explained_var * self._weights_for(all_explained_var) ** 2,
            axis=-1)

        return all_mu, all_var, all_explained_var

    def kl_divergence(self):
        return _tf.constant(0.0, _tf.float64)
        # weights = self.parameters["weights"].get_value()
        # kl = _tf.reduce_sum(weights * _tf.math.log(weights * self.size))
        # return kl


class ProductOfExperts(_Operation):
    """
    Product of Experts.

    The Product of Experts combines latent variables from different nodes with weights inversely proportional to
    the local variance. It is more useful when combining the outputs of smaller networks with different set of
    inducing points, allowing each one to focus on a region of space.

    This node treats its parents independently. Means and variances will be "stiched" smoothly, but individual
    simulations may exhibit artifacts.

    This node is not capable of propagating inducing points.
    """
    _SHIFTS_PARENT_SEEDS = True

    def __init__(self, *latent_variables, name=None):
        """
        Initializer for ProductOfExperts.

        Parameters
        ----------
        latent_variables
            Parent nodes to combine.
        name : str
            A name for this node.
        """
        super().__init__(*latent_variables, name=name)
        self._size = self._common_size()
        self.propagates_inducing_points = False

    def refresh(self, jitter=1e-6):
        for lat in self.parents:
            lat.refresh(jitter)

    def propagate(self, inputs):
        all_mu = []
        all_var = []
        all_explained_var = []

        for p in self.parents:
            mean, var = p.propagate(inputs)
            all_mu.append(_tf.transpose(mean)[:, :, None])
            all_var.append(_tf.transpose(var))
            all_explained_var.append(p._explained_var)

        all_mu = _tf.stack(all_mu, axis=0)
        all_var = _tf.stack(all_var, axis=0)
        all_explained_var = _tf.stack(all_explained_var, axis=0)

        weights = (all_explained_var / (all_var + 1e-6)) + 1e-6
        weights = weights / _tf.reduce_sum(weights, axis=0, keepdims=True)
        self._sim_state = (weights,)

        w_mu = _tf.reduce_sum(weights[:, :, :, None] * all_mu, axis=0)
        w_var = _tf.reduce_sum(weights * all_var, axis=0)
        self._explained_var = _tf.reduce_sum(
            weights * all_explained_var, axis=0)

        return _tf.transpose(w_mu[:, :, 0]), _tf.transpose(w_var)

    def simulate(self, n_sim, seed=(0, 0)):
        (weights,) = self._swept()
        all_sims = _tf.stack(
            [p.simulate(n_sim, [seed[0] + i, seed[1]])
             for i, p in enumerate(self.parents)], axis=0)
        return _tf.reduce_sum(weights[:, :, :, None] * all_sims, axis=0)

    def predict_directions(self, x, dir_x, step=1e-3):
        all_mu = []
        all_var = []
        all_explained_var = []

        for i, p in enumerate(self.parents):
            mu, var, explained_var = p.predict_directions(x, dir_x, step)
            all_mu.append(mu)
            all_var.append(var)
            all_explained_var.append(explained_var)

        all_mu = _tf.stack(all_mu, axis=0)
        all_var = _tf.stack(all_var, axis=0)
        all_explained_var = _tf.stack(all_explained_var, axis=0)

        weights = (all_explained_var / (all_var + 1e-6))
        weights = weights / _tf.reduce_sum(weights, axis=0, keepdims=True)

        w_mu = _tf.reduce_sum(weights[:, :, :, None] * all_mu, axis=0)
        w_var = _tf.reduce_sum(weights * all_var, axis=0)
        w_explained_var = _tf.reduce_sum(weights * all_explained_var, axis=0)

        return w_mu, w_var, w_explained_var

    def kl_divergence(self):
        return _tf.constant(0.0, _tf.float64)


class Exponentiation(_FunctionalLatentVariable):
    """
    The exponential of a latent variable: a field that is always positive.

    Each output is ``exp(sqrt(amp_scale) * f + amp_mean)`` of its parent's
    output ``f``, the two parameters trained, and its moments are those of
    the log-normal that makes. Meant as an amplitude multiplied into another
    branch, so a field's variability can change from place to place. The
    output is no longer Gaussian, so no inducing points pass through it and
    nothing that needs them can sit above it.

    Parameters
    ----------
    parent
        The latent variable to exponentiate; the output has its size.
    name
        The node's name, numbered within the tree.
    """
    _GAUSSIAN = False

    def __init__(self, parent, name=None):
        super().__init__(parent, name=name)
        self._add_parameter("amp_mean", _gpr.RealParameter(0, -5, 5))
        self._add_parameter(
            "amp_scale", _gpr.PositiveParameter(0.25, 0.01, 10))
        self._size = parent.size
        self.propagates_inducing_points = False

    # def refresh(self, jitter=1e-6):
        # amp_mean = self.parameters["amp_mean"].get_value()
        # amp_scale = self.parameters["amp_scale"].get_value()

        # self.parent.refresh(jitter)

        # if self.parent.inducing_points is not None:
        #     ip = self.parent.inducing_points
        #     ip_var = self.parent.inducing_points_variance
        #
        #     ip = ip * _tf.sqrt(amp_scale) + amp_mean
        #     ip_var = ip_var * amp_scale
        #
        #     amp_mu = _tf.exp(ip) * (1 + 0.5 * ip_var)
        #     amp_var = _tf.exp(2 * ip) * ip_var * (1 + ip_var)
        #
        #     self.inducing_points = amp_mu
        #     self.inducing_points_variance = amp_var

    def kl_divergence(self):
        return _tf.constant(0.0, _tf.float64)

    def propagate(self, inputs):
        with _tf.name_scope("exponentiation_prediction"):
            amp_mean = self.parameters["amp_mean"].get_value()
            amp_scale = self.parameters["amp_scale"].get_value()

            mean, var = self.parent.propagate(inputs)
            mu = _tf.transpose(mean)[:, :, None]
            var = _tf.transpose(var)
            explained_var = self.parent._explained_var

            mu = mu * _tf.sqrt(amp_scale) + amp_mean
            var = var * amp_scale
            explained_var = explained_var * amp_scale

            amp_mu = _tf.exp(mu) * (1 + 0.5 * var[:, :, None])
            amp_var = _tf.exp(2 * mu[:, :, 0]) * var * (1 + var)
            self._explained_var = _tf.exp(2 * mu[:, :, 0]) \
                                  * (var + explained_var) \
                                  * (1 + var + explained_var) \
                                  - amp_var

            return _tf.transpose(amp_mu[:, :, 0]), _tf.transpose(amp_var)

    def simulate(self, n_sim, seed=(0, 0)):
        amp_mean = self.parameters["amp_mean"].get_value()
        amp_scale = self.parameters["amp_scale"].get_value()
        sims = self.parent.simulate(n_sim, seed)
        return _tf.exp(sims * _tf.sqrt(amp_scale) + amp_mean)


class Multiply(_Operation):
    """
    The product of latent variables of one size, output by output.

    The mean and variance are those of a product of independent variables,
    and each realization is the product of the parents' realizations. The
    usual use is an amplitude times a field, the amplitude an
    `Exponentiation`. A product of Gaussians is not Gaussian, so no inducing
    points pass through it.

    Parameters
    ----------
    latent_variables
        The latent variables to multiply, all of the same size.
    name
        The node's name, numbered within the tree.
    """
    _GAUSSIAN = False
    _SHIFTS_PARENT_SEEDS = True

    def __init__(self, *latent_variables, name=None):
        super().__init__(*latent_variables, name=name)
        self._size = self._common_size()
        self.propagates_inducing_points = False

    def refresh(self, jitter=1e-6):
        for lat in self.parents:
            lat.refresh(jitter)

    def propagate(self, inputs):
        all_mu = []
        all_var = []
        all_explained_var = []

        for v in self.parents:
            mean, var = v.propagate(inputs)
            all_mu.append(_tf.transpose(mean)[:, :, None])
            all_var.append(_tf.transpose(var))
            all_explained_var.append(v._explained_var)

        all_mu = _tf.stack(all_mu, axis=0)
        all_var = _tf.stack(all_var, axis=0)
        all_explained_var = _tf.stack(all_explained_var, axis=0)

        pred_mu = _tf.reduce_prod(all_mu, axis=0)
        pred_var = _tf.reduce_prod(all_mu[:, :, :, 0] ** 2 + all_var, axis=0) \
                   - _tf.reduce_prod(all_mu[:, :, :, 0] ** 2, axis=0)

        self._explained_var = \
            _tf.reduce_prod(
                all_mu[:, :, :, 0] ** 2 + all_var + all_explained_var,
                axis=0) \
            - _tf.reduce_prod(all_mu[:, :, :, 0] ** 2, axis=0) \
            - pred_var

        return _tf.transpose(pred_mu[:, :, 0]), _tf.transpose(pred_var)

    def simulate(self, n_sim, seed=(0, 0)):
        all_sims = _tf.stack(
            [v.simulate(n_sim, [seed[0] + i, seed[1]])
             for i, v in enumerate(self.parents)], axis=0)
        return _tf.reduce_prod(all_sims, axis=0)

    # def predict_directions(self, x, dir_x, jitter=1e-6):
    #     all_mu = []
    #     all_var = []
    #     all_explained_var = []
    #
    #     for i, v in enumerate(self.parents):
    #         mu, var, explained_var = v.predict_directions(x, dir_x, jitter)
    #         all_mu.append(mu)
    #         all_var.append(var)
    #         all_explained_var.append(explained_var)
    #
    #     all_mu = _tf.stack(all_mu, axis=0)
    #     all_var = _tf.stack(all_var, axis=0)
    #
    #     pred_mu = _tf.reduce_prod(all_mu, axis=0)
    #     pred_var = _tf.reduce_prod(all_mu[:, :, :, 0] ** 2 + all_var, axis=0) \
    #                - _tf.reduce_prod(all_mu[:, :, :, 0] ** 2, axis=0)
    #
    #     pred_explained_var = \
    #         _tf.reduce_prod(
    #             all_mu[:, :, :, 0] ** 2 + all_var + all_explained_var,
    #             axis=0) \
    #         - _tf.reduce_prod(all_mu[:, :, :, 0] ** 2, axis=0) \
    #         - pred_var
    #
    #     return pred_mu, pred_var, pred_explained_var

    def kl_divergence(self):
        return _tf.constant(0.0, _tf.float64)


class GaussianMixture(_Operation):
    """
    A mixture of latent variables, weighted by the softmax of others.

    `weights` holds one latent variable per component, in the components'
    order: the first latent variable of `weights` weighs the first
    component, the second the second, and so on. At every location the
    softmax of the weights, scaled by a trained amplitude, gives each
    component its share, and the output is the components' sum under those
    shares -- a field that follows one component where its weight
    dominates and passes smoothly to another where the weights change
    places. The amplitude sets how sharp the passage is: a large one makes
    each realization nearly one component at a time, a small one blends
    them.

    The mixture is computed realization by realization, from the
    realizations of the weights and of the components, so it keeps
    whatever those share through common parents. The output is not
    Gaussian: a model trains the likelihood of a leaf above this node on
    its realizations, and no inducing points pass through it.

    Build the GP nodes of the weights and of the components with
    `bias=True`: a component's level is what tells one regime from another,
    and a weight's level is a component's share away from the data. At
    zero mean the regimes gate of the tests finds no switch in seven seeds.

    Parameters
    ----------
    weights
        A node of one latent variable per component, in the order of
        `components`.
    components
        Two or more nodes of one common size, which is the output's size.
        Their order is the order of the weights' latent variables.
    n_nodes
        Quadrature points over the weights for the moments. A power of
        two keeps the Sobol sequence balanced.
    name
        A name for this node, shown in the printed network and accepted by
        `get_node`. Numbered automatically if omitted.

    Raises
    ------
    SizeIncompatibilityError
        If the weights do not have one latent variable per component, or
        the components differ in size.

    See Also
    --------
    ProductOfExperts : components weighted by their own variances.
    geoml.likelihood.Mixture : a mixture of noise laws, not of fields.

    Notes
    -----
    A component as flexible as the field it blends can fit every regime on
    its own, and then the weights never switch: give the components a
    smoother structure than the passage between regimes (a longer range).

    The mean and variance take the weights as independent of the
    components, and each weight as independent of the others: the softmax
    is averaged over `n_nodes` scrambled Sobol points of the weights'
    marginal Gaussians. Where the weights and the components share a
    parent the moments miss that correlation; the realizations do not.
    """
    _GAUSSIAN = False

    def __init__(self, weights, components, n_nodes=64, name=None):
        components = list(components)
        if len(components) < 2:
            raise ValueError("a mixture needs at least two components")
        super().__init__(weights, *components, name=name)
        self.weights = weights
        self.components = components
        if weights.size != len(components):
            raise SizeIncompatibilityError(
                "%s: one weight per component, but %s has size %d for %d "
                "components" % (self.name, weights.name, weights.size,
                                len(components)))
        sizes = [c.size for c in components]
        if not all(s == sizes[0] for s in sizes):
            raise SizeIncompatibilityError(
                "%s: all components must have the same size. Found %s."
                % (self.name, ", ".join("%s (size %d)" % (c.name, c.size)
                                        for c in components)))
        self._size = sizes[0]
        self.propagates_inducing_points = False

        # the weights' Gaussian sampled once, as `UncertainInputGP` samples
        # its input: scrambled Sobol through the normal quantile, the
        # scramble drawn from the package RNG, kept fixed so that a save
        # replays the same nodes
        self.n_nodes = int(n_nodes)
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            points = _rnd.sobol_engine(len(components), _rnd.rng()) \
                .random(self.n_nodes)
        nodes = _special.ndtri(points)
        self._add_parameter("nodes", _gpr.RealParameter(
            nodes, _np.full_like(nodes, -10.0), _np.full_like(nodes, 10.0),
            fixed=True))
        # the weights' variance multiplier: a GP node's prior variance is
        # one, which caps how sharp the softmax of its realizations can be
        self._add_parameter("amplitude", _gpr.PositiveParameter(1.0, 0.01, 100.0))

    def refresh(self, jitter=1e-6):
        for lat in self.parents:
            lat.refresh(jitter)

    def kl_divergence(self):
        return _tf.constant(0.0, _tf.float64)

    def _mixture_moments(self, w_mu, w_var, c_mu, c_var):
        """Mean and variance of the mixture, `[n, size]` each, from the
        weights' moments `[n, K]` and the components' `[K, n, size]`."""
        nodes = self.parameters["nodes"].get_value()            # [q, K]
        # the softmax at every node; the small constant keeps the root's
        # derivative finite where a variance is exactly zero
        latent = w_mu[None, :, :] \
            + _tf.sqrt(w_var + 1e-12)[None, :, :] * nodes[:, None, :]
        shares = _tf.nn.softmax(latent, axis=2)                 # [q, n, K]
        first = _tf.reduce_mean(shares, axis=0)                 # [n, K]
        second = _tf.reduce_mean(
            shares[:, :, :, None] * shares[:, :, None, :], axis=0)  # [n, K, K]

        mean = _tf.einsum("nk,knp->np", first, c_mu)
        raw = _tf.einsum("nkl,knp,lnp->np", second, c_mu, c_mu) \
            + _tf.einsum("nkk,knp->np", second, c_var)
        return mean, _tf.maximum(raw - mean ** 2, 0.0)

    def propagate(self, inputs):
        with _tf.name_scope("gaussian_mixture_prediction"):
            amplitude = self.parameters["amplitude"].get_value()
            w_mu, w_var = self.weights.propagate(inputs)
            w_mu = w_mu * _tf.sqrt(amplitude)
            w_var = w_var * amplitude
            w_exp = _tf.transpose(self.weights._explained_var) * amplitude
            c_mu, c_var, c_exp = [], [], []
            for c in self.components:
                mean, var = c.propagate(inputs)
                c_mu.append(mean)
                c_var.append(var)
                c_exp.append(_tf.transpose(c._explained_var))
            c_mu = _tf.stack(c_mu, axis=0)
            c_var = _tf.stack(c_var, axis=0)
            c_exp = _tf.stack(c_exp, axis=0)

            mean, var = self._mixture_moments(w_mu, w_var, c_mu, c_var)
            # what conditioning explained away: the variance with the
            # explained parts put back, less the variance without them
            _, total = self._mixture_moments(
                w_mu, w_var + w_exp, c_mu, c_var + c_exp)
            self._explained_var = _tf.transpose(_tf.maximum(total - var, 0.0))
            return mean, var

    def simulate(self, n_sim, seed=(0, 0)):
        # one seed for every parent, as `Stack` does: a node the weights and
        # a component share then draws the same realizations on both paths
        amplitude = self.parameters["amplitude"].get_value()
        shares = _tf.nn.softmax(
            self.weights.simulate(n_sim, seed) * _tf.sqrt(amplitude), axis=0)
        sims = _tf.stack([c.simulate(n_sim, seed) for c in self.components],
                         axis=0)                        # [K, size, n, n_sim]
        return _tf.reduce_sum(shares[:, None, :, :] * sims, axis=0)


class Add(_Operation):
    """
    The sum of latent variables of one size, output by output.

    Means, variances and realizations add up, the parents taken as
    independent. Inducing points pass through, summed, when every parent
    passes its own on and all of them grow from one input, so a GP can sit
    on the sum -- a trend plus a residual, or structures at several scales.

    Parameters
    ----------
    latent_variables
        The latent variables to add, all of the same size.
    name
        The node's name, numbered within the tree.
    """
    _SHIFTS_PARENT_SEEDS = True

    def __init__(self, *latent_variables, name=None):
        super().__init__(*latent_variables, name=name)
        self._size = self._common_size()
        self.propagates_inducing_points = self.same_root and all([p.propagates_inducing_points for p in self.parents])

    def refresh(self, jitter=1e-6):
        for lat in self.parents:
            lat.refresh(jitter)

        if self.propagates_inducing_points:
            all_ip, all_ip_var = [], []
            # every expert, the active ones under a subset, or the slots as
            # one
            for row in _aligned_points(self.parents, self.root):
                ip = _tf.stack([p for p, _ in row], axis=0)
                ip = _tf.reduce_sum(ip, axis=0)
                all_ip.append(ip)

                ip_var = _tf.stack([v for _, v in row], axis=0)
                ip_var = _tf.reduce_sum(ip_var, axis=0)
                all_ip_var.append(ip_var)

            self.inducing_points = tuple(all_ip)
            self.inducing_points_variance = tuple(all_ip_var)
            self.inducing_points_covariance = _combined_covariances(
                _aligned_covariances(self.parents, self.root), _added)

    def propagate(self, inputs):
        all_mu = []
        all_var = []
        all_explained_var = []
        chains = []

        for v in self.parents:
            moments = v.propagate(inputs)
            mean, var = moments
            chains.append(_chain_of(moments))
            all_mu.append(_tf.transpose(mean)[:, :, None])
            all_var.append(_tf.transpose(var))
            all_explained_var.append(v._explained_var)

        all_mu = _tf.stack(all_mu, axis=-1)
        all_var = _tf.stack(all_var, axis=-1)
        all_explained_var = _tf.stack(all_explained_var, axis=-1)

        all_mu = _tf.reduce_sum(all_mu, axis=-1)
        all_var = _tf.reduce_sum(all_var, axis=-1)
        self._explained_var = _tf.reduce_sum(all_explained_var, axis=-1)
        jitters = _jitters(self.parents)
        self._input_jitter = None if jitters is None else _tf.add_n(jitters)
        gaps = _gaps(self.parents)
        self._realization_gap = None if gaps is None else _tf.add_n(gaps)
        owns = _owns(self.parents)
        self._own_noise = None if owns is None else _tf.add_n(owns)

        experts = _sum_chains(chains) \
            if self.propagates_inducing_points and _wants_joint(self) \
            else None
        return _Moments(_tf.transpose(all_mu[:, :, 0]),
                        _tf.transpose(all_var), experts)

    def simulate(self, n_sim, seed=(0, 0)):
        all_sims = _tf.stack(
            [v.simulate(n_sim, [seed[0] + i, seed[1]])
             for i, v in enumerate(self.parents)], axis=-1)
        return _tf.reduce_sum(all_sims, axis=-1)

    # def predict_directions(self, x, dir_x, jitter=1e-6):
    #     all_mu = []
    #     all_var = []
    #     all_explained_var = []
    #
    #     for i, v in enumerate(self.parents):
    #         mu, var, explained_var = v.predict_directions(x, dir_x, jitter)
    #         all_mu.append(mu)
    #         all_var.append(var)
    #         all_explained_var.append(explained_var)
    #
    #     all_mu = _tf.stack(all_mu, axis=-1)
    #     all_var = _tf.stack(all_var, axis=-1)
    #     all_explained_var = _tf.stack(all_explained_var, axis=-1)
    #
    #     all_mu = _tf.reduce_sum(all_mu, axis=-1)
    #     all_var = _tf.reduce_sum(all_var, axis=-1)
    #     all_explained_var = _tf.reduce_sum(all_explained_var, axis=-1)
    #
    #     return all_mu, all_var, all_explained_var

    def kl_divergence(self):
        return _tf.constant(0.0, _tf.float64)


class Bias(_FunctionalLatentVariable):
    """
    Bias

    Adds a deterministic constant to its input.

    Parameters
    ----------
    parent
        The latent variable the constant is added to.
    scale : float
        The largest magnitude the constant may train to: each output's bias
        is kept within `-scale` and `scale`.
    name : str
        A name for the node. Numbered from its class when omitted.
    """
    def __init__(self, parent, scale=5, name=None):
        super().__init__(parent, name=name)
        self._size = parent.size

        self._add_parameter(
            "bias",
            _gpr.RealParameter(
                _np.zeros([self.size]),
                _np.zeros([self.size]) - scale,
                _np.zeros([self.size]) + scale
            )
        )

    def refresh(self, jitter=1e-6):
        bias = self.parameters["bias"].get_value()[None, :]

        self.parent.refresh(jitter)

        if self.propagates_inducing_points:
            self.inducing_points = tuple(ip + bias for ip in self.parent.inducing_points)
            self.inducing_points_variance = self.parent.inducing_points_variance
            self.inducing_points_covariance = \
                self.parent.inducing_points_covariance

    def kl_divergence(self):
        return _tf.constant(0.0, _tf.float64)

    def propagate(self, inputs):
        bias = self.parameters["bias"].get_value()
        parent = self.parent.propagate(inputs)
        mean, var = parent
        self._explained_var = self.parent._explained_var
        self._input_jitter = self.parent._input_jitter
        self._realization_gap = self.parent._realization_gap
        self._own_noise = self.parent._own_noise
        experts = _map_chain(_chain_of(parent), lambda m: m + bias,
                             lambda v: v) if _wants_joint(self) else None
        return _Moments(mean + bias[None, :], var, experts)

    def simulate(self, n_sim, seed=(0, 0)):
        bias = self.parameters["bias"].get_value()
        return self.parent.simulate(n_sim, seed) + bias[:, None, None]

    # def predict_directions(self, x, dir_x, step=1e-3):
    #     return self.parent.predict_directions(x, dir_x, step)


class Scale(_FunctionalLatentVariable):
    """
    Scale.

    Multiplies its input by a constant. The variance is multiplied by the square of the same value.
    """
    def __init__(self, parent, name=None):
        super().__init__(parent, name=name)
        self._size = parent.size

        self._add_parameter(
            "scale",
            _gpr.PositiveParameter(
                _np.ones([self.size]),
                _np.ones([self.size]) / 100,
                _np.ones([self.size]) * 10
            )
        )

    def refresh(self, jitter=1e-6):
        scale = self.parameters["scale"].get_value()[None, :]

        self.parent.refresh(jitter)

        if self.propagates_inducing_points:
            self.inducing_points = tuple(ip * _tf.sqrt(scale) for ip in self.parent.inducing_points)
            self.inducing_points_variance = tuple(ip_var * scale for ip_var in self.parent.inducing_points_variance)
            held = self.parent.inducing_points_covariance
            self.inducing_points_covariance = None if held is None \
                else tuple(c * scale[0] for c in held)

    def kl_divergence(self):
        return _tf.constant(0.0, _tf.float64)

    def propagate(self, inputs):
        scale = self.parameters["scale"].get_value()
        parent = self.parent.propagate(inputs)
        mean, var = parent
        self._explained_var = self.parent._explained_var * scale[:, None]
        jitter = self.parent._input_jitter
        self._input_jitter = None if jitter is None \
            else jitter * scale[:, None]
        gap = self.parent._realization_gap
        self._realization_gap = None if gap is None \
            else gap * scale[:, None]
        own = self.parent._own_noise
        self._own_noise = None if own is None else own * scale[:, None]
        experts = _map_chain(_chain_of(parent),
                             lambda m: m * _tf.sqrt(scale),
                             lambda v: v * scale) \
            if _wants_joint(self) else None
        return _Moments(mean * _tf.sqrt(scale[None, :]), var * scale[None, :],
                        experts)

    def simulate(self, n_sim, seed=(0, 0)):
        scale = self.parameters["scale"].get_value()
        return self.parent.simulate(n_sim, seed) \
            * _tf.sqrt(scale[:, None, None])

    def predict_directions(self, x, dir_x, step=1e-3):
        scale = self.parameters["scale"].get_value()

        mu, var, exp_var = self.parent.predict_directions(x, dir_x, step)

        mu = mu * _tf.sqrt(scale[:, None, None])
        var = var * scale[:, None]
        exp_var = exp_var * scale[:, None]

        return mu, var, exp_var


class RadialTrend(_FunctionalLatentVariable):
    """
    Radial trend.

    This node outputs a (hyper)spherical deterministic function, positive on the inside and negative on the outside.
    It can be made ellipsoidal or with a more complex shape depending on its parent nodes. Its main use is for
    implicit geological modelling.

    It will ignore the variance of its inputs.
    """
    def __init__(self, parent, size=1, name=None):
        """
        Initializer for RadialTrend.

        Parameters
        ----------
        parent
            Parent node.
        size : int
            Number of output functions to generate.
        name : str
            A name for this node.
        """
        super().__init__(parent, name=name)
        self._size = size

        self._add_parameter(
            "scale",
            _gpr.PositiveParameter(
                _np.ones([1, self.size]),
                _np.ones([1, self.size]) * 0.1,
                _np.ones([1, self.size]) * 10
            )
        )
        self._add_parameter(
            "center",
            _gpr.RealParameter(
                _np.zeros([self.parent.size, 1, self.size]),
                _np.zeros([self.parent.size, 1, self.size]) - 5,
                _np.zeros([self.parent.size, 1, self.size]) + 5
            )
        )

    def compute_trend(self, x):
        center = self.parameters["center"].get_value()
        scale = self.parameters["scale"].get_value()

        dif = x[:, :, None] - center
        dist = _tf.sqrt(_tf.reduce_sum(dif**2, axis=0) + 1e-12)  # [n_data, size]
        dist = dist / scale

        trend = _tf.where(
            _tf.greater(dist, 2.0),
            _tf.zeros_like(dist) - 1,
            _tf.where(
                _tf.less(dist, 1.0),
                1 - dist ** 2,
                dist**2 - 4*dist + 3
            )
        )

        return _tf.transpose(trend)

    def compute_trend_gradient(self, x):
        center = self.parameters["center"].get_value()
        scale = self.parameters["scale"].get_value()

        dif = x[:, :, None] - center
        dist = _tf.sqrt(_tf.reduce_sum(dif**2, axis=0) + 1e-12)  # [n_data, size]
        dist_sc = dist / scale

        trend = _tf.where(
            _tf.greater(dist_sc, 2.0),
            _tf.zeros_like(dist_sc),
            _tf.where(
                _tf.less(dist_sc, 1.0),
                - 2*dist_sc,
                2*dist_sc - 4
            )
        )

        trend = trend[:, :, None] / dist[:, :, None] * x[:, None, :]

        return _tf.transpose(trend, [1, 0, 2])

    def refresh(self, jitter=1e-6):
        self.parent.refresh(jitter)

        if self.propagates_inducing_points:
            self.inducing_points = tuple(
                _tf.transpose(self.compute_trend(_tf.transpose(ip)))
                for ip in self.parent.inducing_points
            )
            # deterministic, one column per output
            self.inducing_points_variance = tuple(
                _tf.zeros_like(ip) for ip in self.inducing_points
            )

    def kl_divergence(self):
        return _tf.constant(0.0, _tf.float64)

    def propagate(self, inputs):
        mean, _ = self.parent.propagate(inputs)
        trend = self.compute_trend(_tf.transpose(mean))
        self._sim_state = (trend,)
        self._explained_var = _tf.zeros_like(trend)
        # certain, on a certain input: a random one is refused under the
        # expected kernel, its variance being dropped here
        experts = _held_by_all(self, _tf.transpose(trend)) \
            if _wants_joint(self) else None
        return _Moments(_tf.transpose(trend),
                        _tf.zeros_like(_tf.transpose(trend)), experts)

    def simulate(self, n_sim, seed=(0, 0)):
        (trend,) = self._swept()
        return _tf.tile(trend[:, :, None], [1, 1, n_sim])

    def predict_directions(self, x, dir_x, step=1e-3):
        mu, var, explained_var = self.parent.predict_directions(x, dir_x, step)

        grad = self.compute_trend_gradient(mu)
        mu = _tf.reduce_sum(grad * dir_x[:, None, :], axis=2)
        var = _tf.zeros_like(mu[:, :, 0])
        explained_var = _tf.zeros_like(mu[:, :, 0])

        return mu, var, explained_var


class GPWalk(_FunctionalLatentVariable):
    """
    A walk along an uncertain vector field.

    This node uses the vector field defined by its parent to move points in
    space: `n_steps` steps of `step` times the field, scaled by a trained
    amplitude, the field read again where each step lands. It learns
    non-stationary patterns -- a GP above it reads coordinates that the
    field has stretched and folded -- at the cost of the steps.

    The node's parent (a GP) defines the vector field and the parent's
    parent contains the coordinates that will be moved. Both must have the
    same size.

    Under the expected kernel (`GPOptions(propagation="joint")`, the default
    since 0.9.0) the field is one random field, the same at every step: a
    point carries its uncertainty and its covariance with every other point
    along, the field is read under the expected kernel with the uncertainty
    accumulated so far -- so an uncertain walker reads a weaker field and
    slows down -- and more steps refine the path rather than adding noise.
    `step * n_steps * amp` is the walk's reach, the field's strength: the
    amplitude trains unless `reach` holds it. The field's variance that
    its inducing points leave unexplained -- the whole prior far from them --
    moves each point on its own, so far from the data a walk is uncertain.
    Each realization walks a realization of the field. The walk adds no
    random variable of its own: the field's KL prices the deformation.
    Under the marginal rule of the versions before, a KL term prices the
    inducing points' displacement against the walk's spread instead, and
    `precision` shrinks the variance at each step; both are deprecated, and
    ignored here.

    Build the GP that reads the walk with `isotropic=True`. The walk
    already bends the space, so a range per dimension in its reader is a
    second way to say the same thing, and training settles the trade on a
    reader stretched along one axis over a near-certain walk -- intervals
    too narrow on new data. The anisotropy the model starts from belongs in
    the input's transform, where it carries what is known beforehand, and
    the reader's one range is relative to it.
    """
    def __init__(self, parent, step=0.01, n_steps=10, name=None,
                 reach=None):
        """
        Initializer for GPWalk.

        In principle the `step` argument does not need to be changed, as the underlying GP tends to adjust its
        amplitude to take larger or smaller steps in practice. A higher `n_steps` allows the model to have finer control
        of the points' trajectories at a higher computational cost.  `n_steps=5` seems to be the minimum possible
        for practical purposes.

        Parameters
        ----------
        parent
            Parent node. Must be a GP variant.
        step : float
            Size of the step at each iteration.
        n_steps : int
            Number of steps.
        name : str
            A name for this node.
        reach : float, optional
            The field's strength: how far the walk can carry a point, in
            the coordinates it walks, `step * n_steps * amp`. Given, the
            amplitude is set to `reach / (step * n_steps)` and held there,
            whatever its size -- the bounds a trained amplitude keeps to,
            0.01 to 100, do not apply to a held one; left out, it trains
            from 1 and the bound chooses the strength.
            Under the joint rule the bound settles on a short walk, which
            bends the space rather than folding it; a longer reach held
            fixed lets the walk fold it further, at a lower bound.
        """
        super().__init__(parent, name=name)

        # the field is read by interpolating a GP (`_GPNode.interpolate`)
        if not isinstance(parent, _GPNode):
            raise NodeIncompatibilityError(
                "%s: the parent must be a GP node, whose field moves the "
                "points; found %s, a %s"
                % (self.name, parent.name, type(parent).__name__))
        if parent.size != parent.parent.size:
            raise SizeIncompatibilityError(
                f"{self.name}: the parent node must have the same size as its own parent. "
                f"Found {parent.name} (size {parent.size}) and "
                f"{parent.parent.name} (size {parent.parent.size})."
            )

        self.walker = parent.parent
        self.field = parent
        self._size = parent.size

        self.step = step
        self.n_steps = n_steps

        # the amplitude's bounds keep training sane, and a held one is
        # never trained: they widen to take a given reach as it is, which
        # was clipped to them before (GeoScape's item 43)
        self.reach = reach
        held = None if reach is None else reach / (step * n_steps)
        self._add_parameter(
            "amp",
            _gpr.PositiveParameter(1, 0.01, 100) if held is None else
            _gpr.PositiveParameter(held, min(0.01, held), max(100, held),
                                   fixed=True)
        )
        self._add_parameter(
            "precision",
            _gpr.PositiveParameter(0.1, 0.01, 100)
        )
        # under the expected kernel, the walked inducing points'
        # sensitivities to their starts and to the field (see `_joint_walk`)
        self.walk_a = None
        self.walk_h = None

    def cache_prediction_state(self):
        super().cache_prediction_state()
        if _slots_of(self.root) is None and self.walk_a is not None:
            self.walk_a = self._cache_tuple("walk_a", self.walk_a)
            self.walk_h = self._cache_tuple("walk_h", self.walk_h)

    def _walk(self, x, x_var=None):
        """The moment stepping, stash-free: `refresh` walks the inducing
        points through here, and a stamp from that walk must not shadow the
        one a prediction's own sweep writes."""
        walker_mu, walker_var = self.walker.propagate(x, x_var)

        amp = self.parameters["amp"].get_value()
        prec = self.parameters["precision"].get_value()

        for _ in range(self.n_steps):
            field_mu, field_var = self.field.interpolate(
                walker_mu, walker_var)
            field_mu = _tf.transpose(field_mu[:, :, 0])
            field_var = _tf.transpose(field_var)

            walker_mu = walker_mu + self.step * field_mu * amp
            walker_var = walker_var + self.step * field_var * amp ** 2

            # Kalman filtering
            walker_var = walker_var / (prec + 1)

        return walker_mu, walker_var

    # ------------------------------------------------------------------ #
    # under the expected kernel
    # ------------------------------------------------------------------ #
    # The field is a GP whose realizations are `k(u, U) (alpha + R eta) + b`
    # -- `R` its `chol_r`, `eta` standard normals, `U` its inducing inputs,
    # the walker's outputs there -- one random field, the same at every
    # step. A point's deviation from its mean path is carried, linearized,
    # as its sensitivity to its own start (`a`, `[n, d, d]`) and to `eta`
    # (`h`, `[n, d, d, m]`): its variance and its covariance with any other
    # point, the walked inducing points included, follow in closed form. The
    # field is read at each step under the expected kernel with the
    # uncertainty accumulated so far, and its slope taken as the expected
    # gradient (Stein's lemma), so an uncertain walker reads a weaker,
    # smoother field. The covariance between a point's deviation and the
    # field values it meets is left out of the mean (second order).

    def _fields(self):
        """The field's state for each expert the walk computes: its inducing
        inputs and their variance, `alpha`, `chol_r`, `(K + D)^-1`, the bias
        and, under slots, the mask of real points -- one tuple per active
        expert, or one with a leading slot axis."""
        field = self.field
        if _slots_of(self.root) is not None:
            u, u_var = _slot_points(self.walker)
            return [(u, u_var, field.slots_alpha, field.slots_chol_r,
                     field.slots_cov_smooth_inv,
                     field.slots_bias[:, None, None], _slot_mask(self.root))]
        ids = _active_experts(self.root)
        us, u_vars = _points_of(self.walker, ids)
        return [(us[p], u_vars[p], field.alpha[p], field.chol_r[p],
                 field.cov_smooth_inv[p],
                 field.parameters["bias_%d" % i].get_value(), None)
                for p, i in enumerate(ids)]

    def _joint_walk(self, mean, var0, cov0, field):
        """Walks points from `mean` `[..., n, d]`, their variance `var0` and
        their covariance with the field's inducing inputs `cov0`
        `[..., n, m, d]` (None for none), along one expert's field. Returns
        the end `mean`, the sensitivities `a` and `h`, and the field's
        variance at the start `[..., d, n]`, which weighs the experts."""
        u, u_var, alpha, root_r, smooth_inv, bias, mask = field
        step = self.step * self.parameters["amp"].get_value()
        size = self.size
        eye = _tf.eye(size, dtype=_tf.float64)
        mean = _tf.broadcast_to(mean, _tf.concat(
            [_tf.shape(u)[:-2], _tf.shape(mean)[-2:]], 0)) \
            if mask is not None else mean
        lead = _tf.shape(mean)[:-1]
        a = _tf.broadcast_to(eye, _tf.concat([lead, [size, size]], 0))
        h = _tf.zeros(_tf.concat([lead, [size, size, _tf.shape(u)[-2]]], 0),
                      _tf.float64)
        # the field's variance its inducing points do not explain, 1 - k K^-1
        # k, small near them and the whole prior far from them: carried as
        # each point's sensitivity to normals of its own, the same along its
        # path and shared with no other point
        r = _tf.zeros(_tf.concat([lead, [size, size]], 0), _tf.float64)
        # R R^T + (K + D)^-1 = K^-1 for every output, the field's outputs
        # sharing its kernel: so the unexplained variance is one number per
        # walker, read through K^-1 once rather than per output
        broadcast = _broadcast_walk()
        if broadcast:
            # `h R^T`, carried beside `h` so that the Stein term is one
            # contraction with the slope, updated through `cov R R^T` as `h`
            # through `cov R`: where the d x d updates are cheap, cheaper
            # than the product with `R` the term takes at every step
            rr = _tf.matmul(root_r, root_r, transpose_b=True)
            k_inv = rr[..., 0, :, :] + smooth_inv[..., 0, :, :]
            q = _tf.zeros_like(h)
        else:
            rr = q = None
            k_inv = _tf.matmul(root_r[..., 0, :, :], root_r[..., 0, :, :],
                               transpose_b=True) + smooth_inv[..., 0, :, :]
        start_var = None
        # where the steps do not fit the walk's share of the device, each is
        # recomputed in the backward pass rather than kept: the field's
        # expected kernel, its slope and every product made of them are
        # rebuilt from what one step hands the next, which is all a step
        # stores. Kept, they grew a training step's memory by about 4 GB a
        # step on a network of 32 experts of ~200 points, and five steps
        # needed 26 GB; recomputed, 60% less for 15% more time (the
        # changelog, 0.9.2) -- and on the folded section, where they fit,
        # recomputing them was 23% of a step
        run = _recomputed if not self._keeps_steps(mean, u) \
            else (lambda fn, *args: fn(*args))
        for k in range(self.n_steps):
            out = run(self._walk_step, k, size, step, u, u_var, alpha,
                      root_r, rr, k_inv, bias, mask, var0, cov0, mean, a, h,
                      q, r)
            if broadcast:
                mean, a, h, q, r = out[:5]
            else:
                mean, a, h, r = out[:4]
            if k == 0:
                start_var = out[-1]
        return mean, a, h, r, start_var

    # doubles a step keeps for the backward pass, per walker and inducing
    # point, at a field of size d: the expected kernel's `[n, m, d]` arrays
    # and the sensitivities' `[n, d, d, m]`. Measured 30-37 at d = 2 on the
    # folded section (0.82 GB more for 854 walkers of 357 inducing points
    # over ten steps, 2.36 and 2.45 GB at 775 points and at 2345 walkers),
    # taken as 9 d + 5 d^2, 38 at d = 2
    @staticmethod
    def _step_doubles(size):
        return 9 * size + 5 * size ** 2

    def _keeps_steps(self, mean, u):
        """Whether a training step keeps the steps of a walk from `mean`
        `[..., n, d]` along a field on `u` `[..., m, d]` rather than
        recomputing them: where the steps of every walk in the tree, for
        every expert each walks, the data and the inducing points alike,
        would fit `_WALK_SHARE` of the device's memory. A shape a trace
        does not know counts as `_QUADRATURE_ROWS` rows."""
        device = _device_bytes()
        if _WALK_SHARE <= 0.0 or device is None:
            return False
        rows = 1
        for dim in mean.shape[:-1]:
            rows *= _static(dim, _QUADRATURE_ROWS)
        kept = 8.0 * rows * _static(u.shape[-2], 1) * self.n_steps \
            * self._step_doubles(self.size)
        walks, seen, todo = 0, set(), [self.root]
        while todo:
            node = todo.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            walks += isinstance(node, GPWalk)
            todo.extend(getattr(node, "children", []))
        experts = 1 if _slots_of(self.root) is not None \
            else len(_active_experts(self.root))
        return kept * max(walks, 1) * 2 * experts <= _WALK_SHARE * device

    def _walk_step(self, k, size, step, u, u_var, alpha, root_r, rr, k_inv,
                   bias, mask, var0, cov0, mean, a, h, q, r):
        """Step `k` of `_joint_walk`: the walkers' new `mean`, `a`, `h`,
        `q` where it is carried (`rr`, `R R^T`, given) and `r`, and at the
        first step also the field's variance at the start."""
        eye = _tf.eye(size, dtype=_tf.float64)
        start_var = None
        v = _tf.reduce_sum(h ** 2, axis=[-2, -1]) \
            + _tf.reduce_sum(r ** 2, axis=-1)
        if var0 is not None:
            v = v + _tf.einsum("...de,...e->...d", a ** 2, var0)
        c = None if cov0 is None else \
            cov0 * _tf.linalg.diag_part(a)[..., :, None, :]
        # the field at the walkers, and its expected slope there, the
        # derivative in the walkers' mean in closed form
        cov, grad = self.field.expected_covariance(
            mean, v, u, u_var, c, gradient=True)
        if mask is not None:
            cov = cov * mask[..., None, :]
            grad = grad * mask[..., None, :, None]
        f = _tf.einsum("...nm,...smo->...ns", cov, alpha) + bias
        jac = _tf.einsum("...nmd,...smo->...nsd", grad, alpha)
        # a walker the field's uncertainty has pushed is correlated with
        # the field it meets: E[k(w, U) R eta] = E[grad k] Cov(w, eta) R
        # (Stein's lemma), zero at the first step
        if k > 0 and q is not None:
            f = f + _tf.einsum("...njd,...ndsj->...ns", grad, q)
        elif k > 0:
            f = f + _tf.einsum("...njd,...sjl,...ndsl->...ns",
                               grad, root_r, h)
        g = _tf.einsum("...nm,...sml->...snl", cov, root_r)
        # k K^-1 k = k (K + D)^-1 k + |k R|^2, for every output
        explained_all = _tf.reduce_sum(_tf.matmul(cov, k_inv) * cov,
                                       axis=-1)                # [..., n]
        g2 = _tf.reduce_sum(g ** 2, axis=-1)                   # [..., s, n]
        if k == 0:
            start_var = _tf.maximum(
                1.0 - (explained_all[..., None, :] - g2), 0.0)
        # what is left of the prior is unexplained
        left = _tf.broadcast_to(
            _tf.maximum(1.0 - explained_all, 0.0)[..., None, :],
            _tf.shape(g2))
        positive = left > 0.0
        sd = _tf.where(positive, _tf.sqrt(_tf.where(positive, left, 1.0)),
                       _tf.zeros_like(left))
        mean = mean + step * f
        if q is not None:
            a = a + step * _mixed(jac, a)
            h = h + step * (_mixed(jac, h) + _on_diagonal(g, eye))
            q = q + step * (
                _mixed(jac, q) + _on_diagonal(_tf.einsum(
                    "...nm,...smj->...snj", cov, rr), eye))
            r = r + step * (_mixed(jac, r) + eye * _tf.linalg.matrix_transpose(
                sd)[..., None, :])
            out = (mean, a, h, q, r)
        else:
            a = a + step * _tf.einsum("...ij,...jk->...ik", jac, a)
            h = h + step * (_tf.einsum("...ij,...jsq->...isq", jac, h)
                            + _tf.einsum("...snq,ds->...ndsq", g, eye))
            r = r + step * (_tf.einsum("...ij,...js->...is", jac, r)
                            + _tf.einsum("...sn,ds->...nds", sd, eye))
            out = (mean, a, h, r)
        return out + (start_var,) if k == 0 else out

    @staticmethod
    def _walked_covariance(a_x, h_x, a_y, h_y, cov0):
        """The covariance between the ends of two sets of walks, `[..., n,
        m, d]`: through the field, and through their starts' covariance
        `cov0` where they had one."""
        cov = _tf.einsum("...ndsq,...jdsq->...njd", h_x, h_y)
        if cov0 is not None:
            cov = cov + _tf.einsum("...nde,...jde,...nje->...njd",
                                   a_x, a_y, cov0)
        return cov

    @staticmethod
    def _walked_variance(a, h, r, var0):
        v = _tf.reduce_sum(h ** 2, axis=[-2, -1]) \
            + _tf.reduce_sum(r ** 2, axis=-1)
        if var0 is not None:
            v = v + _tf.einsum("...de,...e->...d", a ** 2, var0)
        return v

    def _joint_propagate(self, x, x_var):
        inputs = _inputs.as_inputs(x, x_var)
        x = inputs.x
        walker = self.walker.propagate(inputs)
        chain = _chain_of(walker)
        if chain is None:
            chain = _held_by_all(self, walker[0])
        slots = _slots_of(self.root)
        fields = self._fields()
        held_a = (self.slots_walk_a,) if slots is not None else self.walk_a
        held_h = (self.slots_walk_h,) if slots is not None else self.walk_h
        means, variances, covariances, start = [], [], [], []
        gaps, jacobians = [], []
        walker_gap = self.walker._realization_gap
        for e, field, a_z, h_z in zip(chain, fields, held_a, held_h):
            mean, a, h, r, start_var = self._joint_walk(
                e.mean, e.variance, e.covariance, field)
            means.append(mean)
            jacobians.append(a)
            variances.append(self._walked_variance(a, h, r, e.variance))
            # the realizations walk the field's explained part from the
            # walker's realization: they leave out each point's own
            # normals and what the walker's realizations left out
            gap = _tf.reduce_sum(r ** 2, axis=-1)
            if walker_gap is not None:
                gap = gap + _tf.einsum("...de,...e->...d", a ** 2,
                                       _tf.transpose(walker_gap))
            gaps.append(gap)
            if _wants_joint(self):
                covariances.append(self._walked_covariance(
                    a, h, a_z, h_z, e.covariance))
            start.append(start_var)
        if slots is not None:
            if _EXPERT_WEIGHTS == "coverage":
                weights = _tf.broadcast_to(_fixed_weights(
                    self.root, x, slots.ids, slots.mask)[:, None, :],
                    _tf.shape(start[0]))
            else:
                raw_w = _raw_variance_weights(start[0]) \
                    * slots.mask[:, None, None]
                weights = raw_w / _tf.reduce_sum(raw_w, axis=0,
                                                 keepdims=True)
            stacked_mean = _tf.transpose(means[0], [0, 2, 1])
            stacked_var = _tf.transpose(variances[0], [0, 2, 1])
            stacked_gap = _tf.transpose(gaps[0], [0, 2, 1])
        else:
            stacked_start = _tf.stack(start, axis=0)
            if _EXPERT_WEIGHTS == "coverage":
                weights = _tf.broadcast_to(_fixed_weights(
                    self.root, x, _active_experts(self.root))[:, None, :],
                    _tf.shape(stacked_start))
            else:
                weights = _GPNode.get_expert_weights(stacked_start)
            stacked_mean = _tf.stack([_tf.transpose(m) for m in means], 0)
            stacked_var = _tf.stack([_tf.transpose(v) for v in variances], 0)
            stacked_gap = _tf.stack([_tf.transpose(g) for g in gaps], 0)
        w_mean = _tf.reduce_sum(stacked_mean * weights, axis=0)
        w_var = _tf.reduce_sum(stacked_var * _variance_weights(weights),
                               axis=0)
        self._realization_gap = _tf.reduce_sum(
            stacked_gap * _variance_weights(weights), axis=0)
        experts = tuple(_Joint(m, v, c) for m, v, c in
                        zip(means, variances, covariances)) \
            if _wants_joint(self) else None
        self._sim_state = ("joint", weights)
        self._explained_var = _tf.zeros_like(w_var)
        self._support_shift = None
        # what a support's points are carried by from their row's centre
        # (`_support_propagate`)
        self._walk_parts = (
            [e.mean for e in chain], means, jacobians, variances,
            covariances or [None] * len(means), gaps, weights, walker[0])
        return _Moments(_tf.transpose(w_mean), _tf.transpose(w_var), experts)

    def _support_propagate(self, inputs):
        """The walk on a support (`docs/support.md`, D19): each row's
        centre walked, its points carried from it through the walk's
        Jacobian `a` -- `end_p = end_c + a (h_p - h_c)`, a point's ball
        through `a` as a variance is -- exact to first order in the
        support's size against the field's range, at one walker a row. The
        walk's own uncertainty is the centre's and every point of the row
        shares it (`within`); the balls are each point's own. The walker
        must be certain at the points but for its balls: an input, or a
        transform of one."""
        support = inputs.support
        m = _tf.shape(support.weights)[1]
        self._joint_propagate(
            _inputs._Inputs(inputs.x, inputs.uncertainty), None)
        origins, ends, jacobians, variances, covariances, gaps, weights, \
            centre_start = self._walk_parts
        points = self.walker.propagate(inputs)
        chain = _chain_of(points)
        if chain is None:
            chain = _held_by_all(self, points[0], points[1])
        if any(e.covariance is not None or e.within is not None
               for e in chain):
            raise NotImplementedError(
                "%s: a support is walked from its centre, which needs a "
                "walker certain at the support's points (an input); %s is "
                "not" % (self.name, self.walker.name))

        def at_points(t, axis):
            return _tf.repeat(t, m, axis=axis)

        means, point_vars, point_gaps, experts = [], [], [], []
        for e, origin, end, a, v, c, g in zip(chain, origins, ends, jacobians,
                                              variances, covariances, gaps):
            a_p = at_points(a, -3)                          # [..., N, d, d]
            lead = _tf.shape(a_p)[:-1]
            delta = _tf.broadcast_to(e.mean - at_points(origin, -2), lead)
            mean = at_points(end, -2) \
                + _tf.einsum("...nde,...ne->...nd", a_p, delta)
            ball = 0.0 if e.variance is None else _tf.einsum(
                "...nde,...ne->...nd", a_p ** 2,
                _tf.broadcast_to(e.variance, lead))
            means.append(mean)
            point_vars.append(at_points(v, -2) + ball)
            point_gaps.append(at_points(g, -2) + ball)
            if _wants_joint(self):
                shape = _tf.concat([_tf.shape(v)[:-1], [m, m],
                                    _tf.shape(v)[-1:]], 0)
                within = _tf.broadcast_to(v[..., :, None, None, :], shape)
                experts.append(_Joint(
                    mean, point_vars[-1],
                    None if c is None else at_points(c, -3), within))
        point_weights = at_points(weights, -1)
        if _slots_of(self.root) is not None:
            stacked_mean = _tf.transpose(means[0], [0, 2, 1])
            stacked_var = _tf.transpose(point_vars[0], [0, 2, 1])
            stacked_gap = _tf.transpose(point_gaps[0], [0, 2, 1])
            centre_mean = _tf.transpose(ends[0], [0, 2, 1])
        else:
            stacked_mean = _tf.stack([_tf.transpose(x) for x in means], 0)
            stacked_var = _tf.stack([_tf.transpose(x) for x in point_vars],
                                    0)
            stacked_gap = _tf.stack([_tf.transpose(x) for x in point_gaps],
                                    0)
            centre_mean = _tf.stack([_tf.transpose(x) for x in ends], 0)
        w_mean = _tf.reduce_sum(stacked_mean * point_weights, axis=0)
        held = _variance_weights(point_weights)
        w_var = _tf.reduce_sum(stacked_var * held, axis=0)
        self._realization_gap = _tf.reduce_sum(stacked_gap * held, axis=0)
        self._explained_var = _tf.zeros_like(w_var)
        # a realization at a point is its centre's, shifted as the mean is:
        # the experts' weights sum to one, so the shift is the blend's
        self._support_shift = (
            weights, centre_start,
            w_mean - at_points(_tf.reduce_sum(centre_mean * weights, 0), -1))
        self._sim_state = ("joint", point_weights)
        return _Moments(_tf.transpose(w_mean), _tf.transpose(w_var),
                        tuple(experts) if experts else None)

    def _joint_refresh(self):
        """The inducing points walked along each expert's field: their means,
        variances and, where a GP node reads them, covariances, with the
        sensitivities `propagate` needs for the data's covariance with
        them."""
        slots = _slots_of(self.root)
        if slots is not None:
            u, u_var = _slot_points(self.walker)
            starts = [(u, u_var, _slot_covariance(self.walker))]
        else:
            ids = _active_experts(self.root)
            us, u_vars = _points_of(self.walker, ids)
            starts = list(zip(us, u_vars, _covariances_of(self.walker, ids)))
        points, variances, covariances, a_all, h_all = [], [], [], [], []
        for (u, u_var, cov0), field in zip(starts, self._fields()):
            mean, a, h, r, _ = self._joint_walk(u, u_var, cov0, field)
            cov = self._walked_covariance(a, h, a, h, cov0)
            cov = 0.5 * (cov + _tf.einsum("...njd->...jnd", cov))
            # each point's own share of the unexplained variance, on the
            # diagonal only
            own = _tf.reduce_sum(r ** 2, axis=-1)                # [..., m, d]
            m_z = _tf.shape(own)[-2]
            cov = cov + _tf.eye(m_z, dtype=_tf.float64)[:, :, None] \
                * own[..., :, None, :]
            var = _tf.linalg.matrix_transpose(_tf.linalg.diag_part(
                _tf.einsum("...njd->...dnj", cov)))
            if slots is not None:
                m = u.shape[-2]
                points.append(_tf.reshape(mean, [-1, self.size]))
                variances.append(_tf.reshape(var, [-1, self.size]))
                covariances.append(_tf.reshape(cov, [-1, m, self.size]))
            else:
                points.append(mean)
                variances.append(var)
                covariances.append(cov)
            a_all.append(a)
            h_all.append(h)
        self.inducing_points = tuple(points)
        self.inducing_points_variance = tuple(variances)
        self.inducing_points_covariance = tuple(covariances) \
            if _wants_joint(self) else None
        if slots is not None:
            self.slots_walk_a, self.slots_walk_h = a_all[0], h_all[0]
            self.walk_a = self.walk_h = None
        else:
            self.walk_a, self.walk_h = tuple(a_all), tuple(h_all)

    def _joint_simulate(self, n_sim, seed):
        """Each realization walks a realization of the field -- the field's
        own normals, so that realization s of the walk rides realization s
        of the field -- from the walker's realization, and the experts are
        blended as the moments are. On a support, each row's centre is
        walked and its points take the centre's realization shifted as
        their means are (`_support_propagate`)."""
        _, weights = self._swept()
        step = self.step * self.parameters["amp"].get_value()
        field = self.field
        shift = getattr(self, "_support_shift", None)
        if shift is not None:
            weights, centre_start, shift = shift
            starts = _tf.broadcast_to(
                centre_start[None], _tf.concat([[n_sim],
                                                _tf.shape(centre_start)], 0))
        else:
            starts = _tf.transpose(self.walker.simulate(n_sim, seed),
                                   [2, 1, 0])
        slots = _slots_of(self.root)
        # with random features the field's realizations are functions, its
        # own (`BasicGP._field_coefficients`): `k(x, Z) c_s + phi(x) w_s +
        # bias`, so that realization s of the walk rides realization s of
        # the field, residual and all
        features = field._feature_kernel() and _pathwise()
        basis = weights_w = None
        if features:
            coefs, basis, weights_w = field._field_coefficients(n_sim, seed)
            weights_w = _tf.transpose(weights_w, [2, 0, 1])  # [S, size, J+1]
        if slots is not None:
            u, _ = _slot_points(self.walker)
            mask = _slot_mask(self.root)
            m = u.shape[-2]
            if features:
                coef = coefs
            else:
                drawn = [_tf.pad(_simulation_normals(
                    [self.size, n, n_sim], seed,
                    key=_expert_key(field.name, i)),
                    [[0, 0], [0, m - n], [0, 0]])
                    for i, n in enumerate(self.root.n_ip)]
                drawn.append(_tf.zeros([self.size, m, n_sim], _tf.float64))
                rnd = _tf.gather(_tf.stack(drawn), slots.ids)
                coef = field.slots_alpha + _tf.matmul(field.slots_chol_r,
                                                      rnd)
            groups = [(u, _tf.transpose(coef, [3, 0, 1, 2]),
                       field.slots_bias[:, None, None], mask)]
        else:
            ids = _active_experts(self.root)
            us, _ = _points_of(self.walker, ids)
            groups = []
            for p, i in enumerate(ids):
                if features:
                    coef = coefs[p]
                else:
                    rnd = _simulation_normals(
                        [self.size, self.root.n_ip[i], n_sim], seed,
                        key=_expert_key(field.name, i))
                    coef = field.alpha[p] + _tf.matmul(field.chol_r[p], rnd)
                groups.append((us[p], _tf.transpose(coef, [2, 0, 1]),
                               field.parameters["bias_%d" % i].get_value(),
                               None))
        ends = []
        # under the full variance, every realization at once through the
        # plain kernel (`_walk_realizations`); the field must read one
        # kernel with nothing trained in it, which the plain kernel takes
        batched = _FULL_VARIANCE and field._CONDITIONED_SECOND_MOMENT \
            and not field.kernel.parameters
        for u, coef, bias, mask in groups:
            if batched:
                ends.append(self._walk_realizations(
                    n_sim, starts, coef, u, bias, mask, step, basis,
                    weights_w))
                continue

            def walk(args, u=u, bias=bias, mask=mask):
                position, c = args[:2]
                if mask is not None:
                    position = _tf.broadcast_to(
                        position, _tf.concat([_tf.shape(u)[:1],
                                              _tf.shape(position)], 0))
                for _ in range(self.n_steps):
                    k = field.covariance_matrix(position, u)
                    if mask is not None:
                        k = k * mask[:, None, :]
                    velocity = _tf.einsum("...nm,...sm->...ns", k, c) + bias
                    if features:
                        velocity = velocity + _tf.einsum(
                            "...nj,sj->...ns",
                            field._features(position, basis), args[2])
                    position = position + step * velocity
                return position
            ends.append(_tf.map_fn(
                walk, (starts, coef) + ((weights_w,) if features else ()),
                fn_output_signature=_tf.float64))
        if slots is not None:
            # [n_sim, slots, n, d] -> [slots, d, n, n_sim]
            stacked = _tf.transpose(ends[0], [1, 3, 2, 0])
        else:
            stacked = _tf.stack([_tf.transpose(e, [2, 1, 0]) for e in ends],
                                axis=0)
        sims = _tf.reduce_sum(stacked * weights[..., None], axis=0)
        if shift is not None:
            m = _tf.shape(shift)[1] // _tf.shape(sims)[1]
            sims = _tf.repeat(sims, m, axis=1) + shift[:, :, None]
        return sims

    # bytes a realization of the walk holds per element of its `[n, m]`
    # kernel: the kernel, the distances and the expansion's terms
    _WALK_BYTES = 48

    def _walk_realizations(self, n_sim, starts, coef, u, bias, mask, step,
                           basis=None, weights_w=None):
        """`_joint_simulate`'s walk for one group, every realization at once
        rather than one by one (`tf.map_fn`): `starts` `[S, n, d]`, `coef`
        `[S, ..., size, m]`, the field read through `_plain_covariance`'s
        distance expansion, plus `phi(x) w_s` where the field draws through
        random features (`basis`, `weights_w` `[S, size, J + 1]`), a chunk of
        realizations at a time under the memory budget (`_chunked_map`,
        compiled under `_realization_xla`). Returns `[S, ..., n, d]`. On the
        folded-ore model the realizations walked one at a time were nearly
        half of a grid prediction."""
        field = self.field
        lead = int(mask.shape[0]) if mask is not None else 1
        rows = _static(starts.shape[-2], _QUADRATURE_ROWS)
        per_draw = self._WALK_BYTES * lead * rows * _static(u.shape[-2], 1)
        features = basis is not None
        if features:
            # the phases, the cosines and the sines, `[..., n, J / 2]` each,
            # and the features they make
            per_draw += 8 * 5 * lead * rows * field._basis_size(basis)
        chunk = _chunk_of(n_sim, per_draw)
        n_chunks = n_sim // chunk
        ranges = field.parameters["ranges"].get_value()
        masked = mask is not None
        if not masked:
            mask = _tf.ones([1], _tf.float64)
        if not features:
            basis = (_tf.zeros([1, 1], _tf.float64),) * 3
            weights_w = _tf.zeros([n_sim, 1, 1], _tf.float64)

        def walk(c, starts, coef, u, bias, mask, step, ranges, weights_w,
                 *basis):
            # static-size gathers, as in `_pathwise_simulate`'s draw
            taken = c * chunk + _tf.range(chunk)
            position = _tf.gather(starts, taken)               # [c, n, d]
            c_coef = _tf.gather(coef, taken)
            c_w = _tf.gather(weights_w, taken)            # [c, size, J + 1]
            if masked:
                # every slot walks the realization from the same start
                position = _tf.broadcast_to(
                    position[:, None], _tf.concat(
                        [_tf.shape(position)[:1], _tf.shape(u)[:1],
                         _tf.shape(position)[1:]], 0))
                c_w = c_w[:, None]
            for _ in range(self.n_steps):
                k = field.kernel.kernelize(_plain_distance(position, u,
                                                           ranges))
                if masked:
                    k = k * mask[:, None, :]
                velocity = _tf.einsum("...nm,...sm->...ns", k, c_coef) \
                    + bias
                if features:
                    velocity = velocity + _tf.einsum(
                        "...nj,...sj->...ns", _feature_values(
                            position / _tf.reshape(ranges, [-1]), *basis),
                        c_w)
                position = position + step * velocity
            return position

        return _chunked_map(walk, [starts, coef, u, _tf.convert_to_tensor(
            bias, _tf.float64), mask, step, ranges, weights_w] + list(basis),
            n_chunks)

    def propagate(self, inputs):
        support = getattr(inputs, "support", None)
        if _JOINT_PROPAGATION:
            if support is not None:
                return self._support_propagate(inputs)
            return self._joint_propagate(inputs, None)
        if support is not None:
            raise NotImplementedError(
                "%s walks a support under the joint propagation only "
                "(GPOptions(propagation='joint'))" % self.name)
        walker_mu, walker_var = self._walk(inputs)
        self._sim_state = (walker_mu, walker_var)
        self._explained_var = _tf.zeros_like(_tf.transpose(walker_var))
        return walker_mu, walker_var

    def refresh(self, jitter=1e-6):
        self.field.refresh(jitter)
        if _JOINT_PROPAGATION:
            self._joint_refresh()
            return
        self.inducing_points_covariance = None
        self.walk_a = self.walk_h = None
        # self.inducing_points, self.inducing_points_variance = self.propagate(
        #     *self.root.get_root_inducing_points()
        # )

        root_ip, root_var = self.root.get_root_inducing_points()
        # every expert, the active ones under a subset, or the slots as one
        positions = [0] if _slots_of(self.root) is not None \
            else _active_experts(self.root)
        all_ip, all_ip_var = [], []
        for i in positions:
            ip, ip_var = self._walk(root_ip[i], root_var[i])
            all_ip.append(ip)
            all_ip_var.append(ip_var)
        self.inducing_points = tuple(all_ip)
        self.inducing_points_variance = tuple(all_ip_var)

    def kl_divergence(self):
        # return _tf.constant(0.0, _tf.float64)
        # mu_1 = self.parent.parent.inducing_points
        # var_1 = self.parent.parent.inducing_points_variance + 0.01

        # mu_2 = self.inducing_points
        # var_2 = self.inducing_points_variance

        # kl = 0.5 * _tf.reduce_sum(
        #     var_2 / var_1
        #     - self.root.n_ip
        #     + (mu_2 - mu_1)**2 / var_1
        #     + _tf.math.log(var_1 / var_2)
        # )
        # kl = 0.5 * _tf.reduce_sum((mu_2 - mu_1) ** 2 / var_2)

        slots = _slots_of(self.root)
        if slots is not None:
            total = _tf.reduce_sum(self.expert_kl_terms() * slots.mask)
        else:
            total = _tf.add_n(self.expert_kl_terms())
        if _JOINT_PROPAGATION:
            # `precision` is ignored under the expected kernel, and given a
            # zero gradient rather than none, which the optimizer would warn
            # about at every trace
            total = total + 0.0 * _tf.reduce_sum(
                self.parameters["precision"].get_value())
        return total

    def expert_kl_terms(self):
        """Each active expert's term of the walk's KL, in the order of the
        active experts; under slots a tensor over the slots, to which a
        padded point adds nothing.

        Under the marginal rule, the inducing points' displacement against
        the walk's own spread where they land. Under the expected kernel the
        walk adds no random variable of its own, so nothing: the field's KL
        prices the deformation. The displacement term did that job by a
        heuristic -- calibration 1.97 to 1.26 on the folded section's first
        seed, 2.24 on another -- and an isotropic GP reading the walk scored
        -6.1 a new hole on three seeds against its -10.7."""
        if _JOINT_PROPAGATION:
            if _slots_of(self.root) is not None:
                return _tf.zeros([_slots_of(self.root).size], _tf.float64)
            return [_tf.constant(0.0, _tf.float64)
                    for _ in _active_experts(self.root)]
        if _slots_of(self.root) is not None:
            mu_1, _ = _slot_points(self.walker)
            mu_2, var_2 = _slot_points(self)
            terms = 0.5 * _tf.reduce_sum((mu_2 - mu_1) ** 2 / var_2, axis=2)
            return _tf.reduce_sum(terms * _slot_mask(self.root), axis=1)
        ids = _active_experts(self.root)
        mu_1, _ = _points_of(self.walker, ids)
        mu_2, var_2 = _points_of(self, ids)
        return [0.5 * _tf.reduce_sum((b - a) ** 2 / v)
                for a, b, v in zip(mu_1, mu_2, var_2)]

    def compute_path(self, x, x_var=None):
        walker_mu, walker_var = self.walker.propagate(x, x_var)

        amp = self.parameters["amp"].get_value()
        prec = self.parameters["precision"].get_value()

        all_mu = [walker_mu]
        all_var = [walker_var]
        for _ in range(self.n_steps):
            field_mu, field_var = self.field.interpolate(
                walker_mu, walker_var)
            field_mu = _tf.transpose(field_mu[:, :, 0])
            field_var = _tf.transpose(field_var)

            walker_mu = walker_mu + self.step * field_mu * amp
            walker_var = walker_var + self.step * field_var * amp ** 2
            walker_var = walker_var / (prec + 1)

            all_mu.append(walker_mu)
            all_var.append(walker_var)
        all_mu = _tf.stack(all_mu, axis=0)
        all_var = _tf.stack(all_var, axis=0)

        return all_mu, all_var

    def simulate(self, n_sim, seed=(0, 0)):
        if isinstance(self._swept()[0], str):
            return self._joint_simulate(n_sim, seed)
        walker_mu, walker_var = self._swept()
        mu = _tf.transpose(walker_mu)[:, :, None]
        var = _tf.transpose(walker_var)

        # samples are coherent among data points
        rnd = _simulation_normals([self.size, 1, n_sim], seed,
                                  key=self.name)
        return mu + rnd * _tf.sqrt(var[:, :, None])


# class GaussianInput(_RootLatentVariable):
#     def __init__(self, inducing_points, fix_inducing_points=True,
#                  center=False):
#         super().__init__()
#         self._size = inducing_points.coordinates.shape[1]
#         self.bounding_box = inducing_points.bounding_box
#
#         self.n_ip = inducing_points.coordinates.shape[0]
#         self._add_parameter(
#             "inducing_points",
#             _gpr.RealParameter(
#                 inducing_points.coordinates,
#                 _np.tile(self.bounding_box.min, [self.n_ip, 1]),
#                 _np.tile(self.bounding_box.max, [self.n_ip, 1]),
#                 fixed=fix_inducing_points
#             ))
#         self._add_parameter(
#             "inducing_points_variance",
#             _gpr.PositiveParameter(
#                 _np.ones_like(inducing_points.coordinates),
#                 _np.ones_like(inducing_points.coordinates) * 0.01,
#                 _np.ones_like(inducing_points.coordinates) * 10
#             ))
#
#         self.center = _np.zeros_like(self.bounding_box.max)
#         if center:
#             self.center = 0.5 * (self.bounding_box.min + self.bounding_box.max)
#
#     def get_root_inducing_points(self):
#         ip = self.parameters["inducing_points"].get_value()
#         ip_var = self.parameters["inducing_points_variance"].get_value()
#         return ip, ip_var
#
#     def refresh(self, jitter=1e-6):
#         with _tf.name_scope("basic_input_refresh"):
#             self.inducing_points = \
#                 self.parameters["inducing_points"].get_value() - self.center
#             self.inducing_points_variance = \
#                 self.parameters["inducing_points_variance"].get_value()
#
#     def propagate(self, x, x_var=None):
#         return x - self.center, x_var
#
#     def kl_divergence(self):
#         return _tf.constant(0.0, _tf.float64)
#
#     def predict(self, x, x_var=None, n_sim=1, seed=(0, 0)):
#         x = _tf.transpose(x - self.center)
#         x_var = _tf.transpose(x_var)
#         if n_sim > 0:
#             sims = _tf.tile(x[:, :, None], [1, 1, n_sim])
#             return x[:, :, None], x_var, sims, \
#                    _tf.zeros_like(x_var), _tf.zeros_like(x_var)
#         else:
#             return x[:, :, None], x_var


class MultiStructureGP(BasicGP):
    """
    Gaussian process with multiple structures.

    A linear combination of multiple kernels with (possibly) different ranges. The difference between using this node
    and applying a linear combination externally is that here the combination is at the kernel level instead of the
    latent variable level.
    """
    # its kernels are combined: no conditioned second moment yet
    _CONDITIONED_SECOND_MOMENT = False

    def __init__(self, parent, size=1, kernel=None, fix_range=False,
                 n_structures=2, weight_concentration="staircase",
                 range_prior=2.0, name=None, bias=False):
        """
        Initializer for MultiStructureGP.

        Parameters
        ----------
        parent
            Parent node.
        size : int
            Number of output functions.
        kernel
            The kernel to use for the covariance matrices. A fresh
            `Gaussian` if omitted.
        fix_range : bool
            Whether to force a unit range for all input dimensions.
        n_structures : int
            Number of kernels to combine (minimum 2).
        weight_concentration : str, float, or None
            The Dirichlet prior on the structure weights, which stay point
            estimates -- the prior's log-density joins the training
            objective. `"staircase"` (the default) aligns the prior with
            the ranges: structure `n` starts with range `1 / (n + 1)`, and
            its weight's share of the prior's peak follows the same
            ordering, so mass sits on the long-range structure until the
            data moves it to the short ones. The weights themselves still
            start uniform -- initializing them on the staircase was
            measured and rejected, since training never left that basin. A
            number gives a symmetric Dirichlet peaking at equal shares (it
            must exceed 1); `None` removes the prior, as in versions
            before 0.6.5.
        range_prior : float, optional
            Strength of the Gamma priors on the ranges, one per structure,
            each peaking at that structure's own starting range rather than
            at a common value -- a shared peak would fight the staircase the
            structures exist for. `None` removes them.
        name : str
            A name for this node.
        bias : bool
            Whether the prior mean is trained, as in `BasicGP`. Off by
            default.
        """
        if n_structures < 2:
            raise ValueError("a MultiStructureGP combines at least 2 "
                             "structures, got %r" % (n_structures,))
        self.n_structures = n_structures
        self.weight_concentration = weight_concentration
        super().__init__(parent, size, kernel, fix_range,
                         range_prior=range_prior, name=name, bias=bias)

    def _set_parameters(self):
        for i, n in enumerate(self.root.n_ip):
            self._add_parameter(
                f"alpha_white_{i}",
                _gpr.RealParameter(
                    _rnd.rng().normal(
                        scale=1e-3,
                        size=[self.size, n, 1]
                    ),
                    _np.zeros([self.size, n, 1]) - 10,
                    _np.zeros([self.size, n, 1]) + 10
                ))
            self._add_parameter(
                f"delta_{i}",
                _gpr.PositiveParameter(
                    _np.ones([self.size, n]),
                    _np.ones([self.size, n]) * 1e-6,
                    _np.ones([self.size, n]) * 1e2
                ))
            self._add_parameter(
                f"bias_{i}",
                _gpr.RealParameter(0, -5, 5, fixed=not self.trains_bias))

        concentration = self.weight_concentration
        if concentration == "staircase":
            # concentrations 1 + 2/(n+1): the prior's peak puts shares in
            # proportion to each structure's starting range. The weights
            # still START uniform -- initializing them on the staircase was
            # measured on Walker Lake against the exhaustive truth and
            # rejected: training never leaves that basin ([0.83, 0.10,
            # 0.07] against the [0.72, 0.13, 0.15] a uniform start finds
            # with or without the prior), and every truth-facing score is
            # worse. The prior alone improved all of them, on every seed.
            alpha = 1.0 + 2.0 / (_np.arange(self.n_structures) + 1.0)
        elif isinstance(concentration, str):
            # any other string would reach the comparison below and fail
            # there, on a TypeError naming neither the argument nor its
            # choices
            raise ValueError(
                "weight_concentration must be 'staircase', a number greater "
                "than 1, or None; got %r" % (concentration,))
        elif concentration is not None:
            if concentration <= 1.0:
                raise ValueError(
                    "weight_concentration must be greater than 1 for the "
                    "prior to peak at equal shares, got %r" % (concentration,))
            alpha = _np.full(self.n_structures, float(concentration))
        else:
            alpha = None

        self._add_parameter(
            "weights", _gpr.CompositionalParameter(
                _np.ones(self.n_structures) / self.n_structures))
        if alpha is not None:
            self.parameters["weights"].prior = _tfd.Dirichlet(
                _tf.constant(alpha, _tf.float64))

        for n in range(self.n_structures):
            self._add_parameter(
                f"ranges_{n}",
                _gpr.PositiveParameter(
                    _np.ones([1, 1, self.parent.size]) / (n + 1),
                    _np.ones([1, 1, self.parent.size]) * 1e-2,
                    _np.ones([1, 1, self.parent.size]) * 10,
                    fixed=self.fix_range
                )
            )
            if self.range_prior is not None:
                # each structure's prior peaks at its own starting range:
                # a common peak at 1 would fight the staircase
                self.parameters[f"ranges_{n}"].prior = _gamma_mode_one(
                    self.range_prior, mode=1.0 / (n + 1))

    def covariance_matrix(self, x, y, var_x=None, var_y=None):
        with _tf.name_scope("basic_covariance_matrix"):
            weights = self.parameters["weights"].get_value()
            cov_mats = []

            if var_x is None:
                var_x = _tf.zeros_like(x)
            if var_y is None:
                var_y = _tf.zeros_like(y)
            # leading axes broadcast, as in `BasicGP.covariance_matrix`
            var_x = var_x[..., :, None, :]
            var_y = var_y[..., None, :, :]

            # [..., n_data, n_data, n_dim]
            dif = x[..., :, None, :] - y[..., None, :, :]

            for n in range(self.n_structures):
                ranges = self.parameters[f"ranges_{n}"].get_value()

                total_var = ranges**2 + (var_x + var_y) / 2
                dist = _tf.sqrt(_tf.reduce_sum(dif ** 2 / total_var, axis=-1))
                cov = self.kernel.kernelize(dist)

                # normalization
                det_x = _tf.reduce_prod(var_x + ranges**2, axis=-1) ** (1 / 4)
                det_y = _tf.reduce_prod(var_y + ranges**2, axis=-1) ** (1 / 4)
                det_2 = _tf.sqrt(_tf.reduce_prod(total_var, axis=-1))

                norm = det_x * det_y / det_2

                # output
                cov = cov * norm * weights[n]
                cov_mats.append(cov)

            cov = _tf.add_n(cov_mats)
            return cov

    def expected_covariance(self, mean_x, var_x, mean_y, var_y, cov=None,
                            gradient=False):
        weights = self.parameters["weights"].get_value()
        parts = [_expected_kernel(self.kernel,
                                  self.parameters[f"ranges_{n}"].get_value(),
                                  mean_x, var_x, mean_y, var_y, cov, gradient)
                 for n in range(self.n_structures)]
        if not gradient:
            return _tf.add_n([p * weights[n] for n, p in enumerate(parts)])
        return (_tf.add_n([p[0] * weights[n] for n, p in enumerate(parts)]),
                _tf.add_n([p[1] * weights[n] for n, p in enumerate(parts)]))

    def _plain_covariance(self, x, y):
        weights = self.parameters["weights"].get_value()
        return _tf.add_n([
            self.kernel.kernelize(_plain_distance(
                x, y, self.parameters[f"ranges_{n}"].get_value())) * weights[n]
            for n in range(self.n_structures)])

    def _kernel_items(self):
        # every structure's components, each weighted by its structure: a
        # pair across two structures pairs Gaussians of two ranges
        weights = self.parameters["weights"].get_value()
        return [item for n in range(self.n_structures)
                for item in _kernel_items(
                    self.kernel, self.parameters[f"ranges_{n}"].get_value(),
                    weights[n])]


class GradientConstrainedInput(_RootLatentVariable):
    """
    Inputs constrained by structural data.

    This node uses a set of directional data to constrain the output's gradient. The output GP is considered to have
    zero gradient in the specified directions, flowing only in the orthogonal direction.
    """
    def __init__(self, inducing_points, directional_data,
                 covariance, size=1, fix_covariance=False, name=None):
        """
        Initializer for GradientConstrainedInput.

        The locations of the provided `directional_data` will be added to the inducing points set to better constrain
        the output.

        Parameters
        ----------
        inducing_points
            A `PointData` object, or a list of these objects.
        directional_data
            A `DirectionalData` object, or a list of these objects.
        covariance
            A covariance object, containing a kernel and transform.
        size : int
            Number of output variables.
        fix_covariance : bool
            Whether to fix the covariance's parameters during training.
        name : str
            A name for this node.
        """
        super().__init__(name=name)

        self._size = size
        # self.root_size = inducing_points.n_dim

        if not isinstance(inducing_points, (list, tuple)):
            inducing_points = (inducing_points, )
        self._n_experts = len(inducing_points)

        if not isinstance(directional_data, (list, tuple)):
            directional_data = (directional_data, )

        all_coords = _np.concatenate(
            [ip.coordinates for ip in inducing_points]
            + [ip.coordinates for ip in directional_data]
        )
        self.bounding_box = _data.BoundingBox.from_array(_data.bounding_box(all_coords)[0])

        self.covariance = self._register(covariance)
        self.covariance.set_limits(_data.PointData.from_array(all_coords))
        if fix_covariance:
            for p in self.covariance.all_parameters:
                p.fix()

        self.n_dir = tuple(d.n_data for d in directional_data)
        self.directional_data = directional_data

        self.base_inducing_points = tuple(
            _tf.constant(_np.unique(_np.concatenate([ip.coordinates, d.coordinates]), axis=0),
                         dtype=_tf.float64
                         )
            for ip, d in zip(inducing_points, directional_data)
        )

        # The inducing set is the deduplicated union of the user inducing points
        # and the directional-data locations, so n_ip must be derived from that
        # base set (refresh sizes the covariance blocks off it).
        self.n_ip = tuple(int(ip.shape[0]) for ip in self.base_inducing_points)

        self.inducing_points_variance = tuple(_tf.zeros([n, self.size], _tf.float64) for n in self.n_ip)

        # GP setup
        self.scale = None
        self.cov = None
        self.cov_chol = None
        self.cov_smooth = None
        self.cov_smooth_chol = None
        self.cov_smooth_inv = None
        self.chol_r = None
        self.alpha = None

        self.prior_cov = None
        self.prior_cov_inv = None
        self.prior_cov_chol = None

        self._set_parameters()

    def _set_parameters(self):
        for i, n in enumerate(self.root.n_ip):
            self._add_parameter(
                f"alpha_white_{i}",
                _gpr.RealParameter(
                    _rnd.rng().normal(
                        scale=1e-3,
                        size=[self.size, n, 1]
                    ),
                    _np.zeros([self.size, n, 1]) - 10,
                    _np.zeros([self.size, n, 1]) + 10
                ))
            self._add_parameter(
                f"delta_{i}",
                _gpr.PositiveParameter(
                    _np.ones([self.size, n]),
                    _np.ones([self.size, n]) * 1e-6,
                    _np.ones([self.size, n]) * 1e2
                ))
            self._add_parameter(
                f"bias_{i}",
                _gpr.RealParameter(0, -5, 5))

    def get_root_inducing_points(self):
        return self.base_inducing_points, self.inducing_points_variance

    def refresh(self, jitter=1e-6):
        with _tf.name_scope("constrained_input_refresh"):
            # constrained prior
            dir_coords = [_tf.constant(d.coordinates, _tf.float64)
                          for d in self.directional_data]
            dirs = [_tf.constant(d.directions, _tf.float64)
                          for d in self.directional_data]

            base_cov = tuple(
                self.covariance.self_covariance_matrix(ip)
                for ip in self.base_inducing_points
            )
            cross_cov = tuple(
                self.covariance.covariance_matrix_d1(ip, dc, d)
                for ip, dc, d in zip(self.base_inducing_points, dir_coords, dirs)
            )
            dir_cov = tuple(
                self.covariance.self_covariance_matrix_d2(dc, d)
                for dc, d in zip(dir_coords, dirs)
            )
            full_cov = tuple(
                _tf.concat([
                    _tf.concat([dc, _tf.transpose(cc)], axis=1),
                    _tf.concat([cc, bc], axis=1),
                ], axis=0)
                for bc, cc, dc in zip(base_cov, cross_cov, dir_cov)
            )

            self.scale = tuple(_tf.sqrt(_tf.linalg.diag_part(mat)) for mat in full_cov)
            full_cov = tuple(
                mat / sc[:, None] / sc[None, :]
                for mat, sc  in zip(full_cov, self.scale)
            )

            self.cov = full_cov

            # posterior: the gradient rows have no variational variance of
            # their own (`delta` zero there), which the simulations' root
            # divides by, so it takes the jitter there instead -- the
            # `(K + D)` side has the jitter on those rows already
            delta = tuple(self.parameters[f"delta_{i}"].get_value() for i in range(self.n_experts))
            root_delta = tuple(
                _tf.concat([_tf.fill([self.size, n], _tf.constant(
                    jitter, _tf.float64)), d], axis=1)
                for n, d in zip(self.n_dir, delta)
            )
            delta = tuple(
                _tf.concat([_tf.zeros([self.size, n], dtype=_tf.float64), d], axis=1)
                for n, d in zip(self.n_dir, delta)
            )
            alpha_white = tuple(self.parameters[f"alpha_white_{i}"].get_value() for i in range(self.n_experts))
            alpha_white = tuple(
                _tf.concat([_tf.zeros([self.size, n, 1], dtype=_tf.float64), a], axis=1)
                for n, a in zip(self.n_dir, alpha_white)
            )
            factors = [BasicGP._posterior_factors(c, d, a, jitter, r)
                       for c, d, a, r in zip(full_cov, delta, alpha_white,
                                             root_delta)]
            (self.cov_chol, self.cov_smooth_chol, self.cov_smooth_inv,
             self.chol_r, self.alpha) = (
                tuple(part) for part in zip(*factors))

            bias = [self.parameters[f'bias_{i}'].get_value() for i in range(self.n_experts)]

            self.inducing_points = []
            self.inducing_points_variance = []
            for i in range(self.n_experts):
                ip_i = self.base_inducing_points[i]
                # ipv_i = self.parent.inducing_points_variance[i]
                means = []
                pred_vars = []
                for j in range(self.n_experts):
                    ip_j = self.base_inducing_points[j]
                    cov_aa = self.covariance.covariance_matrix_d2(
                        dir_coords[i], dir_coords[j], dirs[i], dirs[j]
                    )
                    cov_ab = _tf.transpose(self.covariance.covariance_matrix_d1(ip_j, dir_coords[i], dirs[i]))
                    cov_ba = self.covariance.covariance_matrix_d1(ip_i, dir_coords[j], dirs[j])
                    cov_bb = self.covariance.covariance_matrix(ip_i, ip_j)
                    cov = _tf.concat([
                        _tf.concat([cov_aa, cov_ab], axis=1),
                        _tf.concat([cov_ba, cov_bb], axis=1)
                    ], axis=0)
                    means.append(_tf.einsum("ab,sbc->sac", cov, self.alpha[j]) + bias[j])
                    pred_vars.append(
                        1.0 - _tf.reduce_sum(
                            _tf.einsum("ab,sbc->sac", cov, self.cov_smooth_inv[j]) * cov[None, :, :],
                            axis=2, keepdims=False
                        )
                    )
                means = _tf.stack(means, axis=0)  # [n_experts, n_latent, n_data, 1]
                pred_vars = _tf.stack(pred_vars, axis=0)  # [n_experts, n_latent, n_data]
                weights = _GPNode.get_expert_weights(pred_vars)
                self.inducing_points.append(
                    _tf.transpose(_tf.reduce_sum(means[:, :, :, 0] * weights, axis=0))
                )
                self.inducing_points_variance.append(
                    _tf.transpose(_tf.reduce_sum(pred_vars * weights, axis=0))
                )


    def cache_prediction_state(self):
        super().cache_prediction_state()
        self.scale = self._cache_tuple("scale", self.scale)
        self.alpha = self._cache_tuple("alpha", self.alpha)
        self.cov_smooth_inv = self._cache_tuple(
            "cov_smooth_inv", self.cov_smooth_inv)
        self.chol_r = self._cache_tuple("chol_r", self.chol_r)

    def kl_divergence(self):
        with _tf.name_scope("constrained_KL_divergence"):
            all_kl = []
            for i in range(self.root.n_experts):
                delta = self.parameters[f"delta_{i}"].get_value()
                alpha_white = self.parameters[f"alpha_white_{i}"].get_value()

                tr = _tf.reduce_sum(self.cov_smooth_inv[i] * self.cov[i][None, :, :])
                fit = _tf.reduce_sum(alpha_white ** 2)
                det_1 = 2 * _tf.reduce_sum(_tf.math.log(
                    _tf.linalg.diag_part(self.cov_smooth_chol[i])))
                det_2 = _tf.reduce_sum(_tf.math.log(delta))
                kl = 0.5 * (- tr + fit + det_1 - det_2)

                all_kl.append(kl)

            return _tf.add_n(all_kl)

    def set_parameter_limits(self, data):
        self.covariance.set_limits(data)

    def propagate(self, inputs):
        if inputs.support is not None:
            raise NotImplementedError(
                "%s does not take a support; a BasicInput does" % self.name)
        x = inputs.x
        with _tf.name_scope("constrained_root_prediction"):
            cov_cross = [
                _tf.concat([
                    self.covariance.covariance_matrix_d1(x, coord.coordinates, dir.directions),
                    self.covariance.covariance_matrix(x, ip)
                ], axis=1)
                for ip, coord, dir in zip(
                    self.base_inducing_points,
                    self.directional_data,
                    self.directional_data
                )
            ]
            cov_cross = [mat / sc[None, :] for mat, sc in zip(cov_cross, self.scale)]

            bias = [self.parameters[f'bias_{i}'].get_value() for i in range(self.root.n_experts)]
            mu = [
                _tf.einsum("ab,sbc->sac", mat, vec) + b
                for mat, vec, b in zip(cov_cross, self.alpha, bias)
            ]

            explained_var = [
                _tf.reduce_sum(
                    _tf.einsum("ab,sbc->sac", m1, m2) * m1[None, :, :],
                    axis=2, keepdims=False
                )
                for m1, m2 in zip(cov_cross, self.cov_smooth_inv)
            ]
            var = _tf.stack([_tf.maximum(1.0 - v, 0.0) for v in explained_var], axis=0)

            weights = _GPNode.get_expert_weights(var)

            w_mu = _tf.reduce_sum(_tf.stack(mu, axis=0) * weights[:, :, :, None], axis=0)
            w_var = _tf.reduce_sum(_tf.stack(var, axis=0) * weights, axis=0)

            self._sim_state = (cov_cross, mu, weights)
            self._explained_var = _tf.reduce_sum(
                _tf.stack(explained_var, axis=0) * weights, axis=0)

            return _tf.transpose(w_mu[:, :, 0]), _tf.transpose(w_var)

    def simulate(self, n_sim, seed=(0, 0)):
        cov_cross, mu, weights = self._swept()
        with _tf.name_scope("constrained_root_simulation"):
            rnd = [
                _simulation_normals([self.size, n + d, n_sim], seed,
                                    key=self.name)
                for n, d in zip(self.n_ip, self.n_dir)
            ]
            sims = [
                _tf.einsum("ab,sbc->sac", a, _tf.matmul(b, c)) + d
                for a, b, c, d in zip(cov_cross, self.chol_r, rnd, mu)
            ]
            return _tf.reduce_sum(
                _tf.stack(sims, axis=0) * weights[:, :, :, None], axis=0)


# --------------------------------------------------------------------------- #
# the catalogue
# --------------------------------------------------------------------------- #
# What `geoml.catalogue` cannot read off a node: its category, its parents,
# how its output size follows from its arguments, and whether inducing points
# pass through it -- "parents" where they do exactly when every parent passes
# them on and all share one root. The arguments' types are declared too, the
# constructors here carrying no annotations. `test_catalogue.py` builds every
# node against these claims.
_NAME = {"type": "str"}
_SIZE = {"type": "int", "size_param": True, "constraints": {"min": 1}}
# `parents` is a list of slots, one per constructor parameter that takes
# parents -- empty for an input, two for `GaussianMixture`
_NO_PARENTS = []
_ONE_PARENT = [{"param": "parent", "min": 1, "max": 1}]
_PARENTS = [{"param": "latent_variables", "min": 1, "max": None}]


def _declared(category, parents, sizing, propagates, requires=False,
              label=None, stability=None, **params):
    entry = {"category": category, "parents": parents, "size": sizing,
             "propagates_inducing": propagates,
             "requires_propagation": requires,
             "params": dict(params, name=_NAME)}
    if label is not None:
        entry["label"] = label
    if stability is not None:
        entry["stability"] = stability
    return entry


# a prior's strength, None switching the prior off
_PRIOR = {"type": "float", "nullable": True,
          "constraints": {"exclusive_min": 0}}
_GP = dict(parent={"type": "node"}, size=_SIZE, kernel={"type": "ref:kernel"},
           fix_range={"type": "bool"}, isotropic={"type": "bool"},
           range_prior=_PRIOR, bias={"type": "bool"})
_INPUT = dict(inducing_points={"type": "data:PointData"},
              transform={"type": "ref:transform"},
              fix_transform={"type": "bool"}, center={"type": "bool"})

BasicInput._catalogue = _declared(
    "input", _NO_PARENTS, {"rule": "input_dimension"}, True, label="Input",
    **_INPUT)
GaussianInput._catalogue = _declared(
    "input", _NO_PARENTS, {"rule": "input_dimension"}, True,
    label="Uncertain input", stability="experimental", **_INPUT)
GradientConstrainedInput._catalogue = _declared(
    "input", _NO_PARENTS, {"rule": "param", "param": "size"}, True,
    label="Gradient-constrained input",
    inducing_points={"type": "data:PointData"},
    directional_data={"type": "data:DirectionalData"},
    covariance={"type": "ref:covariance"}, size=_SIZE,
    fix_covariance={"type": "bool"})

BasicGP._catalogue = _declared(
    "latent", _ONE_PARENT, {"rule": "param", "param": "size"}, "parents",
    requires=True, label="GP", **_GP)
AdditiveGP._catalogue = _declared(
    "latent", _ONE_PARENT, {"rule": "param", "param": "size"}, "parents",
    requires=True, label="Additive GP", stability="internal", **_GP)
UncertainInputGP._catalogue = _declared(
    "latent", _ONE_PARENT, {"rule": "param", "param": "size"}, "parents",
    requires=True, label="Uncertain-input GP", stability="experimental",
    n_nodes={"type": "int", "constraints": {"min": 1}}, **_GP)
MultiStructureGP._catalogue = _declared(
    "latent", _ONE_PARENT, {"rule": "param", "param": "size"}, "parents",
    requires=True, label="Multi-structure GP",
    n_structures={"type": "int", "constraints": {"min": 2}},
    weight_concentration={"type": "json"},
    **{k: v for k, v in _GP.items() if k != "isotropic"})

Linear._catalogue = _declared(
    "function", _ONE_PARENT, {"rule": "param", "param": "size"}, "parents",
    parent={"type": "node"}, size=_SIZE, unit_norm={"type": "bool"},
    weight_prior=_PRIOR)
SelectInput._catalogue = _declared(
    "function", _ONE_PARENT, {"rule": "len", "param": "columns"}, "parents",
    label="Select", parent={"type": "node"}, columns={"type": "int[]"})
Bias._catalogue = _declared(
    "function", _ONE_PARENT, {"rule": "same_as_parent"}, "parents",
    parent={"type": "node"},
    scale={"type": "float", "constraints": {"exclusive_min": 0}})
Scale._catalogue = _declared(
    "function", _ONE_PARENT, {"rule": "same_as_parent"}, "parents",
    parent={"type": "node"})
RadialTrend._catalogue = _declared(
    "function", _ONE_PARENT, {"rule": "param", "param": "size"}, "parents",
    label="Radial trend", parent={"type": "node"}, size=_SIZE)
GPWalk._catalogue = _declared(
    "function", [dict(_ONE_PARENT[0], category=["latent"])],
    {"rule": "same_as_parent"}, "parents", label="GP walk",
    parent={"type": "node"},
    step={"type": "float", "constraints": {"exclusive_min": 0}},
    n_steps={"type": "int", "constraints": {"min": 1}},
    reach={"type": "float", "nullable": True,
           "constraints": {"exclusive_min": 0}})
Exponentiation._catalogue = _declared(
    "function", _ONE_PARENT, {"rule": "same_as_parent"}, False,
    label="Exp", parent={"type": "node"})

Stack._catalogue = _declared(
    "operation", _PARENTS, {"rule": "sum"}, False,
    latent_variables={"type": "node[]"})
Concatenate._catalogue = _declared(
    "operation", _PARENTS, {"rule": "sum"}, "parents",
    latent_variables={"type": "node[]"})
LinearCombination._catalogue = _declared(
    "operation", _PARENTS, {"rule": "common"}, "parents",
    label="Linear combination", latent_variables={"type": "node[]"},
    unit_variance={"type": "bool"}, per_component={"type": "bool"},
    weight_concentration={"type": "float", "nullable": True,
                          "constraints": {"exclusive_min": 1}})
Add._catalogue = _declared(
    "operation", _PARENTS, {"rule": "common"}, "parents",
    latent_variables={"type": "node[]"})
ProductOfExperts._catalogue = _declared(
    "operation", _PARENTS, {"rule": "common"}, False,
    label="Product of experts", latent_variables={"type": "node[]"})
Multiply._catalogue = _declared(
    "operation", _PARENTS, {"rule": "common"}, False,
    latent_variables={"type": "node[]"})
GaussianMixture._catalogue = _declared(
    "operation",
    [{"param": "weights", "min": 1, "max": 1,
      "size": {"rule": "len", "param": "components"}},
     {"param": "components", "min": 2, "max": None}],
    {"rule": "common", "param": "components"}, False,
    label="Gaussian mixture", stability="internal",
    weights={"type": "node"}, components={"type": "node[]"},
    n_nodes={"type": "int", "constraints": {"min": 1}})

# What each class trains, under the names `parameters` holds them by, for a
# program offering to hold them fixed. An expert's own state (`alpha_white_i`,
# `delta_i`, `bias_i`) is left out: it is what the data fits, and a bias is
# governed by the node's `bias=`. So are `nodes`, a quadrature's points. Each
# is checked against the built class in `test_catalogue.py`.
_RANGES = {"name": "ranges",
           "fixed_when": {"argument": "fix_range", "equals": True}}
for _class, _trained in (
        (BasicGP, [_RANGES]), (AdditiveGP, [_RANGES]),
        (UncertainInputGP, [_RANGES]),
        (MultiStructureGP, [
            dict(_RANGES, name="ranges_{i}", per="n_structures"), "weights"]),
        # two columns over one are the two sides of a binary split, 1 and -1
        (Linear, [{"name": "weights",
                   "fixed_when": {"parent_size": 1, "argument": "size",
                                  "equals": 2}}]),
        (LinearCombination, ["weights"]),
        (Exponentiation, ["amp_mean", "amp_scale"]),
        (Bias, ["bias"]), (Scale, ["scale"]),
        (RadialTrend, ["scale", "center"]),
        (GPWalk, [{"name": "amp",
                   "fixed_when": {"argument": "reach", "differs": None}},
                  "precision"])):
    _class._catalogue["trainable"] = _trained
# What a node is and takes under `GPOptions(propagation="joint")`, the rules
# `VGPNetwork._check_expected_kernel` enforces. Parents lie below a node,
# and "below" means however many nodes lie between: `random`, its output is
# random to every node above it ("input" for a random input, the one kind
# `UncertainInputGP` reads); `random_below`, what it needs where a node below
# it is random -- "kernel" a kernel that takes an uncertain input, "inputs"
# random inputs only, "refused" none; `read_by_gp: False`, no GP node above
# it, directly or through nodes that pass the inducing points on;
# `field_kernel`, its field's kernel taking an uncertain input;
# `deep_moments_refused`, the `GPOptions.deep_moments` it refuses under
# `full_variance=True` where a random node other than an input lies below
# it. A node declaring nothing has no rule. Checked against the check
# itself in `test_catalogue.py`.
_GP_JOINT = {"random": True, "random_below": "kernel"}
for _class, _joint in (
        (BasicGP, _GP_JOINT), (MultiStructureGP, _GP_JOINT),
        (AdditiveGP, dict(_GP_JOINT, deep_moments_refused=["hinge", "blur"])),
        (UncertainInputGP, {"random": True, "random_below": "inputs",
                            "read_by_gp": False}),
        (GPWalk, {"random": True, "field_kernel": "uncertain_input"}),
        (GradientConstrainedInput, {"random": True, "read_by_gp": False}),
        (GaussianInput, {"random": "input"}),
        (RadialTrend, {"random_below": "refused"})):
    _class._catalogue["joint"] = _joint
# an argument holding fixed everything an object it was given trains
for _class, _param, _argument in (
        (BasicInput, "transform", "fix_transform"),
        (GaussianInput, "transform", "fix_transform"),
        (GradientConstrainedInput, "covariance", "fix_covariance")):
    _class._catalogue["fixes"] = [{"param": _param, "argument": _argument,
                                   "equals": True}]
