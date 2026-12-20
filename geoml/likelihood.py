# geoML - machine learning models for geospatial data
# Copyright (C) 2020  Ítalo Gomes Gonçalves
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

from scipy.linalg import helmert as _helmert
from scipy.special import ndtr as _scipy_ndtr, ndtri as _scipy_ndtri
import copy as _copy
import warnings as _warnings
from collections.abc import Sequence
from typing import Any as _Any

import geoml._types as _types
import geoml.stats.random as _rnd
import geoml.warping as _warp
import geoml.parameter as _gpr
import geoml.math.tf as _tftools
import geoml.math.interpolate as _gint
import geoml.stats.probability as _gmp
import geoml.stats.censored as _censored
import geoml.stats.completion as _completion
import geoml.latent.network as _network

import numpy as _np
import tensorflow as _tf
import tensorflow_probability as _tfp

_tfd = _tfp.distributions

# The rule used to integrate the likelihood noise out of a prediction when the
# warping mixes its components; see `_Likelihood._noise_nodes`. The seed is
# what keeps a scrambled sequence reproducible.
_SOBOL_NODES = 64
_SOBOL_SEED = 20260809
# Where the warping mixes and a GP node's uncertain input leaves a latent
# jitter, one scrambled Sobol rule of this many points over the noise and
# the jitter together (`_Likelihood._joint_points`), where the product of
# the 64 points with eight Gauss-Hermite nodes of the jitter took as many.
# On 200 cells of a GeoScape walk network (a 9-part composition, the jitter
# a third of a latent variance), against a 32 768-point joint rule: the
# value 0.008 of a measurement's standard deviation off at the median and
# 0.040 at the 99th percentile, the measurement variance 5.5% at the median,
# against 0.019, 0.089 and 11.6% for the product (2026-11-07).
_JOINT_NODES = 512

# How many equal-share nodes stand for the noise when a measurement is being
# described rather than integrated away; see `_Likelihood.measurement_samples`.
_MEASUREMENT_NODES = 32

_ROOTS_8 = _tf.constant(dtype=_tf.float64, value=[
    3.811869902073221168547189e-1,
    1.157193712446780194720766,
    1.981656756695842925854631,
    2.930637420257244019223503
])
_ROOTS_8 = _tf.concat([-_ROOTS_8[::-1], _ROOTS_8], axis=0)

_WEIGHTS_8 = _tf.constant(dtype=_tf.float64, value=[
    6.611470125582412910303848e-1,
    2.078023258148918795432488e-1,
    1.707798300741347545620225e-2,
    1.996040722113676192060810e-4
])
_WEIGHTS_8 = _tf.concat([_WEIGHTS_8[::-1], _WEIGHTS_8], axis=0)
_WEIGHTS_8 = _WEIGHTS_8 / _tf.reduce_sum(_WEIGHTS_8)

# a standard normal at the eight Gauss-Hermite nodes, for the latent jitter
# a GP node at an uncertain input leaves beside its realizations
_JITTER_NODES = _ROOTS_8 * _np.sqrt(2.0)

# The noise integral's nodes go through the warping's backward a chunk at a
# time, the chunk folded into the row axis: one node at a time, a 584-row
# batch of a GeoScape walk network spent 7.6 s of its 10.8 starting 512 small
# backward passes on the GPU, and 0.74 s with 64 a chunk (2026-11-07). A
# chunk takes at most this share of the quadrature's budget
# (`network._QUADRATURE_MEMORY`), counting `_BACKWARD_BYTES` per element of a
# node's values for what the backward holds beside them; the rows are the
# ones the call states (`network._QUADRATURE_ROWS`), never the traced shape,
# so every batch of a call sums its nodes in the same order.
_NOISE_BUDGET_SHARE = 0.25
_BACKWARD_BYTES = 64
# and never more nodes than this: 128 and 512 a chunk ran no faster than 64
# there (0.76 and 0.81 s against 0.74), and 512 held 3.2 GB of the GPU where
# the whole prediction had held 0.74
_MOST_PER_CHUNK = 64


def _lattice_step(n):
    """The generator of a rank-1 lattice of `n` points in the unit square
    close to the golden-ratio one: an integer prime to `n` near
    `0.618 n`."""
    step = max(1, int(round(0.6180339887498949 * n)))
    while _np.gcd(step, n) != 1:
        step += 1
    return step


_ROOTS_64 = _tf.constant(dtype=_tf.float64, value=[
    1.383022449870097241150498e-1,
    4.149888241210786845769291e-1,
    6.919223058100445772682193e-1,
    9.692694230711780167435415e-1,
    1.247200156943117940693565,
    1.525889140209863662948970,
    1.805517171465544918908774,
    2.086272879881762020832563,
    2.368354588632401404111511,
    2.651972435430635011005458,
    2.937350823004621809685339,
    3.224731291992035725848171,
    3.514375935740906211539951,
    3.806571513945360461165972,
    4.101634474566656714970981,
    4.399917168228137647767933,
    4.701815647407499816097538,
    5.007779602198768196443703,
    5.318325224633270857323650,
    5.634052164349972147249920,
    5.955666326799486045344567,
    6.284011228774828235418093,
    6.620112262636027379036660,
    6.965241120551107529242642,
    7.321013032780949201189569,
    7.689540164040496828447804,
    8.073687285010225225858791,
    8.477529083379863090564166,
    8.907249099964769757295973,
    9.373159549646721162545652,
    9.895287586829539021204461,
    1.052612316796054588332683e1
])
_ROOTS_64 = _tf.concat([-_ROOTS_64[::-1], _ROOTS_64], axis=0)

_WEIGHTS_64 = _tf.constant(dtype=_tf.float64, value=[
    2.713774249413039779455939e-1,
    2.329947860626780466505551e-1,
    1.716858423490837020007199e-1,
    1.084983493061868406330207e-1,
    5.873998196409943454968617e-2,
    2.720312895368891845383354e-2,
    1.075604050987913704946467e-2,
    3.622586978534458760667954e-3,
    1.036329099507577663456693e-3,
    2.509838985130624860823502e-4,
    5.125929135786274660821669e-5,
    8.788499230850359181443633e-6,
    1.258340251031184576157783e-6,
    1.495532936727247061102391e-7,
    1.465125316476109354926553e-8,
    1.173616742321549343542451e-9,
    7.615217250145451353314936e-11,
    3.959177766947723927236259e-12,
    1.628340730709720362084230e-13,
    5.218623726590847522957562e-15,
    1.280093391322438041639503e-16,
    2.351884710675819116957565e-18,
    3.152254566503781416121198e-20,
    2.982862784279851154478560e-22,
    1.911706883300642829958367e-24,
    7.861797788925910369099620e-27,
    1.929103595464966850301878e-29,
    2.549660899112999256604646e-32,
    1.557390624629763802300262e-35,
    3.421138011255740504327060e-39,
    1.679747990108159218666209e-43,
    5.535706535856942820575202e-49
])
_WEIGHTS_64 = _tf.concat([_WEIGHTS_64[::-1], _WEIGHTS_64], axis=0)
_WEIGHTS_64 = _WEIGHTS_64 / _tf.reduce_sum(_WEIGHTS_64)

# the shares of the 64 Gauss-Hermite nodes read as normal scores, where a
# nugget under a sharp noise is integrated over the noise's quantiles
# (`_noise_log_terms`): within 1e-5 nats of brute force on a Laplace noise
# where 64 equal-share midpoints missed by up to 4 nats in its tail; kept a
# hair inside (0, 1), where the outermost nodes carry no weight a float
# holds and a quantile and its gradient would be infinite
_NOISE_SHARES = _tf.clip_by_value(0.5 * _tf.math.erfc(-_ROOTS_64),
                                  1e-15, 1.0 - 1e-15)


def _support_weights(n_splits):
    """The weights of a support's points, ``[blocks, m]``, where `n_splits`
    is a weight matrix rather than a count of blocks; None otherwise. A
    block model's sub-blocks weigh alike, and pass their count; a support
    a container holds passes its weights, which may differ (a drillhole's
    intervals cut into different numbers of pieces, padded at weight
    zero)."""
    if n_splits is None or isinstance(n_splits, int):
        return None
    if len(getattr(n_splits, "shape", ())) != 2:
        return None
    return n_splits


def _by_block(x, weights):
    """`x` grouped by block, ``[blocks, m, ...]``, and the weights shaped to
    broadcast against it."""
    weights = _tf.cast(weights, x.dtype)
    grouped = _tf.reshape(
        x, _tf.concat([_tf.shape(weights), _tf.shape(x)[1:]], axis=0))
    shape = _tf.concat([_tf.shape(weights),
                        _tf.ones([_tf.rank(x) - 1], _tf.int32)], axis=0)
    return grouped, _tf.reshape(weights, shape)


def _aggregate(x, n_splits=None, fun=_tf.reduce_mean):
    if n_splits is None:
        return x
    weights = _support_weights(n_splits)
    if weights is not None:
        grouped, w = _by_block(x, weights)
        return _tf.reduce_sum(grouped * w, axis=1)

    # agg = _tf.stack([fun(y, axis=0) for y in _tf.split(x, n_splits, axis=0)], axis=0)
    # integer division: inside a graph with the rows unknown, `rows /
    # n_splits` became a multiplication by the reciprocal, 1496 / 187 came to
    # 7.99... and the cast to 7
    n = _tf.shape(x)[0] // n_splits
    agg = _tf.reshape(x, _tf.concat([[n_splits, n], _tf.shape(x)[1:]], axis=0))
    agg = fun(agg, axis=1)
    return agg


def _dispersion(x, n_splits=None):
    """How much a block's sub-blocks differ among themselves.

    The companion of `_aggregate`: that one takes the mean over a block's
    sub-blocks, this one their variance, over the same axis and the same
    grouping. It is the within-block dispersion -- what change of support is
    about -- and it is what says whether splitting a block would tell anyone
    anything: a block whose sub-blocks agree holds one value however finely it
    is cut.

    Read *before* `_aggregate`, and after the warping has been undone, so the
    spread is of grades rather than of the latent field. The two are not the
    same thing and only the first is reportable.

    Without a discretization the answer is *missing*, not zero: a location has
    no interior, and a block the model treats as its own centre has one it
    knows nothing about. Zero would read as "uniform inside", which is a claim
    nobody made. Divides by the number of sub-blocks, not by one less: they
    are the block, not a sample drawn from it.
    """
    if n_splits is None:
        return _tf.fill(_tf.shape(x), _tf.constant(_np.nan, dtype=x.dtype))
    weights = _support_weights(n_splits)
    if weights is not None:
        grouped, w = _by_block(x, weights)
        mean = _tf.reduce_sum(grouped * w, axis=1, keepdims=True)
        return _tf.reduce_sum(w * (grouped - mean) ** 2, axis=1)

    n = _tf.shape(x)[0] // n_splits
    grouped = _tf.reshape(
        x, _tf.concat([[n_splits, n], _tf.shape(x)[1:]], axis=0))
    return _tf.math.reduce_variance(grouped, axis=1)


def _cutoff_matrix(cutoffs, dtype):
    """Cut-offs as `(n_var, n_cutoffs)`, ready to broadcast over a block.

    One list applies to every variable and comes back with a leading 1, which
    broadcasts; a matrix is one row per variable and is left alone. Either way
    the result slots in as `cuts[:, None, :]` against a `(..., n_var, n_sim)`
    tensor.
    """
    cuts = _tftools.as_float(cutoffs, dtype)
    if len(cuts.shape) < 2:
        cuts = _tf.reshape(cuts, [1, -1])
    return cuts


def _proportions(x, cutoffs, n_splits=None):
    """How much of a block sits at or below each of `cutoffs`.

    The third of the reductions over a block's sub-blocks, beside `_aggregate`
    and `_dispersion`, and the one a splitting decision is made from: a share
    of 0 or 1 says the whole block is on one side of the cut-off and cutting it
    finer would find nothing, while anything in between says the block straddles
    a decision and its children would not agree.

    What counts as a cut-off is the likelihood's own business. A grade has the
    ones someone declared; an indicator has zero, that being where a category
    stops winning and its rival starts.

    Averages over the realizations as well as the sub-blocks, so a block that
    is only sometimes above the cut-off reads as partly above it. Without a
    discretization there are no sub-blocks and this is the share of the
    realizations alone -- the same number `reset_probabilities` arrives at from
    the stored simulations afterwards.

    `cutoffs` is one list for every variable, or a `(n_var, n_cutoffs)` matrix
    where they differ -- the components of a vector variable are separate
    grades and are judged against separate numbers.

    Returns `(n_blocks, n_var, n_cutoffs)`.
    """
    cuts = _cutoff_matrix(cutoffs, x.dtype)

    if n_splits is None:
        below = _tf.cast(x[..., None] <= cuts[:, None, :], x.dtype)
        return _tf.reduce_mean(below, axis=2)
    weights = _support_weights(n_splits)
    if weights is not None:
        grouped, w = _by_block(x, weights)
        below = _tf.cast(grouped[..., None] <= cuts[:, None, :], x.dtype)
        return _tf.reduce_mean(
            _tf.reduce_sum(below * w[..., None], axis=1), axis=2)

    n = _tf.shape(x)[0] // n_splits
    grouped = _tf.reshape(
        x, _tf.concat([[n_splits, n], _tf.shape(x)[1:]], axis=0))
    below = _tf.cast(grouped[..., None] <= cuts[:, None, :], x.dtype)
    return _tf.reduce_mean(below, axis=[1, 3])


def _coherence(r):
    """How far the realizations agree on the pattern inside each block.

    `r` is `(n_blocks, k, n_var, n_sim)`, a block's sub-blocks second. Each
    realization's values there are its block mean, the pattern every
    realization shares, and what is its own; the coherence is the shared
    pattern's share of the variation inside the block -- a two-way analysis
    of variance, sub-blocks against realizations, `SS_sub / (SS_sub +
    SS_res)` -- each realization's shift of the whole block taken out first,
    since moving a block up or down is nothing a cut resolves. One where the
    realizations agree how the field runs across the block, about `1/n_sim`
    where they agree on nothing; how *far* the field runs does not enter.
    Under pure noise it is Beta((k - 1)/2, (k - 1)(n_sim - 1)/2), which is
    the floor `BlockSet3D.needs_splitting` reads. Returns `(n_blocks,
    n_var)`.
    """
    sub = _tf.reduce_mean(r, axis=3, keepdims=True)
    real = _tf.reduce_mean(r, axis=1, keepdims=True)
    grand = _tf.reduce_mean(sub, axis=1, keepdims=True)
    n_sim = _tf.cast(_tf.shape(r)[3], r.dtype)
    ss_sub = n_sim * _tf.reduce_sum(_tf.square(sub - grand), axis=[1, 3])
    ss_res = _tf.reduce_sum(_tf.square(r - sub - real + grand), axis=[1, 3])
    total = ss_sub + ss_res
    return _tf.where(total > 0, ss_sub / _tf.where(total > 0, total, 1.0),
                     _tf.zeros_like(total))


def _divided(x, cutoffs, n_splits=None, realizations=None):
    """Whether each of `cutoffs` cuts a block in two, and how coherently.

    Not the same question as `_proportions`. A block is divided where the
    prediction at its sub-blocks -- the mean over the realizations, sub-block
    by sub-block -- falls on both sides of the cut-off: the surface a contour
    of the prediction draws runs through it. That alone does not say the
    model places the surface there. Where the data do not reach, the mean of
    a few rough realizations wobbles across a cut-off near it by sampling
    noise alone, and on a GeoScape model with a background near its cut-offs
    that marked 93% of the blocks. So a divided block reports its coherence
    (`_coherence`): how far its realizations agree on the pattern inside it.
    A contact the model places, sharp or gradual, is a pattern they share;
    ground it does not know is each realization's own. Counting the
    realizations that cross inside a block, whichever way, is the rule this
    replaced in 0.8.5, and it cannot tell the two apart.

    Returns `(n_blocks, n_var, n_cutoffs)`: the coherence where the block is
    divided and 0 where it is not. Zero without a discretization: a location
    has no sub-blocks to disagree. The coherence is read off `x`, or off
    `realizations`, `(rows, n_var, n_sim)`, where they are given: a
    realization axis of one (the categorical likelihoods, whose `ind_skew`
    is already an expectation) is its own mean, and their realizations are
    each category's draw against the others.
    """
    cuts = _cutoff_matrix(cutoffs, x.dtype)

    if n_splits is None:
        return _tf.zeros(
            _tf.concat([_tf.shape(x)[:2], [_tf.shape(cuts)[-1]]], axis=0),
            dtype=x.dtype)

    weights = _support_weights(n_splits)
    if weights is not None:
        # by weight: a point of weight zero (padding) sits on neither side;
        # the coherence reads every point alike
        grouped, w = _by_block(x, weights)
    else:
        n = _tf.shape(x)[0] // n_splits
        grouped = _tf.reshape(
            x, _tf.concat([[n_splits, n], _tf.shape(x)[1:]], axis=0))
    drawn = grouped if realizations is None else _tf.reshape(
        realizations,
        _tf.concat([_tf.shape(grouped)[:2], _tf.shape(realizations)[1:]],
                   axis=0))
    coherence = _coherence(drawn)

    # the prediction at each sub-block, a realization axis of one
    grouped = _tf.reduce_mean(grouped, axis=3, keepdims=True)
    below = _tf.cast(grouped[..., None] <= cuts[:, None, :], x.dtype)

    # what share of this block's sub-blocks sit below
    share = _tf.reduce_mean(below, axis=1) if weights is None         else _tf.reduce_sum(below * w[..., None], axis=1)
    straddles = _tf.cast(
        (share > 0.0) & (share < 1.0), x.dtype)
    return _tf.reduce_mean(straddles, axis=2) * coherence[:, :, None]


def _dominance_divided(x, share, n_splits=None):
    """Whether the part dominating a block changes across its sub-blocks.

    `x` holds the parts of a whole as fractions, `(rows, parts, n_sim)`. A
    part dominates a sub-block where its predicted share exceeds `share`
    and every other part's; each part's lead -- its share less the larger
    of `share` and its best rival's -- is zero at the edge of the ground it
    dominates, so `_divided` at a cut-off of zero says whether that edge
    runs through the block, and how coherently the realizations place it.
    Ground no part dominates anywhere is never divided: cutting it would
    find nothing to separate.

    Returns `(n_blocks,)`: the largest coherence over the parts where some
    part's edge runs through the block, 0 elsewhere and without a
    discretization.
    """
    n_parts = _tf.shape(x)[1]
    own = _tf.eye(n_parts, dtype=_tf.bool)[None, :, :, None]
    rivals = _tf.reduce_max(
        _tf.where(own, _tf.constant(-_np.inf, x.dtype), x[:, None, :, :]),
        axis=2)
    lead = x - _tf.maximum(_tf.constant(share, x.dtype), rivals)
    return _tf.reduce_max(
        _divided(lead, [0.0], n_splits=n_splits)[..., 0], axis=1)


class _Likelihood(_gpr.Parametric):

    # The noise machinery below reads these two; a likelihood that has
    # them is one whose `warped` is True, which is what the flag is for.
    warping: "_warp._Warping"
    _make_distribution: "_Any"

    # Whether this likelihood carries a warping, and so can say what a
    # measurement of its value would read. A categorical one cannot: its noise
    # lives in the probabilities, and there is no continuous value for a
    # sample to scatter around. Ask this rather than reaching for `warping`
    # and finding out the hard way.
    warped = False

    # Whether `log_lik` can train on the latent realizations rather than on
    # a Gaussian's mean and variance, which is what a leaf that is not
    # Gaussian needs (`latent_gaussian=False`). The categorical likelihoods
    # integrate over the moments only.
    _MONTE_CARLO = False
    # whether a row may stand for a support: its value is then the average
    # of the field over the support's points, which a likelihood scoring a
    # value through its warping reads off the realizations (`row_latent`)
    _TAKES_SUPPORT = False
    # whether it reads a support through each point's moments instead,
    # `log_lik` taking the support beside them: a category's share of a
    # support is linear in its points' probabilities, so their weighted
    # mean is its expectation exactly, with nothing drawn
    _SUPPORT_MOMENTS = False

    # Whether the data reach the latent space through one `warping` of this
    # likelihood's own, which the model reads for the warped values it
    # stores; a mixture of likelihoods has one per component and none of
    # its own.
    _SINGLE_WARPING = False

    # Whether `log_lik` scores a row that holds some of its columns and not
    # others, whatever its warping. Only `CensoredSimplex` does; a
    # continuous likelihood does where its warping keeps the columns apart
    # (`_ContinuousLikelihood._scored_rows`), and the others weigh a row
    # whole, so the model hands them complete rows only
    # (`VGPNetwork._stacked_measurements`).
    _PARTIAL_ROWS = False

    def _scored_rows(self, has_value, censoring=None):
        """Which rows, of those holding anything, `log_lik` can score: the
        complete ones, unless the likelihood says otherwise. `censoring`,
        the codes beside `has_value`, matters to a likelihood that scores
        a limit by integrating the part."""
        return _np.all(_np.asarray(has_value) == 1.0, axis=1)

    def _unscored(self):
        """Why the rows `_scored_rows` leaves out are left out."""
        return "they hold some of their components and not others"

    def _contradicted_rows(self, y, has_value, censoring):
        """Which rows hold limits their other entries rule out, or None
        where no row can."""
        return None

    def _scores_censoring(self):
        """Whether `log_lik` scores a measurement known only to lie below
        or above a limit (`censoring=`). Where it does not, the model
        leaves those entries out of training and says how many."""
        return False

    # Stochastic EM (`docs/censoring-and-em.md`): whether this likelihood
    # can complete the entries of a row it does not see whole -- censored
    # or missing -- by drawing them from the model (`em_start`,
    # `em_complete`), so that the M-step trains it on complete rows.
    _EM_COMPLETES = False

    def em_exact(self):
        """Whether the exact route already scores this likelihood's
        censored entries and partial rows, so stochastic EM leaves it
        alone."""
        return self._scores_censoring()

    def em_start(self, y, has_value, censoring):
        """The chain state completing a variable's rows: `y`, `has_value`
        and `censoring` as the variable gives them, every row of the data.
        Opaque to the driver, which hands it to `em_complete`."""
        raise NotImplementedError(
            "%s cannot complete its rows" % type(self).__name__)

    def completion_coordinates(self):
        """
        Where stochastic EM draws this likelihood's unseen entries.

        Returns
        -------
        str
            The coordinates of a row the completion works in, named by the
            warping steps they follow; None where the likelihood does not
            complete its rows.

        See Also
        --------
        geoml.models.VGPNetwork.train_sem : the trainer that completes them.
        """
        return None

    def em_complete(self, state, f, rng, sweeps=1):
        """One E-step: the state's rows completed in data units, given
        draws `f` of the latent at them (`(len(state.rows), size)`)."""
        return state.complete(f, rng, sweeps=sweeps)

    def em_training(self, completed):
        """Told when the M-steps begin (True) and end (False). Returns
        whether `log_lik` changes with it, so that the traced steps are
        built again; most likelihoods score completed rows as they score
        any."""
        return False

    def __init__(self, size: int):
        super().__init__()
        self._size = size

    @property
    def size(self) -> int:
        return self._size

    @property
    def data_size(self) -> int:
        """The columns of a measurement, which may not be the latent `size`:
        a projection and a mixture of likelihoods keep the two apart."""
        return self._size

    def log_lik(self, mu, var, y, has_value, *args, **kwargs):
        raise NotImplementedError

    def predict(self, mu, var, sims, explained_var, include_noise=True, *args, **kwargs):
        raise NotImplementedError

    def log_lik_from_samples(self, samples, y, has_value, *args, **kwargs):
        raise NotImplementedError

    def predict_from_samples(self, samples):
        raise NotImplementedError

    def _noise_nodes(self, joint=False):
        """Nodes and weights that integrate the likelihood noise out.

        The noise is `eps = F^-1(u)` for `u` uniform on the unit cube -- which
        is how it was ever drawn -- so the integral over the noise density is
        an integral over that cube, and a likelihood contributes nothing to it
        but its quantile function. The two cases differ only in the array of
        nodes returned here; nothing downstream asks which one it got.

        A warping that works on each component alone needs the same node
        applied to every one of them -- so the cost does not grow with their
        number -- and Gauss-Hermite settles it in eight, agreeing with a fine
        reference to five figures where not integrating at all costs 3 to 17
        per cent of a standard deviation on the Macpass assays. A warping that
        mixes its components has to be integrated over all of them at once,
        and there scrambled Sobol reaches 0.2-0.6% of a standard deviation in
        64 points, where plain Monte Carlo of the same size gives 4-9%.
        The scramble is seeded, so the rule is fixed rather than random: a
        prediction does not depend on how it was batched, nor on any seed.

        `joint` asks, on a mixing warping, for the noise's coordinates of the
        rule over the noise and a latent jitter together (`_joint_points`),
        whose last coordinate `integrated_backward` reads the jitter off.

        Returns
        -------
        u : (nodes, size) in the open unit cube
        weights : (nodes,), summing to one
        """
        if joint and not self.warping.elementwise:
            points = self._joint_points()[:, :self.size]
            return (_tf.constant(points, _tf.float64),
                    _tf.fill([_JOINT_NODES],
                             _tf.constant(1 / _JOINT_NODES, _tf.float64)))
        if self.warping.elementwise:
            u = _tfd.Normal(_tf.constant(0.0, _tf.float64),
                            _tf.constant(1.0, _tf.float64)).cdf(
                _ROOTS_8 * _np.sqrt(2.0))
            return _tf.tile(u[:, None], [1, self.size]), _WEIGHTS_8

        points = _rnd.sobol_engine(self.size, _SOBOL_SEED).random(
            _SOBOL_NODES)
        return (_tf.constant(_np.clip(points, 1e-6, 1 - 1e-6), _tf.float64),
                _tf.fill([_SOBOL_NODES],
                         _tf.constant(1 / _SOBOL_NODES, _tf.float64)))

    def _joint_points(self):
        """The scrambled Sobol rule of `_JOINT_NODES` points over the noise's
        `size` coordinates and one of a latent jitter, the last; seeded, so
        fixed. A product of the noise's rule with Gauss-Hermite nodes of the
        jitter spends its points on a grid in the jitter's direction; one
        rule over both is twice as accurate for the same count, where the
        warping mixes and the noise is a Sobol rule already."""
        points = _rnd.sobol_engine(self.size + 1, _SOBOL_SEED).random(
            _JOINT_NODES)
        return _np.clip(points, 1e-6, 1 - 1e-6)

    def _measurement_nodes(self, n_nodes, shift=None):
        """Nodes that *represent* the noise instead of integrating against it.

        A different job from `_noise_nodes`, and so a different rule. Gauss-
        Hermite is built to make an integral exact, and pays for it with a few
        far-flung points carrying weights of 1e-4: excellent for a mean,
        useless as a picture of a distribution. Here every node stands for the
        same share of the probability, so the values they produce can be
        pooled and read as a sample -- quantiles and all -- with no weights
        anywhere. In more than one dimension the equal-share set is a
        scrambled Sobol sequence, which is equal-weight by construction.

        `shift`, uniforms in [0, 1) of shape `(n, size, n_sim)`, moves the
        whole set by a random rotation modulo one, a different one for each
        location, component and realization (a Cranley-Patterson rotation).
        The rotated lattice still has exactly one point per stratum and
        each point is marginally uniform, so every finite moment of the
        pooled sample is unbiased (up to the mass clipped beyond 1e-6 of
        either tail), the tails are reached with their probability, and two
        locations never share a noise value. On the Sobol path the rotated
        set is equal-weight and unbiased too, but no longer one point per
        stratum -- a rotation does not preserve a net. Without a shift the
        strata's midpoints come back, one fixed set for every location: a
        picture that carries less than the variance -- 0.96 of a Gaussian's
        at 32 nodes, 0.89 of a Laplace's, 0.87 of a Student's t at five
        degrees, in warped space -- and that put the same noise value on
        every location of a column, which is why the model's doors always
        pass a shift. The result is `(n_nodes, size)` without a shift and
        `(n_nodes, n, size, n_sim)` with one.
        """
        if self.warping.elementwise:
            u = (_np.arange(n_nodes) + 0.5) / n_nodes
            base = _np.tile(u[:, None], [1, self.size])
        else:
            base = _rnd.sobol_engine(self.size, _SOBOL_SEED).random(n_nodes)
        base = _tf.constant(base, _tf.float64)
        if shift is None:
            return _tf.clip_by_value(base, 1e-6, 1 - 1e-6)
        shift = _tf.convert_to_tensor(shift, _tf.float64)
        if len(shift.shape) != 3 or shift.shape[1] != self.size:
            # a narrower middle axis would broadcast one rotation over
            # every component, quietly reinstating the shared noise value
            raise ValueError(
                "shift must be (n, size, n_sim) with size %d, got %s"
                % (self.size, tuple(shift.shape)))
        u = _tf.math.floormod(base[:, None, :, None] + shift[None], 1.0)
        # a quantile at exactly zero or one is infinite; the mass beyond
        # 1e-6 of either tail is not worth an infinity
        return _tf.clip_by_value(u, 1e-6, 1 - 1e-6)

    def _noise_values(self, joint=False):
        """The noise nodes with the quantile applied.

        `eps` is `(nodes, size, 1)` in warped space, and the two weight
        vectors both sum to one: the first is what the reported value is
        averaged over, the second what the spread beside it is taken over.
        For one noise distribution they are the same vector. They part only
        in a mixture that declares contamination, where the ground is the
        genuine components' business and a *measurement* is everything's --
        which is the single reason this is an override point.

        `joint` is `_noise_nodes`'s.

        Returns
        -------
        eps : (nodes, size, 1)
        value_weights, spread_weights : (nodes,), each summing to one
        """
        u, weights = self._noise_nodes(joint)
        dist = self._make_distribution(_tf.constant(0.0, dtype=_tf.float64))
        return dist.quantile(u[:, :, None]), weights, weights

    def _measurement_values(self, n_nodes, shift=None):
        """Equal-share noise values standing for a fresh measurement:
        `(n_nodes, size, 1)` without a shift, `(n_nodes, n, size, n_sim)`
        with one, either broadcasting against the latent draws."""
        u = self._measurement_nodes(n_nodes, shift)
        if shift is None:
            u = u[:, :, None]
        dist = self._make_distribution(_tf.constant(0.0, dtype=_tf.float64))
        return dist.quantile(u)

    def _jitter_draws(self, n_nodes, shift=None):
        """Equal-share standard normals standing for the latent jitter in a
        measurement sample, paired node by node with the noise's.

        The jitter's strata are visited in the order of a rank-1 lattice
        against the noise's (`_lattice_step`), so the pairs cover the
        square of the two evenly rather than along its diagonal, and each
        is rotated by `shift` -- `(n, 1, n_sim)`, one per location and
        realization, shared by the components, whose jitters come from one
        uncertain input. Returns `(n_nodes, 1, 1, 1)` without a shift and
        `(n_nodes, n, 1, n_sim)` with one.
        """
        order = (_np.arange(n_nodes) * _lattice_step(n_nodes)) % n_nodes
        u = _tf.constant((order + 0.5) / n_nodes, _tf.float64)
        if shift is None:
            u = u[:, None, None, None]
        else:
            u = _tf.math.floormod(
                u[:, None, None, None]
                + _tf.convert_to_tensor(shift, _tf.float64)[None], 1.0)
        u = _tf.clip_by_value(u, 1e-6, 1 - 1e-6)
        return _tfd.Normal(_tf.constant(0.0, _tf.float64),
                           _tf.constant(1.0, _tf.float64)).quantile(u)

    def measurement_samples(self, sims, n_nodes=_MEASUREMENT_NODES,
                            shift=None, jitter=None, jitter_shift=None,
                            nugget_variance=None):
        """What a *measurement* at each location would read.

        A prediction reports the ground, the noise having been integrated out,
        so its simulations are intervals for a quantity no assay ever
        observes. This keeps the node values instead of averaging them, which
        is the same computation stopped one step earlier: `n_sim * n_nodes`
        equally likely values per location, the exact predictive distribution
        of a sample. It is what any comparison against measured data needs --
        an accuracy plot, a cross-validation -- and it is meant for the few
        thousand locations that carry measurements, never for a block model.

        `shift` -- uniforms of shape `(n, size, n_sim)`, one per location,
        component and realization -- rotates the noise nodes so that the
        sample is unbiased in every moment and independent between
        locations; see `_measurement_nodes`. The model's doors draw it from
        the model's seed. Without it every location in a column carries the
        same noise value: fine for reading one location, wrong for anything
        read across several -- a variogram, a regional mean.

        `jitter`, `(rows, variables)`, is the latent variance the
        realizations leave out because a GP node's input is uncertain; each
        node then carries a draw of it beside its noise value (see
        `_jitter_draws`), rotated by `jitter_shift`, `(rows, 1, n_sim)`.
        `nugget_variance`, `(rows, variables)`, replaces the nugget at a
        point where the rows are supports' averages (`support_row`).

        Returns
        -------
        (rows, variables, n_sim * n_nodes)
        """
        self.warping.refresh()
        noise = self._measurement_values(n_nodes, shift)
        if self._nugget() is not None:
            # a sample reads the ground at its own scale, nugget included;
            # its draws turned apart from the noise's where no jitter's are
            if jitter_shift is None and shift is not None:
                jitter_shift = _tf.math.floormod(shift[:, :1, :] + 0.5, 1.0)
            # on a support, the nugget its average keeps (`support_row`)
            if nugget_variance is None:
                jitter = self._with_nugget(jitter, sims)
            else:
                jitter = nugget_variance if jitter is None \
                    else jitter + nugget_variance
        if jitter is not None:
            spread = _tf.sqrt(jitter)[:, :, None] \
                * self._jitter_draws(n_nodes, jitter_shift)

        def latent(i):
            point = sims + (noise[i] if shift is not None else noise[i][None])
            return point if jitter is None else point + spread[i]

        return _tf.concat(
            [self._back_transform(latent(i)) for i in range(n_nodes)],
            axis=2)

    def _back_transform(self, sims):
        """Simulations out of the latent space, all realizations at once.

        The realization axis is folded into the row axis, so the warping's
        backward runs once over `n * n_sim` rows instead of once per
        realization: a warping acts on each row alone, so the batching is
        exact, and the peak tensor is the same size either way. What the
        sequential map here used to pay per realization was op-launch
        overhead, not memory -- measured at 96% of a noise-free 100-
        simulation prediction -- and under `integrated_backward` it was
        paid again per noise node.

        The backward can change the width: a chain holding a PCA takes
        `size_out` latent columns to `size_in` data components (a Macpass
        composition maps 3 to 4), so the reshape takes its width from the
        warping rather than from the input.
        """
        shape = _tf.shape(sims)
        rows = _tf.transpose(sims, [2, 0, 1])
        flat = _tf.reshape(rows, [shape[2] * shape[0], shape[1]])
        values = self.warping.backward(flat)
        values = _tf.reshape(values,
                             [shape[2], shape[0], self.warping.size_in])
        return _tf.transpose(values, [1, 2, 0])

    def _nugget(self):
        """The nugget's variance, ``[1, size, 1]``, or None without one."""
        nugget = self.parameters.get("nugget")
        return None if nugget is None else nugget.get_value()

    def _with_nugget(self, jitter, like):
        """`jitter` with the nugget added: a latent variance of the ground,
        integrated into a value as the jitter is. `like`, ``[n, size,
        ...]``, gives the rows."""
        nugget = self._nugget()
        if nugget is None:
            return jitter
        nugget = _tf.broadcast_to(nugget[:, :, 0], _tf.shape(like)[:2])
        return nugget if jitter is None else jitter + nugget

    def _nugget_spread(self, sims):
        """The variance of the value over the nugget at each point, in data
        units, given the realization: ``[rows, width, n_sim]``."""
        k = int(_JITTER_NODES.shape[0])
        nugget = _tf.broadcast_to(self._nugget()[:, :, 0],
                                  _tf.shape(sims)[:2])
        _, first, second = self._node_sums(
            sims, (_tf.zeros([k, 1, 1], _tf.float64), _WEIGHTS_8,
                   _WEIGHTS_8, _JITTER_NODES),
            _tf.sqrt(nugget)[:, :, None])
        return _tf.maximum(second - first ** 2, 0.0)

    def _nugget_covariance(self, support):
        """The nugget field's correlation among each support's points,
        ``[n, m, m]``: a Gaussian kernel of `nugget_range`, averaged over
        each point's extent."""
        offsets, extents = support.offsets, support.extents
        m = _tf.shape(offsets)[1]
        d = _tf.cast(_tf.shape(offsets)[2], _tf.float64)
        scale = self.nugget_range ** 2 + extents[:, :, None] \
            + extents[:, None, :]                          # [n, m, m]
        distance = _tf.reduce_sum(
            (offsets[:, :, None, :] - offsets[:, None, :, :]) ** 2, axis=3)
        cov = (self.nugget_range ** 2 / scale) ** (d / 2) \
            * _tf.exp(-distance / (2 * scale))
        return cov + 1e-8 * _tf.eye(m, dtype=_tf.float64)[None]

    def support_row(self, sims, support):
        """A support's realizations reduced to its row, drawing nothing: the
        weighted average in data units taken back to the latent, and the
        nugget's variance left on it, ``nugget * w' C w`` (None without a
        nugget). What a measurement over a support is sampled from; unlike
        `row_latent`, which centres on a pair of nugget draws for training,
        it does not depend on the batch, at the price of the nugget's
        second-order term under a nonlinear warping."""
        latent = self._support_average(sims, support)
        nugget = self._nugget()
        if nugget is None:
            return latent, None
        w = support.weights
        share = _tf.einsum("np,npq,nq->n", w,
                           self._nugget_covariance(support), w)
        return latent, nugget[:, :, 0] * share[:, None]

    def _nugget_draws(self, sims, support, seed):
        """A draw of the nugget at every point of a support, shaped as
        `sims` (``[n * m, size, n_sim]``), and how much of the nugget's
        variance is left on each row's weighted latent average, ``[n]``
        (``w' C w``). The draws follow the nugget field's covariance among
        a support's points: a Gaussian kernel of `nugget_range`, averaged
        over each point's extent."""
        nugget = self._nugget()
        shape = _tf.shape(sims)
        n, m = _tf.shape(support.offsets)[0], _tf.shape(support.offsets)[1]
        cov = self._nugget_covariance(support)
        chol = _tf.linalg.cholesky(cov)
        normals = _tf.random.stateless_normal(
            [n, m, shape[1] * shape[2]], seed, dtype=_tf.float64)
        draws = _tf.reshape(_tf.matmul(chol, normals), shape)
        w = support.weights
        share = _tf.einsum("np,npq,nq->n", w, cov, w)
        return _tf.sqrt(nugget) * draws, share

    def row_latent(self, sims, support=None, seed=(0, 0)):
        """The latent a row is scored on, and the nugget's variance on it.

        On a support the row's value is the weighted average of the field
        at its support points, in data units: each point's realization is
        taken out of the latent space, averaged, and the average taken back
        in, so the likelihood scores the row exactly as it scores a point.
        A nonlinear warping is why the average is taken in data units: the
        latent's average is not the grade's.

        The nugget is not drawn into what is scored. It has no variational
        distribution to pay for its variance as the GP's has, so a drawn
        nugget scored by the expected log-density is a variance the bound
        can only lose by, and training hands it to the noise. It is
        integrated inside the density instead, as the noise is: the row's
        latent is centred on the average over a pair of opposite nugget
        draws, exact to second order in the nugget and exact at a point
        under any warping, and the variance the nugget leaves on it is
        returned beside it. Its linear part is half the pair's difference,
        whose variance is read against the plain latent average of the same
        draws, known exactly (``nugget * w' C w``): the ratio is exact
        wherever the warping is linear over the nugget's reach.

        Parameters
        ----------
        sims : tf.Tensor
            ``[n * m, size, n_sim]``, the realizations at every support
            point, support-major (point ``p`` of row ``i`` at ``i * m + p``),
            or ``[n, size, n_sim]`` at bare points.
        support : geoml.latent.inputs._Support, optional
            The rows' support; None at bare points.
        seed : tuple of int
            The nugget's draws.

        Returns
        -------
        latent : tf.Tensor
            ``[n, size, n_sim]``.
        nugget_variance : tf.Tensor or None
            ``[n, size]``, the nugget's variance on each row's latent, for
            the density to integrate; None without a nugget.
        """
        nugget = self._nugget()
        if support is None:
            if nugget is None:
                return sims, None
            return sims, _tf.broadcast_to(nugget[:, :, 0],
                                          _tf.shape(sims)[:2])
        if nugget is None:
            return self._support_average(sims, support), None
        draws, share = self._nugget_draws(sims, support, seed)
        plus = self._support_average(sims + draws, support)
        minus = self._support_average(sims - draws, support)
        latent = 0.5 * (plus + minus)
        linear = 0.5 * (plus - minus)
        w = support.weights
        n, m = _tf.shape(w)[0], _tf.shape(w)[1]
        plain = _tf.einsum(
            "nm,nmsk->nsk", w,
            _tf.reshape(draws, [n, m, self.size, -1]))
        ratio = _tf.reduce_sum(linear ** 2, axis=2) \
            / _tf.maximum(_tf.reduce_sum(plain ** 2, axis=2), 1e-300)
        return latent, ratio * nugget[:, :, 0] * share[:, None]

    def _support_average(self, sims, support):
        """``[n * m, size, n_sim]`` at a support's points to ``[n, size,
        n_sim]``: back to data units, the weighted average, forward."""
        weights = support.weights
        self.warping.refresh()
        values = self._back_transform(sims)               # [n*m, w, S]
        n, m = _tf.shape(weights)[0], _tf.shape(weights)[1]
        width = self.warping.size_in
        n_sim = _tf.shape(sims)[2]
        values = _tf.reshape(values, [n, m, width, n_sim])
        average = _tf.reduce_sum(weights[:, :, None, None] * values, axis=1)
        flat = _tf.reshape(_tf.transpose(average, [2, 0, 1]),
                           [n_sim * n, width])
        latent, _ = self.warping.forward(flat)
        latent = _tf.reshape(latent, [n_sim, n, self.size])
        return _tf.transpose(latent, [1, 2, 0])

    def _values_and_noise(self, sims, include_noise, jitter=None):
        """What a prediction reports, and how far a sample of it would fall.

        Without the integration there is no noise variance to report: the
        answer is *missing* rather than zero, as it is for `_dispersion` where
        a location has no interior. Zero would claim that a measurement here
        is exact, which is not something anyone said. A latent jitter is
        integrated either way: it belongs to the ground, not to the
        measurement.
        """
        if include_noise:
            return self.integrated_backward(sims, jitter)
        self.warping.refresh()
        if jitter is None:
            values = self._back_transform(sims)
        else:
            k = int(_JITTER_NODES.shape[0])
            values = self._node_sums(
                sims, (_tf.zeros([k, 1, 1], _tf.float64), _WEIGHTS_8,
                       _WEIGHTS_8, _JITTER_NODES),
                _tf.sqrt(jitter)[:, :, None])[0]
        return values, _tf.fill(_tf.shape(values),
                                _tf.constant(_np.nan, values.dtype))

    def integrated_backward(self, sims, jitter=None):
        """Simulations out of the latent space, with the noise integrated out.

        Reports `E[g(z + eps)]` rather than `g(z + eps)` for some drawn `eps`:
        the value the ground would show once the measurement error and the
        variability below the model's resolution are averaged over. There is
        no point in mapping noise, and a block of any size integrates it away
        anyway -- which is the conceptual difference from a conventional
        geostatistical simulation, where signal and noise are conflated.

        The second moment comes off the same nodes for nothing, and answers a
        different question: how far a fresh *measurement* of this value would
        scatter. The first is what the ground holds, the second what a sample
        of it would read. It is taken **about the reported value** rather than
        about a mean of its own, which is what makes it comparable with a
        residual: the two coincide unless the value is averaged over fewer
        components than the spread is (`Mixture` with contamination declared).

        The nodes are consumed one at a time, so the largest tensor in the
        pipeline is never copied: the cost is in time, not in memory.

        `jitter`, `(rows, variables)`, is the latent variance the
        realizations leave out because a GP node's input is uncertain. It is
        integrated beside the noise -- on an elementwise warping every noise
        node with each of eight Gauss-Hermite nodes of it, on a mixing one
        a single Sobol rule of `_JOINT_NODES` points over the noise and the
        jitter together -- so a value is `E[g(z + sqrt(jitter) eta + eps)]`
        and the spread takes it in; one draw serves every component of a
        location, their jitters arising from one uncertain input.

        Returns
        -------
        mean : the integrated value, in the variable's own units
        variance : the spread of a measurement of it, same units
        """
        self.warping.refresh()
        # where the warping mixes, one rule over the noise and the jitter
        joint = jitter is not None and not self.warping.elementwise
        noise, value_weights, spread_weights = self._noise_values(joint)

        nodes = (noise, value_weights, spread_weights)
        root = None
        if joint:
            # the jitter's coordinate of the same points, repeated for each
            # component of a mixture, which takes its quantiles at them all
            eta = _tfd.Normal(_tf.constant(0.0, _tf.float64),
                              _tf.constant(1.0, _tf.float64)).quantile(
                _tf.constant(self._joint_points()[:, -1], _tf.float64))
            nodes = nodes + (_tf.tile(
                eta, [int(noise.shape[0]) // _JOINT_NODES]),)
            root = _tf.sqrt(jitter)[:, :, None]
        elif jitter is not None:
            # every noise node with every jitter node, the weights multiplied
            k = int(_JITTER_NODES.shape[0])
            count = int(noise.shape[0])
            nodes = (_tf.repeat(noise, k, axis=0),
                     _tf.reshape(value_weights[:, None]
                                 * _WEIGHTS_8[None, :], [-1]),
                     _tf.reshape(spread_weights[:, None]
                                 * _WEIGHTS_8[None, :], [-1]),
                     _tf.tile(_JITTER_NODES, [count]))
            root = _tf.sqrt(jitter)[:, :, None]

        # three sums, one pass: the reported value, and the first two moments
        # of a measurement. The spread is taken about the *reported* value --
        # `E[(v - mean)^2]` expanded -- which collapses to the familiar
        # `second - mean^2` whenever the two weightings agree, as they do
        # everywhere but a mixture declaring contamination
        mean, drawn, second = self._node_sums(sims, nodes, root)
        return mean, _tf.maximum(second - 2 * drawn * mean + mean ** 2, 0.0)

    def _nodes_per_chunk(self, nodes, sims):
        """How many of `nodes` integration nodes go through the warping's
        backward at once: the largest divisor of `nodes` whose values fit
        `_NOISE_BUDGET_SHARE` of the quadrature's budget at the rows the
        call states, at most `_MOST_PER_CHUNK`, one at the least."""
        width = max(self.warping.size_in, self.warping.size_out)
        n_sim = sims.shape[2] if sims.shape[2] is not None else 1
        unit = (_network._QUADRATURE_ROWS * width * int(n_sim)
                * _BACKWARD_BYTES)
        cap = max(1, min(nodes, _MOST_PER_CHUNK,
                         int(_NOISE_BUDGET_SHARE
                             * _network._QUADRATURE_MEMORY // unit)))
        return max(c for c in range(1, cap + 1) if nodes % c == 0)

    def _node_sums(self, sims, nodes, root=None):
        """`(sum w g(z), sum s g(z), sum s g(z)^2)` over the nodes, with
        `z = sims + eps (+ root * eta)` and `nodes = (eps, w, s[, eta])`,
        `eps` `(nodes, size, 1)`: the noise integral's three sums, a chunk
        of nodes at a time (`_nodes_per_chunk`), each chunk folded into the
        row axis for one backward pass. A chunk of one node is the
        node-by-node loop this replaced, to the bit."""
        count = int(nodes[0].shape[0])
        chunk = self._nodes_per_chunk(count, sims)
        grouped = tuple(_tf.reshape(t, [count // chunk, chunk]
                                    + list(t.shape[1:])) for t in nodes)
        # static where the traced shape says, so that the fold keeps it
        dynamic = _tf.shape(sims)
        shape = [dynamic[i] if sims.shape[i] is None else int(sims.shape[i])
                 for i in range(3)]
        width = self.warping.size_in
        blank = _tf.zeros([shape[0], width, shape[2]], dtype=sims.dtype)

        def accumulate(carry, group):
            eps, weight, spread = group[:3]
            z = sims[None] + eps[:, None]
            if root is not None:
                z = z + root[None] * group[3][:, None, None, None]
            # [chunk, n, size, s] -> rows -> [chunk, n, width, s]
            flat = _tf.reshape(_tf.transpose(z, [0, 3, 1, 2]),
                               [-1, sims.shape[1]])
            value = _tf.transpose(_tf.reshape(
                self.warping.backward(flat),
                [chunk, shape[2], shape[0], width]), [0, 2, 3, 1])
            weight = weight[:, None, None, None]
            spread = spread[:, None, None, None]
            return (carry[0] + _tf.reduce_sum(weight * value, axis=0),
                    carry[1] + _tf.reduce_sum(spread * value, axis=0),
                    carry[2] + _tf.reduce_sum(spread * value ** 2, axis=0))

        def fold(grouped):
            return _tf.foldl(accumulate, grouped,
                             initializer=(blank, blank, blank))

        # compiled with XLA where a prediction's realizations are, on a GPU
        # too (`_realization_xla`), inside a traced graph only: the
        # warping's back-map, `n_sim` times the nodes a location, is a
        # chain of small float64 operations XLA fuses -- `PowerSimplex`'s
        # 2.2 -> 0.7 us a row on a 4060 Ti, where on a GeoScape walk model it
        # was 86% of a prediction -- and the network's own quadrature, kept
        # off XLA on a GPU, is no part of it
        if _network._realization_xla() and not _tf.executing_eagerly():
            fold = _tf.function(fold, jit_compile=True)
        return fold(grouped)

    def _bind(self, variable):
        """Told the variable it models, when the model is built; nothing to
        do for most likelihoods."""
        pass

    def initialize(self, y, weights=None):
        pass


class _ContinuousLikelihood(_Likelihood):
    """One continuous likelihood, whatever the number of components.

    A scalar variable and a vector one compute the same thing on vectors of
    different sizes, so one class serves both: `size` is the warping's, and
    the two places the old scalar/multivariate split actually differed are
    both decided by `warping.elementwise` -- the same flag `_noise_nodes`
    already reads. The expectation in `log_lik` is Gauss-Hermite quadrature,
    exact per component, falling back to Monte Carlo over the latent samples
    when the warping mixes its components; and a row with a missing
    component is dropped whole only in that same case (a mix spreads the
    hole over every warped column, and returns one log-derivative for the
    row rather than one per component).
    """
    _MONTE_CARLO = True
    _TAKES_SUPPORT = True
    warped = True
    _SINGLE_WARPING = True

    # Which parameters set how wide this noise is, and how they carry it: the
    # exponent by which each moves when the width is multiplied. A Gaussian's
    # `noise` is a variance, so it goes with the square; an epsilon-
    # insensitive `c_rate` is a rate, so it goes with the inverse; a
    # Student's `df` is shape rather than width and is left out. `Mixture`
    # reads this to separate its components, which is the only thing that
    # does -- a family declaring none cannot be mixed.
    _WIDTH_PARAMETERS = {}

    def _tail_rates(self):
        """How fast the noise's tail decays, one exponential rate per
        component in the warped units: None for a tail lighter than any
        exponential, zero for one heavier than all of them."""
        return None

    def __init__(self, warping: "_warp._Warping | None" = None,
                 sharpness: int = 1, nugget: "float | None" = None,
                 nugget_range: "float | None" = None):
        """
        Initializer for continuous likelihoods.

        Parameters
        ----------
        warping : geoml.warping.Warping
            A Warping object that normalizes the data values. Its output size
            is the number of components modelled. A `ZScore` of one
            component when omitted.
        sharpness : int
            Data augmentation. The weight of the data is multiplied by this
            factor.
        nugget : float, optional
            The start of the nugget, a latent variance of the ground at
            scales below `nugget_range`, kept apart from the measurement
            error, which the family's own parameters are. Without it the
            two are one noise, as they always were. Trained where the
            training data hold supports of more than one size; on one size
            the two cannot be told apart, and it is fixed at its start.
        nugget_range : float, optional
            The nugget's range, in data units, required with `nugget`: a
            support much larger than it averages the nugget down by the
            ratio of their sizes.
        """
        if warping is None:
            warping = _warp.ZScore(1)
        super().__init__(warping.size_out)
        self.warping = self._register(warping)
        self.sharpness = sharpness
        # registered only when given: a save stores its parameters by
        # position, and a likelihood without a nugget keeps the old ones
        self.nugget_range = None
        if nugget is not None:
            if nugget_range is None or not float(nugget_range) > 0:
                raise ValueError("a nugget needs a positive nugget_range, "
                                 "in data units")
            self.nugget_range = float(nugget_range)
            self._add_parameter(
                "nugget",
                _gpr.PositiveParameter(
                    _np.ones([1, self.size, 1]) * nugget,
                    _np.ones([1, self.size, 1]) * 1e-6,
                    _np.ones([1, self.size, 1]) * 10))

    def _start_error_narrow(self):
        """With a nugget declared, start the measurement error at a tenth of
        its usual variance, each width parameter moved by the power it
        carries the width with (`_WIDTH_PARAMETERS`).

        At points the nugget and the error are one sum; only supports of
        other sizes tell them apart, and the bound changes little along the
        ridge between them. From an error as wide as the nugget, training
        crept along it and stopped at half the planted nugget; from a
        narrow error it reached the nugget (`docs/support.md`, stage 9)."""
        if self.nugget_range is None:
            return
        for name, power in self._WIDTH_PARAMETERS.items():
            parameter = self.parameters[name]
            parameter.set_value(parameter.get_value() * 0.1 ** (power / 2))

    @property
    def data_size(self) -> int:
        return self.warping.size_in

    def initialize(self, y, weights=None, censoring=None):
        # a censored entry's number is a limit: the links whose start can
        # read one get the codes, the rest start from the uncensored rows
        _warp._initialize_link(self.warping, y, weights, censoring)
        if censoring is not None:
            y = _np.asarray(y)[~_np.any(_np.asarray(censoring) != 0, axis=1)]
        _warn_log_tail(self, y)

    def _column_quadrature(self):
        """Whether the latent expectation can be taken one column at a time.

        Gauss-Hermite over each column's own marginal is exact while the
        density factorizes over the columns, which it does whenever the
        warping keeps them apart. A warping that mixes them has to be
        integrated over the joint latent vector -- and so does a row-level
        mixture, whose density does not factorize either.
        """
        return self.warping.elementwise

    def _scored_rows(self, has_value, censoring=None):
        # where the density factorizes over the columns, a row is scored
        # column by column, and a partial row holds what it holds
        if self._column_quadrature():
            return _np.any(_np.asarray(has_value) == 1.0, axis=1)
        return super()._scored_rows(has_value)

    def _unscored(self):
        if self.size > 1 and not self.warping.elementwise:
            return ("they hold some of their components and not others, "
                    "and the warping mixes the components")
        return super()._unscored()

    def _scores_censoring(self):
        # a limit is a probability of one column, which needs the density
        # to factorize over the columns
        return self._column_quadrature()

    _EM_COMPLETES = True

    def em_start(self, y, has_value, censoring):
        return _completion.ContinuousCompletion(self, y, has_value, censoring)

    def completion_coordinates(self):
        prefix, rest = _completion._links(self.warping)
        if not prefix:
            return "the measurements as they are"
        return "the measurements after %s" % ", ".join(
            type(link).__name__ for link in prefix)

    def log_lik(self, mu, var, y, has_value, samples=None,
                *args, latent_gaussian=True, censoring=None,
                per_column=False, nugget_variance=None, **kwargs):
        self.warping.refresh()
        if per_column:
            return self._column_log_lik(
                mu, var, y, has_value, samples, latent_gaussian, censoring,
                nugget_variance)
        y_warped, log_derivative = self.warping.forward(y)

        if self.size > 1:
            # the log-derivative comes back per row, and a mixing warping
            # spreads a missing component over every warped one: the row is
            # weighed whole
            has_value = _tf.reduce_mean(has_value, axis=1, keepdims=True)

        # the quadrature reads `mu` and `var` as a Gaussian's, which a
        # latent that is not Gaussian only resembles
        if not (latent_gaussian and self._column_quadrature()):
            log_density = self._noise_log_terms(
                samples, y_warped[:, :, None], nugget_variance)
            log_density = _tf.math.reduce_mean(
                log_density, axis=2, keepdims=False)

        else:
            vals = _ROOTS_64[None, None, :]
            vals = _tf.sqrt(2 * var[:, :, None]) * vals + mu[:, :, None]  # [n_data, size, n_vals]
            w = _WEIGHTS_64[None, None, :]

            log_density = self._noise_log_terms(
                vals, y_warped[:, :, None], nugget_variance)
            log_density = _tf.reduce_sum(log_density * w, axis=2, keepdims=False)

        lik = _tf.reduce_sum(log_density * has_value) \
              + _tf.reduce_sum(log_derivative[:, None] * has_value)

        return lik * self.sharpness

    def predict(self, mu, var, sims, explained_var, *args, include_noise=True,
                n_splits=None, cutoffs=None, jitter=None, smooth=None,
                own=None, dominance=None, **kwargs):
        # One field, and everything is read from it. The noise is integrated
        # out rather than drawn, so what comes back is already free of the
        # part of the spread that refining cannot resolve: a block's
        # dispersion is the ground's, and a block straddling a cut-off really
        # does straddle it.
        # the nugget is ground: integrated into the value, as a jitter is,
        # and not into the noise variance, which is the measurement's
        values, noise = self._values_and_noise(
            sims, include_noise, self._with_nugget(jitter, sims))
        # the prediction from the same realizations without the nodes' own
        # residuals, that residual's variance integrated beside the noise:
        # the realizations carry everything, the prediction takes the
        # residual analytically rather than by Monte Carlo
        smooth_values = None if smooth is None else \
            self._values_and_noise(smooth, include_noise,
                                   self._with_nugget(own, smooth))[0]

        # taken from the sub-blocks, so before they are averaged away; one
        # value per realization, then the mean over them, which is the
        # dispersion of a block's interior as the model sees it; each
        # component of a vector variable on its own account
        within = _dispersion(values, n_splits=n_splits)
        if self._nugget() is not None and n_splits is not None:
            # the nugget is ground that varies inside every point the
            # block is read at: its own spread there, in data units, added
            # as if uncorrelated from point to point, its range being short
            # against a block's
            within = within + _aggregate(
                self._nugget_spread(sims), n_splits=n_splits)
        dispersion = _tf.reduce_mean(within, axis=2)
        noise = _aggregate(_tf.reduce_mean(noise, axis=2), n_splits=n_splits)

        sims = _aggregate(values, n_splits=n_splits)
        mu = _aggregate(mu, n_splits=n_splits)
        var = _aggregate(var, n_splits=n_splits)

        avg_sim = _tf.reduce_mean(sims, axis=2) if smooth_values is None \
            else _tf.reduce_mean(_aggregate(smooth_values, n_splits=n_splits),
                                 axis=2)
        out = {"mean": mu,
               "variance": var,
               "simulations": sims,
               "average_sim": avg_sim,
               "dispersion": dispersion,
               "noise_variance": noise,
               "uncertainty": _tf.reduce_mean(var, axis=1),
               }
        if cutoffs is not None:
            out["proportions"] = _proportions(
                values, cutoffs, n_splits=n_splits)
            out["divided"] = _divided(
                values, cutoffs, n_splits=n_splits)
        if dominance is not None:
            out["dominance_divided"] = _dominance_divided(
                values, dominance, n_splits=n_splits)
        return out

    def _column_log_lik(self, mu, var, y, has_value, samples,
                        latent_gaussian, censoring, nugget_variance=None):
        """`log_lik` one column at a time: partial rows and censored
        entries.

        For a warping that keeps the columns apart (`elementwise`), the
        density of a row is the product of its columns', so a row scores
        the columns it holds. A censored entry -- -1 below the limit held
        in `y`, +1 above it -- scores the probability of its side of the
        warped limit instead of a density (the Tobit term), under the same
        latent expectation, and adds no log-derivative: a probability has
        no change of variables. The log-derivative per column is the
        diagonal of the warping's Jacobian, read off one gradient, which
        for an elementwise map is exactly that diagonal; its sign says on
        which side of the warped limit a censored entry lies.
        """
        with _tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(y)
            y_warped, _ = self.warping.forward(y)
        slope = tape.gradient(y_warped, y)
        exact = has_value
        side = _tf.zeros_like(y)
        if censoring is not None:
            censored = _tf.cast(_tf.not_equal(censoring, 0.0), y.dtype) \
                * has_value
            exact = has_value - censored
            # a decreasing warping puts the data's lower side above
            side = censoring * _tf.sign(slope) * censored
        log_derivative = _tf.math.log(_tf.abs(slope))

        if latent_gaussian and self._column_quadrature():
            vals = _ROOTS_64[None, None, :]
            vals = _tf.sqrt(2 * var[:, :, None]) * vals + mu[:, :, None]
            w = _WEIGHTS_64[None, None, :]
        else:
            vals = samples
            w = 1.0 / _tf.cast(_tf.shape(samples)[2], y.dtype)
        point = y_warped[:, :, None]

        def expected(log_term):
            return _tf.reduce_sum(log_term * w, axis=2)

        # each term read where it applies; elsewhere the warped value is
        # harmless and the weight zero, and `where` keeps a NaN from the
        # terms not taken out of the gradient
        # weighted by `has_value`, as the whole row is: a completed row
        # standing in as one of several copies counts for its share
        def where(mask, term):
            return _tf.reduce_sum(
                _tf.where(mask, term, _tf.zeros_like(term)) * has_value)

        def terms(method):
            return expected(self._noise_log_terms(vals, point,
                                                  nugget_variance, method))

        log_density = terms("log_prob")
        lik = where(exact > 0, log_density) + where(exact > 0, log_derivative)
        if censoring is not None:
            lik = lik \
                + where(side < 0, terms("log_cdf")) \
                + where(side > 0, terms("log_survival_function"))
        return lik * self.sharpness

    def _make_distribution(self, *args, **kwargs):
        raise NotImplementedError

    def _noise_log_terms(self, loc, point, nugget_variance=None,
                         method="log_prob"):
        """The noise law's `method` (a log-density or a log-probability of
        a side) at `point`, centred at `loc` (``[n, size, k]``), with a
        latent nugget of variance `nugget_variance` (``[n, size]``)
        integrated inside it.

        In closed form where the law allows it (`_widened`). Otherwise the
        integral is taken against whichever of the two is the narrower,
        the other read as a smooth function of it: 64 Gauss-Hermite nodes
        of the nugget where the nugget is narrower than the noise, and for
        a law that only shifts with its location (`_LOCATION`) 64 quantile
        nodes of the noise where the noise is the narrower -- a bare point's nugget under a sharp noise, which the
        nugget's nodes cannot resolve; those are the same Gauss-Hermite
        nodes read as normal scores of the noise's shares. Against brute
        force on a Laplace noise both are within 2e-3 nats.
        """
        if nugget_variance is None:
            return getattr(self._make_distribution(loc), method)(point)
        widened = self._widened(loc, nugget_variance)
        if widened is not None:
            return getattr(widened, method)(point)
        # the nodes folded into the last axis, where the law's parameters
        # (``[1, size, 1]``) broadcast as they do over realizations
        shape = _tf.shape(loc)
        shifted = loc[..., None] + _tf.sqrt(
            2 * nugget_variance)[:, :, None, None] * _ROOTS_64
        terms = getattr(self._make_distribution(
            _tf.reshape(shifted, [shape[0], shape[1], -1])), method)(point)
        terms = _tf.reshape(terms, [shape[0], shape[1], shape[2], -1])
        by_nugget = _tf.reduce_logsumexp(
            terms + _tf.math.log(_WEIGHTS_64), axis=-1)
        if not self._LOCATION:
            return by_nugget

        # over the noise: the nugget's Gaussian at what the noise leaves
        law = self._make_distribution(
            _tf.zeros([1, self.size, 1], _tf.float64))
        eps = law.quantile(_NOISE_SHARES[None, None, :])     # [1, size, K]
        half = law.quantile(_tf.constant(
            [[[0.15865525393145707, 0.8413447460685429]]], _tf.float64))
        noise_sd = 0.5 * (half[:, :, 1] - half[:, :, 0])      # [1, size]
        sd = _tf.sqrt(nugget_variance)[:, :, None, None]
        gap = (point - loc)[..., None] - eps[:, :, None, :]   # [n,s,k,K]
        if method == "log_prob":
            terms = -0.5 * (gap / sd) ** 2 \
                - _tf.math.log(sd * _np.sqrt(2 * _np.pi))
        else:
            sign = 1.0 if method == "log_cdf" else -1.0
            terms = _tfd.Normal(_tf.constant(0.0, _tf.float64), 1.0) \
                .log_cdf(sign * gap / sd)
        by_noise = _tf.reduce_logsumexp(
            terms + _tf.math.log(_WEIGHTS_64), axis=-1)
        wider = (_tf.sqrt(nugget_variance) > noise_sd)[:, :, None]
        return _tf.where(wider, by_noise, by_nugget)

    # whether the noise law only shifts with its location, so that a
    # nugget under it may be integrated over the noise's own quantiles
    _LOCATION = True

    def _widened(self, loc, nugget_variance):
        """The noise law at `loc` convolved with a latent Gaussian of
        variance `nugget_variance`, where that has a closed form; None
        otherwise."""
        return None


# where `_warn_tail_reach` probes the latent space, and how far past the
# data, in spans of the data, a value it brings back may land unremarked:
# a log link on lognormal data of log-sd 1.5 lands about 90 spans out at
# the probe, which is the law the link states rather than an accident of
# the chain; Run 4 of Corta Atalaya landed 2300 at its start, 165 trained
_REACH_PROBE = 6.0
_REACH_LIMIT = 100.0


def _warn_tail_reach(likelihood, y, name=None):
    """Warn where the warping's way back carries a latent value at the edge
    of what a prediction draws far past the data.

    Each latent axis is probed at plus and minus `_REACH_PROBE` -- the
    latent prior is a unit variance, and a model's realizations reach that
    far -- and brought back through the whole chain. A probe landing more
    than `_REACH_LIMIT` spans of the data past its range is the overshoot a
    log link, a steep spline tail or a projection compound into
    (Corta Atalaya, 2026-11: realizations at 1e7 times the data's maximum).
    Asked by the model before it trains, with the warping as training will
    start from, so that a saved model opened to predict is not warned of
    what was settled when it was fitted.
    """
    warping = likelihood.warping
    y = _np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    y = y[_np.all(_np.isfinite(y), axis=1)]
    if len(y) < 2:
        return
    lo, hi = y.min(axis=0), y.max(axis=0)
    span = hi - lo
    probes = _np.zeros((2 * warping.size_out, warping.size_out))
    for k in range(warping.size_out):
        probes[2 * k, k] = -_REACH_PROBE
        probes[2 * k + 1, k] = _REACH_PROBE
    with _np.errstate(all="ignore"):
        back = _np.asarray(warping.backward(_tf.constant(probes)))
        reach = _np.where(span > 0, _np.maximum(back - hi, lo - back) / span,
                          0.0)
    reach = _np.where(_np.isnan(back), _np.inf, reach)
    worst = reach.max(axis=0)
    far = _np.where(worst > _REACH_LIMIT)[0]
    if far.size == 0:
        return
    column = far[_np.argmax(worst[far])]
    probe = _np.argmax(reach[:, column])
    _warnings.warn(
        "%s's warping carries a latent value of %+g back to %.3g in "
        "component %d, whose data lie in [%.3g, %.3g]; %d component(s) land "
        "more than %g spans of their data past it. Realizations will "
        "overshoot the data by as much: give the log-like links and the "
        "splines `linear_tails=True`, and end the chain with `ZScore`."
        % ("Variable %r" % name if name is not None
           else type(likelihood).__name__, probes[probe].sum(),
           back[probe, column], column,
           lo[column], hi[column], far.size, _REACH_LIMIT), stacklevel=4)


def _warn_log_tail(likelihood, y):
    """Warn where an exponential or heavier noise tail sits under a
    log-like link, naming the rate below which the value with the noise
    integrated out has no finite mean or variance.

    Pushed back through the link a noise value `z` multiplies the value by
    `exp(s z)`, `s` the reach of one warped unit into the logarithm; against
    a tail decaying as `exp(-c z)` that has a finite mean only while
    `c > s` and a finite variance while `c > 2 s` -- the pole the Jura
    metals were trained to (docs/cross-validation.md). `s` is read off the
    data by least squares of the logarithm on the warped values, so it is
    exact through an affine remainder of the chain (`ZScore`, `PCA`) and an
    average slope through anything else; under `BoxCox` the bound is exact
    at the exponent zero and conservative above it.
    """
    rates = likelihood._tail_rates()
    if rates is None:
        return
    warping = likelihood.warping
    links = list(warping.warpings) if isinstance(
        warping, _warp.ChainedWarping) else [warping]
    logs = [i for i, w in enumerate(links) if isinstance(
        w, (_warp.Log, _warp.CenteredLogRatio, _warp.BoxCox))]
    if not logs:
        return
    at = logs[-1]
    y = _np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    x = _tf.constant(y[_np.all(_np.isfinite(y), axis=1)])
    for w in links[:at]:
        x = w.forward(x)[0]
    link = links[at]
    log = _tf.math.log(x + link._shift()) if isinstance(link, _warp.BoxCox) \
        else link.forward(x)[0]
    z = link.forward(x)[0]
    for w in links[at + 1:]:
        z = w.forward(z)[0]
    log, z = _np.asarray(log), _np.asarray(z)
    design = _np.column_stack([z, _np.ones(len(z))])
    reach = _np.abs(_np.linalg.lstsq(design, log, rcond=None)[0][:-1])
    rates = _np.broadcast_to(_np.asarray(rates, dtype=float), [z.shape[1]])
    name, link_name = type(likelihood).__name__, type(link).__name__
    if not _np.all(rates > 0):
        _warnings.warn(
            "%s's noise has a tail heavier than any exponential under the "
            "log-like %s: pushed back through it, the value with the noise "
            "integrated out has no finite mean at any scale. A Gaussian "
            "noise has no such pole." % (name, link_name), stacklevel=3)
        return
    spread = reach.max(axis=1)          # one per noise component
    k = int(_np.argmin(rates / _np.maximum(spread, 1e-300)))
    _warnings.warn(
        "%s's noise has an exponential tail under the log-like %s: a warped "
        "unit reaches %.3g into the logarithm, so the value with the noise "
        "integrated out has a finite mean only while the tail's rate stays "
        "above %.3g and a finite variance above %.3g (component %d; the "
        "rate starts at %.3g). Training can drive the rate to the pole -- "
        "Jura's metals sat at 0.96 of the variance's. A Gaussian noise has "
        "no pole." % (name, link_name, spread[k], spread[k], 2 * spread[k],
                      k, rates[k]),
        stacklevel=3)


class Gaussian(_ContinuousLikelihood):
    """
    Gaussian likelihood.

    Equivalent to a squared error model. The latent variable maps to the mean,
    while the noise variance is a parameter.

    Without a `nugget` the noise holds the measurement error and the
    variation of the ground below the data's spacing as one variance, as
    every likelihood did before 0.11.0: on samples of one support the two
    are one sum. Declared, the nugget is a latent variance of its own, the
    ground's, which falls as a sample's support grows; it trains only where
    the training data hold supports of more than one size, and is held at
    its start, with a warning, where they do not. A prediction integrates it
    into the value and a block's `dispersion`, and `noise_variance` is then
    the measurement error alone.

    Parameters
    ----------
    warping
        The map from the data to the latent scale.
    sharpness
        Data augmentation: each row counts this many times.
    nugget
        The nugget's starting variance, on the latent scale; None for no
        nugget.
    nugget_range
        The reach of the nugget's field, in the data's coordinates: how far
        apart two points of one support must be before they stop sharing
        it. Required with `nugget`.

    See Also
    --------
    geoml.data.PointData.set_support : what a row stands for.
    """
    _WIDTH_PARAMETERS = {"noise": 2}   # a variance

    def __init__(self, warping: "_warp._Warping | None" = None,
                 sharpness: int = 1, nugget: "float | None" = None,
                 nugget_range: "float | None" = None):
        super().__init__(warping, sharpness, nugget, nugget_range)
        self._add_parameter(
            "noise",
            _gpr.PositiveParameter(
                _np.ones([1, self.size, 1]) * 0.1,
                _np.ones([1, self.size, 1]) * 1e-6,
                _np.ones([1, self.size, 1]) * 10
            )
        )
        self._start_error_narrow()

    def _make_distribution(self, loc):
        return _tfd.Normal(loc, _tf.sqrt(self.parameters["noise"].get_value()))

    def _widened(self, loc, nugget_variance):
        # a Gaussian convolved with a Gaussian: the variances add
        return _tfd.Normal(loc, _tf.sqrt(
            self.parameters["noise"].get_value()
            + nugget_variance[:, :, None]))


class Laplace(_ContinuousLikelihood):
    """
    Laplace's likelihood.

    Equivalent to a linear error model. The latent variable maps to the mean,
    while the distribution's scale factor is a parameter.

    `nugget` and `nugget_range` declare a nugget apart from the noise, as
    in `Gaussian`.
    """
    _WIDTH_PARAMETERS = {"scale": 1}

    def __init__(self, warping: "_warp._Warping | None" = None,
                 sharpness: int = 1, nugget: "float | None" = None,
                 nugget_range: "float | None" = None):
        super().__init__(warping, sharpness, nugget, nugget_range)
        self._add_parameter(
            "scale",
            _gpr.PositiveParameter(
                _np.ones([1, self.size, 1]) * 0.1,
                _np.ones([1, self.size, 1]) * 1e-12,
                _np.ones([1, self.size, 1]) * 10
            )
        )
        self._start_error_narrow()

    def _make_distribution(self, loc):
        return _tfd.Laplace(loc, self.parameters["scale"].get_value())

    def _tail_rates(self):
        return 1 / _np.ravel(self.parameters["scale"].get_value())


class Gamma(_ContinuousLikelihood):
    """
    Gamma likelihood.

    Used for strictly positive variables. The latent variable is shifted by a
    parameter and then mapped to the distribution's shape. The rate parameter
    is fixed at 1.0.

    `nugget` and `nugget_range` declare a nugget apart from the noise, as
    in `Gaussian`.
    """
    def __init__(self, warping: "_warp._Warping | None" = None,
                 sharpness: int = 1, nugget: "float | None" = None,
                 nugget_range: "float | None" = None):
        super().__init__(warping, sharpness, nugget, nugget_range)
        self._add_parameter(
            "mean_alpha",
            _gpr.RealParameter(
                _np.zeros([1, self.size, 1]),
                _np.zeros([1, self.size, 1]) - 3,
                _np.zeros([1, self.size, 1]) + 3
            )
        )

    # the latent reaches the shape, not a location
    _LOCATION = False

    def _make_distribution(self, loc):
        mean_alpha = self.parameters["mean_alpha"].get_value()
        return _tfd.Gamma(_tf.exp(loc + mean_alpha) + 0.01,
                          _tf.constant(1.0, _tf.float64))


class StudentT(_ContinuousLikelihood):
    """
    Student-T likelihood.

    A heavy-tailed distribution. The latent variable maps to the mean,
    while the scale and degrees of freedom are parameters.

    `nugget` and `nugget_range` declare a nugget apart from the noise, as
    in `Gaussian`.
    """
    _WIDTH_PARAMETERS = {"scale": 1}   # `df` is shape, not width

    def __init__(self, warping: "_warp._Warping | None" = None,
                 sharpness: int = 1, nugget: "float | None" = None,
                 nugget_range: "float | None" = None):
        super().__init__(warping, sharpness, nugget, nugget_range)
        self._add_parameter(
            "scale",
            _gpr.PositiveParameter(
                _np.ones([1, self.size, 1]) * 0.1,
                _np.ones([1, self.size, 1]) * 1e-9,
                _np.ones([1, self.size, 1]) * 10
            )
        )
        self._add_parameter(
            "df",
            _gpr.PositiveParameter(
                _np.ones([1, self.size, 1]) * 5.0,
                _np.ones([1, self.size, 1]) * 2.01,
                _np.ones([1, self.size, 1]) * 50.0
            )
        )
        self._start_error_narrow()

    def _make_distribution(self, loc):
        return _tfd.StudentT(
            df=self.parameters["df"].get_value(),
            loc=loc,
            scale=self.parameters["scale"].get_value())

    def _tail_rates(self):
        return _np.zeros(self.size)


class EpsilonInsensitive(_ContinuousLikelihood):
    """
    Epsilon-insensitive likelihood.

    Similar to the Laplace likelihood, with an addition `epsilon` parameter,
    below which error are not penalized. Can be used to obtain a model similar
    to the Support Vector Machine.

    `nugget` and `nugget_range` declare a nugget apart from the noise, as
    in `Gaussian`.
    """
    # `c_rate` is a rate -- the tail decays as exp(-c_rate * z) -- so the
    # width goes with its inverse, while `epsilon` is in the data's own units
    _WIDTH_PARAMETERS = {"c_rate": -1, "epsilon": 1}

    def __init__(self, warping: "_warp._Warping | None" = None,
                 sharpness: int = 1, nugget: "float | None" = None,
                 nugget_range: "float | None" = None):
        super().__init__(warping, sharpness, nugget, nugget_range)
        self._add_parameter(
            "epsilon",
            _gpr.PositiveParameter(
                _np.ones([1, self.size, 1]) * 0.001,
                _np.ones([1, self.size, 1]) * 1e-9,
                _np.ones([1, self.size, 1]) * 10
            )
        )
        self._add_parameter(
            "c_rate",
            _gpr.PositiveParameter(
                _np.ones([1, self.size, 1]) * 1,
                _np.ones([1, self.size, 1]) * 1e-3,
                _np.ones([1, self.size, 1]) * 1e3
            )
        )
        self._start_error_narrow()

    def _make_distribution(self, loc):
        return _gmp.EpsilonInsensitive(
            loc,
            scale=self.parameters["c_rate"].get_value(),
            epsilon=self.parameters["epsilon"].get_value()
        )

    def _tail_rates(self):
        return _np.ravel(self.parameters["c_rate"].get_value())


class Huber(_ContinuousLikelihood):
    """
    Huber's likelihood.

    Based on the Huber loss.

    `nugget` and `nugget_range` declare a nugget apart from the noise, as
    in `Gaussian`.
    """
    # `threshold` is measured in units of `std`, so widening moves the scale
    # alone and the shape of the loss is preserved
    _WIDTH_PARAMETERS = {"std": 1}

    def __init__(self, warping: "_warp._Warping | None" = None,
                 sharpness: int = 1, nugget: "float | None" = None,
                 nugget_range: "float | None" = None):
        super().__init__(warping, sharpness, nugget, nugget_range)
        self._add_parameter(
            "threshold",
            _gpr.PositiveParameter(
                _np.ones([1, self.size, 1]) * 3,
                _np.ones([1, self.size, 1]) * 1e-2,
                _np.ones([1, self.size, 1]) * 100)
        )
        self._add_parameter(
            "std",
            _gpr.PositiveParameter(
                _np.ones([1, self.size, 1]) * 1,
                _np.ones([1, self.size, 1]) * 1e-3,
                _np.ones([1, self.size, 1]) * 10)
        )
        self._start_error_narrow()

    def _make_distribution(self, loc):
        return _gmp.Huber(
            loc,
            scale=self.parameters["std"].get_value(),
            epsilon=self.parameters["threshold"].get_value()
        )

    def _tail_rates(self):
        return _np.ravel(self.parameters["threshold"].get_value()
                         / self.parameters["std"].get_value())


# The multivariate twins are the scalar likelihoods with a wider default
# warping -- the machinery is one class since the scalar/multivariate split
# collapsed into `_ContinuousLikelihood`. `MultivariateLaplace` and
# `MultivariateHuber` keep their historical parameter names and initial
# values, so a model saved with either still loads.

class MultivariateGaussian(Gaussian):
    def __init__(self, n_components: int,
                 warping: "_warp._Warping | None" = None,
                 sharpness: int = 1):
        if warping is None:
            warping = _warp.ZScore(n_components)
        super().__init__(warping, sharpness=sharpness)


class MultivariateLaplace(_ContinuousLikelihood):
    _WIDTH_PARAMETERS = {"rate": 1}   # the name is historical; it is a scale

    def __init__(self, n_components: int,
                 warping: "_warp._Warping | None" = None,
                 sharpness: int = 1):
        if warping is None:
            warping = _warp.ZScore(n_components)
        super().__init__(warping, sharpness=sharpness)
        self._add_parameter(
            "rate",
            _gpr.PositiveParameter(
                _np.ones([1, self.size, 1]) * 0.1,
                _np.ones([1, self.size, 1]) * 1e-6,
                _np.ones([1, self.size, 1]) * 10)
        )

    def _make_distribution(self, loc):
        return _tfd.Laplace(loc, self.parameters["rate"].get_value())

    def _tail_rates(self):
        return 1 / _np.ravel(self.parameters["rate"].get_value())


class MultivariateEpsilonInsensitive(EpsilonInsensitive):
    def __init__(self, n_components: int,
                 warping: "_warp._Warping | None" = None,
                 sharpness: int = 1):
        if warping is None:
            warping = _warp.ZScore(n_components)
        super().__init__(warping, sharpness=sharpness)


class MultivariateHuber(Huber):
    def __init__(self, n_components: int,
                 warping: "_warp._Warping | None" = None,
                 sharpness: int = 1):
        if warping is None:
            warping = _warp.ZScore(n_components)
        super().__init__(warping, sharpness=sharpness)
        self.parameters["std"].set_value(_np.ones([1, self.size, 1]) * 0.1)


# The families a `Mixture` can be built from: every continuous likelihood
# whose parameters set a width. `Gamma` is absent because its spread is tied
# to its mean, so its components could not differ in scale alone.
_MIXTURE_FAMILIES = {
    "gaussian": Gaussian,
    "laplace": Laplace,
    "studentt": StudentT,
    "student_t": StudentT,
    "epsiloninsensitive": EpsilonInsensitive,
    "huber": Huber,
}


class _MixtureDensity:
    """The density of a weighted mixture, for the training expectation.

    Not a TFP distribution: `log_lik` asks for nothing but `log_prob`, and
    the prediction side never touches this object -- the noise integral runs
    each component on its own nodes (`Mixture._noise_values`), which is exact
    where a joint quantile would need root-finding.

    The mixture is over the **row**: the columns' densities are multiplied
    first and the components weighted afterwards, so one component explains
    a whole measurement. Taking it the other way round -- a component per
    column, sharing one weight -- is a different model (cellwise
    contamination) and not the one a vector variable describes, where the
    columns are one observation in sample space. On a single column the two
    coincide, which is why the answer comes back with the column axis kept.
    """

    def __init__(self, distributions, weights):
        self.distributions = distributions
        self.weights = weights

    def log_prob(self, x):
        return self._mixed([d.log_prob(x) for d in self.distributions])

    # a probability of one column: scored only where the mixture has one
    # (`Mixture._column_quadrature`), where the row is that column
    def log_cdf(self, x):
        return self._mixed([d.log_cdf(x) for d in self.distributions])

    def log_survival_function(self, x):
        return self._mixed(
            [d.log_survival_function(x) for d in self.distributions])

    def _mixed(self, parts):
        log_w = _tf.math.log(self.weights)
        parts = _tf.reduce_sum(_tf.stack(parts, axis=0), axis=2,
                               keepdims=True)
        return _tf.reduce_logsumexp(
            parts + log_w[:, None, None, None], axis=0)


def _separate(component, factor):
    """Widen a component to `factor` times the family's own default.

    A family declares which parameters carry its width and how (see
    `_ContinuousLikelihood._WIDTH_PARAMETERS`): a variance moves with the
    square of the factor, a rate with its inverse. The bounds move with the
    value where they would otherwise clamp it -- a ceiling chosen for one
    noise has no say over a component built to be the wide one, and a value
    silently clamped back would leave the components identical, which is the
    one thing this exists to prevent.
    """
    for name, exponent in component._WIDTH_PARAMETERS.items():
        parameter = component.parameters[name]
        value = _np.asarray(parameter.get_value().numpy()) * factor ** exponent
        low = _np.asarray(
            parameter._back_transform(parameter.min_transformed).numpy())
        high = _np.asarray(
            parameter._back_transform(parameter.max_transformed).numpy())
        parameter.set_limits(min_val=_np.minimum(value, low),
                             max_val=_np.maximum(value, high))
        parameter.set_value(value)


# a mixture's measurement quantile: the grid it is settled on, and the
# Newton steps that finish each node from it (`Mixture._measurement_values`)
_QUANTILE_GRID = 257
_NEWTON_STEPS = 6


class Mixture(_ContinuousLikelihood):
    """A likelihood whose noise is a mixture of scales.

    The noise on a measurement comes from one of `n_components` copies of
    `family`, all sharing the latent location and differing in width, with
    trainable proportions. It fits data whose scatter is not one number -- a
    careful assay and a rushed one, a fresh core and a weathered one -- and,
    unlike a heavy-tailed likelihood, it says which mechanism each
    measurement came from (:meth:`responsibilities`).

    Parameters
    ----------
    warping : geoml.warping.Warping
        The mixture's own warping, applied once to the data. It sizes the
        mixture, and the components with it.
    n_components : int
        How many noise scales, at least two.
    family : str
        The distribution every component takes: `"gaussian"`, `"laplace"`,
        `"studentt"`, `"epsiloninsensitive"` or `"huber"`.
    separation : float
        How much wider each component is than the one before it, at
        construction. Only the family's width parameters move.
    weights : array-like, optional
        Initial mixing proportions, one per component, summing to one.
        Default: 0.95 on the narrowest, the rest split evenly.
    contamination : list of bool, optional
        Which components describe error rather than ground. Default: none of
        them. At least one component must be genuine.
    sharpness : int
        Data augmentation factor, as in every likelihood.

    Attributes
    ----------
    components : list of _ContinuousLikelihood
        The noise scales, narrowest first.
    contamination : list of bool
        Which of them describe error rather than ground.

    Raises
    ------
    ValueError
        If fewer than two components are asked for, if `family` is not one of
        the names above, if the contamination flags do not match the
        components, or if every component is marked as contamination.

    See Also
    --------
    responsibilities : which component each measurement came from.
    geoml.warping.ZScore : pair the mixture with `robust=True`.

    Notes
    -----
    The mixture is over the **row**. In a vector or compositional variable
    the columns are one observation, so the densities are multiplied across
    them before the components are weighted, giving one responsibility per
    location rather than one per element. The components' scales stay per
    column. That density does not factorize, so a vector mixture takes its
    latent expectation over the joint posterior samples rather than each
    column's quadrature.

    Contamination is declared, not assumed. By default every component
    describes the ground and the mixture is a noise model. Marking a
    component as contamination says its readings replace a measurement
    rather than report one: :meth:`integrated_backward` then leaves it out of
    the value while keeping it in the spread reported beside it. Training and
    :meth:`measurement_samples` always use the full mixture.

    Components of equal width do not pull apart in training, which is why
    `separation` spreads them at construction. Pair the mixture with a
    warping led by `ZScore(size, robust=True)`, so that a gross outlier
    cannot set the scale everything else is normalized by.

    References
    ----------
    Kuss, M. (2006) *Gaussian Process Models for Robust Regression,
    Classification, and Reinforcement Learning*. PhD thesis, TU Darmstadt.

    Stegle, O., Fallert, S. V., MacKay, D. J. C. and Brage, S. (2008)
    Gaussian process robust regression for noisy heart rate data.
    *IEEE Transactions on Biomedical Engineering* 55(9), 2143-2151.

    Examples
    --------
    >>> warping = geoml.warping.ChainedWarping(
    ...     geoml.warping.ZScore(1, robust=True),
    ...     geoml.warping.Spline(1))
    >>> likelihood = geoml.likelihood.Mixture(
    ...     warping, n_components=2, contamination=[False, True])
    """

    def __init__(self, warping: "_warp._Warping", n_components: int = 2,
                 family: str = "gaussian", separation: float = 3.0,
                 weights: "_types.ArrayLike | None" = None,
                 contamination: "Sequence[bool] | None" = None,
                 sharpness: int = 1):
        n_components = int(n_components)
        if n_components < 2:
            raise ValueError("a mixture needs at least two components")
        try:
            component_class = _MIXTURE_FAMILIES[str(family).lower()]
        except KeyError:
            raise ValueError(
                "unknown mixture family %r; it takes one of %s. A family is "
                "eligible when its parameters set a width, which Gamma's do "
                "not -- its spread is tied to its mean"
                % (family, ", ".join(sorted(_MIXTURE_FAMILIES))))
        super().__init__(warping, sharpness)

        self.components = []
        for i in range(n_components):
            # the component's own warping plays no part -- the mixture's is
            # the one applied, once -- but it is what sizes its parameters,
            # so it is built at the mixture's width and then frozen
            component = component_class(_warp.ZScore(self.size))
            for parameter in component.warping._all_parameters:
                parameter.fix()
            _separate(component, separation ** i)
            self.components.append(self._register(component))

        if contamination is None:
            contamination = [False] * n_components
        contamination = [bool(c) for c in contamination]
        if len(contamination) != n_components:
            raise ValueError("one contamination flag per component")
        if all(contamination):
            raise ValueError("at least one component must describe the "
                             "ground rather than contamination")
        self.contamination = contamination

        if weights is None:
            weights = _np.full([n_components], 0.05 / (n_components - 1))
            weights[0] = 0.95
        self._add_parameter(
            "weights",
            _gpr.CompositionalParameter(_np.asarray(weights, dtype=float)))

    def _column_quadrature(self):
        # the row-level mixture does not factorize over the columns, so the
        # latent expectation runs over the joint samples; on one column the
        # two readings are the same and the quadrature is exact and cheaper
        return self.size == 1 and self.warping.elementwise

    def _tail_rates(self):
        # the widest component's tail is the one that reaches the pole
        rates = [r for r in (c._tail_rates() for c in self.components)
                 if r is not None]
        return None if not rates else _np.min(rates, axis=0)

    def _component_distributions(self):
        zero = _tf.constant(0.0, _tf.float64)
        return [c._make_distribution(zero) for c in self.components]

    def _make_distribution(self, loc):
        w = self.parameters["weights"].get_value()
        return _MixtureDensity(
            [c._make_distribution(loc) for c in self.components], w)

    def _noise_values(self, joint=False):
        """Every component's nodes, carrying two weightings.

        The value is averaged over the genuine components alone -- a
        contaminated reading replaces the measurement and says nothing about
        the ground it displaced -- with their weights renormalized, while the
        spread reported beside it is of a *measurement*, which can be a bad
        one, and so keeps the mixture's own weights. With nothing declared as
        contamination, which is the default, the two vectors are equal and
        this is an ordinary noise integral.
        """
        u, node_w = self._noise_nodes(joint)
        w = self.parameters["weights"].get_value()
        genuine = _tf.constant([0.0 if bad else 1.0
                                for bad in self.contamination], _tf.float64)
        w_value = w * genuine
        w_value = w_value / _tf.reduce_sum(w_value)

        distributions = self._component_distributions()
        eps = _tf.concat([d.quantile(u[:, :, None]) for d in distributions],
                         axis=0)
        value = _tf.concat([node_w * w_value[k]
                            for k in range(len(distributions))], axis=0)
        spread = _tf.concat([node_w * w[k]
                             for k in range(len(distributions))], axis=0)
        return eps, value, spread

    def _measurement_values(self, n_nodes, shift=None):
        """Equal-share nodes of the full mixture, contamination included.

        A fresh measurement can be a bad one, so what a sample would read is
        described by everything. The mixture quantile has no closed form. It
        is settled once on a fixed grid of `_QUANTILE_GRID` probabilities,
        evenly spaced in normal score between the nodes' clip limits, by
        sixty bisections of the closed-form CDF; each node then starts from
        linear interpolation inside its grid interval and takes
        `_NEWTON_STEPS` Newton steps, one falling outside the interval
        replaced by a bisection of it. With a shift the nodes are the whole
        `(n_nodes, n, size, n_sim)` set of a batch, and bisecting all of it
        cost 13.6 s for a 20 000-row batch at the defaults on the CPU; the
        grid and the steps take 2.8, to the same values within the CDF's
        own conditioning (1e-10 at most, in the tails).
        """
        u = self._measurement_nodes(n_nodes, shift)
        if shift is None:
            u = u[:, :, None]
        rank = len(u.shape)
        w = self.parameters["weights"].get_value()
        distributions = self._component_distributions()

        def mixture(x, weights, which):
            parts = _tf.stack([getattr(d, which)(x) for d in distributions],
                              axis=0)
            return _tf.reduce_sum(parts * weights, axis=0)

        # the grid, its ends at the clip limits so every node lies inside
        z = _np.linspace(_scipy_ndtri(1e-6), -_scipy_ndtri(1e-6),
                         _QUANTILE_GRID)
        g = _np.clip(_scipy_ndtr(z), 1e-6, 1 - 1e-6)
        grid = _tf.constant(_np.tile(g[:, None, None], [1, self.size, 1]))
        w_grid = _tf.reshape(w, [-1, 1, 1, 1])
        quantiles = _tf.stack([d.quantile(grid) for d in distributions],
                              axis=0)
        lo = _tf.reduce_min(quantiles, axis=0)
        hi = _tf.reduce_max(quantiles, axis=0)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            below = mixture(mid, w_grid, "cdf") < grid
            lo = _tf.where(below, mid, lo)
            hi = _tf.where(below, hi, mid)
        # (size, grid): one row of quantiles per column
        table = _tf.transpose(0.5 * (lo + hi)[:, :, 0])

        # each node's interval, found from its normal score; the column
        # axis is the second last, brought first to gather by column
        step = (z[-1] - z[0]) / (_QUANTILE_GRID - 1)
        j = _tf.clip_by_value(
            _tf.cast(_tf.floor((_tf.math.ndtri(u) - z[0]) / step), _tf.int32),
            0, _QUANTILE_GRID - 2)
        perm = [rank - 2] + [a for a in range(rank) if a != rank - 2]
        back = list(_np.argsort(perm))

        def by_column(index):
            flat = _tf.reshape(_tf.transpose(index, perm), [self.size, -1])
            found = _tf.gather(table, flat, batch_dims=1)
            return _tf.transpose(
                _tf.reshape(found, _tf.shape(_tf.transpose(index, perm))),
                back)

        lo, hi = by_column(j), by_column(j + 1)
        g = _tf.constant(g)
        g_lo, g_hi = _tf.gather(g, j), _tf.gather(g, j + 1)
        x = lo + (u - g_lo) / (g_hi - g_lo) * (hi - lo)

        w = _tf.reshape(w, [-1] + [1] * rank)
        for _ in range(_NEWTON_STEPS):
            f = mixture(x, w, "cdf") - u
            lo = _tf.where(f < 0, x, lo)
            hi = _tf.where(f < 0, hi, x)
            newton = x - f / mixture(x, w, "prob")
            inside = (newton >= lo) & (newton <= hi) \
                & _tf.math.is_finite(newton)
            x = _tf.where(inside, newton, 0.5 * (lo + hi))
        return x

    def responsibilities(self, latent_mean: _types.ArrayLike,
                         latent_variance: _types.ArrayLike,
                         values: _types.ArrayLike) -> _types.FloatArray:
        """Posterior probability that each row came from each component.

        One answer per row: the densities are multiplied across the columns
        before the components are weighted, as the likelihood fits them.

        Parameters
        ----------
        latent_mean, latent_variance
            The model's posterior at the measured locations, of shape
            `(n_data,)` or `(n_data, size)`, as `predict` stores them.
        values
            The measurements, in their own units, of the same shape.

        Returns
        -------
        ndarray
            Of shape `(n_data, n_components)`, rows summing to one.

        See Also
        --------
        geoml.models.VGPNetwork.responsibilities : the way in from a
            container, which also files the answer on the variable.

        Notes
        -----
        The latent expectation is taken column by column, off the marginals
        a prediction stores, so several columns are treated as independent.
        Read the result on data the model has not seen: at a training
        location the model interpolates its own measurement.
        """
        mu = _tf.constant(_np.atleast_2d(_np.transpose(latent_mean)).T,
                          _tf.float64)
        var = _tf.constant(_np.atleast_2d(_np.transpose(latent_variance)).T,
                           _tf.float64)
        y = _tf.constant(_np.atleast_2d(_np.transpose(values)).T, _tf.float64)
        self.warping.refresh()
        y_warped, _ = self.warping.forward(y)

        vals = _tf.sqrt(2 * var[:, :, None]) * _ROOTS_64[None, None, :] \
            + mu[:, :, None]
        log_gh = _tf.math.log(_WEIGHTS_64)[None, None, :]

        # E_q[p_k(y | f)] per column by Gauss-Hermite, joined over columns
        # (exact: the density factorizes and the marginals are independent),
        # then weighted across components
        log_lik = []
        for component in self.components:
            distribution = component._make_distribution(vals)
            log_density = distribution.log_prob(y_warped[:, :, None])
            per_column = _tf.reduce_logsumexp(log_density + log_gh, axis=2)
            log_lik.append(_tf.reduce_sum(per_column, axis=1))
        log_lik = _tf.stack(log_lik, axis=1)

        log_w = _tf.math.log(self.parameters["weights"].get_value())
        log_post = log_lik + log_w[None, :]
        return _tf.exp(log_post
                       - _tf.reduce_logsumexp(log_post, axis=1,
                                              keepdims=True)).numpy()


def _interleaved_points(n):
    """`(j + 0.5) / n` for j in 0..n-1, in an order that spreads them: the
    rank of each index's base-2 radical inverse, so any first k points
    sample (0, 1) about evenly."""
    def radical_inverse(i):
        value, scale = 0.0, 0.5
        while i:
            value += scale * (i & 1)
            i >>= 1
            scale /= 2
        return value
    order = _np.argsort(_np.argsort([radical_inverse(i) for i in range(n)]))
    return (order + 0.5) / n


class LikelihoodMixture(_Likelihood):
    """
    A mixture of whole likelihoods, each with its own latent value.

    Every measurement comes from exactly one population, chosen by its value
    rather than its place, so the populations cross and overlap anywhere and
    a prediction is a mixture -- multimodal where they separate (the
    overlapping mixture of GPs of Lázaro-Gredilla et al., 2012). Not to be
    confused with :class:`Mixture`, which mixes several noise widths around
    one latent value through one warping: here each population reads its own
    latent columns and brings its own family, noise and warping, so two
    populations may differ in skew as well as in location.

    Population `k` reads the next `components[k].size` latent columns, in
    the order given; under `shares="latent"` one more column per population
    follows them, whose softmax, scaled by a trained `amplitude` and moved
    by a trained `bias` per population, is the share of each population from
    place to place -- the bias being what the shares return to away from the
    data. A shared warping is the same object given to every component.
    The share columns are best read from a GP of their own, apart from the
    populations', which a categorical likelihood on a logged domain may
    also read.

    Parameters
    ----------
    components
        Two or more continuous likelihoods, one per population, all reading
        the variable's number of columns.
    weights
        The populations' shares under `shares="fixed"`, summing to one;
        equal by default, and set from the data by `initialize`.
    shares
        `"fixed"`, one share per population over the whole model, or
        `"latent"`, shares read from latent columns, so that they change
        from place to place.

    Notes
    -----
    The bound at each row is `log Σ_k π_k exp(E_q[log p_k(y | f_k)])`, each
    population's density in data space with its own warping's Jacobian;
    with latent shares it is averaged over the share columns' realizations.
    Realization `s` holds one point `u_s` in (0, 1), interleaved, and at
    each location belongs to the population whose interval of its own
    cumulative shares holds it -- the same population everywhere when the
    shares are fixed, one that changes where its share field crosses the
    point when they are latent. Either way the fraction of realizations in a
    population is the expected share, so the plain ensemble is the mixture.

    References
    ----------
    Lázaro-Gredilla, M., Van Vaerenbergh, S. and Lawrence, N. D. (2012).
    Overlapping mixtures of Gaussian processes for the data association
    problem. Pattern Recognition, 45(4), 1386-1395.
    """
    _MONTE_CARLO = True
    warped = True

    def __init__(self, components: "Sequence[_ContinuousLikelihood]",
                 weights: "_types.ArrayLike | None" = None,
                 shares: str = "fixed"):
        components = list(components)
        if len(components) < 2:
            raise ValueError("a mixture needs at least two components")
        for component in components:
            if not isinstance(component, _ContinuousLikelihood):
                raise TypeError(
                    "a component is a continuous likelihood, got %s"
                    % type(component).__name__)
        widths = {c.warping.size_in for c in components}
        if len(widths) > 1:
            raise ValueError(
                "every component must read the variable's columns; these "
                "read %s" % sorted(widths))
        if shares not in ("fixed", "latent"):
            raise ValueError("shares is 'fixed' or 'latent', got %r"
                             % (shares,))
        n = len(components)
        self.n_populations = n
        self.shares = shares
        self._population_size = sum(c.size for c in components)
        super().__init__(self._population_size
                         + (n if shares == "latent" else 0))
        self.components = [self._register(c) for c in components]

        if shares == "latent":
            if weights is not None:
                raise ValueError("weights are the fixed shares; latent "
                                 "shares are read from the leaf")
            # a variance, as `GaussianMixture`'s: the share columns come
            # from a GP of prior variance one, which caps how sharply the
            # shares can pass from one population to the next
            self._add_parameter("amplitude",
                                _gpr.PositiveParameter(1.0, 0.01, 100.0))
            # what the shares return to where the share columns do (to
            # zero, away from the data): equal shares unless trained
            self._add_parameter("bias", _gpr.RealParameter(
                _np.zeros(n), _np.full(n, -10.0), _np.full(n, 10.0)))
            return
        if weights is None:
            weights = _np.full([n], 1.0 / n)
        weights = _np.asarray(weights, dtype=float)
        if weights.shape != (n,):
            raise ValueError("one weight per component")
        self._add_parameter("weights", _gpr.CompositionalParameter(weights))

    @property
    def data_size(self) -> int:
        return self.components[0].data_size

    def _slices(self):
        start = 0
        for component in self.components:
            yield component, slice(start, start + component.size)
            start += component.size

    def _share_logits(self, columns):
        """The share columns scaled by the amplitude and moved by the bias,
        `(n, K, S)`."""
        return columns * _tf.sqrt(self.parameters["amplitude"].get_value()) \
            + self.parameters["bias"].get_value()[None, :, None]

    def _share_values(self, latent):
        """The shares, `(n, K, S)` for latent columns `(n, size, S)`, or
        `(1, K, 1)` when they are fixed."""
        if self.shares == "fixed":
            return self.parameters["weights"].get_value()[None, :, None]
        return _tf.nn.softmax(self._share_logits(
            latent[:, self._population_size:, :]), axis=1)

    def _row_terms(self, mu, var, y, samples, latent_gaussian):
        """`E_q[log p_k(y | f_k)]` plus the warping's log-Jacobian, one
        column per population, `(n, K)`."""
        terms = []
        for component, columns in self._slices():
            component.warping.refresh()
            warped, log_derivative = component.warping.forward(y)
            if latent_gaussian and component._column_quadrature():
                nodes = _tf.sqrt(2 * var[:, columns, None]) \
                    * _ROOTS_64[None, None, :] + mu[:, columns, None]
                log_density = component._make_distribution(nodes).log_prob(
                    warped[:, :, None])
                expected = _tf.reduce_sum(
                    _tf.reduce_sum(log_density, axis=1)
                    * _WEIGHTS_64[None, :], axis=1)
            else:
                log_density = component._make_distribution(
                    samples[:, columns, :]).log_prob(warped[:, :, None])
                expected = _tf.reduce_mean(
                    _tf.reduce_sum(log_density, axis=1), axis=1)
            terms.append(expected + log_derivative)
        return _tf.stack(terms, axis=1)

    def log_lik(self, mu, var, y, has_value, samples=None,
                *args, latent_gaussian=True, **kwargs):
        terms = self._row_terms(mu, var, y, samples, latent_gaussian)
        if self.shares == "fixed":
            log_w = _tf.math.log(self.parameters["weights"].get_value())
            bound = _tf.reduce_logsumexp(terms + log_w[None, :], axis=1)
        else:
            if samples is None:
                raise ValueError(
                    "latent shares are read off the realizations, and "
                    "log_lik was given none")
            # averaged over the share columns' realizations, inside the log
            log_w = _tf.nn.log_softmax(self._share_logits(
                samples[:, self._population_size:, :]), axis=1)
            bound = _tf.reduce_mean(_tf.reduce_logsumexp(
                terms[:, :, None] + log_w, axis=1), axis=1)
        # the mixture is over the row: a row counts whole or not at all
        row = _tf.reduce_min(has_value, axis=1)
        return _tf.reduce_sum(bound * row)

    def _location_labels(self, sims):
        """Which population each realization takes at each location,
        `(n, n_sim)`: the realization's interleaved point placed among its
        own cumulative shares there."""
        n_sim = sims.shape[2]
        points = _tf.constant(_interleaved_points(n_sim), _tf.float64)
        edges = _tf.cumsum(self._share_values(sims), axis=1)
        below = _tf.cast(edges <= points[None, None, :], _tf.int32)
        labels = _tf.minimum(_tf.reduce_sum(below, axis=1),
                             self.n_populations - 1)
        return labels + _tf.zeros([_tf.shape(sims)[0], 1], _tf.int32)

    def labels(self, n_sim: int) -> _np.ndarray:
        """Which population each of `n_sim` realizations belongs to, under
        fixed shares (the same everywhere)."""
        if self.shares != "fixed":
            raise ValueError("under latent shares a realization's "
                             "population changes from place to place")
        dummy = _tf.zeros([1, self.size, n_sim], _tf.float64)
        return self._location_labels(dummy).numpy()[0]

    def _by_label(self, per_population, labels, n_nodes=1):
        """One array out of one per population, each realization taken
        from its own population at each location; `where`, so a value one
        population cannot give (an overflow beyond its range) never reaches
        another's."""
        labels = _tf.tile(labels, [1, n_nodes])[:, None, :]
        out = _tf.zeros_like(per_population[0])
        for k, values in enumerate(per_population):
            out = _tf.where(labels == k, values, out)
        return out

    def predict(self, mu, var, sims, explained_var, *args, include_noise=True,
                n_splits=None, cutoffs=None, jitter=None, dominance=None,
                **kwargs):
        labels = self._location_labels(sims)
        values, noise, by_population = [], [], []
        for component, columns in self._slices():
            v, e = component._values_and_noise(
                sims[:, columns, :], include_noise,
                None if jitter is None else jitter[:, columns])
            values.append(v)
            noise.append(e)
            by_population.append(
                _aggregate(_tf.reduce_mean(v, axis=2), n_splits=n_splits))
        values = self._by_label(values, labels)
        noise = self._by_label(noise, labels)
        shares = _tf.reduce_mean(
            self._share_values(sims) + _tf.zeros_like(sims[:, :1, :1]),
            axis=2)

        dispersion = _tf.reduce_mean(
            _dispersion(values, n_splits=n_splits), axis=2)
        noise = _aggregate(_tf.reduce_mean(noise, axis=2), n_splits=n_splits)
        sims_out = _aggregate(values, n_splits=n_splits)
        var = _aggregate(var[:, :self._population_size], n_splits=n_splits)

        out = {"simulations": sims_out,
               "average_sim": _tf.reduce_mean(sims_out, axis=2),
               "dispersion": dispersion,
               "noise_variance": noise,
               "uncertainty": _tf.reduce_mean(var, axis=1),
               "population_prediction": _tf.stack(by_population, axis=2),
               "shares": _aggregate(shares, n_splits=n_splits),
               }
        if n_splits is None:
            # a population per realization is a point's; a block holds
            # several, and a label cannot be averaged
            out["population"] = labels
        if cutoffs is not None:
            out["proportions"] = _proportions(
                values, cutoffs, n_splits=n_splits)
            out["divided"] = _divided(values, cutoffs, n_splits=n_splits)
        if dominance is not None:
            out["dominance_divided"] = _dominance_divided(
                values, dominance, n_splits=n_splits)
        return out

    def measurement_samples(self, sims, n_nodes=_MEASUREMENT_NODES,
                            shift=None, jitter=None, jitter_shift=None):
        labels = self._location_labels(sims)
        samples = []
        for component, columns in self._slices():
            samples.append(component.measurement_samples(
                sims[:, columns, :], n_nodes,
                None if shift is None else shift[:, columns, :],
                None if jitter is None else jitter[:, columns],
                jitter_shift))
        # `measurement_samples` lays the nodes out node by node
        return self._by_label(samples, labels, n_nodes)

    def _expected_log_shares(self, mu, var):
        """`log E[share_k]` at each row, `(n, K)`: the fixed shares, or the
        softmax averaged over 64 scrambled-Sobol draws of the share
        columns."""
        if self.shares == "fixed":
            return _tf.math.log(
                self.parameters["weights"].get_value())[None, :]
        from scipy.stats import norm
        points = _rnd.sobol_engine(self.n_populations, _SOBOL_SEED).random(
            _SOBOL_NODES)
        z = _tf.constant(norm.ppf(_np.clip(points, 1e-6, 1 - 1e-6)).T,
                         _tf.float64)
        columns = slice(self._population_size, self.size)
        draws = mu[:, columns, None] + _tf.sqrt(var[:, columns, None]) \
            * z[None, :, :]
        return _tf.math.log(_tf.reduce_mean(
            _tf.nn.softmax(self._share_logits(draws), axis=1), axis=2))

    def responsibilities(self, latent_mean: _types.ArrayLike,
                         latent_variance: _types.ArrayLike,
                         values: _types.ArrayLike) -> _types.FloatArray:
        """Posterior probability that each row came from each population.

        Parameters
        ----------
        latent_mean, latent_variance
            The latent posterior at the measured locations, `(n, size)`.
        values
            The measurements, in their own units, `(n, columns)`.

        Returns
        -------
        ndarray
            Of shape `(n, n_populations)`, rows summing to one.
        """
        mu = _tf.constant(_np.atleast_2d(latent_mean), _tf.float64)
        var = _tf.constant(_np.atleast_2d(latent_variance), _tf.float64)
        y = _tf.constant(_np.atleast_2d(values), _tf.float64)
        log_gh = _tf.math.log(_WEIGHTS_64)[None, None, :]
        log_lik = []
        for component, columns in self._slices():
            component.warping.refresh()
            warped, log_derivative = component.warping.forward(y)
            nodes = _tf.sqrt(2 * var[:, columns, None]) \
                * _ROOTS_64[None, None, :] + mu[:, columns, None]
            log_density = component._make_distribution(nodes).log_prob(
                warped[:, :, None])
            per_column = _tf.reduce_logsumexp(log_density + log_gh, axis=2)
            log_lik.append(_tf.reduce_sum(per_column, axis=1)
                           + log_derivative)
        log_post = _tf.stack(log_lik, axis=1) \
            + self._expected_log_shares(mu, var)
        return _tf.exp(log_post - _tf.reduce_logsumexp(
            log_post, axis=1, keepdims=True)).numpy()

    def initialize(self, y, weights=None):
        """Starts the populations apart: the rows clustered into as many
        groups as there are populations, each component's warping started
        on its own group, the shares -- fixed, or the latent shares' bias --
        on the groups' sizes.

        The clustering is on each column through a Yeo-Johnson power
        transform, standardized, so a skewed grade splits into its
        populations rather than its outliers while the gap between them
        survives; seeded from the package generator.
        """
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import PowerTransformer
        y = _np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y[:, None]
        n = y.shape[0]
        # not normal scores: in one column they are symmetric whatever the
        # data, so two groups always met at the median, and the two
        # splits either side of it tied -- the clustering broke the tie
        # differently from run to run
        scores = PowerTransformer(method="yeo-johnson").fit_transform(y)
        k = self.n_populations
        groups = KMeans(k, n_init=10, random_state=int(
            _rnd.rng().integers(2 ** 31))).fit_predict(scores)
        # the lowest group first, so the populations keep a stable order
        order = _np.argsort([scores[groups == g].mean() for g in range(k)])
        w = _np.ones(n) if weights is None else _np.asarray(weights, float)
        sizes = []
        for component, g in zip(self.components, order):
            member = groups == g
            component.initialize(
                y[member], None if weights is None else w[member])
            sizes.append(w[member].sum())
        sizes = _np.asarray(sizes) / _np.sum(sizes)
        if self.shares == "fixed":
            self.parameters["weights"].set_value(sizes)
        else:
            self.parameters["bias"].set_value(
                _np.log(sizes) - _np.mean(_np.log(sizes)))


class Bernoulli(_Likelihood):
    def __init__(self, shift: float = 0, sharpness: int = 1):
        """
        Bernoulli's likelihood.

        Used for binary categorical variables.

        Parameters
        ----------
        shift : double
            How much to favor the positive or negative class. Value between
            -5 and 5.
        sharpness : int
            Data augmentation. The weight of the data is multiplied by this
            factor. Results in sharper transitions between positive and
            negative regions.
        """
        super().__init__(1)
        self.sharpness = sharpness
        self._add_parameter("shift", _gpr.RealParameter(shift, -5, 5))
        self._add_parameter("slope", _gpr.PositiveParameter(1, 0.01, 100))

    def log_lik(self, mu, var, y, has_value, *args, **kwargs):
        vals = _tf.expand_dims(_ROOTS_64, axis=0)
        vals = _tf.sqrt(2 * var) * vals + mu  # [n_data, n_vals]
        w = _tf.expand_dims(_WEIGHTS_64, axis=0)

        shift = self.parameters["shift"].get_value()
        slope = self.parameters["slope"].get_value()
        # distribution = _tfd.Normal(- shift, _tf.constant(1.0, _tf.float64))
        distribution = _tfd.Normal(- shift, 1 / slope)

        log_density = distribution.log_cdf(vals) * y \
                      + distribution.log_survival_function(vals) * (1 - y)
        log_density = _tf.reduce_sum(log_density * w, axis=1, keepdims=True)

        lik = _tf.reduce_sum(log_density * has_value)

        return lik * self.sharpness

    def predict(self, mu, var, sims, explained_var, n_splits=None, *args,
                supported=False, **kwargs):
        vals = _tf.expand_dims(_ROOTS_64, axis=0)
        vals = _tf.sqrt(2 * var) * vals + mu  # [n_data, n_vals]
        w = _tf.expand_dims(_WEIGHTS_64, axis=0)

        shift = self.parameters["shift"].get_value()
        slope = self.parameters["slope"].get_value()
        # distribution = _tfd.Normal(- shift, _tf.constant(1.0, _tf.float64))
        distribution = _tfd.Normal(- shift, 1 / slope)

        prob = distribution.cdf(vals)
        prob = _tf.reduce_sum(prob * w, axis=1)

        prob = _aggregate(prob, n_splits)
        mu = _aggregate(mu, n_splits)
        unexplained = _aggregate(_unexplained(var, explained_var, supported),
                                 n_splits)
        var = _aggregate(var, n_splits)
        explained_var = _aggregate(explained_var, n_splits)

        entropy = (- prob * _tf.math.log(prob)
                   - (1 - prob) * _tf.math.log(1 - prob)) / _np.log(2)
        uncertainty = _tf.sqrt(_tf.squeeze(unexplained) * entropy)

        prob_sims = distribution.cdf(sims)
        prob_sims = _aggregate(prob_sims, n_splits)

        lik_var = prob * (1 - prob)
        weights = _tf.squeeze(explained_var) / (lik_var + 1e-6)
        # weights = weights ** 2

        out = {"mean": _tf.squeeze(mu),
               "variance": _tf.squeeze(var),
               "simulations": prob_sims[:, 0, :],
               "probability": prob,
               "entropy": entropy,
               "uncertainty": uncertainty,
               "weights": _tf.squeeze(weights)}

        return out

    @classmethod
    def one_class(cls, sharpness=1):
        lik = cls(shift=-3, sharpness=sharpness)
        lik.parameters["shift"].fix()
        return lik


class BernoulliMaximumMargin(_Likelihood):
    """
    A two-class likelihood with a margin, after a support vector machine's.

    A logistic of the latent value whose slope doubles inside the margin,
    between minus one and plus one, so samples are pushed out of it: past
    plus one for one class and below minus one for the other, where a
    sample on its own side costs little. `c_rate`, trained, sets the slope.
    """
    def __init__(self):
        super().__init__(1)
        self._add_parameter("c_rate", _gpr.PositiveParameter(1, 1e-3, 1e3))

    def log_lik(self, mu, var, y, has_value, *args, **kwargs):
        y = 2 * y - 1
        c_rate = self.parameters["c_rate"].get_value()

        vals = _tf.expand_dims(_ROOTS_64, axis=0)
        vals = _tf.sqrt(2 * var) * vals + mu  # [n_data, n_vals]
        w = _tf.expand_dims(_WEIGHTS_64, axis=0)

        log_density = _tf.where(
            _tf.less(_tf.math.abs(vals), 1.0),
            - _tf.math.log(1 + _tf.exp(-2 * c_rate * y * vals)),
            - _tf.math.log(1 + _tf.exp(- c_rate * y * (vals + _tf.sign(vals))))
        )
        log_density = _tf.reduce_sum(log_density * w, axis=1, keepdims=True)

        lik = _tf.reduce_sum(log_density * has_value)

        return lik

    def predict(self, mu, var, sims, explained_var, n_splits=None, *args,
                supported=False, **kwargs):
        vals = _tf.expand_dims(_ROOTS_64, axis=0)
        vals = _tf.sqrt(2 * var) * vals + mu  # [n_data, n_vals]
        w = _tf.expand_dims(_WEIGHTS_64, axis=0)

        prob = self.cdf(vals)
        prob = _tf.reduce_sum(prob * w, axis=1)

        prob = _aggregate(prob, n_splits)
        mu = _aggregate(mu, n_splits)
        unexplained = _aggregate(_unexplained(var, explained_var, supported),
                                 n_splits)
        var = _aggregate(var, n_splits)
        explained_var = _aggregate(explained_var, n_splits)

        entropy = (- prob * _tf.math.log(prob)
                   - (1 - prob) * _tf.math.log(1 - prob)) / _np.log(2)
        uncertainty = _tf.sqrt(_tf.squeeze(unexplained) * entropy)

        prob_sims = self.cdf(sims)
        prob_sims = _aggregate(prob_sims, n_splits)

        lik_var = prob * (1 - prob)
        weights = _tf.squeeze(explained_var) / (lik_var + 1e-6)
        # weights = weights ** 2

        out = {"mean": _tf.squeeze(mu),
               "variance": _tf.squeeze(var),
               "simulations": prob_sims[:, 0, :],
               "probability": prob,
               "entropy": entropy,
               "uncertainty": uncertainty,
               "weights": _tf.squeeze(weights)}

        return out

    def cdf(self, x):
        c_rate = self.parameters["c_rate"].get_value()
        prob = _tf.where(
            _tf.less(_tf.math.abs(x), 1.0),
            1 / (1 + _tf.exp(-2 * c_rate * x)),
            1 / (1 + _tf.exp(- c_rate * (x + _tf.sign(x))))
        )
        return prob


def _unexplained(var, explained_var, supported):
    """The share of each latent's prior variance the data leave unexplained,
    which a categorical's `uncertainty` weighs its entropy by.

    A latent GP's prior variance is one at a point, so there the share is
    `var` itself -- under an uncertain input `var + explained_var` is one
    plus the spread of the mean over the input, which is uncertainty and
    stays in. At a support point the prior is the variance of its
    sub-block's mean (`docs/support.md`, D6), below one and the lower the
    larger the block, and the network splits it exactly into `var` and
    `explained_var`, so the share is their ratio: without it a coarse block
    in unsampled ground read less uncertain than a fine one.
    """
    if not supported:
        return var
    return var / _tf.maximum(var + explained_var, 1e-300)


def _label_rows(y):
    """(first, second, contact) for a row of indicators `y`, `(n, k)`: the
    category a row holds, the other side of a contact (the first category
    again where the row is no contact) and whether it is one -- exactly two
    categories at a half each. A row holding several categories in other
    shares is neither, and is scored by its shares."""
    first = _tf.argmax(y, axis=1)
    held = _tf.reduce_sum(_tf.cast(y > 0.0, y.dtype), axis=1)
    contact = (held == 2.0) & (_tf.abs(_tf.reduce_max(y, axis=1) - 0.5)
                               < 1e-9)
    size = _tf.shape(y)[1]
    others = _tf.where(_tf.equal(_tf.range(size, dtype=_tf.int64)[None, :],
                                 first[:, None]),
                       _tf.constant(-1.0, y.dtype), y)
    second = _tf.where(contact, _tf.argmax(others, axis=1), first)
    return first, second, contact


def _pick(values, index):
    """`(n,)`: each row's entry of `values`, `(n, k)`, at its own index."""
    return _tf.gather(values, index, axis=1, batch_dims=1)


class _CategoricalLikelihood(_Likelihood):
    """What every categorical likelihood shares.

    Training scores the observed category's probability under the rule the
    realizations are read by (`_category_log_probabilities`), the same
    probability `predict` reports. A contact -- a row holding half of each
    of two categories -- is scored as the probability that the location
    lies within latent distance `tol` of both categories' regions
    (`_contact_log_probabilities`), and a row holding several categories in
    other shares by its shares, `sum_k y_k log p_k`. On a support each of
    these is read off the support points' probabilities, weighted, as a
    category's share of the support is.
    """

    def __init__(self, size):
        super().__init__(size)

    def _shifted(self, latent):
        """`latent` moved by a trained bias, where the likelihood has one."""
        return latent

    def _fields(self, mu, sims):
        """Each category's field in every realization, `(rows, categories,
        n_sim)`, from the latent draws `sims` as the model gives them: what
        `simulations` stores, positive where the realization puts the
        category and zero along its contacts (`_category_draws`, by the
        likelihood's own rule). `mu` is the latent mean the draws are about,
        which a likelihood reading its latent on another scale needs."""
        return self._category_draws(self._shifted(sims))

    def _expectation_nodes(self):
        """The fixed standard normal points the expectation of the fields is
        taken over, every latent at once: drawn once, so `mean` does not
        move with the realizations a prediction asks for."""
        if getattr(self, "_mean_nodes", None) is None:
            self._mean_nodes = _scipy_ndtri(_np.clip(
                _rnd.sobol_engine(self.size, 3000).random(64),
                1e-12, 1 - 1e-12))
        return self._mean_nodes

    def _category_mean(self, mu, var):
        """(n, categories): the expectation of each category's field under
        the latent moments, read off `_expectation_nodes` -- the mean of
        what `simulations` holds, read off the moments rather than the
        realizations."""
        nodes = _tf.constant(self._expectation_nodes().T, mu.dtype)
        f = mu[:, :, None] + _tf.sqrt(var + 1e-12)[:, :, None] \
            * nodes[None, :, :]
        return _tf.reduce_mean(self._fields(mu, f), axis=2)

    def _category_log_probabilities(self, mu, var):
        """(n, categories): each category's log-probability under the
        rule the realizations are read by."""
        raise NotImplementedError

    def _contact_log_probabilities(self, mu, var, a, b):
        """(n,): the log-probability of lying within latent distance `tol`
        of both the region of category `a` and that of `b`, each row's own
        pair."""
        raise NotImplementedError

    def _label_log_lik(self, mu, var, y, has_value, support=None):
        mu = self._shifted(mu)
        first, second, contact = _label_rows(y)
        if support is not None:
            # a contact is a place: a row of half of each of two categories
            # on a support with extent -- a composite split at its middle --
            # is read by its shares (0.12.4)
            w = support.weights
            used = _tf.cast(w > 0.0, w.dtype)[:, :, None]
            centre = _tf.reduce_sum(support.offsets * w[:, :, None], axis=1,
                                    keepdims=True)
            spread = _tf.reduce_max(
                _tf.reduce_sum(_tf.abs(support.offsets - centre) * used,
                               axis=2) + support.extents * used[:, :, 0],
                axis=1)
            contact = contact & (spread <= 0.0)
        log_prob = self._category_log_probabilities(mu, var)
        if support is None:
            band = self._contact_log_probabilities(mu, var, first, second)
        else:
            # the moments are at every support point, support-major: a
            # row's probabilities are its points' weighted mean
            w = support.weights
            n, m = _tf.shape(w)[0], _tf.shape(w)[1]
            log_w = _tf.math.log(w)
            band = self._contact_log_probabilities(
                mu, var, _tf.repeat(first, m), _tf.repeat(second, m))
            band = _tf.reduce_logsumexp(_tf.reshape(band, [n, m]) + log_w,
                                        axis=1)
            log_prob = _tf.reduce_logsumexp(
                _tf.reshape(log_prob, [n, m, -1]) + log_w[:, :, None],
                axis=1)
        shares = _tf.reduce_sum(
            y * _tf.where(y > 0.0, log_prob, _tf.zeros_like(log_prob)),
            axis=1)
        row = _tf.where(contact, band, shares)
        has_value = _tf.reduce_mean(has_value, axis=1)
        return _tf.reduce_sum(row * has_value) * self.sharpness

    @staticmethod
    def entropy_and_indicators(probabilities, var, explained_var):
        n_cat = _tf.shape(probabilities)[1]
        log_n = _tf.math.log(_tf.cast(n_cat, _tf.float64))

        entropy = - _tf.reduce_sum(
            probabilities * _tf.math.log(probabilities + 1e-6), axis=1) / log_n
        entropy = _tf.maximum(entropy, 0.0)
        avg_var = _tf.reduce_sum(var * probabilities, axis=1)
        uncertainty = _tf.sqrt(avg_var * entropy)
        indicators = _tf.math.log(probabilities + 1e-6)

        # A category's rival is the best of the others, which is the runner-up
        # for whoever wins and the winner for everybody else -- two row maxima,
        # the second taken with the winners dropped, rather than one full-size
        # scatter per category. The tie is what the count is for: two
        # categories sharing the maximum are each other's rival, so both come
        # out at zero and the contact stays the zero level set.
        best = _tf.reduce_max(indicators, axis=1, keepdims=True)
        winner = indicators >= best
        runner_up = _tf.reduce_max(
            _tf.where(winner, indicators.dtype.min, indicators),
            axis=1, keepdims=True)
        shared = _tf.reduce_sum(_tf.cast(winner, _tf.float64), axis=1,
                                keepdims=True) > 1.0
        ind_skew = indicators - _tf.where(
            winner, _tf.where(shared, best, runner_up), best)

        lik_var = probabilities * (1 - probabilities)
        lik_var = _tf.reduce_sum(lik_var, axis=1)
        weights = _tf.reduce_sum(explained_var, axis=1) / (lik_var + 1e-6)

        return entropy, uncertainty, ind_skew, weights

    def _category_draws(self, sims):
        """Each category's field in every realization, `(rows, n_cat,
        n_sim)`: positive where the realization puts the category, zero
        along its contacts -- here its draw against the best of the others,
        the rule a realization picks its category by (`contour_rule`
        "largest"). What a block's coherence is read from."""
        best = _tf.reduce_max(sims, axis=1, keepdims=True)
        winner = sims >= best
        runner_up = _tf.reduce_max(
            _tf.where(winner, sims.dtype.min, sims), axis=1, keepdims=True)
        shared = _tf.reduce_sum(_tf.cast(winner, sims.dtype), axis=1,
                                keepdims=True) > 1.0
        return sims - _tf.where(winner, _tf.where(shared, best, runner_up),
                                best)

    def _resolve(self, prob, var, explained_var, n_splits, draws=None):
        """The indicator picture, read from the sub-blocks and then averaged.

        Taken before the sub-blocks are aggregated, so a block holding a
        contact is described by the sub-blocks falling either side of it
        rather than by the mixed probability their average comes to. The two
        are not the same and the second is the less useful: averaged first, a
        block half granite and half schist looks like a place where the model
        cannot decide, instead of one where it decides differently in
        different corners.

        `ind_skew` is a category's log-odds against its best rival, so it is
        positive where that category wins and zero exactly where two are tied.
        The contact is its zero level set, which is what makes a block cut by
        it the same question a grade asks of a cut-off (`divided`).

        Each category's **proportion** of a location is read off the
        realizations' fields (`draws`, `(rows, categories, n_sim)`): 1 where a
        realization puts the category and 0 where not at a point, the share
        of the support's points on a support -- the same draws the fields
        are, so neighbouring blocks share their correlation. Its mean over
        the realizations is `probability`'s, and the `dispersion` is the
        spread of the categories inside the support, `p (1 - p)` averaged
        over the realizations -- missing at a point, as a grade's is.
        """
        entropy, uncertainty, ind_skew, weights = self.entropy_and_indicators(
            prob, var, explained_var)

        # there is no realization axis here -- the probabilities are already
        # expectations -- so the dummy one makes `_divided` ask whether this
        # block's sub-blocks disagree about who holds it
        skew = ind_skew[:, :, None]
        divided = _divided(skew, [0.0], n_splits=n_splits,
                           realizations=draws)[:, :, 0]

        held = _tf.one_hot(_tf.argmax(draws, axis=1), _tf.shape(draws)[1],
                           axis=1, dtype=prob.dtype)
        return {"entropy": _aggregate(entropy, n_splits),
                "uncertainty": _aggregate(uncertainty, n_splits),
                "indicators": _aggregate(ind_skew, n_splits),
                "weights": _aggregate(weights, n_splits),
                "divided": divided,
                "proportion": _aggregate(held, n_splits),
                "dispersion": _tf.reduce_mean(
                    _dispersion(held, n_splits=n_splits), axis=2)}


# the piecewise Gauss-Legendre rule the largest-draw probabilities are
# integrated by: intervals between every category's mean plus these many
# standard deviations, eight nodes in each. One set of nodes serves every
# category of a row. Gauss-Hermite over a category's own draw misses the
# step another category's narrow CDF makes (errors past 0.01 measured at 64
# nodes); this rule stayed within 4e-9 of adaptive integration on 300
# random rows of two to six categories, spreads down to 0.02 (2026-12-20)
_LARGEST_BREAKS = (-6.0, -2.0, 0.0, 2.0, 6.0)
_LARGEST_NODES, _LARGEST_WEIGHTS = _np.polynomial.legendre.leggauss(8)


class CategoricalGaussianIndicator(_CategoricalLikelihood):
    """
    Gaussian likelihood for indicator variables.

    Assumes mutually exclusive categories (i.e. no geological rules),
    leading to maximum entropy far from the data points -- or, with a
    trained bias per category, to the proportions the bias settles on.
    Is capable of dealing with boundary data.

    A category holds a location where its latent draw is the largest, the
    latents taken independent. The reported probabilities are this rule's,
    so they are the shares of the realizations each category holds.
    Training scores the observed category's probability, and a contact as
    the probability that the two categories' draws are the two largest and
    within `sqrt(2) * tol` of each other -- the location within latent
    distance `tol` of both regions (`scoring="label"`); `scoring="columns"`
    scores each category's indicator on its own, and reads no support.

    A row may stand for a support -- an interval, a block -- and then
    scores the log of its support points' probabilities averaged by their
    weights; a contact is read as one only where its row is a point. A
    prediction stores each category's field in every realization
    (`simulations`: positive where the realization puts the category, zero
    along its contacts), its share of each location in every realization
    (`proportion`, whose mean is `probability`) and the spread of the
    categories inside a block (`dispersion`).
    """

    # a save made before label scoring scored each column on its own
    _CHANGED_DEFAULTS = {"scoring": "columns"}

    def __init__(self, n_components: int, tol: float = 1e-3,
                 sharpness: int = 1, bias: bool = False,
                 scoring: str = "label"):
        """
        Initializer for CategoricalGaussianIndicator.

        Parameters
        ----------
        n_components : int
            The number of categories.
        tol : double
            Normal score tolerance for boundary data.
        sharpness : int
            Data augmentation. The weight of the data is multiplied by this
            factor. Results in sharper transitions between categories.
        bias : bool
            Whether each category's latent value is shifted by a trained
            constant, so that where the latent values return to zero, away
            from the data, the categories take the proportions the bias
            gives them rather than equal ones.
        scoring : {"label", "columns"}
            What training scores: the observed category's probability
            under the likelihood's rule, a contact read as a band of half
            width `tol` about the two categories' boundary; or each
            category's indicator on its own.

        Raises
        ------
        ValueError
            Where `scoring` is neither.
        """
        if scoring not in ("label", "columns"):
            raise ValueError(f"scoring is 'label' or 'columns', got "
                             f"{scoring!r}")
        super().__init__(n_components)
        self.scoring = scoring
        # a support's points have no labels of their own: only a score that
        # is a probability can be averaged over them
        self._TAKES_SUPPORT = self._SUPPORT_MOMENTS = scoring == "label"
        self.tol = _tf.constant(tol, _tf.float64)
        self.sharpness = _tf.constant(sharpness, _tf.float64)
        if bias:
            # optional, never a default: a save stores its parameters by
            # position, and one more on every indicator would refuse every
            # model saved before it
            self._add_parameter("bias", _gpr.RealParameter(
                _np.zeros(n_components), _np.full(n_components, -10.0),
                _np.full(n_components, 10.0)))

    def _shifted(self, latent):
        """`latent`, `(n, size)` or `(n, size, n_sim)`, moved by the bias
        where there is one."""
        if "bias" not in self.parameters:
            return latent
        bias = self.parameters["bias"].get_value()[None, :]
        if len(latent.shape) == 3:
            bias = bias[:, :, None]
        return latent + bias

    def log_lik(self, mu, var, y, has_value, samples=None, *args,
                support=None, **kwargs):
        if self.scoring == "columns":
            return self._columns_log_lik(mu, var, y, has_value)
        return self._label_log_lik(mu, var, y, has_value, support)

    def _largest_terms(self, mu, var):
        """The quadrature behind the largest-draw rule: the nodes' log
        weights `(n, q)` and every category's log CDF and log density at
        them, `(n, categories, q)`."""
        sd = _tf.sqrt(var + 1e-6)
        n = _tf.shape(mu)[0]
        breaks = _tf.constant(_LARGEST_BREAKS, mu.dtype)
        b = _tf.sort(_tf.reshape(
            mu[:, :, None] + sd[:, :, None] * breaks[None, None, :],
            [n, -1]), axis=1)
        half = 0.5 * (b[:, 1:] - b[:, :-1])
        middle = 0.5 * (b[:, 1:] + b[:, :-1])
        t = middle[:, :, None] + half[:, :, None] \
            * _tf.constant(_LARGEST_NODES, mu.dtype)[None, None, :]
        # two categories at one mean and spread make an empty interval
        log_w = _tf.math.log(_tf.maximum(half, 1e-300))[:, :, None] \
            + _tf.constant(_np.log(_LARGEST_WEIGHTS), mu.dtype)[None, None, :]
        t, log_w = _tf.reshape(t, [n, -1]), _tf.reshape(log_w, [n, -1])
        z = (t[:, None, :] - mu[:, :, None]) / sd[:, :, None]
        normal = _tfd.Normal(_tf.constant(0.0, mu.dtype),
                             _tf.constant(1.0, mu.dtype))
        log_pdf = normal.log_prob(z) - _tf.math.log(sd)[:, :, None]
        return log_w, normal.log_cdf(z), log_pdf

    def _category_log_probabilities(self, mu, var):
        """log P(category k holds the largest draw) = log of the integral
        of phi_k(t) prod_{j != k} Phi_j(t), by the piecewise rule."""
        log_w, log_cdf, log_pdf = self._largest_terms(mu, var)
        every = _tf.reduce_sum(log_cdf, axis=1, keepdims=True)
        return _tf.reduce_logsumexp(
            log_w[:, None, :] + every + log_pdf - log_cdf, axis=2)

    def _contact_log_probabilities(self, mu, var, a, b):
        """The two draws the two largest and within `sqrt(2) * tol` of each
        other: 2 sqrt(2) tol times the integral of phi_a(t) phi_b(t)
        prod_{j != a, b} Phi_j(t), to first order in `tol`."""
        log_w, log_cdf, log_pdf = self._largest_terms(mu, var)
        every = _tf.reduce_sum(log_cdf, axis=1)
        own = log_pdf - log_cdf

        def at(k):
            return _tf.gather(own, k, axis=1, batch_dims=1)

        return _tf.math.log(2.0 * _np.sqrt(2.0) * self.tol) \
            + _tf.reduce_logsumexp(log_w + every + at(a) + at(b), axis=1)

    def _columns_log_lik(self, mu, var, y, has_value):
        y = 2 * y - 1
        mu = self._shifted(mu)

        # if self._use_monte_carlo:
        #     # pos = _tf.where(
        #     #     _tf.greater(samples, self.tol),
        #     #     _tf.ones_like(samples),
        #     #     _tf.zeros_like(samples)
        #     # )
        #     # neg = _tf.where(
        #     #     _tf.less(samples, - self.tol),
        #     #     _tf.ones_like(samples),
        #     #     _tf.zeros_like(samples)
        #     # )
        #     #
        #     # prob_pos = _tf.reduce_mean(pos, axis=-1)
        #     # prob_neg = _tf.reduce_mean(neg, axis=-1)
        #     # prob_zero = 1 - prob_neg - prob_pos
        #     #
        #     # prob_pos = _tf.math.log(prob_pos + 1e-6)
        #     # prob_neg = _tf.math.log(prob_neg + 1e-6)
        #     # prob_zero = _tf.math.log(prob_zero + 1e-6)
        #
        #     dist = _tfd.Normal(samples, 1.0)  #self.tol)
        #     prob_neg = dist.log_cdf(- self.tol)
        #     prob_zero = _tf.math.log(
        #         dist.cdf(self.tol) - dist.cdf(- self.tol) + 1e-6)
        #     prob_pos = dist.log_survival_function(self.tol)
        #
        #     # prob_neg = _tf.reduce_mean(prob_neg, axis=-1)
        #     # prob_pos = _tf.reduce_mean(prob_pos, axis=-1)
        #     # prob_zero = _tf.reduce_mean(prob_zero, axis=-1)
        #
        #     n_sim = _tf.shape(samples)[2]
        #     y = _tf.tile(y[:, :, None], [1, 1, n_sim])
        #
        #     log_density = _tf.where(
        #         _tf.less(y, - self.tol),
        #         prob_neg,
        #         _tf.where(_tf.greater(y, self.tol),
        #                   prob_pos,
        #                   prob_zero)
        #     )
        #     log_density = _tf.reduce_mean(log_density, axis=2)

        # else:
        dist = _tfd.Normal(mu, _tf.sqrt(var + 1e-6))
        prob_neg = dist.log_cdf(- self.tol)
        prob_zero = _tf.math.log(
            dist.cdf(self.tol) - dist.cdf(- self.tol) + 1e-6)
        prob_pos = dist.log_survival_function(self.tol)

        log_density = _tf.where(
            _tf.less(y, - self.tol),
            prob_neg,
            _tf.where(_tf.greater(y, self.tol),
                      prob_pos,
                      prob_zero)
        )

        # log_density_2 = _tf.math.log(- _tf.math.expm1(log_density))
        # log_density = log_density - log_density_2 * 1e-4

        log_density = _tf.reduce_sum(log_density, axis=1, keepdims=True)

        has_value = _tf.reduce_mean(has_value, axis=1, keepdims=True)
        log_density = _tf.reduce_sum(log_density * has_value)

        return log_density * self.sharpness

    def predict(self, mu, var, sims, explained_var, n_splits=None, *args,
                supported=False, **kwargs):
        # the realizations are stored as category fields since 0.12.4, a
        # block's the mean of its points' fields (plan 2026-12-19, step 15)
        draws = self._fields(mu, sims)
        mean = self._category_mean(mu, var)
        mu = self._shifted(mu)

        # the probabilities of the rule the realizations are read by, which
        # training scores too; normalized against the quadrature's rounding
        prob = _tf.exp(self._category_log_probabilities(mu, var))
        prob = prob / _tf.reduce_sum(prob, axis=1, keepdims=True)

        indicators = self._resolve(
            prob, _unexplained(var, explained_var, supported), explained_var,
            n_splits, draws)

        output = {"mean": _aggregate(mean, n_splits),
                  "variance": _aggregate(var, n_splits),
                  "probability": _aggregate(prob, n_splits),
                  "simulations": _aggregate(draws, n_splits)}
        output.update(indicators)
        return output


class HierarchicalGaussianIndicator(CategoricalGaussianIndicator):
    """
    Gaussian likelihood for indicator variables with geological rules.

    Assumes a priority order among categories, so that a point at which a higher priority category is positive will
    automatically be negative for the lower priority ones. This allows the modelling of intrusions by giving a high
    priority to the intruding rock, and depositions by giving a low priority to the deposited layer, making it
    conform to the geometry of the rocks below it.

    The priority is defined by the order of the labels in the data object, from lowest to highest. A category holds
    a location where its own draw is positive and every later category's negative; the first category holds the
    ground where every later draw is negative, whatever its own draw. The reported probabilities are this rule's,
    the latents taken independent, so they add up to one and are the shares of the realizations each category
    holds. Training scores the observed category's probability, and a contact as the probability that the later
    category's draw lies within `tol` of zero with the rule giving the ground to the two categories either side
    (`scoring="label"`); `scoring="columns"` scores each category's indicator on its own, and reads no support.

    A row may stand for a support -- an interval, a block -- and then scores the log of its support points'
    probabilities averaged by their weights; a contact is read as one only where its row is a point. A prediction
    stores each category's field in every realization (`simulations`: positive where the realization puts the
    category, zero along its contacts), its share of each location in every realization (`proportion`, whose mean is
    `probability`) and the spread of the categories inside a block (`dispersion`).

    `CategoryMapIndicator(contacts.priority_map(labels))` is the same rule through one latent fewer: with its
    thresholds at zero it gives every category the ground this likelihood gives it. On the Thalanga East section a
    chain of that kind, built from the complete contact graph, scored above this likelihood with `bias=True`
    (`docs/category-maps.md`, "Stage 5: Thalanga East"; one start, one fold assignment).
    """

    def _signs(self, mu, var):
        sd = _tf.sqrt(var + 1e-6)
        normal = _tfd.Normal(_tf.constant(0.0, mu.dtype),
                             _tf.constant(1.0, mu.dtype))
        return normal.log_cdf(-mu / sd), normal.log_cdf(mu / sd), sd

    def _category_log_probabilities(self, mu, var):
        """A category but the first: log P(z_k > 0) + sum_{j > k} log
        P(z_j < 0); the first: sum_{j > 0} log P(z_j < 0). They add up to
        one."""
        log_neg, log_pos, _ = self._signs(mu, var)
        later = _tf.math.cumsum(log_neg, axis=1, exclusive=True,
                                reverse=True)
        return _tf.concat([later[:, :1], log_pos[:, 1:] + later[:, 1:]],
                          axis=1)

    def _contact_log_probabilities(self, mu, var, a, b):
        """The later category's draw within `tol` of zero, every draw after
        it and between the two negative, and the earlier one's positive
        unless it is the first."""
        log_neg, log_pos, sd = self._signs(mu, var)
        late, early = _tf.maximum(a, b), _tf.minimum(a, b)
        index = _tf.range(_tf.shape(mu)[1], dtype=late.dtype)[None, :]
        negative = (index > late[:, None]) | (
            (index > early[:, None]) & (index < late[:, None]))
        near = _log_interval(_pick(mu, late), _pick(sd, late), -self.tol,
                             self.tol)
        own = _tf.where(early > 0, _pick(log_pos, early),
                        _tf.zeros_like(near))
        return near + own + _tf.reduce_sum(
            _tf.where(negative, log_neg, _tf.zeros_like(log_neg)), axis=1)

    def _columns_log_lik(self, mu, var, y, has_value):
        y = 2 * y - 1
        mu = self._shifted(mu)

        n_data = _tf.shape(mu)[0]

        # sequential logic
        # ones = _tf.ones_like(y[:, 0])
        # zeros = _tf.zeros_like(y[:, 0])
        # keep_vals = [_tf.where(_tf.greater(y[:, 0], 0.0), ones, zeros)]
        # contacts = _tf.where(_tf.equal(y[:, 0], 0.0), ones, zeros)
        # for i in range(1, self.size):
        #     # positives for class i
        #     k = _tf.where(_tf.greater(y[:, i], 0.0), ones, zeros)
        #
        #     # negatives up to class i-1
        #     k = _tf.where(_tf.logical_or(
        #         _tf.equal(k, 1.0), _tf.equal(keep_vals[i - 1], 1.0)),
        #         ones, zeros
        #     )
        #
        #     # contacts up to class i-1
        #     contacts = _tf.where(
        #         _tf.logical_or(
        #             _tf.equal(contacts, 1.0),
        #             _tf.equal(y[:, i], 0.0)
        #         ),
        #         ones, zeros
        #     )
        #     k = _tf.where(_tf.logical_or(
        #         _tf.equal(k, 1.0), _tf.equal(contacts, 1.0)),
        #         ones, zeros
        #     )
        #     keep_vals.append(k)
        # keep_vals = _tf.stack(keep_vals, axis=1)

        # mu = _tf.concat([
        #     _tf.ones([n_data, 1], _tf.float64),
        #     mu
        # ], axis=1)
        # var = _tf.concat([
        #     _tf.ones([n_data, 1], _tf.float64) * 1e-6,
        #     var
        # ], axis=1)

        # dist = _tfd.Normal(mu, _tf.sqrt(var + 1e-6))
        # prob_pos = dist.survival_function(self.tol)

        # # interference over previous classes
        # mu_int = [mu[:, 0, None]]
        # var_int = [var[:, 0, None]]
        # for i in range(1, self.size):
        #     dist_int = _tfd.Normal(
        #         _tf.concat(mu_int, axis=1),
        #         _tf.sqrt(_tf.concat(var_int, axis=1) + 1e-6))
        #     prob_pos_int = dist_int.survival_function(self.tol)
        #     for j in range(i):
        #         w = 1.0 - 2*prob_pos[:, i, None]*prob_pos_int[:, j, None]
        #         mu_int[j] = mu_int[j] * w
        #         var_int[j] = var_int[j] * w**2
        #     mu_int.append(mu[:, i, None])
        #     var_int.append(var[:, i, None])
        # mu_int = _tf.concat(mu_int, axis=1)
        # var_int = _tf.concat(var_int, axis=1)
        #
        # dist = _tfd.Normal(mu_int, _tf.sqrt(var_int + 1e-6))
        # prob_neg = dist.log_cdf(- self.tol)
        # prob_zero = _tf.math.log(
        #     dist.cdf(self.tol) - dist.cdf(- self.tol) + 1e-6)
        # prob_pos = dist.log_survival_function(self.tol)

        dist = _tfd.Normal(mu, _tf.sqrt(var + 1e-6))
        prob_neg = dist.cdf(- self.tol)
        prob_pos = dist.survival_function(self.tol)

        prob_neg = _tf.unstack(prob_neg, axis=1)
        prob_pos = _tf.unstack(prob_pos, axis=1)
        for i in range(1, self.size):
            for j in range(i):
                prob_neg[j] = prob_neg[j] * prob_neg[i] + prob_pos[i]
                prob_pos[j] = prob_pos[j] * prob_neg[i]
        prob_neg = _tf.stack(prob_neg, axis=1)
        prob_pos = _tf.stack(prob_pos, axis=1)

        prob_zero = _tf.math.log(1 - prob_pos - prob_neg + 1e-6)
        prob_neg = _tf.math.log(prob_neg + 1e-6)
        prob_pos = _tf.math.log(prob_pos + 1e-6)

        log_density = _tf.where(
            _tf.less(y, - self.tol),
            prob_neg,
            _tf.where(_tf.greater(y, self.tol),
                      prob_pos,
                      prob_zero)
        )

        log_density = _tf.reduce_sum(log_density, axis=1, keepdims=True)

        has_value = _tf.reduce_mean(has_value, axis=1, keepdims=True)
        log_density = _tf.reduce_sum(log_density * has_value)

        return log_density * self.sharpness

    def _category_draws(self, sims):
        """As the base class's, by this likelihood's rule (`contour_rule`
        "priority"): a later category overrides an earlier one wherever its
        draw is positive, so a category holds the ground where its own draw
        is positive and every later one's negative, and the first category
        holds the ground where every later draw is negative, whatever its
        own."""
        draws = _tf.unstack(sims, axis=1)
        fields = [None] * len(draws)
        later = _tf.fill(_tf.shape(draws[0]), _tf.constant(_np.inf, sims.dtype))
        for k in range(len(draws) - 1, 0, -1):
            fields[k] = _tf.minimum(draws[k], later)
            later = _tf.minimum(later, -draws[k])
        fields[0] = later if len(draws) > 1 else draws[0]
        return _tf.stack(fields, axis=1)

    def predict(self, mu, var, sims, explained_var, n_splits=None, *args,
                supported=False, **kwargs):
        # the realizations are stored as category fields since 0.12.4, a
        # block's the mean of its points' fields (plan 2026-12-19, step 15)
        draws = self._fields(mu, sims)
        mean = self._category_mean(mu, var)
        mu = self._shifted(mu)

        # the probabilities of the rule the realizations are read by, which
        # training scores too, and which add up to one exactly
        prob = _tf.exp(self._category_log_probabilities(mu, var))

        indicators = self._resolve(
            prob, _unexplained(var, explained_var, supported), explained_var,
            n_splits, draws)

        output = {"mean": _aggregate(mean, n_splits),
                  "variance": _aggregate(var, n_splits),
                  "probability": _aggregate(prob, n_splits),
                  "simulations": _aggregate(draws, n_splits)}
        output.update(indicators)
        return output


class OrderedGaussianIndicator(_CategoricalLikelihood):
    """
    Gaussian likelihood for indicator variables of conformable layers.

    By assuming conformable layers, it is possible to model multiple categories with a single latent variable. The
    thresholds that define the contacts are determined during training. It is useful to add a linear trend to the
    network's output.

    The latent is read on its own scale: shifted by `(L - 1) / 2` and its spread widened `L` times for `L` levels,
    and the realizations are drawn at that spread, so the reported probabilities are the shares of the realizations
    each layer holds. Training scores the observed layer's probability, and a contact as the probability that the
    latent lies within `tol` of the threshold between the two layers, as every categorical likelihood does.

    A row may stand for a support -- an interval, a block -- and then
    scores the log of its support points' probabilities averaged by their
    weights; a contact is read as one only where its row is a point. A
    prediction stores each layer's field in every realization
    (`simulations`: positive where the realization puts the layer, zero
    along its contacts), its share of each location in every realization
    (`proportion`, whose mean is `probability`) and the spread of the
    layers inside a block (`dispersion`).
    """

    # one default `tol` for the family since 0.12.4
    _CHANGED_DEFAULTS = {"tol": 1e-6}

    # a row's score is a probability at each point, so a support reads it
    # as the weighted mean of its points' (plan 2026-12-19, step 14)
    _TAKES_SUPPORT = True
    _SUPPORT_MOMENTS = True

    def __init__(self, levels: int, tol: float = 1e-3,
                 sharpness: int = 1):
        """
        Initializer for OrderedGaussianIndicator.

        Parameters
        ----------
        levels : int
            Number of conformable surfaces, one less than the number of rock layers.
        tol : double
            Normal score tolerance for boundary data.
        sharpness : int
            Data augmentation. The weight of the data is multiplied by this
            factor. Results in sharper transitions between categories.
        """
        super().__init__(1)
        self.levels = levels
        self.tol = tol
        self.sharpness = sharpness

        if levels > 1:
            self._add_parameter(
                "thresholds",
                _gpr.CompositionalParameter(
                    _np.ones([levels - 1]) / (levels - 1))
            )

    def get_thresholds(self):
        thresholds = self.parameters["thresholds"].get_value()
        thresholds = _tf.concat([
            _tf.constant([0.0], _tf.float64),
            _tf.cumsum(thresholds) * (self.levels - 1)
        ], axis=0)
        return thresholds

    def _scaled(self, mu, var):
        """The latent as the layers read it: its mean shifted by
        `(L - 1) / 2` and its spread `L` times wider."""
        return mu + (self.levels - 1) / 2, \
            _tf.sqrt(var * self.levels ** 2 + 1e-6)

    def _bounds(self):
        return _tf.constant([0.0], _tf.float64) if self.levels == 1 \
            else self.get_thresholds()[:self.levels]

    def _category_log_probabilities(self, mu, var):
        """Each layer's log-probability: the latent between the thresholds
        either side of it."""
        m, sd = self._scaled(mu, var)
        m, sd = m[:, 0], sd[:, 0]
        bounds = self._bounds()
        columns = []
        for k in range(self.levels + 1):
            low = None if k == 0 else bounds[k - 1]
            high = None if k == self.levels else bounds[k]
            columns.append(_log_interval(m, sd, low, high))
        return _tf.stack(columns, axis=1)

    def _contact_log_probabilities(self, mu, var, a, b):
        """The latent within `tol` of the threshold between the two layers;
        two layers that do not meet share no threshold, and score half of
        each side's log-probability."""
        m, sd = self._scaled(mu, var)
        m, sd = m[:, 0], sd[:, 0]
        # a row that is no contact passes one layer twice, the last layer
        # past the thresholds; its band is not read
        t = _tf.gather(self._bounds(),
                       _tf.minimum(_tf.minimum(a, b), self.levels - 1))
        band = _log_interval(m, sd, t - self.tol, t + self.tol)
        log_prob = self._category_log_probabilities(mu, var)
        halves = 0.5 * (_pick(log_prob, a) + _pick(log_prob, b))
        return _tf.where(_tf.abs(a - b) == 1, band, halves)

    def log_lik(self, mu, var, y, has_value,
                samples=None, *args, support=None, **kwargs):
        # an implicit value is `k - 0.5` inside layer `k` and `i` on the
        # contact between layers `i` and `i + 1`: read as the rows every
        # categorical likelihood scores
        y = y[:, 0]
        contact = _tf.abs(y - _tf.round(y)) < 1e-9
        first = _tf.cast(_tf.round(_tf.where(contact, y, y + 0.5)),
                         _tf.int64)
        first = _tf.clip_by_value(first, 0, self.levels)
        second = _tf.clip_by_value(_tf.where(contact, first + 1, first),
                                   0, self.levels)
        rows = 0.5 * (_tf.one_hot(first, self.levels + 1, dtype=mu.dtype)
                      + _tf.one_hot(second, self.levels + 1, dtype=mu.dtype))
        has_value = _tf.tile(has_value, [1, self.levels + 1])
        return self._label_log_lik(mu, var, rows, has_value, support)

    def _fields(self, mu, sims):
        """The layers' fields, the realizations read on the scale the
        probabilities use."""
        return self._category_draws(
            mu[:, :, None] + (self.levels - 1) / 2
            + self.levels * (sims - mu[:, :, None]))

    def _category_draws(self, sims):
        """Each category's field in every realization: the one latent draw
        against the thresholds either side of the category's interval --
        positive inside it, zero on its two boundaries."""
        bounds = _tf.cast(self._bounds(), sims.dtype)
        infinite = _tf.constant([_np.inf], sims.dtype)
        lower = _tf.concat([-infinite, bounds], axis=0)[None, :, None]
        upper = _tf.concat([bounds, infinite], axis=0)[None, :, None]
        return _tf.minimum(sims - lower, upper - sims)

    def predict(self, mu, var, sims, explained_var, n_splits=None, *args,
                supported=False, **kwargs):
        # the realizations are stored as the layers' fields since 0.12.4,
        # drawn at the spread the probabilities read (plan 2026-12-19,
        # step 15)
        draws = self._fields(mu, sims)
        mean = self._category_mean(mu, var)
        prob = _tf.exp(self._category_log_probabilities(mu, var))
        prob = prob / _tf.reduce_sum(prob, axis=1, keepdims=True)

        indicators = self._resolve(
            prob, _unexplained(var, explained_var, supported), explained_var,
            n_splits, draws)

        # the one latent decides every layer, at the spread its
        # probabilities read
        variance = _tf.tile(var * self.levels ** 2, [1, self.levels + 1])
        output = {"mean": _aggregate(mean, n_splits),
                  "variance": _aggregate(variance, n_splits),
                  "probability": _aggregate(prob, n_splits),
                  "simulations": _aggregate(draws, n_splits)}
        output.update(indicators)
        return output


def _log_interval(mu, sd, low, high):
    """log P(low <= f < high) for f ~ N(mu, sd**2), without losing the
    tails; `low`/`high` None for minus/plus infinity. Of the two equal
    differences of Phi, the one taken on the side of the interval away
    from the mean keeps its precision."""
    normal = _tfd.Normal(_tf.constant(0.0, _tf.float64),
                         _tf.constant(1.0, _tf.float64))
    if low is None and high is None:
        return _tf.zeros_like(mu)
    if low is None:
        return normal.log_cdf((high - mu) / sd)
    if high is None:
        return normal.log_cdf((mu - low) / sd)

    def difference(first, second):
        # second <= first; the guard keeps the logarithm finite where the
        # two meet in rounding, the unused branch of the `where` included
        return _tfp.math.log_sub_exp(
            first, _tf.minimum(second, first - 1e-12 * (1.0 + _tf.abs(first))))

    below = difference(normal.log_cdf((high - mu) / sd),
                       normal.log_cdf((low - mu) / sd))
    above = difference(normal.log_cdf((mu - low) / sd),
                       normal.log_cdf((mu - high) / sd))
    return _tf.where(mu < 0.5 * (low + high), above, below)


def _repair_function(adjacency):
    """The repair of a simplex branch: a continuous map of the simplex onto
    the compositions whose parts all touch (the clique complex of the
    groups' chordal graph `adjacency`), as a function `(..., n) -> (...,
    n)`.

    At a clique separator, the heaviest of the components it leaves keeps
    the difference between its mass and the second heaviest's, the others
    drop to zero, and the separator takes what was removed in equal parts;
    then the same on the heaviest component with the separator. At a tie
    between the two heaviest both are already zero, which is what makes the
    switch continuous. The recursion is unrolled over the graph once: every
    branch is computed for every row and the heaviest component's kept by a
    mask, so the function has no data-dependent control flow.
    """
    import geoml.data.contacts as _contacts

    n = len(adjacency)

    def build(nodes):
        cut = _contacts.separator(adjacency, nodes)
        if cut is None:
            return lambda p: p
        separator, parts = cut
        masks = [_tf.constant(_np.isin(_np.arange(n), part).astype(float),
                              _tf.float64) for part in parts]
        on_separator = _tf.constant(
            _np.isin(_np.arange(n), separator).astype(float), _tf.float64)
        inner = [build(sorted(part + separator)) for part in parts]

        def step(p):
            mass = _tf.stack([_tf.reduce_sum(p * mask, -1) for mask in masks],
                             -1)
            best = _tf.reduce_max(mass, -1)
            winner = _tf.one_hot(_tf.argmax(mass, -1), len(parts),
                                 dtype=_tf.float64)
            second = _tf.reduce_max(
                _tf.where(winner > 0, _tf.constant(-1.0, _tf.float64), mass),
                -1)
            keep = best - second
            removed = _tf.reduce_sum(mass, -1) - keep
            ratio = _tf.math.divide_no_nan(keep, best)[..., None]
            scale = _tf.add_n([winner[..., i:i + 1] * mask
                               for i, mask in enumerate(masks)])
            q = p * (1.0 - on_separator) * scale * ratio                 + p * on_separator                 + on_separator * (removed / len(separator))[..., None]
            return _tf.add_n([winner[..., i:i + 1] * sub(q)
                              for i, sub in enumerate(inner)])
        return step

    return build(list(range(n)))


def _describe_branch(category_map, number):
    import geoml.data.contacts as _contacts

    return _contacts.describe_map(
        _contacts.map_branches(category_map)[number][0])


class _ShareAnchor:
    """The Dirichlet log-density of a simplex branch's group shares under
    N(0, I) latents, as the prior of the branch's offsets (a parameter
    prior joins the objective as a MAP term). Rebuilt by the likelihood's
    constructor, so a save never holds it."""

    def __init__(self, likelihood, branch):
        self.likelihood = likelihood
        self.branch = branch

    def log_prob(self, offsets):
        lik = self.likelihood
        shares = lik._far_shares(self.branch, offsets)
        target = lik.parameters[f"branch_{self.branch}_target"].get_value()
        return _tf.reduce_sum(lik.anchor_strength * target
                              * _tf.math.log(shares + 1e-12))


class CategoryMapIndicator(_CategoricalLikelihood):
    """
    Categories read off latent GPs through a category map.

    The category map divides latent space into one region per category, so
    the category a realization puts at a location is the region its latent
    values fall in. Built from a contact graph
    (`geoml.data.ContactGraph.category_map`), it lets two categories touch
    only where the graph allows: a realization cannot put two categories
    in contact unless their regions share a boundary.

    The map is nested category branches, each dividing a set of categories
    into groups by latents of its own:

    - a **threshold branch** cuts one latent into intervals, one per group,
      in order; its probabilities are exact, and its thresholds are set by
      `initialize` so that far from the data each group takes its share
      (see `shares`);
    - a **simplex branch** maps its latents linearly onto one score per
      group, projects them onto the simplex (sparsemax) and repairs the
      result onto the compositions its contacts allow, so that the hard
      rule cannot cross between groups that do not touch. Its probabilities
      relax the hard rule by a softmax of trained sharpness, averaged over
      fixed scrambled Sobol points; a Dirichlet prior holds the groups'
      shares of latent space to their targets (see `shares`).

    A category's probability is the product of its groups' probabilities
    along its path through the map, summed over its repetitions.

    The variable is a rock type, which may hold each class's share of each
    row as `DrillholeData.as_point_data(classes=...)` builds it, or a
    `MassFractionVariable` whose parts are the categories (the route
    `classes_as="mass_fraction"` keeps). A row of shares scores
    ``sum_k y_k log p_k``, and one class whole is a rock type's
    measurement. A contact -- half of each of
    two classes -- is scored as the probability that the location lies
    within latent distance `tol` of both categories' regions, as every
    categorical likelihood reads one: on a map of threshold branches,
    which every map the builder writes is, that probability is exact (over
    the pairs of the two categories' leaves that part at touching groups,
    the band about the threshold where they part times the probability of
    the paths); where two categories part at a simplex branch, or the map
    does not let them touch, the contact is scored as half of each side's
    log-probability, and the model warns of the second when it is built.
    On a support -- an interval, a block -- ``p_k`` is the category's
    probability averaged over the support's points, which is the expected
    share of the support in the category, and a contact is read as one
    only where its row is a point. A prediction into a rock type stores each
    category's field in every realization (`simulations`), its share of each
    location in every realization (`proportion`, whose mean is
    `probability`) and the spread of the categories inside a block
    (`dispersion`). The map's guarantee is about points: no realization
    puts in contact two categories the graph keeps apart, while a long
    support may hold categories that never touch.

    Parameters
    ----------
    category_map : dict
        The category map, as `ContactGraph.category_map` builds it or as
        written by hand (see `geoml.data.contacts`).
    sharpness : int
        Data augmentation: the weight of the data is multiplied by this.
    anchor_strength : float
        Pseudo-samples of the Dirichlet prior on each simplex branch's
        shares; 0 switches it off.
    n_draws : int
        Sobol points per location for a simplex branch's probabilities,
        and over all the latents for each category's predicted `mean`.
    n_far : int
        Sobol points for a simplex branch's shares of latent space.
    shares : {"equal", "data"}
        What each category takes far from the data: an equal share, one in
        N, or its declustered proportion in the training data.
    train_split : bool
        Whether a category held more than once shares its far share among
        its repetitions by trained weights (a softmax over its leaves),
        rather than equally. The category's total stays its share whatever
        the weights; repetitions under a simplex branch are always shared
        equally.
    tol : float or None
        The half width, in latent units, of the band a contact is read as.
        None reads every contact as half of each side's log-probability.

    Notes
    -----
    The likelihood reads `size` latent columns, the branches' latents in
    depth-first order (`latent_labels`). Give each its own GP: the ranges a
    category map's latents want differ widely. A map whose root is one
    threshold branch is `OrderedGaussianIndicator`'s model.

    See Also
    --------
    geoml.data.ContactGraph : which categories may touch, and the builder
        of category maps.

    Examples
    --------
    .. code-block:: python

        graph = geoml.data.ContactGraph.from_points(data, "rock",
                                                    hole="HOLEID")
        likelihood = geoml.likelihood.CategoryMapIndicator(
            graph.category_map())
    """

    _TAKES_SUPPORT = True
    _SUPPORT_MOMENTS = True

    # equal shares by default since 0.12.3; a save made before then set the
    # thresholds from the data's proportions
    # and a contact read as a band since 0.12.4
    _CHANGED_DEFAULTS = {"shares": "data", "train_split": False,
                         "tol": None}

    def __init__(self, category_map: dict, sharpness: int = 1,
                 anchor_strength: float = 1000.0, n_draws: int = 64,
                 n_far: int = 4096, shares: str = "equal",
                 train_split: bool = True, tol: "float | None" = 1e-3):
        import geoml.data.contacts as _contacts

        self.tol = None if tol is None else float(tol)

        if shares not in ("equal", "data"):
            raise ValueError(f"shares is 'equal' or 'data', got {shares!r}")
        self.shares = shares
        self.train_split = bool(train_split)

        _contacts.check_map(category_map)
        self.category_map = _copy.deepcopy(category_map)
        self.sharpness = sharpness
        self.anchor_strength = anchor_strength
        self._branches = []
        for number, (branch, start) in enumerate(
                _contacts.map_branches(self.category_map)):
            info = {"kind": branch["kind"], "start": start,
                    "n": len(branch["groups"])}
            if branch["kind"] == "simplex":
                info.update(self._simplex_constants(branch, number, n_draws,
                                                    n_far))
            self._branches.append(info)
        super().__init__(_contacts.map_latents(self.category_map))
        # the fixed standard normal points the mean of each category's field
        # is taken over, every latent at once: drawn once, so the mean does
        # not move with the realizations a prediction asks for
        self._mean_nodes = _scipy_ndtri(_np.clip(
            _rnd.sobol_engine(self.size, 3000).random(n_draws),
            1e-12, 1 - 1e-12))

        # every leaf: its label and its path, (branch, group) from the root,
        # the branches numbered in the order `map_branches` gives them
        self._leaves = []
        counter = [0]

        def walk(branch, path):
            number = counter[0]
            counter[0] += 1
            for g, group in enumerate(branch["groups"]):
                step = path + [(number, g)]
                if isinstance(group, str):
                    self._leaves.append((group, step))
                else:
                    walk(group, step)

        walk(self.category_map, [])
        self.labels = _contacts.map_labels(self.category_map)
        self.proportions = _np.ones(len(self.labels)) / len(self.labels)

        rng = _rnd.rng()
        for number, info in enumerate(self._branches):
            n = info["n"]
            if info["kind"] == "threshold":
                self._add_parameter(
                    f"branch_{number}_shares",
                    _gpr.CompositionalParameter(_np.ones(n) / n, fixed=True))
                continue
            latents = info["latents"]
            self._add_parameter(
                f"branch_{number}_weights",
                _gpr.RealParameter(rng.normal(size=(latents, n)),
                                   _np.full((latents, n), -20.0),
                                   _np.full((latents, n), 20.0)))
            self._add_parameter(
                f"branch_{number}_offsets",
                _gpr.RealParameter(
                    _np.zeros(n), _np.full(n, -20.0), _np.full(n, 20.0),
                    prior=_ShareAnchor(self, number)
                    if anchor_strength > 0 else None))
            self._add_parameter(
                f"branch_{number}_log_sharpness",
                _gpr.RealParameter(_np.log(10.0), 0.0, 9.0))
            distinct = info["to_distinct"].shape[1]
            self._add_parameter(
                f"branch_{number}_target",
                _gpr.CompositionalParameter(_np.ones(distinct) / distinct,
                                            fixed=True))

        # which leaves sit under which group of each branch, and which
        # leaves' weights train: a repeated category's, unless one of its
        # leaves sits under a simplex branch
        self._leaf_groups = []
        for number, info in enumerate(self._branches):
            table = _np.zeros((len(self._leaves), info["n"]))
            for leaf, (_, path) in enumerate(self._leaves):
                for branch, g in path:
                    if branch == number:
                        table[leaf, g] = 1.0
            self._leaf_groups.append(table)
        held = [label for label, _ in self._leaves]
        under_simplex = {label for label, path in self._leaves
                         if any(self._branches[b]["kind"] == "simplex"
                                for b, _ in path)}
        self._free_leaves = _np.array(
            [held.count(label) > 1 and label not in under_simplex
             for label in held])
        if self.train_split:
            self._add_parameter(
                "category_proportions",
                _gpr.CompositionalParameter(
                    _np.ones(len(self.labels)) / len(self.labels),
                    fixed=True))
            self._add_parameter(
                "leaf_split",
                _gpr.RealParameter(_np.zeros(len(self._leaves)),
                                   _np.full(len(self._leaves), -20.0),
                                   _np.full(len(self._leaves), 20.0)))

    # the sharpness of the soft rule the far-field shares are read through:
    # soft enough for a gradient, hard enough to be the rule's shares within
    # a hundredth (measured in the research note on 200 random rules)
    _FAR_SHARPNESS = 100.0

    @staticmethod
    def _simplex_constants(branch, number, n_draws, n_far):
        """What a simplex branch computes with that never trains: its
        groups' graph and repair, which groups repeat which, and the fixed
        Sobol points its probabilities and shares average over."""
        import json as _json
        import geoml.data.contacts as _contacts

        n = len(branch["groups"])
        adjacency = _np.zeros((n, n), dtype=bool)
        for i, j in branch["contacts"]:
            adjacency[i, j] = adjacency[j, i] = True
        keys = [_json.dumps(g, sort_keys=True) for g in branch["groups"]]
        distinct = list(dict.fromkeys(keys))
        to_distinct = _np.zeros((n, len(distinct)))
        for g, key in enumerate(keys):
            to_distinct[g, distinct.index(key)] = 1.0
        latents = int(branch["latents"])

        def normals(count, seed):
            points = _rnd.sobol_engine(latents, seed).random(count)
            return _scipy_ndtri(_np.clip(points, 1e-12, 1 - 1e-12))

        return {"latents": latents, "adjacency": adjacency,
                "to_distinct": to_distinct,
                "repair": _repair_function(adjacency),
                "draws": normals(n_draws, 1000 + number),
                "far": normals(n_far, 2000 + number),
                "contacts": [tuple(pair) for pair in branch["contacts"]]}

    @property
    def data_size(self):
        return len(self.labels)

    def _bind(self, variable):
        """Puts the categories in the variable's order, after checking that
        the map holds exactly the variable's categories."""
        import geoml.data.contacts as _contacts

        labels = [str(label) for label in variable.labels]
        _contacts.check_map(self.category_map, labels)
        self.labels = labels
        if self.tol is not None:
            self._warn_contacts_apart(variable)
        # a mass fraction takes its prediction as shares (`predict`)
        import geoml.data.variables as _variables
        self._fractions = isinstance(variable,
                                     _variables.MassFractionVariable)

    def _warn_contacts_apart(self, variable):
        """Says which contacts the data log between categories the map keeps
        apart: they have no band, and are scored as half of each side."""
        if not hasattr(variable, "get_measurements"):
            return
        y, has_value = (_np.asarray(v, float)
                        for v in variable.get_measurements()[:2])
        y = y[_np.all(has_value > 0, axis=1)]
        halves = _np.isclose(y, 0.5) & (_np.sum(y > 0, axis=1) == 2)[:, None]
        logged = {tuple(sorted(self.labels[k] for k in _np.nonzero(row)[0]))
                  for row in halves if row.sum() == 2}
        apart = sorted(logged & set(map(tuple, map(sorted, self._apart()))))
        if apart:
            _warnings.warn(
                "the data log contacts the category map keeps apart (%s): "
                "they are scored as half of each side's log-probability, as "
                "no band joins the two regions; build the map from a contact "
                "graph that holds them to read them as contacts"
                % ", ".join("%s-%s" % pair for pair in apart))

    def latent_labels(self) -> "list[str]":
        """One name per latent column: its branch, and the latent's number
        inside it where the branch has several."""
        import geoml.data.contacts as _contacts

        out = []
        for branch, _ in _contacts.map_branches(self.category_map):
            text = _contacts.describe_map(branch)
            n = 1 if branch["kind"] == "threshold" else branch["latents"]
            out += [text] if n == 1 else [f"{text} :{i}" for i in range(n)]
        return out

    # ------------------------------------------------------------------
    # proportions
    # ------------------------------------------------------------------
    def initialize(self, y, weights=None):
        """Sets the thresholds from the categories' shares -- equal, or the
        proportions of the (declustered) indicators under `shares="data"`:
        far from the data, with each latent N(0, 1), every group takes its
        share. A category held more than once is shared equally among its
        repetitions."""
        y = _np.asarray(y, dtype=float)
        if self.shares == "equal":
            proportions = _np.ones(y.shape[1]) / y.shape[1]
        else:
            w = _np.ones(len(y)) if weights is None \
                else _np.asarray(weights, dtype=float)
            proportions = (w[:, None] * y).sum(axis=0) \
                / max(w.sum(), 1e-300)
            proportions = _np.clip(proportions, 1e-6, None)
            proportions = proportions / proportions.sum()
        self.proportions = proportions
        if self.train_split:
            self.parameters["category_proportions"].set_value(proportions)
            self.parameters["leaf_split"].set_value(
                _np.zeros(len(self._leaves)))
        masses = self._group_masses(proportions)
        for number, info in enumerate(self._branches):
            shares = masses[number] / masses[number].sum()
            if info["kind"] == "threshold":
                self.parameters[f"branch_{number}_shares"].set_value(shares)
                continue
            target = shares @ info["to_distinct"]
            self.parameters[f"branch_{number}_target"].set_value(target)
            self._start(number, target)

    def _start(self, number, target, n_try=2000, n_points=4000):
        """A starting rule for a simplex branch: weights and offsets drawn
        from the package's generator until the hard rule realises every
        contact of the branch and gives every group a share of latent space
        (5%, or half its target where that is less). Only the search is
        random; training moves the rule from there."""
        info = self._branches[number]
        rng = _rnd.rng()
        latents, n = info["latents"], info["n"]
        f = rng.normal(size=(n_points, latents))
        nearby = f + 0.01 * rng.normal(size=f.shape)
        wanted = {frozenset(pair) for pair in info["contacts"]}
        floor = _np.minimum(0.05, 0.5 * target)
        for _ in range(n_try):
            weights = rng.normal(size=(latents, n))
            offsets = rng.normal(scale=0.5, size=n)
            first = _np.argmax(self._units(number, _tf.constant(f),
                                           weights, offsets), axis=1)
            second = _np.argmax(self._units(number, _tf.constant(nearby),
                                            weights, offsets), axis=1)
            moved = first != second
            seen = {frozenset(pair) for pair in
                    zip(first[moved].tolist(), second[moved].tolist())}
            shares = _np.bincount(first, minlength=n) / n_points
            if wanted <= seen and _np.all(
                    shares @ info["to_distinct"] >= floor):
                self.parameters[f"branch_{number}_weights"].set_value(
                    weights)
                self.parameters[f"branch_{number}_offsets"].set_value(
                    offsets)
                return
        raise ValueError(
            f"no starting rule for the simplex branch "
            f"{_describe_branch(self.category_map, number)} realises all its "
            f"contacts in {n_try} draws; give it more latents")

    def _group_masses(self, proportions):
        """Each branch's groups' masses: the proportions of the categories
        under each group, a repeated category's split among its leaves."""
        index = {label: i for i, label in enumerate(self.labels)}
        repeats = _np.zeros(len(self.labels))
        for label, _ in self._leaves:
            repeats[index[label]] += 1
        masses = [_np.zeros(info["n"]) for info in self._branches]
        for label, path in self._leaves:
            mass = proportions[index[label]] / repeats[index[label]]
            for number, g in path:
                masses[number][g] += mass
        return masses

    # ------------------------------------------------------------------
    # probabilities
    # ------------------------------------------------------------------
    def _branch_shares(self, number):
        """A threshold branch's groups' shares: fixed at `initialize`, or
        under `train_split` the masses of the leaves under each group, every
        category's mass its proportion shared among its leaves by their
        weights."""
        if not self.train_split:
            return self.parameters[f"branch_{number}_shares"].get_value()
        masses = _tf.linalg.matvec(
            _tf.constant(self._leaf_groups[number]), self._leaf_masses(),
            transpose_a=True)
        return masses / _tf.reduce_sum(masses)

    def _leaf_masses(self):
        """Each leaf's share of latent space far from the data: its
        category's proportion times the leaf's weight, a softmax of the
        trained `leaf_split` over the category's free leaves (equal where a
        leaf of the category sits under a simplex branch, whose target
        holds the equal split)."""
        index = {label: i for i, label in enumerate(self.labels)}
        category = _np.array([index[label] for label, _ in self._leaves])
        logits = _tf.where(_tf.constant(self._free_leaves),
                           _tf.cast(self.parameters["leaf_split"]
                                    .get_value(), _tf.float64),
                           _tf.zeros(len(self._leaves), _tf.float64))
        exp = _tf.exp(logits - _tf.reduce_max(logits))
        total = _tf.math.unsorted_segment_sum(exp, category,
                                              len(self.labels))
        weight = exp / _tf.gather(total, category)
        proportions = _tf.cast(self.parameters["category_proportions"]
                               .get_value(), _tf.float64)
        return _tf.gather(proportions, category) * weight

    def _thresholds(self, number):
        shares = self._branch_shares(number)
        cumulative = _tf.clip_by_value(_tf.cumsum(shares)[:-1],
                                       1e-12, 1.0 - 1e-12)
        return _tfd.Normal(_tf.constant(0.0, _tf.float64),
                           _tf.constant(1.0, _tf.float64)).quantile(
            cumulative)

    def _units(self, number, f, weights=None, offsets=None):
        """A simplex branch's hard composition: `(rows, latents)` latent
        values to `(rows, groups)` points of the compositions its contacts
        allow -- sparsemax of the scores, then the repair."""
        info = self._branches[number]
        if weights is None:
            weights = self.parameters[f"branch_{number}_weights"].get_value()
        if offsets is None:
            offsets = self.parameters[f"branch_{number}_offsets"].get_value()
        scores = _tf.matmul(f, _tf.cast(weights, _tf.float64)) \
            + _tf.cast(offsets, _tf.float64)[None, :]
        return info["repair"](_warp._weighted_sparsemax(scores, 1.0))

    def _soft(self, number, q, sharpness):
        return _tf.nn.softmax(sharpness * q, axis=-1)

    def _far_shares(self, number, offsets=None):
        """Each distinct group's share of latent space under N(0, I), read
        through a soft rule so that it has a gradient."""
        info = self._branches[number]
        q = self._units(number, _tf.constant(info["far"]), offsets=offsets)
        shares = _tf.reduce_mean(self._soft(number, q, self._FAR_SHARPNESS),
                                 axis=0)
        return _tf.linalg.matvec(_tf.constant(info["to_distinct"]), shares,
                                 transpose_a=True)

    def _branch_log_probabilities(self, number, mu, var):
        """(n, groups) log-probabilities of a branch's groups."""
        info = self._branches[number]
        if info["kind"] == "simplex":
            columns = slice(info["start"], info["start"] + info["latents"])
            m = mu[:, columns]
            sd = _tf.sqrt(var[:, columns] + 1e-12)
            draws = _tf.constant(info["draws"])
            f = m[:, None, :] + sd[:, None, :] * draws[None, :, :]
            rows = _tf.shape(m)[0]
            q = self._units(number, _tf.reshape(f, [-1, info["latents"]]))
            sharpness = _tf.exp(
                self.parameters[f"branch_{number}_log_sharpness"].get_value())
            p = _tf.reshape(self._soft(number, q, sharpness),
                            [rows, -1, info["n"]])
            return _tf.math.log(_tf.reduce_mean(p, axis=1) + 1e-300)
        column = info["start"]
        m = mu[:, column]
        sd = _tf.sqrt(var[:, column] + 1e-12)
        bounds = self._thresholds(number)
        out = []
        for g in range(info["n"]):
            low = None if g == 0 else bounds[g - 1]
            high = None if g == info["n"] - 1 else bounds[g]
            out.append(_log_interval(m, sd, low, high))
        return _tf.stack(out, axis=1)

    def _category_log_probabilities(self, mu, var):
        """(n, categories) log-probabilities, in the variable's order."""
        factors = [self._branch_log_probabilities(number, mu, var)
                   for number in range(len(self._branches))]
        index = {label: i for i, label in enumerate(self.labels)}
        per_category = [[] for _ in self.labels]
        for label, path in self._leaves:
            per_category[index[label]].append(
                _tf.add_n([factors[number][:, g] for number, g in path]))
        return _tf.stack([
            terms[0] if len(terms) == 1
            else _tf.reduce_logsumexp(_tf.stack(terms, axis=1), axis=1)
            for terms in per_category], axis=1)

    def _band_terms(self, a, b):
        """How the band between categories `a` and `b` is made, or None
        where it is read as half of each side: one term per pair of their
        leaves that part at touching groups of a threshold branch -- the
        branch, the threshold between the two groups, and every (branch,
        group) the two paths cross besides. None where no pair of leaves
        touches (the map keeps the two apart) or a pair parts at a simplex
        branch, whose band has no closed form."""
        import itertools as _itertools

        terms = []
        leaves_a = [path for label, path in self._leaves if label == a]
        leaves_b = [path for label, path in self._leaves if label == b]
        for pa, pb in _itertools.product(leaves_a, leaves_b):
            i = next(i for i, (x, y) in enumerate(zip(pa, pb)) if x != y)
            (branch, ga), (_, gb) = pa[i], pb[i]
            info = self._branches[branch]
            if info["kind"] == "simplex":
                if info["adjacency"][ga, gb]:
                    return None
                continue
            if abs(ga - gb) != 1:
                continue
            terms.append((branch, min(ga, gb), pa[:i] + pa[i + 1:]
                          + pb[i + 1:]))
        return terms or None

    def _apart(self):
        """The pairs of categories the map does not let touch."""
        out = []
        for i, a in enumerate(self.labels):
            for b in self.labels[i + 1:]:
                pairs = [(pa, pb) for la, pa in self._leaves if la == a
                         for lb, pb in self._leaves if lb == b]
                touch = False
                for pa, pb in pairs:
                    k = next(k for k, (x, y) in enumerate(zip(pa, pb))
                             if x != y)
                    (branch, ga), (_, gb) = pa[k], pb[k]
                    info = self._branches[branch]
                    touch |= bool(info["adjacency"][ga, gb]) \
                        if info["kind"] == "simplex" else abs(ga - gb) == 1
                if not touch:
                    out.append((a, b))
        return out

    def _contact_log_probabilities(self, mu, var, a, b):
        log_prob = self._category_log_probabilities(mu, var)
        factors = [self._branch_log_probabilities(number, mu, var)
                   for number in range(len(self._branches))]
        size = len(self.labels)
        table = []
        for i, first in enumerate(self.labels):
            for j, second in enumerate(self.labels):
                terms = None if i == j else self._band_terms(first, second)
                if terms is None:
                    table.append(0.5 * (log_prob[:, i] + log_prob[:, j]))
                    continue
                out = []
                for branch, edge, path in terms:
                    column = self._branches[branch]["start"]
                    t = self._thresholds(branch)[edge]
                    band = _log_interval(mu[:, column],
                                         _tf.sqrt(var[:, column] + 1e-12),
                                         t - self.tol, t + self.tol)
                    out.append(_tf.add_n(
                        [band] + [factors[k][:, g] for k, g in path]))
                table.append(out[0] if len(out) == 1 else
                             _tf.reduce_logsumexp(_tf.stack(out, axis=1),
                                                  axis=1))
        table = _tf.stack(table, axis=1)
        return _pick(table, a * size + b)

    def log_lik(self, mu, var, y, has_value, samples=None, *args,
                support=None, **kwargs):
        if self.tol is not None:
            return self._label_log_lik(mu, var, y, has_value, support)
        log_prob = self._category_log_probabilities(mu, var)
        if support is not None:
            # the moments are at every support point, support-major: each
            # row's probabilities are its points' weighted mean, taken in
            # logs (a padded point has no weight)
            w = support.weights
            n, m = _tf.shape(w)[0], _tf.shape(w)[1]
            log_prob = _tf.reduce_logsumexp(
                _tf.reshape(log_prob, [n, m, -1])
                + _tf.math.log(w)[:, :, None], axis=1)
        has_value = _tf.reduce_mean(has_value, axis=1)
        data = _tf.reduce_sum(y * log_prob, axis=1)
        return _tf.reduce_sum(data * has_value) * self.sharpness

    # ------------------------------------------------------------------
    # realizations
    # ------------------------------------------------------------------
    def _branch_margins(self, number, sims):
        """(n, groups, n_sim): how far inside each group a realization is,
        positive in the group it falls in and negative in every other."""
        info = self._branches[number]
        if info["kind"] == "simplex":
            f = sims[:, info["start"]:info["start"] + info["latents"], :]
            f = _tf.transpose(f, [0, 2, 1])
            shape = _tf.shape(f)
            q = self._units(number, _tf.reshape(f, [-1, info["latents"]]))
            q = _tf.reshape(q, [shape[0], shape[1], info["n"]])
            margins = []
            for g in range(info["n"]):
                others = _tf.reduce_max(_tf.concat(
                    [q[:, :, :g], q[:, :, g + 1:]], axis=2), axis=2)
                margins.append(q[:, :, g] - others)
            return _tf.stack(margins, axis=1)
        f = sims[:, info["start"], :]
        bounds = self._thresholds(number)
        out = []
        for g in range(info["n"]):
            margin = _tf.fill(_tf.shape(f), _tf.constant(_np.inf, f.dtype))
            if g > 0:
                margin = _tf.minimum(margin, f - bounds[g - 1])
            if g < info["n"] - 1:
                margin = _tf.minimum(margin, bounds[g] - f)
            out.append(margin)
        return _tf.stack(out, axis=1)

    def _category_draws(self, sims):
        """Each category's field in every realization, `(rows, categories,
        n_sim)`: positive exactly where the realization puts the category
        (its best leaf's smallest margin along the leaf's path), so the
        "largest" rule reads the realization right."""
        margins = [self._branch_margins(number, sims)
                   for number in range(len(self._branches))]
        index = {label: i for i, label in enumerate(self.labels)}
        per_category = [[] for _ in self.labels]
        for label, path in self._leaves:
            leaf = margins[path[0][0]][:, path[0][1], :]
            for number, g in path[1:]:
                leaf = _tf.minimum(leaf, margins[number][:, g, :])
            per_category[index[label]].append(leaf)
        return _tf.stack([_tf.reduce_max(_tf.stack(terms, axis=0), axis=0)
                          for terms in per_category], axis=1)

    def _category_variance(self, var):
        """(n, categories): each category's latent variance, the mean of
        the variances of the latents its leaves read along their paths.

        Each latent is a GP of prior variance one at a point, so this is
        the share of the prior variance the data leave unexplained where the
        category would be decided; on a support the `uncertainty` is handed
        the shares themselves (`_unexplained`), as the other categorical
        likelihoods weigh the entropy by. Read off the moments, not the
        realizations, whose sample variance changes from one location to
        the next with the draws. Held to [0, 1], so a latent made wider
        than its prior cannot push `uncertainty` past one. Reported as the
        category's `variance` too."""
        columns = []
        for info in self._branches:
            width = info["latents"] if info["kind"] == "simplex" else 1
            columns.append(range(info["start"], info["start"] + width))
        index = {label: i for i, label in enumerate(self.labels)}
        average = _np.zeros([self.size, len(self.labels)])
        for label, path in self._leaves:
            for number, _ in path:
                average[list(columns[number]), index[label]] = 1.0
        average /= average.sum(axis=0, keepdims=True)
        return _tf.clip_by_value(
            _tf.matmul(var, _tf.constant(average, var.dtype)), 0.0, 1.0)

    _fractions = False

    def _shares(self, prob, draws, var, explained_var, n_splits, cutoffs,
                dominance, supported=False):
        """What a mass fraction stores: each category's share of a location
        -- one category at a point, its sub-blocks' or support points'
        share on a support -- in every realization, the probabilities'
        mean as the prediction (the shares' expectation, exactly), the
        spread of the categories inside a block, and the cut-off and
        dominance decisions a refinement reads, as a mass fraction's own
        likelihoods write them."""
        winner = _tf.argmax(draws, axis=1)                  # [n, S]
        values = _tf.transpose(_tf.one_hot(winner, len(self.labels),
                                           dtype=prob.dtype), [0, 2, 1])
        shares = _aggregate(values, n_splits)
        out = {"simulations": shares,
               "average_sim": _aggregate(prob, n_splits),
               "dispersion": _tf.reduce_mean(
                   _dispersion(values, n_splits=n_splits), axis=2),
               # a class read from a log is no measurement with an error
               "noise_variance": _tf.fill(
                   _tf.shape(shares)[:2],
                   _tf.constant(_np.nan, prob.dtype)),
               "uncertainty": _aggregate(self.entropy_and_indicators(
                   prob, self._category_variance(
                       _unexplained(var, explained_var, supported)),
                   explained_var)[1], n_splits)}
        if cutoffs is not None:
            out["proportions"] = _proportions(values, cutoffs,
                                              n_splits=n_splits)
            out["divided"] = _divided(values, cutoffs, n_splits=n_splits)
        if dominance is not None:
            out["dominance_divided"] = _dominance_divided(
                values, dominance, n_splits=n_splits)
        return out

    def predict(self, mu, var, sims, explained_var, n_splits=None, *args,
                cutoffs=None, dominance=None, supported=False, **kwargs):
        prob = _tf.exp(self._category_log_probabilities(mu, var))
        prob = prob / _tf.reduce_sum(prob, axis=1, keepdims=True)
        draws = self._category_draws(sims)
        if self._fractions:
            return self._shares(prob, draws, var, explained_var, n_splits,
                                cutoffs, dominance, supported)
        # one mean and one variance per category, off the moments, as the
        # other categorical likelihoods report theirs and weigh the entropy
        # by
        category_var = self._category_variance(var)
        indicators = self._resolve(
            prob, self._category_variance(
                _unexplained(var, explained_var, supported)),
            explained_var, n_splits, draws)
        output = {"mean": _aggregate(self._category_mean(mu, var), n_splits),
                  "variance": _aggregate(category_var, n_splits),
                  "probability": _aggregate(prob, n_splits),
                  "simulations": _aggregate(draws, n_splits)}
        output.update(indicators)
        return output


class GradientIndicator(_Likelihood):
    def __init__(self, tol=1e-3):
        super().__init__(1)
        self.tol = tol

    def log_lik(self, mu, var, y, has_value,
                samples=None, *args, **kwargs):

        dist = _tfd.Normal(mu, _tf.sqrt(var + 1e-6))

        prob_zero = _tf.math.log(
            dist.cdf(self.tol) - dist.cdf(- self.tol) + 1e-6)
        prob_neg = dist.log_cdf(- self.tol)
        prob_pos = dist.log_survival_function(self.tol)

        log_density = _tf.where(
            _tf.less(y, - self.tol),
            prob_neg,
            _tf.where(
                _tf.greater(y, self.tol),
                prob_pos,
                prob_zero
            )
        )
        has_value = _tf.reduce_mean(has_value, axis=1, keepdims=True)
        log_density = _tf.reduce_sum(log_density * has_value)

        return log_density

    def predict(self, mu, var, sims, explained_var, *args, **kwargs):
        weights = _tf.squeeze(explained_var / (var + 1e-6))

        output = {"mean": _tf.squeeze(mu),
                  "variance": _tf.squeeze(var),
                  "simulations": sims[:, 0, :],
                  "weights": weights}
        return output


# --------------------------------------------------------------------------- #
# the catalogue
# --------------------------------------------------------------------------- #
def _simplex_and_links(warping):
    """The simplex warping a `CensoredSimplex` reads and the links after
    it, refusing any other shape of chain."""
    def flat(w):
        if isinstance(w, _warp.ChainedWarping):
            return [link for inner in w.warpings for link in flat(inner)]
        return [w]

    chain = flat(warping)
    first, rest = chain[0], chain[1:]
    if not isinstance(first, (_warp.PowerSimplex, _warp.ScaledSimplex)):
        raise TypeError(
            "CensoredSimplex needs its warping to start with PowerSimplex "
            "or ScaledSimplex, which is what puts a zero at a threshold; "
            "it starts with %s" % type(first).__name__)
    for link in rest:
        if not isinstance(link, (_warp.PowerSimplex, _warp.ScaledSimplex)) \
                and not link.elementwise and link.size_in is not None \
                and (link.size_in == link.size_out
                     or type(link).dropped_directions
                     is not _warp._Warping.dropped_directions):
            # a link that mixes the parts trains by stochastic EM, which
            # needs it invertible or to say what it drops: a direction a
            # shift of the latent row crosses is pinned, the composition
            # not seeing it, and any other is given the data's spread
            continue
        if isinstance(link, (_warp.PowerSimplex, _warp.ScaledSimplex)) \
                or not link.elementwise \
                or not getattr(link, "_WHOLE_LINE", False):
            raise TypeError(
                "CensoredSimplex takes, after the simplex warping, only "
                "increasing links that act on each part alone and are "
                "defined on the whole line (ZScore, Center, Scale, "
                "SinhArcsinh, YeoJohnson, Arcsinh, Spline): the integral "
                "over the row's shift evaluates them at any latent value -- "
                "or links that mix the parts into as many, or into fewer "
                "saying which directions they drop (PCA, RobustPCA), which "
                "train by train_sem. %s is neither" % type(link).__name__)
    return first, rest


class CensoredSimplex(Gaussian):
    """
    A Gaussian likelihood on the simplex, for zeros and missing parts.

    The noise is Gaussian on the latent scale, one variance per part, as in
    `Gaussian`. What changes is how a row is scored. A simplex warping's
    way back ignores a shift of the whole latent row, and this likelihood
    integrates that shift out instead of scoring it. A zero part is
    censored: its latent value lies anywhere below the point where the part
    vanishes, and the row scores the probability of that, not a density. A
    missing part -- one a `MassFractionVariable` holds as not assayed -- is
    integrated over every value it could take, given what the observed
    parts leave of the whole, zero included; a part below or above a
    detection limit (`censoring`), over the values on its side of it.

    The warping is `warping.PowerSimplex` or `warping.ScaledSimplex`, alone
    or followed by increasing links that act on each part alone and are
    defined on the whole line: `ZScore`, `Center`, `Scale`, `SinhArcsinh`,
    `YeoJohnson`, `Arcsinh` or `Spline`. With affine links every integral
    in the shift is exact; any other is integrated about a centre found by
    scanning the shift and refined through the links, on nodes a row's
    realizations share. Training takes the expectation over the latent
    realizations (`GPOptions.training_samples`); prediction, the
    measurement samples and cross-validation are `Gaussian`'s, the zeros
    coming back exactly from the warping's way back.

    Parameters
    ----------
    warping
        The simplex warping, alone or chained with the links after it.
    sharpness
        Data augmentation, as in `Gaussian`.
    max_hidden
        The most parts a row may be missing or hold censored and still be
        scored. The model leaves out the rows hiding more, and says how
        many. Up to three,
        the integrals are exact to within 3e-4 nats a row under affine
        links. Under other links they are exact to within about 1e-3 for
        realizations close to the data and lose accuracy as realizations
        move away from it (up to 8 nats where a realization scores under
        -100 nats); four or more
        positive parts among the missing ones are integrated by 1024 Sobol
        points, within about 3e-3, at a cost that grows quickly with
        them.
    nugget, nugget_range
        As in `Gaussian`. The nugget's variance on a row's latent is added
        to the noise's, part by part: both are Gaussian on the links' side,
        so every integral above takes the sum as its noise, exactly.

    Raises
    ------
    TypeError
        Where the warping is not a simplex warping followed by links of
        the kind above.

    See Also
    --------
    geoml.data.MassFractionVariable : the variable it is built for.
    geoml.warping.PowerSimplex : the warping it reads.

    Notes
    -----
    A row's likelihood is a density on the face of the simplex its zero
    parts lie on, measured in its positive parts' free coordinates, so rows
    with different zeros are on different measures: the bound is
    comparable across the parameter values of one model, never against a
    model with another likelihood. Compare held-out scores instead.

    With `ZScore` after the warping the data cannot tell a shift of the
    whole latent row from no shift, and the GP prior alone holds it.

    References
    ----------
    Butler, A. and Glasbey, C. (2008). A latent Gaussian model for
    compositional data with zeros. *Journal of the Royal Statistical
    Society: Series C (Applied Statistics)* 57(5), 505-520.
    doi:10.1111/j.1467-9876.2008.00627.x. The model family: a latent
    Gaussian projected onto the simplex, zeros on its boundary.

    Farinhas, A., Aziz, W., Niculae, V. and Martins, A. F. T. (2022).
    Sparse communication via mixed distributions. *International
    Conference on Learning Representations (ICLR)*. arXiv:2108.02658.
    Appendix B, eqs. 27-28 give this likelihood for ``alpha = 1``, a
    uniform scale and Gaussian noise: a Gaussian factor in the positive
    parts times a one-dimensional integral over the zero parts.

    The research report ``scaled_simplex_entmax.tex`` (project
    "Alternative CoDA transformations"), equations (eq:loglik),
    (eq:missing) and (eq:general): the weighted Box-Cox (entmax) family,
    parts not assayed, other noise families and further links; Section 11
    there for what is and is not new.
    """
    _PARTIAL_ROWS = True

    # its zeros have no data-space value to stand for, so it completes at
    # the latent row after the simplex warping instead, and the M-step
    # trains the links and the noise on the completed rows (stage 8 of
    # `docs/censoring-and-em.md`)
    _EM_COMPLETES = True
    # the catalogue's `train_sem`: with links that mix the parts, nothing
    # else trains it
    _SEM_ONLY_WHEN_MIXING = True

    def __init__(self, warping: "_warp._Warping", sharpness: int = 1,
                 max_hidden: int = 3, nugget: "float | None" = None,
                 nugget_range: "float | None" = None):
        super().__init__(warping, sharpness, nugget, nugget_range)
        self._simplex, self._links = _simplex_and_links(warping)
        self.max_hidden = int(max_hidden)
        self._rule = _censored.Rule()
        self._completed = False
        self._chain = None

    @property
    def _mixes(self):
        """Whether a link after the simplex warping mixes the parts, which
        only stochastic EM trains."""
        return not all(link.elementwise for link in self._links)

    @property
    def _links_chain(self):
        """The links after the simplex warping as one warping: what the
        completed rows are scored through."""
        if self._chain is None:
            self._chain = _warp.ChainedWarping(*self._links) if self._links \
                else _warp.Identity(self.size)
        return self._chain

    def em_exact(self):
        return not self._mixes

    def _scores_censoring(self):
        # a censored part is a hidden part on its side of its limit, which
        # the exact route integrates wherever it scores at all
        return not self._mixes

    def em_start(self, y, has_value, censoring):
        import geoml.stats.censored_sem as _sem
        return _sem.SimplexCompletion(self, y, has_value, censoring)

    def completion_coordinates(self):
        return "the latent row after %s" % type(self._simplex).__name__

    def em_training(self, completed):
        """Puts `log_lik` on the completed latent rows, or back on the
        compositions. Returns True: the traced steps read the switch."""
        self._completed = bool(completed)
        return True

    def _scored_rows(self, has_value, censoring=None):
        held = _np.asarray(has_value) == 1.0
        if self._mixes:
            # stochastic EM completes every row holding a part
            return _np.any(held, axis=1)
        hidden = ~held
        if censoring is not None:
            hidden = hidden | (held & (_np.asarray(censoring) != 0))
        return _np.any(held, axis=1) \
            & (_np.sum(hidden, axis=1) <= self.max_hidden)

    def _unscored(self):
        return ("they miss, or hold censored, more than %d parts"
                % self.max_hidden)

    def _contradicted_rows(self, y, has_value, censoring):
        # the unseen parts of a row share what its assayed ones leave, `R`;
        # parts above their limits need more than the limits' sum, and parts
        # below theirs, with no part not assayed to take the rest, can hold
        # no more than theirs. A lone censored part is what the others
        # leave, the number held itself, on neither side of it
        if censoring is None:
            return None
        codes = _np.asarray(censoring)
        held = _np.asarray(has_value) == 1.0
        below, above = held & (codes < 0), held & (codes > 0)
        if not (below.any() or above.any()):
            return None
        y = _np.asarray(y, dtype=float)
        left = 1.0 - _np.sum(_np.where(held & (codes == 0), y, 0.0), axis=1)
        lower = _np.sum(_np.where(above, y, 0.0), axis=1)
        upper = _np.where(_np.any(~held, axis=1), _np.inf,
                          _np.sum(_np.where(below, y, 0.0), axis=1))
        tolerance = 1e-9
        return (below | above).any(axis=1) \
            & ((above.any(axis=1) & (lower >= left - tolerance))
               | (upper <= left + tolerance))

    def initialize(self, y, weights=None):
        y = _np.asarray(y, dtype=float)
        _warp._check_domain(self._simplex, y, lower=0.0, closed=True,
                            missing=True)
        complete = ~_np.any(_np.isnan(y), axis=1)
        y = y[complete]
        if weights is not None:
            weights = _np.asarray(weights, dtype=float)[complete]
        positive = y > 0
        if isinstance(self._simplex, _warp.PowerSimplex):
            alpha = self._simplex.parameters["alpha"]
            if not positive.all() and alpha.fixed \
                    and float(alpha.get_value()) == 0.0:
                raise _warp.DomainError(
                    "a power of zero is the log-ratio, which no zero part "
                    "can reach: give the power a value above zero, or let "
                    "it train", self._simplex)
        self._simplex.scale = _tf.constant(
            _np.mean(y, axis=0, keepdims=True), _tf.float64)

        # the links start on each part's positive values alone: a zero's
        # forward value is the threshold, not a measurement. Each part's
        # zeros take its positive values in turn, so that every column
        # keeps the distribution of what was measured above zero
        warped = _np.asarray(self._simplex.forward(
            _tf.constant(y, _tf.float64))[0], dtype=float)
        filled = warped.copy()
        for k in range(warped.shape[1]):
            values = warped[positive[:, k], k]
            if values.size == 0:
                raise _warp.DomainError(
                    "part %d is zero in every complete row, which leaves "
                    "its links nothing to start from" % k, self._simplex,
                    k, int((~positive[:, k]).sum()))
            gaps = _np.where(~positive[:, k])[0]
            filled[gaps, k] = values[_np.arange(gaps.size) % values.size]
        for link in self._links:
            filled = _np.asarray(link.initialize(filled, weights),
                                 dtype=float)

    def log_lik(self, mu, var, y, has_value, samples=None, *args,
                latent_gaussian=True, nugget_variance=None, censoring=None,
                **kwargs):
        if self._completed:
            # the M-step of stochastic EM: `y` holds completed latent rows,
            # a Gaussian's measurements under the links alone
            full = self.warping
            self.warping = self._links_chain
            try:
                return Gaussian.log_lik(
                    self, mu, var, y, has_value, samples,
                    latent_gaussian=latent_gaussian,
                    nugget_variance=nugget_variance)
            finally:
                self.warping = full
        if self._mixes:
            raise ValueError(
                "CensoredSimplex with links that mix the parts trains only "
                "by train_sem: its rows cannot be scored exactly")
        if samples is None or isinstance(samples, int):
            raise ValueError(
                "CensoredSimplex trains on the latent realizations, which "
                "the model hands over; none were given")
        self.warping.refresh()
        noise = _tf.reshape(self.parameters["noise"].get_value(), [1, -1])
        if nugget_variance is not None:
            # a noise per row: the nugget left on the row's latent, added
            noise = noise + nugget_variance
        noise_sd = _tf.sqrt(noise)
        out, _ = _censored.log_likelihood(
            y, has_value > 0.5, samples, noise_sd,
            _censored.Simplex(self._simplex),
            _censored.Links(self._links, self.size), self._rule,
            self.max_hidden, censoring)
        return _tf.reduce_sum(_tf.reduce_mean(out, axis=1)) * self.sharpness


# What `geoml.catalogue` cannot read off a likelihood: the variable types it
# may be bound to -- nothing checks them when a model is built, only the
# sizes, so `test_catalogue.py` builds each pairing instead -- and how its
# size follows: from its warping for the continuous ones, whose warping must
# take the variable's `length`, from the variable's classes for a
# categorical one.
_GRADED = ["continuous", "vector", "compositional", "mass_fraction"]
_BY_WARPING = {"rule": "warping"}
_CLASSES = {"size_param": True, "constraints": {"min": 2}}

for _likelihood in (Gaussian, Laplace, Gamma, StudentT, EpsilonInsensitive,
                    Huber):
    _likelihood._catalogue = {"category": "likelihood", "size": _BY_WARPING,
                              "accepts": _GRADED}
# a Gamma density is zero at zero, where a mass fraction may well be
Gamma._catalogue["accepts"] = [kind for kind in _GRADED
                               if kind != "mass_fraction"]
# the same likelihoods sized for a vector, kept so that the models saved
# with them still open; a network takes the univariate form at any width
for _likelihood in (MultivariateGaussian, MultivariateLaplace,
                    MultivariateEpsilonInsensitive, MultivariateHuber):
    _likelihood._catalogue = {
        "category": "likelihood", "size": _BY_WARPING,
        "accepts": ["vector", "compositional", "mass_fraction"],
        "stability": "internal",
        "params": {"n_components": {"constraints": {"min": 1}}}}
# experimental until its gates pass (roadmap: "Extend the censored
# likelihood"); its warping must start with a simplex warping, which the
# catalogue's `warping` type cannot say
CensoredSimplex._catalogue = {
    "category": "likelihood", "size": _BY_WARPING,
    "accepts": ["mass_fraction", "compositional"],
    "stability": "experimental",
    "params": {"max_hidden": {"type": "int", "constraints": {"min": 1}}}}
Mixture._catalogue = {
    "category": "likelihood", "size": _BY_WARPING, "accepts": _GRADED,
    "stability": "experimental",
    "params": {"n_components": {"constraints": {"min": 2}},
               "family": {"type": "enum", "constraints": {
                   "choices": sorted(_MIXTURE_FAMILIES)}},
               "separation": {"constraints": {"exclusive_min": 1}},
               "weights": {"type": "float[]"},
               "contamination": {"type": "bool[]"}}}
# internal until its gates pass (roadmap: "A mixture of likelihoods"); its
# leaf is the components' widths summed, plus one share column each when
# the shares are latent
LikelihoodMixture._catalogue = {
    "category": "likelihood",
    "size": {"rule": "custom",
             "note": "the components' sizes summed, plus one per component "
                     "under shares='latent'"},
    "accepts": _GRADED,
    "params": {"components": {"type": "ref:likelihood[]"},
               "weights": {"type": "float[]"},
               "shares": {"type": "enum", "constraints": {
                   "choices": ["fixed", "latent"]}}}}
for _likelihood in (Bernoulli, BernoulliMaximumMargin):
    _likelihood._catalogue = {"category": "likelihood",
                              "size": {"rule": "const", "value": 1},
                              "accepts": ["binary", "anomaly"]}
Bernoulli._catalogue = dict(
    Bernoulli._catalogue,
    params={"shift": {"constraints": {"min": -5, "max": 5}}})
# `contour_rule` is how a realization of the variable picks its category,
# which is what `MeshSet(rule=)` is told: since 0.12.4 every categorical
# likelihood stores its realizations as category fields, its own rule
# already applied, so the largest field reads them all (a store written
# before holds latents, and was read by "priority" for the hierarchical
# indicator)
for _likelihood in (CategoricalGaussianIndicator,
                    HierarchicalGaussianIndicator):
    _likelihood._catalogue = {
        "category": "likelihood",
        "size": {"rule": "from_variable", "property": "n_classes"},
        "accepts": ["rock_type", "categorical"], "contour_rule": "largest",
        "params": {"n_components": _CLASSES,
                   "tol": {"constraints": {"exclusive_min": 0}},
                   "scoring": {"type": "enum", "constraints": {
                       "choices": ["label", "columns"]}}}}
# experimental until its training gates pass (docs/category-maps.md); a
# realization takes the category whose leaf margin is largest, so the mesh
# sets' "largest" rule reads it
CategoryMapIndicator._catalogue = {
    "category": "likelihood",
    "size": {"rule": "custom",
             "note": "one latent per threshold branch of the category "
                     "map, plus each simplex branch's latents"},
    "accepts": ["rock_type", "categorical", "mass_fraction"],
    "contour_rule": "largest",
    "stability": "experimental",
    "params": {"category_map": {"type": "json"},
               "anchor_strength": {"constraints": {"min": 0}},
               "n_draws": {"type": "int", "constraints": {"min": 1}},
               "n_far": {"type": "int", "constraints": {"min": 1}},
               "shares": {"type": "enum",
                          "constraints": {"choices": ["equal", "data"]}},
               "train_split": {"type": "bool"},
               "tol": {"constraints": {"exclusive_min": 0}}}}
OrderedGaussianIndicator._catalogue = {
    "category": "likelihood", "size": {"rule": "const", "value": 1},
    "accepts": ["ordered_rock_type"], "contour_rule": "largest",
    "params": {"levels": {"constraints": {"min": 1}},
               "tol": {"constraints": {"exclusive_min": 0}}}}
# built by the model itself for directional data, never by hand
GradientIndicator._catalogue = {
    "category": "likelihood", "size": {"rule": "const", "value": 1},
    "accepts": [], "stability": "internal",
    "params": {"tol": {"type": "float"}}}

# What each trains, under the names `parameters` holds them by (see
# `latent/network.py`). A `Mixture`'s components are built by it, and their
# noise is not listed: no program can reach it by a name of its own.
_SHIFTS = {"name": "bias", "start": None,
           "exists_when": {"argument": "bias", "equals": True}}
# the nugget, where one is declared (`docs/support.md`); held by the model,
# not by an argument, where the training data hold one support size
_NUGGET = {"name": "nugget",
           "exists_when": {"argument": "nugget", "differs": None}}
for _class, _trained in (
        (Gaussian, ["noise", _NUGGET]),
        (CensoredSimplex, ["noise", _NUGGET]),
        (Laplace, ["scale", _NUGGET]), (Gamma, ["mean_alpha", _NUGGET]),
        (StudentT, ["scale", "df", _NUGGET]),
        (EpsilonInsensitive, ["epsilon", "c_rate", _NUGGET]),
        (Huber, ["threshold", "std", _NUGGET]),
        (Mixture, ["weights"]),
        (LikelihoodMixture, [
            {"name": "weights",
             "exists_when": {"argument": "shares", "differs": "latent"}},
            {"name": "amplitude",
             "exists_when": {"argument": "shares", "equals": "latent"}},
            {"name": "bias",
             "exists_when": {"argument": "shares", "equals": "latent"}}]),
        (Bernoulli, ["shift", "slope"]),
        (BernoulliMaximumMargin, ["c_rate"]),
        (CategoricalGaussianIndicator, [_SHIFTS]),
        (HierarchicalGaussianIndicator, [_SHIFTS]),
        # one of each per simplex branch, `{i}` the branch's number in the
        # map's preorder; a threshold branch's shares never train
        (CategoryMapIndicator, [
            {"name": f"branch_{{i}}_{name}", "start": None,
             "exists_when": {"branch_kind": "simplex"}}
            for name in ("weights", "offsets", "log_sharpness")] + [
            # one logit per leaf, in the map's depth-first order; a leaf of
            # a category held once has nothing to share and stays put
            {"name": "leaf_split", "start": None,
             "exists_when": {"argument": "train_split", "equals": True}}]),
        (OrderedGaussianIndicator, [
            {"name": "thresholds",
             "exists_when": {"argument": "levels", "at_least": 2}}])):
    _class._catalogue["trainable"] = _trained
