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
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

__all__ = ["Identity",
           "Spline",
           "ZScore",
           "Softplus",
           "Log",
           "ChainedWarping",
           "Scale",
           "Sigmoid",
           "Center",
           "ContinuousNormalizingFlow",
           "TensorProductFlow",
           "CenteredLogRatio",
           "PCA",
           "RobustPCA",
           "Rotation",
           "ScaledSimplex",
           "PowerSimplex",
           "BoxCox",
           "YeoJohnson",
           "Arcsinh",
           "SinhArcsinh"
           ]

import geoml.math.interpolate as _gint
import geoml.parameter as _gpr
import geoml.math.tf as _tftools
import geoml.data as _data
import geoml.stats.random as _rnd

import numpy as _np
import tensorflow as _tf
import tensorflow_probability as _tfp
import inspect as _inspect
import warnings as _warnings
import scipy.optimize as _so
import scipy.special as _sp

from scipy.special import ndtri as _ndtri
from sklearn.covariance import MinCovDet as _MCD
from sklearn.decomposition import FastICA as _ICA
from sklearn.exceptions import ConvergenceWarning as _ConvergenceWarning


# The share of a uniform partition that `Spline.initialize` keeps for the
# outermost segment of each arm. That segment's slope is the one `backward`
# extrapolates along, and an inverse crosses `1 / slope` per unit: at 0.2 the
# slope is at least 0.2 whatever the knot count, so nothing beyond the knots
# comes back further than five units per unit out. The absolute 1e-6 floor
# this replaced left that slope at 1e-5, and the Jura chain answered a latent
# draw three standard deviations out with 1e5 -- which the `Log` at the
# bottom of the chain turned into an infinity, and the quantiles over the
# simulations into NaN.
_OUTERMOST_SHARE = 0.2

# Every share must also be strictly positive: the partitions are
# compositional, so a zero is minus infinity in logit coordinates and takes
# the whole column with it.
_SMALLEST_SHARE = 1e-6


def _arm_shares(widths, outer):
    """
    One arm's compositional shares, from the widths its knots ask for.

    Parameters
    ----------
    widths
        Gaps between consecutive warped knot positions on one arm.
    outer
        Index of the segment touching the arm's outer anchor: `0` for the
        left arm, `-1` for the right.

    Returns
    -------
    The widths as a composition summing to one, the outermost holding at
    least `_OUTERMOST_SHARE` of a uniform share.

    Notes
    -----
    Only the outermost segment is held away from zero by a real margin, and
    the asymmetry is the point. `backward` locates its bracket first and
    clips each iterate into it, so a flat segment *between* knots costs
    accuracy across one interval and cannot leave it. Past the last knot the
    spline extrapolates along that segment's slope with nothing to clip
    against, which is where a share near zero becomes an answer near
    infinity.

    A run of flat segments at the end of an arm is the normal case rather
    than a pathology: the knots span [-5, 5] and data rarely fills it, so
    every knot beyond the sample's range reads the same empirical quantile.
    """
    widths = _np.maximum(_np.asarray(widths, dtype=float), _SMALLEST_SHARE)
    shares = widths / widths.sum()
    floor = _OUTERMOST_SHARE / len(shares)
    if shares[outer] < floor:
        # the others keep their proportions to each other, rescaled into
        # whatever the outermost segment leaves them
        shares = shares * (1.0 - floor) / (shares.sum() - shares[outer])
        shares[outer] = floor
    return shares / shares.sum()


class DomainError(ValueError):
    """
    Values a warping cannot transform.

    Raised by `initialize` when a component holds values outside the
    warping's domain -- a negative value under a logarithm, say -- or values
    that are not finite. The warping is checked when it starts from the
    data, so the error names the offending values before they turn into NaN
    further down the chain.

    Attributes
    ----------
    warping
        The warping that refused the values.
    column
        The component holding them, counted from zero in what reaches the
        warping.
    count
        How many values are outside the domain in that component.
    """

    def __init__(self, message, warping=None, column=None, count=None):
        super().__init__(message)
        self.warping = warping
        self.column = column
        self.count = count


def _check_domain(warping, x, lower=None, upper=None, closed=False,
                  missing=False):
    """Refuses values `warping` cannot transform, one component at a time.

    `lower` and `upper` are bounds per component or for all of them, open
    unless `closed`; an infinite value is refused always, a missing one
    unless `missing` says the warping takes it. Raises a `DomainError`
    naming the first component that fails.
    """
    x = _np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    width = x.shape[1]
    lower = _np.broadcast_to(
        -_np.inf if lower is None else _np.asarray(lower, dtype=float),
        [width])
    upper = _np.broadcast_to(
        _np.inf if upper is None else _np.asarray(upper, dtype=float),
        [width])
    name = type(warping).__name__
    for i in range(width):
        column = x[:, i]
        absent = _np.isnan(column)
        if _np.any(absent) and not missing:
            raise DomainError(
                f"{name} cannot transform missing values: component {i} "
                f"holds {int(absent.sum())} of them.",
                warping, i, int(absent.sum()))
        present = column[~absent]
        infinite = ~_np.isfinite(present)
        if _np.any(infinite):
            raise DomainError(
                f"{name} cannot transform infinite values: component {i} "
                f"holds {int(infinite.sum())} of them.",
                warping, i, int(infinite.sum()))
        if closed:
            outside = (present < lower[i]) | (present > upper[i])
        else:
            outside = (present <= lower[i]) | (present >= upper[i])
        if _np.any(outside):
            low = "[" if closed else "]"
            high = "]" if closed else "["
            bounds = f"{low}{lower[i]:g}, {upper[i]:g}{high}"
            values = present[outside]
            raise DomainError(
                f"{name} transforms values in {bounds} only: component {i} "
                f"holds {values.size} outside it, from {values.min():g} to "
                f"{values.max():g}. Correct or remove them in the data.",
                warping, i, int(values.size))


class _Warping(_gpr.Parametric):
    """
    Base warping class.
    """

    # Whether this warping lets one component of its input reach another
    # component of its output. It decides how the likelihood noise is
    # integrated out: a warping that works on each component alone needs one
    # integration rule per component, and one that mixes them needs a rule
    # over all of them at once, which costs an order of magnitude more nodes.
    # Keep it truthful -- `test_warping_integration` checks every warping's
    # declaration against a numerical Jacobian.
    _mixes = False

    # Whether this warping is increasing and defined on the whole line,
    # which is what lets `likelihood.CensoredSimplex` evaluate it at any
    # latent value after a simplex warping; and whether it is affine, which
    # keeps that likelihood's integrals over the row's shift exact.
    _WHOLE_LINE = False
    _AFFINE = False

    # How wide this warping is on each side. Every subclass sets both in its
    # own constructor, from the size it is built for; they start at zero
    # rather than None because a width is a count.
    _size_in: int
    _size_out: int

    def __init__(self, **kwargs):
        super().__init__()
        self._size_in = 0
        self._size_out = 0

    @property
    def size_in(self) -> int:
        """How many components this warping takes, in the data's units."""
        return self._size_in

    @property
    def size_out(self) -> int:
        """How many it produces, on the latent scale."""
        return self._size_out

    @property
    def elementwise(self):
        """Whether this warping acts on each component on its own.

        With a single component on both sides there is nothing to mix, so a
        rotation is a sign and a one-component PCA is a scale. A projection
        to one column still reads several.
        """
        return not self._mixes or (self.size_in == 1 and self.size_out == 1)

    def dropped_directions(self):
        """
        The directions of its input a narrowing warping leaves out.

        None for a warping that keeps every direction. A warping with
        fewer outputs than inputs that is linear declares them, so that
        stochastic EM can give a row a proper law along them; a narrowing
        warping that does not is refused there.

        Returns
        -------
        numpy.ndarray or None
            `(size_in - size_out, size_in)`, one unit direction a row, at
            the point `backward` puts a latent zero at.

        See Also
        --------
        residual_variance : the spread the data left along each.
        """
        return None

    def residual_variance(self):
        """
        The variance the data it was initialized on held along each of its
        `dropped_directions`, or None for a warping that keeps every
        direction.

        Returns
        -------
        numpy.ndarray or None
            `(size_in - size_out,)`.
        """
        return None

    def refresh(self):
        """
        Recomputes whatever internal state `forward` and `backward` read.

        A no-op for the closed-form warpings. The likelihood calls it once
        at each of its entry points, so a warping with real state (the
        flow) pays for it per call rather than per invocation --
        `integrated_backward` alone runs the backward once per chunk of
        noise nodes.
        Deliberately a per-call recomputation and never a stored-Variable
        cache, which would cut the training gradients to the state's
        parameters.
        """
        pass

    def forward(self, x):
        """
        Passes values through the class's warping function.

        Parameters
        ----------
        x : array-like
            Vector with values to warp.

        Returns
        -------
        x : array-like
            Vector with warped values.
        log_det : array-like
            Log-derivative of warping function.
        """
        raise NotImplementedError

    def backward(self, x):
        """
        Transforms values back to the original units.

        Parameters
        ----------
        x : array-like
            Vector with values to warp back to the original units.

        Returns
        -------
        x : array-like
            Vector with warped back values.
        """
        raise NotImplementedError

    def initialize(self, x, weights=None):
        """
        Uses the provided values to initialize the object's parameters.

        A data-dependent *start*, not a fit — and `weights` is how a
        declustered start arrives: one weight per row, as
        `container.decluster()` stores them, so a crowded patch of
        drilling does not set the target distribution. A warping with
        nothing to weight accepts and ignores them; `None` reproduces
        the unweighted start exactly.

        Parameters
        ----------
        x : array-like
            Vector with values to warp.
        weights : array-like, optional
            One declustering weight per row of `x`.

        Returns
        -------
        x : array-like
            Vector with warped values.
        """
        x, _ = self.forward(x)
        return x


class Identity(_Warping):
    """Identity warping.

    Leaves the data as they are: the model sees the variable in its own
    units. A continuous likelihood given no warping uses `ZScore`, so pass
    this one to keep the data unscaled.

    Parameters
    ----------
    size : int
        The number of columns the warping transforms.
    """
    _WHOLE_LINE = True
    _AFFINE = True

    def __init__(self, size):
        super().__init__()
        self._size_in = size
        self._size_out = size

    def forward(self, x):
        return x, _tf.reduce_sum(_tf.zeros_like(x), axis=1)
    
    def backward(self, x):
        return x


class Spline(_Warping):
    """
    Uses a monotonic spline to convert from original to warped space and
    back.

    The spline is assumed to work with normalized (z-score) values. It is
    centered at the origin and the arms span up to +/- 5 units. Its main
    use is to transform an asymmetric distribution to one closer to a Gaussian.

    With `linear_tails`, below the smallest value it was initialized on and
    above the largest the map continues along its tangent there, so its
    derivative stays continuous and a latent draw beyond the data comes
    back at the slope the data's own tail has.

    Attributes
    ----------
    n_knots : int
        Total number of knots.
    """
    _WHOLE_LINE = True
    # the data's smallest and largest values per column, where
    # `linear_tails` turns the map straight; set by `initialize` and kept
    # by a save
    _SAVED_STATE = ("lower", "upper")
    # on by default since 0.10.16; a save made before then was built off
    _CHANGED_DEFAULTS = {"linear_tails": False}

    def __init__(self, size, knots_per_arm=5, backbone="cubic",
                 linear_tails=True):
        """
        Initializer for Spline.

        Parameters
        ----------
        size : int
            The number of columns the warping transforms.
        knots_per_arm : int
            The number of knots used to build each side (positive and negative)
            of the spline.
        backbone : str
            The interpolant between the knots: `"cubic"` (the monotonic
            cubic, the default) or `"rq"` (the monotonic rational
            quadratic, whose inverse is a closed form rather than an
            iteration). Same knots and slopes either way.
        linear_tails : bool
            Whether to continue the map along its tangent beyond the
            smallest and the largest value it was initialized on (the
            default). Training
            is unchanged, every datum lying between them, and the tangents
            follow the knots as they train. Without it the map is the
            spline out to its outermost knots, whose last segment, kept
            from collapsing where no datum is, can be several times
            steeper on the way back than the data's own tail.
        """
        super().__init__()
        self.linear_tails = bool(linear_tails)
        self.lower = None
        self.upper = None
        self._size_in = size
        self._size_out = size
        self.n_knots = knots_per_arm * 2 + 1

        comp = _np.ones(knots_per_arm) / knots_per_arm
        for i in range(size):
            self._add_parameter(f"warped_partition_left_{i}",
                                _gpr.CompositionalParameter(comp))
            self._add_parameter(f"warped_partition_right_{i}",
                                _gpr.CompositionalParameter(comp))
        if backbone == "cubic":
            self.spline = _gint.MonotonicCubicSpline()
        elif backbone == "rq":
            self.spline = _gint.MonotonicRationalQuadraticSpline()
        else:
            raise ValueError(
                "backbone must be 'cubic' or 'rq', got %r" % (backbone,))
        self.backbone = backbone
        x_original = _tf.constant(
            _np.linspace(-5, 5, knots_per_arm * 2 + 1)[:, None],
            _tf.float64
        )
        self.x_original = _tf.tile(x_original, [1, self.size_in])

    def _get_warped_coordinates(self, dim):
        warped_left = _tf.cumsum(
            self.parameters[f"warped_partition_left_{dim}"].get_value())
        warped_right = _tf.cumsum(
            self.parameters[f"warped_partition_right_{dim}"].get_value()) + 1.0
        warped_coordinates = _tf.concat(
            [_tf.constant([0.0], _tf.float64), warped_left, warped_right],
            axis=0) / 2
        warped_coordinates = 10 * warped_coordinates - 5
        return warped_coordinates
    
    def _limits(self, columns=None):
        """The data's smallest and largest values, or None: `[1, size]`,
        or with `columns`, each value's own column's, shaped as
        `columns`."""
        if not self.linear_tails or self.upper is None:
            return None
        lower = _tf.cast(_tf.reshape(self.lower, [1, -1]), _tf.float64)
        upper = _tf.cast(_tf.reshape(self.upper, [1, -1]), _tf.float64)
        if columns is not None:
            lower = _tf.gather(lower[0], columns)
            upper = _tf.gather(upper[0], columns)
        return lower, upper

    def _knots(self):
        warped_coordinates = _tf.stack(
            [self._get_warped_coordinates(i) for i in range(self.size_in)],
            axis=1
        )
        return self.x_original, warped_coordinates

    def forward(self, x):
        x_warp, xd = self._forward_on(x)
        log_det = _tf.reduce_sum(_tf.math.log(xd), axis=1)

        return x_warp, log_det

    def forward_columns(self, x, columns):
        """Each value of `x` through its own column's map: the value and
        the slope there, shaped as `x`, of any shape, `columns` naming
        each value's column. Each column of the warping is a map of its
        own, so the values of one need not be laid out beside the
        others'."""
        return self._forward_on(x, columns)

    def backward_columns(self, x, columns):
        """`backward` for each value of `x` in its own column, as
        `forward_columns` reads it."""
        return self._backward_on(x, columns)

    def _forward_on(self, x, columns=None):
        """The value and the slope, `x` as `forward` takes it or, with
        `columns`, as `forward_columns` does."""
        x_original, warped_coordinates = self._knots()
        limits = self._limits(columns)
        # beyond the data the spline is read at the limit and continued
        # along its tangent there: value and derivative both continuous
        x_in = x if limits is None \
            else _tf.clip_by_value(x, limits[0], limits[1])
        x_warp = self.spline.interpolate(x_original, warped_coordinates,
                                         x_in, columns=columns)
        xd = self.spline.interpolate_d1(x_original, warped_coordinates,
                                        x_in, columns=columns)
        if limits is not None:
            x_warp = x_warp + xd * (x - x_in)
        return x_warp, xd

    def backward(self, x):
        return self._backward_on(x)

    def _backward_on(self, x, columns=None):
        x_original, warped_coordinates = self._knots()
        limits = self._limits(columns)
        if limits is not None:
            # the limits' images, between which the spline is inverted and
            # beyond which the tangent is
            if columns is None:
                ends = self.spline.interpolate(
                    x_original, warped_coordinates,
                    _tf.concat(limits, axis=0))
                ends = ends[:1], ends[1:]
            else:
                ends = [self.spline.interpolate(
                    x_original, warped_coordinates, limit, columns=columns)
                    for limit in limits]
            x_in = _tf.clip_by_value(x, ends[0], ends[1])
        else:
            x_in = x
        # solved rather than approximated: interpolating the knots the
        # other way round meets `forward` at the knots and parts between
        # them, which used to leave `forward(backward(y))` a tenth of a
        # standard deviation from `y`
        x_back = self.spline.invert(x_original, warped_coordinates, x_in,
                                    columns=columns)
        if limits is not None:
            x_back = _tf.clip_by_value(x_back, limits[0], limits[1])
            slope = self.spline.interpolate_d1(
                x_original, warped_coordinates, x_back, columns=columns)
            x_back = x_back + (x - x_in) / slope
        return x_back

    def initialize(self, x, weights=None):
        """
        Places the knots on the data's own normal-score transform.

        The spline's input knots are fixed on a regular grid; what moves is
        where each one lands. Setting them to the marginal Gaussian
        anamorphosis -- the empirical CDF at each knot, read through the
        normal quantile -- starts the warping at the transform a
        geostatistician would apply by hand, and training refines it from
        there.

        Parameters
        ----------
        x
            Values reaching this link of the chain, one column per
            dimension. Expected to be roughly standardized, as the class
            docstring says: the knots span [-5, 5].
        weights
            One declustering weight per row: the empirical CDF the knots
            are placed on is then the weighted one, so the target
            distribution is the field's rather than the sampling's.

        Returns
        -------
        The warped values, so that a chain's next link initializes on them.

        Notes
        -----
        Two compositional parameters carry each arm, so the map is monotone
        by construction and pinned at `(-5, -5)`, `(0, 0)` and `(5, 5)` --
        a compositional vector sums to one, and those three points are what
        the sum buys. The fit therefore keeps the *shape* of the normal
        score transform on each arm while rescaling it to reach the
        anchors, which is the one approximation involved.

        The knots span [-5, 5] and data rarely fills that, so the outermost
        knots of each arm read the same empirical quantile and ask to sit on
        top of one another. `_arm_shares` keeps the last segment of each arm
        at `_OUTERMOST_SHARE` of a uniform share instead, since that segment
        is the slope `backward` extrapolates along and a flat one inverts
        into an answer that leaves the scale entirely.

        Without this the knots keep their uniform partition, which reads
        out as exactly the input grid -- the identity -- so a chain of
        `Rotation` and `Spline` pairs would rotate repeatedly with nothing
        gaussianizing in between, and every rotation after the first sees
        data the previous one already made as independent as it knows how.

        An initialized spline is curved from the first iteration rather
        than after training, which used to matter: `backward` interpolated
        the swapped knots, an approximation good only where the map is
        straight, and the round trip was off by a tenth of a standard
        deviation. It solves the forward polynomial now
        (`MonotonicCubicSpline.invert`), so what is left is set by the
        transform's own conditioning rather than by the inverse.

        See Also
        --------
        Rotation : the usual partner before this one, likewise initialized
            from the data and likewise only as a starting point.
        """
        values = _np.asarray(x, dtype=float)
        if weights is not None:
            weights = _np.asarray(weights, dtype=float).ravel()
        knots = self.x_original.numpy()[:, 0]
        per_arm = (len(knots) - 1) // 2
        for dim in range(values.shape[1]):
            order = _np.argsort(values[:, dim])
            column = values[order, dim]
            if not _np.ptp(column) > 0:
                # nothing to transform, and no CDF worth inverting: leave
                # this column on the uniform partition, i.e. the identity
                continue
            found = _np.searchsorted(column, knots, side="right")
            if weights is None:
                floor = 1.0 / (len(column) + 1.0)
                share = found * floor
            else:
                # the weighted empirical CDF, with the tail floor counted
                # in Kish's effective sample size rather than in rows: a
                # region carried by many light rows is still the sample
                # it weighs, and equal weights reproduce count/(n+1)
                # exactly
                share_w = weights[order]
                cumulative = _np.concatenate([[0.0], _np.cumsum(share_w)])
                effective = cumulative[-1] ** 2 / (share_w ** 2).sum()
                floor = 1.0 / (effective + 1.0)
                share = cumulative[found] / cumulative[-1] \
                    * (effective * floor)
            share = _np.clip(share, floor, 1.0 - floor)
            target = _np.clip(_ndtri(share), -5.0, 5.0)

            # invert `_get_warped_coordinates`, then normalize each arm --
            # which is what enforces the anchors.
            scaled = (target + 5.0) / 5.0
            self.parameters[f"warped_partition_left_{dim}"].set_value(
                _arm_shares(_np.diff(scaled[:per_arm + 1]), outer=0))
            self.parameters[f"warped_partition_right_{dim}"].set_value(
                _arm_shares(_np.diff(scaled[per_arm:]), outer=-1))

        if self.linear_tails:
            self.lower = _tf.constant(_np.nanmin(values, axis=0)[None, :],
                                      _tf.float64)
            self.upper = _tf.constant(_np.nanmax(values, axis=0)[None, :],
                                      _tf.float64)
        return self.forward(_tf.constant(values, _tf.float64))[0]


def _weighted_quantiles(x, q, weights):
    """Per-column weighted quantiles, by the midpoint rule.

    Equal weights land within a sample spacing of `np.quantile`, which is
    all a winsor fence needs; written out because the runtime floor's
    numpy has no weighted quantile of its own.
    """
    x = _np.asarray(x, dtype=float)
    weights = _np.asarray(weights, dtype=float).ravel()
    q = _np.asarray(q, dtype=float)
    out = _np.empty((len(q), x.shape[1]))
    for dim in range(x.shape[1]):
        order = _np.argsort(x[:, dim])
        column = x[order, dim]
        share = weights[order]
        cdf = (_np.cumsum(share) - 0.5 * share) / share.sum()
        out[:, dim] = _np.interp(q, cdf, column)
    return out


class ZScore(_Warping):
    """
    A Warping that simply normalizes the values to z-scores.
    """

    # The quantile band a robust initialization trusts; what lies outside is
    # clipped to the fence before the moments are taken.
    _ROBUST_QUANTILES = (0.01, 0.99)

    _WHOLE_LINE = True
    _AFFINE = True

    def __init__(self, size, mean=None, std=None, robust=False):
        """
        Initializer for ZScore.

        Parameters
        ----------
        size : int
            The number of columns the warping transforms.
        mean : double
            The desired mean of the data.
        std : double
            The desired standard deviation of the data.
        robust : bool
            Whether to initialize from a winsorized copy of the data, so a
            handful of gross outliers cannot set the scale everything else
            is normalized by -- one was measured squashing the genuine
            values into a sliver of a trainable warp's working window. The
            clipped points still count, at the fence, so clean data fits
            the same moments. Meant for the warping under a `Mixture`
            likelihood, whose contamination component expects such values.

        The mean and standard deviation can be computed from the data
        (if omitted) or specified.
        """
        super().__init__()
        self._size_in = size
        self._size_out = size
        self.robust = bool(robust)

        self._add_parameter(
            "mean",
            _gpr.RealParameter(
                _np.zeros([size]),
                _np.zeros([size]) - 1e9,
                _np.zeros([size]) + 1e9
            )
        )
        if mean is not None:
            self.parameters["mean"].set_value(mean)
            # self.parameters["mean"].set_limits(mean - 2*_np.abs(mean),
            #                                    mean + 2*_np.abs(mean))

        self._add_parameter(
            "std",
            _gpr.PositiveParameter(
                _np.ones([size]),
                _np.ones([size]) * 1e-9,
                _np.ones([size]) * 1e9
            )
        )
        if std is not None:
            std = _np.asarray(std, dtype=float)
            self.parameters["std"].set_value(std)
            self.parameters["std"].set_limits(std / 100, std * 10)
        
    def forward(self, x):
        mean = self.parameters["mean"].get_value()[None, :]
        std = self.parameters["std"].get_value()[None, :]
        x = (x - mean) / std
        log_det = _tf.zeros_like(x) - _tf.math.log(std)
        return x, _tf.reduce_sum(log_det, axis=1)
    
    def backward(self, x):
        mean = self.parameters["mean"].get_value()[None, :]
        std = self.parameters["std"].get_value()[None, :]
        # x = _tftools.ensure_rank_2(x)
        return x * std + mean

    def _trusted(self, x, weights=None):
        """The data the initialization believes: winsorized when robust."""
        if not self.robust:
            return x
        if weights is None:
            lo, hi = _np.quantile(x, self._ROBUST_QUANTILES, axis=0)
        else:
            lo, hi = _weighted_quantiles(x, self._ROBUST_QUANTILES, weights)
        return _np.clip(x, lo, hi)

    def initialize(self, x, weights=None, censoring=None):
        fit = self._trusted(x, weights)
        if weights is None:
            mean = _np.mean(fit, axis=0)
            std = _np.std(fit, axis=0)
        else:
            share = _np.asarray(weights, dtype=float).ravel()[:, None]
            fit = _np.asarray(fit, dtype=float)
            mean = (share * fit).sum(axis=0) / share.sum()
            std = _np.sqrt(
                (share * (fit - mean) ** 2).sum(axis=0) / share.sum())
        if censoring is not None:
            # a censored entry is a limit: the moments of a normal fitted
            # with each limit's side scored, column by column
            w = _np.ones(len(fit)) if weights is None \
                else _np.asarray(weights, dtype=float).ravel()
            for i in range(fit.shape[1]):
                side = _np.asarray(censoring, dtype=float)[:, i]
                if _np.any(side != 0):
                    _, mean[i], std[i] = _censored_normal(
                        _np.asarray(fit, dtype=float)[:, i], w / w.sum(),
                        side)
        # a column with no spread -- a part that is the whole in every row
        # where it is present, a category read as a mass fraction -- has
        # nothing to scale by: it counts as a standard deviation of one.
        # No spread is read against the column's size, since a constant
        # put through the warpings before comes back scattered at rounding
        std = _np.where(std > 1e-10 * _np.maximum(_np.abs(mean), 1.0),
                        std, 1.0)

        if not self.parameters["mean"].fixed:
            self.parameters["mean"].set_value(mean)
            self.parameters["mean"].set_limits(mean - 3 * std, mean + 3 * std)

        if not self.parameters["std"].fixed:
            self.parameters["std"].set_value(std)
            self.parameters["std"].set_limits(std / 100, std * 10)
        return super().initialize(x, weights)


class Center(ZScore):
    """
    A Warping that simply centers the data.
    """

    def __init__(self, size, mean=None):
        """
        Initializer for Center.

        The mean can be computed from the data (if omitted) or specified.

        Parameters
        ----------
        size : int
            The number of columns the warping transforms.
        mean : double
            The desired mean of the data.
        """
        super().__init__(size, mean, std=_np.ones(size))
        self.parameters['std'].fix()

    def initialize(self, x, weights=None):
        mean = _np.mean(x, axis=0)
        if not self.parameters["mean"].fixed:
            self.parameters["mean"].set_value(mean)
        return super().initialize(x, weights)


class Softplus(_Warping):
    """
    Transforms the data using the inverse of the softplus function. 
    All the data must be positive.
    """
    def __init__(self, size, shift=1e-6):
        """
        Initializer for Softplus.

        Parameters
        ----------
        size : int
            The number of columns the warping transforms.
        shift : float
            A positive value to add to the data. Use it if you have zeros.
        """
        super().__init__()
        self._size_in = size
        self._size_out = size

        if shift <= 0:
            raise ValueError("shift must be positive")
        self.shift = shift

    # computation only for x < 50.0 to avoid overflow
    def forward(self, x):
        # x = _tftools.ensure_rank_2(x)
        x_s = x + self.shift
        x_warp = _tf.where(_tf.greater(x_s, 50.0),
                           x_s,
                           _tf.math.log(_tf.math.expm1(x_s))
                           )
        # x_warp = _tf.where(_tf.math.is_nan(x), x, x_warp)

        log_det = _tf.where(_tf.greater(x_s, 50.0),
                            _tf.ones_like(x_s),
                            # 1 / (- _tf.math.expm1(-x_warp))
                            _tf.math.exp(x_s) / _tf.math.expm1(x_s)
                            )
        log_det = _tf.reduce_sum(_tf.math.log(log_det), axis=1)
        return x_warp, log_det

    def initialize(self, x, weights=None):
        _check_domain(self, x, lower=-self.shift)
        return super().initialize(x, weights)
    
    def backward(self, x):
        # x = _tftools.ensure_rank_2(x)
        x_back = _tf.where(_tf.greater(x, 50.0),
                           x,
                           _tf.math.log1p(_tf.math.exp(x)))
        return x_back


class Log(_Warping):
    """
    Log-scale warping.

    Forward function: log
    Backward function: exp

    With `linear_tails`, above the largest value it was initialized on the
    map continues along its tangent there, so the way back grows linearly
    beyond the data rather than exponentially.
    """
    # the data's largest value per column, where `linear_tails` turns the
    # map straight; set by `initialize` and kept by a save
    _SAVED_STATE = ("upper",)
    # on by default since 0.10.16; a save made before then was built off
    _CHANGED_DEFAULTS = {"linear_tails": False}

    def __init__(self, size, shift=1e-6, linear_tails=True):
        """
        Initializer for Log.

        Parameters
        ----------
        size : int
            The number of columns the warping transforms.
        shift : float
            A positive value to add to the data. Use it if you have zeros.
        linear_tails : bool
            Whether to continue the map along its tangent above the largest
            value it was initialized on (the default). Training is unchanged, every
            datum lying below that value; a latent draw beyond the data
            then comes back a linear distance past the data's maximum
            instead of an exponential one.
        """
        super().__init__()
        self._size_in = size
        self._size_out = size

        if shift <= 0:
            raise ValueError("shift must be positive")
        self.shift = shift
        self.linear_tails = bool(linear_tails)
        self.upper = None

    def _tangent(self):
        """The largest datum and the logarithm there, or None."""
        if not self.linear_tails or self.upper is None:
            return None
        upper = _tf.cast(_tf.reshape(self.upper, [1, -1]), _tf.float64)
        return upper, _tf.math.log(upper + self.shift)

    def forward(self, x):
        tangent = self._tangent()
        x_in = x if tangent is None else _tf.minimum(x, tangent[0])
        x_warp = _tf.math.log(x_in + self.shift)
        # the derivative is 1 / (x + shift); what goes out is its log, as
        # everywhere else, so that a chain can add its links together
        log_slope = - _tf.math.log(x_in + self.shift)
        if tangent is not None:
            upper, at = tangent
            above = x > upper
            x_warp = _tf.where(above, at + (x - upper) * _tf.exp(-at),
                               x_warp)
            log_slope = _tf.where(above, -at + 0.0 * x, log_slope)
        log_det = _tf.reduce_sum(log_slope, axis=1)
        return x_warp, log_det

    def initialize(self, x, weights=None):
        _check_domain(self, x, lower=-self.shift)
        if self.linear_tails:
            self.upper = _tf.constant(
                _np.nanmax(_np.asarray(x, dtype=float), axis=0)[None, :],
                _tf.float64)
        return super().initialize(x, weights)

    def backward(self, x):
        tangent = self._tangent()
        if tangent is None:
            return _tf.math.exp(x)
        _, at = tangent
        # the exponential is taken only up to the tangent point, so that a
        # draw far above it costs neither an overflow nor a NaN gradient
        return _tf.where(x > at, _tf.exp(at) * (1.0 + x - at),
                         _tf.exp(_tf.minimum(x, at)))


class Scale(ZScore):
    """Linear scaling, assuming a mean of zero.

    Divides each column by a scale and subtracts nothing, so zero stays
    zero. Initialized from the data's range.

    Parameters
    ----------
    size : int
        The number of columns the warping transforms.
    scale : float
        The scale each column is divided by until the warping is
        initialized from data.
    """
    def __init__(self, size, scale=1):
        super().__init__(
            size,
            mean=_np.full([size], -1e-6),
            std=_np.full([size], scale)
        )
        self.parameters["mean"].fix()

    def initialize(self, x, weights=None):
        sc = _np.max(x, axis=0) - _np.min(x, axis=0) + 1e-6
        if not self.parameters["std"].fixed:
            self.parameters["std"].set_value(sc)
        x, _ = self.forward(x)
        return x

    def backward(self, x):
        std = self.parameters["std"].get_value()[None, :]
        return x * std


def _censored_normal(z, w, side):
    """The weighted Gaussian fit of a column some of whose entries are
    censored: `(log-likelihood, mean, sd)`.

    An entry with `side` 0 is a value; -1 says the value lies below the
    number held, +1 above it, and scores the probability of that side.
    Maximized over the mean and the log of the sd from the values' moments.
    """
    values = side == 0
    sign = _np.where(side < 0, 1.0, -1.0)

    def nll(p):
        mean, sd = p[0], _np.exp(p[1])
        r = (z - mean) / sd
        dens = _np.where(values, -0.5 * r ** 2 - p[1],
                         _sp.log_ndtr(sign * r))
        return -(w * dens).sum()

    centre = (w[values] * z[values]).sum() / w[values].sum()
    spread = _np.sqrt((w[values] * (z[values] - centre) ** 2).sum()
                      / w[values].sum())
    fit = _so.minimize(nll, [centre, _np.log(spread or 1.0)],
                       method="Nelder-Mead",
                       options={"xatol": 1e-8, "fatol": 1e-10})
    return -fit.fun, fit.x[0], float(_np.exp(fit.x[1]))


def _profile_start(x, weights, candidates, transform, log_jacobian,
                   side=None):
    """The candidate that makes a transformed column most Gaussian.

    Box and Cox's criterion: the Gaussian log-likelihood of the transformed
    values with their mean and variance profiled out, plus the log-Jacobian
    of the transform -- on declustering weights where given. Every
    parametric link below takes its data-dependent start from it; training
    refines the value from there.

    With `side` (a censoring code per value: -1 below the number held, +1
    above it) the censored entries score the probability of their side of
    the transformed limit and carry no Jacobian, so the start reads the
    whole column; started on the values alone, a column censored at its
    median looks like its upper half and the start lands on a bound
    training does not leave (`docs/censoring-and-em.md`, E1). The
    transform must keep the order.
    """
    x = _np.asarray(x, dtype=float).ravel()
    w = _np.ones_like(x) if weights is None \
        else _np.asarray(weights, dtype=float).ravel()
    w = w / w.sum()
    censored = side is not None and _np.any(_np.asarray(side) != 0)
    if censored:
        side = _np.asarray(side, dtype=float).ravel()
    best, best_value = candidates[0], -_np.inf
    for candidate in candidates:
        with _np.errstate(all="ignore"):
            z = transform(x, candidate)
            jac = log_jacobian(x, candidate)
        if not (_np.all(_np.isfinite(z)) and _np.all(_np.isfinite(jac))):
            continue
        if censored:
            value = _censored_normal(z, w, side)[0] \
                + (w * _np.where(side == 0, jac, 0.0)).sum()
            if not _np.isfinite(value):
                continue
        else:
            mean = (w * z).sum()
            var = (w * (z - mean) ** 2).sum()
            if not var > 0:
                continue
            value = -0.5 * _np.log(var) + (w * jac).sum()
        if value > best_value:
            best, best_value = candidate, value
    return best


def _initialize_link(link, x, weights=None, censoring=None):
    """`link.initialize` on rows some of whose entries may be censored.

    A link whose start reads censoring codes (`censoring` in its
    `initialize`) gets them; any other starts from the rows with nothing
    censored, as it always did. Returns every row transformed, a censored
    entry's limit with it, which is what the next link of a chain starts
    from: an elementwise link keeps the order, so a limit stays a limit
    on the same side. Past a link that mixes the columns it does not, and
    only the uncensored rows go on, with no codes.
    """
    x = _np.asarray(x, dtype=float)
    if censoring is None or not _np.any(_np.asarray(censoring) != 0):
        return link.initialize(x, weights)
    censoring = _np.asarray(censoring, dtype=float)
    if "censoring" in _inspect.signature(link.initialize).parameters:
        out = link.initialize(x, weights, censoring=censoring)
    else:
        clean = ~_np.any(censoring != 0, axis=1)
        link.initialize(x[clean],
                        None if weights is None else weights[clean])
        out = link.forward(x)[0]
    return _np.asarray(out, dtype=float)


def _power_np(u, lam):
    return u if abs(lam) < 1e-8 else _np.expm1(lam * u) / lam


def _log_cosh(a):
    """`log(cosh(a))` without overflow: `|a| - log 2 + log1p(exp(-2|a|))`."""
    a = _tf.abs(a)
    return a - _np.log(2.0) + _tf.math.log1p(_tf.exp(-2.0 * a))


class BoxCox(_Warping):
    """
    Box-Cox power transform with a trainable exponent.

    Maps ``x`` to ``((x + shift)**λ - 1) / λ``, the logarithm at ``λ = 0``,
    with one exponent per component. The exponent starts at the value that
    makes the column most Gaussian -- the profile likelihood of Box and Cox
    -- and trains with the model. For positive data it is the power link
    between the logarithm and the identity, and its inverse is a root
    rather than an exponential, which is what keeps a latent draw in the
    tail from blowing up the way `Log.backward` does.

    Parameters
    ----------
    size
        Number of components.
    shift
        A positive value added to the data before the power, which gives a
        zero a logarithm. Where the data hold zeros it wants the order of
        their smallest positive value: a zero shifted by far less sits so
        far down the logarithm that the zeros alone pull the exponent
        toward it, and the inverse steepens with it. `None` has
        `initialize` find it, per component: the smallest positive value
        of a column that holds zeros, and a negligible ``1e-6`` on one
        that does not.
    exponent
        The starting exponent, one value or one per component;
        `initialize` replaces it.
    linear_tails
        Whether to continue the map along its tangent above the largest
        value it was initialized on (the default). Training is unchanged, every datum
        lying below that value, and the tangent follows the exponent as it
        trains; a latent draw beyond the data then comes back a linear
        distance past the data's maximum instead of a power of it -- an
        exponential one at the exponent zero, where the transform is the
        logarithm.

    Notes
    -----
    The shift is not profiled with the exponent, as the two-parameter
    Box-Cox would: with zeros in the data the profile likelihood grows
    without bound as the shift goes to zero, each zero adding
    ``(λ - 1) log(shift)`` to the Jacobian, so it would always choose the
    smallest shift on offer.

    The exponent is kept in ``[0, 2]``. A zero maps to
    ``(shift**λ - 1) / λ``, and a latent draw below that comes back as
    zero: its pre-image lies under zero, and past ``-1/λ`` there is none at
    all, so `backward` never returns a negative value whatever the shift.
    A negative exponent bounds the transformed values *above*, and
    the inverse then blows up toward that bound -- measured on Jura at 826
    times the data's maximum on tail draws, with the mean prediction
    destroyed in one arm -- so negative exponents are not offered.

    References
    ----------
    Box, G. E. P., & Cox, D. R. (1964). An analysis of transformations.
    *Journal of the Royal Statistical Society: Series B*, 26(2), 211-252.
    """
    _EXPONENT_LIMITS = (0.0, 2.0)
    _GRID = _np.linspace(0.0, 2.0, 81)
    # the data's largest value per column, where `linear_tails` turns the
    # map straight; set by `initialize` and kept by a save
    _SAVED_STATE = ("upper",)
    # on by default since 0.10.16; a save made before then was built off
    _CHANGED_DEFAULTS = {"linear_tails": False}

    def __init__(self, size, shift=1e-6, exponent=1.0, linear_tails=True):
        super().__init__()
        self.linear_tails = bool(linear_tails)
        self.upper = None
        self._size_in = size
        self._size_out = size
        if shift is not None and shift <= 0:
            raise ValueError("shift must be positive")
        self.shift = None if shift is None else float(shift)
        low, high = self._EXPONENT_LIMITS
        self._add_parameter("exponent", _gpr.RealParameter(
            _np.broadcast_to(_np.asarray(exponent, dtype=float), [size]).copy(),
            _np.full([size], low), _np.full([size], high)))
        if shift is None:
            # found by `initialize`; a fixed parameter so a save records it,
            # registered only here so the float path keeps its slots
            self._add_parameter("shift", _gpr.RealParameter(
                _np.full([size], 1e-6), _np.full([size], 1e-300),
                _np.full([size], 1e300), fixed=True))

    def _shift(self):
        if self.shift is not None:
            return self.shift
        return self.parameters["shift"].get_value()[None, :]

    @staticmethod
    def _power(u, lam):
        """`(exp(λ u) - 1) / λ`, and `u` at `λ = 0`; every branch finite,
        so the `where` differentiates cleanly. Near zero the series to
        first order in `λ`, whose value is `u` at zero and whose derivative
        in `λ` is the power's own (`u² / 2`): a branch without `λ` in it
        left an exponent started at zero with no gradient, and the slope
        `exp(λ u)` with none in `λ` either."""
        small = _tf.abs(lam) < 1e-8
        safe = _tf.where(small, _tf.ones_like(lam), lam)
        return _tf.where(small, u + 0.5 * lam * u ** 2,
                         _tf.math.expm1(safe * u) / safe)

    @staticmethod
    def _root(y, lam):
        """The inverse of `_power`: `log(1 + λ y) / λ`, and `y` at `λ = 0`,
        the argument floored where a draw has no pre-image."""
        small = _tf.abs(lam) < 1e-8
        safe = _tf.where(small, _tf.ones_like(lam), lam)
        inner = _tf.maximum(1.0 + safe * y, 1e-12)
        return _tf.where(small, y, _tf.math.log(inner) / safe)

    def _tangent(self, lam):
        """The largest datum, the transform there and its slope, or None."""
        if not self.linear_tails or self.upper is None:
            return None
        upper = _tf.cast(_tf.reshape(self.upper, [1, -1]), _tf.float64)
        u = _tf.math.log(upper + self._shift())
        # d/dx ((x + shift)**λ - 1) / λ = (x + shift)**(λ - 1)
        return upper, self._power(u, lam), _tf.exp((lam - 1.0) * u)

    def forward(self, x):
        lam = self.parameters["exponent"].get_value()[None, :]
        tangent = self._tangent(lam)
        # the power is taken only up to the tangent point, which keeps its
        # branch finite and its gradient clean where it is not used
        x_in = x if tangent is None else _tf.minimum(x, tangent[0])
        u = _tf.math.log(x_in + self._shift())
        warped, log_slope = self._power(u, lam), (lam - 1.0) * u
        if tangent is not None:
            upper, at, slope = tangent
            above = x > upper
            warped = _tf.where(above, at + (x - upper) * slope, warped)
            log_slope = _tf.where(above, _tf.math.log(slope) + 0.0 * x,
                                  log_slope)
        return warped, _tf.reduce_sum(log_slope, axis=1)

    def backward(self, x):
        lam = self.parameters["exponent"].get_value()[None, :]
        tangent = self._tangent(lam)
        x_in = x if tangent is None else _tf.minimum(x, tangent[1])
        # a draw under zero's own image has its pre-image under zero, down
        # to minus the shift: a zero grade, as the floor past -1/λ is
        back = _tf.maximum(_tf.exp(self._root(x_in, lam)) - self._shift(),
                           0.0)
        if tangent is None:
            return back
        upper, at, slope = tangent
        return _tf.where(x > at, upper + (x - at) / slope, back)

    def initialize(self, x, weights=None, censoring=None):
        x = _np.asarray(x, dtype=float)
        if self.shift is None:
            shifts = []
            for i in range(self.size_in):
                column = x[:, i]
                positive = column[column > 0]
                shifts.append(positive.min() if _np.any(column == 0)
                              and positive.size else 1e-6)
            self.parameters["shift"].set_value(_np.array(shifts))
        else:
            shifts = [self.shift] * self.size_in
        _check_domain(self, x, lower=-_np.array(shifts))
        starts = [
            _profile_start(
                x[:, i], weights, self._GRID,
                lambda v, c, s=shift: _power_np(_np.log(v + s), c),
                lambda v, c, s=shift: (c - 1.0) * _np.log(v + s),
                side=None if censoring is None else censoring[:, i])
            for i, shift in enumerate(shifts)]
        if not self.parameters["exponent"].fixed:
            self.parameters["exponent"].set_value(_np.array(starts))
        if self.linear_tails:
            self.upper = _tf.constant(_np.nanmax(x, axis=0)[None, :],
                                      _tf.float64)
        return super().initialize(x, weights)


class YeoJohnson(_Warping):
    """
    Yeo-Johnson power transform with a trainable exponent.

    Box-Cox extended to the whole real line: the power ``λ`` acts on
    ``1 + x`` for ``x >= 0`` and the power ``2 - λ`` on ``1 - x`` for
    ``x < 0``, so the map is smooth through zero, the identity at
    ``λ = 1``, and needs no shift. One exponent per component, started at
    the most Gaussian value by the profile likelihood and trained with the
    model. The link for a centred or residual column, where `BoxCox`
    cannot go.

    Parameters
    ----------
    size
        Number of components.
    exponent
        The starting exponent, one value or one per component;
        `initialize` replaces it.

    Notes
    -----
    The exponent is kept in ``[0, 2]``, where both powers are non-negative
    and the inverse is defined for every real value. Outside it one side
    of the map is bounded and its inverse blows up toward the bound, the
    hazard `BoxCox` documents.

    References
    ----------
    Yeo, I.-K., & Johnson, R. A. (2000). A new family of power
    transformations to improve normality or symmetry. *Biometrika*, 87(4),
    954-959.
    """
    _EXPONENT_LIMITS = (0.0, 2.0)
    _GRID = _np.linspace(0.0, 2.0, 81)

    _WHOLE_LINE = True

    def __init__(self, size, exponent=1.0):
        super().__init__()
        self._size_in = size
        self._size_out = size
        low, high = self._EXPONENT_LIMITS
        self._add_parameter("exponent", _gpr.RealParameter(
            _np.broadcast_to(_np.asarray(exponent, dtype=float), [size]).copy(),
            _np.full([size], low), _np.full([size], high)))

    def forward(self, x):
        lam = self.parameters["exponent"].get_value()[None, :]
        # each branch sees only its own side, so the unselected one stays
        # finite and the `where` differentiates cleanly
        up = _tf.math.log1p(_tf.maximum(x, 0.0))
        down = _tf.math.log1p(_tf.maximum(-x, 0.0))
        positive = x >= 0.0
        warped = _tf.where(positive, BoxCox._power(up, lam),
                           -BoxCox._power(down, 2.0 - lam))
        log_det = _tf.reduce_sum(
            _tf.where(positive, (lam - 1.0) * up, (1.0 - lam) * down), axis=1)
        return warped, log_det

    def backward(self, x):
        lam = self.parameters["exponent"].get_value()[None, :]
        up = _tf.maximum(x, 0.0)
        down = _tf.maximum(-x, 0.0)
        return _tf.where(x >= 0.0,
                         _tf.math.expm1(BoxCox._root(up, lam)),
                         -_tf.math.expm1(BoxCox._root(down, 2.0 - lam)))

    @staticmethod
    def _forward_np(v, c):
        return _np.where(v >= 0, _power_np(_np.log1p(_np.maximum(v, 0)), c),
                         -_power_np(_np.log1p(_np.maximum(-v, 0)), 2.0 - c))

    @staticmethod
    def _log_jacobian_np(v, c):
        return _np.where(v >= 0, (c - 1.0) * _np.log1p(_np.maximum(v, 0)),
                         (1.0 - c) * _np.log1p(_np.maximum(-v, 0)))

    def initialize(self, x, weights=None, censoring=None):
        x = _np.asarray(x, dtype=float)
        starts = [
            _profile_start(x[:, i], weights, self._GRID,
                           self._forward_np, self._log_jacobian_np,
                           side=None if censoring is None
                           else censoring[:, i])
            for i in range(self.size_in)]
        if not self.parameters["exponent"].fixed:
            self.parameters["exponent"].set_value(_np.array(starts))
        return super().initialize(x, weights)


class Arcsinh(_Warping):
    """
    Inverse hyperbolic sine warping, with a trainable scale.

    Maps ``x`` to ``asinh(x / scale)``: the identity for values small
    against the scale, the logarithm of ``2 |x| / scale`` far from it, on
    both sides of zero. Tolerates zeros and negatives with no shift, which
    is what recommends it over `Log` for a variable that is skewed but not
    strictly positive. The scale starts at the value that makes the column
    most Gaussian and trains with the model.

    Parameters
    ----------
    size
        Number of components.
    scale
        The starting scale, one value or one per component; `initialize`
        replaces it.

    References
    ----------
    Johnson, N. L. (1949). Systems of frequency curves generated by methods
    of translation. *Biometrika*, 36(1-2), 149-176.

    Burbidge, J. B., Magee, L., & Robb, A. L. (1988). Alternative
    transformations to handle extreme values of the dependent variable.
    *Journal of the American Statistical Association*, 83(401), 123-127.
    """
    _WHOLE_LINE = True

    def __init__(self, size, scale=1.0):
        super().__init__()
        self._size_in = size
        self._size_out = size
        self._add_parameter("scale", _gpr.PositiveParameter(
            _np.broadcast_to(_np.asarray(scale, dtype=float), [size]).copy(),
            _np.full([size], 1e-9), _np.full([size], 1e9)))

    def forward(self, x):
        scale = self.parameters["scale"].get_value()[None, :]
        log_det = -0.5 * _tf.reduce_sum(_tf.math.log(x ** 2 + scale ** 2), axis=1)
        return _tf.asinh(x / scale), log_det

    def backward(self, x):
        scale = self.parameters["scale"].get_value()[None, :]
        return scale * _tf.sinh(x)

    def initialize(self, x, weights=None, censoring=None):
        x = _np.asarray(x, dtype=float)
        starts = []
        for i in range(self.size_in):
            spread = float(_np.std(x[:, i])) or 1.0
            starts.append(_profile_start(
                x[:, i], weights, spread * _np.logspace(-2.0, 2.0, 81),
                lambda v, c: _np.arcsinh(v / c),
                lambda v, c: -0.5 * _np.log(v ** 2 + c ** 2),
                side=None if censoring is None else censoring[:, i]))
        if not self.parameters["scale"].fixed:
            self.parameters["scale"].set_value(_np.array(starts))
        return super().initialize(x, weights)


class SinhArcsinh(_Warping):
    """
    Sinh-arcsinh warping, with trainable skewness and tail weight.

    Maps ``x`` to ``sinh(δ asinh(x) - ε)``: ``ε`` skews the distribution,
    ``δ`` sets its tail weight (below one heavier than the Gaussian, above
    one lighter), and ``ε = 0, δ = 1`` is the identity. The inverse is
    closed form, ``sinh((asinh(z) + ε) / δ)``. Meant for a column already
    centred and scaled, as by `ZScore`: the curvature of the map sits at
    unit scale. The two parameters start at the values that make the
    column most Gaussian and train with the model. Between them they cover
    what `Arcsinh` and Johnson's S_U system do.

    Parameters
    ----------
    size
        Number of components.
    skewness
        The starting ``ε``, one value or one per component; `initialize`
        replaces it.
    tailweight
        The starting ``δ``, likewise.

    References
    ----------
    Jones, M. C., & Pewsey, A. (2009). Sinh-arcsinh distributions.
    *Biometrika*, 96(4), 761-780.
    """
    _SKEW_GRID = _np.linspace(-2.0, 2.0, 21)
    _TAIL_GRID = _np.logspace(_np.log10(0.25), _np.log10(4.0), 21)

    _WHOLE_LINE = True

    def __init__(self, size, skewness=0.0, tailweight=1.0):
        super().__init__()
        self._size_in = size
        self._size_out = size
        self._add_parameter("skewness", _gpr.RealParameter(
            _np.broadcast_to(_np.asarray(skewness, dtype=float), [size]).copy(),
            _np.full([size], -3.0), _np.full([size], 3.0)))
        self._add_parameter("tailweight", _gpr.PositiveParameter(
            _np.broadcast_to(_np.asarray(tailweight, dtype=float), [size]).copy(),
            _np.full([size], 0.1), _np.full([size], 10.0)))

    def forward(self, x):
        skew = self.parameters["skewness"].get_value()[None, :]
        tail = self.parameters["tailweight"].get_value()[None, :]
        inner = tail * _tf.asinh(x) - skew
        log_det = _tf.reduce_sum(
            _tf.math.log(tail) + _log_cosh(inner)
            - 0.5 * _tf.math.log1p(x ** 2), axis=1)
        return _tf.sinh(inner), log_det

    def backward(self, x):
        skew = self.parameters["skewness"].get_value()[None, :]
        tail = self.parameters["tailweight"].get_value()[None, :]
        return _tf.sinh((_tf.asinh(x) + skew) / tail)

    @staticmethod
    def _forward_np(v, c):
        skew, tail = c
        return _np.sinh(tail * _np.arcsinh(v) - skew)

    @staticmethod
    def _log_jacobian_np(v, c):
        skew, tail = c
        inner = _np.abs(tail * _np.arcsinh(v) - skew)
        return (_np.log(tail) + inner - _np.log(2.0) + _np.log1p(_np.exp(-2.0 * inner))
                - 0.5 * _np.log1p(v ** 2))

    def initialize(self, x, weights=None, censoring=None):
        x = _np.asarray(x, dtype=float)
        candidates = [(e, d) for e in self._SKEW_GRID for d in self._TAIL_GRID]
        starts = [
            _profile_start(x[:, i], weights, candidates,
                           self._forward_np, self._log_jacobian_np,
                           side=None if censoring is None
                           else censoring[:, i])
            for i in range(self.size_in)]
        if not self.parameters["skewness"].fixed:
            self.parameters["skewness"].set_value(
                _np.array([s for s, _ in starts]))
        if not self.parameters["tailweight"].fixed:
            self.parameters["tailweight"].set_value(
                _np.array([t for _, t in starts]))
        return super().initialize(x, weights)


class ChainedWarping(_Warping):
    """
    Chains multiple Warping objects.

    Applies the warpings in order on the way into the model and in reverse
    on the way out, the width each gives out being the width the next takes
    in. Each link is initialized on the data as the links before it leave
    them.
    """
    def __init__(self, *warpings):
        """

        Parameters
        ----------
        warpings : list
            List with Warping objects to apply in sequence.
        """
        super().__init__()
        self.warpings = list(warpings)
        for wp in warpings:
            self._register(wp)

        for i in range(len(self.warpings) - 1):
            size_out = self.warpings[i].size_out
            size_in = self.warpings[i + 1].size_in
            if size_out != size_in:
                raise ValueError(
                    f'Chained warping dimension mismatch at position {i}: {size_out} != {size_in}'
                )
        self._size_in = self.warpings[0].size_in
        self._size_out = self.warpings[-1].size_out

    @property
    def elementwise(self):
        """A chain is elementwise only if every link is.

        One mixing link is enough to spread a component over the others, and
        everything applied after it sees the mixture.
        """
        return all(wp.elementwise for wp in self.warpings)

    def refresh(self):
        for wp in self.warpings:
            wp.refresh()

    def forward(self, x):
        # log-determinants add along a chain, so the accumulator starts at
        # zero; `ones_like` seeded it with the column count until 0.6.5,
        # which offset every chained warping's value by its own width
        d = _tf.reduce_sum(_tf.zeros_like(x, dtype=_tf.float64), axis=1)
        for wp in self.warpings:
            x, log_d = wp.forward(x)
            d = d + log_d
        return x, d

    def backward(self, x):
        warping_rev = self.warpings.copy()
        warping_rev.reverse()
        for wp in warping_rev:
            x = wp.backward(x)
        return x

    def initialize(self, x, weights=None, censoring=None):
        for wp in self.warpings:
            x = _initialize_link(wp, x, weights, censoring)
            if censoring is not None and not wp.elementwise:
                # a limit means nothing past a link that mixes the columns
                clean = ~_np.any(_np.asarray(censoring) != 0, axis=1)
                x, censoring = x[clean], None
                weights = None if weights is None \
                    else _np.asarray(weights)[clean]
        return x


class Sigmoid(_Warping):
    """
    Sigmoid warping, for values constrained to the ]0, 1[ interval.

    Forward function: inverse sigmoid
    Backward function: sigmoid
    """

    def __init__(self, size, shift=1e-6):
        """
        Initializer for Sigmoid.

        Parameters
        ----------
        size : int
            The number of columns the warping transforms.
        shift : float
            A positive value to ensure the data is constrained to the ]0, 1[ interval.
        """
        super().__init__()
        self._size_in = size
        self._size_out = size

        if shift <= 0:
            raise ValueError("shift must be positive")
        self.shift = shift

    def forward(self, x):
        x = x * (1 - 2 * self.shift) + self.shift
        x_warp = - _tf.math.log(1 / x - 1)
        log_det = _tf.reduce_sum(- _tf.math.log(x - x**2), axis=1)
        return x_warp, log_det

    def initialize(self, x, weights=None):
        # the shift squeezes [0, 1] inside the open interval
        _check_domain(self, x, lower=0.0, upper=1.0, closed=True)
        return super().initialize(x, weights)

    def backward(self, x):
        return 1 / (1 + _tf.math.exp(-x))


class _ContinuousFlow(_Warping):
    """What the continuous flows share: time knots, the solver, both
    integration directions and the sweep contract.

    A subclass owns one representation of the velocity field -- its
    parameters, `refresh` (which settles the field into `_state`, a dict
    of tensors), `_field` and `_field_and_divergence`. The settled state
    rides the solver's `constants` rather than the closure: the adjoint
    computes gradients for the state being integrated, for Variables read
    inside the field and for `constants`, but a tensor merely captured is
    cut -- which silently detached the field's weights from training when
    this was first written the obvious way.

    `forward` and `backward` deliberately do not refresh themselves: the
    likelihood calls `refresh()` once per entry point, where the old
    per-invocation refresh was most of the flow's measured cost.
    """

    # what `refresh` settles the field into; None until it has
    _state: "dict | None"

    _mixes = True

    def __init__(self, size, n_steps=10, rtol=1e-6):
        super().__init__()
        self._size_in = size
        self._size_out = size
        self.n_knots = n_steps
        self.rtol = float(rtol)
        self._solver = _tfp.math.ode.DormandPrince(
            rtol=self.rtol, atol=self.rtol * 1e-2)
        self.knots = _tf.constant(
            _np.linspace(0.0, 1.0, n_steps), _tf.float64)
        self._state = None

        self._add_parameter(
            'rng_time', _gpr.PositiveParameter(1.0, 0.1, 10.0)
        )

    def _time_cross(self, t):
        """`k_time(t, knots)`, `[n_knots]` for a scalar `t`."""
        rng = self.parameters['rng_time'].get_value()
        dif = (t - self.knots) / rng
        return _tf.exp(-3.0 * dif ** 2)

    def _time_cholesky(self):
        knot_col = self.knots[:, None]
        rng = self.parameters['rng_time'].get_value()
        dif = _tftools.pairwise_dist(knot_col, knot_col) / rng
        cov = _tf.exp(-3.0 * dif ** 2)
        return _tf.linalg.cholesky(
            cov + _tf.eye(self.n_knots, dtype=_tf.float64) * 1e-6)

    def refresh(self):
        raise NotImplementedError

    def _field(self, x, t, **state):
        raise NotImplementedError

    def _field_and_divergence(self, x, t, **state):
        raise NotImplementedError

    def _settled(self):
        if self._state is None:
            raise RuntimeError(
                "the flow's field is not settled: call refresh() first "
                "(the likelihood does this once per entry point)")
        return self._state

    def forward(self, x):
        state = self._settled()
        x = _tf.convert_to_tensor(x, _tf.float64)
        augmented = _tf.concat(
            [x, _tf.zeros([_tf.shape(x)[0], 1], _tf.float64)], axis=1)

        def ode_fn(t, y, **state):
            field, divergence = self._field_and_divergence(
                y[:, :self.size_in], t, **state)
            return _tf.concat([field, divergence[:, None]], axis=1)

        out = self._solver.solve(
            ode_fn, 0.0, augmented, solution_times=[1.0],
            constants=state).states[0]
        return out[:, :self.size_in], out[:, self.size_in]

    def backward(self, x):
        state = self._settled()
        x = _tf.convert_to_tensor(x, _tf.float64)

        # the same settled field, time reversed: the round trip misses by
        # the solver tolerance, not by a scheme mismatch
        def ode_fn(t, y, **state):
            return -self._field(y, 1.0 - t, **state)

        return self._solver.solve(
            ode_fn, 0.0, x, solution_times=[1.0],
            constants=state).states[0]

    def flow_history(self, x):
        """The trajectory at the knot times, for inspection."""
        self.refresh()
        x = _tf.convert_to_tensor(x, _tf.float64)

        def ode_fn(t, y, **state):
            return self._field(y, t, **state)

        times = _np.linspace(0.0, 1.0, self.n_knots + 1)[1:]
        states = self._solver.solve(
            ode_fn, 0.0, x, solution_times=times,
            constants=self._settled()).states
        return [_np.asarray(x)] + [_np.asarray(s) for s in states]

    def initialize(self, x, weights=None):
        """Settles the field and passes the data through.

        Nothing here is data-dependent -- the field's geometry is fixed by
        construction -- so unlike every other data-dependent start this
        one only exists to hand the next link what the chain threads.
        """
        self.refresh()
        x, _ = self.forward(x)
        return x


class ContinuousNormalizingFlow(_ContinuousFlow):
    """A continuous-time flow on a fixed, separable space-time field.

    The velocity field is a deterministic Gaussian-kernel interpolant over
    anchors that never move: Sobol points covering the `[-5, 5]` box (the
    chain leads with a `ZScore`, so the flow sees whitened units) crossed
    with regular time knots on `[0, 1]`, the covariance factorizing as
    `K_space (x) K_time`. `refresh` settles the field with one Cholesky per
    factor; `forward` then integrates the augmented state `(x, log_det)`
    with an adaptive Dormand-Prince solver, and `backward` integrates the
    *same* field with time reversed, so the round trip is exact to the
    solver tolerance rather than to a scheme mismatch. The divergence
    driving the log-determinant is analytic -- the derivative of the
    spatial kernel factor -- and the map decays to the identity away from
    the box, so nothing steep ever reaches the tails.
    """

    # Built by `refresh` rather than by the constructor, which starts them
    # at None: the declarations say what they become, so the methods that
    # read them are not read as indexing None.
    alpha: "_tf.Tensor | None"
    chol_space: "_tf.Tensor | None"
    chol_time: "_tf.Tensor | None"

    def __init__(self, size, inducing_points=20, n_steps=10, step=0.01,
                 rtol=1e-6):
        """
        Initializer for ContinuousNormalizingFlow.

        Parameters
        ----------
        size
            Number of components. The flow exists to mix them; a single
            component is `Spline`'s job.
        inducing_points
            Number of spatial anchors -- Sobol points covering the
            `[-5, 5]` box, fixed by construction.
        n_steps
            Number of time knots of the field over `[0, 1]`.
        step
            Accepted so saves from versions before 0.6.9 replay, and
            ignored: the integration interval is fixed at `[0, 1]` and the
            amplitude parameter carries the scale.
        rtol
            Relative tolerance of the solver, shared by both directions
            and by the log-determinant.
        """
        super().__init__(size, n_steps=n_steps, rtol=rtol)
        self.n_ip = inducing_points

        # fixed by construction: deterministic Sobol coverage of the box,
        # so there is nothing data-dependent to persist and nothing for
        # `initialize` to place. The generator is local on purpose -- the
        # anchors are geometry, not a draw the package seed should move
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            unit = _rnd.sobol_engine(
                size, _np.random.default_rng(0)).random(inducing_points)
        self.anchors = _tf.constant((unit - 0.5) * 10.0, _tf.float64)

        self.alpha = None
        self.chol_space = None
        self.chol_time = None

        self._add_parameter(
            'alpha_white',
            _gpr.RealParameter(
                _rnd.rng().normal(
                    scale=1e-2, size=[inducing_points, size, n_steps]),
                _np.full([inducing_points, size, n_steps], -10),
                _np.full([inducing_points, size, n_steps], 10)
            )
        )
        self._add_parameter(
            'amp', _gpr.PositiveParameter(1, 0.01, 100)
        )
        self._add_parameter(
            'rng_space', _gpr.PositiveParameter(3.0, 0.5, 20.0)
        )

    def _space_cross(self, x):
        """`k_space(x, anchors)`, `[n, m]`."""
        rng = self.parameters['rng_space'].get_value()
        dist = _tftools.pairwise_dist(x, self.anchors) / rng
        return _tf.exp(-3.0 * dist ** 2)

    def refresh(self):
        amp = self.parameters['amp'].get_value()
        alpha_white = self.parameters['alpha_white'].get_value()

        cov_space = self._space_cross(self.anchors)
        chol_space = _tf.linalg.cholesky(
            cov_space + _tf.eye(self.n_ip, dtype=_tf.float64) * 1e-6)
        chol_time = self._time_cholesky()

        # whitened weights to interpolation coefficients, one triangular
        # solve per Kronecker factor: the coefficients are
        # `L_space^{-T} W L_time^{-1}`, so the field's values at the
        # anchor-knot lattice come out as `L_space W L_time^T` -- a unit-
        # variance draw's scale, whatever the ranges hold
        white = _tf.transpose(alpha_white, [1, 0, 2])  # [size, m, K]
        half = _tf.linalg.triangular_solve(
            chol_space[None], white, lower=True, adjoint=True)
        coef = _tf.transpose(_tf.linalg.triangular_solve(
            chol_time[None], _tf.transpose(half, [0, 2, 1]),
            lower=True, adjoint=True), [0, 2, 1])

        self.alpha = _tf.transpose(coef, [1, 0, 2]) * amp  # [m, size, K]
        self.chol_space = chol_space
        self.chol_time = chol_time
        self._state = {'alpha': self.alpha}

    def _coefficients(self, t, alpha):
        """The spatial coefficients at time `t`, `[m, size]`."""
        return _tf.einsum('msk,k->ms', alpha, self._time_cross(t))

    def _field(self, x, t, alpha):
        return _tf.matmul(self._space_cross(x), self._coefficients(t, alpha))

    def _field_and_divergence(self, x, t, alpha):
        rng = self.parameters['rng_space'].get_value()
        coef = self._coefficients(t, alpha)
        ks = self._space_cross(x)
        field = _tf.matmul(ks, coef)

        # d k(x, x_i) / d x_s is analytic, so the divergence needs no
        # estimator: differentiate the spatial factor and contract
        dif = x[:, None, :] - self.anchors[None, :, :]
        grad = -6.0 * dif / rng ** 2 * ks[:, :, None]
        divergence = _tf.einsum('nms,ms->n', grad, coef)
        return field, divergence


class TensorProductFlow(_ContinuousFlow):
    """A continuous-time flow on a gridded field with CP-structured weights.

    The field lives on the full `(size + 1)`-dimensional lattice -- a
    regular grid on each `[-5, 5]` axis crossed with the time knots -- and
    escapes the curse of dimensionality by never forming the lattice: the
    weight tensor is a rank-`R` canonical polyadic sum of per-axis
    vectors, `sum_r lambda_r a_r^(1) (x) ... (x) a_r^(size) (x) a_r^(t)
    (x) a_r^(c)` with a component axis, and because the kernel is
    separable the field factorizes through it into one-dimensional kernel
    sums: `O(R (size * grid + knots))` per evaluation, with the grid
    tensor's `grid^size * knots` entries never materialized. Whitening
    survives the structure too -- a Kronecker-factored operator acts
    axis-wise on CP factors -- so the coefficients cost one small
    triangular solve per axis. The divergence is exact, the derivative
    landing on one axis' factor at a time.

    A zero factor would gate its whole rank's gradients, so every factor
    initializes at unit scale and the per-rank amplitude `weights` alone
    holds the field near the identity at the start.
    """

    def __init__(self, size, grid=9, rank=5, n_steps=10, rtol=1e-6):
        """
        Initializer for TensorProductFlow.

        Parameters
        ----------
        size
            Number of components. The flow exists to mix them.
        grid
            Nodes per axis of the regular `[-5, 5]` grid.
        rank
            Number of canonical-polyadic terms -- the capacity knob.
        n_steps
            Number of time knots of the field over `[0, 1]`.
        rtol
            Relative tolerance of the solver, shared by both directions
            and by the log-determinant.
        """
        super().__init__(size, n_steps=n_steps, rtol=rtol)
        self.grid = grid
        self.rank = rank
        self.nodes = _tf.constant(_np.linspace(-5.0, 5.0, grid), _tf.float64)

        rng = _rnd.rng()
        self._add_parameter(
            'factors_space',
            _gpr.RealParameter(
                rng.normal(size=[size, grid, rank]),
                _np.full([size, grid, rank], -10.0),
                _np.full([size, grid, rank], 10.0)))
        self._add_parameter(
            'factors_time',
            _gpr.RealParameter(
                rng.normal(size=[n_steps, rank]),
                _np.full([n_steps, rank], -10.0),
                _np.full([n_steps, rank], 10.0)))
        self._add_parameter(
            'factors_component',
            _gpr.RealParameter(
                rng.normal(size=[size, rank]),
                _np.full([size, rank], -10.0),
                _np.full([size, rank], 10.0)))
        self._add_parameter(
            'weights',
            _gpr.RealParameter(
                rng.normal(scale=1e-2, size=[rank]),
                _np.full([rank], -10.0), _np.full([rank], 10.0)))
        self._add_parameter(
            'rng_space',
            _gpr.PositiveParameter(
                _np.full([size], 3.0), _np.full([size], 0.5),
                _np.full([size], 20.0)))

    def _axis_cross(self, x):
        """The one-dimensional kernel of every coordinate against the grid,
        `[n, size, grid]`."""
        rng = self.parameters['rng_space'].get_value()
        dif = (x[:, :, None] - self.nodes[None, None, :]) / rng[None, :, None]
        return _tf.exp(-3.0 * dif ** 2)

    def refresh(self):
        rng = self.parameters['rng_space'].get_value()
        dif = (self.nodes[:, None] - self.nodes[None, :])[None, :, :] \
            / rng[:, None, None]
        cov = _tf.exp(-3.0 * dif ** 2) \
            + _tf.eye(self.grid, dtype=_tf.float64)[None] * 1e-6
        chol_space = _tf.linalg.cholesky(cov)  # [size, grid, grid]
        chol_time = self._time_cholesky()

        # whitening acts axis by axis on the factors and keeps the rank
        c_space = _tf.linalg.triangular_solve(
            chol_space, self.parameters['factors_space'].get_value(),
            lower=True, adjoint=True)  # [size, grid, rank]
        c_time = _tf.linalg.triangular_solve(
            chol_time, self.parameters['factors_time'].get_value(),
            lower=True, adjoint=True)  # [knots, rank]
        components = self.parameters['factors_component'].get_value() \
            * self.parameters['weights'].get_value()[None, :]  # [size, rank]

        self._state = {'c_space': c_space, 'c_time': c_time,
                       'components': components}

    def _pieces(self, x, t, c_space, c_time):
        axis = self._axis_cross(x)
        along = _tf.einsum('ndm,dmr->ndr', axis, c_space)  # [n, size, rank]
        in_time = _tf.einsum('k,kr->r', self._time_cross(t), c_time)
        return axis, along, in_time

    def _field(self, x, t, c_space, c_time, components):
        _, along, in_time = self._pieces(x, t, c_space, c_time)
        product = _tf.reduce_prod(along, axis=1)  # [n, rank]
        return _tf.einsum('nr,r,sr->ns', product, in_time, components)

    def _field_and_divergence(self, x, t, c_space, c_time, components):
        rng = self.parameters['rng_space'].get_value()
        axis, along, in_time = self._pieces(x, t, c_space, c_time)
        product = _tf.reduce_prod(along, axis=1)
        field = _tf.einsum('nr,r,sr->ns', product, in_time, components)

        # d f_s / d x_s differentiates the s-th axis' factor and leaves the
        # others' product alone: exact, one axis at a time
        dif = (x[:, :, None] - self.nodes[None, None, :]) \
            / rng[None, :, None] ** 2
        d_along = _tf.einsum('ndm,dmr->ndr', -6.0 * dif * axis, c_space)
        divergence = _tf.zeros([_tf.shape(x)[0]], _tf.float64)
        for s in range(self.size_in):
            others = _tf.reduce_prod(
                _tf.concat([along[:, :s], along[:, s + 1:]], axis=1), axis=1)
            divergence = divergence + _tf.einsum(
                'nr,nr,r,r->n', d_along[:, s], others, in_time,
                components[s])
        return field, divergence


class PCA(_Warping):
    """
    Principal components: correlated columns turned into uncorrelated ones.

    Centres the data, rotates them onto the eigenvectors of their covariance
    and scales each component to unit variance, all fixed when the warping
    is initialized on the data; nothing is trained. With fewer components
    than columns the data are projected onto the leading ones.

    Parameters
    ----------
    n_dim
        The number of columns taken in.
    n_components
        The number given out; all of them if left out.
    """
    _mixes = True
    # set by `initialize` and kept by a save: a robust estimate is a random
    # search, and either estimate on other data is another basis than the
    # one the links after it were trained on
    # the discarded axes since 0.12.0, for stochastic EM; an older save
    # takes them from the fit the rebuild makes, `dropped_directions`
    # keeping them orthogonal to the restored axes
    _SAVED_STATE = ("mean", "eigvals", "eigvecs", "dropped_eigvals",
                    "dropped_eigvecs")

    def __init__(self, n_dim, n_components=None):
        super().__init__()
        if n_components is None:
            n_components = n_dim
        self._size_in = n_dim
        self._size_out = n_components

        self.mean = None
        self.eigvals = None
        self.eigvecs = None
        self.dropped_eigvals = None
        self.dropped_eigvecs = None

    def forward(self, x):
        x = x - self.mean
        x = _tf.matmul(x, self.eigvecs)
        x = x / _tf.sqrt(self.eigvals)

        # The rotation preserves volume and the scaling does not, so the map
        # multiplies it by prod(eigvals) ** -0.5 -- a constant, settled when
        # the warping was initialized. With fewer components than variables
        # there is no square Jacobian and so no determinant to report: the
        # map projects, and what the likelihood sees is that projection.
        log_det = _tf.reduce_sum(_tf.zeros_like(x), axis=1)
        if self.size_out == self.size_in:
            log_det = log_det \
                - 0.5 * _tf.reduce_sum(_tf.math.log(self.eigvals))
        return x, log_det

    def backward(self, x):
        x = x * _tf.sqrt(self.eigvals)
        x = _tf.matmul(x, self.eigvecs, False, True)
        x = x + self.mean
        return x

    def _set_axes(self, cov):
        """The leading `size_out` axes of a covariance, refused where one of
        them holds no variance: its scale would be the square root of a zero
        whose sign rounding decides, NaN on some seeds and not on others."""
        vals, vecs = _np.linalg.eigh(cov)
        vals, vecs = vals[::-1], vecs[:, ::-1]
        # numpy's matrix_rank tolerance, on the covariance's eigenvalues
        tolerance = max(vals[0], 0.0) * self.size_in * _np.finfo(float).eps
        rank = int(_np.sum(vals > tolerance))
        if rank < self.size_out and getattr(self, "_restoring", False):
            # a save puts its own axes back once the model is built: these
            # need only be finite until then, for the links initialized
            # after this one
            vals = _np.maximum(vals, max(tolerance, _np.finfo(float).tiny))
        elif rank < self.size_out:
            raise ValueError(
                "%s(%d, n_components=%d) was given data of rank %d: %d of its "
                "directions hold no variance, as when the columns sum to a "
                "constant (a log-ratio of %d parts has rank %d). Ask for at "
                "most %d components."
                % (type(self).__name__, self.size_in, self.size_out, rank,
                   self.size_in - rank, self.size_in, self.size_in - 1,
                   rank))
        self.eigvals = _tf.constant(vals[None, :self.size_out], _tf.float64)
        self.eigvecs = _tf.constant(vecs[:, :self.size_out], _tf.float64)
        # what a projection leaves out; a rank-deficient direction's
        # rounding-level eigenvalue is read as none at all. Nothing for a
        # square one, which a save could not hold as an empty array
        if self.size_out < self.size_in:
            self.dropped_eigvals = _np.maximum(vals[self.size_out:], 0.0)
            self.dropped_eigvecs = vecs[:, self.size_out:].copy()

    def dropped_directions(self):
        if self.size_out == self.size_in:
            return None
        vecs = _np.asarray(self.dropped_eigvecs, dtype=float)
        kept = _np.asarray(self.eigvecs, dtype=float)
        # a save made before they were kept took them from the rebuilt fit,
        # which a robust estimate does not repeat: held orthogonal to the
        # axes restored
        vecs = vecs - kept @ (kept.T @ vecs)
        vecs, _ = _np.linalg.qr(vecs)
        return vecs.T

    def residual_variance(self):
        if self.size_out == self.size_in:
            return None
        return _np.asarray(self.dropped_eigvals, dtype=float).ravel()

    def initialize(self, x, weights=None):
        _check_domain(self, x)
        self.mean = _tf.constant(_np.mean(x, axis=0, keepdims=True), _tf.float64)
        x_center = x - self.mean
        cov = _np.matmul(_np.transpose(x_center), x_center) / x_center.shape[0]
        self._set_axes(cov)

        x, _ = self.forward(x)
        return x


class RobustPCA(PCA):
    """
    Principal components of a robust covariance.

    `PCA` with the mean and covariance estimated by the minimum covariance
    determinant (FastMCD), from the most concentrated share of the data, so
    a few outlying samples cannot set the axes. Seeded from the package
    generator.

    Parameters
    ----------
    n_dim
        The number of columns taken in.
    n_components
        The number given out; all of them if left out.
    support_fraction
        The share of the samples the robust estimate is made from.
    """
    # its state comes from a random search: a save without it cannot be
    # opened with the axes it was trained with (`persistence` warns)
    _RANDOM_STATE = True

    def __init__(self, n_dim, n_components=None, support_fraction=0.75):
        super().__init__(n_dim, n_components)
        self.support_fraction = support_fraction

    def initialize(self, x, weights=None):
        _check_domain(self, x)
        with _warnings.catch_warnings():
            # FastMCD chatters while it searches: "Determinant has increased"
            # on its concentration steps, and a not-full-rank notice on the
            # final estimate. Neither is actionable here -- the fit is an
            # initialization -- so only these two stay off the console;
            # anything else sklearn says still comes through.
            _warnings.filterwarnings(
                "ignore", message="Determinant has increased")
            _warnings.filterwarnings(
                "ignore",
                message="The covariance matrix associated to your dataset "
                        "is not full rank")
            # seeded from the package RNG, as `Rotation` is: unseeded,
            # FastMCD draws its starting subsets from numpy's global state,
            # which `geoml.set_seed` does not reach -- chapter 16's model
            # started from one of two robust covariances, by process
            mcd = _MCD(support_fraction=self.support_fraction,
                       random_state=int(_rnd.rng().integers(2 ** 31))
                       ).fit(x)
        self.mean = _tf.constant(mcd.location_[None, :], _tf.float64)
        cov = mcd.covariance_
        self._set_axes(cov)

        x, _ = self.forward(x)
        return x


class CenteredLogRatio(_Warping):
    """
    The centered log-ratio transformation of compositional data.

    Takes the logarithm of each part and subtracts the row's mean log, which
    frees the composition from the constraint that its parts sum to one. The
    inverse is the softmax.

    Notes
    -----
    The transformation maps the simplex onto the hyperplane where the
    components sum to zero, and both are one dimension smaller than the
    number of parts. The log-determinant reported is the volume factor of
    that map, so the objective is a density on the hyperplane: values are
    comparable between compositional models and only loosely against a
    warping that transforms a variable one to one.

    Parameters
    ----------
    n_dim : int
        The number of parts in the composition.
    """
    _mixes = True

    def __init__(self, n_dim):
        super().__init__()
        self._size_in = n_dim
        self._size_out = n_dim

    def forward(self, x):
        # trick to convert dtype
        x = x + _tf.constant(0.0, _tf.float64)

        x_log = _tf.math.log(x)
        x_log = x_log - _tf.reduce_mean(x_log, axis=1, keepdims=True)

        # The transformation ignores a rescaling of the whole row, so between
        # arrays of n_dim columns its Jacobian is singular and has no
        # determinant at all. Read as the bijection it is -- from the simplex
        # to the hyperplane where the components sum to zero, both of them
        # one dimension smaller -- the volume factor is this. Unlike the
        # other constants here it varies with the row, growing without bound
        # as a part approaches zero, where the transformation stretches. It
        # is the same whichever orthonormal basis of that hyperplane it is
        # measured in, which is why no balance matrix has to be chosen (nor
        # defended) to state it.
        log_det = - _np.log(self.size_in) \
            - _tf.reduce_sum(_tf.math.log(x), axis=1)
        return x_log, log_det

    def backward(self, x):
        return _tf.nn.softmax(x, axis=1)

    def initialize(self, x, weights=None):
        _check_domain(self, x, lower=0.0)
        return super().initialize(x, weights)


class Rotation(Identity):
    """
    An orthogonal rotation of the variables.

    Multiplies the data by a square orthonormal matrix, which is a trainable
    parameter. The transformation is volume preserving, so the log-determinant
    it contributes is zero and the rotation neither stretches nor compresses
    the density.

    The matrix is **initialized by independent component analysis**
    (`sklearn.decomposition.FastICA`), which positions the axes along the
    directions of maximum non-Gaussianity in the data. This makes it the
    natural partner of a per-component transformation placed after it: the
    rotation finds the directions along which the marginals depart most from
    a Gaussian, and the following warping is then applied where that departure
    lives. `Rotation` followed by `Spline` is the usual pairing.

    Parameters
    ----------
    n_dim : int
        Number of variables, and the size of the rotation matrix.
    fixed : bool
        Whether to keep the matrix at its initial value instead of training
        it. The ICA initialization is used either way.

    Notes
    -----
    This warping mixes its inputs, so `elementwise` is False for any chain
    containing it, and the likelihood integrates its noise over Sobol points
    rather than per-column Gauss-Hermite nodes.

    The ICA fit is a starting point rather than a result: training moves the
    matrix from wherever ICA stopped, so a fit that reaches the iteration
    limit is not an error and its convergence warning is suppressed.

    References
    ----------
    Hyvärinen, A., & Oja, E. (2000). Independent component analysis:
    algorithms and applications. Neural Networks, 13(4-5), 411-430.

    See Also
    --------
    PCA, RobustPCA : decorrelating transformations, by variance rather than
        by non-Gaussianity.
    Spline : the per-component warping usually placed after this one.
    """
    _mixes = True

    # not a link: it mixes the parts
    _WHOLE_LINE = False
    _AFFINE = False

    def __init__(self, n_dim, fixed=False):
        super().__init__(n_dim)

        self._add_parameter(
            'rotation',
            _gpr.OrthonormalMatrix(n_dim, n_dim)
        )
        self.parameters['rotation'].set_value(_np.eye(n_dim))
        if fixed:
            self.parameters['rotation'].fix()

    def forward(self, x):
        rot = self.parameters['rotation'].get_value()
        x = _tf.matmul(x, rot)
        log_det = _tf.reduce_sum(_tf.zeros_like(x), axis=1)
        return x, log_det

    def backward(self, x):
        rot = self.parameters['rotation'].get_value()
        x = _tf.matmul(x, rot, False, True)
        return x

    def initialize(self, x, weights=None):
        # ICA is asked for a starting point, not a converged answer: the
        # rotation is trainable, and training moves it from wherever the
        # fit stopped. Hitting the iteration limit therefore costs nothing
        # worth telling the user about, and the ConvergenceWarning it
        # raises is noise in a fit that is working as intended -- it fired
        # on the Jura case in the test suite, where the model is fine.
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", _ConvergenceWarning)
            # seeded from the package RNG: unseeded, FastICA draws from
            # numpy's global state, which made this the one data-dependent
            # start `geoml.set_seed` did not reproduce -- and left a test
            # threshold riding on whatever ran before it
            ica = _ICA(whiten=False,
                       random_state=int(_rnd.rng().integers(2 ** 31))
                       ).fit(x)
        self.parameters['rotation'].set_value(ica.components_)
        rot = self.parameters['rotation'].get_value()
        x = _tf.matmul(x, rot)
        return x


# how close to the threshold, in the latent's units, a part is read as zero
_ZERO_TOLERANCE = 1e-13


def _weighted_sparsemax(z, scale):
    """The composition `scale * max(0, z - tau)`, `tau` making it sum to one.

    The projection onto the simplex in the chi-square metric
    ``sum((x - r)**2 / scale)``, `r` being the point of the plane of unit sum
    that `z` stands for: a weighted sparsemax, exact by one sort. Sorted
    descending, the parts that stay positive are the first `k` for which
    ``z_(k) > tau_k``, with ``tau_k`` the threshold that would make those `k`
    alone sum to one; every other part is exactly zero.
    """
    z = _tf.convert_to_tensor(z, _tf.float64)
    scale = _tf.broadcast_to(_tf.cast(scale, _tf.float64), _tf.shape(z))
    order = _tf.argsort(z, axis=1, direction="DESCENDING")
    z_sorted = _tf.gather(z, order, batch_dims=1)
    scale_sorted = _tf.gather(scale, order, batch_dims=1)
    mass = _tf.cumsum(scale_sorted, axis=1)
    moment = _tf.cumsum(scale_sorted * z_sorted, axis=1)
    thresholds = (moment - 1.0) / mass
    # a part within rounding of the threshold is a zero: a zero sent out
    # and back stands exactly at it, and the threshold, a ratio of sums,
    # misses it by a few units in the last place either way
    rounding = _ZERO_TOLERANCE * (1.0 + _tf.abs(thresholds))
    kept = _tf.reduce_sum(
        _tf.cast(z_sorted > thresholds + rounding, _tf.int32), axis=1)
    tau = _tf.gather(thresholds, kept - 1, batch_dims=1)[:, None]
    gap = z - tau
    return _tf.where(gap > _ZERO_TOLERANCE * (1.0 + _tf.abs(tau)),
                     scale * gap, 0.0)


class ScaledSimplex(Identity):
    """
    Compositional data transformation without log-ratios.

    Divides each part by its mean share, `x / scale`, the scale being the
    mean composition of the complete rows. The way back restores the unit
    sum by a threshold common to the row, ``scale * max(0, z - tau)``: the
    projection onto the simplex in the chi-square metric, so a latent that
    leaves the simplex comes back with as many parts exactly zero as it
    needs. Accepts zeros, which map to zero.

    When one part rises, every other part gives way in proportion to its
    mean share, wherever the composition is. It is `PowerSimplex` at
    ``alpha = 1``.

    Parameters
    ----------
    size : int
        The number of parts in the composition.

    Notes
    -----
    The way back ignores a shift of the whole latent row, so the latent
    space is in effect the plane of zero sum, and the log-determinant
    reported is the volume factor from the plane of unit sum onto it,
    ``-sum(log scale) - log(size)``: the convention of `CenteredLogRatio`,
    which makes the two objectives comparable.

    See Also
    --------
    PowerSimplex : the family this is the linear member of.
    CenteredLogRatio : the log-ratio member, which takes no zeros.
    """
    _mixes = True
    # set by `initialize` from the data and kept by a save, as `PCA`'s is
    _SAVED_STATE = ("scale",)

    # not a link: it mixes the parts
    _WHOLE_LINE = False
    _AFFINE = False

    def __init__(self, size):
        super().__init__(size)
        self.scale = None

    def forward(self, x):
        # each part divided by a constant of its own; the volume factor is
        # taken onto the plane of zero sum along the shift the way back
        # ignores, which adds -log(size) to the diagonal's determinant
        log_det = _tf.reduce_sum(_tf.zeros_like(x), axis=1) \
            - _tf.reduce_sum(_tf.math.log(self.scale)) \
            - _np.log(self.size_in)
        return x / self.scale, log_det

    def backward(self, x):
        return _weighted_sparsemax(x, self.scale)

    def initialize(self, x, weights=None):
        _check_domain(self, x, lower=0.0, closed=True, missing=True)
        missing = _np.isnan(x)
        complete = ~_np.any(missing, axis=1, keepdims=True)
        x_new = _np.where(missing, 0, x) * complete
        scale = _np.sum(x_new, axis=0, keepdims=True) / _np.sum(complete)
        self.scale = _tf.constant(scale, _tf.float64)
        return x_new / self.scale


# the Newton steps `PowerSimplex.backward` takes on the threshold, each kept
# inside a bracket that bisection would also narrow: the support is exact
# before the first, and the root is smooth on it
_NEWTON_STEPS = 30


def _entmax_powers(v, exponent):
    """``[1 + v]_+ ** exponent``, through `log1p`: at a small power the
    exponent is large and ``1 + v`` close to one, where the plain power
    loses the digits the sum to one is made of."""
    kept = v > -1.0
    return _tf.where(
        kept, _tf.exp(exponent * _tf.math.log1p(_tf.where(kept, v, 0.0))),
        0.0)


def _entmax_threshold(w, scale, alpha):
    """The threshold `tau` that makes ``sum(scale * [1 + alpha (w - tau)]_+
    ** (1 / alpha))`` equal one, for ``0 < alpha``, as a value only.

    The sum is decreasing in `tau` and smooth between the breakpoints where
    a part reaches zero, ``w_k + 1 / alpha``. Evaluating it at every
    breakpoint fixes which parts stay positive exactly; on that segment the
    root is found by Newton steps on the log of the sum, which is exact in
    one step as ``alpha -> 0``, a step that leaves the bracket replaced by
    bisection.
    """
    power = 1.0 / alpha
    order = _tf.argsort(w, axis=1, direction="DESCENDING")
    w_sorted = _tf.gather(w, order, batch_dims=1)
    scale_sorted = _tf.gather(scale, order, batch_dims=1)
    breaks = w_sorted + power
    width = _tf.shape(w)[1]

    at_breaks = _tf.reduce_sum(scale_sorted[:, None, :] * _entmax_powers(
        alpha * (w_sorted[:, None, :] - breaks[:, :, None]), power), axis=2)
    kept = _tf.reduce_sum(_tf.cast(at_breaks < 1.0, _tf.int32), axis=1)

    upper = _tf.gather(breaks, kept - 1, batch_dims=1)
    below = _tf.where(
        kept < width,
        _tf.gather(breaks, _tf.minimum(kept, width - 1), batch_dims=1),
        _tf.constant(-_np.inf, _tf.float64))
    # where the part with the largest latent alone would reach one: the sum
    # is at least one there, so the root is not to its left
    alone = w_sorted[:, 0] \
        - _tf.math.expm1(-alpha * _tf.math.log(scale_sorted[:, 0])) / alpha
    lower = _tf.maximum(below, alone)
    support = _tf.cast(
        _tf.range(width)[None, :] < kept[:, None], _tf.float64)

    def newton(i, tau, lower, upper, moved):
        v = alpha * (w_sorted - tau[:, None])
        total = _tf.reduce_sum(
            support * scale_sorted * _entmax_powers(v, power), axis=1)
        slope = -_tf.reduce_sum(
            support * scale_sorted * _entmax_powers(v, power - 1.0), axis=1)
        above = total > 1.0
        lower = _tf.where(above, tau, lower)
        upper = _tf.where(above, upper, tau)
        step = tau - total * _tf.math.log(total) / slope
        # closed at both ends: at the root the step is `tau` itself, which
        # the update has just made a bound
        inside = (step >= lower) & (step <= upper)
        new = _tf.where(inside, step, 0.5 * (lower + upper))
        return i + 1, new, lower, upper, _tf.reduce_any(new != tau)

    # stopped once no row moves: a row whose step returns its own `tau` has
    # just made it a bound, so every later step returns it again and the
    # answer is the one all `_NEWTON_STEPS` give, to the bit -- at a
    # GeoScape walk model's power of 0.22 in 12 steps of 30, a back-map called
    # 12 800 times a location by the noise integration
    _, tau, _, _, _ = _tf.while_loop(
        lambda i, tau, lower, upper, moved: (i < _NEWTON_STEPS) & moved,
        newton, (_tf.constant(0), lower, lower, upper, _tf.constant(True)))
    return _tf.stop_gradient(tau)[:, None]


class PowerSimplex(_Warping):
    """
    Box-Cox transformation of a composition's shares, mapped back by a
    weighted entmax.

    Maps each part to ``((x / scale)**alpha - 1) / alpha``, the scale being
    the mean composition of the complete rows, and back by
    ``scale * [1 + alpha (w - tau)]_+ ** (1 / alpha)``, with the threshold
    `tau` making the parts sum to one. The way back is the composition that
    maximizes ``w'x`` less half the Cressie-Read power divergence of `x`
    from the scale: a weighted alpha-entmax. A part is zero when its latent
    falls a whole ``1 / alpha`` below the threshold, so a row can come back
    with any number of zeros.

    The power sets who gives way when one part rises: every other part in
    proportion to ``x**(1 - alpha) * scale**alpha``, which slides from the
    current composition at ``alpha = 0`` -- the log-ratio rule, where the
    way back is the softmax of ``log(scale) + w`` -- to the mean composition
    at ``alpha = 1``, where it is `ScaledSimplex`.

    Parameters
    ----------
    size
        The number of parts in the composition.
    alpha
        The power, in ``[0, 1]``.
    fixed
        Whether to keep the power at `alpha` rather than train it. Trained
        under the usual likelihood, the power moves from its start toward
        the data's own and settles short of it, toward the middle of the
        range, so a value known or chosen is the safer one.

    Raises
    ------
    DomainError
        From `initialize`, where the data hold zeros and the power may be
        below one: a zero there has no finite log-determinant.

    Notes
    -----
    The way back ignores a shift of the whole latent row, so the
    log-determinant reported is the volume factor onto the plane of zero
    sum along it, ``-sum(log g) + log(sum(g)) - log(size)`` with
    ``g = x**(1 - alpha) * scale**alpha``, which is `ScaledSimplex`'s at
    ``alpha = 1`` and `CenteredLogRatio`'s at ``alpha = 0``.

    References
    ----------
    Peters, B., Niculae, V., & Martins, A. F. T. (2019). Sparse
    sequence-to-sequence models. *Proceedings of ACL*, 1504-1519.

    Cressie, N., & Read, T. R. C. (1984). Multinomial goodness-of-fit
    tests. *Journal of the Royal Statistical Society: Series B*, 46(3),
    440-464.

    See Also
    --------
    ScaledSimplex : the member at ``alpha = 1``.
    CenteredLogRatio : the log-ratio transformation, ``alpha = 0`` up to a
        shift.
    """
    _mixes = True
    # set by `initialize` from the data and kept by a save, as `PCA`'s is
    _SAVED_STATE = ("scale",)
    # below this the power is read as zero: the logarithm and the softmax
    _SMALL = 1e-8

    def __init__(self, size, alpha=1.0, fixed=True):
        super().__init__()
        self._size_in = size
        self._size_out = size
        self.scale = None
        self._add_parameter("alpha", _gpr.RealParameter(
            alpha, 0.0, 1.0, fixed=fixed))

    def _alpha(self):
        alpha = _tf.cast(self.parameters["alpha"].get_value(), _tf.float64)
        small = alpha < self._SMALL
        return alpha, small, _tf.where(small, _tf.ones_like(alpha), alpha)

    def forward(self, x):
        x = _tf.convert_to_tensor(x, _tf.float64)
        alpha, small, safe = self._alpha()
        positive = x > 0.0
        log_ratio = _tf.math.log(_tf.where(positive, x / self.scale, 1.0))
        powered = _tf.where(positive, _tf.math.expm1(safe * log_ratio) / safe,
                            -1.0 / safe)
        logged = _tf.where(positive, log_ratio,
                           _tf.constant(-_np.inf, _tf.float64))
        w = _tf.where(small, logged, powered)

        # g = x**(1 - alpha) * scale**alpha, the rate at which each part
        # moves with its latent; a zero has none below alpha = 1
        log_g = _tf.math.log(self.scale) + (1.0 - alpha) * log_ratio
        log_g = _tf.where(_tf.logical_not(positive) & (alpha < 1.0),
                          _tf.constant(-_np.inf, _tf.float64), log_g)
        log_det = - _tf.reduce_sum(log_g, axis=1) \
            + _tf.reduce_logsumexp(log_g, axis=1) - _np.log(self.size_in)
        return w, log_det

    def backward(self, x):
        w = _tf.convert_to_tensor(x, _tf.float64)
        alpha, small, safe = self._alpha()
        scale = _tf.broadcast_to(self.scale, _tf.shape(w))
        power = 1.0 / safe

        # the threshold is solved as a value and given its derivatives by
        # one implicit step: d tau = d(sum x) / sum(g) at the root, which is
        # what makes the Jacobian `diag(g) - g g' / sum(g)` reach `w`, the
        # power and the scale
        tau = _entmax_threshold(w, scale, safe)
        v = safe * (w - tau)
        g = scale * _entmax_powers(v, power - 1.0) \
            * _tf.cast(v > -1.0, _tf.float64)
        total = _tf.reduce_sum(scale * _entmax_powers(v, power), axis=1,
                               keepdims=True)
        tau = tau + (total - 1.0) / _tf.stop_gradient(
            _tf.reduce_sum(g, axis=1, keepdims=True))
        general = scale * _entmax_powers(safe * (w - tau), power)

        general = _tf.where(alpha >= 1.0,
                            _weighted_sparsemax(1.0 + w, self.scale), general)
        return _tf.where(
            small, _tf.nn.softmax(_tf.math.log(scale) + w, axis=1), general)

    def initialize(self, x, weights=None):
        _check_domain(self, x, lower=0.0, closed=True, missing=True)
        x = _np.asarray(x, dtype=float)
        complete = x[~_np.any(_np.isnan(x), axis=1)]
        alpha = self.parameters["alpha"]
        zeros = _np.sum(complete == 0.0, axis=0)
        if _np.any(zeros) and (
                not alpha.fixed or float(alpha.get_value()) < 1.0):
            # a zero has no finite log-determinant below alpha = 1, which
            # the usual likelihood adds to every row -- the censored
            # likelihood planned for compositions with zeros will take them
            # and will start the warping without this check
            column = int(_np.argmax(zeros > 0))
            raise DomainError(
                f"PowerSimplex takes zeros only at a fixed alpha of 1: "
                f"component {column} holds {int(zeros[column])} of them. "
                f"Use alpha=1 with fixed=True, or ScaledSimplex.",
                self, column, int(zeros[column]))
        self.scale = _tf.constant(
            _np.mean(complete, axis=0, keepdims=True), _tf.float64)
        return self.forward(x)[0]


# --------------------------------------------------------------------------- #
# the catalogue
# --------------------------------------------------------------------------- #
# What `geoml.catalogue` cannot read off a warping: the width it takes and
# gives ("same_as_parent" being what it took), how warpings chain -- every
# one can be a link of the chain a likelihood's `warping` receives -- and the
# types of the arguments, the constructors here carrying no annotations.
_CHAIN = {"via": "geoml.warping.ChainedWarping", "attaches_to": "warping"}
_SIZED = {"in": {"rule": "param", "param": "size"},
          "out": {"rule": "same_as_parent"}}
_OF_N = {"in": {"rule": "param", "param": "n_dim"},
         "out": {"rule": "same_as_parent"}}
_COUNT = {"type": "int", "size_param": True, "constraints": {"min": 1}}
_POSITIVE = {"type": "float", "constraints": {"exclusive_min": 0}}
_EXPONENT = {"type": "float", "constraints": {"min": 0, "max": 2}}
# what the unbounded-looking parameters are held in all the same
_LOCATIONS = {"type": "float[]", "constraints": {"min": -1e9, "max": 1e9}}
_SCALES = {"constraints": {"min": 1e-9, "max": 1e9}}
# a scale given to `ZScore` or `Scale` sets its own bounds about itself, so
# it is never clipped and has only to be positive
_GIVEN_SCALE = {"constraints": {"exclusive_min": 0}}


def _declared(sizing, label=None, stability=None, **params):
    entry = {"category": "warping", "chain": _CHAIN, "size": sizing}
    if label is not None:
        entry["label"] = label
    if stability is not None:
        entry["stability"] = stability
    if params:
        entry["params"] = params
    return entry


Identity._catalogue = _declared(_SIZED, size=_COUNT)
Spline._catalogue = _declared(
    _SIZED, size=_COUNT,
    knots_per_arm={"type": "int", "constraints": {"min": 1}},
    backbone={"type": "enum", "constraints": {"choices": ["cubic", "rq"]}},
    linear_tails={"type": "bool"})
ZScore._catalogue = _declared(
    _SIZED, label="Z-score", size=_COUNT, mean=_LOCATIONS,
    std=dict(_GIVEN_SCALE, type="float[]"), robust={"type": "bool"})
Center._catalogue = _declared(_SIZED, size=_COUNT, mean=_LOCATIONS)
Softplus._catalogue = _declared(_SIZED, size=_COUNT, shift=_POSITIVE)
Log._catalogue = _declared(_SIZED, size=_COUNT, shift=_POSITIVE,
                           linear_tails={"type": "bool"})
Scale._catalogue = _declared(_SIZED, size=_COUNT,
                             scale=dict(_GIVEN_SCALE, type="json"))
BoxCox._catalogue = _declared(
    _SIZED, label="Box-Cox", size=_COUNT,
    shift=dict(_POSITIVE, nullable=True),
    exponent=_EXPONENT, linear_tails={"type": "bool"})
YeoJohnson._catalogue = _declared(
    _SIZED, label="Yeo-Johnson", size=_COUNT, exponent=_EXPONENT)
Arcsinh._catalogue = _declared(_SIZED, size=_COUNT,
                               scale=dict(_SCALES, type="float"))
SinhArcsinh._catalogue = _declared(
    _SIZED, label="Sinh-arcsinh", size=_COUNT,
    skewness={"type": "float", "constraints": {"min": -3, "max": 3}},
    tailweight={"type": "float", "constraints": {"min": 0.1, "max": 10}})
ChainedWarping._catalogue = _declared(
    {"in": {"rule": "custom", "note": "the first link's input"},
     "out": {"rule": "custom", "note": "the last link's output"}},
    label="Chain", warpings={"type": "ref:warping[]"})
Sigmoid._catalogue = _declared(_SIZED, size=_COUNT, shift=_POSITIVE)
ContinuousNormalizingFlow._catalogue = _declared(
    _SIZED, label="Normalizing flow", stability="experimental", size=_COUNT,
    inducing_points={"type": "int", "constraints": {"min": 1}},
    n_steps={"type": "int", "constraints": {"min": 1}}, step=_POSITIVE,
    rtol=_POSITIVE)
TensorProductFlow._catalogue = _declared(
    _SIZED, label="Tensor-product flow", stability="experimental",
    size=_COUNT, grid={"type": "int", "constraints": {"min": 2}},
    rank={"type": "int", "constraints": {"min": 1}},
    n_steps={"type": "int", "constraints": {"min": 1}}, rtol=_POSITIVE)
PCA._catalogue = _declared(
    {"in": {"rule": "param", "param": "n_dim"},
     "out": {"rule": "param", "param": "n_components",
             "fallback": {"rule": "param", "param": "n_dim"}}},
    n_dim={"type": "int", "constraints": {"min": 1}},
    n_components={"type": "int", "constraints": {"min": 1}})
RobustPCA._catalogue = _declared(
    {"in": {"rule": "param", "param": "n_dim"},
     "out": {"rule": "param", "param": "n_components",
             "fallback": {"rule": "param", "param": "n_dim"}}},
    label="Robust PCA", n_dim={"type": "int", "constraints": {"min": 1}},
    n_components={"type": "int", "constraints": {"min": 1}},
    support_fraction={"type": "float",
                      "constraints": {"exclusive_min": 0, "max": 1}})
CenteredLogRatio._catalogue = _declared(
    _OF_N, label="Centred log-ratio",
    n_dim={"type": "int", "constraints": {"min": 2}})
Rotation._catalogue = _declared(
    _OF_N, n_dim={"type": "int", "constraints": {"min": 1}},
    fixed={"type": "bool"})
ScaledSimplex._catalogue = _declared(_SIZED, label="Scaled simplex",
                                     size=_COUNT)
# experimental with the censored likelihood it was built for
PowerSimplex._catalogue = _declared(
    _SIZED, label="Power simplex", stability="experimental", size=_COUNT,
    alpha={"type": "float", "constraints": {"min": 0, "max": 1}},
    fixed={"type": "bool"})

# What each trains, under the names `parameters` holds them by (see
# `latent/network.py`). `Center`'s `std` and `Scale`'s `mean` are held by what
# those classes are, and `BoxCox`'s `shift` is found by `initialize`.
for _class, _trained in (
        (Spline, [{"name": "warped_partition_left_{i}", "per": "size"},
                  {"name": "warped_partition_right_{i}", "per": "size"}]),
        (ZScore, ["mean", "std"]), (Center, ["mean"]),
        (Scale, [{"name": "std", "start": "scale"}]),
        (BoxCox, ["exponent"]), (YeoJohnson, ["exponent"]),
        (Arcsinh, ["scale"]), (SinhArcsinh, ["skewness", "tailweight"]),
        (ContinuousNormalizingFlow, ["rng_time", "alpha_white", "amp",
                                     "rng_space"]),
        (TensorProductFlow, ["rng_time", "factors_space", "factors_time",
                             "factors_component", "weights", "rng_space"]),
        (Rotation, [{"name": "rotation",
                     "fixed_when": {"argument": "fixed", "equals": True}}]),
        (PowerSimplex, [{"name": "alpha",
                         "fixed_when": {"argument": "fixed",
                                        "equals": True}}])):
    _class._catalogue["trainable"] = _trained
