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

"""What a site update reads off a likelihood: the expected log-likelihood
of each measurement under the latent marginal, with the interpolation's
residual collapsed into the likelihood, and its derivatives.

A measurement reads ``f = φ + e``: ``φ = wᵀ u`` the grid's part, Gaussian
under the posterior, ``N(μ, v)``, and ``e ~ N(0, τ²)`` the residual,
independent from point to point. The residual is integrated out of the
likelihood exactly,

    p̃(y | φ) = ∫ p(y | φ + e) N(e; 0, τ²) de,

and the site update reads ``E = E_{N(μ, v)}[log p̃(y | φ)]`` with its
derivatives ``a = ∂E/∂μ`` and ``b = ∂E/∂v``, taken by automatic
differentiation through whichever rule computes ``E``. The Gaussian is
closed, and so is the probit's smoothing (a wider probit). For the rest the
research prototype's rules (its `collapsed.py`), which a brute-force
reference measured necessary: Gauss-Hermite resolves a feature of the
integrand only while its nodes are closer than the feature is wide, and a
Laplace kink or a Student's t peak is narrow next to a wide latent.

- *The smoothing*, ``p̃``: Laplace's in closed form; any other by 24-point
  Gauss-Hermite over the residual, or, where the residual is wider than the
  noise by `INNER_MESH_RATIO`, by a composite Gauss-Legendre mesh graded
  around the likelihood's peak.
- *The latent expectation*: 64-point Gauss-Hermite, or, where the latent's
  spread exceeds the width of ``log p̃``'s feature at ``φ = y``, a composite
  mesh graded around it.

Everything here is float64 and O(n), on geoML's own likelihoods, which are
float64 throughout.
"""

import numpy as _np
import tensorflow as _tf
import tensorflow_probability as _tfp

import geoml.likelihood as _lk

_tfd = _tfp.distributions

SUPPORTED = (_lk.Gaussian, _lk.Laplace, _lk.StudentT, _lk.Huber,
             _lk.EpsilonInsensitive, _lk.Bernoulli)

# Gauss-Hermite rules for an expectation under N(0, 1), read at sqrt(2) x
_X64, _W64 = _np.polynomial.hermite.hermgauss(64)
_X24, _W24 = _np.polynomial.hermite.hermgauss(24)
_OUTER = (_tf.constant(_X64), _tf.constant(_W64 / _np.sqrt(_np.pi)))
_INNER = (_tf.constant(_X24),
          _tf.constant(_np.log(_W24 / _np.sqrt(_np.pi))))
# the composite meshes: Gauss-Legendre points per panel, the Gaussian's
# span in standard deviations and its uniform panels, and the panels graded
# geometrically around the feature (the first breakpoint half a width
# away, each three times the last), as in the research prototype
_XL, _WL = _np.polynomial.legendre.leggauss(8)
_LEGENDRE = (_tf.constant(_XL), _tf.constant(_WL))
MESH_Z = 9.0
_UNIFORM = _tf.constant(_np.linspace(-MESH_Z, MESH_Z, 9))
_GRADED = 0.5 * 3.0 ** _np.arange(12)
_GRADED = _tf.constant(_np.concatenate([-_GRADED[::-1], [0.0], _GRADED]))
INNER_MESH_RATIO = 1.5
# residual variances below this are none: the smoothed likelihood is the
# likelihood itself
TAU2_MIN = 1e-12
_NORMAL = _tfd.Normal(_tf.constant(0.0, _tf.float64),
                      _tf.constant(1.0, _tf.float64))


def check(likelihood):
    """Refuses a likelihood the gridded model cannot read yet."""
    if type(likelihood) not in SUPPORTED:
        raise NotImplementedError(
            "a gridded model takes %s for now, not %s"
            % (", ".join(c.__name__ for c in SUPPORTED),
               type(likelihood).__name__))
    if likelihood.size != 1:
        raise NotImplementedError("a gridded model takes a single column "
                                  "for now")


def _probit(likelihood):
    shift = likelihood.parameters["shift"].get_value()
    slope = likelihood.parameters["slope"].get_value()
    return shift, slope


def _noise_width(likelihood):
    # the width of the likelihood's peak: its scale; the epsilon-insensitive
    # one's kinks at ±epsilon; or the noise's sd
    if type(likelihood) in (_lk.Laplace, _lk.StudentT):
        return _tf.reshape(likelihood.parameters["scale"].get_value(), [])
    if type(likelihood) is _lk.EpsilonInsensitive:
        return _tf.reshape(likelihood.parameters["epsilon"].get_value(), [])
    return _tf.sqrt(_tf.reshape(likelihood._make_distribution(
        _tf.zeros([1, 1, 1], _tf.float64)).variance(), []))


def _log_density(likelihood, y, loc):
    # log p(y | loc), ``y`` [n], ``loc`` [n, m]
    density = likelihood._make_distribution(loc[:, None, :])
    return density.log_prob(y[:, None, None])[:, 0, :]


def _mesh(scale, centre, width):
    """Composite Gauss-Legendre nodes and log-weights about zero: panels
    from the breakpoints ``scale * z`` (uniform over ±`MESH_Z`) and ``centre
    + width * graded``, sorted, eight points a panel. ``scale``, ``centre``
    and ``width`` share a shape; the nodes come out ``[..., 264]``."""
    points = _tf.concat([scale[..., None] * _UNIFORM,
                         centre[..., None] + width[..., None] * _GRADED],
                        axis=-1)
    points = _tf.sort(points, axis=-1)
    lo, hi = points[..., :-1], points[..., 1:]
    half = 0.5 * (hi - lo)
    x, w = _LEGENDRE
    nodes = (0.5 * (lo + hi))[..., None] + half[..., None] * x
    log_weights = _tf.math.log(_tf.maximum(half[..., None] * w, 1e-300))
    shape = _tf.concat([_tf.shape(centre), [-1]], 0)
    return _tf.reshape(nodes, shape), _tf.reshape(log_weights, shape)


def _laplace_smoothed(likelihood, y, f, tau2):
    # Laplace convolved with a Gaussian, in closed form: with r = y - f,
    # t1 = -r/b + log Φ(r/τ - τ/b), t2 = r/b + log Φ(-r/τ - τ/b),
    # log p̃ = -log 2b + τ²/2b² + log(e^t1 + e^t2)
    b = _tf.reshape(likelihood.parameters["scale"].get_value(), [])
    tau = _tf.sqrt(tau2)[:, None]
    r = y[:, None] - f
    t1 = -r / b + _NORMAL.log_cdf(r / tau - tau / b)
    t2 = r / b + _NORMAL.log_cdf(-r / tau - tau / b)
    return -_tf.math.log(2.0 * b) + tau ** 2 / (2.0 * b ** 2) \
        + _tf.reduce_logsumexp(_tf.stack([t1, t2]), axis=0)


def _smoothed(likelihood, y, f, tau2):
    """``log p̃(y | f)``, ``y`` and ``tau2`` [n], ``f`` [n, k]."""
    tau2 = _tf.maximum(tau2, TAU2_MIN)
    if type(likelihood) is _lk.Laplace:
        return _laplace_smoothed(likelihood, y, f, tau2)
    x, log_w = _INNER
    k = f.shape[1]
    e = _tf.sqrt(2.0 * tau2)[:, None, None] * x
    log_p = _tf.reshape(_log_density(
        likelihood, y, _tf.reshape(f[:, :, None] + e, [-1, k * 24])),
        [-1, k, 24])
    h = _tf.reduce_logsumexp(log_p + log_w, axis=2)
    width = _noise_width(likelihood)
    hard = _tf.sqrt(tau2) > INNER_MESH_RATIO * width
    if not bool(_tf.reduce_any(hard)):
        return h
    # rows whose residual is wider than the peak: the residual on a mesh
    # graded around e* = y - f
    rows = _tf.where(hard)[:, 0]
    tau = _tf.sqrt(_tf.gather(tau2, rows))
    fr, yr = _tf.gather(f, rows), _tf.gather(y, rows)
    nodes, log_weights = _mesh(
        tau[:, None] * _tf.ones_like(fr), yr[:, None] - fr,
        width * _tf.ones_like(fr))
    log_weights = log_weights - 0.5 * (nodes / tau[:, None, None]) ** 2 \
        - _tf.math.log(tau)[:, None, None] - 0.5 * _np.log(2.0 * _np.pi)
    m = nodes.shape[2]
    log_p = _tf.reshape(_log_density(
        likelihood, yr, _tf.reshape(fr[:, :, None] + nodes, [-1, k * m])),
        [-1, k, m])
    hm = _tf.reduce_logsumexp(log_p + log_weights, axis=2)
    return _tf.tensor_scatter_nd_update(h, rows[:, None], hm)


def _feature_width(likelihood, tau2):
    # how wide log p̃'s feature at φ = y is: Laplace's kink is smoothed to
    # the residual's width, any other peak to the noise's and the residual's
    if type(likelihood) is _lk.Laplace:
        return _tf.sqrt(_tf.maximum(tau2, TAU2_MIN))
    return _tf.sqrt(_noise_width(likelihood) ** 2 + tau2)


def expected_log_likelihood(likelihood, y, mu, var, tau2):
    """``E_{N(μ, v)}[log p̃(y | φ)]`` per measurement.

    Parameters
    ----------
    likelihood : geoml.likelihood._Likelihood
        One of `SUPPORTED`.
    y : Tensor
        ``[n]``, warped for a continuous likelihood (the warping's Jacobian
        is the caller's), 0 or 1 for `Bernoulli`.
    mu, var, tau2 : Tensor
        ``[n]``, float64: the latent mean and variance of ``φ`` and the
        residual's variance.

    Returns
    -------
    Tensor
        ``[n]``.
    """
    if type(likelihood) is _lk.Gaussian:
        s = tau2 + _tf.reshape(likelihood.parameters["noise"].get_value(), [])
        return -0.5 * (_tf.math.log(2.0 * _np.pi * s)
                       + ((y - mu) ** 2 + var) / s)
    roots, weights = _OUTER
    phi = mu[:, None] + _tf.sqrt(2.0 * var)[:, None] * roots[None, :]
    if type(likelihood) is _lk.Bernoulli:
        shift, slope = _probit(likelihood)
        z = slope * (phi + shift) / _tf.sqrt(1.0 + slope ** 2 * tau2[:, None])
        log_p = _tf.where(y[:, None] > 0.5, _NORMAL.log_cdf(z),
                          _NORMAL.log_cdf(-z))
        return _tf.reduce_sum(log_p * weights[None, :], axis=1)
    expected = _tf.reduce_sum(_smoothed(likelihood, y, phi, tau2)
                              * weights[None, :], axis=1)
    sd = _tf.sqrt(var)
    feature = _feature_width(likelihood, tau2)
    hard = sd > feature
    if not bool(_tf.reduce_any(hard)):
        return expected
    # rows whose latent is wider than the feature: a mesh graded around it
    rows = _tf.where(hard)[:, 0]
    mur, sdr, yr, taur, featurer = (_tf.gather(t, rows)
                                    for t in (mu, sd, y, tau2, feature))
    nodes, log_weights = _mesh(sdr, yr - mur, featurer)
    log_weights = log_weights - 0.5 * (nodes / sdr[:, None]) ** 2 \
        - _tf.math.log(sdr)[:, None] - 0.5 * _np.log(2.0 * _np.pi)
    meshed = _tf.reduce_sum(_tf.exp(log_weights) * _smoothed(
        likelihood, yr, nodes + mur[:, None], taur), axis=1)
    return _tf.tensor_scatter_nd_update(expected, rows[:, None], meshed)


def site_derivatives(likelihood, y, mu, var, tau2):
    """`expected_log_likelihood` and its derivatives in the latent mean
    and variance, what a site update reads.

    Returns
    -------
    expected, d_mean, d_variance : Tensor
        ``[n]`` each.
    """
    with _tf.GradientTape() as tape:
        tape.watch([mu, var])
        expected = expected_log_likelihood(likelihood, y, mu, var, tau2)
        total = _tf.reduce_sum(expected)
    d_mean, d_variance = tape.gradient(total, [mu, var])
    return expected, d_mean, d_variance


def gauss_newton_precision(likelihood, mu, var, tau2):
    """The Gauss-Newton site precision, ``E_{N(μ, v)}[J² / V]``, ``J`` the
    derivative of ``E[y | φ]`` and ``V = Var[y | φ]``, the residual
    included -- a Fisher information, never negative, so a site updated
    with it is never clipped.

    For a location family ``J = 1`` and ``V`` the noise's variance plus
    ``τ²``; for the probit ``E[y | φ] = Φ(z)``, ``z`` the smoothed probit's
    argument, and ``V = Φ(z) (1 - Φ(z))``.

    Returns
    -------
    Tensor
        ``[n]``.

    Raises
    ------
    ValueError
        Where the noise has no finite variance (a Student's t with
        ``df <= 2``).
    """
    if type(likelihood) is _lk.Bernoulli:
        shift, slope = _probit(likelihood)
        roots, weights = _OUTER
        phi = mu[:, None] + _tf.sqrt(2.0 * var)[:, None] * roots[None, :]
        scale = slope / _tf.sqrt(1.0 + slope ** 2 * tau2[:, None])
        z = (phi + shift) * scale
        # pdf² / (Φ (1 - Φ)) in logarithms, the tails' two underflows
        # never divided one by the other
        log_fisher = -z ** 2 - _np.log(2.0 * _np.pi) \
            - _NORMAL.log_cdf(z) - _NORMAL.log_cdf(-z)
        fisher = scale ** 2 * _tf.exp(log_fisher)
        return _tf.reduce_sum(fisher * weights[None, :], axis=1)
    if type(likelihood) is _lk.Gaussian:
        noise = _tf.reshape(likelihood.parameters["noise"].get_value(), [])
    else:
        noise = _tf.reshape(likelihood._make_distribution(
            _tf.zeros([1, 1, 1], _tf.float64)).variance(), [])
    if not _np.isfinite(float(noise)):
        raise ValueError("%s's noise has no finite variance: no Gauss-Newton "
                         "update" % type(likelihood).__name__)
    return 1.0 / (noise + tau2)
