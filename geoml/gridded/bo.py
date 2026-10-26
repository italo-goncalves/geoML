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

"""Bayesian optimization of a noisy black box over a box, in NumPy and
SciPy: how `GriddedVGP` searches its hyperparameters.

Ported from the Kronecker GP research project (`experiments/bo.py`), where
it beat a particle swarm at equal evaluations (its E13). The box is mapped
to the unit cube. The first design is the starting point and ``2 D``
scrambled Sobol points. The surrogate is an exact GP with a Matérn 5/2
kernel (one length per dimension, maximum a posteriori, the constant mean
profiled out) on a monotone warp of the values,
``w = -log(1 + (f_max - f) / s0)``, which compresses the very bad regions
of the box -- objective differences of thousands of nats -- without moving
the maximizer, plus each evaluation's own noise (its standard error mapped
through the warp) and one fitted nugget. The acquisition is expected
improvement on the surrogate's mean, the best posterior mean among the
evaluated points as the incumbent, maximized by L-BFGS-B from the best of
random candidates and perturbations of the best points. The answer is the
evaluated point with the best posterior mean, re-evaluated with an
independent key among the next best (`maximize`), because a stochastic
objective rewards the candidates whose error happened to be favourable.

References
----------
Jones, D. R., Schonlau, M. & Welch, W. J. (1998). Efficient global
optimization of expensive black-box functions. Journal of Global
Optimization 13, 455-492.

Picheny, V., Wagner, T. & Ginsbourger, D. (2013). A benchmark of
kriging-based infill criteria for noisy optimization. Structural and
Multidisciplinary Optimization 48, 607-626.
"""

import time
import warnings
from typing import NamedTuple

import numpy as _np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.stats import qmc

_SQ5 = _np.sqrt(5.0)
# the surrogate's own hyperparameters, in logs: lengths in the unit cube,
# signal variance and nugget of the standardized warped values
_LENGTH_BOUNDS = (_np.log(0.03), _np.log(10.0))
_SIGNAL_BOUNDS = (_np.log(0.05), _np.log(20.0))
_NUGGET_BOUNDS = (_np.log(1e-8), _np.log(0.3))

# s0 of the warp, in nats
WARP_SCALE = 10.0
# multiplies the standard errors handed to the surrogate: one, the research
# found them accurate (its E15)
STANDARD_ERROR_FACTOR = 1.0
# surrogate fits: starts, the iterations of each, and how often the full
# number of starts is used rather than the previous solution alone
_RESTARTS = 4
_FIT_ITERATIONS = 100
_FULL_FIT_EVERY = 10
# the acquisition: random candidates and the L-BFGS-B starts among them
_CANDIDATES = 2000
_STARTS = 8


def matern52(u1, u2, lengths, signal):
    """The surrogate's kernel between the rows of two arrays."""
    d = (u1[:, None, :] - u2[None, :, :]) / lengths
    r = _np.sqrt(_np.maximum(_np.sum(d * d, axis=-1), 0.0))
    return signal * (1.0 + _SQ5 * r + (5.0 / 3.0) * r * r) * _np.exp(-_SQ5 * r)


class Surrogate:
    """A GP fitted to standardized values, with gradients at a point.

    Parameters
    ----------
    u : ndarray
        ``[n, D]`` points in the unit cube.
    z : ndarray
        ``[n]`` standardized warped values.
    noise : ndarray
        ``[n]`` their noise variances, in the same units.
    lengths : ndarray
        ``[D]``.
    signal, nugget : float
    """

    def __init__(self, u, z, noise, lengths, signal, nugget):
        self.u, self.z = u, z
        self.lengths, self.signal, self.nugget = lengths, signal, nugget
        k = matern52(u, u, lengths, signal) + _np.diag(noise + nugget + 1e-10)
        self.chol = cho_factor(k, lower=True, check_finite=False)
        one = _np.ones(len(z))
        k_one = cho_solve(self.chol, one, check_finite=False)
        self.mean = float(k_one @ z / (k_one @ one))
        self.alpha = cho_solve(self.chol, z - self.mean, check_finite=False)

    def predict(self, u):
        """Mean and variance of the latent function at the rows of ``u``,
        the uncertainty of the constant mean left out."""
        ks = matern52(_np.atleast_2d(u), self.u, self.lengths, self.signal)
        v = solve_triangular(self.chol[0], ks.T, lower=True,
                             check_finite=False)
        return self.mean + ks @ self.alpha, \
            _np.maximum(self.signal - _np.sum(v * v, axis=0), 1e-12)

    def predict_gradient(self, u):
        """Mean and variance at one point and their gradients there."""
        u = _np.asarray(u, float)
        diff = (u[None, :] - self.u) / self.lengths ** 2
        r = _np.sqrt(_np.sum(((u[None, :] - self.u) / self.lengths) ** 2,
                             axis=1))
        e = _np.exp(-_SQ5 * r)
        k = self.signal * (1.0 + _SQ5 * r + (5.0 / 3.0) * r * r) * e
        dk = -self.signal * (5.0 / 3.0) * ((1.0 + _SQ5 * r) * e)[:, None] \
            * diff
        k_solved = cho_solve(self.chol, k, check_finite=False)
        return (self.mean + k @ self.alpha, max(self.signal - k @ k_solved,
                                                1e-12),
                dk.T @ self.alpha, -2.0 * dk.T @ k_solved)


def _squared_differences(u):
    return (u.T[:, :, None] - u.T[:, None, :]) ** 2


def _negative_log_likelihood(p, d2, z, noise, n_dim):
    # the surrogate's MAP objective in p = [log lengths, log signal,
    # log nugget], the constant mean profiled out, and its gradient: with
    # a = K⁻¹ (z - m), ½ tr((K⁻¹ - a aᵀ) dK); log-normal priors on the
    # lengths (median 0.5 of the cube) and the signal (median 1), log-sd 1.5
    lengths, signal, nugget = _np.exp(p[:n_dim]), _np.exp(p[n_dim]), \
        _np.exp(p[n_dim + 1])
    r2 = _np.tensordot(1.0 / lengths ** 2, d2, axes=(0, 0))
    r = _np.sqrt(_np.maximum(r2, 0.0))
    e = _np.exp(-_SQ5 * r)
    k_free = signal * (1.0 + _SQ5 * r + (5.0 / 3.0) * r2) * e
    n = len(z)
    try:
        c = cho_factor(k_free + _np.diag(noise + nugget + 1e-10), lower=True,
                       check_finite=False)
    except _np.linalg.LinAlgError:
        return 1e10, _np.zeros_like(p)
    one = _np.ones(n)
    k_one = cho_solve(c, one, check_finite=False)
    residual = z - k_one @ z / (k_one @ one)
    a = cho_solve(c, residual, check_finite=False)
    value = 0.5 * residual @ a + _np.sum(_np.log(_np.diag(c[0])))
    w = cho_solve(c, _np.eye(n), check_finite=False) - _np.outer(a, a)
    g = _np.zeros_like(p)
    bk = signal * (5.0 / 3.0) * (1.0 + _SQ5 * r) * e * w
    for j in range(n_dim):
        g[j] = 0.5 * _np.sum(bk * d2[j]) / lengths[j] ** 2
    g[n_dim] = 0.5 * _np.sum(w * k_free)
    g[n_dim + 1] = 0.5 * nugget * _np.trace(w)
    prior = 0.5 * _np.sum(((p[:n_dim] - _np.log(0.5)) / 1.5) ** 2) \
        + 0.5 * (p[n_dim] / 1.5) ** 2
    g[:n_dim] += (p[:n_dim] - _np.log(0.5)) / 1.5 ** 2
    g[n_dim] += p[n_dim] / 1.5 ** 2
    return float(value + prior), g


def fit_surrogate(u, z, noise, rng, previous=None, restarts=_RESTARTS):
    """The maximum a posteriori surrogate, started from ``previous`` (its
    log hyperparameters) and from random points up to ``restarts`` in all.

    Returns
    -------
    surrogate : Surrogate
    p : ndarray
        Its log hyperparameters.
    """
    n_dim = u.shape[1]
    bounds = [_LENGTH_BOUNDS] * n_dim + [_SIGNAL_BOUNDS, _NUGGET_BOUNDS]
    starts = [] if previous is None else [
        _np.clip(previous, [b[0] for b in bounds], [b[1] for b in bounds])]
    while len(starts) < restarts:
        starts.append(_np.r_[rng.uniform(_np.log(0.1), _np.log(2.0), n_dim),
                             0.0, _np.log(1e-3)])
    d2 = _squared_differences(u)
    best = None
    for p0 in starts:
        try:
            r = minimize(_negative_log_likelihood, p0,
                         args=(d2, z, noise, n_dim), jac=True,
                         method="L-BFGS-B", bounds=bounds,
                         options=dict(maxiter=_FIT_ITERATIONS))
        except (_np.linalg.LinAlgError, FloatingPointError):
            continue
        if _np.isfinite(r.fun) and (best is None or r.fun < best.fun):
            best = r
    p = _np.asarray(best.x) if best is not None else starts[0]
    return Surrogate(u, z, noise, _np.exp(p[:n_dim]), _np.exp(p[n_dim]),
                     _np.exp(p[n_dim + 1])), p


def warp(f, standard_error):
    """The values standardized after ``w = -log(1 + (f_max - f) / s0)``,
    the non-finite ones placed at twice the largest finite gap.

    Returns
    -------
    z : ndarray
        Standardized warped values.
    noise : ndarray
        Their noise variances, the standard errors through the warp.
    w : ndarray
        The warped values before standardizing.
    """
    f = _np.asarray(f, float)
    ok = _np.isfinite(f)
    top = f[ok].max() if _np.any(ok) else 0.0
    gap = _np.where(ok, top - _np.where(ok, f, 0.0), _np.nan)
    gap = _np.where(ok, gap, 2.0 * _np.nanmax(gap) if _np.any(ok) else 0.0)
    w = -_np.log1p(gap / WARP_SCALE)
    se = _np.nan_to_num(_np.asarray(standard_error, float), nan=0.0)
    se_w = STANDARD_ERROR_FACTOR * se / (WARP_SCALE + gap)
    sd = max(float(_np.std(w)), 1e-12)
    return (w - w.mean()) / sd, (se_w / sd) ** 2, w


def _expected_improvement(u, surrogate, incumbent):
    mu, var, g_mu, g_var = surrogate.predict_gradient(u)
    s = _np.sqrt(var)
    z = (mu - incumbent) / s
    cdf = float(ndtr(z))
    pdf = float(_np.exp(-0.5 * z * z) / _np.sqrt(2 * _np.pi))
    return s * (z * cdf + pdf), cdf * g_mu + pdf * g_var / (2.0 * s)


class Search(NamedTuple):
    """The evaluations of `bayes_opt`.

    Attributes
    ----------
    x : ndarray
        ``[n, D]`` evaluated points, in the caller's space.
    value : ndarray
        ``[n]``, minus infinity where an evaluation failed.
    standard_error : ndarray
        ``[n]``, zero where none was reported.
    seconds : float
        Time spent in the objective.
    overhead : float
        Time spent by the search itself.
    """
    x: _np.ndarray
    value: _np.ndarray
    standard_error: _np.ndarray
    seconds: float
    overhead: float


def bayes_opt(function, x0, bounds, budget, rng, callback=None):
    """Maximize ``function(x)`` -- a value, or a value and its standard
    error -- over a box.

    Parameters
    ----------
    function : callable
    x0 : array_like
        ``[D]``, evaluated first.
    bounds : array_like
        ``[D, 2]``.
    budget : int
        Evaluations, the first design included.
    rng : numpy.random.Generator
    callback : callable, optional
        Called after each evaluation with the number done and the value.

    Returns
    -------
    Search
    """
    bounds = _np.asarray(bounds, float)
    lo, hi = bounds[:, 0], bounds[:, 1]
    n_dim = len(lo)
    n_init = 2 * n_dim + 1
    u0 = _np.clip((_np.asarray(x0, float) - lo) / (hi - lo), 0.0, 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sobol = qmc.Sobol(n_dim, scramble=True, seed=rng).random(n_init - 1)
    points = [u0] + list(sobol)
    values, errors = [], []
    seconds = overhead = 0.0

    def evaluate(u):
        nonlocal seconds
        start = time.perf_counter()
        out = function(lo + u * (hi - lo))
        seconds += time.perf_counter() - start
        v, s = out if isinstance(out, tuple) else (out, 0.0)
        values.append(float(v) if _np.isfinite(v) else -_np.inf)
        errors.append(float(s))
        if callback is not None:
            callback(len(values), values[-1])

    for u in points[:min(n_init, budget)]:
        evaluate(u)
    points = points[:len(values)]
    previous, fits = None, 0
    while len(values) < budget:
        start = time.perf_counter()
        u = _np.array(points)
        z, noise, _ = warp(values, errors)
        full = previous is None or fits % _FULL_FIT_EVERY == 0
        surrogate, previous = fit_surrogate(
            u, z, noise, rng, previous, _RESTARTS if full else 1)
        fits += 1
        mu_seen, _ = surrogate.predict(u)
        incumbent = float(mu_seen.max())
        near = u[_np.argsort(-mu_seen)[:3]][rng.integers(0, 3,
                                                         _CANDIDATES // 2)]
        candidates = _np.vstack([
            rng.random((_CANDIDATES // 2, n_dim)),
            _np.clip(near + 0.05 * rng.standard_normal(near.shape), 0.0,
                     1.0)])
        mu_c, var_c = surrogate.predict(candidates)
        s = _np.sqrt(var_c)
        zc = (mu_c - incumbent) / s
        ei = s * (zc * ndtr(zc) + _np.exp(-0.5 * zc * zc) / _np.sqrt(2 * _np.pi))
        order = _np.argsort(-ei)[:_STARTS]
        best_u, best_ei = candidates[order[0]], ei[order[0]]
        for i in order:
            r = minimize(lambda x: tuple(-v for v in _expected_improvement(
                x, surrogate, incumbent)), candidates[i], jac=True,
                         method="L-BFGS-B", bounds=[(0.0, 1.0)] * n_dim,
                         options=dict(maxiter=50))
            if -r.fun > best_ei:
                best_u, best_ei = _np.clip(r.x, 0.0, 1.0), -r.fun
        # nothing to gain, or a point already evaluated: explore instead
        if best_ei < 1e-12 or _np.min(_np.max(_np.abs(u - best_u),
                                              axis=1)) < 1e-6:
            best_u = candidates[int(_np.argmax(var_c))]
        overhead += time.perf_counter() - start
        points.append(best_u)
        evaluate(best_u)
    return Search(lo + _np.array(points) * (hi - lo), _np.array(values),
                  _np.array(errors), seconds, overhead)


def best_point(search, bounds, rng):
    """The evaluated point with the highest posterior mean of a surrogate
    fitted to every evaluation, and the order of the rest by that mean."""
    bounds = _np.asarray(bounds, float)
    u = (search.x - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
    z, noise, _ = warp(search.value, search.standard_error)
    surrogate, _ = fit_surrogate(u, z, noise, rng, restarts=2)
    mu, _ = surrogate.predict(u)
    order = _np.argsort(-mu)
    return int(order[0]), order


class Choice(NamedTuple):
    """What `maximize` chose.

    Attributes
    ----------
    x : ndarray
    value : float
        The chosen point's re-evaluated value.
    standard_error : float
    search : Search
    """
    x: _np.ndarray
    value: float
    standard_error: float
    search: Search


def maximize(function, x0, bounds, budget, rng, guard=5, callback=None):
    """`bayes_opt`, then a guard against the objective's own error.

    The ``guard`` distinct evaluated points with the best posterior means,
    and ``x0``, are evaluated again with an independent key, and the best
    of those second values wins -- an objective estimated by sampling
    rewards the points whose error happened to fall their way.

    Parameters
    ----------
    function : callable
        ``function(x, independent) -> (value, standard_error)``;
        ``independent`` asks for the second key. A value of minus infinity
        means the evaluation failed.
    x0, bounds, budget, rng, callback
        As in `bayes_opt`.
    guard : int
        Points re-evaluated; zero skips the guard, for an objective with no
        error.

    Returns
    -------
    Choice

    Raises
    ------
    RuntimeError
        If every evaluation failed.
    """
    search = bayes_opt(lambda x: function(x, False), x0, bounds, budget, rng,
                       callback)
    if not _np.any(_np.isfinite(search.value)):
        raise RuntimeError("every one of the %d evaluations failed"
                           % len(search.value))
    best, order = best_point(search, bounds, rng)
    if guard <= 0:
        return Choice(search.x[best], float(search.value[best]),
                      float(search.standard_error[best]), search)
    candidates, seen = [], set()
    for i in order:
        if not _np.isfinite(search.value[i]):
            continue
        key = search.x[i].tobytes()
        if key not in seen:
            seen.add(key)
            candidates.append(search.x[i])
        if len(candidates) >= guard:
            break
    x0 = _np.clip(_np.asarray(x0, float), bounds[:, 0], bounds[:, 1])
    if x0.tobytes() not in seen:
        candidates.append(x0)
    again = [function(x, True) for x in candidates]
    values = [v if _np.isfinite(v) else -_np.inf for v, _ in again]
    j = int(_np.argmax(values))
    if not _np.isfinite(values[j]):
        warnings.warn("every re-evaluation of the guard failed; keeping the "
                      "search's best")
        return Choice(search.x[best], float(search.value[best]),
                      float(search.standard_error[best]), search)
    return Choice(candidates[j], float(values[j]), float(again[j][1]),
                  search)


def maximize_cooperative(function, x0, bounds, blocks, budget, rng, guard=5,
                         callback=None, rounds=2):
    """`maximize` one block of coordinates at a time, the others held where
    they stand, cycling over the blocks ``rounds`` times: the cooperative
    search, for a network whose parameters fall into one block per node and
    are too many for one surrogate.

    Each block gets an equal share of the budget per round, at least its
    first design and two more; a block's search starts where the block
    stands, so its chosen point is never one the search has not seen.

    Parameters
    ----------
    function, x0, bounds, budget, rng, guard, callback
        As in `maximize`; ``budget`` is the total over every block and
        round, the callback counting evaluations across them.
    blocks : list of array_like
        Each block's coordinates, together covering ``x0``'s.
    rounds : int
        Passes over the blocks.

    Returns
    -------
    Choice
        ``search`` is the last block's.
    """
    bounds = _np.asarray(bounds, float)
    x = _np.clip(_np.array(x0, dtype=float), bounds[:, 0], bounds[:, 1])
    blocks = [_np.asarray(b, dtype=int) for b in blocks if len(b)]
    share = budget // (rounds * len(blocks))
    done = 0
    choice = None
    for _ in range(rounds):
        for block in blocks:
            evaluations = max(share, 2 * len(block) + 3)

            def part(z, independent, block=block):
                trial = x.copy()
                trial[block] = z
                return function(trial, independent)

            def counted(n, value, offset=done):
                if callback is not None:
                    callback(offset + n, value)

            choice = maximize(part, x[block], bounds[block], evaluations, rng,
                              guard=guard, callback=counted)
            x[block] = choice.x
            done += evaluations
    return Choice(x, choice.value, choice.standard_error, choice.search)
