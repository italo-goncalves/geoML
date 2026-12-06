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
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""Samplers for completing what a measurement leaves unseen.

The E-step of stochastic EM (`docs/censoring-and-em.md`) draws, row by row,
the values a censored or missing entry could have taken, each bounded to an
interval: below a detection limit, above a reporting ceiling, or the whole
line. Four samplers, from exact to general, all vectorized over rows and
driven by a NumPy generator so a seeded run replays:

- `truncated_normal`, exact, for a Gaussian bounded to an interval;
- `grid_sample`, a fine grid in one dimension, for any density on a finite
  interval;
- `gaussian_gibbs`, for a Gaussian row with some columns bounded, one column
  at a time given the others (a linear link after the bounds);
- `metropolis_within_gibbs`, for any log-density of the row, a random-walk
  step per column with its size tuned toward an acceptance rate.

Arrays here are `(n_rows, n_columns)` float64 unless said otherwise; a
column not marked `hidden` is held at its value.
"""
import numpy as _np
import scipy.special as _sp


def truncated_normal(mean, sd, lower, upper, rng):
    """Draws from normals truncated to `[lower, upper]`.

    By the inverse CDF, taken in the tail nearer the interval so that an
    interval far out in either tail keeps its precision: an interval above
    the mean is mapped through the survival function, one below it through
    the CDF, each in logarithms.

    Parameters
    ----------
    mean, sd
        The normal's location and scale, broadcast together with the bounds.
    lower, upper
        The interval; infinities allowed.
    rng
        A `numpy.random.Generator`.

    Returns
    -------
    numpy.ndarray
        One draw per element of the broadcast shape.
    """
    mean, sd, lower, upper = _np.broadcast_arrays(
        *(_np.asarray(a, dtype=float) for a in (mean, sd, lower, upper)))
    a = (lower - mean) / sd
    b = (upper - mean) / sd
    u = rng.uniform(size=a.shape)
    # mirrored where the interval lies above the mean, so the arithmetic is
    # always in the lower tail, where log_ndtr keeps its precision
    flip = a > 0
    lo = _np.where(flip, -b, a)
    hi = _np.where(flip, -a, b)
    log_lo = _sp.log_ndtr(lo)
    log_hi = _sp.log_ndtr(hi)
    # log(Phi(lo) + u (Phi(hi) - Phi(lo))), as log_hi + log(u + (1-u) r)
    ratio = _np.exp(log_lo - log_hi)
    log_p = log_hi + _np.log(u + (1.0 - u) * ratio)
    z = _sp.ndtri_exp(log_p)
    z = _np.clip(z, lo, hi)
    return mean + sd * _np.where(flip, -z, z)


def grid_sample(log_density, lower, upper, rng, n_grid=257):
    """Draws from a one-dimensional density on a finite interval, one per
    row, by a fine grid.

    The density is read at `n_grid` points across each row's interval,
    treated as piecewise linear between them, and inverted exactly within
    the cell the uniform falls in. Accurate where the density is smooth on
    the grid's scale; for a density with a feature narrower than a cell use
    more points.

    Parameters
    ----------
    log_density
        A function of an `(n_rows, n_grid)` array of points returning the
        unnormalized log-density there, same shape.
    lower, upper
        `(n_rows,)` finite bounds.
    rng
        A `numpy.random.Generator`.
    n_grid
        Points per interval.

    Returns
    -------
    numpy.ndarray
        `(n_rows,)` draws.
    """
    lower = _np.asarray(lower, dtype=float)
    upper = _np.asarray(upper, dtype=float)
    if not (_np.all(_np.isfinite(lower)) and _np.all(_np.isfinite(upper))):
        raise ValueError("grid_sample needs finite bounds")
    t = _np.linspace(0.0, 1.0, n_grid)
    points = lower[:, None] + (upper - lower)[:, None] * t[None, :]
    log_f = _np.asarray(log_density(points), dtype=float)
    log_f = log_f - _np.max(log_f, axis=1, keepdims=True)
    f = _np.exp(log_f)
    width = (upper - lower)[:, None] / (n_grid - 1)
    mass = 0.5 * (f[:, 1:] + f[:, :-1]) * width
    cum = _np.cumsum(mass, axis=1)
    target = rng.uniform(size=lower.shape) * cum[:, -1]
    cell = _np.minimum(
        _np.sum(cum < target[:, None], axis=1), n_grid - 2)
    rows = _np.arange(lower.size)
    left = cum[rows, cell] - mass[rows, cell]
    need = target - left
    f0, f1 = f[rows, cell], f[rows, cell + 1]
    h = width[:, 0]
    # within the cell the density runs linearly from f0 to f1, so the mass
    # to a point s along it is f0 s + (f1 - f0) s^2 / (2 h): a quadratic
    # in the form without the cancellation, flat cells included
    slope = (f1 - f0) / h
    with _np.errstate(divide="ignore", invalid="ignore"):
        s = 2 * need / (f0 + _np.sqrt(_np.maximum(
            f0 ** 2 + 2 * slope * need, 0.0)))
    s = _np.clip(_np.nan_to_num(s), 0.0, h)
    return points[rows, cell] + s


def gaussian_gibbs(x, mean, precision, lower, upper, hidden, rng, sweeps=1):
    """Sweeps of Gibbs sampling over the hidden columns of Gaussian rows
    bounded to boxes.

    Each row is normal with `mean` and `precision` (one matrix for every
    row, or one per row), restricted to `[lower, upper]` column by column.
    A sweep draws every hidden column in turn from its normal given the
    row's other columns, truncated to its bounds: exact conditionals, so
    the chain leaves the bounded normal invariant.

    Parameters
    ----------
    x
        The chain's state, `(n_rows, d)`; hidden entries must lie within
        their bounds. Not modified.
    mean
        `(n_rows, d)`.
    precision
        `(d, d)` or `(n_rows, d, d)`, symmetric positive definite.
    lower, upper
        `(n_rows, d)`.
    hidden
        `(n_rows, d)` boolean: which entries are drawn.
    rng
        A `numpy.random.Generator`.
    sweeps
        Passes over the columns.

    Returns
    -------
    numpy.ndarray
        The state after the sweeps.
    """
    x = _np.array(x, dtype=float)
    mean = _np.asarray(mean, dtype=float)
    precision = _np.asarray(precision, dtype=float)
    if precision.ndim == 2:
        precision = _np.broadcast_to(precision, (x.shape[0],) + precision.shape)
    hidden = _np.asarray(hidden, dtype=bool)
    d = x.shape[1]
    for _ in range(sweeps):
        for j in range(d):
            rows = hidden[:, j]
            if not rows.any():
                continue
            p = precision[rows, j, :]
            centred = x[rows] - mean[rows]
            centred[:, j] = 0.0
            p_jj = p[:, j]
            m = mean[rows, j] - _np.sum(p * centred, axis=1) / p_jj
            x[rows, j] = truncated_normal(
                m, 1.0 / _np.sqrt(p_jj), lower[rows, j], upper[rows, j], rng)
    return x


def metropolis_within_gibbs(x, log_density, lower, upper, hidden, rng,
                            step=None, sweeps=1, target_rate=0.44,
                            adapt=True):
    """Sweeps of random-walk Metropolis over the hidden columns, one column
    at a time.

    A proposal moves one column of every row by a normal step and is
    accepted on the ratio of the row's log-density; a proposal outside the
    column's bounds is refused, which is exact for a target that is zero
    there. With `adapt`, each column's step size moves after every sweep
    toward `target_rate` (0.44, the optimum for one dimension), in the
    log, by the gap between the acceptance it saw and the target; the
    caller carries the step into the next call, so the tuning settles over
    the cycles.

    Parameters
    ----------
    x
        `(n_rows, d)`; hidden entries within their bounds. Not modified.
    log_density
        A function of an `(n_rows, d)` array returning the rows'
        unnormalized log-density, `(n_rows,)`.
    lower, upper
        `(n_rows, d)`.
    hidden
        `(n_rows, d)` boolean.
    rng
        A `numpy.random.Generator`.
    step
        `(d,)` step sizes; ones when omitted.
    sweeps
        Passes over the columns.
    target_rate
        The acceptance the tuning aims at.
    adapt
        Whether to tune the steps.

    Returns
    -------
    x : numpy.ndarray
        The state after the sweeps.
    step : numpy.ndarray
        The steps, tuned.
    rate : numpy.ndarray
        `(d,)` acceptance over the sweeps, NaN for a column with nothing
        hidden.
    """
    x = _np.array(x, dtype=float)
    hidden = _np.asarray(hidden, dtype=bool)
    d = x.shape[1]
    step = _np.ones(d) if step is None else _np.array(step, dtype=float)
    accepted = _np.zeros(d)
    tried = _np.zeros(d)
    current = _np.asarray(log_density(x), dtype=float)
    for _ in range(sweeps):
        for j in range(d):
            rows = hidden[:, j]
            if not rows.any():
                continue
            proposal = x.copy()
            proposal[rows, j] = x[rows, j] \
                + step[j] * rng.standard_normal(int(rows.sum()))
            inside = (proposal[:, j] >= lower[:, j]) \
                & (proposal[:, j] <= upper[:, j])
            moving = rows & inside
            candidate = current.copy()
            if moving.any():
                candidate[moving] = _np.asarray(
                    log_density(proposal), dtype=float)[moving]
            u = rng.uniform(size=x.shape[0])
            with _np.errstate(invalid="ignore", over="ignore"):
                accept = moving & (_np.log(u) < candidate - current)
            x[accept, j] = proposal[accept, j]
            current[accept] = candidate[accept]
            accepted[j] += accept.sum()
            tried[j] += rows.sum()
            if adapt:
                rate = accept.sum() / rows.sum()
                step[j] *= _np.exp(rate - target_rate)
    with _np.errstate(invalid="ignore"):
        rate = accepted / tried
    return x, step, rate
