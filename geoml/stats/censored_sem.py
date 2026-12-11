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
"""The E-step of `CensoredSimplex`: completing a composition's latent row.

A composition `x` is the image of a latent row `w` under a simplex
warping's way back, ``x_k = share_k(w_k - tau)`` with
``share_k(b) = m_k [1 + alpha b]_+ ** (1/alpha)`` and `tau` making the
parts sum to one (`geoml.stats.censored`); the links after the warping take
`w` to the space of the latent `f`, where the noise is Gaussian. Nothing of
`w` is observed directly: a positive part fixes ``w_k - tau`` to its
forward value `b_k`, a zero puts ``w_k - tau`` at or below the threshold
``t0 = -1/alpha``, and a part not assayed shares, with the others not
assayed, what the observed parts leave of the whole (`R`). The E-step draws
`w` given `f` from its distribution on that set, and the M-step trains the
links and the noise on the completed rows, the simplex warping held.

The set is parametrized per row, so that every constraint is a box:

- **R = 0** (every part is observed, or the parts not assayed must be
  zero): `tau` and, for each zero or missing part, ``u_k = w_k - tau``
  below `t0`. The map to `w` is linear with unit Jacobian.
- **R > 0**: each missing part's `w_m`, free, and each zero's `u_k` below
  `t0`; `tau` is solved from ``sum_M share(w_m - tau) = R``. Changing to
  these coordinates from `w` itself -- through the positive parts'
  ``r_P = w_P - tau``, observed -- costs the Jacobian
  ``(G_M + G_P) / G_M``, `G` the sum of ``d share / d b`` over a set of
  parts.

The density is then the latent Gaussian's through the links, the links'
log-determinant included, so the links may mix the parts. Each row is
sampled by Metropolis-within-Gibbs (`geoml.stats.mcmc`). Design record
`docs/censoring-and-em.md`, stage 8.
"""
import numpy as _np
import tensorflow as _tf

import geoml.stats.mcmc as _mcmc

# below this the observed parts leave nothing for the parts not assayed
_WHOLE = 1e-10


class _Power:
    """The share of one part and its slope, in NumPy, off a simplex
    warping: `PowerSimplex` at its power or `ScaledSimplex` (power 1)."""

    def __init__(self, warping):
        import geoml.warping as _warp
        self.m = _np.asarray(warping.scale, dtype=float).ravel()
        if isinstance(warping, _warp.PowerSimplex):
            alpha = float(_np.asarray(
                warping.parameters["alpha"].get_value()).ravel()[0])
            self.small = alpha < warping._SMALL
        else:
            alpha, self.small = 1.0, False
        self.alpha = 1.0 if self.small else alpha
        self.t0 = -_np.inf if self.small else -1.0 / self.alpha

    def forward(self, x, cols):
        """`b`, the forward value of positive shares."""
        ratio = x / self.m[cols]
        if self.small:
            return _np.log(ratio)
        return _np.expm1(self.alpha * _np.log(ratio)) / self.alpha

    def share(self, b, cols):
        m = self.m[cols]
        if self.small:
            return m * _np.exp(b)
        inner = 1.0 + self.alpha * b
        with _np.errstate(divide="ignore", invalid="ignore"):
            out = m * _np.where(inner > 0, inner, 1.0) ** (1.0 / self.alpha)
        return _np.where(inner > 0, out, 0.0)

    def slope(self, b, cols):
        """``d share / d b``."""
        m = self.m[cols]
        if self.small:
            return m * _np.exp(b)
        inner = 1.0 + self.alpha * b
        with _np.errstate(divide="ignore", invalid="ignore"):
            out = m * _np.where(inner > 0, inner, 1.0) \
                ** (1.0 / self.alpha - 1.0)
        return _np.where(inner > 0, out, 0.0)


class SimplexCompletion:
    """The chain state of one composition's completion: per row, the
    coordinates above, which of them are drawn, their bounds, and the
    Metropolis steps. Opaque to the driver, which hands it back to
    `complete` every cycle.

    Parameters
    ----------
    likelihood
        The `CensoredSimplex`.
    y, has_value
        `(n_rows, d)` shares as fractions of the whole and the mask of the
        parts assayed, every row of the data.
    """

    def __init__(self, likelihood, y, has_value):
        self.likelihood = likelihood
        held = _np.asarray(has_value) == 1.0
        # every row holding a part: its latent row is never observed, its
        # shift at least is always drawn
        self.rows = _np.flatnonzero(_np.any(held, axis=1))
        y = _np.asarray(y, dtype=float)[self.rows]
        held = held[self.rows]
        n, d = y.shape
        self.d = d
        self.positive = held & (_np.nan_to_num(y) > 0)
        self.zero = held & ~self.positive
        self.missing = ~held
        self.y = _np.where(self.positive, y, 0.0)
        remainder = 1.0 - self.y.sum(axis=1)
        self.R = _np.where(self.missing.any(axis=1) & (remainder > _WHOLE),
                           _np.clip(remainder, 0.0, 1.0), 0.0)
        self.free = self.R > 0           # tau solved from the missing parts

        hidden = _np.zeros((n, d + 1), dtype=bool)
        hidden[:, 0] = ~self.free
        hidden[:, 1:] = self.zero | self.missing
        self.hidden = hidden
        self.step = None
        self.rate = None
        self.state = None

    @property
    def n_hidden(self):
        return int(self.hidden.sum())

    def _bounds(self, power):
        n, d = self.y.shape
        lower = _np.full((n, d + 1), -_np.inf)
        upper = _np.full((n, d + 1), _np.inf)
        # a zero, and a part not assayed where nothing is left for it, lies
        # at or below the threshold; a part not assayed that shares the
        # remainder is free
        below = self.zero | (self.missing & ~self.free[:, None])
        upper[:, 1:] = _np.where(below, power.t0, _np.inf)
        return lower, upper

    def _tau(self, power, w_missing):
        """`tau` for the rows that solve for it: ``sum_M share(w_m - tau)
        = R``, by bisection, the sum falling as `tau` rises."""
        n, d = w_missing.shape
        cols = _np.broadcast_to(_np.arange(d), (n, d))
        live = self.missing
        top = _np.where(live, w_missing, -_np.inf).max(axis=1)
        # at `hi` every part not assayed is at or below its threshold, at
        # `lo` the largest one alone holds the remainder
        span = 50.0 if not _np.isfinite(power.t0) else -power.t0
        hi = top + span + 1.0
        r = _np.maximum(self.R, _WHOLE)
        lo = _np.full(n, _np.inf)
        for k in range(d):
            reach = w_missing[:, k] - power.forward(r, _np.full(n, k))
            lo = _np.where(live[:, k], _np.minimum(lo, reach), lo)
        lo = lo - 1.0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            total = _np.where(live, power.share(w_missing - mid[:, None],
                                                cols), 0.0).sum(axis=1)
            above = total > r
            lo = _np.where(above, mid, lo)
            hi = _np.where(above, hi, mid)
        return 0.5 * (lo + hi)

    def rows_of(self, state, power):
        """`w` and the log-Jacobian of the coordinates, from a state."""
        n, d = self.y.shape
        cols = _np.broadcast_to(_np.arange(d), (n, d))
        b = _np.zeros((n, d))
        b[self.positive] = power.forward(self.y[self.positive],
                                         cols[self.positive])
        coords = state[:, 1:]
        tau = state[:, 0].copy()
        if self.free.any():
            tau[self.free] = self._tau(power, coords)[self.free]
        w = _np.where(self.positive, b + tau[:, None],
                      _np.where(self.missing & self.free[:, None], coords,
                                coords + tau[:, None]))
        log_jac = _np.zeros(n)
        if self.free.any():
            g = power.slope(w - tau[:, None], cols)
            g_m = _np.where(self.missing, g, 0.0).sum(axis=1)
            g_p = _np.where(self.positive, g, 0.0).sum(axis=1)
            with _np.errstate(divide="ignore"):
                log_jac = _np.where(self.free, _np.log(g_m + g_p)
                                    - _np.log(g_m), 0.0)
        return w, log_jac

    def _start(self, power, f):
        """A first state inside the set: the latent row the links put at
        `f`, shifted to fit the positive parts, the bounded coordinates
        just under their bound."""
        n, d = self.y.shape
        cols = _np.broadcast_to(_np.arange(d), (n, d))
        guess = _np.asarray(self.likelihood._links_chain.backward(
            _tf.constant(f, _tf.float64)), dtype=float)
        b = _np.zeros((n, d))
        b[self.positive] = power.forward(self.y[self.positive],
                                         cols[self.positive])
        count = self.positive.sum(axis=1)
        tau = _np.where(count > 0,
                        _np.where(self.positive, guess - b, 0.0).sum(axis=1)
                        / _np.maximum(count, 1), 0.0)
        state = _np.zeros((n, d + 1))
        state[:, 0] = tau
        state[:, 1:] = _np.where(self.missing & self.free[:, None], guess,
                                 0.0)
        lower, upper = self._bounds(power)
        bounded = _np.isfinite(upper)
        state = _np.where(bounded, _np.minimum(state, upper - 1.0), state)
        return state

    def complete(self, f, rng, sweeps=1):
        """One E-step: new latent rows given latent draws `f` at the rows
        (`(len(rows), d)`, in the space the noise lives in).

        Returns
        -------
        numpy.ndarray
            The completed latent rows `w`, `(len(rows), d)`, in the space
            the simplex warping leads into.
        """
        power = _Power(self.likelihood._simplex)
        f = _np.asarray(f, dtype=float)
        if self.state is None:
            self.state = self._start(power, f)
        lower, upper = self._bounds(power)
        self.state = _np.clip(self.state, lower, upper)
        self.state, self.step, self.rate = _mcmc.metropolis_within_gibbs(
            self.state, self._log_density(power, f), lower, upper,
            self.hidden, rng, step=self.step, sweeps=sweeps)
        return self.rows_of(self.state, power)[0]

    def _log_density(self, power, f):
        lik = self.likelihood
        chain = lik._links_chain
        noise = _np.asarray(lik.parameters["noise"].get_value().numpy(),
                            dtype=float).ravel()

        def log_density(state):
            # a proposal past a part's reach makes infinities, read as
            # outside the set
            with _np.errstate(invalid="ignore", divide="ignore",
                              over="ignore"):
                w, log_jac = self.rows_of(state, power)
                z, log_det = chain.forward(_tf.constant(w, _tf.float64))
                z = _np.asarray(z, dtype=float)
                out = -0.5 * (((z - f) ** 2) / noise[None, :]).sum(axis=1) \
                    + _np.asarray(log_det, dtype=float) + log_jac
            return _np.where(_np.isfinite(out), out, -_np.inf)
        return log_density
