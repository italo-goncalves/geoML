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
assayed, what the observed parts leave of the whole (`R`). A part held below
or above a detection limit shares `R` the same way, its share kept on its
side of the limit (below takes the zero with it, above does not). The
E-step draws
`w` given `f` from its distribution on that set, and the M-step trains the
links and the noise on the completed rows, the simplex warping held.

The set is parametrized per row, so that every constraint is a box:

- **R = 0** (every part is observed, or the parts sharing the remainder
  must be zero): `tau` and, for each zero or sharing part,
  ``u_k = w_k - tau`` below `t0`. The map to `w` is linear with unit
  Jacobian, so where the links are affine the row is a Gaussian bounded to
  a box and is drawn by exact Gibbs.
- **R > 0**: each sharing part's `w_m`, free, and each zero's `u_k` below
  `t0`; `tau` is solved from ``sum_M share(w_m - tau) = R``, and a limit
  is a bound on ``share(w_m - tau)``, outside which the density is zero.
  Changing to
  these coordinates from `w` itself -- through the positive parts'
  ``r_P = w_P - tau``, observed -- costs the Jacobian
  ``(G_M + G_P) / G_M``, `G` the sum of ``d share / d b`` over a set of
  parts.

The density is then the latent Gaussian's through the links, the links'
log-determinant included, so the links may mix the parts. A link may also
drop directions (`PCA` to fewer components): the one a shift of `w`
crosses with every part on one side, behind affine links, is pinned -- `w`
is moved along its shift onto the plane the link goes back to, which no
composition sees, and a row solving for its shift is held to it by a
standard normal on how far it is moved; any other is given the spread the
data left along it (`geoml.stats.completion.Discarded`). A row with
`R > 0` is sampled by Metropolis-within-Gibbs (`geoml.stats.mcmc`). Design
record
`docs/censoring-and-em.md`, stage 8.
"""
import numpy as _np
import tensorflow as _tf

import geoml.stats.completion as _completion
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
    censoring
        `(n_rows, d)` censoring codes: -1 where the part lies below the
        share held, +1 above it. None for none.
    """

    def __init__(self, likelihood, y, has_value, censoring=None):
        self.likelihood = likelihood
        held = _np.asarray(has_value) == 1.0
        codes = _np.zeros(held.shape) if censoring is None \
            else _np.where(held, _np.asarray(censoring, dtype=float), 0.0)
        # every row holding a part: its latent row is never observed, its
        # shift at least is always drawn
        self.rows = _np.flatnonzero(_np.any(held, axis=1))
        y = _np.asarray(y, dtype=float)[self.rows]
        held = held[self.rows]
        codes = codes[self.rows]
        n, d = y.shape
        self.d = d
        measured = held & (codes == 0)
        self.positive = measured & (_np.nan_to_num(y) > 0)
        self.zero = measured & ~self.positive
        # the parts not assayed and the censored ones share the remainder
        self.shared = ~measured
        # each sharing part's share bounds; a part above its limit where
        # nothing is left (R = 0) cannot be, and is drawn at zero with the
        # rest, the exact route giving such a row no probability
        self.share_lower = _np.where(codes > 0, y, 0.0)
        self.share_upper = _np.where(codes < 0, y, _np.inf)
        self.y = _np.where(self.positive, y, 0.0)
        remainder = 1.0 - self.y.sum(axis=1)
        self.R = _np.where(self.shared.any(axis=1) & (remainder > _WHOLE),
                           _np.clip(remainder, 0.0, 1.0), 0.0)
        self.free = self.R > 0           # tau solved from the sharing parts
        self.limited = self.free & _np.any(self.shared & (codes != 0),
                                           axis=1)

        hidden = _np.zeros((n, d + 1), dtype=bool)
        hidden[:, 0] = ~self.free
        hidden[:, 1:] = self.zero | self.shared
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
        # a zero, and a sharing part where nothing is left for it, lies at
        # or below the threshold; a sharing part that takes some of the
        # remainder is free (its limits bound its share, not this)
        below = self.zero | (self.shared & ~self.free[:, None])
        upper[:, 1:] = _np.where(below, power.t0, _np.inf)
        return lower, upper

    def _tau(self, power, w_missing):
        """`tau` for the rows that solve for it: ``sum_M share(w_m - tau)
        = R``, by bisection, the sum falling as `tau` rises."""
        n, d = w_missing.shape
        cols = _np.broadcast_to(_np.arange(d), (n, d))
        live = self.shared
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
        # a row sharing nothing has no bracket, and its answer is not read
        none = ~live.any(axis=1)
        lo, hi = _np.where(none, 0.0, lo), _np.where(none, 1.0, hi)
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
                      _np.where(self.shared & self.free[:, None], coords,
                                coords + tau[:, None]))
        log_jac = _np.zeros(n)
        if self.free.any():
            g = power.slope(w - tau[:, None], cols)
            g_m = _np.where(self.shared, g, 0.0).sum(axis=1)
            g_p = _np.where(self.positive, g, 0.0).sum(axis=1)
            with _np.errstate(divide="ignore"):
                log_jac = _np.where(self.free, _np.log(g_m + g_p)
                                    - _np.log(g_m), 0.0)
        if self.limited.any():
            # a share on the wrong side of its limit is outside the set; a
            # zero is on the right side of every limit but one from above
            share = power.share(w - tau[:, None], cols)
            wrong = self.shared & self.limited[:, None] & (
                ((self.share_lower > 0) & (share <= self.share_lower))
                | (share >= self.share_upper))
            log_jac = _np.where(wrong.any(axis=1), -_np.inf, log_jac)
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
        state[:, 1:] = _np.where(self.shared & self.free[:, None], guess,
                                 0.0)
        if self.limited.any():
            # the guess need not respect the limits: the rows holding one
            # start at shares that do, placed at the guess's shift
            rows = self.limited
            shares = self._feasible_shares()[rows]
            with _np.errstate(divide="ignore"):
                start = power.forward(shares, cols[rows]) + tau[rows, None]
            state[rows, 1:] = _np.where(self.shared[rows], start,
                                        state[rows, 1:])
        lower, upper = self._bounds(power)
        bounded = _np.isfinite(upper)
        state = _np.where(bounded, _np.minimum(state, upper - 1.0), state)
        return state

    def _feasible_shares(self):
        """Positive shares of the sharing parts, summing to `R` and
        strictly inside their limits: a part below its limit takes a small
        share, the slack beyond the parts above their limits is split among
        those and the parts with no limit. Where the slack is none, or only
        parts below their limits share, the limits are what is split."""
        n, d = self.y.shape
        shared = self.shared
        below = shared & _np.isfinite(self.share_upper)
        above = shared & (self.share_lower > 0)
        plain = shared & ~below & ~above
        r = self.R[:, None]
        n_shared = _np.maximum(shared.sum(axis=1, keepdims=True), 1)
        small = _np.where(below, _np.minimum(0.5 * self.share_upper,
                                             0.5 * r / n_shared), 0.0)
        floor = _np.where(above, self.share_lower, 0.0)
        slack = r - small.sum(axis=1, keepdims=True) \
            - floor.sum(axis=1, keepdims=True)
        takers = above | plain
        n_takers = takers.sum(axis=1, keepdims=True)
        shares = small + floor + _np.where(
            takers, slack / _np.maximum(n_takers, 1), 0.0)
        # only parts below their limits: the remainder split as the limits
        only_below = (n_takers == 0) & below.any(axis=1, keepdims=True)
        limits = _np.where(below, self.share_upper, 0.0)
        by_limit = r * limits / _np.maximum(
            limits.sum(axis=1, keepdims=True), 1e-300)
        shares = _np.where(only_below, by_limit, shares)
        return _np.where(shared, _np.maximum(shares, 1e-12), 0.0)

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
        discarded, pin = self._discarded(self.rows_of(self.state, power)[0])
        hidden = self.hidden
        if pin is not None:
            # the shift of a row with nothing left to share moves neither
            # its composition nor its pinned row: held
            hidden = hidden.copy()
            hidden[:, 0] = False
        fixed = ~self.free
        if fixed.any():
            affine = _completion._affine_map(
                lambda w: discarded.augmented(self._pinned(w, pin)[0]),
                self.rows_of(self.state, power)[0])
            if affine is not None:
                self.state[fixed] = self._gibbs(
                    power, affine, discarded.width, f[fixed], lower[fixed],
                    upper[fixed], hidden[fixed], fixed, rng, sweeps)
                hidden = hidden & self.free[:, None]
        if hidden.any():
            self.state, self.step, self.rate = \
                _mcmc.metropolis_within_gibbs(
                    self.state, self._log_density(power, f, discarded, pin),
                    lower, upper, hidden, rng, step=self.step,
                    sweeps=sweeps)
        return self._pinned(self.rows_of(self.state, power)[0], pin)[0]

    def _discarded(self, w):
        """What the links leave out: their `Discarded` terms and, where the
        first link narrowing the row drops a direction the shift of the
        latent row crosses, that direction pinned exactly -- `(n, kappa)`,
        the plane ``n . w = kappa`` the row is moved onto along its shift,
        which no composition sees. None where there is no such direction:
        one of mixed sign, or behind links that are not affine, is given
        the spread the data left along it, with a warning."""
        links = list(self.likelihood._links)
        narrowing = _completion._narrowing(links)
        if not narrowing:
            return _completion.Discarded(links), None
        i = narrowing[0]
        link = links[i]
        pre = links[:i]
        affine = _completion._affine_map(
            lambda x: _completion._apply(pre, x), w) if pre \
            else (_np.eye(self.d), _np.zeros(self.d))
        reason = None
        if affine is None:
            reason = "the links before it are not affine"
        else:
            mat, c = affine
            dirs = _np.asarray(link.dropped_directions(), dtype=float)
            # where a shift of the latent row moves the link's input, and
            # the dropped direction closest to it
            shift = mat.sum(axis=0)
            e = (dirs @ shift) @ dirs
            e = e / _np.linalg.norm(e)
            n = mat @ e
            sign = _np.sign(n.sum())
            if _np.all(n * sign > 1e-12 * _np.abs(n).max()):
                origin = _np.asarray(link.backward(
                    _tf.zeros([1, link.size_out], _tf.float64)))[0]
                kappa = float(e @ (origin - c))
                return _completion.Discarded(links, exclude={i: e}), \
                    (n, kappa)
            reason = "the direction it drops nearest a shift of the " \
                     "latent row has components of both signs"
        if not getattr(self, "_warned", False):
            import warnings as _warnings
            _warnings.warn(
                "%s(%d, %d) after the simplex warping: %s, so what it "
                "drops is completed with the spread the data left along "
                "it, not exactly" % (type(link).__name__, link.size_in,
                                     link.size_out, reason))
            self._warned = True
        return _completion.Discarded(links), None

    @staticmethod
    def _pinned(w, pin):
        """Rows moved along their shift onto the pinned plane, and how far
        each was moved."""
        w = _np.asarray(w, dtype=float)
        if pin is None:
            return w, _np.zeros(len(w))
        n, kappa = pin
        s = (kappa - w @ n) / n.sum()
        return w + s[:, None], s

    def _gibbs(self, power, affine, width, f, lower, upper, hidden, rows,
               rng, sweeps):
        """Exact Gibbs over the rows with nothing left to share. There
        ``w = tau + v``, `v` the positive parts' forward values or the
        drawn ``u_k``, so with affine links ``z = s E W + c`` in the state
        ``s = [tau, v]``, ``E = [1; I]``: a Gaussian in `s`, bounded to a
        box. Its precision is singular along a shift of `tau` against
        every `v`, which the observed positive parts pin; the sampler reads
        only the precision and the precision times the mean, so any
        solution of the singular system serves as the mean. `width`
        standardized projections on what the links drop follow the
        values in `z`, with unit variance and mean zero."""
        n, d = self.y.shape
        cols = _np.broadcast_to(_np.arange(d), (n, d))[rows]
        positive = self.positive[rows]
        w_map, c = affine
        noise = _np.asarray(
            self.likelihood.parameters["noise"].get_value().numpy(),
            dtype=float).ravel()
        noise = _np.concatenate([noise, _np.ones(width)])
        f = _np.hstack([f, _np.zeros([len(f), width])])
        e = _np.vstack([_np.ones([1, d]), _np.eye(d)])
        a = e @ w_map
        precision = (a / noise[None, :]) @ a.T
        rhs = ((f - c[None, :]) / noise[None, :]) @ a.T
        mean = _np.linalg.lstsq(precision, rhs.T, rcond=None)[0].T
        s = self.state[rows].copy()
        b = _np.zeros(positive.shape)
        b[positive] = power.forward(self.y[rows][positive], cols[positive])
        s[:, 1:] = _np.where(positive, b, s[:, 1:])
        s = _mcmc.gaussian_gibbs(s, mean, precision, lower, upper,
                                 hidden, rng, sweeps=sweeps)
        s[:, 1:] = _np.where(positive, 0.0, s[:, 1:])
        return s

    def _log_density(self, power, f, discarded, pin):
        lik = self.likelihood
        noise = _np.asarray(lik.parameters["noise"].get_value().numpy(),
                            dtype=float).ravel()

        def log_density(state):
            # a proposal past a part's reach makes infinities, read as
            # outside the set
            with _np.errstate(invalid="ignore", divide="ignore",
                              over="ignore"):
                w, log_jac = self.rows_of(state, power)
                w, moved = self._pinned(w, pin)
                z, log_det, q = discarded.forward(w)
                out = -0.5 * (((z - f) ** 2) / noise[None, :]).sum(axis=1) \
                    + log_det + log_jac - 0.5 * (q ** 2).sum(axis=1)
                # a row solving for its shift moves along it freely, the
                # composition and the pinned row with it: a standard
                # normal on how far it is moved makes that law proper,
                # and integrates out of everything else
                out = out - 0.5 * _np.where(self.free, moved, 0.0) ** 2
            return _np.where(_np.isfinite(out), out, -_np.inf)
        return log_density
