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
"""The E-step of a continuous likelihood: completing its unseen entries.

A continuous likelihood maps a measurement row `y` through its warping chain
to the space where the latent `f` and the noise live. The chain is cut at
its first link that mixes the columns: before the cut every link works on
one column and keeps its order, so a censored entry is a bound on one
coordinate there, and a missing entry the whole line. That is the
**completion point**, `u = prefix(y)`; the rest of the chain, `rest(u)`, is
what the noise sees. Given `f` the density of `u` is

.. code-block:: text

    p(u | f) = noise(rest(u) - f) |J_rest(u)|,

which the E-step samples over the hidden coordinates, the observed ones
held: by exact Gibbs where the rest is affine and the noise Gaussian (then
`u` is Gaussian), and by Metropolis-within-Gibbs otherwise. The draws go
back through the prefix into data units, where the M-step reads them as
measurements. Design record `docs/censoring-and-em.md`.
"""
import numpy as _np
import tensorflow as _tf

import geoml.stats.mcmc as _mcmc


def _links(warping):
    """The chain as a list of links, and where it first mixes."""
    links = list(getattr(warping, "warpings", [warping]))
    cut = len(links)
    for i, link in enumerate(links):
        if not link.elementwise:
            cut = i
            break
    return links[:cut], links[cut:]


def _apply(links, x):
    """Forward through `links`: the values and the row log-determinant."""
    log_det = _tf.zeros([_tf.shape(x)[0]], _tf.float64)
    for link in links:
        x, ld = link.forward(x)
        log_det = log_det + ld
    return x, log_det


def _affine_map(forward, u):
    """`(W, c)` with ``forward(u)[0] = u W + c``, read off the map at the
    origin and the unit vectors and verified at the rows `u`; None where
    the map is not affine there.

    Parameters
    ----------
    forward
        A warping's `forward`, returning the values and the log-determinant.
    u
        `(n_rows, d)` points to verify the map at.
    """
    u = _np.asarray(u, dtype=float)
    d = u.shape[1]
    probe = _np.vstack([_np.zeros([1, d]), _np.eye(d)])
    z = _np.asarray(forward(_tf.constant(probe, _tf.float64))[0])
    c = z[0]
    w = z[1:] - c
    check = _np.asarray(forward(_tf.constant(u, _tf.float64))[0])
    scale = 1.0 + _np.max(_np.abs(check))
    if not _np.all(_np.isfinite(check)) \
            or _np.max(_np.abs(check - (u @ w + c))) > 1e-8 * scale:
        return None
    return w, c


def _invert(links, x):
    for link in reversed(links):
        x = link.backward(x)
    return x


class ContinuousCompletion:
    """The chain state of one variable's completion: which entries are
    hidden, their bounds at the completion point, the current values there,
    and the Metropolis steps. Opaque to the driver, which hands it back to
    `complete` every cycle.

    Parameters
    ----------
    likelihood
        The `_ContinuousLikelihood` the rows are measured under.
    y, has_value
        `(n_rows, d)` measurements and the mask of the entries held, as the
        variable gives them (`get_measurements`), every row of the data.
    codes
        `(n_rows, d)` censoring codes: -1 below the number held, +1 above.
    """

    def __init__(self, likelihood, y, has_value, codes):
        self.likelihood = likelihood
        y = _np.asarray(y, dtype=float)
        held = _np.asarray(has_value) == 1.0
        codes = _np.where(held, _np.asarray(codes, dtype=float), 0.0)
        hidden = ~held | (codes != 0)
        # rows holding something with something unseen; a row holding
        # nothing says nothing, and is left out as it always was
        self.rows = _np.flatnonzero(_np.any(held, axis=1)
                                    & _np.any(hidden, axis=1))
        self.y = y[self.rows]
        self.hidden = hidden[self.rows]
        self.codes = codes[self.rows]
        self.step = None
        self.rate = None
        self.u = None

    @property
    def n_hidden(self):
        return int(self.hidden.sum())

    def _bounds(self, prefix):
        """Each hidden coordinate's interval at the completion point."""
        y = _tf.constant(self.y, _tf.float64)
        with _tf.GradientTape() as tape:
            tape.watch(y)
            u, _ = _apply(prefix, y)
        slope = tape.gradient(u, y) if prefix else _tf.ones_like(y)
        u, slope = u.numpy(), slope.numpy()
        # a decreasing link puts the data's lower side above
        side = self.codes * _np.sign(slope)
        lower = _np.where(side > 0, u, -_np.inf)
        upper = _np.where(side < 0, u, _np.inf)
        return u, lower, upper

    def _start(self, u, lower, upper):
        """The chain's first state: a censored entry at its bound, a
        missing one at the median its column holds at the completion
        point."""
        start = u.copy()
        for j in range(u.shape[1]):
            seen = ~self.hidden[:, j]
            centre = _np.median(u[seen, j]) if seen.any() else 0.0
            missing = self.hidden[:, j] & (self.codes[:, j] == 0)
            start[missing, j] = centre
        return _np.clip(start, lower, upper)

    def _affine(self, rest, u):
        """`(W, b)` with `rest(u) = u W + b`, read off the rest at the
        current rows and verified there; None where the rest is not affine.
        """
        return _affine_map(lambda x: _apply(rest, x), u)

    def _gaussian_noise(self):
        lik = self.likelihood
        noise = lik.parameters.get("noise") if type(lik).__name__ in (
            "Gaussian", "MultivariateGaussian") else None
        if noise is None:
            return None
        return _np.asarray(noise.get_value().numpy(), dtype=float).ravel()

    def complete(self, f, rng, sweeps=1):
        """One E-step: new values for the hidden entries, given latent
        draws `f` at the rows (`(len(rows), size)`, in the space the noise
        lives in).

        Returns
        -------
        numpy.ndarray
            The rows in data units, `(len(rows), d)`, the observed entries
            as they were.
        """
        prefix, rest = _links(self.likelihood.warping)
        u_held, lower, upper = self._bounds(prefix)
        u = self._start(u_held, lower, upper) if self.u is None \
            else _np.where(self.hidden, self.u, u_held)
        u = _np.clip(u, lower, upper)
        f = _np.asarray(f, dtype=float)

        noise = self._gaussian_noise()
        affine = self._affine(rest, u) if noise is not None else None
        if noise is not None and affine is not None:
            w, b = affine
            precision = (w / noise[None, :]) @ w.T
            rhs = ((f - b[None, :]) / noise[None, :]) @ w.T
            mean = _np.linalg.solve(precision, rhs.T).T
            u = _mcmc.gaussian_gibbs(u, mean, precision, lower, upper,
                                     self.hidden, rng, sweeps=sweeps)
        else:
            u, self.step, self.rate = _mcmc.metropolis_within_gibbs(
                u, self._log_density(rest, f), lower, upper, self.hidden,
                rng, step=self.step, sweeps=sweeps)
        self.u = u
        back = _invert(prefix, _tf.constant(u, _tf.float64)).numpy() \
            if prefix else u
        return _np.where(self.hidden, back, self.y)

    def _log_density(self, rest, f):
        lik = self.likelihood
        loc = _tf.constant(f[:, :, None], _tf.float64)

        def log_density(u):
            z, log_det = _apply(rest, _tf.constant(u, _tf.float64))
            density = lik._make_distribution(loc).log_prob(z[:, :, None])
            return (_tf.reduce_sum(density[:, :, 0], axis=1)
                    + log_det).numpy()
        return log_density
