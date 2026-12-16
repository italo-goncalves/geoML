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
"""
The global site fit of `SiteVGP`: one bound for all the sites.

The data are given the nearest-neighbour (Vecchia) prior: each datum is a
Gaussian regression on its `k` nearest earlier data, so that the latent
values at the data are Gaussian with a sparse precision `Q`. The sites, a
precision and a natural mean for each datum, give the posterior `q` the
precision `P = Q + diag(lam)`, and the bound of the model whose prior that is
is a function of the sites alone. Everything here is NumPy and SciPy, since a
sparse factorization has no TensorFlow form, except the prior's coefficients
and the kernel's gradient, which are `geoml.latent.nearest`'s. The mathematics
is in `docs/subset-conditioning.md`, "The global site fit".

Symbols. `n` data, `k` parents; `par` `[n, k]` the parents of each datum (`n`
marks an empty place); `coef` `[n, k]` the regression weights `b` and `cond`
`[n]` the conditional variances `d`, so that `f_i | f_par(i) ~ N(b f_par(i),
d_i)`; `Q = (I - B)' D^-1 (I - B)`; `lam`, `eta` the sites; `m = P^-1 eta`
and `v = diag(P^-1)` the posterior's mean and variance at the data. All
`float64`.
"""

import numpy as _np
import scipy.linalg as _linalg
import scipy.optimize as _optimize
import scipy.sparse as _sparse
import scipy.sparse.linalg as _splinalg
import tensorflow as _tf

import geoml.latent.nearest as _nearest

# a pivot of the factorization below this is not positive: `P` is refused
_PIVOT_FLOOR = 1e-13
# the right-hand sides of a block of solves
_SOLVE_BLOCK = 256
# a step of the fit is accepted if the bound does not fall by more than
# this, relative to `1 + |bound|`: the bound's own arithmetic noise
_BOUND_NOISE = 1e-9
# the sites the Anderson extrapolation remembers
_MEMORY = 5


# ---------------------------------------------------------------------- #
# the prior
# ---------------------------------------------------------------------- #
def _regression(kernel, transform, x, near, rows, jitter):
    """The weights `[b, k]` and conditional variances `[b]` of the data
    `rows` on their parents `near` `[b, k]` (`len(x)` an empty place): the
    kernel's simple kriging with no noise and no values, which
    `local_moments` gives as the weights it applies to them. `x` the data's
    own coordinates `[n, d]`, `transform` taking them to ranges. The variance
    is held at `jitter`, so that a duplicate has a finite precision."""
    n = int(x.shape[0])
    present = near < n
    width = int(near.shape[1])
    x_near = _tf.reshape(
        transform(_tf.reshape(_tf.gather(x, _np.where(present, near, 0)),
                              [-1, int(x.shape[1])])), [len(rows), width, -1])
    x_rows = transform(_tf.gather(x, rows))
    zero = _tf.zeros([len(rows), width], _tf.float64)
    _, var, weights = _nearest.local_moments(
        kernel, x_near, zero, zero, _tf.constant(present), x_rows, 1.0,
        jitter)
    return weights, _tf.maximum(var, jitter)


def coefficients(kernel, transform, x, par, jitter, block):
    """
    The prior's regression weights and conditional variances.

    Each datum is regressed on its parents by the kernel at the data's
    coordinates, with a unit field variance and `jitter` on the diagonal.

    Parameters
    ----------
    kernel
        A `geoml.kernels` kernel.
    transform
        The function from coordinates to ranges.
    x
        `[n, d]` array, the data's coordinates.
    par
        `[n, k]` integers, the parents of each datum, `n` an empty place.
    jitter
        The share of the field variance added to the diagonal.
    block
        The most doubles in an array of a batch of rows.

    Returns
    -------
    coef, cond
        `[n, k]` and `[n]` arrays.
    """
    n, k = par.shape
    step = max(1, block // (k * k))
    x = _tf.constant(x, _tf.float64)
    coef, cond = [], []
    for first in range(0, n, step):
        rows = _np.arange(first, min(first + step, n))
        weights, var = _regression(kernel, transform, x, par[rows], rows,
                                   jitter)
        coef.append(weights.numpy())
        cond.append(var.numpy())
    return _np.concatenate(coef), _np.concatenate(cond)


def gram_regression(gram, present, jitter):
    """The regression weights `[b, k]` and conditional variances `[b]`
    (held at `jitter`) of each row of a Gram `[b, 1 + k, 1 + k]` (the row
    first) on the `k` after it, `present` `[b, k]` booleans, False at an
    empty place, which has weight zero."""
    there = _tf.cast(present, _tf.float64)
    cov = gram[:, 1:, 1:] * there[:, :, None] * there[:, None, :] \
        + _tf.linalg.diag(there * jitter + (1.0 - there))
    cross = gram[:, 0, 1:] * there
    weights = _tf.linalg.cholesky_solve(
        _tf.linalg.cholesky(cov), cross[:, :, None])[:, :, 0]
    var = gram[:, 0, 0] - _tf.reduce_sum(weights * cross, axis=1)
    return weights, _tf.maximum(var, jitter)


def gram_coefficients(gram, par, jitter, block):
    """
    The prior's regression weights and conditional variances where the
    covariance is not a kernel of the coordinates: a second layer's expected
    kernel.

    Parameters
    ----------
    gram
        A function of `rows` (`[b]` integers) and their parents `near`
        (`[b, k]`, `n` an empty place) that returns the covariance `[b, 1 +
        k, 1 + k]` of each row (first) and its parents, an array of
        TensorFlow.
    par, jitter
        As in `coefficients`; `jitter` is an absolute variance here, the
        field's variance being the Gram's.
    block
        The most doubles in an array of a batch of rows, counting the Gram.

    Returns
    -------
    coef, cond
        `[n, k]` and `[n]` arrays, as `coefficients`.
    """
    n, k = par.shape
    step = max(1, block // ((k + 1) * (k + 1)))
    coef, cond = [], []
    for first in range(0, n, step):
        rows = _np.arange(first, min(first + step, n))
        near = par[rows]
        weights, var = gram_regression(gram(rows, near), near < n, jitter)
        coef.append(weights.numpy())
        cond.append(var.numpy())
    return _np.concatenate(coef), _np.concatenate(cond)


def precision(par, coef, cond):
    """The prior's sparse precision `Q = (I - B)' D^-1 (I - B)` (CSC, sorted)
    and `log det Q = -sum log d_i`."""
    n = len(cond)
    present = par < n
    rows = _np.repeat(_np.arange(n), par.shape[1]).reshape(par.shape)
    b = _sparse.csr_matrix((coef[present], (rows[present], par[present])),
                           shape=(n, n))
    a = (_sparse.identity(n, format="csr") - b).tocsr()
    q = (a.T @ _sparse.diags(1.0 / cond) @ a).tocsc()
    q.sort_indices()
    return q, -float(_np.log(cond).sum())


# ---------------------------------------------------------------------- #
# the posterior's factorization
# ---------------------------------------------------------------------- #
class Factor:
    """
    The `L D L'` factorization of the posterior's precision `P` by SuperLU in
    symmetric mode, in a minimum-degree ordering of `P + P'` (a fill-reducing
    one). No
    pivoting, so `P` is positive definite exactly where every pivot is
    positive. Holds the factor; `solve`, `inverse` and `quadratic` are
    what the fit and the prediction ask of it. Everything in the data's own
    order.
    """

    def __init__(self, lu, pivots):
        self.lu = lu
        self.pivots = pivots
        self.n = len(pivots)
        # the data's position in the elimination order
        self.position = lu.perm_c
        self.logdet = float(_np.log(pivots).sum())

    def solve(self, rhs):
        """`P^-1 rhs`, `rhs` of `[n]` or `[n, c]`."""
        return self.lu.solve(rhs)

    def inverse(self, entries=False):
        """
        The diagonal of `P^-1`, and with `entries` also its entries in the
        pattern of the factor (which holds the pattern of `P`).

        The subset inverse of Takahashi (see Durrande et al., 2019, Sect. 4),
        by
        supernodes: the columns whose factor has one pattern are one dense
        block, so the recursion is a few matrix products a block instead of
        a loop over entries, and a supernode's inverse block comes from its
        parent's. Exact, to the arithmetic of the factorization. The
        recursion needs each supernode's rows to lie in its parent's, which
        the factorization's pattern has unless it dropped an entry that came
        out exactly zero (it does at no sites, for instance); the pattern is
        therefore closed here, by the union of a supernode's rows with its
        children's, and a dropped entry is a zero in the dense block.

        Returns
        -------
        diagonal
            `[n]`.
        selected
            With `entries`, a symmetric CSR matrix of `P^-1` (`position`
            maps a datum to its row and column in it); else None.
        """
        lower = _sparse.tril(self.lu.L, -1).tocsc()
        lower.sort_indices()
        n = self.n
        ptr, ind, dat = lower.indptr, lower.indices, lower.data
        count = _np.diff(ptr)
        # the supernodes: column j and j + 1 are one where j's first row
        # below the diagonal is j + 1 and j has one row more
        first_row = _np.full(n, -1)
        has_rows = count > 0
        first_row[has_rows] = ind[ptr[:-1][has_rows]]
        joined = (first_row[:-1] == _np.arange(1, n)) \
            & (count[:-1] - 1 == count[1:])
        starts = _np.concatenate([[0], _np.flatnonzero(~joined) + 1, [n]])
        n_blocks = len(starts) - 1
        block_of = _np.repeat(_np.arange(n_blocks), _np.diff(starts))
        # the rows below each supernode, closed (children first)
        rows_of = [None] * n_blocks
        pending = [[] for _ in range(n_blocks)]
        parent = _np.full(n_blocks, -1)
        for s in range(n_blocks):
            j0, j1 = starts[s], starts[s + 1]
            rows = ind[ptr[j0]:ptr[j1]]
            if j1 - j0 > 1 or pending[s]:
                rows = _np.unique(_np.concatenate([rows] + pending[s]))
            rows = rows[rows >= j1]
            rows_of[s] = rows
            if len(rows):
                parent[s] = block_of[rows[0]]
                pending[parent[s]].append(rows)
            pending[s] = None
        waiting = _np.bincount(parent[parent >= 0], minlength=n_blocks)
        diagonal = _np.empty(n)
        kept = {}
        out_rows, out_cols, out_values = [], [], []
        for s in range(n_blocks - 1, -1, -1):
            j0, j1 = starts[s], starts[s + 1]
            width = j1 - j0
            rows = rows_of[s]
            below = len(rows)
            index = _np.concatenate([_np.arange(j0, j1), rows])
            # the factor's block, a stored entry put where its row is
            tri = _np.eye(width)
            rect = _np.zeros((below, width))
            for c in range(width):
                at = _np.searchsorted(index, ind[ptr[j0 + c]:ptr[j0 + c + 1]])
                col = dat[ptr[j0 + c]:ptr[j0 + c + 1]]
                inside = at < width
                tri[at[inside], c] = col[inside]
                rect[at[~inside] - width, c] = col[~inside]
            if width == 1:
                inv, ratio = _np.ones((1, 1)), rect
            else:
                inv = _linalg.solve_triangular(
                    tri, _np.eye(width), lower=True, unit_diagonal=True,
                    check_finite=False)
                ratio = _linalg.solve_triangular(
                    tri, rect.T, trans="T", lower=True, unit_diagonal=True,
                    check_finite=False).T if below else rect
            own = inv.T @ (inv / self.pivots[j0:j1, None])
            if below:
                p = parent[s]
                outer_index, outer = kept[p]
                at = _np.searchsorted(outer_index, rows)
                s_rr = outer[_np.ix_(at, at)]
                product = s_rr @ ratio
                block = _np.empty((width + below, width + below))
                block[:width, :width] = own + ratio.T @ product
                block[width:, :width] = -product
                block[:width, width:] = -product.T
                block[width:, width:] = s_rr
                waiting[p] -= 1
                if waiting[p] == 0:
                    del kept[p]
            else:
                block = own
            diagonal[j0:j1] = _np.diag(block[:width, :width])
            if waiting[s] > 0:
                kept[s] = (index, block)
            if entries:
                for c in range(width):
                    out_rows.append(index[c + 1:])
                    out_cols.append(_np.full(len(index) - c - 1, j0 + c))
                    out_values.append(block[c + 1:, c])
        if not entries:
            return diagonal[self.position], None
        lower = _sparse.coo_matrix(
            (_np.concatenate(out_values), (_np.concatenate(out_rows),
                                           _np.concatenate(out_cols))),
            shape=(n, n))
        full = lower + lower.T + _sparse.diags(diagonal)
        return diagonal[self.position], full.tocsr()

    def quadratic(self, idx, weights):
        """`w' P^-1 w` for each row of `weights` `[t, p]`, `idx` `[t, p]`
        the data it is on (a zero weight is skipped, so an empty place may
        carry any index): one solve a row, in blocks."""
        out = _np.empty(len(idx))
        for first in range(0, len(idx), _SOLVE_BLOCK):
            sl = slice(first, min(first + _SOLVE_BLOCK, len(idx)))
            rhs = _np.zeros((self.n, sl.stop - sl.start), order="F")
            cols = _np.broadcast_to(_np.arange(sl.stop - sl.start)[:, None],
                                    weights[sl].shape)
            used = weights[sl] != 0.0
            rhs[idx[sl][used], cols[used]] = weights[sl][used]
            out[sl] = (rhs * self.solve(rhs)).sum(axis=0)
        return out

    def weighted_squares(self, weights):
        """`sum_i weights_i (P^-1)_ij^2` for each datum `j`: one solve a
        column of `P^-1`, in blocks, so `O(n nnz(L))` and never the whole
        inverse at once."""
        out = _np.empty(self.n)
        for first in range(0, self.n, _SOLVE_BLOCK):
            cols = _np.arange(first, min(first + _SOLVE_BLOCK, self.n))
            rhs = _np.zeros((self.n, len(cols)), order="F")
            rhs[cols, _np.arange(len(cols))] = 1.0
            columns = self.solve(rhs)
            out[cols] = (columns * columns).T @ weights
        return out

    def weighted_cross(self, idx, weights):
        """`sum_j weights_j S_aj S_bj` for the pairs `a`, `b` of each row of
        `idx` `[t, p]` (data), `S = P^-1`: `[t, p, p]`, from a solve for each
        datum `j`, in blocks, `O(n^2 p^2)` for `t = n`."""
        out = _np.zeros((len(idx), idx.shape[1], idx.shape[1]))
        rows = max(1, 2 ** 22 // (idx.shape[1] * _SOLVE_BLOCK))
        for first in range(0, self.n, _SOLVE_BLOCK):
            cols = _np.arange(first, min(first + _SOLVE_BLOCK, self.n))
            rhs = _np.zeros((self.n, len(cols)), order="F")
            rhs[cols, _np.arange(len(cols))] = 1.0
            columns = self.solve(rhs) * _np.sqrt(
                _np.abs(weights[cols]))[None, :]
            sign = _np.sign(weights[cols])
            for start in range(0, len(idx), rows):
                part = columns[idx[start:start + rows]]
                out[start:start + rows] += _np.einsum(
                    "tpc,c,tqc->tpq", part, sign, part)
        return out


def factor(q, lam):
    """The `Factor` of `P = Q + diag(lam)`, or None where `P` is not
    positive definite."""
    p = (q + _sparse.diags(lam)).tocsc()
    try:
        lu = _splinalg.splu(p, permc_spec="MMD_AT_PLUS_A",
                            diag_pivot_thresh=0.0,
                            options=dict(SymmetricMode=True, Equil=False))
    except RuntimeError:
        return None
    pivots = lu.U.diagonal()
    if not _np.all(pivots > _PIVOT_FLOOR) \
            or not _np.array_equal(lu.perm_r, lu.perm_c):
        return None
    return Factor(lu, pivots)


# ---------------------------------------------------------------------- #
# the bound and its fit
# ---------------------------------------------------------------------- #
def bound(fac, log_det_q, ell, lam, eta, m, v):
    """The bound `sum_i E_q log p(y_i | f_i) - KL(q || prior)` (`ell` the
    sum of the expected log likelihoods), with `2 KL = eta'm - sum lam (m^2
    + v) - log det Q + log det P`, since `tr(Q S) = n - sum lam v`."""
    two_kl = eta @ m - _np.sum(lam * (m ** 2 + v)) - log_det_q + fac.logdet
    return ell - 0.5 * two_kl


def fit(q, log_det_q, terms, lam, eta, tolerance=1e-6, max_iter=200,
        damping=0.5):
    """
    Fit the sites by conjugate-computation variational inference on the
    bound, which it never lowers (`drive`, on the prior of precision `Q`).

    Parameters
    ----------
    q, log_det_q
        The prior's precision and `log det Q` (`precision`).
    terms
        A function of the means and variances `[n]` that returns the sum of
        the expected log likelihoods and the targets `lam*`, `eta*`.
    lam, eta
        `[n]`, the sites to start from; they are copied. `P` must be
        positive definite with them.
    tolerance, max_iter, damping
        As in `drive`.

    Returns
    -------
    dict
        As `drive`'s, with `fac` the factor at the end.
    """
    def evaluate(l, e):
        fac = factor(q, l)
        if fac is None:
            return None
        m = fac.solve(e)
        v = fac.inverse()[0]
        return (bound(fac, log_det_q, terms(m, v)[0], l, e, m, v), m, v,
                fac)
    return drive(evaluate, terms, lam, eta, tolerance, max_iter, damping)


def drive(evaluate, terms, lam, eta, tolerance=1e-6, max_iter=200,
          damping=0.5):
    """
    The iteration of `fit`, for any posterior that `evaluate` can say.

    A step moves the sites towards the targets of `terms` at the posterior's
    marginals, `lam* = -2 d ell / d v` and `eta* = d ell / d m + lam* m`;
    its fixed point is the stationary point of the bound over all Gaussians
    `q`. The steps are not contractions, so each is held to a test: an
    Anderson extrapolation (memory five, on the damped map) is tried first, and
    then the damped step, its damping halved until the bound does not fall
    (by more than the arithmetic noise of its evaluation) and `P` is positive
    definite. A precision may be negative where `P` is positive definite.

    Parameters
    ----------
    evaluate
        A function of the sites `lam`, `eta` that returns `(bound, m, v,
        handle)`, the bound and the posterior's mean and variance `[n]` at
        the data and anything the caller keeps, or None where the posterior
        is not defined (the precision not positive definite).
    terms
        As in `fit`.
    lam, eta
        `[n]`, the sites to start from; they are copied.
    tolerance
        Stops where `max |target - site| / (1 + max |site|)` is below it.
    max_iter
        The most iterations.
    damping
        The first damping of the step.

    Returns
    -------
    dict
        `lam`, `eta`, `m`, `v`, `fac` (the handle at the end), `bound` and
        `history` (the bound after each accepted step), `status`
        ("converged", "max_iter" or "stalled"), `n_iter`, `residuals`,
        `rejected` (steps refused by the test) and `accelerated` (Anderson
        steps accepted).
    """
    n = len(lam)
    lam, eta = lam.copy(), eta.copy()
    current = evaluate(lam, eta)
    if current is None:
        raise ValueError("the sites' precision is not positive definite")
    value, m, v, fac = current
    history, residuals = [value], []
    beta = damping
    rejected = accelerated = 0
    status, past_x, past_r, it = "max_iter", [], [], 0
    for it in range(1, max_iter + 1):
        _, lam_target, eta_target = terms(m, v)
        r = _np.concatenate([lam_target - lam, eta_target - eta])
        scale = 1.0 + max(_np.abs(lam).max(), _np.abs(eta).max())
        residuals.append(float(_np.abs(r).max() / scale))
        if residuals[-1] < tolerance:
            status = "converged"
            break
        x = _np.concatenate([lam, eta])
        past_x = (past_x + [x])[-(_MEMORY + 1):]
        past_r = (past_r + [r])[-(_MEMORY + 1):]
        accepted = None
        if len(past_x) >= 3:
            d_x = _np.diff(_np.array(past_x), axis=0).T
            d_r = _np.diff(_np.array(past_r), axis=0).T
            try:
                gamma = _np.linalg.lstsq(d_r, r, rcond=1e-10)[0]
                trial = x + 0.5 * r - (d_x + 0.5 * d_r) @ gamma
            except _np.linalg.LinAlgError:
                trial = None
            if trial is not None and _np.isfinite(trial).all():
                new = evaluate(trial[:n], trial[n:])
                if new is not None and _np.isfinite(new[0]) and new[0] >= \
                        value - _BOUND_NOISE * (1.0 + abs(value)):
                    accepted = (trial, new)
                    accelerated += 1
                else:
                    rejected += 1
        b = beta
        while accepted is None:
            trial = x + b * r
            new = evaluate(trial[:n], trial[n:])
            if new is not None and _np.isfinite(new[0]) and new[0] >= \
                    value - _BOUND_NOISE * (1.0 + abs(value)):
                accepted = (trial, new)
                beta = min(1.0, max(b * 1.5, 0.05))
                break
            rejected += 1
            b *= 0.5
            if b < 1e-10:
                break
        if accepted is None:
            status = "stalled"
            break
        trial, (value, m, v, fac) = accepted
        lam, eta = trial[:n], trial[n:]
        history.append(value)
    return dict(lam=lam, eta=eta, m=m, v=v, fac=fac, bound=value,
                history=_np.array(history), status=status, n_iter=it,
                residuals=_np.array(residuals), rejected=rejected,
                accelerated=accelerated)


def maximize(q, log_det_q, local, lam, eta, tolerance=1e-6, max_iter=200):
    """
    Maximise the bound over the sites when the likelihood's variance is not
    the posterior's marginal: a second layer's, whose second moment depends
    on the sites around a datum (`SiteVGP._global_local_terms`).

    The bound is `bound` with the expected log likelihoods taken at `(m_i,
    v_i + delta_i)`, `delta_i` a function of the sites of the datum's
    neighbourhood. The conjugate-computation step is the gradient of the
    bound only where `delta` does not depend on the sites, so this is an
    L-BFGS-B ascent on the sites with the bound's exact gradient, `lam >=
    0` (which keeps `P` positive definite: a log-concave likelihood's
    precisions are not negative). With `ell` the expected log likelihoods,
    `g = d ell / d m`, `h = d ell / d v` (`delta` held), `S = P^-1` and
    `A = S (g + lam m) - m`:

        d bound / d eta_j = A_j + local_eta_j
        d bound / d lam_j = -m_j A_j - sum_i (h_i + lam_i / 2) S_ij^2
                            + local_lam_j

    `local_*` being the derivatives through `delta`. The sum of squares is a
    solve for each datum (`Factor.weighted_squares`): `O(n nnz(L))` a
    gradient, quadratic in the number of data.

    Parameters
    ----------
    q, log_det_q
        As in `fit`.
    local
        A function of the sites `lam`, `eta` and the posterior's means and
        variances `m`, `v` that returns `ell`, `g`, `h`, `local_lam`,
        `local_eta`.
    lam, eta
        `[n]`, the sites to start from, with `P` positive definite and `lam`
        not below zero.
    tolerance
        Stops where the largest component of the bound's gradient (the
        projected one, at `lam = 0`) over `1 + max |site|` is below it.
    max_iter
        The most L-BFGS-B iterations.

    Returns
    -------
    dict
        As `drive`'s: `lam`, `eta`, `m`, `v`, `fac`, `bound`, `history` (the
        bound after each iteration), `status` ("converged", "max_iter" or
        "stalled"), `n_iter`, `residuals` (the scaled gradient at the end,
        one value), `rejected` and `accelerated` (zero).
    """
    n = len(lam)
    state = {}
    history = []

    def evaluate(x):
        fac = factor(q, x[:n])
        if fac is None:
            return None
        m = fac.solve(x[n:])
        v = fac.inverse()[0]
        ell, g, h, local_lam, local_eta = local(x[:n], x[n:], m, v)
        value = bound(fac, log_det_q, ell, x[:n], x[n:], m, v)
        a = fac.solve(g + x[:n] * m) - m
        grad = _np.concatenate([
            -m * a - fac.weighted_squares(h + 0.5 * x[:n]) + local_lam,
            a + local_eta])
        state["last"] = (value, grad, m, v, fac)
        return value, grad

    def negative(x):
        out = evaluate(x)
        if out is None:
            # a step into a region where `P` is not positive definite (the
            # bound `lam >= 0` rules it out except by rounding)
            return 1e30, _np.zeros_like(x)
        return -out[0], -out[1]

    def keep(x):
        if "last" in state:
            history.append(state["last"][0])

    start = _np.concatenate([lam, eta])
    scale = 1.0 + _np.abs(start).max()
    first = evaluate(start)
    if first is None:
        raise ValueError("the sites' precision is not positive definite")
    history.append(first[0])
    result = _optimize.minimize(
        negative, start, jac=True, method="L-BFGS-B",
        bounds=[(0.0, None)] * n + [(None, None)] * n, callback=keep,
        options=dict(maxiter=max_iter, maxfun=4 * max_iter + 20,
                     ftol=1e-15, gtol=0.1 * tolerance * scale, maxcor=20))
    x = result.x
    evaluate(x)
    value, grad, m, v, fac = state["last"]
    # a precision at zero is stationary where the bound falls as it grows
    projected = grad.copy()
    at_zero = x[:n] <= 0.0
    projected[:n][at_zero] = _np.maximum(projected[:n][at_zero], 0.0)
    residual = float(_np.abs(projected).max() / (1.0 + _np.abs(x).max()))
    if residual < tolerance:
        status = "converged"
    elif result.nit >= max_iter:
        status = "max_iter"
    else:
        status = "stalled"
    return dict(lam=x[:n].copy(), eta=x[n:].copy(), m=m, v=v, fac=fac,
                bound=float(value), history=_np.array(history),
                status=status, n_iter=int(result.nit),
                residuals=_np.array([residual]), rejected=0, accelerated=0)


# ---------------------------------------------------------------------- #
# the kernel's gradient
# ---------------------------------------------------------------------- #
def expected_log_prior(kernel, transform, x, par, m, selected, position,
                       jitter, block, variables, regression=None,
                       shift=None, spread=None):
    """
    The expected log density of the prior under the posterior, `E_q log
    p(f)` up to a constant, and its gradient in `variables`, with `q` held.

    At the fitted sites the bound is stationary in them, so its derivative in
    a parameter of the prior is the partial derivative with `q` held, which
    is that of `E_q log p(f) = sum_i [-log d_i / 2 - ((m_i - b_i' m_c)^2 +
    a_i' S_ic a_i) / (2 d_i)]`, `a_i = (1, -b_i)` and `S_ic` the posterior's
    covariance among datum `i` and its parents `c`: the entries of `S` in
    the pattern of the prior, which the selected inverse holds. The sum runs
    over the data in blocks, each block's gradient taken and added.

    Parameters
    ----------
    kernel, transform, x, par, jitter, block
        As in `coefficients`.
    m
        `[n]`, the posterior's mean at the data.
    selected, position
        `Factor.inverse(entries=True)`'s second result and the factor's
        `position`.
    variables
        The `tf.Variable`s to differentiate in.
    regression
        A function of `rows` and their parents `near` that returns the
        regression's weights `[b, k]` and conditional variances `[b]`, in
        the place of the kernel's (`x` and `kernel` are then not read): a
        second layer's.
    shift, spread
        For a bound whose sites are held and not stationary in the
        posterior (a second layer's, `maximize`): `A = S (g + lam m) - m`
        `[n]` and `R = sum_j u_j S_.j S_.j'` `[n, k + 1, k + 1]` over each
        datum and its parents (`Factor.weighted_cross`). The prior's
        derivative at fixed sites then adds `-sum_i [(a_i' A_i)(a_i' m_i) +
        a_i' R_i a_i] / d_i`, with `A` and `R` held.

    Returns
    -------
    value, gradients
        A float and a list of arrays shaped as `variables`; the value is
        that of `E_q log p(f)` alone.
    """
    n, k = par.shape
    step = max(1, block // ((k + 1) ** 2))
    x_all = None if x is None else _tf.constant(x, _tf.float64)
    total = 0.0
    grads = [_np.zeros(v.shape) for v in variables]
    for first in range(0, n, step):
        rows = _np.arange(first, min(first + step, n))
        near = par[rows]
        present = near < n
        safe = _np.where(present, near, 0)
        both = position[_np.concatenate([rows[:, None], safe], axis=1)]
        s_local = _np.asarray(selected[both[:, :, None].repeat(k + 1, 2).ravel(),
                                       both[:, None, :].repeat(k + 1, 1)
                                       .ravel()]).reshape(len(rows), k + 1,
                                                          k + 1)
        mean_c = _tf.constant(m[safe] * present)
        with _tf.GradientTape() as tape:
            weights, var = _regression(kernel, transform, x_all, near, rows,
                                       jitter) if regression is None \
                else regression(rows, near)
            a = _tf.concat([_tf.ones([len(rows), 1], _tf.float64), -weights],
                           axis=1)
            u = _tf.constant(m[rows]) - _tf.reduce_sum(weights * mean_c,
                                                       axis=1)
            quad = _tf.einsum("bi,bij,bj->b", a, _tf.constant(s_local), a)
            part = _tf.reduce_sum(-0.5 * _tf.math.log(var)
                                  - 0.5 * (u ** 2 + quad) / var)
            value = part
            if shift is not None:
                shift_local = _tf.constant(_np.concatenate(
                    [shift[rows, None], shift[safe] * present], axis=1))
                part = part - _tf.reduce_sum(
                    (_tf.reduce_sum(a * shift_local, axis=1) * u
                     + _tf.einsum("bi,bij,bj->b", a, _tf.constant(
                         spread[rows]), a)) / var)
        total += float(value)
        gradient = tape.gradient(
            part, variables, unconnected_gradients=_tf.UnconnectedGradients.ZERO)
        grads = [g + h.numpy() for g, h in zip(grads, gradient)]
    return total, grads
