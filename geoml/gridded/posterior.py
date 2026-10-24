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

"""The posterior of a gridded node's inducing values, carried by sites.

Each site is a Gaussian pseudo-observation ``ỹ_n`` with precision
``β_n`` read through the interpolation row ``w_n``, so that

    S⁻¹ = Σ⁻¹ + Wᵀ B W,     m = S Wᵀ B ỹ,     B = diag(β),

``Σ = σ² K`` the prior. Nothing of the grid's size is ever inverted: every
solve is in *site space*, with the ``n x n`` matrix

    A = I + B½ W Σ Wᵀ B½,

whose eigenvalues are at least one -- by a dense Cholesky up to
`DENSE_MAX` sites, by preconditioned conjugate gradients beyond. Its
log-determinant is the Cholesky's, or stochastic Lanczos quadrature's with
the pivoted-Cholesky preconditioner (`docs/gridded-gp.md`).
"""

from typing import NamedTuple

import numpy as _np
import tensorflow as _tf

from geoml.gridded import prior as _prior
from geoml.math.linalg import kronecker as _kron
from geoml.math.linalg import krylov as _krylov
from geoml.math.linalg import preconditioners as _pre

# up to this many sites the matrix is formed and factorized
DENSE_MAX = 4000

# the preconditioner's rank: at most this, and at most a quarter of the sites
PRECONDITIONER_RANK = 1000

# stochastic Lanczos quadrature: probes, the first pass's steps and the most
# steps; the steps double until the mean estimate moves by less than
# `SLQ_TOLERANCE` nats or a tenth of its standard error
SLQ_PROBES = 32
SLQ_STEPS = 40
SLQ_MAX_STEPS = 200
SLQ_TOLERANCE = 1e-2

# the rows of the dense matrix assembled at once
_DENSE_CHUNK = 256


class LogDeterminant(NamedTuple):
    """``log|A|`` and how it was had.

    Attributes
    ----------
    value : float
    standard_error : float
        Zero when dense.
    steps : int
        Lanczos steps of the last pass; zero when dense.
    method : str
        ``"dense"`` or ``"slq"``.
    converged : bool
        Whether the quadrature stopped changing before the most steps.
    """
    value: float
    standard_error: float
    steps: int
    method: str
    converged: bool


class SitePosterior:
    """``q(u) = N(m, S)`` from sites, solved in site space.

    Parameters
    ----------
    prior : KroneckerPrior
    interpolation : Interpolation
        The sites' rows, one per site.
    beta : Tensor
        ``[n]`` site precisions, positive.
    """

    def __init__(self, prior, interpolation, beta):
        self.prior = prior
        self.interpolation = interpolation
        self.sqrt_beta = _tf.sqrt(_tf.cast(beta, prior.dtype))
        self.n = interpolation.n_rows
        self._cholesky = None
        self._preconditioner = None
        self._cross = None

    @property
    def dense(self):
        """Whether the matrix is formed and factorized."""
        return self.n <= DENSE_MAX

    def _operator(self):
        # A as tensors alone, for the compiled loops
        prior = self.prior
        return (tuple(prior.factors), prior.weights,
                _tf.constant(prior.amplitude, prior.dtype),
                self.interpolation.matrix, self.sqrt_beta)

    def _preconditioner_state(self):
        pre = self.preconditioner
        return (pre.factor, pre.capacitance_cholesky, pre.shift)

    def matvec(self, v):
        """``A V`` for ``V`` of shape ``[n, t]``."""
        return _apply(self._operator(), v)

    def lanczos(self, start, steps):
        """`krylov.lanczos` on ``A``, compiled, from ``start`` ``[n, s]``."""
        return _krylov.LanczosResult(*_site_lanczos(
            self._operator(), None, start, int(steps)))

    def _rows(self, rows):
        w = self.interpolation
        return ([_tf.gather(i, rows) for i in w.index_by_axis],
                [_tf.gather(x, rows) for x in w.weight_by_axis])

    def cross_matrix(self):
        """``W Σ Wᵀ`` as a dense ``[n, n]`` matrix, assembled from the
        interpolation rows and the prior's factors, computed on first use."""
        if self._cross is None:
            w = self.interpolation
            blocks = []
            for lo in range(0, self.n, _DENSE_CHUNK):
                index, weight = self._rows(
                    _tf.range(lo, min(lo + _DENSE_CHUNK, self.n)))
                blocks.append(self.prior.cross_covariance(
                    index, weight, w.index_by_axis, w.weight_by_axis))
            self._cross = _tf.concat(blocks, axis=0)
        return self._cross

    def dense_matrix(self):
        """``A`` as a dense ``[n, n]`` matrix."""
        sb = self.sqrt_beta
        return _tf.eye(self.n, dtype=self.prior.dtype) \
            + sb[:, None] * self.cross_matrix() * sb[None, :]

    @property
    def cholesky(self):
        """The Cholesky factor of `dense_matrix`, computed on first use."""
        if self._cholesky is None:
            self._cholesky = _tf.linalg.cholesky(self.dense_matrix())
        return self._cholesky

    @property
    def preconditioner(self):
        """``P = I + F Fᵀ``, ``F`` the pivoted Cholesky of
        ``A - I = B½ W Σ Wᵀ B½``, computed on first use."""
        if self._preconditioner is None:
            w = self.interpolation
            prior = self.prior
            sb = self.sqrt_beta
            diagonal = sb ** 2 * prior.row_quadratic_form(w)
            rank = min(PRECONDITIONER_RANK, self.n // 4)
            factor = _site_pivoted_cholesky(
                tuple(prior.factors), prior.weights,
                _tf.constant(prior.amplitude, prior.dtype),
                tuple(w.index_by_axis), tuple(w.weight_by_axis), sb, diagonal,
                rank)
            self._preconditioner = _pre.LowRankPreconditioner(factor, 1.0)
        return self._preconditioner

    def solve(self, b, max_iterations=1000):
        """``A⁻¹ B`` for ``B`` of shape ``[n, t]``.

        Returns
        -------
        x : Tensor
        converged : bool
            Always true when dense; a false one means the answer is not to
            be trusted.
        """
        if self.dense:
            return _tf.linalg.cholesky_solve(self.cholesky, b), True
        x, converged = _site_cg(self._operator(),
                                self._preconditioner_state(), b,
                                int(max_iterations))
        return x, bool(_np.all(converged.numpy()))

    def log_determinant(self, seed):
        """``log|A|``: the Cholesky's when dense, otherwise preconditioned
        stochastic Lanczos quadrature.

        Parameters
        ----------
        seed : tuple of int
            The stateless seed of the probes, so that an objective compared
            at several parameter values reads the same ones.

        Returns
        -------
        LogDeterminant
        """
        if self.dense:
            value = 2.0 * _tf.reduce_sum(_tf.math.log(
                _tf.linalg.diag_part(self.cholesky)))
            return LogDeterminant(float(value), 0.0, 0, "dense", True)
        pre = self.preconditioner
        dtype = self.prior.dtype
        rank = int(pre.factor.shape[1])
        probes = pre.sample(
            _tf.random.stateless_normal([rank, SLQ_PROBES], seed, dtype=dtype),
            _tf.random.stateless_normal([self.n, SLQ_PROBES],
                                        [seed[0], seed[1] + 1], dtype=dtype))
        steps = min(SLQ_STEPS, self.n)
        operator, pre_state = self._operator(), self._preconditioner_state()
        while True:
            result = _krylov.LanczosResult(*_site_lanczos(
                operator, pre_state, probes, steps))
            full = self.n * _quadrature(result, steps) + pre.logdet
            half = self.n * _quadrature(result, steps // 2) + pre.logdet
            values = full.numpy().astype(_np.float64)
            standard_error = float(_np.std(values, ddof=1)
                                   / _np.sqrt(len(values)))
            exhausted = bool(_np.all(result.steps_taken.numpy() < steps))
            stable = abs(float(_np.mean(values - half.numpy()))) \
                <= max(SLQ_TOLERANCE, 0.1 * standard_error)
            if exhausted or stable or steps >= min(SLQ_MAX_STEPS, self.n):
                return LogDeterminant(float(_np.mean(values)),
                                      standard_error, steps, "slq",
                                      exhausted or stable)
            steps = min(2 * steps, SLQ_MAX_STEPS, self.n)


def _apply(operator, v):
    # A V = V + B½ W Σ Wᵀ B½ V
    factors, weights, amplitude, matrix, sb = operator
    sb = sb[:, None]
    u = _tf.sparse.sparse_dense_matmul(matrix, sb * v, adjoint_a=True)
    k = 0.0
    for q in range(int(weights.shape[0])):
        k = k + weights[q] * _kron.kron_matvec([f[q] for f in factors], u)
    out = _tf.sparse.sparse_dense_matmul(matrix, amplitude ** 2 * k)
    # a sparse product's static shape is lost in a graph, which a loop's
    # state cannot have
    return v + sb * _tf.ensure_shape(out, v.shape)


def _apply_preconditioner(state, v):
    # P⁻¹ V by Woodbury, as `LowRankPreconditioner.solve`
    factor, chol, shift = state
    if chol is None:
        return v / shift
    coefficients = _tf.linalg.cholesky_solve(
        chol, _tf.matmul(factor, v, transpose_a=True))
    return (v - _tf.matmul(factor, coefficients)) / shift


@_tf.function
def _site_cg(operator, pre, rhs, max_iterations):
    x, info = _krylov.conjugate_gradients(
        lambda v: _apply(operator, v), rhs,
        preconditioner=lambda v: _apply_preconditioner(pre, v),
        max_iterations=max_iterations)
    return x, info.converged


@_tf.function
def _site_lanczos(operator, pre, start, steps):
    return tuple(_krylov.lanczos(
        lambda v: _apply(operator, v), start, steps,
        preconditioner=None if pre is None
        else (lambda v: _apply_preconditioner(pre, v))))


@_tf.function
def _site_pivoted_cholesky(factors, weights, amplitude, index, weight,
                           sqrt_beta, diagonal, rank):
    # the preconditioner's factor in one graph: a block of pivots' rows of
    # B½ W Σ Wᵀ B½ read from the prior's factors, every argument a tensor
    # (but the rank), so new parameter values reuse the trace; the shapes
    # stay static, the loop's buffers being sized by them
    def rows(chosen):
        index_i = [_tf.gather(x, chosen) for x in index]
        weight_i = [_tf.gather(x, chosen) for x in weight]
        return _tf.gather(sqrt_beta, chosen)[:, None] * sqrt_beta[None, :] \
            * _prior.cross_covariance(factors, weights, amplitude, index_i,
                                      weight_i, index, weight)

    return _pre.block_pivoted_cholesky(diagonal, rows, rank).factor


class GaussianMarginal(NamedTuple):
    """The log marginal likelihood of a Gaussian likelihood, and its parts.

    Attributes
    ----------
    value : float
        ``-½ [log|A| + q] - ½ sum_n log s_n - (n/2) log 2π``.
    log_determinant : LogDeterminant
    quadratic : float
        ``q``, the data term ``(y - μ)ᵀ B½ A⁻¹ B½ (y - μ)``.
    mean : float
        ``μ``, given or profiled.
    converged : bool
        Whether every solve converged; a false one means the value is not
        to be trusted.
    """
    value: float
    log_determinant: LogDeterminant
    quadratic: float
    mean: float
    converged: bool


def gaussian_marginal(prior, interpolation, y, noise, seed, mean=None):
    """The log marginal likelihood of the gridded model under Gaussian
    noise, the interpolation's residual collapsed into it:

        y ~ N(μ, W Σ Wᵀ + diag(noise + τ²)),   τ² = σ² (1 - wᵀ K w),

    exact for that model, so no site needs updating: they are
    ``β = 1 / (noise + τ²)`` and ``ỹ = y - μ``.

    Parameters
    ----------
    prior : KroneckerPrior
    interpolation : Interpolation
        One row per measurement.
    y : array_like
        ``[n]`` measurements, already warped.
    noise : float
        The noise variance.
    seed : tuple of int
        For the log-determinant's probes, when it is estimated.
    mean : float, optional
        The constant prior mean; ``None`` profiles it out, the value that
        maximizes the likelihood (ordinary kriging's unknown mean).

    Returns
    -------
    GaussianMarginal
    """
    dtype = prior.dtype
    residual, _ = prior.residual(interpolation)
    variance = noise + residual
    posterior = SitePosterior(prior, interpolation, 1.0 / variance)
    sb = posterior.sqrt_beta
    by = sb * _tf.constant(_np.asarray(y, dtype=_np.float64), dtype)
    if mean is None:
        x, converged = posterior.solve(_tf.stack([by, sb], axis=1))
        yy, y1 = _tf.reduce_sum(by * x[:, 0]), _tf.reduce_sum(sb * x[:, 0])
        one = _tf.reduce_sum(sb * x[:, 1])
        mean = float(y1 / one)
        quadratic = float(yy - y1 ** 2 / one)
    else:
        b = by - mean * sb
        x, converged = posterior.solve(b[:, None])
        quadratic = float(_tf.reduce_sum(b * x[:, 0]))
    log_det = posterior.log_determinant(seed)
    log_variance = float(_tf.reduce_sum(_tf.math.log(variance)))
    n = posterior.n
    value = -0.5 * (log_det.value + quadratic) - 0.5 * log_variance \
        - 0.5 * n * _np.log(2.0 * _np.pi)
    return GaussianMarginal(value, log_det, quadratic, float(mean),
                            converged and log_det.converged)


def _quadrature(result, steps):
    # e1ᵀ log(T) e1 from the first `steps` steps of each process: the
    # leading block of its tridiagonal, padded past its own steps with ones
    taken = _tf.minimum(result.steps_taken, steps)
    alpha = _tf.where(_tf.range(steps)[:, None] < taken[None, :],
                      result.alpha[:steps], _tf.ones_like(result.alpha[:steps]))
    beta = result.beta[:steps - 1]
    t = _tf.linalg.diag(_tf.transpose(alpha)) \
        + _tf.linalg.diag(_tf.transpose(beta), k=1) \
        + _tf.linalg.diag(_tf.transpose(beta), k=-1)
    theta, v = _tf.linalg.eigh(t)
    tiny = _np.finfo(theta.dtype.as_numpy_dtype).tiny
    return _tf.reduce_sum(v[:, 0, :] ** 2
                          * _tf.math.log(_tf.maximum(theta, tiny)), axis=1)
