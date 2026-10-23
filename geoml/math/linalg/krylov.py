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

"""Krylov methods on a symmetric positive definite operator seen only
through ``matvec(V) = A V``, ``V`` of shape ``[n, t]``.

Conjugate gradients solve ``A x = b`` for several right-hand sides at once,
each column with its own step sizes, so a batch gives what each column
alone would. Lanczos builds, for several start vectors at once, an
orthonormal basis ``Q`` and the tridiagonal ``T = Qᵀ A Q``, reorthogonalizing
every new vector against all the earlier ones twice, so ``Q`` stays
orthonormal however ill-conditioned ``A`` is. Stochastic Lanczos quadrature
reads ``log|A|`` off those tridiagonals.

Every loop is a ``tf.while_loop`` with a fixed maximum trip count and an
early exit, writing each step into preallocated buffers, so the same code
runs eagerly and inside a ``tf.function``. The precision is the inputs':
the default tolerances follow it.

A preconditioner is a callable applying ``P⁻¹``. With one, Lanczos runs
implicitly on ``P^(-1/2) A P^(-1/2)``, keeping the original-space vectors
``q_j`` (``Qᵀ P⁻¹ Q = I``) and needing ``P⁻¹`` alone, never ``P^(1/2)``;
stochastic Lanczos quadrature then wants its probes drawn from
``N(0, P)``.

References
----------
Gardner, J. R., Pleiss, G., Bindel, D., Weinberger, K. Q. & Wilson, A. G.
(2018). GPyTorch: blackbox matrix-matrix Gaussian process inference with
GPU acceleration. NeurIPS.

Ubaru, S., Chen, J. & Saad, Y. (2017). Fast estimation of tr(f(A)) via
stochastic Lanczos quadrature. SIAM J. Matrix Anal. Appl. 38(4), 1075-1099.
"""

from typing import NamedTuple

import numpy as _np
import tensorflow as _tf

# (conjugate-gradient tolerance, Lanczos breakdown tolerance) per precision;
# the float64 pair is the research prototype's
_TOLERANCES = {_tf.float64: (1e-8, 1e-10), _tf.float32: (1e-5, 1e-5)}


def _tolerances(dtype):
    if dtype not in _TOLERANCES:
        raise TypeError("Krylov methods take float32 or float64, not %s"
                        % dtype.name)
    return _TOLERANCES[dtype]


def _tiny(dtype):
    return _np.finfo(dtype.as_numpy_dtype).tiny


def _safe(x):
    # zeros replaced by one where the numerator is zero anyway
    return _tf.where(_tf.equal(x, 0.0), _tf.ones_like(x), x)


def _identity(v):
    return v


class CGInfo(NamedTuple):
    """Diagnostics of `conjugate_gradients`.

    Attributes
    ----------
    iterations : Tensor
        ``[t]``, the iterations each column took.
    n_iterations : Tensor
        The loop's trips.
    converged : Tensor
        ``[t]``, whether each column met its tolerance.
    residual_history : Tensor
        ``[n_iterations + 1, t]``, the relative residual norms
        ``|b - A x| / |b|``, the first row before any step.
    breakdown : Tensor
        Whether an active column met ``pᵀ A p <= 0``: the operator is not
        positive definite in the working precision.
    """
    iterations: _tf.Tensor
    n_iterations: _tf.Tensor
    converged: _tf.Tensor
    residual_history: _tf.Tensor
    breakdown: _tf.Tensor


def conjugate_gradients(matvec, b, preconditioner=None, tolerance=None,
                        max_iterations=None, x0=None):
    """Batched, optionally preconditioned, conjugate gradients.

    A column stops once ``|r| <= tolerance |b|`` and is frozen from then
    on, so a batch of columns gives exactly what each would alone.

    Parameters
    ----------
    matvec : callable
        ``V -> A V`` on ``[n, t]``, ``A`` symmetric positive definite.
    b : Tensor
        ``[n]`` or ``[n, t]``, with a static ``n``.
    preconditioner : callable, optional
        ``V -> P⁻¹ V``.
    tolerance : float, optional
        Relative residual at which a column stops; 1e-8 in float64 and
        1e-5 in float32 by default.
    max_iterations : int, optional
        The most trips the loop takes, ``min(n, 1000)`` by default.
    x0 : Tensor, optional
        Starting guess, shaped like ``b``; zero by default.

    Returns
    -------
    x : Tensor
        The solution, shaped like ``b``.
    info : CGInfo
    """
    vector = len(b.shape) == 1
    b2 = b[:, None] if vector else b
    dtype = b2.dtype
    n = int(b2.shape[0])
    if tolerance is None:
        tolerance = _tolerances(dtype)[0]
    if max_iterations is None:
        max_iterations = min(n, 1000)
    precondition = _identity if preconditioner is None else preconditioner

    if x0 is None:
        x = _tf.zeros_like(b2)
        r = b2
    else:
        x = x0[:, None] if vector else x0
        r = b2 - matvec(x)
    b_norm = _tf.norm(b2, axis=0)
    scale = _tf.where(b_norm > 0.0, b_norm, _tf.ones_like(b_norm))
    threshold = tolerance * scale
    z = precondition(r)
    r_norm = _tf.norm(r, axis=0)
    history = _tf.concat(
        [(r_norm / scale)[None, :],
         _tf.zeros([max_iterations, _tf.shape(b2)[1]], dtype)], axis=0)
    rows = max_iterations + 1

    def cond(it, x, r, p, rz, r_norm, iterations, history, breakdown):
        return _tf.reduce_any(r_norm > threshold)

    def body(it, x, r, p, rz, r_norm, iterations, history, breakdown):
        active = r_norm > threshold
        ap = matvec(p)
        pap = _tf.reduce_sum(p * ap, axis=0)
        alpha = _tf.where(active, rz / _safe(pap), _tf.zeros_like(pap))
        x = x + alpha * p
        r = r - alpha * ap
        z = precondition(r)
        rz_new = _tf.reduce_sum(r * z, axis=0)
        beta = _tf.where(active, rz_new / _safe(rz), _tf.zeros_like(rz))
        r_norm = _tf.norm(r, axis=0)
        it = it + 1
        history = history + _tf.one_hot(it, rows, dtype=dtype)[:, None] \
            * (r_norm / scale)[None, :]
        breakdown = breakdown | _tf.reduce_any(active & (pap <= 0.0))
        return (it, x, r, z + beta * p, rz_new, r_norm,
                iterations + _tf.cast(active, _tf.int32), history, breakdown)

    state = (_tf.constant(0), x, r, z, _tf.reduce_sum(r * z, axis=0),
             r_norm, _tf.zeros(_tf.shape(r_norm), _tf.int32), history,
             _tf.constant(False))
    it, x, _, _, _, r_norm, iterations, history, breakdown = _tf.while_loop(
        cond, body, state, maximum_iterations=max_iterations)
    info = CGInfo(iterations=iterations, n_iterations=it,
                  converged=r_norm <= threshold,
                  residual_history=history[:it + 1], breakdown=breakdown)
    return (x[:, 0] if vector else x), info


class LanczosResult(NamedTuple):
    """Output of `lanczos`: ``s`` independent processes of ``k`` steps.

    Attributes
    ----------
    basis : Tensor
        ``[n, k, s]``, the vectors ``q_j``, zero past each process's
        ``steps_taken``.
    alpha : Tensor
        ``[k, s]``, the diagonal of ``T``.
    beta : Tensor
        ``[k - 1, s]``, its off-diagonal.
    steps_taken : Tensor
        ``[s]``, fewer than ``k`` where a process broke down -- found an
        invariant subspace, so its ``T`` holds exact eigenvalues.
    breakdown : Tensor
        ``[s]``.
    beta_last : Tensor
        ``[s]``, the residual norm after the last step, zero on breakdown.
    """
    basis: _tf.Tensor
    alpha: _tf.Tensor
    beta: _tf.Tensor
    steps_taken: _tf.Tensor
    breakdown: _tf.Tensor
    beta_last: _tf.Tensor


def lanczos(matvec, start, steps, preconditioner=None,
            breakdown_tolerance=None):
    """``s`` Lanczos processes at once, with full reorthogonalization.

    Each new vector is orthogonalized against every earlier one twice
    (classical Gram-Schmidt with one more pass). A process stops when its
    ``beta_j`` falls to ``breakdown_tolerance`` times the largest
    ``|alpha|`` or ``beta`` it has seen; a zero start vector takes no step.

    Parameters
    ----------
    matvec : callable
        ``V -> A V`` on ``[n, s]``.
    start : Tensor
        ``[n, s]`` start vectors, with static shape; normalized here (in the
        ``P⁻¹`` norm with a preconditioner).
    steps : int
        Steps per process, at most ``n``.
    preconditioner : callable, optional
        ``V -> P⁻¹ V``: then the process is the implicit one on
        ``P^(-1/2) A P^(-1/2)`` (module docstring).
    breakdown_tolerance : float, optional
        1e-10 in float64 and 1e-5 in float32 by default.

    Returns
    -------
    LanczosResult
    """
    dtype = start.dtype
    n, s = int(start.shape[0]), int(start.shape[1])
    k = int(min(steps, n))
    if breakdown_tolerance is None:
        breakdown_tolerance = _tolerances(dtype)[1]
    with_y = preconditioner is not None
    precondition = preconditioner if with_y else _identity

    mv0 = precondition(start)
    norm = _tf.sqrt(_tf.maximum(_tf.reduce_sum(start * mv0, axis=0), 0.0))
    active = norm > 0.0
    inverse = 1.0 / _safe(norm)
    zero = _tf.zeros_like(start)
    q0 = _tf.where(active, start * inverse, zero)
    y0 = _tf.where(active, mv0 * inverse, zero) if with_y else q0

    def slot(j):
        return _tf.one_hot(j, k, dtype=dtype)

    def cond(j, active, *rest):
        return _tf.reduce_any(active)

    def body(j, active, steps_taken, broke, scale, alpha, beta, basis,
             y_basis, q, y, q_prev, beta_prev):
        y_basis_ = y_basis if with_y else basis
        w = matvec(y)
        a = _tf.reduce_sum(y * w, axis=0)
        w = w - a * q - beta_prev * q_prev
        # products and sums rather than an einsum: on the CPU, TensorFlow
        # 2.20's oneDNN batched matmul returns wrong float32 results once
        # the contraction passes about 16 400 (measured 2026-10-23;
        # 2-D matmuls and float64 are unaffected)
        for _ in range(2):
            c = _tf.reduce_sum(y_basis_ * w[None], axis=1)
            w = w - _tf.reduce_sum(basis * c[:, None, :], axis=0)
        mw = precondition(w)
        b = _tf.sqrt(_tf.maximum(_tf.reduce_sum(w * mw, axis=0), 0.0))
        scale = _tf.maximum(scale, _tf.maximum(_tf.abs(a), b))
        broken = active & (b <= breakdown_tolerance * scale)
        going = active & ~broken
        b_kept = _tf.where(going, b, _tf.zeros_like(b))
        inverse = 1.0 / _safe(b)
        q_next = _tf.where(going, w * inverse, _tf.zeros_like(w))
        y_next = _tf.where(going, mw * inverse, _tf.zeros_like(w)) \
            if with_y else q_next
        # each slot is written once, onto zeros; a write past the end
        # (j + 1 = k) is a one-hot of zeros
        alpha = alpha + slot(j)[:, None] * _tf.where(active, a,
                                                     _tf.zeros_like(a))
        beta = beta + slot(j)[:, None] * b_kept
        basis = basis + slot(j + 1)[:, None, None] * q_next
        if with_y:
            y_basis = y_basis + slot(j + 1)[:, None, None] * y_next
        return (j + 1, going, steps_taken + _tf.cast(active, _tf.int32),
                broke | broken, scale, alpha, beta, basis, y_basis,
                q_next, y_next, q, b_kept)

    first = slot(0)[:, None, None]
    state = (_tf.constant(0), active, _tf.zeros([s], _tf.int32),
             _tf.zeros([s], _tf.bool), _tf.zeros([s], dtype),
             _tf.zeros([k, s], dtype), _tf.zeros([k, s], dtype),
             first * q0, first * y0 if with_y else _tf.zeros([], dtype),
             q0, y0, zero, _tf.zeros([s], dtype))
    out = _tf.while_loop(cond, body, state, maximum_iterations=k)
    _, _, steps_taken, broke, _, alpha, beta, basis = out[:8]
    return LanczosResult(basis=_tf.transpose(basis, [1, 0, 2]), alpha=alpha,
                         beta=beta[:k - 1], steps_taken=steps_taken,
                         breakdown=broke, beta_last=beta[k - 1])


def _tridiagonal(alpha, beta):
    # [..., k] and [..., k - 1] to the dense [..., k, k]
    return _tf.linalg.diag(alpha) + _tf.linalg.diag(beta, k=1) \
        + _tf.linalg.diag(beta, k=-1)


def lanczos_solve(basis, alpha, beta, x):
    """``Q T⁻¹ Qᵀ X`` for one Lanczos process: the Krylov approximation of
    ``A⁻¹ X``, never above it in the sense ``xᵀ Q T⁻¹ Qᵀ x <= xᵀ A⁻¹ x``.

    Parameters
    ----------
    basis : Tensor
        ``[n, k]``.
    alpha, beta : Tensor
        ``[k]`` and ``[k - 1]``.
    x : Tensor
        ``[n, t]``.

    Returns
    -------
    Tensor
        ``[n, t]``.
    """
    chol = _tf.linalg.cholesky(_tridiagonal(alpha, beta))
    return _tf.matmul(basis, _tf.linalg.cholesky_solve(
        chol, _tf.matmul(basis, x, transpose_a=True)))


def lanczos_inverse_root(basis, alpha, beta):
    """``Q T^(-1/2)``, whose product with its transpose is ``Q T⁻¹ Qᵀ``.

    Parameters
    ----------
    basis : Tensor
        ``[n, k]``.
    alpha, beta : Tensor
        ``[k]`` and ``[k - 1]``.

    Returns
    -------
    Tensor
        ``[n, k]``.
    """
    theta, v = _tf.linalg.eigh(_tridiagonal(alpha, beta))
    theta = _tf.maximum(theta, _tiny(theta.dtype))
    return _tf.matmul(basis, _tf.matmul(v * theta[None, :] ** -0.5, v,
                                        transpose_b=True))


class SLQResult(NamedTuple):
    """Output of `slq_logdet`.

    Attributes
    ----------
    logdet : Tensor
        The mean of the per-probe estimates.
    per_probe : Tensor
        ``[s]``, one estimate of ``log|A|`` per probe, a preconditioner's
        ``log|P|`` included.
    standard_error : Tensor
        ``std(per_probe) / sqrt(s)``; NaN for one probe.
    steps_taken : Tensor
        ``[s]``.
    n_nonpositive : Tensor
        Ritz values at or below zero, clipped to the smallest positive
        number; zero for a positive definite operator.
    """
    logdet: _tf.Tensor
    per_probe: _tf.Tensor
    standard_error: _tf.Tensor
    steps_taken: _tf.Tensor
    n_nonpositive: _tf.Tensor


def _quadrature_log(result):
    # e1ᵀ log(T) e1 per process; past its steps a process's T is padded
    # with ones on the diagonal, a block of log 1 = 0 that e1 does not see
    k = int(result.alpha.shape[0])
    taken = _tf.range(k)[:, None] < result.steps_taken[None, :]
    alpha = _tf.where(taken, result.alpha, _tf.ones_like(result.alpha))
    theta, v = _tf.linalg.eigh(_tridiagonal(_tf.transpose(alpha),
                                            _tf.transpose(result.beta)))
    weights = v[:, 0, :] ** 2
    n_nonpositive = _tf.reduce_sum(_tf.cast(theta <= 0.0, _tf.int32))
    theta = _tf.maximum(theta, _tiny(theta.dtype))
    return _tf.reduce_sum(weights * _tf.math.log(theta), axis=1), \
        n_nonpositive


def slq_logdet(matvec, probes, steps, preconditioner=None,
               logdet_preconditioner=0.0, probe_batch=None,
               breakdown_tolerance=None):
    """Stochastic Lanczos quadrature estimate of ``log|A|``.

    ``log|A| = tr log A`` is estimated as ``n e1ᵀ log(T_i) e1`` averaged
    over the probes, ``T_i`` the Lanczos tridiagonal from the probe ``i``
    normalized to unit length (in the ``P⁻¹`` norm with a preconditioner).
    Any isotropic probe distribution is unbiased, Rademacher probes
    included; with a preconditioner the probes must be drawn from
    ``N(0, P)``. The caller supplies them, so that they can stay fixed while
    an objective is compared at several parameter values.

    Parameters
    ----------
    matvec : callable
        ``V -> A V``.
    probes : Tensor
        ``[n, s]``.
    steps : int
        Lanczos steps per probe.
    preconditioner : callable, optional
        ``V -> P⁻¹ V``.
    logdet_preconditioner : float or Tensor
        ``log|P|``, added to every probe's estimate.
    probe_batch : int, optional
        Probes run at once, all of them by default; bounds the memory at
        ``2 n k probe_batch`` numbers.
    breakdown_tolerance : float, optional
        As in `lanczos`.

    Returns
    -------
    SLQResult
    """
    n, s = int(probes.shape[0]), int(probes.shape[1])
    batch = s if probe_batch is None else int(probe_batch)
    values, taken, nonpositive = [], [], 0
    for lo in range(0, s, batch):
        result = lanczos(matvec, probes[:, lo:lo + batch], steps,
                         preconditioner, breakdown_tolerance)
        v, count = _quadrature_log(result)
        values.append(v)
        taken.append(result.steps_taken)
        nonpositive = nonpositive + count
    per_probe = n * _tf.concat(values, axis=0) + logdet_preconditioner
    mean = _tf.reduce_mean(per_probe)
    if s > 1:
        variance = _tf.reduce_sum((per_probe - mean) ** 2) / (s - 1)
        standard_error = _tf.sqrt(variance / s)
    else:
        standard_error = _tf.constant(_np.nan, per_probe.dtype)
    return SLQResult(logdet=mean, per_probe=per_probe,
                     standard_error=standard_error,
                     steps_taken=_tf.concat(taken, axis=0),
                     n_nonpositive=nonpositive)


def rademacher_probes(seed, n, s, dtype=_tf.float32):
    """``[n, s]`` Rademacher probes (each entry +1 or -1), stateless.

    Parameters
    ----------
    seed : tuple of int
        The two-integer seed of TensorFlow's stateless generators.
    n, s : int
        Dimension and number of probes.
    dtype : tf.DType

    Returns
    -------
    Tensor
    """
    bits = _tf.random.stateless_uniform([n, s], seed, minval=0, maxval=2,
                                        dtype=_tf.int32)
    return _tf.cast(2 * bits - 1, dtype)
