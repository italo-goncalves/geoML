"""Kronecker products, Krylov methods and the low-rank preconditioner of
`geoml.math.linalg`, the gridded GP's linear algebra.

Against the research prototype (`kgp`, NumPy, float64) through
`fixtures/gridded_kgp.npz`, in float64 to rounding: conjugate gradients'
solution and per-column iterations, Lanczos's tridiagonals and bases,
stochastic Lanczos quadrature's per-probe estimates with and without the
preconditioner, the pivoted Cholesky and the preconditioner's
log-determinant and solve. And without an oracle: the products against
dense ones, a batch of columns giving what each would alone, an orthonormal
basis, the Galerkin bound, an exact invariant subspace on breakdown, a
float32 solve to its tolerance, and the loops running inside a
``tf.function``.
"""
import os

import numpy as np
import pytest
import tensorflow as tf

from geoml.math.linalg import kronecker, krylov, preconditioners

FIXTURES = np.load(os.path.join(os.path.dirname(__file__), "fixtures",
                                "gridded_kgp.npz"))
A = FIXTURES["krylov/a"]
B = FIXTURES["krylov/b"]


def _matvec(matrix, dtype=tf.float64):
    m = tf.constant(matrix, dtype)
    return lambda v: tf.matmul(m, v)


@pytest.mark.parametrize("shape", [[5], [4, 3], [3, 4, 2]])
def test_the_kronecker_product_matches_the_dense_one(shape):
    rng = np.random.default_rng(0)
    factors = [rng.standard_normal([g, g]) for g in shape]
    dense = np.ones([1, 1])
    for f in factors:
        dense = np.kron(dense, f)
    v = rng.standard_normal([dense.shape[0], 3])
    tf_factors = [tf.constant(f) for f in factors]
    out = kronecker.kron_matvec(tf_factors, tf.constant(v))
    np.testing.assert_allclose(out.numpy(), dense @ v, atol=1e-12)
    out = kronecker.kron_matvec(tf_factors, tf.constant(v[:, 0]))
    np.testing.assert_allclose(out.numpy(), dense @ v[:, 0], atol=1e-12)


def test_the_symmetric_root_clips_and_does_not_flip():
    m = np.diag([4.0, 1.0, -1e-9])
    root, eigenvalues = kronecker.symmetric_root(tf.constant(m))
    np.testing.assert_allclose(root.numpy(), np.diag([2.0, 1.0, 0.0]))
    assert eigenvalues.numpy().min() < 0


# a condition number of 1e4 takes CG past n = 60 iterations: an iterate
# stopped short of convergence depends on the rounding of every product,
# so only converged solutions are compared, and iteration counts not at all
def test_conjugate_gradients_are_the_prototypes():
    x, info = krylov.conjugate_gradients(_matvec(A), tf.constant(B),
                                         tolerance=1e-10, max_iterations=1000)
    assert info.converged.numpy().all() and not info.breakdown.numpy()
    np.testing.assert_allclose(x.numpy(), FIXTURES["krylov/cg_x"],
                               rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(x.numpy(), np.linalg.solve(A, B), rtol=1e-6)
    history = info.residual_history.numpy()
    assert history.shape == (int(info.n_iterations) + 1, 3)
    assert np.all(history[-1] <= 1e-10)


def test_a_batch_of_columns_gives_what_each_column_would():
    x, info = krylov.conjugate_gradients(_matvec(A), tf.constant(B),
                                         max_iterations=1000)
    for j in range(B.shape[1]):
        xj, infoj = krylov.conjugate_gradients(
            _matvec(A), tf.constant(B[:, j]), max_iterations=1000)
        # the iterations are the same up to rounding, which on this
        # condition number moves the count to 1e-8 by a few (5 on the GPU)
        np.testing.assert_allclose(x.numpy()[:, j], xj.numpy(), rtol=1e-6,
                                   atol=1e-9)
        assert abs(int(info.iterations.numpy()[j])
                   - int(infoj.iterations.numpy()[0])) \
            <= 0.05 * int(infoj.iterations.numpy()[0])


def test_a_preconditioner_changes_the_route_not_the_answer():
    pre = preconditioners.LowRankPreconditioner(tf.zeros([60, 0],
                                                         tf.float64), 2.0)
    x, _ = krylov.conjugate_gradients(_matvec(A), tf.constant(B),
                                      preconditioner=pre.solve,
                                      max_iterations=1000)
    np.testing.assert_allclose(x.numpy(), np.linalg.solve(A, B), rtol=1e-6)


def test_float32_solves_to_its_tolerance():
    # a well-conditioned system, as site space's I + B½ W Σ Wᵀ B½ is
    rng = np.random.default_rng(3)
    g = rng.standard_normal([200, 200]) / np.sqrt(200)
    a = np.eye(200) + g @ g.T
    b = rng.standard_normal([200, 2])
    x, info = krylov.conjugate_gradients(_matvec(a, tf.float32),
                                         tf.constant(b, tf.float32))
    assert info.converged.numpy().all()
    exact = np.linalg.solve(a, b)
    assert np.max(np.abs(x.numpy() - exact)) <= 1e-4 * np.max(np.abs(exact))


def test_lanczos_is_the_prototypes():
    result = krylov.lanczos(_matvec(A), tf.constant(FIXTURES["krylov/start"]),
                            20)
    np.testing.assert_allclose(result.alpha.numpy(),
                               FIXTURES["krylov/lanczos_alpha"], rtol=1e-8)
    np.testing.assert_allclose(result.beta.numpy(),
                               FIXTURES["krylov/lanczos_beta"], rtol=1e-8)
    np.testing.assert_allclose(result.basis.numpy(),
                               FIXTURES["krylov/lanczos_basis"], atol=1e-8)
    for j in range(4):
        q = result.basis.numpy()[:, :, j]
        np.testing.assert_allclose(q.T @ q, np.eye(20), atol=1e-12)


def test_float32_lanczos_holds_past_the_onednn_batched_matmul_limit():
    # TensorFlow 2.20's float32 batched matmul on the CPU goes wrong past a
    # contraction of about 16 400; the reorthogonalization must not use it
    n = 20000
    diagonal = np.linspace(1.0, 100.0, n)
    start = np.random.default_rng(5).standard_normal([n, 4])
    results = {}
    for dtype in (tf.float64, tf.float32):
        d = tf.constant(diagonal[:, None], dtype)
        results[dtype] = krylov.lanczos(lambda v: d * v,
                                        tf.constant(start, dtype), 30)
    a64 = results[tf.float64].alpha.numpy()
    a32 = results[tf.float32].alpha.numpy()
    assert np.all(results[tf.float32].steps_taken.numpy() == 30)
    np.testing.assert_allclose(a32, a64, rtol=1e-3)


def test_breakdown_finds_an_invariant_subspace_and_a_zero_start_no_step():
    eigenvalues = np.array([1.0, 2.0, 5.0])
    matrix = np.diag(np.concatenate([eigenvalues, np.zeros(7)]))
    start = np.zeros([10, 2])
    start[:3, 0] = 1.0
    result = krylov.lanczos(_matvec(matrix), tf.constant(start), 8)
    assert result.steps_taken.numpy().tolist() == [3, 0]
    assert result.breakdown.numpy()[0]
    alpha = result.alpha.numpy()[:3, 0]
    beta = result.beta.numpy()[:2, 0]
    t = np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1)
    np.testing.assert_allclose(np.linalg.eigvalsh(t), eigenvalues, rtol=1e-10)


def test_the_krylov_solve_respects_the_galerkin_bound():
    start = tf.constant(B[:, :1])
    result = krylov.lanczos(_matvec(A), start, 15)
    q, alpha, beta = result.basis[:, :, 0], result.alpha[:, 0], \
        result.beta[:, 0]
    x = tf.constant(np.random.default_rng(4).standard_normal([60, 5]))
    approx = tf.reduce_sum(x * krylov.lanczos_solve(q, alpha, beta, x), 0)
    exact = np.sum(x.numpy() * np.linalg.solve(A, x.numpy()), 0)
    assert np.all(approx.numpy() <= exact * (1 + 1e-10))
    root = krylov.lanczos_inverse_root(q, alpha, beta)
    np.testing.assert_allclose(
        tf.matmul(root, root, transpose_b=True).numpy(),
        krylov.lanczos_solve(q, alpha, beta, tf.eye(60, dtype=tf.float64)
                             ).numpy(), atol=1e-8)


def test_quadrature_is_the_prototypes():
    slq = krylov.slq_logdet(_matvec(A), tf.constant(FIXTURES["krylov/probes"]),
                            25)
    np.testing.assert_allclose(slq.per_probe.numpy(),
                               FIXTURES["krylov/slq_per_probe"], rtol=1e-9)
    exact = np.linalg.slogdet(A)[1]
    assert abs(slq.logdet.numpy() - exact) <= 4 * slq.standard_error.numpy()


def test_quadrature_in_chunks_is_quadrature_at_once():
    probes = tf.constant(FIXTURES["krylov/probes"])
    whole = krylov.slq_logdet(_matvec(A), probes, 25)
    chunked = krylov.slq_logdet(_matvec(A), probes, 25, probe_batch=3)
    np.testing.assert_allclose(chunked.per_probe.numpy(),
                               whole.per_probe.numpy(), rtol=1e-12)


def test_the_pivoted_cholesky_is_the_prototypes():
    k = tf.constant(FIXTURES["preconditioner/k"])
    chol = preconditioners.pivoted_cholesky(tf.linalg.diag_part(k),
                                            lambda i: k[i], 15)
    np.testing.assert_array_equal(chol.pivots.numpy(),
                                  FIXTURES["preconditioner/pivots"])
    np.testing.assert_allclose(chol.factor.numpy(),
                               FIXTURES["preconditioner/factor"], atol=1e-10)
    np.testing.assert_allclose(chol.residual_trace.numpy(),
                               FIXTURES["preconditioner/residual_trace"],
                               rtol=1e-8)


@pytest.mark.parametrize("dtype", [tf.float64, tf.float32])
def test_the_blocked_pivoted_cholesky_is_as_good_as_the_greedy_one(dtype):
    k = tf.constant(FIXTURES["preconditioner/k"], dtype)
    diagonal = tf.linalg.diag_part(k)
    greedy = preconditioners.pivoted_cholesky(diagonal, lambda i: k[i], 16)
    blocked = preconditioners.block_pivoted_cholesky(
        diagonal, lambda rows: tf.gather(k, rows), 16, block=4)
    f = blocked.factor.numpy().astype(np.float64)
    trace = np.trace(FIXTURES["preconditioner/k"] - f @ f.T)
    assert np.isclose(float(blocked.residual_trace), trace, rtol=1e-3,
                      atol=1e-4)
    assert float(blocked.residual_trace) \
        <= 1.5 * float(greedy.residual_trace) + 1e-6
    # a factor of a positive semi-definite approximation from below
    assert np.linalg.eigvalsh(FIXTURES["preconditioner/k"] - f @ f.T).min() \
        > -1e-4


def test_the_preconditioner_is_the_prototypes():
    factor = tf.constant(FIXTURES["preconditioner/factor"])
    pre = preconditioners.LowRankPreconditioner(factor, 0.1)
    # the capacitance is ill-conditioned at a shift of 0.1
    np.testing.assert_allclose(pre.logdet.numpy(),
                               FIXTURES["preconditioner/logdet"], rtol=1e-7)
    np.testing.assert_allclose(pre.solve(tf.constant(B)).numpy(),
                               FIXTURES["preconditioner/solve"], rtol=1e-6)
    np.testing.assert_allclose(pre.matvec(pre.solve(tf.constant(B))).numpy(),
                               B, atol=1e-10)

    k_noisy = FIXTURES["preconditioner/k"] + 0.1 * np.eye(60)
    slq = krylov.slq_logdet(_matvec(k_noisy),
                            tf.constant(FIXTURES["preconditioner/probes"]),
                            10, preconditioner=pre.solve,
                            logdet_preconditioner=pre.logdet)
    # off by as much as log|P| is, the capacitance being ill-conditioned
    np.testing.assert_allclose(slq.per_probe.numpy(),
                               FIXTURES["preconditioner/slq_per_probe"],
                               atol=1e-6)


def test_preconditioner_draws_have_its_covariance():
    factor = tf.constant(FIXTURES["preconditioner/factor"][:, :4])
    pre = preconditioners.LowRankPreconditioner(factor, 0.5)
    draws = pre.sample(
        tf.random.stateless_normal([4, 200000], [1, 2], dtype=tf.float64),
        tf.random.stateless_normal([60, 200000], [3, 4], dtype=tf.float64)
    ).numpy()
    expected = pre.matvec(tf.eye(60, dtype=tf.float64)).numpy()
    np.testing.assert_allclose(draws @ draws.T / 200000, expected,
                               atol=0.03)


def test_the_loops_run_inside_a_tf_function():
    matvec = _matvec(A)

    @tf.function
    def solve_and_estimate(b, probes):
        x, info = krylov.conjugate_gradients(matvec, b, max_iterations=1000)
        slq = krylov.slq_logdet(matvec, probes, 25)
        return x, slq.per_probe

    x, per_probe = solve_and_estimate(tf.constant(B),
                                      tf.constant(FIXTURES["krylov/probes"]))
    np.testing.assert_allclose(x.numpy(), np.linalg.solve(A, B), rtol=1e-6)
    np.testing.assert_allclose(per_probe.numpy(),
                               FIXTURES["krylov/slq_per_probe"], rtol=1e-9)


def test_rademacher_probes_are_signs_and_repeat_with_the_seed():
    probes = krylov.rademacher_probes([5, 6], 100, 4)
    assert set(np.unique(probes.numpy())) == {-1.0, 1.0}
    np.testing.assert_array_equal(
        probes.numpy(), krylov.rademacher_probes([5, 6], 100, 4).numpy())
