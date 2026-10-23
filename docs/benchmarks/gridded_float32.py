"""Stage 1's float32 gate for the gridded GP, 2026-10-23 (`docs/gridded-gp.md`).

Usage: python docs/benchmarks/gridded_float32.py [cpu|gpu|gpu_no_tf32]

The same TensorFlow code run in float64 and in float32, at sizes the port
is for, on the CPU with the GPU hidden or on the GPU -- `gpu` as TensorFlow
runs float32 there by default, its matmuls in TF32, `gpu_no_tf32` with TF32
switched off: a 2-D grid of 200 x 200 points
(Matérn 3/2, ranges of 15 spacings) and a 3-D one of 40 x 40 x 40
(Matérn 5/2), each read at 20 000 random locations at mine coordinates.
First the operators -- the prior's product and square root, the
interpolation, the quadratic form and residual -- as the largest error of
float32 relative to float64's largest value. Then what the objective is
made of, on the site-space matrix A = I + B½ W Σ Wᵀ B½ of a Gaussian
likelihood with the residual collapsed into the noise, at three nuggets
(B = 1 / (nugget + residual), so the smaller the nugget the worse A's
conditioning): the conjugate-gradients solve and the quadratic form yᵀ B½
A⁻¹ B½ y, the stochastic Lanczos log-determinant (16 probes, 50 steps,
the same probes in both precisions), and the dense Cholesky
log-determinant of A over the first 2000 sites. The gate (stage 1-2): the
objective's pieces agree within the SLQ standard error, and in any case
within 0.1 nat. Results go to `docs/benchmarks/figures/gridded_float32_<label>.txt`.
"""
import os
import sys
import time

LABEL = sys.argv[1] if len(sys.argv) > 1 else "cpu"
if not LABEL.startswith("gpu"):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
here = os.path.dirname(os.path.abspath(__file__))
root = os.environ.get("GEOML_ROOT") or os.path.abspath(
    os.path.join(here, "..", ".."))
sys.path.insert(0, root)
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

if LABEL == "gpu_no_tf32":
    tf.config.experimental.enable_tensor_float_32_execution(False)

import geoml.kernels as kr  # noqa: E402
from geoml.gridded.grid import InducingGrid  # noqa: E402
from geoml.gridded.interpolation import Interpolation  # noqa: E402
from geoml.gridded.prior import KroneckerPrior  # noqa: E402
from geoml.math.linalg import krylov  # noqa: E402

OUT = os.path.join(here, "figures", "gridded_float32_%s.txt" % LABEL)
N_SITES = 20000
N_DENSE = 2000
NUGGETS = [1e-1, 1e-2, 1e-4]
PROBES, STEPS = 16, 50
OFFSET = np.array([6.5e5, 7.8e6, 1.2e3])

CASES = {
    "2d": dict(upper=[975.0, 975.0], spacing=[5.0, 5.0],
               ranges=[75.0, 75.0], kernel=kr.Matern32),
    "3d": dict(upper=[175.0, 175.0, 70.0], spacing=[5.0, 5.0, 2.0],
               ranges=[60.0, 60.0, 20.0], kernel=kr.Matern52),
}

lines = []


def say(text=""):
    print(text, flush=True)
    lines.append(text)


def relative(a32, a64):
    a64 = np.asarray(a64, dtype=np.float64)
    return np.max(np.abs(np.asarray(a32, np.float64) - a64)) \
        / np.max(np.abs(a64))


def timed(function, *args, repeat=3):
    function(*args)
    start = time.perf_counter()
    for _ in range(repeat):
        out = function(*args)
    return out, (time.perf_counter() - start) / repeat


def site_matvec(prior, w, beta_sqrt):
    def matvec(v):
        inner = w.apply(prior.matvec(w.apply_transpose(beta_sqrt[:, None]
                                                       * v)))
        return v + beta_sqrt[:, None] * inner
    return matvec


say("gridded GP, float32 against float64 on the %s, %s"
    % ("GPU (%s)" % tf.config.experimental.get_device_details(
        tf.config.list_physical_devices("GPU")[0])["device_name"]
       + ("" if LABEL == "gpu" else ", TF32 off")
       if LABEL.startswith("gpu") else "CPU", time.strftime("%Y-%m-%d")))
say("TensorFlow %s, intra-op threads %d" % (
    tf.__version__, tf.config.threading.get_intra_op_parallelism_threads()))
for case, c in CASES.items():
    n_dim = len(c["upper"])
    offset = OFFSET[:n_dim]
    grid = InducingGrid.from_extent(offset, offset + np.array(c["upper"]),
                                    c["spacing"])
    rng = np.random.default_rng(20261023)
    x = offset + rng.uniform(0, 1, (N_SITES, n_dim)) * np.array(c["upper"])
    say()
    say("## %s: grid %s (%d points), %s, ranges %s, %d sites" % (
        case, grid.shape, grid.size, c["kernel"].__name__, c["ranges"],
        N_SITES))

    built, dense_cov = {}, {}
    for dtype in (tf.float64, tf.float32):
        w = Interpolation(grid, x, dtype)
        prior = KroneckerPrior(grid, c["kernel"](), c["ranges"], 1.0, dtype)
        built[dtype] = (w, prior)
        # W Σ Wᵀ over the first sites, for the dense log-determinant
        w_dense = Interpolation(grid, x[:N_DENSE], dtype).to_dense()
        dense_cov[dtype] = tf.matmul(w_dense, prior.matvec(
            tf.transpose(w_dense)))
        del w_dense
    (w64, p64), (w32, p32) = built[tf.float64], built[tf.float32]

    v = rng.standard_normal((grid.size, 4))
    z = rng.standard_normal((p64.latent_size, 1))
    say()
    say("| operator | float32 error (relative) | float64 s | float32 s |")
    say("|---|---|---|---|")
    m64, t64 = timed(p64.matvec, tf.constant(v))
    m32, t32 = timed(p32.matvec, tf.constant(v, tf.float32))
    say("| prior product, 4 columns | %.1e | %.3f | %.3f |"
        % (relative(m32, m64), t64, t32))
    s64, t64 = timed(p64.sqrt_matvec, tf.constant(z))
    s32, t32 = timed(p32.sqrt_matvec, tf.constant(z, tf.float32))
    clip64, clip32 = p64.clipping(), p32.clipping()
    say("| prior square root | %.1e | %.3f | %.3f |"
        % (relative(s32, s64), t64, t32))
    a64, t64 = timed(w64.apply, tf.constant(v))
    a32, t32 = timed(w32.apply, tf.constant(v, tf.float32))
    say("| interpolation W u | %.1e | %.3f | %.3f |"
        % (relative(a32, a64), t64, t32))
    q64, t64 = timed(p64.row_quadratic_form, w64)
    q32, t32 = timed(p32.row_quadratic_form, w32)
    say("| quadratic form wᵀ K w | %.1e | %.3f | %.3f |"
        % (relative(q32, q64), t64, t32))
    r64, rep64 = p64.residual(w64)
    r32, rep32 = p32.residual(w32)
    say("| residual (absolute) | %.1e | | |"
        % np.max(np.abs(r32.numpy() - r64.numpy())))
    say()
    say("eigenvalues clipped by the square roots: %d in float64 (mass "
        "%.1e), %d in float32 (mass %.1e); residual clipped at %d rows in "
        "float64, %d in float32 (largest excess %.1e)" % (
            clip64["n_clipped"], clip64["mass"], clip32["n_clipped"],
            clip32["mass"], rep64.n_clipped, rep32.n_clipped,
            rep32.max_excess))

    # data: a draw from the prior read at the sites, plus noise
    field = w64.apply(p64.sqrt_matvec(tf.constant(z))).numpy()[:, 0]
    noise = rng.standard_normal(N_SITES)
    probes64 = krylov.rademacher_probes([7, 11], N_SITES, PROBES,
                                        tf.float64)
    say()
    say("| nugget | CG iterations 64/32 | quad. form 64 | Δ quad. "
        "| SLQ log det 64 | SLQ SE | Δ log det | dense log det 64 | "
        "Δ dense | CG s 64/32 | SLQ s 64/32 |")
    say("|---|---|---|---|---|---|---|---|---|---|---|")
    for nugget in NUGGETS:
        y = field + np.sqrt(nugget + r64.numpy()) * noise
        result = {}
        for dtype in (tf.float64, tf.float32):
            w, prior = built[dtype]
            residual = r64 if dtype == tf.float64 else r32
            beta_sqrt = 1.0 / tf.sqrt(nugget + residual)
            matvec = site_matvec(prior, w, beta_sqrt)
            b = beta_sqrt * tf.constant(y, dtype)
            start = time.perf_counter()
            solution, info = krylov.conjugate_gradients(
                matvec, b, max_iterations=1000)
            cg_time = time.perf_counter() - start
            quadratic = float(tf.reduce_sum(b * solution))
            start = time.perf_counter()
            slq = krylov.slq_logdet(matvec, tf.cast(probes64, dtype), STEPS,
                                    probe_batch=8)
            slq_time = time.perf_counter() - start

            sub = beta_sqrt[:N_DENSE]
            dense = tf.eye(N_DENSE, dtype=dtype) \
                + sub[:, None] * dense_cov[dtype] * sub[None, :]
            chol = tf.linalg.cholesky(dense)
            dense_logdet = float(2.0 * tf.reduce_sum(tf.math.log(
                tf.linalg.diag_part(chol))))
            result[dtype] = dict(
                iterations=int(info.n_iterations),
                converged=bool(info.converged.numpy().all()),
                quadratic=quadratic, logdet=float(slq.logdet),
                se=float(slq.standard_error), dense=dense_logdet,
                cg_time=cg_time, slq_time=slq_time)
        r64_, r32_ = result[tf.float64], result[tf.float32]
        say("| %.0e | %d%s/%d%s | %.2f | %.3f | %.2f | %.2f | %.3f | %.2f | "
            "%.3f | %.1f/%.1f | %.1f/%.1f |" % (
                nugget, r64_["iterations"], "" if r64_["converged"] else "*",
                r32_["iterations"], "" if r32_["converged"] else "*",
                r64_["quadratic"], r32_["quadratic"] - r64_["quadratic"],
                r64_["logdet"], r64_["se"], r32_["logdet"] - r64_["logdet"],
                r64_["dense"], r32_["dense"] - r64_["dense"],
                r64_["cg_time"], r32_["cg_time"],
                r64_["slq_time"], r32_["slq_time"]))
say()
say("* not converged within 1000 iterations. Δ = float32 - float64, in "
    "nats where it is part of the objective (the objective holds half of "
    "each).")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
