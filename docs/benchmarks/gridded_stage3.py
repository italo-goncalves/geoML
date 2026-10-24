"""Stage 3's gate for the gridded GP, E6 ported, 2026-10-24
(`docs/gridded-gp.md`).

Usage: python docs/benchmarks/gridded_stage3.py [cpu|gpu]

The research's E6 (`Kronecker GP`, `experiments/results/e06.md`) on its
three Walker Lake cases, at its fixed hyperparameters (an exact-GP fit
there, `data/processed/e06_results.json`): z = sqrt(V) standardized by the
samples' mean and sd, 5% of the 470 samples shifted by N(0, 3²) for a
Student's t (nu 4) and a Laplace likelihood, and the indicator of the 75%
quantile under a probit. Matérn 3/2, grid r/h = 16, the residual collapsed.
For each: `GriddedVGP.e_step` at its defaults (step 0.5 after five warm-up
sweeps, the fallbacks armed, 40 sweeps) and by Gauss-Newton throughout,
against a dense reference -- exact CVI on the closed-form kernel at the
data, 300 sweeps at step 0.25 after five warm-up -- in the read-out means
(RMS difference over the reference's RMS), the posterior standard
deviations (median ratio) and the evidence lower bound; and the held-out
RMSE on 2000 exhaustive nodes beside an exact Gaussian-likelihood GP's. The
research's numbers (its own outlier draws): Student's t gridded 1.3% /
1.001 / ELBO within 0.003 of dense, held-out 0.616 against the Gaussian's
0.710; Laplace 1.3% / 1.002, 0.638; probit 0.5% / 1.001; Gauss-Newton
wider, sd ratio 1.07-1.09.

Results go to `docs/benchmarks/figures/gridded_stage3_<label>.txt`.
"""
import os
import sys
import time

LABEL = sys.argv[1] if len(sys.argv) > 1 else "cpu"
if LABEL != "gpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
here = os.path.dirname(os.path.abspath(__file__))
root = os.environ.get("GEOML_ROOT") or os.path.abspath(
    os.path.join(here, "..", ".."))
sys.path.insert(0, root)
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

import geoml  # noqa: E402
import geoml.gridded as gridded  # noqa: E402
from geoml.gridded import expectations as ex  # noqa: E402

OUT = os.path.join(here, "figures", "gridded_stage3_%s.txt" % LABEL)
# the research's hyperparameters (`e06_results.json`, "walker_hyper")
GAUSS = dict(ranges=[58.60267086280289, 75.97876996682332],
             amplitude=1.015814225100636, noise=0.24557624756853008)
BERN = dict(ranges=[89.62312807690287, 197.54526832855143],
            amplitude=2.1021980733988066, mean=-0.6711457890789655)
lines = []


def say(text=""):
    print(text, flush=True)
    lines.append(text)


def matern32(a, b, ranges):
    d = np.sqrt((((a[:, None, :] - b[None, :, :]) / ranges) ** 2).sum(-1))
    return (1.0 + 5.0 * d) * np.exp(-5.0 * d)


def walker():
    point, grid = geoml.datasets.walker()
    x = np.asarray(point.coordinates, float)
    z = np.sqrt(np.asarray(point.variables["V"].measurements.values, float))
    mu, sd = z.mean(), z.std()
    y = (z - mu) / sd
    rng = np.random.default_rng(20261011)
    bad = rng.choice(len(y), 24, replace=False)
    y_out = y.copy()
    y_out[bad] += 3.0 * rng.standard_normal(24)
    xg = np.asarray(grid.coordinates, float)
    zg = (np.sqrt(np.asarray(grid.variables["V"].measurements.values,
                             float)) - mu) / sd
    taken = set(map(tuple, np.round(x).astype(int)))
    free = np.array([i for i, p in enumerate(np.round(xg).astype(int))
                     if tuple(p) not in taken])
    held = rng.choice(free, 2000, replace=False)
    return x, y, y_out, xg[held], zg[held]


def dense_cvi(likelihood, k, y, mean0, sweeps=300, step=0.25, warm_up=5):
    """Exact CVI at the data on the dense kernel matrix ``k``, the same
    expectations with no residual: the reference."""
    n = len(y)
    location, beta = np.zeros(n), np.full(n, 1e-2)
    zero = tf.zeros(n, tf.float64)
    for sweep in range(sweeps):
        gain = np.linalg.solve(k + np.diag(1.0 / beta), k).T
        mean = gain @ (location / beta)
        variance = np.diag(k - gain @ k)
        _, a, b = ex.site_derivatives(likelihood, tf.constant(y),
                                      tf.constant(mean + mean0),
                                      tf.constant(variance), zero)
        a, b = np.asarray(a), np.asarray(b)
        s = step * min(1.0, (sweep + 1) / (warm_up + 1))
        location = (1 - s) * location + s * (a - 2 * b * mean)
        beta = np.maximum(-2.0 * ((1 - s) * (-0.5 * beta) + s * b), 1e-8)
    gain = np.linalg.solve(k + np.diag(1.0 / beta), k).T
    mean = gain @ (location / beta)
    cov = k - gain @ k
    expected = ex.expected_log_likelihood(
        likelihood, tf.constant(y), tf.constant(mean + mean0),
        tf.constant(np.diag(cov).copy()), zero)
    chol_k = np.linalg.cholesky(k + 1e-10 * np.eye(n))
    chol_s = np.linalg.cholesky(cov + 1e-10 * np.eye(n))
    kl = 0.5 * (np.trace(np.linalg.solve(k, cov))
                + mean @ np.linalg.solve(k, mean) - n) \
        + np.sum(np.log(np.diag(chol_k))) - np.sum(np.log(np.diag(chol_s)))
    return mean, np.diag(cov), float(tf.reduce_sum(expected)) - kl


def gridded_model(x, y, likelihood, hyper, binary=False):
    data = geoml.data.PointData.from_array(x)
    if binary:
        data.add_binary_variable("Z", ["high", "low"],
                                 np.where(y > 0.5, "high", "low"))
    else:
        data.add_continuous_variable("Z", y)
    geoml.set_seed(20261011)
    spacing = min(hyper["ranges"]) / 16.0
    node = gridded.GP(spacing=[spacing, spacing],
                      kernel=geoml.kernels.Matern32())
    model = gridded.GriddedVGP(data, {"Z": likelihood}, node,
                               options=geoml.models._ModelOptions(
                                   verbose=False))
    node.parameters["ranges"].set_limits(np.full(2, 1e-9), np.full(2, 1e9))
    node.parameters["ranges"].set_value(np.asarray(hyper["ranges"]))
    node.parameters["amplitude"].set_limits(1e-9, 1e9)
    node.parameters["amplitude"].set_value(hyper["amplitude"])
    return model


def readouts(model):
    prior = model.leaf.prior(model.dtype)
    residual, _ = prior.residual(model._interpolation)
    beta, ytilde = model._sites(prior, residual)
    posterior = gridded.posterior.SitePosterior(prior, model._interpolation,
                                                beta)
    return model._data_marginals(posterior, ytilde, residual)


def compare(name, model, reference, update, xt=None, zt=None):
    start = time.perf_counter()
    record = model.e_step(sweeps=40, update=update)
    seconds = time.perf_counter() - start
    mean, variance = readouts(model)
    elbo, _, _ = model._elbo([1, 2])
    r_mean, r_var, r_elbo = reference
    relative = np.sqrt(np.mean((mean - r_mean) ** 2)) \
        / np.sqrt(np.mean(r_mean ** 2))
    ratio = np.median(np.sqrt(variance) / np.sqrt(r_var))
    held = ""
    if xt is not None:
        target = geoml.data.PointData.from_array(xt)
        model.predict(target, n_sim=2, include_noise=False)
        latent = np.asarray(target.variables["Z"].latent_mean.values)
        held = "%.3f" % np.sqrt(np.mean((latent - zt) ** 2))
    say("| %s | %s | %d%s | %s | %d | %.4f | %.3f | %.3f | %.3f | %s | %.1f |"
        % (name, update, record["sweeps"],
           "" if record["converged"] else "*", record["update"],
           record["clipped"], relative, ratio, elbo, elbo - r_elbo, held,
           seconds))


x, y, y_out, xt, zt = walker()
say("## E6 on Walker Lake: gridded E-step against dense CVI")
say()
say("| case | started | sweeps | last update | clipped | mean rel. RMS | "
    "sd ratio | ELBO | - dense | held-out RMSE | s |")
say("|---|---|---|---|---|---|---|---|---|---|---|")
k_gauss = 1.015814225100636 ** 2 * matern32(x, x, np.asarray(GAUSS["ranges"]))
cases = []
student = geoml.likelihood.StudentT(geoml.warping.Identity(1))
student.parameters["df"].set_value(np.full([1, 1, 1], 4.0))
student.parameters["scale"].set_value(np.full([1, 1, 1],
                                              np.sqrt(GAUSS["noise"])))
laplace = geoml.likelihood.Laplace(geoml.warping.Identity(1))
laplace.parameters["scale"].set_value(np.full([1, 1, 1],
                                              np.sqrt(GAUSS["noise"] / 2)))
for name, likelihood in (("Student's t", student), ("Laplace", laplace)):
    reference = dense_cvi(likelihood, k_gauss, y_out, 0.0)
    for update in ("cvi", "gauss-newton"):
        model = gridded_model(x, y_out, likelihood, GAUSS)
        compare(name, model, reference, update, xt, zt)
probit = geoml.likelihood.Bernoulli(shift=BERN["mean"])
y_bin = (y > np.quantile(y, 0.75)).astype(float)
k_bern = BERN["amplitude"] ** 2 * matern32(x, x, np.asarray(BERN["ranges"]))
reference = dense_cvi(probit, k_bern, y_bin, 0.0)
for update in ("cvi", "gauss-newton"):
    model = gridded_model(x, y_bin, probit, BERN, binary=True)
    # which label is one, as the model reads it
    measured = model.y[:, 0]
    if not np.array_equal(measured, y_bin):
        raise RuntimeError("the indicator's coding differs from the reference")
    compare("probit", model, reference, update)

# the exact Gaussian-likelihood GP, held out
kt = 1.015814225100636 ** 2 * matern32(xt, x, np.asarray(GAUSS["ranges"]))
gauss_mean = kt @ np.linalg.solve(k_gauss + GAUSS["noise"] * np.eye(len(x)),
                                  y_out)
say()
say("* not converged to a change of 1e-6. Exact Gaussian-likelihood GP, "
    "held-out RMSE %.3f." % np.sqrt(np.mean((gauss_mean - zt) ** 2)))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
