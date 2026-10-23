"""Stage 2's gates for the gridded GP, 2026-10-23 (`docs/gridded-gp.md`).

Usage: python docs/benchmarks/gridded_stage2.py <e3|e9a|e9b|objective> [cpu|gpu]

Each part ports one of the research project's experiments to `GriddedVGP`
and prints its numbers beside the research's (`Kronecker GP`,
`experiments/results/e03.md` and `e09.md`, kgp in float64):

- `e3`: the posterior and the log marginal likelihood against the exact GP
  of the original Matérn 3/2 kernel, 1000 data uniform on [0, 4]² ranges,
  400 test points, a joint draw at the true hyperparameters (no fitting),
  noise 0.01, r/h = 16, 24 and 32, in float64 and float32. ``e_mean`` is the
  largest mean difference in posterior standard deviations, ``e_var`` the
  RMS variance difference over the mean variance, ``dLML`` gridded minus
  exact in nats. Both sides plug in the same constant mean (the exact GP's
  generalized least squares estimate).
- `e9a`: Walker Lake, z = sqrt(V), the 470 samples, the hyperparameters
  searched by `train` (100 evaluations), spacing 3.8, scored on the 77 530
  exhaustive nodes that are not samples, as predictions of a measurement.
- `e9b`: random subsets of the exhaustive field plus noise of sd 2.08, N =
  1e3 to 5e4, the research's shared hyperparameters (no fitting), scored on
  10 000 held-out nodes, the micro-structure variance added as there.
- `objective`: the log marginal likelihood of `e9b`'s subsets in float32
  against float64 -- dense at 1e3, preconditioned stochastic Lanczos
  quadrature beyond -- the stage's float32 gate: within the estimate's
  standard error, and within 0.1 nat.

Results go to `docs/benchmarks/figures/gridded_stage2_<part>_<label>.txt`.
"""
import os
import sys
import time

PART = sys.argv[1]
LABEL = sys.argv[2] if len(sys.argv) > 2 else "cpu"
if LABEL != "gpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
here = os.path.dirname(os.path.abspath(__file__))
root = os.environ.get("GEOML_ROOT") or os.path.abspath(
    os.path.join(here, "..", ".."))
sys.path.insert(0, root)
import numpy as np  # noqa: E402
import scipy.stats as st  # noqa: E402
import tensorflow as tf  # noqa: E402

import geoml  # noqa: E402
import geoml.gridded as gridded  # noqa: E402
from geoml.gridded.interpolation import Interpolation  # noqa: E402

OUT = os.path.join(here, "figures", "gridded_stage2_%s_%s.txt"
                   % (PART, LABEL))
# the research's shared hyperparameters for E9 (b), fitted by an exact GP on
# the first 1000 points (`data/processed/e09_results.json`)
SHARED = {"ranges": [53.471810049241085, 62.059530620224116],
          "amplitude": 7.757826731721343, "noise": 18.347906333966765,
          "s_micro_sq": 14.03401730451316, "h": 3.5647873366160723}
S_MEAS = 2.0769903777951417
lines = []


def say(text=""):
    print(text, flush=True)
    lines.append(text)


def matern32(a, b, ranges):
    d = np.sqrt((((a[:, None, :] - b[None, :, :]) / ranges) ** 2).sum(-1))
    return (1.0 + 5.0 * d) * np.exp(-5.0 * d)


def build(x, y, spacing, ranges, amplitude, noise, dtype=tf.float32,
          extent=None):
    """A `GriddedVGP` at given hyperparameters, in a given precision."""
    data = geoml.data.PointData.from_array(x)
    data.add_continuous_variable("Z", y)
    node = gridded.GP(spacing=spacing, kernel=geoml.kernels.Matern32(),
                      extent=extent)
    likelihood = geoml.likelihood.Gaussian(geoml.warping.Identity(1))
    model = gridded.GriddedVGP(data, {"Z": likelihood}, node,
                               options=geoml.models._ModelOptions(
                                   verbose=False))
    node.parameters["ranges"].set_limits(np.full(2, 1e-9), np.full(2, 1e9))
    node.parameters["ranges"].set_value(np.asarray(ranges, dtype=float))
    node.parameters["amplitude"].set_limits(1e-9, 1e9)
    node.parameters["amplitude"].set_value(amplitude)
    likelihood.parameters["noise"].set_limits(np.full([1, 1, 1], 1e-9),
                                              np.full([1, 1, 1], 1e9))
    likelihood.parameters["noise"].set_value(np.full([1, 1, 1], noise))
    if dtype != model.dtype:
        model.dtype = dtype
        model._interpolation = Interpolation(
            node.grid, node.to_frame(x), dtype)
    return model


def predict(model, x, n_sim=4):
    target = geoml.data.PointData.from_array(x)
    start = time.perf_counter()
    model.predict(target, n_sim=n_sim, include_noise=False)
    seconds = time.perf_counter() - start
    v = target.variables["Z"]
    return np.asarray(v.latent_mean.values, float), \
        np.asarray(v.latent_variance.values, float), seconds


def scores(truth, mean, variance):
    sd = np.sqrt(variance)
    z = (truth - mean) / sd
    crps = sd * (z * (2 * st.norm.cdf(z) - 1) + 2 * st.norm.pdf(z)
                 - 1 / np.sqrt(np.pi))
    nlpd = 0.5 * np.log(2 * np.pi * variance) + 0.5 * z ** 2
    return dict(rmse=float(np.sqrt(np.mean((truth - mean) ** 2))),
                mae=float(np.mean(np.abs(truth - mean))),
                nlpd=float(np.mean(nlpd)), crps=float(np.mean(crps)),
                cov90=float(np.mean(np.abs(z) <= st.norm.ppf(0.95))))


def e3():
    say("## E3: against the exact GP of the Matern 3/2 kernel, noise 0.01")
    say("research (kgp, collapsed, r/h 16 / 32): e_mean 0.275 / 0.046, "
        "e_var 0.081 / 0.0078, dLML -2.16 / -0.053")
    say()
    say("| data set | r/h | precision | e_mean | e_var | dLML | grid |")
    say("|---|---|---|---|---|---|---|")
    noise, n, n_test = 0.01, 1000, 400
    for dataset in range(3):
        rng = np.random.default_rng(20261012 + dataset)
        x_all = rng.uniform(0.0, 4.0, (n + n_test, 2))
        k_all = matern32(x_all, x_all, 1.0)
        f = np.linalg.cholesky(k_all + 1e-10 * np.eye(n + n_test)) \
            @ rng.standard_normal(n + n_test)
        x, xs = x_all[:n], x_all[n:]
        y = f[:n] + np.sqrt(noise) * rng.standard_normal(n)
        k = matern32(x, x, 1.0) + noise * np.eye(n)
        chol = np.linalg.cholesky(k)
        one = np.linalg.solve(chol.T, np.linalg.solve(chol, np.ones(n)))
        mu = float(one @ y / one.sum())
        alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, y - mu))
        ks = matern32(xs, x, 1.0)
        mean_o = mu + ks @ alpha
        v = np.linalg.solve(chol, ks.T)
        var_o = 1.0 - np.sum(v * v, axis=0)
        lml_o = -0.5 * (y - mu) @ alpha - np.sum(np.log(np.diag(chol))) \
            - 0.5 * n * np.log(2 * np.pi)
        for ratio in (16, 24, 32):
            for dtype in (tf.float64, tf.float32):
                model = build(x, y, [1 / ratio] * 2, [1.0, 1.0], 1.0, noise,
                              dtype)
                model.parameters["mean"].set_value(mu)
                mean_g, var_g, _ = predict(model, xs)
                # the gridded likelihood profiles its mean: evaluate the
                # exact one there too, for a like-for-like difference
                gls = gridded.posterior.gaussian_marginal(
                    model.leaf.prior(dtype), model._interpolation, y, noise,
                    [1, 2], mean=mu)
                say("| %d | %d | %s | %.3g | %.3g | %.3f | %s |" % (
                    dataset, ratio, dtype.name,
                    np.max(np.abs(mean_g - mean_o) / np.sqrt(var_o)),
                    np.sqrt(np.mean((var_g - var_o) ** 2)) / np.mean(var_o),
                    gls.value - lml_o, model.leaf.grid.shape))


def walker():
    point, grid = geoml.datasets.walker()
    x = np.asarray(point.coordinates, float)
    z = np.sqrt(np.asarray(point.variables["V"].measurements.values, float))
    xg = np.asarray(grid.coordinates, float)
    zg = np.sqrt(np.asarray(grid.variables["V"].measurements.values, float))
    return x, z, xg, zg


def e9a():
    x, z, xg, zg = walker()
    say("## E9 (a): Walker Lake, 470 samples, trained by BO (100 evaluations)")
    say("research (kgp, PSO): gridded RMSE 5.137, MAE 3.812, NLPD 3.067, "
        "CRPS 2.833, cov90 0.927; exact GP 5.136 / 3.816 / 3.055 / 2.817 / "
        "0.923")
    data = geoml.data.PointData.from_array(x)
    data.add_continuous_variable("Z", z)
    geoml.set_seed(20261013)
    # the grid over the exhaustive field, which reaches past the samples
    node = gridded.GP(spacing=[3.8, 3.8], kernel=geoml.kernels.Matern32(),
                      extent=[xg.min(axis=0), xg.max(axis=0)])
    likelihood = geoml.likelihood.Gaussian(geoml.warping.Identity(1))
    model = gridded.GriddedVGP(data, {"Z": likelihood}, node,
                               options=geoml.models._ModelOptions(
                                   verbose=False))
    # the data's scale: amplitude and noise start from its variance
    node.parameters["amplitude"].set_limits(0.5, 50.0)
    node.parameters["amplitude"].set_value(np.std(z))
    likelihood.parameters["noise"].set_limits(np.full([1, 1, 1], 1e-2),
                                              np.full([1, 1, 1], 1e3))
    likelihood.parameters["noise"].set_value(
        np.full([1, 1, 1], 0.25 * np.var(z)))
    start = time.perf_counter()
    model.train(evaluations=100)
    fit = time.perf_counter() - start
    sample = set(map(tuple, np.round(x).astype(int)))
    keep = np.array([tuple(p) not in sample
                     for p in np.round(xg).astype(int)])
    mean, var, seconds = predict(model, xg[keep], n_sim=2)
    noise = float(np.asarray(likelihood.parameters["noise"].get_value())
                  .ravel()[0])
    s = scores(zg[keep], mean, var + noise)
    say("gridded (this port): ranges %s, amplitude %.3g, noise %.3g, mean "
        "%.3g, grid %s; fit %.1f s, prediction %.1f s"
        % (np.round(np.asarray(node.parameters["ranges"].get_value()), 1),
           float(node.parameters["amplitude"].get_value()), noise,
           float(model.parameters["mean"].get_value()), node.grid.shape,
           fit, seconds))
    say("RMSE %.3f, MAE %.3f, NLPD %.3f, CRPS %.3f, cov90 %.3f"
        % (s["rmse"], s["mae"], s["nlpd"], s["crps"], s["cov90"]))


def _subsets():
    x, z, xg, zg = walker()
    rng = np.random.default_rng(20261013)
    order = rng.permutation(len(xg))
    held = order[:10000]
    rest = order[10000:]
    return xg, zg, held, rest


def e9b():
    xg, zg, held, rest = _subsets()
    shared, s_meas = SHARED, S_MEAS
    say("## E9 (b): subsets of the exhaustive field, shared hyperparameters")
    say("research (kgp, held-out RMSE / CRPS / cov90 / s): 1e3 4.744 / 2.534 "
        "/ 0.909 / 1.3; 5e3 3.912 / 2.085 / 0.920 / 2.6; 2e4 3.566 / 1.889 / "
        "0.931 / 10.2; 5e4 3.379 / 1.796 / 0.936 / 25.4")
    say("shared: ranges %s, amplitude %.3g, noise %.3g, s_micro^2 %.3g, h %.4g"
        % (np.round(shared["ranges"], 2), shared["amplitude"],
           shared["noise"], shared["s_micro_sq"], shared["h"]))
    say()
    say("| N | RMSE | CRPS | NLPD | cov90 | prediction s |")
    say("|---|---|---|---|---|---|")
    rng = np.random.default_rng(7)
    noise = rng.standard_normal(len(rest)) * s_meas
    lower = xg.min(axis=0)
    upper = xg.max(axis=0)
    for n in (1000, 5000, 20000, 50000):
        rows = rest[:n]
        y = zg[rows] + noise[:n]
        geoml.set_seed(3)
        model = build(xg[rows], y, [shared["h"]] * 2, shared["ranges"],
                      shared["amplitude"], shared["noise"],
                      extent=[lower, upper])
        # the effective nugget the research's: the noise less the mean
        # residual, which the collapsed objective adds back
        residual, _ = model.leaf.prior(model.dtype).residual(
            model._interpolation)
        model.likelihoods[0].parameters["noise"].set_value(np.full(
            [1, 1, 1], shared["noise"] - float(np.mean(residual))))
        out, _ = model._marginal([1, 2])
        model.parameters["mean"].set_value(out.mean)
        mean, var, seconds = predict(model, xg[held], n_sim=2)
        s = scores(zg[held], mean, var + shared["s_micro_sq"])
        say("| %d | %.3f | %.3f | %.3f | %.3f | %.1f |" % (
            n, s["rmse"], s["crps"], s["nlpd"], s["cov90"], seconds))


def objective():
    xg, zg, held, rest = _subsets()
    shared = SHARED
    say("## The float32 gate: log marginal likelihood, float32 - float64")
    say()
    say("Each precision's estimate against the exact (dense, float64) value "
        "at the same parameters.")
    say()
    say("| N | method | exact | float64 - exact | float32 - exact | "
        "standard error 64 / 32 | s 64 / 32 / exact |")
    say("|---|---|---|---|---|---|---|")
    rng = np.random.default_rng(7)
    noise = rng.standard_normal(len(rest)) * S_MEAS
    for n in (1000, 5000, 20000):
        rows = rest[:n]
        y = zg[rows] + noise[:n]
        out = {}
        for dtype in (tf.float64, tf.float32):
            model = build(xg[rows], y, [shared["h"]] * 2, shared["ranges"],
                          shared["amplitude"], shared["noise"], dtype)
            start = time.perf_counter()
            value, _ = model._marginal([1, 2])
            out[dtype] = (value, time.perf_counter() - start)
        v64, t64 = out[tf.float64]
        v32, t32 = out[tf.float32]
        dense_max = gridded.posterior.DENSE_MAX
        gridded.posterior.DENSE_MAX = 10 ** 9
        try:
            model = build(xg[rows], y, [shared["h"]] * 2, shared["ranges"],
                          shared["amplitude"], shared["noise"], tf.float64)
            start = time.perf_counter()
            exact, _ = model._marginal([1, 2])
            t_exact = time.perf_counter() - start
        finally:
            gridded.posterior.DENSE_MAX = dense_max
        say("| %d | %s | %.3f | %.3f | %.3f | %.2f / %.2f | %.1f / %.1f / "
            "%.1f |" % (
                n, v64.log_determinant.method, exact.value,
                v64.value - exact.value, v32.value - exact.value,
                v64.log_determinant.standard_error,
                v32.log_determinant.standard_error, t64, t32, t_exact))


{"e3": e3, "e9a": e9a, "e9b": e9b, "objective": objective}[PART]()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
