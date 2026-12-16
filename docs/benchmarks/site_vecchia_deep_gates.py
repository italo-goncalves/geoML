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
"""The gates of step V4i: the global site fit (`method="vecchia"`) of a second
layer, of several variables, and of the kinked likelihoods.

Run from the repository root, on the CPU, one part at a time (each under about
forty minutes), the output of each appended to `site_vecchia_deep_gates.log`:

    python docs/benchmarks/site_vecchia_deep_gates.py g3          # Gate 3
    python docs/benchmarks/site_vecchia_deep_gates.py dense       # k = N - 1
    python docs/benchmarks/site_vecchia_deep_gates.py learn       # kernel learning
    python docs/benchmarks/site_vecchia_deep_gates.py several     # variables
    python docs/benchmarks/site_vecchia_deep_gates.py laplace     # kinked
    python docs/benchmarks/site_vecchia_deep_gates.py same save PATH [--root OLD]
    python docs/benchmarks/site_vecchia_deep_gates.py same compare OLD NEW

`smoke` after the part runs a reduced version (for checking that the script
runs, not for numbers). The thresholds below were written before any full run
and are not changed after seeing a number; a change after a full run is
recorded under "Amendments" with the number that prompted it.

Part 1 is the second layer (step V3's model: a Gaussian parent, a probit child
whose kernel is the expected kernel over the parent's law, neighbourhoods in
geographic coordinates), fitted by `train_sites(method="vecchia")` with the
objective of `docs/subset-conditioning.md` section V4i.

 g3     Gate 3 of step V3, the rule unrelaxed: the child's latent mean within
        0.05 of the `VGPNetwork`'s sd in RMS, and every variance ratio to the
        network's within [0.95, 1.05]. Cells (N, fit k / predict k):
        (60, 32/60), (100, 32/64), (100, 64/100), (300, 32/64), (300, 64/128).
        The gate holds if every cell at k = 64 passes; k = 32 cells are
        reported with their pass count and extremes, not part of the gate.
 dense  k = N - 1: at N = 24 and 40 (Gaussian and Matern-3/2 child kernels,
        two truths) the sites are a stationary point of the dense bound
        written in NumPy (the largest central-difference gradient entry,
        scaled, at most 1e-5), the model's bound equals its value to 1e-6; and
        at N = 60 (the problem of the Gate 3 cell) the child's prediction is
        the network's with RMS z at most 0.005 and the variance ratios in
        [0.995, 1.005]. (The prediction is checked against the network
        because that is the arithmetic floor of two independently written
        pieces of code: V4c measured 0.068 for the sweeps' fixed point.)
 learn  kernel learning, `train_full(method="vecchia")` on three seeds (N =
        100, k = 32, range and sill free, started at range 0.6 and sill 3, the
        truth being 1 and 1): the sites converged at the end, and the range
        and the sill (slope squared) each within [0.4, 2.5] of one.
 several  two variables in one model, `train_full(method="vecchia")`, equal
        the two models of one variable: the parameters, sites and every field
        of a prediction to 1e-8; and with a shared free parameter the
        objective is the sum, the parameter moves and the sites converge.
 laplace  the Laplace likelihood's global fit (Matern-3/2, N = 1024, scale
        0.5, seeds 11, 12 and 13, 400 places, the model predicting from its 64
        nearest data) against the dense optimum: converged within 200
        iterations at k = 64, 32 and 16 on every seed; and at k = 64 the
        latent mean within 0.005 of the dense predictive sd in RMS and the
        mean variance ratio in [0.95, 1.05] (step V4h's: 0.0027, 0.0026 and
        ratio 0.9999 at 200 iterations, converged on one seed of two). The
        dense reference is run to its own convergence (500 iterations, 1e-9).
 same   the models that do not use the changed code are bit-identical to
        commit 9498044 on saved arrays: `site_vecchia_gates.py g` (local
        sweeps, Gaussian, probit, Huber, categorical and Laplace by local
        sweeps) and this file's own (the V4h global fit of a probit, a
        categorical variable, Huber and the profile of `train_full`).

Amendments (after the full runs, in the review of this step; no verdict
changes): the `learn` rule as first written also asked that the profile bound
be not below its start and that neither parameter be on its box's border.
`training_log` holds one entry (the bound at the end), so the first was never
tested, and no border test was coded; both are dropped from the rule above
(the border was checked by hand: the ends 3.475 and 0.081 are inside the
range box 1e-6 to 10). `same` was extended with a two-layer model on the
local sweeps and a model of three variables on `train_full()`: 34 arrays.
"""
import os
import sys
import time
import warnings

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np                                    # noqa: E402

import site_vecchia_gates as G                        # noqa: E402  (--root)
import geoml                                          # noqa: E402
import geoml.models as md                             # noqa: E402
from geoml.test import test_site_deep as TD           # noqa: E402
from geoml.test import test_site_fit as TF            # noqa: E402

LOG = os.path.join(HERE, "site_vecchia_deep_gates.log")
G.LOG = LOG
say = G.say


# --------------------------------------------------------------------------- #
# Gate 3
# --------------------------------------------------------------------------- #
def gate_g3(smoke=False):
    cells = [(60, 32, 60, 99), (100, 32, 64, 98), (100, 64, 100, 98),
             (300, 32, 64, 7), (300, 64, 128, 7)]
    if smoke:
        cells = cells[:1]
    counts = {32: [0, 0], 64: [0, 0]}
    for n, k, kp, case in cells:
        side = 1.34 if n == 60 else None
        problem = TD.deep_problem("gaussian", 1.0, n, 0, case=case, n_test=60,
                                  side=side)
        t = time.time()
        reference = TD._vgp_network(problem, True)
        t_net = time.time() - t
        model = TD.deep_model(problem, n_near=k, n_near_predict=kp)
        t = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            converged = model.train_sites(max_sweeps=1000, tolerance=1e-6,
                                          method="vecchia")
        t_fit = time.time() - t
        answer = TD.predict_latent(model, problem["xt"])
        ratio = answer[1] / reference[1]
        rms = TD.rms_z(reference, answer)
        ok = rms <= 0.05 and 0.95 <= ratio.min() and ratio.max() <= 1.05
        counts[k][0] += ok
        counts[k][1] += 1
        say("(g3) N=%d fit k=%d predict k=%d: RMS z %.4f, variance ratio min "
            "%.4f mean %.4f max %.4f, sites converged %s (%d iterations), fit "
            "%.0f s, network %.0f s -> %s" % (
                n, k, kp, rms, ratio.min(), ratio.mean(), ratio.max(),
                converged, model.site_fit["iterations"][0], t_fit, t_net,
                "PASS" if ok else "MISS"))
    say("(g3) verdict: k=64 %d of %d cells pass (the gate); k=32 %d of %d" % (
        counts[64][0], counts[64][1], counts[32][0], counts[32][1]))


# --------------------------------------------------------------------------- #
# k = N - 1
# --------------------------------------------------------------------------- #
def gate_dense(smoke=False):
    cases = [("gaussian", 24, 1, 94), ("matern32", 24, 2, 94),
             ("gaussian", 40, 3, 93), ("matern32", 40, 4, 93)]
    if smoke:
        cases = cases[:1]
    worst_bound = worst_grad = 0.0
    for kname, n, truth, case in cases:
        problem = TD.deep_problem(kname, 1.0, n, truth, case=case, n_test=10,
                                  side=1.1 * np.sqrt(n / 24.0))
        model = TD.deep_model(problem, n_near=n, n_near_predict=n)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            converged = model.train_sites(max_sweeps=1000, tolerance=1e-7,
                                          method="vecchia")
        lam, eta = model.sites()
        value = TD.dense_global_bound(problem, lam, eta)
        x0 = np.concatenate([lam, eta])
        grad = np.empty_like(x0)
        for i in range(len(x0)):
            step = np.zeros_like(x0)
            step[i] = 1e-5
            up = TD.dense_global_bound(problem, *np.split(x0 + step, 2))
            down = TD.dense_global_bound(problem, *np.split(x0 - step, 2))
            grad[i] = (up - down) / 2e-5
        free = np.concatenate([lam > 1e-9, np.ones(n, bool)])
        gmax = float(np.abs(grad[free]).max()) / (1.0 + abs(value))
        diff = abs(value - model.site_fit["bound"])
        worst_bound, worst_grad = max(worst_bound, diff), max(worst_grad, gmax)
        say("(dense) %s N=%d truth %d: converged %s, bound %.8f (dense %.8f, "
            "difference %.2e), scaled gradient %.2e" % (
                kname, n, truth, converged, model.site_fit["bound"], value,
                diff, gmax))
    ok = worst_bound <= 1e-6 and worst_grad <= 1e-5
    say("(dense) bound difference %.2e (<= 1e-6), gradient %.2e (<= 1e-5) -> "
        "%s" % (worst_bound, worst_grad, "PASS" if ok else "MISS"))
    if smoke:
        return
    problem = TD.deep_problem("gaussian", 1.0, 60, 0, case=99, n_test=60,
                              side=1.34)
    reference = TD._vgp_network(problem, True)
    model = TD.deep_model(problem, n_near=60, n_near_predict=60)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.train_sites(max_sweeps=1000, tolerance=1e-7, method="vecchia")
    answer = TD.predict_latent(model, problem["xt"])
    ratio = answer[1] / reference[1]
    rms = TD.rms_z(reference, answer)
    ok = rms <= 0.005 and 0.995 <= ratio.min() and ratio.max() <= 1.005
    say("(dense) N=60 k=60 against the network: RMS z %.5f, variance ratio "
        "%.5f to %.5f -> %s" % (rms, ratio.min(), ratio.max(),
                                "PASS" if ok else "MISS"))


# --------------------------------------------------------------------------- #
# kernel learning
# --------------------------------------------------------------------------- #
def gate_learn(smoke=False):
    seeds = (1, 2, 3)
    n, iterations = 100, 8
    if smoke:
        seeds, n, iterations = (1,), 40, 2
    passed = 0
    for seed in seeds:
        problem = TD.deep_problem("matern32", 1.0, n, seed, case=97,
                                  n_test=20)
        model = TD.deep_model(problem, n_near=32, n_near_predict=48,
                              rho=0.6, free=True)
        model.likelihoods[0].parameters["slope"].set_value(np.sqrt(3.0))
        t = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.train_full(max_iter=iterations, method="vecchia")
        rho = float(model.leaves[0].parameters["ranges"].get_value().numpy()
                    .ravel()[0])
        sill = float(model.likelihoods[0].parameters["slope"].get_value()
                     .numpy().ravel()[0]) ** 2
        log = np.asarray(model.training_log, float)
        converged = model.site_fit["status"] == ["converged"]
        inside = 0.4 <= rho <= 2.5 and 0.4 <= sill <= 2.5
        ok = converged and inside
        passed += ok
        say("(learn) N=%d seed %d: range %.3f (start 0.6, truth 1), sill "
            "%.3f (start 3, truth 1), objective %.3f -> %.3f, sites "
            "converged %s, %.0f s -> %s" % (
                n, seed, rho, sill, log[0], log[-1], converged,
                time.time() - t, "PASS" if ok else "MISS"))
    say("(learn) verdict: %d of %d seeds pass" % (passed, len(seeds)))


# --------------------------------------------------------------------------- #
# several variables
# --------------------------------------------------------------------------- #
def gate_several(smoke=False):
    for name in ("test_the_global_fit_of_several_variables_is_each_variable_"
                 "alone",
                 "test_the_global_fit_of_variables_that_share_a_parameter_is_"
                 "one_objective"):
        t = time.time()
        getattr(TF, name)()
        say("(several) %s: PASS, %.1f s (the test states 1e-8 and the "
            "objective)" % (name, time.time() - t))


# --------------------------------------------------------------------------- #
# the Laplace likelihood
# --------------------------------------------------------------------------- #
def gate_laplace(smoke=False):
    seeds, n, budget = (11, 12, 13), 1024, 200
    if smoke:
        seeds, n = (11,), 256
    counts = {16: [0, 0], 32: [0, 0], 64: [0, 0]}
    for seed in seeds:
        problem = G.gp_problem("matern32", 1.0, n, seed, "laplace")
        kd = G.dense_k("matern32", problem["x"], 1.0)
        kx = G.kernel_matrix("matern32", problem["x"], 1.0, problem["xt"])
        ref = None
        for k in (64, 32, 16):
            model = G.gp_model(problem, k)
            t = time.time()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                converged = model.train_sites(budget, method="vecchia")
            t_fit = time.time() - t
            if ref is None:
                t = time.time()
                ref = G.dense_fit(kd, model._global_terms(0), 1e-9, 500)
                mean_d, var_d = G.dense_predict(kd, kx, 1.0 + 0 * kx[0], ref)
                say("(laplace) seed %d dense reference: %s in %d iterations, "
                    "%.1f s" % (seed, ref["status"], ref["n_iter"],
                                time.time() - t))
            mean, var = G.moments_at(model, problem["xt"], "V")
            rms = G.rms_z(mean[:, 0], mean_d, var_d)
            ratio = float(np.mean(var[:, 0] / var_d))
            its = model.site_fit["iterations"][0]
            ok = converged and its <= budget
            if k == 64:
                ok = ok and rms <= 0.005 and 0.95 <= ratio <= 1.05
            counts[k][0] += ok
            counts[k][1] += 1
            say("(laplace) seed %d k=%d: RMS z %.4f, variance ratio %.4f (min "
                "%.3f), converged %s in %d iterations, fit %.1f s -> %s" % (
                    seed, k, rms, ratio, float((var[:, 0] / var_d).min()),
                    converged, its, t_fit, "PASS" if ok else "MISS"))
    say("(laplace) verdict: k=64 %d of %d (the gate); k=32 %d of %d; k=16 %d "
        "of %d" % (counts[64][0], counts[64][1], counts[32][0], counts[32][1],
                   counts[16][0], counts[16][1]))


# --------------------------------------------------------------------------- #
# models that do not use the changed code
# --------------------------------------------------------------------------- #
def arrays_same(path):
    """The V4h global fit of a probit, a categorical variable and Huber, the
    profile of `train_full(method="vecchia")` of the probit, a two-layer
    model on the local sweeps, a model of three variables on `train_full()`,
    and the saved arrays of each, written to `path` (this runs on the old
    tree too)."""
    import pandas as pd
    from geoml.test import test_site_categorical as TC
    out = {}

    def points(xy):
        return geoml.data.PointData(pd.DataFrame(
            {"X": xy[:, 0], "Y": xy[:, 1]}), ["X", "Y"])

    def take(prefix, where, name):
        v = where.variables[name]
        for field in ("latent_mean", "latent_variance", "prediction",
                      "variance", "mean", "probability", "entropy"):
            a = getattr(v, field, None)
            if a is not None and hasattr(a, "values"):
                out["%s/%s" % (prefix, field)] = a.values.to_numpy()

    problem = TF.make_problem("matern32", 2.0, 300, 0)
    model = TF.probit_model(problem, n_near=32, n_near_predict=64, free=True)
    model.train_full(max_iter=3, method="vecchia")
    out["probit/lam"], out["probit/eta"] = model.sites()
    out["probit/log"] = np.array(model.training_log)
    where = points(problem["xt"][:40])
    model.predict(where, n_sim=4)
    take("probit", where, "B")

    x, y = TF._outlier_problem()
    model = TF._site_model(TF._huber(), x, y, n_near=20)
    model.train_sites(200, method="vecchia")
    out["huber/lam"], out["huber/eta"] = model.sites()
    where = points(np.random.default_rng(8).uniform(0, 3, (20, 2)))
    model.predict(where, n_sim=3)
    take("huber", where, "V")

    cat = TC.make_problem(150, 3, seed=2)
    model = TC.indicator_model(cat, n_near=32, n_near_predict=64)
    model.train_sites(200, method="vecchia")
    out["cat/lam"], out["cat/eta"] = model.sites()
    where = points(cat["xt"])
    model.predict(where, n_sim=3)
    take("cat", where, "C")

    # a two-layer model on the local sweeps, and a model of several variables
    # on the cycles (neither uses the global fit)
    problem = TD.deep_problem("matern32", 1.0, 80, 1, case=0, n_test=20)
    model = TD.deep_model(problem, n_near=16, n_near_predict=24)
    model.train_sites(max_sweeps=60)
    out["deep/lam"], out["deep/eta"] = model.sites()
    out["deep/mean"], out["deep/var"] = TD.predict_latent(
        model, problem["xt"])
    data = TF._several_data()
    model = TF._several_model(data, free=True)
    model.train_full(max_iter=3)
    out["several/log"] = np.array(model.training_log)
    for i, member in enumerate(model.models):
        if member._has_sites:
            out["several/lam%d" % i], out["several/eta%d" % i] = member.sites()
    where = points(np.random.default_rng(9).uniform(0, 3, (20, 2)))
    model.predict(where, n_sim=3)
    for name in "ABC":
        take("several" + name, where, name)
    np.savez(path, **out)
    say("(same) saved %d arrays of the tree at %s to %s" % (
        len(out), G.ROOT, path))


def compare_same(old, new):
    a, b = np.load(old), np.load(new)
    diff = [k for k in a.files if k not in b.files or not np.array_equal(
        a[k], b[k], equal_nan=True)]
    say("(same) %d arrays: %d bit-identical, %d differ %s, %d only in one" % (
        len(a.files), len(a.files) - len(diff), len(diff), diff,
        len(set(a.files) ^ set(b.files))))


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "smoke"]
    smoke = "smoke" in sys.argv[1:]
    part = args[0] if args else ""
    if part == "same" and args[1] == "save":
        arrays_same(args[2])
    elif part == "same" and args[1] == "compare":
        compare_same(args[2], args[3])
    elif part in ("g3", "dense", "learn", "several", "laplace"):
        say("=== part %s%s, %s ===" % (part, " (smoke)" if smoke else "",
                                       time.strftime("%Y-%m-%d %H:%M")))
        globals()["gate_" + part](smoke)
    else:
        raise SystemExit(__doc__)
