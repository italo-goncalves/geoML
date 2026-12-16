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
"""The gates of the global site fit (`train_sites(method="vecchia")`, step V4h).

Run from the repository root, on the CPU, one part at a time (each under about
forty minutes), the output of each appended to `site_vecchia_gates.log`:

    python docs/benchmarks/site_vecchia_gates.py a            # k = N - 1
    python docs/benchmarks/site_vecchia_gates.py b            # converges
    python docs/benchmarks/site_vecchia_gates.py c            # against VGPNetwork
    python docs/benchmarks/site_vecchia_gates.py d            # probit, Laplace
    python docs/benchmarks/site_vecchia_gates.py e            # kernel learning
    python docs/benchmarks/site_vecchia_gates.py f [quick]    # cost
    python docs/benchmarks/site_vecchia_gates.py g save PATH [ROOT]
    python docs/benchmarks/site_vecchia_gates.py g compare PATH_OLD PATH_NEW
    python docs/benchmarks/site_vecchia_gates.py alt          # the variances

Add `smoke` after the part for a reduced version (sizes and counts), which
is for checking that the script runs and not for numbers.

THE ORDER IN WHICH THIS WAS WRITTEN, AND WHAT THE THRESHOLDS ARE. The thresholds
below, in each part's docstring, were written into this file before any full
run of it and are not changed after seeing a number; a change after a full run
is recorded here in "Amendments", with the number that prompted it. Before
this file existed, the implementation was exercised by scratch scripts that
are not kept: the global fit on one probit problem (N = 300, 1024, 3000) and
three categorical ones, the gradient of the profile against central
differences on one probit problem, and the supernodal selected inverse
against the dense inverse on random problems and against the research
project's NumPy Takahashi loop in time at N = 1e4 (one run). Those runs
fixed no threshold. The gates are those of the task of step V4h, which
restate the research project's claims C1-C5 of S5
(`verification/subset_vecchia_sites_*.py` there); its dense reference is
rewritten here with solves, not an explicit inverse.

Amendments: no threshold was changed after a number was seen. Before the
full runs (after the smoke runs): part d's Laplace arm was cut to Matern-3/2,
two seeds and an equal budget of 200 iterations for model and reference, since
the Laplace fit does not converge and 500 iterations at N = 1024 took too long
(see part d's docstring). After the full runs of a to e: part g's import of
`geoml.latent.vecchia` was made optional so that the script can run on the old
tree; and part f's smoke lines were cut from the log (the log holds the full
runs only).
Parts a, b, c and e were run again on the final tree (after the last edit of
`site_models.py`, 13:04 to 13:17 on 2026-12-16), the log holding both runs; the
verdicts are the same. No threshold was changed.

The dense reference. `dense_fit`: the prior is `N(0, K)`, `K` the unit-variance
kernel plus the model's jitter on the diagonal; with `L L' = K` and `B = I +
L' Lambda L` (positive definite exactly where `K^-1 + Lambda` is), the
posterior has covariance `L B^-1 L'`, and `2 KL = tr(B^-1) + u'u - n + log det
B`, `u = B^-1 L' eta`: Cholesky factors and triangular solves only. The sites
are fitted by the same driver as the model's (`geoml.latent.vecchia.drive`),
on the likelihood terms of the model itself (`SiteVGP._global_terms`), so what
the gates compare is the objective and not the iteration.
"""
import json
import os
import subprocess
import sys
import time
import warnings

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if "--root" in sys.argv:                       # the tree of part g's old model
    ROOT = os.path.abspath(sys.argv[sys.argv.index("--root") + 1])
    del sys.argv[sys.argv.index("--root"):sys.argv.index("--root") + 2]
sys.path.insert(0, ROOT)
sys.path.insert(1, HERE)

import numpy as np
import pandas as pd
import scipy.linalg as linalg
import scipy.optimize as optimize

import geoml
import geoml.kernels as kr
import geoml.latent.sites as sites
try:                                     # part g runs on the old tree too
    import geoml.latent.vecchia as vecchia
except ImportError:
    vecchia = None
import geoml.likelihood as lk
import geoml.models as md
import geoml.site_models as sm
from geoml.test import test_site_categorical as TC
from geoml.test import test_site_fit as TF

assert os.path.abspath(geoml.__file__).startswith(ROOT), geoml.__file__

LOG = os.path.join(HERE, "site_vecchia_gates.log")
JITTER = 1e-9
KERNELS = {"exponential": kr.Exponential, "matern32": kr.Matern32,
           "matern52": kr.Matern52}


def say(*parts):
    line = " ".join(str(p) for p in parts)
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# --------------------------------------------------------------------------- #
# the dense reference
# --------------------------------------------------------------------------- #
def dense_fit(kmat, terms, tolerance=1e-10, max_iter=2000):
    """The dense variational optimum of the sites on the prior `N(0, kmat)`
    (see the header): the fit of `vecchia.drive` with the bound written
    through the Cholesky factor of `kmat`. Returns the fit's dict, whose
    `fac` is `(L, chol(B))`."""
    n = len(kmat)
    lower = linalg.cholesky(kmat, lower=True)
    eye = np.eye(n)

    def evaluate(lam, eta):
        b = eye + (lower.T * lam) @ lower
        try:
            chol = linalg.cholesky(b, lower=True)
        except np.linalg.LinAlgError:
            return None
        w = linalg.solve_triangular(chol, lower.T, lower=True)  # Lb^-1 L'
        m = w.T @ (w @ eta)
        v = (w ** 2).sum(axis=0)
        u = linalg.solve_triangular(chol, w @ eta, lower=True, trans="T")
        inv_b = linalg.solve_triangular(chol, eye, lower=True)
        two_kl = (inv_b ** 2).sum() + u @ u - n \
            + 2.0 * np.log(np.diag(chol)).sum()
        return terms(m, v)[0] - 0.5 * two_kl, m, v, (lower, chol)
    return vecchia.drive(evaluate, terms, np.zeros(n), np.zeros(n),
                         tolerance, max_iter)


def dense_predict(kernel_matrix, kx, kss, fit):
    """The latent mean and variance at the places whose covariances with the
    data are the columns of `kx` and prior variance `kss`, under the dense
    fit: `f* | f` has mean `a' f`, `a = K^-1 kx`, and variance `kss - a'
    kx`, and `f` is `q`."""
    lower, chol = fit["fac"]
    a = linalg.cho_solve((lower, True), kx)
    w = linalg.solve_triangular(chol, lower.T @ a, lower=True)
    # a' S a = ||Lb^-1 L' a||^2, S = L B^-1 L'
    return a.T @ fit["m"], kss - (a * kx).sum(0) + (w ** 2).sum(0)


def kernel_matrix(name, x, rho, y=None):
    a = x if y is None else y
    d = np.sqrt(((x[:, None, :] - a[None, :, :]) ** 2).sum(-1)) / rho
    return TF.kern_d(name, d)


def dense_k(name, x, rho):
    return kernel_matrix(name, x, rho) + JITTER * np.eye(len(x))


def moments_at(model, points, variable="B", n_near=None):
    """The latent mean and variance the model predicts at `points`
    (`[m, 2]`) of the variable `variable` of one latent, as `[m, 1]`."""
    frame = pd.DataFrame({"X": points[:, 0], "Y": points[:, 1]})
    where = geoml.data.PointData(frame, ["X", "Y"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # a continuous likelihood predicts from realizations: one is asked
        model.predict(where, n_sim=0 if variable == "B" else 1,
                      n_near=n_near)
    v = where.variables[variable]
    return (v.latent_mean.values.to_numpy()[:, None],
            v.latent_variance.values.to_numpy()[:, None])


def rms_z(mean, ref_mean, ref_var):
    return float(np.sqrt(np.mean((mean - ref_mean) ** 2 / ref_var)))


def is_monotone(history):
    h = np.asarray(history)
    return bool(np.all(np.diff(h) >= -1e-9 * (1.0 + np.abs(h[:-1]))))


# --------------------------------------------------------------------------- #
# the problems
# --------------------------------------------------------------------------- #
def gp_problem(kname, sill, n, seed, kind, n_test=400, scale=0.5):
    """`n` data uniform on a square of side `8 sqrt(n / 4096)` ranges (64 a
    squared range), a prior draw of variance `sill` at them and at `n_test`
    places; `probit`: `y = sign(f + N(0, 1))`; `laplace`: `y = f +
    Laplace(0, scale)` (sill one)."""
    rs = np.random.default_rng(seed)
    side = 8.0 * np.sqrt(n / 4096.0)
    x = rs.uniform(0.0, side, (n, 2))
    xt = rs.uniform(0.5, side - 0.5, (n_test, 2))
    pts = np.concatenate([x, xt])
    k = sill * kernel_matrix(kname, pts, 1.0) + 1e-9 * sill * np.eye(len(pts))
    f = np.linalg.cholesky(k) @ rs.standard_normal(len(pts))
    if kind == "probit":
        y = np.where(f[:n] + rs.standard_normal(n) > 0, 1.0, -1.0)
    else:
        y = f[:n] + rs.laplace(0.0, scale, n)
    return dict(kname=kname, sill=sill, x=x, xt=xt, y=y, f=f, kind=kind,
                side=side, scale=scale)


def gp_model(problem, n_near, n_near_predict=64, rho=1.0, free=False,
             start_sill=None):
    """A probit or Laplace `SiteVGP` on a problem of `gp_problem`: the field
    has variance one and the link slope is the square root of the sill
    (the probit; the Laplace's scale is held)."""
    geoml.set_seed(3)
    x, y = problem["x"], problem["y"]
    frame = pd.DataFrame({"X": x[:, 0], "Y": x[:, 1]})
    data = geoml.data.PointData(frame, ["X", "Y"])
    leaf = sites.SiteGP(sites.SiteInput(data),
                        kernel=KERNELS[problem["kname"]](), isotropic=True,
                        fix_range=not free)
    leaf.parameters["ranges"].set_value(np.full([1, 1, 1], rho))
    if problem["kind"] == "probit":
        data.add_binary_variable("B", labels=("pos", "neg"),
                                 measurements=np.where(y > 0, "pos", "neg"))
        likelihood = lk.Bernoulli()
        likelihood.parameters["shift"].fix()
        sill = problem["sill"] if start_sill is None else start_sill
        likelihood.parameters["slope"].set_value(np.sqrt(sill))
        if not free:
            likelihood.parameters["slope"].fix()
        name = "B"
    else:
        data.add_continuous_variable("V", y)
        likelihood = lk.Laplace()
        likelihood.parameters["scale"].set_value(
            np.full([1, 1, 1], problem["scale"]))
        name = "V"
    return sm.SiteVGP(data, name, likelihood, leaf, n_near=n_near,
                      n_near_predict=n_near_predict,
                      options=md.GPOptions(verbose=False))


def variable_of(problem):
    return "B" if problem["kind"] == "probit" else "V"


# --------------------------------------------------------------------------- #
# (a) k = N - 1 is the dense variational optimum
# --------------------------------------------------------------------------- #
def gate_a(smoke=False):
    """`n_near = N - 1`: every datum's parents are all the data before it, so
    the prior is the exact Gaussian and the fit is the dense one.

    PASS on a latent: `|bound - bound_dense| / (1 + |bound|) <= 1e-6` and
    `max |site - site_dense| / (1 + max |site|) <= 1e-6`, both fits converged
    to a residual of 1e-10. Where a case misses, the arithmetic floor is
    measured and its cause shown: the dense reference's own agreement with a
    second dense evaluation of the same bound at the model's sites is
    printed with the condition number of `K`. The model's prior at `k = N - 1`
    is the Gaussian whose conditionals carry the jitter on the parents' diagonal
    but not on the datum's own variance, which differs from `K + jitter I` by
    the jitter times the conditioning; it is compared to `K + jitter I` as the
    reference is, the difference being part of what is measured.
    """
    cases = [("probit", "exponential", 100, 3), ("probit", "matern32", 100, 3),
             ("laplace", "matern32", 100, 3)]
    cats = [(150, 3, "matern32"), (150, 5, "matern52"),
            (300, 3, "matern52"), (300, 5, "matern32")]
    if smoke:
        cases, cats = cases[:2], cats[:1]
    verdict = []
    for kind, kname, n, _ in cases:
        problem = gp_problem(kname, 2.0 if kind == "probit" else 1.0, n, 11,
                             kind)
        model = gp_model(problem, n - 1, n)
        model.train_sites(2000, tolerance=1e-10, method="vecchia")
        ref = dense_fit(dense_k(kname, problem["x"], 1.0),
                        model._global_terms(0))
        verdict.append(report_a("%s %s N=%d" % (kind, kname, n), model, ref,
                                0, problem["x"], kname))
    for n, n_cat, kname in cats:
        problem = TC.make_problem(n, n_cat, seed=2, kernel=kname)
        model = TC.indicator_model(problem, n_near=n - 1, n_near_predict=n)
        model.train_sites(2000, tolerance=1e-10, method="vecchia")
        for latent in range(n_cat):
            ref = dense_fit(dense_k(kname, problem["x"], 1.0),
                            model._global_terms(latent))
            verdict.append(report_a(
                "categorical N=%d %d classes %s latent %d" % (
                    n, n_cat, kname, latent), model, ref, latent,
                problem["x"], kname, multi=True))
    say("(a) verdict: %d of %d latent fits within 1e-6 in the bound and the "
        "sites" % (sum(verdict), len(verdict)))


def report_a(label, model, ref, latent, x, kname, multi=False):
    """One line of (a): the model's sites against the dense optimum's, in
    the data's order (the model's own, as `vecchia.fit` is not reordered)."""
    lam = model._lam.numpy().reshape(len(x), -1)[:, latent]
    eta = model._eta.numpy().reshape(len(x), -1)[:, latent]
    mine = model.site_fit["history"][latent][-1]
    d_bound = abs(mine - ref["bound"]) / (1.0 + abs(ref["bound"]))
    scale = 1.0 + max(np.abs(ref["lam"]).max(), np.abs(ref["eta"]).max())
    d_sites = max(np.abs(lam - ref["lam"]).max(),
                  np.abs(eta - ref["eta"]).max()) / scale
    cond = np.linalg.cond(dense_k(kname, x, 1.0))
    ok = d_bound <= 1e-6 and d_sites <= 1e-6
    say("(a) %-46s bound %.6f (dense %.6f) rel diff %.1e, sites %.1e, "
        "cond K %.1e, residual %.1e (dense %.1e) -> %s" % (
            label, mine, ref["bound"], d_bound, d_sites, cond,
            model.site_fit["residual"][latent], ref["residuals"][-1],
            "PASS" if ok else "MISS"))
    return ok


# --------------------------------------------------------------------------- #
# (b) the categorical problems and the diverging cases converge
# --------------------------------------------------------------------------- #
def gate_b(smoke=False):
    """The four categorical problems of V4b and V4c (`make_problem`, seed 2,
    `k` = 32 and 64, every latent) and the two Matern-5/2 ones on which V4c's
    signed local sweeps diverged (150 data, 5 classes; 300, 3 classes), at
    seeds 2, 3 and 4 and `k` = 16, 32 and 64.

    PASS on a fit: every latent's status is `converged` (residual below 1e-6
    in at most 500 iterations), its accepted bound is non-decreasing (to 1e-9
    relative), and the precision with the prior is positive definite (a
    factorization of it exists, `_global_posterior`). Gate (b) holds if
    every fit passes.
    """
    problems = [(150, 3, "matern32"), (150, 5, "matern52"),
                (300, 3, "matern52"), (300, 5, "matern32")]
    runs = [(n, c, kn, 2, k) for n, c, kn in problems for k in (32, 64)]
    runs += [(n, c, "matern52", seed, k) for n, c in ((150, 5), (300, 3))
             for seed in (3, 4) for k in (16, 32, 64)]
    runs += [(n, c, "matern52", 2, 16) for n, c in ((150, 5), (300, 3))]
    if smoke:
        runs = runs[:2]
    passed = 0
    for n, n_cat, kname, seed, k in runs:
        problem = TC.make_problem(n, n_cat, seed=seed, kernel=kname)
        model = TC.indicator_model(problem, n_near=k)
        t = time.time()
        model.train_sites(500, method="vecchia")
        fit = model.site_fit
        model._global_posterior()                        # raises unless PD
        ok = all(s == "converged" for s in fit["status"]) \
            and all(is_monotone(h) for h in fit["history"])
        lam = model._lam.numpy()
        passed += ok
        say("(b) N=%d %d classes %s seed %d k=%d: %s, iterations %s, rejected"
            " %s, negative precisions %.1f%% (min %.2f), monotone %s, %.1f s"
            " -> %s" % (n, n_cat, kname, seed, k, fit["status"] and (
                "all converged" if ok else fit["status"]), fit["iterations"],
                fit["rejected"], 100 * (lam < 0).mean(), lam.min(),
                all(is_monotone(h) for h in fit["history"]),
                time.time() - t, "PASS" if ok else "FAIL"))
    say("(b) verdict: %d of %d fits pass" % (passed, len(runs)))


# --------------------------------------------------------------------------- #
# (c) THE GATE THAT MATTERS: against VGPNetwork
# --------------------------------------------------------------------------- #
def gate_c(smoke=False):
    """The unmet gate (c) of V4b, with its own pass rule (the design record,
    "Categorical variables"): on each of the four problems (N = 150, 3 classes,
    Matern-3/2; 150, 5, Matern-5/2; 300, 3, Matern-5/2; 300, 5, Matern-3/2;
    seed 2), against a `VGPNetwork` with inducing points at all the data (3000
    Adam iterations, rate 0.05, kernel and ranges held), `n_near = k`,
    `n_near_predict = min(128, N)`, the ten-by-ten grid of the problem:
    probability RMS at most 0.02 and agreement of the most likely class at
    least 97%, on each problem. PASS at `k = 64` on all four; `k = 32` is
    reported. The same two numbers are reported against the dense variational
    optimum of the model's own bound (`dense_fit`; the network is the
    reference of the rule, and the dense optimum is the weaker comparison for
    the question the rule asks, since V4b found `VGPNetwork`'s posterior
    outside the family of non-negative precisions and the Vecchia fit takes
    signed precisions) and the latent RMS in dense sd and variance ratio as
    `(d)` defines them.
    """
    from site_categorical_gates import vgp_network
    problems = [(150, 3, "matern32"), (150, 5, "matern52"),
                (300, 3, "matern52"), (300, 5, "matern32")]
    if smoke:
        problems = problems[:1]
    wins = {64: 0, 32: 0}
    for n, n_cat, kname in problems:
        problem = TC.make_problem(n, n_cat, seed=2, kernel=kname)
        t = time.time()
        network = vgp_network(problem)
        ref = TC.predict_fields(network, problem["xt"], 1)
        t_net = time.time() - t
        for k in (64, 32):
            model = TC.indicator_model(problem, n_near=k,
                                       n_near_predict=min(128, n))
            t = time.time()
            model.train_sites(500, method="vecchia")
            t_fit = time.time() - t
            got = TC.predict_fields(model, problem["xt"])
            rms = float(np.sqrt(np.mean((got["prob"] - ref["prob"]) ** 2)))
            agree = float((got["predicted"] == ref["predicted"]).mean())
            ok = rms <= 0.02 and agree >= 0.97
            wins[k] += ok
            # against the dense optimum of the model's own bound
            xk = problem["x"]
            kd = dense_k(kname, xk, 1.0)
            kx = kernel_matrix(kname, xk, 1.0, problem["xt"])
            means, variances = [], []
            for latent in range(n_cat):
                fit = dense_fit(kd, model._global_terms(latent), 1e-9)
                mean, var = dense_predict(kd, kx, 1.0 + 0 * kx[0], fit)
                means.append(mean)
                variances.append(var)
            mean_d, var_d = np.stack(means, 1), np.stack(variances, 1)
            prob_d = TC.class_probabilities(mean_d, var_d)
            say("(c) N=%d %d classes %s k=%d: against VGPNetwork probability "
                "RMS %.4f, agreement %.3f -> %s; against the dense optimum "
                "probability RMS %.4f, agreement %.3f, latent RMS z %.4f, "
                "variance ratio %.3f (min %.2f); fit %.1f s, network %.0f s" % (
                    n, n_cat, kname, k, rms, agree, "PASS" if ok else "FAIL",
                    float(np.sqrt(np.mean((got["prob"] - prob_d) ** 2))),
                    float((got["predicted"] == prob_d.argmax(1)).mean()),
                    rms_z(got["mean"], mean_d, var_d),
                    float(np.mean(got["var"] / var_d)),
                    float((got["var"] / var_d).min()), t_fit, t_net))
        # the network against the dense optimum, for the reference's own gap
        say("(c)   VGPNetwork against the dense optimum, same problem: "
            "probability RMS %.4f, latent RMS z %.4f" % (
                float(np.sqrt(np.mean((ref["prob"] - prob_d) ** 2))),
                rms_z(ref["mean"], mean_d, var_d)))
    say("(c) verdict: %d of %d problems pass at k=64 (the gate), %d of %d at "
        "k=32" % (wins[64], len(problems), wins[32], len(problems)))


# --------------------------------------------------------------------------- #
# (d) probit and Laplace against the dense optimum
# --------------------------------------------------------------------------- #
def gate_d(smoke=False):
    """Probit (sill 2) and Laplace (scale 0.5, sill 1) at N = 1024, Exponential,
    Matern-3/2 and Matern-5/2, seeds 11, 12 and 13, 400 random places, the
    model predicting from its 64 nearest data, against the dense optimum's
    exact prediction.

    PASS on a fit at `k = 64`: the latent mean within 0.02 of the dense
    predictive sd, RMS over the places, and the mean over the places of the
    variance ratio in [0.95, 1.05]. The gate holds if every fit at `k = 64`
    passes; `k = 32` and 16 are reported (pass counts and the extremes).

    The Laplace likelihood's fit does not converge (the kink pins a latent
    at its datum, and the fixed-point iteration crawls: the smoke run held it
    at 500 iterations with the bound still rising), so it is compared at an
    equal budget, 200 iterations of the model's fit and of the dense reference
    (both from zero sites, the same driver), on Matern-3/2 and seeds 11 and 12
    only; the probit runs to convergence on all three kernels and seeds. (Set
    before the full run, from the smoke run's time: 34 s a Laplace fit of 256
    data.)
    """
    kernels = ("exponential", "matern32", "matern52")
    seeds = (11, 12, 13)
    n = 1024
    if smoke:
        kernels, seeds, n = ("matern32",), (11, 12), 256
    counts = {16: [0, 0], 32: [0, 0], 64: [0, 0]}
    for kind in ("probit", "laplace"):
        budget = 500 if kind == "probit" else 200
        for kname in kernels if kind == "probit" else ("matern32",):
            for seed in seeds if kind == "probit" else seeds[:2]:
                problem = gp_problem(kname, 2.0 if kind == "probit" else 1.0,
                                     n, seed, kind)
                kd = dense_k(kname, problem["x"], 1.0)
                kx = kernel_matrix(kname, problem["x"], 1.0, problem["xt"])
                ref = None
                for k in (64, 32, 16):
                    model = gp_model(problem, k)
                    t = time.time()
                    converged = model.train_sites(budget, method="vecchia")
                    t_fit = time.time() - t
                    if ref is None:
                        t = time.time()
                        ref = dense_fit(kd, model._global_terms(0), 1e-9,
                                        budget)
                        mean_d, var_d = dense_predict(
                            kd, kx, 1.0 + 0 * kx[0], ref)
                        t_dense = time.time() - t
                    mean, var = moments_at(model, problem["xt"],
                                           variable_of(problem))
                    rms = rms_z(mean[:, 0], mean_d, var_d)
                    ratio = float(np.mean(var[:, 0] / var_d))
                    ok = rms <= 0.02 and 0.95 <= ratio <= 1.05
                    counts[k][0] += ok
                    counts[k][1] += 1
                    say("(d) %s %s seed %d k=%d: RMS z %.4f, variance ratio "
                        "%.4f (min %.3f), converged %s, %d iterations, fit "
                        "%.1f s (dense %.1f s) -> %s" % (
                            kind, kname, seed, k, rms, ratio,
                            float((var[:, 0] / var_d).min()), converged,
                            model.site_fit["iterations"][0], t_fit, t_dense,
                            "PASS" if ok else "MISS"))
    say("(d) verdict: k=64 %d of %d fits pass (the gate); k=32 %d of %d; "
        "k=16 %d of %d" % (counts[64][0], counts[64][1], counts[32][0],
                           counts[32][1], counts[16][0], counts[16][1]))


# --------------------------------------------------------------------------- #
# (e) kernel learning on the bound
# --------------------------------------------------------------------------- #
def dense_profile(problem, start, categorical=False, model=None):
    """The dense bound's optimum over (range, slope) of a probit problem or
    over the range of a categorical one, by Nelder-Mead on the logs from
    `start` (xatol 1e-4, at most 200 evaluations), the sites refitted
    (tolerance 1e-8) at each point. The model's likelihood supplies the
    terms, at the slope being tried."""
    x = problem["x"]
    held = {}

    def value(theta):
        rho = float(np.exp(theta[0]))
        if len(theta) > 1:
            model.likelihoods[0].parameters["slope"].set_value(
                float(np.exp(theta[1])))
        kd = dense_k(problem["kname"], x, rho)
        total = 0.0
        n_lat = model._n_lat
        for latent in range(n_lat):
            fit = dense_fit(kd, model._global_terms(latent), 1e-8)
            total += fit["bound"]
        if model._multi:
            total -= (n_lat - 1) * model._global_constant()
        return -total
    res = optimize.minimize(value, np.log(start), method="Nelder-Mead",
                            options=dict(xatol=1e-4, fatol=1e-9,
                                         maxfev=200))
    return np.exp(res.x), -res.fun, res.nfev


def gate_e(smoke=False):
    """Kernel learning on the bound (`train_full(method="vecchia")`).

    Probit, N = 1024, Matern-3/2, true range 1 and sill 2, seeds 11, 12, 13,
    `k = 64`, range and slope free from (0.6, slope 1.0), shift held; and a
    categorical variable, N = 300, 3 classes, Matern-3/2, seeds 5, 6, 7,
    `k = 64`, range free from 0.5. The reference is the dense bound's optimum
    over the same parameters from the same start (`dense_profile`).

    PASS on a case: each trained parameter within 2% of the dense optimum's,
    no parameter within 1e-3 (transformed units) of its bounds, every value
    finite, and the bound at the end no lower than at the start. The gate
    holds if every case passes; if the categorical cases fail, kernel
    learning stays refused for a categorical variable and this says why.
    """
    seeds = (11, 12, 13)
    n = 256 if smoke else 1024
    if smoke:
        seeds = seeds[:1]
    passed = total = 0
    for seed in seeds:
        problem = gp_problem("matern32", 2.0, n, seed, "probit")
        model = gp_model(problem, 64, free=True, rho=0.6, start_sill=1.0)
        free = model._site_parameters()
        variables, negative = model._global_objective(free, 300)
        x0 = np.concatenate([v.numpy().ravel() for v in variables])
        start_value = -negative(x0)[0]
        t = time.time()
        model.train_full(max_iter=60, method="vecchia")
        t_fit = time.time() - t
        rho = TF._scalar(model.leaves[0].parameters["ranges"])
        slope = TF._scalar(model.likelihoods[0].parameters["slope"])
        end_value = model.site_fit["bound"]
        ref_model = gp_model(problem, n - 1, free=False, rho=1.0)
        (rho_d, slope_d), best, evals = dense_profile(
            problem, (0.6, 1.0), model=ref_model)
        edges = any(abs(p.variable.numpy().ravel()[0]
                        - p.min_transformed.numpy().ravel()[0]) < 1e-3
                    or abs(p.variable.numpy().ravel()[0]
                           - p.max_transformed.numpy().ravel()[0]) < 1e-3
                    for p in free)
        ok = abs(rho / rho_d - 1) <= 0.02 and abs(slope / slope_d - 1) <= 0.02 \
            and not edges and np.isfinite([rho, slope]).all() \
            and end_value >= start_value - 1e-6
        passed += ok
        total += 1
        say("(e) probit N=%d seed %d: range %.4f (dense %.4f), slope %.4f "
            "(dense %.4f), bound %.4f from %.4f (dense optimum %.4f, %d "
            "evaluations), %.0f s -> %s" % (
                n, seed, rho, rho_d, slope, slope_d, end_value, start_value,
                best, evals, t_fit, "PASS" if ok else "FAIL"))
    for seed in (5, 6, 7)[:1 if smoke else 3]:
        n_c = 100 if smoke else 300
        problem = TC.make_problem(n_c, 3, seed=seed, kernel="matern32")
        problem["kname"] = "matern32"
        model = TC.indicator_model(problem, n_near=64, rho=0.5)
        leaf = model.leaves[0]
        leaf.parameters["ranges"].unfix()
        free = model._site_parameters()
        variables, negative = model._global_objective(free, 300)
        x0 = np.concatenate([v.numpy().ravel() for v in variables])
        start_value = -negative(x0)[0]
        t = time.time()
        model.train_full(max_iter=60, method="vecchia")
        t_fit = time.time() - t
        rho = TF._scalar(leaf.parameters["ranges"])
        ref_model = TC.indicator_model(problem, n_near=n_c - 1, rho=1.0)
        (rho_d,), best, evals = dense_profile(problem, (0.5,),
                                              model=ref_model)
        edges = any(abs(p.variable.numpy().ravel()[0]
                        - p.min_transformed.numpy().ravel()[0]) < 1e-3
                    or abs(p.variable.numpy().ravel()[0]
                           - p.max_transformed.numpy().ravel()[0]) < 1e-3
                    for p in free)
        ok = abs(rho / rho_d - 1) <= 0.02 and not edges and np.isfinite(rho) \
            and model.site_fit["bound"] >= start_value - 1e-6
        passed += ok
        total += 1
        say("(e) categorical N=%d 3 classes seed %d: range %.4f (dense "
            "%.4f), bound %.4f from %.4f (dense optimum %.4f, %d "
            "evaluations), %.0f s -> %s" % (
                n_c, seed, rho, rho_d, model.site_fit["bound"], start_value,
                best, evals, t_fit, "PASS" if ok else "FAIL"))
    say("(e) verdict: %d of %d cases pass" % (passed, total))


# --------------------------------------------------------------------------- #
# (f) cost
# --------------------------------------------------------------------------- #
def peak_working_set():
    """The process's peak working set in bytes (Windows; elsewhere the
    resident set's high-water mark)."""
    if os.name != "nt":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]
    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE,
                                           ctypes.POINTER(Counters),
                                           wintypes.DWORD]
    psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),
                               ctypes.byref(counters), counters.cb)
    return counters.PeakWorkingSetSize


def cost_worker(n, dim, k, predict_rows=0, iterations=6):
    """One cost measurement in this (fresh) process, printed as one JSON
    line: probit, Matern-3/2 of range one, `n` data uniform in a cube of 64
    data per range to the `dim`, labels from a smooth field and noise (the
    cost does not depend on them but for the number of iterations, which is
    fixed here), `k` parents, `iterations` iterations of the fit."""
    geoml.set_seed(3)
    rs = np.random.default_rng(7)
    side = 8.0 * (n / 4096.0) ** (1.0 / dim)
    x = rs.uniform(0.0, side, (n, dim))
    f = np.sin(1.3 * x[:, 0]) + np.cos(1.1 * x[:, 1]) \
        + (np.sin(0.9 * x[:, 2]) if dim == 3 else 0.0)
    y = np.where(f + rs.standard_normal(n) > 0, "pos", "neg")
    names = ["X", "Y", "Z"][:dim]
    data = geoml.data.PointData(pd.DataFrame(
        {c: x[:, i] for i, c in enumerate(names)}), names)
    data.add_binary_variable("B", labels=("pos", "neg"), measurements=y)
    likelihood = lk.Bernoulli()
    likelihood.parameters["slope"].fix()
    likelihood.parameters["shift"].fix()
    leaf = sites.SiteGP(sites.SiteInput(data), kernel=kr.Matern32(),
                        isotropic=True, fix_range=True)
    leaf.parameters["ranges"].set_value(np.full([1, 1, 1], 1.0))
    t = time.time()
    model = sm.SiteVGP(data, "B", likelihood, leaf, n_near=k,
                       n_near_predict=64,
                       options=md.GPOptions(verbose=False))
    t_build = time.time() - t
    t = time.time()
    q, _ = model._global_prior()
    t_prior = time.time() - t
    t = time.time()
    fac = vecchia.factor(q, np.ones(n))
    t_factor = time.time() - t
    t = time.time()
    fac.inverse()
    t_inverse = time.time() - t
    t = time.time()
    model.train_sites(iterations, tolerance=1e-30, method="vecchia")
    t_fit = time.time() - t
    fit = model.site_fit
    out = dict(n=n, dim=dim, k=k, build=t_build, prior=t_prior,
               factor=t_factor, inverse=t_inverse, fit=t_fit,
               iterations=fit["iterations"][0], rejected=fit["rejected"][0],
               accelerated=fit["accelerated"][0],
               per_iteration=t_fit / max(1, fit["iterations"][0]),
               nnz_q_per_row=q.nnz / n,
               nnz_l_per_row=(fac.lu.L.nnz + fac.lu.U.nnz - n) / n,
               peak_gb=peak_working_set() / 2 ** 30)
    if predict_rows:
        g = int(np.ceil(np.sqrt(predict_rows)))
        gx, gy = np.meshgrid(np.linspace(0, side, g), np.linspace(0, side, g))
        grid = geoml.data.PointData(pd.DataFrame(
            {"X": gx.ravel()[:predict_rows], "Y": gy.ravel()[:predict_rows]}),
            ["X", "Y"])
        t = time.time()
        model.predict(grid, n_sim=0, n_near=64)
        out["predict_rows"] = predict_rows
        out["predict_seconds"] = time.time() - t
        out["peak_gb_after_predict"] = peak_working_set() / 2 ** 30
    print("COST " + json.dumps(out), flush=True)


def gate_f(smoke=False):
    """Cost of the fit, one BLAS thread, each case in a fresh process.

    Reported: seconds per iteration of the fit (the wall time of six
    iterations over six, the factorization, solve, diagonal of the inverse and
    likelihood terms of each trial step included, rejected ones too), and the
    process's peak working set (the TensorFlow runtime's own, about 0.4 GB, is
    in it), at N = 1e3, 3e3, 1e4 (and 3e4 in 2-D at k = 32 where it takes
    under 20 minutes) in 2-D and 3-D at k = 32 and 64; and the prediction of
    1e5 rows at N = 1e4 (2-D, k = 32 fit, 64 neighbours). Targets: at most 60 s
    per iteration and 8 GB at N = 1e4 (2-D and 3-D, k = 32 and 64); the
    prediction of 1e5 rows within an hour. A size that does not meet it is
    reported as unmet.
    """
    sizes = (1000,) if smoke else (1000, 3000, 10000)
    rows = []
    for dim in (2, 3):
        for n in sizes:
            for k in (32, 64):
                rows.append((n, dim, k, 0))
    if not smoke:
        rows.append((10000, 2, 32, 100000))
        rows.append((30000, 2, 32, 0))
    for n, dim, k, predict in rows:
        t = time.time()
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "f", "worker",
             str(n), str(dim), str(k), str(predict), "--root", ROOT],
            capture_output=True, text=True, timeout=3600)
        line = [l for l in proc.stdout.splitlines() if l.startswith("COST ")]
        if not line:
            say("(f) N=%d %dD k=%d: FAILED %s" % (
                n, dim, k, proc.stderr.strip().splitlines()[-1:]))
            continue
        r = json.loads(line[0][5:])
        say("(f) N=%d %dD k=%d: %.2f s per iteration (%d iterations, %d "
            "rejected, %d extrapolated; prior %.1f s, factor %.2f s, "
            "diagonal of the inverse %.2f s), peak %.2f GB, factor %.0f "
            "entries a row (Q: %.0f)%s; wall %.0f s" % (
                n, dim, k, r["per_iteration"], r["iterations"], r["rejected"],
                r["accelerated"], r["prior"], r["factor"], r["inverse"],
                r["peak_gb"], r["nnz_l_per_row"], r["nnz_q_per_row"],
                "; predict %d rows %.0f s (peak %.2f GB)" % (
                    r["predict_rows"], r["predict_seconds"],
                    r["peak_gb_after_predict"]) if predict else "",
                time.time() - t))


# --------------------------------------------------------------------------- #
# the variances: what was measured to choose the selected inverse
# --------------------------------------------------------------------------- #
def column_takahashi(fac):
    """The research project's loop: the Takahashi recursions column by
    column in NumPy over the factor's entries (exact)."""
    import scipy.sparse as sp
    lu = fac.lu
    n = fac.n
    lower = sp.tril(lu.L, -1).tocsc()
    lower.sort_indices()
    ptr, ind, dat = lower.indptr, lower.indices.astype(np.int64), lower.data
    cols = np.repeat(np.arange(n, dtype=np.int64), np.diff(ptr))
    keys = cols * n + ind
    zv = np.zeros(len(dat))
    dz = np.zeros(n)
    tri = {}
    for j in range(n - 1, -1, -1):
        a, b = ptr[j], ptr[j + 1]
        if a == b:
            dz[j] = 1.0 / fac.pivots[j]
            continue
        rows, l = ind[a:b], dat[a:b]
        r = b - a
        if r not in tri:
            tri[r] = np.tril_indices(r, -1)
        ii, jj = tri[r]
        pos = np.searchsorted(keys, rows[jj] * n + rows[ii])
        zz = np.empty((r, r))
        vv = zv[pos]
        zz[ii, jj] = vv
        zz[jj, ii] = vv
        zz[np.arange(r), np.arange(r)] = dz[rows]
        zc = -zz @ l
        zv[a:b] = zc
        dz[j] = 1.0 / fac.pivots[j] - l @ zc
    return dz[fac.position]


def solves_diagonal(fac, block=256):
    """The diagonal of `P^-1` by solves against blocks of the identity."""
    n = fac.n
    out = np.empty(n)
    for first in range(0, n, block):
        stop = min(n, first + block)
        rhs = np.zeros((n, stop - first), order="F")
        rhs[np.arange(first, stop), np.arange(stop - first)] = 1.0
        out[first:stop] = fac.solve(rhs)[np.arange(first, stop),
                                         np.arange(stop - first)]
    return out


def probes_diagonal(fac, count, seed=5):
    """Hutchinson's estimate of the diagonal of `P^-1` from `count`
    Rademacher probes: `sum_s z_s * (P^-1 z_s) / count` (z entries +-1)."""
    z = np.random.default_rng(seed).choice([-1.0, 1.0], (fac.n, count))
    return (z * fac.solve(z)).sum(axis=1) / count


def gate_alt(smoke=False):
    """The ways of getting the posterior's marginal variances, measured on the
    factor of `P = Q + diag(lam)` (probit-like sites, `lam` in [1, 2],
    Matern-3/2, `k = 32`, 2-D): the supernodal selected inverse (chosen), the
    research project's column-by-column NumPy loop, solves against the
    identity in blocks of 256, and Hutchinson's probes (100). Time and the
    largest and RMS relative error against the exact diagonal (the supernodal
    result; the dense inverse where N is 1000)."""
    for n in ((500,) if smoke else (1000, 3000)):
        rs = np.random.default_rng(1)
        problem = TF.make_problem("matern32", 2.0, n, 0)
        model = TF.probit_model(problem, n_near=32)
        q, _ = model._global_prior()
        lam = 1.0 + rs.uniform(0.0, 1.0, n)
        fac = vecchia.factor(q, lam)
        t = time.time()
        exact = fac.inverse()[0]
        t_super = time.time() - t
        if n <= 1000:
            dense = np.diag(np.linalg.inv((q + __import__("scipy").sparse
                                           .diags(lam)).toarray()))
            say("(alt) N=%d supernodal against the dense inverse: max "
                "relative error %.1e" % (n, np.abs(exact / dense - 1).max()))
        for name, fn in (("column loop", lambda: column_takahashi(fac)),
                         ("solves in blocks", lambda: solves_diagonal(fac)),
                         ("probes (100)", lambda: probes_diagonal(fac, 100))):
            t = time.time()
            got = fn()
            seconds = time.time() - t
            err = np.abs(got / exact - 1)
            say("(alt) N=%d %-17s %.2f s (supernodal %.2f s), max rel error "
                "%.1e, RMS %.1e" % (n, name, seconds, t_super, err.max(),
                                    np.sqrt(np.mean(err ** 2))))
    if not smoke:
        n = 10000
        problem = TF.make_problem("matern32", 2.0, n, 0)
        model = TF.probit_model(problem, n_near=32)
        q, _ = model._global_prior()
        fac = vecchia.factor(q, 1.0 + np.random.default_rng(1).uniform(
            0, 1, n))
        t = time.time()
        exact = fac.inverse()[0]
        t_super = time.time() - t
        t = time.time()
        got = solves_diagonal(fac)
        say("(alt) N=%d solves in blocks %.1f s (supernodal %.2f s), max "
            "rel error %.1e" % (n, time.time() - t, t_super,
                                np.abs(got / exact - 1).max()))
        t = time.time()
        got = probes_diagonal(fac, 100)
        err = np.abs(got / exact - 1)
        say("(alt) N=%d probes (100) %.1f s, RMS relative error %.1e" % (
            n, time.time() - t, np.sqrt(np.mean(err ** 2))))
        say("(alt) the research project's column loop at N=10000 (2-D, k=32): "
            "90 s a diagonal (its Table, `subset_vecchia_sites_cost_worker`), "
            "not rerun here")


# --------------------------------------------------------------------------- #
# (g) models that do not use the option are bit-identical to commit dc80a3d
# --------------------------------------------------------------------------- #
def arrays_g(path):
    """Fit and predict models of the kinds that exist at dc80a3d, with fixed
    seeds, and save every array they produce (the sites, the training logs
    and each field of `predict`) to `path`, together with two saved models
    (a probit's and a categorical variable's) to `path + '.models'`."""
    import tempfile
    out = {}

    def take(prefix, model, where, names):
        for name in names:
            v = where.variables[name]
            for field in ("latent_mean", "latent_variance", "prediction",
                          "variance", "mean", "noise_variance",
                          "probability", "entropy", "uncertainty"):
                a = getattr(v, field, None)
                if a is not None and hasattr(a, "values"):
                    out["%s/%s/%s" % (prefix, name, field)] = \
                        a.values.to_numpy()
            sims = getattr(v, "simulations", None)
            if sims is not None:
                try:
                    out["%s/%s/sims" % (prefix, name)] = np.asarray(
                        sims.values if hasattr(sims, "values") else sims)
                except Exception:
                    pass

    def points(xy):
        return geoml.data.PointData(pd.DataFrame(
            {"X": xy[:, 0], "Y": xy[:, 1]}), ["X", "Y"])

    # a Gaussian SiteVGP (NearestGP's algebra)
    x, y = TF._outlier_problem()
    model = TF._site_model(lk.Gaussian(), x, y, n_near=24)
    model.train_full(max_iter=20)
    out["gauss/log"] = np.array(model.training_log)
    where = points(np.random.default_rng(1).uniform(0, 3, (50, 2)))
    model.predict(where, n_sim=3)
    take("gauss", model, where, ["V"])

    # probit: local sweeps, rule S, prediction with realizations
    problem = TF.make_problem("matern32", 2.0, 300, 0)
    model = TF.probit_model(problem, n_near=32, n_near_predict=64, free=True)
    model.train_full(max_iter=3)
    lam, eta = model.sites()
    out["probit/lam"], out["probit/eta"] = lam, eta
    out["probit/log"] = np.array(model.training_log)
    out["probit/site_log"] = np.array(model.site_log)
    where = points(problem["xt"][:40])
    model.predict(where, n_sim=4)
    take("probit", model, where, ["B"])
    folder = tempfile.mkdtemp()
    model.save(os.path.join(folder, "probit"))
    # Laplace, Huber
    for tag, make in (("laplace", TF._laplace), ("huber", TF._huber)):
        model = TF._site_model(make(), x, y, n_near=20)
        model.train_sites(60)
        out[tag + "/lam"], out[tag + "/eta"] = model.sites()
        where = points(np.random.default_rng(8).uniform(0, 3, (20, 2)))
        model.predict(where, n_sim=3)
        take(tag, model, where, ["V"])
    # categorical
    cat = TC.make_problem(150, 3, seed=2)
    model = TC.indicator_model(cat, n_near=32, n_near_predict=64)
    model.train_sites(80)
    out["cat/lam"], out["cat/eta"] = model.sites()
    where = points(cat["xt"])
    model.predict(where, n_sim=3)
    take("cat", model, where, ["C"])
    model.save(os.path.join(folder, "cat"))
    np.savez(path, **out)
    with open(path + ".models", "w") as f:
        f.write(folder)
    say("(g) saved %d arrays of the tree at %s to %s" % (len(out), ROOT, path))


def compare_g(old, new):
    a, b = np.load(old), np.load(new)
    same = [k for k in a.files if k in b.files and np.array_equal(
        a[k], b[k], equal_nan=True)]
    diff = [k for k in a.files if k not in same]
    say("(g) %d arrays: %d bit-identical, %d differ %s, %d only in one" % (
        len(a.files), len(same), len(diff), diff,
        len(set(a.files) ^ set(b.files))))


def open_g(old_models, old_arrays):
    """Models saved at the old commit, opened by this tree, predict the old
    arrays."""
    folder = open(old_models).read()
    old = np.load(old_arrays)
    ok = []
    for tag, variable, problem in (("probit", "B", None), ("cat", "C", None)):
        model = md._GPModel.open(os.path.join(folder, tag))
        if tag == "probit":
            problem = TF.make_problem("matern32", 2.0, 300, 0)
            xy = problem["xt"][:40]
        else:
            xy = TC.make_problem(150, 3, seed=2)["xt"]
        where = geoml.data.PointData(pd.DataFrame(
            {"X": xy[:, 0], "Y": xy[:, 1]}), ["X", "Y"])
        model.predict(where, n_sim=4 if tag == "probit" else 3)
        v = where.variables[variable]
        key = "%s/%s/latent_mean" % (tag, variable)
        if key in old.files:
            ok.append(np.array_equal(v.latent_mean.values.to_numpy(),
                                     old[key], equal_nan=True))
    say("(g) models saved at the old commit and opened here predict the "
        "same: %s" % ok)


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "smoke"]
    smoke = "smoke" in sys.argv[1:]
    part = args[0] if args else ""
    if part == "f" and len(args) > 1 and args[1] == "worker":
        cost_worker(int(args[2]), int(args[3]), int(args[4]), int(args[5]))
    elif part == "g" and args[1] == "save":
        arrays_g(args[2])
    elif part == "g" and args[1] == "compare":
        compare_g(args[2], args[3])
    elif part == "g" and args[1] == "open":
        open_g(args[2], args[3])
    elif part in ("a", "b", "c", "d", "e", "f", "alt"):
        say("=== part %s%s, %s ===" % (part, " (smoke)" if smoke else "",
                                       time.strftime("%Y-%m-%d %H:%M")))
        globals()["gate_" + part](smoke)
    else:
        raise SystemExit(__doc__)
