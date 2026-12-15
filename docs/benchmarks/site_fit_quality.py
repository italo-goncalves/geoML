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
"""Step V4c of docs/subset-conditioning.md, "The site fit": why the sites'
fixed point differs from `VGPNetwork`'s, and the candidates measured.

Run from the repository root, on the CPU, one part at a time:

    python docs/benchmarks/site_fit_quality.py claims
    python docs/benchmarks/site_fit_quality.py cat [tag ...]  # gate (c), the sign
    python docs/benchmarks/site_fit_quality.py local [tag ...]  # candidate A
    python docs/benchmarks/site_fit_quality.py deep 60        # gate 3, N = 60
    python docs/benchmarks/site_fit_quality.py deep 300       # gate 3, N = 300
    python docs/benchmarks/site_fit_quality.py range          # gate (e), dense

`tag` is one of 150_3, 150_5, 300_3, 300_5 (N and the number of classes; the
kernels are those of `site_categorical_gates.py c`). The claims it is
judged against are in `site_fit_quality_claims.txt`, written before the full
runs. The networks it compares with are slow (20 to 150 s each) and are kept
in a cache folder (`SITEFIT_CACHE`, a temporary folder if unset).

Nothing here changes the package: the candidates are written against its
private pieces (`_marginals`, `_objective`'s terms, the neighbour tables) and
the project's own NumPy references of `geoml/test/test_site_categorical.py`
and `test_site_deep.py`.
"""
import os
import pickle
import sys
import tempfile
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf
from scipy import linalg, optimize, spatial

import geoml
import geoml.latent.sites as sites
import geoml.latent.nearest as nearest
from geoml.test import test_site_categorical as TC
from geoml.test import test_site_deep as TD

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import site_categorical_gates as gates

JITTER = 1e-9
CACHE = os.environ.get("SITEFIT_CACHE",
                       os.path.join(tempfile.gettempdir(), "site_fit_cache"))
CASES = {"150_3": (150, 3, "matern32"), "150_5": (150, 5, "matern52"),
         "300_3": (300, 3, "matern52"), "300_5": (300, 5, "matern32")}


def part_claims():
    here = os.path.dirname(os.path.abspath(__file__))
    print(open(os.path.join(here, "site_fit_quality_claims.txt"),
               encoding="utf-8").read())


# --------------------------------------------------------------------------- #
# categorical variables: the sign constraint
# --------------------------------------------------------------------------- #
def elbo_one(lam, eta, k, y):
    """The bound of one latent as a function of its sites (signed), `k` the
    prior covariance `[n, n]` and `y` the indicators (-1 or 1):
    `sum ell - E_q log t + log Z`, `q` the Gaussian with precision `K^-1 +
    diag(lam)`; NaN where that is not positive definite."""
    n = k.shape[0]
    kj = k + JITTER * tf.eye(n, dtype=tf.float64)
    chol = tf.linalg.cholesky(tf.linalg.inv(kj) + tf.linalg.diag(lam))
    cov = tf.linalg.cholesky_solve(chol, tf.eye(n, dtype=tf.float64))
    m, v = tf.linalg.matvec(cov, eta), tf.linalg.diag_part(cov)
    z = (y * m - TC.TOL) / tf.sqrt(v + 1e-6)
    ell = tf.reduce_sum(tf.math.log(0.5 * tf.math.erfc(-z / np.sqrt(2.0))))
    log_z = 0.5 * tf.reduce_sum(eta * m) - 0.5 * (
        2 * tf.reduce_sum(tf.math.log(tf.linalg.diag_part(chol)))
        + tf.linalg.logdet(kj))
    return ell - (tf.reduce_sum(eta * m)
                  - 0.5 * tf.reduce_sum(lam * (m ** 2 + v))) + log_z


def newton_signed(k, y, lam, eta, max_iter=60, tol=1e-9):
    """The maximum of `elbo_one` over the signed sites of one latent, by
    Newton's method with a Levenberg term (autodiff Hessian), from the
    positive-definite `lam`, `eta`. Returns `lam, eta, bound`."""
    n = len(y)
    kt, yt = tf.constant(k), tf.constant(y)

    @tf.function
    def derivatives(x):
        with tf.GradientTape() as outer:
            outer.watch(x)
            with tf.GradientTape() as inner:
                inner.watch(x)
                value = elbo_one(x[:n], x[n:], kt, yt)
            grad = inner.gradient(value, x)
        return value, grad, outer.jacobian(grad, x)

    @tf.function
    def value_of(x):
        return elbo_one(x[:n], x[n:], kt, yt)
    x = np.concatenate([lam, eta])
    mu = 1e-3
    current = float(value_of(tf.constant(x)))
    for _ in range(max_iter):
        _, grad, hess = [a.numpy() for a in derivatives(tf.constant(x))]
        if np.abs(grad).max() < tol:
            break
        hess = 0.5 * (hess + hess.T)
        while mu < 1e12:
            a = -hess + mu * np.eye(2 * n)
            try:
                np.linalg.cholesky(a)
            except np.linalg.LinAlgError:
                mu *= 4
                continue
            step = np.linalg.solve(a, grad)
            try:
                new = float(value_of(tf.constant(x + step)))
            except Exception:
                new = np.nan
            if np.isfinite(new) and new >= current - 1e-12:
                x, current, mu = x + step, new, max(mu / 3, 1e-12)
                break
            mu *= 4
        else:
            break
    return x[:n], x[n:], current


def signed_prediction(k, kx, lam, eta):
    """Latent mean and variance `[m, L]` at the columns of `kx` `[n, m]` from
    signed dense sites."""
    kinv = np.linalg.inv(k + JITTER * np.eye(len(k)))
    mean = np.empty((kx.shape[1], lam.shape[1]))
    var = np.empty_like(mean)
    for c in range(lam.shape[1]):
        cov = np.linalg.inv(kinv + np.diag(lam[:, c]))
        a = kinv @ kx
        mean[:, c] = a.T @ (cov @ eta[:, c])
        var[:, c] = 1.0 - np.einsum("nm,nm->m", kx, a) \
            + np.einsum("nm,nm->m", a, cov @ a)
    return mean, np.maximum(var, 1e-12)


def network_reference(tag):
    """`VGPNetwork`'s fields of the gate-(c) problem, cached."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, "net_%s.npz" % tag)
    n, n_cat, kernel = CASES[tag]
    if not os.path.exists(path):
        problem = TC.make_problem(n, n_cat, kernel=kernel)
        a = TC.predict_fields(gates.vgp_network(problem), problem["xt"], 1)
        np.savez(path, **{key: a[key] for key in
                          ("mean", "var", "prob", "predicted")})
    return np.load(path)


def score(name, mean, var, net):
    prob = TC.class_probabilities(mean, var)
    print("  %-34s prob RMS %.4f  agreement %.3f  RMS z %.3f  variance ratio "
          "mean %.3f min %.3f" % (
              name, np.sqrt(np.mean((prob - net["prob"]) ** 2)),
              (prob.argmax(1) == net["predicted"]).mean(),
              np.sqrt(np.mean((mean - net["mean"]) ** 2 / net["var"])),
              np.mean(var / net["var"]), (var / net["var"]).min()),
          flush=True)
    return np.sqrt(np.mean((prob - net["prob"]) ** 2))


def part_cat(tags):
    """Gate (c), and where the gap comes from: the package's sites (the
    non-negative-precision fixed point), the dense solution of the same
    family, the dense signed solution, `VGPNetwork`; at `n_near = N`."""
    for tag in tags:
        n, n_cat, kernel = CASES[tag]
        net = network_reference(tag)
        problem = TC.make_problem(n, n_cat, kernel=kernel)
        x = problem["x"]
        k = TC._kernel(kernel, TC._dist(x, x))
        kx = TC._kernel(kernel, TC._dist(x, problem["xt"]))
        y = 2.0 * np.eye(n_cat)[problem["labels"]] - 1.0
        print("%s: N %d, %d classes, %s" % (tag, n, n_cat, kernel))
        model = TC.indicator_model(problem, n_near=min(64, n),
                                   n_near_predict=min(128, n))
        model.train_sites(max_sweeps=400, tolerance=1e-9)
        a = TC.predict_fields(model, problem["xt"])
        score("package sites, fit 64 / predict 128", a["mean"], a["var"], net)
        lam, eta = TC.dense_sites(k, y, tol=1e-9)
        mean, var = TC.dense_latents(k, kx, lam, eta)
        score("dense, precisions >= 0", mean, var, net)
        started = time.time()
        signed = [newton_signed(k, y[:, c], lam[:, c].copy(),
                                eta[:, c].copy()) for c in range(n_cat)]
        slam = np.stack([s[0] for s in signed], 1)
        seta = np.stack([s[1] for s in signed], 1)
        mean, var = signed_prediction(k, kx, slam, seta)
        score("dense, signed", mean, var, net)
        kj = k + JITTER * np.eye(n)
        kinv, logdet = np.linalg.inv(kj), np.linalg.slogdet(kj)[1]
        projected = sum(float(elbo_one(
            tf.constant(lam[:, c]), tf.constant(eta[:, c]), tf.constant(k),
            tf.constant(y[:, c]))) for c in range(n_cat))
        print("  bound: precisions >= 0 %.3f, signed %.3f (%.0f s); "
              "negative precisions %.1f%%, smallest %.2f" % (
                  projected, sum(s[2] for s in signed), time.time() - started,
                  100 * (slam < 0).mean(), slam.min()), flush=True)


# --------------------------------------------------------------------------- #
# candidate A: signed local solves with a guard (NumPy)
# --------------------------------------------------------------------------- #
def share_kept(prec_inv, lam, margin):
    """The largest share `t` of the negative precisions of a neighbourhood
    that keeps `(1 - margin) K^-1 + diag(positive + t negative)` positive
    definite."""
    neg, pos = np.minimum(lam, 0.0), np.maximum(lam, 0.0)

    def fine(t):
        try:
            np.linalg.cholesky((1 - margin) * prec_inv
                               + np.diag(pos + t * neg))
            return True
        except np.linalg.LinAlgError:
            return False
    if fine(1.0):
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(25):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if fine(mid) else (low, mid)
    return low


def local_signed_sweeps(problem, n_near, guard, margin=0.05, damping=0.1,
                        max_sweeps=300, tol=1e-5):
    """Candidate A in NumPy: from the non-negative fixed point (dense), damped
    Jacobi sweeps with the precisions signed, each local marginal from the
    `n_near` nearest sites (own first), `guard` scaling a neighbourhood's
    negative precisions (`share_kept`). Returns the sites, the number of
    sweeps, the last change, and `None` for `diverged`."""
    x = problem["x"]
    n, n_cat = len(x), problem["n_cat"]
    k = TC._kernel(problem["kernel"], TC._dist(x, x))
    y = 2.0 * np.eye(n_cat)[problem["labels"]] - 1.0
    near = spatial.cKDTree(x).query(x, k=n_near)[1]
    own = np.arange(n)[:, None]
    here = (near == own).any(1)[:, None]
    near = np.where(here, near[own, np.argsort(near != own, axis=1,
                                               kind="stable")],
                    np.concatenate([own, near[:, :-1]], 1))
    prec = np.stack([np.linalg.inv(k[np.ix_(i, i)] + JITTER * np.eye(n_near))
                     for i in near])
    lam, eta = TC.dense_sites(k, y, tol=1e-9)

    def marginals(lam_c, eta_c):
        m, v = np.full(n, np.nan), np.full(n, np.nan)
        for i in range(n):
            l = lam_c[near[i]]
            if guard:
                t = share_kept(prec[i], l, margin)
                l = np.maximum(l, 0) + t * np.minimum(l, 0)
            try:
                chol = np.linalg.cholesky(prec[i] + np.diag(l))
            except np.linalg.LinAlgError:
                continue
            col = linalg.cho_solve((chol, True), np.eye(n_near)[:, 0])
            v[i], m[i] = col[0], col @ eta_c[near[i]]
        return m, v
    for sweep in range(max_sweeps):
        new_lam, new_eta = lam.copy(), eta.copy()
        for c in range(n_cat):
            m, v = marginals(lam[:, c], eta[:, c])
            ok = np.isfinite(m)
            _, g, dv = TC.ell_terms(np.where(ok, m, 0.0),
                                    np.where(ok, np.maximum(v, 1e-12), 1.0),
                                    y[:, c])
            h = -2.0 * dv
            new_lam[ok, c] = ((1 - damping) * lam[:, c] + damping * h)[ok]
            new_eta[ok, c] = ((1 - damping) * eta[:, c]
                              + damping * (g + h * m))[ok]
        change = max(np.abs(new_lam - lam).max(), np.abs(new_eta - eta).max())
        lam, eta = new_lam, new_eta
        if not np.isfinite(change) or change > 1e6:
            return None, sweep + 1, change
        if change < tol:
            break
    return (lam, eta), sweep + 1, change


def part_local(tags):
    """Candidate A on the gate-(c) problems at fit 64 (the prediction is the
    dense one on the sites: the sites are what is tested)."""
    for tag in tags:
        n, n_cat, kernel = CASES[tag]
        net = network_reference(tag)
        problem = TC.make_problem(n, n_cat, kernel=kernel)
        x = problem["x"]
        k = TC._kernel(kernel, TC._dist(x, x))
        kx = TC._kernel(kernel, TC._dist(x, problem["xt"]))
        print("%s: N %d, %d classes, %s" % (tag, n, n_cat, kernel))
        for guard in (False, True):
            started = time.time()
            sites_, sweeps, change = local_signed_sweeps(
                problem, 64, guard)
            if sites_ is None:
                print("  signed, guard %-5s diverged after %d sweeps "
                      "(%.0f s)" % (guard, sweeps, time.time() - started),
                      flush=True)
                continue
            mean, var = signed_prediction(k, kx, *sites_)
            score("signed, guard %s, %d sweeps, %.0f s (change %.1e)" % (
                guard, sweeps, time.time() - started, change), mean, var, net)


# --------------------------------------------------------------------------- #
# the two-layer child: gate 3 and the polish of the sites (candidate B)
# --------------------------------------------------------------------------- #
def bound_terms(model):
    """A traced function `(rows, lam, eta) -> (objective, d/dlam, d/deta)` of
    the objective that is the bound when `n_near = N`: rule S's, with the
    Gaussian marginal variance (`gram_row_moments`) in the term that is the
    expected log of the site and the second-moment variance in the expected
    log-likelihood. (The package's `_objective_function` uses the second
    moment's variance in both.)"""
    @tf.function
    def terms(rows, lam, eta):
        with tf.GradientTape() as tape:
            tape.watch([lam, eta])
            floor = tf.maximum(lam, sites.SITE_FLOOR)
            z, noise = eta / floor, 1.0 / floor
            earlier = tf.gather(model._earlier, rows)
            present = earlier < model._n_data
            safe = tf.where(present, earlier, 0)
            width = int(model._earlier.shape[1])
            x_near = tf.reshape(model._transform(tf.reshape(
                tf.gather(model._x, safe), [-1, model._x.shape[1]])),
                [tf.size(rows), width, -1])
            x_rows = model._transform(tf.gather(model._x, rows))
            vecchia = tf.reduce_sum(sites.gram_log_density(
                model._deep_gram(
                    tf.concat([x_rows[:, None, :], x_near], axis=1),
                    tf.gather(model._near_parent, rows)),
                present, tf.gather(z, safe), tf.gather(noise, safe),
                tf.gather(z, rows), tf.gather(noise, rows),
                model.options.jitter))
            mean, var = model._marginals(rows, floor, eta)
            near = tf.gather(model._near_sites, rows)
            there = near < model._n_data
            keep = tf.where(there, near, 0)
            x_n = tf.reshape(model._transform(tf.reshape(
                tf.gather(model._x, keep), [-1, model._x.shape[1]])),
                [tf.size(rows), int(model._near_sites.shape[1]), -1])
            gram = model._deep_gram(
                tf.concat([x_rows[:, None, :], x_n], axis=1),
                tf.gather(model._near_parent, rows))
            _, gauss = sites.gram_row_moments(
                gram, 1, there, tf.gather(floor, keep), tf.gather(eta, keep),
                model.options.jitter)
            gauss = tf.maximum(gauss[:, 0], 1e-12)
            lam_rows = tf.gather(floor, rows)
            local = sites.expected_log_lik(
                model.likelihoods[0], tf.gather(model._y, rows), mean, var) \
                + tf.reduce_sum(
                    0.5 * tf.math.log(2.0 * np.pi / lam_rows)
                    + 0.5 * lam_rows * ((tf.gather(z, rows) - mean) ** 2
                                        + gauss))
            total = vecchia + local
        g = tape.gradient(total, [lam, eta])
        return total, g[0], g[1]
    return terms


def ascend(model, box=None, max_iter=300):
    """Candidate B: L-BFGS-B on `bound_terms` over the sites, from where the
    sweeps left them. `box`, if given, keeps each precision within that
    relative distance of its start and each natural mean within that
    distance. Returns the objective before and after, and the iterations."""
    model._refresh_neighbourhoods()
    model._refresh_site_neighbours()
    terms = bound_terms(model)
    n = model._n_data
    step = model._site_rows()
    rows = np.arange(n)

    def negative(x):
        lam, eta = tf.constant(x[:n]), tf.constant(x[n:])
        total, grad_l, grad_e = 0.0, np.zeros(n), np.zeros(n)
        for first in range(0, n, step):
            v, gl, ge = terms(tf.constant(rows[first:first + step],
                                          tf.int64), lam, eta)
            total += float(v)
            grad_l, grad_e = grad_l + gl.numpy(), grad_e + ge.numpy()
        grad = -np.concatenate([grad_l, grad_e])
        if not (np.isfinite(total) and np.isfinite(grad).all()):
            return 1e8, np.zeros(2 * n)
        return -total, grad
    start = np.concatenate([model._lam.numpy(), model._eta.numpy()])
    if box is None:
        bounds = [(1e-4, 100.0)] * n + [(-100.0, 100.0)] * n
    else:
        bounds = [(v * (1 - box), v * (1 + box)) for v in start[:n]] \
            + [(v - box, v + box) for v in start[n:]]
    result = optimize.minimize(
        negative, start, jac=True, method="L-BFGS-B", bounds=bounds,
        options=dict(maxiter=max_iter, maxfun=2 * max_iter, ftol=1e-14,
                     gtol=1e-8, maxcor=20))
    model._lam.assign(result.x[:n])
    model._eta.assign(result.x[n:])
    return -negative(start)[0], -result.fun, result.nit


def part_deep(n):
    """Gate 3 against the two-layer `VGPNetwork` and the candidates."""
    side = 1.34 if n == 60 else None
    problem = TD.deep_problem("gaussian", 1.0, n, 0, case=99, n_test=60,
                              side=side)
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, "deepnet_%d.pkl" % n)
    if not os.path.exists(path):
        pickle.dump(TD._vgp_network(problem, True), open(path, "wb"))
    reference = pickle.load(open(path, "rb"))

    def report(name, model):
        mean, var = TD.predict_latent(model, problem["xt"])
        ratio = var / reference[1]
        print("  %-44s RMS z %.4f  variance ratio mean %.3f (%.3f .. %.3f)"
              % (name, TD.rms_z(reference, (mean, var)), ratio.mean(),
                 ratio.min(), ratio.max()), flush=True)
    for near, predict in (((n, n), (24, 40)) if n == 60 else ((32, 64),)):
        print("N %d, fit %d / predict %d" % (n, near, predict))
        for box in (None, 0.1, 0.3):
            if box is not None and near == n and n == 300:
                continue
            model = TD.deep_model(problem, n_near=near, n_near_predict=predict)
            started = time.time()
            model.train_sites(max_sweeps=800, tolerance=1e-10)
            if box is None:
                report("sweeps (%d, %.0f s)" % (len(model.site_log),
                                                time.time() - started),
                       model)
            started = time.time()
            before, after, iterations = ascend(model, box)
            report("ascent of the bound, box %s (%d it, %.0f s; %.3f -> "
                   "%.3f)" % (box, iterations, time.time() - started,
                              before, after), model)
            if box is None and near == n:
                model.train_sites(max_sweeps=50, tolerance=1e-10)
                report("  ... and 50 sweeps more", model)


# --------------------------------------------------------------------------- #
# gate (e): the bound over the range with the two kinds of sites
# --------------------------------------------------------------------------- #
def part_range():
    """The dense bound of N = 300, three classes (the problem of
    `site_categorical_gates.py e`) over the range, with the sites of
    non-negative precision and with signed ones: where each peaks."""
    n, n_cat = 300, 3
    problem = TC.make_problem(n, n_cat, seed=5)
    x = problem["x"]
    y = 2.0 * np.eye(n_cat)[problem["labels"]] - 1.0
    rhos = np.exp(np.linspace(np.log(0.4), np.log(1.2), 7))
    rows = []
    for rho in rhos:
        k = TC._kernel("matern32", TC._dist(x, x) / rho)
        lam, eta = TC.dense_sites(k, y, tol=1e-8)
        kt = tf.constant(k)
        projected = sum(float(elbo_one(
            tf.constant(lam[:, c]), tf.constant(eta[:, c]), kt,
            tf.constant(y[:, c]))) for c in range(n_cat))
        signed = sum(newton_signed(k, y[:, c], lam[:, c].copy(),
                                   eta[:, c].copy(), 40, 1e-7)[2]
                     for c in range(n_cat))
        rows.append((rho, projected, signed))
        print("  range %.3f: bound, precisions >= 0 %.3f, signed %.3f"
              % rows[-1], flush=True)
    rows = np.array(rows)
    log_rho = np.log(rows[:, 0])
    for column, name in ((1, "precisions >= 0"), (2, "signed")):
        i = min(max(int(np.argmax(rows[:, column])), 1), len(rows) - 2)
        c = np.polyfit(log_rho[i - 1:i + 2], rows[i - 1:i + 2, column], 2)
        print("  optimum of the bound, %s: range %.3f" % (
            name, float(np.exp(-c[1] / (2 * c[0])))))


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "claims"
    geoml.set_seed(3)
    if part == "claims":
        part_claims()
    elif part == "cat":
        part_cat(sys.argv[2:] or list(CASES))
    elif part == "local":
        part_local(sys.argv[2:] or list(CASES))
    elif part == "deep":
        part_deep(int(sys.argv[2]))
    elif part == "range":
        part_range()
    else:
        raise SystemExit(__doc__)
