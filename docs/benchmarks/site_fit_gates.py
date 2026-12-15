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
"""The heavy gates of step V2 of docs/subset-conditioning.md.

Run from the repository root, on the CPU, one part at a time:

    python docs/benchmarks/site_fit_gates.py b        # 12 probit problems
    python docs/benchmarks/site_fit_gates.py c        # rule S, N = 1024
    python docs/benchmarks/site_fit_gates.py c2048    # rule S, N = 2048
    python docs/benchmarks/site_fit_gates.py c4096    # rule S, N = 4096
    python docs/benchmarks/site_fit_gates.py d        # closed forms
    python docs/benchmarks/site_fit_gates.py e        # Student-t, k < N
    python docs/benchmarks/site_fit_gates.py time     # seconds per step

The problems, the dense references and the model builders are those of
`geoml/test/test_site_fit.py`, whose fast tests this extends to full size.
The numbers it prints are what the design record quotes.
"""
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd
import tensorflow as tf

import geoml
import geoml.likelihood as lk
import geoml.models as md
import geoml.latent.sites as sites
import geoml.site_models as sm
from geoml.test import test_site_fit as T

CPUS = os.cpu_count()


def _stamp():
    return "threads: %s logical cpus, tensorflow intra-op %s" % (
        CPUS, tf.config.threading.get_intra_op_parallelism_threads() or
        "default (all)")


def part_b():
    """Probit at fit 64 / predict 128 against the dense posterior: RMS z
    (gate 0.03) and the smallest variance ratio (gate 0.88) over the twelve
    problems of three kernels, two sills and two truths."""
    worst_z, worst_ratio = 0.0, 9.0
    for case, (kname, sill, truth) in enumerate(
            (k, s, t) for k in ("matern32", "matern52", "exponential")
            for s in (1.0, 9.0) for t in (0, 1)):
        problem = T.make_problem(kname, sill, 1024, truth, case=case)
        k = T.dense_k(kname, problem["x"], 1.0, sill)
        lam, eta, sweeps = T.dense_cvi(
            k, lambda m, v: T.probit_terms(m, v, problem["y"])[1:],
            tol=1e-9, max_sweeps=800)
        kx = sill * T.kern_d(kname, T.dist(problem["x"], problem["xt"]))
        reference = T.dense_predict(k, kx, lam, eta, sill)
        model = T.probit_model(problem)
        started = time.time()
        model.train_sites(max_sweeps=400)
        z, ratio = T.score(reference, T.predicted_latent(
            model, problem["xt"]))
        worst_z, worst_ratio = max(worst_z, z), min(worst_ratio, ratio)
        print("b %-11s sill %.0f truth %d: RMS z %.4f, min ratio %.3f "
              "(dense %d sweeps; model %d sweeps, %.1f s)" % (
                  kname, sill, truth, z, ratio, sweeps,
                  len(model.site_log), time.time() - started), flush=True)
    print("b worst RMS z %.4f (gate 0.03), worst ratio %.3f (gate 0.88)"
          % (worst_z, worst_ratio))


def _trajectories(n, problems, starts, kname="matern32", cycles=None):
    for sill, truth in problems:
        problem = T.make_problem(kname, sill, n, truth, case=4 * truth)
        started = time.time()
        optimum = T.dense_optimum(kname, problem["x"], problem["y"],
                                  np.array([1.0, 1.0]), max_iter=40)
        print("   dense optimum (range, sill) %s (%.0f s)" % (
            np.round(optimum, 4), time.time() - started), flush=True)
        for start in starts:
            model = T.probit_model(problem, rho=start, sill=start * sill,
                                   free=True)
            started = time.time()
            model.train_full(cycles)
            rho = T._scalar(model.leaves[0].parameters["ranges"])
            fitted = T._scalar(model.likelihoods[0].parameters["slope"]) ** 2
            err = (abs(rho / optimum[0] - 1), abs(fitted / optimum[1] - 1))
            print("c N=%d sill %.0f truth %d start %.1fx: range %.4f, sill "
                  "%.4f; relative error range %.3f sill %.3f %s (%.0f s)" % (
                      n, sill, truth, start, rho, fitted, err[0], err[1],
                      "PASS" if max(err) <= 0.05 else "FAIL",
                      time.time() - started), flush=True)


def part_c():
    """Rule S from 0.5x and 2x the truth at N = 1024: the eight trajectories
    (two sills, two truths, two starts), within 5% of the dense optimum."""
    _trajectories(1024, ((1.0, 0), (1.0, 1), (9.0, 0), (9.0, 1)),
                  (0.5, 2.0))


def part_c2048():
    """The new gate at the largest N whose dense optimum fits the budget:
    four trajectories, two problems."""
    _trajectories(2048, ((1.0, 0), (9.0, 1)), (0.5, 2.0))


def part_c4096():
    """The new gate at N = 4096: four trajectories, two problems, against
    the dense optimum (about 13 minutes each on this machine)."""
    _trajectories(4096, ((1.0, 0), (9.0, 1)), (0.5, 2.0))


def part_d():
    """The worst error of the closed forms against the finite differences
    of the expectation, over the grid of the fast test."""
    from geoml.test.test_site_fit import (_epsilon, _huber, _laplace,
                                          _ell_quad, _score_derivatives)
    for make in (_laplace, _huber, _epsilon):
        lik = make()
        worst = [0.0, 0.0]
        for s in (0.1, 0.4, 1.6):
            for m in np.linspace(-5, 5, 31):
                g, dv = sites._closed_form(
                    lik, tf.constant(0.0, tf.float64),
                    tf.constant([m], tf.float64),
                    tf.constant([s ** 2], tf.float64))
                ref = _score_derivatives(lik, m, s ** 2, 0.0)
                worst[0] = max(worst[0], abs(g.numpy()[0] - ref[0]))
                worst[1] = max(worst[1], abs(dv.numpy()[0] - ref[1]))
        print("d %-18s worst abs error d/dm %.2e, d/dv %.2e" % (
            type(lik).__name__, *worst), flush=True)


def part_e():
    """Student-t at N = 1024, fit 64 / predict 128, against the dense
    signed fixed point."""
    for truth in (0, 1):
        n = 1024
        # a field of side 4 ranges holds 64 data per squared range
        x, y = T._studentt_problem(n, 1.0, truth, side=4.0)
        k = T.kern_d("matern32", T.dist(x, x)) + 1e-9 * np.eye(n)
        targets = T._studentt_targets(y, 0.3, 3.0)
        lam, eta = np.full(n, 0.5), np.zeros(n)
        chol_k = np.linalg.cholesky(k)
        started = time.time()
        step = 0.3
        for sweep in range(1, 3001):
            lam_k = lam[:, None] * k
            cov = k - k @ np.linalg.solve(np.eye(n) + lam_k, lam_k)
            cov = 0.5 * (cov + cov.T)
            g, h = targets(cov @ eta, np.diag(cov))
            while True:
                new_lam = (1 - step) * lam + step * h
                try:
                    # the posterior precision stays positive definite
                    np.linalg.cholesky(
                        np.eye(n) + chol_k.T @ (new_lam[:, None] * chol_k))
                    break
                except np.linalg.LinAlgError:
                    step *= 0.5
                    assert step > 1e-4, "no damping keeps P positive"
            new_eta = (1 - step) * eta + step * (g + h * (cov @ eta))
            move = max(np.abs(new_lam - lam).max(), np.abs(new_eta - eta).max())
            lam, eta = new_lam, new_eta
            step = min(0.3, 2 * step)
            if move < 1e-9:
                break
        print("e dense: %d sweeps, %.0f s, min lam %.3f" % (
            sweep, time.time() - started, lam.min()), flush=True)
        rs = np.random.default_rng(5)
        xt = rs.uniform(0.3, 3.7, (400, 2))
        kx = T.kern_d("matern32", T.dist(x, xt))
        lam_k = lam[:, None] * k
        # posterior mean and variance at the test points, signed algebra:
        # mean = kx' K^-1 S^-1... written with K^-1 kx, which is accurate
        # enough at this conditioning
        a = np.linalg.solve(np.eye(n) + lam_k, eta)
        mean = kx.T @ (eta - lam * (k @ a))
        solved = np.linalg.solve(np.eye(n) + lam_k, lam_k)
        cov_t = k - k @ solved
        inv_kx = np.linalg.solve(k, kx)
        var = 1.0 - np.einsum("ij,ij->j", kx, inv_kx) + np.einsum(
            "ij,ij->j", inv_kx, cov_t @ inv_kx)
        reference = (mean, var)
        for n_near in (64,):
            model = T._studentt_model(x, y, n_near=min(n_near, n), rho=1.0)
            model.n_near_predict = 128 if n_near < n else n
            started = time.time()
            with __import__("warnings").catch_warnings(record=True) as w:
                __import__("warnings").simplefilter("always")
                model.train_sites(max_sweeps=2000, tolerance=1e-9)
            frame = pd.DataFrame({"X": xt[:, 0], "Y": xt[:, 1]})
            where = geoml.data.PointData(frame, ["X", "Y"])
            model.predict(where, n_sim=1)
            v = where.variables["V"]
            z, ratio = T.score(reference, (
                v.latent_mean.values.to_numpy(),
                v.latent_variance.values.to_numpy()))
            print("e N=%d truth %d n_near %d: RMS z %.4f, min ratio %.3f, "
                  "%d sweeps, min lam %.3f, clips %d, %.0f s%s" % (
                      n, truth, n_near, z, ratio, len(model.site_log),
                      model.sites()[0].min(), model.site_clips,
                      time.time() - started,
                      "" if not w else " (%d warnings)" % len(w)), flush=True)


def _timed_model(data, n_near=64):
    likelihood = lk.Bernoulli()
    leaf = sites.SiteGP(sites.SiteInput(data), isotropic=True)
    return sm.SiteVGP(data, "B", likelihood, leaf, n_near=n_near,
                      options=md.GPOptions(verbose=False))


def part_time():
    """Seconds per full sweep, per M-step (10 L-BFGS-B iterations) and per
    prediction of the 78 000 cells of the Walker grid, at N = 470 (Walker
    Lake) and N = 4096, each repeated; medians. The prediction is timed at
    the parameters the model was built with, before the M-steps move them
    (a range grown to the bound makes a tile hold more cells)."""
    print("time", _stamp(), flush=True)
    walker, _ = geoml.datasets.walker()
    frame = np.asarray(walker.coordinates)
    values = np.asarray(walker.variables["V"].measurements.values).ravel()
    labels = np.where(values > np.median(values), "pos", "neg")
    sets = [("walker 470", frame, labels)]
    rs = np.random.default_rng(1)
    x = rs.uniform(0, 1, (4096, 2)) * np.ptp(frame, axis=0) + frame.min(0)
    nearest = ((x[:, None, :] - frame[None]) ** 2).sum(-1).argmin(1)
    sets.append(("synthetic 4096", x, labels[nearest]))
    for name, x, lab in sets:
        df = pd.DataFrame(x, columns=["X", "Y"])
        data = geoml.data.PointData(df, ["X", "Y"])
        data.add_binary_variable("B", labels=("pos", "neg"),
                                 measurements=lab)
        geoml.set_seed(3)
        model = _timed_model(data)
        model.train_sites(max_sweeps=1)          # traces
        sweeps = []
        for _ in range(5):
            started = time.time()
            model.train_sites(max_sweeps=1, tolerance=-1.0)
            sweeps.append(time.time() - started)
        model.train_sites(max_sweeps=40)
        predictions = []
        for _ in range(2):
            target = geoml.datasets.walker()[1]
            started = time.time()
            model.predict(target, n_sim=0)
            predictions.append(time.time() - started)
        target = geoml.datasets.walker()[1]
        started = time.time()
        model.predict(target, n_sim=20)
        with_sims = time.time() - started
        model._m_step(1)                          # traces
        steps = []
        for _ in range(3):
            started = time.time()
            model._m_step(10)
            steps.append(time.time() - started)
        print("time %-15s sweep %.3f s (%s), M-step %.2f s (%s), predict "
              "%d cells %.1f s (%s), with 20 realizations %.1f s" % (
                  name, np.median(sweeps),
                  ", ".join("%.3f" % v for v in sweeps),
                  np.median(steps), ", ".join("%.2f" % v for v in steps),
                  target.n_data, np.median(predictions),
                  ", ".join("%.1f" % v for v in predictions), with_sims),
              flush=True)


if __name__ == "__main__":
    assert os.path.abspath(geoml.__file__).startswith(
        os.path.abspath(os.getcwd())), geoml.__file__
    for name in sys.argv[1:]:
        globals()["part_" + name]()
