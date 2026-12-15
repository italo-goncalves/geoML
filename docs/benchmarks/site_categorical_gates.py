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
"""The heavy gates of the categorical variables of docs/subset-conditioning.md.

Run from the repository root, on the CPU, one part at a time:

    python docs/benchmarks/site_categorical_gates.py c        # VGPNetwork
    python docs/benchmarks/site_categorical_gates.py d 1024 uniform
    python docs/benchmarks/site_categorical_gates.py d 4096 hole
    python docs/benchmarks/site_categorical_gates.py e        # rule S

(`d` takes N and a layout, `uniform`, `clustered` or `hole`.) The problems,
the dense reference and the model builder are those of
`geoml/test/test_site_categorical.py`, whose fast tests this extends to full
size. The numbers it prints are what the design record quotes.
"""
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import scipy.linalg as linalg

import geoml
import geoml.kernels as kr
import geoml.latent as latent
import geoml.likelihood as lk
import geoml.models as md
from geoml.test import test_site_categorical as T


def layout_problem(n, n_cat, layout, seed=2, kernel="matern32"):
    """`T.make_problem` with the data laid out `uniform`ly (its own),
    `clustered` (a cluster to every forty data, spread 0.35 ranges) or
    around a `hole` (none within 0.15 of the side from the centre)."""
    problem = T.make_problem(n, n_cat, seed=seed, kernel=kernel)
    if layout == "uniform":
        return problem
    rs = np.random.default_rng(seed + 1000)
    side = problem["side"]
    if layout == "clustered":
        centres = rs.uniform(0, side, (max(n // 40, 3), 2))
        x = np.clip(centres[rs.integers(len(centres), size=n)]
                    + rs.normal(0, 0.35, (n, 2)), 0, side)
    else:
        x = rs.uniform(0, side, (3 * n, 2))
        x = x[np.linalg.norm(x - side / 2, axis=1) > 0.15 * side][:n]
    # the categories: the fields drawn again at the new places
    g = np.linspace(0.25, side - 0.25, 20)
    xt = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    pts = np.concatenate([x, xt])
    cov = T._kernel(kernel, T._dist(pts, pts)) + 1e-9 * np.eye(len(pts))
    f = np.linalg.cholesky(cov) @ rs.standard_normal((len(pts), n_cat))
    problem.update(x=x, xt=xt, labels=np.argmax(
        f[:len(x)] + 0.3 * rs.standard_normal((len(x), n_cat)), axis=1))
    return problem


def dense_probabilities(problem, model):
    """The dense reference's class probabilities and latents at `xt`."""
    data = model.data
    y = T.indicators(problem, data)
    x = problem["x"]
    k = T._kernel(problem["kernel"], T._dist(x, x))
    lam, eta = T.dense_sites(k, y, tol=1e-6 if len(x) > 2000 else 1e-9)
    kx = T._kernel(problem["kernel"], T._dist(x, problem["xt"]))
    mean, var = T.dense_latents(k, kx, lam, eta)
    return T.class_probabilities(mean, var), mean, var


def gate_d(n, layout, n_cat=3):
    problem = layout_problem(n, n_cat, layout)
    model = T.indicator_model(problem)
    t = time.time()
    model.train_sites(max_sweeps=400, tolerance=1e-9)
    t_fit = time.time() - t
    t = time.time()
    answer = T.predict_fields(model, problem["xt"])
    t_pred = time.time() - t
    t = time.time()
    prob, mean, var = dense_probabilities(problem, model)
    rms = float(np.sqrt(np.mean((answer["prob"] - prob) ** 2)))
    print("N %d %s: probability RMS %.4f max %.4f, agreement %.3f, "
          "latent RMS z %.3f, variance ratio min %.2f; sweeps %d, fit %.1f s,"
          " predict %.1f s, dense %.0f s" % (
              len(problem["x"]), layout, rms,
              np.abs(answer["prob"] - prob).max(),
              (answer["predicted"] == prob.argmax(1)).mean(),
              np.sqrt(np.mean((answer["mean"] - mean) ** 2 / var)),
              (answer["var"] / var).min(), len(model.site_log), t_fit,
              t_pred, time.time() - t))


def vgp_network(problem, rho=1.0, iterations=3000):
    geoml.set_seed(3)
    data = T.categorical_data(problem)
    leaf = latent.BasicGP(
        latent.BasicInput(data, fix_transform=True), size=problem["n_cat"],
        kernel={"matern32": kr.Matern32,
                "matern52": kr.Matern52}[problem["kernel"]](),
        fix_range=True)
    leaf.parameters["ranges"].set_value(np.full([1, 1, 2], rho))
    network = md.VGPNetwork(
        data, "C", lk.CategoricalGaussianIndicator(problem["n_cat"]), leaf,
        options=md.GPOptions(verbose=False, jitter=1e-9))
    network.set_learning_rate(0.05)
    network.train_full(iterations)
    return network


def gate_c():
    """Against `VGPNetwork` with inducing points at the data."""
    for n, n_cat, kernel in ((150, 3, "matern32"), (150, 5, "matern52"),
                             (300, 3, "matern52"), (300, 5, "matern32")):
        problem = T.make_problem(n, n_cat, kernel=kernel)
        network = vgp_network(problem)
        model = T.indicator_model(problem, n_near=min(64, n),
                                  n_near_predict=min(128, n))
        model.train_sites(max_sweeps=400, tolerance=1e-9)
        a = T.predict_fields(network, problem["xt"], 1)
        b = T.predict_fields(model, problem["xt"])
        print("N %d, %d classes, %s: probability RMS %.4f, agreement %.3f, "
              "RMS z %s, variance ratio %s (min %.2f)" % (
                  n, n_cat, kernel,
                  np.sqrt(np.mean((a["prob"] - b["prob"]) ** 2)),
                  (a["predicted"] == b["predicted"]).mean(),
                  np.round(np.sqrt(np.mean(
                      (a["mean"] - b["mean"]) ** 2 / a["var"], 0)), 3),
                  np.round(np.mean(b["var"] / a["var"], 0), 3),
                  (b["var"] / a["var"]).min()))


def gate_e():
    """Rule S, which `train_full` does not offer for these likelihoods,
    against the dense bound's optimum in the range."""
    n, n_cat = 300, 3
    problem = T.make_problem(n, n_cat, seed=5)
    data = T.categorical_data(problem)
    y = T.indicators(problem, data)
    x = problem["x"]
    rhos = np.exp(np.linspace(np.log(0.4), np.log(1.2), 9))
    elbo = []
    for rho in rhos:
        k = T._kernel("matern32", T._dist(x, x) / rho)
        lam, eta = T.dense_sites(k, y, tol=1e-6 if len(x) > 2000 else 1e-9)
        total = 0.0
        for c in range(n_cat):
            m, s = T.dense_q(k, lam[:, c], eta[:, c])
            cf = linalg.cho_factor(k + 1e-9 * np.eye(n), lower=True)
            total -= 0.5 * (np.trace(linalg.cho_solve(cf, s))
                            + m @ linalg.cho_solve(cf, m) - n
                            + 2 * np.log(np.diag(cf[0])).sum()
                            - np.linalg.slogdet(s)[1])
            total += float(T.ell_terms(m, np.diag(s), y[:, c])[0].sum())
        elbo.append(total)
    print("dense bound over the range:", dict(zip(np.round(rhos, 3),
                                                  np.round(elbo, 3))))
    print("dense optimum near", rhos[int(np.argmax(elbo))])
    for start in (0.5, 2.0):
        model = T.indicator_model(problem, n_near=64, n_near_predict=128,
                                  rho=start)
        model.leaves[0].parameters["ranges"].unfix()
        # the refusal is `train_full`'s; the M-step is called directly
        for _ in range(12):
            model.train_sites(8)
            model._m_step(10)
        print("rule S from %.1f: range %.3f" % (start, float(
            model.leaves[0].parameters["ranges"].get_value().numpy().ravel()[0])))


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "c"
    if part == "c":
        gate_c()
    elif part == "d":
        gate_d(int(sys.argv[2]), sys.argv[3])
    elif part == "e":
        gate_e()
    else:
        raise SystemExit(__doc__)
