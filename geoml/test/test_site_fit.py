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
"""SiteVGP with sites: probit, Laplace, Huber, epsilon-insensitive, Student-t.

The references are the project's own NumPy: dense conditional-variational
inference on all the sites (`_dense_cvi`) and its predictions, the closed
forms against the integral by adaptive quadrature, and a single-latent
`VGPNetwork` with inducing points at the data. The problems are those of
the design record's tests V0c, V0b and V0d (`docs/subset-conditioning.md`):
`docs/benchmarks/site_fit_gates.py` runs them at full size.
"""
import inspect
import os
import tempfile
import warnings

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import integrate, linalg, optimize, special, spatial

import geoml
import geoml.kernels as kr
import geoml.latent as latent
import geoml.latent.sites as sites
import geoml.likelihood as lk
import geoml.models as md
import geoml.site_models as sm
from geoml.test.test_nearest_model import _raises

XG, WG = np.polynomial.hermite_e.hermegauss(48)
WG = WG / np.sqrt(2.0 * np.pi)
LSQ = 0.5 * np.log(2.0 * np.pi)
JIT = 1e-8


# --------------------------------------------------------------------------- #
# the references
# --------------------------------------------------------------------------- #
def kern_d(name, d):
    """The unit-sill kernel of a distance in ranges."""
    if name == "matern32":
        return (1.0 + 5.0 * d) * np.exp(-5.0 * d)
    if name == "matern52":
        return (1.0 + 6.0 * d + 12.0 * d ** 2) * np.exp(-6.0 * d)
    if name == "exponential":
        return np.exp(-3.0 * d)
    raise ValueError(name)


def dist(a, b):
    return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))


def make_problem(kname, sill, n, truth, case=0, seed_base=9100000,
                 layout="uniform", side=None):
    """The design record's probit problem: `n` data uniform on a square of
    side `8 sqrt(n / 4096)` ranges (64 data per squared range), a prior draw
    of variance `sill` at the data and at 800 test points (a block of side
    two ranges at the centre and 400 uniform ones), labels
    `sign(f + e)`, `e ~ N(0, 1)`; the true range is one."""
    rs = np.random.default_rng(seed_base + 100 * case + truth)
    small = side is not None
    side = 8.0 * np.sqrt(n / 4096.0) if side is None else side
    if layout == "uniform":
        x = rs.uniform(0.0, side, (n, 2))
    else:
        # a hole: no datum within 0.8 ranges of the centre of the square
        x = rs.uniform(0.0, side, (2 * n, 2))
        x = x[np.linalg.norm(x - side / 2, axis=1) > 0.8][:n]
    n = len(x)
    c = side / 2
    gx = np.linspace(c - 1.0, c + 1.0, 20)
    block = np.stack(np.meshgrid(gx, gx), -1).reshape(-1, 2)
    xt = rs.uniform(0.25, side - 0.25, (60, 2)) if small else np.concatenate(
        [block, rs.uniform(0.5, side - 0.5, (400, 2))])
    pts = np.concatenate([x, xt])
    k = sill * kern_d(kname, dist(pts, pts))
    k[np.diag_indices_from(k)] += 1e-9 * sill
    f = np.linalg.cholesky(k) @ rs.standard_normal(len(pts))
    y = np.where(f[:n] + rs.standard_normal(n) > 0, 1.0, -1.0)
    return dict(kname=kname, sill=sill, x=x, xt=xt, y=y, f=f, side=side)


def dense_k(kname, x, rho, s):
    k = s * kern_d(kname, dist(x, x) / rho)
    k[np.diag_indices_from(k)] += JIT * s
    return k


def probit_terms(m, v, y):
    """`ell`, `d ell / d m` and `-2 d ell / d v` of `E log Phi(y f)` by
    48-point Gauss-Hermite."""
    f = m[..., None] + np.sqrt(np.maximum(v, 0.0))[..., None] * XG
    z = y[..., None] * f
    lg = special.log_ndtr(z)
    r = np.exp(-0.5 * z ** 2 - LSQ - lg)
    return (lg * WG).sum(-1), y * (r * WG).sum(-1), (r * (z + r) * WG).sum(-1)


def dense_q(k, lam, eta):
    """Mean and covariance of `q`, `S^-1 = K^-1 + diag(lam)`, `S^-1 m = eta`."""
    w = np.sqrt(np.maximum(lam, 0.0))
    b = w[:, None] * k * w[None, :]
    b[np.diag_indices_from(b)] += 1.0
    cf = np.linalg.cholesky(b)
    wk = w[:, None] * k
    solved = linalg.cho_solve((cf, True), wk)
    s = k - wk.T @ solved
    a = eta - w * linalg.cho_solve((cf, True), w * (k @ eta))
    return k @ a, 0.5 * (s + s.T)


def dense_cvi(k, targets, tol=1e-9, max_sweeps=800, damping=0.5):
    """Damped dense conditional-variational inference on all `n` sites;
    `targets(m, v)` gives `(g, h)`."""
    n = len(k)
    lam, eta = np.zeros(n), np.zeros(n)
    move = np.inf
    for sweep in range(1, max_sweeps + 1):
        m, s = dense_q(k, lam, eta)
        g, h = targets(m, np.diag(s))
        new_lam = (1 - damping) * lam + damping * h
        new_eta = (1 - damping) * eta + damping * (g + h * m)
        move = max(np.abs(new_lam - lam).max(), np.abs(new_eta - eta).max())
        lam, eta = new_lam, new_eta
        if move < tol:
            break
    return lam, eta, sweep


def dense_elbo(k, y, lam, eta):
    """`sum ell - KL(q || p)` of the probit model at the sites."""
    n = len(y)
    m, s = dense_q(k, lam, eta)
    cf = linalg.cho_factor(k, lower=True)
    kl = 0.5 * (np.trace(linalg.cho_solve(cf, s))
                + m @ linalg.cho_solve(cf, m) - n
                + 2 * np.log(np.diag(cf[0])).sum()
                - np.linalg.slogdet(s)[1])
    return float(probit_terms(m, np.diag(s), y)[0].sum() - kl)


def dense_predict(k, kx, lam, eta, prior_variance):
    """The latent mean and variance at the columns of `kx` `[n, m]`."""
    w = np.sqrt(lam)
    b = w[:, None] * k * w[None, :]
    b[np.diag_indices_from(b)] += 1.0
    cf = linalg.cho_factor(b, lower=True)
    a = eta - w * linalg.cho_solve(cf, w * (k @ eta))
    solved = linalg.cho_solve(cf, w[:, None] * kx)
    return kx.T @ a, prior_variance - ((w[:, None] * kx) * solved).sum(0)


def dense_optimum(kname, x, y, theta0, span=3.0, max_iter=60):
    """The maximiser of the dense profile ELBO over (range, sill): L-BFGS-B
    with the exact gradient at the sites' fixed point (`q` is optimal for
    the bound, so the total derivative is the partial one)."""
    d = dist(x, x)
    n = len(x)
    cache = {"warm": None}

    def targets(m, v):
        _, g, h = probit_terms(m, v, y)
        return g, h

    def profile(lr, ls):
        rho, s = np.exp(lr), np.exp(ls)
        k = dense_k(kname, x, rho, s)
        lam, eta, _ = dense_cvi(k, targets, 1e-8)
        m, sig = dense_q(k, lam, eta)
        u = d / rho
        dk = s * {"matern32": lambda u: 25 * u ** 2 * np.exp(-5 * u),
                  "exponential": lambda u: 3 * u * np.exp(-3 * u)}[kname](u)
        cf = linalg.cho_factor(k, lower=True)
        a1 = linalg.cho_solve(cf, dk)
        a2 = linalg.cho_solve(cf, sig + np.outer(m, m))
        grad = np.array([-0.5 * (np.trace(a1) - (a1 * a2.T).sum()),
                         -0.5 * (n - np.trace(a2))])
        return dense_elbo(k, y, lam, eta), grad

    x0 = np.log(theta0)
    res = optimize.minimize(
        lambda p: tuple(-v for v in profile(*p)), x0, jac=True,
        method="L-BFGS-B", bounds=[(v - span, v + span) for v in x0],
        options=dict(maxiter=max_iter, gtol=1e-4, ftol=1e-13))
    return np.exp(res.x)


def _binary_data(x, y):
    df = pd.DataFrame({"X": x[:, 0], "Y": x[:, 1]})
    data = geoml.data.PointData(df, ["X", "Y"])
    data.add_binary_variable(
        "B", labels=("pos", "neg"),
        measurements=np.where(y > 0, "pos", "neg"))
    return data


def probit_model(problem, rho=1.0, sill=None, n_near=64, n_near_predict=128,
                 free=False, seed=3, **kwargs):
    """A `SiteVGP` with a Bernoulli (probit) likelihood on a problem: range
    `rho` (isotropic, held unless `free`), the field of variance one and the
    link slope `sqrt(sill)`, which is the problem's sill; the shift is
    held at zero."""
    geoml.set_seed(seed)
    data = _binary_data(problem["x"], problem["y"])
    likelihood = lk.Bernoulli()
    likelihood.parameters["shift"].fix()
    sill = problem["sill"] if sill is None else sill
    likelihood.parameters["slope"].set_value(np.sqrt(sill))
    if not free:
        likelihood.parameters["slope"].fix()
    leaf = sites.SiteGP(sites.SiteInput(data),
                        kernel={"matern32": kr.Matern32,
                                "matern52": kr.Matern52,
                                "exponential": kr.Exponential}[
                                    problem["kname"]](),
                        isotropic=True, fix_range=not free)
    leaf.parameters["ranges"].set_value(np.full([1, 1, 1], rho))
    return sm.SiteVGP(data, "B", likelihood, leaf, n_near=n_near,
                      n_near_predict=n_near_predict,
                      options=md.GPOptions(verbose=False), **kwargs)


def _scalar(parameter):
    return float(np.asarray(parameter.get_value()).ravel()[0])


def predicted_latent(model, points):
    """The latent mean and variance the model predicts at `points` `[m, 2]`,
    times the link's slope and its square: the units of the dense
    reference, whose field has the sill."""
    frame = pd.DataFrame({"X": points[:, 0], "Y": points[:, 1]})
    where = geoml.data.PointData(frame, ["X", "Y"])
    model.predict(where, n_sim=0)
    slope = _scalar(model.likelihoods[0].parameters["slope"])
    variable = where.variables["B"]
    return (variable.latent_mean.values.to_numpy() * slope,
            variable.latent_variance.values.to_numpy() * slope ** 2)


def score(reference, answer):
    """RMS z of the mean in reference sds, and the variance ratios."""
    mr, vr = reference
    m, v = answer
    return (float(np.sqrt(np.mean((m - mr) ** 2 / vr))),
            float((v / vr).min()))


# --------------------------------------------------------------------------- #
# (a) every datum a neighbour: dense inference
# --------------------------------------------------------------------------- #
def _small_problem(n=60, truth=0):
    return make_problem("matern32", 1.0, n, truth, case=50, side=2.5)


def test_all_the_sites_are_dense_inference():
    problem = _small_problem()
    model = probit_model(problem, rho=1.0, n_near=60, n_near_predict=60)
    model.train_sites(max_sweeps=400, tolerance=1e-11)
    lam, eta = model.sites()
    # the model's own coordinates and kernel
    x = model._transform(model._x).numpy()
    k = dense_k("matern32", x, 1.0, 1.0)
    k[np.diag_indices_from(k)] += 1e-9 - JIT   # the model's jitter

    ref_lam, ref_eta, _ = dense_cvi(
        k, lambda m, v: probit_terms(m, v, problem["y"])[1:], tol=1e-12)
    assert np.abs(lam - ref_lam).max() <= 1e-6
    assert np.abs(eta - ref_eta).max() <= 1e-6
    # the prediction is the posterior's
    xt = problem["xt"][:40]
    mean, var = predicted_latent(model, xt)
    kx = kern_d("matern32", dist(x, xt))
    ref = dense_predict(k, kx, lam, eta, 1.0)
    assert np.abs(mean - ref[0]).max() <= 1e-6
    assert np.abs(var - ref[1]).max() <= 1e-6


def test_all_the_sites_are_a_vgp_network_with_inducing_points_at_the_data():
    """The same bound, the same posterior: the dense ELBO at the fixed
    point against `VGPNetwork`'s own training, and the latent mean and
    variance it predicts."""
    problem = _small_problem(50, 1)
    site = probit_model(problem, rho=1.0, n_near=50, n_near_predict=50)
    site.train_sites(max_sweeps=400, tolerance=1e-10)
    lam, eta = site.sites()
    x = site._transform(site._x).numpy()
    k = dense_k("matern32", x, 1.0, 1.0)
    elbo = dense_elbo(k, problem["y"], lam, eta)

    geoml.set_seed(3)
    likelihood = lk.Bernoulli()
    likelihood.parameters["shift"].fix()
    likelihood.parameters["slope"].fix()
    root = latent.BasicInput(site.data, fix_transform=True)
    leaf = latent.BasicGP(root, size=1, kernel=kr.Matern32(), fix_range=True)
    leaf.parameters["ranges"].set_value(np.full([1, 1, 2], 1.0))
    network = md.VGPNetwork(site.data, "B", likelihood, leaf,
                            options=md.GPOptions(verbose=False,
                                                 jitter=1e-9))
    network.set_learning_rate(0.05)
    network.train_full(1500)
    assert abs(network.training_log[-1] - elbo) <= 0.05

    places = problem["xt"][:30]
    frame = pd.DataFrame({"X": places[:, 0], "Y": places[:, 1]})
    answers = []
    for model in (network, site):
        where = geoml.data.PointData(frame, ["X", "Y"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.predict(where, n_sim=4)
        variable = where.variables["B"]
        answers.append((variable.latent_mean.values.to_numpy(),
                        variable.latent_variance.values.to_numpy(),
                        variable.probability.values.to_numpy()))
    assert np.abs(answers[0][0] - answers[1][0]).max() <= 1e-6
    assert np.abs(answers[0][1] - answers[1][1]).max() <= 1e-6
    assert np.abs(answers[0][2] - answers[1][2]).max() <= 1e-6


def test_the_signed_factorization_is_the_positive_one_and_the_dense_one():
    rs = np.random.default_rng(1)
    b, n, m = 3, 9, 4
    x = rs.uniform(0, 2, (b, n, 2))
    rows = rs.uniform(0, 2, (b, m, 2))
    lam = rs.uniform(0.1, 3.0, (b, n))
    eta = rs.normal(size=(b, n))
    present = np.ones((b, n), dtype=bool)
    present[1, 7:] = False
    kernel = kr.Matern32()
    args = [tf.constant(a, tf.float64) for a in (x, lam, eta)]
    plain = sites.site_moments(kernel, args[0], args[1], args[2],
                               tf.constant(present), tf.constant(rows),
                               1.0, 1e-12)
    signed = sites.site_moments(kernel, args[0], args[1], args[2],
                                tf.constant(present), tf.constant(rows),
                                1.0, 1e-12, signed=True)
    for a, c in zip(plain[:2], signed[:2]):
        assert np.abs(a.numpy() - c.numpy()).max() <= 1e-9
    # the dense posterior, per tile, on the places that are there
    for t in range(b):
        keep = present[t]
        k = kern_d("matern32", dist(x[t][keep], x[t][keep]))
        kx = kern_d("matern32", dist(x[t][keep], rows[t]))
        mean, var = dense_predict(k + 1e-12 * np.eye(keep.sum()), kx,
                                  lam[t][keep], eta[t][keep], 1.0)
        assert np.abs(plain[0].numpy()[t] - mean).max() <= 1e-9
        assert np.abs(plain[1].numpy()[t] - var).max() <= 1e-9
    # the weights on the pseudo-observations are the same mean
    z = eta / lam * present
    by_weights = np.einsum("bmn,bn->bm", plain[2].numpy(), z)
    assert np.abs(by_weights - plain[0].numpy()).max() <= 1e-9
    # a negative precision that leaves the posterior defined
    lam_neg = lam.copy()
    lam_neg[0, 2] = -0.4
    mixed = sites.site_moments(
        kernel, args[0], tf.constant(lam_neg), args[2], tf.constant(present),
        tf.constant(rows), 1.0, 1e-12, signed=True)
    k0 = kern_d("matern32", dist(x[0], x[0])) + 1e-12 * np.eye(n)
    cov = np.linalg.inv(np.linalg.inv(k0) + np.diag(lam_neg[0]))
    solved = np.linalg.solve(k0, kern_d("matern32", dist(x[0], rows[0])))
    assert np.abs(mixed[0].numpy()[0] - solved.T @ cov @ eta[0]).max() <= 1e-8
    prior_variance = 1.0 - (kern_d("matern32", dist(x[0], rows[0]))
                            * solved).sum(0)
    assert np.abs(mixed[1].numpy()[0] - (prior_variance + np.diag(
        solved.T @ cov @ solved))).max() <= 1e-8
    # and a factorization that cannot be made leaves NaN, for that tile alone
    lam_bad = lam.copy()
    lam_bad[2, :3] = -50.0
    broken = sites.site_moments(
        kernel, args[0], tf.constant(lam_bad), args[2], tf.constant(present),
        tf.constant(rows), 1.0, 1e-12, signed=True)
    found = np.isnan(broken[0].numpy()).any(axis=1)
    assert found.tolist() == [False, False, True]


# --------------------------------------------------------------------------- #
# (b) the sites of a neighbourhood against the dense ones
# --------------------------------------------------------------------------- #
def test_probit_at_fit_64_and_predict_128_is_the_dense_posterior():
    """One of the design record's twelve problems (Matern-3/2, sill 1,
    truth 0; `docs/benchmarks/site_fit_gates.py` has all of them)."""
    problem = make_problem("matern32", 1.0, 1024, 0, case=0)
    k = dense_k("matern32", problem["x"], 1.0, 1.0)
    lam, eta, _ = dense_cvi(
        k, lambda m, v: probit_terms(m, v, problem["y"])[1:], tol=1e-9,
        max_sweeps=600)
    kx = 1.0 * kern_d("matern32", dist(problem["x"], problem["xt"]))
    reference = dense_predict(k, kx, lam, eta, 1.0)
    model = probit_model(problem)
    model.train_sites(max_sweeps=300)
    z, ratio = score(reference, predicted_latent(model, problem["xt"]))
    assert z <= 0.03
    assert ratio >= 0.88


def test_a_minibatch_sweep_reaches_the_full_sweep_fixed_point():
    problem = make_problem("matern32", 1.0, 1024, 0, case=0)
    full = probit_model(problem, n_near=32)
    full.train_sites(max_sweeps=600, tolerance=1e-12)
    batched = probit_model(problem, n_near=32)
    batched.train_sites(max_sweeps=600, batch_size=256, tolerance=1e-12)
    assert full.site_log[-1] < 1e-12 and batched.site_log[-1] < 1e-12
    for a, b in zip(full.sites(), batched.sites()):
        assert np.abs(a - b).max() <= 1e-8


# --------------------------------------------------------------------------- #
# (c) hyperparameters: rule S
# --------------------------------------------------------------------------- #
def test_the_objective_at_every_site_is_the_dense_identity():
    """With every site a neighbour the Vecchia term is the exact `log N(z |
    0, K + diag(1 / lam))`, and the objective is that plus the local terms
    at the dense posterior's marginals."""
    problem = _small_problem()
    model = probit_model(problem, rho=1.0, n_near=60, n_near_predict=60,
                         free=True)
    model.train_sites(max_sweeps=400, tolerance=1e-11)
    model._refresh_neighbourhoods()
    model._refresh_site_neighbours()
    variables = [p.variable for p in model._site_parameters()]
    n = len(problem["y"])
    value = float(model._objective_function(variables)(
        tf.constant(np.arange(n), tf.int64))[0])
    lam, eta = model.sites()
    x = model._transform(model._x).numpy()
    k = dense_k("matern32", x, 1.0, 1.0)
    k[np.diag_indices_from(k)] += 1e-9 - JIT   # the model's jitter
    z = eta / lam
    cov = k + np.diag(1.0 / lam)
    cf = linalg.cho_factor(cov, lower=True)
    evidence = (-0.5 * z @ linalg.cho_solve(cf, z)
                - np.log(np.diag(cf[0])).sum() - 0.5 * n * np.log(2 * np.pi))
    m, s = dense_q(k, lam, eta)
    v = np.diag(s)
    ell = probit_terms(m, v, problem["y"])[0]
    local = (ell + 0.5 * np.log(2 * np.pi / lam)
             + 0.5 * lam * ((z - m) ** 2 + v)).sum()
    assert abs(value - (evidence + local)) <= 1e-6


def test_the_gradient_of_the_objective_is_the_finite_difference_one():
    problem = make_problem("matern32", 4.0, 256, 0, case=0)
    model = probit_model(problem, rho=0.8, sill=3.0, n_near=24, free=True)
    model.train_sites(max_sweeps=20)
    model._refresh_neighbourhoods()
    model._refresh_site_neighbours()
    free = model._site_parameters()
    variables = [p.variable for p in free]
    terms = model._objective_function(variables)
    rows = tf.constant(np.arange(256), tf.int64)
    value, grads = terms(rows)
    grad = np.concatenate([g.numpy().ravel() for g in grads])
    assert len(grad) >= 2 and np.abs(grad).max() > 1e-3
    start = np.concatenate([v.numpy().ravel() for v in variables])
    step = 1e-5
    fd = np.zeros_like(start)
    for i in range(len(start)):
        values = []
        for sign in (1, -1):
            moved = start.copy()
            moved[i] += sign * step
            offset = 0
            for v in variables:
                size = int(np.prod(v.shape))
                v.assign(moved[offset:offset + size].reshape(v.shape))
                offset += size
            values.append(float(terms(rows)[0]))
        fd[i] = (values[0] - values[1]) / (2 * step)
    assert np.abs(grad - fd).max() <= 1e-6 * max(1.0, np.abs(fd).max())


def test_rule_s_reaches_the_dense_optimum_from_half_and_twice_the_truth():
    """Two of the design record's eight trajectories (Matern-3/2, sill 1,
    truth 0, N = 1024): the fitted range and sill within 5% of the maximum
    of the dense bound."""
    problem = make_problem("matern32", 1.0, 1024, 0, case=0)
    optimum = dense_optimum("matern32", problem["x"], problem["y"],
                            np.array([1.0, 1.0]))
    for start in (0.5, 2.0):
        model = probit_model(problem, rho=start, sill=start, free=True)
        model.train_full()
        rho = _scalar(model.leaves[0].parameters["ranges"])
        sill = _scalar(model.likelihoods[0].parameters["slope"]) ** 2
        assert abs(rho / optimum[0] - 1) <= 0.05, (start, rho, optimum)
        assert abs(sill / optimum[1] - 1) <= 0.05, (start, sill, optimum)


def test_a_cycle_logs_its_objective_and_the_calls_continue():
    problem = make_problem("matern32", 1.0, 256, 0, case=0)
    model = probit_model(problem, rho=0.6, n_near=24, free=True)
    model.train_full(2)
    assert len(model.training_log) == 2
    model.train_full(1)
    assert len(model.training_log) == 3


# --------------------------------------------------------------------------- #
# (d) closed forms of the kinked likelihoods
# --------------------------------------------------------------------------- #
def _laplace():
    lik = lk.Laplace()
    lik.parameters["scale"].set_value(np.full([1, 1, 1], 0.5))
    return lik


def _huber():
    lik = lk.Huber()
    lik.parameters["std"].set_value(np.full([1, 1, 1], 1.0))
    lik.parameters["threshold"].set_value(np.full([1, 1, 1], 1.5))
    return lik


def _epsilon():
    lik = lk.EpsilonInsensitive()
    lik.parameters["epsilon"].set_value(np.full([1, 1, 1], 0.4))
    lik.parameters["c_rate"].set_value(np.full([1, 1, 1], 2.5))
    return lik


def _value(lik, name):
    return _scalar(lik.parameters[name])


def _log_density(lik, f, y):
    """The likelihood's own log-density, up to its constant."""
    return lik._make_distribution(tf.constant(f[None, None, :])).log_prob(
        tf.constant([[[y]]], tf.float64)).numpy().ravel()


def _kinks(lik, y):
    if isinstance(lik, lk.Laplace):
        return [y]
    if isinstance(lik, lk.Huber):
        reach = _value(lik, "threshold") * _value(lik, "std")
        return [y - reach, y + reach]
    eps = _value(lik, "epsilon")
    return [y - eps, y + eps]


def _score_derivatives(lik, m, v, y):
    """`d ell / d m` and `d ell / d v` as integrals of the log-density
    against the normal's score: `E[log p (f - m) / v]` and
    `E[log p ((f - m)^2 / v^2 - 1 / v) / 2]`, by adaptive quadrature to
    1e-12 with breakpoints at the kinks. Independent of `_closed_form`."""
    sd = np.sqrt(v)
    lo, hi = m - 14 * sd, m + 14 * sd
    points = sorted(p for p in _kinks(lik, y) if lo < p < hi)

    def log_p(f):
        return _numpy_log_density(lik, np.asarray(f, float), y)

    def normal(f):
        return np.exp(-0.5 * (f - m) ** 2 / v) / np.sqrt(2 * np.pi * v)
    dm = integrate.quad(
        lambda f: log_p(f) * normal(f) * (f - m) / v, lo, hi,
        points=points or None, epsabs=1e-13, epsrel=1e-13, limit=400)[0]
    dv = integrate.quad(
        lambda f: log_p(f) * normal(f) * ((f - m) ** 2 / v ** 2 - 1 / v) / 2,
        lo, hi, points=points or None, epsabs=1e-13, epsrel=1e-13,
        limit=400)[0]
    return dm, dv


def _ell_quad(lik, m, v, y):
    sd = np.sqrt(v)
    lo, hi = m - 14 * sd, m + 14 * sd
    points = sorted(p for p in _kinks(lik, y) if lo < p < hi)
    return integrate.quad(
        lambda f: _numpy_log_density(lik, f, y)
        * np.exp(-0.5 * (f - m) ** 2 / v) / np.sqrt(2 * np.pi * v),
        lo, hi, points=points or None, epsabs=1e-13, epsrel=1e-13,
        limit=400)[0]


def test_the_closed_forms_are_the_derivatives_of_the_expectation():
    """`d ell / d m` and `d ell / d v` of Laplace, Huber and
    epsilon-insensitive at the V0d grid (sd 0.1 to 1.6, mean -5 to 5, the
    kinks included): against the quadrature of the score identity and
    against finite differences of the expectation itself."""
    for make in (_laplace, _huber, _epsilon):
        lik = make()
        # the density's shape is the closed form's: constant offset only
        f = np.linspace(-4, 4, 41)
        assert np.ptp(_log_density(lik, f, 0.3)
                      - _numpy_log_density(lik, f, 0.3)) <= 1e-12
        sd = np.array([0.1, 0.4, 1.6])
        mean = np.linspace(-5, 5, 31)
        grid = np.array([(m, s) for s in sd for m in mean])
        m_t = tf.constant(grid[:, 0])
        v_t = tf.constant(grid[:, 1] ** 2)
        lik.warping.refresh()
        y_warped = float(lik.warping.forward(
            tf.zeros([1, 1], tf.float64))[0].numpy().ravel()[0])
        g, dv = sites._closed_form(
            lik, tf.constant(y_warped, tf.float64), m_t, v_t)
        g, dv = g.numpy(), dv.numpy()
        for i, (m, s) in enumerate(grid):
            ref_m, ref_v = _score_derivatives(lik, m, s ** 2, y_warped)
            assert abs(g[i] - ref_m) <= 1e-7 * max(1.0, abs(ref_m)), (m, s)
            assert abs(dv[i] - ref_v) <= 1e-7 * max(1.0, abs(ref_v)), (m, s)
        # finite differences of the expectation, 4th order, on a few
        for m, s in ((0.3, 0.4), (-1.1, 0.8), (1.45, 0.2), (0.0, 1.6)):
            v = s ** 2
            hv, hm = 0.02 * v, 0.02 * s

            def stencil(fun, h):
                return (-fun(2 * h) + 8 * fun(h) - 8 * fun(-h)
                        + fun(-2 * h)) / (12 * h)
            fd_v = stencil(lambda h: _ell_quad(lik, m, v + h, y_warped), hv)
            fd_m = stencil(lambda h: _ell_quad(lik, m + h, v, y_warped), hm)
            closed = sites._closed_form(
                lik, tf.constant(y_warped, tf.float64),
                tf.constant([m], tf.float64), tf.constant([v], tf.float64))
            assert abs(closed[1].numpy()[0] - fd_v) <= 1e-6 * max(
                1.0, abs(fd_v)), (m, s, closed[1].numpy()[0], fd_v)
            assert abs(closed[0].numpy()[0] - fd_m) <= 1e-6 * max(
                1.0, abs(fd_m)), (m, s)


def _numpy_log_density(lik, f, y):
    u = np.abs(f - y)
    if isinstance(lik, lk.Laplace):
        return -u / _value(lik, "scale")
    if isinstance(lik, lk.Huber):
        std = _value(lik, "std")
        thr = _value(lik, "threshold")
        z = u / std
        return np.where(z <= thr, -0.5 * z ** 2, -thr * (z - 0.5 * thr))
    eps = _value(lik, "epsilon")
    rate = _value(lik, "c_rate")
    return np.where(u <= eps, 0.0, -rate * (u - eps))


def test_the_quadrature_derivative_in_v_is_wrong_where_the_density_has_a_kink():
    """Why `site_targets` takes the closed forms: the likelihood's own
    64-node expectation, differentiated by autodiff, is off by order one
    near the kink."""
    lik = _laplace()
    m = tf.constant(np.linspace(-0.3, 0.3, 61))
    v = tf.constant(np.full(61, 0.01))
    y = tf.zeros([61, 1], tf.float64)
    # the rows are independent, so the gradient of the sum is each row's
    with tf.GradientTape() as tape:
        tape.watch(v)
        total = lik.log_lik(m[:, None], v[:, None], y, tf.ones_like(y))
    autodiff = tape.gradient(total, v).numpy()
    closed = sites.site_targets(lik, y, m, v)[1].numpy()
    assert (np.abs(autodiff - closed) / np.abs(closed)).max() > 0.1


# --------------------------------------------------------------------------- #
# (e) Student-t: negative precisions, dense at k = N
# --------------------------------------------------------------------------- #
def _studentt_problem(n=40, sill=1.0, truth=0, scale=0.3, df=3.0, side=7.0):
    rs = np.random.default_rng(9200000 + truth)
    x = rs.uniform(0, side, (n, 2))
    k = sill * kern_d("matern32", dist(x, x)) + 1e-8 * sill * np.eye(n)
    f = np.linalg.cholesky(k) @ rs.standard_normal(n)
    y = f + scale * rs.standard_t(df, n)
    out = rs.random(n) < 0.10
    y[out] += rs.choice([-1.0, 1.0], out.sum()) * rs.uniform(2.0, 4.0,
                                                             out.sum())
    return x, y


def _studentt_model(x, y, n_near, scale=0.3, df=3.0, rho=1.0, **kwargs):
    geoml.set_seed(3)
    frame = pd.DataFrame({"X": x[:, 0], "Y": x[:, 1]})
    data = geoml.data.PointData(frame, ["X", "Y"])
    data.add_continuous_variable("V", y)
    likelihood = lk.StudentT(geoml.warping.Identity(1))
    likelihood.parameters["scale"].set_value(np.full([1, 1, 1], scale))
    likelihood.parameters["df"].set_value(np.full([1, 1, 1], df))
    leaf = sites.SiteGP(sites.SiteInput(data), kernel=kr.Matern32(),
                        isotropic=True, fix_range=True)
    leaf.parameters["ranges"].set_value(np.full([1, 1, 1], rho))
    return sm.SiteVGP(data, "V", likelihood, leaf, n_near=n_near,
                      n_near_predict=n_near,
                      options=md.GPOptions(verbose=False), **kwargs)


def _studentt_targets(y, scale, df):
    """`d ell / d m` and `-2 d ell / d v` of the Student-t: the derivatives
    of the 64-node rule the package uses (its expectation is that sum, and
    the sites are the fixed point of its derivatives), written out with the
    density's analytic slope."""
    roots, weights = np.asarray(lk._ROOTS_64), np.asarray(lk._WEIGHTS_64)

    def targets(m, v):
        f = m[:, None] + np.sqrt(2.0 * v)[:, None] * roots
        u = f - y[:, None]
        den = df * scale ** 2 + u ** 2
        d1 = -(df + 1) * u / den
        return ((d1 * weights).sum(1),
                -((d1 * roots * weights).sum(1) / np.sqrt(0.5 * v) ))
    return targets


def test_student_t_with_every_site_is_dense_inference():
    negative = []
    for sill, truth in ((1.0, 0), (1.0, 1)):
        x, y = _studentt_problem(40, sill, truth)
        # a field of the problem's sill: the variance is one, so the data
        # are scaled
        scale = np.sqrt(sill)
        model = _studentt_model(x, y / scale, n_near=40, scale=0.3 / scale)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.train_sites(max_sweeps=8000, tolerance=1e-13)
        assert not any("held at" in str(w.message) for w in caught)
        assert model.site_clips == 0
        lam, eta = model.sites()
        negative.append(lam.min())
        k = kern_d("matern32", dist(x, x)) + 1e-9 * np.eye(40)
        targets = _studentt_targets(y / scale, 0.3 / scale, 3.0)
        # dense reference with the signed algebra: the posterior covariance
        # `K - K (I + diag(lam) K)^-1 diag(lam) K`, without an inverse of K
        ref_lam, ref_eta = np.full(40, 0.5), np.zeros(40)
        for _ in range(20000):
            lam_k = ref_lam[:, None] * k
            cov = k - k @ np.linalg.solve(np.eye(40) + lam_k, lam_k)
            cov = 0.5 * (cov + cov.T)
            g, h = targets(cov @ ref_eta, np.diag(cov))
            new_lam = 0.7 * ref_lam + 0.3 * h
            new_eta = 0.7 * ref_eta + 0.3 * (g + h * (cov @ ref_eta))
            move = max(np.abs(new_lam - ref_lam).max(),
                       np.abs(new_eta - ref_eta).max())
            ref_lam, ref_eta = new_lam, new_eta
            if move < 1e-14:
                break
        assert np.abs(lam - ref_lam).max() <= 1e-6
        assert np.abs(eta - ref_eta).max() <= 1e-6
    assert min(negative) < 0, "no negative precision: the case is not tested"


def test_student_t_has_no_hyperparameter_learning():
    x, y = _studentt_problem(30)
    model = _studentt_model(x, y, n_near=10)
    _raises(NotImplementedError, lambda: model.train_full(1), "Student-t")


# --------------------------------------------------------------------------- #
# the other likelihoods, and the state
# --------------------------------------------------------------------------- #
def _outlier_problem(n=80, seed=4):
    rs = np.random.default_rng(seed)
    x = rs.uniform(0, 3, (n, 2))
    y = np.sin(2 * x[:, 0]) + np.cos(1.5 * x[:, 1]) + 0.1 * rs.normal(size=n)
    y[rs.random(n) < 0.1] += 3.0
    return x, y


def _site_model(likelihood, x, y, n_near=20, rho=0.8, **kwargs):
    geoml.set_seed(3)
    frame = pd.DataFrame({"X": x[:, 0], "Y": x[:, 1]})
    data = geoml.data.PointData(frame, ["X", "Y"])
    data.add_continuous_variable("V", y)
    leaf = sites.SiteGP(sites.SiteInput(data), kernel=kr.Matern32(),
                        isotropic=True, fix_range=True)
    leaf.parameters["ranges"].set_value(np.full([1, 1, 1], rho))
    return sm.SiteVGP(data, "V", likelihood, leaf, n_near=n_near,
                      n_near_predict=n_near,
                      options=md.GPOptions(verbose=False), **kwargs)


def test_every_likelihood_with_sites_fits_and_predicts():
    x, y = _outlier_problem()
    places = np.random.default_rng(8).uniform(0, 3, (30, 2))
    frame = pd.DataFrame({"X": places[:, 0], "Y": places[:, 1]})
    for make in (_laplace, _huber, _epsilon, lambda: lk.StudentT()):
        likelihood = make()
        model = _site_model(likelihood, x, y, n_near=80)
        model.train_sites(max_sweeps=600)
        assert model.site_log[-1] < 1e-6, type(likelihood).__name__
        lam, eta = model.sites()
        assert np.isfinite(lam).all() and np.isfinite(eta).all()
        if not isinstance(likelihood, lk.StudentT):
            assert lam.min() >= sites.SITE_FLOOR
        where = geoml.data.PointData(frame, ["X", "Y"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.predict(where, n_sim=5)
        variable = where.variables["V"]
        assert np.isfinite(variable.latent_mean.values.to_numpy()).all()
        assert (variable.latent_variance.values.to_numpy() > 0).all()
        assert np.isfinite(variable.prediction.values.to_numpy()).all()
    # a continuous likelihood predicts from the realizations
    _raises(ValueError, lambda: model.predict(
        geoml.data.PointData(frame, ["X", "Y"]), n_sim=0), "n_sim")


def test_the_laplace_posterior_is_robust_to_an_outlier():
    """Data 3 above a smooth field: the posterior mean at them is pulled
    far less under a Laplace likelihood than under a Gaussian one of the
    same variance."""
    rs = np.random.default_rng(4)
    x = rs.uniform(0, 3, (150, 2))
    field = np.sin(1.5 * x[:, 0]) + np.cos(1.2 * x[:, 1])
    y = field + 0.1 * rs.normal(size=150)
    outlier = np.flatnonzero(rs.random(150) < 0.1)
    y[outlier] += 3.0
    frame = pd.DataFrame({"X": x[outlier, 0], "Y": x[outlier, 1]})
    pull = {}
    for name in ("laplace", "gaussian"):
        if name == "laplace":
            likelihood = lk.Laplace(geoml.warping.Identity(1))
            likelihood.parameters["scale"].set_value(np.full([1, 1, 1], 1.0))
        else:
            likelihood = lk.Gaussian(geoml.warping.Identity(1))
            likelihood.parameters["noise"].set_value(np.full([1, 1, 1], 2.0))
        model = _site_model(likelihood, x, y, n_near=64, rho=1.5)
        if name == "laplace":
            assert model.train_sites(max_sweeps=600)
        where = geoml.data.PointData(frame, ["X", "Y"])
        model.predict(where, n_sim=3)
        mean = where.variables["V"].latent_mean.values.to_numpy()
        pull[name] = float(np.mean(mean - field[outlier]))
    assert pull["laplace"] < 0.5 * pull["gaussian"]


def test_sites_are_saved_and_opened():
    problem = make_problem("matern32", 1.0, 200, 0, case=3)
    model = probit_model(problem, n_near=16, n_near_predict=24)
    model.train_sites(max_sweeps=300)
    places = problem["xt"][:25]
    frame = pd.DataFrame({"X": places[:, 0], "Y": places[:, 1]})
    before = geoml.data.PointData(frame, ["X", "Y"])
    model.predict(before, n_sim=6)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model")
        model.save(path)
        opened = md._GPModel.open(path)
        assert type(opened) is sm.SiteVGP
        assert np.array_equal(opened.sites()[0], model.sites()[0])
        assert np.array_equal(opened.sites()[1], model.sites()[1])
        after = geoml.data.PointData(frame, ["X", "Y"])
        opened.predict(after, n_sim=6)
        for name in ("latent_mean", "latent_variance", "probability"):
            a = getattr(before.variables["B"], name).values.to_numpy()
            b = getattr(after.variables["B"], name).values.to_numpy()
            assert np.abs(a - b).max() <= 1e-12, name
        assert np.abs(
            before.variables["B"].simulations.to_numpy().astype(float)
            - after.variables["B"].simulations.to_numpy().astype(float)
        ).max() <= 1e-6
        # a refit starts from nothing and reaches the same fixed point
        opened.refit_sites(max_sweeps=600, tolerance=1e-10)
        model.train_sites(max_sweeps=600, tolerance=1e-10)
        assert np.abs(opened.sites()[0] - model.sites()[0]).max() <= 1e-6
        # the model does not take another container
        other = _binary_data(problem["x"], problem["y"])
        _raises(Exception, lambda: md._GPModel.open(path, data=other), "")


def test_a_gaussian_model_has_no_sites():
    x, y = _outlier_problem()
    model = _site_model(lk.Gaussian(), x, y)
    assert model._saved_lam is None
    for call in (lambda: model.sites(), lambda: model.train_sites(),
                 lambda: model.refit_sites()):
        _raises(ValueError, call, "no sites")
    _raises(ValueError, lambda: model.train_full(2, sweeps=3), "likelihood "
            "with sites")


def test_what_the_site_likelihoods_refuse():
    x, y = _outlier_problem()
    _raises(ValueError, lambda: _site_model(lk.Bernoulli(), x, y),
            "binary variable")
    problem = _small_problem()
    data = _binary_data(problem["x"], problem["y"])
    leaf = sites.SiteGP(sites.SiteInput(data))
    _raises(ValueError, lambda: sm.SiteVGP(data, "B", lk.Gaussian(), leaf),
            "continuous variable")
    for bad in (lk.Gamma(), lk.MultivariateLaplace(2),
                lk.BernoulliMaximumMargin(), lk.Bernoulli(sharpness=2)):
        _raises((NotImplementedError, ValueError), lambda: sm.SiteVGP(
            data, "B", bad, sites.SiteGP(sites.SiteInput(data))), "")
    model = probit_model(problem, n_near=20)
    _raises(ValueError, lambda: model.train_full(1, batch_size=10),
            "full batch")
    _raises(ValueError, lambda: model.train_sites(batch_size=0), "batch_size")


def test_a_tile_and_a_block_are_the_dense_posterior_with_every_site():
    problem = _small_problem(60)
    model = probit_model(problem, rho=1.0, n_near=60, n_near_predict=60)
    model.train_sites(max_sweeps=400, tolerance=1e-11)
    lam, eta = model.sites()
    x = model._transform(model._x).numpy()
    k = dense_k("matern32", x, 1.0, 1.0)
    k[np.diag_indices_from(k)] += 1e-9 - JIT
    grid = geoml.data.Grid2D(start=[0.2, 0.2], n=[9, 7], step=[0.3, 0.3])
    blocks = geoml.data.Blocks2D(start=[0.2, 0.2], n=[5, 4],
                                 step=[0.4, 0.4], discretization=[2, 2])
    for container in (grid, blocks):
        model.predict(container, n_sim=3)
        mean = container.variables["B"].latent_mean.values.to_numpy()
        var = container.variables["B"].latent_variance.values.to_numpy()
        rows, splits = container.get_batched_coordinates(None)
        kx = kern_d("matern32", dist(x, rows))
        m_ref, v_ref = dense_predict(k, kx, lam, eta, 1.0)
        if splits is not None:
            m_ref = m_ref.reshape(-1, 4).mean(axis=1)
            v_ref = v_ref.reshape(-1, 4).mean(axis=1)
        assert np.abs(mean - m_ref).max() <= 1e-8
        assert np.abs(var - v_ref).max() <= 1e-8
        sims = container.variables["B"].simulations.to_numpy()
        assert sims.shape == (container.n_data, 3)
        assert np.isfinite(sims.astype(float)).all()


def test_realizations_have_the_predicted_latent_law():
    """With every site a neighbour, the latent draws behind a Bernoulli
    variable's realizations (its probabilities taken back through the link)
    have the mean and variance predicted."""
    problem = _small_problem(40)
    model = probit_model(problem, rho=1.0, n_near=40, n_near_predict=40)
    model.train_sites(max_sweeps=300)
    places = np.array([[0.4, 0.5], [1.0, 1.0], [1.7, 0.3], [0.9, 1.6]])
    frame = pd.DataFrame({"X": places[:, 0], "Y": places[:, 1]})
    where = geoml.data.PointData(frame, ["X", "Y"])
    n_sim = 4000
    model.predict(where, n_sim=n_sim)
    variable = where.variables["B"]
    draws = special.ndtri(np.clip(variable.simulations.to_numpy().astype(
        float), 1e-12, 1 - 1e-12))
    mean = variable.latent_mean.values.to_numpy()
    var = variable.latent_variance.values.to_numpy()
    error = np.sqrt(var / n_sim)
    assert (np.abs(draws.mean(axis=1) - mean) <= 5 * error).all()
    assert (np.abs(draws.var(axis=1) / var - 1) <= 5 * np.sqrt(2 / n_sim)).all()


def test_the_defaults_of_a_model_with_sites():
    signature = inspect.signature(sm.SiteVGP.train_full).parameters
    assert signature["max_iter"].default is None
    assert sm.SiteVGP._DAMPING == 0.5 and sm.SiteVGP._SWEEPS == 8
    assert sm.SiteVGP._M_STEP_ITERATIONS == 10
    assert sm.SiteVGP._SWEEP_BATCH == 256
    assert sites.SITE_FLOOR == 1e-8
    # the neighbours of a site are the nearest, itself first
    problem = _small_problem(120)
    model = probit_model(problem, n_near=15)
    model.train_sites(max_sweeps=1)
    near = model._near_sites.numpy()
    x = model._transform(model._x).numpy()
    assert (near[:, 0] == np.arange(120)).all()
    brute = np.argsort(dist(x, x), axis=1)[:, :15]
    assert all(set(a) == set(b) for a, b in zip(near, brute))
    assert spatial.cKDTree(x).query(x, k=15)[1].shape == near.shape


def test_a_prediction_of_one_row_has_its_fields():
    problem = _small_problem()
    model = probit_model(problem, rho=1.0, n_near=20, n_near_predict=20)
    model.train_sites(max_sweeps=30)
    for n_sim in (0, 2):
        where = geoml.data.PointData(
            pd.DataFrame({"X": [1.0], "Y": [1.0]}), ["X", "Y"])
        model.predict(where, n_sim=n_sim)
        variable = where.variables["B"]
        assert len(variable.latent_mean.values) == 1
        assert np.isfinite(variable.latent_variance.values.to_numpy()).all()


def test_a_student_t_prediction_holds_the_sites_it_cannot_factorize():
    x, y = _studentt_problem(40)
    model = _studentt_model(x, y, 40)
    model.train_sites(max_sweeps=5)
    lam = model._lam.numpy()
    lam[:5] = -1e3   # no factor for a neighbourhood with these
    model._lam.assign(lam)
    where = geoml.data.PointData(
        pd.DataFrame({"X": [1.0, 2.0], "Y": [1.0, 2.0]}), ["X", "Y"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.predict(where, n_sim=3)
    variable = where.variables["V"]
    assert np.isfinite(variable.latent_mean.values.to_numpy()).all()
    assert np.isfinite(variable.latent_variance.values.to_numpy()).all()
    assert any("cannot be factorized" in str(w.message) for w in caught)


# --------------------------------------------------------------------------- #
# several variables, each with a latent of its own (step V4a)
# --------------------------------------------------------------------------- #
_SEVERAL = "ABC"


def _several_data(gaps=True, n=60):
    """Three variables on 60 points: a continuous one, a continuous one with
    every fifth value missing (Laplace) and a binary one with every seventh
    from the second missing."""
    rs = np.random.default_rng(1)
    x = rs.uniform(0, 3, (n, 2))
    f = np.sin(2 * x[:, 0]) + np.cos(1.5 * x[:, 1])
    a = f + 0.1 * rs.normal(size=n)
    b = 0.8 * f + 0.2 * rs.laplace(size=n)
    c = np.where(f + 0.3 * rs.normal(size=n) > 0, "pos", "neg").astype(object)
    if gaps:
        b[::5] = np.nan
        c[1::7] = np.nan
    data = geoml.data.PointData(
        pd.DataFrame({"X": x[:, 0], "Y": x[:, 1]}), ["X", "Y"])
    data.add_continuous_variable("A", a)
    data.add_continuous_variable("B", b)
    data.add_binary_variable("C", labels=("pos", "neg"), measurements=c)
    return data


def _several_likelihoods():
    bernoulli = lk.Bernoulli()
    bernoulli.parameters["shift"].fix()
    bernoulli.parameters["slope"].fix()
    return {"A": lk.Gaussian(), "B": lk.Laplace(), "C": bernoulli}


def _several_leaf(root, free=False):
    leaf = sites.SiteGP(root, kernel=kr.Matern32(), isotropic=True,
                        fix_range=not free)
    leaf.parameters["ranges"].set_value(np.full([1, 1, 1], 0.8))
    return leaf


def _several_options(index):
    """Variable `v` of a model of several takes the seed `options.seed + v`:
    the options of the single-variable model of variable `v` have it."""
    geoml.set_seed(100)
    options = md.GPOptions(verbose=False)
    options.seed += index
    return options


def _several_model(data, names=_SEVERAL, free=False):
    geoml.set_seed(3)
    root = sites.SiteInput(data)
    likelihoods = _several_likelihoods()
    return sm.SiteVGP(
        data, {name: likelihoods[name] for name in names},
        latent_network=[_several_leaf(root, free) for _ in names],
        n_near=12, n_near_predict=14, options=_several_options(0))


def _single_model(data, name, free=False):
    geoml.set_seed(3)
    return sm.SiteVGP(
        data, {name: _several_likelihoods()[name]},
        latent_network=_several_leaf(sites.SiteInput(data), free),
        n_near=12, n_near_predict=14,
        options=_several_options(_SEVERAL.index(name)))


def _fields(variable):
    out = {}
    for name in ("latent_mean", "latent_variance", "prediction",
                 "noise_variance", "unconditioned", "dispersion",
                 "probability", "simulations"):
        value = getattr(variable, name, None)
        if value is not None:
            value = value.values if hasattr(value, "values") else value
            out[name] = np.asarray(value.to_numpy(), dtype=float)
    return out


def _predict_several(model, n_sim=4):
    frame = pd.DataFrame({"X": np.r_[0.4, 1.1, 2.2, 1.5],
                          "Y": np.r_[0.3, 2.0, 1.1, 1.1]})
    where = geoml.data.PointData(frame, ["X", "Y"])
    model.predict(where, n_sim=n_sim)
    return where


def test_several_variables_are_the_separate_models_bit_for_bit():
    """Gate (a), with heterotopic rows (gate b): the sites, every field
    `predict` writes and the realizations of three variables (Gaussian,
    Laplace and probit, two of them with rows missing) equal those of three
    models of one variable on the same data, to the last bit. Variable `v`
    draws its realizations from the seed `options.seed + v`."""
    data = _several_data()
    model = _several_model(data)
    assert [m._n_data for m in model.models] == [60, 48, 51]
    assert model.models[0].likelihoods[0].parameters["noise"] \
        is model.likelihoods[0].parameters["noise"]
    singles = [_single_model(data, name) for name in _SEVERAL]
    model.train_sites(max_sweeps=300)
    sited = model.sites()
    assert list(sited) == ["B", "C"]      # the Gaussian variable has none
    for single, name in zip(singles, _SEVERAL):
        if single._has_sites:
            single.train_sites(max_sweeps=300)
            for got, want in zip(sited[name], single.sites()):
                assert np.array_equal(got, want), name
    answer = _predict_several(model)
    for single, name in zip(singles, _SEVERAL):
        want = _fields(_predict_several(single).variables[name])
        got = _fields(answer.variables[name])
        assert got.keys() == want.keys() and "simulations" in got
        for key in got:
            assert np.array_equal(got[key], want[key], equal_nan=True), \
                (name, key)
    assert [m.options.seed - model.options.seed for m in model.models] \
        == [0, 1, 2]


def test_the_objective_of_several_variables_is_the_sum_of_theirs():
    data = _several_data()
    model = _several_model(data, free=True)
    model.train_sites(max_sweeps=300)
    free, seen = [], set()
    for member in model.models:
        for parameter in (member._site_parameters() if member._has_sites
                          else member._all_parameters):
            if id(parameter) not in seen and not parameter.fixed:
                seen.add(id(parameter))
                free.append(parameter)
    variables, negative = model._joint_objective(free)
    value = -negative(np.concatenate(
        [v.numpy().ravel() for v in variables]))[0]
    total = 0.0
    for member in model.models:
        member._refresh_neighbourhoods()
        if member._has_sites:
            member._refresh_site_neighbours()
            terms = member._objective_function(
                [p.variable for p in free])
            total += float(terms(tf.constant(
                np.arange(member._n_data), tf.int64))[0])
        else:
            total += float(member.log_likelihood())
    assert abs(value - total) <= 1e-9 * abs(total)


def test_several_variables_train_together():
    data = _several_data()
    model = _several_model(data, free=True)
    model.train_full(max_iter=3)
    log = model.training_log
    assert len(log) == 3 and np.isfinite(log).all() and log[-1] >= log[0]
    for member in model.models:
        if member._has_sites:
            assert member.site_log[-1] < 1e-3
    # Gaussian variables only: Adam on the sum of their likelihoods
    geoml.set_seed(3)
    root = sites.SiteInput(data)
    gaussian = sm.SiteVGP(
        data, {"A": lk.Gaussian(), "B": lk.Gaussian()},
        latent_network=[_several_leaf(root, True) for _ in "AB"],
        n_near=12, options=_several_options(0))
    gaussian.train_full(max_iter=20, batch_size=30)
    assert len(gaussian.training_log) == 20
    assert gaussian.training_log[-1] > gaussian.training_log[0]
    assert not gaussian._has_sites


def test_several_variables_are_saved_and_opened():
    """Gate (c): the parameters, the sites of the variables that have them,
    and every field of a prediction come back."""
    data = _several_data()
    model = _several_model(data, free=True)
    model.train_full(max_iter=2)
    before = _predict_several(model)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model")
        model.save(path)
        opened = md._GPModel.open(path)
        assert type(opened) is sm.SiteVGP and len(opened.models) == 3
        for a, b in zip(model.sites().values(), opened.sites().values()):
            assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        after = _predict_several(opened)
        for name in _SEVERAL:
            want, got = _fields(before.variables[name]), \
                _fields(after.variables[name])
            for key in want:
                assert np.nanmax(np.abs(want[key] - got[key]),
                                 initial=0.0) <= 1e-9, (name, key)


def test_what_several_variables_refuse():
    data = _several_data()
    root = sites.SiteInput(data)
    likelihoods = _several_likelihoods()
    make = lambda leaves, names=_SEVERAL: sm.SiteVGP(
        data, {name: likelihoods[name] for name in names},
        latent_network=leaves, options=md.GPOptions(verbose=False))
    # one leaf, not three
    _raises(ValueError, lambda: make(_several_leaf(root)), "independent")
    # a leaf given twice
    leaf = _several_leaf(root)
    _raises(ValueError, lambda: make([leaf, leaf, _several_leaf(root)]),
            "twice")
    # leaves of two roots
    _raises(ValueError, lambda: make(
        [_several_leaf(root), _several_leaf(root),
         _several_leaf(sites.SiteInput(data))]), "one SiteInput")
    # the second layer is still recognised by its structure, with two
    # variables whose leaves are not a parent and its child
    inner = sites.SiteGP(root)
    child = sites.SiteGP(latent.Concatenate(root, inner))
    two = sm.SiteVGP(data, {"A": lk.Gaussian(),
                            "C": _several_likelihoods()["C"]},
                     latent_network=[inner, child],
                     options=md.GPOptions(verbose=False))
    assert two.parent_model is not None and two.models is None
    # the inherited entry points name the right one
    several = _several_model(data, free=True)
    _raises(NotImplementedError, lambda: several.train(1), "train_full")
    _raises(NotImplementedError, several.log_likelihood, "models")


# --------------------------------------------------------------------------- #
# the global site fit, `train_sites(method="vecchia")`
# --------------------------------------------------------------------------- #
def test_selected_inverse_matches_the_dense_inverse():
    import scipy.sparse as sp
    import geoml.latent.vecchia as vecchia
    rs = np.random.default_rng(4)
    n = 120
    a = sp.random(n, n, density=0.04, random_state=4, format="csc")
    q = (a @ a.T + sp.identity(n) * 0.5).tocsc()
    for lam in (np.zeros(n), np.ones(n), rs.uniform(0.0, 3.0, n)):
        fac = vecchia.factor(q, lam)
        full = np.linalg.inv((q + sp.diags(lam)).toarray())
        diagonal, _ = fac.inverse()[0], None
        assert np.abs(diagonal / np.diag(full) - 1).max() <= 1e-10
        rhs = rs.standard_normal((n, 3))
        assert np.abs(fac.solve(rhs) - full @ rhs).max() <= 1e-10
        weights = rs.standard_normal((5, 4))
        index = rs.integers(0, n, (5, 4))
        want = [w @ full[np.ix_(i, i)] @ w for w, i in zip(weights, index)]
        assert np.abs(fac.quadratic(index, weights) - want).max() <= 1e-10
    # indefinite: no factor
    assert vecchia.factor(q, -10.0 * np.ones(n)) is None


def test_global_fit_with_every_neighbour_is_the_dense_optimum():
    """`n_near = n - 1` makes the prior the exact Gaussian, so the fit is the
    dense variational optimum: its posterior, written here with solves, has
    the sites as a fixed point and the prediction is the dense one."""
    import geoml.latent.vecchia as vecchia
    problem = _small_problem(60)
    n = len(problem["y"])
    model = probit_model(problem, n_near=n - 1, n_near_predict=n)
    assert model.train_sites(max_sweeps=500, tolerance=1e-11,
                             method="vecchia")
    lam, eta = (a.astype(float) for a in model.sites())
    k = dense_k(problem["kname"], problem["x"], 1.0, 1.0)
    precision = np.linalg.inv(k) + np.diag(lam)      # small: exact reference
    cov = np.linalg.inv(precision)
    m = cov @ eta
    terms = model._global_terms(0)
    _, lam_t, eta_t = terms(m, np.diag(cov))
    assert np.abs(lam_t - lam).max() <= 1e-6 * (1 + np.abs(lam).max())
    assert np.abs(eta_t - eta).max() <= 1e-6 * (1 + np.abs(eta).max())
    # the prediction is the dense posterior's
    xt = problem["xt"][:30]
    kx = (kern_d(problem["kname"], dist(problem["x"], xt))).T
    a = np.linalg.solve(k, kx.T)
    mean = a.T @ m
    var = 1.0 - (a * kx.T).sum(0) + np.einsum("ij,ik,kj->j", a, cov, a)
    got = predicted_latent(model, xt)
    slope = _scalar(model.likelihoods[0].parameters["slope"])
    assert np.abs(got[0] - mean * slope).max() <= 1e-5
    assert np.abs(got[1] / slope ** 2 / var - 1).max() <= 1e-4


def test_global_fit_is_monotone_and_positive_definite():
    problem = make_problem("matern32", 4.0, 150, 0, case=51, side=3.0)
    model = probit_model(problem, n_near=16, n_near_predict=32)
    assert model.train_sites(max_sweeps=300, method="vecchia")
    fit = model.site_fit
    assert fit["status"] == ["converged"]
    history = fit["history"][0]
    assert np.all(np.diff(history) >= -1e-9 * (1 + np.abs(history[:-1])))
    assert fit["accelerated"][0] > 0              # Anderson steps were tried
    model._global_posterior()                      # raises unless definite
    # the local sweeps reset the flag and keep their own meaning
    model.train_sites(max_sweeps=3)
    assert not model._global_sites


def test_global_fit_is_saved_and_opened():
    problem = make_problem("matern32", 1.0, 120, 0, case=52, side=2.5)
    model = probit_model(problem, n_near=12, n_near_predict=24)
    model.train_sites(max_sweeps=300, method="vecchia")
    places = problem["xt"][:20]
    frame = pd.DataFrame({"X": places[:, 0], "Y": places[:, 1]})
    before = geoml.data.PointData(frame, ["X", "Y"])
    model.predict(before, n_sim=3)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model")
        model.save(path)
        opened = md._GPModel.open(path)
        assert opened._global_sites
        after = geoml.data.PointData(frame, ["X", "Y"])
        opened.predict(after, n_sim=3)
        for name in ("latent_mean", "latent_variance", "probability"):
            a = getattr(before.variables["B"], name).values.to_numpy()
            b = getattr(after.variables["B"], name).values.to_numpy()
            assert np.abs(a - b).max() <= 1e-10, name


def test_global_kernel_learning_gradient_and_refusals():
    """The profile's analytic gradient (the envelope theorem at the fitted
    sites) against central differences, and what the option refuses."""
    problem = make_problem("matern32", 2.0, 100, 0, case=53, side=2.5)
    model = probit_model(problem, rho=0.8, sill=1.5, n_near=16,
                         n_near_predict=24, free=True)
    free = model._site_parameters()
    variables, negative = model._global_objective(free, 400)
    x0 = np.concatenate([v.numpy().ravel() for v in variables])
    value, grad = negative(x0)
    for i in range(len(x0)):
        step = np.zeros_like(x0)
        step[i] = 1e-5
        numeric = (negative(x0 + step)[0] - negative(x0 - step)[0]) / 2e-5
        assert abs(numeric - grad[i]) <= 1e-5 * (1 + abs(grad[i])), i
    model.train_full(max_iter=20, method="vecchia")
    assert model.site_fit["status"] == ["converged"]
    assert model.site_fit["bound"] >= -value - 1e-6
    # refusals
    _raises(ValueError, lambda: model.train_sites(method="nope"), "method")
    _raises(ValueError, lambda: model.train_sites(
        batch_size=10, method="vecchia"), "batch_size")
    _raises(ValueError, lambda: model.train_full(method="nope"), "method")


# --------------------------------------------------------------------------- #
# the global fit with several variables (step V4i)
# --------------------------------------------------------------------------- #
def _binary_pair():
    """Two binary variables on 50 points, the second with every seventh value
    missing, and one Gaussian."""
    rs = np.random.default_rng(4)
    x = rs.uniform(0, 3, (50, 2))
    f = np.sin(2 * x[:, 0]) + np.cos(1.5 * x[:, 1])
    g = np.cos(x[:, 0]) - np.sin(1.2 * x[:, 1])
    p = np.where(f + 0.3 * rs.normal(size=50) > 0, "pos", "neg").astype(object)
    q = np.where(g + 0.3 * rs.normal(size=50) > 0, "pos", "neg").astype(object)
    q[::7] = np.nan
    data = geoml.data.PointData(
        pd.DataFrame({"X": x[:, 0], "Y": x[:, 1]}), ["X", "Y"])
    data.add_binary_variable("P", labels=("pos", "neg"), measurements=p)
    data.add_binary_variable("Q", labels=("pos", "neg"), measurements=q)
    data.add_continuous_variable("G", f)
    return data


def _binary_likelihood():
    bernoulli = lk.Bernoulli()
    bernoulli.parameters["shift"].fix()
    bernoulli.parameters["slope"].fix()
    return bernoulli


def _binary_models(data, transform=None):
    """The model of P and Q with a range each (the transform free if given,
    one for both), and the models of P and of Q alone, the second with the
    seed one above the first as the model of two gives its variables."""
    geoml.set_seed(3)
    root = sites.SiteInput(data, transform=None if transform is None
                           else transform())
    several = sm.SiteVGP(
        data, {"P": _binary_likelihood(), "Q": _binary_likelihood()},
        latent_network=[_several_leaf(root, True) for _ in "PQ"],
        n_near=12, n_near_predict=14, options=_several_options(0))
    singles = []
    for v, name in enumerate("PQ"):
        geoml.set_seed(3)
        singles.append(sm.SiteVGP(
            data, {name: _binary_likelihood()},
            latent_network=_several_leaf(sites.SiteInput(data), True),
            n_near=12, n_near_predict=14, options=_several_options(v)))
    return several, singles


def test_the_global_fit_of_several_variables_is_each_variable_alone():
    """`train_full(method="vecchia")` of two probit variables with a range
    each: their ranges, sites and every field of a prediction equal those of
    the two models of one variable, to 1e-8 (the variables share no free
    parameter, so each is its own fit); a variable with no sites is
    refused."""
    data = _binary_pair()
    model, singles = _binary_models(data)
    model.train_full(max_iter=6, method="vecchia")
    for single in singles:
        single.train_full(max_iter=6, method="vecchia")
    for member, single in zip(model.models, singles):
        for a, b in zip(member._all_parameters, single._all_parameters):
            assert np.abs(a.variable.numpy() - b.variable.numpy()).max() \
                <= 1e-8
        for a, b in zip(member.sites(), single.sites()):
            assert np.abs(a - b).max() <= 1e-8
        assert member.site_fit["status"] == single.site_fit["status"]
    moved = model.models[1].leaves[0].parameters["ranges"].get_value()
    assert abs(float(moved.numpy().ravel()[0]) - 0.8) > 1e-3
    assert len(model.training_log) == 1
    frame = pd.DataFrame({"X": np.r_[0.4, 1.1, 2.2], "Y": np.r_[0.3, 2.0, 1.1]})
    answer = geoml.data.PointData(frame, ["X", "Y"])
    model.predict(answer)
    for single, name in zip(singles, "PQ"):
        alone = geoml.data.PointData(frame, ["X", "Y"])
        single.predict(alone)
        want = _fields(alone.variables[name])
        got = _fields(answer.variables[name])
        for key in got:
            assert got[key].shape == want[key].shape and np.allclose(
                got[key], want[key], rtol=0, atol=1e-8, equal_nan=True), \
                (name, key)
    # a variable with no sites has none to fit
    root = sites.SiteInput(data)
    mixed = sm.SiteVGP(
        data, {"G": lk.Gaussian(), "P": _binary_likelihood()},
        latent_network=[_several_leaf(root, True) for _ in "GP"],
        n_near=12, n_near_predict=14, options=_several_options(0))
    _raises(ValueError, lambda: mixed.train_full(method="vecchia"), "'G'")


def test_the_global_fit_of_variables_that_share_a_parameter_is_one_objective():
    """Two variables read one anisotropy transform, free: it is one
    parameter set, so the fit is one L-BFGS-B on the sum of their profiles,
    and the transform moves. The function L-BFGS-B is given is checked
    against central differences of its own value (1e-5, relative) at the
    start, so a gradient that is not the sum's is caught."""
    import geoml.transform as transform
    data = _binary_pair()
    model, _ = _binary_models(data, transform.Anisotropy2D)
    shared = model.leaves[0].root.transform.all_parameters
    before = [p.variable.numpy().copy() for p in shared]
    checked = []
    real = sm._optimize.minimize

    def minimize(negative, x0, **kwargs):
        value, grad = negative(x0)
        for i in range(len(x0)):
            step = np.zeros_like(x0)
            step[i] = 1e-5
            numeric = (negative(x0 + step)[0] - negative(x0 - step)[0]) / 2e-5
            assert abs(numeric - grad[i]) <= 1e-5 * (1 + abs(grad[i])), i
        checked.append(len(x0))
        return real(negative, x0, **kwargs)
    sm._optimize.minimize = minimize
    try:
        model.train_full(max_iter=4, method="vecchia")
    finally:
        sm._optimize.minimize = real
    assert checked and checked[0] >= 2
    assert any(np.abs(p.variable.numpy() - b).max() > 1e-6
               for p, b in zip(shared, before))
    assert len(model.training_log) == 1
    for member in model.models:
        assert member.site_fit["status"] == ["converged"]


def test_the_global_fit_of_variables_with_nothing_free_logs_nothing():
    """Two variables with every parameter held: the global fit leaves the
    model's `training_log` empty, whatever a member's own log holds from
    before (it is not a total of this call)."""
    data = _binary_pair()
    geoml.set_seed(3)
    root = sites.SiteInput(data)
    model = sm.SiteVGP(
        data, {"P": _binary_likelihood(), "Q": _binary_likelihood()},
        latent_network=[_several_leaf(root, False) for _ in "PQ"],
        n_near=12, n_near_predict=14, options=_several_options(0))
    model.models[0].training_log.append(7.0)
    model.train_full(max_iter=3, method="vecchia")
    assert model.training_log == []
    assert model.models[0].training_log == [7.0]


# --------------------------------------------------------------------------- #
# the kinked likelihoods' expectation in closed form (step V4i)
# --------------------------------------------------------------------------- #
def test_the_expected_loss_of_a_kinked_likelihood_is_the_integral():
    """`sites.expected_log_lik(..., exact=True)` of the Laplace and
    epsilon-insensitive likelihoods is the Gaussian expectation of their
    log-density, to 1e-9 against adaptive quadrature that splits the
    integral at the kinks; the default value is the likelihood's own
    (Gauss-Hermite) one."""
    rs = np.random.default_rng(2)
    n = 6
    m, v = rs.normal(size=n), rs.uniform(0.05, 1.0, n)
    y = rs.normal(size=n)
    for make in (_laplace, _epsilon):
        lik = make()
        yw = lik.warping.forward(tf.constant(y[:, None]))[0].numpy()[:, 0]
        want = 0.0
        for i in range(n):
            sd = np.sqrt(v[i])
            kinks = [yw[i]] if make is _laplace else \
                [yw[i] - 0.4, yw[i] + 0.4]
            want += integrate.quad(
                lambda f: _log_density(lik, np.array([f]), yw[i])[0]
                * np.exp(-0.5 * ((f - m[i]) / sd) ** 2)
                / np.sqrt(2 * np.pi * v[i]),
                m[i] - 12 * sd, m[i] + 12 * sd, points=kinks,
                epsabs=1e-12, epsrel=1e-12, limit=200)[0]
        got = sites.expected_log_lik(
            lik, tf.constant(y[:, None]), tf.constant(m), tf.constant(v),
            exact=True).numpy()
        assert abs(got - want) <= 1e-9, (make.__name__, got, want)
        plain = sites.expected_log_lik(
            lik, tf.constant(y[:, None]), tf.constant(m), tf.constant(v)
        ).numpy()
        assert abs(plain - want) > 1e-6          # the quadrature's own error


def test_the_global_fit_of_a_kinked_likelihood_converges():
    """Laplace and epsilon-insensitive, N = 150, 16 neighbours: the sites'
    iteration reaches its tolerance, the bound monotone."""
    rs = np.random.default_rng(6)
    x = rs.uniform(0, 3, (150, 2))
    y = np.sin(2 * x[:, 0]) + np.cos(1.5 * x[:, 1]) \
        + rs.laplace(0, 0.3, 150)
    for make in (_laplace, _epsilon):
        model = _site_model(make(), x, y, n_near=16)
        assert model.train_sites(max_sweeps=100, method="vecchia")
        history = model.site_fit["history"][0]
        assert np.all(np.diff(history) >= -1e-9 * (1 + np.abs(history[:-1])))
