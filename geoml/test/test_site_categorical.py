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
"""SiteVGP with a categorical variable: one latent per category.

The references are the project's own NumPy: dense mean-field inference on
all the sites (`dense_sites`, the damped step with the precision held at the
floor, accelerated), the likelihood's derivatives in closed form, and its
predictions; and a `VGPNetwork` with inducing points at the data.
`docs/benchmarks/site_categorical_gates.py` runs the larger gates
(`docs/subset-conditioning.md`, "Categorical variables").
"""
import os
import tempfile
import warnings

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import linalg, special

import geoml
import geoml.kernels as kr
import geoml.latent as latent
import geoml.latent.sites as sites
import geoml.likelihood as lk
import geoml.models as md
import geoml.site_models as sm
from geoml.test.test_nearest_model import _raises

FLOOR = 1e-8
TOL = 1e-3
JITTER = 1e-9


# --------------------------------------------------------------------------- #
# the references
# --------------------------------------------------------------------------- #
def _kernel(name, d):
    if name == "matern32":
        return (1.0 + 5.0 * d) * np.exp(-5.0 * d)
    return (1.0 + 6.0 * d + 12.0 * d ** 2) * np.exp(-6.0 * d)


def _dist(a, b):
    return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))


def make_problem(n, n_cat, seed=2, side=None, kernel="matern32"):
    """`n` data on a square of side `8 sqrt(n / 4096)` ranges (64 a squared
    range), `n_cat` independent fields of range one, the category the
    largest of them plus noise; and 100 places for prediction."""
    rs = np.random.default_rng(seed)
    side = 8.0 * np.sqrt(n / 4096.0) if side is None else side
    x = rs.uniform(0.0, side, (n, 2))
    g = np.linspace(0.25, side - 0.25, 10)
    xt = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    pts = np.concatenate([x, xt])
    cov = _kernel(kernel, _dist(pts, pts)) + 1e-9 * np.eye(len(pts))
    f = np.linalg.cholesky(cov) @ rs.standard_normal((len(pts), n_cat))
    labels = np.argmax(f[:n] + 0.3 * rs.standard_normal((n, n_cat)), axis=1)
    return dict(x=x, xt=xt, labels=labels, n_cat=n_cat, kernel=kernel,
                side=side)


def categorical_data(problem, gaps=None):
    names = ["c%d" % i for i in range(problem["n_cat"])]
    frame = pd.DataFrame({"X": problem["x"][:, 0], "Y": problem["x"][:, 1]})
    data = geoml.data.PointData(frame, ["X", "Y"])
    values = np.array(names, dtype=object)[problem["labels"]]
    if gaps is not None:
        values[gaps] = np.nan
    data.add_categorical_variable("C", labels=names, measurements=values)
    return data


def indicator_model(problem, data=None, rho=1.0, n_near=64,
                    n_near_predict=128, seed=3, **kwargs):
    geoml.set_seed(seed)
    data = categorical_data(problem) if data is None else data
    leaf = sites.SiteGP(
        sites.SiteInput(data), size=problem["n_cat"],
        kernel={"matern32": kr.Matern32,
                "matern52": kr.Matern52}[problem["kernel"]](),
        isotropic=True, fix_range=True)
    leaf.parameters["ranges"].set_value(np.full([1, 1, 1], rho))
    return sm.SiteVGP(
        data, "C", lk.CategoricalGaussianIndicator(problem["n_cat"]), leaf,
        n_near=n_near, n_near_predict=n_near_predict,
        options=md.GPOptions(verbose=False), **kwargs)


def ell_terms(m, v, y):
    """`ell`, `d ell / d m` and `d ell / d v` of the indicator likelihood
    for `y` of -1 or 1: `log Phi(z)`, `z = y (m - y tol) / s`, `s^2 = v +
    1e-6`; closed form."""
    s = np.sqrt(v + 1e-6)
    a = y * m - TOL
    z = a / s
    ratio = np.exp(-0.5 * z ** 2 - 0.5 * np.log(2 * np.pi)
                   - special.log_ndtr(z))
    return special.log_ndtr(z), y * ratio / s, -0.5 * ratio * a / s ** 3


def dense_q(k, lam, eta):
    """The posterior of one latent's sites: the model's algebra, in which
    the neighbours' covariance carries the jitter and the covariance of a
    row with them, and its prior variance, do not (`JITTER`)."""
    w = np.sqrt(lam)
    kj = k + JITTER * np.eye(len(k))
    b = w[:, None] * kj * w[None, :]
    b[np.diag_indices_from(b)] += 1.0
    cf = np.linalg.cholesky(b)
    wk = w[:, None] * k
    s = k - wk.T @ linalg.cho_solve((cf, True), wk)
    a = eta - w * linalg.cho_solve((cf, True), w * (kj @ eta))
    return k @ a, 0.5 * (s + s.T)


def dense_step(k, y, lam, eta, damping):
    """One damped sweep of every latent's sites with the precision held at
    the floor: `y` is `[n, L]` of -1 and 1."""
    new_lam, new_eta = np.empty_like(lam), np.empty_like(eta)
    for c in range(lam.shape[1]):
        m, s = dense_q(k, lam[:, c], eta[:, c])
        _, g, dv = ell_terms(m, np.maximum(np.diag(s), 1e-12), y[:, c])
        h = np.maximum(-2.0 * dv, FLOOR)
        new_lam[:, c] = (1 - damping) * lam[:, c] + damping * h
        new_eta[:, c] = (1 - damping) * eta[:, c] + damping * (g + h * m)
    return new_lam, new_eta


def dense_sites(k, y, tol=1e-13, max_sweeps=1500, memory=2, start=10):
    """The fixed point of `dense_step` (damping one half), by ten sweeps of
    damping 0.1 and then Anderson acceleration of type II."""
    n, c = y.shape
    x = np.zeros(2 * n * c)
    unpack = lambda v: (v[:n * c].reshape(n, c), v[n * c:].reshape(n, c))
    residuals, steps = [], []
    for sweep in range(max_sweeps):
        damping = 0.1 if sweep < start else 0.5
        new = np.concatenate([a.ravel() for a in
                              dense_step(k, y, *unpack(x), damping)])
        residual = new - x
        if np.abs(residual).max() * 0.5 / damping < tol:
            return unpack(new)
        x = new
        if sweep >= start:
            residuals = (residuals + [residual])[-(memory + 1):]
            steps = (steps + [new])[-(memory + 1):]
            if len(steps) > 1:
                rm = np.stack(residuals, 1)
                diff = rm[:, :-1] - rm[:, -1:]
                gram = diff.T @ diff
                gram += 1e-10 * np.trace(gram) / len(gram) * np.eye(len(gram))
                coef = np.linalg.solve(gram, -diff.T @ rm[:, -1])
                x = sum(a * g for a, g in zip(np.append(coef, 1 - coef.sum()),
                                              steps))
                x[:n * c] = np.maximum(x[:n * c], FLOOR)
    raise AssertionError("the dense reference did not converge")


def dense_latents(k, kx, lam, eta):
    """Latent mean and variance `[m, L]` at the columns of `kx` `[n, m]`."""
    mean = np.empty((kx.shape[1], lam.shape[1]))
    var = np.empty_like(mean)
    for c in range(lam.shape[1]):
        w = np.sqrt(lam[:, c])
        kj = k + JITTER * np.eye(len(k))
        b = w[:, None] * kj * w[None, :]
        b[np.diag_indices_from(b)] += 1.0
        cf = np.linalg.cholesky(b)
        a = eta[:, c] - w * linalg.cho_solve((cf, True), w * (kj @ eta[:, c]))
        mean[:, c] = kx.T @ a
        wk = w[:, None] * kx
        var[:, c] = 1.0 - (wk * linalg.cho_solve((cf, True), wk)).sum(0)
    return mean, var


def class_probabilities(mean, var):
    """The likelihood's `probability`: each category's own probability of
    being positive and of the others being negative, normalized."""
    s = np.sqrt(var + 0.0)
    pos = special.log_ndtr((mean - TOL) / s)
    neg = special.log_ndtr((-mean - TOL) / s)
    log_final = neg.sum(1, keepdims=True) - neg + pos
    return special.softmax(log_final, axis=1)


def indicators(problem, data):
    y, _ = data.variables["C"].get_measurements()
    return 2.0 * y - 1.0


def predict_fields(model, points, n_sim=0):
    frame = pd.DataFrame({"X": points[:, 0], "Y": points[:, 1]})
    where = geoml.data.PointData(frame, ["X", "Y"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.predict(where, n_sim=n_sim)
    variable = where.variables["C"]
    stack = lambda name: np.stack([
        getattr(variable.components[label], name).values.to_numpy()
        for label in variable.labels], axis=1)
    return dict(mean=stack("indicator_mean"),
                var=stack("indicator_variance"),
                prob=stack("probability"),
                indicator=stack("indicator_predicted"),
                predicted=variable.predicted.values.to_numpy(),
                entropy=variable.entropy.values.to_numpy(),
                uncertainty=variable.uncertainty.values.to_numpy(),
                variable=variable)


# --------------------------------------------------------------------------- #
# (b) the site targets
# --------------------------------------------------------------------------- #
def test_the_site_targets_are_the_finite_difference_derivatives():
    """Gate (b): the derivatives the sites are moved by, autodiff of the
    likelihood's own `log_lik`, against central differences of it and the
    closed form, with categories at -1, 1 and the contact value 0."""
    rs = np.random.default_rng(0)
    lik = lk.CategoricalGaussianIndicator(4)
    y = rs.integers(0, 2, (12, 4)).astype(float)
    y[::3, 1] = 0.5                                     # a boundary datum
    m = rs.normal(0.0, 1.5, (12, 4))
    v = rs.uniform(0.05, 1.5, (12, 4))
    ones = tf.ones_like(y)

    def total(mm, vv):
        return float(lik.log_lik(tf.constant(mm), tf.constant(vv),
                                 tf.constant(y), ones))
    g, dv = [a.numpy() for a in sites.indicator_targets(
        lik, tf.constant(y), tf.constant(m), tf.constant(v))]
    eps = 1e-6
    for i in range(12):
        for c in range(4):
            dm_, dv_ = np.zeros_like(m), np.zeros_like(v)
            dm_[i, c] = eps
            dv_[i, c] = eps
            fd_m = (total(m + dm_, v) - total(m - dm_, v)) / (2 * eps)
            fd_v = (total(m, v + dv_) - total(m, v - dv_)) / (2 * eps)
            assert abs(g[i, c] - fd_m) <= 1e-6 * max(1.0, abs(fd_m))
            assert abs(dv[i, c] - fd_v) <= 1e-6 * max(1.0, abs(fd_v))
    # the closed form of the positive and negative categories
    sign = np.where(y == 1.0, 1.0, -1.0)
    keep = y != 0.5
    _, cg, cdv = ell_terms(m, v, sign)
    assert np.abs((g - cg)[keep]).max() <= 1e-9
    assert np.abs((dv - cdv)[keep]).max() <= 1e-9


def test_the_site_step_holds_the_precision_and_the_natural_mean_together():
    lam, eta, m, g, dv = [tf.constant(a, tf.float64) for a in (
        [1.0, 1.0], [0.5, 0.5], [2.0, 2.0], [0.3, 0.3],
        [-0.5, 3.0])]                                         # h = 1, -6
    for_probit = sites.site_step(lam, eta, m, g, dv, 0.5)
    held = sites.site_step(lam, eta, m, g, dv, 0.5, projected=True)
    # the precision is held at the floor either way; the natural mean of
    # the site whose h is negative takes h m only unprojected
    assert abs(float(for_probit[1][1]) - (0.25 + 0.5 * (0.3 - 12.0))) < 1e-12
    assert abs(float(held[1][1]) - (0.25 + 0.5 * (0.3 + 2.0e-8))) < 1e-12
    assert float(held[0][1]) >= sites.SITE_FLOOR
    assert float(for_probit[0][0]) == float(held[0][0])


# --------------------------------------------------------------------------- #
# (a) with every datum in the neighbourhood it is the dense mean-field model
# --------------------------------------------------------------------------- #
def _dense_case(n, n_cat, kernel, seed):
    problem = make_problem(n, n_cat, seed=seed, kernel=kernel)
    model = indicator_model(problem, n_near=n, n_near_predict=n)
    x = problem["x"]
    k = _kernel(kernel, _dist(x, x))
    return problem, model, k


def test_all_the_sites_are_dense_mean_field_inference():
    """Gate (a): with `n_near` the number of data, the sites and every field
    `predict` writes equal the dense reference's, for three and five
    categories and two kernels."""
    for n, n_cat, kernel, seed in ((60, 3, "matern32", 2),
                                   (80, 5, "matern52", 4)):
        problem, model, k = _dense_case(n, n_cat, kernel, seed)
        assert model.train_sites(max_sweeps=600, tolerance=1e-13)
        lam, eta = model.sites()
        assert lam.shape == eta.shape == (n, n_cat)
        want_lam, want_eta = dense_sites(k, indicators(problem, model.data))
        assert np.abs(lam - want_lam).max() <= 1e-8
        assert np.abs(eta - want_eta).max() <= 1e-8

        xt = problem["xt"]
        kx = _kernel(kernel, _dist(problem["x"], xt))
        mean, var = dense_latents(k, kx, want_lam, want_eta)
        answer = predict_fields(model, xt)
        assert np.abs(answer["mean"] - mean).max() <= 1e-6
        assert np.abs(answer["var"] - var).max() <= 1e-6
        prob = class_probabilities(mean, var)
        assert np.abs(answer["prob"] - prob).max() <= 1e-6
        assert (answer["predicted"] == prob.argmax(1)).all()
        assert np.abs(answer["entropy"] - np.maximum(
            -(prob * np.log(prob + 1e-6)).sum(1) / np.log(n_cat),
            0.0)).max() <= 1e-6
        assert np.abs(answer["uncertainty"] - np.sqrt(
            (var * prob).sum(1) * answer["entropy"])).max() <= 1e-6
        # the indicator is the log-probability against the best rival
        best = np.log(prob + 1e-6)
        rival = np.where(best == best.max(1, keepdims=True),
                         np.sort(best, 1)[:, -2:-1], best.max(1, keepdims=True))
        assert np.abs(answer["indicator"] - (best - rival)).max() <= 1e-6


def test_the_sites_are_a_vgp_network_with_inducing_points_at_the_data():
    """Gate (c), small: where the neighbourhoods hold the data and the
    data are sparse enough that no precision is held at the floor, the
    posterior is `VGPNetwork`'s. (At the design density it is not: the
    network's optimum has negative precisions, see `subset-conditioning.md`
    "Categorical variables".)"""
    problem = make_problem(40, 3, seed=2, side=5.0)
    data = categorical_data(problem)
    model = indicator_model(problem, data, n_near=40, n_near_predict=40)
    model.train_sites(max_sweeps=400, tolerance=1e-10)

    geoml.set_seed(3)
    root = latent.BasicInput(data, fix_transform=True)
    leaf = latent.BasicGP(root, size=3, kernel=kr.Matern32(), fix_range=True)
    leaf.parameters["ranges"].set_value(np.full([1, 1, 2], 1.0))
    network = md.VGPNetwork(data, "C", lk.CategoricalGaussianIndicator(3),
                            leaf, options=md.GPOptions(verbose=False,
                                                       jitter=1e-9))
    network.set_learning_rate(0.05)
    network.train_full(1500)
    a, b = predict_fields(network, problem["xt"], 1), \
        predict_fields(model, problem["xt"])
    assert np.sqrt(np.mean((a["prob"] - b["prob"]) ** 2)) <= 0.02
    assert (a["predicted"] == b["predicted"]).mean() >= 0.97
    for name in ("mean", "var", "indicator"):
        assert a[name].shape == b[name].shape
    assert np.sqrt(np.mean((a["mean"] - b["mean"]) ** 2 / a["var"])) <= 0.1
    assert 0.9 <= np.mean(b["var"] / a["var"]) <= 1.1


def _signed_bound(k, y, sol, derivatives=True):
    """The bound of one latent as a function of its signed sites `sol` (`lam`
    then `eta`, `[2 n]`): `sum ell - E_q log t + log Z`, `q` the Gaussian of
    precision `K^-1 + diag(lam)`; NaN where that is not positive definite.
    Returns it with its autodiff gradient and Hessian (None unless
    `derivatives`)."""
    n = len(y)
    kj = tf.constant(k + JITTER * np.eye(n))
    x = tf.constant(sol)
    with tf.GradientTape() as outer:
        outer.watch(x)
        with tf.GradientTape() as inner:
            inner.watch(x)
            lam, eta = x[:n], x[n:]
            chol = tf.linalg.cholesky(
                tf.linalg.inv(kj) + tf.linalg.diag(lam))
            cov = tf.linalg.cholesky_solve(chol, tf.eye(n, dtype=tf.float64))
            m, v = tf.linalg.matvec(cov, eta), tf.linalg.diag_part(cov)
            z = (tf.constant(y) * m - TOL) / tf.sqrt(v + 1e-6)
            ell = tf.reduce_sum(
                tf.math.log(0.5 * tf.math.erfc(-z / np.sqrt(2.0))))
            log_z = 0.5 * tf.reduce_sum(eta * m) - 0.5 * (
                2 * tf.reduce_sum(tf.math.log(tf.linalg.diag_part(chol)))
                + tf.linalg.logdet(kj))
            bound = ell - (tf.reduce_sum(eta * m) - 0.5 * tf.reduce_sum(
                lam * (m ** 2 + v))) + log_z
        grad = inner.gradient(bound, x)
    if not derivatives:
        return float(bound), None, None
    hess = outer.jacobian(grad, x).numpy()
    return float(bound), grad.numpy(), 0.5 * (hess + hess.T)


def test_the_bounds_optimum_has_negative_precisions_the_sites_hold_at_the_floor():
    """Where `VGPNetwork` differs from the sites at the design density
    (`subset-conditioning.md`, "The site fit"): the sites' fixed point is the
    maximum of the bound over precisions of at least the floor, and the
    unconstrained maximum, which a dense Newton iteration on the bound finds,
    is higher by some nats, with negative precisions. The likelihood is a sum
    over the latents and their priors are independent, so the bound is a sum
    over latents of one latent's: a mean-field posterior across them gives up
    nothing."""
    problem = make_problem(60, 3, seed=2)
    model = indicator_model(problem, n_near=60, n_near_predict=60)
    assert model.train_sites(max_sweeps=600, tolerance=1e-12)
    lam, eta = model.sites()
    assert (lam <= 2 * FLOOR).sum() >= 10
    x = problem["x"]
    k = _kernel("matern32", _dist(x, x))
    y = indicators(problem, model.data)
    held = signed = 0.0
    negative = 0
    for c in range(3):
        sol = np.concatenate([lam[:, c], eta[:, c]])
        held += _signed_bound(k, y[:, c], sol, False)[0]
        ridge = 1e-6
        for _ in range(60):
            value, grad, hess = _signed_bound(k, y[:, c], sol)
            if np.abs(grad).max() < 1e-8:
                break
            # Levenberg: the ridge grows until the bound rises
            while ridge < 1e8:
                step = np.linalg.solve(-hess + ridge * np.eye(120), grad)
                if _signed_bound(k, y[:, c], sol + step, False)[0] > value:
                    break
                ridge *= 10.0
            sol = sol + step
            ridge = max(ridge / 10.0, 1e-6)
        assert np.abs(grad).max() < 1e-3
        signed += value
        negative += (sol[:60] < 0).sum()
    assert signed - held >= 2.0
    assert negative >= 10


# --------------------------------------------------------------------------- #
# (f) minibatch sweeps, persistence
# --------------------------------------------------------------------------- #
def test_a_minibatch_sweep_reaches_the_full_sweep_fixed_point():
    problem = make_problem(120, 3, seed=7, side=6.0)
    full = indicator_model(problem, n_near=24)
    full.train_sites(max_sweeps=400, tolerance=1e-11)
    batched = indicator_model(problem, n_near=24)
    assert batched.train_sites(max_sweeps=3000, batch_size=40,
                               tolerance=1e-10)
    assert np.abs(batched.sites()[0] - full.sites()[0]).max() <= 1e-6
    assert np.abs(batched.sites()[1] - full.sites()[1]).max() <= 1e-6


def test_each_latent_is_conditioned_on_its_own_sites():
    """Sites that differ from one latent to the next give marginals that
    differ, each the dense one of its own column."""
    n, n_cat = 40, 3
    problem, model, k = _dense_case(n, n_cat, "matern32", 5)
    model.train_sites(max_sweeps=1)  # builds the neighbourhoods
    rng = np.random.Generator(np.random.Philox(11))
    lam = rng.uniform(0.5, 3.0, [n, n_cat])
    eta = rng.normal(size=[n, n_cat])
    mean, var = model._marginals(
        tf.constant(np.arange(n), tf.int64), tf.constant(lam),
        tf.constant(eta))
    want_mean, want_var = dense_latents(k, k, lam, eta)
    assert np.abs(mean.numpy() - want_mean).max() <= 1e-6
    assert np.abs(var.numpy() - want_var).max() <= 1e-6
    assert np.abs(want_mean[:, 0] - want_mean[:, 1]).max() > 0.1


def test_sites_are_saved_and_opened():
    problem = make_problem(90, 4, seed=3, side=6.0)
    model = indicator_model(problem, n_near=20, n_near_predict=30)
    model.train_sites(max_sweeps=400)
    before = predict_fields(model, problem["xt"][:30], n_sim=5)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model")
        model.save(path)
        opened = md._GPModel.open(path)
        assert type(opened) is sm.SiteVGP and opened._n_lat == 4
        assert opened.sites()[0].shape == (90, 4)
        assert np.array_equal(opened.sites()[0], model.sites()[0])
        assert np.array_equal(opened.sites()[1], model.sites()[1])
        after = predict_fields(opened, problem["xt"][:30], n_sim=5)
        for name in ("mean", "var", "prob", "indicator", "entropy"):
            assert np.abs(before[name] - after[name]).max() <= 1e-12, name
        for label in before["variable"].labels:
            a = before["variable"].components[label].simulations
            b = after["variable"].components[label].simulations
            assert np.abs(a.to_numpy().astype(float)
                          - b.to_numpy().astype(float)).max() <= 1e-6
        # a refit starts from nothing and reaches the same fixed point
        opened.refit_sites(max_sweeps=400, tolerance=1e-11)
        model.train_sites(max_sweeps=400, tolerance=1e-11)
        assert np.abs(opened.sites()[0] - model.sites()[0]).max() <= 1e-6


# --------------------------------------------------------------------------- #
# realizations
# --------------------------------------------------------------------------- #
def test_realizations_have_the_predicted_latent_law_and_are_independent():
    """Each latent's draws come from a prior draw and noise draws of their
    own (the seed plus `1000` times the latent's number): their mean and
    variance are the predicted ones, within the Monte Carlo error, and the
    latents are uncorrelated."""
    problem = make_problem(60, 3, seed=2, side=5.0)
    model = indicator_model(problem, n_near=60, n_near_predict=60)
    model.train_sites(max_sweeps=400)
    n_sim = 3000
    answer = predict_fields(model, problem["xt"][:12], n_sim=n_sim)
    sims = np.stack([answer["variable"].components[label].simulations
                     .to_numpy().astype(float)
                     for label in answer["variable"].labels], axis=1)
    assert sims.shape == (12, 3, n_sim)
    err = np.abs(sims.mean(2) - answer["mean"]) / np.sqrt(answer["var"])
    assert err.max() <= 0.12
    ratio = sims.var(2) / answer["var"]
    assert np.abs(ratio - 1.0).max() <= 0.12
    for i in range(12):
        corr = np.corrcoef(sims[i])
        assert np.abs(corr - np.eye(3)).max() <= 0.12
    # a second call reproduces them
    again = predict_fields(model, problem["xt"][:12], n_sim=n_sim)
    assert np.array_equal(
        again["variable"].components["c1"].simulations.to_numpy(),
        answer["variable"].components["c1"].simulations.to_numpy())


# --------------------------------------------------------------------------- #
# several variables, heterotopic rows
# --------------------------------------------------------------------------- #
def test_a_categorical_among_independent_variables_with_gaps():
    """A categorical variable beside a Gaussian one on the same root, with
    rows missing from the categorical: its sites and fields are those of
    the model of it alone."""
    problem = make_problem(70, 3, seed=2, side=5.0)
    gaps = np.arange(70) % 6 == 1

    def build(names):
        data = categorical_data(problem, gaps)
        data.add_continuous_variable("V", np.sin(problem["x"][:, 0]))
        geoml.set_seed(3)
        root = sites.SiteInput(data)
        leaves, likelihoods = [], {}
        for name in names:
            size = 3 if name == "C" else 1
            leaf = sites.SiteGP(root, size=size, kernel=kr.Matern32(),
                                isotropic=True, fix_range=True)
            leaf.parameters["ranges"].set_value(np.full([1, 1, 1], 1.0))
            leaves.append(leaf)
            likelihoods[name] = lk.CategoricalGaussianIndicator(3) \
                if name == "C" else lk.Gaussian()
        options = md.GPOptions(verbose=False)
        return sm.SiteVGP(data, likelihoods, latent_network=leaves
                          if len(leaves) > 1 else leaves[0],
                          n_near=20, n_near_predict=30, options=options)
    both = build(["V", "C"])
    assert [m._n_data for m in both.models] == [70, int((~gaps).sum())]
    both.train_sites(max_sweeps=400)
    lam, eta = both.sites()["C"]
    assert lam.shape == (int((~gaps).sum()), 3)
    # the model of the categorical alone (it is the second variable, which
    # draws its realizations from the seed plus one: no realizations here)
    alone = build(["C"])
    alone.train_sites(max_sweeps=400)
    assert np.array_equal(alone.sites()["C"][0] if isinstance(
        alone.sites(), dict) else alone.sites()[0], lam)
    frame = pd.DataFrame({"X": problem["xt"][:, 0], "Y": problem["xt"][:, 1]})
    answers = []
    for model in (both, alone):
        where = geoml.data.PointData(frame, ["X", "Y"])
        model.predict(where, n_sim=0)
        answers.append(where.variables["C"].components["c0"]
                       .probability.values.to_numpy())
    assert np.array_equal(answers[0], answers[1])
    # saved with a continuous variable's (none) and the categorical's sites
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model")
        both.save(path)
        opened = md._GPModel.open(path)
        assert np.array_equal(opened.sites()["C"][0], lam)
        assert np.array_equal(opened.sites()["C"][1], eta)


# --------------------------------------------------------------------------- #
# what is refused
# --------------------------------------------------------------------------- #
def test_what_a_categorical_model_refuses():
    problem = make_problem(40, 3, seed=2, side=5.0)
    data = categorical_data(problem)
    root = sites.SiteInput(data)
    make = lambda lik, size=3, variable="C", kernel=None: sm.SiteVGP(
        data, variable, lik, sites.SiteGP(root, size=size, kernel=kernel),
        options=md.GPOptions(verbose=False))
    # one latent to each category
    _raises(ValueError, lambda: make(lk.CategoricalGaussianIndicator(3), 2),
            "one latent to each category")
    _raises(ValueError, lambda: make(lk.CategoricalGaussianIndicator(4), 4),
            "has 3")
    # a size-3 leaf for a likelihood of one latent
    _raises(ValueError, lambda: make(lk.Bernoulli(), 3), "one latent")
    _raises(ValueError, lambda: make(lk.CategoricalGaussianIndicator(3),
                                     variable="C2"), "not a variable")
    # the other categorical likelihoods are not built
    _raises(NotImplementedError, lambda: make(
        lk.OrderedGaussianIndicator(3)), "step V4")
    _raises(ValueError, lambda: sites.SiteGP(root, size=0), "at least 1")
    _raises(ValueError, lambda: sites.SiteGP(root, size=2.5), "integer")
    # a second layer of several latents, or on them
    inner = sites.SiteGP(root, size=2)
    _raises(ValueError, lambda: sites.SiteGP(latent.Concatenate(root, inner)),
            "second layer")
    _raises(NotImplementedError, lambda: sites.SiteGP(
        latent.Concatenate(root, sites.SiteGP(root)), size=2), "second layer")
    # the kernel is not learned
    model = indicator_model(problem, n_near=20)
    _raises(NotImplementedError, lambda: model.train_full(1),
            "categorical")
    # and the likelihood's own sharpness is not read
    _raises(ValueError, lambda: make(
        lk.CategoricalGaussianIndicator(3, sharpness=2)), "sharpness")
    # a variable of another kind
    frame = pd.DataFrame({"X": problem["x"][:, 0], "Y": problem["x"][:, 1],
                          "V": np.arange(40.0)})
    other = geoml.data.PointData(frame, ["X", "Y"])
    other.add_continuous_variable("V", frame["V"].values)
    _raises(ValueError, lambda: sm.SiteVGP(
        other, "V", lk.CategoricalGaussianIndicator(3),
        sites.SiteGP(sites.SiteInput(other), size=3)), "categorical variable")


def test_global_fit_of_the_indicator():
    """`train_sites(method="vecchia")` on a categorical variable: each
    latent's fit converges with the bound never lower and a positive definite
    precision (negative site precisions allowed), and with every neighbour it
    is the dense fixed point of the sites."""
    problem = make_problem(100, 3, seed=2, kernel="matern32")
    model = indicator_model(problem, n_near=16, n_near_predict=32)
    assert model.train_sites(max_sweeps=500, method="vecchia")
    fit = model.site_fit
    assert fit["status"] == ["converged"] * 3
    for history in fit["history"]:
        assert np.all(np.diff(history) >= -1e-9 * (1 + np.abs(history[:-1])))
    model._global_posterior()
    # every neighbour: the sites are a fixed point under the dense posterior
    full = indicator_model(problem, n_near=99, n_near_predict=100)
    assert full.train_sites(max_sweeps=500, tolerance=1e-10,
                            method="vecchia")
    lam, eta = full.sites()
    k = _kernel("matern32", _dist(problem["x"], problem["x"]))
    k = k + 1e-9 * np.eye(len(k))
    for latent_number in range(3):
        cov = np.linalg.inv(np.linalg.inv(k) + np.diag(lam[:, latent_number]))
        m = cov @ eta[:, latent_number]
        _, lam_t, eta_t = full._global_terms(latent_number)(m, np.diag(cov))
        scale = 1 + np.abs(lam[:, latent_number]).max()
        assert np.abs(lam_t - lam[:, latent_number]).max() <= 1e-5 * scale
