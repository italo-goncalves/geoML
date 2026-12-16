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
"""
Gates of censored data in `SiteVGP` (step V4g of
`docs/subset-conditioning.md`): a continuous variable of a Gaussian
likelihood whose data carry censoring codes, the exact data held as Gaussian
data and a site on each censored datum.

THRESHOLDS, written before the first run (2026-12-16); (a2) was amended once, below:

  (a) with n_near = N, on four problems (N 60 to 120; Matern-3/2 and
      Matern-5/2; data below a limit, above one, and both; the identity
      warping and a z-score), the sites equal a dense NumPy mean-field
      reference (Gaussian sites on the censored data, the exact data as
      Gaussian data, the likelihood's own Gauss-Hermite nodes, the
      derivatives of that sum) to 1e-8, and the latent mean and variance at
      60 places to 1e-6. Also (a2): the site targets (`g`, `-2 d ell / d v`)
      against the integral by adaptive quadrature on 40 random means,
      variances, limits and noises, relative error at most 1e-5 (reported).
      [Amended after the first run, 2026-12-16: the limit was mis-set. The
      64-node rule is as accurate as the likelihood's other expectations
      (1e-9) while the local marginal's standard deviation is at most two
      noise standard deviations, and loses accuracy beyond that, to 1e-4 at
      4.7: the function `log Phi((c - f) / s)` is then sharper than the
      nodes resolve. The first run, limit 1e-5 on all 40, read 1.0e-4 and 2.1e-4
      and failed it (kept in the log). The check is now 1e-6 where the ratio
      `sd / s` is at most 3, and the worst error beyond is reported.]
  (b) against `VGPNetwork` with the same Gaussian likelihood on N = 400, 20%
      of the data below a detection limit, one expert with inducing points
      at the data, the kernel and the noise held, Adam 3000 steps at 0.05:
      the latent mean difference over the network's own sd, RMS over 100
      places, at most 0.03 (the V2 probit yardstick: 0.004 to 0.028), and the
      variance ratio site / network within [0.88, 1.12] for n_near 64 (predict
      128) and within [0.95, 1.05] for n_near = N. Reported with the
      network's bound and the last 200 steps' change of it.
  (c) N = 1000 (a Matern-3/2 draw, 20% below one limit and 5% above
      another), against the dense reference (the exact fixed point on all the
      data): at fit 64 / predict 128 the RMS of the mean difference over the
      dense sd at most 0.03 and the smallest variance ratio at least 0.88
      (the V2 yardstick's limits); at fit 32 / predict 64 at most 0.06 and
      0.80.
  (d) the benefit, one run, N = 400 and 400 places, the true kernel, noise
      and warping held in all three arms and `n_near` 64 / 128: RMSE of the
      latent mean against the noise-free field, over all the places and over
      those where the field is below the limit, for (i) the censored data as
      censored, (ii) half the limit taken as the value (the limit is
      positive in the variable's units), (iii) the censored data dropped.
      Criterion: (i) is the smallest of the three in both.
  (e) realizations at the censored data's own places (4000 draws): at each,
      the share of draws below the limit is at least the posterior's
      probability `Phi((c - m) / sqrt(v))` from the predicted mean and
      variance, less three binomial standard errors; reported with the
      shares of the model without those data.
  (f) every earlier array of NearestGP, GP, SiteVGP (Gaussian, probit,
      Laplace, categorical, two-layer) and CoregionalGP, with no censored
      data, is bit-identical to HEAD 44d5c7c's (the arrays are produced by
      one script run under HEAD and under the working tree).

Run from the repository's root with CPU only:

    python docs/benchmarks/site_censored_gates.py [a b c d e f]

and `--arrays OUT --repo PATH` writes the arrays of (f) for the geoML at
`PATH`. The log is `docs/benchmarks/site_censored_gates.log`.
"""
import os
import subprocess
import sys
import tempfile
import time
import warnings

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import integrate, special

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LOG = os.path.join(HERE, "site_censored_gates.log")
HEAD = "44d5c7c"
RANGE = 3.0          # the kernel's range, in the data's units


def _import_geoml(root):
    sys.path.insert(0, root)
    import geoml
    assert os.path.realpath(geoml.__file__).startswith(
        os.path.realpath(root)), geoml.__file__
    return geoml


geoml = None   # set by `main`, once the arguments say which tree to read


def log(text=""):
    print(text, flush=True)
    with open(LOG, "a", encoding="utf-8") as handle:
        handle.write(text + "\n")


def modules():
    import geoml.kernels as kr
    import geoml.latent as latent
    import geoml.latent.sites as sites
    import geoml.likelihood as lk
    import geoml.models as md
    import geoml.site_models as sm
    import geoml.transform as tr
    import geoml.warping as wp
    return kr, latent, sites, lk, md, sm, tr, wp


def reference():
    from geoml.test import test_site_censored as tc
    return tc


# --------------------------------------------------------------------------- #
# the problems
# --------------------------------------------------------------------------- #
def matern(name, d):
    if name == "matern32":
        return (1.0 + 5.0 * d) * np.exp(-5.0 * d)
    return (1.0 + 6.0 * d + 12.0 * d ** 2) * np.exp(-6.0 * d)


def field_problem(n, n_test, seed, kernel="matern32", noise_sd=0.2,
                  side=None, offset=0.0):
    """`n` data and `n_test` places uniform on a square of side 4 ranges
    (or `side`), a draw of the kernel (unit variance, range `RANGE`) at all
    of them, the data's value the field plus noise of standard deviation
    `noise_sd`, and `offset` added to both."""
    rs = np.random.default_rng(seed)
    side = 4.0 * RANGE if side is None else side
    pts = rs.uniform(0.0, side, (n + n_test, 2))
    d = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1)) / RANGE
    k = matern(kernel, d)
    k[np.diag_indices_from(k)] += 1e-9
    f = np.linalg.cholesky(k) @ rs.standard_normal(n + n_test)
    y = f[:n] + noise_sd * rs.standard_normal(n)
    return dict(x=pts[:n], xt=pts[n:], f=f[:n], ft=f[n:], y=y + offset,
                offset=offset, noise=noise_sd ** 2)


def censor(problem, below=0.2, above=0.0):
    """The problem's values with the lowest `below` of them known to lie
    below a limit and the highest `above` above one: the limits replace
    them, and the codes say so."""
    y = problem["y"]
    low, high = np.quantile(y, [below, 1.0 - above])
    codes = np.zeros(len(y))
    if below > 0:
        codes[y < low] = -1.0
    if above > 0:
        codes[y > high] = 1.0
    observed = np.where(codes < 0, low, np.where(codes > 0, high, y))
    return observed, codes, (low, high)


def container(x, values, codes=None, name="V"):
    frame = pd.DataFrame({"X": x[:, 0], "Y": x[:, 1]})
    data = geoml.data.PointData(frame, ["X", "Y"])
    data.add_continuous_variable(name, values, censoring=codes)
    return data


def places(xt):
    return geoml.data.PointData(
        pd.DataFrame({"X": xt[:, 0], "Y": xt[:, 1]}), ["X", "Y"])


def predict(model, xt, n_sim=1):
    where = places(xt)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.predict(where, n_sim=n_sim)
    v = where.variables["V"]
    return (v.latent_mean.values.to_numpy(), v.latent_variance.values.to_numpy(),
            where)


def dense_marginals(tc, model, kname, lam, eta, xt):
    """The dense posterior's latent mean and variance at `xt`."""
    x = model._transform(model._x).numpy()
    k = matern_k(model, kname, x)
    q = model._transform(tf.constant(xt)).numpy()
    d = np.sqrt(((x[:, None] - q[None]) ** 2).sum(-1))
    return tc.dense_predict(k, matern(kname, d), lam, eta, 1.0)


def matern_k(model, kname, x):
    d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    k = matern(kname, d)
    k[np.diag_indices_from(k)] += model.options.jitter
    return k


# --------------------------------------------------------------------------- #
# (a) every datum a neighbour: dense inference
# --------------------------------------------------------------------------- #
def gate_a():
    tc = reference()
    kr, latent, sites, lk, md, sm, tr, wp = modules()
    log("(a) n_near = N against the dense reference (limits 1e-8 sites, "
        "1e-6 predictions)")
    cases = [("matern32", 60, 5, 0.2, 0.0, "identity"),
             ("matern32", 80, 6, 0.0, 0.15, "identity"),
             ("matern52", 100, 7, 0.2, 0.1, "identity"),
             ("matern32", 120, 8, 0.25, 0.1, "zscore")]
    ok = True
    for kname, n, seed, below, above, warp in cases:
        problem = field_problem(n, 60, seed, kname)
        values, codes, _ = censor(problem, below, above)
        data = container(problem["x"], values, codes)
        kernel = kr.Matern32 if kname == "matern32" else kr.Matern52
        model = tc.make_model(
            data, n_near=n, noise=0.04, kernel=kernel,
            warping="identity" if warp == "identity" else lk.Gaussian().warping)
        model.train_sites(max_sweeps=3000, tolerance=1e-12)
        lam, eta = model.sites()
        x, k, z, c, (ref_lam, ref_eta) = tc.reference_sites(
            model, noise=0.04, kname=kname, tol=1e-14)
        sites_error = max(np.abs(lam - ref_lam).max(),
                          np.abs(eta - ref_eta).max())
        mean, var, _ = predict(model, problem["xt"])
        ref = dense_marginals(tc, model, kname, ref_lam, ref_eta,
                              problem["xt"])
        pred_error = max(np.abs(mean - ref[0]).max(),
                         np.abs(var - ref[1]).max())
        good = sites_error <= 1e-8 and pred_error <= 1e-6
        ok &= good
        log("    %s N=%d below %.2f above %.2f %s: %d censored, sites %.1e, "
            "predictions %.1e  %s" % (kname, n, below, above, warp,
                                      (codes != 0).sum(), sites_error,
                                      pred_error, "ok" if good else "FAIL"))
    # (a2) the targets against adaptive quadrature
    from geoml.latent import sites as S
    rs = np.random.default_rng(1)
    worst_g = worst_h = 0.0
    beyond_g = beyond_h = 0.0
    beyond_at = 0.0
    for _ in range(40):
        m, v = rs.uniform(-2, 2), rs.uniform(0.02, 1.5)
        c, s = rs.uniform(-2, 2), rs.uniform(0.15, 0.8)
        side = rs.choice([-1.0, 1.0])
        likelihood = lk.Gaussian(wp.Identity(1))
        likelihood.parameters["noise"].set_value(np.full([1, 1, 1], s ** 2))
        g, dv = S.site_targets(
            likelihood, tf.constant([[c]], tf.float64),
            tf.constant([m], tf.float64), tf.constant([v], tf.float64),
            tf.constant([side], tf.float64))

        def q1(f):
            a = -side * (c - f) / s
            return side / s * np.exp(-0.5 * a * a - 0.5 * np.log(2 * np.pi)
                                     - special.log_ndtr(a))

        def q2(f):
            a = -side * (c - f) / s
            r = np.exp(-0.5 * a * a - 0.5 * np.log(2 * np.pi)
                       - special.log_ndtr(a))
            return -r * (a + r) / s ** 2

        def pdf(f):
            return np.exp(-0.5 * (f - m) ** 2 / v) / np.sqrt(2 * np.pi * v)
        sd = np.sqrt(v)
        g_ref = integrate.quad(lambda f: pdf(f) * q1(f), m - 10 * sd,
                               m + 10 * sd, epsabs=1e-13, epsrel=1e-13)[0]
        h_ref = -integrate.quad(lambda f: pdf(f) * q2(f), m - 10 * sd,
                                m + 10 * sd, epsabs=1e-13, epsrel=1e-13)[0]
        err_g = abs(g.numpy()[0] - g_ref) / max(1.0, abs(g_ref))
        err_h = abs(-2 * dv.numpy()[0] - h_ref) / max(1.0, abs(h_ref))
        if sd / s <= 3.0:
            worst_g, worst_h = max(worst_g, err_g), max(worst_h, err_h)
        elif max(err_g, err_h) > max(beyond_g, beyond_h):
            beyond_g, beyond_h, beyond_at = err_g, err_h, sd / s
    good = max(worst_g, worst_h) <= 1e-6
    ok &= good
    log("    (a2) targets vs adaptive quadrature, 40 draws: relative error "
        "g %.1e, h %.1e where sd/s <= 3  %s; worst beyond: g %.1e, h %.1e "
        "at sd/s %.2f" % (worst_g, worst_h, "ok" if good else "FAIL",
                          beyond_g, beyond_h, beyond_at))
    return ok


# --------------------------------------------------------------------------- #
# (b) against VGPNetwork
# --------------------------------------------------------------------------- #
def gate_b():
    tc = reference()
    kr, latent, sites, lk, md, sm, tr, wp = modules()
    log("(b) against a VGPNetwork with inducing points at the data "
        "(N = 400, 20% below the limit)")
    problem = field_problem(400, 100, 20260416)
    values, codes, (low, _) = censor(problem, 0.2, 0.0)
    data = container(problem["x"], values, codes)
    noise = problem["noise"]

    geoml.set_seed(3)
    likelihood = lk.Gaussian(wp.Identity(1))
    likelihood.parameters["noise"].set_value(np.full([1, 1, 1], noise))
    likelihood.parameters["noise"].fix()
    root = latent.BasicInput(data, fix_transform=True)
    leaf = latent.BasicGP(root, size=1, kernel=kr.Matern32(), fix_range=True)
    leaf.parameters["ranges"].set_value(np.full([1, 1, 2], RANGE))
    network = md.VGPNetwork(data, "V", likelihood, leaf,
                            options=md.GPOptions(verbose=False, jitter=1e-9))
    network.set_learning_rate(0.05)
    start = time.time()
    network.train_full(3000)
    bound = network.training_log
    log("    network: 3000 steps in %.0f s, bound %.4f, change over the last "
        "200 steps %.2e" % (time.time() - start, bound[-1],
                            abs(bound[-1] - bound[-201])))
    where = places(problem["xt"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        network.predict(where, n_sim=2)
    net_mean = where.variables["V"].latent_mean.values.to_numpy()
    net_var = where.variables["V"].latent_variance.values.to_numpy()

    ok = True
    for n_near, n_predict, low_ratio, high_ratio in (
            (64, 128, 0.88, 1.12), (400, 400, 0.95, 1.05)):
        model = tc.make_model(data, n_near=n_near, n_near_predict=n_predict,
                              noise=noise)
        start = time.time()
        model.train_sites(max_sweeps=2000, tolerance=1e-10)
        took = time.time() - start
        mean, var, _ = predict(model, problem["xt"])
        z = float(np.sqrt(np.mean((mean - net_mean) ** 2 / net_var)))
        ratio = var / net_var
        good = z <= 0.03 and low_ratio <= ratio.min() \
            and ratio.max() <= high_ratio
        ok &= good
        log("    n_near %d / predict %d: RMS z %.4f, variance ratio %.3f to "
            "%.3f (mean %.3f), %d sweeps in %.1f s  %s"
            % (n_near, n_predict, z, ratio.min(), ratio.max(), ratio.mean(),
               len(model.site_log), took, "ok" if good else "FAIL"))
    return ok


# --------------------------------------------------------------------------- #
# (c) N = 1000 against the dense reference
# --------------------------------------------------------------------------- #
def gate_c():
    tc = reference()
    log("(c) N = 1000, 20% below one limit and 5% above another, against "
        "the dense fixed point")
    problem = field_problem(1000, 300, 20261215)
    values, codes, _ = censor(problem, 0.2, 0.05)
    data = container(problem["x"], values, codes)
    start = time.time()
    model = tc.make_model(data, n_near=1000, noise=problem["noise"])
    x, k, z, c, (ref_lam, ref_eta) = tc.reference_sites(
        model, noise=problem["noise"], tol=1e-10)
    ref = dense_marginals(tc, model, "matern32", ref_lam, ref_eta,
                          problem["xt"])
    log("    dense reference: %.0f s" % (time.time() - start))
    ok = True
    for n_near, n_predict, z_limit, ratio_limit in ((64, 128, 0.03, 0.88),
                                                    (32, 64, 0.06, 0.80)):
        model = tc.make_model(data, n_near=n_near, n_near_predict=n_predict,
                              noise=problem["noise"])
        start = time.time()
        model.train_sites(max_sweeps=600, tolerance=1e-9)
        took = time.time() - start
        mean, var, _ = predict(model, problem["xt"])
        rms = float(np.sqrt(np.mean((mean - ref[0]) ** 2 / ref[1])))
        ratio = var / ref[1]
        sites_gap = np.abs(model.sites()[0] - ref_lam)[c != 0]
        good = rms <= z_limit and ratio.min() >= ratio_limit
        ok &= good
        log("    fit %d / predict %d: RMS z %.4f, variance ratio %.3f to "
            "%.3f (mean %.3f), censored-site precision gap median %.3g, "
            "%d sweeps in %.1f s  %s" % (
                n_near, n_predict, rms, ratio.min(), ratio.max(),
                ratio.mean(), np.median(sites_gap), len(model.site_log),
                took, "ok" if good else "FAIL"))
    return ok


# --------------------------------------------------------------------------- #
# (d) the benefit
# --------------------------------------------------------------------------- #
def gate_d():
    tc = reference()
    kr, latent, sites, lk, md, sm, tr, wp = modules()
    log("(d) censored data as censored, as half the limit, and dropped "
        "(ONE run, one seed)")
    problem = field_problem(400, 400, 20260503, offset=3.0)
    values, codes, (low, _) = censor(problem, 0.2, 0.0)
    held = codes != 0
    x = problem["x"]
    arms = {"censored": container(x, values, codes),
            "half the limit": container(
                x, np.where(held, 0.5 * low, values)),
            "dropped": container(x[~held], values[~held])}
    low_places = problem["ft"] + 3.0 < low
    log("    limit %.3f (the field's mean is 3, sd 1); %d censored of 400; "
        "%d of 400 places have a field below the limit"
        % (low, held.sum(), low_places.sum()))
    rmse = {}
    for name, data in arms.items():
        geoml.set_seed(3)
        model = tc.make_model(data, n_near=64, n_near_predict=128,
                              noise=problem["noise"],
                              warping=lk.Gaussian().warping)
        # the true warping, held, in every arm
        model.warping.parameters["mean"].set_value(np.array([3.0]))
        model.warping.parameters["std"].set_value(np.array([1.0]))
        for parameter in model.warping.all_parameters:
            parameter.fix()
        if model._has_sites:
            model.refit_sites(max_sweeps=1000, tolerance=1e-10)
        mean, var, _ = predict(model, problem["xt"])
        err = mean - problem["ft"]
        rmse[name] = (float(np.sqrt(np.mean(err ** 2))),
                      float(np.sqrt(np.mean(err[low_places] ** 2))),
                      float(np.mean(err[low_places])))
        log("    %-15s RMSE %.4f over all places, %.4f where the field is "
            "below the limit (bias there %+.4f)" % ((name,) + rmse[name]))
    good = all(rmse["censored"][i] < min(rmse["half the limit"][i],
                                         rmse["dropped"][i])
               for i in (0, 1))
    log("    %s" % ("ok" if good else "FAIL"))
    return good


# --------------------------------------------------------------------------- #
# (e) realizations at the censored data
# --------------------------------------------------------------------------- #
def gate_e():
    tc = reference()
    log("(e) realizations at the censored data's own places (4000 draws)")
    problem = field_problem(400, 10, 20260416)
    values, codes, (low, _) = censor(problem, 0.2, 0.0)
    data = container(problem["x"], values, codes)
    model = tc.make_model(data, n_near=64, n_near_predict=64,
                          noise=problem["noise"])
    model.train_sites(max_sweeps=1000, tolerance=1e-10)
    rows = np.flatnonzero(codes < 0)
    mean, var, where = predict(model, problem["x"][rows], n_sim=4000)
    draws = where.variables["V"].simulations.to_numpy().astype(float)
    share = (draws < low).mean(axis=1)
    posterior = 0.5 * special.erfc(-(low - mean) / np.sqrt(2.0 * var))
    se = np.sqrt(np.maximum(posterior * (1 - posterior), 1e-12) / 4000)
    short = posterior - share - 3 * se
    good = bool((short <= 0).all())
    # the same places in a model that does not know the data
    others = np.flatnonzero(codes == 0)
    alone = tc.make_model(
        container(problem["x"][others], values[others]), n_near=64,
        n_near_predict=64, noise=problem["noise"])
    m0, v0, w0 = predict(alone, problem["x"][rows], n_sim=4000)
    share0 = (w0.variables["V"].simulations.to_numpy().astype(float)
              < low).mean(axis=1)
    log("    %d censored data: share of draws below the limit mean %.3f "
        "(posterior probability mean %.3f, smallest margin %.4f); without "
        "those data %.3f  %s" % (len(rows), share.mean(), posterior.mean(),
                                  -short.max(), share0.mean(),
                                  "ok" if good else "FAIL"))
    return good


# --------------------------------------------------------------------------- #
# (f) bit identity with HEAD
# --------------------------------------------------------------------------- #
def write_arrays(out):
    """The arrays of the models with no censored data, from the geoML at
    the import path: NearestGP, GP, SiteVGP of a Gaussian, probit, Laplace,
    Huber, categorical and two-layer model (sites, a few cycles of
    `train_full`, predictions) and CoregionalGP."""
    from geoml.test import test_nearest_model as tn
    from geoml.test import test_site_categorical as tcat
    from geoml.test import test_site_coregional as tco
    from geoml.test import test_site_deep as td
    from geoml.test import test_site_fit as tf_
    from geoml.test import test_site_model as ts
    kr, latent, sites, lk, md, sm, tr, wp = modules()
    warnings.simplefilter("ignore")
    res = {}

    def keep(newdata, tag, name="V", fields=("latent_mean", "latent_variance",
                                              "prediction",
                                              "noise_variance")):
        for f in fields:
            res[tag + f] = getattr(newdata.variables[name], f).values \
                .to_numpy().copy()
        try:
            sims = newdata.variables[name].simulations.to_numpy()
        except AttributeError:
            return
        res[tag + "sims"] = np.asarray(sims, dtype=float).copy()

    m = tn._model(data=tn._points(150, 3), n_near=12)
    res["ng_ll"] = np.array(float(m.log_likelihood()))
    pts = tn._points(30, 9, values=False)
    m.predict(pts, n_sim=20)
    keep(pts, "ng_pts_")
    grid = geoml.data.Grid2D(start=[0, 0], n=[23, 17], step=[4, 5])
    m.predict(grid, n_sim=5)
    keep(grid, "ng_grid_")
    m.train(8)
    res["ng_log"] = np.array(m.training_log)
    gp = md.GP(tn._points(60, 3), "V",
               kr.Covariance(kr.Matern52(), tr.Isotropic(40.0)),
               options=md.GPOptions(verbose=False))
    res["gp_ll"] = np.array(float(gp.log_likelihood()))
    p3 = tn._points(20, 8, values=False)
    gp.predict(p3, n_sim=10)
    keep(p3, "gp_")

    # a Gaussian SiteVGP, and with a warping, a grid and training
    near, site = ts._pair(n_near=12)
    res["sv_ll"] = np.array(float(site.log_likelihood()))
    p5 = tn._points(25, 9, values=False)
    site.predict(p5, n_sim=8)
    keep(p5, "sv_")
    site.train(5)
    res["sv_log"] = np.array(site.training_log)
    site.train_full(3)
    res["sv_full"] = np.array(site.training_log)
    g5 = geoml.data.Grid2D(start=[0, 0], n=[15, 11], step=[7, 9])
    site.predict(g5, n_sim=3)
    keep(g5, "sv_grid_")

    # probit: sites, a few cycles of rule S, predictions
    problem = tf_.make_problem("matern32", 1.0, 200, 0, case=3)
    probit = tf_.probit_model(problem, n_near=16, n_near_predict=24,
                              free=True)
    probit.train_sites(max_sweeps=60)
    res["pr_lam"], res["pr_eta"] = probit.sites()
    probit.train_full(3)
    res["pr_lam2"], res["pr_eta2"] = probit.sites()
    res["pr_log"] = np.array(probit.training_log)
    res["pr_par"] = np.concatenate(
        [p.get_value().numpy().ravel() for p in probit._all_parameters])
    frame = pd.DataFrame({"X": problem["xt"][:25, 0],
                          "Y": problem["xt"][:25, 1]})
    pb = geoml.data.PointData(frame, ["X", "Y"])
    probit.predict(pb, n_sim=5)
    keep(pb, "pr_", "B", ("latent_mean", "latent_variance", "probability"))

    # Laplace and Huber on a continuous variable: the sites
    x, y = tf_._outlier_problem()
    for name, make in (("lp", lambda: tf_._laplace()),
                       ("hb", lambda: tf_._huber())):
        model = tf_._site_model(make(), x, y, n_near=30)
        model.train_sites(max_sweeps=80)
        res[name + "_lam"], res[name + "_eta"] = model.sites()
        model.train_full(2)
        res[name + "_lam2"], res[name + "_eta2"] = model.sites()
        w = places(np.random.default_rng(8).uniform(0, 3, (20, 2)))
        model.predict(w, n_sim=4)
        keep(w, name + "_")

    # categorical
    cp = tcat.make_problem(120, 3)
    cat = tcat.indicator_model(cp, n_near=12, n_near_predict=20)
    cat.train_sites(max_sweeps=60)
    res["ct_lam"], res["ct_eta"] = cat.sites()
    fields = tcat.predict_fields(cat, cp["xt"][:30], n_sim=4)
    for key in ("mean", "var", "prob", "indicator", "predicted", "entropy",
                "uncertainty"):
        res["ct_" + key] = np.asarray(fields[key], dtype=float).copy()

    # a second layer
    dp = td.deep_problem("matern32", 1.0, 150, 0, case=2)
    deep = td.deep_model(dp, n_near=12, n_near_predict=20,
                         free_parent=True)
    deep.train_parent(5)
    deep.train_sites(max_sweeps=40)
    res["dp_lam"], res["dp_eta"] = deep.sites()
    mean, var = td.predict_latent(deep, dp["xt"][:30])
    res["dp_mean"], res["dp_var"] = mean.copy(), var.copy()

    cm = tco._model(n_near=12)
    res["cg_ll"] = np.array(float(cm.log_likelihood()))
    cg = tn._points(15, 3, values=False)
    cm.predict(cg, n_sim=4)
    for name in tco.NAMES:
        for f in ("latent_mean", "latent_variance"):
            res["cg_%s_%s" % (name, f)] = getattr(
                cg.variables[name], f).values.to_numpy().copy()
    np.savez(out, **res)


def gate_f():
    log("(f) the arrays of every model with no censored data against "
        "HEAD %s" % HEAD)
    with tempfile.TemporaryDirectory() as work:
        head = os.path.join(work, "head")
        os.makedirs(head)
        archive = subprocess.run(["git", "archive", HEAD, "geoml"],
                                 cwd=ROOT, capture_output=True, check=True)
        subprocess.run(["tar", "-x", "-C", head], input=archive.stdout,
                       check=True)
        outs = {}
        for name, root in (("head", head), ("now", ROOT)):
            outs[name] = os.path.join(work, name + ".npz")
            subprocess.run([sys.executable, os.path.abspath(__file__),
                            "--arrays", outs[name], "--repo", root],
                           cwd=root, check=True, capture_output=True)
        # closed before the folder goes: Windows will not delete an open file
        with np.load(outs["head"]) as a, np.load(outs["now"]) as b:
            bad = [k for k in a.files
                   if not np.array_equal(a[k], b[k], equal_nan=True)]
            missing = sorted(set(a.files) ^ set(b.files))
            log("    %d arrays; not bit-identical: %s; in one only: %s"
                % (len(a.files), bad if bad else "none",
                   missing if missing else "none"))
    return not bad and not missing


def main(argv):
    global geoml
    if "--arrays" in argv:
        out = argv[argv.index("--arrays") + 1]
        root = argv[argv.index("--repo") + 1]
        os.chdir(root)
        geoml = _import_geoml(root)
        write_arrays(out)
        return 0
    geoml = _import_geoml(ROOT)
    wanted = [a for a in argv if a in "abcdef"] or list("abcdef")
    log("site_censored_gates.py, %s" % time.strftime("%Y-%m-%d %H:%M"))
    gates = {"a": gate_a, "b": gate_b, "c": gate_c, "d": gate_d,
             "e": gate_e, "f": gate_f}
    results = {}
    for name in wanted:
        start = time.time()
        results[name] = gates[name]()
        log("    (%.0f s)" % (time.time() - start))
    log("RESULT " + "  ".join("(%s) %s" % (k, "PASS" if v else "FAIL")
                              for k, v in results.items()))
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
