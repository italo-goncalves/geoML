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
Gates of the data kinds on the exact nearest-data path (step V4f of
`docs/subset-conditioning.md`): directional data and data with a support in
`models.NearestGP`.

THRESHOLDS, written before the first run (2026-12-16) and not changed after:

  (a) all the data in the neighbourhood, with directional data, against
      `GP` with the same data and parameters, 2-D and 3-D: log likelihood
      to 1e-8, every prediction field and every realization to 1e-6.
  (b) the same with data that have a support, against a dense NumPy
      reference (`GP` has no support): the covariance is the weighted sum of
      the expected kernel over the support points, the Gaussian kernel's in
      its closed form and the Matern's in the mixture of Gaussians the
      network fits to it; log likelihood 1e-8, fields 1e-6.
  (c) a structural problem (N = 1000 values and 200 slopes, 3-D, fixed
      seed), at n_near 32 and 64, against the dense `GP` at the dense
      model's maximum-likelihood parameters: the RMS of the difference of
      the predictive sd over the dense sd's mean at most 0.10 (n_near 32)
      and 0.05 (64); the mean of the variance ratio nearest / dense within
      [0.90, 1.15] and [0.95, 1.10].
  (d) realizations, 2000 draws: the empirical mean within 4.0 standard
      errors of the posterior mean at every one of 30 places, the variance
      ratio within [0.88, 1.12]; the directional derivative of the draws
      at the slope data within 2e-3 of the datum (slopes carry no noise);
      with a support, Gaussian kernel and no noise to speak of, the
      average of the draws over a datum's support points within 1e-3 of the
      datum. [Amended after the first run, 2026-12-16: that limit was
      mis-set. A draw carries one noise draw per datum, so the average
      differs from the datum by that datum's noise draw, whose standard
      deviation is 1e-3 at the noise's lower bound of 1e-6; the first run
      read 7.9e-3, 3.3 standard deviations in 600 values. The check is now
      on the difference in units of the noise's standard deviation: its
      spread within [0.85, 1.15] and the mean over the draws within 4
      standard errors of zero. The first run's figure is kept in the log.
      Amended again in the second run: 40 data of the Gaussian kernel have
      a covariance `Kbar` with eigenvalues below the noise, so a draw's
      average is the posterior mean of the average (`Kbar (Kbar + s2)^-1
      y`), not the datum, with a systematic gap of 6e-3 that no number of
      draws removes; the check is against that, and against the datum on 8
      well-conditioned data.]
  (c, e) [The first problem of (c) and (e), an analytic field of wavelength
      about 300 in a box of 200, had a degenerate dense maximum likelihood
      (range 2400, amplitude 900) and was replaced before any result of the
      replacement was seen: the field is now one draw of a Matern52 process
      of range 50 and unit variance over the values and the slopes jointly,
      values with noise of standard deviation 0.2.]
  (e) training from one start recovers the dense maximum-likelihood range,
      amplitude and noise of the problem of (c): range and amplitude within
      10%, noise within 25%.
  (f) every earlier array of NearestGP, GP, SiteVGP and CoregionalGP with
      none of these kinds is bit-identical to HEAD 6622cac's (the `arrays`
      below, produced by one script run under HEAD and under the working
      tree).

Run from the repository's root with CPU only:

    python docs/benchmarks/nearest_data_kinds_gates.py [a b c d e f]

and `--arrays OUT --repo PATH` writes the arrays of (f) for the geoML at
`PATH`. The log is `docs/benchmarks/nearest_data_kinds_gates.log`.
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
from scipy import optimize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LOG = os.path.join(HERE, "nearest_data_kinds_gates.log")
HEAD = "6622cac"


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
    import geoml.models as md
    import geoml.transform as tr
    import geoml.warping as wp
    return kr, md, tr, wp


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def field(x):
    """A smooth 3-D field of unit scale and its gradient `[n, 3]`."""
    a, b, c = x[:, 0], x[:, 1], x[:, 2]
    f = np.sin(a / 60) + np.cos(b / 50) + 0.6 * np.sin((c + a) / 45)
    grad = np.stack([np.cos(a / 60) / 60 + 0.6 * np.cos((c + a) / 45) / 45,
                     -np.sin(b / 50) / 50,
                     0.6 * np.cos((c + a) / 45) / 45], axis=1)
    return f, grad


def box(n, seed, dim, size=(200.0, 200.0, 100.0)):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 1, (n, dim)) * np.array(size[:dim])


def values(x, seed, noise=0.2):
    rng = np.random.default_rng(seed)
    return field(np.c_[x, np.zeros((len(x), 3 - x.shape[1]))])[0] \
        + noise * rng.normal(size=len(x))


def point_data(x, y):
    names = list("XYZ")[:x.shape[1]]
    df = pd.DataFrame(x, columns=names)
    data = geoml.data.PointData(df, names)
    data.add_continuous_variable("V", y)
    return data


def slope_data(x, seed):
    """Directional data at `x`: a unit direction each and the field's slope
    along it, exactly."""
    rng = np.random.default_rng(seed)
    d = rng.normal(size=x.shape)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    pad = np.c_[x, np.zeros((len(x), 3 - x.shape[1]))]
    slope = (field(pad)[1][:, :x.shape[1]] * d).sum(axis=1)
    names = list("XYZ")[:x.shape[1]]
    df = pd.DataFrame(np.c_[x, d], columns=names + ["d" + n for n in names])
    data = geoml.data.DirectionalData(df, names, ["d" + n for n in names])
    data.add_continuous_variable("V", slope)
    return data


def models_pair(dim, n_values, n_slopes, n_near, seed=3, kernel="Matern52",
                scale=False):
    """A `GP` and a `NearestGP` of the same data and parameters."""
    kr, md, tr, wp = modules()
    x = box(n_values, seed, dim)
    data = point_data(x, values(x, seed + 1))
    slopes = slope_data(box(n_slopes, seed + 2, dim), seed + 3)

    def covariance():
        base = kr.Covariance(getattr(kr, kernel)(), tr.Isotropic(60.0))
        return kr.Scale(base) if scale else base
    options = md.GPOptions(verbose=False, jitter=1e-12)
    dense = md.GP(data, "V", covariance(), warping=wp.Identity(1),
                  directional_data=slopes, options=options)
    near = md.NearestGP(data, "V", covariance(), n_near=n_near,
                        directional_data=slopes, options=options)
    for model in (dense, near):
        model.parameters["noise"].set_value(0.2)
    return dense, near, data, slopes


def fields(newdata, name="V"):
    return {f: getattr(newdata.variables[name], f).values.to_numpy().copy()
            for f in ("latent_mean", "latent_variance", "prediction",
                      "noise_variance")}


# --------------------------------------------------------------------------- #
# (a) directional data, every datum in the neighbourhood
# --------------------------------------------------------------------------- #
def gate_a():
    log("(a) directional data: NearestGP with every datum in the "
        "neighbourhood against GP")
    worst = {"ll": 0.0, "field": 0.0, "sims": 0.0}
    for dim, n_values, n_slopes in ((2, 70, 12), (3, 70, 12)):
        for kernel in ("Matern52", "Matern32", "Gaussian"):
            dense, near, data, _ = models_pair(
                dim, n_values, n_slopes, n_values + n_slopes, kernel=kernel)
            gap = abs(float(dense.log_likelihood(1e-12))
                      - float(near.log_likelihood()))
            where = box(25, 11, dim)
            a = point_data(where, np.zeros(25))
            b = point_data(where, np.zeros(25))
            dense.predict(a, n_sim=5)
            near.predict(b, n_sim=5)
            fa, fb = fields(a), fields(b)
            field_gap = max(np.abs(fa[k] - fb[k]).max() for k in fa)
            sims = np.abs(np.asarray(a.variables["V"].simulations.to_numpy())
                          - np.asarray(b.variables["V"].simulations.to_numpy())
                          ).max()
            log("    %dD %-8s N=%d+%d: |dll| %.2e  fields %.2e  "
                "realizations %.2e" % (dim, kernel, n_values, n_slopes, gap,
                                       field_gap, sims))
            worst["ll"] = max(worst["ll"], gap)
            worst["field"] = max(worst["field"], field_gap)
            worst["sims"] = max(worst["sims"], sims)
    ok = worst["ll"] < 1e-8 and worst["field"] < 1e-6 and worst["sims"] < 1e-6
    log("    worst: ll %.2e (1e-8)  fields %.2e (1e-6)  realizations %.2e "
        "(1e-6)  -> %s" % (worst["ll"], worst["field"], worst["sims"],
                           "PASS" if ok else "FAIL"))
    return ok


# --------------------------------------------------------------------------- #
# (b) support
# --------------------------------------------------------------------------- #
def mixture(kernel):
    import geoml.kernels as kr
    import geoml.latent.network as nw
    if isinstance(kernel, kr.Gaussian):
        return np.array([3.0]), np.array([1.0])
    rates, weights = nw._KERNEL_MIXTURES[type(kernel)]
    return np.array(rates), np.array(weights)


def expected(kernel, scale, pa, va, pb, vb):
    """The expected kernel between balls `pa` `[n, d]` of variance `va` `[n]`
    and `pb` `[m, d]` of `vb`, distances in `scale`: each Gaussian
    `exp(-w d^2)` of the kernel's mixture integrates to
    `(1 + 2 w v)^(-d/2) exp(-w d^2 / (1 + 2 w v))` per coordinate."""
    rates, weights = mixture(kernel)
    d2 = ((pa[:, None, :] - pb[None, :, :]) / scale) ** 2
    v = np.broadcast_to((va[:, None, None] + vb[None, :, None]) / scale ** 2,
                        d2.shape)
    total = 0.0
    for rate, weight in zip(rates, weights):
        total = total + weight * np.prod((1 + 2 * rate * v) ** -0.5, axis=-1) \
            * np.exp(-rate * (d2 / (1 + 2 * rate * v)).sum(-1))
    return total


def dense_support(kernel, scale, x, off, w, ext, noise, y, where):
    """The exact posterior of the data that average the field over their
    support points, in NumPy: log likelihood, and mean and variance at
    `where`, noise included."""
    n, m, d = off.shape
    pts = (x[:, None, :] + off).reshape(-1, d)
    e = ext.reshape(-1)
    full = expected(kernel, scale, pts, e, pts, e).reshape(n, m, n, m)
    cov = np.einsum("ipjq,ip,jq->ij", full, w, w) + noise * np.eye(n)
    cov = cov + 1e-12 * np.diag(np.diag(cov))
    ll = -0.5 * y @ np.linalg.solve(cov, y) \
        - 0.5 * np.linalg.slogdet(cov)[1] - 0.5 * n * np.log(2 * np.pi)
    cross = expected(kernel, scale, where, np.zeros(len(where)), pts,
                     e).reshape(len(where), n, m)
    cross = np.einsum("sip,ip->si", cross, w)
    mean = cross @ np.linalg.solve(cov, y)
    var = 1 - np.einsum("si,si->s", cross, np.linalg.solve(cov, cross.T).T)
    return ll, mean, var + noise


def support_data(dim, n, m, seed, extent):
    rng = np.random.default_rng(seed)
    x = box(n, seed, dim)
    y = values(x, seed + 1)
    data = point_data(x, y)
    direction = rng.normal(size=(n, dim))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    length = rng.uniform(5, 30, n)
    frac = np.linspace(-0.5, 0.5, m) * (1 - 1 / m)
    off = direction[:, None, :] * length[:, None, None] * frac[None, :, None]
    w = np.full((n, m), 1.0 / m)
    ext = np.full((n, m), extent)
    data.set_support(off, w, ext)
    return data, x, y, off, w, ext


def gate_b():
    log("(b) data with a support: NearestGP with every datum in the "
        "neighbourhood against a dense NumPy reference (GP has no support)")
    kr, md, tr, wp = modules()
    worst_ll = worst_field = 0.0
    for dim in (2, 3):
        for kernel in ("Gaussian", "Matern32", "Matern52"):
            for extent in (0.0, 100.0):
                data, x, y, off, w, ext = support_data(dim, 40, 4, 5, extent)
                near = md.NearestGP(
                    data, "V", kr.Covariance(getattr(kr, kernel)(),
                                             tr.Isotropic(60.0)),
                    n_near=40, warping=wp.Identity(1),
                    options=md.GPOptions(verbose=False, jitter=1e-12))
                near.parameters["noise"].set_value(0.2)
                # the range the model holds (the transform's own bounds)
                z = near._transform(tf.constant(
                    np.r_[np.zeros((1, dim)), np.eye(dim)[:1]],
                    tf.float64)).numpy()
                scale = 1.0 / (z[1, 0] - z[0, 0])
                where = box(20, 9, dim)
                ll, mean, var = dense_support(
                    getattr(kr, kernel)(), scale, x, off, w, ext, 0.2, y,
                    where)
                newdata = point_data(where, np.zeros(20))
                near.predict(newdata)
                got = fields(newdata)
                gap = abs(float(near.log_likelihood()) - ll)
                fgap = max(np.abs(got["latent_mean"] - mean).max(),
                           np.abs(got["latent_variance"] - var).max())
                log("    %dD %-8s extent %.0f: |dll| %.2e  mean/variance "
                    "%.2e" % (dim, kernel, extent, gap, fgap))
                worst_ll, worst_field = max(worst_ll, gap), \
                    max(worst_field, fgap)
    ok = worst_ll < 1e-8 and worst_field < 1e-6
    log("    worst: ll %.2e (1e-8)  fields %.2e (1e-6)  -> %s"
        % (worst_ll, worst_field, "PASS" if ok else "FAIL"))
    return ok


# --------------------------------------------------------------------------- #
# (c) and (e): the structural problem
# --------------------------------------------------------------------------- #
_STRUCTURAL = {}


def structural_draw(n_values=1000, n_slopes=200, seed=7, range_=50.0,
                    noise_sd=0.2):
    """One draw of a Matern52 field of unit variance, range `range_`, over
    `n_values` places of the box and the slopes along a direction each at
    `n_slopes` others, jointly (the covariance with its derivatives, by the
    kernels' own methods); the values with noise of sd `noise_sd`."""
    kr, md, tr, wp = modules()
    rng = np.random.default_rng(seed)
    x, xd = box(n_values, seed, 3), box(n_slopes, seed + 2, 3)
    d = rng.normal(size=xd.shape)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    cov = kr.Covariance(kr.Matern52(), tr.Isotropic(range_))
    cov.set_limits(point_data(x, np.zeros(n_values)))
    tx, txd, td = (tf.constant(a, tf.float64) for a in (x, xd, d))
    c0 = cov.self_covariance_matrix(tx).numpy()
    c1 = cov.covariance_matrix_d1(tx, txd, td).numpy()
    c2 = cov.self_covariance_matrix_d2(txd, td).numpy()
    full = np.block([[c0, c1], [c1.T, c2]])
    full += 1e-9 * np.diag(np.diag(full))
    z = np.linalg.cholesky(full) @ rng.normal(size=len(full))
    y = z[:n_values] + noise_sd * rng.normal(size=n_values)
    names = ["X", "Y", "Z"]
    df = pd.DataFrame(np.c_[xd, d], columns=names + ["dX", "dY", "dZ"])
    slopes = geoml.data.DirectionalData(df, names, ["dX", "dY", "dZ"])
    slopes.add_continuous_variable("V", z[n_values:])
    return point_data(x, y), slopes


def structural():
    """The problem of (c) and (e), built once: `structural_draw`, and the
    dense `GP` at its maximum-likelihood range, amplitude and noise
    (Nelder-Mead on the exact log likelihood)."""
    if _STRUCTURAL:
        return _STRUCTURAL
    kr, md, tr, wp = modules()
    data, slopes = structural_draw()
    dense = md.GP(data, "V", kr.Scale(kr.Covariance(
        kr.Matern52(), tr.Isotropic(50.0))), warping=wp.Identity(1),
        directional_data=slopes, options=md.GPOptions(verbose=False))
    amplitude = dense.covariance.parameters["amplitude"]
    rng = dense.covariance.base_covariance.transform.parameters["range"]

    def negative(theta):
        rng.set_value(np.exp(theta[0]))
        amplitude.set_value(np.exp(theta[1]))
        dense.parameters["noise"].set_value(np.exp(theta[2]))
        return -float(dense.log_likelihood(1e-9))
    start = time.time()
    best = optimize.minimize(negative, np.log([40.0, 0.7, 0.1]),
                             method="Nelder-Mead",
                             options=dict(xatol=1e-3, fatol=1e-4))
    negative(best.x)
    _STRUCTURAL.update(dense=dense, data=data, slopes=slopes,
                       ml=np.exp(best.x), fit_time=time.time() - start,
                       evaluations=best.nfev)
    log("    the draw: Matern52, range 50, amplitude 1, noise 0.04; dense ML "
        "on N=1000+200 (%d evaluations, %.0f s): range %.2f  amplitude "
        "%.3f  noise %.3f" % ((best.nfev, _STRUCTURAL["fit_time"])
                              + tuple(_STRUCTURAL["ml"])))
    return _STRUCTURAL


def nearest_like(dense, data, slopes, n_near):
    """A `NearestGP` with the dense model's data and parameters."""
    kr, md, tr, wp = modules()
    base = kr.Covariance(kr.Matern52(), tr.Isotropic(50.0))
    model = md.NearestGP(
        data, "V", kr.Scale(base), n_near=n_near, directional_data=slopes,
        options=md.GPOptions(verbose=False, jitter=1e-9))
    model.covariance.base_covariance.transform.parameters["range"].set_value(
        dense.covariance.base_covariance.transform.parameters[
            "range"].get_value().numpy())
    model.covariance.parameters["amplitude"].set_value(
        dense.covariance.parameters["amplitude"].get_value().numpy())
    model.parameters["noise"].set_value(
        dense.parameters["noise"].get_value().numpy())
    return model


def gate_c():
    log("(c) accuracy of the neighbourhood with directional data "
        "(N = 1000 values + 200 slopes, 3-D)")
    problem = structural()
    where = box(500, 17, 3)
    reference = point_data(where, np.zeros(500))
    problem["dense"].predict(reference)
    dense = fields(reference)
    sd = np.sqrt(dense["latent_variance"])
    ok = True
    for n_near, sd_limit, band in ((32, 0.10, (0.90, 1.15)),
                                   (64, 0.05, (0.95, 1.10))):
        model = nearest_like(problem["dense"], problem["data"],
                             problem["slopes"], n_near)
        pred = point_data(where, np.zeros(500))
        model.predict(pred)
        got = fields(pred)
        rms = np.sqrt(np.mean((np.sqrt(got["latent_variance"]) - sd) ** 2)) \
            / sd.mean()
        ratio = got["latent_variance"] / dense["latent_variance"]
        mean_gap = np.sqrt(np.mean(
            (got["latent_mean"] - dense["latent_mean"]) ** 2)) / sd.mean()
        ll_dense = float(problem["dense"].log_likelihood(1e-9))
        ll_near = float(model.log_likelihood())
        passed = rms < sd_limit and band[0] <= ratio.mean() <= band[1]
        ok &= passed
        log("    n_near %d: sd RMS difference / mean sd %.4f (limit %.2f)  "
            "variance ratio mean %.4f  range [%.3f, %.3f] (band %s)  "
            "mean RMS / sd %.4f  Vecchia ll %.2f (exact %.2f)  -> %s"
            % (n_near, rms, sd_limit, ratio.mean(), ratio.min(), ratio.max(),
               band, mean_gap, ll_near, ll_dense,
               "PASS" if passed else "FAIL"))
    return ok


def gate_e():
    log("(e) training recovers the dense maximum-likelihood parameters")
    problem = structural()
    ml = problem["ml"]
    kr, md, tr, wp = modules()
    ok = True
    for n_near in (32,):
        model = nearest_like(problem["dense"], problem["data"],
                             problem["slopes"], n_near)
        # a start away from the optimum
        model.covariance.base_covariance.transform.parameters[
            "range"].set_value(25.0)
        model.covariance.parameters["amplitude"].set_value(0.4)
        model.parameters["noise"].set_value(0.4)
        model.set_learning_rate(0.1)
        start = time.time()
        model.train(300)
        took = time.time() - start
        got = np.array([
            model.covariance.base_covariance.transform.parameters[
                "range"].get_value().numpy(),
            model.covariance.parameters["amplitude"].get_value().numpy(),
            model.parameters["noise"].get_value().numpy()]).ravel()
        ratio = got / ml
        passed = (abs(ratio[0] - 1) < 0.10 and abs(ratio[1] - 1) < 0.10
                  and abs(ratio[2] - 1) < 0.25)
        ok &= passed
        log("    n_near %d, 300 Adam steps (%.0f s): range %.2f / %.2f = "
            "%.3f  amplitude %.3f / %.3f = %.3f  noise %.3f / %.3f = %.3f  "
            "(limits 10%%, 10%%, 25%%) -> %s"
            % ((n_near, took, got[0], ml[0], ratio[0], got[1], ml[1],
                ratio[1], got[2], ml[2], ratio[2]) + ("PASS" if passed
                                                      else "FAIL",)))
    return ok


# --------------------------------------------------------------------------- #
# (d) realizations
# --------------------------------------------------------------------------- #
def slope_posterior(dense, probe, direction):
    """The exact posterior mean and variance of the field's slope along
    `direction` at `probe`, in NumPy from the covariance's own derivative
    methods and the dense model's system."""
    dense.refresh(1e-12)
    cov = dense.covariance
    z = tf.constant(probe, tf.float64)
    t = tf.constant(direction, tf.float64)
    cross = tf.concat([
        cov.covariance_matrix_d1(dense.x, z, t),
        cov.covariance_matrix_d2(dense.x_dir, z, dense.directions, t)],
        axis=0)
    cross = cross.numpy()
    full = (dense.cov * dense.scale[:, None] * dense.scale[None, :]).numpy()
    n_values = int(dense.x.shape[0])
    noise = np.r_[np.full(n_values, float(dense.parameters["noise"]
                                         .get_value().numpy())),
                  np.zeros(int(dense.x_dir.shape[0]))]
    full = full + np.diag(noise + 1e-12 * np.diag(full))
    y = dense.y_warped.numpy()[:, 0]
    solved = np.linalg.solve(full, cross)
    prior = cov.point_variance_d2(z, t).numpy()
    return (cross * np.linalg.solve(full, y)[:, None]).sum(0), \
        prior - (cross * solved).sum(0)


def gate_d():
    log("(d) realizations: 2000 draws")
    kr, md, tr, wp = modules()
    ok = True
    # values and slopes, 2-D, every datum in the neighbourhood
    dense, near, data, slopes = models_pair(2, 60, 14, 74, scale=False)
    where = box(30, 21, 2)
    newdata = point_data(where, np.zeros(30))
    dense_new = point_data(where, np.zeros(30))
    near.predict(newdata, n_sim=2000)
    dense.predict(dense_new, n_sim=0)
    draws = np.asarray(newdata.variables["V"].simulations.to_numpy())
    posterior_mean = dense_new.variables["V"].latent_mean.values.to_numpy()
    posterior_var = dense_new.variables["V"].latent_variance.values \
        .to_numpy() - 0.2
    z = np.abs(draws.mean(1) - posterior_mean) / np.sqrt(
        posterior_var / draws.shape[1])
    ratio = draws.var(axis=1, ddof=1) / posterior_var
    passed = z.max() < 4.0 and 0.88 <= ratio.min() and ratio.max() <= 1.12
    ok &= passed
    log("    values and slopes (2-D): mean |z| max %.2f (4.0)  variance "
        "ratio [%.3f, %.3f] (0.88-1.12) -> %s"
        % (z.max(), ratio.min(), ratio.max(), "PASS" if passed else "FAIL"))

    # the slope of the draws at the slope data, by a central difference
    h = 0.01 * 60.0
    here = slopes.coordinates
    along = slopes.directions
    ends = [point_data(here + s * h * along, np.zeros(len(here)))
            for s in (1.0, -1.0)]
    for end in ends:
        near.predict(end, n_sim=200)
    plus, minus = (np.asarray(e.variables["V"].simulations.to_numpy())
                   for e in ends)
    slope = (plus - minus) / (2 * h)
    datum = slopes.variables["V"].measurements.values.to_numpy()[:, None]
    gap = np.abs(slope - datum).max()
    passed = gap < 2e-3
    ok &= passed
    log("    slope of 200 draws at the %d slope data (central difference, "
        "h = 0.01 range): max |draw - datum| %.2e (2e-3), spread of the "
        "draws %.2e -> %s" % (len(datum), gap, slope.std(axis=1).max(),
                              "PASS" if passed else "FAIL"))

    # the slope of the draws at places with no datum, against the posterior
    probe = box(8, 23, 2)
    direction = np.tile([np.cos(0.7), np.sin(0.7)], (8, 1))
    ends = [point_data(probe + s * h * direction, np.zeros(8))
            for s in (1.0, -1.0)]
    for end in ends:
        near.predict(end, n_sim=2000)
    plus, minus = (np.asarray(e.variables["V"].simulations.to_numpy())
                   for e in ends)
    slope = (plus - minus) / (2 * h)
    mean, var = slope_posterior(dense, probe, direction)
    z = np.abs(slope.mean(1) - mean) / np.sqrt(var / slope.shape[1])
    ratio = slope.var(axis=1, ddof=1) / var
    passed = z.max() < 4.0 and 0.85 <= ratio.min() and ratio.max() <= 1.15
    ok &= passed
    log("    slope of 2000 draws at 8 places with no datum, against the "
        "posterior's (finite difference of h = 0.01 range, whose bias is "
        "O(h^2)): mean |z| max %.2f (4.0)  variance ratio [%.3f, %.3f] "
        "(0.85-1.15) -> %s" % (z.max(), ratio.min(), ratio.max(),
                               "PASS" if passed else "FAIL"))

    # support: the moments of the draws
    data, x, y, off, w, ext = support_data(2, 40, 4, 5, 100.0)
    model = md.NearestGP(
        data, "V", kr.Covariance(kr.Gaussian(), tr.Isotropic(60.0)),
        n_near=40, warping=wp.Identity(1),
        options=md.GPOptions(verbose=False))
    model.parameters["noise"].set_value(0.2)
    where = box(30, 9, 2)
    newdata = point_data(where, np.zeros(30))
    model.predict(newdata, n_sim=2000)
    draws = np.asarray(newdata.variables["V"].simulations.to_numpy())
    mean = newdata.variables["V"].latent_mean.values.to_numpy()
    var = newdata.variables["V"].latent_variance.values.to_numpy() - 0.2
    z = np.abs(draws.mean(1) - mean) / np.sqrt(var / draws.shape[1])
    ratio = draws.var(axis=1, ddof=1) / var
    passed = z.max() < 4.0 and 0.88 <= ratio.min() and ratio.max() <= 1.12
    ok &= passed
    log("    data with a support, balls of variance 100 (2-D): mean |z| max "
        "%.2f (4.0)  variance ratio [%.3f, %.3f] (0.88-1.12) -> %s"
        % (z.max(), ratio.min(), ratio.max(), "PASS" if passed else "FAIL"))

    # support: the draws' average over a datum's points. Interpolating
    # (noise 1e-6) the average of a draw is `f_i + (Kbar (Kbar + s2)^-1
    # (y - f - e))_i`: the posterior mean of the block's average, which is
    # the datum where the data's covariance `Kbar` has no eigenvalue below
    # the noise, plus the noise draw `e_i` of sd 1e-3.
    for n_data in (8, 40):
        data, x, y, off, w, ext = support_data(2, n_data, 4, 5, 0.0)
        model = md.NearestGP(
            data, "V", kr.Covariance(kr.Gaussian(), tr.Isotropic(60.0)),
            n_near=n_data, warping=wp.Identity(1), interpolation=True,
            options=md.GPOptions(verbose=False, jitter=1e-12))
        z0 = model._transform(tf.constant(
            [[0.0, 0.0], [1.0, 0.0]], tf.float64)).numpy()
        scale = 1.0 / (z0[1, 0] - z0[0, 0])
        pts = (x[:, None, :] + off).reshape(-1, 2)
        full = expected(kr.Gaussian(), scale, pts, np.zeros(len(pts)), pts,
                        np.zeros(len(pts))).reshape(n_data, 4, n_data, 4)
        kbar = np.einsum("ipjq,ip,jq->ij", full, w, w)
        sd = np.sqrt(float(model.parameters["noise"].get_value().numpy()))
        shrunk = kbar @ np.linalg.solve(kbar + sd ** 2 * np.eye(n_data), y)
        points = (x[:, None, :] + off).reshape(-1, 2)
        newdata = point_data(points, np.zeros(len(points)))
        model.predict(newdata, n_sim=1000)
        sims = np.asarray(newdata.variables["V"].simulations.to_numpy()) \
            .reshape(n_data, 4, -1)
        average = np.einsum("imS,im->iS", sims, w)
        eig = np.linalg.eigvalsh(kbar)[0]
        for what, target in (("the datum", y), ("the posterior mean of "
                                                "the average", shrunk)):
            gap = average - target[:, None]
            spread = (gap / sd).std()
            z = np.abs(gap.mean(axis=1)) / (sd / np.sqrt(gap.shape[1]))
            log("    support, %d data, smallest eigenvalue of Kbar %.1e, "
                "1000 draws, average over the 4 points against %s: max "
                "|gap| %.2e, in units of the noise sd %.0e: spread %.3f, "
                "mean over the draws |z| max %.2f" % (
                    n_data, eig, what, np.abs(gap).max(), sd, spread,
                    z.max()))
            if what == "the datum" and n_data == 8:
                passed = 0.85 <= spread <= 1.15 and z.max() < 4.0
                ok &= passed
                log("        well conditioned: the average is the datum "
                    "(spread 0.85-1.15, |z| < 4.0) -> %s"
                    % ("PASS" if passed else "FAIL"))
            if what != "the datum":
                passed = 0.85 <= spread <= 1.15 and z.max() < 4.0
                ok &= passed
                log("        the average is the posterior's mean of it "
                    "(spread 0.85-1.15, |z| < 4.0) -> %s"
                    % ("PASS" if passed else "FAIL"))
    return ok


# --------------------------------------------------------------------------- #
# timing
# --------------------------------------------------------------------------- #
def timing():
    log("timing (CPU, one thread of the process's own pool; each figure the "
        "median of 3 repeats after one warm-up)")
    kr, md, tr, wp = modules()

    def best(call, repeats=3):
        call()
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            call()
            times.append(time.perf_counter() - start)
        return float(np.median(times))

    x = box(1000, 3, 3)
    plain = point_data(x, values(x, 4))
    slopes = slope_data(box(200, 5, 3), 6)
    support, _, _, _, _, _ = support_data(3, 1000, 4, 3, 0.0)
    where = box(2000, 17, 3)
    for label, data, kwargs in (("values only", plain, {}),
                                ("values + 200 slopes", plain,
                                 dict(directional_data=slopes)),
                                ("supports of 4 points", support, {})):
        model = md.NearestGP(
            data, "V", kr.Scale(kr.Covariance(kr.Matern52(),
                                              tr.Isotropic(60.0))),
            n_near=32, warping=None if kwargs else wp.Identity(1),
            options=md.GPOptions(verbose=False), **kwargs)
        ll = best(lambda: float(model.log_likelihood()))
        new = point_data(where, np.zeros(len(where)))
        predict = best(lambda: model.predict(new))
        sims = best(lambda: model.predict(new, n_sim=20))
        log("    %-22s N %d: likelihood %.3f s  predict 2000 rows %.3f s  "
            "with 20 draws %.3f s" % (label, model._n_data, ll, predict,
                                      sims))


# --------------------------------------------------------------------------- #
# (f) bit identity with HEAD
# --------------------------------------------------------------------------- #
def write_arrays(out):
    """The arrays of the models with none of these kinds, from the geoML
    at the import path: NearestGP (plain, trained, warped, on a grid, on
    blocks, in 3-D), GP (plain, with directional data, with a trend),
    SiteVGP with a Gaussian likelihood and CoregionalGP."""
    from geoml.test import test_nearest_model as tn
    from geoml.test import test_site_coregional as tc
    from geoml.test import test_site_model as ts
    kr, md, tr, wp = modules()
    warnings.simplefilter("ignore")
    res = {}

    def keep(newdata, tag):
        for n in ("latent_mean", "latent_variance", "prediction",
                  "noise_variance"):
            res[tag + n] = tn._field(None, newdata, n).copy()
        res[tag + "sims"] = tn._simulations(newdata).copy()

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
    res["ng_par"] = np.concatenate(
        [p.get_value().numpy().ravel() for p in m._all_parameters])
    res["ng_ll2"] = np.array(float(m.log_likelihood()))
    m.train(5, batch_size=40)
    res["ng_log_b"] = np.array(m.training_log)
    blocks = geoml.data.Blocks2D(start=[0, 0], n=[19, 14], step=[5, 7],
                                 discretization=[2, 2])
    m.predict(blocks, n_sim=6)
    keep(blocks, "ng_blk_")
    m3 = tn._model(data=tn._cloud(120, 4, 3), n_near=10)
    res["ng3_ll"] = np.array(float(m3.log_likelihood()))
    g3 = geoml.data.Grid3D(start=[0, 0, 0], n=[13, 11, 9], step=[8, 9, 10])
    m3.predict(g3, n_sim=3)
    keep(g3, "ng3_")
    geoml.set_seed(11)
    mw = md.NearestGP(tn._points(100, 5), "V",
                      kr.Covariance(kr.Matern32(), tr.Isotropic(40.0)),
                      warping=wp.Spline(1), n_near=12,
                      options=md.GPOptions(verbose=False))
    res["ngw_ll"] = np.array(float(mw.log_likelihood()))
    p2 = tn._points(20, 7, values=False)
    mw.predict(p2, n_sim=4)
    keep(p2, "ngw_")

    data = tn._points(60, 3)
    gp = md.GP(data, "V", kr.Covariance(kr.Matern52(), tr.Isotropic(40.0)),
               options=md.GPOptions(verbose=False))
    res["gp_ll"] = np.array(float(gp.log_likelihood()))
    p3 = tn._points(20, 8, values=False)
    gp.predict(p3, n_sim=10)
    keep(p3, "gp_")
    slopes = pd.DataFrame({"X": [10., 50, 80], "Y": [20., 60, 30],
                           "dx": np.cos(.4), "dy": np.sin(.4)})
    dd = geoml.data.DirectionalData(slopes, ["X", "Y"], ["dx", "dy"])
    dd.add_continuous_variable("V", np.array([0.01, 0.02, -0.01]))
    gpd = md.GP(data, "V", kr.Covariance(kr.Matern52(), tr.Isotropic(40.0)),
                warping=wp.Identity(1), directional_data=dd,
                options=md.GPOptions(verbose=False))
    res["gpd_ll"] = np.array(float(gpd.log_likelihood()))
    p4 = tn._points(20, 8, values=False)
    gpd.predict(p4, n_sim=10)
    keep(p4, "gpd_")
    gpt = md.GP(data, "V", kr.Covariance(kr.Matern32(), tr.Isotropic(40.0)),
                use_trend=True, options=md.GPOptions(verbose=False))
    res["gpt_ll"] = np.array(float(gpt.log_likelihood()))

    near, site = ts._pair(n_near=12)
    res["sv_ll"] = np.array(float(site.log_likelihood()))
    p5 = tn._points(25, 9, values=False)
    site.predict(p5, n_sim=8)
    keep(p5, "sv_")
    site.train(5)
    res["sv_log"] = np.array(site.training_log)

    cm = tc._model(n_near=12)
    res["cg_ll"] = np.array(float(cm.log_likelihood()))
    cg = tn._points(15, 3, values=False)
    cm.predict(cg, n_sim=4)
    for name in tc.NAMES:
        for f in ("latent_mean", "latent_variance"):
            res["cg_%s_%s" % (name, f)] = getattr(
                cg.variables[name], f).values.to_numpy().copy()
    np.savez(out, **res)


def gate_f():
    log("(f) the arrays of every model with none of these kinds against "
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
            log("    %d arrays; not bit-identical: %s"
                % (len(a.files), bad if bad else "none"))
    return not bad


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
    log("nearest_data_kinds_gates.py, %s" % time.strftime("%Y-%m-%d %H:%M"))
    gates = {"a": gate_a, "b": gate_b, "c": gate_c, "d": gate_d,
             "e": gate_e, "f": gate_f}
    results = {}
    for name in wanted:
        start = time.time()
        results[name] = gates[name]()
        log("    (%.0f s)" % (time.time() - start))
    if "c" in wanted or "e" in wanted:
        timing()
    log("RESULT " + "  ".join("(%s) %s" % (k, "PASS" if v else "FAIL")
                              for k, v in results.items()))
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
