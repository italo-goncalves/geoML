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
"""Gates of step V4e: `CoregionalGP`, correlated latents (design record
`docs/subset-conditioning.md`, "Correlated variables (V4e)").

Run from the repository root with CUDA off:

    CUDA_VISIBLE_DEVICES=-1 python docs/benchmarks/site_coregional_gates.py a
    ... b | c | d | e | f | g-snapshot OUT.npz | g-compare A.npz B.npz

The thresholds are fixed here, before the runs; a gate prints PASS or FAIL
against them and the figures it measured. Each run is one run on the CPU
with a fixed seed. The reference is NumPy's dense joint Gaussian
(`geoml.test.test_site_coregional._dense`).

(a) With `n_near` covering every row, the log likelihood equals the dense
    one to A_LOGLIK and every predicted field the dense cokriging to
    A_FIELDS, with every variable measured at every row and with some
    missing.
(b) With one latent a variable and the identity weights held, the model is
    `SiteVGP`'s independent variables to B_TOL (log likelihood at full
    neighbourhoods; predictions and realizations at 15 and at all).
(c) Two latents, three variables, 600 rows, the third variable at a
    quarter of them: predicting it with `n_near` 32 and 64 against the
    dense cokriging at the generating parameters, and against predicting it
    from its own data alone. Thresholds: the RMS difference in predictive
    sd at 64 neighbours at most C_SD of the dense sd, the variance ratio
    within C_RATIO of one in mean, and the cokriging's RMSE against the
    field below that of its own data alone.
(d) Training from the neutral start (the default weights, ranges at one,
    noise 0.1, warpings held) against the dense maximum likelihood from the
    same start: each latent's range within D_RANGE, the output covariance
    at lag zero and at 0.3 range within D_COV in absolute value (the field
    has unit scale).
(e) Against `VGPNetwork` with `Linear(BasicGP(size=L), size=7)` on the
    Jura data: held-out RMSE and CRPS (of the measurement, noise included)
    over the sd of each metal, both trained by their own defaults, one run
    each. Reported, not gated.
(f) 2000 realizations at held-out rows: the empirical covariance of the
    three outputs, and of three rows jointly, against the model's own
    posterior; every entry within F_Z standard errors.
(g) Arrays of `NearestGP`, `GP` and `SiteVGP` (one variable, independent
    variables, probit and Laplace sites) at this commit against HEAD's,
    which the shared `predict` was refactored under: equal to G_TOL.
"""
import os
import sys
import time
import warnings

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tensorflow as tf  # noqa: E402

import geoml  # noqa: E402
import geoml.kernels as kr  # noqa: E402
import geoml.latent as gl  # noqa: E402
import geoml.latent.nearest as nearest  # noqa: E402
import geoml.latent.sites as sites  # noqa: E402
import geoml.likelihood as lk  # noqa: E402
import geoml.models as md  # noqa: E402
import geoml.site_models as sm  # noqa: E402
import geoml.transform as tr  # noqa: E402
import geoml.warping as warp  # noqa: E402

A_LOGLIK, A_FIELDS = 1e-8, 1e-6
B_TOL = 1e-8
C_SD, C_RATIO = 0.05, 0.05
D_RANGE, D_COV = 0.20, 0.10
F_Z = 4.5
G_TOL = 1e-12
RANGE = 40.0


def _T():
    import geoml.test.test_site_coregional as test
    return test


def say(gate, name, value, limit=None, lower=False):
    """A line of the log: the figure and, where there is a threshold, the
    verdict."""
    if limit is None:
        print("%s %-52s %s" % (gate, name, value), flush=True)
        return
    ok = value >= limit if lower else value <= limit
    print("%s %-52s %.3e  (%s %.3e)  %s" % (
        gate, name, value, ">=" if lower else "<=", limit,
        "PASS" if ok else "FAIL"), flush=True)


# --------------------------------------------------------------------------- #
# (a)
# --------------------------------------------------------------------------- #
def gate_a():
    T = _T()
    cases = [("isotopic", T._data(60, 21)),
             ("heterotopic", T._data(60, 22, missing=[
                 ("A", range(0, 60, 3)), ("B", range(1, 60, 4)),
                 ("C", [7, 8, 10, 11, 12])], extra=3))]
    for label, data in cases:
        model = T._model(data)
        newdata, x = T._predict(model, 40)
        reference, mean, var, _ = T._dense(model, x)
        say("a", label + " rows / entries", "%d / %d" % (
            model._n_data, int(model._there.numpy().sum())))
        say("a", label + " |log likelihood - dense|",
            abs(float(model.log_likelihood()) - reference), A_LOGLIK)
        say("a", label + " max |latent_mean - dense|", np.abs(
            T._predicted(model, newdata, "latent_mean") - mean).max(),
            A_FIELDS)
        say("a", label + " max |latent_variance - dense|", np.abs(
            T._predicted(model, newdata, "latent_variance") - var).max(),
            A_FIELDS)
        # the default jitter, 1e-9, is in the neighbours' diagonal only
        loose = T._model(data, jitter=1e-9)
        say("a", label + " default jitter, relative log lik gap",
            abs(float(loose.log_likelihood()) - reference)
            / abs(reference), 1e-8)


# --------------------------------------------------------------------------- #
# (b)
# --------------------------------------------------------------------------- #
def gate_b():
    T = _T()
    for label, data in (("isotopic", T._data(60, 31)),
                        ("heterotopic", T._data(60, 32, missing=[
                            ("A", range(0, 60, 3)),
                            ("C", range(2, 60, 4))]))):
        joint = T._identity(data, 100, 100)
        separate = T._independent(data, 100, 100)
        total = sum(float(m.log_likelihood()) for m in separate.models)
        say("b", label + " |log likelihood - sum of the three|",
            abs(float(joint.log_likelihood()) - total), B_TOL)
        sizes = (100, 15) if label == "isotopic" else (100,)
        for n_near in sizes:
            for n_sim in (0, 3):
                a, _ = T._predict(T._identity(data, 100, n_near), 30, n_sim)
                b, _ = T._predict(T._independent(data, 100, n_near), 30,
                                  n_sim)
                gap = 0.0
                # the noise normals of a realization are indexed by row, and
                # a variable's own model numbers only its rows: with values
                # missing the streams differ (not an error), so realizations
                # and the noise they feed are compared on complete data only
                same_stream = label == "isotopic" or not n_sim
                for name in T.NAMES:
                    for field in ("latent_mean", "latent_variance",
                                  "prediction") + (
                            ("noise_variance",) if same_stream else ()):
                        gap = max(gap, np.abs(
                            getattr(a.variables[name], field).values
                            .to_numpy() - getattr(b.variables[name], field)
                            .values.to_numpy()).max())
                    if n_sim and same_stream:
                        gap = max(gap, np.abs(
                            np.asarray(a.variables[name].get_simulations(),
                                       float) - np.asarray(
                            b.variables[name].get_simulations(),
                            float)).max())
                say("b", "%s n_near_predict %d n_sim %d, max fields gap"
                    % (label, n_near, n_sim), gap, B_TOL)


# --------------------------------------------------------------------------- #
# (c)
# --------------------------------------------------------------------------- #
def synthetic(n=600, n_test=300, seed=2026, sparse_c=True):
    """The generating model of the test module at `n` rows, the third
    variable measured at a quarter of them, in latent units (identity
    warping); also `n_test` held-out places with the noise-free field."""
    T = _T()
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 100, (n + n_test, 2))
    g = []
    for r in (1.0, 0.3):
        cov = T._matern32(T._distance(x / RANGE / r, x / RANGE / r))
        g.append(np.linalg.cholesky(cov + 1e-8 * np.eye(len(x)))
                 @ rng.normal(size=len(x)))
    f = np.stack(g, axis=1) @ T.WEIGHTS.T
    z = f + np.sqrt(T.NOISES) * rng.normal(size=f.shape)
    df = pd.DataFrame(x[:n], columns=["X", "Y"])
    for m, name in enumerate(T.NAMES):
        df[name] = z[:n, m]
    if sparse_c:
        df.loc[rng.choice(n, n - n // 4, replace=False), "C"] = np.nan
    data = geoml.data.PointData(df, ["X", "Y"])
    for name in T.NAMES:
        data.add_continuous_variable(name, df[name].values)
    return data, x[n:], f[n:]


def build(data, n_near, names=None, weights=None, ranges=(1.0, 0.3),
          noises=None, jitter=1e-9):
    """The generating parameters on a model with identity warpings."""
    T = _T()
    names = T.NAMES if names is None else names
    keep = [T.NAMES.index(name) for name in names]
    geoml.set_seed(11)
    root = sites.SiteInput(data, tr.Isotropic(RANGE), fix_transform=True)
    latents = [sites.SiteGP(root, kernel=kr.Matern32(), isotropic=True)
               for _ in ranges]
    for node, r in zip(latents, ranges):
        node.parameters["ranges"].set_value(np.full([1, 1, 1], r))
    mixing = sites.SiteMixing(*latents, size=len(names))
    mixing.parameters["weights"].set_value(T.WEIGHTS[keep])
    likelihoods = [lk.Gaussian(warp.Identity(1)) for _ in names]
    model = sm.CoregionalGP(
        data, dict(zip(names, likelihoods)), latent_network=mixing,
        n_near=n_near, n_near_predict=n_near,
        options=md.GPOptions(verbose=False, jitter=jitter))
    for likelihood, noise in zip(likelihoods, T.NOISES[keep]):
        likelihood.parameters["noise"].set_value(np.full([1, 1, 1], noise))
    return model


def gate_c():
    T = _T()
    data, x_test, f_test = synthetic()
    def predicted(model, n_near):
        fresh = geoml.data.PointData(
            pd.DataFrame(x_test, columns=["X", "Y"]), ["X", "Y"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.predict(fresh, n_near=n_near)
        v = fresh.variables["C"]
        return (v.latent_mean.values.to_numpy(),
                v.latent_variance.values.to_numpy())

    joint = build(data, 64)
    say("c", "rows / values of C", "%d / %d" % (
        joint._n_data, int(joint._there.numpy()[:, 2].sum())))
    _, mean, var, _ = T._dense(joint, x_test)
    dense_mean, dense_var = mean[:, 2], var[:, 2]
    truth = f_test[:, 2]
    rmse = lambda a: float(np.sqrt(np.mean((a - truth) ** 2)))  # noqa: E731
    say("c", "dense cokriging, RMSE against the field", "%.4f" % rmse(
        dense_mean))
    for n_near in (32, 64):
        mean_n, var_n = predicted(joint, n_near)
        sd_rms = float(np.sqrt(np.mean((np.sqrt(var_n) - np.sqrt(dense_var))
                                       ** 2)))
        say("c", "n_near %d: RMS sd difference / mean dense sd" % n_near,
            "%.4f / %.4f" % (sd_rms, np.sqrt(dense_var).mean()))
        say("c", "n_near %d: RMS sd difference over dense sd" % n_near,
            sd_rms / np.sqrt(dense_var).mean(), C_SD if n_near == 64 else None)
        ratio = var_n / dense_var
        say("c", "n_near %d: variance ratio mean, min, max" % n_near,
            "%.4f %.4f %.4f" % (ratio.mean(), ratio.min(), ratio.max()))
        if n_near == 64:
            say("c", "n_near 64: |mean variance ratio - 1|",
                abs(ratio.mean() - 1.0), C_RATIO)
        say("c", "n_near %d: RMS mean difference / dense sd" % n_near,
            "%.4f" % (np.sqrt(np.mean((mean_n - dense_mean) ** 2))
                      / np.sqrt(dense_var).mean()))
        say("c", "n_near %d: cokriging RMSE against the field" % n_near,
            "%.4f" % rmse(mean_n))

    # C alone: its own data, the marginal of the same model
    alone_data = geoml.data.PointData(
        pd.DataFrame({"X": data.coordinates[:, 0], "Y": data.coordinates[:, 1],
                      "C": data.variables["C"].measurements.values
                      .to_numpy()}), ["X", "Y"])
    alone_data.add_continuous_variable(
        "C", data.variables["C"].measurements.values.to_numpy())
    alone = build(alone_data, 64, names=["C"])
    _, mean_a, var_a, _ = T._dense(alone, x_test)
    say("c", "alone, dense, RMSE against the field", "%.4f" % rmse(
        mean_a[:, 0]))
    for n_near in (32, 64):
        mean_n, var_n = predicted(alone, n_near)
        say("c", "alone, n_near %d, RMSE against the field" % n_near,
            "%.4f" % rmse(mean_n))
    mean_64, _ = predicted(joint, 64)
    say("c", "cokriging (64) RMSE minus its own data alone (dense)",
        rmse(mean_64) - rmse(mean_a[:, 0]), 0.0)


# --------------------------------------------------------------------------- #
# (d)
# --------------------------------------------------------------------------- #
def dense_fit(data, start, max_iter=400):
    """The dense maximum likelihood of the model on every observed value:
    log ranges, weights and log noises, by L-BFGS-B with TensorFlow's
    gradient, from `start` (the same vector the model starts at); the
    warpings are the identity."""
    import scipy.optimize as so
    T = _T()
    x = np.asarray(data.coordinates[np.ones(data.n_data, bool), :]) / RANGE
    n, m_out = len(x), 3
    there = np.stack([~np.isnan(data.variables[name].measurements.values
                                .to_numpy()) for name in T.NAMES], axis=1)
    z = np.stack([np.nan_to_num(data.variables[name].measurements.values
                                .to_numpy()) for name in T.NAMES], axis=1)
    d = tf.constant(T._distance(x, x))
    entries = np.where(there.ravel())[0]
    values = tf.constant(z.ravel()[entries])
    n_lat = 2

    def parts(theta):
        r = tf.exp(theta[:n_lat])
        w = tf.reshape(theta[n_lat:n_lat + m_out * n_lat], [m_out, n_lat])
        noise = tf.exp(theta[n_lat + m_out * n_lat:])
        return r, w, noise

    def negative(theta):
        theta = tf.constant(theta)
        with tf.GradientTape() as tape:
            tape.watch(theta)
            r, w, noise = parts(theta)
            k = tf.stack([(1.0 + 5.0 * d / r[l]) * tf.exp(-5.0 * d / r[l])
                          for l in range(n_lat)])
            c = tf.einsum("lnm,pl,ql->npmq", k, w, w)
            c = tf.reshape(c, [n * m_out, n * m_out])
            c = tf.gather(tf.gather(c, entries), entries, axis=1)
            c += tf.linalg.diag(tf.gather(tf.tile(noise, [n]), entries))
            chol = tf.linalg.cholesky(c)
            solved = tf.linalg.triangular_solve(
                chol, values[:, None], lower=True)
            value = 0.5 * (tf.reduce_sum(solved ** 2) + 2.0 * tf.reduce_sum(
                tf.math.log(tf.linalg.diag_part(chol))))
        return float(value), tape.gradient(value, theta).numpy()

    out = so.minimize(negative, start, jac=True, method="L-BFGS-B",
                      bounds=[(-8, 2.3)] * n_lat + [(-10, 10)] * (
                          m_out * n_lat) + [(-9, 2.3)] * m_out,
                      options={"maxiter": max_iter})
    return out.x, -out.fun


def summary(r, w, noise):
    """What the fit identifies: the ranges (latents in order of range, the
    longest first), the output covariance at lag zero and at 0.3 range."""
    order = np.argsort(-r)
    r, w = r[order], w[:, order]

    def cov(h):
        k = (1.0 + 5.0 * h / r) * np.exp(-5.0 * h / r)
        return (w * k) @ w.T
    return r, cov(0.0), cov(0.3), noise


def gate_d():
    T = _T()
    full = synthetic(n=300, n_test=10, seed=2027, sparse_c=False)[0]

    geoml.set_seed(11)
    root = sites.SiteInput(full, tr.Isotropic(RANGE), fix_transform=True)
    latents = [sites.SiteGP(root, kernel=kr.Matern32(), isotropic=True,
                            fix_range=False) for _ in range(2)]
    mixing = sites.SiteMixing(*latents, size=3)
    likelihoods = [lk.Gaussian(warp.Identity(1)) for _ in T.NAMES]
    model = sm.CoregionalGP(
        full, dict(zip(T.NAMES, likelihoods)), latent_network=mixing,
        n_near=32, n_near_predict=64,
        options=md.GPOptions(verbose=False))
    w0 = mixing.parameters["weights"].get_value().numpy()
    start = np.concatenate([np.zeros(2), w0.ravel(),
                            np.log(np.full(3, 0.1))])
    t0 = time.perf_counter()
    theta, dense_value = dense_fit(full, start)
    say("d", "dense maximum likelihood, seconds / log likelihood",
        "%.1f / %.3f" % (time.perf_counter() - t0, dense_value))
    r, w, noise = np.exp(theta[:2]), theta[2:8].reshape(3, 2), \
        np.exp(theta[8:])
    r_d, c0_d, c3_d, noise_d = summary(r, w, noise)
    say("d", "dense: ranges, noises", "%s %s" % (np.round(r_d, 3),
                                                  np.round(noise_d, 3)))
    truth = summary(np.array([1.0, 0.3]), T.WEIGHTS, T.NOISES)
    say("d", "generating: ranges, noises", "%s %s" % (
        np.round(truth[0], 3), np.round(truth[3], 3)))

    model.set_learning_rate(0.05)
    t0 = time.perf_counter()
    model.train_full(800)
    say("d", "model training (n_near 32, 800 Adam steps, rate 0.05), s",
        "%.1f" % (time.perf_counter() - t0))
    say("d", "model log likelihood, first / last step", "%.2f / %.2f" % (
        model.training_log[0], model.training_log[-1]))
    r_m = np.array([node.parameters["ranges"].get_value().numpy().item()
                    for node in latents])
    w_m = mixing.parameters["weights"].get_value().numpy()
    noise_m = np.array([lik.parameters["noise"].get_value().numpy().item()
                        for lik in likelihoods])
    r_t, c0_t, c3_t, noise_t = summary(r_m, w_m, noise_m)
    say("d", "model: ranges, noises", "%s %s" % (np.round(r_t, 3),
                                                  np.round(noise_t, 3)))
    say("d", "max relative range error against dense",
        float(np.max(np.abs(r_t / r_d - 1.0))), D_RANGE)
    say("d", "max |covariance at lag 0 - dense|",
        float(np.abs(c0_t - c0_d).max()), D_COV)
    say("d", "max |covariance at lag 0.3 range - dense|",
        float(np.abs(c3_t - c3_d).max()), D_COV)
    say("d", "dense covariance at lag 0 (rows)", "\n%s" % np.round(c0_d, 3))
    say("d", "model covariance at lag 0", "\n%s" % np.round(c0_t, 3))


# --------------------------------------------------------------------------- #
# (e)
# --------------------------------------------------------------------------- #
def crps_ensemble(draws, y):
    """The ensemble CRPS of `draws` `[n, s]` against `y` `[n]`."""
    first = np.abs(draws - y[:, None]).mean(axis=1)
    second = np.abs(draws[:, :, None] - draws[:, None, :]).mean(axis=(1, 2))
    return first - 0.5 * second


def gate_e(n_latent=3, vgp_iterations=1000, site_iterations=500, n_draw=200):
    train, held = geoml.datasets.jura()
    elements = list(train.get("Elements").labels)
    y_t = np.asarray(train.variables["Elements"].get_measurements()[0], float)
    y_h = np.asarray(held.variables["Elements"].get_measurements()[0], float)
    sd = y_h.std(axis=0)

    def table(name, mean, sims, seconds):
        rmse = np.sqrt(np.mean((mean - y_h) ** 2, axis=0)) / sd
        crps = np.stack([crps_ensemble(sims[:, j, :], y_h[:, j])
                         for j in range(len(elements))], axis=1).mean(
            axis=0) / sd
        say("e", "%s trained in %.0f s" % (name, seconds), "")
        for j, el in enumerate(elements):
            say("e", "  %s %s RMSE/sd, CRPS/sd" % (name, el),
                "%.3f %.3f" % (rmse[j], crps[j]))
        say("e", "  %s mean RMSE/sd, CRPS/sd" % name, "%.3f %.3f" % (
            rmse.mean(), crps.mean()))

    # the site model: one variable per metal
    def table_data(source, y):
        df = pd.DataFrame(np.asarray(source.coordinates[np.ones(source.n_data, bool), :]), columns=["X", "Y"])
        for j, el in enumerate(elements):
            df[el] = y[:, j]
        out = geoml.data.PointData(df, ["X", "Y"])
        for el in elements:
            out.add_continuous_variable(el, df[el].values)
        return out

    data = table_data(train, y_t)
    new = table_data(held, y_h)
    geoml.set_seed(11)
    root = sites.SiteInput(data, tr.Isotropic(1.0), fix_transform=True)
    latents = [sites.SiteGP(root, kernel=kr.Matern32())
               for _ in range(n_latent)]
    mixing = sites.SiteMixing(*latents, size=len(elements))
    model = sm.CoregionalGP(
        data, {el: lk.Gaussian() for el in elements}, latent_network=mixing,
        options=md.GPOptions(verbose=False))
    t0 = time.perf_counter()
    model.train_full(site_iterations, batch_size=64)
    seconds = time.perf_counter() - t0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.predict(new, n_sim=n_draw)
    rng = np.random.default_rng(5)
    mean = np.stack([new.variables[el].prediction.values.to_numpy()
                     for el in elements], axis=1)
    sims = np.stack([np.asarray(new.variables[el].get_simulations(), float)
                     for el in elements], axis=1)
    # the stored draws leave the measurement noise out: add it, in data units
    noise = np.array([lik.parameters["noise"].get_value().numpy().item()
                      * lik.warping.parameters["std"].get_value().numpy().item() ** 2
                      for lik in model.likelihoods])
    sims = sims + np.sqrt(noise)[None, :, None] * rng.normal(size=sims.shape)
    table("CoregionalGP (L=%d, n_near default, minibatch 64)" % n_latent, mean, sims, seconds)
    say("e", "  CoregionalGP log likelihood, first / last",
        "%.1f / %.1f" % (model.training_log[0], model.training_log[-1]))

    # VGPNetwork: Linear(BasicGP(size=L), size=7), inducing points at k-means
    geoml.set_seed(11)
    inducing = geoml.data.inducing.from_kmeans(train, 120, seed=0)
    root = gl.BasicInput(inducing, transform=tr.Isotropic(1.0))
    gp = gl.BasicGP(root, size=n_latent, kernel=kr.Matern32())
    leaf = gl.Linear(gp, size=len(elements), unit_norm=False)
    vgp = md.VGPNetwork(train, "Elements",
                        lk.MultivariateGaussian(len(elements)), leaf,
                        options=md.GPOptions(verbose=False))
    t0 = time.perf_counter()
    vgp.train_full(vgp_iterations)
    seconds = time.perf_counter() - t0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vgp.predict(held, n_sim=n_draw, include_noise=True)
    mean = np.stack([held.values("Elements/%s/prediction" % el)
                     for el in elements], axis=1).astype(float)
    sims = np.stack([np.asarray(held.get("Elements/%s" % el)
                                .get_simulations(), float)
                     for el in elements], axis=1)
    table("VGPNetwork (L=%d, 120 inducing points)" % n_latent, mean, sims,
          seconds)
    say("e", "  VGPNetwork bound, first / last", "%.1f / %.1f" % (
        vgp.training_log[0], vgp.training_log[-1]))


# --------------------------------------------------------------------------- #
# (f)
# --------------------------------------------------------------------------- #
def z_statistic(draws, post):
    """The largest |empirical - post| over its standard error, entry by
    entry of the covariance (a Gaussian's: `(p_ii p_jj + p_ij^2) / s`)."""
    emp = np.cov(draws)
    s = draws.shape[1]
    d = np.diag(post)
    se = np.sqrt((np.outer(d, d) + post ** 2) / s)
    return float(np.abs((emp - post) / se).max()), float(
        np.abs(emp - post).max())


def gate_f(n_sim=2000):
    T = _T()
    # (f1) every row in the neighbourhood: three rows jointly, nine entries
    model = T._model(T._data(100, 41), 150)
    newdata, x = T._predict(model, 3, n_sim=n_sim)
    _, _, _, post = T._dense(model, x[:3])
    scale = np.array([
        (lik.warping.backward(tf.constant([[1.0]], tf.float64))
         - lik.warping.backward(tf.constant([[0.0]], tf.float64))
         ).numpy().item() for lik in model.likelihoods])
    draws = np.stack([np.asarray(newdata.variables[name].get_simulations(),
                                 float) for name in T.NAMES], axis=1)
    draws = (draws / scale[None, :, None]).reshape(-1, n_sim)
    z, gap = z_statistic(draws, post)
    say("f", "n_near all, 3 rows x 3 variables: max |z|, max abs gap", "")
    say("f", "  max |z|", z, F_Z)
    say("f", "  max abs gap (posterior entries up to %.2f)"
        % np.abs(post).max(), "%.4f" % gap)

    # (f2) 64 neighbours of 600 rows: each row's 3 x 3 against the
    # neighbourhood's own posterior
    data, x_test, _ = synthetic()
    model = build(data, 64)
    node = model.leaves[0]
    worst = 0.0
    for q in range(3):
        fresh = geoml.data.PointData(
            pd.DataFrame(x_test[q:q + 1], columns=["X", "Y"]), ["X", "Y"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.predict(fresh, n_sim=n_sim, n_near=64)
        draws = np.stack([np.asarray(fresh.variables[name].get_simulations(),
                                     float)[0] for name in T.NAMES])
        # the model's posterior at the row: its neighbourhood, as predict
        x_data = model._transform(model._x).numpy()
        row = model._transform(tf.constant(x_test[q:q + 1], tf.float64)
                               ).numpy()
        found = np.argsort(((x_data - row) ** 2).sum(1))[:64]
        z_all, there, scales, weights = model._prediction_inputs()[0]
        _, _, kriging, cross = nearest._mixed_solve(
            model._kernel, scales, weights,
            tf.constant(x_data[found][None]),
            tf.gather(z_all, found)[None], tf.gather(there, found)[None],
            model._noise(), tf.constant(row[None]), 1e-9)
        wmat = weights.numpy()
        post = wmat @ wmat.T - (kriging[0].numpy() @ cross[0].numpy().T)
        z, gap = z_statistic(draws, post)
        worst = max(worst, z)
        say("f", "  row %d, 64 neighbours: max |z|, max abs gap" % q,
            "%.2f %.4f" % (z, gap))
    say("f", "  64 neighbours, worst max |z|", worst, F_Z)


# --------------------------------------------------------------------------- #
# (g)
# --------------------------------------------------------------------------- #
def snapshot(out):
    """Arrays of the earlier models, to be compared between two trees."""
    import geoml.test.test_nearest_model as tn
    arrays = {}

    def put(name, value):
        arrays[name] = np.asarray(value, dtype=float)

    def keep(model, label, newdata, variables=("V",)):
        for v in variables:
            var = newdata.variables[v]
            for field in ("latent_mean", "latent_variance", "prediction",
                          "noise_variance", "unconditioned", "dispersion"):
                put("%s/%s/%s" % (label, v, field),
                    getattr(var, field).values.to_numpy())
            sims = var.get_simulations()
            if sims is not None:
                put("%s/%s/sims" % (label, v), sims)

    def grids():
        return [geoml.data.Grid2D(start=[0, 0], n=[23, 17], step=[4, 5]),
                geoml.data.Blocks2D(start=[0, 0], n=[19, 14], step=[5, 7],
                                    discretization=[2, 2])]

    data = tn._cloud(150, 4, 2)
    for label, build_model, steps in (
            ("nearest", lambda: md.NearestGP(
                data, "V", kr.Covariance(kr.Matern32(), tr.Isotropic(40.0)),
                n_near=12, options=md.GPOptions(verbose=False)), 15),
            ("sitevgp", lambda: sm.SiteVGP(
                data, "V", lk.Gaussian(),
                sites.SiteGP(sites.SiteInput(data, tr.Isotropic(40.0)),
                             kernel=kr.Matern32(), fix_range=True),
                n_near=12, n_near_predict=12,
                options=md.GPOptions(verbose=False)), 10)):
        geoml.set_seed(11)
        model = build_model()
        model.train(steps) if label == "nearest" else model.train_full(steps)
        put(label + "/log", model.training_log)
        put(label + "/loglik", model.log_likelihood())
        for k, grid in enumerate(grids()):
            for n_sim in (0, 3):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fresh = [geoml.data.Grid2D(
                        start=[0, 0], n=[23, 17], step=[4, 5]),
                        geoml.data.Blocks2D(
                            start=[0, 0], n=[19, 14], step=[5, 7],
                            discretization=[2, 2])][k]
                    model.predict(fresh, n_sim=n_sim)
                keep(model, "%s/%d/%d" % (label, k, n_sim), fresh)
        points = tn._points(40, 7, values=False)
        model.predict(points, n_sim=3)
        keep(model, label + "/points", points)

    # two independent variables, a Gaussian and a Laplace one
    df = pd.DataFrame({"X": data.coordinates[:, 0],
                       "Y": data.coordinates[:, 1],
                       "A": data.variables["V"].measurements.values
                       .to_numpy()})
    df["B"] = np.sin(df["X"] / 15.0) + 0.1 * np.cos(df["Y"] / 9.0)
    two = geoml.data.PointData(df.iloc[:80], ["X", "Y"])
    two.add_continuous_variable("A", df["A"].values[:80])
    two.add_continuous_variable("B", df["B"].values[:80])
    geoml.set_seed(11)
    root = sites.SiteInput(two, tr.Isotropic(40.0))
    leaves = [sites.SiteGP(root, kernel=kr.Matern32(), fix_range=True)
              for _ in range(2)]
    model = sm.SiteVGP(two, {"A": lk.Gaussian(), "B": lk.Laplace()},
                       latent_network=leaves, n_near=12, n_near_predict=12,
                       options=md.GPOptions(verbose=False))
    model.train_sites(20)
    for v, m in zip(("A", "B"), model.models):
        put("two/log/" + v, m.site_log if hasattr(m, "site_log") else [0])
    fresh = geoml.data.Grid2D(start=[0, 0], n=[15, 11], step=[7, 9])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.predict(fresh, n_sim=3)
    keep(model, "two", fresh, ("A", "B"))

    # GP
    geoml.set_seed(11)
    small = tn._points(60, 3)
    gp = md.GP(small, "V", kr.Covariance(kr.Matern32(), tr.Isotropic(40.0)),
               options=md.GPOptions(verbose=False))
    gp.train(10)
    put("gp/log", gp.training_log)
    fresh = geoml.data.Grid2D(start=[0, 0], n=[9, 7], step=[10, 12])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp.predict(fresh, n_sim=3)
    keep(gp, "gp", fresh)
    np.savez(out, **{k.replace("/", "__"): v for k, v in arrays.items()})
    print("g snapshot of %d arrays written to %s from %s" % (
        len(arrays), out, os.path.dirname(geoml.__file__)))


def compare(a, b):
    za, zb = np.load(a), np.load(b)
    assert sorted(za.files) == sorted(zb.files), "different arrays"
    worst, exact = 0.0, 0
    for name in za.files:
        x, y = za[name], zb[name]
        assert x.shape == y.shape, name
        same = np.isnan(x) == np.isnan(y)
        assert same.all(), name
        gap = float(np.abs(x[~np.isnan(x)] - y[~np.isnan(y)]).max()) \
            if (~np.isnan(x)).any() else 0.0
        worst = max(worst, gap)
        exact += int(np.array_equal(x, y, equal_nan=True))
    say("g", "%d arrays, bit-identical" % len(za.files), exact)
    say("g", "largest difference", worst, G_TOL)


if __name__ == "__main__":
    assert geoml.__file__.replace("\\", "/").lower().startswith(
        os.getcwd().replace("\\", "/").lower()), geoml.__file__
    which = sys.argv[1]
    if which == "g-snapshot":
        snapshot(sys.argv[2])
    elif which == "g-compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        globals()["gate_" + which]()
