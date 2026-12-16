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
"""CoregionalGP: correlated latents, several continuous variables.

The reference is the project's own NumPy: the dense joint Gaussian of every
observed value of every variable, `sum_l w_l w_l^T k_l` plus the noises, and
its cokriging (`_dense`). `docs/benchmarks/site_coregional_gates.py` runs the
same gates at full size (`docs/subset-conditioning.md`, "Correlated
variables (V4e)").
"""
import os
import tempfile
import warnings

import numpy as np
import pandas as pd
import tensorflow as tf

import geoml
import geoml.kernels as kr
import geoml.latent.sites as sites
import geoml.likelihood as lk
import geoml.models as md
import geoml.site_models as sm
import geoml.transform as tr
from geoml.test.test_nearest_model import _raises

RANGE = 40.0
NAMES = ["A", "B", "C"]
# the weights of the two latents on the three variables, and the noises
WEIGHTS = np.array([[0.9, 0.2], [0.6, -0.5], [-0.3, 0.8]])
NOISES = np.array([0.10, 0.15, 0.20])


def _matern32(d):
    return (1.0 + 5.0 * d) * np.exp(-5.0 * d)


def _distance(a, b):
    return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))


def _data(n=50, seed=5, missing=(), extra=0):
    """`n` points in a 100 by 100 square with three variables drawn from the
    model (ranges 1 and 0.4 of `RANGE`, `WEIGHTS`, `NOISES`), in data units
    of a shift and a scale of their own. `missing` lists `(variable, rows)`
    pairs left without a value; `extra` rows carry no value of any."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 100, (n + extra, 2))
    g = []
    for r in (1.0, 0.4):
        cov = _matern32(_distance(x / RANGE / r, x / RANGE / r))
        g.append(np.linalg.cholesky(cov + 1e-8 * np.eye(len(x)))
                 @ rng.normal(size=len(x)))
    f = np.stack(g, axis=1) @ WEIGHTS.T
    z = f + np.sqrt(NOISES) * rng.normal(size=f.shape)
    df = pd.DataFrame(x, columns=["X", "Y"])
    for m, name in enumerate(NAMES):
        df[name] = 3.0 * (m + 1) + (1.0 + m) * z[:, m]
    for name, rows in missing:
        df.loc[list(rows), name] = np.nan
    if extra:
        df.loc[n:, NAMES] = np.nan
    data = geoml.data.PointData(df, ["X", "Y"])
    for name in NAMES:
        data.add_continuous_variable(name, df[name].values)
    return data


def _model(data=None, n_near=100, n_near_predict=None, weights=WEIGHTS,
           ranges=(1.0, 0.4), noises=NOISES, kernels=None, names=NAMES,
           fix_weights=False, jitter=1e-12, seed=11, **kwargs):
    """A `CoregionalGP` of the latents `ranges` (in units of `RANGE`, the
    root's transform held), with the given weights and noises."""
    geoml.set_seed(seed)
    data = _data() if data is None else data
    root = sites.SiteInput(data, tr.Isotropic(RANGE), fix_transform=True)
    latents = [sites.SiteGP(root, kernel=(kr.Matern32() if kernels is None
                                          else kernels[i]), isotropic=True)
               for i in range(len(ranges))]
    for node, r in zip(latents, ranges):
        node.parameters["ranges"].set_value(np.full([1, 1, 1], r))
    mixing = sites.SiteMixing(*latents, size=len(names))
    mixing.parameters["weights"].set_value(weights)
    if fix_weights:
        mixing.parameters["weights"].fix()
    likelihoods = [lk.Gaussian() for _ in names]
    model = sm.CoregionalGP(
        data, dict(zip(names, likelihoods)), latent_network=mixing,
        n_near=n_near,
        n_near_predict=n_near if n_near_predict is None else n_near_predict,
        options=md.GPOptions(verbose=False, jitter=jitter), **kwargs)
    for likelihood, noise in zip(likelihoods, noises):
        likelihood.parameters["noise"].set_value(np.full([1, 1, 1], noise))
    return model


def _dense(model, x_new=None):
    """The exact model at the model's parameters, in NumPy: the log
    likelihood of the warped values (with the warpings' log-derivatives)
    and, at `x_new` `[q, 2]`, the latent mean and variance (noise included)
    of every variable `[q, M]`, and the posterior covariance of the latent
    field's outputs `[q M, q M]`."""
    node = model.leaves[0]
    w = node.parameters["weights"].get_value().numpy()
    r = node.ranges().numpy()
    # from the likelihoods' own parameters, not the model's accessor
    noise = np.array([lik.parameters["noise"].get_value().numpy().item()
                      for lik in model.likelihoods])
    xs = node.root.transform(model._x).numpy()
    z, log_derivative = (a.numpy() for a in model._warped())
    there = model._there.numpy() > 0
    n, m_out = z.shape

    def covariance(a, b):
        out = np.zeros((len(a), m_out, len(b), m_out))
        for l in range(len(r)):
            k = _matern32(_distance(a / r[l], b / r[l]))
            out += k[:, None, :, None] * np.outer(w[:, l], w[:, l])[
                None, :, None, :]
        return out.reshape(len(a) * m_out, len(b) * m_out)

    entries = there.ravel()
    k = covariance(xs, xs)[np.ix_(entries, entries)] \
        + np.diag(np.tile(noise, n)[entries])
    values = z.ravel()[entries]
    chol = np.linalg.cholesky(k)
    solved = np.linalg.solve(chol, values)
    log_lik = -0.5 * (solved @ solved + 2 * np.log(np.diag(chol)).sum()
                      + len(values) * np.log(2 * np.pi)) \
        + (log_derivative * there).sum()
    if x_new is None:
        return log_lik
    xq = node.root.transform(tf.constant(x_new, tf.float64)).numpy()
    cross = covariance(xq, xs)[:, entries]
    gain = np.linalg.solve(chol.T, np.linalg.solve(chol, cross.T)).T
    mean = (gain @ values).reshape(len(xq), m_out)
    prior = covariance(xq, xq)
    post = prior - gain @ cross.T
    var = np.diag(post).reshape(len(xq), m_out) + noise
    return log_lik, mean, var, post


def _grid_points(q=12, seed=2):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.uniform(0, 100, (q, 2)), columns=["X", "Y"])
    return geoml.data.PointData(df, ["X", "Y"]), df.values


def _predicted(model, newdata, field):
    return np.stack([getattr(newdata.variables[name], field).values
                     .to_numpy() for name in model.variables], axis=1)


def _predict(model, q=12, n_sim=0, **kwargs):
    newdata, x = _grid_points(q)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.predict(newdata, n_sim=n_sim, **kwargs)
    return newdata, x


# --------------------------------------------------------------------------- #
# (a) with every row in the neighbourhood it is the exact model
# --------------------------------------------------------------------------- #
def _check_dense(model):
    log_lik = float(model.log_likelihood())
    newdata, x = _predict(model)
    reference, mean, var, _ = _dense(model, x)
    assert abs(log_lik - reference) <= 1e-8, (log_lik, reference)
    gap = np.abs(_predicted(model, newdata, "latent_mean") - mean).max()
    assert gap <= 1e-6, gap
    gap = np.abs(_predicted(model, newdata, "latent_variance") - var).max()
    assert gap <= 1e-6, gap


def test_all_the_rows_in_the_neighbourhood_is_the_dense_model():
    _check_dense(_model())


def test_the_dense_model_with_values_missing_from_some_variables():
    """Heterotopic data: a row may carry some variables and not others, and
    a row with none is left out."""
    data = _data(50, 6, missing=[("A", range(0, 50, 3)),
                                 ("B", range(1, 50, 4)), ("C", [7, 8, 10])],
                 extra=3)
    model = _model(data)
    assert model._n_data == 50
    assert int(model._there.numpy().sum()) < 150
    _check_dense(model)


# --------------------------------------------------------------------------- #
# (b) one latent a variable with fixed identity weights: independent variables
# --------------------------------------------------------------------------- #
def _independent(data, n_near, n_near_predict, noises=NOISES):
    """`SiteVGP`'s independent variables on three latents of the ranges of
    `_model`'s first, the V4a container."""
    geoml.set_seed(11)
    root = sites.SiteInput(data, tr.Isotropic(RANGE), fix_transform=True)
    leaves = [sites.SiteGP(root, kernel=kr.Matern32(), isotropic=True)
              for _ in NAMES]
    for leaf in leaves:
        leaf.parameters["ranges"].set_value(np.full([1, 1, 1], 0.7))
    likelihoods = [lk.Gaussian() for _ in NAMES]
    model = sm.SiteVGP(
        data, dict(zip(NAMES, likelihoods)), latent_network=leaves,
        n_near=n_near, n_near_predict=n_near_predict,
        options=md.GPOptions(verbose=False, jitter=1e-12))
    for likelihood, noise in zip(likelihoods, noises):
        likelihood.parameters["noise"].set_value(np.full([1, 1, 1], noise))
    return model


def _identity(data, n_near, n_near_predict):
    return _model(data, n_near, n_near_predict, weights=np.eye(3),
                  ranges=(0.7, 0.7, 0.7), fix_weights=True)


def test_identity_weights_are_the_independent_variables():
    data = _data(50, 8)
    joint = _identity(data, 100, 100)
    separate = _independent(data, 100, 100)
    total = sum(float(member.log_likelihood()) for member in separate.models)
    assert abs(float(joint.log_likelihood()) - total) <= 1e-8
    for n_sim in (0, 3):
        for n_near in (100, 15):
            newdata_a, _ = _predict(_identity(data, 100, n_near), 12, n_sim)
            newdata_b, _ = _predict(_independent(data, 100, n_near), 12,
                                    n_sim)
            for name in NAMES:
                for field in ("latent_mean", "latent_variance", "prediction",
                              "noise_variance"):
                    a = getattr(newdata_a.variables[name], field).values
                    b = getattr(newdata_b.variables[name], field).values
                    assert np.abs(a.to_numpy() - b.to_numpy()).max() <= 1e-8, \
                        (name, field, n_near)
                if n_sim:
                    a = newdata_a.variables[name].get_simulations()
                    b = newdata_b.variables[name].get_simulations()
                    assert np.abs(np.asarray(a, float)
                                  - np.asarray(b, float)).max() <= 1e-8


def test_identity_weights_with_missing_values_are_the_independent_variables():
    data = _data(50, 9, missing=[("A", range(0, 50, 3)),
                                 ("C", range(2, 50, 4))])
    joint = _identity(data, 100, 100)
    separate = _independent(data, 100, 100)
    total = sum(float(member.log_likelihood()) for member in separate.models)
    assert abs(float(joint.log_likelihood()) - total) <= 1e-8
    newdata_a, _ = _predict(joint)
    newdata_b, _ = _predict(separate)
    for name in NAMES:
        for field in ("latent_mean", "latent_variance"):
            a = getattr(newdata_a.variables[name], field).values.to_numpy()
            b = getattr(newdata_b.variables[name], field).values.to_numpy()
            assert np.abs(a - b).max() <= 1e-8, (name, field)


# --------------------------------------------------------------------------- #
# the other behaviour
# --------------------------------------------------------------------------- #
def test_a_variable_borrows_from_the_others():
    """Correlated variables: where only A was measured, B is predicted with a
    smaller variance than the same B from its own data alone."""
    data = _data(50, 10, missing=[("B", range(0, 50, 2))])
    joint = _model(data, 100)
    alone = _model(data, 100, weights=np.eye(3), ranges=(0.7, 0.7, 0.7),
                   fix_weights=True)
    newdata_a, _ = _predict(joint)
    newdata_b, _ = _predict(alone)
    a = newdata_a.variables["B"].latent_variance.values.to_numpy()
    b = newdata_b.variables["B"].latent_variance.values.to_numpy()
    assert (a < b).mean() > 0.9, (a, b)


def test_a_model_trains_and_keeps_fixed_weights_fixed():
    data = _data(40, 12)
    model = _model(data, 12, fix_weights=True, weights=np.eye(3)[:, :2])
    model.set_learning_rate(0.05)
    before = [p.get_value().numpy().copy() for p in model._all_parameters]
    model.train_full(8)
    after = [p.get_value().numpy() for p in model._all_parameters]
    assert model.training_log[-1] > model.training_log[0]
    weights = model.leaves[0].parameters["weights"]
    assert np.array_equal(weights.get_value().numpy(), np.eye(3)[:, :2])
    assert any(np.abs(a - b).max() > 0 for a, b in zip(before, after))
    # the weights train when they are free, and minibatches are allowed
    free = _model(data, 12, weights=np.full((3, 2), 0.5))
    free.set_learning_rate(0.05)
    free.train_full(5, batch_size=20)
    assert np.abs(free.leaves[0].parameters["weights"].get_value().numpy()
                  - 0.5).max() > 1e-4


def test_a_saved_model_opens_with_the_same_answers():
    data = _data(40, 13, missing=[("B", range(0, 40, 3))])
    model = _model(data, 12, 20)
    model.set_learning_rate(0.05)
    model.train_full(3)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model")
        model.save(path)
        opened = md._GPModel.open(path)
    assert type(opened) is sm.CoregionalGP
    assert abs(float(model.log_likelihood())
               - float(opened.log_likelihood())) <= 1e-9
    newdata_a, _ = _predict(model, n_sim=2)
    newdata_b, _ = _predict(opened, n_sim=2)
    for name in NAMES:
        for field in ("latent_mean", "latent_variance", "prediction"):
            a = getattr(newdata_a.variables[name], field).values.to_numpy()
            b = getattr(newdata_b.variables[name], field).values.to_numpy()
            assert np.abs(a - b).max() <= 1e-9, (name, field)
        a = np.asarray(newdata_a.variables[name].get_simulations(), float)
        b = np.asarray(newdata_b.variables[name].get_simulations(), float)
        assert np.abs(a - b).max() <= 1e-9


def test_realizations_keep_the_cross_correlation():
    """The empirical covariance of 2000 draws of the three outputs at a few
    rows against the model's posterior covariance; every row is in the
    neighbourhood, so the posterior is the exact one."""
    model = _model(_data(30, 14), 100, noises=3 * NOISES)
    newdata, x = _predict(model, 3, n_sim=2000)
    _, _, _, post = _dense(model, x)
    draws = np.stack([np.asarray(newdata.variables[name].get_simulations(),
                                 float) for name in NAMES], axis=1)  # [q, M, s]
    # the draws are in data units and the covariance in the latent ones; the
    # warping is linear here
    scale = np.array([(lik.warping.backward(tf.constant([[1.0]], tf.float64))
                       - lik.warping.backward(tf.constant([[0.0]], tf.float64))
                       ).numpy().item() for lik in model.likelihoods])
    # one entry per (row, variable), in the dense reference's order
    flat = (draws / scale[None, :, None]).reshape(-1, draws.shape[2])
    empirical = np.cov(flat)
    # in standard errors of a covariance entry, sqrt((c_ij^2 + c_ii c_jj) / n)
    d = np.diag(post)
    se = np.sqrt((post ** 2 + d[:, None] * d[None, :]) / flat.shape[1])
    z = np.abs(empirical - post) / se
    assert z.max() <= 4.5, z.max()
    assert np.abs(empirical - post).max() <= 0.05


def test_a_likelihood_that_is_not_gaussian_is_refused():
    data = _data(30, 15)
    root = sites.SiteInput(data, tr.Isotropic(RANGE))
    mixing = sites.SiteMixing(sites.SiteGP(root), sites.SiteGP(root), size=3)
    _raises(NotImplementedError,
            lambda: sm.CoregionalGP(
                data, {"A": lk.Gaussian(), "B": lk.Laplace(),
                       "C": lk.Gaussian()}, latent_network=mixing),
            "Gaussian likelihood")
    _raises(ValueError,
            lambda: sm.CoregionalGP(
                data, {"A": lk.Gaussian(), "B": lk.Gaussian()},
                latent_network=mixing), "3 outputs")
    leaf = sites.SiteGP(root)
    _raises(ValueError,
            lambda: sm.CoregionalGP(
                data, {"A": lk.Gaussian(), "B": lk.Gaussian(),
                       "C": lk.Gaussian()}, latent_network=leaf),
            "SiteMixing")
