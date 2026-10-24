"""`GriddedVGP` under non-Gaussian likelihoods: the sites, their CVI updates
and the evidence lower bound they define.

The site-form bound against a brute-force one -- the expected
log-likelihood under the posterior's marginals minus the Kullback-Leibler
divergence of the posterior over the grid, both dense; the E-step reaching
a fixed point and raising the bound; the damped and Gauss-Newton updates
taking over when the step is too large; a probit model separating two
classes and a Student's t model resisting outliers better than a Gaussian
one; a save keeping its sites; and the large-n marginals agreeing with the
dense ones.
"""
import numpy as np
import pytest
import tensorflow as tf

import geoml
import geoml.gridded as gridded
import geoml.gridded.model as gm
import geoml.gridded.posterior as gp
from geoml.gridded import expectations as ex


def _field(x):
    return np.sin(x[:, 0] / 1.5) + 0.5 * np.cos(x[:, 1] / 2.0)


def _data(n=150, seed=0, kind="student", outliers=0.0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 10.0, (n, 2))
    f = _field(x)
    data = geoml.data.PointData.from_array(x)
    if kind == "bernoulli":
        data.add_binary_variable("V", ["high", "low"],
                                 np.where(f > 0.0, "high", "low"))
        return data
    y = f + 0.2 * rng.standard_normal(n)
    bad = rng.random(n) < outliers
    y[bad] += rng.choice([-1, 1], bad.sum()) * 3.0
    data.add_continuous_variable("V", y)
    return data


def _model(data, likelihood, spacing=0.4):
    geoml.set_seed(5)
    node = gridded.GP(spacing=[spacing, spacing],
                      kernel=geoml.kernels.Matern32())
    model = gridded.GriddedVGP(data, {"V": likelihood}, node,
                               options=geoml.models._ModelOptions(
                                   verbose=False))
    node.parameters["ranges"].set_value([6.0, 6.0])
    return model


def _student():
    likelihood = geoml.likelihood.StudentT(geoml.warping.Identity(1))
    likelihood.parameters["scale"].set_value(np.full([1, 1, 1], 0.2))
    return likelihood


def test_the_site_form_bound_is_the_dense_bound():
    model = _model(_data(n=60), _student(), spacing=0.8)
    model.e_step(sweeps=5)
    value, _, _ = model._elbo([1, 2])
    # dense: q(u) = N(m, S) over the grid, S⁻¹ = Σ⁻¹ + Wᵀ B W, m = S Wᵀ B ỹ
    prior = model.leaf.prior(tf.float64)
    w = gridded.interpolation.Interpolation(
        model.leaf.grid, model.leaf.to_frame(model.data.coordinates),
        tf.float64)
    rows = w.to_dense().numpy()
    sigma = prior.matvec(tf.eye(prior.size, dtype=tf.float64)).numpy()
    beta = np.asarray(model.parameters["site_precision"].get_value())
    ytilde = np.asarray(model.parameters["site_location"].get_value()) / beta
    k = rows @ sigma @ rows.T
    gain = np.linalg.solve(k + np.diag(1.0 / beta), rows @ sigma).T
    m = gain @ ytilde
    s = sigma - gain @ rows @ sigma
    mean, variance = rows @ m, np.einsum("nu,uv,nv->n", rows, s, rows)
    residual, _ = prior.residual(w)
    expected = ex.expected_log_likelihood(
        model.likelihoods[0], tf.constant(model.y[:, 0]),
        tf.constant(mean), tf.constant(variance), residual)
    chol_s = np.linalg.cholesky(s + 1e-12 * np.eye(len(s)))
    chol_p = np.linalg.cholesky(sigma + 1e-12 * np.eye(len(s)))
    kl = 0.5 * (np.trace(np.linalg.solve(sigma, s))
                + m @ np.linalg.solve(sigma, m) - len(m)) \
        + np.sum(np.log(np.diag(chol_p))) - np.sum(np.log(np.diag(chol_s)))
    assert abs(value - (float(tf.reduce_sum(expected)) - kl)) \
        <= 1e-2 * max(1.0, abs(value))


def test_the_e_step_reaches_a_fixed_point_and_raises_the_bound():
    model = _model(_data(), _student())
    start, _ = model.log_likelihood()
    # a Student's t is not log-concave and settles slowly (the research's
    # E6: a residual change of 1e-3 after 40 sweeps on outliers), so the
    # fixed point is asked for to 1e-4 here
    record = model.e_step(tolerance=1e-4)
    assert record["converged"] and record["update"] == "cvi"
    end, _ = model.log_likelihood()
    assert end > start
    again = model.e_step(sweeps=3, tolerance=1e-4)
    assert again["converged"] and again["sweeps"] <= 2


def test_a_step_too_large_hands_over_to_the_fallbacks(monkeypatch):
    # the research's E6: a full step without warm-up clips nearly every
    # Student's t site and diverges
    monkeypatch.setattr(gm, "STEP", 1.0)
    monkeypatch.setattr(gm, "WARM_UP", 0)
    model = _model(_data(outliers=0.1), _student())
    record = model.e_step(sweeps=40)
    assert record["update"] in ("damped", "gauss-newton")
    assert np.all(np.isfinite(model.parameters["site_location"].get_value()))
    value, _ = model.log_likelihood()
    assert np.isfinite(value)


def test_a_probit_model_separates_the_classes():
    data = _data(n=200, kind="bernoulli")
    model = _model(data, geoml.likelihood.Bernoulli())
    model.train(evaluations=12, epochs=2)
    test = np.random.default_rng(9).uniform(1.0, 9.0, (200, 2))
    target = geoml.data.PointData.from_array(test)
    model.predict(target, n_sim=4)
    probability = np.asarray(target.variables["V"].probability.values)
    # which label the indicator calls one, read off the training data
    indicator = np.asarray(data.variables["V"].indicator.values)
    high = bool(indicator[_field(data.coordinates) > 0.0].mean() > 0.5)
    accuracy = np.mean((probability > 0.5) == ((_field(test) > 0.0) == high))
    assert accuracy > 0.85
    # the research's E6: a probit takes some 40 sweeps to a change of 1e-6
    assert model.e_step_log[-1]["change"] < 1e-3


def test_a_students_t_resists_outliers_better_than_a_gaussian():
    data = _data(n=200, outliers=0.08)
    test = np.random.default_rng(9).uniform(1.0, 9.0, (300, 2))
    rmse = {}
    for name, likelihood in (("student", _student()),
                             ("gaussian", geoml.likelihood.Gaussian(
                                 geoml.warping.Identity(1)))):
        model = _model(data, likelihood)
        model.train(evaluations=12, epochs=2)
        target = geoml.data.PointData.from_array(test)
        model.predict(target, n_sim=4)
        latent = np.asarray(target.variables["V"].latent_mean.values)
        rmse[name] = np.sqrt(np.mean((latent - _field(test)) ** 2))
    assert rmse["student"] < rmse["gaussian"]


def test_a_reopened_model_keeps_its_sites(tmp_path):
    model = _model(_data(), _student())
    model.e_step()
    first, second = geoml.data.PointData.from_array(
        np.random.default_rng(3).uniform(1, 9, (30, 2))), \
        geoml.data.PointData.from_array(
            np.random.default_rng(3).uniform(1, 9, (30, 2)))
    model.predict(first, n_sim=4)
    model.save(tmp_path / "student")
    reopened = geoml.models.VGPNetwork.open(tmp_path / "student")
    np.testing.assert_array_equal(
        reopened.parameters["site_precision"].get_value(),
        model.parameters["site_precision"].get_value())
    reopened.predict(second, n_sim=4)
    np.testing.assert_allclose(np.asarray(second.variables["V"].simulations),
                               np.asarray(first.variables["V"].simulations),
                               atol=1e-5)


def test_the_large_n_marginals_agree_with_the_dense_ones(monkeypatch):
    model = _model(_data(), _student())
    model.e_step(sweeps=3)
    prior = model.leaf.prior(model.dtype)
    residual, _ = prior.residual(model._interpolation)
    beta, ytilde = model._sites(prior, residual)
    dense = model._data_marginals(
        gp.SitePosterior(prior, model._interpolation, beta), ytilde,
        residual)
    monkeypatch.setattr(gp, "DENSE_MAX", 50)
    iterative = model._data_marginals(
        gp.SitePosterior(prior, model._interpolation, beta), ytilde,
        residual)
    np.testing.assert_allclose(iterative[0], dense[0], atol=1e-3)
    assert np.all(np.abs(iterative[1] - dense[1]) <= 0.02 + 0.3 * dense[1])
