"""The expectations a gridded model's site update reads off a likelihood.

Each supported likelihood's expected smoothed log-likelihood against a
brute-force reference -- the residual and the latent integrated on a fine
trapezoid grid -- across latent variances and residuals from small to
large, which is the check of where the nested Gauss-Hermite falls short;
the derivatives against finite differences; and the Gauss-Newton precision
against its closed forms.
"""
import numpy as np
import pytest
import tensorflow as tf

import geoml.likelihood as lk
from geoml.gridded import expectations as ex

LIKELIHOODS = {
    "gaussian": lambda: lk.Gaussian(),
    "laplace": lambda: lk.Laplace(),
    "student": lambda: lk.StudentT(),
    "huber": lambda: lk.Huber(),
    "epsilon": lambda: lk.EpsilonInsensitive(),
    "bernoulli": lambda: lk.Bernoulli(shift=0.3),
}
# (latent mean, latent variance, residual variance, measurement)
# (the last three are the hard ones: a latent wide next to the noise's
# kink or peak, which plain Gauss-Hermite missed by up to 0.5 nat)
CASES = [(0.2, 0.01, 1e-4, 0.5), (-0.4, 0.5, 0.05, 0.1), (1.0, 2.0, 0.3, -1.2),
         (0.0, 1e-4, 1e-6, 0.0), (0.5, 0.2, 0.0, 2.5), (0.0, 0.05, 0.01, 0.0),
         (0.0, 0.01, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0)]


def _log_density(likelihood, y, f):
    if isinstance(likelihood, lk.Bernoulli):
        shift = float(likelihood.parameters["shift"].get_value())
        slope = float(likelihood.parameters["slope"].get_value())
        from scipy.stats import norm
        z = slope * (f + shift)
        return norm.logcdf(z) if y > 0.5 else norm.logcdf(-z)
    d = likelihood._make_distribution(tf.constant(f[None, None, :]))
    return np.asarray(d.log_prob(tf.constant([[[y]]], tf.float64)))[0, 0]


def _reference(likelihood, mu, var, tau2, y):
    sd = np.sqrt(var)
    phi = np.linspace(mu - 9 * sd, mu + 9 * sd, 801)
    w_phi = np.exp(-0.5 * ((phi - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
    if tau2 == 0.0:
        smoothed = _log_density(likelihood, y, phi)
    else:
        t = np.sqrt(tau2)
        e = np.linspace(-9 * t, 9 * t, 801)
        w_e = np.exp(-0.5 * (e / t) ** 2) / (t * np.sqrt(2 * np.pi))
        grid = (phi[:, None] + e[None, :]).ravel()
        log_p = _log_density(likelihood, y, grid).reshape(len(phi), len(e))
        top = log_p.max(axis=1, keepdims=True)
        smoothed = top[:, 0] + np.log(np.trapezoid(
            np.exp(log_p - top) * w_e[None, :], e, axis=1))
    return np.trapezoid(smoothed * w_phi, phi)


@pytest.mark.parametrize("name", LIKELIHOODS)
def test_the_expectation_matches_brute_force(name):
    likelihood = LIKELIHOODS[name]()
    for mu, var, tau2, y in CASES:
        if name == "bernoulli":
            y = 1.0 if y > 0 else 0.0
        out = float(ex.expected_log_likelihood(
            likelihood, tf.constant([y], tf.float64),
            tf.constant([mu], tf.float64), tf.constant([var], tf.float64),
            tf.constant([tau2], tf.float64))[0])
        reference = _reference(likelihood, mu, var, tau2, y)
        assert abs(out - reference) <= 5e-4 * max(1.0, abs(reference)), \
            (name, mu, var, tau2, y, out, reference)


@pytest.mark.parametrize("name", LIKELIHOODS)
def test_the_derivatives_are_finite_differences(name):
    likelihood = LIKELIHOODS[name]()
    y = tf.constant([0.3, 1.0], tf.float64)
    if name == "bernoulli":
        y = tf.constant([1.0, 0.0], tf.float64)
    mu = tf.constant([0.1, -0.6], tf.float64)
    var = tf.constant([0.4, 0.05], tf.float64)
    tau2 = tf.constant([0.02, 0.1], tf.float64)
    _, a, b = ex.site_derivatives(likelihood, y, mu, var, tau2)
    h = 1e-5
    for i in range(2):
        step = tf.one_hot(i, 2, dtype=tf.float64) * h
        da = (ex.expected_log_likelihood(likelihood, y, mu + step, var, tau2)
              - ex.expected_log_likelihood(likelihood, y, mu - step, var,
                                           tau2))[i] / (2 * h)
        db = (ex.expected_log_likelihood(likelihood, y, mu, var + step, tau2)
              - ex.expected_log_likelihood(likelihood, y, mu, var - step,
                                           tau2))[i] / (2 * h)
        assert abs(float(a[i]) - float(da)) <= 1e-5 * max(1.0, abs(float(da)))
        assert abs(float(b[i]) - float(db)) <= 1e-5 * max(1.0, abs(float(db)))


def test_the_gauss_newton_precision_is_the_fisher_information():
    tau2 = tf.constant([0.0, 0.5], tf.float64)
    mu = tf.constant([0.0, 0.0], tf.float64)
    var = tf.constant([1e-8, 1e-8], tf.float64)
    gaussian = lk.Gaussian()
    noise = float(np.ravel(gaussian.parameters["noise"].get_value())[0])
    np.testing.assert_allclose(
        ex.gauss_newton_precision(gaussian, mu, var, tau2).numpy(),
        1.0 / (noise + tau2.numpy()), rtol=1e-12)
    # the probit at f = 0, no residual: pdf(0)² / (1/4)
    probit = lk.Bernoulli()
    fisher = float(ex.gauss_newton_precision(probit, mu[:1], var[:1],
                                             tau2[:1])[0])
    assert np.isclose(fisher, (1 / np.sqrt(2 * np.pi)) ** 2 / 0.25,
                      rtol=1e-6)
    laplace = lk.Laplace()
    scale = float(np.ravel(laplace.parameters["scale"].get_value())[0])
    assert np.isclose(float(ex.gauss_newton_precision(
        laplace, mu[:1], var[:1], tau2[:1])[0]), 1.0 / (2 * scale ** 2))


def test_the_probits_fisher_information_stays_finite_in_the_tails():
    probit = lk.Bernoulli()
    mu = tf.constant([-40.0, -8.0, 0.0, 8.0, 40.0], tf.float64)
    fisher = ex.gauss_newton_precision(
        probit, mu, tf.fill([5], tf.constant(1e-6, tf.float64)),
        tf.zeros(5, tf.float64)).numpy()
    fisher = fisher.astype(np.float64)
    assert np.all(np.isfinite(fisher)) and np.all(fisher >= 0.0)
    # far out it decays, as pdf(z) z does
    assert fisher[0] < fisher[1] < fisher[2] and fisher[4] < fisher[3]


def test_an_unsupported_likelihood_is_refused():
    with pytest.raises(NotImplementedError):
        ex.check(lk.Gamma())
