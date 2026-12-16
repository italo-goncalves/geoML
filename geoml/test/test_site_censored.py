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
"""SiteVGP with a Gaussian likelihood and censored data (step V4g).

The reference is the project's own NumPy: dense conditional-variational
inference with a site on each censored datum and the exact data as Gaussian
data (`dense_censored`), its targets the closed derivatives of
`E log Phi((c - f) / s)` by 64-node Gauss-Hermite quadrature.
`docs/benchmarks/site_censored_gates.py` runs the problems at full size.
"""
import os
import tempfile
import warnings

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import special

import geoml
import geoml.kernels as kr
import geoml.latent.sites as sites
import geoml.likelihood as lk
import geoml.models as md
import geoml.site_models as sm
import geoml.transform as tr
import geoml.warping as wp
from geoml.test.test_nearest_model import _raises
from geoml.test.test_site_fit import dense_k, dense_predict, JIT

NOISE = 0.05
RANGE = 3.0
# the likelihood's own 64 Gauss-Hermite nodes and weights, as NumPy
NODES, WEIGHTS = lk._ROOTS_64.numpy(), lk._WEIGHTS_64.numpy()
FLOOR = sites.SITE_FLOOR


# --------------------------------------------------------------------------- #
# the reference
# --------------------------------------------------------------------------- #
def censored_terms(m, v, c, side, s):
    """`ell`, `d ell / d m` and `-2 d ell / d v` of `E log Phi(a)` over
    `f ~ N(m, v)`, `a = -side (c - f) / s`: the probability that a value
    with noise `s` lies below (`side` -1) or above (+1) the limit `c`, by
    64-node Gauss-Hermite quadrature, `f = m + sqrt(2 v) x_i`, with the
    derivatives of that sum (the likelihood's own `log_lik` differentiated
    by autodiff is the same sum)."""
    x = NODES[None, :]
    f = m[:, None] + np.sqrt(2.0 * v)[:, None] * x
    a = -side[:, None] * (c[:, None] - f) / s
    log_phi = special.log_ndtr(a)
    r = np.exp(-0.5 * a ** 2 - 0.5 * np.log(2.0 * np.pi) - log_phi)
    slope = side[:, None] / s * r                      # d log Phi / d f
    return ((log_phi * WEIGHTS).sum(1), (slope * WEIGHTS).sum(1),
            -2.0 * (slope * x / np.sqrt(2.0 * v)[:, None] * WEIGHTS).sum(1))


def marginals(k, k0, lam, eta):
    """The posterior mean and variance at the data's own places, the
    model's algebra: `k` is the data's covariance with the jitter on its
    diagonal and `k0` without it (a row's own covariance with the data
    carries none)."""
    return dense_predict(k, k0, lam, eta, 1.0)


def dense_censored(k, k0, z, codes, noise, tol=1e-13, max_sweeps=4000,
                   damping=0.5):
    """The dense mean-field fixed point on all the data: the exact ones
    (`codes` 0) are Gaussian data of precision `1 / noise` and natural mean
    `z / noise`, the censored ones have a site each, moved by the damped
    step from the marginals of the posterior of every site. `z` `[n]` are
    the values, and the limits, on the latent scale."""
    exact = codes == 0
    lam = np.where(exact, 1.0 / noise, 0.0)
    eta = np.where(exact, z / noise, 0.0)
    for _ in range(max_sweeps):
        m, v = marginals(k, k0, lam, eta)
        _, g, h = censored_terms(m[~exact], v[~exact], z[~exact],
                                 codes[~exact], np.sqrt(noise))
        new_lam, new_eta = lam.copy(), eta.copy()
        new_lam[~exact] = np.maximum(
            (1 - damping) * lam[~exact] + damping * h, FLOOR)
        new_eta[~exact] = (1 - damping) * eta[~exact] \
            + damping * (g + h * m[~exact])
        move = max(np.abs(new_lam - lam).max(), np.abs(new_eta - eta).max())
        lam, eta = new_lam, new_eta
        if move < tol:
            break
    return lam, eta


# --------------------------------------------------------------------------- #
# the problems
# --------------------------------------------------------------------------- #
def censored_data(n=60, seed=5, below=0.2, above=0.1, noise_sd=0.2,
                  variables=("V",)):
    """`n` points in a square of side 10, a smooth field and noise; the
    lowest `below` of the values are known to lie below a limit and the
    highest `above` above one (the limit is the number the container
    holds). Returns the container and the truth."""
    rs = np.random.default_rng(seed)
    x = rs.uniform(0, 10, (n, 2))
    truth = np.sin(x[:, 0] / 2) + np.cos(x[:, 1] / 3)
    y = truth + noise_sd * rs.normal(size=n)
    low, high = np.quantile(y, [below, 1.0 - above])
    codes = np.where(y < low, -1.0, np.where(y > high, 1.0, 0.0))
    if above == 0:
        codes[codes > 0] = 0.0
    observed = np.where(codes < 0, low, np.where(codes > 0, high, y))
    frame = pd.DataFrame({"X": x[:, 0], "Y": x[:, 1]})
    data = geoml.data.PointData(frame, ["X", "Y"])
    for name in variables:
        data.add_continuous_variable(name, observed, censoring=codes)
    return data, truth, codes


def make_model(data, n_near=60, n_near_predict=None, noise=NOISE,
               warping="identity", kernel=kr.Matern32, variable="V",
               seed=3):
    """A `SiteVGP` with a Gaussian likelihood of the given noise, held,
    on a kernel of range `RANGE` (the transform's, the leaf's held at one)."""
    geoml.set_seed(seed)
    likelihood = lk.Gaussian(wp.Identity(1) if warping == "identity"
                             else warping)
    leaf = sites.SiteGP(sites.SiteInput(data, tr.Isotropic(RANGE)),
                        kernel=kernel(), fix_range=True)
    model = sm.SiteVGP(
        data, variable, likelihood, leaf, n_near=n_near,
        n_near_predict=n_near if n_near_predict is None else n_near_predict,
        options=md.GPOptions(verbose=False))
    likelihood.parameters["noise"].set_value(np.full([1, 1, 1], noise))
    return model


def reference_sites(model, noise=NOISE, kname="matern32", **kwargs):
    """The dense fixed point at the model's own coordinates, jitter,
    values and codes, and its covariance."""
    x = model._transform(model._x).numpy()
    k = dense_k(kname, x, 1.0, 1.0)
    k[np.diag_indices_from(k)] += model.options.jitter - JIT
    k0 = k - model.options.jitter * np.eye(len(k))
    z = model.warping.forward(model._y)[0].numpy()[:, 0]
    codes = model._codes.numpy()
    return x, k, z, codes, dense_censored(k, k0, z, codes, noise, **kwargs)


def predicted(model, places, n_sim=2):
    frame = pd.DataFrame({"X": places[:, 0], "Y": places[:, 1]})
    where = geoml.data.PointData(frame, ["X", "Y"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.predict(where, n_sim=n_sim)
    variable = where.variables["V"]
    return (variable.latent_mean.values.to_numpy(),
            variable.latent_variance.values.to_numpy(), where)


# --------------------------------------------------------------------------- #
# (a) every datum a neighbour: dense inference
# --------------------------------------------------------------------------- #
def test_all_the_sites_are_dense_inference():
    data, _, codes = censored_data()
    assert (codes < 0).any() and (codes > 0).any()
    model = make_model(data)
    assert model.train_sites(max_sweeps=600, tolerance=1e-12)
    lam, eta = model.sites()
    x, k, z, codes, (ref_lam, ref_eta) = reference_sites(model)
    assert np.abs(lam - ref_lam).max() <= 1e-8
    assert np.abs(eta - ref_eta).max() <= 1e-8
    places = np.random.default_rng(2).uniform(0, 10, (30, 2))
    mean, var, _ = predicted(model, places)
    q = model._transform(tf.constant(places)).numpy()
    d = np.sqrt(((x[:, None] - q[None]) ** 2).sum(-1))
    ref = dense_predict(k, (1.0 + 5.0 * d) * np.exp(-5.0 * d), ref_lam,
                        ref_eta, 1.0)
    assert np.abs(mean - ref[0]).max() <= 1e-6
    assert np.abs(var - ref[1]).max() <= 1e-6


def test_a_warped_limit_is_the_limit_on_the_latent_scale():
    """The default warping (a z-score of the exact data): the limit is
    read through it, and the sites are the dense ones of the warped
    values."""
    data, _, _ = censored_data()
    model = make_model(data, warping=lk.Gaussian().warping)
    model.likelihoods[0].parameters["noise"].set_value(
        np.full([1, 1, 1], 0.1))
    assert model.train_sites(max_sweeps=600, tolerance=1e-12)
    lam, eta = model.sites()
    *_, (ref_lam, ref_eta) = reference_sites(model, noise=0.1)
    assert np.abs(lam - ref_lam).max() <= 1e-8
    assert np.abs(eta - ref_eta).max() <= 1e-8
    # the warping started from the censored data's own start, not from the
    # limits taken as values
    variable = data.variables["V"]
    start = wp.ZScore(1)
    start.initialize(variable.measurements.values.to_numpy()[:, None],
                     censoring=variable.get_censoring()[:, None])
    assert abs(float(model.warping.parameters["mean"].get_value()[0])
               - float(start.parameters["mean"].get_value()[0])) <= 1e-12


# --------------------------------------------------------------------------- #
# the exact data have no sites
# --------------------------------------------------------------------------- #
def test_the_exact_data_are_gaussian_data_and_only_the_censored_are_swept():
    data, _, codes = censored_data()
    model = make_model(data)
    assert model._has_sites
    assert np.array_equal(model._swept, np.flatnonzero(codes != 0))
    model.train_sites(max_sweeps=200)
    lam, eta = model.sites()
    exact = codes == 0
    y = data.variables["V"].measurements.values.to_numpy()
    assert np.abs(lam[exact] - 1.0 / NOISE).max() <= 1e-12
    assert np.abs(eta[exact] - y[exact] / NOISE).max() <= 1e-12
    assert (lam[~exact] < 1.0 / NOISE).all() and (lam[~exact] >= FLOOR).all()
    # nothing is stored for them: their entries are never written
    assert not model._lam.numpy()[exact].any()
    assert not model._eta.numpy()[exact].any()
    # a change of the noise moves their sites with it
    model.likelihoods[0].parameters["noise"].set_value(
        np.full([1, 1, 1], 0.5))
    assert np.abs(model.sites()[0][exact] - 2.0).max() <= 1e-12


def test_a_model_without_censored_data_has_no_sites():
    data, _, _ = censored_data(below=0.0, above=0.0)
    model = make_model(data)
    assert not model._has_sites and model._codes is None
    assert model._saved_lam is None
    _raises(ValueError, lambda: model.sites(), "no sites")


def test_what_is_left_out_with_a_warning_and_what_is_not():
    data, _, codes = censored_data()
    # the likelihoods that have no censored term leave the data out
    for likelihood in (lk.Laplace(), lk.StudentT()):
        leaf = sites.SiteGP(sites.SiteInput(data, tr.Isotropic(RANGE)),
                            kernel=kr.Matern32(), fix_range=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = sm.SiteVGP(data, "V", likelihood, leaf, n_near=20,
                               options=md.GPOptions(verbose=False))
        assert any("%d censored" % (codes != 0).sum() in str(w.message)
                   for w in caught)
        assert model._n_data == (codes == 0).sum() and model._codes is None
    # the Gaussian likelihood keeps them
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = make_model(data)
    assert model._n_data == len(codes)
    # one datum that is a value is too few to start the warping from
    few = censored_data(n=6, seed=1, below=0.67, above=0.17)[0]
    _raises(ValueError, lambda: make_model(few), "at least 2")


def test_the_nearest_neighbour_likelihood_does_not_read_a_limit_as_a_value():
    data, _, _ = censored_data()
    model = make_model(data)
    for call in (lambda: model.train(1), lambda: model.log_likelihood()):
        _raises(NotImplementedError, call, "train_full")


def test_the_parent_of_a_second_layer_takes_no_censored_data():
    data, _, _ = censored_data(variables=("P", "B"))
    root = sites.SiteInput(data, tr.Isotropic(RANGE))
    inner = sites.SiteGP(root, kernel=kr.Matern32(), fix_range=True)
    child = sites.SiteGP(latent_concat(root, inner), kernel=kr.Matern32())
    _raises(NotImplementedError, lambda: sm.SiteVGP(
        data, {"P": lk.Gaussian(), "B": lk.Bernoulli()},
        latent_network=[inner, child], n_near=10),
        "no censored data")


def latent_concat(root, inner):
    import geoml.latent as latent
    return latent.Concatenate(root, inner)


# --------------------------------------------------------------------------- #
# mixed neighbourhoods: exact rows and sites together, below a full one
# --------------------------------------------------------------------------- #
def test_a_neighbourhood_of_exact_and_censored_data_is_solved_exactly():
    """With `n_near` 10 of 80 data the sites are a fixed point of the local
    step: each censored datum's site is the target of the marginal that its
    neighbourhood's sites, the exact ones included, give it, taken by hand."""
    data, _, codes = censored_data(n=80, seed=7, below=0.25, above=0.1)
    model = make_model(data, n_near=10, n_near_predict=10)
    assert model.train_sites(max_sweeps=800, tolerance=1e-12)
    lam, eta = model.sites()
    x = model._transform(model._x).numpy()
    z = model._y.numpy()[:, 0]
    near = model._near_sites.numpy()
    assert near.shape == (80, 10)
    mixed = 0
    for i in np.flatnonzero(codes != 0):
        members = near[i]
        assert members[0] == i
        mixed += int((codes[members] == 0).any() and (codes[members] != 0).sum() > 1)
        k = dense_k("matern32", x[members], 1.0, 1.0)
        k[np.diag_indices_from(k)] += model.options.jitter - JIT
        m, v = marginals(k, k - model.options.jitter * np.eye(10),
                         lam[members], eta[members])
        _, g, h = censored_terms(m[:1], v[:1], z[i:i + 1],
                                 codes[i:i + 1], np.sqrt(NOISE))
        assert abs(lam[i] - max(h[0], FLOOR)) <= 1e-8
        assert abs(eta[i] - (g[0] + h[0] * m[0])) <= 1e-8
    assert mixed >= 5, "too few neighbourhoods mix the two kinds"
    # and a prediction row conditions on those same sites
    places = np.random.default_rng(4).uniform(0, 10, (10, 2))
    mean, var, _ = predicted(model, places)
    tree_x = x
    for r, place in enumerate(places):
        q = model._transform(tf.constant(place[None])).numpy()[0]
        d = np.sqrt(((tree_x - q) ** 2).sum(1))
        members = np.argsort(d)[:10]
        k = dense_k("matern32", x[members], 1.0, 1.0)
        k[np.diag_indices_from(k)] += model.options.jitter - JIT
        kx = ((1.0 + 5.0 * d[members]) * np.exp(-5.0 * d[members]))[:, None]
        ref = dense_predict(k, kx, lam[members], eta[members], 1.0)
        assert abs(mean[r] - ref[0][0]) <= 1e-8
        assert abs(var[r] - ref[1][0]) <= 1e-8


def test_censoring_flips_with_the_side():
    """Below and above are one another's mirror: negating the data and the
    codes gives the negated field and the same variance."""
    data, _, codes = censored_data()
    values = data.variables["V"].measurements.values.to_numpy()
    mirrored = geoml.data.PointData(
        pd.DataFrame({"X": data.coordinates[:, 0],
                      "Y": data.coordinates[:, 1]}), ["X", "Y"])
    mirrored.add_continuous_variable("V", -values, censoring=-codes)
    places = np.random.default_rng(2).uniform(0, 10, (20, 2))
    answers = []
    for container in (data, mirrored):
        model = make_model(container)
        model.train_sites(max_sweeps=600, tolerance=1e-12)
        answers.append(predicted(model, places)[:2])
    assert np.abs(answers[0][0] + answers[1][0]).max() <= 1e-8
    assert np.abs(answers[0][1] - answers[1][1]).max() <= 1e-8


# --------------------------------------------------------------------------- #
# hyperparameters: rule S with exact data held as sites
# --------------------------------------------------------------------------- #
def _objective(model):
    model._refresh_neighbourhoods()
    model._refresh_site_neighbours()
    free = model._site_parameters()
    variables = [p.variable for p in free]
    return free, variables, model._objective_function(variables)


def test_the_objective_at_every_site_is_the_dense_identity():
    """With every site a neighbour the Vecchia term is the exact `log N(z |
    0, K + diag(1 / lam))` of the exact data and the censored data's
    pseudo-observations together, and the local terms are the censored
    data's (the exact data's cancel)."""
    from scipy import linalg
    data, _, codes = censored_data()
    model = make_model(data)
    model.train_sites(max_sweeps=600, tolerance=1e-12)
    free, variables, terms = _objective(model)
    n = len(codes)
    value = float(terms(tf.constant(np.arange(n), tf.int64))[0])
    lam, eta = model.sites()
    x, k, z_data, _, _ = reference_sites(model)
    k0 = k - model.options.jitter * np.eye(n)
    z = eta / lam
    cf = linalg.cho_factor(k + np.diag(1.0 / lam), lower=True)
    evidence = (-0.5 * z @ linalg.cho_solve(cf, z)
                - np.log(np.diag(cf[0])).sum() - 0.5 * n * np.log(2 * np.pi))
    m, v = marginals(k, k0, lam, eta)
    ell = np.where(
        codes == 0,
        -0.5 * np.log(2 * np.pi * NOISE)
        - ((z_data - m) ** 2 + v) / (2 * NOISE),
        censored_terms(m, v, z_data, np.where(codes == 0, -1.0, codes),
                       np.sqrt(NOISE))[0])
    local = (ell + 0.5 * np.log(2 * np.pi / lam)
             + 0.5 * lam * ((z - m) ** 2 + v)).sum()
    assert abs(value - (evidence + local)) <= 1e-6
    # the noise is among what the M-step moves
    assert model.likelihoods[0].parameters["noise"] in free


def test_the_gradient_of_the_objective_is_the_finite_difference_one():
    data, _, _ = censored_data(n=120, seed=7)
    model = make_model(data, n_near=16, noise=0.1)
    model.train_sites(max_sweeps=20)
    free, variables, terms = _objective(model)
    rows = tf.constant(np.arange(120), tf.int64)
    value, grads = terms(rows)
    grad = np.concatenate([g.numpy().ravel() for g in grads])
    assert len(grad) >= 2 and np.abs(grad).max() > 1e-3
    start = np.concatenate([v.numpy().ravel() for v in variables])
    step = 1e-6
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
    assert np.abs(grad - fd).max() <= 1e-5 * max(1.0, np.abs(fd).max())


# --------------------------------------------------------------------------- #
# minibatches, training, persistence, several variables
# --------------------------------------------------------------------------- #
def test_minibatch_and_full_sweeps_reach_one_fixed_point():
    data, _, _ = censored_data(n=80, seed=7)
    full = make_model(data, n_near=16)
    batched = make_model(data, n_near=16)
    assert full.train_sites(max_sweeps=800, tolerance=1e-12)
    assert batched.train_sites(max_sweeps=800, batch_size=7,
                               tolerance=1e-12)
    for a, b in zip(full.sites(), batched.sites()):
        assert np.abs(a - b).max() <= 1e-8


def test_a_refit_from_nothing_reaches_the_same_sites():
    data, _, _ = censored_data(n=40, seed=2)
    model = make_model(data, n_near=12)
    model.train_sites(max_sweeps=800, tolerance=1e-12)
    first = [a.copy() for a in model.sites()]
    model.refit_sites(max_sweeps=800, tolerance=1e-12)
    for a, b in zip(first, model.sites()):
        assert np.abs(a - b).max() <= 1e-8


def test_train_full_fits_the_noise_and_keeps_the_exact_data_exact():
    data, _, codes = censored_data(n=80, seed=7)
    model = make_model(data, n_near=16, noise=0.5)
    model.train_full(max_iter=4)
    noise = float(model.likelihoods[0].parameters["noise"].get_value()
                  .numpy().ravel()[0])
    assert noise != 0.5 and 1e-3 < noise < 0.5
    assert np.isfinite(model.training_log).all()
    lam, _ = model.sites()
    assert np.allclose(lam[codes == 0], 1.0 / noise)
    assert model.site_log[-1] < 1e-6
    _raises(ValueError, lambda: model.train_full(1, batch_size=10),
            "full batch")


def test_sites_are_saved_and_opened():
    data, _, codes = censored_data(n=50, seed=3)
    model = make_model(data, n_near=12, n_near_predict=16)
    model.train_sites(max_sweeps=400, tolerance=1e-12)
    places = np.random.default_rng(6).uniform(0, 10, (12, 2))
    before = predicted(model, places, n_sim=4)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model")
        model.save(path)
        opened = md._GPModel.open(path)
    assert type(opened) is sm.SiteVGP
    assert np.array_equal(opened._codes.numpy(), codes)
    for a, b in zip(opened.sites(), model.sites()):
        assert np.array_equal(a, b)
    after = predicted(opened, places, n_sim=4)
    assert np.abs(before[0] - after[0]).max() <= 1e-12
    assert np.abs(before[1] - after[1]).max() <= 1e-12
    assert np.abs(
        before[2].variables["V"].simulations.to_numpy().astype(float)
        - after[2].variables["V"].simulations.to_numpy().astype(float)
    ).max() <= 1e-6


def test_a_variable_of_several_has_its_censored_sites():
    data, _, codes = censored_data(variables=("A",))
    data.add_continuous_variable("B", np.sin(data.coordinates[:, 0]))
    root = sites.SiteInput(data, tr.Isotropic(RANGE))
    leaves = [sites.SiteGP(root, kernel=kr.Matern32(), fix_range=True)
              for _ in range(2)]
    model = sm.SiteVGP(data, {"A": lk.Gaussian(), "B": lk.Gaussian()},
                       latent_network=leaves, n_near=10,
                       options=md.GPOptions(verbose=False))
    assert [m._has_sites for m in model.models] == [True, False]
    assert model.train_sites(max_sweeps=300)
    assert list(model.sites()) == ["A"]
    model.train_full(max_iter=2)
    assert np.isfinite(model.models[0].training_log).all()


# --------------------------------------------------------------------------- #
# realizations
# --------------------------------------------------------------------------- #
def test_realizations_at_a_censored_datum_lie_on_its_side_of_the_limit():
    """The draws at a datum's own place, noise included, lie below a limit
    the datum is below in at least the share of the Gaussian posterior's own
    probability of that (the site is not a truncation, so the share is the
    posterior's, not one)."""
    data, _, codes = censored_data(n=60, seed=5, below=0.25, above=0.0)
    model = make_model(data, n_near=30, n_near_predict=30)
    model.train_sites(max_sweeps=600, tolerance=1e-10)
    below = np.flatnonzero(codes < 0)
    limits = data.variables["V"].measurements.values.to_numpy()[below]
    places = data.coordinates[below]
    mean, var, where = predicted(model, places, n_sim=4000)
    draws = where.variables["V"].simulations.to_numpy().astype(float)
    # the draws are in the data's units with the noise integrated out; the
    # prediction's own variance includes the noise
    share = (draws < limits[:, None]).mean(axis=1)
    posterior = 0.5 * special.erfc(
        -(limits - mean) / np.sqrt(2.0 * (var + NOISE)))
    # noise integrated out: draws are of the field alone
    field_share = 0.5 * special.erfc(-(limits - mean) / np.sqrt(2.0 * var))
    assert np.abs(share - field_share).max() <= 0.04
    assert share.mean() >= posterior.mean() - 0.02
    assert share.mean() > 0.5


# --------------------------------------------------------------------------- #
# mutations: the comparison must fail
# --------------------------------------------------------------------------- #
def _worst(model):
    model.train_sites(max_sweeps=600, tolerance=1e-12)
    lam, eta = model.sites()
    *_, (ref_lam, ref_eta) = reference_sites(model)
    return max(np.abs(lam - ref_lam).max(), np.abs(eta - ref_eta).max())


def test_a_flipped_cut_off_sign_fails_the_comparison():
    data, _, _ = censored_data()
    original = sites._log_lik
    try:
        sites._log_lik = lambda likelihood, y, m, v, censoring: original(
            likelihood, y, m, v, None if censoring is None else -censoring)
        worst = _worst(make_model(data))
    finally:
        sites._log_lik = original
    assert worst > 1e-3, worst
    assert _worst(make_model(data)) <= 1e-8


def test_exact_data_scored_as_censored_fail_the_comparison():
    data, _, _ = censored_data()
    model = make_model(data)
    n = model._n_data
    # every exact datum is taken for one censored below its own value
    model._codes = tf.constant(
        np.where(model._codes.numpy() == 0, -1.0, model._codes.numpy()))
    model._exact = tf.constant(np.zeros(n, dtype=bool))
    model._swept = np.arange(n)
    codes = model._codes.numpy()
    model.train_sites(max_sweeps=600, tolerance=1e-12)
    lam, eta = model.sites()
    clean = make_model(data)
    *_, (ref_lam, ref_eta) = reference_sites(clean)
    worst = max(np.abs(lam - ref_lam).max(), np.abs(eta - ref_eta).max())
    assert worst > 1e-3, worst
    assert (codes != 0).all()
