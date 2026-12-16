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
"""NearestGP with directional data and with data that have a support.

The references are `GP`, which takes directional data, and, for the support
(which `GP` does not read), a dense NumPy posterior built from the expected
kernel. `docs/benchmarks/nearest_data_kinds_gates.py` runs the same gates at
full size (`docs/subset-conditioning.md`, "Data kinds (V4f)"). The last
tests are mutation checks: each breaks one line the model depends on and
shows that the comparison above it fails.
"""
import os
import tempfile

import numpy as np
import pandas as pd
import tensorflow as tf

import geoml
import geoml.kernels as kr
import geoml.latent.network as network
import geoml.latent.nearest as nearest
import geoml.models as md
import geoml.site_models as sm
import geoml.transform as tr
import geoml.warping as warping
from geoml.test.test_nearest_model import _field, _points, _raises, \
    _simulations

RANGE = 40.0
NOISE = 0.2
JITTER = 1e-12


def _frame(n, seed, dim=2):
    rng = np.random.default_rng(seed)
    names = list("XYZ")[:dim]
    return pd.DataFrame(rng.uniform(0, 100, (n, dim)), columns=names)


def _values(df):
    return sum(np.sin(df[c] / (18 + 4 * i)) for i, c in enumerate(df.columns))


def _data(n=40, seed=3, dim=2):
    df = _frame(n, seed, dim)
    data = geoml.data.PointData(df, list(df.columns))
    rng = np.random.default_rng(seed + 100)
    data.add_continuous_variable(
        "V", _values(df).values + 0.2 * rng.normal(size=n))
    return data


def _slopes(n=8, seed=5, dim=2):
    df = _frame(n, seed, dim)
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=(n, dim))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    names = list(df.columns)
    for k, name in enumerate(names):
        df["d" + name] = direction[:, k]
    slopes = geoml.data.DirectionalData(df, names, ["d" + c for c in names])
    slopes.add_continuous_variable("V", 0.02 * rng.normal(size=n))
    return slopes


def _covariance(kernel=kr.Matern52, scale=False):
    base = kr.Covariance(kernel(), tr.Isotropic(RANGE))
    return kr.Scale(base) if scale else base


def _options():
    return md.GPOptions(verbose=False, jitter=JITTER)


def _pair(dim=2, kernel=kr.Matern52, n_near=None, n=40, n_slopes=8):
    """A `GP` and a `NearestGP` with directional data, the same parameters
    and every datum in the neighbourhood."""
    data, slopes = _data(n, 3, dim), _slopes(n_slopes, 5, dim)
    geoml.set_seed(11)
    # one options object: its seed is the realizations'
    options = _options()
    dense = md.GP(data, "V", _covariance(kernel), warping=warping.Identity(1),
                  directional_data=slopes, options=options)
    near = md.NearestGP(data, "V", _covariance(kernel),
                        n_near=n + n_slopes if n_near is None else n_near,
                        directional_data=slopes, options=options)
    for model in (dense, near):
        model.parameters["noise"].set_value(NOISE)
    return dense, near


def _fields(newdata):
    return {name: _field(None, newdata, name).copy() for name in (
        "latent_mean", "latent_variance", "prediction", "noise_variance")}


def _gap_to_gp(dense, near, dim, n_sim=4):
    """The log likelihood's gap, and the largest gap of the fields and the
    realizations, between `GP` and `NearestGP`."""
    ll = abs(float(dense.log_likelihood(JITTER)) - float(near.log_likelihood()))
    rng = np.random.default_rng(9)
    names = list("XYZ")[:dim]
    where = pd.DataFrame(rng.uniform(0, 100, (15, dim)), columns=names)
    a = geoml.data.PointData(where.copy(), names)
    b = geoml.data.PointData(where.copy(), names)
    dense.predict(a, n_sim=n_sim)
    near.predict(b, n_sim=n_sim)
    fa, fb = _fields(a), _fields(b)
    gap = max(np.abs(fa[k] - fb[k]).max() for k in fa)
    return ll, gap, np.abs(_simulations(a) - _simulations(b)).max() \
        if n_sim else 0.0


# --------------------------------------------------------------------------- #
# directional data
# --------------------------------------------------------------------------- #
def test_directional_data_with_every_datum_is_gp():
    for dim in (2, 3):
        for kernel in (kr.Matern52, kr.Matern32, kr.Gaussian):
            dense, near = _pair(dim, kernel)
            ll, gap, sims = _gap_to_gp(dense, near, dim)
            assert ll < 1e-8, (dim, kernel.__name__, ll)
            assert gap < 1e-6, (dim, kernel.__name__, gap)
            assert sims < 1e-6, (dim, kernel.__name__, sims)


def test_directional_data_under_scale_and_a_neighbourhood():
    """The amplitude multiplies a slope's covariance as `GP` has it, and a
    smaller neighbourhood only lowers the exactness: the variance is never
    below the exact one."""
    data, slopes = _data(), _slopes()
    geoml.set_seed(11)
    dense = md.GP(data, "V", _covariance(scale=True),
                  warping=warping.Identity(1), directional_data=slopes,
                  options=_options())
    near = md.NearestGP(data, "V", _covariance(scale=True), n_near=48,
                        directional_data=slopes, options=_options())
    small = md.NearestGP(data, "V", _covariance(scale=True), n_near=6,
                         directional_data=slopes, options=_options())
    for model in (dense, near, small):
        model.covariance.parameters["amplitude"].set_value(2.5)
        model.parameters["noise"].set_value(NOISE)
    ll, gap, _ = _gap_to_gp(dense, near, 2, n_sim=0)
    assert ll < 1e-8 and gap < 1e-6, (ll, gap)
    where = _points(30, 8, values=False)
    other = _points(30, 8, values=False)
    dense.predict(where, n_sim=0)
    small.predict(other, n_sim=0)
    assert (_field(None, other, "latent_variance")
            >= _field(None, where, "latent_variance") - 1e-9).all()


def test_directional_data_train_and_the_likelihood_has_a_gradient():
    data, slopes = _data(), _slopes()
    geoml.set_seed(11)
    model = md.NearestGP(data, "V", _covariance(scale=True), n_near=12,
                         directional_data=slopes,
                         options=md.GPOptions(verbose=False))
    model.log_likelihood()
    variables = [p.variable for p in model._all_parameters if not p.fixed]
    with tf.GradientTape() as tape:
        total = model._log_likelihood(
            tf.range(model._n_data, dtype=tf.int64), 1e-9)
    gradients = tape.gradient(total, variables)
    assert all(g is not None and np.isfinite(g.numpy()).all()
               for g in gradients)
    model.set_learning_rate(0.05)
    model.train(20)
    assert model.training_log[-1] > model.training_log[0]
    # a minibatch of the data's conditionals, slopes among them
    model.train(3, batch_size=20)
    assert np.isfinite(model.training_log).all()


def test_a_neighbourhood_is_the_nearest_of_both_kinds():
    data, slopes = _data(60, 3), _slopes(10, 5)
    model = md.NearestGP(data, "V", _covariance(), n_near=7,
                         directional_data=slopes, options=_options())
    assert model._n_data == 70 and model._kinds.slopes
    found = np.asarray(model._earlier)
    assert found.shape == (70, 7)
    # a slope is a datum of the list, after the values
    assert (found >= 60)[found < 70].any() and (found < 60).any()
    assert model._kinds.noisy.numpy()[:60].min() == 1.0
    assert model._kinds.noisy.numpy()[60:].max() == 0.0


def test_directional_realizations_have_the_posterior_and_honour_the_slopes():
    dense, near = _pair(2, kr.Matern52)
    where = _points(12, 8, values=False)
    near.predict(where, n_sim=1500)
    draws = _simulations(where)
    mean = _field(None, where, "latent_mean")
    var = _field(None, where, "latent_variance") - NOISE
    z = np.abs(draws.mean(1) - mean) / np.sqrt(var / draws.shape[1])
    assert z.max() < 4.5, z.max()
    ratio = draws.var(axis=1, ddof=1) / var
    assert 0.85 < ratio.min() and ratio.max() < 1.15, ratio

    # the slope of a draw at a slope datum is the datum, to the central
    # difference's error
    slopes = near._kinds
    here = np.asarray(dense.directional_data.coordinates)[:3]
    along = np.asarray(dense.directional_data.directions)[:3]
    h = 0.01 * RANGE
    ends = []
    for sign in (1.0, -1.0):
        pts = geoml.data.PointData(pd.DataFrame(
            here + sign * h * along, columns=["X", "Y"]), ["X", "Y"])
        near.predict(pts, n_sim=50)
        ends.append(_simulations(pts))
    slope = (ends[0] - ends[1]) / (2 * h)
    datum = dense.directional_data.variables["V"].measurements.values \
        .to_numpy()[:3, None]
    assert np.abs(slope - datum).max() < 2e-3, np.abs(slope - datum).max()
    assert slopes.slopes


# --------------------------------------------------------------------------- #
# a support
# --------------------------------------------------------------------------- #
def _components(kernel):
    if isinstance(kernel, kr.Gaussian):
        return np.array([3.0]), np.array([1.0])
    rates, weights = network._KERNEL_MIXTURES[type(kernel)]
    return np.array(rates), np.array(weights)


def _expected(kernel, scale, pa, va, pb, vb):
    """The expected kernel between balls: each Gaussian `exp(-w d^2)` of the
    kernel's mixture integrates to `(1 + 2 w v)^(-1/2) exp(-w d^2 /
    (1 + 2 w v))` per coordinate."""
    rates, weights = _components(kernel)
    d2 = ((pa[:, None, :] - pb[None, :, :]) / scale) ** 2
    v = np.broadcast_to((va[:, None, None] + vb[None, :, None]) / scale ** 2,
                        d2.shape)
    total = 0.0
    for rate, weight in zip(rates, weights):
        total = total + weight * np.prod((1 + 2 * rate * v) ** -0.5, -1) \
            * np.exp(-rate * (d2 / (1 + 2 * rate * v)).sum(-1))
    return total


def _support_data(n=30, m=4, seed=5, extent=0.0, dim=2):
    """Data with `m` support points a datum along a random segment, each a
    ball of variance `extent`; and its arrays."""
    rng = np.random.default_rng(seed)
    data = _data(n, seed, dim)
    direction = rng.normal(size=(n, dim))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    length = rng.uniform(5, 30, n)
    frac = np.linspace(-0.5, 0.5, m) * (1 - 1 / m)
    off = direction[:, None, :] * length[:, None, None] * frac[None, :, None]
    w = np.full((n, m), 1.0 / m)
    ext = np.full((n, m), extent)
    data.set_support(off, w, ext)
    return data, off, w, ext


def _support_model(data, kernel, **kwargs):
    geoml.set_seed(11)
    model = md.NearestGP(data, "V", _covariance(kernel),
                         n_near=kwargs.pop("n_near", data.n_data),
                         warping=warping.Identity(1), options=_options(),
                         **kwargs)
    model.parameters["noise"].set_value(NOISE)
    return model


def _dense_support(model, data, off, w, ext, where):
    """The exact log likelihood, and the mean and variance (noise included)
    at `where`, of data that average the field over their support."""
    z = model._transform(tf.constant(
        [[0.0, 0.0], [1.0, 0.0]], tf.float64)).numpy()
    scale = 1.0 / (z[1, 0] - z[0, 0])
    kernel = model._kernel
    x = np.asarray(data.coordinates)
    y = data.variables["V"].measurements.values.to_numpy()
    n, m, d = off.shape
    pts = (x[:, None, :] + off).reshape(-1, d)
    e = ext.reshape(-1)
    full = _expected(kernel, scale, pts, e, pts, e).reshape(n, m, n, m)
    cov = np.einsum("ipjq,ip,jq->ij", full, w, w) + NOISE * np.eye(n)
    cov = cov + JITTER * np.diag(np.diag(cov))
    ll = -0.5 * y @ np.linalg.solve(cov, y) \
        - 0.5 * np.linalg.slogdet(cov)[1] - 0.5 * n * np.log(2 * np.pi)
    cross = _expected(kernel, scale, where, np.zeros(len(where)), pts,
                      e).reshape(len(where), n, m)
    cross = np.einsum("sip,ip->si", cross, w)
    mean = cross @ np.linalg.solve(cov, y)
    var = 1 - np.einsum("si,si->s", cross, np.linalg.solve(cov, cross.T).T)
    return ll, mean, var + NOISE


def _gap_to_dense(model, data, off, w, ext):
    where = _frame(15, 9)
    ll, mean, var = _dense_support(model, data, off, w, ext, where.values)
    newdata = geoml.data.PointData(where, ["X", "Y"])
    model.predict(newdata)
    return (abs(float(model.log_likelihood()) - ll),
            max(np.abs(_field(None, newdata, "latent_mean") - mean).max(),
                np.abs(_field(None, newdata, "latent_variance") - var).max()))


def test_data_with_a_support_and_every_datum_is_the_dense_posterior():
    for kernel in (kr.Gaussian, kr.Matern32, kr.Matern52):
        for extent in (0.0, 100.0):
            data, off, w, ext = _support_data(extent=extent)
            model = _support_model(data, kernel)
            assert model._kinds is not None and not model._kinds.slopes
            ll, fields = _gap_to_dense(model, data, off, w, ext)
            assert ll < 1e-8 and fields < 1e-6, (kernel.__name__, extent, ll,
                                                 fields)
    # in three dimensions
    data, off, w, ext = _support_data(20, 3, 6, 50.0, dim=3)
    model = _support_model(data, kr.Gaussian)
    where = _frame(10, 9, 3)
    ll, mean, var = _dense_support(model, data, off, w, ext, where.values)
    assert abs(float(model.log_likelihood()) - ll) < 1e-8


def test_a_support_of_one_point_is_a_point():
    """One support point of no extent is the plain model's datum (the
    Gaussian kernel's expected kernel is its own, exactly)."""
    data = _data()
    plain = _support_model(data, kr.Gaussian)
    supported = _data()
    supported.set_support(np.zeros([supported.n_data, 1, 2]),
                          np.ones([supported.n_data, 1]),
                          np.zeros([supported.n_data, 1]))
    model = _support_model(supported, kr.Gaussian)
    assert model._kinds is not None and plain._kinds is None
    assert abs(float(model.log_likelihood())
               - float(plain.log_likelihood())) < 1e-8


def test_support_realizations_have_the_posterior():
    data, off, w, ext = _support_data(extent=50.0)
    model = _support_model(data, kr.Gaussian)
    where = _points(12, 8, values=False)
    model.predict(where, n_sim=1500)
    draws = _simulations(where)
    mean = _field(None, where, "latent_mean")
    var = _field(None, where, "latent_variance") - NOISE
    z = np.abs(draws.mean(1) - mean) / np.sqrt(var / draws.shape[1])
    assert z.max() < 4.5, z.max()
    ratio = draws.var(axis=1, ddof=1) / var
    assert 0.85 < ratio.min() and ratio.max() < 1.15, ratio

    # the draws' average over a datum's points is the datum, up to the
    # datum's own noise draw (standard deviation sqrt(1e-6) at the bound)
    data, off, w, ext = _support_data(extent=0.0)
    geoml.set_seed(11)
    exact = md.NearestGP(data, "V", _covariance(kr.Gaussian),
                         n_near=data.n_data, warping=warping.Identity(1),
                         interpolation=True, options=_options())
    sel = np.arange(4)
    x = np.asarray(data.coordinates)
    points = (x[sel][:, None, :] + off[sel]).reshape(-1, 2)
    probe = geoml.data.PointData(
        pd.DataFrame(points, columns=["X", "Y"]), ["X", "Y"])
    exact.predict(probe, n_sim=200)
    sims = _simulations(probe).reshape(len(sel), 4, -1)
    gap = np.einsum("imS,im->iS", sims, w[sel]) \
        - data.variables["V"].measurements.values.to_numpy()[sel][:, None]
    assert np.abs(gap).max() < 6e-3, np.abs(gap).max()


def test_a_support_with_a_search_is_read_at_its_reference_location():
    data, off, w, ext = _support_data(60, 4, 5, 20.0)
    from geoml.data import neighbours
    search = neighbours.SearchEllipsoid(maxrange=60.0, min_data=1)
    geoml.set_seed(11)
    model = md.NearestGP(data, "V", _covariance(kr.Gaussian), n_near=12,
                         warping=warping.Identity(1), search=search,
                         options=_options())
    where = _points(10, 8, values=False)
    model.predict(where, n_sim=3)
    assert np.isfinite(_field(None, where, "latent_mean")).all()
    assert np.isfinite(_simulations(where)).all()


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #
def _round_trip(model):
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model")
        model.save(path)
        return md.NearestGP.open(path)


def test_models_with_directional_data_and_with_a_support_are_saved():
    _, near = _pair(2, n_near=9)
    data, off, w, ext = _support_data(extent=30.0)
    supported = _support_model(data, kr.Matern32, n_near=9)
    for model in (near, supported):
        model.train(3)
        loaded = _round_trip(model)
        assert loaded._kinds is not None
        assert abs(float(loaded.log_likelihood())
                   - float(model.log_likelihood())) < 1e-8
        a, b = _points(10, 8, values=False), _points(10, 8, values=False)
        model.predict(a, n_sim=3)
        loaded.predict(b, n_sim=3)
        assert np.abs(_field(None, a, "latent_mean")
                      - _field(None, b, "latent_mean")).max() < 1e-8
        assert np.abs(_simulations(a) - _simulations(b)).max() < 1e-8


# --------------------------------------------------------------------------- #
# what is refused
# --------------------------------------------------------------------------- #
def test_unsupported_combinations_are_refused():
    data, slopes = _data(), _slopes()

    def build(covariance=None, **kwargs):
        return md.NearestGP(
            data if "data" not in kwargs else kwargs.pop("data"), "V",
            _covariance() if covariance is None else covariance, n_near=8,
            options=_options(), **kwargs)

    _raises(ValueError, lambda: build(
        _covariance(kr.Exponential), directional_data=slopes), "derivative")
    _raises(ValueError, lambda: build(
        _covariance(kr.Spherical), directional_data=slopes), "derivative")
    _raises(ValueError, lambda: build(
        warping=warping.ZScore(1), directional_data=slopes), "Identity")
    _raises(ValueError, lambda: build(directional_data=data), "DirectionalData")
    wrong = _slopes()
    wrong.variables["W"] = wrong.variables.pop("V")
    _raises(ValueError, lambda: build(directional_data=wrong), "variable")
    df = _frame(5, 5)
    df["dX"], df["dY"] = 1.0, 0.0
    empty = geoml.data.DirectionalData(df, ["X", "Y"], ["dX", "dY"])
    empty.add_continuous_variable("V", np.r_[np.nan, np.zeros(4)])
    _raises(ValueError, lambda: build(directional_data=empty), "no value")

    supported, _, _, _ = _support_data()
    _raises(ValueError, lambda: build(data=supported, directional_data=slopes),
            "support")
    _raises(ValueError, lambda: build(
        _covariance(kr.Cubic), data=supported), "expected kernel")
    _raises(ValueError, lambda: build(
        _covariance(kr.Spherical), data=supported), "expected kernel")

    # prediction onto a support is still refused
    model = build(data=supported)
    places = geoml.data.PointData(pd.DataFrame(
        {"X": [10.0, 20.0], "Y": [10.0, 20.0]}), ["X", "Y"])
    places.set_support(np.array([[[0.0, 0.0], [5.0, 0.0]]] * 2))
    _raises(ValueError, lambda: model.predict(places), "support")

    # the site model does not take directional data yet
    import geoml.latent.sites as sites
    import geoml.likelihood as lk
    leaf = sites.SiteGP(sites.SiteInput(data, tr.Isotropic(RANGE)),
                        kernel=kr.Matern32())
    _raises(ValueError, lambda: sm.SiteVGP(
        data, "V", lk.Gaussian(), leaf, directional_data=slopes),
        "directional")


def test_default_warping_with_directional_data_is_the_identity():
    _, near = _pair(2, n_near=9)
    assert isinstance(near.warping, warping.Identity)
    assert isinstance(_support_model(_support_data()[0], kr.Gaussian).warping,
                      warping.Identity)
    assert isinstance(md.NearestGP(
        _data(), "V", _covariance(), options=_options()).warping,
        warping.ZScore)


# --------------------------------------------------------------------------- #
# mutations: each breaks a line the comparison above depends on, and the
# comparison fails
# --------------------------------------------------------------------------- #
def _mutated(name, mutant, check):
    original = getattr(nearest, name)
    setattr(nearest, name, mutant)
    try:
        return check()
    finally:
        setattr(nearest, name, original)


def test_mutation_the_sign_of_the_derivative_cross_covariance():
    """Pushing each slope's direction the wrong way flips the sign of the
    covariance of a value with a slope (that of two slopes keeps it): the
    comparison with `GP` must fail."""
    original = nearest._slope_covariance

    def flipped(kernel, x, y, kx, ky):
        def flip(k):
            return None if k is None else nearest.Slopes(-k.tangent, k.flag)
        return original(kernel, x, y, flip(kx), flip(ky))

    def check():
        dense, near = _pair(2, kr.Matern52)
        return _gap_to_gp(dense, near, 2, n_sim=0)

    ll, gap, _ = check()
    assert ll < 1e-8 and gap < 1e-6
    ll, gap, _ = _mutated("_slope_covariance", flipped, check)
    assert ll > 1e-3 and gap > 1e-4, (ll, gap)


def test_mutation_the_support_averaging_dropped_on_the_data_side():
    """Reading every datum at its first support point only: the comparison
    with the dense posterior must fail."""
    original = nearest._support_covariance

    def first_point(kernel, x, y, kx, ky):
        def first(k):
            return None if k is None else nearest.Supports(
                k.points[..., :1, :], k.variance[..., :1, :],
                tf.ones_like(k.weights[..., :1]))
        return original(kernel, x, y, first(kx), first(ky))

    def check():
        data, off, w, ext = _support_data(extent=20.0)
        model = _support_model(data, kr.Gaussian)
        return _gap_to_dense(model, data, off, w, ext)

    ll, fields = check()
    assert ll < 1e-8 and fields < 1e-6
    ll, fields = _mutated("_support_covariance", first_point, check)
    assert ll > 1e-3 and fields > 1e-4, (ll, fields)


def test_mutation_the_slope_prior_in_the_realizations():
    """A slope's prior draw left as the field's value: the draws no longer
    have the posterior's slope at the data."""
    dense, near = _pair(2, kr.Matern52)

    def slope_error():
        pts = geoml.data.PointData(pd.DataFrame(
            np.asarray(dense.directional_data.coordinates)[:1]
            + np.array([[1.0, 0.0]]) * 0.0, columns=["X", "Y"]), ["X", "Y"])
        near.predict(pts, n_sim=1)
        return float(_simulations(pts).sum())

    # the data's own prior at a slope is `lattice_features_d1`: replacing it
    # with the value features changes the realizations
    original = nearest.lattice_features_d1
    before = slope_error()
    nearest.lattice_features_d1 = lambda points, tangents, *a, **k: \
        nearest.lattice_features(points, *a, **k)
    try:
        after = slope_error()
    finally:
        nearest.lattice_features_d1 = original
    assert abs(before - after) > 1e-3
