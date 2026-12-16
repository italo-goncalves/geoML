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
"""SiteVGP with a Gaussian likelihood: NearestGP in the form VGPNetwork has."""
import inspect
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
import geoml.warping as warping
from geoml.data import neighbours
from geoml.test.test_nearest_model import (
    NOISE, RANGE, _block_fixture, _cloud, _field, _grids, _points, _raises,
    _search, _simulations)

# the fields `predict` writes, which the two models must write alike
FIELDS = ("latent_mean", "latent_variance", "prediction", "noise_variance",
          "unconditioned", "dispersion")


def _pair(data=None, n_near=12, warp=None, search=None, kernel=kr.Matern32,
          noise=NOISE, n_near_predict=None):
    """A NearestGP and a SiteVGP of the same kernel, transform, warping,
    noise, data, neighbourhood and seed; the site model's ranges are held at
    one, so that the transform alone sets the scale in both."""
    data = _points(80, 3) if data is None else data

    def warp_copy():
        return None if warp is None else warp()

    geoml.set_seed(11)
    nearest = md.NearestGP(
        data, "V", kr.Covariance(kernel(), tr.Isotropic(RANGE)),
        warping=warp_copy(), n_near=n_near, search=search,
        options=md.GPOptions(verbose=False))
    nearest.parameters["noise"].set_value(noise)

    geoml.set_seed(11)
    likelihood = lk.Gaussian(warp_copy())
    leaf = sites.SiteGP(sites.SiteInput(data, tr.Isotropic(RANGE)),
                        kernel=kernel(), fix_range=True)
    site = sm.SiteVGP(
        data, "V", likelihood, leaf, n_near=n_near,
        n_near_predict=n_near if n_near_predict is None else n_near_predict,
        search=search, options=md.GPOptions(verbose=False))
    likelihood.parameters["noise"].set_value(np.full([1, 1, 1], noise))
    return nearest, site


def _free(model):
    """The values of the parameters that train, in registration order."""
    return [p.get_value().numpy().ravel() for p in model._all_parameters
            if not p.fixed]


def _gradient(model):
    model.log_likelihood()
    variables = [p.variable for p in model._all_parameters if not p.fixed]
    rows = tf.range(model._n_data, dtype=tf.int64)
    with tf.GradientTape() as tape:
        total = model._log_likelihood(rows, model.options.jitter)
    return total.numpy(), [g.numpy().ravel() for g in tape.gradient(
        total, variables)]


def _same(a, b, atol, what):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, (what, a.shape, b.shape)
    missing = np.isnan(a)
    assert np.array_equal(missing, np.isnan(b)), what
    gap = np.abs(a - b)[~missing]
    assert gap.size == 0 or gap.max() <= atol, (what, gap.max())


def _same_answers(nearest, site, newdata_a, newdata_b, n_sim, atol=1e-10,
                  **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nearest.predict(newdata_a, n_sim=n_sim, **kwargs)
        site.predict(newdata_b, n_sim=n_sim, **kwargs)
    for name in FIELDS:
        _same(_field(nearest, newdata_a, name), _field(site, newdata_b, name),
              atol, name)
    if n_sim:
        _same(_simulations(newdata_a), _simulations(newdata_b), atol,
              "simulations")


# --------------------------------------------------------------------------- #
# (a) a Gaussian likelihood has no sites: the model is NearestGP
# --------------------------------------------------------------------------- #
def test_the_objective_and_its_gradient_are_nearest_gps():
    for warp in (None, lambda: warping.Arcsinh(1)):
        nearest, site = _pair(warp=warp)
        assert np.array_equal(nearest._earlier.numpy(),
                              site._earlier.numpy())
        assert abs(float(nearest.log_likelihood())
                   - float(site.log_likelihood())) <= 1e-10
        value_a, grad_a = _gradient(nearest)
        value_b, grad_b = _gradient(site)
        assert abs(value_a - value_b) <= 1e-10
        assert len(grad_a) == len(grad_b) > 2
        for a, b in zip(grad_a, grad_b):
            _same(a, b, 1e-10, "gradient")
        # a minibatch's terms
        rows = np.arange(5, 55, 3)
        assert abs(float(nearest.log_likelihood(rows))
                   - float(site.log_likelihood(rows))) <= 1e-10


def test_training_gives_nearest_gps_parameters():
    for warp, batch in ((None, None), (lambda: warping.Arcsinh(1), 30)):
        nearest, site = _pair(warp=warp)
        for model in (nearest, site):
            model.set_learning_rate(0.05)
        nearest.train(6, batch_size=batch)
        site.train_full(6, batch_size=batch)
        _same(nearest.training_log, site.training_log, 1e-10, "log")
        values_a, values_b = _free(nearest), _free(site)
        assert len(values_a) == len(values_b) > 2
        for a, b in zip(values_a, values_b):
            _same(a, b, 1e-10, "parameter")
        # the parameters did move
        assert abs(nearest.training_log[0] - nearest.training_log[-1]) > 1e-3


def test_the_ranges_are_trained_with_the_rest():
    """With free ranges the node's own scale is a parameter of the model,
    and the coordinates the neighbourhoods are searched in follow it."""
    geoml.set_seed(11)
    data = _points(80, 3)
    leaf = sites.SiteGP(sites.SiteInput(data, tr.Isotropic(RANGE),
                                        fix_transform=True),
                        kernel=kr.Matern32(), isotropic=True)
    model = sm.SiteVGP(data, "V", lk.Gaussian(), leaf, n_near=12,
                       options=md.GPOptions(verbose=False))
    ranges = leaf.parameters["ranges"]
    assert tuple(ranges.get_value().shape) == (1, 1, 1)
    before = float(ranges.get_value().numpy().ravel()[0])
    model.set_learning_rate(0.1)
    model.train_full(4)
    assert float(ranges.get_value().numpy().ravel()[0]) != before
    ranges.set_value(np.full([1, 1, 1], 0.5))
    assert np.allclose(model._transform(model._x).numpy() * 0.5,
                       leaf.root.transform(model._x).numpy(), atol=1e-12)


def test_predict_writes_the_fields_nearest_gp_writes():
    """Rows, tiles on a grid, blocks, with and without realizations."""
    nearest, site = _pair(data=_cloud(150, 4, 2), n_near=12,
                          warp=lambda: warping.Arcsinh(1))
    for n_sim in (0, 3):
        _same_answers(nearest, site, _points(40, 7, values=False),
                      _points(40, 7, values=False), n_sim)
        for kind in ("grid", "blocks"):
            for tiles in (True, False):
                _same_answers(nearest, site, _fresh(kind), _fresh(kind),
                              n_sim, tiles=tiles)
    # the argument of predict overrides the model's size for prediction
    _same_answers(nearest, site, _points(20, 8, values=False),
                  _points(20, 8, values=False), 2, n_near=7)


def _fresh(kind):
    """A new container of a regular grid of points or of blocks."""
    if kind == "blocks":
        return geoml.data.Blocks2D(start=[0, 0], n=[19, 14], step=[5, 7],
                                   discretization=[2, 2])
    return geoml.data.Grid2D(start=[0, 0], n=[23, 17], step=[4, 5])


def test_a_search_ellipsoid_is_nearest_gps():
    search = _search(max_per_octant=2)
    nearest, site = _pair(data=_cloud(150, 4, 2), n_near=12, search=search)
    assert abs(float(nearest.log_likelihood())
               - float(site.log_likelihood())) <= 1e-10
    for n_sim in (0, 3):
        _same_answers(nearest, site, _points(40, 7, values=False),
                      _points(40, 7, values=False), n_sim)
        for kind, tiles in (("grid", None), ("grid", True),
                            ("blocks", None)):
            _same_answers(nearest, site, _fresh(kind), _fresh(kind), n_sim,
                          tiles=tiles)
    # the flag is there
    grid = _fresh("grid")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        site.predict(grid)
    assert np.nansum(_field(site, grid, "unconditioned")) > 0


def test_blocks_are_nearest_gps():
    nearest, site = _pair(warp=lambda: warping.Arcsinh(1), n_near=80)
    blocks_a = geoml.data.Blocks2D(start=[5, 5], n=[9, 7], step=[10, 12],
                                   discretization=[3, 2])
    blocks_b = geoml.data.Blocks2D(start=[5, 5], n=[9, 7], step=[10, 12],
                                   discretization=[3, 2])
    _same_answers(nearest, site, blocks_a, blocks_b, 10)
    assert np.all(np.isfinite(_field(site, blocks_b, "dispersion")))


def test_all_the_data_is_the_exact_gp():
    geoml.set_seed(11)
    data = _points(80, 3)
    exact = md.GP(data, "V", kr.Covariance(kr.Matern32(), tr.Isotropic(RANGE)),
                  options=md.GPOptions(verbose=False))
    exact.parameters["noise"].set_value(NOISE)
    _, site = _pair(data=data, n_near=80)
    assert abs(float(site.log_likelihood())
               - float(exact.log_likelihood())) < 1e-6
    places, other = _points(25, 9, values=False), _points(25, 9, values=False)
    exact.predict(places, n_sim=50)
    site.predict(other, n_sim=50)
    for name in ("latent_mean", "latent_variance", "prediction",
                 "noise_variance"):
        _same(_field(exact, places, name), _field(site, other, name), 1e-8,
              name)
    _same(_simulations(places), _simulations(other), 1e-6, "simulations")


def test_the_defaults_are_the_design_record_s():
    sizes = inspect.signature(sm.SiteVGP.__init__).parameters
    assert sizes["n_near"].default == 64
    assert sizes["n_near_predict"].default == 128
    # NearestGP's own are as they were
    assert inspect.signature(
        md.NearestGP.__init__).parameters["n_near"].default == 32
    # prediction takes the larger neighbourhood unless told otherwise
    geoml.set_seed(11)
    data = _cloud(300, 5, 2)
    likelihood = lk.Gaussian()
    leaf = sites.SiteGP(sites.SiteInput(data, tr.Isotropic(RANGE)),
                        kernel=kr.Matern32(), fix_range=True)
    site = sm.SiteVGP(data, "V", likelihood, leaf,
                      options=md.GPOptions(verbose=False))
    assert (site.n_near, site.n_near_predict) == (64, 128)
    assert site._earlier.shape[1] == 64
    assert site._predict_neighbours() == 128
    nearest = md.NearestGP(data, "V",
                           kr.Covariance(kr.Matern32(), tr.Isotropic(RANGE)),
                           n_near=128, options=md.GPOptions(verbose=False))
    nearest.parameters["noise"].set_value(0.1)
    likelihood.parameters["noise"].set_value(np.full([1, 1, 1], 0.1))
    places, other = _points(30, 8, values=False), _points(30, 8, values=False)
    nearest.predict(places)
    site.predict(other)
    _same(_field(nearest, places, "latent_mean"),
          _field(site, other, "latent_mean"), 1e-10, "mean")


# --------------------------------------------------------------------------- #
# (b) save and open
# --------------------------------------------------------------------------- #
def test_a_saved_model_predicts_as_it_did():
    for search in (None, _search(max_per_octant=3)):
        _, site = _pair(n_near=12, search=search,
                        warp=lambda: warping.Arcsinh(1))
        site.set_learning_rate(0.1)
        site.train_full(5)
        before = _points(30, 6, values=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            site.predict(before, n_sim=8)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model")
            site.save(path)
            loaded = sm.SiteVGP.open(path)
        assert isinstance(loaded, sm.SiteVGP)
        assert isinstance(loaded.leaves[0], sites.SiteGP)
        assert (loaded.n_near, loaded.n_near_predict) == (12, 12)
        assert (loaded.search is None) == (search is None)
        assert loaded.options.seed == site.options.seed
        assert len(loaded.training_log) == 5
        for a, b in zip(site.all_parameters, loaded.all_parameters):
            assert np.allclose(a.variable.numpy(), b.variable.numpy())
        assert abs(float(loaded.log_likelihood())
                   - float(site.log_likelihood())) < 1e-9
        after = _points(30, 6, values=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            loaded.predict(after, n_sim=8)
        for name in ("prediction", "latent_mean", "latent_variance"):
            _same(_field(site, before, name), _field(loaded, after, name),
                  1e-10, name)
        _same(_simulations(before), _simulations(after), 1e-5,
              "simulations")


# --------------------------------------------------------------------------- #
# (c) the radius of a neighbourhood
# --------------------------------------------------------------------------- #
def _line(xs):
    frame = pd.DataFrame({"X": np.asarray(xs, dtype=float), "Y": 0.0})
    frame["V"] = np.sin(frame.X)
    data = geoml.data.PointData(frame, ["X", "Y"])
    data.add_continuous_variable("V", frame["V"].values)
    return data


def test_the_neighbour_radius_is_a_hand_computation():
    """Five points on a line at 0, 1, 3, 7 and 15, ranges of 2: the distance
    of each to its second nearest other is 3, 2, 3, 6 and 12, the median 3,
    1.5 ranges; to its nearest 1, 1, 2, 4, 8, the median 2, one range; to its
    third 7, 6, 4, 7 and 14, the median 7, 3.5; and to the farthest, all
    there are but itself, 15, 14, 12, 8 and 15, the median 14, seven
    ranges."""
    data = _line([0, 1, 3, 7, 15])
    leaf = sites.SiteGP(sites.SiteInput(data), kernel=kr.Matern32())
    leaf.parameters["ranges"].set_value(np.full([1, 1, 2], 2.0))
    model = sm.SiteVGP(data, "V", lk.Gaussian(), leaf, n_near=2,
                       n_near_predict=3, options=md.GPOptions(verbose=False))
    assert model.neighbour_radius() == 1.5
    assert model.neighbour_radius(1) == 1.0
    assert model.neighbour_radius(model.n_near_predict) == 3.5
    assert model.neighbour_radius(4) == 7.0
    assert model.neighbour_radius(40) == 7.0
    # the function alone, in whatever units
    assert sites.neighbour_radius(np.array([[0.0], [1.0], [3.0]]), 1) == 1.0


def test_the_radius_is_a_brute_force_one_in_the_kernel_s_coordinates():
    _, site = _pair(data=_cloud(200, 4, 2), n_near=16)
    x = site._transform(site._x).numpy()
    brute = np.median(np.sort(np.linalg.norm(
        x[:, None] - x[None], axis=2), axis=1)[:, 16])
    assert abs(site.neighbour_radius() - brute) < 1e-12
    assert site.neighbour_radius(32) > site.neighbour_radius(16)


# --------------------------------------------------------------------------- #
# (d) what the model refuses
# --------------------------------------------------------------------------- #
def _build(data=None, likelihood="gaussian", variables="V", leaf=None,
           **kwargs):
    data = _points(80, 3) if data is None else data
    likelihood = lk.Gaussian() if isinstance(likelihood, str) else likelihood
    if leaf is None:
        leaf = sites.SiteGP(sites.SiteInput(data, tr.Isotropic(RANGE)),
                            kernel=kr.Matern32(), fix_range=True)
    kwargs.setdefault("options", md.GPOptions(verbose=False))
    return sm.SiteVGP(data, variables, likelihood, leaf, **kwargs)


def test_a_likelihood_that_has_no_sites_names_the_step_that_serves_it():
    # one component and continuous (or binary) variables have sites since
    # step V2; the others are the later steps
    for likelihood in (lk.MultivariateGaussian(2), lk.Gamma()):
        _raises(NotImplementedError,
                lambda: _build(likelihood=likelihood), "step V4")
    # a likelihood that has sites needs the variable it is for
    _raises(ValueError, lambda: _build(likelihood=lk.Bernoulli()), "binary")
    for likelihood in (lk.Laplace(), lk.StudentT()):
        assert _build(likelihood=likelihood)._has_sites


def test_what_the_site_model_refuses():
    for bad in (0, -3, 2.5):
        _raises(ValueError, lambda: _build(n_near=bad), "n_near")
        _raises(ValueError, lambda: _build(n_near_predict=bad),
                "n_near_predict")
    _raises(ValueError, lambda: _build(data=_points(1, 1)), "at least 2")
    _raises(ValueError, lambda: _build(variables="W"), "not a variable")
    # a likelihood beside its variable, and given twice
    _build(variables={"V": lk.Gaussian()}, likelihood=None)
    _raises(ValueError, lambda: _build(variables={"V": lk.Gaussian()},
                                       likelihood=lk.Gaussian()),
            "twice")
    # two variables are a second layer (step V3), which wants two leaves
    _raises(ValueError,
            lambda: _build(variables=["V", "V"],
                           likelihood=[lk.Gaussian(), lk.Gaussian()]),
            "second layer")
    # three variables are independent ones, which take a leaf each
    _raises(ValueError,
            lambda: _build(variables=["V", "V", "V"],
                           likelihood=[lk.Gaussian()] * 3),
            "independent variables")
    _raises(ValueError, lambda: sm.SiteVGP(_points(20, 1), "V",
                                           lk.Gaussian(), None),
            "SiteGP")
    _raises(ValueError, lambda: _build(directional_data=object()),
            "directional")
    _raises(ValueError, lambda: _build(
        likelihood=lk.Gaussian(sharpness=2)), "sharpness")
    # the kernel must be a function of the distance
    data = _points(80, 3)
    leaf = sites.SiteGP(sites.SiteInput(data), kernel=kr.Constant())
    _raises(ValueError, lambda: _build(data=data, leaf=leaf), "Constant")
    # a node of several latent variables is built (a categorical variable's,
    # `test_site_categorical.py`), for the likelihood of as many
    _raises(ValueError, lambda: sites.SiteGP(sites.SiteInput(data), size=0),
            "at least 1")
    _raises(ValueError, lambda: _build(
        data=data, leaf=sites.SiteGP(sites.SiteInput(data), size=2)),
        "one latent to each category")
    _raises(ValueError, lambda: sites.SiteGP(object()), "SiteInput")
    # a search wants more data than a neighbourhood holds
    _raises(ValueError, lambda: _build(
        search=_search(min_data=5), n_near=3), "at least 5")
    model = _build(n_near=10)
    _raises(ValueError, lambda: model.predict(_points(5, 1), n_near=0),
            "n_near")
    # the model reads points
    data = _points(30, 2)
    data.set_support(offsets=np.zeros([30, 1, 2]), weights=np.ones([30, 1]),
                     extents=np.zeros([30, 1]))
    _raises(ValueError, lambda: _build(data=data), "support")


def test_the_model_reads_the_data_that_has_a_value():
    data = _points(60, 5)
    values = data.variables["V"].measurements.values.to_numpy().copy()
    values[::7] = np.nan
    gap = geoml.data.PointData(
        pd.DataFrame({"X": data.coordinates[:, 0], "Y": data.coordinates[:, 1],
                      "V": values}), ["X", "Y"])
    gap.add_continuous_variable("V", values)
    nearest, site = _pair(data=gap, n_near=10)
    assert site._n_data == nearest._n_data == int(np.sum(~np.isnan(values)))
    assert abs(float(nearest.log_likelihood())
               - float(site.log_likelihood())) <= 1e-10


def test_the_tree_is_written_like_a_vgp_network_s():
    """A root on the data and a latent node on it, named and printed as the
    network's nodes are, and the likelihood's parameters after the tree's."""
    model = _build()
    assert model.latent_network is model.leaves[0]
    assert model.latent_network.parent.name == "SiteInput_1"
    assert model.latent_network.name == "SiteGP_1"
    text = str(model)
    assert "SiteGP_1" in text and "SiteInput_1" in text and "Gaussian" in text
    names = [type(p).__name__ for p in model.all_parameters]
    assert len(names) == len(set(id(p) for p in model.all_parameters))


def test_ranges_other_than_one_are_the_transforms_scale():
    """A node's ranges of 2 beside a transform of RANGE are NearestGP's
    transform of 2 * RANGE: the objective and the neighbourhoods agree."""
    data = _points(80, 3)
    geoml.set_seed(11)
    nearest = md.NearestGP(
        data, "V", kr.Covariance(kr.Matern32(), tr.Isotropic(2 * RANGE)),
        n_near=12, options=md.GPOptions(verbose=False))
    nearest.parameters["noise"].set_value(NOISE)
    geoml.set_seed(11)
    likelihood = lk.Gaussian()
    leaf = sites.SiteGP(sites.SiteInput(data, tr.Isotropic(RANGE)),
                        kernel=kr.Matern32(), fix_range=True, isotropic=True)
    leaf.parameters["ranges"].set_value(np.full([1, 1, 1], 2.0))
    site = sm.SiteVGP(data, "V", likelihood, leaf, n_near=12,
                      n_near_predict=12, options=md.GPOptions(verbose=False))
    likelihood.parameters["noise"].set_value(np.full([1, 1, 1], NOISE))
    assert abs(float(nearest.log_likelihood())
               - float(site.log_likelihood())) <= 1e-10


def test_a_neighbourhood_of_nothing_is_refused():
    data = _line([0, 1, 3, 7, 15])
    for n in (0, -1):
        try:
            sites.neighbour_radius(data.coordinates, n)
        except ValueError as error:
            assert "n_near" in str(error)
        else:
            raise AssertionError("n_near=%d was accepted" % n)


def test_censored_data_are_left_out_with_a_warning():
    import warnings
    data = _points(60, 5)
    values = data.variables["V"].measurements.values.to_numpy().copy()
    censoring = np.zeros(len(values))
    censoring[::10] = -1
    cens = geoml.data.PointData(
        pd.DataFrame({"X": data.coordinates[:, 0], "Y": data.coordinates[:, 1],
                      "V": values}), ["X", "Y"])
    cens.add_continuous_variable("V", values, censoring=censoring)
    # a likelihood with no term for a limit leaves them out; the Gaussian
    # one gives each a site of its own (`test_site_censored`)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        site = _build(data=cens, likelihood=lk.Laplace())
    assert any("6 censored" in str(w.message) for w in caught)
    assert site._n_data == 54
    assert _build(data=cens)._n_data == 60
