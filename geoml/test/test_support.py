"""Supports of any size as weighted support points (docs/support.md).

The root lays each row's support points out as rows of their own, each a
ball whose extent goes through the transform; a GP node reading them
averages its kernel over them and returns every support point's marginal
and realizations, drawn inside the support given the support's average.
"""
import numpy as np
import scipy.stats as st
import pandas as pd
import pytest
import tensorflow as tf

import geoml
import geoml.latent as latent
from geoml.latent.inputs import _Inputs, _Support

COLS = ["X", "Y"]


def _points(n=12, seed=3):
    rng = np.random.default_rng(seed)
    return geoml.data.PointData(
        pd.DataFrame(rng.uniform(0, 100, (n, 2)), columns=COLS), COLS)


def _segment_support(n, m, length, angle=0.0, extent=0.0):
    """Supports of `m` points along a segment of `length`, equal weights."""
    t = (np.arange(m) + 0.5) / m - 0.5
    u = np.array([np.cos(angle), np.sin(angle)])
    offsets = np.broadcast_to(t[:, None] * length * u, (n, m, 2)).copy()
    return _Support(tf.constant(offsets, tf.float64),
                    tf.fill([n, m], tf.constant(1.0 / m, tf.float64)),
                    tf.fill([n, m], tf.constant(extent, tf.float64)))


def _x(n=4):
    return tf.constant(np.random.default_rng(0).uniform(20, 80, (n, 2)),
                       tf.float64)


def test_the_root_lays_the_support_points_out_as_rows():
    root = latent.BasicInput(_points(), transform=geoml.transform.Anisotropy2D(
        30.0, 0.5, azimuth=30.0))
    root.refresh(1e-6)
    x = _x()
    support = _segment_support(4, 3, 10.0, angle=0.7, extent=2.0)
    mean, var = root.propagate(_Inputs(x, support=support))
    points = (x[:, None, :] + support.offsets).numpy().reshape(-1, 2)
    expected = root.transform(tf.constant(points) - root.center).numpy()
    np.testing.assert_allclose(mean.numpy(), expected, rtol=1e-12)
    # a ball through a rotation and a scaling stays diagonal: its extent
    # times the squared scale along each output
    jac = root.transform(tf.eye(2, dtype=tf.float64)).numpy() \
        - root.transform(tf.zeros([1, 2], tf.float64)).numpy()
    np.testing.assert_allclose(var.numpy(),
                               2.0 * np.sum(jac ** 2, axis=0)[None, :]
                               * np.ones([12, 1]), rtol=1e-10)


def test_points_through_the_basic_input_are_untouched():
    root = latent.BasicInput(_points(),
                             transform=geoml.transform.Isotropic(40))
    root.refresh(1e-6)
    x = _x()
    mean, var = root.propagate(_Inputs(x))
    np.testing.assert_array_equal(var.numpy(), 0.0)
    # the basic input reads the coordinates alone, as it always has
    mean_u, var_u = root.propagate(_Inputs(x, tf.ones_like(x)))
    np.testing.assert_array_equal(mean_u.numpy(), mean.numpy())
    np.testing.assert_array_equal(var_u.numpy(), 0.0)


def test_a_support_with_a_location_uncertainty_is_refused_for_now():
    root = latent.GaussianInput(_points(),
                                transform=geoml.transform.Isotropic(40))
    root.refresh(1e-6)
    x = _x()
    with pytest.raises(NotImplementedError, match="location uncertainty"):
        root.propagate(_Inputs(x, tf.ones_like(x),
                               _segment_support(4, 3, 10.0)))


def _posterior_gp(seed=5, experts=1):
    """A Gaussian-kernel GP with a posterior that is not its prior."""
    geoml.set_seed(seed)
    pts = _points(30, seed)
    ips = [pts] if experts == 1 else geoml.data.inducing.experts(pts,
                                                                 experts)
    root = latent.BasicInput(ips, transform=geoml.transform.Isotropic(25))
    gp = latent.BasicGP(root, size=1, kernel=geoml.kernels.Gaussian())
    rng = np.random.default_rng(seed)
    for i in range(root.n_experts):
        a = gp.parameters["alpha_white_%d" % i]
        a.set_value(rng.normal(size=a.get_value().shape))
        d = gp.parameters["delta_%d" % i]
        d.set_value(rng.uniform(0.05, 0.5, size=d.get_value().shape))
    gp.refresh(1e-6)
    return root, gp


def _reference(root, gp, x, support):
    """The support's moments from the plain kernel at its points: the
    points' covariance `K`, their covariance with the inducing points `k`,
    and the posterior's `(K + D)^-1` and `alpha`, one expert."""
    pts = (x[:, None, :] + support.offsets).numpy().reshape(-1, 2)
    p_tr = root.transform(tf.constant(pts) - root.center)
    ip = root.transform(root.base_inducing_points[0] - root.center)
    k = gp.covariance_matrix(p_tr, ip).numpy()
    K = gp.covariance_matrix(p_tr, p_tr).numpy()
    inv = gp.cov_smooth_inv[0].numpy()[0]
    alpha = gp.alpha[0].numpy()[0, :, 0]
    bias = gp.parameters["bias_0"].get_value().numpy()
    return k, K, inv, alpha, bias


def test_the_support_means_are_the_points_posterior_means():
    root, gp = _posterior_gp()
    x = _x()
    support = _segment_support(4, 5, 12.0, angle=0.3)
    mean, var = gp.propagate(_Inputs(x, support=support))
    k, K, inv, alpha, bias = _reference(root, gp, x, support)
    np.testing.assert_allclose(mean.numpy()[:, 0], k @ alpha + bias,
                               rtol=1e-10, atol=1e-12)
    # and a support of one point is that point, to the bit of the kernel
    single = _segment_support(4, 1, 0.0)
    mean_1, var_1 = gp.propagate(_Inputs(x, support=single))
    mean_0, var_0 = gp.propagate(_Inputs(x))
    np.testing.assert_allclose(mean_1.numpy(), mean_0.numpy(), rtol=1e-12)
    np.testing.assert_allclose(var_1.numpy(), var_0.numpy(), rtol=1e-9,
                               atol=1e-12)


def test_the_realizations_inside_a_support_have_the_planned_law():
    root, gp = _posterior_gp()
    x = _x()
    m = 4
    support = _segment_support(4, m, 20.0, angle=1.1)
    k, K, inv, alpha, bias = _reference(root, gp, x, support)
    n_sim = 20000
    with latent.network.marginal_draws():
        mean, var = gp.propagate(_Inputs(x, support=support))
        sims = gp.simulate(n_sim, seed=[7, 0]).numpy()[0]  # [n*m, S]
    w = np.full(m, 1.0 / m)
    for row in range(4):
        rows = slice(row * m, (row + 1) * m)
        Kr, kr = K[rows, rows], k[rows]
        # the posterior among the support's points: the law exactly, the
        # support's average included
        expected = Kr - kr @ inv @ kr.T
        var_s = w @ expected @ w
        z = sims[rows]
        np.testing.assert_allclose(np.cov(z), expected, atol=0.03)
        np.testing.assert_allclose(z.mean(axis=1), kr @ alpha + bias,
                                   atol=0.03)
        # the marginal the moments report is the law's
        np.testing.assert_allclose(var.numpy()[rows, 0], np.diag(expected),
                                   rtol=1e-8, atol=1e-10)
        # the support's average is the row's draw: nothing of V reaches it
        avg = w @ z
        assert abs(avg.var() - var_s) < 0.05 * var_s + 1e-3


def test_a_supports_realizations_do_not_depend_on_its_batch():
    root, gp = _posterior_gp()
    x = _x(6)
    support = _segment_support(6, 3, 8.0)
    with latent.network.marginal_draws():
        gp.propagate(_Inputs(x, support=support))
        whole = gp.simulate(5, seed=[3, 0]).numpy()
        part = _Support(support.offsets[2:4], support.weights[2:4],
                        support.extents[2:4])
        gp.propagate(_Inputs(x[2:4], support=part))
        some = gp.simulate(5, seed=[3, 0]).numpy()
    np.testing.assert_allclose(some, whole[:, 6:12], rtol=1e-12)


def test_operations_above_a_gp_act_point_by_point():
    root, gp = _posterior_gp()
    other = latent.BasicGP(root, size=1)
    other.refresh(1e-6)
    top = latent.Multiply(gp, other)
    top.refresh(1e-6)
    x = _x()
    support = _segment_support(4, 3, 10.0)
    mean, var = top.propagate(_Inputs(x, support=support))
    assert mean.shape == (12, 1)
    sims = top.simulate(4, seed=[1, 0])
    assert sims.shape == (1, 12, 4)


def test_a_gp_reading_a_gp_refuses_a_support():
    root, gp = _posterior_gp()
    deep = latent.BasicGP(gp, size=1)
    deep.refresh(1e-6)
    with pytest.raises(NotImplementedError, match="reads"):
        deep.propagate(_Inputs(_x(), support=_segment_support(4, 3, 10.0)))


def test_several_experts_and_the_pathwise_realizations_take_a_support():
    root, gp = _posterior_gp(experts=3)
    x = _x()
    support = _segment_support(4, 3, 10.0)
    mean, var = gp.propagate(_Inputs(x, support=support))
    sims = gp.simulate(200, seed=[2, 0]).numpy()[0]
    assert np.all(np.isfinite(sims)) and sims.shape == (12, 200)
    assert np.all(var.numpy() > 0)
    # the realizations scatter about the means the moments report
    z = (sims.mean(axis=1) - mean.numpy()[:, 0]) \
        / np.sqrt(var.numpy()[:, 0] / 200)
    assert np.all(np.abs(z) < 5)


# --------------------------------------------------------------------------- #
# the support as a fact of the container (stage 4)
# --------------------------------------------------------------------------- #
def test_a_point_container_holds_no_support_until_given_one():
    point = _points(5)
    assert point.support is None
    assert point.get_batched_support([0, 1]) is None


def test_a_declared_support_is_read_back_row_by_row():
    point = _points(5)
    offsets = np.random.default_rng(0).normal(size=(5, 3, 2))
    weights = np.array([[0.5, 0.5, 0.0]] * 5)
    point.set_support(offsets, weights, np.full((5, 3), 0.1))

    got_offsets, got_weights, got_extents = point.get_batched_support([4, 1])
    assert np.array_equal(got_offsets, offsets[[4, 1]])
    assert np.array_equal(got_weights, weights[[4, 1]])
    assert np.array_equal(got_extents, np.full((2, 3), 0.1))
    # equal weights and zero extents by default
    point.set_support(offsets)
    _, weights, extents = point.support
    assert np.allclose(weights, 1 / 3) and not extents.any()


def test_a_support_that_does_not_fit_is_refused():
    point = _points(5)
    with pytest.raises(ValueError, match="offsets must be"):
        point.set_support(np.zeros((4, 3, 2)))
    with pytest.raises(ValueError, match="sum to one"):
        point.set_support(np.zeros((5, 3, 2)), np.full((5, 3), 0.5))
    with pytest.raises(ValueError, match="non-negative"):
        point.set_support(np.zeros((5, 2, 2)), [[1.5, -0.5]] * 5)
    uncertain = geoml.data.GaussianData.from_array(
        np.zeros((3, 2)), np.ones((3, 2)))
    with pytest.raises(TypeError, match="PointData"):
        uncertain.set_support(np.zeros((3, 2, 2)))


def test_the_support_follows_a_subset_and_a_zarr_round_trip(tmp_path):
    point = _points(6)
    offsets = np.random.default_rng(1).normal(size=(6, 2, 2))
    point.set_support(offsets, extents=np.full((6, 2), 0.25))
    point.add_continuous_variable("g", np.arange(6.0))

    subset = point[np.array([True, False, True, True, False, False])]
    assert np.array_equal(subset.support[0], offsets[[0, 2, 3]])

    point.to_zarr(tmp_path / "p.zarr")
    back = geoml.data.PointData.open(tmp_path / "p.zarr")
    for got, want in zip(back.support, point.support):
        assert np.array_equal(got, want)
    # and a store written with none opens as points
    _points(3).to_zarr(tmp_path / "q.zarr")
    assert geoml.data.PointData.open(tmp_path / "q.zarr").support is None


@pytest.mark.parametrize("make", ["grid", "set", "rotated"])
def test_a_block_models_support_is_its_sub_blocks(make):
    if make == "grid":
        blocks = geoml.data.Blocks3D([5, 5, 5], [3, 2, 2], [10, 10, 4],
                                     discretization=[2, 2, 1])
    elif make == "set":
        blocks = geoml.data.BlockSet3D([0, 0, 0], [2, 2, 1], [8, 8, 4],
                                       discretization=[2, 2, 2],
                                       max_levels=1)
        blocks = blocks.split(np.array([True, False, False, False]))
    else:
        blocks = geoml.data.RotatedBlockSet3D(
            [0, 0, 0], [2, 2, 1], [8, 8, 4], azimuth=30,
            discretization=[2, 2, 2], max_levels=1)
    rows = np.arange(blocks.n_data)
    offsets, weights, extents = blocks.get_batched_support(rows)
    coords, n = blocks.get_batched_coordinates(rows)
    m = blocks.rows_per_location

    # the fan-out, read as offsets from each block's centre
    centres = np.asarray(blocks.coordinates)
    assert np.allclose(centres[:, None, :] + offsets,
                       coords.reshape(n, m, 3))
    assert np.allclose(offsets.mean(axis=1), 0, atol=1e-9)
    assert np.allclose(weights, 1 / m)
    # the smallest side of each sub-block, as a ball of its variance
    if make == "grid":
        sides = np.array([[5.0, 5.0, 4.0]])
    else:
        sides = blocks.block_size / 2
    want = np.min(sides, axis=1) ** 2 / 12
    assert extents.shape == weights.shape
    assert np.allclose(extents, np.broadcast_to(want[:, None], extents.shape))


def test_a_block_with_one_sub_block_stays_a_point():
    blocks = geoml.data.Blocks2D([0, 0], [3, 3], [1, 1])
    assert blocks.get_batched_support() is None


def _hole(dip=60.0):
    from geoml.data.drillhole import DrillholeData
    collar = pd.DataFrame({"HoleID": ["H1"], "X": [0.0], "Y": [0.0],
                           "Z": [100.0], "Length": [30.0], "Dip": [dip],
                           "Azimuth": [45.0]})
    holes = DrillholeData(collar, hole="HoleID", x="X", y="Y", z="Z",
                          length="Length", dip="Dip", azimuth="Azimuth")
    holes.add_intervals(
        "assay", pd.DataFrame({"HoleID": "H1", "From": [0.0, 2.0, 10.0],
                               "To": [2.0, 10.0, 30.0],
                               "g": [1.0, 2.0, 3.0]}),
        hole="HoleID", fr="From", to="To")
    return holes


def test_a_drillhole_conversion_writes_no_support_unless_asked():
    assert _hole().as_point_data().support is None


def test_an_interval_is_cut_into_equal_pieces_along_its_hole():
    holes = _hole()
    point = holes.as_point_data(piece=1.0)
    offsets, weights, extents = point.support
    count = np.array([2, 8, 20])
    assert offsets.shape == (3, 20, 3)
    assert np.allclose(weights.sum(axis=1), 1)
    assert np.array_equal((weights > 0).sum(axis=1), count)
    assert not extents.any()
    # every piece's midpoint lies on the hole, at the depth it should
    centres = np.asarray(point.coordinates)
    for row, (top, n) in enumerate(zip([0.0, 2.0, 10.0], count)):
        depth = top + (np.arange(n) + 0.5)
        want = holes.coordinates_at(["H1"] * n, depth)
        assert np.allclose(centres[row] + offsets[row, :n], want)
    # an interval's points average back to its centre on a straight hole
    assert np.allclose((weights[:, :, None] * offsets).sum(axis=1), 0,
                       atol=1e-9)


def test_auto_pieces_take_an_eighth_of_the_median_interval_up_to_32():
    # lengths 2, 8 and 20: the median 8 makes pieces of 1
    _, weights, _ = _hole().as_point_data(piece="auto").support
    assert np.array_equal((weights > 0).sum(axis=1), [2, 8, 20])


def test_one_short_interval_does_not_set_the_auto_piece():
    from geoml.data.drillhole import DrillholeData
    collar = pd.DataFrame({"HoleID": ["H1"], "X": [0.0], "Y": [0.0],
                           "Z": [100.0], "Length": [40.0], "Dip": [90.0],
                           "Azimuth": [0.0]})
    holes = DrillholeData(collar, hole="HoleID", x="X", y="Y", z="Z",
                          length="Length", dip="Dip", azimuth="Azimuth")
    holes.add_intervals(
        "assay", pd.DataFrame({"HoleID": "H1",
                               "From": [0.0, 8.0, 8.1, 16.0, 24.0],
                               "To": [8.0, 8.1, 16.0, 24.0, 32.0],
                               "g": [1.0, 2.0, 3.0, 4.0, 5.0]}),
        hole="HoleID", fr="From", to="To")
    point = holes.as_point_data(piece="auto")
    offsets, weights, _ = point.support
    # the median 8 makes pieces of 1; the 0.1 interval is one point at its
    # centre, where the shortest would have cut every other one into 32
    assert np.array_equal((weights > 0).sum(axis=1), [8, 1, 8, 8, 8])
    assert np.allclose(offsets[1], 0)
    with pytest.raises(ValueError, match="positive"):
        _hole().as_point_data(piece=0)


# --------------------------------------------------------------------------- #
# training on supports (stage 5)
# --------------------------------------------------------------------------- #
def test_the_support_latent_is_the_average_taken_in_data_units():
    rng = np.random.default_rng(4)
    n, m, s = 3, 4, 5
    sims = tf.constant(rng.normal(size=(n * m, 1, s)), tf.float64)
    weights = tf.constant(rng.dirichlet(np.ones(m), size=n), tf.float64)

    # an affine warping: the average of the latents
    support = _Support(tf.zeros([n, m, 1], tf.float64), weights,
                       tf.zeros([n, m], tf.float64))
    lik = geoml.likelihood.Gaussian(geoml.warping.ZScore(1))
    got = lik.row_latent(sims, support)[0].numpy()
    want = np.einsum("nm,nms->ns", weights.numpy(),
                     sims.numpy().reshape(n, m, s))
    assert np.allclose(got[:, 0, :], want)

    # a nonlinear one: back, averaged, forward
    warp = geoml.warping.Log(1)
    lik = geoml.likelihood.Gaussian(warp)
    got = lik.row_latent(sims, support)[0].numpy()
    grades = np.exp(sims.numpy().reshape(n, m, s))
    want = np.log(np.einsum("nm,nms->ns", weights.numpy(), grades))
    # to the warping's own shift off zero
    assert np.allclose(got[:, 0, :], want, atol=1e-5)


def _supported_model(support=None, likelihood=None, n=40, seed=2,
                     experts=1, **options):
    geoml.set_seed(seed)
    rng = np.random.default_rng(seed)
    data = geoml.data.PointData.from_array(rng.uniform(0, 100, (n, 2)))
    data.add_continuous_variable("v", np.sin(data.coordinates[:, 0] / 20)
                                 + 0.1 * rng.normal(size=n))
    if support is not None:
        data.set_support(*support(n))
    ip = geoml.data.inducing.from_kmeans(
        data, 15 if experts == 1 else 12 * experts, seed=0)
    if experts > 1:
        ip = geoml.data.inducing.experts(ip, experts, seed=0)
    root = latent.BasicInput(ip, transform=geoml.transform.Isotropic(25.0))
    leaf = latent.BasicGP(root, size=1)
    lik = likelihood or geoml.likelihood.Gaussian(geoml.warping.ZScore(1))
    return geoml.models.VGPNetwork(
        data, "v", lik, leaf,
        options=geoml.models.GPOptions(verbose=False, jit_predict=False,
                                       **options))


def _bound(model, samples):
    model._step = None
    with model._propagation(rows=model.data.n_data):
        model._refresh(model.options.jitter)
        return float(model._data_log_lik(
            tf.constant(model.data.coordinates, tf.float64),
            tf.constant(model.y, tf.float64),
            tf.constant(model.has_value, tf.float64),
            model._training_inputs(),
            x_var=tf.constant(model.data.get_batched_variance()[0],
                              tf.float64),
            samples=samples, seed=0,
            censoring=tf.constant(model.censoring, tf.float64),
            support=model._batch_support()))


def test_a_support_of_one_point_scores_as_the_point_does():
    one = lambda n: (np.zeros((n, 1, 2)),)
    points = _bound(_supported_model(), 1)
    supported = _bound(_supported_model(one), 4000)
    assert supported == pytest.approx(points, rel=2e-2)


def test_a_model_trains_on_supports_with_both_trainers():
    segment = lambda n: (np.broadcast_to(
        np.stack([np.linspace(-5, 5, 6), np.zeros(6)], axis=1),
        (n, 6, 2)).copy(),)
    model = _supported_model(segment)
    model.train_full(5)
    model.train_svi(1)
    model.train_by_expert(1, batch_size=20)
    assert np.all(np.isfinite(model.training_log))


def test_a_likelihood_that_cannot_read_a_support_is_refused():
    geoml.set_seed(0)
    data = geoml.data.PointData.from_array(
        np.random.default_rng(0).uniform(0, 100, (10, 2)))
    data.add_categorical_variable("r", ["a", "b"],
                                  measurements=np.array(["a", "b"] * 5))
    data.set_support(np.zeros((10, 2, 2)))
    root = latent.BasicInput(data, transform=geoml.transform.Isotropic(25.0))
    # a categorical likelihood scoring each indicator column on its own has
    # no probability to average over a support's points
    with pytest.raises(ValueError, match="cannot read"):
        geoml.models.VGPNetwork(
            data, "r", geoml.likelihood.CategoricalGaussianIndicator(
                2, scoring="columns"),
            latent.BasicGP(root, size=2),
            options=geoml.models.GPOptions(verbose=False))


# --------------------------------------------------------------------------- #
# the nugget (stage 5)
# --------------------------------------------------------------------------- #
def test_a_likelihood_without_a_nugget_registers_nothing_new():
    lik = geoml.likelihood.Gaussian(geoml.warping.ZScore(1))
    assert "nugget" not in lik.parameters and lik._nugget() is None
    with pytest.raises(ValueError, match="nugget_range"):
        geoml.likelihood.Gaussian(geoml.warping.ZScore(1), nugget=0.1)
    lik = geoml.likelihood.Laplace(geoml.warping.ZScore(1), nugget=0.1,
                                   nugget_range=2.0)
    assert lik._nugget().shape == (1, 1, 1)


@pytest.mark.parametrize("cls", [
    geoml.likelihood.Gaussian, geoml.likelihood.Laplace,
    geoml.likelihood.StudentT, geoml.likelihood.EpsilonInsensitive,
    geoml.likelihood.Huber])
def test_beside_a_nugget_the_measurement_error_starts_narrow(cls):
    # a tenth of the variance: each width moved by the power it carries
    plain = cls(geoml.warping.ZScore(1))
    narrow = cls(geoml.warping.ZScore(1), nugget=0.1, nugget_range=1.0)
    for name, power in cls._WIDTH_PARAMETERS.items():
        ratio = narrow.parameters[name].get_value() \
            / plain.parameters[name].get_value()
        np.testing.assert_allclose(ratio, 0.1 ** (power / 2))
    for name in set(plain.parameters) - set(cls._WIDTH_PARAMETERS):
        np.testing.assert_array_equal(narrow.parameters[name].get_value(),
                                      plain.parameters[name].get_value())


def test_the_nugget_field_has_its_covariance_among_a_supports_points():
    lik = geoml.likelihood.Gaussian(geoml.warping.ZScore(1), nugget=0.3,
                                    nugget_range=2.0)
    offsets = np.array([[[0.0, 0.0], [2.0, 0.0]]])
    support = _Support(tf.constant(offsets), tf.constant([[0.5, 0.5]],
                                                         tf.float64),
                       tf.constant([[0.0, 1.0]], tf.float64))
    draws, share = lik._nugget_draws(tf.zeros([2, 1, 40000], tf.float64),
                                     support, seed=[3, 4])
    draws = draws.numpy()[:, 0, :]
    # the second point is a ball of variance 1 per axis: its variance and
    # its covariance with the first are the expected Gaussian kernel's
    scale = 4.0 + np.array([[0.0, 1.0], [1.0, 2.0]])
    want = 0.3 * (4.0 / scale) * np.exp(
        -np.array([[0.0, 4.0], [4.0, 0.0]]) / (2 * scale))
    assert np.allclose(np.cov(draws), want, atol=0.01)
    # and what is left of it on the row's average, in units of the nugget
    w = np.array([0.5, 0.5])
    assert np.allclose(share.numpy(), w @ (want / 0.3) @ w, atol=1e-7)


def _two_point_support(n=3, weights=(0.5, 0.5), extent=0.0):
    offsets = np.tile([[[0.0, 0.0], [1.5, 0.0]]], (n, 1, 1))
    return _Support(tf.constant(offsets),
                    tf.constant(np.tile([weights], (n, 1)), tf.float64),
                    tf.fill([n, 2], tf.constant(extent, tf.float64)))


def test_at_a_point_the_nugget_is_its_own_variance_under_any_warping():
    sims = tf.constant(np.random.default_rng(1).normal(size=(3, 1, 7)),
                       tf.float64)
    lik = geoml.likelihood.Gaussian(geoml.warping.Log(1), nugget=0.3,
                                    nugget_range=2.0)
    latent, variance = lik.row_latent(sims)
    assert np.array_equal(latent.numpy(), sims.numpy())
    assert np.allclose(variance.numpy(), 0.3)
    # a support of one point (a padded row) says the same
    support = _two_point_support(weights=(1.0, 0.0))
    padded = tf.reshape(tf.stack([sims, sims], 1), [6, 1, 7])
    latent, variance = lik.row_latent(padded, support)
    assert np.allclose(latent.numpy(), sims.numpy(), atol=1e-5)
    assert np.allclose(variance.numpy(), 0.3, rtol=1e-4)


def test_on_a_support_the_nugget_is_what_its_average_keeps():
    rng = np.random.default_rng(2)
    sims = tf.constant(rng.normal(size=(6, 1, 50)), tf.float64)
    support = _two_point_support()
    # affine: the plain average, and the nugget's share of it, exactly
    lik = geoml.likelihood.Gaussian(geoml.warping.ZScore(1), nugget=0.3,
                                    nugget_range=2.0)
    latent, variance = lik.row_latent(sims, support, seed=[1, 2])
    plain, _ = geoml.likelihood.Gaussian(geoml.warping.ZScore(1))         .row_latent(sims, support)
    assert np.allclose(latent.numpy(), plain.numpy())
    covariance = 0.3 * np.exp(-1.5 ** 2 / 8)
    want = 0.25 * (0.3 + 0.3 + 2 * covariance)
    assert np.allclose(variance.numpy(), want)
    # a log grade: the average of the grades, centred on its mean over the
    # nugget (the grades' own shift, which a point does not have) -- in
    # expectation: one pair of draws leaves a second-order scatter about it
    # -- and spread as Monte Carlo says
    lik = geoml.likelihood.Gaussian(geoml.warping.Log(1), nugget=0.3,
                                    nugget_range=2.0)
    latent, variance = lik.row_latent(sims, support, seed=[1, 2])
    z = sims.numpy().reshape(3, 2, 50)
    chol = np.linalg.cholesky(np.array([[0.3, covariance],
                                        [covariance, 0.3]]))
    n = chol @ np.random.default_rng(3).normal(size=(2, 200000))
    t = np.log(0.5 * np.exp(z[:, 0, :, None] + n[0])
               + 0.5 * np.exp(z[:, 1, :, None] + n[1]))
    assert np.allclose(latent.numpy()[:, 0, :].mean(-1),
                       t.mean(-1).mean(-1), atol=0.01)
    assert np.allclose(variance.numpy()[:, 0], t.var(-1).mean(-1), rtol=0.1)


def test_the_nugget_is_integrated_inside_the_density():
    rng = np.random.default_rng(5)
    loc = tf.constant(rng.normal(size=(4, 1, 3)), tf.float64)
    point = tf.constant(rng.normal(size=(4, 1, 1)), tf.float64)
    extra = tf.constant(rng.uniform(0.05, 0.5, (4, 1)), tf.float64)
    # Gaussian: closed form, the variances adding
    lik = geoml.likelihood.Gaussian(geoml.warping.ZScore(1))
    noise = float(np.ravel(lik.parameters["noise"].get_value())[0])
    got = lik._noise_log_terms(loc, point, extra).numpy()
    sd = np.sqrt(noise + extra.numpy()[:, :, None])
    want = -0.5 * np.log(2 * np.pi * sd ** 2)         - 0.5 * ((point.numpy() - loc.numpy()) / sd) ** 2
    assert np.allclose(got, want)
    # any other law: the log of the density averaged over the nugget, the
    # noise sharper than the nugget and wider, and the probability of a side
    u = np.linspace(-12, 12, 200001)
    weight = np.exp(-u ** 2 / 2) / np.sqrt(2 * np.pi)
    for scale in (0.1, 1.5):
        lik = geoml.likelihood.Laplace(geoml.warping.ZScore(1))
        lik.parameters["scale"].set_value(np.full([1, 1, 1], scale))
        got = lik._noise_log_terms(loc, point, extra).numpy()
        below = lik._noise_log_terms(loc, point, extra, "log_cdf").numpy()
        for i in range(4):
            for j in range(3):
                d = point.numpy()[i, 0, 0] - loc.numpy()[i, 0, j] \
                    - u * np.sqrt(extra.numpy()[i, 0])
                density = np.exp(-np.abs(d) / scale) / (2 * scale)
                cdf = np.where(d > 0, 1 - 0.5 * np.exp(-d / scale),
                               0.5 * np.exp(d / scale))
                assert np.isclose(got[i, 0, j], np.log(np.trapezoid(
                    density * weight, u)), atol=2e-3), (scale, i, j)
                assert np.isclose(below[i, 0, j], np.log(np.trapezoid(
                    cdf * weight, u)), atol=2e-3), (scale, i, j)


def test_a_point_prediction_integrates_the_nugget_into_the_value():
    sims = tf.constant(np.random.default_rng(0).normal(size=(5, 1, 3)),
                       tf.float64)
    mu = tf.zeros([5, 1], tf.float64)
    with_nugget = geoml.likelihood.Gaussian(
        geoml.warping.Log(1), nugget=0.4, nugget_range=1.0)
    plain = geoml.likelihood.Gaussian(geoml.warping.Log(1))
    # the same measurement error, which starts narrower beside a nugget
    plain.parameters["noise"].set_value(
        with_nugget.parameters["noise"].get_value())
    got = with_nugget.predict(mu, mu, sims, mu)
    want = plain.predict(mu, mu, sims, mu,
                         jitter=tf.fill([5, 1], tf.constant(0.4, tf.float64)))
    for key in ("simulations", "noise_variance", "dispersion"):
        assert np.allclose(got[key], want[key], equal_nan=True), key


def test_a_blocks_dispersion_holds_the_nugget_inside_its_points():
    sims = tf.constant(np.random.default_rng(6).normal(size=(4, 1, 3)) * 0.3,
                       tf.float64)
    mu = tf.zeros([4, 1], tf.float64)
    with_nugget = geoml.likelihood.Gaussian(
        geoml.warping.Log(1), nugget=0.4, nugget_range=1.0)
    plain = geoml.likelihood.Gaussian(geoml.warping.Log(1))
    # the same measurement error, which starts narrower beside a nugget
    plain.parameters["noise"].set_value(
        with_nugget.parameters["noise"].get_value())
    got = with_nugget.predict(mu, mu, sims, mu, n_splits=2)
    want = plain.predict(mu, mu, sims, mu, n_splits=2,
                         jitter=tf.fill([4, 1], tf.constant(0.4, tf.float64)))
    assert np.allclose(got["simulations"], want["simulations"])
    # a lognormal's variance at every point, over the nugget alone
    z = sims.numpy()[:, 0, :]
    spread = np.exp(2 * z + 0.4) * (np.exp(0.4) - 1)
    extra = spread.reshape(2, 2, 3).mean(1).mean(1)
    assert np.allclose(np.ravel(got["dispersion"]) - np.ravel(want["dispersion"]),
                       extra, rtol=0.02)


def test_the_nugget_is_held_where_the_data_hold_one_support_size():
    nugget = lambda: geoml.likelihood.Gaussian(
        geoml.warping.ZScore(1), nugget=0.1, nugget_range=2.0)
    with pytest.warns(UserWarning, match="one size"):
        model = _supported_model(likelihood=nugget())
    assert model.likelihoods[0].parameters["nugget"].fixed

    def mixed(n):
        offsets = np.zeros((n, 4, 2))
        offsets[n // 2:, :, 0] = np.linspace(-6, 6, 4)
        return (offsets,)
    model = _supported_model(mixed, likelihood=nugget())
    nug = model.likelihoods[0].parameters["nugget"]
    assert not nug.fixed
    start = np.array(nug.get_value())
    model.train_full(5)
    assert np.all(np.isfinite(model.training_log))
    assert not np.array_equal(nug.get_value(), start)


def test_a_model_with_a_nugget_saves_and_opens(tmp_path):
    model = _supported_model(
        lambda n: (np.zeros((n, 2, 2)) + [[[-3, 0], [3, 0]]],),
        likelihood=geoml.likelihood.Gaussian(
            geoml.warping.ZScore(1), nugget=0.2, nugget_range=3.0))
    model.likelihoods[0].parameters["nugget"].set_value(
        np.full([1, 1, 1], 0.15))
    model.save(tmp_path / "m.zarr")
    back = geoml.models.VGPNetwork.open(tmp_path / "m.zarr")
    assert back.likelihoods[0].nugget_range == 3.0
    assert np.allclose(back.likelihoods[0]._nugget(), 0.15)
    assert back.data.support is not None


# --------------------------------------------------------------------------- #
# predicting blocks through their support (stage 6)
# --------------------------------------------------------------------------- #
def _blocks():
    return geoml.data.Blocks2D([10, 10], [5, 4], [20, 20],
                               discretization=[3, 3])


def _sub_block_means(model, blocks):
    """Each block's mean of its sub-blocks' latent means, the sub-blocks
    predicted as points: what fanning a block out gave until 0.11.0."""
    points = geoml.data.PointData.from_array(
        blocks.get_batched_coordinates(np.arange(blocks.n_data))[0])
    model.predict(points, n_sim=2)
    mean = np.asarray(points.variables["v"].latent_mean.values)
    return mean.reshape(blocks.n_data, -1).mean(axis=1)


def test_a_block_is_predicted_from_its_centre_and_support():
    model = _supported_model()
    model.train_full(3)
    supported = _blocks()
    model.predict(supported, n_sim=8)
    a = supported.variables["v"]
    # a support point's posterior mean is the point's, read through a ball
    # of its sub-block's variance, so the block's latent mean is the mean of
    # its sub-blocks' but for that smoothing; its realizations carry the
    # variance the support leaves inside the block given its mean
    diff = np.asarray(a.latent_mean.values)         - _sub_block_means(model, _blocks())
    assert 0 < np.max(np.abs(diff)) < 2e-3
    sims = np.asarray(a.simulations)
    assert sims.shape == (20, 8) and np.all(np.isfinite(sims))
    assert np.all(np.asarray(a.dispersion.values) > 0)


def test_a_blocks_answer_does_not_depend_on_its_batch():
    model = _supported_model()
    whole, parts = _blocks(), _blocks()
    model.predict(whole, n_sim=4)
    keep = np.zeros(whole.n_data, dtype=bool)
    keep[[1, 7, 13]] = True
    model.predict(parts, n_sim=4, where=keep)
    assert np.allclose(np.asarray(whole.variables["v"].simulations)[keep],
                       np.asarray(parts.variables["v"].simulations)[keep])


def test_a_network_that_cannot_read_a_support_refuses_blocks():
    """Under the marginal rule a GP on a GP has no covariance among a
    block's points to average with; until 0.11.0 it fanned the block out
    into its sub-blocks as points, and now refuses before writing anything,
    saying how to switch to the joint rule -- after which it predicts."""
    geoml.set_seed(0)
    data = _supported_model().data
    root = latent.BasicInput(geoml.data.inducing.from_kmeans(data, 10,
                                                             seed=0),
                             transform=geoml.transform.Isotropic(25.0))
    first = latent.BasicGP(root, size=1)
    leaf = latent.BasicGP(latent.Concatenate(root, first), size=1)
    # a GP on a GP reads a support under the joint rule only
    model = geoml.models.VGPNetwork(
        data, "v", geoml.likelihood.Gaussian(geoml.warping.ZScore(1)), leaf,
        options=geoml.models.GPOptions(verbose=False, jit_predict=False,
                                       propagation="marginal"))
    assert "marginal rule" in model._support_refusal()
    blocks = _blocks()
    with pytest.raises(ValueError, match="propagation = 'joint'"):
        model.predict(blocks, n_sim=2)
    assert "v" not in blocks.variables

    model.options.propagation = "joint"
    model.options.expert_propagation = "independent"
    assert model._support_refusal() is None
    model.predict(blocks, n_sim=2)
    assert np.all(np.isfinite(np.asarray(blocks.variables["v"].simulations)))


def test_an_uncertain_input_gp_refuses_blocks():
    data = _supported_model().data
    root = latent.BasicInput(geoml.data.inducing.from_kmeans(data, 10,
                                                             seed=0),
                             transform=geoml.transform.Isotropic(25.0))
    leaf = latent.UncertainInputGP(root, size=1)
    model = geoml.models.VGPNetwork(
        data, "v", geoml.likelihood.Gaussian(geoml.warping.ZScore(1)), leaf,
        options=geoml.models.GPOptions(verbose=False, jit_predict=False))
    blocks = _blocks()
    with pytest.raises(ValueError, match="UncertainInputGP"):
        model.predict(blocks, n_sim=2)
    assert "v" not in blocks.variables


def test_points_holding_a_support_are_predicted_over_it():
    model = _supported_model()
    target = _points(6)
    target.set_support(np.zeros((6, 3, 2)) + [[[-4, 0], [0, 0], [4, 0]]])
    model.predict(target, n_sim=3)
    assert np.all(np.isfinite(np.asarray(target.variables["v"].simulations)))



# measurements over a support, and supports of unequal weights (stage 16)
# --------------------------------------------------------------------------- #
def test_a_support_of_unequal_weights_is_averaged_by_its_weights():
    model = _supported_model()
    centres = _points(6)
    offsets = np.zeros((6, 2, 2)) + [[[-6.0, 0.0], [5.0, 2.0]]]
    uneven = _points(6)
    uneven.set_support(offsets, [[0.25, 0.75]] * 6)
    model.predict(uneven, n_sim=3)
    # the latent mean is linear in the points' posterior means
    ends = [geoml.data.PointData.from_array(centres.coordinates + o)
            for o in offsets[0]]
    for end in ends:
        model.predict(end, n_sim=3)
    want = 0.25 * np.asarray(ends[0].values("v/latent_mean"))         + 0.75 * np.asarray(ends[1].values("v/latent_mean"))
    np.testing.assert_allclose(np.asarray(uneven.values("v/latent_mean")),
                               want, rtol=1e-9, atol=1e-12)
    # and the weights tell: the same points read the other way round differ
    swapped = _points(6)
    swapped.set_support(offsets, [[0.75, 0.25]] * 6)
    model.predict(swapped, n_sim=3)
    assert not np.allclose(np.asarray(swapped.values("v/latent_mean")),
                           np.asarray(uneven.values("v/latent_mean")))


def test_a_support_of_one_point_measures_as_the_point_does():
    model = _supported_model()
    points = _points(30)
    one = _points(30)
    one.set_support(np.zeros((30, 1, 2)))
    # the two paths draw different realizations of one law: the means
    # agree within Monte Carlo, five standard errors of a difference
    a = model.predict_measurements(points, n_sim=2000, n_nodes=4)["v"]
    b = model.predict_measurements(one, n_sim=2000, n_nodes=4)["v"]
    error = 5 * np.sqrt(2 / 2000) * a.std(axis=2)
    assert np.all(np.abs(b.mean(axis=2) - a.mean(axis=2)) < error)
    np.testing.assert_allclose(b.std(axis=2), a.std(axis=2), rtol=0.1)


def test_a_measurement_over_a_support_is_batch_invariant():
    model = _supported_model(prediction_batch_size=5)
    target = _points(12)
    target.set_support(*_segments(12))
    whole = model.predict_measurements(target, n_sim=4, n_nodes=4)["v"]
    model.options.prediction_batch_size = 1000
    again = model.predict_measurements(target, n_sim=4, n_nodes=4)["v"]
    np.testing.assert_allclose(whole, again, rtol=1e-10, atol=1e-12)


def test_the_pits_over_a_support_are_uniform_on_data_the_model_made():
    model = _supported_model(likelihood=geoml.likelihood.Gaussian(
        geoml.warping.ZScore(1), nugget=0.05, nugget_range=2.0),
        support=_segments)
    target = _points(300, seed=11)
    target.set_support(*_segments(300))
    # each row's datum from a realization of its own, past the ones the
    # PIT is read against: one realization is one field over every row,
    # and rows sharing it would not be independent draws
    drawn = model.predict_measurements(target, n_sim=400, n_nodes=1)["v"]
    target.add_continuous_variable(
        "v", drawn[np.arange(300), 0, 100 + np.arange(300)])
    model.predict(target, n_sim=100)
    pit = target.get_metadata("pit_v")
    assert np.all(np.isfinite(pit))
    assert st.kstest(pit, "uniform").pvalue > 0.01


def test_cross_validation_scores_a_supported_container():
    model = _supported_model(support=_segments)
    rng = np.random.default_rng(0)
    model.data.add_metadata("fold", rng.integers(0, 2, model.data.n_data))
    oof, scores = geoml.models.cross_validate(model, iterations=3,
                                              n_sim=5, n_nodes=4)
    assert np.isfinite(scores.select_dtypes("number").to_numpy()).all()
    assert np.all(np.isfinite(np.asarray(oof.values("v/prediction"))))


# expert slots reading a support (stage 11, D20)
# --------------------------------------------------------------------------- #
def _segments(n):
    t = np.linspace(-5, 5, 6)
    return (np.broadcast_to(np.stack([t, 0.5 * t], axis=1),
                            (n, 6, 2)).copy(),)


def test_every_expert_in_the_slots_gives_the_plain_support_path():
    model = _supported_model(_segments, experts=3)
    model.train_full(3)
    plain, slotted = _blocks(), _blocks()
    model.predict(plain, n_sim=4)
    model.predict_by_expert(slotted, n_sim=4, coverage=1.0)
    for column in ("latent_mean", "latent_variance", "prediction",
                   "dispersion"):
        np.testing.assert_allclose(slotted.values("v/" + column),
                                   plain.values("v/" + column),
                                   rtol=1e-9, atol=1e-12, err_msg=column)
    np.testing.assert_allclose(np.asarray(slotted.variables["v"].simulations),
                               np.asarray(plain.variables["v"].simulations),
                               rtol=1e-9, atol=1e-12)


def test_points_holding_a_support_are_predicted_by_expert():
    model = _supported_model(_segments, experts=3)
    model.train_full(3)
    plain, slotted = _points(8), _points(8)
    for target in (plain, slotted):
        target.set_support(*_segments(8))
    model.predict(plain, n_sim=3)
    model.predict_by_expert(slotted, n_sim=3, coverage=1.0)
    np.testing.assert_allclose(slotted.values("v/prediction"),
                               plain.values("v/prediction"), rtol=1e-9)
    # with fewer experts a location keeps its own, and its answer whatever
    # the batch it rides in
    few, again = _points(8), _points(8)
    for target in (few, again):
        target.set_support(*_segments(8))
    model.predict_by_expert(few, n_sim=3)
    model.options.prediction_batch_size = 3
    model.predict_by_expert(again, n_sim=3)
    np.testing.assert_allclose(again.values("v/prediction"),
                               few.values("v/prediction"), rtol=1e-9)


def test_an_epoch_by_expert_on_supports_adds_up_to_the_bound():
    """At fixed parameters, every expert active, the training draws fixed:
    the rows' supports ride in their batches and each row counts once."""
    model = _supported_model(_segments, experts=3,
                             fresh_training_draws=False)
    model.train_full(3)
    for parameter in model._all_parameters:
        parameter.fix()
    with model._propagation():
        model._refresh(model.options.jitter)
        data = float(model._data_log_lik(
            tf.constant(model.data.coordinates, tf.float64),
            tf.constant(model.y, tf.float64),
            tf.constant(model.has_value, tf.float64),
            [{} for _ in model.variables],
            x_var=tf.constant(model.data.get_batched_variance()[0],
                              tf.float64),
            samples=model.options.training_samples, seed=model.options.seed,
            censoring=tf.constant(model.censoring, tf.float64),
            support=model._batch_support()))
        kl = float(tf.add_n([node.kl_divergence()
                             for node in model._nodes()]))
    full = data - kl + float(model.log_prior())
    record = model.train_by_expert(1, coverage=1.0, batch_size=15)
    np.testing.assert_allclose(record["bound"][0], full, rtol=1e-9)


# a GP node reading a GP node on a support (stage 12, D18)
# --------------------------------------------------------------------------- #
import geoml.kernels as kr
from geoml.latent.network import _Joint


@pytest.mark.parametrize("kernel", [kr.Gaussian, kr.Exponential,
                                    kr.Matern32, kr.Matern52,
                                    kr.RationalQuadratic])
def test_correlated_points_read_the_expected_kernel(kernel):
    """`E[k(h_p, h_q)]` over a row's points, jointly Gaussian, against
    Monte Carlo over their joint draws."""
    rng = np.random.default_rng(0)
    data = _points(20)
    root = latent.BasicInput(data)
    node = latent.BasicGP(root, size=1, kernel=kernel())
    ranges = np.asarray(node.parameters["ranges"].get_value()).ravel()
    n, m, d = 2, 4, 2
    mean = rng.normal(scale=0.5, size=(n, m, d)) * ranges
    cov = np.empty((n, m, m, d))
    for i in range(n):
        for j in range(d):
            a = rng.normal(size=(m, m)) * 0.3 * ranges[j]
            cov[i, :, :, j] = a @ a.T + 0.05 * ranges[j] ** 2 * np.eye(m)
    variance = np.einsum("nppd->npd", cov)
    joint = _Joint(tf.constant(mean.reshape(n * m, d)),
                   tf.constant(variance.reshape(n * m, d)), None,
                   tf.constant(cov))
    expected = np.asarray(node._support_pairs(joint, n, m))

    draws = 200000
    h = np.empty((draws, n, m, d))
    for i in range(n):
        for j in range(d):
            h[:, i, :, j] = rng.multivariate_normal(mean[i, :, j],
                                                    cov[i, :, :, j], draws)
    dist = np.sqrt(np.sum(((h[:, :, :, None, :] - h[:, :, None, :, :])
                           / ranges) ** 2, axis=-1))
    reference = np.asarray(node.kernel.kernelize(
        tf.constant(dist))).mean(axis=0)
    np.testing.assert_allclose(expected, reference, atol=4e-3)
    # a point against itself is one value: the kernel at zero
    np.testing.assert_allclose(np.einsum("npp->np", expected), 1.0)


def _deep_supported_model(support=None, n=40, seed=2, experts=1,
                          link="concatenate", **options):
    """A GP reading the coordinates and a GP of them, through `link`."""
    geoml.set_seed(seed)
    rng = np.random.default_rng(seed)
    data = geoml.data.PointData.from_array(rng.uniform(0, 100, (n, 2)))
    data.add_continuous_variable("v", np.sin(data.coordinates[:, 0] / 20)
                                 + 0.1 * rng.normal(size=n))
    if support is not None:
        data.set_support(*support(n))
    ip = geoml.data.inducing.from_kmeans(
        data, 15 if experts == 1 else 12 * experts, seed=0)
    if experts > 1:
        ip = geoml.data.inducing.experts(ip, experts, seed=0)
    root = latent.BasicInput(ip, transform=geoml.transform.Isotropic(25.0))
    first = latent.BasicGP(root, size=2)
    second = latent.BasicGP(root, size=2)
    middle = {
        "concatenate": lambda: latent.Concatenate(root, first),
        "linear": lambda: latent.Linear(first, size=1),
        "select": lambda: latent.SelectInput(first, [1]),
        "add": lambda: latent.Add(first, second),
        "combination": lambda: latent.LinearCombination(first, second),
        "bias": lambda: latent.Bias(first),
        "scale": lambda: latent.Scale(first),
    }[link]()
    leaf = latent.BasicGP(middle, size=1)
    return geoml.models.VGPNetwork(
        data, "v", geoml.likelihood.Gaussian(geoml.warping.ZScore(1)), leaf,
        options=geoml.models.GPOptions(verbose=False, jit_predict=False,
                                       **options)), middle


@pytest.mark.parametrize("link", ["concatenate", "linear", "select", "add",
                                  "combination", "bias", "scale"])
def test_every_linear_operation_carries_the_covariance_among_the_points(
        link):
    """What a GP node reads through an operation on a support: each
    expert's covariance among a row's points, whose diagonal is the
    variance it carries at every point, the parents' rules applied alike."""
    model, middle = _deep_supported_model(link=link)
    model.train_full(2)
    n, m = 5, 3
    offsets = np.zeros((n, m, 2)) + [[[-6, 0], [0, 2], [5, -1]]]
    inputs = _Inputs(tf.constant(model.data.coordinates[:n]),
                     support=_Support(
                         tf.constant(offsets),
                         tf.fill([n, m], tf.constant(1 / m, tf.float64)),
                         tf.zeros([n, m], tf.float64)))
    with model._propagation(rows=n):
        model._refresh(model.options.jitter)
        out = middle.propagate(inputs)
    assert out.experts is not None
    for e in out.experts:
        assert e.within is not None
        diagonal = np.einsum("nppk->npk", np.asarray(e.within))
        np.testing.assert_allclose(
            diagonal, np.asarray(e.variance).reshape(n, m, -1), atol=1e-12)
        # and it is a covariance: symmetric, positive semi-definite
        within = np.moveaxis(np.asarray(e.within), -1, 1)
        np.testing.assert_allclose(within, np.swapaxes(within, -1, -2),
                                   atol=1e-12)
        assert np.min(np.linalg.eigvalsh(within)) > -1e-10


def test_a_deep_support_of_one_point_scores_as_the_point_does():
    one = lambda n: (np.zeros((n, 1, 2)),)
    points = _bound(_deep_supported_model()[0], 1)
    supported = _bound(_deep_supported_model(one)[0], 4000)
    assert supported == pytest.approx(points, rel=2e-2)


def test_a_gp_on_a_gp_trains_on_supports_with_every_trainer():
    model, _ = _deep_supported_model(_segments, experts=3)
    model.train_full(3)
    model.train_svi(1)
    model.train_by_expert(1, batch_size=20)
    assert np.all(np.isfinite(model.training_log))
    assert model._support_refusal() is None


def test_a_deep_networks_block_is_predicted_from_its_support():
    model, _ = _deep_supported_model()
    model.train_full(3)
    supported = _blocks()
    model.predict(supported, n_sim=8)
    a = supported.variables["v"]
    diff = np.asarray(a.latent_mean.values)         - _sub_block_means(model, _blocks())
    assert np.max(np.abs(diff)) < 2e-2
    sims = np.asarray(a.simulations)
    assert sims.shape == (20, 8) and np.all(np.isfinite(sims))
    assert np.all(np.asarray(a.dispersion.values) > 0)
    # by expert, every expert in the slots, the same answer
    model, _ = _deep_supported_model(experts=3)
    model.train_full(3)
    plain, slotted = _blocks(), _blocks()
    model.predict(plain, n_sim=4)
    model.predict_by_expert(slotted, n_sim=4, coverage=1.0)
    for column in ("latent_mean", "latent_variance", "prediction"):
        np.testing.assert_allclose(slotted.values("v/" + column),
                                   plain.values("v/" + column),
                                   rtol=1e-9, atol=1e-12, err_msg=column)


# a walk on a support (stage 13, D19)
# --------------------------------------------------------------------------- #
def _walk_supported_model(support=None, n=60, seed=3, experts=1):
    geoml.set_seed(seed)
    rng = np.random.default_rng(seed)
    data = geoml.data.PointData.from_array(rng.uniform(0, 100, (n, 2)))
    data.add_continuous_variable("v", np.sin(data.coordinates[:, 0] / 20)
                                 + 0.1 * rng.normal(size=n))
    if support is not None:
        data.set_support(*support(n))
    ip = geoml.data.inducing.from_kmeans(
        data, 30 if experts == 1 else 15 * experts, seed=0)
    if experts > 1:
        ip = geoml.data.inducing.experts(ip, experts, seed=0)
    root = latent.BasicInput(ip, transform=geoml.transform.Isotropic(40.0))
    walk = latent.GPWalk(latent.BasicGP(root, size=2))
    leaf = latent.BasicGP(walk, size=1, isotropic=True)
    model = geoml.models.VGPNetwork(
        data, "v", geoml.likelihood.Gaussian(geoml.warping.ZScore(1)), leaf,
        options=geoml.models.GPOptions(verbose=False, jit_predict=False))
    # a field that moves the points
    field = walk.field
    for i in range(root.n_experts):
        field.parameters["alpha_white_%d" % i].set_value(
            rng.normal(size=[2, root.n_ip[i], 1]))
    walk.parameters["amp"].set_value(3.0)
    return model, walk


def test_a_walk_carries_a_support_from_its_centre_to_first_order():
    """The support's points carried through the centre's Jacobian against
    each point walked on its own: the error falls as the square of the
    support's size."""
    model, walk = _walk_supported_model()
    n, m = 6, 4
    centres = model.data.coordinates[:n]
    shape = np.array([[-1, -1], [1, -0.5], [0.5, 1], [-0.5, 0.8]])
    errors = []
    for size in (2.0, 1.0, 0.5):
        offsets = np.broadcast_to(shape * size, (n, m, 2)).copy()
        supported = _Inputs(tf.constant(centres), support=_Support(
            tf.constant(offsets),
            tf.fill([n, m], tf.constant(1 / m, tf.float64)),
            tf.zeros([n, m], tf.float64)))
        each = _Inputs(tf.constant(
            (centres[:, None, :] + offsets).reshape(-1, 2)))
        with model._propagation(rows=n * m):
            model._refresh(model.options.jitter)
            carried = walk.propagate(supported)
            walked = walk.propagate(each)
        assert carried.experts[0].within is not None
        errors.append(np.max(np.abs(np.asarray(carried[0])
                                    - np.asarray(walked[0]))))
        # the walk moves the points much farther than the error
        moved = np.max(np.abs(np.asarray(walked[0]) - np.asarray(
            model.leaves[0].parent.walker.propagate(each)[0])))
        assert errors[-1] < 0.2 * moved
    # quadratic: halving the support quarters the error
    assert errors[1] < errors[0] / 3 and errors[2] < errors[1] / 3


def test_a_walk_network_trains_on_supports():
    model, _ = _walk_supported_model(_segments)
    assert model._support_refusal() is None
    model.train_full(3)
    model.train_svi(1)
    assert np.all(np.isfinite(model.training_log))


def test_a_walk_networks_block_is_predicted_from_its_support():
    model, _ = _walk_supported_model()
    supported = _blocks()
    model.predict(supported, n_sim=8)
    a = supported.variables["v"]
    diff = np.asarray(a.latent_mean.values)         - _sub_block_means(model, _blocks())
    assert np.max(np.abs(diff)) < 2e-2
    sims = np.asarray(a.simulations)
    assert sims.shape == (20, 8) and np.all(np.isfinite(sims))
    assert np.all(np.asarray(a.dispersion.values) > 0)
    # by expert, every expert in the slots, the same answer
    model, _ = _walk_supported_model(experts=3)
    plain, slotted = _blocks(), _blocks()
    model.predict(plain, n_sim=4)
    model.predict_by_expert(slotted, n_sim=4, coverage=1.0)
    for column in ("latent_mean", "latent_variance", "prediction"):
        np.testing.assert_allclose(slotted.values("v/" + column),
                                   plain.values("v/" + column),
                                   rtol=1e-9, atol=1e-12, err_msg=column)



# --------------------------------------------------------------------------- #
# categories on a support (plan 2026-12-19, step 14)
# --------------------------------------------------------------------------- #
def _rock_model(make, n=40, seed=4):
    """A rock type in three layers along X, each row a short segment, and a
    model of it through the likelihood `make` builds."""
    import geoml.data.contacts as gc
    geoml.set_seed(seed)
    rng = np.random.default_rng(seed)
    data = geoml.data.PointData.from_array(rng.uniform(0, 100, (n, 2)))
    x = data.coordinates[:, 0]
    rock = np.where(x < 35, "a", np.where(x < 70, "b", "c"))
    if make == "ordered":
        data.add_rock_type_variable("r", ["a", "b", "c"],
                                    measurements_a=rock, ordered=True)
        lik = geoml.likelihood.OrderedGaussianIndicator(2)
    else:
        data.add_rock_type_variable("r", ["a", "b", "c"],
                                    measurements_a=rock)
        lik = {"largest": lambda: geoml.likelihood.CategoricalGaussianIndicator(3),
               "priority": lambda: geoml.likelihood.HierarchicalGaussianIndicator(3),
               "map": lambda: geoml.likelihood.CategoryMapIndicator(
                   gc.priority_map(["a", "b", "c"]))}[make]()
    segment = np.stack([np.linspace(-3, 3, 4), np.zeros(4)], axis=1)
    data.set_support(np.broadcast_to(segment, (n, 4, 2)).copy())
    ip = geoml.data.inducing.from_kmeans(data, 15, seed=0)
    root = latent.BasicInput(ip, transform=geoml.transform.Isotropic(25.0))
    return geoml.models.VGPNetwork(
        data, "r", lik, latent.BasicGP(root, size=lik.size),
        options=geoml.models.GPOptions(verbose=False, jit_predict=False))


@pytest.mark.parametrize("make", ["largest", "priority", "map", "ordered"])
def test_a_categorical_likelihood_trains_and_predicts_on_supports(make):
    """Every categorical likelihood reads a support in training, and a
    block's probabilities are the mean of its sub-blocks' predicted as
    points."""
    model = _rock_model(make)
    model.train_full(10)
    assert np.all(np.isfinite(model.training_log))

    blocks = _blocks()
    model.predict(blocks, n_sim=2)
    labels = model.data.variables["r"].labels
    prob = np.stack([np.asarray(blocks.variables["r"].components[c]
                                .probability.values) for c in labels], axis=1)
    assert np.allclose(prob.sum(axis=1), 1.0, atol=1e-8)

    points = geoml.data.PointData.from_array(
        _blocks().get_batched_coordinates(np.arange(blocks.n_data))[0])
    model.predict(points, n_sim=2)
    sub = np.stack([np.asarray(points.variables["r"].components[c]
                               .probability.values) for c in labels], axis=1)
    mean = sub.reshape(blocks.n_data, -1, len(labels)).mean(axis=1)
    # a support point is read through a ball of its sub-block's variance,
    # which smooths it a little against a bare point (as for a grade)
    assert np.max(np.abs(prob - mean)) < 5e-3

    # each category's proportion of each block in every realization, the
    # categories accounting for the whole block (plan step 16)
    rock = blocks.variables["r"]
    share = np.stack([np.asarray(rock.components[c].proportion[:, :])
                      for c in labels], axis=1)
    assert share.shape == (blocks.n_data, len(labels), 2)
    assert np.allclose(share.sum(axis=1), 1.0, atol=1e-6)
    spread = np.stack([np.asarray(rock.components[c].dispersion.values)
                       for c in labels], axis=1)
    assert np.all((spread >= 0) & (spread <= 0.25 + 1e-9))
    assert not any(hasattr(rock.components[c], "proportions")
                   for c in labels)
