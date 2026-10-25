"""`GriddedVGP` with a `Linear` leaf: several outputs mixed from several
gridded nodes, one joint site per measured output at each location.

The marginal likelihood and the predictions against the dense formulas of
the linear model of coregionalization; outputs measured at different
locations reading only what was measured; an identity mixing of
independent nodes being independent models; the iterative route agreeing
with the dense one; the CVI E-step under a Student's t against dense CVI;
a whitened vector variable training and predicting, and a save keeping it;
the realizations carrying the outputs' cross-covariance; and the
constructor's refusals.
"""
import numpy as np
import pytest
import tensorflow as tf

import geoml
import geoml.gridded as gridded
import geoml.gridded.posterior as gp
from geoml.gridded import expectations as ex
from geoml.gridded.interpolation import Interpolation

WEIGHTS = np.array([[0.9, 0.5, -0.3], [0.2, -0.6, 0.8]])
RANGES = [[3.0, 2.0], [1.5, 4.0]]
NOISE = np.array([0.05, 0.1, 0.02])


def _fields(x):
    a = np.sin(x[:, 0] / 1.5) + 0.5 * np.cos(x[:, 1] / 2.0)
    b = np.cos(x[:, 0] / 0.8) * np.sin(x[:, 1] / 1.2)
    return np.stack([a, b], axis=1) @ WEIGHTS


def _locations(n, seed):
    return np.random.default_rng(seed).uniform(0.0, 10.0, (n, 2))


def _vector_data(n=60, seed=0):
    x = _locations(n, seed)
    y = _fields(x) + np.sqrt(NOISE) * np.random.default_rng(
        seed + 1).standard_normal((n, 3))
    data = geoml.data.PointData.from_array(x)
    data.add_vector_variable("M", ["a", "b", "c"], y)
    return data


def _leaf(spacing=0.4, kernel=None, n_members=2, size=3):
    members = [gridded.GP(spacing=[spacing, spacing],
                          kernel=kernel or geoml.kernels.Matern32())
               for _ in range(n_members)]
    return gridded.Linear(gridded.Concatenate(*members), size=size), members


def _vector_model(data, likelihood=None, **kwargs):
    geoml.set_seed(3)
    leaf, members = _leaf(**kwargs)
    likelihood = likelihood or geoml.likelihood.Gaussian(
        geoml.warping.Identity(3))
    model = gridded.GriddedVGP(data, {"M": likelihood}, leaf,
                               options=geoml.models._ModelOptions(
                                   verbose=False))
    for member, ranges in zip(members, RANGES):
        member.parameters["ranges"].set_value(ranges)
    leaf.parameters["weights"].set_value(WEIGHTS)
    if "noise" in likelihood.parameters:
        likelihood.parameters["noise"].set_value(NOISE.reshape(1, 3, 1))
    return model


def _float64(model):
    # the model's arithmetic in float64, for the dense comparisons
    model.dtype = tf.float64
    x = np.asarray(model.data.coordinates, dtype=float)[model._rows]
    model._interpolations = [Interpolation(m.grid, m.to_frame(x), tf.float64)
                             for m in model.members]
    return model


def _dense(model):
    """``W Σ Wᵀ`` between the sites, their residual and their prior
    variance, from dense matrices."""
    link = model._link()
    x = np.asarray(model.data.coordinates, dtype=float)[model._rows]
    cross, residual = 0.0, 0.0
    for l, member in enumerate(model.members):
        prior = member.prior(tf.float64)
        rows = Interpolation(member.grid, member.to_frame(x),
                             tf.float64).to_dense().numpy()
        k = prior.matvec(tf.eye(prior.size, dtype=tf.float64)).numpy()
        located = rows[link.location]
        c = link.mixing[l, link.output]
        block = located @ k @ located.T
        cross = cross + c[:, None] * c[None, :] * block
        residual = residual + c ** 2 * np.maximum(
            prior.amplitude ** 2 - np.diag(block), 0.0)
    return cross, residual


def _dense_marginal(model):
    y, _ = model._measurements()
    cross, residual = _dense(model)
    noise = model._noise()
    covariance = cross + np.diag(noise + residual)
    design = np.eye(model.n_outputs)[model._site_output]
    solve = np.linalg.solve(covariance, np.column_stack([y, design]))
    mean = np.linalg.solve(design.T @ solve[:, 1:], design.T @ solve[:, 0])
    r = y - design @ mean
    _, logdet = np.linalg.slogdet(covariance)
    value = -0.5 * (r @ np.linalg.solve(covariance, r) + logdet
                    + len(y) * np.log(2 * np.pi))
    return value, mean


def test_the_joint_marginal_is_the_dense_formula():
    model = _float64(_vector_model(_vector_data()))
    assert len(model._site_location) == 3 * 60
    out, jacobian = model._marginal([1, 2])
    value, mean = _dense_marginal(model)
    assert out.log_determinant.method == "dense"
    assert abs(out.value + jacobian - value) <= 1e-6 * abs(value)
    np.testing.assert_allclose(out.mean, mean, atol=1e-8)


def test_the_joint_marginal_holds_in_float32():
    model = _vector_model(_vector_data())
    out, jacobian = model._marginal([1, 2])
    value, _ = _dense_marginal(_float64(_vector_model(_vector_data())))
    assert abs(out.value + jacobian - value) <= 0.05


def _dense_prediction(model, mean, xs):
    """The posterior mean of every output at ``xs``, location-major, and
    its covariance where locations coincide (the prior's variance there
    the kernel's own, which the realizations carry)."""
    link = model._link()
    at = link.at([Interpolation(m.grid, m.to_frame(xs), tf.float64)
                  for m in model.members])
    x = np.asarray(model.data.coordinates, dtype=float)[model._rows]
    k_cross, k_new = 0.0, 0.0
    same = at.location[:, None] == at.location[None, :]
    for l, member in enumerate(model.members):
        prior = member.prior(tf.float64)
        k = prior.matvec(tf.eye(prior.size, dtype=tf.float64)).numpy()
        train = Interpolation(member.grid, member.to_frame(x),
                              tf.float64).to_dense().numpy()[link.location]
        new = Interpolation(member.grid, member.to_frame(xs),
                            tf.float64).to_dense().numpy()[at.location]
        c, c_new = link.mixing[l, link.output], link.mixing[l, at.output]
        k_cross = k_cross + c[:, None] * c_new[None, :] * (train @ k @ new.T)
        k_new = k_new + c_new[:, None] * c_new[None, :] * same \
            * prior.amplitude ** 2
    cross, residual = _dense(model)
    covariance = cross + np.diag(model._noise() + residual)
    y, _ = model._measurements()
    r = y - mean[model._site_output]
    expected = mean[at.output] + k_cross.T @ np.linalg.solve(covariance, r)
    return expected, k_new - k_cross.T @ np.linalg.solve(covariance, k_cross)


def test_the_joint_prediction_is_the_dense_conditioning():
    model = _float64(_vector_model(_vector_data()))
    out, _ = model._marginal([1, 2])
    model._set_means(out.mean)
    xs = _locations(15, 9)
    mean, variance, _, _ = model._predict_rows(model._prediction_state(0), xs)
    expected_mean, expected_covariance = _dense_prediction(model, out.mean,
                                                           xs)
    np.testing.assert_allclose(np.ravel(mean), expected_mean, atol=1e-8)
    np.testing.assert_allclose(np.ravel(variance),
                               np.diag(expected_covariance), atol=1e-8)


def test_missing_outputs_read_only_what_was_measured():
    x = _locations(70, 2)
    y = _fields(x) + 0.1 * np.random.default_rng(3).standard_normal((70, 3))
    data = geoml.data.PointData.from_array(x)
    measured = np.random.default_rng(4).random((70, 3)) < 0.7
    for c, name in enumerate("ABC"):
        data.add_continuous_variable(name, np.where(measured[:, c], y[:, c],
                                                    np.nan))
    geoml.set_seed(3)
    leaf, members = _leaf()
    likelihoods = {name: geoml.likelihood.Gaussian(geoml.warping.Identity(1))
                   for name in "ABC"}
    model = gridded.GriddedVGP(data, likelihoods, leaf,
                               options=geoml.models._ModelOptions(
                                   verbose=False))
    for member, ranges in zip(members, RANGES):
        member.parameters["ranges"].set_value(ranges)
    leaf.parameters["weights"].set_value(WEIGHTS)
    model = _float64(model)
    kept = measured[np.any(measured, axis=1)]
    assert len(model._site_location) == kept.sum()
    np.testing.assert_array_equal(
        model._site_output, np.nonzero(kept)[1])
    out, jacobian = model._marginal([1, 2])
    value, mean = _dense_marginal(model)
    assert abs(out.value + jacobian - value) <= 1e-6 * abs(value)
    # every output's mean is its own parameter
    assert {"mean_A", "mean_B", "mean_C"} <= set(model.parameters)


def test_an_identity_mixing_of_independent_nodes_is_independent_models():
    x = _locations(80, 6)
    y = _fields(x)[:, :2] + 0.2 * np.random.default_rng(7).standard_normal(
        (80, 2))
    data = geoml.data.PointData.from_array(x)
    data.add_continuous_variable("A", y[:, 0])
    data.add_continuous_variable("B", y[:, 1])
    geoml.set_seed(3)
    leaf, members = _leaf(size=2)
    joint = gridded.GriddedVGP(
        data, {v: geoml.likelihood.Gaussian(geoml.warping.Identity(1))
               for v in "AB"}, leaf,
        options=geoml.models._ModelOptions(verbose=False))
    for member, ranges in zip(members, RANGES):
        member.parameters["ranges"].set_value(ranges)
    assert np.array_equal(leaf.mixing, np.eye(2))
    total, singles = 0.0, []
    for v, ranges in zip("AB", RANGES):
        node = gridded.GP(spacing=[0.4, 0.4],
                          kernel=geoml.kernels.Matern32())
        single = gridded.GriddedVGP(
            data, {v: geoml.likelihood.Gaussian(geoml.warping.Identity(1))},
            node, options=geoml.models._ModelOptions(verbose=False))
        node.parameters["ranges"].set_value(ranges)
        node.parameters["amplitude"].set_value(1.0)
        value, _ = single.log_likelihood()
        total += value
        singles.append(single)
    value, _ = joint.log_likelihood()
    assert abs(value - total) <= 1e-3 * abs(total)
    out, _ = joint._marginal([1, 2])
    joint._set_means(out.mean)
    target = geoml.data.PointData.from_array(_locations(20, 8))
    joint.predict(target, n_sim=2)
    for v, single in zip("AB", singles):
        other = geoml.data.PointData.from_array(_locations(20, 8))
        out, _ = single._marginal([1, 2])
        single._set_means(out.mean)
        single.predict(other, n_sim=2)
        np.testing.assert_allclose(
            np.asarray(target.variables[v].latent_mean.values, float),
            np.asarray(other.variables[v].latent_mean.values, float),
            atol=1e-3)


def test_the_iterative_route_agrees_with_the_dense_one(monkeypatch):
    model = _vector_model(_vector_data(n=300), spacing=0.5)
    out, _ = model._marginal([1, 2])
    model._set_means(out.mean)
    xs = _locations(30, 9)
    dense_mean, dense_var, _, _ = model._predict_rows(
        model._prediction_state(0), xs)
    monkeypatch.setattr(gp, "DENSE_MAX", 100)
    iterative, _ = model._marginal([1, 2])
    assert iterative.log_determinant.method == "slq"
    error = iterative.log_determinant.standard_error
    assert abs(iterative.value - out.value) <= max(4 * error, 0.5)
    mean, var, _, _ = model._predict_rows(model._prediction_state(0), xs)
    np.testing.assert_allclose(np.asarray(mean), np.asarray(dense_mean),
                               atol=2e-3)
    assert np.all(np.abs(np.asarray(var) - np.asarray(dense_var))
                  <= 0.02 + 0.3 * np.asarray(dense_var))


def test_the_e_step_under_a_students_t_is_dense_cvi():
    likelihood = geoml.likelihood.StudentT(geoml.warping.Identity(3))
    likelihood.parameters["scale"].set_value(np.full([1, 3, 1], 0.2))
    likelihood.parameters["df"].set_value(np.array([4.0, 6.0, 9.0])
                                          .reshape(1, 3, 1))
    model = _float64(_vector_model(_vector_data(n=40), likelihood))
    record = model.e_step(sweeps=60, tolerance=1e-8)
    assert record["update"] == "cvi"
    link = model._link()
    residual, _ = link.residual()
    beta, ytilde = model._sites(link, residual)
    mean, variance = model._data_marginals(gp.SitePosterior(link, beta),
                                           ytilde, residual)
    # dense CVI on the same sites' prior, each column with its own
    # parameters
    cross, tau2 = _dense(model)
    y, _ = model._measurements()
    n = len(y)
    location, precision = np.zeros(n), np.full(n, 1e-2)
    for sweep in range(300):
        gain = np.linalg.solve(cross + np.diag(1.0 / precision), cross).T
        m = gain @ (location / precision)
        v = np.diag(cross - gain @ cross)
        a, b = np.zeros(n), np.zeros(n)
        for o in range(3):
            s = model._site_output == o
            _, a_o, b_o = ex.site_derivatives(
                likelihood, tf.constant(y[s]), tf.constant(m[s]),
                tf.constant(v[s]), tf.constant(tau2[s]), column=o)
            a[s], b[s] = a_o.numpy(), b_o.numpy()
        step = 0.5 * min(1.0, (sweep + 1) / 6)
        location = (1 - step) * location + step * (a - 2 * b * m)
        precision = np.maximum((1 - step) * precision - 2 * step * b, 1e-8)
    np.testing.assert_allclose(mean, m, atol=1e-4)
    np.testing.assert_allclose(variance, v, atol=1e-4)


def test_the_realizations_carry_the_outputs_covariance():
    model = _float64(_vector_model(_vector_data(n=30)))
    # ranges the grid resolves, the realizations' prior being the kernel's
    # own and the dense reference the interpolated one
    for member, ranges in zip(model.members, [[6.0, 5.0], [5.0, 7.0]]):
        member.parameters["ranges"].set_value(ranges)
    out, _ = model._marginal([1, 2])
    model._set_means(out.mean)
    xs = np.array([[5.0, 5.0]])
    _, expected = _dense_prediction(model, out.mean, xs)
    state = model._prediction_state(3000)
    realizations = np.asarray(model._predict_rows(state, xs)[2], float)[0]
    # between the outputs at one place: the posterior keeps part of the
    # mixing's coupling, and the ensemble has to carry it
    np.testing.assert_allclose(np.cov(realizations), expected, atol=0.06)


def test_a_whitened_vector_variable_trains_predicts_and_reopens(tmp_path):
    x = _locations(80, 12)
    y = np.exp(0.3 * _fields(x) + 0.05 * np.random.default_rng(13)
               .standard_normal((80, 3)))
    data = geoml.data.PointData.from_array(x)
    data.add_vector_variable("M", ["a", "b", "c"], y)
    warping = geoml.warping.ChainedWarping(
        geoml.warping.Log(3), geoml.warping.PCA(3), geoml.warping.ZScore(3))
    likelihood = geoml.likelihood.Gaussian(warping)
    assert not warping.elementwise
    geoml.set_seed(3)
    leaf, _ = _leaf(n_members=3, spacing=0.5)
    model = gridded.GriddedVGP(data, {"M": likelihood}, leaf,
                               options=geoml.models._ModelOptions(
                                   verbose=False))
    start, _ = model.log_likelihood()
    model.train(evaluations=15)
    trained, _ = model.log_likelihood()
    assert trained >= start
    target = geoml.data.PointData.from_array(_locations(25, 14))
    model.predict(target, n_sim=4)
    predicted = target.variables["M"].get_predictions()
    assert np.all(np.isfinite(predicted)) and np.all(predicted > 0)
    model.save(tmp_path / "whitened")
    reopened = geoml.models.VGPNetwork.open(tmp_path / "whitened")
    assert type(reopened) is gridded.GriddedVGP
    assert type(reopened.leaf) is gridded.Linear
    again = geoml.data.PointData.from_array(_locations(25, 14))
    reopened.predict(again, n_sim=4)
    np.testing.assert_allclose(again.variables["M"].get_predictions(),
                               predicted, rtol=1e-5)


def test_the_members_amplitudes_are_fixed_at_one():
    model = _vector_model(_vector_data())
    for member in model.members:
        assert member.parameters["amplitude"].fixed
        assert float(member.parameters["amplitude"].get_value()) == 1.0
    assert "Linear.weights" in model._names()


def test_a_leaf_must_fit_its_likelihoods():
    data = _vector_data()
    leaf, _ = _leaf(size=2)
    with pytest.raises(ValueError):
        gridded.GriddedVGP(data, {"M": geoml.likelihood.Gaussian(
            geoml.warping.Identity(3))}, leaf)
    with pytest.raises(TypeError):
        gridded.Linear("not a node", size=3)
    with pytest.raises(TypeError):
        gridded.Concatenate(leaf)
