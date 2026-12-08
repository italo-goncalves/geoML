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
"""A GP node whose structures are tapered by other nodes."""
import numpy as np
import pytest
import tensorflow as tf

import geoml
from geoml.latent import network as _net

STRUCTURES, OUTPUTS, M = 3, 2, 14


def _data(seed=2, n=50):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 100, [n, 2])
    data = geoml.data.PointData.from_array(x, ["X", "Y"])
    data.add_continuous_variable("v", np.sin(x[:, 0] / 20))
    return data, rng


def _inform(gp, root, rng, delta=0.3):
    """A GP node's posterior moved by hand, as if it had trained."""
    for i in range(root.n_experts):
        gp.parameters["alpha_white_%d" % i].set_value(
            rng.normal(size=[gp.size, root.n_ip[i], 1]))
        gp.parameters["delta_%d" % i].set_value(
            rng.uniform(delta / 2, delta * 2, [gp.size, root.n_ip[i]]))


def _build(outputs=OUTPUTS, structures=STRUCTURES, seed=2, taper_experts=1,
           kernel=None, under=None):
    """A `TaperedGP` with its tapers on a coarser root of their own, under a
    leaf the model reads, its state moved off the start."""
    geoml.set_seed(seed)
    data, rng = _data(seed)
    root = geoml.latent.BasicInput(
        geoml.data.inducing.from_kmeans(data, M, seed=0),
        geoml.transform.Isotropic(40))
    points = geoml.data.inducing.from_kmeans(data, 10, seed=1)
    if taper_experts > 1:
        points = geoml.data.inducing.experts(points, taper_experts, seed=0)
    other = geoml.latent.BasicInput(points, geoml.transform.Isotropic(30))
    tapers = [geoml.latent.BasicGP(other, size=structures)
              for _ in range(outputs)]
    node = geoml.latent.TaperedGP(
        root if under is None else under(root), tapers, kernel=kernel)
    leaf = geoml.latent.Linear(node, 1) if outputs > 1 else node
    model = geoml.models.VGPNetwork(
        data, "v", geoml.likelihood.Gaussian(), leaf,
        options=geoml.models.GPOptions(verbose=False, propagation="joint",
                                       expert_propagation="independent"))
    for taper in tapers:
        _inform(taper, other, rng)
    _inform(node, root, rng, delta=0.1)
    node.parameters["offset"].set_value(rng.uniform(0.2, 2.0, structures))
    return model, node, tapers


def _at_inducing(model, node):
    """What the node's own factors say, `[size, m, m]` for each."""
    with model._propagation():
        model._refresh(model.options.jitter)
        return np.asarray(node.cov[0]), np.asarray(node.cov_smooth_inv[0]), \
            np.asarray(node.alpha[0])


def test_its_size_is_the_tapers_and_its_structures_their_columns():
    _, node, tapers = _build(outputs=3, structures=2)
    assert node.size == 3
    assert node.n_structures == 2
    assert "ranges_1" in node.parameters and "ranges_2" not in node.parameters
    assert np.asarray(node.parameters["offset"].get_value()).shape == (2,)
    assert node._GAUSSIAN and node.gaussian
    assert all(t in node.get_unique_parents() for t in tapers)


def test_every_output_has_its_own_covariance():
    model, node, _ = _build()
    cov, _, _ = _at_inducing(model, node)
    assert cov.shape == (OUTPUTS, M, M)
    assert np.abs(cov[0] - cov[1]).max() > 1e-3


def test_the_covariance_is_positive_definite_and_keeps_the_variance():
    model, node, _ = _build()
    cov, _, _ = _at_inducing(model, node)
    for c in cov:
        assert np.allclose(c, c.T, atol=1e-10)
        assert np.linalg.eigvalsh(c).min() > 0.0
        assert np.allclose(np.diag(c), 1.0 + model.options.jitter, atol=1e-10)


def _generative_draws(model, node, x, m, draws, rng):
    """Draws of output `m` of `sum_j a_j (sqrt(offset_j) xi_j + w_j) / d_j
    f_j`, the report's model, at the coordinates `x`, written from the taper's
    moments and the kernel alone."""
    taper = node.tapers[m]
    with model._propagation():
        model._refresh(model.options.jitter)
        x_t = tf.constant(x)
        mean = np.asarray(taper.propagate(x_t)[0])
        c = np.asarray(taper._pair_covariance(x_t, x_t))
        h = node.parent.propagate(x_t)[0]
        offsets = np.asarray(node.parameters["offset"].get_value())
        shares = np.asarray(node.parameters["weights"].get_value())
        k = [np.asarray(node.kernel.kernelize(_net._plain_distance(
            h, h, node.parameters["ranges_%d" % j].get_value())))
            for j in range(node.n_structures)]
    z = np.zeros([draws, len(x)])
    for j in range(node.n_structures):
        scale = np.sqrt(offsets[j] + mean[:, j] ** 2 + np.diag(c[:, :, j]))
        root_w = np.linalg.cholesky(c[:, :, j] + 1e-8 * np.eye(len(x)))
        root_f = np.linalg.cholesky(k[j] + 1e-8 * np.eye(len(x)))
        xi = rng.normal(size=[draws, 1])
        w = mean[:, j] + rng.normal(size=[draws, len(x)]) @ root_w.T
        f = rng.normal(size=[draws, len(x)]) @ root_f.T
        z += np.sqrt(shares[j]) * (np.sqrt(offsets[j]) * xi + w) / scale * f
    return z


@pytest.mark.parametrize("taper_experts", [1, 3])
def test_it_is_the_covariance_of_the_generative_model(taper_experts):
    """The report's Proposition 7, for one output at a time, against draws of
    the product it matches."""
    model, node, _ = _build(taper_experts=taper_experts)
    rng = np.random.default_rng(11)
    x = rng.uniform(0, 100, [5, 2])
    z_points = np.asarray(node.root.base_inducing_points[0])[:5]
    points = np.concatenate([x, z_points])
    with model._propagation():
        model._refresh(model.options.jitter)
        node.propagate(tf.constant(x))
        cross = np.asarray(node._sim_state[0][0])[:, :, :5]
        cov = np.asarray(node.cov[0])[:, :5, :5] \
            - model.options.jitter * np.eye(5)
    for m in range(node.size):
        total = np.zeros([10, 10])
        for _ in range(40):
            z = _generative_draws(model, node, points, m, 25_000, rng)
            total += z.T @ z / 25_000
        total /= 40
        assert np.abs(total[:5, 5:] - cross[m]).max() < 0.012
        assert np.abs(total[5:, 5:] - cov[m]).max() < 0.012


def test_a_large_offset_is_a_multi_structure_gp():
    """The report's LMC limit, for one node: the taper one everywhere."""
    model, node, _ = _build(outputs=1)
    offset = node.parameters["offset"]
    offset.set_limits(np.full(3, 1e11), np.full(3, 1e13))
    offset.set_value(np.full(3, 1e12))
    x = tf.constant(np.random.default_rng(5).uniform(0, 100, [20, 2]))

    geoml.set_seed(2)
    data, _ = _data(2)
    root = geoml.latent.BasicInput(
        geoml.data.inducing.from_kmeans(data, M, seed=0),
        geoml.transform.Isotropic(40))
    plain = geoml.latent.MultiStructureGP(root, size=1, n_structures=3)
    other = geoml.models.VGPNetwork(
        data, "v", geoml.likelihood.Gaussian(), plain,
        options=geoml.models.GPOptions(verbose=False, propagation="joint",
                                       expert_propagation="independent"))
    for name in ("alpha_white_0", "delta_0", "weights", "ranges_0",
                 "ranges_1", "ranges_2"):
        plain.parameters[name].set_value(
            np.asarray(node.parameters[name].get_value()))
    with model._propagation():
        model._refresh(model.options.jitter)
        mean, var = node.propagate(x)
        cov = np.asarray(node.cov[0])[0]
    with other._propagation():
        other._refresh(other.options.jitter)
        mean_p, var_p = plain.propagate(x)
        cov_p = np.asarray(plain.cov[0])
    assert np.allclose(cov, cov_p, atol=1e-9)
    assert np.allclose(np.asarray(mean), np.asarray(mean_p), atol=1e-7)
    assert np.allclose(np.asarray(var), np.asarray(var_p), atol=1e-7)


def test_the_moments_are_a_gaussian_process_s():
    """Mean `k alpha + b`, variance `1 - k (K + D)^-1 kᵀ`, written out, with
    the cross-covariance the taper's at the data."""
    model, node, _ = _build()
    x = tf.constant(np.random.default_rng(5).uniform(0, 100, [9, 2]))
    with model._propagation():
        model._refresh(model.options.jitter)
        mean, var = node.propagate(x)
        cross = np.asarray(node._sim_state[0][0])
        alpha = np.asarray(node.alpha[0])
        inv = np.asarray(node.cov_smooth_inv[0])
    for m in range(node.size):
        assert np.allclose(np.asarray(mean)[:, m],
                           (cross[m] @ alpha[m])[:, 0], atol=1e-10)
        expected = 1.0 - np.sum((cross[m] @ inv[m]) * cross[m], axis=1)
        assert np.allclose(np.asarray(var)[:, m], expected, atol=1e-10)
        assert np.all(np.asarray(var)[:, m] >= 0.0)


def test_a_location_s_moments_do_not_depend_on_its_batch():
    model, node, _ = _build()
    x = np.random.default_rng(5).uniform(0, 100, [12, 2])
    with model._propagation():
        model._refresh(model.options.jitter)
        whole = [np.asarray(t) for t in node.propagate(tf.constant(x))[:2]]
        first = [np.asarray(t)
                 for t in node.propagate(tf.constant(x[:5]))[:2]]
        second = [np.asarray(t)
                  for t in node.propagate(tf.constant(x[5:]))[:2]]
    for w, a, b in zip(whole, first, second):
        assert np.allclose(w, np.concatenate([a, b]), atol=1e-10)


def test_the_tapers_sweep_is_the_sweep_s():
    """A taper shared with another reader keeps the data's state, not the
    inducing points', inside a pass, where a repeated call stamps nothing."""
    model, node, tapers = _build()
    x = tf.constant(np.random.default_rng(5).uniform(0, 100, [9, 2]))
    with model._propagation():
        model._refresh(model.options.jitter)
        with _net.once_per_pass():
            node.propagate(x)
            assert tapers[0]._sim_state[0][0].shape[0] == 9
            assert tapers[0]._moment_state[0] is x


def test_nodes_stack_on_it():
    """Inducing points pass through, with their covariances: the mean, the
    variance and the covariance are the node's own at those points."""
    geoml.set_seed(2)
    data, rng = _data()
    root = geoml.latent.BasicInput(
        geoml.data.inducing.from_kmeans(data, M, seed=0),
        geoml.transform.Isotropic(40))
    tapers = [geoml.latent.BasicGP(root, size=2) for _ in range(2)]
    node = geoml.latent.TaperedGP(root, tapers)
    leaf = geoml.latent.BasicGP(node, size=1)
    model = geoml.models.VGPNetwork(
        data, "v", geoml.likelihood.Gaussian(), leaf,
        options=geoml.models.GPOptions(verbose=False, propagation="joint",
                                       expert_propagation="independent"))
    _inform(node, root, rng, delta=0.1)
    for taper in tapers:
        _inform(taper, root, rng)
    with model._propagation():
        model._refresh(model.options.jitter)
        points = np.asarray(node.inducing_points[0])
        variance = np.asarray(node.inducing_points_variance[0])
        covariance = np.asarray(node.inducing_points_covariance[0])
        base = root.base_inducing_points[0]
        mean, var = node.propagate(base)[:2]
    assert points.shape == (M, 2)
    assert np.allclose(np.asarray(mean), points, atol=1e-8)
    assert np.allclose(np.asarray(var), variance, atol=1e-7)
    assert np.allclose(np.diagonal(covariance, axis1=0, axis2=1).T, variance,
                       atol=1e-12)
    model.train_full(max_iter=3)
    assert np.isfinite(model.training_log).all()


def test_training_reaches_every_part_of_it():
    model, node, tapers = _build()
    x = tf.constant(model.data.coordinates, tf.float64)
    y = tf.constant(model.y, tf.float64)
    hv = tf.constant(model.has_value, tf.float64)
    inputs = [model.data.variables[v].training_input()
              for v in model.variables]
    variables = model.get_unfixed_variables()
    with model._propagation():
        with tf.GradientTape() as tape:
            bound = model._training_elbo(x, y, hv, inputs)
        gradients = tape.gradient(bound, variables)
    assert np.isfinite(float(bound))
    by_variable = {id(v): g for v, g in zip(variables, gradients)}
    for parameter in (node.parameters["offset"], node.parameters["weights"],
                      node.parameters["ranges_0"], node.parameters["delta_0"],
                      node.parameters["alpha_white_0"],
                      tapers[0].parameters["alpha_white_0"],
                      tapers[1].parameters["delta_0"],
                      tapers[0].parameters["ranges"]):
        g = by_variable[id(parameter.variable)]
        assert g is not None and np.any(np.asarray(g) != 0.0)


@pytest.mark.parametrize("taper_experts", [1, 3])
def test_it_trains_and_the_bound_rises(taper_experts):
    model, node, _ = _build(taper_experts=taper_experts)
    model.train_full(max_iter=60)
    log = np.asarray(model.training_log)
    assert np.isfinite(log).all()
    assert log[-5:].mean() > log[:5].mean()
    assert np.abs(model.training_log[-1]) < 1e6
    # the sweep's training reads no draw: nothing here is a Monte Carlo bound
    assert node.gaussian


def test_a_save_replays_it(tmp_path):
    model, node, tapers = _build()
    model.train_full(max_iter=5)
    x = tf.constant(np.random.default_rng(5).uniform(0, 100, [9, 2]))
    with model._propagation():
        model._refresh(model.options.jitter)
        mean, var = node.propagate(x)[:2]
        mean, var = np.asarray(mean), np.asarray(var)
    path = str(tmp_path / "model.zarr")
    model.save(path)
    back = geoml.models.VGPNetwork.open(path)
    copy = back.leaves[0].parent
    assert isinstance(copy, geoml.latent.TaperedGP)
    assert len(copy.tapers) == len(tapers)
    with back._propagation():
        back._refresh(back.options.jitter)
        mean_b, var_b = copy.propagate(x)[:2]
    assert np.allclose(np.asarray(mean_b), mean, atol=1e-10)
    assert np.allclose(np.asarray(var_b), var, atol=1e-10)


def test_the_diagram_draws_its_tapers():
    model, node, tapers = _build()
    dot = model.to_dot()
    assert all(t.name in dot for t in tapers)
    assert "TaperedGP" in dot or "Tapered" in dot


def _two_trees():
    """A hidden GP on one root, tapers on another, each numbered alone."""
    geoml.set_seed(2)
    data, _ = _data()
    root = geoml.latent.BasicInput(
        geoml.data.inducing.from_kmeans(data, M, seed=0),
        geoml.transform.Isotropic(40))
    other = geoml.latent.BasicInput(
        geoml.data.inducing.from_kmeans(data, M, seed=0),
        geoml.transform.Isotropic(30))
    return root, other


def test_trees_built_apart_are_told_apart_when_they_join():
    """A name seeds a node's draws: the hidden GP and a taper both numbered
    `BasicGP_1` of one size would draw the same normals."""
    root, other = _two_trees()
    hidden = geoml.latent.BasicGP(root, size=2)
    taper = geoml.latent.BasicGP(other, size=2)
    assert hidden.name == taper.name
    node = geoml.latent.TaperedGP(root, [taper])
    nodes = [node] + node.get_unique_parents()
    assert len({n.name for n in nodes}) == len(nodes)
    # the tree the node's own parent is in keeps its names
    assert root.name == "BasicInput_1"
    assert other.name == "BasicInput_2"


def test_a_name_given_by_hand_is_kept():
    root, other = _two_trees()
    taper = geoml.latent.BasicGP(other, size=2, name="grade domain")
    geoml.latent.BasicGP(root, size=2, name="BasicGP_1")
    node = geoml.latent.TaperedGP(root, [taper])
    assert taper.name == "grade domain"
    assert root.children[0].name == "BasicGP_1"
    assert node.get_unique_parents()


def test_two_gp_nodes_named_alike_by_hand_are_refused():
    root, other = _two_trees()
    hidden = geoml.latent.BasicGP(root, size=2, name="same")
    taper = geoml.latent.BasicGP(other, size=2, name="same")
    with pytest.raises(ValueError, match="named same"):
        geoml.latent.TaperedGP(hidden, [taper])


def test_a_save_replays_the_settled_names(tmp_path):
    model, node, tapers = _build()
    names = [n.name for n in [node] + node.get_unique_parents()]
    path = str(tmp_path / "model.zarr")
    model.save(path)
    back = geoml.models.VGPNetwork.open(path)
    copy = back.leaves[0].parent
    assert [n.name for n in [copy] + copy.get_unique_parents()] == names


def test_a_cross_validation_refit_resets_the_tapers_with_the_rest():
    model, node, tapers = _build()
    geoml.models._fresh_variational_state(model)
    for gp in [node] + tapers:
        assert np.allclose(np.asarray(gp.parameters["delta_0"].get_value()),
                           1.0)
        assert not gp.parameters["alpha_white_0"].fixed
    assert node.parameters["offset"].fixed


def _root_and_gp():
    geoml.set_seed(2)
    data, _ = _data()
    root = geoml.latent.BasicInput(
        geoml.data.inducing.from_kmeans(data, M, seed=0),
        geoml.transform.Isotropic(40))
    return data, root


def _model(data, leaf, **options):
    options = dict(dict(verbose=False, propagation="joint",
                        expert_propagation="independent"), **options)
    return geoml.models.VGPNetwork(
        data, "v", geoml.likelihood.Gaussian(), leaf,
        options=geoml.models.GPOptions(**options))


def test_it_refuses_tapers_of_two_sizes():
    _, root = _root_and_gp()
    with pytest.raises(_net.SizeIncompatibilityError, match="one size"):
        geoml.latent.TaperedGP(root, [geoml.latent.BasicGP(root, size=2),
                                      geoml.latent.BasicGP(root, size=3)])


def test_it_refuses_no_tapers():
    _, root = _root_and_gp()
    with pytest.raises(ValueError, match="at least one"):
        geoml.latent.TaperedGP(root, [])


def test_it_refuses_a_single_structure():
    _, root = _root_and_gp()
    with pytest.raises(ValueError, match="at least 2"):
        geoml.latent.TaperedGP(root, [geoml.latent.BasicGP(root, size=1)])


@pytest.mark.parametrize("kernel", [geoml.kernels.Spherical,
                                    geoml.kernels.Cubic])
def test_it_refuses_a_kernel_with_no_random_features(kernel):
    _, root = _root_and_gp()
    with pytest.raises(ValueError, match="random features"):
        geoml.latent.TaperedGP(root, [geoml.latent.BasicGP(root, size=2)],
                               kernel=kernel())


@pytest.mark.parametrize("make,says", [
    (lambda r: geoml.latent.Multiply(geoml.latent.BasicGP(r, size=2),
                                     geoml.latent.BasicGP(r, size=2)),
     "no covariance between locations"),
    (lambda r: geoml.latent.MultiStructureGP(r, size=2),
     "leaves part of its variance"),
    (lambda r: geoml.latent.AdditiveGP(r, size=2),
     "leaves part of its variance"),
    (lambda r: geoml.latent.BasicGP(r, size=2, kernel=geoml.kernels.Cubic()),
     "leaves part of its variance"),
    (lambda r: geoml.latent.Linear(
        geoml.latent.BasicGP(r, size=2, kernel=geoml.kernels.Spherical()), 2),
     "leaves part of its variance"),
], ids=["Multiply", "MultiStructureGP", "AdditiveGP", "Cubic",
        "Spherical under a Linear"])
def test_it_refuses_a_taper_it_cannot_read(make, says):
    _, root = _root_and_gp()
    with pytest.raises(ValueError, match=says):
        geoml.latent.TaperedGP(root, [make(root)])


def test_it_refuses_another_tapered_node_as_a_taper():
    _, root = _root_and_gp()
    inner = geoml.latent.TaperedGP(
        root, [geoml.latent.BasicGP(root, size=2) for _ in range(2)])
    with pytest.raises(ValueError, match="is a TaperedGP"):
        geoml.latent.TaperedGP(root, [inner])


def test_it_refuses_an_uncertain_input_for_now():
    data, root = _root_and_gp()
    hidden = geoml.latent.BasicGP(root, size=2)
    node = geoml.latent.TaperedGP(hidden,
                                  [geoml.latent.BasicGP(root, size=2)])
    with pytest.raises(ValueError, match="uncertain input"):
        _model(data, node)


def test_a_certain_linear_under_it_is_no_uncertain_input():
    data, root = _root_and_gp()
    node = geoml.latent.TaperedGP(geoml.latent.Linear(root, 4),
                                  [geoml.latent.BasicGP(root, size=2)])
    model = _model(data, node)
    model.train_full(max_iter=2)
    assert np.isfinite(model.training_log).all()


def test_it_refuses_experts_for_now():
    geoml.set_seed(2)
    data, _ = _data()
    points = geoml.data.inducing.experts(
        geoml.data.inducing.from_kmeans(data, M, seed=0), 2, seed=0)
    root = geoml.latent.BasicInput(points, geoml.transform.Isotropic(40))
    node = geoml.latent.TaperedGP(root, [geoml.latent.BasicGP(root, size=2)])
    with pytest.raises(ValueError, match="one expert"):
        _model(data, node)


def test_it_refuses_marginal_propagation():
    data, root = _root_and_gp()
    node = geoml.latent.TaperedGP(root, [geoml.latent.BasicGP(root, size=2)])
    with pytest.raises(ValueError, match="propagation='joint'"):
        _model(data, node, propagation="marginal",
               expert_propagation="consensus")


def test_it_refuses_to_be_walked():
    data, root = _root_and_gp()
    field = geoml.latent.TaperedGP(
        root, [geoml.latent.BasicGP(root, size=2) for _ in range(2)])
    walk = geoml.latent.GPWalk(field)
    with pytest.raises(ValueError, match="slope"):
        _model(data, geoml.latent.BasicGP(walk, size=1))


def _ensemble(model, node, x, n_sim=8192, seed=(1, 0)):
    with model._propagation():
        model._refresh(model.options.jitter)
        mean, var, sims, _ = node.predict(x, n_sim=n_sim, seed=list(seed))
    return np.asarray(mean)[:, :, 0], np.asarray(var), np.asarray(sims)


def test_the_ensemble_has_the_node_s_two_moments():
    """Matheron's rule on the product: the realizations' mean and variance
    are the Gaussian process's, with nothing rescaled."""
    model, node, _ = _build()
    x = tf.constant(np.random.default_rng(5).uniform(0, 100, [12, 2]))
    mean, var, sims = _ensemble(model, node, x)
    assert sims.shape == (OUTPUTS, 12, 8192)
    assert np.all(np.abs(sims.mean(-1) - mean) < 5.0 * np.sqrt(var / 8192))
    ratio = sims.var(-1) / var
    assert np.abs(ratio - 1.0).max() < 0.15
    assert np.abs(np.median(ratio) - 1.0) < 0.05


def test_the_ensemble_keeps_its_moments_through_a_linear_under_it():
    """The form that follows a fold: wider than the coordinates, free weights."""
    model, node, _ = _build(
        under=lambda r: geoml.latent.Linear(r, 4, unit_norm=False))
    x = tf.constant(np.random.default_rng(5).uniform(0, 100, [12, 2]))
    mean, var, sims = _ensemble(model, node, x)
    assert np.all(np.abs(sims.mean(-1) - mean) < 5.0 * np.sqrt(var / 8192))
    ratio = sims.var(-1) / var
    assert np.abs(ratio - 1.0).max() < 0.15
    assert np.abs(np.median(ratio) - 1.0) < 0.05


def test_the_ensemble_has_the_node_s_covariance_between_locations():
    """`k12 T - k1 (K + D)^-1 k2`, written from the node's own parts, at
    nearby pairs where there is a covariance to get right."""
    model, node, _ = _build()
    rng = np.random.default_rng(5)
    x1 = rng.uniform(0, 100, [8, 2])
    x2 = x1 + rng.normal(0, 6, [8, 2])
    points = tf.constant(np.concatenate([x1, x2]))
    x1, x2 = tf.constant(x1), tf.constant(x2)
    with model._propagation():
        model._refresh(model.options.jitter)
        expected = []
        node.propagate(x1)
        k1 = node._sim_state[0][0]
        node.propagate(x2)
        k2 = node._sim_state[0][0]
        h1, h2 = node.parent.propagate(x1)[0], node.parent.propagate(x2)[0]
        structures = node._structures(h1, h2)
        for m, taper in enumerate(node.tapers):
            mean1, mean2 = taper.propagate(x1)[0], taper.propagate(x2)[0]
            scale1 = node._taper_scale(taper, mean1, x1)
            scale2 = node._taper_scale(taper, mean2, x2)
            factor = node._taper_factor(taper, mean1, scale1, x1, x2, mean2,
                                        scale2)
            between = tf.reduce_sum(structures * factor, -1)
            expected.append(between - k1[m] @ node.cov_smooth_inv[0][m]
                            @ tf.transpose(k2[m]))
        sims = np.asarray(node.predict(points, n_sim=8192, seed=[1, 0])[2])
    for m in range(node.size):
        drawn = np.cov(sims[m])[:8, 8:]
        assert np.sqrt(np.mean((drawn - np.asarray(expected[m])) ** 2)) < 0.03


def test_the_outputs_are_independent():
    """Each output draws features and intercepts of its own, and the node has
    no covariance between its outputs."""
    model, node, _ = _build()
    x = tf.constant(np.random.default_rng(5).uniform(0, 100, [12, 2]))
    _, _, sims = _ensemble(model, node, x, n_sim=4096)
    r = [np.corrcoef(sims[0, i], sims[1, i])[0, 1] for i in range(12)]
    assert np.abs(r).max() < 0.1


def test_a_realization_does_not_depend_on_its_batch():
    """GeoScape's Runs rest on this: no draw is keyed by a row."""
    model, node, _ = _build()
    x = np.random.default_rng(5).uniform(0, 100, [12, 2])
    with model._propagation():
        model._refresh(model.options.jitter)
        whole = np.asarray(node.predict(tf.constant(x), n_sim=4,
                                        seed=[1, 0])[2])
        first = np.asarray(node.predict(tf.constant(x[:5]), n_sim=4,
                                        seed=[1, 0])[2])
        second = np.asarray(node.predict(tf.constant(x[5:]), n_sim=4,
                                         seed=[1, 0])[2])
    assert np.allclose(whole, np.concatenate([first, second], axis=1),
                       atol=1e-9)


def test_the_smooth_pass_leaves_out_the_residual_alone():
    """A prediction integrates the residual beside the smooth realizations:
    the two add up to the whole, whichever is asked first."""
    model, node, _ = _build()
    x = tf.constant(np.random.default_rng(5).uniform(0, 100, [12, 2]))
    with model._propagation():
        model._refresh(model.options.jitter)
        with _net.smooth_draws():
            node.propagate(x)
            smooth = np.asarray(node.simulate(8192, [1, 0]))
            own = np.asarray(node._own_noise)
        var = np.asarray(node.propagate(x)[1]).T
        full = np.asarray(node.simulate(8192, [1, 0]))
    assert np.abs(smooth.var(-1) / np.maximum(var - own, 1e-8) - 1.0).max() \
        < 0.15
    assert np.abs(full.var(-1) / var - 1.0).max() < 0.15


def test_the_tapers_draw_whole_in_the_smooth_pass():
    model, node, _ = _build()
    x = tf.constant(np.random.default_rng(5).uniform(0, 100, [6, 2]))
    with model._propagation():
        model._refresh(model.options.jitter)
        node.propagate(x)
        whole = node._tapers_drawn(4, [1, 0])
        with _net.smooth_draws():
            during = node._tapers_drawn(4, [1, 0])
    assert np.array_equal(np.asarray(whole[0]), np.asarray(during[0]))
    assert np.array_equal(np.asarray(whole[1]), np.asarray(during[1]))


def test_the_draws_are_heavy_tailed_where_the_tapers_know_nothing():
    """The report's Proposition 8b: the moments are a Gaussian process's, the
    realizations a product's. Far from every inducing point a taper is at its
    prior, and a product of two standard normals has excess kurtosis 6, spread
    over the structures."""
    model, node, _ = _build(outputs=1, structures=2)
    node.parameters["offset"].set_value(np.full(2, 1e-3))
    near = tf.constant(np.random.default_rng(5).uniform(40, 60, [3, 2]))
    far = tf.constant(np.array([[900.0, 900.0], [-800.0, 700.0]]))
    x = tf.concat([near, far], 0)
    mean, var, sims = _ensemble(model, node, x, n_sim=16384)
    z = (sims[0] - sims[0].mean(-1, keepdims=True)) \
        / sims[0].std(-1, keepdims=True)
    kurtosis = (z ** 4).mean(-1) - 3.0
    assert kurtosis[3:].min() > 1.0
    # and its variance is still the node's, one away from the data
    assert var.shape == (1, 5)
    assert np.allclose(var[0, 3:], 1.0, atol=1e-6)
    assert np.abs(sims[0, 3:].var(-1) - 1.0).max() < 0.2


def _small_leaf(**options):
    """One output, the node itself the leaf, for a model's own predictions."""
    geoml.set_seed(2)
    data, rng = _data()
    root = geoml.latent.BasicInput(
        geoml.data.inducing.from_kmeans(data, M, seed=0),
        geoml.transform.Isotropic(40))
    other = geoml.latent.BasicInput(
        geoml.data.inducing.from_kmeans(data, 8, seed=1),
        geoml.transform.Isotropic(30))
    node = geoml.latent.TaperedGP(root, [geoml.latent.BasicGP(other, size=2)])
    model = _model(data, node, **options)
    _inform(node, root, rng, delta=0.1)
    _inform(node.tapers[0], other, rng)
    return model, rng


def test_a_model_predicts_with_it_and_a_prediction_finishes_where_it_stopped():
    model, rng = _small_leaf()
    x = rng.uniform(0, 100, [40, 2])
    target = geoml.data.PointData.from_array(x, ["X", "Y"])
    model.predict(target, n_sim=6)
    whole = np.asarray(target.variables["v"].get_simulations())
    assert whole.shape == (40, 6)
    assert np.isfinite(whole).all()
    assert np.isfinite(target.values("v/prediction")).all()

    parts = geoml.data.PointData.from_array(x, ["X", "Y"])
    first = np.arange(40) < 15
    model.predict(parts, n_sim=6, where=first)
    assert parts.unpredicted().sum() == 25
    model.predict(parts, n_sim=6, where=parts.unpredicted())
    assert np.allclose(np.asarray(parts.variables["v"].get_simulations()),
                       whole, atol=1e-9)


def test_a_save_replays_the_realizations(tmp_path):
    model, rng = _small_leaf()
    x = rng.uniform(0, 100, [10, 2])
    target = geoml.data.PointData.from_array(x, ["X", "Y"])
    model.predict(target, n_sim=4)
    path = str(tmp_path / "model.zarr")
    model.save(path)
    back = geoml.models.VGPNetwork.open(path)
    other = geoml.data.PointData.from_array(x, ["X", "Y"])
    back.predict(other, n_sim=4)
    assert np.allclose(np.asarray(other.variables["v"].get_simulations()),
                       np.asarray(target.variables["v"].get_simulations()),
                       atol=1e-9)


def test_the_sobol_rule_draws_it_too():
    model, rng = _small_leaf(qmc_simulations=True)
    target = geoml.data.PointData.from_array(rng.uniform(0, 100, [10, 2]),
                                             ["X", "Y"])
    model.predict(target, n_sim=8)
    assert np.isfinite(
        np.asarray(target.variables["v"].get_simulations())).all()


def test_full_variance_off_keeps_what_the_inducing_points_explain():
    model, node, _ = _build()
    x = tf.constant(np.random.default_rng(5).uniform(0, 100, [12, 2]))
    previous = _net._PATHWISE_REALIZATIONS
    _net._PATHWISE_REALIZATIONS = False
    try:
        with model._propagation():
            model._refresh(model.options.jitter)
            _, var, sims, _ = node.predict(x, n_sim=4096, seed=[1, 0])
            gap = np.asarray(node._realization_gap)
    finally:
        _net._PATHWISE_REALIZATIONS = previous
    sims, var = np.asarray(sims), np.asarray(var)
    assert np.abs(sims.var(-1) / np.maximum(var - gap, 1e-8) - 1.0).max() < 0.2
