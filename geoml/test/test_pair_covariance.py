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
"""The posterior covariance between a node's outputs at two sets of locations."""
import numpy as np
import pytest
import tensorflow as tf

import geoml
from geoml.latent import network as _net


def _informed(gp, root, rng, delta=0.05):
    """A GP node's posterior made informative by hand, as if it had trained."""
    for i in range(root.n_experts):
        gp.parameters["alpha_white_%d" % i].set_value(
            rng.normal(size=[gp.size, root.n_ip[i], 1]))
        gp.parameters["delta_%d" % i].set_value(
            rng.uniform(delta / 2, delta * 2, [gp.size, root.n_ip[i]]))


def _network(build, n_experts=1, seed=2, kernel=None):
    """What `build(root, gp)` makes over an input, with `gp` a function
    making an informed GP node on any parent, as the model's only leaf."""
    geoml.set_seed(seed)
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 100, [60, 2])
    data = geoml.data.PointData.from_array(x, ["X", "Y"])
    data.add_continuous_variable("v", np.sin(x[:, 0] / 20))
    ip = geoml.data.inducing.from_kmeans(data, 30, seed=0)
    if n_experts > 1:
        ip = geoml.data.inducing.experts(ip, n_experts, seed=0)
    root = geoml.latent.BasicInput(ip, geoml.transform.Isotropic(40))
    made = []

    def gp(parent, size=1):
        made.append(geoml.latent.BasicGP(parent, size=size, kernel=kernel))
        return made[-1]

    node = build(root, gp)
    size = node.size
    model = geoml.models.VGPNetwork(
        data, "v", geoml.likelihood.Gaussian(),
        geoml.latent.Linear(node, 1) if size > 1 else node,
        options=geoml.models.GPOptions(verbose=False, propagation="joint",
                                       expert_propagation="independent"))
    for g in made:
        _informed(g, root, rng)
    return model, node


def _points(n, seed):
    return tf.constant(np.random.default_rng(seed).uniform(0, 100, [n, 2]))


def _pair_and_moments(model, node, x1, x2):
    with model._propagation():
        model._refresh(model.options.jitter)
        pair = np.asarray(node._pair_covariance(x1, x2))
        var1 = np.asarray(node.propagate(x1)[1])
    return pair, var1


def _one_gp(root, gp):
    return gp(root, 2)


LINEAR_OPERATIONS = {
    "Linear": lambda root, gp: geoml.latent.Linear(gp(root, 3), 2),
    "SelectInput": lambda root, gp: geoml.latent.SelectInput(gp(root, 3),
                                                             [2, 0]),
    "Concatenate": lambda root, gp: geoml.latent.Concatenate(gp(root, 2),
                                                             gp(root, 1)),
    "Concatenate an input": lambda root, gp: geoml.latent.Concatenate(
        gp(root, 2), root),
    "Add": lambda root, gp: geoml.latent.Add(gp(root, 2), gp(root, 2)),
    "LinearCombination": lambda root, gp: geoml.latent.LinearCombination(
        gp(root, 2), gp(root, 2)),
    "Bias": lambda root, gp: geoml.latent.Bias(gp(root, 2)),
    "Scale": lambda root, gp: geoml.latent.Scale(gp(root, 2)),
}


def _two_layers(root, gp):
    return gp(gp(root, 2), 2)


def _beside_the_coordinates(root, gp):
    return gp(geoml.latent.Concatenate(gp(root, 2), root), 2)


@pytest.mark.parametrize("n_experts", [1, 3])
def test_a_gp_node_s_covariance_is_its_posterior_s(n_experts):
    """Written out from the kernel, expert by expert."""
    model, node = _network(_one_gp, n_experts)
    x1, x2 = _points(7, 1), _points(5, 2)
    with model._propagation():
        model._refresh(model.options.jitter)
        pairs = node._expert_pairs(x1, x2)
        h1 = node.parent.propagate(x1)[0]
        h2 = node.parent.propagate(x2)[0]
        k12 = np.asarray(node.covariance_matrix(h1, h2))
        for e in range(n_experts):
            z = node.parent.inducing_points[e]
            k1 = np.asarray(node.covariance_matrix(h1, z))
            k2 = np.asarray(node.covariance_matrix(h2, z))
            k = np.asarray(node.covariance_matrix(z, z)) \
                + model.options.jitter * np.eye(z.shape[0])
            d = np.asarray(node.parameters["delta_%d" % e].get_value())
            for s in range(node.size):
                reference = k12 - k1 @ np.linalg.solve(
                    k + np.diag(d[s]) + model.options.jitter * np.eye(len(k)),
                    k2.T)
                assert np.allclose(np.asarray(pairs[e])[:, :, s], reference,
                                   atol=1e-10)


def test_a_gp_node_s_covariance_is_what_its_realizations_show():
    """The full variance's draws, against the same pairs of locations."""
    model, node = _network(_one_gp)
    x1, x2 = _points(8, 1), _points(8, 2)
    with model._propagation():
        model._refresh(model.options.jitter)
        pair = np.asarray(node._pair_covariance(x1, x2))
        sims = np.asarray(node.predict(tf.concat([x1, x2], 0), n_sim=8192,
                                       seed=[3, 0])[2])
    for s in range(node.size):
        drawn = np.cov(sims[s])[:8, 8:]
        assert np.sqrt(np.mean((drawn - pair[:, :, s]) ** 2)) < 0.02


@pytest.mark.parametrize("n_experts", [1, 3])
@pytest.mark.parametrize("name", list(LINEAR_OPERATIONS))
def test_a_location_against_itself_is_the_variance(name, n_experts):
    model, node = _network(LINEAR_OPERATIONS[name], n_experts)
    x = _points(9, 1)
    pair, var = _pair_and_moments(model, node, x, x)
    assert pair.shape == (9, 9, node.size)
    for s in range(node.size):
        assert np.allclose(np.diag(pair[:, :, s]), var[:, s], atol=1e-10)


@pytest.mark.parametrize("n_experts", [1, 3])
def test_the_blend_keeps_the_variance_the_experts_report(n_experts):
    model, node = _network(_one_gp, n_experts)
    x = _points(9, 1)
    pair, var = _pair_and_moments(model, node, x, x)
    for s in range(node.size):
        assert np.allclose(np.diag(pair[:, :, s]), var[:, s], atol=1e-10)


@pytest.mark.parametrize("n_experts", [1, 3])
@pytest.mark.parametrize("build", [_one_gp, _two_layers,
                                   _beside_the_coordinates],
                         ids=["GP", "GP on a GP", "beside the coordinates"])
def test_it_is_positive_semi_definite_and_symmetric(build, n_experts):
    model, node = _network(build, n_experts)
    x1, x2 = _points(25, 1), _points(25, 2)
    x = tf.concat([x1, x2], 0)
    pair, _ = _pair_and_moments(model, node, x, x)
    with model._propagation():
        model._refresh(model.options.jitter)
        across = np.asarray(node._pair_covariance(x1, x2))
        back = np.asarray(node._pair_covariance(x2, x1))
    for s in range(node.size):
        c = pair[:, :, s]
        assert np.allclose(c, c.T, atol=1e-8)
        assert np.linalg.eigvalsh(0.5 * (c + c.T)).min() > -1e-8
        assert np.allclose(across[:, :, s], back[:, :, s].T, atol=1e-8)
        assert np.allclose(across[:, :, s], c[:25, 25:], atol=1e-8)


@pytest.mark.parametrize("n_experts", [1, 3])
@pytest.mark.parametrize("build", [_one_gp, _two_layers,
                                   _beside_the_coordinates],
                         ids=["GP", "GP on a GP", "beside the coordinates"])
def test_the_diagonal_alone_is_the_diagonal(build, n_experts):
    """What a reader normalizes by: asked alone, since a batch against itself
    is more than a prediction can hold."""
    model, node = _network(build, n_experts)
    x = _points(12, 1)
    with model._propagation():
        model._refresh(model.options.jitter)
        whole = np.asarray(node._pair_covariance(x, x))
        alone = np.asarray(node._pair_covariance(x))
    assert alone.shape == (12, node.size)
    for s in range(node.size):
        assert np.allclose(np.diag(whole[:, :, s]), alone[:, s], atol=1e-8)


@pytest.mark.parametrize("n_experts", [1, 3])
def test_on_an_uncertain_input_the_diagonal_is_not_the_variance(n_experts):
    """Which is why a reader must not put the variance on it: it may read
    either side, and a smaller one would break positive definiteness."""
    model, node = _network(_two_layers, n_experts)
    x = _points(30, 1)
    pair, var = _pair_and_moments(model, node, x, x)
    gaps = np.stack([np.diag(pair[:, :, s]) - var[:, s]
                     for s in range(node.size)])
    assert np.abs(gaps).max() > 1e-4


def test_on_an_uncertain_input_it_tracks_the_realizations():
    """The approximation named in the docstring, against the model's own
    draws at pairs of nearby locations, where there is a covariance to get
    right. What it leaves out, the mean's spread over the input between two
    locations, is why it is not closer; the figure is held to what it was
    when it was written."""
    model, node = _network(_two_layers)
    x1 = _points(10, 1)
    x2 = x1 + tf.constant(np.random.default_rng(4).normal(0, 3, [10, 2]))
    with model._propagation():
        model._refresh(model.options.jitter)
        pair = np.asarray(node._pair_covariance(x1, x2))
        points = tf.concat([x1, x2], 0)
        sims = np.asarray(node.predict(points, n_sim=8192, seed=[3, 0])[2])
        other = np.asarray(node.predict(points, n_sim=8192, seed=[4, 0])[2])
    drawn = np.stack([np.cov(sims[s])[:10, 10:] for s in range(node.size)], -1)
    again = np.stack([np.cov(other[s])[:10, 10:] for s in range(node.size)],
                     -1)
    error = np.sqrt(np.mean((pair - drawn) ** 2))
    noise = np.sqrt(np.mean((again - drawn) ** 2))
    scale = np.sqrt(np.mean(drawn ** 2))
    correlation = np.corrcoef(pair.ravel(), drawn.ravel())[0, 1]
    print("deep pair covariance: rms error %.4f, Monte Carlo %.4f, the draws' "
          "rms %.4f, correlation %.3f" % (error, noise, scale, correlation))
    assert error < 0.05 and noise < 0.02
    assert correlation > 0.9


@pytest.mark.parametrize("build,kind", [
    (lambda root, gp: geoml.latent.Multiply(gp(root), gp(root)), "Multiply"),
    (lambda root, gp: geoml.latent.Exponentiation(gp(root)),
     "Exponentiation"),
    (lambda root, gp: geoml.latent.ProductOfExperts(gp(root), gp(root)),
     "ProductOfExperts"),
    (lambda root, gp: geoml.latent.RadialTrend(root), "RadialTrend"),
], ids=["Multiply", "Exponentiation", "ProductOfExperts", "RadialTrend"])
def test_a_node_with_no_such_covariance_says_which(build, kind):
    model, node = _network(build)
    x = _points(4, 1)
    with model._propagation():
        model._refresh(model.options.jitter)
        with pytest.raises(NotImplementedError, match=kind):
            node._pair_covariance(x, x)


def test_a_walk_says_so_too():
    model, node = _network(lambda root, gp: geoml.latent.GPWalk(gp(root, 2)))
    x = _points(4, 1)
    with model._propagation():
        model._refresh(model.options.jitter)
        with pytest.raises(NotImplementedError, match="GPWalk"):
            node._pair_covariance(x, x)


def test_a_certain_node_has_none():
    model, node = _network(_one_gp)
    x = _points(4, 1)
    with model._propagation():
        model._refresh(model.options.jitter)
        assert node.root._pair_covariance(x, x) is None
        assert geoml.latent.SelectInput(node.root, [0])._pair_covariance(
            x, x) is None


@pytest.mark.parametrize("build", [_one_gp, _two_layers],
                         ids=["GP", "GP on a GP"])
def test_asking_leaves_the_sweep_as_it_was(build):
    """A shared taper's `simulate` reads what the sweep stamped, and a call
    `once_per_pass` answers stamps nothing."""
    model, node = _network(build)
    x, z = _points(6, 1), _points(4, 2)
    with model._propagation():
        model._refresh(model.options.jitter)
        with _net.once_per_pass():
            before = np.asarray(node.predict(x, n_sim=3, seed=[1, 0])[2])
            node.propagate(x)
            node._pair_covariance(x, z)
            node.propagate(x)
            after = np.asarray(node.simulate(3, [1, 0]))
    assert np.array_equal(before, after)


def test_a_taper_may_grow_from_a_root_of_its_own():
    """The tree a `TaperedGP` will have: the locations are coordinates, and
    nothing about them belongs to the node asking."""
    model, node = _network(_one_gp)
    geoml.set_seed(9)
    rng = np.random.default_rng(9)
    points = geoml.data.PointData.from_array(rng.uniform(0, 100, [12, 2]),
                                             ["X", "Y"])
    other = geoml.latent.BasicInput(points, geoml.transform.Isotropic(60))
    taper = geoml.latent.BasicGP(other, size=2)
    _informed(taper, other, rng)
    x1, x2 = _points(6, 1), _points(4, 2)
    with model._propagation():
        taper.refresh(model.options.jitter)
        pair = np.asarray(taper._pair_covariance(x1, x2))
    assert pair.shape == (6, 4, 2)
    assert np.isfinite(pair).all()


def test_over_an_uncertain_input_under_marginal_propagation_it_refuses():
    model, node = _network(_two_layers)
    x = _points(4, 1)
    with pytest.raises(NotImplementedError, match="marginal"):
        node._pair_covariance(x, x)
