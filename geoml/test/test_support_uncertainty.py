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
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""A categorical's `uncertainty` on a support is the share of the support's
own prior variance the data leave unexplained.

A support point's prior is the variance of its sub-block's mean (D6), below
one and the lower the larger the block, so weighing the entropy by the bare
latent variance made a coarse block in unsampled ground read less uncertain
than a fine one (`docs/support.md`, "A categorical's `uncertainty` falls
with the block's size"). On a support the network hands the likelihood the
point's prior split in two, `var + explained`, so the share is read off what
it is given; at a point the prior is one and nothing changes.
"""
import numpy as np
import pandas as pd
import pytest

import geoml
import geoml.likelihood as lk


def _likelihoods():
    ring = geoml.data.ContactGraph(
        ["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")])
    return [lk.Bernoulli(), lk.BernoulliMaximumMargin(),
            lk.CategoricalGaussianIndicator(3),
            lk.HierarchicalGaussianIndicator(3),
            lk.OrderedGaussianIndicator(2),
            lk.CategoryMapIndicator(ring.category_map())]


@pytest.mark.parametrize("likelihood", _likelihoods(),
                         ids=lambda x: type(x).__name__)
def test_a_support_weighs_the_entropy_by_its_own_prior(likelihood):
    """Rows of one block's support points, each with a prior of 0.6 split
    between what the data leave (`var`) and what they explain."""
    import tensorflow as tf
    n_blocks, n_sub, n_sim = 3, 4, 2
    rows = n_blocks * n_sub
    size = likelihood.size
    rng = np.random.default_rng(0)
    # one mean per block, so each block's sub-blocks agree on the entropy
    mu = tf.constant(np.repeat(rng.normal(scale=0.3, size=(n_blocks, size)),
                               n_sub, axis=0))
    sims = tf.constant(rng.normal(size=(rows, size, n_sim)))
    for left, expected_share in ((0.6, 1.0), (0.2, 1.0 / 3.0)):
        var = tf.fill([rows, size], tf.constant(left, tf.float64))
        explained = tf.fill([rows, size], tf.constant(0.6 - left, tf.float64))
        out = likelihood.predict(mu, var, sims, explained, n_splits=n_blocks,
                                 supported=True)
        entropy = np.asarray(out["entropy"]).ravel()
        np.testing.assert_allclose(
            np.asarray(out["uncertainty"]).ravel(),
            np.sqrt(expected_share * entropy), rtol=1e-6,
            err_msg=type(likelihood).__name__)
        # the latent variance is reported as the likelihood reads it: as it
        # is, but for the ordered indicator, whose spread its probabilities
        # widen by its number of levels (since 0.12.4)
        scale = likelihood.levels ** 2 \
            if isinstance(likelihood, lk.OrderedGaussianIndicator) else 1
        np.testing.assert_allclose(np.asarray(out["variance"]),
                                   left * scale)


@pytest.mark.parametrize("likelihood", _likelihoods(),
                         ids=lambda x: type(x).__name__)
def test_at_a_point_the_entropy_is_weighed_by_the_variance(likelihood):
    """A point's prior is one: the old weighing, whatever `explained`
    holds -- under an uncertain input `var + explained` is one plus the
    spread of the mean, which is uncertainty and must not be divided out."""
    import tensorflow as tf
    rows, size = 6, likelihood.size
    rng = np.random.default_rng(1)
    mu = tf.constant(rng.normal(scale=0.3, size=(rows, size)))
    sims = tf.constant(rng.normal(size=(rows, size, 2)))
    var = tf.fill([rows, size], tf.constant(0.3, tf.float64))
    explained = tf.fill([rows, size], tf.constant(0.8, tf.float64))
    out = likelihood.predict(mu, var, sims, explained, n_splits=rows)
    np.testing.assert_allclose(
        np.asarray(out["uncertainty"]).ravel(),
        np.sqrt(0.3 * np.asarray(out["entropy"]).ravel()), rtol=1e-6)


def _rock_model(seed=1234):
    """Two rock types either side of a line, on a GP of range 15."""
    geoml.set_seed(seed)
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 100, size=[150, 2])
    rock = np.where(xy[:, 0] + 0.4 * xy[:, 1] < 70, "granite", "schist")
    point = geoml.data.PointData(pd.DataFrame(xy, columns=["x", "y"]),
                                 ["x", "y"])
    point.add_categorical_variable("rock", measurements=rock)
    ip = geoml.data.inducing.from_kmeans(point, 40, seed=0)
    root = geoml.latent.BasicInput(
        [ip], transform=geoml.transform.Isotropic(15.0))
    gp = geoml.latent.BasicGP(root, size=2, kernel=geoml.kernels.Gaussian())
    model = geoml.models.VGPNetwork(
        point, "rock", geoml.likelihood.CategoricalGaussianIndicator(2), gp,
        options=geoml.models.GPOptions(verbose=False, training_samples=10))
    model.train_full(max_iter=20)
    return model


def _far_uncertainty(container):
    rock = container.variables["rock"]
    return np.asarray(rock.uncertainty.values, float)


def test_far_from_the_data_every_block_size_reads_the_same_uncertainty():
    """The gate of roadmap item S: ground no sample reaches reads one
    uncertainty, whatever the size of the block it is reported on.
    Before, a block of sub-blocks twice the range wide read their prior
    variance in place of one."""
    model = _rock_model()
    far = 1000.0
    points = geoml.data.PointData(
        pd.DataFrame(far + np.arange(5)[:, None] * [40.0, 0.0],
                     columns=["x", "y"]), ["x", "y"])
    small = geoml.data.Blocks2D(start=[far, far], n=[4, 4], step=[5.0, 5.0],
                                discretization=[3, 3])
    # a support point's prior is its sub-block's: 30 m against a range of 15
    large = geoml.data.Blocks2D(start=[far, far], n=[4, 4],
                                step=[60.0, 60.0], discretization=[2, 2])
    for target in (points, small, large):
        model.predict(target, n_sim=4)

    # the latent variance itself falls with the block, as it should
    def variance(blocks):
        granite = blocks.variables["rock"].components["granite"]
        return np.median(np.asarray(granite.indicator_variance.values, float))
    assert variance(large) < variance(small) - 0.1

    reference = np.median(_far_uncertainty(points))
    for blocks in (small, large):
        assert abs(np.median(_far_uncertainty(blocks)) - reference) < 0.01


def test_a_point_reads_what_it_read_before():
    """At points nothing moved: the uncertainty is the entropy weighed by
    the probability-weighted latent variance."""
    model = _rock_model()
    grid = geoml.data.Grid2D(start=[0.0, 0.0], n=[21, 21], step=[5.0, 5.0])
    model.predict(grid, n_sim=4)
    rock = grid.variables["rock"]
    prob = np.stack([np.asarray(c.probability.values, float)
                     for c in rock.components.values()], 1)
    var = np.stack([np.asarray(c.indicator_variance.values, float)
                    for c in rock.components.values()], 1)
    entropy = np.asarray(rock.entropy.values, float)
    np.testing.assert_allclose(
        _far_uncertainty(grid),
        np.sqrt(np.sum(prob * var, axis=1) * entropy), rtol=1e-6)
