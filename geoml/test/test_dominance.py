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
"""A rock type read as a mass fraction splits a block until one rock
dominates it (`MassFractionVariable.set_dominance`)."""
import numpy as np
import pytest

import geoml
import geoml.likelihood as lk
import geoml.storage as storage
import geoml.warping as wp


def _blocks_with_shares(shares):
    """A block set of as many blocks as rows in `shares`, its "rock"
    predicted as given (fractions, NaN where unpredicted)."""
    shares = np.asarray(shares, dtype=float)
    blocks = geoml.data.BlockSet3D([0, 0, 0], [len(shares), 1, 1],
                                   [10.0, 10.0, 10.0], max_levels=1)
    blocks.add_mass_fraction_variable("rock", ["a", "b", "c"])
    variable = blocks.variables["rock"]
    for i, label in enumerate(variable.labels):
        variable.components[label].prediction.values = \
            storage.ArrayStore.from_numpy(shares[:, i].copy())
    return blocks, variable


def test_a_block_no_rock_dominates_is_marked():
    blocks, variable = _blocks_with_shares([
        [0.6, 0.3, 0.1],          # dominated
        [0.4, 0.4, 0.2],          # no rock past a half
        [0.5, 0.5, 0.0],          # a half is not more than a half
        [np.nan, np.nan, np.nan],  # not predicted: nothing to judge
    ])
    assert not np.any(blocks.needs_splitting())     # nothing declared
    variable.set_dominance(0.5)
    shares = variable.split_shares()
    np.testing.assert_array_equal(shares["dominance @ 0.5"], [0, 1, 1, 0])
    np.testing.assert_array_equal(blocks.needs_splitting(),
                                  [False, True, True, False])
    np.testing.assert_array_equal(
        blocks.needs_splitting(split_on="rock"), [False, True, True, False])

    # a stricter rule marks the dominated block too
    variable.set_dominance(0.7)
    np.testing.assert_array_equal(blocks.needs_splitting(),
                                  [True, True, True, False])
    variable.set_dominance(None)
    assert not np.any(blocks.needs_splitting())


@pytest.mark.parametrize("share", [0.0, 1.0, -0.2, 1.5])
def test_a_share_outside_the_unit_interval_is_refused(share):
    _, variable = _blocks_with_shares([[0.6, 0.3, 0.1]])
    with pytest.raises(ValueError, match="between 0 and 1"):
        variable.set_dominance(share)


def test_the_rule_travels_with_the_variable(tmp_path):
    point = geoml.data.PointData.from_array(np.zeros([3, 3]))
    point.add_mass_fraction_variable("rock", ["a", "b", "c"], np.eye(3))
    point.variables["rock"].set_dominance(0.6)

    # to a container predicted from it
    blocks = geoml.data.BlockSet3D([0, 0, 0], [2, 1, 1], [10.0] * 3)
    point.variables["rock"].copy_to(blocks)
    assert blocks.variables["rock"].dominance == 0.6

    # and through a store
    blocks.to_zarr(tmp_path / "blocks.zarr")
    reopened = geoml.data.BlockSet3D.open(tmp_path / "blocks.zarr")
    assert reopened.variables["rock"].dominance == 0.6


def test_refinement_follows_the_contact_and_stops_where_a_rock_dominates():
    """Two rocks meet on the plane x = 80, through the middle of a
    column of blocks (a block runs half a step either side of its centre),
    every sample all of one; a block cut in half is not dominated at 0.6. Refined
    on dominance, the cut blocks are the ones the contact runs through and
    the blocks left whole are each mostly one rock."""
    geoml.set_seed(1234)
    rng = np.random.default_rng(1234)
    xyz = rng.uniform(0, 160, size=[300, 3])
    east = (xyz[:, 0] > 80).astype(float)
    point = geoml.data.PointData.from_array(xyz)
    point.add_mass_fraction_variable(
        "rock", ["west", "east"], np.column_stack([1 - east, east]))
    point.variables["rock"].set_dominance(0.6)

    ip = geoml.data.inducing.from_kmeans(point, 60, seed=0)
    root = geoml.latent.BasicInput(
        [ip], transform=geoml.transform.Isotropic(60.0))
    gp = geoml.latent.BasicGP(root, size=2, kernel=geoml.kernels.Gaussian())
    model = geoml.models.VGPNetwork(
        point, "rock", lk.CensoredSimplex(wp.ChainedWarping(
            wp.PowerSimplex(2, alpha=0.5), wp.ZScore(2))), gp,
        options=geoml.models.GPOptions(verbose=False, training_samples=8))
    model.train_full(max_iter=60)

    blocks = geoml.data.BlockSet3D([0, 0, 0], [4, 4, 2], [40.0, 40.0, 80.0],
                                   max_levels=2)
    refined = geoml.models.refine(model, blocks, n_sim=8)
    assert refined.is_full()
    assert refined.n_data > blocks.n_data

    # the cut blocks sit at the contact, the whole ones away from it
    centre_x = refined.coordinates[:, 0]
    cut = refined.level > 0
    assert np.median(np.abs(centre_x[cut] - 80)) \
        < np.median(np.abs(centre_x[~cut] - 80))

    # and none is left marked short of the finest level
    assert not np.any(refined.needs_splitting())
    shares = np.column_stack([
        refined.variables["rock"].components[label]
        .prediction.values.to_numpy() for label in ["west", "east"]])
    whole = refined.level < refined.max_levels
    assert np.all(shares[whole].max(axis=1) > 0.6)
