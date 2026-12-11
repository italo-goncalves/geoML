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
"""A rock type read as a mass fraction splits a block where the rock
dominating it changes inside it (`MassFractionVariable.set_dominance`)."""
import numpy as np
import pytest

import geoml
import geoml.likelihood as lk
import geoml.storage as storage
import tensorflow as tf
import geoml.warping as wp


def _sub_blocks(*blocks, n_sim=16, noise=0.01, seed=0):
    """Rows of sub-blocks, block by block, each `(parts,)` row a predicted
    share, with a little noise of each realization's own."""
    rng = np.random.default_rng(seed)
    rows = np.concatenate([np.asarray(b, dtype=float) for b in blocks])
    x = rows[:, :, None] + noise * rng.standard_normal(rows.shape + (n_sim,))
    return tf.constant(x), len(blocks)


A, B, MIXED = [0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.4, 0.35, 0.25]


def test_a_block_is_divided_where_its_dominant_part_changes():
    x, n_blocks = _sub_blocks(
        [A] * 4,               # one rock throughout
        [A, A, B, B],          # a contact
        [MIXED] * 4,           # no rock dominates anywhere
        [A, A, MIXED, MIXED],  # the edge of the ground a rock dominates
    )
    flag = lk._dominance_divided(x, 0.5, n_splits=n_blocks).numpy()
    assert flag[0] == 0 and flag[2] == 0
    assert flag[1] > 0.9 and flag[3] > 0.9

    # a sub-block whose rock leads by less than the noise is no edge the
    # realizations agree on
    x, n_blocks = _sub_blocks([[0.51, 0.49, 0.0], [0.49, 0.51, 0.0]] * 2,
                              noise=0.2)
    assert lk._dominance_divided(x, 0.5, n_splits=n_blocks).numpy()[0] < 0.5

    # a point has no sub-blocks
    assert not np.any(lk._dominance_divided(x, 0.5).numpy())


def _blocks_with_flags(flags):
    blocks = geoml.data.BlockSet3D([0, 0, 0], [len(flags), 1, 1],
                                   [10.0, 10.0, 10.0], max_levels=1)
    blocks.add_mass_fraction_variable("rock", ["a", "b", "c"])
    variable = blocks.variables["rock"]
    variable.allocate_simulations(16)
    variable.dominance_divided.values = storage.ArrayStore.from_numpy(
        np.asarray(flags, dtype=float))
    return blocks, variable


def test_the_flag_is_what_splitting_reads():
    blocks, variable = _blocks_with_flags([0.0, 0.95, 0.02, 0.6])
    assert not np.any(blocks.needs_splitting())     # nothing declared
    variable.set_dominance(0.5)
    assert set(variable.split_shares()) == {"dominance @ 0.5"}
    # the noise floor of sixteen realizations over eight sub-blocks lies
    # between the faint flag and the clear ones
    np.testing.assert_array_equal(blocks.needs_splitting(),
                                  [False, True, False, True])
    np.testing.assert_array_equal(
        blocks.needs_splitting(split_on="rock"), [False, True, False, True])
    variable.set_dominance(None)
    assert not np.any(blocks.needs_splitting())


@pytest.mark.parametrize("share", [0.0, 1.0, -0.2, 1.5])
def test_a_share_outside_the_unit_interval_is_refused(share):
    _, variable = _blocks_with_flags([0.0])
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


def test_refinement_follows_the_contact():
    """Two rocks meet on the plane x = 70, inside the blocks spanning 40 to
    80, every sample all of one; the box is the data's. Refined on
    dominance, the first pass marks those blocks only, and the finest
    blocks follow the contact: the ground either side is one rock
    throughout."""
    geoml.set_seed(1234)
    rng = np.random.default_rng(1234)
    xyz = rng.uniform(0, 160, size=[300, 3])
    east = (xyz[:, 0] > 70).astype(float)
    point = geoml.data.PointData.from_array(xyz)
    point.add_mass_fraction_variable(
        "rock", ["west", "east"], np.column_stack([1 - east, east]))
    point.variables["rock"].set_dominance(0.5)

    ip = geoml.data.inducing.from_kmeans(point, 60, seed=0)
    root = geoml.latent.BasicInput(
        [ip], transform=geoml.transform.Isotropic(60.0))
    gp = geoml.latent.BasicGP(root, size=2, kernel=geoml.kernels.Gaussian())
    model = geoml.models.VGPNetwork(
        point, "rock", lk.CensoredSimplex(wp.ChainedWarping(
            wp.PowerSimplex(2, alpha=0.5), wp.ZScore(2))), gp,
        options=geoml.models.GPOptions(verbose=False, training_samples=8))
    model.train_full(max_iter=60)

    # block centres at 20, 60, 100, 140 across, 40 and 120 down
    blocks = geoml.data.BlockSet3D([20, 20, 40], [4, 4, 2],
                                   [40.0, 40.0, 80.0], max_levels=2)
    model.predict(blocks, n_sim=8)
    marked = blocks.needs_splitting()
    contact = blocks.coordinates[:, 0] == 60
    assert not np.any(marked & ~contact)
    assert marked[contact].sum() >= 6

    refined = geoml.models.refine(model, blocks, n_sim=8)
    assert refined.is_full()
    assert not np.any(refined.needs_splitting())

    # the finest blocks hug the contact; what is cut elsewhere is the
    # balancing `refine` adds around them
    centre_x = refined.coordinates[:, 0]
    finest = refined.level == refined.max_levels
    assert np.any(finest)
    near = np.abs(centre_x[finest] - 70) < 10
    assert near.mean() > 0.9
    assert np.all(np.abs(centre_x[finest] - 70) < 30)
