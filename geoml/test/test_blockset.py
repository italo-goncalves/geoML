"""Blocks of several sizes on one integer lattice.

`BlockSet3D` carries fine blocks where they are wanted and coarse ones
everywhere else. Three things have to hold, and the integer lattice is what
makes each of them checkable rather than approximate: the blocks tile their
box exactly at every stage, a block of any size fans out into the same number
of rows as any other (so nothing downstream has to know that levels exist),
and an unrefined set is the same object a `Blocks3D` would have been.
"""
import numpy as np
import pytest

import geoml


START, N, STEP = [0, 0, 0], [4, 4, 2], [40.0, 40.0, 20.0]


def _blockset(discretization=(2, 2, 2), max_levels=2):
    return geoml.data.BlockSet3D(START, N, STEP,
                                 discretization=discretization,
                                 max_levels=max_levels)


def _model(seed=1234):
    geoml.set_seed(seed)
    rng = np.random.default_rng(seed)
    xyz = rng.uniform(0, 160, size=[200, 3])
    point = geoml.data.PointData.from_array(xyz)
    point.add_continuous_variable(
        "y", np.sin(xyz[:, 0] / 40) + xyz[:, 2] / 100)

    ip = geoml.data.inducing.from_kmeans(point, 60, seed=0)
    root = geoml.latent.BasicInput(
        [ip], transform=geoml.transform.Isotropic(50.0))
    gp = geoml.latent.BasicGP(root, size=1, kernel=geoml.kernels.Gaussian())
    model = geoml.models.VGPNetwork(
        point, "y", geoml.likelihood.Gaussian(), gp,
        options=geoml.models.GPOptions(verbose=False, training_samples=8))
    model.train_full(max_iter=4)
    return model


# --------------------------------------------------------------------------- #
# the lattice
# --------------------------------------------------------------------------- #
def test_it_starts_as_a_full_uniform_grid():
    blocks = _blockset()
    assert blocks.n_data == int(np.prod(N))
    assert np.all(blocks.level == 0)
    assert np.allclose(np.unique(blocks.block_size, axis=0), [STEP])
    assert blocks.is_full()
    assert np.isclose(blocks.block_volume.sum(),
                      np.prod(np.array(N) * np.array(STEP)))


def test_the_base_cell_follows_the_discretization_not_a_factor_of_two():
    """The discretization *is* the refinement ratio: a block splits into its
    own sub-blocks. So the base cell divides by it, per axis."""
    for discretization in ((2, 2, 2), (3, 3, 3), (4, 4, 2), (2, 2, 1)):
        for levels in (0, 1, 2):
            blocks = _blockset(discretization, max_levels=levels)
            ratio = np.array(discretization) ** levels
            assert np.allclose(blocks.base_step, np.array(STEP) / ratio)
            assert np.all(blocks.lattice_shape == np.array(N) * ratio)


def test_a_split_makes_one_child_per_sub_block():
    for discretization in ((2, 2, 2), (3, 3, 3), (4, 4, 2), (2, 2, 1)):
        blocks = _blockset(discretization, max_levels=1)
        fine = blocks.split([0])

        k = int(np.prod(discretization))
        assert fine.n_data == blocks.n_data - 1 + k
        assert fine.is_full()
        assert np.isclose(fine.block_volume.sum(), blocks.block_volume.sum())
        # the child is the parent divided by the discretization, per axis
        child = fine.block_size[fine.level == 1][0]
        assert np.allclose(child, np.array(STEP) / np.array(discretization))


def test_an_axis_given_one_sub_block_is_never_refined():
    """`[2, 2, 1]` refines in plan and leaves the bench height alone."""
    blocks = _blockset((2, 2, 1), max_levels=2)
    fine = blocks.split(np.ones(blocks.n_data, dtype=bool))

    assert np.allclose(fine.block_size[:, 2], STEP[2])
    assert np.allclose(fine.block_size[:, 0], STEP[0] / 2)
    assert fine.is_full()


def test_the_children_land_where_the_sub_blocks_were():
    """Sub-block j and child j are the same corner of the parent, which is
    what lets a coarse prediction speak about the blocks a split would make."""
    blocks = _blockset((2, 2, 2), max_levels=1)
    sub, _ = blocks.get_batched_coordinates([0])

    fine = blocks.split([0])
    children = np.asarray(fine.coordinates)[fine.level == 1]
    assert np.allclose(sub, children)


@pytest.mark.parametrize("discretization", [(2, 2, 2), (2, 2, 1)])
def test_a_block_names_its_ancestor_at_any_coarser_level(discretization):
    blocks = _blockset(discretization)
    parent = blocks._ancestor(0)[5]
    fine = blocks.split([5])
    finer = fine.split(np.flatnonzero(fine.level == 1)[:1])

    # every descendant of the split block reads its name at the top, and a
    # grandchild its own parent's one level down
    below = finer.level > 0
    assert np.all(finer._ancestor(0)[below] == parent)
    grandchildren = finer.level == 2
    assert len(np.unique(finer._ancestor(1)[grandchildren])) == 1
    # a block is its own ancestor at its own level, and one coarser than the
    # level asked has none there
    assert len(np.unique(finer._ancestor(1)[finer.level == 1])) == \
        np.count_nonzero(finer.level == 1)
    assert np.all(finer._ancestor(1)[finer.level == 0] == -1)
    # and the families the names draw are the ones `group` takes
    assert np.count_nonzero(finer._ancestor(1) ==
                            finer._ancestor(1)[grandchildren][0]) == \
        int(np.prod(discretization))


def test_a_discretization_that_cannot_refine_is_refused():
    with pytest.raises(ValueError, match="cannot refine"):
        geoml.data.BlockSet3D(START, N, STEP, discretization=(1, 1, 1),
                              max_levels=2)
    # ... unless it is not being asked to
    flat = geoml.data.BlockSet3D(START, N, STEP, discretization=(1, 1, 1),
                                 max_levels=0)
    assert flat.rows_per_location == 1
    assert flat.get_batched_coordinates([0])[1] is None


def test_splitting_keeps_the_box_full_and_the_volume_exact():
    blocks = _blockset()
    mask = np.asarray(blocks.coordinates)[:, 0] < 60.0
    fine = blocks.split(mask)

    assert fine.n_data == (~mask).sum() + mask.sum() * 8
    assert fine.is_full()
    assert np.isclose(fine.block_volume.sum(), blocks.block_volume.sum())
    assert sorted(np.unique(fine.level).tolist()) == [0, 1]


def test_splitting_twice_still_tiles():
    blocks = _blockset()
    once = blocks.split(np.asarray(blocks.coordinates)[:, 0] < 60.0)
    twice = once.split(once.level == 1)

    assert twice.is_full()
    assert np.isclose(twice.block_volume.sum(), blocks.block_volume.sum())
    assert sorted(np.unique(twice.level).tolist()) == [0, 2]


def test_a_block_cannot_be_split_past_the_finest_level():
    blocks = _blockset(max_levels=1)
    fine = blocks.split(np.ones(blocks.n_data, dtype=bool))

    assert np.all(fine.level == fine.max_levels)
    with pytest.raises(ValueError, match="finest level"):
        fine.split(np.ones(fine.n_data, dtype=bool))


def test_the_mask_may_be_indices_and_has_to_fit():
    blocks = _blockset()
    by_index = blocks.split([0, 3])
    by_mask = np.zeros(blocks.n_data, dtype=bool)
    by_mask[[0, 3]] = True

    assert by_index.n_data == blocks.split(by_mask).n_data
    with pytest.raises(ValueError, match="one value per block"):
        blocks.split(np.ones(blocks.n_data + 1, dtype=bool))


def test_a_split_keeps_what_the_unsplit_blocks_already_held():
    """A block that was not split is the same block on the same support, so
    its value still stands. The children start missing -- handing a parent's
    value down would manufacture children agreeing exactly, which is what
    refining is meant to find out rather than assume."""
    model = _model()
    blocks = _blockset()
    model.predict(blocks, n_sim=6)
    before = blocks.variables["y"].prediction.values.to_numpy().copy()
    before_sims = np.asarray(blocks.variables["y"].simulations).copy()

    mask = np.asarray(blocks.coordinates)[:, 0] < 60.0
    fine = blocks.split(mask)
    kept = int((~mask).sum())

    carried = fine.variables["y"].prediction.values.to_numpy()
    assert np.allclose(carried[:kept], before[~mask])
    assert np.allclose(np.asarray(fine.variables["y"].simulations)[:kept],
                       before_sims[~mask])
    assert np.all(np.isnan(carried[kept:]))
    assert fine.unpredicted("y").sum() == fine.n_data - kept


def test_metadata_is_inherited_by_the_children():
    """Unlike a prediction, metadata describes the ground, and a child sits on
    its parent's ground."""
    blocks = _blockset()
    blocks.add_metadata("domain", np.arange(blocks.n_data) % 3)
    mask = np.zeros(blocks.n_data, dtype=bool)
    mask[[1, 4]] = True
    fine = blocks.split(mask)

    kept = int((~mask).sum())
    assert np.all(fine.get_metadata("domain")[:kept]
                  == blocks.get_metadata("domain")[~mask])
    assert np.all(fine.get_metadata("domain")[kept:]
                  == np.repeat(blocks.get_metadata("domain")[mask], 8))


def test_predicting_only_the_new_blocks_gives_the_same_answer():
    """The point of carrying anything over. A location's simulated value does
    not depend on what else is in the batch, so filling in the children alone
    lands exactly where predicting the lot would have."""
    model = _model()
    blocks = _blockset()
    model.predict(blocks, n_sim=6)
    mask = np.asarray(blocks.coordinates)[:, 0] < 60.0

    partial = blocks.split(mask)
    model.predict(partial, n_sim=6, where=partial.unpredicted("y"))

    whole = blocks.split(mask, carry=False)
    model.predict(whole, n_sim=6)

    for role in ("prediction", "dispersion", "latent_mean"):
        assert np.allclose(
            getattr(partial.variables["y"], role).values.to_numpy(),
            getattr(whole.variables["y"], role).values.to_numpy(),
            equal_nan=True)
    assert np.allclose(np.asarray(partial.variables["y"].simulations),
                       np.asarray(whole.variables["y"].simulations))
    assert not np.any(np.isnan(
        partial.variables["y"].prediction.values.to_numpy()))


def test_carry_can_be_turned_off():
    blocks = _blockset()
    blocks.add_continuous_variable("y", np.zeros(blocks.n_data))
    assert list(blocks.split([0], carry=False).variables) == []
    assert list(blocks.split([0]).variables) == ["y"]


def test_predicting_a_subset_of_a_fresh_container_leaves_the_rest_missing():
    """`where` on a container that does not carry the variable yet used to be
    refused. It is how a filter works: the variable is created, the named
    locations are predicted, and the rest keep `nan` -- which is what
    `unpredicted` reads, so nothing downstream mistakes them for answers."""
    model = _model()
    blocks = _blockset()
    model.predict(blocks, n_sim=4, where=np.arange(3))

    values = np.asarray(blocks.variables["y"].prediction.values)
    assert np.all(np.isfinite(values[:3]))
    assert np.all(np.isnan(values[3:]))
    assert np.all(blocks.unpredicted("y")[3:])
    assert np.asarray(
        blocks.variables["y"].simulations)[:3].shape == (3, 4)


# --------------------------------------------------------------------------- #
# what the model sees
# --------------------------------------------------------------------------- #
def test_every_block_fans_out_to_the_same_number_of_rows():
    """The reason nothing downstream needs to know about levels: `_aggregate`
    reshapes rather than splits, so a batch has to be rectangular."""
    blocks = _blockset()
    fine = blocks.split([0])

    assert fine.rows_per_location == 8
    coords, splits = fine.get_batched_coordinates(np.arange(fine.n_data))
    assert splits == fine.n_data
    assert coords.shape == (fine.n_data * 8, 3)

    # a batch mixing levels is still rectangular
    mixed = np.array([0, fine.n_data - 1])
    coords, splits = fine.get_batched_coordinates(mixed)
    assert splits == 2 and coords.shape == (16, 3)


def test_the_sub_blocks_scale_with_each_block():
    blocks = _blockset()
    fine = blocks.split([0])
    coords, _ = fine.get_batched_coordinates(np.arange(fine.n_data))
    coords = coords.reshape(fine.n_data, 8, 3)

    # a sub-block's offset from its centre is half its block, halved again
    # because 2x2x2 puts them at the quarter points
    spread = coords.max(axis=1) - coords.min(axis=1)
    assert np.allclose(spread, fine.block_size / 2)


def test_an_unrefined_set_matches_the_equivalent_blocks3d():
    """Nothing new happens until something is refined."""
    blocks = _blockset()
    reference = geoml.data.Blocks3D(start=START, n=N, step=STEP,
                                    discretization=[2, 2, 2])
    order = np.lexsort(np.asarray(blocks.coordinates).T)
    ref_order = np.lexsort(np.asarray(reference.coordinates).T)

    assert np.allclose(np.asarray(blocks.coordinates)[order],
                       np.asarray(reference.coordinates)[ref_order])
    assert np.allclose(
        blocks.get_batched_coordinates(order[:4])[0],
        reference.get_batched_coordinates(ref_order[:4])[0])


def test_prediction_matches_a_blocks3d_and_ignores_the_batching():
    model = _model()
    blocks = _blockset()
    reference = geoml.data.Blocks3D(start=START, n=N, step=STEP,
                                    discretization=[2, 2, 2])
    order = np.lexsort(np.asarray(blocks.coordinates).T)
    ref_order = np.lexsort(np.asarray(reference.coordinates).T)

    model.predict(blocks, n_sim=6)
    model.predict(reference, n_sim=6)
    assert np.allclose(
        blocks.variables["y"].prediction.values.to_numpy()[order],
        reference.variables["y"].prediction.values.to_numpy()[ref_order])

    fine = blocks.split(np.asarray(blocks.coordinates)[:, 0] < 60.0)
    model.options.prediction_batch_size = 7
    model.predict(fine, n_sim=6)
    small = fine.variables["y"].prediction.values.to_numpy().copy()
    model.options.prediction_batch_size = 10 ** 9
    model.predict(fine, n_sim=6)
    assert np.allclose(small,
                       fine.variables["y"].prediction.values.to_numpy())


def test_a_refined_block_disperses_less_than_its_parent():
    """A smaller block holds less of the field, so there is less of it to
    vary -- Krige's relation, which is why a coarse answer is a different
    answer and not a worse one."""
    model = _model()
    blocks = _blockset()
    model.predict(blocks, n_sim=12, include_noise=False)
    coarse = np.nanmean(blocks.variables["y"].dispersion.values.to_numpy())

    fine = blocks.split(np.ones(blocks.n_data, dtype=bool))
    model.predict(fine, n_sim=12, include_noise=False)
    assert np.nanmean(
        fine.variables["y"].dispersion.values.to_numpy()) < coarse


# --------------------------------------------------------------------------- #
# carrying it around
# --------------------------------------------------------------------------- #
def test_the_block_size_reaches_the_data_frame():
    blocks = _blockset().split([0])
    df = blocks.as_data_frame()
    assert [c for c in df.columns if c.startswith("_")] == ["_X", "_Y", "_Z"]
    assert np.allclose(df[["_X", "_Y", "_Z"]].values, blocks.block_size)


def test_it_survives_a_zarr_round_trip(tmp_path):
    model = _model()
    blocks = _blockset().split([0, 5])
    model.predict(blocks, n_sim=5)
    blocks.add_metadata("domain", np.arange(blocks.n_data) % 3)

    path = str(tmp_path / "bs.zarr")
    blocks.to_zarr(path)
    back = geoml.data.BlockSet3D.open(path)

    assert isinstance(back, geoml.data.BlockSet3D)
    assert back.n_data == blocks.n_data
    assert back.max_levels == blocks.max_levels
    assert back.discretization == blocks.discretization
    assert np.allclose(back.block_size, blocks.block_size)
    assert np.allclose(np.asarray(back.coordinates),
                       np.asarray(blocks.coordinates))
    assert np.all(back.level == blocks.level)
    assert back.is_full()
    assert np.allclose(back.variables["y"].prediction.values.to_numpy(),
                       blocks.variables["y"].prediction.values.to_numpy())
    assert np.all(back.get_metadata("domain")
                  == blocks.get_metadata("domain"))
    # and it can still be predicted into and refined afterwards
    assert back.split([0]).is_full()


# --------------------------------------------------------------------------- #
# deciding what to split
# --------------------------------------------------------------------------- #
def _ore_model(seed=1234):
    """A compact ore body in a mostly barren domain, with a cut-off declared
    on the data -- the shape of problem refinement exists for."""
    geoml.set_seed(seed)
    rng = np.random.default_rng(seed)
    xyz = rng.uniform(0, 160, size=[500, 3])
    radius = np.linalg.norm(xyz - np.array([80.0, 80.0, 80.0]), axis=1)

    point = geoml.data.PointData.from_array(xyz)
    point.add_continuous_variable(
        "au", 4.0 * np.exp(-(radius / 28.0) ** 2) + 0.02)
    point.variables["au"].set_cutoffs([1.0])

    ip = geoml.data.inducing.from_kmeans(point, 150, seed=0)
    root = geoml.latent.BasicInput(
        [ip], transform=geoml.transform.Isotropic(22.0))
    gp = geoml.latent.BasicGP(root, size=1, kernel=geoml.kernels.Gaussian())
    model = geoml.models.VGPNetwork(
        point, "au", geoml.likelihood.Gaussian(), gp,
        options=geoml.models.GPOptions(verbose=False, training_samples=10))
    # To convergence, not to a lucky snapshot: the tests below assert that
    # refinement follows the cut-off, which the fitted surface only crosses
    # reliably -- whatever seed the options drew -- once the fit is settled.
    model.train_full(max_iter=150)
    return model


def _ore_blocks():
    return geoml.data.BlockSet3D([0, 0, 0], [8, 8, 4], [20.0, 20.0, 40.0],
                                 discretization=(2, 2, 2), max_levels=2)


def test_the_cutoffs_travel_with_the_variable():
    """Declared on the data, and every model predicted from it knows them
    without being told a second time."""
    model = _ore_model()
    blocks = _ore_blocks()
    model.predict(blocks, n_sim=8)

    assert blocks.variables["au"].cutoffs == [1.0]
    assert list(blocks.variables["au"].proportions) == [1.0]
    assert list(blocks.variables["au"].divided) == [1.0]


def test_a_cutoff_taken_away_takes_its_shares_with_it():
    """Or its `divided` column would keep voting on where `refine` splits,
    for a decision nobody is making any more."""
    model = _ore_model()
    model.data.variables["au"].set_cutoffs([1.0, 2.0])
    blocks = _ore_blocks()
    model.predict(blocks, n_sim=8)
    assert sorted(blocks.block_shares()) == ["au @ 1", "au @ 2"]

    au = blocks.variables["au"].set_cutoffs([2.0])
    assert list(au.proportions) == [2.0]
    assert list(au.divided) == [2.0]
    assert list(blocks.block_shares()) == ["au @ 2"]


def test_a_target_whose_cutoffs_were_moved_takes_the_models():
    """The model computes its shares at the cut-offs of the data it was
    trained on, and a container already holding the variable files them
    by position under its own. A cut-off moved on one side and not the
    other put the right numbers under the wrong value; the target takes the
    model's now, says so, and holds exactly what a fresh container gets."""
    model = _ore_model()
    blocks = _ore_blocks()
    model.predict(blocks, n_sim=8)

    model.data.variables["au"].set_cutoffs([1.5])
    with pytest.warns(UserWarning, match="cut-offs"):
        model.predict(blocks, n_sim=8)
    fresh = _ore_blocks()
    model.predict(fresh, n_sim=8)

    au = blocks.variables["au"]
    assert au.cutoffs == [1.5]
    assert list(au.proportions) == [1.5]
    assert list(au.divided) == [1.5]
    for family in ("proportions", "divided"):
        np.testing.assert_array_equal(
            getattr(au, family)[1.5].values.to_numpy(),
            getattr(fresh.variables["au"], family)[1.5].values.to_numpy())


def test_a_share_of_a_block_is_between_none_and_all_of_it():
    model = _ore_model()
    blocks = _ore_blocks()
    model.predict(blocks, n_sim=8)

    share = blocks.variables["au"].proportions[1.0].values.to_numpy()
    assert np.all((share >= 0.0) & (share <= 1.0))
    # and some blocks are wholly on one side, or the model has resolved
    # nothing and the rest of these tests mean little
    assert np.any(share >= 1.0 - 1e-12)


def test_the_criterion_and_the_prediction_see_one_field():
    """The noise being integrated out rather than drawn, there is no longer a
    noisy field and a clean one to choose between: a block's cut-off shares,
    its dispersion and its simulations are all read from the same numbers, and
    none of them carries a spread that cutting the block could not resolve.

    This model's warping is the default `ZScore`, which is affine, so the
    integral has nothing to correct and turning it off changes nothing at
    all -- `test_noise_integration.py` is where a bending one is measured."""
    model = _ore_model()

    integrated, latent = _ore_blocks(), _ore_blocks()
    model.predict(integrated, n_sim=8)
    model.predict(latent, n_sim=8, include_noise=False)

    for role in ("proportions", "divided"):
        assert np.allclose(
            getattr(integrated.variables["au"], role)[1.0].values.to_numpy(),
            getattr(latent.variables["au"], role)[1.0].values.to_numpy())
    assert np.allclose(integrated.variables["au"].dispersion.values.to_numpy(),
                       latent.variables["au"].dispersion.values.to_numpy())
    assert np.allclose(np.asarray(integrated.variables["au"].simulations),
                       np.asarray(latent.variables["au"].simulations))


def test_being_unsure_is_not_a_reason_to_split():
    """The distinction the whole criterion turns on. Realizations either side
    of a cut-off are the model not knowing, which cutting cannot mend;
    sub-blocks either side *within* one realization are two answers in one
    block, which is exactly what cutting separates."""
    model = _ore_model()
    blocks = _ore_blocks()
    model.predict(blocks, n_sim=8)

    var = blocks.variables["au"]
    share = var.proportions[1.0].values.to_numpy()
    divided = var.divided[1.0].values.to_numpy()

    # The implication runs one way only. A block divided in some realization
    # must have sub-blocks either side of the cut-off, so its share cannot be
    # 0 or 1; but a block can be partly above the cut-off across its
    # realizations while no single realization finds it divided, and that is
    # the model being unsure rather than the block holding two answers.
    straddling = (share > 0.0) & (share < 1.0)
    assert np.all(straddling[divided > 0.0])
    assert np.count_nonzero(divided > 0.0) <= np.count_nonzero(straddling)
    assert np.all(divided[share <= 0.0] == 0.0)
    assert np.all(divided[share >= 1.0] == 0.0)


def test_refinement_goes_where_the_cutoff_is():
    model = _ore_model()
    blocks = _ore_blocks()

    refined = geoml.models.refine(model, blocks, n_sim=8)
    assert refined.is_full()
    assert np.isclose(refined.block_volume.sum(), blocks.block_volume.sum())
    assert not np.any(np.isnan(
        refined.variables["au"].prediction.values.to_numpy()))

    # a good deal smaller than refining the lot
    assert refined.n_data < blocks.n_data * 8 ** 2 / 4

    # and the coarse blocks are the ones far from the cut-off
    grade = refined.variables["au"].prediction.values.to_numpy()
    coarse = refined.level == 0
    assert np.nanmax(np.abs(grade[coarse] - 1.0)) > \
        np.nanmin(np.abs(grade[~coarse] - 1.0))


def test_refining_stops_on_its_own():
    """It is told how many passes by the lattice, not by an argument. Every
    pass takes what it splits one level finer and the criterion never marks a
    block already at `max_levels`, so it runs out within `max_levels` passes
    whatever it is given."""
    model = _ore_model()

    # a model whose variable declares no cut-off has nothing to decide, so
    # the first pass is also the last
    quiet_model, quiet = _model(), _blockset()
    quiet_model.predict(quiet, n_sim=6)
    assert quiet.variables["y"].cutoffs is None
    assert not np.any(quiet.needs_splitting())
    assert geoml.models.refine(
        quiet_model, quiet, n_sim=6).n_data == quiet.n_data

    # and where there is something to cut, it stops at the finest level the
    # lattice allows rather than running on
    blocks = _ore_blocks()
    refined = geoml.models.refine(model, blocks, n_sim=8)
    assert refined.level.max() <= refined.max_levels
    assert not np.any(refined.needs_splitting())


def test_ground_without_data_is_not_refined():
    """The data fill the west half of the box, a pod crossing the cut-off
    among them; the inducing points cover both halves, so the realizations
    east of the data are as rough as the prior. Each crosses the cut-off
    somewhere in most blocks there, and judging the realizations one by one
    marked that empty ground as hard as the pod's shell. The average -- the
    prediction at sub-block support -- is flat there and crosses the
    cut-off only where the shell runs."""
    geoml.set_seed(1234)
    rng = np.random.default_rng(1234)
    xyz = rng.uniform([0, 0, 0], [80, 80, 40], size=[300, 3])
    radius = np.linalg.norm(xyz - np.array([40.0, 40.0, 20.0]), axis=1)
    point = geoml.data.PointData.from_array(xyz)
    point.add_continuous_variable(
        "au", 4.0 * np.exp(-(radius / 20.0) ** 2) + 0.02)
    point.variables["au"].set_cutoffs([1.0])

    east = np.stack(np.meshgrid(np.arange(90, 160, 20.0),
                                np.arange(10, 80, 20.0), [10.0, 30.0],
                                indexing="ij"), axis=-1).reshape(-1, 3)
    ip = geoml.data.inducing.combine(
        geoml.data.inducing.from_kmeans(point, 60, seed=0), east)
    root = geoml.latent.BasicInput(
        [ip], transform=geoml.transform.Isotropic(15.0))
    gp = geoml.latent.BasicGP(root, size=1, kernel=geoml.kernels.Gaussian())
    model = geoml.models.VGPNetwork(
        point, "au", geoml.likelihood.Gaussian(), gp,
        options=geoml.models.GPOptions(verbose=False, training_samples=10))
    model.train_full(max_iter=100)

    blocks = geoml.data.BlockSet3D([10, 10, 10], [8, 4, 2], [20.0] * 3,
                                   discretization=(2, 2, 2), max_levels=1)
    model.predict(blocks, n_sim=20)
    marked = blocks.needs_splitting()
    centres = np.asarray(blocks.coordinates)
    empty = centres[:, 0] > 90

    assert not np.any(marked[empty])
    # the pod's shell still cuts the blocks it runs through
    assert np.any(marked[~empty])


def test_the_coherence_floor_is_what_noise_reaches_once_in_a_thousand():
    """Pure noise -- every sub-block's part of every realization its own --
    against the Beta quantile `needs_splitting` reads."""
    import tensorflow as tf
    floor = geoml.data.blocks._coherence_floor
    assert floor(8, 0) == 0.0
    assert floor(8, 1) > 1.0
    rng = np.random.default_rng(0)
    for k, n_sim in ((8, 8), (8, 25), (27, 50)):
        # each realization shifted as a whole, which coherence ignores
        noise = rng.normal(size=(100_000, k, 1, n_sim)) \
            + 5.0 * rng.normal(size=(100_000, 1, 1, n_sim))
        coherence = np.asarray(geoml.likelihood._coherence(
            tf.constant(noise)))[:, 0]
        reached = np.mean(coherence >= floor(k, n_sim))
        assert 0.5e-3 <= reached <= 1.5e-3


def test_a_divided_block_reports_its_coherence():
    """Realizations that agree on the pattern inside a block are coherent
    however small the pattern; realizations that each run their own way
    are not, though their mean may straddle; a block wholly on one side
    reports nothing."""
    import tensorflow as tf
    lk = geoml.likelihood
    k, n_sim = 8, 40
    rng = np.random.default_rng(1)
    shift = rng.normal(size=(1, n_sim))
    # a gentle ramp the realizations share, each moved up or down whole
    ramp = np.linspace(-0.1, 0.1, k)[:, None] + 0.01 * shift \
        + 0.01 * rng.normal(size=(k, n_sim))
    noise = 0.3 + rng.normal(size=(k, n_sim)) * 3.0
    noise[0] -= noise[0].mean() + 0.5          # the mean straddles anyway
    above = 5.0 + rng.normal(size=(k, n_sim)) * 0.1
    x = np.concatenate([ramp, noise, above])[:, None, :]   # rows, var, sims
    divided = np.asarray(lk._divided(tf.constant(x), [0.0], 3))[:, 0, 0]
    assert divided[0] > 0.9
    assert 0.0 < divided[1] < geoml.data.blocks._coherence_floor(k, n_sim)
    assert divided[2] == 0.0


def test_a_category_reads_its_coherence_off_its_realizations_rule():
    """Each categorical likelihood hands over every category's field in
    every realization by the rule its realizations pick a category by --
    the rule a mesh set is told."""
    import tensorflow as tf
    from geoml.data.meshsets import _category_fields
    rng = np.random.default_rng(2)
    draws = rng.normal(size=(50, 3, 4))
    for likelihood, rule in (
            (geoml.likelihood.CategoricalGaussianIndicator(3), "largest"),
            (geoml.likelihood.HierarchicalGaussianIndicator(3), "priority")):
        fields = np.asarray(likelihood._category_draws(tf.constant(draws)))
        for r in range(draws.shape[2]):
            np.testing.assert_allclose(
                fields[:, :, r], _category_fields(draws[:, :, r], rule))
    ordered = geoml.likelihood.OrderedGaussianIndicator(3)
    z = rng.normal(size=(50, 1, 4)) * 3.0
    fields = np.asarray(ordered._category_draws(tf.constant(z)))
    bounds = np.asarray(ordered.get_thresholds())[:3]
    # positive in exactly the interval the draw falls in
    held = np.searchsorted(bounds, z[:, 0, :])
    np.testing.assert_array_equal(np.argmax(fields, axis=1), held)
    assert np.all(np.sum(fields > 0, axis=1) == 1)


def test_every_categorical_likelihood_averages_its_realizations_over_a_block():
    """A block's realizations are the means of its sub-blocks', whichever
    categorical likelihood draws them -- the hierarchical and the ordered
    ones handed them over per sub-block, eight rows for every block."""
    import tensorflow as tf
    rng = np.random.default_rng(3)
    n_blocks, n_sub, n_sim = 5, 8, 4
    for likelihood, size in (
            (geoml.likelihood.CategoricalGaussianIndicator(3), 3),
            (geoml.likelihood.HierarchicalGaussianIndicator(3), 3),
            (geoml.likelihood.OrderedGaussianIndicator(3), 1)):
        rows = n_blocks * n_sub
        mu = tf.constant(rng.normal(size=(rows, size)))
        var = tf.constant(rng.uniform(0.1, 1.0, size=(rows, size)))
        sims = tf.constant(rng.normal(size=(rows, size, n_sim)))
        out = likelihood.predict(mu, var, sims, var / 2, n_splits=n_blocks)
        width = out["probability"].shape[1]
        assert out["simulations"].shape == (n_blocks, width, n_sim), likelihood
        points = likelihood.predict(mu, var, sims, var / 2)["simulations"]
        expected = np.asarray(points).reshape(
            n_blocks, n_sub, width, n_sim).mean(axis=1)
        np.testing.assert_allclose(np.asarray(out["simulations"]), expected,
                                   err_msg=type(likelihood).__name__)


def test_the_threshold_follows_the_realizations_and_can_be_named():
    model = _ore_model()
    blocks = _ore_blocks()
    model.predict(blocks, n_sim=40)
    coherence = blocks.variables["au"].divided[1.0].values.to_numpy()
    floor = geoml.data.blocks._coherence_floor(8, 40)
    np.testing.assert_array_equal(blocks.needs_splitting(),
                                  coherence >= max(0.2, floor))
    np.testing.assert_array_equal(blocks.needs_splitting(coherence=0.8),
                                  coherence >= 0.8)
    for wrong in (0.1, 1.5):
        with pytest.raises(ValueError, match="coherence"):
            blocks.needs_splitting(coherence=wrong)
        with pytest.raises(ValueError, match="coherence"):
            geoml.models.refine(model, blocks, coherence=wrong)
    # a store written before the coherence holds 1 where the prediction
    # straddled, and those blocks are marked as they were
    blocks.variables["au"].divided[1.0].values[:] = \
        (coherence > 0).astype(float)
    np.testing.assert_array_equal(blocks.needs_splitting(), coherence > 0)


def _vector_model(seed=1234):
    """Two grades modelled together, so the components carry cut-offs of
    their own -- the shape `block_shares` used to guess wrong about."""
    geoml.set_seed(seed)
    rng = np.random.default_rng(seed)
    xyz = rng.uniform(0, 160, size=[300, 3])
    radius = np.linalg.norm(xyz - np.array([80.0, 80.0, 80.0]), axis=1)
    core = np.exp(-(radius / 30.0) ** 2)

    point = geoml.data.PointData.from_array(xyz)
    point.add_vector_variable(
        "metals", ["zn", "pb"],
        np.stack([4.0 * core + 0.02, 1.5 * core + 0.01], axis=1))
    point.variables["metals"].components["zn"].set_cutoffs([1.0])
    point.variables["metals"].components["pb"].set_cutoffs([0.5])

    ip = geoml.data.inducing.from_kmeans(point, 100, seed=0)
    root = geoml.latent.BasicInput(
        [ip], transform=geoml.transform.Isotropic(30.0))
    gp = geoml.latent.BasicGP(root, size=2, kernel=geoml.kernels.Gaussian())
    model = geoml.models.VGPNetwork(
        point, "metals", geoml.likelihood.MultivariateGaussian(2), gp,
        options=geoml.models.GPOptions(verbose=False, training_samples=10))
    model.train_full(max_iter=30)
    return model


def test_a_vector_variables_components_each_bring_their_own_cutoffs():
    """`divided` is an `_Attribute` on a category and an `OrderedDict` on a
    graded variable, so reaching in for it from outside found the wrong thing
    on a vector variable's components. Each variable reports its own now."""
    model = _vector_model()
    blocks = _ore_blocks()
    model.predict(blocks, n_sim=8)

    shares = blocks.block_shares()
    assert sorted(shares) == ["metals pb @ 0.5", "metals zn @ 1"]
    for values in shares.values():
        assert values.shape == (blocks.n_data,)
        assert np.all((values >= 0.0) & (values <= 1.0))

    # and the whole workflow runs on it, doing exactly what the criterion
    # asked -- which is the invariant, where whether this particular field
    # happens to straddle a cut-off is a property of the fixture
    wanted = blocks.needs_splitting()
    refined = geoml.models.refine(model, blocks, n_sim=8)
    assert refined.is_full()
    assert (refined.n_data > blocks.n_data) == bool(np.any(wanted))


def test_a_vector_part_declaring_other_cutoffs_takes_the_models():
    """A part declaring more cut-offs than the model computed used to fail
    with an unrelated index error, and one declaring fewer lost the model's
    columns without a word."""
    model = _vector_model()
    blocks = _ore_blocks()
    model.data.variables["metals"].copy_to(blocks)
    metals = blocks.variables["metals"]
    metals.components["zn"].set_cutoffs([1.0, 2.0])
    metals.components["pb"].set_cutoffs(None)

    with pytest.warns(UserWarning, match="cut-offs"):
        model.predict(blocks, n_sim=8)

    assert metals.components["zn"].cutoffs == [1.0]
    assert metals.components["pb"].cutoffs == [0.5]
    assert sorted(blocks.block_shares()) == ["metals pb @ 0.5", "metals zn @ 1"]


def test_only_the_named_variables_get_a_say():
    model = _ore_model()
    blocks = _ore_blocks()
    model.predict(blocks, n_sim=8)

    assert list(blocks.block_shares()) == ["au @ 1"]
    assert blocks.block_shares(split_on="au") == blocks.block_shares()
    with pytest.raises(ValueError, match="no variable named"):
        blocks.needs_splitting(split_on="nope")


def test_a_category_is_scored_against_the_best_of_the_others():
    """The rival is the best of the *others*: the runner-up for whoever wins,
    the winner for everybody else. Two categories that tie are each other's
    rival, so both come out at zero -- which is what puts the contact on the
    zero level set instead of a hair to one side of it."""
    prob = np.array([[0.5, 0.3, 0.2],       # one winner
                     [0.4, 0.4, 0.2],       # two tied
                     [1 / 3, 1 / 3, 1 / 3]])  # all tied
    var = np.ones_like(prob)
    skew = geoml.likelihood.CategoricalGaussianIndicator \
        .entropy_and_indicators(prob, var, var)[2].numpy()

    log_p = np.log(prob + 1e-6)
    expected = np.array(
        [[log_p[i, j] - max(log_p[i, k] for k in range(3) if k != j)
          for j in range(3)] for i in range(3)])
    assert np.allclose(skew, expected)

    assert skew[0, 0] > 0 and np.all(skew[0, 1:] < 0)
    assert np.all(skew[1, :2] == 0.0) and skew[1, 2] < 0
    assert np.all(skew[2] == 0.0)


def _rock_model(seed=1234):
    """Two rock types either side of a plane, so there is a contact to find."""
    geoml.set_seed(seed)
    rng = np.random.default_rng(seed)
    xyz = rng.uniform(0, 160, size=[350, 3])
    rock = np.where(xyz[:, 0] + 0.4 * xyz[:, 1] < 110, "granite", "schist")

    point = geoml.data.PointData.from_array(xyz)
    point.add_categorical_variable("rock", measurements=rock)

    ip = geoml.data.inducing.from_kmeans(point, 100, seed=0)
    root = geoml.latent.BasicInput(
        [ip], transform=geoml.transform.Isotropic(40.0))
    gp = geoml.latent.BasicGP(root, size=2, kernel=geoml.kernels.Gaussian())
    model = geoml.models.VGPNetwork(
        point, "rock", geoml.likelihood.CategoricalGaussianIndicator(2), gp,
        options=geoml.models.GPOptions(verbose=False, training_samples=10))
    model.train_full(max_iter=30)
    return model


def test_a_category_splits_a_block_where_its_boundary_runs():
    """`ind_skew` is a category's log-odds against its best rival, so the
    contact is its zero level set and the criterion is the same one a grade
    gets -- with the cut-off fixed at zero and nothing to declare."""
    model = _rock_model()
    blocks = _ore_blocks()
    model.predict(blocks, n_sim=8)

    variable = blocks.variables["rock"]
    # the labels stay bare -- the zero is an artefact of the log-odds, not a
    # number anyone declared, so `rock granite @ 0` would only read as noise.
    # Pinned here so a later tidy-up does not "make it consistent".
    assert sorted(blocks.block_shares()) == ["rock granite", "rock schist"]

    for component in variable.components.values():
        # the same dict a grade keeps, keyed by the one cut-off a category
        # has: zero on `ind_skew`, whose zero level set the contact is
        share = component.proportions[0.0].values.to_numpy()
        assert np.all((share >= 0.0) & (share <= 1.0))
        assert np.any(share >= 1.0 - 1e-12)      # blocks wholly one rock
    # the shares of the two categories account for the whole block
    total = sum(c.proportions[0.0].values.to_numpy()
                for c in variable.components.values())
    assert np.allclose(total, 1.0)

    assert np.any(blocks.needs_splitting())


def test_a_variable_with_components_survives_being_carried_over():
    """`from_variable` builds the components, so carrying has to fill those
    rather than build a second set that would go nowhere."""
    model = _rock_model()
    blocks = _ore_blocks()
    model.predict(blocks, n_sim=8)

    mask = blocks.needs_splitting()
    fine = blocks.split(mask)
    kept = int((~mask).sum())

    assert sorted(fine.variables["rock"].components) == ["granite", "schist"]
    for label, component in fine.variables["rock"].components.items():
        before = blocks.variables["rock"].components[label]
        assert np.allclose(
            component.probability.values.to_numpy()[:kept],
            before.probability.values.to_numpy()[~mask])

    refined = geoml.models.refine(model, blocks, n_sim=8)
    assert refined.is_full()
    assert refined.n_data < blocks.n_data * 8 ** 2 / 4


def test_the_criterion_never_marks_the_finest_blocks():
    model = _ore_model()
    blocks = geoml.data.BlockSet3D([0, 0, 0], [4, 4, 2], [20.0, 20.0, 40.0],
                                   discretization=(2, 2, 2), max_levels=1)
    refined = geoml.models.refine(model, blocks, n_sim=8)

    assert np.all(refined.level <= refined.max_levels)
    assert not np.any(refined.needs_splitting()[
        refined.level >= refined.max_levels])


# --------------------------------------------------------------------------- #
# reporting on blocks of more than one size
# --------------------------------------------------------------------------- #
def _graded(blocks, values):
    blocks.add_continuous_variable("g")
    blocks.variables["g"].prediction.values[:] = values
    blocks.variables["g"].allocate_simulations(1)
    blocks.variables["g"].simulations[:, :] = np.asarray(values)[:, None]
    return blocks


def test_the_tonnage_counts_every_block_at_its_own_size():
    """Splitting a block into eight and giving each an eighth of the volume
    has to leave the curve where it was."""
    from geoml.plots import prepare

    blocks = _blockset()
    grade = np.linspace(0.2, 4.0, blocks.n_data)
    _graded(blocks, grade)
    cutoffs = np.linspace(0.3, 3.8, 8)
    before = prepare.grade_tonnage(blocks, "g", cutoffs=cutoffs, density=2.7)

    fine = blocks.split(np.ones(blocks.n_data, dtype=bool), carry=False)
    _graded(fine, np.repeat(grade, 8))
    after = prepare.grade_tonnage(fine, "g", cutoffs=cutoffs, density=2.7)

    assert np.allclose(after["tonnage"], before["tonnage"])
    assert np.allclose(after["grade"], before["grade"], equal_nan=True)
    assert after["extent"] == "mass"


def test_a_half_refined_model_reports_the_same_tonnage():
    from geoml.plots import prepare

    blocks = _blockset()
    grade = np.linspace(0.2, 4.0, blocks.n_data)
    _graded(blocks, grade)
    cutoffs = np.linspace(0.3, 3.8, 8)
    before = prepare.grade_tonnage(blocks, "g", cutoffs=cutoffs)

    mask = np.asarray(blocks.coordinates)[:, 0] < 60.0
    mixed = blocks.split(mask, carry=False)
    _graded(mixed, np.concatenate([grade[~mask], np.repeat(grade[mask], 8)]))

    after = prepare.grade_tonnage(mixed, "g", cutoffs=cutoffs)
    assert np.allclose(after["tonnage"], before["tonnage"])
    assert after["extent"] == "volume"


def test_the_export_is_one_welded_hexahedron_per_block():
    blocks = _blockset().split([0])
    _graded(blocks, np.arange(blocks.n_data, dtype=float))
    blocks.add_metadata("domain", np.arange(blocks.n_data) % 2)
    mesh = blocks.as_pyvista()

    assert mesh.n_cells == blocks.n_data
    # welded: eight corners a block would be 8 * n_data points
    assert mesh.n_points < 8 * blocks.n_data
    assert "g - prediction" in mesh.cell_data
    assert "domain" in mesh.cell_data
    assert np.allclose(mesh.cell_data["g - prediction"],
                       np.arange(blocks.n_data))
    assert np.isclose(mesh.volume, blocks.block_volume.sum())


def _sphere(blocks, centre=(80.0, 80.0, 80.0), radius=60.0):
    return 60.0 - np.linalg.norm(
        np.asarray(blocks.coordinates) - np.array(centre), axis=1)


def test_a_contour_over_mixed_blocks_agrees_with_marching_cubes():
    start, n, step = [0, 0, 0], [16, 16, 16], [10.0, 10.0, 10.0]
    blocks = geoml.data.BlockSet3D(start, n, step, max_levels=2)
    _graded(blocks, _sphere(blocks))
    surface = blocks.get_contour("g", 0.0)

    grid = geoml.data.Grid3D(start=start, n=n, step=step)
    grid.add_continuous_variable("f")
    grid.variables["f"].prediction.values[:] = 60.0 - np.linalg.norm(
        np.asarray(grid.coordinates) - np.array([80.0, 80.0, 80.0]), axis=1)
    reference = grid.variables["f"].prediction.get_contour(0.0)

    assert isinstance(surface, geoml.data.Solid3D)
    assert surface.closed
    # two different algorithms over the same field, so close rather than equal
    assert abs(surface.area / reference.area - 1) < 0.05


def test_refining_away_from_a_surface_leaves_it_alone():
    """The blocks the surface passes through are unchanged, so the surface is
    too -- which is the whole argument for carrying the rest coarsely."""
    start, n, step = [0, 0, 0], [16, 16, 16], [10.0, 10.0, 10.0]
    blocks = geoml.data.BlockSet3D(start, n, step, max_levels=2)
    _graded(blocks, _sphere(blocks))
    before = blocks.get_contour("g", 0.0)

    far = np.abs(_sphere(blocks)) > 50.0
    fine = blocks.split(far, carry=False)
    _graded(fine, _sphere(fine))
    after = fine.get_contour("g", 0.0)

    assert fine.n_data > blocks.n_data
    assert np.isclose(after.area, before.area)


def test_a_contour_over_blocks_refined_at_the_surface_is_closed():
    """The case the whole feature produces: `refine` cuts exactly the blocks
    that straddle, so the coarse/fine interfaces sit right where the surface
    runs. Contoured naively that tears the surface open along every one of
    them -- a third of the area went missing before the mesh was cut down."""
    start, n, step = [0, 0, 0], [8, 8, 8], [20.0, 20.0, 20.0]
    blocks = geoml.data.BlockSet3D(start, n, step, max_levels=2)
    field = _sphere(blocks, centre=(80.0, 80.0, 80.0), radius=55.0)
    _graded(blocks, field)

    # cut precisely what the surface passes through, and nothing more
    straddle = np.abs(field) < np.linalg.norm(blocks.block_size, axis=1) / 2
    for _ in range(2):
        blocks = blocks.split(straddle & (blocks.level < blocks.max_levels),
                              carry=False)
        _graded(blocks, _sphere(blocks, radius=55.0))
        field = _sphere(blocks, radius=55.0)
        straddle = np.abs(field) < np.linalg.norm(blocks.block_size, axis=1) / 2

    assert len(np.unique(blocks.level)) > 1, "no mixed sizes, nothing to test"
    surface = blocks.get_contour("g", 0.0)

    assert isinstance(surface, geoml.data.Solid3D)
    assert surface.closed

    # and it is the surface the finest size throughout would have drawn
    fine = geoml.data.BlockSet3D(start, [k * 4 for k in n],
                                 [s / 4 for s in step], max_levels=0)
    _graded(fine, _sphere(fine, radius=55.0))
    assert abs(surface.area / fine.get_contour("g", 0.0).area - 1) < 0.02


def test_cutting_the_mesh_for_a_contour_keeps_each_block_estimate():
    """A child is its parent's value plus what the corners say about the shape
    across it, and that correction cancels over the children -- so the mesh a
    contour is drawn on holds the same metal as the model it came from."""
    blocks = _blockset(max_levels=2)
    rng = np.random.default_rng(7)
    grade = rng.uniform(0.5, 4.0, blocks.n_data)
    _graded(blocks, grade)

    for supersample in (0, 1):
        origin, size, step, values = blocks._cut_to_contour(
            grade, 2.0, supersample=supersample)
        assert origin is not None

        volume = np.prod(size * step, axis=1)
        assert np.isclose((values * volume).sum(),
                          (grade * blocks.block_volume).sum())
        assert np.isclose(volume.sum(), blocks.block_volume.sum())


def test_supersampling_cuts_the_mesh_below_the_model_but_not_the_model():
    """The lattice a contour is drawn on may go finer than any block that was
    ever predicted -- the reconstruction gets rounder, and it costs nothing but
    mesh."""
    blocks = _blockset(max_levels=1)
    _graded(blocks, _sphere(blocks, centre=(80.0, 80.0, 40.0), radius=45.0))
    finest = blocks.block_size.min()

    plain = blocks._cut_to_contour(
        np.asarray(blocks.variables["g"].prediction.values), 0.0,
        supersample=0)
    deeper = blocks._cut_to_contour(
        np.asarray(blocks.variables["g"].prediction.values), 0.0,
        supersample=1)

    assert np.isclose(np.prod(plain[1] * plain[2], axis=1).min() ** (1 / 3),
                      finest, rtol=0.5)
    # the finer lattice reaches below anything the model carries
    assert (deeper[1] * deeper[2]).min() < finest
    assert len(deeper[0]) > len(plain[0])
    # and the model itself is untouched by either
    assert blocks.n_data == int(np.prod(N))
    assert blocks.get_contour("g", 0.0, supersample=2).area > 0


def _model_blocks(max_levels=2):
    """Eight 20 m blocks an axis, so the box runs -10 to 150."""
    return geoml.data.BlockSet3D([0, 0, 0], [8, 8, 8], [20.0, 20.0, 20.0],
                                 max_levels=max_levels)


def _ramp(z0=40.0, slope=0.4, lo=-30.0, hi=170.0):
    """A tilted plane reaching across the model, so it cuts many blocks."""
    xy = np.array([[lo, lo], [hi, lo], [hi, hi], [lo, hi]])
    points = np.column_stack([xy, z0 + slope * (xy[:, 0] - lo)])
    triangles = np.array([[0, 1, 2], [0, 2, 3]])
    return geoml.data.Surface3D(
        points, triangles, geoml.math.geometry.vertex_normals(points, triangles))


def _body(bounds=(38.0, 102.0, 38.0, 102.0, 38.0, 102.0)):
    """A watertight box whose walls fall *between* sub-block centres. On a
    block boundary nothing would straddle, and `crossed_by` would rightly mark
    nothing at all."""
    import pyvista as pv
    mesh = pv.Box(bounds=bounds).triangulate()
    points = np.asarray(mesh.points, dtype=float)
    triangles = mesh.faces.reshape(-1, 4)[:, 1:]
    return geoml.data.Solid3D(
        points, triangles, geoml.math.geometry.vertex_normals(points, triangles))


def test_a_sheet_marks_the_blocks_it_runs_through():
    """The question `needs_splitting` asks of a cut-off, asked of geometry: a
    block the surface passes through holds two answers whatever is predicted
    into it."""
    blocks = _model_blocks()
    sheet = _ramp()
    crossed = blocks.crossed_by(sheet)

    assert crossed.any() and not crossed.all()

    # what it marked really does straddle, and what it left alone does not
    blocks.assign_from_surface(sheet, "side", fraction="below")
    share = np.asarray(blocks.get_metadata("below"))
    assert np.all((share[crossed] > 0) & (share[crossed] < 1))
    assert np.all((share[~crossed] == 0) | (share[~crossed] == 1))

    # and cutting them leaves the model tiling its box exactly
    cut = blocks.split(crossed)
    assert cut.n_data > blocks.n_data
    assert cut.is_full()
    assert np.isclose(cut.block_volume.sum(), blocks.block_volume.sum())


def test_a_body_marks_the_blocks_on_its_wall():
    blocks = _model_blocks(max_levels=1)
    body = _body()
    crossed = blocks.crossed_by(body)

    blocks.assign_from_solid(body, "domain", fraction="inside")
    share = np.asarray(blocks.get_metadata("inside"))
    assert crossed.any()
    assert np.all((share[crossed] > 0) & (share[crossed] < 1))
    # a block wholly inside the body is not on its wall and is left alone
    assert np.any(share == 1.0) and not np.any(crossed & (share == 1.0))


def test_a_mesh_with_no_sides_is_refused():
    blocks = _model_blocks()
    body = _body()
    neither = geoml.data.Mesh3D(np.asarray(body.coordinates),
                                np.asarray(body.triangles),
                                np.asarray(body.normals))
    with pytest.raises(geoml.data.MeshTypeError, match="no sides"):
        blocks.crossed_by(neither)


def test_refining_at_a_mesh_needs_no_model():
    """`crossed_by` is geometry, so the loop against `split` refines a block
    model before anything has been predicted into it."""
    blocks = _model_blocks()
    sheet = _ramp()
    coarse = blocks.n_data

    while True:
        mask = blocks.crossed_by(sheet)
        if not np.any(mask):
            break
        blocks = blocks.split(mask, carry=False)

    assert blocks.n_data > coarse
    assert blocks.is_full()
    assert blocks.level.max() == blocks.max_levels
    # ground away from the sheet is still carried coarsely, which is the point
    assert np.any(blocks.level == 0)
    assert blocks.n_data < (8 * 4) ** 3


def test_refine_never_visits_the_ground_it_was_not_asked_about():
    """A filter is what excludes ground from a model that cannot be subsetted.
    Blocks left out are never predicted at any pass, and never cut either --
    they hold nothing to decide and draw no surface."""
    model = _model()
    # trained until the prediction reaches the cut-off, which is what a
    # block is divided by; four iterations leave it near the prior's mean
    model.train_full(max_iter=60)
    model.data.variables["y"].set_cutoffs([0.5])
    blocks = geoml.data.BlockSet3D([0, 0, 0], [8, 8, 8], [20.0, 20.0, 20.0],
                                   max_levels=2)
    wanted = np.asarray(blocks.coordinates)[:, 0] < 80.0

    refined = geoml.models.refine(model, blocks, n_sim=6, where=wanted)
    values = np.asarray(refined.variables["y"].prediction.values)
    inside = np.asarray(refined.coordinates)[:, 0] < 80.0

    assert np.all(np.isnan(values[~inside])), "predicted what it was not asked"
    assert np.any(np.isfinite(values[inside]))
    # the excluded half was never cut, so it is still the coarse blocks it was
    assert np.all(refined.level[~inside] == 0)
    assert refined.is_full()

    # and a filtered model is cheaper than the same model unfiltered
    whole = geoml.models.refine(
        model,
        geoml.data.BlockSet3D([0, 0, 0], [8, 8, 8], [20.0, 20.0, 20.0],
                              max_levels=2),
        n_sim=6)
    assert refined.n_data < whole.n_data


def test_a_location_is_found_in_the_block_that_holds_it():
    """Point location on the lattice: one searchsorted a level, and the
    coordinates of the block found must contain the point."""
    blocks = _model_blocks().split([0, 5, 17])
    blocks = blocks.split(np.flatnonzero(blocks.level == 1)[:4])

    rng = np.random.default_rng(0)
    xyz = rng.uniform(-9.0, 149.0, size=[300, 3])
    found = blocks.index_data(geoml.data.PointData.from_array(xyz))

    assert np.all(found >= 0), "every point is inside the box"
    low = np.asarray(blocks.coordinates) - blocks.block_size / 2
    high = low + blocks.block_size
    assert np.all(xyz >= low[found]) and np.all(xyz < high[found])

    # and outside the box is -1 rather than a wrong answer
    outside = geoml.data.PointData.from_array(
        np.array([[-50.0, 0, 0], [0, 500.0, 0], [0, 0, -200.0]]))
    assert np.all(blocks.index_data(outside) == -1)


def test_measurements_aggregate_into_the_blocks_that_hold_them():
    blocks = _model_blocks().split([0])
    rng = np.random.default_rng(1)
    xyz = rng.uniform(-9.0, 149.0, size=[400, 3])
    points = geoml.data.PointData.from_array(xyz)
    points.add_continuous_variable("g", xyz[:, 0])
    points.add_categorical_variable(
        "rock", np.where(xyz[:, 2] > 70, "waste", "ore"))

    blocks.aggregate(points)

    held = blocks.index_data(points)
    mean = np.asarray(blocks.variables["g"].measurements.values)
    for b in np.unique(held):
        assert np.isclose(mean[b], xyz[held == b, 0].mean())
    # a block nothing fell in has nothing to report
    empty = np.setdiff1d(np.arange(blocks.n_data), held)
    assert np.all(np.isnan(mean[empty]))
    assert "rock" in blocks.variables


def test_group_undoes_split_exactly():
    blocks = _model_blocks()
    _graded(blocks, np.arange(blocks.n_data, dtype=float))
    blocks.add_metadata("domain", np.arange(blocks.n_data) % 3)
    before = blocks.n_data

    cut = blocks.split([0, 1, 2])
    back = cut.group(np.flatnonzero(cut.level == 1))

    assert back.n_data == before
    assert back.is_full()
    assert np.isclose(back.block_volume.sum(), blocks.block_volume.sum())
    assert np.array_equal(np.sort(back.level), np.sort(blocks.level))

    # the three regrouped blocks are on new ground and hold nothing; the rest
    # never moved, so what they held still stands
    values = np.asarray(back.variables["g"].prediction.values)
    assert np.count_nonzero(back.unpredicted()) == 3
    assert np.all(np.isnan(values[back.unpredicted()]))
    assert np.all(np.isfinite(values[~back.unpredicted()]))
    # metadata describes the ground, so it survives the change of support
    assert not np.any(np.isnan(np.asarray(back.get_metadata("domain"),
                                          dtype=float)))


def test_group_refuses_a_family_that_is_not_all_there():
    """A partial family averages over children that are not there, which is
    the mass-conservation error the lattice exists to prevent."""
    cut = _model_blocks().split([0, 1])
    children = np.flatnonzero(cut.level == 1)

    with pytest.raises(ValueError, match="whole families"):
        cut.group(children[:5])
    with pytest.raises(ValueError, match="coarsest level"):
        cut.group(np.flatnonzero(cut.level == 0)[:1])


def test_a_stored_column_can_be_the_filter():
    model = _model()
    blocks = _model_blocks()
    blocks.add_metadata(
        "wanted", np.asarray(blocks.coordinates)[:, 0] < 80.0)

    refined = geoml.models.refine(model, blocks, n_sim=4, where="wanted")
    values = np.asarray(refined.variables["y"].prediction.values)
    outside = np.asarray(refined.coordinates)[:, 0] >= 80.0
    assert np.all(np.isnan(values[outside]))


def test_a_block_model_refuses_to_be_subsetted():
    """It is structurally complete by design. `PointData`'s subsetting would
    hand back a plain `PointData` -- no origin, no level, no size -- which
    looks usable and cannot report a tonnage."""
    blocks = _blockset().split([0])
    _graded(blocks, np.arange(blocks.n_data, dtype=float))

    for call in (lambda: blocks[np.arange(3)],
                 lambda: blocks[blocks.level == 0],
                 lambda: blocks.subset_region([0, 0, 0], [80, 80, 40])):
        with pytest.raises(TypeError, match="structurally complete"):
            call()

    # the ways out the message names all still work
    assert "_X" in blocks.as_data_frame().columns
    assert blocks.as_pyvista().n_cells == blocks.n_data


def _brute_unbalanced(blocks, gap=1):
    """Every base cell painted with its block's level, then a look just outside
    each face. Exact, and unaffordable on anything real -- which is the whole
    reason `unbalanced` does not work this way."""
    lvl = np.full(tuple(blocks.lattice_shape), -1, dtype=np.int16)
    for o, s, l in zip(blocks._origin, blocks._size, blocks.level):
        lvl[o[0]:o[0] + s[0], o[1]:o[1] + s[1], o[2]:o[2] + s[2]] = l
    out = np.zeros(blocks.n_data, dtype=bool)
    for i, (o, s, l) in enumerate(zip(blocks._origin, blocks._size,
                                      blocks.level)):
        best = -1
        for axis in range(3):
            for side in (-1, 1):
                j = o[axis] - 1 if side < 0 else o[axis] + s[axis]
                if j < 0 or j >= blocks.lattice_shape[axis]:
                    continue
                cut = [slice(o[a], o[a] + s[a]) for a in range(3)]
                cut[axis] = slice(j, j + 1)
                best = max(best, int(lvl[tuple(cut)].max()))
        out[i] = (best - l) > gap
    return out & (blocks.level < blocks.max_levels)


@pytest.mark.parametrize("n,discretization,max_levels", [
    ([8, 8, 8], (2, 2, 2), 2),
    ([6, 6, 6], (2, 2, 2), 3),
    ([8, 8, 6], (2, 2, 1), 2),
    ([6, 6, 6], (3, 3, 3), 2),
    ([6, 6, 4], (4, 2, 2), 2),
])
def test_an_uneven_jump_is_found_without_painting_the_lattice(
        n, discretization, max_levels):
    """`unbalanced` asks from the fine side and reads sorted tables, never an
    array the shape of the base lattice. It must find exactly what painting
    that lattice would have found."""
    rng = np.random.default_rng(3)
    blocks = geoml.data.BlockSet3D([0, 0, 0], n, [20.0, 20.0, 20.0],
                                   discretization=discretization,
                                   max_levels=max_levels)
    # refine unevenly, so jumps of every size occur
    for _ in range(max_levels):
        pick = ((np.abs(_sphere(blocks, centre=(60.0, 60.0, 60.0))) < 25.0)
                & (blocks.level < blocks.max_levels)
                & (rng.random(blocks.n_data) < 0.7))
        if not np.any(pick):
            break
        blocks = blocks.split(pick, carry=False)

    assert np.array_equal(blocks.unbalanced(), _brute_unbalanced(blocks))


def test_refining_levels_the_jumps_it_makes():
    """A block whose own sub-blocks agree is never marked by the criterion,
    but a neighbour cut twice over says the field turns sharply nearby."""
    model = _model()
    blocks = geoml.data.BlockSet3D([0, 0, 0], [8, 8, 8], [20.0, 20.0, 20.0],
                                   max_levels=2)
    model.data.variables["y"].set_cutoffs([0.5])
    refined = geoml.models.refine(model, blocks, n_sim=6)

    assert not np.any(refined.unbalanced())
    assert refined.is_full()


def test_a_component_of_a_vector_variable_can_be_contoured():
    """Only the components of a composition hold a grade, so naming one has to
    work -- the variable itself has nothing to draw a surface through."""
    model = _vector_model()
    blocks = geoml.data.BlockSet3D([0, 0, 0], [8, 8, 8], [20.0, 20.0, 20.0],
                                   discretization=(2, 2, 2), max_levels=1)
    model.predict(blocks, n_sim=6)

    grade = blocks.variables["metals"].components["zn"] \
        .prediction.values.to_numpy()
    middle = float(np.nanmean(grade))

    surface = blocks.get_contour("zn", middle)
    assert isinstance(surface, geoml.data.Mesh3D)
    assert len(surface.triangles) > 0

    # and naming the variable it belongs to says which parts to ask for
    with pytest.raises(ValueError, match="made of components"):
        blocks.get_contour("metals", middle)
    with pytest.raises(ValueError, match="no variable or component named"):
        blocks.get_contour("nickel", middle)


def test_a_contour_is_named_by_its_path():
    """The tree path names the column outright -- `metals/zn` the component,
    `metals/zn/prediction` the column itself -- and the bare component name
    stays as sugar over the same tree."""
    model = _vector_model()
    blocks = geoml.data.BlockSet3D([0, 0, 0], [8, 8, 8], [20.0, 20.0, 20.0],
                                   discretization=(2, 2, 2), max_levels=1)
    model.predict(blocks, n_sim=6)
    middle = float(np.nanmean(blocks.values("metals/zn/prediction")))

    by_name = blocks.get_contour("zn", middle)
    by_path = blocks.get_contour("metals/zn", middle)
    by_column = blocks.get_contour("metals/zn/prediction", middle)

    assert np.allclose(by_path.coordinates, by_name.coordinates)
    assert np.allclose(by_column.coordinates, by_name.coordinates)


def test_a_name_in_two_places_needs_its_path():
    """The bare-name sugar only works while the name is unique; a component
    held by two variables has to be reached by its full path."""
    blocks = _blockset()
    blocks.add_vector_variable("a", labels=["zn", "pb"])
    blocks.add_vector_variable("b", labels=["zn", "cu"])

    with pytest.raises(ValueError, match="more than one place"):
        blocks.get_contour("zn", 0.5)
    # the full path never is ambiguous; nothing is written yet, but the
    # complaint must be about that, not about the name
    with pytest.raises(ValueError) as err:
        blocks.get_contour("a/zn/prediction", 0.5)
    assert "more than one place" not in str(err.value)


def test_a_contour_says_when_there_is_nothing_to_draw():
    blocks = _blockset()
    _graded(blocks, np.linspace(0.0, 1.0, blocks.n_data))

    with pytest.raises(ValueError, match="no surface at"):
        blocks.get_contour("g", 99.0)
    with pytest.raises(ValueError, match="no variable or component named"):
        blocks.get_contour("nope", 0.5)
    with pytest.raises(ValueError, match="nothing under"):
        blocks.get_contour("g/measurements", 0.5)


def test_it_refuses_a_lattice_it_cannot_count_in():
    with pytest.raises(ValueError, match="max_levels"):
        geoml.data.BlockSet3D(START, N, STEP, max_levels=-1)
    with pytest.raises(ValueError, match="three positive numbers"):
        geoml.data.BlockSet3D(START, N, STEP, discretization=(2, 2))
    with pytest.raises(ValueError, match="three numbers each"):
        geoml.data.BlockSet3D([0, 0], N, STEP)


def _ball_blocks(centre):
    """A cubic model graded by distance to `centre`, negated so 'above' is
    the inside of a ball."""
    blocks = geoml.data.BlockSet3D([0, 0, 0], [8, 8, 8], [20.0, 20.0, 20.0],
                                   discretization=(2, 2, 2), max_levels=1)
    radius = np.linalg.norm(np.asarray(blocks.coordinates)
                            - np.asarray([centre]), axis=1)
    return _graded(blocks, -radius)


def test_a_contour_running_out_of_the_model_can_close():
    """A shell reaching the box edge is open there; `close=` mirrors ghost
    cells beyond the boundary so it shuts against the box, as on a grid."""
    blocks = _ball_blocks([10.0, 80.0, 80.0])

    open_shell = blocks.get_contour("g", -50.0)
    closed = blocks.get_contour("g", -50.0, close="above")

    assert not open_shell.closed
    assert isinstance(closed, geoml.data.Solid3D)
    assert closed.volume > 0


def test_closing_leaves_an_interior_shell_alone():
    blocks = _ball_blocks([80.0, 80.0, 80.0])

    plain = blocks.get_contour("g", -50.0)
    closed = blocks.get_contour("g", -50.0, close="above")

    assert isinstance(plain, geoml.data.Solid3D)
    assert np.isclose(closed.volume, plain.volume, rtol=0.01)


def test_a_closed_contour_survives_a_refined_boundary():
    """The ghosts mirror whatever sizes the boundary blocks ended at, so a
    split along the box face must not tear the closing cap."""
    centre = np.array([10.0, 80.0, 80.0])
    blocks = _ball_blocks(centre)

    crossed = blocks.variables["g"].prediction.values.to_numpy() > -50.0
    touched = np.zeros(blocks.n_data, dtype=bool)
    touched[np.where(crossed)[0][:6]] = True
    fine = blocks.split(touched)
    radius = np.linalg.norm(np.asarray(fine.coordinates) - centre[None],
                            axis=1)
    fine.variables["g"].prediction.values[:] = -radius

    closed = fine.get_contour("g", -50.0, close="above")
    assert isinstance(closed, geoml.data.Solid3D)


@pytest.mark.parametrize("centre", [[10.0, 80.0, 80.0],    # one face
                                    [10.0, 10.0, 80.0],    # a box edge
                                    [10.0, 10.0, 10.0]])   # a box corner
def test_closing_below_the_value_is_a_body_too(centre):
    """`close="below"` keeps the region under the value, which on most
    models touches every face -- so unlike a grade shell its cap runs the
    length of all twelve box edges. The ghost shell needs its diagonals
    there: with face ghosts alone the cap reached the shell's own edge and
    stopped, and what came back was a sheet slit along every one of them.
    """
    blocks = _ball_blocks(centre)

    closed = blocks.get_contour("g", -50.0, close="below")

    assert isinstance(closed, geoml.data.Solid3D)
    assert closed.volume > 0


@pytest.mark.parametrize("supersample", [0, 1, 2])
@pytest.mark.parametrize("side", ["above", "below"])
def test_a_closed_contour_is_a_body_at_every_resolution(side, supersample):
    """The cap is drawn on whichever lattice the mesh is cut to, so how far
    the mesh is supersampled must not decide whether it shuts."""
    blocks = _ball_blocks([10.0, 10.0, 80.0])

    closed = blocks.get_contour("g", -50.0, close=side,
                                supersample=supersample)

    assert isinstance(closed, geoml.data.Solid3D)


@pytest.mark.parametrize("centre", [[75.0, 75.0, 75.0],    # interior
                                    [-5.0, 75.0, 75.0],    # meets a face
                                    [-5.0, -5.0, -5.0]])   # meets a corner
def test_a_closed_contour_is_capped_on_the_box_face(centre):
    """The cap is the box face: the ghosts carry the field on past the box
    and the box cuts the body off. One shared constant far past the data
    once put the cap against the boundary block's own centre instead, half
    a block short, which cut a grade shell back on the side it was kept and
    let its complement out on the other: measured against Monte Carlo,
    `close="above"` read -6.3% where a ball meets a face and -20.0% at a
    corner. Both sides now agree with the volume to about a percent.
    """
    blocks = geoml.data.BlockSet3D([0, 0, 0], [16, 16, 16], [10.0] * 3,
                                   discretization=(2, 2, 2), max_levels=1)
    radius = 45.0
    values = radius - np.linalg.norm(
        np.asarray(blocks.coordinates) - np.asarray([centre]), axis=1)
    _graded(blocks, values)

    low = np.ravel(blocks.bounding_box.min)
    high = np.ravel(blocks.bounding_box.max)
    box = float(np.prod(high - low))
    # the ball clipped to the box, by Monte Carlo -- an analytic cap volume
    # would only cover the ball meeting one face square on
    sample = np.random.default_rng(0).uniform(low, high, size=(400000, 3))
    inside = np.linalg.norm(sample - np.asarray(centre), axis=1) < radius
    exact = inside.mean() * box

    # supersample pinned to the level the 3% tolerance was measured at;
    # the default of 0 loosens the corner case past it
    above = blocks.get_contour("g", 0.0, close="above", supersample=1)
    below = blocks.get_contour("g", 0.0, close="below", supersample=1)

    assert isinstance(above, geoml.data.Solid3D)
    assert isinstance(below, geoml.data.Solid3D)
    assert above.volume == pytest.approx(exact, rel=0.03)
    assert below.volume == pytest.approx(box - exact, rel=0.03)


def test_a_closed_contour_meets_the_box_in_the_box_faces():
    """Where a closed body meets the box, its faces, edges and corners are
    the box's own. A field rising with height, cut between two layers of
    blocks, keeps exactly the part of the box above the level, and the two
    sides tile the box. The cap painted onto the faces before, by ghosts
    holding each block's reflection about the level, put every face point
    of a kept block at the level and rounded the body's edges on the box by
    about half a boundary block."""
    blocks = geoml.data.BlockSet3D([0, 0, 0], [6, 5, 4], [10.0] * 3,
                                   discretization=(2, 2, 2), max_levels=1)
    _graded(blocks, np.asarray(blocks.coordinates)[:, 2])
    low = np.ravel(blocks.bounding_box.min)
    high = np.ravel(blocks.bounding_box.max)
    area = float(np.prod(high[:2] - low[:2]))
    # the corners read the height itself from 5 m to 25 m; nearer the top
    # and bottom faces the ghosts, copies of the blocks, flatten the field
    level = 13.0

    above = blocks.get_contour("g", level, close="above")
    below = blocks.get_contour("g", level, close="below")

    assert above.volume == pytest.approx(area * (high[2] - level), rel=1e-6)
    assert below.volume == pytest.approx(area * (level - low[2]), rel=1e-6)
    for body, top in ((above, high[2]), (below, level)):
        assert np.ravel(body.bounding_box.min)[:2] == pytest.approx(low[:2])
        assert np.ravel(body.bounding_box.max) == pytest.approx(
            [high[0], high[1], top])


def test_a_surface_pinching_at_a_corner_is_still_a_body():
    """Where the level set passes exactly through a cell corner it pinches
    to a point, and VTK writes out the zero-area triangles of that marching
    cubes case anyway. They bound nothing, but each makes an edge appear
    twice the same way round, so the surface used to be classed
    inconsistently wound -- a `Mesh3D` where every triangle with any area
    agreed. This geometry produced 28 of them.
    """
    blocks = _ball_blocks([10.0, 80.0, 80.0])

    closed = blocks.get_contour("g", -50.0, close="above", supersample=0)

    assert isinstance(closed, geoml.data.Solid3D)
    assert closed.volume > 0


def _thin_top_layer():
    """A field rising to the top, noisy, contoured near its top: a ragged
    layer against the top face, whose underside meets the closing cap
    edge-on along a lattice edge. Seed 124 of a search over small random
    models (2026-09-13), where one trial in fifty came out this way; the
    Assen block model's FeO_total at 0.7 did the same at scale."""
    rng = np.random.default_rng(124)
    n = [int(rng.integers(3, 6)), int(rng.integers(3, 6)),
         int(rng.integers(2, 4))]
    blocks = geoml.data.BlockSet3D([0, 0, 0], n, [10.0, 10.0, 10.0],
                                   discretization=(2, 2, 2), max_levels=1)
    if rng.random() < 0.7:
        blocks = blocks.split(np.flatnonzero(rng.random(blocks.n_data) < 0.5))
    z = np.asarray(blocks.coordinates)[:, 2]
    values = z / (10.0 * n[2]) + 0.15 * rng.standard_normal(blocks.n_data)
    rng.random()  # the side the search drew, which came out "above"
    level = float(np.quantile(values, rng.uniform(0.7, 0.97)))
    return _graded(blocks, values), values, level


def test_a_contour_meeting_its_cap_edge_on_is_still_a_body():
    """Four triangles shared one edge where the underside of the kept layer
    met the cap, which no winding repair settles, so a mesh set retried the
    level a hair either side -- thirteen contours, twenty minutes a shell on
    the Tom v6 model, and a failure where none closed. The edge is split
    instead: the layer and the cap touch rather than share it."""
    blocks, values, level = _thin_top_layer()

    closed = blocks.get_contour("g", level, close="above")
    assert isinstance(closed, geoml.data.Solid3D)

    import geoml.data.meshsets as msm
    shell, nudge = msm._shell(blocks, values, level, "above", 0, "g")
    assert nudge == 0.0
    # and it is the body its neighbours say it is: between the ones a
    # ten-thousandth of the span either side. The retry it replaces landed
    # a billionth higher, on a body 1.1% smaller than both
    span = float(values.max() - values.min())
    lower = blocks.get_contour("g", level - 1e-4 * span, close="above")
    higher = blocks.get_contour("g", level + 1e-4 * span, close="above")
    assert higher.volume <= shell.volume <= lower.volume


def _every_fourth(xyz):
    """Every fourth row: on this lattice, two walls of blocks one thick."""
    return np.arange(len(xyz)) % 4 == 0


def _above_100(xyz):
    return xyz[:, 2] > 100.0


def _ball_with_holes(centre, unpredicted):
    """`_ball_blocks` with the blocks `unpredicted` picks holding no value."""
    blocks = _ball_blocks(centre)
    values = np.array(blocks.values("g/prediction"), dtype=float)
    values[unpredicted(np.asarray(blocks.coordinates))] = np.nan
    blocks.variables["g"].prediction.values[:] = values
    return blocks


@pytest.mark.parametrize("close", [False, "above"])
@pytest.mark.parametrize("unpredicted", [_every_fourth, _above_100])
def test_a_contour_puts_no_vertex_where_nothing_was_predicted(unpredicted,
                                                             close):
    """Flying edges places a crossing between a value and none at NaN: with
    every fourth block of this model unpredicted, 138 of the contour's 548
    vertices were NaN, and it still came back a Solid3D, of NaN volume."""
    blocks = _ball_with_holes([80.0, 80.0, 80.0], unpredicted)

    surface = blocks.get_contour("g", -50.0, close=close)

    assert np.all(np.isfinite(np.asarray(surface.coordinates)))


@pytest.mark.parametrize("close", [False, "above"])
def test_a_contour_reads_across_a_valueless_block_between_valued_ones(close):
    """A block holding no value, every corner of which a valued block shares,
    is read across from those corners, as the welded mesh reads any
    hexahedron: a wall of such blocks through its middle leaves the ball a
    body, 3.9% smaller, the corners along the wall reading the blocks on
    one side of it only."""
    whole = _ball_blocks([80.0, 80.0, 80.0]).get_contour("g", -50.0)

    holed = _ball_with_holes([80.0, 80.0, 80.0], _every_fourth).get_contour(
        "g", -50.0, close=close)

    assert isinstance(holed, geoml.data.Solid3D)
    assert holed.volume == pytest.approx(whole.volume, rel=0.05)


def test_a_contour_stops_where_the_prediction_does():
    """Ground holding no value has no level to draw. An open contour ends
    at it, as it ends at the box, and a closed one closes against it, within
    a hundredth of a cell of the last corner a valued block has."""
    import pyvista as pv
    centre = [80.0, 80.0, 80.0]
    blocks = _ball_with_holes(centre, _above_100)
    xyz = np.asarray(blocks.coordinates)
    holes = _above_100(xyz)
    # the box starts half a block below the first centre, so the ground
    # left out starts at 110, not 100
    face = float(np.min(xyz[holes, 2]
                        - 0.5 * np.asarray(blocks.block_size)[holes, 2]))

    open_shell = blocks.get_contour("g", -50.0)
    closed = blocks.get_contour("g", -50.0, close="above")

    assert not open_shell.closed
    assert np.max(np.asarray(open_shell.coordinates)[:, 2]) <= face + 1e-6
    assert isinstance(closed, geoml.data.Solid3D)
    assert np.max(np.asarray(closed.coordinates)[:, 2]) <= face + 0.1
    # below that face it is the ball the whole model draws
    whole = _ball_blocks(centre).get_contour("g", -50.0, close="above")
    low = np.ravel(blocks.bounding_box.min)
    high = np.ravel(blocks.bounding_box.max)
    under = pv.Box(bounds=(low[0], high[0], low[1], high[1], low[2],
                           face)).triangulate()
    points = np.asarray(under.points, dtype=float)
    triangles = under.faces.reshape(-1, 4)[:, 1:]
    under = geoml.data.mesh3d(
        points, triangles, geoml.math.geometry.vertex_normals(points,
                                                              triangles))
    assert closed.volume == pytest.approx(whole.intersection(under).volume,
                                          rel=0.02)


def test_the_welded_fallback_leaves_unpredicted_ground_out(monkeypatch):
    """VTK averages cells onto points with a NaN in the sum, so the welded
    mesh is built from the valued blocks alone, whose corners then read
    what the painted route reads there."""
    import geoml.data.blocks as blk
    blocks = _ball_with_holes([80.0, 80.0, 80.0], _above_100)
    # every painted surface classified as no body, the fallback's trigger
    monkeypatch.setattr(blk, "mesh3d",
                        lambda points, triangles, normals:
                        geoml.data.Mesh3D(points, triangles, normals))

    surface = blocks.get_contour("g", -50.0)

    assert surface.n_data > 0
    assert np.all(np.isfinite(np.asarray(surface.coordinates)))


def test_close_wants_a_side():
    blocks = _blockset()
    _graded(blocks, np.linspace(0.0, 1.0, blocks.n_data))
    with pytest.raises(ValueError, match="close takes"):
        blocks.get_contour("g", 0.5, close="outside")
