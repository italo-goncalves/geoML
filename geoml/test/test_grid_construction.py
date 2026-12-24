"""Building grids and block models around data, and aggregating onto them.

`from_data` covers another object's bounding box with a margin, flooring the
box corner to a chosen number of decimals -- round numbers read better on a
section -- and growing the count so the rounding never eats the margin. The
rotated classes fit their angles to the data and round those too.

`aggregate` is one method instead of one per kind: each variable says what it
is and the operation follows -- continuous values average, categories keep
the dominant label, what is truly ambiguous comes back empty.
"""
import numpy as np
import pandas as pd
import pytest

import geoml


def _points(n=200, seed=0):
    rng = np.random.default_rng(seed)
    xyz = rng.uniform([2.3, -7.9, 11.1], [48.7, 33.3, 29.9], size=(n, 3))
    point = geoml.data.PointData.from_array(xyz, ["E", "N", "RL"])
    return point, xyz


# --------------------------------------------------------------------------- #
# from_data
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cls, n_dim", [(geoml.data.Grid2D, 2),
                                        (geoml.data.Grid3D, 3)])
def test_from_bounding_box_reads_every_axis(cls, n_dim):
    """A box keeps its corners as (1, n_dim) rows, so the first row is the
    whole corner -- every axis reaches the constructor, not only the first
    (reported as a bug by GeoScape's requirements, item 26; it is not one)."""
    low = np.array([0.0, 100.0, 1000.0])[:n_dim]
    high = np.array([10.0, 150.0, 1100.0])[:n_dim]
    grid = cls.from_bounding_box(geoml.data.BoundingBox(low, high), step=5.0,
                                 margin=0.0)
    assert grid.n_dim == n_dim
    assert np.array_equal(grid.grid_size, (high - low) / 5 + 1)
    box = grid.bounding_box
    assert np.allclose(box.min.ravel(), low)
    assert np.allclose(box.max.ravel(), high)


def test_a_line_is_built_from_a_box_as_the_other_grids_are():
    box = geoml.data.BoundingBox([0.0], [10.0])
    grid = geoml.data.Grid1D.from_bounding_box(box, step=2.5, margin=0.0)
    assert grid.grid_size == [5]
    assert np.allclose(np.ravel(grid.coordinates), [0, 2.5, 5, 7.5, 10])
    wider = geoml.data.Grid1D.from_bounding_box(box, step=5.0,
                                                margin=(0.5, 1.0))
    assert np.isclose(wider.bounding_box.min[0, 0], -5.0)
    assert np.isclose(wider.bounding_box.max[0, 0], 20.0)


def test_a_rotated_grid_refuses_a_bounding_box():
    """It returned the exception class as if it were the grid."""
    box = geoml.data.BoundingBox([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])
    with pytest.raises(NotImplementedError, match="from_data"):
        geoml.data.RotatedGrid3D.from_bounding_box(box, step=5.0)


@pytest.mark.parametrize("cls, n", [
    (geoml.data.Grid2D, [3, 4]), (geoml.data.Grid3D, [3, 4, 5]),
    (geoml.data.GridND, [3, 4, 5, 2])])
def test_one_step_is_every_axis_s(cls, n):
    """One number for `step` left `step_size` a number, which every reader
    indexes by axis."""
    start = [0.0] * len(n)
    one = cls(start, n, step=2.0)
    each = cls(start, n, step=[2.0] * len(n))
    assert one.step_size == each.step_size == [2.0] * len(n)
    assert np.array_equal(one.coordinates, each.coordinates)


@pytest.mark.parametrize("cls, n", [
    (geoml.data.Grid2D, [3, 5]), (geoml.data.Grid3D, [3, 5, 2])])
def test_a_grid_given_its_end_has_the_step_between(cls, n):
    start = [1.0] * len(n)
    end = [1.0 + 0.5 * (k - 1) for k in n]
    grid = cls(start, n, end=end)
    assert np.allclose(grid.step_size, 0.5)
    assert np.allclose(grid.bounding_box.max.ravel(), end)
    with pytest.raises(ValueError, match="one of step or end"):
        cls(start, n)


def test_a_box_s_centre_is_the_midpoint_of_its_corners():
    """Not half the extent, which it was: the two agree only for a box whose
    lower corner is the origin."""
    box = geoml.data.BoundingBox([0.0, 100.0, 1000.0], [10.0, 150.0, 1100.0])
    assert np.array_equal(box.center, [[5.0, 125.0, 1050.0]])


def test_the_grid_covers_the_data_with_its_margin():
    point, xyz = _points()
    grid = geoml.data.Grid3D.from_data(point, step=5.0, margin=0.1)

    low, high = xyz.min(axis=0), xyz.max(axis=0)
    extent = high - low
    assert np.all(grid.bounding_box.min[0] <= low - 0.1 * extent)
    assert np.all(grid.bounding_box.max[0] >= high + 0.1 * extent)
    assert grid.coordinate_labels == ["E", "N", "RL"]


def test_the_box_corner_is_floored_to_the_decimals():
    point, _ = _points()
    grid = geoml.data.Grid3D.from_data(point, step=5.0, margin=0.0)
    assert np.allclose(grid.origin, np.round(grid.origin, 0))

    fine = geoml.data.Grid3D.from_data(point, step=5.0, margin=0.0,
                                       decimals=1)
    assert np.allclose(fine.origin, np.round(fine.origin, 1))
    # flooring, not rounding: neither start moves up into the data, and the
    # coarser flooring reaches at most as high as the finer one
    _, xyz = _points()
    assert np.all(grid.origin <= xyz.min(axis=0))
    assert np.all(grid.origin <= fine.origin + 1e-12)


def test_each_dimension_builds_its_own_kind():
    point, xyz = _points()
    flat = geoml.data.PointData.from_array(xyz[:, :2], ["E", "N"])
    line = geoml.data.PointData.from_array(xyz[:, :1], ["E"])

    assert geoml.data.Grid1D.from_data(line, step=2.0).n_dim == 1
    assert geoml.data.Grid2D.from_data(flat, step=2.0).n_dim == 2
    assert geoml.data.GridND.from_data(flat, step=2.0).n_dim == 2

    with pytest.raises(geoml.data.DimensionMismatchError):
        geoml.data.Grid2D.from_data(point, step=2.0)


def test_blocks_inherit_it_and_the_block_set_counts_cells():
    point, xyz = _points()
    blocks = geoml.data.Blocks3D.from_data(point, step=[10.0, 10.0, 5.0])
    assert isinstance(blocks, geoml.data.Blocks3D)

    bs = geoml.data.BlockSet3D.from_data(
        point, step=[10.0, 10.0, 5.0], margin=0.1,
        discretization=(2, 2, 1), max_levels=1)
    assert bs.is_full()
    assert bs.discretization == [2, 2, 1]
    low, high = xyz.min(axis=0), xyz.max(axis=0)
    extent = high - low
    assert np.all(bs.bounding_box.min[0] <= low - 0.1 * extent)
    assert np.all(bs.bounding_box.max[0] >= high + 0.1 * extent)
    # the corner, not the first centre, is the round number
    assert np.allclose(bs.box_corner, np.round(bs.box_corner, 0))


def test_drillholes_serve_as_data():
    collar = pd.DataFrame({
        "HoleID": ["H1", "H2"], "X": [0.0, 30.0], "Y": [0.0, 10.0],
        "Z": [100.0, 105.0], "Length": [50.0, 60.0],
        "Dip": [90.0, 90.0], "Azimuth": [0.0, 0.0]})
    holes = geoml.data.drillhole.DrillholeData(
        collar, hole="HoleID", x="X", y="Y", z="Z", length="Length",
        dip="Dip", azimuth="Azimuth")

    grid = geoml.data.Grid3D.from_data(holes, step=10.0, margin=0.0)
    assert np.all(grid.bounding_box.min[0] <= [0.0, 0.0, 45.0])
    assert np.all(grid.bounding_box.max[0] >= [30.0, 10.0, 105.0])

    rotated = geoml.data.RotatedGrid3D.from_data(holes, step=10.0)
    assert isinstance(rotated, geoml.data.RotatedGrid3D)


def test_the_fitted_angles_come_out_rounded():
    rng = np.random.default_rng(1)
    plane = rng.uniform(0, 100, size=(300, 3)) * [1.0, 0.3, 0.05]
    mat = geoml.math.geometry.rotation_matrix(37.3182, 12.6541, 0.0)
    tilted = geoml.data.PointData.from_array(plane @ mat)

    grid = geoml.data.RotatedGrid3D.from_data(tilted, step=5.0, decimals=0)
    assert grid.azimuth == np.round(grid.azimuth, 0)
    assert grid.dip == np.round(grid.dip, 0)
    assert grid.rake == np.round(grid.rake, 0)
    assert np.allclose(grid.origin, np.round(grid.origin, 0))

    finer = geoml.data.RotatedGrid3D.from_data(tilted, step=5.0, decimals=1)
    assert finer.azimuth == np.round(finer.azimuth, 1)

    # rounded or not, the data stays covered
    coords = np.asarray(tilted.coordinates)
    assert np.all(grid.bounding_box.min[0] <= coords.min(axis=0) + 1e-9)
    assert np.all(grid.bounding_box.max[0] >= coords.max(axis=0) - 1e-9)


# --------------------------------------------------------------------------- #
# the rotated block set
# --------------------------------------------------------------------------- #
def _rotated_blocks(**kwargs):
    kwargs.setdefault("azimuth", 30.0)
    kwargs.setdefault("dip", 10.0)
    return geoml.data.RotatedBlockSet3D(
        [10.0, 20.0, 30.0], [4, 3, 2], [10.0, 10.0, 5.0],
        discretization=(2, 2, 2), max_levels=2, **kwargs)


def test_unrotated_it_is_the_block_set_it_extends():
    plain = geoml.data.BlockSet3D([10.0, 20.0, 30.0], [4, 3, 2],
                                  [10.0, 10.0, 5.0],
                                  discretization=(2, 2, 2), max_levels=2)
    zero = _rotated_blocks(azimuth=0.0, dip=0.0)
    assert np.allclose(np.asarray(zero.coordinates),
                       np.asarray(plain.coordinates))
    coords, _ = zero.get_batched_coordinates()
    plain_coords, _ = plain.get_batched_coordinates()
    assert np.allclose(coords, plain_coords)


def test_every_block_holds_its_own_centre():
    blocks = _rotated_blocks().split([0, 5, 7])
    centres = geoml.data.PointData.from_array(
        np.asarray(blocks.coordinates))
    assert np.array_equal(blocks.index_data(centres),
                          np.arange(blocks.n_data))


def test_the_fan_out_turns_with_the_blocks():
    blocks = _rotated_blocks()
    coords, splits = blocks.get_batched_coordinates()
    per_block = coords.reshape(blocks.n_data, -1, 3)

    # the sub-blocks average back to their block's centre
    assert np.allclose(per_block.mean(axis=1),
                       np.asarray(blocks.coordinates))
    # and the spread is rigid: rotation changes no distances
    plain = geoml.data.BlockSet3D([10.0, 20.0, 30.0], [4, 3, 2],
                                  [10.0, 10.0, 5.0],
                                  discretization=(2, 2, 2), max_levels=2)
    flat, _ = plain.get_batched_coordinates()
    flat = flat.reshape(plain.n_data, -1, 3)
    d_rot = np.linalg.norm(per_block[:, :, None] - per_block[:, None], axis=3)
    d_flat = np.linalg.norm(flat[:, :, None] - flat[:, None], axis=3)
    assert np.allclose(d_rot, d_flat)


def test_a_split_keeps_the_rotation():
    blocks = _rotated_blocks()
    cut = blocks.split([0, 1])

    assert isinstance(cut, geoml.data.RotatedBlockSet3D)
    assert cut.azimuth == blocks.azimuth
    centres = geoml.data.PointData.from_array(np.asarray(cut.coordinates))
    assert np.array_equal(cut.index_data(centres), np.arange(cut.n_data))


def test_the_exported_hexahedra_keep_their_volume():
    blocks = _rotated_blocks().split([0])
    mesh = blocks.as_pyvista()

    sizes = mesh.compute_cell_sizes(volume=True)
    assert np.allclose(np.sort(sizes.cell_data["Volume"]),
                       np.sort(blocks.block_volume))
    # cell centres land on the (rotated) block centres
    assert np.allclose(
        np.sort(mesh.cell_centers().points, axis=0),
        np.sort(np.asarray(blocks.coordinates), axis=0), atol=1e-8)


def test_it_survives_a_zarr_round_trip(tmp_path):
    blocks = _rotated_blocks().split([0, 3])
    blocks.add_continuous_variable("g", np.arange(float(blocks.n_data)))

    path = str(tmp_path / "rot.zarr")
    blocks.to_zarr(path)
    back = geoml.data.BlockSet3D.open(path)

    assert isinstance(back, geoml.data.RotatedBlockSet3D)
    assert back.azimuth == blocks.azimuth
    assert np.allclose(np.asarray(back.coordinates),
                       np.asarray(blocks.coordinates))
    assert np.allclose(back.values("g/measurements"),
                       np.arange(float(blocks.n_data)))


def test_from_data_fits_and_covers():
    rng = np.random.default_rng(2)
    cloud = rng.uniform(0, 60, size=(300, 3)) * [1.0, 0.4, 0.1]
    tilted = geoml.data.PointData.from_array(
        cloud @ geoml.math.geometry.rotation_matrix(25.0, 5.0, 0.0))

    blocks = geoml.data.RotatedBlockSet3D.from_data(
        tilted, step=[10.0, 10.0, 2.0], margin=0.05,
        discretization=(2, 2, 2), max_levels=1)

    assert blocks.is_full()
    assert blocks.azimuth == np.round(blocks.azimuth, 0)
    coords = np.asarray(tilted.coordinates)
    assert np.all(blocks.bounding_box.min[0] <= coords.min(axis=0) + 1e-9)
    assert np.all(blocks.bounding_box.max[0] >= coords.max(axis=0) - 1e-9)
    # and the fit is real: every point lands in some block
    assert np.all(blocks.index_data(tilted) >= 0)


# --------------------------------------------------------------------------- #
# the rotated regular model
# --------------------------------------------------------------------------- #
def _turned_blocks(**kwargs):
    kwargs.setdefault("azimuth", 30.0)
    kwargs.setdefault("dip", 10.0)
    kwargs.setdefault("rake", 5.0)
    return geoml.data.RotatedBlocks3D(
        [10.0, 20.0, 30.0], [4, 3, 2], [10.0, 10.0, 5.0],
        discretization=[2, 2, 2], **kwargs)


def _plain_blocks():
    return geoml.data.Blocks3D(start=[10.0, 20.0, 30.0], n=[4, 3, 2],
                               step=[10.0, 10.0, 5.0],
                               discretization=[2, 2, 2])


def test_unturned_it_is_the_blocks3d_it_turns():
    zero = _turned_blocks(azimuth=0.0, dip=0.0, rake=0.0)
    plain = _plain_blocks()

    assert np.allclose(np.asarray(zero.coordinates),
                       np.asarray(plain.coordinates))
    assert np.allclose(zero.get_batched_coordinates(None)[0],
                       plain.get_batched_coordinates(None)[0])
    assert np.allclose(zero.bounding_box.as_array(),
                       plain.bounding_box.as_array())


def test_its_sub_blocks_and_its_box_turn_with_it():
    blocks = _turned_blocks()
    coords, splits = blocks.get_batched_coordinates(None)
    assert splits == blocks.n_data
    per_block = coords.reshape(blocks.n_data, -1, 3)

    # the sub-blocks average back to their block's centre, and turning them
    # moves no distance between them
    assert np.allclose(per_block.mean(axis=1),
                       np.asarray(blocks.coordinates))
    flat = _plain_blocks().get_batched_coordinates(None)[0]
    flat = flat.reshape(blocks.n_data, -1, 3)
    assert np.allclose(
        np.linalg.norm(per_block[:, :, None] - per_block[:, None], axis=3),
        np.linalg.norm(flat[:, :, None] - flat[:, None], axis=3))

    # the box is the turned block box, measured at its corners
    start, n, step = (np.array([10.0, 20.0, 30.0]), np.array([4, 3, 2]),
                      np.array([10.0, 10.0, 5.0]))
    lo, hi = start - step / 2, start + (n - 0.5) * step
    corners = np.array([[a, b, c] for a in (lo[0], hi[0])
                        for b in (lo[1], hi[1]) for c in (lo[2], hi[2])])
    turned = (corners - start) @ blocks.rotation_matrix() + start
    assert np.allclose(blocks.bounding_box.min[0], turned.min(axis=0))
    assert np.allclose(blocks.bounding_box.max[0], turned.max(axis=0))


def test_it_finds_its_own_centres_and_aggregates_through_its_rotation():
    blocks = _turned_blocks()
    centres = geoml.data.PointData.from_array(np.asarray(blocks.coordinates))
    assert np.array_equal(blocks._cell_of(centres), np.arange(blocks.n_data))

    centres.add_continuous_variable("g", np.arange(float(blocks.n_data)))
    blocks.aggregate(centres)
    assert np.allclose(blocks.values("g/measurements"),
                       np.arange(float(blocks.n_data)))


def test_its_cells_export_where_its_blocks_are():
    blocks = _turned_blocks()
    blocks.add_continuous_variable("g", np.arange(float(blocks.n_data)))
    mesh = blocks.as_pyvista()

    assert mesh.n_cells == blocks.n_data
    assert np.allclose(mesh.cell_centers().points,
                       np.asarray(blocks.coordinates), atol=1e-8)
    volume = mesh.compute_cell_sizes(volume=True).cell_data["Volume"]
    assert np.allclose(volume, 10.0 * 10.0 * 5.0)
    assert np.allclose(mesh.cell_data["g - measurements"],
                       np.arange(float(blocks.n_data)))


def test_a_rotated_grid_exports_its_nodes_where_they_are():
    """pyvista 0.49 refuses a transform that does not say whether it is in
    place, which the turned export used to leave unsaid."""
    grid = geoml.data.RotatedGrid3D(start=[10.0, 20.0, 30.0], n=[4, 3, 2],
                                    step=[10.0, 10.0, 5.0], azimuth=30.0,
                                    dip=10.0)
    grid.add_continuous_variable("g", np.arange(float(grid.n_data)))
    mesh = grid.as_pyvista()

    assert np.allclose(mesh.points, np.asarray(grid.coordinates), atol=1e-8)
    assert np.allclose(mesh.point_data["g - measurements"],
                       np.arange(float(grid.n_data)))


def test_the_rotated_model_survives_a_zarr_round_trip(tmp_path):
    blocks = _turned_blocks()
    blocks.add_continuous_variable("g", np.arange(float(blocks.n_data)))

    path = str(tmp_path / "turned.zarr")
    blocks.to_zarr(path)
    back = geoml.data.RotatedBlocks3D.open(path)

    assert type(back) is geoml.data.RotatedBlocks3D
    assert (back.azimuth, back.dip, back.rake) == (30.0, 10.0, 5.0)
    assert back.discretization == [2, 2, 2]
    assert np.allclose(np.asarray(back.coordinates),
                       np.asarray(blocks.coordinates))
    assert np.allclose(back.get_batched_coordinates(None)[0],
                       blocks.get_batched_coordinates(None)[0])
    assert np.allclose(back.values("g/measurements"),
                       np.arange(float(blocks.n_data)))


def test_the_rotated_model_is_fitted_to_data_as_the_grid_is():
    rng = np.random.default_rng(2)
    cloud = rng.uniform(0, 60, size=(300, 3)) * [1.0, 0.4, 0.1]
    tilted = geoml.data.PointData.from_array(
        cloud @ geoml.math.geometry.rotation_matrix(25.0, 5.0, 0.0))

    blocks = geoml.data.RotatedBlocks3D.from_data(tilted, step=[10.0, 10.0,
                                                               2.0])
    assert type(blocks) is geoml.data.RotatedBlocks3D
    assert blocks.azimuth == np.round(blocks.azimuth, 0)
    coords = np.asarray(tilted.coordinates)
    assert np.all(blocks.bounding_box.min[0] <= coords.min(axis=0) + 1e-9)
    assert np.all(blocks.bounding_box.max[0] >= coords.max(axis=0) - 1e-9)
    assert np.all(blocks._cell_of(tilted) >= 0)


# --------------------------------------------------------------------------- #
# one aggregate
# --------------------------------------------------------------------------- #
def _measured_points():
    """Two cells' worth of data with every variable kind on it."""
    xyz = np.array([[1.0, 1.0, 1.0], [1.2, 0.8, 1.1], [1.1, 1.2, 0.9],
                    [11.0, 1.0, 1.0], [11.2, 0.8, 1.1]])
    point = geoml.data.PointData.from_array(xyz)
    point.add_continuous_variable("g", np.array([1.0, 2.0, 3.0, 10.0, 20.0]))
    point.add_categorical_variable(
        "rock", measurements=np.array(
            ["ore", "ore", "waste", "ore", "waste"]))
    point.add_vector_variable("vec", ["p", "q"],
                              np.arange(10.0).reshape(5, 2))
    point.add_compositional_variable(
        "assay", ["a", "b"],
        np.array([[0.2, 0.8], [0.4, 0.6], [0.6, 0.4], [0.5, 0.5],
                  [0.7, 0.3]]))
    point.add_metadata("weight", np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    point.add_metadata("source", np.array(["lab", "lab", "field",
                                           "lab", "field"]))
    return point


def _two_cells():
    return geoml.data.Grid3D(start=[1.0, 1.0, 1.0], n=[2, 1, 1],
                             step=[10.0, 10.0, 10.0])


def test_each_kind_aggregates_its_own_way():
    grid = _two_cells().aggregate(_measured_points())

    assert np.allclose(grid.values("g/measurements"), [2.0, 15.0])
    # dominant in the first cell; a 1-1 tie in the second is no answer
    assert list(grid.values("rock/measurements_a")) == ["ore", ""]
    assert np.allclose(grid.values("vec/p/measurements"), [2.0, 7.0])
    # a composition is averaged and closed again
    parts = np.stack([grid.values("assay/a/measurements"),
                      grid.values("assay/b/measurements")], axis=1)
    assert np.allclose(parts.sum(axis=1), 1.0)
    assert np.allclose(parts[0], [0.4, 0.6])
    # metadata follows the same rule: numeric averages, coded keeps the
    # dominant label -- and a tie is empty there too
    assert np.allclose(grid.get_metadata("weight"), [2.0, 4.5])
    assert list(grid.get_metadata("source")) == ["lab", ""]


def test_a_cell_nothing_fell_in_is_empty():
    grid = geoml.data.Grid3D(start=[1.0, 1.0, 1.0], n=[3, 1, 1],
                             step=[10.0, 10.0, 10.0])
    grid.aggregate(_measured_points(), variables=["g", "rock"])

    assert np.isnan(grid.values("g/measurements")[2])
    assert grid.values("rock/measurements_a")[2] == ""


def test_the_variables_can_be_named_and_a_wrong_name_says_so():
    grid = _two_cells()
    grid.aggregate(_measured_points(), variables="g", metadata=False)

    assert list(grid.variables) == ["g"]
    assert len(grid.metadata) == 0
    with pytest.raises(ValueError, match="no variable named 'nope'"):
        grid.aggregate(_measured_points(), variables="nope")


def test_a_rotated_grid_aggregates_through_its_rotation():
    """`index_data` used to apply the forward map instead of the inverse;
    nothing noticed while everything downstream of it raised."""
    grid = geoml.data.RotatedGrid3D(
        start=[10.0, 20.0, 30.0], n=[4, 3, 2], step=[10.0, 10.0, 5.0],
        azimuth=30.0, dip=10.0)
    centres = np.asarray(grid.coordinates)
    point = geoml.data.PointData.from_array(centres)
    point.add_continuous_variable("g", np.arange(float(grid.n_data)))

    grid.aggregate(point)
    assert np.allclose(grid.values("g/measurements"),
                       np.arange(float(grid.n_data)))


def test_blocks_of_several_sizes_aggregate_the_same_way():
    blocks = geoml.data.BlockSet3D([5.0, 5.0, 5.0], [2, 2, 2],
                                   [10.0, 10.0, 10.0],
                                   discretization=(2, 2, 2),
                                   max_levels=1).split([0])
    rng = np.random.default_rng(3)
    xyz = rng.uniform(0.0, 20.0, size=(300, 3))
    point = geoml.data.PointData.from_array(xyz)
    point.add_continuous_variable("g", xyz[:, 0])

    blocks.aggregate(point)
    held = blocks.index_data(point)
    got = blocks.values("g/measurements")
    for b in np.unique(held):
        assert np.isclose(got[b], xyz[held == b, 0].mean())


def test_a_model_predicts_onto_the_rotated_blocks():
    """The whole prediction path -- fan-out, batching, aggregation back to
    the block -- runs through `get_batched_coordinates`, which is the one
    thing the rotated class changes about it."""
    import tensorflow as tf
    geoml.set_seed(42)
    np.random.seed(42)
    tf.random.set_seed(42)

    rng = np.random.default_rng(42)
    xyz = rng.uniform(0.0, 60.0, size=(40, 3))
    point = geoml.data.PointData.from_array(xyz)
    point.add_continuous_variable("v", np.sin(xyz[:, 0] / 15.0))

    inducing = geoml.data.PointData.from_array(
        rng.uniform(0.0, 60.0, size=(6, 3)))
    network = geoml.latent.BasicGP(
        geoml.latent.BasicInput(inducing,
                                transform=geoml.transform.Isotropic(30.0)),
        size=1, kernel=geoml.kernels.Gaussian())
    model = geoml.models.VGPNetwork(
        point, "v", geoml.likelihood.Gaussian(), network,
        options=geoml.models.GPOptions(verbose=False, training_samples=4))
    model.train_full(max_iter=2)

    blocks = geoml.data.RotatedBlockSet3D.from_data(
        point, step=[20.0, 20.0, 20.0], margin=0.0,
        discretization=(2, 2, 2), max_levels=1)
    model.predict(blocks, n_sim=4)

    prediction = blocks.values("v/prediction")
    assert np.all(np.isfinite(prediction))
    assert np.all(np.isfinite(blocks.values("v/dispersion")))


def test_gridnd_covers_one_axis():
    """One axis reaches a grid class as bare numbers, which `GridND` could
    not iterate."""
    _, xyz = _points()
    line = geoml.data.PointData.from_array(xyz[:, :1], ["E"])
    reference = geoml.data.Grid1D.from_data(line, step=2.0)

    assert geoml.data.GridND.from_bounding_box(
        line.bounding_box, step=2.0).n_dim == 1
    grid = geoml.data.GridND.from_data(line, step=2.0)
    assert grid.n_dim == 1 and grid.coordinate_labels == ["E"]
    assert np.allclose(np.asarray(grid.coordinates),
                       np.asarray(reference.coordinates))
