"""Mesh sets: every contour of a column, at every cut-off, as one set.

A radial field -- fifty less the distance to the model's centre -- makes
every shell a sphere of known radius, and realizations planted as that
field plus a constant move each sphere by exactly the constant, so volumes,
bands, spacings and the dispersion across realizations all have answers
worked out by hand. Categories are three slabs across the model, their
draws the distance to each slab's middle, so the bodies meet along known
planes.
"""
import gc
import os
import warnings

import ezdxf
import matplotlib
matplotlib.use("Agg", force=True)
import numpy as np
import pytest
import zarr

import geoml
import geoml.data.meshsets as msm
import geoml.math.geometry as gmt
import geoml.plots.prepare as prep
from geoml.data import DTM3D, MeshSet, Solid3D

CENTRE = 35.0
OFFSETS = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])


def _sphere(radius):
    return 4.0 / 3.0 * np.pi * radius ** 3


def _radial(cutoffs=(20.0, 30.0, 40.0), offsets=OFFSETS):
    """Blocks of 5 m over an 80 m box, `g` fifty less the distance to the
    centre, each realization shifted by one of `offsets`."""
    blocks = geoml.data.BlockSet3D([0, 0, 0], [8, 8, 8], [10.0, 10.0, 10.0],
                                   discretization=(2, 2, 2), max_levels=2)
    blocks = blocks.split(np.arange(blocks.n_data))
    distance = np.linalg.norm(np.asarray(blocks.coordinates) - CENTRE, axis=1)
    # the field as realizations are stored, so that the one with no offset
    # is the prediction to the bit
    field = (50.0 - distance).astype(np.float32).astype(float)
    blocks.add_continuous_variable("g", field)
    var = blocks.variables["g"]
    var.prediction.values[:] = field
    if offsets is not None:
        var.allocate_simulations(len(offsets))
        var.simulations[:, :] = field[:, None] + offsets[None, :]
    if cutoffs is not None:
        var.set_cutoffs(list(cutoffs))
    return blocks


def _terrain(z):
    """A flat terrain at height `z`, reaching past the model on every side."""
    points = np.array([[-20, -20, z], [90, -20, z], [-20, 90, z],
                       [90, 90, z]], dtype=float)
    triangles = np.array([[0, 1, 3], [0, 3, 2]])
    return DTM3D(points, triangles, gmt.vertex_normals(points, triangles))


def _box(low, high):
    corners = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1]
                        for i in range(8)], dtype=float)
    return msm._box_body(np.asarray(low) + corners * (np.asarray(high)
                                                      - np.asarray(low)))


def _slabs(shifts=(-1.0, 0.0, 1.0)):
    """Three categories in slabs across x, meeting at x = 20 and 50, each
    realization moving A and C's draws apart by a planted amount."""
    blocks = geoml.data.BlockSet3D([0, 0, 0], [8, 8, 8], [10.0, 10.0, 10.0],
                                   discretization=(2, 2, 2), max_levels=1)
    x = np.asarray(blocks.coordinates)[:, 0]
    blocks.add_rock_type_variable("Rock", labels=["A", "B", "C"])
    rock = blocks.variables["Rock"]
    draws = np.stack([15.0 - np.abs(x - middle)
                      for middle in (5.0, 35.0, 65.0)], axis=1)
    skew = msm._category_fields(draws, "largest")
    for j, name in enumerate("ABC"):
        rock.components[name].indicator_predicted.values[:] = skew[:, j]
        rock.components[name].allocate_simulations(len(shifts))
        rock.components[name].simulations[:, :] = \
            draws[:, j:j + 1] + np.asarray(shifts)[None, :] * (1 - j)
    rock.predicted.values[:] = np.argmax(draws, axis=1)
    return blocks


@pytest.fixture(scope="module")
def radial():
    return _radial()


@pytest.fixture(scope="module")
def shells(radial):
    return MeshSet(radial, "g", workers=2)


# --------------------------------------------------------------------------- #
# the mapping
# --------------------------------------------------------------------------- #
def test_a_set_is_keyed_by_the_variables_own_cutoffs(shells):
    assert list(shells) == [20.0, 30.0, 40.0]
    assert len(shells) == 3
    assert 30 in shells and 30.0 in shells and 35.0 not in shells
    # an int names the same cut-off as the float it was declared as
    assert shells[30] is shells[30.0]
    with pytest.raises(KeyError, match="20, 30, 40"):
        shells[35.0]
    assert all(isinstance(mesh, Solid3D) for mesh in shells.values())


def test_every_shell_is_the_sphere_its_field_describes(shells):
    for cutoff in shells:
        assert shells[cutoff].volume == pytest.approx(
            _sphere(50.0 - cutoff), rel=0.05)
    # one field, so the shells nest, measured exactly
    assert np.allclose(shells.check()["volume"], 0.0)


def test_a_column_with_no_cutoffs_declared_is_refused_until_given_some():
    blocks = _radial(cutoffs=None, offsets=None)
    with pytest.raises(ValueError, match="set_cutoffs"):
        MeshSet(blocks, "g")
    given = MeshSet(blocks, "g", cutoffs=[30.0, 20.0, 30.0])
    assert list(given) == [20.0, 30.0]


def test_a_level_the_field_never_reaches_is_an_empty_body():
    blocks = _radial(cutoffs=(30.0, 60.0))
    shells = MeshSet(blocks, "g", workers=1)
    assert shells[60.0].n_data == 0 and shells[60.0].volume == 0.0
    assert shells.simulations[4][60.0].n_data == 0


def test_the_bands_add_up_to_the_outermost_shell(shells):
    spans = list(shells.bands)
    assert spans == [(20.0, 30.0), (30.0, 40.0), (40.0, np.inf)]
    # to Manifold's welding of the vertices, a millionth of a unit
    total = sum(shells.bands[span].volume for span in spans)
    assert total == pytest.approx(shells[20.0].volume, rel=1e-7)
    # a band is the shell at its lower cut-off less the one at its upper
    assert shells.bands[(20.0, 30.0)].volume == pytest.approx(
        shells[20.0].volume - shells[30.0].volume, rel=1e-7)
    with pytest.raises(KeyError, match="the bands are"):
        shells.bands[(20.0, 40.0)]


def test_closed_below_a_set_nests_the_other_way(radial):
    below = MeshSet(radial, "g", close="below", simulations=False)
    assert below[40.0].volume > below[30.0].volume > below[20.0].volume
    assert np.allclose(below.check()["volume"], 0.0)
    spans = list(below.bands)
    assert spans[0] == (-np.inf, 20.0)
    assert sum(below.bands[s].volume for s in spans) == pytest.approx(
        below[40.0].volume, rel=1e-7)


def test_a_set_of_sheets_is_refused(radial):
    with pytest.raises(ValueError, match="every contour closes"):
        MeshSet(radial, "g", close=False)


# --------------------------------------------------------------------------- #
# limits
# --------------------------------------------------------------------------- #
def test_a_terrain_keeps_what_lies_below_it_and_says_what_it_took(radial):
    through_the_centre = _terrain(CENTRE)
    below = MeshSet(radial, "g", limits={"topography": through_the_centre},
                    simulations=False)
    above = MeshSet(radial, "g", exclude={"topography": through_the_centre},
                    simulations=False)
    table = below.table()
    for cutoff in below:
        raw = table.loc[cutoff, "raw_volume"]
        assert below[cutoff].volume == pytest.approx(raw / 2, rel=1e-3)
        assert table.loc[cutoff, "removed: topography"] == pytest.approx(
            raw - below[cutoff].volume)
        # the two halves make the whole, to the welding of the vertices
        assert below[cutoff].volume + above[cutoff].volume == pytest.approx(
            raw, rel=1e-7)
        assert below[cutoff].bounding_box.max[0, 2] <= CENTRE + 1e-6
        assert above[cutoff].bounding_box.min[0, 2] >= CENTRE - 1e-6


def test_a_body_limit_keeps_its_inside_and_every_realization_is_cut(radial):
    half = _box([-10.0, -10.0, -10.0], [CENTRE, 90.0, 90.0])
    cut = MeshSet(radial, "g", limits={"west": half}, workers=2)
    for cutoff in cut:
        assert cut[cutoff].bounding_box.max[0, 0] <= CENTRE + 1e-6
        whole = cut.table().loc[cutoff, "raw_volume"]
        assert cut[cutoff].volume == pytest.approx(whole / 2, rel=1e-3)
    realization = cut.simulations[4]
    assert realization[30.0].bounding_box.max[0, 0] <= CENTRE + 1e-6
    assert realization[30.0].volume == pytest.approx(_sphere(22.0) / 2,
                                                     rel=0.05)


def test_a_mesh_that_is_neither_sheet_nor_body_is_refused(radial):
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    loose = geoml.data.Mesh3D(points, np.array([[0, 1, 2]]),
                              np.zeros((3, 3)))
    with pytest.raises(geoml.data.MeshTypeError, match="no side to keep"):
        MeshSet(radial, "g", limits={"odd": loose}, simulations=False)


def _emptied(caught):
    return [str(w.message) for w in caught if "left nothing" in str(w.message)]


def test_limits_that_leave_nothing_of_a_shell_say_so_and_who_took_it(radial):
    """A limit keeps its inside, so one around the wrong ground empties every
    shell without a word -- measured on the Tom model, where a body around
    the few places the rock was certain took all three metals' shells, and
    the sets were built, stored and reopened empty. The terrain takes the
    upper half, the corner, which no shell reaches, the rest."""
    corner = _box([-5.0, -5.0, -5.0], [0.0, 0.0, 0.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cut = MeshSet(radial, "g", limits={"topography": _terrain(CENTRE),
                                           "corner": corner},
                      simulations=False)
    assert all(cut[cutoff].n_data == 0 for cutoff in cut)
    (message,) = _emptied(caught)
    assert "at 20, 30, 40" in message
    # half each, so either may be named first
    assert "'corner'" in message and "'topography'" in message
    assert message.count(" 50%") == 2


def test_a_shell_that_keeps_something_or_had_nothing_says_nothing(radial):
    blocks = _radial(cutoffs=(30.0, 60.0), offsets=None)
    half = _box([-10.0, -10.0, -10.0], [CENTRE, 90.0, 90.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cut = MeshSet(blocks, "g", limits={"west": half}, simulations=False)
    # 30 keeps its western half and 60 was empty before any limit
    assert cut[30.0].n_data > 0 and cut[60.0].n_data == 0
    assert _emptied(caught) == []


def test_a_set_cut_by_limits_prints_what_its_shells_held_before(tmp_path):
    """Printed, an emptied set read "volume 0" at every cut-off, which says
    nothing of whether the field never reached them or a limit took them --
    and a set reopened from its store raises no warning to say which."""
    blocks = _radial(cutoffs=(30.0, 60.0), offsets=None)
    half = _box([-10.0, -10.0, -10.0], [CENTRE, 90.0, 90.0])
    cut = MeshSet(blocks, "g", limits={"west": half}, simulations=False)
    path = str(tmp_path / "cut.zarr")
    cut.to_zarr(path)
    for printed in (repr(cut), repr(MeshSet.open(path))):
        lines = {line.split()[0]: line for line in printed.splitlines()[1:3]}
        assert "of %.6g before the limits" % cut.table()["raw_volume"][30.0] \
            in lines["30.0"]
        assert "volume 0 of 0 before the limits" in lines["60.0"]
    # with nothing to cut, there is nothing before to tell of
    assert "before the limits" not in repr(
        MeshSet(blocks, "g", simulations=False))


def test_an_exclusion_added_later_that_takes_everything_says_so(shells):
    everything = _box([-10.0, -10.0, -10.0], [90.0, 90.0, 90.0])
    with pytest.warns(UserWarning, match="left nothing") as caught:
        emptied = shells.exclude(everything, "everything")
    assert all(emptied[cutoff].n_data == 0 for cutoff in emptied)
    assert "'everything' took 100%" in _emptied(caught)[0]


# --------------------------------------------------------------------------- #
# realizations
# --------------------------------------------------------------------------- #
def test_every_realization_is_a_set_of_its_own(shells):
    ensemble = shells.simulations
    assert len(ensemble) == len(OFFSETS)
    assert ensemble.numbers == list(range(len(OFFSETS)))
    fourth = ensemble[4]
    assert isinstance(fourth, MeshSet) and fourth.realization == 4
    assert list(fourth) == list(shells)
    # realization 4 lifts the field by two, so each sphere grows by two
    for cutoff in fourth:
        assert fourth[cutoff].volume == pytest.approx(
            _sphere(52.0 - cutoff), rel=0.05)
    assert fourth[30.0].provenance["realization"] == 4
    assert fourth.simulations is None
    assert isinstance(ensemble[1:3], type(ensemble))
    assert [s.realization for s in ensemble[1:3]] == [1, 2]


def test_what_was_measured_is_what_the_stored_meshes_hold(shells):
    volumes = shells.realization_volumes()
    for number in (0, 2, 4):
        loaded = shells.simulations[number]
        for cutoff in shells:
            assert loaded[cutoff].volume == pytest.approx(
                volumes.loc[number, cutoff], rel=1e-9)


def test_workers_and_one_process_make_the_same_set(radial, shells):
    alone = MeshSet(radial, "g", workers=1)
    assert np.array_equal(alone.realization_volumes().to_numpy(),
                          shells.realization_volumes().to_numpy())


GB = 1024 ** 3


@pytest.mark.parametrize("cost, available", [
    (4 * GB, 10 * GB), (5 * GB, 50 * GB), (0.5 * GB, 60 * GB),
    (8 * GB, 45 * GB), (30 * GB, 20 * GB)])
def test_the_default_pool_fits_in_the_memory_there_is(cost, available):
    """Eight workers each contouring a 6.8-million-block model took WSL's
    62 GB down: a worker costs what one contour does, and the default has
    to be what the machine can hold, not what it has CPUs for."""
    reserve = 1 * GB
    pool = msm._pool_size(cost, reserve, available, cpus=8)
    room = msm._MEMORY_SHARE * (available - reserve)
    assert 1 <= pool <= 8
    # as many as fit, and one more would not -- unless even one does not,
    # when one is still the answer, contouring in this process's stead
    assert pool == 1 or pool * msm._MEMORY_MARGIN * cost <= room
    assert pool == 8 or (pool + 1) * msm._MEMORY_MARGIN * cost > room


def test_with_nothing_measured_the_pool_is_the_cpus():
    assert msm._pool_size(None, 0, 10 * GB, cpus=6) == 6
    assert msm._pool_size(4 * GB, 0, None, cpus=6) == 6


def test_the_pool_is_sized_to_a_realization_where_it_costs_more(
        radial, shells, monkeypatch):
    """A categorical realization contours all its categories at once, which
    measured on Assen 2.3 times the prediction's worst contour of one, so
    the first realization is made in the parent and measured, and the pool
    sized to whichever cost more -- that realization kept, not made again."""
    growths = iter([1 * GB, 3 * GB])  # the prediction's, the first's

    class Meter:
        def __init__(self):
            self.grown = next(growths, 0)

        def growth(self):
            return self.grown

    asked = []
    monkeypatch.setattr(msm, "_PeakMeter", Meter)
    monkeypatch.setattr(msm, "_default_workers",
                        lambda cost, stores, numbers: asked.append(cost) or 2)
    made = MeshSet(radial, "g")
    assert asked == [3 * GB]
    assert np.array_equal(made.realization_volumes().to_numpy(),
                          shells.realization_volumes().to_numpy())


def test_the_parent_measures_its_own_peak():
    meter = msm._PeakMeter()
    held = np.ones(64 * 1024 ** 2 // 8)
    grown = meter.growth()
    del held
    if grown is not None:
        assert grown >= 48 * 1024 ** 2


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason="one CPU is one worker")
def test_a_set_says_when_memory_leaves_it_fewer_workers(radial, monkeypatch,
                                                         shells):
    # room for one worker's contour and no second, whatever it cost
    monkeypatch.setattr(msm, "_pool_size",
                        lambda cost, reserve, available, cpus: 1)
    monkeypatch.setattr(msm, "_available_bytes", lambda: 1)
    # and more than one CPU to use: a runner pinned to one core has a pool
    # of one whatever memory says, and nothing to warn about
    monkeypatch.setattr(msm, "_usable_cpus", lambda: 4)
    with pytest.warns(UserWarning, match="memory"):
        made = MeshSet(radial, "g")
    assert np.array_equal(made.realization_volumes().to_numpy(),
                          shells.realization_volumes().to_numpy())


def _killed(position):
    """A worker the kernel took, as it takes one when memory runs out."""
    os.kill(os.getpid(), 9)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="workers are forked")
def test_a_worker_killed_is_an_error_rather_than_a_hang(monkeypatch):
    """A pool waits forever for the task of a worker that was killed; the
    set has to say so instead, or a notebook cell never comes back."""
    import signal

    def hung(signum, frame):
        raise AssertionError("still waiting for a worker that is gone")

    monkeypatch.setattr(msm, "_realization_task", _killed)
    previous = signal.signal(signal.SIGALRM, hung)
    signal.alarm(60)
    try:
        with pytest.raises(RuntimeError, match="fewer workers"):
            list(msm._each_realization(3, 2))
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def test_a_set_moves_the_level_rather_than_weld_the_mesh(monkeypatch):
    """The welded-mesh fallback closed none of the shells it was tried on,
    and on a 6.8-million-block model it took 17 GB and two minutes an
    attempt -- twice what a worker is sized for. A set heals and nudges."""
    import geoml.data.blocks as blk
    blocks = _radial(offsets=None)
    values = np.asarray(blocks.values("g/prediction"))
    welded = []
    real_hex = blk.BlockSet3D._hex_mesh

    def counted(self, origin, size, step):
        welded.append(len(origin))
        return real_hex(self, origin, size, step)

    monkeypatch.setattr(blk.BlockSet3D, "_hex_mesh", counted)
    # every painted surface classified as no body, the fallback's trigger
    monkeypatch.setattr(blk, "mesh3d",
                        lambda points, triangles, normals:
                        geoml.data.Mesh3D(points, triangles, normals))

    painted = blocks._contour_values(values, 30.0, "g", close="above",
                                     fallback=False)
    assert type(painted) is geoml.data.Mesh3D and painted.n_data > 0
    assert welded == []
    blocks._contour_values(values, 30.0, "g", close="above")
    assert len(welded) == 1         # a plain contour still has the last word

    asked = []
    real_contour = blk.BlockSet3D._contour_values

    def recorded(self, *args, **kwargs):
        asked.append(kwargs.get("fallback", True))
        return real_contour(self, *args, **kwargs)

    monkeypatch.setattr(blk.BlockSet3D, "_contour_values", recorded)
    msm._contoured(blocks, values, 30.0, "above", 0, "g")
    assert asked == [False]


def test_some_realizations_can_be_asked_for_by_number(radial):
    some = MeshSet(radial, "g", simulations=[1, 3], workers=1)
    assert some.simulations.numbers == [1, 3]
    assert some.simulations[1].realization == 3
    first = MeshSet(radial, "g", simulations=2, workers=1)
    assert first.simulations.numbers == [0, 1]
    with pytest.raises(ValueError, match="not among"):
        MeshSet(radial, "g", simulations=[7])


def test_a_realization_that_fails_is_recorded_not_fatal(radial, monkeypatch):
    original = msm._shell

    def flaky(data, values, level, *args, **kwargs):
        # realization 4 is the only one reaching above 47
        if level == 30.0 and np.nanmax(values) > 47.0:
            raise RuntimeError("planted")
        return original(data, values, level, *args, **kwargs)

    monkeypatch.setattr(msm, "_shell", flaky)
    with pytest.warns(UserWarning, match="could not be made"):
        set_ = MeshSet(radial, "g", workers=1)
    assert set_.failures == [{"realization": 4, "key": 30.0,
                              "error": "RuntimeError: planted"}]
    assert np.isnan(set_.realization_volumes().loc[4, 30.0])
    assert np.isfinite(set_.realization_volumes().loc[3, 30.0])


def test_the_dispersion_places_the_prediction_among_its_realizations(shells):
    table = shells.volume_dispersion()
    # the offsets are symmetric about the prediction's, so it is the
    # median realization: two smaller, one the same, two larger
    assert np.allclose(table["rank"], 0.5)
    for cutoff in shells:
        volumes = [_sphere(50.0 + o - cutoff) for o in OFFSETS]
        assert table.loc[cutoff, "p50"] == pytest.approx(
            np.median(volumes), rel=0.05)
        # a sphere grown by two gains the shell between its radii and loses
        # nothing; one shrunk loses it; the mean over the five is both
        own = _sphere(50.0 - cutoff)
        gained = np.mean([max(v - own, 0.0) for v in volumes]) / own
        assert table.loc[cutoff, "gained"] == pytest.approx(gained, rel=0.1)
        lost = np.mean([max(own - v, 0.0) for v in volumes]) / own
        assert table.loc[cutoff, "lost"] == pytest.approx(lost, rel=0.1)


def test_a_set_without_realizations_has_no_dispersion(radial):
    alone = MeshSet(radial, "g", simulations=False)
    assert alone.simulations is None
    with pytest.raises(ValueError, match="no realizations"):
        alone.volume_dispersion()


# --------------------------------------------------------------------------- #
# categories
# --------------------------------------------------------------------------- #
def test_a_categorical_set_is_keyed_by_name():
    blocks = _slabs()
    bodies = MeshSet(blocks, "Rock", workers=2)
    assert list(bodies) == ["A", "B", "C"]
    assert bodies.kind == "category"
    with pytest.raises(KeyError, match="A, B, C"):
        bodies["D"]
    # the slabs meet at x = 20 and x = 50
    assert bodies["A"].bounding_box.max[0, 0] == pytest.approx(20.0)
    assert bodies["B"].bounding_box.min[0, 0] == pytest.approx(20.0)
    assert bodies["B"].bounding_box.max[0, 0] == pytest.approx(50.0)
    checked = bodies.check()
    assert np.allclose(checked[checked["kind"] == "overlap"]["volume"], 0.0,
                       atol=1e-6)
    # and together they fill the box to its edges: the caps are cut by the
    # box itself, where they used to round each edge by half a block and
    # leave 5% of this one uncovered
    gap = checked[checked["kind"] == "gap"]["share"].iloc[0]
    assert gap == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(TypeError, match="no bands"):
        bodies.bands


def test_a_categorical_realization_moves_its_contacts():
    blocks = _slabs(shifts=(-4.0, 0.0, 4.0))
    bodies = MeshSet(blocks, "Rock", workers=1)
    # A's draw lifted by 4 against B's moves their contact 2 m into B
    lifted = bodies.simulations[2]
    assert lifted["A"].bounding_box.max[0, 0] == pytest.approx(22.0, abs=0.5)
    lowered = bodies.simulations[0]
    assert lowered["A"].bounding_box.max[0, 0] == pytest.approx(18.0, abs=0.5)
    dispersion = bodies.volume_dispersion()
    assert dispersion.loc["A", "p90"] > dispersion.loc["A", "prediction"] \
        > dispersion.loc["A", "p10"]


def _rough(seed=0, n_sim=3):
    """Three categories around random centres, each realization's draws
    rough from block to block, so that all three compete at the contacts."""
    rng = np.random.default_rng(seed)
    blocks = geoml.data.BlockSet3D([0, 0, 0], [8, 8, 8], [10.0, 10.0, 10.0],
                                   discretization=(2, 2, 2), max_levels=1)
    blocks = blocks.split(np.flatnonzero(rng.random(blocks.n_data) < 0.3))
    xyz = np.asarray(blocks.coordinates)
    centres = rng.uniform(0.0, 75.0, (3, 3))
    smooth = -np.linalg.norm(xyz[:, None, :] - centres[None], axis=2) / 10.0
    draws = smooth[:, :, None] \
        + 0.3 * rng.standard_normal((len(xyz), 3, n_sim))
    blocks.add_rock_type_variable("Rock", labels=["A", "B", "C"])
    rock = blocks.variables["Rock"]
    skew = msm._category_fields(smooth, "largest")
    for j, name in enumerate("ABC"):
        rock.components[name].indicator_predicted.values[:] = skew[:, j]
        rock.components[name].allocate_simulations(n_sim)
        rock.components[name].simulations[:, :] = draws[:, j, :]
    rock.predicted.values[:] = np.argmax(smooth, axis=1)
    return blocks


def test_a_realizations_categories_are_contoured_together(monkeypatch):
    """A realization's categories come from one contour of its draws, each
    one's field read off the draws' corner means, so two categories meeting
    take their contact through the same points. Contoured one at a time on
    fields taken block by block, where the best rival was picked inside
    every block before the corners averaged, the bodies here overlapped by
    0.08 to 0.11% of the model and left 0.8 to 0.9% of it uncovered;
    together they overlap by a fortieth of that or less and leave a quarter.
    """
    blocks = _rough()
    box = float(np.prod(np.asarray(blocks.lattice_shape)
                        * np.asarray(blocks.base_step, dtype=float)))
    together = MeshSet(blocks, "Rock", workers=1)

    def one_at_a_time(*args, **kwargs):
        raise RuntimeError("each category on its own, as before")

    monkeypatch.setattr(geoml.data.BlockSet3D, "_contour_fields",
                        one_at_a_time)
    # and the failure is said, with what failed
    with pytest.warns(RuntimeWarning, match="each category on its own"):
        alone = MeshSet(blocks, "Rock", workers=1)

    def shares(checked):
        # of the model: `check()` gives an overlap as a share of the
        # smaller body
        return (checked[checked["kind"] == "overlap"]["volume"].sum() / box,
                checked[checked["kind"] == "gap"]["volume"].iloc[0] / box)

    for i in range(len(together.simulations)):
        overlap, gap = shares(together.simulations[i].check())
        overlap_alone, gap_alone = shares(alone.simulations[i].check())
        assert overlap_alone > 5e-4 and gap_alone > 5e-3
        assert overlap < overlap_alone / 20
        assert gap < gap_alone / 2
    # the prediction's bodies come from the likelihood's own fields, and
    # are contoured one at a time either way
    assert np.allclose(together.check()["volume"], alone.check()["volume"])


def test_the_priority_rule_lets_a_later_category_override():
    draws = np.array([[2.0, 1.0, -1.0],   # A and B positive: B wins
                      [3.0, -1.0, -2.0],  # only A positive: A
                      [0.5, 0.2, 0.1]])   # all positive: C, the last
    fields = msm._category_fields(draws, "priority")
    assert np.argmax(fields, axis=1).tolist() == [1, 0, 2]
    assert (fields > 0).sum(axis=1).tolist() == [1, 1, 1]
    largest = msm._category_fields(draws, "largest")
    assert np.argmax(largest, axis=1).tolist() == [0, 0, 0]
    # a tie is a contact: both categories read zero
    tied = msm._category_fields(np.array([[1.0, 1.0, -3.0]]), "largest")
    assert tied[0, :2].tolist() == [0.0, 0.0]


def test_a_priority_realization_leaves_no_ground_to_no_category():
    """Where every later draw is negative the first category holds the
    ground: B claims x < 20, C x > 50, and the 30 m between them, where both
    draws are negative, is A's whatever its own draw. Before, no body held
    it."""
    blocks = geoml.data.BlockSet3D([0, 0, 0], [8, 8, 8], [10.0, 10.0, 10.0],
                                   discretization=(2, 2, 2), max_levels=1)
    x = np.asarray(blocks.coordinates)[:, 0]
    blocks.add_rock_type_variable("Rock", labels=["A", "B", "C"])
    rock = blocks.variables["Rock"]
    draws = np.stack([np.full_like(x, -1.0), 20.0 - x, x - 50.0], axis=1)
    fields = msm._category_fields(draws, "priority")
    for j, name in enumerate("ABC"):
        rock.components[name].indicator_predicted.values[:] = fields[:, j]
        rock.components[name].allocate_simulations(1)
        rock.components[name].simulations[:, :] = draws[:, j:j + 1]
    rock.predicted.values[:] = np.argmax(fields, axis=1)
    bodies = MeshSet(blocks, "Rock", rule="priority", workers=1)
    realization = bodies.simulations[0]
    box = 80.0 ** 3
    checked = realization.check()
    gap = checked[checked["kind"] == "gap"]["volume"].sum()
    assert gap < 1e-6 * box
    # the box runs from -5 to 75 in x: A from 20 to 50, B and C the rest
    assert realization["A"].volume == pytest.approx(30.0 * 80 * 80, rel=1e-6)
    assert realization["B"].volume == pytest.approx(25.0 * 80 * 80, rel=1e-6)
    assert realization["C"].volume == pytest.approx(25.0 * 80 * 80, rel=1e-6)


def test_a_categorical_set_refuses_what_it_has_no_use_for():
    blocks = _slabs()
    with pytest.raises(ValueError, match="no use for cutoffs"):
        MeshSet(blocks, "Rock", cutoffs=[0.0])
    with pytest.raises(ValueError, match="no\\s+other side"):
        MeshSet(blocks, "Rock", close="below")
    with pytest.raises(TypeError, match="one category"):
        MeshSet(blocks, "Rock/A")
    with pytest.raises(ValueError, match="rule"):
        MeshSet(blocks, "Rock", rule="loudest")


# --------------------------------------------------------------------------- #
# check and repair
# --------------------------------------------------------------------------- #
def test_a_crossing_is_measured_exactly_and_repaired(shells):
    sticking_out = _box([60.0, 60.0, 60.0], [80.0, 80.0, 80.0])
    crossed = shells._derived({20.0: shells[20.0], 30.0: sticking_out,
                               40.0: shells[40.0]})
    checked = crossed.check()
    outside = checked.set_index("first").loc[30.0, "volume"]
    # all of the box but the corner of it the outer shell reaches
    expected = sticking_out.volume \
        - sticking_out.intersection(shells[20.0]).volume
    assert outside == pytest.approx(expected, rel=1e-6)
    # the 40 shell sits wholly outside the box standing in at 30
    assert checked.set_index("first").loc[40.0, "volume"] == pytest.approx(
        shells[40.0].volume, rel=1e-6)
    fixed = crossed.repair()
    assert np.allclose(fixed.check()["volume"], 0.0, atol=1e-6)
    assert fixed.repairs.loc[30.0] == pytest.approx(outside, rel=1e-6)
    assert fixed.repairs.loc[20.0] == 0.0
    # the set repaired from is left as it was
    assert crossed.check().set_index("first").loc[30.0, "volume"] > 0


def test_categories_overlapping_are_resolved_in_priority_order():
    blocks = _slabs()
    bodies = MeshSet(blocks, "Rock", simulations=False)
    wide = _box([-5.0, -5.0, -5.0], [30.0, 75.0, 75.0])
    overlapping = bodies._derived({"A": wide, "B": bodies["B"],
                                   "C": bodies["C"]})
    shared = overlapping.check().set_index(["first", "second"]).loc[
        ("A", "B"), "volume"]
    # a ten-metre strip of B, whole now that B's edges along it are square
    assert shared == pytest.approx(wide.intersection(bodies["B"]).volume,
                                   rel=1e-6)
    assert shared == pytest.approx(10.0 * 80.0 * 80.0, rel=1e-6)
    kept_b = overlapping.repair(priority=["B", "A", "C"])
    assert kept_b.repairs.loc["A"] == pytest.approx(shared, rel=1e-6)
    assert kept_b.repairs.loc["B"] == 0.0
    kept_a = overlapping.repair()
    assert kept_a.repairs.loc["B"] == pytest.approx(shared, rel=1e-6)
    with pytest.raises(ValueError, match="every category once"):
        overlapping.repair(priority=["A", "B"])


def test_repair_at_construction_leaves_every_set_consistent(radial):
    repaired = MeshSet(radial, "g", repair=True, workers=1)
    assert repaired.provenance["repaired"] is True
    assert np.allclose(repaired.repairs.to_numpy(), 0.0)
    assert np.allclose(repaired.simulations[3].check()["volume"], 0.0)


# --------------------------------------------------------------------------- #
# reports
# --------------------------------------------------------------------------- #
def test_the_table_measures_the_bands_against_the_blocks(radial, shells):
    table = shells.table(grade="g", density=2.5)
    values = radial.variables["g"].prediction.values.to_numpy()
    volume = radial.block_volume
    for (low, high), cutoff in zip(shells.bands, shells):
        band = shells.bands[(low, high)]
        share = msm._sub_block_shares(radial, msm._within_body(band))
        share = np.nan_to_num(share)
        weight = volume * share * 2.5
        assert table.loc[cutoff, "tonnage"] == pytest.approx(weight.sum(),
                                                             rel=1e-9)
        assert table.loc[cutoff, "mean"] == pytest.approx(
            np.sum(weight * values) / weight.sum(), rel=1e-9)
        # a block's grade here sits between the band's two cut-offs
        assert low - 2.0 <= table.loc[cutoff, "mean"] <= min(high, 50.0)
        sims = radial.variables["g"].simulations[:, :]
        metals = (weight[:, None] * sims).sum(axis=0)
        assert table.loc[cutoff, "metal_p50"] == pytest.approx(
            np.percentile(metals, 50), rel=1e-9)
    # the blocks clearing each cut-off, against the raw contour
    assert table.loc[30.0, "blocks_volume"] == pytest.approx(
        volume[values >= 30.0].sum())
    assert table.loc[30.0, "blocks_volume"] == pytest.approx(
        table.loc[30.0, "raw_volume"], rel=0.1)


def test_each_realization_s_own_bands_hold_its_own_metal(radial, shells):
    table = shells.realization_table(grade="g", density=2.0,
                                     simulations=[0, 4])
    assert list(table.index.get_level_values(0).unique()) == [0, 4]
    volume = radial.block_volume
    sims = radial.variables["g"].simulations[:, :]
    for number in (0, 4):
        own = shells.simulations[number]
        for (low, high), cutoff in zip(own.bands, own):
            band = own.bands[(low, high)]
            row = table.loc[(number, cutoff)]
            assert row["volume"] == pytest.approx(band.volume)
            share = np.nan_to_num(msm._sub_block_shares(
                radial, msm._within_body(band)))
            weight = volume * share * 2.0
            assert row["tonnage"] == pytest.approx(weight.sum(), rel=1e-9)
            assert row["metal"] == pytest.approx(
                np.sum(weight * sims[:, number]), rel=1e-9)
    # a realization lifted by two holds more metal at the top
    assert table.loc[(4, 40.0), "metal"] > table.loc[(0, 40.0), "metal"]


def test_a_block_s_share_is_exact_from_its_sub_blocks(radial, shells):
    body = shells.bands[(20.0, 30.0)]
    quick = msm._block_shares(radial, body)
    every = np.nan_to_num(msm._sub_block_shares(radial,
                                                msm._within_body(body)))
    assert np.array_equal(quick, every)


def test_probability_shells_nest_by_level(radial):
    likely = MeshSet.probability(radial, "g", 30.0, levels=(0.1, 0.5, 0.9))
    assert list(likely) == [0.1, 0.5, 0.9]
    assert likely[0.1].volume > likely[0.5].volume > likely[0.9].volume
    # three realizations of five clear 30 inside a radius of 20
    assert likely[0.5].volume == pytest.approx(_sphere(20.0), rel=0.1)
    assert likely.provenance["probability_of"] == "g/prediction"
    assert np.allclose(likely.check()["volume"], 0.0)
    unsure = MeshSet.probability(radial, "g", 30.0, levels=[0.5],
                                 side="below")
    assert unsure[0.5].volume > likely[0.5].volume


def test_connectivity_counts_the_pods_and_drop_pieces_removes_them():
    blocks = geoml.data.BlockSet3D([0, 0, 0], [8, 8, 8], [10.0, 10.0, 10.0],
                                   discretization=(2, 2, 2), max_levels=1)
    blocks = blocks.split(np.arange(blocks.n_data))
    points = np.asarray(blocks.coordinates)
    field = np.maximum(30.0 - np.linalg.norm(points - [20, 35, 35], axis=1),
                       12.0 - np.linalg.norm(points - [60, 35, 35], axis=1))
    blocks.add_continuous_variable("h", field)
    blocks.variables["h"].prediction.values[:] = field
    pods = MeshSet(blocks, "h", cutoffs=[5.0])
    table = pods.connectivity()
    assert table.loc[5.0, "pieces"] == 2
    small = _sphere(7.0)
    assert table.loc[5.0, "largest"] == pytest.approx(
        _sphere(25.0) / (_sphere(25.0) + small), rel=0.02)
    kept = pods.drop_pieces(4 * small)
    assert kept.connectivity().loc[5.0, "pieces"] == 1
    assert kept[5.0].volume == pytest.approx(pods[5.0].volume - small,
                                             rel=0.1)


def test_consecutive_shells_sit_as_far_apart_as_their_radii(shells):
    spacing = shells.spacing()
    assert spacing["inner"].tolist() == [30.0, 40.0]
    assert np.allclose(spacing["p50"], 10.0, atol=0.2)


def test_compare_measures_the_move_both_ways(shells):
    moved = shells.compare(shells.simulations[4])
    for cutoff in shells:
        assert moved.loc[cutoff, "moved_p50"] == pytest.approx(2.0, abs=0.2)
        assert moved.loc[cutoff, "gained"] == pytest.approx(
            _sphere(52.0 - cutoff) - _sphere(50.0 - cutoff), rel=0.1)
        assert moved.loc[cutoff, "lost"] == pytest.approx(0.0, abs=1.0)


def test_a_section_draws_each_shell_where_it_crosses(shells):
    lines = shells.section("Z", CENTRE)
    for cutoff, drawn in lines.items():
        assert len(drawn) == 1
        radius = np.linalg.norm(drawn[0][:, :2] - CENTRE, axis=1)
        assert np.median(radius) == pytest.approx(50.0 - cutoff, abs=0.3)
        assert np.allclose(drawn[0][:, 2], CENTRE)
    assert shells.section(2, 200.0) == {20.0: [], 30.0: [], 40.0: []}


def test_simplifying_keeps_the_shells_nested(shells):
    simple = shells.simplify(1.0)
    for cutoff in shells:
        assert len(simple[cutoff].triangles) < len(shells[cutoff].triangles)
        assert simple[cutoff].volume == pytest.approx(shells[cutoff].volume,
                                                      rel=0.05)
    assert np.allclose(simple.check()["volume"], 0.0, atol=1e-6)
    assert simple.provenance["simplify"] == 1.0
    assert simple.simulations is None


def test_clip_and_exclude_return_new_sets(shells):
    through_the_centre = _terrain(CENTRE)
    below = shells.clip(through_the_centre, "topography")
    assert list(below.limits) == ["topography"] and not shells.limits
    for cutoff in shells:
        assert below[cutoff].volume == pytest.approx(shells[cutoff].volume
                                                     / 2, rel=1e-3)
    both = below.exclude(_box([CENTRE, -10, -10], [90, 90, 90]), "east")
    table = both.table()
    assert list(table.columns[2:4]) == ["removed: topography",
                                        "removed: east"]
    assert both[20.0].volume == pytest.approx(shells[20.0].volume / 4,
                                              rel=1e-3)
    with pytest.raises(ValueError, match="already names"):
        both.clip(through_the_centre, "topography")


def test_assign_writes_the_band_every_location_falls_in(shells, radial):
    points = geoml.data.PointData.from_array(np.array(
        [[CENTRE, CENTRE, CENTRE + r] for r in (0.0, 15.0, 27.0, 36.0)]))
    shells.assign(points, "band")
    assert points.get_metadata("band").tolist() == ["≥ 40", "30–40",
                                                    "20–30", "< 20"]
    blocks = _radial(offsets=None)
    shells.assign(blocks, "band", fraction="share")
    shares = np.stack([blocks.get_metadata("share %s" % label)
                       for label in ("20–30", "30–40", "≥ 40")], axis=1)
    total = shares.sum(axis=1)
    radius = np.linalg.norm(np.asarray(blocks.coordinates) - CENTRE, axis=1)
    # the bands share out whatever of a block the outer shell holds: all of
    # a block well inside it, none of one well outside
    assert np.all((total >= 0.0) & (total <= 1.0 + 1e-12))
    assert np.allclose(total[radius < 25.0], 1.0)
    assert np.allclose(total[radius > 35.0], 0.0)


def test_crossed_by_marks_every_block_a_shell_passes_through(shells, radial):
    crossed = shells.crossed_by(radial)
    alone = np.zeros(radial.n_data, dtype=bool)
    for mesh in shells.values():
        alone |= radial.crossed_by(mesh)
    assert np.array_equal(crossed, alone) and crossed.any()


# --------------------------------------------------------------------------- #
# persistence and exports
# --------------------------------------------------------------------------- #
def test_a_set_reads_back_whole_from_its_store(shells, radial, tmp_path):
    path = str(tmp_path / "shells.zarr")
    shells.to_zarr(path)
    back = MeshSet.open(path, data=radial)
    assert list(back) == list(shells)
    for cutoff in shells:
        assert back[cutoff].volume == pytest.approx(shells[cutoff].volume,
                                                    rel=1e-12)
    assert back.simulations[4][30.0].volume == pytest.approx(
        shells.simulations[4][30.0].volume, rel=1e-12)
    assert back.volume_dispersion().equals(shells.volume_dispersion())
    assert back.table()["blocks_volume"].equals(
        shells.table()["blocks_volume"])
    # every mesh in the store is a container of its own
    alone = Solid3D.open(os.path.join(path, "simulations", "4", "30.0"))
    assert alone.provenance["realization"] == 4
    assert alone.provenance["source"] == "g/prediction"
    without = MeshSet.open(path)
    assert "blocks_volume" not in without.table()


def test_a_store_given_at_construction_is_the_set_s_own(radial, tmp_path):
    path = str(tmp_path / "given.zarr")
    made = MeshSet(radial, "g", workers=1, store=path)
    assert MeshSet.open(path).realization_volumes().equals(
        made.realization_volumes())
    del made
    gc.collect()
    assert os.path.isdir(path)


_DESCRIPTION = sorted([
    "close", "complete", "corners", "digests", "excluded", "failures",
    "format", "groups", "keys", "kind", "levels", "limits", "measures",
    "name", "nudge", "numbers", "paired", "path", "planned", "provenance",
    "realization", "repairs",
    "rule", "shift", "simplify", "summary", "supersample", "taken", "unit"])


def test_the_store_is_laid_out_as_its_reference_page_says(shells, tmp_path):
    """Other programs read a set's store without geoML, following
    `docs/source/reference/stores.md`. A change to what is written here
    changes that page -- and `_STORE_FORMAT`, where a reader of the old
    layout would misread the new one."""
    path = str(tmp_path / "shells.zarr")
    shells.to_zarr(path)
    root = zarr.open_group(path, mode="r")

    assert list(root.attrs) == ["geoml_meshset"]
    meta = root.attrs["geoml_meshset"]
    assert msm._STORE_FORMAT == 2 and meta["format"] == 2
    assert meta["complete"] is True
    assert sorted(meta) == _DESCRIPTION
    assert meta["groups"] == ["20.0", "30.0", "40.0"]
    assert sorted(name for name, _ in root.groups()) \
        == ["prediction", "simulations"]
    assert sorted(name for name, _ in root["simulations"].groups()) \
        == sorted(str(n) for n in meta["numbers"])

    meshes = ["prediction/%s" % g for g in meta["groups"]] \
        + ["simulations/%d/%s" % (n, g)
           for n in meta["numbers"] for g in meta["groups"]]
    for name in meshes:
        mesh = root[name]
        assert sorted(a for a, _ in mesh.arrays()) \
            == ["_coordinates", "_normals", "_triangles"]
        assert mesh["_coordinates"].dtype == np.float64
        assert mesh["_normals"].shape == mesh["_coordinates"].shape
        assert np.issubdtype(mesh["_triangles"].dtype, np.integer)
        container = mesh.attrs["geoml"]
        assert container["geoml_format"] == 2
        assert container["container"]["class"] == "Solid3D"


def test_a_rewrite_keeps_the_attributes_other_programs_wrote(shells, tmp_path):
    """A program annotating the store -- a provenance hash, say -- does so on
    its root; geoML's own description is `geoml_meshset`."""
    path = str(tmp_path / "shells.zarr")
    shells.to_zarr(path)
    zarr.open_group(path, mode="r+").attrs["geoscape/hash"] = "abc123"
    shells.to_zarr(path)

    assert dict(zarr.open_group(path, mode="r").attrs)["geoscape/hash"] \
        == "abc123"
    assert list(MeshSet.open(path)) == list(shells)


def test_a_realization_is_never_written_over_the_store_it_reads(radial,
                                                                tmp_path):
    """One realization's set reads its meshes from its parent's store, and
    writing it there would empty the store before reading them."""
    path = str(tmp_path / "given.zarr")
    made = MeshSet(radial, "g", workers=1, store=path)
    with pytest.raises(ValueError, match="reads its arrays"):
        made.simulations[2].to_zarr(path)
    assert MeshSet.open(path).realization_volumes().equals(
        made.realization_volumes())


def test_the_temporary_store_goes_with_the_set(radial):
    made = MeshSet(radial, "g", workers=1)
    store = made._store
    view = made.simulations[2]
    del made
    gc.collect()
    # a realization's set keeps the store alive as long as it is held
    assert os.path.isdir(store) and view[30.0].n_data > 0
    del view
    gc.collect()
    assert not os.path.exists(store)


def test_limits_travel_with_the_store(radial, tmp_path):
    cut = MeshSet(radial, "g", limits={"topography": _terrain(CENTRE)},
                  simulations=False)
    path = str(tmp_path / "cut.zarr")
    cut.to_zarr(path)
    back = MeshSet.open(path)
    assert list(back.limits) == ["topography"]
    assert isinstance(back.limits["topography"], DTM3D)
    assert back.table()["removed: topography"].equals(
        cut.table()["removed: topography"])


def test_a_contour_records_where_it_came_from(radial, tmp_path):
    shell = radial.get_contour("g", 30.0, close="above", simplify=0.5)
    assert shell.provenance == {"source": "g/prediction", "value": 30.0,
                                "close": "above", "supersample": 0,
                                "simplify": 0.5}
    path = str(tmp_path / "shell.zarr")
    shell.to_zarr(path)
    assert Solid3D.open(path).provenance == shell.provenance


def test_one_dxf_holds_a_layer_per_cutoff(shells, tmp_path):
    path = str(tmp_path / "shells.dxf")
    shells.export_dxf(path)
    document = ezdxf.readfile(path)
    layers = {layer.dxf.name for layer in document.layers}
    assert {"g ge 20", "g ge 30", "g ge 40"} <= layers
    meshes = document.modelspace().query("MESH")
    assert len(meshes) == 3
    assert sorted(m.dxf.layer for m in meshes) == ["g ge 20", "g ge 30",
                                                   "g ge 40"]


def test_the_set_writes_into_a_geoh5_workspace(shells, tmp_path):
    pytest.importorskip("geoh5py")
    path = str(tmp_path / "shells.geoh5")
    shells.to_geoh5(path, folder="Shells", simulations=[4])
    listed = geoml.data.geoh5.contents(path)
    assert {"Shells/g >= 20", "Shells/g >= 30", "Shells/g >= 40",
            "Shells/simulations/4/g >= 30"} <= set(listed)


def test_a_scene_and_a_multiblock_name_every_mesh(shells):
    blocks = shells.as_pyvista()
    assert blocks.keys() == ["g >= 20", "g >= 30", "g >= 40"]
    class Recorder:
        # stands in for a pyvista Plotter, so nothing asks for OpenGL
        def __init__(self):
            self.added = []

        def add_mesh(self, mesh, **kwargs):
            self.added.append(kwargs["label"])

    recorder = shells.plot(Recorder())
    assert recorder.added == ["g >= 20", "g >= 30", "g >= 40"]


def test_a_grid_makes_a_set_too():
    grid = geoml.data.Grid3D([0, 0, 0], [20, 20, 20], [3.0, 3.0, 3.0])
    distance = np.linalg.norm(np.asarray(grid.coordinates) - 28.5, axis=1)
    grid.add_continuous_variable("g", 50.0 - distance)
    grid.variables["g"].prediction.values[:] = 50.0 - distance
    shells = MeshSet(grid, "g", cutoffs=[30.0, 40.0])
    assert shells[30.0].volume == pytest.approx(_sphere(20.0), rel=0.03)
    assert shells[40.0].volume < shells[30.0].volume


def test_anything_but_a_block_model_or_grid_is_refused():
    points = geoml.data.PointData.from_array(np.zeros((3, 3)))
    with pytest.raises(TypeError, match="block model or a three"):
        MeshSet(points, "g", cutoffs=[1.0])


# --------------------------------------------------------------------------- #
# the figures
# --------------------------------------------------------------------------- #
def test_the_figures_read_what_the_set_measured(shells, radial):
    panel = prep.volume_dispersion(shells)
    assert panel["labels"] == ["20", "30", "40"]
    assert [len(v) for v in panel["values"]] == [5, 5, 5]
    relative = prep.volume_dispersion(shells, relative=True)
    assert np.allclose(relative["prediction"], 1.0)
    connected = prep.connectivity(shells)
    assert np.allclose(connected["largest"], 1.0)
    assert connected["band"] is not None
    section = prep.mesh_section(shells, "Z", CENTRE,
                                variable=radial.variables["g"])
    assert set(section["lines"]) == {"20", "30", "40"}
    assert section["axes"] == ("X", "Y")
    image = section["image"]["values"]
    assert np.nanmax(image) == pytest.approx(50.0, abs=5.0)


@pytest.mark.parametrize("kind", ["box", "violin", "jitter"])
def test_both_backends_draw_the_volume_dispersion(shells, radial, kind):
    import matplotlib.pyplot as plt
    figure = geoml.plots.Explorer(radial).volume_dispersion(shells, kind=kind)
    assert figure.axes[0].get_ylim()[0] == 0.0
    plt.close(figure)
    drawn = geoml.plots.Interactive(radial).volume_dispersion(shells,
                                                              kind=kind)
    names = {trace.name for trace in drawn.data}
    assert names == {"realizations", "prediction"}


def test_both_backends_draw_connectivity_and_a_section(shells, radial):
    import matplotlib.pyplot as plt
    explorer = geoml.plots.Explorer(radial, continuous="g")
    for figure in (explorer.connectivity(shells),
                   explorer.section(shells, "Z", CENTRE)):
        plt.close(figure)
    interactive = geoml.plots.Interactive(radial, continuous="g")
    connected = interactive.connectivity(shells)
    assert len(connected.data) == 5
    section = interactive.section(shells, "Z", CENTRE)
    assert [trace.type for trace in section.data] == ["heatmap", "scatter",
                                                      "scatter", "scatter"]


# --------------------------------------------------------------------------- #
# a store that opens before the build has finished (0.7.0)
# --------------------------------------------------------------------------- #
class _Stop(Exception):
    """A cancel raised by a progress callback."""


def test_a_finished_build_says_it_is_complete(radial, tmp_path):
    path = str(tmp_path / "whole.zarr")
    made = MeshSet(radial, "g", workers=1, store=path)
    assert made.complete is True
    with warnings.catch_warnings():
        warnings.simplefilter("error")      # nothing to warn about
        assert MeshSet.open(path).complete is True


def test_a_cancelled_build_leaves_a_store_that_opens(radial, tmp_path):
    """`to_zarr` wrote the description once, at the end, so until then
    `open` raised a bare KeyError: a contour cancelled or killed after
    hours left nothing readable, however many realizations it had made."""
    path = str(tmp_path / "partial.zarr")

    def stop_after_two(event):
        if event.task == "mesh_set" and event.unit == "realization" \
                and event.done >= 2:
            raise _Stop()

    with pytest.raises(_Stop):
        with geoml.progress(stop_after_two):
            MeshSet(radial, "g", workers=1, store=path)

    with pytest.warns(UserWarning, match="did not finish"):
        reopened = MeshSet.open(path, data=radial)
    assert reopened.complete is False
    # what it holds is what finished, and it is readable
    assert len(reopened._numbers) == 2
    assert reopened.realization_volumes().shape[0] == 2
    for number in reopened._numbers:
        assert reopened.simulations[number][30.0].volume > 0.0


def test_a_partial_store_measures_over_what_it_holds(radial, tmp_path):
    """The measure tables are allocated for every realization up front, so
    a description written mid-build must name the rows that are filled --
    otherwise every report reads NaN for the ones still to come."""
    path = str(tmp_path / "counted.zarr")

    def stop_after_three(event):
        if event.task == "mesh_set" and event.unit == "realization" \
                and event.done >= 3:
            raise _Stop()

    with pytest.raises(_Stop):
        with geoml.progress(stop_after_three):
            MeshSet(radial, "g", workers=1, store=path)

    with pytest.warns(UserWarning):
        reopened = MeshSet.open(path, data=radial)
    volumes = reopened.realization_volumes()
    assert volumes.shape[0] == 3
    assert np.all(np.isfinite(np.asarray(volumes, dtype=float)))


def test_a_store_of_the_older_format_still_opens(radial, tmp_path):
    """Format 1 had no way to say `complete`: a build wrote its description
    once, at the end, so every store that existed was a finished one."""
    path = str(tmp_path / "old.zarr")
    MeshSet(radial, "g", workers=1).to_zarr(path)

    root = zarr.open_group(path, mode="a")
    meta = dict(root.attrs["geoml_meshset"])
    meta["format"] = 1
    del meta["complete"]
    root.attrs["geoml_meshset"] = meta

    reopened = MeshSet.open(path)
    assert reopened.complete is True
    assert reopened.realization_volumes().shape[0] == len(OFFSETS)


# --------------------------------------------------------------------------- #
# a limit that is another set's body, realization by realization
# --------------------------------------------------------------------------- #
def _two_fields():
    """The radial model with a second grade, `h`: the same field, its
    realizations shifted the other way round, so a sphere of `h` grows
    where the same realization's sphere of `g` shrinks."""
    blocks = _radial()
    field = np.asarray(blocks.variables["g"].prediction.values)
    blocks.add_continuous_variable("h", field)
    var = blocks.variables["h"]
    var.prediction.values[:] = field
    var.allocate_simulations(len(OFFSETS))
    var.simulations[:, :] = field[:, None] + OFFSETS[None, ::-1]
    return blocks


@pytest.fixture(scope="module")
def paired(tmp_path_factory):
    """`h` at 40, a sphere of radius 10 less each realization's offset, in
    a store of its own; and `g` at 20, radius 30 plus the offset, cut to
    it realization by realization."""
    folder = tmp_path_factory.mktemp("paired")
    blocks = _two_fields()
    core = MeshSet(blocks, "h", cutoffs=[40.0], workers=2,
                   store=str(folder / "core.zarr"))
    cut = MeshSet(blocks, "g", cutoffs=[20.0],
                  limits={"core": (core, 40.0)}, workers=2,
                  store=str(folder / "cut.zarr"))
    return blocks, core, cut, folder


def test_each_realization_is_cut_by_its_own_body_of_the_other_set(paired):
    """GeoScape's item 52. Every sphere of `g` at 20 holds the same
    realization's sphere of `h` at 40, so what is left is that sphere:
    radius 12 where the offset is -2 and 8 where it is +2, and never the
    prediction's 10 for all of them."""
    blocks, core, cut, _ = paired
    assert cut[20.0].volume == pytest.approx(core[40.0].volume, rel=1e-6)
    volumes = []
    for i in range(len(OFFSETS)):
        own = core.simulations[i][40.0].volume
        volumes.append(cut.simulations[i][20.0].volume)
        assert volumes[i] == pytest.approx(own, rel=1e-6)
        assert volumes[i] == pytest.approx(_sphere(10.0 - OFFSETS[i]),
                                           rel=0.08)
    assert volumes[0] > 1.5 * core[40.0].volume > 1.5 * 1.5 * volumes[-1]
    assert not cut.failures
    # what the cut took, realization by realization
    raw = cut._measured()["raw"][:, 0]
    np.testing.assert_allclose(cut._taken[0, :, 0], raw - np.array(volumes),
                               rtol=1e-6)


def test_a_paired_exclusion_takes_each_realization_s_own_body_away(paired):
    blocks, core, _, folder = paired
    hollow = MeshSet(blocks, "g", cutoffs=[20.0],
                     exclude={"core": (core, 40.0)}, workers=1,
                     store=str(folder / "hollow.zarr"))
    for i in range(len(OFFSETS)):
        whole = hollow._measured()["raw"][i, 0]
        assert hollow.simulations[i][20.0].volume == pytest.approx(
            whole - core.simulations[i][40.0].volume, rel=1e-6)


def test_workers_and_one_process_pair_the_same_bodies(paired):
    blocks, core, cut, folder = paired
    alone = MeshSet(blocks, "g", cutoffs=[20.0],
                    limits={"core": (core, 40.0)}, workers=1,
                    store=str(folder / "alone.zarr"))
    np.testing.assert_array_equal(alone._measured()["volume"],
                                  cut._measured()["volume"])


def test_a_paired_set_says_so_and_opens_with_its_pairing(paired):
    blocks, core, cut, folder = paired
    assert cut.provenance["paired"] == {
        "core": {"store": os.path.abspath(str(folder / "core.zarr")),
                 "key": 40.0}}
    assert "each realization by its own core" in str(cut)
    # a realization's limit is the body that cut it
    assert cut.simulations[0].limits["core"].volume == pytest.approx(
        core.simulations[0][40.0].volume)
    assert cut.limits["core"].volume == pytest.approx(core[40.0].volume)

    back = MeshSet.open(str(folder / "cut.zarr"))
    assert back._paired == cut._paired
    assert back.simulations[4].limits["core"].volume == pytest.approx(
        core.simulations[4][40.0].volume)
    assert back.simulations[4][20.0].volume == pytest.approx(
        cut.simulations[4][20.0].volume)


def test_a_pairing_is_refused_before_anything_is_contoured(paired, tmp_path,
                                                           monkeypatch):
    blocks, core, _, folder = paired

    def never(*args, **kwargs):
        raise AssertionError("a contour was made")

    monkeypatch.setattr(msm, "_shell", never)
    few = MeshSet.open(str(folder / "core.zarr"))
    few._numbers = few._numbers[:2]
    with pytest.raises(ValueError, match="holds 2 realizations, without "
                                         "2, 3, 4 of the 5"):
        MeshSet(blocks, "g", cutoffs=[20.0], limits={"core": (few, 40.0)})
    with pytest.raises(KeyError):
        MeshSet(blocks, "g", cutoffs=[20.0], limits={"core": (core, 35.0)})
    with pytest.raises(TypeError, match=r"as \(set, key\)"):
        MeshSet(blocks, "g", cutoffs=[20.0],
                limits={"core": (core[40.0], 40.0)})
    with pytest.raises(ValueError, match="one realization's set"):
        MeshSet(blocks, "g", cutoffs=[20.0],
                limits={"core": (core.simulations[0], 40.0)})
    with pytest.raises(ValueError, match="would be written over"):
        MeshSet(blocks, "g", cutoffs=[20.0], limits={"core": (core, 40.0)},
                store=str(folder / "core.zarr"))


def test_a_set_kept_in_a_temporary_store_cannot_be_paired():
    blocks = _two_fields()
    core = MeshSet(blocks, "h", cutoffs=[40.0], simulations=[0, 1],
                   workers=1)
    with pytest.raises(ValueError, match="build that set with `store=`"):
        MeshSet(blocks, "g", cutoffs=[20.0], limits={"core": (core, 40.0)},
                simulations=[0, 1])
    # the prediction alone reads nothing from a store
    alone = MeshSet(blocks, "g", cutoffs=[20.0],
                    limits={"core": (core, 40.0)}, simulations=False)
    assert alone[20.0].volume == pytest.approx(core[40.0].volume, rel=1e-6)


def test_a_body_the_other_set_could_not_make_fails_its_realization(paired):
    blocks, core, _, folder = paired
    broken = MeshSet.open(str(folder / "core.zarr"))
    broken._failures = [{"realization": 3, "key": 40.0, "error": "planted"}]
    with pytest.warns(UserWarning, match="1 realization shell could not"):
        cut = MeshSet(blocks, "g", cutoffs=[20.0],
                      limits={"core": (broken, 40.0)}, workers=1,
                      store=str(folder / "broken.zarr"))
    assert [(f["realization"], f["key"]) for f in cut.failures] \
        == [(3, 20.0)]
    assert "could not be made in realization 3" in cut.failures[0]["error"]
    assert np.isnan(cut._measured()["volume"][3, 0])
    assert np.isfinite(cut._measured()["volume"][[0, 1, 2, 4], 0]).all()


# --------------------------------------------------------------------------- #
# a build that stopped, finished in its own store (0.10.10)
# --------------------------------------------------------------------------- #
def _stop_at(count):
    def stop(event):
        if event.task == "mesh_set" and event.unit == "realization" \
                and event.done >= count:
            raise _Stop()
    return stop


def _stopped(data, where, count, **kwargs):
    """A build of `data` into `where` cancelled once `count` realizations
    are in."""
    with pytest.raises(_Stop):
        with geoml.progress(_stop_at(count)):
            MeshSet(data, store=where, **kwargs)


def _description(path):
    return dict(zarr.open_group(path, mode="r").attrs["geoml_meshset"])


def _assert_same_store(one, two):
    """The description and every realization's meshes, to the bit."""
    a, b = _description(one), _description(two)
    for name in ("complete", "keys", "numbers", "planned", "digests",
                 "measures", "taken", "summary", "nudge"):
        assert a[name] == b[name], name

    def order(failures):
        return sorted(failures, key=lambda f: (f["realization"],
                                               str(f["key"])))

    assert order(a["failures"]) == order(b["failures"])
    for number in a["numbers"]:
        for group in a["groups"]:
            name = "simulations/%d/%s" % (number, group)
            x, y = msm._read_mesh(one, name), msm._read_mesh(two, name)
            np.testing.assert_array_equal(np.asarray(x.coordinates),
                                          np.asarray(y.coordinates))
            np.testing.assert_array_equal(np.asarray(x.triangles),
                                          np.asarray(y.triangles))


def test_a_stopped_build_resumed_is_the_build_that_ran_through(radial,
                                                                tmp_path):
    """GeoScape's item 54. The realizations the build finished stay as
    they are, the rest are contoured into the same store, and the store
    is the one a build that never stopped writes."""
    whole = str(tmp_path / "whole.zarr")
    MeshSet(radial, "g", workers=1, store=whole)
    path = str(tmp_path / "stopped.zarr")
    _stopped(radial, path, 2, path="g", workers=1)
    assert _description(path)["planned"] == list(range(len(OFFSETS)))
    with pytest.warns(UserWarning, match="holds 2 of the 5 realizations"):
        MeshSet.open(path)

    events = []
    with geoml.progress(events.append):
        resumed = MeshSet.resume(path, radial, workers=1)
    assert resumed.complete is True
    _assert_same_store(path, whole)
    # the count goes on from what the store held
    counts = [(e.done, e.total) for e in events
              if e.task == "mesh_set" and e.unit == "realization"]
    assert counts[0] == (2, len(OFFSETS))
    assert counts[-1] == (len(OFFSETS), len(OFFSETS))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert MeshSet.open(path).complete is True


def test_a_resume_can_stop_and_be_resumed_again(radial, tmp_path):
    """Workers finish in any order, so what a stopped store holds is any
    few of the realizations, and a resume can be stopped in its turn."""
    whole = str(tmp_path / "whole.zarr")
    MeshSet(radial, "g", workers=1, store=whole)
    path = str(tmp_path / "twice.zarr")
    _stopped(radial, path, 2, path="g", workers=2)
    with pytest.raises(_Stop):
        with geoml.progress(_stop_at(4)):
            MeshSet.resume(path, radial, workers=2)
    assert len(_description(path)["numbers"]) >= 4
    assert _description(path)["complete"] is False
    MeshSet.resume(path, radial, workers=2)
    _assert_same_store(path, whole)


def test_a_finished_store_is_opened_and_nothing_contoured(radial, tmp_path,
                                                          monkeypatch):
    path = str(tmp_path / "done.zarr")
    MeshSet(radial, "g", simulations=[0, 1], workers=1, store=path)

    def never(*args, **kwargs):
        raise AssertionError("contoured")

    monkeypatch.setattr(msm, "_shell", never)
    again = MeshSet.resume(path, radial)
    assert again.complete is True and again._numbers == [0, 1]
    assert MeshSet.resume(path, radial, simulations=[1])._numbers == [0, 1]
    with pytest.raises(ValueError, match="does not add"):
        MeshSet.resume(path, radial, simulations=True)


def test_another_block_model_is_refused(tmp_path):
    path = str(tmp_path / "stopped.zarr")
    _stopped(_radial(), path, 2, path="g", workers=1)

    moved = _radial()
    moved.variables["g"].prediction.values[:] += 1.0
    with pytest.raises(ValueError, match="other values"):
        MeshSet.resume(path, moved, workers=1)
    # the same prediction, other realizations under the same name
    redrawn = _radial(offsets=OFFSETS + 0.25)
    with pytest.raises(ValueError, match="other realizations"):
        MeshSet.resume(path, redrawn, workers=1)
    other = geoml.data.BlockSet3D([0, 0, 0], [8, 8, 4], [10.0, 10.0, 10.0],
                                  discretization=(2, 2, 2), max_levels=2)
    other = other.split(np.arange(other.n_data))
    distance = np.linalg.norm(np.asarray(other.coordinates) - CENTRE,
                              axis=1)
    field = 50.0 - distance
    other.add_continuous_variable("g", field)
    other.variables["g"].prediction.values[:] = field
    other.variables["g"].allocate_simulations(len(OFFSETS))
    other.variables["g"].simulations[:, :] = field[:, None]
    other.variables["g"].set_cutoffs([20.0, 30.0, 40.0])
    with pytest.raises(ValueError, match="another shape"):
        MeshSet.resume(path, other, workers=1)
    # nothing was written over: the right model still finishes it
    assert len(_description(path)["numbers"]) == 2
    MeshSet.resume(path, _radial(), workers=1)
    assert _description(path)["complete"] is True


def test_an_older_store_is_told_which_realizations_it_was_for(radial,
                                                              tmp_path):
    """A store written before 0.10.10 records neither the realizations it
    was to hold nor its draws."""
    whole = str(tmp_path / "whole.zarr")
    MeshSet(radial, "g", workers=1, store=whole)
    path = str(tmp_path / "old.zarr")
    _stopped(radial, path, 2, path="g", workers=1)
    root = zarr.open_group(path, mode="a")
    meta = dict(root.attrs["geoml_meshset"])
    del meta["planned"], meta["digests"]
    root.attrs["geoml_meshset"] = meta

    with pytest.raises(ValueError, match="pass simulations="):
        MeshSet.resume(path, radial, workers=1)
    with pytest.warns(UserWarning, match="could not be checked"):
        resumed = MeshSet.resume(path, radial, simulations=True, workers=1)
    assert resumed._numbers == list(range(len(OFFSETS)))
    np.testing.assert_array_equal(resumed._measured()["volume"],
                                  MeshSet.open(whole)._measured()["volume"])


def test_a_failed_shell_is_kept_and_not_tried_again(radial, tmp_path,
                                                    monkeypatch):
    original = msm._shell

    def failing(message):
        def shell(data, values, level, *args, **kwargs):
            # realization 0 is the only one staying under 44
            if level == 30.0 and np.nanmax(values) < 44.0:
                raise RuntimeError(message)
            return original(data, values, level, *args, **kwargs)
        return shell

    monkeypatch.setattr(msm, "_shell", failing("planted"))
    path = str(tmp_path / "failed.zarr")
    _stopped(radial, path, 2, path="g", workers=1)
    monkeypatch.setattr(msm, "_shell", failing("tried again"))
    with pytest.warns(UserWarning, match="could not be made"):
        resumed = MeshSet.resume(path, radial, workers=1)
    assert resumed.failures == [{"realization": 0, "key": 30.0,
                                 "error": "RuntimeError: planted"}]


def test_a_categorical_set_resumes(tmp_path):
    blocks = _slabs()
    whole = str(tmp_path / "whole.zarr")
    MeshSet(blocks, "Rock", workers=1, store=whole)
    path = str(tmp_path / "stopped.zarr")
    _stopped(blocks, path, 1, path="Rock", workers=1)
    MeshSet.resume(path, blocks, workers=1)
    _assert_same_store(path, whole)


def test_a_set_cut_by_another_set_resumes_with_its_pairing(paired):
    blocks, core, cut, folder = paired
    path = str(folder / "stopped_cut.zarr")
    _stopped(blocks, path, 2, path="g", cutoffs=[20.0],
             limits={"core": (core, 40.0)}, workers=1)
    resumed = MeshSet.resume(path, blocks, workers=1)
    assert resumed._paired == cut._paired
    np.testing.assert_array_equal(resumed._measured()["volume"],
                                  cut._measured()["volume"])


def test_a_store_of_fields_is_contoured_by_the_largest_field():
    """A variable whose realizations are category fields (`realizations ==
    "fields"`, every prediction since 0.12.4) is contoured by the largest
    field whatever rule is passed, the likelihood's rule having been applied
    when the fields were made; an ordered rock type of fields is contoured
    like any other."""
    blocks = _slabs()
    rock = blocks.variables["Rock"]
    rock.realizations = "fields"
    assert MeshSet(blocks, "Rock", rule="priority", workers=1).rule \
        == "largest"
    blocks = _slabs()
    assert MeshSet(blocks, "Rock", rule="priority", workers=1).rule \
        == "priority"
