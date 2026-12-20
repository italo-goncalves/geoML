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
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""A logged class column read as each class's share of a row: one share
per class, the contacts as rows holding half of each of their two classes,
and the shares compositing keeps -- a rock type since 0.12.4, a mass
fraction under `classes_as="mass_fraction"`."""

import numpy as np
import pandas as pd
import pytest

from geoml.data.drillhole import DrillholeData
from geoml.data.variables import MassFractionVariable, RockTypeVariable


def _fractions(point, name="rock"):
    """Each class's share of each row as stored, NaN where missing: a rock
    type's indicators, or a mass fraction's parts."""
    variable = point.variables[name]
    column = "measurements" if isinstance(variable, MassFractionVariable) \
        else "indicator"
    return np.stack([getattr(variable.components[label], column).values
                     .to_numpy() for label in variable.labels],
                    axis=1).astype(float)


def _holes(rows=None, length=40.0):
    collar = pd.DataFrame({"HoleID": ["H1"], "X": [0.0], "Y": [0.0],
                           "Z": [100.0], "Length": [length], "Dip": [90.0],
                           "Azimuth": [0.0]})
    holes = DrillholeData(collar, hole="HoleID", x="X", y="Y", z="Z",
                          length="Length", dip="Dip", azimuth="Azimuth")
    # A 0-10, B 10-14, unlogged 14-16, B 16-20, gap 20-22, C 22-30
    rows = rows if rows is not None else {
        "From": [0.0, 10.0, 14.0, 16.0, 22.0],
        "To": [10.0, 14.0, 16.0, 20.0, 30.0],
        "Rock": ["A", "B", None, "B", "C"]}
    holes.add_intervals("log", pd.DataFrame({"HoleID": "H1", **rows}),
                        hole="HoleID", fr="From", to="To",
                        categorical="Rock")
    return holes


def test_a_log_gives_one_class_a_row_and_a_point_at_each_contact():
    point = _holes().as_point_data(classes={"rock": "Rock"})
    variable = point.variables["rock"]
    assert list(variable.labels) == ["A", "B", "C"]
    values = _fractions(point)
    depth = point.get_metadata("DEPTH")
    length = point.get_metadata("LENGTH")
    # the one contact is A|B at 10: B meets an unlogged stretch at 14 and
    # 16, and a gap at 20 and 22, and none of those is a contact
    contact = length == 0
    assert contact.sum() == 1
    assert depth[contact] == pytest.approx([10.0])
    assert np.allclose(values[contact], [[0.5, 0.5, 0.0]])
    logged = ~contact & np.all(np.isfinite(values), axis=1)
    assert np.allclose(values[logged].sum(axis=1), 1)
    assert set(np.unique(values[logged])) == {0.0, 1.0}
    # the rows run down the hole, the contact between its neighbours
    assert np.all(np.diff(depth) > 0)
    # the class column became a rock type holding its shares, and nothing
    # else
    assert "Rock" not in point.variables
    assert isinstance(variable, RockTypeVariable)
    assert variable.fractional


def test_a_contact_takes_its_length_half_from_each_neighbour():
    point = _holes().as_point_data(classes={"rock": "Rock"}, piece=0.5,
                                   contact_length=1.0)
    depth = point.get_metadata("DEPTH")
    length = point.get_metadata("LENGTH")
    values = _fractions(point)
    contact = np.isclose(values[:, 0], 0.5)
    assert depth[contact] == pytest.approx([10.0])
    assert length[contact] == pytest.approx([1.0])
    # A loses 0.5 at its bottom, B 0.5 at its top, and both keep their
    # class whole
    a = np.isclose(values[:, 0], 1)
    b = np.isclose(values[:, 1], 1) & np.isclose(depth, 12.25)
    assert length[a] == pytest.approx([9.5])
    assert length[b] == pytest.approx([3.5])
    # the contact is a support of its own, cut like any other row
    _, weights, _ = point.support
    assert (weights[contact] > 0).sum() == 2


def test_a_contact_never_takes_more_than_half_a_neighbour():
    rows = {"From": [0.0, 10.0, 10.4], "To": [10.0, 10.4, 20.0],
            "Rock": ["A", "B", "A"]}
    point = _holes(rows).as_point_data(classes={"rock": "Rock"}, piece=0.1,
                                       contact_length=1.0)
    length = point.get_metadata("LENGTH")
    values = _fractions(point)
    contact = np.isclose(values[:, 0], 0.5)
    # the 0.4 interval gives 0.2 to each of its contacts and keeps nothing
    # of its own but what is between them
    assert length[contact] == pytest.approx([0.4, 0.4])
    middle = np.isclose(values[:, 1], 1)
    assert length[middle] == pytest.approx([0.0])
    assert np.all(length >= 0)


def test_the_conversion_refuses_what_it_cannot_honour():
    holes = _holes()
    with pytest.raises(ValueError, match="contacts=True"):
        holes.as_point_data(classes={"rock": "Rock"}, contacts=True)
    with pytest.raises(ValueError, match="piece"):
        holes.as_point_data(classes={"rock": "Rock"}, contact_length=1.0)
    with pytest.raises(ValueError, match="not a categorical column"):
        holes.as_point_data(classes={"rock": "Nothing"})


def test_a_composite_keeps_each_class_share_and_makes_no_contacts():
    composited = _holes().composite_fixed(5.0)
    table = composited.intervals["log"]
    assert "Rock" in table.value_columns
    assert not any("share" in str(c) for c in table.value_columns)
    point = composited.as_point_data(classes={"rock": "Rock"})
    variable = point.variables["rock"]
    values = _fractions(point)
    depth = point.get_metadata("DEPTH")
    # 10-15 holds B over 10-14 and nothing logged over 14-15: B whole
    row = np.isclose(depth, 12.5)
    assert np.allclose(values[row], [[0.0, 1.0, 0.0]])
    # 20-25 holds a gap and C over 22-25: C whole of what is logged
    row = np.isclose(depth, 22.5)
    assert np.allclose(values[row], [[0.0, 0.0, 1.0]])
    # no row is a contact, and every row with data sums to one
    assert not np.any(point.get_metadata("LENGTH") == 0)
    logged = np.all(np.isfinite(values), axis=1)
    assert np.allclose(values[logged].sum(axis=1), 1)


def test_a_composite_straddling_a_change_holds_both_classes():
    rows = {"From": [0.0, 3.0], "To": [3.0, 10.0], "Rock": ["A", "B"]}
    point = _holes(rows, length=10.0).composite_fixed(10.0) \
        .as_point_data(classes={"rock": "Rock"})
    values = _fractions(point)
    assert np.allclose(values, [[0.3, 0.7]])


def test_compositing_a_composite_averages_its_shares():
    rows = {"From": [0.0, 3.0], "To": [3.0, 10.0], "Rock": ["A", "B"]}
    twice = _holes(rows, length=10.0).composite_fixed(5.0) \
        .composite_fixed(10.0)
    values = _fractions(twice.as_point_data(classes={"rock": "Rock"}))
    assert np.allclose(values, [[0.3, 0.7]])


def test_shares_follow_renaming_grouping_and_filling():
    rows = {"From": [0.0, 3.0, 6.0], "To": [3.0, 6.0, 8.0],
            "Rock": ["A", "B", "C"]}
    composited = _holes(rows, length=10.0).composite_fixed(10.0)
    table = composited.intervals["log"]
    table.rename({"Rock": "Lith"})
    point = composited.as_point_data(classes={"rock": "Lith"})
    assert np.allclose(_fractions(point)[0], [3 / 8, 3 / 8, 2 / 8])

    grouped = composited.group_categories(("log", "Lith"),
                                          {"AB": ["A", "B"], "C": "C"})
    values = _fractions(grouped.as_point_data(classes={"rock": "Lith"}))
    assert np.allclose(values[0], [6 / 8, 2 / 8])

    filled = _holes(length=40.0).composite_fixed(5.0) \
        .fill_unlogged(("log", "Rock"), "W")
    point = filled.as_point_data(classes={"rock": "Rock"})
    values = _fractions(point)
    # the composites stop at the last interval, and filling adds 30-40 as
    # one interval of W
    labels = list(point.variables["rock"].labels)
    w = labels.index("W")
    assert np.allclose(values[-1], np.eye(len(labels))[w])
    assert np.all(values[:-1, w] == 0)
    assert np.all(np.isfinite(values))


# --------------------------------------------------------------------------- #
# the contact graph read off mass fractions
# --------------------------------------------------------------------------- #
def _graph(point):
    from geoml.data import ContactGraph
    return ContactGraph.from_points(point, "rock", hole="HOLEID")


def test_a_log_read_as_fractions_gives_the_graph_its_contacts():
    rows = {"From": [0.0, 10.0, 20.0], "To": [10.0, 20.0, 40.0],
            "Rock": ["A", "B", "C"]}
    graph = _graph(_holes(rows).as_point_data(classes={"rock": "Rock"}))
    # each contact row counts its pair, and separates its neighbours
    assert graph.contacts == [("A", "B"), ("B", "C")]
    counts = graph.counts
    assert counts[0, 1] == 1 and counts[1, 2] == 1 and counts[0, 2] == 0
    # the proportions are the logged lengths, contacts weighing nothing
    assert np.allclose(graph.proportions, [0.25, 0.25, 0.5])


def test_a_contact_with_a_length_gives_the_same_graph():
    rows = {"From": [0.0, 10.0, 20.0], "To": [10.0, 20.0, 40.0],
            "Rock": ["A", "B", "C"]}
    point = _holes(rows).as_point_data(classes={"rock": "Rock"},
                                       piece=0.5, contact_length=1.0)
    graph = _graph(point)
    assert graph.contacts == [("A", "B"), ("B", "C")]
    assert np.allclose(graph.proportions, [0.25, 0.25, 0.5])


def test_every_two_classes_in_a_composite_meet():
    rows = {"From": [0.0, 2.0, 4.0, 10.0], "To": [2.0, 4.0, 10.0, 20.0],
            "Rock": ["A", "B", "C", "C"]}
    point = _holes(rows, length=20.0).composite_fixed(5.0) \
        .as_point_data(classes={"rock": "Rock"})
    graph = _graph(point)
    # the first composite holds A, B and C: every pair of them meets,
    # A and C included -- a mixed row cannot say which touch
    assert graph.contacts == [("A", "B"), ("A", "C"), ("B", "C")]


# --------------------------------------------------------------------------- #
# the shares as a rock type (0.12.4) and the mass fraction kept on request
# --------------------------------------------------------------------------- #
def test_the_mass_fraction_route_is_kept_on_request_and_deprecated():
    holes = _holes()
    shares = _fractions(holes.as_point_data(classes={"rock": "Rock"}))
    with pytest.warns(FutureWarning, match="mass_fraction"):
        point = holes.as_point_data(classes={"rock": "Rock"},
                                    classes_as="mass_fraction")
    assert isinstance(point.variables["rock"], MassFractionVariable)
    np.testing.assert_array_equal(_fractions(point), shares)
    with pytest.raises(ValueError, match="classes_as"):
        holes.as_point_data(classes={"rock": "Rock"}, classes_as="parts")


def test_a_rock_type_holds_the_shares_it_is_given(tmp_path):
    """`add_rock_type_variable(shares=)`: each category's indicator is its
    share, the largest class is the measurement and a row of half of each
    of two is a contact between them; the shares and the fact that they
    are shares survive a store."""
    import geoml
    point = geoml.data.PointData(pd.DataFrame({"X": [0.0, 1.0, 2.0, 3.0],
                                               "Y": [0.0] * 4}), ["X", "Y"])
    shares = np.array([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0],
                       [0.2, 0.3, 0.5], [np.nan] * 3])
    point.add_rock_type_variable("rock", ["A", "B", "C"], shares=shares)
    rock = point.variables["rock"]
    assert rock.fractional
    np.testing.assert_array_equal(_fractions(point), shares)
    y, has_value = rock.get_measurements()
    np.testing.assert_allclose(y[:3], shares[:3])
    assert list(has_value[:, 0]) == [1.0, 1.0, 1.0, 0.0]
    assert list(rock.measurements_a.to_numpy()[:3]) == ["A", "A", "C"]
    assert list(rock.measurements_b.to_numpy()[:3]) == ["A", "B", "C"]
    assert list(rock.boundary.values.to_numpy()[:3]) == [False, True, False]
    with pytest.raises(ValueError, match="shares"):
        point.add_rock_type_variable("bad", ["A", "B"],
                                     shares=np.array([[0.4, 0.4]]))

    point.to_zarr(str(tmp_path / "p.zarr"))
    back = geoml.data.PointData.open(str(tmp_path / "p.zarr"))
    assert back.variables["rock"].fractional
    np.testing.assert_array_equal(_fractions(back), shares)
