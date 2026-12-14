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
"""Censored and partly missing measurements, as data.

The `censoring` column of a continuous variable (-1 below the number
measured, +1 above it, 0 or missing at it): set, refused, read, carried by
every fold over the declarations, written to Zarr and read back from a store
that predates it. `aggregate` and drillhole compositing take a censored
sample at its limit and censor the mean on its side, leaving missing a mean
holding both sides. Drillhole tables read ``<0.01`` and ``>10``, take a
declared detection limit, carry the codes through renaming, subsetting and
compositing, and hand them to every kind of variable the conversion builds.
A vector variable hands its partial rows to the model, which leaves out
exactly the rows it left out before. Design record `docs/censoring-and-em.md`.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
import zarr

import geoml
import geoml.likelihood as lk
import geoml.warping as wp
from geoml.data.drillhole import DrillholeData, IntervalTable


def _points(n=6):
    return geoml.data.PointData.from_array(
        np.c_[np.arange(float(n)), np.zeros(n)], ["X", "Y"])


def _censored_points():
    point = _points()
    point.add_continuous_variable(
        "Zn", [0.01, 0.5, 0.01, 2.0, np.nan, 3.0], unit="%",
        censoring=[-1, 0, -1, 0, np.nan, 1])
    return point


# --------------------------------------------------------------------------- #
# the column
# --------------------------------------------------------------------------- #
def test_the_codes_are_read_back_as_integers_missing_as_zero():
    variable = _censored_points().variables["Zn"]
    codes = variable.get_censoring()
    assert codes.dtype == np.int8
    assert codes.tolist() == [-1, 0, -1, 0, 0, 1]


def test_a_variable_with_nothing_censored_keeps_an_empty_column():
    point = _points()
    point.add_continuous_variable("Zn", np.arange(6.0))
    assert not point.variables["Zn"].get_censoring().any()
    assert "censoring              empty" in point.tree()
    assert not any("censoring" in c for c in point.as_data_frame().columns)

    point.variables["Zn"].set_censoring(np.zeros(6))
    assert "censoring              empty" in point.tree()


def test_the_codes_are_refused_unless_minus_one_zero_or_one():
    point = _points()
    point.add_continuous_variable("Zn", np.arange(6.0))
    with pytest.raises(ValueError, match="-1 .* 0 .* \\+1"):
        point.variables["Zn"].set_censoring([0, 0, 2, 0, 0, 0])
    with pytest.raises(ValueError, match="one code per location"):
        point.variables["Zn"].set_censoring([0, 0, 0])


def test_a_censored_entry_must_keep_its_limit():
    point = _points()
    point.add_continuous_variable("Zn", [1.0, np.nan, 1, 1, 1, 1])
    with pytest.raises(ValueError, match="1 censored entry holds no limit"):
        point.variables["Zn"].set_censoring([0, -1, 0, 0, 0, 0])


def test_the_codes_follow_subsetting_carrying_and_the_frame():
    point = _censored_points()
    keep = np.array([True, False, True, True, False, True])
    assert point[keep].variables["Zn"].get_censoring().tolist() \
        == [-1, -1, 0, 1]
    assert point.as_data_frame()["Zn_censoring"].fillna(0).tolist() \
        == [-1, 0, -1, 0, 0, 1]
    assert point.get("Zn/censoring").values.to_numpy()[0] == -1

    # carried onto a longer set of locations, as a block set's split does
    longer = _points(8)
    carried = point.variables["Zn"].carry_to(longer, np.ones(6, bool), 2)
    assert carried.get_censoring().tolist() == [-1, 0, -1, 0, 0, 1, 0, 0]


def test_clearing_predictions_keeps_the_codes():
    point = _censored_points()
    point.variables["Zn"].prediction.values[:] = 1.0
    point.clear_predictions()
    assert point.variables["Zn"].get_censoring().tolist() \
        == [-1, 0, -1, 0, 0, 1]


def test_the_codes_survive_zarr(tmp_path):
    point = _censored_points()
    point.to_zarr(tmp_path / "s.zarr")
    back = geoml.data.PointData.open(tmp_path / "s.zarr")
    assert back.variables["Zn"].get_censoring().tolist() \
        == [-1, 0, -1, 0, 0, 1]


def test_a_store_written_before_censoring_opens_with_none(tmp_path):
    point = _censored_points()
    path = tmp_path / "s.zarr"
    point.to_zarr(path)
    # the store as a version without the column wrote it: no entry for it
    group = zarr.open_group(str(path), mode="r+")
    meta = dict(group.attrs["geoml"])
    del meta["variables"]["Zn"]["attrs"]["censoring"]
    group.attrs["geoml"] = meta

    back = geoml.data.PointData.open(path)
    assert not back.variables["Zn"].get_censoring().any()
    np.testing.assert_array_equal(
        back.variables["Zn"].measurements.values.to_numpy(),
        point.variables["Zn"].measurements.values.to_numpy())


# --------------------------------------------------------------------------- #
# the doors of the vector variables
# --------------------------------------------------------------------------- #
def test_a_vector_variable_takes_a_matrix_of_codes():
    point = _points()
    point.add_vector_variable(
        "V", ["a", "b"], np.c_[np.arange(1.0, 7.0), np.full(6, 0.1)],
        censoring=np.c_[np.zeros(6), [-1, 0, 0, 0, 0, 1]])
    parts = point.variables["V"].components
    assert not parts["a"].get_censoring().any()
    assert parts["b"].get_censoring().tolist() == [-1, 0, 0, 0, 0, 1]
    with pytest.raises(ValueError, match="one column per part given"):
        point.add_vector_variable(
            "W", ["a", "b"], np.ones((6, 2)), censoring=np.zeros((6, 3)))


def test_the_rest_part_and_rows_the_door_blanked_are_never_censored():
    point = _points(4)
    measurements = np.array([[10.0, 0.5], [20.0, np.nan],
                             [5.0, 0.01], [1.0, 2.0]])
    point.add_mass_fraction_variable(
        "M", ["Fe", "Cu"], measurements, units=["%", "%"], rest=True,
        censoring=np.array([[0, 0], [0, 0], [0, -1], [0, 0]]))
    parts = point.variables["M"].components
    assert parts["Cu"].get_censoring().tolist() == [0, 0, -1, 0]
    assert not parts["rest"].get_censoring().any()

    # a composition marks a row missing any part missing throughout, and a
    # row with no limit left keeps no code
    point.add_compositional_variable(
        "C", ["Fe", "Cu"], measurements, units=["%", "%"], rest=True,
        censoring=np.array([[0, 0], [-1, 0], [0, -1], [0, 0]]))
    parts = point.variables["C"].components
    assert parts["Fe"].get_censoring().tolist() == [0, 0, 0, 0]
    assert parts["Cu"].get_censoring().tolist() == [0, 0, -1, 0]


@pytest.mark.parametrize("door", ["add_mass_fraction_variable",
                                  "add_compositional_variable"])
def test_the_rest_is_not_known_beside_a_censored_part(door):
    point = _points(4)
    measurements = np.array([[10.0, 0.5], [20.0, 0.3],
                             [5.0, 0.01], [1.0, 2.0]])
    getattr(point, door)(
        "M", ["Fe", "Cu"], measurements, units=["%", "%"], rest=True,
        censoring=np.array([[0, 0], [-1, 0], [0, -1], [0, 0]]))
    variable = point.variables["M"]
    assert variable.rest is True
    rest = variable.components["rest"].measurements.values.to_numpy()
    # what the limits would leave of the whole is no number
    np.testing.assert_array_equal(np.isnan(rest), [False, True, True, False])
    np.testing.assert_allclose(rest[[0, 3]], [0.895, 0.97])  # a fraction
    values, held = variable.get_measurements()
    assert held[[0, 3]].all()
    assert not held[[1, 2], 2].any()


def test_a_composition_without_a_made_rest_keeps_its_last_part():
    point = _points(3)
    point.add_mass_fraction_variable(
        "M", ["Fe", "rest"], np.array([[40.0, 60.0], [30.0, 70.0],
                                       [0.01, 99.99]]),
        units=["%", "%"], censoring=np.array([[0, 0], [0, 0], [-1, 0]]))
    variable = point.variables["M"]
    assert variable.rest is False
    assert variable.get_measurements()[1].all()


def test_the_made_rest_is_known_to_a_subset_and_a_store(tmp_path):
    point = _points(4)
    point.add_mass_fraction_variable(
        "M", ["Fe", "Cu"], np.full((4, 2), 1.0), units=["%", "%"],
        rest=True, censoring=np.array([[0, 0], [0, -1], [0, 0], [0, 0]]))
    assert point[[0, 1]].variables["M"].rest is True
    point.to_zarr(tmp_path / "s.zarr")
    back = geoml.data.PointData.open(tmp_path / "s.zarr")
    assert back.variables["M"].rest is True
    assert np.isnan(back.variables["M"].components["rest"]
                    .measurements.values.to_numpy()[1])


def test_a_store_written_before_the_rule_hides_its_rest(tmp_path):
    point = _points(4)
    point.add_mass_fraction_variable(
        "M", ["Fe", "Cu"], np.full((4, 2), 1.0), units=["%", "%"],
        rest=True, censoring=np.array([[0, 0], [0, -1], [0, 0], [0, 0]]))
    path = tmp_path / "s.zarr"
    point.to_zarr(path)
    # as an older version wrote it: no fact, and the rest computed from
    # the limit as though it were a value
    group = zarr.open_group(str(path), mode="r+")
    meta = dict(group.attrs["geoml"])
    del meta["variables"]["M"]["node_attrs"]["rest"]
    group.attrs["geoml"] = meta
    group["M/rest/measurements"][1] = 98.0

    variable = geoml.data.PointData.open(path).variables["M"]
    assert variable.rest is None
    values, held = variable.get_measurements()
    np.testing.assert_array_equal(held[:, 2], [1, 0, 1, 1])


# --------------------------------------------------------------------------- #
# aggregate
# --------------------------------------------------------------------------- #
def test_a_cell_holding_a_censored_sample_is_censored_at_its_mean():
    point = _points()
    point.add_continuous_variable(
        "Zn", [0.01, 0.5, 0.01, 2.0, 1.0, 3.0],
        censoring=[-1, 0, -1, 0, 1, -1])
    grid = geoml.data.Grid2D(start=[0.5, 0], n=[3, 1], step=[2, 1])
    grid.aggregate(point)
    variable = grid.variables["Zn"]
    values = variable.measurements.values.to_numpy()
    # each cell takes its samples with the censored ones at their limits;
    # the third holds a limit on each side and bounds nothing
    np.testing.assert_allclose(values[:2], [0.255, 1.005])
    assert np.isnan(values[2])
    assert variable.get_censoring().tolist() == [-1, -1, 0]


def test_a_vector_variable_aggregates_its_codes_part_by_part():
    point = _points()
    point.add_vector_variable(
        "V", ["a", "b"], np.c_[np.arange(1.0, 7.0), np.full(6, 0.1)],
        censoring=np.c_[np.zeros(6), [-1, 0, 0, 0, 0, 1]])
    grid = geoml.data.Grid2D(start=[0.5, 0], n=[3, 1], step=[2, 1])
    grid.aggregate(point)
    parts = grid.variables["V"].components
    assert parts["b"].get_censoring().tolist() == [-1, 0, 1]
    assert not parts["a"].get_censoring().any()


def test_a_composition_with_censored_parts_is_refused_by_aggregate():
    point = _points(2)
    point.add_mass_fraction_variable(
        "M", ["Fe", "Cu"], [[10.0, 0.01], [20.0, 1.0]], units=["%", "%"],
        rest=True, censoring=[[0, -1], [0, 0]])
    grid = geoml.data.Grid2D(start=[0.5, 0], n=[1, 1], step=[2, 1])
    with pytest.raises(ValueError, match="censored parts"):
        grid.aggregate(point)


# --------------------------------------------------------------------------- #
# drillholes
# --------------------------------------------------------------------------- #
def _assays(zn, cu=None, density=None):
    frame = pd.DataFrame({"HOLEID": ["A"] * 4, "FROM": [0.0, 1, 2, 3],
                          "TO": [1.0, 2, 3, 4], "Zn": zn})
    if cu is not None:
        frame["Cu"] = cu
    if density is not None:
        frame["SG"] = density
    return frame


def _database(frame, **kwargs):
    collar = pd.DataFrame({"HOLEID": ["A"], "X": [0.0], "Y": [0.0],
                           "Z": [0.0], "LENGTH": [4.0], "DIP": [90.0],
                           "AZIMUTH": [0.0]})
    dh = DrillholeData(collar)
    dh.add_intervals("assay", frame, **kwargs)
    return dh


def test_a_table_reads_limits_reported_as_text():
    table = IntervalTable(_assays(["<0.01", "0.5", "> 10", ""]))
    assert table.roles["Zn"] == "grade"
    np.testing.assert_allclose(table.data["Zn"].to_numpy(),
                               [0.01, 0.5, 10.0, np.nan])
    assert table.censoring("Zn").tolist() == [-1, 0, 1, 0]
    assert table.value_columns == ["Zn"]
    assert "1 below and 1 above a limit" in str(table)


def test_text_that_is_not_a_number_or_a_limit_is_left_as_it_came():
    table = IntervalTable(_assays(["<0.01", "BDL", "0.5", "1"]))
    assert table.roles["Zn"] == "ignore"
    assert table.data["Zn"].tolist() == ["<0.01", "BDL", "0.5", "1"]
    # numbers written as text with no limit among them: no codes
    table = IntervalTable(_assays(["0.1", "0.5", "1", "2"]))
    assert table.value_columns == ["Zn"]
    assert not table.censoring("Zn").any()


def test_a_detection_limit_censors_every_value_under_it():
    table = IntervalTable(_assays([-0.01, 0.005, 0.01, 0.5]),
                          detection_limits={"Zn": 0.01})
    np.testing.assert_allclose(table.data["Zn"].to_numpy(),
                               [0.01, 0.01, 0.01, 0.5])
    assert table.censoring("Zn").tolist() == [-1, -1, 0, 0]
    with pytest.raises(ValueError, match="not a numeric column"):
        IntervalTable(_assays(["a", "b", "c", "d"]),
                      detection_limits={"Zn": 0.01})


def test_the_codes_follow_a_renamed_column_and_a_subset():
    dh = _database(_assays(["<0.01", "0.5", "1", "2"]))
    dh.rename("assay", {"Zn": "Zn_pct"})
    table = dh.intervals["assay"]
    assert table.censoring("Zn_pct").tolist() == [-1, 0, 0, 0]
    assert table.subset_holes(["A"]).censoring("Zn_pct").tolist() \
        == [-1, 0, 0, 0]
    dh.set_detection_limit("assay", {"Zn_pct": 0.6})
    assert dh.intervals["assay"].censoring("Zn_pct").tolist() \
        == [-1, -1, 0, 0]


def test_a_composite_is_censored_at_its_mean_with_the_limits():
    dh = _database(_assays(["<0.01", "0.5", "<0.2", ">5"],
                           cu=[1.0, 2.0, 3.0, 4.0]))
    table = dh.composite(2.0).intervals["assay"]
    np.testing.assert_allclose(table.data["Zn"].to_numpy()[0], 0.255)
    # the second composite holds a limit on each side and bounds nothing
    assert np.isnan(table.data["Zn"].to_numpy()[1])
    assert table.censoring("Zn").tolist() == [-1, 0]
    assert not table.censoring("Cu").any()


def test_a_censored_density_composites_by_length():
    dh = _database(_assays([1.0, 2.0, 3.0, 4.0], density=[2.5, 2.7, 2.6, 2.8]),
                   density="SG", detection_limits={"SG": 2.6})
    table = dh.composite(2.0).intervals["assay"]
    assert table.censoring("SG").tolist() == [-1, 0]
    np.testing.assert_allclose(table.data["SG"].to_numpy(), [2.65, 2.7])


def test_the_conversion_hands_the_codes_to_every_kind_of_variable():
    frame = _assays(["<0.01", "0.5", "1", "2"], cu=["0.1", "<0.05", "1", "2"])
    dh = _database(frame, units={"Zn": "%", "Cu": "%"})
    point = dh.as_point_data()
    assert point.variables["Zn"].get_censoring().tolist() == [-1, 0, 0, 0]
    assert point.variables["Cu"].get_censoring().tolist() == [0, -1, 0, 0]

    point = dh.as_point_data(vector={"V": ["Zn", "Cu"]})
    parts = point.variables["V"].components
    assert parts["Zn"].get_censoring().tolist() == [-1, 0, 0, 0]
    assert parts["Cu"].get_censoring().tolist() == [0, -1, 0, 0]

    point = dh.as_point_data(
        mass_fraction={"M": {"columns": ["Zn", "Cu"], "rest": True}})
    parts = point.variables["M"].components
    assert parts["Cu"].get_censoring().tolist() == [0, -1, 0, 0]
    assert not parts["rest"].get_censoring().any()


# --------------------------------------------------------------------------- #
# partial rows reach the model, which leaves out what it left out before
# --------------------------------------------------------------------------- #
def _vector_points():
    rng = np.random.default_rng(3)
    coords = rng.uniform(0.0, 100.0, (40, 2))
    values = np.exp(rng.standard_normal((40, 2)))
    values[[3, 8, 15], 1] = np.nan
    values[[20], :] = np.nan
    point = geoml.data.PointData.from_array(coords, ["x", "y"])
    point.add_vector_variable("V", ["a", "b"], values)
    return point, values


def test_a_vector_variable_hands_over_its_partial_rows():
    point, values = _vector_points()
    y, has_value = point.variables["V"].get_measurements()
    np.testing.assert_array_equal(has_value, np.isfinite(values) * 1.0)
    held = np.isfinite(values)
    np.testing.assert_array_equal(y[held], values[held])
    assert np.all(y[~held] == 1.0)


def test_a_likelihood_that_keeps_its_columns_apart_scores_partial_rows():
    point, values = _vector_points()
    inducing = geoml.data.PointData.from_array(
        np.random.default_rng(1).uniform(0.0, 100.0, (8, 2)), ["x", "y"])
    geoml.set_seed(1234)
    gp = geoml.latent.BasicGP(geoml.latent.BasicInput(
        inducing, transform=geoml.transform.Isotropic(30.0)), size=2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = geoml.models.VGPNetwork(
            point, "V", lk.Gaussian(wp.ChainedWarping(
                wp.Log(2), wp.ZScore(2))), gp,
            options=geoml.models.GPOptions(verbose=False))
    assert not any("cannot be scored" in str(w.message) for w in caught)
    assert model._per_column == [True]
    np.testing.assert_array_equal(model.has_value, np.isfinite(values) * 1.0)


def test_a_likelihood_that_weighs_rows_whole_sees_the_rows_it_saw():
    point, values = _vector_points()
    inducing = geoml.data.PointData.from_array(
        np.random.default_rng(1).uniform(0.0, 100.0, (8, 2)), ["x", "y"])
    geoml.set_seed(1234)
    gp = geoml.latent.BasicGP(geoml.latent.BasicInput(
        inducing, transform=geoml.transform.Isotropic(30.0)), size=2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = geoml.models.VGPNetwork(
            point, "V", lk.Gaussian(wp.ChainedWarping(
                wp.Log(2), wp.PCA(2))), gp,
            options=geoml.models.GPOptions(verbose=False))
    assert any("3 row(s) cannot be scored" in str(w.message)
               for w in caught)

    complete = np.all(np.isfinite(values), axis=1)
    np.testing.assert_array_equal(
        model.has_value, np.repeat(complete[:, None] * 1.0, 2, axis=1))
    np.testing.assert_array_equal(
        model.y, np.where(complete[:, None], np.nan_to_num(values), 1.0))
