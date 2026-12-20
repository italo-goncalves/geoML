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

__all__ = ["DrillholeData", "IntervalTable"]

from collections.abc import Sequence
from typing import cast as _cast

import numpy as _np
import pandas as _pd
import copy as _copy
import warnings as _warnings
import pyvista as _pv

import geoml._types as _types
import geoml.data.containers as _data
import geoml.data.contacts as _contacts
import geoml.data.variables as _variables
import geoml.viz.plotly as _py

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from geoml.data.geoh5 import Workspace as _GeoH5Workspace


# canonical names for the three columns every interval table must have
HOLE = "HOLEID"
FROM = "FROM"
TO = "TO"

# what a sample's own length is called once it is a point, and where along
# the hole it sits -- what a contact profile measures from
LENGTH = "LENGTH"
DEPTH = "DEPTH"

ROLES = ("grade", "categorical", "density", "recovery", "flag", "ignore")

# What to divide a column by to turn it into a fraction of the whole. The
# table lives with the variables now -- a unit is a fact of the variable and
# the drillhole is one of the doors data comes in by -- and is re-exported
# here because that is where it was first published.
UNITS = _variables.UNITS

_TOL = 1e-6

# The censoring codes of a grade ride beside it in the table's data frame,
# so every operation on rows -- sorting, subsetting, filtering, filling the
# unlogged stretches -- carries them without being told; `value_columns`
# leaves them out, so nothing reads them as a column of their own.
_CENSORING = " (censoring)"

# a number as a laboratory reports it below or above its range: `<0.01`,
# `> 10`, `<1e-3`
_REPORTED = r"^\s*([<>])?\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*$"


def _censoring_column(column):
    """The data-frame column holding `column`'s censoring codes."""
    return f"{column}{_CENSORING}"


# A composite of a categorical column keeps, beside the class with the
# greatest length, each class's share of its length, one column a class:
# what `as_point_data(classes=...)` reads as mass fractions. They ride the
# rows as the censoring codes do and are left out of `value_columns` too.
_SHARE = " (share: "


def _share_column(column, label):
    """The data-frame column holding the share of `label` in `column`."""
    return f"{column}{_SHARE}{label})"


def _share_columns(data, column):
    """`{label: data-frame column}` for the shares `data` holds of
    `column`, in the order they were written; empty where it holds none."""
    prefix = f"{column}{_SHARE}"
    return {str(c)[len(prefix):-1]: c for c in data.columns
            if str(c).startswith(prefix) and str(c).endswith(")")}


def _is_companion(column, data):
    """Whether `column` of `data` rides beside another rather than being
    a value column of its own."""
    name = str(column)
    if name.endswith(_CENSORING):
        return True
    return _SHARE in name and name.endswith(")") and any(
        name.startswith(f"{other}{_SHARE}") for other in data.columns
        if _SHARE not in str(other))


def _parse_reported(values):
    """`(numbers, codes)` for a column of text reporting limits as `<x` and
    `>x`, or None where some entry is neither a number nor a limit or no
    entry is a limit (the column is then left as it came)."""
    text = _pd.Series(values, dtype=object)
    blank = text.isna() | (text.astype(str).str.strip() == "")
    kept = _cast(_pd.Series, text.loc[~blank]).astype(str)
    found = kept.str.extract(_REPORTED)
    if found[1].isna().any() or found[0].isna().all():
        return None
    numbers = _np.full(len(text), _np.nan)
    codes = _np.full(len(text), _np.nan)
    rows = _np.flatnonzero(~blank.to_numpy())
    numbers[rows] = found[1].astype(float).to_numpy()
    sign = found[0].map({"<": -1.0, ">": 1.0}).to_numpy(dtype=float)
    codes[rows] = sign
    return numbers, codes


def _censored_composite(codes, values, target_index, source_index, weight,
                        n_target):
    """The codes of a composite taken with its censored contributors at
    their limits: below where every censored contributor lies below its
    limit, above where every one lies above, and neither -- the composite
    left missing -- where it holds both. Returns `(codes, unbounded)`."""
    code = _np.nan_to_num(_np.asarray(codes, dtype=float))[source_index]
    held = _np.isfinite(_np.asarray(values, dtype=float)[source_index]) \
        & (weight > 0)
    below = _np.bincount(target_index, weights=held & (code == -1),
                         minlength=n_target) > 0
    above = _np.bincount(target_index, weights=held & (code == 1),
                         minlength=n_target) > 0
    out = _np.where(below, -1.0, _np.where(above, 1.0, _np.nan))
    unbounded = below & above
    out[unbounded] = _np.nan
    return out, unbounded


def _as_list(x):
    if x is None:
        return []
    if isinstance(x, str) or not hasattr(x, "__iter__"):
        return [x]
    return list(x)


# --------------------------------------------------------------------------- #
# desurveying
# --------------------------------------------------------------------------- #
def _inclination(dip, positive_down=True):
    """
    Converts a dip angle in degrees to an inclination in radians, measured
    from the downward vertical (0 = straight down, pi/2 = horizontal).

    geoML's convention is that a positive dip points downwards, matching
    `DirectionalData.from_azimuth_and_dip()`. Many drillhole databases use the
    opposite sign, hence `positive_down`.
    """
    dip = _np.asarray(dip, dtype=float)
    if not positive_down:
        dip = -dip
    return _np.pi / 2 - dip * _np.pi / 180


def _min_curvature(md_0, md_1, inc_0, inc_1, azm_0, azm_1):
    """
    The minimum curvature step between two survey stations.

    The hole is assumed to follow a circular arc between the stations, which is
    the industry standard. Returns the easting, northing and vertical (positive
    downwards) displacements.
    """
    dogleg = _np.cos(inc_1 - inc_0) \
             - _np.sin(inc_0) * _np.sin(inc_1) * (1 - _np.cos(azm_1 - azm_0))
    dogleg = _np.arccos(_np.clip(dogleg, -1.0, 1.0))

    # the ratio factor tends to 1 as the arc straightens; guard the division
    straight = dogleg < 1e-9
    safe = _np.where(straight, 1.0, dogleg)
    ratio = _np.where(straight, 1.0, 2.0 / safe * _np.tan(safe / 2.0))

    half = 0.5 * (md_1 - md_0) * ratio
    east = half * (_np.sin(inc_0) * _np.sin(azm_0)
                   + _np.sin(inc_1) * _np.sin(azm_1))
    north = half * (_np.sin(inc_0) * _np.cos(azm_0)
                    + _np.sin(inc_1) * _np.cos(azm_1))
    vertical = half * (_np.cos(inc_0) + _np.cos(inc_1))
    return east, north, vertical


class _HoleTrace(object):
    """
    The path of a single hole, as a sequence of survey stations.

    Coordinates are never stored for the interval data; they are produced on
    demand by `coordinates_at()`, so compositing and re-sampling stay exact.
    """

    def __init__(self, collar, depth, inclination, azimuth):
        self.collar = _np.asarray(collar, dtype=float)
        self.depth = _np.asarray(depth, dtype=float)
        self.inclination = _np.asarray(inclination, dtype=float)
        self.azimuth = _np.asarray(azimuth, dtype=float)
        self.station_coordinates = self._integrate()

    def _integrate(self):
        n = len(self.depth)
        coordinates = _np.tile(self.collar, [n, 1])
        if n > 1:
            east, north, vertical = _min_curvature(
                self.depth[:-1], self.depth[1:],
                self.inclination[:-1], self.inclination[1:],
                self.azimuth[:-1], self.azimuth[1:])
            coordinates[1:, 0] = self.collar[0] + _np.cumsum(east)
            coordinates[1:, 1] = self.collar[1] + _np.cumsum(north)
            coordinates[1:, 2] = self.collar[2] - _np.cumsum(vertical)
        return coordinates

    def _attitude_at(self, depth, station):
        """Attitude interpolated between the bracketing stations."""
        following = _np.minimum(station + 1, len(self.depth) - 1)
        span = self.depth[following] - self.depth[station]
        position = _np.where(span > 0,
                             (depth - self.depth[station])
                             / _np.where(span > 0, span, 1.0),
                             0.0)
        position = _np.clip(position, 0.0, 1.0)

        inclination = self.inclination[station] + position * (
                self.inclination[following] - self.inclination[station])
        # the azimuth is taken through the shorter arc, so a hole crossing
        # north does not swing all the way around
        turn = (self.azimuth[following] - self.azimuth[station]
                + _np.pi) % (2 * _np.pi) - _np.pi
        azimuth = self.azimuth[station] + position * turn
        return inclination, azimuth

    def coordinates_at(self, depth):
        """
        The coordinates at the given depths along the hole.

        Depths beyond the last survey station continue in a straight line, in
        the direction of that station.
        """
        depth = _np.atleast_1d(_np.asarray(depth, dtype=float))
        station = _np.searchsorted(self.depth, depth, side="right") - 1
        station = _np.clip(station, 0, len(self.depth) - 1)

        inclination, azimuth = self._attitude_at(depth, station)
        east, north, vertical = _min_curvature(
            self.depth[station], depth,
            self.inclination[station], inclination,
            self.azimuth[station], azimuth)

        base = self.station_coordinates[station]
        return _np.stack([base[:, 0] + east,
                          base[:, 1] + north,
                          base[:, 2] - vertical], axis=1)


# --------------------------------------------------------------------------- #
# interval aggregation helpers
# --------------------------------------------------------------------------- #
def _overlap_pairs(target_from, target_to, source_from, source_to):
    """
    Matches target intervals to the source intervals they overlap.

    Both sets must be sorted by depth, and the source intervals must not
    overlap each other (which `IntervalTable.validate()` checks). Returns the
    matching target indices, source indices, and the length of each overlap.
    """
    first = _np.searchsorted(source_to, target_from, side="right")
    last = _np.searchsorted(source_from, target_to, side="left")
    counts = _np.maximum(last - first, 0)

    total = int(counts.sum())
    if total == 0:
        empty = _np.zeros(0, dtype=int)
        return empty, empty, _np.zeros(0)

    target_index = _np.repeat(_np.arange(len(target_from)), counts)
    offset = _np.arange(total) - _np.repeat(_np.cumsum(counts) - counts, counts)
    source_index = offset + _np.repeat(first, counts)

    overlap = _np.minimum(target_to[target_index], source_to[source_index]) \
              - _np.maximum(target_from[target_index], source_from[source_index])

    keep = overlap > 0
    return target_index[keep], source_index[keep], overlap[keep]


def _weighted_mean(values, target_index, source_index, weight, n_target):
    """Length-weighted mean, skipping missing values."""
    value = _np.asarray(values, dtype=float)[source_index]
    weight = _np.where(_np.isnan(value), 0.0, weight)

    total = _np.bincount(target_index, weights=weight * _np.nan_to_num(value),
                         minlength=n_target)
    norm = _np.bincount(target_index, weights=weight, minlength=n_target)

    with _np.errstate(invalid="ignore", divide="ignore"):
        out = total / norm
    out[norm <= 0] = _np.nan
    return out


def _weighted_majority(values, target_index, source_index, weight, n_target):
    """The category accounting for the greatest length within each target."""
    codes, labels = _pd.factorize(_pd.Series(values))
    n_labels = len(labels)
    out = _np.full(n_target, None, dtype=object)
    if n_labels == 0:
        return out

    code = codes[source_index]
    known = code >= 0
    if not known.any():
        return out

    flat = target_index[known] * n_labels + code[known]
    totals = _np.bincount(flat, weights=weight[known],
                          minlength=n_target * n_labels)
    totals = totals.reshape(n_target, n_labels)

    found = totals.sum(axis=1) > 0
    out[found] = _np.asarray(labels, dtype=object)[totals.argmax(axis=1)[found]]
    return out


def _composited_shares(source, column, target_index, source_index, weight,
                       n_target):
    """`{share column: values}`: each class's share of the logged length
    of every target, read off the shares `source` holds where it is a
    composite already, off its classes where it is a log. A target with
    nothing logged is missing in every share."""
    held = _share_columns(source, column)
    if held:
        labels = list(held)
        fractions = _np.column_stack(
            [source[held[label]].to_numpy(dtype=float) for label in labels])
    else:
        codes, found = _pd.factorize(_pd.Series(source[column].values))
        labels = [str(label) for label in found]
        fractions = _np.full((len(source), len(labels)), _np.nan)
        logged = codes >= 0
        fractions[logged] = 0.0
        fractions[_np.flatnonzero(logged), codes[logged]] = 1.0
    out = {}
    if not labels:
        return out
    value = fractions[source_index]
    known = _np.all(_np.isfinite(value), axis=1)
    norm = _np.bincount(target_index[known], weights=weight[known],
                        minlength=n_target)
    for i, label in enumerate(labels):
        total = _np.bincount(target_index[known],
                             weights=weight[known] * value[known, i],
                             minlength=n_target)
        with _np.errstate(invalid="ignore", divide="ignore"):
            share = total / norm
        share[norm <= 0] = _np.nan
        out[_share_column(column, label)] = share
    return out


def _longest_contributor(values, target_index, source_index, weight, n_target):
    """The value of the single longest interval contributing to each target."""
    out = _np.full(n_target, None, dtype=object)
    if len(target_index) == 0:
        return out

    # sorting by weight within each target makes the last write the largest
    order = _np.lexsort((weight, target_index))
    pick = _np.full(n_target, -1, dtype=int)
    pick[target_index[order]] = source_index[order]

    found = pick >= 0
    out[found] = _np.asarray(values, dtype=object)[pick[found]]
    return out


def _fixed_runs(zones, length):
    """
    Splits each zone into runs of the given length.

    A zone shorter than `length` yields a single run, and the residual of a
    longer zone is merged into its last run, so no stub intervals are created.
    """
    # a zone with a missing or inverted depth cannot be split; validate()
    # reports these, but only raises when asked to
    usable = _np.isfinite(zones[FROM].values) \
             & _np.isfinite(zones[TO].values) \
             & (zones[TO].values > zones[FROM].values)
    zones = zones.loc[usable]

    start = zones[FROM].values
    end = zones[TO].values
    counts = _np.maximum(
        1, _np.floor((end - start) / length + _TOL)).astype(int)

    zone_index = _np.repeat(_np.arange(len(start)), counts)
    step = _np.arange(int(counts.sum())) \
           - _np.repeat(_np.cumsum(counts) - counts, counts)

    run_from = start[zone_index] + step * length
    run_to = _np.where(step == counts[zone_index] - 1,
                       end[zone_index], run_from + length)

    # the originating zone is kept so callers can carry its attributes over
    out = _pd.DataFrame({HOLE: zones[HOLE].values[zone_index],
                         FROM: run_from, TO: run_to, "_zone": zone_index})
    return out


def _contact_rows(merged, categorical):
    """The rows of `merged` -- one support, sorted down each hole -- that a
    contact follows: where the next row touches it in the same hole and some
    categorical column holds another class, both sides logged. Merging runs
    first changes nothing on one support: a class can only change between
    neighbouring rows."""
    if len(merged) < 2 or not categorical:
        return _np.zeros(0, dtype=int)
    hole = merged[HOLE].values
    touching = (hole[1:] == hole[:-1]) & (_np.abs(
        merged[FROM].values[1:] - merged[TO].values[:-1]) <= _TOL)
    changes = _np.zeros(len(merged) - 1, dtype=bool)
    for column in categorical:
        value = merged[column].values
        logged = ~_pd.isna(value[1:]) & ~_pd.isna(value[:-1])
        changes |= logged & (value[1:] != value[:-1])
    return _np.flatnonzero(touching & changes)


def _with_contacts(database, coordinates, kept, merged, boundary,
                   categorical):
    """The interval points `kept` and the contacts after the rows
    `boundary` of `merged`, in one table sorted down each hole, with the
    class below each point per categorical column."""
    above = merged.iloc[boundary].reset_index(drop=True)
    after = merged.iloc[boundary + 1].reset_index(drop=True)
    contact = _pd.DataFrame({c: _np.nan for c in merged.columns},
                            index=_np.arange(len(boundary)))
    contact[HOLE] = above[HOLE].values
    contact[FROM] = above[TO].values
    contact[TO] = above[TO].values
    for column in categorical:
        contact[column] = above[column].values

    kept = kept.reset_index(drop=True)
    table = _pd.concat([kept, contact], ignore_index=True)
    below = {column: _np.concatenate([kept[column].values,
                                      after[column].values])
             for column in categorical}
    points = _np.concatenate([
        coordinates, database.coordinates_at(contact[HOLE].values,
                                             contact[TO].values)])

    # down each hole, the holes in the order they came
    rank = {h: i for i, h in enumerate(_pd.unique(table[HOLE].values))}
    middle = 0.5 * (table[FROM].values + table[TO].values)
    order = _np.lexsort((middle, [rank[h] for h in table[HOLE].values]))
    finite = _np.all(_np.isfinite(points[order]), axis=1)
    order = order[finite]
    return (points[order], table.iloc[order].reset_index(drop=True),
            {column: values[order] for column, values in below.items()})


def _class_fractions(merged, tables, classes, contact_length):
    """`(merged, labels, values)`: each class column of `classes`
    (``{name: column}``) as fractions, one matrix a name, with the contact
    rows of the columns read at their logged intervals inserted into
    `merged` -- one row a depth, `contact_length` long, cut symmetrically
    from its neighbours -- and the rows sorted down each hole."""
    held = {}
    for table in tables:
        for column in table.columns_with_role("categorical"):
            held[column] = _share_columns(table.data, column)
    labels, values = {}, {}
    for name, column in classes.items():
        if column not in merged.columns or column not in held:
            raise ValueError(
                f"classes={{{name!r}: {column!r}}}: {column!r} is not a "
                f"categorical column of the tables converted")
        shares = held[column]
        if shares:
            labels[name] = list(shares)
            values[name] = merged[list(shares.values())].to_numpy(
                dtype=float)
        else:
            codes, found = _pd.factorize(_pd.Series(merged[column].values))
            labels[name] = [str(label) for label in found]
            matrix = _np.full((len(merged), len(found)), _np.nan)
            logged = codes >= 0
            matrix[logged] = 0.0
            matrix[_np.flatnonzero(logged), codes[logged]] = 1.0
            values[name] = matrix

    logs = [column for name, column in classes.items() if not held[column]]
    boundary = _contact_rows(merged, logs)
    if len(boundary) == 0:
        return merged, labels, values

    start = merged[FROM].to_numpy(dtype=float).copy()
    end = merged[TO].to_numpy(dtype=float).copy()
    length = end - start
    depth = end[boundary]
    # half from each side, never more than half of either neighbour
    half = _np.minimum(0.5 * contact_length,
                       0.5 * _np.minimum(length[boundary],
                                         length[boundary + 1]))
    end[boundary] = depth - half
    start[boundary + 1] = depth + half

    contact = _pd.DataFrame({c: _np.nan for c in merged.columns},
                            index=_np.arange(len(boundary)))
    contact[HOLE] = merged[HOLE].values[boundary]
    contact[FROM] = depth - half
    contact[TO] = depth + half
    shrunk = merged.copy()
    shrunk[FROM] = start
    shrunk[TO] = end
    table = _pd.concat([shrunk, contact], ignore_index=True)

    for name, column in classes.items():
        k = len(labels[name])
        added = _np.full((len(boundary), k), _np.nan)
        if not held[column]:
            above = values[name][boundary]
            below = values[name][boundary + 1]
            both = _np.all(_np.isfinite(above), axis=1) \
                & _np.all(_np.isfinite(below), axis=1)
            # half of each where the class changes, the class whole where
            # it runs through, missing against an unlogged side
            added[both] = 0.5 * (above[both] + below[both])
        values[name] = _np.concatenate([values[name], added])

    rank = {h: i for i, h in enumerate(_pd.unique(table[HOLE].values))}
    middle = 0.5 * (table[FROM].values + table[TO].values)
    order = _np.lexsort((middle, [rank[h] for h in table[HOLE].values]))
    return (table.iloc[order].reset_index(drop=True), labels,
            {name: matrix[order] for name, matrix in values.items()})


def _merge_runs(data, column):
    """Merges touching intervals of the same hole that share a category."""
    hole = data[HOLE].values
    start = data[FROM].values
    end = data[TO].values
    value = data[column].values

    opens = _np.ones(len(data), dtype=bool)
    if len(data) > 1:
        same = (value[1:] == value[:-1]) \
               | (_pd.isna(value[1:]) & _pd.isna(value[:-1]))
        opens[1:] = ~((hole[1:] == hole[:-1])
                      & (_np.abs(start[1:] - end[:-1]) <= _TOL)
                      & same)

    group = _np.cumsum(opens) - 1
    merged = _pd.DataFrame({HOLE: hole, FROM: start, TO: end,
                            column: value, "_run": group})
    merged = merged.groupby("_run", sort=True).agg(
        {HOLE: "first", FROM: "min", TO: "max", column: "first"})
    return merged.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# interval table
# --------------------------------------------------------------------------- #
class IntervalTable(object):
    """
    One interval file, such as an assay or a lithology table.

    The table holds depths only -- coordinates come from the hole traces in the
    `DrillholeData` object that owns it, so re-compositing never accumulates
    positional error.

    Each value column is given a role, which decides how it is composited:

    ``grade``
        Numeric. Length-weighted mean, weighted also by the density column if
        one is declared. Missing values are skipped rather than propagated.
    ``categorical``
        Rock type, alteration, and the like. The category holding the greatest
        length within a composite wins.
    ``density``
        Numeric, and also the weight applied to the grades. Composited as a
        length-weighted mean of its own.
    ``recovery``
        Numeric: the share of each interval actually recovered. Composited as
        a length-weighted mean, like the density -- a fraction of a length is
        exactly what length-weighting averages -- and never applied as a
        weight to anything: how much a poorly recovered assay should count is
        a modelling decision, not a compositing one. Conversion carries it as
        *metadata* rather than as a variable, beside `HOLEID` and `LENGTH`:
        it describes the sample, and the models must not see it.
    ``flag``
        A categorical marker (drilling method, say) treated like a category.
    ``ignore``
        Carried through untouched: a composite takes the value of its single
        longest contributing interval. Free-text columns land here.

    Columns that are not declared explicitly are given the ``grade`` role if
    they are numeric and ``ignore`` otherwise; `set_role()` corrects them
    afterwards. `__str__` prints the roles in force.

    A column may also declare what it is measured in -- ``units={"Pb": "%",
    "Ag": "ppm"}`` -- which travels with it through compositing and onto the
    variable the conversion builds. It is a label on an ordinary grade, and
    the divisor on a part of a composition, where parts in different units
    have to be brought to a common whole before they can be added up.

    Attributes
    ----------
    data : DataFrame
        The intervals, sorted by hole and depth, with the hole, from and to
        columns renamed to HOLEID, FROM and TO.
    roles : dict
        Column name to role.
    units : dict
        Column name to unit, for the columns that declare one.
    name : str
        A label for the table, used in messages.
    """

    def __init__(self, data, hole="HOLEID", fr="FROM", to="TO",
                 grades=None, categorical=None, density=None, recovery=None,
                 flags=None, ignore=None, units=None, detection_limits=None,
                 name=None):
        """
        Initializer for IntervalTable.

        Parameters
        ----------
        data : DataFrame
            The interval file.
        hole : str
            Column with the hole name.
        fr, to : str
            Columns with the start and end depths of each interval.
        grades, categorical, density, recovery, flags, ignore : str or list
            Columns to assign to each role.
        units : dict
            Column name to unit -- ``"%"``, ``"ppm"``, ``"g/t"``, or a number
            to divide by. Columns not named here are undeclared.
        detection_limits : dict
            Column name to its detection limit, in the column's unit: a
            value under it -- zero, half the limit, or a negative number, as
            exports write a value the laboratory reported as below it --
            becomes the limit, censored below. See `set_detection_limit`.
        name : str
            A label for the table.
        """
        for column, label in ((hole, "hole"), (fr, "fr"), (to, "to")):
            if column not in data.columns:
                raise ValueError(
                    f"column {column} (given as {label}) is not in the data "
                    f"frame; found {list(data.columns)}")

        data = data.rename(columns={hole: HOLE, fr: FROM, to: TO}).copy()
        data[HOLE] = data[HOLE].astype(str).str.strip()
        data[FROM] = _pd.to_numeric(data[FROM], errors="coerce")
        data[TO] = _pd.to_numeric(data[TO], errors="coerce")

        # a column reporting limits as text, `<0.01` and `>10`, becomes
        # numbers with their censoring codes beside them
        for column in [c for c in data.columns if c not in (HOLE, FROM, TO)
                       and not str(c).endswith(_CENSORING)
                       and (data[c].dtype == object
                            # pandas 3 reads text as its own string dtype
                            or _pd.api.types.is_string_dtype(data[c].dtype))]:
            parsed = _parse_reported(data[column].values)
            if parsed is not None:
                data[column] = parsed[0]
                data[_censoring_column(column)] = parsed[1]

        self.data = data.sort_values([HOLE, FROM]).reset_index(drop=True)
        self.name = name
        self.roles = {}
        self.units = {}

        for column in self.value_columns:
            self.roles[column] = \
                "grade" if _pd.api.types.is_numeric_dtype(self.data[column]) \
                else "ignore"
        for role, columns in (("grade", grades), ("categorical", categorical),
                              ("density", density), ("recovery", recovery),
                              ("flag", flags), ("ignore", ignore)):
            for column in _as_list(columns):
                self.set_role(column, role)
        for column, unit in (units or {}).items():
            self.set_unit(column, unit)
        for column, limit in (detection_limits or {}).items():
            self.set_detection_limit(column, limit)

    @classmethod
    def _from_canonical(cls, data, roles, name=None, units=None):
        """Builds a table from data that is already in canonical form."""
        new_table = cls.__new__(cls)
        new_table.data = data
        new_table.roles = dict(roles)
        new_table.units = dict(units or {})
        new_table.name = name
        return new_table

    def __len__(self):
        return self.data.shape[0]

    def __str__(self):
        s = "Object of class " + self.__class__.__name__
        if self.name is not None:
            s += f" named '{self.name}'"
        s += "\n\n"
        s += f"{len(self)} intervals in {len(self.holes)} holes, "
        s += f"totalling {self.length.sum():.1f} m\n\n"
        s += "Column roles:\n"
        for column in self.value_columns:
            s += f"  {column}: {self.roles[column]}"
            if column in self.units:
                s += f" ({self.units[column]})"
            codes = self.censoring(_cast(str, column))
            if codes.any():
                s += f", {int((codes == -1).sum())} below and " \
                     f"{int((codes == 1).sum())} above a limit"
            s += "\n"
        return s

    def __repr__(self):
        return self.__str__()

    @property
    def value_columns(self):
        return [c for c in self.data.columns if c not in (HOLE, FROM, TO)
                and not _is_companion(c, self.data)]

    def censoring(self, column: str) -> _np.ndarray:
        """A column's censoring codes, one per interval: -1 where the value
        lies below the number the table holds (a laboratory's ``<0.01``),
        +1 where it lies above it, 0 where the number is the measurement.
        """
        if column not in self.value_columns:
            raise ValueError(
                f"column {column} is not in table {self.name}; found "
                f"{self.value_columns}")
        companion = _censoring_column(column)
        if companion not in self.data.columns:
            return _np.zeros(len(self.data), dtype=_np.int8)
        return _np.nan_to_num(
            self.data[companion].to_numpy(dtype=float)).astype(_np.int8)

    def set_detection_limit(self, column: str,
                            limit: float) -> "IntervalTable":
        """Declares a grade column's detection limit.

        Every value under it becomes the limit, censored below: exports
        write a value the laboratory reported as below its limit in
        several ways -- zero, half the limit, the limit negated -- and all
        of them lie under it. A value at the limit or above is a
        measurement. Text such as ``<0.01`` is read as censored when the
        table is built, whether or not a limit is declared; this is for
        the numbers that lost their ``<``.

        Parameters
        ----------
        column
            The grade column.
        limit
            The detection limit, in the column's unit.

        Returns
        -------
        self, so that calls can be chained.
        """
        if column not in self.value_columns \
                or not _pd.api.types.is_numeric_dtype(self.data[column]):
            raise ValueError(
                f"column {column} of table {self.name} is not a numeric "
                f"column; found {self.value_columns}")
        limit = float(limit)
        values = self.data[column].to_numpy(dtype=float)
        under = _np.isfinite(values) & (values < limit)
        codes = _np.where(_np.isfinite(values), self.censoring(column),
                          0).astype(float)
        codes[under] = -1.0
        values = _np.where(under, limit, values)
        self.data[column] = values
        self.data[_censoring_column(column)] = _np.where(
            codes == 0, _np.nan, codes)
        return self

    @property
    def holes(self):
        return _pd.unique(self.data[HOLE])

    @property
    def length(self):
        return self.data[TO].values - self.data[FROM].values

    @property
    def density_column(self):
        columns = self.columns_with_role("density")
        if len(columns) > 1:
            raise ValueError(
                f"table {self.name} declares more than one density column: "
                f"{columns}")
        return columns[0] if len(columns) == 1 else None

    def columns_with_role(self, role: str) -> list[str]:
        if role not in ROLES:
            raise ValueError(f"unknown role {role}; expected one of {ROLES}")
        return [c for c in self.value_columns if self.roles.get(c) == role]

    def set_role(self, column: str, role: str) -> "IntervalTable":
        """Declares (or redeclares) how a column is to be composited."""
        if role not in ROLES:
            raise ValueError(f"unknown role {role}; expected one of {ROLES}")
        if column not in self.data.columns:
            raise ValueError(
                f"column {column} is not in table {self.name}; found "
                f"{self.value_columns}")
        if column in (HOLE, FROM, TO) or _is_companion(column, self.data):
            raise ValueError(f"column {column} is reserved")
        self.roles[column] = role
        return self

    def set_unit(self, column: str, unit: "_types.Unit | None") -> "IntervalTable":
        """Declares what a column is measured in.

        A label on an ordinary grade, and the divisor on a part of a
        composition, where parts in different units have to be brought to a
        common whole before they can be added up. Anything `UNITS` names, or
        a number to divide by; `None` takes the declaration back.
        """
        if column not in self.data.columns:
            raise ValueError(
                f"column {column} is not in table {self.name}; found "
                f"{self.value_columns}")
        if unit is None:
            self.units.pop(column, None)
            return self
        _variables._divisor(unit)
        self.units[column] = unit
        return self

    def rename(self, columns: "dict[str, str]") -> "IntervalTable":
        """
        Renames value columns, carrying their roles and units with them.

        The roles are held beside the data, keyed by column name, so renaming
        the data frame's columns directly leaves them behind: the column
        quietly stops being a grade, and printing or compositing the table
        raises. Rename here instead — or rename the data frame before it is
        added, which is the other place where the two cannot drift apart.

        Column names become variable names in `as_point_data()`, so this is the
        last chance to tidy them before they reach a model.

        Parameters
        ----------
        columns : dict
            Maps each current column name to its new one.

        Returns
        -------
        self, so that calls can be chained, as with `set_role`.
        """
        columns = dict(columns)

        unknown = [c for c in columns if c not in self.data.columns]
        if len(unknown) > 0:
            raise ValueError(
                f"column(s) {sorted(map(str, unknown))} are not in table "
                f"{self.name}; found {self.value_columns}")

        touched = [c for c in list(columns) + list(columns.values())
                   if c in (HOLE, FROM, TO)]
        if len(touched) > 0:
            raise ValueError(
                f"column(s) {sorted(set(touched))} are reserved; the hole and "
                f"depth columns are named when the table is built")

        new_names = list(columns.values())
        kept = [c for c in self.data.columns if c not in columns]
        taken = sorted(set(new_names) & set(kept))
        repeated = sorted({c for c in new_names if new_names.count(c) > 1})
        if len(taken) > 0 or len(repeated) > 0:
            raise ValueError(
                f"the new names would collide: {taken + repeated} would name "
                f"more than one column")

        companions = {_censoring_column(old): _censoring_column(new)
                      for old, new in columns.items()
                      if _censoring_column(old) in self.data.columns}
        for old, new in columns.items():
            companions.update(
                {share: _share_column(new, label) for label, share
                 in _share_columns(self.data, old).items()})
        self.data = self.data.rename(columns={**columns, **companions})
        self.roles = {columns.get(str(name), name): role
                      for name, role in self.roles.items()}
        self.units = {columns.get(str(name), name): unit
                      for name, unit in self.units.items()}
        return self

    def validate(self, on_error="warn", collar=None):
        """
        Checks the intervals for the problems that break compositing.

        Overlapping intervals, non-positive lengths, missing depths and holes
        with no collar are errors: the aggregation assumes intervals within a
        hole are sorted and disjoint. Gaps and intervals running past the end
        of the hole are only reported, since assay tables are legitimately
        incomplete, and so is a value above the whole its declared unit
        measures -- 120 in a column called a percentage -- which is the shape
        a mislabelled unit takes.

        Parameters
        ----------
        on_error : str
            One of "warn", "raise" or "ignore".
        collar : DataFrame
            Collar table indexed by hole, used to check hole names and lengths.

        Returns
        -------
        report : DataFrame
            One row per problem found, with its hole, depths and severity.
        """
        if on_error not in ("warn", "raise", "ignore"):
            raise ValueError("on_error must be 'warn', 'raise' or 'ignore'")

        data = self.data
        hole = data[HOLE].values
        start = data[FROM].values
        end = data[TO].values
        found = []

        def report(mask, issue, severity):
            index = _np.where(mask)[0]
            if len(index) > 0:
                found.append(_pd.DataFrame(
                    {HOLE: hole[index], FROM: start[index], TO: end[index],
                     "issue": issue, "severity": severity}))

        report(_np.isnan(start) | _np.isnan(end), "missing depth", "error")

        with _np.errstate(invalid="ignore"):
            report(end <= start, "non-positive length", "error")

        if len(data) > 1:
            same_hole = hole[1:] == hole[:-1]
            with _np.errstate(invalid="ignore"):
                overlaps = same_hole & (start[1:] < end[:-1] - _TOL)
                gaps = same_hole & (start[1:] > end[:-1] + _TOL)
            report(_np.concatenate([[False], overlaps]),
                   "overlaps the previous interval", "error")
            report(_np.concatenate([[False], gaps]),
                   "gap after the previous interval", "warning")

        for column, unit in self.units.items():
            # a value above the whole its unit measures is the shape a
            # mislabelled column takes: ppm read as percent, most often
            numeric = _np.asarray(
                _pd.to_numeric(data[column], errors="coerce"), dtype=float)
            with _np.errstate(invalid="ignore"):
                report(numeric > _variables._divisor(unit),
                       "%s is above one whole in %s" % (column, unit),
                       "warning")

        if collar is not None:
            report(~_pd.Index(hole).isin(collar.index),
                   "hole is not in the collar table", "error")
            if "LENGTH" in collar.columns:
                total = collar["LENGTH"].reindex(hole).values
                with _np.errstate(invalid="ignore"):
                    report(end > total + _TOL,
                           "interval runs past the end of the hole", "warning")

        if len(found) == 0:
            return _pd.DataFrame(
                columns=[HOLE, FROM, TO, "issue", "severity"])

        found = _pd.concat(found, ignore_index=True)
        if on_error != "ignore":
            self._announce(found, on_error)
        return found

    def _announce(self, found, on_error):
        summary = found.groupby(["severity", "issue"]).size()
        lines = [f"  {count} interval(s): {issue} ({severity})"
                 for (severity, issue), count in summary.items()]
        message = f"problems in interval table {self.name}:\n" \
                  + "\n".join(lines)

        if on_error == "raise" and (found["severity"] == "error").any():
            raise ValueError(message)
        _warnings.warn(message, stacklevel=3)

    def subset_holes(self, holes: "Sequence[str]") -> "IntervalTable":
        """A copy of this table containing the given holes only."""
        keep = self.data[HOLE].isin(list(holes))
        return self._from_canonical(
            self.data.loc[keep].reset_index(drop=True), self.roles, self.name,
            self.units)

    def category_legend(self, column: str) -> _pd.DataFrame:
        """
        The distinct values of a column, and how much of the hole each holds.

        This is the starting point for grouping categories without a GUI: write
        it out with `to_csv()`, edit the `group` column in a spreadsheet -- it
        starts as a copy of the label -- and read it back into
        `group_categories()`. The rows are sorted by length, so the codes that
        carry the deposit come first and a long legend can be worked down from
        the top.

        Parameters
        ----------
        column : str
            The column to describe.

        Intervals carrying no value get a row of their own, with a missing
        label, so the legend accounts for every interval in the table and the
        unlogged ground is visible while the grouping is being decided. It says
        nothing about the depths no interval covers at all --
        `DrillholeData.fill_unlogged()` turns those into intervals, and
        `validate()` reports them.

        Returns
        -------
        legend : DataFrame
            One row per value, with the number of intervals it appears in, the
            total length it accounts for, and the `group` column to edit.
        """
        if column not in self.data.columns:
            raise ValueError(
                f"column {column} is not in table {self.name}; found "
                f"{self.value_columns}")

        frame = _pd.DataFrame({"label": self.data[column].values,
                               "length": self.length})
        legend = frame.groupby("label", dropna=False).agg(
            n_intervals=("length", "size"), length=("length", "sum"))
        legend = legend.sort_values("length", ascending=False).reset_index()
        legend["group"] = legend["label"]
        return legend

    def group_categories(self, column, groups, new_column=None, other=None):
        """
        Lumps the values of a column into fewer categories.

        Logging codes are usually far too many to model directly, and which of
        them behave alike is a judgement only the geologist can make.

        Parameters
        ----------
        column : str
            The column to group.
        groups : dict or DataFrame
            Either a mapping from each new category to the values it takes in,
            as ``{"ore": ["MSST", "SLTST"], "waste": "SHALE"}``, or a legend
            from `category_legend()` with its `group` column edited.
        new_column : str
            Where to put the result. The column is replaced by default; naming
            a new one keeps the original codes alongside the groups.
        other : str
            What to call the values that no group claims. They keep their own
            label by default, with a warning naming them. Missing values stay
            missing either way.

        Returns
        -------
        table : IntervalTable
            A new table; this one is left alone.
        """
        if column not in self.data.columns:
            raise ValueError(
                f"column {column} is not in table {self.name}; found "
                f"{self.value_columns}")

        if isinstance(groups, _pd.DataFrame):
            if not {"label", "group"}.issubset(groups.columns):
                raise ValueError(
                    "a legend must carry the 'label' and 'group' columns that "
                    "category_legend() produces")
            groups = {name: list(rows["label"])
                      for name, rows in groups.groupby("group")}

        mapping = {}
        for name, members in groups.items():
            for label in _as_list(members):
                if mapping.get(label, name) != name:
                    raise ValueError(
                        f"value {label!r} was placed in both "
                        f"{mapping[label]!r} and {name!r}")
                mapping[label] = name

        value = _pd.Series(self.data[column].values)
        unknown = set(mapping) - set(value.dropna().unique())
        if len(unknown) > 0:
            _warnings.warn(
                f"{len(unknown)} value(s) named in the groups do not appear in "
                f"{column}: {sorted(map(str, unknown))[:5]}")

        grouped = value.map(mapping)
        loose = grouped.isna() & value.notna()
        if loose.any():
            left_out = sorted(map(str, set(value[loose])))
            if other is None:
                _warnings.warn(
                    f"{len(left_out)} value(s) of {column} were left out of "
                    f"the groups and kept their own label: {left_out[:5]}. "
                    f"Name them, or pass other= to lump them together")
                grouped = grouped.where(~loose, value)
            else:
                grouped = grouped.where(~loose, other)

        target = column if new_column is None else new_column
        data = self.data.copy()
        data[target] = grouped.values

        # a composite's shares are summed into their groups' shares
        held = _share_columns(data, column)
        if held:
            named = {str(label): name for label, name in mapping.items()}
            summed = {}
            for label, share in held.items():
                group = named.get(label, label if other is None else other)
                values = data[share].to_numpy(dtype=float)
                summed[group] = summed[group] + values \
                    if group in summed else values
            if target == column:
                data = data.drop(columns=list(held.values()))
            for group, values in summed.items():
                data[_share_column(target, group)] = values

        roles = dict(self.roles)
        roles[target] = "categorical"
        return self._from_canonical(data, roles, self.name, self.units)

    def aggregate_onto(self, targets):
        """
        Composites this table onto the given target intervals.

        Parameters
        ----------
        targets : DataFrame
            Intervals with the HOLEID, FROM and TO columns, sorted by hole and
            depth.

        Returns
        -------
        table : IntervalTable
            A new table on the target support, with the same column roles.
        """
        source = self.data
        source_rows = source.groupby(HOLE, sort=False).indices
        n_target = targets.shape[0]

        target_index, source_index, overlap = [], [], []
        for hole, rows in targets.groupby(HOLE, sort=False).indices.items():
            matching = source_rows.get(hole)
            if matching is None:
                continue
            local_target, local_source, local_overlap = _overlap_pairs(
                targets[FROM].values[rows], targets[TO].values[rows],
                source[FROM].values[matching], source[TO].values[matching])
            target_index.append(rows[local_target])
            source_index.append(matching[local_source])
            overlap.append(local_overlap)

        if len(target_index) > 0:
            target_index = _np.concatenate(target_index)
            source_index = _np.concatenate(source_index)
            overlap = _np.concatenate(overlap)
        else:
            target_index = source_index = _np.zeros(0, dtype=int)
            overlap = _np.zeros(0)

        out = _pd.DataFrame({HOLE: targets[HOLE].values,
                             FROM: targets[FROM].values,
                             TO: targets[TO].values})

        # grades are weighted by mass where a density is available, by length
        # otherwise; the density itself is only ever weighted by length
        density = self.density_column
        grade_weight = overlap
        if density is not None:
            value = source[density].values.astype(float)[source_index]
            grade_weight = overlap * _np.where(_np.isnan(value), 1.0, value)

        for column in self.columns_with_role("grade"):
            out[column] = _weighted_mean(
                source[column].values, target_index, source_index,
                grade_weight, n_target)
            companion = _censoring_column(column)
            if companion in source.columns:
                # the composite of a censored interval is taken with it at
                # its limit, and is censored on that side; one holding
                # limits on both sides has no bound and is left missing
                codes, unbounded = _censored_composite(
                    source[companion].values, source[column].values,
                    target_index, source_index, grade_weight, n_target)
                out[companion] = codes
                out.loc[unbounded, column] = _np.nan
        # the density and the recovery are only ever weighted by length: the
        # first is what the mass weighting is built from, and the second is a
        # fraction of a length, which is exactly what length-weighting
        # averages
        for role in ("density", "recovery"):
            for column in self.columns_with_role(role):
                out[column] = _weighted_mean(
                    source[column].values, target_index, source_index,
                    overlap, n_target)
        for role in ("categorical", "flag"):
            for column in self.columns_with_role(role):
                out[column] = _weighted_majority(
                    source[column].values, target_index, source_index,
                    overlap, n_target)
        shares = {}
        for column in self.columns_with_role("categorical"):
            shares.update(_composited_shares(
                source, column, target_index, source_index, overlap,
                n_target))
        for column in self.columns_with_role("ignore"):
            out[column] = _longest_contributor(
                source[column].values, target_index, source_index,
                overlap, n_target)
        # the codes of a column that is not a grade: a density or a
        # recovery is a mean too, and anything else takes its value from one
        # interval, which brings its code along
        for column in self.value_columns:
            companion = _censoring_column(column)
            if companion not in source.columns or companion in out.columns:
                continue
            if self.roles[column] in ("density", "recovery"):
                codes, unbounded = _censored_composite(
                    source[companion].values, source[column].values,
                    target_index, source_index, overlap, n_target)
                out.loc[unbounded, column] = _np.nan
            else:
                codes = _longest_contributor(
                    source[companion].values, target_index, source_index,
                    overlap, n_target)
            out[companion] = codes

        out = out[[c for c in self.data.columns
                   if not (c in source.columns
                           and _SHARE in str(c)
                           and _is_companion(c, source))]]
        for share, values in shares.items():
            out[share] = values
        return self._from_canonical(out, self.roles, self.name, self.units)


# --------------------------------------------------------------------------- #
# drillhole data
# --------------------------------------------------------------------------- #
class DrillholeData(_data._SpatialData):
    """
    Drillhole data: a set of collars, their traces, and any number of interval
    tables.

    This object is not fed to a model. It is a staging area in which the raw
    files are checked, desurveyed and composited, and from which point data is
    produced with `as_point_data()` or `as_classification_input()`.

    The hole path is computed by minimum curvature from the survey table. Holes
    with no survey are taken as straight, following the collar dip and azimuth,
    or vertical if those are absent.

    Attributes
    ----------
    collar : DataFrame
        Indexed by hole, with the X, Y and Z coordinates, the hole LENGTH, and
        the fallback DIP and AZIMUTH.
    intervals : dict
        Name to `IntervalTable`.
    """

    def __init__(self, collar, survey=None, hole="HOLEID", x="X", y="Y",
                 z="Z", length=None, dip=None, azimuth=None, depth="DEPTH",
                 dip_positive_down=True):
        """
        Initializer for DrillholeData.

        Parameters
        ----------
        collar : DataFrame
            One row per hole, with its coordinates.
        survey : DataFrame
            Downhole survey stations. Optional.
        hole : str
            Column with the hole name, in every table.
        x, y, z : str
            Columns in collar with the coordinates.
        length : str
            Column in collar with the total length of the hole. Optional, but
            needed to check intervals running past the end of a hole.
        dip, azimuth : str
            Columns with the attitude, in collar (as a fallback for holes with
            no survey) and in survey.
        depth : str
            Column in survey with the depth of each station.
        dip_positive_down : bool
            Whether a positive dip points downwards, as in the rest of geoML.
            Databases recording downward holes as negative need False here.

        Interval tables are added afterwards with `add_intervals()`.
        """
        super().__init__()
        self._n_dim = 3
        self.intervals = {}
        self.dip_positive_down = dip_positive_down

        for column in (hole, x, y, z):
            if column not in collar.columns:
                raise ValueError(
                    f"column {column} is not in the collar table; found "
                    f"{list(collar.columns)}")

        holes = collar[hole].astype(str).str.strip()
        if holes.duplicated().any():
            repeated = holes[holes.duplicated()].unique()
            raise ValueError(f"repeated holes in the collar table: "
                             f"{list(repeated)}")

        self.collar = _pd.DataFrame(
            {"X": collar[x].values.astype(float),
             "Y": collar[y].values.astype(float),
             "Z": collar[z].values.astype(float),
             "LENGTH": collar[length].values.astype(float)
             if length is not None else _np.nan,
             "DIP": collar[dip].values.astype(float)
             if dip is not None and dip in collar.columns else _np.nan,
             "AZIMUTH": collar[azimuth].values.astype(float)
             if azimuth is not None and azimuth in collar.columns else _np.nan},
            index=_pd.Index(holes.values, name=HOLE))

        self._traces = self._build_traces(survey, hole, depth, dip, azimuth)
        self._n_data = self.collar.shape[0]
        self._update_bounding_box()

    def _build_traces(self, survey, hole, depth, dip, azimuth):
        stations = {}
        if survey is not None:
            for column in (hole, depth):
                if column not in survey.columns:
                    raise ValueError(
                        f"column {column} is not in the survey table; found "
                        f"{list(survey.columns)}")
            if dip is None or azimuth is None:
                raise ValueError(
                    "dip and azimuth columns are needed to use a survey table")

            survey = _pd.DataFrame(
                {HOLE: survey[hole].astype(str).str.strip().values,
                 "DEPTH": _pd.to_numeric(survey[depth],
                                         errors="coerce").values,
                 "DIP": _pd.to_numeric(survey[dip], errors="coerce").values,
                 "AZIMUTH": _pd.to_numeric(survey[azimuth],
                                           errors="coerce").values})
            survey = survey.dropna().sort_values([HOLE, "DEPTH"])

            unknown = set(survey[HOLE]) - set(self.collar.index)
            if len(unknown) > 0:
                _warnings.warn(
                    f"{len(unknown)} hole(s) in the survey table have no "
                    f"collar and were dropped: {sorted(unknown)[:5]}")
                survey = survey[survey[HOLE].isin(self.collar.index)]
            stations = dict(tuple(survey.groupby(HOLE, sort=False)))

        traces = {}
        vertical = 0
        for name, row in self.collar.iterrows():
            table = stations.get(name)
            if table is not None and table.shape[0] > 0:
                station_depth = table["DEPTH"].values
                station_dip = table["DIP"].values
                station_azimuth = table["AZIMUTH"].values
            else:
                # a straight hole along the collar attitude; vertical when the
                # collar does not record one
                station_depth = _np.zeros(1)
                if _np.isnan(row["DIP"]):
                    vertical += 1
                    station_dip = _np.array(
                        [90.0 if self.dip_positive_down else -90.0])
                else:
                    station_dip = _np.array([row["DIP"]])
                station_azimuth = _np.array(
                    [0.0 if _np.isnan(row["AZIMUTH"]) else row["AZIMUTH"]])

            if station_depth[0] > _TOL:
                # the trace must start at the collar
                station_depth = _np.concatenate([[0.0], station_depth])
                station_dip = _np.concatenate([station_dip[:1], station_dip])
                station_azimuth = _np.concatenate(
                    [station_azimuth[:1], station_azimuth])

            traces[name] = _HoleTrace(
                row[["X", "Y", "Z"]].values.astype(float),
                station_depth,
                _inclination(station_dip, self.dip_positive_down),
                station_azimuth * _np.pi / 180)

        if vertical > 0:
            _warnings.warn(
                f"{vertical} hole(s) have neither survey nor collar dip, and "
                f"were taken as vertical")
        return traces

    def _desurveyed_points(self):
        """The holes as a point cloud: collars, stations, toes, interval ends.

        What the bounding box is measured from, and what a grid fitting a
        rotation to the drilling (`RotatedGrid3D.from_data`) reads -- the
        drillholes never expose `coordinates` of their own, being interval
        data rather than points.
        """
        points = [self.collar[["X", "Y", "Z"]].values]
        for name, trace in self._traces.items():
            points.append(trace.station_coordinates)

        toe = self.collar["LENGTH"]
        known = toe.notna()
        if known.any():
            points.append(self.coordinates_at(
                toe.index[known].values, toe[known].values))

        for table in self.intervals.values():
            points.append(self.coordinates_at(table.data[HOLE].values,
                                              table.data[TO].values))

        points = _np.concatenate(points, axis=0)
        return points[_np.all(_np.isfinite(points), axis=1)]

    def _update_bounding_box(self):
        self._bounding_box = _data.BoundingBox.from_array(
            self._desurveyed_points())

    def __str__(self):
        s = "Object of class " + self.__class__.__name__ + "\n\n"
        s += f"{self.n_holes} drillholes, "
        s += f"{self._survey_count} of them surveyed\n"
        total = self.collar["LENGTH"].sum()
        if _np.isfinite(total) and total > 0:
            s += f"{total:.1f} m drilled\n"
        s += "\n"
        if len(self.intervals) == 0:
            s += "No interval tables"
        else:
            s += "Interval tables:\n"
            for name, table in self.intervals.items():
                s += f"  {name}: {len(table)} intervals, columns " \
                     f"{table.value_columns}\n"
        return s

    def __repr__(self):
        # a container shows its summary when named on its own, as the ones in
        # `data` do
        return self.__str__()

    @property
    def n_holes(self):
        return self.collar.shape[0]

    @property
    def _survey_count(self):
        return sum(1 for t in self._traces.values() if len(t.depth) > 1)

    @classmethod
    def from_geoh5(cls, workspace: "_types.PathLike | _GeoH5Workspace",
                   name: "str | None" = None) -> "DrillholeData":
        """
        Reads drillholes from a geoh5 workspace.

        Every hole becomes a collar row named as the file names it, its
        survey stations come across with **geoh5's own dip convention
        converted** — there a vertical downward hole reads -90, so the
        object is built with `dip_positive_down=False` — and each named
        *property group* holding FROM/TO columns becomes one interval
        table of that name, gathered across the holes. Referenced
        (coded) columns take the categorical role; depth-associated
        readings, which cover no interval, are left out. `name` narrows
        the read to one drillhole group, or to one hole.

        Needs the `geoh5py` package: `pip install geoml[geoh5]`.

        Parameters
        ----------
        workspace
            Path of the workspace to read, or an open
            `geoml.data.geoh5.Workspace`.
        name
            A drillhole group, or a single hole, when the file holds
            more than one.

        Returns
        -------
        data : DrillholeData
            Ready for validation, compositing and conversion, like any
            other drillhole database.

        Raises
        ------
        ValueError
            If the workspace holds no drillholes, or none of the given
            name.
        """
        import geoml.data.geoh5 as _geoh5io
        collar, survey, tables = _geoh5io.read_drillholes(workspace, name)
        data = cls(collar, survey if len(survey) else None,
                   hole="HOLEID", x="X", y="Y", z="Z",
                   dip="DIP", azimuth="AZIMUTH", depth="DEPTH",
                   dip_positive_down=False)
        for label, frame in tables.items():
            text = [column for column in frame.columns
                    if column not in ("HOLEID", "FROM", "TO")
                    and not _pd.api.types.is_numeric_dtype(frame[column])]
            data.add_intervals(label, frame,
                               categorical=text if text else None)
        return data

    def add_intervals(self, name: str, data: _pd.DataFrame,
                      on_error: str = "warn",
                      **kwargs) -> "DrillholeData":
        """
        Adds an interval table.

        Parameters
        ----------
        name : str
            A label for the table, used to refer to it later.
        data : DataFrame or IntervalTable
            The interval file. A data frame is passed to `IntervalTable` along
            with the remaining arguments.
        on_error : str
            Passed to `IntervalTable.validate()`: "warn", "raise" or "ignore".

        Returns
        -------
        self, so that calls can be chained.
        """
        table = data if isinstance(data, IntervalTable) \
            else IntervalTable(data, name=name, **kwargs)
        table.name = name

        unknown = set(table.holes) - set(self.collar.index)
        if len(unknown) > 0:
            _warnings.warn(
                f"{len(unknown)} hole(s) in table {name} have no collar and "
                f"were dropped: {sorted(unknown)[:5]}")
            table = table.subset_holes(
                sorted(set(table.holes) - unknown))

        table.validate(on_error=on_error, collar=self.collar)
        self.intervals[name] = table
        self._update_bounding_box()
        return self

    def rename(self, table, columns):
        """
        Renames columns of one of the interval tables.

        The roles travel with the columns; see `IntervalTable.rename()`. This
        is the way to tidy the names of a database that was built for you — by
        `datasets.macpass()`, say — where the data frames were never in reach.

        Parameters
        ----------
        table : str
            Name of the interval table.
        columns : dict
            Maps each current column name to its new one.

        Returns
        -------
        self, so that calls can be chained.
        """
        if table not in self.intervals:
            raise ValueError(
                f"there is no table named {table}; found "
                f"{list(self.intervals.keys())}")
        self.intervals[table].rename(columns)
        return self

    def set_unit(self, table: str,
                 units: "dict[str, _types.Unit | None]") -> "DrillholeData":
        """
        Declares what the columns of one interval table are measured in.

        Several at a time, which is how they are usually read off an assay
        certificate; see `IntervalTable.set_unit()` for what a unit is worth.
        Declare them before compositing: the units travel with the columns
        into whatever a composite or a subset returns, but those are new
        objects, so a declaration made on one does not reach the other.

        Parameters
        ----------
        table : str
            Name of the interval table.
        units : dict
            Maps each column to its unit -- ``"%"``, ``"ppm"``, ``"g/t"``,
            or a number to divide by. ``None`` takes a declaration back.

        Returns
        -------
        self, so that calls can be chained.
        """
        if table not in self.intervals:
            raise ValueError(
                f"there is no table named {table}; found "
                f"{list(self.intervals.keys())}")
        for column, unit in units.items():
            self.intervals[table].set_unit(column, unit)
        return self

    def set_detection_limit(self, table: str,
                            limits: "dict[str, float]") -> "DrillholeData":
        """
        Declares the detection limits of one interval table's columns.

        Several at a time; see `IntervalTable.set_detection_limit()` for
        what a limit does to the values under it. Declare them before
        compositing: the codes travel with the columns into whatever a
        composite returns, but a declaration made afterwards on the
        original does not reach the composite.

        Parameters
        ----------
        table : str
            Name of the interval table.
        limits : dict
            Maps each column to its detection limit, in the column's unit.

        Returns
        -------
        self, so that calls can be chained.
        """
        if table not in self.intervals:
            raise ValueError(
                f"there is no table named {table}; found "
                f"{list(self.intervals.keys())}")
        for column, limit in limits.items():
            self.intervals[table].set_detection_limit(column, limit)
        return self

    def rename_table(self, name: str, new_name: str) -> "DrillholeData":
        """
        Renames an interval table, keeping its position.

        Parameters
        ----------
        name : str
            The table's current name.
        new_name : str
            What to call it instead.

        Returns
        -------
        self, so that calls can be chained.
        """
        if name not in self.intervals:
            raise ValueError(
                f"there is no table named {name}; found "
                f"{list(self.intervals.keys())}")
        if new_name != name and new_name in self.intervals:
            raise ValueError(
                f"there is already a table named {new_name}; drop it first "
                f"if it is to be replaced")
        # rebuilt rather than popped back in, so the table keeps its place --
        # the order is what `as_point_data` merges by default
        self.intervals = {new_name if key == name else key: table
                          for key, table in self.intervals.items()}
        self.intervals[new_name].name = new_name
        return self

    def drop_table(self, name: str) -> "DrillholeData":
        """
        Removes an interval table.

        Parameters
        ----------
        name : str
            The table to remove.

        Returns
        -------
        self, so that calls can be chained.
        """
        if name not in self.intervals:
            raise ValueError(
                f"there is no table named {name}; found "
                f"{list(self.intervals.keys())}")
        del self.intervals[name]
        self._update_bounding_box()
        return self

    def validate(self, on_error="warn"):
        """Validates every interval table. Returns a combined report."""
        found = [table.validate(on_error=on_error, collar=self.collar)
                 .assign(table=name)
                 for name, table in self.intervals.items()]
        # a clean table reports an empty frame, which carries no dtypes for the
        # concatenation to go by
        found = [report for report in found if len(report) > 0]
        if len(found) == 0:
            return _pd.DataFrame(
                columns=[HOLE, FROM, TO, "issue", "severity", "table"])
        return _pd.concat(found, ignore_index=True)

    def coordinates_at(self, holes: _types.ArrayLike,
                       depths: _types.ArrayLike) -> _np.ndarray:
        """
        The coordinates of the given depths in the given holes.

        Parameters
        ----------
        holes : array
            Hole name of each point.
        depths : array
            Depth of each point along its hole.

        Returns
        -------
        coordinates : array
            An (n_points, 3) array. Holes with no collar give NaN.
        """
        holes = _np.asarray(holes, dtype=object)
        depths = _np.asarray(depths, dtype=float)
        out = _np.full([len(depths), 3], _np.nan, dtype=float)

        for name in _pd.unique(holes):
            trace = self._traces.get(name)
            if trace is None:
                continue
            rows = _np.where(holes == name)[0]
            out[rows] = trace.coordinates_at(depths[rows])
        return out

    def _interval_support(self, holes, top, bottom, centres, piece):
        """Each interval as a support along its hole.

        An interval of length `L` is cut into ``ceil(L / piece)`` equal
        pieces, read at their midpoints: points, not balls, because a ball
        would give the core a width it does not have (`docs/support.md`,
        the cutting study). Rows with fewer pieces pad with zero weight.

        Returns
        -------
        offsets, weights, extents : numpy.ndarray
            ``[n, m, 3]``, ``[n, m]`` and ``[n, m]`` (all zero), relative
            to `centres`.
        """
        length = bottom - top
        if isinstance(piece, str):
            if piece != "auto":
                raise ValueError(f"piece must be a length or 'auto', "
                                 f"not {piece!r}")
            # the median, not the shortest: one short interval (a contact
            # given a length, a few centimetres of assay) would otherwise
            # cut every other interval into the cap
            positive = length[length > 0]
            if positive.size == 0:
                piece = 1.0
            else:
                piece = _np.median(positive) / 8
            cap = 32
        else:
            piece = float(piece)
            if not piece > 0:
                raise ValueError(f"piece must be a positive length, "
                                 f"not {piece}")
            cap = None
        count = _np.maximum(_np.ceil(length / piece - 1e-9), 1).astype(int)
        count[length <= 0] = 1
        if cap is not None:
            count = _np.minimum(count, cap)
        n, m = len(length), int(count.max(initial=1))

        slot = _np.arange(m)[None, :]
        used = slot < count[:, None]
        # midpoints of equal pieces; padded slots sit on the centre
        fraction = _np.where(used, (slot + 0.5) / count[:, None], 0.0)
        depth = top[:, None] + fraction * length[:, None]
        points = self.coordinates_at(_np.repeat(holes, m),
                                     depth.ravel()).reshape(n, m, 3)
        offsets = _np.where(used[:, :, None],
                            points - centres[:, None, :], 0.0)
        weights = used / count[:, None]
        return offsets, weights, _np.zeros([n, m])

    # ----------------------------------------------------------------------- #
    # compositing
    # ----------------------------------------------------------------------- #
    def _resolve_domain(self, domain):
        """Finds the table and column a domain refers to."""
        if isinstance(domain, (tuple, list)):
            name, column = domain
            return self.intervals[name], column

        if domain in self.intervals:
            table = self.intervals[domain]
            columns = table.columns_with_role("categorical")
            if len(columns) != 1:
                raise ValueError(
                    f"table {domain} has {len(columns)} categorical columns "
                    f"{columns}; name one explicitly, as ('{domain}', column)")
            return table, columns[0]

        for table in self.intervals.values():
            if domain in table.columns_with_role("categorical"):
                return table, domain

        raise ValueError(f"no categorical column or table named {domain}")

    def _hole_extent(self):
        """The depth range covered by the interval tables, per hole."""
        if len(self.intervals) == 0:
            raise _data.NoDataError("no interval tables have been added")

        covered = _pd.concat(
            [t.data[[HOLE, FROM, TO]] for t in self.intervals.values()],
            ignore_index=True)
        extent = covered.groupby(HOLE, sort=True).agg({FROM: "min", TO: "max"})
        return extent.reset_index()

    def composite(self, length: float = 1.0,
                  domain: str | None = None) -> "DrillholeData":
        """
        Composites every interval table onto a common support.

        Runs of the given length are laid out along each hole and every table
        is aggregated onto them, so the tables come out sharing one support and
        can be merged row for row by `as_point_data()`.

        Numeric columns are averaged weighted by length, or by length times
        density where the table declares a density column, skipping missing
        values. Categories are decided by the greatest length within the run.
        A run shorter than `length` is kept whole and the residual of a longer
        one is merged into its last run, so no stubs are produced.

        Parameters
        ----------
        length : float
            The length of the composites.
        domain : str or tuple
            A categorical column whose boundaries the composites must honour,
            given as a table name, a column name, or a (table, column) pair.
            Without it the runs ignore geology, which smears contacts.

        Returns
        -------
        drillholes : DrillholeData
            A new object with the same collars and traces.
        """
        if domain is None:
            zones = self._hole_extent()
        else:
            table, column = self._resolve_domain(domain)
            zones = _merge_runs(table.data, column)

        return self._composite_onto(_fixed_runs(zones, length))

    def composite_fixed(self, length: float = 1.0) -> "DrillholeData":
        """
        Composites onto runs of fixed length, ignoring any geology.

        The same as `composite()` with no domain; kept as a separate name
        because ignoring domain boundaries is a deliberate choice.
        """
        return self.composite(length=length, domain=None)

    def composite_to(self, table: str) -> "DrillholeData":
        """
        Composites every table onto the intervals of one of them.

        This is the way to bring assays onto the geological intervals that were
        logged, rather than onto an arbitrary run length.

        Parameters
        ----------
        table : str or IntervalTable
            The table whose intervals become the support.
        """
        source = self.intervals[table] if isinstance(table, str) else table
        targets = source.data[[HOLE, FROM, TO]].copy()
        return self._composite_onto(targets)

    def _composite_onto(self, targets):
        targets = targets.sort_values([HOLE, FROM]).reset_index(drop=True)

        new_object = _copy.copy(self)
        new_object.intervals = {
            name: table.aggregate_onto(targets)
            for name, table in self.intervals.items()}
        new_object._update_bounding_box()
        return new_object

    def merge_domains(self, domain):
        """
        Merges touching intervals sharing a category into single runs.

        Parameters
        ----------
        domain : str or tuple
            The categorical column, as in `composite()`.

        Returns
        -------
        table : IntervalTable
            A table with one interval per run.
        """
        table, column = self._resolve_domain(domain)
        merged = _merge_runs(table.data, column)
        return IntervalTable._from_canonical(
            merged, {column: "categorical"}, name=f"{table.name}_merged")

    # ----------------------------------------------------------------------- #
    # subsetting and grouping
    # ----------------------------------------------------------------------- #
    def subset_holes(self, holes):
        """
        The given holes only, with everything logged in them.

        Parameters
        ----------
        holes : str or list
            The names of the holes to keep.

        Returns
        -------
        drillholes : DrillholeData
            A new object with the selected collars, their traces, and every
            interval table cut down to them.
        """
        wanted = set(str(hole).strip() for hole in _as_list(holes))
        keep = [hole for hole in self.collar.index if hole in wanted]
        if len(keep) == 0:
            raise _data.NoDataError(
                "none of the given holes are in the collar table")

        unknown = wanted - set(keep)
        if len(unknown) > 0:
            _warnings.warn(
                f"{len(unknown)} of the given holes are not in the collar "
                f"table and were skipped: {sorted(unknown)[:5]}")

        new_object = _copy.copy(self)
        new_object.collar = self.collar.loc[keep]
        new_object._traces = {hole: self._traces[hole] for hole in keep}
        new_object.intervals = {name: table.subset_holes(keep)
                                for name, table in self.intervals.items()}
        new_object._n_data = len(keep)
        new_object._update_bounding_box()
        return new_object

    def subset_region(self, min_val, max_val):
        """
        The holes whose collar falls within a bounding box.

        The box is applied to the collars, not to the individual intervals, so
        a hole is kept or dropped whole: a deviated hole that wanders out of
        the box still comes through entire. Both bounds are inclusive.

        Parameters
        ----------
        min_val, max_val : array
            Opposite corners of the box, as [x, y] or [x, y, z]. Two values
            select in plan view, which is the usual way to carve out an area.
            The `min` and `max` of a `BoundingBox` can be passed directly.

        Returns
        -------
        drillholes : DrillholeData
        """
        min_val = _np.asarray(min_val, dtype=float).ravel()
        max_val = _np.asarray(max_val, dtype=float).ravel()
        if len(min_val) != len(max_val) or len(min_val) not in (2, 3):
            raise ValueError(
                "min_val and max_val must be the same length, either 2 (a box "
                "in plan view) or 3")

        position = self.collar[["X", "Y", "Z"]].values[:, :len(min_val)]
        inside = _np.all((position >= min_val) & (position <= max_val), axis=1)
        if not inside.any():
            raise _data.NoDataError("no collar falls within the given box")
        return self.subset_holes(self.collar.index[inside])

    def filter_intervals(self, table, column, values, whole_holes=False):
        """
        The intervals whose column holds one of the given values.

        Parameters
        ----------
        table : str
            The interval table to filter.
        column : str
            The column to look at.
        values : object or list
            The values to keep.
        whole_holes : bool
            Whether to keep every hole containing a matching interval, with all
            of its data, rather than the matching intervals alone. Cutting the
            intervals themselves leaves the tables on different supports, so
            the result has to be composited again before `as_point_data()`;
            with `whole_holes` nothing is cut but the holes.

        Returns
        -------
        drillholes : DrillholeData
        """
        source = self.intervals[table]
        if column not in source.data.columns:
            raise ValueError(
                f"column {column} is not in table {table}; found "
                f"{source.value_columns}")

        values = _as_list(values)
        match = source.data[column].isin(values).values
        if not match.any():
            raise _data.NoDataError(
                f"no interval of {table} has {column} in {values}")

        if whole_holes:
            return self.subset_holes(
                _pd.unique(source.data[HOLE].values[match]))

        new_object = _copy.copy(self)
        new_object.intervals = dict(self.intervals)
        new_object.intervals[table] = IntervalTable._from_canonical(
            source.data.loc[match].reset_index(drop=True), source.roles,
            source.name, source.units)
        new_object._update_bounding_box()
        return new_object

    def category_legend(self, domain):
        """
        The distinct values of a categorical column, and how much each holds.

        See `IntervalTable.category_legend()`. The column is named as in
        `composite()`.
        """
        table, column = self._resolve_domain(domain)
        return table.category_legend(column)

    def group_categories(self, domain, groups, new_column=None, other=None):
        """
        Lumps the values of a categorical column into fewer categories.

        See `IntervalTable.group_categories()`. The column is named as in
        `composite()`.

        Returns
        -------
        drillholes : DrillholeData
            A new object, with the table holding the column replaced.
        """
        table, column = self._resolve_domain(domain)
        name = next(key for key, value in self.intervals.items()
                    if value is table)

        new_object = _copy.copy(self)
        new_object.intervals = dict(self.intervals)
        new_object.intervals[name] = table.group_categories(
            column, groups, new_column=new_column, other=other)
        return new_object

    def fill_unlogged(self, domain, label, ends=True):
        """
        Gives the ground a log does not account for a category of its own.

        Where only the intervals of interest are logged -- the mineralised
        ones, say -- everything else is left implicit, and a model has no way
        of knowing it was called anything. This makes the statement explicit,
        so the unlogged ground can be modelled as the waste it is, in the two
        ways it can be missing:

        1. Intervals that exist but carry no value, which take `label`.
        2. Depths no interval covers, which become new intervals carrying
           `label` and nothing else. With `ends` this reaches from the collar
           to the bottom of the hole, so a hole with no intervals at all comes
           out logged from end to end.

        The result covers each hole continuously, so `validate()` finds no
        gaps in it. The table changes support, though, so the object has to be
        composited again before `as_point_data()`.

        Parameters
        ----------
        domain : str or tuple
            The categorical column, as in `composite()`.
        label : str
            The category to give the unlogged ground. Required: it asserts
            something about the rock that nobody wrote down.
        ends : bool
            Whether to fill from the collar down to the first interval and
            from the last one to the bottom of the hole. The bottom is the
            LENGTH in the collar table, so holes with no recorded length keep
            whatever runs past their last interval.

        Returns
        -------
        drillholes : DrillholeData
            A new object, with the table holding the column replaced.
        """
        table, column = self._resolve_domain(domain)
        name = next(key for key, value in self.intervals.items()
                    if value is table)

        data = table.data
        filled = data.copy()
        filled["_unlogged"] = _pd.isna(filled[column])
        filled.loc[_pd.isna(filled[column]), column] = label

        hole = data[HOLE].values
        start = data[FROM].values
        end = data[TO].values
        added = []

        if len(data) > 1:
            with _np.errstate(invalid="ignore"):
                gap = (hole[1:] == hole[:-1]) & (start[1:] > end[:-1] + _TOL)
            above = _np.where(gap)[0]
            added.append(_pd.DataFrame({HOLE: hole[above], FROM: end[above],
                                        TO: start[above + 1]}))

        if ends:
            covered = data.groupby(HOLE).agg(top=(FROM, "min"),
                                             bottom=(TO, "max"))
            extent = self.collar[["LENGTH"]].join(covered)
            # a hole with nothing logged in it is covered from 0 to 0, and so
            # is filled in one piece by the trailing interval below
            top = extent["top"].fillna(0.0).values
            bottom = extent["bottom"].fillna(0.0).values
            toe = extent["LENGTH"].values
            names = extent.index.values

            with _np.errstate(invalid="ignore"):
                leading = top > _TOL
                trailing = _np.isfinite(toe) & (toe > bottom + _TOL)
            added.append(_pd.DataFrame({HOLE: names[leading], FROM: 0.0,
                                        TO: top[leading]}))
            added.append(_pd.DataFrame({HOLE: names[trailing],
                                        FROM: bottom[trailing],
                                        TO: toe[trailing]}))

            empty = int(covered.reindex(self.collar.index)["top"].isna().sum())
            if empty > 0:
                _warnings.warn(
                    f"{empty} hole(s) have no interval in table {name} at all, "
                    f"and were logged as {label!r} from end to end")
            unknown = int(_np.sum(~_np.isfinite(toe)))
            if unknown > 0:
                _warnings.warn(
                    f"{unknown} hole(s) have no recorded length, so nothing "
                    f"was added past their last interval")

        added = [frame for frame in added if len(frame) > 0]
        if len(added) > 0:
            added = _pd.concat(added, ignore_index=True)
            added[column] = label
            added["_unlogged"] = True
            filled = _pd.concat([filled, added], ignore_index=True)
        filled = filled.sort_values([HOLE, FROM]).reset_index(drop=True)
        # a composite's shares: the filled ground is all `label`
        held = _share_columns(filled, column)
        if held:
            unlogged = filled.pop("_unlogged").to_numpy(dtype=bool)
            own = _share_column(column, label)
            if own not in filled.columns:
                filled[own] = _np.where(
                    _pd.isna(filled[list(held.values())]).all(axis=1),
                    _np.nan, 0.0)
            for share in _share_columns(filled, column).values():
                filled.loc[unlogged, share] = 1.0 if share == own else 0.0
        else:
            filled = filled.drop(columns="_unlogged")

        new_object = _copy.copy(self)
        new_object.intervals = dict(self.intervals)
        new_object.intervals[name] = IntervalTable._from_canonical(
            filled, table.roles, table.name, table.units)
        new_object._update_bounding_box()
        return new_object

    # ----------------------------------------------------------------------- #
    # conversion
    # ----------------------------------------------------------------------- #
    def _common_support(self, tables):
        """Checks the tables share one support and returns it."""
        reference = tables[0]
        for table in tables[1:]:
            same = len(table) == len(reference)
            if same:
                same = _np.array_equal(table.data[HOLE].values,
                                       reference.data[HOLE].values) \
                       and _np.allclose(table.data[FROM].values,
                                        reference.data[FROM].values) \
                       and _np.allclose(table.data[TO].values,
                                        reference.data[TO].values)
            if not same:
                raise ValueError(
                    f"tables {reference.name} and {table.name} are on "
                    f"different supports; composite the object first, with "
                    f"composite() or composite_to()")
        return reference.data[[HOLE, FROM, TO]]

    def as_point_data(self, tables=None, position=0.5, compositional=None,
                      vector=None, drop_missing=True, contacts=False,
                      mass_fraction=None, piece=None, classes=None,
                      contact_length=0.0, classes_as="categories"):
        """
        Converts the interval data to points at the centre of each interval.

        Every requested table must be on the same support, which compositing
        produces; the tables are then merged row for row. Numeric columns
        become continuous variables and categorical ones become categorical
        variables, unless they are claimed by a compositional, mass-fraction
        or vector group.

        The hole each point came from, its depth down that hole and the
        length it stands for are carried as the metadata columns `HOLEID`,
        `DEPTH` and `LENGTH`, which the models never see: they are what a
        leave-one-hole-out split, a contact profile and a support-weighted
        statistic read. Columns with the ``recovery`` role ride beside them,
        for the same reason -- they describe the sample, not the ground.

        Parameters
        ----------
        tables : str or list
            Which interval tables to convert. All of them by default.
        position : float
            Where in each interval the point sits, from 0 (top) to 1 (bottom).
            The default puts it at the centre.
        compositional : dict
            Groups of columns to convert to compositional variables, as
            ``{name: {"columns": ["Pb", "Ag"], "rest": True}}`` where the
            table declares the units, or as ``{name: {"columns": {"Pb_pct":
            "%", "Ag_ppm": "ppm"}, "rest": True}}`` where it does not; a
            bare list of columns is the same without a rest. The units are
            what lets the parts be added up -- see `UNITS`, or give a number
            to divide by -- and each part is kept in its own unit, becoming
            a fraction only where the model reads it. A row missing any part
            is marked missing entirely; non-positive parts are replaced by
            half the smallest positive value of their column, since a
            log-ratio transform cannot take a zero; and with "rest" a
            further part is added holding whatever is left of the whole.
            Without it the parts are closed instead, which turns them into
            shares of what was measured.
        vector : dict
            Groups of columns to convert to vector variables, as
            ``{name: [columns]}``.
        drop_missing : bool
            Whether to drop points whose values are all missing, which happens
            where a composite falls in a gap.
        contacts : bool
            Whether to add the contacts. Every categorical column then
            becomes a rock type variable, an interval's point carrying its
            class on both sides, and a point is added at every depth where
            some class changes between touching intervals of a hole -- one
            point per depth, carrying every categorical column's class above
            and below it (the same on both sides where a column runs through
            unchanged, empty where it has no interval), no continuous value,
            a `LENGTH` of zero and the boundary as its `DEPTH`. A change to
            or from an unlogged stretch is no contact: an empty interval, or
            a gap, says nothing about where the class ends.
        mass_fraction : dict
            Groups of columns to convert to mass-fraction variables, in the
            same spellings as `compositional`. Each part is taken as its
            exact fraction of the whole sample: zeros are kept, a part not
            assayed is missing while the others keep their values, and
            with "rest" the further part is missing wherever any listed
            part is. Negative values are refused.
        piece : float or "auto", optional
            Whether each point carries its interval as a support, and how
            finely it is cut: the length of a piece, in data units, each
            piece read at its midpoint along the desurveyed hole. With
            ``"auto"`` an eighth of the median interval, at most 32
            pieces an interval; an interval no longer than a piece is one
            point at its centre. None, the default, leaves the points as
            points. A contact is always a point.
        classes : dict
            Categorical columns to convert to rock-type variables holding
            each class's share of each row, as ``{name: column}``
            (`add_rock_type_variable(shares=)`): one share per class, each
            row holding each class's share of its interval. Read at its logged intervals a
            column gives one class a row, and a contact row is added at
            every depth where it changes between touching logged intervals
            of a hole, holding half of each of its two classes and nothing
            else -- a change to or from an unlogged stretch is no contact.
            A composited table gives the shares compositing kept, and no
            contact rows: a change between composites is not where the
            class changed. Not with `contacts`. No nugget is offered for
            these variables: a log has placed every change of class, so
            nothing varies below its intervals unseen.
        contact_length : float
            The length of each contact row, in data units, taken half from
            each neighbouring interval and never more than half of either,
            so that nothing overlaps; the neighbours keep their class
            whole. Zero, the default, makes the contacts points, and a
            point and a short interval holding half of each class are the
            same statement. A length needs `piece`, without which every row
            is a point.
        classes_as : {"categories", "mass_fraction"}
            What `classes` writes: a rock-type variable holding the shares,
            which every categorical likelihood reads and predicts each
            category's proportion of a block into (the default since
            0.12.4), or a `MassFractionVariable` with one part per class,
            as before -- deprecated, and to be removed.

        Returns
        -------
        point : geoml.data.PointData
        """
        if classes_as not in ("categories", "mass_fraction"):
            raise ValueError("classes_as is 'categories' or "
                             "'mass_fraction', not %r" % (classes_as,))
        if classes and classes_as == "mass_fraction":
            _warnings.warn(
                "classes_as='mass_fraction' is deprecated: a log's classes "
                "are a rock-type variable holding their shares since 0.12.4, "
                "which every categorical likelihood reads and which carries "
                "each category's proportion of a block", FutureWarning,
                stacklevel=2)
        tables = self._select_tables(tables)
        support = self._common_support(tables)
        classes = dict(classes or {})
        if classes and contacts:
            raise ValueError(
                "classes= adds the contacts of its columns as rows of their "
                "own; it cannot be combined with contacts=True")
        contact_length = float(contact_length)
        if not contact_length >= 0:
            raise ValueError(f"contact_length must be zero or a positive "
                             f"length, not {contact_length}")
        if contact_length > 0 and piece is None:
            raise ValueError(
                "a contact_length needs piece=: without a support every row "
                "is a point")

        depth = support[FROM].values \
                + position * (support[TO].values - support[FROM].values)
        coordinates = self.coordinates_at(support[HOLE].values, depth)

        merged = _pd.concat(
            [support.reset_index(drop=True)]
            + [t.data[[c for c in t.data.columns if c not in (HOLE, FROM, TO)]]
               .reset_index(drop=True) for t in tables],
            axis=1)

        class_labels, class_values = {}, {}
        if classes:
            merged, class_labels, class_values = _class_fractions(
                merged, tables, classes, contact_length)
            depth = merged[FROM].values \
                + position * (merged[TO].values - merged[FROM].values)
            coordinates = self.coordinates_at(merged[HOLE].values, depth)

        # what each column is measured in, as the tables declare it
        column_units = {}
        for table in tables:
            column_units.update(table.units)

        groups = {name: _composition_group(name, group, column_units)
                  for name, group in (compositional or {}).items()}
        fractions = {name: _composition_group(name, group, column_units)
                     for name, group in (mass_fraction or {}).items()}

        claimed = set(classes.values())
        for columns, _, _ in list(groups.values()) + list(fractions.values()):
            claimed.update(columns)
        for columns in (vector or {}).values():
            claimed.update(columns)

        numeric, categorical = [], []
        for table in tables:
            numeric.extend(c for c in table.columns_with_role("grade")
                           + table.columns_with_role("density")
                           if c not in claimed)
            categorical.extend(c for c in table.columns_with_role("categorical")
                               if c not in claimed)

        keep = _np.all(_np.isfinite(coordinates), axis=1)
        if drop_missing and len(numeric) > 0:
            values = merged[numeric].values.astype(float)
            # a row holding a class is data, grades or none
            held = _np.zeros(len(merged), dtype=bool)
            for fraction in class_values.values():
                held |= _np.any(_np.isfinite(fraction), axis=1)
            keep = keep & (~_np.all(_np.isnan(values), axis=1) | held)
        # the class below each point, which only a contact tells apart from
        # the class above it
        below = {}
        if contacts:
            boundary = _contact_rows(merged, categorical)
            coordinates, merged, below = _with_contacts(
                self, coordinates[keep], merged.loc[keep], merged, boundary,
                categorical)
        else:
            coordinates, merged = coordinates[keep], merged.loc[keep] \
                .reset_index(drop=True)
            class_values = {name: values[keep]
                            for name, values in class_values.items()}

        frame = _pd.concat(
            [_pd.DataFrame(coordinates, columns=["X", "Y", "Z"]), merged],
            axis=1)
        point = _data.PointData(frame, ["X", "Y", "Z"])

        # where the sample came from, which the models never see: the hole is
        # what a leave-one-hole-out split needs, and the length is the support
        # the value stands for. The recovery is of the same kind -- it
        # describes the sample rather than the ground, so it rides beside
        # them instead of becoming a variable
        point.add_metadata(HOLE, merged[HOLE].values)
        point.add_metadata(DEPTH, merged[FROM].values + position
                           * (merged[TO].values - merged[FROM].values))
        point.add_metadata(LENGTH, merged[TO].values - merged[FROM].values)
        if piece is not None:
            point.set_support(*self._interval_support(
                merged[HOLE].values, merged[FROM].values, merged[TO].values,
                coordinates, piece))
        for table in tables:
            for column in table.columns_with_role("recovery"):
                point.add_metadata(column,
                                   frame[column].values.astype(float))

        def censoring(columns):
            # the codes the tables hold beside these columns, one column
            # each, missing where a column holds none
            out = _np.full((len(frame), len(columns)), _np.nan)
            for i, column in enumerate(columns):
                companion = _censoring_column(column)
                if companion in frame.columns:
                    out[:, i] = frame[companion].to_numpy(dtype=float)
            return out if _np.nan_to_num(out).any() else None

        for column in numeric:
            codes = censoring([column])
            point.add_continuous_variable(
                column, frame[column].values.astype(float),
                unit=column_units.get(column),
                censoring=None if codes is None else codes[:, 0])
        for column in categorical:
            labels = _pd.unique(frame[column].dropna())
            if contacts:
                point.add_rock_type_variable(
                    column, labels=labels,
                    measurements_a=frame[column].values,
                    measurements_b=below[column])
            else:
                point.add_categorical_variable(
                    column, labels, measurements=frame[column].values)
        for name, columns in (vector or {}).items():
            columns = list(columns)
            point.add_vector_variable(
                name, columns, frame[columns].values.astype(float),
                units={c: column_units[c] for c in columns
                       if c in column_units},
                censoring=censoring(columns))
        for name, (columns, units, rest) in groups.items():
            point.add_compositional_variable(
                name, columns, frame[columns].values.astype(float),
                units=units, rest=rest, censoring=censoring(columns))
        for name, (columns, units, rest) in fractions.items():
            point.add_mass_fraction_variable(
                name, columns, frame[columns].values.astype(float),
                units=units, rest=rest, censoring=censoring(columns))
        for name, labels in class_labels.items():
            if classes_as == "mass_fraction":
                point.add_mass_fraction_variable(name, labels,
                                                 class_values[name])
            else:
                point.add_rock_type_variable(name, labels,
                                             shares=class_values[name])

        return point

    def _select_tables(self, tables):
        if tables is None:
            tables = list(self.intervals.keys())
        if isinstance(tables, str):
            tables = [tables]
        if len(tables) == 0:
            raise _data.NoDataError("no interval tables to convert")
        return [self.intervals[t] if isinstance(t, str) else t
                for t in tables]

    def get_contacts(self, domain: "str | tuple[str, str]"
                     ) -> "_data.PointData":
        """
        The points where the category changes, as a rock type variable.

        Each contact carries the category above it and the category below it,
        which is what an implicit model needs to place a boundary. The hole it
        came from and its depth down it are carried as the metadata columns
        `HOLEID` and `DEPTH`; a contact has no length, so none is recorded.

        An interval logged without a category, like a gap between
        intervals, makes no contact: an unlogged stretch says nothing about
        where a class ends, which is also what `as_point_data(contacts=True)`
        and `contact_graph` read.

        Parameters
        ----------
        domain : str or tuple
            The categorical column, as in `composite()`.

        Returns
        -------
        point : geoml.data.PointData
        """
        table, column = self._resolve_domain(domain)
        runs = _merge_runs(table.data, column)

        hole = runs[HOLE].values
        value = runs[column].values
        logged = ~_pd.isna(value)
        touching = (hole[1:] == hole[:-1]) \
                   & (_np.abs(runs[FROM].values[1:]
                              - runs[TO].values[:-1]) <= _TOL) \
                   & (value[1:] != value[:-1]) \
                   & logged[1:] & logged[:-1]
        above = _np.where(touching)[0]
        if len(above) == 0:
            raise _data.NoDataError(f"no contacts found in {column}")
        below = above + 1

        coordinates = self.coordinates_at(hole[above], runs[TO].values[above])
        frame = _pd.DataFrame(coordinates, columns=["X", "Y", "Z"])
        frame[HOLE] = hole[above]

        keep = _np.all(_np.isfinite(coordinates), axis=1)
        frame = frame.loc[keep].reset_index(drop=True)

        point = _data.PointData(frame, ["X", "Y", "Z"])
        point.add_metadata(HOLE, frame[HOLE].values)
        point.add_metadata(DEPTH, runs[TO].values[above][keep])
        point.add_rock_type_variable(
            column, labels=_pd.unique(value[~_pd.isna(value)]),
            measurements_a=value[above][keep],
            measurements_b=value[below][keep])
        return point

    def contact_graph(self, domain: "str | tuple[str, str]",
                      min_count: int = 1) -> "_contacts.ContactGraph":
        """
        Which categories touch down the holes, as a contact graph.

        Counts the category above and below every contact `get_contacts`
        finds, in either order, and allows the pairs seen at least
        `min_count` times. The counts stay with the graph for review, and
        each category's proportion is its share of the logged length.

        Parameters
        ----------
        domain : str or tuple
            The categorical column, as in `composite()`.
        min_count : int
            How often a pair must be seen to be allowed.

        Returns
        -------
        graph : geoml.data.ContactGraph

        See Also
        --------
        geoml.data.ContactGraph.category_map : the category map a model
            reads through.
        """
        table, column = self._resolve_domain(domain)
        runs = _merge_runs(table.data, column)
        value = _np.asarray(runs[column])
        logged = ~_pd.isna(value)
        labels = [str(x) for x in _pd.unique(value[logged])]

        hole = _np.asarray(runs[HOLE])
        start = _np.asarray(runs[FROM], dtype=float)
        end = _np.asarray(runs[TO], dtype=float)
        touching = (hole[1:] == hole[:-1]) \
            & (_np.abs(start[1:] - end[:-1]) <= _TOL) \
            & (value[1:] != value[:-1])
        above = _np.where(touching)[0]

        length = (end - start)[logged]
        text = value[logged].astype(str)
        proportions = _np.array([length[text == label].sum()
                                 for label in labels])
        proportions = proportions / max(proportions.sum(), 1e-300)
        return _contacts.ContactGraph.from_contacts(
            labels, value[above], value[above + 1], min_count=min_count,
            proportions=proportions)

    def as_classification_input(self, domain: "str | tuple[str, str]",
                                length: float = 5.0,
                                label_order: "Sequence[str] | None" = None
                                ) -> "_data.PointData":
        """
        Converts a categorical column to point data for a classification model.

        Unlike the compositing done for grades, this treats the category as
        known at a point rather than over an interval: points are dropped along
        each run of constant category, and the contacts between runs are added
        as points carrying both neighbouring categories. A boundary therefore
        enters the model with zero effective support, which is what lets an
        implicit model honour it exactly.

        The hole and the length are carried as the metadata columns `HOLEID`
        and `LENGTH`, the latter being zero at the contacts.

        Parameters
        ----------
        domain : str or tuple
            The categorical column, as in `composite()`.
        length : float
            Spacing of the points dropped along each run.
        label_order : list
            The order of the categories, for an ordered rock type. The order
            found in the data by default.

        Returns
        -------
        point : geoml.data.PointData
        """
        table, column = self._resolve_domain(domain)
        runs = _merge_runs(table.data, column)

        interior = _fixed_runs(runs[[HOLE, FROM, TO]], length)
        depth = 0.5 * (interior[FROM].values + interior[TO].values)

        coordinates = self.coordinates_at(interior[HOLE].values, depth)
        value = runs[column].values[interior["_zone"].values]

        keep = _np.all(_np.isfinite(coordinates), axis=1) & ~_pd.isna(value)
        frame = _pd.DataFrame(coordinates[keep], columns=["X", "Y", "Z"])
        frame[column + "_a"] = value[keep]
        frame[column + "_b"] = value[keep]
        frame[HOLE] = interior[HOLE].values[keep]
        frame[LENGTH] = interior[TO].values[keep] - interior[FROM].values[keep]

        try:
            contacts = self.get_contacts(domain)
        except _data.NoDataError:
            # no class meets another anywhere: the intervals stand alone
            contacts = None
        if contacts is not None:
            contact_frame = _pd.DataFrame(_np.asarray(contacts.coordinates),
                                          columns=["X", "Y", "Z"])
            # `get_contacts` builds a rock-type variable, which is the one
            # kind holding the pair of classes a contact lies between
            contact_variable = _cast("_data.RockTypeVariable",
                                     contacts.variables[column])
            contact_frame[column + "_a"] = \
                contact_variable.measurements_a.to_numpy()
            contact_frame[column + "_b"] = \
                contact_variable.measurements_b.to_numpy()
            contact_frame[HOLE] = contacts.get_metadata(HOLE)
            # a contact is a point, not an interval — the zero support is
            # the whole reason it is added
            contact_frame[LENGTH] = 0.0
            frame = _pd.concat([frame, contact_frame], ignore_index=True)

        labels = label_order if label_order is not None \
            else _pd.unique(runs[column].dropna())
        point = _data.PointData(frame, ["X", "Y", "Z"])
        point.add_metadata(HOLE, frame[HOLE].values)
        point.add_metadata(LENGTH, frame[LENGTH].values)
        point.add_rock_type_variable(
            column, labels=labels,
            measurements_a=frame[column + "_a"].values,
            measurements_b=frame[column + "_b"].values,
            ordered=label_order is not None)
        return point

    # ----------------------------------------------------------------------- #
    # visualization
    # ----------------------------------------------------------------------- #
    def as_pyvista(self, table=None):
        """
        The interval data as a pyvista object, one line per interval.

        Parameters
        ----------
        table : str
            Which interval table to export. The first one by default.
        """
        table = self._select_tables(table)[0]
        data = table.data

        start = self.coordinates_at(data[HOLE].values, data[FROM].values)
        end = self.coordinates_at(data[HOLE].values, data[TO].values)

        keep = _np.all(_np.isfinite(start), axis=1) \
               & _np.all(_np.isfinite(end), axis=1)
        start, end, data = start[keep], end[keep], data.loc[keep]

        n = start.shape[0]
        points = _np.empty([2 * n, 3])
        points[0::2] = start
        points[1::2] = end
        lines = _np.column_stack([_np.full(n, 2), _np.arange(0, 2 * n, 2),
                                  _np.arange(1, 2 * n, 2)])

        drillholes = _pv.PolyData(points, lines=lines)
        drillholes.cell_data[HOLE] = data[HOLE].values.astype(str)
        for column in table.value_columns:
            values = data[column]
            if values.isna().all():
                continue
            if values.dtype == "object":
                values = values.astype(str).str.normalize("NFKD") \
                    .str.encode("ascii", errors="ignore").str.decode("utf-8")
            drillholes.cell_data[column] = values.values
        return drillholes

    def draw_categorical(self, domain, colors, **kwargs):
        """Draws the merged runs of a categorical column with plotly."""
        table, column = self._resolve_domain(domain)
        runs = _merge_runs(table.data, column)

        start = self.coordinates_at(runs[HOLE].values, runs[FROM].values)
        end = self.coordinates_at(runs[HOLE].values, runs[TO].values)

        n = runs.shape[0]
        points = _np.empty([2 * n, 3])
        points[0::2] = start
        points[1::2] = end
        values = _np.repeat(runs[column].values, 2)

        return _py.segments_3d(points, values, colors, **kwargs)


def _composition_group(name, group, column_units):
    """`(columns, units, rest)` from one entry of the `compositional` map.

    Three spellings, all reaching the same place. A bare list of columns
    takes each one's unit from the table that declares it; a dict with
    ``"columns"`` as a list does the same and may ask for a ``"rest"``; and
    a dict with ``"columns"`` as a mapping names the units outright, which
    is what to reach for when the table says nothing.
    """
    rest = False
    if isinstance(group, dict):
        columns = group.get("columns")
        rest = bool(group.get("rest", False))
        if columns is None:
            raise ValueError(
                f"the composition {name!r} names no columns; give them as "
                f"{{'columns': ['Pb', 'Ag'], 'rest': True}}, or as a mapping "
                f"from column to unit where the table declares none")
    else:
        columns = group

    if isinstance(columns, dict):
        units = dict(columns)
        columns = list(columns.keys())
    else:
        columns = list(columns)
        units = {c: column_units[c] for c in columns if c in column_units}

    undeclared = [c for c in columns if units.get(c) is None]
    if undeclared:
        _warnings.warn(
            f"the parts {undeclared} of the composition {name!r} declare no "
            f"unit and are read as fractions; parts in different units "
            f"cannot be added up, so declare them on the table "
            f"(`set_unit`) or in the group")
    return columns, units, rest

