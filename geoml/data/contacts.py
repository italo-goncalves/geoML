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

"""
Contact graphs, and the category maps built from them.

A contact graph says which categories may touch. A category map is the rule
`likelihood.CategoryMapIndicator` reads latent values through: nested
category branches, each dividing a set of categories into groups by latents
of its own. A map built from a contact graph realises exactly the graph's
contacts, so a model reading through it cannot put two categories in
contact that the graph keeps apart. Design record: `docs/category-maps.md`.

A category map is a plain nested structure, so that a saved model replays
it as written:

.. code-block:: python

    {"kind": "threshold", "groups": ["A", "B", {...}]}
    {"kind": "simplex", "latents": 2, "groups": ["A", "B", "C", "A"],
     "contacts": [[0, 1], [1, 2], [2, 3]]}

A threshold branch has one latent, cut into intervals in the order of its
groups, so each group touches the next. The builder writes threshold
branches only (a box rule: research note "GP binning", section "Box
rules"); a simplex branch, written by hand, has `latents`
latents and its groups touch where `contacts` says (indices into `groups`,
a chordal and connected graph). A group is a category's label or a further
branch; a label may appear more than once (a repeated category).
"""

__all__ = ["ContactGraph", "map_labels", "map_contacts", "map_latents",
           "describe_map", "check_map", "map_branches", "priority_map"]

import copy as _copy
import heapq as _heapq
import itertools as _it
import warnings as _warnings

import numpy as _np
import pandas as _pd

# above this, enumerating the modules (subsets of the categories) and the
# partitions into them stops being instant
_MAX_CATEGORIES = 16


class ContactGraph:
    """
    Which categories may touch.

    One edge per pair of categories allowed to meet, undirected: it records
    whether two categories may touch, not which lies above or how often.
    Built by hand, from the contacts down drillholes
    (`DrillholeData.contact_graph`) or from point data
    (`ContactGraph.from_points`); the counts it was read from stay with it,
    so that a rare contact can be reviewed before a model is told it.

    Parameters
    ----------
    labels : sequence of str
        The categories, in the order of the variable's labels.
    contacts : sequence of pairs
        The pairs allowed to touch, as labels.
    counts : array, optional
        Symmetric `(K, K)` contact counts the contacts were read from.
    proportions : array, optional
        Each category's share of the ground, which decides which category
        the builder repeats where rules repeating as many tie.

    Raises
    ------
    ValueError
        If a contact joins a category to itself, names an unknown
        category, or the graph is not connected.

    See Also
    --------
    geoml.likelihood.CategoryMapIndicator : the likelihood that reads a
        category map.

    Examples
    --------
    .. code-block:: python

        graph = ContactGraph(["A", "B", "C", "D"],
                             [("A", "B"), ("B", "C"), ("B", "D"),
                              ("C", "D")])
        spec = graph.category_map()
    """

    def __init__(self, labels, contacts, counts=None, proportions=None):
        self.labels = [str(label) for label in labels]
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("the labels repeat a category")
        k = len(self.labels)
        index = {label: i for i, label in enumerate(self.labels)}
        self.adjacency = _np.zeros((k, k), dtype=bool)
        for a, b in contacts:
            a, b = str(a), str(b)
            for label in (a, b):
                if label not in index:
                    raise ValueError(f"contact names an unknown category "
                                     f"{label!r}; known: {self.labels}")
            if a == b:
                raise ValueError(f"a contact joins {a!r} to itself: a "
                                 f"contact joins two different categories")
            self.adjacency[index[a], index[b]] = True
            self.adjacency[index[b], index[a]] = True
        self.counts = None if counts is None else _np.asarray(counts)
        self.proportions = None if proportions is None \
            else _np.asarray(proportions, dtype=float)
        if not _connected(self.adjacency, range(k)):
            raise ValueError(
                "the contact graph is not connected: some categories never "
                "meet the others. Add the missing contacts or model the "
                "groups separately")

    # ------------------------------------------------------------------
    # construction from data
    # ------------------------------------------------------------------
    @classmethod
    def from_contacts(cls, labels, above, below, min_count=1,
                      proportions=None):
        """
        A contact graph from the category either side of each contact.

        A pair becomes a contact when it is seen at least `min_count` times,
        in either order. Contacts with a side outside `labels` (an unlogged
        stretch) are ignored.

        Parameters
        ----------
        labels : sequence of str
            The categories, in the order of the variable's labels.
        above, below : array
            The category either side of each contact.
        min_count : int
            How often a pair must be seen to be allowed.
        proportions : array, optional
            Each category's share of the ground.

        Returns
        -------
        graph : ContactGraph
        """
        labels = [str(label) for label in labels]
        counts = _count_pairs(labels, above, below)
        return cls._from_counts(labels, counts, min_count, proportions)

    @classmethod
    def _from_counts(cls, labels, counts, min_count, proportions):
        k = len(labels)
        contacts = [(labels[i], labels[j])
                    for i, j in _it.combinations(range(k), 2)
                    if counts[i, j] >= min_count]
        return cls(labels, contacts, counts=counts, proportions=proportions)

    @classmethod
    def from_points(cls, data, variable: str, hole: "str | None" = None,
                    k: "int | None" = None,
                    max_distance: "float | None" = None,
                    min_count: int = 1) -> "ContactGraph":
        """
        A contact graph measured between neighbouring points.

        Two neighbouring locations in different categories make a contact.
        A row whose two measurements differ (a contact point a drillhole
        conversion adds) is a contact already and counts directly. A
        location with no category takes part in the search, so that two
        categories either side of an unlogged stretch never meet across it,
        but makes no contact. Two neighbours with a third location between
        them (closer to both than they are to each other) are not paired.

        A mass-fraction variable, whose parts are the categories, is read
        the same way: inside a row every two categories above zero meet,
        counting directly, and between neighbours a row stands for its
        largest category. A row with no single largest -- a contact
        holding half of each of its two categories -- takes part in the
        search and makes no contact with its neighbours, as an unlogged
        location does. The proportions are the fractions themselves,
        weighted by the `LENGTH` metadata where the data hold it.

        Parameters
        ----------
        data : PointData
            The locations, holding a rock type or mass-fraction variable.
        variable : str
            The variable.
        hole : str, optional
            A metadata column naming each location's hole. Neighbours are
            then looked for inside a hole only: consecutive locations in
            order of the `DEPTH` metadata where the data hold it, else each
            location's `k` nearest in its hole (2 by default).
        k : int, optional
            Neighbours per location (6 without `hole`, 2 with it).
        max_distance : float, optional
            The farthest a neighbour may be. Required without `hole`:
            between holes, nearest neighbours pair categories that the
            ground keeps apart.
        min_count : int
            How often a pair must be seen to be allowed.

        Returns
        -------
        graph : ContactGraph
            With the counts, and the proportions of the locations in one
            category (declustered where the data hold a `declustering`
            column).

        Raises
        ------
        ValueError
            If `hole` is not given and neither is `max_distance`.
        """
        from scipy.spatial import KDTree as _KDTree

        if hole is None and max_distance is None:
            raise ValueError(
                "max_distance is required without a hole column: between "
                "holes, nearest neighbours pair categories the ground keeps "
                "apart")
        from geoml.data.variables import MassFractionVariable as _Fractions

        var = data.variables[variable]
        labels = [str(label) for label in var.labels]
        n_cat = len(labels)
        weights = data.get_metadata("declustering") \
            if "declustering" in data.metadata \
            else _np.ones(data.n_data)
        counts = _np.zeros((n_cat, n_cat), dtype=int)
        # a rock type of shares (a log read by `as_point_data(classes=...)`
        # since 0.12.4) is read as the mass fraction it replaced
        if isinstance(var, _Fractions) or getattr(var, "fractional", False):
            single, mass = _fraction_rows(var, counts)
            if "LENGTH" in data.metadata:
                weights = weights * _np.asarray(data.get_metadata("LENGTH"),
                                                dtype=float)
        else:
            index = {label: i for i, label in enumerate(labels)}
            a = _np.array([index.get(str(x), -1)
                           for x in var.measurements_a.to_numpy()])
            b = _np.array([index.get(str(x), -1)
                           for x in var.measurements_b.to_numpy()])
            boundary = (a != b) & (a >= 0) & (b >= 0)
            _np.add.at(counts, (a[boundary], b[boundary]), 1)
            # a location in one category, or in none (-1)
            single = _np.where(a == b, a, -2)
            mass = _np.zeros((len(single), n_cat))
            logged = single >= 0
            mass[_np.flatnonzero(logged), single[logged]] = 1.0
        coordinates = _np.asarray(data.coordinates, dtype=float)

        pairs = []
        if hole is not None:
            holes = _np.asarray(data.get_metadata(hole))
            depth = data.get_metadata("DEPTH") \
                if "DEPTH" in data.metadata else None
            n_near = 2 if k is None else k
            for name in _pd.unique(holes):
                rows = _np.where(holes == name)[0]
                if len(rows) < 2:
                    continue
                if depth is not None:
                    order = rows[_np.argsort(depth[rows], kind="stable")]
                    found = _np.stack([order[:-1], order[1:]], axis=1)
                    if max_distance is not None:
                        gap = _np.linalg.norm(
                            coordinates[found[:, 0]]
                            - coordinates[found[:, 1]], axis=1)
                        found = found[gap <= max_distance]
                    pairs.append(found)
                else:
                    pairs.append(rows[_neighbour_pairs(
                        _KDTree, coordinates[rows], n_near, max_distance)])
        else:
            n_near = 6 if k is None else k
            pairs.append(_neighbour_pairs(
                _KDTree, coordinates, n_near, max_distance))
        pairs = _np.concatenate(pairs, axis=0) if pairs \
            else _np.zeros((0, 2), dtype=int)
        if len(pairs) > 0:
            pairs = _np.unique(_np.sort(pairs, axis=1), axis=0)
            first, second = single[pairs[:, 0]], single[pairs[:, 1]]
            keep = (first >= 0) & (second >= 0) & (first != second)
            _np.add.at(counts, (first[keep], second[keep]), 1)
        counts = counts + counts.T

        proportions = (_np.asarray(weights, dtype=float)[:, None]
                       * mass).sum(axis=0)
        proportions = proportions / max(proportions.sum(), 1e-300)
        return cls._from_counts(labels, counts, min_count, proportions)

    # ------------------------------------------------------------------
    # queries
    # ------------------------------------------------------------------
    @property
    def n_categories(self) -> int:
        return len(self.labels)

    @property
    def contacts(self) -> "list[tuple[str, str]]":
        """The allowed pairs, as labels, in the labels' order."""
        k = self.n_categories
        return [(self.labels[i], self.labels[j])
                for i, j in _it.combinations(range(k), 2)
                if self.adjacency[i, j]]

    def is_chordal(self) -> bool:
        """Whether every cycle of four or more categories has a chord."""
        return _chordal(self.adjacency, range(self.n_categories))

    def maximal_cliques(self) -> "list[tuple[str, ...]]":
        """The largest sets of categories that all touch each other."""
        cliques = _maximal_cliques(self.adjacency,
                                   list(range(self.n_categories)))
        return [tuple(self.labels[i] for i in c) for c in cliques]

    def category_map(self, proportions=None, order=None) -> dict:
        """
        A category map whose contacts are exactly this graph's.

        The map is a box rule: threshold branches only, nested, each
        dividing its categories into groups that are modules of the graph
        (any category outside a group touches all of it or none) and that
        are each connected. Where the groups can be put in a line, one
        branch takes them in order (the most groups first). Where they
        cannot, a group may appear more than once: the rule with the fewest
        repeated categories is taken, and among those the one with the
        fewest latents, within three latents to a branch, with a warning
        naming the repeated categories. A branch of more than eight groups,
        or one the search cannot settle in a fixed number of steps (about
        five seconds), is a walk along every contact, on one latent.

        Two categories touch in the map exactly where the graph lets them,
        and only along a face, never at a corner alone; the probabilities
        are exact and need no training of the map.

        Parameters
        ----------
        proportions : array, optional
            Each category's share, deciding between rules that repeat as
            many categories: the least abundant is repeated; the graph's
            own where omitted, equal shares where it has none.
        order : list of str, optional
            The categories from oldest to youngest. Among rules with as
            many repeats and latents, the builder takes the one it finds
            whose nesting follows it best: the most pairs in which the
            younger category's shallowest interval sits no deeper in the map
            than the older's, then the most in which it sits shallower. The
            search weighs the order as it goes and keeps the rule it finds
            without it as a candidate, so the map never follows the order
            less than the map built without one. A younger category placed
            nearer the root holds its ground whatever the older ones below
            it do, as an intrusion overrides its host; on a graph where
            every category touches every other the map is
            `priority_map(order)`.

        Returns
        -------
        spec : dict
            The category map, as `likelihood.CategoryMapIndicator` takes it.

        Raises
        ------
        ValueError
            If the graph has more categories than the builder enumerates,
            or `order` is not every category once.
        """
        k = self.n_categories
        if k > _MAX_CATEGORIES:
            raise ValueError(
                f"{k} categories: the builder enumerates subsets of the "
                f"categories and stops at {_MAX_CATEGORIES}; write the "
                f"category map by hand")
        if proportions is None:
            proportions = self.proportions
        if proportions is None:
            proportions = _np.ones(k) / k
        proportions = _np.asarray(proportions, dtype=float)
        if k == 1:
            return {"kind": "threshold", "groups": [self.labels[0]]}
        if order is not None:
            if sorted(map(str, order)) != sorted(self.labels):
                raise ValueError(
                    f"order names each category once, oldest first: "
                    f"{list(order)} against {self.labels}")
            rank = {self.labels.index(str(label)): i
                    for i, label in enumerate(order)}
        else:
            rank = None
        spec = _build(self.adjacency, tuple(range(k)), self.labels,
                      proportions, rank=rank)
        if isinstance(spec, str):
            raise ValueError("a category map needs two categories or more")
        return spec

    def compare(self, other: "ContactGraph") -> _pd.DataFrame:
        """
        The contacts another graph shows, each marked allowed or forbidden.

        Typically `other` is read off a model's realization (`from_points`
        on a grid, with `max_distance` the grid step) and `self` is what the
        geology allows.

        Parameters
        ----------
        other : ContactGraph
            Over the same categories (in any order), with counts.

        Returns
        -------
        table : pandas.DataFrame
            One row per pair either graph has: `allowed` (in this graph),
            `count` (the other's count, or 1 per contact where it has no
            counts) and `share` (of the other's contacts).
        """
        missing = set(other.labels) ^ set(self.labels)
        if missing:
            raise ValueError(f"the graphs differ in categories: "
                             f"{sorted(missing)}")
        mine = set(map(frozenset, self.contacts))
        if other.counts is not None:
            theirs = {frozenset((other.labels[i], other.labels[j])):
                      int(other.counts[i, j])
                      for i, j in _it.combinations(range(other.n_categories),
                                                   2)
                      if other.counts[i, j] > 0}
        else:
            theirs = {frozenset(pair): 1 for pair in other.contacts}
        rows = []
        total = max(sum(theirs.values()), 1)
        for pair in sorted(mine | set(theirs),
                           key=lambda p: sorted(self.labels.index(x)
                                                for x in p)):
            first, second = sorted(pair, key=self.labels.index)
            count = theirs.get(pair, 0)
            rows.append({"first": first, "second": second,
                         "allowed": pair in mine, "count": count,
                         "share": count / total})
        return _pd.DataFrame(rows)

    def forbidden_share(self, other: "ContactGraph") -> float:
        """The share of another graph's contacts this graph forbids."""
        table = self.compare(other)
        return float(table.loc[~table["allowed"], "share"].sum())

    def plot(self, backend: str = "matplotlib", min_count: int = 1,
             palette=None, **size):
        """
        Draws the graph: nodes sized by proportion, contacts as wide as
        their count.

        Parameters
        ----------
        backend
            `"matplotlib"` for a figure to print, `"plotly"` for one to look
            at on a screen.
        min_count
            Counted pairs seen fewer times are drawn dashed in grey, as are
            counted pairs the graph does not allow.
        palette
            One colour per category, a list in the labels' order or a
            mapping from label to colour.
        **size
            `figsize` for matplotlib, `height` and `width` for plotly.

        Returns
        -------
        matplotlib.figure.Figure or plotly.graph_objects.Figure
        """
        if backend == "matplotlib":
            import geoml.plots.explorer as _figures
        elif backend == "plotly":
            import geoml.plots.interactive as _figures
        else:
            raise ValueError("backend must be 'matplotlib' or 'plotly'; got "
                             f"{backend!r}")
        return _figures.contact_graph(self, min_count, palette, **size)

    def __repr__(self):
        lines = [f"ContactGraph: {self.n_categories} categories, "
                 f"{len(self.contacts)} contacts"]
        for first, second in self.contacts:
            count = ""
            if self.counts is not None:
                i, j = self.labels.index(first), self.labels.index(second)
                count = f" ({int(self.counts[i, j])})"
            lines.append(f"  {first} - {second}{count}")
        if self.counts is not None:
            rejected = [(self.labels[i], self.labels[j],
                         int(self.counts[i, j]))
                        for i, j in _it.combinations(
                            range(self.n_categories), 2)
                        if self.counts[i, j] > 0
                        and not self.adjacency[i, j]]
            for first, second, count in rejected:
                lines.append(f"  {first} - {second} ({count}, under "
                             f"min_count)")
        lines.append(f"  chordal: {self.is_chordal()}")
        return "\n".join(lines)


# ----------------------------------------------------------------------
# category maps
# ----------------------------------------------------------------------
def _fraction_rows(var, counts):
    """`(single, mass)` for a mass-fraction variable whose parts are
    categories, adding to `counts` every pair two categories above zero in
    one row make. `single` is each row's largest category, -1 where it has
    none or no single one; `mass` the fractions, zero where missing."""
    fractions, has_value = var.get_measurements()
    fractions = _np.where(has_value > 0, fractions, 0.0)
    present = fractions > 0
    n_cat = fractions.shape[1]
    for i, j in _it.combinations(range(n_cat), 2):
        counts[i, j] += int(_np.sum(present[:, i] & present[:, j]))
    order = _np.sort(fractions, axis=1)
    largest = order[:, -1]
    second = order[:, -2] if n_cat > 1 else _np.zeros(len(order))
    single = _np.argmax(fractions, axis=1)
    single = _np.where((largest > 0) & (largest - second > 1e-9),
                       single, -1)
    return single, fractions


def map_branches(spec):
    """The map's branches, depth first, each with its first latent column.

    Returns a list of `(branch, first_latent)`, the root first and every
    branch before the branches inside its groups.
    """
    out = []

    def walk(branch, start):
        out.append((branch, start))
        start += _branch_latents(branch)
        for group in branch["groups"]:
            if isinstance(group, dict):
                start = walk(group, start)
        return start

    walk(spec, 0)
    return out


def _branch_latents(branch):
    return 1 if branch["kind"] == "threshold" else int(branch["latents"])


def map_latents(spec) -> int:
    """How many latent columns a category map reads."""
    return sum(_branch_latents(branch) for branch, _ in map_branches(spec))


def map_labels(spec) -> "list[str]":
    """The categories a map holds, each once, in order of first appearance."""
    out = []
    for leaf in _leaves(spec):
        if leaf not in out:
            out.append(leaf)
    return out


def priority_map(labels) -> dict:
    """
    The category map of a priority rule: each category holds the ground
    where it is not overridden by a later one.

    A chain of threshold branches, the last category alone at the root,
    every branch below holding the earlier categories on one side of its
    latent and the next one on the other, the first two sharing the
    innermost branch. Every category touches every other, through
    ``len(labels) - 1`` latents.

    Parameters
    ----------
    labels : list of str
        The categories from lowest to highest priority -- oldest to
        youngest where a younger rock overrides an older one -- as
        `likelihood.HierarchicalGaussianIndicator` orders them.

    Returns
    -------
    spec : dict
        The category map, as `likelihood.CategoryMapIndicator` takes it.

    Raises
    ------
    ValueError
        If there are fewer than two categories, or one is named twice.

    See Also
    --------
    ContactGraph.category_map : the same chain, from a graph where every
        category touches every other and an `order`.

    Notes
    -----
    `HierarchicalGaussianIndicator` reads one latent per category and puts
    a category where its own is positive and every later one's negative,
    the first category taking the ground where every later one is
    negative. With its thresholds at zero the chain gives the same ground
    through one latent fewer, the first category's own draw being one that
    likelihood never reads.

    Examples
    --------
    .. code-block:: python

        >>> priority_map(["A", "B", "C"])
        {'kind': 'threshold', 'groups': [{'kind': 'threshold',
         'groups': ['A', 'B']}, 'C']}
    """
    labels = [str(label) for label in labels]
    if len(labels) < 2:
        raise ValueError(
            f"a priority map takes at least two categories, got {labels}")
    if len(set(labels)) != len(labels):
        raise ValueError(f"each category is named once, got {labels}")
    spec = {"kind": "threshold", "groups": labels[:2]}
    for label in labels[2:]:
        spec = {"kind": "threshold", "groups": [spec, label]}
    return spec


def _leaves(group):
    if isinstance(group, str):
        return [group]
    return [leaf for g in group["groups"] for leaf in _leaves(g)]


def _group_pairs(branch):
    """Pairs of group indices that touch inside one branch."""
    n = len(branch["groups"])
    if branch["kind"] == "threshold":
        return [(i, i + 1) for i in range(n - 1)]
    return [tuple(int(x) for x in pair) for pair in branch["contacts"]]


def map_contacts(spec) -> "set[frozenset]":
    """The pairs of categories a map can put in contact."""
    out = set()
    for branch, _ in map_branches(spec):
        for i, j in _group_pairs(branch):
            for a in _leaves(branch["groups"][i]):
                for b in _leaves(branch["groups"][j]):
                    if a != b:
                        out.add(frozenset((a, b)))
    return out


def check_map(spec, labels=None):
    """
    Raises if a category map is malformed, or holds other categories.

    Parameters
    ----------
    spec : dict
        The category map.
    labels : sequence of str, optional
        The variable's categories; every one must appear in the map, and
        nothing else.

    Raises
    ------
    ValueError
        Naming what is wrong.
    """
    if not isinstance(spec, dict):
        raise ValueError("a category map is a branch: a dict with 'kind' "
                         "and 'groups'")
    for branch, _ in map_branches(spec):
        kind = branch.get("kind")
        groups = branch.get("groups")
        if kind not in ("threshold", "simplex"):
            raise ValueError(f"a branch's kind is 'threshold' or 'simplex', "
                             f"not {kind!r}")
        if not isinstance(groups, list) or len(groups) < 2:
            raise ValueError("a branch needs a list of two groups or more")
        for group in groups:
            if not isinstance(group, (str, dict)):
                raise ValueError(f"a group is a category's label or a "
                                 f"branch, not {group!r}")
        if kind == "simplex":
            latents = branch.get("latents")
            if not isinstance(latents, int) or latents < 1:
                raise ValueError("a simplex branch needs 'latents', a "
                                 "positive integer")
            n = len(groups)
            adjacency = _np.zeros((n, n), dtype=bool)
            for pair in branch.get("contacts", []):
                i, j = (int(x) for x in pair)
                if not (0 <= i < n and 0 <= j < n) or i == j:
                    raise ValueError(f"a simplex branch's contact {pair} is "
                                     f"not a pair of its groups")
                adjacency[i, j] = adjacency[j, i] = True
            if not _connected(adjacency, range(n)):
                raise ValueError("a simplex branch's groups must join up "
                                 "through its contacts")
            if not _chordal(adjacency, range(n)):
                raise ValueError(
                    "a simplex branch's contacts have a hole (a ring of four "
                    "or more groups): repeat one of the groups in it")
    if labels is not None:
        labels = [str(label) for label in labels]
        held = map_labels(spec)
        missing = [label for label in labels if label not in held]
        extra = [label for label in held if label not in labels]
        if missing or extra:
            raise ValueError(
                f"the category map does not hold the variable's categories: "
                f"missing {missing}, unknown {extra}")


def describe_map(spec) -> str:
    """A category map on one line.

    A threshold branch is its groups in order, `A | B | C`; a simplex branch
    `{L: A, B, C; 0-1, 1-2}`, its latents, groups and contacts.
    """
    def text(group, nested):
        if isinstance(group, str):
            return group
        if group["kind"] == "threshold":
            inner = " | ".join(text(g, True) for g in group["groups"])
            return f"({inner})" if nested else inner
        groups = ", ".join(text(g, True) for g in group["groups"])
        pairs = ", ".join(f"{i}-{j}" for i, j in _group_pairs(group))
        return f"{{{group['latents']}: {groups}; {pairs}}}"

    return text(spec, False)


# ----------------------------------------------------------------------
# the builder
# ----------------------------------------------------------------------
def _build(adjacency, nodes, labels, proportions, memo=None, rank=None):
    """The branch for the categories `nodes` (a connected set): a category's
    label, or a box rule -- nested threshold branches whose groups are
    modules of the graph, a group repeated where no rule without one
    exists. `rank`, each category's place in the event order, breaks ties
    (`_order_score`); without it the enumeration's order does."""
    memo = {} if memo is None else memo
    key = tuple(nodes)
    if key in memo:
        return _copy.deepcopy(memo[key])
    if len(nodes) == 1:
        memo[key] = labels[nodes[0]]
        return memo[key]
    partitions = _module_partitions(adjacency, nodes)

    def quotient(parts):
        n = len(parts)
        q = _np.zeros((n, n), dtype=bool)
        for i, j in _it.combinations(range(n), 2):
            q[i, j] = q[j, i] = adjacency[_np.ix_(parts[i], parts[j])].any()
        return q

    lines = []
    for parts in partitions:
        q = quotient(parts)
        order = _path_order(q)
        if order is not None:
            lines.append([parts[i] for i in order])
    if lines:
        longest = max(len(line) for line in lines)
        lines = [line for line in lines if len(line) == longest]

        def branch(parts):
            return {"kind": "threshold",
                    "groups": [_build(adjacency, tuple(p), labels,
                                      proportions, memo, rank)
                               for p in parts]}

        spec = branch(lines[0])
        if rank is not None:
            # every line of as many groups whose rule repeats and reads as
            # many as the first, the youngest end last; the one the order
            # scores highest, the first on a tie
            first = (len(_leaves(spec)), map_latents(spec))
            best = None
            for line in lines:
                if max(rank[c] for c in line[0]) \
                        > max(rank[c] for c in line[-1]):
                    line = line[::-1]
                candidate = branch(line)
                if (len(_leaves(candidate)), map_latents(candidate)) \
                        != first:
                    continue
                score = _order_score(candidate, labels, rank)
                if best is None or score > best[0]:
                    best = (score, candidate)
            assert best is not None     # the first line is a candidate
            spec = best[1]
        memo[key] = spec
        return _copy.deepcopy(memo[key])

    # no line of modules: a box rule on the groups' graph, the partition
    # and rule with the fewest repeated categories, then the fewest
    # latents, then the one the event order scores highest (where one is
    # given), then the least abundant repeated; the enumeration's order
    # breaks the rest of the ties, so the map is deterministic
    best = None
    for parts in partitions:
        q = quotient(parts)
        if not _connected(q, range(len(parts))):
            continue
        built = [_build(adjacency, tuple(p), labels, proportions, memo,
                        rank)
                 for p in parts]
        weights = [float(proportions[list(p)].sum()) for p in parts]
        trees = [_box_rule(q, weights)]
        if rank is not None:
            # the search ranks a group by its categories' places in the
            # order, centred, so an old group sinks as a young one rises --
            # a linear stand-in for the order's pair counts, which do not
            # add up over subtrees. The rule found without it is scored
            # too, so an order never nests worse than the plain map does
            middle = (len(rank) - 1) / 2
            trees.append(_box_rule(q, weights, [
                sum(rank[c] - middle for c in p) for p in parts]))
        for tree in trees:
            spec = _threshold_tree(tree, built)
            held = _leaves(spec)
            repeated = [label for label in sorted(set(held), key=held.index)
                        if held.count(label) > 1]
            ordered = (0, 0) if rank is None \
                else tuple(-n for n in _order_score(spec, labels, rank))
            score = (len(held) - len(nodes), map_latents(spec), ordered,
                     sum(proportions[labels.index(label)]
                         * (held.count(label) - 1) for label in repeated))
            if best is None or score < best[0]:
                best = (score, spec, repeated)
    # the partition into single categories is always connected, its
    # quotient being the graph itself, so a rule was always found
    assert best is not None
    _, spec, repeated = best
    if repeated:
        _warnings.warn(
            f"the contacts between {', '.join(labels[c] for c in nodes)} "
            f"cannot all be met by a tree of threshold branches; repeating "
            f"{', '.join(repeated)} so that each copy meets part of them. "
            f"Write the category map by hand to repeat another category.",
            stacklevel=3)
    memo[key] = spec
    return _copy.deepcopy(spec)


def _order_score(spec, labels, rank):
    """How far a map's nesting follows an event order: over every pair of
    its categories, how many put the younger one's shallowest interval no
    deeper than the older's, and how many put it shallower. Depth counts
    the branches above an interval."""
    depth = {}

    def walk(branch, level):
        for group in branch["groups"]:
            if isinstance(group, str):
                depth[group] = min(depth.get(group, level), level)
            else:
                walk(group, level + 1)

    walk(spec, 1)
    no_deeper = shallower = 0
    for a, b in _it.combinations(depth, 2):
        young, old = (a, b) if rank[labels.index(a)] > rank[labels.index(b)] \
            else (b, a)
        no_deeper += depth[young] <= depth[old]
        shallower += depth[young] < depth[old]
    return no_deeper, shallower


def _threshold_tree(tree, built):
    """A box rule's tree -- children a group's index or a further node --
    as nested threshold branches holding copies of the groups' branches."""
    return {"kind": "threshold",
            "groups": [_copy.deepcopy(built[c]) if isinstance(c, int)
                       else _threshold_tree(c, built)
                       for c in tree["children"]]}


# a box rule's leaves are searched up to this many past one per group: the
# research note's cap, under which every connected graph of four and five
# found its fewest-repeat rule
_MAX_EXTRA_LEAVES = 4
# a branch's rule is searched within this many latents: the research note's
# budget. Proving that fewer repeats need more latents is what the search
# spends its time on -- 34 s of CPU on a seven-group graph with six latents
# allowed, 7 s within three; within two, three graphs of thirty kept a
# repeat a third latent removes
_MAX_BRANCH_LATENTS = 3
# above this many groups a branch is the covering walk, unsearched
_MAX_SEARCHED_GROUPS = 8
# the extensions one branch's search may try, over all its deepening, before
# it gives up for the covering walk: a count, not a clock, so the map is the
# same on every machine. About 5 s of CPU: on 42 random graphs of six to
# eight groups it changed two rules, a seven and an eight the unbounded
# search took 8 s and 15 s over (two repeats, against the walk's six), and
# bounded the rest, which had run to 194 s
_SEARCH_BUDGET = 30_000_000


class _OutOfBudget(Exception):
    pass


def _box_rule(q, weights, ranks=None):
    """A box rule realising the graph `q` exactly: a tree whose nodes cut a
    latent of their own into intervals, each holding a group's index or a
    further node, a group allowed in several intervals.

    The rule with the fewest leaves (repeats) within
    `_MAX_BRANCH_LATENTS` latents, and among those the fewest latents, then
    -- where `ranks` gives each group's place in an event order -- the one
    nesting the younger groups shallower, then the lightest repeats (by
    `weights`). Where no rule is found within `_MAX_EXTRA_LEAVES` repeats,
    within `_SEARCH_BUDGET` extensions tried, or there are more than
    `_MAX_SEARCHED_GROUPS` groups, a walk using every contact read as one
    latent's intervals, which always realises the graph.
    """
    n = len(q)
    if n > _MAX_SEARCHED_GROUPS:
        return {"children": _covering_walk(q)}
    budget = [_SEARCH_BUDGET]
    # the cap deepened one repeat at a time: the first that finds a rule
    # holds the fewest repeats, and a small cap is what keeps the search
    # quick (K5 took 30 s with four repeats allowed, against none here)
    for extra in range(_MAX_EXTRA_LEAVES + 1):
        for latents in range(1, max(1, min(n - 1,
                                           _MAX_BRANCH_LATENTS)) + 1):
            try:
                found = _box_search(q, weights, max_latents=latents,
                                    max_extra=extra, budget=budget,
                                    ranks=ranks)
            except _OutOfBudget:
                return {"children": _covering_walk(q)}
            if found:
                return min(found, key=lambda item: (item[0], item[2],
                                                    item[4], item[1]))[3]
    return {"children": _covering_walk(q)}


def _box_search(q, weights, max_latents, max_extra, budget=None,
                ranks=None):
    """The search of the research note (GP binning, `box_rule.search`):
    a dynamic programme over subtree signatures -- the groups under a
    subtree, the contacts inside it, the latents it uses -- keeping the
    fewest leaves, then the shallowest young groups, then the lightest, per
    signature. A node is a sequence of two or more children whose
    neighbours' groups touch only through the graph's contacts. Returns
    `(leaves, weight, latents, tree, depth)` for every rule covering all
    groups and every contact, `depth` the sum over its leaves of their
    group's rank in `ranks` (zero without) times the branches above them."""
    k = len(q)
    allowed = [(i, j) for i, j in _it.combinations(range(k), 2) if q[i, j]]
    index = {e: i for i, e in enumerate(allowed)}
    every_contact = (1 << len(allowed)) - 1
    every_group = (1 << k) - 1
    max_leaves = k + max_extra

    def pair(a, b):
        out = 0
        for i in range(k):
            if not a >> i & 1:
                continue
            for j in range(k):
                if b >> j & 1 and i != j:
                    e = (min(i, j), max(i, j))
                    if e not in index:
                        return None
                    out |= 1 << index[e]
        return out

    def short(groups, leaves):
        # every group a subtree lacks still needs a leaf of its own, so a
        # subtree already past the cap with that many more is no use
        return leaves + k - bin(groups).count("1") > max_leaves

    pairs = {}
    rank = [0] * k if ranks is None else list(ranks)
    # (groups, inner contacts, latents) -> (cost, construction), a
    # signature's cheapest subtree: a group's number at a leaf, a dict of
    # children above one. Its cost is (leaves, the ranked depth it would
    # bring a node above it, weight, its leaves' ranks summed): a subtree's
    # ranked depth is sum(rank * branches above) over its leaves, and under
    # one more branch every leaf sinks one level, adding the summed ranks --
    # which is what keeps the order's preference additive, the dynamic
    # programme exact for it within a signature. Without ranks both are
    # zero and the costs order as (leaves, weight) did
    pool: "dict[tuple, tuple[tuple[int, float, float, float], int | dict]]" \
        = {(1 << g, 0, 0): ((1, rank[g], weights[g], rank[g]), g)
           for g in range(k)}
    for _ in range(max_latents):
        items = sorted(pool.items(), key=lambda kv: (kv[1][0], kv[0]))
        items = [(sig, val) for sig, val in items
                 if sig[2] <= max_latents - 1
                 and not short(sig[0], val[0][0])]
        heap, best = [], {}
        for sig, (cost, c) in items:
            state = (sig[0], sig[0], sig[1], sig[2], 1)
            # a sequence's cost is its node's: the children's ranked depths
            # each sunk one level more
            cost = (cost[0], cost[1] + cost[3], cost[2], cost[3])
            if cost[0] <= max_leaves and (state not in best
                                          or best[state][0] > cost):
                best[state] = (cost, (c,))
                _heapq.heappush(heap, (cost, state))
        while heap:
            cost, state = _heapq.heappop(heap)
            if best[state][0] != cost:
                continue
            last, groups, inner, latents, _ = state
            sequence = best[state][1]
            if budget is not None:
                budget[0] -= len(items)
                if budget[0] < 0:
                    raise _OutOfBudget()
            for (g2, inner2, latents2), (cost2, c2) in items:
                total = (cost[0] + cost2[0], cost[1] + cost2[1] + cost2[3],
                         cost[2] + cost2[2], cost[3] + cost2[3])
                if short(groups | g2, total[0]) \
                        or latents + latents2 + 1 > max_latents:
                    continue
                if last == g2 and latents2 == 0:
                    continue                  # a group beside itself
                if (last, g2) not in pairs:
                    pairs[last, g2] = pair(last, g2)
                touching = pairs[last, g2]
                if touching is None:
                    continue
                state2 = (g2, groups | g2, inner | inner2 | touching,
                          latents + latents2, 2)
                if state2 not in best or best[state2][0] > total:
                    best[state2] = (total, sequence + (c2,))
                    _heapq.heappush(heap, (total, state2))
        for (last, groups, inner, latents, length), (cost, sequence) \
                in best.items():
            if length < 2:
                continue
            sig = (groups, inner, latents + 1)
            if sig not in pool or pool[sig][0] > cost:
                pool[sig] = (cost, {"children": list(sequence)})
    return [(cost[0], cost[2], latents, tree, cost[1] - cost[3])
            for (groups, inner, latents), (cost, tree) in pool.items()
            if latents >= 1 and groups == every_group
            and inner == every_contact]


def _covering_walk(q):
    """A walk on `q` using every contact: from group 0, the nearest
    contact not yet used, reached by a shortest path and crossed. Read as
    one latent's intervals it realises exactly the graph's contacts."""
    n = len(q)
    left = {(i, j) for i, j in _it.combinations(range(n), 2) if q[i, j]}
    walk = [0]

    def path(a, targets):
        previous, queue = {a: None}, [a]
        while queue:
            v = queue.pop(0)
            if v in targets:
                out = []
                while v is not None:
                    out.append(v)
                    v = previous[v]
                return out[::-1]
            for u in range(n):
                if q[v, u] and u not in previous:
                    previous[u] = v
                    queue.append(u)
        raise ValueError("the groups' graph is not connected")

    while left:
        ends = {v for e in left for v in e}
        walk += path(walk[-1], ends)[1:]
        v = walk[-1]
        u = min(u for u in range(n) if (min(u, v), max(u, v)) in left)
        left.discard((min(u, v), max(u, v)))
        walk.append(u)
        for a, b in zip(walk, walk[1:]):
            left.discard((min(a, b), max(a, b)))
    return walk


def _module_partitions(adjacency, nodes):
    """Partitions of `nodes` into two or more connected modules."""
    nodes = list(nodes)
    n = len(nodes)
    sub = adjacency[_np.ix_(nodes, nodes)]
    modules = []
    for size in range(1, n):
        for members in _it.combinations(range(n), size):
            inside = _np.zeros(n, dtype=bool)
            inside[list(members)] = True
            outside = sub[~inside][:, inside]
            if not _np.all(outside.all(axis=1) | ~outside.any(axis=1)):
                continue
            if not _connected(sub, members):
                continue
            modules.append(frozenset(members))
    by_first = {}
    for module in modules:
        by_first.setdefault(min(module), []).append(module)

    out = []

    def cover(left, chosen):
        if not left:
            if len(chosen) >= 2:
                out.append([tuple(nodes[i] for i in sorted(m))
                            for m in chosen])
            return
        first = min(left)
        for module in by_first.get(first, []):
            if module <= left:
                cover(left - module, chosen + [module])

    cover(frozenset(range(n)), [])
    return out


def _path_order(q):
    """The order of the vertices along `q` if it is a path, else None."""
    n = len(q)
    degree = q.sum(axis=1)
    if q.sum() != 2 * (n - 1) or degree.max() > 2 \
            or not _connected(q, range(n)):
        return None
    start = min(v for v in range(n) if degree[v] <= 1)
    order, previous = [start], None
    while len(order) < n:
        nxt = [u for u in range(n) if q[order[-1], u] and u != previous]
        previous = order[-1]
        order.append(nxt[0])
    return order


# ----------------------------------------------------------------------
# graph primitives, on a boolean adjacency matrix and a subset of vertices
# ----------------------------------------------------------------------
def _connected(adjacency, nodes):
    nodes = list(nodes)
    if len(nodes) <= 1:
        return True
    left = set(nodes[1:])
    stack = [nodes[0]]
    while stack:
        v = stack.pop()
        found = [u for u in left if adjacency[v, u]]
        for u in found:
            left.discard(u)
        stack += found
    return not left


def _chordal(adjacency, nodes):
    """Maximum cardinality search, then a perfect elimination check."""
    nodes = list(nodes)
    weight = {v: 0 for v in nodes}
    order, done = [], set()
    for _ in nodes:
        v = max((u for u in nodes if u not in done), key=lambda u: weight[u])
        order.append(v)
        done.add(v)
        for u in nodes:
            if adjacency[v, u] and u not in done:
                weight[u] += 1
    position = {v: i for i, v in enumerate(order)}
    for v in order:
        earlier = [u for u in nodes if adjacency[v, u]
                   and position[u] < position[v]]
        if not _clique(adjacency, earlier):
            return False
    return True


def _clique(adjacency, nodes):
    return all(adjacency[a, b] for a, b in _it.combinations(nodes, 2))


def _maximal_cliques(adjacency, nodes):
    """Bron-Kerbosch with pivoting."""
    out = []

    def expand(r, p, x):
        if not p and not x:
            out.append(tuple(sorted(r)))
            return
        pivot = max(p | x, key=lambda u: sum(adjacency[u, v] for v in p))
        for v in sorted(p - {w for w in p if adjacency[pivot, w]}):
            neighbours = {w for w in nodes if adjacency[v, w]}
            expand(r | {v}, p & neighbours, x & neighbours)
            p = p - {v}
            x = x | {v}

    expand(set(), set(nodes), set())
    return sorted(out, key=lambda c: (-len(c), c))


def separator(adjacency, nodes):
    """The smallest clique separator of the graph on `nodes`, and the
    components of what it leaves, or None where `nodes` is a clique.

    Every chordal graph that is not complete has one.
    """
    nodes = list(nodes)
    if _clique(adjacency, nodes):
        return None
    for size in range(1, len(nodes)):
        for cut in _it.combinations(nodes, size):
            if not _clique(adjacency, cut):
                continue
            rest = [v for v in nodes if v not in cut]
            parts = _components(adjacency, rest)
            if len(parts) > 1:
                return list(cut), parts
    raise ValueError("no clique separator: the graph is not chordal")


def _components(adjacency, nodes):
    left, out = set(nodes), []
    while left:
        stack, part = [min(left)], set()
        while stack:
            v = stack.pop()
            if v in part:
                continue
            part.add(v)
            stack += [u for u in left if adjacency[v, u] and u not in part]
        left -= part
        out.append(sorted(part))
    return out


def _count_pairs(labels, above, below):
    index = {label: i for i, label in enumerate(labels)}
    k = len(labels)
    counts = _np.zeros((k, k), dtype=int)
    for a, b in zip(_np.asarray(above).astype(str),
                    _np.asarray(below).astype(str)):
        if a in index and b in index and a != b:
            counts[index[a], index[b]] += 1
    return counts + counts.T


def _neighbour_pairs(tree_class, coordinates, k, max_distance):
    """Index pairs of each location and its `k` nearest neighbours, keeping
    a pair only where no closer neighbour lies between the two (nearer to
    both than they are to each other): along a hole, the end sample's
    second neighbour sits past its first, and pairing them would count the
    contact between them twice, or across a sample of a third category."""
    n = len(coordinates)
    if n < 2:
        return _np.zeros((0, 2), dtype=int)
    k = min(k, n - 1)
    tree = tree_class(coordinates)
    bound = _np.inf if max_distance is None else max_distance
    distance, found = tree.query(coordinates, k=k + 1,
                                 distance_upper_bound=bound)
    rows = _np.repeat(_np.arange(n), k + 1).reshape(n, k + 1)
    keep = _np.isfinite(distance) & (found != rows) & (found < n)
    safe = _np.where(keep, found, 0)
    for c in range(1, k + 1):
        for closer in range(1, c):
            between = _np.linalg.norm(
                coordinates[safe[:, closer]] - coordinates[safe[:, c]],
                axis=1) < distance[:, c]
            keep[:, c] &= ~(keep[:, closer] & between)
    return _np.stack([rows[keep], found[keep]], axis=1)
