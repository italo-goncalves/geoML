"""Tests for contact graphs and the category maps built from them.

Structural: no model is trained here. The builder is checked the way the
research note checked its rules: on named graphs (paths, the paw, stars,
rings), and on every connected graph of three to five categories, the built
map's contacts must be exactly the graph's.
"""
import itertools
import os
import warnings

import numpy as np
import pandas as pd
import pytest

import geoml
from geoml.data import contacts as gc

L = "ABCDEFGH"

NAMED = {
    "path": (4, "AB BC CD"),
    "paw": (4, "AB BC BD CD"),
    "triangle": (3, "AB AC BC"),
    "K4": (4, "AB AC AD BC BD CD"),
    "diamond": (4, "AB AC BC BD CD"),
    "five": (5, "AB BC BD CD CE DE"),
    "star": (4, "AB AC AD"),
    "ring of four": (4, "AB BC CD DA"),
    "ring of five": (5, "AB BC CD DE EA"),
    "house": (5, "AB BC CD DA AE BE"),
    "wheel": (5, "AB BC CD DA EA EB EC ED"),
    "spider": (5, "AB AC AD DE"),
    "K5": (5, "AB AC AD AE BC BD BE CD CE DE"),
}


def graph(k, text):
    return gc.ContactGraph(list(L[:k]), [tuple(p) for p in text.split()])


def built(g, proportions=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return g.category_map(proportions)


def kinds(spec):
    return {b["kind"] for b, _ in gc.map_branches(spec)}


@pytest.mark.parametrize("name", sorted(NAMED))
def test_the_map_realises_exactly_the_graph(name):
    g = graph(*NAMED[name])
    spec = built(g)
    gc.check_map(spec, g.labels)
    assert gc.map_contacts(spec) == set(map(frozenset, g.contacts))
    assert gc.map_labels(spec) and set(gc.map_labels(spec)) == set(g.labels)


@pytest.mark.parametrize("name", ["path", "paw", "triangle", "K4",
                                  "diamond", "five"])
def test_graphs_with_a_threshold_tree_get_one(name):
    assert kinds(built(graph(*NAMED[name]))) == {"threshold"}


def test_every_built_branch_is_a_threshold_branch():
    for name in NAMED:
        assert kinds(built(graph(*NAMED[name]))) == {"threshold"}, name


# the fewest repeats, and the fewest latents for them, the research note
# found for each graph (GP binning, "Box rules": the coverage table)
FEWEST = {"path": (0, 1), "paw": (0, 2), "triangle": (0, 2), "K4": (0, 3),
          "diamond": (0, 2), "star": (1, 1), "ring of four": (1, 1),
          "ring of five": (1, 1), "spider": (1, 1), "house": (1, 2),
          "K5": (0, 4), "K1,4": (2, 1), "K2,3": (2, 1)}


@pytest.mark.parametrize("name", sorted(FEWEST))
def test_the_map_has_the_fewest_repeats_then_latents(name):
    k, text = {**NAMED, "K1,4": (5, "AB AC AD AE"),
               "K2,3": (5, "AC AD AE BC BD BE")}[name]
    spec = built(graph(k, text))
    assert (len(gc._leaves(spec)) - k, gc.map_latents(spec)) == FEWEST[name]


def test_the_paw_is_the_synthetic_sections_tree():
    spec = built(graph(*NAMED["paw"]))
    assert gc.describe_map(spec) == "A | B | (C | D)"
    assert gc.map_latents(spec) == 2


def test_a_path_is_one_branch():
    spec = built(graph(*NAMED["path"]))
    assert gc.describe_map(spec) == "A | B | C | D"
    assert gc.map_latents(spec) == 1


def test_a_ring_repeats_its_least_abundant_category():
    g = graph(*NAMED["ring of four"])
    with pytest.warns(UserWarning, match="repeating C"):
        spec = g.category_map([0.4, 0.3, 0.1, 0.2])
    labels = [x for x in spec["groups"] if isinstance(x, str)]
    assert labels.count("C") == 2
    assert all(labels.count(x) == 1 for x in "ABD")
    assert gc.map_contacts(spec) == set(map(frozenset, g.contacts))


def test_a_star_repeats_its_centre():
    with pytest.warns(UserWarning, match="repeating A"):
        spec = graph(*NAMED["star"]).category_map()
    assert gc.describe_map(spec).count("A") == 2


def test_a_module_is_nested_only_where_it_saves_a_latent():
    # B touches A, E, C, D; C touches D. Nesting the package {C, D} under a
    # star costs a repeat of B and two latents; one line through it, C and
    # D side by side, costs the same repeat and one latent
    g = gc.ContactGraph(list("ABCDE"), ["AB", "BE", "BC", "BD", "CD"])
    spec = built(g)
    assert gc.map_latents(spec) == 1 and len(gc._leaves(spec)) == 6
    assert gc.map_contacts(spec) == set(map(frozenset, g.contacts))


def test_the_map_is_the_same_in_another_process():
    import subprocess
    import sys
    code = ("import warnings; warnings.simplefilter('ignore');"
            "from geoml.data import contacts as gc;"
            "g = gc.ContactGraph(list('ABCDEF'), ['AB', 'AD', 'BC', 'BD', "
            "'BF', 'CD', 'CE', 'CF']);"
            "print(gc.describe_map(g.category_map()))")
    here = built(gc.ContactGraph(list("ABCDEF"), ["AB", "AD", "BC", "BD",
                                                  "BF", "CD", "CE", "CF"]))
    root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    there = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        cwd=root, env={**os.environ, "PYTHONHASHSEED": "12345"},
        check=True).stdout.strip()
    assert there == gc.describe_map(here)


def test_a_large_branch_is_a_walk():
    # past the searched size, the walk: still exactly the graph's contacts
    k = gc._MAX_SEARCHED_GROUPS + 1
    labels = list("ABCDEFGHIJ"[:k])
    ring = [(labels[i], labels[(i + 1) % k]) for i in range(k)]
    g = gc.ContactGraph(labels, ring)
    spec = built(g)
    assert gc.map_latents(spec) == 1
    assert gc.map_contacts(spec) == set(map(frozenset, g.contacts))


def _connected_graphs(k):
    pairs = list(itertools.combinations(range(k), 2))
    for mask in range(1, 2 ** len(pairs)):
        edges = [pairs[i] for i in range(len(pairs)) if mask >> i & 1]
        adjacency = np.zeros((k, k), dtype=bool)
        for i, j in edges:
            adjacency[i, j] = adjacency[j, i] = True
        if gc._connected(adjacency, range(k)):
            yield edges


@pytest.mark.parametrize("k", [3, 4, 5])
def test_every_connected_graph_gets_its_own_contacts(k):
    n = 0
    for edges in _connected_graphs(k):
        g = gc.ContactGraph(list(L[:k]), [(L[i], L[j]) for i, j in edges])
        spec = built(g)
        gc.check_map(spec, g.labels)
        assert gc.map_contacts(spec) == set(map(frozenset, g.contacts)), \
            gc.describe_map(spec)
        n += 1
    assert n == {3: 4, 4: 38, 5: 728}[k]


def test_random_graphs_of_six_and_seven():
    # twenty: a seven-category graph costs the search up to seconds
    rng = np.random.default_rng(20261205)
    done = 0
    while done < 20:
        k = int(rng.integers(6, 8))
        pairs = list(itertools.combinations(range(k), 2))
        edges = [p for p in pairs if rng.random() < 0.4]
        adjacency = np.zeros((k, k), dtype=bool)
        for i, j in edges:
            adjacency[i, j] = adjacency[j, i] = True
        if not gc._connected(adjacency, range(k)):
            continue
        g = gc.ContactGraph(list(L[:k]), [(L[i], L[j]) for i, j in edges])
        spec = built(g)
        gc.check_map(spec, g.labels)
        assert gc.map_contacts(spec) == set(map(frozenset, g.contacts))
        done += 1


def test_a_map_is_plain_data():
    import json
    spec = built(graph(*NAMED["house"]))
    assert json.loads(json.dumps(spec)) == spec


def test_the_graph_refuses_what_it_cannot_be():
    with pytest.raises(ValueError, match="not connected"):
        gc.ContactGraph(list("ABCD"), ["AB", "CD"])
    with pytest.raises(ValueError, match="itself"):
        gc.ContactGraph(list("AB"), ["AA", "AB"])
    with pytest.raises(ValueError, match="unknown"):
        gc.ContactGraph(list("AB"), ["AX"])


def test_check_map_names_what_is_wrong():
    with pytest.raises(ValueError, match="hole"):
        gc.check_map({"kind": "simplex", "latents": 2, "groups": list("ABCD"),
                      "contacts": [[0, 1], [1, 2], [2, 3], [3, 0]]})
    with pytest.raises(ValueError, match="join up"):
        gc.check_map({"kind": "simplex", "latents": 2, "groups": list("ABCD"),
                      "contacts": [[0, 1], [2, 3]]})
    with pytest.raises(ValueError, match="missing"):
        gc.check_map({"kind": "threshold", "groups": list("AB")}, "ABC")


def test_from_contacts_keeps_the_counts_and_min_count():
    above = ["A", "B", "B", "C", "A", "B"]
    below = ["B", "A", "C", "B", "C", "C"]
    g = gc.ContactGraph.from_contacts("ABC", above, below, min_count=2)
    assert set(g.contacts) == {("A", "B"), ("B", "C")}
    assert g.counts[0, 1] == 2 and g.counts[1, 2] == 3 and g.counts[0, 2] == 1
    assert "under min_count" in repr(g)


def _column(order, holes=None, missing=()):
    """A vertical column of samples 2 m apart, one hole per entry."""
    rows = []
    holes = holes or [0]
    for h in holes:
        for i, cat in enumerate(order):
            rows.append({"X": 25.0 * h, "Y": 0.0, "Z": -2.0 * i,
                         "cat": "" if i in missing else cat, "H": f"h{h}"})
    frame = pd.DataFrame(rows)
    data = geoml.data.PointData(frame, ["X", "Y", "Z"])
    cats = frame["cat"].where(frame["cat"] != "", None).values
    data.add_rock_type_variable("rock", labels=list("ABC"),
                                measurements_a=cats)
    data.add_metadata("H", frame["H"].values)
    return data


def test_from_points_reads_a_hole():
    data = _column(list("AAABBBCCC"))
    g = gc.ContactGraph.from_points(data, "rock", hole="H")
    assert set(g.contacts) == {("A", "B"), ("B", "C")}
    assert g.counts[0, 1] == 1 and g.counts[1, 2] == 1
    np.testing.assert_allclose(g.proportions, [1 / 3] * 3)


def test_from_points_never_joins_across_an_unlogged_stretch():
    # A, a gap, then C: no contact there; C-B and B-A further down
    data = _column(list("AAAXCCCBBAA"), missing=(3,))
    g = gc.ContactGraph.from_points(data, "rock", hole="H")
    assert set(g.contacts) == {("A", "B"), ("B", "C")}


def test_from_points_without_holes_needs_a_distance():
    data = _column(list("AABBCC"), holes=[0, 1])
    with pytest.raises(ValueError, match="max_distance"):
        gc.ContactGraph.from_points(data, "rock")
    g = gc.ContactGraph.from_points(data, "rock", max_distance=3.0)
    assert set(g.contacts) == {("A", "B"), ("B", "C")}


def test_from_points_counts_contact_rows():
    frame = pd.DataFrame({"X": [0.0, 0.0, 0.0], "Y": [0.0] * 3,
                          "Z": [0.0, -1.0, -2.0]})
    data = geoml.data.PointData(frame, ["X", "Y", "Z"])
    data.add_rock_type_variable("rock", labels=list("AB"),
                                measurements_a=np.array(["A", "A", "B"]),
                                measurements_b=np.array(["A", "B", "B"]))
    data.add_metadata("H", np.array(["h"] * 3))
    g = gc.ContactGraph.from_points(data, "rock", hole="H")
    assert g.counts[0, 1] == 1


def test_compare_marks_what_is_forbidden():
    allowed = graph(*NAMED["paw"])
    seen = gc.ContactGraph.from_contacts(
        "ABCD", list("AABC"), list("BCDD"))
    table = allowed.compare(seen)
    forbidden = table[~table["allowed"]]
    assert list(zip(forbidden["first"], forbidden["second"])) == [("A", "C")]
    assert allowed.forbidden_share(seen) == pytest.approx(0.25)


def test_drillholes_give_their_contact_graph():
    collar = pd.DataFrame({"HOLEID": ["h1", "h2"], "X": [0.0, 50.0],
                           "Y": [0.0, 0.0], "Z": [0.0, 0.0],
                           "LENGTH": [30.0, 30.0], "DIP": [90.0, 90.0],
                           "AZIMUTH": [0.0, 0.0]})
    geology = pd.DataFrame({
        "HOLEID": ["h1", "h1", "h1", "h2", "h2"],
        "FROM": [0.0, 10.0, 20.0, 0.0, 15.0],
        "TO": [10.0, 20.0, 30.0, 15.0, 30.0],
        "ROCK": ["A", "B", "C", "A", "B"]})
    dh = geoml.data.DrillholeData(collar, length="LENGTH", dip="DIP",
                                  azimuth="AZIMUTH")
    dh.add_intervals("geo", geology)
    g = dh.contact_graph(("geo", "ROCK"))
    assert set(map(frozenset, g.contacts)) == {frozenset("AB"),
                                               frozenset("BC")}
    # lengths: A 25, B 25, C 10
    np.testing.assert_allclose(g.proportions, [25 / 60, 25 / 60, 10 / 60])


# ----------------------------------------------------------------------
# the likelihood's arithmetic (no training)
# ----------------------------------------------------------------------
import tensorflow as tf  # noqa: E402
from scipy.stats import norm  # noqa: E402

import geoml.likelihood as lk  # noqa: E402

THRESHOLD_MAPS = {
    "paw": {"kind": "threshold", "groups": [
        "A", "B", {"kind": "threshold", "groups": ["C", "D"]}]},
    "path": {"kind": "threshold", "groups": list("ABCD")},
    "repeated": {"kind": "threshold", "groups": [
        "C", "B", "A", {"kind": "threshold", "groups": ["A", "C"]}]},
}


def _initialized(spec, proportions, shares="data"):
    lik = lk.CategoryMapIndicator(spec, shares=shares)
    lik.initialize(np.eye(len(lik.labels)), weights=np.asarray(proportions))
    return lik


RUN9 = gc.ContactGraph(
    ["BIF", "Hematite", "Calcitic Hematite", "Diabase", "Limestone",
     "Shale"],
    [("BIF", "Hematite"), ("BIF", "Diabase"),
     ("Hematite", "Calcitic Hematite"), ("Hematite", "Diabase"),
     ("Hematite", "Shale"), ("Calcitic Hematite", "Diabase"),
     ("Calcitic Hematite", "Limestone"), ("Calcitic Hematite", "Shale")])
BUILT = {"star": graph(*NAMED["star"]),
         "ring of four": graph(*NAMED["ring of four"]), "six rocks": RUN9}


@pytest.mark.parametrize("name", sorted(BUILT))
@pytest.mark.parametrize("shares", ["equal", "data"])
def test_far_from_the_data_a_built_map_gives_its_shares(name, shares):
    """A box rule's shares are exact: at the prior each category takes one
    in N, or its proportion, however often the map repeats it."""
    spec = built(BUILT[name])
    k = len(gc.map_labels(spec))
    proportions = np.linspace(1.0, 2.0, k) / np.linspace(1.0, 2.0, k).sum()
    lik = _initialized(spec, proportions, shares)
    p = _probabilities(lik, np.zeros((1, lik.size)), np.ones((1, lik.size)))
    want = np.full(k, 1.0 / k) if shares == "equal" else proportions
    np.testing.assert_allclose(p[0], want, atol=1e-12)
    rng = np.random.default_rng(3)
    mu = rng.normal(scale=2.0, size=(300, lik.size))
    var = rng.uniform(1e-3, 3.0, size=(300, lik.size))
    np.testing.assert_allclose(_probabilities(lik, mu, var).sum(axis=1),
                               1.0, atol=1e-10)


@pytest.mark.parametrize("name", sorted(BUILT))
def test_a_trained_split_keeps_every_categorys_share(name):
    """Whatever the weights of a repeated category's leaves, the category
    takes its share far from the data; the weights only move it between
    its repetitions."""
    spec = built(BUILT[name])
    k = len(gc.map_labels(spec))
    proportions = np.linspace(1.0, 2.0, k) / np.linspace(1.0, 2.0, k).sum()
    lik = _initialized(spec, proportions)
    zero = np.zeros((1, lik.size))
    before = _probabilities(lik, zero, np.ones((1, lik.size)))
    lik.parameters["leaf_split"].set_value(
        np.random.default_rng(5).normal(scale=2.0, size=len(lik._leaves)))
    p = _probabilities(lik, zero, np.ones((1, lik.size)))
    np.testing.assert_allclose(p[0], proportions, atol=1e-12)
    mu = np.random.default_rng(6).normal(size=(200, lik.size))
    moved = _probabilities(lik, mu, np.full((200, lik.size), 0.3))
    np.testing.assert_allclose(moved.sum(axis=1), 1.0, atol=1e-10)
    equal = _probabilities(_initialized(spec, proportions), mu,
                           np.full((200, lik.size), 0.3))
    # the weights move the probabilities near the data, only where a
    # category is repeated
    assert np.allclose(moved, equal) == (not lik._free_leaves.any())
    np.testing.assert_allclose(before[0], proportions, atol=1e-12)


def test_the_split_trains_only_where_a_category_repeats():
    spec = built(BUILT["star"])                        # C | A | B | A | D
    lik = _initialized(spec, [0.25] * 4)
    assert lik._free_leaves.tolist() == [
        label == "A" for label, _ in lik._leaves]
    y = np.eye(4)[[0, 0, 1, 2]]
    mu = np.random.default_rng(7).normal(size=(4, lik.size))
    split = lik.parameters["leaf_split"].variable
    with tf.GradientTape() as tape:
        total = lik.log_lik(tf.constant(mu), tf.constant(np.full_like(mu, .5)),
                            tf.constant(y), tf.constant(np.ones_like(y)))
    grad = tape.gradient(total, split).numpy()
    assert np.all(grad[~lik._free_leaves] == 0.0)
    assert np.any(grad[lik._free_leaves] != 0.0)


@pytest.mark.parametrize("name", sorted(BUILT))
def test_a_built_map_realises_exactly_its_contacts(name):
    lik = _initialized(built(BUILT[name]), None, "equal")
    assert _raster_contacts(lik, n=81 if lik.size > 2 else 201) \
        == set(map(frozenset, BUILT[name].contacts))


def _without_shares(node):
    """The description with every `shares` taken out, as a save made
    before the default changed wrote it."""
    if isinstance(node, dict):
        if isinstance(node.get("kwargs"), dict):
            node["kwargs"].pop("shares", None)
            node["kwargs"].pop("train_split", None)
        for value in node.values():
            _without_shares(value)
    elif isinstance(node, list):
        for value in node:
            _without_shares(value)


def test_a_save_made_before_equal_shares_keeps_the_data(tmp_path):
    """A save that does not name `shares` was built when the thresholds
    followed the data, and opens that way."""
    import zarr
    import geoml.latent as latent
    import geoml.transform as tr
    data, _ = geoml.datasets.contact_section()
    g = gc.ContactGraph.from_points(data, "rock", hole="HOLEID")

    def saved(likelihood, name):
        root = latent.BasicInput(
            geoml.data.Grid2D(start=[0.0, 0.0], n=[6, 4],
                              end=[200.0, 100.0]),
            transform=tr.Isotropic(50.0))
        leaves = [latent.BasicGP(root, size=1)
                  for _ in range(likelihood.size)]
        model = geoml.models.VGPNetwork(
            data, "rock", likelihood,
            leaves[0] if len(leaves) == 1 else latent.Concatenate(*leaves),
            options=geoml.models.GPOptions(verbose=False))
        path = str(tmp_path / name)
        model.save(path)
        return path

    new = geoml.models.VGPNetwork.open(
        saved(lk.CategoryMapIndicator(built(g)), "new.zarr")).likelihoods[0]
    assert new.shares == "equal" and new.train_split
    # built as before the change, and written without the two arguments
    path = saved(lk.CategoryMapIndicator(built(g), shares="data",
                                         train_split=False), "old.zarr")
    group = zarr.open_group(path, mode="r+")
    meta = dict(group.attrs["geoml_model"])
    _without_shares(meta)
    group.attrs["geoml_model"] = meta
    old = geoml.models.VGPNetwork.open(path).likelihoods[0]
    assert old.shares == "data" and not old.train_split
    assert "leaf_split" not in old.parameters


def _probabilities(lik, mu, var):
    return np.exp(lik._category_log_probabilities(
        tf.constant(mu), tf.constant(var)).numpy())


@pytest.mark.parametrize("name", sorted(THRESHOLD_MAPS))
def test_threshold_probabilities_sum_to_one(name):
    spec = THRESHOLD_MAPS[name]
    lik = _initialized(spec, [0.3, 0.2, 0.4, 0.1][:len(gc.map_labels(spec))])
    rng = np.random.default_rng(0)
    mu = rng.normal(scale=3.0, size=(500, lik.size))
    var = rng.uniform(1e-4, 4.0, size=(500, lik.size))
    p = _probabilities(lik, mu, var)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-10)


@pytest.mark.parametrize("name", ["paw", "path"])
def test_at_the_prior_each_category_takes_its_proportion(name):
    proportions = np.array([0.29, 0.14, 0.35, 0.22])
    lik = _initialized(THRESHOLD_MAPS[name], proportions)
    p = _probabilities(lik, np.zeros((1, lik.size)), np.ones((1, lik.size)))
    np.testing.assert_allclose(p[0], proportions, atol=1e-12)


def test_a_repeated_category_sums_its_leaves():
    proportions = np.array([0.3, 0.2, 0.4, 0.1])
    lik = _initialized(THRESHOLD_MAPS["repeated"], proportions[:3])
    p = _probabilities(lik, np.zeros((1, lik.size)), np.ones((1, lik.size)))
    np.testing.assert_allclose(p[0], lik.proportions, atol=1e-12)


def test_the_tails_stay_finite():
    lik = _initialized(THRESHOLD_MAPS["paw"], [0.29, 0.14, 0.35, 0.22])
    mu = np.array([[40.0, -40.0], [-40.0, 40.0], [0.1, 0.0]])
    var = np.array([[1e-6, 1e-6], [1e-6, 1e-6], [1e-8, 1e-8]])
    log_p = lik._category_log_probabilities(tf.constant(mu),
                                            tf.constant(var)).numpy()
    assert np.all(np.isfinite(log_p))
    with tf.GradientTape() as tape:
        m = tf.constant(mu)
        tape.watch(m)
        total = tf.reduce_sum(lik._category_log_probabilities(
            m, tf.constant(var)))
    assert np.all(np.isfinite(tape.gradient(total, m).numpy()))


def test_the_data_term_is_the_cross_entropy_and_a_contact_its_band():
    lik = _initialized(THRESHOLD_MAPS["paw"], [0.29, 0.14, 0.35, 0.22])
    rng = np.random.default_rng(1)
    mu = rng.normal(size=(20, 2))
    var = rng.uniform(0.1, 1.0, size=(20, 2))
    y = np.eye(4)[rng.integers(0, 4, 20)]
    y[3] = [0.5, 0.5, 0.0, 0.0]
    has_value = np.ones((20, 4))
    has_value[5] = 0.0
    got = lik.log_lik(tf.constant(mu), tf.constant(var), tf.constant(y),
                      tf.constant(has_value)).numpy()
    log_p = np.log(_probabilities(lik, mu, var))
    row = (y * log_p).sum(axis=1)
    # a contact is scored as a band about the boundary since 0.12.4
    # (test_indicator_probability.py holds the band itself)
    row[3] = lik._contact_log_probabilities(
        tf.constant(mu[3:4]), tf.constant(var[3:4]),
        tf.constant([0], tf.int64), tf.constant([1], tf.int64)).numpy()[0]
    want = np.sum(row * has_value.mean(axis=1))
    assert got == pytest.approx(want, rel=1e-12)


def _hard_tree(f, proportions):
    """The paw's rule by hand: f1 cut at the A and A+B shares, then f2 at
    C's share of C+D."""
    a, b, c, d = proportions
    t1, t2 = norm.ppf(a), norm.ppf(a + b)
    s = norm.ppf(c / (c + d))
    return np.where(f[:, 0] < t1, 0, np.where(
        f[:, 0] < t2, 1, np.where(f[:, 1] < s, 2, 3)))


def test_the_realizations_follow_the_hard_rule():
    proportions = [0.29, 0.14, 0.35, 0.22]
    lik = _initialized(THRESHOLD_MAPS["paw"], proportions)
    f = np.random.default_rng(2).normal(size=(3000, 2))
    draws = lik._category_draws(tf.constant(f[:, :, None])).numpy()[:, :, 0]
    assert np.all((draws > 0).sum(axis=1) == 1)
    np.testing.assert_array_equal(draws.argmax(axis=1),
                                  _hard_tree(f, proportions))


def _raster_contacts(lik, lim=4.0, n=201):
    g = np.linspace(-lim, lim, n)
    f = np.stack(np.meshgrid(*[g] * lik.size, indexing="ij"), -1)
    f = f.reshape(-1, lik.size)
    cats = lik._category_draws(tf.constant(f[:, :, None])).numpy()
    cats = cats[:, :, 0].argmax(axis=1).reshape((n,) * lik.size)
    found = set()
    for axis in range(lik.size):
        a = np.moveaxis(cats, axis, 0)
        u, v = a[1:].ravel(), a[:-1].ravel()
        for i, j in set(zip(u[u != v], v[u != v])):
            found.add(frozenset((lik.labels[i], lik.labels[j])))
    return found


def test_the_hard_rule_realises_the_maps_contacts():
    lik = _initialized(THRESHOLD_MAPS["paw"], [0.29, 0.14, 0.35, 0.22])
    assert _raster_contacts(lik) == gc.map_contacts(THRESHOLD_MAPS["paw"])


def test_the_variable_sets_the_order_of_the_categories():
    lik = lk.CategoryMapIndicator(THRESHOLD_MAPS["paw"], shares="data")

    class Variable:
        labels = ["D", "C", "B", "A"]

    lik._bind(Variable())
    assert lik.labels == ["D", "C", "B", "A"]
    lik.initialize(np.eye(4), weights=np.array([0.22, 0.35, 0.14, 0.29]))
    p = _probabilities(lik, np.zeros((1, 2)), np.ones((1, 2)))
    np.testing.assert_allclose(p[0], [0.22, 0.35, 0.14, 0.29], atol=1e-12)

    class Wrong:
        labels = ["A", "B", "C"]

    with pytest.raises(ValueError, match="unknown"):
        lik._bind(Wrong())


# ----------------------------------------------------------------------
# simplex branches
# ----------------------------------------------------------------------
import geoml.warping as gw  # noqa: E402


def _numpy_repair(p, nodes, adjacency):
    """The repair written plainly, recursing on rows, as the research note
    first wrote it."""
    q = p.copy()
    cut = gc.separator(adjacency, nodes)
    if cut is None:
        return q
    sep, parts = cut
    mass = np.stack([q[:, part].sum(1) for part in parts], 1)
    order = np.argsort(-mass, axis=1, kind="stable")
    top = mass[np.arange(len(q)), order[:, 0]]
    second = mass[np.arange(len(q)), order[:, 1]]
    keep = top - second
    removed = mass.sum(1) - keep
    for i, part in enumerate(parts):
        won = order[:, 0] == i
        ratio = np.where(won & (top > 0), keep / np.where(top > 0, top, 1.0),
                         0.0)
        q[:, part] *= ratio[:, None]
    q[:, sep] += removed[:, None] / len(sep)
    for i, part in enumerate(parts):
        rows = np.flatnonzero(order[:, 0] == i)
        if len(rows):
            q[rows] = _numpy_repair(q[rows], sorted(part + sep), adjacency)
    return q


def _chordal_graphs(k):
    for edges in _connected_graphs(k):
        adjacency = np.zeros((k, k), dtype=bool)
        for i, j in edges:
            adjacency[i, j] = adjacency[j, i] = True
        if gc._chordal(adjacency, range(k)):
            yield adjacency


def test_the_repair_matches_the_plain_one_on_every_chordal_graph():
    rng = np.random.default_rng(3)
    n_graphs = 0
    for k in (4, 5):
        for adjacency in _chordal_graphs(k):
            z = rng.normal(size=(400, k))
            p = gw._weighted_sparsemax(tf.constant(z), 1.0).numpy()
            got = lk._repair_function(adjacency)(tf.constant(p)).numpy()
            want = _numpy_repair(p, list(range(k)), adjacency)
            np.testing.assert_allclose(got, want, atol=1e-12)
            # every composition left has parts that all touch
            for row in got[:50]:
                support = np.flatnonzero(row > 1e-12)
                assert gc._clique(adjacency, list(support))
            n_graphs += 1
    assert n_graphs == 576


def _built_likelihood(name, proportions=None):
    g = graph(*NAMED[name])
    spec = built(g, proportions)
    lik = lk.CategoryMapIndicator(spec)
    k = len(lik.labels)
    weights = np.ones(k) / k if proportions is None else proportions
    geoml.set_seed(11)
    lik.initialize(np.eye(k), weights=np.asarray(weights, float))
    return g, lik


@pytest.mark.parametrize("name", ["paw", "star", "ring of four",
                                  "ring of five", "house", "wheel"])
def test_no_forbidden_pair_between_close_latent_values(name):
    g, lik = _built_likelihood(name)
    rng = np.random.default_rng(4)
    n = 50_000
    f = rng.normal(size=(n, lik.size))
    step = rng.normal(size=f.shape)
    step /= np.linalg.norm(step, axis=1, keepdims=True)
    pair = np.stack([f, f + 1e-3 * step], axis=2)
    draws = lik._category_draws(tf.constant(pair)).numpy()
    first, second = draws[:, :, 0].argmax(1), draws[:, :, 1].argmax(1)
    allowed = set(map(frozenset, g.contacts))
    moved = first != second
    seen = {frozenset((lik.labels[a], lik.labels[b]))
            for a, b in zip(first[moved], second[moved])}
    assert seen <= allowed
    assert moved.sum() > 0


@pytest.mark.parametrize("name", ["star", "ring of four", "house"])
def test_simplex_probabilities_sum_to_one(name):
    _, lik = _built_likelihood(name)
    rng = np.random.default_rng(5)
    mu = rng.normal(scale=2.0, size=(300, lik.size))
    var = rng.uniform(1e-4, 3.0, size=(300, lik.size))
    p = _probabilities(lik, mu, var)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-10)
    with tf.GradientTape() as tape:
        m = tf.constant(mu)
        tape.watch(m)
        total = lik.log_lik(m, tf.constant(var),
                            tf.constant(np.eye(len(lik.labels))[
                                rng.integers(0, len(lik.labels), 300)]),
                            tf.ones((300, len(lik.labels)), tf.float64))
    variables = [m] + [p.variable for p in lik._all_parameters
                       if not p.fixed]
    gradients = tape.gradient(total, variables)
    assert all(np.all(np.isfinite(gr.numpy())) for gr in gradients)


def test_the_complete_graph_with_the_identity_is_the_largest_rule():
    spec = {"kind": "simplex", "latents": 4, "groups": list("ABCD"),
            "contacts": [list(p) for p in itertools.combinations(range(4),
                                                                  2)]}
    lik = lk.CategoryMapIndicator(spec)
    lik.parameters["branch_0_weights"].set_value(np.eye(4))
    lik.parameters["branch_0_offsets"].set_value(np.zeros(4))
    f = np.random.default_rng(6).normal(size=(2000, 4))
    draws = lik._category_draws(tf.constant(f[:, :, None])).numpy()[:, :, 0]
    np.testing.assert_array_equal(draws.argmax(1), f.argmax(1))


def test_sobol_far_shares_match_the_hard_rule():
    rng = np.random.default_rng(7)
    for name in ["paw", "star", "ring of four"]:
        g = graph(*NAMED[name])
        spec = {"kind": "simplex", "latents": 2,
                "groups": list(g.labels),
                "contacts": [[g.labels.index(a), g.labels.index(b)]
                             for a, b in g.contacts]}
        if not g.is_chordal():
            spec = built(g)
            if spec["kind"] != "simplex":
                continue
        lik = lk.CategoryMapIndicator(spec)
        info = lik._branches[0]
        for _ in range(20):
            weights = rng.normal(size=(2, info["n"]))
            offsets = rng.normal(scale=0.5, size=info["n"])
            lik.parameters["branch_0_weights"].set_value(weights)
            soft = lik._far_shares(0, tf.constant(offsets)).numpy()
            f = rng.normal(size=(200_000, 2))
            hard = np.bincount(
                np.argmax(lik._units(0, tf.constant(f), weights, offsets),
                          axis=1), minlength=info["n"]) / len(f)
            hard = hard @ info["to_distinct"]
            assert np.abs(soft - hard).max() < 0.01


# how far, in latent standard deviations, the 64-point quadrature mean may
# sit from the exact expectation of a category's field
MEAN_TOLERANCE = 0.05

MIXED = {"kind": "simplex", "latents": 2,
         "groups": ["A", "B", {"kind": "threshold", "groups": ["C", "D"]}],
         "contacts": [[0, 1], [1, 2]]}
NESTED = {"kind": "threshold",
          "groups": ["A", {"kind": "simplex", "latents": 2,
                           "groups": ["B", "C", "D"],
                           "contacts": [[0, 1], [1, 2]]}]}


@pytest.mark.parametrize("spec", [MIXED, NESTED], ids=["mixed", "nested"])
def test_mixed_maps_sum_to_one_and_keep_their_contacts(spec):
    lik = lk.CategoryMapIndicator(spec)
    geoml.set_seed(3)
    lik.initialize(np.eye(4), weights=np.array([0.28, 0.16, 0.36, 0.2]))
    rng = np.random.default_rng(1)
    mu = rng.normal(scale=2.0, size=(300, lik.size))
    var = rng.uniform(1e-4, 3.0, size=(300, lik.size))
    np.testing.assert_allclose(_probabilities(lik, mu, var).sum(1), 1.0,
                               atol=1e-10)
    allowed = gc.map_contacts(spec)
    f = rng.normal(size=(100_000, lik.size))
    step = rng.normal(size=f.shape)
    step /= np.linalg.norm(step, axis=1, keepdims=True)
    draws = lik._category_draws(
        tf.constant(np.stack([f, f + 1e-2 * step], 2))).numpy()
    first, second = draws[:, :, 0].argmax(1), draws[:, :, 1].argmax(1)
    moved = first != second
    seen = {frozenset((lik.labels[a], lik.labels[b]))
            for a, b in zip(first[moved], second[moved])}
    assert seen <= allowed
    assert len(seen) == len(allowed)


def test_a_category_averages_the_latents_along_its_path():
    lik = lk.CategoryMapIndicator(MIXED)
    # the simplex branch reads latents 0 and 1, the threshold under it 2
    var = lik._category_variance(tf.constant([[0.2, 0.4, 0.9]])).numpy()
    np.testing.assert_allclose(var[0], [0.3, 0.3, 0.5, 0.5], atol=1e-15)


@pytest.mark.parametrize("fractions", [False, True],
                         ids=["rock", "fractions"])
@pytest.mark.parametrize("spec", [MIXED, NESTED], ids=["mixed", "nested"])
def test_uncertainty_and_variance_are_read_off_the_moments(spec, fractions):
    lik = lk.CategoryMapIndicator(spec)
    lik._fractions = fractions
    geoml.set_seed(3)
    lik.initialize(np.eye(4), weights=np.array([0.28, 0.16, 0.36, 0.2]))
    rng = np.random.default_rng(4)
    n = 200
    mu = tf.constant(rng.normal(scale=2.0, size=(n, lik.size)))
    var = tf.constant(rng.uniform(0.0, 3.0, size=(n, lik.size)))
    explained = tf.constant(rng.uniform(0.0, 1.0, size=(n, lik.size)))

    def predicted(n_sim, seed):
        sims = np.random.default_rng(seed).normal(size=(n, lik.size, n_sim))
        return lik.predict(mu, var, tf.constant(sims), explained)

    first, second = predicted(5, 0), predicted(200, 1)
    few, many = first["uncertainty"].numpy(), second["uncertainty"].numpy()
    # nothing of the realizations reaches it
    np.testing.assert_array_equal(few, many)
    if not fractions:
        # nor the variance, the one the uncertainty weighs, per category
        np.testing.assert_array_equal(first["variance"].numpy(),
                                      second["variance"].numpy())
        np.testing.assert_array_equal(
            first["variance"].numpy(), lik._category_variance(var).numpy())
        # nor the mean
        np.testing.assert_array_equal(first["mean"].numpy(),
                                      second["mean"].numpy())
    # variances up to three, past the prior's one, still read at most one
    assert np.all((few >= 0.0) & (few <= 1.0))
    # and it is the entropy weighed by the probability-weighted variance
    p = np.exp(lik._category_log_probabilities(mu, var).numpy())
    p /= p.sum(axis=1, keepdims=True)
    entropy = np.maximum(-np.sum(p * np.log(p + 1e-6), axis=1) / np.log(4),
                         0.0)
    category_var = lik._category_variance(var).numpy()
    np.testing.assert_allclose(
        few, np.sqrt(np.sum(category_var * p, axis=1) * entropy),
        rtol=1e-10)


@pytest.mark.parametrize("spec", [MIXED, NESTED], ids=["mixed", "nested"])
def test_the_mean_is_the_expectation_of_the_realizations(spec):
    """The quadrature mean against the average of the field over many
    realizations drawn from the same moments."""
    lik = lk.CategoryMapIndicator(spec)
    geoml.set_seed(3)
    lik.initialize(np.eye(4), weights=np.array([0.28, 0.16, 0.36, 0.2]))
    rng = np.random.default_rng(5)
    n, n_sim = 50, 20000
    mu = rng.normal(scale=1.5, size=(n, lik.size))
    var = rng.uniform(0.05, 1.5, size=(n, lik.size))
    sims = mu[:, :, None] + np.sqrt(var)[:, :, None] \
        * rng.normal(size=(n, lik.size, n_sim))
    want = lik._category_draws(tf.constant(sims)).numpy().mean(axis=2)
    got = lik._category_mean(tf.constant(mu), tf.constant(var)).numpy()
    scale = np.sqrt(var.max(axis=1, keepdims=True))
    assert np.max(np.abs(got - want) / scale) < MEAN_TOLERANCE


def test_the_mean_of_a_threshold_branch_has_its_closed_form():
    """One threshold branch: a middle category's field is
    `min(f - a, b - f) = (b - a) / 2 - |f - c|`, whose expectation under
    a Gaussian is known, and an end category's is linear."""
    from scipy.stats import norm

    lik = lk.CategoryMapIndicator(THRESHOLD_MAPS["path"])
    geoml.set_seed(3)
    lik.initialize(np.eye(4), weights=np.array([0.28, 0.16, 0.36, 0.2]))
    bounds = lik._thresholds(0).numpy()
    rng = np.random.default_rng(6)
    mu = rng.normal(scale=1.5, size=(200, 1))
    sd = np.sqrt(rng.uniform(0.05, 1.5, size=(200, 1)))
    got = lik._category_mean(tf.constant(mu), tf.constant(sd ** 2)).numpy()

    def absolute(c):
        d = mu[:, 0] - c
        s = sd[:, 0]
        return s * np.sqrt(2 / np.pi) * np.exp(-d ** 2 / (2 * s ** 2)) \
            + d * (1 - 2 * norm.cdf(-d / s))

    want = np.stack(
        [bounds[0] - mu[:, 0]]
        + [(b - a) / 2 - absolute((a + b) / 2)
           for a, b in zip(bounds[:-1], bounds[1:])]
        + [mu[:, 0] - bounds[-1]], axis=1)
    order = [lik.labels.index(label) for label in "ABCD"]
    assert np.max(np.abs(got[:, order] - want) / sd) < MEAN_TOLERANCE


# ----------------------------------------------------------------------
# the figure
# ----------------------------------------------------------------------
def test_the_layout_keeps_nodes_apart_and_marks_dropped_pairs():
    import geoml.plots.prepare as prep

    counts = np.array([[0, 8, 0, 0], [8, 0, 6, 2], [0, 6, 0, 5],
                       [0, 2, 5, 0]])
    g = gc.ContactGraph(list("ABCD"), [("A", "B"), ("B", "C"), ("C", "D")],
                        counts=counts, proportions=[0.4, 0.3, 0.2, 0.1])
    layout = prep.contact_graph(g, min_count=3)
    xy = layout["xy"]
    gaps = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    assert gaps[~np.eye(4, dtype=bool)].min() > 1.0
    edges = {(i, j): (count, kept) for i, j, count, kept in layout["edges"]}
    assert edges == {(0, 1): (8, True), (1, 2): (6, True),
                     (2, 3): (5, True), (1, 3): (2, False)}
    np.testing.assert_allclose(layout["size"], [0.4, 0.3, 0.2, 0.1])
    # a path is laid out in its order round the circle: neighbours adjacent
    order = np.argsort(np.arctan2(xy[:, 1], xy[:, 0]))
    position = np.empty(4, int)
    position[order] = np.arange(4)
    steps = {abs(position[i] - position[j]) % 4 for i, j in
             [(0, 1), (1, 2), (2, 3)]}
    assert steps <= {1, 3}


def test_the_graph_draws_on_both_backends():
    import matplotlib
    matplotlib.use("Agg")

    g = graph(*NAMED["paw"])
    figure = g.plot()
    assert figure.axes[0].get_title("left").startswith("contact graph: 4")
    plotly = g.plot(backend="plotly")
    assert sum(len(t.x) == 2 for t in plotly.data) == len(g.contacts)
    with pytest.raises(ValueError, match="backend"):
        g.plot(backend="bokeh")


# --------------------------------------------------------------------------- #
# priority: the hierarchical indicator's rule as a chain of threshold branches
# --------------------------------------------------------------------------- #
def _depths(spec, depth=1, out=None):
    """Each category's shallowest leaf: the number of branches above it."""
    out = {} if out is None else out
    for group in spec["groups"]:
        if isinstance(group, str):
            out[group] = min(out.get(group, depth), depth)
        else:
            _depths(group, depth + 1, out)
    return out


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_a_priority_map_is_a_chain_meeting_every_contact(k):
    labels = list(L[:k])
    spec = gc.priority_map(labels)
    gc.check_map(spec, labels)
    assert gc.map_contacts(spec) == set(
        map(frozenset, itertools.combinations(labels, 2)))
    assert gc.map_latents(spec) == k - 1
    # the highest priority alone at the root, the lowest two innermost
    assert _depths(spec) == {label: min(k - i, k - 1)
                             for i, label in enumerate(labels)}


def test_a_priority_map_nests_the_lowest_priority_innermost():
    assert gc.priority_map(["A", "B", "C", "D"]) == {
        "kind": "threshold", "groups": [
            {"kind": "threshold", "groups": [
                {"kind": "threshold", "groups": ["A", "B"]}, "C"]}, "D"]}


def test_a_priority_map_takes_at_least_two_distinct_categories():
    with pytest.raises(ValueError, match="two"):
        gc.priority_map(["A"])
    with pytest.raises(ValueError, match="once"):
        gc.priority_map(["A", "B", "A"])


def test_a_priority_map_realizes_the_hierarchical_rule():
    """With every node cut at zero, the chain puts each realization's ground
    where the hierarchical indicator does: a category wherever its draw is
    positive and every higher one's negative, the lowest taking the rest,
    whatever its own draw."""
    labels = ["A", "B", "C", "D"]
    lik = _initialized(gc.priority_map(labels), [1 / 8, 1 / 8, 1 / 4, 1 / 2])
    for number in range(3):
        np.testing.assert_allclose(lik._thresholds(number).numpy(), [0.0],
                                   atol=1e-12)
    draws = np.random.default_rng(20261218).normal(size=(100_000, 3, 1))
    chain = lik._category_draws(tf.constant(draws)).numpy()[:, :, 0]
    # the map's latents run root first, so its column j is the draw of the
    # category j places below the highest; the lowest one's own draw, which
    # neither rule reads, is drawn at random
    upper = draws[:, ::-1, :]
    lowest = np.random.default_rng(20261219).normal(size=upper[:, :1].shape)
    hierarchical = lk.HierarchicalGaussianIndicator(4)._category_draws(
        tf.constant(np.concatenate([lowest, upper], axis=1))).numpy()[:, :, 0]
    np.testing.assert_array_equal(chain.argmax(axis=1),
                                  hierarchical.argmax(axis=1))
    assert (hierarchical.max(axis=1) > 0).all()


def test_a_priority_maps_probabilities_sum_to_one():
    spec = gc.priority_map(list("ABCDE"))
    lik = _initialized(spec, [0.1, 0.15, 0.2, 0.25, 0.3])
    rng = np.random.default_rng(3)
    mu = rng.normal(size=(500, lik.size))
    var = rng.uniform(0.01, 2.0, size=(500, lik.size))
    np.testing.assert_allclose(_probabilities(lik, mu, var).sum(axis=1), 1.0,
                               atol=1e-12)


@pytest.mark.parametrize("k", [3, 4, 5])
def test_an_order_makes_a_complete_graph_its_priority_map(k):
    labels = list(L[:k])
    g = gc.ContactGraph(labels, list(itertools.combinations(labels, 2)))
    for order in (labels, labels[::-1], labels[1:] + labels[:1]):
        assert g.category_map(order=order) == gc.priority_map(order)


def test_an_order_is_every_category_once():
    g = graph(*NAMED["K4"])
    with pytest.raises(ValueError, match="order"):
        g.category_map(order=["A", "B", "C"])
    with pytest.raises(ValueError, match="order"):
        g.category_map(order=["A", "B", "C", "E"])


@pytest.mark.parametrize("name", sorted(NAMED))
def test_an_order_keeps_the_contacts_repeats_and_latents(name):
    """The order only chooses among rules the builder finds equally good."""
    g = graph(*NAMED[name])
    plain = built(g)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ordered = g.category_map(order=list(reversed(g.labels)))
    assert gc.map_contacts(ordered) == gc.map_contacts(plain)
    assert len(gc._leaves(ordered)) == len(gc._leaves(plain))
    assert gc.map_latents(ordered) == gc.map_latents(plain)


def _order_score(spec, order):
    return gc._order_score(spec, list(order), {i: i for i in range(len(order))})


def test_an_order_chooses_among_the_rules_of_one_search():
    """A graph with no modules to arrange is one box-rule search; the order
    still finds the rule nesting its old categories deeper. Here the
    builder used to keep B at the root beside D and E, older than the three
    below it."""
    labels = list("ABCDEF")
    g = gc.ContactGraph(labels, ["AC", "AE", "AF", "BE", "CE", "DE", "EF"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ordered = g.category_map(order=labels)
    other = {"kind": "threshold", "groups": [
        "D", "E", {"kind": "threshold",
                   "groups": ["B", "E", "C", "A", "F"]}]}
    gc.check_map(other, labels)
    assert gc.map_contacts(other) == set(map(frozenset, g.contacts))
    assert len(gc._leaves(ordered)) == len(gc._leaves(other))
    assert gc.map_latents(ordered) == gc.map_latents(other)
    assert _order_score(ordered, labels) >= _order_score(other, labels)


def test_an_order_never_nests_worse_than_the_plain_map():
    rng = np.random.default_rng(20261218)
    done = 0
    while done < 8:
        pairs = list(itertools.combinations(range(6), 2))
        edges = [p for p in pairs if rng.random() < 0.45]
        adjacency = np.zeros((6, 6), dtype=bool)
        for i, j in edges:
            adjacency[i, j] = adjacency[j, i] = True
        if not gc._connected(adjacency, range(6)):
            continue
        g = gc.ContactGraph(list(L[:6]), [(L[i], L[j]) for i, j in edges])
        plain = built(g)
        for order in (g.labels, g.labels[::-1]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ordered = g.category_map(order=order)
            assert gc.map_contacts(ordered) == gc.map_contacts(plain)
            assert len(gc._leaves(ordered)) == len(gc._leaves(plain))
            assert gc.map_latents(ordered) == gc.map_latents(plain)
            assert _order_score(ordered, order) >= _order_score(plain, order)
        done += 1
