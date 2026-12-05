"""Tests for contact graphs and the category maps built from them.

Structural: no model is trained here. The builder is checked the way the
research note checked its rules: on named graphs (paths, the paw, stars,
rings), and on every connected graph of three to five categories, the built
map's contacts must be exactly the graph's.
"""
import itertools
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


@pytest.mark.parametrize("name", ["star", "ring of four"])
def test_a_star_and_a_ring_need_a_simplex_branch(name):
    assert "simplex" in kinds(built(graph(*NAMED[name])))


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


def test_a_star_is_one_simplex_branch_without_repetition():
    spec = built(graph(*NAMED["star"]))
    assert spec["kind"] == "simplex" and spec["latents"] == 2
    assert sorted(spec["groups"]) == list("ABCD")


def test_a_module_becomes_a_nested_branch():
    # B touches A, E, C, D; C touches D: the root is a star over A, B, E and
    # the package {C, D}, which a threshold branch inside it divides
    g = gc.ContactGraph(list("ABCDE"), ["AB", "BE", "BC", "BD", "CD"])
    spec = built(g)
    assert spec["kind"] == "simplex"
    inner = [x for x in spec["groups"] if isinstance(x, dict)]
    assert len(inner) == 1 and inner[0]["kind"] == "threshold"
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
    rng = np.random.default_rng(20261205)
    done = 0
    while done < 60:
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


def _initialized(spec, proportions):
    lik = lk.CategoryMapIndicator(spec)
    lik.initialize(np.eye(len(lik.labels)), weights=np.asarray(proportions))
    return lik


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


def test_the_data_term_is_the_cross_entropy():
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
    want = np.sum((y * log_p).sum(axis=1) * has_value.mean(axis=1))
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
    lik = lk.CategoryMapIndicator(THRESHOLD_MAPS["paw"])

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
