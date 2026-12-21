"""What the categorical likelihoods report as a category's probability, and
what their training scores.

Each reports the probability of the rule its realizations are read by, and
training scores the observed category's log of that same probability; a
contact -- half of each of two categories -- is scored as the probability
that the location lies within latent distance `tol` of both categories'
regions (plan 2026-12-19, Part D). Before 0.12.4 the indicators scored each
category's column on its own, and the categorical one reported a softmax of
a product that was not its rule's probability.
"""
import itertools

import numpy as np
import pytest
import tensorflow as tf
from scipy import integrate
from scipy.special import log_ndtr
from scipy.stats import norm

import geoml
import geoml.data.contacts as gc
import geoml.likelihood as lk


def _predicted(mu, sd, **kwargs):
    mu = tf.constant(mu, tf.float64)
    var = tf.constant(np.asarray(sd) ** 2, tf.float64)
    sims = tf.zeros(mu.shape + [5], tf.float64)
    return lk.CategoricalGaussianIndicator(
        mu.shape[1], **kwargs).predict(mu, var, sims, var)


def test_the_more_uncertain_category_gets_no_credit_for_it():
    """Category 0 stands further above zero in its own units than category 1,
    and category 1 has twice its standard deviation. The density's `log(sd)`
    handed the location to category 1."""
    out = _predicted([[0.05, -0.1]], [[0.5, 1.0]])
    assert np.argmax(out["probability"], axis=1)[0] == 0
    assert float(out["indicators"][0, 0]) > 0.0


@pytest.mark.parametrize("sd", [0.2, 1.0])
def test_a_clear_call_reads_as_one(sd):
    """Both columns several standard deviations the right way: the density's
    term cancelled the evidence of the column saying no."""
    out = _predicted([[3 * sd, -3 * sd]], [[sd, sd]])
    assert float(out["probability"][0, 0]) > 0.9999


# --------------------------------------------------------------------------- #
# the hierarchical indicator: the lowest category takes what no later one
# claims
# --------------------------------------------------------------------------- #
def _hierarchical_rows(seed=20261219, n=12, k=4):
    rng = np.random.default_rng(seed)
    mu = rng.normal(0.0, 1.5, size=(n, k))
    sd = rng.uniform(0.3, 1.5, size=(n, k))
    # the points the gap was measured at, the last all three well below zero
    mu[:3, :3] = [[0.0, 0.0, 0.0], [1.0, -1.0, 0.5], [-2.0, -1.0, -1.5]]
    return mu, sd


def _hierarchical_predicted(mu, sd, sims):
    var = np.asarray(sd) ** 2
    return lk.HierarchicalGaussianIndicator(mu.shape[1]).predict(
        tf.constant(mu), tf.constant(var), tf.constant(sims),
        tf.constant(var))


def test_every_hierarchical_realization_holds_one_category():
    """Each realization puts exactly one category at every location: where
    every later draw is negative, the lowest category, whatever its own
    draw -- which the rule used to leave to none."""
    rng = np.random.default_rng(5)
    draws = rng.normal(-0.5, 1.0, size=(2000, 4, 3))
    fields = lk.HierarchicalGaussianIndicator(4)._category_draws(
        tf.constant(draws)).numpy()
    assert ((fields > 0).sum(axis=1) == 1).all()
    winner = fields.argmax(axis=1)
    later = draws[:, 1:, :]
    lowest = (later < 0).all(axis=1)
    assert (winner[lowest] == 0).all()
    assert (winner[~lowest] > 0).all()


def test_the_hierarchical_probabilities_are_the_rules_own():
    """P(k) = P(z_k > 0) * prod_{j > k} P(z_j < 0) for every category but
    the lowest, which takes P(every later z < 0): the K terms add up to one."""
    mu, sd = _hierarchical_rows()
    out = _hierarchical_predicted(mu, sd, np.zeros(mu.shape + (3,)))
    prob = np.asarray(out["probability"])
    positive = np.exp(log_ndtr(mu / sd))
    negative = np.exp(log_ndtr(-mu / sd))
    expected = np.empty_like(mu)
    for k in range(mu.shape[1]):
        later = np.prod(negative[:, k + 1:], axis=1)
        expected[:, k] = later if k == 0 else positive[:, k] * later
    np.testing.assert_allclose(prob.sum(axis=1), 1.0, atol=1e-12)
    # the latent sd carries the likelihood's jitter of 1e-6 in variance
    np.testing.assert_allclose(prob, expected, atol=1e-6)


def test_the_hierarchical_probabilities_are_the_realizations_shares():
    """The reported probability is the share of the realizations each
    category holds, to Monte Carlo error. Before, a softmax over a product
    that took the categories as independent reported 0.957 for a category
    its realizations held 0.822 of the time."""
    mu, sd = _hierarchical_rows()
    n_sim = 40_000
    sims = mu[:, :, None] + sd[:, :, None] * np.random.default_rng(
        7).standard_normal(mu.shape + (n_sim,))
    out = _hierarchical_predicted(mu, sd, sims)
    prob = np.asarray(out["probability"])
    fields = lk.HierarchicalGaussianIndicator(mu.shape[1])._category_draws(
        tf.constant(sims)).numpy()
    shares = np.stack([(fields.argmax(axis=1) == k).mean(axis=1)
                       for k in range(mu.shape[1])], axis=1)
    error = np.sqrt(prob * (1 - prob) / n_sim) + 1e-9
    assert (np.abs(shares - prob) < 4.5 * error).all()


def test_a_mesh_sets_priority_rule_is_the_likelihoods():
    """The mesh set's numpy twin reads the draws the same way, the gap
    included, so a priority set's bodies cover the ground."""
    from geoml.data.meshsets import _category_fields
    draws = np.random.default_rng(11).normal(-0.5, 1.0, size=(500, 4))
    fields = _category_fields(draws, "priority")
    assert ((fields > 0).sum(axis=1) == 1).all()
    np.testing.assert_allclose(
        fields, lk.HierarchicalGaussianIndicator(4)._category_draws(
            tf.constant(draws[:, :, None])).numpy()[:, :, 0])


# --------------------------------------------------------------------------- #
# one route: training scores the label by the probability `predict` reports
# --------------------------------------------------------------------------- #
def _largest_reference(mu, sd):
    """(n, k): P(z_k is the largest) for independent normal latents, by
    adaptive quadrature over z_k, written apart from the package."""
    n, k = mu.shape
    out = np.zeros([n, k])
    for i in range(n):
        for c in range(k):
            def density(t, i=i, c=c):
                others = [norm.cdf((t - mu[i, j]) / sd[i, j])
                          for j in range(k) if j != c]
                return norm.pdf(t, mu[i, c], sd[i, c]) * np.prod(others)
            out[i, c] = integrate.quad(density, -np.inf, np.inf,
                                       epsabs=1e-12, epsrel=1e-10)[0]
    return out


def _categorical_rows(seed=20261220, n=10, k=4):
    rng = np.random.default_rng(seed)
    mu = rng.normal(0.0, 1.5, size=(n, k))
    sd = rng.uniform(0.3, 1.5, size=(n, k))
    return mu, sd


def test_the_categorical_probabilities_are_the_rules_own():
    """A category holds a location where its draw is the largest, the
    latents independent: the reported probability is that rule's, by
    quadrature against adaptive integration, and adds up to one."""
    mu, sd = _categorical_rows()
    prob = _predicted(mu, sd)["probability"].numpy()
    np.testing.assert_allclose(prob.sum(axis=1), 1.0, atol=1e-10)
    np.testing.assert_allclose(prob, _largest_reference(mu, sd), atol=1e-6)


def test_the_categorical_probabilities_are_the_realizations_shares():
    """The share of realizations a category holds by the largest-draw rule,
    against the reported probability, within 4.5 standard errors."""
    mu, sd = _categorical_rows(n=6)
    n_sim = 40_000
    rng = np.random.default_rng(1)
    sims = mu[:, :, None] + sd[:, :, None] * rng.normal(
        size=mu.shape + (n_sim,))
    held = np.stack([(sims.argmax(axis=1) == c).mean(axis=1)
                     for c in range(mu.shape[1])], axis=1)
    prob = _predicted(mu, sd)["probability"].numpy()
    se = np.sqrt(prob * (1 - prob) / n_sim) + 1e-12
    assert np.max(np.abs(held - prob) / se) < 4.5


def _three_categories():
    contacts = gc
    return [
        lambda: lk.CategoricalGaussianIndicator(3),
        lambda: lk.HierarchicalGaussianIndicator(3),
        lambda: lk.CategoryMapIndicator(
            contacts.priority_map(["A", "B", "C"])),
    ]


@pytest.mark.parametrize("build", _three_categories(),
                         ids=["categorical", "hierarchical", "map"])
def test_training_scores_the_label_by_the_reported_probability(build):
    """A row holding one category scores the log of the probability the
    likelihood reports for it there: training and prediction read one
    rule, by one route."""
    likelihood = build()
    rng = np.random.default_rng(3)
    n = 9
    mu = tf.constant(rng.normal(0.0, 1.2, size=(n, likelihood.size)))
    var = tf.constant(rng.uniform(0.1, 1.5, size=(n, likelihood.size)))
    label = rng.integers(0, 3, size=n)
    y = tf.constant(np.eye(3)[label])
    has_value = tf.ones([n, 3], tf.float64)
    sims = tf.zeros([n, likelihood.size, 3], tf.float64)
    prob = likelihood.predict(mu, var, sims, var)["probability"].numpy()
    for row in range(n):
        got = float(likelihood.log_lik(mu[row:row + 1], var[row:row + 1],
                                       y[row:row + 1],
                                       has_value[row:row + 1]))
        np.testing.assert_allclose(got, np.log(prob[row, label[row]]),
                                   rtol=1e-6, atol=1e-6)


def _columns_reference(hierarchical, mu, sd, y, tol=1e-3):
    """The per-column score every indicator trained on before 0.12.4,
    written out: each column's sign, through the old priority loop for the
    hierarchical one."""
    s = np.sqrt(sd ** 2 + 1e-6)
    neg = norm.cdf((-tol - mu) / s)
    pos = norm.sf((tol - mu) / s)
    if hierarchical:
        neg, pos = list(neg.T), list(pos.T)
        for i in range(1, mu.shape[1]):
            for j in range(i):
                neg[j], pos[j] = neg[j] * neg[i] + pos[i], pos[j] * neg[i]
        neg, pos = np.stack(neg, 1), np.stack(pos, 1)
        return np.sum(np.where(y > 0.5, np.log(pos + 1e-6),
                               np.log(neg + 1e-6)))
    return np.sum(np.where(y > 0.5, np.log(pos), np.log(neg)))


@pytest.mark.parametrize("cls", [lk.CategoricalGaussianIndicator,
                                 lk.HierarchicalGaussianIndicator])
def test_per_column_scoring_is_kept_on_request(cls):
    """`scoring="columns"` scores each category's indicator on its own, as
    every indicator did before 0.12.4."""
    rng = np.random.default_rng(5)
    mu = rng.normal(0.0, 1.0, size=(6, 3))
    sd = rng.uniform(0.3, 1.2, size=(6, 3))
    y = np.eye(3)[rng.integers(0, 3, size=6)]
    got = float(cls(3, scoring="columns").log_lik(
        tf.constant(mu), tf.constant(sd ** 2), tf.constant(y),
        tf.ones([6, 3], tf.float64)))
    reference = _columns_reference(
        cls is lk.HierarchicalGaussianIndicator, mu, sd, y)
    np.testing.assert_allclose(got, reference, rtol=1e-10)


@pytest.mark.parametrize("cls", [lk.CategoricalGaussianIndicator,
                                 lk.HierarchicalGaussianIndicator])
def test_a_save_made_before_label_scoring_keeps_per_column(cls):
    """A save that does not name `scoring` was made when the indicators
    scored each column on its own, and opens that way; a new one scores the
    label."""
    assert cls(3).scoring == "label"
    assert cls._CHANGED_DEFAULTS.get("scoring") == "columns"


# --------------------------------------------------------------------------- #
# a contact read as a band
# --------------------------------------------------------------------------- #
def _rows(seed, n, k):
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.2, size=(n, k)), rng.uniform(0.2, 1.3, (n, k))


def _contact(likelihood, mu, var, a, b):
    """One row's contact score, through `log_lik`: a row holding half of
    `a` and half of `b`."""
    y = np.zeros(len(likelihood.labels)
                 if isinstance(likelihood, lk.CategoryMapIndicator)
                 else likelihood.size)
    y[a] = y[b] = 0.5
    return float(likelihood.log_lik(
        tf.constant(mu[None, :]), tf.constant(var[None, :]),
        tf.constant(y[None, :]), tf.ones([1, len(y)], tf.float64)))


def test_a_categorical_contact_is_the_band_between_the_two_largest():
    """2 sqrt(2) tol times the density of a tie between the two on top, by
    adaptive integration written apart."""
    mu, sd = _rows(11, 6, 4)
    tol = 1e-3
    likelihood = lk.CategoricalGaussianIndicator(4, tol=tol)
    for row in range(6):
        for a, b in ((0, 1), (2, 3), (1, 3)):
            m, s = mu[row], np.sqrt(sd[row] ** 2 + 1e-6)

            def density(t):
                rest = [norm.cdf((t - m[j]) / s[j]) for j in range(4)
                        if j not in (a, b)]
                return norm.pdf(t, m[a], s[a]) * norm.pdf(t, m[b], s[b]) \
                    * np.prod(rest)
            lo, hi = m.min() - 8 * s.max(), m.max() + 8 * s.max()
            points = np.sort(np.concatenate([m - 2 * s, m, m + 2 * s]))
            tie = integrate.quad(density, lo, hi, points=points,
                                 epsabs=1e-14, epsrel=1e-10, limit=400)[0]
            np.testing.assert_allclose(
                _contact(likelihood, mu[row], sd[row] ** 2, a, b),
                np.log(2 * np.sqrt(2) * tol * tie), rtol=1e-6)


def test_a_hierarchical_contact_is_the_band_about_the_later_category():
    """The later category within tol of zero, every category after it and
    between the two negative, the earlier positive unless it is the
    first."""
    mu, sd = _rows(12, 5, 4)
    tol = 1e-3
    likelihood = lk.HierarchicalGaussianIndicator(4, tol=tol)
    for row in range(5):
        m, s = mu[row], np.sqrt(sd[row] ** 2 + 1e-6)
        for a, b in itertools.combinations(range(4), 2):
            early, late = a, b
            p = norm.cdf((tol - m[late]) / s[late]) \
                - norm.cdf((-tol - m[late]) / s[late])
            for j in range(4):
                if j > late or early < j < late:
                    p *= norm.cdf(-m[j] / s[j])
            if early > 0:
                p *= norm.cdf(m[early] / s[early])
            np.testing.assert_allclose(
                _contact(likelihood, m, sd[row] ** 2, a, b), np.log(p),
                rtol=1e-6)


_REPEATED = {"kind": "threshold", "groups": [
    "C", {"kind": "threshold", "groups": ["A", "B"]}, "D", "B"]}


def _map_band_apart(likelihood, m, s, a, b, tol):
    """The band between two categories of a threshold tree, written apart:
    over every pair of their leaves that part at touching groups, the band
    about the threshold where they part times every other interval either
    path crosses."""
    def interval(k, g):
        t = np.concatenate([[-np.inf],
                            likelihood._thresholds(k).numpy(), [np.inf]])
        c = likelihood._branches[k]["start"]
        return norm.cdf((t[g + 1] - m[c]) / s[c]) \
            - norm.cdf((t[g] - m[c]) / s[c])

    total = 0.0
    for la, pa in likelihood._leaves:
        for lb, pb in likelihood._leaves:
            if (la, lb) != (a, b):
                continue
            i = next(i for i, (x, y) in enumerate(zip(pa, pb)) if x != y)
            (k, ga), (_, gb) = pa[i], pb[i]
            if abs(ga - gb) != 1:
                continue
            t = likelihood._thresholds(k).numpy()[min(ga, gb)]
            c = likelihood._branches[k]["start"]
            term = norm.cdf((t + tol - m[c]) / s[c]) \
                - norm.cdf((t - tol - m[c]) / s[c])
            for kk, g in pa[:i] + pa[i + 1:] + pb[i + 1:]:
                term *= interval(kk, g)
            total += term
    return total


def test_a_category_maps_contact_is_its_band_in_closed_form():
    """On a threshold tree with a repeated category, the band against the
    formula written apart -- and that formula, at a coarse tol, against
    Monte Carlo of the definition: within tol of both regions."""
    likelihood = lk.CategoryMapIndicator(_REPEATED)
    labels = likelihood.labels
    rng = np.random.default_rng(13)
    m = rng.normal(0.0, 0.8, likelihood.size)
    s = rng.uniform(0.5, 1.2, likelihood.size)
    for a, b in gc.map_contacts(_REPEATED):
        a, b = sorted((a, b))
        got = _contact(likelihood, m, s ** 2, labels.index(a),
                       labels.index(b))
        np.testing.assert_allclose(
            got, np.log(_map_band_apart(likelihood, m, np.sqrt(s ** 2 + 1e-12),
                                        a, b, 1e-3)), rtol=1e-6)

    tol, n = 0.05, 400_000
    z = m + s * rng.normal(size=(n, likelihood.size))

    def distance(label):
        best = np.full(n, np.inf)
        for lab, path in likelihood._leaves:
            if lab != label:
                continue
            sq = np.zeros(n)
            for k, g in path:
                t = np.concatenate([[-np.inf],
                                    likelihood._thresholds(k).numpy(),
                                    [np.inf]])
                v = z[:, likelihood._branches[k]["start"]]
                sq += np.maximum(np.maximum(t[g] - v, v - t[g + 1]), 0) ** 2
            best = np.minimum(best, np.sqrt(sq))
        return best

    checked = 0
    for a, b in gc.map_contacts(_REPEATED):
        a, b = sorted((a, b))
        apart = _map_band_apart(likelihood, m, s, a, b, tol)
        if apart * n < 2000:
            continue   # too rare here for the draws to say
        checked += 1
        hit = np.mean((distance(a) < tol) & (distance(b) < tol))
        # the definition also counts the corners beside a threshold, a
        # share that shrinks with tol (docs/category-maps.md)
        assert abs(hit / apart - 1) < 0.08
    assert checked >= 3


def test_a_contact_the_map_keeps_apart_is_half_of_each_side():
    """C and D never touch in the map (groups 0 and 2 of its root): no band
    joins them, so the contact scores half of each side's log-probability,
    and binding the map to data that log one warns."""
    likelihood = lk.CategoryMapIndicator(_REPEATED)
    labels = likelihood.labels
    m = np.array([0.3, -0.2])
    v = np.array([0.5, 0.8])
    a, d = labels.index("C"), labels.index("D")
    log_prob = likelihood._category_log_probabilities(
        tf.constant(m[None, :]), tf.constant(v[None, :])).numpy()[0]
    np.testing.assert_allclose(_contact(likelihood, m, v, a, d),
                               0.5 * (log_prob[a] + log_prob[d]), rtol=1e-10)

    import pandas as pd
    data = geoml.data.PointData(
        pd.DataFrame({"X": [0.0, 1.0, 2.0], "Y": [0.0, 1.0, 2.0]}),
        ["X", "Y"])
    data.add_rock_type_variable("rock", labels=labels,
                                measurements_a=np.array(["C", "B", "A"]),
                                measurements_b=np.array(["D", "B", "A"]))
    with pytest.warns(UserWarning, match="C-D"):
        likelihood._bind(data.variables["rock"])


def test_a_map_saved_before_the_band_reads_contacts_as_halves():
    """`tol=None`, which a save made before 0.12.4 opens with, scores a
    contact as half of each side."""
    assert lk.CategoryMapIndicator._CHANGED_DEFAULTS["tol"] is None
    likelihood = lk.CategoryMapIndicator(_REPEATED, tol=None)
    labels = likelihood.labels
    m, v = np.array([0.3, -0.2]), np.array([0.5, 0.8])
    a, b = labels.index("A"), labels.index("B")
    log_prob = likelihood._category_log_probabilities(
        tf.constant(m[None, :]), tf.constant(v[None, :])).numpy()[0]
    np.testing.assert_allclose(_contact(likelihood, m, v, a, b),
                               0.5 * (log_prob[a] + log_prob[b]), rtol=1e-10)


# --------------------------------------------------------------------------- #
# a support (plan step 14)
# --------------------------------------------------------------------------- #
def _support(n, m, seed):
    from geoml.latent.inputs import _Support
    weights = np.random.default_rng(seed).uniform(0.2, 1.0, (n, m))
    weights /= weights.sum(axis=1, keepdims=True)
    return weights, _Support(tf.constant(np.zeros((n, m, 2))),
                             tf.constant(weights),
                             tf.constant(np.zeros((n, m))))


@pytest.mark.parametrize("cls", [lk.CategoricalGaussianIndicator,
                                 lk.HierarchicalGaussianIndicator])
def test_a_support_scores_its_points_probability_averaged(cls):
    """A row of one category scores the log of the weighted mean of its
    points' probabilities, a contact the log of the weighted mean of its
    points' bands."""
    n, m, k = 6, 4, 3
    likelihood = cls(k)
    assert likelihood._TAKES_SUPPORT and likelihood._SUPPORT_MOMENTS
    rng = np.random.default_rng(21)
    mu = rng.normal(0.0, 1.0, (n * m, k))
    var = rng.uniform(0.2, 1.0, (n * m, k))
    y = np.eye(k)[[0, 1, 2, 1, 0, 2]]
    y[4] = [0.5, 0.0, 0.5]
    has_value = np.ones((n, k))
    has_value[2] = 0.0
    weights, support = _support(n, m, 22)
    got = float(likelihood.log_lik(tf.constant(mu), tf.constant(var),
                                   tf.constant(y), tf.constant(has_value),
                                   support=support))

    point = np.exp(likelihood._category_log_probabilities(
        tf.constant(mu), tf.constant(var)).numpy()).reshape(n, m, k)
    mean = np.einsum("nm,nmk->nk", weights, point)
    row = np.log(mean[np.arange(n), np.argmax(y, axis=1)])
    band = np.exp(likelihood._contact_log_probabilities(
        tf.constant(mu[4 * m:5 * m]), tf.constant(var[4 * m:5 * m]),
        tf.constant([0] * m, tf.int64), tf.constant([2] * m, tf.int64)
    ).numpy())
    row[4] = np.log(np.sum(weights[4] * band))
    assert got == pytest.approx(np.sum(row * has_value.mean(axis=1)),
                                rel=1e-10)


@pytest.mark.parametrize("cls", [lk.CategoricalGaussianIndicator,
                                 lk.HierarchicalGaussianIndicator])
def test_per_column_scoring_reads_no_support(cls):
    """A support's points have no labels of their own, and the per-column
    score is not a probability to average: under it the model refuses a
    support, as before."""
    likelihood = cls(3, scoring="columns")
    assert not likelihood._TAKES_SUPPORT
    assert not likelihood._SUPPORT_MOMENTS


def test_an_ordered_support_averages_its_points_probability():
    """The ordered indicator's row score, a probability at each point,
    averaged over the support's points with their weights."""
    n, m = 5, 3
    likelihood = lk.OrderedGaussianIndicator(3)
    assert likelihood._TAKES_SUPPORT and likelihood._SUPPORT_MOMENTS
    rng = np.random.default_rng(23)
    mu = rng.normal(0.0, 0.5, (n * m, 1))
    var = rng.uniform(0.1, 0.5, (n * m, 1))
    y = np.array([[0.0], [1.0], [2.0], [0.5], [1.5]])
    has_value = np.ones((n, 1))
    weights, support = _support(n, m, 24)
    got = float(likelihood.log_lik(tf.constant(mu), tf.constant(var),
                                   tf.constant(y), tf.constant(has_value),
                                   support=support))
    point = np.array([[float(likelihood.log_lik(
        tf.constant(mu[i * m + j:i * m + j + 1]),
        tf.constant(var[i * m + j:i * m + j + 1]),
        tf.constant(y[i:i + 1]), tf.ones([1, 1], tf.float64)))
        for j in range(m)] for i in range(n)])
    want = np.sum(np.log(np.sum(weights * np.exp(point), axis=1)))
    assert got == pytest.approx(want, rel=1e-10)


# --------------------------------------------------------------------------- #
# what a prediction stores (plan step 15, proposal A)
# --------------------------------------------------------------------------- #
def _four():
    """Each categorical likelihood with three categories, and a fixed set of
    latent moments it reads."""
    return {
        "largest": lk.CategoricalGaussianIndicator(3),
        "priority": lk.HierarchicalGaussianIndicator(3),
        "ordered": lk.OrderedGaussianIndicator(2),
        "map": lk.CategoryMapIndicator(gc.priority_map(["A", "B", "C"])),
    }


def _predicted_at(likelihood, n_sim=20000, seed=31, n_splits=None, rows=4):
    rng = np.random.default_rng(seed)
    size = likelihood.size
    mu = tf.constant(rng.normal(0.0, 0.6, (rows, size)))
    var = tf.constant(rng.uniform(0.3, 0.9, (rows, size)))
    sims = mu[:, :, None] + tf.sqrt(var)[:, :, None] * tf.constant(
        rng.normal(size=(rows, size, n_sim)))
    out = likelihood.predict(mu, var, sims, var * 0.5, n_splits=n_splits)
    return {k: (v.numpy() if hasattr(v, "numpy") else v)
            for k, v in out.items()}


@pytest.mark.parametrize("name", ["largest", "priority", "ordered", "map"])
def test_every_realization_is_a_field_its_probability_counts(name):
    """The stored realizations are category fields: in each realization one
    category's is positive -- the one the rule puts there -- and the share
    of realizations each holds is the reported probability, for every
    categorical likelihood. Before 0.12.4 the indicators stored latents and
    the ordered indicator drew its realizations at a variance its
    probabilities did not use."""
    out = _predicted_at(_four()[name])
    sims, prob = out["simulations"], out["probability"]
    assert sims.shape[1] == 3
    positive = (sims > 0).sum(axis=1)
    assert np.mean(positive == 1) > 0.999
    share = np.mean(sims.argmax(axis=1)[:, None, :]
                    == np.arange(3)[None, :, None], axis=2)
    se = np.sqrt(prob * (1 - prob) / sims.shape[2])
    assert np.all(np.abs(share - prob) < 4.5 * se + 1e-9)


@pytest.mark.parametrize("name", ["largest", "priority", "ordered", "map"])
def test_the_mean_is_the_fields_expectation(name):
    """`mean` is what the stored realizations average to, read off the
    moments."""
    out = _predicted_at(_four()[name], n_sim=40000)
    sims = out["simulations"]
    se = sims.std(axis=2) / np.sqrt(sims.shape[2])
    # 64 fixed points carry an error of their own beside the draws'
    assert np.all(np.abs(out["mean"] - sims.mean(axis=2)) < 6 * se + 0.03)


@pytest.mark.parametrize("name", ["largest", "priority", "ordered", "map"])
def test_a_blocks_realization_is_its_points_fields_averaged(name):
    """On a support the stored realization is the mean of its points'
    fields, never the rule read off averaged latents."""
    likelihood = _four()[name]
    points = _predicted_at(likelihood, n_sim=50, rows=6)
    block = _predicted_at(likelihood, n_sim=50, rows=6, n_splits=2)
    want = lk._aggregate(tf.constant(points["simulations"]), 2).numpy()
    np.testing.assert_allclose(block["simulations"], want, atol=1e-12)


def test_the_ordered_indicator_scores_through_the_shared_route():
    """Its implicit values -- `k - 0.5` inside category `k`, `i` on the
    contact between `i` and `i + 1` -- score the log of the category's
    probability and the band about the threshold, as every categorical
    likelihood does; its `tol` defaults to 1e-3 as theirs does, and a
    model saved before keeps 1e-6."""
    likelihood = lk.OrderedGaussianIndicator(2)
    assert likelihood.tol == 1e-3
    assert lk.OrderedGaussianIndicator._CHANGED_DEFAULTS["tol"] == 1e-6
    mu = tf.constant([[0.2], [-0.4], [0.1], [0.3], [0.0]], tf.float64)
    var = tf.constant([[0.5], [0.3], [0.8], [0.4], [0.6]], tf.float64)
    y = np.array([[-0.5], [0.5], [1.5], [0.0], [1.0]])
    got = float(likelihood.log_lik(mu, var, tf.constant(y),
                                   tf.ones([5, 1], tf.float64)))
    m = mu.numpy()[:, 0] + 0.5
    s = np.sqrt(var.numpy()[:, 0] * 4 + 1e-6)
    t = likelihood.get_thresholds().numpy()
    edges = np.concatenate([[-np.inf], t, [np.inf]])

    def interval(i, k):
        return norm.cdf((edges[k + 1] - m[i]) / s[i]) \
            - norm.cdf((edges[k] - m[i]) / s[i])

    tol = 1e-3
    want = np.log(interval(0, 0)) + np.log(interval(1, 1)) \
        + np.log(interval(2, 2))
    for row, i in ((3, 0), (4, 1)):
        want += np.log(norm.cdf((t[i] + tol - m[row]) / s[row])
                       - norm.cdf((t[i] - tol - m[row]) / s[row]))
    assert got == pytest.approx(want, rel=1e-8)


# --------------------------------------------------------------------------- #
# a category's proportion of a support (plan step 16)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["largest", "priority", "ordered", "map"])
def test_each_category_has_its_proportion_in_every_realization(name):
    """At a point a realization's proportion is 1 for the category it puts
    there and 0 for the rest; on a support it is the share of its points'
    -- the mean of their one-hot categories, which are read off the same
    draws as the fields, so neighbouring blocks share their correlation
    (`test_neighbouring_blocks_are_correlated_as_the_field_is`); the
    dispersion is the spread of the categories inside the support,
    `p (1 - p)` averaged over the realizations, missing at a point as a
    grade's is; and the expected proportion
    is `probability`. The count of sub-blocks where a category is the most
    probable, `proportions`, is gone."""
    likelihood = _four()[name]
    points = _predicted_at(likelihood, n_sim=4000, rows=6)
    winner = points["simulations"].argmax(axis=1)
    one_hot = (winner[:, None, :] == np.arange(3)[None, :, None]) * 1.0
    np.testing.assert_array_equal(points["proportion"], one_hot)
    # a location has no interior: missing, as a grade's is
    assert np.all(np.isnan(points["dispersion"]))
    assert "proportions" not in points

    block = _predicted_at(likelihood, n_sim=4000, rows=6, n_splits=2)
    share = lk._aggregate(tf.constant(one_hot), 2).numpy()
    np.testing.assert_allclose(block["proportion"], share, atol=1e-12)
    np.testing.assert_allclose(block["proportion"].sum(axis=1), 1.0)
    np.testing.assert_allclose(block["dispersion"],
                               np.mean(share * (1 - share), axis=2),
                               atol=1e-12)
    expected = block["proportion"].mean(axis=2)
    se = np.sqrt(0.25 / block["proportion"].shape[2])
    assert np.all(np.abs(expected - block["probability"]) < 4.5 * se)


def test_a_half_and_half_row_is_a_contact_only_at_a_point():
    """A row holding half of each of two categories on a support with
    extent -- a composite split at its middle -- scores its shares of the
    support's mean probabilities; only a row that is a point (every support
    point in one place, with no extent) is read as a contact's band."""
    from geoml.latent.inputs import _Support
    likelihood = lk.CategoricalGaussianIndicator(3)
    n, m = 1, 4
    rng = np.random.default_rng(41)
    mu = tf.constant(rng.normal(0.0, 1.0, (n * m, 3)))
    var = tf.constant(rng.uniform(0.2, 0.8, (n * m, 3)))
    y = tf.constant([[0.5, 0.5, 0.0]], tf.float64)
    has = tf.ones([n, 3], tf.float64)
    w = np.full((n, m), 1.0 / m)
    spread = _Support(tf.constant(np.linspace(-1, 1, m)[None, :, None]
                                  * np.ones((n, m, 2))),
                      tf.constant(w), tf.constant(np.zeros((n, m))))
    point = _Support(tf.constant(np.zeros((n, m, 2))), tf.constant(w),
                     tf.constant(np.zeros((n, m))))

    prob = np.exp(likelihood._category_log_probabilities(mu, var).numpy())
    mean = prob.mean(axis=0)
    got = float(likelihood.log_lik(mu, var, y, has, support=spread))
    assert got == pytest.approx(0.5 * np.log(mean[0])
                                + 0.5 * np.log(mean[1]), rel=1e-10)

    band = np.exp(likelihood._contact_log_probabilities(
        mu, var, tf.constant([0] * m, tf.int64),
        tf.constant([1] * m, tf.int64)).numpy())
    got = float(likelihood.log_lik(mu, var, y, has, support=point))
    assert got == pytest.approx(np.log(band.mean()), rel=1e-10)
