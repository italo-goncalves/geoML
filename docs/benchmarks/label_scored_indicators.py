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
"""Indicator likelihoods trained on the observed category's probability.

Part B of docs/plans/2026-12-19-hierarchical-gap-and-junctions.md. The two
indicator likelihoods score each category's indicator column separately;
the arms here score the probability of the category the sample holds,
under the rule the realizations are read by:

  largest   (CategoricalGaussianIndicator) the category with the largest
            draw: P(k) = E_{z_k}[prod_{j != k} Phi_j(z_k)], by Gauss-Hermite
            over z_k;
  priority  (HierarchicalGaussianIndicator) the latest category with a
            positive draw, the first one where no later draw is positive:
            closed form.

A contact sample (indicator 0.5 on categories a and b) scores the
probability of the boundary between them:

  largest   a and b the two largest, within `w = 2 * tol` of each other:
            for each of the two on top at t, the other in (t - w, t) and
            the others below t - w / 2, by Gauss-Hermite over the top;
  priority  b (the later) within `tol` of zero, every category later than
            b and every one between a and b negative, a positive (unless a
            is the first category).

Usage:
    python docs/benchmarks/label_scored_indicators.py check
        Each score against Monte Carlo at 20 random rows.
    python docs/benchmarks/label_scored_indicators.py smoke [--iter N]
        Every arm trained on the synthetic section, timed, and scored on
        its 2 m grid by the rule's own probabilities.
    python docs/benchmarks/label_scored_indicators.py full RUN_DIR
        [--worker I --workers N] [--iter N] [--arms ARM ...]
        Worker I of N takes every N-th job: the section at five fields,
        plain and clustered, scored on its true grid; Jura's rock types at
        three starts, scored on Jura's validation set. Results go to
        RUN_DIR/results_I.jsonl, progress to RUN_DIR/worker_I; a job any
        worker has finished there is skipped.
        The arms: each indicator scored per column (as the package does),
        on its label with a contact read as a tie within the tolerance
        (`label`), or with a contact read as the category map reads one,
        half of each side's log-probability (`half`); and
        `CategoryMapIndicator` built from the data's own contact graph
        (`map/half`), which scores its label that way already.
    python docs/benchmarks/label_scored_indicators.py summary RUN_DIR
        [--also RUN_DIR ...]
        The tables, means and spreads over fields or starts.
    python docs/benchmarks/label_scored_indicators.py maps RUN_DIR --arm ARM
        One arm on the default section and on Jura, its maps saved as
        RUN_DIR/maps_<arm>.npz.
    python docs/benchmarks/label_scored_indicators.py plot RUN_DIR
        The four arms' maps side by side, as PNG files in RUN_DIR.

Every arm is scored by the probabilities of the rule its realizations are
read by (`rule_probabilities`), never by what the likelihood's `predict`
reports: `CategoricalGaussianIndicator` reports a softmax over a product
that is not its largest-draw rule's probability.
"""
import sys

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

import geoml.likelihood as lk

_STANDARD = tfp.distributions.Normal(tf.constant(0.0, tf.float64),
                                      tf.constant(1.0, tf.float64))
_log_ndtr = _STANDARD.log_cdf
_ndtr = _STANDARD.cdf
_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(64)
_LOG_WEIGHTS = np.log(_WEIGHTS / np.sqrt(2 * np.pi))


def _rows(y):
    """The category a row holds (`first`), and the other side of a contact
    (`second`, -1 where the row is no contact). `y` is the indicators,
    1 for the category held, 0.5 on both sides of a contact."""
    first = tf.argmax(y, axis=1)
    contact = tf.reduce_max(y, axis=1) < 0.75
    masked = tf.where(_is(first, tf.shape(y)[1]),
                      tf.constant(-1.0, y.dtype), y)
    second = tf.where(contact, tf.argmax(masked, axis=1),
                      tf.constant(-1, tf.int64))
    return first, second, contact


def _is(k, size):
    """(n, size) bool: True in each row's column `k`."""
    return tf.equal(tf.range(size, dtype=tf.int64)[None, :],
                    tf.cast(k, tf.int64)[:, None])


def _gather(values, index):
    return tf.gather(values, index, axis=1, batch_dims=1)


def largest_log_prob(mu, var, k):
    """(n,): log P(category `k` holds the largest draw), each row's own
    `k`, the latents independent Gaussians."""
    sd = tf.sqrt(var + 1e-6)
    mu_k, sd_k = _gather(mu, k)[:, None], _gather(sd, k)[:, None]
    t = mu_k + sd_k * tf.constant(_NODES, mu.dtype)[None, :]   # [n, q]
    log_cdf = _log_ndtr((t[:, None, :] - mu[:, :, None]) / sd[:, :, None])
    own = _is(k, tf.shape(mu)[1])[:, :, None]
    log_cdf = tf.where(own, tf.zeros_like(log_cdf), log_cdf)
    return tf.reduce_logsumexp(
        tf.reduce_sum(log_cdf, axis=1)
        + tf.constant(_LOG_WEIGHTS, mu.dtype)[None, :], axis=1)


def largest_contact_log_prob(mu, var, a, b, width):
    """(n,): log P(a and b hold the two largest draws, within `width` of
    each other): for each of the two on top, at `t`, the other in
    `(t - width, t)` and every other category below the pair's midpoint
    `t - width / 2` -- below the second draw to first order in `width`.
    By Gauss-Hermite over the top draw."""
    sd = tf.sqrt(var + 1e-6)
    nodes = tf.constant(_NODES, mu.dtype)[None, :]
    size = tf.shape(mu)[1]
    terms = []
    for top, second in ((a, b), (b, a)):
        t = _gather(mu, top)[:, None] + _gather(sd, top)[:, None] * nodes
        mu_s, sd_s = _gather(mu, second)[:, None], _gather(sd, second)[:, None]
        band = _ndtr((t - mu_s) / sd_s) - _ndtr((t - width - mu_s) / sd_s)
        log_cdf = _log_ndtr((t[:, None, :] - width / 2 - mu[:, :, None])
                            / sd[:, :, None])
        pair = _is(top, size) | _is(second, size)
        log_cdf = tf.where(pair[:, :, None], tf.zeros_like(log_cdf), log_cdf)
        terms.append(tf.reduce_logsumexp(
            tf.reduce_sum(log_cdf, axis=1) + tf.math.log(band + 1e-300)
            + tf.constant(_LOG_WEIGHTS, mu.dtype)[None, :], axis=1))
    return tf.reduce_logsumexp(tf.stack(terms, axis=1), axis=1)


def _priority_parts(mu, var):
    sd = tf.sqrt(var + 1e-6)
    return _log_ndtr(-mu / sd), _log_ndtr(mu / sd), sd


def priority_log_prob(mu, var, k):
    """(n,): log P(category `k`) under the priority rule, the first category
    taking the ground where every later draw is negative."""
    log_neg, log_pos, _ = _priority_parts(mu, var)
    size = tf.shape(mu)[1]
    index = tf.range(size, dtype=tf.int64)[None, :]
    later = tf.cast(index > k[:, None], mu.dtype)
    own = tf.where(k > 0, _gather(log_pos, k), tf.zeros_like(k, mu.dtype))
    return own + tf.reduce_sum(log_neg * later, axis=1)


def priority_contact_log_prob(mu, var, a, b, tol):
    """(n,): log P(the boundary between `a` and `b`) under the priority
    rule: the later one's draw within `tol` of zero, every category later
    than it and every one between them negative, the earlier one positive
    unless it is the first."""
    log_neg, log_pos, sd = _priority_parts(mu, var)
    early, late = tf.minimum(a, b), tf.maximum(a, b)
    index = tf.range(tf.shape(mu)[1], dtype=tf.int64)[None, :]
    negative = tf.cast((index > early[:, None]) & (index != late[:, None]),
                       mu.dtype)
    mu_l, sd_l = _gather(mu, late), _gather(sd, late)
    near = tf.math.log(_ndtr((tol - mu_l) / sd_l)
                       - _ndtr((-tol - mu_l) / sd_l) + 1e-300)
    own = tf.where(early > 0, _gather(log_pos, early),
                   tf.zeros_like(early, mu.dtype))
    return near + own + tf.reduce_sum(log_neg * negative, axis=1)


def _label_log_lik(self, mu, var, y, has_value, interior, contact):
    mu = self._shifted(mu)
    first, second, is_contact = _rows(y)
    safe_second = tf.where(is_contact, second, (first + 1) % mu.shape[1])
    row = tf.where(is_contact, contact(mu, var, first, safe_second),
                   interior(mu, var, first))
    has_value = tf.reduce_mean(has_value, axis=1)
    return tf.reduce_sum(row * has_value) * self.sharpness


class LabelCategorical(lk.CategoricalGaussianIndicator):
    """`CategoricalGaussianIndicator` trained on the observed category's
    probability under its largest-draw rule."""

    def log_lik(self, mu, var, y, has_value, samples=None, *args, **kwargs):
        return _label_log_lik(
            self, mu, var, y, has_value, largest_log_prob,
            lambda m, v, a, b: largest_contact_log_prob(
                m, v, a, b, 2.0 * self.tol))


def _half(interior):
    """A contact read as the category map reads one: half of each side's
    log-probability."""
    return lambda m, v, a, b: 0.5 * (interior(m, v, a) + interior(m, v, b))


class HalfCategorical(lk.CategoricalGaussianIndicator):
    """`LabelCategorical` with a contact read as the category map reads
    one."""

    def log_lik(self, mu, var, y, has_value, samples=None, *args, **kwargs):
        return _label_log_lik(self, mu, var, y, has_value, largest_log_prob,
                              _half(largest_log_prob))


class HalfHierarchical(lk.HierarchicalGaussianIndicator):
    """`LabelHierarchical` with a contact read as the category map reads
    one."""

    def log_lik(self, mu, var, y, has_value, samples=None, *args, **kwargs):
        return _label_log_lik(self, mu, var, y, has_value, priority_log_prob,
                              _half(priority_log_prob))


class LabelHierarchical(lk.HierarchicalGaussianIndicator):
    """`HierarchicalGaussianIndicator` trained on the observed category's
    probability under its priority rule."""

    def log_lik(self, mu, var, y, has_value, samples=None, *args, **kwargs):
        return _label_log_lik(
            self, mu, var, y, has_value, priority_log_prob,
            lambda m, v, a, b: priority_contact_log_prob(
                m, v, a, b, self.tol))


# --------------------------------------------------------------------------- #
# the check against Monte Carlo
# --------------------------------------------------------------------------- #
def _monte_carlo(mu, sd, rule, n=1_000_000, seed=0, tol=None):
    """Shares of each category, and of each contact within `tol`, from `n`
    draws of one row. A contact under "largest" is the two largest within
    2 * tol; under "priority" the later one within tol of zero with the
    ground below it the earlier one's."""
    rng = np.random.default_rng(seed)
    z = mu[None, :] + sd[None, :] * rng.standard_normal((n, len(mu)))
    K = len(mu)
    if rule == "largest":
        order = np.argsort(z, axis=1)
        held = order[:, -1]
        top, second = order[:, -1], order[:, -2]
        gap = np.take_along_axis(z, top[:, None], 1)[:, 0] \
            - np.take_along_axis(z, second[:, None], 1)[:, 0]
        contacts = {}
        for i in range(K):
            for j in range(i + 1, K):
                pair = ((top == i) & (second == j)) | \
                       ((top == j) & (second == i))
                contacts[(i, j)] = (pair & (gap < 2 * tol)).mean()
    else:
        held = np.zeros(n, int)
        for k in range(1, K):
            held[z[:, k] > 0] = k
        contacts = {}
        for i in range(K):
            for j in range(i + 1, K):
                later_neg = (z[:, j + 1:] < 0).all(axis=1)
                between_neg = (z[:, i + 1:j] < 0).all(axis=1)
                below = (z[:, i] > 0) if i > 0 else np.ones(n, bool)
                contacts[(i, j)] = ((np.abs(z[:, j]) < tol) & later_neg
                                    & between_neg & below).mean()
    shares = np.bincount(held, minlength=K) / n
    return shares, contacts


def check(n_rows=20, seed=20261219):
    rng = np.random.default_rng(seed)
    worst = {}
    for rule in ("largest", "priority"):
        for r in range(n_rows):
            K = int(rng.integers(3, 6))
            mu = rng.normal(0.0, 1.2, K)
            sd = rng.uniform(0.3, 1.5, K)
            tol = 0.05
            mc_n = 1_000_000
            shares, contacts = _monte_carlo(mu, np.sqrt(sd ** 2 + 1e-6),
                                            rule, mc_n, r, tol)
            m = tf.constant(np.tile(mu, (K, 1)))
            v = tf.constant(np.tile(sd ** 2, (K, 1)))
            k = tf.range(K, dtype=tf.int64)
            if rule == "largest":
                p = np.exp(largest_log_prob(m, v, k).numpy())
            else:
                p = np.exp(priority_log_prob(m, v, k).numpy())
            se = np.sqrt(np.maximum(shares * (1 - shares), 1e-12) / mc_n)
            z_score = np.max(np.abs(p - shares) / np.maximum(se, 1e-6))
            worst.setdefault((rule, "category"), []).append(z_score)
            worst.setdefault((rule, "sum-1"), []).append(abs(p.sum() - 1))
            pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
            a = tf.constant([i for i, _ in pairs], tf.int64)
            b = tf.constant([j for _, j in pairs], tf.int64)
            mp = tf.constant(np.tile(mu, (len(pairs), 1)))
            vp = tf.constant(np.tile(sd ** 2, (len(pairs), 1)))
            if rule == "largest":
                q = np.exp(largest_contact_log_prob(mp, vp, a, b,
                                                    2 * tol).numpy())
            else:
                q = np.exp(priority_contact_log_prob(mp, vp, a, b,
                                                     tol).numpy())
            mc = np.array([contacts[pair] for pair in pairs])
            se = np.sqrt(np.maximum(mc * (1 - mc), 1e-12) / mc_n)
            keep = mc * mc_n >= 100
            if keep.any():
                worst.setdefault((rule, "contact"), []).append(
                    np.max(np.abs(q - mc)[keep] / se[keep]))
    for key, values in worst.items():
        print("%-9s %-9s worst %.3g   median %.3g" % (
            key[0], key[1], np.max(values), np.median(values)))


# --------------------------------------------------------------------------- #
# training on the synthetic section
# --------------------------------------------------------------------------- #
ARMS = {
    # per column, as the package trained before 0.12.4
    "largest/columns": lambda k: lk.CategoricalGaussianIndicator(
        k, bias=True, scoring="columns"),
    "largest/label": lambda k: LabelCategorical(k, bias=True),
    "priority/columns": lambda k: lk.HierarchicalGaussianIndicator(
        k, bias=True, scoring="columns"),
    "priority/label": lambda k: LabelHierarchical(k, bias=True),
    "largest/half": lambda k: HalfCategorical(k, bias=True),
    "priority/half": lambda k: HalfHierarchical(k, bias=True),
    # built from the data's own contact graph in `_model`; already scores
    # the label, a contact as half of each side
    "map/half": None,
}


def rule_probabilities(arm, mean, variance):
    """(n, k): each category's probability under the arm's rule, from the
    latent moments a prediction stores, so every arm is scored by the rule
    its realizations are read by."""
    mu, var = tf.constant(mean), tf.constant(variance)
    n, size = mean.shape
    score = largest_log_prob if arm.startswith("largest") \
        else priority_log_prob
    return np.exp(np.stack([score(mu, var, tf.fill([n], tf.constant(
        k, tf.int64))).numpy() for k in range(size)], axis=1))


def train_section(arm, iters, seed=20261204, start=7, clustered=False):
    import time

    import geoml
    import geoml.latent as latent
    import geoml.transform as tr

    data, grid = geoml.datasets.contact_section(seed, clustered=clustered)
    labels = list(data.variables["rock"].labels)
    geoml.set_seed(start)
    likelihood = ARMS[arm](len(labels))
    inducing = geoml.data.Grid2D(start=[0.0, 0.0], n=[14, 8],
                                 end=[200.0, 100.0])
    root = latent.BasicInput(inducing, transform=tr.Isotropic(50.0))
    leaves = [latent.BasicGP(root, size=1) for _ in labels]
    model = geoml.models.VGPNetwork(
        data, "rock", likelihood, latent.Concatenate(*leaves),
        options=geoml.models.GPOptions(verbose=False))
    timer = time.perf_counter()
    model.train_full(max_iter=10)
    first_ten = time.perf_counter() - timer
    model.train_full(max_iter=max(iters - 10, 0))
    seconds = time.perf_counter() - timer
    log = np.array([float(np.ravel(row)[0]) for row in model.training_log])

    target = geoml.data.Grid2D(start=[0.0, 0.0], n=[101, 51],
                               step=[2.0, 2.0])
    model.predict(target, n_sim=20)
    rock = target.variables["rock"]
    mean = np.stack([np.asarray(rock.components[x].indicator_mean.values,
                                float) for x in labels], 1)
    variance = np.stack([np.asarray(
        rock.components[x].indicator_variance.values, float)
        for x in labels], 1)
    prob = rule_probabilities(arm, mean, variance)
    truth = np.array([labels.index(x) for x in
                      grid.variables["rock"].measurements_a.to_numpy()])
    return {
        "arm": arm, "iterations": iters,
        "seconds per 10": round(first_ten, 2), "seconds": round(seconds, 1),
        "bound first/last": [round(log[0], 1), round(log[-1], 1)],
        "finite": bool(np.isfinite(log).all() and np.isfinite(prob).all()),
        "sum to one": float(np.max(np.abs(prob.sum(1) - 1))),
        "accuracy": round(float((prob.argmax(1) == truth).mean()), 3),
        "lpd": round(float(np.mean(np.log(
            prob[np.arange(len(truth)), truth] + 1e-12))), 3),
    }


# --------------------------------------------------------------------------- #
# the full run
# --------------------------------------------------------------------------- #
SECTION_FIELDS = [20261204, 1, 2, 3, 4]
SECTION_CONTACTS = {frozenset(p) for p in
                    (("A", "B"), ("B", "C"), ("B", "D"), ("C", "D"))}
JURA_STARTS = [7, 8, 9]
BINS = np.linspace(0.0, 1.0, 11)


def jobs():
    out = []
    for field in SECTION_FIELDS:
        for clustered in (False, True):
            for arm in ARMS:
                out.append({"data": "section", "field": field,
                            "clustered": clustered, "start": 7, "arm": arm})
    for start in JURA_STARTS:
        for arm in ARMS:
            out.append({"data": "jura", "start": start, "arm": arm})
    return out


def _model(data, variable, arm, labels, inducing, length):
    import geoml
    import geoml.latent as latent
    import geoml.transform as tr

    if arm.startswith("map"):
        if "HOLEID" in data.metadata:
            graph = geoml.data.ContactGraph.from_points(data, variable,
                                                        hole="HOLEID")
        else:
            # Jura: no holes; at 0.3 km the graph is the stratigraphy
            # (Argovian | Sequanian | Kimmeridgian | Portlandian) with the
            # Quaternary over all of it, at 0.5 km Argovian meets
            # Kimmeridgian across a gap
            graph = geoml.data.ContactGraph.from_points(data, variable,
                                                        max_distance=0.3)
        likelihood = lk.CategoryMapIndicator(graph.category_map())
    else:
        likelihood = ARMS[arm](len(labels))
    root = latent.BasicInput(inducing, transform=tr.Isotropic(length))
    leaves = [latent.BasicGP(root, size=1) for _ in range(likelihood.size)]
    return geoml.models.VGPNetwork(
        data, variable, likelihood, latent.Concatenate(*leaves),
        options=geoml.models.GPOptions(verbose=False))


def _moments(variable, labels):
    if not hasattr(variable.components[labels[0]], "indicator_mean"):
        mean = var = None
    else:
        mean = np.stack([np.asarray(
            variable.components[x].indicator_mean.values, float)
            for x in labels], 1)
        var = np.stack([np.asarray(
            variable.components[x].indicator_variance.values, float)
            for x in labels], 1)
    sims = np.stack([np.asarray(variable.components[x].simulations[:, :],
                                float) for x in labels], 1)
    return mean, var, sims


def _realized(arm, sims):
    """(n_sim, n): each realization's category by the arm's rule (a map's
    simulations are its category fields, read by the largest)."""
    from geoml.data.meshsets import _category_fields
    rule = "priority" if arm.startswith("priority") else "largest"
    return np.stack([_category_fields(sims[:, :, r], rule).argmax(1)
                     for r in range(sims.shape[2])])


def _scores(prob, truth, labels, realized):
    n, size = prob.shape
    held = prob[np.arange(n), truth]
    onehot = np.eye(size)[truth]
    # reliability: every (location, category) pair binned by its
    # probability, the share that came true against the mean probability
    flat_p, flat_y = prob.ravel(), onehot.ravel()
    which = np.clip(np.digitize(flat_p, BINS) - 1, 0, len(BINS) - 2)
    bins = [[int((which == b).sum()), float(flat_p[which == b].sum()),
             float(flat_y[which == b].sum())] for b in range(len(BINS) - 1)]
    return {
        "accuracy": float((prob.argmax(1) == truth).mean()),
        "lpd": float(np.mean(np.log(held + 1e-12))),
        "brier": float(np.mean(np.sum((prob - onehot) ** 2, axis=1))),
        "bins": bins,
        "true shares": (np.bincount(truth, minlength=size) / n).tolist(),
        "expected shares": prob.mean(0).tolist(),
        "realized shares": (np.bincount(realized.ravel(), minlength=size)
                            / realized.size).tolist(),
        "sum to one": float(np.max(np.abs(prob.sum(1) - 1))),
    }


def _forbidden(realized, labels, shape):
    """Share of 4-neighbour category changes the section's contacts
    forbid, over every realization."""
    bad = total = 0
    for r in realized:
        grid = r.reshape(shape)
        for a, b in ((grid[:, 1:], grid[:, :-1]), (grid[1:], grid[:-1])):
            change = a != b
            total += int(change.sum())
            bad += sum(int(((a == i) & (b == j) & change).sum())
                       for i in range(len(labels))
                       for j in range(len(labels))
                       if frozenset((labels[i], labels[j]))
                       not in SECTION_CONTACTS and i != j)
    return bad / max(total, 1)


def run_job(job, iters, n_sim=50):
    import time

    import geoml

    geoml.set_seed(job["start"])
    timer = time.perf_counter()
    if job["data"] == "section":
        data, grid = geoml.datasets.contact_section(
            job["field"], clustered=job["clustered"])
        labels = list(data.variables["rock"].labels)
        truth = np.array([labels.index(x) for x in
                          grid.variables["rock"].measurements_a.to_numpy()])
        inducing = geoml.data.Grid2D(start=[0.0, 0.0], n=[14, 8],
                                     end=[200.0, 100.0])
        model = _model(data, "rock", job["arm"], labels, inducing, 50.0)
        model.train_full(max_iter=iters)
        model.predict(grid, n_sim=n_sim)
        mean, var, sims = _moments(grid.variables["rock"], labels)
    else:
        train, val = geoml.datasets.jura()
        labels = list(train.variables["Rock"].labels)
        truth = np.array([labels.index(x) for x in
                          val.variables["Rock"].measurements_a.to_numpy()])
        inducing = geoml.data.Grid2D(start=[0.0, 0.0], n=[9, 9],
                                     end=[6.0, 6.0])
        model = _model(train, "Rock", job["arm"], labels, inducing, 0.5)
        model.train_full(max_iter=iters)
        model.predict(val, n_sim=n_sim)
        mean, var, sims = _moments(val.variables["Rock"], labels)
    if job["arm"].startswith("map"):
        target = grid if job["data"] == "section" else val
        name = "rock" if job["data"] == "section" else "Rock"
        prob = np.stack([np.asarray(target.variables[name].components[x]
                                    .probability.values, float)
                         for x in labels], 1)
        out_map = geoml.data.describe_map(model.likelihoods[0].category_map)
    else:
        prob = rule_probabilities(job["arm"], mean, var)
        out_map = None
    realized = _realized(job["arm"], sims)
    out = dict(job)
    out.update(_scores(prob, truth, labels, realized))
    if job["data"] == "section":
        out["forbidden"] = _forbidden(realized, labels, (51, 101))
    log = [float(np.ravel(row)[0]) for row in model.training_log]
    out["bound"] = log[-1]
    out["finite"] = bool(np.isfinite(log).all() and np.isfinite(prob).all())
    out["seconds"] = round(time.perf_counter() - timer, 1)
    out["labels"] = labels
    if out_map is not None:
        out["map"] = out_map
    return out


def full(run_dir, worker, workers, iters, arms=None):
    import glob
    import json
    import os

    sys.path.insert(0, r"/mnt/c/Repos/RockAnalytica/agent_instructions/tools")
    from progress_page import Progress

    mine = [j for j in jobs() if arms is None or j["arm"] in arms]
    mine = mine[worker::workers]
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "results_%d.jsonl" % worker)
    keys = ("data", "field", "clustered", "start", "arm")
    done = {json.dumps({k: r[k] for k in keys if k in r}, sort_keys=True)
            for name in glob.glob(os.path.join(run_dir, "results_*.jsonl"))
            for r in map(json.loads, open(name))}
    with Progress(total=len(mine), title="label-scored indicators, worker "
                  "%d of %d" % (worker, workers),
                  out_dir=os.path.join(run_dir, "worker_%d" % worker)) as p:
        for job in mine:
            if json.dumps({k: job[k] for k in keys if k in job},
                          sort_keys=True) in done:
                p.update(skipped=1)
                continue
            result = run_job(job, iters)
            with open(path, "a") as f:
                f.write(json.dumps(result) + "\n")
            p.update(accuracy=round(result["accuracy"], 3),
                     lpd=round(result["lpd"], 3),
                     finite=result["finite"])


def summary(run_dirs):
    import glob
    import json

    rows = [json.loads(line) for run_dir in run_dirs
            for path in sorted(glob.glob(run_dir + "/results_*.jsonl"))
            for line in open(path)]
    groups = {}
    for r in rows:
        name = r["data"] + (" clustered" if r.get("clustered") else "")
        groups.setdefault((name, r["arm"]), []).append(r)
    print("%-18s %-17s %3s %13s %15s %13s %8s %9s %9s" % (
        "data", "arm", "n", "accuracy", "log score", "Brier", "ECE",
        "share err", "forbidden"))
    for (name, arm), rs in sorted(groups.items()):
        def ms(key):
            v = np.array([r[key] for r in rs])
            return "%.3f ± %.3f" % (v.mean(), v.std())
        counts = np.sum([np.array(r["bins"]) for r in rs], axis=0)
        ece = np.sum(np.abs(counts[:, 2] - counts[:, 1])) / counts[:, 0].sum()
        share = np.mean([np.max(np.abs(np.array(r["realized shares"])
                                       - np.array(r["true shares"])))
                         for r in rs])
        forbidden = np.mean([r.get("forbidden", np.nan) for r in rs])
        print("%-18s %-17s %3d %13s %15s %13s %8.4f %9.3f %9.4f" % (
            name, arm, len(rs), ms("accuracy"), ms("lpd"), ms("brier"), ece,
            share, forbidden))
    bad = [r for r in rows if not r["finite"]]
    print("\n%d runs, %d not finite" % (len(rows), len(bad)))

# --------------------------------------------------------------------------- #
# maps
# --------------------------------------------------------------------------- #
JURA_GRID = dict(start=[0.3, 0.3], end=[5.4, 6.0], n=[103, 115])


def _probabilities(arm, variable, labels, mean, var):
    """The arm's rule's probabilities: a map's own prediction, an
    indicator's from its latent moments."""
    if arm.startswith("map"):
        return np.stack([np.asarray(variable.components[x].probability
                                    .values, float) for x in labels], 1)
    return rule_probabilities(arm, mean, var)


def maps(run_dir, arm, iters, n_sim=20):
    """One arm trained on the default section and on Jura, its maps of the
    rule's probabilities and one realization saved for `plot`."""
    import os

    import geoml

    out = {}
    geoml.set_seed(7)
    data, grid = geoml.datasets.contact_section(SECTION_FIELDS[0])
    labels = list(data.variables["rock"].labels)
    out["section_truth"] = np.array([labels.index(x) for x in grid.variables[
        "rock"].measurements_a.to_numpy()])
    inducing = geoml.data.Grid2D(start=[0.0, 0.0], n=[14, 8],
                                 end=[200.0, 100.0])
    model = _model(data, "rock", arm, labels, inducing, 50.0)
    model.train_full(max_iter=iters)
    model.predict(grid, n_sim=n_sim)
    mean, var, sims = _moments(grid.variables["rock"], labels)
    out["section_prob"] = _probabilities(arm, grid.variables["rock"], labels,
                                         mean, var)
    out["section_realized"] = _realized(arm, sims)[:3]
    out["section_samples"] = np.asarray(data.coordinates)
    out["section_sample_rock"] = np.array([
        labels.index(x) for x in data.variables["rock"].measurements_a
        .to_numpy()])

    geoml.set_seed(7)
    train, val = geoml.datasets.jura()
    labels = list(train.variables["Rock"].labels)
    inducing = geoml.data.Grid2D(start=[0.0, 0.0], n=[9, 9], end=[6.0, 6.0])
    model = _model(train, "Rock", arm, labels, inducing, 0.5)
    model.train_full(max_iter=iters)
    target = geoml.data.Grid2D(**JURA_GRID)
    model.predict(target, n_sim=n_sim)
    mean, var, sims = _moments(target.variables["Rock"], labels)
    out["jura_prob"] = _probabilities(arm, target.variables["Rock"], labels,
                                      mean, var)
    out["jura_realized"] = _realized(arm, sims)[:3]
    for name, points in (("train", train), ("val", val)):
        out["jura_%s_xy" % name] = np.asarray(points.coordinates)
        out["jura_%s_rock" % name] = np.array([
            labels.index(x) for x in points.variables["Rock"]
            .measurements_a.to_numpy()])
    out["jura_labels"] = np.array(labels)
    np.savez(os.path.join(run_dir, "maps_%s.npz" % arm.replace("/", "_")),
             **out)


PLOTTED = ["largest/columns", "largest/label", "priority/columns",
           "priority/label"]


def plot(run_dir, arms=None, suffix=""):
    import os

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    # Okabe-Ito, colour-blind safe
    colours = ["#E69F00", "#56B4E9", "#009E73", "#CC79A7", "#D55E00"]
    arms = list(arms or PLOTTED)
    names = {"largest/half": "largest draw, label, contact half each side",
             "priority/half": "priority, label, contact half each side",
             "map/half": "category map (built from the contact graph)",
             "largest/columns": "largest draw, per column",
             "largest/label": "largest draw, label, contact as a band",
             "priority/columns": "priority, per column",
             "priority/label": "priority, label, contact as a band"}
    loaded = {arm: np.load(os.path.join(
        run_dir, "maps_%s.npz" % arm.replace("/", "_"))) for arm in arms}

    # the section: truth, then each arm's most probable category, its
    # probability of the true category and one realization
    first = next(iter(loaded.values()))
    truth = first["section_truth"]
    shape = (51, 101)
    extent = [-1, 201, -1, 101]
    cats = ListedColormap(colours[:4])
    fig, axes = plt.subplots(len(arms) + 1, 3,
                             figsize=(15, 2.9 * (len(arms) + 1)),
                             constrained_layout=True)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.axis("off")
    axes[0, 0].axis("on")
    axes[0, 0].imshow(truth.reshape(shape), cmap=cats, vmin=0, vmax=3,
                      origin="lower", extent=extent, interpolation="nearest")
    xy = first["section_samples"]
    axes[0, 0].scatter(xy[:, 0], xy[:, 1], s=4, c="black")
    axes[0, 0].set_title("true section and samples", fontsize=10)
    for row, arm in enumerate(arms, start=1):
        d = loaded[arm]
        prob = d["section_prob"]
        held = prob[np.arange(len(truth)), truth]
        acc = (prob.argmax(1) == truth).mean()
        lpd = np.mean(np.log(held + 1e-12))
        panels = [
            (prob.argmax(1), cats, 0, 3,
             "%s\nmost probable (accuracy %.3f)" % (names[arm], acc)),
            (held, "viridis", 0, 1,
             "probability of the true category (log score %.3f)" % lpd),
            (d["section_realized"][0], cats, 0, 3, "one realization"),
        ]
        for col, (values, cmap, lo, hi, title) in enumerate(panels):
            ax = axes[row, col]
            ax.axis("on")
            im = ax.imshow(values.reshape(shape), cmap=cmap, vmin=lo,
                           vmax=hi, origin="lower", extent=extent,
                           interpolation="nearest")
            ax.set_title(title, fontsize=10)
            if col == 1:
                fig.colorbar(im, ax=ax, shrink=0.8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colours[:4]]
    fig.legend(handles, list("ABCD"), loc="upper right", ncol=4,
               bbox_to_anchor=(0.98, 0.99), frameon=False,
               title="category (contacts A-B, B-C, B-D, C-D)")
    fig.savefig(os.path.join(run_dir, "maps_section%s.png" % suffix), dpi=100)
    plt.close(fig)

    # Jura: each arm's most probable rock with the validation samples on
    # it, coloured by their true rock, and its largest probability
    labels = list(first["jura_labels"])
    k = len(labels)
    nx, ny = JURA_GRID["n"]
    extent = [JURA_GRID["start"][0], JURA_GRID["end"][0],
              JURA_GRID["start"][1], JURA_GRID["end"][1]]
    cats = ListedColormap(colours[:k])
    fig, axes = plt.subplots(2, len(arms), figsize=(4.5 * len(arms), 10.5),
                             constrained_layout=True)
    val_xy, val_rock = first["jura_val_xy"], first["jura_val_rock"]
    for col, arm in enumerate(arms):
        d = loaded[arm]
        prob = d["jura_prob"]
        ax = axes[0, col]
        ax.imshow(prob.argmax(1).reshape(ny, nx), cmap=cats, vmin=0,
                  vmax=k - 1, origin="lower", extent=extent,
                  interpolation="nearest")
        ax.scatter(val_xy[:, 0], val_xy[:, 1], c=[colours[i] for i in
                   val_rock], s=22, edgecolors="black", linewidths=0.7)
        ax.set_title("%s\nmost probable; dots: validation samples, true "
                     "rock" % names[arm], fontsize=10)
        ax = axes[1, col]
        im = ax.imshow(prob.max(1).reshape(ny, nx), cmap="viridis", vmin=0,
                       vmax=1, origin="lower", extent=extent)
        ax.set_title("largest probability", fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colours[:k]]
    fig.legend(handles, labels, loc="lower center", ncol=k,
               bbox_to_anchor=(0.5, -0.04), frameon=False)
    fig.savefig(os.path.join(run_dir, "maps_jura%s.png" % suffix), dpi=100,
                bbox_inches="tight")
    plt.close(fig)
    print(os.path.join(run_dir, "maps_section%s.png" % suffix))
    print(os.path.join(run_dir, "maps_jura%s.png" % suffix))


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "smoke", "full",
                                            "summary", "maps", "plot"])
    parser.add_argument("--arm", choices=list(ARMS))
    parser.add_argument("--arms", nargs="+", choices=list(ARMS))
    parser.add_argument("--also", nargs="*", default=[],
                        help="more run folders for summary")
    parser.add_argument("run_dir", nargs="?")
    parser.add_argument("--iter", type=int, default=None)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.command == "check":
        check()
    elif args.command == "smoke":
        for arm in ARMS:
            print(json.dumps(train_section(arm, args.iter or 30)), flush=True)
    elif args.command == "full":
        full(args.run_dir, args.worker, args.workers, args.iter or 3000,
             args.arms)
    elif args.command == "maps":
        maps(args.run_dir, args.arm, args.iter or 3000)
    elif args.command == "plot":
        plot(args.run_dir, args.arms, "_" + "_".join(
            a.replace("/", "-") for a in args.arms) if args.arms else "")
    else:
        summary([args.run_dir] + args.also)
