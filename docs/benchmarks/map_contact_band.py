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
"""A contact read as a band by `CategoryMapIndicator` (research, 2026-12-20).

A contact between categories a and b is the probability that the location
lies within latent distance `tol` of both regions -- the band every other
categorical likelihood reads a contact as (plan 2026-12-19, step 11).

Usage (from the repository root, an environment with TensorFlow):

    python docs/benchmarks/map_contact_band.py trees
        The exact formula for a map of threshold branches -- every map the
        builder writes -- against Monte Carlo of the geometric definition.
    python docs/benchmarks/map_contact_band.py tolerance
        The formula's gap to Monte Carlo, pooled, at three tolerances: the
        corners a box adds, O(tol).
    python docs/benchmarks/map_contact_band.py simplex
        A simplex branch (hand-written maps only): a kernel estimate over
        fixed draws, and line integration (the co-area formula), against
        Monte Carlo.
"""

import itertools
import sys

import numpy as np
import tensorflow as tf
from scipy.stats import norm, qmc

import geoml
import geoml.data.contacts as gc
import geoml.likelihood as lk


# ---------------------------------------------------------------- part 1 --
def band_threshold_tree(lik, mu, var, a, b, tol):
    """(n,): P(within tol of both a and b) for a map of threshold branches:
    over every pair of leaves of a and b, the shared prefix's probability,
    the band about the threshold where the two paths part (adjacent groups
    only: a branch's groups touch the next one only), and each remaining
    path's probability."""
    factors = [np.exp(lik._branch_log_probabilities(k, mu, var).numpy())
               for k in range(len(lik._branches))]
    out = np.zeros(mu.shape[0])
    leaves_a = [p for lab, p in lik._leaves if lab == a]
    leaves_b = [p for lab, p in lik._leaves if lab == b]
    for pa, pb in itertools.product(leaves_a, leaves_b):
        i = next(i for i, (x, y) in enumerate(zip(pa, pb)) if x != y)
        branch, ga = pa[i]
        _, gb = pb[i]
        if abs(ga - gb) != 1:
            continue
        t = float(lik._thresholds(branch).numpy()[min(ga, gb)])
        col = lik._branches[branch]["start"]
        m, s = mu[:, col].numpy(), np.sqrt(var[:, col].numpy() + 1e-12)
        band = norm.cdf((t + tol - m) / s) - norm.cdf((t - tol - m) / s)
        term = band
        for k, g in pa[:i] + pa[i + 1:] + pb[i + 1:]:
            term = term * factors[k][:, g]
        out += term
    return out


def box_distance(lik, z, label):
    """(n,): latent distance from each point to the region of `label`, the
    union of its leaves' boxes."""
    best = np.full(z.shape[0], np.inf)
    for lab, path in lik._leaves:
        if lab != label:
            continue
        sq = np.zeros(z.shape[0])
        for k, g in path:
            bounds = np.concatenate([[-np.inf],
                                     lik._thresholds(k).numpy(), [np.inf]])
            v = z[:, lik._branches[k]["start"]]
            excess = np.maximum(np.maximum(bounds[g] - v, v - bounds[g + 1]),
                                0.0)
            sq += excess ** 2
        best = np.minimum(best, np.sqrt(sq))
    return best


def check_tree(spec, name, tol=0.02, rows=8, n_mc=2_000_000, seed=0):
    lik = lk.CategoryMapIndicator(spec)
    rng = np.random.default_rng(seed)
    mu = rng.normal(0.0, 1.0, size=(rows, lik.size))
    sd = rng.uniform(0.3, 1.2, size=(rows, lik.size))
    contacts = sorted(gc.map_contacts(spec), key=sorted)
    worst = 0.0
    for pair in contacts:
        a, b = sorted(pair)
        exact = band_threshold_tree(lik, tf.constant(mu), tf.constant(sd ** 2),
                                    a, b, tol)
        for r in range(rows):
            z = mu[r] + sd[r] * rng.normal(size=(n_mc, lik.size))
            hit = (box_distance(lik, z, a) < tol) & \
                  (box_distance(lik, z, b) < tol)
            p = hit.mean()
            q = max(p, exact[r])
            se = np.sqrt(q * (1 - q) / n_mc) + 1.0 / n_mc
            z_score = abs(p - exact[r]) / se
            if z_score > worst:
                worst, at = z_score, (a, b, r, p, exact[r])
    print("%-40s %2d contacts  worst %.2f SE  at %s" % (
        name, len(contacts), worst, at))
    return worst


# ---------------------------------------------------------------- part 2 --
def simplex_truth(lik, number, m, s, g, h, tol, n_mc, rng):
    """P(the composition's top two are g and h and the point lies within
    latent distance tol of their boundary), the boundary linearized at the
    point (the units are piecewise linear in the latents)."""
    f = m + s * rng.normal(size=(n_mc, len(m)))
    f = tf.constant(f)
    with tf.GradientTape() as tape:
        tape.watch(f)
        q = lik._units(number, f)
        delta = q[:, g] - q[:, h]
    grad = tape.gradient(delta, f).numpy()
    q = q.numpy()
    others = np.delete(q, [g, h], axis=1)
    top = (np.minimum(q[:, g], q[:, h]) >= others.max(axis=1)) \
        if others.shape[1] else np.ones(n_mc, bool)
    dist = np.abs(delta.numpy()) / (np.linalg.norm(grad, axis=1) + 1e-300)
    hit = top & (dist < tol)
    return hit.mean(), np.sqrt(hit.mean() * (1 - hit.mean()) / n_mc)


def simplex_kernel(lik, number, m, s, g, h, tol, draws, beta):
    """2 tol E_u[ |grad delta| beta p_g p_h / (p_g + p_h) ]: the density of
    the signed distance at the boundary, by the soft rule's logistic kernel
    over fixed draws, times the band's width."""
    f = tf.constant(m + s * draws)
    with tf.GradientTape() as tape:
        tape.watch(f)
        q = lik._units(number, f)
        delta = q[:, g] - q[:, h]
    grad = np.linalg.norm(tape.gradient(delta, f).numpy(), axis=1)
    p = tf.nn.softmax(beta * q, axis=-1).numpy()
    return 2 * tol * np.mean(grad * beta * p[:, g] * p[:, h]
                             / (p[:, g] + p[:, h] + 1e-300))


def check_simplex(tol=0.02, n_mc=1_000_000, rows=6, seed=1):
    geoml.set_seed(7)
    spec = {"kind": "simplex", "latents": 2,
            "groups": ["A", "B", "C", "D"],
            "contacts": [[0, 1], [1, 2], [2, 3], [0, 2]]}
    lik = lk.CategoryMapIndicator(spec)
    rng = np.random.default_rng(seed)
    print("simplex branch, 4 groups, 2 latents; (g, h) = (0, 1), (1, 2)")
    for n_draws in (64, 256, 1024):
        u = qmc.Sobol(2, seed=3).random(n_draws)
        draws = norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))
        for beta in (10.0, 30.0, 100.0):
            errors = []
            for r in range(rows):
                m = rng.normal(0.0, 1.0, size=2)
                s = rng.uniform(0.3, 1.2, size=2)
                for g, h in ((0, 1), (1, 2)):
                    truth, se = simplex_truth(lik, 0, m, s, g, h, tol, n_mc,
                                              np.random.default_rng(r))
                    est = simplex_kernel(lik, 0, m, s, g, h, tol, draws, beta)
                    if truth > 20 * se:
                        errors.append(est / truth - 1)
            errors = np.array(errors)
            print("  draws %4d  beta %5.0f  relative error: median %+.2f, "
                  "worst %+.2f  (%d rows)" % (
                      n_draws, beta, np.median(errors),
                      errors[np.argmax(np.abs(errors))], len(errors)))




def lines_estimate(lik, number, m, s, g, h, tol, n_lines, n_grid,
                   balance=False):
    d = len(m)
    grid = np.linspace(-6.0, 6.0, n_grid)
    total = 0.0
    for k in range(d):
        u = qmc.Sobol(max(d - 1, 1), seed=11).random(n_lines)
        other = norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))
        pts = np.repeat((m + s * np.insert(other, k, 0.0, axis=1)
                         if d > 1 else m[None, :] + 0.0 * other),
                        n_grid, axis=0)
        pts[:, k] = np.tile(m[k] + s[k] * grid, n_lines)
        q = lik._units(number, tf.constant(pts)).numpy()
        q = q.reshape(n_lines, n_grid, -1)
        delta = q[:, :, g] - q[:, :, h]
        tau = m[k] + s[k] * grid
        # a crossing of D anywhere; whether g and h are the top two is
        # asked at the crossing itself, below -- near the boundary a third
        # group can sit just under them, on top at a coarse cell's end
        sign_change = (delta[:, :-1] * delta[:, 1:] < 0)
        rows, cols = np.nonzero(sign_change)
        if len(rows) == 0:
            continue
        d0, d1 = delta[rows, cols], delta[rows, cols + 1]
        t0, t1 = tau[cols], tau[cols + 1]
        star = t0 + (t1 - t0) * d0 / (d0 - d1)
        slope = np.abs((d1 - d0) / (t1 - t0))
        at = pts.reshape(n_lines, n_grid, d)[rows, cols].copy()
        at[:, k] = star
        x = tf.constant(at)
        with tf.GradientTape() as tape:
            tape.watch(x)
            qq = lik._units(number, x)
            dd = qq[:, g] - qq[:, h]
        gvec = tape.gradient(dd, x).numpy()
        qq = qq.numpy()
        rest = np.delete(qq, [g, h], axis=1)
        keep = (np.minimum(qq[:, g], qq[:, h])
                >= (rest.max(axis=1) if rest.shape[1] else -np.inf))
        grad = np.linalg.norm(gvec, axis=1)
        density = norm.pdf(star, m[k], s[k])
        if balance:
            # each axis's crossings weighted by cos^2 of the angle between
            # the boundary's normal and the axis; the weights sum to one at
            # every boundary point, so the sum over axes stays unbiased and
            # a grazing line no longer carries a 1/cos weight
            cos2 = (gvec[:, k] / grad) ** 2
            total += np.sum((density * grad / slope * cos2)[keep]) / n_lines
        else:
            total += np.sum((density * grad / slope)[keep]) / n_lines / d
    return 2 * tol * total




def check_tolerance():
    cases = [("section A|B|(C|D)", gc.ContactGraph(list("ABCD"), [
                 ("A", "B"), ("B", "C"), ("B", "D"), ("C", "D")]).category_map()),
             ("priority chain of 4", gc.priority_map(list("ABCD"))),
             ("repeat: B | A | (C | D | E)", None)]
    rng = np.random.default_rng(20261220)
    labels = list("ABCDE")
    pairs = list(itertools.combinations(labels, 2))
    while cases[-1][1] is None:
        chosen = [pairs[i] for i in rng.choice(len(pairs), 6, replace=False)]
        try:
            spec = gc.ContactGraph(labels, chosen).category_map()
        except ValueError:
            continue
        if len(gc.map_labels(spec)) > 5 or "(" in gc.describe_map(spec):
            cases[-1] = ("random: " + gc.describe_map(spec), spec)

    for name, spec in cases:
        lik = lk.CategoryMapIndicator(spec)
        r = np.random.default_rng(0)
        mu = r.normal(0.0, 1.0, size=(6, lik.size))
        sd = r.uniform(0.3, 1.2, size=(6, lik.size))
        line = []
        for tol in (0.04, 0.02, 0.01):
            num = den = 0.0
            for pair in gc.map_contacts(spec):
                a, b = sorted(pair)
                exact = band_threshold_tree(lik, tf.constant(mu),
                                            tf.constant(sd ** 2), a, b, tol)
                for row in range(6):
                    z = mu[row] + sd[row] * r.normal(size=(2_000_000, lik.size))
                    hit = (box_distance(lik, z, a) < tol) & \
                          (box_distance(lik, z, b) < tol)
                    num += hit.mean()
                    den += exact[row]
            line.append("tol %.2f: %+.1f%%" % (tol, 100 * (num / den - 1)))
        print("%-40s %s" % (name, "   ".join(line)), flush=True)


def check_lines():
    geoml.set_seed(7)
    spec = {"kind": "simplex", "latents": 2, "groups": ["A", "B", "C", "D"],
            "contacts": [[0, 1], [1, 2], [2, 3], [0, 2]]}
    lik = lk.CategoryMapIndicator(spec)
    rng = np.random.default_rng(1)
    tol = 0.005
    cases = []
    for r in range(6):
        m = rng.normal(0.0, 1.0, size=2)
        s = rng.uniform(0.3, 1.2, size=2)
        for g, h in ((0, 1), (1, 2)):
            truth, se = simplex_truth(lik, 0, m, s, g, h, tol, 1_000_000,
                                      np.random.default_rng(r))
            cases.append((m, s, g, h, truth, se))
    for balance in (False, True):
        for n_lines, n_grid in ((16, 33), (32, 65), (64, 129), (256, 257)):
            err = np.array([
                lines_estimate(lik, 0, m, s, g, h, tol, n_lines, n_grid,
                               balance) / truth - 1
                for m, s, g, h, truth, se in cases if truth > 20 * se])
            print("balance %-5s lines %3d grid %3d (%6d evaluations a row): "
                  "relative error median %+.3f, worst %+.3f" % (
                      balance, n_lines, n_grid, 2 * n_lines * n_grid,
                      np.median(err), err[np.argmax(np.abs(err))]),
                  flush=True)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "trees"
    if part == "tolerance":
        check_tolerance()
    elif part == "simplex":
        check_simplex()
        check_lines()
    else:
        if part in ("trees", "both"):
            rng = np.random.default_rng(20261220)
            cases = [("section A|B|(C|D)",
                      gc.ContactGraph(list("ABCD"), [("A", "B"), ("B", "C"),
                                                     ("B", "D"), ("C", "D")])
                      .category_map()),
                     ("priority chain of 4", gc.priority_map(list("ABCD")))]
            labels = list("ABCDE")
            pairs = list(itertools.combinations(labels, 2))
            while len(cases) < 6:
                chosen = [pairs[i] for i in rng.choice(len(pairs), 6,
                                                       replace=False)]
                graph = gc.ContactGraph(labels, chosen)
                try:
                    spec = graph.category_map()
                except ValueError:
                    continue
                cases.append(("random: " + gc.describe_map(spec)[:40], spec))
            for name, spec in cases:
                check_tree(spec, name)
