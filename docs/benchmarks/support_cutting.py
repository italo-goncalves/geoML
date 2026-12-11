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
"""How to cut a support into support points (docs/support.md, stage 0).

A support is approximated by `k` support points per axis, spaced `h = L/k`,
each a Gaussian ball of variance `s^2` per axis, and the kernel averaged
over them is what the network's expected kernel (`_expected_kernel`, the
same mixtures of Gaussians a GP node uses) gives. Measured against the
support's exact integral of the true kernel:

- ``kSS``: the support with itself, `k(S, S)`, and the within-support
  variance `1 - k(S, S)`, relative errors;
- ``point``: the support with points on its axis, inside and outside it,
  the largest absolute error;
- ``pair``: two supports of the same shape, end to end and side by side,
  the largest absolute error.

Supports: a segment of length `L` (a core) and a cube of side `L` (a
block). Spreads `s/h`: 0 (points, the midpoint rule), 1/sqrt(12) (the
piece's own variance), the equal-volume ball's (a cube's only), 0.5 and
0.75 (overlapping balls). No model is trained.

Run: ``python docs/benchmarks/support_cutting.py`` (about a minute on a
CPU); writes ``figures/support_cutting.png`` and prints the tables.
"""
import os
import sys

import numpy as np
import tensorflow as tf

import geoml.kernels as kr
from geoml.latent import network as net

L = 1.0
KERNELS = {"Gaussian": kr.Gaussian, "Exponential": kr.Exponential,
           "Matern32": kr.Matern32}
RANGES = (0.5, 1.0, 2.0, 5.0, 20.0)
SPREADS = {"points": 0.0, "piece": 1 / np.sqrt(12),
           "equal volume": np.sqrt(((3 / (4 * np.pi)) ** (2 / 3)) / 5),
           "0.5": 0.5, "0.75": 0.75}
CUTS = {"segment": (2, 4, 8, 16), "cube": (2, 3, 4, 6)}


def true_kernel(name, d):
    d = np.asarray(d)
    if name == "Gaussian":
        return np.exp(-3 * d ** 2)
    if name == "Exponential":
        return np.exp(-3 * d)
    return (1 + 5 * d) * np.exp(-5 * d)


def legendre(a, b, n, breaks=()):
    """Gauss-Legendre on [a, b], split at `breaks` inside it (kinks)."""
    edges = sorted({a, b, *[c for c in breaks if a < c < b]})
    x0, w0 = np.polynomial.legendre.leggauss(n)
    xs, ws = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        xs.append(0.5 * (hi - lo) * x0 + 0.5 * (hi + lo))
        ws.append(0.5 * (hi - lo) * w0)
    return np.concatenate(xs), np.concatenate(ws)


def axis_rule(kind, shift, n):
    """Nodes and weights for one axis of `t`, the offset between two
    locations: `kind` "uniform" (a support against a point at `shift`
    from its centre) or "triangle" (two equal supports `shift` apart),
    split where `|shift + t|` kinks."""
    if kind == "uniform":
        t, w = legendre(-L / 2, L / 2, n, breaks=(-shift,))
        return shift + t, w / L
    t, w = legendre(-L, L, n, breaks=(0.0, -shift))
    return shift + t, w * (L - np.abs(t)) / L ** 2


def exact(name, rho, dims, shift, kinds):
    """E k(|offset|) over a product of per-axis rules, in ranges."""
    n = 400 if kinds.count(None) == 2 else 32
    rules = [axis_rule(k, s, n) if k else (np.array([s]), np.array([1.0]))
             for k, s in zip(kinds, shift)]
    grids = np.meshgrid(*[r[0] for r in rules], indexing="ij")
    weights = np.ones_like(grids[0])
    for i, r in enumerate(rules):
        shape = [1] * len(rules)
        shape[i] = -1
        weights = weights * r[1].reshape(shape)
    d = np.sqrt(sum(g ** 2 for g in grids)) / rho
    return float(np.sum(weights * true_kernel(name, d)))


def support_points(shape, k, s):
    """Offsets `[m, 3]` and the per-axis variance of a support cut `k`
    ways per axis (along x for a segment), balls of spread `s * h`."""
    h = L / k
    centres = (np.arange(k) + 0.5) * h - L / 2
    if shape == "segment":
        pts = np.stack([centres, 0 * centres, 0 * centres], -1)
    else:
        g = np.meshgrid(centres, centres, centres, indexing="ij")
        pts = np.stack([a.ravel() for a in g], -1)
    return pts, (s * h) ** 2


def approx(name, rho, a, va, b, vb):
    """The weighted mean of the expected kernel between two sets of
    support points with per-axis variances `va`, `vb` (scalars)."""
    kern = KERNELS[name]()
    ranges = tf.constant([rho] * 3, tf.float64)
    xa = tf.constant(a, tf.float64)
    xb = tf.constant(b, tf.float64)
    var_a = tf.fill(xa.shape, tf.constant(va, tf.float64))
    var_b = tf.fill(xb.shape, tf.constant(vb, tf.float64))
    k = net._expected_kernel(kern, ranges, xa, var_a, xb, var_b).numpy()
    return float(k.mean())


def self_approx(name, rho, pts, v):
    # a ball against itself: two independent draws, variance 2 v
    return approx(name, rho, pts, v, pts, v)


def study():
    rows = []
    for shape, cuts in CUTS.items():
        dims_kinds = ("triangle", None, None) if shape == "segment" \
            else ("triangle",) * 3
        uni = ("uniform", None, None) if shape == "segment" \
            else ("uniform",) * 3
        for name in KERNELS:
            for rho in RANGES:
                rho_ = rho * L
                kss = exact(name, rho_, 3, (0, 0, 0), dims_kinds)
                probes = (0.0, 0.25, 0.5, 1.0, 2.0)
                k_point = [exact(name, rho_, 3, (p, 0, 0), uni)
                           for p in probes]
                pairs = ((L, 0, 0), (0, L, 0))
                k_pair = [exact(name, rho_, 3, o, dims_kinds) for o in pairs]
                for k in cuts:
                    for label, s in SPREADS.items():
                        if label == "equal volume" and shape == "segment":
                            continue
                        pts, v = support_points(shape, k, s)
                        a_ss = self_approx(name, rho_, pts, v)
                        a_pt = [approx(name, rho_, pts, v,
                                       np.array([[p, 0, 0]]), 0.0)
                                for p in probes]
                        a_pr = [approx(name, rho_, pts, v,
                                       pts + np.array(o), v) for o in pairs]
                        rows.append(dict(
                            shape=shape, kernel=name, rho=rho, k=k,
                            spread=label, kss=(a_ss - kss) / kss,
                            within=((1 - a_ss) - (1 - kss)) / (1 - kss),
                            point=max(abs(x - y)
                                      for x, y in zip(a_pt, k_point)),
                            pair=max(abs(x - y)
                                     for x, y in zip(a_pr, k_pair))))
    return rows


def main():
    rows = study()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "figures")
    os.makedirs(out, exist_ok=True)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "support_cutting.csv"), index=False)
    pd.set_option("display.width", 200)
    for shape in CUTS:
        sub = df[df["shape"] == shape]
        print("\n== %s: worst |error| over the three kernels and the "
              "ranges ==" % shape)
        worst = sub.assign(
            kss=sub.kss.abs(), within=sub.within.abs()).groupby(
            ["spread", "k"])[["kss", "within", "point", "pair"]].max()
        print(worst.round(4).to_string())
        print("\n-- the same, ranges of at least L --")
        big = sub[sub.rho >= 1.0]
        worst = big.assign(
            kss=big.kss.abs(), within=big.within.abs()).groupby(
            ["spread", "k"])[["kss", "within", "point", "pair"]].max()
        print(worst.round(4).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey="row")
    colours = dict(zip(SPREADS, plt.cm.viridis(np.linspace(0, 0.9, 5))))
    for i, shape in enumerate(CUTS):
        for j, name in enumerate(KERNELS):
            ax = axes[i, j]
            sub = df[(df["shape"] == shape) & (df.kernel == name)
                     & (df.rho == 1.0)]
            for label in SPREADS:
                s = sub[sub.spread == label]
                if len(s):
                    ax.plot(s.k, s.within.abs(), "o-", color=colours[label],
                            label=label)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_title("%s, %s, range = L" % (shape, name))
            ax.set_xlabel("support points per axis")
            if j == 0:
                ax.set_ylabel("|relative error| of 1 - k(S,S)")
            ax.grid(alpha=0.3)
    axes[0, 0].legend(title="spread / spacing")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "support_cutting.png"), dpi=110)
    print("\nwritten", os.path.join(out, "support_cutting.png"))


if __name__ == "__main__":
    sys.exit(main())
