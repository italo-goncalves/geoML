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

"""Why a rock type's `uncertainty` on a refined Block Set does not grow
with the distance from the data (Assen, GeoScape run "Run 10 - sharpness
5": a `CategoryMapIndicator` of six rocks on two latents, a Matern 3/2 GP
reading a five-step `GPWalk`, two experts under coverage weights).

A categorical's `uncertainty` is `sqrt(sum_k p_k var_k * entropy)`. Four
measurements separate the candidate causes:

1. the stored Block Set: `uncertainty`, `entropy`, the latent variance and
   the largest probability against the distance from each block's centre
   to the nearest sample, by block size;
2. the coarsest lattice (20 m blocks) predicted as blocks, and the same
   ground predicted as points at the blocks' own sub-block centres;
3. transects at point support leaving the data's centre in eight
   directions: every factor, the walk's variance and the expert weights;
4. the rock leaf's moments on the block route for blocks of every size:
   the variance, the explained variance and their sum.

and a fifth checks the fix:

5. the Block Set predicted again by this geoML, whose categoricals weigh
   the entropy on a support by the share of the support's own prior left
   unexplained (roadmap item S).

Usage: python rock_uncertainty_distance.py BLOCKS MODEL [WORK]

`BLOCKS` is a copy of the Block Set's store and `MODEL` a copy of the run's
model store -- never the GeoScape project itself: `load_model` opens a
model's containers for writing. `WORK` (default: a temporary folder) keeps
each stage's numbers, so a rerun redraws without predicting. Writes
figures/rock_uncertainty_*.png and figures/rock_uncertainty_distance.txt.
About 7 minutes on an RTX 4060 Ti, most of it stage 2.

Measured 2026-12-18 on geoML 0.12.2 (the record is
figures/rock_uncertainty_distance.txt):

- far from the data a block's latent variance stops at a ceiling set by its
  size -- 0.992, 0.965, 0.903 and 0.758 for blocks of 2.5, 5, 10 and 20 m
  -- while points at the 20 m blocks' own sub-block centres reach 0.999;
- on the block route each sub-block is a ball of its own variance
  (`docs/support.md`, D6), read against itself as two independent draws
  (`_support_pairs`), so its prior variance is that of its mean: variance
  plus explained variance equals the ceiling, and their ratio reaches 1.00
  far from the data at every size;
- at points the latent variance grows monotonically once a transect leaves
  the data; the expert weights flip from one expert to the other with no
  step in it; the entropy overshoots the far field's (0.80, the rule's
  shares rather than 1/N) by up to 0.06 at mid-distance;
- predicted again with the share of the support's own prior (stage 5),
  every size reads 0.888-0.898 beyond 60 m, where the stored columns read
  0.776-0.892, and the entropy and variance are unchanged to the bit.
"""
import os
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import geoml  # noqa: E402
import geoml.latent as latent  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIGURES = os.path.join(HERE, "figures")
VARIABLE = "Simple Rock"
SIZES = [2.5, 5.0, 10.0, 20.0]
COLOURS = dict(zip(SIZES, plt.cm.viridis([0.0, 0.33, 0.66, 0.92])))
BINS = np.array([0, 2.5, 5, 7.5, 10, 15, 20, 30, 40, 60, 80, 160])
LOG = []


def say(text=""):
    print(text)
    LOG.append(text)


def rock_columns(container, labels):
    """The rock's stored columns: uncertainty, entropy, the probabilities
    and the probability-weighted latent variance the uncertainty reads."""
    def get(path):
        return np.asarray(container.values(VARIABLE + "/" + path),
                          dtype=float)
    prob = np.stack([get(label + "/probability") for label in labels], 1)
    var = np.stack([get(label + "/indicator_variance")
                    for label in labels], 1)
    return dict(unc=get("uncertainty"), ent=get("entropy"), prob=prob,
                var=(var * prob).sum(1))


def binned(y, d, mask, bins=BINS):
    """(bins, 3): the 10th, 50th and 90th percentile of `y` per distance
    bin, NaN where a bin holds fewer than 20 locations."""
    out = []
    for low, high in zip(bins[:-1], bins[1:]):
        m = mask & (d >= low) & (d < high)
        out.append(np.percentile(y[m], [10, 50, 90]) if m.sum() >= 20
                   else [np.nan] * 3)
    return np.array(out)


def points(x):
    return geoml.data.PointData(pd.DataFrame(x, columns=list("XYZ")),
                                list("XYZ"))


def cached(work, name, compute):
    path = os.path.join(work, name + ".npz")
    if not os.path.exists(path):
        np.savez(path, **compute())
    return dict(np.load(path))


def stage_blocks(blocks, labels, tree):
    """1: the stored columns against the distance to the nearest sample."""
    out = rock_columns(blocks, labels)
    out["x"] = np.asarray(blocks.coordinates)
    out["size"] = np.asarray(blocks.block_size)[:, 0]
    out["d"] = tree.query(out["x"])[0]
    return out


def stage_same_ground(model, blocks_store, labels, tree):
    """2: the 20 m lattice as blocks, and as points at its sub-blocks."""
    box = blocks_store.bounding_box
    corner = np.asarray(box.min, float).ravel()
    top = 20.0
    n = np.round((np.asarray(box.max, float).ravel() - corner)
                 / top).astype(int)
    coarse = geoml.data.BlockSet3D(corner + top / 2, n, [top] * 3,
                                   discretization=(2, 2, 2), max_levels=3)
    model.predict(coarse, n_sim=25)
    sub = np.asarray(coarse.get_batched_coordinates(
        np.arange(coarse.n_data))[0])
    at_points = points(sub)
    model.predict(at_points, n_sim=25)
    b = rock_columns(coarse, labels)
    p = rock_columns(at_points, labels)
    m = len(sub) // coarse.n_data
    x = np.asarray(coarse.coordinates)
    return dict(d=tree.query(x)[0],
                **{"block_" + k: v for k, v in b.items()},
                **{"points_" + k: v.reshape(coarse.n_data, m, *v.shape[1:])
                   .mean(1) for k, v in p.items()})


DIRECTIONS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def stage_transects(model, labels, tree):
    """3: eight horizontal lines from the data's centre, at points."""
    xd = np.asarray(model.data.coordinates)
    centre = np.median(xd, axis=0)
    step = np.linspace(0.0, 200.0, 401)
    lines = []
    for azimuth in range(0, 360, 45):
        u = np.array([np.sin(np.radians(azimuth)),
                      np.cos(np.radians(azimuth)), 0.0])
        lines.append(centre + step[:, None] * u)
    x = np.concatenate(lines)
    line = points(x)
    model.predict(line, n_sim=25)
    out = rock_columns(line, labels)
    leaf = model.leaves[list(model.variables).index(VARIABLE)]
    for node, name in [(leaf, "leaf"), (leaf.parent, "walk")]:
        model.predict_node(node, line, n_sim=4, name=name)
        parts = list(line.variables[name].labels)
        out[name + "_var"] = np.stack(
            [np.asarray(line.values("%s/%s/latent_variance" % (name, p)),
                        float) for p in parts], 1)
    out["weights"] = model.expert_weights(line)
    out["d"] = tree.query(x)[0]
    out["s"] = np.tile(step, len(lines))
    out["line"] = np.repeat(np.arange(len(lines)), len(step))
    return out


def stage_block_route(model, blocks, first, per_size=600):
    """4: the rock leaf's moments at every sub-block, block by block."""
    k = list(model.variables).index(VARIABLE)
    rng = np.random.default_rng(0)
    rows = np.concatenate([
        np.sort(rng.choice(np.flatnonzero(first["size"] == s),
                           min(per_size, int((first["size"] == s).sum())),
                           replace=False)) for s in SIZES])
    with model._propagation(rows=model._prediction_rows()):
        latent.refresh_cached(model.leaves, model.options.jitter,
                              owner=model)
    var, explained, share = [], [], []
    import tensorflow as tf
    for start in range(0, len(rows), 200):
        batch = rows[start:start + 200]
        support = model._predicted_support(blocks, batch)
        x = tf.constant(np.asarray(blocks.coordinates[batch]), tf.float64)
        with model._propagation(rows=model._prediction_rows()):
            forward = model._forward(
                x, None, 4, model.options.seed,
                support=tuple(tf.constant(a, tf.float64) for a in support))
        m = support[1].shape[1]
        v = forward[1][k].numpy().reshape(len(batch), m, -1)
        e = forward[3][k].numpy().reshape(len(batch), m, -1)
        var.append(v.mean(axis=(1, 2)))
        explained.append(e.mean(axis=(1, 2)))
        share.append((v / (v + e)).mean(axis=(1, 2)))
    return dict(rows=rows, var=np.concatenate(var),
                explained=np.concatenate(explained),
                share=np.concatenate(share))


def stage_repredicted(model, blocks_path, labels, tree):
    """5: the Block Set predicted again by this geoML, into a read-only copy
    (what a prediction writes is held in memory, the store untouched)."""
    blocks = geoml.data.PointData.open(blocks_path, mode="r")
    model.predict(blocks)
    return stage_blocks(blocks, labels, tree)


def figure_blocks(first):
    mid = 0.5 * (BINS[1:] + BINS[:-1])
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    panels = [("uncertainty", first["unc"]), ("entropy", first["ent"]),
              ("latent variance, probability-weighted", first["var"]),
              ("largest probability", first["prob"].max(1))]
    for ax, (title, y) in zip(axes.flat, panels):
        for s in SIZES:
            q = binned(y, first["d"], first["size"] == s)
            ax.plot(mid, q[:, 1], "-o", ms=3, color=COLOURS[s],
                    label="%g m blocks" % s)
            ax.fill_between(mid, q[:, 0], q[:, 2], color=COLOURS[s],
                            alpha=0.12)
        ax.set_title(title)
        ax.set_xlabel("distance from the block's centre to the nearest "
                      "sample (m)")
    axes[0, 0].legend()
    fig.suptitle("Stored Block Set: median and 10-90% band per distance bin")
    fig.savefig(os.path.join(FIGURES, "rock_uncertainty_blocks.png"),
                dpi=110)
    plt.close(fig)


def figure_same_ground(same):
    bins = np.array([0, 10, 20, 30, 40, 60, 80, 160])
    mid = 0.5 * (bins[1:] + bins[:-1])
    everywhere = np.ones_like(same["d"], bool)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    for ax, key, title in zip(axes, ["var", "unc", "ent"],
                              ["latent variance", "uncertainty", "entropy"]):
        for prefix, label, colour in [
                ("block_", "20 m blocks", COLOURS[20.0]),
                ("points_", "points at their sub-blocks (mean of 8)",
                 "C3")]:
            q = binned(same[prefix + key], same["d"], everywhere, bins)
            ax.plot(mid, q[:, 1], "-o", ms=3, color=colour, label=label)
            ax.fill_between(mid, q[:, 0], q[:, 2], color=colour, alpha=0.15)
        ax.set_title(title)
        ax.set_xlabel("distance to the nearest sample (m)")
    axes[0].legend()
    fig.suptitle("The same ground, as 1248 blocks of 20 m and as points")
    fig.savefig(os.path.join(FIGURES, "rock_uncertainty_same_ground.png"),
                dpi=110)
    plt.close(fig)


def figure_transects(tr):
    fig, axes = plt.subplots(4, 2, figsize=(13, 13), sharex=True,
                             constrained_layout=True)
    for i, ax in enumerate(axes.T.flat):
        m = tr["line"] == i
        s = tr["s"][m]
        ax.plot(s, tr["unc"][m], color="k", label="uncertainty")
        ax.plot(s, tr["var"][m], color="C0", label="latent variance")
        ax.plot(s, tr["ent"][m], color="C1", label="entropy")
        ax.plot(s, tr["weights"][m][:, 0], ":", color="C2",
                label="weight of expert 1")
        walk = tr["walk_var"][m].mean(1)
        ax.plot(s, walk / walk.max(), "--", color="C4",
                label="walk variance / its largest")
        twin = ax.twinx()
        twin.plot(s, tr["d"][m], color="0.6", lw=0.8)
        twin.set_ylabel("distance to the nearest sample (m)", color="0.5")
        ax.set_ylim(-0.02, 1.05)
        ax.set_title("transect %s" % DIRECTIONS[i])
    axes[0, 0].legend(fontsize=7, loc="lower right")
    for ax in axes[-1]:
        ax.set_xlabel("position from the data's centre (m)")
    fig.suptitle("At point support, along eight lines leaving the data")
    fig.savefig(os.path.join(FIGURES, "rock_uncertainty_transects.png"),
                dpi=90)
    plt.close(fig)


def figure_block_route(first, route):
    bins = np.array([0, 10, 20, 30, 40, 60, 160])
    mid = 0.5 * (bins[1:] + bins[:-1])
    d = first["d"][route["rows"]]
    size = first["size"][route["rows"]]
    unc = first["unc"][route["rows"]]
    var = first["var"][route["rows"]]
    shared = unc * np.sqrt(route["share"] / var)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    panels = [(axes[0], route["var"], "latent variance (as stored)"),
              (axes[0], route["var"] + route["explained"], None),
              (axes[1], route["share"], "variance / (variance + explained)"),
              (axes[2], shared, "uncertainty with that share")]
    for ax, y, title in panels:
        for s in SIZES:
            q = binned(y, d, size == s, bins)
            dashed = title is None
            ax.plot(mid, q[:, 1], "--" if dashed else "-o", ms=3,
                    color=COLOURS[s],
                    label=None if dashed else "%g m blocks" % s)
        if title is not None:
            ax.set_title(title)
        ax.set_xlabel("distance to the nearest sample (m)")
    axes[0].plot([], [], "--", color="0.4",
                 label="variance + explained,\nthe sub-block's own prior")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("The block route, 600 blocks of each size")
    fig.savefig(os.path.join(FIGURES, "rock_uncertainty_block_route.png"),
                dpi=110)
    plt.close(fig)


def figure_repredicted(first, again):
    mid = 0.5 * (BINS[1:] + BINS[:-1])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True,
                             constrained_layout=True)
    for ax, columns, title in [
            (axes[0], first, "as stored (geoML 0.12.2)"),
            (axes[1], again, "predicted again: the share of the\n"
                             "support's own prior (roadmap item S)")]:
        for s in SIZES:
            q = binned(columns["unc"], columns["d"], columns["size"] == s)
            ax.plot(mid, q[:, 1], "-o", ms=3, color=COLOURS[s],
                    label="%g m blocks" % s)
            ax.fill_between(mid, q[:, 0], q[:, 2], color=COLOURS[s],
                            alpha=0.12)
        ax.set_title(title)
        ax.set_xlabel("distance from the block's centre to the nearest "
                      "sample (m)")
    axes[0].set_ylabel("uncertainty")
    axes[0].legend(loc="lower right")
    fig.suptitle("The rock's uncertainty on the Block Set, median and "
                 "10-90% band per distance bin")
    fig.savefig(os.path.join(FIGURES, "rock_uncertainty_repredicted.png"),
                dpi=110)
    plt.close(fig)


def report(first, same, tr, route, again):
    mid = 0.5 * (BINS[1:] + BINS[:-1])
    say("Stage 1: stored Block Set, median per distance bin (m): %s"
        % " ".join("%g" % b for b in BINS[1:]))
    for key in ["unc", "ent", "var"]:
        for s in [None] + SIZES:
            mask = np.ones_like(first["d"], bool) if s is None \
                else first["size"] == s
            q = binned(first[key], first["d"], mask)[:, 1]
            say("  %-4s %-4s %s" % (key, "all" if s is None else "%g" % s,
                                    " ".join("%5.3f" % v for v in q)))
    say("  blocks per size: %s" % {s: int((first["size"] == s).sum())
                                   for s in SIZES})
    del mid
    far = same["d"] > 60
    say("\nStage 2: 20 m lattice, %d blocks, %d over 60 m from a sample"
        % (len(same["d"]), far.sum()))
    for key in ["var", "unc", "ent"]:
        say("  %s far: blocks %.3f, points at their sub-blocks %.3f"
            % (key, np.median(same["block_" + key][far]),
               np.median(same["points_" + key][far])))
    say("\nStage 3: transects at points, after the line leaves the data "
        "for good")
    for i, name in enumerate(DIRECTIONS):
        m = tr["line"] == i
        d = tr["d"][m]
        back = np.flatnonzero(np.diff(d) < 0)
        start = back[-1] + 1 if len(back) else 0
        var, unc, ent = (tr[k][m][start:] for k in ["var", "unc", "ent"])
        say("  %-2s from %5.1f m: variance %.3f -> %.3f (largest step down "
            "%.4f); uncertainty %.3f -> %.3f (peak %.3f); entropy peak "
            "%.3f, far %.3f" % (name, d[start], var[0], var[-1],
                                -min(np.diff(var).min(), 0.0), unc[0],
                                unc[-1], unc.max(), ent.max(), ent[-1]))
    say("\nStage 4: block route (median per size, beyond 60 m and all)")
    d = first["d"][route["rows"]]
    size = first["size"][route["rows"]]
    stored = first["var"][route["rows"]]
    say("  block route variance against the stored column: max |diff| "
        "%.1e" % np.max(np.abs(route["var"] - stored)))
    for s in SIZES:
        m = size == s
        f = m & (d > 60)
        say("  %4g m: far variance %.3f, variance + explained %.3f, "
            "share %.3f (n far = %d)" % (
                s, np.median(route["var"][f]),
                np.median((route["var"] + route["explained"])[f]),
                np.median(route["share"][f]), f.sum()))
    say("\nStage 5: the Block Set predicted again, uncertainty, median "
        "per distance bin (m): %s" % " ".join("%g" % b for b in BINS[1:]))
    for s in [None] + SIZES:
        mask = np.ones_like(again["d"], bool) if s is None \
            else again["size"] == s
        q = binned(again["unc"], again["d"], mask)[:, 1]
        say("  unc  %-4s %s" % ("all" if s is None else "%g" % s,
                                " ".join("%5.3f" % v for v in q)))
    for key in ["ent", "var"]:
        say("  %s against the stored column: max |diff| %.1e"
            % (key, np.max(np.abs(again[key] - first[key]))))
    with open(os.path.join(FIGURES, "rock_uncertainty_distance.txt"),
              "w", encoding="utf8") as handle:
        handle.write("\n".join(LOG) + "\n")


def main(blocks_path, model_path, work):
    os.makedirs(work, exist_ok=True)
    model = geoml.persistence.load_model(model_path)
    blocks = geoml.data.PointData.open(blocks_path, mode="r")
    labels = [str(label) for label in blocks.variables[VARIABLE].labels]
    tree = cKDTree(np.asarray(model.data.coordinates))
    first = cached(work, "blocks",
                   lambda: stage_blocks(blocks, labels, tree))
    same = cached(work, "same_ground",
                  lambda: stage_same_ground(model, blocks, labels, tree))
    tr = cached(work, "transects",
                lambda: stage_transects(model, labels, tree))
    route = cached(work, "block_route",
                   lambda: stage_block_route(model, blocks, first))
    again = cached(work, "repredicted",
                   lambda: stage_repredicted(model, blocks_path, labels,
                                             tree))
    os.makedirs(FIGURES, exist_ok=True)
    figure_blocks(first)
    figure_same_ground(same)
    figure_transects(tr)
    figure_block_route(first, route)
    figure_repredicted(first, again)
    report(first, same, tr, route, again)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2],
         sys.argv[3] if len(sys.argv) > 3 else tempfile.mkdtemp())
