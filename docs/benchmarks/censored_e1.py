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
"""E1 of `docs/censoring-and-em.md`: does the Tobit term earn its place?

Walker Lake's V, every sample under a percentile of the samples reported as
that percentile (a detection limit). Four arms: the limit halved and taken
as a value (substitution), the censored samples dropped, the exact Tobit
term, and the Tobit term from a warping started on the halved limits
(`tobit_start`). Every arm is scored against the exhaustive grid: the
field's mean and spatial variance, the share below three cut-offs about the
limit, and CRPS and 90% coverage of the grid's values from the
realizations; the mean, CRPS and coverage also within `--near` of a
sample, where the data speak.

Walker's samples crowd the high ground (their mean is 1.6 times the
field's), so the samples are declustered first (`decluster`, on V): the
warpings start from the declustered values, and otherwise every arm's prior
mean would sit on the crowded ground and the field's error away from the
data would swamp what the arms do with the limits.

    python censored_e1.py run OUT.json [--smoke] [--limits 0.3 0.5]
                                       [--seeds 0 1 ...] [--arms ...]
    python censored_e1.py report OUT.json

`run` appends one record per (limit, arm, seed) and skips those already in
the file, so a run cut short resumes where it stopped.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

import geoml
import geoml.likelihood as lk
import geoml.warping as wp

ARMS = ("substitution", "drop", "tobit", "tobit_start")


def arm_data(point, limit, arm):
    """The samples as the arm sees them, under the variable `Vc`."""
    values = np.asarray(point.variables["V"].measurements.values, float)
    below = values < limit
    if arm in ("substitution", "tobit_start"):
        point.add_continuous_variable("Vc", np.where(below, limit / 2, values))
    elif arm == "drop":
        point.add_continuous_variable("Vc", np.where(below, np.nan, values))
    else:
        point.add_continuous_variable(
            "Vc", np.where(below, limit, values), censoring=-(below * 1.0))
    return int(below.sum())


def fit(point, grid, seed, iterations, step, swap=None):
    """The model, built on `point` (its warping started there) and trained
    on `swap` where given."""
    geoml.set_seed(seed)
    inducing = geoml.data.inducing.from_grid(grid, step)
    gp = geoml.latent.BasicGP(
        geoml.latent.BasicInput(
            inducing, transform=geoml.transform.Isotropic(50.0)),
        size=1, kernel=geoml.kernels.Exponential())
    model = geoml.models.VGPNetwork(
        point, "Vc", lk.Gaussian(wp.ChainedWarping(
            wp.BoxCox(1, shift=1.0), wp.ZScore(1))), gp,
        options=geoml.models.GPOptions(verbose=False))
    if swap is not None:
        model._set_data(swap)
    model.train_full(iterations)
    return model


def score(model, target, truth, limit, n_sim, near):
    """Predict into a fresh `target` and score its realizations, everywhere
    and at the locations `near` marks."""
    model.predict(target, n_sim=n_sim)
    variable = target.variables["Vc"]
    sims = np.stack([np.asarray(variable.simulation(i).values, float)
                     for i in range(n_sim)], axis=1)
    prediction = np.asarray(variable.prediction.values, float)
    cuts = {"0.5dl": limit / 2, "dl": limit, "1.5dl": 1.5 * limit}
    _, cover = geoml.metrics.coverage(truth, sims, [0.9])
    return dict(
        mean=float(prediction.mean()),
        variance=float(np.mean(np.var(sims, axis=0))),
        below={k: float(np.mean(sims < c)) for k, c in cuts.items()},
        crps=float(geoml.metrics.crps(truth, sims)),
        coverage90=float(np.asarray(cover).ravel()[0]),
        near_mean=float(prediction[near].mean()),
        near_crps=float(geoml.metrics.crps(truth[near], sims[near])),
        near_coverage90=float(np.asarray(geoml.metrics.coverage(
            truth[near], sims[near], [0.9])[1]).ravel()[0]),
        noise=float(model.likelihoods[0].parameters["noise"]
                    .get_value().numpy().ravel()[0]))


def run(args):
    sys.path.insert(0, "/mnt/c/Repos/RockAnalytica/agent_instructions/tools")
    from progress_page import Progress

    done = []
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = json.load(f)
    have = {(r["fraction"], r["arm"], r["seed"]) for r in done}

    point, grid = geoml.datasets.walker()
    truth_all = np.asarray(grid.variables["V"].measurements.values, float)
    values = np.asarray(point.variables["V"].measurements.values, float)
    if args.smoke:
        # a quarter of the grid at every other cell, for the timing
        keep = (np.arange(truth_all.size) % 4) == 0
        coords = grid.coordinates[keep]
        target = geoml.data.PointData.from_array(coords, ["X", "Y"])
        truth = truth_all[keep]
    else:
        target, truth = grid, truth_all
    coords = np.asarray(target.coordinates, float)
    near = cKDTree(np.asarray(point.coordinates, float)).query(coords)[0] \
        <= args.near

    jobs = [(f, a, s) for f in args.limits for a in args.arms
            for s in args.seeds if (f, a, s) not in have]
    out_dir = os.path.dirname(os.path.abspath(args.out))
    with Progress(total=len(jobs), title="E1 " + os.path.basename(args.out),
                  out_dir=out_dir) as p:
        for fraction, arm, seed in jobs:
            limit = float(np.quantile(values, fraction))
            work = geoml.datasets.walker()[0]
            work.decluster(on="V")
            n_below = arm_data(work, limit, arm)
            swap = None
            if arm == "tobit_start":
                swap = geoml.datasets.walker()[0]
                arm_data(swap, limit, "tobit")
            start = time.perf_counter()
            model = fit(work, grid, seed, args.iterations, args.step, swap)
            trained = time.perf_counter() - start
            if isinstance(target, geoml.data.PointData):
                target = geoml.data.PointData.from_array(
                    target.coordinates, ["X", "Y"])
            else:
                target = geoml.data.Grid2D(start=[1, 1], n=[260, 300],
                                           step=[1, 1])
            record = score(model, target, truth, limit, args.n_sim, near)
            record.update(fraction=fraction, arm=arm, seed=seed,
                          limit=limit, n_below=n_below,
                          train_s=trained,
                          total_s=time.perf_counter() - start,
                          bound=float(model.training_log[-1]))
            done.append(record)
            with open(args.out, "w") as f:
                json.dump(done, f, indent=1)
            p.update(crps=record["crps"], arm=arm, fraction=fraction)


def report(args):
    with open(args.out) as f:
        done = json.load(f)
    point, grid = geoml.datasets.walker()
    truth = np.asarray(grid.variables["V"].measurements.values, float)
    near = cKDTree(np.asarray(point.coordinates, float)).query(
        np.asarray(grid.coordinates, float))[0] <= args.near
    for fraction in sorted({r["fraction"] for r in done}):
        limit = [r for r in done if r["fraction"] == fraction][0]["limit"]
        print("\nlimit at the %d%% percentile (%.1f); truth: mean %.1f, "
              "variance %.0f, below 0.5dl/dl/1.5dl %.3f/%.3f/%.3f" % (
                  100 * fraction, limit, truth.mean(), truth.var(),
                  np.mean(truth < limit / 2), np.mean(truth < limit),
                  np.mean(truth < 1.5 * limit)))
        print("within %g of a sample (%.0f%% of the grid): truth mean %.1f"
              % (args.near, 100 * near.mean(), truth[near].mean()))
        print("%-13s %4s %14s %14s %20s %14s %12s %9s" % (
            "arm", "n", "mean", "variance", "below .5dl/dl/1.5dl",
            "crps", "coverage90", "train s"))
        for arm in ARMS:
            rows = [r for r in done if r["fraction"] == fraction
                    and r["arm"] == arm]
            if not rows:
                continue

            def ms(key, fmt):
                v = np.array([r[key] for r in rows])
                return (fmt + "±" + fmt) % (v.mean(), v.std())
            below = "/".join("%.3f" % np.mean([r["below"][k] for r in rows])
                             for k in ("0.5dl", "dl", "1.5dl"))
            print("%-13s %4d %14s %14s %20s %14s %12s %9.0f" % (
                arm, len(rows), ms("mean", "%.1f"), ms("variance", "%.0f"),
                below, ms("crps", "%.2f"), ms("coverage90", "%.3f"),
                np.mean([r["train_s"] for r in rows])))
        if "near_crps" in rows[0]:
            for arm in ARMS:
                rows = [r for r in done if r["fraction"] == fraction
                        and r["arm"] == arm]
                if not rows:
                    continue
                print("  near %-13s mean %.1f±%.1f  crps %.2f±%.2f  "
                      "coverage90 %.3f" % (
                          arm, np.mean([r["near_mean"] for r in rows]),
                          np.std([r["near_mean"] for r in rows]),
                          np.mean([r["near_crps"] for r in rows]),
                          np.std([r["near_crps"] for r in rows]),
                          np.mean([r["near_coverage90"] for r in rows])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("out")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limits", type=float, nargs="+", default=[0.3, 0.5])
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--seeds", type=int, nargs="+",
                        default=list(range(10)))
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--step", type=float, default=10.0)
    parser.add_argument("--n_sim", type=int, default=50)
    parser.add_argument("--near", type=float, default=10.0)
    args = parser.parse_args()
    (run if args.command == "run" else report)(args)
