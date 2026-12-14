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
"""E7 of `docs/censoring-and-em.md`: E1's detection limits under a chain
that mixes the columns and under one that drops a dimension.

Walker Lake's (V, U) as one vector variable, U unmeasured at 195 of the 470
samples, declustered on V, V censored below its samples' 30th or 50th
percentile (E4's data at E1's limits). Three chains:

- `elementwise`: `BoxCox -> ZScore`, scored exactly (the reference);
- `mixing`: `BoxCox -> RobustPCA -> ZScore`;
- `lowrank`: `BoxCox -> PCA(2, 1) -> ZScore(1)`, one latent column, the
  discarded direction completed from the variance the data left there.

Under the last two the arms are `drop` (the rows a mixing link cannot
score are left out), `substitution` (the censored V at half its limit,
partial rows still left out) and `sem` (stochastic EM completes both).
Every sample lies on a node of the exhaustive grid, so the unseen entries'
truth is known; scored there (U where unmeasured, V where censored) and on
a quarter of the grid, by CRPS and 90% coverage.

    python censored_e7.py run OUT.json --limit 0.3 [--arms ...]
                                       [--seeds 0 1 2] [--smoke]
    python censored_e7.py report OUT.json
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

ARMS = ("exact",
        "drop_mixing", "substitution_mixing", "sem_mixing",
        "drop_lowrank", "substitution_lowrank", "sem_lowrank")


def data(limit_fraction, substitute):
    point, grid = geoml.datasets.walker()
    point.decluster(on="V")
    v = np.asarray(point.variables["V"].measurements.values, float)
    u = np.asarray(point.variables["U"].measurements.values, float)
    codes = np.zeros((point.n_data, 2))
    limit = float(np.quantile(v, limit_fraction))
    below = v < limit
    if substitute:
        v = np.where(below, limit / 2, v)
    else:
        v = np.where(below, limit, v)
        codes[:, 0] = -(below * 1.0)
    point.add_vector_variable("VU", ["V", "U"], np.c_[v, u],
                              censoring=codes)
    return point, grid, limit


def build(point, grid, seed, chain):
    geoml.set_seed(seed)
    size = 1 if chain == "lowrank" else 2
    gp = geoml.latent.BasicGP(
        geoml.latent.BasicInput(
            geoml.data.inducing.from_grid(grid, 10.0),
            transform=geoml.transform.Isotropic(50.0)),
        size=size, kernel=geoml.kernels.Exponential())
    links = [wp.BoxCox(2, shift=1.0)]
    links += {"elementwise": [wp.ZScore(2)],
              "mixing": [wp.RobustPCA(2), wp.ZScore(2)],
              "lowrank": [wp.PCA(2, n_components=1), wp.ZScore(1)]}[chain]
    return geoml.models.VGPNetwork(
        point, "VU", lk.Gaussian(wp.ChainedWarping(*links)), gp,
        options=geoml.models.GPOptions(verbose=False))


def realizations(model, coords, n_sim):
    target = geoml.data.PointData.from_array(coords, ["X", "Y"])
    model.predict(target, n_sim=n_sim)
    out = {}
    for c in ("V", "U"):
        part = target.variables["VU"].components[c]
        out[c] = np.stack([np.asarray(part.simulation(i).values, float)
                           for i in range(n_sim)], axis=1)
    return out


def scores(truth, sims):
    _, cover = geoml.metrics.coverage(truth, sims, [0.9])
    return dict(crps=float(geoml.metrics.crps(truth, sims)),
                coverage90=float(np.asarray(cover).ravel()[0]),
                mean=float(sims.mean()), truth_mean=float(truth.mean()))


def run(args):
    sys.path.insert(0, "/mnt/c/Repos/RockAnalytica/agent_instructions/tools")
    from progress_page import Progress

    done = []
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = json.load(f)
    have = {(r["arm"], r["seed"]) for r in done}
    jobs = [(a, s) for s in args.seeds for a in args.arms
            if (a, s) not in have]
    if not jobs:
        return
    point, grid = geoml.datasets.walker()
    grid_coords = np.asarray(grid.coordinates, float)
    keep = (np.arange(grid.n_data) % 4) == 0
    node = cKDTree(grid_coords).query(np.asarray(point.coordinates))[1]
    truth = {c: np.asarray(grid.variables[c].measurements.values, float)
             for c in ("V", "U")}
    u_seen = np.isfinite(np.asarray(point.variables["U"].measurements.values,
                                    float))
    v_all = np.asarray(point.variables["V"].measurements.values, float)
    with Progress(total=len(jobs), title="E7 " + os.path.basename(args.out),
                  out_dir=os.path.dirname(os.path.abspath(args.out))) as p:
        for arm, seed in jobs:
            treatment, _, chain = arm.partition("_")
            work, _, limit = data(args.limit, treatment == "substitution")
            model = build(work, grid, seed, chain or "elementwise")
            start = time.perf_counter()
            if treatment == "sem":
                model.train_sem(args.total // args.iterations,
                                args.iterations)
            else:
                model.train_full(args.total)
            record = dict(arm=arm, seed=seed, limit=limit,
                          train_s=time.perf_counter() - start,
                          rows=int(np.any(model.has_value > 0, axis=1).sum()))
            at = realizations(model, point.coordinates, args.n_sim)
            below = v_all < limit
            record["u_unseen"] = scores(truth["U"][node[~u_seen]],
                                        at["U"][~u_seen])
            record["v_censored"] = scores(truth["V"][node[below]],
                                          at["V"][below])
            grid_sims = realizations(model, grid_coords[keep], args.n_sim)
            for c in ("V", "U"):
                record["grid_" + c] = scores(truth[c][keep], grid_sims[c])
            done.append(record)
            with open(args.out, "w") as f:
                json.dump(done, f, indent=1)
            p.update(arm=arm, v_crps=record["v_censored"]["crps"])


def report(args):
    with open(args.out) as f:
        done = json.load(f)
    keys = ("u_unseen", "v_censored", "grid_V", "grid_U")
    print("limit %.1f" % done[0]["limit"])
    print("%-21s %3s %4s %6s | " % ("arm", "n", "rows", "s")
          + " | ".join("%-26s" % (k + ": crps / cov90 / mean") for k in keys))
    for arm in ARMS:
        rows = [r for r in done if r["arm"] == arm]
        if not rows:
            continue
        cells = []
        for k in keys:
            c = np.array([r[k]["crps"] for r in rows])
            cells.append("%7.2f±%5.2f %.3f %6.1f" % (
                c.mean(), c.std(), np.mean([r[k]["coverage90"] for r in rows]),
                np.mean([r[k]["mean"] for r in rows])))
        print("%-21s %3d %4.0f %6.0f | " % (
            arm, len(rows), np.mean([r["rows"] for r in rows]),
            np.mean([r["train_s"] for r in rows]))
              + " | ".join("%-26s" % c for c in cells))
    print("truth means: " + ", ".join(
        "%s %.1f" % (k, done[0][k]["truth_mean"]) for k in keys))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("out")
    parser.add_argument("--limit", type=float, default=0.3,
                        help="V's detection limit as a quantile of its "
                             "samples")
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--total", type=int, default=500)
    parser.add_argument("--iterations", type=int, default=100,
                        help="M-step iterations a cycle")
    parser.add_argument("--n_sim", type=int, default=50)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.total, args.iterations, args.seeds, args.n_sim = 40, 10, [0], 10
    (run if args.command == "run" else report)(args)
