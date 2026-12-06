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
"""E3 and E4 of `docs/censoring-and-em.md`: partial rows and detection
limits under a chain that mixes the columns.

Walker Lake's (V, U) as one vector variable, U unmeasured at 195 of the 470
samples, declustered on V. E3 trains on that as it is; E4 also censors V
below its samples' 30th percentile. Arms:

- `drop`: the mixing chain `BoxCox -> RobustPCA -> ZScore`, which cannot
  score a partial row or a limit, so they are left out (what geoML did);
- `sem`: the same chain trained by stochastic EM, the unseen entries
  completed every cycle;
- `exact`: the elementwise chain `BoxCox -> ZScore`, which scores partial
  rows and limits exactly -- the reference;
- `substitution` (E4 only): the mixing chain with the censored V at half
  its limit.

Every sample lies on a node of the exhaustive grid, so the unseen entries'
truth is known. Scored there (U where unmeasured, V where censored), and
on a quarter of the grid for both, by CRPS and 90% coverage.

    python censored_e3.py run OUT.json [--limit 0.3] [--arms ...]
                                       [--seeds 0 1 2] [--smoke]
    python censored_e3.py report OUT.json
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

ARMS = ("drop", "sem", "exact", "substitution")


def data(limit_fraction, arm):
    point, grid = geoml.datasets.walker()
    point.decluster(on="V")
    v = np.asarray(point.variables["V"].measurements.values, float)
    u = np.asarray(point.variables["U"].measurements.values, float)
    codes = np.zeros((point.n_data, 2))
    limit = None
    if limit_fraction:
        limit = float(np.quantile(v, limit_fraction))
        below = v < limit
        if arm == "substitution":
            v = np.where(below, limit / 2, v)
        else:
            v = np.where(below, limit, v)
            codes[:, 0] = -(below * 1.0)
    point.add_vector_variable("VU", ["V", "U"], np.c_[v, u],
                              censoring=codes)
    return point, grid, limit


def build(point, grid, seed, mixing):
    geoml.set_seed(seed)
    gp = geoml.latent.BasicGP(
        geoml.latent.BasicInput(
            geoml.data.inducing.from_grid(grid, 10.0),
            transform=geoml.transform.Isotropic(50.0)),
        size=2, kernel=geoml.kernels.Exponential())
    links = [wp.BoxCox(2, shift=1.0)]
    links += [wp.RobustPCA(2), wp.ZScore(2)] if mixing else [wp.ZScore(2)]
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
    arms = [a for a in args.arms if a != "substitution" or args.limit]
    jobs = [(a, s) for a in arms for s in args.seeds if (a, s) not in have]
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
    with Progress(total=len(jobs), title="E3 " + os.path.basename(args.out),
                  out_dir=os.path.dirname(os.path.abspath(args.out))) as p:
        for arm, seed in jobs:
            work, _, limit = data(args.limit, arm)
            model = build(work, grid, seed, mixing=arm != "exact")
            start = time.perf_counter()
            if arm == "sem":
                model.train_sem(args.total // args.iterations,
                                args.iterations)
            else:
                model.train_full(args.total)
            record = dict(arm=arm, seed=seed, limit=limit,
                          train_s=time.perf_counter() - start)
            at = realizations(model, point.coordinates, args.n_sim)
            record["u_unseen"] = scores(truth["U"][node[~u_seen]],
                                        at["U"][~u_seen])
            if limit is not None:
                below = v_all < limit
                record["v_censored"] = scores(truth["V"][node[below]],
                                              at["V"][below])
            grid_sims = realizations(model, grid_coords[keep], args.n_sim)
            for c in ("V", "U"):
                record["grid_" + c] = scores(truth[c][keep], grid_sims[c])
            done.append(record)
            with open(args.out, "w") as f:
                json.dump(done, f, indent=1)
            p.update(arm=arm, u_crps=record["u_unseen"]["crps"])


def report(args):
    with open(args.out) as f:
        done = json.load(f)
    keys = [k for k in ("u_unseen", "v_censored", "grid_V", "grid_U")
            if k in done[0]]
    print("%-13s %3s %8s | " % ("arm", "n", "train s")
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
        print("%-13s %3d %8.0f | " % (arm, len(rows),
                                      np.mean([r["train_s"] for r in rows]))
              + " | ".join("%-26s" % c for c in cells))
    print("truth means: " + ", ".join(
        "%s %.1f" % (k, done[0][k]["truth_mean"]) for k in keys))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("out")
    parser.add_argument("--limit", type=float, default=0.0,
                        help="V's detection limit as a quantile of its "
                             "samples (E4); 0 for none (E3)")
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
