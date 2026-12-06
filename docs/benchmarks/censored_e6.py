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
"""E6 of `docs/censoring-and-em.md`: the trainers agree under `train_sem`.

E3's data -- Walker Lake's (V, U), U unmeasured at 195 samples, V censored
below its 30th percentile -- under the mixing chain
`BoxCox -> RobustPCA -> ZScore`, on four experts, trained by `train_sem`
with the arm E2 chose and each of the three trainers as the M-step. Passes
if the noise and the held-out scores (a quarter of the exhaustive grid)
lie within one another's seed spread.

    python censored_e6.py run OUT.json [--seeds 0 1 2] [--cycles 20]
                                       [--iterations 50] [--average 0]
                                       [--reset] [--smoke]
    python censored_e6.py report OUT.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import geoml
import geoml.likelihood as lk
import geoml.warping as wp

METHODS = ("full", "svi", "expert")


def data():
    point, grid = geoml.datasets.walker()
    point.decluster(on="V")
    v = np.asarray(point.variables["V"].measurements.values, float)
    u = np.asarray(point.variables["U"].measurements.values, float)
    limit = float(np.quantile(v, 0.3))
    below = v < limit
    codes = np.zeros((point.n_data, 2))
    codes[:, 0] = -1.0 * below
    point.add_vector_variable("VU", ["V", "U"],
                              np.c_[np.where(below, limit, v), u],
                              censoring=codes)
    return point, grid


def build(point, grid, seed):
    geoml.set_seed(seed)
    inducing = geoml.data.inducing.from_grid(grid, 10.0)
    gp = geoml.latent.BasicGP(
        geoml.latent.BasicInput(
            geoml.data.inducing.experts(inducing, 4, seed=0),
            transform=geoml.transform.Isotropic(50.0)),
        size=2, kernel=geoml.kernels.Exponential())
    return geoml.models.VGPNetwork(
        point, "VU", lk.Gaussian(wp.ChainedWarping(
            wp.BoxCox(2, shift=1.0), wp.RobustPCA(2), wp.ZScore(2))), gp,
        options=geoml.models.GPOptions(verbose=False,
                                       training_batch_size=120))


def scores(model, grid, n_sim):
    keep = (np.arange(grid.n_data) % 4) == 0
    target = geoml.data.PointData.from_array(
        np.asarray(grid.coordinates)[keep], ["X", "Y"])
    model.predict(target, n_sim=n_sim)
    out = {}
    for c in ("V", "U"):
        truth = np.asarray(grid.variables[c].measurements.values, float)[keep]
        part = target.variables["VU"].components[c]
        sims = np.stack([np.asarray(part.simulation(i).values, float)
                         for i in range(n_sim)], axis=1)
        _, cover = geoml.metrics.coverage(truth, sims, [0.9])
        out[c] = dict(crps=float(geoml.metrics.crps(truth, sims)),
                      coverage90=float(np.asarray(cover).ravel()[0]))
    return out


def run(args):
    sys.path.insert(0, "/mnt/c/Repos/RockAnalytica/agent_instructions/tools")
    from progress_page import Progress

    done = []
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = json.load(f)
    have = {(r["method"], r["seed"]) for r in done}
    jobs = [(m, s) for s in args.seeds for m in METHODS
            if (m, s) not in have]
    if not jobs:
        return
    with Progress(total=len(jobs), title="E6 " + os.path.basename(args.out),
                  out_dir=os.path.dirname(os.path.abspath(args.out))) as p:
        for method, seed in jobs:
            point, grid = data()
            model = build(point, grid, seed)
            start = time.perf_counter()
            model.train_sem(args.cycles, args.iterations, method=method,
                            average=args.average,
                            reset_optimizer=args.reset)
            record = dict(method=method, seed=seed,
                          train_s=time.perf_counter() - start,
                          noise=np.asarray(model.likelihoods[0]
                                           .parameters["noise"].get_value())
                          .ravel().tolist(),
                          **scores(model, grid, args.n_sim))
            done.append(record)
            with open(args.out, "w") as f:
                json.dump(done, f, indent=1)
            p.update(method=method, crps_v=record["V"]["crps"])


def report(args):
    with open(args.out) as f:
        done = json.load(f)
    print("%-7s %3s %6s %-20s %-15s %-15s" % (
        "method", "n", "s", "noise", "V crps / cov", "U crps / cov"))
    for method in METHODS:
        rows = [r for r in done if r["method"] == method]
        if not rows:
            continue
        noise = np.array([r["noise"] for r in rows])

        def cell(c):
            x = np.array([r[c]["crps"] for r in rows])
            return "%.2f±%.2f %.2f" % (
                x.mean(), x.std(),
                np.mean([r[c]["coverage90"] for r in rows]))
        print("%-7s %3d %6.0f %-20s %-15s %-15s" % (
            method, len(rows), np.mean([r["train_s"] for r in rows]),
            " ".join("%.3f±%.3f" % (m, s) for m, s in
                     zip(noise.mean(0), noise.std(0))),
            cell("V"), cell("U")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("out")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--average", type=int, default=5)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--n_sim", type=int, default=50)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.cycles, args.iterations, args.seeds, args.n_sim = 2, 5, [0], 10
    (run if args.command == "run" else report)(args)
