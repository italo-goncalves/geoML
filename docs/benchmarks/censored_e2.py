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
"""E2 of `docs/censoring-and-em.md`: how stochastic EM should complete.

Walker Lake's V with every sample under the samples' median reported as the
median (E1's construction, declustered), under an elementwise chain where the exact
Tobit term is the reference. Stochastic EM (`VGPNetwork._stochastic_em`,
`force=True`) is run with `n_imp` copies of each completed row, a number of
M-step iterations per cycle at a fixed total, and Adam's state carried over
the cycles or reset each one; every run is read twice, at its last cycle's
parameters and at the parameters averaged over the last `--average`
cycles. Scored on a quarter of the exhaustive grid as E1 scores, plus the
noise against the reference's, the share of censored samples predicted
below the limit, the parameters' jitter over the last cycles, the time in
the E- and M-steps and the peak memory.

    python censored_e2.py run OUT.json [--n_imp 1 3 10 30]
                                       [--iterations 20 100] [--total 600]
                                       [--seeds 0 1 2 3 4] [--smoke]
    python censored_e2.py report OUT.json
"""
import argparse
import json
import os
import resource
import sys
import time

import numpy as np

import geoml
import geoml.likelihood as lk
import geoml.warping as wp

FRACTION = 0.5


def walker():
    point, grid = geoml.datasets.walker()
    # declustered as E1 is: the warpings start on the field's distribution
    point.decluster(on="V")
    values = np.asarray(point.variables["V"].measurements.values, float)
    limit = float(np.quantile(values, FRACTION))
    below = values < limit
    point.add_continuous_variable(
        "Vc", np.where(below, limit, values), censoring=-(below * 1.0))
    truth = np.asarray(grid.variables["V"].measurements.values, float)
    keep = (np.arange(truth.size) % 4) == 0
    return point, grid, limit, below, grid.coordinates[keep], truth[keep]


def build(point, grid, seed):
    geoml.set_seed(seed)
    gp = geoml.latent.BasicGP(
        geoml.latent.BasicInput(
            geoml.data.inducing.from_grid(grid, 10.0),
            transform=geoml.transform.Isotropic(50.0)),
        size=1, kernel=geoml.kernels.Exponential())
    return geoml.models.VGPNetwork(
        point, "Vc", lk.Gaussian(wp.ChainedWarping(
            wp.BoxCox(1, shift=1.0), wp.ZScore(1))), gp,
        options=geoml.models.GPOptions(verbose=False))


def snapshot(model):
    return [p.variable.numpy().copy() for p in model._all_parameters]


def restore(model, values):
    for p, v in zip(model._all_parameters, values):
        p.variable.assign(v)
    for p in model._all_parameters:
        p.refresh()


def score(model, coords, truth, limit, below, point, n_sim=50):
    target = geoml.data.PointData.from_array(coords, ["X", "Y"])
    model.predict(target, n_sim=n_sim)
    variable = target.variables["Vc"]
    sims = np.stack([np.asarray(variable.simulation(i).values, float)
                     for i in range(n_sim)], axis=1)
    _, cover = geoml.metrics.coverage(truth, sims, [0.9])
    at = geoml.data.PointData.from_array(point.coordinates, ["X", "Y"])
    model.predict(at, n_sim=n_sim)
    data_sims = np.stack(
        [np.asarray(at.variables["Vc"].simulation(i).values, float)
         for i in range(n_sim)], axis=1)
    return dict(
        mean=float(np.asarray(variable.prediction.values, float).mean()),
        crps=float(geoml.metrics.crps(truth, sims)),
        coverage90=float(np.asarray(cover).ravel()[0]),
        censored_below=float(np.mean(data_sims[below] < limit)),
        noise=float(model.likelihoods[0].parameters["noise"]
                    .get_value().numpy().ravel()[0]))


def run(args):
    sys.path.insert(0, "/mnt/c/Repos/RockAnalytica/agent_instructions/tools")
    from progress_page import Progress

    done = []
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = json.load(f)
    have = {(r["arm"], r["n_imp"], r["iterations"], r["optimizer"],
             r["seed"]) for r in done}
    point, grid, limit, below, coords, truth = walker()
    jobs = [("reference", 1, args.total, "-", s) for s in args.seeds]
    jobs += [("sem", n, it, opt, s) for n in args.n_imp
             for it in args.iterations for opt in ("carry", "reset")
             for s in args.seeds]
    jobs = [j for j in jobs if j not in have]
    out_dir = os.path.dirname(os.path.abspath(args.out))
    with Progress(total=len(jobs), title="E2 " + os.path.basename(args.out),
                  out_dir=out_dir) as p:
        for arm, n_imp, iterations, optimizer, seed in jobs:
            work = walker()[0]
            model = build(work, grid, seed)
            record = dict(arm=arm, n_imp=n_imp, iterations=iterations,
                          optimizer=optimizer, seed=seed, limit=limit)
            start = time.perf_counter()
            if arm == "reference":
                model.train_full(iterations)
                record["m_s"] = time.perf_counter() - start
                record["e_s"] = 0.0
                record["last"] = score(model, coords, truth, limit, below,
                                       work)
            else:
                cycles = max(1, args.total // iterations)
                kept, times = [], {"m": 0.0}

                def callback(cycle, m):
                    kept.append(snapshot(m))
                    if optimizer == "reset":
                        m._reset_optimizer()

                # the M-step's own time, read off train_full
                original = model.train_full

                def timed(n):
                    t = time.perf_counter()
                    original(n)
                    times["m"] += time.perf_counter() - t
                model.train_full = timed
                model._stochastic_em(cycles, iterations, n_imp=n_imp,
                                     force=True, callback=callback)
                total = time.perf_counter() - start
                record.update(cycles=cycles, m_s=times["m"],
                              e_s=total - times["m"])
                tail = kept[-args.average:]
                jitter = np.std([np.concatenate([np.ravel(v) for v in k])
                                 for k in tail], axis=0)
                record["jitter"] = float(np.max(jitter))
                record["last"] = score(model, coords, truth, limit, below,
                                       work)
                restore(model, [np.mean([k[i] for k in tail], axis=0)
                                for i in range(len(tail[0]))])
                record["averaged"] = score(model, coords, truth, limit,
                                           below, work)
            record["peak_mb"] = resource.getrusage(
                resource.RUSAGE_SELF).ru_maxrss / 1024
            done.append(record)
            with open(args.out, "w") as f:
                json.dump(done, f, indent=1)
            p.update(crps=record["last"]["crps"], arm=arm, n_imp=n_imp)


def report(args):
    with open(args.out) as f:
        done = json.load(f)
    ref = [r for r in done if r["arm"] == "reference"]
    if ref:
        crps = np.array([r["last"]["crps"] for r in ref])
        noise = np.array([r["last"]["noise"] for r in ref])
        print("reference (exact Tobit, %d seeds): crps %.2f±%.2f, noise "
              "%.4f±%.4f, censored below %.3f, coverage %.3f, %.0f s" % (
                  len(ref), crps.mean(), crps.std(), noise.mean(),
                  noise.std(),
                  np.mean([r["last"]["censored_below"] for r in ref]),
                  np.mean([r["last"]["coverage90"] for r in ref]),
                  np.mean([r["m_s"] for r in ref])))
    print("%5s %5s %6s %6s | %-27s | %-27s | %7s %7s %7s %7s" % (
        "n_imp", "iters", "cycles", "optim", "last: crps / noise / below",
        "averaged: crps / noise / below", "jitter", "E s", "M s", "MB"))
    keys = sorted({(r["n_imp"], r["iterations"], r["optimizer"])
                   for r in done if r["arm"] == "sem"})
    for n_imp, it, opt in keys:
        rows = [r for r in done if r["arm"] == "sem" and r["n_imp"] == n_imp
                and r["iterations"] == it and r["optimizer"] == opt]

        def cell(which):
            c = np.array([r[which]["crps"] for r in rows])
            return "%6.2f±%4.2f %.4f %.3f" % (
                c.mean(), c.std(),
                np.mean([r[which]["noise"] for r in rows]),
                np.mean([r[which]["censored_below"] for r in rows]))
        print("%5d %5d %6d %6s | %-27s | %-27s | %7.3f %7.0f %7.0f %7.0f" % (
            n_imp, it, rows[0]["cycles"], opt, cell("last"),
            cell("averaged"), np.mean([r["jitter"] for r in rows]),
            np.mean([r["e_s"] for r in rows]),
            np.mean([r["m_s"] for r in rows]),
            np.max([r["peak_mb"] for r in rows])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("out")
    parser.add_argument("--n_imp", type=int, nargs="+", default=[1, 3, 10, 30])
    parser.add_argument("--iterations", type=int, nargs="+", default=[20, 100])
    parser.add_argument("--total", type=int, default=600)
    parser.add_argument("--average", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+",
                        default=[0, 1, 2, 3, 4])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.total, args.n_imp, args.iterations, args.seeds = \
            40, [1, 3], [20], [0]
    (run if args.command == "run" else report)(args)
