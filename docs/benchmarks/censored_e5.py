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
"""E5 of `docs/censoring-and-em.md`: `CensoredSimplex` by stochastic EM.

The data are `censored_simplex.py`'s (four parts, true power 0.5, a fifth
held out, a quarter of the training rows with parts hidden), with two
variants: `--correlated` gives the latent noise a correlation of 0.7
between parts, which only a link that mixes them can describe, and
`--deep` hides up to three parts of a row, past `max_hidden=2`. Arms:

- `exact`: `CensoredSimplex(PowerSimplex -> ZScore)`, its exact route;
- `sem`: the same likelihood by stochastic EM (`force=True`) -- must match
  `exact`;
- `sem_mixing`: `PowerSimplex -> ZScore -> RobustPCA -> ZScore` by
  stochastic EM, the case the exact route cannot fit;
- `usual_mixing`: `Gaussian` on the same mixing chain, on the complete
  training rows without a zero -- the only ones it can take.

Under `--deep` the exact arm runs at `max_hidden=2` and leaves the rows
missing three parts out, which stochastic EM keeps. Scored on the held-out
rows as `censored_simplex.py` scores: CRPS of a measurement per part, 90%
coverage, the share of samples with a zero against the held-out share, and
the training time.

    python censored_e5.py run OUT.json [--correlated] [--deep]
                                       [--seeds 0 1 2] [--smoke]
    python censored_e5.py report OUT.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import tensorflow as tf

import geoml
import geoml.likelihood as lk
import geoml.warping as wp

D = 4
SCALE = np.array([[0.4, 0.3, 0.2, 0.1]])
LABELS = ["a", "b", "c", "d"]
ALPHA = 0.5
ARMS = ("exact", "sem", "sem_mixing", "usual_mixing")


def simulate(seed, correlated, deep, n=600):
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0.0, 100.0, (n, 2))
    d2 = ((coords[:, None] - coords[None]) ** 2).sum(-1)
    field = np.linalg.cholesky(np.exp(-d2 / (2 * 25.0 ** 2))
                               + 1e-8 * np.eye(n)) @ rng.normal(size=(n, D))
    noise = rng.normal(size=(n, D))
    if correlated:
        mix = np.linalg.cholesky(0.3 * np.eye(D) + 0.7)
        noise = noise @ mix.T
    truth = wp.PowerSimplex(D, alpha=ALPHA)
    truth.scale = tf.constant(SCALE, tf.float64)
    x = np.asarray(truth.backward(tf.constant(field + 0.3 * noise)))
    x = np.where(x < 1e-12, 0.0, x)
    test = rng.uniform(size=n) < 0.2
    hidden = np.zeros((n, D), bool)
    partial = (~test) & (rng.uniform(size=n) < 0.25)
    for i in np.where(partial)[0]:
        hidden[i, rng.choice(D, rng.integers(1, 4 if deep else 3),
                             replace=False)] = True
    return coords, x, test, hidden


def chain(mixing):
    links = [wp.PowerSimplex(D, alpha=ALPHA), wp.ZScore(D)]
    if mixing:
        links += [wp.RobustPCA(D), wp.ZScore(D)]
    return wp.ChainedWarping(*links)


def run_arm(arm, coords, x, test, hidden, seed, args):
    if arm == "usual_mixing":
        train = ~test & ~hidden.any(axis=1) & np.all(x > 0.0, axis=1)
    else:
        train = ~test
    values = np.where(hidden, np.nan, x)[train]
    geoml.set_seed(100 + seed)
    point = geoml.data.PointData.from_array(coords[train], ["x", "y"])
    if arm == "usual_mixing":
        point.add_vector_variable("c", LABELS, values)
        likelihood = lk.Gaussian(chain(True))
    else:
        point.add_mass_fraction_variable("c", LABELS, values)
        likelihood = lk.CensoredSimplex(
            chain(arm == "sem_mixing"),
            max_hidden=2 if (args.deep and arm == "exact") else 3)
    gp = geoml.latent.BasicGP(geoml.latent.BasicInput(
        geoml.data.inducing.from_kmeans(point, 60, seed=0),
        transform=geoml.transform.Isotropic(30.0)), size=D)
    model = geoml.models.VGPNetwork(
        point, "c", likelihood, gp,
        options=geoml.models.GPOptions(verbose=False))
    started = time.perf_counter()
    if arm.startswith("sem"):
        model._stochastic_em(args.total // args.iterations, args.iterations,
                             n_imp=args.n_imp, force=True)
    else:
        model.train_full(max_iter=args.total)
    spent = time.perf_counter() - started

    held = geoml.data.PointData.from_array(coords[test], ["x", "y"])
    samples = model.predict_measurements(held, n_sim=20, n_nodes=16)["c"]
    truth = x[test]
    crps = np.mean([geoml.metrics.crps(truth[:, k], samples[:, k, :])
                    for k in range(D)])
    low, high = np.quantile(samples, [0.05, 0.95], axis=2)
    return dict(arm=arm, seed=seed, train_s=spent,
                rows=int(np.any(model.has_value > 0, axis=1).sum()),
                crps=float(crps),
                coverage90=float(np.mean((truth >= low) & (truth <= high))),
                zeros=float(np.mean(np.any(samples <= 0.0, axis=1))),
                zeros_held_out=float(np.mean(np.any(truth == 0.0, axis=1))),
                noise=np.asarray(likelihood.parameters["noise"].get_value())
                .ravel().tolist())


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
    with Progress(total=len(jobs), title="E5 " + os.path.basename(args.out),
                  out_dir=os.path.dirname(os.path.abspath(args.out))) as p:
        for arm, seed in jobs:
            data = simulate(seed, args.correlated, args.deep)
            record = run_arm(arm, *data, seed, args)
            record.update(correlated=args.correlated, deep=args.deep)
            done.append(record)
            with open(args.out, "w") as f:
                json.dump(done, f, indent=1)
            p.update(arm=arm, crps=record["crps"])


def report(args):
    with open(args.out) as f:
        done = json.load(f)
    print("%-13s %3s %7s %6s %15s %7s %13s" % (
        "arm", "n", "rows", "s", "crps", "cov90", "zeros (held)"))
    for arm in ARMS:
        rows = [r for r in done if r["arm"] == arm]
        if not rows:
            continue
        c = np.array([r["crps"] for r in rows])
        print("%-13s %3d %7.0f %6.0f %8.4f±%.4f %7.3f %6.3f (%.3f)" % (
            arm, len(rows), np.mean([r["rows"] for r in rows]),
            np.mean([r["train_s"] for r in rows]), c.mean(), c.std(),
            np.mean([r["coverage90"] for r in rows]),
            np.mean([r["zeros"] for r in rows]),
            np.mean([r["zeros_held_out"] for r in rows])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("out")
    parser.add_argument("--correlated", action="store_true")
    parser.add_argument("--deep", action="store_true")
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--total", type=int, default=1000)
    parser.add_argument("--iterations", type=int, default=50,
                        help="M-step iterations a cycle")
    parser.add_argument("--n_imp", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.total, args.iterations, args.seeds = 40, 20, [0]
    (run if args.command == "run" else report)(args)
