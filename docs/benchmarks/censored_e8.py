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
"""E8 of `docs/censoring-and-em.md`: detection limits on one deposit's
assays, held out by hole.

Reads a GeoScape exchange folder (read-only, never written into): the
conditioning points of its fit, a composition of eight oxides and a made
rest, five of them censored below a laboratory's limit, and its inducing
points. The data stay where they are; nothing of them goes into the
repository, and the record reports the deposit only as "one deposit".

The holes are dealt into four folds. Each fold is predicted by a model
trained on the other three, under three treatments of a censored entry:

- `drop`: left out, the part missing in its row (what geoML did);
- `substitute`: half its limit, read as a value;
- `censor`: its limit and its side, scored as such.

and two chains: `exact`, `ScaledSimplex -> ZScore` on the exact route,
and `lowrank`, `ScaledSimplex -> PCA(9, 8) -> ZScore(8)` by stochastic EM
(the chain of the fit that was refused). Scored on the held-out rows from
measurement samples: CRPS per oxide over its measured entries, and for
the five censored oxides the Brier score of the probability of falling
below the limit over every held-out entry that says either way.

    python censored_e8.py run OUT.json --exchange FOLDER [--arms ...] [--smoke]
    python censored_e8.py report OUT.json
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

import geoml
import geoml.likelihood as lk
import geoml.warping as wp

PARTS = ["SiO2", "Al2O3", "FeO_total", "TiO2", "CaO", "MgO", "MnO", "P2O5"]
ARMS = tuple(t + "_" + c for c in ("exact", "lowrank")
             for t in ("drop", "substitute", "censor"))
N_FOLDS = 4


def shared(exchange):
    """The folders the exchange's script names, read off its source."""
    with open(os.path.join(exchange, "script.py"), encoding="utf-8") as f:
        source = f.read()
    names = dict(re.findall(r'"(\w+)": "(\.\./_shared/[0-9a-f]+)"', source))
    return {k: os.path.normpath(os.path.join(exchange, v))
            for k, v in names.items()}


def read(exchange):
    folders = shared(exchange)
    frame = pd.read_csv(os.path.join(folders["conditioning"], "points.csv"),
                        dtype={"HOLEID": str}, keep_default_na=False,
                        na_values=[""])
    inducing = pd.read_csv(os.path.join(
        [v for k, v in folders.items() if k.startswith("inducing")][0],
        "points.csv"))
    frame = frame[frame[PARTS].notna().any(axis=1)].reset_index(drop=True)
    values = frame[PARTS].to_numpy(float)
    codes = np.zeros_like(values)
    for k, part in enumerate(PARTS):
        column = part + " (censoring)"
        if column in frame:
            codes[:, k] = np.nan_to_num(frame[column].to_numpy(float))
    limits = {k: float(np.unique(values[codes[:, k] < 0, k])[0])
              for k in range(len(PARTS)) if (codes[:, k] < 0).any()}
    return (frame[["X", "Y", "Z"]].to_numpy(float), values, codes, limits,
            frame["HOLEID"].to_numpy(str),
            inducing[["X", "Y", "Z"]].to_numpy(float))


def folds(holes):
    """Holes dealt largest first to the fold with the fewest rows."""
    names, counts = np.unique(holes, return_counts=True)
    size, fold_of = np.zeros(N_FOLDS), {}
    for i in np.argsort(-counts, kind="stable"):
        f = int(np.argmin(size))
        fold_of[names[i]] = f
        size[f] += counts[i]
    return np.array([fold_of[h] for h in holes])


def model_for(coords, values, codes, inducing, treatment, chain, seed):
    work, kept = values.copy(), np.zeros_like(codes)
    censored = codes < 0
    if treatment == "drop":
        work[censored] = np.nan
    elif treatment == "substitute":
        work[censored] = work[censored] / 2
    else:
        kept = codes
    geoml.set_seed(seed)
    point = geoml.data.PointData.from_array(coords, ["X", "Y", "Z"])
    point.add_mass_fraction_variable("Assay", PARTS, work,
                                     units={p: "%" for p in PARTS}, rest=True)
    for k, part in enumerate(PARTS):
        if kept[:, k].any():
            point.variables["Assay"].components[part].set_censoring(
                kept[:, k])
    links = [wp.ScaledSimplex(9)]
    links += ([wp.ZScore(9)] if chain == "exact"
              else [wp.PCA(9, n_components=8), wp.ZScore(8)])
    gp = geoml.latent.BasicGP(
        geoml.latent.BasicInput(
            geoml.data.PointData.from_array(inducing, ["X", "Y", "Z"]),
            transform=geoml.transform.Anisotropy3D(
                maxrange=75, midrange_fct=0.5, minrange_fct=0.26666,
                azimuth=247.5, dip=12.5, rake=-45)),
        size=9 if chain == "exact" else 8,
        kernel=geoml.kernels.Exponential())
    return geoml.models.VGPNetwork(
        point, "Assay", lk.CensoredSimplex(wp.ChainedWarping(*links)), gp,
        options=geoml.models.GPOptions(verbose=False))


def score(samples, values, codes, limits):
    """CRPS per oxide over its measured entries; the Brier score of falling
    below the limit for the censored oxides."""
    out = {}
    for k, part in enumerate(PARTS):
        seen = np.isfinite(values[:, k]) & (codes[:, k] == 0)
        out["crps_" + part] = float(geoml.metrics.crps(
            values[seen, k], samples[seen, k, :]))
        if k in limits:
            said = np.isfinite(values[:, k])
            below = (codes[said, k] < 0) | (values[said, k] < limits[k])
            p = np.mean(samples[said, k, :] < limits[k], axis=1)
            out["brier_" + part] = float(np.mean((p - below) ** 2))
            out["below_" + part] = [float(below.mean()), float(p.mean())]
    return out


def run(args):
    sys.path.insert(0, "/mnt/c/Repos/RockAnalytica/agent_instructions/tools")
    from progress_page import Progress

    coords, values, codes, limits, holes, inducing = read(args.exchange)
    fold = folds(holes)
    done = []
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = json.load(f)
    have = {(r["arm"], r["fold"]) for r in done}
    jobs = [(a, f) for f in args.folds for a in args.arms
            if (a, f) not in have]
    with Progress(total=len(jobs), title="E8 " + os.path.basename(args.out),
                  out_dir=os.path.dirname(os.path.abspath(args.out))) as p:
        for arm, f in jobs:
            treatment, chain = arm.split("_")
            train, test = fold != f, fold == f
            model = model_for(coords[train], values[train], codes[train],
                              inducing, treatment, chain, seed=f)
            start = time.perf_counter()
            if chain == "lowrank":
                model.train_sem(args.total // args.iterations,
                                args.iterations)
            else:
                model.train_full(args.total)
            spent = time.perf_counter() - start
            held = geoml.data.PointData.from_array(coords[test],
                                                   ["X", "Y", "Z"])
            samples = model.predict_measurements(
                held, n_sim=args.n_sim, n_nodes=16)["Assay"]
            record = dict(arm=arm, fold=f, train_s=spent,
                          rows=int(np.any(model.has_value > 0, axis=1).sum()),
                          test_rows=int(test.sum()))
            record.update(score(np.asarray(samples, float), values[test],
                                codes[test], limits))
            done.append(record)
            with open(args.out, "w") as out:
                json.dump(done, out, indent=1)
            p.update(arm=arm, fold=f)


def report(args):
    with open(args.out) as f:
        done = json.load(f)
    crps = [k for k in done[0] if k.startswith("crps_")]
    brier = [k for k in done[0] if k.startswith("brier_")]
    print("%-18s %2s %5s %6s | %s | %s" % (
        "arm", "n", "rows", "s", " ".join("%9s" % k[5:] for k in crps),
        " ".join("%8s" % k[6:] for k in brier)))
    for arm in ARMS:
        rows = [r for r in done if r["arm"] == arm]
        if not rows:
            continue
        w = np.array([r["test_rows"] for r in rows], float)
        mean = lambda k: np.average([r[k] for r in rows], weights=w)
        print("%-18s %2d %5.0f %6.0f | %s | %s" % (
            arm, len(rows), np.mean([r["rows"] for r in rows]),
            np.mean([r["train_s"] for r in rows]),
            " ".join("%9.4f" % mean(k) for k in crps),
            " ".join("%8.4f" % mean(k) for k in brier)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("--exchange",
                        help="a GeoScape exchange folder (run only)")
    parser.add_argument("out")
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--folds", type=int, nargs="+",
                        default=list(range(N_FOLDS)))
    parser.add_argument("--total", type=int, default=600)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--n_sim", type=int, default=20)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.total, args.iterations, args.folds, args.n_sim = 30, 10, [0], 5
    (run if args.command == "run" else report)(args)
