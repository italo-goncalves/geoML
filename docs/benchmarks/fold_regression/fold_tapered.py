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
# MERCHANTABILITY or FITNESS FOR a PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""The folded vein with `latent.TaperedGP`, on whatever geoML is first on the path.

The design of fold_drillholes.py, one run a process, checkpointed every 100 steps and
resumed; a run already in the results file is skipped.

    python fold_tapered.py <config> <holes> <seed> [--iters N] [--out DIR]
"""
import argparse
import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy import ndimage

import tensorflow as tf  # noqa: E402

tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)
import geoml  # noqa: E402
import geoml.kernels as kr  # noqa: E402
import geoml.latent as gl  # noqa: E402
import geoml.likelihood as lk  # noqa: E402
import geoml.transform as tr  # noqa: E402

HOLES = {"5": [(-4.5, 20), (-1.5, -20), (1.0, 0), (3.0, -40), (7.5, -20)],
         "3": [(-4.5, 5), (-0.5, 0), (5.5, -8)]}
FIGURES = Path(__file__).resolve().parent / "figures"
TRUTH = np.load(FIGURES / "vein_truth.npz")["ore"]


def cell(x, y):
    return (np.clip(np.round((y + 20) / 0.1).astype(int), 0, 200),
            np.clip(np.round((x + 8) / 0.1).astype(int), 0, 160))


def drill(holes):
    coords, ore = [], []
    for x0, angle in HOLES[holes]:
        t = np.arange(0, 40, 0.2)
        x = x0 + t * np.sin(np.radians(angle))
        y = -t * np.cos(np.radians(angle))
        keep = (x >= -8) & (x <= 8) & (y >= -20)
        x, y = x[keep], y[keep]
        coords.append(np.stack([x, y], 1))
        ore.append(TRUTH[cell(x, y)])
    return np.concatenate(coords), np.concatenate(ore)


def score(p, coords, ore):
    labels, count = ndimage.label(p > 0.5, structure=np.ones((3, 3)))
    sizes = ndimage.sum(np.ones_like(p), labels, range(1, count + 1))
    q = np.clip(np.where(TRUTH, p, 1 - p), 1e-6, 1)
    return dict(accuracy=round(float(np.mean((p > 0.5) == TRUTH)), 4),
                iou=round(float(np.sum((p > 0.5) & TRUTH) / np.sum((p > 0.5) | TRUTH)), 4),
                brier=round(float(np.mean((p - TRUTH) ** 2)), 4),
                log_score=round(float(np.mean(-np.log(q))), 4),
                bodies=int(np.sum(sizes >= 20)),
                data_accuracy=round(float(np.mean(
                    (p[cell(coords[:, 0], coords[:, 1])] > 0.5) == ore)), 4))


def taper(J=4):
    g = geoml.data.Grid2D(start=[-8, -20], end=[8, 0], n=[7, 9])
    return gl.BasicGP(gl.BasicInput(g, tr.Isotropic(6.0), center=True), J, kernel=kr.Gaussian())


def tapered(root):
    return gl.TaperedGP(gl.SelectInput(root, [2, 3]), [taper()], kernel=kr.Matern32())


def tapered_linear(root, width, unit_norm=False):
    return gl.TaperedGP(gl.Linear(gl.SelectInput(root, [2, 3]), size=width, unit_norm=unit_norm),
                        [taper()], kernel=kr.Matern32())


CONFIGS = {
    "stationary": lambda r: gl.BasicGP(gl.SelectInput(r, [2, 3]), kernel=kr.Matern32()),
    "tapered": tapered,
    "tapered_linear4": lambda r: tapered_linear(r, 4),
    "tapered_linear4_unit": lambda r: tapered_linear(r, 4, unit_norm=True),
}


def checkpoint(path, model, steps):
    tmp = str(path) + ".tmp.npz"
    np.savez(tmp, steps=steps, log=np.asarray(model.training_log),
             variables=np.array([p.variable.numpy() for p in model.all_parameters], dtype=object),
             optimizer=np.array([v.numpy() for v in model.optimizer.variables], dtype=object),
             allow_pickle=True)
    os.replace(tmp, path)


def restore(path, model):
    saved = np.load(path, allow_pickle=True)
    for p, v in zip(model.all_parameters, saved["variables"]):
        p.variable.assign(v)
        p.refresh()
    model.training_log = list(saved["log"])
    model.optimizer.build(model.get_unfixed_variables())
    for v, s in zip(model.optimizer.variables, saved["optimizer"]):
        v.assign(s)
    return int(saved["steps"])


def fitted(node):
    out = {}
    params = node.parameters
    for name, key in (("offset", "offset"), ("shares", "weights")):
        if key in params:
            out[name] = np.round(np.ravel(params[key].get_value().numpy()), 4).tolist()
    ranges = [np.ravel(params[f"ranges_{n}"].get_value().numpy()).round(3).tolist()
              for n in range(getattr(node, "n_structures", 0))]
    if ranges:
        out["ranges"] = ranges
    elif "ranges" in params:
        out["ranges"] = np.ravel(params["ranges"].get_value().numpy()).round(3).tolist()
    return out


def build(config, holes, seed):
    coords, ore = drill(holes)
    geoml.set_seed(seed)
    data = geoml.data.PointData.from_array(coords)
    data.add_categorical_variable("Rock", ["waste", "ore"], np.where(ore, "ore", "waste"))
    ip = geoml.data.Grid2D(start=[-8, -20], end=[8, 0], n=[17, 21])
    root = gl.BasicInput(ip, tr.Concatenate(tr.Isotropic(20), tr.Isotropic(2)), center=True)
    base = gl.BasicGP(gl.SelectInput(root, [0, 1]), 1, fix_range=True)
    reader = CONFIGS[config](root)
    model = geoml.models.VGPNetwork(
        data=data, variables="Rock", likelihoods=lk.HierarchicalGaussianIndicator(2),
        latent_network=gl.Concatenate(base, reader),
        options=geoml.models.GPOptions(jitter=1e-6, verbose=False))
    return model, reader


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def run(config, holes, seed, iters, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{config}_{holes}_s{seed}"
    results = out / "results.jsonl"
    if results.exists() and any(
            (r := json.loads(line))["config"] == config and r["holes"] == holes
            and r["seed"] == seed and r["iterations"] == iters
            for line in results.read_text().splitlines()):
        print("done already:", stem.name, flush=True)
        return
    coords, ore = drill(holes)
    grid = geoml.data.Grid2D(start=[-8, -20], end=[8, 0], n=[161, 201])
    model, reader = build(config, holes, seed)
    done, seconds = 0, []
    ck = Path(str(stem) + ".ckpt.npz")
    if ck.exists():
        done = restore(ck, model)
        print("resumed at", done, flush=True)
    while done < iters:
        n = min(100, iters - done)
        t0 = time.perf_counter()
        model.train_full(n)
        seconds.append((n, time.perf_counter() - t0))
        done += n
        checkpoint(ck, model, done)
        print(f"{stem.name}: step {done}, bound {model.training_log[-1]:.2f}, "
              f"{seconds[-1][1] / n:.3f} s/step, peak {peak():.1f} GB", flush=True)
    t0 = time.perf_counter()
    model.predict(grid)
    predict_s = time.perf_counter() - t0
    p = np.asarray(grid.values("Rock/ore/probability"), dtype=float).reshape(201, 161)
    tail = seconds[1:] or seconds
    row = dict(config=config, holes=holes, seed=seed, version=geoml.__version__,
               iterations=iters, samples=int(len(ore)), **score(p, coords, ore),
               bound=round(float(model.training_log[-1]), 2),
               s_per_step=round(sum(t for _, t in tail) / sum(n for n, _ in tail), 4),
               predict_s=round(predict_s, 1), peak_gb=round(peak(), 2), **fitted(reader))
    np.savez_compressed(str(stem) + ".npz", p=p, log=np.asarray(model.training_log),
                        coords=coords, ore=ore)
    with open(results, "a") as fh:
        fh.write(json.dumps(row) + "\n")
    if ck.exists():
        ck.unlink()
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("holes")
    ap.add_argument("seed", type=int)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--out", default=str(FIGURES / "tapered"))
    a = ap.parse_args()
    try:
        run(a.config, a.holes, a.seed, a.iters, a.out)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
