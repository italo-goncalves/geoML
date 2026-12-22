"""The refactor gate of the overnight sweep: a few small joint-rule models,
their bound, predictions and realizations as one digest each.

    python docs/overnight/gate.py record.json     # write
    python docs/overnight/gate.py record.json -c  # compare, exit 1 if moved

Deleted at the end of the run.
"""
import hashlib
import json
import sys
import warnings

import numpy as np
import pandas as pd

import geoml
from geoml import latent, likelihood as lk, transform as tr
from geoml.data import inducing as ind

warnings.simplefilter("ignore")


def points(n=60, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.uniform(0, 100, (n, 2)), columns=["x", "y"])
    p = geoml.data.PointData(df, ["x", "y"])
    v = np.sin(df["x"].values / 25.0) + 0.3 * np.cos(df["y"].values / 15.0)
    p.add_continuous_variable("v", v + 2.0)
    p.add_categorical_variable("rock", ["a", "b"], np.where(v > 0.2, "a", "b"))
    return p


def grid():
    return geoml.data.Grid2D([5.0, 5.0], [8, 8], [12.0, 12.0])


def gp(parent, size=1, **kw):
    return latent.BasicGP(parent, size=size, **kw)


def build(name):
    geoml.set_seed(1234)
    p = points()
    opt = geoml.models.GPOptions(verbose=False)
    if name == "flat":
        root = latent.BasicInput(p, transform=tr.Isotropic(40))
        return geoml.models.VGPNetwork(p, {"v": lk.Gaussian()}, None, gp(root),
                                       options=opt), p
    if name == "experts":
        sets = ind.experts(ind.from_kmeans(p, 40, seed=1), 3, seed=1)
        root = latent.BasicInput(sets, transform=tr.Isotropic(40))
        return geoml.models.VGPNetwork(p, {"v": lk.Gaussian()}, None, gp(root),
                                       options=opt), p
    if name == "deep":
        root = latent.BasicInput(p, transform=tr.Isotropic(40))
        return geoml.models.VGPNetwork(
            p, {"v": lk.Gaussian()}, None, gp(gp(root, 2), isotropic=True),
            options=opt), p
    if name == "walk":
        root = latent.BasicInput(p, transform=tr.Isotropic(40))
        return geoml.models.VGPNetwork(
            p, {"v": lk.Gaussian()}, None,
            gp(latent.GPWalk(gp(root, 2), n_steps=4), isotropic=True),
            options=opt), p
    if name == "mixed":
        root = latent.BasicInput(p, transform=tr.Isotropic(40))
        a, b = gp(root), gp(root, 2)
        return geoml.models.VGPNetwork(
            p, {"v": lk.Gaussian(), "rock": lk.CategoricalGaussianIndicator(2)},
            None, [latent.Add(a, latent.Linear(b, 1)), b], options=opt), p
    raise KeyError(name)


def digest(model, data):
    out = hashlib.sha256()
    model.train_full(max_iter=6)
    log = np.asarray([float(np.ravel(np.asarray(e, dtype=float))[0])
                      if not isinstance(e, dict) else float(e["elbo"])
                      for e in model.training_log], float)
    out.update(log.tobytes())
    target = grid()
    model.predict(target, n_sim=4)
    for path, column in sorted(
            (str(pa), at) for pa, at in target.leaves()):
        out.update(path.encode())
        out.update(np.ascontiguousarray(
            np.asarray(column.values, dtype=float)).tobytes())
    for var in target.variables.values():
        for _, store in var.realization_stores():
            out.update(np.ascontiguousarray(np.asarray(store[:])).tobytes())
    return out.hexdigest(), float(log[-1])


if __name__ == "__main__":
    record = {}
    for name in ("flat", "experts", "deep", "walk", "mixed"):
        model, data = build(name)
        record[name] = digest(model, data)
        print(name, record[name][0][:16], record[name][1], flush=True)
    path = sys.argv[1]
    if "-c" in sys.argv:
        old = json.load(open(path))
        moved = [k for k in record if list(record[k]) != old[k]]
        print("moved:", moved or "nothing")
        sys.exit(1 if moved else 0)
    json.dump(record, open(path, "w"))
