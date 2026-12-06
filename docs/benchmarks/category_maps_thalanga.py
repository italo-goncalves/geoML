"""Category maps on Thalanga East (docs/category-maps.md, stage 5).

INTERNAL USE ONLY. The data belong to a client project: this script reads
the GeoScape project read-only (SQLite opened with `mode=ro`), writes only
to the folder given as `--out`, which must lie outside the repository, and
prints aggregate numbers. Nothing it reads or writes goes into git.

Formation (`Formation_grouped`: Other, HV, FV, OH) alone, on the latent tree
of the project's "Added trend" network: a fixed Anisotropy3D input on 1000
k-means inducing points in 10 experts, a Gaussian-kernel field of three
columns, a GPWalk of five steps and a Gaussian-kernel GP read by the
likelihood -- once with `HierarchicalGaussianIndicator(bias=True)` (the
runs' choice) and once with `CategoryMapIndicator` on the contact graph
measured from the points along each hole (they carry no DEPTH, so ordered
by distance).

Usage:
    python docs/benchmarks/category_maps_thalanga.py PROJECT graph
    python docs/benchmarks/category_maps_thalanga.py PROJECT fit
        --model hierarchical|map --out DIR [--min-count N] [--epochs N]
        [--folds K] [--cv-epochs N] [--sims N]

`graph` prints the contact counts (choose `--min-count` from them); `fit`
trains on every row, cross-validates on hole-grouped folds and scores the
out-of-fold predictions: accuracy, log score and Brier of the probabilities,
and the share of forbidden contacts between consecutive samples of a hole in
the out-of-fold realizations, and on a 20 m grid realized by the full model.
"""
import argparse
import json
import os
import shutil
import sqlite3
import time

import numpy as np

import geoml
import geoml.latent as latent
import geoml.likelihood as lk
import geoml.transform as tr

CONTAINER = "7db96725-4949-49ea-99d1-d052103e7eb3"     # Thalanga East
VARIABLE = "Formation_grouped"
LABELS = ["Other", "HV", "FV", "OH"]                   # the runs' order
# the grid: Run 3's block lattice at its coarsest, read from the project so
# that no coordinate of it is written here
RUN = "Run 3"


def read_points(project):
    db = sqlite3.connect(
        "file:" + os.path.join(project, "project.sqlite") + "?mode=ro",
        uri=True)
    (table,) = db.execute(
        "select id from payload_table where container=? and version=''",
        (CONTAINER,)).fetchone()
    rows = [json.loads(d) for (d,) in db.execute(
        "select data from point where table_id=? order by seq", (table,))]
    db.close()
    rows = [r for r in rows if r.get(VARIABLE) not in (None, "")]
    xyz = np.array([[r["X"], r["Y"], r["Z"]] for r in rows], float)
    data = geoml.data.PointData.from_array(xyz, ["X", "Y", "Z"])
    data.add_categorical_variable(VARIABLE, LABELS,
                                  np.array([r[VARIABLE] for r in rows]))
    data.add_metadata("HOLEID", np.array([r["HOLEID"] for r in rows]))
    return data


def read_grid(project):
    db = sqlite3.connect(
        "file:" + os.path.join(project, "project.sqlite") + "?mode=ro",
        uri=True)
    runs = [json.loads(d) for (d,) in db.execute("select data from run")]
    db.close()
    (run,) = [r for r in runs if r["name"] == RUN]
    (target,) = [p["settings"]["target"] for p in run["predictions"]
                 if p["settings"]["target"].get("kind") == "lattice"]
    rotation = target["rotation"]
    grid = {"start": target["start"], "n": target["n"],
            "step": target["step"], "azimuth": rotation["azimuth"],
            "dip": rotation["dip"], "rake": rotation["rake"]}
    return geoml.data.RotatedGrid3D(**grid), grid["n"]


def build(data, model, graph, min_count):
    if model == "hierarchical":
        likelihood = lk.HierarchicalGaussianIndicator(4, bias=True)
    else:
        if min_count > 1:
            graph = geoml.data.ContactGraph.from_points(
                data, VARIABLE, hole="HOLEID", min_count=min_count)
        likelihood = lk.CategoryMapIndicator(graph.category_map())
    inducing = geoml.data.inducing.from_kmeans(data, 1000, seed=0)
    experts = geoml.data.inducing.experts(inducing, 10, overlap=0.1, seed=0,
                                          balance=0.1)
    root = latent.BasicInput(
        experts, transform=tr.Anisotropy3D(200, 0.5, 0.5, azimuth=255,
                                           dip=0, rake=-75),
        fix_transform=True)
    field = latent.BasicGP(root, size=3, kernel=geoml.kernels.Gaussian())
    walk = latent.GPWalk(field, n_steps=5)
    rock = latent.BasicGP(walk, size=likelihood.size,
                          kernel=geoml.kernels.Gaussian())
    return geoml.models.VGPNetwork(
        data, VARIABLE, likelihood, rock,
        options=geoml.models.GPOptions(verbose=False,
                                       training_tolerance=0.01))


def probabilities(variable):
    return np.stack([np.asarray(variable.components[x].probability.values,
                                float) for x in LABELS], 1)


def realized(variable):
    """(n, n_sim) category index of each realization."""
    sims = np.stack([np.asarray(variable.components[x].simulations[:, :],
                                float) for x in LABELS], 1)
    return sims.argmax(1)


def hole_pairs(data):
    """Consecutive samples of a hole: each sample with its nearest in the
    hole, both ways kept once."""
    from scipy.spatial import cKDTree
    holes = np.asarray(data.get_metadata("HOLEID"))
    xyz = data.coordinates
    pairs = set()
    for h in np.unique(holes):
        idx = np.flatnonzero(holes == h)
        if len(idx) < 2:
            continue
        _, nn = cKDTree(xyz[idx]).query(xyz[idx], k=2)
        for a, b in zip(idx, idx[nn[:, 1]]):
            pairs.add((min(a, b), max(a, b)))
    return np.array(sorted(pairs))


def forbidden_share(first, second, allowed):
    moved = first != second
    pairs = zip(first[moved], second[moved])
    bad = sum(1 for a, b in pairs
              if frozenset((LABELS[a], LABELS[b])) not in allowed)
    return bad / max(int(moved.sum()), 1)


def grid_pairs(n):
    """6-neighbour pairs of a lattice in x-fastest order."""
    index = np.arange(np.prod(n)).reshape(n[::-1])
    out = []
    for axis in range(3):
        a = np.take(index, range(index.shape[axis] - 1), axis=axis)
        b = np.take(index, range(1, index.shape[axis]), axis=axis)
        out.append(np.stack([a.ravel(), b.ravel()], 1))
    return np.concatenate(out)


def scores(prob, truth):
    rows = np.arange(len(truth))
    onehot = np.eye(len(LABELS))[truth]
    return {"accuracy": float((prob.argmax(1) == truth).mean()),
            "log_score": float(np.mean(np.log(prob[rows, truth] + 1e-12))),
            "brier": float(np.mean(np.sum((prob - onehot) ** 2, 1)))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project")
    parser.add_argument("action", choices=["graph", "fit"])
    parser.add_argument("--model", choices=["hierarchical", "map"])
    parser.add_argument("--out")
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cv-epochs", type=int, default=50)
    parser.add_argument("--sims", type=int, default=25)
    parser.add_argument("--seed", type=int, default=1068701532)
    args = parser.parse_args()

    data = read_points(args.project)
    graph = geoml.data.ContactGraph.from_points(data, VARIABLE, hole="HOLEID")
    print(f"{data.n_data} rows, "
          f"{len(np.unique(data.get_metadata('HOLEID')))} holes")
    print(graph)
    print(graph.compare(graph).to_string())
    if args.action == "graph":
        return

    repo = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    out = os.path.abspath(args.out)
    if out.startswith(repo):
        raise SystemExit("--out must lie outside the repository")
    os.makedirs(out, exist_ok=True)
    tag = args.model + (f"_m{args.min_count}" if args.model == "map" else "")
    result = {"model": args.model, "min_count": args.min_count,
              "rows": int(data.n_data), "epochs": args.epochs}

    geoml.set_seed(args.seed)
    model = build(data, args.model, graph, args.min_count)
    lik = model.likelihoods[0]
    if args.model == "map":
        result["map"] = geoml.data.describe_map(lik.category_map)
        allowed = geoml.data.map_contacts(lik.category_map)
    else:
        allowed = set(map(frozenset, graph.contacts))
    start = time.perf_counter()
    model.train_by_expert(epochs=args.epochs, batch_size=1000, visits=5)
    result["train_seconds"] = round(time.perf_counter() - start, 1)
    print("train_seconds", result["train_seconds"], flush=True)
    path = os.path.join(out, f"{tag}_model")
    shutil.rmtree(path, ignore_errors=True)
    model.save(path)

    # the full model's realizations on a 20 m grid
    grid, shape = read_grid(args.project)
    start = time.perf_counter()
    model.predict(grid, n_sim=args.sims)
    result["grid_seconds"] = round(time.perf_counter() - start, 1)
    print("grid_seconds", result["grid_seconds"], flush=True)
    real = realized(grid.variables[VARIABLE])
    pairs = grid_pairs(shape)
    result["grid_forbidden"] = float(np.mean([
        forbidden_share(real[pairs[:, 0], s], real[pairs[:, 1], s], allowed)
        for s in range(real.shape[1])]))

    # hole-grouped folds
    geoml.set_seed(args.seed)
    data.spatial_k_fold(grid, k=args.folds, groups="HOLEID")
    start = time.perf_counter()
    oof, _ = geoml.models.cross_validate(
        model, method="by_expert", epochs=args.cv_epochs, n_sim=args.sims,
        expert_options={"batch_size": 1000, "visits": 5})
    result["cv_seconds"] = round(time.perf_counter() - start, 1)
    print("cv_seconds", result["cv_seconds"], flush=True)
    variable = oof.variables[VARIABLE]
    truth = np.array([LABELS.index(x) for x in
                      np.asarray(data.variables[VARIABLE].measurements_a
                                 .to_numpy()).astype(str)])
    result.update(scores(probabilities(variable), truth))
    real = realized(variable)
    pairs = hole_pairs(data)
    result["hole_forbidden"] = float(np.mean([
        forbidden_share(real[pairs[:, 0], s], real[pairs[:, 1], s], allowed)
        for s in range(real.shape[1])]))
    result["data_forbidden"] = forbidden_share(truth[pairs[:, 0]],
                                               truth[pairs[:, 1]], allowed)
    print(json.dumps(result))
    with open(os.path.join(out, "results.jsonl"), "a") as f:
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
