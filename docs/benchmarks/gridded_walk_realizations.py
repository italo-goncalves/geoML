"""How many realizations a walk-only network needs, 2026-10-26
(`docs/gridded-gp.md`, stage 6).

Usage: python docs/benchmarks/gridded_walk_realizations.py e11|vein S SEED
       python docs/benchmarks/gridded_walk_realizations.py summary

Every realization walks the field's posterior mean, so a network whose
only deep node is a walk propagates ``S`` identical copies. One run trains
the walk of stage 6's second gate -- three epochs of an E-step and 100
evaluations, the model's seed moved by ``SEED`` and the data not -- at
``S`` realizations, and saves its scores, bound, training time, the time
of one bound and of one E-step sweep at the end, and the process's peak
memory to `figures/gridded_walk_realizations_<case>_<S>_<SEED>.json`;
``summary`` tabulates them in `figures/gridded_walk_realizations_cpu.txt`.
"""
import glob
import json
import os
import resource
import sys
import time

here = os.path.dirname(os.path.abspath(__file__))
root = os.environ.get("GEOML_ROOT") or os.path.abspath(
    os.path.join(here, "..", ".."))
sys.path.insert(0, root)
FIGURES = os.path.join(here, "figures")
VEIN_EXTENT = [[-8.0, -20.0], [8.0, 0.0]]
HOLES = [(-4.5, 20), (-1.5, -20), (1.0, 0), (3.0, -40), (7.5, -20)]


def vein_samples(np):
    truth = np.load(os.path.join(here, "fold_regression", "figures",
                                 "vein_truth.npz"))["ore"]

    def cell(x, y):
        return (np.clip(np.round((y + 20) / 0.1).astype(int), 0, 200),
                np.clip(np.round((x + 8) / 0.1).astype(int), 0, 160))

    coords, rock = [], []
    for x0, angle in HOLES:
        t = np.arange(0, 40, 0.2)
        x = x0 + t * np.sin(np.radians(angle))
        y = -t * np.cos(np.radians(angle))
        inside = (x >= -8) & (x <= 8) & (y >= -20)
        x, y = x[inside], y[inside]
        coords.append(np.stack([x, y], axis=1))
        rock.append(np.where(truth[cell(x, y)], "ore", "waste"))
    return truth, np.concatenate(coords), np.concatenate(rock)


def run(case, n_sim, seed):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import numpy as np
    from scipy import ndimage
    from scipy.special import ndtr

    import geoml
    import geoml.gridded as gridded

    def walk_leaf(coordinates, step):
        field = gridded.GP(coordinates, size=2,
                           kernel=geoml.kernels.Gaussian())
        walk = gridded.Walk(field, step=step, n_steps=10)
        return gridded.GP(walk, kernel=geoml.kernels.Gaussian(),
                          isotropic=True), walk

    if case == "e11":
        sys.argv = [sys.argv[0], "cpu"]
        source = open(os.path.join(here, "gridded_stage5.py"),
                      encoding="utf-8").read()
        gate = {"__file__": os.path.join(here, "gridded_stage5.py"),
                "__name__": "gate"}
        exec(compile(source[:source.index('say("## E11')], "gate", "exec"),
             gate)
        geoml.set_seed(gate["SEED"] + seed)
        # after the seed: the options draw the model's own (the search's)
        options = geoml.models._ModelOptions(verbose=False)
        coordinates = gridded.Coordinates([gate["SPACING"]] * 2,
                                          extent=[[0.0, 0.0], [1.0, 1.0]])
        leaf, walk = walk_leaf(coordinates, 0.02)
        likelihood = geoml.likelihood.Gaussian(geoml.warping.Identity(1))
        model = gridded.GriddedVGP(gate["data"](), {"V": likelihood}, leaf,
                                   options=options)
    else:
        truth, coords, rock = vein_samples(np)
        geoml.set_seed(1 + seed)
        options = geoml.models._ModelOptions(verbose=False)
        data = geoml.data.PointData.from_array(coords)
        data.add_binary_variable("Rock", ["ore", "waste"], rock)
        coordinates = gridded.Coordinates([0.4, 0.4], extent=VEIN_EXTENT)
        leaf, walk = walk_leaf(coordinates, 0.2)
        likelihood = geoml.likelihood.Bernoulli()
        model = gridded.GriddedVGP(data, {"Rock": likelihood}, leaf,
                                   options=options)
    model.n_realizations = n_sim
    start = time.perf_counter()
    model.train(evaluations=100, epochs=3)
    out = dict(case=case, realizations=n_sim, seed=seed,
               train_seconds=time.perf_counter() - start,
               amp=walk.amplitude)
    start = time.perf_counter()
    out["bound"] = float(model.log_likelihood()[0])
    out["bound_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    model.e_step(sweeps=1, refresh=False)
    out["sweep_seconds"] = time.perf_counter() - start
    if case == "e11":
        out["scores"] = gate["scores"](*gate["predictive"](model, likelihood))
    else:
        gx, gy = np.meshgrid(np.linspace(-8, 8, 161),
                             np.linspace(-20, 0, 201))
        points = np.stack([gx.ravel(), gy.ravel()], axis=1)
        state, inputs = model._prediction(0)
        mean, variance, _, _ = model._predict_rows(state, points, inputs)
        mean = np.asarray(mean, float)[:, 0]
        variance = np.asarray(variance, float)[:, 0]
        shift = float(np.ravel(likelihood.parameters["shift"]
                               .get_value())[0])
        slope = float(np.ravel(likelihood.parameters["slope"]
                               .get_value())[0])
        p = ndtr(slope * (mean + shift) / np.sqrt(
            1.0 + slope ** 2 * variance)).reshape(201, 161)
        labels, count = ndimage.label(p > 0.5, structure=np.ones((3, 3)))
        sizes = ndimage.sum(np.ones_like(p), labels, range(1, count + 1))
        q = np.clip(np.where(truth, p, 1 - p), 1e-6, 1)
        out["scores"] = dict(
            accuracy=float(np.mean((p > 0.5) == truth)),
            iou=float(np.sum((p > 0.5) & truth)
                      / np.sum((p > 0.5) | truth)),
            brier=float(np.mean((p - truth) ** 2)),
            log_score=float(np.mean(-np.log(q))),
            bodies=int(np.sum(sizes >= 20)))
    out["peak_mb"] = resource.getrusage(
        resource.RUSAGE_SELF).ru_maxrss / 1024.0
    path = os.path.join(FIGURES, "gridded_walk_realizations_%s_%d_%d.json"
                        % (case, n_sim, seed))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out), flush=True)


def summary():
    rows = [json.load(open(p, encoding="utf-8")) for p in sorted(glob.glob(
        os.path.join(FIGURES, "gridded_walk_realizations_*.json")))]
    lines = ["## Realizations of a walk-only network (cpu)"]
    for case in ("e11", "vein"):
        mine = sorted((r for r in rows if r["case"] == case),
                      key=lambda r: (r["realizations"], r["seed"]))
        if not mine:
            continue
        names = list(mine[0]["scores"])
        lines += ["", "| S | seed | " + " | ".join(names)
                  + " | bound | amp | train s | bound s | sweep s | peak MB |",
                  "|---" * (len(names) + 8) + "|"]
        for r in mine:
            lines.append("| %d | %d | " % (r["realizations"], r["seed"])
                         + " | ".join("%.4f" % r["scores"][n] for n in names)
                         + " | %.1f | %.3g | %.0f | %.2f | %.2f | %.0f |" % (
                             r["bound"], r["amp"], r["train_seconds"],
                             r["bound_seconds"], r["sweep_seconds"],
                             r["peak_mb"]))
    out = os.path.join(FIGURES, "gridded_walk_realizations_cpu.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if sys.argv[1] == "summary":
    summary()
else:
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
