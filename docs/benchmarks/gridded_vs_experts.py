"""The gridded GP against geoML's experts, 2026-10-27 (`docs/gridded-gp.md`,
stage 7).

Usage: python docs/benchmarks/gridded_vs_experts.py CASE ARM SIZE SEED
       python docs/benchmarks/gridded_vs_experts.py summary

``CASE`` is ``walker`` (the exhaustive Walker Lake field, ``SIZE`` points
drawn for training and 20 000 of the rest held out), ``synthetic`` (a
known 3-D field on a 100 x 100 x 50 box, ranges 60, 45 and 30, measured
with noise of sd 0.3 at ``SIZE`` random points, 20 000 more held out) or
``tom`` (Tom East's 817 Zn assays from GeoScape's Macpass 03 project,
``SIZE`` ignored, scored by `cross_validate` over five folds of whole
holes). ``ARM`` is ``gridded:<spacing>`` -- a `gridded.GP` at that spacing,
trained by `GriddedVGP.train` at its defaults -- or ``experts:<M>`` -- a
`BasicGP` on `M` k-means inducing points divided into ``M / 250`` experts
(at least one) behind an `Isotropic(50)` (the manual's Walker models),
trained full-batch for 2000 iterations below 1e4 data and by expert for
1000 epochs above.
Both read a Matern 3/2 through a Gaussian likelihood, `BoxCox -> ZScore`
for a grade (the shift found by `initialize` on Walker, one percent on Tom
East) and `ZScore` for the synthetic field; on Tom East both sides
read the anisotropy frame of the GeoScape runs (azimuth 345, dip 15, rake
70), the experts through `Anisotropy3D(100, 0.75, 0.5)` as those runs did.

A run first trains and predicts a small copy of itself, untimed, so that
the device and the libraries are warm; then it times the model built,
trained and predicted at the held-out points (on Tom East, built, trained
and cross-validated), and scores the held-out measurements by their
measurement samples (20 realizations, 8 noise nodes): rmse of the
samples' mean, CRPS, the 90% interval's coverage and goodness. It saves
the scores, the seconds, the GPU's peak allocation and the process's peak
memory to `figures/gridded_vs_experts_<case>_<arm>_<size>_<seed>.json`;
``summary`` tabulates the means over seeds in
`figures/gridded_vs_experts.txt` and draws each case's scores against
seconds in `figures/gridded_vs_experts_<case>.png`.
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
TOM = ("/mnt/c/Big data/GeoScape projects/Macpass 03/exchanges/_shared/"
       "d3ac2c986ce6587790ae9d61c8fd1c6385197dfeb68a265ba9813adf1d7c9472/"
       "points.csv")
TOM_ANGLES = (345.0, 15.0, 70.0)
HELD_OUT = 20000
SYNTHETIC_BOX = (100.0, 100.0, 50.0)
SYNTHETIC_RANGES = (60.0, 45.0, 30.0)
SYNTHETIC_NOISE = 0.3
N_SIM, N_NODES = 20, 8
POINTS_PER_EXPERT = 250
FULL_ITERATIONS = 2000
EXPERT_EPOCHS = 1000

if sys.argv[1] == "summary":
    import numpy as np
else:
    import numpy as np
    import tensorflow as tf
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    import geoml
    import geoml.gridded as gridded
    import geoml.latent as latent


def walker(n, seed):
    _, grid = geoml.datasets.walker()
    x = np.asarray(grid.coordinates, float)
    y = np.asarray(grid.variables["V"].measurements.values, float).ravel()
    order = np.random.default_rng(seed).permutation(len(x))
    train, test = order[:n], order[n:n + HELD_OUT]
    return x[train], y[train], x[test], y[test], \
        [x.min(axis=0), x.max(axis=0)]


def synthetic_field(x):
    # a Matern 3/2 field by random Fourier features: frequencies from its
    # spectral density, a Student's t of three degrees of freedom, scaled
    # by the ranges (geoML's effective range, the correlation 5 ranges in)
    rng = np.random.default_rng(20261027)
    n_features = 4000
    g = rng.standard_normal((n_features, 3))
    u = rng.chisquare(3, n_features)[:, None]
    frequencies = g * np.sqrt(3.0 / u) * 5.0 / np.sqrt(3.0) \
        / np.asarray(SYNTHETIC_RANGES)
    phase = rng.uniform(0.0, 2 * np.pi, n_features)
    return np.sqrt(2.0 / n_features) * np.cos(x @ frequencies.T + phase) \
        .sum(axis=1)


def synthetic(n, seed):
    rng = np.random.default_rng(seed)
    box = np.asarray(SYNTHETIC_BOX)
    x = rng.uniform(0.0, 1.0, (n, 3)) * box
    held = np.random.default_rng(999).uniform(0.0, 1.0, (HELD_OUT, 3)) * box
    noisy = np.random.default_rng(1000 + seed)
    y = synthetic_field(x) + SYNTHETIC_NOISE * noisy.standard_normal(n)
    y_held = synthetic_field(held) \
        + SYNTHETIC_NOISE * np.random.default_rng(998).standard_normal(
            HELD_OUT)
    return x, y, held, y_held, [np.zeros(3), box]


def tom():
    import pandas as pd
    frame = pd.read_csv(TOM).dropna(subset=["Zn"]).reset_index(drop=True)
    data = geoml.data.PointData(frame, ["X", "Y", "Z"])
    data.add_continuous_variable("V", frame["Zn"].to_numpy(float))
    data.add_metadata("HOLEID", frame["HOLEID"].to_numpy())
    target = geoml.data.Grid3D.from_data(data, step=10.0)
    data.spatial_k_fold(target, k=5, groups="HOLEID", seed=0)
    return data


def likelihood(case):
    wp = geoml.warping
    if case == "synthetic":
        return geoml.likelihood.Gaussian(wp.ZScore(1))
    # Tom East's Zn has no zeros but 1% of its assays at a 0.005% floor,
    # which the shift `None` finds puts so deep in the logarithm that both
    # arms' in-sample measurement samples reached 1e3-5e3% (the exponent
    # trains to zero); a shift of one percent keeps them under 220
    shift = 1.0 if case == "tom" else None
    return geoml.likelihood.Gaussian(wp.ChainedWarping(
        wp.BoxCox(1, shift=shift), wp.ZScore(1)))


def build(case, arm, data, extent):
    kind, value = arm.split(":")
    if kind == "gridded":
        spacing = float(value)
        angles = TOM_ANGLES if case == "tom" else (0.0, 0.0, 0.0)
        if data.n_dim == 2:
            angles = angles[:1]
        node = gridded.GP(gridded.Coordinates(
            [spacing] * data.n_dim, *angles, extent=extent),
            kernel=geoml.kernels.Matern32())
        model = gridded.GriddedVGP(data, {"V": likelihood(case)}, node,
                                   options=geoml.models._ModelOptions(
                                       verbose=False))
        return model, lambda: model.train()
    m = int(value)
    k = max(1, round(m / POINTS_PER_EXPERT))
    points = geoml.data.inducing.from_kmeans(data, m, seed=0)
    if k > 1:
        points = geoml.data.inducing.experts(points, k, overlap=0.1, seed=0)
    # the range prior's mode is one in the transform's units: without one
    # it pulls the ranges to a metre (on Walker 1000 points: rmse 198
    # against 138 for the gridded model)
    transform = geoml.transform.Anisotropy3D(100.0, 0.75, 0.5, *TOM_ANGLES) \
        if case == "tom" else geoml.transform.Isotropic(50.0)
    node = latent.BasicGP(latent.BasicInput(points, transform=transform),
                          kernel=geoml.kernels.Matern32())
    # a fixed count: on Walker at 1000 points `training_tolerance=0.01`
    # stopped at 123 iterations 330 nats short (rmse 179 against 140) and
    # 0.001 at 513, 60 short (147); 2000 come within 20 nats of 5000
    model = geoml.models.VGPNetwork(
        data, {"V": likelihood(case)}, latent_network=node,
        options=geoml.models.GPOptions(verbose=False))
    if data.n_data < 10000 or k == 1:
        return model, lambda: model.train_full(max_iter=FULL_ITERATIONS)
    # on Walker at 1e4 points, 2000 inducing points in 8 experts, by expert
    # (GPU): 10 epochs rmse 206 / 18 s, 30 159 / 32 s, 100 131 / 107 s, 300
    # 117 / 301 s, 1000 113 / 986 s; full-batch 2000 iterations 110 / 1191 s
    return model, lambda: model.train_by_expert(epochs=EXPERT_EPOCHS)


def scored(model, x, y):
    """The held-out measurements' scores, from their measurement samples."""
    target = geoml.data.PointData.from_array(x)
    target.add_continuous_variable("V", y)
    acc = geoml.models._fresh_scores()
    inside = 0
    for rows, samples in model.measurement_batches(target, n_sim=N_SIM,
                                                   n_nodes=N_NODES):
        draw = samples["V"][:, 0, :]
        truth = y[rows]
        geoml.models._accumulate(acc, truth, draw)
        low, high = np.quantile(draw, [0.05, 0.95], axis=1)
        inside += int(np.sum((truth >= low) & (truth <= high)))
    out = geoml.models._scores_from(acc)
    out["cov90"] = inside / len(y)
    return out


def peak_gpu_mb():
    if not tf.config.list_physical_devices("GPU"):
        return None
    return tf.config.experimental.get_memory_info("GPU:0")["peak"] / 2 ** 20


def run(case, arm, size, seed):
    geoml.set_seed(seed)
    if case == "tom":
        data = tom()
        extent = None
    else:
        draw = walker if case == "walker" else synthetic
        x, y, x_held, y_held, box = draw(size, seed)
        data = geoml.data.PointData.from_array(x)
        data.add_continuous_variable("V", y)
        extent = np.stack(box)

    # warm: the same arm on a few rows, trained briefly and predicted (the
    # experts' arm on as many inducing points as a few rows can hold)
    small = data[np.arange(data.n_data) < min(300, data.n_data)]
    warm_arm = arm if arm.startswith("gridded") else "experts:100"
    warm, _ = build(case, warm_arm, small, extent)
    if arm.startswith("gridded"):
        warm.train(evaluations=5, epochs=1)
    else:
        warm.train_full(max_iter=5)
    warm.predict(small[np.arange(small.n_data) < 50], n_sim=2)
    del warm
    if tf.config.list_physical_devices("GPU"):
        tf.config.experimental.reset_memory_stats("GPU:0")

    geoml.set_seed(seed)
    start = time.perf_counter()
    model, train = build(case, arm, data, extent)
    train()
    out = dict(case=case, arm=arm, size=size, seed=seed,
               n_data=data.n_data, train_seconds=time.perf_counter() - start)
    if case == "tom":
        start = time.perf_counter()
        oof, table = geoml.models.cross_validate(model, n_sim=N_SIM,
                                                 n_nodes=N_NODES)
        out["predict_seconds"] = time.perf_counter() - start
        pooled = table[table["fold"] == "all"].iloc[0]
        out["scores"] = {key: float(pooled[key]) for key in
                         ("n", "rmse", "mae", "bias", "crps", "goodness")}
        pit = np.asarray(oof.get_metadata("pit_V"), float)
        out["scores"]["cov90"] = float(np.mean((pit >= 0.05)
                                               & (pit <= 0.95)))
    else:
        target = geoml.data.PointData.from_array(x_held)
        start = time.perf_counter()
        model.predict(target, n_sim=N_SIM)
        out["predict_seconds"] = time.perf_counter() - start
        out["scores"] = scored(model, x_held, y_held)
    out["seconds"] = out["train_seconds"] + out["predict_seconds"]
    out["gpu_peak_mb"] = peak_gpu_mb()
    out["peak_mb"] = resource.getrusage(
        resource.RUSAGE_SELF).ru_maxrss / 1024.0
    out["device"] = "gpu" if tf.config.list_physical_devices("GPU") \
        else "cpu"
    if arm.startswith("gridded"):
        out["grid"] = list(model.leaf.grid.shape)
    name = "gridded_vs_experts_%s_%s_%d_%d.json" % (
        case, arm.replace(":", "-"), size, seed)
    with open(os.path.join(FIGURES, name), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out), flush=True)


def summary():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = []
    for path in glob.glob(os.path.join(FIGURES, "gridded_vs_experts_*.json")):
        with open(path, encoding="utf-8") as f:
            runs.append(json.load(f))
    lines = ["## The gridded GP against the experts (%s)"
             % ", ".join(sorted({r["device"] for r in runs})), ""]
    keys = ("rmse", "crps", "cov90", "goodness")
    for case in ("walker", "synthetic", "tom"):
        mine = [r for r in runs if r["case"] == case]
        if not mine:
            continue
        lines += ["### " + case, "",
                  "| N | arm | seeds | rmse | crps | cov90 | goodness | "
                  "train s | predict s | GPU MB | peak MB |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        groups = {}
        for r in mine:
            groups.setdefault((r["size"], r["arm"]), []).append(r)
        sizes = sorted({s for s, _ in groups})
        fig, axes = plt.subplots(1, len(sizes), figsize=(4.5 * len(sizes), 4),
                                 squeeze=False)
        for j, size in enumerate(sizes):
            for family, colour in (("gridded", "C0"), ("experts", "C1")):
                points = []
                arms = sorted((a for s, a in groups if s == size
                               and a.startswith(family)),
                              key=lambda a: float(a.split(":")[1]))
                for arm in arms:
                    rs = groups[(size, arm)]
                    mean = {k: np.mean([r["scores"][k] for r in rs])
                            for k in keys}
                    seconds = np.mean([r["seconds"] for r in rs])
                    gpu = [r["gpu_peak_mb"] for r in rs
                           if r["gpu_peak_mb"] is not None]
                    lines.append(
                        "| %d | %s | %d | %.4g | %.4g | %.3f | %.3f | %.0f | "
                        "%.0f | %s | %.0f |" % (
                            rs[0]["n_data"], arm, len(rs), mean["rmse"],
                            mean["crps"], mean["cov90"], mean["goodness"],
                            np.mean([r["train_seconds"] for r in rs]),
                            np.mean([r["predict_seconds"] for r in rs]),
                            "%.0f" % np.mean(gpu) if gpu else "-",
                            np.mean([r["peak_mb"] for r in rs])))
                    points.append((seconds, mean["crps"], arm.split(":")[1]))
                if points:
                    s, c, labels = zip(*points)
                    ax = axes[0, j]
                    ax.plot(s, c, "o-", color=colour, label=family)
                    for si, ci, label in points:
                        ax.annotate(label, (si, ci), fontsize=7,
                                    xytext=(3, 3), textcoords="offset points")
            ax = axes[0, j]
            ax.set_xscale("log")
            ax.set_xlabel("train + predict, s")
            ax.set_ylabel("held-out CRPS")
            ax.set_title("%s, N = %d" % (case, groups[next(
                k for k in groups if k[0] == size)][0]["n_data"]))
            ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(FIGURES, "gridded_vs_experts_%s.png" % case),
                    dpi=120)
        lines.append("")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(FIGURES, "gridded_vs_experts.txt"), "w",
              encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    else:
        run(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
