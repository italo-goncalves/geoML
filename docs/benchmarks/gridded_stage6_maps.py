"""Maps of stage 6's second gate for the gridded GP, 2026-10-26
(`docs/gridded-gp.md`).

Usage: python docs/benchmarks/gridded_stage6_maps.py run e11|vein
       python docs/benchmarks/gridded_stage6_maps.py remedy e11|vein VARIANT
       python docs/benchmarks/gridded_stage6_maps.py draw

``run`` trains the arms of `gridded_stage6.py` as it does -- three epochs
of an E-step and 100 evaluations -- plus the walk with its reach held (0.1
on E11, 2 m on the vein), and saves each arm's prediction on a raster, its
walk's end points over the coordinate grid (every realization) or its
hidden field, and its bound at every evaluation, to
`docs/benchmarks/figures/gridded_stage6_maps_<case>.npz`. The vein's
shallow arm and searched walk are already the gate's (its `.npz` maps); the
searched walk's reach was 0.008 m, so nothing of its deformation is lost.

``remedy`` trains the searched walk alone under the remedies `VARIANT`
names, any of ``m`` (walk the field's mean), ``r`` (its ranges capped at
half the grid), ``a`` (a field update kept only where the bound rises) and
``n`` (the full Gauss-Newton step) -- `gridded.model.WALK_OPTIONS` --
saving `figures/gridded_stage6_remedy_<case>_<variant>.npz`; ``seed``
does the same with the shallow model beside it at another seed. Both need
commit d025265: the switch went once (1 + 2) became the walk's only
behaviour, and since then ``run`` walks the field's mean with its ranges
capped, so its walk arms no longer reproduce the first gate.

``draw`` makes `figures/gridded_stage6_{e11,vein}_{maps,walk}.png` and
`figures/gridded_stage6_bounds.png` from the first files, and
`figures/gridded_stage6_remedies.png` and `gridded_stage6_remedies_cpu.txt`
from the second.
"""
import os
import sys
import time

MODE = sys.argv[1] if len(sys.argv) > 1 else "draw"
CASE = sys.argv[2] if len(sys.argv) > 2 else "e11"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
here = os.path.dirname(os.path.abspath(__file__))
root = os.environ.get("GEOML_ROOT") or os.path.abspath(
    os.path.join(here, "..", ".."))
sys.path.insert(0, root)
import numpy as np  # noqa: E402

FIGURES = os.path.join(here, "figures")
EVALUATIONS, EPOCHS = 100, 3
if os.environ.get("GATE_SMOKE"):
    # the plumbing only: overwritten by the real run
    EVALUATIONS, EPOCHS = 6, 1
VEIN_EXTENT = [[-8.0, -20.0], [8.0, 0.0]]
HOLES = [(-4.5, 20), (-1.5, -20), (1.0, 0), (3.0, -40), (7.5, -20)]


def vein_samples():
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


REMEDIES = dict(m="mean", r="longest", a="accept", n="newton")
RANGE_SHARE = 0.5


def run(arms=None, variant=None, seed=0):
    import geoml
    import geoml.gridded as gridded
    import geoml.gridded.model as gm
    from scipy.special import ndtr

    if variant is not None:
        if not hasattr(gm, "WALK_OPTIONS"):
            raise SystemExit("the remedies' switch was removed once (1 + 2) "
                             "became the walk's only behaviour: check out "
                             "d025265 to rerun them")
        for letter in variant:
            gm.WALK_OPTIONS[REMEDIES[letter]] = \
                RANGE_SHARE if letter == "r" else True
        print("remedies:", gm.WALK_OPTIONS, flush=True)

    def options():
        return geoml.models._ModelOptions(verbose=False)

    def walk_leaf(coordinates, step, reach=None):
        field = gridded.GP(coordinates, size=2,
                           kernel=geoml.kernels.Gaussian())
        walk = gridded.Walk(field, step=step, n_steps=10, reach=reach)
        return gridded.GP(walk, kernel=geoml.kernels.Gaussian(),
                          isotropic=True), walk

    def trained(model, name, out):
        start = time.perf_counter()
        model.train(evaluations=EVALUATIONS, epochs=EPOCHS)
        out[name + "/seconds"] = time.perf_counter() - start
        out[name + "/bound"] = model.log_likelihood()[0]
        out[name + "/trace"] = np.array(model.training_log, float)
        print("%s: bound %.1f, %.0f s" % (name, out[name + "/bound"],
                                          out[name + "/seconds"]),
              flush=True)

    def walked(model, walk, name, out):
        _, hidden, _ = model._forward()
        out[name + "/end"] = model._walk(walk, hidden)
        out[name + "/start"] = walk.field.grid.points()
        out[name + "/shape"] = np.array(walk.field.grid.shape)
        out[name + "/amp"] = walk.amplitude

    def raster(model, points):
        state, inputs = model._prediction(0)
        mean, variance, _, _ = model._predict_rows(state, points, inputs)
        return np.asarray(mean, float)[:, 0], \
            np.asarray(variance, float)[:, 0]

    out = {}
    if CASE == "e11":
        sys.argv = [sys.argv[0], "cpu"]
        source = open(os.path.join(here, "gridded_stage5.py"),
                      encoding="utf-8").read()
        gate = {"__file__": os.path.join(here, "gridded_stage5.py"),
                "__name__": "gate"}
        exec(compile(source[:source.index('say("## E11')], "gate", "exec"),
             gate)
        ds = gate["ds"]
        # another seed moves the model's draws and search, not the data
        gate["SEED"] += seed
        gx, gy = np.meshgrid(*ds.grid_axes, indexing="ij")
        points = np.stack([gx.ravel(), gy.ravel()], axis=1)
        out.update(truth=ds.f_grid, x=ds.x, y=ds.y,
                   axis0=ds.grid_axes[0], axis1=ds.grid_axes[1])
        for name in arms or ("shallow", "hidden", "walk", "walk_held"):
            if name in ("shallow", "hidden"):
                model, leaf, hidden, likelihood = gate["build"](
                    deep=name == "hidden")
            else:
                geoml.set_seed(gate["SEED"])
                coordinates = gridded.Coordinates(
                    [gate["SPACING"]] * 2, extent=[[0.0, 0.0], [1.0, 1.0]])
                leaf, walk = walk_leaf(
                    coordinates, 0.02, 0.1 if name == "walk_held" else None)
                likelihood = geoml.likelihood.Gaussian(
                    geoml.warping.Identity(1))
                model = gridded.GriddedVGP(gate["data"](), {"V": likelihood},
                                           leaf, options=options())
            trained(model, name, out)
            out[name + "/mean"], out[name + "/variance"] = raster(model,
                                                                  points)
            out[name + "/scores"] = np.array(list(gate["scores"](
                *gate["predictive"](model, likelihood)).values()))
            if name == "hidden":
                outputs, _, _ = model._forward()
                out["hidden/field"] = np.asarray(outputs[id(hidden)])
                out["hidden/start"] = hidden.grid.points()
                out["hidden/shape"] = np.array(hidden.grid.shape)
            elif name != "shallow":
                walked(model, walk, name, out)
    else:
        truth, coords, rock = vein_samples()
        gx, gy = np.meshgrid(np.linspace(-8, 8, 161),
                             np.linspace(-20, 0, 201))
        points = np.stack([gx.ravel(), gy.ravel()], axis=1)
        out.update(x=coords, ore=rock == "ore")
        for name in arms or ("walk_held",):
            geoml.set_seed(1 + seed)
            data = geoml.data.PointData.from_array(coords)
            data.add_binary_variable("Rock", ["ore", "waste"], rock)
            coordinates = gridded.Coordinates([0.4, 0.4],
                                              extent=VEIN_EXTENT)
            if name == "shallow":
                leaf, walk = gridded.GP(
                    coordinates, kernel=geoml.kernels.Gaussian()), None
            else:
                leaf, walk = walk_leaf(coordinates, 0.2, reach=2.0
                                       if name == "walk_held" else None)
            likelihood = geoml.likelihood.Bernoulli()
            model = gridded.GriddedVGP(data, {"Rock": likelihood}, leaf,
                                       options=options())
            if walk is not None:
                model.n_realizations = 4
            trained(model, name, out)
            mean, variance = raster(model, points)
            shift = float(np.ravel(likelihood.parameters["shift"]
                                   .get_value())[0])
            slope = float(np.ravel(likelihood.parameters["slope"]
                                   .get_value())[0])
            p = ndtr(slope * (mean + shift) / np.sqrt(
                1.0 + slope ** 2 * variance)).reshape(201, 161)
            out[name + "/p"] = p
            out[name + "/scores"] = np.array(_vein_scores(p, truth))
            if walk is not None:
                walked(model, walk, name, out)
    tag = "maps_%s" % CASE if variant is None \
        else "remedy_%s_%s" % (CASE, variant)
    if seed:
        tag += "_s%d" % seed
    np.savez_compressed(os.path.join(
        FIGURES, "gridded_stage6_%s.npz" % tag), **out)


def _vein_scores(p, truth):
    """Accuracy, the ore's IoU, Brier and log scores, bodies of 20 cells."""
    from scipy import ndimage
    labels, count = ndimage.label(p > 0.5, structure=np.ones((3, 3)))
    sizes = ndimage.sum(np.ones_like(p), labels, range(1, count + 1))
    q = np.clip(np.where(truth, p, 1 - p), 1e-6, 1)
    return [np.mean((p > 0.5) == truth),
            np.sum((p > 0.5) & truth) / np.sum((p > 0.5) | truth),
            np.mean((p - truth) ** 2), np.mean(-np.log(q)),
            int(np.sum(sizes >= 20))]


def _grid(name, d):
    """End points and starts as ``[S, n0, n1, 2]`` and ``[n0, n1, 2]``."""
    shape = tuple(d[name + "/shape"])
    start = d[name + "/start"].reshape(shape + (2,))
    end = d[name + "/end"].reshape((-1,) + shape + (2,))
    return start, end


def _box(start):
    """The image extent of a ``[n0, n1, 2]`` grid of points."""
    return [start[0, 0, 0], start[-1, 0, 0], start[0, 0, 1], start[0, -1, 1]]


def _walk_panels(axes, d, name, outline=None):
    """Displacement magnitude with arrows (the longest a fourteenth of the
    box), and the deformed grid."""
    start, end = _grid(name, d)
    move = end.mean(axis=0) - start
    size = np.linalg.norm(move, axis=-1)
    ax = axes[0]
    image = ax.imshow(size.T, origin="lower", extent=_box(start),
                      aspect="auto", cmap="viridis")
    k = max(1, start.shape[0] // 14)
    arrows = (start[-1, 0, 0] - start[0, 0, 0]) / 14 / max(size.max(), 1e-12)
    ax.quiver(start[::k, ::k, 0], start[::k, ::k, 1], move[::k, ::k, 0],
              move[::k, ::k, 1], color="white", angles="xy",
              scale_units="xy", scale=1.0 / arrows, width=0.004)
    if outline is not None:
        outline(ax)
    ax.set_title("%s: the walk's mean displacement\n(arrows x%.3g, amp %.3g; "
                 "max %.3g, median %.3g)" % (
                     name, arrows, float(d[name + "/amp"]), size.max(),
                     np.median(size)), fontsize=9)
    ax.figure.colorbar(image, ax=ax, shrink=0.8)
    if axes[1] is None:
        return
    ax = axes[1]
    k = max(1, start.shape[0] // 25)
    for s, colour in ((0, "tab:red"), (1, "tab:blue")):
        e = end[s]
        for i in range(0, e.shape[0], k):
            ax.plot(e[i, :, 0], e[i, :, 1], color=colour, lw=0.5, alpha=0.7)
        for j in range(0, e.shape[1], k):
            ax.plot(e[:, j, 0], e[:, j, 1], color=colour, lw=0.5, alpha=0.7)
    ax.set_aspect("equal")
    ax.set_title("the coordinate grid walked\n(two realizations, red and "
                 "blue)", fontsize=9)


def draw():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.interpolate import RegularGridInterpolator

    e11 = np.load(os.path.join(FIGURES, "gridded_stage6_maps_e11.npz"))
    vein = np.load(os.path.join(FIGURES, "gridded_stage6_maps_vein.npz"))
    titles = {"shallow": "shallow", "hidden": "hidden axis (stage 5)",
              "walk": "walk, amp searched", "walk_held": "walk, reach held"}

    # E11: the truth and each arm's mean
    names = ["shallow", "hidden", "walk", "walk_held"]
    extent = [0, 1, 0, 1]
    limits = np.percentile(e11["truth"], [1, 99])
    fig, axes = plt.subplots(2, 5, figsize=(19, 7.6), sharex=True,
                             sharey=True)
    axes[0, 0].imshow(e11["truth"].T, origin="lower", extent=extent,
                      cmap="RdBu_r", vmin=limits[0], vmax=limits[1])
    axes[0, 0].scatter(e11["x"][:, 0], e11["x"][:, 1], s=3, c="k")
    axes[0, 0].set_title("E11's truth and the 250 samples", fontsize=9)
    axes[1, 0].axis("off")
    for k, name in enumerate(names):
        mean = e11[name + "/mean"].reshape(e11["truth"].shape)
        rmse, rmse_f, nlpd, crps, cov = e11[name + "/scores"]
        axes[0, k + 1].imshow(mean.T, origin="lower", extent=extent,
                              cmap="RdBu_r", vmin=limits[0], vmax=limits[1])
        axes[0, k + 1].set_title(
            "%s\nRMSE %.4f, NLPD %.3f, bound %.1f" % (
                titles[name], rmse, nlpd, float(e11[name + "/bound"])),
            fontsize=9)
        error = axes[1, k + 1].imshow(
            np.abs(mean - e11["truth"]).T, origin="lower", extent=extent,
            cmap="magma", vmin=0, vmax=0.4)
        axes[1, k + 1].set_title("|mean - truth|, RMSE vs f %.4f" % rmse_f,
                                 fontsize=9)
    fig.colorbar(error, ax=axes[1, 1:], shrink=0.8, label="|error|")
    fig.suptitle("E11, the folded band: each arm's predictive mean")
    fig.savefig(os.path.join(FIGURES, "gridded_stage6_e11_maps.png"),
                dpi=110, bbox_inches="tight")
    plt.close(fig)

    # E11: what each deep arm learned
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    shape = tuple(e11["hidden/shape"])
    field = e11["hidden/field"].mean(axis=0)[..., 0].reshape(shape)
    image = axes[0, 0].imshow(
        field.T, origin="lower", cmap="RdBu_r",
        extent=_box(e11["hidden/start"].reshape(shape + (2,))))
    axes[0, 0].contour(*np.meshgrid(e11["axis0"], e11["axis1"],
                                    indexing="ij"), e11["truth"], levels=[0],
                       colors="k", linewidths=0.6)
    fig.colorbar(image, ax=axes[0, 0], shrink=0.8)
    axes[0, 0].set_title("hidden axis: the hidden field\n(mean of its "
                         "realizations; black: the truth's zero)",
                         fontsize=9)
    axes[0, 1].axis("off")
    axes[0, 2].axis("off")
    _walk_panels(axes[1, :2], e11, "walk_held")
    _walk_panels([axes[0, 1], axes[0, 2]], e11, "walk")
    axes[1, 2].remove()
    ax = fig.add_subplot(2, 3, 6)
    start, end = _grid("walk_held", e11)
    move = RegularGridInterpolator(
        (start[:, 0, 0], start[0, :, 1]), end.mean(axis=0) - start,
        bounds_error=False, fill_value=None)
    gx, gy = np.meshgrid(e11["axis0"], e11["axis1"], indexing="ij")
    at = np.stack([gx.ravel(), gy.ravel()], axis=1)
    walked = at + move(at)
    ax.scatter(walked[:, 0], walked[:, 1], s=2, c=e11["truth"].ravel(),
               cmap="RdBu_r", vmin=limits[0], vmax=limits[1])
    ax.set_aspect("equal")
    ax.set_title("walk, reach held: the truth in the walked coordinates\n"
                 "(an unfolding would line the bands up)", fontsize=9)
    fig.suptitle("E11: the hidden field and the walks")
    fig.savefig(os.path.join(FIGURES, "gridded_stage6_e11_walk.png"),
                dpi=110, bbox_inches="tight")
    plt.close(fig)

    # the vein: P(ore)
    truth, coords, rock = vein_samples()
    ore = rock == "ore"
    vextent = [-8, 8, -20, 0]
    gx, gy = np.meshgrid(np.linspace(-8, 8, 161), np.linspace(-20, 0, 201))

    def outline(ax, colour="0.4"):
        ax.contour(gx, gy, truth.astype(float), levels=[0.5],
                   colors=colour, linewidths=0.8, linestyles="--")

    def holes(ax):
        ax.scatter(coords[~ore, 0], coords[~ore, 1], s=1, c="k")
        ax.scatter(coords[ore, 0], coords[ore, 1], s=2, c="tab:red")

    maps = [("shallow", np.load(os.path.join(
                FIGURES, "gridded_stage6_vein_cpu_shallow.npz"))["p"]),
            ("walk", np.load(os.path.join(
                FIGURES, "gridded_stage6_vein_cpu_walk.npz"))["p"]),
            ("walk_held", vein["walk_held/p"])]
    rows = {}
    for line in open(os.path.join(FIGURES, "gridded_stage6_vein_cpu.txt"),
                     encoding="utf-8"):
        cells = [c.strip() for c in line.split("|")[1:-1]]
        if len(cells) == 8 and cells[0] in ("shallow", "walk"):
            rows[cells[0]] = cells
    fig, axes = plt.subplots(1, 4, figsize=(18, 6), sharey=True)
    axes[0].imshow(truth, origin="lower", extent=vextent, cmap="Greys",
                   vmin=0, vmax=2, aspect="auto")
    holes(axes[0])
    axes[0].set_title("truth and the holes\n%d samples, %d ore"
                      % (len(rock), ore.sum()), fontsize=9)
    for ax, (name, p) in zip(axes[1:], maps):
        image = ax.imshow(p, origin="lower", extent=vextent, cmap="RdBu_r",
                          vmin=0, vmax=1, aspect="auto")
        ax.contour(gx, gy, p, levels=[0.5], colors="k", linewidths=1)
        outline(ax)
        holes(ax)
        accuracy = np.mean((p > 0.5) == truth)
        iou = np.sum((p > 0.5) & truth) / np.sum((p > 0.5) | truth)
        brier = np.mean((p - truth) ** 2)
        bound = rows[name][6] if name in rows \
            else "%.1f" % float(vein["walk_held/bound"])
        ax.set_title("%s\naccuracy %.3f, IoU %.3f\nBrier %.3f, bound %s" % (
            titles[name], accuracy, iou, brier, bound), fontsize=9)
    fig.colorbar(image, ax=axes, shrink=0.7, label="P(ore)")
    fig.suptitle("The folded vein drilled by five holes: the gridded port "
                 "(geoML's own: drillholes_5.png)", y=1.04)
    fig.savefig(os.path.join(FIGURES, "gridded_stage6_vein_maps.png"),
                dpi=110, bbox_inches="tight")
    plt.close(fig)

    # the vein: the held walk
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.5))
    _walk_panels(axes[:2], vein, "walk_held",
                 outline=lambda ax: outline(ax, "tab:red"))
    start, end = _grid("walk_held", vein)
    move = RegularGridInterpolator(
        (start[:, 0, 0], start[0, :, 1]), end.mean(axis=0) - start,
        bounds_error=False, fill_value=None)
    at = np.stack([gx.ravel(), gy.ravel()], axis=1)[::3]
    walked = at + move(at)
    flat = truth.ravel()[::3]
    axes[2].scatter(walked[~flat, 0], walked[~flat, 1], s=0.3,
                    c="lightsteelblue")
    axes[2].scatter(walked[flat, 0], walked[flat, 1], s=0.3, c="tab:red")
    samples = coords + move(coords)
    axes[2].scatter(samples[:, 0], samples[:, 1], s=2, c="k")
    axes[2].set_aspect("equal")
    axes[2].set_title("the truth in the walked coordinates\n(ore red, "
                      "waste blue, samples black)", fontsize=9)
    fig.suptitle("The vein: the walk with its reach held at 2 m (geoML's "
                 "own: drillholes_walk.png)")
    fig.savefig(os.path.join(FIGURES, "gridded_stage6_vein_walk.png"),
                dpi=110, bbox_inches="tight")
    plt.close(fig)

    # the bound at every evaluation
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for name in names:
        trace = e11[name + "/trace"]
        axes[0].plot(np.where(np.isfinite(trace), trace, np.nan), ".",
                     ms=2, label=titles[name])
    axes[0].set_ylim(-50, 130)
    axes[0].set_title("E11: the bound at every evaluation", fontsize=10)
    trace = vein["walk_held/trace"]
    axes[1].plot(np.where(np.isfinite(trace), trace, np.nan), ".", ms=2,
                 color="tab:red", label=titles["walk_held"])
    for name, colour in (("shallow", "tab:blue"), ("walk", "tab:green")):
        if name in rows:
            axes[1].axhline(float(rows[name][6]), color=colour, lw=1,
                            label="%s, final" % titles[name])
    axes[1].set_ylim(-250, -50)
    axes[1].set_title("the vein: the bound at every evaluation",
                      fontsize=10)
    for ax in axes:
        ax.set_xlabel("evaluation (three searches of 100, each after an "
                      "E-step)")
        ax.legend(fontsize=8)
    fig.savefig(os.path.join(FIGURES, "gridded_stage6_bounds.png"),
                dpi=110, bbox_inches="tight")
    plt.close(fig)


def draw_remedies():
    """Each remedy's searched walk on both cases: the table, and per
    variant E11's mean, its walk's displacement, the vein's P(ore) and its
    walk's displacement."""
    import glob
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    e11 = np.load(os.path.join(FIGURES, "gridded_stage6_maps_e11.npz"))
    truth, coords, rock = vein_samples()
    variants = sorted({os.path.basename(f).split("_")[-1][:-4] for f in
                       glob.glob(os.path.join(FIGURES,
                                              "gridded_stage6_remedy_*.npz"))},
                      key=len)
    names = {v: " + ".join(REMEDIES[c] for c in v) for v in variants}
    lines = ["## The walk's remedies (cpu)", "",
             "| remedies | E11 RMSE | NLPD | bound | amp | s | vein "
             "accuracy | IoU | Brier | log score | bodies | bound | amp "
             "| s |", "|---" * 14 + "|"]
    lines.append("| none (the gate) | %.4f | %.3f | %.1f | %.3g | %.0f | "
                 "0.942 | 0.796 | 0.078 | 0.262 | 1 | -78.4 | 0.004 | 960 |"
                 % (e11["walk/scores"][0], e11["walk/scores"][2],
                    float(e11["walk/bound"]), float(e11["walk/amp"]),
                    float(e11["walk/seconds"])))
    gx, gy = np.meshgrid(np.linspace(-8, 8, 161), np.linspace(-20, 0, 201))
    fig, axes = plt.subplots(len(variants), 4,
                             figsize=(18, 4.6 * len(variants)), squeeze=False)
    limits = np.percentile(e11["truth"], [1, 99])
    for row, v in zip(axes, variants):
        cells = []
        for case in ("e11", "vein"):
            path = os.path.join(FIGURES, "gridded_stage6_remedy_%s_%s.npz"
                                % (case, v))
            if not os.path.exists(path):
                cells.append(None)
                continue
            cells.append(np.load(path))
        a, b = cells
        text = ["| %s " % names[v]]
        if a is not None:
            text.append("| %.4f | %.3f | %.1f | %.3g | %.0f " % (
                a["walk/scores"][0], a["walk/scores"][2],
                float(a["walk/bound"]), float(a["walk/amp"]),
                float(a["walk/seconds"])))
            row[0].imshow(a["walk/mean"].reshape(e11["truth"].shape).T,
                          origin="lower", extent=[0, 1, 0, 1], cmap="RdBu_r",
                          vmin=limits[0], vmax=limits[1])
            row[0].set_title("E11, %s\nRMSE %.4f, bound %.1f" % (
                names[v], a["walk/scores"][0], float(a["walk/bound"])),
                fontsize=9)
            _walk_panels([row[1], None], a, "walk")
        else:
            text.append("| | | | | ")
        if b is not None:
            text.append("| %.3f | %.3f | %.3f | %.3f | %d | %.1f | %.3g "
                        "| %.0f |" % (tuple(b["walk/scores"])
                                      + (float(b["walk/bound"]),
                                         float(b["walk/amp"]),
                                         float(b["walk/seconds"]))))
            p = b["walk/p"]
            row[2].imshow(p, origin="lower", extent=[-8, 8, -20, 0],
                          cmap="RdBu_r", vmin=0, vmax=1, aspect="auto")
            row[2].contour(gx, gy, p, levels=[0.5], colors="k",
                           linewidths=1)
            row[2].contour(gx, gy, truth.astype(float), levels=[0.5],
                           colors="0.4", linewidths=0.8, linestyles="--")
            row[2].set_title("vein, %s\naccuracy %.3f, IoU %.3f, bound %.1f"
                             % (names[v], b["walk/scores"][0],
                                b["walk/scores"][1], float(b["walk/bound"])),
                             fontsize=9)
            _walk_panels([row[3], None], b, "walk")
        else:
            text.append("| | | | | | | | |")
        lines.append("".join(text))
    fig.savefig(os.path.join(FIGURES, "gridded_stage6_remedies.png"),
                dpi=100, bbox_inches="tight")
    plt.close(fig)
    with open(os.path.join(FIGURES, "gridded_stage6_remedies_cpu.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if MODE == "remedy":
    run(arms=("walk",), variant=sys.argv[3])
elif MODE == "seed":
    run(arms=("shallow", "walk"), variant=sys.argv[3],
        seed=int(sys.argv[4]))
else:
    {"run": run, "draw": draw, "draw_remedies": draw_remedies}[MODE]()
