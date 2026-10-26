"""Stage 6's second gate for the gridded GP: the walk on two small cases,
2026-10-25 (`docs/gridded-gp.md`).

Usage: python docs/benchmarks/gridded_stage6.py e11|vein [cpu|gpu]

``e11``: the research's folded band (`gridded_stage5.py`, its own generator,
imported read-only), the Gaussian kernel, coordinate spacing 1/24: the
shallow model, the hidden-axis network of stage 5 and the walk -- a field
of two outputs walked ten steps of 0.02, read by an isotropic node -- each
searched by three epochs of an E-step and 100 evaluations, against the
exact GP at the research's fit. Scores on the 1500 held-out points, the
noise included.

``vein``: geoML's folded vein drilled (`fold_regression/fold_drillholes.py`:
the ore region of a folded layer on [-8, 8] x [-20, 0], five holes sampled
every 0.2 m, 497 samples), the probit standing in for geoML's hierarchical
indicator, the Gaussian kernel throughout (geoML's reader is a Matérn
3/2), both arms on grids of 0.4 m, the walk at four realizations (eight would put its 497 samples at
the dense limit, 34 s a bound): the shallow model against the walk, the
same search, each map
of P(ore) on the truth's 161 x 201 grid scored against it as geoML's script
scores its own -- cell accuracy, the ore's IoU, Brier and log scores, ore
bodies (P > 0.5, 8-connected, 20 cells or more; the truth has one) -- beside
geoML's numbers for its stationary and deep models.

Results go to `docs/benchmarks/figures/gridded_stage6_<case>_<label>.txt`.
"""
import os
import sys
import time

CASE = sys.argv[1] if len(sys.argv) > 1 else "e11"
LABEL = sys.argv[2] if len(sys.argv) > 2 else "cpu"
if LABEL != "gpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
here = os.path.dirname(os.path.abspath(__file__))
root = os.environ.get("GEOML_ROOT") or os.path.abspath(
    os.path.join(here, "..", ".."))
sys.path.insert(0, root)
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

import geoml  # noqa: E402
import geoml.gridded as gridded  # noqa: E402

EVALUATIONS, EPOCHS = 100, 3
if os.environ.get("GATE_SMOKE"):
    EVALUATIONS, EPOCHS = 6, 1
    LABEL += "_smoke"
OUT = os.path.join(here, "figures",
                   "gridded_stage6_%s_%s.txt" % (CASE, LABEL))
lines = []


def say(text=""):
    print(text, flush=True)
    lines.append(text)


def options():
    return geoml.models._ModelOptions(verbose=False)


def train(model):
    start = time.perf_counter()
    model.train(evaluations=EVALUATIONS, epochs=EPOCHS)
    return time.perf_counter() - start


def walk_leaf(coordinates, kernel, step, n_steps):
    field = gridded.GP(coordinates, size=2)
    walk = gridded.Walk(field, step=step, n_steps=n_steps)
    return gridded.GP(walk, kernel=kernel, isotropic=True), walk


def report_walk(walk):
    field = walk.field
    say("  walk: amp %.3g (reach %.3g), field ranges %s" % (
        walk.amplitude, walk.step * walk.n_steps * walk.amplitude,
        np.round(np.asarray(field.parameters["ranges"].get_value()),
                 3).tolist()))


def e11():
    sys.argv = [sys.argv[0], LABEL]
    source = open(os.path.join(here, "gridded_stage5.py"),
                  encoding="utf-8").read()
    gate = {"__file__": os.path.join(here, "gridded_stage5.py"),
            "__name__": "gate"}
    exec(compile(source[:source.index('say("## E11')], "gate", "exec"),
         gate)
    say("## E11 on the folded band: the walk (%s)" % LABEL)
    say()
    say("| arm | RMSE | RMSE vs f | NLPD | CRPS | cov 90 | bound | s |")
    say("|---|---|---|---|---|---|---|---|")

    def row(name, s, bound=None, seconds=None):
        say("| %s | %.4f | %.4f | %.3f | %.4f | %.2f | %s | %s |" % (
            name, s["rmse"], s["rmse_f"], s["nlpd"], s["crps"], s["cov90"],
            "" if bound is None else "%.1f" % bound,
            "" if seconds is None else "%.0f" % seconds))

    for name in ("exact GP", "shallow", "deep plain"):
        row("research: " + name, gate["RESEARCH"][name])
    for name, deep in (("shallow", False), ("hidden axis", True)):
        model, leaf, hidden, likelihood = gate["build"](deep=deep)
        seconds = train(model)
        bound, _ = model.log_likelihood()
        row(name, gate["scores"](*gate["predictive"](model, likelihood)),
            bound, seconds)
    geoml.set_seed(gate["SEED"])
    coordinates = gridded.Coordinates([gate["SPACING"]] * 2,
                                      extent=[[0.0, 0.0], [1.0, 1.0]])
    leaf, walk = walk_leaf(coordinates, geoml.kernels.Gaussian(), 0.02, 10)
    likelihood = geoml.likelihood.Gaussian(geoml.warping.Identity(1))
    model = gridded.GriddedVGP(gate["data"](), {"V": likelihood}, leaf,
                               options=options())
    seconds = train(model)
    bound, _ = model.log_likelihood()
    row("walk", gate["scores"](*gate["predictive"](model, likelihood)),
        bound, seconds)
    report_walk(walk)


# geoML's own run of its folded vein (`fold_regression/README.md`): five
# holes, its stationary and deep models
GEOML_VEIN = {"stationary": (0.940, 0.790, 0.046, 0.172, 1),
              "deep": (0.962, 0.859, 0.029, 0.100, 1)}
HOLES = [(-4.5, 20), (-1.5, -20), (1.0, 0), (3.0, -40), (7.5, -20)]
# 0.4 m, not the drilling's 0.2: the ore runs 3 m thick down a column at
# the median, and the walk's field at 0.2 m holds 8181 sites an output,
# past the dense limit, where float32 conjugate gradients converged at no
# grid precision from 10 to 1e4 (at 1e3 they returned NaN); at 0.4 m its
# 2091 take the Cholesky
VEIN_SPACING = 0.4
VEIN_REALIZATIONS = 4


def vein():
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
    coords, rock = np.concatenate(coords), np.concatenate(rock)
    gx, gy = np.meshgrid(np.linspace(-8, 8, 161), np.linspace(-20, 0, 201))
    grid_points = np.stack([gx.ravel(), gy.ravel()], axis=1)

    say("## The folded vein drilled: the walk (%s)" % LABEL)
    say()
    say("%d samples, %d ore; spacing %.2f m" % (len(rock),
                                                 np.sum(rock == "ore"),
                                                 VEIN_SPACING))
    say()
    say("| arm | accuracy | IoU | Brier | log score | bodies | bound | s |")
    say("|---|---|---|---|---|---|---|---|")
    for name, s in GEOML_VEIN.items():
        say("| geoML: %s | %.3f | %.3f | %.3f | %.3f | %d | | |"
            % ((name,) + s))
    for name in ("shallow", "walk"):
        geoml.set_seed(1)
        data = geoml.data.PointData.from_array(coords)
        data.add_binary_variable("Rock", ["ore", "waste"], rock)
        coordinates = gridded.Coordinates(
            [VEIN_SPACING] * 2, extent=[[-8.0, -20.0], [8.0, 0.0]])
        if name == "shallow":
            leaf, walk = gridded.GP(coordinates,
                                    kernel=geoml.kernels.Gaussian()), None
        else:
            leaf, walk = walk_leaf(coordinates, geoml.kernels.Gaussian(),
                                   0.2, 10)
        likelihood = geoml.likelihood.Bernoulli()
        model = gridded.GriddedVGP(data, {"Rock": likelihood}, leaf,
                                   options=options())
        if walk is not None:
            # four realizations, not the default eight: 497 samples times
            # eight is 3976 rows, the dense limit, and 34 s a bound
            model.n_realizations = VEIN_REALIZATIONS
        if os.environ.get("TIME_ONLY"):
            model.e_step(sweeps=1)
            start = time.perf_counter()
            model.log_likelihood()
            say("%s: one bound %.1f s" % (name, time.perf_counter() - start))
            continue
        seconds = train(model)
        bound, _ = model.log_likelihood()
        state, inputs = model._prediction(0)
        mean, variance, _, _ = model._predict_rows(state, grid_points, inputs)
        mean = np.asarray(mean, float)[:, 0]
        variance = np.asarray(variance, float)[:, 0]
        shift = float(np.ravel(likelihood.parameters["shift"]
                               .get_value())[0])
        slope = float(np.ravel(likelihood.parameters["slope"]
                               .get_value())[0])
        from scipy.special import ndtr
        p = ndtr(slope * (mean + shift)
                 / np.sqrt(1.0 + slope ** 2 * variance)).reshape(201, 161)
        labels, count = ndimage.label(p > 0.5, structure=np.ones((3, 3)))
        sizes = ndimage.sum(np.ones_like(p), labels, range(1, count + 1))
        q = np.clip(np.where(truth, p, 1 - p), 1e-6, 1)
        say("| %s | %.3f | %.3f | %.3f | %.3f | %d | %.1f | %.0f |" % (
            name, np.mean((p > 0.5) == truth),
            np.sum((p > 0.5) & truth) / np.sum((p > 0.5) | truth),
            np.mean((p - truth) ** 2), np.mean(-np.log(q)),
            int(np.sum(sizes >= 20)), bound, seconds))
        if walk is not None:
            report_walk(walk)
        np.savez_compressed(OUT.replace(".txt", "_%s.npz" % name), p=p)


{"e11": e11, "vein": vein}[CASE]()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
if not os.environ.get("TIME_ONLY"):
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
