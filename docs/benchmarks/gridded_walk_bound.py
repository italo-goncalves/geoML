"""The fold-free bound of a gridded walk, 2026-10-25 (`docs/gridded-gp.md`,
stage 6, gate 1).

Usage: python docs/benchmarks/gridded_walk_bound.py [cpu|gpu]

A walk's step is invertible while ``step · amp`` times the field's slope
stays below one, and the model bounds the slope of a unit-variance field by
`model.LIPSCHITZ` over its range. Here, for the Gaussian, Matérn 5/2 and
Matérn 3/2 kernels, a field at its prior on the unit square (range 0.3,
spacing 1/24, eight realizations): the slope's standard deviation and its
largest component and 2-norm over the grid's interior, each times the
range, and then the share of the grid's cells a walk of five steps of 0.02
folds -- ``det ∂x_K/∂t <= 0`` by central differences -- at a quarter, half,
three quarters and 95% of the bound `LIPSCHITZ` gives, and of the bound
three standard deviations of the slope would have given.

Results go to `docs/benchmarks/figures/gridded_walk_bound_<label>.txt`.
"""
import os
import sys

LABEL = sys.argv[1] if len(sys.argv) > 1 else "cpu"
if LABEL != "gpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
here = os.path.dirname(os.path.abspath(__file__))
root = os.environ.get("GEOML_ROOT") or os.path.abspath(
    os.path.join(here, "..", ".."))
sys.path.insert(0, root)
import numpy as np  # noqa: E402

import geoml  # noqa: E402
import geoml.gridded as gridded  # noqa: E402
import geoml.gridded.model as gm  # noqa: E402

OUT = os.path.join(here, "figures", "gridded_walk_bound_%s.txt" % LABEL)
RANGE = 0.3
lines = []


def say(text=""):
    print(text, flush=True)
    lines.append(text)


def determinants(end, grid):
    shape = grid.shape
    x = end.reshape(end.shape[0], shape[0], shape[1], 2)
    dx0 = (x[:, 2:, 1:-1] - x[:, :-2, 1:-1]) / (2 * grid.spacing[0])
    dx1 = (x[:, 1:-1, 2:] - x[:, 1:-1, :-2]) / (2 * grid.spacing[1])
    return dx0[..., 0] * dx1[..., 1] - dx0[..., 1] * dx1[..., 0]


rng = np.random.default_rng(0)
x = rng.uniform(0.0, 1.0, (60, 2))
say("## The walk's fold-free bound (%s)" % LABEL)
say()
say("| kernel | slope sd × r | max component × r | max 2-norm × r | "
    "folded at 0.25 / 0.5 / 0.75 / 0.95 of the bound | at 0.95 of 3 sd's |")
say("|---|---|---|---|---|---|")
for kernel in (geoml.kernels.Gaussian(), geoml.kernels.Matern52(),
               geoml.kernels.Matern32()):
    geoml.set_seed(3)
    data = geoml.data.PointData.from_array(x)
    data.add_continuous_variable("V", np.sin(4 * x[:, 0]))
    coordinates = gridded.Coordinates([1 / 24, 1 / 24],
                                      extent=[[0.0, 0.0], [1.0, 1.0]])
    field = gridded.GP(coordinates, size=2, kernel=kernel)
    walk = gridded.Walk(field, step=0.02, n_steps=5)
    leaf = gridded.GP(walk, isotropic=True)
    model = gridded.GriddedVGP(
        data, {"V": geoml.likelihood.Gaussian(geoml.warping.Identity(1))},
        leaf, options=geoml.models._ModelOptions(verbose=False))
    field.parameters["ranges"].set_value([RANGE, RANGE])
    _, hidden, _ = model._forward()
    points = field.grid.points()
    at = np.broadcast_to(points[None], (model.n_realizations,) + points.shape)
    slopes = model._field_slopes(field, hidden[id(field)], at)
    lo, hi = field.grid.readable_range()
    inner = np.all((points > lo + 0.1) & (points < hi - 0.1), axis=1)
    norms = np.linalg.norm(slopes[:, inner], ord=2, axis=(2, 3))
    sd = np.std(slopes[:, inner][..., 0, 0]) * RANGE
    shares = []
    bound = RANGE / (walk.step * gm.LIPSCHITZ)
    for share in (0.25, 0.5, 0.75, 0.95):
        walk.parameters["amp"].set_value(share * bound)
        shares.append(np.mean(determinants(model._walk(walk, hidden),
                                           field.grid) <= 0))
    walk.parameters["amp"].set_value(0.95 * RANGE / (walk.step * 3 * sd))
    loose = np.mean(determinants(model._walk(walk, hidden), field.grid) <= 0)
    say("| %s | %.2f | %.2f | %.2f (%.2f-%.2f a realization) | %s | %.4f |"
        % (type(kernel).__name__, sd,
           np.abs(slopes[:, inner]).max() * RANGE, norms.max() * RANGE,
           norms.max(axis=1).min() * RANGE, norms.max(axis=1).max() * RANGE,
           " / ".join("%.4f" % v for v in shares), loose))
say()
say("`LIPSCHITZ` = %.0f." % gm.LIPSCHITZ)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
