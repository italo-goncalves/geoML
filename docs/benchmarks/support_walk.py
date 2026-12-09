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

"""A walk on a support, on chapter 17's folded vein (`docs/support.md`,
stage 13, D19).

The truth is the folded ore layer of `fold_regression/figures/vein_truth.npz`
(161 x 201 cells over [-8, 8] x [-20, 0]); a category takes no support, so
the samples are a grade made of it -- the ore indicator smoothed at 0.3 m,
read bilinearly -- averaged exactly over 1 m composites along
`fold_drillholes.py`'s five holes, with a small measurement error. The
network is `fold_drillholes.py`'s deep one with a Gaussian likelihood: a
base GP at range 20 added to a Matern32 GP reading a walk of a field over
the coordinates at range 2.

`transport [ITER]` trains on the composites' centres and measures, at
intervals of 0.2, 1, 2 and 4 m along the holes, how far the support's
points carried from the centre through the walk's Jacobian land from the
same points walked one by one, against how far the walk moves them.

`fold HOLE ARM [ITER]` leaves hole HOLE (0-4) out, trains on the others'
composites as pieces (ARM `support`, eight points along each 1 m) or at
their centres (`points`), and scores the held-out composites: rmse, CRPS
and 90% coverage of the realizations of the composite average, which on
the support arm is predicted over the composite's support and on the points
arm at its centre. Prints one JSON line.
"""
import json
import os
import sys
import time

import numpy as np
import tensorflow as tf
from scipy import ndimage

import geoml
import geoml.kernels as kr
import geoml.latent as gl
import geoml.likelihood as lk
import geoml.transform as tr
from geoml.latent.inputs import _Inputs, _Support

here = os.path.dirname(os.path.abspath(__file__))
HOLES = [(-4.5, 20), (-1.5, -20), (1.0, 0), (3.0, -40), (7.5, -20)]
LENGTH, PIECES, ERROR = 1.0, 8, 0.02

truth = np.load(os.path.join(here, "fold_regression", "figures",
                             "vein_truth.npz"))["ore"]
grade = ndimage.gaussian_filter(truth.astype(float), 3.0)


def grade_at(x, y):
    """The grade at `(x, y)`, bilinear on the truth's grid."""
    return ndimage.map_coordinates(
        grade, [(y + 20) / 0.1, (x + 8) / 0.1], order=1, mode="nearest")


def composites(length=LENGTH):
    """Each hole's composites: centre `(n, 2)`, direction `(n, 2)`, hole
    id, and the grade averaged exactly over the interval."""
    centres, directions, hole_ids, values = [], [], [], []
    for h, (x0, angle) in enumerate(HOLES):
        u = np.array([np.sin(np.radians(angle)), -np.cos(np.radians(angle))])
        t = np.arange(length / 2, 40, length)
        c = np.array([x0, 0.0]) + t[:, None] * u
        ends = c[:, None, :] + np.array([-0.5, 0.5])[None, :, None] \
            * length * u
        inside = np.all((ends[..., 0] >= -8) & (ends[..., 0] <= 8)
                        & (ends[..., 1] >= -20), axis=1)
        c = c[inside]
        s = (np.arange(200) + 0.5) / 200 - 0.5
        fine = c[:, None, :] + s[None, :, None] * length * u
        values.append(grade_at(fine[..., 0], fine[..., 1]).mean(axis=1))
        centres.append(c)
        directions.append(np.broadcast_to(u, c.shape))
        hole_ids.append(np.full(len(c), h))
    return (np.concatenate(centres), np.concatenate(directions),
            np.concatenate(hole_ids), np.concatenate(values))


def offsets(directions, length=LENGTH, pieces=PIECES):
    t = ((np.arange(pieces) + 0.5) / pieces - 0.5) * length
    return t[None, :, None] * directions[:, None, :]


def model_for(data):
    ip = geoml.data.Grid2D(start=[-8, -20], end=[8, 0], n=[17, 21])
    root = gl.BasicInput(ip, tr.Concatenate(tr.Isotropic(20),
                                            tr.Isotropic(2)), center=True)
    base = gl.BasicGP(gl.SelectInput(root, [0, 1]), 1, fix_range=True)
    field = gl.BasicGP(gl.SelectInput(root, [2, 3]), size=2, fix_range=True)
    walk = gl.GPWalk(field, step=0.01, n_steps=10)
    reader = gl.BasicGP(walk, kernel=kr.Matern32(), isotropic=True)
    model = geoml.models.VGPNetwork(
        data, "grade", lk.Gaussian(geoml.warping.ZScore(1)),
        gl.Add(base, reader),
        options=geoml.models.GPOptions(jitter=1e-6, verbose=False))
    return model, walk


def container(centres, values=None, directions=None):
    data = geoml.data.PointData.from_array(centres)
    if values is not None:
        data.add_continuous_variable("grade", values)
    if directions is not None:
        data.set_support(offsets(directions))
    return data


def train(model, iterations):
    start = time.perf_counter()
    left = iterations
    while left > 0:
        model.train_full(min(left, 100))
        left -= 100
        print("  step %d, bound %.2f, %.0f s"
              % (len(model.training_log), model.training_log[-1],
                 time.perf_counter() - start), file=sys.stderr, flush=True)
    return time.perf_counter() - start


def transport(iterations):
    geoml.set_seed(0)
    centres, directions, _, values = composites()
    rng = np.random.default_rng(0)
    data = container(centres, values + ERROR * rng.normal(size=len(values)))
    model, walk = model_for(data)
    train(model, iterations)
    rows = []
    for length in (0.2, 1.0, 2.0, 4.0):
        c, d, _, _ = composites(length)
        o = offsets(d, length)
        n, m = o.shape[:2]
        supported = _Inputs(tf.constant(c), support=_Support(
            tf.constant(o),
            tf.fill([n, m], tf.constant(1.0 / m, tf.float64)),
            tf.zeros([n, m], tf.float64)))
        each = _Inputs(tf.constant(
            (c[:, None, :] + o).reshape(-1, 2)))
        with model._propagation(rows=n * m):
            model._refresh(model.options.jitter)
            carried = np.asarray(walk.propagate(supported)[0])
            walked = np.asarray(walk.propagate(each)[0])
            start = np.asarray(walk.walker.propagate(each)[0])
        # in metres: the walk's coordinates are the input's at range 2
        error = 2.0 * np.linalg.norm(carried - walked, axis=1)
        moved = 2.0 * np.linalg.norm(walked - start, axis=1)
        rows.append(dict(length=length, points=int(n * m),
                         error_median=round(float(np.median(error)), 5),
                         error_p95=round(float(np.quantile(error, 0.95)), 5),
                         error_max=round(float(np.max(error)), 5),
                         moved_median=round(float(np.median(moved)), 4),
                         moved_max=round(float(np.max(moved)), 4)))
        print(json.dumps(rows[-1]), flush=True)
    print(json.dumps(dict(mode="transport", iterations=iterations,
                          amp=round(float(np.asarray(
                              walk.parameters["amp"].get_value())), 3),
                          version=geoml.__version__)), flush=True)


def fold(hole, arm, iterations):
    geoml.set_seed(0)
    centres, directions, hole_ids, values = composites()
    rng = np.random.default_rng(0)
    measured = values + ERROR * rng.normal(size=len(values))
    train_rows, test_rows = hole_ids != hole, hole_ids == hole
    support = arm == "support"
    data = container(centres[train_rows], measured[train_rows],
                     directions[train_rows] if support else None)
    model, walk = model_for(data)
    seconds = train(model, iterations)
    target = container(centres[test_rows], None,
                       directions[test_rows] if support else None)
    model.predict(target, n_sim=200)
    truth_rows = values[test_rows]
    prediction = np.asarray(target.values("grade/prediction"))
    sims = np.asarray(target.variables["grade"].simulations)
    lo, hi = np.quantile(sims, [0.05, 0.95], axis=1)
    crps = np.mean(np.abs(sims - truth_rows[:, None]), axis=1) - 0.5 * np.mean(
        np.abs(sims[:, :, None] - sims[:, None, :]), axis=(1, 2))
    print(json.dumps(dict(
        mode="fold", hole=hole, arm=arm, iterations=iterations,
        train=int(train_rows.sum()), test=int(test_rows.sum()),
        rmse=round(float(np.sqrt(np.mean((prediction - truth_rows) ** 2))), 5),
        crps=round(float(np.mean(crps)), 5),
        coverage=round(float(np.mean((truth_rows >= lo)
                                     & (truth_rows <= hi))), 3),
        bound=round(float(model.training_log[-1]), 2),
        amp=round(float(np.asarray(walk.parameters["amp"].get_value())), 3),
        seconds=round(seconds, 1), version=geoml.__version__)), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "transport":
        transport(int(sys.argv[2]) if len(sys.argv) > 2 else 300)
    else:
        fold(int(sys.argv[2]), sys.argv[3],
             int(sys.argv[4]) if len(sys.argv) > 4 else 300)
