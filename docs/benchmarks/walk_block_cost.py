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

"""What a block prediction costs under a `GPWalk`, and where it goes.

The network is `test_block_prediction.py`'s `_walk_model` (Run 8's shape:
a reader on a walk whose field moves the points, eight inducing points),
or `coordinates` for the reader on the plain coordinates. A 100 x 100 set
of 10 m blocks of 2 x 2 sub-blocks is predicted at 25 realizations, the
second call timed.

Modes:
  blocks   today's block prediction
  old      the same with `_support_point_draws` returning None: a support
           drawn as 0.11.0-0.12.1 drew it, its unexplained part per row
  points   the 40 000 sub-blocks predicted as plain points
  eager    `blocks` run eagerly with a synchronized timer around each stage
           (inclusive times; eager costs more in total, so read the split,
           not the sum)
  check    `blocks` twice in one process, written to `out=` as .npy for a
           bit-for-bit comparison across versions of the code

Usage: python walk_block_cost.py MODE [network=walk|coordinates] [n=100]
                                 [n_sim=25] [out=PATH]
Prints one JSON line.
"""
import inspect
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", ".."))
import geoml  # noqa: E402
import geoml.latent.network as net  # noqa: E402
import tensorflow as tf  # noqa: E402

mode = sys.argv[1]
opt = dict(network="walk", n="100", n_sim="25", out="")
opt.update(dict(a.split("=", 1) for a in sys.argv[2:]))
n, n_sim = int(opt["n"]), int(opt["n_sim"])


def walk_model(seed=3, n_data=60):
    geoml.set_seed(seed)
    rng = np.random.default_rng(seed)
    data = geoml.data.PointData.from_array(rng.uniform(0, 100, (n_data, 2)))
    data.add_continuous_variable("v", np.sin(data.coordinates[:, 0] / 20)
                                 + 0.1 * rng.normal(size=n_data))
    ip = geoml.data.inducing.from_kmeans(data, 8, seed=0)
    root = geoml.latent.BasicInput(
        ip, transform=geoml.transform.Isotropic(40.0))
    inner = geoml.latent.BasicGP(root, size=2)
    walk = geoml.latent.GPWalk(inner) if opt["network"] == "walk" else root
    leaf = geoml.latent.BasicGP(walk, size=1, isotropic=True)
    model = geoml.models.VGPNetwork(
        data, "v", geoml.likelihood.Gaussian(geoml.warping.ZScore(1)), leaf,
        options=geoml.models.GPOptions(verbose=False))
    inner.parameters["alpha_white_0"].set_value(
        rng.normal(size=[2, root.n_ip[0], 1]))
    if opt["network"] == "walk":
        walk.parameters["amp"].set_value(3.0)
    return model


def blocks():
    return geoml.data.Blocks2D(start=[5, 5], n=[n, n], step=[10, 10],
                               discretization=[2, 2])


timers = {}


def timed(owner, name):
    """Wrap `owner.name` with a timer that waits for its tensors."""
    original = getattr(owner, name)

    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        out = original(*args, **kwargs)
        for t in tf.nest.flatten(out):
            if tf.is_tensor(t):
                t.numpy()
        timers[name] = timers.get(name, 0.0) + time.perf_counter() - start
        return out
    if isinstance(inspect.getattr_static(owner, name), staticmethod):
        wrapper = staticmethod(wrapper)
    setattr(owner, name, wrapper)


model = walk_model()
model.options.prediction_batch_size = 10 ** 9

if mode == "old":
    net._GPNode._support_point_draws = lambda self, n_sim, seed: None
if mode == "eager":
    tf.config.run_functions_eagerly(True)
    for owner, name in [(net.BasicGP, "_supported"),
                        (net._GPNode, "_stamp_points"),
                        (net._GPNode, "_support_point_draws"),
                        (net._GPNode, "_support_simulate"),
                        (net.BasicGP, "_pathwise_simulate"),
                        (net.BasicGP, "_shared_prior_simulate"),
                        (net.GPWalk, "_joint_simulate"),
                        (net.GPWalk, "propagate"),
                        (net.BasicGP, "_feature_basis"),
                        (net.BasicGP, "_whitened_prior")]:
        timed(owner, name)


def target():
    if mode == "points":
        b = blocks()
        return geoml.data.PointData.from_array(
            b.get_batched_coordinates(np.arange(b.n_data))[0])
    return blocks()


runs, sims = [], []
for _ in range(2):
    timers.clear()
    t = target()
    start = time.perf_counter()
    model.predict(t, n_sim=n_sim)
    runs.append(time.perf_counter() - start)
    sims.append(np.asarray(t.variables["v"].simulations, float))

result = dict(mode=mode, network=opt["network"], blocks=n * n, n_sim=n_sim,
              device="GPU" if tf.config.list_physical_devices("GPU")
              else "CPU",
              first_s=round(runs[0], 2), warm_s=round(runs[1], 2),
              repeatable=bool(np.array_equal(sims[0], sims[1])))
if mode == "eager":
    result["stages_s"] = {k: round(v, 2) for k, v in sorted(
        timers.items(), key=lambda kv: -kv[1])}
if opt["out"]:
    np.save(opt["out"], sims[1])
print(json.dumps(result))
