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

"""The realizations' short-lag structure against the model's own posterior
covariance: the gate for the shared prior draw's random features and its
update (`BasicGP._shared_prior_simulate`).

Ported from the "High density inducing points" research's
`geoml_shared_prior_increments.py` and `geoml_shared_prior_experts.py`. A
model is built by hand: data uniform on `[0, 4]^d` (seed 20261221), a range
of 1, `alpha_white` zero and `delta_i = 0.1 / n_i` (`n_i` the data nearest
inducing point `i`), so the posterior is known in closed form, `C = k(x, x')
- k (K + D)^-1 k'`. `predict_node` draws the realizations at a 16 x 16 patch
of spacing 1/16; their empirical covariance is compared with `C` on the
increments between neighbours (the variance of `f(x) - f(x')`, which the
rescale of the marginals cannot repair) and on the marginals. With 4000
realizations the empirical covariance has a relative error of about
`sqrt(2 / 4000)`, 2.2%, so differences below 3% carry no information.

Parts:
  single   one expert, the inducing points the first `m` of a farthest-first
           order of the data: in 2-D m = 64, 256, 1024 (spacing about a
           half, a quarter and an eighth of the range), in 3-D m = 512 and
           4096 (a half and a quarter)
  experts  every datum an inducing point, divided among 4 and 9 experts by
           `inducing.experts(overlap=0.1)`, a patch across a seam and one
           inside an expert, against the union of all the data's posterior

Usage: python shared_prior_increments.py PART [d=2] [n_sim=4000] [seeds=3]
                                         [kernels=Matern52,Matern32,...]
"""
import json
import sys
import time

import numpy as np
import tensorflow as tf
from scipy.spatial import cKDTree

import geoml
import geoml.kernels as kr

F64 = tf.float64
KERNELS = ("Matern52", "Matern32", "Exponential", "Gaussian",
           "RationalQuadratic")


def farthest_first(x, m):
    order = [int(np.argmin(((x - x.mean(0)) ** 2).sum(1)))]
    d = ((x - x[order[0]]) ** 2).sum(1)
    for _ in range(m - 1):
        order.append(int(np.argmax(d)))
        d = np.minimum(d, ((x - x[order[-1]]) ** 2).sum(1))
    return np.array(order)


def kmat(kern, a, b):
    return kern.kernelize(tf.sqrt(tf.maximum(tf.reduce_sum(
        (a[:, None, :] - b[None, :, :]) ** 2, -1), 0.0)))


def increments(c, pairs):
    return c[pairs[:, 0], pairs[:, 0]] + c[pairs[:, 1], pairs[:, 1]] \
        - 2 * c[pairs[:, 0], pairs[:, 1]]


def patch(centre, d):
    """A 16 x 16 patch of spacing 1/16 about `centre`, flat in the first two
    coordinates, and its pairs of neighbours."""
    g = (np.arange(16) + 0.5) / 16 - 0.5
    xx, yy = np.meshgrid(centre[0] + g, centre[1] + g, indexing="ij")
    flat = [xx.ravel(), yy.ravel()] + [np.full(256, c) for c in centre[2:d]]
    node = np.arange(256).reshape(16, 16)
    pairs = np.concatenate([
        np.stack([node[:-1].ravel(), node[1:].ravel()], 1),
        np.stack([node[:, :-1].ravel(), node[:, 1:].ravel()], 1)])
    return np.stack(flat, 1), pairs


def build(x, sets, deltas, kname):
    names = ["X", "Y", "Z"][:x.shape[1]]
    geoml.set_seed(1)
    data = geoml.data.PointData.from_array(x, names)
    data.add_continuous_variable("v", np.sin(x[:, 0]))
    ips = [geoml.data.PointData.from_array(s, names) for s in sets]
    root = geoml.latent.BasicInput(ips if len(ips) > 1 else ips[0],
                                   geoml.transform.Isotropic(1.0))
    gp = geoml.latent.BasicGP(root, size=1, kernel=getattr(kr, kname)())
    model = geoml.models.VGPNetwork(
        data, "v", geoml.likelihood.Gaussian(), gp,
        options=geoml.models.GPOptions(verbose=False, full_variance=True))
    rng = root.transform.parameters["range"]
    rng.set_limits(min_val=0.1)
    rng.set_value(1.0)
    for i, (s, delta) in enumerate(zip(sets, deltas)):
        gp.parameters["delta_%d" % i].set_value(delta[None, :].copy())
        gp.parameters["alpha_white_%d" % i].set_value(
            np.zeros([1, len(s), 1]))
    return model, gp, names


def measure(model, gp, names, kern, targets, pairs, z, delta, n_sim, seeds):
    """The increment and marginal errors per seed against the posterior on
    inducing points `z` with variances `delta`, and the seconds a call
    took (the first, which traces, left out)."""
    zt, tt = tf.constant(z, F64), tf.constant(targets, F64)
    kzz = kmat(kern, zt, zt) + 1e-6 * tf.eye(len(z), dtype=F64)
    ktz = kmat(kern, tt, zt)
    c_model = (kmat(kern, tt, tt) - ktz @ tf.linalg.solve(
        kzz + tf.linalg.diag(tf.constant(delta, F64)),
        tf.transpose(ktz))).numpy()
    inc_model = increments(c_model, pairs)
    var_model = np.diag(c_model)
    inc_err, var_err, seconds = [], [], []
    for seed in range(1, seeds + 1):
        model.options.seed = seed
        start = time.perf_counter()
        out = model.predict_node(
            gp, geoml.data.PointData.from_array(targets, names), n_sim=n_sim)
        seconds.append(time.perf_counter() - start)
        sims = np.asarray(out.get_simulations(), float).reshape(
            len(targets), -1)
        c_emp = np.cov(sims)
        inc_err.append(float(np.sqrt(np.mean(
            (increments(c_emp, pairs) / inc_model - 1) ** 2))))
        var_err.append(float(np.sqrt(np.mean(
            (np.diag(c_emp) / var_model - 1) ** 2))))
    return inc_err, var_err, seconds[1:] or seconds


def single(d, n_sim, seeds, kernels):
    n_data = 1024 if d == 2 else 4096
    sizes = (64, 256, 1024) if d == 2 else (512, 4096)
    x = np.random.default_rng(20261221).uniform(0.0, 4.0, (n_data, d))
    targets, pairs = patch([2.0] * d, d)
    order = farthest_first(x, max(sizes))
    for kname in kernels:
        for m in sizes:
            z = x[order[:m]]
            delta = 0.1 / np.maximum(np.bincount(
                cKDTree(z).query(x)[1], minlength=m), 1)
            model, gp, names = build(x, [z], [delta], kname)
            inc_err, var_err, seconds = measure(
                model, gp, names, getattr(kr, kname)(), targets, pairs, z,
                delta, n_sim, seeds)
            print(json.dumps(dict(
                part="single", d=d, kernel=kname, m=m,
                spacing=round(4.0 / m ** (1.0 / d), 3),
                increment_error=[round(e, 4) for e in inc_err],
                variance_error=[round(e, 4) for e in var_err],
                seconds=round(float(np.median(seconds)), 2))), flush=True)


def find_patches(x, sets, d):
    """A patch whose nearest points split about evenly between two
    experts, and one whose nearest points all belong to one expert, as far
    from every other expert's own points as can be found."""
    tree_all = cKDTree(x)
    idx = [tree_all.query(s)[1] for s in sets]
    count = np.zeros(len(x), int)
    for i in idx:
        count[i] += 1
    label = -np.ones(len(x), int)
    for j, i in enumerate(idx):
        label[i[count[i] == 1]] = j
    own = np.flatnonzero(label >= 0)
    tree = cKDTree(x[own])
    seam = interior = None
    grid = np.arange(0.5, 3.51, 0.25)
    for cx in grid:
        for cy in grid:
            centre = [cx, cy] + [2.0] * (d - 2)
            t, _ = patch(centre, d)
            labels = label[own[tree.query(t)[1]]]
            values, counts = np.unique(labels, return_counts=True)
            score = abs(1 - counts.max() / len(labels) - 0.5) \
                if len(values) == 2 else 9
            if seam is None or score < seam[0]:
                seam = (score, centre)
            if len(values) == 1:
                other = own[label[own] != values[0]]
                gap = cKDTree(x[other]).query(t)[0].min()
                if interior is None or gap > interior[0]:
                    interior = (gap, centre)
    return seam[1], interior[1]


def experts(d, n_sim, seeds, kernels):
    n_data = 1024 if d == 2 else 4096
    x = np.random.default_rng(20261221).uniform(0.0, 4.0, (n_data, d))
    tree_all = cKDTree(x)
    delta_all = 0.1 / np.maximum(np.bincount(tree_all.query(x)[1],
                                             minlength=len(x)), 1)
    for n_experts in (4, 9):
        sets = [np.asarray(s.coordinates) for s in
                geoml.data.inducing.experts(x, n_experts, overlap=0.1,
                                            seed=0)]
        index = [tree_all.query(s)[1] for s in sets]
        seam, interior = find_patches(x, sets, d)
        for kname in kernels:
            model, gp, names = build(x, sets, [delta_all[i] for i in index],
                                     kname)
            for place, centre in (("seam", seam), ("interior", interior)):
                targets, pairs = patch(centre, d)
                inc_err, var_err, seconds = measure(
                    model, gp, names, getattr(kr, kname)(), targets, pairs,
                    x, delta_all, n_sim, seeds)
                print(json.dumps(dict(
                    part="experts", d=d, kernel=kname, experts=n_experts,
                    place=place,
                    increment_error=[round(e, 4) for e in inc_err],
                    variance_error=[round(e, 4) for e in var_err],
                    seconds=round(float(np.median(seconds)), 2))),
                    flush=True)


if __name__ == "__main__":
    part = sys.argv[1]
    options = dict(a.split("=", 1) for a in sys.argv[2:])
    d = int(options.get("d", 2))
    n_sim = int(options.get("n_sim", 4000))
    seeds = int(options.get("seeds", 3))
    kernels = options.get("kernels", ",".join(KERNELS)).split(",")
    print("geoml from", geoml.__file__, flush=True)
    {"single": single, "experts": experts}[part](d, n_sim, seeds, kernels)
