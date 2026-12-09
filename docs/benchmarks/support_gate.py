"""The gate of `docs/support.md`: training on supports of mixed sizes.

Synthetic data on a 100 x 100 square. The ground is a smooth field (a
Gaussian covariance of range 20) plus a nugget field of range 1, both
drawn as random Fourier features so that any point, and so any support,
can be read exactly. Samples come on four supports, a quarter each:
points, segments 4 long, segments 16 long and 8 x 8 blocks, each a
support's value being the average of the ground over it (64 points along
a segment, 32 x 32 in a block) with a measurement error on top.

Two variables, each scored on its own model:

* ``grade`` -- positive, ``exp(field + nugget)``, a multiplicative error
  of 0.1, a detection limit at the 15% quantile (``censoring`` -1);
  `Gaussian` through `BoxCox` and `ZScore`;
* ``parts`` -- four parts, the way back of a `PowerSimplex` at power 1
  (zeros where a part's latent falls below the threshold) applied point by
  point and averaged; `CensoredSimplex` through `PowerSimplex` and
  `ZScore`.

Arms: ``support`` reads every sample's support and, for the grade,
declares a nugget of range 1, as the parts arm does since stage 15;
``points`` puts each sample at its centroid with no nugget, the
model before supports. Scored on the 10 x 10 blocks of the square
(`Blocks2D`, 4 x 4 sub-blocks), against the ground's block averages:
rmse, the CRPS of the realizations, the coverage of their 90% interval;
for the grade also the predicted `dispersion` against the ground's
within-block variance, and the trained nugget against the planted one.

Pass criteria, fixed before the first run (`docs/support.md`):

G1. Grade: the support arm's block rmse and CRPS no worse than the points
    arm's; its 90% coverage within [0.80, 0.97].
G2. Parts: the support arm's block CRPS, mean over parts, no worse than
    the points arm's; every prediction finite.
G3. The trained nugget within a factor of two of the planted one, both in
    the model's latent units; on points alone it is held, with a warning.
G4. The support arm's mean `dispersion` within a factor of two of the
    ground's mean within-block variance.

Usage:  python docs/benchmarks/support_gate.py [iterations] [seed] [kind]

`kind` runs the grade or the parts alone; both by default.
"""
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import tensorflow as tf  # noqa: E402

import geoml  # noqa: E402
from geoml import likelihood as lk  # noqa: E402
from geoml import warping as wp  # noqa: E402

RANGE, NUGGET_RANGE = 20.0, 1.0
NUGGET = 0.3          # planted nugget variance, in log-grade units
ERROR = 0.1           # measurement error, log-grade standard deviation
D = 4
SCALE = np.array([[0.4, 0.3, 0.2, 0.1]])
LABELS = ["a", "b", "c", "d"]
KINDS = [("point", 0.0), ("segment", 4.0), ("segment", 16.0),
         ("block", 8.0)]


class Field:
    """A Gaussian-covariance field of unit variance, random Fourier
    features, read at any point."""

    def __init__(self, rng, length, size=1, features=2000):
        self.w = rng.normal(size=(features, 2)) / length
        self.b = rng.uniform(0, 2 * np.pi, features)
        self.a = rng.normal(size=(features, size)) * np.sqrt(2 / features)

    def __call__(self, x):
        return np.cos(x @ self.w.T + self.b) @ self.a


def supports(rng, n_each):
    """Every sample's centroid, its dense reading points (for the truth)
    and its support points (for the model): offsets, weights, extents."""
    centres, dense, offsets, weights, extents = [], [], [], [], []
    m = 16
    for kind, length in KINDS:
        for _ in range(n_each):
            c = rng.uniform(10, 90, 2)
            if kind == "point":
                d = np.zeros((1, 2))
                o, e = np.zeros((1, 2)), np.zeros(1)
            elif kind == "segment":
                u = rng.normal(size=2)
                u /= np.linalg.norm(u)
                t = np.linspace(-0.5, 0.5, 64)[:, None] * length
                d = t * u
                k = 8 if length < 10 else 16
                o = ((np.arange(k) + 0.5) / k - 0.5)[:, None] * length * u
                e = np.zeros(k)
            else:
                g = (np.arange(32) + 0.5) / 32 - 0.5
                d = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2) * length
                s = (np.arange(4) + 0.5) / 4 - 0.5
                o = np.stack(np.meshgrid(s, s), -1).reshape(-1, 2) * length
                e = np.full(16, (length / 4) ** 2 / 12)
            pad = m - len(o)
            centres.append(c)
            dense.append(c + d)
            offsets.append(np.vstack([o, np.zeros((pad, 2))]))
            weights.append(np.r_[np.full(len(o), 1 / len(o)), np.zeros(pad)])
            extents.append(np.r_[e, np.zeros(pad)])
    return (np.array(centres), dense, np.array(offsets), np.array(weights),
            np.array(extents))


def ground(seed):
    rng = np.random.default_rng(seed)
    smooth, nugget = Field(rng, RANGE), Field(rng, NUGGET_RANGE)
    smooth_parts = Field(rng, RANGE, D)
    nugget_parts = Field(rng, NUGGET_RANGE, D)
    simplex = wp.PowerSimplex(D, alpha=1.0)
    simplex.scale = tf.constant(SCALE, tf.float64)

    def grade(x):
        return np.exp(smooth(x)[:, 0] + np.sqrt(NUGGET) * nugget(x)[:, 0])

    def parts(x):
        latent = smooth_parts(x) + np.sqrt(NUGGET) * nugget_parts(x)
        c = np.asarray(simplex.backward(tf.constant(latent)))
        return np.where(c < 1e-12, 0.0, c)
    return grade, parts


def block_truth(blocks, fun):
    centres = np.asarray(blocks.coordinates)
    g = (np.arange(32) + 0.5) / 32 - 0.5
    d = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2) * 10.0
    means, variances = [], []
    for c in centres:
        v = fun(c + d)
        means.append(v.mean(axis=0))
        variances.append(v.var(axis=0))
    return np.array(means), np.array(variances)


def fit(name, kind, centres, values, support, censoring, iterations, seed):
    geoml.set_seed(100 + seed)
    point = geoml.data.PointData.from_array(centres, ["x", "y"])
    if kind == "grade":
        point.add_continuous_variable("v", values, censoring=censoring)
        size = 1
        chain = wp.ChainedWarping(wp.BoxCox(1), wp.ZScore(1))
        nugget = dict(nugget=0.1, nugget_range=NUGGET_RANGE) \
            if name == "support" else {}
        likelihood = lk.Gaussian(chain, **nugget)
    else:
        point.add_mass_fraction_variable("v", LABELS, values)
        size = D
        chain = wp.ChainedWarping(wp.PowerSimplex(D, alpha=1.0),
                                  wp.ZScore(D))
        nugget = dict(nugget=0.1, nugget_range=NUGGET_RANGE)             if name == "support" else {}
        likelihood = lk.CensoredSimplex(chain, **nugget)
    if name == "support":
        point.set_support(*support)
    gp = geoml.latent.BasicGP(geoml.latent.BasicInput(
        geoml.data.inducing.from_kmeans(point, 80, seed=0),
        transform=geoml.transform.Isotropic(20.0)), size=size)
    model = geoml.models.VGPNetwork(
        point, "v", likelihood, gp,
        options=geoml.models.GPOptions(verbose=False))
    started = time.perf_counter()
    model.train_full(max_iter=iterations)
    return model, time.perf_counter() - started


def scores(model, kind, truth):
    blocks = geoml.data.Blocks2D([5, 5], [10, 10], [10, 10],
                                 discretization=[4, 4])
    model.predict(blocks, n_sim=50)
    var = blocks.variables["v"]
    if kind == "grade":
        pred = np.asarray(var.prediction.values)[:, None]
        sims = np.asarray(var.simulations)[:, None, :]
        dispersion = float(np.mean(np.asarray(var.dispersion.values)))
    else:
        pred = np.stack([np.asarray(var.components[c].prediction.values)
                         for c in LABELS], 1)
        sims = np.stack([np.asarray(var.components[c].simulations)
                         for c in LABELS], 1)
        dispersion = np.nan
    finite = bool(np.all(np.isfinite(pred)) and np.all(np.isfinite(sims)))
    rmse = float(np.sqrt(np.mean((pred - truth) ** 2)))
    crps = float(np.mean([geoml.metrics.crps(truth[:, k], sims[:, k, :])
                          for k in range(truth.shape[1])]))
    low, high = np.quantile(sims, [0.05, 0.95], axis=2)
    cover = float(np.mean((truth >= low) & (truth <= high)))
    return rmse, crps, cover, dispersion, finite


def main():
    iterations = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    only = sys.argv[3] if len(sys.argv) > 3 else None
    rng = np.random.default_rng(1000 + seed)
    grade, parts = ground(seed)
    centres, dense, offsets, weights, extents = supports(rng, 100)
    support = (offsets, weights, extents)
    n = len(centres)

    g = np.array([grade(d).mean() for d in dense])
    g = g * np.exp(ERROR * rng.normal(size=n))
    limit = np.quantile(g, 0.15)
    censoring = np.where(g < limit, -1.0, 0.0)
    g = np.where(g < limit, limit, g)
    c = np.array([parts(d).mean(axis=0) for d in dense])

    blocks = geoml.data.Blocks2D([5, 5], [10, 10], [10, 10],
                                 discretization=[4, 4])
    truth_g, within_g = block_truth(blocks, lambda x: grade(x)[:, None])
    truth_c, _ = block_truth(blocks, parts)

    for kind, values, truth in (("grade", g, truth_g), ("parts", c, truth_c)):
        if only is not None and kind != only:
            continue
        print(kind, flush=True)
        for name in ("points", "support"):
            model, spent = fit(name, kind, centres, values, support,
                               censoring if kind == "grade" else None,
                               iterations, seed)
            rmse, crps, cover, dispersion, finite = scores(model, kind,
                                                           truth)
            line = (f"  {name:8s} rmse {rmse:.4f}  crps {crps:.4f}  "
                    f"90% {cover:.3f}  finite {finite}  {spent:.0f} s")
            if kind == "grade":
                line += (f"  dispersion {dispersion:.4f} (ground "
                         f"{float(np.mean(within_g)):.4f})")
            lik = model.likelihoods[0]
            if lik._nugget() is not None:
                nugget = np.ravel(lik._nugget())
                line += f"  nugget {np.round(nugget, 4)}"
                if kind == "grade":
                    # the planted nugget in the model's latent units: a log
                    # variance through the ZScore's scale, Box-Cox near 0
                    sd = float(np.ravel(lik.warping.warpings[1]
                                        .parameters["std"].get_value())[0])
                    exponent = float(np.ravel(
                        lik.warping.warpings[0].parameters["exponent"]
                        .get_value())[0])
                    line += (f" (planted {NUGGET / sd ** 2:.4f} at "
                             f"Box-Cox {exponent:.2f})")
                else:
                    # the planted nugget is on the parts' latent before
                    # the ZScore, one variance for every part
                    sd = np.ravel(lik.warping.warpings[1]
                                  .parameters["std"].get_value())
                    line += f" (planted {np.round(NUGGET / sd ** 2, 4)})"
            print(line, flush=True)

    if only == "parts":
        return
    # G3's second half: on points alone the nugget is held
    keep = weights[:, 1] == 0
    point = geoml.data.PointData.from_array(centres[keep], ["x", "y"])
    point.add_continuous_variable("v", g[keep])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = geoml.models.VGPNetwork(
            point, "v", lk.Gaussian(wp.ChainedWarping(wp.BoxCox(1),
                                                      wp.ZScore(1)),
                                    nugget=0.1, nugget_range=1.0),
            geoml.latent.BasicGP(geoml.latent.BasicInput(
                geoml.data.inducing.from_kmeans(point, 30, seed=0),
                transform=geoml.transform.Isotropic(20.0)), size=1),
            options=geoml.models.GPOptions(verbose=False))
    held = model.likelihoods[0].parameters["nugget"].fixed
    print(f"points alone: nugget held {held}, warned "
          f"{any('one size' in str(w.message) for w in caught)}")


if __name__ == "__main__":
    main()
