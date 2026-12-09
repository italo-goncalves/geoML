"""Stage 9 of `docs/support.md`: why the nugget trains to half.

The gate's grade arm (`support_gate.py`) with one thing changed at a time,
each run scored on the trained nugget (against the planted one, in the
model's latent units), the trained noise, the bound (the mean of the last
hundred iterations) and the blocks' mean `dispersion` against the ground's
within-block variance.

Experiments (``python docs/benchmarks/support_nugget.py NAME [index]``):

shares    no training: the nugget's variance left on each kind of support,
          ``w' C w``, as the model reads it against the dense average of
          the planted field
profile   the nugget fixed at 0.05 to 0.6, everything else trained
points    the block's 16 balls (as built) against 64 points
iters     500, 2000 and 5000 iterations
seeds     seeds 0, 1 and 2
error     the measurement error at 0.05, 0.1 and 0.3
arms      the points arm (centroids, no nugget) at 500 and 2000 iterations
inducing  30 and 200 inducing points (80 in the gate)
linear    the ground on a linear scale, `ZScore` alone, no detection
          limit: the pair and the ratio exact
range     `nugget_range` declared at 0.5, 1 and 2 (planted 1)
planted   the planted nugget at 0.1 and 0.6 (0.3 in the gate)

`index` runs one setting of an experiment (from 0), so that each call
stays short; a third argument sets the iterations where the experiment
does not.
"""
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support_gate as gate  # noqa: E402

import geoml  # noqa: E402
from geoml import likelihood as lk  # noqa: E402
from geoml import warping as wp  # noqa: E402


def block_points(rng, n_each, m_block):
    """`gate.supports`, the blocks cut into `m_block` per axis: balls of
    the piece's variance, or points where `m_block` is 8."""
    centres, dense, offsets, weights, extents = gate.supports(rng, n_each)
    if m_block == 4:
        return centres, dense, offsets, weights, extents
    m = m_block ** 2
    s = (np.arange(m_block) + 0.5) / m_block - 0.5
    o = np.stack(np.meshgrid(s, s), -1).reshape(-1, 2) * 8.0
    new_o = np.zeros((len(centres), m, 2))
    new_w = np.zeros((len(centres), m))
    new_e = np.zeros((len(centres), m))
    k = offsets.shape[1]
    new_o[:, :k], new_w[:, :k], new_e[:, :k] = offsets, weights, extents
    block = slice(3 * n_each, 4 * n_each)
    new_o[block], new_w[block], new_e[block] = o, 1 / m, 0.0
    return centres, dense, new_o, new_w, new_e


def linear_ground(seed):
    """The gate's ground on a linear scale: the log-grade itself."""
    rng = np.random.default_rng(seed)
    smooth, nugget = gate.Field(rng, gate.RANGE),         gate.Field(rng, gate.NUGGET_RANGE)
    return lambda x: smooth(x)[:, 0] + np.sqrt(gate.NUGGET) * nugget(x)[:, 0]


def data(seed, m_block=4, linear=False):
    rng = np.random.default_rng(1000 + seed)
    grade = linear_ground(seed) if linear else gate.ground(seed)[0]
    centres, dense, offsets, weights, extents = block_points(rng, 100,
                                                             m_block)
    n = len(centres)
    g = np.array([grade(d).mean() for d in dense])
    if linear:
        g = g + gate.ERROR * rng.normal(size=n)
        censoring = np.zeros(n)
    else:
        g = g * np.exp(gate.ERROR * rng.normal(size=n))
        limit = np.quantile(g, 0.15)
        censoring = np.where(g < limit, -1.0, 0.0)
        g = np.where(g < limit, limit, g)
    blocks = geoml.data.Blocks2D([5, 5], [10, 10], [10, 10],
                                 discretization=[4, 4])
    truth, within = gate.block_truth(blocks, lambda x: grade(x)[:, None])
    return (centres, (offsets, weights, extents), g, censoring, truth,
            within[:, 0])


def run(label, seed=0, iterations=500, m_block=4, nugget_range=None,
        fixed=None, arm="support", inducing=80, linear=False,
        fixed_noise=None, start=0.1, start_noise=None):
    started = time.perf_counter()
    centres, support, g, censoring, truth, within = data(seed, m_block,
                                                         linear)
    geoml.set_seed(100 + seed)
    point = geoml.data.PointData.from_array(centres, ["x", "y"])
    point.add_continuous_variable("v", g, censoring=censoring)
    nugget = {} if arm == "points" else dict(
        nugget=start if fixed is None else fixed,
        nugget_range=nugget_range or gate.NUGGET_RANGE)
    chain = wp.ZScore(1) if linear else \
        wp.ChainedWarping(wp.BoxCox(1), wp.ZScore(1))
    likelihood = lk.Gaussian(chain, **nugget)
    if start_noise is not None:
        likelihood.parameters["noise"].set_value(
            np.full(likelihood.parameters["noise"].get_value().shape,
                    start_noise))
    if arm == "support":
        point.set_support(*support)
    gp = geoml.latent.BasicGP(geoml.latent.BasicInput(
        geoml.data.inducing.from_kmeans(point, inducing, seed=0),
        transform=geoml.transform.Isotropic(20.0)), size=1)
    model = geoml.models.VGPNetwork(
        point, "v", likelihood, gp,
        options=geoml.models.GPOptions(verbose=False))
    if fixed is not None:
        likelihood.parameters["nugget"].fix()
    if fixed_noise is not None:
        likelihood.parameters["noise"].set_value(
            np.full(likelihood.parameters["noise"].get_value().shape,
                    fixed_noise))
        likelihood.parameters["noise"].fix()
    model.train_full(max_iter=iterations)
    bound = float(np.mean(model.training_log[-100:]))
    rmse, crps, cover, dispersion, _ = gate.scores(model, "grade", truth)
    # gate.scores predicted into a fresh set; read its dispersion per block
    blocks = geoml.data.Blocks2D([5, 5], [10, 10], [10, 10],
                                 discretization=[4, 4])
    model.predict(blocks, n_sim=50)
    per_block = np.asarray(blocks.variables["v"].dispersion.values)
    ratio = float(np.median(per_block / within))
    within = float(np.mean(within))
    if linear:
        sd = float(np.ravel(chain.parameters["std"].get_value())[0])
        exponent = float("nan")
    else:
        warping = likelihood.warping.warpings
        sd = float(np.ravel(warping[1].parameters["std"].get_value())[0])
        exponent = float(np.ravel(
            warping[0].parameters["exponent"].get_value())[0])
    nugget = float(np.ravel(likelihood._nugget())[0])         if likelihood._nugget() is not None else float("nan")
    noise = float(np.ravel(likelihood.parameters["noise"].get_value())[0])
    trained_range = float(np.ravel(
        gp.parent.transform.parameters["range"].get_value())[0])
    print(f"{label:22s} nugget {nugget:.4f} (planted "
          f"{gate.NUGGET / sd ** 2:.4f})  noise {noise:.4f}  bound "
          f"{bound:9.2f}  dispersion {dispersion:.4f} (ground {within:.4f}, "
          f"median ratio {ratio:.3f})"
          f"  rmse {rmse:.4f}  crps {crps:.4f}  90% {cover:.3f}  "
          f"Box-Cox {exponent:.3f}  range {trained_range:.1f}  {time.perf_counter() - started:.0f} s",
          flush=True)


def shares():
    """The nugget's variance on each support as the model reads it, against
    the planted field's dense average, in units of the nugget."""
    rng = np.random.default_rng(0)
    _, nugget_field = (lambda r: (gate.Field(r, gate.RANGE),
                                  gate.Field(r, gate.NUGGET_RANGE)))(rng)
    for m_block in (4, 8):
        centres, dense, offsets, weights, extents = block_points(
            np.random.default_rng(1000), 100, m_block)
        r2 = gate.NUGGET_RANGE ** 2
        scale = r2 + extents[:, :, None] + extents[:, None, :]
        dist = np.sum((offsets[:, :, None] - offsets[:, None]) ** 2, -1)
        cov = (r2 / scale) * np.exp(-dist / (2 * scale))
        model = np.einsum("np,npq,nq->n", weights, cov, weights)
        exact = []
        for d in dense:
            rel = d - d.mean(0)
            dd = np.sum((rel[:, None] - rel[None]) ** 2, -1)
            exact.append(np.mean(np.exp(-dd / (2 * r2))))
        exact = np.array(exact)
        for k, (kind, length) in enumerate(gate.KINDS):
            rows = slice(100 * k, 100 * (k + 1))
            print(f"blocks cut {m_block}x{m_block}  {kind:8s} {length:4.0f}"
                  f"  model {model[rows].mean():.4f}  exact "
                  f"{exact[rows].mean():.4f}")
    del nugget_field


EXPERIMENTS = {
    "profile": [dict(label=f"nugget fixed {v}", fixed=v)
                for v in (0.05, 0.1, 0.2, 0.3, 0.44, 0.6, 0.8, 1.0)],
    "points": [dict(label="block 16 balls", m_block=4),
               dict(label="block 64 points", m_block=8)],
    "iters": [dict(label=f"{i} iterations", iterations=i)
              for i in (500, 2000, 5000)],
    "seeds": [dict(label=f"seed {s}", seed=s) for s in (0, 1, 2)],
    "arms": [dict(label=f"points arm {i}", arm="points", iterations=i)
             for i in (500, 2000)],
    "inducing": [dict(label=f"{m} inducing points", inducing=m)
                 for m in (30, 200)],
    "linear": [dict(label="linear scale", linear=True),
               dict(label="linear, both at the truth", linear=True,
                    fixed=0.645, fixed_noise=0.0215),
               dict(label="linear, nugget from 1.0", linear=True,
                    start=1.0),
               dict(label="log, nugget from 1.0", start=1.0)],
    "start": [dict(label="noise from 0.01", start_noise=0.01),
              dict(label="nugget from 0.5", start=0.5),
              dict(label="noise from 0.01, seed 1", start_noise=0.01,
                   seed=1),
              dict(label="nugget from 1.0, seed 1", start=1.0, seed=1),
              dict(label="noise from 0.01, seed 2", start_noise=0.01,
                   seed=2),
              dict(label="nugget from 1.0, seed 2", start=1.0, seed=2)],
    "range": [dict(label=f"nugget_range {r}", nugget_range=r)
              for r in (0.5, 1.0, 2.0)],
}
CONSTANTS = {
    "error": ("ERROR", (0.05, 0.1, 0.3)),
    "planted": ("NUGGET", (0.1, 0.6)),
}


def main():
    name = sys.argv[1]
    index = int(sys.argv[2]) if len(sys.argv) > 2 else None
    warnings.simplefilter("ignore")
    if name == "shares":
        shares()
        return
    if name in CONSTANTS:
        constant, values = CONSTANTS[name]
        settings = []
        for v in values:
            settings.append((constant, v, dict(label=f"{constant} {v}")))
    else:
        settings = [(None, None, s) for s in EXPERIMENTS[name]]
    if index is not None:
        settings = [settings[index]]
    if len(sys.argv) > 3:
        for _, _, setting in settings:
            setting.setdefault("iterations", int(sys.argv[3]))
    for constant, value, setting in settings:
        if constant is not None:
            setattr(gate, constant, value)
        run(**setting)


if __name__ == "__main__":
    main()
