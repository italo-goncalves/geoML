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
"""Large data against the experts (step V4d of docs/subset-conditioning.md).

Does conditioning on the nearest data replace the blended experts of
`VGPNetwork`, with the kernel learned end to end from the same start? The
claims and their thresholds are in `nearest_vs_experts_large_claims.txt`,
written before any run.

Problems (a problem is data, a truth and a layout)::

    w5k-random  w5k-cluster  w20k-random  w20k-cluster   Walker Lake
    dh50k  dh200k                                         synthetic holes
    cat5k                                                 three classes

Arms (a model and its settings)::

    near32 near64      NearestGP
    expA expB          VGPNetwork, lattice or k-means experts (two budgets)
    exact              GP, N = 5000 only
    net site           cat5k: VGPNetwork indicator, SiteVGP at its kernel

Run from the repository root, on the CPU, one run at a time (each run is its
own process, because TensorFlow keeps the graphs of a trained model
resident)::

    python docs/benchmarks/nearest_vs_experts_large.py run w5k-random near64
    python docs/benchmarks/nearest_vs_experts_large.py queue [--smoke]
    python docs/benchmarks/nearest_vs_experts_large.py summary
    python docs/benchmarks/nearest_vs_experts_large.py figures

`--out DIR` is where the per-run arrays go (default: a folder beside this
file named `nearest_vs_experts_large_runs`, git-ignored); `--smoke` shrinks
everything to a minute or two. The results of every run are appended to
`nearest_vs_experts_large.jsonl` beside this file; `summary` reads those and
the arrays and prints the tables the design record quotes; `summary` and
`figures` need the arrays, so the arms must have been run (the record's
arrays were not kept), and `queue` does not include the long forms of the
54k experts (`expAlong`, `expBlong`) nor its `expB`, which were run by
hand with `run`. Every figure is
one run unless the record says it was repeated.

Seeds: one seed per problem (`SEED`), every random draw of the script from a
named numpy Philox generator, models from `geoml.set_seed(SEED)`.
"""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import threading
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(HERE, "nearest_vs_experts_large.jsonl")


def results_path(smoke, out):
    """The results file: a smoke run writes beside its arrays, not to the
    repository's record."""
    return os.path.join(out, "smoke.jsonl") if smoke else RESULTS

DEFAULT_OUT = os.path.join(HERE, "nearest_vs_experts_large_runs")
FIGURES = os.path.join(HERE, "figures")
PROGRESS_TOOLS = os.environ.get(
    "PROGRESS_TOOLS", r"C:\Repos\RockAnalytica\agent_instructions\tools")

SEED = 20261215
WALKER_SHAPE = (260, 300)       # cells, x fastest
Z90 = 1.6448536269514722        # normal quantile of 0.95
N_QUANTILES = 20                # of the predictive law, for the CRPS
N_SIM = 20
# the learning rate of every arm that trains by Adam; the same for all
LEARNING_RATE = 0.05


def generator(*key):
    """A numpy Philox generator, named: every draw of the script comes from
    one, keyed by the seed and what it is for."""
    return np.random.Generator(np.random.Philox(
        key=[SEED, int(sum(k * 1000003 ** i for i, k in enumerate(key)))]))


# ------------------------------------------------------------------------- #
# the problems
# ------------------------------------------------------------------------- #
def problems(smoke):
    """name -> settings. `smoke` shrinks sizes, not the structure."""
    if smoke:
        return {
            "w5k-random": dict(kind="walker", n=800, layout="random"),
            "w5k-cluster": dict(kind="walker", n=800, layout="cluster"),
            "w20k-random": dict(kind="walker", n=1600, layout="random"),
            "w20k-cluster": dict(kind="walker", n=1600, layout="cluster"),
            "dh50k": dict(kind="holes", shape=(40, 30, 24), stratum=(5, 5),
                          step=(10.0, 10.0, 2.5), sample=2),
            "dh200k": dict(kind="holes", shape=(40, 30, 24), stratum=(2, 3),
                           step=(10.0, 10.0, 2.5), sample=2),
            "cat5k": dict(kind="cat", n=800, layout="random"),
        }
    return {
        "w5k-random": dict(kind="walker", n=5000, layout="random"),
        "w5k-cluster": dict(kind="walker", n=5000, layout="cluster"),
        "w20k-random": dict(kind="walker", n=20000, layout="random"),
        "w20k-cluster": dict(kind="walker", n=20000, layout="cluster"),
        "dh50k": dict(kind="holes", shape=(200, 150, 60), stratum=(5, 5),
                      step=(10.0, 10.0, 2.5), sample=2),
        "dh200k": dict(kind="holes", shape=(200, 150, 60), stratum=(2, 3),
                       step=(10.0, 10.0, 2.5), sample=2),
        "cat5k": dict(kind="cat", n=5000, layout="random"),
    }


def sample_cells(v, n, layout, shape=WALKER_SHAPE):
    """`n` distinct cells of the exhaustive Walker grid: uniformly at random,
    or in clusters whose centres are drawn preferentially where the smoothed
    field is high (as the classical sample sits in the high ground), about
    forty cells to a cluster within a few cells of its centre."""
    nx, ny = shape
    rs = generator(1, n, 0 if layout == "random" else 1)
    if layout == "random":
        return np.sort(rs.choice(nx * ny, n, replace=False))
    from scipy import ndimage
    smooth = ndimage.uniform_filter(v.reshape(ny, nx), size=15,
                                    mode="nearest").ravel()
    weight = (smooth + smooth.mean()) ** 2
    weight /= weight.sum()
    taken = np.zeros(nx * ny, bool)
    while taken.sum() < n:
        centres = rs.choice(nx * ny, max(n // 40, 1), p=weight)
        cx, cy = centres % nx, centres // nx
        k = rs.integers(20, 61, size=len(centres))
        ox = np.concatenate([rs.normal(0, 5, m) for m in k])
        oy = np.concatenate([rs.normal(0, 5, m) for m in k])
        x = np.clip(np.round(np.repeat(cx, k) + ox), 0, nx - 1).astype(int)
        y = np.clip(np.round(np.repeat(cy, k) + oy), 0, ny - 1).astype(int)
        taken[y * nx + x] = True
    on = np.flatnonzero(taken)
    return np.sort(rs.choice(on, n, replace=False))


def walker_problem(geoml, cfg):
    """data (PointData of the sampled cells), the prediction grid and the
    truth: {values, held (bool, the cells with no datum), shape}."""
    _, grid = geoml.datasets.walker()
    v = grid.variables["V"].measurements.values.to_numpy().astype(float)
    nx, ny = WALKER_SHAPE
    cells = sample_cells(v, cfg["n"], cfg["layout"])
    frame = pd.DataFrame({"X": cells % nx + 1.0, "Y": cells // nx + 1.0,
                          "V": v[cells]})
    data = geoml.data.PointData(frame, ["X", "Y"])
    data.add_continuous_variable("V", frame["V"].values)
    held = np.ones(nx * ny, bool)
    held[cells] = False
    target = lambda: geoml.data.Grid2D(start=[1, 1], n=[nx, ny], step=[1, 1])
    return data, target, dict(values=v, held=held, shape=(nx, ny), n=len(cells))


def categorical_problem(geoml, cfg):
    """Walker Lake `V` cut into three classes at the 0.4 and 0.75 quantiles
    of the exhaustive field; N cells sampled at random."""
    _, grid = geoml.datasets.walker()
    v = grid.variables["V"].measurements.values.to_numpy().astype(float)
    nx, ny = WALKER_SHAPE
    q = np.quantile(v, [0.4, 0.75])
    classes = (v > q[0]).astype(int) + (v > q[1]).astype(int)
    cells = sample_cells(v, cfg["n"], cfg["layout"])
    names = ["low", "mid", "high"]
    frame = pd.DataFrame({"X": cells % nx + 1.0, "Y": cells // nx + 1.0})
    data = geoml.data.PointData(frame, ["X", "Y"])
    data.add_categorical_variable(
        "C", labels=names,
        measurements=np.array(names, dtype=object)[classes[cells]])
    held = np.ones(nx * ny, bool)
    held[cells] = False
    target = lambda: geoml.data.Grid2D(start=[1, 1], n=[nx, ny], step=[1, 1])
    return data, target, dict(classes=classes, held=held, shape=(nx, ny),
                              n=len(cells), names=names, cuts=q)


# the truth of the holes: a Matern-3/2 field of geoML's parametrization
# (kernel (1 + 5 d) exp(-5 d), d the distance in ranges), three ranges along
# axes turned by an azimuth about the vertical, simulated by circulant
# embedding of the covariance on the fine grid (Dietrich and Newsam 1993), so
# by the exact spectrum and by no method either model uses.
HOLE_RANGES = (300.0, 120.0, 30.0)     # major, minor (horizontal), vertical
HOLE_AZIMUTH = 30.0                    # degrees clockwise from north
HOLE_NOISE = 0.1225                    # variance of the measurement error
HOLE_MEAN, HOLE_SCALE = 5.0, 2.0       # the data are mean + scale * (f + e)


def simulate_field(shape, step, rs):
    """f on a regular grid, `[nx, ny, nz]`, unit variance, by circulant
    embedding; returns (f, share of the spectrum clipped at zero)."""
    from scipy import fft
    nx, ny, nz = shape
    e = [2 * n for n in shape]
    az = np.deg2rad(HOLE_AZIMUTH)
    u = (np.sin(az), np.cos(az))                # major axis, east and north
    w = (np.cos(az), -np.sin(az))               # minor axis
    ix = np.arange(e[0])
    iy = np.arange(e[1])
    lx = np.where(ix <= e[0] // 2, ix, ix - e[0]) * step[0]
    ly = np.where(iy <= e[1] // 2, iy, iy - e[1]) * step[1]
    lz = np.where(np.arange(e[2]) <= e[2] // 2, np.arange(e[2]),
                  np.arange(e[2]) - e[2]) * step[2]
    gx, gy = np.meshgrid(lx, ly, indexing="ij")
    a = (gx * u[0] + gy * u[1]) / HOLE_RANGES[0]
    b = (gx * w[0] + gy * w[1]) / HOLE_RANGES[1]
    d = np.sqrt(a[:, :, None] ** 2 + b[:, :, None] ** 2
                + (lz[None, None, :] / HOLE_RANGES[2]) ** 2)
    c = (1 + 5 * d) * np.exp(-5 * d)
    lam = fft.fftn(c, workers=-1).real
    clipped = float(-lam[lam < 0].sum() / lam[lam > 0].sum())
    lam = np.maximum(lam, 0.0)
    xi = rs.standard_normal(c.shape)
    f = fft.ifftn(np.sqrt(lam) * fft.fftn(xi, workers=-1), workers=-1).real
    return f[:nx, :ny, :nz], clipped


def hole_grid_spec(cfg):
    """start, n, step of the block model: every `sample`-th fine cell."""
    s = cfg["sample"]
    n = [len(range(0, m, s)) for m in cfg["shape"]]
    return ([0.5 * st for st in cfg["step"]], n,
            [s * st for st in cfg["step"]])


def holes_problem(geoml, cfg):
    """Samples along vertical holes of a fine grid, the truth on a block
    model of every second fine cell along each axis."""
    nx, ny, nz = cfg["shape"]
    step = cfg["step"]
    rs = generator(2, nx, nz)
    f, clipped = simulate_field(cfg["shape"], step, rs)
    noise = rs.standard_normal(f.shape)
    value = HOLE_MEAN + HOLE_SCALE * (f + np.sqrt(HOLE_NOISE) * noise)
    # one hole to each stratum of the collar plan, at a random column of it
    sx, sy = cfg["stratum"]
    cols = []
    for i in range(0, nx - sx + 1, sx):
        for j in range(0, ny - sy + 1, sy):
            cols.append((i + rs.integers(sx), j + rs.integers(sy)))
    depth = np.round(nz * rs.uniform(0.5, 1.0, len(cols))).astype(int)
    rows = []
    mask = np.zeros(f.shape, bool)
    for (i, j), m in zip(cols, depth):
        mask[i, j, :m] = True
    ii, jj, kk = np.nonzero(mask)
    frame = pd.DataFrame({"X": (ii + 0.5) * step[0], "Y": (jj + 0.5) * step[1],
                          "Z": (kk + 0.5) * step[2]})
    data = geoml.data.PointData(frame, ["X", "Y", "Z"])
    data.add_continuous_variable("V", value[ii, jj, kk])
    start, n, block_step = hole_grid_spec(cfg)
    target = lambda: geoml.data.Grid3D(start=start, n=n, step=block_step)
    s = cfg["sample"]
    sub = (slice(0, None, s),) * 3
    truth_field = f[sub]
    held = ~mask[sub]
    # Grid3D numbers its cells with the first axis fastest
    return data, target, dict(
        values=HOLE_MEAN + HOLE_SCALE * truth_field.ravel(order="F"),
        held=held.ravel(order="F"), shape=tuple(n), n=len(frame),
        n_holes=len(cols), clipped=clipped, noise_free=True)


# ------------------------------------------------------------------------- #
# processes, time and memory
# ------------------------------------------------------------------------- #
def working_set():
    """(current, peak) working set of this process in bytes."""
    if sys.platform == "win32":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD),
                        ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),
                                   ctypes.byref(c), c.cb)
        return c.WorkingSetSize, c.PeakWorkingSetSize
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return peak, peak


def megabytes(b):
    return b / 2 ** 20


class Timed:
    """Wall seconds of a block."""

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0


# ------------------------------------------------------------------------- #
# the models
# ------------------------------------------------------------------------- #
ARMS = {
    "near32": dict(kind="nearest", n_near=32),
    "near64": dict(kind="nearest", n_near=64),
    "expA": dict(kind="experts", budget="A"),
    "expB": dict(kind="experts", budget="B"),
    # the same experts trained for longer, where the first run had not settled
    "expAlong": dict(kind="experts", budget="A", long=True),
    "expBlong": dict(kind="experts", budget="B", long=True),
    "exact": dict(kind="exact"),
    "net": dict(kind="experts", budget="A"),
    "site": dict(kind="site"),
}


def plan(problem, arm, smoke):
    """Training plan of an arm on a problem: trainer, iterations (epochs for
    svi, function evaluations for lbfgs), chunk size, batch, time cap."""
    cfg = problems(smoke)[problem]
    kind = ARMS[arm]["kind"]
    big = cfg.get("n", 0) > 5000 or cfg["kind"] == "holes"
    if smoke:
        trainer = {"nearest": "nearest", "experts": "svi" if big else "full",
                   "exact": "lbfgs", "site": "sites"}[kind]
        return dict(trainer=trainer, iterations=0 if kind == "site" else 4,
                    chunk=2, batch=None, max_seconds=600)
    if kind == "experts":
        kind += ARMS[arm]["budget"] + ("long" if ARMS[arm].get("long") else "")
    return dict(PLANS[(cfg["kind"], "big" if big else "small", kind)])


# Chosen from the training curves of pilot runs on w5k-random (the Walker
# arms, lr 0.05 for all Adam arms: nearest settled within about 150 steps, the
# experts' bound within 10 nats of its end at 600 and flat to 3 nats at 1000)
# and from the seconds a step costs; see the design record. Iterations are
# Adam steps for `full` and `nearest`, epochs for `svi`, function evaluations
# for `lbfgs`.
PLANS = {
    ("walker", "small", "nearest"): dict(
        trainer="nearest", iterations=250, chunk=50, batch=None,
        max_seconds=1800),
    ("walker", "big", "nearest"): dict(
        trainer="nearest", iterations=500, chunk=100, batch=4000,
        max_seconds=1800),
    ("walker", "small", "exact"): dict(
        trainer="lbfgs", iterations=25, chunk=1, batch=None,
        max_seconds=1500),
    ("walker", "small", "expertsA"): dict(
        trainer="full", iterations=800, chunk=100, batch=None,
        max_seconds=1500),
    ("walker", "small", "expertsB"): dict(
        trainer="full", iterations=400, chunk=50, batch=None,
        max_seconds=2400),
    ("walker", "big", "expertsA"): dict(
        trainer="svi", iterations=60, chunk=10, batch=None,
        max_seconds=1800),
    ("walker", "big", "expertsB"): dict(
        trainer="svi", iterations=20, chunk=5, batch=None,
        max_seconds=2400),
    ("holes", "big", "nearest"): dict(
        trainer="nearest", iterations=500, chunk=100, batch=4000,
        max_seconds=2400),
    ("holes", "big", "expertsA"): dict(
        trainer="svi", iterations=20, chunk=5, batch=None,
        max_seconds=1500),
    ("holes", "big", "expertsB"): dict(
        trainer="svi", iterations=10, chunk=2, batch=None,
        max_seconds=1800),
    ("holes", "big", "expertsAlong"): dict(
        trainer="svi", iterations=100, chunk=10, batch=None,
        max_seconds=3000),
    ("holes", "big", "expertsBlong"): dict(
        trainer="svi", iterations=40, chunk=5, batch=None,
        max_seconds=3000),
    ("cat", "small", "expertsA"): dict(
        trainer="full", iterations=300, chunk=50, batch=None,
        max_seconds=3000),
    ("cat", "small", "site"): dict(
        trainer="sites", iterations=0, chunk=1, batch=None,
        max_seconds=1800),
}


def hole_transform(geoml):
    """The start of the holes' transform, the same for every arm: ranges
    that are wrong by a factor of two or three, no turn."""
    return geoml.transform.Anisotropy3D(
        maxrange=150.0, midrange_fct=0.8, minrange_fct=0.5, azimuth=0.0)


def build_model(geoml, problem, cfg, arm, data, target, smoke):
    """Build `arm` on `data`. Returns (model, info) where info names the
    pieces the script reads parameters from."""
    import geoml.kernels as kr
    import geoml.models as md
    import geoml.transform as tr
    import geoml.warping as wp
    import geoml.latent as latent
    import geoml.data.inducing as ind
    a = ARMS[arm]
    geoml.set_seed(SEED)
    options = md.GPOptions(verbose=False)
    holes = cfg["kind"] == "holes"
    kernel = kr.Matern32 if holes else kr.Exponential
    if holes:
        warping = wp.ZScore(1)
        transform = hole_transform(geoml)
    else:
        warping = wp.ChainedWarping(wp.BoxCox(1, shift=1.0), wp.ZScore(1))
        transform = tr.Isotropic(50)
    variable = "C" if cfg["kind"] == "cat" else "V"

    if a["kind"] in ("nearest", "exact"):
        covariance = kr.Covariance(kernel(), transform)
        if a["kind"] == "nearest":
            n_near = 8 if smoke else a["n_near"]
            model = md.NearestGP(data, variable, covariance, warping=warping,
                                 n_near=n_near, options=options)
        else:
            model = md.GP(data, variable, covariance, warping=warping,
                          options=options)
        return model, dict(transform=transform, node=None)

    if a["kind"] == "site":
        # the kernel is set by `set_site_kernel` once the network is trained
        import geoml.likelihood as lk
        import geoml.site_models as sm
        from geoml.latent import sites
        # the range lives in the root's transform, as the network's does
        # (`SiteGP`'s own `ranges` is bounded at 10 and stays at its start)
        transform = tr.Isotropic(50)
        leaf = sites.SiteGP(
            sites.SiteInput(data, transform=transform, fix_transform=True),
            size=3, kernel=kernel(), isotropic=True, fix_range=True)
        model = sm.SiteVGP(data, variable, lk.CategoricalGaussianIndicator(3),
                           leaf, options=options)
        return model, dict(transform=transform, node=leaf)

    # experts
    if holes:
        points = ind.from_kmeans(data, 600 if smoke else
                                 (3000 if a["budget"] == "A" else 6000),
                                 seed=SEED)
        n_experts = 4 if smoke else (24 if a["budget"] == "A" else 48)
        sets = ind.experts(points, n_experts, seed=SEED)
    else:
        grid = target()
        if smoke:
            sets = ind.grid_experts(grid, 20.0 if a["budget"] == "A"
                                    else 10.0, block=8)
        elif a["budget"] == "A":
            sets = ind.grid_experts(grid, 10.0, block=8)
        else:
            sets = ind.grid_experts(grid, 5.0, block=14)
    root = latent.BasicInput(sets, transform=transform)
    if cfg["kind"] == "cat":
        import geoml.likelihood as lk
        node = latent.BasicGP(root, size=3, kernel=kernel(), isotropic=True)
        model = md.VGPNetwork(data, variable,
                              lk.CategoricalGaussianIndicator(3), node,
                              options=options)
    else:
        import geoml.likelihood as lk
        node = latent.BasicGP(root, size=1, kernel=kernel(), isotropic=True)
        model = md.VGPNetwork(data, variable, lk.Gaussian(warping), node,
                              options=options)
    return model, dict(transform=transform, node=node, root=root,
                       n_ip=[int(s.n_data) for s in sets])


def get_warping(model):
    if hasattr(model, "likelihoods"):
        return getattr(model.likelihoods[0], "warping", None)
    return model.warping


def scalar(parameter):
    return np.asarray(parameter.get_value().numpy(), float).ravel().tolist()


def learned_parameters(model, info, cfg):
    """The kernel's learned values, in one scheme for every arm: the
    transform's parameters (with the GP node's `ranges` folded into the
    range of a transform that has one), the noise, the warping's."""
    out = {}
    transform = info["transform"]
    node = info["node"]
    if transform is not None:
        for name, p in transform.parameters.items():
            out["transform." + name] = scalar(p)
    if node is not None and "ranges" in node.parameters:
        out["gp.ranges"] = scalar(node.parameters["ranges"])
    # effective range(s): what the kernel divides the distance by
    fold = out.get("gp.ranges", [1.0])[0]
    for key in ("range", "maxrange"):
        if "transform." + key in out:
            out["effective_" + key] = out["transform." + key][0] * fold
    if hasattr(model, "likelihoods"):
        if "noise" in model.likelihoods[0].parameters:
            out["noise"] = scalar(model.likelihoods[0].parameters["noise"])
    elif "noise" in model.parameters:
        out["noise"] = scalar(model.parameters["noise"])
    warping = get_warping(model)
    if warping is not None:
        for name, p in warping.parameters.items():
            out["warping." + name] = scalar(p)
        for child in getattr(warping, "warpings", []):
            for name, p in child.parameters.items():
                out["warping.%s.%s" % (type(child).__name__, name)] = \
                    scalar(p)
    return out


def train(model, cfg_plan, arm, tracker):
    """Train in chunks, so progress can be reported and the budget kept.
    Returns (seconds, objective log, stopped_by_time, steps done)."""
    kind = cfg_plan["trainer"]
    total, chunk = cfg_plan["iterations"], cfg_plan["chunk"]
    if kind == "lbfgs":
        return train_lbfgs(model, total, cfg_plan["max_seconds"], tracker)
    if kind in ("nearest", "exact", "full", "svi"):
        model.set_learning_rate(LEARNING_RATE)
    stopped = False
    t0 = time.perf_counter()
    done = 0
    while done < total:
        step = min(chunk, total - done)
        if kind == "nearest":
            model.train(step, batch_size=cfg_plan["batch"])
        elif kind == "exact":
            model.train(step)
        elif kind == "full":
            model.train_full(step)
        elif kind == "svi":
            model.train_svi(step)
        done += step
        log = model.training_log
        tracker(step, objective=float(log[-1]) if len(log) else float("nan"),
                seconds=time.perf_counter() - t0)
        if time.perf_counter() - t0 > cfg_plan["max_seconds"]:
            stopped = True
            break
    return time.perf_counter() - t0, [float(x) for x in model.training_log], \
        stopped, done


def train_lbfgs(model, max_evals, max_seconds, tracker):
    """The exact `GP`, by L-BFGS-B on its log likelihood: an evaluation costs
    seconds at N = 5000 (the factorization and the inverse `refresh` takes),
    so Adam's hundreds of steps are not affordable for the reference. The
    start is the model's own, the same as the other arms'."""
    import tensorflow as tf
    from scipy import optimize
    parameters = [p for p in model._all_parameters if not p.fixed]
    variables = [p.variable for p in parameters]
    sizes = [int(np.prod(v.shape)) for v in variables]
    log = []
    t0 = time.perf_counter()

    def assign(x):
        at = 0
        for v, n in zip(variables, sizes):
            v.assign(np.reshape(x[at:at + n], v.shape))
            at += n
        for p in model._all_parameters:
            p.refresh()

    def fun(x):
        assign(x)
        with tf.GradientTape() as tape:
            loss = -model.log_likelihood(model.options.jitter)
        grads = tape.gradient(loss, variables)
        log.append(-float(loss))
        tracker(1, objective=log[-1], seconds=time.perf_counter() - t0)
        if time.perf_counter() - t0 > max_seconds:
            raise TimeoutError
        return float(loss), np.concatenate(
            [np.ravel(g.numpy() if g is not None else np.zeros(n))
             for g, n in zip(grads, sizes)])

    x0 = np.concatenate([np.ravel(v.numpy()) for v in variables])
    stopped = False
    try:
        res = optimize.minimize(fun, x0, jac=True, method="L-BFGS-B",
                                options=dict(maxfun=max_evals, maxiter=max_evals))
        assign(res.x)
    except TimeoutError:
        stopped = True
    model.training_log.extend(log)
    return time.perf_counter() - t0, log, stopped, len(log)


# ------------------------------------------------------------------------- #
# scores
# ------------------------------------------------------------------------- #
def norm_ppf(p):
    from scipy import special
    return special.ndtri(p)


def backward_data(warping, latent_values):
    """Latent values (any shape) back to data units through `warping`."""
    import tensorflow as tf
    flat = np.asarray(latent_values, float).reshape(-1, 1)
    out = np.empty(flat.shape[0])
    for i in range(0, flat.shape[0], 1 << 20):
        out[i:i + (1 << 20)] = warping.backward(
            tf.constant(flat[i:i + (1 << 20)])).numpy().ravel()
    return out.reshape(np.shape(latent_values))


def forward_latent(warping, values):
    import tensorflow as tf
    return warping.forward(tf.constant(
        np.asarray(values, float).reshape(-1, 1)))[0].numpy().ravel()


def continuous_scores(warping, truth, mean, variance, prediction):
    """Scores of a Gaussian predictive law `N(mean, variance)` in the
    arm's latent scale, mapped back through `warping`, at `truth` (data
    units). `prediction` is the arm's own `E g(z)` in data units."""
    sd = np.sqrt(variance)
    y = forward_latent(warping, truth)
    z = (y - mean) / sd
    ok = np.isfinite(z)
    q = norm_ppf((np.arange(N_QUANTILES) + 0.5) / N_QUANTILES)
    crps = np.empty(len(truth))
    for i in range(0, len(truth), 50000):
        sl = slice(i, i + 50000)
        draws = backward_data(warping, mean[sl, None] + sd[sl, None] * q)
        a = np.abs(draws - truth[sl, None]).mean(axis=1)
        k = np.arange(1, N_QUANTILES + 1)
        b = ((2 * k - N_QUANTILES - 1) * draws).sum(axis=1) / N_QUANTILES ** 2
        crps[sl] = a - b
    err = prediction - truth
    return dict(
        n=int(len(truth)),
        rmse=float(np.sqrt(np.mean(err ** 2))),
        mae=float(np.mean(np.abs(err))),
        bias=float(np.mean(err)),
        mean_z=float(np.mean(z[ok])), var_z=float(np.var(z[ok])),
        cover90=float(np.mean(np.abs(z[ok]) <= Z90)),
        crps=float(np.nanmean(crps)),
        z_finite=float(ok.mean()))


def spread_in_data_units(warping, mean, variance):
    sd = np.sqrt(variance)
    return 0.5 * (backward_data(warping, mean + sd)
                  - backward_data(warping, mean - sd))


def class_scores(prob, truth_class):
    """prob `[n, K]`, truth_class `[n]` integers."""
    p = np.clip(prob, 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    onehot = np.eye(p.shape[1])[truth_class]
    return dict(
        n=int(len(truth_class)),
        accuracy=float(np.mean(np.argmax(p, axis=1) == truth_class)),
        log_score=float(-np.mean(np.log(p[np.arange(len(p)), truth_class]))),
        brier=float(np.mean(np.sum((p - onehot) ** 2, axis=1))))


# ------------------------------------------------------------------------- #
# one run
# ------------------------------------------------------------------------- #
def tile_labels(model, grid):
    """The tile of each cell of `grid` as `NearestGP.predict` cuts it, or
    None."""
    try:
        from scipy import spatial
        k = min(model._predict_neighbours(), model._n_data)
        tree = spatial.cKDTree(model._transform(model._x).numpy())
        cells = model._tile_cells(grid, tree, k)
        shape = np.asarray(grid.grid_size)
        idx = np.unravel_index(np.arange(int(np.prod(shape))), shape,
                               order="F")
        per = -(-shape // cells)
        tile = np.ravel_multi_index(
            tuple(i // c for i, c in zip(idx, cells)), tuple(per), order="F")
        return tile.astype(np.int32), [int(c) for c in cells]
    except Exception:       # a private helper of a benchmark: report none
        return None, None


def expert_labels(model, grid):
    """The expert of largest weight at each cell, and the largest weight."""
    w = model.expert_weights(grid)
    return np.argmax(w, axis=1).astype(np.int32), w.max(axis=1)


def realization_grid(geoml, cfg, target):
    """The container the realizations are drawn on: the whole grid of a
    2-D problem, a horizontal slab at mid depth of a 3-D one; with the
    index of the slab's layer."""
    if cfg["kind"] != "holes":
        return target(), None
    start, n, step = hole_grid_spec(cfg)
    mid = n[2] // 2
    return geoml.data.Grid3D(start=start[:2] + [start[2] + mid * step[2]],
                             n=n[:2] + [1], step=step), mid


def run(problem, arm, smoke, out):
    sys.path.insert(0, REPO)
    import geoml
    assert os.path.abspath(geoml.__file__).startswith(REPO), geoml.__file__
    import tensorflow as tf
    cfg = problems(smoke)[problem]
    os.makedirs(out, exist_ok=True)
    tag = "%s__%s%s" % (problem, arm, "__smoke" if smoke else "")
    result = dict(problem=problem, arm=arm, smoke=bool(smoke), seed=SEED,
                  geoml_file=geoml.__file__, cpus=os.cpu_count(),
                  tf_intra=tf.config.threading.get_intra_op_parallelism_threads())
    baseline = working_set()[0]

    # ---- data
    started = time.time()
    t = Timed()
    with t:
        if cfg["kind"] == "walker":
            data, target, truth = walker_problem(geoml, cfg)
        elif cfg["kind"] == "cat":
            data, target, truth = categorical_problem(geoml, cfg)
        else:
            data, target, truth = holes_problem(geoml, cfg)
    result.update(n_data=int(truth["n"]), data_seconds=t.seconds,
                  n_held=int(truth["held"].sum()),
                  n_cells=int(truth["held"].size))
    for key in ("n_holes", "clipped", "cuts"):
        if key in truth:
            result[key] = np.asarray(truth[key]).tolist()

    # ---- model
    p = plan(problem, arm, smoke)
    with t:
        if ARMS[arm]["kind"] == "site":
            model, info = None, None
        else:
            model, info = build_model(geoml, problem, cfg, arm, data, target,
                                      smoke)
    result.update(build_seconds=t.seconds, plan=p)
    if info and "n_ip" in info:
        result.update(n_experts=len(info["n_ip"]), n_ip=info["n_ip"][:3],
                      n_ip_total=int(sum(info["n_ip"])))

    # ---- train
    progress = None
    tracker = lambda *a, **k: None
    if not smoke and p["iterations"] > 0:
        sys.path.insert(0, PROGRESS_TOOLS)
        try:
            from progress_page import Progress
            progress = Progress(
                total=p["iterations"], title="%s %s" % (problem, arm),
                out_dir=os.path.join(out, "progress", tag))
            progress.__enter__()
            tracker = lambda n, **m: progress.update(n, **m)
        except ImportError:
            progress = None
    try:
        if ARMS[arm]["kind"] == "site":
            model, info = train_site_arm(geoml, problem, cfg, data, target,
                                         truth, smoke, out, result)
        else:
            seconds, log, stopped, done = train(model, p, arm, tracker)
            result.update(train_seconds=seconds, iterations_done=done,
                          stopped_by_time=stopped,
                          objective_first=log[0] if log else None,
                          objective_last=log[-1] if log else None,
                          objective_gain_last_fifth=(
                              log[-1] - log[-max(len(log) // 5, 1)]
                              if len(log) > 1 else None),
                          objective_curve=log[::max(len(log) // 60, 1)])
    except Exception as exc:
        if progress is not None:
            progress.__exit__(type(exc), exc, None)
        raise
    if progress is not None:
        progress.__exit__(None, None, None)
    result["peak_mb_train"] = megabytes(working_set()[1])
    result["rss_mb_baseline"] = megabytes(baseline)
    result["parameters"] = learned_parameters(model, info, cfg)

    # ---- predict on the truth
    if cfg["kind"] == "cat":
        score_categorical(geoml, model, arm, cfg, target, truth, result, out,
                          tag)
    else:
        score_continuous(geoml, model, arm, cfg, target, truth, result, out,
                         tag, smoke)
    result["peak_mb_predict"] = megabytes(working_set()[1])
    result.update(started_unix=started, finished_unix=time.time())

    with open(results_path(smoke, out), "a") as fh:
        fh.write(json.dumps(result) + "\n")
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("objective_curve",)}, indent=1))


def moments_of(model, arm, grid, field_only):
    """latent mean, predictive variance (field only if `field_only`,
    else the field's plus the noise's), prediction, in each arm's own
    latent units."""
    v = grid.variables["V"]
    mean = v.latent_mean.values.to_numpy().astype(float)
    var = v.latent_variance.values.to_numpy().astype(float)
    pred = v.prediction.values.to_numpy().astype(float)
    if hasattr(model, "likelihoods"):
        noise = scalar(model.likelihoods[0].parameters["noise"])[0]
        # a VGPNetwork's latent variance is the field's alone
        var = var if field_only else var + noise
    else:
        noise = scalar(model.parameters["noise"])[0]
        # NearestGP and GP write the noise into it
        var = var - noise if field_only else var
    return mean, var, pred


def score_continuous(geoml, model, arm, cfg, target, truth, result, out, tag,
                     smoke):
    a = ARMS[arm]["kind"]
    warping = get_warping(model)
    grid = target()
    n_sim_moments = 0 if a != "experts" else 2
    with Timed() as t:
        model.predict(grid, n_sim=n_sim_moments)
    result["predict_cold_seconds"] = t.seconds
    result["peak_mb_moments"] = megabytes(working_set()[1])
    if result["predict_cold_seconds"] < 150:
        # a second call, the compiled graph warm; not repeated where the
        # first one took minutes
        with Timed() as t:
            grid2 = target()
            model.predict(grid2, n_sim=n_sim_moments)
        result["predict_warm_seconds"] = t.seconds
    mean, var, pred = moments_of(model, arm, grid, truth.get("noise_free",
                                                              False))
    held = truth["held"]
    sc = continuous_scores(warping, truth["values"][held], mean[held],
                           var[held], pred[held])
    result["scores"] = sc
    # the predictive sd in data units, for comparisons across warpings
    sd_data = spread_in_data_units(warping, mean, var)
    arrays = dict(mean=mean.astype(np.float32), var=var.astype(np.float32),
                  pred=pred.astype(np.float32),
                  sd_data=sd_data.astype(np.float32),
                  held=held, truth=truth["values"].astype(np.float32),
                  shape=np.asarray(truth["shape"]))
    # fidelity inputs: the arm's own latent scale mapped to data units
    # realizations, on the slab or the grid
    rgrid, mid = realization_grid(geoml, cfg, target)
    with Timed() as t:
        model.predict(rgrid, n_sim=N_SIM)
    result["predict_realizations_seconds"] = t.seconds
    sims = np.asarray(rgrid.variables["V"].simulations.to_numpy(),
                      dtype=np.float32)
    arrays["sims"] = sims
    arrays["sim_shape"] = np.asarray(
        [int(x) for x in rgrid.grid_size])
    if mid is not None:
        arrays["slab_index"] = np.asarray(mid)
    if a == "experts":
        with Timed() as t:
            labels, strength = expert_labels(model, rgrid)
        result["expert_weights_seconds"] = t.seconds
        arrays["expert_label"] = labels
        arrays["expert_strength"] = strength.astype(np.float32)
    if a == "nearest":
        tiles, cells = tile_labels(model, rgrid)
        if tiles is not None:
            arrays["tile_label"] = tiles
            result["tile_cells"] = cells
    np.savez_compressed(os.path.join(out, tag + ".npz"), **arrays)


def score_categorical(geoml, model, arm, cfg, target, truth, result, out, tag):
    grid = target()
    with Timed() as t:
        model.predict(grid, n_sim=0 if ARMS[arm]["kind"] == "site" else 1)
    result["predict_cold_seconds"] = t.seconds
    variable = grid.variables["C"]
    prob = np.stack([variable.components[label].probability.values
                     .to_numpy() for label in variable.labels], axis=1)
    held = truth["held"]
    sc = class_scores(prob[held], truth["classes"][held])
    result["scores"] = sc
    np.savez_compressed(os.path.join(out, tag + ".npz"),
                        prob=prob.astype(np.float32), held=held,
                        classes=truth["classes"].astype(np.int8),
                        shape=np.asarray(truth["shape"]))


def train_site_arm(geoml, problem, cfg, data, target, truth, smoke, out,
                   result):
    """SiteVGP at the kernel the trained network `net` left: `train_full` is
    refused for a categorical variable, so the range is set from the
    network's result file and only the sites are fitted."""
    tag = "%s__net%s" % (problem, "__smoke" if smoke else "")
    rows = load_results(smoke, out)
    rows = [r for r in rows if r["problem"] == problem and r["arm"] == "net"]
    if not rows:
        raise RuntimeError("run the `net` arm of %s first" % problem)
    net = rows[-1]
    rng = net["parameters"]["effective_range"]
    model, info = build_model(geoml, problem, cfg, "site", data, target, smoke)
    info["transform"].parameters["range"].set_value(rng)
    assert abs(scalar(info["transform"].parameters["range"])[0] - rng) < 1e-6 * rng, \
        "the network's range is outside the site model's bounds"
    result["fixed_range"] = rng
    t0 = time.perf_counter()
    model.train_sites(max_sweeps=60 if smoke else 400)
    seconds = time.perf_counter() - t0
    result.update(train_seconds=seconds, iterations_done=None,
                  stopped_by_time=False)
    return model, info


# ------------------------------------------------------------------------- #
# the queue, the summary, the figures
# ------------------------------------------------------------------------- #
# in the order of what the question needs first; arms cut for the hour they
# would cost are listed in the design record
QUEUE = [
    ("w5k-random", ["near32", "near64", "expA", "expB", "exact"]),
    ("dh50k", ["near32", "near64", "expA", "expB"]),
    ("w5k-cluster", ["near32", "near64", "expA", "expB"]),
    ("cat5k", ["net", "site"]),
    ("w20k-random", ["near32", "near64", "expA", "expB"]),
    ("w20k-cluster", ["near64", "expA"]),
    ("dh200k", ["near64", "expA"]),
]


def queue(smoke, out, only=None):
    """Every run one after the other, each in a process of its own."""
    for problem, arms in QUEUE:
        if only and problem not in only:
            continue
        for arm in arms:
            cmd = [sys.executable, os.path.abspath(__file__), "run",
                   problem, arm, "--out", out] + (["--smoke"] if smoke else [])
            print("run", problem, arm, flush=True)
            t0 = time.time()
            code = subprocess.call(cmd)
            print("  exit %d after %.0f s" % (code, time.time() - t0),
                  flush=True)


def load_results(smoke, out):
    path = results_path(smoke, out)
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return [r for r in rows if bool(r["smoke"]) == bool(smoke)]


def latest(rows):
    out = {}
    for r in rows:
        out[(r["problem"], r["arm"])] = r
    return out


def seam_ratio(sims, truth, shape, labels):
    """Mean squared increment of the realizations across the pairs whose
    two cells have different `labels` over the same inside the labels, over
    the ratio of the truth on the same pairs. `sims` `[cells, n_sim]`,
    `truth` `[cells]`, cells numbered first axis fastest."""
    s = sims.reshape(tuple(shape) + (-1,), order="F").astype(float)
    t = truth.reshape(tuple(shape), order="F").astype(float)
    lab = labels.reshape(tuple(shape), order="F")
    across_s, within_s, across_t, within_t = [], [], [], []
    for axis in range(len(shape)):
        if shape[axis] < 2:
            continue
        sl_a = [slice(None)] * len(shape)
        sl_b = [slice(None)] * len(shape)
        sl_a[axis], sl_b[axis] = slice(0, -1), slice(1, None)
        sl_a, sl_b = tuple(sl_a), tuple(sl_b)
        edge = lab[sl_a] != lab[sl_b]
        inc_s = ((s[sl_b] - s[sl_a]) ** 2).mean(axis=-1)
        inc_t = (t[sl_b] - t[sl_a]) ** 2
        across_s.append(inc_s[edge])
        within_s.append(inc_s[~edge])
        across_t.append(inc_t[edge])
        within_t.append(inc_t[~edge])
    a_s, w_s = np.concatenate(across_s), np.concatenate(within_s)
    a_t, w_t = np.concatenate(across_t), np.concatenate(within_t)
    if len(a_s) == 0:
        return None
    return dict(pairs=int(len(a_s)),
                ratio=float((a_s.mean() / w_s.mean())
                            / (a_t.mean() / w_t.mean())))


def semivariogram(values, shape, lags):
    """Semivariance of `values` `[cells, k]` along the first two axes at
    `lags` cells, averaged over both axes and the columns."""
    s = values.reshape(tuple(shape) + (-1,), order="F").astype(float)
    out = []
    for h in lags:
        parts = []
        for axis in range(min(2, len(shape))):
            if shape[axis] <= h:
                continue
            sl_a = [slice(None)] * s.ndim
            sl_b = [slice(None)] * s.ndim
            sl_a[axis], sl_b[axis] = slice(0, -h), slice(h, None)
            parts.append(0.5 * ((s[tuple(sl_b)] - s[tuple(sl_a)]) ** 2).mean())
        out.append(float(np.mean(parts)))
    return out


ANALYSIS = os.path.join(HERE, "nearest_vs_experts_large_analysis.json")
LAGS = (1, 2, 4, 8, 16)
ORDER = ["near32", "near64", "expA", "expAlong", "expB", "expBlong", "exact",
         "net", "site"]


def load_arrays(out, problem, arm, smoke):
    f = os.path.join(out, "%s__%s%s.npz" % (problem, arm,
                                            "__smoke" if smoke else ""))
    return np.load(f) if os.path.exists(f) else None


def truth_for_sims(z):
    """The truth on the cells the realizations were drawn on."""
    shape = tuple(z["shape"])
    truth = z["truth"].astype(float)
    if len(shape) == 3 and tuple(z["sim_shape"])[2] == 1:
        return truth.reshape(shape, order="F")[:, :, int(z["slab_index"])
                                               ].ravel(order="F")
    return truth


def analyse(out, problem, arms, smoke):
    """What the arrays of a problem's runs say beyond the per-run scores:
    each arm against the exact GP (where it ran), the seam ratio of every
    arm at every arm's boundaries, the semivariogram of the realizations."""
    z = {a: load_arrays(out, problem, a, smoke) for a in arms}
    z = {a: v for a, v in z.items() if v is not None and "sims" in v.files}
    res = {"fidelity": {}, "seams": {}, "variogram": {}, "lags": list(LAGS)}
    if not z:
        return res
    labels = {}
    for a, v in z.items():
        if "expert_label" in v.files:
            labels["experts:" + a] = v["expert_label"]
        if "tile_label" in v.files:
            labels["tiles:" + a] = v["tile_label"]
    first = next(iter(z.values()))
    shape = tuple(first["sim_shape"])
    truth = truth_for_sims(first)
    for a, v in z.items():
        for name, lab in labels.items():
            r = seam_ratio(v["sims"], truth, shape, lab)
            if r is not None:
                res["seams"].setdefault(a, {})[name] = r
        res["variogram"][a] = semivariogram(v["sims"], shape, LAGS)
    res["variogram"]["truth"] = semivariogram(truth[:, None], shape, LAGS)
    if "exact" in z:
        e = z["exact"]
        held = e["held"]
        sd_e = e["sd_data"].astype(float)[held]
        for a, v in z.items():
            if a == "exact":
                continue
            d = (v["pred"].astype(float)[held]
                 - e["pred"].astype(float)[held]) / sd_e
            ratio = (v["sd_data"].astype(float)[held] / sd_e) ** 2
            res["fidelity"][a] = dict(
                rms_diff_sd=float(np.sqrt(np.mean(d ** 2))),
                var_ratio_median=float(np.median(ratio)),
                var_ratio_p5=float(np.percentile(ratio, 5)),
                var_ratio_p95=float(np.percentile(ratio, 95)))
    return res


def summary(smoke, out):
    rows = latest(load_results(smoke, out))
    analysis = {}
    for problem in sorted({p for p, _ in rows}):
        arms = [a for a in ORDER if (problem, a) in rows]
        print("\n### %s (N = %d)\n" % (problem, rows[(problem, arms[0])][
            "n_data"]))
        categorical = problem.startswith("cat")
        head = ["arm", "train s", "build s", "predict s", "peak MB"]
        keys = (["accuracy", "log_score", "brier"] if categorical else
                ["rmse", "mae", "crps", "mean_z", "var_z", "cover90"])
        print("| " + " | ".join(head + keys + ["range", "noise"]) + " |")
        print("|" + "---|" * (len(head) + len(keys) + 2))
        for a in arms:
            r = rows[(problem, a)]
            p = r.get("parameters", {})
            rng = p.get("effective_range", p.get("effective_maxrange"))
            cells = [a, "%.0f" % r.get("train_seconds", float("nan")),
                     "%.0f" % r.get("build_seconds", float("nan")),
                     "%.0f" % r["predict_cold_seconds"],
                     "%.0f" % r["peak_mb_predict"]]
            cells += ["%.4g" % r["scores"][k] for k in keys]
            cells += ["%.4g" % rng if rng is not None else "-",
                      "%.4g" % p["noise"][0] if "noise" in p else "-"]
            print("| " + " | ".join(cells) + " |")
        if categorical:
            continue
        found = analyse(out, problem, arms, smoke)
        analysis[problem] = found
        if found["fidelity"]:
            print("\nAgainst the exact GP, on the held-out cells:\n")
            print("| arm | RMS diff of the mean, exact sd | variance ratio "
                  "median (5%, 95%) |")
            print("|---|---|---|")
            for a, f in found["fidelity"].items():
                print("| %s | %.3f | %.3f (%.3f, %.3f) |" % (
                    a, f["rms_diff_sd"], f["var_ratio_median"],
                    f["var_ratio_p5"], f["var_ratio_p95"]))
        if found["seams"]:
            names = sorted({n for s in found["seams"].values() for n in s})
            print("\nSeam ratio (1 = as the truth) at the boundaries of:\n")
            print("| arm | " + " | ".join(names) + " |")
            print("|---|" + "---|" * len(names))
            for a, s in found["seams"].items():
                print("| %s | " % a + " | ".join(
                    "%.2f" % s[n]["ratio"] if n in s else "-"
                    for n in names) + " |")
            print("\npairs: " + ", ".join(
                "%s %d" % (n, next(s[n]["pairs"] for s in
                                   found["seams"].values() if n in s))
                for n in names))
        if found["variogram"]:
            print("\nSemivariance of the realizations at lags of %s cells "
                  "(truth in the last row):\n" % ", ".join(map(str, LAGS)))
            print("| arm | " + " | ".join("h=%d" % h for h in LAGS) + " |")
            print("|---|" + "---|" * len(LAGS))
            for a, g in found["variogram"].items():
                print("| %s | " % a + " | ".join("%.4g" % x for x in g)
                      + " |")
    if not smoke:
        with open(ANALYSIS, "w") as fh:
            json.dump(analysis, fh, indent=1)


def figures(smoke, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIGURES, exist_ok=True)
    rows = latest(load_results(smoke, out))
    suffix = "_smoke" if smoke else ""
    for problem in sorted({p for p, _ in rows}):
        arms = sorted(a for p, a in rows if p == problem)
        files = {a: os.path.join(out, "%s__%s%s.npz" % (
            problem, a, "__smoke" if smoke else "")) for a in arms}
        files = {a: f for a, f in files.items() if os.path.exists(f)}
        if not files:
            continue
        if problem.startswith("cat"):
            figure_categorical(problem, files, rows, suffix, plt)
        else:
            figure_continuous(problem, files, rows, suffix, plt)


def figure_continuous(problem, files, rows, suffix, plt):
    shown = [a for a in ("near64", "expA", "expAlong", "expB", "expBlong",
                          "exact")
             if a in files]
    z = {a: np.load(files[a]) for a in shown}
    first = z[shown[0]]
    shape = tuple(first["shape"])
    truth, held = first["truth"].astype(float), first["held"]
    is3 = len(shape) == 3
    if is3:
        iz = shape[2] // 2
        pick = lambda v: np.asarray(v, float).reshape(
            shape, order="F")[:, :, iz].T
    else:
        pick = lambda v: np.asarray(v, float).reshape(shape, order="F").T
    t_img = pick(np.where(held, truth, np.nan))
    lo, hi = np.nanpercentile(t_img, [1, 99])
    err = {a: pick(np.where(held, z[a]["pred"].astype(float) - truth,
                            np.nan)) for a in shown}
    emax = max(np.nanpercentile(np.abs(e), 99) for e in err.values())
    fig, axes = plt.subplots(2, len(shown) + 1,
                             figsize=(3.6 * (len(shown) + 1), 6.4),
                             squeeze=False)
    axes[0, 0].imshow(t_img, origin="lower", cmap="viridis", vmin=lo,
                      vmax=hi)
    axes[0, 0].set_title("truth (held out)")
    axes[1, 0].axis("off")
    for j, a in enumerate(shown, 1):
        im = axes[0, j].imshow(pick(z[a]["pred"]), origin="lower",
                               cmap="viridis", vmin=lo, vmax=hi)
        axes[0, j].set_title("%s prediction" % a)
        e = axes[1, j].imshow(err[a], origin="lower", cmap="cividis",
                              vmin=-emax, vmax=emax)
        axes[1, j].set_title("%s error" % a)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes[0, :], shrink=0.7, label="value")
    fig.colorbar(e, ax=axes[1, 1:], shrink=0.7, label="prediction - truth")
    fig.suptitle(problem + (" (slab at mid depth)" if is3 else ""))
    fig.savefig(os.path.join(FIGURES, "nearest_vs_experts_%s_maps%s.png" % (
        problem, suffix)), dpi=130, bbox_inches="tight")
    plt.close(fig)

    names = [a for a in ORDER if (problem, a) in rows]
    metrics = [("rmse", "RMSE"), ("crps", "CRPS"), ("cover90", "cover 90%"),
               ("var_z", "var of z")]
    fig, axes = plt.subplots(1, len(metrics) + 2,
                             figsize=(3.0 * (len(metrics) + 2), 3.2))
    for ax, (key, title) in zip(axes, metrics):
        vals = [rows[(problem, a)]["scores"][key] for a in names]
        ax.bar(range(len(names)), vals, color="0.4")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha="right")
        ax.set_title(title)
        if key == "cover90":
            ax.axhline(0.9, color="k", lw=0.8)
        if key == "var_z":
            ax.axhline(1.0, color="k", lw=0.8)
    for ax, key, title in ((axes[-2], "train_seconds", "train s"),
                           (axes[-1], "predict_cold_seconds", "predict s")):
        ax.bar(range(len(names)),
               [rows[(problem, a)].get(key, 0) for a in names], color="0.4")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha="right")
        ax.set_title(title)
    fig.savefig(os.path.join(FIGURES, "nearest_vs_experts_%s_scores%s.png" % (
        problem, suffix)), dpi=130, bbox_inches="tight")
    plt.close(fig)


def figure_categorical(problem, files, rows, suffix, plt):
    names = [a for a in ("net", "site") if a in files]
    z = {a: np.load(files[a]) for a in names}
    shape = tuple(z[names[0]]["shape"])
    held = z[names[0]]["held"]
    classes = z[names[0]]["classes"].astype(int)
    pick = lambda v: np.asarray(v, float).reshape(shape, order="F").T
    fig, axes = plt.subplots(2, len(names) + 1,
                             figsize=(3.6 * (len(names) + 1), 6.4),
                             squeeze=False)
    axes[0, 0].imshow(pick(np.where(held, classes, np.nan)), origin="lower",
                      cmap="viridis")
    axes[0, 0].set_title("truth (held out)")
    axes[1, 0].axis("off")
    for j, a in enumerate(names, 1):
        p = z[a]["prob"].astype(float)
        axes[0, j].imshow(pick(np.argmax(p, axis=1)), origin="lower",
                          cmap="viridis")
        axes[0, j].set_title("%s class" % a)
        lp = -np.log(np.clip(p[np.arange(len(p)), classes], 1e-12, 1))
        im = axes[1, j].imshow(pick(np.where(held, lp, np.nan)),
                               origin="lower", cmap="cividis", vmin=0,
                               vmax=3)
        axes[1, j].set_title("%s -log p(true class)" % a)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes[1, 1:], shrink=0.7)
    fig.savefig(os.path.join(FIGURES, "nearest_vs_experts_%s_maps%s.png" % (
        problem, suffix)), dpi=130, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    for ax, key in zip(axes, ("accuracy", "log_score", "brier")):
        ax.bar(range(len(names)),
               [rows[(problem, a)]["scores"][key] for a in names],
               color="0.4")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names)
        ax.set_title(key)
    fig.savefig(os.path.join(FIGURES, "nearest_vs_experts_%s_scores%s.png" % (
        problem, suffix)), dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["run", "queue", "summary", "figures"])
    ap.add_argument("problem", nargs="?")
    ap.add_argument("arm", nargs="?")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    if args.command == "run":
        run(args.problem, args.arm, args.smoke, args.out)
    elif args.command == "queue":
        queue(args.smoke, args.out, args.only)
    elif args.command == "summary":
        summary(args.smoke, args.out)
    else:
        figures(args.smoke, args.out)


if __name__ == "__main__":
    main()
