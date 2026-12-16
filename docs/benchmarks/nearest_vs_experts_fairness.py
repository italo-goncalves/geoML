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
"""Were the experts of step V4d under-trained or badly configured? (V4d2)

One bounded experiment on the Walker 5 000 random problem of
`nearest_vs_experts_large.py` (same data, same held-out cells, same seed,
same warping). The claims and thresholds are in
`nearest_vs_experts_fairness_claims.txt`, written before the full runs.

Arms (`ARMS`)::

    exact        the exact GP, set to the values V4d trained it to
    F1A F1B      expA / expB experts, kernel, noise and warping FIXED at the
                 exact GP's values, the variational parameters trained
    F2*          expA with the kernel free: F2a from V4d's start, F2b from
                 the exact GP's values; `manual` the optimizer as it comes,
                 `restart` a fresh optimizer every round
    F5           one expert on the lattice of F1A (added after the claims)
    F3           larger experts (step 5, block 24: 9 experts of 676 points)
                 at the exact kernel
    F4           ONE expert with an inducing point at every datum, at the
                 exact kernel; the variational parameters start at their
                 closed form (the optimum for a Gaussian likelihood) and
                 are checked, not searched for

Run from the repository root, on the CPU, one run at a time::

    python docs/benchmarks/nearest_vs_experts_fairness.py check
    python docs/benchmarks/nearest_vs_experts_fairness.py run exact
    python docs/benchmarks/nearest_vs_experts_fairness.py run F1A [--smoke]
    python docs/benchmarks/nearest_vs_experts_fairness.py run F1A --pilot 20
    python docs/benchmarks/nearest_vs_experts_fairness.py queue
    python docs/benchmarks/nearest_vs_experts_fairness.py summary
    python docs/benchmarks/nearest_vs_experts_fairness.py figures

`--pilot K` times K steps and writes nothing. The per-run arrays go to
`nearest_vs_experts_fairness_runs` (git-ignored); the rows to
`nearest_vs_experts_fairness.jsonl`. Every figure is one run unless the
record says it was repeated.
"""
import argparse
import json
import os
import subprocess
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import nearest_vs_experts_large as base      # noqa: E402  (the V4d script)

RESULTS = os.path.join(HERE, "nearest_vs_experts_fairness.jsonl")
DEFAULT_OUT = os.path.join(HERE, "nearest_vs_experts_fairness_runs")
FIGURES = os.path.join(HERE, "figures")
PROBLEM = "w5k-random"
SEED = base.SEED
SMOKE = False

# what each arm is: the experts' layout, the kernel's footing, the training
ARMS = {
    "exact": dict(kind="exact"),
    "F1A": dict(kind="net", sets=("grid", 10.0, 8), start="exact",
                fixed=True, schedule="anneal", max_seconds=2400),
    "F1B": dict(kind="net", sets=("grid", 5.0, 14), start="exact",
                fixed=True, schedule="anneal", max_seconds=2400),
    "F2a-manual": dict(kind="net", sets=("grid", 10.0, 8), start="v4d",
                       fixed=False, schedule="manual", max_seconds=1500,
                       max_steps=3000),
    "F2a-restart": dict(kind="net", sets=("grid", 10.0, 8), start="v4d",
                        fixed=False, schedule="restart", max_seconds=1500,
                        max_steps=3000),
    "F2b-manual": dict(kind="net", sets=("grid", 10.0, 8), start="exact",
                       fixed=False, schedule="manual", max_seconds=1500,
                       max_steps=3000),
    "F2b-restart": dict(kind="net", sets=("grid", 10.0, 8), start="exact",
                        fixed=False, schedule="restart", max_seconds=1500,
                        max_steps=3000),
    "F3": dict(kind="net", sets=("grid", 5.0, 24), start="exact",
               fixed=True, schedule="anneal", max_seconds=2400),
    # added after the claims were written (see the record): ONE expert on the
    # lattice of F1A (step 10, 1 156 points), to tell the lattice's spacing from
    # the blend
    "F5": dict(kind="net", sets=("grid", 10.0, 32), start="exact",
               fixed=True, schedule="anneal", max_seconds=2400),
    "F4": dict(kind="net", sets=("data",), start="exact", fixed=True,
               schedule="closed", max_seconds=3000),
}
ORDER = ["exact", "F1A", "F1B", "F2a-manual", "F2a-restart", "F2b-manual",
         "F2b-restart", "F3", "F5", "F4"]
ROUND = 200            # steps in a round, the unit of the convergence rule
RATE_FIRST = 0.05      # V4d's rate; annealed (halved) when a round gains <1 nat
RATE_RESTART = 0.01    # the default rate of the optimizer (models.py)
RATE_FLOOR = 5e-4
FLAT_NATS = 0.1        # a round whose bound gains less than this is flat
FLAT_ROUNDS = 3        # this many flat rounds in a row end a fixed-kernel run


def results_path(out):
    return os.path.join(out, "smoke.jsonl") if SMOKE else RESULTS


def load_rows(out):
    path = results_path(out)
    if not os.path.exists(path):
        return {}
    rows = {}
    with open(path) as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                if "arm" in r:      # the covariance check has none
                    rows[r["arm"]] = r
    return rows


def v4d_row(arm):
    """The V4d row of `arm` on this problem (full size, not smoke)."""
    path = base.RESULTS
    last = None
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            if r["problem"] == PROBLEM and r["arm"] == arm and not r["smoke"]:
                last = r
    return last


def put(parameter, value):
    parameter.set_value(np.reshape(np.asarray(value, float),
                                   parameter.get_value().shape))


def problem():
    sys.path.insert(0, REPO)
    import geoml
    assert os.path.abspath(geoml.__file__).startswith(REPO), geoml.__file__
    cfg = base.problems(SMOKE)[PROBLEM]
    data, target, truth = base.walker_problem(geoml, cfg)
    return geoml, cfg, data, target, truth


def warping_parts(model):
    return {"%s.%s" % (type(c).__name__, n): p
            for c in base.get_warping(model).warpings
            for n, p in c.parameters.items()}


def set_values(model, info, values, fixed):
    """Kernel, noise and warping of `model` to `values` (the `parameters` of
    a V4d row of an arm with a transform range and no node ranges, the exact
    GP's), the node's `ranges` at 1; all of them fixed if `fixed`."""
    stored = []
    if "node" in info and info["node"] is not None:
        t_range = info["transform"].parameters["range"]
        put(t_range, values["transform.range"][0])
        put(info["node"].parameters["ranges"], 1.0)
        stored += [t_range, info["node"].parameters["ranges"]]
        noise = model.likelihoods[0].parameters["noise"]
    else:
        noise = model.parameters["noise"]
        stored += [info["transform"].parameters["range"]]
        put(stored[0], values["transform.range"][0])
    put(noise, values["noise"][0])
    stored.append(noise)
    for name, p in warping_parts(model).items():
        put(p, values["warping." + name][0])
        stored.append(p)
    if fixed:
        for p in stored:
            p.fix()


def make_network(geoml, data, target, sets):
    """VGPNetwork as V4d built it (`build_model`): the same warping,
    Isotropic(50) start, Exponential kernel, `BasicGP(isotropic)`."""
    import geoml.kernels as kr
    import geoml.models as md
    import geoml.transform as tr
    import geoml.warping as wp
    import geoml.latent as latent
    import geoml.likelihood as lk
    import geoml.data.inducing as ind
    geoml.set_seed(SEED)
    options = md.GPOptions(verbose=False)
    warping = wp.ChainedWarping(wp.BoxCox(1, shift=1.0), wp.ZScore(1))
    transform = tr.Isotropic(50)
    if sets[0] == "grid":
        points = ind.grid_experts(target(), sets[1], block=sets[2])
    else:
        points = [geoml.data.PointData.from_array(
            np.array(data.coordinates, float))]
    root = latent.BasicInput(points, transform=transform)
    node = latent.BasicGP(root, size=1, kernel=kr.Exponential(),
                          isotropic=True)
    model = md.VGPNetwork(data, "V", lk.Gaussian(warping), node,
                          options=options)
    return model, dict(transform=transform, node=node, root=root,
                       n_ip=[int(p.n_data) for p in points])


def make_exact(geoml, data):
    import geoml.kernels as kr
    import geoml.models as md
    import geoml.transform as tr
    import geoml.warping as wp
    geoml.set_seed(SEED)
    transform = tr.Isotropic(50)
    warping = wp.ChainedWarping(wp.BoxCox(1, shift=1.0), wp.ZScore(1))
    model = md.GP(data, "V", kr.Covariance(kr.Exponential(), transform),
                  warping=warping, options=md.GPOptions(verbose=False))
    return model, dict(transform=transform, node=None)


# ------------------------------------------------------------------------- #
# training
# ------------------------------------------------------------------------- #
def variational_vector(info):
    """The variational parameters of the node, one flat vector."""
    return np.concatenate([
        np.ravel(p.get_value().numpy())
        for n, p in info["node"].parameters.items()
        if n.startswith(("alpha_white", "delta"))])


def summarize_parameters(model, info, cfg):
    return base.learned_parameters(model, info, cfg)


def train(model, info, cfg, plan, pilot=None):
    """Rounds of `ROUND` steps of `train_full`. Returns (seconds, rounds).
    `rounds` holds, per round, the steps so far, the rate, the bound at its
    end, its gain over the round, the relative change of the variational
    parameters and the learned parameters."""
    schedule = plan["schedule"]
    rate = RATE_FIRST if schedule == "anneal" else RATE_RESTART
    steps_cap = pilot or plan.get("max_steps", 10 ** 9)
    round_steps = pilot or (3 if SMOKE else ROUND)
    rounds, flat = [], 0
    t0 = time.perf_counter()
    done = 0
    previous = variational_vector(info)
    if SMOKE:
        steps_cap = min(steps_cap, 2 * round_steps)
    while done < steps_cap:
        if schedule in ("anneal", "restart"):
            model.set_learning_rate(rate)
        n = min(round_steps, steps_cap - done)
        model.train_full(n)
        done += n
        log = model.training_log
        bound = float(log[-1])
        gain = bound - (rounds[-1]["bound"] if rounds else float(log[-n]))
        vector = variational_vector(info)
        change = float(np.linalg.norm(vector - previous)
                       / max(np.linalg.norm(previous), 1e-12))
        previous = vector
        params = summarize_parameters(model, info, cfg)
        rounds.append(dict(
            steps=done, rate=rate if schedule != "manual" else None,
            seconds=time.perf_counter() - t0, bound=bound, gain=gain,
            relative_change=change,
            effective_range=params["effective_range"],
            noise=params["noise"][0],
            parameters={k: v for k, v in params.items()
                        if k.startswith("warping")}))
        print("  round %3d  steps %5d  bound %.3f  gain %+.3f  change %.2e"
              "  range %.2f  noise %.4f  %.0f s" % (
                  len(rounds), done, bound, gain, change,
                  params["effective_range"], params["noise"][0],
                  time.perf_counter() - t0), flush=True)
        if pilot:
            break
        if plan["fixed"]:
            if schedule == "anneal":
                if abs(gain) < 1.0:
                    rate = max(rate / 2, RATE_FLOOR)
                flat = flat + 1 if abs(gain) < FLAT_NATS else 0
                if flat >= FLAT_ROUNDS:
                    break
        elif len(rounds) >= 3:
            last = rounds[-3:]
            still = all(abs(r["gain"]) < 1.0 for r in last) and all(
                abs(np.log(last[i + 1]["effective_range"]
                           / last[i]["effective_range"])) < 0.005
                and abs(np.log(last[i + 1]["noise"] / last[i]["noise"]))
                < 0.005 for i in range(2))
            if still:
                break
        if time.perf_counter() - t0 > plan["max_seconds"]:
            break
    return time.perf_counter() - t0, rounds


def closed_form(model, info, values):
    """The optimal q(u) of one expert with an inducing point at every datum
    and a Gaussian likelihood: the posterior of the field at the data. In the
    node's parametrization (`BasicGP._posterior_factors`) the posterior
    covariance is `K - K (K + D)^-1 K`, `D = diag(delta)`, so `delta` is the
    noise variance, and its mean is `L alpha_white`, `K = L L^T` the prior
    covariance with the node's jitter, so `alpha_white = L^T (K + D)^-1 z`
    for the warped data `z`. Returns the data's latent values."""
    import tensorflow as tf
    node, root = info["node"], info["root"]
    root.refresh()
    ip = root.inducing_points[0]
    k = np.squeeze(node.covariance_matrix(ip, ip).numpy())
    k = k + 1e-6 * np.eye(k.shape[0])      # the node's refresh jitter
    warping = base.get_warping(model)
    z = np.asarray(warping.forward(tf.constant(
        np.asarray(model.y, float).reshape(-1, 1)))[0]).ravel()
    noise = float(values["noise"][0])
    chol = np.linalg.cholesky(k)
    smooth = k + noise * np.eye(len(k))
    alpha = chol.T @ np.linalg.solve(smooth, z)
    put(node.parameters["alpha_white_0"], alpha)
    put(node.parameters["delta_0"], np.full(len(k), noise))
    return z


# ------------------------------------------------------------------------- #
# one run
# ------------------------------------------------------------------------- #
def moments(model, grid, cfg):
    """latent mean, predictive variance (the field's plus the noise's),
    prediction, as `moments_of` of V4d."""
    return base.moments_of(model, "x", grid, False)


def fidelity(row_arrays, exact):
    """The arm against the exact GP: in the exact GP's predictive sd (data
    units, as V4d), and for the latent mean in its latent sd where the
    warping is the same."""
    held = exact["held"]
    sd_e = exact["sd_data"].astype(float)[held]
    d = (row_arrays["pred"].astype(float)[held]
         - exact["pred"].astype(float)[held]) / sd_e
    ratio = (row_arrays["sd_data"].astype(float)[held] / sd_e) ** 2
    out = dict(rms_diff_sd=float(np.sqrt(np.mean(d ** 2))),
               max_abs_diff_sd=float(np.max(np.abs(d))),
               var_ratio_median=float(np.median(ratio)),
               var_ratio_p5=float(np.percentile(ratio, 5)),
               var_ratio_p95=float(np.percentile(ratio, 95)))
    dl = (row_arrays["mean"].astype(float)[held]
          - exact["mean"].astype(float)[held]) / np.sqrt(
              exact["var"].astype(float)[held])
    out["rms_diff_latent_sd"] = float(np.sqrt(np.mean(dl ** 2)))
    out["var_ratio_latent_median"] = float(np.median(
        row_arrays["var"].astype(float)[held]
        / exact["var"].astype(float)[held]))
    return out


def run(arm, out, pilot=None):
    geoml, cfg, data, target, truth = problem()
    import tensorflow as tf
    plan = ARMS[arm]
    os.makedirs(out, exist_ok=True)
    tag = "%s__%s%s" % (PROBLEM, arm, "__smoke" if SMOKE else "")
    result = dict(problem=PROBLEM, arm=arm, smoke=SMOKE, seed=SEED,
                  geoml_file=geoml.__file__, cpus=os.cpu_count(),
                  n_data=int(truth["n"]), n_held=int(truth["held"].sum()))
    exact_values = v4d_row("exact")["parameters"]
    started = time.time()

    if plan["kind"] == "exact":
        model, info = make_exact(geoml, data)
        set_values(model, info, exact_values, fixed=True)
        with base.Timed() as t:
            result["log_likelihood"] = float(model.log_likelihood(
                model.options.jitter))
        result["log_likelihood_seconds"] = t.seconds
    else:
        with base.Timed() as t:
            model, info = make_network(geoml, data, target, plan["sets"])
        result.update(build_seconds=t.seconds, n_ip=info["n_ip"][:3],
                      n_experts=len(info["n_ip"]),
                      n_ip_total=int(sum(info["n_ip"])))
        if plan["start"] == "exact":
            set_values(model, info, exact_values, fixed=plan["fixed"])
        if plan["schedule"] == "closed":
            z = closed_form(model, info, exact_values)
            # the bound at the closed form: one step at a rate that moves
            # nothing, then the steps of the check
            model.set_learning_rate(1e-12)
            model.train_full(1)
            result["bound_closed_form"] = float(model.training_log[-1])
            result["start_alpha_norm"] = float(np.linalg.norm(
                variational_vector(info)))
        t_train = base.Timed()
        with t_train:
            if plan["schedule"] == "closed":
                seconds, rounds = train_check(model, info, cfg, pilot)
            else:
                seconds, rounds = train(model, info, cfg, plan, pilot)
        if pilot:
            print("pilot: %.2f s a step" % (seconds / pilot))
            return
        result.update(train_seconds=seconds, rounds=rounds,
                      steps=rounds[-1]["steps"] if rounds else 0,
                      bound_last=rounds[-1]["bound"] if rounds else None,
                      stopped_by_time=seconds > plan["max_seconds"])
        curve = [float(x) for x in model.training_log]
        result["bound_curve"] = curve[::max(len(curve) // 300, 1)]
        result["parameters"] = base.learned_parameters(model, info, cfg)
        result["peak_mb_train"] = base.megabytes(base.working_set()[1])

    grid = target()
    with base.Timed() as t:
        model.predict(grid, n_sim=0 if plan["kind"] == "exact" else 2)
    result["predict_seconds"] = t.seconds
    mean, var, pred = base.moments_of(model, arm, grid, False)
    warping = base.get_warping(model)
    held = truth["held"]
    result["scores"] = base.continuous_scores(
        warping, truth["values"][held], mean[held], var[held], pred[held])
    sd_data = base.spread_in_data_units(warping, mean, var)
    arrays = dict(mean=mean.astype(np.float64), var=var.astype(np.float64),
                  pred=pred.astype(np.float32),
                  sd_data=sd_data.astype(np.float32), held=held,
                  truth=truth["values"].astype(np.float32))
    np.savez_compressed(os.path.join(out, tag + ".npz"), **arrays)
    if plan["kind"] != "exact":
        e = os.path.join(out, "%s__exact%s.npz" % (
            PROBLEM, "__smoke" if SMOKE else ""))
        if os.path.exists(e):
            result["fidelity"] = fidelity(arrays, np.load(e))
    result["peak_mb_predict"] = base.megabytes(base.working_set()[1])
    result.update(started_unix=started, finished_unix=time.time())
    with open(results_path(out), "a") as fh:
        fh.write(json.dumps(result) + "\n")
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("rounds", "bound_curve")}, indent=1))


def train_check(model, info, cfg, pilot):
    """F4: a few small steps from the closed form, which is the optimum, to
    see the bound does not rise (Adam's first steps move each coordinate by
    about the rate, so a gradient that is not zero shows at once)."""
    rounds = []
    t0 = time.perf_counter()
    schedule = [(1e-4, 2 if SMOKE else 5)]
    done = 0
    previous = variational_vector(info)
    for rate, n in schedule:
        n = pilot or n
        model.set_learning_rate(rate)
        model.train_full(n)
        done += n
        log = [float(x) for x in model.training_log]
        vector = variational_vector(info)
        change = float(np.linalg.norm(vector - previous)
                       / np.linalg.norm(previous))
        previous = vector
        rounds.append(dict(steps=done, rate=rate, bound=log[-1],
                           gain=log[-1] - log[-1 - n], bound_steps=log[-n:],
                           relative_change=change,
                           effective_range=base.learned_parameters(
                               model, info, cfg)["effective_range"],
                           noise=base.learned_parameters(
                               model, info, cfg)["noise"][0],
                           seconds=time.perf_counter() - t0))
        print("  check at rate %g: bound %.4f, change %.2e, %.0f s" % (
            rate, log[-1], change, time.perf_counter() - t0), flush=True)
        if pilot:
            break
    return time.perf_counter() - t0, rounds


# ------------------------------------------------------------------------- #
# one rule of prediction for every arm
# ------------------------------------------------------------------------- #
RESCORED = os.path.join(HERE, "nearest_vs_experts_fairness_rescored.json")
GH_NODES = 64


def chain_with(parameters):
    """V4d's warping chain at the learned `parameters` of a row."""
    import geoml.warping as wp
    chain = wp.ChainedWarping(wp.BoxCox(1, shift=1.0), wp.ZScore(1))
    for c in chain.warpings:
        for n, p in c.parameters.items():
            put(p, parameters["warping.%s.%s" % (type(c).__name__, n)][0])
    return chain


def gauss_hermite_prediction(chain, mean, var):
    """E g(z), z ~ N(mean, var) (the field's variance and the noise's, in the
    latent scale), by `GH_NODES` nodes, `g` the chain's back-map: the rule
    `GP` and `NearestGP` write `prediction` by. The experts' own `prediction`
    is a different estimate of the same quantity."""
    x, w = np.polynomial.hermite_e.hermegauss(GH_NODES)
    w = w / w.sum()
    sd = np.sqrt(var)
    out = np.zeros(len(mean))
    for i in range(0, len(mean), 20000):
        sl = slice(i, i + 20000)
        draws = base.backward_data(chain, mean[sl, None] + sd[sl, None] * x)
        out[sl] = draws @ w
    return out


def rescore(out):
    """Every arm's held-out RMSE and its distance to the exact GP with the
    prediction made by one rule, `gauss_hermite_prediction`, from the arm's
    own latent mean and variance. Writes `RESCORED`."""
    rows = {k: v for k, v in load_rows(out).items() if "scores" in v}
    exact_row = rows["exact"]
    result, exact_pred = {}, None
    for arm in ORDER:
        if arm not in rows:
            continue
        r = rows[arm]
        z = np.load(os.path.join(out, "%s__%s.npz" % (PROBLEM, arm)))
        held = z["held"]
        params = r.get("parameters") or v4d_row("exact")["parameters"]
        chain = chain_with(params)
        pred = gauss_hermite_prediction(chain, z["mean"][held], z["var"][held])
        truth = z["truth"].astype(float)[held]
        entry = dict(rmse_gh=float(np.sqrt(np.mean((pred - truth) ** 2))),
                     rmse_own=r["scores"]["rmse"])
        if arm == "exact":
            exact_pred = pred
            entry["max_rel_gh_vs_own"] = float(np.max(np.abs(
                pred - z["pred"].astype(float)[held])
                / np.abs(z["pred"].astype(float)[held]).clip(1.0)))
        result[arm] = entry
        result[arm]["_pred"] = pred
    sd_e = np.load(os.path.join(out, "%s__exact.npz" % PROBLEM))[
        "sd_data"].astype(float)[np.load(os.path.join(
            out, "%s__exact.npz" % PROBLEM))["held"]]
    for arm, e in result.items():
        d = (e.pop("_pred") - exact_pred) / sd_e
        e["rms_diff_sd_gh"] = float(np.sqrt(np.mean(d ** 2)))
    with open(RESCORED, "w") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps(result, indent=1))


# ------------------------------------------------------------------------- #
# the covariance check
# ------------------------------------------------------------------------- #
def check(out):
    """`effective range = transform range x node ranges`, against the
    kernel: the network's prior covariance at lags, and `Covariance` with
    that range, and the closed form `exp(-3 h / R)` of the Exponential."""
    geoml, cfg, data, target, truth = problem()
    import tensorflow as tf
    import geoml.kernels as kr
    import geoml.transform as tr
    values = v4d_row("expA")["parameters"]
    model, info = make_network(geoml, data, target, ("grid", 10.0, 8))
    put(info["transform"].parameters["range"], values["transform.range"][0])
    put(info["node"].parameters["ranges"], values["gp.ranges"][0])
    r_eff = values["transform.range"][0] * values["gp.ranges"][0]
    lags = np.array([[0.0, 0], [1, 0], [10, 0], [50, 0], [100, 0], [300, 0],
                     [0, 200], [141.4, 141.4]])
    x = tf.constant(lags, tf.float64)
    network = info["node"].covariance_matrix(
        info["transform"](x), info["transform"](x)).numpy()
    network = network.reshape(len(lags), len(lags))
    # a Covariance that has the effective range for its own
    covariance = kr.Covariance(kr.Exponential(), tr.Isotropic(r_eff))
    direct = covariance.covariance_matrix(x, x).numpy()
    h = np.linalg.norm(lags - lags[0], axis=1)
    closed = np.exp(-3.0 * h / r_eff)
    row = dict(check="effective_range", effective_range=r_eff,
               transform_range=values["transform.range"][0],
               node_ranges=values["gp.ranges"][0], lags=h.tolist(),
               network=network[0].tolist(), covariance=direct[0].tolist(),
               closed_form=closed.tolist(),
               max_abs_network_covariance=float(np.max(
                   np.abs(network[0] - direct[0]))),
               max_abs_network_closed=float(np.max(
                   np.abs(network[0] - closed))))
    # and against the wrong reading, the transform's range alone
    wrong = np.exp(-3.0 * h / values["transform.range"][0])
    row["max_abs_transform_range_alone"] = float(np.max(
        np.abs(network[0] - wrong)))
    print(json.dumps(row, indent=1))
    with open(results_path(out), "a") as fh:
        fh.write(json.dumps(row) + "\n")


# ------------------------------------------------------------------------- #
# queue, summary, figures
# ------------------------------------------------------------------------- #
QUEUE = ["exact", "F1A", "F4", "F1B", "F2a-manual", "F2a-restart",
         "F2b-manual", "F2b-restart", "F3"]


def queue(out):
    for arm in QUEUE:
        cmd = [sys.executable, os.path.abspath(__file__), "run", arm,
               "--out", out] + (["--smoke"] if SMOKE else [])
        print("run", arm, flush=True)
        t0 = time.time()
        code = subprocess.call(cmd)
        print("  exit %d after %.0f s" % (code, time.time() - t0),
              flush=True)


def v4d_scores():
    """The V4d rows this experiment is read against."""
    return {a: v4d_row(a) for a in ("near32", "near64", "expA", "expB",
                                    "exact")}


def summary(out):
    """The table of the design record: V4d's rows as they were, then this
    step's. RMSE and D are given by the arm's own `prediction` and, after
    `rescore`, by one rule for every arm (`gauss_hermite_prediction`)."""
    rows = {k: v for k, v in load_rows(out).items() if "scores" in v}
    ref = v4d_scores()
    gh = json.load(open(RESCORED)) if os.path.exists(RESCORED) else {}
    print("| arm | points | bound | RMSE own | RMSE GH | CRPS | cover90 | "
          "var z | D own | D GH | VR | range | noise | steps | train s |")
    print("|" + "---|" * 15)
    for a in ("near32", "near64", "expA", "expB", "exact"):
        r = ref[a]
        p = r["parameters"]
        s = r["scores"]
        print("| V4d %s | | %s | %.1f | | %.2f | %.3f | %.2f | | | | %.1f "
              "| %.4f | %s | %.0f |" % (
                  a, "%.0f" % r["objective_last"], s["rmse"], s["crps"],
                  s["cover90"], s["var_z"], p["effective_range"],
                  p["noise"][0], r.get("iterations_done"),
                  r["train_seconds"]))
    for a in ORDER:
        if a not in rows:
            continue
        r = rows[a]
        s = r["scores"]
        f = r.get("fidelity") or {}
        p = r.get("parameters")
        g = gh.get(a, {})
        bound = r.get("bound_last", r.get("log_likelihood"))
        print("| %s | %s | %.0f | %.1f | %s | %.2f | %.3f | %.2f | %s | %s "
              "| %s | %.1f | %.4f | %s | %s |" % (
                  a, r.get("n_ip_total", ""), bound, s["rmse"],
                  "%.1f" % g["rmse_gh"] if g else "", s["crps"],
                  s["cover90"], s["var_z"],
                  "%.3f" % f["rms_diff_sd"] if f else "",
                  "%.3f" % g["rms_diff_sd_gh"] if g and f else "",
                  "%.2f" % f["var_ratio_median"] if f else "",
                  p["effective_range"] if p else 70.4457,
                  p["noise"][0] if p else 0.07317,
                  r.get("steps", ""),
                  "%.0f" % r["train_seconds"] if "train_seconds" in r
                  else ""))


def figures(out):
    """One figure, four panels: at the exact kernel the bound and the
    distance to the exact GP (own and Gauss-Hermite rule), the RMSE and CRPS of
    every arm against the exact GP's, and the learned effective range."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
    rows = {k: v for k, v in load_rows(out).items() if "scores" in v}
    gh = json.load(open(RESCORED))
    exact = rows["exact"]
    ll = exact["log_likelihood"]
    fixed = [a for a in ("F5", "F1A", "F1B", "F3", "F4") if a in rows]
    free = [a for a in ("F2a-manual", "F2a-restart", "F2b-manual",
                        "F2b-restart") if a in rows]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    ax = axes.ravel()
    ticks = [1000, 2000, 5000]
    for a in fixed:
        r = rows[a]
        x = r["n_ip_total"]
        ax[0].plot(x, ll - r["bound_last"], "o", color="0.25")
        ax[0].annotate(a, (x, ll - r["bound_last"]), textcoords="offset points",
                       xytext=(5, 4), fontsize=8)
        ax[1].plot(x, gh[a]["rms_diff_sd_gh"], "o", color="0.25")
        if "rms_diff_sd" in r.get("fidelity") or {}:
            ax[1].plot(x, r["fidelity"]["rms_diff_sd"], "s", color="0.6")
        ax[1].annotate(a, (x, gh[a]["rms_diff_sd_gh"]),
                       textcoords="offset points", xytext=(5, 4), fontsize=8)
    for k in (0, 1):
        ax[k].set_xscale("log")
        ax[k].set_xlim(800, 8000)
        ax[k].xaxis.set_major_locator(FixedLocator(ticks))
        ax[k].xaxis.set_minor_locator(NullLocator())
        ax[k].xaxis.set_major_formatter(ScalarFormatter())
        ax[k].set_xlabel("inducing points")
        ax[k].set_yscale("log")
    ax[0].set_ylabel("exact log likelihood minus the bound (nats)")
    ax[0].set_title("at the exact kernel: the bound", fontsize=10)
    ax[1].set_ylabel("distance to the exact GP (its sd)")
    ax[1].set_title("at the exact kernel: circles Gauss-Hermite rule, "
                    "squares own", fontsize=9)
    ax[1].axhline(0.15, color="0.6", lw=0.8, ls=":")
    # RMSE (own and common rule) and CRPS of every arm, exact GP as a line
    arms = ["exact"] + fixed + free
    xs = range(len(arms))
    ax[2].plot(xs, [gh[a]["rmse_gh"] for a in arms], "o", color="0.25",
               label="RMSE, Gauss-Hermite rule")
    ax[2].plot(xs, [rows[a]["scores"]["rmse"] for a in arms], "s", color="0.6",
               label="RMSE, own prediction")
    ax[2].plot(xs, [rows[a]["scores"]["crps"] for a in arms], "^",
               color="#2166ac", label="CRPS")
    ax[2].axhline(gh["exact"]["rmse_gh"], color="0.25", lw=0.8, ls="--")
    ax[2].axhline(exact["scores"]["crps"], color="#2166ac", lw=0.8, ls="--")
    ax[2].set_xticks(list(xs))
    ax[2].set_xticklabels(arms, rotation=60, ha="right", fontsize=7)
    ax[2].set_ylabel("data units (dashed: exact GP)")
    ax[2].set_title("scores on the 73 000 held-out cells", fontsize=10)
    ax[2].legend(fontsize=7)
    for a, m in zip(free, ("s", "o", "s", "o")):
        rr = rows[a]["rounds"]
        ax[3].plot([x["steps"] for x in rr],
                   [x["effective_range"] for x in rr], marker=m, ms=3, lw=1,
                   color="#2166ac" if "restart" in a else "#b2182b",
                   ls="-" if "a-" in a else "--", label=a)
    ax[3].axhline(70.4457, color="k", lw=1, ls="--")
    ax[3].set_xlabel("steps")
    ax[3].set_ylabel("effective range")
    ax[3].set_title("kernel free (dashed black: exact GP)", fontsize=10)
    ax[3].legend(fontsize=7)
    fig.suptitle("Walker 5 000 random: experts against the exact GP "
                 "(one run an arm)", fontsize=10)
    fig.tight_layout()
    os.makedirs(FIGURES, exist_ok=True)
    path = os.path.join(FIGURES, "nearest_vs_experts_fairness_scores.png")
    fig.savefig(path, dpi=100)
    print(path, os.path.getsize(path))


def main():
    global SMOKE
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["run", "check", "queue", "summary",
                                        "figures", "rescore"])
    ap.add_argument("arm", nargs="?")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pilot", type=int, default=None)
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args()
    SMOKE = a.smoke
    os.makedirs(a.out, exist_ok=True)
    if a.command == "run":
        run(a.arm, a.out, a.pilot)
    elif a.command == "check":
        check(a.out)
    elif a.command == "queue":
        queue(a.out)
    elif a.command == "rescore":
        rescore(a.out)
    elif a.command == "summary":
        summary(a.out)
    else:
        figures(a.out)


if __name__ == "__main__":
    main()
