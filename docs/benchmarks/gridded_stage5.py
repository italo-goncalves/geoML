"""Stage 5's gate for the gridded GP, E11 ported, 2026-10-25
(`docs/gridded-gp.md`).

Usage: python docs/benchmarks/gridded_stage5.py [cpu|gpu]

The research's E11 (`Kronecker GP`, `experiments/results/e11.md`): its
folded band on the unit square (width 0.08, 250 noisy training points,
noise sd 0.1, 1500 held-out points), made by the research's own generator,
imported read-only from ``$KGP_EXPERIMENTS`` (default: the research folder
under the user's OneDrive), and so is its cooperative PSO. Gaussian kernel
throughout, coordinate spacing 1/24 (841 grid points), the deep "plain"
topology: a hidden node read by the leaf beside the coordinates, its axis
of 9 points on the fixed extent [-4, 4]. The arms:

- *exact GP* at the research's fitted hyperparameters, dense (which checks
  the scoring against its table);
- *check*: the deep model at the research's fitted hyperparameters, its
  mean the data's as there, the E-step run from the prior to convergence;
- *shallow*: one gridded node, searched (three re-centred searches of
  100);
- *deep*, searched three ways at the same budget -- three epochs of an
  E-step and a search of 100: joint BO, cooperative BO (one block per
  node), and the research's cooperative PSO (6 particles a block) in its
  place.

Scores on the held-out points, the noise included: RMSE against the noisy
values and against the truth, NLPD, CRPS, 90% coverage; the research's
beside ours.

Results go to `docs/benchmarks/figures/gridded_stage5_<label>.txt`.
"""
import os
import sys
import time

LABEL = sys.argv[1] if len(sys.argv) > 1 else "cpu"
if LABEL != "gpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
here = os.path.dirname(os.path.abspath(__file__))
root = os.environ.get("GEOML_ROOT") or os.path.abspath(
    os.path.join(here, "..", ".."))
sys.path.insert(0, root)


def _research():
    if "KGP_EXPERIMENTS" in os.environ:
        return os.environ["KGP_EXPERIMENTS"]
    users = "/mnt/c/Users" if os.path.isdir("/mnt/c/Users") else "C:/Users"
    for user in os.listdir(users):
        path = os.path.join(users, user, "OneDrive", "Claude", "Research",
                            "Kronecker GP", "experiments")
        if os.path.isdir(path):
            return path
    raise RuntimeError("set KGP_EXPERIMENTS to the research's experiments "
                       "folder")


sys.path.insert(1, _research())
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from scipy.special import ndtr, ndtri  # noqa: E402

import data as research_data  # noqa: E402
from baselines._common import keyed_rng  # noqa: E402
from kgp import pso as research_pso  # noqa: E402

import geoml  # noqa: E402
import geoml.gridded as gridded  # noqa: E402

SEED = 20261013
N_TRAIN, N_TEST, NOISE_SD, WIDTH = 250, 1500, 0.1, 0.08
SPACING = 1.0 / 24.0
EVALUATIONS, EPOCHS = 100, 3
CHECK_SWEEPS = 60
if os.environ.get("GATE_SMOKE"):
    # the plumbing only: nothing reported
    EVALUATIONS, EPOCHS, CHECK_SWEEPS = 12, 1, 3
    LABEL += "_smoke"
OUT = os.path.join(here, "figures", "gridded_stage5_%s.txt" % LABEL)
# the research's fits (`data/processed/e11_results.json`)
RESEARCH = {
    "exact GP": dict(rmse=0.1351, rmse_f=0.0924, nlpd=-0.605, crps=0.0750,
                     cov90=0.90),
    "shallow": dict(rmse=0.1495, rmse_f=0.1104, nlpd=-0.512, crps=0.0821,
                    cov90=0.90),
    "deep plain": dict(rmse=0.1235, rmse_f=0.0731, nlpd=-0.659,
                       crps=0.0690, cov90=0.95),
}
EXACT = dict(ranges=[0.21311575837547495, 0.21925513771694927],
             amplitude=0.30446443132563983, noise=0.011186544363192835)
PLAIN = dict(hidden=np.exp([-1.2402880397725309, -0.5083651074731732]),
             leaf=np.exp([0.1360833781234297, -1.0782379380253588,
                          1.2268630818000943]),
             amplitude=np.exp(-1.4801657733263807),
             noise=np.exp(-4.084189905335679))
lines = []


def say(text=""):
    print(text, flush=True)
    lines.append(text)


ds = research_data.folded_field_2d(n=N_TRAIN, n_test=N_TEST,
                                   noise_sd=NOISE_SD, grid=(64, 64),
                                   seed=SEED, name="e11", width=WIDTH)
y_test = ds.f_test + NOISE_SD * keyed_rng(SEED, "e11/test_noise") \
    .standard_normal(N_TEST)


def scores(mean, variance):
    sd = np.sqrt(variance)
    u = (y_test - mean) / sd
    crps = sd * (u * (2 * ndtr(u) - 1) + 2 * np.exp(-0.5 * u ** 2)
                 / np.sqrt(2 * np.pi) - 1 / np.sqrt(np.pi))
    return dict(rmse=float(np.sqrt(np.mean((y_test - mean) ** 2))),
                rmse_f=float(np.sqrt(np.mean((ds.f_test - mean) ** 2))),
                nlpd=float(np.mean(0.5 * np.log(2 * np.pi * variance)
                                   + 0.5 * u ** 2)),
                crps=float(np.mean(crps)),
                cov90=float(np.mean(np.abs(u) <= ndtri(0.95))))


def row(name, s, bound=None, seconds=None, extra=""):
    say("| %s | %.4f | %.4f | %.3f | %.4f | %.2f | %s | %s | %s |" % (
        name, s["rmse"], s["rmse_f"], s["nlpd"], s["crps"], s["cov90"],
        "" if bound is None else "%.1f" % bound,
        "" if seconds is None else "%.0f" % seconds, extra))


def data():
    points = geoml.data.PointData.from_array(ds.x)
    points.add_continuous_variable("V", ds.y)
    return points


def build(deep):
    geoml.set_seed(SEED)
    coordinates = gridded.Coordinates([SPACING, SPACING],
                                      extent=[[0.0, 0.0], [1.0, 1.0]])
    if deep:
        hidden = gridded.GP(coordinates)
        leaf = gridded.GP(gridded.Concatenate(coordinates, hidden),
                          hidden_points=9)
    else:
        hidden, leaf = None, gridded.GP(coordinates)
    likelihood = geoml.likelihood.Gaussian(geoml.warping.Identity(1))
    model = gridded.GriddedVGP(data(), {"V": likelihood}, leaf,
                               options=geoml.models._ModelOptions(
                                   verbose=False))
    return model, leaf, hidden, likelihood


def predictive(model, likelihood):
    state, inputs = model._prediction(0)
    mean, variance, _, _ = model._predict_rows(state, ds.x_test, inputs)
    noise = float(np.ravel(likelihood.parameters["noise"].get_value())[0])
    return np.asarray(mean, float)[:, 0], \
        np.asarray(variance, float)[:, 0] + noise


def pso_cooperative(function, x0, bounds, blocks, budget, rng, guard=5,
                    callback=None, rounds=2):
    """The research's cooperative PSO in the cooperative BO's place: one
    sub-swarm of six a block, the budget its evaluations."""
    count = [0]

    def value(theta):
        v, _ = function(np.asarray(theta, float), False)
        count[0] += 1
        if callback is not None:
            callback(count[0], v)
        return v

    cfg = research_pso.PSOConfig(n_particles=6, max_iters=10 ** 6,
                                 max_evals=budget, patience=10 ** 6,
                                 n_near=2)
    result = research_pso.cpso(value, np.asarray(x0, float),
                               np.asarray(bounds, float),
                               [np.asarray(b) for b in blocks], seed=SEED,
                               name="gate", cfg=cfg)
    return gridded.bo.Choice(np.asarray(result.x, float),
                             float(result.value), 0.0, None)


say("## E11 on the folded band (%s)" % LABEL)
say()
say("| arm | RMSE | RMSE vs f | NLPD | CRPS | cov 90 | bound | s | |")
say("|---|---|---|---|---|---|---|---|---|")

# ---- the exact GP at the research's fit ------------------------------------
d = (ds.x[:, None, :] - ds.x[None, :, :]) / np.asarray(EXACT["ranges"])
k = EXACT["amplitude"] ** 2 * np.exp(-3.0 * np.sum(d ** 2, axis=-1))
ds_ = (ds.x_test[:, None, :] - ds.x[None, :, :]) / np.asarray(EXACT["ranges"])
ks = EXACT["amplitude"] ** 2 * np.exp(-3.0 * np.sum(ds_ ** 2, axis=-1))
c = k + EXACT["noise"] * np.eye(N_TRAIN)
mu0 = float(ds.y.mean())
mean = mu0 + ks @ np.linalg.solve(c, ds.y - mu0)
variance = EXACT["amplitude"] ** 2 - np.einsum(
    "ij,ji->i", ks, np.linalg.solve(c, ks.T)) + EXACT["noise"]
row("exact GP at the research's fit", scores(mean, variance))
row("research: exact GP", RESEARCH["exact GP"])

# ---- check: the deep model at the research's fit ---------------------------
model, leaf, hidden, likelihood = build(deep=True)
hidden.parameters["ranges"].set_value(PLAIN["hidden"])
leaf.parameters["ranges"].set_value(PLAIN["leaf"])
leaf.parameters["amplitude"].set_value(PLAIN["amplitude"])
likelihood.parameters["noise"].set_value(np.full([1, 1, 1], PLAIN["noise"]))
model._set_means(np.array([mu0]))
start = time.perf_counter()
record = model.e_step(sweeps=CHECK_SWEEPS)
seconds = time.perf_counter() - start
bound, _ = model.log_likelihood()
row("check: deep at the research's fit", scores(*predictive(model,
                                                            likelihood)),
    bound, seconds, "E-step %d sweeps%s" % (record["sweeps"],
                                             "" if record["converged"]
                                             else ", not converged"))
row("research: deep plain", RESEARCH["deep plain"])

# ---- shallow, searched ---------------------------------------------------------
model, leaf, _, likelihood = build(deep=False)
start = time.perf_counter()
model.train(evaluations=EVALUATIONS, epochs=EPOCHS)
seconds = time.perf_counter() - start
bound, _ = model.log_likelihood()
row("shallow", scores(*predictive(model, likelihood)), bound, seconds)
row("research: shallow", RESEARCH["shallow"])

# ---- deep, searched three ways ------------------------------------------------
for label, cooperative, optimizer in (
        ("deep, joint BO", False, None),
        ("deep, cooperative BO", True, None),
        ("deep, cooperative PSO (research)", True, pso_cooperative)):
    model, leaf, hidden, likelihood = build(deep=True)
    original = gridded.bo.maximize_cooperative
    if optimizer is not None:
        gridded.bo.maximize_cooperative = optimizer
    try:
        start = time.perf_counter()
        model.train(evaluations=EVALUATIONS, epochs=EPOCHS,
                    cooperative=cooperative)
        seconds = time.perf_counter() - start
    finally:
        gridded.bo.maximize_cooperative = original
    bound, _ = model.log_likelihood()
    last = model.e_step_log[-1]
    row(label, scores(*predictive(model, likelihood)), bound, seconds,
        "final E-step %s" % ("converged" if last["converged"]
                             else "not converged"))
    say("  hidden ranges %s; leaf ranges %s, amplitude %.3g; noise %.3g" % (
        np.round(np.asarray(hidden.parameters["ranges"].get_value()),
                 3).tolist(),
        np.round(np.asarray(leaf.parameters["ranges"].get_value()),
                 3).tolist(),
        float(leaf.parameters["amplitude"].get_value()),
        float(np.ravel(likelihood.parameters["noise"].get_value())[0])))
row("research: deep plain", RESEARCH["deep plain"])

say()
say("Bound: the log marginal likelihood (shallow) or the evidence lower "
    "bound at the final sites (deep); the two are not comparable.")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
