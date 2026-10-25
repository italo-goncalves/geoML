"""Stage 4's gate for the gridded GP, E10 and E10b ported, 2026-10-25
(`docs/gridded-gp.md`).

Usage: python docs/benchmarks/gridded_stage4.py [coarse|fine] [cpu|gpu]

The research's E10 (`Kronecker GP`, `experiments/results/e10.md`) and E10b
on Jura's main triple, Cr, Ni and Zn, log-transformed and standardized by
the training mean and sd (259 training points, 100 validation points),
Matérn 3/2 on one grid spacing per run: ``coarse`` is E10's 0.05 km (ranges
from 0.75 km), ``fine`` E10b's 0.01 km (from 0.15 km), the grid covering
training and validation alike, as there. The arms:

- *check*: the joint L=2 model at the research's fitted hyperparameters,
  its prior mean at zero as there -- the log marginal likelihood (the
  warping's Jacobian taken off) against the research's, and the scores;
- *joint L=2*: `Linear(Concatenate(GP, GP), 3)` from the identity, every
  hyperparameter searched by BO -- `train(epochs=SEARCHES)`, each search's
  box centred where the last ended (one search of 300 stopped 31 nats
  short of the research's optimum, a weight on its box's edge);
- *independent*: one `GP` per metal, each searched the same way;
- *exact GP*: dense, per metal, at the research's fitted hyperparameters
  (which checks the scoring against its table);
- *whitened L=3*: the metals warped by ``Log -> PCA -> ZScore`` and read by
  three nodes from the identity -- the vector-variable door with a mixing
  warping, scored from 2000 realizations with their noise, back through
  the warping and into the same standardized log units (NLPD from the
  samples' moments).

Scores on the validation points in standardized log units, the noise
included: RMSE and MAE of the predictive mean, NLPD, CRPS, and the central
intervals' coverage at 50/80/90/95%, each the mean over the three metals.
The research's numbers are printed beside ours.

Results go to `docs/benchmarks/figures/gridded_stage4_<grid>_<label>.txt`.
"""
import os
import sys
import time

GRID = sys.argv[1] if len(sys.argv) > 1 else "coarse"
LABEL = sys.argv[2] if len(sys.argv) > 2 else "cpu"
if LABEL != "gpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
here = os.path.dirname(os.path.abspath(__file__))
root = os.environ.get("GEOML_ROOT") or os.path.abspath(
    os.path.join(here, "..", ".."))
sys.path.insert(0, root)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tensorflow as tf  # noqa: E402
from scipy.special import ndtr, ndtri  # noqa: E402

import geoml  # noqa: E402
import geoml.gridded as gridded  # noqa: E402

OUT = os.path.join(here, "figures",
                   "gridded_stage4_%s_%s.txt" % (GRID, LABEL))
METALS = ["Cr", "Ni", "Zn"]
SPACING = {"coarse": 0.05, "fine": 0.01}[GRID]
EVALUATIONS = {"joint": 300, "independent": 100, "whitened": 300}
SEARCHES = 4
LEVELS = (0.5, 0.8, 0.9, 0.95)
SEED = 20261011

# the research's fits (`data/processed/e10_results.json` and
# `e10b_matern32.json`): the joint L=2 model's latent ranges, mixing
# [output, latent] and noise, its log marginal likelihood, and the exact
# GP's per metal
RESEARCH = {
    "coarse": dict(
        ranges=[[0.7629444472728133, 0.75], [2.538055613625518,
                                             0.8635417797587257]],
        mixing=[[1.4058383478805052, 0.2950600642166745],
                [1.231225073023524, -0.20062121404472066],
                [1.1720123255029726, 0.06926471556940093]],
        noise=[0.14673496157395485, 0.0735818611348732, 0.3590288946016888],
        lml=-712.7507528129282,
        exact=[([0.7484115248935375, 0.17395836415661306],
                0.9335683394844606, 0.15549309052772087),
               ([1.1214280016885028, 0.22662829925681727],
                0.9189918926415778, 0.07896982851022917),
               ([0.2876932226873451, 0.40331688004165633],
                0.8978984446066386, 0.1104262229770422)],
        scores={"exact GP": (0.8952, 0.6612, 1.3121, 0.4802,
                             (0.563, 0.86, 0.92, 0.94)),
                "independent": (0.8943, 0.6453, 1.3640, 0.4735,
                                (0.527, 0.767, 0.88, 0.927)),
                "joint L=2": (0.9558, 0.7102, 1.4364, 0.5195,
                              (0.527, 0.783, 0.883, 0.937)),
                "joint L=3": (0.9439, 0.7020, 1.4255, 0.5132,
                              (0.52, 0.767, 0.883, 0.927))},
        lmls={"independent": -844.7371477451552, "joint L=2":
              -712.7507528129282, "joint L=3": -690.7715524808351}),
    "fine": dict(
        ranges=[[0.4999190910319148, 0.15297496747854608],
                [2.8597475249907647, 1.1829514418967464]],
        mixing=[[1.0677838494489509, -0.1275210623072546],
                [0.8169710737250001, -0.6263521868483479],
                [0.8051802117699969, -0.304313335108911]],
        noise=[0.10544458993292904, 0.055798826380769356,
               0.3746478379345038],
        lml=-666.7433625365032,
        exact=[([0.7471711949125236, 0.17389622802488106],
                0.9341851504757657, 0.15478672781667008),
               ([1.1447892829863728, 0.22573949044231384],
                0.9253740142593458, 0.07898962079763146),
               ([0.28787915745981774, 0.4008325274094852],
                0.8962721818343425, 0.11069575756967982)],
        scores={"exact GP": (0.8955, 0.6616, 1.3132, 0.4804,
                             (0.567, 0.863, 0.92, 0.94)),
                "independent": (0.8951, 0.6613, 1.3122, 0.4802,
                                (0.563, 0.86, 0.92, 0.94)),
                "joint L=2": (0.9261, 0.6616, 1.3388, 0.4894,
                              (0.587, 0.873, 0.93, 0.953))},
        lmls={"independent": -820.3344099992071,
              "joint L=2": -666.7433625365032}),
}[GRID]
lines = []


def say(text=""):
    print(text, flush=True)
    lines.append(text)


def load():
    folder = os.path.join(root, "geoml", "sample_data")
    train = pd.read_csv(os.path.join(folder, "jura_train.csv"))
    val = pd.read_csv(os.path.join(folder, "jura_val.csv"))
    log_train = np.log(train[METALS].values)
    mu, sd = log_train.mean(axis=0), log_train.std(axis=0)
    xy = ["Xloc", "Yloc"]
    both = np.vstack([train[xy].values, val[xy].values])
    extent = np.stack([both.min(axis=0), both.max(axis=0)])
    return (train, val, mu, sd, (np.log(val[METALS].values) - mu) / sd,
            extent)


train, val, MU, SD, VAL_Z, EXTENT = load()
X_VAL = val[["Xloc", "Yloc"]].values


def node():
    return gridded.GP(gridded.Coordinates([SPACING, SPACING], extent=EXTENT),
                      kernel=geoml.kernels.Matern32())


def options():
    return geoml.models._ModelOptions(verbose=False)


def standardizing(columns):
    # Log -> ZScore, the ZScore set to the training log moments after
    # initialization, so the warped values are the research's units
    return geoml.warping.ChainedWarping(
        geoml.warping.Log(len(columns)), geoml.warping.ZScore(len(columns)))


def set_standardization(likelihood, columns):
    zscore = likelihood.warping.warpings[1]
    zscore.parameters["mean"].set_value(MU[columns])
    zscore.parameters["std"].set_value(SD[columns])


def point_data(frame, vector=True):
    data = geoml.data.PointData(frame, coordinates=["Xloc", "Yloc"])
    if vector:
        data.add_vector_variable("Metals", METALS, frame[METALS].values)
    else:
        for metal in METALS:
            data.add_continuous_variable(metal, frame[metal].values)
    return data


def joint_model(n_latent=2, warping=None):
    geoml.set_seed(SEED)
    members = [node() for _ in range(n_latent)]
    leaf = gridded.Linear(gridded.Concatenate(*members), size=3)
    likelihood = geoml.likelihood.Gaussian(warping or standardizing(METALS))
    model = gridded.GriddedVGP(point_data(train), {"Metals": likelihood},
                               leaf, options=options())
    if warping is None:
        set_standardization(likelihood, [0, 1, 2])
    return model, members, leaf, likelihood


def scores(mean, variance):
    """Gaussian predictive scores per metal, then their mean."""
    z = VAL_Z
    sd = np.sqrt(variance)
    u = (z - mean) / sd
    nlpd = 0.5 * np.log(2 * np.pi * variance) + 0.5 * u ** 2
    crps = sd * (u * (2 * ndtr(u) - 1) + 2 * np.exp(-0.5 * u ** 2)
                 / np.sqrt(2 * np.pi) - 1 / np.sqrt(np.pi))
    cover = [np.mean(np.abs(u) <= ndtri(0.5 * (1 + lv)), axis=0)
             for lv in LEVELS]
    per_metal = (np.sqrt(np.mean((z - mean) ** 2, axis=0)),
                 np.mean(np.abs(z - mean), axis=0), nlpd.mean(axis=0),
                 crps.mean(axis=0))
    return tuple(float(np.mean(s)) for s in per_metal) \
        + (tuple(float(np.mean(c)) for c in cover),)


def sample_scores(samples):
    """The same from samples ``[n, metal, S]``: the mean's errors, the
    energy form of the CRPS, the central sample intervals, and the NLPD of
    the samples' moments."""
    z = VAL_Z
    mean, variance = samples.mean(axis=2), samples.var(axis=2)
    nlpd = 0.5 * np.log(2 * np.pi * variance) \
        + 0.5 * (z - mean) ** 2 / variance
    half = samples.shape[2] // 2
    crps = np.mean(np.abs(samples - z[:, :, None]), axis=2) \
        - 0.5 * np.mean(np.abs(samples[:, :, :half]
                               - samples[:, :, half:2 * half]), axis=2)
    cover = []
    for lv in LEVELS:
        lo, hi = np.quantile(samples, [0.5 - lv / 2, 0.5 + lv / 2], axis=2)
        cover.append(float(np.mean((z >= lo) & (z <= hi))))
    return (float(np.mean(np.sqrt(np.mean((z - mean) ** 2, axis=0)))),
            float(np.mean(np.abs(z - mean))), float(np.mean(nlpd)),
            float(np.mean(crps)), tuple(cover))


def row(name, s, lml, seconds="", evaluations=""):
    say("| %s | %.4f | %.4f | %.4f | %.4f | %s | %s | %s | %s |" % (
        name, s[0], s[1], s[2], s[3], " ".join("%.3f" % c for c in s[4]),
        "%.2f" % lml if lml is not None else "", evaluations,
        "%.1f" % seconds if seconds != "" else ""))


def research_row(name):
    s = RESEARCH["scores"][name]
    lml = RESEARCH["lmls"].get(name)
    row("research: " + name, s, lml)


def warped_predictive(model, n_sim=0):
    """The predictive in the warped units at the validation points: the
    latent moments and the noise, and the realizations."""
    state, inputs = model._prediction(n_sim)
    mean, variance, realizations, _ = model._predict_rows(state, X_VAL,
                                                          inputs)
    noise = np.concatenate([np.ravel(lik.parameters["noise"].get_value())
                            for lik in model.likelihoods])
    return np.asarray(mean, float), np.asarray(variance, float) + noise, \
        np.asarray(realizations, float), noise


def train_model(model, evaluations):
    start = time.perf_counter()
    model.train(evaluations=evaluations, epochs=SEARCHES)
    return time.perf_counter() - start


def matern32(a, b, ranges):
    d = np.sqrt((((a[:, None, :] - b[None, :, :]) / ranges) ** 2).sum(-1))
    return (1.0 + 5.0 * d) * np.exp(-5.0 * d)


say("## E10%s on Jura's Cr, Ni, Zn: grid spacing %.2f km (%s)"
    % ("" if GRID == "coarse" else "b", SPACING, LABEL))
say()
say("| arm | RMSE | MAE | NLPD | CRPS | coverage 50/80/90/95 | LML | "
    "evaluations | s |")
say("|---|---|---|---|---|---|---|---|---|")

# ---- check: the research's joint fit ---------------------------------------
model, members, leaf, likelihood = joint_model()
for member, ranges in zip(members, RESEARCH["ranges"]):
    member.parameters["ranges"].set_limits(np.full(2, 1e-3),
                                           np.full(2, 1e3))
    member.parameters["ranges"].set_value(ranges)
leaf.parameters["weights"].set_value(np.asarray(RESEARCH["mixing"]).T)
likelihood.parameters["noise"].set_value(
    np.asarray(RESEARCH["noise"]).reshape(1, 3, 1))
model._set_means(np.zeros(3))
y_warped, jacobian = model._measurements()
out = gridded.posterior.gaussian_marginal(
    model._link(), y_warped, model._noise(), [1, 2], mean=np.zeros(3))
mean, variance, _, _ = warped_predictive(model)
say("grid %s per latent, %d sites" % (members[0].grid.shape,
                                      len(model._site_location)))
row("check: joint L=2 at the research's fit", scores(mean, variance),
    out.value)
research_row("joint L=2")

# ---- exact GP per metal, at the research's fit -----------------------------
x_train = train[["Xloc", "Yloc"]].values
z_train = (np.log(train[METALS].values) - MU) / SD
means, variances, lml = [], [], 0.0
for o, (ranges, amplitude, noise) in enumerate(RESEARCH["exact"]):
    k = amplitude ** 2 * matern32(x_train, x_train, np.asarray(ranges))
    c = k + noise * np.eye(len(x_train))
    ks = amplitude ** 2 * matern32(X_VAL, x_train, np.asarray(ranges))
    # the research's prior mean: the observed mean, zero here
    means.append(ks @ np.linalg.solve(c, z_train[:, o]))
    variances.append(amplitude ** 2 + noise
                     - np.einsum("ij,ji->i", ks, np.linalg.solve(c, ks.T)))
    _, logdet = np.linalg.slogdet(c)
    lml += -0.5 * (z_train[:, o] @ np.linalg.solve(c, z_train[:, o])
                   + logdet + len(x_train) * np.log(2 * np.pi))
row("exact GP at the research's fit", scores(np.stack(means, axis=1),
                                             np.stack(variances, axis=1)),
    lml)
research_row("exact GP")

# ---- joint L=2, searched -----------------------------------------------------
model, members, leaf, likelihood = joint_model()
seconds = train_model(model, EVALUATIONS["joint"])
value, _ = model.log_likelihood()
_, jacobian = model._measurements()
mean, variance, _, _ = warped_predictive(model)
row("joint L=2", scores(mean, variance), value - jacobian, seconds,
    SEARCHES * EVALUATIONS["joint"])
research_row("joint L=2")
say("  ranges %s; weights %s; noise %s" % (
    [np.round(m.parameters["ranges"].get_value(), 3).tolist()
     for m in members], np.round(leaf.mixing, 3).tolist(),
    np.round(np.ravel(likelihood.parameters["noise"].get_value()),
             3).tolist()))

# ---- independent nodes -------------------------------------------------------
means, variances, total, seconds = [], [], 0.0, 0.0
for o, metal in enumerate(METALS):
    geoml.set_seed(SEED)
    single_likelihood = geoml.likelihood.Gaussian(standardizing([metal]))
    single = gridded.GriddedVGP(point_data(train, vector=False),
                                {metal: single_likelihood}, node(),
                                options=options())
    set_standardization(single_likelihood, [o])
    seconds += train_model(single, EVALUATIONS["independent"])
    value, _ = single.log_likelihood()
    _, jacobian = single._measurements()
    total += value - jacobian
    m, v, _, _ = warped_predictive(single)
    means.append(m[:, 0])
    variances.append(v[:, 0])
row("independent", scores(np.stack(means, axis=1),
                          np.stack(variances, axis=1)), total, seconds,
    3 * SEARCHES * EVALUATIONS["independent"])
research_row("independent")

# ---- whitened L=3 -----------------------------------------------------------
warping = geoml.warping.ChainedWarping(
    geoml.warping.Log(3), geoml.warping.PCA(3), geoml.warping.ZScore(3))
model, members, leaf, likelihood = joint_model(3, warping)
seconds = train_model(model, EVALUATIONS["whitened"])
value, _ = model.log_likelihood()
mean, variance, realizations, noise = warped_predictive(model, n_sim=2000)
rng = np.random.default_rng(SEED)
samples = realizations + np.sqrt(noise)[None, :, None] \
    * rng.standard_normal(realizations.shape)
n, o, s = samples.shape
flat = np.transpose(samples, [0, 2, 1]).reshape(-1, o)
data_units = np.asarray(likelihood.warping.backward(tf.constant(flat)))
standardized = ((np.log(data_units) - MU) / SD).reshape(n, s, o)
row("whitened L=3 (samples)",
    sample_scores(np.transpose(standardized, [0, 2, 1])), None, seconds,
    SEARCHES * EVALUATIONS["whitened"])
if "joint L=3" in RESEARCH["scores"]:
    research_row("joint L=3")

say()
say("LML: the log marginal likelihood of the standardized log values, the "
    "warping's Jacobian taken off (the whitened arm's is in other units and "
    "not shown).")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
