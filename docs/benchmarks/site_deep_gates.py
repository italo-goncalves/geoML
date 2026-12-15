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
"""The heavy gates of step V3 of docs/subset-conditioning.md.

Run from the repository root, on the CPU, one part at a time:

    python docs/benchmarks/site_deep_gates.py v0g        # design record's V0g, N = 300
    python docs/benchmarks/site_deep_gates.py large      # Gaussian and Matern child, N = 1024
    python docs/benchmarks/site_deep_gates.py vgp        # against VGPNetwork, N = 300
    python docs/benchmarks/site_deep_gates.py marginals  # the parent's marginals alone
    python docs/benchmarks/site_deep_gates.py rules      # rule S against the dense optimum
    python docs/benchmarks/site_deep_gates.py time one   # one layer, N = 1024
    python docs/benchmarks/site_deep_gates.py time two   # two layers, N = 1024
    python docs/benchmarks/site_deep_gates.py probe OUT.npz   # the one-layer outputs

The problems, the dense references and the model builders are those of
`geoml/test/test_site_deep.py`, whose fast tests this extends to full size.
`probe` writes every number a one-layer `SiteVGP`, `NearestGP` and `GP`
produce; run from a checkout of the commit before the change and from the
working tree, the two files are compared with `numpy.array_equal`. The
numbers it prints are what the design record quotes.
"""
import ctypes
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, ".")     # the checkout, not an installed geoml

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import optimize

import geoml
import geoml.kernels as kr
import geoml.likelihood as lk
import geoml.models as md
import geoml.latent.sites as sites
import geoml.site_models as sm
from geoml.test import test_site_deep as T
from geoml.test.test_site_fit import (
    dense_cvi, dense_q, dense_elbo, probit_terms)

CPUS = os.cpu_count()


def _stamp():
    return "threads: %s logical cpus, tensorflow intra-op %s" % (
        CPUS, tf.config.threading.get_intra_op_parallelism_threads() or
        "default (all)")


def peak_megabytes():
    """The process's peak working set (Windows), in megabytes."""
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]
    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    kernel, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    if not psapi.GetProcessMemoryInfo(
            kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise OSError("GetProcessMemoryInfo failed")
    return counters.PeakWorkingSetSize / 2 ** 20


def _cell(problem, n_near, n_predict, reference, tag):
    """Fit and predict one problem; RMS z and the smallest variance ratio
    of the latent mean against the dense reference at the test points, at
    `n_predict` and at half of it."""
    model = T.deep_model(problem, n_near=n_near, n_near_predict=n_predict)
    started = time.time()
    converged = model.train_sites(max_sweeps=400, tolerance=1e-8)
    fit = time.time() - started
    row = {}
    for k in (n_predict // 2, n_predict):
        where = geoml.data.PointData(pd.DataFrame(
            {"X": problem["xt"][:, 0], "Y": problem["xt"][:, 1]}),
            ["X", "Y"])
        model.predict(where, n_near=k)
        slope = np.sqrt(problem["sill"])
        v = where.variables["B"]
        answer = (v.latent_mean.values.to_numpy() * slope,
                  v.latent_variance.values.to_numpy() * slope ** 2)
        row[k] = (T.rms_z((reference["mean"], reference["var"]), answer),
                  float((answer[1] / reference["var"]).min()))
    print("%-34s %3d sweeps%s %5.1f s | predict %3d: RMS z %.4f ratio %.3f | "
          "predict %3d: RMS z %.4f ratio %.3f" % (
              tag, len(model.site_log), "" if converged else " (NOT converged)",
              fit, n_predict // 2, *row[n_predict // 2], n_predict,
              *row[n_predict]), flush=True)
    return row[n_predict][0]


def part_v0g():
    """The design record's V0g: N = 300, fit 32 / predict 64 (and 32 and
    128), Gaussian and Matern-3/2 children, sill 1 and 4, two truths; and
    the instrument check, N = 60 with every datum a neighbour."""
    print("v0g", _stamp(), flush=True)
    worst = {}
    case = 0
    for kname in ("gaussian", "matern32"):
        for sill in (1.0, 4.0):
            for truth in (0, 1):
                problem = T.deep_problem(kname, sill, 300, truth, case=case,
                                         n_test=300)
                case += 1
                reference = T.dense_deep(problem)
                z = _cell(problem, 32, 64, reference,
                          "%s sill %g truth %d" % (kname, sill, truth))
                worst[kname] = max(worst.get(kname, 0.0), z)
    print("v0g worst RMS z at predict 64:", worst, flush=True)


def part_large():
    """The new gate of V3: N = 1024, fit 64 / predict 128 against the dense
    expected-kernel model, 128 test points; the Gaussian kernel (the one
    raw nearest data fail) and Matern-3/2, sill 1 and 4, two truths."""
    print("large", _stamp(), flush=True)
    worst = {}
    case = 20
    for kname in ("gaussian", "matern32"):
        for sill in (1.0, 4.0):
            for truth in (0, 1):
                problem = T.deep_problem(kname, sill, 1024, truth, case=case,
                                         n_test=128)
                case += 1
                reference = T.dense_deep(problem)
                z = _cell(problem, 64, 128, reference,
                          "N=1024 %s sill %g truth %d" % (kname, sill, truth))
                worst[kname] = max(worst.get(kname, 0.0), z)
    print("large worst RMS z at predict 128:", worst, flush=True)


def part_vgp():
    """Against the two-layer `VGPNetwork` (joint propagation, inducing
    points at all 300 data, the parent held at its own data's posterior):
    the site model at fit 32 / predict 64, with the network's second
    moment of an uncertain input on (its default) and off, at the parent
    noise sd 0.3 of V0g and at 0.1."""
    print("vgp", _stamp(), flush=True)
    for noise in (0.3, 0.1):
        problem = T.deep_problem("gaussian", 1.0, 300, 0, case=7, n_test=60,
                                 noise=noise)
        dense = T.dense_deep(problem)
        model = T.deep_model(problem, n_near=32, n_near_predict=64)
        model.train_sites(max_sweeps=400, tolerance=1e-9)
        site = T.predict_latent(model, problem["xt"])
        for second in (True, False):
            started = time.time()
            net = T._vgp_network(problem, second)
            print("parent noise sd %.1f, second moment %-5s: network vs "
                  "dense expected-kernel model RMS z %.4f; site (32/64) vs "
                  "network RMS z %.4f; network variance ratio to dense "
                  "%.2f to %.2f (%.0f s)" % (
                      noise, second, T.rms_z(net, (dense["mean"],
                                                   dense["var"])),
                      T.rms_z(net, site),
                      (dense["var"] / net[1]).min(),
                      (dense["var"] / net[1]).max(),
                      time.time() - started), flush=True)


def part_marginals():
    """The parent's marginals alone (`E[k]` of a pair with no covariance
    between the two values) at fit 32 / predict 64, N = 300, against the
    dense expected-kernel model on the joint law."""
    print("marginals", _stamp(), flush=True)
    real = sites.parent_law

    def marginals(*args, **kwargs):
        mean, cov = real(*args, **kwargs)
        return mean, tf.linalg.diag(tf.linalg.diag_part(cov))
    for kname in ("gaussian", "matern32"):
        problem = T.deep_problem(kname, 1.0, 300, 0, case=7, n_test=300)
        reference = T.dense_deep(problem)
        for label, law in (("joint", real), ("marginals", marginals)):
            sites.parent_law = law
            try:
                _cell(problem, 32, 64, reference, "%s %s" % (kname, label))
            finally:
                sites.parent_law = real


def part_rules():
    """Rule S with the expected kernel: the fitted range and sill of the
    child against the maximum of the dense bound of the same closure
    (parent law held), N = 300, Matern-3/2, from 0.5 and 2 times the
    truth, at fit 32 and 64."""
    print("rules", _stamp(), flush=True)
    problem = T.deep_problem("matern32", 1.0, 300, 0, case=7, n_test=60)
    n = 300
    a = np.concatenate([problem["x"], problem["xt"]])
    mean, cov = T.parent_dense(problem)
    y = problem["y"]

    def bound(p):
        rho, sill = np.exp(p)
        gram = T.expected_gram_np("matern32", a, mean, cov, rho)[:n, :n] * sill
        gram[np.diag_indices_from(gram)] += 1e-9 * sill

        def targets(m, v):
            return probit_terms(m, v, y)[1:]
        lam, eta, _ = dense_cvi(gram, targets, 1e-8)
        return -dense_elbo(gram, y, lam, eta)
    best = optimize.minimize(bound, np.log([1.0, 1.0]), method="Nelder-Mead",
                             options=dict(xatol=1e-3, fatol=1e-6))
    print("dense optimum: range %.3f, sill %.3f, bound %.2f" % (
        *np.exp(best.x), -best.fun), flush=True)
    for n_near in (32, 64):
        for start in (0.5, 2.0):
            model = T.deep_model(problem, n_near=n_near,
                                 n_near_predict=2 * n_near, rho=start,
                                 free=True)
            model.likelihoods[0].parameters["slope"].set_value(
                np.sqrt(start))
            started = time.time()
            model.train_full()
            rho = float(model.leaves[0].parameters["ranges"].get_value()
                        .numpy().ravel()[0])
            sill = float(model.likelihoods[0].parameters["slope"]
                         .get_value().numpy()) ** 2
            print("fit %2d from %.1fx: range %.3f (%+.1f%%), sill %.3f "
                  "(%+.1f%%), dense bound at it %.2f, %d cycles, %.0f s" % (
                      n_near, start, rho,
                      100 * (rho / np.exp(best.x[0]) - 1), sill,
                      100 * (sill / np.exp(best.x[1]) - 1),
                      -bound(np.log([rho, sill])), len(model.training_log),
                      time.time() - started), flush=True)


def _one_layer(problem, n_near, n_predict):
    """A one-layer probit `SiteVGP` on the problem's data and labels."""
    data = T.deep_data(problem)
    geoml.set_seed(3)
    leaf = sites.SiteGP(sites.SiteInput(data), kernel=kr.Matern32(),
                        isotropic=True, fix_range=True)
    leaf.parameters["ranges"].set_value(np.full([1, 1, 1], 1.0))
    likelihood = lk.Bernoulli()
    likelihood.parameters["shift"].fix()
    likelihood.parameters["slope"].fix()
    return sm.SiteVGP(data, "B", likelihood, leaf, n_near=n_near,
                      n_near_predict=n_predict,
                      options=md.GPOptions(verbose=False))


def part_time(layers):
    """Seconds per full sweep, per prediction of 1000 rows and per M-step
    (3 L-BFGS-B iterations) at N = 1024 (fit 64 / predict 128, Gaussian
    child), each repeated, medians; the process's peak working set; and, in
    two layers, the number of sweeps to converge. Every stage prints as it
    ends."""
    print("time", layers, _stamp(), flush=True)
    problem = T.deep_problem("gaussian", 1.0, 1024, 0, case=30, n_test=1000)
    if layers == "one":
        model = _one_layer(problem, 64, 128)
    else:
        model = T.deep_model(problem, n_near=64, n_near_predict=128,
                             free=True)
    model.train_sites(max_sweeps=1)                       # traces
    sweeps = []
    for _ in range(5):
        started = time.time()
        model.train_sites(max_sweeps=1, tolerance=-1.0)
        sweeps.append(time.time() - started)
    print("sweep %.3f s (%s), %.0f microseconds a datum; peak %.0f MB" % (
        np.median(sweeps), ", ".join("%.3f" % v for v in sweeps),
        1e6 * np.median(sweeps) / 1024, peak_megabytes()), flush=True)
    started = time.time()
    model.refit_sites()
    converged = model.train_sites(max_sweeps=200, tolerance=1e-6)
    print("sites from zero: %d sweeps%s, %.1f s" % (
        len(model.site_log), "" if converged else " (NOT converged)",
        time.time() - started), flush=True)
    places = pd.DataFrame({"X": problem["xt"][:, 0], "Y": problem["xt"][:, 1]})
    predictions = []
    for _ in range(3):
        where = geoml.data.PointData(places.copy(), ["X", "Y"])
        started = time.time()
        model.predict(where, tiles=False)
        predictions.append(time.time() - started)
    print("predict 1000 rows (no tiles) %.2f s (%s); peak %.0f MB" % (
        np.median(predictions), ", ".join("%.2f" % v for v in predictions),
        peak_megabytes()), flush=True)
    if layers == "two":
        model._m_step(1)                                  # traces
        steps = []
        for _ in range(3):
            started = time.time()
            model._m_step(3)
            steps.append(time.time() - started)
        print("M-step of 3 iterations %.1f s (%s); peak %.0f MB" % (
            np.median(steps), ", ".join("%.1f" % v for v in steps),
            peak_megabytes()), flush=True)


def part_probe(out):
    """Every number of a one-layer `SiteVGP` (Gaussian, with and without a
    search ellipsoid; probit, Laplace, Huber), `NearestGP` and `GP`, on
    fixed seeds, saved to `out`: the files of two checkouts are equal to the
    last bit if the change touched none of them."""
    import warnings
    import geoml.transform as tr
    from geoml.data import neighbours
    warnings.simplefilter("ignore")
    res = {}

    def points(n, seed):
        rng = np.random.default_rng(seed)
        df = pd.DataFrame({"X": rng.uniform(0, 100, n),
                           "Y": rng.uniform(0, 100, n)})
        v = np.sin(df.X / 20) + np.cos(df.Y / 25) + 0.2 * rng.normal(size=n)
        data = geoml.data.PointData(df, ["X", "Y"])
        data.add_continuous_variable("V", v.values)
        data.add_binary_variable("B", labels=("pos", "neg"),
                                 measurements=np.where(v.values > 0.2, "pos",
                                                       "neg"))
        return data

    def grab(tag, newdata, name):
        v = newdata.variables[name]
        for f in ("mean", "variance", "latent_mean", "latent_variance",
                  "probability", "prediction", "noise_variance",
                  "average_sim", "dispersion", "unconditioned"):
            try:
                res["%s/%s" % (tag, f)] = getattr(v, f).values.to_numpy(
                ).astype(float)
            except Exception:
                pass
        try:
            res[tag + "/sims"] = np.asarray(v.simulations.to_numpy(),
                                            dtype=float)
        except Exception:
            pass

    def grid():
        return geoml.data.Grid2D(start=[0, 0], n=[23, 17], step=[4, 5])

    def blocks():
        return geoml.data.Blocks2D(start=[0, 0], n=[11, 9], step=[9, 10],
                                   discretization=[2, 2])
    options = md.GPOptions(verbose=False)
    covariance = lambda: kr.Covariance(kr.Matern32(), tr.Isotropic(40.0))
    geoml.set_seed(11)
    model = md.NearestGP(points(80, 3), "V", covariance(), n_near=20,
                         options=options)
    model.train(15)
    res["nearest/log"] = np.array(model.training_log)
    for name, make in (("grid", grid), ("blocks", blocks)):
        where = make()
        model.predict(where, n_sim=4)
        grab("nearest/" + name, where, "V")
    geoml.set_seed(11)
    model = md.GP(points(60, 3), "V", covariance(), options=options)
    model.train(10)
    res["gp/log"] = np.array(model.training_log)
    where = grid()
    model.predict(where, n_sim=3)
    grab("gp/grid", where, "V")
    for tag, search in (
            ("sg", None), ("sgs", neighbours.SearchEllipsoid(
                60.0, min_data=2, max_per_octant=4))):
        geoml.set_seed(11)
        data = points(120, 5)
        leaf = sites.SiteGP(sites.SiteInput(data, tr.Isotropic(40.0)),
                            kernel=kr.Matern32(), fix_range=True)
        model = sm.SiteVGP(data, "V", lk.Gaussian(), leaf, n_near=16,
                           n_near_predict=24, search=search, options=options)
        model.train_full(12)
        res[tag + "/log"] = np.array(model.training_log)
        for name, make in (("grid", grid), ("blocks", blocks)):
            where = make()
            model.predict(where, n_sim=4)
            grab("%s/%s" % (tag, name), where, "V")
    for tag, likelihood, variable in (("sp", lk.Bernoulli(), "B"),
                                      ("sl", lk.Laplace(), "V"),
                                      ("sh", lk.Huber(), "V")):
        geoml.set_seed(11)
        data = points(120, 5)
        leaf = sites.SiteGP(sites.SiteInput(data, tr.Isotropic(40.0)),
                            kernel=kr.Matern32(), fix_range=True)
        model = sm.SiteVGP(data, variable, likelihood, leaf, n_near=16,
                           n_near_predict=24, options=options)
        if tag == "sp":
            model.train_full(3)
        else:
            model.train_sites(60)
        res[tag + "/lam"], res[tag + "/eta"] = model.sites()
        res[tag + "/log"] = np.array(model.training_log)
        for name, make in (("grid", grid), ("blocks", blocks)):
            where = make()
            model.predict(where, n_sim=3 if tag == "sp" else 5)
            grab("%s/%s" % (tag, name), where, variable)
    np.savez(out, **res)
    print("probe: %d arrays written to %s" % (len(res), out), flush=True)


if __name__ == "__main__":
    assert os.path.abspath(geoml.__file__).startswith(
        os.path.abspath(os.getcwd())), geoml.__file__
    part, rest = sys.argv[1], sys.argv[2:]
    globals()["part_" + part](*rest)
