"""Whether ``S`` copies of one walk are one model, 2026-10-26
(`docs/gridded-gp.md`, stage 6): they are, to float32 rounding.

Usage: python docs/benchmarks/gridded_walk_copies.py e11|vein [terms|trajectory|repeat]

``terms`` trains the walk of `gridded_walk_realizations.py` briefly at one
realization, then reads the model at those parameters and sites at ``S`` =
1 and 4: every term of the bound, the leaf's marginals, the posterior's
route (dense or iterative) and one E-step sweep from the same sites. In
exact arithmetic all of them agree. ``trajectory`` runs the search from
the same start at ``S`` = 1 and 4 and prints where their proposals and
objectives part; ``repeat`` does so at one realization twice.
"""
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
MODE = sys.argv[2] if len(sys.argv) > 2 else "terms"
sys.argv = [sys.argv[0], sys.argv[1], "1", "0"]
source = open(os.path.join(here, "gridded_walk_realizations.py"),
              encoding="utf-8").read()
# the realization benchmark up to its entry point, its run() made to hand
# the model back before training
source = source[:source.index('if sys.argv[1] == "summary"')]
source = source.replace("    model.n_realizations = n_sim\n",
                        "    model.n_realizations = n_sim\n"
                        "    return model, walk, likelihood\n")
exec(compile(source, "realizations", "exec"))

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

case = sys.argv[1]
if MODE in ("trajectory", "repeat"):
    # the same construction trained at S = 1 and 4: where the searches part
    logs = {}
    for n_sim in ((1, 4) if MODE == "trajectory" else (1, 1)):
        model, walk, likelihood = run(case, n_sim, 0)  # noqa: F821
        model.e_step()
        sweeps = dict(model.e_step_log[-1])
        bound = float(model.log_likelihood()[0])
        thetas = []
        setter = model._set_theta

        def recording(theta, setter=setter, thetas=thetas):
            thetas.append(np.array(theta, float))
            setter(theta)
        model._set_theta = recording
        model._search(30, 5, lambda *a, **k: None, 0, warn=False)
        model._set_theta = setter
        if MODE == "repeat" and len(logs) == 1:
            # the second proposal again, three times, at the sites the
            # search started from
            first = thetas[1]
            restore_sites = [np.array(p.get_value())
                             for p in model._all_parameters]
            values = []
            for _ in range(3):
                setter(first)
                values.append(model._elbo([model.options.seed, 1])[0])
                fold = model._folds()
            print("the second proposal, evaluated three times:", values,
                  "folds:", fold)
        logs.setdefault("thetas", []).append(np.array(thetas))
        logs[len([k for k in logs if k != "thetas"])] = (sweeps, bound, np.array(model.training_log),
                       walk.amplitude)
    print("case", case)
    thetas = logs.pop("thetas")
    n = min(len(t) for t in thetas)
    print("proposals identical up to:", [int(np.max(np.abs(
        thetas[0][i] - thetas[1][i])) < 1e-12) for i in range(n)])
    for n_sim, (sweeps, bound, _, amp) in logs.items():
        print("run %d first E-step %s bound after it %.6f amp after the "
              "search %.4f" % (n_sim, sweeps, bound, amp))
    a, b = logs[0][2], logs[1][2]
    gap = np.abs(a - b)
    print("evaluation | first | second | gap")
    for i in range(len(a)):
        print("%2d %.5f %.5f %.2g" % (i, a[i], b[i], gap[i]))
    sys.exit()
model, walk, likelihood = run(case, 1, 0)  # noqa: F821
model.train(evaluations=30, epochs=1)
saved = [np.array(p.get_value()) for p in model._all_parameters]


def restore():
    for p, v in zip(model._all_parameters, saved):
        p.set_value(v)


def terms(n_sim):
    restore()
    model.n_realizations = n_sim
    y, jacobian = model._measurements()
    _, hidden, inputs = model._forward()
    leaf = model._leaf_unit(inputs)
    posterior = leaf.posterior
    sb = posterior.sqrt_beta
    location = leaf.beta * leaf.ytilde
    solved, _ = posterior.solve((sb * leaf.ytilde)[:, None])
    link = leaf.link
    image = sb * link.apply(link.prior_matvec(link.apply_transpose(
        location)))
    half_fit = 0.5 * float(tf.reduce_sum(solved[:, 0] * image))
    log_det = posterior.log_determinant([model.options.seed, 0])
    mean, variance = model._marginals(leaf)
    beta = np.asarray(leaf.beta, float)
    sites = float(np.sum(np.asarray(location, float) * mean
                         - 0.5 * beta * (mean ** 2 + variance)))
    repeats = link.n_rows // len(y)
    expected = model._expected(
        y, mean + np.tile(model._means()[model._site_output], repeats),
        variance, np.asarray(leaf.residual, float))
    hidden_bounds = [model._unit_bound(u, [model.options.seed, 0])[0]
                     for columns in hidden.values() for u, _, _ in columns]
    out = dict(
        rows=link.n_rows, dense=bool(posterior.dense),
        log_det=float(log_det.value), log_det_se=float(log_det.standard_error),
        half_fit=half_fit, sites=sites,
        expected=float(np.sum(expected)) / repeats,
        hidden=hidden_bounds, jacobian=float(jacobian),
        elbo=float(model.log_likelihood()[0]),
        mean=mean.reshape(repeats, -1), variance=variance.reshape(repeats, -1),
        residual=np.asarray(leaf.residual, float).reshape(repeats, -1))
    restore()
    model.n_realizations = n_sim
    model.e_step(sweeps=1, refresh=False)
    out["site_location"] = np.asarray(
        model.parameters["site_location"].get_value(), float)
    out["site_precision"] = np.asarray(
        model.parameters["site_precision"].get_value(), float)
    out["after"] = [np.array(p.get_value(), float)
                    for p in model._all_parameters]
    return out


one, four = terms(1), terms(4)
print("case", case)
for key in ("rows", "dense", "log_det", "log_det_se", "half_fit", "sites",
            "expected", "hidden", "jacobian", "elbo"):
    print("%-12s S=1 %-28s S=4 %s" % (key, one[key], four[key]))
for key in ("mean", "variance", "residual"):
    a, b = one[key][0], four[key]
    print("%-12s max |S4 - S1| %.3g, spread across the four copies %.3g, "
          "scale %.3g" % (key, np.max(np.abs(b - a[None])),
                          np.max(np.ptp(b, axis=0)), np.max(np.abs(a))))
for key in ("site_location", "site_precision"):
    a, b = one[key], four[key]
    print("%-14s after one sweep: max |S4 - S1| %.3g (scale %.3g)"
          % (key, np.max(np.abs(b - a)), np.max(np.abs(a))))
worst = max(((np.max(np.abs(a - b)) / max(np.max(np.abs(a)), 1e-30), i)
             for i, (a, b) in enumerate(zip(one["after"], four["after"]))
             if a.size), default=(0, -1))
print("largest relative parameter change between the sweeps: %.3g (%s)"
      % (worst[0], model._all_parameters[worst[1]].__class__.__name__))
