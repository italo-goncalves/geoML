"""How many hidden realizations a deep gridded network needs, 2026-10-25
(`docs/gridded-gp.md`, stage 5).

Usage: python docs/benchmarks/gridded_realizations.py [cpu|gpu]

E11's deep model (the folded band, `gridded_stage5.py`) at the research's
fitted hyperparameters, its sites from the prior by an E-step of 30
sweeps, with ``S`` = 2, 4, 8 and 16 realizations of the hidden node and
three seeds each: the held-out scores and the bound against ``S`` and
against the seeds' spread, and what ``S`` costs -- a sweep, one evaluation
of the bound (what a search pays per candidate), and the process's peak
memory. Each run is a process of its own, so the peaks are its own.

Results go to `docs/benchmarks/figures/gridded_realizations_<label>.txt`.
"""
import json
import os
import resource
import subprocess
import sys
import time

LABEL = sys.argv[1] if len(sys.argv) > 1 else "cpu"
here = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(here, "figures", "gridded_realizations_%s.txt" % LABEL)
DRAWS = (2, 4, 8, 16)
SEEDS = (1, 2, 3)
SWEEPS = 30


def run(n_sim, seed):
    """One run, in this process: the scores, the bound and the costs."""
    if LABEL != "gpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.argv = [sys.argv[0], LABEL]
    source = open(os.path.join(here, "gridded_stage5.py"),
                  encoding="utf-8").read()
    # the gate's data, scores and builders, without its arms
    gate = {"__file__": os.path.join(here, "gridded_stage5.py"),
            "__name__": "gate"}
    exec(compile(source[:source.index('say("## E11')], "gate", "exec"),
         gate)
    np = gate["np"]
    model, leaf, hidden, likelihood = gate["build"](deep=True)
    # the seed every draw is keyed by: the realizations, their features
    # and the site noise
    model.options.seed = 1000 + seed
    model.n_realizations = n_sim
    plain = gate["PLAIN"]
    hidden.parameters["ranges"].set_value(plain["hidden"])
    leaf.parameters["ranges"].set_value(plain["leaf"])
    leaf.parameters["amplitude"].set_value(plain["amplitude"])
    likelihood.parameters["noise"].set_value(np.full([1, 1, 1],
                                                     plain["noise"]))
    model._set_means(np.array([float(gate["ds"].y.mean())]))
    start = time.perf_counter()
    model.e_step(sweeps=SWEEPS)
    per_sweep = (time.perf_counter() - start) / SWEEPS
    model.log_likelihood()
    start = time.perf_counter()
    bound, _ = model.log_likelihood()
    evaluation = time.perf_counter() - start
    s = gate["scores"](*gate["predictive"](model, likelihood))
    return dict(n_sim=n_sim, seed=seed, bound=bound, sweep=per_sweep,
                evaluation=evaluation, rmse=s["rmse"], nlpd=s["nlpd"],
                crps=s["crps"], cov90=s["cov90"],
                rows=len(model._site_location) * n_sim,
                peak_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / 1024.0)


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "child":
    print("RESULT " + json.dumps(run(int(sys.argv[3]), int(sys.argv[4]))),
          flush=True)
    sys.exit(0)

lines = []


def say(text=""):
    print(text, flush=True)
    lines.append(text)


results = []
for n_sim in DRAWS:
    for seed in SEEDS:
        out = subprocess.run([sys.executable, __file__, LABEL, "child",
                              str(n_sim), str(seed)], capture_output=True,
                             text=True, env=os.environ)
        line = [x for x in out.stdout.splitlines()
                if x.startswith("RESULT ")]
        if not line:
            raise RuntimeError(out.stderr[-3000:])
        results.append(json.loads(line[0][7:]))
        print(results[-1], flush=True)

say("## Hidden realizations on E11 at the research's fit (%s)" % LABEL)
say()
say("| S | leaf rows | RMSE | NLPD | CRPS | cov 90 | bound | sweep s | "
    "bound s | peak MB |")
say("|---|---|---|---|---|---|---|---|---|---|")
for n_sim in DRAWS:
    rs = [r for r in results if r["n_sim"] == n_sim]

    def cell(key, fmt):
        v = [r[key] for r in rs]
        return (fmt + " ± " + fmt) % (sum(v) / len(v),
                                     (max(v) - min(v)) / 2.0)

    say("| %d | %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
        n_sim, rs[0]["rows"], cell("rmse", "%.4f"), cell("nlpd", "%.3f"),
        cell("crps", "%.4f"), cell("cov90", "%.2f"), cell("bound", "%.1f"),
        cell("sweep", "%.2f"), cell("evaluation", "%.2f"),
        cell("peak_mb", "%.0f")))
say()
say("Mean ± half the range over seeds %s; E-step of %d sweeps from the "
    "prior." % (list(SEEDS), SWEEPS))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
