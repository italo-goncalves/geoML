"""The walk with its field's mean walked and its ranges capped, against the
shallow model, over three seeds of each case, 2026-10-26
(`docs/gridded-gp.md`, stage 6).

Usage: python docs/benchmarks/gridded_stage6_seeds.py

Reads `figures/gridded_stage6_remedy_{e11,vein}_mr[_s1,_s2].npz`, written by
``gridded_stage6_maps.py seed <case> mr <k>`` for k = 0, 1, 2 (the model's
seed moved, the data not), and writes each seed's scores, their mean and
their range to `figures/gridded_stage6_seeds_cpu.txt`.
"""
import os

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
FIGURES = os.path.join(here, "figures")
COLUMNS = {"e11": ["RMSE", "RMSE vs f", "NLPD", "CRPS", "cov 90"],
           "vein": ["accuracy", "IoU", "Brier", "log score", "bodies"]}

lines = ["## The walk, mean walked and ranges capped, over three seeds (cpu)"]
for case, names in COLUMNS.items():
    lines += ["", "| arm | seed | " + " | ".join(names) + " | bound | s |",
              "|---" * (len(names) + 4) + "|"]
    rows = {"shallow": [], "walk": []}
    for k in range(3):
        d = np.load(os.path.join(FIGURES, "gridded_stage6_remedy_%s_mr%s.npz"
                                 % (case, "_s%d" % k if k else "")))
        for arm in rows:
            scores = list(d[arm + "/scores"])
            rows[arm].append(scores + [float(d[arm + "/bound"]),
                                       float(d[arm + "/seconds"])])
            lines.append("| %s | %d | " % (arm, k) + " | ".join(
                "%.4f" % v for v in scores) + " | %.1f | %.0f |"
                % (float(d[arm + "/bound"]), float(d[arm + "/seconds"])))
    for arm, values in rows.items():
        values = np.array(values)
        lines.append("| %s | mean (range) | " % arm + " | ".join(
            "%.4f (%.4f-%.4f)" % (m, lo, hi) for m, lo, hi in zip(
                values.mean(0), values.min(0), values.max(0))) + " |")
out = os.path.join(FIGURES, "gridded_stage6_seeds_cpu.txt")
with open(out, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
