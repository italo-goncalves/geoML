# A sweep of the roadmap's small items

2026-12-14 · Status: proposed

## Context

`docs/roadmap.md` is 4 618 lines. Its open sections still hold 22 entries
already marked Done, Superseded or Closed, plus reference notes that are
not work, and about twenty S-sized items that have sat open for weeks. The
user wants one sweep that clears the small items and shrinks the list.

Also, `claude` lacks this morning's reconciliation of the roadmap (`884c614`,
which reached `master` only), so the sweep starts by merging `master` into
`claude`.

## Goal

- **Goal:** clear the roadmap's small items in one branch, with one commit
  for each, and make the open sections hold only open work.
- **Done when:** the open sections (1–8) hold no Done, Superseded or Closed
  entry; each item below is either done, with its entry removed, or
  rewritten with the numbers its measurement gave; the test files covering
  each change pass; `chore/roadmap-sweep` is merged into `claude`, and CI is
  green.
- **Constraints:** the CPU suite remains the gate. Run only the files that
  cover a change; the full suite runs once, at the 0.12.1 release.
  Measurements stay short, with a smoke run first. Internal data (one
  deposit, GeoScape projects) stays out of the repo.
- **Scope, as the user chose:** the roadmap housekeeping, the small fixes,
  and "measure, then decide". Categorical CV scores, the manual's refined
  surface, the `RotatedBlocks3D` geoh5 door and network presets stay on the
  roadmap.
- **Assumptions:** the branch is cut from `claude` after `master` is merged
  into it. The changelog's top section, `0.12.1`, collects the entries.

## Verdict: go

Every item is local to one module or one test file. Each fix has a test
pattern already in the suite: `test_cross_validation.py` for refits,
`test_mixture.py` and `test_measurement_samples.py` for the mixture
quantile, and the warning tests in `test_log_tails.py`. The four
measurements each take minutes on the bundled data or on the folded
section (`docs/benchmarks/fold_regression`, `walk_price.py`). The one risk
is that a measurement turns up a fix bigger than S. In that case the item
is rewritten with the numbers and stays open, as agreed.

## What exists

- **Roadmap:** `docs/roadmap.md` on `master` (open sections 1–8, then
  "Settled by measurement" and "Refused without measuring").
- **`refit="leaves"`:** `models._terminal_gp_nodes` (models.py ~5822)
  treats `GradientConstrainedInput` (`latent/network.py:7931`, a
  `_RootLatentVariable` that carries `alpha_white`/`delta`/`bias`) as a
  stateless root. `_fresh_variational_state` resets whatever nodes it is
  given.
- **The unit check:** `UNITS`/`_divisor` (`data/variables.py:50-70`);
  predict's batch loop at `models.py:~4804`, where each `upd` reaches
  `variables[v].update`; `_MeasurementCheck` is the per-batch pattern to
  copy; `likelihood._warn_tail_reach` is the existing tail warning.
- **The mixture quantile:** `Mixture._measurement_values`
  (`likelihood.py:~2237`), sixty bisections over `(n_nodes, n, size, n_sim)`.
- **GPU tests:** listed in the roadmap's "The suite on a GPU". GPU runs
  launch through `bash -i` and `conda run` (a capped unit sees no GPU).
- **Measurements:**
  - `_input_rule`/`_input_nodes` (`network.py:1323-1341`),
    `_at_input_nodes` (`:4282`), `_conditioned_sums` (`:4851`);
  - `BasicGP._whitened_prior` (`:4455`) and `_pathwise_simulate`;
  - `VGPNetwork._with_xla` (`models.py:2772`);
  - `DrillholeData.get_contacts` and `_merge_runs`
    (`data/drillhole.py:549, 2474`);
  - the folded-section harness in `docs/benchmarks/fold_regression`.

## Plan

0. **Bring `claude` up to date and cut the branch.** Merge `master` into
   `claude`, so `884c614` comes across; cut `chore/roadmap-sweep`.
   — verify: `git merge-base --is-ancestor 884c614 claude`; the roadmap on
   the branch shows the 22 Done marks.

**Housekeeping, one commit**

1. **Gather the closed entries.** Add a `## Done` section after section 8.
   Move every Done, Superseded and Closed entry there, each cut to one or
   two lines: its title, the version, and the changelog or design record
   that holds the story. Move the reference notes too:
   - the censored likelihood's prior art, and the grain-count law, go into
     `docs/censoring-and-em.md`'s references, with a one-line pointer left
     on the roadmap;
   - `latent/network.py` staying out of pyright goes to "Settled by
     measurement".

   Trim the two partly built items to what is left:
   - the heavy-tail warning (built 0.9.3; the safe start remains);
   - `noise_variance` off eight nodes (diagnostic (a) is the 0.9.3 warning;
     (b) remains).

   — verify: `grep -c '^\*\*Done\|^\*\*Superseded\|^\*\*Closed'` over
   sections 1–8 gives 0; the line count falls; every moved entry still
   names its record.

**Small fixes, one commit each, with a test**

2. **`refit="leaves"` forgets a `GradientConstrainedInput`.** Count it in
   `_terminal_gp_nodes`: a node holding variational state is terminal,
   whatever its class.
   — verify: a new test in `test_cross_validation.py`. A
   gradient-constrained model's leaves refit resets that node's
   `alpha_white` to the fresh start, where today it keeps its trained
   values.
3. **Realizations past their unit's whole.**
   - Per batch, as `_MeasurementCheck` does, count a continuous variable's
     (and a vector component's) prediction and simulation values above
     `_divisor(unit)`, wherever the unit is in `UNITS`. Warn once at the
     end of `predict`, with the count, the largest value and the remedies
     (`linear_tails`, a `MassFractionVariable`).
   - A free-text unit, or no unit, is never checked. A composition's
     parts are closed and are not checked.

   — verify: new tests (in `test_units.py`). A model whose draws pass
   100 % warns with the count; the same model in fractions, or with no
   unit, does not; values are unchanged to the bit.
4. **The mixture's measurement quantile, bracketed.** Bisect the stratum
   bounds once per column, over `n_nodes + 1` values. Bracket each rotated
   node inside its own stratum, keeping the outer two strata on today's
   component bounds. Then bisect only as far as the bracket's width needs.
   — verify:
   - the samples equal today's 60-iteration ones to 1e-12
     (`test_mixture.py`, `test_measurement_samples.py`);
   - time for a 20 000-row batch on the CPU is measured before and after
     (target: well under today's 18 s).
5. **GPU-only test failures.** Pin what each test means:
   - `_net._device_limit = None` where it means the plain batches
     (`test_full_variance`, `test_measurement_samples`, `test_progress` ×3,
     `test_coordinates_variance`);
   - `_gpu_visible = False` for the every-expert baseline
     (`test_batched_experts`);
   - `quadrature_precision = "float64"` where it compares to the last bit
     (`test_batched_experts`, `test_gaussian_input`);
   - a tolerance for 2e-11;
   - skip the XLA-on-CPU expectation on a GPU.

   Then look at `test_priors.py`'s per-component test hanging on the GPU:
   find where it stalls and decide whether it is a fix or a skip.
   — verify: those seven files pass on the GPU and still pass on the CPU.

**Measure, then decide (each: a short benchmark script, then a fix if S,
otherwise the entry rewritten with the numbers)**

6. **A wide `Linear` in the conditioned quadrature.** GP → `Linear`(width
   1, 2, 4) → GP, at an uncertain input. Compare the node's moments
   against Monte Carlo over the input's full covariance, for the plain
   quadrature, and with the nodes placed by the columns' covariance (the
   `Linear` knows its weights).
   — verify: a table of the error by width. If taking the covariance
   closes it and is local to `_input_nodes`, build it with a test;
   otherwise write a warning or the numbers into the entry.
7. **A reader's whitened prior.** At the folded section's grid, compare
   the realizations' empirical covariance between locations with the
   posterior's, across a seed sweep, and note how many features are short
   of rank.
   — verify: a number for the covariance error. If it is at Monte Carlo
   noise, close the item in "Settled by measurement"; if not, try more
   features or null-space normals and gate on the same number.
8. **XLA refusing a walk network on the CPU.** Reproduce on the folded
   section's walk network at `n_sim=25` on the CPU, then on the GeoScape
   network read-only if the folded section does not show it. Smoke first.
   — verify: reproduced and fixed with a test, or not reproduced, with the
   entry saying where it was tried.
9. **`get_contacts` at an unlogged interval.** Run a hole with a gap and
   an interval with no category through `get_contacts`,
   `as_point_data(contacts=True)` and `as_classification_input`, and
   compare.
   — verify: a short table. Make the two agree if the fix is small (with a
   `test_drillhole.py` test), or record why they differ.

**Close**

10. **Records.** Changelog `0.12.1` entries; each item's roadmap entry
    removed or rewritten; `CLAUDE.md` touched only where a behaviour it
    describes moved.
    — verify: `test_skill.py` passes; the docs build with `-W` passes
    locally.
11. **Merge.** Push the branch; CI passes; merge `--no-ff` into `claude`;
    delete the branch.
    — verify: CI on the branch and on `claude` is green.

## Risks and unknowns

| Risk | How we'd find out | Fallback |
|---|---|---|
| A measurement (6–8) needs more than an S fix | Its table | Rewrite the entry with the numbers; keep it open |
| The unit check reads stored simulations twice | Check runs on the batch in hand, before `update` | No second pass, by construction |
| A bracketed bisection differs at the tails | The 1e-12 comparison, extreme `u` included | Keep 60 iterations for the outer strata |
| The XLA bug needs the GeoScape network | Smoke on the folded section first | Open the project read-only; nothing written into it |
| GPU runs slow (the 0.10.13 run took 9 h) | Only the seven files, one at a time | Skip `test_priors`' GPU case with a reason |

## Later (stays on the roadmap)

Categorical and ordered-category CV scores; the manual's 3D refined
surface; `RotatedBlocks3D.to_geoh5`; network presets; the nugget's
cross-validation on one deposit.

## Sources

[1] `docs/roadmap.md` on `master` (`884c614`), the items quoted above
[2] `geoml/models.py`, `geoml/likelihood.py`, `geoml/latent/network.py`,
    `geoml/data/variables.py`, `geoml/data/drillhole.py` on `claude`
    (`c17085f`)
[3] Memory `geoml-run-environment.md` (GPU launches, capped units)
