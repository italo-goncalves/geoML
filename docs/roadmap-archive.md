# Roadmap archive: closed entries, kept whole

Entries the roadmap (`docs/roadmap.md`) closed, moved here verbatim on 2026-12-14
so the measurements in them stay on record while the roadmap lists only open
work. The roadmap's *Done* section points at each.

## 1. Modelling and inference

**Done — Supports of any size, one row each** (released in 0.11.0; agreed 2026-12-08; design
record `docs/support.md`; built 2026-12-08 on `feat/support`, its gate's
G1-G3 passed and G4 failed, the follow-ups below). A row carries its support as
weighted support points with their own small extents; the network averages
its kernel over them at the last GP node, and the likelihood sees the
support's value through draws made inside it (within-support simulation),
so the censored and compositional likelihoods work unchanged on intervals
and blocks. Blocks become one row each and the sub-block fan-out is
deleted. It also separates the nugget from the measurement error, which
today are one parameter: an opt-in `nugget` (with `nugget_range`) on the
likelihood, trained only where the data hold more than one support. Nine
stages, the first a numerical study of how to cut a support.

**Done — Average realizations through nonlinear operations on a support**
(from `docs/support.md`, D13). Resolved by the build itself: a GP node
answers a support point by point, so every operation above it acts point
by point and the likelihood averages the realizations; nothing refuses.

**Done — A block's dispersion reads the nugget at half** (from the
support gate, G4, 2026-12-08; stage 9 of `docs/support.md`). The start:
at a point the nugget and the measurement error are one sum, and from an
error as wide as the nugget training crept along the ridge between them
(half at 500 iterations, seven tenths at 5000, while the exact likelihood
and Titsias's bound recover the planted value). Beside a nugget the error
now starts at a tenth of its usual variance: 0.83 to 0.98 of the nugget on
three seeds, a median block's dispersion at the ground's.

**Done — `CensoredSimplex` with a nugget** (from the support build; built
in stage 15, released in 0.11.0). Its
integrals gather one noise variance per part; the nugget reaches a row as
a variance of that row (`row_latent`), so the shift and part integrals
need a noise per row and part. Supports it reads already.

**Done — Expert slots, deep trees and walks reading a support** (built as
stages 11-14 and released in 0.11.0; the fan-out is gone. Still refusing a
support: `train_sem` and `ProjectedVGP`.) (from the
support build; planned as stages 11-14 of `docs/support.md`, D18-D20).
`predict_by_expert`, a GP reading another GP or a `GPWalk` keep fanning
blocks out and refuse a stored support, and training by expert refuses
one; the user's requirement is that all three work. Deep trees pass the
parent's covariance among a row's points to the child's expected kernel,
a walk carries the offsets through its Jacobian at the row's centre, and
slots read a support per slot. Then the fan-out goes; `UncertainInputGP`
and `GradientConstrainedInput` refuse a block model. `train_sem` still
refuses a support.

**Done — Measurements over a support** (from the support build; stage 16,
released in 0.11.0).
`predict_measurements`, the `pit_*` columns and `cross_validate`'s scores
refuse a container holding a support, and a prediction refuses supports of
unequal weights (a drillhole cut into different numbers of pieces).

**Done — A category over a volume as a mass fraction** (released in 0.11.1
as `as_point_data(classes=)`, read by `CategoryMapIndicator`; from
`docs/support.md`, D14). A rock type logged over an interval or reported
for a block is the share of each category in it, a composition, not an
indicator. The support build keeps categorical data on point support;
this item would let a categorical variable on a support train as a
`MassFractionVariable` of its categories.

**Done — Batched experts: memory independent of the number of experts**
(released in 0.8.7 as `train_by_expert`, `predict_by_expert` and
`expert_weights`; raised 2026-10-05). The record below is kept for its
measurements. Train the product of experts on a
few experts per step, down to one, so that device memory does not grow
with the number of experts J. The research is a project of its own,
`OneDrive\Claude\Research\Batched experts\`: a literature review
(`report/literature_review.tex`, section 2), a notation table, and
Proposition 1. Proposition 1 says that sampling s experts per step, scaled
by J/s, gives an unbiased estimate of the bound when the bound splits into
independent blocks, one per expert, with only the hyperparameters shared;
it is checked by exact enumeration in
`verification/expert_subsampling_unbiased.py`. No published method was
found that samples experts per step together with data minibatches; the
closest is ProSpar-GP (Li & Mak, JCGS 2025), which minibatches data only.
That search is not yet complete.

**What geoML does today** (read 2026-10-05; the research assumed it
without reading the code):
- **The bound does not split per expert.** `BasicGP._moments` predicts
  every data point from *every* expert's inducing set and blends them with
  `_GPNode.get_expert_weights`, soft weights normalized over all experts.
  A data point therefore reaches every expert, and Proposition 1 does not
  apply as stated. Only the KL term, `kl_divergence`, is a sum over
  experts.
- **Per step, `refresh` builds every expert:** its covariance, Cholesky
  and inverse, and its smoothed covariance. That is the U_j² and U_j³
  work, the memory to save. Under the default `expert_propagation=
  "consensus"`, a node with children also predicts every expert's
  inducing set from every other, which is O(J²).
- **The stored parameters are O(U_j) per expert** (`alpha_white_i`,
  `delta_i`, `bias_i`), so all of them can stay on the device and only the
  sampled experts' computation need run. Data minibatching exists already
  (`train_svi`).

**The plan of record (the user's, 2026-10-06).**

*Training.*
- **Cache each data point's weight for each expert**, in one sweep over
  the data: the expert weights the model already computes
  (`_GPNode.get_expert_weights`), averaged over the latent outputs where a
  node has several (and over the GP nodes, where a tree has several on one
  root). An N by J table, refreshed once per epoch or less often.
- **An epoch visits the experts in a random order.** For expert j, a batch
  of data points is drawn with probability proportional to their weights
  for j. The batches are random, and they fall where j matters.
- **The batch updates the experts that are active on it.** The points of
  expert j's batch sit mostly in j's ground, so the experts whose cached
  weight is above a small threshold there are j and a few neighbours. Only
  they are computed, and their local parameters (`alpha_white_i`,
  `delta_i`, `bias_i`) are updated with each batch; the rest are truncated
  out of the blend on that batch.
- **One property worth keeping.** At a point the weights sum to one over
  the experts, so if expert j's batch is sized by its total weight, each
  data point is drawn equally often over an epoch, in expectation: the
  epoch is a fair pass over the data. With equal batch sizes instead,
  each drawn point's term is scaled by the inverse of its probability.
  Both to be tried. The data term is scaled to the whole data set as
  `train_svi` scales it; how each batch counts the KL of the experts it
  updates is to be tested too.
- **The global parameters** (ranges, the input transform, the likelihood
  and its warping): **test whether they can be updated at every step**, or
  whether their gradients must be accumulated over the epoch and applied
  once. The accumulated gradient over a fair epoch is the full gradient's
  estimate; a step per batch moves them on a gradient that sees one
  expert's ground at a time.

*Prediction.*
- **The data's cached weights are interpolated to the targets** (grid
  nodes, blocks, points) by a simple method: the nearest data point, or an
  inverse-distance average of the k nearest, in the input's transformed
  space. The result says which experts are active at each target.
- **Targets are grouped by their set of active experts**, and each group
  predicted with only those experts. A small truncation of the weights is
  acceptable; its size is measured against predicting with every expert.
- What any method must keep: a target's set depends on the target alone,
  never on its batch, as the reproducibility contract promises; a rule
  for targets far from every expert, where today every weight sits at the
  floor and the prediction is the plain average of every expert's prior,
  the k nearest say; and a block's set is the union over its sub-blocks.

*The code.*
- **Ideally new methods on `VGPNetwork` and little else**: one
  `predict_*` (the user's words), and a `train_*` beside it, since
  training needs an entry point too. The adaptations at the points of
  contact are kept surgical. The main one: the expert loops in `BasicGP`
  (`refresh`, `_moments`, `kl_divergence`) run over a given subset of the
  experts rather than all of them, set as a context flag the way
  `propagation_rule` is (so no signature changes). A traced function sees
  the subset as a Python tuple, which retraces once per distinct subset;
  if the subsets are few that is acceptable, and if not, the prototype
  measures what a tensor index costs.
- **All experiments outside the package**: a separate git worktree on its
  own branch (`batched-experts`, from `claude`), with the scripts in its
  `experiments/` and nothing merged until the gates pass. The
  verification scripts stay in the research project.

**Kept in reserve** (2026-10-05, not the plan): freezing the other
experts' contributions as stored moments, which gives the exact gradient
for one expert at a time; summing the global parameters' contributions
over a sweep for their full gradient; making `expert_propagation=
"independent"` the default, which leaves each expert's inducing set to
itself at every node (measured 1.6x to 6.3x faster training as J grows
from 5 to 40); and, for prediction, the expert's footprint in the
kernel's space (exact for a compactly supported kernel), neighbouring
experts, coarse to fine through `refine`, accumulating the weighted sums
expert by expert, and a learned multi-label classifier, which is
published (Jalali & Kasneci, NeurIPS 2022 workshop, arXiv 2211.09940).
Also from the literature: selection through a sparse precision matrix
between experts (Jalali, Pawelczyk & Kasneci 2021, arXiv 2102.01496); a
gating network over sparse GP experts fitted by Cluster-Classify-Regress
(Etienam et al., Machine Learning 2024, arXiv 2006.13309); patchwork
kriging (Park & Apley, JMLR 2018); GRBCM (Liu et al., ICML 2018).

**Steps, in order:**
1. **The worktree and a baseline.** A synthetic case with many experts
   and a real one (Tom v6 or Assen): peak device memory, time per epoch
   and held-out scores, trained with every expert at once.
2. **The weight table.** One sweep caching the N by J weights, averaged
   over the latent outputs; how concentrated they are (how many experts
   carry, say, 99% of a point's weight) decides how small the active sets
   and the truncation are.
3. **The subset of experts at the points of contact**, and its gate: with
   every expert in the subset, training and prediction identical to
   today's to the bit.
4. **The training loop**: experts in random order, batches drawn by
   weight, the active experts updated per batch; batch sizes by total
   weight against equal sizes with the inverse-probability scaling; the
   global parameters stepped per batch against accumulated per epoch.
5. **Training gates:** peak memory flat in J; convergence and held-out
   scores against step 1's baseline.
6. **Prediction**: the weights interpolated to the targets, the targets
   grouped by active set; against predicting with every expert, the error
   the truncation costs, measured, and memory per batch against J; then
   blocks and deep trees.
7. The novelty search finished: Spatial Statistics, JABES, Mathematical
   Geosciences, and the full texts of Zhang et al. (2023) and pFedGP.

**Measured 2026-10-06** (prototype on branch `batched-experts`, worktree
`geoML-batched`, not merged; experiments in its `experiments/
batched_experts/`, results in `results/*.jsonl`, figures copied to the
research project). Synthetic field whose ground and data grow with J (400
rows and 150 inducing points per expert, 50-unit tiles), batches of 400,
on the GPU; Tom's rock type (20 126 composites, a fifth of the holes held
out) as the real case.

- **The point of contact** is `latent.expert_subset(experts)`, a context
  flag `BasicGP`'s loops (`refresh`, `_moments`, `simulate`,
  `kl_divergence`, now `expert_kl_terms`) read, with the refresh trace and
  `predict_raw` keyed by it and `_log_lik` split into an unscaled
  `_data_log_lik`. Gate: with every expert in the subset the training log,
  predictions and realizations are the unchanged package's to the bit, on
  shallow and deep trees under both propagation rules -- single-threaded:
  with default threading the unchanged package itself drifts ~1e-14
  between processes on a model this size, which op determinism does not
  remove. The methods: `expert_weights`, `train_by_expert`,
  `predict_by_expert`; tests in `test_batched_experts.py` (9).
- **Weights** (step 2): a point needs 1.9 / 3.1 / 3.9 experts on average
  for 99% of its weight at J = 4 / 16 / 64, up to 21 at 64; 2.1-2.5 on
  Tom, up to 9.
- **Training memory falls as planned** -- peak device memory at J = 4 /
  16 / 64: every expert 73 / 276 / 1101 MB, by expert (per epoch, four
  visits) 94 MB at 16 and 208 at 64 (5.3x less); Tom J = 40, 907 against
  392. The cost moves to the host: each active set is a traced step with
  gradients, never given back, ~80 MB each (5.7 GB at J = 64 against
  2.0).
- **Global parameters must be accumulated over the epoch** (the step-4
  question): stepped per batch on one region at a time they wander, the
  weights spread (99% needs 6.9 experts at J = 16 against 2.6) and the
  fixed sets drop 7% of the weight; held-out rmse 0.299 against 0.137.
- **One visit per expert per epoch converges far too slowly**: an expert
  takes one full step an epoch where `train_svi` gives it J noisy ones (J =
  64: rmse 0.295 at 20 epochs against 0.088). Four visits (batches of
  100) fix most of it -- J = 16: rmse 0.091, CRPS 0.129 against `train_svi`'s
  0.076 / 0.139; J = 64: 0.121 / 0.145 against 0.088 / 0.135 at 783 s
  against 922 -- sixteen are unstable (rmse back up from 0.094 to 0.113).
  At equal time `train_svi` is ahead on rmse at every J measured.
- **Tom**: four visits are better calibrated and call less ore -- J = 10,
  Brier 0.072 against 0.098, balanced accuracy 0.690 against 0.769; J =
  40, 0.101 against 0.120 and 0.750 against 0.770. Active sets are larger
  on drillholes (16.6 of 40 experts).
- **The active sets must be formed once and kept**: re-formed with each
  weight table, a 16-expert run traced 76 steps and grew 6.6 GB.
- **Prediction memory falls ten-fold**: J = 64, 180 MB against 1953 on a
  point grid, 145 against 1885 on blocks; every location keeps at least
  99% of its weight, the prediction moving by 0.020 at most (field sd ~1),
  no Tom block's call changed above 0.015%. **Grouping is the cost**: by
  exact active set 164 groups (a trace each) at J = 16 and 92 s against 3;
  by the home expert's training set, falling back to the union of the
  leading experts' sets, 16 groups at 16, 108 at 64 (149 s against 12),
  and 317-707 on Tom's blocks between drillholes (556 s against 8). The
  first home rule -- the leading expert's set alone -- dropped up to 40% of
  a location's weight where it did not reach.
- **A GP reading only a GP is out of reach of spatial experts**: the
  second GP reads the first's output, where its experts are not local
  (99% of a point's weight needs 12 of 16 experts, against 2.2 at the
  first layer), so by expert it moves the prediction by 0.19 on average.
- **Concatenating the coordinates into the second GP's input makes it
  local again** (the user's proposal; `probe_deep_concat.py`, J = 16, 10
  epochs of `train_svi`, independent propagation): 99% of a point's
  weight needs 3.2 experts at the second layer (max 8) against 12.1 (max
  15) for the GP reading only the GP, 2.7 at the first. The second GP's
  ranges trained to 1.8 on each coordinate and 0.69 on the latent, an
  expert's tile being 3.3 units wide in the transformed space -- the
  locality rests on the coordinate ranges staying under the expert
  spacing, and a longer training that stretches them would bring the
  collapse back, so the gate reads them. Duvenaud et al. (AISTATS 2014)'s
  input-connected networks are the same remedy for the same pathology.
  The prototype needs four changes for it: accept a `Concatenate` of the
  root and `BasicGP` nodes (`_expert_gp_nodes` refuses it), slice the
  concatenated inducing points by the subset (`_parent_points`), form the
  sets from both layers' weights (the layers share one partition, so one
  set serves both), and gate consensus propagation, which under a subset
  blends the first layer's experts at the second layer's inducing points
  from the active ones only.
- **Novelty** (`report/novelty_search_2026-10-06.md` in the research
  project): possibly novel as a combination; the closest are PSVGP §4.2,
  Hoang et al. (AAAI 2017), Yu et al. (IJCNN 2019) and ProSpar-GP, and
  expert-choice routing (Zhou et al. 2022) as an analogue.

**Measured 2026-10-06, second round** -- the eight open items above,
built and measured on the same branch (`train2.py`, `tom2.py`,
`predict2.py`, `probe_consensus.py`, tables by `summarize2.py`; results in
`results/v2.jsonl`, `tom2.jsonl`, `prediction2.jsonl`,
`consensus.jsonl`). `test_batched_experts.py` holds 24 tests.

1. **One trace serves every set** (`latent.network.expert_slots`): the
   active experts are computed in a fixed number of slots -- the largest
   active set -- with their indices a tensor, an empty slot holding a
   padding expert masked out of every blend, an expert's missing inducing
   points padded with the identity's rows and columns. `BasicGP` has a
   batched twin of `refresh`, `_moments`, `simulate` and the KL under it;
   `covariance_matrix` takes leading batch axes (`x[..., :, None, :]`, the
   same on matrices). Training steps a stacked copy of every expert's
   `alpha_white`, `delta` and `bias` with a masked AMSGrad on the slots'
   rows, written back to the parameters before each weight sweep and at the
   end, a cancel included. Gate: against the trace-per-set path the bound
   agrees to 1e-8 and the parameters to 1e-6 on the shallow and the
   concatenated tree -- once the rate and the betas' powers are taken in
   single precision as Keras takes them (in double precision every step
   came out 6.7e-6 longer). J = 16: one trace against 16, 132 s against
   307, host growth 305 MB against 1199, curves identical; J = 64 (epoch
   update): 311 s against 783, host growth 341 MB against 5656, same
   scores; device peak 278 MB against 208, every step padding to 19 slots.
   With a trace no longer per set, the sets are re-formed at every weight
   sweep (the slots only widen; two or three traces a run), which keeps
   the dropped weight under 1%.
2. **More shared steps were not the gap.** A round update (a step after
   each round of the experts) brings the ranges where `train_svi` takes
   them (2.05 against 2.0, J = 16) and scores worse than one step an
   epoch: rmse 0.111 against 0.092, CRPS 0.138 against 0.130; at J = 64
   0.123 / 0.135 against 0.121 / 0.144. The default is `"epoch"`.
3. **The instability of many visits is the learning rates' clocks.** Each
   expert's optimizer decays its rate 0.999 a step of its own, and an
   expert steps on every batch whose set it is in -- with 16 visits about
   94 steps an epoch, so its rate is at 2% by epoch 40, while the shared
   parameters, one step an epoch, have hardly decayed: they keep moving
   and the frozen experts cannot follow. Neither the batch size (25 and
   100 rows both rise from epoch 40) nor stale sets explain it. Decaying
   the experts on `train_svi`'s clock does (16 visits: rmse 0.081 at epoch
   60, still falling, against 0.111) -- but at J = 64, four visits, that
   clock let a seed rise late (0.114 at 40, 0.126 at 60), and putting the
   shared parameters on it too freezes them before they converge, by
   expert needing about three times `train_svi`'s epochs (ranges stop at
   1.14 against 2.0). Rmse / CRPS at epoch 60, four visits:

   | schedule | J = 16 (3 seeds) | J = 64 (3 seeds) |
   |---|---|---|
   | steps counted (the default, `decay="steps"`) | 0.095 +- 0.005 / 0.125 | 0.095 +- 0.004 / 0.126 +- 0.001 |
   | experts on `train_svi`'s clock | 0.092 +- 0.005 / 0.125 | 0.126 / 0.135 (one seed) |
   | both on it (`decay="epochs"`) | 0.096 +- 0.005 / 0.127 | 0.119 +- 0.005 / 0.143 +- 0.001 |

   Four visits counting steps is the default; `decay="epochs"` is kept for
   many visits, where it ends the late rise (16 visits, J = 16: 0.090 /
   0.128, still falling).
4. **Tom's ore calls were the threshold, not the model.** By expert ranks
   ore better and is better calibrated; balanced accuracy at 0.5 rewards
   `train_svi` for overstating ore (mean probability 0.24-0.28 against a
   held-out share of 0.10), which puts more composites over the cut. At a
   cut at the training share of ore by expert wins. Three seeds (the
   schedule moves none of it by more than 0.005), training seconds from the
   runs made alone on the GPU:

   | Tom | AUC | Brier | balanced at 0.5 | at the ore share | mean p | train s |
   |---|---|---|---|---|---|---|
   | J = 10, every expert | 0.869 | 0.098 | 0.768 | 0.695 | 0.240 | 119 |
   | J = 10, by expert | 0.911 | 0.073 | 0.690 | 0.774 | 0.172 | 55 |
   | J = 40, every expert | 0.817 | 0.120 | 0.770 | 0.649 | 0.281 | 506 |
   | J = 40, by expert | 0.854 | 0.101 | 0.742 | 0.680 | 0.242 | 314 |

5. **Prediction in slots needs no grouping rule.** Each location takes its
   own experts (those holding 99% of its weight), and the groups are
   packed into as many slots as training's largest active set -- a
   location needing more keeps its leading ones, `left_out` saying what
   that drops; `slots=` takes a number instead, `pack=False` leaves a
   location's answer depending on the location alone. Memory goes with
   slots times rows a batch:

   | every-expert model | groups | slots | seconds | peak MB | changed max / mean |
   |---|---|---|---|---|---|
   | J = 16 points, every expert | 1 | | 1.2 | 493 | |
   | J = 16 points, slots | 11 | 10 | 1.7 | 231 | 0.020 / 0.0017 |
   | J = 64 points, every expert | 1 | | 11.3 | 1952 | |
   | J = 64 points, slots packed | 38 | 22 | 11.3 | 894 | 0.023 / 0.0020 |
   | J = 64 points, slots unpacked | 1052 | 22 | 34.8 | 148 | 0.029 / 0.0047 |
   | J = 64 points, ten slots | 214 | 10 | 15.2 | 210 | 0.111 / 0.0037 |
   | J = 64 blocks, every expert | 1 | | 5.7 | 2134 | |
   | J = 64 blocks, slots packed | 30 | 22 | 13.8 | 533 | 0.013 / 0.0012 |
   | J = 64 blocks, ten slots | 121 | 10 | 19.5 | 366 | 0.079 / 0.0024 |
   | Tom J = 40 blocks, every expert | 1 | | 10.8 | 1753 | |
   | Tom J = 40 blocks, slots | 88 | 13 | 17.3 | 787 | 0.039, calls 0.02% |

   Ten slots at J = 64 leave 4-5% of the locations short of 99% of their
   weight, the worst at 17-21%. Tom's blocks went from 317-707 groups and
   556 s to 88 and 17 s. A model trained by expert carries larger sets
   (Tom J = 40: 24 slots, 1306 MB against 1909) -- the cap is the lever.
6. **Deep trees through the coordinates work.** `Concatenate` refreshes
   under a subset and under slots, `_expert_gp_nodes` takes a GP reading a
   `Concatenate` of the input and `BasicGP` nodes, and the weight table
   reads every GP node, a node past the first reading what the one expert
   gives below it. Gates: by expert with every expert in the slots is the
   model to 1e-9 under both propagation rules; a GP reading only a GP is
   still taken, and still not local. J = 16, 60 epochs (by expert with the
   experts on `train_svi`'s clock, the default when it ran):

   | concatenated tree | rmse | CRPS | 2nd-layer coordinate range / tile | experts for 99% |
   |---|---|---|---|---|
   | every expert | 0.119 | 0.164 | 2.3 / 1.55 | 3.1 |
   | by expert | 0.085 | 0.128 | 1.43 / 2.35 | 2.1 |

   Every expert peaks at 0.112 by epoch 20-30 and falls back as its noise
   shrinks; the second layer's coordinate ranges grow past an expert's
   tile there (the input transform stretching too), and stay within it by
   expert. **Consensus propagation under a subset is an approximation**
   (`probe_consensus.py`): the second layer's inducing inputs move by
   0.014 on average from the full blend (the first layer's sd 0.37) and by
   0.57 at worst, at the sets' edges; the prediction by 0.023 on average,
   0.34 at worst, rmse 0.135 against 0.125. Deep trees by expert should
   propagate independently.
7. **Coverage.** Wired in: progress and cancel (one event a batch, the
   working copy written back on a cancel), `options.training_tolerance`,
   `cross_validate(method="by_expert", expert_options=)`,
   `refine(by_expert=True)`, and `predict_by_expert(where=)`, which
   resumes from `unpredicted()`. Mesh sets never call the model and needed
   nothing -- the list above was wrong to name them. Still refused:
   directional data, leaves on several roots, GP nodes other than
   `BasicGP` (each needs a slot path of its own). One bug found on the
   way: a trace of one kind left its symbolic state on the nodes and the
   next trace of the other kind collected it; `_graph_state` now takes only
   tensors of the graph being traced.
8. **Replication** (three seeds; training seconds from the runs made alone
   on the GPU):

   | synthetic, held-out | rmse | CRPS | train s |
   |---|---|---|---|
   | J = 16, every expert, 60 epochs | 0.080 +- 0.003 | 0.132 +- 0.006 | 168 |
   | J = 16, by expert, 60 epochs | 0.095 +- 0.005 | 0.125 +- 0.004 | 130 |
   | J = 64, every expert, 20 epochs | 0.088 +- 0.003 | 0.135 +- 0.001 | 922 |
   | J = 64, by expert, 60 epochs | 0.095 +- 0.004 | 0.126 +- 0.001 | 1013-1070 |

   At equal time (~1000 s at J = 64) by expert is behind on rmse and
   ahead on CRPS -- ahead on both until ~650 s (figure
   `round2_heldout_by_time_64.png`) -- with a quarter of the device memory
   (264-333 MB against 1075-1109); on Tom it is ahead on everything but
   balanced accuracy at 0.5.

**Measured 2026-10-06, third round** -- the network's nodes by expert, and
a fixed total of inducing points split among different numbers of experts
on Tom. `test_batched_experts.py` holds 69 tests. The split ran from a
frozen copy of the second round's commit, so the node work could go on
beside it.

- **Every node but five now trains and predicts by expert.** Refused, by
  the user's choice: `AdditiveGP`, `UncertainInputGP`,
  `GradientConstrainedInput` -- and with it directional data, which only
  it reaches, `BasicGP`'s directional prediction being commented out --
  `RadialTrend` and `GaussianMixture`. Taken: `MultiStructureGP`,
  `GaussianInput`, several inputs (a list of leaves, or a `Stack` joining
  trees), and below or above the GP nodes `Linear`, `SelectInput`,
  `GPWalk`, `Bias`, `Scale`, `Add`, `LinearCombination` and a
  `Concatenate` of any of them; `Multiply`, `ProductOfExperts` and
  `Exponentiation` hand no inducing points on, so they sit above the GP
  nodes only, as they always have.
- **How.** Under slots every node that hands inducing points on holds them
  as one tensor flattened over the slots, so the nodes working row by row
  (`Linear`, `SelectInput`, `Bias`, `Scale`) need nothing of their own;
  `Concatenate`, `LinearCombination` and `Add` align their parents' points
  expert by expert (`_aligned_points`), a node computed from the input
  alone holding every expert's and one downstream of a GP node the active
  ones; `GPWalk` walks the active experts' points and its KL is a term per
  expert, shared out as a GP node's is; `MultiStructureGP`'s covariance
  takes leading axes. Several inputs: subsets and slots per input
  (`expert_subset` and `expert_slots` take a mapping), the experts numbered
  across the inputs and visited together, each batch an active set per
  input, its data term divided by the number of inputs (a row's weights sum
  to one per input), the KL shares read off the overlap across inputs;
  prediction carries the weights in each input's own transformed space and
  packs the groups input by input.
- **Gates.** Each of 20 networks -- nine below a GP node, eight above,
  `GaussianInput`, two inputs, a `Stack` of them -- predicts by expert with
  every expert in the slots as the model does (prediction to 1e-7,
  realizations 1e-6), and trains by expert in at most two traces with every
  GP node's experts moving; on the walk, a sum below a GP node and two
  inputs, the slots train as a trace per set does (bound to 1e-8). The 19
  test files covering the nodes touched pass (767 s), the catalogue's
  every-node tests included.
- **One bug.** Two trees may number their nodes alike, and the working copy
  was keyed by name: two inputs collided. It is keyed by the nodes' ids.
- **A fixed total split** (Tom, 20 epochs, seed 1; training seconds and
  peak device MB; by expert four visits, steps counted):

  | total | experts | each | every expert: AUC / Brier / s / MB | by expert: AUC / Brier / s / MB |
  |---|---|---|---|---|
  | 1500 | 5 | 300 | 0.890 / 0.083 / 111 / 339 | 0.926 / 0.066 / 59 / 537 |
  | 1500 | 10 | 150 | 0.868 / 0.098 / 118 / 236 | 0.912 / 0.072 / 49 / 248 |
  | 1500 | 20 | 75 | 0.848 / 0.105 / 181 / 185 | 0.904 / 0.076 / 62 / 123 |
  | 1500 | 40 | 37 | 0.846 / 0.113 / 328 / 156 | 0.884 / 0.083 / 108 / 63 |
  | 6000 | 10 | 600 | 0.850 / 0.102 / 770 / 2220 | 0.889 / 0.091 / 531 / 2065 |
  | 6000 | 20 | 300 | 0.815 / 0.112 / 422 / 1329 | 0.883 / 0.092 / 388 / 1018 |
  | 6000 | 40 | 150 | 0.818 / 0.119 / 446 / 919 | 0.857 / 0.101 / 308 / 448 |

  Fewer, larger experts score better by both methods at both totals, and
  by expert is ahead on AUC and Brier at every split. Every expert's time
  grows with the number of experts at 1500 points (111 s at 5, 328 s at 40
  -- the 2026-08-06 finding again) and is lowest in the middle at 6000;
  by expert's memory falls with the number of experts, but at 5 experts it
  peaks above every expert's (537 MB against 339): a batch holds N / (J x
  visits) rows, 800 here. The larger total scores worse at equal experts
  (10 experts: 0.889 against 0.912 by expert) -- 20 epochs may not be
  enough for 6000 points, or Tom's composites do not support them.

**Measured 2026-10-06, fourth round** -- a partition of the rows, the
user's design: each epoch the experts, in a random order, draw their share
of the rows still unused, N / (J x visits), by their weight and without
replacement, so that every row is read once an epoch and a row a dense
expert's quota leaves behind falls to a later expert; only the batch's own
expert steps on it, its KL counted whole in its own batches, the data term
the batch's plain sum; each batch's active sets come from the rows it drew;
the shared parameters step once an epoch or per batch
(`train_by_expert(sampling="partition")`, `VGPNetwork._partition`). Gates:
every row once an epoch, on one input and on two; at fixed parameters an
epoch adds up to the bound to 1e-9; only the batch's own expert moves; the
slots train as a trace per set does. Seed 1, the earlier runs alongside:

| case | design | epochs | seconds | held-out |
|---|---|---|---|---|
| J = 16 | every expert | 60 | 168 | rmse 0.076, CRPS 0.139 |
| J = 16 | with replacement, 4 visits | 60 | 130 | 0.092, 0.130 |
| J = 16 | partition, 1 visit, shared once an epoch | 200 | 243 | 0.157, 0.150 |
| J = 16 | partition, 1 visit, shared per batch | 200 | 310 | 0.178, 0.164 |
| J = 16 | partition, 4 visits | 60 | 162 | 0.106, 0.136 |
| J = 16 | partition, 16 visits | 60 | 476 | 0.079, 0.127 |
| J = 64 | every expert | 20 | 922 | 0.088, 0.135 |
| J = 64 | with replacement, 4 visits | 60 | 1013 | 0.097, 0.126 |
| J = 64 | partition, 4 visits | 60 | 1349 | 0.112, 0.133 |
| J = 64 | partition, 16 visits | 15 | 793 | 0.129, 0.148 |
| Tom J = 10 | every expert (GPU) | 20 | 118 | AUC 0.868, Brier 0.098 |
| Tom J = 10 | with replacement, 4 visits (CPU) | 20 | 102 | 0.911, 0.073 |
| Tom J = 10 | partition, 4 visits (CPU) | 20 | 102 | 0.841, 0.084 |
| Tom J = 10 | partition, 16 visits (CPU) | 20 | 185 | 0.892, 0.078 |
| Tom J = 40 | every expert | 20 | 446 | 0.818, 0.119 |
| Tom J = 40 | with replacement, 4 visits | 20 | 308 | 0.857, 0.101 |
| Tom J = 40 | partition, 4 visits | 20 | 307 | 0.790, 0.114 |
| Tom J = 40 | partition, 16 visits | 10 | 478 | 0.810, 0.109 |

- **Per epoch the partition learns well, once an expert gets enough
  steps**: at J = 16 with 16 visits it is the best by expert on rmse, and
  still falling -- the instability of many visits with replacement gone,
  since an expert steps on its own batches only, 16 steps an epoch rather
  than about 94. One visit is far too slow, an expert stepping once an
  epoch.
- **Per second it loses everywhere measured.** The leftover rows spread the
  late batches over the field, so their active sets grow -- at most 37
  of 64 experts at 4 visits and 25 at 16, against 19 with replacement,
  Tom J = 40 a mean of 13 to 14 and at most 29 -- and every slot pays for
  the widest; with many visits the batches are small (25 rows) and a
  step's fixed cost dominates. The late batches belong less to their
  expert: in the last epoch their rows' weight for it 0.73 against 0.80
  for the first quarter at J = 16, 0.54 against 0.68 on Tom J = 40.
- **Shared parameters per batch are worse here too** (rmse 0.178 against
  0.157).
- Sampling with replacement stays the default; the partition is an option.
- **Quotas by weight change the batches and nothing else** (measured
  2026-10-07, `quotas="weight"`: each expert draws its share of the weight
  the rows carry rather than an equal share, the remainders to the largest
  fractions; the gates hold for both). Same seed, same epochs as above:

  | case | visits | equal: seconds, score | weight: seconds, score | rows a batch | widest set, equal / weight | late own weight, equal / weight |
  |---|---|---|---|---|---|---|
  | J = 16 | 4 | 162, 0.106 / 0.136 | 157, 0.106 / 0.136 | 92-108 | 14 / 13 | 0.73 / 0.73 |
  | J = 16 | 16 | 476, 0.079 / 0.127 | 473, 0.079 / 0.127 | 23-27 | 12 / 11 | 0.78 / 0.83 |
  | J = 64 | 4 | 1349, 0.112 / 0.133 | 1398, 0.112 / 0.133 | 88-111 | 37 / 36 | 0.66 / 0.69 |
  | J = 64 | 16 | 793, 0.129 / 0.148 | 735, 0.129 / 0.148 | 22-28 | 25 / 23 | 0.75 / 0.80 |
  | Tom J = 10, CPU | 4 | 102, 0.841 / 0.084 | 101, 0.841 / 0.084 | 350-453 | 10 / 10 | 0.54 / 0.56 |
  | Tom J = 10, CPU | 16 | 185, 0.892 / 0.078 | 203, 0.892 / 0.078 | 87-111 | 10 / 10 | 0.67 / 0.69 |
  | Tom J = 40 | 4 | 307, 0.790 / 0.114 | 341, 0.790 / 0.113 | 69-137 | 29 / 34 | 0.54 / 0.59 |
  | Tom J = 40 | 16 | 478, 0.810 / 0.109 | 517, 0.807 / 0.109 | 17-35 | 29 / 32 | 0.59 / 0.66 |

  Scores are rmse / CRPS on the synthetic field and AUC / Brier on Tom.
  On the synthetic field the experts carry nearly equal weight, so the
  quotas hardly move; on Tom they span a factor of two. The late batches
  belong more to their own expert, by up to 0.07, but the widest set, which
  the cost follows, does not narrow -- on Tom it widens -- and every score
  is the equal quotas' to the third decimal. Time moves by -7% to +11%,
  the varying batch sizes taking two more traces. The leftover rows are
  not a shortfall in the quotas: an expert drawing by weight takes rows
  from its tails and leaves part of its core to its neighbours, whatever
  its quota, and the last batches take what remains wherever it lies.
- **Rows choosing their expert** (measured 2026-10-07,
  `sampling="assignment"`): every row draws one expert from its own
  weights, so a row lands in an expert's batch with exactly the probability
  sampling with replacement gives it, and every row is read once; an
  expert's rows are split into round(rows / target) batches, at least one,
  the target N / (J x visits), so a crowded expert steps more often (3 to 6
  times an epoch at 4 visits, 10 to 21 at 16 on Tom J = 40); its KL is
  shared among its batches. The count of batches changes from epoch to
  epoch, so the share of the rest's KL and of the priors a batch carries
  is a step argument now, divided by as `/ per_epoch` was, the other paths
  unchanged to the bit. Gates: every row once, the batches within 1.5 x
  the target, each expert's KL shares adding to one, a row landing with its
  weight over 4000 draws, the epoch adding up to the bound, the own expert
  alone moving, slots as by set.

  | case | visits | assignment: s, score | partition, equal: s, score | widest set, assignment / partition | own weight, first / last quarter |
  |---|---|---|---|---|---|
  | J = 16 | 4 | 148, 0.106 / 0.136 | 162, 0.106 / 0.136 | 11 / 14 | 0.82 / 0.81 |
  | J = 16 | 16 | 430, 0.080 / 0.127 | 476, 0.079 / 0.127 | 10 / 12 | 0.85 / 0.85 |
  | J = 64 | 4 | 1031, 0.111 / 0.132 | 1349, 0.112 / 0.133 | 24 / 37 | 0.78 / 0.78 |
  | J = 64 | 16 | 704, 0.129 / 0.148 | 793, 0.129 / 0.148 | 23 / 25 | 0.84 / 0.84 |
  | Tom J = 10, CPU | 4 | 86, 0.843 / 0.083 | 102, 0.841 / 0.084 | 9 / 10 | 0.60 / 0.64 |
  | Tom J = 10, CPU | 16 | 205, 0.892 / 0.078 | 185, 0.892 / 0.078 | 10 / 10 | 0.69 / 0.70 |
  | Tom J = 40 | 4 | 295, 0.791 / 0.113 | 307, 0.790 / 0.114 | 28 / 29 | 0.68 / 0.68 |
  | Tom J = 40 | 16 | 483, 0.807 / 0.108 | 478, 0.810 / 0.109 | 29 / 29 | 0.69 / 0.68 |

  It does what it was built for: no leftovers, the last batches as much
  their expert's as the first, the widest set narrower on the synthetic
  field (24 against 37 at J = 64), and the fastest of the three splits
  there (1031 s against 1349). On Tom the widest set stays at 28-29, as
  with replacement (25): the field's own clusters straddle experts.
  **The scores do not move.** Three ways of splitting the rows, one score
  to the third decimal in every case, and still short of sampling with
  replacement at the same epochs (Tom J = 10 at 4 visits: 0.843 against
  0.911; J = 16: 0.106 against 0.092). Since the assignment's batches hold
  the rows replacement's draws do, what is left between them is who steps:
  with replacement every active expert steps on every batch, about 51
  steps an expert an epoch on Tom J = 40 at 4 visits (160 batches, 12.8
  active each), against 3 to 6 here. The rule that only the batch's own
  expert steps, not the row split, is what holds the partition back; the
  next test is the assignment with every active expert stepping on the
  batch's plain sum, each expert's KL shared by the weight it carries in
  each batch so an epoch still counts it once.
- **Every active expert stepping on the assigned rows** (measured
  2026-10-07, `sampling="assignment", stepping="active"`): the rows as
  above, every expert in a batch's active sets stepping on its plain sum,
  each expert's KL shared among the epoch's batches it is active on by the
  weight it carries in each, so an epoch still adds up to the bound (gate
  as before, and every active expert moving on the first batch). Seed 1,
  scores at the last epoch:

  | case | visits | active stepping: s, score | own only: s, score | with replacement, 4 visits: s, score |
  |---|---|---|---|---|
  | J = 16 | 4 | 144, 0.090 / 0.129 | 148, 0.106 / 0.136 | 130, 0.092 / 0.130 |
  | J = 16 | 16 | 446, 0.101 / 0.131 | 430, 0.080 / 0.127 | 422 at 16 visits, 0.111 / 0.134 |
  | J = 64 | 4 | 1031, 0.094 / 0.126 | 1031, 0.111 / 0.132 | 1013, 0.097 / 0.126 |
  | J = 64 | 16 | 708, 0.105 / 0.137 | 704, 0.129 / 0.148 | -- |
  | Tom J = 10, CPU | 4 | 85, 0.907 / 0.073 | 86, 0.843 / 0.083 | 102, 0.911 / 0.073 |
  | Tom J = 10, CPU | 16 | 188, 0.909 / 0.073 | 205, 0.892 / 0.078 | -- |
  | Tom J = 40 | 4 | 299, 0.856 / 0.100 | 295, 0.791 / 0.113 | 308, 0.857 / 0.101 |
  | Tom J = 40 | 16 | 479, 0.857 / 0.099 | 483, 0.807 / 0.108 | -- |

  At 4 visits it matches sampling with replacement in all four cases --
  ahead on the synthetic field, level on Tom -- in about the same time,
  confirming that the own-expert rule was what held the partition back.
  An expert now steps 12 to 87 times an epoch at 4 visits on Tom J = 40
  and J = 64, crowded ones the most. At 16 visits the many-visits drift of
  replacement returns (J = 16: 0.090 at epoch 40, 0.101 at 60; replacement
  0.111), which is item 1 below. The widest set is that of the assignment
  (23 at J = 64 against 19-21 with replacement), and peak device memory a
  little above replacement's (411 MB against 333 at J = 64, 460 against
  448 on Tom J = 40). What it adds over replacement: every row read once
  an epoch, an epoch's batches adding up to the bound, no inverse-
  probability scale, crowded experts taking more batches by construction.
  One seed: whether it should replace sampling with replacement as the
  default needs the replication the second round gave replacement.
- **Replicated over three seeds** (2026-10-07; seeds 1-3, 4 visits, both
  designs rerun on the GPU under the current code, scores of the
  prediction by expert):

  | case | with replacement: mean, s, MB | assignment, every active expert: mean, s, MB | assignment minus replacement, per seed |
  |---|---|---|---|
  | J = 16 (rmse / CRPS) | 0.094 +- 0.005 / 0.125 +- 0.004, 133, 118 | 0.093 +- 0.005 / 0.125 +- 0.005, 145, 135 | rmse -0.0022, -0.0014, -0.0021 |
  | J = 64 | 0.095 +- 0.004 / 0.126 +- 0.001, 927, 325 | 0.092 +- 0.004 / 0.126 +- 0.001, 987, 381 | rmse -0.0029, -0.0021, -0.0027 |
  | Tom J = 40 (AUC / Brier) | 0.854 +- 0.003 / 0.101 +- 0.001, 308, 447 | 0.856 +- 0.001 / 0.100 +- 0.001, 310, 463 | AUC -0.0014, +0.0007, +0.0056 |

  The assignment is ahead on rmse in all six synthetic pairs, by about
  0.002, and level or ahead on CRPS in all six; on Tom level or ahead on
  Brier in all three and on AUC in two. It costs 6-9% more time on the
  synthetic field and none on Tom, and 4-17% more device memory, its
  widest set being the larger. (One replacement run on Tom, seed 2, shared
  the GPU with another training job and took 496 s; its score is
  unaffected and the time above leaves it out.) The seed-1 reruns check
  the default path: sampling with replacement gives the second round's
  numbers under the current code -- 0.09191149854906935 against
  0.09191149854907349 at J = 16, 0.09664179726490743 against
  0.09664179726491132 at J = 64, Tom identical -- the difference being
  the known drift between processes under default threading. **The
  assignment with every active expert stepping is `train_by_expert`'s
  default since 2026-10-07** (`sampling="assignment", stepping="active"`);
  sampling with replacement and the partition remain options.

Open, in the order they matter:

1. **A learning-rate schedule tied to progress**, for the experts and the
   shared parameters alike (item 3): counted per step, many visits freeze
   the experts while the shared parameters move on; on `train_svi`'s
   clock, the shared parameters freeze before they converge. A
   natural-gradient step held constant rises at 16 visits too (2026-10-09,
   "Natural-gradient steps for the experts" under *Settled by
   measurement*), so the decaying clocks are not the whole cause.
2. **Slots sized to memory, not to the largest set**: prediction memory
   goes with slots times rows a batch, so choosing the batch from a memory
   budget would let the packed groups keep every location's 99%.
3. **The rmse gap on the synthetic field** (0.015 at J = 16, 0.007 at 64)
   while CRPS is better by expert: unexplained.
4. **Batches sized to the experts**: training by expert draws N / (J x
   visits) rows a batch, so few experts make large batches and a peak
   above `train_svi`'s (5 experts on Tom: 537 MB against 339). Batch
   sizes by each expert's total weight, against equal sizes with the
   inverse-probability scaling, were in the plan of record and never run
   with replacement; under the partition they were run and changed
   nothing (fourth round).
5. **The five refused nodes**: `AdditiveGP`, `UncertainInputGP`,
   `GradientConstrainedInput` (and directional data), `RadialTrend`,
   `GaussianMixture`.

**Done — Check `AdditiveGP`'s realizations** (settled in 0.10.17: its
realizations draw the residual from `BasicGP`'s features over all the
dimensions, so they miss the averaged kernel's correlation, and the class
was deprecated rather than fixed; noticed 2026-10-30, building
`TaperedGP`; found by reading the code, not measured). `BasicGP._feature_kernel`
returns True for it: it has no override and inherits
`_CONDITIONED_SECOND_MOMENT = True`, where `MultiStructureGP` sets the flag False,
and the comment on `_feature_kernel` says both keep the gap. But `_feature_basis`
draws frequencies `[J, d]` and `_features` projects all `d` dimensions at once,
random features of a product of the dimensions' kernels, where
`AdditiveGP.covariance_matrix` is their mean. So at a certain input its
realizations' residual should carry the product kernel's correlation, with the
right variance at each point. To do: compare the sample covariance of its
realizations at nearby pairs with `k12 - k1 (K+D)^-1 k2` (the same comparison
`test_pair_covariance.py` makes for a `BasicGP`), and check `_pathwise_simulate`
at an uncertain input. If it is wrong, either `_feature_kernel` returns False, so
it keeps the gap as `MultiStructureGP` does, or the features are drawn per
dimension. `TaperedGP` refuses it as a taper meanwhile (`_taper_refusal`), which
can go once this is settled.

**Done — Deep moments without the quadrature** (agreed 2026-11-02 from the
research project's report on the expected kernel's closure, `kq_closure.tex`;
**released in 0.10.0**). `GPOptions(deep_moments=)` chooses
how a GP node whose own inducing points are uncertain takes its variance:
`"quadrature"` (what a save made before keeps), `"hinge"` (the default for a
new model), `"blur"` and `"bound"`, the last three without nodes. The end is
fast cross-validation, which needs a smooth objective; this step is fast
training and prediction. `"bound"` was to be the default and was measured
out of it (2026-11-02, chapter 5's model, 16 experts of 100 points, a
training step on the GPU / on the CPU with XLA): the Gaussian kernel 1307 /
2042 ms under the quadrature, 526 ms under the hinge, 477 / 249 under the
blur, **2816 / 3946 under the bound**; the Matérn 3/2 3655 / 5899 under the
quadrature, 1454 and 1285 under the hinge and the blur, over 290 s / 51 s
under the bound. Its exact `alphaᵀ Psi alpha` is elementwise over every pair
of inducing points, for every pair of the kernel's components (36 for the
Matérn family), at every location of every expert; XLA's fusion on the CPU
does not save it, while the quadrature's `m²` work is matrix products. The
hinge's objective is the closest to the quadrature's (−3903 against −3913
after 21 steps; the blur −3933, the bound −3998). The realizations follow
the form: every draw takes the residual the form reports. Drawing the
hinge's with the quadrature's per-draw clamp was the plan and was measured
out of it -- on `test_full_variance.py`'s GP on a GP the ensemble carried
1.165 of the hinge's reported variance (the first-order kernel overstates
`k B kᵀ` for draws far out); on the residual it reports, 0.93. The blur's
ensemble carries 1.02 of its variance, the bound's 0.88 (0.95 with the
coordinates read beside the GP): the bound's spread holds the inducing
points' own spread given the input, `alphaᵀ R_n alpha`, which a draw at the
conditioned kernel leaves out. The manual's three deep chapters, run under
each form with the Gaussian kernel at their deep nodes (GPU, chapter time
quadrature / hinge / blur / bound): chapter 5 234 / 133 / 124 / 368 s,
positive everywhere under all four; chapter 16 480 / 381 / 371 / 654 s,
metals within 0.01 of each other, the bound's rock a little behind (mean
kappa 0.39 against 0.41-0.42); **chapter 17 reverses under the bound** --
its walk trained to a reach of 0.02 (0.14-0.16 under the quadrature and the
hinge, 0.11 under the blur), the deep map turned into the stationary one and
scored below it (IoU 0.742 against 0.769, two bodies), the deep objective
ending at −105.4 against the stationary −94.9. The bound charges for
uncertain inducing inputs, through its majorant divergence and the
`alphaᵀ R_n alpha` in its spread, and a walk is exactly what makes them
uncertain, so before the bound serves cross-validation on a walk this needs
an answer. Under the blur the deep objective also ends below the
stationary one (−103.8), its maps still ahead. The manual runs the hinge.
What it leaves open, each its own item when taken up:
- *A cheaper exact spread for the bound.* Dimensions certain everywhere (a
  `Concatenate`'s coordinates) factor out of the pairs as plain kernel
  values, halving the work on chapter 5's model; fewer Matérn components
  (the item "Fewer components for the Matérn kernels' expected kernel") cut
  the 36 pairs. Neither brings it under the hinge.
- *Minorants for the other likelihoods.* `"bound"` is a lower bound on the
  evidence only under a Gaussian likelihood, two layers and one expert;
  elsewhere the likelihood reads the moments through its Gaussian stand-in
  and the objective is a closure. The report's minorants keep it a bound: a
  logistic Bernoulli with curvature 1/4, a Student-t with `(nu + 1) / (nu
  s²)`, a Laplace through Jensen's `E|y - f| <= sqrt((y - mu)² + v)`; a probit
  with curvature 1 is unconfirmed, and a Poisson with a log link has none. A
  method on each likelihood beside its quadrature, so a model chooses.
- *Fast cross-validation*, the end goal: it needs second derivatives of the
  bound, which the compiled Ψ's custom gradient gives (checked against
  differences of the gradient).
- *`MultiStructureGP`* keeps its own rule (`_CONDITIONED_SECOND_MOMENT =
  False`, the plain `1 - k (K + D)^-1 kᵀ` at an uncertain input), so its
  variance takes no part of the spread over its inducing points at all.
- *`AdditiveGP`* averages its kernels over the dimensions, where the
  conditioned quadrature and the closed forms multiply them: under the
  quadrature it is read as the product kernel, which is not its kernel (the
  item "Check `AdditiveGP`'s realizations" above is the same mismatch).
  Refused under `"hinge"` and `"blur"`, the quadrature with a warning under
  `"bound"`. Not used in practice: internal in the catalogue since 0.10.0,
  a candidate for deprecation.
- *The rational quadratic under `"bound"`* takes the quadrature, with a
  warning: its 48 components and constant part make 1176 pairs.
- *Several outputs* share the input and the inducing points, so their
  spreads are correlated; the forms keep each output's alone, as the
  covariance between outputs is kept nowhere (see "Covariance between a
  node's outputs" above).

**Superseded — Merging subcompositions** (requested 2026-09-10). *Superseded
(2026-11-17)*: a shorter assay suite is parts missing in some rows, which
`MassFractionVariable` (0.10.13) keeps and the censored likelihood with
missing parts (below) will score inside one composition, with no second
variable and no join. Kept for the record. Some
compositional data sets are missing data in a structured way: the same
elements unassayed in a large share of the samples, as a campaign that ran
a shorter suite leaves them. `_prepare_composition` marks a row missing
entirely when any part is missing, so one composition over every element
throws those samples away, and modelling the sparse elements as a separate
variable gives up the closure. The proposal: two compositions. The
*master* holds the elements every sample has, the partially missing ones
aggregated into its rest (`rest=True` already does that for whatever is
not listed). The *subcomposition* holds the partially missing elements as
shares of the master's rest, trained only on the samples that carry them.
Correlations between the two sets of latent variables may link them. After
prediction the two are joined realization by realization: the master's
rest `r` in each realization is split into that realization's
subcomposition proportions `q`, part *i* becoming `r·q_i` of the whole,
and the prediction, the quantiles and both variances are taken over the
joined realizations -- never the product of the two predictions, which
drops whatever correlation links `r` and `q`.

What exists: two compositional variables on one container, each with its
own likelihood and warping, on two leaves of one tree (0.6.10). A shared
parent is what correlates them, and it is also what pairs their
realizations: realization *k* of a shared parent is the same in every leaf
(the item above), while two separate GP leaves draw independently since
the node-keyed draws. A sample without the partially missing elements is a
missing row for the subcomposition's likelihood, which training already
skips. `container.derive` already applies a function once per realization,
walking the realizations in bands.

What it needs: (1) the subcomposition's own rest -- what the master's rest
holds beyond the partially missing elements -- without which the split
would hand the whole rest to them. Building it means dividing those
elements by the master's rest in fractions of the whole, with the crowding
problem `_prepare_composition` already settles for a rest (samples where
they account for all of it or more). One constructor taking both groups
from one table is the natural door, units carried as 0.6.10 carries them.
(2) The join, into one `CompositionalVariable` holding every part in its
own unit -- `derive` would give loose continuous variables, one per part.
(3) Block support: a block's stored realizations are averages over its
sub-blocks, and the average of a product is not the product of the
averages, so on a block model the join belongs inside the prediction, per
sub-block, before `_aggregate`; on points the stored realizations suffice.

Gate: Jura's seven metals with two hidden over a spatially contiguous share
of the samples, as a shorter campaign would leave them. The joined model
against one composition over the complete rows only, with the full-data
model as the ceiling: rmse, CRPS and coverage on the hidden elements, the
common elements no worse, and every joined realization summing to the
whole.

*`ScaledSimplex` items* (found 2026-11-13, reading `warping.py` at
`8b43333`). Analysis, proofs and scripts are in the research project
"Alternative CoDA transformations" (`report/main.tex`, `verification/`). The
notation throughout: `m` is the `scale` (mean composition of the complete
rows), `zeta = x/m` the latent, and `D` the number of parts.

**Done — `ScaledSimplex.forward`'s log-determinant is off by `-log D`
against `CenteredLogRatio`** — done in 0.10.13, and `PowerSimplex`
reports the factor onto the same plane. Both backward maps ignore a latent shift
along `1` (`softmax(z + c)`, and `ScaledSimplex.backward(zeta + c)`), so for
both the latent space is effectively the plane `1'v = 0`, and the factor
that makes their objectives comparable is the one from the data plane
`1'x = 1` onto it along `1`. That is `-sum(log x) - log D` for the clr
(what `CenteredLogRatio` reports) and `-sum(log m) - log D` for
`ScaledSimplex`, which reports `-sum(log m)`. The missing term is a constant
that does not depend on `m`, so fitting is unaffected even with a
learnable `m` (item below); only cross-warping comparisons move, by
`-log D` per row. (An earlier note in the research report put the gap at
`log||m|| - 0.5 log D`; that was the factor onto the image plane
`m'zeta = 1` measured orthogonally, the wrong section for a map that
discards the direction `1`. Checked symbolically for D = 3, 4 and by Monte
Carlo of the pushed-forward density to within 2%.)

**Done — `ScaledSimplex.backward` leaves its zeros at about `1e-17`** —
done in 0.10.13: the threshold that replaced the shrink reads a part
within rounding of it as exactly zero, and a zero sent out and back
comes back 0.0. After
the shrink, the binding part is exactly 0.0 in only 71% of infeasible
latents (20,000 draws, D = 5). Code that tests `== 0` misses the rest.
Setting the arg-max part of `shift` to 0 makes them exact.

**Done — `ScaledSimplex` cannot produce two zeros at once** — done in
0.10.13: its way back is the threshold below (a weighted sparsemax, one
sort), with no compatibility kept for saves that used the shrink (the
user's call). The shrink moves
an infeasible point along the ray to `m`, which leaves the simplex through
the interior of a facet unless it passes exactly through a lower face (a
vertex at D = 3, an edge at D = 4): probability zero. Of 400,000
`N(1, 1.5² I)` latents at D = 5, 82% get one zero and none get two. A
retraction that agrees with the current one wherever the latent is feasible
and gives every face positive mass is the threshold
`x = m * max(0, zeta - tau)`, with `tau` set by a sort so that the parts
sum to one: a weighted sparsemax (Martins & Astudillo 2016), and exactly
the projection onto the simplex in the chi-square metric
`sum((x - r)²/m)`. On the same draws it gives 0–4 zeros with shares
18/43/30/8/1%. It keeps `backward(forward(x)) = x` and the shift
invariance. Read as a model, a part is zero when its latent falls below a
threshold common to the row, a Tobit with a shared cut-off, which is what
the censored-likelihood item above would then score.

**Done by another route — Keep the partial rows under `ScaledSimplex`,
with a (D−1)-wide latent.** *`MassFractionVariable` keeps the partial rows
and `CensoredSimplex` scores them (0.10.13); the (D−1)-wide latent was not
built.* The goal is always the full composition of mass or volume (user,
2026-11-13): a row with some parts unassayed is a set of exact shares of
the whole plus a known remainder, never a re-closed subcomposition. Today
the row is dropped whole (`_prepare_composition`, and `log_lik` averages
`has_value` over the row for any mixing warping). The latent should be
(D−1)-wide, as `PCA` already does: `zeta = 1 + E t`, with `E` an
orthonormal basis of `m'v = 0`, so every `t`, its noise included, keeps
`m'zeta = 1` and only non-negativity is left to the retraction. A partial
row then observes the linear functionals `zeta_O = 1_O + E_O t`, scored as
`N(zeta_O; 1_O + E_O f, sigma² E_O E_O')`: not elementwise, but closed
form. Conditioning `t` on `zeta_O` keeps the observed parts exactly and
fills the known remainder for any nugget (errors < 4e-15). The D-wide
latent with an iid nugget moves the observed parts (median 0.004 at
nugget 0.01) and `backward` then has to repair it by projection. In an iid
test (D = 5, two parts hidden in half the rows, 30 reps) the hidden-part
rmse was 0.026 / 0.030 (D−1) against 0.029 / 0.043 (D) at nugget 0.01 /
0.1, and the `zeta` route beat alr on data with zeros, 0.025 against 0.043.
It also needs a `rest` that is missing when any listed part is. The
linearity holds at α = 1 only (see the Box–Cox item).

**Done — A Box–Cox family of `ScaledSimplex`, trainable with zeros
(weighted entmax)** — the warping is done in 0.10.13 as
`warping.PowerSimplex(size, alpha, fixed)`; the censored likelihood too,
as `CensoredSimplex` (next item). The threshold is found by sorting -- the breakpoints
where a part reaches zero fix which parts stay positive exactly -- and a
Newton step on the log of the sum on that segment, closed forms at 0
(softmax) and 1 (`ScaledSimplex`), the Jacobian `diag(g) - gg'/sum(g)`
given by one implicit step; no closed form exists for a general power
(the equation is a polynomial of degree 1/α). Zeros are refused below a
fixed power of one, which the censored likelihood will lift. **Trained
under the usual likelihood, α is biased toward the middle**: from a start
of 1 it settled at 0.44, 0.58 and 0.89 for true powers of 0.25, 0.5 and 1
(3000 iterations, D = 4, n ≈ 400-500, rows with zeros left out; 0.41,
0.56, 0.86 with no `ZScore` after it), passing near the truth early and
then drifting up -- so it is fixed by default.
*Gate, 2026-11-17* (`docs/benchmarks/power_simplex.py`: D = 4, 600
rows, a fifth held out, three seeds, training on the rows without a zero
and scoring every held-out row): at the true power, `PowerSimplex` has the
best CRPS where the power is below one -- 0.0286 against 0.0305
(`ScaledSimplex`) and 0.0310 (CLR) at 0.25, 0.0306 against 0.0328 and
0.0374 at 0.5 -- and the 90% coverage nearest nominal (0.919 and 0.892).
At 1 it is `ScaledSimplex` to the bit; CLR's CRPS is lower there (0.0435
against 0.0446) and its coverage 0.729 against 0.844. Zeros are where the
usual likelihood shows its limit: trained without the rows that hold
them, the power model samples a zero in 15% of rows at 0.5 where 28% of
the held-out rows have one -- which is the censored likelihood's job.

Forward `w = ((x/m)^α - 1)/α`, elementwise; backward
`x = m * [1 + α(w - τ)]_+^(1/α)`, `τ` by bisection so the parts sum to one.
The backward is `argmax_x w'x - Ω(x)` with `Ω` half the Cressie–Read power
divergence of `x` from `m` (λ = α): Pearson chi-square at α = 1, where it
is `ScaledSimplex` with the threshold retraction above, and
Kullback–Leibler at α = 0, where it is softmax / `CenteredLogRatio`. So it
is a weighted α-entmax (Peters et al. 2019, entmax parameter 1 + α), and
the sparsemax construction (Martins & Astudillo 2016; Blondel et al. 2020)
carries over. The Fenchel–Young loss `Ω*(w) + Ω(x) - w'x` is convex in
`w`, finite at zeros, and has gradient `backward(w) - x`. It trained a
17-feature transect fit with 6% zeros in 178 L-BFGS steps, rmse 0.023
against the truth and 97% of zero/non-zero calls right. It is a loss, not
a likelihood. The likelihood counterpart is exact and cheap. With iid
latent noise, the threshold `τ` is the latent shift `backward` ignores and
is integrated out in one dimension, so a row with positive parts `P` and
zeros `Z` scores
`log[sum_P g / (sqrt|P| prod_P g)] + log ∫ prod_P φ(b_k + c - η_k)
prod_Z Φ((c - 1/α - η_k)/σ) dc`, with `g_k = x_k^(1-α) m_k^α` and `b_k`
the Box–Cox value. That is a Gaussian factor in closed form times a
40-node Gauss–Hermite expectation. It matched Monte Carlo on vertices,
edges and interior (|z| < 1.5). Zeros enter only through `Φ`. The share
paid by part *j* is `∝ x_j^(1-α) m_j^α`, sliding from log-ratio (α = 0) to
`ScaledSimplex` (α = 1), and α is estimable from data with zeros. The
profile censored likelihood (n = 300, 29–40% rows with zeros, 20 reps)
gave 0.255 ± 0.015, 0.500 ± 0.016 and 0.982 ± 0.029 for true values
0.25, 0.5 and 1. log-det on zero-free rows:
`-sum(log g) + log(sum g) - log D`. This supersedes the closure-based
α-family written here earlier the same day (its shares had an extra term
and it had no training loss with zeros). A trainable α is one scalar on
the warping; the censored term is the Tobit item below, specialised.

*Follow-up, 2026-11-14.* A separate report in the same project
(`report/scaled_simplex_entmax.tex`) carries the items below. Its
density is measured on the `|P| - 1` free coordinates of the positive
shares, so the `sqrt|P|` above drops out. Scripts: `experiments/censored.py`;
checks: `verification/censored_general.py`, `censored_noise_warping.py`.

**Done — Extend the censored likelihood: per-part σ, per-sample σ and
missing parts.** *Built 2026-11-19 for 0.10.13 (experimental; gates passed, see the changelog), from the plan agreed that day*:
`likelihood.CensoredSimplex`, a `Gaussian` subclass (one noise per part,
Gaussian noise only) with `_PARTIAL_ROWS = True`, accepting `mass_fraction`
and `compositional`; its warping is `PowerSimplex` or `ScaledSimplex`
followed by any increasing elementwise links defined on the whole line
(declared per class; `Log`, `BoxCox`, `Softplus` refused). Trained by Monte
Carlo over the latent realizations; each row's `tau` integral by
Gauss-Hermite about a centre and width linearized from the links (exact for
affine links), in log space; hidden parts by faces -- one positive part
closed, two by Gauss-Legendre, three or more by seeded Sobol points --
with more than six hidden parts left out and `R = 0` scored as zeros;
the common shift left to the GP prior; the likelihood starts its own links.
Node counts measured against a dense reference (1e-3 nats a row). Gates:
every row form against brute force; alpha trained through a model;
`docs/benchmarks/censored_simplex.py` against `Gaussian` + `PowerSimplex`
(CRPS, coverage, the share of rows with a zero; never the bound, the
measures differing by zero pattern); batch invariance and a save. Detection
limits, per-sample sigma and other noise families wait. Found while
building it: four or more positive hidden parts need about 4096 Sobol
points for 1e-3 nats a row, far too many for training, so `max_hidden`
defaults to 3; the intervals over-cover (0.97 of a 90% one) on the gate's
data, not yet explained; the partial rows bought no measurable skill there
at four times the cost; and training cost about eighteen times
`Gaussian`'s on the complete rows. Profiled the same day: the guide passes
and the log-CDF over every part were cut (changelog), a step 2.2-2.6x
faster, now 7x `Gaussian`'s on complete rows and 30x on the gate's mix.
Left: the closed form of a row with only positive parts under affine links
(an exact Gaussian integral in the shift, still taken on 24 nodes), the
full-row evaluation of non-affine links (2-3x an affine one), and the
single thread TensorFlow gives these operations; XLA cannot compile the
unrolled face loops. *How it fits the code (2026-11-17)*: a likelihood class
of its own, after the user's planned Variable for compositions with zeros
and missing parts -- `MassFractionVariable`, built in 0.10.13: zeros arrive
as `y == 0` with `has_value` 1, a missing part as `has_value` 0, through
the per-column mask both trainers already batch, and the likelihood sets
`_PARTIAL_ROWS = True` so the model stops collapsing partial rows. The
Variable supplies each row's pattern (positive,
zero, missing, later a detection limit); the warping supplies `b_k`,
`g_k` and the threshold `-1/α` (`PowerSimplex`, or `ScaledSimplex` at
α = 1) and must be applied to the composition itself, only elementwise
links after it; the likelihood integrates `τ`. It starts the warping
without `PowerSimplex`'s refusal of zeros. With `σ_k` per part, the Gaussian factor in `τ` stays
closed form, with precision `Λ_P = sum_P σ_k^-2`. Each zero becomes
`Φ((τ - 1/α - η_k)/σ_k)`, and `σ` may also vary by row. A row with
unassayed parts `M` and known remainder `R = 1 - sum_O x_k` adds a
factor `h_M(τ)` inside the same one-dimensional integral. For `|M| = 1` it
is one density, and it equals the completed row exactly. For `|M| = 2` it
is an interior integral over the split of `R` plus two boundary terms, one
for each hidden part being zero. All forms matched Monte Carlo
(|z| < 2.3). This is the Box–Cox-family counterpart of the partial-rows
item above, valid for every α, not only α = 1.

**Superseded — Samples of different volume (support).** *Superseded on 2026-12-08 by
`docs/support.md` for everything but the grain-count law; the nugget
there is a micro-range field rather than `v0/v`, which it tends to.* For a sample of `v`
independent cells of volume `v0`, the latent noise variance is
`σ²(v) = σ_a² + σ_0² v0/v`, i.e. assay error plus a nugget that averages
out. For α < 1 the back-map is non-linear, so the delta method also gives
a mean drift `η(v) ≈ η_∞ + d/v`, with `d_k = ½ b_k''(μ_x) Var(x_k)`. This
is Gy's fundamental sampling error carried into the latent, and it gets
*more* accurate as `v` grows. Spatially structured variability inside a
sample (range ρ) behaves the other way. Its within-sample dispersion
variance grows with `v`, and one block-averaged latent per sample leaves
an error of 0.008–0.021 in the shares for `v ≥ ρ` (α = 0.5, ρ = 8 cells),
even with second-order corrections. Splitting the sample into sub-blocks
of length ≲ ρ/2 gives ≤ 0.005. That is the same discretisation geoML would
use for block support, with `σ(v)` and the drift handling only the nugget
inside each sub-block. The ρ/2 rule comes from one case.

**Done — Evidence that the current `log_lik` is biased on data with zeros.**
*Its recommendation was carried out by `CensoredSimplex` (0.10.13).*
The current `log_lik` scores `forward(x)` as an exact latent value: zeros
at `-1/α`, and `D` independent Gaussians. Fitted to data simulated from
the censored model (D = 4, N = 500, 20 reps), it underestimates the noise
s.d. (0.83 and 0.80 of the truth at α = 1 and 0.5). It also predicts too
few rows with a zero: 13% against 23%, and 18% against 36%. Laplace is in
between (0.95 / 0.94; 19% / 28%), and the censored fit is calibrated
(1.00 / 1.01; 23% / 36%). The censored model is correctly specified here,
so this measures the size of the bias, not performance on real data.
Recommendation: once zeros are allowed, the censored likelihood replaces
the current score for this warping, with the noise family chosen inside
it. Without zeros it reduces to the current Gaussian score with the
dropped direction removed (see the latent-score item above).

**Done — Stochastic EM as an alternative to `CensoredSimplex`**
(requested 2026-12-03).

*Built 2026-12-06 for 0.11.0 as `VGPNetwork.train_sem`, which trains
`CensoredSimplex` under mixing links (E5); results in
`docs/censoring-and-em.md`.*

*Planned 2026-12-06, widened to detection limits and partly missing rows:
`docs/censoring-and-em.md` is the plan; the text below is the record it
started from.*

*Why.*
- `CensoredSimplex` accepts after the simplex warping only elementwise
  links defined on the whole line (`_simplex_and_links`), so no PCA,
  whitening or other mixing normalization can follow it.
- A normalization fitted to the data sees `forward(x)`, which has an atom
  at `-1/alpha` from the zeros and no values for hidden parts. It looks far
  from Gaussian even when the latent is exactly Gaussian.
- `CensoredSimplex` trains at 7x `Gaussian`'s cost on complete rows and 30x
  on the gate's mix.

*The idea.* Alternate two steps instead of integrating:
- **E-step:** draw each row's unseen latent from `p(w | x, theta)`: the
  shift `tau` on a grid, every zero from a normal truncated below
  `tau - 1/alpha`, and the split of the remainder `R` between hidden parts.
- **M-step:** train the ordinary `Gaussian` likelihood on the completed
  latent rows, each of a row's `N_imp` copies weighted `1/N_imp`.

The completed rows are draws of the latent itself, so any warping chain can
follow, mixing ones included. The algorithm is standard stochastic EM / data
augmentation (Celeux & Diebolt 1985; Tanner & Wong 1987 [unverified]); only
its use here is new to the package.

*Evidence.* From the research project (`scaled_simplex_entmax.tex`,
Section 10; `experiments/resampling_vs_censored.py`): D = 4, alpha = 0.5,
N = 400, 18% of rows with a zero, 30% with two hidden parts, 10 reps.
| fit | sigma / true | rows with a zero (data 0.182) |
|---|---|---|
| exact censored likelihood | 1.010 | 0.175 |
| stochastic EM (`N_imp = 10`, 40 cycles) | 1.008 | 0.175 |
| donor imputation of the hidden parts, then censored | 1.025 | 0.184 |
| donor imputation, then the plain warped `Gaussian` | 0.877 | 0.098 |

Imputing hidden parts alone fixes the missing parts, not the zeros. The
latent completion fixes both. This is one simulation, well specified for the
censored model.

*Hooks that already exist (0.10.18).*
- `Gaussian.log_lik` multiplies each row's log-density by the float
  `has_value`, so a copy with `has_value = 1/N_imp` is already a weighted
  row. `total_data = sum(has_value)` keeps the minibatch scaling consistent.
- `_set_data` swaps in a new container and reuses the traced step, as
  cross-validation does.
- `_data_log_lik` already draws `f` at the rows (`leaf.predict(...,
  n_sim=...)`). Those are the draws of `q(f_n)` the E-step needs; the noise
  and the links come from the likelihood.

*Shape of the feature (a sketch).* An outer loop, for example
`model.train_sem(cycles, iterations_per_cycle, n_imp=1)`. Each cycle:
1. E-step in NumPy, at the original rows.
2. `_set_data` with the completed copies at the same coordinates.
3. Warm-started `train_full` or `train_svi`.

The trained variable is the latent row with a `Gaussian` whose warping is
only the links after the simplex warping. `PowerSimplex` / `ScaledSimplex`
appears in the E-step and in prediction, where `backward` puts the zeros
back. `n_imp = 1` with more cycles is classic stochastic EM and keeps the
data size; report parameters averaged over the last cycles.

*The E-step by the kind of link.*
- Elementwise links: independent draws per row (what the simulation did).
- A linear mixing link: Gibbs sweeps over `tau` and the censored and hidden
  parts, each a truncated normal given the others.
- A nonlinear mixing link: Metropolis-within-Gibbs.

The chain's state carries over between cycles, so a few sweeps per E-step
are enough.

*Cautions.*
- The weighted bound is not the observed-data likelihood. It is not
  comparable across cycles, so convergence is read from the parameters,
  and held-out scores still need `CensoredSimplex`'s likelihood or CRPS.
- The common shift stays unidentified; the GP prior or a centring step
  fixes it, as now.
- A weight column in the data container would be cleaner than overwriting
  `has_value` after `_set_data`.

*Gates.*
- Match `CensoredSimplex` on `docs/benchmarks/censored_simplex.py` (CRPS,
  coverage, the share of rows with a zero) at a lower training cost.
- Then a case `CensoredSimplex` cannot fit: `PowerSimplex` followed by a
  mixing normalization, against the same data without zeros.

**Done — `CensoredSimplex` under a link that drops one dimension** (raised
2026-12-12, in conversation; reasoning only, nothing measured).
*Built 2026-12-13 for 0.12.0, under `train_sem` (`docs/censoring-and-em.md`,
December 2026).* Links declare `dropped_directions()` and
`residual_variance()`. A one-signed dropped direction behind affine links
is pinned exactly: each row moves along its shift onto the plane the link
maps back to. That covers every row, so none is left out. Any other
dropped direction takes the probabilistic PCA residual, with a warning
where its sign is mixed. The completions were checked against brute force.
On one deposit, `PCA(9, 8)` by `train_sem` scores as the exact route at a
seventieth of its time (E8). The gate against the square `PCA` on E5's
data was not run. The exact route still refuses the link.
`_simplex_and_links` lets a mixing link after the simplex warping through
only when it maps D parts onto D (`size_in == size_out`, "needs it only to
be invertible"), so a `PCA` from D to D − 1 -- decorrelating the parts and
nothing more -- is refused. The rule is stronger than the E-step needs:

- **A composition carries D − 1 numbers at every α.** The way back ignores
  a shift of `w` along `1`, and the forward values lie on the surface
  `F(w) = Σ m_k (1 + α w_k)_+^(1/α) = 1` (`Σ m_k e^{w_k} = 1` at α = 0), a
  plane only at α = 1 (`Σ m_k w_k = 0`). `F` increases in every positive
  part, so a line along a direction `v` with non-negative components
  crosses the surface at most once, and a projection dropping such a `v`
  (`1` or `m`) is one-to-one on the data for every α. A zero's flat stretch
  below the threshold is its censoring, hidden anyway.
- **The E-step needs a proper density only along the coordinates it
  samples** (`stats/censored_sem.py`): the shift `tau` along `1`, plus one
  axis per zero or missing part. The projection's log-determinant is a
  constant there. The density is improper only where the dropped direction
  lies in a row's free span: for a complete row, only if it is `1`, where
  `tau` then moves neither the composition nor the latent and can be fixed
  rather than sampled; otherwise only with about D − 1 hidden parts, rows
  to leave out with a count, as rows past `max_hidden` are on the exact
  route.
- **A PCA fitted by variance** drops `m` exactly at α = 1 and, for other α,
  a direction near the surface's normal at the data (positive, but not
  guaranteed so). The safe reduction drops `1` explicitly -- centre each
  row, then rotate within `1'v = 0`, the clr's choice -- lossless at every α.

*To do.* Accept a link from D to D − 1 after the simplex warping (a fitted
`PCA` checked for a dropped direction of one sign, or the centred form);
fix `tau` where the dropped direction is `1`; leave out the rows whose free
span holds it. *Gates*: against the square `PCA` on E5's data
(`docs/censoring-and-em.md`), CRPS and the share of rows with a zero; the
completions against brute-force rejection sampling for a few patterns of
zeros and missing parts, as the square links were checked.

**Done — *[geostat]* Censored observations (a Tobit likelihood).** Plan
*Built 2026-12-06 for 0.11.0: the `censoring` column, the exact route
for elementwise chains and `train_sem` for the rest (E1: the Tobit term
beats substitution at both limits); `docs/censoring-and-em.md`.*
proposed and parked. An assay reported as `<0.01` is substituted with half
the detection limit by universal practice, and that biases exactly the low
tail every cut-off calculation reads. The contribution is
`log Φ((warped(dl) − μ)/σ)` — the latent quadrature `log_lik` already takes,
integrating a CDF instead of a density; interval-censored is the two-term
version. Structurally it is partial missingness, so `warping.elementwise`
already says when it is admissible. What it needs: a censoring mask that
reaches the likelihood, a `censored` role in `drillhole.py`, and a decision
on what `predict_measurements` reports below the limit. The open design
question is the user's fan-out alternative — K rows per censored
observation combined by log-sum-exp — against the direct term.

*The mechanism already exists, half-built.* `_Variable.training_input(idx)`
is the one channel by which a variable hands the likelihood something per
row at training time. Its payload today is dead: the only producer is
`RockTypeVariable`, whose `is_boundary` both categorical `log_lik`s take in
their signature and have never read. Its *door* is live —
`DerivedVariable` overrides it to refuse a derived variable at the training
door. So a censoring mask is not a new mechanism but the first real payload
this one carries. Two things to fix when it becomes load-bearing:
`train_svi` passes empty dicts instead of `training_input(idx)` (a
commented-out attempt sits beside it), and `training_input()` is called once
for the whole data set in `train_full`, so the per-batch indexing has never
been exercised.

**Done as category maps — *[geostat]* Truncated plurigaussian.** The lithotype rule encodes
which domains may touch which, which is real geological knowledge
`CategoricalGaussianIndicator` cannot express — it treats categories
symmetrically. The maths fits: the likelihood is an orthant probability over
two correlated latent Gaussians, and the Sobol machinery already integrates
things of that shape. The hard part is the interface for the rule diagram,
not the integral. Weigh against what the indicator formulation already buys
and PGS has no equivalent of: contacts as the zero level set of `ind_skew`,
which the block refinement and the surface extraction both read. Reopens the
shelved transition-counts diagnostic in §3, which shares the rule.
*Built 2026-12-05 as category maps from a contact graph
(`CategoryMapIndicator`, `ContactGraph`, experimental in 0.10.20):
`docs/category-maps.md`, with the measurements. Open there: restarts of a
simplex branch, trained thresholds, rings around a junction.*

**Done — Experts with fixed weights** (requested 2026-11-03; **built
2026-11-06** for 0.10.6 as `GPOptions(expert_weights="coverage",
expert_temperature=, expert_blend=)`, the record and the measurements in
`docs/expert-weights.md`: better on Tom East and the folded vein's walk,
4-7% worse rmse on Walker and Jura, a GeoScape walk network's prediction
5x faster at half the memory; fixed weights are the default for a new
model wherever the network takes them, by the user's choice. Left
open: a reference length tied to the kernel's range rather than to the
inducing spacing, which Walker's long range suggests. Found on the way: on a GPU, Tom East's 20 m grid predicts in 9.0 s
under the variance rule with XLA and in 1.3 s with XLA off -- a second
call, so not a first compilation -- against 0.93 s under fixed weights
with XLA; not looked into.) What was asked: today
an expert's weight at a location is read off its own prediction there:
`_GPNode.get_expert_weights` gives each expert its explained variance over
the variance it leaves, normalized over the experts (`_blend`; under the
second moment `1 - explained`). The weights therefore move with training
and with the input's uncertainty, and every expert is predicted at every
location to compute them. Fixed weights would be a function of the
location alone, set when the experts are built -- a partition of unity over
the experts' regions -- so that a location reads only the experts whose
weight is not zero there. To settle before building: what fixes them (the
inducing points' clusters, a taper over the overlap `experts()` and
`grid_experts` already make), whether they ride on the root as the expert
sets do, how they meet slots and prediction by expert, what a save records,
and the gate against today's weights (held-out scores, seams in a map, time
and memory on a many-expert model).

## 2. Fitting and initialization

**Closed — Gradient-free training experiments.** Closed against three conditions
in 2026-09-03 (see below) and kept here only for the part that survived: the
memory saving is real and available today, since taking the ranges off the
tape cuts peak GPU memory 3–4× and the step 1.5×.
