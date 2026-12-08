# The folded-ore and chapter 17 regressions (2026-10-19)

`fold_test.py` runs the deep model of the user's `non_stationary_test.py`
(2022 VGP article: three drillholes through a folded ore layer, a walked
field read by a Cubic GP, transform range 2) on whatever geoML is first on
the path, and counts the ore bodies (P > 0.5, 8-connected): one is the
fold, five are separate blobs. `ZERO_BIAS=1` fixes every GP node's bias at
zero. `ch17_test.py` runs chapter 17's deep model as the 0.8.0 chapter
wrote it (`PROPAGATION=marginal` reads the deep input by its marginals).
`fold_maps.py` and `ch17_maps.py` draw the saved maps.

Each version is a package folder on its own path, extracted with

    git archive <tag-or-commit> geoml | tar -x -C versions/<name>

and the user's 2025-09-08 copy (`Lab/geoML/geoML 2025_09_08`) as
`versions/snapshot/geoml` with `c8e4c52`'s `__init__.py`; then, from the
version's folder, `PYTHONPATH=versions/<name> python fold_test.py <name>
<seed> 2 <maps folder>`.

Findings (`figures/`): the fold holds in the 2025-09-08 copy and
`c8e4c52` and is lost in every release from v0.3.5 on, which gave every
GP node a trainable bias (the prior mean); fixed at zero, every version
since folds again. Chapter 17's 0.8.0 model is identical from 0.8.0 to
0.8.8 and changes at 0.9.0, the joint propagation, which the marginal
rule undoes to the digit. The report in `docs/reports/deep_second_moment`
has the numbers.

## The offset taper on the drilled vein (2026-10-31)

`fold_tapered.py` is the gate of roadmap item "the offset taper": the design of
`fold_drillholes.py` (same truth, holes and likelihood, a `BasicGP` at range 20
for the waste) with `latent.TaperedGP` for the ore, its tapers a `BasicGP` of
four columns on a 7 x 9 grid of its own at range 6, 500 steps, seeds 1 to 6. The
rows are in `figures/tapered_fold_results.jsonl`, the `GPWalk` rows the research
project's at `fcd2a02` (5 and 4 seeds).

| Holes | Ore node | IoU | Brier | Log score | Bodies | Beats stationary on all three |
|---|---|---|---|---|---|---|
| 5 | stationary | 0.790 | 0.0458 | 0.172 | 1.0 | |
| 5 | on the coordinates | 0.782 | 0.0473 | 0.174 | 1.0 | 0 of 6 |
| 5 | `Linear(4, unit_norm=False)` | 0.864 | 0.0316 | 0.167 | 1.2 | 5 of 6 |
| 5 | `Linear(4)`, unit norm | 0.767 | 0.0493 | 0.180 | 1.5 | 1 of 6 |
| 5 | `GPWalk` | 0.859 | 0.0287 | 0.101 | 1.0 | 5 of 5 |
| 3 | stationary | 0.701 | 0.0676 | 0.306 | 1.0 | |
| 3 | on the coordinates | 0.688 | 0.0706 | 0.308 | 1.0 | 0 of 6 |
| 3 | `Linear(4, unit_norm=False)` | 0.681 | 0.0796 | 0.448 | 2.2 | 0 of 6 |
| 3 | `Linear(4)`, unit norm | 0.500 | 0.1484 | 0.787 | 2.8 | 0 of 6 |
| 3 | `GPWalk` | 0.733 | 0.0544 | 0.239 | 1.0 | 4 of 4 |

With 5 holes and free weights the five good seeds reach bounds of -74.8 to -80.7
and IoU 0.880 to 0.888; seed 3 reaches -99.3 and 0.759. With 3 holes the node's
bound (-58 to -64) is above the stationary model's (-66.7) with worse scores. Run
with the research project's prototype (`Deep taper/experiments/tapered_node.py`),
seed 1 gives the node's bound to the third decimal over 100 steps.

## The folded vein drilled (2026-10-22)

`fold_drillholes.py` asks the question the three symmetric holes could not
settle: given a folded vein and drillholes through it, does the deep model
draw the fold better than a stationary one? The truth
(`figures/vein_truth.npz`) is the ore region (P > 0.5) of the ablation's
`m32_joint_dall001` map, a folded layer with a hinge and a second closure.
The holes are collared at the top and sampled every 0.2 m from the truth's
nearest cell. The two models are the same but for the walk: a base GP at
range 20 beside a Matern32 GP at range 2, which reads the coordinates
(stationary, a range per axis) or a walk over them (deep, an isotropic
reader). Both use the hierarchical indicator, `GPOptions` defaults (joint
rule, full variance) and 500 steps of the model's own optimizer.
`fold_drillholes_maps.py` draws the maps and `fold_drillholes_walk.py`
draws the walk (`predict_node` on the walk's start and end).

| scored against the truth | 5 holes, stationary | 5 holes, deep | 3 holes, stationary | 3 holes, deep |
|---|---|---|---|---|
| samples (ore) | 497 (131) | 497 (131) | 303 (87) | 303 (87) |
| accuracy | 0.940 | **0.962** | 0.912 | **0.929** |
| IoU of the ore | 0.790 | **0.859** | 0.701 | **0.733** |
| Brier | 0.046 | **0.029** | 0.068 | **0.054** |
| log score | 0.172 | **0.100** | 0.306 | **0.239** |
| bound | -104.0 | **-93.5** | **-66.7** | -69.0 |
| bodies (truth: 1) | 1 | 1 | 1 | 1 |
| seconds | 25 | 700 | 23 | 490 |

Seeds 1-3 agree to the third decimal (`figures/drillholes_results.jsonl`),
so each column is one result.

- **Five holes** (the default `HOLES`: four inclined, every hole cutting
  the vein two or three times, 11 intercepts; `figures/drillholes_5.png`).
  The deep model is better on every score and on the bound. It draws the
  upper limb as one band up to the surface, a sharp hinge and the
  lower-left limb at its thickness. The stationary model pinches the upper
  limb into a blob and swells the lower-left limb.
- **Three holes** near the article's, less symmetric (`holes=-4.5/5_-0.5/0_5.5/-8`:
  collars 4 and 6 m apart, the outer holes tilted 5 and 8 degrees opposite
  ways; `figures/drillholes_3.png`). The deep model is still better against
  the truth, by less, at a bound 2.4 nats lower. Neither finds the upper
  limb above the middle hole's first intercept. Both draw one body, where
  the article's symmetric holes gave the 0.9.4 deep model five blobs.
- **The walk** (`figures/drillholes_walk.png`) does not unfold the vein
  into a flat layer. In the reader's space the truth keeps its shape. The
  five-hole walk (amp 1.77) moves points by up to 0.33 transformed units
  and 0.13 on average, where the section is about 2.2 units wide. Most of that is in the hinge and along
  the right limb, pulling the limbs together across the waste between
  them, so the stationary reader above sees the intercepts closer than
  they are on the section. The three-hole walk (amp 1.39) moves points
  0.17 at most and 0.05 on average, barely bending the holes. The deep
  model's gain is a local change of spacing, a non-stationary range, not
  a restoration of the fold.

### The walk's reach (2026-10-22)

The reach, `step * n_steps * amp`, is how far the field can carry a point:
its strength. On the three holes, seed 1 (which has matched seeds 2 and 3
every time), five deep arms vary it:

| 3 holes | reach | accuracy | IoU | Brier | log score | bound | bodies |
|---|---|---|---|---|---|---|---|
| stationary | - | 0.912 | 0.701 | 0.068 | 0.306 | -66.7 | 1 |
| deep, default | 0.14 (trained) | 0.929 | 0.733 | **0.054** | **0.239** | -69.0 | 1 |
| deep, `step=0.03` | 0.14 (trained, amp 0.46) | 0.924 | 0.714 | 0.058 | 0.257 | -67.9 | 1 |
| deep, `step=0.1` | 0.21 (trained, amp 0.21) | **0.931** | **0.740** | 0.057 | 0.282 | -72.7 | 1 |
| deep, `amp=5` | 0.15 (trained, amp 1.52) | 0.927 | 0.723 | 0.056 | 0.259 | **-66.5** | 1 |
| deep, held at 0.5 | 0.5 | 0.924 | 0.718 | 0.059 | 0.299 | -94.7 | 1 |
| deep, held at 1.0 | 1.0 | 0.860 | 0.518 | 0.127 | 0.680 | -103.6 | 3 |

The two held arms ran as `amp=5,fix_amp=1` and `amp=10,fix_amp=1`, before
`GPWalk(reach=)` existed; they are `reach=0.5` and `reach=1.0` now.

- **The bound chooses a short walk.** Offered a longer step or a larger
  starting amplitude, training takes it back: the reach lands between
  0.14 and 0.21. The input's range trains with it, so the section is
  about 2.8 transformed units wide in the default model and about 4 in
  the others, and a walk's moves relative to the section's width stay
  about the same.
- **The best bound is almost stationary** (`figures/drillholes_best_maps.png`,
  `drillholes_best_walk.png`). The `amp=5` arm moves points by 0.17 at
  most and 0.04 on average. Its map is the stationary model's with sharper
  edges.
- **Held at 0.5** (`figures/drillholes_reach_walk.png`, third row;
  `drillholes_reach_maps.png`), the walk bends the holes into S-shapes and
  gathers the middle hole's intercepts at the hinge, as the walks of the
  releases before 0.9.0 did. The map is one connected fold. The truth in
  the walked coordinates is crumpled rather than flattened, and the bound
  is 28 nats lower.
- **Held at 1.0**, the field turns into sinks. Each ore interval is pulled
  to a point and the waste is stretched over the rest of the space, so
  the reader sees three dots and the vein breaks into three bodies. A
  free field can converge, and a long reach lets it contract a region
  instead of moving it. Unfolding the layer would take a field that
  cannot, such as a divergence-free one built from a stream function,
  and a reader longer along the layering than across it.

Hence `GPWalk(reach=)`: the strength is a modelling choice the bound does
not make well under the joint rule, to be chosen on held-out data.
