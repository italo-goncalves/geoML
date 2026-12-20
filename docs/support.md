# Support: samples and blocks of any size, one row each

Training and prediction on values that stand for a volume (a core interval,
a block, a composite of any length) without fanning the volume out into
sub-blocks, and with the censored and compositional likelihoods intact. A
row of data carries its **support** as a set of **support points** (glossary,
`CONTEXT.md`); the network averages its kernel over them, and the likelihood
sees the support's value through draws made inside it.

Plan agreed on 8 December 2026, over six rounds of questions. It starts from
the research report *ToS-CoDA-nugget* (`report/main.tex`: the Hermite
change-of-support section, and the "Supports as weighted pieces" section of
commit db88df5, removed in 1a5beec) and replaces the roadmap item *Samples
of different volume (support)* for everything but the grain-count law, which
is left out on purpose. Status: **in progress** (stage 0 done 8 December 2026).

## Why

- **Nugget and measurement error are one parameter today.** Every
  continuous likelihood carries one latent noise, and it stands for two
  different things at once: the error of the assay, and the variation of the
  ground over distances shorter than any sample (the nugget).
  `integrated_backward` integrates both out as "the measurement error and the
  sub-resolution variability", and `noise_variance` reports both as how far a
  measurement would scatter. On data of one support the two cannot be told
  apart, so nothing was lost by merging them. Across supports they behave
  oppositely: the measurement error of a 4 m core is the same as that of a
  1 m core, while the nugget of the 4 m core is a quarter of it or less. A
  model that treats them as one either over-states the scatter of long
  composites or under-states that of short ones, and puts the wrong
  dispersion inside a block. **This plan separates them**: the likelihood's
  noise becomes the measurement error alone, and the nugget becomes a
  variance of its own that falls with the support (D9-D11). Until a model
  declares a nugget it keeps today's single noise, which is the conflated
  quantity, and the documentation must say so wherever `noise` or
  `noise_variance` is described.
- **Blocks are predicted by fanning out.** A block's sub-blocks are sent to
  the network as extra rows (`_batch_rows` returns an aggregation) and the
  likelihood averages them back (`_aggregate`). A block model with 64
  sub-blocks a block costs 64 rows a block, which is why sub-block
  prediction is slow.
- **Samples of different length cannot be trained on as such.** A
  drillhole is composited to one length first, losing the short samples'
  resolution, or used at mixed lengths as if every sample were a point.
- **Censoring on a support needs the support's value.** A zero part, or a
  grade below detection, on a 2 m interval is the *average* falling below
  the limit, not the part vanishing throughout (glossary, *Censored*). The
  censored likelihoods can only say that if they see the support's value.

## Decisions

Agreed on 8 December 2026 unless marked otherwise.

**D1 — The Hermite route is rejected.** The report's Hermite expansion
(the discrete Gaussian model generalized) was the starting idea. It fails
the requirement that every compositional likelihood be supported in
general, for three reasons:
1. the zero atom of a part on a support depends on the whole field inside
   the support, not only on its average latent `U`;
2. the thresholding back-maps of the simplex warpings (`ScaledSimplex`,
   `PowerSimplex`) have kinks, which a polynomial expansion approximates
   badly exactly at the zeros;
3. the tensor expansion explodes with the number of parts: 7 parts at
   degree 6 is 1716 coefficients and about 8×10⁵ quadrature points per
   step.

The user's rule was that if every compositional likelihood could not be
supported, the idea should be dropped. It is recorded as refused on the
roadmap.

**D2 — Within-support simulation instead.** A support's latent at its
support points is
`z_p = μ_p + r_p (U − μ_S) + V_p`, with `U` the support-averaged latent the
network gives (one row per support), `r_p = k̄(p, S) / k(S, S)` and `V`
drawn from the prior conditional at the support points: a small `m × m`
Cholesky per row, and no network pass. It is the same assumption the
Hermite route and the discrete Gaussian model make (given the support's
average, the variation inside follows the prior), and the report's own Monte
Carlo checks (HW4, HC2) used exactly this. The report checked it with known
latents only; the gate checks it with a posterior `U` (the report's
limitation (i)). The within-support covariance is the leaf's prior
covariance among its support points, cross-output terms included where a
`LinearCombination` couples outputs.

**D3 — The effective latent.** Per draw,
`z_S = forward(Σ_p w_p backward(z_p + n_p))`, where `n_p` is the nugget
(D10), and `z_S` goes to the likelihoods' existing samples path
(`log_lik(latent_gaussian=False)`). No new likelihood family: the current
models are the special case of point support. `_ContinuousLikelihood`,
`LikelihoodMixture` and `CensoredSimplex` already train on samples
(`_MONTE_CARLO = True`). A point (`m = 1`) stays on today's Gaussian path,
bit for bit.

**D4 — The support rides on the network's input.** The support is read at
the root and passed by every node to the next; averaging happens over the
root's points (the network as a learned deep kernel), at the **last GP node
on each path to a leaf**. GP nodes below it carry the support points as
rows.

**D5 — A support is a set of support points.** A row carries:
- `offsets` `[n, m, d]` relative to the row's `x` (which stays the
  reference location), data units;
- `weights` `[n, m]`, each row summing to one, zero for padding (ragged
  supports padded to the row with the most points, the padded-slot
  pattern);
- `extents` `[n, m]`, each point's own variance as a ball, data units²
  (the smallest axis variance of its piece; stage 0).

A point is `m = 1`, offset 0, extent 0. Any shape is approximated by its
points: a long core by a string of them, a block by a packing.

**D6 — Extents are isotropic (balls).** The expected kernel
(`_expected_kernel`, `latent/network.py`) takes a diagonal variance per
dimension, and `GaussianInput` drops the off-diagonal terms of
`J diag(var) Jᵀ`. A ball `σ² I` through an anisotropy `J = S R` is
`σ² S²`, diagonal, so the current kernel is exact for it. Elongated and
flat pieces are approximated by more, smaller balls, not by a
full-covariance kernel; the full-covariance expected kernel is recorded as
not needed while this holds.

**D7 — One input node.** `BasicInput` reads both the location uncertainty
(`x_var`, a shift shared by all of a row's points, never averaged) and the
support (averaged). They share the cross-covariance with other rows
(variances add: `ext_p + shift`), and differ in the self-covariance
(`k(S, S)` takes `ext_p + ext_q` only; the shift cancels in `p − q`) and in
Girard's second moment, which belongs to the shift alone: an uncertain
location is a mixture (the value is at one place, unknown), a support an
average (the value is spread, known). `GaussianInput` stays as an empty
subclass so saves recording it open, and is marked for deprecation at 1.0.

**D8 — One input bundle.** Every node's `propagate`/`predict` takes one
internal frozen dataclass `_Inputs(x, uncertainty, support)` in place of
`(x, x_var)`, built from plain tensors inside the traced call so no
`tf.function` signature changes. Validated at trace time
(`__post_init__`: ranks and widths, the field named). Only the root and the
GP nodes open it; a structural test scans `latent/network.py` and fails if
`.support` or `.uncertainty` is read anywhere else, and a pass-through test
(the counting-stub pattern of `test_node_protocol.py`) requires every node
class to hand a marked support on unchanged. An ordered dict and a
`NamedTuple` were rejected: the first fails silently on a misspelled
`.get`, the second unpacks by position.

**D9 — The likelihood carries the nugget.** As today, the noise lives in
the likelihood; it is split in two:
- the **measurement error**, the family's own law and parameters, applied
  to the support's effective latent *after* averaging;
- the **nugget**, a Gaussian latent variance, the same under every family,
  applied at the support points *before* averaging (D3).

`nugget` is a variance of its own, not a share of the noise: Laplace has a
rate, Huber a threshold, Student t a shape, and none of them splits into
"nugget plus the rest".

**D10 — How the nugget falls with support.** The nugget is a Gaussian
field of a short range `nugget_range`, averaged over the support points
with their extents through the same expected kernel: 1 at a point, falling
smoothly, tending to Gy's `v₀/v` for supports much larger than the range.
Drawn with that covariance among a support's points. Rejected: pure white
noise (a jump between a point and the smallest support) and the `v₀/v`
law itself (a special case for no gain). The micro-range keeps the door
open for the grain-count law later.

**D11 — When the nugget trains.** Opt-in: a likelihood built without
`nugget` registers no parameter, so saves keep their meaning (parameters
are stored by position) and the noise stays the conflated one. Declared, it
trains only where the training data hold more than one support size; on one
support it is fixed at its start with a warning saying why, since there the
nugget and a Gaussian measurement error are one sum and the optimizer would
split it arbitrarily. Field duplicates would also identify it; that is a
separate feature.

How the nugget meets each likelihood:

| Likelihood | The nugget |
|---|---|
| Continuous families | Extra latent variance at a point, integrated by the existing quadrature against any family (a Gaussian convolved with the family); inside the draws on a support. |
| `Mixture` (contamination) | Ground, so it stays in the value even where a component is declared contamination; only the measurement part is replaced. |
| `LikelihoodMixture` | One `nugget` per population, as each has its own noise. |
| `CensoredSimplex`, `PowerSimplex` | Planned in each support point's draw, before the back-map and the closure. Since stage 15 `CensoredSimplex` takes a nugget: its variance on a row's latent is added to the noise's, part by part, a noise per row the integrals read exactly. Supports it reads. |
| Categorical | Not offered (D14). |
| Predictions | The value integrates the nugget (ground); inside a block it goes to `dispersion`; `noise_variance` becomes the measurement error alone. |

**D12 — Block prediction.** One network row per block: `U`'s realizations
(correlated between blocks through the averaged kernel), plus an
independent within-support draw per block and realization. That gives the
value, the quantiles, `dispersion` and the sub-block decisions `refine`
reads (`divided`: the per-point means across realizations straddling a
cut-off) with no fan-out. The support path becomes the only route for
blocks; the fan-out code is deleted; the change, measured against a stored
fan-out reference, goes in the changelog. Two consequences to carry into the
build: the within-support normals are drawn per row, keyed by the row and
the model's seed, so a block's answer does not depend on its batch; and a
block's value becomes an average over draws rather than today's
deterministic quadrature (QMC under `qmc_simulations`).

**D13 — Deep trees.** Linear operations above the averaging GP (`Linear`,
`Add`, `LinearCombination`, `Concatenate`, `Scale`, `Bias`) commute with an
average and need nothing. Nonlinear ones (`Multiply`, `Exponentiation`,
`GaussianMixture`, `ProductOfExperts`) refuse a support in this build with a
message naming the node. Averaging the realizations point by point is
exact for any node and is the roadmap's fallback.

**D14 — Categorical data stay on point support.** A category measured over
a volume is a mass fraction of the categories (the user's principle), which
is a compositional variable, not an indicator. Recorded on the roadmap.

*Revised in 0.12.4.* Once every categorical likelihood scored the observed
category's probability under its own rule (plan
`docs/plans/2026-12-19-hierarchical-gap-and-junctions.md`, steps 12-14), a
category's share of a support became linear in its points' probabilities,
as `CategoryMapIndicator` already read it: a row of one category scores the
log of its points' probabilities averaged by weight, a contact the log of
its points' bands averaged, and `OrderedGaussianIndicator` its row score
averaged the same way. So the indicators read a support too; one scoring
each indicator column on its own (`scoring="columns"`, a model saved
before 0.12.4) has no probability to average and is still refused.

**D15 — The support is a fact of the container.** `PointData` holds an
optional support beside its coordinates (in `ArrayStore`: saved to Zarr,
subset with its rows, carried by `copy_to`), read through
`get_batched_support(rows)`, the sibling of `get_batched_variance`, and the
read-only property `support`. Made in three ways: `DrillholeData`'s
conversions write it, cut by `piece=` (a length in data units);
`BlockSet3D` and the grids derive it from their own geometry on request and
store none of it; a user passes one. A store with none opens as points.

**D16 — Draw counts.** Training reuses `GPOptions.training_samples`,
fresh every iteration under `fresh_training_draws`; prediction gives each
stored realization its own within-support draw. No new option.

**D17 — Names.** `_Inputs`, `_Support` (internal), `get_batched_support`,
`support`, `piece`, `nugget`, `nugget_range`. User-facing words follow the
glossary: support, support point, location uncertainty, nugget,
measurement error. Not "sphere", "piece-point" or "volumetric input".

## The cutting study (stage 0)

How a container cuts a support decides the error, and overlap and gaps do
not exist as such: a support point is a Gaussian blob to the expected
kernel, which sees only each piece's mean and covariance. A segment of
length `L` cut into `k` pieces spaced `h = L/k` with spread `σ`:

- `σ² = h²/12` matches the segment's variance along the hole exactly
  (`L²/12` in total);
- larger `σ` overlaps the blobs, a smoother density with too much total
  variance;
- `σ = 0` is a set of points, the midpoint rule, with the O(h²) error the
  old report measured (6% in `k(S,S)` at 4 pieces);
- the equal-volume ball of a cube (radius 0.62h, variance 0.077h²) is close
  to the cube's own 0.083h², so either is a defensible rule for blocks;
- across the hole any `σ` is spurious (a core has no width at this scale),
  which only shorter pieces reduce.

Grid: `σ/h ∈ {0, 1/√12, equal volume, 0.5, 0.75}`, `k ∈ {2, 4, 8, 16}`,
the Gaussian, exponential and Matérn 3/2 kernels, ranges from `0.5L` to
`20L`, segments and blocks. Measured against the support's exact integral
(Gauss-Legendre over the offset's triangular or uniform law, split at the
kinks): `k(S,S)`, support-to-point and support-to-support covariances, and
the within-support variance `1 − k(S,S)`, the approximations computed by
the network's own `_expected_kernel`. No model trained. Saved as
`docs/benchmarks/support_cutting.py` (24 s; table in
`figures/support_cutting.csv`).

**Result (8 December 2026).** The two shapes want opposite rules.

![Relative error of the within-support variance against the number of support points, for segments and cubes, three kernels, range equal to the support's length](benchmarks/figures/support_cutting.png)

- **Cubes: balls of the piece's own variance, `h²/12`.** The within
  variance is right to 1e-4 at 4 points per axis (worst over every kernel
  and range: 1e-4 at 4, 5e-4 at 3, 2.5e-3 at 2), against 6% for points
  (the midpoint rule's Sheppard error, as the old report found) and 0.5%
  for the equal-volume ball. Overlapping balls (0.5h, 0.75h) are worse than
  points at every count: the extra variance is never compensated.
- **Segments: points.** A ball adds a width across the hole that the core
  does not have, and that error dominates: worst within-variance error 2.5%
  at 8 points, 0.6% at 16, against 5% and 2% for balls of the piece's
  variance. Overlap is worse again.

**The rule adopted: a support point's extent is the smallest of its
piece's axis variances.** That is the ball inscribed in the piece's
covariance, which adds variance in no direction: `h²/12` for a cube
sub-block, 0 for a piece of a segment, `(h_z)²/12` for a flat sub-block
(`discretization=[2, 2, 1]`), whose remaining axes then carry part of the
midpoint error. **The default for `piece`** is an eighth of the median
interval, at most 32 points an interval: 2.5% at worst on the within
variance at the median interval, less on every longer one. It was the
shortest interval until the contacts of a class log were given a length
(`docs/category-maps.md`): one interval of a few centimetres then cut every
other into the cap, as the Macpass assays did below. A shorter interval
takes fewer points, one at its centre when it is no longer than a piece;
its within variance is small beside the longer ones' for the same reason.
Blocks use their sub-blocks, whose counts are the lattice's.

## The gate

Synthetic 2-D data, a known field, mixed supports (points, segments of
several lengths, blocks), with:
- a positive grade through `BoxCox` with a detection limit (the
  `censoring` column of `censoring-and-em.md`);
- a 4-part `PowerSimplex` composition with zeros (`CensoredSimplex`);
- a planted nugget, so that it can be recovered where supports vary and
  refused where they do not.

Compared with training on the full-resolution sub-blocks (today's fan-out)
and with compositing to one length. Measured: held-out scores at each
support, block predictions against the truth's block averages, `dispersion`
and the sub-block shares, the recovered nugget against the planted one, time
and memory. The pass criteria are written down before the first run.

**Pass criteria (fixed 8 December 2026, before the first run;
`docs/benchmarks/support_gate.py`).** Samples a quarter each on points,
segments 4 and 16 long and 8 x 8 blocks; the ground a smooth field of range
20 plus a nugget field of range 1; scored on the square's 10 x 10 blocks
against the ground's block averages. The `points` arm puts every sample at
its centroid with no nugget (the model before supports); the `support` arm
reads the supports and declares a nugget. Compositing to one length was
dropped as an arm: on supports from points to blocks there is no one length
to composite to.

- G1. Grade: the support arm's block rmse and CRPS no worse than the points
  arm's; its 90% coverage within [0.80, 0.97].
- G2. Parts: the support arm's block CRPS, mean over parts, no worse than
  the points arm's; every prediction finite.
- G3. The trained nugget within a factor of two of the planted one, in the
  model's latent units; on points alone it is held, with a warning.
- G4. The support arm's mean `dispersion` within a factor of two of the
  ground's mean within-block variance.

**Results (8 December 2026, 500 iterations, seed 0).**

| Arm | rmse | CRPS | 90% | dispersion | nugget |
|---|---|---|---|---|---|
| grade, points | 0.6010 | 0.1877 | 0.860 | 0.027 | -- |
| grade, support | 0.5773 | 0.1685 | 0.840 | 0.185 | 0.219 |
| parts, points | 0.0518 | 0.0245 | 0.815 | -- | -- |
| parts, support | 0.0487 | 0.0226 | 0.868 | -- | -- |

The ground's mean within-block variance is 0.571; the planted nugget is
0.443 in the model's latent units (Box-Cox trained to an exponent of 0).

- G1 passes: rmse 4% and CRPS 10% better, coverage 0.84.
- G2 passes: CRPS 8% better, every prediction finite.
- G3 passes, at the edge: 0.219 against 0.443, a factor of 2.02 short of
  exact; on points alone the nugget is held with the warning.
- G4 fails: 0.185 against 0.571, a factor of 3.1. Most of it is G3's
  shortfall compounded by the back-transform: a lognormal's variance over
  the nugget, `exp(2 mu)(exp(v) - 1) exp(v)`, is 2.8 times smaller at
  0.22 than at 0.44. The points arm, which has no nugget, reads 0.027.

**The first run failed G3 by a factor of twenty, and why.** The nugget was
drawn at the support points and the row scored by the expected
log-density over the draws, as the latent's realizations are. That is
right for the GP, whose variance the bound pays for once in the KL, and
wrong for the nugget, which has no variational distribution: a variance
inside the expectation of a log is only ever lost by, so training handed
it to the noise (nugget 0.015, noise 0.17; held at the planted 0.3 the
bound was 90 nats worse and the noise still trained to 0.23). The nugget
is integrated inside the density instead (`row_latent`, `_noise_log_terms`;
the user's option A of three, a variational nugget per row being the
fallback): the row's latent is centred on a pair of opposite nugget draws,
exact to second order and exact at a point under any warping, and the
variance the nugget leaves on it -- half the pair's difference, read
against the plain latent average of the same draws, whose variance is
known -- goes inside the noise law, in closed form for `Gaussian` and by
64 Gauss-Hermite nodes otherwise, over the nugget where it is the narrower
and over the noise's quantiles (the nodes read as normal scores of its
shares) where the noise is, within 2e-3 nats of brute force on a Laplace
noise either way. Four pairs instead of one moved the nugget from 0.219 to
0.226: the remaining shortfall is not the pair's scatter.

**Why the nugget trained to half (stage 9, 8 December 2026).** The grade
arm with one thing changed at a time (`docs/benchmarks/support_nugget.py`;
the exact references in `support_nugget_exact.py`). The ratio is the
trained nugget over the planted one, both in the model's latent units.

| Changed | Ratio | Noise (planted) | Bound | 90% |
|---|---|---|---|---|
| nothing, 500 iterations (the gate) | 0.49 | 0.114 (0.015) | 14.0 | 0.84 |
| 2000 iterations | 0.70 | 0.066 (0.022) | 53.4 | 0.74 |
| 5000 iterations | 0.72 | 0.058 (0.023) | 55.6 | 0.74 |
| seeds 1 and 2, 500 iterations | 0.54, 0.47 | 0.12, 0.10 | | |
| blocks cut into 64 points, not 16 balls | 0.50 | 0.112 | 15.6 | 0.84 |
| 30 / 200 inducing points, 2000 | 0.67 / 0.71 | 0.098 / 0.047 | | |
| error 0.05 / 0.3, 2000 | 0.68 / 0.74 | | | |
| planted 0.1 / 0.6, 2000 | 0.75 / 0.68 | | | |
| `nugget_range` 0.5 / 2 (planted 1), 2000 | 0.77 / 0.53 | | | |
| the ground on a linear scale, 2000 | 0.78 | 0.060 (0.022) | -146.6 | 0.73 |
| linear, nugget and error fixed at the truth | -- | -- | **-136.7** | 0.73 |
| linear, the nugget started at 1.0 | 0.94 | 0.022 (0.027) | **-135.5** | 0.71 |
| the nugget started at 1.0, 2000 | 0.82 | 0.032 (0.025) | 60.1 | 0.72 |
| the error started at 0.01, 2000 | 0.83 | 0.023 (0.009) | 37.7 | 0.85 |

What it is not. The nugget's variance on each kind of support, `w'Cw`, is
the planted field's dense average to 2% (points 1, segments 4 and 16 long
0.50 and 0.15, blocks 0.08), and cutting the blocks into 64 points instead
of 16 balls moves nothing. Neither the warping nor the pair: on a linear
scale, where the pair and the ratio are exact, the ratio is the same. Nor
the sparse approximation: with every parameter maximized, the exact
marginal likelihood of the linear ground recovers the nugget (0.285 and
0.288 against 0.3, seeds 0 and 1; 5 nats down at 0.2 and 0.4), and so do
Titsias's collapsed bound on the model's 80 inducing points and the exact
likelihood with the nugget on each row alone, as the likelihood takes it
(both 0.309). Inducing counts from 30 to 200 do not move it either.

What it is: **the start.** At a point the nugget and the error are one
sum, and only the rows of other sizes tell them apart, so the bound changes
slowly along the ridge between them. From an error as wide as the nugget
(both at 0.1) training spends the first hundreds of iterations growing the
sum and then creeps along the ridge: half the nugget at 500 iterations,
seven tenths at 5000. Held at the truth, the bound is 10 nats above where
the free run stopped; started from the other side, the free run reaches the
truth (0.94, the error 0.8 of its own). **The fix: beside a nugget, the
measurement error starts at a tenth of its usual variance**
(`_ContinuousLikelihood._start_error_narrow`, each width parameter moved by
the power it carries the width with). Over seeds 0, 1 and 2 at 2000
iterations it gives 0.83, 0.98 and 0.97 of the nugget, coverage 0.85,
0.87 and 0.89, and a block's dispersion at the ground's in the median block
(ratios 0.97, 0.96, 1.23); the error comes out 2.7 to 3.7 times its
planted value, the price of the basin it lands in (below).

**G4 reads a mean over lognormal blocks.** With the nugget right, the
median block's dispersion is the ground's (1.04 with the nugget held at
the planted value), while the mean over blocks stays short (0.31 against
0.57): it is carried by the few high-grade blocks, where the prediction
itself is shrunk. The criterion is left as written.

**The other basin, which the bound prefers.** Started from a wide error or
a large nugget, the model settles where the ZScore's scale is small (the
smooth field's variance a third of what it is) and the blocks' 90% interval
covers 0.65 to 0.74; started from a narrow error, where the scale is right
and the coverage 0.85 to 0.89, with better rmse and CRPS on two seeds of
three -- and a bound 22 to 33 nats lower. The points arm, which has no
nugget, falls to the same coverage (0.71) between 500 and 2000 iterations,
so this is not the supports' doing: it is on the roadmap.

**The gate over three seeds (stage 10, 8 December 2026),** with the error
started narrow and 2000 iterations (500 stopped the nugget short; see
above). Block rmse / CRPS / 90% coverage, the support arm against the
points arm:

| Seed | Grade, points | Grade, support | Parts CRPS, points / support | Nugget | Dispersion / ground |
|---|---|---|---|---|---|
| 0 | 0.536 / 0.174 / 0.71 | 0.457 / 0.141 / 0.85 | 0.0218 / 0.0209 | 0.83 | 0.69 |
| 1 | 0.520 / 0.247 / 0.76 | 0.491 / 0.231 / 0.87 | 0.0210 / 0.0201 | 0.98 | 0.63 |
| 2 | 1.323 / 0.454 / 0.81 | 1.020 / 0.406 / 0.89 | 0.0192 / 0.0207 | 0.97 | 0.72 |

- G1 passes on every seed: rmse 6 to 23% and CRPS 6 to 19% better,
  coverage 0.85 to 0.89 against the points arm's 0.71 to 0.81.
- G2 passes on seeds 0 and 1 and fails on seed 2 (CRPS 8% worse, rmse
  0.0424 against 0.0392); every prediction finite. The parts arm declares
  no nugget, `CensoredSimplex` taking none yet, so its one noise carries
  the points' nugget and is too wide for the blocks; stage 15 gives it one.
- G3 passes on every seed (0.83 to 0.98); on points alone the nugget is
  held, with the warning.
- G4 passes on every seed (0.63 to 0.72 of the ground's mean).

A parts fit takes 10 to 17 minutes at 2000 iterations against 3 for the
points arm: 16 support points a row, four parts, the censored integrals.

## Stages

0. The cutting study.
1. `_Inputs` through every node, bit-identical, with the scan and
   pass-through tests.
2. `BasicInput` reads uncertainty and support; `GaussianInput` an empty
   subclass.
3. GP-node averaging (`k̄` against inducing points, `k(S,S)` at `n·m²`);
   nonlinear operations refuse. Tested against closed forms (the Gaussian
   kernel over a segment and a box).
4. The container support: `PointData`, `ArrayStore`, Zarr, subsetting,
   `DrillholeData(piece=)`, `BlockSet3D` and grids.
5. Within-support draws and the effective latent in the samples path;
   `nugget`, `nugget_range` and the identifiability rule.
6. Blocks through the support; the fan-out deleted; `refine` reading the
   decisions from the draws.
7. The gate.
8. Documentation: the conflation of nugget and measurement error stated
   wherever the noise is described (reference pages, the manual's noise
   passages, the skill), the catalogue's declarations for the new arguments
   and parameters, a manual section on supports.

Code starts only on the user's go-ahead after this record is read.

## As built

Where the build departs from the decisions above, and why.

- **The within-support law is the posterior (D2).** The points inside a
  support are drawn given the inducing points, `C = k(S,S) - sum_e
  held_e k_S inv_e k_S'`, not from the prior conditional: the prior one
  re-adds variance the inducing points already explain, and a block's
  dispersion came out of the prior.
- **The nugget is integrated, not drawn (D3, D9, D10).** See the gate's
  first run above; the nugget's covariance among a support's points is
  D10's, used for the draws that measure what it leaves on a row.
- **Nonlinear operations do not refuse (D13).** A GP node answers a
  support point by point, so every operation above it acts point by point
  and the likelihood averages the realizations, which is exact for any
  node. What refuses is a GP node reading another GP node or a `GPWalk`.
- **`dispersion` takes the nugget as uncorrelated inside a block.** Its
  spread at every point, in data units, is added to the spread of the
  points' values; its range being short against a block, the correlation
  between the points is left out.
- **The fan-out is gone (D12, stage 14).** A network that cannot read a
  support -- a GP node on a GP node or a walk under the marginal rule,
  `UncertainInputGP`, `GradientConstrainedInput` -- refuses a block model
  and a supported container alike, before anything is written; the
  marginal case names the two options that switch a model to the joint
  rule. The user chose this over keeping the fan-out for old saves
  (9 December 2026), for a minor version that documents it.
- **A prediction's realizations on a support are drawn as at points
  (D12 reversed, 16 December 2026).** D12's independent within-support
  draw, and the noise keyed by each row's location that carried what the
  inducing points leave unexplained, made neighbouring blocks independent
  in that part: on Assen 0.17's Run 8 (a reader on a walk, little
  explained) residuals of face-adjacent 20 m blocks correlated at 0.02
  under a 75 m range, and a contoured categorical realization came out a
  lattice of one rounded cube per coarse block. A GP node now draws a
  support's points through the route a point takes -- the shared
  random-feature residual at a certain input, the parent's realizations
  under a walk (`_support_point_draws`), the bare points standing for
  their balls -- and the likelihood averages them as before. Gate
  (`test_neighbouring_blocks_are_correlated_as_the_field_is`): the
  neighbour correlation of block realizations against points averaged
  into the same blocks, 0.54 / 0.95 before and 0.95 / 0.95 after on the
  coordinates, 0.35 / 0.80 and 0.80 / 0.80 under a walk, whose block
  variance had also been 27% high. Training keeps D12's draws (marginal
  per row, `marginal_draws`), as does a node that draws its points'
  residual as noise of its own (a kernel without random features, a
  network not under the full variance).
- **Supports of unequal weights** (a drillhole's intervals cut into
  different numbers of pieces) are read by their weights in prediction
  since stage 16, as in training.
- **`DrillholeData.as_point_data(piece=)` is opt-in (D15)**: `None`, the
  default, converts to points as before.
- **Not yet reading a support**: `train_sem` and `ProjectedVGP`, each
  refusing with a message (`train_by_expert` reads one since stage 11, the
  measurement doors since stage 16).

## Next stages (planned 8 December 2026)

What is left after stage 8. The user's requirement: **deep trees, walks
and experts work with supports**; none of the three may stay on the
fan-out. Three decisions (D18-D20) say how; the user confirmed all three
on 8 December 2026, D18 with the first-order route through nonlinear
operations.

**The principle.** Every GP node answers a support with point-level moments
and the posterior covariance among a row's points (`C`, D2 as built). A node
reading another node's output on a support reads its points as *correlated*
uncertain inputs: their means, their variances and `C`. That one fact is
what deep trees and walks need, and what the first build did not pass on.

**D18 — A GP node reading a GP node on a support (deep trees).**
The parent's output at a row's points is a Gaussian vector: point means and
variances, `C` among them, and its covariance with the parent's inducing
points (the `_Joint` the expected kernel already carries). The child's
averaged kernel against its own inducing points is the weighted sum of each
point's expected kernel, which the joint propagation computes today for any
uncertain input. Its support's own variance needs the expected kernel
between two points of one row, `E[k(h_p, h_q)]`: for a Gaussian component
of the kernel this depends on the difference `h_p - h_q`, Gaussian with
variance `v_p + v_q - 2 C_pq` per input dimension, so it is closed in the
kernel mixtures the expected kernel already uses (`_KERNEL_MIXTURES`).
Linear operations between the two GP nodes (`Linear`, `Add`,
`LinearCombination`, `Concatenate`, `Scale`, `Bias`, `Stack`) carry `C` as
they carry a variance; a nonlinear one between two GP nodes (`Multiply`,
`Exponentiation`, `GaussianMixture`, `ProductOfExperts`) carries it to
first order through its own derivative.
*Decided.* Rejected: treating the points as independent (drops `C`;
the support's variance comes out too large, the more so the shorter the
support against the parent's range), and drawing the parent's realizations
at every point and reading each pathwise (exact, `n_sim` times the cost of
the expected kernel, and the moments path would need Monte Carlo).
*Decided (8 December 2026):* the first-order route through nonlinear
operations; refusing them between GP nodes was the alternative. (Found
when building stage 12: none of the four passes inducing points on, so no
GP node can sit above one and the route has no site.)

**D19 — A walk on a support.** `GPWalk` already returns each walker's
sensitivity to its start, `a`, the Jacobian of where it ends against where
it began. **Walk the row's centre only and carry the offsets through that
Jacobian** (`offsets' = a offsets`): a support point ends where the centre's
walk takes it, stretched and turned as the walk deforms the ground there,
exact to first order in the support's size against the walked field's
range, at the cost of one walker per row. The extents go through the same
Jacobian (a ball becomes an ellipse; D6 keeps balls, so its smallest axis
variance is kept, as for a piece). The child GP then reads the transported
points as D18's correlated inputs, their `C` the walk's own uncertainty
shared by all the row's points (one walker, so fully correlated) plus
nothing between them.
*Decided.* Rejected: walking every point (`m` times the walk, which is
the dearest node in the package; the walkers' own normals `r` independent,
which would scatter a short support's points apart).
*To measure in stage 13:* the first-order error against walking every point
on chapter 17's folded vein, at its holes' interval lengths and at a block
model's sub-blocks.

**D20 — Expert slots on a support.** `_supported` per slot: each slot's
averaged kernel, the support's variance and the posterior among the points
against that slot's inducing points, blended across a row's experts by the
weights the prediction already uses for a variance (`_variance_weights`);
under `"coverage"` weights a row's weights are read at its centre's raw
coordinates, one set for the whole row (as built in stage 6 and kept). In `train_by_expert` a row belongs to the
experts its **centre** belongs to, and its support rides in that expert's
batch. *Decided.* Rejected: assigning a row by any of its points (a long
interval would belong to many experts at once and be counted in each).

**Left refusing, on purpose.** `UncertainInputGP` (deprecated since 0.9.0)
and `GradientConstrainedInput` (directional data are points). With D18-D20
in, nothing else fans blocks out, and the fan-out code goes (D12 as
decided), those two refusing a block model rather than fanning it out.

### Stages 9-17

9. **Why the nugget trains to half (G3, G4).** Experiments on the gate's
   data, one variable changed at a time, each scored on the trained nugget
   and a block's `dispersion`:
   a. the bound profiled over fixed nuggets (0.05 to 0.6) with the noise
      trained, under the integrated nugget: does its maximum sit at the
      planted 0.44 or at 0.22?
   b. the sub-block as 16 balls (as built), 64 points, and the equal-volume
      overlapping balls of the cutting study;
   c. 500, 2000 and 5000 iterations;
   d. seeds 0, 1, 2;
   e. the measurement error at 0.05, 0.1 and 0.3;
   f. `nugget_range` declared at 0.5, 1 and 2 against the planted 1;
   g. the planted nugget at 0.1 and 0.6.
   Pass: the cause named and G4 within a factor of two, or the reason it
   cannot be recorded with its numbers.
10. **The gate over three seeds**, G1-G4 recorded per seed, with the stage 9
    fix if there is one.
11. **Expert slots (D20).** `_supported` under slots; `train_by_expert` and
    `predict_by_expert` reading a support. Tests: every expert in the slots
    gives the plain support path to 1e-9; one location's answer whatever its
    batch and its slot; `train_by_expert` on supports trains, its bound at
    one expert the `train_full` bound; `test_refinement_by_expert` restored
    to the support route on both refinements. *Built 8 December 2026*:
    `_supported` takes its per-expert part from `_support_experts` or, under
    slots, `_support_slots`, the same quantities batched over a leading slot
    axis with padded points masked out; `train_by_expert` hands each batch
    `_batch_support(idx)`; `predict_by_expert` groups a location read over
    its support by its centre (`_transformed`/`_fixed_table(centres=True)`),
    as the blend weighs it. Every expert in the slots matches the plain path
    to 1e-9; an epoch at every expert, the draws fixed, adds up to the
    bound to 1e-9 (the bound, not `train_full`'s trace, which keeps the
    priors of what was unfixed when it was made).
12. **Deep trees (D18).** The parent's `C` through every operation, and the
    child's averaged kernel on correlated inputs. Tests: `E[k(h_p, h_q)]`
    against Monte Carlo over the parent's joint draws for every kernel of
    the mixtures; a support of one point equal to the point path; a GP on a
    GP trains on supports with both trainers; a block predicted through its
    support against the fan-out on a two-layer network (the stage 6
    tolerance); every linear operation's `C` against brute force; the
    nonlinear ones as D18 decides. *Built 9 December 2026.* `_Joint` gains
    `within`, the covariance among a row's points `[rows, k, k, size]`,
    which `_map_chain`, `_sum_chains` and `_joined_chains` carry as they
    carry a covariance, so `Linear`, `SelectInput`, `Concatenate`, `Add`,
    `LinearCombination`, `Bias` and `Scale` pass it on with no code of their
    own; a GP node on a support hands on each expert's chain with its
    posterior among the points as `within`, and one reading a chain takes
    each expert's `E[k(h_p, h_q)]` with the difference's variance
    `v_p + v_q - 2 W_pq` (`_support_pairs`). One rule serves the input too:
    its balls carry no `within`, so two reads of one ball stay independent
    draws, as stage 6 built them. **The first-order route has nowhere to
    act**: `Multiply`, `Exponentiation`, `GaussianMixture` and
    `ProductOfExperts` propagate no inducing points, so no GP node can read
    one, on a support or anywhere else; nothing was built for them. Under
    the marginal rule a GP on a GP still fans blocks out (the points' joint
    is the joint rule's). The posterior among the points is now blended as
    `sum_e h_e (k_pq,e - seen_e)`, which is the old `k_pq - sum_e h_e seen_e`
    wherever the weights sum to one and, under the balanced blend, agrees
    with the variance it is blended beside, which the old form did not.
    Measured: the expected kernel between correlated points within 4e-3 of
    200 000 joint draws for all five kernels; a support of one point on a
    two-layer network scores the point's bound to 1.7e-3; a two-layer
    network's block latent mean 1.0e-4 from the fan-out (one layer:
    2.7e-4); every expert in the slots the plain path to 1e-9.
13. **Walks (D19).** Offsets and extents through the walk's Jacobian. Tests:
    the transported points against walking each point, converging as the
    support shrinks; the error at chapter 17's interval lengths, recorded;
    chapter 17's 2-D vein trained on its holes cut into pieces
    (`piece="auto"`) against the same holes as points, held-out score by
    hole; a walk network's blocks predicted through their support.
    *Built 9 December 2026.* `GPWalk._support_propagate` walks each row's
    centre (`_joint_propagate`, which now keeps each expert's Jacobian `a`
    and the walk's ends in `_walk_parts`) and carries the points:
    `end_p = end_c + a (h_p - h_c)`, a ball through `a` as a variance is,
    the centre's walked variance as `within` for every pair of the row, the
    centre's covariance with the field's inducing points for every point.
    Its realizations are the centre's walked realization plus the shift of
    the point's mean from the centre's (the experts' weights sum to one).
    The walker must be certain at the points but for its balls (an input or
    a transform of one); a walker carrying a covariance there is refused.
    Under the marginal rule a walk refuses a support and its network fans
    blocks out. Tests: the carried points against each point walked alone
    fall as the square of the support's size (0.088, 0.024, 0.0065 at 2, 1
    and 0.5 under a strong field); a walk network trains on supports and its
    blocks match the fan-out and, by expert, the plain path to 1e-9.

    *Measured* (`docs/benchmarks/support_walk.py`,
    `support_walk_results.jsonl`). A category takes no support, so the vein
    became a grade: the true ore indicator smoothed at 0.3 m, averaged
    exactly over 1 m composites along `fold_drillholes.py`'s five holes,
    with an error of 0.02; the network is that script's deep one under a
    Gaussian likelihood, 500 iterations. The transport error in metres,
    against a median walk of 0.53 m (largest 0.87 m), on a model trained to
    `amp` 2.3:

    | Interval | Median | 95% | Largest |
    |---|---|---|---|
    | 0.2 m | 0.0002 | 0.001 | 0.002 |
    | 1 m | 0.003 | 0.018 | 0.037 |
    | 2 m | 0.012 | 0.067 | 0.140 |
    | 4 m | 0.044 | 0.261 | 0.427 |

    Good at the vein's own sampling lengths, and quadratic past them: at
    twice the reader's range the worst point is carried half as far as the
    walk moves it, which is where pieces should be cut shorter. Held out
    hole by hole, pieces (eight a composite) against centres, rmse / CRPS /
    90% coverage of the composite's average:

    | Hole | Pieces | Centres |
    |---|---|---|
    | 0 | 0.190 / 0.107 / 0.67 | 0.224 / 0.130 / 0.71 |
    | 1 | 0.378 / 0.205 / 0.58 | 0.318 / 0.176 / 0.58 |
    | 2 | 0.191 / 0.104 / 0.70 | 0.155 / 0.089 / 0.75 |
    | 3 | 0.106 / 0.053 / 0.88 | 0.114 / 0.058 / 0.94 |
    | 4 | 0.170 / 0.097 / 0.86 | 0.225 / 0.130 / 0.76 |
    | mean | 0.207 / 0.113 / 0.74 | 0.207 / 0.117 / 0.75 |

    A draw: composites half the reader's range change little, as stage 6
    found for short supports; the pieces train the walk farther (`amp` 2.7
    to 3.1 against 2.2 to 2.4). Both arms under-cover a held-out hole, a
    property of the network on five holes, not of the support.
14. **The fan-out removed.** Blocks go through their support everywhere;
    `UncertainInputGP` and `GradientConstrainedInput` refuse a block model;
    every test that pinned the fan-out moved to the support or deleted.
    Measured on the Assen block model (908k blocks, internal): time and
    memory of a prediction by the support against the fan-out on the
    commit before, recorded in the changelog.
    *Built 9 December 2026*, as option (b) of the user's choice: the
    marginal rule refuses too, rather than keeping the fan-out for saves
    from before 0.9.0. Switching such a model is two options
    (`propagation="joint"`, `expert_propagation="independent"`), read on
    every call, so a save need not be rebuilt -- but not done when a model
    opens, since its parameters were fitted under the other rule and some
    networks (a `Cosine` kernel, a `Spherical` one on an uncertain input)
    the joint rule refuses. `VGPNetwork._support_refusal` says why a
    network reads no support, `_check_predicted_support` refuses in
    `_predict` before any allocation. The tests moved: a block's latent
    mean is compared with its sub-blocks predicted as points (shallow, deep
    and walk networks), and its `dispersion` with theirs as two Monte Carlo
    estimates at 400 realizations (within 16% a block, 2.5% on the mean).
    The refinement test that pinned a pass count on the fan-out was found
    to rest on noise: after three iterations its model placed no contact,
    and four realizations wobbling about the cut-off made the passes on
    either route (1-2 on the support across twelve seeds, more on the
    fan-out); it now trains thirty, the contact sits at z = 40 and the
    support route refines in six passes.
    *Retrained 10 December 2026* (internal; numbers and data stay out of
    the repository). The GeoScape tutorial's latest Assen run is already
    joint and unaffected by (b); it was retrained twice from its own
    script, the rock read as a mass fraction (one-hot, contacts ignored,
    the user's rule) under `CensoredSimplex(PowerSimplex)`: once at points
    and once with each sample's interval as its support, cut from FROM/TO
    in the raw table. In-sample the supported model scored a little better
    on nearly every part, the point model matched the original run, and
    the block models agreed closely, the supported one's within-block
    dispersion somewhat higher -- the direction expected once samples are
    read as interval averages. Two bugs surfaced and were fixed: a chunk
    of realizations sliced from a traced start, which XLA refused (the
    prediction fell back to the plain graph), and a link after the simplex
    warping started from zero spread on one-hot rows (a `ZScore` made the
    bound -5e31); a `ZScore` column with no spread now scales by one. The
    block models refined on nothing, having no cut-off, until a rock read
    as a mass fraction could declare a dominant share
    (`MassFractionVariable.set_dominance`): a block is cut where the rock
    dominating its sub-blocks changes inside it.
15. **`CensoredSimplex` with a nugget.** A noise per row and part through
    its shift and part integrals (`stats/censored.py`); tested against brute
    force as its other rules are; the gate's parts arm then declares one.
    *Built 9 December 2026.* `stats/censored.log_likelihood` takes a noise
    per row and part (`(n, D)` beside the old `(D,)`), every integral
    reading its row's own; `CensoredSimplex(nugget=, nugget_range=)` adds
    the nugget's variance on the row to the noise, which is exact, both
    being Gaussian on the links' side. Tests: mixed rows scored together
    with a noise each against each alone (to 1e-9, all three link kinds);
    the nugget's variance against the noise raised by it (1e-12); a nugget
    model trains, predicts and saves. *Measured* (`support_gate.py 2000
    SEED parts`), block scores of the parts:

    | Seed | Points rmse / CRPS / cov | Support rmse / CRPS / cov | Nugget trained (planted, per part) |
    |---|---|---|---|
    | 0 | 0.0455 / 0.0218 / 0.70 | 0.0444 / 0.0214 / 0.84 | 0.20 0.21 0.21 0.19 (0.16 0.28 0.32 0.39) |
    | 1 | 0.0426 / 0.0210 / 0.72 | 0.0399 / 0.0197 / 0.86 | 0.32 0.19 0.22 0.21 (0.20 0.29 0.32 0.02) |
    | 2 | 0.0392 / 0.0192 / 0.69 | 0.0392 / 0.0195 / 0.81 | 0.24 0.22 0.24 0.20 (0.64 0.04 0.29 0.10) |

    G2 passes on seeds 0 and 1 and misses on seed 2 by 1.6% (0.0207 against
    0.0192 without the nugget); coverage moves from 0.70 to 0.84 on every
    seed. The nugget trains to about the parts' mean planted variance on
    each part alike: one nugget field is planted for all four parts, and
    each part's planted share is that variance through its own ZScore, so
    the spread between parts is the links', which the data do not separate.
    The support arm costs ten times the points arm (2330 s against 230 s),
    the censored integrals taken at every support point's realization.
16. **Measurements over a support.** `measurement_samples` per support
    point, averaged as a row is; `predict_measurements`, the `pit_*` columns
    and `cross_validate`'s scores on a container holding a support;
    prediction reading supports of unequal weights (the likelihood reducing
    by the weights rather than the plain mean). Tests: a support of one
    point gives the point's samples; the PITs of a supported validation set
    uniform on data the model generated.
    *Built 9 December 2026.* The block reductions (`_aggregate`,
    `_dispersion`, `_proportions`, `_divided`) take a support's weights,
    `[blocks, m]`, where they took a count of blocks: a container's own
    support is reduced by them, a block model's sub-blocks still by their
    count, bit for bit as before. A measurement over a support is drawn
    from the row's average (`support_row`: the weighted mean in data
    units, back to the latent, and the nugget it keeps, `nugget * w' C w`,
    integrated beside the noise as a jitter is); unlike training's
    `row_latent` it draws no nugget pair, so a sample does not depend on
    its batch, at the price of the nugget's second-order term under a
    nonlinear warping. A latent jitter is averaged by the weights, taken
    alike across a support. `predict`'s `pit_*` columns, the measurement
    doors and `cross_validate` follow. Tests: a weighted support's latent
    mean is the weighted mean of its points' (1e-9); a one-point support
    measures as the point does within Monte Carlo; batch invariance; PITs
    uniform (KS) on data drawn from the model, each row from a realization
    of its own -- one realization is one field over every row, and rows
    sharing it fail any independence test, at points as on supports;
    cross-validation on a supported container.
17. **Real data and the release** (internal only, nothing from them in the
    repository). A drillhole database with mixed interval lengths (the
    GeoScape Macpass 03 project, read without touching it): raw intervals
    with `piece="auto"` against the same holes composited to one length,
    held-out scores by hole and the trained nugget; chapters 8, 16 and 17
    run with supports where they have intervals or blocks. Then the full
    suite through `run_parallel.py`, `test_manual`, the skill's sync and
    the version bump.
    *Run 10-11 December 2026* (internal). The Macpass comparison was built
    from the raw database rather than the project, on the largest deposit:
    Zn, 80% of the holes trained, every arm scored on the same held-out raw
    samples. `piece="auto"` cut every interval into 32 pieces (one assay
    is a few centimetres long), so the arms used 0.5 m. Raw intervals at
    points and at their supports tied, composites to 1.5 m were behind
    both, and the nugget, at 0.5 m and at 2 m, cost a few percent against
    the supports alone on one split: it took most of the short-scale
    variance and left the measurement error at a tenth of it, as assays
    are expected to (roadmap, "The nugget cost a few percent on a real
    model"). Chapter 8 now quotes the three-seed gate and reads blocks
    through their support; chapters 16 and 17 hold no intervals or blocks.

Stages 11, 12 and 13 are independent once 9 and 10 have run; 14 needs all
three.

## Measured after the build

### A categorical's `uncertainty` falls with the block's size (18 December 2026)

On the Assen Block Set (GeoScape, "Run 10 - sharpness 5": a
`CategoryMapIndicator` of six rocks on two latents, a Matern 3/2 GP reading
a five-step `GPWalk`, two experts under coverage weights, a 2.5 m base cell
and three levels), the rock's `uncertainty` does not grow with the distance
from the data. Beyond 60 m it reads 0.89 on a 2.5 m block and 0.78 on a
20 m one, and refinement leaves the unsampled ground in its coarsest
blocks, so the ground farthest from any hole reads lower than ground
halfway to it: median 0.877 at 60-80 m, 0.782 at 80-160 m
(`docs/benchmarks/rock_uncertainty_distance.py`; the record is
`figures/rock_uncertainty_distance.txt`).

![The stored Block Set's uncertainty, entropy, latent variance and largest probability against the distance to the nearest sample, by block size](benchmarks/figures/rock_uncertainty_blocks.png)

**The cause is the support as built (D6, stage 12).** A cube's sub-block
is a ball of its own variance `h²/12`, and `_support_pairs` reads one ball
against itself as two independent draws: the walk hands the reader its own
variance as `within` for every pair of a row's points, the balls none, so
on the diagonal the points differ by twice the ball. A support point's
moments are therefore those of its sub-block's *mean*, and its prior
variance is that mean's, not one. Far from the data the latent variance
stops there: 0.992, 0.965, 0.903 and 0.758 for blocks of 2.5, 5, 10 and
20 m (sub-blocks of 1.25 to 10 m). The same 20 m blocks' sub-block
centres, predicted as points, reach 1.000. On the block route the variance
plus the explained variance is that ceiling to the third decimal, and the
variance's share of it reaches 1.00 at every size.

![The same ground as 20 m blocks and as points at their sub-block centres](benchmarks/figures/rock_uncertainty_same_ground.png)

Every categorical likelihood reports `sqrt(sum_k p_k var_k * entropy)`, and
`CategoryMapIndicator._category_variance` describes `var_k` as the share of
a prior of one that the data leave unexplained. On a support that prior is
the ceiling above, so a 20 m block in unsampled ground can read at most
`sqrt(0.758 * 0.81) = 0.78`. Weighed by the share of each support point's
own prior instead, `var / (var + explained)`, the uncertainty of the four
sizes falls on one curve that rises with distance (the roadmap's "A
categorical's `uncertainty` on a support" proposes this).

![The block route: the variance as stored, its share of the sub-block's own prior, and the uncertainty weighed by that share](benchmarks/figures/rock_uncertainty_block_route.png)

The probabilities read the same moments, so a sub-block's category
probability is that of its mean latent. That is sharper than the expected
share of the sub-block which `CategoryMapIndicator`'s docstring describes:
within 10 m of a sample the 20 m blocks' entropy is 0.42 against 0.52 at
their sub-block centres, while far from the data the two agree
(0.807 / 0.802).

**The other candidates, measured at points along eight transects leaving
the data.** None of them makes the block map non-monotonic:
- the latent variance grows monotonically once a line has left the data
  for good, the largest step down 0.0035;
- the coverage weights hand a location from one expert to the other
  without a step in the variance;
- the walk's variance dips and recovers, and its reader's variance does
  not follow;
- the entropy peaks at 0.86-0.87 at mid-distance and settles at 0.80, the
  map's far-field shares rather than `1/N`, so a point's uncertainty peaks
  at 0.92-0.93 and settles at 0.895;
- near the data the uncertainty is low inside a sampled rock and high on
  contacts, as the entropy factor intends, and refinement puts the finest
  blocks on the contacts.

![Uncertainty, latent variance, entropy, the expert weight and the walk's variance along eight transects at point support](benchmarks/figures/rock_uncertainty_transects.png)

GeoScape's Run 12 on the same lattice, a `CategoricalGaussianIndicator`
(the Block Set's live prediction), stores the same four ceilings in its
columns: 0.993, 0.968, 0.913 and 0.768. The cause sits in the network,
not in one likelihood.

**Fixed on the likelihood side (0.12.3).** On a support every categorical
likelihood now weighs the entropy by `var / (var + explained)`
(`likelihood._unexplained`; the model passes `supported=True`), and at a
point by `var` as before. The two forms the roadmap weighed were settled
by measuring Run 10 at points: there `var + explained` is one plus the
spread of the mean over the walk's uncertain input -- median 1.004, up to
1.11 near the data -- and that spread is uncertainty, so dividing by it
would understate a point; on a support `_supported` returns `diag(post)`
and `diag(seen)`, whose sum is the diagonal of `k_pq`, the support point's
prior, exactly. The Block Set predicted again with the fix (stage 5 of the
benchmark): beyond 60 m every size reads 0.888-0.898, and the all-size
median now rises to the farthest bin (0.888, 0.898, 0.898) where it fell
to 0.782; the entropy and the latent variance are the stored columns to
the bit. The gate is `test_support_uncertainty.py`.

![The rock's uncertainty on the Block Set as stored and predicted again with the share of the support's own prior](benchmarks/figures/rock_uncertainty_repredicted.png)
