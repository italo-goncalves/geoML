# Censored and partly missing measurements

Training on measurements the model cannot see whole. That covers a value
reported only as below a detection limit (`<0.01`), a vector row with some
components unassayed, and a mass fraction with zeros or missing parts
(today's `CensoredSimplex`). Two routes, chosen per likelihood:

- **The exact route**, where the warping keeps the columns apart: the
  likelihood scores a censored entry by a probability and leaves a missing
  one out, with no extra machinery beyond a flag reaching it.
- **Stochastic EM**, where it does not: an outer loop that completes the
  unseen values by drawing them from the model (E-step) and trains the
  ordinary likelihood on the completed rows (M-step), so any warping chain
  can follow.

Plan written on 6 December 2026. It merges three earlier pieces:
- the detection-limit plan of 3 September 2026, kept until now only in a
  session note;
- the roadmap item *Stochastic EM as an alternative to `CensoredSimplex`*
  (3 December 2026), set aside the same day;
- the discussion of 6 December on how the Tobit term fits the machinery,
  where else stochastic EM serves, and whether it runs with training by
  expert.

What decided it is that EM also trains on partially missing rows, which
today are thrown away. Status: built on 6 December 2026 for 0.11.0 (stages
0-10; results under *Results*). Of the decisions marked **D** below, D1-D3
and D7 were agreed on 6 December, D4 and D5 were settled by E2, and D6 and
D8 are recommendations still to confirm.

Generalized on 13-14 December 2026 for 0.12.0 (branch
`feat/general-censoring`): detection limits reach `CensoredSimplex` on both
routes, stochastic EM completes rows behind links that drop directions, and
the censored likelihood's memory on a GPU fell to a quarter. Results under
*December 2026*.

## Why

- **Partly missing rows are dropped.** `VectorVariable.get_measurements`
  marks a row missing throughout when any component is missing, whatever the
  likelihood. A campaign that ran a shorter assay suite loses every sample
  it touched. Only `MassFractionVariable` hands partial rows over, and only
  `CensoredSimplex` scores them.
- **Detection limits are substituted.** A `<dl` value enters as a number,
  usually dl/2, which Helsel (2012) measures as the worst of the usual
  treatments. Nothing in geoML can say "below this".
- **`CensoredSimplex` is expensive and narrow.** It trains at 7x
  `Gaussian`'s cost on complete rows and 30x on the gate's mix. It refuses
  any mixing link after the simplex warping (`_simplex_and_links`), and it
  scores at most three missing parts (`max_hidden`).

## Words

`CONTEXT.md` already defines **censored** (a value known only to lie on one
side of a threshold), **mass fraction** and **missing part**. To add when
the decisions are settled:
- **censoring** (the column): for each entry, whether its number is a
  measurement or a limit the value lies below or above;
- **completion**: the unseen values of a row drawn by the E-step;
- **completed row**: a row with its completion in place.

*Imputed* stays on the avoid list: a completion is a draw that changes every
cycle, not a value filled in once.

## Where the machinery stands (read 6 December 2026)

- `_ContinuousLikelihood.log_lik` (`likelihood.py:895`) warps the row,
  takes the expectation of `distribution.log_prob(y_warped)` over the latent
  and adds `log_derivative`, both weighted by `has_value`. The expectation
  is Gauss-Hermite where `warping.elementwise` holds, the realizations
  otherwise.
- With `size > 1` it averages `has_value` over the row, and `forward`
  returns one log-derivative per row. So even under an elementwise warping
  a partial row would score its placeholder columns. That has never shown
  only because no partial row reached it.
- Per-row side information has no way in. `training_input()` returns `{}`
  on every variable, `full` and `svi` call it once with the whole data and
  close over it in the traced step, and `train_by_expert` passes `{}`
  outright.
- `y` and `has_value` are stacked by `_stacked_measurements`
  (`models.py:1860`) and indexed per batch by all three trainers
  (`models.py:2202`, `3827`).
- `_whole_rows` already takes out rows a likelihood cannot score, asking
  `_scored_rows`. That is the door partial rows will come through.

## Design

### Data: `censoring`

- **A small integer column on every continuous variable and every
  component** (D1, agreed): 0 where the number is a measurement, −1 where
  the value lies below it, +1 where it lies above. One column holds both
  sides, so a laboratory's `<0.01` and `>10` can share a column.
  It is declared in `_ZARR_ATTRS` and `_COLUMNS` with the role `measurement`.
  Zarr, subsetting, carrying, the frames, the export and
  `clear_predictions` then follow from the declaration.
- **Absent means 0 everywhere.** A store written before it
  reads that way.
- **Where an entry is censored, `measurements` holds the limit.**
  Histograms, subsetting and the old readers keep working on a number.
- **Missing stays NaN.** A missing entry is "censored" on the whole line,
  and the E-step treats both the same way.
- **Ways in:**
  - `add_continuous_variable(..., censoring=)` and the vector and
    compositional twins;
  - `variable.set_censoring(codes)`;
  - on drillholes, `IntervalTable(..., detection_limits={column: value})`
    in the column's unit, and `<x` / `>x` text parsed at ingestion into the
    value and the flag. A limit that varies by campaign comes from the text;
    the table's limit is the default for blanks marked `<`.
- **Compositing (D2, agreed).** A composite with any censored contributor
  is censored below the composite computed with those contributors at their
  limits. The lower bound (the same composite with them at zero) is
  discarded; an interval would need a second column, kept for later.
- **Vector variables hand partial rows over (D3, agreed).**
  `VectorVariable.get_measurements` returns `has_value` per column, and
  `_whole_rows` collapses the rows a likelihood cannot score, with its
  warning, as it does for mass fractions today. A likelihood that never
  scores partial rows therefore sees exactly what it sees now.

### The exact route (elementwise warpings)

- **The Tobit term.** For a censored entry, `log_lik` uses
  `distribution.log_cdf(forward(dl))`, or `log_survival_function` above a
  limit, where `log_prob(y_warped)` stands, and drops that entry's
  log-derivative: a probability does not change under a change of variable.
  Both the quadrature and the samples branch take it unchanged. `Mixture`
  needs a CDF assembled from its components in `_MixtureDensity`.
- **Example.** Zn with a limit of 0.01 %, a warping sending 0.01 to −1.8,
  and a noise s.d. of 0.32. A latent value of −1.2 scores
  log Φ(−0.6 / 0.32) = −3.55; one of −2.4 scores log Φ(+1.90) = −0.03.
  The term is flat below the limit, where substitution would pin the value.
- **Partial rows.** An elementwise warping returns its log-derivative per
  column (a new `forward(..., per_column=True)`), `has_value` stays per
  column, and `_PARTIAL_ROWS` becomes a property:
  `warping.elementwise and the noise factorizes over columns`. Where it
  holds the missing column simply drops out, exactly.
- **The plumbing.** `_stacked_measurements` returns a third array, the
  `censoring` codes as stored. It rides beside `has_value` into
  every trainer's step, indexed by the same rows: `train_full`,
  `train_svi`, `train_by_expert` (both step builders),
  `cross_validate`'s `_set_data`, and `predict`'s measurement check. This
  is the batched per-row input the change-of-support likelihood will also
  need.
- **Initialization.** Censored entries are left out of
  `warping.initialize`; that was the September rule. An elementwise warping
  starts each column on what it holds; a mixing one starts on the complete
  rows, as now. E3 measures whether that biases the start.

### Stochastic EM (any warping)

**The completion point.** Each kind of likelihood completes at the point in
its chain where the constraints are boxes:
- **`_ContinuousLikelihood`** completes in the coordinates **before its
  first mixing link**. There, censored and missing entries are bounds on
  single columns: the first elementwise links (`BoxCox`, `Log`) keep the
  data's order. The completed values are mapped back to data units and
  written into `y`, so the M-step is the ordinary likelihood on complete
  rows, its whole chain trained.
- **`CensoredSimplex`** completes the latent row after the simplex warping:
  the shift `tau`, zeros below `tau − 1/alpha`, and the split of what the
  observed parts leave between the hidden ones. A zero has no data-space
  value a completion could stand for. The M-step trains `Gaussian` with the
  links after the simplex warping. The simplex warping stays fixed during
  stochastic EM, since its power can be read only off the censored
  likelihood. Since December a part held below or above a detection limit
  shares the remainder with the parts not assayed, its share kept on its
  side of the limit, and the links may drop directions (*December 2026*).

**The E-step.** Given the current model, for each row:
1. Draw the latent `f` at the row from `q(f_n)`, the marginal draws
   `_data_log_lik` already makes.
2. Draw the completion from `p(completion | observed, f, θ)`, by the kind
   of chain that follows the completion point:
   - elementwise: independent draws per column, truncated normals (exact);
   - a linear mixing link: Gibbs sweeps, each column a truncated normal
     given the others;
   - a nonlinear mixing link or a noise that is not Gaussian:
     Metropolis-within-Gibbs, its step size tuned to an acceptance rate.

The chain's state carries over between cycles, so a few sweeps per cycle
are enough.

**The M-step.** A warm-started run of the trainer the caller names, on
`self.y` with the completions in place. The rows stay the rows, so the
batching, the weight tables and the expert plan are untouched: they depend
on coordinates and on which rows hold anything, and a completion fills only
rows already measured. `y` is swapped in place, never through `_set_data`,
which would drop training-by-expert's optimizer state.

**Copies or averaging (D4, decided by E2).** Several completions per row
(`n_imp`) ride on a **trailing axis inside the row**, `y` shaped
`[n, columns, n_imp]`, with the likelihood averaging over it. Copies stored
as extra rows weighted `1/n_imp` would be counted `n_imp` times by training
by expert, which samples rows by `plan["table"]` and scales by
`plan["total"]` with no regard for `has_value`. With `n_imp = 1` the
alternative is to average the parameters over the last cycles. E2 decides;
the driver gets whichever is chosen only after the user has seen E2's
numbers.

**Within the cycles:**
- **Stopping.** The bound jumps at every cycle. Every M-step's bound goes
  into `training_log` with a marker per cycle (GeoScape #65); convergence
  is read from the parameters, and `_Convergence` is reset per cycle.
- **Learning rate (D5, measured in E2).** Training by expert decays its
  rates 0.999 a step across calls, so late M-steps barely move. That is
  the textbook schedule for stochastic EM, but it is chosen, not inherited:
  a decay carried over versus a rate reset per cycle.
- **Seeds.** The E-step is seeded by the model's seed and the cycle, so a
  run replays and splitting it into calls reproduces one call.
- **Cancelling.** The `progress` task is `"sem"`. A cancel between or
  inside cycles leaves a trainable model with the data's own `y` restored
  (`try`/`finally`), and the chain state is not saved.
- **Mixed models.** In a model with several likelihoods, stochastic EM
  completes only those that cannot score their rows exactly; the others
  keep the exact route inside the same M-step.

**The general part and the specific part.** Other likelihoods may need EM
later, so the split follows the December plan:
- **General, with nothing simplex-shaped in it:** the driver
  `VGPNetwork.train_sem(cycles, iterations, method="full"|"svi"|"expert",
  n_imp, sweeps)`, plus `stats/mcmc.py` (the 1-D grid sampler, the
  truncated normal, Metropolis-within-Gibbs with step tuning).
- **A protocol on `_Likelihood`:** `_EM_COMPLETES`, `em_start`,
  `em_complete` (the chain state per row, opaque to the driver),
  `log_lik_completed` and `em_exact` (whether the exact route already
  scores this likelihood's rows, so stochastic EM leaves it alone).
- **Specific:** `_ContinuousLikelihood`'s conditionals in a module of
  their own, and `stats/censored_sem.py` for `CensoredSimplex`'s.

### Prediction, scores and figures

- **Prediction** is unchanged: the model predicts the ground, not the
  report.
- **`predict_measurements`** reports a number even below a limit, since a
  model may read what a laboratory would censor (D6).
- **Scores.** The PITs, `cross_validate`'s scores, `conformalize`,
  `accuracy` and `spread_check` use uncensored entries only, and say so.
  A censored entry gets P(below its limit) as a diagnostic column. The
  hold-out comparisons in the experiments score held-out rows by CRPS on
  the truth, which is known there, never by the bound (the measures differ
  by censoring pattern).
- **`histogram`** draws censored entries as a hatched bar at the limit.

### Training by expert

Compatible, as worked out on 6 December. Training by expert reads
`self.y[idx]` per batch like the others. The expert plan depends on
coordinates, parameters and which rows hold anything, none of which a cycle
changes. The E-step is a prediction at the data rows: batched, with no
gradients, so the memory that pushes a model to train by expert does not
block it. Three things need care, each covered above: copies on the
trailing axis rather than as rows, `y` swapped in place, and the stopping
rule and the decay across cycles. E6 checks the result.

## Other uses of stochastic EM, recorded

- **In this plan:** detection limits and partial rows under mixing chains,
  and `CensoredSimplex`'s mixing links.
- **Natural next uses**, needing only a new likelihood protocol:
  - interval-censored composites, if D2 is later relaxed (the same sampler
    with two bounds);
  - the categorical likelihoods by data augmentation (Albert & Chib 1993),
    where an exact integral is hard: `CategoryMapIndicator`'s simplex
    branches and `HierarchicalGaussianIndicator`'s nested cuts. For
    `CategoricalGaussianIndicator` the quadrature is exact and cheaper.
- **Possible, not checked:** block or reconciliation means under a
  nonlinear warping (sub-block values drawn given the block's mean, by
  Metropolis). Whether geoML trains on block-support measurements today
  was not checked.
- **Not worth it:**
  - the labels of `Mixture` and `LikelihoodMixture`, already marginalized
    exactly by a log-sum-exp;
  - uncertain locations, whose E-step would have to draw positions through
    the field, at more cost than the expected kernel that handles them now.

## Experiments

Every experiment starts with a smoke run on tiny data: end to end including
saving, shapes, no NaN, the metric moving the right way. The smoke run is
timed, and the full run's estimate goes to the user before it starts. Full
runs go in the background under the progress helper, one at a time, in a
capped `systemd-run` unit. Seeds fixed; scripts in `docs/benchmarks/`.

**The test data (D7, agreed).** No bundled data set reports detection
limits, so one is made: Walker Lake, with a percentile of the samples' V
taken as the limit, every sample below it reported as the limit and flagged
censored below (−1). Walker suits every experiment below: the exhaustive grid
gives the truth at every location, V's 22 zeros fall below any such limit
as real zeros below a laboratory's limit do, and U is unmeasured at 195 of
the 470 samples, which is the partial-row case with nothing removed by
hand. Tests use a small subset of the same construction.

**E1: does the Tobit term earn its place?** (gate for stage 2)
- **Data:** Walker's V alone, the limit at the samples' 30th and then 50th
  percentile.
- **Arms:** dl/2 substitution; dropping censored rows; the exact Tobit term.
- **Measured against the exhaustive grid:** its mean and variance, the
  proportion below three cut-offs near the limit, and CRPS and 90% coverage
  of the grid's values. The sample is fixed, so the 10 seeds vary the
  model's own randomness only.
- **Stop rule:** if the Tobit term is not measurably better than
  substitution, the exact route stops there and the user hears it.

**E2: how stochastic EM should complete** (gate for stage 6's driver)
- **Data:** E1's Walker V at the 50th percentile, where the exact Tobit is
  the reference; then the `docs/benchmarks/censored_simplex.py` data, where
  `CensoredSimplex` is.
- **Arms:** `n_imp` ∈ {1, 3, 10, 30} × {last cycle's parameters, averaged
  over the last cycles} × iterations per cycle ∈ {two values} × {decay
  carried over, reset per cycle}. Full batch, 10 seeds.
- **Measured:** noise s.d. over its true value; the share of censored
  entries (or rows with a zero) the model predicts; held-out CRPS and
  coverage; parameter jitter over the last cycles; E and M wall time; peak
  memory.
- **Decision:** the cheapest arm inside the reference's seed spread, read
  off a cost-against-error plot. The numbers go to the user, who chooses.

**E3: partial rows** (gate for stage 7)
- **Data:** first Walker's (V, U), U unmeasured at 195 samples, under a
  mixing chain (`BoxCox → RobustPCA → ZScore`), the truth from the
  exhaustive grid. Then Jura's metals under the manual's vector chain
  (`BoxCox → RobustPCA → ZScore → SinhArcsinh → ZScore`), entries removed
  in two patterns: 30% at random, and a block of the map where three
  metals were "not assayed", the shape a short campaign leaves.
- **Arms:** dropping partial rows (today); stochastic EM; and under an
  elementwise chain (`BoxCox → ZScore`) the exact route, as the reference
  stochastic EM must match.
- **Measured:** CRPS and coverage on the removed entries, whose truth is
  known, and on held-out locations; the warping's start against the one
  fitted on the full data.

**E4: detection limits under a mixing chain** (gate for stage 7)
- **Data:** Walker's (V, U) under E3's mixing chain, V's limit at the
  samples' 30th percentile: censored entries and partial rows in one data
  set. Then Jura's metals with a limit on one metal at its 30th
  percentile.
- **Arms:** substitution; dropping; stochastic EM.
- **Measured:** as E1, on the metal with the limit and on the others, which
  the mixing link couples to it.

**E5: `CensoredSimplex` by stochastic EM** (the roadmap item's gates,
stage 8)
- **Data:** `docs/benchmarks/censored_simplex.py`.
- **Arms:** stochastic EM against the exact `CensoredSimplex`; CRPS,
  coverage and the share of rows with a zero, at its training cost.
- **Then a case `CensoredSimplex` cannot fit:** `PowerSimplex` followed by
  a mixing normalization, against the same data without zeros.
- **Also:** rows with four or more hidden parts, past `max_hidden`.

**E6: the trainers agree** (stage 6)
- **Data:** a model of four experts on E3's data, small enough to train
  every way.
- **Arms:** stochastic EM with `method="full"`, `"svi"` and `"expert"`,
  the arm E2 chose.
- **Passes if** the parameters and held-out scores lie within E2's seed
  spread of one another.

## Results

### E1 (6 December 2026): the Tobit term earns its place

`docs/benchmarks/censored_e1.py`, Walker's V declustered, five seeds per
arm, scored on a quarter of the exhaustive grid (and on its 85% within 10 m
of a sample, which says the same). Arms as planned, plus `tobit_start`: the
model built on the substituted data, so its warpings start there, then
trained by the Tobit term on the censored data.

| limit | arm | mean (truth 278) | CRPS | 90% coverage |
|---|---|---|---|---|
| 30th pct (233.9) | substitution | 325.3 | 102.98 ± 0.51 | 0.531 |
| | drop | 468.8 | 194.75 ± 2.18 | 0.304 |
| | **tobit** | **300.0** | **94.37 ± 0.80** | **0.656** |
| | tobit_start | 334.8 | 105.58 ± 0.93 | 0.507 |
| 50th pct (424.0) | substitution | 347.1 | 126.51 ± 0.84 | 0.428 |
| | drop | 607.0 | 309.59 ± 1.57 | 0.152 |
| | **tobit** | **343.4** | **114.34 ± 1.42** | **0.520** |
| | tobit_start | 380.4 | 133.05 ± 0.74 | 0.415 |

**The stop rule passes:** the Tobit term beats substitution by 8% and 10%
of CRPS, ten seed spreads, at the same cost (about 70 s a fit); dropping
the censored rows is worst by far, as expected of throwing away the low
tail. Under-coverage is every arm's, the coarse Exponential model's rather
than the censoring's.

**The first run found a bug, and the start is half the result.** In the
first E1 the Tobit term lost to substitution (CRPS 139 against 128): the
links' starts read only the uncensored values, so with half the samples
censored the Box-Cox exponent's profile likelihood saw a truncated
distribution and pinned the exponent at its bound. The starts now profile
a Gaussian in which each censored entry scores the probability of its
side (`warping._censored_normal`, `_profile_start(side=)`); links that
read no codes start on the uncensored rows, and past a mixing link only
the clean rows go on. On the diagnostic fit the exponent went from 0.55 to
0.97 (the full data's start) and CRPS from 139 to 101.5, against 96 for a
model given the uncensored values. `tobit_start` shows the same from the
other side: the Tobit term trained from a substitution start stays behind
substitution itself within E1's budget.

### E2 (6 December 2026): how stochastic EM completes

`docs/benchmarks/censored_e2.py`, E1's data at the 50th percentile, three
seeds, 600 M-step iterations in all, the elementwise chain forced through
stochastic EM so that the exact Tobit fit is the reference. CRPS on the
grid, at the last cycle's parameters and averaged over the last five:

| `n_imp` | iterations × cycles | optimizer | last | averaged | noise (avg) | E + M s |
|---|---|---|---|---|---|---|
| exact | 600 | | 114.89 ± 1.11 | | 0.2006 | 78 |
| 1 | 20 × 30 | carried | 127.65 ± 2.60 | 128.64 ± 2.37 | 0.223 | 84 |
| 1 | 20 × 30 | reset | 131.46 ± 1.14 | 133.66 ± 2.57 | 0.685 | 81 |
| 1 | 100 × 6 | carried | 125.50 ± 5.10 | **120.95 ± 2.45** | 0.204 | **75** |
| 1 | 100 × 6 | reset | 124.21 ± 5.54 | 127.02 ± 3.78 | 0.376 | 75 |
| 3 | 100 × 6 | carried | 127.87 ± 2.02 | 120.25 ± 0.30 | 0.208 | 92 |
| 10 | 20 × 30 | carried | 126.76 ± 1.26 | 127.81 ± 1.04 | 0.223 | 169 |
| 10 | 100 × 6 | carried | 126.15 ± 0.78 | 121.26 ± 0.70 | 0.209 | 158 |
| 30 | 100 × 6 | carried | 126.25 ± 0.39 | 121.34 ± 1.00 | 0.209 | 356 |

(The rest of the grid -- `n_imp` 3 at 20 iterations, the resets at 3 and
10 -- reads the same way. The peak memory the script records is the
process's high-water mark across arms run in order, not each arm's.)

**No arm reaches the reference's spread**, so the rule -- the cheapest arm
inside it -- picks none; the nearest is taken instead, and every arm keeps
the censored share the reference predicts (0.70-0.72 below the limit
against 0.715).
- **D4, averaging rather than copies.** Averaging the parameters over the
  last cycles is what closes most of the gap (125.5 → 121.0 at one
  completion), and copies add nothing it does not (three: 120.3, inside
  its spread, at 1.2 times the time; ten: 121.3 at twice it; thirty: 121.3 at 4.7 times). So
  `train_sem` keeps rows as rows, which is also what training by expert
  needs (copies as rows are refused there), and the trailing copy axis was
  not built.
- **D5, the optimizer carried over.** A reset each cycle restarts Adam's
  decayed rate and the noise trains to two to four times its value, worse
  at every setting.
- **Longer M-steps.** 100 iterations a cycle beat 20 once averaged.

`train_sem`'s defaults are that arm: ten cycles of 100 iterations, the
last five averaged, one completion, the optimizer carried; the same cost
as the exact fit. The 5% of CRPS it leaves behind the exact route on this
data is the price of drawing what the exact route integrates, which is why
the exact route stays wherever it applies (D8).

### E3 and E4 (6 December 2026): partial rows and limits under a mixing chain

`docs/benchmarks/censored_e3.py`, Walker's (V, U) as one vector variable,
U unmeasured at 195 of the 470 samples, declustered on V; E4 also censors
V below its samples' 30th percentile. Three seeds, 1000 iterations in all
(stochastic EM at its defaults). Every sample lies on a node of the
exhaustive grid, so the unseen entries are scored against their truth;
`grid` is a quarter of the exhaustive grid. CRPS (mean of three seeds,
with their spread) and 90% coverage:

| E3 | s | U unseen | grid V | grid U |
|---|---|---|---|---|
| drop partial rows (mixing chain) | 82 | 301.0 ± 15.5 / 0.36 | 168.8 ± 5.2 / 0.44 | 300.4 ± 14.1 / 0.39 |
| stochastic EM (mixing chain) | 79 | **151.1 ± 2.4** / 0.54 | **91.2 ± 0.3** / 0.70 | **177.0 ± 1.2** / 0.55 |
| exact route (elementwise chain) | 81 | 298.0 ± 7.8 / 0.32 | 94.5 ± 1.2 / 0.60 | 294.0 ± 5.8 / 0.35 |

| E4 | s | U unseen | V censored | grid V | grid U |
|---|---|---|---|---|---|
| drop | 79 | 407.7 ± 19.5 / 0.27 | 351.4 ± 8.0 / 0.00 | 231.8 ± 6.5 / 0.31 | 399.9 ± 17.4 / 0.29 |
| substitution | 77 | 290.6 ± 17.7 / 0.36 | 230.0 ± 8.3 / 0.07 | 167.0 ± 5.7 / 0.43 | 289.7 ± 15.1 / 0.38 |
| stochastic EM | 78 | **166.1 ± 1.5** / 0.49 | 129.2 ± 2.0 / 0.49 | 103.2 ± 0.9 / 0.65 | **182.8 ± 1.5** / 0.51 |
| exact route (elementwise) | 79 | 284.6 ± 6.5 / 0.34 | **102.0 ± 0.4** / 0.58 | **93.4 ± 0.4** / 0.66 | 282.0 ± 7.3 / 0.37 |

Truth means: U unseen 248.6, V censored 93.3, grid V 278.7, grid U 263.9.

- **Stochastic EM halves the error on U**, measured or not, against every
  other arm, at the same cost. The elementwise chain scores the partial
  rows exactly but cannot carry what V says about U: its two latent
  columns are independent GPs, and only a link that mixes them couples
  the variables. That coupling, not the treatment of the rows, is what
  `train_sem` buys here.
- **On V the exact route stays ahead** (censored V 102.0 against 129.2,
  grid V 93.4 against 103.2): where the elementwise chain is enough, the
  completion noise is a price, as in E2 (D8 stands).
- **Dropping or substituting under the mixing chain is the worst of all**,
  and biased: the means at the unseen U run 590-743 against 249, the
  censored V's 392-512 against 93 -- the chain is fitted on rows that
  exclude the low tail, and the rotation carries that into both columns.
- **Every arm under-covers** (0.3-0.7 at 90%), the exact route included,
  so it belongs to the model at this training budget, not to the
  treatment of the rows.
- **Not run:** the plan's second data set, Jura's metals with entries
  removed at random and in a block. Walker already separates the arms by
  far more than their spread; Jura stays a check for the manual's chapter.

### E6 (6 December 2026): the trainers under `train_sem`

`docs/benchmarks/censored_e6.py`: E4's data (U unmeasured at 195 samples,
V censored below its 30th percentile) under the mixing chain, on four
experts, `train_sem` at its defaults with each trainer as the M-step
(`train_svi` in batches of 120, so 400 steps a cycle against
`train_full`'s 100). Three seeds; noise per warped column, CRPS and 90%
coverage on a quarter of the exhaustive grid:

| M-step | s | noise | V | U |
|---|---|---|---|---|
| `train_full` | 52 | 0.201 ± 0.002, 0.284 ± 0.001 | 109.7 ± 0.2 / 0.52 | 195.7 ± 3.9 / 0.39 |
| `train_by_expert` | 196 | 0.196 ± 0.002, 0.287 ± 0.003 | 108.3 ± 0.7 / 0.53 | 195.0 ± 4.9 / 0.39 |
| `train_svi` | 110 | 0.214 ± 0.003, 0.353 ± 0.006 | 116.8 ± 0.7 / 0.47 | 203.8 ± 3.0 / 0.35 |

**`train_full` and `train_by_expert` agree** within their seed spreads,
noise and scores. **`train_svi` does not**: its noise sits 6% and 24%
higher and its CRPS 6% worse. A control without stochastic EM -- the same
model on the complete rows, `train_full(1000)` against `train_svi(1000)`
-- shows the same gap (noise 0.242/0.234 against 0.274/0.258, CRPS on V
181.0 against 189.9, three seeds each, spreads near 1), so it belongs to
minibatch training on 470 rows at this budget, not to `train_sem`, which
adds no disagreement of its own. The gate passes for what it tests.

### E5 (6 December 2026): `CensoredSimplex` by stochastic EM

`docs/benchmarks/censored_e5.py`: `censored_simplex.py`'s data at a true
power of 0.5 (four parts, 600 rows, a fifth held out, a quarter of the
training rows missing parts), three seeds, 1000 iterations in all (ten
cycles of 100 for stochastic EM). Scored on the held-out rows: CRPS of a
measurement per part, 90% coverage, the share of measurement samples with
a zero against the held-out rows'.

| data | arm | rows | s | CRPS | cov. 90 | zeros (held out) |
|---|---|---|---|---|---|---|
| plain | exact | 485 | 135 | 0.0288 ± 0.0040 | 0.957 | 0.267 (0.277) |
| | sem | 485 | 9 | 0.0318 ± 0.0035 | 0.984 | 0.292 |
| | sem, mixing links | 485 | 9 | 0.0313 ± 0.0031 | 0.975 | 0.279 |
| | `Gaussian`, mixing, zero-free rows | 274 | 7 | 0.0304 ± 0.0022 | 0.927 | 0.159 |
| noise correlated 0.7 | exact | 485 | 133 | 0.0174 ± 0.0020 | 0.969 | 0.244 (0.256) |
| | sem | 485 | 10 | 0.0233 ± 0.0015 | 0.998 | 0.273 |
| | sem, mixing links | 485 | 9 | 0.0210 ± 0.0010 | 0.992 | 0.258 |
| | `Gaussian`, mixing, zero-free rows | 282 | 6 | 0.0178 ± 0.0009 | 0.932 | 0.161 |
| up to three parts hidden | exact, `max_hidden=2` | 450 | 133 | 0.0288 ± 0.0039 | 0.958 | 0.266 (0.277) |
| | sem | 485 | 15 | 0.0320 ± 0.0033 | 0.983 | 0.277 |
| | sem, mixing links | 485 | 17 | 0.0319 ± 0.0027 | 0.977 | 0.266 |

- **Stochastic EM matches the exact route's zeros at a fifteenth of its
  time**, within a seed spread of its CRPS on the plain data. It keeps every
  row, the rows past `max_hidden` included, which the exact route drops.
- **The mixing links help where the noise is correlated**, as they should
  (0.0233 → 0.0210), but **they do not reach the exact route on the
  elementwise chain** (0.0174): on this data, a twentieth of the
  iterations' worth of training lost to completion noise costs more than
  the mixing buys. The case `CensoredSimplex` could not fit is now fitted,
  not yet won.
- **The usual `Gaussian` on the zero-free rows** scores close on CRPS --
  the zero-free rows are the easy ones, and most held-out parts are
  positive -- but predicts a zero in half as many rows as the data hold,
  the failure `CensoredSimplex` exists for.

**The E-step's latent: a draw, not the mean.** Stochastic EM over-covers on
the correlated data, so the E-step's choice of the latent it completes
given was measured again: a draw from `q(f)` (built) against `q(f)`'s mean
(the mean-field fixed point, where `exp E_q log p(w | f)` is the noise at
the mean). Three seeds each: on E5's correlated data the mean scores
0.0217 and 0.0200 against 0.0233 and 0.0210 (a seed spread), and on E2's
arm 134.5 against 121.0 (five spreads). The draw stays; the over-coverage
is the exact route's too (0.96-0.97) and belongs to the data.

## December 2026: limits in `CensoredSimplex`, links that drop directions, memory

Two failures of one GeoScape project on a deposit's assays (reported here as
*one deposit*; its data stay outside the repository) started this work. A
minibatch fit with `CensoredSimplex` aborted on a 16 GB GPU, and a fit under
`ScaledSimplex → PCA(9, 8) → ZScore` was refused, because the completion had
no law along the direction the PCA drops.

### What was wrong

- **`CensoredSimplex` ignored detection limits.** Its exact route read a
  part below a limit as not assayed, so "below 0.01" said no more than no
  assay. Under `train_sem` the codes never reached `SimplexCompletion`, so
  a censored part was completed as an exact value at its limit. And the
  rest the door made beside a censored part was computed from the limit as
  though it were a value.
- **The memory was padding.** The likelihood took the bent chain of links
  through a matrix as wide as the composition and as tall as its busiest
  part. Measured by replaying the fit batch by batch
  (`docs/benchmarks/svi_memory_replay.py`): 0.258 GiB a row hiding three
  parts, 7.4 GiB at the heaviest batch, the batch that aborted. Each
  spline value is now read in its own column: 0.071 GiB a row, 2.8 GiB at
  the heaviest batch, 14% faster. Chunking the heavy rows was measured
  too and dropped: the same cost a row at 2.8 times the time.
- **geoML does not cap the GPU** (Q6 of the plan). A library that did
  would overrule its caller's limit. The models reference says how to cap
  it, and GeoScape's runner is to cap it at about 85%, so that a shortage
  raises instead of killing the process.

### What was built

- **The exact route scores limits.** A part below its limit is a hidden
  part bounded to the shares under it, keeping its zero face; above, the
  shares over it, with no zero face. Every face rule takes the bounds, and
  below plus above make up the part not assayed, to rounding. The rest
  beside a censored part is missing: a composition records whether its
  last part is a rest the door made (`rest`).
- **Stochastic EM completes a censored part on its side.** It shares the
  remainder with the parts not assayed, and the chains start from shares
  that respect every limit. Rows with nothing left to share are drawn by
  exact Gibbs where the links are affine.
- **Links that drop directions.** A link with fewer outputs than inputs
  declares `dropped_directions()` and `residual_variance()` (`PCA` and
  `RobustPCA`; the dropped axes are kept in saves). After a simplex
  warping, a dropped direction with every part on one side, behind affine
  links, is pinned exactly: each row moves along its shift onto the plane
  the link maps back to, which no composition can see. Run 2's
  `PCA(9, 8)` is that case. Any other dropped direction takes the
  probabilistic PCA residual. A narrowing link that does not declare what
  it drops is refused, and `completion_coordinates()` reports where each
  likelihood completes a row.

### E7: Walker under mixing and low-rank chains

`docs/benchmarks/censored_e7.py`: E4's data, Walker's (V, U) with U
unmeasured at 195 samples and V censored below its 30th, then 50th,
percentile. Three seeds, 500 iterations. The chains:
- `elementwise`: `BoxCox → ZScore`, on the exact route;
- `mixing`: `BoxCox → RobustPCA → ZScore`;
- `lowrank`: `BoxCox → PCA(2, 1) → ZScore(1)`, a GP of size 1.

CRPS (mean of three seeds, with their spread):

| limit | arm | rows | U unseen | V censored | grid V | grid U |
|---|---|---|---|---|---|---|
| 30th pct | exact route (elementwise) | 470 | 284.6 ± 6.5 | **102.0 ± 0.4** | **93.4 ± 0.4** | 282.0 ± 7.3 |
| | drop, mixing | 236 | 407.7 ± 19.5 | 351.4 ± 8.0 | 231.8 ± 6.5 | 399.9 ± 17.4 |
| | substitution, mixing | 275 | 290.6 ± 17.7 | 230.0 ± 8.3 | 167.0 ± 5.7 | 289.7 ± 15.1 |
| | stochastic EM, mixing | 236 | **166.1 ± 1.5** | 129.2 ± 2.0 | 103.2 ± 0.9 | **182.8 ± 1.5** |
| | drop, low rank | 236 | 242.7 ± 0.0 | 425.6 ± 3.7 | 283.3 ± 3.5 | 257.6 ± 0.0 |
| | substitution, low rank | 275 | 228.2 ± 0.2 | 283.8 ± 4.3 | 207.1 ± 4.6 | 242.3 ± 0.2 |
| | stochastic EM, low rank | 236 | 244.8 ± 0.0 | 119.2 ± 1.7 | 99.2 ± 0.3 | 259.9 ± 0.0 |
| 50th pct | exact route (elementwise) | 470 | 289.7 ± 5.6 | **122.3 ± 1.7** | **112.5 ± 1.5** | 287.0 ± 5.2 |
| | drop, mixing | 186 | 554.0 ± 18.2 | 386.0 ± 3.2 | 322.9 ± 3.5 | 543.4 ± 18.3 |
| | substitution, mixing | 275 | 303.3 ± 9.4 | 177.8 ± 2.1 | 169.9 ± 1.1 | 296.8 ± 8.9 |
| | stochastic EM, mixing | 186 | **207.1 ± 4.6** | 166.1 ± 2.9 | 149.2 ± 3.1 | **215.5 ± 4.7** |
| | drop, low rank | 186 | 237.4 ± 0.0 | 535.3 ± 2.2 | 452.8 ± 2.7 | 251.9 ± 0.0 |
| | substitution, low rank | 275 | 1446.5 ± 36.5 | 167.2 ± 0.1 | 256.1 ± 0.2 | 1425.0 ± 35.5 |
| | stochastic EM, low rank | 186 | 241.5 ± 0.1 | 179.4 ± 6.0 | 146.5 ± 4.2 | 256.4 ± 0.1 |

- **The gate passes.** Under both chains stochastic EM beats dropping and
  substitution on V, by a third to two thirds of the CRPS. The mixing
  rows reproduce E4's to the decimal, so the generalized E-step changed
  nothing there.
- **The exact route stays ahead on V** wherever an elementwise chain is
  enough (D8 stands).
- **One column cannot carry two variables.** Under the low-rank chain
  every arm predicts U at 5 to 38 against a truth of 249, with coverage
  under 0.15. A prediction draws nothing along the dropped direction,
  which here carries most of U, so U comes back with neither its level
  nor its spread, and its CRPS is about the spread of the truth.
- **The direction a PCA keeps is fragile.** In the substitution arm at the
  50th percentile, the PCA kept U's direction rather than V's. V was then
  predicted at a constant 25 and U at 2116.

### E8: one deposit, held out by hole

`docs/benchmarks/censored_e8.py`, given the GeoScape exchange folder as an
argument. 807 rows, 709 assayed, 13 holes. Eight oxides and a rest, five of
them censored below a laboratory's limit, 0.8% to 14.7% of their entries.
Four folds of whole holes. Treatments:
- **drop**: the censored entries removed;
- **substitute**: half the limit, read as a value;
- **censor**: the limit and its side, scored as such.

Chains:
- **exact**: `ScaledSimplex(9) → ZScore(9)`, trained by `train_full(600)`;
- **low rank**: `ScaledSimplex(9) → PCA(9, 8) → ZScore(8)`, by
  `train_sem` (six cycles of 100).

Scores: the CRPS of a measurement per oxide over the measured held-out
entries, and the Brier score of falling below the limit for the censored
oxides. Means over the four folds:

| arm | rows | s a fit | SiO2 | Al2O3 | FeO_total | CaO | Brier Al2O3 | TiO2 | CaO | MgO | MnO |
|---|---|---|---|---|---|---|---|---|---|---|---|
| drop, exact | 525 | 1554 | 7.21 | 1.62 | 12.04 | 4.66 | 0.126 | 0.194 | 0.153 | 0.201 | 0.044 |
| substitute, exact | 532 | 164 | 7.11 | 1.64 | 12.50 | 4.93 | 0.147 | 0.212 | 0.148 | 0.194 | 0.045 |
| censor, exact | 525 | 1545 | 7.23 | 1.61 | 12.49 | 4.74 | 0.147 | 0.236 | 0.170 | 0.207 | 0.050 |
| drop, low rank | 532 | 21 | 7.21 | 1.62 | 12.47 | 4.76 | 0.135 | 0.194 | 0.144 | 0.176 | 0.044 |
| substitute, low rank | 532 | 22 | 7.16 | 1.60 | 12.29 | 4.55 | 0.147 | 0.215 | 0.138 | 0.177 | 0.035 |
| censor, low rank | 532 | 21 | 7.56 | 1.70 | 12.60 | 4.62 | 0.162 | 0.234 | 0.138 | 0.176 | 0.048 |

(The exact route drops the rows hiding more than three parts, `max_hidden`;
stochastic EM keeps them.)

- **No treatment wins on this deposit.** The CRPS of every oxide lies
  within a few percent across the six arms. On the Brier score censoring
  is a little behind dropping.
- **The low-rank chain by stochastic EM equals the exact route at a
  seventieth of its time** (21 s a fit against 26 minutes). This is the
  fit the project had been refused.
- **Every arm overpredicts falling below the limit**, 22-56% of the held-out
  entries per fold against 1-23%, and the cause is the measurement
  noise, not the treatment. The deposit's assays hold no exact zero. The
  realizations of the ground are zero in at most 1.4% of draws per oxide
  (fold 1). The measurement samples are exactly zero 13-50% of the time,
  SiO2 included, which is never censored. Nearly all the predicted share
  below the limit is those zeros: the noise is added in the warped space,
  and the simplex's way back sets any part pushed under its threshold to
  zero. So E8's Brier scores, and part of every oxide's CRPS, measure this
  rather than the limits. The share is the same under every treatment, so
  the comparison between them stands. Filed on the roadmap.

### Limits recorded

- **Along a dropped direction, the spread is fixed.** The probabilistic
  PCA residual is read off the link when it is initialized and does not
  train, and a prediction draws nothing along the direction. A variable
  carried by that direction is predicted without it (E7's U).
- **Limits the assayed parts rule out.** The unseen parts of a closed row
  share what the assayed ones leave. Parts above their limits need more
  than the limits' sum, and parts below theirs, with no part not assayed
  beside them, can hold no more than theirs; a lone censored part is the
  number held itself. Such rows' censored parts are read as not assayed,
  with a warning to curate the data. Reading the other parts as measured
  with error, so the row need not close exactly, is on the roadmap.
- **A narrowing link must declare what it drops**, and only the linear
  ones (`PCA`, `RobustPCA`) do; any other is refused under `train_sem`
  (Q22).

## Stages

Each stage gets a commit. The branch is `feat/censored-sem` in its own
worktree, merged into `claude` when done.

| | Stage | Check |
|---|---|---|
| 0 | `censoring` on the variables, the ways in, Zarr and the catalogue column; drillhole `detection_limits` and `<x` parsing; compositing (D2); vector variables handing partial rows to `_whole_rows` (D3) | tests: the column through every declaration consumer, a store without it, drillhole parsing and compositing, every existing likelihood seeing exactly today's rows (bit-identical bound on Jura) |
| 1 | The exact route: `censoring` through `_stacked_measurements` and every trainer; the Tobit term; per-column log-derivative and `_PARTIAL_ROWS` for elementwise warpings; `Mixture`'s CDF; initialization without censored entries | tests: the term against a numerical integral; a partial row against the same row's marginal by brute force; batch invariance under `svi` and by expert; nothing censored = bit-identical |
| 2 | **E1** | stop rule |
| 3 | `stats/mcmc.py`: the truncated normal, the grid sampler, Gibbs for linear links, Metropolis-within-Gibbs | tests: every sampler against rejection sampling on small cases, fixed seeds |
| 4 | The protocol on `_Likelihood`; `_ContinuousLikelihood`'s E-step at its completion point; a bare driver loop for the experiments | tests: completions inside their bounds; `em_exact` routing; the E-step seeded and batch-invariant |
| 5 | **E2**, then the user's choice | |
| 6 | `train_sem` with the chosen arm: the trailing copy axis or averaging, all three trainers, progress, cancel, log markers, the stopping rule and decay as chosen; **E6** | tests: chunked calls reproduce one call; a cancel leaves a trainable model and the data's `y`; E6 |
| 7 | **E3 and E4** | gates as stated |
| 8 | `CensoredSimplex` on the protocol (`stats/censored_sem.py`): mixing links allowed when trained by stochastic EM, `max_hidden` lifted there; **E5** | E5 |
| 9 | Scores, diagnostics, `histogram`, `predict_measurements` below a limit (D6) | tests per figure and score |
| 10 | Catalogue: the column, `train_sem` under `fit.train`, and "trains only by `train_sem`" as data (GeoScape #57, #66). Docs: manual chapters 4 (likelihoods) and 9 (drillholes), reference pages, `CONTEXT.md`, `CLAUDE.md`, changelog with the gates' numbers, roadmap closed, the skill | `test_catalogue.py`, `test_skill.py`, the docs build |

The December stages, on `feat/general-censoring`: 0 the glossary; 1 the
memory replay; 2 the memory fixes; 3 the rest hidden beside a censored
part; 4 limits on the exact route; 5 limits in stochastic EM; 6 links
that drop directions; 7 E7 and E8; 8 these records.

## Decisions for the user

- **D1: the censoring column.** Agreed 6 December: one integer column
  named `censoring`, 0 / −1 / +1, rather than a boolean with a side
  declared per variable, so a column holding both `<` and `>` values needs
  no refusal.
- **D2: composites with a censored contributor.** Agreed 6 December:
  censored below the composite with those contributors at their limits.
- **D3: vector variables hand partial rows over.** Agreed 6 December: yes,
  always. Retraining an old model under an elementwise chain on data with
  partial rows will use more data and change its numbers; the changelog
  says so.
- **D4: copies or averaging.** Settled by E2 (agreed on 3 December that
  it would be): averaging, one completion a row. See *Results*.
- **D5: the learning-rate decay across cycles.** Settled by E2: carried
  over the cycles, never reset.
- **D6: `predict_measurements` below a limit.** Recommended: report the
  number.
- **D7: data for the experiments.** Agreed 6 December: Walker with a
  percentile of V taken as the limit (see *Experiments*).
- **D8: the exact route as a feature in its own right.** Recommended: yes,
  for elementwise chains, as well as the reference stochastic EM is tested
  against. It is cheaper than stochastic EM and has no imputation noise.

## Prior art and the grain-count law

*Moved from the roadmap on 2026-12-14.*

**Prior art (novelty check, 2026-11-19).**
Cite this before any docstring or paper describes the likelihood as new.
- At α = 1 with a uniform scale and independent Gaussian latents, the
  censored likelihood is the Gaussian-sparsemax density of Farinhas, Aziz,
  Niculae and Martins (ICLR 2022, arXiv 2108.02658, Appendix B, eqs.
  27–28). That density is a Gaussian factor in the positive parts times a
  one-dimensional integral of Φ over the zero parts. It matches ours to
  6e-9 in log-density (`verification/farinhas_equivalence.py` in the
  research project). They derive it but do not fit it to data.
- The latent-Gaussian-plus-Euclidean-projection model itself is Butler &
  Glasbey (JRSS C, 2008). Their latent lies on the plane `1'z = 1`, and
  beyond D = 3 they fit by Gibbs sampling.
- Spatial models with zeros: Leininger et al. (JABES, 2013) censor each part
  at a fixed zero against a never-zero baseline, with areal CAR effects and
  MCMC.
- Missing parts with a known remainder appear in Dirichlet mixtures (Pillay
  et al., arXiv 2607.27403, 2026), with censored parts as bounds.

Recorded as possibly novel, with no prior match in the library, web search
or arXiv full texts on 2026-11-19:
- the weighted Box–Cox (entmax) generalisation, with the threshold read as
  the latent shift the back-map ignores — a modest step;
- its use as the observed-data likelihood of a GP model of compositions,
  with a row-shared threshold integrated out, no baseline and any number of
  zeros;
- missing parts inside the same integral;
- the sample-volume terms;
- other noise families.

Details are in Section 11 of `scaled_simplex_entmax.tex`.

**The grain-count law is the α = 0 member of the censored family, and
a dominant matrix makes it factorise.** With independent log-gamma latent
noise (shapes = expected grain counts), the censored likelihood at α = 0 is
the scaled Dirichlet density of the grain report (to 1e-13 in
log-density). Its `τ` is the log of the total amount. When the matrix part's
latent noise → 0, the likelihood becomes a product over the other parts,
zeros included (within 3e-7). That is the element-wise factorisation the
grain report assumes for multi-element assays. So one censored-likelihood
implementation can serve both: the Box–Cox warping for the major parts and
the matrix, and the grain law's per-element factors for trace phases.

## References

- Tobin, J. (1958). Estimation of relationships for limited dependent
  variables. *Econometrica* 26(1), 24-36.
- Helsel, D. R. (2012). *Statistics for Censored Environmental Data Using
  Minitab and R*, 2nd ed. Wiley.
- Celeux, G. and Diebolt, J. (1985). The SEM algorithm. *Computational
  Statistics Quarterly* 2, 73-82. [unverified]
- Tanner, M. A. and Wong, W. H. (1987). The calculation of posterior
  distributions by data augmentation. *JASA* 82(398), 528-540.
- Albert, J. H. and Chib, S. (1993). Bayesian analysis of binary and
  polychotomous response data. *JASA* 88(422), 669-679.
- The `CensoredSimplex` references (Butler & Glasbey 2008; Farinhas et al.
  2022) and the research report `scaled_simplex_entmax.tex`, Section 10, for
  the stochastic EM simulation the roadmap item quotes.
