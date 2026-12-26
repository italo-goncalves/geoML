# Roadmap: open work, and what has already been decided

What is being considered, what was tried and dropped, and what was refused
without trying. The second and third parts matter as much as the first: a
rejection here carries the numbers that killed the idea, so it does not come
back around.

Sizes are of the work, not the value: **S** a session or less, **M** a few
sessions, **L** a workstream with its own design record, **XL** research
with an uncertain end. Items marked *[geostat]* came from a 2026-08-16
survey of what the geostatistical toolbox has that this package does not.

Code-anchored tasks live as `# CLAUDE:` notes in the source instead; this
file is for the cross-cutting ones. Design records for finished work are the
`docs/*.md` files, published under "internals" on the documentation site.

---

## 1. Modelling and inference

### Experts and inducing points

**M — Coverage expert weights are confident in unsampled ground** (found
2026-12-04, releasing 0.10.19). Chapter 16's Jura network on 700 inducing
points (the data plus a 21 × 21 backbone) in four experts, under the default
`"coverage"` weights since 0.10.6: the rock map read near 1.0 for one
formation along the edges no sample reaches (Kimmeridgian on the right,
Argovian in the top-left corner), with low entropy there and a seam where
the experts meet near y = 2.9. The same network under `"variance"` fades
those edges to 0.2-0.3 and draws the seam faintly; one expert on the 259
data locations returns every probability to its prior share (entropy 1.0
around the hull). Held out, coverage weights scored the rocks as well as
one expert (balanced accuracy 0.79 / 0.79 against 0.77 / 0.77 for
Kimmeridgian / Sequanian) and the metals worse: goodness 0.50 / 0.48 / 0.59
for Cd / Co / Cr against 0.60 / 0.64 / 0.63 with one expert and 0.61 / 0.62
/ 0.74 under variance, rmse equal. No held-out site sits in that ground, so
the scores cannot see the main fault. The chapter now uses one expert on the
data. To find out: whether the fixed reference coverage
(`network._fixed_weights`) hands a far location to one expert whose
latent mean has not returned to zero there -- the categorical's `bias`
being one candidate -- and whether `docs/expert-weights.md`'s wins on Tom
East and the folded vein hold where a map extends past the data.

**L–XL — Experts as blocks of one GP, conditioned in sequence** (requested
2026-10-26; theory only, nothing measured). The user's proposal: with the
Fourier-feature prior draw and pathwise conditioning, condition the
experts one at a time in a random order -- the first conditions the prior
draws, its conditioned realizations are the prior for the next -- as
sequential Gaussian simulation does, a whole expert at a time; no blend,
and experts that are not neighbours treated as independent, a Vecchia
approximation in blocks. The assessment:
- **The sequence is sound, but not over today's experts.** An expert's
  posterior is a GP conditioned on m pseudo-observations at its inducing
  points with noise D (`k (K + D)^-1`, the sites), so the sequence is the
  chain rule `p(f_1..f_J | sites) = prod_j p(f_j | f_<j, sites)`, and done
  in full it draws from the GP conditioned on every expert's sites
  jointly. The sites as trained explain the data through the *blend*, each
  expert seeing its data alone; conditioning on all of them counts the
  data twice where experts overlap and partly along every edge. The 0.9.4
  coupling measurement says so: sequential conditioning on an earlier
  expert's values kept 0.72 of the variance and pulled 74% of the means
  off (the expert-coupling list under "Propagate individual realizations"
  below). So it is a model change -- the experts become blocks of one GP,
  trained as such -- not a new way to draw the realizations of the
  present one.
- **Two corrections to the sequence as proposed.** (1) A block
  conditioned on the earlier draws and on its *own* sites only moves
  information forward: an earlier block never sees a later one's data a
  metre past its edge, and every edge is informed from whichever side the
  order put first -- a seam. Sequential simulation avoids it by
  conditioning each node on all the data in its neighbourhood, whatever
  the path; in blocks, `f_j` given the earlier neighbours' drawn values
  *and* every neighbour's sites. (2) The non-neighbours are conditionally
  independent given the blocks between them (the screening effect), not
  independent; where the range spans several expert widths the
  neighbourhood does not screen and the long lags come out too smooth, as
  sequential simulation does with too small a search -- a coarse-to-fine
  order, or the long structure in a single-expert node of its own.
- **An exact version, independent of the order.** The pathwise draw from
  the joint posterior is `f_0 + K_xZ (K_ZZ + D)^-1 (y_sites - f_0(Z) -
  eps)`, `Z` every expert's inducing points. Solving that system an expert
  block at a time -- each block's Cholesky already cached, the kernel to
  its neighbours computed on the fly -- is block Gauss-Seidel, and one
  sweep in a random order is exactly the proposed sequence with the prior
  kernel. More sweeps, or conjugate gradients with the experts as a block
  preconditioner, converge to the exact joint draw; what is stored is one
  weight vector per expert and realization (`[m, S]`), and any location
  is `phi(x) w + sum_near k(x, Z_j) v_j` -- batch-invariant, the features'
  residual included. One sweep then serves as the cheap approximation,
  several as the exact answer.
- **Memory is not the argument.** Item 45's realization memory is how the
  blend is written (`_shared_prior_simulate` builds `[rows, features]`
  per expert, 32 branches at once), not blending: the weight form above
  with the experts' terms accumulated one at a time -- already "kept in
  reserve" under the batched experts -- would save most of it with no
  change of model; the rescale's per-row norm over the features is what
  forces the large arrays and would have to be had another way.
- **What the model change would buy.** No blend: the 0.93 variance ratio
  the experts' disagreeing means leave goes, and with it the rescale. The
  bound splits by expert under a local (Vecchia) data term, each row
  depending on its block and the neighbours only, so Proposition 1 holds
  and `train_by_expert`'s expert sampling is unbiased, which the blend
  prevents today. And conjugacy returns: the conjugate trainer (section
  2) is single-expert because the blend is not conjugate, and block site
  updates become possible.
- **What it costs.** A new model: an option or a new submodule, every
  expert retrained, old saves keeping the blend -- **if the gains are
  significant, worth a breaking change or a submodule of its own** (the
  user, 2026-10-26). The inducing sets a partition rather than overlapping
  (`grid_experts`, `experts(overlap=)`). Training needs every data point's
  variance under the joint posterior, which must be local (the
  neighbourhood's sites) or it is the whole M-point problem. In 3-D,
  conditioning on whole neighbouring experts is about `(27 m)^3` a block,
  worse than the blend, unless the conditioning sets are cut to the
  nearest points. The moment path the deep networks train on needs the
  same local treatment, and the order (random, or maxmin) is a new source
  of approximation error in the one-sweep version.
- **Prior art** (cited from memory, to be checked): Vecchia (1988);
  Guinness (2018, Technometrics), grouping and orderings for Vecchia, a
  random or maxmin order beating a coordinate one; Katzfuss & Guinness
  (2021, Statistical Science), the general Vecchia framework; Dimitrakopoulos
  & Luo (2004, Mathematical Geology), generalized sequential Gaussian
  simulation of groups of nodes; Wu, Pleiss & Cunningham (2022), the
  variational nearest-neighbour GP, the same idea inside a sparse
  variational GP; Wilson et al. (2020, 2021), pathwise conditioning; Lin
  et al. (NeurIPS 2023), pathwise posterior samples by iterative solvers.
- **Gates, if pursued**, on Walker in 2-D first: the blend; one block
  sweep in a random order; k sweeps and CG; the exact joint GP on the
  same sites -- every arm but the blend retrained under the joint model.
  The realizations' variance against the reported one, seams at the block
  edges, the long-lag variogram against the exhaustive field, held-out
  rmse/CRPS/goodness, memory and time per realization. It goes on only if
  it beats the blend on scores or memory at equal time.

**What the gridded-GP research gives geoML as it stands** (assessed
2026-10-14 from the research project `OneDrive\Claude\Research\Kronecker
GP\`, report `report/main.pdf`, which compared against `master` at 0.9.0).
The project built a node whose inducing values sit on a regular grid --
Kronecker prior written as a positive mixture of Gaussians, cubic
interpolation to the data, one Gaussian site per datum, CG and Lanczos in
place of dense algebra -- and measured it against an exact GP and SGPR,
not against geoML's experts. What carries over:
- **S — Correct the kernel-mixture error figures** (**done 2026-10-16**,
  0.9.3: recomputed over 2.6 million distances, 5.32e-4, 1.03e-5 and
  9.15e-6, the comment, the design record and `CLAUDE.md` corrected and
  the 0.9.0 figures noted in the 0.9.3 changelog). The comment above
  `_KERNEL_MIXTURES` (`latent/network.py`), `docs/expected-kernel.md` and
  the 0.9.0 changelog give the largest error over [0, 6] ranges as 5.1e-4,
  9.8e-6 and 9.1e-6 (exponential, Matern32, Matern52); those are maxima
  over `kernel_mixtures.py`'s own distances. Over 2.4 million distances the
  supremum is 5.32e-4, 1.03e-5 and 9.15e-6 (the project's
  `verification/matern_mixture.py`, which also confirms the tables are the
  ones in the code, to the bit). The bound is per entry: as a matrix the
  mixture differs from the closed form by about a nugget in 2-D and one to
  two orders more in 3-D (its E1), which matters only if the mixtures are
  ever used where the inputs are certain; today they serve the expected
  kernel at uncertain inputs alone.
- **The realizations' missing residual has a second consumer.** A
  `BasicGP` draw is `mu + cov_cross·chol_r·normals` and carries only the
  variance the inducing points explain -- known, and the subject of the
  "Pathwise conditioning" research. Anything that reads realizations
  through a GP node (the item below, a gridded child) inherits the
  under-dispersion, so that fix comes before either.
- **Not a replacement for the experts.** The gridded node is the exact GP
  of its own interpolated model (posterior to 7e-12 standard deviations)
  and on Walker Lake matches the exact GP (rmse 5.137 against 5.136),
  1.5-6% ahead of SGPR at equal time -- but it has **no time advantage over
  an exact dense GP below about 1.4e4 data in 2-D and none was reached in
  3-D** (1.9-28x slower at 1e4), at N = 17 600 the exact GP was 9x faster,
  and its advantage is memory alone (from about 3e4 data on this machine).
  A 1% covariance error needs 15 grid nodes per range for the Matern 3/2,
  2-6x more for predictions within 1% of the exact GP's, and the
  exponential kernel cannot be gridded at any practical spacing -- in 3-D
  that is the cost. It stays a candidate for one case: a dense 2-D (or
  thin) field held in memory, the "gridded tree for geophysics" above.
- **Consistent with decisions already taken, nothing to change:** a
  coregionalized model did not help held-out Jura (equal on one triple,
  worse on the other, with 132-154 nats more training evidence; the
  isotopic case, where cokriging is known to gain little), as
  `LinearCombination(per_component=True)` measured neutral; site updates
  (CVI) work there because a single grid has no expert blend, the reason
  the natural-gradient step for the experts was rejected (below); and a
  hidden node trained well only from an informative start (its E11), as
  chapter 17's deep model needed reseeding -- an observation, not a
  measurement on geoML.

**What the nearest-data research gives geoML as it stands** (filed
2026-12-16). A research project replaced the experts by conditioning each
row on its nearest data; that model and its design record
(`docs/subset-conditioning.md`) are on the branch
`feat/subset-conditioning`, not merged. These are the findings that concern
`VGPNetwork` and `BasicGP` as they are. Measured on 0.11.1 and 0.12.0, the
code paths named re-read on 0.12.1; every figure numeric, on synthetic
layouts or Walker, most from one layout or one run. The first is built
(0.12.2); none of the others.

- **Done — 0.12.2: Better random features for the realizations, and no
  whitening under them.** *Built as proposed* (`_lattice_frequencies`,
  `_feature_values`, the direct update in `_shared_prior_simulate`, a
  `GPWalk` reading its field's realization from the features), and gated
  by `docs/benchmarks/shared_prior_increments.py`, 3 seeds of 4000
  realizations, against 0.12.1 on the same runs:
  - *One expert*: the Matern kernels, the exponential and the rational
    quadratic at the Monte Carlo floor (1.9-3.6%) in 2-D at m = 64, 256,
    1024 and in 3-D at 512, 4096, where 0.12.1 erred by 9-50%. **The
    Gaussian kernel does not reach 5%**: 5-13% in 2-D and 9-19% in 3-D at
    a half range (3% at a quarter), against 23-74%; the research's gate
    never held a Gaussian kernel, whose posterior covariance near the
    inducing points is the smallest of all. Open.
  - *Experts*: inside an expert at the floor (2-4%; the Gaussian 4-9%),
    against 10-51%. **Across a seam not**: 4-26% for the Matern 5/2 and
    the exponential with 4 experts, 6-35% with 9, up to 171% for the
    Gaussian -- but the marginals there are off by the same 5-65% before
    and after, the rescale aiming at the blend's reported variance, so
    that is the next item's, not the features'.
  - *Marginals* unchanged (2-3%, the floor). *Cost*: a warm call is as
    fast or faster (m = 1024, 0.30 s against 0.37; 9 experts, 0.08 against
    0.18), but **the graph is about twice as long to build**: the first
    call 6.0 s against 3.3 (one expert, m = 64) and 9.0 against 4.9 (nine
    experts), mostly the update traced once per expert in a Python loop,
    0.1-0.3 s of it the lattice; peak memory 7.3 GB against 4.5 with nine
    experts, the same elsewhere. A prediction pays it once; a script that
    changes `options.seed` between calls pays it every time.

  The record of the proposal, as filed: the score is the relative error of the variance of
  increments between neighbouring locations, against the model's own
  posterior covariance: the rescale makes each marginal right and hides the
  rest. As shipped, for the Matern kernels, it is 10-15% with inducing
  points half a range apart and **38-50% at a quarter of a range or
  closer** (19-25% for the exponential), in 2-D and 3-D; a `BasicGP` run
  over 3 seeds of 4000 realizations agreed (26-47% in 2-D, Matern). Two
  causes, and either fix alone leaves the other:
  - *The frequencies.* Near the inducing points the prior draw is cancelled
    but for its highest frequencies, which 1024 plain draws sample badly.
    Conditioning on data with no whitening, Matern: 26-32% today; 8-9%
    with frequencies drawn from a heavier tail and importance weights, in
    cosine-sine pairs; 4-6% with the weights and a lattice but still one
    cosine and a random phase a frequency, as `_features` writes them;
    **0.5-1.4% with all three**. The proposal needs only the mixture
    table: component `q` drawn with probability proportional to `w_q^(1/4)`,
    the modulus stratified through the mixture's chi-square CDF, the
    directions on a golden-angle lattice (a joint low-discrepancy set in
    3-D) with one random rotation, the weight the ratio of the two
    densities. Pairs take half the frequencies for the same feature count.
  - *The whitening.* `_shared_prior_simulate` takes the prior draw at the
    inducing points as `L G^-1 Phi(Z) w`, which is not the `Phi(Z) w` its
    residual is built on; the mismatch is the features' noise against the
    smallest eigenvalues of K. Under it the new features still err by 4-9%
    in 2-D and 15-36% in 3-D with dense points. The direct update, `phi(x) w
    - k (K + D)^-1 [Phi(Z) w + D^(1/2) e]` with `e` standard normal, uses
    the Cholesky of `K + D` the node already holds and gives 0.2-2.2% in
    every case with the new features (5-35% with today's). It holds with 4
    to 9 experts on one prior draw (0.4-2.3% added by the features, against
    11-39%), so the whitening is not what keeps experts in agreement.
    Keeping the whitening and taking four times the features is the other
    way: 0.4-0.6% at 256 points in 2-D, not tried in 3-D.
  - *Beside the item "A reader's whitened prior is not standard"*: that one
    is the jitter, and its exact fix makes `G^-1 Phi(Z) w` standard; it
    does not remove this mismatch, which is there with `W = I`. The direct
    update would leave that fix to `_shared_normals` and the pathwise draw,
    which were not tested here.
  - *Costs and limits.* The lattice is worse than plain draws beyond about
    8 ranges (1.0-1.5 times, at 3-5% of the sill). Certain inputs only; `D`
    a stand-in, not trained. Spherical and cubic kernels still have no
    features. Every realization changes.
  - *Gate*: `geoml_shared_prior_increments.py` of the project, made a
    benchmark here: under 5% at a quarter of a range, in 2-D and 3-D, one
    expert and several, marginal variances unchanged, and time and memory a
    realization no worse.

- **M — The variance reported where experts blend is too large.** Under the
  `"moments"` blend the node reports `sum w v`, the blend's variance if the
  experts' errors were perfectly correlated, and the realizations are
  rescaled to it. Against one expert holding every inducing point it is
  1.04 to 1.94 times too large on average where two experts carry weight
  (2-D and 3-D, coverage weights), and geoML's own code peaks at 2.25 and
  2.71 across a seam for the Matern 5/2 (1.33 and 1.58, exponential); it is
  right far from other experts. Realizations after the rescale are 3-91% off
  in increment variance in that zone, 0.4-35% before it. What the blended
  predictor's error is has a closed form: with `b = sum_p w_p k_p (K_p +
  D_p)^-1` placed on the union of the inducing points, `k(x, x) - 2 b k^T +
  b (K + D) b^T`, which is also the variance of the direct update above when
  a point's noise is shared by the experts holding it, so moments and
  realizations would agree with no rescale. Open: it needs the covariance
  between two experts' points, hence a cost growing with the experts that
  carry weight at a row (two at a seam); it was derived for `D` equal at
  shared points, and each expert trains its own; the moments feed the bound,
  so it changes what every multi-expert model trains to -- an option, off by
  default, first at prediction only. The balanced blend (`sum w² v`) is not
  this fix: it answers a different model. Gate: coverage and CRPS in the
  overlap zone on Walker and one 3-D case, beside the total.

- **S — `prediction` by quadrature where the latent is Gaussian.** The
  prediction is the mean over the `n_sim` draws (`_ContinuousLikelihood
  `_ContinuousLikelihood.predict`; the noise and the nodes' own residuals are
  integrated, the part the inducing points explain is drawn). With one
  expert on every datum, whose latent law is the exact GP's to 0.001
  standard deviations, 2 draws scored rmse 112.8 on Walker against 109.7 by
  64 Gauss-Hermite nodes over the latent mean and variance; blends of
  experts lost 2-7%. The excess goes as `1 / n_sim` in mean square, so at the
  default of 20 draws it should be under 1% (worked out, not measured): the
  gain is at small `n_sim`, and a prediction that does not move with it.
  Scope: a certain input and an elementwise warping. A deep leaf's latent is
  not Gaussian and a mixing warping needs a cubature, so both keep the
  draws. To settle first: the stored realizations, and the measurement
  samples, would no longer average to `prediction` exactly.

- **S — Spend the inducing points on spacing, not on experts.** On Walker
  (5 000 samples, exponential kernel fixed at the exact GP's, range 70), the
  latent error against the exact GP followed the lattice step: 0.55
  standard deviations at step 10 and 0.21 at step 5, rmse 8.9% and 3.5%
  worse. At one step the number of experts changed nothing: 1 or 16 at step
  10 (0.56, 0.55), 9 or 20 at step 5 (0.21, 0.21). It agrees with "fewer,
  larger experts" (the conjugate trainer, section 2). One problem, one run
  an arm and two steps only. To do: the same sweep at more steps, with
  points on the data (`from_cover_tree`) and in 3-D at 2-3 kernels; if it
  holds, state the step in ranges in the manual and in the helpers'
  docstrings, and let `grid_experts` users see the step they got against
  the range they trained.

- **S — Closed-form expectations for `Laplace` and `EpsilonInsensitive`.**
  `log_lik` integrates them by 64 Gauss-Hermite nodes over a kink. At a
  Laplace scale of 0.5 the value is off by 1.7e-3 nats a datum (rms, up to
  5e-3) and the derivative in the mean by up to 0.31. Both are exact in
  closed form: with `s` the latent standard deviation, `t = (m - y - eps) /
  s` and `u = (y - eps - m) / s`, the expected loss is `rate s [pdf(t) + t
  cdf(t) + pdf(u) + u cdf(u)]`, `eps` zero for the Laplace (checked to 1e-9
  against adaptive quadrature). In the site model of the branch it took a
  fit from no convergence in 200 iterations to 21; `VGPNetwork` descends the
  quadrature's own gradient, so it has no such conflict and **the gain there
  is unmeasured** -- accuracy of the bound, and 64 fewer values a datum. The
  quadrature stays for a latent that is not Gaussian, a mixing warping, a
  nugget, and for `Huber`, whose value was not derived. Gate: the trained
  scale, held-out CRPS and step time on Jura's Laplace model.

**M — Low priority: Fourier features as an inducing family, beyond 1-D
through turning bands** (from the Lab review, 2026-12-09). Variational
Fourier features (Hensman, Durrande and Solin, 2017) use the Fourier
coefficients on a box as the inducing variables. `Kuu` is diagonal plus
low rank for the Matérn 1/2 and 3/2, so no Cholesky is needed. In d
dimensions the tensor-product basis grows as `(2F+1)^d`. The dark module
`latent/fourier.py` already avoids that growth the turning-bands way:
`VFFMatern0/1/2` project the input onto `uniform_directions` and put 1-D
features on each projection. It is unadvertised, untested and imported by
nothing. The settled result "the variational family is not why intervals
tighten" concerns `q`, not the inducing basis, so this is untested rather
than rejected. Lab prototypes: `Scrap\vgp_gridded_layer_mk12 fourier
features.py` and `Covariance\variational fourier features.py`. First step:
bring one `VFFMatern` node up to the current node protocol and measure it on
Walker against `BasicGP` at equal cost. The edges of the box and the
directions' coverage in 3-D are the known risks.

**M — Low priority: amortized variational sites** (from the Lab review,
2026-12-09). `alpha_white` and `delta` as a small network's function of the
inducing coordinates, instead of free values per point
(`Lab\geoML\Scrap\vgp_nnet.py`, `NetGP`; unmeasured). The parameters per
expert would then no longer grow with its inducing points, which bears on
the finding that many small experts cost more than a few large ones. It
pulls against the conjugate trainer (section 2, item L), which removes `q`
altogether. Consider it only if expert scaling reopens.

### Realizations and the walk

**M — The walk's memory beyond 0.9.2** (measured 2026-10-16 on a GeoScape
network: a size-3 field, a five-step walk, three readers, 32 experts of
~200 inducing points, 17 active on a batch, a 16 GB card). 0.9.2 took one
training epoch from ~26 GB (out of memory) to 3.7 GB, in 153 s an epoch:
each walk step recomputed in the backward pass (10.1 GB), the expected
kernel's sum over components given a gradient of its own (8.2 GB), and a
parent several nodes share refreshed and propagated once a pass (3.7 GB,
half the time) -- the walk sat under four paths and a step walked seven
times. What is left at the 3.65 GB peak, read off the allocator's trace
(`tf.profiler` events replayed, the walk's pieces in name scopes): 0.80 GB
held before the step; ~1.0 GB in the per-expert Choleskys and solves of
the refresh, forward and gradient (`[17, 3, 227, 227]` for the size-3
GPs, `[17, 1, 227, 227]` for the size-1 one) -- the model's own size,
where the peak sits; 0.6 GB in the walk's stored checkpoints, one `h`
(`[17, n, 3, 3, 227]`) per step for each of the two walks; ~0.2 GB in the
readers' expected kernel; the rest small or of unknown shape (~1 GB).
Tried and dropped: recomputing the walked covariance (no gain); the slope
given the expected kernel's own gradient (1 GB worse -- one Gaussian
component, four accumulators); recomputing the readers' kernel with
`tf.recompute_grad` instead (0.24 GB, the executor rebuilt every component
at once); handing the field's matrices from step to step so their
gradient comes back as one sum (no gain); TensorFlow's arithmetic
optimizer switched off (no gain). Ideas that would change the method
rather than squeeze it:
- **Fewer, smaller experts.** The expert matrices and `h` grow with the
  square of the points per expert, and the matrices are now the largest
  item: the same inducing points in more experts should cost less per
  batch. Measure memory and score together.
- **A local `h`.** A walker's sensitivity to the field's normals reaches
  all `m` inducing points of its expert, but the field it meets is the
  kernel's reach around its path: keeping only the nearest few dozen
  points per walker would cut `h`, its checkpoints and its products by
  `m / k`. Needs a measure of what the truncated covariance loses against
  the walk-along-draws test.
- **Fewer checkpoints.** Storing every second step's `h` and recomputing
  from it halves the 0.6 GB for one more step's work in the backward
  pass; worth it only if the walk grows longer.

**M — The shared prior draw's fixed part, once per call** (filed
2026-10-27). A prediction batch at a certain input rebuilds, in every GP
node, what `_shared_prior_simulate` computes at the inducing points alone:
the features there, whitened (`_whitened_prior`, `[slots, m, J + 1]`), and
`chol_r` times them (`[slots, size, m, J + 1]`) -- since 0.12.2 the
features solved against `K` and `K + D` and the pseudo-observations' noise
(`_update_parts`, `[slots, size, m, J + 1]` and `[slots, size, m, m]`), the
same kind of fixed part, not re-measured. None of it depends on the
batch's rows -- only on the node's seed, its state and the experts in the
slots. Profiled on the GeoScape Run behind item 45 (four GP nodes, 19
slots, J = 1024, an RTX 4060 Ti): a batch costs about 0.76 s whatever its
rows plus 2 ms a row, 99% inside the graph, of it about 0.32 s of float64
matrix products a 56-row batch spends at the inducing points and the rest
launching some 3200 kernels. XLA halves the fixed part to 0.38 s, and the
batches 0.9.11 grows past the estimate spread it: at the steady sizes it is
about 5% of a batch under XLA (613 blocks, 7.2 s) and 26% on the plain
graph (132 blocks, 2.9 s) -- the plain graph being what a model saved
before 0.9.11 predicts with, and a GPU network reading an uncertain input.
- **What it takes.** The values depend on the node's seed -- the basis and
  the feature weights are drawn from it, and an operation above shifts its
  parents' seeds (`_SHIFTS_PARENT_SEEDS`, replayed by `_seed_offset`) -- and
  on the experts in the slots, which change per group of a prediction by
  expert. So a cache keyed by seed, held in Variables the traced graph
  reads, rebuilt at each call's refresh (`refresh_cached`) for every seed
  the call will draw at. A cache left stale gives other realizations and
  no error, which is the risk to gate on: realizations with the cache equal
  to those without, bit for bit, by expert and with every expert, through
  `Add`/`LinearCombination`, a `GPWalk` riding the field's normals
  (`_shared_normals`), `predict_node` and `measurement_batches` (which runs
  eagerly).
- **The other way round**, deeper: contract the prior with the realizations'
  normals first (`[slots, m, S]`, S the realizations, against `J + 1`
  features) so that a row costs `S` columns rather than `J + 1`. What stops
  it is the blend's rescale, which needs each row's norm over the features
  -- the same obstacle the experts-as-blocks item names -- and would have to
  come from the features' Gram matrices across experts.
- Go only if a plain-graph workload matters enough (old saves, GPU
  networks with the quadrature); under XLA there is little left to win.

**M — What a walk still costs** (*the first part is done in 0.10.4, the
other two are open*; measured 2026-11-05, after 0.10.3 cut the
folded section's training step from 555 to 349 ms on the GPU and from 808 to
609 on the CPU; `docs/benchmarks/walk_cost.py`, `walk_ops.py`). Three parts
remain, largest first:
- *The reader's pathwise draws* -- **done in 0.10.4** (profiled 2026-11-06,
  `docs/benchmarks/realization_cost.py`): the triangle solved once per call
  and the two products joined, the features' products in single precision
  under `quadrature_precision="float32"` (the GPU's default), the chunks
  compiled with XLA on a GPU outside a tape; the folded section's grid
  prediction 12.3 -> 5.9 s on the GPU, 22.6 -> 21.7 s on the CPU in float64
  and 17.8 in float32. What is left of a GPU prediction is the moments,
  4.6 s at one realization. Contracting the feature weights first would
  still halve the products, the norms that rescale each draw reading the
  features whole; not tried.
- *The moments, compiled with XLA on a GPU* -- **built and dropped
  2026-11-06**. Profiled on the folded section after 0.10.4 (15 batches of
  2158 rows): the walk's ten steps 70% of a batch, about 18 ms each, the
  reader's expert moments 27%; XLA on each step alone bought 14% of the
  walk, and the prediction's whole graph is refused by XLA on a GPU
  ("Invalid TensorList shape" where the realizations come in several
  chunks). Compiling `GPWalk._joint_walk` and a GP node's
  `_expert_moments` over an uncertain input whole -- a fresh
  `tf.function(jit_compile=True)` per call inside the outer trace, so it
  captures no other graph's tensors -- took the folded section's grid from
  5.9 to 4.5 s (4.6 to 3.1 at one realization), the realizations moving by
  1.6e-7, the GPU's peak 0.42 GB against 0.63. On the 2026-10-22 GeoScape
  walk network (many experts, three readers) the first `predict` of a
  process took **897 s against 655** plain, the second 109 against 206,
  and the process was killed at a 28 GB cap where the plain path peaks at
  15.9 GB: every expert and every outer trace is an XLA compilation of its
  own, kept alive. GeoScape predicts once per process, so the first call
  is the one that counts. Worth retrying only with one compilation per
  node and shape kept across calls, which needs the moments' inputs
  (the node's refreshed state included) passed as arguments rather than
  captured. Patch kept outside the repository.
- *The refresh grows as the cube of the inducing points*: they walk
  themselves every step, m walkers against m points, and at 775 a step is
  2.0 s against 0.35 at 357. Experts divide it.
- *XLA for the expected kernel during training on the CPU*: 9.2 ms to 6.7
  with its gradient, isolated, at the folded section's shapes; never tried
  in a training step, where XLA as a whole was slower and went NaN before,
  and on the GPU it bought nothing in the step.
- *A block prediction under a walk* (added 2026-12-17). Since 0.12.2 a
  support's points are drawn as plain points are
  (`_GPNode._support_point_draws`), which made neighbouring blocks
  correlated again (D12 reversed in `docs/support.md`) and costs 2.7x
  under a walk: 10 000 blocks of 2x2 sub-blocks at 25 realizations, warm,
  5.1 -> 14.0 s (a GP on the coordinates 0.9 -> 1.1 s). Not yet timed on
  Assen 0.17's Run 8 (43 024 blocks). The design rule forbids getting it
  back by drawing any part per block. **Profiled 2026-12-17**
  (`docs/benchmarks/walk_block_cost.py`, the gate test's walk network,
  10 000 blocks of 2x2 at 25 realizations, warm): blocks 7.72 s on the CPU
  and 0.50 s on the GPU, **the same as the 40 000 sub-blocks predicted as
  plain points** (7.88 s, 0.48 s); the 0.12.1 path 0.06 s and 0.24 s, cheap
  because it never drew a block through the walk at all. Run eagerly on
  the CPU, the reader's `_pathwise_simulate` at the sub-blocks is 92% of a
  call (2.62 of 2.84 s at 1 600 blocks): the features at every sub-block's
  realized input, `n m S (J + 1)` cosines. The two candidates filed here
  are not worth building: the moments computed twice (`_stamp_points`
  inside `_support_point_draws`) are 1.4% of the call, and the shared
  prior's fixed part (*once per call*, above) 0.4% with its whitening. So
  the 2.7x is the price of drawing a support's points as points, not waste;
  what would lower it changes the arithmetic (XLA for the realization
  chunks on the CPU, `quadrature_precision="float32"`) or the model. On the
  GPU the first call, which GeoScape pays, rises from 16.5 to 24.2 s,
  nearly all of it tracing. *A reader's whitened prior is not
  standard* (below) puts the covariance between locations off where the
  features cannot resolve the kernel, and block realizations now inherit
  it as points do -- the gate
  (`test_neighbouring_blocks_are_correlated_as_the_field_is`) did not see
  it, its five inducing points being sparse enough for the first row of
  that item's table.

**M — A reader's whitened prior is not standard** (found 2026-11-06,
measured 2026-12-14). `BasicGP._whitened_prior` promises that `G^-1 Phi(Z)
w` is standard, `G` the Cholesky of the features' Gram `Phi Phi^T + 1e-9
I`; where the random features cannot resolve the kernel's small
eigenvalues the Gram falls under the jitter and the draw at the inducing
points has covariance `L W L^T`, `W = G^-1 Phi Phi^T G^-T`, where `K` is
promised. Measured exactly (no sampling) with the node's own features,
Matern32 at range 1, points none closer than a gap:

| points | gap | Gram eigenvalues < 1e-9 | `|LWL^T - K| / |K|` | worst variance | worst covariance |
|---|---|---|---|---|---|
| 357 | 0.30 | 0 | 0.000 | 0.000 | 0.000 |
| 357 | 0.15 | 10 | 0.012 | 0.18 | 0.033 |
| 600 | 0.15 | 114 | 0.043 | 0.30 | 0.147 |

The rescale to the moments' variance restores each marginal; the
covariance between locations stays off by those amounts, the folded
section's 357 points at 0.15 ranges sitting on the second row. **The fix
is exact and known**: `G G^T = Phi Phi^T + 1e-9 I`, so `W = I - 1e-9 G^-1
G^-T`, and drawing `G^-1 (Phi w + sqrt(1e-9) e)` with `m` normals `e` of
the draw's own makes it standard to the bit (the residual's features take
`m` zero columns beside them). It reaches `_shared_normals`, the coefficients
in `_shared_prior_simulate`, `prior_parts` in the pathwise draw, the slots'
padded masks (a padded point's `e` row zero) and every draw's shape, and
changes every realization a reader draws -- hence M. The table is
`docs/benchmarks/whitened_prior.py`, the gate for the fix. *Since 0.12.2
(Better random features, done) the shared prior draw at a certain input and
a walk's field no longer whiten*: `_shared_normals` is gone and this item
is left to `prior_parts` in `_pathwise_simulate`, the draw of a GP reading
an uncertain input, and there only where its inducing points are uncertain
too (a GP reading a GP): where they are certain (a `GaussianInput`'s) the
pathwise draw takes the direct update as well, so that a zero variance
draws what a certain input draws. At uncertain inducing points the direct
update was not applied, its pseudo-observations there (damped features, a
stand-in `D`) never having been measured; it is the other candidate fix
for this path.

### Deep networks and uncertain inputs

**M — Covariance between a node's outputs** (from the expected kernel,
2026-10-08). Mixing operations drop it, as they drop it for the variances
today; the closed form takes a full S×S block per pair of locations
(`det(I + 6Σ/r²)^(-1/2) exp(-3 mᵀ(r²I + 6Σ)⁻¹ m)`) at `[n, m, S, S]` and a
determinant a pair. Worth it only if a tree mixing columns under a GP
measures worse than the same tree unmixed.

**M — `UncertainInputGP`, `RadialTrend` and `GradientConstrainedInput`
under the expected kernel** (from the expected kernel, 2026-10-08). Refused
under `"joint"`: a GP node on a `GradientConstrainedInput`, a random root
whose covariance between locations is not carried (its refresh also hands
on predictions at the directional rows, which no child can read);
`UncertainInputGP`'s Sobol mixture of marginals is what the
expected kernel replaces, and it is deprecated since 2026-10-09 (removed
with the simplification item in section 5); `RadialTrend` is a nonlinear function of its parent's
mean whose variance is dropped.

**M — The conditioned quadrature takes a `Linear`'s columns as independent**
(found 2026-10-31 by the research project, measured 2026-12-14).
`_conditioned_sums`, `_at_input_nodes` and the expected kernel read a
location's input as independent columns, one variance each: the moment
protocol carries `var [n, d]` and no covariance between a location's
columns. A `Linear` over an uncertain GP output makes its columns
correlated -- perfectly so when it is wider than what it reads. Measured
in closed form for the Gaussian kernel at unit range (the full covariance
`v a a^T` against its diagonal, weights from the `Linear`'s prior, 200
draws, inducing points around the mean; `docs/benchmarks/wide_linear_kernel.py`):

| width | latent variance | largest error | mean error |
|---|---|---|---|
| 1 | any | 0 | 0 |
| 2 | 0.01 / 0.1 / 0.5 | 0.015 / 0.076 / 0.128 | 0.001 / 0.007 / 0.020 |
| 4 | 0.01 / 0.1 / 0.5 | 0.021 / 0.123 / 0.197 | 0.001 / 0.011 / 0.027 |
| 8 | 0.01 / 0.1 / 0.5 | 0.033 / 0.132 / 0.185 | 0.001 / 0.005 / 0.011 |

on a kernel of one, the variance in range² of the reader. The fix is the
columns' covariance: every linear operation carrying a `d x d` block per
location beside the variance (as `_Joint.within` carries a support's), the
quadrature drawing its nodes through its Cholesky, the expected kernel
taking it whole -- hence M. A warning was not added: it would fire on any
GP reading a mixing `Linear`, the manual's deep inputs among them.

**M–L — Propagate individual realizations through the tree** (requested
2026-09-08). What happens today: moments at every node. `_GPNode.propagate`
takes the parent's mean and variance and evaluates the expected kernel over
that variance (`covariance_matrix(x, ip, x_var, ip_var)`), so a parent's
uncertainty is integrated analytically, and the node's `simulate` draws
fresh normals about the mean at the parent's *mean* — a parent's
realizations never enter a GP node. The pathwise ride the 0.6.9 protocol
built is over the *operation* nodes only (`Linear`, `LinearCombination`,
`Stack`, ...); `GPWalk` steps by the walker's mean. Across leaves, the
realizations are paired only through a shared parent's own draw (stateless,
so realization *k* of a shared parent is the same in every leaf) and
otherwise unrelated: no leaf reads another's realization. Two wants, worth
separating. **(1) Within a tree, through a GP node**: the child evaluated
at each parent realization `x^(k)` with the plain kernel (`x_var=None`),
one draw each — the doubly stochastic route (Salimbeni & Deisenroth 2017)
beside the moment-matching one the bound is trained with (Damianou &
Lawrence 2013; the expected kernel of Titsias & Lawrence 2010). Cost:
`n_sim` kernel evaluations of `[n, m]` where there is one, looped over
realizations so memory stays at one; the whitened `chol_r @ rnd` is shared.
Prediction-only first — training keeps the moment bound, so the ensemble's
spread then differs from the variance the bound optimized; measure coverage
and CRPS both ways on a deep model, held-out. Training by sampling is a
different model with a different bound. **(2) Across leaves, the case
asked for**: assays controlled by lithology should respect each
realization's boundary — realization *k* of the grade conditioned on
realization *k* of the rock. Needs (a) an edge from the rock's leaf into
the grade's tree, which the network never has today — the same missing edge
and per-realization gate the "Mixtures of GP nodes" item names as its
second design; (b) a per-realization gate: the rock realization's label
(the likelihood's rule, `ind_skew`'s best category, applied today to the
leaf's sims inside `_CategoricalLikelihood`) selecting, per realization,
which regime's field the grade draws from; (c) the sweep carrying the
rock's realizations to the grade leaf — `_predict_raw` predicts the leaves
one by one on the same stateless seed, so a shared parent already pairs
exactly, and a gate node would pair the same way once the rock's sims are
stamped as sweep state. This is the geostatistical cascade — domains
simulated, then grades within each realization's domains — made joint.
Gate: a synthetic two-regime field with a boundary; the paired ensemble's
tonnage-above-cut-off distribution against the truth, versus today's
unpaired ensemble and the hard-domained workflow. Both (1) and (2)
presupposed the sibling-normals fix, done 2026-09-10 (settled below).

**Want (1) measured 2026-10-16** (prototype and every run in
`docs/benchmarks/doubly_stochastic/`, `run_all.sh` remaking them, results
and figures in `docs/benchmarks/figures/doubly_stochastic/`; the folded
section of `docs/benchmarks/expected_kernel.py`, gate 2's two
deep networks, Gaussian likelihood, 2000 Adam iterations, three seeds,
scored a new hole as there). The leaf reads S draws of its parent instead
of the expected kernel, each point from the parent's marginal, the last
layer's expectation kept closed. **The leaf's inducing inputs are
conditioned on each draw** through the chain's covariance (`Z | h`: mean
moved by `c/v (h - mu)`, variance cut by `c²/v`), so the model is the one
the joint rule trains: averaged over 2e4 draws the conditioned kernel is
the joint expected kernel to Monte Carlo error (0.004, against 0.42 from
the uncoupled one), expert by expert too. Leaving them independent of the
draw -- Salimbeni & Deisenroth as written, whose inducing inputs are free
-- scored about a nat a hole worse on both networks.

- **Why the analytic path did not match the draws: the second moment, left
  out on purpose.** `_takes_second_moment` completes the moments only where
  the inducing points are certain, and a GP reading a GP has uncertain ones
  (0.9.0's second moment in `BasicGP`: deep networks "stay out"). Trained on the moment bound, the moment path reports 10-14% of the
  model's own predictive variance on the GP on a GP and 27-32% beside the
  coordinates; nearly all the rest is the spread of the leaf's mean over
  the hidden layer. A Gaussian with the exact two moments scores within 0.5
  a hole of the full mixture on all 30 trained models: the variance is
  everything, the shape nothing. With a Gaussian likelihood and an affine
  warping the expected log-likelihood depends on the two moments alone, so
  **the analytic bound with the full second moment is the doubly
  stochastic bound at infinite S**.
- **Training on the corrected bound** (new-hole log score, mean of three
  seeds; the flat GP -12.2):

  | Training | GP on a GP | Beside the coordinates | ms a step |
  |---|---|---|---|
  | moment bound (today) | -9.97 | -10.27 | 7.4 / 8.2 |
  | 64 draws a step | -8.72 | -3.73 | 33 / 41 |
  | second moment, 5x5 Hermite grid | -8.87 | -8.29 | 21 / 24 |
  | 200 steps of 64 draws, then the grid | -8.81 | **-3.71** | 33-41, then 21-24 |
  | one draw a step, 10 000 steps | -10.53 | -8.98 | 7.1 / 7.7 |

  Beside the coordinates the 64-draw models recover the fold (field CRPS
  against the truth 0.16, today's 0.37); the GP on a GP recovers it under
  no training. The moment bound had converged: 10 000 steps move no seed
  by more than 0.2.
- **Rechecked 2026-10-30 on 0.9.12: the 64-draw row beside the coordinates
  does not reproduce.** The same seeds (2026, 11, 12) score -8.60, -2.17,
  -8.32 against the table's -3.91, -2.20, -5.07: mean -6.36, not -3.73. The
  package on those seeds scores -1.90, -8.51, -1.97, where 0.9.4's step 3
  recorded -2.04 for seed 11. So this network's scores are bimodal, about
  -2 or about -8, and a seed can change side between versions; what moves
  it is not established. On six seeds the package reaches the good side on
  three (mean -5.22), 64 draws on one of five (-7.32). A mean over three
  seeds here mostly counts those hits, and "the grid starts in a worse
  basin" below describes the 5x5 grid of 2026-10-16, not today's rule.
- **The grid is correct but starts in a worse basin.** A Gauss-Hermite
  grid over the hidden outputs, the inducing inputs conditioned at each
  node, matches 4000 draws to a standard error at 15 nodes a dimension, the
  5x5 grid within 0.5-0.7 of a data term of -13. From scratch it trains to
  -8.3 beside the coordinates (15x15 the same, so not its bias); continued
  on 64 draws it stays there; the 64-draw model continued on the grid
  improves to -1.5, and the grid rates it higher (bound -84 against its own
  -109). So 200 sampled steps, then the grid, reproduce the 64-draw runs
  seed by seed at 0.6 of the time; a one-draw warm-up does not (-9.2,
  -10.7). Why light noise picks the basin and none or heavy noise do not
  is open -- though the noise must be fresh: the same draws kept for the
  whole run land where the grid did (-9.99 at 16 draws, -7.85 at 64; fresh
  training draws are the default since 0.9.3).
- **One draw a step** costs a moment step and is unbiased, but at a
  constant learning rate its bound stops rising early (table). A decaying
  rate is untried. One hidden function shared by every point was measured
  at 16 and 64 draws (2026-10-30, "A GP node reading whole draws of its
  parent" below); at one draw it is untried too.
- **Reading a moment-trained model by draws makes it worse** (settled
  below), so the prediction-only route planned above is dropped.
- **Realizations**: today's leaf realizations cover the true field's 90%
  band at 32-45% of the grid whatever the training; drawn through the
  hidden realization with the variance the inducing points leave added as
  independent noise, 69-87% at 16 draws a step.
- **Cost** (the GP on a GP at 2 400 and 9 600 points, 100 and 300 inducing
  points): each draw a step adds 18-27% of a moment step's time and holds
  7-11 float64 `[n, m, d]` tensors for the gradient (35 MB at 2 400 x 100,
  337 MB at 9 600 x 300) -- 16 draws are 4-5x the time and 1.4-3.4x the
  memory, and 64 at 9 600 x 300 ran out of 15 GB. Prediction alike: a
  256-draw mixture 1 s against the moments' 0.05 s at 2 400 points. A grid
  of Q nodes costs Q draws, and Q is k to the power of the hidden width, so
  past two or three hidden outputs a Sobol set (the 64 nodes `_input_nodes`
  takes) is the rule. Draws chunked under the gradient would hold memory at
  one chunk; not built.
- **Experts**: the coupling carries -- each expert draws its own parent
  expert's chain and conditions its own inducing inputs, blended draw by
  draw by the package's weights; every expert's gate within 1.2e-3. The
  gain did not: on 60 inducing points beside the coordinates, one expert
  scores -6.62 on the moment bound (-2.3 to -9.2) and -5.34 on 64 draws
  (-4.7 to -6.1); three experts of 24-28, -4.23 (-4.1 to -4.3) and -4.95,
  the warm-up then the grid -5.08. With three experts the moment path
  already reports 83% of the exact variance (hidden sd 0.51 at the new
  holes), with one of the same 60 points 13% (0.71). The dense path reads
  every expert at every point: 64 draws 77 ms a step against 15. Slots
  untried.
- **Next: the plan agreed 2026-10-18, being executed.** The goal: a GP
  node reading another node's output -- a deep layer, a `GPWalk` -- reports
  the full variance, and **its realizations carry that same variance**:
  the per-point variance over the ensemble equals `latent_variance` to
  Monte Carlo error, with the spatial structure of draws of the deep
  model. Want (2) is untouched.
  1. **The second moment at uncertain inducing inputs.**
     `_takes_second_moment` stops requiring certain inducing points: the
     moments take a quadrature over each point's input `h ~ N(mean, var)`
     per expert chain, the inducing inputs conditioned on each node `h_q`
     (`Z | h_q`: mean `u + (c/v)(h_q - mean)`, variance `u_var - c²/v`),
     the cross-covariance `k(h_q, Z | h_q)` averaged over `Z`'s remaining
     spread, and the mixture's moments (mean of `m_q`, mean of the node
     variances plus the variance of `m_q`). A 5x5 Gauss-Hermite grid up to
     two hidden dimensions, the 64 symmetric Sobol nodes of `_input_nodes`
     from three. The nodes run in a `while_loop` under a gradient of their
     own that accumulates, as `_mixture_sum` does, so one node's arrays are
     alive at a time -- naively 64x the cross-kernel, ~1 GB a reader on the
     GeoScape walk network. Gates: (1a) mean and variance against 4000
     draws of the deep model on the folded section's two networks, one
     and three experts, Gaussian and Matern kernels, to Monte Carlo error;
     (1b) no chain covariance gives today's second moment exactly and no
     input variance the plain path; (1c) peak memory and epoch time on the
     GeoScape network against 3.7 GB and 153 s.
  2. **Realizations with the same variance.** At an uncertain input,
     realization `s` reads the parent's realization `s` (paired with the
     parent's own, as the walk rides the field's), plus the variance the
     parent's realizations leave out as independent noise per point; the
     inducing inputs conditioned on it; `k(h_s, Z | h_s)(alpha + R eta_s)
     + bias`, plus the reader's own unexplained variance as independent
     noise per point -- **at uncertain inputs only** (the user's choice;
     whether every GP node should add it is decided at step 4, once its
     size on shallow models is measured). The location-uncertainty case
     is folded in: a GP on a `GaussianInput` draws the same way and the
     separate `_input_jitter` goes (the user's choice). Gates: (2a) at
     2000 realizations the per-point variance against `latent_variance`
     within chi-square bounds, the mean against the prediction within its
     standard error, on the folded networks, a two-layer Jura or Walker
     network, chapter 16's walk and the GeoScape network; (2b) the
     realizations' variogram against draws of the deep model on the same
     pairs; (2c) the folded section's true-field 90% band covered by more
     than today's 32-45% (the prototype's 69-87%).
  3. **Training.** Arms: today's moment bound; the second moment from
     scratch; a sampled warm-up then the second moment; one draw a step
     with a decaying rate -- three seeds, on the folded section, a
     two-layer Walker network, chapter 16 and the GeoScape network; held-
     out log score, CRPS, coverage and `spread_check`, time and memory.
     Fresh training draws (0.9.3's default) bear on the warm-up.
  4. **Defaults and saves.** An option on for new models and off for a
     save made before (a class default, as `propagation`); every deep
     model's realizations change -- changelog, chapters 16 and 17 rerun,
     the skill, one full run at the end.
- **Steps 1-2 built 2026-10-19, branch `deep-second-moment`** (worktree
  geoML-second; gates in `docs/benchmarks/deep_second_moment/`, figures in
  `docs/benchmarks/figures/deep_second_moment/`). Step 1 as planned, the 64
  nodes chunked four at a time; the conditional variance clamped node by
  node, because conditioned on a node the inducing points sit closer than
  the expected kernel among them allows and `k (K + D)^-1 kᵀ` passed one
  at half the draws. Step 2 departed from the plan in three places, each
  on a measurement:
  - **Every GP node carries its residual, by random features** (the user's
    1(b)), not independent noise: Wilson et al.'s `f(x) - k K^-1 f(Z)`,
    whose correlation is the kernel's. Independent noise was the
    0.9.3-shaped nugget; the nugget in the realizations turned out to be
    mostly the model's own short-scale roughness, and more inducing points
    made it worse (lag-1 semivariance over the sill 0.23 -> 0.66 -> 0.93
    without noise), so correlated noise was not pursued. The prediction
    integrates the residual analytically from the realizations without it
    (`smooth_draws`, the user's 2(b)); the stored realizations keep it.
  - **Training on samples draws each location's marginal**
    (`marginal_draws`, the user's choice): the full variance, where the
    realizations used to carry only what the inducing points explain. The
    `GaussianMixture` regimes gate looked lost under it (seed 1234: RMSE
    0.218 against the GP's 0.192); over seven seeds the true bound finds
    the switch five times (RMSE 0.126-0.145), the explained-only bound
    none -- the fit is bimodal by its start, and 1234 is a bad one.
  - **The experts.** Each expert alone held its variance (1.00-1.03) and
    its mean; the blend did not -- a certain-input GP's realizations held
    0.51 of its variance where two experts carried weight, because the
    experts' normals, shared by index, met at unrelated inducing points
    and were independent in effect. A reader above it then read a parent
    too narrow and its mean moved (half of a GP-on-a-GP's points outside
    their interval; the user's diagnosis: experts too small to reach the
    tails before the blend, not the blending of means). Fixed in two
    steps: the blend rescaled to `sum w v` (`166ef0e`), then **every expert
    drawing from one prior draw** (the user's three steps: each expert's
    conditioned draw from its own `S`, blended, Matheron's residual added).
    The coupling `u - mu = M f(Z)`, `M K Mᵀ = S`, measured on the hidden
    layer at 1-3 shared points an expert, before any rescale (blend over
    reported where two experts carry weight; step ratio overlap/elsewhere):
    independent 0.47 / 0.98; `chol(S) L^-1` 0.84 / 1.20; `S^½ K^-½` 0.87 /
    1.23; optimal transport 0.86 / 1.17; Matheron's own `D (K+D)^-1 f(Z) -
    K (K+D)^-1 eps`, eps keyed by location, 0.70 / 1.16 (its pseudo-noise
    dominates where the data are dense, and is independent but at shared
    points); sequential conditioning on an earlier expert's values 0.72,
    with 74% of the means pulled off. **Chosen: `chol(S) L^-1`**, which is
    `k R G^-1 Phi(Z) w` in the realization and needs no inverse of K --
    the symmetric and transport maps need `K^-½`, which a `SelectInput`
    network's K (conditioned at 1e18) would not survive; the exact rescale
    closes what the coupling leaves. `G` is the Cholesky of the features'
    Gram matrix at the inducing points, so each expert's draw is exactly
    standard and its posterior exact. Experts drawn alone with one seed
    correlate at 0.72 where they meet.
  - **Gates on the folded section** (2000 realizations; ratio of their
    variance to the reported one, median): one expert, GP on a GP 1.00,
    beside the coordinates 1.00, the walk 0.99 (0.9.3: 0.59, 0.35, 0.45);
    three experts 0.93, 0.99, 0.99, means within their intervals (2-8%
    outside). The 0.93 left is the experts' mean functions disagreeing
    (their spread 28% of the variance on the GP on a GP), which a weighted
    blend of means loses by convexity and no coupling recovers. A shallow
    GP's realizations against its exact posterior covariance: variance
    1.00, correlation error 0.023 median, 0.07 at the 95th percentile (the
    Monte Carlo floor at 2000 realizations 0.022) -- the draw and the
    residual share `w`, so the features' error adds a small
    cross-covariance; 0.9.3 had 0.07 and 0.15 there. **The GeoScape
    exchange network** (32 experts, three walk readers on Matern 3/2 and
    exponential kernels, 600 conditioning points): every reader's
    realizations at 0.994-1.006 of the reported variance (before: 0.82-0.91),
    4-6.5% of the points outside the chi-square band, 5-7.5% of the means
    outside theirs; an epoch 435 s (441 before), drawing a reader's
    realizations 233 s at a GPU peak of 9.9-11 GB.
  - **The features' random numbers are drawn on Philox by name**:
    `auto_select` picks another generator under XLA, and a compiled
    prediction drew another basis (realizations apart by their own size);
    plain and compiled now agree to 1.4e-7 of the field's scale.
  - **Training** (step 3, three seeds each, `1b84ed5`). The folded
    section, new-hole log score: the second moment from scratch -2.04,
    -1.94, -2.42 beside the coordinates (the moment bound -9.6 to -11.2),
    -10.2, -7.5, -8.4 on the GP on a GP (-12.4 to -13.9). **Walker Lake**,
    the same two networks on the 470 samples (120 inducing points, one
    expert, chapter 15's warping, 2000 steps), scored against the
    exhaustive field at every sixth row and column: the second moment
    beats the moment bound on every seed and network -- RMSE 174-188 ->
    160-161, CRPS of measurement samples 92-103 -> 85, their 90% coverage
    0.96-0.99 -> 0.89-0.90, log score -6.30/-6.52 -> -6.20 -- and both
    networks converge to one model, where the moment bound leaves the GP
    on a GP far behind; its maps are scattered high-grade blobs, a
    different set in every realization, the second moment's the field's
    belt, arc and hole. 13-17x the training time (500-700 s against 40).
    Against an exhaustive truth the realizations of the *ground* cover only
    ~35%: the model puts Walker's fine texture in the noise, so the fair
    check is samples of a measurement (`predict_measurements`). **Chapter
    16** (250 steps): the rock's log score 0.3224 -> 0.3204 and Brier
    0.0971 -> 0.0966 on every seed, the metals unchanged (RMSE/sd 0.912,
    CRPS/sd 0.512), 3.7x the time (1342 s against 360); the maps alike,
    the rock's realizations equally fragmented under both bounds -- five
    latent draws of full variance on a rough Matern 3/2, a property of the
    realizations rather than of the training. **The sampled warm-up adds
    nothing** on any case (Walker within 0.003 of a log score). Reading for
    step 4: the second moment pays where a hidden layer carries the model
    and buys little where one reader sits on a walk beside a stationary
    tree -- an argument for a default that depends on the network, or for
    a cheaper quadrature, before a blanket default. The GeoScape network
    untried; step 4 not started.
  - **The quadrature made cheaper** (2026-10-20, `d6998c6`, `d6e6f19`).
    Profiled on Walker's GP on a GP: 88% of a training step is the
    conditioned quadrature's loop, 72% of that its backward pass -- the 64
    nodes four at a time, recomputed under the gradient. **Chunks sized by
    a memory budget**, `GPOptions(quadrature_memory=2e9)`: every node at
    once, differentiated plainly, where the estimated arrays fit it, else
    the largest chunk that does and never fewer than four; the realizations
    the same way. A fixed number rather than the memory free, so a model
    chunks and rounds alike in every process. A step 136 -> 60 ms on the
    GPU and 234 -> 147 on the CPU, the bound the same to 1e-9; the exchange
    network unchanged (447 s an epoch against 435, a reader's realizations
    229-234 s, 0.99-1.01 of the variance, GPU peak 11.5-12.8 GB against
    9.9-11.1). What a per-call estimate cannot see, measured on that
    network, each run out of the 24 GB device: rows hinted at the whole
    data set (a chunk of one, 510 s an epoch) -- every call now states the
    rows it carries; 32 experts' quadratures run together, each inside the
    budget -- they share it now; the kernel components' loop unrolled, its
    eight Gaussians run together -- reverted; a 6e9 budget giving 32 nodes
    beside two sibling readers -- 2e9 and the floor of four; a reader's
    realizations at 16 bytes an element -- 48, times its experts.
    `[..., None]` on the large arrays became `expand_dims`, whose gradient
    is a reshape and not a full-size `StridedSliceGrad` a chunk.
    **Gauss-Hermite up to two dimensions** (`gate_nodes.py`, against 16000
    coupled draws on the folded section's GP on a GP, median error of the
    variance): Sobol 64 2.3%, 256 ~1.0%, 1024 0.65-0.77%; Hermite 5x5 1.0%,
    7x7 matching Sobol 1024. A step at 5x5 1.5x faster than 64 Sobol nodes
    on the GPU, 2.3x on the CPU. **7x7 is the default** (the user's choice,
    2026-10-20): more accurate than the 64 Sobol points and cheaper; Sobol
    stays beyond two dimensions. **XLA on the chunk's body** 1.1x on the GPU
    at a third more memory, 1.3x on the CPU: left an experiment, off.
  - **Step 4 built 2026-10-20, released in 0.9.4.** `GPOptions(full_variance=
    True)` for a new model, the class default off for a save; off is 0.9.3
    to the bit on four models (shallow over two experts, a GP on a GP over
    two, a walk reader, a `GaussianMixture`), predictions, realizations,
    measurement samples and training log, rebuilt and reopened
    (`gate_off.py`) -- which took putting back 0.9.3's expert draw: every
    expert under the node's name and the old summation order, the new blend
    having moved a mixture's log by 6e-12. **Memory, found by chapter 17**:
    its walk reader's refinement held 37 GB per pass against 0.9.3's 10.5;
    profiled one process a setting (a second prediction in one process
    reuses the allocator's pages and reads zero), the conditioned
    quadrature costs no memory beyond 0.9.3's 7.9 GB at 20000 rows and the
    pathwise realizations 16 GB -- one realization 3-4 GB there, the
    four-a-chunk floor overruling the 2 GB budget. Each model now sizes its
    own prediction batch (`_prediction_rows`, 3375 rows on chapter 17):
    9.6 GB and no slower. **A latent bug the smaller batches exposed**: the
    four block reductions divided rows by blocks as a float and cast, and in
    a trace with the rows unknown the division became a multiplication by
    the reciprocal -- 1496 / 187 truncated to 7, chapter 17's refinement
    failing on a short last batch; integer division now. **Chapters**: 16's
    metals' goodness rose (Ni 0.81 -> 0.86, Zn 0.86 -> 0.90); 17 ran 89
    min against 48, peak 14.8 GB. With `bias=False` the stationary vein of
    17 spread fully uncertain sheets over unsampled ground (the field
    returns to zero, both log-odds on the contour level), and chapters 6, 16
    and 17 now give the indicator `bias=True` -- the class prior belongs to
    the likelihood, not to a field's mean.
  - **The resolution gap, found by chapter 13** (2026-10-21,
    `walker_gap.py`, `walker_fan.py`). Under the full variance Walker's
    shallow model drew a variogram fan above the data: about 10% with the
    spherical, 20-70% with the exponential, and the exponential's intervals
    over their promise (`nominal(0.9)` 0.847, goodness 0.95). Training and
    the moments are identical on and off; what differs is the realizations,
    which with it on draw the gap `1 - k K^-1 kᵀ` (random-feature kernels
    only; the spherical and cubic have no random features and carry the
    explained part, independent experts rescaled). At the 470 samples the
    gap was 0.67 of the reported variance on the 10-unit lattice (0.59 for
    the spherical), and 0.60 on a 5-unit lattice -- training shortened the
    range from 122 to 77 -- so not a shortage of points as usually counted:
    a sample informs the field only through the inducing values and never
    reduces the gap at its own location. Adding the samples to the lattice
    before cutting the experts: gap 0.08 at the samples, bound -3199 against
    -3292, fan on the data, `nominal(0.9)` 0.925 (exponential) and 0.909
    with RMSE 207 (spherical). The user's reading: rough kernels need
    infinite resolution, the ideal is an inducing point at every test
    location -- a lattice as fine as the data -- and where that is out of
    reach the gap is foreseeable. Released so: the manual's VGP models take
    the exponential (honesty: its realizations carry everything), chapter 13
    names the gap and the cure, spherical and cubic GP nodes warn.
- **Open: the gap where resolution is out of reach** (S-M). A block model
  of millions of cells cannot hold an inducing point per cell, so its
  realizations carry the gap of a rough kernel between lattice nodes. To
  measure: how large it is on Tom East and Assen at their usual lattices,
  and whether a likelihood-side correction (the data's own conditional
  given the inducing values) is worth its cost. Also open: random features
  for the spherical and cubic (their spectral densities are known in
  closed form, though not as mixtures of Gaussians), which would let them
  carry the gap too.

**M — Survey error as a location variance from the drillhole.** The use
case for `GaussianInput` on coordinates: `as_point_data` returning a
`GaussianData` whose variance grows down the hole from a declared survey
accuracy, by minimum-curvature error propagation of dip and azimuth. Without
it there is no honest source of coordinate variance. The primary stated use
— high-dimensional inputs with missing entries — also has no container
helper; the benchmark builds both by hand.

**M — A sampling-based conditioned quadrature for training** (filed
2026-10-30, from the GP-NN link research project, whose stage A is the
measurement below). The conditioned quadrature's fixed nodes, 7, 49 or 64
for one, two or more hidden outputs, replaced in training by S fresh draws
per location and step: the same integrand (the inducing inputs conditioned
on each draw, the kernel averaged over what is left of their spread), the
chain kept, the model unchanged, the Gaussian expectation closed per draw.
So not the doubly stochastic route of "Propagate individual realizations",
whose fixed-input form is a different model and scored worse; this is that
item's 64-draw arm, taken at small S, as a cheaper quadrature (its reading
for step 4 asked for one). Its 16 draws were "4-5x the time" against the
moment bound, which has no second moment to pay for; the comparison here is
against the second moment.

- **Accuracy at fixed parameters** (four GP-on-a-GP models trained on the
  joint rule, Gaussian kernels, one expert: a synthetic composition at 1500
  points with 225 inducing points, Walker at 470 with 225, one and two
  hidden outputs; against 4096 draws per location, relative error of one
  gradient of the data term):

  | Case | 7 or 49 nodes | 4 draws | 16 draws |
  |---|---|---|---|
  | synthetic, one output | 0.28 | 0.09 | 0.05 |
  | synthetic, two outputs | 0.05 | 0.07 | 0.04 |
  | Walker, one output | 0.06 | 0.38 | 0.17 |
  | Walker, two outputs | 0.01 | 0.29 | 0.15 |

  The nodes' error is a bias, kept step after step; the draws' is noise,
  with no bias detected over 24 settings (z-rms 0.84-1.50). The bias is
  all in the variance, since the mean is closed: the worst test point's 90%
  interval covers 35% on the synthetic model at seven nodes (mean over the
  points 0.92), and the data term sits 62 nats (24 standard errors) from
  the draws' on the synthetic model at 49. Those Walker models fit poorly
  (the noise took 0.9 of the variance), so the child is nearly linear
  there, which is the quadrature's easy case. This does not overturn
  `gate_nodes.py`'s 7x7, which is a median over the folded section.
- **Cost** (one model's value and gradient, CPU). Run eagerly, 3.5-6.3x
  less at 16 draws and 6.0-8.4x at 4. Eager calls flatter the draws;
  traced, on the Walker model of `phase3_walker.py` (120 k-means points, two
  outputs), 88 ms a step against 20 at 4 draws, on 200 steps.
- **Training, stopped at the user's request with 48 runs** (read 2026-11-01
  under "The quadrature's rule should follow the input" below; stage B of
  that project, started
  2026-10-30, Adam from one start, three seeds, one held-out scorer for
  every arm): 1, 4, 16 draws (and 64 on the folded section) against the
  joint rule, on the folded section, Walker as in `phase3_walker.py`, the
  synthetic models, and at 10000 points with two and three hidden outputs.
  The adoption rule set before the runs: a draw count reaching the rule's
  held-out log score within one seed's standard error, at 3x less time to
  target or peak memory. Basins may well decide it rather than cost: fresh
  noise is what found the better basin with fresh training draws
  (0.9.3, `docs/benchmarks/fresh_draws.py`).
- **The change, if it passes** (S-M): a value of the quadrature's rule
  beside `"hermite"` (`_Setting.rule`, `_input_rule`), drawing in
  `_conditioned_sums` under `_training_seed`, so that chunks and replays
  stay as they are, for training only: prediction keeps the fixed nodes and
  stays deterministic. Draws per location where the nodes are per call, so
  `kernel_at`'s offset takes a location axis; the memory budget's
  `_NODE_BYTES` then counts draws as nodes. Not chunked in the prototype;
  under the gradient it must be. A class default off for a save, as
  `propagation` did. Its gates: the integrand at the rule's own nodes
  equals the moments (measured: 1e-15 of the variance, and the data term
  against `_data_log_lik` to 1e-9); a Matérn kernel's eight Gaussians and
  experts, neither tried yet.

**M — A GP node reading whole draws of its parent, with its own `K` at
each** (measured 2026-10-30, open; the prototype is
`C:\Users\Public\cr\paths\paths.py`, outside the repository, with its
results beside it). The question: the expected kernel and the moments
computed through a node's realizations instead of in closed form. The
folded section's two deep networks, a Gaussian likelihood, warping fixed,
2000 Adam steps, one expert, CPU. Each step draws S functions of the hidden
node, one per draw, at the data and at the inducing points together:

```
u_s    = alpha + R eta_s
Z_s    = K_h u_s + b
h_s(x) = k_x u_s + b + sqrt(1 - k_x K_h^-1 k_x') eps_s
```

The residual is independent of the inducing values, so a row's joint with
`Z_s` is exact with no random features; rows are independent given `u_s`,
which a factorized likelihood does not read. The leaf then takes the plain
kernel, `k_s = k(h_s(x), Z_s)`, `K_s = k(Z_s, Z_s)`, `alpha_s = L_s^-T w`,
`v_s = 1 - k_s (K_s + D)^-1 k_s'`, with `w` and `D` shared by the draws and
the leaf's KL averaged over them. The inducing inputs being the hidden
node's inducing values, this is the deep GP's own bound, and `v_s` needs no
clamp. Want (1) above draws each point from its marginal and conditions the
inducing inputs on it, with one `K`, and its bound in expectation is the
second moment's; this is a different model. One `K` read through whole
draws is settled below (rejected).

New-hole log score, a mean over the seeds shown (the flat GP -12.2; the
package read by its moments, the draws by their mixture at S = 256):

| Network | Package | `K_s`, 16 draws | `K_s`, 64 draws |
|---|---|---|---|
| GP on a GP, Gaussian leaf | -8.71 (3) | -13.03 (3) | -12.40 (3) |
| GP on a GP, Matérn 3/2 leaf | -7.86 (3) | | -12.05 (3) |
| Beside the coordinates, Gaussian leaf | -5.22 (6) | -7.28 (3) | -7.46 (3) |
| Beside the coordinates, Matérn 3/2 leaf | -5.43 (6) | -8.28 (3) | -5.79 (6) |

- **Beside the coordinates at 64 draws it ties, on the Matérn leaf.** Per
  seed -4.06, -5.51, -8.07, -6.07, -4.27, -4.59 against -5.02, -5.89,
  -5.35, -5.09, -5.02, -8.38; held-out CRPS 0.267 against 0.262, CRPS
  against the true field 0.185 against 0.173, its 90% coverage 0.91 against
  0.94, the draws' figures from per-location marginals, since they define
  no field. At three seeds it looked better; three more made it a tie. The
  Gaussian leaf's row compares six seeds with three on a bimodal network
  (see the recheck under "Propagate individual realizations"), so it is no
  verdict either way.
- **On a GP on a GP it stays near the flat GP**, on both leaves and at 64
  draws. The cause is not established. Sharing `w` across draws ties the
  inducing means together (`L_s w`) and is the first thing to test.
- **Untying the means helps by about a nat and does not close the gap**
  (2026-11-02; `C:\Users\Public\qm\neg\site`, the prototype with one change).
  Pseudo-data `y` and `D` shared by the draws, `q(u | Z_s) = N(K_s B_s y, K_s -
  K_s B_s K_s)`, the form of Ober et al. 2021: a leaf's values stay at `y` while
  their locations move, and it is a true bound. Gaussian leaf, 64 draws, seeds
  2026, 1, 2, 11, 12, 13, against the package on the same seeds:

  | Network | Package | `K_s` | Pseudo-data |
  |---|---|---|---|
  | GP on a GP | -9.02 | -12.32 | -11.23, worse on 6 of 6 |
  | Beside the coordinates | -5.22, 3 of 6 in the -2 basin | -7.66, none | -6.65, one (-3.3), worse on 4 of 6 |

  Held-out CRPS beside the coordinates 0.299 against the package's 0.269, CRPS
  against the true field 0.212 against 0.186. The fit trades the hidden layer
  for noise (0.215 against the clamp's 0.153, 0.400 against 0.279 on the GP on a
  GP), as the research report's narrow-hidden-layer argument expects. The
  per-draw collapse (its H) was not run: it needs the closed `E[k_i k_j | Z]`
  and a per-draw solve at prediction, and it differs only by a freer leaf. A
  Matérn leaf was not run on this form either; there `K_s` already ties.
- **Cost** (the Matérn leaf beside the coordinates, the median single step,
  CPU, four threads; a `train_full` called in blocks retraces inside the
  timed window, so time single steps):

  | Rows x inducing points | Package | `K_s`, 16 | `K_s`, 64 |
  |---|---|---|---|
  | 2 400 x 100 | 2.14 s, 4.3 GB | 0.29 s, 1.5 GB | 1.09 s, 2.8 GB |
  | 4 800 x 200 | 18.9 s, 4.5 GB | 1.09 s, 2.9 GB | 3.8 s, 8.0 GB |

  So 2-5x faster at 64 draws, and more memory at the larger size: the
  package is chunked to its budget and the prototype is not. Want (1)'s
  conditioned draws, also unchunked, cost 1.00 s, 4.1 GB and 3.7 s, 12.3 GB
  at 16.
- **Noise.** The bound's standard deviation at fixed parameters, beside the
  coordinates, 8.7, 3.3, 1.6 at 16, 64, 256 draws (at the package-trained
  parameters), and on the GP on a GP 35, 9.5, 8.4. A per-location variance
  from one `K`'s draws errs by 20-25%, 10-13%, 5-6% at the same counts,
  against 0.7-1% for the 7x7 grid, so reported variances would need many
  draws at prediction, or the quadrature.
- **What it would remove, if it won everywhere**: the named expected-kernel
  helpers (about 900 of `latent/network.py`'s 7120 lines), most of the 18
  `propagate` methods' 477 lines, the refusals of `Spherical`, `Cubic` and
  `Cosine` on an uncertain input, and "Covariance between a node's outputs".
  Stored realizations would still need random features for their spatial
  structure.
- **Next, in order; each stops if it fails.** (1) A reader of a `GPWalk`,
  the case GeoScape's network and chapter 17 use and where the quadrature
  is 83% of a step: the folded section, one expert, six seeds against the package,
  counting basin hits; it goes on if it ties and is at least 2x faster. (2)
  Experts. (3) A non-Gaussian likelihood: with a Gaussian one the data term
  reads two moments alone, so nothing above has tested dropping moment
  matching itself. Separately, why the GP on a GP fails. If (1) fails, this
  moves to Settled with these numbers.

**M — The quadrature's rule should follow the input** (measured 2026-11-01;
nothing in the package changed; harness and tables in
`C:\Users\Public\qm`, outside the repository). The models fall into two
regimes, and one rule serves neither well. Against a Hermite grid of 31 points
a dimension (13 in three dimensions; chapter 17's against 9, the finer one out
of memory), at the rows an expert carries:

| Model | nodes | input sd / range | nodes with `k S kᵀ` > 1 | clamp's addition / variance | spread's share | variance error, median, p95 | gradient error |
|---|---|---|---|---|---|---|---|
| GeoScape walk network | 64 | 0.02 | 0 | 0 | at most 0.007 | under 1e-5 | 0.6-1.5e-4 |
| Chapter 16 | 49 | 0.05-0.07 | 3-7% | 0 | at most 0.02 | 1e-5, 3e-5 to 2e-4 | 4e-5 to 7e-4 |
| Chapter 17 | 64 | 0.07 | 37% | 0.13 | 0.45 | 0.023, 0.31 | 0.021 |
| Folded section, GP on a GP, 2000 steps | 49 | 0.13-0.17 | 86% | 1.2 | 0.75 | 0.020, 0.090 | 0.051 |
| Folded section, walk, 2000 steps | 49 | 0.01-0.08 | 70% | 0.46 | 0.39 | 0.033, 0.79 | 0.042 |
| Walker, GP on a GP, 2000 steps | 49 | 0.33-0.43 | 90% | 19 | 1.00 | 0.036, 0.26 | 0.092 |

`gate_nodes.py` reported a median of 0.7% for the 7x7 grid; the medians here
are 2-4% on the deep networks, and the tails are what that gate did not show.
The walk's p95 is 0.10 over the larger half of the variances, so those errors
sit at rows of small variance.

- **Where the input is nearly certain the nodes are wasted.** On the GeoScape
  walk network (`A_model`, 32 experts, two epochs of `train_by_expert` on the
  GPU, the same seed, `_input_rule` replaced for three dimensions):

  | Rule | seconds an epoch | GPU peak | bound after two epochs | parameters, against 64 nodes |
  |---|---|---|---|---|
  | 64 Sobol nodes | 404 | 8.3 GB | -16919.363 | |
  | Stroud's degree 5, 14 nodes | 195 | 7.2 GB | -16919.369 | 2e-5 |
  | The axes, degree 3, 6 nodes | 151 | 6.0 GB | -16919.337 | 4e-5 |

  The bound rose 619 over those epochs. At fixed parameters the 14 nodes are
  more accurate than the 64 (gradient 1e-5 against 1e-4). This is not the
  rejected middle ground: the chain and the conditioning stay. Chapter 16 holds
  at 9 nodes too (p95 1e-3, gradient 1e-3). Not tried: held-out scores, longer
  training, prediction.
- **The rule cannot be chosen from the input's spread alone.** Chapter 17 and
  chapter 16 have about the same sd / range, and 14 nodes do not hold on 17
  (p95 0.55 against the 64 nodes' 0.31). What separates them is the clamp. The
  question left is the switch: an option a model sets, or a choice made in the
  graph from a cheap pilot.
- **The corners of the 7x7 grid carry nothing.** Dropping the nodes that hold
  the last 1e-3 of the weight leaves 31 of 49. Variance p95 0.088 against 0.090,
  0.79 against 0.79, 0.26 against 0.26 on the three deep cases, 5e-4 against
  2e-4 on chapter 16; Walker's median alone moves, 0.036 to 0.057. Time 0.6-0.9
  of the full grid, about 0.63 at the larger sizes. Dropping to 21 nodes starts
  to cost on Walker.
  Numbers move, so it is not bit-compatible.
- **Exact arithmetic that is cheaper** (isolated calls, the same sums in one
  chunk; a whole step not measured). On a tensor grid each Gaussian component
  of the kernel is a product over the coordinates, so a coordinate needs its
  own 7 nodes rather than the grid's 49 and a certain one none: 5e-16 from
  the package's kernel, 0.69-1.0 of the time on the CPU, 0.75-0.91 on the GPU;
  beside the coordinates, also 49 nodes against 64, 0.39-0.51, though no gain
  at the folded section's 192 rows on the GPU. And `k S kᵀ` with a gradient by hand, the
  forward product reused: 0.64-0.93 on either device, 3e-15 from
  autodifferentiation. With the corners dropped, the three together are 0.39-0.44
  on the GPU and 0.46-0.61 on the CPU with a Gaussian kernel. On chapter 16's
  CPU, eight components under XLA, they are slower than the package, 1.2,
  which is unexplained and comes first. The prototype's components are unrolled,
  so its memory is not yet what the package's would be.
- **Where the input is uncertain the bias is real and the clamp is why.**
  Conditioned on a node the kernel `k` is larger than the expected kernel in
  `(K + D)^-1` allows, so `k S kᵀ` passes one. After 2000 steps on the deep
  networks it does at 70-90% of the nodes, where the variance is then zero and
  the gradient through it is zero, and what the clamp adds is up to 19 times the
  variance (raw, the conditional variance is far below zero). The integrand has
  a kink, which is why a rule's polynomial degree buys little there and even
  the 15-point grid is 32% off at the walk's p95. This is the model rather than
  the arithmetic, and it is the larger question: chapter 17 is in this regime.
  Whether a consistent `K` per node can be afforded, or a different limit than
  a clamp is right, is open.
- **Draws per location suit this regime and not the other.** A gradient by 16
  draws is 0.13-0.36 off on chapter 17 and the folded section against the fixed
  nodes' 0.02-0.05, but its error averages and theirs does not; on the GeoScape
  network it is 0.18-0.31 off against the nodes' 1e-4. Time 0.23-0.62 of the
  package. The stopped stage B runs, 2000 steps, new-location log score, mean of
  two seeds (one on `d1_dp2`), the 49 nodes against 4 and 16 draws, seconds a
  step in brackets: `d1_dp2` -0.268 (0.72), -0.296 (0.09), -0.290 (0.27);
  folded -0.720 (0.010), -0.798 (0.004), -0.644 (0.008); Walker -6.203 (0.081),
  -6.210 (0.020), -6.211 (0.041). Against 7 nodes the draws save little: `d1_dp1`
  -0.075 (0.080), -0.139 (0.057), -0.040 (0.172). Too few seeds to decide. Plain
  draws, unchunked; randomized QMC draws (Buchholz et al., 2018) are untried.
- **Where a step goes** (one call, one chunk): the backward pass is 60-80%.
  Eight-component kernels spend their time in the kernel (GeoScape 0.6 of the
  CPU's call, `k S kᵀ` 0.11-0.17), a Gaussian kernel at large `m` in `k S kᵀ`
  (chapter 17 about half). Forcing the floor of four nodes a chunk costs 3x on
  the GPU in an isolated GeoScape call, at half the peak.
- **In order**: (1) the rule as an option, off by default, gated on the GeoScape
  network to convergence and held out; (2) the corners dropped; (3) the kernel
  by coordinates and `k S kᵀ` by hand, after the chapter 16 CPU regression is
  understood; (4) the clamp, as a modelling question of its own; (5) stage B
  finished, if (4) leaves it worth doing.

### Network structure and non-stationarity

**S–M — Network presets** (requested 2026-10-14). Common patterns that
today take several nodes wired by hand, offered as one:
- `ReduceSum(parent)`: the sum of a node's outputs into one, which today
  is a `SelectInput` per column and an `Add` over them (the user's name for
  the selector was `SelectVariable`; the node is `SelectInput`).
- A linear combination with spatially varying weights: the outputs of
  one node weighted, location by location, by the outputs of a weights
  node and summed -- `ReduceSum(Multiply(values, weights))`, the GP-based
  analogue of geographically weighted regression, where
  `LinearCombination` has constant weights.
The GeoScape network that found 0.9.1's `Concatenate` bug built exactly
the second by hand (`Multiply`, eight `SelectInput`s, two `Add`s), so the
hand-wired form is error-prone as well as long. Decide first whether a
preset is a **function that returns ordinary nodes** -- nothing new in a
save, which replays the underlying nodes, and nothing new to keep
importable forever -- or a **class** (one node in the diagram and the
catalogue, a cheaper single sum instead of k selections, but a new dotted
path saves will record, a `_catalogue` declaration and a stand-in in
`test_catalogue.py`, and its own `propagates_inducing` and `_GAUSSIAN`:
a sum of Gaussian outputs is Gaussian, a product is not, so the weighted
form trains on realizations like any `Multiply` leaf). Either way the
catalogue must offer it, since GeoScape builds networks from it. Gate: the
preset gives the hand-wired network's bound and prediction to the bit,
and trains under `train_svi` and `train_by_expert`. The weighted form
may be better served by the Gaussian node of the next item, which would
make that half of this preset unnecessary.

**L — Spatially varying weights as a Gaussian node (the offset taper)**
(requested 2026-10-26, planned 2026-10-30, from the research project
`OneDrive\Claude\Research\Deep taper\`, report `report/main.pdf`, run against
0.9.8 at `f83603e`).
**State, 2026-10-31**: stages 1-4 are built on `tapered-gp`, not committed and
in no release. The fold gate passes only at its minimum as first specified.
The research project's follow-up (under stage 4, from its `report/geoml_note.pdf`)
found better forms that have not been run on the node, and that contradict part
of the design below; the statements it overturned are corrected where they
stand. Open for the user: whether stage 5 is held, and whether stage 6's "no
worse" allows a margin.
Today a combination whose weights vary in space is a `Multiply` of a
weights node and the values -- a product, not Gaussian, so a leaf like it
trains on `training_samples` realizations, passes no inducing points on,
and nothing can sit on it.
- **The model**: for output m, `z_m = sum_j a_mj g_mj f_j`, with shared
  basis GPs `f_j` (covariance `k_j`), an LMC matrix `a`, and an
  *offset-normalized* weight `g_mj = (sqrt(kappa_j) xi_j + w_mj) / d_mj`
  -- a random global intercept `xi_j` shared by the outputs of basis j, the
  weight GP `w_mj` (mean `mu`, covariance `C`), `d_mj` making the weight's
  second moment one everywhere. Its covariance is closed:
  `sum_j a_mj a_m'j k_j T_j`, `T_j = (kappa_j + mu_mj mu_m'j + [m = m']
  C_mj) / (d_mj d_m'j)` (the report's Proposition 7, checked against 1e6
  Monte Carlo draws, PSD in 100 random configurations), and with `w = 0`
  or `kappa -> infinity` it is exactly the LMC. Proposition 8 builds a
  Gaussian process with that covariance from ordinary GPs, so the node is
  a GP node: inducing points pass through, nodes stack on it, and no
  Monte Carlo is needed. It matches the product model's first two moments
  jointly, so its mean is the product model's best linear predictor; it
  drops the product's heavy tails where the weights are uncertain
  (excess kurtosis up to 6). Uncertain weights shrink the outputs'
  cross-correlation toward `kappa / (kappa + 1)` instead of inventing it.
  **Measured 2026-10-31**: the heavy tails are the prior's (excess kurtosis
  median 3.3, up to 4.9); conditioned draws show almost none (median 0.01,
  largest 0.17), so there is little to drop once there are data. The floor is
  `E[k_s] (kappa + rho_w) / (kappa + 1)`, `rho_w` the taper's own far
  correlation, so `kappa / (kappa + 1)` needs `rho_w = 0`. The two-moment proof
  at a certain input holds.
- **Measured in the report**, on Jura's seven metals (one split, three
  seeds; the research's own exact models, so not yet under geoML's
  likelihoods and warpings):
  - **RMSE/sd** at J = 3, 5 and 7 bases: the offset taper 0.975, 0.966
    and 0.960; the exact LMC 0.991, 0.992 and 0.989; geoML's
    `Multiply` network 0.969 at J = 3 and 1.037 at J = 7 (56 GP nodes,
    worse than kriging).
  - **CRPS/sd** for the offset taper: 0.471, 0.462 and 0.460. At J = 7 it
    is the best exact model on all three scores.
  - **Against the LMC with the same bases**, both tapers win on squared
    error and CRPS, the bootstrap intervals excluding zero.
  - **Against seven independent GPs**, nothing wins decisively.
  - **The unnormalized (linear) weight** has the highest objective and the
    worst NLPD: it overfits the variance, which the normalization stops.
  - **On the folded-vein benchmark**, a bank of four fixed orientations
    selected by such weights, its range cap at 30 m, beat the stationary
    model with 5 holes (IoU 0.842 against 0.816). The offset taper scored
    0.849 and `GPWalk` 0.859. With 3 near-vertical holes only `GPWalk`
    beat the stationary model, narrowly.
- **What the report does not say.** With 3 near-vertical holes the offset
  taper is clearly worse than a stationary model under geoML's indicator
  (IoU 0.656, log score 0.458, 3.3 bodies, against 0.709, 0.270, 1), and
  worse than the selection bank (0.685, 0.388, 2), which also keeps one body
  with 5 holes. On the fold it works as a soft domain, anticorrelated across
  the boundary, not as anisotropy: free bases grew into a trend in every run.
  The selection taper stays the recorded alternative.
- **Decided 2026-10-30** (a grilling session; these replace the options
  listed here before):
  - **The node**: `TaperedGP(parent, tapers, kernel=None, ...)`, a subclass
    of `MultiStructureGP`, experimental. `tapers` is a list of nodes, one per
    output, so `size = len(tapers)`; every taper has one column per basis, so
    `J` is their common size, independent of the parent's. Each basis reads
    the whole parent, with ranges per parent dimension (the measured form).
    No per-basis rotation: a `Linear` wider than the hidden layer under it
    gives orientation through the ranges, up to their ceiling. **Measured
    2026-10-31, this reason is wrong**: the `Linear` gives reach, not
    orientation (stage 4).
  - **Outputs are independent** (the report's option A, one output at a
    time). Each output has its own taper and so its own `K`, `M` Choleskys a
    step where a `BasicGP` has one. It does not replace a `Multiply` network
    with bases shared across outputs; that needs its own evidence, since on
    Jura nothing beat independent GPs decisively.
  - **`offset`**: one per basis, shared by the outputs, trainable, starting
    at 1 within 1e-4 to 1e4. Large switches the taper off, leaving a
    `MultiStructureGP`.
  - **The taper's parents are independent of the bases**, by construction,
    so no covariance between them is needed, and none between a taper's
    columns. What a taper needs is each column's own `C(x, x')` at any two
    point sets, through a new method `_pair_covariance(x1, x2)`, recursive:
    exact for a GP on a certain input on any root (`k12 - k1 (K+D)^-1 k2`)
    and the linear operations; approximate for a GP on an uncertain input
    (`E[k(h1, h2)] - l1 (K+D)^-1 l2`, which drops the mean's spread between
    locations; on a hand-set GP on a GP it correlates 0.94 with the model's own
    realizations at nearby pairs, rms 0.030 on covariances of 0.09, Monte Carlo
    0.011). **Its diagonal is its own, never the node's variance**, which may
    read either side of it, so that `d` and `T` stay PSD with a unit diagonal
    and no jump at coincident points (the first design put the variance there;
    a test found it smaller at some locations, which could break positive
    definiteness). Refused for `Multiply`, `Exponentiation`, `GaussianMixture` and
    `GPWalk`, though the taper needs only `E[w w']`, so `Multiply` could come
    later. Experts blend as `sum_e sqrt(pi_e(x) pi_e(x')) C_e(x, x')`: PSD, and
    at a certain input its diagonal is the variance the blend reports. At an
    uncertain input its correlation against draws reads RMS 0.053-0.059, Monte
    Carlo 0.016 (2026-10-31).
  - **Certain and uncertain inputs are both supported.** The taper is a fixed
    `[n, m]` factor computed at the coordinates, whatever the input does, and
    adds no second moment of its own: at a certain input the variance is
    `1 - k (K+D)^-1 k^T` (the report's Proposition 8 and what it measured; the
    Isserlis line once written here is dropped). At an uncertain input the
    existing conditioned second moment takes `k_q = sum_j a_j^2 k_j(h_q, Z |
    h_q) o T_j(x, Z)` and `K = sum_j a_j^2 E[k_j(Z, Z)] o T_j(Z, Z)`, always by
    the 64-point quadrature, since the closed form's fixed `[m, m]` matrix
    would need one per row. `MultiStructureGP` itself keeps its flag and its
    bits. Expected about `J` times the quadrature's time, on networks where it
    is already 83% of a step; measured about `2J` (stage 5).
  - **Realizations are the full draw.** `g_mj,s = (sqrt(kappa_j) xi_js +
    w_mj,s) / d_mj`, `z~_m,s = sum_j a_j g_mj,s f_mj,s` by random features, and
    `z_m,s = z~_m,s + k K^-1 (K (alpha + R eta_s) - z~_m,s(Z))`. Exact in two
    moments at a certain input, non-Gaussian where the weights are unknown
    (the product's own tail). At an uncertain input, `k` is the draw's
    conditioned kernel times `T`, rescaled to the reported variance as
    `_pathwise_simulate` does. Seeds stay keyed by node name, so batch
    invariance holds and the draws at `Z` can be cached. `Spherical` and
    `Cubic` bases are refused, having no features, and so are tapers whose
    realizations leave a gap (`MultiStructureGP`, `AdditiveGP`, `TaperedGP`).
  - **The weights enter through the moments of `q(w)`**, as every
    expected-kernel node's input does, so the bound is not comparable with
    a `Multiply` network's. The report's tapered models reached much
    higher objectives without better maps: choose on held-out data.
- **Stages**, on a branch `tapered-gp` in its own worktree. Stages 1-4 do not
  wait for the research project; stage 5 reads its derivation of the
  uncertain-input moments:
  1. `_pair_covariance` on the nodes above, with the Expert blend: against
     draws of the posterior, PSD, the diagonal its own. (The reported variance
     on the diagonal, as first written here, is indefinite: smallest eigenvalue
     -0.11 to -0.047. `C(x, x)` sits RMS 0.07-0.08 from the reported variance,
     which moves `T` by RMS 0.03; the effect on the fold is not measured.)
  2. `TaperedGP` at a certain input and one Expert, refusing the rest with
     messages in `_check_expected_kernel`. The report's Propositions 7 and 8
     as unit tests (`verification/prop7_svc_taper.py`,
     `prop8_gaussian_construction.py`): the covariance against draws of the
     generative model, positive definiteness, and `kappa -> infinity` giving
     `MultiStructureGP`. The catalogue's declaration comes here, since the
     completeness test demands it: `parents` slots, the `len` size rule,
     `gaussian` true, `trainable` (`weights`, `ranges_{i}`, `offset`), a
     stand-in in `test_catalogue.py`, the refusals in `_conditioned_builds`.
  3. The full draw at a certain input: the ensemble's two moments against
     the node's.
  4. **Gate, the fold at a certain input**, six seeds, basin hits counted:
     the hierarchical indicator, waste a `BasicGP`, ore this node, against the
     stationary model and `GPWalk` rerun on today's code. With 5 holes it must
     beat stationary on IoU, Brier and log score on at least 5 of 6 seeds,
     which also tests the departures from the report (no rotations,
     compositional shares, range priors, geoML's variational family). 3 holes
     is recorded without blocking, and the docstring says it. **Failing stops
     the item, which moves to Settled with its numbers.**
     **Measured 2026-10-31** (`docs/benchmarks/fold_regression/fold_tapered.py`
     on `tapered-gp`): IoU, Brier, log score with 5 holes, stationary 0.790,
     0.0458, 0.172. At x/2, the node directly on the coordinates **fails**, 0 of
     6 (0.782, 0.0473, 0.174). With a `Linear(4, unit_norm=False)` as its parent,
     then read as the design's replacement for rotations, it **passes at the
     minimum**, 5 of 6 on all three together (0.864, 0.0316, 0.167); seed 3
     stands at a bound 20 nats lower at 500 steps with IoU 0.759. The log score's
     margin is small on two of the five (0.1709 and 0.1633 against 0.1715), and
     `GPWalk` stays far ahead on it (0.101). A unit-norm `Linear` fails (0.767, 1
     of 6); why was not looked into. With 3 holes the free-weight form loses on
     all six (0.681, 0.0796, 0.448, 2.2 bodies, against 0.701, 0.0676, 0.306, 1),
     at a higher bound. The `GPWalk` rows are the research project's at
     `fcd2a02`, this branch's base, not rerun here. The node matches the research
     prototype to the third decimal of the bound over 100 steps.
     **Why the margin is thin, off the gate's maps**: the free-weight form's
     good seeds halve the area wrong at p = 0.5 (3.2% of the section against
     6.0%) but not the area confidently wrong, error above 0.9 (2.1% against
     1.8%), with 2.9% of the section undecided against 16.7%. With 3 holes the
     area wrong is the same (9.0% against 8.8%) and the area confidently wrong
     nearly double (5.8% against 3.2%): the node cuts the vein at the gap between
     holes and is sure of the cut.
     **The research project's follow-up, 2026-10-31**
     (`experiments/tg_fold.py`, its `report/geoml_note.pdf` and `main.pdf`), on
     its prototype, 6 seeds unless stated, the same section, 500 steps. IoU,
     Brier, log score, seeds beating stationary:
     - **Long scale, no `Linear`** (the coordinates at x/20 instead of x/2):
       0.884, 0.027, 0.148, 6 of 6, one body, 0.26 s/step. So the node on the
       coordinates can beat stationary, and the sentence saying otherwise in its
       docstring on `tapered-gp` (written from the x/2 run alone) is false and
       has to go, with "needs a parent with directions of its own". All four
       bases of the `Linear` form share one azimuth (145-149 degrees), main ranges
       97-146 m by 23-26 m on a 16 by 20 m section, and the taper makes the
       structure: ore-waste correlation at 4-8 m falls from 0.83 to -0.04 with
       it. The x/20 run changes the start and the ceiling of the ranges together,
       so it does not say which matters, nor whether that is why the unit-norm
       `Linear`, which cannot shrink the coordinates, fails.
     - **`Linear(4)` with the offset fixed at 1**: 0.889, 0.025, 0.124, 6 of 6,
       seed 3's poor start gone, 0.23 s/step. Trained, the main basis's offset
       falls to about 0.09. `parameters["offset"].fix()` does this on the node
       with no new code. Offset fixed at 10 or 100, or started at 10: about 0.709,
       3 bodies. A small fixed offset costs too (0.01: 0.815, and 0.566 with 3
       holes). Per-column tapers also clear seed 3 (0.890, 0.025, 0.143, 6 of 6) at
       twice the time. Fixed offset with long scale was not tried together.
     - **With the taper off** (`Linear(4)`, offset fixed at 1e4; 3 seeds): 0.697,
       0.073, 0.298, 3 bodies.
     - **Steps**: at 2000, seed 1, stationary reaches 0.820, log 0.141 (3 holes
       0.730, 0.290); `Linear(4)` 0.890, 0.117 (0.703, 0.472); offset fixed at 1
       0.888, 0.099 (0.706, 0.452). Seed 3 recovers to 0.838 with one body, so its
       poor start is partly slow convergence. One seed each, and `GPWalk` was not
       rerun at 2000. The gate does not state a step count; it should.
     - **3 holes**: no setting tried keeps stationary's scores along with the
       5-hole gain. Best with the gain: per-column 0.699, log 0.449; offset fixed
       at 1 0.685, 0.424. `GPWalk` alone wins here (0.733, 0.054, 0.239).
     - **The bound does not pick the form**, at 5 holes: mean bound -66 for long
       scale (log 0.148), -80 for the fixed offset (0.124), -81 for the `Linear`
       with a trained offset (0.167), -93 for `GPWalk` (0.101), -104 for
       stationary (0.172).
     - **Time**, one job at a time, 12 threads, tracing excluded, 5 holes, in
       s/step: stationary 0.089, `Linear(4)` 0.239, long scale 0.263, fixed offset
       0.230, per-column 0.514, `GPWalk` 1.721.
     **Still to do at this stage**: run long scale, the fixed offset, and both
     together on the node itself, since only the two forms above were compared
     with it. These forms were chosen among about thirty on this one section and
     these seeds, and a seed only changes the start, so rerunning the same gate
     cannot confirm them: state the step count and add a hole layout that no
     form was chosen on. Then correct the docstring on `tapered-gp`, including
     its "settle at a poorer fit". Whether long scale can become a default is
     open: x/20 is a choice for this section's size.
  5. Uncertain inputs: `_conditioned_sums` and the pathwise draw generalized
     to several structures with the taper factor; the moments and the
     ensemble's variance against Monte Carlo, the ensemble within 10% before
     the rescale is relied on. **Gate, the fold** with GP, `Linear`, this
     node, against stage 4 and `GPWalk`, with time per step and the prediction
     cost. Failing keeps the node at certain inputs, refusing the rest.
     **Measured 2026-10-31, on the research prototype, not built here, and the
     experiment was cancelled partway** (9 by 11 inducing grid, 4 of the planned
     six seeds; stationary 0.760, the design 0.853): GP, node 0.747, 1 of 4; GP,
     `Linear(4)`, node 0.620, 0 of 4, 3.75 bodies. Offsets stay at 2.5-31, and in
     the two runs diagnosed the correlation is unchanged by the taper to 0.01:
     the taper is off and the hidden GP makes the domain. A stationary reader on
     the same layers also scores only 0.70 and 0.63, so the deep network may be
     unconverged at 500 steps; this says the gate would fail, not that the node
     cannot work. Cost about `2J`: 5.2 and 11.5 s/step against 0.70 and 1.43 with
     a stationary reader. **The condition "within 10% before the rescale" cannot
     pass**: the unscaled ratio has median 1.65 (1.20-2.20), 1.77 at width 4, none
     within 10%, because the moments are of the mixture at a fixed `K`, not of
     the network; compare the ensemble with the network, or drop the condition.
     The moment formula itself is right (variance to 1e-15), the clamp harmless
     (3.5% of nodes, mean excess 0.0026). A wider `Linear` also meets the
     independent nodes of the item "The conditioned quadrature takes a wide
     `Linear`'s columns as independent". Both the research note and the reading
     here recommend holding this stage until a use appears that a stationary reader or
     `GPWalk` cannot serve; that reverses the decision that uncertain inputs must
     be supported, so **it is the user's**, not settled.
  6. **Gate, Jura** at J = 3, 5 and 7, independent outputs, geoML's warping,
     against plain independent GPs by paired bootstrap on the validation set:
     CRPS and NLPD no worse.
     **Measured 2026-10-31 on the research prototype, six seeds, 500 steps: it
     would fail on CRPS as written.** CRPS/sd against 0.462: J = 3 +0.0019
     [+0.0006, +0.0033], J = 5 +0.0021 [-0.0000, +0.0042], J = 7 +0.0031 [+0.0004,
     +0.0057]; NLPD indistinguishable; 0.28-0.45 s/step against 0.09. At most
     0.7%, and the taper is not the cause: with it off the scores agree to 0.0002.
     So the node brings nothing on Jura. **Open for the user**: whether "no worse"
     allows a margin. Recommended: no, a margin chosen after the result proving
     little; record it as no gain on Jura and describe the node as a soft
     domain, for data that constrain the domain.
  7. Experts: dense, then the slots path, after checking how `train_by_expert`
     treats a taper on a second root. GeoScape trains by Expert wherever a Run
     has Experts, so this is what lets it offer the node.
  8. The skill, the changelog, a section in the manual if a gate earned one.

**Low priority — the selection bank as a kernel: a gated mixture of
anisotropic kernels** (from the Lab review, 2026-12-09; nothing built in
the package). The covariance `k(x, x') = sum_i w_i(x) w_i(x') k_i(x, x')`,
with deterministic weights (a softmax over a few trained fields) and each
`k_i` a stationary kernel with its own range and orientation, is the
covariance of `sum_i w_i(x) f_i(x)` for independent `f_i`. It is the
selection taper above with the weights held certain, and it is positive
definite by construction. It changes the covariance's local shape, where
`GPWalk` and the transforms move the coordinates instead; and it gates the
kernels inside one node, where `GaussianMixture` gates whole nodes'
outputs. The Lab prototypes: `Lab\geoML\Covariance\mixing_weights.py`
(2-D simulation, two anisotropic kernels), `covariance_weights_net.py`,
`Scrap\kernel_neural_net.py` (`NonStationarySum`) and `NonStationary` in
`Scrap\vgp_experimental_layers.py` (none records a result). Pursue it only
as an arm of this item or of LVA as a transform (section 1, *[geostat]*),
against the offset taper and `GPWalk` on the folded vein.

**L — *[geostat]* Locally varying anisotropy, as a transform.** Every
transform is a globally constant ellipsoid, so the package cannot say that
the structure turns. The literature does LVA with graph distances because
kriging has nowhere else to put the orientation; that route is
non-differentiable and its metric is not Euclidean, so the induced
covariance is not positive definite in general. geoML has a better route it
is not using: `StructuralField` already fits an orientation field, so an
`AnisotropyField` transform reading local orientation from it is LVA
end-to-end differentiable, trained by the same ELBO as everything else.
Folded stratigraphy and vein swarms are where kriging visibly fails. Open:
fit the field and freeze it, or train it jointly and risk orientation and
range trading against each other unidentifiably. Measure the frozen version
first — it is also the fallback.

**L — Mixtures of GP nodes for multimodal distributions.** *Partly built:
`latent.GaussianMixture` (0.8.0, experimental) and
`likelihood.LikelihoodMixture` (0.8.6); what is left is under "Open"
below.* Nothing can say
"this field is drawn from one of K regimes": every composition stays
unimodal-Gaussian in the latent, and multimodality can only come from the
warping, which is a global marginal reshaping rather than a spatial
selection. Two gating designs, and the second is the interesting one: a free
spatial gate, or **the gate read from a modelled rock type**, which is the
classic domain-then-grade workflow made joint and *soft*, so domain
uncertainty finally propagates into the grade instead of being frozen by a
hard contour. To settle first: the ELBO of a mixture latent, the simulation
path (draw the gate per realization so realizations are single-regime and
the multimodality lives across the ensemble), and the new kind of edge the
second design needs — a gate reading another variable's latent couples two
likelihood heads, which the network never does today. Gate: a deposit with
genuinely regime-split grades, scored held-out against the hard-domained
workflow; the soft gate must beat the hard cut to earn its complexity.

*Started 2026-09-25 (0.8.0): the free gate is `latent.GaussianMixture`,
internal in the catalogue.* Settled in design: a soft blend per realization,
`y = Σ softmax(w)_k c_k`, no temperature and no hard mode; K weights; the
moments from fixed Sobol points over the weights, taken independent of the
components; a leaf that is not Gaussian trains its continuous likelihood on
the realizations (`gaussian` on every node), a likelihood with no samples
path moment-matching with a warning. Measured
(`docs/benchmarks/gaussian_mixture_gates.py`, 1-D sinusoids):
- *Split at a boundary*: passes, RMSE 0.161 / CRPS 0.043 against one GP's
  0.192 / 0.078, switch at 4.79 against the boundary at 5 — but only with
  components smoother than the jump. On the GP's own root one component
  fits everything (share 1.00). A `BasicGP` has unit prior variance, so
  the node carries its own `amplitude` on the weights (decided 2026-09-25;
  through `Scale` instead, 0.153 / 0.046). It trains to its ceiling of
  100: the switch wants to be a step. Drawn
  (`docs/benchmarks/figures/gaussian_mixture_gate1.png`), the components
  are not "the left regime and the right": one smooth curve follows the
  data left of the boundary and again past 7.5, the other only bridges
  [5, 7].
- *Against the construction in use* (chapter 5's deep GP: the input and
  an inner two-column GP concatenated under an outer GP, root range 2):
  RMSE 0.151 / CRPS 0.049 with the default kernels, 0.162 / 0.052 with the
  chapter's spherical outer kernel. It follows the jump as closely as the
  mixture, a better RMSE than its 0.161, but overshoots it (1.3 against
  1.0 just before, ringing after) inside a band too narrow to cover the
  miss, so the mixture's CRPS (0.043) is the better. Neither is bimodal on
  the crossing curves. The deep GP's bound was still oscillating at 1000
  iterations (step spread 0.34 against the mixture's 0.002). So on this
  gate the mixture's gain over the construction in use is calibration, not
  accuracy — too thin to make the node public on its own.
- *Curves crossing throughout*: fails. The mixture blends the two into
  their mean, no realization near either; the expected log-likelihood
  rewards agreeing with each sample, and the weights never learn to switch
  sample by sample.
- *The training draws are the same every iteration* (`seed=options.seed`
  on every step): the Monte Carlo bound is a fixed-sample average, biased
  rather than noisy (fixed by fresh training draws, the default since
  0.9.3).

Open: the real-deposit gate against hard domains (likely Jura) before the
node is public; Monte Carlo paths for the categorical likelihoods, so a rock-type
leaf that is not Gaussian can train on its realizations; and the gate read
from a rock-type leaf, where the indicator rule (the largest latent) and
the mixture's softmax read one latent through two different links.

**L–XL — Low priority: a Matérn prior through a precision (GMRF/SPDE), for
barriers and non-Euclidean domains** (from the Lab review, 2026-12-09;
nothing built). The Matérn field as the solution of an SPDE on a grid or a
mesh: a sparse precision built from a discrete Laplacian, read through its
eigenpairs or by CG and Lanczos. The Lab prototype,
`Lab\geoML\Variational GP\markov random fields mask.py` (draws only), maps
the Lanczos eigenpairs of a masked grid Laplacian through the Matérn
spectrum `(2 nu / kappa^2 + lambda)^(nu / 2)`. Its point is the mask: the
correlation then **does not cross the excluded ground**. A grade field
confined to its domain, or cut by a dyke or a fault, gets that behaviour
from the geometry alone, with nothing fitted (the barrier model of Bakka
et al., 2019). No kernel in geoML can say this.
- **Non-Euclidean geometries, the sphere first.** On a sphere a Matérn of the
  geodesic distance is positive definite only up to `nu = 1/2` (Gneiting,
  2013), and the chordal distance cuts through the Earth. The SPDE on a
  triangulated sphere gives a valid Matérn-like field for any smoothness
  (Lindgren, Rue and Lindström, 2011). The same construction serves a
  surface of any shape: a fold limb, a fault plane, a vein's own mesh.
  References are cited from memory and still to be checked.
- **What it takes.** A new model, not a node: the prior is a precision on a
  mesh, so the inducing-point machinery, the experts and the pathwise
  realizations do not apply as they are. The gridded port's Kronecker, CG
  and Lanczos code (branch `gridded-gp`) is the nearest base for the grid
  case. A mesh case needs a finite-element Laplacian.
- **Before building.** A design note, and a dataset that needs it. Gate in 2-D:
  a grade field with a barrier, against `ImplicitFaultBlocks` and a domain
  split by hand.

### Likelihoods and noise

**Done — 0.12.3: A categorical's `uncertainty` on a support, as a share
of the support's own prior** (found 2026-12-18 on GeoScape's Assen Block
Set; `docs/support.md`, "A categorical's `uncertainty` falls with the
block's size"; `docs/benchmarks/rock_uncertainty_distance.py`). Every
categorical likelihood reported `sqrt(sum_k p_k var_k * entropy)`, with
`var_k` read as the share of a prior of one that the data leave
unexplained. On a support each sub-block's prior is the variance of its
mean (D6): 0.992, 0.965, 0.903 and 0.758 for blocks of 2.5, 5, 10 and 20 m
on Assen, so far from the data a 20 m block read 0.78 where a 2.5 m one
read 0.89. Built: on a support the entropy is weighed by `s_k = var_k /
(var_k + explained_k)` (`likelihood._unexplained`, the model passing
`supported=True`), in all six categorical likelihoods; `variance` is
stored as it is. The two forms the item weighed were settled by measuring
Run 10 at points: there `var + explained` is one plus the spread of the
mean over the uncertain input (median 1.004, up to 1.11 near the data),
which is uncertainty, so at a point the share stays `var`; on a support
`_supported` makes `var + explained` the diagonal of `k_pq` exactly, so the
ratio *is* the prior handed over, with nothing to plumb. Gate:
`test_support_uncertainty.py`, far ground reading one uncertainty on points
and on blocks of 5 and 60 m within 0.01. On Assen, Run 10's Block Set predicted
again: beyond 60 m every size reads 0.888-0.898 (0.776-0.892 before), and
the all-size median rises to the last bin (0.888, 0.898, 0.898 at 60-80,
80-160 m; it fell to 0.782 before), the entropy and the variance
identical to the stored columns to the bit.
*Measured and rejected, 2026-12-18*: dividing by a fixed ceiling per
block size (the variance of the block's mean with no data, the four
numbers above) instead of `var + explained`. On Assen it reads the same
as the ratio -- block by block a median difference of 0.000, 98% within
-0.012 to +0.008, at most 0.076 -- because the walk there is mild; but
near the data the walk moves a support's own prior off the ceiling by
about ±2%, and where it raises it the weight passes one: 128 of 600
sampled 10 m blocks, 1 511 blocks in all, read an uncertainty above
`sqrt(entropy)`, which the ratio cannot. A ceiling would also need its
own computation (the kernel averaged over the support's point pairs, per
category's GP, and with the walk left out), where the ratio uses two
numbers the likelihood already receives.

**S — A block's category probabilities are those of its sub-blocks' mean
latent** (left open by the item above). The probabilities read the
sub-block-mean moments too, so they are the probability of the mean latent
rather than the expected share of the sub-block. Within 10 m of a sample
the 20 m blocks' entropy is 0.42 against 0.52 at their sub-block centres,
and far away the two agree (0.807 / 0.802). Measure whether a refined
set's contacts or shares move before deciding it matters.

**S — The nugget cost a few percent on a real model** (from stage 17 of
`docs/support.md`, 10 December 2026; internal, the scores are not in the
repository). Zn on one Macpass deposit, 80% of the holes trained, every
arm scored on the same held-out raw samples: raw intervals at points and
at their supports tie, composites to one length are behind both, and a
nugget beside the supports, at either range tried (0.5 m, 2 m), costs 3 to
10% of rmse and 5 to 7% of CRPS against the supports alone -- one split,
whose models all score below the mean, so within reach of its own noise;
only the 2 m arm's bias, twice the others', stands out. The nugget took
most of the short-scale variance and left the error at a tenth of it,
which is expected of assays. The pair of nugget draws training reads a
support through was checked against the exact interval mean with the
trained parameters and agrees to 1%. Worth a cross-validation over folds
of holes, and a censored likelihood for the tenth of the assays at the
detection limit, before saying more.

**L — `LithologicalControl`: the logged rock type as an observation of the
population** (requested 2026-10-31; proposed, nothing measured yet). Reading
a rock type and a `LikelihoodMixture`'s shares off one latent node ties the
*field*, and the effect is weak. Given the share columns `g`, the rock `c` and
the population are independent:
`log p(c | g) + log Σ_k π_k(g) exp(t_k)`, with `t_k` population k's expected
log-density of the metals. The rock reaches a row's population only by moving
`g`, and three things blunt that. A row's log-odds of population is
`Δlog π + Δt`, and `Δt` likely dominates at an assayed row: in-sample agreement
with `Code_Simple` above is 0.94 in every arm, including the one that never
sees the rock. The mixture's own `amplitude` and `bias` let the shares' contact
sit away from the rock's. And one field has several read-outs: a separate
probit per column in training, `probability`, the largest column in a
realization, a scaled softmax in the shares. With the rock on every logged
interval, the rock's own call has recall 0.219 on Tom East and the shares
0.555, off the same columns.

This class ties the *label*: one likelihood over both variables, with a trained
`P(c | k)`, populations by rock categories, and per row

`log Σ_k π_k(g) · P(c | k) · exp(t_k)`

`exp(t_k)` dropping out where a row has no assay and `P(c | k)` where it has
no log. The rock then sits in the same sum as the metals, so it decides
ambiguous rows' population directly, and through them each population's noise
and warping. The rock's probability is `Σ_k E[π_k] P(c | k)` and its
realizations come from the `population` store, so there is one contact.
`amplitude` and `bias` stay and can no longer separate the two. An identity
`P(c | k)` would be hard domains, forcing the rows where the log and the assay
disagree (6% on Tom East) into the wrong population; trained, it absorbs them
and reports how often they disagree. The number of populations need not match
the number of categories.

What it asks for:
- **One likelihood reading two variables.** `_data_log_lik` gives each
  likelihood its own variable and adds the results, and a sum inside a log does
  not split that way. How a likelihood is named against two variables, and how
  `predict` writes both, is the first design question; `update`,
  `cross_validate`, `predict_measurements` and the catalogue all follow from it.
- **Contact rows.** `is_boundary` needs a term; `log π_a + log π_b`, which
  peaks at equal shares, is the natural candidate.
- **The start.** `P(c | k)` starts from the clustering's overlap with the log,
  or the population labels can switch.

**Check before building**, on Tom East's tied arm: count the rows whose
`responsibilities` change population with and without the rock. If almost none
do, the assay decides the populations, and the class would change mainly the
rock-only rows and the rock's contact, not the grades.

**Gates**, against the tied and the metals-alone arms above, out of fold by
hole: CRPS per metal; balanced accuracy of the rock on every logged interval;
and the rock's probabilities against their own frequency, since the indicator
they replace overstates its confidence (0.10.0: stated 0.821, right 0.680 on
chapter 16). The rock type is barely predictable between holes on Tom East, so
a large CRPS gain is not to be expected. The rock's scores in the tables above
were taken before 0.10.0, when `predict` read a density; on chapters 6 and 16
the fix moved under 1% of the grid's labels, and its effect on Tom East has not
been measured.

**S — Start a heavy-tailed noise under a log-like warping on the side
with a finite mean** (requested 2026-10-15, after a GeoScape mixture that
would not show its two populations; the warning it also asked for was
built in 0.9.3, `_warn_log_tail`). `EpsilonInsensitive` trains its epsilon to
zero and is a Laplace; pushed back through a log-like link (`Log`,
`CenteredLogRatio`, `BoxCox` near zero) its exponential has a finite mean
only where the noise rate exceeds the spread it is scaled by, the pole the
Jura metals sat at (`2·sigma_log/c = 1` for the second moment, half that
for the first). Measured on the Macpass assays (record 6ba2eb70, a
`LikelihoodMixture` of two `EpsilonInsensitive` populations over
`CenteredLogRatio(4) → PCA(4, 3)`, 120 epochs of `train_by_expert`): the
waste population's clr spread is 1.86 on its first axis and the rate
starts at 1, so its integrated ground value read 1.67 % Zn against a
centre of 0.04 %, came down only as the rate climbed (2.6 by epoch 120),
and the ground simulations reached the data's low-Pb mode at 0.011 against
the data's 0.100. The same network with Gaussian populations: 0.040, the
measurement draws at exactly the data's 0.100, the waste population's Zn
0.20 % against 0.33 % -- at a bound 345 nats lower, as on Jura. What is
left: `initialize` setting the noise rate from the spread the warping
leaves (above `sigma` for a finite mean, `2·sigma` for a finite variance),
so training never passes through the explosive region. It changes the
starting point of every such model, so measure it on Jura and the Macpass
record before making it the default.
Initialization of the mixture itself was ruled out on the way: its
clustering put population 0 at waste (0.04 % Zn) and population 1 at ore
(8.8 % Zn), and they stayed apart throughout.

**L — A likelihood subsystem** (raised 2026-10-01, deferred). Likelihoods
composed as warpings are chained: a small protocol every component
implements (the latent columns it reads, its log density in data space at
quadrature nodes or realizations, its back-transform with the noise
integrated out, a measurement draw, `initialize`) and combinators over it --
the mixture above, today's `Mixture` as a configuration of it, and
**physics-driven likelihoods** whose mean is a known function of several
latent columns (a forward model), trained on realizations through the path
non-Gaussian leaves use. To settle when taken up: the protocol, the naming
of the family (`Mixture` against `LikelihoodMixture`), and a first forward
model.

**L–XL — Geophysics as observations: a support with any weights** (filed
2026-12-18 from a feature survey; nothing built). A gravity or magnetic
reading is a weighted integral of a property field (density,
susceptibility) under a forward kernel that falls off with distance from
the station. `set_support` already scores a row as a weighted average of
the field over its points, which is the same thing with three differences:
its weights must be non-negative and sum to one (it refuses otherwise), and
a support is a sample's few dozen points, where a station sees the whole
volume. Lifting those would train one density field on drillhole densities
and gravity stations together, the stations constraining the ground
between the holes.
- **What it takes.** Weights of any sign and sum on a row; the covariance
  between a reading and the inducing points, `∫ w(x) k(x, Z) dx`, by
  quadrature on a mesh far coarser than the volume (the kernel is smooth at
  a station's distance); a forward kernel per method (a prism's vertical
  attraction first, closed form); the reading's own noise and a regional
  trend (a `Bias` or `Linear` node). The reading is linear in the field only
  before the warping: under a nonlinear warping it is a nonlinear
  functional, which is the likelihood subsystem's "physics-driven
  likelihoods" above, trained on realizations.
- **To settle.** Memory, since a station's support is the volume: whether a
  reading rides the inducing points alone (its covariance with `Z` and
  nothing per point), and what experts mean when every expert sees every
  station. And the data: a gravity survey with logged densities over the
  same ground.
- **Gate.** 2-D synthetic: a dense body, its gravity profile and three
  holes; the joint model against the holes alone, scored on the body's
  volume and position against the truth.
- **Prior art** (abstracts read in a web survey, the papers to be read
  before building): Reid et al., Bayesian joint inversions for the
  exploration of earth resources (IJCAI 2013), gravity and drillholes on a
  South Australian dataset; GeoBO (JOSS 2020, arXiv 2010.05386), GP kernels
  jointly inverting magnetics and gravity into 3-D properties under
  drillhole constraints.

**M — Count likelihoods: Poisson and negative binomial, over a support**
(filed 2026-12-18 from a feature survey; nothing built). No likelihood
takes counts. The first use is fracture frequency: the count logged on an
interval is a Poisson draw whose mean is the intensity integrated along it,
and since 0.11.0 a support scores a row as the average of its points in
data units -- the intensity `exp(f)` averaged over the interval, times its
length, is the expected count. Grain counts (the grain items under
"Compositions and censoring") are a second use; a log-Gaussian Cox process
for point patterns (deposit occurrences, epicentres) is the same likelihood
with the domain as one row's support.
- **What it takes.** `Poisson` and `NegativeBinomial` on the samples path
  (`_MONTE_CARLO`, the mean being nonlinear in the field over a support),
  an exposure (the interval's length), `integrated_backward` reporting the
  intensity, and `measurement_samples` drawing a count. A Cox process also
  needs a quadrature grid over the domain as a support, which meets the
  geophysics item's memory question.
- **To settle.** Whether the exposure is a metadata column (`LENGTH`, which
  every drillhole conversion carries) or the support's extent; what a
  block's prediction reports (the intensity, or the block's expected
  count). RQD is a share, not a count, and stays out.
- **Gate.** Counts drawn from a known intensity along synthetic holes: the
  intensity recovered between the holes, and coverage of held-out counts.
- **Prior art** (abstracts only): Lloyd et al. (arXiv 1411.0254), variational
  inference for GP-modulated Poisson processes on inducing points; John and
  Hensman (arXiv 1804.01016), Cox processes with variational Fourier
  features.

**M — Categorical sharpness inversely proportional to class abundance**
(requested 2026-11-14; nothing built or measured). `sharpness` is one
integer today, multiplying every row's log-density alike
(`CategoricalGaussianIndicator.log_lik`, inherited by
`HierarchicalGaussianIndicator`; `OrderedGaussianIndicator` and `Bernoulli`
have their own), so a rare rock type carries a few rows' worth of the bound
beside the dominant one, and the model can over-call the dominant category
-- which `proportions` is the figure for. The idea is to weight a row by its
class's rarity: a category's sharpness proportional to one over its share
of the data. Open before building: the shares declustered or by count
(the container's `"declustering"` column is there); the weights normalized
so the mean row weight stays the current sharpness, so the bound's balance
against the KL does not move; read once at `initialize` and held fixed, or
an argument the user sets per category; and the price, since weighting
rows by class is a change of the class priors -- the probabilities stop
being calibrated against the data's own shares and lean toward the rare
categories, which `bias=True` would partly absorb. Off by default and an
argument rather than a parameter, so a save replays it and older saves
open. Measure on chapter 6, chapter 16 and Tom East's rock types against
the plain likelihood: `proportions` and `reliability` for the shares and
the calibration, per-category recall, and the log and Brier scores out of
fold, which say whether the rare categories are found or only over-called.
A proposal from 2026-12-16, left here by the user on 2026-12-17 with its
two questions open (all of the family or `CategoryMapIndicator` first; the
lean toward rare categories accepted, or the probabilities recalibrated
after as `p_k ∝ p̃_k · π_k^τ`, which mends `probability` and not the
realizations): `class_weights=None | "balanced" | array`, category k
weighted `∝ π_k^(−τ)` with `τ ∈ [0, 1]` a temper, normalized so
`Σ_k π_k w_k = 1`; `CategoryMapIndicator` takes it as is, its data term
being `Σ_k y_k log p_k` per row with the declustered `proportions` already
held from `initialize`, mass fractions included, and its Dirichlet share
anchor kept on the true proportions so the shares away from the data stay
honest. Focal loss was considered and rejected: it is not a proper scoring
rule, and the probabilities would stop meaning anything. Try `τ` at 0.5
and 1.

**M — Whether box rules predict better held out** (filed 2026-12-18 with
the box-rule builder, 0.12.3). The builder now writes box rules: a category
the graph needs twice takes two intervals, its share split between them by
a trained softmax (`train_split`, the default), and under
`shares="equal"` every category takes one in N far from the data.
On Assen's Run 9 rock branch (six categories; rule `Limestone | Calcitic
Hematite | Hematite | (BIF | Diabase | Calcitic Hematite | Shale)`, one
repeat, two latents; one seed, 50 epochs of `train_by_expert`, the
scratchpad scripts `run9_maps.py`/`run9_cv.py`) against the simplex maps:

| map | in-sample acc. / log | held-out acc. / log / Brier |
|---|---|---|
| trained simplex (Run 9's) | 0.763 / -0.615 | 0.493 / -1.435 / 0.676 |
| fixed simplex, 1/6 each | 0.888 / -0.590 | 0.489 / -1.516 / 0.725 |
| fixed simplex, data shares | 0.742 / -0.692 | 0.425 / -1.634 / 0.744 |
| box rule, 1/6 each, equal split | 0.786 / -0.872 | 0.382 / -1.507 / 0.740 |
| box rule, 1/6 each, trained split | 0.805 / -0.873 | 0.393 / -1.506 / 0.741 |

Held out by hole (five folds over 13 holes, 807 samples pooled) no map
predicts Limestone or Shale; the box rule all but never calls Calcitic
Hematite (27.6% of the data; recall 0.00 equal, 0.04 trained), whose 1/6
is cut into two bands, and calls Diabase at 31-40% against 11%. In-sample
it finds BIF, Limestone and Shale (recall 0.92, 1.00, 0.96 trained) but
Calcitic Hematite falls to 0.40-0.46. Training the split moved little.
Open: whether the rule should repeat a rarer category where the graph
allows (the builder repeats Calcitic Hematite whatever the proportions:
no rule of one repeat and two latents avoids it); a share for a repeated
category larger than one in N, its copies each taking one in N; more
seeds and the full network with assays before any conclusion about the
box rule held out, where 13 holes leave the rare categories in one or
two folds; and whether the builder should prefer more latents among rules
with as many repeats, where it takes the fewest: the research pilot fitted
the star with two latents far better than with one (lpd -0.244 against
-0.406; the note's step-5 smoke subsection), one section, one start. The
event order (`category_map(order=)`) only breaks ties, so it cannot nest a
vein whose contacts a line already meets (V-A-B-C is the line `C | B | A |
V`, not `(A | V) | A | B | C`); an order that outranks the line would be a
choice to make there too.

### Compositions and censoring

**M — The latent score of a compositional warping counts the direction
the back-map discards.** `log_lik` scores the D-dimensional Gaussian at the
warped row. For isotropic noise that splits into the density on the plane
`1'v = 0` times a one-dimensional Gaussian along `1`, which the output never
sees. For clr rows (`1'z = 0`) the extra factor rewards `1'f = 0` and adds
one more `-0.5 log(2 pi sigma²)`; with `1'f` fitted to 0 the noise variance
that maximizes it is `(D - 1)/D` of the variance on the plane (0.80 at
D = 5). For `ScaledSimplex` the extra factor makes the redundant latent
direction fit `sum(x/m)`, a quantity the back-map throws away. Not measured
on a trained geoML model; the check is to score both warpings with the
along-`1` component removed and compare fitted noise and CRPS.

**M — A learnable, spatially variable `m(s)`.** Feasible in geoML (user,
2026-11-13). What it changes: the compensation rule becomes local,
`s_j = m_j(s)/(1 - m_i(s))`, and equals the log-ratio rule where
`m(s) = x(s)`; `m(s)` acts as the composition's trend and `zeta` as a
multiplicative residual, with noise on part *j* scaled by `m_j(s)`.
`-sum(log m)` now enters the fit, which is right (the `-log D` above is
the only constant missing). Under the current likelihood a part that is
zero in a row contributes `log N(0; f_j, sigma²) - log m_j`, unbounded as
`m_j -> 0` (+9.2 nats from `1e-4` to `1e-8`). Under the censored
likelihood of the Box–Cox item the same row converges (−1.246), and the
Fenchel–Young loss is finite at zeros too, so either removes the
obstacle. Still open: `m(s)` and the GP's own mean both carry a trend, so
one of them has to be held smooth or low-rank.

**M — Other noise families and a further warping under the censored
likelihood.** The censored likelihood only needs each part's latent
density and distribution function. So Laplace or Student-t noise fit in,
as does a monotone `ψ_k` applied to `w` (e.g. a sinh-arcsinh to normalise
it). A positive part then contributes `f((ψ(w) - η)/σ) ψ'(w)/σ`, and a zero
contributes `F((ψ(τ - 1/α) - η)/σ)`. The `τ` integral loses its closed form
but stays one-dimensional. Its grid has to reach the noise family's 1e-10
quantile: a ±12 s.d. grid lost 40% of a rare vertex probability under t4.
`ψ` must be fitted inside this likelihood, not to the marginal of
`forward(x)`, because there every zero sits at the atom `-1/α`. A non-linear
`ψ` also breaks the exact shift invariance, so all `D` latent means become
(weakly) identified. Checked against Monte Carlo for Laplace,
Gauss + sinh-arcsinh and t4 + sinh-arcsinh (|z| < 2.1); the generic code
matches the closed form to 9e-7.

**Reference — Prior art for the censored likelihood, and the grain-count
law as its α = 0 member** (2026-11-19): in `docs/censoring-and-em.md`,
*Prior art and the grain-count law*. Cite it before any docstring or paper
describes the likelihood as new.

**M — `CensoredSimplex`'s measurement samples are zero far more often than
the data** (found 2026-12-14 by E8, `docs/censoring-and-em.md`). On one
deposit, the assays hold no exact zero. The realizations of the ground are
zero in at most 1.4% of draws per oxide, but the measurement samples of
`predict_measurements` are exactly zero 13-50% of the time, SiO2 included,
which is never censored. The noise is added in the warped space, and the
simplex's way back sets any part pushed under its threshold to zero. That
zero mass is nearly all of the share predicted below a limit, 22-56% per
fold against 1-23% observed, under every treatment of the limits, and it
enters every oxide's CRPS.
*To check first:* whether the likelihood prices the zeros it predicts --
a row with no zero should score the probability that the noise makes none
-- and why the trained noise is this wide. Then compare with a noise added
before the way back, or one bounded so that a positive part stays
positive. *Gate:* E8's held-out share below the limit and each oxide's
CRPS, against the share of zeros in the measurement samples and in the
data.

**M — An assayed part measured with error, so a closed row's limits can
hold** (filed 2026-12-14, from the contradicted rows of 0.12.0).
`CensoredSimplex` takes every assayed part as exact, so the unseen parts of
a closed row must share exactly what the others leave. A detection limit
can rule that out -- a lone censored part is the number held itself, and
parts below limits summing to no more than what is left cannot hold it --
and since 0.12.0 such rows' censored parts are read as not assayed, with a
warning to curate the data. The principled reading lets the assayed parts
carry their own error, so the remainder is uncertain and every limit can
be on its side. That changes the likelihood: the row's closure becomes a
soft constraint, and the shift integral gains the assayed parts' error.
*Gate:* on rows built to contradict their limits, the limits' information
recovered against reading them as not assayed, and nothing moved on rows
that do not.

*Bridges to the grain-count law* (2026-11-14). These compare the items above
with the research project "ToS-CoDA-nugget" (`report/main.tex`, Section 10
there; Section 9 of `scaled_simplex_entmax.tex` here). Checks:
`verification/bridge_tos.py` here and `verification/censored_latent.py` there.

**M — Per-part latent noise from grains, and what the "assay" term
holds.** By the delta method, the latent variance of part *k* equals the
relative variance of its amount at every α. That is 1/n for n expected
grains (Poisson check, within 3% at n = 5). At α = 0 the exact values are the
trigamma, and the digamma minus `log n` for the mean shift: the grain
report's log-ratio nugget and support bias. So the noise of the volume item
above splits as
`σ_k²(v) ≈ σ_assay² + 1/(a_k N_f(V)) + v_grain,k/(m_k v)`: assay error,
heterogeneity between facies pieces (gamma shape `a_k`, averaged over the
`N_f(V)` pieces a sample crosses), and grain sampling. The constant fitted
as "assay error" may hold piece heterogeneity, which is *not* constant
across supports. One σ per part is required, not optional: no single
concentration fits all parts unless all grains are equal (grain report,
Prop. 2). The sum is a delta-method approximation and is unconfirmed as a whole.

**M — Where the censored Gaussian latent stops working: sampling zeros.**
With the matrix pinning `τ`, a trace part is zero with probability
`Φ(-1/(α cv_k))` under a censored Gaussian latent, and `e^-n` (or the
negative binomial `(1 + n/a)^-a`) under the grain law. At n = 1: 0.37
against 0.16 (α = 1) or 0.023 (α = 0.5). The tails differ in rate
(`exp(-n/(2α²))` against `e^-n`), and with heterogeneity the censored model
levels off at `Φ(-√a/α)` = 0.013 (α = 1) at any support. Below about five
grains per sample, zeros are sampling zeros, and only the discrete grain
law is right about them. `ScaledSimplex` and its Box–Cox family fit the
matrix and the major parts. Also: the Box–Cox power that removes the skew of
a gamma amount is 0.28–0.333 (n = 1 to 300), the Wilson–Hilferty cube root.
On grain-dominated data a fitted α near 1/3 may reflect sampling noise
rather than how the parts compensate each other; a separate `ψ` warping
would separate the two.

**M — Proposals shared with the grain report (unconfirmed).**
- *Detection limits inside the censored likelihood:* with the rest of the
  composition unassayed, an assay below detection is the two-missing-parts
  case, with the hidden part bounded by `t_k`. An exact zero is `t_k → 0`.
  It is the compositional form of the Tobit likelihood (Done). *Built for 0.12.0
  on both routes; on one deposit it earned nothing held out (E8).*
- *Blocks larger than the range:* one latent mean and one variance per
  sample leave systematic error (here 0.008–0.015; the grain report's
  25 m blocks lose 0.02–0.04 g/t to point averaging). Averaged point
  marginals are overconfident. Joint posterior draws of the sub-block
  latents, each pushed through the back-map and then averaged, could keep
  both the shape and the uncertainty.
- *`m(ℓ)` from facies:* `m(ℓ) = Σ_c u_c(ℓ) m_c`, with `u_c` from Gaussian
  indicators (as in the grain report's inference). This gives the learnable
  scale a few global parameters and settles the trend identifiability noted
  in the `m(s)` item.

### Refinement

**M — Refinement cuts unsampled ground wherever the background sits on a
cut-off** (found 2026-10-27, on a GeoScape Run; *the coherence rule for
`divided` is built, the share bias is what is left*). GeoScape's Run 12 -- a
`GPWalk` network, a `LikelihoodMixture` of two populations over Ag, Pb and
Zn with `shares="latent"` beside a rock type, 32 experts -- refined a 20 m
block set to three levels, every variable voting (`split_on` unset): the
rock contact, and Ag at 100/200/300 ppm, Pb and Zn at 5/10/15 %. Pass 1
cut 21405 of 22724 blocks, and the run was stopped seven hours in, its
third prediction's first group about a million blocks at 68 ms a block.
Read off the first prediction (`C:\Users\Public\segv\why94.py`):
- **What marks the blocks.** 93% of them by any decision, 98% beyond 100 m
  of a sample and 61% within 20 m. The rock contact marks 10.5% within
  20 m and none past 50 m, Ag next to nothing; **Zn @ 10 marks 79% of the
  blocks beyond 50 m, Zn @ 15 half of them, Pb @ 5 57%**. A block is
  divided where its sub-blocks' prediction straddles a cut-off, and far
  from the data the prediction sits on these three: Zn 11.2 % (5-95 %:
  7.6-15.6), Pb 3.9 % (2.9-5.4), against 3.5 % and 1.6 % within 20 m.
- **Why the background is high.** The populations are a barren one (Zn
  0.03 %) and a mineralized one (Zn 12.5 % near the data). Near the data
  the shares are the samples', 72 % barren; far from them they return to
  the mixture's trained `bias`, **59 % mineralized**, and the mineralized
  population's own mean rises with the latent variance (Zn 12.5 -> 19.2 %).
  Not the mean alone: the realizations' median Zn is 8.4 % far and 0.8 %
  near. The data's own median is 2.0 %, mean 4.6 %. Whether a bias that
  calls unsampled ground mineralized is what the fit should say (drilling
  aimed at ore, no declustering in the share's start, the bias weakly
  identified where the shares' GP explains the data) is open.
- **What to do**, in order of cost: GeoScape names `split_on` (the rock
  type alone here, or the metals at the cut-offs that matter), which is
  what `needs_splitting`'s docstring advises for a polymetallic deposit;
  `refine(where=)` with `assign_from_data` keeps unsampled ground out of
  the passes altogether (it is then not predicted either); in geoML, a
  criterion that leaves a block whose cut-off the model cannot place --
  the mean's contour through ground where the variance is the prior's
  buys no surface, the argument 0.8.5 made against judging realizations
  -- needs a measure of "cannot place" (the explained share of the
  variance, the proportion's distance from a half) and a gate on a model
  with a real contact. And the share bias above, as a question of its own.
  **Built 2026-10-29 (0.9.12)** -- the criterion is the realizations'
  coherence (`likelihood._coherence`, the share of the variation inside a
  block they hold in common), at least max(0.2, a Beta noise floor):
  Run 12's far blocks marked 0% at 25 and 200 realizations, every block
  the old rule marked on four known fields still marked
  (`docs/benchmarks/split_coherence.py`). The share bias stays open.

---

## 2. Fitting and initialization

The theme is measured rather than assumed: **training does not leave the
basin it starts in**, so where a start can be computed rather than guessed,
it should be.

**M — The bound prefers a basin that covers 0.7 of a 90% interval**
(from stage 9 of `docs/support.md`, 2026-12-08). On the support gate's
grade (`BoxCox -> ZScore`, a Gaussian noise, 80 inducing points), training
past 500 iterations settles where the ZScore's scale is small -- the
smooth field's variance a third of the truth -- and the blocks' 90%
interval covers 0.65 to 0.74, with or without supports and a nugget (the
points arm falls from 0.86 to 0.71 between 500 and 2000 iterations).
Started from a narrow measurement error, the same model lands where the
scale is right, covers 0.85 to 0.89 and scores better on two seeds of
three, at a bound 22 to 33 nats lower. Untried: whether the ZScore's
scale and the GP's unit prior variance trade along a ridge of their own
(an amplitude on the GP, the scale fixed at its start), and whether it
shows outside this synthetic ground.

**L — A conjugate trainer for shallow single-expert networks** (requested
2026-10-26). One expert, and the variational parameters leave training:
what made the natural-gradient step fail for the experts (Settled by
measurement, 2026-10-09) was the blend, which is not conjugate, and a
single expert has none. The user's proposal: site updates, conjugate
gradients and gradient-free training together; the parts, as assessed:
- **q eliminated.** Under a Gaussian likelihood (its warping fixed for the
  solve) the optimal q(u) is closed form -- Titsias's collapsed bound --
  and nothing is trained but the hyperparameters. Under any other
  likelihood with a per-datum expected log-likelihood (the indicators,
  Laplace, Huber, the mixtures), CVI site updates, conjugate-shaped once
  there is no blend: tens of iterations at steps near 1 where the
  likelihood is log-concave, damped where it is not (`LikelihoodMixture`).
  Their per-datum derivatives in the marginal mean and variance come from
  autodiff of `log_lik`, with no tape through a Cholesky.
- **Operation nodes stay conjugate.** `Add`, `Linear` and
  `LinearCombination` over GP nodes keep the model jointly Gaussian, so q
  is joint over every node's inducing values -- a block system, still
  closed -- which covers LMC-style models.
- **Out of reach.** Deep networks: a GP reading another's uncertain output
  (`GPWalk`, concatenation) has no conjugate update for the hidden layer,
  the expected kernel coupling it nonlinearly; `Multiply` and
  `GaussianMixture` leaves are not Gaussian. They keep the current
  machinery, so this is a second trainer, not a replacement.
- **Size.** Dense Cholesky takes one expert to about 1-2e4 inducing
  points: GeoScape's 6605 points in seconds, 2e4 in tens of seconds and
  3.2 GB; the data side, `sum K_uf D^-1 K_fu`, accumulates over row
  batches, so N is not the limit. Conjugate gradients only help past that,
  and only matrix-free (the kernel recomputed per product, memory O(m)),
  since an unstructured K has no fast product the way a grid has; its
  conditioning (up to 1e9 recorded) calls for a preconditioner (pivoted
  Cholesky), and the bound's log-determinant then comes from stochastic
  Lanczos, a noisy objective that also weakens the reproducibility
  contract. Cholesky first.
- **The hyperparameters.** Once q is eliminated the bound is a
  deterministic, smooth function of them, whose gradient through a
  Cholesky is cheap and holds no variational parameters on the tape:
  L-BFGS first, as SGPR does. Bayesian optimization earns its place where
  gradients are gone (with CG) or the objective is multimodal, and scales
  poorly past about 20 dimensions -- a shallow Jura LMC already has 30+
  (ranges per node and dimension, warping links, noise, `Linear`
  weights). It will not find better optima: the bound was measured
  unimodal along the range on Jura and flat on Walker (Settled by
  measurement, 2026-09-03), so its value is speed and robustness. The MAP
  priors join either objective as they are.
- **What it ends, if it holds:** the experts' slots, weight sweeps and
  late rise, and the optimizer's decaying clock (the next item), for every
  model it covers. It agrees with the measurement that fewer, larger
  experts scored better than many small ones at a fixed total of inducing
  points.
- **Steps and gates**:
  1. A prototype `train_conjugate` for shallow single-expert networks:
     the collapsed q under Gaussian likelihoods, CVI otherwise, L-BFGS on
     the hyperparameters; BO as a second arm on the same objective.
  2. Against `train_full` and `train_by_expert` on Walker, Jura, Tom East
     and GeoScape's shallow Macpass network (the 2026-10-25 Run's, one
     expert of its 6605 points): wall time to equal held-out scores
     (rmse, CRPS, goodness), peak memory, the spread over seeds. It goes
     on only if it wins time or memory at equal scores.
  3. Only if the single expert holds at Macpass's size: matrix-free CG for
     larger m, with BO there, since CG takes the gradients away.
  4. A deep node met by the trainer refuses with a message, or falls back
     to the gradient path for the non-conjugate part -- decided at step 1.
  5. The catalogue (`fit.train` lists the trainers GeoScape offers),
     persistence (nothing new in a save if q is recomputed from the data
     and the hyperparameters on load -- decide), progress (an evaluation
     or an iteration as the unit) and the reproducibility page.

**M — The optimizer's defaults, measured** (requested 2026-10-15). Every
trainer builds the same optimizer -- Adam with AMSGrad at 1e-2, decaying
0.999 a step (`ExponentialDecay(1e-2, 1, 0.999)`, written out in each
model's constructor, `set_learning_rate` and the by-expert state in
`models.py`) -- and none of those numbers was ever chosen by measurement.
The decay is a clock: at 0.999 a step the rate is at 37% after 1 000 steps
and 5% after 3 000, so how far a model can travel depends on how many steps
its trainer takes, which `train_by_expert` already ran into (item 3 under
the batched experts, the experts' clocks against the shared parameters').
The experiments: the starting rate and the decay (including none, and a
decay per epoch rather than per step), AMSGrad on and off, and other
optimizers -- Nadam first, then plain Adam, AdamW and whatever else is
cheap to try -- each on `train_full`, `train_svi` and `train_by_expert`,
on Walker, Jura and a 3-D case at several seeds. Score on held-out data
(rmse, CRPS, goodness) and on the bound reached for a given wall time,
with `training_tolerance` stopping both arms, since a faster optimizer
that stops earlier is the point. A new default changes how every re-run
script trains, so it goes in the changelog, and the old settings should
stay reachable: today `set_learning_rate` takes a rate only, so the
outcome may also be an option for the decay and the optimizer.

**S–M — Adam's memory of the first steps strands the ranges** (found
2026-12-25, refitting the data of the video series' simulation episode under
1.0.0). A bound that has all but stopped rising is not at its optimum: the
ranges run long in the first few hundred steps, while the variational state
is still far off, and then hardly come back. Bears on the item above, and
gives it a case with a known answer.
- **The case.** 90 samples of a 100 × 60 m synthetic section, an exponential
  field of range 35 m, `BoxCox -> ZScore`, `Isotropic(30)` under one
  `BasicGP`, inducing points at the data, one expert. The exact GP's
  marginal likelihood, its warping trained too, peaks near 27 m and is flat:
  3.3 nats lower at 120 m.
- **Measured** (one data set, one seed; `train_full` in calls of 100, stopped
  at 1200 to 1700 iterations, by a cap or when a call gains under 0.1). Ranges are the
  transform's times the node's; coverage is of the ground on a 1 m grid:

  | optimizer | bound | ranges (m) | 90% coverage |
  |---|---|---|---|
  | as shipped (AMSGrad, `beta_2` 0.999, decay 0.999) | -164.25 | 143 × 105 | 0.82 |
  | no AMSGrad | -163.64 | 121 × 90 | 0.85 |
  | no decay | -162.48 | 76 × 59 | 0.86 |
  | neither | -161.28 | 44 × 34 | 0.89 |
  | no AMSGrad, `beta_2` 0.99, decay kept | -160.38 | 28 × 22 | 0.91 |
  | as shipped, `set_learning_rate(0.01)` after 1000 | -160.31 | 27 × 22 | 0.92 |

  The last row leaves 175 × 125 m and arrives within 300 iterations.
  Holding the ranges for the first 1000 iterations and resetting on release
  gives the same model, from starts of 30 and of 80 m, so the reset does the
  work and not the holding. 0.9.5 trains the same path as 1.0.0.
- **Reading.** Not a second basin: every arm is on its way to the same
  optimum. The large gradients of the first steps stay in Adam's second
  moment for about `1 / (1 - beta_2)` steps, and in AMSGrad's maximum for
  good, so later steps are short whatever the rate. The 2026-09-03 profiles
  (Jura, Walker) found Adam on the optimum, so it does not show everywhere;
  few samples and a flat likelihood are the suspects.
- **To do.** Add `beta_2` and a reset part-way to the arms of the item above,
  on Walker, Jura and a 3-D case at several seeds, by held-out scores: a
  shorter memory may cost stability under `train_svi` and
  `train_by_expert`, not tried here. Until then the workaround is
  `set_learning_rate(0.01)` once the bound flattens, then training on.
- **Beside it.** Training with a parameter fixed, then `unfix()` and training
  again, raises Keras's "Unknown variable" from the optimizer unless
  `set_learning_rate` is called between. It should start the state it lacks,
  or say so in geoML's words.
- **The same data under several experts.** On a 2 m lattice plus the data
  (1840 inducing points, 11 experts), the default `"coverage"` weights of
  0.10.6 trained ranges of 166 × 186 m where `"variance"` trained 20 × 16
  (bounds -173.84 and -169.80, coverage 0.76 and 0.88; both stopped when 100
  iterations gained under 0.5). Not separated: how much of it is the weights
  and how much the memory above.

**M — Conditioning a trained model on new data without retraining it**
(filed 2026-12-18 from a feature survey; nothing built). Grade control
drills blast holes bench by bench, and each bench's assays should update
the model for the benches below without a retrain. The pieces exist inside
`cross_validate`: `_set_data` swaps rows in, the parameters are held,
`_fresh_variational_state` and a short refit fit the variational state.
What is missing is the public door and the realizations: a call that adds
rows to a trained model, refits only what has to move, and updates a
target's stored realizations -- by Matheron's update (`_update_parts`) where
the likelihood is Gaussian, by predicting again elsewhere.
- **To settle.** A warm refit or a fresh one (cross-validation measured the
  warm start keeping a memory of the held-out rows; here no row is held
  out, so warm may be right); new inducing points where the new data fall
  outside the old ones' cover (a blast-hole pattern is far denser than the
  exploration drilling); whether and when the parameters move again.
- **Shared with** "Where to drill next" (section 3): both condition a
  trained model on rows it has not seen, real assays here and assays read
  off a realization there. Build the step once.
- **Gate.** A synthetic 3-D deposit mined bench by bench: after each bench,
  the updated model against one retrained from scratch on the same data --
  scores on the next bench, and time.
- **Prior art** (abstracts only): Wambeke and Benndorf (Math. Geosci. 2018),
  ensemble Kalman filter reconciliation of grade control models; the
  Tropicana pilot (TU Delft repository); Hamelijnck et al. (arXiv
  2111.01732), spatio-temporal variational GPs filtering over spatial
  inducing points.

---

## 3. Diagnostics and validation

### Geostatistical tools

**M — *[geostat]* Transition/adjacency counts for categoricals.** Shelved:
return to it only after the truncated-plurigaussian item, since the two
share the lithotype rule and that decision settles what this figure must
read. Which categories touch which, from the drillholes against the same
counts read from the model's realizations. It answers what the confusion
matrix cannot see — *does the model create contacts the geology forbids?* —
and it is the empirical half of the plurigaussian question. Design settled:
both tables come from the same point sequence, ordered by the `HOLEID` and
`DEPTH` metadata; and because a model that reproduces every sequence at the
holes can still break the rules away from data, a second reading through the
volume is owed. Report three tables — data, model at the holes, model in the
volume — as row-normalized frequencies, with raw counts kept for the
forbidden cells. *Built with the category maps (2026-12-05):
`ContactGraph.from_points` on the data, on a realization at the holes and on
a realization of a grid, and `compare`, give the three tables; a figure
of its own is still owed. `docs/category-maps.md`.*

**M — *[geostat]* Resource classification from the ensemble.** Shelved
until there is a way to define mining volumes. The criterion practitioners
want is the relative error of a production-volume aggregate, read off the
simulations, and every input exists. Design settled: the function reads one
thing, a partition of blocks into aggregates as a metadata column with
weights, produced three ways — a panel size, a metadata column the user
already has (a schedule naming what a quarter actually mines), or a list of
solids turned into that column by the fraction each block sits inside.
Read it after calibration: the ladder measured 0.86 coverage at nominal
0.90 on Jura, and a relative error off overconfident intervals flatters the
deposit by exactly that.

**L — Where to drill next, by the value of the information** (filed
2026-12-18 from a feature survey; nothing built). Nothing in the package
says where the next hole should go, though what it needs is here: since
0.12.2 a GP node at a certain input draws its realizations as functions,
by Matheron's update on the inducing points' pseudo-observations
(`_update_parts`), so a realization can in principle be conditioned on
assays it has not seen without retraining. (A reader whose inducing points
are uncertain keeps the whitened prior draw, and has no such update yet.)
The pre-posterior loop, for one candidate hole: in realization s, read the
hole's assays off realization s itself (with the
measurement noise `predict_measurements` draws), update the realizations on
them with the parameters held, and measure what the update changed in a
quantity the user names -- the relative error of a production volume (the
classification item's aggregates, just above), the tonnage over a cut-off,
or how far a mesh-set shell moves. The expected reduction over the
realizations is the hole's value; a batch is chosen greedily, each hole
conditioned on those already chosen.
- **Why it fits here.** The literature re-simulates every realization per
  candidate; here an update is one solve per realization against the
  inducing points, and the realizations already carry the field's
  continuity (design rule 1).
- **To settle.** Matheron's update on the latent (exact for a Gaussian
  likelihood with the warping fixed; the conjugate trainer's closed form)
  or a short refit of the variational state (any likelihood: the item
  "Conditioning a trained model on new data" in section 2, the same step);
  a categorical target, read through the likelihood's rule; candidate
  holes as collar, dip, azimuth and length through `DrillholeData`'s
  desurvey, so inclined holes come free; the cost per candidate, which
  decides whether candidates can be a dense grid.
- **Gate.** A synthetic deposit with a known truth, 2-D first: holes chosen
  by the criterion against a regular infill of the same count, scored by
  the error removed against the truth -- never against the model's own
  expectation, which is what the criterion maximizes. Then Walker, thinned,
  the exhaustive data as the truth.
- **Prior art** (abstracts read in a web survey, the papers to be read
  before building): Harding (University of Alberta MSc), value of
  information for drillhole spacing; Dirkx and Dimitrakopoulos (Math.
  Geosci. 2017), infill patterns as multi-armed bandits over conditional
  simulations; a 2026 preprint on the value of drillhole information for
  iron ore grades with GPs (arXiv 2605.23172); GeoBO (arXiv 2010.05386),
  drill-core placement on a joint GP of geophysics and drillholes.
- It gives the classification item a consumer: classifying and planning
  read the same aggregate.

**M — Bootstrapped swath, histogram and variogram: band against band**
(requested 2026-12-23, the histogram and variogram added the same day;
nothing built). Three figures lay a model against a summary of the data --
the slab means, the distribution, the experimental variogram -- and draw
the data's side as one line, as if it were the truth. The model has a band,
one curve per realization; the data's sensitivity to which samples were
taken is not measured. Resampling the data with replacement and taking the
summary again gives the data a band too, and the comparison becomes band
against band.
- **The claim to test** (the author's): that a model must honour the data's
  histogram and variogram is false as usually put, because those summaries
  are themselves uncertain, and the resampling would show by how much.
  `leuangthong2004minimum` asks every realization to honour both "within
  'acceptable' statistical fluctuations", allows the fluctuation on the
  model's side only, and says little work has been done on how much is
  acceptable. `emery2005histogram` notes that a sample variogram strays
  further from its model as the distance grows. What would count against
  the claim: data bands narrow enough, at the short lags for instance, that
  a model outside them is still wrong.
- **What is resampled decides the width.** Samples down one hole are
  correlated, so drawing them one by one treats them as independent and
  gives a band too narrow. Proposed: draw whole holes (the `HOLEID` metadata
  every drillhole conversion carries; within the slab, for a swath), and
  single samples only where the data have no holes. Holes close together
  stay correlated, which this does not mend.
- **Spread, not bias.** Resampling clustered data gives clustered data, so
  the band says nothing about preferential sampling; `prepare.variogram`
  records the raw Walker curve at 1.4 times the true sill. Every replicate
  keeps the declustering weights and is normalized by its own sum. The
  `histogram` figure is not declustered today, and has to be first.
- **Too few to say.** A slab or a lag bin fed by one hole resamples to
  itself and would show a band of zero width, the most confident on the
  figure where the data say least. It gets no band, and the figure marks it.
- **The variogram.** A hole drawn twice lies at zero distance from itself,
  and those pairs would pull the short lags down. Counts instead of copies:
  the pairs stay those of the data, and a pair is weighted by the product
  of its two holes' counts, or by the count once where both ends are in one
  hole (the product there would count pairs down a hole about twice as much
  as pairs across). Even so the band is of the sampling of this ground, and
  the holes share one ground: it may be too narrow at long lags, where the
  published route resamples through a fitted variogram model instead.
- **The histogram** has no model on it today. Its model side is one
  distribution per realization over `where`, as a swath takes it, on the
  data's own support and with the measurement noise in it: blocks and
  noise-free ground are both narrower than assays for reasons that are not
  an error. A band on cumulative curves may read better than one on bars.
- **Two different bands.** The data's is how far a summary moves with which
  samples were taken; the model's is what it does not know about the ground,
  and it was conditioned on the same data, so the two are not independent
  and out-of-fold predictions are the fairer ones. Overlap is not a test,
  and a wide data band acquits no model: it says this figure cannot judge
  it. The captions must say so.
- **The family.** `swath`, `categorical_swath` (an interval per category
  share, which stacked bars have no obvious place for), `proportions` (the
  same with no slabs), `histogram` and `variogram`, in both backends, on one
  resampling helper.
- **To settle.** On by default or asked for; the number of replicates; and
  the seed, since a figure drawn twice should not change and should not move
  the package generator either.
- **Gate.** Walker's exhaustive field, sampled many times: how often each
  band covers the field's own slab means, distribution and variogram, by
  holes against by samples (on synthetic drilling, Walker having no holes),
  and from how many holes it can be trusted. Then the claim itself: put the
  exhaustive field through the usual check as if it were a model, against
  one sample's histogram and variogram drawn as lines, and count how often
  the truth would be turned down.
- **Prior art** (found in a web search 2026-12-23, summaries only, to be
  read before building): Olea and Pardo-Igúzquiza (Math. Geosci. 2011), a
  generalized bootstrap for the semivariogram, percentile intervals, wider
  than earlier ones; Clark and Allingham (Math. Geosci. 2011), blocks
  resampled after decorrelating through a fitted model; Dyck and Sauzet
  (arXiv 2202.05752, abstract read), who find the generalized bootstrap's
  standard errors for model parameters badly biased unless filtered.
- "Already here under another name" maps the *spatial bootstrap* to the
  ensemble, and that stands for the ground's uncertainty: this item asks
  about the data's summaries, with no model in them.

### Cross-validation and scores

**S–M — `noise_variance` off an eight-node quadrature for an exponential-
tailed noise through a convex link** (measured 2026-09-10). The second
moment `integrated_backward` writes comes off the same eight Gauss–Hermite
nodes as the value, mapped through the noise law's quantile. For a
Gaussian law it is exact to 0.3% against a 200-node reference; for the
epsilon-insensitive (Laplace, once `epsilon` trains to zero) through Jura's
spline chain it reads +19%/−20% of the exact law (Cu at the median and
the 90th percentile latent) and 0.63× under a Box-Cox link, the outermost
node pair carrying 10–50% of the value. The quantity itself is the
problem: with a log link the Laplace tail's second moment has a pole at
`2·sigma_log / c_rate = 1`, and Cu's fit sat at 0.956 — ±5% of `c_rate`,
under a nat of bound, moves the data-unit variance between 2.6 and 9.6
times the sill. The diagnostic this asked for is the 0.9.3 warning
(`_warn_log_tail`, the pole read off the data). What is left: more or
better-placed nodes for the exponential-tailed laws (the Sobol path
already uses 64), gated on the 200-node reference.
Context: `docs/benchmarks/jura_noise_footing.py` and the record.

**M–L — Cheaper cross-validation** (requested 2026-09-08). Since
2026-09-08 the driver costs one refit per fold and nothing else, on the
full 20k-row Tom v6 model eleven minutes a fold. The requirement, the
author's (2026-09-10): the answer must be general, serving any likelihood
and any network configuration.

*Leave-expert-out (the author's, 2026-09-10).* Remove one
expert at a time from a trained multi-expert model, predict the data with
no retraining, and weigh each point's leave-one-expert-out predictions by
the trained expert weights; a single-expert model is small enough for
`cross_validate`. First look on Walker V, `docs/benchmarks/leave_expert_out.py`
(grid experts at step 26, range 50, `ZScore -> Spline`, 500 iterations, one
seed), rmse against the samples:

| experts | in-sample | leave-out, weighted | leave-out, home expert | refit on home-expert folds | spatial folds (today) | truth, exhaustive grid |
|---|---|---|---|---|---|---|
| 4 | 193 | 317 | 367 | 336 | 223 | 180 |
| 9 | 182 | 301 | 442 | 348 | 222 | 171 |
| 16 | 181 | 276 | 447 | 376 | 222 | 172 |

Leave-out took 1–3 s, against 50–350 s for the refit and 50–110 s for
today's route. Three findings. (1) The literal reset is not a removal: an
expert set to the fresh-init values kept 12–67% of its weight on its home
points, and with `delta` at its upper bound up to 15%; exact removal is a
mask on the weights before they are normalized. (2) Removing an expert
removes *capacity*, not data: the experts are trained jointly and
co-adapt, so the survivors were never taught to cover the removed
expert's ground. The home-expert score sits 9–27% above an honest refit on
the same folds, and at points three or more experts share it is 2.3–2.6
times the in-sample error, not near it -- the overlap leak one would fear
is not what happens. (3) The larger error is geometric: an expert's region
is a far larger hole than the prediction target has, so even the honest
refit on expert-shaped folds reads 1.9–2.2 times the true error, where
today's spatial folds read 24–30% over it. *Shelved 2026-09-10, by the
author's decision, for missing the requirement above:* it needs a
multi-expert model, and it shares the flaw measured below for the
inducing-point filters -- a datum's information sits in the kept
neighbours' trained state, which no removal reaches. Were it taken up
again, its gate stood at the same arms on Jura with experts (its 100
held-out points as the truth) and two more Walker seeds, adding CRPS and
the coverage a conformal cut from each arm's PITs achieves on the truth
set, killed if leave-out stayed more than 20% from the truth on most
layouts; and its build at a non-trainable mask on the multi-expert root,
read wherever the weights are normalized (both `get_expert_weights` sites
in `BasicGP` and in `MultiStructureGP`, the consensus cross-prediction
included, so one trace serves every expert), with `models.leave_expert_out`
returning what `cross_validate` returns.

*Then: neutralizing the fold's inducing points through `delta` (the
author's, 2026-09-10), measured in `docs/benchmarks/neutralized_sites.py`.*
As stated it cannot work: the posterior mean `k_x K^-1 L a + b` never
reads `delta`, so the held-out prediction stays at its in-sample value and
only the variance moves. Removing the points properly, as
pseudo-observations whose targets reproduce the trained mean, reads 17–23%
above the honest refit; dropping them and kriging from the kept means reads
in-sample; a one-step ring overshoots either way. A datum's information is
spread by its kriging weights over every inducing point within reach, so
no assignment of inducing points to folds removes it cleanly -- the flaw
leave-expert-out has too, which makes its gate above likely moot. Putting
the diagonal on the *prior* instead (`cov = covariance_matrix(ip, ip) +
jitter` in `BasicGP.refresh`, the trained state kept) is not well defined:
the whitened mean is a sequence of innovations in the Cholesky order, so
changing some points' prior changes what every later coordinate means.
The same trained model and folds read 243 and 238 (one expert, nine) in
the stored order, 238 and 217 with the order reversed, and 203 and 205
with the fold's points last -- which is exactly the kriging arm, since
that order keeps the kept points' posterior means. A score that moves when
the inducing points are relabelled cannot be trusted, even where one order
lands near the refit. Keeping the inducing means while the prior changes
(the author's three steps: `m = L a`, the diagonal added, `a' =
chol(K')^-1 m`) removes the order and lands on the kriging arm exactly,
since the mean at x becomes `k_x K'^-1 m`: 203 and 205, 4–7% under the
converged refit; with the one-step ring 283 and 272, 27–29% over it. Every
held-out sample sits within 0.35 kernel ranges of a kept inducing point
(median; 0.7 at most), whose posterior mean already carries what the
sample said. `docs/benchmarks/filtered_prior.py` writes two readings
into `BasicGP.refresh` explicitly, each checked against BasicGP at zero
filter and against its own closed-form limit at a filter of 1e6. The
author's definition -- after the three steps, K' replaces K in every
formula, `K' + D` included, nothing else adjusted -- reproduces the
wrapper's mean-kept arm (the same latent variances to three decimals, rmse
within 0.1), so that arm had computed it; its limit is the kriging of the
kept inducing means with the variance `1 - k_k (K_kk + D_kk)^-1 k_k`. The
other reading keeps the trained posterior q(u) = N(m, S) whole, S computed
under the trained prior, and lands at in-sample: 202–206 with one expert,
182–185 with nine. Across k = 4, 5 and 10 the two read 202–207 and
182–205 where the converged refit reads 219–235 and 213–247, and neither
responds to the fold size. Filtering inducing points, whichever way it is
written, predicts from a posterior fitted with the fold's measurements.
The author's projected prior (2026-09-10) is singular as written, both as
`K + Delta - K (K + Delta)^-1 K` and as `K + Delta - K_.k K_kk^-1 K_k.`: its
kept rows and columns are exactly zero, since `K - K (K + Delta)^-1 K =
K (K + Delta)^-1 Delta` and Delta is zero there (4e-16 against K's own 1 on
Walker's layout), so it cannot stand in for K. With K_kk kept on that block
(`projected` in `filtered_prior.py`) it reads 203.1–203.3 with one expert,
the kriging limit again, and with nine it falls with the filter from 423 at
Delta = 1 to the limit by 1000, crossing the refit at a filter that moves
with the fold size: 214.7, 210.4 and 203.3 at Delta = 100 for k = 4, 5 and
10, where the refit reads 246.8, 213.0 and 214.4. Short of the limit the
prior no longer agrees with the kernel's cross-covariance: the latent
variance at the held-out rows collapses to 0.000–0.003 at Delta = 10 and
below, and the expert weights follow it
(`filtered_prior_*_projected*.txt`).
Zeroing the filtered points' means as well changes nothing,
since the prior diagonal has already taken their weight; zeroing them
under the stored prior instead pins the fold's inducing values to the
prior mean, reads 265–389, and needs whitened values past the ±10 bound.
Across k = 4, 5 and 10 (`neutralized_sites_*_k*.txt`) the nearest-location
rule barely moves -- 202–207 with one expert, 201–205 with nine -- while
the converged refit moves with the fold size, 219–235 and 213–247: the kept
inducing points sit beside every held-out location whatever the fold, so
the rule is blind to the one thing cross-validation measures. The row
solve follows the refit at every k with one expert (within 0.4%) and sits
6–13% under it with nine (3–9% with the fold's `delta` at the bound), the
gap largest at k = 4. The same
trick on the *data's* noise diagonal does work: a held-out row at infinite
noise is a row left out, and for a Gaussian leaf with the hyperparameters,
warping and noise frozen the bound is exactly quadratic in the whitened
means and biases, so the fold optimum is one ridge solve over the training
rows (item (1) of the shelf below, reached from this side). rmse against
the samples, Walker V, one seed:

| layout | in-sample | `delta` only | sites | krige | rows | rows, fold's `delta` at bound | refit-200 | refit-1000 | truth |
|---|---|---|---|---|---|---|---|---|---|
| one expert | 202.3 | 203.3 | 268.4 | 203.9 | 218.6 | 218.9 | 225.2 | 219.0 | 187.4 |
| nine experts | 181.9 | 203.6 | 259.7 | 204.1 | 198.6 | 207.3 | 221.8 | 213.0 | 170.7 |

The row solve took 2–4 s for five folds against 83–305 s for the
1000-iteration refit. With one expert it matches the converged refit to
0.2%; with nine it sits 3–7% under it, the spread's role in the expert
weights being what the refit re-solves and the solve does not (the
refit's own score moved 4% between 200 and 1000 iterations, so part of
the gap may be the refit's). Adam's 500-iteration state was itself 2–6%
short of the exact optimum on all rows. *Shelved 2026-09-10, by the
author's decision, for missing the requirement above:* the solve is exact
only for Gaussian or multivariate Gaussian leaves under a frozen warping on
a single layer -- another likelihood needs Newton passes, each a solve like
this one, and a deep tree's interior keeps E2's memory -- and with several
experts `delta` has to be refit beside it. Were it taken up again, its gate
stood at CRPS and the coverage of a conformal cut from its PITs, Jura's
held-out set, more seeds, and a refit run to convergence for the experts.

*Shelved 2026-09-10, by the author's decision, for something simpler and
more general.* The candidates a four-angle review produced; the structural
claims were checked against the code, no saving was measured. (1)
Closed-form refit for Gaussian leaves: with the hyperparameters frozen the
bound is exactly quadratic in the whitened means and biases (the mean is
linear in them, the variance and the expert weights depend on `delta`
alone, the KL is quadratic, the 64-node quadrature of a Gaussian
log-density is exact), so the refit is one ridge solve per column and
every fold comes from one pass, the full-data statistics minus the
block's; `delta`'s optimum never sees the measured values, only where the
samples sit, so a frozen all-data `delta` leaks the held-out *locations*.
(2) Score only some folds of the partition. (3) An honest ridge start for
the fold's leaves. (4) Newton passes for non-Gaussian leaves -- the
rock-type likelihood's objective is the log of a probability under q, not
an expected log-density, so its site weights must be the second derivative
in the mean, not `-2 dl/dvar`, which goes negative on misclassified rows.
(5) Measure the refit's budget and stop on the gradient norm. (6) Refit
only the experts near the fold, with compact folds -- nothing to gain on
Walker, Jura or Tom v6, which are too few ranges across. (7) Newton-CG over
the whole network, interior included -- a small gradient certifies a
stationary point, not the basin a fresh fit would reach. (8) Hoist the
frozen root out of the training step. (9) All folds in one traced loop.
With them go the older candidates this item carried: importance-sampling
leave-out on blocks, the EP-style cavity, and the closed-form leaf under a
frozen interior (E2's verdict stands).

*Ranked by difficulty, 2026-12-18* (a review of 0.12.2, master 4e057e9,
against the spatial cross-validation research project, `report/cv_plan.pdf`
there). The improvements still open, easiest first. The project's numbers are
on one synthetic 2-D section (16 drill holes of 12 samples, leave-one-hole-out,
error in reference posterior sd) and **were all measured on 0.8.0**. Since
0.9.14 the leaf's moments are different and the objective of a deep network is
no longer smooth, so none of them has been rerun on the current code.

1. **S — A distance that can be differentiated twice.** `covariance_matrix`
   takes a plain `sqrt` of the scaled squared distance
   (`latent/network.py`, the expected-kernel branch), so every autodiff
   Hessian is NaN at zero distance. A double-`where` square root gives the
   same values and finite Hessians (the project's `bncv_prototype.py`
   monkeypatches it). This is a prerequisite for 8 and 9.
2. **S — Closed-form `Laplace` expectation**, the sub-item of *Experts as
   blocks of one GP, conditioned in sequence*. The 64-node quadrature's
   second derivative in the mean is zero between nodes, which stalls every
   second-order method. That makes it a prerequisite for 9 too, beyond the
   accuracy that item argues for.
3. **S — Say whether each fold converged.** Report the final gradient norm or
   the bound's last change per fold in the score table, and stop on it
   ((5) above). The 200-iteration default was checked only on Walker V (E1).
   Too few iterations read as pessimism, and today nothing in the table says
   when that happened.
4. **S — A `seed` argument.** `_fresh_variational_state` draws from the
   package RNG, so two runs disagree unless `geoml.set_seed` is called between
   them (the trap the design record names). Taking the seed in the driver
   makes a run reproducible on its own.
5. **S–M — Categorical and ordered scores**, the two items below.
6. **M — Engineering speed-ups**: score a subset of the folds, hoist the
   fixed root, and run all folds in one traced loop ((2), (8), (9) above).
   Nothing measured. A subset of folds trades the score's variance for time.
7. **M — An honest tier**: hyperparameters and warping refitted per fold
   from a model factory the user passes, the reference E1 and E2 built by
   hand (*What was deliberately not built* in `docs/cross-validation.md`).
   The project measured what freezing costs against it: 0.14--0.32 nats of
   optimism per drill hole for a VGP, against 0.2--1.8 for the error of
   exact cross-validation itself.
8. **M — The ridge solve for Gaussian leaves**, the shelved arm above:
   within 0.2% of the converged refit with one expert, 2--4 s against
   83--305 s. It covers Gaussian leaves on a single layer only.
9. **M–L — One block-Newton step on the variational state**, which takes
   8 to any likelihood: the likelihood's curvature in the mean becomes the
   site weights ((4) above). The rock-type likelihood takes the second
   derivative in the mean, not `-2 dl/dvar`. Measured by the project on a
   single-layer VGP with hyperparameters fixed:
   - Gaussian: one Gauss--Newton step, 0.038 sd and 0.09 nats per hole from
     the converged refit at 0.009 s a fold; two steps, 0.002 sd.
   - Student-t: one exact trust-region step, 0.013 sd at 0.23 s.
   - Laplace, closed form: one exact trust-region step, 0.091 sd at 0.13 s.
   - A converged refit cost 0.6--1.4 s a fold.

   This is the one candidate so far that could meet the requirement above
   for every likelihood on a single layer. Gate: rerun on the current code,
   then Jura's held-out set (CRPS, coverage of a conformal cut from the
   PITs) against a refit run to convergence.
10. **L–XL — Deep networks: SR1 iterations from the downdated Gauss--Newton
    matrix, with an exact Newton step for folds that fail a gradient test.**
    On the project's contact field, with the correlated-uncertainty leaf, it
    reproduced the refit to 0.001 sd at 5 s against 27 s. It works only
    where the deep model is stable, and it needs a smooth objective first.
    The project's `report/kq_closure.pdf` leaves that choice open:
    - Hg, the node-free form with a Gaussian hinge. It is not a bound.
    - Xe, the exact bound with a closed-form spread. It narrows the hidden
      layer and overfits when trained to convergence.

    One step or a few local steps did not work: they missed the refit by 5
    to 13 sd. Neither did fixing the hidden layer, which reproduces the
    in-sample score.

**The scores are not a ranking for deep networks.** On the project's folded
field both leave-one-hole-out and kNNDM folds ranked the deep GPs in the
reverse of their scores on 200 new drill holes, off by up to 8 and 19 nats a
hole. Both were accurate for the VGP. On the non-periodic contact field both
ranked correctly. Whatever 9 and 10 make cheaper should say so where it
reports.

**S–M — Categorical scores in `cross_validate`** (suggested 2026-09-11).
The driver's score table holds continuous variables only: a categorical
one is predicted into the out-of-fold container like the rest and then
given no rows, its docstring telling the reader to subset the container by
fold and call the variable's own `compute_metrics`. That table reads the
labels and the probabilities the container already holds -- no measurement
samples, so none of the streaming the continuous scores need -- and since
2026-09-11 carries kappa, precision and recall, the quantity and allocation
split and the Brier and log scores beside balanced accuracy, Jaccard and
Matthews. Wanted: those rows per fold and pooled, from the driver. To
settle: the shape, the continuous table being one row per variable,
component and fold and the categorical one a score by category, and
whether `decluster=` passes through.

**S — Scores for ordered categories** (suggested 2026-09-11, with the
categorical scores). Every categorical score is of one category against
the rest, which suits unordered rocks and is blind to order: for an
`OrderedRockType`, calling the unit next door and calling one three units
away cost the same. Two scores see the order: Cohen's weighted kappa
(Cohen 1968), linear weights giving partial credit for a neighbour, and the
ranked probability score (Epstein 1969), the proper score over the
cumulative probabilities, which is to an ordered category what CRPS is to a
grade. Both read the whole classification at once, and the author chose one
column per category for the kappa (2026-09-11), so where an overall score
lives in the table is the open question.

### Reading a model

**S–M — A block's `latent_variance` is not the variance of its value**
(found 2026-12-25, checking the numbers of the video series' support
episode). The manual (section 8.1) and the attribute's docstring say it is
"how sure the model is of that value". On a block it is the mean of its
sub-blocks' variances: `_aggregate(var, n_splits)` in the likelihoods'
`predict`, which ignores the covariance between them and so cannot fall as
the block grows. Measured on 25 blocks of 20 × 20 m (60 samples on 100 × 100
m, exponential kernel, start range 30 m, no warping, 400 realizations):

| discretization | `latent_variance`, mean | variance of the block's realizations, mean |
|---|---|---|
| 1 × 1 | 0.162 | 0.175 |
| 5 × 5 | 0.143 | 0.080 |
| 10 × 10 | 0.154 | 0.079 |

At a point the two agree; on a block the column is about twice what it is
said to be. The realizations are right, so their spread answers the question
today. Either
- say in the manual and the docstring what the column is, the mean
  uncertainty of the points inside; or
- report the variance of the average, `w' C w`, from the posterior covariance
  among a support's points that the GP node already computes. Whatever reads
  the column on blocks changes with it: the `uncertainty` output (the same
  mean), and `_BLOCK_MEANS`, which coarsens it by averaging. Check the
  other likelihoods' `predict` too, which aggregate it the same way.

**M — Latent variables as a model's input** (split 2026-09-28 from
batched prediction from a latent node, `predict_node` since 0.8.5). A `LatentVariable` may enter a new model as a `GaussianInput`
-- its `latent_mean` the coordinates, its `latent_variance` the location
variance -- but the door is not settled because the use is wider than one
variable: several latent variables joined into one input, and latent
variables from different models joined. To settle: the door (a container
method building a `GaussianData`, or `GaussianInput` taking variables),
how variables from different containers are matched by location, and
whether the full variance or the explained part goes in (the full one is
the honest uncertainty of where a location sits).

**M — Integrated gradients for explainability.** Attribution of a
prediction to its inputs, computed as a quadrature sum of gradients along a
straight path from a baseline — everything here is differentiable with
respect to the coordinates, so the machinery is nearly free. Most useful
where the network takes more than coordinates. To settle: **what to
attribute** (the latent mean, the back-transformed prediction, a category's
probability — each a different function, and the nonlinear warping means
latent- and value-space attributions differ), and **the baseline**, which is
the method's crux and is not obvious for spatial inputs. Attribution of the
*uncertainty* is a separate and possibly more interesting question for
drillhole planning.

---

## 4. Data, I/O and interchange

### Meshes and surfaces

**S — Surface I/O residue.** OBJ/PLY/STL both ways, the vendor formats, and
any attribute travelling with the geometry. Nothing has demanded them yet.

**M — A categorical realization's bodies leave a gap where three meet.**
Found building mesh sets on the Assen rocks (2026-09-11,
`docs/mesh-sets.md`): each category contoured on its own field, taken block
by block, three realizations' six bodies overlapped by about 1.1% of the
model and left 0.75-0.84% uncovered. **The overlap is settled
(2026-09-14)**: a realization's categories come from one cut and one paint
of its draws, each field read off the draws' corner means
(`BlockSet3D._contour_fields`), overlap 0.0000% of the model, 54 s a
realization instead of 72. **What is left is a gap of 0.09%**, where three
categories meet inside one cell and each field's marching-cubes piece cuts
off only the corners it wins; a winner's margin taken against its
neighbours' winners closed a tenth of it on a plain lattice, so the cure
is the cell's, not the edge crossings'. What would close it is a
multi-material contour -- each cell split by the argmax of its corner
values, each interface drawn once and handed to both sides -- which VTK
does not offer on scalar fields (its SurfaceNets works on labels, losing
the sub-cell placement). The prediction's own bodies leave 0.053% and
overlap by 0.008%, contoured on the likelihood's per-block fields one at a
time; they would take the same cure.

**Measured (2026-12-20, `docs/benchmarks/junction_contours.py`; plan
`docs/plans/2026-12-19-hierarchical-gap-and-junctions.md`, Part C).** Two
routes that draw each interface once were prototyped against
`_contour_fields`, all three reading the same painted lattice (the
draws painted where the current route paints the fields): **nets**, the
lattice's corners labelled by their largest draw through VTK's
`vtkSurfaceNets3D`, each vertex moved to the mean of the crossings its
cell's edges make between their two labels' draws; and **tets**, each
cell cut into Kuhn's six tetrahedra and each category's region in one cut
out by the planes where it ties another (Bloomenthal and Ferguson 1995's
polygonization of non-manifold implicit surfaces), its volume summed
exactly. On four cases of known geometry -- three linear fields meeting
along a line, four at a point, six sectors about a line, three layers
crossed by a dyke -- turned off the lattice, at 16 and 32 blocks a side
and on a set refined twice near the contacts, measured inside the box less
one block:

| | current | nets | tets |
|---|---|---|---|
| gap, % of the box | 0.003-0.08 (1/n^2: 0.0137 -> 0.0030 for the line) | 0 | 0 (volumes sum to the box to 1e-11) |
| overlap | 0 | 0 | 0 |
| vertex to the true interface, p99, cells | 0.02-0.12 (0.36 sectors) | 0.03-0.20 (0.60 sectors) | 0.00-0.12 (0.33 dyke) |
| bodies | every one a `Solid3D` | most sets hold a `Mesh3D` | `Solid3D` on simple cases; the prototype's assembly leaves open edges where many categories tie |
| time at 32^3 blocks | 0.7-1.5 s | 0.2-0.5 s | 11-21 s (NumPy) |

Volume errors are the lattice's, equal across routes to a few hundredths of
a percent. **On real draws the gap is no 0.09%**: Assen's Run 10 Block Set
(79k blocks of 2.5-20 m, six rocks, painted at 2.5 m) leaves 1.28-1.44% of
the model uncovered in five realizations (overlap 0.001%), where 3.2% of
the painted cells hold three or more rocks and 24% two. There nets leaves
0.003% uncovered and 0.003% claimed twice in 0.6 s, every body a `Mesh3D`
(a category touching itself across a cell diagonal makes an edge four of
its triangles share, the case `split_touching_edges` exists for); tets
partitions the model exactly in 175 s, its meshes not welded.

**Cleaning the nets bodies (2026-12-20).** Every nets body that is no
solid fails for one reason: a category touching itself across a cell
diagonal, an edge four of its triangles share. Split on the lattice the
nets hands back -- where the four always alternate round the edge, which
the moved vertices do not -- by `split_touching_edges`, every copy moved
with its original and the copies parted by `meshes._separated`, all 51
synthetic bodies come back `Solid3D`, volumes unchanged, no gap, no
overlap. On Assen the split takes 95% of the touching edges (3275 in one
realization) and leaves 146-162 a realization across the six bodies, every
body still a `Mesh3D`: pinches, where the two wedges meeting at the edge
also join round both of its ends inside the cell, so no copy of either end
parts them -- one vertex a cell cannot say it. Manifold takes such a body
but no faithful one comes back: it rewrites 124 triangles of one body,
moves its volume by 2e-4 (5e-4 on the unmoved lattice) and decomposes it
with a piece of negative volume, so it is no cleaner. Keeping each moved
vertex a hair inside its cell changed nothing. **The user's rule
(2026-12-20): nets where its solids clean, tetrahedra otherwise, made
fast; and the manifold idea tried first.** A pinch is a manifold with two
distinct edges between the same two cell vertices, which a mesh indexed by
vertex pairs cannot hold, so each one is given a copy of its midpoint per
wedge and its four triangles split there (`_double_pinched_edges` in the
benchmark) -- an extra vertex only where one a cell cannot say the
topology, every other vertex still shared by the bodies it bounds. Then
all 30 Assen bodies of five realizations are `Solid3D`, none of the gap or
the overlap left to four decimals of a percent, each body's volume the raw
nets' to 1e-8 (the copies' parting), and Manifold takes every one without
changing a triangle. Vertex-only touches remain (274-371 a realization);
they close and wind consistently, and Manifold takes them. The split was
14 of 17 s, `split_touching_edges` scanning every triangle for each vertex
it copies; looked up instead (output identical on twelve Assen bodies), a
realization's six bodies take 2.8 s against the current route's 2.0 s. So
nets cleans, and the route to build is nets.

### Block models

**S — `RotatedBlocks3D` has no geoh5 door.** Built 2026-09-11 as what
`BlockSet3D.as_blocks3d` returns for a rotated set. A geoh5 BlockModel
carries one rotation, about the vertical, so a `to_geoh5` would write a
model turned in azimuth only, dip and rake refused as the octree writer
refuses them, with its origin at the turned lattice corner --
`write_grid_blocks` takes the corner from the centres' minimum, which is
right only unturned. `Blocks3D.from_geoh5` could then return a rotated
BlockModel as a `RotatedBlocks3D` rather than today's
`RotatedBlockSet3D(max_levels=0)`; that changes a return type, which is
why it waits for a user.

**L — Import a `BlockSet3D` from CSV.** There is no way to read a block
model somebody else made. The hard part is not parsing: `BlockSet3D` is a
strict octree, and most vendor sub-blocked models satisfy none of its three
invariants, so a general sub-blocked model cannot be represented exactly.
The first decision is what to do with one that does not fit — refuse it,
snap it onto the lattice (changing volumes), or fall back to `PointData`
carrying block size as metadata. Inferring the lattice from centroids and
sizes is mechanical: the base cell is the elementwise minimum, and every
distinct size must be `base × discretization**k` per axis, which is a
stronger test than a common divisor and exactly what the lattice needs.
Fullness is the other snag, since exports usually hold only the blocks
inside a wireframe; filling the gaps with unpredicted blocks and a filter
matches the always-full-plus-filters design. Import-time checks for overlaps
(via octree addresses, no lattice painting) and gaps are both required.
**Test on a real Micromine export before building.** Only if real files
demand it, phase two is a lattice-free `FreeBlocks3D` with per-block sizes
as a real attribute — block-support prediction and tonnage still work,
refinement and contour-cutting do not.

### Containers

**M — Save a container into the store it was opened from.** Refused since
0.6.13, because `to_zarr` emptied the store before copying the arrays it
was reading from it, and wrote back NaN. What a notebook wants after
`open`, a prediction and `to_zarr(same path)` is an in-place write: the
arrays already in the store stay, the new variables' arrays are added, the
removed ones deleted and the root attribute rewritten -- what
`MeshSet.to_zarr` already does for its description alone. The same for a
model loaded and saved over its own store.

---

## 5. Housekeeping, docs and release

**S — Chapter 8's example stops before it has trained** (found 2026-12-25,
running it under 1.0.0). The ore pod of the manual's change-of-support
chapter trains with `train_full(max_iter=150)`, and its block model is far
too poor for it. Of the 1024 coarse blocks, 40 average above the cut-off of
1.0 in the ground:

| iterations | coarse blocks predicted above | richest block (ground 2.81) |
|---|---|---|
| 150 | 4 | 1.06 |
| 450 | 22 | 2.03 |
| 1200 | 40 | not recorded |

The refined model goes from 1668 blocks to 3075, so the text's claim that
refinement follows the pod's shell, and the grade-tonnage figure, are drawn
from a model that has not found the pod. Training took 10 s at 150 and 26 s
at 1200 on a CPU. To do: raise the iterations, run the chapter again with its
figure, and check the other chapters' examples for the same.

**Done — 1.0.0. S — Deprecate `GaussianInput`** (from `docs/support.md`,
D7). `BasicInput` reads the location uncertainty and `GaussianInput` is a
subclass that warns, kept so saves recording it open. Tried first in the
sweep before 1.0 (2026-12-21) by turning the reading on alone, and put
back: every model handed its input a variance of zeros, so every model
took the uncertain path. Measured on 600 points and 150 inducing points
(2026-12-22), that is 10 to 20 times a training step and a prediction for
a GP on the coordinates, and a bound off in the fourth to eighth digit for
every kernel but the Gaussian (the second moment's quadrature). So the
model hands a variance only where the container holds one
(`VGPNetwork._location_variance`), and a container without one keeps the
certain path to the bit.

**S — Numbers behind the manual's figures** (filed 2026-12-22, from the
sweep before 1.0). A manual run redraws figures whose cause nobody can
name afterwards: chapters 16 and 17 came back with nine figures differing
in up to 2.5% of their pixels. A figure that differs a little is
acceptable where the result behind it is close enough (the user's call),
which nothing checks today. Have `test_manual.py` record, per chapter, the
numbers behind each figure (scores, bounds, the plotted arrays' summary)
and compare them within a tolerance, so a redrawn figure can be told from
a moved model.

**S — A refined surface in the manual again** (filed 2026-10-29). Chapter
17 moved to a 2D section of a folded vein, so the manual no longer shows
the 3D surface workflow end to end: `refine` on a `BlockSet3D`, the
contour of an indicator at zero with `get_contour`, and a prediction onto
the mesh, coloured by the uncertainty. Chapter 12 teaches `refine` and
`get_contour` apart; a small synthetic body in 3D there would carry the
rest. The 3D vein drillholes that chapter 17 used took 57 minutes a run
at 0.9.12, so the example should be one a release can afford.

**Done — 1.0.0, but for piece 5's table per class.
L — The sweep before 1.0** (planned 2026-12-21; the review's report is
not in the repository). Seven pieces:
1. Small bugs, a failing test first (`test_small_fixes.py`).
2. Tidying with no change of behaviour: commented-out code, unused imports
   and helpers, stale docstrings, the licence header's "FOR a PARTICULAR",
   warnings without a `stacklevel`, `pyproject.toml`'s metadata,
   `MANIFEST.in`, `.gitignore`, the README, Python 3.10 in the structural
   CI job.
3. One propagation rule: the item below, with the decisions that follow.
4. Operation nodes carry `_input_jitter`, `_realization_gap` and
   `_own_noise` through one helper of the base class, which also holds
   the zero `kl_divergence` and the `refresh` over parents fifteen nodes
   repeat; `BasicGP` and `MultiStructureGP` share the registration of an
   expert's parameters, called where it is today.
5. A declared `update`: each variable class names what a prediction writes
   and at what scale, and `_Variable` writes it, allocates the
   realizations and is the one materializer (six `allocate_simulations`
   and four `get_simulations` today). One grid constructor behind
   `Grid1D`/`2D`/`3D`/`ND`, a scalar `step` broadcast, and
   `from_bounding_box` gone in favour of `from_data`.
6. The arithmetic the two plot backends still do themselves (histogram
   series, the axes of variation, a correlation, a category's colour)
   moved to `plots.prepare` and `plots.style`.
7. `geoml.models` a facade over private modules for the network, the
   workflows and the legacy models, every class keeping
   `__module__ == "geoml.models"`.

The user's decisions (2026-12-21):
- 1.0 opens models saved under the joint rule and refuses those saved
  under the marginal or the consensus rule, naming the last version that
  reads them.
- `Exponentiation` takes the exact log-normal moments its docstring
  states; today it propagates a second-order expansion.
- `VGPNetwork(directional_data=)` raises `NotImplementedError`.
- `GP`, `StructuralField` and `GPEnsemble` stay; `ProjectedVGP` is removed.
- The functions nothing calls stay: `viz`'s public, the others
  (`CubicConv*`, `implicit_matmul`, `sparse_covariance_matrix`,
  `feature_matrix`, `CenteredUnitColumnNormParameter`,
  `CenteredOrthonormalMatrix`, `RealParameter.randomize`) internal.
- `AdditiveGP`'s implementation goes, its path staying importable as a
  class that refuses.
Not built, and why:
- Piece 5's table per class. The allocator, the materializer and the
  writer of a family of columns are `_Variable`'s, and a composition
  shares the vector variable's `update`; but the classes' `update`
  differ in what they squeeze, scale and derive rather than in a list of
  columns, and a table would need nearly a kind per entry.
Built after the run, on the user's decisions of 2026-12-22:
- Piece 7. `geoml.models` is a package: the options, the base class and
  the workflows in `models/__init__.py`, `VGPNetwork` in `models/vgp.py`,
  the closed-form models in `models/gp.py` (the user's layout). The run
  had parked it on `geoml.models.MEASUREMENT_LIMIT`, a constant a user set
  on the module and the network read as a global of its own; it is
  `GPOptions(measurement_limit=)` now.
- `GaussianInput`'s deprecation: the item above.
The two further candidates, looked at again after the rest (2026-12-22):
- `BasicGP`'s realization machinery as functions of the posterior factors
  in a module of its own. Still speculative. `BasicGP` is 2077 lines after
  the rules went, 633 of them in eleven methods that draw; one rule left
  them one route per situation, which was the confusing part. They read
  the node (its kernel, its slots, its root) throughout, so a module of
  functions would take the node as an argument and move the lines without
  narrowing what they know. Worth it when a second class needs the same
  draw.
- One registry of containers in `data/io.py`. Worth building, after 1.0:
  `open` is a chain over sixteen container names and eleven variable
  names, and the catalogue keeps a list of containers of its own; a
  reader declared on each class is the pattern `_ZARR_ATTRS` already
  follows. It touches the store's reader, so it wants the release's full
  run behind it, and nothing in 1.0 waits on it.
Found and left: `Anisotropy2DDynamic.refresh` inverts its blend without
the `1e-9` its 3D sibling adds; a blend of two-dimensional rotations
under 90 degrees apart with equal ranges cannot be singular, with unequal
ranges nobody has shown it can, and adding the term moves every model
that uses the transform at rounding.

**Done — 1.0.0, in part: see the end of the item. L — Simplify after the
expected kernel, breaking old saves** (agreed
2026-10-08, after 0.9.0; a major version). 0.9.0 keeps every save opening
by carrying two propagation rules side by side. Once the expected kernel
has been in use for a release, drop what it made obsolete, and say in the
changelog that saves from before cannot be read (or ship a converter that
refits):
- `GPOptions(propagation=)` and marginal propagation: the Paciorek
  inflation in `covariance_matrix`, `inducing_points_variance` as a
  separate diagonal, and the `None` covariance branch in every node.
- `GPOptions(expert_propagation=)` and the consensus rule (the O(E²)
  cross-prediction in `BasicGP.refresh` and its slot twin).
- `Spherical`, `Cubic` and `Cosine` as kernels of a GP node, and the
  refusals that guard them.
- Possibly the `kernel` argument itself, nodes described by their
  smoothness instead (the Matérn family's order, the Gaussian as its
  limit), which every remaining kernel is a point of.
- `UncertainInputGP`, once `BasicGP` takes the second moment at an
  uncertain input (the item in section 1): measured 2026-10-08, the expected
  kernel alone misses the variance there by up to 133%, where
  `UncertainInputGP` is within 3%.
- `BoxCox`'s default shift from the data (`shift=None`, built 0.9.3 as an
  opt-in): the default stays `1e-6` today only because a save replays the
  arguments it was given, so an old `BoxCox(1)` reloaded under a new
  default would register the extra `shift` parameter and refuse its own
  slots. Here the default becomes `None` and the float path's slot layout
  stops mattering; the manual's chains drop their hand-set `shift=1.0`.
  Measured already (Walker, 2026-10-16): the found shift trains as the
  hand-set one does, and on a column with no zeros it is the old `1e-6`.
- **Deprecated in 0.9.0** (ignored under `"joint"`, removed here):
  `GPWalk`'s `precision` parameter and the variance shrinking it drives,
  and the walk's displacement term, `1/2 sum (moved - start)² / spread²`
  over the walked inducing points -- replaced under `"joint"` by an
  isotropic GP reading the walk, documented (measured 2026-10-09: -6.1 a
  new hole on the folded section against -10.7).
Measure nothing new for it: it removes code whose replacement the 0.9.0
gates passed.
Built in 1.0.0 (2026-12-21): the two options and both old rules, the
three kernels (and `Constant`) refused by the GP node itself, the walk's
displacement term, `UncertainInputGP` and `AdditiveGP` as classes that
refuse. A model saved under the joint rule with independent experts still
opens; any other is refused by name. Measured for `UncertainInputGP`'s
removal (Walker, 100 inducing points, 200 locations, input variance 0.01
to 3 squared ranges, against the exact mixture by 3000 draws): `BasicGP`
on a `GaussianInput` misses the variance by 0.5-1.8% and the mean by
0.8-3.6%, 32 quadrature points by 0.8-3.1% and 0.7-23%. Left: `GPWalk`'s
`precision` parameter stays registered and unread, so that a joint-rule
save keeps its slots; `BoxCox`'s default shift and the `kernel` argument
were not touched.

**M — Directional data on a `BasicGP`** (filed 2026-12-21).
`VGPNetwork(directional_data=)` raises `NotImplementedError` since 1.0:
the bound it added called `predict_directions`, which `BasicGP` never had
(the first training step failed inside the trace), and the path was
removed with the copies the input and four operation nodes held.
Structural
measurements reach a network through `GradientConstrainedInput`. If they
are to reach any network, the missing piece is the directional derivative
of a GP node's moments, through `kernels`' exact `covariance_matrix_d1`.

**S — XLA compiles a per-component `LinearCombination`'s prediction for
ever on a GPU** (found 2026-12-14). `test_priors.py`'s
`test_a_per_component_combination_predicts_end_to_end` -- a Cubic and a
Spherical `BasicGP` on one root, `LinearCombination(per_component=True)`,
Walker -- trains in 13.6 s on the card and predicts a 12 x 12 grid in 4.3
s with `jit_predict=False`; with it on, the prediction sat in `_with_xla`
compiling for 25 minutes until stopped (90 minutes in the 0.10.13 release
run). On the CPU XLA compiles it in seconds. The fallback cannot help: a
compile that never ends raises nothing. Not yet narrowed to the kernels,
the per-component weights or the network; the test runs without XLA
since 2026-12-14. Find which, then exclude it from XLA on a GPU as
`_quadrature_xla` already does for the quadrature chunks.

---

## 6. What GeoScape needs

GeoScape is a UI that calls geoML: it draws networks, writes the Scripts
that build and run them, and reads what they leave behind. Its repository
(`C:\Repos\geoscape`, same owner) keeps what it needs from geoML in
`docs/geoml-requirements.md`, revised 2026-09-15 against 0.6.11, and the
catalogue's format in `docs/geoml-catalogue.md`. "GeoScape's item N" below
is that list's numbering, and M3 and M4 its milestones. The changelog has
each item as it was met; read again on 2026-11-11 and its three open items
built for 0.10.8, and on 2026-11-16 for items 55-59 (55, 57 and 59 built
for 0.10.11, 56 declined -- see "Refused without measuring" -- and 58
already met by `part_columns`), **every item on it is answered**, and what
is left below is the paperwork outside the code.

Item 52 (a limit per Realization on a `MeshSet`) is
`limits={"ore": (other_set, 0.5)}`, a pair of set and key: the other set's
store is referred to by path and nothing is copied, so that store has to
stay where it is. Item 51 (a doc for every parameter) is met for every
class, container and method the catalogue offers
(`test_every_parameter_offered_has_a_doc`); the sixteen classes it names
as having no summary are all internal -- the Fourier nodes,
`GradientIndicator`, the `Multivariate*` twins -- and stay undocumented:
GeoScape is to stop listing internal entries. Item 48 is
`clear_predictions`, under that name rather than `drop(where=)`, since
`drop` takes the measurements with the variable.

What GeoScape builds on, where a change must be flagged to it rather than
made quietly: dotted class paths importable forever, already policy;
constructor arguments as the whole persisted story, since the editor
exposes nothing else; the Fourier-feature classes kept internal; **batch
invariance**, a location's realizations independent of the call that
computed them given the same fit, seed and count
(`test_predicting_only_the_new_blocks_gives_the_same_answer`), which a
per-location residual draw would break; node names seeding the draws,
GeoScape never renaming a node once created (a model renumbers only a
generated name that another of its trees repeats, never a given one); and
**a trained argument being the parameter of its name** -- GeoScape reads
`parameters[name].get_value()` by the constructor argument's name after
training, to draw an `Anisotropy3D` as an ellipsoid say, so a class that
stored such an argument under another name would be read wrong (the
catalogue's `trainable` entries carry the name as `start`).

Outside the code, from the same list: a contributor licence agreement
before the first outside contribution is merged; and title in writing, with
no institutional claim, before any geoML code ships inside something
RockAnalytica distributes -- the desktop helper (M7), a self-hosted tier,
or a `geoscape-cli` that imports geoML. Version 1 and the cloud need
neither, Scripts being text and portal services not distribution.

**To flag to GeoScape: what 0.12.4 moves for a categorical variable**
(plan `docs/plans/2026-12-19-hierarchical-gap-and-junctions.md`). Not yet
written into GeoScape's `docs/geoml-requirements.md`; every point below is
in the catalogue or the changelog.
- **What a category's columns hold.** `simulations` is each category's
  field (positive where the realization puts it, zero along its contacts)
  for every categorical likelihood, and `indicator_mean` that field's
  expectation, both at the new catalogue scale `field`; the indicators'
  `simulations` were latents. `indicator_variance` is unchanged but for
  `OrderedGaussianIndicator`, now at its probabilities' spread. New per
  category: `proportion`, a realization store (its share of each location
  in each realization, its mean `probability`), and `dispersion`. Gone:
  the `proportions` family (`proportions/0.0`), which an older store still
  holds and no longer loads. The rock type records `realizations: "fields"`
  and, for shares, `fractional: true` as node facts.
- **Contours.** Every categorical likelihood declares
  `contour_rule="largest"`; a mesh set of a store of fields uses it
  whatever `rule=` is passed, and an ordered rock type of fields is no
  longer refused. A prediction of some locations (`where=`) into a store
  written before, holding latents, is refused.
- **Training.** `scoring="label"|"columns"` on the two indicators (old
  saves open with "columns"); `tol` on `CategoryMapIndicator` (old saves
  None) and a default of 1e-3 on `OrderedGaussianIndicator` (old saves
  1e-6). Every categorical likelihood reads a support.
- **Drillholes.** `as_point_data(classes=...)` writes a rock type holding
  each class's share of each row; `classes_as="mass_fraction"` keeps the
  `MassFractionVariable`, deprecated with a `FutureWarning`. A Script that
  reads the mass fraction's columns (`measurements`, `prediction`, the
  `dominance` decisions) reads a rock type's now.

---

**Tails that overshoot (Corta Atalaya, 2026-11-19).** Run 4's block
realizations reached 4e7 % Cu through `BoxCox → PCA(7) → Spline` with no
closing `ZScore`; diagnosed and fixed in 0.10.13 by `linear_tails=True` on
`BoxCox`, `Log` and `Spline` and a warning before training (changelog).
`linear_tails` became the default for new models in 0.10.16, a save
keeping what it was built with through `_CHANGED_DEFAULTS`. Left for
GeoScape, outside geoML: offer an
assay vector as a `MassFractionVariable`, which bounds every realization by
the whole. In geoML, since 0.12.1: a prediction warns where its values
pass their unit's whole (100 %, 1e6 ppm).

## 7. Geometallurgy

Variables that describe how the ground will behave in the plant rather
than what it contains: support, non-additivity and the rules that carry
a sample's value to a block's.

**XL — Change of support from the theory of sampling.** *Since 0.11.0 the
support is visible to the model (`docs/support.md`) and censoring rides a
variable's `censoring` column, which settles the prerequisite and the
channel question below; the `BetaSupport` likelihood is not built.* From the author's
paper draft, which is the specification. A window of volume `v` has grade
`g ~ Beta(μ s(v), (1−μ) s(v))`: the mean pinned to the block grade at every
support, all support dependence in the concentration. What the package
needs: the support must become model-visible (today the sample length is
deliberately metadata); a `BetaSupport` likelihood, genuinely non-Gaussian
with a link, whose noise is not additive and not integrated out by the
existing machinery; and a decision on how it composes with the sub-block
aggregation. It *is* an analytical change of support — predicting at block
support means evaluating at `s(V_block)` rather than fanning out
sub-blocks. A doctrine inversion worth flagging: compositing to equal length
homogenizes support, which is exactly the signal the texture parameters
need, so heterogeneous support stops being a nuisance and becomes data.

*Update 2026-11-14: the specification has moved on.* The current draft
(research project "ToS-CoDA-nugget", `report/main.tex`, 18 September 2026
onwards) replaces the shared-concentration Beta. It shows that law fails for
more than two parts (no shared effective volume, its Prop. 2) and for coarse
gold. Gold is understated fourteen-fold in relative variance, and the
below-detection rate at core support comes out < 1e-4 against 0.61. What
replaces it:
- a grain-count law with piece heterogeneity: a negative-binomial count of
  gamma grains, a three-cumulant shifted gamma for large counts, and
  censoring that factorises by element;
- a two-scale facies law;
- a support-averaged kernel ("pieces", with Richardson extrapolation of
  `k(S,S)`) that trains on raw intervals and predicts blocks of any shape.

It was prototyped on geoML 0.7.0 (`ef10653`) as a GP-node subclass. Latest
master (`8b43333`, checked 2026-11-14) has no support-averaged node yet. This
item should be rewritten from that draft before work starts. The
`ScaledSimplex` bridge items above show how its likelihood relates to the
compositional warpings.

Support and censoring want the same channel. **Decide once, for both**,
whether they ride the data object (the `GaussianData` precedent, which also
reaches prediction) or the variable channel (training-only, needs nothing
new).

**L–XL — Custom aggregation rules for variables that do not add up**
(requested 2026-10-14). Every block value today is the volume-weighted
mean of its sub-blocks (`_aggregate`), which is right for an additive
variable -- a grade, a density -- and wrong for the geometallurgical ones:
a hardness or work index, a recovery, a throughput, a comminution
parameter, a ratio of two grades. A block's work index is not the mean of
its parts' (energies add along the circuit, not the indices), a recovery is
weighted by the metal it recovers, a ratio is the ratio of the sums. So a
variable needs its own rule for going from points to a block: a declared
aggregation (a weighted mean with a named weight -- the metal content, the
tonnage --, a harmonic or power mean, a ratio of two additive variables, a
user function applied realization by realization as `derive` does), read
by `_aggregate`'s callers, `as_blocks3d`, `aggregate(data)` and the
grade-tonnage curves, which all assume the mean today. Three problems, in
order of difficulty:
- **Prediction at the data's own support.** Interpolating a non-additive
  variable from samples of one support to points of the same support
  should be fine as it is -- the model never sums anything -- but that
  must be verified, not assumed: a synthetic field built from additive
  parts, the non-additive variable computed from them at the samples, and
  the model's prediction of it against the truth at the same support,
  beside predicting the parts and computing the variable from their
  realizations (`derive`). If the second wins, the honest route is to model
  the additive parts and derive.
- **Blocks under a rule.** A block's value is the rule applied to its
  sub-blocks realization by realization (never to the mean: the rule is
  nonlinear), then summarized; the `dispersion`, the quantiles and the
  cut-off shares follow from those realizations rather than from the mean's
  formulas. Needs the rule to reach the sub-block fan-out, and the weights
  of a weighted rule to be predicted alongside.
- **Samples of different supports combined under the rule** -- the
  hardest. A composite, a bulk sample and a plant reconciliation measure
  the same variable over different volumes, and for a non-additive variable
  a larger support is not the mean of the smaller ones, so the likelihood
  has to aggregate the latent field to each sample's support under the rule
  before comparing -- the change of support of the item above, made
  nonlinear. It shares that item's prerequisite (the support visible to the
  model) and should be designed with it.

---

## 8. Optimizations

**M — Faster mesh operations** (requested 2026-11-11; two rounds the same
day, 0.10.8). Profiled on the Assen model and its shells and on Tom v6
(`docs/benchmarks/mesh_profile.py`, one operation at a time under
cProfile, then line by line): 36 to 52% of a contour, a boolean, a `split`
and a mesh set was NumPy sorting -- `np.unique(axis=0)` in `weld`, the
corner table's argsort, and a mesh's edges counted three times over where
it is built -- and 7.5 s of a 12.9 s paint was the fills' points held as
three coordinates each. With those gone, the corner table numbered through
a table of marks where the lattice allows, and the cut marking its blocks
a byte a corner, every mesh is identical to the bit (45 digests on Assen,
2 on Tom): in one process, a contour 9.2 to 3.7 s (37.6 to 16.2 at
supersample 1; Tom v6's zinc at 5%, 23.5 to 9.7 s), the booleans 2.2 to
2.4 times as fast, `split` 2.8, a grade set of four cut-offs and two
realizations 129 to 54 s, a rock set 159 to 76 s. `simplify` did not move:
it is VTK's decimation (79% of a call at a tight budget).

**On workers the gain is smaller, and the reason is the machine**
(`mesh_set_workers.py`, labels `head8` and `marks8`): a realization of the
grade set takes 45.7 to 19.6 s in one process, but 12.4 to 9.1 s a
realization on eight workers, where each task runs 68 s against 19 alone.
Eight processes streaming through memory they already hold take eight
times as long as one (0.45 to 3.55 s for the same work each): one process
saturates the two memory channels. A fresh 400 MB temporary also costs
three times a reused one in a lone process, the kernel zeroing its pages,
and keeping freed memory in the process (`mallopt`) removes that alone
(1.34 to 0.86 s) and nothing under eight. So more workers buy little past
two or three, and what would help a pool is moving fewer bytes.

**A third round** (2026-11-11, meshes still identical): the corner keys in
32 bits where the table of marks is taken and the lattice has fewer points
than that counts, the twin-face search of `drop_degenerate_faces` skipped
where no face has a twin, and `_clip_to_box` welding once: a contour 3.5 s
(14.7 at supersample 1), the sets 49 and 69 s. And one change to a
measure, not to a mesh: `_against` reads what a realization's shell gains
and loses on the prediction's from the one body they share, where it took
both differences -- the same numbers to rounding.

**Workers, measured again** (`mesh_set_workers.py`, label `round3w`, and
`keys32w` before the `_against` change): 13.9 s a realization on two
workers, 9.8 on four, 7.6 on eight, against 19 or so in one process. A
task takes 27 s in a pool of two and 56 s in a pool of eight. Two things
bound it. In a forked worker Manifold runs on one thread, so the cut to
the box and the comparison with the prediction's shell, 5 s of a task in
one process, are 13 s of it in a worker whatever the pool's size. And the
NumPy stages share the memory channels: the cut and the paint take 5 s
each on two workers and 13.5 and 14 on eight.

**Manifold on several threads in a worker, measured and not built**
(2026-11-11). A child forked after its parent has used Manifold runs it on
one core: three rounds of building two Assen shells as bodies and taking
their intersection and difference, 5.44 s against 1.59 in the parent. A
child forked before the parent's first use, a spawned one and a forkserver
one all take 1.6 s on thirteen cores. What that would buy a set was
measured with independent processes, each contouring realizations in
itself with Manifold threaded, pinned to its own cores and BLAS held to
one thread: four of them give 7.4 s a realization where four forked
workers give 9.8, and eight give 6.5 where eight forked workers give 7.6
-- 32% and 17%, the comparison and the cut to the box falling from 8.1
and 9.7 s of a task to 2.0 and 5.1 at four. Getting it needs workers that
are not forked from the caller: a forkserver pool, each worker handed the
block geometry, the limits and the prediction's shells as arrays once and
its realization's draws with each task, and pinned to its share of the
cores so Manifold's threads do not pile up. It changes how a worker comes
by its state (inherited today, sent then). **Not to be built** (the
user's decision, 2026-11-11): do not propose it again without a new
reason.

**What is left**, none of it measured: the body `_clip_to_box` already holds handed
to `_against` and to the limits, which each build it again from the mesh;
a cut level's corner table built from the level before, since every level
renumbers every block; both edge counts off one sort in `edge_defects`;
the paint's slabs filled where the surface can be, the rest left at a
constant on the right side; the default pool sized to bandwidth and not
to memory alone; reading only the realizations asked for
(`_read_realizations` reads every column of a band).

---

## Done

Closed entries, each kept whole in `docs/roadmap-archive.md` with its
measurements; the changelog and the design record named hold the rest.

- **Supports of any size, one row each** — 0.11.0; `docs/support.md`.
- **XLA refuses a walk network's prediction on the CPU** — not reproduced on
  0.12.0 (2026-12-14): an Assen walk run's saved network and a synthetic
  walk network with one expert and four all compile at `n_sim=25`, with
  no fallback warning; 0.11.0's fixed-size realization chunks took it.
- **Average realizations through nonlinear operations on a support** —
  resolved by the support build, 0.11.0 (D13).
- **A block's dispersion reads the nugget at half** — stage 9 of the support
  build, 0.11.0.
- **`CensoredSimplex` with a nugget** — support stage 15, 0.11.0.
- **Expert slots, deep trees and walks reading a support** — stages 11-14,
  0.11.0; `train_sem` and `ProjectedVGP` still refuse a support.
- **Measurements over a support** — support stage 16, 0.11.0.
- **A category over a volume as a mass fraction** — 0.11.1,
  `as_point_data(classes=)`.
- **Batched experts: memory independent of the number of experts** — 0.8.7
  (`train_by_expert`, `predict_by_expert`, `expert_weights`); the four
  rounds of measurements are in the archive.
- **Check `AdditiveGP`'s realizations** — settled in 0.10.17: deprecated
  rather than fixed.
- **Deep moments without the quadrature** — 0.10.0,
  `GPOptions(deep_moments=)`.
- **Merging subcompositions** — superseded 2026-11-17 by
  `MassFractionVariable` and `CensoredSimplex`.
- **`ScaledSimplex.forward`'s log-determinant is off by `-log D`** —
  0.10.13.
- **`ScaledSimplex.backward` leaves its zeros at about `1e-17`** — 0.10.13.
- **`ScaledSimplex` cannot produce two zeros at once** — 0.10.13 (a weighted
  sparsemax).
- **Keep the partial rows under `ScaledSimplex`** — by another route in
  0.10.13 (`MassFractionVariable`, `CensoredSimplex`); the (D−1)-wide latent
  was not built.
- **A Box–Cox family of `ScaledSimplex`** — 0.10.13, `PowerSimplex`.
- **Extend the censored likelihood** — 0.10.13, `CensoredSimplex`.
- **Samples of different volume** — superseded 2026-12-08 by
  `docs/support.md`, the grain-count law excepted.
- **Evidence that the current `log_lik` is biased on data with zeros** —
  carried out by `CensoredSimplex`, 0.10.13.
- **Stochastic EM as an alternative to `CensoredSimplex`** — 0.11.0,
  `train_sem`; `docs/censoring-and-em.md`.
- **`CensoredSimplex` under a link that drops one dimension** — 0.12.0;
  `docs/censoring-and-em.md`, December 2026.
- **Censored observations (a Tobit likelihood)** — 0.11.0;
  `docs/censoring-and-em.md`.
- **Truncated plurigaussian** — as category maps, 0.11.0 (experimental);
  `docs/category-maps.md`.
- **Experts with fixed weights** — 0.10.6; `docs/expert-weights.md`.
- **Gradient-free training experiments** — closed 2026-09-03; what survived:
  taking the ranges off the tape cuts peak GPU memory 3-4x and the step
  1.5x.

---

## Settled by measurement

These were tried. The numbers are why they are, or are not, in the package.

**`latent/network.py` stays out of the pyright list.** About 28 of the
file's diagnostics read `inducing_points` as possibly-None, and they cannot
be fixed by declaring them: `None` is load-bearing in the finished state.
Declaring `tuple` took 33 diagnostics to 67 and was reverted. Do not repeat
that attempt.

**Cheaper integrals for `CensoredSimplex`'s hidden parts** (2026-11-20,
after a GeoScape network on 11 parts, `PowerSimplex -> ZScore -> Spline`,
ran the GPU out of memory). Where the cost is: a row with three hidden
parts hands the links about 88 000 values a realization, two hidden 6 000,
none 836 -- 76% of it the inner pair inside the three-part convolution,
every term repeated at each of the 24 shift nodes; and the links are most
of it, the Tutorial chain against `ZScore` alone 2.65 against 0.39 GB at
the gradient's peak on 20 rows, 1.96 against 0.26 s a step, 208 against 15
s to trace. Measured and not adopted (scratch scripts, not kept):
- *`log h(tau)` read off a few Chebyshev points across the shift window*
  and interpolated to the 24 Hermite nodes: off by 0.3 to 46 nats on rows
  with three hidden parts even at 12 points, 1 to 4 nats with one -- the
  hidden term is no smooth function over the window.
- *Each hidden part's cell masses on a uniform grid over [0, R], the
  hidden term their convolution* (every face and any count at m x (N + 1)
  link values, no nesting): median error at 512 cells 1.6e-2 nats with two
  hidden parts and 0.15 with three, against the quadrature's 1.8e-8 and
  1.9e-4 -- convergence held back by each part's density singular at zero
  (`x ** (alpha - 1)`) -- and 640 nats off on improbable rows, the cell
  masses rounding to zero in the tails.
- *A cubic table of the way back per part on a uniform latent grid* (one
  gather a value): 2.4x faster than the spline at 3.7 million values on the
  GPU, the same peak memory -- the spline is already a table lookup, so a
  shortcut on a single value buys little; the count is the cost.

Measured 2026-11-21 (prototypes outside the repository, in
`C:/Users/Public/gm/prof`: `cs_shared.py`, `cs_free.py`, `cs_is2.py`,
`scan.py`; 8 rows a cell, D = 11, S = 20, the error against the module at
T64 L48 G24, a row at a time). Of the 88 000 link values a realization at
three hidden parts, half are the free parts' way back and half the solved
part's way forward, each repeated at every shift node; three ways to cut
them, in the order the user set:
- *One set of nodes for all 20 realizations* (shift nodes per row from the
  realizations' pooled centre and width, the free parts' nodes in their own
  warped value so the links take no latent): 88 619 -> 4 473 link values,
  5.14 -> 0.30 s a training step (17x). As accurate as the module where the
  realizations spread up to the noise (medians 1e-4 to 1e-1 nats, like
  it); where they spread 1.0, 3.5-4 nats at worst at one and two hidden
  parts against the module's 0.06-0.55, and 12-19 at three against 2-19.
  The pooled window fits no realization well when they are far apart.
- *The free parts' nodes fixed across the shift (and the outer part's)
  nodes*, on top of the first: 2 526 link values, 0.24 s, but 11-57 nats at
  worst at three hidden parts, about 5 at T32 L64 (2.2 s). Too coarse where
  the shift's posterior moves.
- *Importance sampling* (the variational distribution, as a fixed
  proposal: the shift from a scan, the face part by part, the shares from a
  centred Dirichlet mixed with a wide one, 1 024 samples shared by a row's
  realizations): within 0.01 nats on most rows at one and two hidden parts,
  the mean over 16 rows within 0.04 nats of the module and the gradient
  within 0.25% up to three; any count runs at the same cost (the module's
  Sobol rule ran out of memory at four hidden parts on 16 rows). But
  improbable rows are missed by 20-41 nats at two hidden parts whatever
  the sample count, and a row whose hidden parts share nothing (R at
  rounding, the hidden part a true zero) returns 0 and a NaN gradient
  where the module gives the zero face (-578 and -119 nats measured). A
  first form drawing the hidden noise from its prior failed outright: the
  spline's flat segments make the target a spike far from the prior.
- *Many hidden parts*: the same 16 rows with one more part hidden at each
  step, by importance sampling: the mean log-likelihood -194 (none) -> -173
  (three) -> -96 (five) -> -53 (nine) -> -44 (ten) -> 0 (all); the gradient
  on the observed latents 116 -> 95 -> 64 -> 19 -> 3.7 -> 0, on the hidden
  ones rising to 80 at ten (the one part left still constrains their sum)
  and 0 at eleven. The information falls steadily toward a fully missing
  row's.
- *Found on the way: the shift's window.* The spline's near-flat interior
  segments make the shift's posterior multimodal, and the Gauss-Newton
  centre the module starts from can land on the wrong mode: one row with a
  single hidden part read -796.3 against -714.1 (82 nats) at the default
  rule. A 256-point scan of the shift before the adaptive passes (the
  observed parts' terms through the links once a row) cut it to 0.31; with
  the scan the first approach at T32 L24 has the lowest medians of any
  candidate (1e-2 at three hidden parts against the module's 1e-1), at
  0.59 s a step, its worst rows still 1-9 nats off. The module's own
  default is 0.1-0.2 nats a row off at three hidden parts.
- *Against exact references, by spread and by plausibility* (`bench.py`,
  `bench2.py`, `diag_ref.py`; 12 cells of 8 rows x 20 realizations, one to
  three hidden parts at latent spreads 0.1-3.0; brute force for one and two
  hidden parts, confirmed on a wider, finer grid, the module at T64 L48 G24
  for three). Every large error is on a realization far from the data:
  where the exact log-likelihood is above -100, the module is within 0.46
  nats at worst, importance sampling standardized per realization (each
  realization's own scanned centre and width, its own face and share
  proposals, adapted twice by weighted moments, K = 1 024) within 0.42, the
  shared nodes at T32 L24 within 8 (0.35 above zero). Below -300 every
  method misses modes by tens to hundreds of nats, the module's default
  rule up to 250 against its own large rule, and standardizing does not
  help: the shift's posterior is narrow and multimodal there, and what sets
  the error is how far the realization is from the data, not how widely
  the realizations spread. Starting the module from the scan's best point
  plus three Gauss-Newton steps cut its worst error there from 230 to 79
  nats at -300 to -1000 and changed nothing above. The shared nodes' error
  does track the spread ratio (the realizations' spread over one
  realization's width): under 1 they match the module (5e-3 at worst
  against 0.1), at 1-1.5 1.3 against 0.45, past 3 7-220.
- *Adopted for 0.10.15* (2026-11-21, the user's call, irrespective of the
  ratio: far from the data the larger errors should be harmless): the scan
  start and the shared nodes, T32 L24, in `stats/censored.py`. Against the
  references (`verify.py`, `percell.py`), the worst error by the exact
  log-likelihood was 0.35 above 0 (was 0.45), 8.1 at -100 to 0 (was 0.46),
  32 at -300 to -100 (4.3), 160 at -1000 to -300 (230) and 83 below (250).
  Gradient p95 went from 0.16 to 0.29 above 0. The 8.1 and every error above
  1 between -300 and 0 are at spread 3 (m1 8.1, m2 5.5-15, m3 1.6-32).
  T64 gives 0.84, 1.0 and 2.5 above -100, and 7.0 at worst above -300;
  L48 changes nothing. A traced training step (`timetraced.py`, CPU, the
  median of five): one hidden part 0.055 s either way (T64 0.073), two
  0.069 s against 0.232 (T64 0.099), three 0.39 s against 3.2 (T64 0.77);
  over the 12 cells 2.07 s against 13.85, T64 3.76. Tracing costs 200-260 s
  per shape under every rule. T32 kept as the default (the user's call,
  2026-11-22): T64 halves the gain with three hidden parts for its
  accuracy at spread 3.
- Looked at and unlikely to fit: Smolyak sparse grids (Heiss and Winschel
  2008) and simplex cubature (Grundmann and Moller 1978) both assume a
  smooth integrand, and these faces have edges where a part vanishes and a
  density singular at zero; a saddlepoint density of the hidden parts' sum
  is the convolution without links, but its error with two or three
  summands and an atom at zero is percent-sized. Fewer inner-pair nodes
  (Jin and Andersson 2020, Biometrika 107(3)) not tried.

**The split criteria that lost to coherence** (2026-10-29, item M on
refinement). Scored on four known fields (the pod, the ore body, the rock
plane, a rough random field; 8 and 20 realizations; coarse blocks and
blocks half their size) against Run 12's far blocks, by the benefit a cut
buys against the field (`docs/benchmarks/split_coherence.py`):
- *The contrast* -- the largest difference across a block's sub-blocks in
  the probability of being above the cut-off, at least a half and above
  an exact binomial noise floor. Built first. The floor, taken at its
  worst (sub-blocks independent), was 0.70 at 20 realizations and left the
  pod's shell uncut (99 blocks against 533, 14 750 m3 on the wrong side
  of the field against 12 750); at a fixed half it still lost 2% there and
  passed none of a gradual rock contact, whose probabilities move at most
  0.26 across a block though its realizations agree (coherence 0.24 to
  0.68). How *far* the field moves across a block is not whether the
  model places it.
- *The F test of the sub-blocks alone* -- with 200 realizations a tiny
  real gradient in unsampled ground is significant, and it marked 1% of
  Run 12's far blocks; an effect size is needed, which is the coherence.
- *The within-block share of the variance* (dispersion over the total) --
  100% of the far blocks pass any threshold the worthy ones pass.
- *The same measures on the indicator of the cut-off* -- lose benefit at
  thresholds the values keep it at.

**A plain cross-covariance at certain inputs -- not worth it** (2026-10-29,
item L's 6). The first layer's `covariance_matrix` builds the
uncertain-input normalization (`total_var`, the determinants, a `norm` of
exactly one) at inputs whose variance is zero. A training step that reads
`_plain_covariance` there instead, against the step as it is, three
repeats each (`docs/benchmarks/compute_review.py`, the `step` and `plain`
parts): Walker (one node, 200 iterations) +1.4% on the CPU and +0.9% on
the GPU, slower; chapter 15's experts (761 batches) -1.3% on the CPU and
-5.1% on the GPU. A twentieth of an expert model's step on the GPU and
nothing elsewhere does not pay for a second path through every GP node's
cross-covariance.

**The conditioned quadrature's two loops merged into one -- not worth it**
(2026-10-28, item L's 3). `_mixture_moments` runs `sums` and `root_sums`
as two `_chunked_sums` loops in a prediction, both computing the component
kernel and `ksk`. Answering the root loop with zeros, which bounds what a
merge could save, moved a prediction batch 0.8% on chapter 17's walked
model on the CPU, 0.7% on the GPU, and -1.1% on the GeoScape walk network
on the CPU (`docs/benchmarks/compute_review.py`, the `roots` part): the
duplicated kernel is not where a batch's time goes.

**Four cheaper forms of the conditioned quadrature -- rejected** (2026-11-01;
`C:\Users\Public\qm`, under "The quadrature's rule should follow the input").
- **`k S kᵀ` by `matmul` in place of `einsum`**: 1.0-1.4 of the time on the CPU
  and 1.0-1.15 on the GPU; the `einsum` is not the cost.
- **One Gram matrix per row, then one trace per output** (`n q m²` once, not per
  output): it cannot clamp node by node, which is up to 19 times the variance,
  and it is no faster at one output (Walker 2.1x slower on the CPU).
- **A rule turned at random each step** (Genz and Monahan's stochastic
  spherical rules, the radii left fixed): the mean of 16 turns is as far from
  the reference as one turn (gradient 0.131 against 0.133 on the folded section,
  0.492 against 0.493 on Walker). The error is in the radii, and turning does
  not move it.
- **Cubatures of fewer nodes for the same degree** (Möller's 12 at degree 7,
  rings of 7, 16 and 21): no better than the Hermite grid of the same size on
  the deep cases, whose integrand has a kink. Rings of 36 at degree 11 did beat
  the 49 on the folded walk (p95 0.35 against 0.79) and are the one worth a
  second look.
- Also mixed, and not adopted alone: a Hermite grid over only the uncertain
  coordinates beside certain ones. 0.75 of the time; better than 64 Sobol
  nodes on the folded section (median 4e-4 against 0.009), worse on Walker
  (gradient 0.087 against 0.018).

**Repairing the conditional variance's clamp -- rejected** (2026-11-02;
`C:\Users\Public\qm\neg`, theory in the research project's
`Spatial cross-validation/report/kq_closure.tex`). `1 - k_q (K + D)^-1 k_qᵀ` at
an input node is a simple-kriging variance on weights solved with the wrong
covariance, the expected `K` where the node's own is `K_q`, and it goes negative:
at a fit on the folded section the unclamped mean is -0.039 on the GP on a GP,
and 76% of rows are negative across their nodes. The clamp is what keeps the
objective a number, and an active clamp shows the family it would bound is not
a distribution there, so the objective is not a bound. Every repair removes the
negatives and predicts no better. New-hole log score on the folded section,
Gaussian leaf, 2000 steps, seeds 2026, 1, 2, 11, 12, 13:

| Arm | GP on a GP | Beside the coordinates | Walk |
|---|---|---|---|
| the clamp (the package) | **-9.02** | **-5.22**, 3 of 6 in the -2 basin | -9.18 |
| the kriging variance of the same weights (K1) | -10.08 | -8.05, none | -9.09 |
| K1, one CG step on the weights, mean and variance | -10.81 | -9.34, none | -9.54 |
| K1, three CG steps | -10.17 | -8.23, none | not run |
| `K_q` whitened per node, shared `S_w` | -10.76 | -8.76, two seeds, none | not run |
| first moment only, no spread | -10.75 | -9.37, none | -10.25 |

K1 and the steps lose to the clamp on 5 of 6 seeds on the GP on a GP and 4 or 5
of 6 beside the coordinates; on the walk K1 ties (3 of 6) and one step is
slightly behind. The steps cap the largest node variance (2.2 to 0.99 at the
first fit), so the tail nodes are not why K1 loses. `K_q` per node cost 160x the
clamp a step. With the hyperparameters trained, K1 narrows the hidden layer
(sd/range 0.204 to 0.065) and raises the noise (0.279 to 0.312, and 0.153 to
0.237 beside the coordinates), the opposite of the report's toy, whose
hyperparameters were fixed. Why the clamp's objective finds the better basin is
open. The kernel was Gaussian throughout; only three Matérn 3/2 seeds ran, for
the clamp. `network.py`'s `_mixture_moments` and `models.py` should stop calling
this quantity a bound; not done yet.

**Whitening the second moment into one-dimensional quadratures -- rejected**
(2026-11-02; `C:\Users\Public\qm\neg\q1.py`). With independent input
coordinates and a Gaussian kernel component, `E[k_i k_j]` factors over the
coordinates into closed one-dimensional integrals: it matches 101 points per
coordinate to 1e-15, and 7 points per coordinate equal the 7x7 grid to 8e-16.
It computes the expectation, so it cannot clamp node by node, and the raw
conditional variance is negative for whole rows (shares 0.76 on the folded
GP on a GP, 0.99 on Walker, 0.58 on Matern 5/2, 0.50 on chapter 17). It is also
slower at these sizes: 0.061 s against 0.025, 0.351 against 0.101, 2.166 against
0.070, 4.03 against 0.397. The spread's quadrature error stays (3e-3 to 9.5e-3).

**The second moment over certain inducing points (the "middle ground") --
rejected** (2026-10-24). On a GeoScape network of three GP nodes reading a
`GPWalk` (4429 rows, 32 experts, a likelihood mixture) the profile put 83%
of a training step's op time in the conditioned quadrature
(`_conditioned_sums`): the inducing inputs conditioned on each quadrature
node of the input, `[n, nodes, m, d]` arrays a reader. The middle ground
kept the joint first moment and took the second moment, and the pathwise
realizations, with the inducing points at their means -- the certain-points
route, a plain kernel at the realizations (a switch, since removed). It is
fast and looks harmless in-sample:
- a training step 6.09 s against 2.60 (mean 7.72 against 2.98), the bound
  over the same eleven batches within 0.01-0.18%, the middle ground's
  always higher;
- at fixed parameters, predictions at 500 data locations moved a median
  0.0003 sd, 0.015-0.022 sd at the 99th percentile, 0.4-0.9 sd at worst on
  a few grades; probabilities 0.9 points at most.
Scored on the folded section's 200 new holes (`expected_kernel.py`, seeds
2026, 1 and 2, 2000 iterations, the walk network and the GP on a GP) it is
worse on five cases of six, a log score of -3.4 a hole on average, and its
intervals too narrow:

| seed | network | score a hole | calibration (1 right) | realizations/variance | bound |
|---|---|---|---|---|---|
| 2026 | walk | -9.16 / -10.17 | 1.43 / 1.50 | 1.00 / 1.00 | -102.0 / -119.1 |
| 1 | walk | -11.74 / -11.25 | 2.23 / 2.12 | 0.99 / 1.00 | -68.2 / -73.4 |
| 2 | walk | -2.46 / -8.47 | 0.69 / 1.79 | 1.00 / 1.40 | -63.2 / -82.5 |
| 2026 | GP on a GP | -7.03 / -12.56 | 0.76 / 1.96 | 0.98 / 384 | -150.5 / -138.3 |
| 1 | GP on a GP | -11.99 / -13.14 | 1.62 / 2.26 | 0.97 / 72 | -168.0 / -121.4 |
| 2 | GP on a GP | -9.55 / -15.88 | 1.35 / 3.24 | 1.01 / 18 | -143.7 / -63.5 |

(conditioned / middle ground). On the GP on a GP the bound rises by up to
80 while the held-out score falls: the inducing points' spread dropped from
the second moment makes the model tighter than its data allow, and the
bound rewards it -- a check on the training data alone would have taken
it. Its realizations lose the moments (18-384 times the variance), the
refresh still sizing `alpha` and the solves for uncertain inducing inputs;
consistent, the refresh would treat them as certain too, which is the
marginal rule's position the joint rule was built to leave. The step's cost
is the conditioned quadrature's work, and it is worth what it costs.

**Single precision past the quadrature -- rejected** (2026-10-24, planned
and run the same day). After the conditioned quadrature's arrays went to
float32 (0.9.8), two more places looked large enough to follow, under the
same option:
- **The realizations' feature products** (`_pathwise_simulate`'s `draw`:
  `k · root_prior`, the residual, the closing sum over the ~1025
  features). In float32 the residual `phi_h - projection`, a difference of
  two terms of the features' own size, moved a realization by 5e-5-9e-5 of
  the spread between realizations, against a gate of 1e-5 (the quadrature
  alone: 3.7e-7); kept in float64, the rest passed at 1.4e-6 -- and bought
  nothing. A prediction of the GeoScape walk network at its 4429
  locations, 10 realizations, on the RTX 4060 Ti: 1238 s in float64, 972 s
  with the quadrature in float32, 975 s with the features too.
- **`ksk = k (K + D)^-1 kᵀ`**, the `O(n · nodes · m² · size)` einsum the
  conditional variance `1 - ksk` comes from, behind a per-expert guard
  (`eps · ‖(K + D)^-1‖₂ · |k|²` under 1e-4 of each row's conditional
  variance). Measured at eight draws of the input on 400 of each model's
  own locations, TF32 off:

  | model | m | `‖(K + D)^-1‖₂` | guard clears | worst change where cond > 1e-3 |
  |---|---|---|---|---|
  | GeoScape walk network, 128 expert calls | 185-227 | 0.47-2.5 | 100% | 8e-6 |
  | folded section, GP on a GP | 30 | 6.3 | 21% | 6.7e-4 |
  | folded section, walk | 30 | 14 | 6% | 1.4e-3 |
  | chapter 17's walked model | 617 | 61 | 0.7% | 1.8e-2 |

  The gate was 1e-4: wherever data sit near a reader's inducing points the
  inverse grows and float32 loses the conditional variance, and that is the
  case a model is built for.

**Two traps on the way, both measured**: on the GPU
TensorFlow runs float32 matmuls in TF32 by default -- `k · root_prior` 2.9e-4
from float64 with it, 7.5e-7 without; the switch is read when a kernel runs,
so turning it off for the length of a call works on traced functions. On the
CPU oneDNN's batched float32 matmul is wrong past a contraction of about
20 000 (tensorflow/tensorflow#129498). The shipped float32 quadrature is
elementwise with reductions and meets neither; anything that adds a float32
matmul must handle both.

**A confident variational start (`delta` 0.01) as the default -- rejected**
(2026-10-21; the folded-ore ablation's finding carried to the manual). On
the folded section under the joint rule a small starting `delta` selects
the fold (one body, limbs 1.00) where the default start settles on five
blobs at a better bound, so every chapter of the manual was run with every
variational node's `delta` starting at 0.01 (`BasicGP`, `MultiStructureGP`,
`GradientConstrainedInput`, and `cross_validate`'s fresh state with them;
worktree `geoML-confident`). All green, and worse where it was scored:
Walker's out-of-fold rmse 220.8 -> 267.1 and CRPS 125.9 -> 152.1 (both
+21%; the folds started confident too, so this mixes the training start
with the short fold refit -- but the trained model's own maps changed,
smoother and striped, the median's top 1200 -> 950); Jura's held-out
metals 1-6% worse in rmse on five of seven, CRPS a draw, rock kappa mixed
(Argovian 0.79 -> 0.73, Sequanian 0.62 -> 0.69). Goodness rose everywhere
(Jura 0.61-0.75 -> 0.68-0.82, Walker's conformal cut 0.847 -> 0.903): the
confident start buys calibration with wider intervals, not better
predictions. Chapter 17 is the decisive one: the deep model's walk moved
points 0.09 ranges at most against 0.38, and its contact came back as the
stationary model's tubes along the holes (113 755 m2 against the default's
one sheet, 193 518 m2), its first bound near -35 000 against -9 000. The
fold the small start finds on three holes is a basin of that section, not
a better start in general; `delta` keeps starting at 1.

**Reading a moment-trained deep network by draws -- rejected**
(2026-10-16; the first step "Propagate individual realizations" planned).
The model trained on the moment bound, read through draws of its hidden
layer instead of its moments: -12.62 a new hole against -8.99 on the folded
section's GP on a GP, -11.46 against -11.12 beside the coordinates. The
moment bound reports 10-32% of such a model's own variance, so training
leaves the hidden layer uncertain at no cost and the exact read charges for
it. A deep model is read the way it was trained.

**One `K` read through whole draws of the parent -- rejected** (2026-10-30;
prototype and setting under "A GP node reading whole draws of its parent").
The literal form of computing the expected kernel through realizations:
`K` the mean of `k(Z_s, Z_s)`, or the package's own, with `f_s = k_s alpha`
and `v_s = 1 - k_s (K + D)^-1 k_s'` at each joint draw. At a model the
package trained, against 16384 draws, the mean agrees to 0.006 and 0.003
sd, but the package's variance is 0.057x (GP on a GP) and 0.446x (beside the
coordinates) of the draws', nearly all of them the spread of `f_s`. With
`C = Cov[k(h, Z) | h]` and the clamp ignored, the draws exceed the package
by `E_h[alpha' C alpha - tr((K + D)^-1 C)]`: `alpha` has large cancelling
entries that cancel only for the averaged kernel, and the package integrates
`Z`'s remaining spread inside the kernel before squaring. Sampling that
spread away needs per-location `Z | h`, the same `[n, S, m, d]` arrays the
quadrature holds. Trained on it the hidden layer is priced out: new-hole log
scores of -11.13 to -11.64 on the GP on a GP (the package -8.71, the flat GP
-12.2) and -10.28 to -10.76 beside the coordinates (the package -6.14 on the
same three seeds), whether `K` was the package's, the mean over the same 16
or 64 draws, or the mean over 256 draws of its own. `[[1, k_s], [k_s', K]]`
need not be positive semi-definite either, so `v_s` needs its clamp and no
joint model was shown to stand behind the bound.

**Natural-gradient steps for the experts -- rejected** (2026-10-09; Level 2
of `report/design_dual_parameter_geoml.md` in the research project
`OneDrive\Claude\Research\Batched experts\`, record in its
`report/results_2026-10-09_natural_gradient.md`, prototype in
`experiments/natural_gradient/`). The idea: replace `train_by_expert`'s
per-expert AMSGrad on `alpha_white` and `delta` with a natural-gradient
step in the site natural parameters of the family `BasicGP` already uses
(`S = (K^-1 + diag r)^-1`, `r = 1/delta`), taken on the stored
coordinates, warmed up and then held as Salimbeni et al. (2018) do, in the
hope that a step that never decays would end the late rise of item 1
above. On the whole data the direction is right (the bound's slope along
it 55 237 against 55 239 predicted) and gains 15 times the plain
gradient's best step (90 nats against 6 after 10 epochs). But the bound
takes steps up to rho = 0.03-0.1 only, whether one expert moves or all
sixteen, and loses 850-25 000 nats at rho = 1, the conjugate case's
one-step optimum: the blend is not conjugate. Batched, a step divides the
batch's gradient by the expert's KL share (about 1/20 at 4 visits), so the
stable rho is the whole-data limit times that share: 0.001 trained, 0.002
and above diverged. At that step an expert moves about 2% of the way to
what its batch implies and falls behind. J = 16 synthetic field, seed 1,
60 epochs, rmse / CRPS: at 4 visits AMSGrad 0.088 / 0.128 against 0.134 /
0.143; at 16 visits 0.096 / 0.130 against 0.132 / 0.142 (rho = 0.0005);
19% more time per epoch. The late rise stayed: with no clock to decay,
rmse rose from epoch 40 to 60 by 0.010 and 0.020 (rho = 0.0005, 0.001)
against AMSGrad's 0.008, so the experts' decaying rates are not the whole
of item 1 (one seed). Adam normalizes each coordinate's step, which keeps
a batch's extrapolation to the whole epoch from compounding; a scale per
inducing point rather than per expert would need per-datum sites, the
note's Level 3, whose full-covariance family is the `FullGP` measured
below as no gain held out. The note's Level 1 (storing a site mean in
place of `alpha_white`) only changes the coordinates Adam sees, where
whitening is the better-conditioned choice; it goes with Level 2. Stepped
in `r` itself, `r` went negative from rho = 0.1; in `log r` it stays
positive.

**Experts that keep to their neighbours -- done** (raised 2026-10-02,
measured and replaced 2026-10-08, 0.8.8). `inducing.experts` lent an
expert points far from its own cluster. Both suspects were real: the cap
at n/k in `_balanced_labels`, placing points one at a time, filled the
nearby clusters first and sent the last points to whichever cluster had
room -- whole cores of 25 assembled from leftovers at 20 experts -- and
borrowing by the core's Mahalanobis distance from its centre, the
ellipsoid of a cluster along a drillhole, reached past the neighbours down
the hole's line. Measured (`docs/benchmarks/expert_overlap.py`, which keeps
the old algorithm) on 500 k-means points of drillholes with uneven density
and on Tom East's assayed holes, against three compact algorithms with a
+-10% size band and borrowing by Euclidean distance to the nearest core
member -- trading points after the cap, a size-bounded k-means assignment
solved as a transport problem, and recursive bisection along the
principal axis. Worst over the experts, at 20 on Tom East: a core member
6.22 median radii from its centre and an isolated one 21.8 core spacings
from its nearest fellow, against 2.64 / 6.51 trading, 2.17 / 2.86
transport and 3.58 / 18.0 bisection; borrowed points' median gap 2.13
spacings against about one for all three. The held-out score of a rock
model (three seeds, which barely differ since a layout is one per
algorithm) did not decide it: transport best at 5 experts (AUC 0.896
against 0.875), worst at 20 (0.799 against 0.825), trading and bisection
between. The figures showed transport's cores tiling the field and
following the holes, and the user chose on geometry. `experts` is now
k-means with the transport assignment (`balance=0.1`), each point's 8
nearest centres as its candidates -- 6000 points in 64 experts 45 s to
10 s, the same assignment wherever that is feasible, the full problem
where not. **Borrowing is spread over the neighbours** (the user's rule):
up to `ceil(overlap x own)` points, one from each neighbour a round, that
neighbour's nearest to the core, nearest neighbour first; a neighbour is a
cluster some member faces as its nearest point outside, or that faces it.
Borrowing by nearness alone left most touching experts sharing nothing --
on the drillhole case at 20 experts, 28 of 44 touching pairs at overlap
0.1, 17 at 0.2, 6 still at 0.5 -- since every point came from the one or
two nearest neighbours. Spread, 12 of 43 facing pairs at 0.1, where an
expert of 25 points borrows 3 against up to six neighbours, and none at
0.2 or more: the rule reaches every neighbour once an expert is large
enough for its overlap. Tests in `test_experts.py`: the band, even
borrowing, every facing neighbour shared where the budget covers them,
and compact cores along the drillhole case, which the old algorithm
fails. On the way, prediction by expert was found drawing other normals
for a GP of two outputs wherever experts differ in size -- a slot drew one
array at the padded size where `simulate` draws each expert's at its own,
and a draw fills its array in order -- hidden while experts were equal;
the slots now gather each expert's own draw.

**Mesh sets — done** (2026-09-11, 0.6.10). `geoml/data/meshsets.py`;
design record `docs/mesh-sets.md`, measurements
`docs/benchmarks/mesh_sets.py`. The gate the item set, on the Assen block
model (908 237 blocks, 25 realizations, eight workers): the prediction's
four FeO_total shells cross each other by 1.8e-15 m³ as contoured and no
realization's by more than 7e-15; simplified to 1 m and nested again, the
nesting took nothing back -- so `repair` stays off by default. A
realization costs 59 s in one process at four cut-offs, 27 s each on eight
workers; the Fe set took 800 s whole, the six rocks 1024 s, the largest
worker 6.8 and 9.1 GB. What the set measured: the prediction's shell at
0.85 holds 1.42 Mm³ where the realizations hold 1.65 / 2.18 / 3.00
(P10/P50/P90), smaller than 23 of the 25, while at 0.6, below the median
grade, it is larger than three in four -- the smoothing a mean field does
at either tail -- and every realization holds more BIF than the prediction,
by a third at the median. The rock set's prediction bodies overlap by 0.008%
of the model and leave 0.1% uncovered, mostly the box's rounded edges; a
realization's overlap by 1.1% and leave 0.8% (an open item in §4). Found
and settled on the way: a band between two shells closed against the same
face touched itself, which geoML's welding read as a `Mesh3D` -- fixed in
the booleans (`_separated`); and a contour meeting its own cap edge-on,
which a set now retries a hair off its level, recorded as `nudge` (7 of
the 104 Fe meshes needed it, one at 1e-4 of the span, and 8 of the 156 rock
bodies, of which one did not close even so). The item as filed asked for tonnage from the
realizations' own bands too: that is `realization_table`, opt-in, since it
asks the blocks near every band of every realization about their
sub-blocks.

**Solid booleans through manifold3d — done** (2026-09-10, 0.6.10).
`docs/benchmarks/manifold_booleans.py` and `manifold_features.py`, on the
six Assen rock shells (325k–681k triangles each, at mine coordinates). The
bodies go to manifold3d welded, in double precision and in the pair's
local frame, and a status other than NoError is raised rather than
returned empty: the 15 pair intersections, a union and two differences
took 15 s against the signed-distance grid's 141 s, with no crash in 54
isolated calls, every answer a consistent `Solid3D`, and the block shells
that crashed VTK's filter pass in-process. The rocks meet along films
thinner than the grid's 1.1–1.75 m step, and its 14 non-empty
intersections read 5 to 5231 times the exact volume, or next to nothing
(0.0002 m³ against 1.70); the union and the differences agreed to
0.01–0.44%. **Not the `pyvista-manifold` accessor** the item asked for:
it casts to float32, and gave inconsistent meshes in 4 of 18 jobs in the
local frame and 15 of 18 at mine coordinates, so its pyvista 0.48 floor is
not needed either. **Nothing else of Manifold's replaces geoML's own**:
`Manifold.simplify` is 20–60 times faster but strayed past its tolerance
on real shells (at 0.5 m, 0.88–0.97 m out and 1.1–2.7 m back; at 2 m up to
5.4 m out and 14.6 m back, and an inconsistent mesh on Hematite);
`decompose` finds `split`'s pieces but costs as much once they are handed
back, and takes solids only; `level_set` wants a function rather than
samples and ran 5–8 times slower than flying edges, for half the volume
error at twice the triangles. Measuring the films exposed `signed_volume`
summing about the world origin, fixed the same day (a millimetre film 23%
off at a northing of 7,000 km). What the comparison found open in
`simplify` is an item of its own in §4.

**A vector variable's components never received their latent moments —
fixed** (2026-09-10, 0.6.10). `VectorVariable.update` now forwards `mean`
and `variance` when the model says the latent columns are the components'
own (`elementwise=`, from the likelihood's warping); a rotation or a
projection leaves them NaN rather than mislabel a mixed column, and a
composition's parts stay None by design. `test_plots.py`, both ways.

**Sibling GP nodes drew the same whitened normals — fixed** (2026-09-10,
0.6.10). Measured 0.995 cross-leaf correlation of the latent realizations
on Jura, 0.000 with the seed offset; the node's name, numbered within the
tree and replayed by a save, is now folded into the seed at the one draw
function; under the Sobol rule it also permutes the realization order per
node, since two linear-matrix scrambles of one sequence stayed paired at
0.37; under 0.2 after, both rules, replay kept, `test_leaves.py`. The experts of one node still share their normals
across the overlap, deliberately.

**Jura's metals: the likelihood is the lever, not the link** (2026-09-10).
The parametric links were the first recommendation for copper's fan at
three times the data under the epsilon-insensitive likelihood; measured,
none of them fixes it (Box-Cox 3.2, Yeo-Johnson 2.2, robust ZScore 2.7),
and trained to 1200 iterations the excess spreads to six metals
(1.3–2.6×). A Laplace tail through a log-like link has a second moment
with a pole at `2·sigma_log/c_rate = 1`; copper sat at 0.956. The
multivariate Gaussian on the same chain puts every metal within 0.97–1.41,
goodness 0.86 → 0.96, rmse equal, CRPS within 1%, confirmed on the true
held-out set — chosen against a bound 200 nats lower. The two-scale
mixture's tight fan is under-dispersion (goodness below the baseline at
64 draws); not recommended. Three skeptics; record in
`docs/cross-validation.md`, `docs/benchmarks/jura_noise_footing.py`.

**Measurement samples on rotated nodes — done** (2026-09-09, 0.6.10).
The strata's midpoints carried 35-47% of `EpsilonInsensitive`'s noise
variance on Jura's Pb, Cu and Cr at the default 32 nodes and put one
noise value on every location of a column. Rotated modulo one by a
uniform per location, component and realization from the model's seed:
the samples' warped-space variance at 0.985-1.014 of the law's on every
metal and on Walker, their variogram on the lifted ground fan (Zn
0.97-1.00 by lag, Walker 0.999-1.001) where it sat 1.3-2.8x below,
locations decorrelated, batch invariance kept. `test_measurement_samples.py`.

**The variogram figure's noise lift is exact; the gap it shows is the
model's** (2026-09-09). The fan is the ground realizations (noise
integrated out) raised by the pair-averaged `noise_variance`; against an
honest Monte Carlo measurement fan (noise drawn independently per location
from the fitted likelihood, back-transformed) the lifted fan sits at
0.993-1.002 on Walker and 0.95-1.03 on every Jura metal under Gaussian and
epsilon-insensitive likelihoods with a spline warping, within Monte Carlo
noise at every lag, three measurers each audited and re-run by a skeptic
at another seed. Nor is in-sample conditioning the gap: the same fans on
the out-of-fold container move by 0.02-0.05. What remains is the model's
own total variance (Walker: noise 0.88 of the sill plus ground 0.48, a
fresh measurement scattered 1.36 times the data). Record in
`docs/cross-validation.md`.

**The leaf-only refit leaks, and more than the warm start** (2026-09-09).
`refit="leaves"` — re-initialize and refit the variational state of the
terminal GP nodes only, the interior kept as all the data taught it, the
author's proposal that the interior encodes the spatial pattern and the
conditioning to data happens at the leaves. On chapter 16's Jura tree
(the displacement field the interior), five spatial folds, three seeds:
rmse/sd 0.80 against the scratch gold's 0.99 and the warm start's 0.92, rock
out-of-fold accuracy 0.91 against 0.83 (in-sample 0.97). The same refit
from an interior trained on the fold's rows alone scores 1.00 — the gold.
The field remembers where the held-out holes put the contacts, and
freezing it keeps that memory intact where warm training lets it drift.
Kept as a diagnostic, not a score; E2 in `docs/cross-validation.md`.

**Independent trees work, and the bookkeeping join is gone** (2026-09-05).
Two leaves on roots of their own — a `BasicGP` on 40 k-means inducing
points for the rock type, another on 120 for the seven metals, no join
anywhere — against the same two leaves on one shared root of 120, on Jura
held out, three seeds, 600 iterations: the metals identical (rmse/sd 0.949
against 0.950, crps/sd 0.477 against 0.478), the rock five points of
accuracy worse (0.630 against 0.680) on its own coarser tree, the bound
lower by the same token (−6167 against −6122), and the two-tree model a
third faster to train (33 s against 44 s). So a tree costs what its own
inducing set costs and affects only the variable it carries, which is the
property the drillhole-tree-plus-geophysics-tree use needs. Two facts from
the way there: a terminal `Stack` already joined two trees (it propagates
no inducing points, so nothing can sit on it), while a terminal
`Concatenate` over two roots raises, its `root` being `None`; and the old
single-node path survives the refactor to the last bit — twelve iterations
of the manual's Jura model, same bound before and after.

**A full-covariance variational family is not the answer to interval
tightening — a richer family makes it worse** (2026-09-02). A `FullGP` with
a full whitened Cholesky per output reached a higher bound than `BasicGP` at
every size of the Jura ladder, and its held-out intervals came out *tighter*
still, coverage lower (0.87 → 0.80 at 625 in four experts), rmse worse once
divided into experts. It was also 4× faster to train at 1225 points. So a
better family is cheap and buys nothing here: the saturation is the bound's
own optimum on this data. Prototype deleted.

**The intervals keep tightening past 625 inducing points, but toward an
asymptote — and on Walker it is not a defect** (2026-08-19). On Jura,
predicted-sd/data-sd falls per doubling by 0.045, 0.044, 0.033, 0.020,
0.010, flattening toward 0.75 with coverage settling near 0.86. Over the
extended ladder Jura's accuracy is no longer flat — rmse/sd 0.937 at 169
inducing points to 0.967 at 2401, monotone and far beyond the seed spread —
so past roughly the data count this data set shows mild genuine overfitting.
None of it appears on Walker, where rmse/sd improves across the whole ladder
and coverage never crosses nominal.

**Gradient-free training, against three conditions** (2026-09-03). The
memory saving holds, for the ranges only: off the tape they cut peak GPU
memory 152 → 40 MiB and the step 302 → 202 ms on a 16-expert model. Better
optima do not: the bound's profile along the range is unimodal on Jura and a
flat plateau on Walker, with Adam sitting on the optimum in both — no hidden
basin for a search to find. The better *held-out* optima sit off the bound's
peak on both, which a bound-driven search cannot see. Ruled out along the
way: evolution strategies and SPSA over everything, whose gradient-estimate
variance grows with a dimension that here is thousands to millions.

**The `Isotropic` range floor does not bind** (2026-09-03). The pinning that
raised the question was an artefact of a profile that froze the kernel's own
ranges. With them free the range never sits on the floor, and every
held-out score is equal or a hair better at the current floor than at any
lower one.

**Variogram-based kernel initialization — rejected** (2026-08-19, the
author's call): "too much work for something this library exists to
replace." The ELBO is the fitting surface; the experimental variogram stays
a *check*, never a fitting target, not even as a start.

**MAF, min/max autocorrelation factors — shelved** (2026-09-03) "until I'm
proven wrong". A warping acts on the outputs alone and never sees the
coordinates, while MAF's lag-h side presumes a stationary cross-covariance;
the latent network need not be stationary and in this package's spirit is
not expected to be, so a spatial assumption baked into an output transform
is the wrong layer for it. Reopen only with a measurement showing an MAF
start beating the existing ones on a non-stationary case.

**Flow warpings are correct but not superior** (2026-09-01). Both the
continuous normalizing flow and the tensor-product variant are right on
every test; the CP flow is the best Jura arm on rmse, neither wins Macpass
against the marginal chain, and they cost 4–10×. The standing
recommendation stays one initialized marginal transform.

**OMF as the interchange route — dropped** (2026-08-12). The package on
PyPI is from 2019; v2, the only spec with sub-blocked models, has been at an
alpha since 2021. Forking it or launching a new format was raised and
rejected by analysis: a format's value is its readers, a fork moves no
vendor's roadmap, and the maintenance tax lands on the hours the modelling
needs. CSV is the only universal route for sub-blocked models.

---

## Refused without measuring

Each of these is refused on a structural mismatch, which is a weaker kind of
no than a number. Revisit if the premise changes.

- **MPS / training images.** No likelihood, no parameters, conditioning by
  pattern search. Importing it means carrying a second, incompatible
  inference story beside the ELBO. This package's answer to curvilinear
  structure is a deep GP or a flow, inside the objective it already has.
- **Graph-based LVA distances.** Non-differentiable, and the shortest-path
  metric is not Euclidean, so the induced covariance is not positive
  definite in general. Superseded by the `AnisotropyField` route above.
- **Hermite polynomial anamorphosis.** The spline warping is better
  conditioned and exactly invertible; Hermite adds tail oscillation and a
  truncation order to tune, for nothing needed here.
- **Hermite expansions for change of support** (refused 2026-12-08,
  `docs/support.md` D1). The discrete Gaussian model generalized to any
  warping. It cannot support the compositional likelihoods in general: a
  part's zero on a support depends on the whole field inside it, not on the
  support's average alone; the simplex back-maps' thresholds are kinks a
  polynomial fits worst at the zeros; and the tensor expansion explodes (7
  parts at degree 6: 1716 coefficients, ~8×10⁵ quadrature points a step).
  Within-support simulation makes the same assumption without these.
- **A full-covariance expected kernel** (2026-12-08, `docs/support.md`
  D6). Support points are balls, which every rotation-and-scaling
  transform keeps diagonal, so the diagonal kernel is exact for them.
  Revisit if elongated pieces are ever needed.
- **IRF-k / generalized covariances.** The formalism exists to avoid
  estimating a trend one cannot afford to estimate, which is not the
  situation here; a mean function or a `Linear` node is more direct.
- **QKNA.** A diagnostic for a kriging neighbourhood search that does not
  exist here. The one piece worth stealing, the slope of regression, is what
  `prediction_scatter` already draws.
- **A warning when `set_limits` moves a value** (GeoScape's item 56,
  declined 2026-11-16). Limits given way to are how a range's constructor
  bounds yield to the ones an input reads off its inducing points, which
  every model does, so a warning would speak on most models about a value
  nobody chose. The workaround is GeoScape's own: after the call that sets
  the limits (building the model, or `set_limits` itself), read
  `parameters[name].get_value()` for every value the user typed and compare
  it with what was typed -- the parameter's name is the argument's, as the
  catalogue's `trainable.start` says -- and say so on the Run where they
  differ.
- **Heteroscedastic likelihoods** (dropped quietly after 0.3.3; recorded
  2026-12-09 from the Lab review). `HeteroscedasticGaussian` and
  `HeteroscedasticLaplace` read a second latent column as the log noise
  variance. Noise that varies with grade is the warping's job. Noise that
  varies with location alone is hard to justify, data that need it seem
  rare, and the likelihood would carry a second scale through the noise
  integration, `noise_variance` and `measurement_samples`, which is not
  worth maintaining. Reopen if a dataset needs it. The last code is in
  `Lab\geoML\geoML 2025_09_08\likelihood.py`.
- **User-chosen balances for compositions** (2026-12-09, from
  `Lab\geoML\geoML mk3\compositional likelihood ilr.py`). The
  log-determinant does not depend on the orthonormal basis, so no balance
  matrix has to be chosen. A learned low-rank basis is
  `CenteredLogRatio → RobustPCA`.

### Already here under another name

Written down because the survey kept rediscovering them, and because the
mapping is the manual's vocabulary bridge. Kriging and cokriging → the
posterior, `LinearCombination`, `MultiStructureGP`. Normal score →
`ZScore`/`Spline`. Sequential Gaussian simulation, turning bands, FFT-MA →
posterior simulation. Indicator kriging → `CategoricalGaussianIndicator`.
Logratio → `CenteredLogRatio`/`ScaledSimplex`. Capping and top-cuts → the
`Mixture` likelihood, which *names* the bad sample instead of truncating
everyone. Spatial bootstrap → the ensemble, directly. Cell declustering →
`math.geometry.declustering_weights`. **Uniform conditioning and the
discrete Gaussian model** need a specific note: the sub-block simulation
route is strictly stronger, needing no permanence-of-distribution
hypothesis, so the change-of-support likelihood above is the remaining
piece and DGM is not a reason to import anything. From the Lab review
(2026-12-09):
- A **Beta likelihood** for a share in (0, 1) → a two-part composition
  `(x, 1 − x)` under a simplex warping and a Gaussian, a logistic-normal
  (`ScaledSimplex`) or power-normal (`PowerSimplex`) law. `CensoredSimplex`
  also takes the exact 0 and 1 that a Beta cannot.
- A **presence-only (one-class) likelihood** → `AnomalyVariable`.
- **Curl-free vector fields from vector observations** → `StructuralField`,
  which that experiment became. Reopen if a dataset needs the vector field
  itself, or streamlines.
