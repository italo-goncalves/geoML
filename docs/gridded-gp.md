# Gridded GPs

*Planned 2026-10-23, not built. Branch `gridded-gp` (worktree
`geoML-gridded`), cut from `master` at 0.9.6. The research behind it is the
project *Kronecker GP* (`OneDrive\Claude\Research\Kronecker GP\`, workspace
at `72da7f6`): the NumPy prototype `experiments/kgp/` (about 10 000 lines),
its contract `docs/prototype-spec.md`, its decisions `docs/adr/0001` and
`0002`, and the report `report/main.pdf`. This record says what the port
keeps, what it changes, and why; the prototype and the report hold the
mathematics and the measurements, and are not repeated here. It joins the
"internals" pages when the first stage ships.*

A gridded node holds its inducing values at the points of a regular grid,
so that their number can match or exceed the data's. The prior over them is
Kronecker-structured, every kernel written as a positive mixture of
separable Gaussians; a location reads the field through cubic (Keys)
interpolation weights; the posterior is carried by one Gaussian site per
datum; and every operation is a structured product, a sparse read-out and
conjugate gradients, so no matrix of the grid's size is ever formed. The
vocabulary is in `CONTEXT.md`, section "Gridded networks".

## Why port it

On Walker Lake the prototype matched the exact GP (rmse 5.137 against
5.136) and beat SGPR by 2-6% at comparable time (E9); it is the exact GP of
its own interpolated model, to 7e-12 posterior standard deviations (E3).
Its advantage over an exact dense GP is memory, not time: none below about
1.4e4 data in 2-D, none reached in 3-D (E8). It was never compared with
geoML's experts, which is the report's main missing experiment. The
measurements were all on a 32-core CPU in NumPy; whether they hold in
TensorFlow, in float32, at the sizes the port makes reachable, is what the
port is for. The comparison with the experts is its last stage, on one
device, not a condition before it.

## Decisions

**A model of its own.** `gridded.GriddedVGP` stands beside `VGPNetwork`
and never inside it, and a gridded network never holds a scattered node
(the research's ADR-0002, kept). It shares the containers, the likelihoods
and the warpings, and it has `VGPNetwork`'s doors: `variables={name:
likelihood}` at construction, `predict(container, n_sim=None, where=)`
writing the same columns (`prediction`, `latent_variance`,
`noise_variance`, simulations, quantiles) so that every figure, mesh set and
`unpredicted()` works unchanged, and `geoml.progress` with cancel by raising.
Its own method is `train(epochs)`. A gridded tree beside a scattered tree in
one model -- geophysics beside drillholes, the case `CONTEXT.md`'s *Tree*
entry names -- is therefore not part of this work; it is a roadmap item of
its own, since it must say how a gradient-free and a gradient-trained part
train together.

**Trained without gradients.** Each epoch is an E-step, CVI updates of the
sites with the hyperparameters fixed, then an M-step, a Bayesian
optimization of the hyperparameters with the sites fixed. Every other
geoML model is trained by Adam. The roadmap's 2026-09-03 rejection of
gradient-free training does not apply: it measured the scattered VGP,
whose bound Adam already climbs to its peak. Here the objective runs
through conjugate gradients and stochastic Lanczos quadrature, where
automatic differentiation is numerically unstable (Wu et al. 2021, the
research's porting checklist), and the research measured the gradient-free
route working (E13). Improving the BO is later work.

- *E-step.* CVI at step 0.5 after five warm-up sweeps. Where more than a
  few percent of the sites clip or the bound falls, the step drops to 0.1,
  and past that the Gauss-Newton site update takes over. No Adam on the
  sites, which was kgp's fallback. The model reports which update each epoch
  used, because Gauss-Newton converges to a different fixed point with wider
  posteriors (E6) and which is better for assay outliers is not settled.
- *Site derivatives.* CVI needs, per site, the expected log-likelihood's
  derivatives in the latent mean and variance. They come from automatic
  differentiation of geoML's likelihood in those two moments -- a derivative
  local to one datum, not a gradient step on any hyperparameter.
- *M-step.* kgp's `bo.py` ported as it stands, in NumPy and SciPy (its
  surrogate is a GP over a few dozen points). Its box is each unfixed
  parameter's own bounds mapped through the parameter's transform, so the
  log of a positive one (narrowed, see below); an optimum on an edge of
  the box warns and names the parameter. The surrogate takes each
  evaluation's standard error as it is, not doubled as the research first
  did (its E15 found the errors accurate). On the quartz vein every hyperparameter ended on a bound and
  nothing said so. The objective is deterministic within an M-step: SLQ
  probes, correction draws and realization noise are drawn once per epoch
  from keyed seeds.
- *What BO searches, and in what box* (decided 2026-10-23). geoML's
  bounds were set for gradient descent -- `ZScore`'s mean is bounded at
  ±1e9 -- so: every `ZScore` link of a likelihood's warping is fixed after
  `initialize`, its scale being redundant with the node's amplitude and the
  noise; a constant prior mean replaces its location and is profiled out
  of the Gaussian objective in closed form, ordinary kriging's unknown mean
  at the cost of one more right-hand side; and every other unfixed
  parameter is searched over its own bounds intersected with three
  transformed units either side of its starting value (a factor of 20 for
  a positive one).
- *Networks.* BO is weak past about twenty dimensions, where kgp used a
  cooperative swarm, one sub-swarm per node. Stage 5 builds a cooperative
  BO, one block per node cycled with the others fixed, and measures it
  against kgp's cooperative PSO; PSO is ported only if the BO by blocks
  loses.

**float32 throughout.** Grids, interpolation, Kronecker products, CG and
Lanczos vectors, realizations, the Cholesky decompositions and the sums
that make the objective. Coordinates are centred in float64 before the
cast: at mine coordinates float32 snaps a northing to 0.125 m and errs
covariances by 1e-2 (`docs/mixed-precision.md`). The 2026-08-12 rejection
of mixed precision was of a float32 kernel matrix fed to a float64
Cholesky; here every dense Cholesky is of the site-space matrix
`I + B½WΣWᵀB½`, whose eigenvalues are at least one, though its largest
grows as one over the nugget, and Walker's fit drove the nugget to 1e-5.
**The gate decides**: at stages 1 and 2 the objective must agree with a
float64 reference within the SLQ standard error and never by more than 0.1
nat, and the posterior means and variances to stated tolerances. A path
that fails goes back to float64, that path only. The gate matters more
than usual because the optimizer exploits objective error: kgp's swarm
exploited log-determinant errors of 7 to 760 nats before the accuracy
policy was added. The likelihoods and warpings are float64 and shared with
every model, so the gridded code casts the latent moments up at the call
and the site derivatives back down -- O(N), against O(U) for the rest.

**The inducing grid is the user's.** `gridded.GP` takes a `spacing` per
axis, required, and an `extent`, by default the box of the data padded by
the two points Keys interpolation reads beyond it. Each range's lower bound
is `c·h`, the measured constant for its kernel at a 1% covariance error
(E2): 6.1 for the Gaussian, 9.8 for the Matérn 5/2, 15.0 for the Matérn
3/2. The Exponential needs 176 for 1%, impractical, and was usable at 50 to
100 on sparse data (E10b); its default is settled at stage 2, whose E9 gate
uses it. A fitted range on its bound warns that the grid is too coarse for
what the data want. Nothing chooses the spacing; a helper suggesting one
can follow once there is a measurement to found it on. A hidden axis's
extent is [-4, 4] for a unit-variance parent and otherwise the 0.1-99.9%
quantiles of the parent's realizations, taken again each epoch; the share
of locations clamped to it is reported.

**Realizations: random Fourier features, conditioned through the grid**
(decided 2026-10-23, the user's proposal). By Matheron's rule a realization
is a prior draw plus a correction, and the correction is the only part that
needs the grid: ``g_s(x*) = f_s(x*) + w*ᵀ Σ Wᵀ B½ A⁻¹ B½ (ỹ - f_s(X) - ε_s)``,
the prior draw ``f_s`` read at the data ``X`` and at the prediction ``x*``,
``g_s`` the posterior realization.
The prior draw is random Fourier features, exact for the kernels used here:
each is a positive mixture of Gaussians, so its spectral density is a
mixture of Gaussians -- a component ``q`` drawn with probability ``w_q``, a
frequency from ``N(0, 2 ρ_q / r²)`` along each rotated axis -- redrawn for
every realization so that the ensemble's covariance is the kernel's in
expectation. So the variance the interpolation cannot represent (the SKI
residual) is part of every realization as a correlated field, not white
noise, and nothing in a realization reads the grid's eigen-square-root,
whose float32 error floor is the square root of the precision. Training is
unchanged: the residual stays collapsed into the likelihood. The number of
features is measured in stage 2; a feature costs one evaluation per data
point and per predicted location, per realization.

**Sites are saved.** They are stored as fixed parameters, so a reloaded
model predicts at once and identically. Re-running the E-step on load
would cost minutes on a large grid and could land on a slightly different
fixed point, breaking the reproducibility contract. Grid realizations are
drawn once per `predict` call from the model's seed, keyed by node name,
and only read in batches, so a location's realization does not depend on
its batch.

**Where the code lives.** A subpackage `geoml/gridded/` (`grid`,
`interpolation`, `prior`, `posterior`, `network`, `walk`, `model`, `bo`),
its facade exporting the model and the nodes: `gridded.GriddedVGP`,
`gridded.GP`, `gridded.Walk`, and the operations `gridded.Linear`,
`gridded.Scale`, `gridded.Bias`, `gridded.Concatenate`, which share their
names with `latent`'s and are different classes. These dotted paths are
recorded by saves and must stay importable once released.
`geoml/math/linalg.py` becomes a package: its `__init__` keeps the parked
functions where they are, and new submodules hold `krylov` (batched CG with
a step per column, Lanczos with full reorthogonalization, SLQ with probes
passed in), `preconditioners` (pivoted Cholesky) and `kronecker` (products
with Kronecker factors and the stacked square root). The parked
`conjugate_gradient`, `lanczos` and `determinant_lanczos` are reused where
they do what kgp's do, and are otherwise left alone.

**Tested against the prototype, which stays read-only.** Small `.npz`
fixtures generated once from kgp -- inputs and expected outputs for the
interpolation, the prior's product and square root, the site posterior,
the variances and the realizations -- are committed under `geoml/test/`
with a note naming the kgp state they came from, and the research's
verification checks (spec §11) are ported as tests that need no oracle.

**Both devices.** The GPU was in use by another process at first, so stage
1 ran on the CPU; from 2026-10-23 the gates are run on both. The timed
gates report wall time and peak memory.

**A fixed rotation** (decided 2026-10-23): `gridded.GP` takes azimuth, dip
and rake, applied to the coordinates in float64 before they are put in
grid units, so the inducing grid can lie along the geology; the ranges
along the rotated axes are trained, the angles are not.

## Stages

Each stage is committed on `gridded-gp` with its targeted tests and a
changelog entry. Nothing reaches a release until the user says so; other
versions may be released first, and the branch takes in `master` as they
are.

| Stage | Content | Gate |
|---|---|---|
| 1 | Inducing grid, interpolation, Kronecker-mixture prior, linear algebra; no model | the kgp fixtures; the float32 gate on the operators |
| 2 | `GriddedVGP` with a shallow `gridded.GP` leaf, data sites, Gaussian likelihood and warpings, BO M-step, `predict`, saves, `progress` | E3, the exact GP to tolerance as the grid grows; the float32 gate on the objective; then E9 on Walker Lake |
| 3 | CVI for geoML's non-Gaussian likelihoods, with the damped and Gauss-Newton fallbacks | E6, against the dense reference; closed-form or meshed expectations added inside a likelihood wherever its 8-point Gauss-Hermite falls short |
| 4 | Joint sites for a `gridded.Linear` leaf | E10 on Jura, joint against independent sites |
| 5 | Hidden axes, grid sites with the diagonal Gauss-Newton curvature, realization-wise propagation; cooperative BO | E11's folded synthetic, against the shallow model and the dense reference; cooperative BO against cooperative PSO |
| 6 | `gridded.Walk` | never prototyped: first the adjoint gradient and the diagonal Gauss-Newton against finite differences, a constant field as a translation, no fold under the step bound (spec §8.1); then E11's fold and geoML's folded vein drilled (the small cases; chapter 17's 3-D vein left out, the user's call) |
| 7 | `cross_validate` and the catalogue; the comparison with geoML's experts | on one device, 2-D and 3-D, held-out rmse, CRPS and coverage at equal wall time, the experiment the research's report could not run |

### Stage 1, 2026-10-23

Built: `geoml/gridded/` (`grid`, `interpolation`, `prior`) and
`geoml/math/linalg/` made a package with `kronecker`, `krylov` and
`preconditioners`. Only what the first two stages read: Keys weights on
coordinate axes; the stacks, compositions, hidden axes, kernel
interpolation and derivative weights come with the stages that use them.
The parked `conjugate_gradient`, `lanczos` and `determinant_lanczos` were
not reused: one tolerance on the whole residual where kgp's columns each
have their own, no breakdown handling, and an eigenvalue shift that biases
the log-determinant. `W` is a `tf.SparseTensor`, so `W u` and `Wᵀ y` need
no `[N, C, B]` temporary and no chunking.

Tests: `test_gridded_operators.py` and `test_krylov.py`, 41, against
`geoml/test/fixtures/gridded_kgp.npz` (written by `make_gridded_kgp.py`
beside it from kgp's sources, SHA-256 `e3122f90...`) in float64 and
float32, and the oracle-free checks. Two tolerances are the arithmetic's
own, not the port's: a conjugate-gradient iterate stopped short of
convergence depends on the rounding of every product (the fixture
system's condition number of 1e4 needs more than its 60 dimensions'
worth of iterations), and a square root of a near-singular factor is good
to the square root of the precision.

**A TensorFlow bug, found on the way.** On the CPU, TensorFlow 2.20's
oneDNN batched matmul returns wrong float32 results -- relative errors of
order one, or NaN, with no warning -- once the contraction passes about
16 400 (correct at 16 385, wrong at 20 000; `TF_ENABLE_ONEDNN_OPTS=0`
fixes it; 2-D matmuls are correct to 200 000 and float64 never takes that
path). Pinned down for the report, it fails from a contraction of exactly
20 000 for batch sizes 2 to 16 only, gives different wrong outputs on
identical calls, and is still there in 2.21.0: tensorflow/tensorflow#129498. The Lanczos reorthogonalization was such an einsum, and its float32
tridiagonals came back garbage. It is now products and sums, pinned by
`test_float32_lanczos_holds_past_the_onednn_batched_matmul_limit`; no
float32 code here may contract a long axis with a batched matmul.

**The float32 gate** (`docs/benchmarks/gridded_float32.py`, results in
`docs/benchmarks/figures/gridded_float32_cpu.txt`; 200 x 200 Matérn 3/2 and
40 x 40 x 40 Matérn 5/2, 20 000 sites at mine coordinates, nuggets 1e-1,
1e-2, 1e-4, the collapsed residual):

- *Operators pass.* The prior's product, the interpolation and the
  quadratic form err by 2-4e-7 of their largest value, the residual by
  4e-7 absolute; the square root by 3-5e-4, its square-root-of-precision
  floor (float32 clips 108-490 eigenvalues where float64 clips 50-350,
  mass 1e-4 against 1e-13). No residual was clipped in either precision.
- *The dense log-determinant passes*: over 2000 sites, within 0.012 nat
  at every nugget.
- *The quadratic form passes where CG converges*: within 0.02 nat, and 0.3
  nat at the one 3-D nugget (1e-4) where neither precision converged in
  1000 iterations.
- *Unpreconditioned SLQ does not settle it.* With 16 probes and 50 steps
  float32 differs from float64 by 0.07 to 8.2 nats, inside a standard error
  of 61-127 nats -- an estimate no optimizer could use in either precision.
  The verdict on the objective waits for stage 2's preconditioned SLQ
  (pivoted Cholesky of rank 0.1-0.5 n, 32 probes, as the research
  recommends), where the standard error is a few nats and 0.1 nat means
  something.
- *On the GPU, TF32 must be off.* TensorFlow runs float32 matmuls on the
  RTX 4060 Ti in TF32 by default -- a 10-bit mantissa -- and there the
  2-D prior product erred by 3.3e-4 instead of 3e-7, the dense
  log-determinant by 0.2-0.9 nat and an unconverged 3-D solve by 2e5
  (`figures/gridded_float32_gpu.txt`). With
  `tf.config.experimental.enable_tensor_float_32_execution(False)` the GPU
  gives the CPU's numbers (dense log-determinant within 0.015 nat,
  `figures/gridded_float32_gpu_no_tf32.txt`), and the log-determinant
  estimate runs three times as fast as on the CPU. `GriddedVGP` switches
  TF32 off when it is built: a process-wide setting, which no float64 code
  reads.
- *No speed from float32 on this CPU.* Per conjugate-gradient iteration
  the two precisions cost the same (17-28 ms), as do the operators; only
  SLQ was 1.5 times faster. Float32's fewer iterations come from its looser
  default tolerance (1e-5 against 1e-8), not from its arithmetic.

### Stage 2, 2026-10-23

Built: `posterior.py` (the site posterior in site space, `gaussian_marginal`
with the residual collapsed and the mean profiled), `bo.py`, `network.py`
(`gridded.GP`) and `model.py` (`GriddedVGP`: one variable, a Gaussian
likelihood, BO training, prediction with conditioned random-feature
realizations, saves and `progress`). Tests: `test_gridded_posterior.py`,
`test_gridded_bo.py`, `test_gridded_model.py`; 62 gridded tests pass on
the CPU and the GPU. The gates (`docs/benchmarks/gridded_stage2.py`,
`figures/gridded_stage2_*_cpu.txt`), every number beside the research's:

- *E3, against the exact GP of the Matérn 3/2 kernel* (1000 data, noise
  0.01, true hyperparameters, three data sets): at r/h = 16, 24, 32 the
  largest mean error is 0.43-0.67, 0.16-0.19 and 0.055-0.094 posterior
  standard deviations, the variance's RMS error 0.071-0.082, 0.019-0.020
  and 0.0072-0.0086 of the mean variance, and the log marginal likelihood
  off by -3.3 to +0.4, -0.8 to +0.7 and -0.3 to +0.2 nat -- the research's
  convergence (e_var 0.081 and 0.0078 at 16 and 32). **float32 is float64
  here to 0.001 nat** in every cell: the dense route is exact in either.
- *E9 (a), Walker Lake's 470 samples, trained by BO* (100 evaluations):
  held-out RMSE 5.115, MAE 3.802, NLPD 3.052, CRPS 2.808, coverage 0.922,
  against the research's gridded fit (5.137, 3.812, 3.067, 2.833, 0.927) and
  its exact GP (5.136, 3.816, 3.055, 2.817, 0.923). The fit took 4 s, where
  the research's swarm took 172; the first range ended on its lower bound,
  15 spacings, as the exact GP's had (57.4).
- *E9 (b), subsets of the exhaustive field at shared hyperparameters*:
  RMSE 4.615, 3.937, 3.541 and 3.366 at 1e3, 5e3, 2e4 and 5e4 (the
  research's 4.744, 3.912, 3.566, 3.379, other random subsets), CRPS and
  coverage alike. The predictions are slower than the research's (17 s
  against 2.6 at 5e3, 79 against 25 at 5e4): the conjugate gradients and
  the pivoted Cholesky run eagerly, a loop iteration at a time, and
  compiling them is the obvious next step.
- *The float32 gate on the objective.* Dense, float32 is float64 to the
  digit. Estimated (preconditioned SLQ, rank 1000, 32 probes), against the
  exact dense value: at 5000 sites float64 errs by 0.30 nat and float32 by
  0.45, at 20 000 float64 by +2.4 and float32 by -3.7, standard errors
  1.0-1.2 and 3.5-3.9. Both precisions sit within one standard error of
  the truth, so float32 adds nothing the estimator does not already carry,
  and the 0.1-nat bound is met by neither: it is the estimator's noise, not
  the precision's, and narrowing it is the preconditioner's rank (the
  research's E15: rank 0.5 n gave a standard error of about one nat). On
  the way: the dense route was faster than the estimate at 5000 sites (4 s
  against 10-16), so `DENSE_MAX` can rise.
  **Decided 2026-10-23: float32 stays, and the 0.1-nat bound is retired
  for estimated log-determinants**; a float32 estimate must sit within the
  estimator's own standard error of the exact value, and the dense route
  keeps the 0.1 nat.

### The iterative loops compiled, 2026-10-23

A prediction at 20 000 sites took 39.5 s on the CPU: 19.7 in the pivoted
Cholesky, run eagerly a pivot at a time, 16.5 in the random-feature draws,
taken in NumPy float64 a draw at a time, the conjugate gradients and
Lanczos under three. Now conjugate gradients, Lanczos and the pivoted
Cholesky are `tf.function`s of the operator's tensors -- the prior's
factors, the mixture weights, the amplitude, ``W`` and ``B½``, never a
closure -- so a new parameter value reuses the trace and only a new shape
retraces; the features are one compiled `map_fn` in float32, the
locations centred on the grid first. Two findings on the way. Compiling
the greedy pivoted Cholesky alone left 8 s: each pivot reads the factor
built so far, O(n rank²) in all, and neither writing it in place nor
reading only the rows written changed that. `block_pivoted_cholesky`
takes 16 pivots at a time, reading the factor once per block with one 2-D
matrix product and eliminating within the block (8.1 s to 1.9), at the
price of a somewhat weaker preconditioner: the log-determinant's standard
error rose from 1.0 to 1.6 nats at 5000 sites and from 3.5 to 5.0 at
20 000. And a sparse product's static shape is lost in a graph, which a
loop's state cannot have (`posterior._apply` restores it).

E9 (b), prediction seconds at 1e3 / 5e3 / 2e4 / 5e4 sites, the scores
unchanged: before 1.7 / 17.4 / 38.4 / 79.2 on the CPU, now **1.5 / 2.7 / 6.1
/ 15.0** (the research's 1.3 / 2.6 / 10.2 / 25.4). The objective at 20 000
sites: 25.7 s in float32 before, 7.6 now. **The GPU is slower**: 0.7 / 21.4
/ 30.0 / 73.5 s (`figures/gridded_stage2_e9b_gpu.txt`), and the tests take
169 s there against 33 -- the loops' steps are many small kernels, which a
GPU pays for per launch. Not yet looked into: whether the sparse products
or the loops' launches are the cost, and whether XLA closes the gap.

### Stage 3, 2026-10-24

Built: `expectations.py` -- the expected log-likelihood with the residual
collapsed, and its derivatives by automatic differentiation, for the
Gaussian, Laplace, Student's t, Huber, epsilon-insensitive and probit
likelihoods (the scalar ones, as decided; vector, categorical and mixture
likelihoods wait for stage 4) -- and in `GriddedVGP` one site per
measurement, saved as fixed parameters, the CVI E-step with its fallbacks,
the site-form evidence lower bound that the search maximizes at fixed
sites, epochs of E-step and search, and predictions from the sites. The
constant prior mean, profiled under a Gaussian, is searched under the
others, but the probit's, whose shift is one. Tests:
`test_gridded_expectations.py`, `test_gridded_cvi.py`.

- *Plain nested Gauss-Hermite was not enough*, as the research had found:
  against a brute-force reference it missed by up to 0.48 nat a
  measurement on Laplace and 0.2 on Student's t where the latent is wide
  next to the noise's kink or peak. With the research's rules -- Laplace's
  smoothing closed, composite Gauss-Legendre meshes graded around the
  feature for the residual where it is wider than the noise and for the
  latent where it is wider than the smoothed feature, the
  epsilon-insensitive one's width its epsilon -- every case is within
  5e-4.
- *The bound's two large terms cancel in float32.* A clipped site keeps its
  location while its precision sits on the floor, so ``½ Σ β ỹ²`` and the
  data term are both of order ``λ₁²/β`` and float32 lost their difference:
  the Laplace bound came out 76 nats *above* the dense one. They are taken
  together as ``½ (A⁻¹ b)ᵀ B½ W Σ Wᵀ λ₁``, which never forms either.
- *The fallbacks' triggers*, first set at 5% clipped sites and three
  growing changes in a row, fired where plain CVI converges: the warm-up's
  rising step makes the change grow by design, and Walker's Student's t
  converges with 5% of its sites clipped (16% at the peak, the research's
  E6). Now a quarter of the sites, which the research's diverging runs
  passed (96-100%) and its converging ones did not, and growth counted
  after the warm-up only.
- *The probit's Fisher information* overflowed in the tails, a pdf² over a
  floored ``Φ (1 - Φ)``; it is taken in logarithms now.

**The gate, E6 on Walker Lake** (`docs/benchmarks/gridded_stage3.py`,
`figures/gridded_stage3_cpu.txt`; the research's hyperparameters, our own
outlier draws), the gridded E-step against exact dense CVI at the data:

| case | update | mean error | sd ratio | bound - dense | held-out RMSE |
|---|---|---|---|---|---|
| Student's t | CVI | 0.44% | 0.997 | +0.006 | 0.638 |
| Student's t | Gauss-Newton | 1.9% | 1.152 | -6.3 | 0.639 |
| Laplace | CVI | 0.56% | 1.000 | +0.93 | 0.640 |
| Laplace | Gauss-Newton | 2.9% | 1.146 | -8.3 | 0.639 |
| probit | CVI | 0.39% | 0.996 | -0.031 | |
| probit | Gauss-Newton | 7.3% | 0.976 | -0.24 | |

The research's (its own outliers): 1.3%, 1.3% and 0.5% mean errors under
CVI, sd ratios 1.001-1.002, bounds within 0.003, +1.2 and -0.08 of dense;
Gauss-Newton wider, sd ratios 1.07-1.09 and 0.98 for the probit. The
exact Gaussian-likelihood GP held out: 0.703 (the research's 0.710), so the
heavy-tailed likelihoods buy what they bought there. Gauss-Newton is the
fallback it was meant to be -- never a clipped site -- and a looser bound
by 6-8 nats, which is why it is not the default. None of the six runs
reached a change of 1e-6 in 40 sweeps, as none of the research's did on
these cases but the Student's t. On the GPU (`gridded_stage3_gpu.txt`) the
table is the same to the third decimal; there the Laplace run's change grew
late enough to damp it, ending where the CPU's ended, which says the growth
trigger sits close to the rounding on that case.

### Stage 4, 2026-10-25

Built: `link.py`, the sites' link to the grid values -- one or several
*members*, each a gridded node on its own grid, mixed by a weight matrix
into the outputs, ``φ_{n,o} = Σ_l M_lo w_{n,l}ᵀ u_l`` -- which every
operation of the site posterior now goes through, a single node being the
case of one member and one output; `gridded.Concatenate` and
`gridded.Linear`, the leaf mixing members into a likelihood's columns, its
weights starting as the identity and the members' amplitudes fixed at one;
and in `GriddedVGP` one *joint* site per measured output at each location,
several variables (a likelihood each, columns in order) or a vector
variable, a constant mean per output (profiled under Gaussian likelihoods
by generalized least squares), the CVI E-step per output with that column's
parameters, and predictions of every output from the joint posterior.
Tests: `test_gridded_joint.py`.

Decided with the user on 2026-10-25:

- *The data meet the model as they meet `VGPNetwork`.* Each likelihood
  reads its variable's columns through its warping and one site stands for
  each warped column measured at a location, so a vector variable whose
  warping mixes its columns -- a whitening PCA -- is read exactly as geoML
  reads it, the noise being independent between the warped columns. A
  geoML vector variable has no partially missing rows; outputs measured at
  different locations are several variables.
- *Initialization belongs to the warping.* The weights start as the
  identity, output ``o`` reading member ``o``, the right start where the
  warping has whitened the outputs. No PCA start of the weights.
- *Missing outputs and non-Gaussian outputs* are covered (the E-step needed
  nothing but each output's parameters); the gate is Gaussian.

What the gate found:

- *One search does not reach the joint optimum.* BO's box is three
  transformed units either side of the start, and from the identity the
  first search of 300 stopped at -743.5, a weight on its box's edge, 31
  nats short of the research's -712.75 (whose own swarm, from its own
  starts, had reached -735.8 and -745.5 before a start at the mean-field
  optimum found it). Searching again from where the last search ended, the
  box centred anew: -715.7, -710.4, -710.3 -- above the research's. One
  search of 1200 instead had not finished in 29 minutes, against 12 for
  the four of 300: the surrogate's refits grow with the number of
  evaluations. So, decided with the user the same day, `train(epochs=)`
  runs that many searches under any likelihood, each centred where the
  last ended (it was one search under a Gaussian likelihood); the default
  is three, and only the last search's edges warn, an edge before it
  being where the next search starts. The gate trains with four.

**The gate, E10 and E10b on Jura** (`docs/benchmarks/gridded_stage4.py`,
`figures/gridded_stage4_{coarse,fine}_cpu.txt`; Cr, Ni, Zn on the validation
points, standardized log units, the mean over the metals; the research's in
brackets):

| arm | spacing | RMSE | CRPS | NLPD | LML |
|---|---|---|---|---|---|
| joint L=2 at the research's fit | 0.05 | 0.9558 (0.9558) | 0.5195 (0.5195) | 1.4364 (1.4364) | -712.75 (-712.75) |
| joint L=2, searched | 0.05 | 0.9508 (0.9558) | 0.5150 (0.5195) | 1.4307 (1.4364) | -710.34 (-712.75) |
| independent nodes | 0.05 | 0.8953 (0.8943) | 0.4739 (0.4735) | 1.3651 (1.3640) | -844.00 (-844.74) |
| whitened L=3 | 0.05 | 0.9065 (L=3: 0.9439) | 0.4814 (0.5132) | 1.3923 (1.4255) | |
| exact GP, the research's fit | | 0.8952 (0.8952) | 0.4802 (0.4802) | 1.3121 (1.3121) | -820.28 |
| joint L=2 at the research's fit | 0.01 | 0.9261 (0.9261) | 0.4894 (0.4894) | 1.3388 (1.3388) | -666.74 (-666.74) |
| joint L=2, searched | 0.01 | 0.9293 (0.9261) | 0.4764 (0.4894) | 1.3259 (1.3388) | -665.61 (-666.74) |
| independent nodes | 0.01 | 0.8923 (0.8951) | 0.4782 (0.4802) | 1.3080 (1.3122) | -819.69 (-820.33) |
| whitened L=3 | 0.01 | 0.9156 | 0.4816 | 1.3232 | |
| exact GP, the research's fit | | 0.8955 (0.8955) | 0.4804 (0.4804) | 1.3132 (1.3132) | -820.28 |

The searches' wall times on the CPU: at 0.05 km, 720 s for the joint
model's 1200 evaluations, 36 s for the independent nodes' 3600, 1053 s for
the whitened model's 1200; at 0.01 km, 758, 53 and 1225 s -- the finer grid
costing little, the sites being 777 either way. How a joint search's time
divides between the objective and BO's surrogate (300 points in 13 or 18
dimensions, against 100 in 4 for a node alone) was not measured. On the
GPU (`gridded_stage4_coarse_gpu.txt`; the fine grid was not run there) the
check arm is the same to four digits and the searches end within their own
noise of the CPU's -- joint L=2 at -710.92 (RMSE 0.9504), the independent
nodes identical, the whitened arm at 0.9086 -- in about the same time (700,
51 and 1116 s).

At the research's hyperparameters the port is the prototype: the same grid
(94 x 109 and 448 x 522), the same log marginal likelihood and every score
to four digits, in float32. Searched, every arm's bound is above the
research's and its RMSE within 0.005 of it (the gate's margin was E10's
bootstrap interval, 0.04), the joint model's CRPS and NLPD better on both
grids. The whitened arm -- `Log -> PCA -> ZScore`, three members
from the identity, scored from 2000 realizations with their noise taken
back through the warping -- has no counterpart in the research; it is the
vector-variable door working, and it predicts better than the research's
joint L=3 and close to independent nodes, at the price of the slowest
search. E10's own conclusion stands: on Jura's isotopic validation points
coupling the metals buys nothing over independent nodes.

### Stage 5, 2026-10-25

Decided with the user on 2026-10-25:

- *A `Coordinates` node holds the coordinate grid.* `gridded.Coordinates
  (spacing, azimuth, dip, rake, extent)` is the frame, the spacing and the
  box; `gridded.GP(parent, kernel, hidden_points)` reads it alone, or set
  beside other nodes' outputs by `Concatenate`, each such column a hidden
  axis of the node's grid -- latent's `BasicInput -> BasicGP`, in gridded
  form. `GP(spacing=...)` became `GP(Coordinates(spacing))` across stages
  2-4 (nothing was released). A network with hidden nodes reads one
  `Coordinates`; a `Linear` leaf's members without hidden nodes may each
  have their own.
- *Hidden nodes start at their prior* (sites at zero, precision
  `SITE_START`), kgp's default. The research's E11 found that start the
  best free one with the plain topology and the worst with a `Scale`
  between, where a projection or a shallow fit's ridge rescued it; no
  start is offered until a case asks for one.
- *The gate is the research's fit and the exact GP*, not kgp's dense-S
  hidden reference, which E11 found indistinguishable from diagonal sites
  (warp correlation 0.9999).
- *kgp's cooperative PSO is imported read-only* by the gate, as the
  fixture generator imports kgp; nothing of it is copied.

Built:

- *Hidden axes* (`interpolation.HiddenReading`): a node's grid is the
  coordinate grid times one axis of `hidden_points` per hidden column; a
  row is ``Σ_c α_c e_{j_c} ⊗ v(h_{s, j_c})``, the coordinate reading's
  weights times the hidden axes' weights at the hidden values each
  coordinate neighbour holds -- the hidden inputs are known at the
  coordinate grid's points only (the research's ADR-0002). A hidden axis
  is read by kgp's kernel interpolation, ``(K + εI)⁻¹ k(z)`` with a
  Gaussian factor at the axis's range, every point of the axis read:
  three to four and a half spacings per range is where Keys errs by
  percents. Such rows are no Kronecker product, so `link.Link` takes their
  ``W Σ Wᵀ`` through the sparse rows and the prior's products
  (`_sparse_cross`), and the prior their quadratic forms pair of
  neighbours by pair (`_hidden_quadratic_form`).
- *Realization-wise propagation* (`GriddedVGP._forward`): each hidden
  node's posterior from its grid sites, drawn `REALIZATIONS` times (8,
  raised from 4 after the measurement below; the gate ran at 4) by
  the same random Fourier features and Matheron correction as the leaf's,
  at the coordinate grid's points; a node reading it is read once per
  draw, its sites shared across the draws at a weight of one over their
  number. A prior draw at a data location is evaluated at the location and
  the hidden values interpolated there, so a realization carries the
  residual as a correlated field, as the shallow ones do. A prediction
  mixes the draws by the law of total variance; realization ``k`` reads
  hidden draw ``k`` modulo their number.
- *Grid sites* updated with the leaf's sites in each E-step sweep, towards
  the diagonal of the Gauss-Newton matrix: ``g = Σ Wᵀ a J``,
  ``h = Σ (W∘W)ᵀ max(-2b, 0) J²``, ``J`` the derivative of the leaf's
  reading in the hidden value at each grid point -- through `Scale`, `Bias`
  and `Linear` by their weights, through a gridded node by its hidden
  axes' weight derivatives (its posterior mean at the leaf, each
  realization and its prior draw's slope at a hidden node). A Gaussian
  leaf in a deep network has no closed marginal any more; its sites take
  the whole step, their targets exact.
- *Extents*: a hidden axis fed straight by a gridded node spans [-4, 4];
  any other, the 0.1-99.9% quantiles of what it reads, widened by a tenth,
  set at the first sweep of each epoch's E-step and held through the
  search. Extents and grid sites are saved as fixed parameters, so a
  reloaded model reads its hidden nodes where it left them. Hidden ranges
  lie within 3 and 4.5 of their axis's spacings (the research's E11
  bounds); every gridded node but the leaf has unit amplitude.
- *Cooperative BO* (`bo.maximize_cooperative`, `train(cooperative=True)`):
  each node's own parameters a block, the likelihoods, warpings and means
  with the leaf's, the blocks searched in turn with the others held, two
  rounds.

Where the port departs from kgp: the prior on a hidden axis is the node's
kernel across every axis (the mixture's components scaled on the hidden
axes too), where kgp puts a Gaussian factor on hidden axes whatever the
coordinates' kernel -- the same thing for E11's Gaussian kernel; and a deep
model searches its constant mean, which kgp fixed at the data's.

Found on the way: the block pivoted Cholesky in float32 broke when a
block's pivot rows were computed in another summation order from the
diagonal they are compared with, the transposed product being the cheap
one for a sparse block; `link.cross_rows` keeps the separable blocks' rows
in the diagonal's order.

**The gate, E11** (`docs/benchmarks/gridded_stage5.py`,
`figures/gridded_stage5_{cpu,gpu}.txt`; the research's folded band, its
own generator and data; 1500 held-out points, noise included; the
research's numbers in brackets; deep searches three epochs of an E-step
and 100 evaluations):

| arm | RMSE | NLPD | CRPS | cov 90 | bound | s (CPU) |
|---|---|---|---|---|---|---|
| exact GP, the research's fit | 0.1351 (0.1351) | -0.605 (-0.605) | 0.0750 (0.0750) | 0.90 | | |
| deep at the research's fit | 0.1274 (0.1235) | -0.636 (-0.659) | 0.0707 (0.0690) | 0.95 | 79.0 | 15 |
| shallow | 0.1360 (0.1495) | -0.595 (-0.512) | 0.0754 (0.0821) | 0.91 | 81.6 | 7 |
| deep, joint BO | 0.1166 | -0.744 | 0.0648 | 0.91 | 107.4 | 110 |
| deep, cooperative BO | 0.1100 | -0.784 | 0.0620 | 0.92 | 110.4 | 103 |
| deep, kgp's cooperative PSO | 0.1182 | -0.641 | 0.0680 | 0.98 | 74.0 | 101 |

On the GPU: the first three rows the same to the third decimal; joint BO
0.1174 at a bound of 100.9, cooperative BO 0.1169 at 90.2, PSO 0.1182 at
74.0, each fit faster (73, 62, 57 s).

The deep model is the prototype's within the E-step's own spread (from the
prior to 60 sweeps here; kgp's sites came from twelve warm ones), and,
searched, it beats the shallow model and the exact GP as the research's
best free model did (0.1235). **Cooperative BO beats cooperative PSO** at
equal budget on both devices -- a bound 16 to 36 higher, RMSE better --
**so PSO is not ported.** Joint against cooperative BO is not settled: one
device's runs favour each, the network having seven parameters, well
within one surrogate's reach; `train` keeps the joint search by default,
the cooperative one for networks too large for it. In three of the four BO
fits the leaf's hidden range ended at three spacings, its lower bound (an
edge warning): the data may want a finer hidden axis than nine points
give.

**How many realizations** (`docs/benchmarks/gridded_realizations.py`,
`figures/gridded_realizations_cpu.txt`; E11's deep model at the research's
fit, an E-step of 30 sweeps from the prior, three seeds each, mean ± half
the range):

| S | leaf rows | RMSE | NLPD | bound | sweep s | bound s | peak MB |
|---|---|---|---|---|---|---|---|
| 2 | 500 | 0.1264 ± 0.0019 | -0.649 ± 0.017 | 90.7 ± 6.8 | 1.0 | 0.9 | 1159 |
| 4 | 1000 | 0.1286 ± 0.0016 | -0.633 ± 0.014 | 71.7 ± 10.0 | 1.8 | 1.7 | 1309 |
| 8 | 2000 | 0.1289 ± 0.0009 | -0.627 ± 0.002 | 70.8 ± 0.1 | 5.2 | 5.2 | 1615 |
| 16 | 4000 | 0.1285 ± 0.0002 | -0.628 ± 0.001 | 70.5 ± 0.6 | 19.2 | 20.4 | 2231 |

Four realizations predict as sixteen do on average, but each run is one
draw of a noisy estimate: the scores' spread over seeds is eight to
fourteen times sixteen's, and the bound's is ten nats, where eight
realizations bring it to a tenth of one. Two realizations score better
and bound higher, which is the optimism of sites fitted to few draws (the
bound is a fixed-sample average they partly fit), not a better model. The
costs are the leaf's: its site space is ``S`` times its sites, formed and
factorized up to `posterior.DENSE_MAX` rows, so a sweep and an evaluation
grow between ``S^1.4`` and ``S^2`` here (towards the Cholesky's ``S³``) and
the memory beyond TensorFlow's own gigabyte as ``S²``; past the dense
range conjugate gradients take over, linear in ``S`` per iteration --
which on E11 is sixteen realizations, and on a thousand sites four. The
research's E11 found 4, 8 and 16 alike within 0.004 of NLPD; ours agrees
on the means and adds the spread. Measured at fixed hyperparameters: a
search on four realizations may also settle on hyperparameters fitted to
its draws, which this does not measure. **The default is eight** since
2026-10-25 (the user's call on these numbers): the bound a search climbs
is then the same within a tenth of a nat whatever the seed, at 2.8 times
four's cost on E11; the deep tests take six minutes instead of one.

### Stage 6, 2026-10-25

Decided with the user on 2026-10-25:

- *The walk mirrors `GPWalk` with Euler steps*: `gridded.Walk(field,
  step=0.01, n_steps=5, reach=None)`, ``x_{k+1} = x_k + step · amp ·
  v(x_k)``, the amplitude searched unless `reach` holds it, and the
  fold-free bound kept inside the search -- a candidate whose ``step · amp
  · LIPSCHITZ`` reaches the field's shortest range is refused as a failed
  evaluation.
- *The field's grid sites take the Gauss-Newton step only*, gradient-free
  as the rest; were it too crude, the stage would stop and come back
  rather than add Adam. It was not (gate 1).
- *`gridded.GP` gained `size` and `isotropic`*: the field is
  `GP(coordinates, size=D)`, the reader `GP(walk, isotropic=True)` -- one
  range, the walk carrying the anisotropy, as chapters 16-17 recommend for
  `GPWalk` -- on a grid of its own over the walk's end points.
- *The gates are small*: E11's fold and geoML's folded vein drilled
  (`fold_regression/fold_drillholes.py`), not chapter 17's 3-D case.
- *A walk's field starts pinned at zero* (grid sites at zero,
  precision `WALK_START_PRECISION` = 1e4), an identity walk the E-step
  releases; every other hidden node keeps its prior start. Chosen after
  the first E11 run below.

Built:

- *The walk* (`GriddedVGP._walk`): each realization of the field read at
  its own points by Keys from its grid values (the spec's walk, §8.1; the
  random features' sub-grid residual is left out), a point beyond the
  grid's readable box held at the box's edge value, from the coordinate
  grid's points through `n_steps` Euler steps.
- *The reading* (`interpolation.WalkReading`): a data row is
  ``Σ_c α_c w_leaf(x_K(t_{j_c}))``, the coordinate reading's weights times
  the reader's Keys weights at the end point of each coordinate
  neighbour's walk -- known at the coordinate grid's points only, as hidden
  values are. Its rows repeat grid points, which the sparse route sums
  (`scatter_nd`).
- *The field's grid sites* by the adjoint through the steps, ``p_k = (I +
  Δa J_k)ᵀ p_{k+1}``, and the exact diagonal of the Gauss-Newton matrix,
  ``(WT ∘ WT)ᵀ κ`` with ``T = Σ_k diag(Δa p_{k+1}) R_k`` (`R_k` the Keys
  rows of step `k`), as sparse products (`_walk_gauss_newton`). The spec's
  approximation, cross terms between steps dropped, measured 0.3 to 1.1 of
  the exact diagonal, so it was not kept.
- *The reader's box* (`walk_extent`) is set from the end points at each
  epoch's first sweep, as a hidden axis's extent is, and saved.

**Gate 1** (`geoml/test/test_gridded_walk.py`): the hand-built reading; the
Keys gradient against finite differences; a constant field walks every
point by ``step · amp · n_steps`` times it; Euler's error halves with the
step; the adjoint gradient against finite differences of the data term
after an E-step; the Gauss-Newton diagonal within 5% of the curvature
measured by finite differences; no fold under the bound, and `_folds`
refusing past it; an E-step, a prediction and a save; the refusals.

The bound's constant (`docs/benchmarks/gridded_walk_bound.py`,
`figures/gridded_walk_bound_cpu.txt`; prior fields of range 0.3 on the
unit square, eight realizations, five steps): the slope matrix's largest
2-norm times the range reaches 10.0 for the Gaussian, 10.7 for the Matérn
5/2 and 10.8 for the Matérn 3/2, so **`LIPSCHITZ` = 18** keeps a step's
slope at 0.6 at most. No cell folded at a quarter, half or three quarters
of that bound, 0.02% at 95% for the Matérn 3/2; the bound three standard
deviations of the slope would give (7.4 for the Gaussian) folded 4 to 8%
of the cells at 95%.

Found on the way: a sweep on the vein went from 67 s to 10 s by reading the
field from its grid values (cached per pass) rather than its random
features at every step, and building the Keys rows in NumPy.

**Gate 2** (`docs/benchmarks/gridded_stage6.py`,
`figures/gridded_stage6_{e11,vein}_cpu.txt`; three epochs of an E-step and
100 evaluations each; E11's numbers as stage 5's, the vein scored on the
truth's 161 x 201 grid as geoML's script scores its own, the probit for
geoML's hierarchical indicator, the Gaussian kernel throughout, the walk at
four realizations on the vein; both vein arms on 0.4 m grids, since at the
drilling's 0.2 m the field's 8181 sites an output went past the dense
limit and float32 conjugate gradients converged at no grid precision from
10 to 1e4):

| E11 arm | RMSE | NLPD | CRPS | cov 90 | bound | s |
|---|---|---|---|---|---|---|
| shallow | 0.1360 | -0.595 | 0.0754 | 0.91 | 81.6 | 28 |
| hidden axis (stage 5) | 0.1169 | -0.735 | 0.0652 | 0.93 | 103.6 | 590 |
| walk, field from its prior | 0.1371 | -0.574 | | | 77.9 | 559 |
| walk, field from zero | 0.1368 | -0.582 | 0.0758 | 0.93 | 77.4 | 582 |
| walk, reach held at 0.1 | 0.1347 | -0.561 | | | 52.0 | 563 |

| vein arm | accuracy | IoU | Brier | log score | bodies | bound | s |
|---|---|---|---|---|---|---|---|
| geoML, stationary | 0.940 | 0.790 | 0.046 | 0.172 | 1 | | |
| geoML, deep (`GPWalk`) | 0.962 | 0.859 | 0.029 | 0.100 | 1 | | |
| shallow | 0.939 | 0.788 | 0.082 | 0.273 | 1 | -78.8 | 122 |
| walk, field from zero | 0.942 | 0.796 | 0.078 | 0.262 | 1 | -78.4 | 960 |
| walk, reach held at 2 m | 0.928 | 0.745 | 0.087 | | 1 | -103.3 | 719 |

**As first built, the walk does not pass.** Searched, its amplitude
collapses -- E11's to
0.00075 from the field's prior, 0.016 from zero, the vein's to 0.004 -- and
the model is the shallow one at many times its cost. From the prior, each
realization of the field deforms the space at random, which the bound
penalizes, so the search shrinks the amplitude, and the field's
Gauss-Newton statistics, scaled by it, vanish. From zero, the bound is
flat in the amplitude until the field is released, and the field released
is no better. The reach held settles which part fails: the E-step moves the
points, and the moves *lower* the bound, 30 nats under the shallow model on
E11 and 25 on the vein, where the lower body comes off the vein. The maps
(`docs/benchmarks/gridded_stage6_maps.py`, `figures/gridded_stage6_{e11,
vein}_{maps,walk}.png`, `figures/gridded_stage6_bounds.png`) show what it
moves them to: a field of ranges past the box (1.9 to 3.5 on E11's unit
square, 43 to 65 m on the vein's 16 x 20 m, read in the diagnostic run),
so the walk is nearly affine -- a turn and a stretch about one point, 0.18
at most on E11 and 1.6 m on the vein -- and the truth in the walked
coordinates is as folded as before. The walk does the work of the
anisotropy the isotropic reader gave up, and does it worse; no fold is
unfolded. This was read at first as the diagonal Gauss-Newton step being
no ascent direction for a field read through ten nonlinear steps -- the
case the decision "stop if crude" was made for -- and the user was asked
for a remedy; the remedies below show it was the draws and the ranges,
not the step. (A first diagnostic run, three single-epoch searches in
place of one of three epochs, read 48.5 and -113.7.)

**The remedies, 2026-10-26** (the user's call: try four, mark the walk
failed if none works; `gridded.model.WALK_OPTIONS`, `docs/benchmarks/
gridded_stage6_maps.py remedy`, `figures/gridded_stage6_remedies.png` and
`gridded_stage6_remedies_cpu.txt`; the searched walk under the gate's
search, one seed): (1) *walk the field's posterior mean*, every
realization alike; (2) *cap the field's ranges* at half the grid's width;
(3) *keep a field update only where the bound rises*, the step halved up
to four times; (4) *the full Gauss-Newton step*, ``(Σ⁻¹ + H)Δ = g - Σ⁻¹m``
with ``H = Jᵀ K J`` over every realization's sparse Jacobian, solved by
Woodbury in the data's space (about 2000 rows here, dense), the sites set
so that their posterior mean is ``m + tΔ`` with the diagonal of ``H`` as
their precision (`_walk_newton`; tested to solve its system and hold its
target).

| remedies | E11 RMSE | NLPD | bound | amp | s | vein accuracy | IoU | Brier | log score | bound | amp | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none (the gate) | 0.1368 | -0.582 | 77.4 | 0.016 | 551 | 0.942 | 0.796 | 0.078 | 0.262 | -78.4 | 0.004 | 960 |
| 4 | 0.1371 | -0.577 | 77.4 | 0.005 | 525 | 0.944 | 0.803 | 0.074 | 0.252 | -77.9 | 0.0002 | 817 |
| 1 | 0.1188 | -0.719 | 96.7 | 3.18 | 515 | 0.942 | 0.794 | 0.079 | 0.263 | -92.6 | 1.17 | 720 |
| **1 + 2** | 0.1221 | -0.697 | 114.6 | 0.73 | 522 | **0.980** | **0.924** | **0.025** | **0.099** | -106.7 | 2.05 | 713 |
| 1 + 3 | 0.1203 | -0.702 | 112.9 | 3.29 | 640 | 0.941 | 0.795 | 0.077 | 0.258 | -80.8 | 0.061 | 1700 |
| 1 + 2 + 3 | 0.1216 | -0.703 | 137.4 | 0.73 | 634 | 0.964 | 0.869 | 0.036 | 0.132 | -90.3 | 1.53 | 1654 |
| 1 + 2 + 3 + 4 | 0.1196 | -0.711 | 151.5 | 0.85 | 456 | 0.922 | 0.745 | 0.064 | 0.300 | -73.9 | 0.98 | 1993 |

Beside them: the shallow model 0.1360 / -0.595 on E11, 0.939 / 0.788 /
0.082 / 0.273 on the vein; the hidden-axis network 0.1169 / -0.735 on
E11; geoML's `GPWalk` 0.962 / 0.859 / 0.029 / 0.100 on the vein.

- **Walking the mean is what stops the collapse**: every arm with it keeps
  an amplitude of order one, every arm without it collapses, the full
  Newton step included. On E11 it alone brings the walk to 0.1188, within
  0.002 of the hidden-axis network.
- **Capping the ranges is what unfolds the vein**: with both, the walk
  bends the section around the fold's limbs (the displacement map's dark
  seams follow the vein) and scores 0.980 / 0.924 / 0.025 / 0.099 -- past
  the shallow model on every score and past geoML's `GPWalk` on all four,
  at three quarters of the first walk's time. On E11 the cap costs a
  little (0.1221 against 0.1188).
- **The bound check buys nothing and doubles the vein's cost**: at fixed
  hyperparameters on E11 it never rejected a diagonal step; added to
  (1 + 2) it scores the same on E11 (0.1216 against 0.1221) and worse on
  the vein (0.964 / 0.869 against 0.980 / 0.924).
- **The full Newton step overfits**: it raises the bound most (151.5 on
  E11, -73.9 on the vein) and on the vein draws a confident limb where
  none is (log score 0.300). At fixed hyperparameters it was what moved
  the field at once (E11's bound from -793 to -16 in five sweeps, where
  the diagonal step left the points within a thousandth in twenty), but
  the search does without it.
- **The bound is no guide across these arms**: the vein's best map has
  the lowest bound but one. With the mean walked, the data term reads
  the field's mean while its sites still pay their full KL, so the bound
  no longer compares a walk with another kind of model; held-out scores
  decide.

**Three seeds** (`docs/benchmarks/gridded_stage6_seeds.py`,
`figures/gridded_stage6_seeds_cpu.txt`; ``gridded_stage6_maps.py seed``,
the model's seed moved and the data not; mean over seeds, range in
brackets):

| case | arm | scores |
|---|---|---|
| E11 | shallow | RMSE 0.1360, NLPD -0.595, CRPS 0.0754, cov 90 0.91 |
| E11 | walk, 1 + 2 | RMSE 0.1201 (0.1187-0.1221), NLPD -0.705 (-0.713 to -0.697), CRPS 0.0673, cov 90 0.87 (0.86-0.88) |
| vein | shallow | accuracy 0.944 (0.939-0.949), IoU 0.804, Brier 0.069, log score 0.236 |
| vein | walk, 1 + 2 | accuracy 0.966 (0.948-0.980), IoU 0.877 (0.820-0.924), Brier 0.033 (0.025-0.041), log score 0.124 (0.099-0.145) |

The walk beats the shallow model on every score at every seed but E11's
coverage, which falls short of 90% -- the field's uncertainty no longer
reaches the prediction once its mean is walked. Against geoML's `GPWalk`
on the vein it is ahead on accuracy and IoU on average and behind on Brier
and log score (0.029, 0.100); its best seed is ahead on all four. **So the
walk passes with (1 + 2), which became its only behaviour on 2026-10-26**
(the user's call on these numbers): every realization walks the field's
posterior mean (`_field_grid`) and the field's ranges are capped at
`WALK_RANGE_SHARE`, half the grid's width; the bound check and the full
Newton step were removed, measured, and the remedies' switch with them --
commit d025265 still has it, for rerunning the table above. The pinned
start was kept, though with the mean walked a field at its prior sites
walks the identity too; whether it still earns its cost (the bound starts
far lower) was not measured.

**One realization for a walk-only network, measured 2026-10-26**
(`docs/benchmarks/gridded_walk_realizations.py`; the walk above, three
epochs of 100 evaluations, three seeds, CPU; table in
`figures/gridded_walk_realizations_cpu.txt`). With every realization
walking the same path, `S` realizations are `S` copies of one, and
the leaf's sites are already divided among them (`_sites`: the precision
tiled `S` times over `S`), so the bound -- log-determinant, fit, sites
term and the expected term summed over the copies over `S` -- is one
realization's in exact arithmetic. Mean over seeds:

| case | S | scores | amplitude | train s | sweep s | peak GB |
|---|---|---|---|---|---|---|
| E11 | 1 | RMSE 0.1197, NLPD -0.705, CRPS 0.0671, cov 90 0.863 | 0.64-1.00 | 72 | 0.16 | 1.2 |
| E11 | 8 | RMSE 0.1201, NLPD -0.704, CRPS 0.0673, cov 90 0.870 | 0.73-1.31 | 532 | 1.48 | 1.8 |
| vein | 1 | accuracy 0.965, IoU 0.874, Brier 0.034, log score 0.124 | 1.08-2.27 | 279 | 0.55 | 2.7 |
| vein | 4 | accuracy 0.966, IoU 0.877, Brier 0.033, log score 0.124 | 1.38-2.05 | 741 | 1.84 | 7.3 |

One realization is the same model, 7.4 times faster on E11 and 2.7 times
on the vein, where it also needs a third of the memory; time and memory
grow about linearly with `S`. Seed for seed the runs differ (the vein's
worst seed is 0 at one realization and 1 at four, accuracy 0.945 and
0.949), and the means agree well inside that spread.

A first run of this table said otherwise -- the vein's Brier 28% worse
at one realization than at four, and a single eight-realization seed
better still -- because the benchmark built its options before
`set_seed`, so every model's own seed (the search's Sobol design, the
features, the log-determinant probes) came from the unseeded package
generator, and no two runs searched alike. Isolated with
`docs/benchmarks/gridded_walk_copies.py` on the vein: at parameters and
sites trained at one realization, the bound at one and four is -93.1395
and -93.1394 (log-determinant, fit and the hidden units' bounds agreeing
to 1e-4), the leaf's marginal means to 3e-5 on a scale of 5, the
variances to 9e-5, and one E-step sweep moves the sites to within 5e-6
of each other; both on the dense route. Seeded, the two searches propose
the same 15 points of the initial design, their objectives 1e-5 to 1e-3
apart; from there each step of the search amplifies that rounding (the
gap 0.02 at the first step after the design, 19 nats fifteen steps on),
and the two still end at amplitude 0.933 and 0.932. Which seed lands in
a worse basin is decided by float32 rounding, at either `S`. In float64
the copies agree to 1e-12 (bound and prediction, `test_gridded_walk.py`),
so a network whose only depth is walks now takes one realization by
default; one with hidden axes keeps `REALIZATIONS`.

### Stage 7, decided 2026-10-26

The user's answers, in one round:

- **Cross-validation** refits a fold's *sites* and nothing else, the
  counterpart of `refit="variational"`: the hyperparameters stay at the
  full-data fit, the held-out rows' sites are dropped, every other site
  restarts from its start and an E-step runs to convergence. There is
  no search per fold. The rows are swapped into one model, as
  `VGPNetwork`'s folds are, and `method=`/`iterations=` are refused for
  a gridded model rather than read as something else.
- **The catalogue** declares the gridded classes *internal* while the
  branch is unreleased, enough for the completeness test. They are
  offered (experimental, categories of their own, parents only from
  their own family) when the user decides to merge: GeoScape has no way
  to train a model without Adam yet.
- **2-D data**: Walker Lake's exhaustive field, subsampled at 1e3, 1e4
  and 5e4 points, three draws each, scored on a random 20 000 of the
  points not drawn.
- **3-D data**: a synthetic field of known truth, for scale (1e4 to 1e5
  points), and **Tom East** -- GeoScape's Macpass 03 project, the "Tom
  East - free" export: 817 Zn assays from 43 holes, 2 m composites, in a
  217 x 381 x 316 m box -- scored by folds of whole holes through the
  cross-validation above. At 817 data no time advantage is expected;
  the case is the anisotropic drillhole geometry.
- **Equal wall time** is read off curves, not a matched point: a ladder
  of sizes on each side (grid spacing; inducing points x experts),
  scores against training plus prediction time, compared as Pareto
  fronts, with peak memory recorded.
- **The experts**: `VGPNetwork`, a `BasicGP` on `experts(from_kmeans(data,
  M), K)` with the expected kernel's defaults, M in {500, 1000, 2000,
  4000} and K keeping about 250 points an expert, trained full-batch
  below 1e4 data and by expert above. Both sides Gaussian with `BoxCox
  -> ZScore` for a grade, Matern 3/2 (the kernel the research gridded;
  the exponential cannot be gridded).
- **Shallow models only.** The walk against `GPWalk` is stage 6's
  measurement, cited rather than rerun; deep gridded models were never
  gated in 3-D.
- **On the GPU** (the user's call, the GPU having come free; an RTX 4060
  Ti, 16 GB). Stage 2 measured the gridded model slower there than on
  the CPU (73.5 s against 15 s at 5e4), a roadmap note, so this
  comparison measures it where it was slow. One capped process per
  configuration, a warm-up call left out of the timing, three seeds a
  point; the benchmark is `docs/benchmarks/gridded_vs_experts.py`.

### Stage 7, measured 2026-10-27

**One seed, and not the whole ladder.** The matrix ran seed 0 first,
cheapest first, and the user stopped it 33 hours in, after 29 runs.
Missing from the plan: the experts at 1000, 2000 and 4000 inducing
points on Walker at 5e4 (the 1000 run was cut off partway), the synthetic
field at 3e4 and 1e5, and seeds 1 and 2 everywhere. With one seed the
spread between draws is not measured, so differences of a few percent
are not findings. The driver skips a configuration whose result is
saved, so the rest can be run later without repeating anything.
Table: `figures/gridded_vs_experts.txt`; CRPS against seconds per case:
`figures/gridded_vs_experts_<case>.png`.

| Case | N | gridded, best | experts, best | experts at the gridded model's time |
|---|---|---|---|---|
| Walker | 1e3 | CRPS 70.8, rmse 138, 18 s (spacing 4) | 71.0, 136, 147 s (1000) | none that fast |
| Walker | 1e4 | 53.1, 105, 966 s (spacing 1); 53.2 in 828 s (2) | 57.2, 109, 1800 s (4000) | 59.4 at 1034 s (2000) |
| Walker | 5e4 | 41.0, 85.6, 4924 s (spacing 2) | 64.4, 124, 969 s (500, the only one run) | not run |
| synthetic | 1e4 | 0.196, 0.347, 1132 s (spacing 1.5) | 0.216, 0.375, 3279 s (4000) | 0.221 at 1350 s (2000) |
| Tom East | 817 | 3.17, 6.47, 22 s (spacing 3) | 3.14, 6.02, 119 s (500) | 3.38 at 63 s (250) |

- **From 1e4 data on, the gridded model leads on accuracy.** On Walker
  and the synthetic field at 1e4, every experts run is behind every
  gridded spacing but Walker's coarsest. The best experts run took
  almost twice the gridded model's time or more, and still scored about
  8% (Walker) and 10% (synthetic) worse on CRPS. More inducing points help
  the experts steadily (CRPS 65.9, 62.2, 59.4, 57.2 on Walker) at a cost
  that grows faster than the gain. At 5e4 the one experts run is far
  behind. At 1e3 the two tie on accuracy and the gridded model is four
  to eight times faster.
- **Spacing matters little once it is fine enough.** The two finer
  spacings agree to within 1% on every case at or above 1e4. On Walker
  at 5e4, spacing 2 matches spacing 1 in 64% of the time (4924 s
  against 7627 s).
- **Coverage.** The experts' 90% intervals cover 0.92–0.96: they are a
  little wide everywhere, the synthetic field most. The gridded model's
  cover 0.90–0.92 on Walker and 0.88 on the synthetic field: a little
  narrow there.
- **Memory.** On Walker and the synthetic field below 5e4, the gridded
  model held less on the GPU (0.5–1.2 GB against 1.4–3.8 GB for the
  experts). At 5e4 it held 5.4–6.7 GB, against 2.8 GB for the experts'
  one run. On Tom East the experts held less (30–140 MB against
  90–600 MB). Host memory was 1.7–3.1 GB on both sides throughout.
- **Tom East is a draw on CRPS, with different failures.** The experts
  are ahead on rmse (6.02 against 6.47) but cover 0.82–0.85 out of fold.
  The gridded model covers 0.95 at every spacing. The coarsest spacing
  (8 m) reads rmse 53.7 out of fold: with no range prior, the gridded
  model fits long ranges and an amplitude of about 2.6 to 817 data, and
  a held-out hole's latent variance (about 5–6) comes back through the
  log link as grades of hundreds of percent. A range prior for the
  gridded model is the obvious next step and is not built.
- **Walker at spacing 4 failed from 1e4 data, not understood.** At 1e3 it
  is the best spacing (CRPS 70.8). At 1e4 it scores 129, worse than
  with a tenth of the data, its intervals very wide (coverage 0.95,
  goodness 0.98). At 5e4 it scores 50.3, against 41.0 for spacing 2. One
  candidate is the range floor: 15 spacings is 60 m at spacing 4,
  possibly above Walker's short-range structure once the data can see
  it. That candidate is not checked. The bad fit at 1e4 suggests a search
  that also landed somewhere bad.

**The experts needed settings of their own to be a fair opponent.** Each
was measured, and the benchmark's comments hold the numbers:

- An `Isotropic(50)` in front of the inducing points, as the manual's
  Walker models have. `BasicGP`'s range prior has its mode at one in
  the transform's units, so without a transform it pulls the ranges to
  a metre (rmse 198 against 138 on Walker at 1e3).
- A fixed 2000 iterations full-batch, not `training_tolerance`. At 0.01
  the rule stopped at 123 iterations, 330 nats short of convergence
  (rmse 179 against 140). At 0.001 it stopped at 513, 60 nats short (rmse
  147).
- 1000 epochs of `train_by_expert` from 1e4 data. The default 10 left
  rmse at 206. Thirty, 100, 300 and 1000 epochs gave 159, 131, 117 and
  113, against 110 for 2000 full-batch iterations in 1191 s.
- On Tom East, a `BoxCox` shift of one percent on both sides. With the
  default shift the exponent trains to zero (a logarithm) and the
  smallest assays, at 0.005%, put samples at thousands of percent.

**The device favours the gridded model.** The RTX 4060 Ti runs float64
at about 1/64 of its float32 rate. The experts compute in float64 and
the gridded model in float32, so on this GPU the time axis is tilted
toward the gridded model by more than either method's design. Stage 2
measured the gridded model faster on the CPU than on the GPU, so a CPU
comparison is the fairer one for the time axis. It is not run.

## What changes in geoML's rules

`CLAUDE.md` says all computation is float64 and all training is
gradient-based. Both stay true of every model but `GriddedVGP`, and say so.
