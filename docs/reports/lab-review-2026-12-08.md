# Review of the legacy Lab scripts (2026-12-08)

The folder `C:\Users\Ítalo\OneDrive\Python\Lab\geoML` holds about 340 Python
scripts and notebooks, roughly 110 000 lines written from 2018 to 2025. This
review read them but did not run them. Each idea was checked against the
current package (0.10.20), `docs/roadmap.md` and the changelog. Six reviewers
read one share each:

- `Covariance/`, `Linear algebra/`, `sympy/` and the root scripts;
- `Scrap/` without `vgp_*`;
- `Scrap/vgp_*`;
- the VGP, deep, neural and Bayesian-net folders;
- the sparse, structural, transform, validation and test folders;
- the four old package snapshots (`geoML mk1`, `mk2`, `mk3`, `2025_09_08`).

Long files were read in part: the header, the class list and the key
bodies. Almost nothing in the folder records an outcome in a comment, so
"how far it got" below means how complete the code is, not a measured
result.

**Decisions (the user, 2026-12-09)**, filed in `docs/roadmap.md`. These
supersede the verdicts below:

- **Heteroscedastic likelihoods** were dropped on purpose. Noise that varies
  with grade is the warping's job, and noise that varies with location alone
  is rare and hard to justify. Reopen if a dataset needs it. Recorded under
  "Refused without measuring".
- **Beta likelihood**: a two-part composition already does it. Recorded under
  "Already here under another name".
- **Balances**: not kept. Recorded under "Refused without measuring".
- **Curl-free vector fields**: `StructuralField` was where that experiment
  ended up. Reopen if a dataset needs it.
- **Presence-only data**: `AnomalyVariable` already does this.
- **Gated kernel mixture**: tied to the tapered GP, being the selection bank
  with its weights certain. Filed at low priority under the tapered-GP item.
- **Masked-domain Matérn prior**: low priority, as a new model, extended to
  GMRF/SPDE on non-Euclidean geometries such as the sphere.
- **Variational Fourier features**: low priority, extended past 1-D through
  turning bands as in `latent/fourier.py`.
- **Amortized sites**: low priority.
- **Everything else**: left out.

**Summary.** About 90% of the folder is either the ancestor of something
geoML now does better, or an idea the roadmap has already measured and
rejected. What remains is a short list. One item is a **feature the package
used to have and lost**: heteroscedastic likelihoods. The rest fall into two
groups: a few modelling ideas with real geoscience value, and a handful of
small, self-contained additions.

## 1. The categories, and where each one stands

| Category | Lab scripts (examples) | Where it stands in geoML |
|---|---|---|
| Structural fields, gradients and directional data | `Scrap/structural_trend_3D_mk1-3`, `vgp_structural_field`, `vgp_inducing_gradients`, `derivada_covariancia_analitica`, `full_directional_cov_scaling` | **Done.** `StructuralField`, `GradientConstrainedInput`, exact `covariance_matrix_d1/d2` (0.6.6) |
| Faults | `Structural/deterministic_faults`, `faults_2d_*`, `Covariance/faulted_covariance`, `Deep GP/faulted_VGP` | **Done.** `ImplicitFault`/`BellFault2D` (the descendant of `deterministic_faults.py`), `FaultDisplacement`, `FaultNetwork`, `search_throw` |
| RBF and implicit surfaces | `Scrap/rbf_*`, `spline rbf 1d`, `structural_field_2d_RBF_test`, `rbf_cov_positive`, `generalized_cov_eig` | **Done** (`math/rbf.py`, `HermiteRBF`). IRF-k is refused in the roadmap |
| Experts, ensembles and product of experts | `Scrap/sparse_GP_ensemble_*`, `vgp_ensemble_*`, `gp_ensemble`, `PoE_test`, `block_diag_test` | **Done.** The experts, the weight rules and `ProductOfExperts` go well past these |
| Gridded, Kronecker, circulant and SPICE | `Scrap/vgp_gridded_layer_mk1-12`, `vgp_tree_tensorized_*`, `kronecker_gp`, `Covariance/kronecker_*`, `SPICE/`, `circulant.py`, `vgp_fourier` | **Superseded** by the `gridded-gp` port (`GriddedVGP`). The roadmap finds no time advantage below about 1e4 data |
| Scalable linear algebra | `Linear algebra/logdet *`, `lanczos_gp`, `Scrap/lanczos_*`, `feature_logdet` | **Parked.** CG and Lanczos sit unused in `math/linalg.py`. Roadmap item L says Cholesky first, and these only past 1-2e4 inducing points |
| Variational family | `vgp_augmented_layer_*`, `vgp_natural_layer`, `natural gradients`, `FastGP` (2025 snapshot) | **Rejected.** "The variational family is not why intervals tighten", and natural-gradient steps were rejected on 2026-10-09 |
| Gradient-free training | `Scrap/Gradient free optim/*`, `alternative_train`, `mk1/genetic.py`, `variational_gp_test` | **Rejected** (2026-09-03, "Gradient-free training experiments") |
| Warpings and flows | `Scrap/box_cox`, `keras layers`, `adjust_d_FC`, `warping.py`, `Deep learning/*cnf*`, `normalizing_flow` | **Done or rejected.** The parametric links and `Spline` are in. The flows are "correct but not superior" |
| Compositions | `pragmatic_compositional_transform`, `delta method change of support`, `mk3/compositional likelihood ilr` | **Mostly done.** `PowerSimplex`/`CensoredSimplex`; the delta method was removed in 0.5.8. One small residue (§3.2) |
| Categorical likelihoods and topology | `Scrap/topology`, `experimental_likelihoods`, `classification_multinomial`, `vgp_classification_likelihoods_mk1`, `LowRankGaussianIndicator` (2024 snapshot) | **Done.** Indicators, `ContactGraph`, `CategoryMapIndicator`, boundary columns |
| Deep GPs and coordinate warping | `Deep GP/*`, `vgp_autoregressive_layer`, `differential_GP_test`, `Transform/displacement_field_gp_potential`, `fold_tree` | **Done.** `Concatenate` trees, `GPWalk`, chapter 17 |
| Validation folds | `Validation/wasserstein k_fold`, `validation_comparison`, `CAST_*.R` | **Done.** `spatial_k_fold` (kNNDM). The soft-membership prototype here is the one the package notes reject |
| Fourier and spectral features | `sparse_spectrum_GP`, `spectral_features`, `fourier_features_walker`, `Covariance/hilbert_cov`, `variational fourier features` | **Present but hidden** in `latent/fourier.py`, on purpose. VFF as an inducing family is untested (§4.3) |
| Non-stationary covariances | `covariance_weights_*`, `mixing_weights`, `kernel_neural_net`, `integral_non_stationary`, `non_stationary_gridded`, `vgp_experimental_layers` (`NonStationary`), `Transform/dynamic ellipsoid` | **Partly open.** `Anisotropy*Dynamic` exists, and LVA as a transform is roadmap item L (§4.1) |
| Grid priors: MRF/SPDE and process convolution | `Variational GP/markov random fields*`, `vgp_markov_random_fields`, `vgp_gridded_layer_mk5 convolutional` | **Absent** (§4.2) |
| Neural and amortized models | `Neural Process/*`, `Scrap/conditional_neural_process*`, `Bayesian net/*`, `Deep learning/walker_*`, `Deep features/*`, `vgp_convolutional_mk1-4`, `vgp_nnet` | **Absent, and off strategy.** Only the amortized sites are worth a thought (§5) |
| Utilities, demos and benchmarks | `_TEST_SCRIPTS/*`, the Walker and sunspot scripts, `make_directions_3d`, `test_einsum`, `Tensorflow issues/` | Already in the manual and the tests, or obsolete |

## 2. Lost feature: heteroscedastic likelihoods — revive

- **What it is.** `HeteroscedasticGaussian` and `HeteroscedasticLaplace` are in
  `geoML 2025_09_08/likelihood.py:708` and `:832`. Each reads two latent
  columns, one for the mean and one for the log noise variance. Training
  takes 8×8 Gauss–Hermite over the two marginals, or Monte Carlo. The
  changelog lists "Heteroscedastic likelihoods" as a 0.3.3 feature.
- **What happened to it.** Nothing in `geoml/`, the roadmap or the
  changelog says it was removed. Only stale `.pyc` files in
  `geoml/__pycache__` still match. It most likely disappeared when the
  scalar and multivariate likelihoods were merged into one
  `_ContinuousLikelihood`, with no decision recorded.
- **Why it matters.** Noise that varies in space or with grade is common in
  assay data: a nugget that grows with grade, or differs by lithology,
  laboratory or drilling campaign. Today geoML has a single noise per
  likelihood, plus `Mixture` and `LikelihoodMixture`, which give each
  population a fixed scale. `Multiply` and `Exponentiation` can make a
  latent amplitude vary, but that is the ground's variability, not the
  measurement's.
- **Cost (M).** The old code does not port as it is. The current likelihood
  also has to integrate the noise out in `integrated_backward`, give a
  `noise_variance`, draw rotated `measurement_samples`, and keep the
  `warping.elementwise` rule. Each of these must now read a per-location
  scale. It touches the catalogue (size rule `2×`), the `_COLUMNS`
  declarations and persistence.
- **Gate.** Synthetic data with a known noise field. Then Jura or Walker
  out of fold, comparing coverage and `spread_check` against one noise.
  The `spread_check` figure is the diagnostic that would show the need.

## 3. Small, self-contained additions

### 3.1 A `Beta` likelihood for data in (0, 1) — maybe (S)

Source: `mk3/snapshot 2021_08_13/likelihood.py`. A sigmoid location with a
trained concentration. It suits recoveries, porosities, and shares measured
as fractions. The package has no Beta likelihood: the "Beta" in the roadmap
(line 3455) is the support law, not an observation model. A logit warping
under a `Gaussian` already covers most of this, so first measure whether
Beta's variance-tied-to-mean shape helps on real data.

### 3.2 User-chosen balances for compositions — maybe (S)

Source: `mk3/compositional likelihood ilr.py`. It takes a contrast matrix
(Helmert by default, or one the user gives), with the note that sensible
contrasts are geological: major against minor, oxides against sulfides.
`warping.py:2083` says no balance matrix has to be chosen, which is true for
the log-determinant, not for interpretation or for a per-balance warping or
noise. This is worth a small option only if a user wants named balances.
Otherwise `CenteredLogRatio → RobustPCA` covers the learned low-rank part.

### 3.3 Curl-free vector fields from vector observations — maybe (S–M)

Sources: `Scrap/conservative_vector_field_mk1.py`, `vector_field_make_ribbon.py`.

- **What it is.** A 3-D vector field predicted as the gradient of a scalar
  GP from observed vectors, with streamlines or ribbons traced along it.
- **What exists.** The exact directional covariances already give the
  blocks, and `GradientConstrainedInput` takes gradient observations.
- **What is missing.** Two things: predicting and exporting the vector
  field itself, and tracing along it. Uses would be paleocurrent and
  lineation trends, fluid-flow or alteration vectors, and fold-axis
  tracing.
- **First step.** Check whether `StructuralField` plus a `VectorVariable`
  output already does it without a new class.

### 3.4 Presence-only (one-class) likelihood — low (S)

Sources: `Variational GP/shifted_binary_likelihood.py`, `OneClass` in
`mk3/likelihood 2021_02_03.py`. A binary likelihood with a trained shift,
for mineral-occurrence data with no recorded absences (prospectivity). No
equivalent exists. It is out of the package's current scope, so file it
only if a prospectivity user appears.

## 4. Modelling ideas with geoscience value

### 4.1 Non-stationarity through gated kernel mixtures — measure against roadmap item L

Sources: `Covariance/mixing_weights.py`, `covariance_weights_*`,
`Scrap/kernel_neural_net.py` (`NonStationarySum`), and `NonStationary` in
`vgp_experimental_layers.py`.

- **What it is.** `k(x, x') = Σ_i w_i(x) w_i(x') k_i(x, x')`, with
  softmax-gated weights over a few anisotropic kernels. It is positive
  definite by construction and differentiable. It changes the covariance's
  shape locally, where `GPWalk` and the warping transforms move the
  coordinates.
- **Relation to the roadmap.** It is the obvious rival to "L —
  Locally varying anisotropy, as a transform" (roadmap ~2263), and should
  be measured against it rather than built separately.
- **What is new.** `GaussianMixture` gates the outputs of GP nodes; this
  gates the kernels inside one node. That distinction is the open part.
- **Verdict.** Add it to roadmap item L as an alternative arm.
- **Lower priority.** The process-convolution and Gibbs forms in
  `integral_non_stationary.py` and `non_stationary_gridded.py` answer the
  same need at higher cost and with more identifiability risk.

### 4.2 Masked-domain Matérn prior (GMRF/SPDE with barriers) — worth a design note (L)

Sources: `Variational GP/markov random fields mask.py`, `markov random fields.py`,
`Scrap/vgp_markov_random_fields.py`.

- **What it is.** Grid Laplacian eigenpairs by Lanczos, mapped through the
  Matérn spectrum `(2ν/κ² + λ)^(ν/2)`. The mask script builds the Laplacian
  over a domain with excluded rings.
- **Why it is interesting.** Correlation then **does not cross the
  barriers**, as in INLA's barrier model. A grade field confined to its
  domain, or broken across a fault or a dyke, gets that behaviour from the
  geometry, with no fitted transform.
- **What exists.** No kernel in geoML can express it. It would live
  naturally beside the gridded port, which already has the Kronecker, CG
  and Lanczos machinery.
- **Cost and limits.** Expensive: a new prior and a new prediction path.
  It is also tied to grids, while drillhole data are scattered.
- **Verdict.** File it as a research item with a short design note before
  any code. The first gate is a 2-D grade field with a barrier, against
  `ImplicitFaultBlocks`.

### 4.3 Variational Fourier features as an inducing family — low

Sources: `Scrap/vgp_gridded_layer_mk12 fourier features.py`,
`Covariance/variational fourier features.py`.

- **What it is.** Inducing variables that are Fourier coefficients on the
  box (Hensman 2017): a diagonal `Kuu` and no Cholesky.
- **Relation to rejected work.** The roadmap's "family does not matter"
  result concerns `q`, not the inducing basis, so this is untested rather
  than rejected.
- **Limits.** Clean only for Matérn ½ and 3/2, effects at the box edges,
  and `(2F+1)^d` features. Plausible only for 1-D series and downhole
  profiles.
- **Verdict.** Leave it unless a long 1-D series case appears.

## 5. Hypotheses, not candidates

- **Amortized sites (`Scrap/vgp_nnet.py`, `NetGP`).** `alpha_white` and
  `delta` become a neural-network function of the inducing coordinates.
  This could cut the per-expert parameter count behind "many small experts
  cost more". It is unmeasured, and it runs against the conjugate-trainer
  item L. Mention it only if expert scaling reopens.
- **`RefinerExperts` (2024 snapshot).** Sequential experts weighted by the
  cumulative fraction of explained variance. Revisit only if the
  expert-weight rules reopen; `docs/expert-weights.md` holds the current
  measurements.
- **`Refine` / `VGPMultiscale`** (`Variational GP/refined gp*.py`, 2024
  snapshot). A coarse global GP plus local fine GPs on blocks. It is mostly
  `MultiStructureGP` plus experts. Check first whether the "local detail
  with local inducing sets" structure is already expressible.
- **Monotone GP** (`Interpolation/monotonic GP.py`). A GP on the derivative
  with an erf integral kernel, for quantities monotone in depth or time. It
  has no current use case.
- **A k-NN KL score between ensembles** (`Variational GP/knn kl_div.py`).
  A divergence score beside CRPS and `variogram_score`. Its bias at the
  sample sizes in use is unknown, and it is not a proper score in the
  sense the package's scores are, so the priority is low.

## 6. Leave in the Lab

Everything not named above. In particular:

- the CNN/convolutional GP lines (`vgp_convolutional_mk1-4`,
  `mk3/convolution*.py` with its Wasserstein-in-ELBO term);
- neural processes and the Bayesian nets (same prior at higher cost, and
  no calibration guarantee);
- deep kernels on learned features;
- turning bands and banded GPs;
- the tensorized and low-rank posteriors (mk3–mk11);
- the gradient-free optimisers;
- the delta method;
- complex-valued GPs (no geoscience case);
- the old Walker and sunspot benchmarks.

The `_TEST_SCRIPTS` and early notebooks are the manual's ancestors and add
nothing.

## Suggested next steps, in order

1. File heteroscedastic likelihoods on the roadmap as a lost feature
   (M), with the gate in §2.
2. Add the gated kernel mixture (§4.1) as an arm of roadmap item L,
   "Locally varying anisotropy".
3. File the masked-domain prior (§4.2) as an L research item that needs a
   design note first.
4. File §3.1–3.3 as small items, each with "check first" noted, and note
   §3.4 and §5 only if their use case arrives.
