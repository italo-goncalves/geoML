# Nearest-data conditioning

Design record, opened 2026-12-14. Status: built as option A of section 4,
`models.NearestGP`, one variable with a Gaussian likelihood, beside the
legacy `GP` and with nothing of `VGPNetwork` or `BasicGP` touched. Measured
on Walker Lake (section 3). Not released. Since 2026-12-14 `GP` itself
follows `NearestGP`'s conventions (section 3, "GP as the reference"), and
both write `noise_variance`.

The research behind this record is in the project "High density inducing
points" (`report/subset_conditioning.pdf`, tests R0 to R8, each with its
claims written before the run). Every figure quoted below is numeric, from
synthetic fields of 2 000 to 100 000 data, mostly in the plane, and is
evidence, not proof.

## 1. What it is

A Gaussian process conditioned, at each location, on the `n_near` data
nearest it: its **neighbourhood**. No inducing points, no experts, no
blend.

| | Today (experts) | Nearest-data conditioning |
|---|---|---|
| Conditions on | inducing points, a set per expert | the data themselves, a neighbourhood per row |
| Mean, variance | blend of the experts' | simple kriging in a moving neighbourhood |
| Realizations | one random-feature prior draw, corrected per expert, blended, rescaled | one random-feature prior draw, corrected on each row's neighbourhood, with one noise draw per datum |
| Trained | variational parameters and the kernel, on the bound | the kernel and the noise, on a nearest-neighbour (Vecchia 1988) likelihood |
| Cost per row | one solve against each active expert's factor | one system of size `n_near`, assembled and factorized |

It is the roadmap's "Experts as blocks of one GP, conditioned in sequence"
with the conditioning sets cut to the nearest data, which that entry names
as the way out of the `(27 m)^3` neighbourhoods in three dimensions.

## 2. What was measured

Against the exact GP, on 4 096 data at 64 per squared range, noise 0.1:

| Kernel | Error of the mean, 64 neighbours | Experts of 282 points (stand-ins) | Increments of realizations, 64 neighbours | Experts |
|---|---|---|---|---|
| Matern52 | 0.053 sd | 0.209 sd | 0.4% | 30% |
| Matern32 | 0.015 sd | 0.172 sd | 0.03% | 18% |
| Exponential | 0.003 sd | 0.102 sd | under 0.01% | 6% |

- The experts there are square blocks with 10% borrowed points and the
  coverage weights, not `geoml.data.inducing.experts`; their increment
  figures include the rescale to the blended variance (about a third of
  them without it).
- The variance is over-stated by at most 1% with 64 neighbours, against
  up to 3.7 times at the experts' seams.
- **The Gaussian kernel is not served**: 0.35 sd with 64 neighbours and
  0.24 with 128. A smooth kernel wants a global set of inducing points,
  which is what a single expert already is.
- **Cost**: 23 microseconds per row with 16 neighbours and 128 with 64 (one
  thread, mean, variance and 20 realizations), the same at 10 000 and
  100 000 data. In seconds the experts' moments are about 7 times faster
  than 64 neighbours; at equal seconds the neighbourhoods are still the
  more accurate (32 neighbours against experts of 501 points: 0.135
  against 0.193, 0.056 against 0.134, 0.017 against 0.077 sd).
- **Training**: with 32 earlier neighbours the maximiser of the
  nearest-neighbour likelihood is within 1% of the exact maximum-likelihood
  range, sill and noise (2 048 data), and within 2.5% with 16.
- **A probit likelihood**, one Gaussian site per datum fitted by local
  steps: converges, and needs 32-64 neighbours for the exponential kernel,
  64-128 for Matern32 and 128 for Matern52. With too few the variance is
  under-stated (by up to 12% at 64 for Matern52).
- **Sample support** does not let the data thin, and on long supports the
  neighbourhood needed grows (256 or more at supports of 4 data spacings).

### The random features

Independent draws from the kernel's spectrum, as `BasicGP._feature_basis`
makes them, fail where data pin the field: the data cancel all of the
prior draw but its highest frequencies, which 1 024 draws sample poorly.
The increment variance of a realization near data was 10-30% off.
`geoml.latent.nearest.lattice_frequencies` changes three things and
brings it to 1-2%:

- a heavier-tailed proposal (the mixture's weights to the power 0.25) with
  importance weights;
- stratified moduli and a lattice over directions;
- a cosine and a sine of each frequency, not a cosine with a random phase
  (the phase form stops near 5%).

The same test found that today's realizations, with inducing points a
quarter range apart or closer, have increment variances 38-50% off for the
Matérn kernels (run with the package's own code at 884c614). The cause is
`_whitened_prior`: the features' own Gram matrix stands in for the kernel
matrix, and its Monte Carlo error is large against the smallest
eigenvalues. Conditioning the same prior draw directly, without the
whitening, gave 0.2-2.2% with the lattice, and kept experts sharing one
prior draw consistent. That is a separate change to `BasicGP`, not made
here.

## 3. What is in the package

- `geoml.models.NearestGP(data, variable, covariance, warping, n_near,
  options, interpolation)`: one continuous variable, a Gaussian likelihood, the
  parameters of `GP` in the same registration order (the covariance's, the
  warping's, `noise`), so a save reopens with `NearestGP.open`.
  - `train(max_iter, batch_size)`: Adam on the nearest-neighbour
    likelihood, each datum given its `n_near` nearest earlier data in a
    coarse-to-fine ordering seeded by `options.seed`, both found again at
    the start of each call of `train` (and by `log_likelihood`) in the
    transform's current coordinates, and kept through the call; a change of
    the coordinates by a constant factor (an isotropic range) keeps the
    table, which is held in a variable so the compiled likelihood reads a
    rebuilt one without retracing. `batch_size`
    draws a random set of conditionals scaled by N over the batch, from a
    stateless Philox generator keyed by the seed and the step; `None` is
    the full batch, fine up to about 16 000 data. The warping's
    log-Jacobian is in the likelihood as in `GP`'s.
  - `predict(newdata, n_sim, n_near)`: each row's neighbourhood from a
    k-d tree of the data in the trained transform's coordinates,
    `local_moments` in blocks of rows bounded in memory. `latent_mean`,
    `latent_variance` (noise included) and `prediction` are written as
    `GP` writes them; `prediction` is the warped mean
    `E[g(z)]`, `z ~ N(mean, field variance + noise)`, by the 64
    Gauss-Hermite nodes of `likelihood`, as `GP`'s now is (see below).
    `noise_variance` is written too (see below). With `n_sim` above zero,
    realizations of the latent field `f` with the noise integrated out as
    `VGPNetwork` stores them, `E[g(f + eps)]`, `eps ~ N(0, noise)` by the
    8 nodes of `likelihood`, so their mean over many tends to
    `prediction`: one lattice-feature prior draw (frequencies keyed
    by the seed, weights drawn once per call), corrected by `local_draws`
    with one noise normal per datum, a function of the seed, the datum's
    number and the realization alone (`network._location_normals` over the
    number), so the blocks cannot change them.
  - `Spherical` and `Cubic` have no random features: realizations are
    refused with a message, the moments work.
  - `interpolation=True` fixes the noise at 1e-6 and leaves it out of
    training, as `GP`'s does; it is the last constructor argument, so a
    model saved before opens unchanged. Trend and directional data stay
    out of `NearestGP`.
- `GP` as the reference (2026-12-14). `GP` keeps its class, arguments,
  parameters and one factorization, and writes what `NearestGP` writes,
  by the helpers they share in `models.py` (`_prior_draw`, `_prior_at`,
  `_integrate_back`, `_noise_variance`):
  - the fit term of the log likelihood divides the data by the covariance's
    diagonal, so it is the Gaussian density under `kernels.Scale` and with
    directional data (it was not: +14.8, -2.9 and -2.6 nats at amplitudes
    0.25, 4 and 9);
  - `prediction` is `E[g(z)]` by 64 nodes, also at `n_sim=0`; the old
    average of 50 fixed normals sat 0.154 latent sd above it at every row;
  - realizations are Matheron's rule with the same lattice prior draw, the
    same per-datum noise draws (keyed by the datum's number) and the exact
    weights of all the data, then the noise integrated by 8 nodes; they
    are `NearestGP`'s with `n_near` at least the number of data. With
    `use_trend` the correction takes the universal-kriging weights `W` (the
    simple-kriging weights plus `(T* - K* C^-1 T) (T' C^-1 T)^-1 T' C^-1`),
    so `W y_s` is the predictor applied to a simulated data set and the
    realization has the posterior's mean and covariance, the trend's
    uncertainty included. With directional data the prior's slope at a
    directional location is the derivative of the features
    (`latent.nearest.lattice_features_d1`, the transform's Jacobian carried
    by `kernels._transform_jvp`). A covariance with no random features
    (`Spherical`, `Cubic`, `Sum`, `Product`, `Linear`) refuses `n_sim`
    above zero with a `ValueError`;
  - cut-offs on the training variable are not used (`GP` stores no
    proportions), so `predict` no longer fails on them;
  - `_GPModel` records the options a model drew in the arguments a save
    writes, so `GP`, `NearestGP`, `VGPNetwork` (and the others on that
    base) built without options replay their seed after `open`.
- Measured after the fix (2026-12-14, 40 to 60 data, Matern32): the fit
  term against the NumPy density differs by 1.4e-14 nats at amplitudes
  0.25, 1, 4 and 9; 400 realizations at 41 places on a line have a
  correlation of 0.04 between places 100 apart (the posterior's is 0) and
  0.870 between places 2.5 apart (0.862); 2 000 realizations have the
  posterior's mean to 2.3 standard errors, its variance to 6% and the
  variance of increments to 7.5% (sampling errors of 2 to 3%), plain and
  with a trend. `GP.predict` on the Walker grid (470 data, 78 000 cells,
  Matern32, ZScore, untrained, one call each, the median of three warm
  calls; the first call, with the trace, in brackets): `n_sim=0` 0.32 s
  before and 0.48 s after (1.86 s); `n_sim=20` 0.33 s before and 0.80 s
  after (1.45 s). What was added is the realizations' features (2 048 per
  row and draw) and, at `n_sim=0`, the 512 back-maps per row of the
  noise variance.
- `noise_variance` of a prediction, as `VGPNetwork`'s Gaussian likelihood
  defines it (`likelihood.integrated_backward`): the spread of
  `g(f + eps)` over the noise `eps` about its integral over `eps`, in data
  units squared, averaged over the realizations. With none it is the same
  spread averaged over the latent field's normal law by quadrature: 64
  nodes on `f` and 8 on `eps` (against 200 by 200: relative error 7e-4
  for a log warping, the 8 nodes on `eps` being the limit; 8 on `f` too
  gave 1%). `uncertainty` is not written for a continuous variable, it
  would equal `latent_variance`.
- `geoml.data.neighbours`: `coarse_to_fine` (an ordering, farthest first
  then random), `nearest` and `earlier_nearest` (neighbourhoods by k-d
  tree; exact; 200 000 points in space with 32 neighbours in 2 s).
- `geoml.latent.nearest`: `local_moments`, `local_draws`,
  `conditional_log_density`, `lattice_frequencies`, `lattice_features`,
  `lattice_features_d1`.
- `geoml/test/test_nearest_data.py`: all the data gives the exact
  posterior and the exact likelihood (1e-10, 1e-8); a smaller
  neighbourhood never lowers the variance; realizations have the moments
  and the increments the rule gives; an empty place takes no part; the
  likelihood has a gradient.

The two modules are internal: `NearestGP` is the only reader, and the
catalogue lists the model and its calls under the workflow `nearest`.
`geoml/test/test_nearest_model.py` checks the model: all the data gives
`GP`'s likelihood and prediction (1e-6, 1e-8); training reaches the exact
maximum-likelihood range and noise on Walker Lake to 5%; realizations have
the predicted mean, variance and increments and do not depend on the
blocks; a save reopens; unsupported input is refused; a datum is
reproduced where there is no noise; `interpolation` fixes the noise and
equals `GP`'s; `noise_variance` is the nested quadrature. All the data
gives `GP`'s realizations too, draw for draw. `geoml/test/test_exact_gp.py`
turns the roadmap's findings into tests: the fit term against a NumPy
Gaussian density (1e-6) under `Scale` and with gradients; `prediction` as
an expectation (1e-4 against 200 nodes); distant rows uncorrelated and
neighbouring ones near the posterior's; realizations independent of the
batches (1e-12); the posterior's mean, variance and increments with 2 000
draws, plain, with a trend and with gradients; the refusals; cut-offs; the
noise variance; and the replayed seed.

### Walker Lake

The roadmap's gate, run before the model (470 data, `V`, the 78 000-cell
grid; `geoml_nearest_walker.py` in the research project), against the exact
GP at the parameters of each trained model:

| | RMS z of the mean | Increments of realizations |
|---|---|---|
| Blend of 4 and 9 trained experts | 0.11 to 0.30 | 21% to 79% off |
| Nearest 32 | 0.03 to 0.10, in less time | 4% or less |
| Nearest 64 | under 0.02 | 4% or less |

z is the error of the mean in standard deviations of the exact posterior.
The realizations' increments against the exhaustive field showed no
measurable difference between the arms. The model itself, trained on the
Walker data with `n_near=32`: range and noise within 1% of the exact
maximum-likelihood ones (a Matern32 kernel, the warping fixed), 400
full-batch steps in about 10 s on one CPU; with 200 conditionals a step,
within 6% after 600.

## 4. Where it attaches: A, built

Three ways, in the order of how much they change; A was chosen and built.

**A. A model of its own**, `models.NearestGP(data, variable, kernel,
transform, warping, options)`, beside `GP`, for one variable with a
Gaussian likelihood. It reuses the containers, the transforms, the
warpings and `ContinuousVariable.update`, and has its own `train`
(minibatches of the nearest-neighbour likelihood), `predict` and
realizations. Nothing of `VGPNetwork` or `BasicGP` is touched, so today's
behaviour stays bit for bit by construction. It cannot sit in a deep
network or feed a non-Gaussian likelihood until it grows sites.

**B. A node**, a sibling of `BasicGP` under `_GPNode` holding the data in
place of inducing points, inside `VGPNetwork`. It gets the likelihoods,
several variables and the prediction plumbing at once, but the network
assumes inducing points throughout (`BasicInput.n_ip`, the per-expert
parameters, `_blend`, `train_by_expert`, slots, `refresh_cached`), and a
node whose state depends on the row's neighbourhood breaks the "refresh
once, then predict rows" contract.

**C. A data-side correction to `BasicGP`**: keep a coarse single expert
and add the neighbourhood as a residual correction. The research refuted
this as planned (tests R0 to R2: a tier fitted alone and then corrected
errs by 0.4 sd and under-states the variance; it works only if the tier
is fitted with the data term in its objective).

Recommended: A first, measured on Walker Lake against the blend and the
exact GP (the roadmap's gate: it goes on only if it beats the blend on
scores or memory at equal time), then B's site machinery if it pays.

## 5. Not done

- A row's neighbourhood shared by a tile of rows on a grid, which would
  cut the cost per row (being measured).
- Non-Gaussian likelihoods (the sites of B), several variables, deep
  networks, sample support, and a trend or directional data in
  `NearestGP` (`GP` has them).
- Random features for `Spherical` and `Cubic` (none exist today either).
- A data container edited after construction: the data are read once.
- The change to `BasicGP`'s whitened prior that section 2 describes.
