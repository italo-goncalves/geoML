## unreleased
Nearest-data conditioning: a Gaussian process that conditions each location
on the data nearest it (design record `docs/subset-conditioning.md`,
*December 2026*).
* **`models.NearestGP`**, a model of its own beside `GP`, for one continuous
variable and a Gaussian likelihood. Each prediction row is simple kriging on
its `n_near` nearest data (32 to 64), a cost per row that does not grow with
the number of data; the kernel, the noise and the warping are trained on the
nearest-neighbour (Vecchia) likelihood, each datum given its nearest earlier
data in a coarse-to-fine ordering, in full batch or in minibatches of
conditionals (`train(batch_size=)`). The ordering and the neighbourhoods
are found again at the start of each call of `train`, and by
`log_likelihood`, in the transform's current coordinates when it has moved
them by more than a scale (trainable anisotropy), so a likelihood after
training is the same after save and open. `predict(n_sim=)` draws realizations
from one random-feature prior draw corrected on each row's neighbourhood,
with one noise draw per datum, so they do not depend on how the rows are
split into blocks. `prediction` is the warped mean, the expectation of the
back-map over the latent mean and variance (noise included) by 64
Gauss-Hermite nodes -- `GP`'s 50 draws carried a sample-mean bias of about
0.15 latent sd until the change below -- and each stored realization is the
back-map with the noise integrated out (8 nodes, as `VGPNetwork` stores
them), so their mean tends to the prediction. `interpolation=True` fixes
the noise at 1e-6 and does not train it, as in `GP` (the last constructor
argument, so a model saved before opens as it was). Nothing of
`VGPNetwork` or `BasicGP` changes; `GP` does, below.
* **Measured on Walker Lake** against the exact GP at equal parameters: the
blends of 4 and 9 trained experts err by 0.11 to 0.30 standard deviations in
the mean and 21% to 79% in the increments of realizations; 32 neighbours by
0.03 to 0.10 and 4% or less, in less time; 64 by under 0.02. With 32
neighbours training lands within 1% of the exact maximum-likelihood range
and noise.
* **Limits**: the Gaussian kernel is not served (0.35 sd of error at 64
neighbours); `Spherical` and `Cubic` have no random features, so
realizations are refused and the moments work; the data are read when
the model is built. No non-Gaussian likelihood, second
variable or network node yet.
* New internal modules `geoml.data.neighbours` (the ordering and the
neighbourhoods, by k-d tree) and `geoml.latent.nearest` (the algebra and the
lattice random features). The catalogue lists the model under the workflow
`nearest`; `CONTEXT.md` defines nearest-data conditioning, neighbourhood and
ordering.
* **`NearestGP.predict` in tiles on regular grids** (`tiles=True`, the
default; `Grid1D`, `Grid2D`, `Grid3D`, `GridND`, `RotatedGrid3D` and the
block grids on them). The rows are grouped into boxes of cells about half a
range on a side, cut in the kernel's transformed coordinates, so an
anisotropy is respected; a tile has one neighbourhood, twice `n_near`
data nearest its centre, and one Cholesky factor for the mean, variance and
realizations of all its rows. A tile's half-diagonal is never more than 0.6 of
the distance to the `n_near`-th nearest datum, so on dense data it shrinks
to a cell and the grid goes row by row; a tile also holds at most one
block (`_BLOCK`) of distances, however sparse the data. **A grid's answer changes** against
earlier versions of `NearestGP` (`tiles=False` gives the old one): on the
Walker grid (78 000 cells, Matern32, `n_near=32`) the tile differs from the
row answer by 0.0175 latent sd RMS (0.099 at most) on a 90 by 70 window and
is the closer to the exact GP, 0.0038 against 0.0174 RMS. Seconds on the
whole grid, warm, median of three: `n_sim=0` 2.1 to 0.48, `n_sim=20` 2.9 to
0.87; the moments alone are ten times cheaper (0.0234 to 0.0022 s per 1000
rows). A synthetic 3-D grid of a million cells over 20 000 data takes 6.1 s
at `n_sim=0` and 14 s at `n_sim=20` (rows: 34 s and 46 s, extrapolated from
100 000 cells), peaking 190 to 310 MB above the model's own memory. A row's answer
depends on its tile alone, not on `prediction_batch_size`. Tile edges show
as a small step of the mean (measured in `docs/subset-conditioning.md`).
* **Block support in `NearestGP.predict`**, as `VGPNetwork` writes it: on a
container whose locations are blocks (`Blocks1D`, `Blocks2D`, `Blocks3D`,
`RotatedBlocks3D`, `BlockSet3D`) the prediction is read at each block's
`discretization` sub-points, which share one neighbourhood, and
`latent_mean`, `latent_variance`, `prediction`, `noise_variance` and each
realization are means over the sub-points. **`dispersion`** is the variance
among the sub-points of the back-transformed realization, averaged over the
realizations, so it is written with `n_sim` above zero and is missing
otherwise, as for points. There is no `predict` argument for it: `VGPNetwork`
has none either, the support is the container's. `GP` does not read blocks.
A container with a support set (`PointData.set_support`) raises a
`ValueError` in `NearestGP.predict`, as its sub-points are not read.
* **A search ellipsoid for `NearestGP`** (step E6): `neighbours.SearchEllipsoid`
(`geoml.data.neighbours`, catalogued under the workflow `nearest`), given as
the new last constructor argument `search=None`, so every call and saved
model that does not pass it is exactly as before. Its radii (`maxrange`,
`midrange`, `minrange`, in the data's own coordinates) and angles (`azimuth`,
`dip`, `rake`) are stated as `Anisotropy2D` and `Anisotropy3D` state
a kernel's (tested equal to them), with `max_per_octant` (quadrants in two
dimensions, halves in one) and `min_data`. A row's neighbourhood is the
data inside the ellipsoid centred on it, at most `max_per_octant` nearest in
each octant of the ellipsoid's axes, then at most `n_near` nearest, the
distances being the ellipsoid's. It applies to training (a datum with no
parent inside its ellipsoid has the marginal density as its term) and to every
`predict`; it is the model's, saved with it, and `predict` takes no other.
A tile takes the neighbourhood of its centre with the ellipsoid enlarged by
the tile's half-diagonal and twice the limits. A row with no data inside is
the prior (latent mean 0, variance the prior's plus the noise, realization the
unconditioned prior draw) and is flagged in the new column
`unconditioned` of a continuous variable (a float, not a bool: 1.0 flagged,
0.0 conditioned, missing where never written, so no export changes; it shows in the variable's
`tree()`), with one warning per
`predict` call that counts them. The neighbourhood is found by one function
for rows, tiles and training, exact however many data lie inside an ellipsoid, at a cost per row of
the data inside when an octant is short (a Python loop over rows once the
query reaches all the data).
With a `search`, `predict` goes row by row unless `tiles=True` is given
(`tiles` left out is on only for a model without one), because a tile's rows
share the data of the tile's enlarged ellipsoid.
`geoml.data.neighbours` is now reachable as an attribute of `geoml.data`.
* `NearestGP`'s and `GP`'s noise quadrature squares with `tf.square` rather
than `** 2` (the same numbers, a quarter less time at `n_sim=0` on a
tiled grid).
* **`GP` follows `NearestGP`'s conventions: its results change.** `GP`
keeps its class, its arguments, its parameters and its algebra (one
factorization of all the data); five faults found while building
`NearestGP` (`docs/roadmap.md`, "Findings on the exact GP model") are
fixed, and the first three move numbers a user has (a sixth, found in
review, is the trend bullet after them):
  * *The log likelihood's fit term* divided the data by the covariance's
  diagonal in one factor and not in the other, so it was wrong whenever
  that diagonal is not 1: under `kernels.Scale` (4.0 times the data's
  variance gave -2.9 nats, 0.25 gave +14.8) and with directional data (+0.11
  nats). The likelihood is now the Gaussian density to rounding, and the
  amplitude and range **training finds change** (it had been driven to
  the amplitude's lower bound). **A saved `GP` with `Scale` or directional
  data keeps its old parameters and must be refitted to profit**; a `GP`
  without either is untouched.
  * *The restricted likelihood of `use_trend`* carried the term
  `b' A^-1 b` (`A = T' C^-1 T`, `b = T' C^-1 y`) without its factor 1/2
  (14.5 nats off at amplitude 0.25 under `Scale`, 4 at 1), so training
  with `use_trend` maximized another function. It is now the restricted
  likelihood to rounding; **a saved `GP` with `use_trend` must be refitted
  to profit** too.
  * *`prediction`* is the expectation `E[g(z)]` of the warping's back-map
  over the latent normal law (mean and variance, noise included) by 64-node
  Gauss-Hermite quadrature, written also when `n_sim` is 0. It had been the
  mean of the warping applied to 50 fixed normals, which sat 0.154 latent
  sd above the true value at every row: **every `GP` prediction moves** by
  that much (about 0.08 data units on the `ZScore` of the roadmap's
  example), and the quantiles that had been read from draws 7% too narrow
  widen.
  * *Realizations* were one normal draw shared by every row, so all the rows
  of a realization were one monotone function of the same numbers (rank
  correlation 1 at any distance). They are now Matheron's rule, as
  `NearestGP`'s: one random-feature prior draw over the domain, corrected
  with `GP`'s exact weights (all the data; with `use_trend` the universal
  kriging weights, so a realization has the posterior's mean and
  covariance, trend uncertainty included; with directional data the prior's
  slopes at the directional locations are the features' derivatives) and
  one noise draw per datum, then the noise integrated out by 8 nodes as
  `VGPNetwork` stores it. They depend on the model's seed, the row and the
  data alone, not on the batches, and equal `NearestGP`'s with `n_near` of
  at least the number of data. **Every stored simulation, quantile and
  probability of a `GP` changes.** A covariance that is not a `Covariance`
  of an `Exponential`, `Matern32`, `Matern52`, `Gaussian` or
  `RationalQuadratic` kernel, alone or under `Scale` (`Spherical`, `Cubic`,
  `Sum`, `Product`, `Linear`), has no random features: `predict` with
  `n_sim` above zero raises a `ValueError`, and the moments and `prediction`
  still work.
  * *Cut-offs* set on the training variable no longer make `predict` fail
  with a `TypeError`: `GP` stores no proportions and does not use them.
  * `GP.predict_raw` (the traced function behind `predict`) lost its
  `n_sim` argument and gained `prior=None`, the prior draw; nothing in the
  package called it with `n_sim`. On the Walker Lake grid (78,000 cells)
  `predict` takes about 1.4 times as long at `n_sim=0` and 2.4 times at
  `n_sim=20`.
  * *A model built without `options` replays its seed*: `_GPModel`
  (`GP`, `NearestGP`, `VGPNetwork`, `StructuralField`, `GPEnsemble`,
  `Normalizer`) records the options it drew in the arguments a save
  writes, so the reopened model has the seed that ordered its data and drew
  its realizations. A model saved before opens as it did, with a seed drawn
  again, so a `GP` saved before the change gives realizations that differ
  from one open to the next unless `geoml.set_seed` is called before
  opening it (or it is refitted and saved again); its moments do not
  change. A `NearestGP` saved before already replays its seed.
* **`noise_variance`** is written by `GP.predict` and `NearestGP.predict`,
as `VGPNetwork`'s Gaussian likelihood defines it: how far a fresh
measurement falls from the reported value, in data units squared -- the
spread of `g(f + eps)` over the noise `eps`, averaged over the
realizations. With no realizations (`n_sim=0`) it is that spread averaged
over the latent field's normal law by quadrature (64 nodes on `f`, 8 on
`eps`). `uncertainty` is not written for a continuous variable.
* **The global site fit reaches the second layer, several variables and the
kinked likelihoods, step V4i** (still opt-in: `method="vecchia"`; a model that
does not use it, and the fit of every likelihood but the Laplace's and the
epsilon-insensitive's, is bit for bit what it was).
  - *Second layer.* The child's sites are fitted on one objective, `F =
  sum_i E ell_i(m_i, v_i + Delta_i) - KL`: `m` and `v` the marginals of the
  posterior under the nearest-neighbour prior built from the expected kernel
  over the parent's law, `Delta_i` the second-moment variance of datum `i`'s
  input beyond its Gaussian marginal (read from the datum's own neighbours'
  sites), so that with every datum a neighbour `F` is the dense bound that
  `VGPNetwork` maximizes (equal to 1e-8; the sweeps' fixed point was 0.07 to
  0.12 sd away). It is not a bound on the evidence once `Delta` is not zero.
  The sites are found by L-BFGS-B with the exact gradient (a column of the
  inverse a datum, so a cost quadratic in the data: tens of minutes at 300
  data, not for 10 000). `train_full(method="vecchia")` trains the child's
  kernel and slope on the profile of `F` with the parent held (`train_parent`
  trains it); `predict` reads a row off the global posterior as for one layer.
  `Gate 3` (5% of the network's sd in RMS, every variance ratio within 5%)
  holds at 64 neighbours (N = 100 and 300) and is missed at 32 (variance
  ratios to 0.936 and 1.066; RMS 0.017 to 0.027).
  - *Several variables.* `train_full(method="vecchia")` of a model of several
  variables: the variables that share a free parameter are one objective (the
  sum of their profiles), the others separate fits, each equal to the model
  of its variable alone to 1e-8. A variable with no sites is refused.
  - *Laplace and epsilon-insensitive.* The expected log-density of these two
  was the likelihood's quadrature, 2e-3 nats off a datum at a kink, while the
  sites' steps used the closed-form derivatives; the bound the monotone test
  reads was not the function the steps climb, and 2051 trial steps
  were rejected in 300 iterations at N = 256. The value is now the closed form
  (`sites.expected_log_lik(exact=True)`): the global fit converges in 18 to
  22 iterations at N = 1024 (200 without converging before), with the same
  accuracy. Nothing else changes: `second_moment_rows` gets the optional
  `return_gaussian`, `vecchia.expected_log_prior` optional trailing arguments.
  Not reliable yet: the second layer's kernel learning at N = 100 met its
  gate on 1 of 3 seeds (two ended at a range of 3.5 and 0.08; the objective
  itself prefers those), and Gate 3 is missed at 32 neighbours.
  `docs/subset-conditioning.md`, "The global site fit of a second layer
  (V4i)"; gates `docs/benchmarks/site_vecchia_deep_gates.py` and its log.
* **`SiteVGP.train_sites(method="vecchia")`, the global site fit, step V4h**
(opt-in; `method="local"`, the default, is the damped sweeps of before and
nothing of it changes). All of a one-layer model's sites are fitted on one
objective, the bound of the model whose prior is the nearest-neighbour
(Vecchia) prior of the data, each datum conditioned on its `n_near` nearest
earlier data, so the posterior has the sparse precision `Q + diag(lam)`.
Steps of conditional-variational inference are taken only where the bound
does not fall and the precision stays positive definite (an Anderson
extrapolation of memory five is tried first under the same test); a site's
precision may be negative. Every likelihood `SiteVGP` supports is served,
the categorical indicator's latents as independent problems; a second layer,
several variables and `batch_size` are refused. The marginal variances come
from a supernodal selected inverse of the sparse factor
(`latent/vecchia.py`, SciPy's `splu`, exact to 1e-11), the first such
algebra in the package. `predict` after a global fit reads each row off this
posterior: mean `b' m_G`, variance `d + b' S_GG b`, one sparse solve a row;
realizations are independent draws from those marginals, not joint ones.
`train_full(method="vecchia")` trains the kernel and the Bernoulli link on
the same bound (L-BFGS-B on the profile, the gradient by the envelope
theorem), for one variable, categorical included. `site_fit` holds the
fit's bound, history and status; the flag is saved with the model (appended
to the saved state, absent from every model saved before, which opens as it
was). The categorical gap to `VGPNetwork` that step V4b left open (gate (c))
closes with it. Known limit: the Laplace and epsilon-insensitive likelihoods
do not converge in the iteration budget (the bound stays monotone). Numbers:
`docs/subset-conditioning.md`, "The global site fit"; gates:
`docs/benchmarks/site_vecchia_gates.py` and its log.
* **`site_models.SiteVGP`, step V1 of the per-datum site model**: the
construction of `VGPNetwork` (data, a variable, a likelihood, a tree of
latent nodes) with no inducing points, every location conditioned on its
nearest data. The tree is `latent.sites.SiteInput(data, transform)` and
`latent.sites.SiteGP(parent, kernel=, fix_range=, isotropic=)` (new,
`geoml.latent.sites`; not nodes of `VGPNetwork`, which is untouched), the
likelihood a `likelihood.Gaussian`, and for it there are no sites: the model
is `NearestGP`, equal to it to the last bit in the log likelihood, its
gradient, the parameters after training and every field `predict` writes
(rows, tiles, blocks, search ellipsoid, realizations), and equal to `GP`
with every datum in the neighbourhood (fields to 3e-14). `train_full` is
`NearestGP.train`; `predict` is `NearestGP.predict` with `n_near_predict`
(128) where `NearestGP` has `n_near`; the model trains on `n_near=64`.
`NearestGP`'s defaults are unchanged. Any other likelihood, several
variables, a node of several latents, directional data, a support or
uncertain locations are refused, the likelihoods naming step V2.
`SiteVGP.neighbour_radius()` reports how many ranges a neighbourhood reaches.
Internally `NearestGP`'s training likelihood, `train` and `predict` moved,
unchanged, into the mixin `models._NearestConditioning` that both models use;
`NearestGP` and `GP` give the same results as before to the last bit. The
catalogue lists the model under the workflow `sites`; `CONTEXT.md` defines
the site.
* **`site_models.SiteVGP` with sites, step V2**: `Bernoulli` (probit, on a
binary variable), `Laplace`, `Huber`, `EpsilonInsensitive` and `StudentT` (on
a continuous one) are accepted, each datum with a site, a precision and a
natural mean saved with the model (`SiteVGP.sites()`; they are not
parameters, so the registration order of the parameters is as it was).
`train_sites` makes damped Jacobi sweeps of conditional-variational inference
over each datum's `n_near` nearest sites (a batched Cholesky, about 45
microseconds a datum at 64), full or in minibatches (`batch_size=256`); the
kinked likelihoods use closed-form derivatives in the variance (autodiff of
the quadrature is wrong at the kink), the Student-t may have negative
precisions where its neighbourhood stays factorizable (else they are held at
1e-8 and counted in `site_clips`). `train_full` fits the kernel's, the
transform's and the Bernoulli's `shift` and `slope` (the sill is the square
of `slope`) by cycles of 8 sweeps and an L-BFGS-B M-step on the
nearest-neighbour density of the sites' values, plus the local terms (rule S
of the design record); `train_svi` is not offered. `predict` conditions each
row on its `n_near_predict` nearest sites as Gaussian pseudo-observations and
writes the fields of the likelihood's own `predict`, with realizations by
Matheron's rule. Against a dense iteration at `n_near = N` the sites agree to
2e-9; probit at 64/128 on twelve problems of N = 1024 has RMS z up to 0.028
and variance ratios down to 0.90; from 0.5x and 2x the truth the fit is
within 3% of the dense optimum. A Gaussian `SiteVGP`, `NearestGP` and `GP`
are identical to the last bit to what they were. Any other likelihood,
several variables or latents still raise `NotImplementedError`, now naming
step V4. The model has no `open(path, data=...)` (the site root holds its
data). Three methods join the catalogue.

* **`site_models.SiteVGP` with a second layer, step V3**: two variables, a
Gaussian parent `SiteGP` on the coordinates and a `Bernoulli` child on
`latent.Concatenate(root, parent)`, built as `VGPNetwork`'s two layers are
(`variables={"P": Gaussian, "B": Bernoulli}`, `latent_network=[parent,
child]`). The child's covariance in each neighbourhood is the expected
kernel over the parent's *joint* law there, from a parent solved afresh on
its `2 n_near` nearest data (`latent.sites.parent_law`, `expected_gram`,
`gram_moments`; the Gaussian, `Exponential`, `Matern32`, `Matern52` and
`RationalQuadratic` kernels, the others raise naming them); the parent's
marginals alone give another model, 0.1 sd away. `SiteVGP.train_parent`
trains the parent first, which is then held while `train_sites` and
`train_full` fit the child's sites (saved with the model; the parent's are its
data and are found again on `open`) and its ranges and slope by rule S on the
expected Gram; `parent_sites()` returns the parent's. At `n_near = N` it is a
dense expected-kernel model to 1e-8; at N = 1024, fit 64 / predict 128, the
Gaussian-kernel child is 0.011 sd from it, so no master sites were added. It
omits the second moment of an uncertain input that `VGPNetwork` includes, so
it differs from `VGPNetwork` by up to 0.08 sd at a parent noise sd of 0.3
(`docs/subset-conditioning.md`, "A second layer"). Realizations through the
layers (`n_sim`), tiles, a search ellipsoid, a non-`Bernoulli` child and a
non-Gaussian parent raise `NotImplementedError`. A one-layer `SiteVGP`,
`NearestGP` and `GP` are identical to the last bit to what they were; the
test of two variables, which raised `NotImplementedError` naming step V4,
now gets a `ValueError` naming the second layer (three variables still
name step V4). Two methods join the catalogue.

* **`site_models.SiteVGP`, step V4a: the second moment in a second layer, and
several variables.** *Two-layer variances change.* The child of a second
layer now takes, in its variance, the second moment of its uncertain input as
`VGPNetwork` does by default (`deep_moments="hinge"`, computed by the
network's own `BasicGP._deep_moments` in the new
`latent.sites.second_moment_rows`; the option itself is not read), where it
had the closure `1 - l' M l`: the predictive variance of a two-layer
model, and the local terms of its objective, are different by about 10% to
40% row by row (at a parent noise sd of 0.3 the ratio to the network's
variance is still 1.1 on average, as before, but its under-coverage is
gone: the smallest ratio rises from 0.4-0.8 to 0.98-1.01), the mean is the same at the
same sites, and a two-layer model saved before opens, with the same sites,
and predicts the new variance. The 5% / 5% agreement with the network is
not reached at the sites' fixed point (RMS z 0.07 to 0.12), though the
formula is the network's at the bound's optimum
(`docs/subset-conditioning.md`, "A second layer"). *Several variables:*
`SiteVGP(data, {"A": lik, "B": lik}, latent_network=[gpA, gpB])`, with
a `SiteGP` for each variable on the one `SiteInput` as `VGPNetwork`'s
several leaves are written, models variables of independent latents, each
with its own rows (a row with no value of a variable has no site for it),
neighbourhoods and sites, a Gaussian variable site-free and the others of
the likelihoods of one component; `train_sites` and `train_full` train them
together (the sum of the objectives), `predict` writes each variable's
fields, `sites()` and `neighbour_radius()` return a dictionary and
`models` lists the one-variable models, equal to separate models to the last
bit in `train_sites`, `predict` and realizations (`train_full` is one
L-BFGS-B over all the variables, so its path differs from separate runs), variable `v` drawing from the seed `options.seed + v`. Two variables
whose leaves are a parent and its child are still a second layer. Three
variables with one leaf, which raised `NotImplementedError` naming step V4,
now raise `ValueError`. `NearestGP`, `GP` and a one-variable `SiteVGP` are
identical to the last bit to what they were.
* **`site_models.SiteVGP`, step V4b: categorical variables.** A
`CategoricalGaussianIndicator` on a categorical variable, with a leaf
`SiteGP(root, size=n, ...)` of a latent for each category (the construction
`VGPNetwork` writes with `BasicGP(size=n)`: independent latents, one kernel
and one set of ranges). A datum has a site for each latent (`sites()` gives
`[n_data, n]` arrays), mean-field across the latents; the targets are the
derivatives of the likelihood's own `log_lik` in each latent's marginal mean
and variance (new `latent.sites.indicator_targets`, by autodiff, equal to
central differences and to the closed form to 1e-6), precisions are held at
or above 1e-8, and `train_sites` runs the damped sweeps with Anderson
acceleration. The fixed point is the bound's maximum over non-negative site
precisions, not `VGPNetwork`'s optimum where a datum disagrees with its
neighbours (`docs/subset-conditioning.md`, "Categorical variables", for the
measured difference). `predict` writes the fields `VGPNetwork` writes; with
`n_sim` the latents' realizations are independent, latent `l` drawing from the
seed `options.seed + 1000 l`. `train_full` raises `NotImplementedError` for a
categorical variable (the rule-S M-step lands 13% off the range's optimum);
set the ranges and call `train_sites`. The other categorical likelihoods,
`CensoredSimplex` and a categorical child in a second layer raise
`NotImplementedError`. `SiteGP(size=n)` with `n` above one is now built (it
raised `NotImplementedError` naming step V4); a second layer of more than one
latent still raises it. Every other model is identical to the last bit.
* **The site fit measured (step V4c), no behaviour change.** What keeps
`SiteVGP` from `VGPNetwork` in a second layer's child (mean 0.07 to 0.12 sd,
variance ratio about 1.1) and in a categorical variable's probabilities
(0.014 to 0.033) was measured on small dense problems: the sweeps' fixed point
is not the bound's maximum in the child, and the non-negative precisions are
the whole gap in the categorical case. A guarded signed local solve and a
direct ascent of the bound were tried and diverge or ran away below
`n_near = N`, so no fit and no default changed; the measurements are in
`docs/subset-conditioning.md` ("The site fit"), `docs/benchmarks/site_fit_quality.py`
and its log, and two tests record the two diagnoses
(`test_site_categorical`, `test_site_deep`). The refusal of `train_full` for a
categorical variable stays, but its reason changed: the range optimum it was
measured against (0.60) is the non-negative bound's, the signed one is 0.672
and rule S's 0.676 and 0.687 are within 2.2% of it (interpolated from a 7-point grid, one seed). Every model is identical
to the last bit.
* **Nearest data against the experts on large data (step V4d), no behaviour
change.** `docs/benchmarks/nearest_vs_experts_large.py` (claims written before
the runs in `..._claims.txt`, one seed a problem) trains `NearestGP` and
`VGPNetwork` of blended experts end to end on Walker Lake (5 000 and 20 000
data, random and clustered), on synthetic 3-D drillholes (54 000 and 226 000
data) and, for a categorical variable, `SiteVGP` against the network. With 64
neighbours the nearest model has the smaller RMSE and CRPS on every continuous
problem (0.43 to 0.88 of the best experts' RMSE), matches the exact GP at 5 000
data (0.011 sd) and learns the drillholes' ranges to 3%, with no seam at its
tiles larger than 1.08 at 64 neighbours (1.17 at 32); the experts' effective
ranges come out three to seven times too long and their drillhole intervals
are overconfident. It trains 2 to 3 times more slowly than the experts, and peaks no lower in
memory, at 20 000 data; the experts were not trained to convergence (the
step below found `expA` near its bound's optimum, and the RMSE ratios
probably overstated by 2% to 7%).
Results in `docs/subset-conditioning.md` ("Large data against the
experts"); the figures are in `docs/benchmarks/figures`.
* **A fairness check of that comparison (step V4d2), no behaviour change.**
`docs/benchmarks/nearest_vs_experts_fairness.py` (claims written before the
full runs) asks whether the experts of the step above were under-trained or
badly set up, on Walker Lake at 5 000 data, one run an arm. `expA` was
not under-trained: trained three to four times longer, from V4d's start and
from the exact GP's values, with an optimizer restarted each round the kernel
ends at range 491 to 495 and noise 0.28, 4 nats of bound from where V4d left
it (the package's own optimizer was still moving at the cap, range 537 and
824, and `expB` was never run to convergence), and at that budget the bound prefers it to
the exact GP's kernel by 8 300 nats. At the exact kernel the experts are 0.21
to 0.55 standard deviations from the exact GP on a common
prediction rule (0.41 to 0.61 on their own `prediction`), set by the inducing lattice (one
expert on the same lattice is as far) and a single expert with a point at each
datum equals it; and the experts' RMSE in the step above was probably overstated by
2% to 7%, apparently because their `prediction` was the mean of two draws (CRPS and
coverage are not affected). The verdict of the step above is restated in
`docs/subset-conditioning.md` ("Were the experts fair?").
* **`site_models.CoregionalGP` and `latent.sites.SiteMixing`, step V4e:
correlated variables.** Several continuous variables that share latents by a
learned weight matrix (the linear model of coregionalization, Gaussian
likelihoods only, each variable with its warping and noise): each row is
cokriged on its `n_near` nearest rows that carry any variable, trained on the
joint nearest-neighbour likelihood, with missing values per variable and
realizations that keep the cross-correlation. Equal to the dense model with
every row in the neighbourhood (1e-11 in the log likelihood) and to
independent `SiteVGP` variables at identity weights; other likelihoods raise
`NotImplementedError`. `SiteVGP`, `NearestGP`, `GP` and saved models are
identical to the last bit (the shared `predict` code was factored, no result
changed; save and open as before). Design record
`docs/subset-conditioning.md`, "Correlated variables".
* **`NearestGP` reads directional data and data with a support, step V4f.**
`NearestGP(directional_data=)` (the last constructor argument) takes a
`DirectionalData` as `GP` does: each datum the slope of the field along its
direction, with the kernel's own derivatives for its covariances (the
values and slopes are one list, a neighbourhood the `n_near` nearest of both
kinds, a slope has no noise), in the Vecchia likelihood, in prediction and in
realizations (the prior draw's slope from the derivative of its cosine-sine
features, as `GP`'s). The values are read in the field's units as `GP` reads
them, so the warping must be `Identity` or left out; `Exponential` and
`Spherical`, whose field has no derivative, are refused. A `PointData` that
carries a support (`set_support`) is now read as one: each datum the average
of the field over its support points, each a ball of its own variance, with
the covariances of the network's expected kernel (`BasicGP`'s own reading;
the Matern kernels through its fitted mixture), the noise the one of every
datum, and realizations that average the prior draw over the same points.
**A model on data that carry a support changes**: it used to read them as
points without a word. Directional data and a support together, a support
under `Spherical` or `Cubic`, and a `predict` onto a support set are refused
with a `ValueError`; `SiteVGP` still refuses directional data and a support.
With every datum in the neighbourhood the model equals `GP` (directional
data: log likelihood 9e-11, fields 3e-14, realizations draw for draw) and a
dense NumPy posterior (support: 4e-11, 3e-13); every earlier array of
`NearestGP`, `GP`, `SiteVGP` and `CoregionalGP` without these kinds is
bit-identical. New internal `latent.nearest.Slopes`, `Supports` and
`lattice_features_support`; gates in
`docs/benchmarks/nearest_data_kinds_gates.py`. Censored data and uncertain
inputs are not built (what each needs is in `docs/subset-conditioning.md`,
"Data kinds (V4f)"). A support's likelihood costs memory as the square of
its points per datum: give `batch_size` to `train`.
* **`site_models.SiteVGP` reads censored data, step V4g.** A continuous
variable with a `Gaussian` likelihood whose data carry censoring codes
(`set_censoring`: a limit held as the measurement, the value below it, -1, or
above it, +1) keeps those data, where it used to leave them out with a
warning (the other likelihoods still do). The exact data stay Gaussian data
(precision one over the noise, natural mean the value on the latent scale
over it, at the parameters now) and have no site to fit; each censored datum
has a site, fitted by the damped sweeps of `train_sites` from the expected
log likelihood `E log Phi((c - f) / s)` of its side of the limit, by the
likelihood's own 64-node Gauss-Hermite quadrature, and a neighbourhood of
exact and censored data is solved as one of sites. `train_full` fits the
noise and warping beside the kernel by rule S; `sites()` returns the sites of
every datum with a value; `predict` needs `n_sim` of at least 1, as for the
other continuous likelihoods with sites. A model with censored data refuses
`train` and `log_likelihood` (they read every datum as a value), and a second
layer's parent that has censored data is refused (`NotImplementedError`; it
used to leave them out with a warning). A saved Gaussian `SiteVGP` whose data
hold censored rows left them out when it was built; opened now it reads them,
so its predictions change. A model without censored data, and
every other likelihood, is bit-identical to the commit before (79 arrays).
With `n_near` of the data's number the sites equal a dense NumPy mean-field
reference to 3e-12 and the predictions to 5e-13, and `VGPNetwork` with
inducing points at the data agrees to 4e-4 in its own standard deviations.
Only a limit on one side is read: an interval is not a code the container
holds. `latent.sites.site_targets` and `expected_log_lik` take an optional
`censoring`. Gates in `docs/benchmarks/site_censored_gates.py`, tests in
`geoml/test/test_site_censored.py`, record in `docs/subset-conditioning.md`,
"Censored data (V4g)".

## version 0.12.0
Detection limits in `CensoredSimplex`, stochastic EM behind links that drop
directions, and the censored likelihood in a quarter of the GPU memory
(design record `docs/censoring-and-em.md`, *December 2026*).
* **`CensoredSimplex` scores detection limits.** A part held below (-1) or
above (+1) a limit was read as not assayed on the exact route, and completed
as an exact value at the limit by `train_sem`, whose completion never
received the codes. On the exact route a censored part is now a hidden part
bounded to its side of the limit: below keeps its zero face, above has
none, and the two make up the part not assayed, to rounding. Under
`train_sem` it shares the remainder with the parts not assayed, its share
held to its side. A censored part counts toward `max_hidden`. Models
trained on censored compositions will train to other numbers.
* **The rest beside a censored part is missing.** The rest the door makes
-- what the parts leave of the whole -- was computed from a limit as though
it were a value. A composition records whether its last part is such a rest
(`rest`, kept by Zarr, subsetting and `aggregate`); a store written before
this is read by the part's name.
* **Stochastic EM completes rows behind a link that drops directions**:
`ScaledSimplex → PCA(9, 8) → ZScore`, which was refused. `PCA` and
`RobustPCA` with fewer components declare `dropped_directions()` and
`residual_variance()` and keep their dropped axes in saves. After a
simplex warping, a dropped direction behind affine links with every part
on one side is pinned exactly; any other takes the probabilistic PCA
residual, which does not train. A narrowing link that does not declare what
it drops is refused. `completion_coordinates()` on a likelihood says where
stochastic EM draws its rows. On one deposit's assays the `PCA(9, 8)`
chain by `train_sem` scores as the exact route at a seventieth of its time
(21 s a fit against 26 minutes).
* **The censored likelihood reads each spline value in its own column.** It
padded the bent chain of links to the busiest part's height in a matrix as
wide as the composition; on one deposit's minibatch fit that was 7.4 GB at
the heaviest batch, enough to abort the run on a 16 GB card. Now 2.8 GB, a
quarter of the memory per row hiding three parts, 14% faster.
`Spline.forward_columns` and `backward_columns` take values of any shape
with their columns.
* **`_device_bytes` rounds down to a whole GiB.** It rounded to the nearest
power of two and read a card's 14.35 GB as 17.2. The models reference says
how to cap a GPU, which geoML leaves to its caller.
* **A one-column PCA of several columns is not elementwise.** A prediction
under `PCA(2, n_components=1)` filed its latent column by component and
failed.
* **`train_sem`'s refusal names each variable** and why it has nothing to
complete.
* **Limits the assayed parts rule out are read as not assayed, with a
warning.** The unseen parts of a closed row share what the assayed ones
leave, and limits can make that impossible: a lone censored part is the
number held itself, and parts below limits that add up to no more than
what is left cannot hold it. The exact route read a lone part below its
limit as assayed and scored one above at the likelihood's floor. Such
rows' censored parts are now read as not assayed -- a lone one is then
exactly the number held -- and the model says how many rows to curate.
* Gates (`docs/benchmarks/censored_e7.py`, `censored_e8.py`): on Walker,
stochastic EM beats dropping and substitution under a mixing chain and a
low-rank one (CRPS on the censored V 129 and 119 against 230-426 at the
30th percentile); on one deposit held out by hole, no treatment of the
limits wins, and every one overpredicts the share below the limit through
exact zeros in the measurement samples (roadmap).

## version 0.11.1
A logged class read as mass fractions, and a category map holding them to
their contact graph (GeoScape's requirement 66; `docs/category-maps.md`).
* **`as_point_data(classes={name: column})`** converts a categorical
column into a `MassFractionVariable`, one part per class. At its logged
intervals a row holds its class whole and every contact is a row of its
own holding half of each of its two classes: a point, or
`contact_length` long (with `piece`), cut from both neighbours and never
more than half of either. A change to or from an unlogged stretch or a
gap makes none. Not with `contacts=True`.
* **Composites keep each class's share.** Compositing a categorical column
still gives the class with the greatest length, and now also each class's
share of the composite's logged length, in companion columns that ride
the rows and stay out of `value_columns`; renaming, `group_categories`,
`fill_unlogged` and compositing again carry them. `classes=` reads them,
and makes no contact rows from a composited table.
* **`ContactGraph.from_points` reads a mass fraction**: every two classes
above zero in a row meet, neighbours meet through their largest class,
and a row with no single largest -- a contact -- separates its neighbours
without making a contact of its own.
* **`CategoryMapIndicator` reads a mass fraction and a support**
(experimental, as the class is): a row scores `sum_k y_k log p_k`, which
one-hot fractions at points make the rock type's bound to the bit, and on
a support `p_k` is the probability averaged over its points. Predictions
land in the mass fraction's columns -- the expected share, each
realization the share of the points in each category -- so `aggregate`,
`as_blocks3d` and `set_dominance` read them. The map's guarantee is about
points: a long support may hold categories that never touch.
* **`piece="auto"` reads the median interval.** It cut every interval at
an eighth of the *shortest* one, so a single short interval (an assay a
few centimetres long) put every other at the cap of 32 points; it is an
eighth of the median now, still at most 32, and an interval no longer
than a piece is one point at its centre. A model trained on supports cut
the old way reads them the same: only new conversions change.

## version 0.11.0
Samples and blocks of any size as one row each, a nugget apart from the
measurement error, and training on censored and partly missing
measurements (design records `docs/support.md` and
`docs/censoring-and-em.md`). One breaking change: a network that cannot
read a support refuses a block model (below).
* **Censored measurements are data.** Every continuous variable and every
component has a `censoring` column: -1 where the value lies below the
number held in `measurements` (a laboratory's `<0.01`), +1 where it lies
above it (`>10`), 0 or missing where the number is the measurement. Set
by `censoring=` on `add_continuous_variable` and its vector,
compositional and mass-fraction twins, or `set_censoring`; read by
`get_censoring`. It rides subsetting, carrying, Zarr, the frames and the
exports off the declarations, `clear_predictions` keeps it, and a store
written before it opens with nothing censored.
* **Drillhole tables read limits.** A column of text such as `<0.01` and
`> 10` becomes numbers with their codes; `detection_limits={column:
limit}` (or `set_detection_limit`, on a table or a whole database)
censors every value under the limit, which is how exports write a value
reported below it (zero, half the limit, the limit negated). The codes
follow renaming, subsetting and filling, print beside the column's role,
and land on whatever variable the conversion builds. A composite takes a
censored interval at its limit and is censored on that side; one holding
limits on both sides bounds nothing and is left missing. `aggregate`
follows the same rule onto a grid, and refuses a composition with
censored parts.
* **A vector variable hands its partial rows over.** It used to mark a row
missing throughout when any component was missing; it now keeps the
components it holds, and the model leaves out the rows a likelihood
cannot score, with the warning a mass fraction's partial rows already
gave. Training is unchanged -- the rows left out are the ones left out
before -- while the PITs and cross-validation scores now include the
measured components of a partial row.
* **Training on censored and partial rows, where the warping keeps the
columns apart.** A continuous likelihood whose warping is elementwise
(`BoxCox`, `ZScore`, `YeoJohnson`, ... and chains of them) scores a row
column by column: a partial row holds what it holds, and a censored entry
scores the probability of its side of the warped limit under the same
latent expectation as a value (the Tobit term), with no log-derivative.
Every trainer carries the codes (`train_full`, `train_svi`,
`train_by_expert`, `cross_validate`); a variable with nothing censored and
no partial row trains as it did, bit for bit. A likelihood that mixes its
columns, or any other kind, leaves the censored entries out of those
trainers with a warning; `train_sem` (below) completes them. The parametric links' starts read the limits: `BoxCox`,
`YeoJohnson`, `Arcsinh` and `SinhArcsinh` profile a Gaussian fit in which
each censored entry scores its side of the transformed limit, and
`ZScore` takes that fit's mean and spread; every other link starts from
the rows with nothing censored, and past a link that mixes the columns no
limit goes on. Started from its values alone, Walker's V censored at its
median put the Box-Cox exponent on its bound at zero and training never
left it (CRPS on the exhaustive grid 139 against 128 for substituting half
the limit); read with its limits, the exponent starts at 0.97 (0.55 on the
uncensored values) and the CRPS is 101.5, against 96 on the uncensored
values. `EpsilonInsensitive` and `Huber` noise gained log-space CDFs,
and a scalar `Mixture` its probabilities.
* **A censored entry is scored as a limit, not a value.** The PITs,
`cross_validate`'s and `score_measurements`' scores, `conformalize`,
`accuracy` and `spread_check` leave it out; a prediction into a container
holding one writes `plimit_<variable>[_<component>]` instead, the share of
the measurement samples on the side of the limit the report names, and no
`warped_*` value for its row. `histogram` draws censored entries apart, as
a hatched bar in the bin of their limit, and leaves them out of the
statistics. `predict_measurements` still draws plain numbers below a
limit: how a laboratory would report one is its rule, not the model's.
* **Measured: the exact route earns its place** (E1). On Walker's V,
declustered, five seeds, the limit at the samples' 30th and 50th
percentiles, the Tobit term scores CRPS 94.4 and 114.3 on the exhaustive
grid against 103.0 and 126.5 for half-the-limit substitution and 194.8
and 309.6 for dropping the censored samples, seed spreads near 1, at the
same cost.
* **`VGPNetwork.train_sem`: stochastic EM, for what the exact route cannot
score.** Each cycle completes the censored entries and the components not
assayed of every likelihood whose warping mixes the columns -- drawing
them from the model at the point of its chain before the first mixing
link -- then trains `iterations` steps of `train_full`, `train_svi` or
`train_by_expert` on the completed rows. The data's own measurements come
back however a call ends (a cancel through `geoml.progress` included),
calls continue each other (`train_sem(10)` twice is `train_sem(20)`),
`sem_cycles` marks where each cycle's bounds begin in `training_log`, and
`average=` leaves the parameters at their mean over the last cycles.
`force=True` completes the likelihoods the exact route scores too, which is
how the two were compared. The warnings that name rows or censored entries
a likelihood leaves out now say that `train_sem` completes them.
Its defaults (10 cycles of 100 iterations, the last five averaged, one
completion a row, the optimizer carried from cycle to cycle) are E2's: on
E1's data at the 30th percentile it scores 121.0 against the exact route's
114.9, both in about 75 s; resetting the optimizer each cycle inflated the
noise two to four times, and averaging 3, 10 or 30 completions a row
bought nothing.
On Walker's (V, U) with U unmeasured at 195 samples (E3, E4), a chain
that mixes the columns trained by `train_sem` halves the CRPS on U against
dropping the partial rows, substituting half the limit, or the exact route
on an elementwise chain (151 against 298-301), the mixing link being what
carries V's information to U; on the censored V the exact route stays
ahead (102 against 129). `train_full` and `train_by_expert` agree as its
M-step (E6).
* **`CensoredSimplex` takes links that mix the parts** (`RobustPCA`,
`Rotation`, a flow), and with them trains only by `train_sem`: each cycle
draws every row's latent row behind its composition -- the shift, the
zeros below their threshold, the parts not assayed sharing what the
observed ones leave -- by Metropolis-within-Gibbs, and trains the links
and the noise on those rows, the simplex warping held. `max_hidden` does
not apply there: a row missing any number of parts is kept. The
completions match brute-force rejection sampling for every pattern of
zeros and missing parts, through a mixing chain too.
Measured (E5, three seeds): on the elementwise chain stochastic EM
reproduces the exact route's share of rows with a zero (0.29 against 0.27,
held out 0.28) at a fifteenth of its time and within a seed spread of its
CRPS, keeping the rows past `max_hidden`; a mixing link helps under
correlated noise (CRPS 0.0233 to 0.0210) without reaching the exact route
there (0.0174). `Gaussian` on the zero-free rows predicts half the zeros.
* **Samples of any size, one row each** (design record `docs/support.md`).
A `PointData` holds a support per row (`set_support(offsets, weights,
extents)`; Zarr and subsets carry it), `DrillholeData.as_point_data(piece=)`
cuts intervals into pieces along the hole, and a block model's support is
its sub-blocks. The network reads the support beside the coordinates
(`latent.inputs._Inputs`); a GP node averages its kernel over the support's
points against its inducing points, answers point by point with the points
drawn from their posterior given the inducing points, and every operation
above it acts point by point. Training (`train_full`, `train_svi`) scores
each row as the average of its points in data units, so censored grades
and compositions train on intervals exactly as at a point; so does
`train_by_expert`, each row riding with its support in the batch its
centre drew. A GP node reading another GP node's output on a support
reads its points as correlated inputs, the covariance among a row's points
carried through every linear operation between them, and a walk walks each
row's centre and carries its points through the walk's Jacobian (first
order in the support's size: 3 mm median at 1 m intervals on chapter 17's
section, 4 cm at 4 m) -- both under the joint propagation, the default. Blocks are predicted as one row each through
their support wherever every GP node can read one, by expert too
(`predict_by_expert`, `refine(by_expert=True)`), a location going to the
experts its centre needs; nothing fans a block out into its sub-blocks
any more (below). Block predictions move slightly: the
value is an average over draws inside the block rather than over fixed
sub-blocks (within 2% on the tests that pinned the fan-out). Points
holding a support are predicted over it, a support of unequal weights
averaged by its weights; a measurement over a support
(`predict_measurements`, `measurement_batches`, the `pit_*` and `warped_*`
columns, `cross_validate`'s scores) is of the support's average, with the
nugget the average keeps.
* **Breaking: a network that cannot read a support refuses a block
model.** Until now such a network predicted a block by fanning it out into
its sub-blocks as points. Those networks are a GP node reading another GP
node or a walk under the marginal rule (`GPOptions(propagation=
"marginal")`, which every model saved before 0.9.0 takes),
`UncertainInputGP` (deprecated since 0.9.0) and
`GradientConstrainedInput`; `predict`, `refine` and `predict_by_expert`
now raise a `ValueError` naming the node before anything is written into
the container. A saved deep model or walk reads blocks once switched to
the joint rule -- `model.options.propagation = "joint"` and
`model.options.expert_propagation = "independent"` -- but its parameters
were fitted under the marginal rule, and the prediction is a different
model's until it is trained a little under the new one. Points, and
networks of GP nodes on their inputs, are untouched.
* **The nugget and the measurement error come apart** (opt-in). Until now
a likelihood's `noise` held both. A continuous likelihood built with
`nugget=` and `nugget_range=` carries the nugget as a latent variance of
its own: a field of that range, averaged over each sample's support and
integrated inside the noise law (in closed form for `Gaussian`, by
quadrature otherwise), trained only where the data hold supports of more
than one size and held with a warning where they do not. In a prediction
it is ground: it goes into the value and a block's `dispersion`, and
`noise_variance` is the measurement error alone. `CensoredSimplex` takes
one too, its variance on a row added to the noise's part by part, which
its integrals read exactly as a noise per row. Beside a nugget the measurement error starts at a tenth of
its usual variance: at points the two are one sum, and from an error as
wide as the nugget training crept along the ridge between them and stopped
at half the nugget. Measured on the support gate (synthetic, points,
segments and blocks mixed, 2000 iterations): block rmse 15% and CRPS 19%
better than training at the centroids, 90% coverage 0.85 against 0.71, the
nugget 0.83 of the planted one, a block's dispersion 0.69 of the ground's
(the median block's at it).
* **A rock type read as a mass fraction refines on dominance.**
`MassFractionVariable.set_dominance(share=0.5)` declares that a block is
worth cutting where the part dominating it -- its share above `share`
and every other part's -- changes across its sub-blocks, as far as the
realizations agree on where that edge runs: the coherence `divided`
carries for a cut-off, written to a `dominance_divided` column, the
likelihood computing it while the sub-blocks are in hand. Contacts are
cut and ground no part dominates is left whole. A first version marked
every block no part dominated, which on a real model sent two thirds of
the volume to the finest level. The rule travels with the variable to
every container predicted from it and through Zarr, `needs_splitting`
and `refine` read it beside the cut-offs, and it is listed in the
catalogue under `predict.dominance`.
* **A `ZScore` column with no spread scales by one.** A category read as a
mass fraction is the whole or nothing in every row, so after the simplex
warping each part is one constant and the `ZScore` divided by zero (a
bound of -5e31 on a real model). No spread is read against the column's
size, a constant put through earlier warpings coming back scattered at
rounding.
* **Fix: a prediction drawn in several chunks lost XLA.** A chunk of
realizations was sliced from a traced start, a size XLA only bounds, and
the prediction fell back to the plain graph whenever the memory budget
split the realizations; the chunks are now gathered at a fixed size.
* **The catalogue lists `train_sem`** under `fit.train`, and each
likelihood says what it does with it (`train_sem`: `never`, `when_mixing`,
or `only_when_mixing` for `CensoredSimplex`).
* **Fix: a Box-Cox or Yeo-Johnson exponent at zero had no gradient.** The
branch `BoxCox._power` takes within 1e-8 of zero did not depend on the
exponent, so an exponent whose start was clipped onto its lower bound --
the profile likelihood of log-normal-looking data puts it there -- could
not move off it through the bound's value or its log-derivative. The
branch now carries the first-order term, with the same value at zero.
Models trained from such a start train differently.
* **Fix: `Huber`'s density integrated to its scale.** The log-density was
written for the standardized value and left out the scale's Jacobian
(`-log(std)`), which its CDF, quantile and variance all carry; the bound
rewarded a wider `std` than the data asked for. Models with `Huber` noise
train differently.
* **Fix: Python floats reached parameters through float32.** `tf.cast`
converts a Python float to float32 before casting, so
`PositiveParameter.set_value(1.7)` stored `log(1.7000000476837158)` (up to
6e-8 relative), and likewise `set_limits`, `CompositionalParameter`,
`UnitColumnSumParameter` and a variable's cut-offs (kept as Python
floats) in the block reductions. They go through `math.tf.as_float` now,
which converts straight to double; constructors, which wrapped the value
in an array first, were exact already.

## version 0.10.20
* **Contact graphs and category maps** (experimental; design record
`docs/category-maps.md`). `data.ContactGraph` says which categories touch:
by hand, from drillholes (`DrillholeData.contact_graph`), or from points
(`ContactGraph.from_points`, along each hole where a hole id is given, by
depth or by distance, and between nearest neighbours within a required
distance otherwise), with the counts kept for review, `min_count` to drop
rare pairs, `compare` to set two graphs side by side and `plot()` on both
backends. `category_map()` builds the rule that reads categories off latent
fields so that only the graph's contacts can occur: threshold branches (one
latent, intervals) where the graph is a line of groups, simplex branches
(several latents, a sparsemax repaired onto the graph's cliques) where it is
not, nested, repeating a category where the graph needs it and saying so.
`likelihood.CategoryMapIndicator` reads the map: exact interval
probabilities on a threshold branch, a learned-sharpness relaxation over
fixed Sobol points on a simplex one, each simplex branch's shares of latent
space anchored to the declustered proportions by a Dirichlet prior on its
offsets, and realizations by the hard rule, a field per category positive
where it wins, so `MeshSet(rule="largest")` contours them.
`Explorer.category_map()` and `Interactive.category_map()` draw a fitted
map, one panel per branch. On five synthetic sections the built map
realized no forbidden contact (one field per category: 0.97% of contacts)
at an accuracy within 0.003 and a log score of -0.130 against -0.199.
* **The catalogue's conditions take `branch_kind`**: a parameter that
exists once per simplex branch of the category map.

## version 0.10.19
* **Faster predictions where the noise is integrated through a mixing
warping.** The fold over the noise nodes in `integrated_backward` is now
compiled with XLA inside a traced prediction, on a GPU too
(`_realization_xla`). The network's own quadrature stays uncompiled on a
GPU, as before. On a GeoScape model with a walk and `PowerSimplex -> PCA ->
Spline`, 12 800 back-maps a location (25 realizations
times 512 noise and jitter nodes) took 86% of a prediction on a 4060 Ti.
A prediction now takes 9.6 ms a location there instead of 42 on the GPU, and
14.5 instead of 25 on the CPU, the first call compiling for about a
minute longer. The answers are the old ones to 1e-10.
* **TensorFloat-32 is off while a model trains or predicts**, and the
caller's choice is restored after. At the float32 quadrature a GPU takes by
default, XLA's autotuner picks a TF32 matrix product or not by timing it,
so a prediction moved by 2.5e-3 from one process to the next, and was as
far from the float64 answer. With TF32 off, a GeoScape walk network's
predictions agree to 2e-7 between processes and to 3e-6 with the float64
answer, at the same speed in prediction and in training.
* **`PowerSimplex`'s way back stops its Newton steps once no row moves**,
rather than always taking all 30: the threshold is the same to the bit,
and at a power of 0.22 it settles in 12.
* **`train_svi` logs one bound an epoch** (GeoScape's item 65): the mean
over the epoch's batches, the value the stopping rule reads, as
`train_by_expert` already did. It logged every batch's, which moves with the
batch drawn. A progress event carries the last finished epoch's bound as
`epoch_bound` under both, the epoch's last batch its own, beside the batch's
`bound`. A log written by an older `train_svi` keeps its batch entries.
* **`PCA` and `RobustPCA` refuse more components than the data have**
(GeoScape's item 64): kept after `CenteredLogRatio`, every direction of a
log-ratio included the one holding no variance, whose scale is the square
root of a zero whose sign rounding decides. On a GeoScape tutorial's 709
assays that was NaN on 22 seeds of 40, met three warpings later as
scikit-learn's "Input X contains NaN". The refusal names `n_components` and
the rank found. A saved model opens whatever its data, its axes going back
after the rebuild.
* **The manual's Jura chapter (16) models on one expert at the data's
259 locations**, in place of 700 inducing points in four experts. Under
the coverage expert weights that are the default since 0.10.6, the
four-expert map drew a confident rock type in corners no sample reaches
and a seam between the experts, while one expert returns every probability
to its prior share there, scores the metals better calibrated (goodness
0.60-0.65 against 0.48-0.59) and the rocks as well, in half the time.
Investigating the weights past the data is on the roadmap. Chapters 3, 13
and 15 have their numbers brought up to date.

## version 0.10.18
* **Fixed: `import geoml` failed on a fresh Python 3.12 install** once
TensorFlow 2.22 came out. tensorflow-probability imports
`distutils.version` when it first loads, which Python 3.12 provides only
through setuptools, and TensorFlow stopped bringing setuptools along in
2.22. setuptools is now a dependency of geoML; the documentation build,
which installs the newest versions, was the first to fail.

## version 0.10.17
* **Fixed: a block model could not be predicted with
`HierarchicalGaussianIndicator` or `OrderedGaussianIndicator`.** Both
handed back their realizations one row per sub-block rather than averaged
over each block, so writing them failed with a shape mismatch (`(64, 25)`
into `(8, 25)` for eight blocks of eight sub-blocks). Present since the
likelihoods were written; `CategoricalGaussianIndicator` always averaged.
A test now holds every categorical likelihood's block realizations to the
mean of its sub-blocks'.
* **A `MultiStructureGP` is warned of under the full variance**, as the
spherical and cubic kernels are: it combines its kernels and draws no
random-feature residual, so its realizations carry only the variance its
inducing points explain and narrow away from them, which the warning did
not say.
* **`AdditiveGP` is deprecated** and warns on construction
(`FutureWarning`). Under the full variance its realizations draw the
residual its inducing points leave out from the random features of
`BasicGP`'s kernel over all the dimensions together: the variance the
moments report, but not the averaged kernel's correlation. A
`LinearCombination` of `BasicGP` nodes, each on a `SelectInput` of one
dimension, is the additive model at the level of the latent variables.

## version 0.10.16
* **`linear_tails` is on by default for `BoxCox`, `Log` and `Spline`.**
A new model's way back grows linearly past the data unless told
`linear_tails=False`; the data see the same map as before, so training is
unchanged. A save keeps what it was built with: one made before this
version names no `linear_tails` and opens with the tails off, and a save
made now writes the argument down even when it was left to the default.
The mechanism is general -- a class lists in `_CHANGED_DEFAULTS` each
argument whose default moved and the default old saves were built with,
and `persistence` fills it in on opening and records it on saving.

## version 0.10.15
* **`CensoredSimplex` under links that are not affine: a scan start and
shared nodes.** The centre of the shift's integral used to be linearized
from one guess. It is now the best of a 256-point scan of the shift,
followed by three Gauss-Newton steps (`censored._scan`). A row's
realizations no longer have one set of shift nodes each: they share one
set, placed over the union of their windows (`_pooled`), 32 nodes instead
of 24. The free parts' nodes are placed in link values, so the links read
no latent value and each realization enters only through its Gaussian
density. Against exact references on 12 cells (1-3 hidden parts, latent
spread 0.1-3), a traced training step (8 rows, 20 realizations, CPU)
took the same time with one hidden part (0.055 s), 3.3 times less with
two (0.069 s against 0.232) and 8 times less with three (0.39 s against
3.2).
Where a realization scores above 0 nats, the worst error went from 0.45 to
0.35. Far from the data it went from 250 to 83 (below -1000 nats). Between
-100 and 0 nats it grew from 0.46 to 8.1, all at the widest spread (3);
64 shift nodes bring that to 0.84.

## version 0.10.14
* **`CensoredSimplex` reads a bent link chain once per value, not once per
part.** Where the links after the simplex warping are not affine (a
`Spline`, say), each value went through the whole chain in every column
and only its own was kept, so a row of 11 parts cost 11 times what it
needed. On the GPU a GeoScape network on 11 parts (`PowerSimplex -> ZScore
-> Spline`, `max_hidden=3`) ran out of memory in `train_by_expert` on a
`[11, 3686400]` tensor of the face with three hidden parts. The values now
go into their own column of a matrix as tall as the most values one part
holds (`Links._whole_rows`), with the same numbers to the bit and the same
gradients to 1e-12: on 20 rows with three hidden parts the gradient's peak
fell from 12.1 to 2.7 GB, the bound unchanged.
* **A training step that runs out of the device's memory raises a
`MemoryError` saying what to make smaller**: `train_svi` the
`training_batch_size`, `train_by_expert` its `visits` (or `batch_size`
under `sampling="replacement"`), `train_full` to train in batches, and a
`CensoredSimplex`'s `max_hidden` wherever one is trained; TensorFlow's own
error, which names an operation deep in the graph, rides as its cause.

## version 0.10.13
* **`linear_tails=True` on `BoxCox`, `Log` and `Spline`: the way back
grows linearly past the data.** A realization of a Corta Atalaya block
model (GeoScape, Run 4) came back at 4e7 % Cu against a data maximum of
3.7 %, Sb at 6e9 ppm, and the blocks' predictions with them. The assays'
chain was `BoxCox → PCA(7) → Spline` with no `ZScore` after it, six
exponents trained to zero -- the logarithm -- and three steps multiplied
on the way back: the spline's outermost segment, kept from collapsing
where no datum is, ran at a slope of 2.4-3.2; the first principal axis
scaled by 4.2; and the exponential. Latent draws near -9.6 at blocks whose
latent mean sat past the data's own did the rest. With the option a link
records the data's limits at `initialize` (the largest value for the two
log-like links, whose way back below the data already falls to zero; both
ends for the spline) and continues along its tangent beyond them, so value
and derivative stay continuous, the data see the same map to the bit and
training is unchanged, and the limits ride a save (`_SAVED_STATE`). On the
trained Run 4 warping, the worst blocks' draws come back at 56 % Cu
through `BoxCox` alone and 21 % with the spline too (S 273 %, Sb 3300 ppm,
Hg 625 ppm), from 5.7e6 % (`test_linear_tails.py`). It is off by default,
saves replaying the arguments they record. **A model warns before its
first training call** (`VGPNetwork._check_tails`, once) where a latent
draw of plus or minus six, brought back through the chain, lands more than
100 spans of the data past it -- the trained Run 4 chain landed 165, at its
start 2300, a log link on lognormal data of log-sd 1.5 about 90; opening a
saved model warns of nothing, its fit being settled.
* **`likelihood.CensoredSimplex(warping, max_hidden=3)`, zeros and missing
parts scored as they are** (experimental). A `Gaussian` with one noise per
part whose rows are scored differently: the shift of the whole latent row,
which a simplex warping's way back ignores, is integrated out instead of
scored; a zero part is censored -- the probability that its latent lies
below the point where the part vanishes; and a part a
`MassFractionVariable` holds as not assayed is integrated over every value
it could take given what the observed parts leave of the whole, zero
included (`stats.censored`, from the research report
`scaled_simplex_entmax.tex`). The warping is `PowerSimplex` or
`ScaledSimplex`, followed by increasing elementwise links defined on the
whole line (each warping declares `_WHOLE_LINE`, and `_AFFINE` for the
ones that keep every integral exact); `Log`, `BoxCox`, `Softplus` and
mixing links are refused by name. Trained by Monte Carlo over the latent
realizations; prediction and measurement samples are `Gaussian`'s.
Measured against brute-force references (`test_censored_simplex.py`,
`docs/benchmarks/censored_simplex_nodes.py`): the shift's integral by 24
Gauss-Hermite nodes after two adaptive recentrings, within 4e-6 nats even
on rows at -56; two positive hidden parts by adaptive Gauss-Legendre in
the free part's normal coordinate, three by a nested convolution of it
(2e-4); four or more by 1024 Sobol points, only within 3e-3, which is why
`max_hidden` is 3 by default. On compositions drawn from the family
(`docs/benchmarks/censored_simplex.py`, three seeds) the measurement
samples now carry the data's zeros -- rows with a zero 0.28 against 0.28
held out at a power of 0.5 and 0.64 against 0.62 at 1, where `Gaussian`
gave 0.16 and 0.29 -- and the held-out CRPS improves where zeros are
common (0.0315 to 0.0303 at 0.5, 0.0469 to 0.0289 at 1) and ties where
they are rare (0.0304 and 0.0303 at 0.25); the intervals over-cover
(0.97 of a 90% interval). **The power can be trained under it**: from 1 it
settled at 0.20, 0.48 and 1.00 for true values of 0.25, 0.5 and 1, where
the usual likelihood gave 0.44, 0.58 and 0.89. Rows with parts missing
added nothing measurable there (CRPS 0.0308 against 0.0303 on the
complete rows alone) at four times the cost. Profiled before release: a
step was the likelihood's almost entirely, rows missing two parts at
twenty times a complete one's, and two changes cut it with no row less
accurate in the node sweep -- the normal's log-CDF taken only for the
parts zero or hidden (it was most of a complete row's cost), and the
passes that only place nodes (the shift's two guide passes, and every
narrowing pass of the hidden parts' Gauss-Legendre rule) taken in one
pass of eight nodes. A training step on the gate's data went from 106 to
41 ms on the complete rows and from 425 to 190 ms on every row
(`Gaussian`: 6 ms); 600 rows missing two parts of four from 3.9 to 1.4 s,
missing three from 81 to 25 s. TensorFlow runs these operations on one
thread, and XLA was still compiling 30 rows after ten minutes. The bound is a density on a
different measure for each pattern of zeros, so compare it with another
likelihood by held-out scores, never by the bound. The model's door asks
each likelihood which rows it scores (`_scored_rows`) and leaves out, with
a warning, the rows it cannot.
* **`MassFractionVariable`, the parts of a whole as exact fractions of
it**, added by `container.add_mass_fraction_variable(name, labels,
measurements, units=, rest=)` or by `DrillholeData.as_point_data(
mass_fraction={...})`, which takes the same groups as `compositional=`. A
subclass of `CompositionalVariable` -- units, predictions and simulations
in each part's own unit, as there -- whose preparation keeps what a
composition's throws away: a zero stays 0.0 (no substitution), and a row
missing some parts keeps the others (a composition marks the row missing).
Negative values are refused by part; a partial row whose parts already
exceed the whole is marked missing; with `rest` the rest is missing
wherever a listed part is and exactly zero where the parts make up the
whole; a complete row over the whole is scaled down to it. Aggregation
averages the complete rows as fractions and keeps the units (the
composition branch of `aggregate` drops them, and closes the parts in
their stored units). **Partial rows wait for a likelihood that reads
them**: `log_lik` weighs a row whole, so a likelihood declares
`_PARTIAL_ROWS` (False on all of them today) and the model trains on the
complete rows alone, zeros included, warning how many it left out. Zeros
train today under `ScaledSimplex`, or `PowerSimplex` at a fixed power of
1; a log-ratio warping refuses them by name.
* **`power=` on the exploratory `pairs` and `pca`** (both backends, and
`prepare.component_analysis`) opens a composition up through
`PowerSimplex`'s map instead of the centred log-ratio:
`prepare.power_coordinates` divides each part by its mean, takes it through
Box-Cox at the power and centres each row, since the way back ignores a
shift common to a row -- the centred log-ratio moved by a constant per
part at 0, the parts over their means at 1, and a zero part finite above
0. It is `power` rather than `alpha`, which both methods already take for
the points' transparency. A mass-fraction variable is drawn and analysed as
it is unless `log` or `power` is given, its zeros having no logarithm.
* **`warping.PowerSimplex(size, alpha=1.0, fixed=True)`, the Box-Cox
family of `ScaledSimplex`, experimental in the catalogue.** Each share
maps to `((x/m)**alpha - 1)/alpha`, the scale `m` being the mean
composition of the complete rows, and back by
a weighted alpha-entmax, `m * [1 + alpha (w - tau)]_+ ** (1/alpha)`, the
threshold making the parts sum to one: the softmax of `log(m) + w` at 0,
`ScaledSimplex` at 1. When one part rises the others give way in
proportion to `x**(1-alpha) * m**alpha`, from the log-ratio rule to the
mean-share rule, and a row can come back with any number of parts at zero.
The threshold is exact in which parts stay positive (a sort and the
breakpoints) and solved by a bracketed Newton step between them; its
derivatives come from one implicit step, so the back-map's Jacobian is the
closed form `diag(g) - g g'/sum(g)`. The log-determinant is the factor
onto the plane of zero sum, `-sum(log g) + log(sum(g)) - log(size)`, as
`CenteredLogRatio`'s is. Zeros in the data are refused (`DomainError`)
unless the power is fixed at 1. **The power is fixed by default**: trained
under the usual likelihood it moves the right way but settles toward the
middle -- 0.44, 0.58 and 0.89 for true powers of 0.25, 0.5 and 1. On
compositions drawn from the family (`docs/benchmarks/power_simplex.py`) it
has the best held-out CRPS at the true power below one: 0.0286 against
0.0305 (`ScaledSimplex`) and 0.0310 (`CenteredLogRatio`) at 0.25, 0.0306
against 0.0328 and 0.0374 at 0.5. From the research report
`scaled_simplex_entmax.tex` (project "Alternative CoDA transformations").
* **`ScaledSimplex` maps back by a threshold, and its log-determinant
gains `-log(size)`.** The way back was an oblique projection followed by a
shrink toward the mean, which gave one zero at most and left its zeros at
about 1e-17; it is now `m * max(0, z - tau)`, the projection onto the
simplex in the chi-square metric (a weighted sparsemax, one sort), giving
any number of zeros, exactly 0.0. **A model saved with `ScaledSimplex`
predicts differently** wherever a realization left the simplex. The
log-determinant now follows `CenteredLogRatio`'s convention -- the factor
onto the plane of zero sum, along the shift the way back ignores -- which
moves the bound by `-n log(size)` and no fit.
* **A warping refuses values it cannot transform, by name.** On GeoScape's
Corta Atalaya project two negative Hg assays (-0.299 and -0.283) went
through `BoxCox(shift=0.01)` as NaN, and the PCA after it failed with
numpy's `LinAlgError: Eigenvalues did not converge`, which named neither.
`initialize` now checks the data against the warping's domain -- above
minus the shift for `Log`, `Softplus` and `BoxCox` (the shift found first
where `shift=None`), `[0, 1]` for `Sigmoid`, positive for
`CenteredLogRatio`, non-negative for `ScaledSimplex`, and finite for those
and for `PCA`/`RobustPCA` -- and raises `warping.DomainError` (a
`ValueError`) with the component, the count and the range of the values
outside. `VGPNetwork` adds the variable's name, and the column's label
where the refusing warping is the first link and so sees the data's own
columns: "Variable 'Assay', column 'Hg': BoxCox transforms values in
]-0.01, inf[ only: component 8 holds 2 outside it, from -0.299 to -0.283".
* **`run_parallel.py --gpu`** lets the tests see the GPU, each process
growing its share of the card's memory, and records no times. On it eleven
tests fail that pass on the CPU -- they count the CPU's batches, take its
branches or want double precision where a GPU's realizations are single --
and `test_priors.py` did not finish in 90 minutes (roadmap: "The suite on a
GPU").

## version 0.10.12
* **`HermiteRBF` is in the catalogue** (GeoScape's item 60): as a function
and its `__call__`, with a `surface` step in the workflow, so a Script can
fit a height to points (`normals=False`) and evaluate it at a `Grid2D`'s
nodes. The constructor and the call carry annotations now, `basis` an enum
of the three bases.

## version 0.10.11
* **A container opened read-only takes writes without touching its store**
(GeoScape's item 55). `open(store, mode="r")` refused a prediction into a
variable the store held (item 38, 0.8.4); now the first write into one of
its arrays turns that array into a copy, held in memory or, past the spill
size, in a temporary store, and the store on disk stays as it was to the
byte (`test_persistence.py`). A prediction of every location allocates its
realizations afresh, so only its single columns are copied; under `where=`
the realizations it writes into are copied first. `to_zarr` writes the
result elsewhere, and onto the store it was opened from is still refused.
* **The expected kernel's refusals are catalogue data** (GeoScape's item
57). Every kernel says whether a GP node with it reads an uncertain input
(`joint.uncertain_input`, the cosine `joint.refused`), the nodes with a rule
say whether their output is random and what they need where a random node
lies below them, and `GPOptions` says the expert rule it requires
(`docs/catalogue.md`). A test builds every GP node with every kernel over
every kind of parent, and the walks, trends and deep-moments cases, and
holds what the declarations predict to what `VGPNetwork` refuses.
* **`cross_validate(..., responsibilities=True)`** (GeoScape's item 59):
each fold model gives its held-out measurements their responsibilities, filed
on the out-of-fold container as `<variable>/responsibilities/<component>` --
the answer read out of fold, which a model trained on all the data cannot
give. `VGPNetwork.responsibilities` takes `where=`, answering the rows named
and leaving the others as they were, and `by_expert=` with
`expert_options=`, as `predict_by_expert` groups; its docstring no longer
offers the out-of-fold container as a place to ask, which read every
location with the model trained on all of them.
* GeoScape's item 56 (`set_limits` warning when it moves a value) is
declined: see `docs/roadmap.md`. Item 58 needed no change: a categorical
variable's realizations are published under `part_columns.simulations`.

## version 0.10.10
* **`MeshSet.resume(store, data)` finishes a set whose build stopped**
(GeoScape's item 54). A contour cancelled or killed leaves a store that
opens with the realizations it finished; `resume` contours the rest into
the same store and marks it complete, the finished ones kept as they are,
and the store it leaves is the one a build that ran through writes --
meshes, measures and failures to the bit (`test_meshsets.py`, on cut-off
and categorical sets, a pairing with another set, a resume stopped and
resumed again, and workers finishing out of order). What the set was built
with is read from the store's description, a limit taken from another set
from that set's store. Before contouring it makes the prediction's meshes
again and compares them with the stored ones, and compares the held
realizations' draws with a digest the store records of each, so another
block model, or the same one predicted again, is refused. A shell that
failed stays failed; a finished store is opened with nothing contoured;
adding realizations to a finished set is refused. Progress counts on from
what the store held. The description gains `planned`, the realizations a
build was asked for, and `digests` (store format still 2); a store written
before has neither, so `resume` is told the realizations with
`simulations=` and checks the prediction alone, with a warning. It is the
catalogue workflow's `contour.resume`, and `MeshSet.open` says how many of
the planned realizations an unfinished store holds.

## version 0.10.9
* **A contour of a model whose box falls between two welded decimals is a
body Manifold takes** (GeoScape's requirement 53). Every body of the
Tutorial's block model -- 47 371 blocks, a face of its box at
x = 59602.2035595 -- was refused with `Manifold cannot take this body
(NotManifold)` by a mesh set with realizations and by a contour limited by
another set's body. A contour of a lattice has vertices in the box's
faces; welded to six decimals they came back half a micrometre beside
such a face, the cut to the box put its own vertices in the face, and the
pairs welded together at the model's coordinates and apart in the frame
the booleans work in, a rounding tie either way. `_clip_to_box` now puts
what rounds to a face on it, so no such pair is made (the shell at 70:
14 329 vertices where there were 14 448, none within 1e-4 of another),
and `_to_manifold` welds a body at its own coordinates, where it was
judged closed, before moving it. On that model the set at 60 and 80 with
25 realizations and the cut by its body at 60 are built with no shell
failing, where two of fifty realization shells would not close. A model
whose box is on the welded decimals contours to the same bytes (the
Assen digests); a boolean's answer keeps its triangles and volume and
moves at rounding.
## version 0.10.8
* **`metrics.r_squared`**, the coefficient of determination: one less the
squared error over the true values' spread about their mean, as
scikit-learn's `r2_score` takes it -- negative for a prediction worse than
that mean, and not the squared correlation, which a biased or wrongly
scaled prediction keeps high. NaN where the true values do not vary.
`cross_validate` and `score_measurements` report it as a column after
`bias`, of the measurement samples' mean, per fold and pooled; the truth's
spread is carried as a mean and a sum of squares about it, pooled by Chan's
rule, so batches and folds give the r-squared of every measurement at once
(to 1e-9 at mine coordinates, `test_cross_validation.py`).
* **Trees left unnamed no longer draw the same realizations** -- a node
without a name is numbered among the nodes connected to it, so two trees
built apart both held a `BasicGP_1`, and a GP node's draws are keyed by
its name: two untrained leaves on two roots with the same inducing points
gave realizations correlated at 1.000 at every location, 0.043 once named
apart (measured 2026-10-30). The moments and the bound were right; a joint
grade-tonnage or a `derive` over such variables was not. `VGPNetwork` now
gives every node a name of its own as it is built
(`_settle_names`): the first node sighted keeps its name and a later one
with a generated name takes the next number free in the whole model. A
model of one tree is unchanged to the bit, and a name the user gave is
never changed -- two given alike warn. **A saved model of several trees
whose nodes were left unnamed gets the new names when it is opened, and so
other realizations than it had**: its moments, its bound and its parameters
are the same, and the old realizations were the wrong ones. This also
reaches trees joined by `Stack`.
* **A limit per realization on a `MeshSet`** (GeoScape's item 52):
`limits=` and `exclude=` take, beside a sheet or a body for every
realization, a pair `(set, key)` naming a body of another mesh set -- the
prediction's meshes cut by that set's prediction body, and realization
*i*'s by its body of realization *i*, which is what combining, cutting and
clipping one set of realizations by another needs. The other set must hold
every realization contoured, complete, in a store of its own (built with
`store=` or opened), and the pairing is refused before any contour
otherwise; the workers read each body from that store, which the new
set's store names by absolute path (`paired` in its description, and in
the provenance) and copies nothing of, so it has to stay where it is. A
body the other set could not make fails that realization's shells, which
are recorded as any failure is. `shells.limits[name]` is the prediction's
body and `shells.simulations[i].limits[name]` the one that cut
realization *i*. On the radial fixture, spheres of one grade cut to the
same realization's spheres of another come out those spheres to 1e-6, on
one worker and on two (`test_meshsets.py`). The store format stays 2: a
reader that does not know `paired` reads the set as before.
* **`clear_predictions(names=None, where=None)`** on every container
(GeoScape's item 48): the columns a prediction writes -- values,
uncertainties, shares, realizations, in a variable and in each of its
parts -- go back to what a new variable holds at the locations named,
while the variable, its measurements and weights, the metadata and the
other locations stay. `unpredicted` then names those locations, and
predicting them again gives back what was there, to the bit, on a
container in memory or opened from its store (`test_predict_targets.py`).
`where` is a mask, indices or a stored filter's name, as `predict` takes
it. A column goes back to its own starting value, read off a new variable
of one location: missing in most, zero in a category's probability. Not
`drop(where=)`, which GeoScape asked for by that name: `drop` takes the
measurements with the variable. The catalogue lists it among every
container's methods.
* **A doc for every parameter the catalogue offers** (GeoScape's item 51):
the kernels' `epsilon` and `scale`, every warping's `size`, `sharpness` on
the continuous likelihoods, the regular block models, the rotated block
set, the meshes, `PointData` and `GaussianData`, and the block models'
`assign_from_surface`, `assign_from_solid`, `split` and `from_data`.
Thirty-odd more were written already and not read: the catalogue took
`range_x, range_y : float` as one parameter of that name, and now gives
each name the entry's text. `test_every_parameter_offered_has_a_doc` holds
it, for classes, functions and containers' methods; internal classes are
not offered and are left out. `warping.Identity`'s docstring said it is
what a likelihood uses when given no warping, which is `ZScore`.
* **Mesh operations 2 to 2.8 times as fast, every mesh the same to the
bit** (the roadmap's "Faster mesh operations"). Profiled on
the Assen model, 36 to 52% of a contour, a boolean, a `split` and a mesh
set was NumPy sorting. `weld`, `drop_degenerate_faces` and the separation
of a Manifold answer's touching vertices group their rows by a radix sort
of whole numbers (`math.geometry._row_groups`, `_point_groups`: sixteen
bits at a time, which NumPy sorts by counting) where they called
`np.unique(axis=0)`, 4.8 times as fast on 1.5 million vertices, the rows
compared as before where a coordinate's last decimal place is not exact
in a float; `mesh3d` counts a mesh's edges once and hands the counts to
the class it builds, which counted them again; the corner table sorts
stably, its keys coming in runs, and builds them without holding any
corner as coordinates; and the paint writes a block's interior by each
point's place in the slab, one number a point where it built, masked and
gathered three (7.5 s of a 12.9 s paint). On Assen (908 237 blocks;
shells of 520k and 620k triangles): a contour 9.2 to 5.3 s, 37.6 to 21.1
at supersample 1; intersection, difference and union 1.2, 1.7 and 2.4 s
to 0.5, 0.7 and 1.1; `split` 1.4 to 0.5 s; a mesh set of four cut-offs
with two realizations 129 to 74 s, of the six rocks 159 to 101 s, in one
process. A second round numbers the corner table through a table of
marks over the lattice where that is no larger than the sort's own
arrays, or under 768 MB and 16 lattice points a key, counts the blocks at
a corner once for all of a realization's columns, and marks a crossed
block from a byte a corner: the contour 3.7 s (16.2 at supersample 1),
the sets 54 and 76 s, and on Tom v6 (1 740 025 blocks) zinc at 5% from
23.5 to 9.7 s. `simplify` is VTK's decimation and did not move. The 45
meshes those runs make, and Tom's two, have the same vertices and
triangles before and after (`docs/benchmarks/mesh_profile.py`, labels
`head`, `flat`, `marks` and `keys32`). A third round holds the corner
keys in 32 bits where the table is taken, skips the twin-face search of
`drop_degenerate_faces` where no face has a twin, and welds once in the
cut to the box: the contour 3.5 s (14.7), the sets 49 and 69 s. On eight
workers a realization of the grade set goes from 12.4 to 7.6 s where one
process goes from 45.7 to about 19: one process saturates this machine's
memory channels, and a forked worker runs Manifold on one thread, which
the roadmap records with what is left.
* A realization's `gained` and `lost` volumes against the prediction's
shell are read from the one body the two share (`meshsets._against`),
each volume less the shared one, where both differences were taken: the
same numbers to rounding, never below zero, at half the booleans -- 7.6 to
4.8 s of a worker's task on the Assen grade set.
* The pyright list is clean again: two diagnostics in `models.py` from
0.10.x (a class attribute read off the wrong base, an optional subscripted)
are closed. The one in `warping.py` the roadmap carried was gone already.

## version 0.10.7
* **One rule over the noise and the jitter together** -- where a mixing
warping meets a latent jitter, the noise integral takes one scrambled Sobol
rule of 512 points over the noise's components and the jitter
(`_JOINT_NODES`, `_Likelihood._joint_points`), where it took the product of
the 64-point noise rule with eight Gauss-Hermite nodes of the jitter: the
same 512 back-transforms, and so the same time, twice as accurate. On 200
cells of the Assen GeoScape walk network, against a 32 768-point joint
rule: the value 0.008 of a measurement's standard deviation off at the
median and 0.040 at the 99th percentile, against 0.019 and 0.089; the
measurement variance 5.5% off at the median against 11.6%. An elementwise
warping keeps its 8 x 8 Gauss-Hermite product, and a mixing one without a
jitter its 64 points, to the bit. Every prediction of a model whose GP
node reads an uncertain input through a mixing warping moves by about that
much -- chapter 16's walked Jura model among them; chapter 17's
categorical walk has no warping to mix.
* **A saved model keeps its robust PCA's axes** -- and every other warping
state `initialize` sets outside the parameters, which a class now declares
(`_SAVED_STATE`: the mean, eigenvalues and eigenvectors of `PCA` and
`RobustPCA`, the scales of `ScaledSimplex`). `load_model` rebuilds a model
by its constructors, which initialized the warpings again, and FastMCD drew
its starting subsets from the package generator, which nothing seeds at
`open`: every process that opened a model with a `RobustPCA` had other axes
under the splines and rotation trained on the first. Two openings of an
Assen GeoScape network predicted FeO_total 4.5% apart at the median, on
every row, and its realizations 8%; GeoScape fits and predicts in separate
Exchanges, so all of its predictions of such a model were made that way.
The state rides the save beside the object's arguments and goes back once
the model is built, the format unchanged; around new data
(`load_model(data=...)`, every fold of `cross_validate`) the saved axes are
kept, being those the trained links were fitted on, where `PCA` and
`ScaledSimplex` used to be estimated again on the new data. **A model saved
before 0.10.7 cannot be given its axes back**: opening it under the seed it
was trained from does not reproduce them (the rebuilt model draws from the
generator in another order -- on Assen that opening scored the lowest bound
of four), so it opens as before, warns, and needs refitting.
* **The noise integral runs its nodes a chunk at a time** -- up to 64
nodes a backward pass through the warping, folded into the row axis
(`_Likelihood._node_sums`), where `integrated_backward` took them one at a
time in a `foldl`. Under the joint rule a GP node's uncertain input leaves a
latent jitter, which a mixing warping integrates over 64 noise nodes times
8 jitter nodes, so a prediction ran 512 small backward passes per batch: on
a GeoScape walk network on the Assen model (a 9-part composition through a
log-ratio, robust PCA, two splines and a rotation) a 584-row batch took
10.8 s on the GPU, 9 of them starting those passes, and takes 1.35 s now --
1200 cells 42.7 s against 3.4, the answer the same to 1e-8, as two runs of
0.10.6 agree. A chunk holds at most a quarter of the quadrature's budget at
the rows the call states, never the traced shape, so every batch sums its
nodes in the same order; one node a chunk is the old loop to the bit
(`test_noise_integration.py`). The GPU's peak on that batch rose from 0.74
to about 2.5 GB (16 nodes a chunk: 1.75 GB, 20% slower; 128 or 512 no
faster than 64).

## version 0.10.6
* **A new model weights its experts by fixed weights** --
`GPOptions(expert_weights=None)`, the default, takes `"coverage"` wherever
the network can, from recommendation 2 of the research note on geoML's
experts; under the marginal rule, or with an `UncertainInputGP` or a
`GradientConstrainedInput`, it takes the variance rule, which a model saved
before keeps, and `expert_weights="variance"` asks for it. Each expert's weight at a location is geoML's raw weight
`(1 - v) / v` at a reference posterior, `v` one less the coverage of a
Gaussian kernel over the expert's inducing points (four times their median
spacing, in the input's own coordinates, a jitter of 1e-2), and a weight
under a hundredth of the location's largest is zero: the weights depend on
the location alone, the same for every GP node of the input, and where
they are zero the expert is not computed. The training objective then
bounds the evidence of one fixed model rather than of a model that moves
with the variational state. Measured against the variance rule
(`docs/expert-weights.md`): on Tom East (20 experts) held-out AUC 0.849
against 0.798 and log score 0.286 against 0.304; on the folded vein's walk
(chapter 17, three experts) Brier 0.049 against 0.064, 0.051 against 0.082
where experts meet; on Walker Lake and Jura, small shallow models whose
variance rule averages many experts everywhere, rmse 7% and 4% worse
(on Jura a repeat run on the GPU moved the variance rule's rmse by 0.07 of
the 0.11 between them). Every model trained with more than one expert
answers differently from 0.10.5 unless it asks for the variance rule.
* **`expert_temperature`** raises the raw weights to a power before they
are normalized, under either rule (recommendation 1); at 2 it helped
nowhere consistently, and the default is one, bit for bit.
* **`expert_blend="balanced"`** normalizes fixed weights to a unit sum of
squares and blends the variances by their squares: the moments of the
weighted sum of independent experts, whose prior variance is one everywhere
and whose objective is its exact bound. Refused where a GP node reads an
uncertain input, whose per-expert chain is read as a prediction of the
field. Between the two others on Walker and Jura, behind them on Tom East.
* **Under fixed weights `predict` computes each group of locations with
its own experts**, where a GP node reads an uncertain input -- a GP on a
GP, a walk's reader: a location's fixed weights are known before the
network runs and are the same under any set of experts holding its own, so
the answer is the one every expert computed everywhere gives, to 1e-9 with
the realizations. On the GeoScape walk network of 2026-10-22 (32 experts),
a first prediction in 128 s instead of 655, a second in 51 instead of 206,
at a peak of 7.5 GB instead of 15.9. `predict_by_expert` and training by
expert read the fixed weights themselves: no sweep over the network, no
weights carried from the data to the locations, nothing left out.
* **A prediction by expert pads its batches** to a power of two, with
copies of their last row, and keeps the batch size its first group
measured: each group had probed its own and ended on a short batch, and
under XLA every new shape was a compilation -- 33 groups of Tom East's
experts took 1384 s to compile a first prediction, 376 s now.

## version 0.10.5
* **`inducing.experts` gives the same experts in every process.** Its
k-means took the best of ten starts by inertia, and on a symmetric set --
a lattice of inducing points, the usual input -- the starts reach mirror
images of one split whose inertias differ in the thirteenth digit, which
the threaded sums of scikit-learn decided by process: on the folded
section's 17 x 21 lattice, `experts(points, 3, seed=0)` came out as three
different splits in four orders over twelve processes, and the model built
on them started from a different bound. The k-means runs on one thread
now (`threadpoolctl`; on a few thousand inducing points the cost is
nothing), and `test_experts.py` builds the split in six processes. A
split may differ from what an earlier version gave for the same seed,
which was itself one of several. `from_kmeans` keeps its threads: its
centres are one solution in any process, apart in the last bit (3e-14),
and one thread costs it two to three times as long. `threadpoolctl`, which
scikit-learn already required, is declared beside it.

## version 0.10.4
* **A reader's realizations multiply by the inducing points once.** A GP
node reading an uncertain input draws each realization from `k R G^-1
Phi(Z)` and the prior draw's projection on the inducing points, `k L^-T
G^-1 Phi(Z)`; the projection was found by solving the triangle of `L` for
every row's `k`, a quarter of the draw. `L^-T G^-1 Phi(Z)` is now solved
once per call and joined to the other, and the two are one product. The
realizations are the same to rounding (7e-15 on the folded section's walk,
one expert, three and in slots); the stored ones, in float32, to the bit.
* **`quadrature_precision="float32"` takes the realizations' features
too** -- the default on a GPU. The random features at the realized input
and their products with the inducing points, `[n, S, J + 1]` with 1025
features, were float64 matrix products running at the GPU's float64 peak,
two thirds of the draw once the kernel was single. They are float32 now,
the features' phase reduced in double first (far from the origin a float32
phase keeps none of its fraction) and the realizations assembled in double.
A grid prediction of the folded section's walk takes 8.5 s on the GPU
instead of 12.3; on the CPU 17.8 s in float32 against 21.7 in float64. The
realizations move by 3e-6 of their scale on the CPU; on a GPU, whose
float32 products TensorFlow runs on TensorFloat-32 cores by default, by up
to 0.7% (against 4e-7 when only the kernel was single), and they depend at
about a part in a thousand on the batch they are computed in --
`docs/source/reference/reproducibility.md` says so. `"float64"` keeps the
old numbers. A prediction by expert at full coverage is the prediction to
rounding in double; on such a GPU, in single, its realizations differ from
the plain prediction's by about as much.
* **On a GPU a prediction compiles its realizations with XLA.** The chunks
a reader's pathwise draw and a walk's realizations are computed in
(`_chunked_map`) were compiled with XLA on the CPU only, an XLA-compiled
chunk having crashed the CUDA driver in a GeoScape network's
`train_by_expert` (2026-10-22). They are compiled on a GPU too where no
tape records them -- a prediction, never training (`_realization_xla`).
On that network, trained 30 expert batches on the GPU, the predictions by
expert, of its measurements by expert and plain all ran compiled and
finished; the folded section's grid prediction takes 5.9 s instead of 8.5
(12.3 at 0.10.3). On the CPU nothing changes.

## version 0.10.3
* **A model with a rock type keeps its traced training step.** The
variable's boundary column rode every training step as a constant that no
likelihood read (`is_boundary`, a parameter of the two indicators' bounds
since 2020, used only in code commented out), and a step carrying one was
never cached: every `train_full` call traced the step again -- 10 s a call
on the folded section's walk, 1.6 s on its stationary model -- and kept the
trace's memory, and every fold of a `cross_validate` traced its own. The
column and the parameter are gone, and the bound is unchanged to the bit.
* **A walk step reads its field's unexplained variance once.** The
variance the inducing points leave unexplained, `1 - k K^-1 k`, is the same
for every output of the field, its outputs sharing one kernel; a walk step
took it output by output, through `(K + D)^-1` and `|k R|^2`. It now reads it
once through `K^-1 = R R^T + (K + D)^-1`, and the start's explained variance
from it. The walk is the same to rounding (`test_expected_kernel.py` holds
it against the 0.10.2 formulas on one and three experts and in slots); a
training step of the folded section's walk takes 527 ms on the GPU instead
of 555, and 786 ms on the CPU instead of 808.
* **On a GPU a walk step writes its small updates as broadcast sums.**
The walkers' sensitivities are updated through a d x d Jacobian, a batch of
2 x 2 matrix products whose gradient is slow in float64 on a GPU (4.7 ms
for the folded section's `h` update, 0.3 of it forward); written as a
broadcast sum over the small axis it takes 0.9 ms. Cheap updates make it
worth carrying `h R^T` as well, so that the Stein term in the mean is one
contraction with the field's slope instead of a product with `R` at every
step. A CPU keeps the einsums, the broadcast's temporary costing it more
than the product. The walk is the same to rounding in both forms; a
training step of the folded section's walk takes 441 ms on the GPU, from
555 in 0.10.2.
* **A walk keeps its steps for the backward pass where they fit.** Since
0.9.2 every step of a walk was recomputed in the backward pass, which kept
a 32-expert network inside a 16 GB card and cost a fifth of a step where
memory was never short. A walk now keeps its steps when every walk of its
tree, for every expert it walks, data and inducing points, would hold no
more than 0.2 of the device's memory (`network._WALK_SHARE`, in the setting
every traced graph is keyed on; zero recomputes always), at 38 doubles a
walker, inducing point and step for a field of two outputs, as measured.
Kept and recomputed train alike to 1e-12. With the steps above, the folded
section's walk trains at 349 ms a step on the GPU and 609 ms on the CPU,
from 555 and 808 in 0.10.2, its peak 1.4 GB instead of 0.56.

## version 0.10.2
* **`models.score_measurements(model, data)` scores a model against the
measurements a container holds** -- the table `cross_validate` returns
(`n`, `rmse`, `mae`, `bias`, `crps`, `goodness`, per variable and
component), without the folds. The measurement samples are drawn and
folded into counts and sums a batch of locations at a time, as
`cross_validate` scores its folds, so no more than a batch of them is held
whatever the container's size; only the measured locations named by
`where` are drawn, and `by_expert=True` draws them an expert group at a
time. In the catalogue's workflow as `predict.score`. GeoScape's item 50.

## version 0.10.1
* **A prediction by expert writes the PITs and the warped values.**
`predict_by_expert` predicted each group with the measurement check off, so
where the target held measurements it wrote no `pit_<variable>[_<component>]`
and no `warped_<variable>_<i>`, which `predict` writes -- the check was a
second pass over the network with every expert at once until 0.9.12, and has
come from the prediction's own draws since. It writes both now, at the
locations visited, and a prediction finished in parts fills them in parts.
`cross_validate(method="by_expert")` keeps writing its own, out of fold.
GeoScape's item 49.

## version 0.10.0
* **A deep GP node takes its variance without the quadrature.** Where a GP
node's own inducing points are uncertain -- a deep layer, the reader of a
`GPWalk` -- its variance was averaged over 49 to 64 nodes of the input, the
conditional variance clamped at zero node by node. `GPOptions(deep_moments=)`
now names the way, from the research report on the expected kernel's
closure: `"hinge"` (the default for a new model) takes the same clamped
average in closed form, `"blur"` the residual at the expected kernel plus
the spread of the mean to first order, and `"bound"` the same residual with
the spread exact and an upper bound in place of the KL divergence, so that
under a Gaussian likelihood, two layers and one expert the training
objective is a lower bound on the evidence. A model saved before keeps
`"quadrature"`. Measured on chapter 5's model, 16 experts of 100 inducing
points, a training step on the GPU: with the Gaussian kernel 1.31 s under
the quadrature, 0.53 s under the hinge, 0.48 s under the blur (0.25 s on the
CPU, against 2.04 s) and 2.82 s under the bound; with the Matérn 3/2 kernel
3.66 s, 1.45 s, 1.29 s and over 290 s. The bound's exact spread runs over
every pair of inducing points and every pair of the kernel's Gaussian
components, which is why it is the slowest, and why the model warns when it
is asked for with the exponential or a Matérn kernel. The rational quadratic
kernel and `AdditiveGP` keep the quadrature under it, with a warning, and
`AdditiveGP` refuses the other two. The realizations take the residual the
form reports, so the ensemble carries the reported variance -- under the
bound 0.88 of it on a GP on a GP, short by the inducing points' own spread
given the input, which the bound counts. The bound charges for uncertain
inducing inputs, which is what a walk makes its reader's: on chapter 17's
folded vein the walk trained to a reach of 0.02 under it and the deep map
became the stationary one. A prediction batch no longer holds memory for
quadrature nodes under the closed forms.
* **The manual's deep nodes take the Gaussian kernel**, which the
expected kernel reads as one Gaussian where a Matérn kernel is eight:
chapter 5's outer GP, chapter 16's rock GP and both of chapter 17's short
GPs, and the chapters run under the new default. On the GPU chapter 5's
training block takes 99 s under the hinge against 189 s under the
quadrature; in chapter 16 the scores move by hundredths; in chapter 17
the deep model still wins on every score (IoU 0.801 against 0.769) and the
stationary model now breaks the vein into two bodies.
* **`AdditiveGP` is internal in the catalogue**, so a program building
Networks from it no longer offers it; it stays importable, for saved models.
It averages its kernels over the dimensions where the expected kernel and
every closed form multiply them, and nothing uses it.
* **A training step rebuilt under a new setting trains on that setting's
objective.** `_training_elbo` and `_log_lik` were traced functions of their
own, keyed on their arguments alone, so a step rebuilt after a setting
changed on a live model -- the propagation, the full variance -- kept
reading the old setting's objective: the log read −861.94 where the new
setting's was −764.38. They are traced as part of the step now.
* **`CategoricalGaussianIndicator` reports a probability.** Its `predict` took
the other categories' "negative" term from the normal *density* where the
formula asks for the probability of a negative value, and `log_lik` always
took it from the CDF. The density left a `log(sd)` in each category's score and
largely cancelled what the other columns said against it. Every prediction of
this likelihood since at least 2022 is affected, and the columns that move are
`probability`, `entropy`, `uncertainty` and `indicator_predicted`, plus
`predicted` and `proportions` where a label flips. Training, the bound, `mean`,
`variance`, the realizations and `divided` do not move, so neither do
refinement's cuts or anything a metal reads. `HierarchicalGaussianIndicator`
was already right. Predictions must be redone to change: on points, the new
probability can also be computed from the stored `indicator_mean` and
`indicator_variance`.

Measured on chapters 6 and 16, grid and held-out sites. Labels flip at 0.6% and
0.8% of the grid and at 2 and 1 of 100 held-out sites, every flip the `log(sd)`
term's. Held-out accuracy goes from 0.600 to 0.620 and from 0.690 to 0.680.
Stated confidence goes from 0.544 to 0.782 and from 0.551 to 0.821, so **the
probabilities were too low on average and are now too high on both**: over
0.95, the call is right 82% and 85% of the time. The Brier score goes from
0.568 to 0.596 on chapter 6 and from 0.476 to 0.464 on chapter 16, the log
score from 1.078 to 1.270 and from 0.954 to 0.882. Figures
`06-jura-probability.png` and `16-rock-maps.png` regenerated.


## version 0.9.14
* **`predict_measurements` sizes its answer by the variable's columns.** Since
0.9.11, when it began placing batches by their rows, it allocated one column
per *latent* column. A likelihood whose two differ raised a shape mismatch: a
`LikelihoodMixture` over a vector variable (three columns read by eight latent
ones under `shares="latent"`), and a warping that projects, such as a `PCA`
with fewer components. A mixture over a single column raised nothing, its
column broadcast across the latent ones, so the answer held the same column
two or four times. The size ceiling counted the latent columns too.
`measurement_batches` and `cross_validate` were never affected. Likelihoods
that carry a warping now say how wide a measurement is, as `data_size`.

## version 0.9.13
* **The catalogue lists what each class trains** (GeoScape's item 47), so a
program can offer to hold a parameter fixed before any fit. Every class on
offer has `trainable`, one object per parameter under the name
`parameters[name]` reads: `start` the argument it starts from, `fixed_when`
what holds it fixed from construction, `exists_when` what registers it,
`per` the argument counting a family (`ranges_{i}`). An input's `fixes` says
which argument holds a whole transform or covariance fixed. An expert's own
state (`alpha_white_i`, `delta_i`, `bias_i`) is left out, and so is what
never trains, a quadrature's `nodes`. Not listed either: what a class builds
for itself and no program can name, a dynamic anisotropy's directions and a
`Mixture`'s components. The format stays 2. `test_catalogue.py` holds every
declaration to the built class, each condition true and false.
* **`cross_validate` no longer trains a bias the model holds at zero.** The
refit's reset freed every `bias_*`, so since 0.9.4 a model without `bias=True`
was scored with a bias it does not have (on a small synthetic model, 0.070 on
the last fold, rmse 0.3084 against 0.3056). The reset now leaves alone
whatever the model holds fixed. Cross-validation scores of such a model move.
* **`ZScore(std=[...])` takes a list**, which the catalogue says it does; it
raised a `TypeError`.
* **Chapter 17 is a folded vein in section.** The 3D vein drillholes took
57 minutes a run at 0.9.12, and in 3D the walk could only be drawn on
one plan section. The chapter now drills a synthetic folded vein in 2D
with five holes (the raster in `docs/manual/data/vein-truth.npz`), so
both maps are scored against the truth instead of in-sample, the walk is
drawn over the whole section with the vein and the holes carried into
its coordinates, and `GPWalk(reach=)` is explained from a walk held at a
long reach. Nothing is downloaded any more. The 3D surface workflow it
also showed is a roadmap item.

## version 0.9.12
* **A block is cut where its realizations agree on what runs through it.**
`needs_splitting` marked a block wherever the prediction at its
sub-blocks straddled a cut-off, and the prediction is the mean of a few
realizations: on a GeoScape model whose background sat on its cut-offs,
that mean wobbled across them by sampling noise alone and the first pass
marked 93% of the blocks, 98% of those beyond 100 m of a sample (Zn at 10
marked 81% of the far blocks at 25 realizations, 36% at 200). The
straddle now has to come with coherence: the share of the variation
inside the block its realizations hold in common, each realization's
shift of the whole block set aside. It is at least 0.2, and above what
noise alone reaches once in a thousand blocks, a Beta quantile of the
block's sub-blocks and the variable's realizations (0.38 at 8 realizations
of 8 sub-blocks, 0.16 at 20, 0.017 at 200). Measured against four known
fields at two block sizes and two realization counts, the blocks worth
cutting ran from 0.55 to 0.99, a gradual rock contact from 0.24, and the
far blocks of that model at most 0.13: every block the old rule marked
on the known fields is still marked, and none of the far blocks
(`docs/benchmarks/split_coherence.py`). `divided` holds the coherence
where the prediction straddles and 0 elsewhere, a store holding the old
flag being marked as it was; `needs_splitting(coherence=)` and
`refine(coherence=)` name a threshold of 0.2 or more instead. A
category's coherence is read off its realizations by the likelihood's
own rule for picking a category, the rule a mesh set is told. A contrast
of the sub-blocks' probabilities of being above the cut-off was tried
first and lost real contacts (roadmap, Settled by measurement).
* **A model keeps the training data's expert weights between calls.**
Every prediction and refinement pass by expert, and every plan
`train_by_expert` makes, swept the weight table afresh -- 29 s on a GPU
and 70 s on a CPU on a 32-expert GeoScape network -- with the overlap of
the experts and a KD-tree of the data per input. They are held now, with
a fingerprint of what they read (every parameter, the data's locations,
their variance and which rows are measured, the propagation setting and
the jitter), and swept again when it changes. A grouping of 7488 blocks
on that network takes 42.3 s the first time and 0.5 s after, the
fingerprint 0.08 s. `expert_weights()` hands back a copy.
* **One factorization for a GP node** (roadmap item L, 4). `BasicGP`'s
refresh held two copies of its factors, one per expert and one batched
over the slots, and an inverse of the prior covariance used only for the
inducing points' coefficients; one builder serves both now, the
coefficients come from a triangular solve, and a prediction no longer
keeps what only the KL divergence reads. `GradientConstrainedInput`
draws its realizations through the same whitened root, its gradient
rows taking the jitter there: the covariance it draws is the old one's
to 1e-13 and its mean and bound move at rounding, its realizations being
other draws of the same law. Every other model moves at rounding (4e-12
of a moment's scale at most). No speed measured: the refresh is 6% of a
step where a step is long.
* **A prediction into measured locations checks them from its own draws**
(roadmap item L, 1b). The `pit_*` and `warped_*` columns came from a
second pass over the network after the prediction, which held a trace of
its own; the prediction's graph now hands back the draws the measurement
samples are made from, and each batch's columns are written as it lands,
so a cancelled prediction keeps those of the batches that did. The PITs
are unchanged to the bit on the models measured. The CPU prediction of a
GeoScape walk network at its 4429 data locations, killed by a 28 GB cap
three times out of three, finishes in 340 s at a 20.0 GB peak (roadmap
item S).
* **A prediction by expert weighs the experts under the model's own
rules.** `expert_weights` entered none of its own, and a prediction by
expert asks for the weights outside any, so they were swept under the
consensus and marginal rules whatever the options said, while training by
expert swept under the model's. On a deep model of four experts under the
joint rule the weights move by up to 0.16 and the prediction by expert by
0.8% of its scale. Found by the next item's test.
* **What a traced graph reads from the network module is one value**
(roadmap item L, 5). The simulation rule, the expert and joint rules, the
full variance, the quadrature's budget and precision and the module's own
switches were restated by hand in seven cache keys, each a different
subset; they are one frozen value now, put in force by one context and the
key of every cache, and a test flips each part and checks every cache
traces again. No number moves.
* **On a GPU, a prediction batch under the quadrature is sized by the
experts the call computes.** A GP node reading an uncertain input costs a
row its quadrature at the smallest chunk, for every expert at once
(`BasicGP._row_bytes`), and that counted every expert of the model where
the quadrature computes the slots of a prediction by expert, or the active
experts: on a GPU, where the measured batches check the estimate, it now
counts those; on the CPU, where nothing is measured, every expert still.
Larger batches under the quadrature were tried and not kept: on a GeoScape
walk network (32 experts, 8 slots) batches ten times larger cost 3% less a
block at twice the device's memory, the cost there being per row (8.5 ms
a row, 68 ms a block of 8 sub-blocks).
* **The measured rows are read through a traced graph** (roadmap item L,
1a). Where `predict` writes the `pit_*` columns it runs the network over
the measured rows a second time, through `measurement_batches`, and that
pass -- like `predict_measurements`, `cross_validate`'s scoring and
`responsibilities` -- ran eagerly: every quadrature and pathwise chunk
built a `tf.function` per batch, on the CPU compiled with XLA and kept. On
a GeoScape walk network at 430 rows the pass took 100.6 s against the
prediction's 21.3 and kept 2.8-3.9 GB more a call; traced once, as the
prediction is, it takes 6.6 s and grows no more, its trace keeping 6.6 GB
once. The PIT and warped columns are unchanged to the bit on the models
measured; the measurement samples move at rounding, and on a GP on a GP by
up to 3e-8 of their largest value, the pathwise realizations rounding
differently in a graph. Under `jit_predict` the pass is compiled with XLA
on the CPU only: on the GPU it took two minutes to compile and ran slower
than the plain graph (a warm `predict` of Walker's exhaustive grid 6.9 s
against 1.5 with the prediction alone compiled).
* **The full and smooth realizations at a certain input come from one
computation** (roadmap item L, 2). A prediction draws each GP node's
realizations, then again without the node's own residual for the
prediction's smooth pass, and the shared prior draw built both parts each
time and returned one; it now builds them once a pass, as the pathwise draw
did. The numbers are unchanged to the bit; on the GPU a prediction of
Walker's models is 7-17% faster.

## version 0.9.11
* **A prediction by expert is measured group by group, and the estimate
counts the realizations** (GeoScape's item 45, again). 0.9.10 measured a
batch only where a call needed more than one, and `predict_by_expert`
makes a call of each group of experts, every one of which the estimate
took whole: on the Run behind item 45, predicted by expert onto its
Conditioning Set and refined into a block set, the first group of 1672
rows ran a 16 GB GPU out of memory as one batch, and the refinement's
group 25 of 56 the same way. The estimate left out what the shared prior
draw holds at certain inputs -- `[rows, J + 1]` features per expert and per
output, J at least 1024 -- which is most of a row there: 11.5 MB measured
against 3.0 estimated, in 19 slots. Each GP node now counts those arrays
at the same 32 bytes an element (`BasicGP._expert_row_bytes`; 15.0 MB a
row there), and a
prediction on a GPU measures its second batch wherever its rows make more
than one probe batch, a call the estimate takes whole included. The
prediction by expert finishes in 63 s at a 4.8 GB peak; the refinement
passes the group that failed, finishing its second prediction (203471
blocks) at a 5.5 GB peak, a third slower than 0.9.10 ran up to there. A
plain `predict` takes smaller batches than 0.9.10 measured, the estimate
now being the larger. An out-of-memory error by expert no longer suggests
predicting by expert.
* **A new model predicts with XLA** (`GPOptions(jit_predict=True)`, the
default for a new model; a model saved before keeps what it was saved with,
off unless set). A graph XLA will not compile is predicted without it: the
plain graph answers, the model warns once and keeps to the plain graph for
the rest of the process, and an error the plain graph raises too is raised
as it is. On a GPU a network reading an uncertain input through the
conditioned quadrature predicts without XLA whatever the option says, an
XLA-compiled quadrature chunk having crashed the CUDA driver there in
training (2026-10-22). Profiled on the Run behind item 45, by expert in 19
slots: a batch costs about 0.76 s whatever its rows plus 2 ms a row, 99%
of it inside the graph, the GPU idle between some 3200 kernels a batch;
XLA halves the fixed part (0.38 s), takes a row at 1.4 ms and holds a
batch in a third of the memory (456 rows at 1.6 GB against 5.2), agreeing
with the plain graph to 1e-9 of the predictions' scale.
* **A measured batch grows past the estimate**, up to
`prediction_batch_size`, wherever no node sizes a quadrature or pathwise
chunk by the rows a call states, and the batch after the probes is
measured again at its new size: a probe's peak counts its fixed part as
if it were per row. The estimate cannot see what XLA saves. On the same
group of 91951 blocks, 29.8 ms a block before (456 rows a batch), 21.8 on
the plain graph (132 blocks a batch) and 11.7 under XLA (613 blocks, a
9 GB peak) -- 2.5 times the throughput, the refinement's longest group
from about six and a half hours to under three.
* **A prediction by expert carries the data's expert weights to its
locations a chunk at a time.** Every location takes the weights of its
eight nearest data, and those were gathered for every row at once -- rows
by neighbours by experts, in doubles: with the GPU fixed, the same Run's
refinement went on to its third pass and took the process past 24 GB of
host memory before predicting a block. In chunks of 65536 rows the groups
are the same, and 246840 blocks group at a 2.6 GB peak instead of 6.8.
* **Measurement draws and a node's prediction by expert** (GeoScape's
item 46). `predict_measurements`, `measurement_batches` and `predict_node`
take `by_expert=True` and `expert_options`, the keywords of
`predict_by_expert`'s grouping, and visit each group of locations with its
own experts, sized by the device as a prediction by expert is;
`cross_validate(method="by_expert")` draws its folds' measurements so,
where it drew them with every expert at once. With every expert active
(`coverage=1.0` without slots) the answer is the one without, bit for
bit. `predict_measurements` places each batch by its rows rather than
concatenating them, the groups coming in no order of rows, so its peak is
the answer and one batch rather than twice the answer.

## version 0.9.10
* **A prediction on a GPU measures its batches** (GeoScape's item 45).
0.9.9 sized a batch from an estimate of what the GP nodes hold for their
experts, and nothing else a batch holds is counted: the realizations drawn
at certain inputs (`_shared_prior_simulate`, a `[rows, size * (J + 1)]`
array per expert and per draw, every expert's a branch of one graph), the
operation nodes, a likelihood mixture's populations. On a GeoScape network
-- four GP nodes, `Linear`, two `Multiply`, a `LikelihoodMixture` over a
composition beside a rock type, 32 experts -- a row held 15.5 MB where the
estimate said 4.6, and a plain `predict` onto its 4585 data took batches of
1477 rows, about 23 GB on a 16 GB GPU. Now, where a prediction needs more
than one batch and a GPU is visible, its first two batches take a quarter
of the estimate, the second is measured (`get_memory_info`'s peak), and
the rest take the rows that fit 0.7 of the device's limit beside what it
holds, never more than the estimate. That Run now predicts in 9 batches,
two of 369 locations and seven of about 550, at a 9.5 GB peak, in 132 s
against 141 s at a hand-picked 300 rows; the batching never changes the
answer. On the CPU the estimate stands. And the failure that looked like a
hang, 37 minutes on "batch 1 of 4": TensorFlow retries every allocation
for a while before failing it, and on a graph of 32 experts' branches the
failures took minutes each to come back, the GPU idle meanwhile. A batch
that does run out now raises a `MemoryError` naming its size, once
TensorFlow gives up.

## version 0.9.9
* **A prediction batch is sized by what every GP node holds for its
experts** (GeoScape's item 44). Since 0.9.4 a batch has been sized by the
quadrature's memory -- what a GP node reading an uncertain input holds --
and nothing counted the `[width, rows, m, d + size]` arrays every GP node
builds for the experts it computes at once: the slots of
`predict_by_expert`, every active expert of a plain `predict`. A network of
GP nodes reading the input took `prediction_batch_size` (20000) rows a
batch whatever its experts, and a GeoScape Run -- four GP nodes over 32
experts in 3-D, predicted by expert into a refined block set -- ran out of
a 16 GB GPU on the first batch. Each GP node now says what a row costs it
(`BasicGP._expert_row_bytes`, 32 bytes an element, measured 23-26), and
`_prediction_rows` takes as many rows as fit 0.4 of the device's memory,
every node together. On a stand-in at that Run's sizes, out of memory at
10000 rows by expert and 5000 with every expert before, both now finish
(6.7 GB peak by expert in 163 s; 6.6 GB with every expert). It reaches
`refine(by_expert=True)` and `cross_validate(method="by_expert")`, which
predict through it; the batching never changes the answer.
* **`GPWalk(reach=)` is held as given** (GeoScape's item 43). The amplitude
a reach sets, `reach / (step * n_steps)`, was clipped to the bounds a
trained amplitude keeps to, 0.01 to 100, with a warning in the
amplitude's terms. A held amplitude is never trained, so its bounds now
widen to take the value, and the catalogue's `exclusive_min: 0` is the
whole truth.
* **Progress events carry counts** (GeoScape's item 42). `Progress` has a
`detail` mapping: each `refine` pass reports what it cut -- `cut`, split
into `undecided`, `crossed` and `levelled`, which add up to it -- and the
`blocks` there are after it, the numbers its `verbose` line prints, now
counted only among the blocks it may cut. `train_by_expert` under
`sampling="assignment"`, whose batches each epoch are drawn, reports a
`total` from the first epoch on: the batches done plus this epoch's count
over the epochs left, revised every epoch.
* **Training and predicting by expert, and measurement draws, in the
catalogue's workflow** (GeoScape's item 41): `train_by_expert` in
`fit.train`, `predict_by_expert` as `predict.by_expert` and
`predict_measurements` as `predict.measurements`, with their parameters
and defaults.

## version 0.9.8
* **The quadrature over uncertain inputs runs in single precision on a
GPU.** `GPOptions(quadrature_precision=)`: under `"float32"` the
`[..., n, nodes, m, d]` arrays of the conditioned quadrature a GP node
takes over an uncertain input, and of its realizations' conditioned
kernel, are computed in single precision -- the offsets' squares, the
inflated variances, `log1p` and `exp` of every mixture component -- from
offsets, gains and conditional variances taken in double and scaled by the
ranges first, so mine-grid coordinates keep their digits; the kernel
returns in double, and every product and sum after it is double too. The
rational quadratic, whose components are a grid placed about its trained
scale, stays in double. `None`, the default for a new model, is float32
where TensorFlow sees a GPU (whose float64 runs at a sixty-fourth of its
float32 on a consumer card) and float64 elsewhere, decided where the model
runs, as the quadrature's XLA is; a saved model keeps float64. A node of
the quadrature costs half the bytes, so chunks double. Measured:
  - at fixed parameters, on a walk and a GP on a GP with four reader
  kernels, at the origin and at 1e6: the leaf's variance within 2e-7
  relative, the gradient within 2e-8 of its largest entry;
  - on the folded section (three seeds, walk and GP on a GP, 2000
  iterations): the bound after 200 iterations within 3e-8 relative and
  after 2000 within 7e-7, the new holes' score within 0.001, calibration
  and the realizations' variance ratio unchanged to the third decimal;
  - a training step of the GeoScape walk network (three GP nodes reading a
  `GPWalk`): 6.07 s to 4.21 s on an RTX 4060 Ti (1.44x), 10.91 s to
  10.27 s on the CPU (1.06x), its bounds within 1e-9 relative. The readers'
  inputs are two-dimensional, so the single-precision arrays are only twice
  the size of the kernel values they make, and the products of those with
  `(K + D)^-1`, kept in double, are most of what remains;
  - chapter 17 on the GPU: every printed number the same but the deep
  vein's area (122 887 m2 against 122 888), 2337 s against 2602 (1.11x).
* `_rq_components` built `maximum(4.0, width)` with the Python number
first, which a traced function reads as float32 and refused against the
float64 width: a GP node with the rational quadratic kernel reading an
uncertain input failed to train. The arguments are swapped.
* **The expert weight sweep is traced.** `expert_weights`, which
`train_by_expert` runs every `weights_every` epochs and `predict_by_expert`
reads, computed each expert's weights eagerly: on a GeoScape network of
three GP nodes reading a `GPWalk` it issued 6.2 million small ops one at a
time, 405-448 s a sweep, a third of every epoch. It now runs one traced
function per input, the expert held in the input's single slot
(`_slot_variables(root, 1)`), so one trace serves every expert. Its bands
are sized for one expert's memory: they were sized for every expert at
once, 32 times too small on that network, and each band refreshed the
expert's nodes again. The sweep takes 28.7 s (42.3 s with its trace),
the table the same to 2.5e-15. Over 120 epochs, about an hour of sweeps
instead of 13-15.
* **A `LikelihoodMixture` on a deep network predicts again.** Under the
full variance a GP node reading an uncertain input draws its realizations
a chunk at a time where the memory budget is short (`_chunked_map`), and
the chunks, gathered in a `TensorArray` inside a `while_loop`,
concatenated to an unknown leading size. A `LikelihoodMixture` places each
realization among its shares by their count, read off that shape, and
failed with `TypeError: 'NoneType' object cannot be interpreted as an
integer` -- on the GeoScape walk network after ten epochs of training.
`_chunked_map` now computes its first chunk before the loop, as
`_chunked_sums` does, and gives the result its static shape; the chunks
and their numbers are the same.

## version 0.9.7
* **The quadrature's memory budget follows the device.**
`GPOptions(quadrature_memory=None)`, the default for a new model, takes a
fifth of the device's memory, divided among the GP nodes that take the
quadrature, and never more than the fixed 2e9 of 0.9.4-0.9.6. The device
is the GPU where TensorFlow sees one, else the host, read as a power of
two. A number in the options still wins, and a saved model keeps 2e9. A
GeoScape network with three GP nodes reading a `GPWalk`, on a 16 GB GPU,
ran out of memory on an ordinary batch after hours of training:
  - each step peaked at 4.5-7.6 GB, following its rows to within 0.2 GB
  over 465 batches;
  - then one step, of 177 rows, peaked at 14.3 GB;
  - nothing leaked, nothing retraced and the slots never widened, and two
  runs with identical bounds failed at different batches (467 and 728).
The step runs the three nodes' chunked loops as independent branches,
which TensorFlow may run together, and the budget was per node. That
network now gets 1.15e9 per node (2^34 bytes / 5 / 3). The capacity is
read rather than what is free at the time, so a model chunks, and so
rounds, the same way in every process on one machine. On a 64 GiB host
the cap keeps 2e9 for up to six such nodes.

## version 0.9.6
* **XLA compiles the quadrature on the CPU only.** Under 0.9.5 a GeoScape
network (three GP readers on a `GPWalk`, a likelihood mixture,
`train_by_expert`) died on the GPU with a segmentation fault: a null
pointer read inside the CUDA driver (`libcuda`, WSL, driver 610.88,
TensorFlow 2.21), on the 19th expert batch every time and at the same
instruction. The same network trained past it with the chunks compiled
for the CPU, or with XLA off on the GPU, the bounds the same to the last
digit printed, and on the GPU XLA had bought nothing (both runs reached
batch 16 in about 8 minutes). A quadrature or pathwise chunk is now
compiled only where TensorFlow sees no GPU (`_quadrature_xla`), which
keeps the CPU's gain (a folded-ore training step 1.53 to 1.15 s).
* **CI runs again.** Every test job had failed since 0.8.7, none of them
on a failing test: the 16 GB GitHub runner was killed for memory, or a
job ran out of time.
  - The structural job, one pytest process, now runs one process per file,
  two at a time, with `test_batched_experts.py`, `test_expected_kernel.py`
  and `test_full_variance.py`, which train models, on its ignore list.
  - The full job runs one file at a time on all four of the runner's CPUs.
  Even then it was killed, because two files outgrow the runner on their
  own: in one process `test_batched_experts.py` peaked at 28.1 GB over its
  92 tests and `test_expected_kernel.py` at 16.0 GB over its 123, each
  model a test trains leaving its TensorFlow graphs resident.
  `run_parallel.py` now runs those two a slice of their tests a process
  (`SPLIT`, 15 and 30 tests), about 4 GB each.
  - The full and manual jobs have six hours, the most a hosted runner
  allows; chapter 17 alone takes an hour on four cores.

## version 0.9.5
* **XLA compiles the conditioned quadrature and the pathwise draws.** The
body of a quadrature or pathwise chunk (`_chunked_sums`, `_chunked_map`)
is compiled by default (`_QUADRATURE_XLA`), its elementwise chains over
the `[n, m, d]` arrays fused. On the folded-ore model (a GP reading a
`GPWalk`, the joint rule) a training step goes from 1.53 to 1.15 s and a
prediction of a 161 x 201 grid from 69 to 46 s, the bound and the
predicted moments the same (`docs/benchmarks/fold_regression/
fold_cost.py`, `fold_quad_accuracy.py`); it was 1.1-1.3x on Walker's GP on
a GP, where the quadrature is a smaller share. Only the full variance
reaches it, so a model saved before 0.9.4 is unaffected. Each new batch
shape compiles once. A 5 x 5 Gauss-Hermite grid was measured beside it
and left out: 14-22% faster again, at twice the error of the predicted
variance (median 0.8% against 0.4%, worst 49% against 19%, against 1024
Sobol points).
* **A `GPWalk` walks its realizations together.** Under the full variance
the walk's realizations (`_joint_simulate`) are walked all at once, a
chunk under the memory budget, the field read through the plain kernel's
distance expansion (`_walk_realizations`, compiled with the quadrature),
where `tf.map_fn` walked them one at a time through the node's general
kernel. On the folded-ore model a grid prediction goes from 46 to 30 s,
the realizations the same to 3.5e-13 on draws of scale 1.2 -- the profile
had put nearly half of the prediction inside that loop. A field combining
kernels, or one whose kernel trains a parameter of its own (the rational
quadratic), keeps the old walk, and so does every model without the full
variance, so a model saved before 0.9.4 still reproduces 0.9.3.
* **`GPWalk(reach=)` holds the field's strength.** The walk's reach,
`step * n_steps * amp`, is how far the field can carry a point. Given,
the amplitude is set to `reach / (step * n_steps)` and fixed; left out,
it trains from 1 as before, so nothing changes for a model that does not
pass it. The bound chooses the strength poorly under the joint rule. On
the folded vein drilled by three holes
(`docs/benchmarks/fold_regression/fold_drillholes.py`) it settled on a
reach of 0.14-0.21 whatever it was offered: a step three times longer
trained the amplitude to 0.46, an amplitude started at 5 trained to 1.52.
A walk that short bends the space without folding it. Held at 0.5, the
walk bends the holes and gathers their intercepts, as the walks of the
releases before 0.9.0 did, at a bound 28 nats lower; held at 1.0, the
field turns into sinks that pull each ore interval to a point, and the
vein breaks into three bodies. The argument comes after `name`, because a
save records positional arguments as they were given.

## version 0.9.4
* **A deep model's realizations carry the variance it reports,
`GPOptions(full_variance=True)`.** Until now a GP node reading another
node's output took the second moment only where its inducing points were
certain, and every GP node's realizations carried only the variance its
inducing points explain: on the folded section the realizations held 0.59
of the reported variance on a GP on a GP, 0.35 beside the coordinates and
0.45 on a walk. Under the new option, the default for a new model:
  - a GP node reading an uncertain input takes the second moment with its
  own inducing inputs uncertain too, its quadrature over the input run with
  the inducing inputs conditioned on each node;
  - its realizations are drawn through its parent's, so realization `s`
  reads the parent's realization `s`;
  - every GP node's realizations carry what its inducing points leave out,
  as a residual drawn by random features (Wilson et al.'s pathwise
  conditioning: smooth, with the kernel's correlation and the exact
  variance at every point) -- every node whose kernel has them, the
  Gaussian, rational quadratic, exponential and Matérn; a spherical or
  cubic node carries the explained part only, and the model warns at
  construction -- and every expert of a node draws from one prior
  draw, so experts agree where they meet: before any rescale their blend
  held 0.84 of the reported variance where two carry weight, independent
  draws 0.47, and an exact rescale closes the rest;
  - the prediction integrates that residual analytically, rather than
  averaging it over the realizations, and a bound trained on realizations
  draws each location's marginal.

  Measured with 2000 realizations against the reported variance: 1.00,
  1.00 and 0.99 on the three folded networks with one expert, 0.93-0.99
  with three, 0.994-1.006 on GeoScape's 32-expert exchange network. Trained
  under it, Walker Lake's two-layer networks score an RMSE of 160 against
  174-188 on the exhaustive field and a measurement CRPS of 85 against
  92-103, and chapter 16's rock a log score of 0.3204 against 0.3224;
  training cost 13-17x and 3.7x the time before the quadrature was chunked
  and moved to Gauss–Hermite (`docs/benchmarks/deep_second_moment/`).
  Every model's realizations change, shallow ones included; a model saved
  before keeps the option off, and off is 0.9.3 to the bit -- predictions,
  realizations, measurement samples and training log, rebuilt or reopened
  (`gate_off.py`).
* **GP nodes take `bias=False`: the prior mean is zero unless asked for.**
Since v0.3.5 every GP node trained a constant per expert and output, in
[-5, 5]. A field then returns to that constant away from its data, which
for an indicator is the majority category, and the model can explain the
data with blobs around the samples where at zero mean it has to connect
them: the folded-ore example of the 2022 VGP article (three drillholes, a
walked field at transform range 2) folds in the 2025-09-08 copy and gives
five blobs in every release from v0.3.5 on, the blobs at a better bound
(-48.3 against -51.4); fixed at zero, every version folds again, on three
seeds each (`docs/benchmarks/fold_regression`). `BasicGP`,
`MultiStructureGP` and `UncertainInputGP` take the argument (last, after
`name`); `bias=True` frees the constant. The parameters stay registered
either way, and a save restores the fixed flag it was made with, so a
model saved before keeps its trained bias, free, on reload. New models
train without one: their numbers move wherever the constant did work, the
manual's chapters included. `GradientConstrainedInput` and the `Bias` node
keep theirs. **A categorical model's class prior moves to the likelihood**:
with the field at zero away from the data every category's log-odds sit on
the contour level there, and chapter 17's stationary vein spread fully
uncertain sheets over unsampled ground; chapters 6, 16 and 17 now build
`CategoricalGaussianIndicator(..., bias=True)`, which trains a constant per
category, and the vein, the Jura rock maps and chapter 6's map come back as
they were.
* **The manual's VGP models take the exponential kernel instead of the
spherical** (chapters 3, 4, 7, 10, 11, 13, 14, 15 and 16; chapter 2's
closed-form `GP` keeps the spherical of its kriging comparison), so that
their realizations carry the whole variance the model reports: the
spherical has no random-feature form and carries the explained part only.
Chapter 13 shows what that costs on a coarse lattice, and why. The
residual a sparse GP reports at a location is the variance its inducing
points cannot reach there, `1 - k K^-1 kᵀ`; a rough kernel leaves a lot of
it between lattice nodes, and on Walker Lake's 10-unit lattice it is
two-thirds of the reported variance at the samples, whatever the kernel,
and still 0.60 on a 5-unit lattice (training shortens the range). Drawn,
it puts the variogram fan 20-70% above the data and the intervals over
their promise (`nominal(0.9)` 0.85, goodness 0.95); adding the samples'
locations to the inducing points before dividing them into experts brings
it to a tenth, the fan onto the data and `nominal(0.9)` to 0.93
(`walker_gap.py`). The ideal is an inducing point at every location the
model will be asked about -- for rough kernels, a lattice as fine as the
data -- and where that is out of reach the gap is a foreseeable price,
which the chapter now names.
* **The second moment's quadrature is chunked by a memory budget,
`GPOptions(quadrature_memory=2e9)`.** A GP node reading an uncertain input
took its 64 quadrature nodes four at a time, a loop recomputed in the
backward pass; it now takes every node at once, differentiated plainly,
wherever their estimated arrays fit the budget, else the largest chunk
that does and never fewer than the old four. On Walker's GP on a GP a
training step goes from 136 to 60 ms on the GPU and from 234 to 147 on the
CPU, the bound the same to 1e-9; GeoScape's 32-expert network keeps its
four (447 s an epoch against 435) and its realizations hold their variance
(0.99-1.01). The budget is a fixed number, not the memory free at the
time, so a model chunks, and rounds, the same way in every process; each
training or prediction call states the rows it carries
(`_propagation(rows=)`), and the experts of a per-expert pass share it,
since TensorFlow may run their branches together. Two things measured on
the way and left as they were: unrolling the kernel components' loop
(eight for a Matérn or exponential kernel) ran them concurrently and out
of a 24 GB device, and a budget without the four-node floor let a
quadrature beside two sibling readers take 32 nodes and run out too. The
`[..., None, ...]` slices on the quadrature's large arrays became
`expand_dims`, whose gradient is a reshape rather than a full-size
`StridedSliceGrad` on every chunk (`docs/benchmarks/deep_second_moment/
chunk_memory.py`, `chunk_predict.py`). **A prediction batch is sized by the
same budget**: each GP node reading an uncertain input reports what a row
costs it at its smallest chunk, and a batch carries at most as many rows as
the budget holds at the costliest node, `prediction_batch_size` remaining
the cap. At 20000 rows the floor overruled the budget: on chapter 17's
walked model one realization of the reader's pathwise draw held 3-4 GB, and
a batch 24 GB, its 4050-block refinement pass 37 GB against 0.9.3's 10.5;
sized by the model (3375 rows there), 9.6 GB in 84 s against 91
(`ch17_memory.py`, `ch17_memory_parts.py`).
* **An input of up to two dimensions is read on a 7×7 Gauss–Hermite
grid.** The second moment's quadrature took 64 symmetric Sobol points
whatever the input's dimension; up to two it now takes the tensor grid of
seven probabilists' Gauss–Hermite points a dimension, 49 nodes, and Sobol
beyond (`_QUADRATURE_RULE`, `_HERMITE_POINTS`). Against 16000 coupled
draws on the folded section's GP on a GP, 7×7 matches 1024 Sobol points
(median error of the variance 0.65-0.77% against 2.3% at the old 64), and
5×5 matches 256 (1.0%) -- a step at 5×5 1.5x faster than all 64 Sobol
nodes on the GPU and 2.3x on the CPU (`gate_nodes.py`,
`chunk_memory.py`). The numbers of every such model move with it. XLA on
the chunk's body (`_QUADRATURE_XLA`) was measured and left off: 1.1x on
the GPU at a third more memory, 1.3x on the CPU.

## version 0.9.3
* **An exponential or heavier noise tail under a log-like link warns at
`initialize`.** `EpsilonInsensitive`, `Laplace`, `Huber`,
`MultivariateLaplace` and a `Mixture` of them under `Log`,
`CenteredLogRatio` or `BoxCox` say how far one warped unit reaches into
the logarithm, and so the rate below which the value with the noise
integrated out has no finite mean (the reach) or variance (twice it), with
the rate the model starts at; `StudentT` there has no finite mean at any
scale. The reach is read off the data by least squares, exact through an
affine remainder of the chain. On Jura's vector chain it reports a
variance pole at 1.28 against a start of 1 -- the pole the metals were
trained to. Each population of a `LikelihoodMixture` is checked on its own
group. The other remedy, a noise rate started on the safe side, waits on
the Macpass record it was found on (`test_log_tails.py`).
* **`simulation_pairs` says it shows the ground.** Both backends' docstrings
and titles now say the simulated half is the stored realizations, of the
ground with the noise integrated out, so even a perfect model draws it
narrower than the measurements; `predict_measurements` (the `accuracy`
figure) is the like-for-like comparison.
* **The kernel mixtures' error figures corrected**: the largest error over
[0, 6] ranges is 5.32e-4, 1.03e-5 and 9.15e-6 (exponential, Matern32,
Matern52) over 2.6 million distances, not the 5.1e-4, 9.8e-6 and 9.1e-6
the 0.9.0 entry gave, which were maxima over the fit's own distances
(`_KERNEL_MIXTURES`' comment and `docs/expected-kernel.md`). Nothing in the
tables changed.
* **`warping.BoxCox(size, shift=None)`: the shift found from the data.**
`initialize` sets each column's shift to its smallest positive value
where the column holds zeros, and to a negligible 1e-6 where it does not,
and profiles the exponent with it -- the advice the docstring gave, now
done. On Walker's V (22 zeros) the found shift (2.1) trains as the
manual's hand-set shift of 1 does: out-of-fold rmse 212.7 against 212.8,
crps 119.6 against 119.9, the variogram fan on the true field's to within
2% (`docs/benchmarks/walker_zero_shift.py`, arm `data`). The shift is not
profiled with the exponent: with zeros the profile likelihood rises
without bound as the shift goes to zero, each zero adding
`(λ-1)·log(shift)` to the Jacobian, so it would always take the smallest
shift on offer. Opt-in: the default stays 1e-6, since a save replays only
the arguments passed, and the found shift is a fixed parameter registered
only on this path, so a save records it and a numeric shift keeps its
parameter slots.
* **`GPOptions(fresh_training_draws=True)`, the default for a new model: a
Monte Carlo bound drawn afresh at every step.** A model that trains on realizations -- a leaf that is not
Gaussian, a warping that mixes -- averaged its bound over the same
`training_samples` draws at every step, so the parameters could fit that
sample: the training log sat 10-20 nats above the bound re-evaluated over
independent draws, and moving only the draw seed moved the fitted model's
predictions. Drawn afresh, the bound is unbiased and noisier, the
predictions move 2.5-5x less with the draw seed, and on the folded
section's doubly stochastic prototype the fresh draws are what find the
better basin. The draws follow a step count on the model, so training in
chunks replays one call. A model saved before keeps its fixed draws (the
class default), so its training replays as it did; a model trained by
quadrature reads no draws and is untouched (`docs/benchmarks/fresh_draws.py`).
* **`inducing.from_cover_tree(data, separation)`: inducing points a least
distance apart** (Terenin et al. 2024). The samples are taken farthest
first until none is `separation` from the points already taken, so no two
points are closer than `separation` and every sample lies within it of a
point -- the conditions under which a sparse GP's matrices stay well
conditioned. Taken that way the points are a cover tree's nested levels,
coarsest first, and `experts` divides them as it divides any set: cores
within the balance, neighbours sharing points, and every expert still the
separation apart; `transform=` measures the separation through a spatial
transform, an anisotropy making it a share of the range in every
direction, and the points come back in the data's own coordinates. These
are the guarantees of the paper's Algorithm 12, reached farthest first --
one pass over the samples per point, where the paper's breadth-first
construction is near-linear -- and without its optional steps (points
averaged between samples, Voronoi rebalancing). On Walker Lake at 105
points the nearest pair sits 20.0 apart against k-means' 12.4, and the
inducing covariance's condition number at a range of 30 is 2.4e3 against
1.0e5; at 389 points the two are alike. The held-out comparison the
roadmap asks for is still to run.
* **Directional data reach a variable named as a string.** `VGPNetwork`
paired the directional measurements with the variables by iterating the
`variables` argument as given, so `variables="Rock"` walked the letters,
found no directional variable called `"R"` and trained on none. It reads
the normalized names now, as a list or the mapping always did.
* **`transform.ProjectionTo1D` points anywhere.** Its `directions` were a
`PositiveParameter` in [0.001, 1], so the line could only point into the
positive orthant -- in 2-D, north-east but never north-west. They are a
signed unit vector now (`UnitColumnNormParameter`, as the dynamic
anisotropies hold their weights), of shape `(n_dim, 1)`: a model saved
with the old projection refuses to open on the shape rather than reading
its log-scale values as directions.
* **A GP node that fails to build leaves its parent as it was.** A `BasicGP`
on a node that hands on no inducing points raised `BrokenPropagationError`
after its parent had already listed it among its children, so a caller who
caught the error kept a parent with a child that did not exist.

## version 0.9.2
* **A parent several nodes share is refreshed and propagated once.** Every
node's `refresh` refreshes its parents and every `propagate` propagates
them, so a node reached along several paths from the leaves -- a hidden
layer two leaf GPs read, a `GPWalk` under three readers -- was refreshed
and propagated once per path, in training and in prediction alike. Within
one pass over a model's leaves (`latent.once_per_pass`, opened by the
model's refresh and by each batch's propagation) each node's `refresh`,
and its `propagate` from given inputs, now run once and hand the same
result to every later caller; the base class installs the guard on every
node class, and outside a pass every call runs as before. On the GeoScape
network of the next entry, where the walk sat under four paths, a step walked
seven times instead of two: with the guard one epoch peaks at 3.7 GB
instead of 8.2 and takes half the time (153 s against 309), and trains to
the same numbers (`test_leaves.py`).
* **A `GPWalk` trains in a fraction of the memory.** Under the expected
kernel each step of the walk kept everything it computed for the backward
pass -- the field's expected kernel and slope at the walkers, and the
walkers' sensitivities to the field, `[slots, n, d, d, m]` -- so a
training step's memory grew by about 4 GB a step on a GeoScape network of
32 experts of ~200 inducing points (17 active on a batch), and its five
steps needed some 26 GB on a 16 GB card. Each step is now recomputed in
the backward pass (`tf.recompute_grad`), storing only what it hands the
next: on that network one epoch peaks at 10.1 GB, where it ran out of
memory, and at `coverage=0.7` at 3.1 GB against 7.6, for about 15% more
time. The arithmetic is unchanged, and training through the recomputed
steps matches training through stored ones on both trainers
(`test_expected_kernel.py`).
* **The expected kernel keeps two arrays for its gradient, not every
component's.** A GP node reading an uncertain input under an exponential
or a Matern kernel averages eight Gaussian components, and automatic
differentiation kept several `[..., n, m, d]` arrays of each until the
backward pass -- whose unrolled loop then rebuilt every component at once.
The sum now has a gradient of its own that keeps the squared offsets and
the variances alone and walks the components one at a time
(`_mixture_sum`); the value and every derivative are the stored ones to
rounding, for every kernel (`test_expected_kernel.py`). The slope a
`GPWalk` reads, and the rational quadratic, whose components move with a
trained parameter, keep automatic differentiation. On the network above,
with three such readers over the walk, one epoch peaks at 8.2 GB instead
of 10.1, and runs 8% faster.

## version 0.9.1
* **A `Concatenate` over a node that hands on no inducing points trains.**
A `Concatenate` whose parent has none to give -- a `Multiply`, a
`ProductOfExperts` -- knew it had none to hand on itself, but its
`refresh` read its parents' anyway and failed on the first training step,
with or without slots (`'NoneType' object is not subscriptable` under
`train_by_expert`). It now stops where `Add` and `LinearCombination`
stop. Found building a GeoScape network with such a leaf; the
batched-experts tests run it through both training paths now.
* **A composition keeps what a mixture of likelihoods adds to a prediction.**
`CompositionalVariable.update` overrides the vector variable's and never
filed the mixture's columns, so a `LikelihoodMixture` over a composition
predicted every part and left out each realization's `population`, the
`responsibilities` and each population's `population_prediction`, without a
word. They are filed as a vector variable files them, each population's
prediction in the part's own unit like the prediction itself: back in
fractions, a population's parts close (`test_likelihood_mixture.py`).
Found running a GeoScape network on the Macpass assays.

## version 0.9.0
* **Deep networks read their inner layers through the expected kernel**
(`GPOptions(propagation="joint")`, the default for a new model). A GP node
whose input is another node's uncertain output now averages its kernel
over that input's distribution, which needs the variance of the
*difference* between two locations' inputs: so every node hands its
children its covariance between the data and the inducing points, and
among the inducing points, along with its variances. Before, each
location's variance travelled alone and widened the child's range by half
of it, which a short-range child barely registers: on a folded synthetic
section a two-layer network's predictive variance was 0.002 of its own
posterior's, training bought a tiny noise with that confidence, and new
drillholes scored -25.4 nats each (calibration 5.3) where the expected
kernel scores -9.0 (1.19) and a flat GP -12.2; beside the coordinates,
-18.9 against -11.1. Gaussian kernel in closed form; the exponential, the
Matérn kernels and the rational quadratic -- scale mixtures of Gaussians --
over a fixed set of components with positive weights, so the inducing
points' matrix stays positive definite: the Matérn family through eight
Gaussians each, fitted once and kept as constants (within 5.1e-4 of the
exponential, 1e-5 of the Matern32 and Matern52, at any range and any
uncertainty), the rational quadratic through 48 that follow its `scale`
(4e-5). On chapter 5's deep model a training iteration costs 0.7 times the
old rule's. A single-layer model is unchanged to the
bit. Design record and measurements: `docs/expected-kernel.md`,
`docs/benchmarks/expected_kernel.py`; the research: Lu & Shafto (2021).
* **A GP at an uncertain input takes the mixture's moments** under the
expected kernel, where its inducing points are certain (a `GaussianInput`
root, through nodes acting row by row): the expected kernel alone averages
the kernel before the posterior is formed and misses that the posterior's
mean moves with the input, overstating the variance by up to 130% on
Walker Lake; Girard's second moment completes it, `var = 1 - tr((K + D)^-1
L) + alphaᵀ L alpha - (l alpha)²` with `L = E[k(x, z) k(x, z)ᵀ]` -- in
closed form for the Gaussian kernel, and for the others over 64 points of
the input (symmetric scrambled Sobol, whitened), since the closed form
pairs a table into 36 arrays of `[n, m, m]`: 100 times a first-moment
training iteration at 100 inducing points and out of 45 GB at 300, where
the quadrature, reading the kernel through plain distances, costs 8 times
(2.1 and 3.6 GB). Experts do not shorten it; `train_by_expert` holds less
of it in memory (1.9 GB at six). Within 1.8% of the
mixture by Monte Carlo in mean and variance at every input variance tried
on Walker Lake; `BasicGP`, `MultiStructureGP` and `AdditiveGP`; deep
networks keep the first moment. Held out, it improves on the first moment
in every case of the `GaussianInput` gate and ties `UncertainInputGP`. An
expert is weighted by the variance its inducing points leave, which is the
variance itself wherever the second moment is not taken.
* **The realizations stay the expected kernel's, and what they leave out
is integrated like noise.** At an uncertain input each realization is
read at the input's mean, so it carries less than the mixture's spread:
the difference, `tr((R Rᵀ + alpha alphaᵀ)(L - l lᵀ))`, travels beside the
realizations as a latent jitter (`predict` returns it on its tuple; the
nodes acting linearly carry it), and a continuous likelihood integrates it
beside its noise -- the reported value over eight Gauss-Hermite nodes of
it, a measurement sample drawing it. Through a bending warping the
prediction comes within 1% of realizations at drawn inputs (20 to 26%
without), and the 5% and 95% quantiles of a measurement within 4 to 5% of
the interval's width (27 to 32% without). Categorical probabilities come
from the moments and hold it already. Without input variance nothing is
passed and nothing changes.
* **`AdditiveGP` reads a distance as a distance**: its covariance handed the
kernel the signed difference in each dimension, which the Matérn kernels
read as a growing exponential on one side; the Gaussian, exponential and
spherical kernels square or root it and are unchanged to the bit.
* **`UncertainInputGP` is deprecated** (a `FutureWarning` at construction)
and will be removed in the breaking version: `BasicGP` takes the
mixture's moments under the expected kernel.
* **Saved models keep the rule they were trained with.** An older save
opens with `propagation="marginal"` and `expert_propagation="consensus"`,
under which the code is the old code -- a deep network, three experts,
training by expert and a tree of `Add`, `Linear`, `SelectInput` and
`Scale` reproduce 0.8.8 bit for bit. `GPOptions(propagation="marginal")`
keeps the old rule for a new model.
* **`expert_propagation="independent"` is the default** for a new model:
the expected kernel chains each expert to its parent's same expert, and is
refused with the consensus.
* **Under the expected kernel, refused at construction**: `Spherical` and
`Cubic` on an uncertain input (they are no mixtures of Gaussians: a
spherical Gram matrix in six dimensions has a negative eigenvalue), so
chapter 5's deep model takes a `Matern32`; the same in a `GPWalk`'s
field, which the walk reads at uncertain positions; `Cosine` in any GP node;
`UncertainInputGP` on a GP or read by one; `RadialTrend` on an uncertain
input; a GP node on a `GradientConstrainedInput`. Each is refused when the
model is built, never when a node is, so a save naming one still opens.
* **`GPWalk` walks one random field** under the expected kernel: points
carry their covariance with each other along the walk, the field is read
with the uncertainty accumulated so far (an uncertain walker slows down),
the field's variance its inducing points leave unexplained moves each point
on its own (so far from the data a walk is uncertain), and each realization
walks a realization of the field, the field's slope read in closed form.
The walk adds no KL of its own: the field's prices the deformation. **Build
the GP that reads the walk with `isotropic=True`** (documented, not
enforced): a range per dimension in the reader is a second description of
the anisotropy the walk already bends, and training settled that trade on
a stretched reader over a near-certain walk (calibration 1.97 to 2.74 on
the folded section's three seeds). With an isotropic reader the walk
network scores -6.1 a new hole on average over three seeds against -31.7
under the old rule (a VGP -12.2), its intervals erring wide where they err
(calibration 0.45-1.14); the anisotropy the model starts from belongs in
the input's transform. Chapters 16 and 17 build their readers that way.
Measured and dropped on the way: a displacement term (-10.7, calibration
up to 2.24), a proper prior through the field's fixed scale (no scale
works on every seed), a stronger prior on the reader's ranges (no effect
once it is isotropic), an uncertain `amp` (its uncertainty collapsed), and
the reader's ranges held where they start (-5.0, but a fixed scale the user
did not choose). The marginal rule's displacement term and `precision` are
ignored and deprecated. Without the unexplained variance chapter 16's rock model put a
confident region over unsampled ground. Fixed draws of the field walked
exactly were measured as an alternative and dropped: no better, at 3 to 6
times the cost.
* **Chapter 17 trains as a tested notebook does and predicts on a refined
block set.** The training points are converted at 1 m (5,606, where 2 m
gave 2,811), the stationary model takes 1000 full iterations at 2e-2 and
the deep one minibatches of 500 rows, 20 epochs at 5e-2 then 60 at 1e-2;
both predict into a `BlockSet3D` cut by `models.refine` and contour it.
At 2 m the deep vein came out in patches whatever the schedule; at 1 m it
is a coherent sheet with either reader. The deep model is reseeded before
it is built, since drawn after the stationary model it settled on a
fragmented vein, and the chapter says so.
* **`propagate` returns a `_Moments`**, which still unpacks as the
`(mean, variance)` pair and carries the experts' chains beside it; GP
nodes keep `inducing_points_covariance` beside the variance.

## version 0.8.8
* **`inducing.from_hull(data, step, distance)`: a lattice kept where the
data reach.** The regular lattice of `from_grid`, grown by `distance`
beyond the data's box, keeps every node inside the data's convex hull and,
outside it, the nodes within `distance` of a sample -- an even backbone
over the survey and a margin around it, without the empty corners of the
box. Data that enclose no volume, a section in space, keep the nodes near
them.
* **`inducing.experts` makes compact experts that borrow from their
neighbours** (roadmap). Clusters were k-means capped at n/k, filled one
point at a time, so the nearby clusters filled first and the last points
went to whichever cluster still had room, however far; and each borrowed
the points nearest its centre in its own Mahalanobis metric, which along a
drillhole reached past its neighbours down the hole. Now the k-means
assignment is solved for all the points at once with every cluster's size
bounded -- within `balance` of n/k, 10% by default, a new argument; zero
for equal sizes -- as a transport problem over each point's 8 nearest
centres (the full one where that has no solution), so clusters trade
points for compactness; and an expert borrows up to `overlap` of its own
count, rounded up, evenly from its neighbours -- the clusters some member
of it faces as its nearest point outside it -- one point from each a
round, that neighbour's nearest to its own members. Borrowing by nearness
alone took every point from the one or two nearest: on drillholes in 20
experts, 28 of 44 touching pairs shared nothing at the default overlap and
17 at 0.2; borrowing evenly, 12 of 43 at 0.1, where an expert of 25 points
borrows 3 against up to six neighbours, and none at 0.2. On Tom East's
assayed holes at 20 experts the worst core
member sits 2.2 median radii from its centre instead of 6.2, the most
isolated 2.9 core spacings from its nearest fellow instead of 21.8, and a
borrowed point's median gap is about one spacing instead of 2.1
(`docs/benchmarks/expert_overlap.py`, which keeps the old algorithm and
two other candidates); a held-out rock model scored better at 5 experts
and worse at 20, so geometry decided. 6000 points in 64 experts take
about 10 s. Rebuilt models divide their points differently; saved ones
keep theirs.
* **Prediction by expert drew other realizations where experts differ in
size.** The slots drew one array of normals at the padded size for every
expert, where `simulate` draws each expert's at its own size; a draw
fills its array in order, so past the first output a smaller expert's
numbers were others, and a GP of two outputs under a node predicted by
expert as far as 1.8 from the model's realizations, its moments agreeing.
Equal experts hid it; the bounded sizes above showed it. The slots now
gather each expert's own draw.

## version 0.8.7
* **Training and predicting a product of experts an expert at a time:
`VGPNetwork.train_by_expert`, `predict_by_expert` and `expert_weights`**
(roadmap, batched experts). A model divided among many experts computed
every expert on every batch, so memory grew with their number.
`expert_weights` gives each location's weight for each expert, as the
prediction blends them, from one sweep an expert at a time. Training by
expert assigns every data row to one expert each epoch, drawn from the
row's own weights, splits each expert's rows into batches of about
N / (J x `visits`) -- a crowded expert taking more of them -- and computes
on a batch only the experts holding `coverage` of the weight it carries;
each of them steps on the batch's sum, its KL shared among the batches it
is active on by the weight it carries in each, so an epoch's batches add
up to the bound. Every expert keeps an optimizer state of its own, the
parameters the experts share step once an epoch on the gradients summed
over it (`global_update`), and one traced step serves every set of active
experts, computed in as many padded slots as the widest set holds
(`slots`). Sampling each expert's batch with replacement and a partition
of the rows among the experts remain options (`sampling`, `quotas`,
`stepping`); the assignment beat the partition and, over three seeds,
matched or beat sampling with replacement.
`predict_by_expert` predicts each location with its own experts, grouped
and packed into slots, and agrees with `predict` to 1e-7 when every
expert is in the slots. Against `train_svi` at the same expert count
(`experiments/batched_experts`, three seeds): on a synthetic field with
64 experts, rmse 0.088-0.094 against 0.085-0.091 but CRPS 0.125-0.126
against 0.134-0.136, in about the same time and a third of the device
memory (about 380 MB against 1100); on a deposit's rock types with 40
experts (a local benchmark, the data not ours to publish), AUC 0.855-0.857
against 0.817-0.818 and Brier 0.099-0.100 against 0.120-0.122, in 310 s
against 450-560 and half the memory. Progress and cancelling as
`train_svi` has them, and `options.training_tolerance` ends training once
the epochs' bound settles. `cross_validate(method="by_expert",
expert_options=...)` refits each fold this way and `refine(...,
by_expert=True, expert_options=...)` predicts each pass so.
* **Every latent node trains and predicts by expert but five**:
`MultiStructureGP`, `GaussianInput`, `Linear`, `SelectInput`, `GPWalk`,
`Bias`, `Scale`, `Add`, `LinearCombination` and `Concatenate` below or
above the GP nodes, `Multiply`, `ProductOfExperts` and `Exponentiation`
above them, and several inputs -- a list of leaves, or a `Stack` joining
trees -- each input with experts of its own. Refused, with a message:
`AdditiveGP`, `UncertainInputGP`, `GradientConstrainedInput` (and so
directional data), `RadialTrend` and `GaussianMixture`. A deep GP whose
input concatenates the coordinates stays local, so its experts can be
trained one at a time; one fed by a GP alone spreads every expert over the
field.
* **Realizations stored as float32, every array byte-shuffled before
zstd** (GeoScape's item 40). A project's disk is mostly realizations, and
float64 left zstd little to find. Realizations are now stored as float32
by default -- `geoml.set_realization_dtype("float64")` keeps the old width,
and a store keeps the type it was made with -- in memory and on disk alike,
so a container reads the same numbers before and after a save. The model
still computes in float64: every read of a float32 store widens it back
(`ArrayStore.__getitem__`, `__array__`, `as_dask`), so the Cholesky
factors, the reductions and every figure see float64, while a store's
`dtype` reports what it holds, so subsets, copies and blanks made from it
stay float32. The prediction, its variances and every other column stay
float64. Every numeric array wider than a byte is written `bytes`, then
`numcodecs.shuffle` at the element's width, then `zstd` -- a codec of its
own, not Blosc, which a browser would need a dependency to read; stores
written before open as they were. Measured on a 908 000-block model's
realizations (`docs/benchmarks/realization_codecs.py`, three variables of
25 realizations): 0.39 of 0.8.6's bytes on disk, the shuffle alone 0.85,
writes and reads as fast, and the largest change float32 makes 1.2e-6 of
the spread between realizations. `get_simulations` counts a float32 store
at the float64 it is read as. Two seed gates of `predict_node` store
float64, since they check the draws to 1e-10 rather than the storage.

## version 0.8.6
* **`likelihood.LikelihoodMixture`: a mixture of whole likelihoods**
(roadmap item on mixing densities). Every measurement comes from one of
several populations, each with its own latent columns, family, noise and
warping, so two populations may differ in skew as well as in location and
may cross anywhere -- the overlapping mixture of GPs of Lázaro-Gredilla et
al. (2012). Not today's `Mixture`, which keeps its name and mixes noise
widths around one latent value. The bound per row is the log of the
populations' densities in data space, each with its own warping's
Jacobian, weighted by the shares. The shares are `"fixed"`, one per
population trained over the model, or `"latent"`, the softmax of one more
latent column per population, scaled by a trained `amplitude` and moved
by a trained `bias` per population -- what the shares return to away from
the data -- so they change from place to place; their columns are best a
GP of their own, which a categorical likelihood on a logged domain may
also read. `initialize` starts the populations apart: the rows clustered
through a per-column Yeo-Johnson transform (normal scores tied at the
median and the clustering broke the tie differently from run to run),
each warping started on its group, the shares on the groups' sizes.
Realization `s` holds one interleaved point and takes, at each location,
the population whose interval of its own cumulative shares holds it, so
the plain ensemble is the mixture and every reader of realizations --
quantiles, cut-off shares, blocks, measurement samples,
cross-validation -- needs nothing new. A prediction writes the expected
shares under `responsibilities/<k>`, each population's prediction under
`population_prediction/<k>`, and, at point support, each realization's
population under `<variable>/population/<i>` (small integers, -1 where
missing; absent where no mixture models the variable). Gates
(`docs/benchmarks/gaussian_mixture_gates.py likelihood latent`): two
regimes split at a boundary, rmse 0.146 and CRPS 0.031 against one GP's
0.192 and 0.078; two crossing curves, bimodal everywhere they are apart,
97.5% of samples given to the population running along their own curve;
two populations of different skew, separate warpings beating one shared.
On a deposit's Ag, Pb and Zn (a local benchmark, the data not ours to
publish), out of fold by hole, every mixture beat the recommended vector
chain on every metal, and shares learned from the metals alone found the
logged ore between holes better than a rock-type likelihood trained on it.
* **The realizations a variable holds are declared** (`_TreeNode
._REALIZATION_STORES`, `realization_stores()`): carrying, subsetting,
Zarr both ways, the export, the path and the realization walk loop over
them, where each named `simulations`. A variable's population store rides
every one of them.
* **`CategoricalGaussianIndicator(n, bias=True)`: a trained bias per
category.** Away from the data a category's latent value returns to zero
and every category is as likely as the next; with the bias each latent
value is shifted by a trained constant before the bound, the
probabilities and the realizations read it, so the categories return to
the proportions the data support -- a mesh set's `"largest"` winner
follows it too. `HierarchicalGaussianIndicator` inherits it. Off by
default: a saved model stores its parameters by position, and one more on
every indicator would refuse every model saved before.
* **The model diagram draws a mixture's populations**, one warping chain
each from the leaf to the one variable, a warping they share drawn once;
**`transformed_pairs` refuses a mixture**, which has no one warped space,
and the `warped_*` metadata a prediction writes skips it.

## version 0.8.5
* **A block is split where the prediction crosses a cut-off, not wherever
some realization does** (roadmap). `divided` judged every realization on
its own and `needs_splitting` cut a block when more than `tolerance` of them
straddled a cut-off; where the data do not reach, every realization is as
rough as the prior and crosses somewhere inside most blocks, so empty
ground was refined as hard as the contacts. `likelihood._divided` now
averages the realizations sub-block by sub-block first -- the prediction at
sub-block support, the field a contour is drawn on -- and `divided` is 1
where those straddle the cut-off, 0 where not (catalogue role `value` on
`flag`). The categorical likelihoods already worked this way. `tolerance`
on `refine` and `needs_splitting` has nothing left to decide: deprecated,
a `FutureWarning` when passed, removed later; a store written before holds
a share, read as a majority. Measured on the new gate's case
(`docs/benchmarks/refine_on_the_mean.py`): 2633 blocks against 582, the
half with no data kept at its 32 coarse blocks instead of cut into 1439,
and the volume on the wrong side of the cut-off against a 5 m grid 625 m3
against 500. One refinement test trained its model four iterations and
passed only because the old criterion refined noise; it trains to 60 now.
* **`VGPNetwork.predict_node(node, container)`: what a node inside the
tree says, written into a container** (roadmap). The model's prediction
stopped at any node above the input -- where a `GPWalk` moved the
coordinates, what a shared parent says, what a trend adds -- batched,
refreshed and resumable as `predict` is (`n_sim=None`, `where=`, progress,
cancel, `unpredicted()`). It writes a new **`LatentVariable`**: one part
per output of the node (`labels=`, numbered by default), each holding
`latent_mean`, `latent_variance` and the realizations, on the latent scale,
with no measurements, likelihood or back-transform; saved, subsetted and
read by path like any variable, and refused as a model's training target.
Realization s of a node is the one realization s of the first leaf above
it was built from: the seed shifts `Add`, `LinearCombination`, `Multiply`
and `ProductOfExperts` give their parents (declared as
`_SHIFTS_PARENT_SEEDS`) are replayed along the path, so the parts of an
`Add` sum to the leaf to 1e-10, where without the replay they missed by
4.5. Point support only: block models are refused, a block's value being
an average a likelihood takes. The catalogue lists `workflow.predict.node`
and the `latent` variable type; chapter 17 gains a section on where the
walk moves the ground. A store holding one opens in 0.8.5 and later.
* **Fixed: a `RadialTrend` under an operation failed to train.** It passed
on its parent's inducing-point variance -- as wide as the coordinates --
beside inducing points of its own size, so an `Add` of a `RadialTrend` and
a GP node on a 3-D input could not stack the two variances (`Dimension 1
in both shapes must be equal, but are 1 and 3`). The variance is now zero
at the node's own size. A new catalogue test refreshes every node that
passes inducing points on and checks both are one column per output.

## version 0.8.4
GeoScape's items 37 and 38:

* **A container opens read-only**: `open(path, mode="r")` on `PointData` and
every container that inherits it -- grids, block sets, meshes. A prediction
into a stored variable, or any other write into the store's arrays, is
refused with a `ValueError` saying to open with `mode="r+"` or to write the
container elsewhere with `to_zarr`; a variable or metadata column added in
memory stays in memory. `"r+"` stays the default. A program handing its
stores to a script that only reads them need no longer copy them first.
* **`GPOptions.expert_propagation`'s docstring says what one layer is**
(item 37): an operation over GP nodes, `Add` or `LinearCombination`, is
still one, and the rule changes neither its answer nor its time. Measured
on Walker Lake at 3 and 20 experts, the same log and the same means to the
bit under both rules.

## version 0.8.3
GeoScape's items 34 to 36:

* **Fixed: a container opened from its store refused a boolean mask of
rows.** Zarr takes a mask only of the array's whole shape, so a mask of
rows on a 2-D store -- coordinates, simulations -- raised
`VindexInvalidSelectionError`, and with it every subset of an opened
container by mask and `cross_validate` on a model reopened with
`VGPNetwork.open`, which builds its out-of-fold container that way
(GeoScape's item 34, seen since 0.7.0). `ArrayStore` hands zarr the rows a
mask keeps, reading and writing. Two tests: a mask read and written on a
Zarr store as on NumPy, and a reopened model cross-validating to the bit
what the original does, the seed set before each -- the fresh variational
state is drawn from the package generator, so two runs in a row differ by
design.
* **`spatial_k_fold` in the catalogue's workflow**, as `fit.folds`, beside
`validate` (item 35).
* **`BlockSet3D.split`, `crossed_by` and `unbalanced` in the catalogue**, under
the methods of `BlockSet3D` and `RotatedBlockSet3D` (item 36). Declared for
the class (`CLASS_METHODS`) rather than by name, since `Mesh3D` has a
`split` of its own that separates a mesh's pieces; `crossed_by`'s mesh is
annotated, and typed `data:Mesh3D`.

Also:

* **Fixed: `BoundingBox.center` was half the extent**, `(max - min) / 2`,
not the midpoint of the corners (roadmap). Nothing in geoML read it.

## version 0.8.2
The package skill, kept true (roadmap item "Keep the package skill true at
every release"):

* **`python -m geoml.catalogue --show NAME`** describes one class, container
or function of the installed geoML, found by short or dotted name; a short
name that means two things (`Gaussian`) lists the dotted candidates and
exits 1. `--list` names the categories, `--list CATEGORY` their entries with
the internal ones left out, and `--json` gives either as JSON. Writing the
whole catalogue is unchanged.
* **The package skill is rewritten and renamed `geoml`**
(`plugins/geoml/skills/geoml/`; invoked as `/geoml:geoml`). It carries
prose only for what the catalogue cannot say -- the object model, the
workflow, the measured recommendations, the gotchas -- and sends the agent
to the catalogue for arguments. It no longer names the shims removed in
0.7.0 or the `Spline` chains the parametric links replaced, and it names
no internal class and no experimental one without saying so.
* **The manual replaces the notebooks** as the skill's worked examples:
`plugins/geoml/sync.py` copies the seventeen chapters, which
`test_manual.py` runs at every release, into `references/manual/`, their
figure links pointed at the documentation site. The eight notebooks, which
predated the path notation and which nothing tested, are gone.
* **Two tests**: `test_skill.py` (structural) resolves every name the skill
mentions against the package and the catalogue, and holds its version line
to the package's; `test_skill_release.py` (release) runs the skill's Python
blocks and fails if the manual's copy is not what a sync would write. Run
against the 0.8.1 skill, the first found 11 names that no longer resolve,
4 internal and 5 experimental ones unflagged.
* **The research skill** outside the repository is renamed `geoml-research`
and points to the package skill instead of describing the package itself.
* **The release run**: the full suite, 2130 tests, and every chapter of the
manual, through the runner in 19 minutes on 12 CPUs; every figure came back
as committed.

## version 0.8.1
* **Fixed: a mesh-set test failed on CI's full job at the v0.8.0 tag.**
`test_a_set_says_when_memory_leaves_it_fewer_workers` stubbed the memory
down to one worker and expected the warning that says so. Since 0.8.0 the
full job runs through `run_parallel.py`, two processes on a four-CPU
runner, each pinned to one core, and the worker pools count only the cores
a process may use: a pool of one on one core is not fewer than the CPUs,
so nothing warned. The test stubs the CPU count as well now. No package
code changed.
* **The release run**: `test_meshsets.py` pinned to one core, as CI runs
it, and CI's full job on the tag; the whole suite passed locally at 0.8.0
on the same code.

## version 0.8.0
Behaviour that changes, first:

* **`predict` refuses a number of realizations the target does not hold.**
Predicting some locations (`where=`) writes into the realizations the
others keep, so the count must agree: a different `n_sim` raises a
`ValueError` naming both before any batch runs. It used to fail part way
through a batch, or, asked for one realization, copy it into every stored
column without a word. `n_sim` now defaults to `None`, which takes the
number the target holds, or 20 where it holds none -- so a resumed or
partial prediction need not repeat the count. `refine` has the same
default. Predicting everything again may still change the count.
* **`combine(tolerance=)` merges by distance.** A point is kept unless one
kept before it lies closer than the tolerance, as the docstring always
said. It used to snap every point to a grid of the tolerance and keep one
per cell, so two points closer than the tolerance either side of a cell
boundary both stayed and two up to `tolerance * sqrt(d)` apart in one cell
merged. Scripts calling it with a tolerance get different inducing points.
* **A categorical variable's columns share one order of labels.**
`measurements_a` and `measurements_b` sorted their own labels, so a class
had one code in `predicted` and another in each measurement column; they
are coded against the variable's `labels` now, anything measured outside
them appended after. Every reader decodes through the column's own label
list, so stores written before read the same.
* **`predict` into measured data writes two metadata columns per
component.** `pit_<variable>[_<component>]`, where each measurement falls in
the predictive distribution of a measurement, and `warped_<variable>_<i>`,
the measurements through the likelihood's warping: what the accuracy plot
and the transformed pairs need, readable from a store without the model
(GeoScape's item 16). The same pass as `cross_validate`'s PITs, and the
same names. A container with no measurements, and a block model, gets
neither.
* **A constructor value outside its parameter's bounds warns.** It was
clipped silently, so an `Anisotropy3D(dip=120)` trained at 90 with nothing
said; the warning names the class, the argument, the bounds and the value
kept. Angles wrap as before and say nothing.
* **`assign_from_surface(uncovered=)` defaults to `None`**, standing for
`numpy.nan` as before -- a catalogue cannot write a NaN down.
* **A leaf that is not Gaussian trains on its realizations.** Every latent
node says whether its output is Gaussian (`gaussian`): `Multiply`,
`Exponentiation` and the new `GaussianMixture` are not, and a node that
combines its parents linearly is Gaussian only if they all are. The
training quadrature reads a leaf's mean and variance as a Gaussian's, so a
continuous likelihood above a leaf that is not now takes the expectation
over the `training_samples` realizations instead. A model whose leaf is a
product or an exponential trains differently; saved ones load and predict
as before. A likelihood with no samples branch (`Bernoulli`, the
categorical indicators, `GradientIndicator`) keeps the quadrature and
warns.

The catalogue, format 2 (GeoScape's items 18-23, 27, 29-33):

* **A `description` on every entry**: the docstring's prose between its
summary and its first section, and forty docstrings written so that every
class, container and function offered has one.
* **Every bound a constructor clips to is a constraint**: the
anisotropies' ranges and factors, `dip` and `rake`, `Isotropic`'s range,
`Bernoulli.shift`, the warpings' held-in-place scales and locations. A test
holds each declaration to the parameter the constructor builds, so the two
cannot drift; the docstrings that said "[0,1)" say the bounds the code
holds. A range's bounds are replaced by ones read off the inducing points
once the transform is given to an input, and its note says so.
* **What a network should not take says so**: `network: false` on the
`Constant` and `Cosine` kernels (a rank-one matrix; no covariance in two or
three dimensions), `ProjectionTo1D` and `RandomProjections` experimental,
the four `Multivariate*` likelihoods internal -- kept for the saves that
name them, the univariate forms taking any width.
* **`Spline` is public.** Its `backbone` default stays `"cubic"`, since a
save records only the arguments passed and would replay a new default as
a different model; a new network passes `backbone="rq"`.
* **`PCA` and `RobustPCA` say their width out**: `n_components`, with a
`fallback` to `n_dim` where it is null, in place of `custom`.
* **`contour_rule`** on `CategoricalGaussianIndicator` (`largest`) and
`HierarchicalGaussianIndicator` (`priority`): how `MeshSet(rule=)` must read
their realizations, which the container does not record.
* **A `containers` section**: every container a script builds or predicts
into, with its constructor, `from_data`, `assign_from_surface` and
`assign_from_solid` where it has them, and whether a model predicts into it
-- a mesh does, at its vertices. Every public container is listed or left
out with a reason, and a test builds each one and predicts into it.
* **Each variable type's columns**, with a role (`measurement`, `value`,
`uncertainty`, `weight`) and a scale (`unit`, `unit_squared`, `latent`,
`latent_squared`, `unit_interval`, `log_odds`, `classes`, `flag`,
`ordinal`, `dimensionless`), and the columns of its parts. Declared beside
`_ZARR_ATTRS` on each class; a column without one fails a test.
* **`gaussian` on every latent node**: `true`, `false` or `"parents"`, read
off the class, so an editor can tell which leaves train on realizations.
* **`parents` is a list of slots on every node**, one per constructor
parameter taking parents, each with its `param`, `min` and `max`, and empty
for an input. A slot may say the `size` its parent must have, and a
`common` size rule may name the slot it reads (`param`): `GaussianMixture`,
whose parents come in two kinds, is the one node using either.

New:

* **`latent.GaussianMixture(weights, components)`** (internal in the catalogue,
roadmap item L): the components blended by the softmax of the weights,
scaled by a trained `amplitude`, realization by realization; the weights'
latent variables are taken in the components' order. Its moments come
from 64 fixed Sobol points over the weights, and nothing that needs
inducing points sits above it. On two sinusoids in opposite phase either
side of a boundary it beats one GP against the truth (RMSE 0.161 against
0.192, CRPS 0.043 against 0.078) and switches 0.2 before the boundary --
once the components are smoother than the jump; given the one GP's own
flexibility, one component fits everything and the weights never switch.
The deep GP of chapter 5 follows the jump as closely (RMSE 0.151) but
overshoots it inside too narrow a band (CRPS 0.049), so the mixture's gain
over it is calibration. Where the two curves cross throughout it blends them rather than finding
two modes (`docs/benchmarks/gaussian_mixture_gates.py`, which also draws
the first gate).

* **`predict(where="column")`** takes a boolean metadata column's name, as
`refine` does, through one resolver.
* **`as_point_data(contacts=True)`**: every categorical column a rock type
variable, and a point at every depth where a logged class changes between
touching intervals of a hole, carrying every categorical column above and
below it, no continuous value, a `LENGTH` of zero and the boundary as its
`DEPTH`. A change to or from an unlogged stretch or a gap is no contact.
The points run down each hole (GeoScape's item 17).
* **`measurement_batches(where=)`**, for the locations to ask about.

Fixed:

* **`BlockSet3D.unpredicted()` read a fully predicted set as unpredicted
throughout.** 0.7.0 made it the union of the blocks the last split made and
the missing values, and the split flags are never cleared, so a new set
stayed flagged whatever was predicted into it. It reads the missing values
once the set holds a variable, and the flags only before.
* **`cross_validate` scored a composition declared in units against
fractions.** The truth came through `get_measurements`, the model's door,
which hands the parts over as fractions of the whole, and the samples in
the parts' own units: a composition in percent was scored against numbers a
hundred times too small, every PIT 0. The truth is read in the variable's
units now, by the same helper the new PIT columns use.

Tests:

* **`test_gaussian_mixture.py`**: the refusals, the moments against brute
force over the parents' marginals, nothing drawn on the moment path, batch
invariance, the samples branch taken exactly where a leaf is not Gaussian,
the warning, save and load, and the split gate. `test_catalogue.py` holds
every node to its declared `gaussian`.
* **`python geoml/test/run_parallel.py` runs the full suite** one process per
file, several at a time, on half the CPUs by default, each process pinned to
cores of its own, lowered in priority, with the GPU hidden. `test_manual.py`
is one test per chapter, so its slowest chapter rather than all seventeen
sets the wall time. CI's full job uses the runner two at a time. The worker
pools of mesh sets and mesh distance queries count the CPUs a process may
use, not the machine's (`_usable_cpus`): a first version of the runner, whose
processes forked pools sized to all 32 threads and each took the display's
GPU, froze the desktop.
* **The flow's log-determinant test solves once**, every finite-difference
bump in one batch, instead of 36 times: 271 s to 135 s.

Not a bug: GeoScape's item 26, `Grid3D.from_bounding_box` passing only the
first axis. A box keeps its corners as `(1, n_dim)` rows, so the first row
is the whole corner; a test pins it on both grids.

## version 0.7.0
* **The catalogue.** `geoml.catalogue` describes every class and function a
model or a script may use as JSON, for programs that build geoML models
without reading its code, GeoScape's network editor first: `build()`,
`dumps()`, and `python -m geoml.catalogue [path]`. Each entry is keyed by
the dotted path a saved model records. Signatures, defaults, descriptions
and, where the module has annotations, types come from the code; the rest
every public class of `latent.network`, `latent.fourier`, `kernels`,
`transform`, `warping` and `likelihood` declares in a `_catalogue`
attribute, assigned where its module ends: its category, its parents, how
its size follows from its arguments, whether inducing points pass through
it and whether it needs them, how it chains, which variable types a
likelihood accepts, and whether it is public, experimental or internal. The
format is GeoScape's `docs/geoml-catalogue.md`, revised with four
amendments and a `nullable` field. `test_catalogue.py`, 238 tests: a public
class without its own declaration fails, and every declaration is built
against its class: each node at two sizes on stand-in parents, inducing
points passed on or refused, every transform and warping at the widths it
declares, every declared likelihood pairing trained a step, every class
that can be offered sent through persistence and back, and the same bytes
from two processes under different hash seeds. Design record
`docs/catalogue.md`, reference page `catalogue.md`. Its `workflow` map
gained a `progress` step and a `resume` entry alongside the two items
below, so a program reading the catalogue finds those calls rather than
having to be told about them.
* **What a long call is doing, and how to stop it.** `geoml.progress(callback)`
is a context manager: every long call made inside it reports one
`Progress(task, done, total, unit, bound, within)` per unit finished --
`train_full` per iteration and `train_svi` per batch with the bound,
`predict` per batch, `refine` per pass, `cross_validate` per fold, a mesh
set per prediction body and per realization -- and the callback raising is
how the caller cancels. It rides a context variable rather than an
argument, because the calls nest and threading one down `refine` into
`predict` into the likelihood would put it in a dozen signatures to serve
one purpose; `within` names the enclosing tasks, so a refinement's
predictions can be told from a bare one. `done` counts what a cancel would
leave, never what is being attempted, which is the whole value of the
number. Logging was rejected for the cancel's sake: `Handler.handleError`
swallows a handler's exception, so it could never travel back. Until now
GeoScape parsed the `\r` lines of standard output and trained in chunks to
stay responsive; printing is unchanged.
* **A cancelled prediction can be finished, and `unpredicted()` is on every
container.** A location's values do not depend on what else is in its
batch, so the batches that landed are exactly as they would have been:
`predict(where=target.unpredicted())` completes the rest and gives, to the
last bit, what predicting the lot would have given -- the gate in
`test_progress.py`. The answer is read off the missing values rather than
remembered from a call, so it survives a store, a subset, a carry. Each
variable class declares the column that marks it, since not every kind has
a `prediction`: a rock type has an `entropy`, a vector variable an
`uncertainty`, and reading the wrong one would call a predicted location
unpredicted for ever. A block model's `unpredicted()` now unions the
blocks its last split made with the ones whose values are missing; the two
agree right after a split and differ only where a prediction stopped part
way.
* **A mesh set opens before its build has finished.** The description went
into the store once, at the end, so a contour cancelled or killed after
hours left nothing readable, however many realizations it had made --
`open` raised a bare `KeyError`. It goes in before the first realization
now and is rewritten after each one, naming only the rows actually filled,
and `open` reads a partial store, warns, and reports `complete`. The store
format is 2; format 1 is still read, having always been a finished set.
* **Chunks that split the realization axis.** A simulations store was
chunked by location alone, so a chunk held every realization of a band of
rows and reading ONE of them read them all: `simulation(i)` on a
`(5 000 000, 100)` store walked 4 GB to hand back 40 MB. Past 32
realizations the trailing axis is split too, ten to a chunk. Measured cold
on a `(2 000 000, 100)` store at 100, 25 and 10 columns a chunk: one
realization 0.76, 0.13 and 0.06 s -- and the reductions no worse for it, a
quantile pass 1.34, 1.09 and 1.26 s and a pass in row bands 2.53, 1.19 and
1.07 s, ten columns a chunk being ten times the rows and so fewer, longer
reads. A band still holds whole rows; `row_quantiles` and `row_cdf` gather
the realization axis first, one pass over the same bytes, a block of a
column-chunked array holding part of a row and a quantile over part of a
row being no quantile. A store written earlier keeps its chunks.
`docs/benchmarks/realization_chunks.py`.
* **Fixed: a model with a `RobustPCA` in its chain started somewhere else in
every process.** `set_seed` is the one knob, and every data-dependent start
draws from the package generator -- except FastMCD, behind `RobustPCA`,
which was left to take its starting subsets from NumPy's global state, where
no seed reaches. Chapter 16's model began from one of two robust
covariances, by process: its held-out scores moved in the third decimal and
its figures by up to a fifth of their pixels, run to run, on one checkout.
It is seeded from the package generator now, as `Rotation`'s FastICA has
been since 0.6.8, and four processes build that model to the same bits and
train it to the same bound. Two orders that changed with the process went
with it, neither of which had moved a number but both of which could: a
tree's nodes came back in the order a set of them iterated
(`_Operation.get_unique_parents`), which is the order `VGPNetwork._nodes`
sums the KL in, and the trainable variables likewise
(`get_unfixed_variables`); both keep the order they were built in. And the
contract is written down at last -- `docs/source/reference/reproducibility.md`
says what comes back the same, what does not, and what to check when two
runs of one script disagree. Five tests in `test_seed.py`, the last of them
training and predicting in another process and comparing every number. The
chapter itself is the proof: re-run on the fix it reproduces all six of its
committed figures byte for byte.
* **Fixed on the way, each a claim the catalogue could not have made
truthfully.** `Identity()` and `Periodic()` given explicitly could not be
saved: neither they nor their base define an initializer, so they recorded
no arguments; `Parametric` now wraps an inherited initializer nothing had
wrapped. `BasicInput`, `kernels.Covariance` and `kernels.Linear` defaulted
to one `Identity()` built at import and shared by every instance; they take
`transform=None` and build their own, and a save that left the argument out
replays as before. `Concatenate` said it passed inducing points on without
asking its parents, so a GP on a `Concatenate` of a `Multiply` was built and
failed at its first refresh; it asks them now, as `Add` does, and the GP is
refused where it is built. An operation given no parents failed with an
`IndexError`, `GPWalk` on anything but a GP with an `AttributeError`, and
`MultiStructureGP` took a single structure; all three refuse with a
message. `warping.__all__` lacked the four parametric links and
`kernels.__all__` `Covariance` and `RationalQuadratic`; `GPOptions` has an
annotated constructor, and `Sum` and `Product` no longer call their
covariances kernels. Six tests in `test_latent_names.py` and
`test_model_persistence.py`.
* **The 0.6.0 shims are gone**, as their warning promised since 0.6.4:
`geoml.drillhole`, `geometry`, `graphviz`, `inducing`, `interpolation`,
`plotly`, `probability`, `pyvista`, `random` and `tftools`, with the lazy
`__getattr__` that resolved them. Import `geoml.data.drillhole`,
`geoml.math.geometry`, `geoml.viz.graphviz`, `geoml.data.inducing`,
`geoml.math.interpolate`, `geoml.viz.plotly`, `geoml.stats.probability`,
`geoml.viz.pyvista`, `geoml.stats.random`, and `geoml.math.tf` or
`geoml.math.linalg`. No saved model can name one: a store records the path
of a `Parametric` or options class only, and none of the ten modules ever
defined one -- every such class lives in `kernels`, `latent.network`,
`likelihood`, `models`, `transform` or `warping`, which stay where they are.
`test_removed_paths.py` pins both halves. Three docstrings still pointed at
an old path, and so did the plugin's implicit-modelling notebook.
* **The release run**: the full suite, 1923 tests, and every chapter of the
manual. Every chapter's figures came back as committed but chapter 17's
two, which differ from their committed figures as at 0.6.12 and 0.6.13;
three runs of this code agree with each other to the byte, so the
difference is a number a release moved rather than a nondeterminism, and
the figures are committed anew. Chapter 16 reproduced its own, as it now
does in any process.

## version 0.6.13
* **Fixed: writing an opened container back to its own store destroyed
it.** `open` leaves the arrays on disk, and `to_zarr` onto the same path
emptied the store before streaming them back: every measurement and every
coordinate of a 50-point store came back NaN, and nothing was raised. A
model loaded from a store and saved over it (`VGPNetwork.open(p)` then
`save(p)`) did the same to its training data and inducing points, which it
reads from that store, and so did one realization of a mesh set written
over its parent's. All three now refuse before anything is deleted, as
does writing into a store inside the source or around it; anywhere else
is fine. Tests in `test_persistence.py`, `test_model_persistence.py` and
`test_meshsets.py`.
* **A rewrite keeps the root attributes other programs wrote.** Containers,
mesh sets, a mesh set built into a given store and saved models all opened
their store with `mode="w"`, which in zarr 3 deletes the directory, and a
provenance hash another program had written on the root went with it.
geoML's own root attributes live under keys starting with `geoml`
(`geoml`, `geoml_meshset`, `geoml_model`); every other one is written back
once the store is emptied. The arrays and groups are replaced, as before.
* **A container whose cut-offs differ from the model's takes the model's.**
A prediction computes its `proportions` and `divided` at the cut-offs of
the variable the model was trained on, and a container already holding the
variable filed them by position under its own. Moved to other values at
the same count, the right numbers landed under the wrong cut-off; a vector
or compositional part declaring more cut-offs raised an unrelated
`IndexError`, and one declaring fewer lost the model's columns silently.
`predict` now makes such a container declare the model's cut-offs first,
converted to a part's own unit where it differs, and warns with both lists;
the columns are then bit for bit what a fresh container gets. And
`set_cutoffs` drops the shares of a cut-off it removes, whose `divided`
column kept voting on where `refine` splits. Five tests in
`test_blockset.py` and `test_units.py`.
* **Training in chunks stops where one call does.** The stopping rule
measured progress from the start of each call, and `train_svi` shuffled
from the seed again at every call, so training split into chunks, which is
how a caller reports progress or listens for a cancel, stopped somewhere
else, and a chunk that began converged ran to its cap. The rule's trail and
the shuffling now belong to the *phase*: the calls one optimizer makes, with
one trainer, on one set of trained parameters. `set_learning_rate`,
`_reset_optimizer`, which each cross-validation fold calls, other trained
parameters or the other trainer start a new one, so phased training and
cross-validation are unchanged. Chunks of 25 iterations reproduce a
400-iteration call's training log bit for bit, and chunks of epochs do
the same; `VGPNetwork.converged` says when a phase has settled, and a call
made then takes no step. `train_svi`'s docstring said the log held one
value an epoch; it holds each batch's bound. Four tests in
`test_early_stopping.py`.
* **The stores are documented as formats.** `docs/source/reference/stores.md`
describes a mesh set's store, field by field, a mesh inside it and a
container, for programs that read them without geoML, with the rule for
when a format number changes. A mesh set's root attribute now also lists
each key's group name (`groups`), so a reader in another language need not
reproduce Python's spelling of a float. A test walks a written store
against the page.
* **Cross-validation's container saves and opens whole**, predictions,
realizations, fold labels and PITs, `conformalize` reading it as before;
tested now, and the docstring lists the score table's columns and what
each measures.
* **A proportion is the share at or below a cut-off.** The code has always
taken it so; chapters 8 and 10 said above. The design record, a comment
and `CLAUDE.md` called it the recoverable share, which is its complement.
A category's is the share of the block inside it. The glossary gains the
term.
* **The release run**: the full suite, 1653 tests, and every chapter of
the manual. Every chapter's figures came back as committed but chapter
17's two, which differ from their committed figures as they did at 0.6.12
and keep them; chapter 16 reproduced its own this time.

## version 0.6.12
* **Fixed: a contour through blocks holding no value got NaN vertices.** A
valueless block painted its points NaN, and flying edges placed a crossing
between a value and none at NaN: with every fourth block of a small ball
model unpredicted, 138 of the contour's 548 vertices, and `mesh3d` still
classed it a `Solid3D`, of NaN volume. A region left out whole did the same
wherever the surface reached it. Now a valueless block whose every corner a
valued block shares is read across from those corners, as the welded mesh
reads any hexahedron, and is no longer cut to the finest size, which had
turned its middle into corners no valued block reaches. What is left is
absent ground, with no level to draw: an open contour stops at it, no
triangle drawn in a cell with an absent corner, and a closed one closes
against it, the ground painted a hundred times further past the level than
any corner reads. The ball with a wall of such blocks through its middle
comes back a body 3.9% smaller, the corners along the wall reading one
side of it; meeting a slab left out, it closes 0.027 m past the slab's
face, on 10 m cells, and holds 1.1% more than the whole ball cut there.
The welded fallback is built from the valued blocks alone. A model with
every block predicted contours bit for bit as before, 39 contours
compared, three fields painted together among them. And `Mesh3D` refuses
points that are not finite numbers, rather than measuring them into NaN.
Nine tests in `test_blockset.py` and `test_mesh3d.py`.
* **The tag's full CI job runs one process per test file.** On the v0.6.10
and v0.6.11 tags it was cancelled at 93-95% with no test failing, out of
the 16 GB runner's memory: as one process the suite peaks at 23.1 GB. File
by file under a 14 GB cap every file passed, the heaviest peaking at 6.1
GB (`test_uncertain_input_gp.py`) and the next at 2.9 GB.
* **Chapter 13's variogram verdict was wrong, and so was the model under
it: Box-Cox's default shift bends on zeros.** The chapter read "the fan
tracks the data across the whole range" off a figure whose data sat under
the fan's lowest realization at 10 lags of 12, and chapter 15, the same
model, read its figure the same way. The fan was right. Walker's 22 zero
samples, shifted by Box-Cox's default millionth, sit so far down the
logarithm that they pull the exponent's start from 0.60, where it sits
with the zeros left out, to 0.375. It trained to 0.42, and a noise
constant in the warped space came back widest where the grade is high:
declustered, the noise came to 0.63 of the data's variance and noise and
ground to 1.19 of it, and the spread check claimed 330 in the top grades
where the errors had 254. Shifted by one, the order of the smallest
positive value, the exponent trains to 0.58, exactly Yeo-Johnson's fit,
the two maps agreeing on non-negative data. Noise and ground come to 0.98,
the fan holds the data at 8 lags of 12, and over the exhaustive grid it
follows the true variogram within 7% from the second lag on. Held out,
rmse went from 213 to 212 and CRPS from 122 to 119, goodness from 0.96 to
0.93. Denser inducing points, 2000 iterations and an exponential kernel
were measured beside it and mended none of it
(`docs/benchmarks/walker_zero_shift.py`). Every chapter that builds
Walker's V, 4, 5, 7, 11, 13 and 15, now does so with `BoxCox(1,
shift=1.0)`, chapter 4 saying why the shift wants the smallest grade's
order and chapter 13 what the figure caught; chapter 16's Jura holds no
zeros and keeps the default. Chapter 5 described its chain as chapter 4's
"with a `Scale` in front" and credited "the softplus in the chain" with
its positivity, and held neither: both corrected. And
`BoxCox.backward` floors at zero for any shift: a draw under the image of
zero has its pre-image under zero, down to minus the shift, where a grade
cannot go, and the docstring's promise of a zero floor held only for the
default shift, to a millionth. The `shift` docstring now says to set it to
the order of the smallest positive value where there are zeros. One test
in `test_parametric_warpings.py`, one assertion there changed.
* **The release run**: the full suite, 1636 tests, and every chapter of
the manual. Every chapter's figures came back as committed, the six this
release changed among them, but for two: chapter 16 differs from run to
run and chapter 17 from its committed figures, invisibly and on 0.6.11's
code as much as on 0.6.12's. Both keep their committed figures, and the
nondeterminism is on the roadmap.

## version 0.6.11
* **Fixed: meshes could not be stored where VTK is 9.7.** VTK 9.7 hands its
integer arrays back as C `long long`, which on Linux is 64-bit integers
under a NumPy dtype class of its own that still prints as int64, and Zarr
matches int64 by class: "No Zarr data type found that matches dtype
('int64')". Every mesh a set stored, and every mesh's `to_zarr`, failed --
what CI's fresh installs had shown since 2026-09-11, 38 tests, while a
machine on VTK 9.5 never saw it. The stores now hand Zarr a number's
dtype under its canonical class (`storage._zarr_dtype`), the same bytes.
One test in `test_storage.py`, which fails on the old code with this
machine's zarr as well.
* **The release run**: the full suite, 1626 tests, and every chapter of
the manual, whose figures came back as 0.6.10 left them.

## version 0.6.10
* **A tree's leaves are the points of contact with the likelihoods.**
`VGPNetwork` took one node, so a model with two likelihoods had to end in
a `Concatenate` whose only purpose was to be split apart again -- eight
`tf.split` sites undoing a join made a moment earlier -- and the diagram
drew that join as if it were part of the model. `latent_network=` now takes
a list of leaves, one per likelihood in order, and `variables={"Rock": lik,
...}` names each likelihood beside its variable with `likelihoods=` left
out. The single node is still accepted and still split among the
likelihoods it serves, bit-identically: twelve iterations of the manual's
Jura two-likelihood model reach the same bound to the last bit before and
after. A list of leaves on a shared root agrees with the `Concatenate` of
them to 1e-10 (the arithmetic is ordered differently, so not to the bit);
a parent two leaves share is priced by the KL, reset by cross-validation
and refreshed once, the tree being walked as the identity-deduplicated
union of the leaves' ancestors; persistence keeps it shared, as it already
kept any shared node. `latent_network` became a property -- the leaf when
there is one, an error naming `leaves` when there are several -- and the
diagram draws each likelihood off its own leaf, so chapter 16's
`Concatenate_1` box is gone from its own figure. **Independent trees
work**: leaves on roots of their own, no join at all, which is the use this
was for -- one tree with inducing points near the drillholes, another
gridded for geophysics. Measured on Jura over three seeds against the same
two leaves on one shared root of 120 points: the metals identical
(0.949/0.477 against 0.950/0.478 rmse/crps over sd), the rock five points
of accuracy worse on its own coarser tree of 40, the two-tree model a third
faster to train. Found on the way: a terminal `Stack` already joined two
trees -- it propagates no inducing points, so nothing can sit on top of it
-- while a terminal `Concatenate` over two roots raises, its `root` being
`None`; that is the difference between the two, and `Concatenate` stays for
chapter 5's deep input and for saved models. Chapter 16 uses the list form;
`test_leaves.py` pins the spellings, the refusals, the equivalence, the
diagram, persistence, cross-validation and the two-tree gate.
**Fixed before release (2026-09-08)**: the refactor registered the
likelihoods before the leaves, and a save file stores the parameters by
position in `all_parameters` -- registration order -- so every model saved
by 0.6.9 refused to open with a shape mismatch at the first slot. The tree
is registered first again, as it always was; a model saved by the 0.6.9
extract opens and predicts identically, and `test_model_persistence.py`
pins the order. A model saved by the working tree between 2026-09-05 and
this fix carries the flipped order and will not open; retrain it.
* **Cross-validation reuses one fold model, and a model's training step is
traced once.** A five-fold run on the Tom v6 model (20k rows, 2000
inducing points in ten experts) took the WSL kernel down in its fifth
fold. Measured on a 5000-row copy: the process grew 2.6-2.8 GB *per
fold*, with or without XLA, and none of it came back when the fold models
died -- TensorFlow keeps the graph machinery of a differentiated function
resident after the function is gone (its concrete functions, their
gradient rewrites and the optimizer's branch graphs hold each other in
reference cycles the garbage collector cannot break, and the C++ side
behind them stays even when those are dismantled by hand: the eager
context's function library emptied, its kernel cache cleared and the heap
trimmed, a model still left 0.6 GB behind). Prediction's graphs are
freed; a step with gradients is not. So the driver no longer rebuilds a
model per fold: one fold model is rebuilt from the file around the first
fold's rows, and every later fold swaps its rows in (`_set_data`, which
replaces exactly what the constructor derived from the data), restores
the file's parameters and zeroes the optimizer's memory in place, so it
starts where a reloaded model would while the first fold's traces serve
it. The count the minibatch bound scales by became a variable the trace
reads, and `_training_step` is cached on the model -- rebuilt only when
the variables or the optimizer change (`set_learning_rate` replaces the
optimizer) or a variable hands the bound a payload -- with
`reduce_retracing` so the folds' differing row counts and an epoch's last
short batch share one relaxed trace. The same run: 3.2 GB in total where
it was 13.4, 121 s where it was 463. Repeated `train_full`/`train_svi`
calls on one model, which traced a new step each time (200 MB a call,
never returned), share the one trace now. Pinned by
`test_the_training_step_is_traced_once_per_model` (`test_vgp.py`) and
`test_one_fold_model_serves_every_fold` (one load, each fold on its own
rows, the file's parameters and a zeroed optimizer at every fold start,
at most three traces over four folds).
* **`cross_validate(refit="leaves")`, and what it measured.** Re-initializes
and refits the variational state of the *terminal GP nodes* only — from
each leaf down through operation nodes to the first GP
(`_terminal_gp_nodes`), so `Linear(cat, size=2)`'s state is `cat`'s —
keeping the interior (a `GPWalk`'s field, a shared parent) as all the data
taught it. Proposed as the honest refit, on the reasoning that the interior
encodes the spatial pattern and the conditioning to data happens at the
leaves; measured on chapter 16's Jura tree over three seeds to score
20% *past* the scratch gold (rmse/sd 0.80 against 0.99) and past the warm
start (0.92), the rock's out-of-fold accuracy at 0.91 against 0.83, while
the same refit from an interior trained on the fold's rows alone scores
1.00 — the gold. The displacement field remembers where the held-out holes
put the contacts. Kept as a diagnostic of that memory, like `refit="all"`,
and not for scoring; E2 in `docs/cross-validation.md`,
`docs/benchmarks/leaf_refit.py`.
* **A vector variable's components receive their latent moments.**
`VectorVariable.update` forwarded everything but `mean` and `variance`, so
every component carried a `latent_mean` and a `latent_variance` -- declared,
exported, listed -- that stayed NaN after a prediction. They are filled now
when latent column i is component i's own, which an elementwise warping
guarantees (the default `ZScore`, and the recommended `ZScore -> Spline`
chain); `predict` says so at the door with `elementwise=`, read from the
likelihood's warping. Under a rotation or a projection no latent column
belongs to any one component, so the columns stay empty rather than carry
a mixture under a component's label -- the same rule the transformed-pairs
figure numbers its columns by. A composition's parts keep no latent
moments, as before: its warping mixes by construction. One consequence:
`uncertainty="latent_variance"` when grading a component now finds that
component's own, where it used to fall through to the parent's
`uncertainty`.
* **A GP node's draw is keyed by its name.** Every draw in a sweep is
handed the model's seed, and the draw is stateless in shape and seed, so
two GP nodes of one size on one root -- `Stack`, `Concatenate` and the
per-leaf loops hand every node the same seed -- drew the same whitened
normals: the latent realizations of Jura's rock and metal leaves
correlated at 0.995 component for component, a coupling nobody modelled
that any joint read across variables saw (measured 2026-09-08). The node's
name, numbered within its tree and replayed by a save, is folded into the
seed's second entry at the one draw function (`_node_seed`, a CRC rather
than Python's per-process `hash`). Under the Sobol rule a different
scramble was not enough -- SciPy's is a linear matrix scramble, whose
leading bit stays a linear function of the base digits, so two scrambles
of one sequence kept their points paired and the leaves still correlated
at 0.37 -- so the realizations are also put in an order of the node's own,
drawn from the same seed: each node keeps its evenly spread set, and
realization k of one node no longer sits beside realization k of another.
The correlation reads under 0.2 both ways now, a saved model still replays
its simulations, and a node drawn outside a model keeps the bare seed. The numbers every model draws change -- the
distribution does not. The experts of one node still share their normals
across the overlap, as before.
* **Jura's metals: the likelihood, not the link** (`docs/benchmarks/jura_noise_footing.py`).
The variogram figure put copper and lead's fans at three times the data
under the epsilon-insensitive likelihood; the parametric links were tried
first and none fixes it — a Laplace tail (`epsilon` trains to zero) pushed
back through a log-like link has a second moment with a pole at
`2·sigma_log/c_rate = 1`, and copper sat at 0.956. The multivariate
Gaussian on the same chain puts every metal within 0.97–1.41 of the data,
goodness 0.86 → 0.96, at the same rmse and within 1% on CRPS, on the folds
and on the true held-out set; the two-scale mixture's tighter fan is
under-dispersion and is not recommended. Three skeptics reviewed the
comparison; the arms that matter were rerun to 1200 iterations. Record in
`docs/cross-validation.md`.
* **Measurement samples on rotated equal-share nodes.** `predict_measurements`
and `measurement_batches` built a fresh measurement on the strata's
midpoints, one fixed set of noise values for every location. Found while
verifying the variogram figure's noise lift (which is exact; see the record):
the midpoints carry less than the noise variance -- in warped space 0.96
of a Gaussian's at 32 nodes, 0.89 of a Laplace's, 0.87 of a Student's t
at five degrees; through Jura's spline warping, in data units against the
`noise_variance` column, 35-47% on lead, copper and chromium -- so a
heavy-tailed likelihood's accuracy plot, CRPS and coverage read narrower
than the model; and every location in a column carried the *same* noise value in
warped space, right per location and wrong across them (a variogram of
the samples rode the raw ground fan, the common shift cancelling in every
pair). The nodes are now rotated modulo one by a uniform per location,
component and realization (`_measurement_nodes(n_nodes, shift)`, a
Cranley-Patterson rotation, the Sobol set for a mixing warping likewise),
drawn once per call for the whole container from the model's seed and
drawn a batch at a time by advancing the stream to the batch's rows, so
a location's sample is the same whatever batch computed it and the
streaming door still holds no more than a batch. The rotated lattice
keeps one point per stratum, each marginally uniform (the Sobol set of a
mixing warping stays unbiased but is no longer a net): every finite
moment of the pooled sample is unbiased, the tails appear with their
probability, and locations decorrelate. Measured after: the samples'
variance in warped space at 0.985-1.014 of the law's on every Jura metal
and on Walker, and a variogram of the samples on the lifted ground fan
(Zn 0.97-1.00 by lag, Walker 0.999-1.001) where it sat 1.3-2.8x below.
The mean of a location's samples now returns the prediction to Monte
Carlo precision rather than exactly, which one test states. One cost: a
`Mixture`'s samples bisect its quantile over the whole rotated set of a
batch, 18 s against 0.1 for a 20 000-row batch on the CPU (2.6 against
1.7 on the GPU); on the roadmap if it ever matters.
`test_measurement_samples.py` pins the rest: the variance for Gaussian,
Laplace and epsilon-insensitive noise, one node per stratum, locations
that never share a value, the mixture quantile under rotation, and the
door seeded, batch-invariant and independent between locations.
* **The transformed-pairs figure feeds the warping what the model fed it.**
`prepare.warped_values` sent the stored columns -- a composition's parts in
the ppm and percent they were assayed in -- through a warping the model had
initialized on `get_measurements`, the parts as fractions of the whole. A
centred log-ratio of scaled parts shifts every column by the log of its
divisor, and a PCA centred on the fractions cannot take that out, so on
the Tom v6 assays "as the model sees it" showed components centred at 6
and -5 where the EDA's PCA of the same data was centred at zero. It reads
`get_measurements` now, so the figure is centred as the model is; the
scale still differs from the EDA's PCA, whose scores keep their
eigenvalues where the warping's are whitened.
* **Mesh sets: every contour of a column, the realizations' too, as one
set.** `geoml.data.MeshSet(blocks, "Comp/Fe", limits={"topography":
topo})` contours a block model or a grid at every cut-off the variable
declares -- or once per category, keyed by name -- and holds the bodies as
a read-only mapping, `shells[0.5]`; every realization is contoured as well,
in forked workers, each realization a set of its own read on access from a
Zarr store, `shells.simulations[4][0.5]`. Limits keep a sheet's underneath
or a body's inside, exclusions take theirs away, and every boolean runs in
one Manifold frame. `check()` measures exactly how far the shells fail to
nest or the categories overlap, and the gap they leave; `repair()` enforces
it. `table(density=, grade=)` gives each cut-off's volume, band, what each
limit took, pieces, crossing and the blocks' own volume, and with a grade
each band's tonnage, mean, metal and the realizations' P10-P90 of metal in
the prediction's bands; `realization_table` the same in each realization's
own bands; `volume_dispersion()` the realizations' volumes against the
prediction's, measured as each was made. Also `probability` (the bodies
where a cut-off is cleared with given probability), `connectivity`,
`spacing`, `compare`, `section`, `simplify` (nested again after),
`drop_pieces`, `clip`/`exclude`, `assign`, `crossed_by`, `to_zarr`/`open`,
`to_geoh5`, `export_dxf` (a layer per mesh), `as_pyvista` and `plot`; three
figures in both backends, `volume_dispersion`, `connectivity` and
`section`. A categorical realization picks its category by `rule=`,
`"largest"` for `CategoricalGaussianIndicator` and `"priority"` for the
hierarchical likelihood, the container not recording which drew it.
Measured on the Assen block model (908 237 blocks, 25 realizations,
eight workers): FeO_total at four cut-offs in 800 s and the six rocks in
1024 s; the shells nest as contoured, to 1e-14 m3, so `repair` stays
off; at 0.85 the prediction's shell holds 1.42 Mm3 against the
realizations' 1.65 / 2.18 / 3.00 (P10/P50/P90); and a realization's six
rock bodies overlap by about 1.1% of the model where the prediction's
overlap by 0.008%, which an entry below settles. A contour that will not
close is retried a hair off its level, recorded as `nudge`: `get_contour`
can meet its own closing cap edge-on (7 of 104 Fe meshes, 8 of 156
rock bodies). Design record `docs/mesh-sets.md`; `test_meshsets.py`
(51 tests).
* **A boolean whose answer touches itself comes back a body.** Two
bodies whose difference leaves pieces meeting along an edge -- every band
between two grade shells closed against the same face of a block model,
on the Assen shells -- are a closed, consistent manifold in Manifold's own
numbering, the touch kept as coincident vertices. geoML measures winding
by position, welding first, and the weld turned the touch into an edge
four triangles share: the answer came back a `Mesh3D` with no volume.
Each copy of such a vertex now moves a hundred-thousandth of a unit into
its own side, only where the first reading fails, and the answer is a
`Solid3D` that goes back into Manifold as one. Two tests, at the origin and
at mine coordinates.
* **A contour says what it was made from.** `get_contour` on a block model
records the column, the level, the side it closes on and its budgets in
the mesh's new `provenance`, which `to_zarr` keeps and `to_geoh5` writes
into the object's metadata; a mesh set adds its limits, the realization
and any nudge. `BlockSet3D.get_contour` became a wrapper over
`_contour_values`, which contours an array and answers None where the field
misses the level.
* **`BlockSet3D.as_blocks3d()`: a refined model at its coarsest level, as a
regular one.** One block per coarsest-level block, in `Blocks3D`'s order
and with the set's discretization, for software that reads a regular grid.
A block never split is the same block on the same support and keeps every
column bit for bit. A block gathered from finer ones takes the
volume-weighted mean of the columns that are means over a block's
sub-blocks -- the prediction, the latent moments, `noise_variance`, the
shares below a cut-off, a category's probability and entropy, declared per
class in `_BLOCK_MEANS` and `_BLOCK_MEAN_FAMILIES` so a new column is
missing until someone says it averages -- and of every realization index
by index, streamed in bands so neither store is held whole. What is read
off the realizations is read again: the quantiles and probabilities, the
dispersion (the parts' mean dispersion plus the spread between them, the
variance of a mixture, taken in the same pass) and the predicted category,
the winner of the averaged probabilities. The rest -- `divided`, the
measurements, a binary variable's entropy -- is missing, none of it
following from the parts, and a block with any part that holds nothing
holds nothing (a category's probability reads 0 where nothing was
predicted, so its label is what marks the parts). Metadata is gathered as
`aggregate` gathers it, by volume: numbers average, a coded column keeps
the label holding most of the block, a tie counted exactly in base cells
and left empty, and a flag holds where it held throughout -- a boolean
stays a boolean, since a share would read `True` in every `where=`. This
averages where `group` still leaves a parent missing: a conversion to a
regular grid is where the change of support is wanted (decided
2026-09-11). Mass is conserved to rounding, the prediction and every
realization (3e-16 relative on a three-level set). `test_as_blocks3d.py`
(15 tests).
* **`RotatedBlocks3D`: the regular block model, turned.** `_blockdata`
applied to `RotatedGrid3D` as it is to `Grid3D`: the decorator now passes
the grid's own keywords through (the angles) and sends the block box and
the sub-block offsets through the grid's `_to_world`, new on
`_GriddedData` and what `_generate` turns rows with too. It predicts at
block support, aggregates through its rotation, exports its cells turned
into place, round-trips through Zarr and is fitted by `from_data` as the
grid is; `as_blocks3d` returns one for a `RotatedBlockSet3D`, with the same
angles about the same pivot, and it predicts what the equivalent
`RotatedBlockSet3D(max_levels=0)` does. The class the data page once
documented without its existing is real now. Not yet: a geoh5 BlockModel
from it, and `Blocks3D.from_geoh5` still returns a rotated model as a
`RotatedBlockSet3D(max_levels=0)` (roadmap).
* **Fixed: `RotatedGrid3D.as_pyvista` failed on pyvista 0.49**, which
refuses an `ImageData.transform` that does not say whether it is in place.
The turn is now `_turned`, shared with `RotatedBlocks3D`, and a test pins
the exported nodes where the grid's coordinates are.
* **Fixed: a mesh set's default workers could take the machine's memory
down.** On the Tom v6 block model (6.8 million blocks, 25 realizations)
`MeshSet(bm, "assay/Zn", limits=...)` hung WSL. The default was eight
workers whatever the model, and a worker costs what one contour does: 4
to 8 GB here, most of it `_cut_to_contour`'s corner tables over the cut
mesh (7 to 12 million cells), not the painted slabs the old estimate had
in mind. Eight of them and the notebook passed WSL's 62 GB, and the
global OOM killer took WSL's own processes with them. The default is now
as many workers as memory holds: the parent's high-water growth over the
prediction's contours is the cost -- Linux resets the mark through
`clear_refs`, so a kernel's earlier work does not count -- the available
memory is read from `/proc/meminfo` and any cgroup limit, and the pool
takes as many as fit 80% of it at 1.25 times the cost, saying so when
that is fewer than the CPUs. Measured under a 40 GB cap: eight workers
were killed at the cap, while the default chose four and peaked at 23.8
GB. A worker killed anyway is now a `RuntimeError` that names the cure:
the pool is a `ProcessPoolExecutor`, where `multiprocessing.Pool` replaced
the dead worker and waited for its task forever. And a set no longer sends
a contour that is no body through the welded mesh (`_contour_values(...,
fallback=False)`; `get_contour` keeps it): on the same model an Ag
realization at 10 ppm fell back at every nudge, over 14 million cells at
17 GB and two minutes an attempt -- twice what a worker is sized for --
and came back open every time, as the one Assen shell the fallback was
tried on had. Without it an attempt costs the painted contour's 12 GB and
95 s, and a shell that will not close is recorded as a failure after its
last nudge. Measured on Ag with the limits and 3 workers the default
chose: 25.5 GB at the peak under a 50 GB cap. Ten tests in
`test_meshsets.py`.
* **A mesh set says when its limits leave nothing of a shell.** The Tom v6
Zn, Pb and Ag sets were built with an uncertainty limit made by
`get_contour('Rock/uncertainty', 1e-4)`: a body around the few pockets
where the rock was that certain, 0.02% of the model. A limit keeps its
inside, so it took every shell -- 10.2 million m3 of Zn at 5%, 1.7 million of
Pb, 290 million of Ag at 10 ppm, nothing left of any -- and the sets were
built, stored and reopened empty, the summary reading "volume 0" with no
word of why. Nothing in the saving or the loading was wrong: the store held
exactly the empty meshes the set had made. A shell that had ground and has
none left after the limits and exclusions now raises a `UserWarning` naming
its cut-offs, the volume they held, and the share each limit took -- on that
model, `'uncertainty' took 98% of it and 'topography' 2%` -- raised by the
prediction's cut, before any realization is contoured, and by
`limit`/`exclude` on a set already made. A shell empty before any cut, its
level never reached, is not reported. Three tests in `test_meshsets.py`.
And printed, a set with limits shows what each shell held before them
beside what is left -- `5.0  volume 0 of 1.02e+07 before the limits, 0
pieces` -- so a set reopened from its store, which warns of nothing, still
tells a shell a limit took from a level the field never reached. One test.
* **A contour meeting its closing cap edge-on is split, not retried.**
Where the kept ground thins to a layer against the model's box, its
underside can meet the cap along a lattice edge: four triangles share the
edge, which no winding repair settles, so the shell came back a `Mesh3D`
and a mesh set contoured it again a hair either side of its level, up to
thirteen times -- twenty minutes a shell on the Tom v6 model, and a failure
where none closed. `math.geometry.split_touching_edges` splits such an edge
instead: the four triangles alternate in the direction they walk it, each is
paired with its neighbour across a wedge of inside, and the vertices get a
copy for every piece meeting there, moved apart as the booleans move
theirs, so the layer and the cap touch rather than share. It runs only where
a contour has already come back a plain `Mesh3D`, so no other contour
changes. A census of the Assen model contouring every realization at its own
level only (`docs/benchmarks/contour_stages.py`): the shells that would have
been retried fell from 16 to 8 -- the FeO_total prediction's at 0.7, five of
six among its realizations, and two of nine rock bodies closing at their own
level. Each of the eight sits between the bodies a ten-thousandth of the
span either side, and agrees with what the retry returned to within four
parts in a million wherever the retry moved a billionth or a
hundred-millionth of the span; twice it had to move a ten-thousandth and
returned that neighbour's body, 0.07-0.08% larger
(`contour_split_neighbours.py`). The retry could also land on the wrong
body: on a small model a random
search turned up, it took the level a billionth of the span higher and
returned a body 1.1% smaller than those a millionth either side, where the
split body sits between them. What the split cannot mend is the cap folding
flat onto itself -- two of the four triangles lying in the box face on one
side of the edge, walking it both ways, as Limestone's realization 17 shows
-- because the cap was drawn through lattice points valued exactly at the
level; those shells were retried until the box began cutting the cap
(below), after which none is. Three tests in `test_mesh3d.py` and
`test_blockset.py`.
* **A contour of a block model takes less than half the memory, in the
same time.** Measured stage by stage on the Assen model (908 237 blocks,
`docs/benchmarks/contour_stages.py`, results under `figures/`): the corner
tables were most of a contour's memory -- every block's corners as an
`n x 8 x 3` int64 array, their keys, and `np.unique`'s sorted copy, argsort
and int64 inverse, built at every level of the cut and again by the paint --
and the paint's fills of coarse blocks, every interior point of a size
class at once, were most of the rest. `_lattice_corners` now builds the keys
a corner at a time, sorts them once and scatters each key's rank back into
32-bit indices; the first level of the cut, which depends on the lattice
alone, is kept on the set (`_base_corners`), so a mesh set's contours after
the first skip it and its forked workers read the parent's copy; each
level's table is freed before the next is built; and the fills go a few
thousand points at a time in 32-bit coordinates. Every mesh comes out
identical to the bit -- 343 contours of balls meeting a face, an edge and a
corner, closed both ways at three supersamplings, blocks without values, a
rotated set and 300 random models, the fills also forced into chunks of 300
points. Peak growth over what the process held, FeO_total's prediction:

| Contour | Cut, before -> after | Paint, before -> after | Time, before -> after |
|---|---|---|---|
| 0.6, supersample 0 | 1.62 -> 0.73 GB | 2.33 -> 1.00 GB | 14.2 -> 13.3 s |
| 0.8, supersample 0 | 1.47 -> 0.49 GB | 1.65 -> 0.71 GB | 10.3 -> 9.6 s |
| 0.6, supersample 1 | 5.11 -> 2.03 GB | 8.26 -> 3.49 GB | 61.9 -> 62.4 s |
| 0.85, supersample 1 | 2.66 -> 1.04 GB | 3.56 -> 1.52 GB | 32.5 -> 28.3 s |

Supersample 1 cuts a lattice of 7.4 million cells, the size a Tom v6
contour reaches. Finding the ranks by `searchsorted` into the distinct points
was tried first and is leaner still, but measured 40-80% slower on Assen and
17 times slower than `np.unique` on a table of 16 million keys, where the
argsort was 1.4 times faster (`figures/contour_stages_searchsorted.txt`).
* **A body closed against a block model's box meets it in the box's own
faces.** `close=` used to paint the cap onto the box: each ghost cell past
the boundary held its block's reflection about the level, which put every
face point of a kept block exactly at the level. The body rounded off where
it left the box, by about half a boundary block -- three slabs filling an
80 m box of 10 m blocks left 5.1% of it uncovered along the edges -- pulled
a thin layer's rim back off the face, and folded the cap flat onto itself
where the kept ground thinned against it, which is what a mesh set still
had to retry. The ghosts now hold copies of their blocks, so the field runs
on past the box as it stands at the box and closes a cell beyond the
ghosts, and Manifold cuts the body at the box (`meshes._clip_to_box`),
exactly. The three slabs now tile the box, gap 0. Against Monte Carlo, a
ball meeting the box at a face, an edge, a corner and half outside it,
closed either way at supersample 0 and 1, the worst of the 16 volumes went
from 2.61% to 1.40% off and the mean from 0.65% to 0.40%, though the ball
at a corner, closed above, now reads high, +1.13% where it read -0.12%: a
copy carries the field on flat, so across the half block by the face it
turns half as fast as inside. On 1 000 random thin layers against the top
face, the contours read a median 1.00 of the kept blocks' volume where they
read 0.82 (quartiles 0.72 to 1.05, against 0.29 to 0.89), 990 closed where
964 did, and none came back a `Mesh3D` where 2 did
(`docs/benchmarks/closed_contours.py`). The cap also stopped cutting every
kept block on the face to the finest size, a cut no block inside the model
gets, so an isolated kept block on the face now makes no body of its own,
as one inside never did: 9 of the 1 000 lost a small body that way, and 33
gained one where the old cap had left none. On Assen, FeO_total's prediction at 0.6 takes 9.6 s
instead of 13.3 and at supersample 1 40.6 s instead of 62.4, with the
paint's peak at 1.64 GB instead of 3.49 and a third of the triangles, the
box's faces being a few large triangles now; every contour the benchmark
takes is a body, where FeO_total at 0.7 at supersample 1 and Limestone's
realization 17 were not. And contouring every Assen realization at its own
level only, none of the 100 FeO_total shells or the 150 rock bodies needs
a mesh set's retry any more, where 8 did after the split above and 16
before it; the 25 FeO_total realizations took 1198 s in one process
instead of 1395. Where Manifold will not take the carried surface, the
reflected cap is still how it closes, and the welded fallback keeps it. `test_blockset.py`: a field rising with height, cut between two
layers of blocks, is the upper part of the box to 1e-6, both sides.
* **A categorical realization's bodies tile the model.** Each category of
a realization was contoured on its own field, its draw against the best of
the others' taken block by block, so the best rival was picked inside every
block before the corners averaged, and two categories meeting along a
contact drew it twice, apart: on Assen a realization's six rock bodies
overlapped by 1.07 to 1.21% of the model and left 0.73 to 0.77% of it
uncovered. A realization's categories now come from one cut and one paint
of all its draws (`BlockSet3D._contour_fields`): the draws are averaged
onto the corners and each category's field is read off those means, so
along a contact one field is the other negated and both surfaces pass
through the same points. On Assen's realizations 0, 12 and 24
(`docs/benchmarks/category_partition.py`): overlap 0.0000% of the model,
gap 0.089 to 0.095%, 54 s a realization instead of 72. The gap left is
where three categories meet inside one cell, each field's piece cutting
off its own corners and none claiming the middle, which only a
multi-material contour would close (roadmap). A category that does not
come out a body is contoured on its own as before, nudges and all, and the
prediction's bodies, contoured on the likelihood's own fields, are
unchanged (overlap 0.008%, gap 0.053%, the box's rounded edges gone from
the 0.098% it was). Six fields at once peak higher than one: 2.06 GB on
Assen against the prediction's worst single contour at 0.92. So a set with
no `workers=` now contours the first realization in the parent, measures
it, keeps it, and sizes the pool to it. Two tests in `test_meshsets.py`.
* **Why a mesh set's workers stop scaling, measured**
(`docs/benchmarks/mesh_set_workers.py`, eight FeO_total realizations of
the Assen model at four cut-offs). One process makes a realization in
45.8 s, and 2, 4 and 8 workers in 30.4, 18.0 and 12.8 s -- 3.6 times at
eight, where it was 2.2 before the leaner contours above. The parent's
reads and writes take a few seconds of the pool, and what comes back from
a worker, 114 MB a realization, costs nothing measurable. Two things do: a
forked worker runs Manifold on one thread, the parent having started its
thread pool before the fork (a boolean 3.8 s on one thread, 1.1 s on
eighteen in the parent, which burned five times the CPU), so a task is one
core's work; and more workers than eight buy almost nothing, 12 and 24
giving 10.8 and 11.2 s a realization with every stage slowing in step --
the machine, a 16-core two-channel Ryzen 9 7950X, out of memory bandwidth
and then cores. Also found: OpenBLAS keeps a thread per CPU in every
process and they spin, 80 s of a realization's 173 s of CPU; the workers
now hold it to one thread, which saves 38% of each task's CPU and 5% of
the time. The default pool stays at eight.
* **`simplify` holds its budget both ways, and no longer hands a large
shell back whole.** The budget is measured both ways now: the simplified
faces against the original, as before, and the original's vertices -- the
ones a triangle uses -- against the simplified surface, which a cut can
leave behind while every new face sits close to the original; and a cut
still over budget after four tightenings is never returned. The quick
quadric pre-pass a mesh over 100 000 triangles takes must also be the kind
the mesh is: on the Assen BIF and Hematite shells it came back open, was
taken anyway at 1 and 2 m for being within half the budget, and every cut
after it started from it, so both shells came back whole with a warning,
after 4 to 12 s. Such a pre-pass is now dropped and the cuts start from the
original (`docs/benchmarks/simplify_both_ways.py`): BIF (324 970
triangles) at 1 and 2 m to 13 580 and 12 522 triangles in under 4 s,
Hematite (620 126) to 30 806 and 28 162 in 7 s, and every answer within
its budget both ways. The 0.72 m the roadmap had recorded between BIF's
vertices and its simplified shell at 0.5 m was 35 vertices no triangle
uses, carried by a store an older geoML wrote; the used ones sit within
0.44 m. One assertion in `test_mesh_operations.py`.
* **A categorical variable's scores: kappa, the two errors apart, the two
kinds of disagreement, and the probabilities.** `compute_metrics` on a
categorical or rock type variable read the predicted label alone, three
statistics per category. It now reports eleven, still one column per
category and each category against the rest: Cohen's kappa; precision,
recall and F1 score, which keep apart the two errors the others mix -- for
an ore domain, the ore the model misses and the dilution it calls ore;
quantity and allocation disagreement (Pontius and Millones, 2011), the
category's errors split into the part a wrong proportion explains and the
part a wrong place does, which summed over the categories and halved add
up to one minus the accuracy; and the Brier and log scores of the
predicted probability, proper scores that tell an honest claim from the
same calls hedged or overconfident, where every label score reads the
same. `decluster=True` weights each location by the container's
`"declustering"` column; off by default. A score with no value reads NaN
rather than a zero that looks like one: the precision of a category never
called, the recall of one never measured. On a Jura rock model trained for
300 iterations and scored on the 100 validation samples, kappa ran from 0
(Portlandian, never called) to 0.75 (Argovian), in no column above
Matthews, as it cannot be in a two-way table; Portlandian's error was
all quantity, and the two parts added to 0.29, one minus the 0.71
accuracy. **Fixed on the way**: locations with no measurement or no
prediction were scored -- a missing measurement as a wrong call of the
category predicted there, a missing prediction as a miss of the one
measured -- where the confusion matrix and the reliability figure leave
them out. Five locations with one of each, every other call right, read a
balanced accuracy of 0.83 and 0.75 where it is 1. A variable predicted
nowhere is now refused. Twelve tests in `test_metrics.py`.
* **The booleans are exact: Manifold replaces the signed-distance
grid.** `Solid3D.union`/`intersection`/`difference`, and every cut that
ends in one (`clip_meshes`, a body divided by a sheet), now go to
manifold3d, a new hard dependency (`manifold3d>=3.5`): the bodies welded,
moved to the pair's rounded corner and handed over in double precision,
the answer always a consistent body, a refusal raised rather than
returned empty. The grid was exact only to its step, and the films
between adjacent rock domains are thinner than any step it could afford:
on the six Assen shells (325k-681k triangles at mine coordinates) its 14
non-empty pair intersections read 5 to 5231 times the exact volume, and
one film 0.0002 m3 against 1.70. Manifold answered the 15 pairs, a union
and two differences exactly in 15 s against 141 s, with no crash in 54
isolated calls, and the contour-derived block shells that crashed VTK's
filter pass in-process. The pyvista-manifold accessor was measured and not
used: it casts to float32, and returned inconsistent meshes in 4 of 18
jobs in the local frame and 15 of 18 at mine coordinates. `meshes.py`
loses the grid -- `_implicit_combine`, the banded fields, the per-call
signed-distance pool, `_resolved`'s crossing probes -- 256 lines net, and
the UserWarning naming the step goes with it. An exact answer keeps both
inputs' triangles, so a union comes back larger (1.26M triangles against
the grid's 242k). Manifold's `simplify`, `decompose` and `level_set` were
measured against geoML's own and not adopted: `simplify` is 20-60 times
faster but strayed past its tolerance on the real shells (at 0.5 m,
0.9-1.0 m out and up to 2.7 m back; at 2 m, 14.6 m back on BIF and an
inconsistent mesh on Hematite); `decompose` finds `split`'s pieces but
costs as much once they are handed back, and takes solids only;
`level_set` wants a function rather than samples and ran 5-8 times slower
than flying edges. `docs/benchmarks/manifold_booleans.py`,
`manifold_features.py`.
* **A body's volume no longer depends on where it sits.**
`math.geometry.signed_volume` summed tetrahedra against the world origin,
and at mine-grid coordinates those cancel down to a small body's volume
within rounding: a millimetre film read 23% wrong at a northing of 7,000
km, and the Assen film volumes moved by up to 8% once corrected. It sums
about the vertices' centre now, which is the same answer for any closed
surface.
* **Histograms carry their summary statistics.** Every panel of
`histogram` sums its values up in a box, on both backends: the count, the
mean, the standard deviation, the coefficient of variation, the skewness
and the kurtosis beside the minimum, the quartiles, the median and the
maximum; `statistics=False` leaves it out. The moments are the values' own,
in population form, and the kurtosis is the excess over a normal's; with
categories drawn, the statistics are of every measured value, the
categories pooled. The box takes the upper corner over the half of the
bins with the lower bars -- the right, for the long tail of an assay -- and
the axis rises until no bar runs under it: measured exactly once the layout
is settled in matplotlib, estimated from the font and the panel's size in
plotly, which lays its text out in the page. `prepare.summary_statistics`,
`statistics_lines`, `statistics_side` and `statistics_top` hold the
arithmetic.
* **`dispersion_by_support`: how much the ground varies inside a block,
against the block's size.** A `BlockSet3D` holds blocks of several sizes,
and a block's `dispersion` is the spread of its sub-blocks on its own
support. The new figure merges every block into its parent, level by level
up to the coarsest, and draws the within-block standard deviation of every
block of each size as a box, a violin or a jittered strip, the strip
coloured by how many times the refinement split inside each block, with a
line through each size's root mean square, on an axis from zero so the
change with size reads at its scale; the strip's points are faint by
default (`alpha=0.2`) and its key is not. A parent is never predicted:
its dispersion is its blocks', volume-weighted, plus how much their values
differ among themselves, taken realization by realization from the stored
simulations. That is the law of total variance, exact against a brute-force
spread of planted values, and it is the reading `group`'s docstring already
allows, a realization being what comes across a regrouping exactly. Every
stored realization is used, read a band of blocks at a time, and a parent
missing some of its ground is left out at its size and every size above.
Two things to read it with. The fine sizes exist only where the refinement
went, so each size is different ground; its label gives the count and the
share of the volume. And a block left whole reads its dispersion off its 8
sub-blocks where a split one reads off 64 positions or more, so over the
same ground it reads lower: a linear trend loses a quarter of its variance
at two positions a side against six percent at four, an uncorrelated field
an eighth against under two percent. On a refined synthetic model the root
mean square doubles per level (0.038, 0.081, 0.164) and the blocks left
whole sit at the bottom of each size's spread. Both backends;
`prepare.dispersion_by_support` and `BlockSet3D._ancestor` underneath.
* **A composition says how many zeros it replaced.**
`add_compositional_variable`, and every drillhole conversion through it,
replaces a zero or negative part with half the smallest positive value of
its own column, and did so without a word. A warning now counts the
replacements part by part, with the number of samples they are out of, so
a part that sits mostly below detection is seen before it is modelled.
* **`prediction_scatter(trim=...)` leaves the outliers out.** A few assays
far from the rest set the limits of the scatter and squeezed everything
else into a corner, most of the panel left blank. `trim` names a pair of
quantiles, as `scene`'s `clip` does -- `[0, 0.99]` for a long right tail
-- and the window runs from the lower quantile of the measured or the
predicted values, whichever is lower, to the upper quantile of whichever
is higher. A location outside it on either axis leaves the cloud and both
margins, and the panel counts how many did in its lower-right corner, the
one a smoothing model leaves empty: it never gives the highest
measurements the lowest predictions, where the upper left holds the low
assays it pulled up (the note first sat there and hid two of chapter 14's
Cd points). Each end comes from whichever side reaches further so that
only what would stretch the window goes: trimming each axis by its own
quantiles would also drop the highest predictions, which a smoothing model
packs well inside the measured range. Named `trim` rather than `clip`
because it drops points, where `clip` drops nothing. Both backends;
`prepare.inside_trim` holds the arithmetic. Chapter 14's scatter uses
`[0, 0.95]`, four or five of each panel's hundred held-out samples left
out; rerunning the chapter also refreshed its accuracy figure, which
predated this release's changes to the measurement samples (goodness
moved by 0.02 at most).
* **A glossary and a roadmap, at last in the repository.** `CONTEXT.md` is
the project's ubiquitous language: the ground against a measurement, the
three variances, support, expert, realization, warping against transform --
what each word means here and which near-synonyms to avoid. The language was
real and precise already but spread across a very long instruction file,
docstrings and the manual, with no page organized by *concept*.
`docs/roadmap.md` is the other half: the open work with sizes, the ideas
tried and dropped with the numbers that killed them, and the tools refused
on a structural mismatch. The rejections are the valuable part -- they exist
so an idea is not re-proposed -- and until now they lived outside the
repository, invisible to anyone but the assistant that recorded them. Both
are linked from the top of `CLAUDE.md`; the roadmap is published under the
documentation site's internals.
* **`grade_tonnage` stopped calling two different things `unit`.** Its
returned dict used `unit` for what the tonnage accumulates -- `"area"`,
`"volume"`, `"mass"` -- which collided with the physical units added to
variables earlier in this release, and the first fix simply added
`grade_unit` beside it. The key is now `extent` for what is accumulated and
`unit` for what the grade is measured in, which is what both words mean
everywhere else in the package.
* **The measurement samples can be consumed a batch at a time, and
cross-validation now does.** `VGPNetwork.measurement_batches` yields
`(rows, samples)` per batch -- the same values `predict_measurements`
assembles, in the pieces it assembles them from, already in the variable's
own units so a streaming caller can compare them against assays without
waiting for an assembly that never happens. Every statistic taken of these
samples reduces the sample axis one row at a time (coverage builds a
central interval per location, CRPS is per row, so are the point errors and
the PIT), so a caller that accumulates as it goes never holds more than a
batch. `cross_validate` was rewritten that way: sufficient statistics --
counts and sums, never a mean of means, since batches differ in size --
folded per batch, then per fold into the pooled row, which is the same
arithmetic the pooled row already used. Measured on 18 800 rows whose
samples come to 92 MB: **+75 MB peak materialized against +0 MB streamed**,
the same rmse to six decimals, and slightly faster. Two tests pin it: the
batches concatenate to exactly what the whole call returns, and the scores
are identical to 1e-12 whether a fold arrives in one piece or in eighty.
The plotting figures were left on the materializing door on purpose -- they
cache the samples on the `Selection` to reuse across figures, and they draw
validation sets small enough that the guard is the right protection.
* **`predict_measurements` refuses a request it cannot hold.** It returns
the whole answer as one array per variable -- every batch kept in a list and
concatenated at the end -- costing `n_sim * n_nodes * 8` bytes a row for
each column, which is 5 KB a row at the defaults (measured, exactly the
shape arithmetic, and twice that at the peak while the batches and the assembled whole are both live -- a 92 MB answer measured 182 MB resident). Nothing checked that, so a cross-validation over a few
million rows asked for tens of gigabytes and the Linux OOM killer ended the
session rather than raising: a notebook lost its kernel this way on
2026-09-04, 63 GB resident against WSL's 62 GB, with the GPU never
involved. `get_simulations` was given exactly this guard in 0.6.9 and this
path was missed. It now computes the size from the shapes before any work
and raises a `MemoryError` past `models.MEASUREMENT_LIMIT` (2 GB, about
400 000 rows of a scalar variable at the defaults), naming the three ways
under it -- fewer locations, more folds, or lower node counts. A fixed
ceiling rather than a share of free memory, so the same script does not
pass on one machine and fail on another.
* **`cross_validate(method="svi")` refits each fold in minibatches.** The
driver hard-coded `train_full`, so a fold refit was always full-batch even
where the model itself had been trained by SVI -- and freezing parameters
does not make an iteration cheaper, since the cost is the whole reduced
data set per step whatever is on the tape. A model too large to train
full-batch was therefore too large to cross-validate. The batch size needs
no new argument: it is `options.training_batch_size`, riding in the saved
model, so the fold copy already carries it. The passes are counted by a
separate `epochs`, not by `iterations`, because an epoch is one visit to
the data in batches and therefore many gradient steps, and a number that
suits one is wrong for the other. Two things follow the choice, both in
the docstring: `options.training_tolerance` then judges once an epoch on
the mean bound over its batches, so a short refit may never give it enough
to fire; and `train_svi` does not index the variables' `training_input`
per batch, which costs nothing while the only payload is
`RockTypeVariable`'s `is_boundary` -- accepted by both categorical
likelihoods and read by neither -- and would need fixing first the day a
censoring mask or a per-datum support rides that channel.
* **Variables carry a unit, and a composition's parts keep theirs.** A
grade reported in percent was stored as a fraction and came back as one:
the divisor lived in the drillhole conversion, was applied on the way in
and forgotten, so every prediction, realization, quantile and variance of
a composition spoke in fractions of the whole whatever the assay said.
`unit=` is now a fact of the variable — declared on
`add_continuous_variable`, `add_vector_variable`,
`add_compositional_variable` and `derive`, or on an interval table's
column (`units=` at construction; afterwards
`IntervalTable.set_unit(column, unit)` for one, or the database-level
`DrillholeData.set_unit(table, {column: unit})` for a whole table, which
is how an assay certificate reads — all three change the table the
database holds, in place, so declare them before compositing, whose
copies carry the units but no longer share them), where it travels
through renaming and compositing onto the variable the conversion builds.
Being a `_NODE_ATTRS` fact it rides `tree()`, the Zarr store, `copy_to`,
`carry_to` and subsetting off the one declaration; a store written before
this loads with none. On a variable a model reads directly it is a
**label**: it names an axis (`prepare.axis_label`, both backends), rides
the pyvista and geoh5 exports as `field_data["geoml_units"]`, is listed by
`container.units()`, and changes no number. On a part of a
`CompositionalVariable` it is also the **divisor**, and the parts are
stored, predicted, simulated and reported in the units they were assayed
in — the crossing to fractions of the whole happens at the two model doors
(`get_measurements` divides, `_Component.update` multiplies, a variance by
the square) and at the two side doors (`prediction_input` puts a cut-off
declared in the part's own unit into fractions, `predict_measurements`
brings the samples back). The gate, `test_units.py`: the same composition
told it is in percent and told nothing trains to a **bit-identical** bound
and reports every column a factor of a hundred apart, ten thousand for a
variance, with 30 % and 0.30 naming one cut-off and the same shares above
it. Units for a composition come as a mapping or as one per label, and with
`rest=True` a sequence naming the parts the caller actually has is
complete: the generated rest goes undeclared, holding a fraction, unless
a longer sequence or a `"rest"` key gives it a unit of its own. The
composition machinery moved with the unit table from
`drillhole.py` to the containers, so a data-frame user gets what a
drillhole user got — missing rows, the zero substitution, the rest part,
the closure — and a row nothing touches keeps its numbers to the last bit.
A drillhole composition group may now name its columns as a list and take
their units from the table; `validate` reports a value above the whole its
unit measures, which is the shape a mislabelled unit takes. Two things
fixed in passing: `CompositionalVariable.update` dropped `proportions` and
`divided`, so a cut-off declared on a part was never filled, and the
Aitchison distance in its metrics compared closed measurements against
unclosed predictions. `datasets.arctic_lake()` declares its percentages
instead of dividing them away.
* **The manual's CI job runs one chapter per process.** The v0.6.9
tag was the first release since v0.6.5 whose full-suite job
survived the runner, and the job holding the manual alone was
still killed — exit 143 at 22 minutes of a 90-minute budget, no
test failing, the same memory signature the split was built
against. `test_manual.py` now launches `run_blocks.py` once per
chapter, so each chapter's TensorFlow, matplotlib and pyvista
footprint is released before the next begins; the chapters were
independent namespaces already, and a failure now names its
chapter.
* **Chapter 16 seeds its expert partition.** Its figures were the only
ones in the manual that changed from one run to the next: every
other chapter reproduced its output byte for byte at the 0.6.9
release, and chapter 16 did not, because `inducing.experts` draws
its k-means start from its own `seed` (documented as separate from
`set_seed`) and the chapter passed none. It passes `seed=1234` now;
the figures are regenerated by `test_manual` at the next full-suite
run and committed then, so the chapter's pictures are those of one
reproducible model rather than of whichever partition ran last.
* **`latent.GaussianInput`: an input variance that reaches the network.**
A `GaussianData` container's per-coordinate variance travelled all the way
to the root and was zeroed there, `BasicInput` being deterministic by
design. The new root has `BasicInput`'s signature and maps the variance
through the transform as the diagonal of `J diag(var) Jᵀ` — exactly for an
affine transform (the ellipsoids, projections, ARD, selections, now
declared `linear` per class and checked against a numerical Jacobian; the
Jacobian read off one probe point and applied as one matrix product,
which is the fast path for the high-dimensional inputs with missing
entries the node is built for) and to first order through a nonlinear one
(`Periodic`, the faults: one forward-mode pass per input coordinate,
verified through `FaultDisplacement`'s Newton steps). The consumer was
already there: `BasicGP.covariance_matrix`'s expected kernel, the one the
deep propagation uses between nodes. With no variance the node is
`BasicInput` bit for bit. **The gate (`docs/benchmarks/gaussian_input.py`,
three seeds) found no measurable gain on either synthetic case**: eight
correlated inputs with 30% of entries missing scored rmse 1.63 / coverage
0.87 / crps 0.85 with column-mean imputation and 1.63 / 0.87 / 0.85 with
the missing entry's marginal variance declared (1.59 / 0.88 / 0.82 with
its conditional variance, ahead on two seeds of three), differences
inside the seed spread; Walker Lake sampled at locations reported with a
Gaussian error of 5 or 15 units scored the same to three figures whether
the error was declared or not. The likely reason is measured alongside:
the expected-kernel moment path **narrows** the prediction up to input
variances of the range's own order (mean latent variance 0.515 → 0.468 at
`var = range²` on the test fixture) and only returns to the prior in the
wide limit, because it smooths the cross-covariance faster than its
normalization shrinks it and carries no term for the variance of the mean
over the input — Girard's second-moment correction, on the board. The
node ships because it is the only way a declared variance takes effect at
all, is small, and is exact where the transform is affine; it does not
yet buy calibration.
* **`latent.UncertainInputGP`: the GP node that integrates over its input's
uncertainty, and the measurement that made it.** `BasicGP` reads an
uncertain input through Paciorek's inflated covariance and takes its
moments at one point under it. Against the exact mixture over the input's
Gaussian (`docs/benchmarks/uncertain_input_moments.py`, Walker Lake, four
kernels, 3000 draws per point) that path understates the predictive
variance 4–10× and misplaces the mean by 10–70% of its magnitude from a
tenth of the squared range upward. Girard's closed form is exact for the
Gaussian kernel (within 1.3%) and its inflated-variance transfer to other
kernels fails outright at small variances (the factorization of the
product kernel is Gaussian-specific, so Paciorek's argument does not carry
to the second moment); the first-order slope term is usable only below a
hundredth of the squared range; a scrambled-Sobol quadrature over the
input is within 4% of the exact moments for every kernel at 32 nodes, from
two to eight dimensions. The node does that: the input's nodes stacked
along the batch axis, `BasicGP`'s deterministic moments at all of them,
the mixture's moments out, and each realization drawn at a node of its own
— which is what lets the correction reach the ensemble, since the stored
simulations are `cov_cross · chol_r · normals + mu` and never read the
moment variance. Given no variance it is `BasicGP` to 1e-10; the nodes are
a fixed parameter so a save replays them; the cost is `n_nodes` cross-
covariances where `BasicGP` pays one. **Gate, three seeds.** On eight
correlated inputs with 30% of entries missing — the case the pair is built
for — the node improves its `BasicGP` counterpart on every score: marginal
variance 1.63 / 0.87 / 0.85 → 1.56 / 0.93 / 0.82 (rmse / cover90 / crps),
conditional 1.59 / 0.88 / 0.82 → 1.54 / 0.91 / 0.79, the 90% band covering
90% for the first time. On Walker Lake sampled at locations reported with
a Gaussian error, whose training noise term already absorbs that error,
integrating over the location costs accuracy — rmse 176 → 180 at an error
of 5 units and 205 → 221 at 15, coverage unchanged at 0.91–0.92 — so for
that case `BasicGP` stays the recommendation. `UncertainInputGP` is for
inputs with missing entries; uncertain coordinates remain the rare special
case, and there the noise term does the job.
* **Four parametric marginal warpings, measured as replacements for
`Spline`.** `BoxCox` (Box & Cox 1964), `YeoJohnson` (Yeo & Johnson 2000),
`Arcsinh` (Johnson 1949; Burbidge, Magee & Robb 1988) and `SinhArcsinh`
(Jones & Pewsey 2009): elementwise, closed form both ways, one to two
trainable parameters per component started at the values that make the
column most Gaussian (Box and Cox's profile likelihood, on declustering
weights where given) and refined by training. The power links keep their
exponent in `[0, 2]`: a negative exponent bounds the transformed values
above and the inverse blows up toward the bound — measured on Jura at 826
times the data's maximum on tail draws, with the mean prediction destroyed
in one arm — so it is not offered, and a Box-Cox draw below its floor
comes back as a zero grade instead. **The measurement**
(`docs/benchmarks/parametric_warpings.py`; Walker Lake, chapter 15's
model scored on 2000 points of the exhaustive truth, three seeds; Jura,
the flow gate's model on the held-out 100 sites, two seeds; rmse/sd,
crps/sd, 90% coverage of a measurement): on Walker the chapter's chain
`Scale → Softplus → ZScore → Spline(4)` scores 0.666 / 0.358 / 0.888 and
the same chain without the spline scores the same, so the spline was
buying nothing there; `YeoJohnson → ZScore` scores 0.650 / 0.347 / 0.903,
`SinhArcsinh` between two `ZScore`s 0.653 / 0.357 / 0.928, `BoxCox →
ZScore` 0.656 / 0.353 / 0.893. On Jura the chapter's `Log → RobustPCA →
Spline(5) → ZScore` scores 0.977 / 0.495 / 0.796 with tail draws reaching
**20 times** the data's maximum; `BoxCox → RobustPCA → ZScore →
SinhArcsinh → ZScore` scores 0.943 / 0.476 / 0.801 with tails at 4.8
times, `Log → RobustPCA → ZScore → SinhArcsinh → ZScore` 0.957 / 0.487 /
0.831 at 3.9 times, and a two-knot spline behind the latter 0.955 /
0.485 / 0.837. Every link's round trip sits at 1e-12 where the spline
chains sit at 1e-5 to 1e-6, and the links train 20–40% faster. `Arcsinh`
alone over-covers (0.936 on Walker) and is the zero-tolerant logarithm
rather than a normalizer. **The standing recommendation moves**: for a
single positive grade `BoxCox → ZScore` (Yeo-Johnson scored a hair
better on Walker but maps the whole line to itself, so a latent draw
below zero comes back a negative grade; Box-Cox's floor keeps the
chain's promise), for a centred column `YeoJohnson → ZScore`, for a
vector of grades
`BoxCox → RobustPCA → ZScore → SinhArcsinh → ZScore`; `Spline` stays for
saved models and as an optional two-knot refinement behind a link. The
manual's seven spline chains were switched the same day: `BoxCox →
ZScore` on Walker Lake (chapters 4, 5, 7, 11, 13, 15) and the vector
chain on Jura (chapter 16), figures and quoted numbers re-earned.
* **The release run.** The full suite, 1625 tests, green once one test
was brought back to what it meant: `test_no_variance_is_basic_gp`
compared a `BasicGP` and an `UncertainInputGP` draw for draw, and since
each node's draws are keyed by its name the two were different streams
by construction, failing since that change; both nodes are now named
alike and agree to 1e-10. The manual's run regenerated seventeen figures,
the realizations drawing new numbers now that each node keys its own and
the measurement samples sitting on rotated nodes, and every claim the
prose makes of them was checked against the fresh ones. None was
contradicted by what moved. The histograms' new statistics contradict one:
Walker Lake's `V` is not "positive, strongly skewed" but non-negative, an
eighth of it in the lowest bin, skew 0.46 under a long thin tail, and
chapter 15 now says so. Three were wrong before the figures moved, and are
corrected in chapter 16: its transformed pairs carry a normal fitted to each
column, not the standard normal the prose and `transformed_pairs`'
docstring named; its accuracy figure scores measurements, where the
table's goodness reads the simulations; and three of its seven metals are
not skewed. Chapter 13's variogram verdict is left for a measured look
(roadmap).

## version 0.6.9
* **The latent-node protocol is two primitives and one composer.** Every
node used to implement `predict` twice over — a five-tuple with
simulations, a two-tuple without, switched by `n_sim=0` — a remnant from
when simulation was optional, unevenly kept (`LinearCombination` and
`Multiply` crashed on the moment shape and worked around themselves),
and the reason the network's own moment path quietly drew random
numbers: `LinearCombination.propagate` drew one simulation per parent
and discarded it, `ProductOfExperts` forced a draw at `n_sim=0`,
`RadialTrend` asked its parent for simulations it never read — inside
every training iteration of any network carrying them under a GP node.
Now `propagate` carries the moments and stamps the per-batch state its
node's draw needs (`_sim_state`, `_explained_var` — plain attributes,
alive within one traced call, invisible to the refresh snapshot), a new
`simulate(n_sim, seed)` draws from that state, and the base-class
`predict` is the one composer pairing them. Simulations originate at GP
nodes and are carried pathwise by the operations above them, so
`simulate`'s recursion stops where the mathematics does; internal moment
queries at other locations (`GPWalk`'s stepping, a refresh) go through
stash-free doors (`interpolate`, `_walk`) and can never shadow a sweep's
state. Every duplicated moment branch is gone — one predict where there
were seventeen.
  - **The interface is one shape now**: `predict` returns
  `(mu, var, sims, explained_var)` and requires `n_sim >= 1`; `influence`,
  computed and threaded through every node and read by nothing, is
  dropped on the user's call. This closes the two-return-shapes half of
  the long-standing typing item.
  - **Bit-for-bit preserved**: a golden capture of nine networks covering
  every node class (36 arrays — deep GPWalk chain, experts, products,
  trends) is identical before and after, the draws being stateless so
  the removed waste shifted no stream. `test_node_protocol.py` pins the
  new guarantees: zero normals generated on the moment path (the
  regression that used to hide in `LinearCombination`), `simulate`
  before `propagate` refused with the rule in the message, `n_sim=0`
  refused, the four-tuple's shapes.
  - `ProjectedVGP`/`latent.fourier` keep their own protocol untouched,
  awaiting their own rewrite.
* **The continuous flow is rebuilt from the field up, and the gate's
verdict is recorded: correct, and not superior.** The old
`ContinuousNormalizingFlow` integrated two mismatched midpoint schemes
(`backward(forward(y))` missed by 7.4 in original units on Jura), carried
an ad-hoc log-determinant correction, re-ran its ten Choleskys inside
every call, placed its anchors by an **unseeded** KMeans (the one start
`set_seed` could not reproduce) and left them un-persisted, so a saved
flow reloaded broken. The new field is a fixed function: Sobol anchors
covering the `[-5, 5]` box (constructor-determined — nothing
data-dependent to persist, nothing to seed, `initialize` reduced to a
pass-through) crossed with regular time knots, the covariance separable
as `K_space (x) K_time` so `refresh` is one small Cholesky per factor,
and both directions integrate the *same* field through an adaptive
Dormand-Prince solver with the augmented `(x, log_det)` state — the
divergence analytic, the ad-hoc correction deleted. `test_cnf.py` pins
the round trip at solver tolerance, the log-determinant against the
numerical Jacobian, identity tails, save/reload, and — the trap worth
remembering — **gradients reaching every parameter**: the solver's
adjoint differentiates its state, Variables read inside the field and
its `constants`, but *cuts tensors merely captured by the closure*,
which silently detached `alpha_white` and `amp` from training in the
first draft; the field now rides `constants`. The mixing test's flow
skip is removed.
  - **The refresh hoist**: `_Warping.refresh()` is a no-op hook the
  likelihood calls once per entry point, so a warping with real state
  pays for it per call instead of per backward — the old flow refreshed
  inside every one of `integrated_backward`'s 64 node evaluations.
  - **The gate's verdict, against the recorded baselines**: round trip
  7.4 → 2.9e-2 on Jura (the residual is the marginal links' inverses
  amplifying a latent-units error that is itself at tolerance) and
  8.0e-2 → 4.1e-4 on Macpass; held-out crps/sd 0.455 on Jura — still
  the best arm, now honestly — but 0.268 on Macpass against the
  marginal chain's 0.234, at 4-10x the training and prediction cost of
  the marginal arm (an exact adaptive solve is dearer than ten broken
  midpoint steps, and prediction pays it once per noise node). A third
  experiment in a row where ELBO gains from mixing flexibility do not
  survive held-out scoring. **The standing recommendation is unchanged:
  one initialized marginal transform.** The flow is now correct
  machinery for the case that genuinely needs a learned joint
  transformation, and `docs/benchmarks/flow_warpings.py` is the fixed
  bar any future candidate — the CP-structured field, the discrete
  RQ coupling flow — must clear first.
* **Swath plots, with the two corrections that make them fair.** A swath
compares the data's mean with the model's slab by slab along one axis
— the check that *localizes* conditional bias where every score
aggregates it away — and the raw version describes the drilling: the
data mean follows the clustering, and the model mean over a whole grid
includes air and waste the data never spoke for. `prepare.swath` and
`Explorer.swath`/`Interactive.swath` fix both. The data's slab means are
**declustered** — explicit weights, else the `"declustering"` column
`container.decluster()` keeps, else cell weights computed on the spot,
the precedence every declustered consumer shares — and the model's run
only over the ground `where` names, each block at its own volume as
`grade_tonnage` counts it. With simulations the band between two
quantiles of the per-realization slab means is drawn, read a band of
rows at a time and never held whole (a test pins it); the categorical
sibling (`prepare.categorical_swath`) stacks the data's declustered
category shares against the model's mean predicted probabilities. Slabs
are of equal *width* — a slab is a place, not a value. Chapter 13 gains
the figure, after the residual variogram, with the fairness argument in
its prose.
  - **The reach, as a container column.** `assign_from_data(data,
  distance=, hull=, transform=)` writes a boolean metadata column
  naming which locations the data informs: within `distance` of a
  sample, inside the data's **concave hull** at a length `hull`, or
  both — a hull with a margin. The hull is an alpha shape from a
  Delaunay triangulation (`math.geometry.concave_hull`, simplices kept
  under a circumradius), which fills the interior between drill fences
  closer than its length, where a ball around each sample leaves a gap,
  and leaves out a notch wider than it, where a convex hull bridges
  across — both cases are tests. A `transform` from `geoml.transform`
  is how drillhole anisotropy is said (dense down the hole, sparse
  across), every length then read in the transformed units — the
  package's own idiom, chosen over per-axis lengths. Being metadata, the
  column survives Zarr, a block model's children inherit it across
  `split` and `refine`, and `where=` takes it by name.
* **Proportions comparison for categoricals.** The categorical swath
without the slabs: `prepare.proportions` and
`Explorer.proportions`/`Interactive.proportions` put the data's
**declustered** share of each category beside the model's expected
share — its mean predicted probability over the ground `where` names,
each block at its own volume — one bar pair per category, the model's
hatched. It is the global check the row-normalized confusion matrix
cannot make: a model can place every measured sample in its right
category and still call the dominant rock over ground the data never
reached. The model's side is the mean `probability` rather than a share
of realizations — a category's stored realizations are latent draws,
and turning them into labels is the likelihood's rule, not the
figure's.
* **Contact analysis, on the data alone.** The figure the hard-or-soft
boundary decision is read from, which the package had no diagnostic
for: `prepare.contact` and `Explorer.contact`/`Interactive.contact`
put a grade against its signed distance **down the hole** to the
nearest contact between two domains in the same hole — negative on the
first domain's side, positive on the second's — the samples faint
behind the binned length-weighted mean, a band between two sample
quantiles and the counts below. A step at zero with flat profiles
either side is a hard boundary; a ramp is a soft one, its width how far
one domain's estimate may borrow from the other. Samples in a hole
without the pair's contact are left out and counted; a `domain`
variable on the samples keeps a third domain beyond the far one off the
profile. To measure from, every drillhole conversion now carries the
interval's depth down the hole as a third metadata column, `DEPTH`,
beside `HOLEID` and `LENGTH`, and `get_contacts` records each contact's.
Data only, by decision: no model overlay, and the distance to a modelled
boundary surface is left for later.
* **`get_simulations` refuses what would not fit.** The one deliberate
materializer of a simulations store — continuous and vector variables,
the latter on the components' total — now raises a `MemoryError` past
`storage.DEFAULT_THRESHOLD`, the size at which a store goes to disk,
naming the two reads that work at any size (`simulation(i)` for one
realization, `simulations.row_bands()` for a band of rows). Keyed on
bytes, not backend: a container reopened from Zarr keeps every store on
Zarr whatever its size, and small data must keep working. On a block
model the same call used to ask for hundreds of gigabytes and take the
session with it.
* **Implicit surfaces, and faults as transforms.** `math.rbf.HermiteRBF`
is a parameter-free implicit surface: a polyharmonic radial basis
function field with a linear drift, zero at the points and with the
normals as its gradient (the Hermite form, cubic basis), or with each
normal turned into two off-surface points for the thin-plate and linear
bases (Carr's form). Nothing about it trains and nothing is asked per
point — normals may sit on a subset, at their own locations, or be one.
`geometry.point_normals` derives them when absent, by local PCA with the
sign propagated along a spanning tree and the root oriented toward the
surface's concavity. The fit lives in a unit-extent frame (a cubic basis
at metre scale conditions at 1e14), given normals go through a
transform's Jacobian as covectors, `max_error` selects centres greedily,
and `contour` hands the zero level set to `get_contour` as a mesh. On it,
three transforms: `ImplicitFault`, `BellFault2D` for any fitted surface
in any dimension, one extra coordinate that repels points across the
fault; `FaultDisplacement`, which restores the hanging wall by a trainable
`throw` along the fault's up-dip direction and, in three dimensions, a
`strike_slip` along its strike, tangent to the surface by construction,
so one kernel reads across it — the move is **fault-parallel flow**, each
point following the level set of the field through it by a few midpoint
steps (`flow_steps`), so material slides along a curved fault rather
than stepping straight off it (`flow_steps=0` is the straight step along
the frame at the point's foot; a frame read at the point itself sent
neighbours different ways, measured); `profile="bell"` makes the throw a
displacement profile over trainable extents along the fault's mean axes,
largest at the centre and zero at the tip lines; `drag=True` trains the
step's width as a drag zone, and `set_width` anneals it between phases
from wide, where the bound is smooth in the throw, to sharp;
`throw_from_markers(hanging, footwall)` reads the throw off one horizon
seen on both walls by Gauss-Newton on the footwall markers' implicit
surface, no bound needed — measured on a synthetic
20 m offset: held-out RMSE 0.60 against 2.37 without it, the throw read
as 20.4, at the learning rate the phased pattern uses, since the default
schedule left it at a tenth; `models.search_throw`, which chooses a
throw among candidates on the bound with the model restored between
bursts, coarse then fine with `refine=`, for the cases where the throw
does not train from zero at all (a categorical likelihood, two faults); `ImplicitFaultBlocks`, the
repulsion's twin of the network — `ImplicitFault` objects with the
same `(stopping, bounding, side)` triples, each coordinate the *trimmed*
sign `amp · sign(s) · H(side · s_j)`, a composition of implicit
functions that makes a fault that ends on another identically zero
beyond it instead of fading over a reach (in decay mode the distance to
the trimmed surface, `sqrt(s² + Σ max(0, −side · s_j)²)`, does the
trimming); and `FaultNetwork`, several
faults restored youngest first, each older surface refitted inside the
graph on the coordinates the younger ones restore, with declared abutting
relations. Every docstring cites its sources and
`docs/implicit-surfaces.md` says what is taken from whom; the only
original pieces are the concavity rule for derived normals and the
repulsion coordinate as a kernel-space fault drift. Deleted with it: the
commented-out `_RadialBasisFunction` kernels, and the `make_interpolator`
methods of `Grid3D` and `RotatedGrid3D`, which called a function that no
longer existed.
* **Fixed: a `Linear` node straight on an input gave a NaN bound.**
`Linear.refresh` built the inducing variance from the parent's inducing
*points* rather than their variance, so coordinates, negative half the
time, reached the kernel as variances and the covariance was NaN from
the first iteration. A `Linear` above a GP never saw it, the GP's
inducing values being what it multiplied. Found by rebuilding the fault
notebook, whose configuration is exactly `BasicInput → Linear → BasicGP`;
pinned by a test in `test_node_protocol.py`.
* **Fixed: NaN simulations, and so NaN predictions, from an
ill-conditioned inducing set.** `BasicGP.refresh` formed the square root
the simulations draw through as the Cholesky of `K⁻¹ − (K + D)⁻¹`, a
difference that cancels catastrophically once `K` is ill-conditioned:
behind a fault displacement the restored inducing lattice had points
0.03 apart, `K⁻¹` at 1e9 against `(K + D)⁻¹` at 1e3, and the Cholesky
came back NaN in graph mode while passing eagerly, so every simulation
and the prediction built on them was NaN in two fits out of three. The
root is now the whitened `L⁻ᵀ chol(W)` with `W = (I + LᵀD⁻¹L)⁻¹`, the
same matrix with no difference formed and `W`'s eigenvalues in `(0, 1]`
whatever `K` does. `GradientConstrainedInput` keeps its form, its
noise-free gradient rows having no `D⁻¹`.
* **A rational-quadratic backbone for `Spline`, opt-in.**
`math.interpolate.MonotonicRationalQuadraticSpline` is the monotone
rational quadratic of Gregory and Delbourgo (1982) on Steffen's knot
derivatives — a true drop-in for the monotonic cubic: same knots, same
slopes, identical at the knots and on both linear extrapolation
segments (with equal end derivatives the rational quadratic *is* the
line), so `Spline(size, backbone="rq")` changes only the shape between
knots and what that buys — an inverse that is one closed-form quadratic
root per value where the cubic spends twelve Newton passes, taken in
the cancellation-safe form that stays finite on linear segments, with
the round trip at machine precision rather than at the iteration's
5e-11 floor. `"cubic"` stays the default and always will: saved models
replay the default they were built with. `test_rq_spline.py` pins the
knots interpolated, monotonicity, the derivative against differences
inside the knots and against the end slopes outside them, agreement
with the cubic wherever both are linear, round trips both ways at
1e-9, and the default untouched; the noise-integration harness holds
the new backbone to the same log-determinant check as every warping.
One thing learned writing the derivative test: the padded
extrapolation segments span 1e6 units, so a *value* out there carries
~1e-10 of cancellation — nothing for the value, but a central
difference divides it by its step and reports a 1e-4 derivative error
that is not there. Inherited from the cubic's padding, now written
down.
  - **Measured, and it earns the recommendation for new models.** At the
  hot-path shapes (100k rows x 3, 10k x 7, traced, GPU) `backward` runs
  in 4.7 and 3.2 ms against the cubic's 7.5 and 8.2 ms, `forward` no
  slower, both round trips at machine precision; held-out on Jura and
  Walker the two backbones agree to the third decimal on rmse, CRPS and
  coverage (0.963/0.485 vs 0.964/0.485; 0.660/0.354 both), training time
  the same, and a whole prediction with its measurement samples 2.6x
  faster on Jura and 1.3x on Walker. Nothing degrades, so
  `backbone="rq"` is what a new model should ask for; the default cannot
  follow it without changing what saved models replay.
* **`TensorProductFlow`: the CP-grid field, and the strongest Jura arm
so far — still not the recommendation.** The flows now share a base
(`_ContinuousFlow`: knots, solver, both directions, the `constants`
contract) and a second representation joins the dense one: the field on
the full `(size + 1)`-dimensional lattice — a regular grid per `[-5, 5]`
axis crossed with the time knots — with the weight tensor a rank-`R`
canonical polyadic sum of per-axis vectors (plus a component axis and a
per-rank amplitude). Because the kernel is separable the field
factorizes through the CP structure into one-dimensional kernel sums,
`O(R (size * grid + knots))` per evaluation with the `grid^size * knots`
tensor never formed (about 400 parameters at Jura's seven elements,
against tens of millions of lattice entries), whitening acts axis by
axis on the factors, and the divergence is exact one axis at a time.
Every factor initializes at unit scale with the amplitude alone holding
the field near identity, so no rank can start dead. `test_cnf.py` runs
its whole battery over both representations.
  - **The gate, user's prior `rank=5`**: Jura rmse/sd **0.924** — the
  best arm outright, 4% under the marginal chain and 3% under the dense
  flow — crps/sd 0.455 tied with the dense flow, coverage 0.871; Macpass
  1.003/0.267, no better than the dense flow and still 14% behind the
  marginal chain on crps; training 800 s on Jura, 2.5x the dense flow.
  Same verdict shape, stronger Jura: **not superior on both**, and the
  standing recommendation holds.
  - **A chain's round trip is not the flow's.** The harness now reports
  three round trips, and the flows' own latent-unit numbers sit at
  solver tolerance (dense 2.4e-6, CP 5.4e-6) while the chain's max-abs
  reads 0.3 to 14.6 in the data's units: one or two tail points that a
  flow has moved into the `Spline`'s extrapolation zone, where the
  inverse crosses `1 / slope` per unit — the mechanism the
  `_OUTERMOST_SHARE` note already describes. Read the flow's number for
  the flow and the mean for the chain; the max is a tail's.
* **The flow-warping benchmark gate exists before any flow does.**
`docs/benchmarks/flow_warpings.py` — on the user's call, the bar was
built and baselined first, so the coming flow (discrete coupling or the
CNF overhaul) faces measured numbers rather than a literature argument.
Held-out rmse/sd, crps/sd, coverage, interval width, wall time and each
chain's own `backward(forward(y))` round trip, on Jura and the Macpass
assays (Ag/Pb/Zn as one vector variable, whole holes held out), against
three arms: the standing marginal chain, a `RobustPCA` route, and the
CNF as it stands. The baselines already earn their keep: **the two
datasets disagree** — on Jura today's CNF leads every held-out score
despite a back-transform that misses by 7.4 in original units where the
honest chains sit at 1e-5, while on Macpass the marginal chain wins and
the CNF's 1125-nat ELBO advantage buys nothing held-out — the same
bound-versus-held-out divergence the trained-rotation experiment
measured. Neither mixer clears the "definitely superior on both" gate,
which is the criterion doing its job; a candidate is one more factory in
`ARMS`.
* **The release-tag CI job no longer dies of its own size.** As one
pytest process the full suite killed the 16 GB GitHub runner on every
release tag from v0.6.6 to v0.6.8 — "the runner has received a shutdown
signal" mid-suite with every printed test green, the OOM signature of
TensorFlow training, matplotlib and pyvista memory accumulating across
1200+ tests plus the whole manual, with the kills landing in
`test_manual`'s stretch. The tag tier is two jobs now: the suite minus
the manual in one process, the manual's seventeen chapters alone in the
other — same coverage, each process bounded. The workflow comment
records the next lever (one subprocess per chapter) in case the manual
job ever goes the same way.
* **The manual runs against the checkout it sits in.** `docs/manual/run_blocks.py`
put nothing on the path, so launched as a script it found `geoml` only
where the package was installed — which CI does and a working checkout
does not, so `test_manual` failed every chapter at its first block on
the release run and had only ever been green where an editable install
happened to stand in. The runner now puts the repository root first on
`sys.path`, and the chapters prove the tree under test wherever they
run. The release run regenerated seventeen figures, every shape claim
checked against the fresh output (the residual variogram's high
first bin, the fans tracking the data, Portlandian's zeros), and
chapter 16's inducing-point table was remeasured on the corrected
`Linear` node: the metals' error stays flat at 0.91, the goodness
column settles 0.02–0.05 lower, the rock's accuracy still wobbles
around 0.7 and is still lowest at the largest set. Chapter 3's
ladder was spot-checked at its two smallest rungs on both datasets —
every three-seed mean within 0.01 of the recorded row, inside the
seed-to-seed spread, which is what a reformulation of `chol_r` that
changes nothing but rounding should do — and its table stands as
measured at 0.6.8.

## version 0.6.8
* **The manual's numbers are measured again, and the figures with them.**
All 17 chapters rerun on current code — the committed figures predated
the 0.6.5 MAP priors and the 0.6.6 spline initialization — and all 22
regenerated figures are committed with the prose that quotes them.
Chapter 3's capacity table now runs to 2401 inducing points, from the
three-seed sweep that answered the standing §7 question: accuracy is
flattest at about two thirds of the data count, the interval tightening
decelerates toward a floor rather than running away, and Walker Lake
improves across the whole ladder — capacity becomes resolution where the
data can pin structure, and confidence where it cannot. Chapter 16's
inducing sweep was remeasured (metals flat to the second decimal, as
before; the rock's accuracy now wobbles and is lowest at the largest
set), chapter 13's residual-variogram sentence was corrected to the
fresh figure (the shortest bin rides high — the crowded-bin caveat the
chapter already carries), and every other number-bearing prose claim
checked against the fresh output held, Portlandian's zeros included.
* **The block-model design record reruns on today's `refine`.** §11 of
`docs/variable-block-models.md` remeasured on Macpass: sixteen passes
now — the jump-levelling criterion joins from pass 3 and settles in a
long tail — landing at 848 579 blocks, 15.0x fewer than uniform, against
the straddle-only 496 591 at 25.6x; the halved saving is what §5.1
measured as a contour three times closer to the true surface.
Grade-tonnage and the 4% shell requoted (194 202 triangles, the blocks
along the surface cut to the finest size), §7.3's synthetic headline
dated to the criterion it was measured under. Found stale in passing and
fixed: the walkthrough still passed `GPOptions(seed=...)`, a `TypeError`
since 0.6.2, and reached the inducing helpers through the deprecated
`geoml.inducing` shim.
* **The last shared default kernel is gone.** `BasicGP`,
`MultiStructureGP` and the fourier module's `BasicProjectedGP` took
`kernel=Gaussian()` as a literal default, so every node built without a
kernel shared one module-level object — verified harmless today (a bare
`Gaussian` carries no trainable parameters) and armed the day a kernel
gains one, or a parameterized kernel becomes a default. The default is
`None` now, each node building its own fresh `Gaussian`. Saved models
replay their recorded constructor arguments, so nothing changes for
them; a test pins that two default-built nodes hold distinct kernels.
* **One declustering column, and everything downstream shares it.**
`container.decluster(on=, cell=)` computes cell-declustering weights and
keeps them as the metadata column `"declustering"` — a first-class
per-location column with subsetting, Zarr and export for free, which is
what metadata columns are. The census that forced it: the two existing
consumers each swept their own cell size on their own values, so the
same container could get different weights in different figures; with
the initializers joining them, the inconsistency would have multiplied.
  - **One call turns declustering on everywhere.** The `variogram`
  figure reads the stored column when present (its internal
  `variogram_score` then rides the very same weights);
  `metrics.variogram_score` — arrays in, arrays out, no container —
  gains an explicit `weights=` argument instead. Precedence everywhere:
  explicit argument > stored column > computed on the fly. `on=` names
  the variable driving the automatic cell sweep, defaulting to the only
  continuous variable and refusing to guess among several.
  - **The warping initializers start declustered.** The model fetches
  the stored column at construction and threads it down
  `likelihood.initialize` → `warping.initialize(x, weights=None)`:
  `ZScore` takes weighted moments (and weighted winsor fences when
  robust), `Spline` places its knots on the weighted empirical CDF —
  with the tail floor counted in **Kish's effective sample size** rather
  than in rows, since a region carried by many light rows is still the
  sample it weighs, and equal weights reproduce `count/(n+1)` exactly.
  Warpings with nothing to weight accept and ignore; `None` everywhere
  is the start it always was, bit for bit. The declustered start on a
  duplicated-region sample lands where the plain start on the clean
  sample does, which is the test.
  - A subset carries its parent's weights by value — the `"fold"`
  column's convention — so they are a snapshot, recomputed after
  subsetting when it matters. Said in the docstring rather than solved
  by magic.
  - **`Rotation`'s ICA is seeded from the package RNG now.** Found by a
  test threshold that moved when the batch around it changed: unseeded,
  FastICA draws from numpy's *global* state, which made the rotation the
  one data-dependent start `geoml.set_seed` did not reproduce — a gap in
  the 0.6.2 one-knob unification, closed. The affected test seeds itself
  and means one thing now.
  - Also here, the type check over the touched files: two diagnostics
  that had shipped silently with the reliability commit (bare `labels`
  access on the `_Variable` base) and the `weights` argument rebound in
  `variogram_score` against the house rule — repaired, the list clean.
  - The variogram-based kernel initialization that was planned alongside
  this is **dropped, on the user's call**: too much work for machinery
  this library exists to replace. The experimental variogram stays what
  the manual sells it as — a check, never a fitting surface.
* **A reliability diagram, on both plotting backends.** `reliability` on
`Explorer` and `Interactive`, the counting in `prepare.reliability` — the
categorical half of what `accuracy` asks of a continuous variable, and
the first of the categorical follow-ups the confusion matrix opened.
  - One curve per category: the locations binned by the probability the
  model assigned to it (**equal-count** bins — for a rare category the
  claims pile up near zero, and equal width would leave most bins
  holding nothing; pass edges for equal width), each bin's mean claim
  against the share of its locations actually measured as that
  category. The legend carries each curve's expected calibration error,
  the count-weighted mean distance from the diagonal. A constant claim
  comes back as one point rather than an error, so one degenerate
  category cannot blank the figure.
  - The same locations count as in `confusion_matrix` — the shared truth
  side now lives in `_measured_categories` — and **the predicted label
  is what says a location was predicted at all**: a category's
  `probability` initializes to zero, not to absence, so an unpredicted
  container would otherwise read as a model claiming zero everywhere.
  Caught by the test that asks an unpredicted container to say so.
  - The plotly twin keeps the bin counts in `text`, deliberately not
  `customdata`: that slot is the dashboard's contract for container
  rows, and a bin is not a location.
  - Same honesty caveat as the whole model-checking family: only honest
  on data the model has not seen, the out-of-fold container being the
  honest input. Five tests on the counting, one per backend on the
  figures.
* **geoh5 interchange, phase one: surfaces and points.** The first cut of
the geoh5 plan (the octree and block-model halves are the later phases):
`Surface3D`/`Solid3D`/`Mesh3D` and `PointData` now read and write Mira
Geoscience's workspace format, which is what **Geoscience ANALYST — a
free viewer — opens**, so `to_geoh5` turns that viewer into a 3D screen
for geoML's meshes and point predictions.
  - The dependency is an optional extra (`pip install geoml[geoh5]`,
  `geoh5py >= 0.13` — floored at the verified version, the `value_map`
  representation having moved between geoh5py releases), imported lazily
  inside `data/geoh5.py` and never before a file is asked for. CI
  installs the extra so the tests run rather than skip; without it they
  skip whole, and the package works untouched.
  - A workspace accumulates: writing into an existing file adds the
  object beside what is there, `name=` says which object to read when a
  file holds several, and `geoml.data.geoh5.contents` lists what there
  is to name. Reading a path that does not exist raises instead of
  quietly creating an empty workspace, which is what `geoh5py` itself
  would do with a typo.
  - Surfaces travel as geometry and classify on the way back through
  `mesh3d`, exactly the `from_dxf` convention — including the
  degenerate-face drop, a foreign file not being ours to trust. Points
  carry their columns off the same `_export_leaves` enumeration every
  export drives, named in the `pretty` style, with coded attributes as
  geoh5's own *referenced* data (codes shifted by one: geoh5 reserves 0
  for "Unknown" where geoML's missing is -1) and the name-to-path table
  in the object's metadata under `geoml_paths`. Imported columns become
  measured variables — float as continuous, referenced as categorical,
  "Unknown" as not measured; what the file has no room to say (which
  column was a prediction, whose tree it belonged to) is not guessed at.
  - One geoh5py fact recorded where it bit: a `Surface` *is a* `Points`
  by inheritance, so the object lookup matches on exact type — reading
  "the points" out of a workspace must not hand back a surface.
  - Nine tests, round-tripping both mesh kinds, the accumulating
  workspace, the name errors, missing values in both column kinds, and
  the paths table; `pytest.importorskip` guards the lot.
* **geoh5 interchange, phase two: block models.** `BlockSet3D.to_geoh5`
and `from_geoh5`, against geoh5's Octree object. The subclass question
the phase opened with — a `BlockSet3D` subclass in 1:1 correspondence
with geoh5 — dissolved under measurement: **the correspondence already
exists at `discretization=(2, 2, 2)`, which is the constructor's
default**, because a block's origin and size in base cells are an octree
cell's `I J K NCells` as they stand. The two facts that could have
justified the class both fell to geoh5py's own behaviour, probed before
any code was written: axis counts must be powers of two, but **partial
coverage is legal**, so export pads the counts and writes no padding
cells — nothing contaminates a round trip, no phantom blocks, and the
box comes back exact; and cell order is preserved end to end, so values
ride with no reordering. A model built any other way is refused with the
message naming the fix, never resampled.
  - **Rotation maps exactly, both directions**: geoh5 carries one
  counter-clockwise rotation about the vertical axis about its origin
  (verified numerically against geoh5py's own centroids), which is the
  negated mining-convention azimuth once the row-vector application is
  accounted for. A `RotatedBlockSet3D` with dip or rake is refused —
  there is nowhere for them to go — and a rotated octree comes back a
  `RotatedBlockSet3D` whose world centres match to the last figure. The
  pivot difference (geoML turns about its first block's centre, geoh5
  about its corner) cancels by exporting the *world* corner as the
  origin.
  - **`max_levels` rides in the object metadata**: it is refinement
  capacity, which the cells alone cannot say once every coarse block has
  been split; a foreign file without it gets the largest cell as the
  root.
  - **A foreign file is validated, then completed.** Cells must be
  aligned power-of-two cubes free of overlaps — `dyadic_overlaps` in
  `math/geometry.py`, one ancestor lookup per cell, since aligned dyadic
  cubes are disjoint or nested and never partial — and whatever they do
  not cover inside their own box is filled with unvalued blocks by
  `dyadic_complement` (top-down, largest aligned cells first), a
  metadata column named `imported` marking the difference: the
  always-full design, not bent for the vendor octrees that carry only
  the domain of interest. Both helpers are the lattice-validation core
  the CSV importer item was scoped to need, built once here. An octree
  written with its vertical axis running downward — origin at the top,
  negative w, common in the wild — is normalized on the way in; a
  flipped *horizontal* axis under a rotation would compose a reflection
  no rotated block model can hold, and is refused.
  - Nine more tests: refined and rotated round trips whole (geometry,
  levels, values, box), the two export refusals, the partial fill, the
  upside-down file, the overlap and reflection refusals.
  - Also here, found by running the type check over the touched files:
  two diagnostics latent in `blocks.py` since the 0.6.7 contour rewrite
  (an unannotated `_contour_column` contract and a `cap` narrowing the
  checker could not see) — repaired, the file list is clean again.
* **geoh5 interchange: the `Workspace` object, and replace-on-rewrite.**
From the first real ANALYST session: the files loaded — which also
confirms the rotation sense and the partial-coverage padding against the
actual viewer — but one file per object opens as one *project* per
object, and a model's pieces belong together. So
`geoml.data.geoh5.Workspace(path)` opens (or creates) one file and every
`to_geoh5`/`from_geoh5`/`contents` now takes it in place of a path — a
context manager, the file opened once for a whole model's exports
instead of per call, readable back through the same open handle.
  - The workspace's name, as ANALYST shows it, **is the file's name**:
  geoh5py accepts a display name at creation and does not persist it —
  measured, it reads back as "GEOSCIENCE" — so no name argument is
  offered that would silently vanish on reload. Per-object names were
  already there (`name=` on every `to_geoh5`).
  - **Rewriting a name replaces the object** (`replace=True`, the new
  default): re-running an export script is what the workflow *is*, and
  without replacement every run doubled the project and made the name
  unreadable back. `replace=False` keeps both, said out loud in the
  ambiguity error. One geoh5py fact carried the design: entity removal
  is deferred to `close`, so the live listings keep a ghost of anything
  replaced — the wrapper remembers the removed uids and filters them,
  which is what keeps a read-after-replace honest inside one session.
  - Four more tests: a whole model through one open workspace and read
  back without closing, replacement across sessions with the new values
  winning, `replace=False` keeping both, and the in-session ghost.
* **geoh5 interchange, the remaining pieces: regular block models,
drillholes, and the workspace that reads like a dict.** The last three
items of the geoh5 plan, plus the import ergonomics the user asked for.
  - **`Workspace` is a mapping now.** Printing one lists what it holds —
  name against geoh5 kind, drillhole groups included with their hole
  counts — and `project["ore body"]` returns the geoML container the
  object's kind calls for: a Surface classifies through `mesh3d`, Points
  become `PointData`, an Octree a `BlockSet3D`, a BlockModel a
  `Blocks3D`, a drillhole — or a whole drillhole group named as one — a
  `DrillholeData`. Converted on demand, one name at a time, deliberately
  not an eager dict: a workspace can hold more than fits in memory.
  `in`, `len` and iteration over names come with it.
  - **`Blocks3D.to_geoh5`/`from_geoh5`, against geoh5's BlockModel** —
  the regular-grid sibling of the Octree. Cell data is stored u-fastest
  where geoML's grids run x slowest, so every column transposes on the
  way through, the ordering pinned against geoh5py's own centroids; a
  rotated BlockModel comes back a `RotatedBlockSet3D` with
  `max_levels=0` (there is no rotated regular-grid class, and a uniform
  rotated model is exactly that — everything works, nothing refines); a
  true tartan grid is refused with the uneven axis named, geoML having
  no container for uneven blocks. The first-edge offset travels
  separately from the origin, because it is local and must turn with
  the rotation.
  - **`DrillholeData.from_geoh5`.** Every hole a collar row, surveys
  across with **geoh5's dip convention converted** (there a vertical
  downward hole reads -90, so the database is built with
  `dip_positive_down=False`), and each named property group holding
  FROM/TO becomes one interval table of that name gathered across the
  holes — referenced columns take the categorical role, depth-associated
  readings (no interval to cover) stay out, and `name` narrows to one
  group or one hole. What comes back composites, validates and converts
  like any other drillhole database.
  - A reference page for the module joins the docs, and the `data` page
  stops advertising `RotatedBlocks3D` — a class that does not exist,
  listed since the reference was written.
* **geoh5 folders.** Every `to_geoh5` takes `folder="Surfaces/Ore"` — a
path whose segments are geoh5 *container groups*, the folders ANALYST
shows in its project tree, each created when it does not exist and
reused when it does, so repeated exports share one tree rather than
planting a second `Surfaces`. What follows from a tree follows
everywhere: `contents()`, the workspace repr and iteration come
folder-qualified (`Surfaces/Ore/hematite`; a root object keeps its bare
name); `project[...]` and every `from_geoh5` accept the qualified name,
with the bare one staying valid while it is unique and the ambiguity
error answering with the qualified alternatives; and `replace` is
**scoped to the folder**, so "hematite" under Ore and "hematite" under
Waste can each be rewritten alone. Foreign files with folders were
already readable — geoh5py lists objects flat — so this changes what
geoML writes and how names render, not what it can open. Three tests:
the tree (nesting, reuse, qualified listing, the ambiguity answer),
the scoped replace, and the qualified name reaching the classmethods.
## version 0.6.7
* **`BlockSet3D.get_contour(close=...)` returns a body again.** Reported
against a real model: `close="above"` and `close="below"` both promise a
closed shell, and a `Mesh3D` was coming back instead. Two independent
defects, both in the closing, and the second is the one the report named.
  - **The ghost shell had no diagonals.** `_ghost_shell` mirrored each
  boundary block across the faces it touched and skipped the edge and
  corner directions, on the reasoning that nothing crosses a box edge from
  inside. Nothing does — but the closing cap itself runs *along* the
  boundary, and where two face ghosts meet without the diagonal between
  them the cap reaches the shell's own edge and stops. That is a slit, and
  it is the common case rather than a corner one: `close="below"` keeps the
  region under the value, which on most models touches every face, so its
  cap ran the length of all twelve box edges and tore along each. Measured
  on a ball model, `close="below"` returned an open `Surface3D` with 178 to
  630 boundary edges in every geometry that reached the boundary — the
  open edges sitting at the ghost centres, one cell outside the box, which
  is what pointed at the missing diagonals. All 26 directions are mirrored
  now, and the same sweep returns `Solid3D` throughout.
  - **VTK's contour emits faces that bound nothing.** Where the level set
  passes exactly through a cell corner it pinches to a point, and the
  marching-cubes case covering that writes out its zero-area triangles
  anyway. They carry no geometry, but each makes an edge appear twice the
  same way round, so `reversed_edges` counts them and `mesh3d` reads the
  surface as inconsistently wound. One geometry produced 28 slivers, 4
  twinned faces and 22 non-manifold edges: closed, consistent everywhere it
  had area, and classed `Mesh3D`. `math.geometry.drop_degenerate_faces`
  welds and drops both kinds, and `get_contour` runs it before asking what
  class the geometry calls for. How many copies of a twin go is decided by its
  edges (see the sweep below), which is what keeps a doubled wall from
  being read as a flap.
  - Neither fix moves a surface that was already closing: the volumes on
  every previously-working case are unchanged to five figures.
  - Six tests in `test_blockset.py` (both sides at three supersampling
  levels, the three geometries that reach a face, an edge and a corner, and
  the pinch that produced the `Mesh3D`) and one in `test_mesh3d.py` for the
  dropping itself, including what it deliberately costs.
  - **Not fixed, and worth knowing:** the cap does not sit on the box face.
  It lands where the boundary block's value and the fill put it — the fill
  being one past the data's range — so a closed body can extend up to half
  a block beyond the model and report a volume larger than the model's own
  box: measured +2.8% on a `Grid3D` and up to +6% on blocks. This is not
  new and not specific to blocks; the grid path pads its cube with the same
  constant. Landing the cap on the face would mean giving each ghost the
  reflection of its partner's value about the contour level rather than one
  shared constant.
* **`simplify` on a closed body raised instead of simplifying.** The same
family as the contour fix above, one function further on, and reported from
the same workflow: `get_contour(..., simplify=0.5)` came back
`InconsistentMeshError: this mesh closes, but its triangles disagree about
which way is out`.
  - Decimation collapses edges, and collapsing one through a thin feature
  folds it into a **zero-thickness flap** — the same triangle twice,
  bounding nothing. Every edge of it then runs twice the same way round, so
  the constructor reads the body as inconsistently wound and refuses.
  - `_rebuilt_as` already anticipated inconsistent winding and reoriented
  the triangles as `heal()` would. **That cannot work here, and the failure
  is diagnostic**: a flap is non-manifold, VTK's orientation pass cannot
  walk across it, and it returns having spread the disagreement rather than
  settled it — measured 2 reversed edges in and 3 out on a decimated shell,
  and 16 in and 24 out in the report. So the flaps are dropped first, by the
  same `drop_degenerate_faces`, and only genuine winding is reoriented.
  Second repair now runs on the cleaned arrays rather than the mesh as it
  arrived, so the orientation pass walks a manifold surface.
  - Measured over 80 combinations — four rough fields, both sides, two
  supersampling levels, five error budgets — two raised before and none
  does now, with volumes stable across budgets to under a percent.
  - `test_mesh_operations.py` plants a flap on a box and rebuilds through
  `_rebuilt_as` directly, which is deterministic where reproducing a
  decimator artifact is not.
* **`Solid3D`'s booleans no longer call VTK, because VTK was crashing the
session.** Reported as a hard crash from `intersection` — not an exception,
a segfault: `vtkIntersectionPolyDataFilter` dies on contour-derived bodies,
which are the shapes this package exists to produce.
  - **What the design assumed, and why it could not hold.** `_combine` ran
  the exact filter first and fell back to `_implicit_combine` on an error,
  an empty answer or invalid output. A SIGSEGV is none of those: the
  process is gone, `VtkErrorCatcher` never gets a turn, and a notebook
  loses its state. So the meshes most in need of the fallback were exactly
  the ones that could not reach it.
  - **It is not about size, quality or coordinates.** Measured: a box
  against a box (12 triangles) and two spheres (1680 each) go through
  exactly; a block-model shell of **836** triangles segfaults, one of 3128
  hangs past 300 s and then segfaults. The same shells cleaned, stripped of
  slivers (they had none — smallest triangle area 1.5e-3) and decimated to
  1460 triangles crash identically, at the origin and at 1e6. No property
  measured here separates the survivors from the casualties, so no screen
  would be safe.
  - **The exact engine is therefore gone**, on the user's call, rather than
  guarded behind a subprocess. Two bodies now go straight to `_resolved`:
  the vertices say whether the surfaces cross, the disjoint and nested
  cases are answered exactly and cheaply as before, and anything that
  crosses goes to `_implicit_combine`. The cost is exactness on the cases
  VTK could do — a box against a box now answers to the grid step like
  everything else, and the warning says so. `_without_crossing` is
  `_resolved` renamed, since it is now the whole of the decision rather
  than the branch VTK left over.
  - **The fallback needed the same repair as the contour**: it ends in a
  marching-cubes contour of its distance field, and a sphere differenced
  from a sphere was coming back a `Mesh3D` with a NaN volume for want of
  dropping the faces that bound nothing. `_Attribute.get_contour` now
  drops them too, so both contour producers are clean and the implicit
  engine answers with a body.
  - `test_mesh_operations.py` combines two block-model shells three ways.
  A regression there does not fail the test — it takes the runner down,
  which is the loudest signal available and the reason the engine was
  dropped rather than guarded.
* **`heal()` did not heal the thing everything sends it.** Every mesh error
message in the module ends "heal() puts this right", and for the commonest
cause it did not: a zero-thickness flap or a zero-area sliver makes an edge
run twice the same way round, which reads as a winding failure and is the
one such failure reorienting cannot mend — the surface is non-manifold
there, so VTK has nowhere to walk. Traced step by step on a box carrying one
flap, `clean`, `compute_normals(consistent_normals=True,
auto_orient_normals=True)` and `triangulate` left all three of its reversed
edges exactly as they were, and the mesh came back a `Mesh3D` still, with
pyvista warning that its own output was invalid. `heal` now drops the faces
that bound nothing before any of that, and the same box comes back a
`Solid3D` of the right volume. An open tube still closes at `hole_size`, as
before.
  - The refusal in `_closed_body` was recommending the repair that does not
  work — "rebuild from as_pyvista().compute_normals(...)" — and now points
  at `heal()` like every other message.
* **A sweep of the mesh code: four repairs.**
  - **One welding where there were two.** Every mesh asks `open_edges` and
  `reversed_edges` of the same triangulation as it is built, and each
  welded for itself — a rounding and a `unique` over the vertices, which is
  the expensive half. `geometry.edge_defects` answers both from one
  welding: measured on 27 656 triangles, 15 ms became 11 ms and building
  the mesh 18 ms became 13 ms. It compounds, `simplify` building one mesh
  and a boolean three.
  - **Triangles that index nothing are refused where they are given.** The
  constructor checked that its arrays had three columns and nothing else,
  so an out-of-range index surfaced as `IndexError: index 99 is out of
  bounds` from inside `area` — a confusing place to meet it. It now says
  which range the triangles reach and how many points there are to reach.
  - **How many copies of a twinned face to drop is worked out on the
  surface, not per face — it took two field reports from the same model to
  land here, and the trail is worth keeping.** Dropping every copy is
  right for a zero-thickness flap and turned a doubled *wall* into a hole
  (report one: `NotClosedError` out of `simplify`). Scoring each twin
  group by its own edges — drop all copies unless some edge would be left
  on exactly one face — repaired the wall and still tore a doubled
  *patch*, because the groups couple: the middle face of a collapsed
  membrane sees every neighbour as a twin, so its own edges all look
  twice-supported and it drops while the rim stays (report two, same
  error, 32 open edges). The rule that survives predicts nothing:
  duplicated faces start out dropped, and copies are put back one at a
  time wherever the surface as it stands has an edge on exactly one face —
  the rim of a doubled patch comes back on the first pass, the middle on
  the next, once the rim's return leaves its edges half-supported. A
  detached flap stays dropped (its edges land on zero faces, which is no
  boundary), a doubled wall keeps one copy, a clean mesh is untouched.
  - **`simplify` no longer raises at all.** Decimation can break a body
  however clean its input, and `simplify` holds a remedy no other rebuild
  has: cutting less, whose error only shrinks, down to not cutting at
  all — the original is within any budget trivially. So where the rebuilt
  kind is refused it retries at a quarter of the internal bound, three
  times, and as the last resort returns the mesh as it came with a warning
  naming the triangle count. Measured over 64 rough-shell
  contour-then-simplify pipelines: zero raises, four fallbacks — the four
  that used to come out of a notebook as `NotClosedError`.
  - **The guard reaches the last two mesh producers**: `Surface3D._clipped`,
  where cutting along a surface leaves slivers wherever the cut passes near
  a vertex, and `from_dxf`, a foreign file being nobody's promise. Doing
  that made `drop_degenerate_faces` **order-preserving** — it welds only to
  judge coincidence now, and reports on the caller's own vertices — because
  welding sorts, and `from_dxf` promises a file's vertices back in the
  file's own order, which its round-trip test rightly pins.
  - **The closing cap lands on the box face.** Each ghost now holds the
  reflection of the block it mirrors about the contour level, `2*value - v`,
  which puts the crossing halfway between the two centres — on the shared
  face, which is the boundary. One shared constant far past the data's range
  put it hard against the block's own centre instead, half a block short, so
  a grade shell was **cut back** wherever it met the model's edge and its
  complement let out by the same amount. Measured against Monte Carlo
  volumes, a ball meeting the box at a face, an edge, a corner and half
  outside it: `close="above"` read −6.3%, −12.9%, −20.0% and −13.9%, and now
  reads within 1%; `close="below"` read +2.5% to +5.1% and now reads within
  0.2%. Worst of the eight, 20.0% to 0.99%. Blocks on the far side of the
  level set keep their value and make no cap, so every ghost still lands
  outside the kept region — which is what stops the surface reaching the
  shell's own outer face and leaving the body open.
  - **A correction, and the reason it is worth recording.** This same change
  was tried earlier in the day, measured, and reported as a regression that
  doubled the error. That measurement was against a box I had got wrong:
  `BlockSet3D(start, ...)` takes the first block's *centre*, so a model built
  from `[0,0,0]` with a step of 10 spans [−5, 155] and not [0, 160]. Every
  "exact" volume in that table was the wrong reference, and it reversed the
  sign of the finding — the cap was reported as bulging *out* by 10–31% when
  it was in fact falling *short*. The lesson is cheap to state and was not
  cheap to learn: **take the box from the object** (`bounding_box`), never
  from the arguments it was built with, and prefer Monte Carlo over a closed
  form whose derivation encodes the same assumption twice.
* **The mesh pipeline profiled and sped where the profile said, not where
it looked slow.** At 33k blocks and 56k-triangle shells: the boolean was
8.6 s with 92% of it inside `vtkImplicitPolyDataDistance.FunctionValue`,
`get_contour` 0.7 s, `simplify` 0.17 s — so only the boolean was worth
real work, and it is the operation the exact engine's removal made
universal.
  - **The distance queries run on a pool of forked workers.**
  `_signed_distance` splits any query past 20k points over up to 16
  processes, one locator each. Processes and not threads, and it is not a
  style choice: **VTK holds the GIL through `FunctionValue`**, measured at
  1.2x on 8 threads where forked processes reach 7.9x on the same
  1.2M-point benchmark, bit-identical. End to end the crossing boolean
  went **8.6 s to 2.9 s**; the remaining time is locator builds, pool
  spin-up and the contouring, not queries. Verified stable with CUDA live
  in the parent — the workers touch VTK and numpy alone — and Python's
  fork-in-threads `DeprecationWarning` is suppressed at that one call
  site with the reasoning in a comment, since the alternatives lose the
  race: threads sit behind the GIL, and spawned workers would import the
  package, TensorFlow and all, per pool. Platforms without `fork`
  (Windows outside WSL) take the serial path unchanged.
  - **The crossing test probes before it commits.** `_resolved` asked
  every vertex of each body which side of the other it falls on — 0.79 s
  at 55k vertices a side — when crossing, the common case, is usually
  provable from a couple of thousand. A probe of ~2k vertices a side runs
  first; the full queries are paid only when the probes come back
  one-sided, which is the only time their answer is needed in full.
  - **`get_contour` reads its column from the container**, by the path
  `_contour_column` had already resolved, instead of building the whole
  `as_pyvista` export — every corner welded, every variable's every
  attribute filled — just to read one column back out of it. On the
  one-variable profiling model that was worth little (0.05 s); the cost
  it removes scales with columns times blocks, which is exactly what a
  real categorical model carries. The `geoml_paths` label lookup went
  with it, there being no label to look up any more.
* **The implicit engine validated on real ore-body meshes, and hardened
where they broke it.** The user supplied the practical case: two closed
bodies from the Assen Fe project — an uncertainty envelope of 650k
triangles and a hematite envelope of 2.5M, several lobes each, flat
clipping walls on exact box planes, at true mine-grid coordinates. The
intersection came back an **open `Surface3D`**. Three findings, each
measured:
  - **The distance locator lies, and no oracle tells the truth.**
  `vtkImplicitPolyDataDistance` signs by the closest feature's
  pseudonormal, and on the hematite mesh it called a whole cone of points
  forty metres *outside* the body inside — -43 where +40 was true — which
  carried the boolean's zero surface out through the grid margin, where
  the contour is sliced open. Dropping the mesh's 1228 zero-area faces
  changed nothing. Replacing the sign with `vtkSelectEnclosedPoints`' ray
  casting was built, measured and **reverted**: the same 58 probes stayed
  wrong and whole columns of good ones flipped — a ray through a
  degenerate patch corrupts the parity of every point in its shadow — and
  the outputs quintupled and opened everywhere. A pseudonormal error is
  local; a parity error is a column.
  - **So closure is made unconditional instead of the field truthful.**
  The answer cannot exist outside the region box (the boxes' overlap for
  an intersection, their union for a union, the first body's for a
  difference), so the box's own signed distance — analytic, no locator —
  caps the combined field 1.5 cells out. Whatever the locators report
  inside, the zero surface cannot cross the cap. 1.5 cells rather than
  0.5 because a body's own clipping wall sits *on* the region boundary,
  and two zero surfaces closer than a cell pinch marching cubes, which
  has one crossing per edge to give.
  - **The residue is pinholes, and the engine heals them at its own
  resolution.** After the cap, the difference still returned 6 open edges
  of 350k triangles — sub-cell pinches where walls meet the cap region.
  Where the contour of the combined field is not a body, the engine now
  tries `heal(hole_size=2*step)` before answering; a pinhole is honestly
  repairable at the resolution the answer is exact to, which is the step.
  - **End state, all measured on the real pair**: intersection, difference
  and union all `Solid3D`, ~14-16 s each, and the algebra closes —
  intersection + difference matches the first body's volume to **0.05%**,
  and inclusion-exclusion for the union to 0.06%. The meshes are too large
  to bundle, so the regression test injects the locator's lie directly
  (`test_a_lying_locator_cannot_carry_the_surface_out_of_the_region`) and
  requires the boolean to close anyway.
* **`BlockSet3D.get_contour` paints and runs flying edges instead of
welding hexahedra.** The user pointed at Micromine contouring a mixed-size
block model fast and asked what the trick was; profiled at 912k blocks,
ours had no trick to miss — 9 of 11.9 s went to building the unstructured
mesh the contour ran on (welding eight corners per cell through `unique`,
then VTK's single-threaded unstructured contour at 3.8 s) rather than to
the sizes themselves.
  - The repair uses what `_cut_to_contour` already guarantees: near the
  surface every cell is at the one finest size, so the same field can be
  **painted onto slabs of a regular grid** — array writes, no welding —
  and contoured by `vtkFlyingEdges3D`, which is threaded and measured at
  0.85 s where the unstructured contour took 3.8. Slabs are capped at 8M
  cells with one ghost cell layer either side, so the corner averaging at
  a slab face sees the same neighbours the full grid would and the pieces
  weld back seamlessly; the closing ghosts paint like any cell, with the
  hollows beyond the smaller ones filled far-outside so the cap stays
  shut. A rotated set contours on its lattice and turns the finished
  vertices, exactly as its `_hex_mesh` did.
  - **What Micromine's trick was not copied**: resampling everything to a
  common coarse size is where its rounded corners and inflated limits
  come from. The painting is at the contour lattice's own resolution —
  the field is represented differently, not changed — and the volumes
  agree with the welded path to seven significant figures on every case
  measured.
  - Two numpy repairs rode along, found by the same profile: the size
  classes were looked up by `unique` over rows (void-record sort, ~1.5 s)
  and are now one integer key; and `_at_corners` summed through
  `np.add.at`, which is several times slower than the `bincount` that
  replaced it.
  - Measured at 912k blocks (base lattice 192x192x64, supersample 1):
  `close="above"` 11.9 to 8.5 s, `close="below"` 21.8 to 12.5 s, open
  contour 9.5 to 6.6 s, supersample 0 2.9 to 1.6 s. What remains is
  `_cut_to_contour`'s corner matching and the finished mesh's own
  classification welds, both numpy sorts — the next lever if contouring
  registers again.
  - **The real model then failed the painted route, and the repair is a
  router, not another patch.** On the 908k-block Assen model, every rock
  type's indicator contoured at 1e-4 came back a closed-but-inconsistent
  `Mesh3D` — 46 same-way edges of 1.2M triangles — where the welded-hex
  route had been clean on the same calls. The cause is semantic, not a
  bug in either: an indicator field crosses every cell within a whisker
  of a corner, and at fine/coarse interfaces the painted grid's corner
  values are volume-weighted where the welded mesh's are cell-equal,
  which is enough to pinch a surface that hugs the lattice. Two source
  repairs were built, measured against the real model, and reverted:
  snapping vertices to the lattice planes left 44 of the 46 bad edges
  standing, and dropping collinear zero-area faces tore 46 902 edges open
  — collinear faces are structural on a lattice-hugging surface in their
  tens of thousands. What stands instead: fields that pinch **announce
  themselves** (the share of near-level cells within a thousandth of the
  span from the level measured 0.034-0.134 on the six real indicator
  fields against 0.000-0.003 on grade fields), so past 0.01 the welded
  route is taken directly; and whichever route runs, a `Mesh3D`
  classification sends the painted result back through the welded one,
  so the routing is a cost decision and never a correctness one.
  - **End state on the real model**: all six rock types close as
  `Solid3D` where the session began with `NotClosedError`s, and the
  Hematite contour's volume matches the surface saved from it days
  earlier to five figures. The painted route serves grade-like fields at
  its measured 1.4-1.8x; indicator fields pay the welded price they
  always did, once, instead of twice.
* **`supersample` defaults to 0, and the disjoint boolean conclusion got
cheap.** Both from running the whole workflow on the real Assen model, on
the user's call.
  - The supersample's measured benefit — rounder and *closer*, worth a
  model 3.4x the size — was established on smooth fields, and the fields a
  domains workflow contours most are near-binary indicators, which are
  corner-locked either way: at 908k blocks, one level cost 3.5-5.8x the
  time and moved the volumes 0.03-0.17%. The six-rock contour loop went
  673 s to 147 s at the new default; pass `supersample=1` for a smooth
  grade at an interior cut-off, which is what the docstring now says. One
  test pins `supersample=1` explicitly, its 3% tolerance having been
  measured there.
  - Rock shells are mutually exclusive, so their pairwise intersections
  are the boolean the workflow actually runs — and a disjoint answer never
  goes to the implicit grid, it is concluded exactly, which used to mean
  querying every vertex of both meshes. Now: boxes apart conclude with no
  query at all; overlapping-box disjoint pairs pay one full scan of the
  smaller vertex set, since two crossing surfaces put vertices of *each*
  on both sides of the other and one side's scan therefore decides for
  both; and the second scan is owed only where nesting is still possible,
  which the bounding boxes say for free — plus always after an
  all-inside verdict, nesting being exactly where a crossing could hide
  from one scan. All 15 Assen rock-pair intersections: 95 s, 14 through
  the implicit grid (adjacent domains overlap by thin films of 400-8900
  m³ — real, not noise), one exactly disjoint.
* **The two contour routes are one, and the router above is gone.** The
router was an admission — the painted route disagreed with the welded
mesh on fields that hug the lattice — and closing the disagreement at
its sources turned out to dissolve it. Two sources, found in sequence on
the same real model.
  - **The painted grid now carries the welded mesh's own point field.**
  Painting cell values and letting `cell_data_to_point_data` average
  them puts volume-weighted values at every fine/coarse interface corner
  where the welded mesh's are cell-equal. So the cells are not painted
  at all any more: `_painted_contour` builds the corner table itself —
  one integer key per block corner, one vote per block whatever its size
  — and fills the interior of any block larger than one cell with the
  trilinear reading of its own eight corner means, which is exactly what
  VTK interpolates across a hexahedron, and trilinear survives
  subdivision, so the fine lattice reproduces the coarse cell's surface
  rather than resampling it. A block holding no value paints its points
  absent rather than background — unpredicted ground is not outside the
  model. This alone took the real model's worst field (BIF, 46 same-way
  edges) to a clean `Solid3D` and cut the failures from six fields in
  six to two in seven; painting points needs no slab ghost layers and
  no `cell_data_to_point_data` pass, so it is also mildly faster.
  - **The last two pinches were float32, not geometry.** Full-precision
  inspection of a surviving pinch showed every output coordinate
  quantized: VTK's image contours write single-precision points with no
  say in the matter (flying edges has no output-precision setting at
  all), and at mine-grid coordinates that is a northing of 2.8e6
  resolved in steps of **0.25 m** and any crossing within ~1e-4 of a
  lattice plane snapped onto it — both surviving pinches sat at a bench
  boundary the surface grazed, welded shut by the snap. The welded mesh
  never had the problem only because an unstructured contour inherits
  its input's float64. The image now lives in the lattice's own frame —
  origin zero, spacing one, where float32 resolves ~1e-5 of a cell —
  and the world enters after the contour, in float64. The grid path was
  checked for the same defect and is already built this way (skimage in
  the local frame, origin added afterwards).
  - **End state on the real model**: all seven fields — six rock
  indicators and the uncertainty — close as `Solid3D` straight through
  the painted route, the welded fallback firing zero times; it stays as
  the classification net it always was, a closed-but-inconsistent
  `Mesh3D` never being what a level set means. The six-rock loop runs
  52 s where the router had it at 147 (indicators paid the welded price)
  and the release began at 673. Volumes unchanged to five figures.
* **`simplify` measures on a pool of forked workers.** Profiled on the
real uncertainty shell (522k triangles), half of a `simplify(0.5)` was
the deviation measurements — 4.9 of 10.0 s in `FunctionValue`, which
holds the GIL, so threads were never an option (the boolean engine
measured that lesson already: 8 threads 1.2x, 16 forked processes 7.9x).
`_DistanceQueries` is the keep-the-pool sibling of `_signed_distance`:
the fork and the per-worker locator builds are paid once per `simplify`
call and every measurement rides them — three to six measurements, all
probing the same original. The call went 10.0 to 6.2 s, bit-identical
output; what remains is `vtkDecimatePro` itself, which is sequential by
nature. A mesh too small to repay the spin-up keeps the serial path on
one kept locator, and the boolean's own `_signed_distance` is untouched.
* **A confusion matrix, on both plotting backends.** `confusion_matrix`
on `Explorer` and `Interactive`, with the counting in
`prepare.confusion_matrix` as everything drawn twice is.
  - Rows are what was measured, columns what the model called there, in
  the variable's own label order — with any measured category the
  variable does not model appended after, so a stranger in the data gets
  a row whose diagonal can never light rather than being dropped. The
  shading is each cell's share of its measured row (categories are as
  unbalanced as rock types usually are, and raw-count colour lights the
  dominant row and hides what happens to a rare one); the counts are
  written in the cells, and the title carries the overall agreement.
  - Three kinds of location do not count, each for its own reason: a
  contact carries two measurements and neither alone is a truth to be
  right about (the `boundary` flag, the same rule `compute_metrics`
  applies); an unpredicted location has no claim to score; an unmeasured
  one nothing to score it against. All in `prepare`, so the two backends
  cannot disagree about who counted.
  - The docstrings say what every model-checking figure here says: only
  honest on data the model has not seen — at a training location the
  prediction interpolates its own measurement, and the diagonal
  congratulates the model on remembering it. The out-of-fold container
  `cross_validate` fills is the honest input.
  - `Selection` grew `_require_categorical`, the missing sibling of
  `_require_continuous`. Seven tests on the counting and one per
  backend on the figures.
## version 0.6.6
* **The kernel derivatives are exact.** `covariance_matrix_d1` and
`covariance_matrix_d2` — the point-to-direction and direction-to-direction
covariances that directional data are built on — were central differences
over a hard-coded step of 1e-3. They are now differentiated, and the way
they are differentiated is the interesting part.
  - **Differentiating the covariance matrix does not work, and cannot.** A
  covariance goes through a Euclidean distance, and `|h|` is not twice
  differentiable at `h = 0` — which is exactly the diagonal every d2 call
  has, since `self_covariance_matrix_d2` asks for a point against itself.
  Forward-mode autodiff over the matrix returns NaN there. So the kernel is
  differentiated instead: `kernelize` is a one-dimensional elementwise
  function, two nested `GradientTape`s give `f'(r)` and `f''(r)` exactly,
  and the spatial part is carried by the chain rule
  `dK/dy.u = -phi A`, `d2K/dx dy = -(psi A B + phi C)`, with
  `phi = f'(r)/r` and `psi = (f''(r) - phi)/r**2`. Both have removable
  singularities at the origin, `phi(0) = f''(0)`, and A and B vanish there —
  so the coincident case is *computed*, not stepped around.
  - Directions are pushed through the transform's Jacobian by a
  `ForwardAccumulator`, which is what keeps an anisotropy, a projection or
  a periodic transform correct without any of them declaring a derivative.
  - **Measured**, against the closed forms written out by hand: relative
  error 5e-16 where the central differences gave 2.3e-7 (d2) and 5e-10
  (d1), and 5e-16 on the derivative variance where they gave 2.5e-5 for
  Cubic and 6.7e-5 for Matern32. The error the differences carried grows
  with the square of the range — the answer shrinks as `1/range**2` while
  the rounding amplified by dividing out `1e-3` twice does not — reaching
  1.3e-4 at range 5000. **At which point the derivative block stops being
  positive definite and the Cholesky in `GradientConstrainedInput.refresh`,
  which adds no jitter at all, returns NaN.** It now factorizes.
  - Also faster, since it is one distance matrix rather than four: 4.1 ms
  to 1.9 ms for a 600x600 d2. On the fold notebook the model is unchanged
  (ELBO -125.591 either way) — the old error was far below what that
  well-conditioned case could feel, which is the honest summary of when
  this matters and when it does not.
  - **`Linear`'s directional covariances were wrong** and are now right.
  The old code measured its step about a shifted origin, which cancels only
  when the covariance depends on differences alone; `Linear` does not, so
  `dK/dy.u` came back as `(x - min(y)).u` instead of `x.u`. It now takes
  the base class's generic forward-mode route, which for a covariance with
  no distance in it is exact.
  - `point_variance_d2` loses its `step` argument, having no step any more.
  - Kernels with no derivative process are unchanged in status and changed
  in number: `Exponential` and `Spherical` have a kink at the origin, so
  the variance of their derivative is infinite. The differences reported a
  finite number manufactured by the step size; the chain rule reports one
  implied by the kernel's own `epsilon`. Both are arbitrary. Using them
  with directional data is a modelling error either way.
  - **`Product`'s directional covariances were wrong** and now follow the
  product rule. `_NodeCovariance` applies its operation to the components'
  derivatives, which is the derivative of the operation only where that
  operation is *linear* — true of `Sum`, and not of a product, where it
  returned the product of the derivatives. Measured on a case with an exact
  answer (a product of Gaussian kernels is a Gaussian kernel, with
  `1/c**2 = 1/a**2 + 1/b**2`): **98% wrong**, now exact to 9e-16. The rule
  needs the derivative in the *first* argument, which the interface does
  not offer and does not need to — a covariance is symmetric, so
  `dK/dx = transpose(covariance_matrix_d1(y, x, dir_x))`, the same identity
  that already assembles the mixed blocks in
  `full_directional_covariance_d1` and `GradientConstrainedInput.refresh`.
  `self_covariance_matrix_d2` is overridden alongside, for the same reason.
* **`Spline.backward` is a solve, not a second guess.** It used to
interpolate the knots the other way round, which is not an inverse: the
inverse of a cubic is not a cubic, so the two curves met at the knots and
parted between them. `forward(backward(y))` came back **1.3e-1** from `y`,
a tenth of a standard deviation, meaning the model inverted a different map
from the one it fitted. `MonotonicCubicSpline.invert` now solves the
forward polynomial by Newton, and the round trip is **1e-11 or better in
both directions**.
  - The interval is located once, in `y` — a monotone map puts the answer
  in the interval the query occupies among the y-knots, so the bracket
  cannot move and no step searches again. The Hermite form is converted to
  monomial coefficients once, so each iteration is a Horner pass rather
  than four basis polynomials; that is what keeps twelve steps cheaper than
  three were before it. `backward` costs 2.6x a forward pass.
  - The last correction is taken from a detached iterate, so the derivative
  is the implicit `1 / f'(t)` exactly rather than the derivative of an
  unrolled loop. Checked against a finite difference.
  - **The accuracy floor is the transform's, not the solver's**, and that
  is worth knowing when reading the tolerance: a normal-score fit leaves
  half its intervals nearly flat — 40% have a span below 1e-4 even at the
  default five knots per arm — and where the forward map compresses by `s`,
  a residual at machine precision returns magnified by `1/s`. The measured
  5e-11 floor is exactly `2.2e-16 / 1e-5`. It is information `forward`
  discarded, and no inverse recovers it.
  - Twelve iterations is the default because that is where the error stops
  falling, measured over six samples at knot counts from 11 to 161: 1e-3 at
  three steps, 1e-7 at eight, 5e-11 at twelve, unchanged at thirty-two. A
  single sample suggested three was enough, which is why the default is set
  from a sweep and not from one run.
* **The interpolators' epsilons no longer perturb the intervals that were
fine.** `w + 1e-6` in the derivative rule and `h + 1e-6` in the evaluation
guarded against a zero-width interval by shifting *every* interval; at a
knot spacing of 0.125 that is a relative error of 8e-6, which put a floor
under the spline's own self-consistency and was enough to stall the Newton
inversion above. `_safe_width` replaces only the zeros, so a legitimate
width is divided by itself. Interpolating a straight line now returns the
line to 1e-12 at every spacing tested. The base class used 1e-12 for the
same guard and the monotone subclass 1e-6, a millionfold apart with no
reason recorded; both are exact now.
* **`Spline` initializes on the data, and the projection-pursuit question
it was blocking is answered.** The warping's knots have fixed inputs on a
regular grid and trainable outputs; they used to start on a uniform
partition, which reads out as exactly that grid — the identity. So a
`Spline` began every fit with nothing to say, and a chain of
`Rotation → Spline` pairs rotated repeatedly with nothing gaussianizing
between the rotations. Measured, that initialization moved *backwards*: the
projection-pursuit index on the worst direction went 47 to 111, because
stacked rotations without a marginal transform only remix heavy tails.
  - `Spline.initialize` now fits the knots to the marginal normal-score
  transform — the empirical CDF at each knot through the normal quantile,
  which is the geostatistician's anamorphosis and PPMT's gaussianization
  step. Closed form, monotone by construction, and a *start* rather than a
  fit, as `Rotation`'s ICA already was.
  - Two compositional parameters carry the map, so it is pinned at
  `(-5, -5)`, `(0, 0)` and `(5, 5)`; each arm is rescaled to reach the
  anchors, which keeps the transform's shape and not its scale. That is the
  one approximation: on the Jura elements the index lands at 0.19 against
  0.15 for the exact transform, where the raw data reads 4.65 and Gaussian
  data of the same size reads 0.04.
  - **Because `ChainedWarping.initialize` already threads the data link by
  link, this makes a chain initialize as a projection-pursuit sweep** with
  no new machinery: each rotation runs its ICA on data the previous spline
  has gaussianized. Four sweeps reach the Gaussian null at Jura's sample
  size, not the fifteen PPMT asks for.
  - **And the measurement says to stop at one.** Trained on Jura and scored
  held out, one initialized marginal transform gives the best rmse (0.927
  against 0.933 as it was, 0.938 with no transform) and the best CRPS; a
  single rotation sweep is worse on both; two and four sweeps blow up the
  back-transform, 56 and 189 non-finite predictions of 700, since a chain
  of splines is steep in the tails and `Log.backward` exponentiates what
  comes out. The ELBO improves monotonically with sweeps the whole time,
  which is worth knowing on its own. **Those two blow-up numbers were
  mostly this initializer's own defect** — see the entry below: repaired,
  one and two sweeps are clean on the same draws and four leaves 0.2%, so
  the recommendation stands on the held-out scores rather than on
  arithmetic falling over.
  - Recorded in passing, pre-existing and unrelated to the initializer:
  `Spline.backward` swaps the two knot sets and interpolates again, which
  is not the analytic inverse of a cubic. The round trip is exact only
  where the map is straight — 1e-6 for the identity, 1e-1 at five knots per
  arm, 1e-2 at forty — and an initialized spline is curved from the first
  iteration rather than after training, so it meets that sooner.
  - `geoml/test/test_spline_initialization.py`: the anchors, monotonicity
  at the knots and densely between them, the constant-column fallback, the
  round trip against the identity that isolates whose approximation it is,
  and that a chain leaves its second rotation something to find.
* **The initializer left the map uninvertible where the data runs out, and
now does not.** Reported against a Jura prediction, as
`invalid value encountered in subtract` from `np.quantile` — which raises
only for `inf - inf`, so the simulations held infinities.
  - The knots span [-5, 5] and data does not fill that. Every knot past the
  sample's range therefore reads the same empirical quantile, asks to sit
  on top of its neighbour, and was held apart only by an absolute floor of
  1e-6 on each share. On Jura that put the outer three knots of each arm
  within 1e-5 of the anchor: a forward map essentially flat out there, and
  **a flat forward map is a vertical inverse**. A latent draw a little past
  the knots came back at 1e5, `Log.backward` exponentiated it to infinity,
  and the quantiles taken over the simulations returned NaN. At one
  standard deviation, 1943 of 140 000 back-transformed draws were
  non-finite.
  - The repair is one rule, and which segment it applies to is the whole
  point: **only the outermost segment of each arm gets a real floor**
  (`_OUTERMOST_SHARE`, 0.2 of a uniform share). `backward` locates its
  bracket first and clips every iterate into it, so a flat segment
  *between* knots costs accuracy across one interval and cannot leave it;
  past the last knot the spline extrapolates along the end segment with
  nothing to clip against. That gives an exact bound, independent of the
  knot count: the slope there is at least 0.2, so nothing comes back
  further than five units per unit past the knots. Measured at `y = 8`:
  20.0, against 1.7e5 before.
  - **Two alternatives were measured and rejected.** Continuing the
  transform linearly past the data — the statistically obvious fix — costs
  an order of magnitude of gaussianization, because the arms are rescaled
  to the anchors and the continuation eats the range the data needed
  (lognormal departure 1.6 to 20.5). Flooring *every* segment relatively
  costs a quarter of it (2.0). Flooring only the outermost costs nothing
  measurable: the Jura projection index reads 0.0426 against 0.0428 for the
  broken version, where the raw data reads 0.111 and a Gaussian sample
  0.008.
  - Training does not re-create the flatness: after 150 iterations on Jura
  the outermost gaps sit at 0.28 to 1.62, and the prediction that reported
  this is clean.
  - Four tests in `test_spline_initialization.py`: the outermost share at
  four knot counts, the extrapolation against its own bound, a mass point
  keeping the partition positive, and a `Log`-bottomed chain staying finite
  — which is the reported failure in miniature.
* **A capacity warning the manual made, withdrawn on measurement.**
Chapter 3 taught that a stationary Jura model went from 0.96 to 1.13 times
the data's standard deviation when its inducing set doubled, and explained
it by the kernel range being an unpriced point estimate that lets the field
roughen. Re-measured across 81, 169, 324 and 625 inducing points on three
seeds: **rmse/sd is flat at 0.93** and the number does not reproduce.
  - What does move is the width of the intervals, and reading *that* is
  where the trap was. `compute_metrics` scores the container's stored
  simulations — the **ground**, with the likelihood's noise integrated out.
  Against assays that leaves the noise out of every interval, so a nominal
  90% band reads 0.59 falling to 0.49; through `predict_measurements` the
  same models read **0.936, 0.926, 0.911, 0.894**. Well calibrated
  throughout, drifting gently. The artifact grows with capacity because a
  model with more capacity calls less of the variance noise, so the piece
  being omitted is larger. `cross_validate` and the `accuracy` figure were
  always right — both ask for measurements — and
  `ContinuousVariable.compute_metrics` now says so in a `Notes` section.
  - The range explanation is backwards. The fitted range does fall (3.9 to
  2.7 km across the sweep), but freezing it at the value the smallest model
  chose makes calibration *worse* at every count. It is the model
  compensating, not failing.
  - Recorded in passing, because it bears on when a MAP prior is worth
  reaching for: `range_prior=2.0` moves the fitted range by 0.003 and
  changes no score to four decimals. A log-prior does not scale with the
  data, so against ~1800 likelihood terms two scalars decide nothing.
  - Chapter 3's section is rewritten around the measured table and chapter
  16's cross-reference now matches it.
* **Two directional entry points that could not run at all.** Neither has
test coverage, which is how both rotted unnoticed; both were found while
checking the derivative work end to end.
  - `GP` with `directional_data` died in training: the branch that bypasses
  the warping set `log_derivative` to a Python float, which is float32
  against the float64 it is added to.
  - `StructuralField.predict` died writing its answer, calling `update` with
  `mean`/`variance` where a variable is filled with `average_sim` (the
  prediction) and `mean`/`variance` (the latent pair). This model has no
  likelihood and no warping to separate them, so the prediction is the mean
  itself.
  - Both now train and predict. On the fold dataset the structural field's
  potential is flat along the tangents that constrain it — slope 4e-4 rms
  against 0.76 across them — and `predict_raw_directions` returns 1e-10
  along them.
  - `geoml/test/test_kernel_derivatives.py` is new: 29 tests over the
  closed forms, the transform's Jacobian, coincident points at mine-grid
  coordinates, the positive-definiteness case above, the product rule
  against both an exact and a numerical reference, tracing with a changing
  batch shape, one direction broadcast over every point, and that the
  training gradient still reaches the kernel and transform parameters
  through a derivative of a derivative.

## version 0.6.5
* **The documentation site covers the whole public surface, and the type
check covers every module behind it.** Both had been growing module by
module; this closes them together.
  - **`data/grids.py` is annotated and checked**, the last module the typing
  workstream had left. Thirty-three diagnostics, almost all one idiom: the
  grid constructors take `step` and `margin` as either a number or one value
  per axis and rebind the parameter, so a checker follows the float branch
  down. Each converts into a differently named local now, which is the rule
  this project has now learned three times. `Grid1D` is narrowed to the
  scalar `step`/`end` its `float(step)` always required.
  - **The checked list is every user-facing module** — twenty-seven files,
  the thirteen in `geoml.__all__` and everything under them, all clean. It
  had held twelve. The gap mattered: `plots/prepare`, `explorer` and
  `interactive` were annotated back in 0.6.4 but never added to the list, so
  their annotations were read by editors and verified by nobody, and they
  had drifted to twelve diagnostics. A module annotated but unchecked is the
  worst of both worlds, and `pyproject.toml` now says so where the list is.
  - Real things the checker found while being pointed at more code:
  `math/geometry` called `np.atan2`, which only exists in NumPy 2 (now
  `arctan2`, spelled the same in every version); `viz/plotly` used
  `collections.abc` while importing only `collections`, which works until
  nothing else has imported the submodule first; `prepare.color_choices` and
  `prepare.moving_average` both declared they return an array where they
  return a tuple. `Grid3D.make_interpolator` still calls a function that
  does not exist — left as found, since wiring it to `CubicConv3DSeparable`
  or deleting it is a decision, and now flagged in place rather than only in
  a changelog entry nobody rereads.
  - **Eight new reference pages**: `latent`, `kernels`, `transform`,
  `warping`, `plots`, `viz`, `math` and `stats`, plus grids, blocks, meshes
  and variables joining the data page, which had documented only the point
  containers. The two design records written since the site was built join
  `internals`.
  - **The manual is part of the site.** A `builder-inited` hook copies
  `docs/manual/` into the source tree at build time, which is what keeps its
  relative figure links working; the copy is gitignored, so the chapters
  still live in one place and are still run from there.
  - Getting `-W` back to green took two decisions worth recording. The
  duplicate-object warning is filtered in `conf.py`, because classes here
  share one function object on purpose (`_blockdata` hands the block fan-out
  to the grid classes) and autodoc identifies a member by the qualified name
  of whoever defined it; and `stats.md` excludes the distribution methods
  TFP copies into every subclass, whose docstrings are TFP's. Nothing else
  is suppressed: a broken reference or a malformed docstring still fails the
  build, and five docstrings were fixed to keep it that way — an indented
  code example is a definition list to RST unless it says
  `.. code-block:: python`.
  - **`test_manual.py`** runs every chapter through `run_blocks.py`. It is a
  release gate only: a full pass trains real models and takes about twenty
  minutes, so it sits on the structural job's ignore list with the other
  heavy files.

* **The point-estimated parameters can carry priors now, and the important
ones do by default.** Only the variational state was ever priced by a KL;
the ranges, mixing weights and friends were optimized against the ELBO with
box bounds and nothing else. They stay point estimates — no posterior is
integrated. A parameter that declares a `prior` adds its log-density to the
training objective next to the KL, making the whole a bound on
`log p(y, theta)`: MAP, one differentiable term, and the gradient does the
rest. A model with no priors trains on bit-for-bit the objective it always
did, and a saved model reloaded and *refit* gains the defaults, since
persistence replays constructors.
  - The defaults are canonical because the network works in whitened space,
  and each accepts a number for the experienced user or `None` to switch
  off: `BasicGP(range_prior=2.0)` is a Gamma whose **mode** sits at 1 — MAP
  pulls toward the mode, so "mean 1" would actually drag ranges toward 0.5
  — falling to minus infinity as a range collapses and linearly as it
  grows; `Linear(weight_prior=1.0)` is a standard Gaussian on the free
  weights (the parameter whose count scales with the network), whose hard
  [-1, 1] walls step back to a ±10 safety net;
  `MultiStructureGP(weight_concentration="staircase")` is a Dirichlet whose
  peak puts shares in proportion to each structure's starting range, and
  its range priors peak at each structure's own staircase position rather
  than at a common 1, which would fight the ordering.
  - **Measured before shipping, and one idea died.** On Walker Lake against
  the exhaustive truth (the one dataset where overfitting is measurable
  rather than inferred), the `MultiStructureGP` priors improved every
  truth-facing number on every seed — rmse against the field 200.1 to
  199.1, variogram score 42.38 to 42.11, held-out goodness 0.642 to 0.652 —
  while the staircase *initialization* worsened all of them (206.2, 43.61):
  training never leaves that basin, where a uniform start finds the right
  weights with or without the prior. So the prior ships and the staircase
  start is recorded as rejected. On the chapter-16 Jura network the priors
  are neutral-to-slightly-positive: CRPS under the Linear prior beats the
  unpriored model pairwise on every seed, by under a percent, and nothing
  is ever worse.
  - `LinearCombination(per_component=True)` is new alongside this: one set
  of mixing weights per output component instead of one for the node, so
  one element can lean on a trend another ignores, with a symmetric
  Dirichlet holding each component's shares near equal until its data
  argues. Off by default — measured neutral on Jura, whose seven elements
  evidently agree about how much trend they want.
  - Design record with the census, the MAP argument and both tables:
  `docs/parameter-priors.md`. The census is worth one line here: on the
  deep Jura network the unpriced parameters number 45 against 21 628
  priced ones, so the density ceiling measured earlier in this release was
  never about them.

* **Training can stop when the bound settles**, through the new
`GPOptions(training_tolerance=...)`. The bound is smoothed with an
exponential moving average, and training ends once its gain over the last
twenty iterations falls below that fraction of everything gained since the
call began. `max_iter` becomes a cap rather than a count. **Off by default**,
so nothing trains differently unless asked.
  - Normalizing by the progress made so far is the load-bearing part. An
  ELBO's magnitude means nothing on its own — it grows with the number of
  data points and with whatever normalization the likelihood carries — so a
  fraction of the *value* would not transfer between models. A fraction of
  the gain does, and it self-protects early on, when little has been gained
  and the threshold is correspondingly small.
  - **The comparison is over a window, not between consecutive iterations.**
  For a bound approaching its limit with time constant `tau`, a
  per-iteration test fires once `exp(-t/tau) < tolerance * tau`, so a slowly
  converging fit stops almost at once and how early depends on a `tau`
  nobody knows in advance. Measured on three recorded curves at tolerance
  0.01: a window of 1 fires after 26 to 36 iterations having kept 81-84% of
  the total gain, a window of 20 keeps 96.2-97.2%, and a window of 40 keeps
  98.1-98.6%. Twenty is the internal window, and it is not a knob: one
  number behaved the same way on every case tried, including SVI, where the
  criterion reads one value an epoch (the mean over its batches) rather than
  one per minibatch.
  - **Where it fires**, at 0.01: Walker Lake stops at iteration 118 of 600,
  the Jura seven-element model at 117 of 600, and the non-stationary Jura
  network of the skill's worked example at 130 of 400 — which is close to
  the 250 that network was given by hand. Under SVI, epoch 92 of 300.
  - **What that costs, which is the only gate that matters.** Held out, over
  three seeds each: Walker's rmse is 1.5-2.0% *worse* and its CRPS 6% better;
  Jura's rmse is 1% better and its CRPS 6.5% better. Deep Jura, one seed:
  rmse 1.4% better, CRPS 2.0% better, in 46% of the time.
  - **Calibration is the surprise.** Deutsch's goodness went from 0.49-0.51
  to 0.73-0.75 on Walker and from 0.54-0.58 to 0.77-0.82 on Jura, every seed,
  and from 0.45 to 0.57 under SVI. The last few percent of the bound buys
  sharper posteriors that held-out data does not support, which is early
  stopping doing what early stopping has always done. Worth knowing before
  reading a training curve as something to maximize.
  - Two behaviours worth stating because they are deliberate. A run whose
  bound goes to NaN **never satisfies the test**, so it goes to its cap and
  leaves the NaNs in the log where they can be seen, rather than stopping and
  reporting success. And a call that begins already converged has nothing to
  take a fraction of, so it also runs to its cap: the rule can end a phase of
  training, never skip one. That is what keeps the phased pattern
  (`train`, `set_learning_rate`, `train`) working, since each call is judged
  from its own starting point.
  - `cross_validate` needs no argument for this: each fold is rebuilt from
  the saved model, options included, so a tolerance set on the model sizes
  every fold's refit instead of the hard-coded 200.

* **The `geo-ml` skill gained the non-stationary multivariate recipe**, from
a notebook verified end to end: `08_Jura_non_stationary.ipynb` joins the
references (stripped of outputs, 5.6 MB to 20 kB) and a new worked example
sits beside the categorical one. The pattern it records is the one that was
missing — how a categorical variable *influences* a numerical one, and how
to make a model non-stationary without leaving the API.
  - `Linear(cat, size=n, unit_norm=False)` → `LinearCombination(trend, num)`
  adds a trend read off the rock fields to the grades. `unit_norm=False` is
  the load-bearing argument: it lets the mixing weights shrink to zero, so
  the model can conclude the geology says nothing about an element. The
  alternative — making the categorical node a *parent* of the numerical one
  — is a genuine deep GP and a much stronger commitment.
  - `BasicGP(size=2)` → `GPWalk` → `BasicGP` puts the categorical fields in
  a space the model bends, and the numerical fields read the *unmoved*
  input: the two need not share a geometry. The input transform starts small
  (`Isotropic(0.05)`) because the walked coordinates do the long-range work.
  - Measured on Jura's 100 held-out sites: metals at 0.90 times their own
  standard deviation and rock balanced accuracy 0.72, against 0.95 and 0.67
  for the stationary model the manual's case study used before. 250
  iterations is enough; 500 measures identically.
  - **A finding that corrects an earlier one.** 0.6.5's variogram work
  established that this dataset's stationary model degrades sharply with
  extra inducing points (0.96 → 1.13 from 81 to 169). The non-stationary
  network is *flat* from 259 to 1220 — five times the points, five and a
  half times the training, no measurable change. The ceiling belongs to a
  configuration, not to the method, and both the skill and the manual now
  say so rather than quoting a number.
* **TensorFlow's retracing notice is quiet for this package's own graphs**,
and the retracing it was reporting is largely gone. Two changes, and the
first is the one that matters.
  - `predict_raw`'s traced function is built with `reduce_retracing=True`.
  The batch shape is the one input that varies without meaning anything: a
  grid divides into equal batches and a short last one, and every container
  of a different size started the count again. Measured over eight
  predictions of differing size, **eight traces and 7.6 s become two and
  2.2 s**, bit-identical, and XLA agrees with the eager path either way
  (checked at `jit_predict` both ways, gap 1e-14). What still retraces —
  `n_sim`, `include_noise` — is baked into the graph and has to.
  - `geoml.math.tf.silence_retracing_notices()` drops the notice for
  `_predict_raw` and `refresh_cached`'s inner function, and is installed
  when `geoml` is imported. Call it with `False` to hear them again, which
  is worth doing if a prediction seems to be compiling rather than
  computing. The filter matches those two names only, so anything
  TensorFlow says about a user's own `tf.function` still comes through.
  - Why suppress at all, when retracing notices are usually worth reading:
  the message interpolates the repr of the function it names, and for a
  bound method that is the **entire model** — every node, every parameter —
  so one notice can run to hundreds of lines and bury whatever it lands in.
  `refresh_cached`'s function meanwhile takes no arguments and is traced
  once per network; a session holding many models (a cross-validation, the
  manual) trips TensorFlow's counter without anything being retraced twice.
  - Worth knowing, and not a bug: with `jit_predict` on and off, the
  *deterministic* columns agree to 1e-14 (`latent_mean`, `latent_variance`,
  `noise_variance`) while `prediction` does not, because it is the mean of
  the simulations and the two backends draw different random numbers. The
  gap falls as `1/sqrt(n_sim)` — 79, 19, 5.5 at n_sim 4, 40, 400 — which is
  Monte Carlo noise, and is why `test_jit_prediction_matches_the_plain_one`
  compares the latent mean.
* **The 0.6.0 aliases now say they are going away.** The ten shims left at
the pre-0.6.0 flat paths (`geoml.tftools`, `geoml.drillhole`, `geoml.random`,
…) promised "one release" in a docstring and said nothing at runtime, so
0.6.1 through 0.6.4 all passed without anyone being told. Each now raises a
`DeprecationWarning` naming where the module went, ahead of removal in 0.7.0.
  - **The notice is lazy, and that is the whole design.** `geoml/__init__.py`
  imported all ten eagerly so that `geoml.geometry` kept working as an
  attribute; warning from there would have fired ten notices at every
  `import geoml`, for the majority who never touch an old path — which is how
  a warning teaches people to ignore warnings. A module-level `__getattr__`
  (PEP 562) keeps the attribute working and moves the notice to the moment
  someone reaches for it. Verified in a subprocess: a plain `import geoml`
  emits nothing and loads no shim.
  - It is also re-issued from `__getattr__` rather than passed through from
  the shim body, because a `DeprecationWarning` attributed to library code is
  one Python's default filter *hides* — attributed to the caller, it shows.
  One notice, pointing at the line that asked.
  - **`kernels.py` was itself importing through the `tftools` shim** (three
  helpers, two of which had landed on the `math.linalg` side of the split),
  so the notice would have fired for every user on its own. Repointed at
  `geoml.math.tf` and `geoml.math.linalg` directly, and the test suite —
  which reached for `geoml.geometry`, `geoml.inducing`, `geoml.drillhole`
  and `geoml.graphviz` in nine files — now uses the current paths too. The
  last of those was found by running the suite and reading its warnings
  rather than by grep: making the shims speak is what made it audible.
  - `test_deprecated_paths.py` pins the contract: every alias resolves,
  warns exactly once, names its destination and 0.7.0, and is attributed to
  the caller; a plain import stays silent; an unknown attribute still raises.
* **`warping.Rotation` documented, and its FastICA warning silenced.** The
class had no docstring; it now says what it is — an orthogonal, volume-
preserving rotation whose matrix is trainable and **initialized by
independent component analysis**, putting the axes along the directions of
maximum non-Gaussianity. That is what makes `Rotation -> Spline` the usual
pairing: the rotation finds where the marginals depart most from a Gaussian,
and the spline is applied where that departure lives.
  - The `ConvergenceWarning` sklearn raised when the ICA fit hit its
  iteration limit (visible on the Jura case in the suite) is suppressed at
  that one call, with the reason recorded: ICA is asked for a *starting
  point*, not a converged answer, since the rotation is a trainable
  parameter that training moves from wherever the fit stopped. Raising
  `max_iter` instead would slow every initialization to chase a number that
  is overwritten anyway.
  - `Rotation` and `ScaledSimplex` join `warping.__all__`, which had left
  them out — reachable as module attributes but missed by a star import.
  Every warping class in the module is now named there.
* **`warping.Log` was returning the Jacobian instead of its logarithm**, and
`ChainedWarping` was seeding its accumulator with the column count. Both are
one-line fixes to the same quantity: the second value `forward` returns is
the *log* of the Jacobian determinant, which is the only form that composes
by addition along a chain.
  - `Log.forward` computed `sum(1 / (x + shift))` where the truth is
  `-sum(log(x + shift))`, while `Softplus` and `ZScore` next to it both
  returned logs. Found while writing the manual's Jura chapter, which leads
  with `Log -> RobustPCA -> Spline`; verified against a finite-difference
  Jacobian, where `Log(2)` on `[[1, 2], [3, 4]]` reported `[1.5, 0.583]`
  against a true `[-0.693, -2.485]`.
  - **What it cost in practice was small, and worth stating precisely.**
  `Log` carries no trainable parameter, so as the *first* link of a chain
  its term is a constant that no gradient sees, and every model in the
  package and the manual used it that way. Put anything trainable ahead of
  it and the model optimizes the wrong objective. The chain's accumulator
  was likewise a constant offset of `size_in`. So no fitted model changes;
  what changes is the ELBO's reported value, and printed training curves for
  chained warpings shift down by the chain's width.
  - `test_noise_integration.py` now checks nine warpings' reported
  log-determinant against a numerical Jacobian, and pins the chain's
  addition rule and the zero for a chain of identities. Both were confirmed
  to fail on the old code before the fix landed.
  - The four that were left alone in the first pass — `PCA`, `RobustPCA`,
  `CenteredLogRatio` and `ScaledSimplex`, each reporting zero where the
  truth was something else — were finished a few days later. See the entry
  below.
* **The last four zero log-determinants say what they are worth.** Each was
reporting zero for a map that changes volume, wrong in the ELBO's value and
invisible in its gradient, so no fitted model moves and no prediction
changes; what changes is any comparison of ELBOs across warpings.
  - `PCA` and `RobustPCA` rotate and then divide by the square roots of the
  eigenvalues, so the term is `-0.5 * sum(log(eigvals))`. Measured against a
  finite-difference Jacobian on three variables: formula `-1.764258740`,
  numerical `-1.764258740`. With **fewer components than variables** there
  is no square Jacobian and no determinant to report at all, since the map
  projects rather than transforms; that case keeps its zero and now says so
  in a comment and in a test of its own.
  - `ScaledSimplex` divides each part by a constant of its own, a diagonal
  Jacobian, so the term is `-sum(log(scale))`: `3.298589068` against a
  numerical `3.298589068`.
  - `CenteredLogRatio` was the interesting one. Between arrays of `n_dim`
  columns its Jacobian is **singular**, not merely constant — the
  transformation ignores a rescaling of the whole row, so the determinant is
  exactly zero and there is nothing to report. Read as the bijection it
  really is, from the simplex onto the hyperplane where the components sum
  to zero (both one dimension smaller), the volume factor is
  `-log(n_dim) - sum(log(x))`, which unlike the others **varies with the
  row**, growing without bound as a part approaches zero.
  - **No balance matrix had to be chosen**, which was the objection that
  parked this. Any two orthonormal bases of that hyperplane differ by a
  rotation of determinant one, so the volume factor is the same in all of
  them — measured with four (the SVD basis, the classical Helmert balance
  matrix, and two random rotations) at `n_dim` 3 and 5, agreeing to ten
  decimals with each other and with the closed form, which mentions no basis
  at all. A test pins that invariance, since it is the reason the one-line
  implementation is legitimate.
  - The redundant latent direction that comes with it is the familiar
  softmax one — `backward(z + c)` is `backward(z)` — so it is
  unidentifiable and harmless rather than a defect to design around. The
  consequence for the objective is stated in the class docstring: it is a
  density on the hyperplane, comparable between compositional models and
  only loosely against a warping that is one to one.
  - Three of the four join the parametrized log-determinant test, which now
  covers twelve warpings; the log-ratio has two tests of its own for the two
  claims a numerical determinant cannot make.
* **The variogram fan was a nugget below the data, and looked like a
verdict.** `plots.prepare.variogram` drew the measurements' experimental
semivariogram against the stored realizations, which are of the *ground*
with the likelihood noise integrated out. The two are not the same
quantity, so the fan sat low at every lag by the fitted nugget and every
model read as over-smooth. On Walker Lake the shortest lag showed 8 555
against the data's 55 013.
  - The fan is now raised onto the measurements' footing before it is
  drawn. An error of its own at each location adds `(var_i + var_j) / 2` to
  every pair's contribution, so the correction is that quantity averaged
  over the pairs in each bin, read from the `noise_variance` column. Same
  example after: 54 344 against 55 013, with the fan running about 15%
  under the data through the mid-range — which is the *real* finding, a
  range fitted slightly long, previously buried under the offset.
  - **It is analytic, not simulated.** Only the noise's variance enters a
  semivariogram, never its shape, so nothing is drawn: no RNG, no seed
  inside a figure, and exact in expectation rather than approximated. A
  Monte Carlo check over 200 draws of independent per-location noise agrees
  with the closed form, and is in the suite.
  - `predict_measurements` is **not** the right source here, though it is
  the one `accuracy` uses. `likelihood.measurement_samples` adds a
  per-node *scalar* to the whole field at once, so each of its columns is a
  spatially coherent field plus a constant — exactly the right marginal per
  location, and a constant cancels out of `(y_i - y_j)`. Measured: it moves
  the fan by 2%, not by the nugget. The two figures need different things
  from the same noise, and only one of them needs it to be independent
  between locations.
  - Panels gained a `noise` key holding the per-bin correction, or None
  where the container carries no `noise_variance` (predicted with
  `include_noise=False`), in which case the fan is drawn uncorrected rather
  than refused. `residuals=True` is unaffected: it has no fan.
* **The variogram's pairs are declustered now, by default**, and this was
the larger of the two errors in that figure. Samples follow the ore, so an
experimental variogram on raw pairs describes the sampling as much as the
field. `geoml.math.geometry.declustering_weights` is the new primitive: lay
a lattice, split one vote among the samples sharing a cell, average over
shifted lattice origins so that where the lattice starts does not decide
the answer.
  - The cell size is chosen the way `declus` has always chosen it (Deutsch
  & Journel), by sweeping and keeping the departure of the declustered mean
  from the naive one — taken in absolute value, so clustering in high and
  in low values are both handled without being told which happened. Both
  ends of the sweep return the naive mean, so the extremum is interior.
  - **Checked against a known truth rather than argued.** Walker Lake ships
  its exhaustive field, so the honest variogram is knowable: its 470 samples
  have a mean of 435 against the field's 278, and their raw variogram runs
  1.4× the true one at the sill and 2.3× at the shortest lag. Declustering
  (chosen cell 22.3 units) brings the mean to 291 and the average departure
  across lags from 56% to 12%, with the sill from 89 700 to 64 400 against a
  truth of 61 800. Two tests pin exactly this, and they are the reason to
  keep the exhaustive grid in the bundled data.
  - The weights apply to the fan and the sill as well as the data curve, or
  the sides would again be estimating different things. `decluster=False`
  restores the raw pairs and a number fixes the cell; panels carry the cell
  used. The shortest lag is the one bin declustering cannot mend, since the
  closest pairs exist mostly *inside* the clusters, and the manual now says
  so where it reads the figure.
  - **`metrics.variogram_score` declusters too**, given the `coordinates`
  its pairs come from: each pair is weighted by `w_i * w_j`, and
  `compute_metrics` passes them, so the number reported beside the CRPS is
  the declustered one. Its other bias stays, deliberately. The truth carries
  the measurement noise and the realizations do not, and unlike a
  semivariogram there is no constant to add to `|difference| ** p`, so
  putting the two on one footing would mean drawing noise into the
  realizations — a seed inside a metric, and a number that moves between
  calls. The docstring now says plainly that this is an estimate which never
  reaches zero, to be read as a ranking between models on the same data,
  and points at the figure for when the size of the gap is the question.
  - **The figure carries the score**, in each panel's title as `VS = ...`,
  in both backends. It is computed on the locations the figure kept and
  with the cell the figure chose, so the number and the curves are the same
  comparison; the realizations it needs are the columns the fan already
  read, kept side by side rather than re-read, which is bounded by the pair
  budget however large the container is. Panels without a fan (`residuals`,
  nothing simulated) carry `None` and title themselves as before. The score
  is over every pair of the kept locations rather than the binned ones, so
  it does not move with `max_lag` or `direction` — it judges the ensemble,
  and the curves are what the direction changes.
  - This started from the observation that the fan's remaining shortfall
  looked like preferential sampling rather than a bad model, and it was.
  With both corrections in place the fan tracks the data across the whole
  range on Walker Lake, where before the first it sat at a sixth of the
  data's curve at short lags. The figure's verdict on that model reversed
  entirely, which is the argument for being scrupulous about what goes on
  each axis of a diagnostic: an unfair comparison convicts an innocent
  model and looks like evidence while doing it.

## version 0.6.4
* **The repository is now a Claude Code plugin marketplace**, shipping one
plugin (`geoml`) whose single skill carries the package's own working
knowledge. Installed with `/plugin marketplace add italo-goncalves/geoML`
then `/plugin install geoml@geoml`; `README.md` says so.
  - The point is that an assistant writing geoML code should not have to
  infer the API from its names. The skill carries the object model, the
  module layout (which moved wholesale in 0.6.0), the workflow arc, and
  `references/notebook-style.md` -- the import aliases, the plotting
  conventions and a **tree-path table checked by execution**, every row run
  against 0.6.3 rather than written from memory. The seven tutorial
  notebooks ride along with their outputs stripped: 15 MB of `.ipynb` holds
  33 KB of code, and unstripped a single one fills a context window with
  base64.
  - It costs ~194 tokens of always-on description and is only read when it
  fires, which is the whole reason this is a skill rather than more
  `CLAUDE.md`.
  - `plugins/` sits outside the distribution: `[tool.setuptools.packages.find]`
  includes `geoml*` only, so nothing here reaches the wheel.

## version 0.6.3
* **Type annotations, and the documentation site rebuilt around them.** One
workstream, because one pass over a signature does both. The reason for
annotating at all is editor completion: hints are what an IDE surfaces
without being asked, which docstrings are not.
  - The scope is the **user-facing surface**, and the tensor internals are
  left bare deliberately: `tf.Tensor` in and `tf.Tensor` out says nothing
  about the rank, dtype or axis order that actually goes wrong in there, and
  tensorflow-probability ships no stubs, so a checker could not verify that
  half anyway. `typings/tensorflow/__init__.pyi` says so out loud -- it
  declares TensorFlow untyped, which took the first `pyright` run on
  `models.py` from 127 diagnostics (mostly `tf.matmul` overloads) to 24 that
  were all about geoML's own code.
  - `geoml/_types.py` holds the aliases the API's several-shapes arguments
  needed: `Where` (a mask, indices, or the name of a metadata column),
  `Cutoffs`, `Bins`, `PathLike`, `FloatArray`, `Labels`.
  - **The declarations paid better than the signatures.** Declaring
  `_SpatialData._n_data: int` and the `ContinuousVariable` columns closed
  nineteen of the remaining diagnostics at once, since every `np.zeros(
  container.n_data)` downstream had been reading a `None`. `models.py` is
  now clean, and three things the checker found were real: `save()` returns
  the path it wrote rather than `None`, `VGPNetwork` wants a `PointData`
  rather than any container (it reads `coordinates` and
  `get_batched_variance`), and the `variables`/`likelihoods` arguments now
  normalize on `isinstance(str)` / `isinstance(_Likelihood)`, so a tuple or
  any other sequence of names is accepted rather than silently wrapped.
  - **Docstrings are technical now**, scikit-learn style: summary,
  description, parameters, returns, raises, see-also, a brief notes,
  references, examples. The design notes and measured comparisons that had
  accumulated in them -- addressed to a maintainer, and read by users in an
  IDE tooltip -- moved to code comments, the changelog and the design
  records. `models.py` is done; the rest follow module by module.
  - **Sixteen modules are annotated and type-checked**: `models`,
  `metrics`, `storage`, `likelihood`, `kernels`, `transform`,
  `plots/prepare`, `plots/explorer`, `plots/interactive`, `data/inducing`,
  `data/containers`, `data/variables`, `data/blocks`, `data/drillhole`.
  `data/grids` and `warping` are annotated but not yet checked -- the
  first still has numpy-stub and scalar-arithmetic diagnostics, the second
  has its base declared and its families to go.
  - **The checker found thirteen defects, and every one was a promise the
  code did not keep** -- not a type slip, and not one a test would have
  caught, because in each case no test called that path with that input:
  `save()` returns the path it wrote rather than None; `ArrayStore.copy()`
  returns an array, not a store; `metrics.interval_score` and
  `bias_variance_decomposition` never converted the array-likes they
  document, and three metrics returned NumPy scalars where they promised
  floats; `VGPNetwork` wants a `PointData` rather than any container;
  `BlockSet3D.unpredicted` read a prediction column off variables that may
  have none; `IntervalTable.rename` keyed its roles by a value that need
  not be a string; `add_intervals` handed a set to a method taking a
  sequence, so dropped holes reordered the rest; `_Warping.forward` and
  `backward` returned None instead of refusing, so an unimplemented warping
  failed three frames away; `OrderedGaussianIndicator` takes a *count* of
  levels; `Anisotropy3DMath` declared integer angles that
  `Anisotropy3DDynamic` computes as floats; and `Grid3D.make_interpolator`
  calls a function that does not exist (left as found, filed with the RBF
  item -- wiring it to `CubicConv3DSeparable` or deleting it is a decision).
  - Two design changes came out of it. `prepare.continuous_parts` names the
  kind of variable a figure needs, in place of four copies of a `getattr`
  idiom; and `_Variable._sim_store()` is the one place that asks for a
  simulations store, so a variable that was never allocated says so instead
  of raising from `NoneType` inside a batch loop. The grid constructors keep
  their `step` argument and their `step_vector` apart, which is what makes
  the argument's type stateable at all.
  - **The documentation site is rebuilt.** The five-file `sphinx-quickstart`
  skeleton and the 94 tracked build artifacts (a stale HTML build of the
  pre-0.6.0 layout, with a vendored theme and its fonts) are gone. Sphinx +
  MyST + autodoc: a Markdown front page with a worked Walker example, an API
  reference that grows as modules are annotated, and the design records
  included from `docs/*.md` rather than copied. A new `docs` workflow builds
  it with warnings as errors on every push, runs `pyright` beside it, and
  publishes to GitHub Pages on a release tag; the README carries the badge
  and the worked example.

* **The mixture likelihood, settled: one family, several scales, and the
mixture taken over the row.** Four changes, all of them decisions the
first implementation left open or got half right:
  - **It was fitting one model and diagnosing another.** `log_lik` took
  the mixture per *cell* -- a component chosen independently for each
  column, sharing one weight -- while `responsibilities` took it per
  *row*. The two coincide on one column, which is everything that had
  been measured; on a two-column toy they differ by 1.14 nats, one
  calling a row bad and the other calling one of its columns bad. The row
  is right for a vector or compositional variable, whose columns are one
  observation in sample space: a measurement wrong in one component is a
  wrong measurement. So the densities are multiplied across the columns
  before the components are weighted, and because that no longer
  factorizes, a mixture on a vector variable takes its latent expectation
  over the joint posterior samples rather than each column's own
  quadrature (`_column_quadrature`; a scalar mixture keeps Gauss-Hermite,
  where the two readings are the same thing and the quadrature is exact).
  - **One family, built by the mixture.**
  `Mixture(warping, n_components=2, family="gaussian", separation=3.0)`
  replaces the list of hand-built component likelihoods -- a **breaking
  change**, taken deliberately. Mixing families was never sound: a
  Student's t is itself a scale mixture of Gaussians, so a
  Gaussian-plus-Student mixture is an unidentifiable reparameterization
  of a scale mixture, and shape is the warping's job in this package
  anyway. Every contaminated-noise GP in the literature (Kuss 2006,
  Stegle et al. 2008, and the 2024 sparse variational version) is
  same-family scale inflation. With the family known, the sharp edge that
  needed a docstring warning -- symmetric components never pull apart --
  is closed by construction: each family declares which parameters carry
  its width and with which exponent (`_WIDTH_PARAMETERS`: a Gaussian's
  `noise` is a variance, so it moves with the square; an
  epsilon-insensitive `c_rate` is a rate, so it moves with the inverse;
  a Student's `df` is shape and does not move), and the components are
  spread by `separation` at construction, bounds moving with them where a
  ceiling chosen for one noise would clamp the wide one back. The
  contamination test that used to hand-set `noise=9.0` now passes on the
  default construction alone. `Gamma` is refused as a family, with the
  reason: its spread is tied to its mean.
  - **Contamination is declared, not assumed.** The default is now
  `contamination=[False] * n_components` -- the mixture is a noise model
  first, and nothing is silently excluded from the ground. Marking a
  component says its readings replace a measurement rather than report
  one, and only then does the ground part company with the measurement.
  - **`noise_variance` is of a measurement again**, as its own docstring
  always claimed. It was the inlier-only spread, so `spread_check` scored
  a model as over-confident for correctly calling a row contaminated. The
  nodes now carry two weightings through one fold -- the genuine
  components renormalized for the value, the mixture's own for the spread
  -- and the second moment is taken **about the reported value**, which
  is what a residual is measured from (`E[(y - prediction)^2]`, exactly
  the extra `(mean_full - mean_genuine)^2` the contamination shifts by).
  With nothing declared as contamination the two weightings are equal and
  this is the ordinary noise integral. Cross-validation was never
  affected: it scores through `predict_measurements`, which always kept
  the full mixture.
* **Responsibilities are filed on the variable**, as a dict family keyed
by component (`assay/responsibilities/0`, `.../1`) -- the same shape as
quantiles and cut-off shares, so the data frame, the pyvista export, the
Zarr round trip, subsetting and `select("**/responsibilities/*")` all
have it off one declaration. `VGPNetwork.responsibilities(newdata)`
computes the latent moments itself (no prior `predict`, no stale-column
trap), skips every variable whose likelihood is not a mixture, leaves a
row without a measurement missing, and takes `store=False` to look
without writing. Read it out-of-fold: at a training location the model
interpolates its own measurement, so a row's own responsibility
understates it -- the honest version is the container `cross_validate`
returns.

## version 0.6.2
* **Cross-validation, whole: folds that mimic the task, a driver that
never retrains from scratch, and intervals held to their word.** Four
pieces, one pipeline (design record and measurements in
`docs/cross-validation.md`):
  - `spatial_k_fold(test_data, k, groups=...)` works now, and differently
  from the prototype it replaces: discrete groups that are never split (a
  drill hole stands or falls together; k-means atoms otherwise),
  agglomerated by cutting a Ward dendrogram of group centroids at every
  count and keeping the cut whose held-out-to-training nearest-neighbour
  distances best match -- Wasserstein -- the distances from the *actual
  prediction target* to the data (Linnenbrink et al., 2024). The
  soft-membership optimizer matched the distributions perfectly while the
  folds were spatially wrong; ~n·k continuous degrees of freedom was the
  overfit, and discreteness is the fix. Writes a `"fold"` metadata column
  (`name=` renames it, so two labellings can sit side by side).
  - `models.cross_validate` is the VGP translation of kriging's
  fixed-variogram cross-validation: the trained model saved once, each
  fold a copy rebuilt around the reduced data, its variational state --
  where the data lives -- re-initialized so it is *structurally* ignorant
  of the held-out rows, everything else frozen, a short refit, and the
  held-out rows predicted into one shared container that ends the loop
  fully out-of-fold. Scored on measurements, per fold and pooled (rmse,
  mae, bias, crps, goodness). Measured on Walker, 5 spatial folds:
  fresh-variational at 200 iterations matches a 400-iteration scratch
  retrain within a few percent (rmse 238 vs 245) at 2.3x less cost --
  while *warm-starting* scores better than the honest gold itself (231),
  which is the residual memory of the held-out data surviving 200
  iterations of supposed forgetting, and is why fresh initialization is
  the default rather than a knob.
  - `models.conformalize` on top: split conformal on the out-of-fold PITs
  the driver leaves behind, a monotone map from the coverage an interval
  should have to the level it must be cut at, with the finite-sample
  guarantee -- and its limits said out loud: folds that mimic deployment
  are what the exchangeability is worth, the intervals are of
  measurements, and no repair reaches past the ensemble's own range.
  - The variogram joins the figures, in both backends: the data's curve
  with one thin curve per realization on the same pairs -- the
  spatial-continuity check the marginal figures cannot make -- with
  directions, `residuals=True` for what the model missed, deterministic
  pair budgeting, and realizations read one column at a time.
  `metrics.variogram_score` (Scheuerer & Hamill) is its number, and
  `rmse`/`mae`/`bias`/`crps` join the metrics for the fold reports.
  `ContinuousVariable.compute_metrics` now reports the probabilistic
  scores beside the point errors it always had: bias, CRPS, goodness and
  the variogram score, all off the stored simulations.
* **The back-transform takes all realizations at once.** Prediction with
`include_noise=True` at high `n_sim` had become the slow step, and the
arithmetic was innocent: the warping's backward ran through a `map_fn`,
one realization at a time -- a sequential loop whose per-step launch
overhead was measured at 96% of a noise-free 100-simulation prediction
-- and the noise integration paid that loop again for every quadrature
node, 8 elementwise and 64 for a mixing warping: 6400 sequential little
ops at `n_sim=100`. The realization axis is now folded into the row
axis, so the backward runs once over `n x n_sim` rows -- exact, a
warping acting on each row alone, and the peak tensor unchanged.
Measured on the Walker 78k grid: `n_sim=100` with noise **14.1 s to
0.40 s**, without 6.6 to 0.36; `n_sim=20` with noise 6.7 to 0.26.
Integrating the noise now costs a tenth on top of a prediction instead
of multiplying it, and the node-by-node fold keeps its memory promise
untouched. One regression caught on the real Macpass model and fixed the
next day: the reshape assumed the backward keeps its width, which a chain
holding a PCA does not (3 latent columns back to 4 composition parts) --
the width now comes from the warping's own declaration, and a test pins
the width-changing case the suite's square fixtures had missed.
* **Experts may keep their own counsel.**
`GPOptions(expert_propagation="independent")` lets each expert of a deep
network predict its own inducing set alone, where the default
(`"consensus"`, the historical behavior) predicts every set from every
expert and combines by precision weighting -- the network's one O(K^2)
step. Measured on a deep Walker model and a 3000-point synthetic:
training 1.6x faster at 5 experts growing to 6.3x at 40 (the consensus
cost quadruples per doubling of K, the independent cost doubles), and
prediction up to 8x (54 s down to 6.8 s on a 6.4k grid at K=40).
Duplicated inducing points in overlapping sets do genuinely diverge --
several latent standard deviations, where the consensus made them
identical by construction -- and the data-side weighting in
`interpolate`, which is untouched, arbitrates: quality lands within a
few percent of consensus on Walker (four seeds) and ahead of it on the
synthetic at 20 experts, where the consensus coupling of every expert's
parameters appears to slow optimization. One option in `GPOptions`
governs every `BasicGP` in the network at once, read at trace time
through the same context-flag pattern as `qmc_simulations`; the traced
refresh and the prediction dispatcher are keyed by it, so flipping the
option on a live model takes effect at the next call and flipping it
back reproduces the original numbers. Single-layer networks are
untouched -- below a terminal node the propagation never runs.
* **`RobustPCA` initializes quietly.** scikit-learn's FastMCD chatters on
its concentration steps ("Determinant has increased" on perfectly normal
iterations) and flags a not-full-rank estimate on the way out; neither is
actionable during an initialization, so exactly those two warnings are
filtered around the fit alone, and anything else sklearn says still comes
through.
* **A variable can be derived from others, realization by realization.**
`container.derive(names, function, arguments)` builds `DerivedVariable`s --
the middle ground between metadata (a constant the models never see) and a
modelled variable: full simulations and everything built on them, with all
of the uncertainty inherited. The function is applied once per realization
-- which is what keeps a nonlinear one honest, `f(E[grades])` not being
`E[f(grades)]` -- and the prediction column is the mean of the derived
realizations. One derived variable per output name; metadata paths
(`"_metadata/density"`) come in as per-location constants; a variable
without simulations is refused, everything being realization-wise; and a
function that accepts a `simulation=` keyword receives the realization's
index, which is how a per-realization price scenario knows which draw it
is in. The walk is banded, so a block model's stores are never held whole
(pinned by the same tripwire as everywhere else). Being a
`ContinuousVariable` underneath, cut-offs, quantiles, contours,
grade-tonnage curves, subsetting and the Zarr round trip all come free --
the recipe itself is not persisted (a function does not survive a store
honestly): a reloaded derived variable is data, and rerunning the script
that derived it is the refresh. Models refuse it by name at every door
(`training_input`, `get_measurements`, `update`).
* **One realization at a time, guaranteed.** A block model's simulations
are hundreds of gigabytes, and the workflows coming (a random NSR per
realization, and anything else that walks the realizations sequentially)
need one of them without paying for all of them. `variable.simulation(i)`
already read a single column out of the store; it is now *pinned* to stay
that way -- the same tripwire that guards subsetting fails any read of a
whole `(n_data, n_sim)` store -- and its docstring carries the cost
model: only one column is ever in memory, but the store is chunked by
location, so a column read visits every chunk and walking all
realizations costs one pass per realization; anything that decomposes
over locations should read row bands instead. `compute_metrics`, the
last consumer that materialized the store (to keep only its measured
rows), now indexes those rows out of the chunks the way subsetting has
since 0.5.9, and the `get_simulations` methods say in-source that they
are the materializers, for data that fits.
* **One seed to rule them all.** `geoml.set_seed` was already what made
the initial parameters reproducible; now it is the only knob. A model's
options draw their `seed` -- the number training's Monte Carlo and the
simulation stream read through stateless sampling -- from the package
generator when they are built, so the same call that fixes the starting
parameters fixes the training trajectory and every simulation, and there
is no second seed to forget. `GPOptions(seed=...)` is gone (a
`TypeError` now -- set the attribute directly in the unlikely case a
training seed must be forced), while `options.seed` itself remains: a
saved model keeps the number it drew, since persistence restores the
options `vars` wholesale, so old saves keep their stored seed and any
saved model replays its simulations exactly on reload. A model built
without `set_seed` now varies its training draws from run to run -- as
its initialization always did, so nothing that was reproducible before
has stopped being reproducible. Every
dependency carries a lower bound, and the package declares
`requires-python >= 3.10`. Four floors are API facts: zarr 3
(`zarr.create_array` is the v3 surface the stores are built on), pyvista
0.47 (`select_interior_points`, added there as the replacement for the
filter whose rename once bit), `tensorflow-probability[tf]` 0.24 (the
extra that brings tf-keras), and vtk 9.1 -- declared as a dependency for
the first time, because `data/meshes.py` imports vtk directly rather
than through pyvista. The remaining floors are era markers, versions
comfortably older than anything verified, so a truly ancient environment
gets a legible refusal from pip instead of a strange crash later.
* **Float64 earned its keep.** The mixed-precision idea — kernel
arithmetic in float32, Choleskys kept in float64 — was measured on the
Walker VGP and rejected, with the trail in `docs/mixed-precision.md`.
The gradients do flow through the casts (median deviation 2.6%, loss
identical to 8 digits at the same parameters), but the scheme needs
local coordinates as a matter of arithmetic (covariance errors of 1e-2
at UTM scale against 6e-7 in a local frame), needs the jitter raised to
1e-5 to survive training (1e-9 dies at once, 1e-6 halfway) -- and that
jitter moves the model sixteen times further than float32 itself does.
For all that it buys 1.1-1.2x end to end and nothing on top of XLA,
which already removed the memory traffic float32 would have halved. The
one real speed lever for prediction remains `jit_predict`: exact, 3-5x,
already shipped.
* **The tests now run themselves.** A GitHub Actions workflow
(`.github/workflows/tests.yml`) runs the structural test files -- the 600
tests that train no real model, two and a half minutes locally -- on every
push, and the full suite on release tags and on demand from the Actions
tab, minus the one test that downloads from sidc.be (a release gate should
not depend on a third-party server being up). Every run starts from a
machine with nothing on it, so `pip install -e .` is re-proved from
`pyproject.toml` alone each time, and a pyvista or TensorFlow release that
breaks something turns a commit red before any user hits it. A new test
file runs on every push until it earns its way onto the heavy list. Its
very first runs earned their keep: recent tensorflow-probability does
not install Keras support by itself, so a fresh `pip install geoml`
could not import the package, and pandas treats the Excel engine behind
`datasets.ararangua()` as optional -- the dependencies are now
`tensorflow-probability[tf]` and `openpyxl`, both of which every
environment built by hand already had by accident.

## version 0.6.1
* **Everything below the topography, in one call.** Three pieces, built
for the grade-shells-under-the-DTM workflow. A sheet can now be cut by a
terrain: it has no inside, but a single-valued sheet has an *underneath*,
so `surface.intersection(topo)` keeps the piece lying under it (and
`difference` the piece above), through the same extruded ground a body is
cut with -- a folded sheet still refuses, `"below"` not being one region.
`BlockSet3D.get_contour` gained `close=` -- `"above"`/`"below"`/`True`,
the grid's own argument -- closing a shell that runs out of the model
against its box: a shell of ghost cells mirrors the boundary blocks, each
its partner's exact size so the cap cannot tear at the box face, and the
boundary cells the cap covers join the fine-cutting like any other piece
of the surface (the first attempt left the cap tearing between
mismatched ghost sizes exactly as the method's own docstring predicts for
hanging nodes; cutting the cap's cells is the same cure the interior
always had). And `topo.clip_meshes([...])` is the batch form: one ground
body extruded once serves every cut, bodies coming back closed bodies,
sheets coming back sheets, in input order.
* **The console belongs to the user again.** A boolean the exact engine is
*allowed* to fail -- falling back is the design -- no longer prints VTK's
wall of red on the way: the error catcher keeps the messages off the
Python log (`send_to_logging=False`) and the VTK logger is held off
stderr for the attempt, restored after. What remains is the one honest
`UserWarning` naming the implicit grid's step. And importing geoml sets
`TF_CPP_MIN_LOG_LEVEL=1` (via `setdefault`, so a user's own choice wins
and `0` brings everything back), which silences TensorFlow's C++ INFO
wall -- oneDNN notices, XLA compilation, ptxas register spills -- from
about twenty-five lines at import and first prediction down to two: the
absl preamble, and the one line saying which GPU came up with how much
memory, which is the line worth keeping.
* **A mesh can be simplified to an error budget, and smoothed with its
eyes open.** `Mesh3D.simplify(max_error)` decimates to the fewest
triangles a *geometric* budget allows -- how far, in the mesh's own units,
the simplified surface may sit from the original -- so the same call means
the same thing on a coarse shell and a fine one, which a fraction of
triangles would not. The budget is enforced by measurement: vtkDecimatePro
carries the only error-bounded decimator and its own metric was measured
running 7x loose at tight budgets, so the simplified faces are probed
against the original and the internal bound tightened until the promise
holds. Measured on a contoured shell (unit steps): budget 0.02 gives 1.2x
fewer triangles at true deviation 0.017, budget 0.5 gives 9x at 0.306,
budget 2 gives 13x at 0.404 -- closed at every level, the caller's kind
kept, the kind's own invariants refusing a reduction that breaks its
promise. `get_contour(..., simplify=budget)` applies it on the way out, on
grids and block sets both. `Mesh3D.smooth(iterations, pass_band)` is
Taubin's non-shrinking filter (0.04% volume drift measured), priced
honestly in its docstring: on a block-model contour it was measured to
take a sixth of the faceting and move the surface 50% further from the
true level set, which is why no contour smooths itself and `supersample`
remains the accuracy-preserving route. `simplify` scales: a mesh past
100k triangles takes a fast quadric pre-pass first -- verified against
the original like every other step and given half the budget, so the
error contract stays global -- and the error-bounded decimator then works
a fraction of the triangles; the distance function behind the
measurements is built once per call rather than per loop pass. Measured
on an 835k-triangle shell: 17 s to 7 s, with the pre-pass leaving
better-conditioned input and the output smaller at the same budget (4.8k
against 7.8k triangles). Decimation can also leave a few triangles wound
against their neighbours -- reported from a real model as an
`InconsistentMeshError` at the rebuild -- and winding is bookkeeping, not
shape: on that error alone the triangles are made to agree and face
outward, as `heal()` would, and the build is retried once. A mesh failing
for any other reason (a solid opened, a terrain folded) still refuses,
since closing a hole or unfolding a sheet would be inventing geometry.
* **The booleans gained a second engine, and the failing cases now come
back right.** Found while measuring: VTK's exact filter produces
structurally wrong *output* on contour-derived meshes -- a contoured shell
against a box came back with 21 open and 305 reversed edges, and the
damage is not a repairable seam: not T-junctions (measured directly -- no
vertex rests on any broken edge), not coincidence (an offset cut fails the
same), not slivers (simplified inputs fail the same); the filter drops or
fabricates entire patches, beyond `heal` at any hole size and welding at
any tolerance. So wherever the exact engine fails -- errors alongside
output, a product failing the `Solid3D` invariants, or an empty answer
when the vertex-sides test says the surfaces genuinely cross --
`_implicit_combine` answers instead: each body's signed distance sampled
on a ~2M-cell grid over the region the answer can occupy, `max`/`min`/
`max(a,-b)` for intersection/union/difference, and the zero surface
contoured back. There is no seam geometry to walk, which is what makes it
robust; the price is honest (exact to the grid's step) and said out loud
in a `UserWarning` naming the step. The previously failing shell-vs-box
cut now returns a closed body within 0.11% of a Monte-Carlo reference.
The fields are evaluated in a *band*: a distance field is 1-Lipschitz, so
a coarse pre-pass (one sample per 4x4x4 fine cells) proves which fine
points can hold no zero crossing and settles their signs without a query
-- exact values survive everywhere they can matter, measured at perfect
sign agreement and zero in-band error. Each body's band is further masked
by the other's coarse field, so a small shell against a whole topography
resolves the topography around the shell alone. Measured on a 21k-triangle
shell cut by a 29k-triangle terrain: the distance sweeps went from 68 s to
under 4 s, the whole intersection from 72 s to 8 s, bit-identical output.
A simplified-proxy variant (evaluating against decimated inputs) measured
2.5x more on top and was rejected: it trades the answer's exactness at
grid resolution for speed the banding already found.
`get_contour`'s own output was never the defect -- everything it returns
passes the closed/consistent invariants at construction.
* **`BlockSet3D.get_contour` takes the tree path.** The pair of string
arguments (`variable`, `attribute="prediction"`) collapsed into the one
address the container already understands: `get_contour("metals/zn", 1.5)`
contours the component's prediction, `get_contour("g/average_sim", 1.5)`
names another column outright, and a bare `get_contour("zn", 1.5)` stays as
sugar over the same tree — resolved by a `select("**/zn")` search, and
refused with the candidates listed when the name sits in more than one
place. The `attribute=` keyword is gone (breaking; the path carries it).
Underneath, the pyvista label is looked up in the `geoml_paths` table the
export itself writes rather than reconstructed from name and role — the
last constructed-label reader in the package, which is what used to break
whenever a label's spelling changed. Errors ride the tree too: a wrong
path reports from as deep as it reached, and a composition still says
"made of components; name one of ...".
* **The mesh booleans survive mine-grid coordinates, and a failed boolean is
refused rather than guessed at.** Reported on a real case: `intersection` on
a solid with a DTM logged VTK errors ("No cell with correct orientation
found") and handed the solid back unchanged. Two defects compounded. VTK's
intersection filter works to absolute tolerances, so at UTM-scale
coordinates (~1e6) it fails on geometry that cuts cleanly at the origin —
the booleans and the sheet clip now run in a local frame (both meshes
translated by their shared box corner, rounded so the shift costs nothing,
and translated back). And a failed boolean answers with an empty mesh,
exactly what two non-crossing bodies answer — with VTK logging errors in
the legitimate cases too, so the errors cannot arbitrate. The vertices can:
a surface crossing another has vertices on both sides of it, so the
containment fallback now tests every vertex (it read one), returns the
nested/disjoint answers as before when each body lies wholly on one side,
and hands mixed sides — the case that used to come back as a wrong body
with no remark — to the implicit engine above. Regression tests cut
the same irregular terrain at the origin and at (500 000, 7 000 000):
volumes agree to VTK's own cut-line noise (~2e-6), where the old code came
back empty or unclosed.

## version 0.6.0
* **The package has a shape.** What was twenty-two flat modules is now five
subpackages and the flat survivors. `geoml/data/` holds the 7,200-line
monolith split into seven modules, each answering one question — `base` (the
container tree: errors, paths, the traversal, the attribute), `variables`,
`containers`, `grids`, `meshes`, `blocks`, `io` (the Zarr writers) — plus
`drillhole` and `inducing`, which moved in beside them because both are
data. `geoml/latent/` holds the modelling paradigms side by side:
`network.py` is latent.py as it was, `fourier.py` is projnet.py — dark on
purpose: unadvertised, untested, imported only by name. `geoml/math/` holds
`geometry` (now also owning the sub-block lattice arithmetic and
`bounding_box`, drained from the monolith under the arrays-in/arrays-out
rule), `interpolate`, and the tftools split — `tf.py` the four helpers in
everyday use, `linalg.py` the seventeen solvers parked for future work.
`geoml/stats/` holds `probability` and `random`; `geoml/viz/` holds
`plotly`, `pyvista` and `graphviz`, ending three modules shadowing the
packages they build for. Where a mesh method names a container class or a
container names the Zarr writers, the import happens late and says why.
* **Nothing a user or a saved model holds breaks.** Every old dotted path
resolves: the subpackage facades re-export what the flat modules held
(`geoml.data.PointData`, `geoml.latent.BasicGP` — the paths saved models
replay), and a one-line shim sits at each old flat path (`geoml.tftools`,
`geoml.drillhole`, ...) for one release. Saves written from here on record
the new module paths, so older geoML versions will not open them — the
reverse direction is guaranteed, that one is not.
* **The public surface is curated.** `geoml.__all__` names the thirteen
modules a user reaches for; the shims and the internals (`parameter`,
`persistence`, `storage`) stay importable but unadvertised. The everyday
names sit at the root: `geoml.PointData`, `geoml.Grid1D/2D/3D`,
`geoml.BlockSet3D`, `geoml.DrillholeData`, `geoml.VGPNetwork`, `set_seed`.
Kernels, likelihoods and warpings stay module-qualified — `Gaussian` alone
names three different things. `models.__all__` gains `refine` and
`Normalizer`, which were always public in practice; `ProjectedVGP` stays
out deliberately, keeping `fourier`'s company until it earns tests.
* **Packaging is declared once.** `pyproject.toml` (PEP 621) replaces
`setup.py`: same metadata, same dependencies, but subpackages are
discovered instead of hand-listed — the list that had to be edited on every
addition and would have been wrong five times over in this release alone.
* Removed on the way: `data.py`'s stale `__all__`, which named 15 of its
~40 public classes (no `VectorVariable`, no `BlockSet3D`, no
`GaussianData`, none of the errors). It filtered nothing while the module
was reached by attribute and broke the facade the day a star import became
load-bearing; with every import underscore-aliased, bare star semantics
exposes exactly the public surface, with nothing left to drift.

## version 0.5.9
* **A piece of data inside a container has an address.** A container holds
variables, a variable holds components or attributes, and an attribute holds
one array per location; that tree can now be named the way a file system
names a file. `container.get("assay/Zn/noise_variance")` is the column,
`get("assay/Zn")` the component, `get("")` the container itself;
`values(path)` is the array, decoded; `get("assay/Zn/quantiles/1.5")` reaches
into a dict family, with `get(path, 1.5)` as sugar; `_metadata/HOLEID` is a
metadata column, under a reserved root so a fold over the modelled columns
can leave it alone; `assay/Zn/simulations/7` is one realization, read by
indexing the store rather than materializing it. The scheme is not new — the
Zarr persistence has composed exactly these strings since it was written;
this promotes them out of the store and into the API. Design and prior art in
`docs/variable-paths.md`
* `select(pattern)` asks the tree for a set at once: `**/prediction` is every
prediction anywhere, `assay/*` one segment down, `assay/**` a subtree. `*`
does not cross a `/`; `**` spans zero or more segments; `filled=True` keeps
only columns holding something — the one thing no pattern can express. A bare
`**` deliberately does not unroll the realization axis, or a default export
of a simulated model would emit a hundred arrays per variable
* `container.tree()` prints the whole thing — every variable, component and
column, its dtype, and `empty` where nothing was ever written, which is the
question that used to take a session of reading a ParaView array list.
`status=False` skips the filled check on disk-backed models
* **One enumeration behind every export, and one spelling.** The four ways of
naming the same quantity — `assay/Zn/noise_variance` in Zarr,
`assay - Zn - noise_variance` in one pyvista path, `assay - Zn - noise
variance` in another, `assay_Zn_noise_variance` in a frame — collapse to
`render(path, style)` over one walk. Thirty-five per-class export bodies
(fourteen `as_data_frame`, twenty-one `fill_pyvista_*`) become one fold each,
which is where seven of the eight bugs in the components family lived: a
hand-written list cannot miss half of itself once it is not written by hand.
`proportions` and `divided` reach the exports for the first time, on every
path; the measured column is `au_measurements` now, not bare `au`; a column
nothing wrote is left out instead of exported empty; a collision made by
flattening (`noise/variance` beside `noise_variance`) is resolved
deterministically and warned about
* `as_data_frame(include="**/prediction")` and
`as_pyvista(include="assay/**")` choose what leaves the container with one
pattern instead of a flag per family; `simulations=` keeps its selector
meaning and composes with it. `columns="multi"` returns a `MultiIndex` level
per path segment for whoever is staying in pandas — off by default, because
written to CSV it makes several header rows that other software reads as data
* Every pyvista export now carries the metadata columns (only the block set
did before — an air code or a fold is as useful draped over a grid) and
`field_data["geoml_paths"]`, a JSON table from each array's label back to the
path that produced it: the flat spellings are not invertible, so the file
carries the mapping instead of anyone guessing
* **Subsetting no longer reads every realization of everything.** Three
nested `deepcopy`s each read whole stores — the container copied all its
variables before subsetting them, a variable its `(n_data, n_sim)`
simulations, and an attribute's back-reference dragged in every other
variable of the container. On a block model whose simulations live on disk
precisely because they do not fit in memory, any one of the three was the end
of the session. A test now watches a subset go through with a store that
raises on any whole read
* **A rebuilt variable keeps what its nodes know.** Cut-offs declared on a
composition's components were dropped by `from_variable`, so a block model
predicted from one could not compute its shares and `refine` had nothing to
split on — the third time cut-offs specifically were the casualty. Node facts
are declared (`_NODE_ATTRS`) and carried wholesale by every rebuild, so the
next fact added is carried the day it is declared
* **A category keeps the same share dicts a grade does.** `proportions` and
`divided`, keyed by the one cut-off a category has: zero on `ind_skew`, whose
zero level set the contact is. The last storage asymmetry between the two
kinds of decision, and with it `split_shares` collapses to one body and one
naming hook — a grade renders `@ 1.5` because someone declared that number, a
category stays bare because its zero is an artefact of the log-odds.
`block_shares()` labels are pinned unchanged by a test
* Subsetting a `BinaryVariable` never cut its `probability`: the old override
wrote the subset into a dead `average` attribute nothing ever read. Fixed by
the fold rather than by hand
* **The Zarr store format moves to 2** — the dict families and node facts
persist off the declarations, under the same keys `get` takes
(`v/quantiles/0.5`, not `quantile_0.5`) — and `open` now checks the format,
refusing a mismatched store with what was written and what it reads rather
than half-loading it. No shim: agreed before the work started, everything in
use being refreshed after it
* **`plots.prepare` takes paths, and the dotted form is gone.**
`"Elements/uncertainty"` where `"Elements.uncertainty"` used to be — removed
rather than aliased, refused with the replacement spelled out, since a `.`
inside a label would make a wrong guess look like a working one. The
duplicate component search in `prepare` (a near-copy of `data.py`'s, and the
original symptom of the whole problem) is deleted; the one resolver lives on
`_SpatialData`, every container inherits it, and the plots see components of
every variable kind the way `get_contour` always did
* `set_coordinates` — six hand-written lists, four missing columns — is one
walk; the subset, the carry, the frame, the fills, the persistence and the
repr all run on the same traversal, so a column or a family added to the
declarations reaches all of them the day it is added
* **Every grid and block class builds itself around data:
`from_data(data, step, margin=0.1, decimals=0)`.** `data` is any spatial
object — drillholes included, whose desurveyed cloud stands in for the
coordinates they do not have — `margin` a fraction of its extent (one number,
per side, per axis, or both), and `decimals` how many decimals the box corner
is floored to: round numbers read better on a section, flooring rather than
rounding means the margin is never eaten, and the count of steps grows to
keep the far side covered. On the rotated classes `decimals` also rounds the
fitted azimuth, dip and rake (degrees) — a grid at 47.3182 degrees is
nobody's intention — and the rounding happens *before* the box is measured,
so the data stays covered by the rounded frame
* **`RotatedBlockSet3D`: the variable-size block model, rotated.** The
lattice is `BlockSet3D`'s untouched — splitting, grouping, refinement and the
integer arithmetic all happen in the unrotated frame, which is what keeps
them exact — and the rotation is applied where coordinates leave (centres,
the sub-block fan-out a prediction reads, the exported hexahedra) and removed
where they come in (`index_data`). Every mesh test and assignment reads
sub-block positions through `get_batched_coordinates`, so geometry against
surfaces and solids works in world coordinates with nothing overridden;
`split` keeps the rotation, the Zarr round trip keeps the angles, and a model
predicts onto it unchanged
* **One `aggregate(data, variables=None, metadata=True)` replaces the nine
per-class `aggregate_numeric`/`_categorical`/`_binary`.** Each variable says
what it is and the operation follows: continuous values (and each part of a
vector) average; categories keep the label most often measured in the cell,
both sides of a contact voting; a composition is averaged and *closed again*,
a cell missing any part coming back missing whole; numeric metadata averages
and coded metadata keeps the dominant label. **What is truly ambiguous is
empty**: two labels tied for a cell name no winner, where the old aggregators
picked whichever sorted last and reported an answer that was not there. Built
on `index_data`, so a grid, a rotated grid and a block model of several sizes
all aggregate through the same body — the grids used to re-derive their cell
ids in near-duplicate pandas per dimension
* Fixed, pre-existing: `RotatedGrid3D.index_data` applied the forward
rotation where the inverse was needed, so almost nothing landed in the cell
that held it — probed: the odd node of the grid's own coordinates found its
own cell, by luck. Nothing ever noticed because everything downstream of it
raised `NotImplementedError` until the aggregates were unified
* **`container.drop(names)` removes variables.** Whole variables only: a
composition without one part is a different composition, so a component's
name is refused with its owner named — `'a' is a component of 'assay'` —
rather than half a variable being left behind
* **Interval tables can be renamed and dropped.**
`holes.rename_table("assay", "chemistry")` keeps the table's position (the
order is what `as_point_data` merges by default) and refuses a name already
taken; `holes.drop_table(name)` removes one and re-derives the bounding box
* **`recovery` is a column role of its own** in drillhole tables, between
`density` and `flag`: numeric, the share of each interval actually
recovered. It composites as a length-weighted mean — a fraction of a length
is exactly what length-weighting averages — and is never applied as a weight
to the grades, since how much a poorly recovered assay should count is a
modelling decision, not a compositing one. `as_point_data` carries it as
*metadata*, beside `HOLEID` and `LENGTH`: it describes the sample rather
than the ground, so the models never see it. The `flag` docstring loses
"recovery" from its examples, that having been the stopgap
* **`Mixture`: a likelihood whose noise comes from one of several
mechanisms.** Component likelihoods of any kind share the latent location
with a trainable simplex of proportions; the classic pair is a narrow
component for the natural short-range variability and a wide one for
contaminated measurements, which one nugget cannot tell apart — a handful
of bad assays inflates it and blurs every prediction — and which a
heavy-tailed likelihood can absorb but never *name*. The mixture names them
(`responsibilities`, AUC 0.94-0.97 on planted contamination), counts them
(the weight recovered 0.03-0.08 against a true 0.05), and recovers
clean-data accuracy from contaminated data where a Gaussian loses 30-140%
and a Student-t half of that. Every component after the first is taken as
contamination unless said otherwise, and what that means sits entirely at
prediction: training and `measurement_samples` keep the full mixture — the
data must be explained as it is, and a fresh assay can be a bad one — while
`integrated_backward` averages the ground over the genuine components
alone, a contaminated reading replacing the measurement and saying nothing
about the ground it displaced. On a nonlinear warping that exclusion is
worth +6 to +17% of bias; zeroing the contamination's variance instead of
dropping it was measured within 0.15 pp and rejected as the muddier
statement. The noise integral runs each component on its own quadrature
nodes (the new `_noise_values` hook — exact, where a joint quantile would
need root-finding), and the mixture quantile that `measurement_samples`
does need is sixty bisections of the closed-form CDF, once per trace
* **The scalar/multivariate likelihood split is gone.** One
`_ContinuousLikelihood` serves any number of components — `size` is the
warping's — and everywhere the two classes genuinely differed is decided by
`warping.elementwise`, the same flag that already chose the noise nodes:
the training expectation is Gauss-Hermite quadrature when it holds and
Monte Carlo over the latent samples when the warping mixes, and a row
missing a component is dropped whole only in that same case. The
`Multivariate*` twins remain as thin subclasses that only size the default
warping, keeping their historical parameter names and initial values so a
saved model still loads. A vector variable with an elementwise warping now
trains through quadrature rather than sampling — a better integral at the
same cost. `use_monte_carlo` is removed everywhere, having selected nothing
a user should choose; a save that explicitly recorded it no longer replays
* **`ZScore(size, robust=True)` initializes from a winsorized copy of the
data** (clipped at its [1%, 99%] quantiles, the clipped points still
counting from the fence), so a gross outlier cannot set the scale
everything else is normalized by — one was measured compressing the genuine
values into a sliver of a trainable Spline's working window before training
began, and no amount of refinement recovers from that start. Built for the
warping under a `Mixture`, whose docstring prescribes the pairing: the
pathological contamination draw went from 4.3x the clean-data error to 1.3x
with it, the healthy draws and clean data unchanged to three decimals.
Median/IQR initialization was measured and rejected — the same rescue, but
10-16% worse on clean skewed data, legitimate skew being exactly what it
misreads. `Mixture`'s warping is a required argument: the components' own
warpings are inert (frozen at registration), so the mixture's size can only
honestly come from its own
* **`GPOptions(qmc_simulations=True)` draws the posterior simulations from a
seeded-scramble Sobol sequence** — each simulation one point of a
`size x inducing`-dimensional sequence pushed through the normal quantile, so
the ensemble covers the posterior evenly rather than by chance. Measured on
the Walker Lake model at 16-256 simulations: the ensemble mean lands 7-37x
closer to the exact posterior mean the same call reports (converging at
~N^-1.1 against Monte Carlo's N^-0.5), proportions below a cut-off and the
outer quantiles about a quarter closer — the accuracy of half again to twice
the simulations — while the ensemble's own spread and the correlation between
nearby locations gain nothing, and the wall time is identical. Off by
default. The rule is settled by the seed at trace time, so it stays
deterministic, batch-invariant and XLA-compatible; the traced-function cache
now keys on (jit, qmc), one graph per combination, and `predict_measurements`
follows the same option. Monte Carlo remains exactly what it was, down to the
drawn numbers
* **The likelihood noise is integrated out of a prediction rather than drawn.**
What a prediction reports is `E[g(z + eps)]` — the value the ground would show
once the measurement error and the variability below the model's resolution
were averaged over — instead of `g(z + eps)` for some `eps` pulled out of a
random number generator. There is no point in mapping noise, and a block of
any size integrates it away in any case; that is the conceptual difference
from a conventional geostatistical simulation, which conflates signal and
noise. It matters more than it sounds: on the Macpass assays, not integrating
costs 2.8% of a standard deviation on silver and 17.3% on a composition, and
the error is a bias, always in the same direction, because a back-transform
that bends is convex where grades are skewed
* **The accuracy plot asks the model what a measurement would read.** Its
intervals used to come from the stored simulations, which since this release
hold the ground with the noise integrated out — so scoring them against assays
compared an interval for one quantity against observations of another, and
read as wild over-confidence (on the Macpass composition, a spread 4.7 times
too narrow: G fell to 0.22 where the ensemble's own histogram was matching the
data well). `model.predict_measurements(newdata)` returns the predictive
distribution of a *sample* instead — `n_sim * n_nodes` equally likely values
per location, the same computation `predict` makes but stopped one step
earlier, before the nodes are averaged. Equal-share nodes rather than
Gauss-Hermite: a rule built to make an integral exact carries a few far-flung
points at weights of 1e-4, which is excellent for a mean and useless as a
picture of a distribution. Nothing is stored, `newdata` is untouched, and
`variable.simulations` keeps its one meaning. Measured on a synthetic
reproduction of the Macpass case, this puts G at 0.96-0.99 where the stored
simulations gave 0.14-0.24, and where widening them by `noise_variance` — the
cheap alternative, tried and rejected — reached only 0.78-0.87 while
over-covering in the middle, a symmetric interval being the wrong shape for a
skewed conditional. `Explorer.accuracy` and `Interactive.accuracy` now need
the model the selection was built with, and build the array once per
selection. A likelihood carrying no warping is passed over rather than asked:
a categorical one keeps its noise in the probabilities and has no value for a
sample to scatter around, which `_Likelihood.warped` now says out loud instead
of leaving to whoever reaches for `warping` first
* **`spread_check`**, a new figure in both backends: what the model claims a
value's spread is, against what it turned out to be, along the predicted
value. A residual holds two things at once — how wrong the model was about the
ground, and how far the assay fell from the ground — so it can only be read
against the two together, which is why the figure carries three things: the
noise as a band, the whole claim as a line, and the observed root mean square
residual as points. On the line is calibrated, below it hedging, above it
over-confident. The level axis is what says *which* term is at fault: a
warping bends, so the noise grows with the value while the model's own
uncertainty does not, and a shortfall widening with the grade is the noise
where a flat one is the posterior. Points sitting inside the noise band alone
are the plainest case — the fitted noise over-explains the errors by itself,
which is what an under-trained model looks like. Unlike `accuracy` it needs no
model: everything it reads is on the container. `bins` takes a count or the
positions, as a histogram does; a count gives **equal-count** bins, a
predicted grade being skewed enough that equal width would leave the top bins
holding a sample each. The per-bin values are drawn as steps rather than as a
line through the centres — one number per bin is not a curve — and the points
span their bin, so a wide bar reads as a thin stretch of data
* Subsetting a composition carries every column. `_Component.__getitem__`
listed the ones to cut by hand and stopped at `prediction`, so a held-out set
came back with `dispersion` and `noise_variance` still at the *original*
length — wrong only later, in whatever read one against the new length. Both
it and `ContinuousVariable.__getitem__` now walk `_ZARR_ATTRS`, the list the
Zarr round trip and `carry_to` already use, so a column added in one place is
subset without being named a fourth time
* A composition's parts now carry a `dispersion`, which they never had:
`CompositionalVariable.update` overrides `VectorVariable`'s and its parts are
`_Component`, which overrides `ContinuousVariable`'s and reads different keys,
so the column added when block discretization went in reached every kind of
variable except this one. A compositional block model reported no within-block
spread on any part, silently
* `grade_tonnage(log_mass=True)` puts the tonnage on a logarithmic scale, in
both backends. Most of a deposit clears the low cut-offs, so on a linear axis
the high ones are a flat line along the bottom and the spread between the
realizations there — which is where the decision usually is — cannot be seen
at all. Only the tonnage: the grade axis spans one order of magnitude at most
and a log scale there would say nothing
* A continuous variable gained a third variance, `noise_variance`, and with it
a third question. `latent_variance` is how sure the model is of the value,
`dispersion` is how much the ground varies inside a block, and this is how far
a fresh *measurement* of the value would fall from it — the likelihood noise
carried into the variable's own units. It is the second moment of the same
quadrature that produces the value, so it costs nothing beyond an accumulator,
and it is what has to be added back to compare a prediction with an assay,
since the prediction itself reports the ground. On a block it averages over
the sub-blocks, being what a sample taken inside the block would read. Missing
rather than zero where the prediction was made with `include_noise=False`:
nobody claimed a measurement there is exact
* The consequences run through the whole prediction path. There is no longer a
noisy field and a clean one to keep apart, so a block's cut-off shares, its
dispersion and its simulations are read from one set of numbers and the
back-transform runs **once instead of twice**. Nothing is drawn, so the noise
follows no seed and cannot depend on how a prediction was batched. And the
noise no longer contributes randomness that refining could not resolve, which
`refine`'s criteria used to have to look past
* `include_noise` is now a boolean and defaults to `True`. The `'delta'`
method is gone: measured against a 40 001-node reference on a Walker-style
chain it left an error of 7.0% of a standard deviation — *exactly* what not
correcting at all costs, the third-order terms being the same size as the
second. `white_noise` and `_add_noise` are gone with it
* How the integral is done is decided by the warping, and the two cases differ
only in which array of nodes is used — nothing in `likelihood.py` asks which
one it got. A warping that works on each component alone gets **eight
Gauss-Hermite nodes**, the same node applied to every component, so the cost
does not grow with their number; it is exact to five figures. One that mixes
them has to be integrated over all of them at once and gets **64 scrambled
Sobol points**, reaching 0.2-0.6% where plain Monte Carlo of the same size
gives 4-9%. The scramble is seeded, so the rule is fixed rather than random.
`_Warping.elementwise` is what picks, `False` for `PCA`/`RobustPCA`,
`CenteredLogRatio`, `Rotation`, `ScaledSimplex` and
`ContinuousNormalizingFlow`, and a chain is elementwise only if every link is
— one mixing link and everything after it sees the mixture, which is worth
3-4% of a standard deviation on the Macpass chains. A test checks every
warping's declaration against a numerical Jacobian
* Non-Gaussian noise needs nothing special. The nodes live in the unit cube
and reach the noise through the likelihood's own quantile function, which is
how it was ever drawn, so `Laplace`, `Huber` and `EpsilonInsensitive` go
through the same code
* `warping.Center` could not be constructed at all: `_np.ones[size]` where
`_np.ones(size)` was meant
* Points made from drillholes remember where they came from. Every conversion
— `as_point_data`, `get_contacts` and `as_classification_input` — carries the
hole as the metadata column `HOLEID` and the sample's own length as `LENGTH`.
Metadata rather than variables, so the models never see them while subsetting,
`as_data_frame` and `to_zarr` all keep them: `HOLEID` is what a
leave-one-hole-out split reads, and `LENGTH` is the support each value stands
for, which any weighting by it needs. A contact has no length, so
`get_contacts` records none; in `as_classification_input` the contacts come
through at zero, the zero support being the whole reason they are added
* **A category is scored against the best of the others in two row maxima.**
`_CategoricalLikelihood.entropy_and_indicators` built `ind_skew` by masking
one category out at a time — a scatter over the whole `(n, n_cat)` indicator
matrix per category, driven by a `tf.map_fn`, so the work grew with the
number of categories and the loop went through a `while_loop` on the way. It
is the same quantity read differently: the rival of whoever wins is the
runner-up and the rival of everybody else is the winner, so the row maximum
and the row maximum with the winners dropped answer for every category at
once. Where two categories share the maximum they are each other's rival, so
both still come out at zero and the contact stays the zero level set — which
is why the count of winners is taken rather than assumed to be one. Bit for
bit the same numbers (the old sentinel was -999 and an indicator is at worst
`log(1e-6)`, so the masking never bound), and on the GPU 4.8x faster at two
categories, 11.9x at twelve — 0.5-0.8 ms a batch of 20 000 rows against
2.6-9.7, and flat in the category count where it used to grow with it. This
matters at every prediction on a discretized block model, where the call
happens before aggregation and so sees `prod(discretization)` times as many
rows. A top-2 pass was the obvious replacement and is *not* what went in:
`tf.math.top_k` costs a flat ~19 ms a call on the GPU whatever its shape,
dtype or `k`, so it would have been two to seven times slower than the
scatters it replaced while looking like an optimization on paper
* The two nested Python loops that built `log_prob_final` in
`CategoricalGaussianIndicator.predict` and `HierarchicalGaussianIndicator.
predict` — "the probability of being class i and not being the others",
assembled a column at a time — are one broadcast: the row of negative
log-probabilities summed, with each category's own swapped for its positive
one. **This is a graph-size change, not a speed one**, and it is worth saying
which: prediction runs 1.0-1.3x faster, because the time goes into the
`log_prob`/`log_survival_function` pair rather than the summation, but the
graph drops from 2427 operations to 102 at 24 categories (687 at 12), which
is 12x less tracing and, with `jit_predict`, a 4.0 s XLA compilation instead
of 1.6. The reformulation sums the whole row and takes one term back out
where the loop never added it, so the numbers are no longer bit-identical:
checked against the pre-change file across every output of `predict` for both
classes, the worst disagreement is 4e-15 relative, four ulps, and it stays
there when the variance is small enough to push the log-probabilities to 1e7
* **A composition's parts export everything the other continuous variables
do.** `as_data_frame` gave `assay_a_prediction` and stopped there, leaving out
`dispersion` and `noise_variance`, so a block model's composition reported
neither — the columns were written, filled and persisted, and only the export
could not see them. `_Component.as_data_frame` was a copy of
`ContinuousVariable`'s minus the latent columns, so every column added
upstream had to be added there too and the omission was silent. It delegates
now, with `latent=False`, which is what the copy was for; what the parent
writes is guarded on the attribute being there and holding something, so a
component's absent latent space and a column no prediction ever filled are
both simply skipped. This is the fifth bug of that family — `update`,
`__getitem__` and two rounds of `carry_to` were the others — and the second
fixed by deleting a duplicate rather than adding to it
* **An exported component carries the name of the variable it belongs to.**
`assay - a - prediction` in pyvista, where it used to be `a - prediction`: a
bare `a` says nothing about which assay it is, and two variables may each hold
a component so named, in which case one quietly overwrote the other.
Categories already did this (`rock - granite - probability`) — the continuous
side accepted a `prefix` argument in all three `fill_pyvista_*` and dropped it
on the floor. `BlockSet3D.get_contour` reads those labels back, so it now
takes the owner's name from `_variable_or_component`, which returns it
alongside the component

## version 0.5.7
* `BlockSet3D.index_data` locates sample data in a model of several block
sizes, and `aggregate_numeric`/`aggregate_categorical`/`aggregate_binary`
follow from it — the last of the block model's methods that a grid had and it
did not. It answers with **which block**, not with a cell index per axis:
blocks of several sizes have no per-axis index to give. The lattice makes it
cheap, a location's base cell being arithmetic and the block covering it the
one whose origin is that cell's ancestor at its own level, so one
`searchsorted` per level settles every location
* `BlockSet3D.group(mask)` is the inverse of `split`: whole families of
children back into the parent they came from. The mask must name every child
of a parent or none — a partial family would average over children that are
not there, the mass-conservation error the lattice exists to prevent, so it is
refused rather than approximated. A block that was not grouped keeps what it
holds, as in `split` and for the same reason; the parents come back missing,
because coarsening is a change of support and a parent's spread, within-block
dispersion and categories are not its children's. Metadata crosses from the
first child, describing the ground rather than the model
* `refine(..., where="column")` takes the name of a boolean metadata column,
which is what a stored filter is here — `assign_from_solid` writing one being
the usual way to come by it
* A mesh can force the blocks it runs through to split.
`BlockSet3D.crossed_by(mesh)` marks the blocks whose sub-blocks fall on both
sides of a surface or a closed body — the question `needs_splitting` asks of a
cut-off, asked of geometry instead. A block a topography or a vein wall passes
through holds two answers whatever is predicted into it, and geometry says so
before any prediction does; one entirely above or entirely below is left alone
however close it lies, which is what keeps it from refining a whole domain.
Hand the mask to `split`, or give `models.refine(..., meshes=[...])` the
meshes and it unions this with the other two criteria. It needs no model at
all, so a block model can be refined at a topography before anything has been
predicted into it — the loop is three lines and the docstring has it
* `BlockSet3D` gained the `assign_from_surface`/`assign_from_solid` overrides
`Blocks3D` already had, so `fraction=` measures the share of a block below a
sheet or inside a body over its own sub-blocks. Before this it fell back to
`PointData`'s, which knows only the block centre, so partial blocks were not
available on a variable-size model at all. The shared parts of both now live
in `_sub_block_shares`/`_blocks_from_surface`/`_blocks_from_solid` at module
level, which `Blocks3D` and `BlockSet3D` both call rather than keeping two
copies of the geometry
* `models.refine(..., where=mask)` names the ground worth modelling. The blocks
left out are never predicted at any pass and never cut either — they hold
nothing to decide and draw no surface, so cutting them would only make more of
nothing. This is what a block model has instead of being subsettable: air above
a topography or ground beyond a lease boundary costs nothing, rather than
costing a prediction that is then filtered out of the reports. The mask is
given once, against the blocks as they stand, and carried across each split.
`predict(..., where=)` was relaxed to make the first pass possible: naming only
some locations of a container that does not carry the variable yet used to
raise, and now creates the variable and leaves the rest at `nan` — which is
what `unpredicted` reads and what the reporting layer already skips. An
existing variable is still never reallocated under `where`, since that would
wipe what the untouched locations hold
* `BlockSet3D` now refuses to be subsetted — `blocks[mask]` and
`subset_region` raise `TypeError` instead of quietly handing back a plain
`PointData`. That object had no origin, no level and no block size, so the
size columns vanished from `as_data_frame`, `as_pyvista` drew points rather
than blocks and `grade_tonnage` refused it, all while looking like a block
model. The class is structurally complete by design: every block tiles its box,
which is what keeps a coarsening group from averaging over children that are
no longer there. Ground is excluded by value instead, and the message names
the ways — a metadata column for the exclusion, `predict(..., where=...)` to
visit part of a model without making a smaller one, and
`as_data_frame`/`as_pyvista`/`to_zarr` for a handoff, each of which already
carries the per-block size
* Fixed: `BlockSet3D.get_contour` tore the surface open wherever it crossed a
change of block size — on a real refined model, 1455 holes and 13% of the area
missing. A hexahedron is contoured from its own eight corners, so a coarse
block cannot see the corners its finer neighbours place in the middle of the
face they share; the two sides draw different curves there. The blocks a
surface runs through are now cut to the finest size the lattice allows before
contouring, in the mesh handed to VTK and not in the model, which puts the
interfaces out of the surface's way. Nothing is predicted: a child takes its
parent's value plus what the block's corners say about the shape running
across it, and since the trilinear weights are symmetric about the centre that
correction cancels over the children, so a block's estimate stays exactly the
mean of the children standing in for it. The surface comes back the one a
model carried at the finest size throughout would have drawn — 0.01% in area
against 13% before — for 13% more cells in the mesh and none in the model.
Widening the refinement instead, which `docs/variable-block-models.md` §5.1
used to recommend, is equally correct and costs five times the blocks to
predict; §5.1.1 has the comparison
* `BlockSet3D.get_contour(..., supersample=1)` cuts that mesh a further level
past the model's finest block, which costs no prediction and makes the surface
both rounder and closer to the level set it stands for. What VTK reads between
block corners is trilinear — continuous, but creased at every face it crosses,
and on a field with structure at a few blocks the creases are what looks
blocky. Averaging onto corners again at each level composes into a rounder
reconstruction, so the extra levels converge on the field rather than on the
trilinear caricature of it: on a rough test field one level took the mean
angle between neighbouring triangles from 9.1° to 5.7° and halved the distance
from the true surface, matching a model of 3.4 times as many blocks. Smoothing
the triangles instead was measured and rejected — Taubin bought a sixth of the
faceting for 50% more distance from the true surface, which is a rounder
picture at the price of a less true one. `supersample=0` leaves the mesh at the
model's own resolution
* `models.refine` also cuts a block whose neighbour ended up more than one
level finer than itself, and `BlockSet3D.unbalanced(gap=1)` is what finds
them. Such a block is undecided by its own reckoning — its sub-blocks agree,
so `needs_splitting` rightly leaves it alone — but a neighbour cut twice over
is evidence that the field turns sharply nearby, and that evidence sits
outside the block where nothing was looking. It shows up in what gets drawn: a
contour reads a block through its eight corners, so a coarse block beside much
finer ones lays a crude straight guess right where the surface runs. Levelling
those jumps measured **three times closer to the true surface for a third more
blocks**, where refining a whole level deeper without it bought almost nothing
for 2.6 times as many — deeper refinement widens the jumps as fast as it
narrows the blocks. The search runs from the fine side, each fine block
stepping one cell past its faces to name the coarse block covering that point,
which is exact where asking the coarse block is not and needs no array the
shape of the base lattice
* Fixed: `BlockSet3D.get_contour` could not name a component of a vector or
compositional variable, only the variable holding it — but only the components
carry a grade, so there was nothing to contour under the name it accepted
* Fixed: refining a model whose variable has components — a vector or
compositional one — raised `AttributeError: 'collections.OrderedDict' object
has no attribute '_has_content'`. `divided` was two different things depending
on the class, a single column on a category and a dict keyed by cut-off on a
grade, and the criterion reached in for it from outside and hoped. Each
variable now reports its own decisions through `split_shares`, so nothing has
to guess. Cut-offs are declared per component (two grades are judged against
two different numbers) and travel to the model as a matrix with a row each,
short rows padded with infinity so the spare columns come back empty
* Fixed: `VectorVariable.from_variable` built its components afresh and left
their cut-offs behind, so a model predicted into a new container had none and
quietly refined nothing
* `docs/variable-block-models.md` §11 works the whole thing through on the
Macpass drillholes, from declaring a cut-off to the grade-tonnage curve and
the grade shell, with the output of an actual run against each snippet
* `geoml.models.refine(model, blocks)` predicts on a coarse block
model, works out which blocks cannot decide, cuts those, and predicts on what
the cutting made — until there is nothing left to cut. It needs no telling how
many passes that is: each one takes the blocks it splits a level finer and the
criterion never marks a block already at the lattice's `max_levels`, so it
runs out on its own within that many passes. How fine the model may go was
settled when the block set was made, which is the one place it belongs. Only
the new blocks are visited at each pass, a block that was not split being the
same block on the same support. On a compact ore body in a barren domain it reached 4309 blocks where
the equivalent uniform model needed 131 072, the coarse ones sitting where the
grade is plainly below the cut-off and the fine ones spanning it
* What decides a split is one question asked of every variable: *what does a
value have to cross for the decision to change?* A grade crosses the cut-offs
someone declared — `variable.set_cutoffs([...])`, carried to whatever is
predicted from that data, and `None` for a variable that takes no part, which
is the answer for a composition's rest component. A category crosses zero:
`ind_skew` is its log-odds against its best rival, so the contact between two
categories is exactly its zero level set. One reduction serves both, and the
categorical case needs no special handling at all
* Two numbers come back per cut-off, and they answer different questions.
`proportions` is how much of the block sits below it — the recoverable share,
and per category on a categorical variable the partial-block domaining number,
worth having whether or not anything is ever refined. `divided` is how often
the cut-off passes *through* the block. Only the second licenses a split, and
the difference is the whole of what refining can fix: realizations either side
of a cut-off are the model not knowing, which no amount of cutting will settle
— that wants another drillhole — while sub-blocks either side *within one
realization* are two answers in one block, which cutting separates
* The splitting criterion, and `dispersion` with it, are read from the
**noise-free** field. Noise is the part of a block's spread that cutting
cannot resolve, so a block straddling a cut-off only on account of it would be
cut for nothing, and a dispersion carrying it would report a variability that
is not the ground's. The predictions themselves still carry noise as
`include_noise` asks
* A categorical likelihood now works out its entropy, uncertainty and
indicators from the sub-blocks and averages afterwards, where it used to
average the probabilities first and work from those. Averaged first, a block
half granite and half schist looks like a place where the model cannot decide
rather than one where it decides differently in different corners. Two of the
three call sites were also passing block-averaged probabilities alongside
sub-block variances, which this makes moot
* Grade-tonnage counts every block at its own size. It used to take one volume
from `step_size` and multiply the finished curve by it, which a model of one
block size allows and `BlockSet3D` does not; the volume now goes into each
block's weight as the bands are read, so a model half refined reports exactly
the tonnage the coarse one did. `prepare.block_volume` is what asks a
container how big its blocks are — a number where they are all alike, a column
where they are not
* `BlockSet3D.get_contour` draws an isosurface through blocks of more than one
size. `marching_cubes` needs a rectangular array and there is none to give it,
so the blocks go to VTK as hexahedra, which contours an unstructured grid
directly; on a model of one block size it lands within a few percent of what
marching cubes gives on the equivalent grid, and refining away from the
surface leaves it exactly where it was. Values live on the blocks and an
isosurface needs them on the corners, so they are averaged there first — the
blocks meeting at a corner are what decide where the surface passes. A mesh
refined right where the surface runs may still come back open, a coarse face
and the fine faces against it interpolating along their own edges and not
agreeing, so leave a level or two of margin; a cracked answer arrives as a
`Surface3D` rather than a `Solid3D`, never as a body quietly enclosing the
wrong volume, and `heal()` is there for it
* `BlockSet3D.as_pyvista` writes one hexahedron per block, welded so that
blocks sharing a face share its corners — implicit `ImageData` can only state
one spacing, and the point of this container is that there is more than one.
Cell values come from `_Variable.fill_pyvista_cells`, one implementation
serving every variable type rather than the per-type methods a structured
export needs
* `BlockSet3D` is a block model whose blocks need not all be the same size —
fine where the ground is worth resolving, coarse everywhere else. On a real
deposit that is most of the volume: refining to 5 m only around the drillholes
takes a 29-million-cell model under 700 000, and its simulations from 22 GiB
to half of one. Every block's position and size are whole numbers of a **base
cell**, `step / discretization ** max_levels`, and working in those integers
rather than in
metres is what makes the arithmetic exact — blocks meet with no tolerance, a
block is a whole number of its own children, and regrouping conserves mass to
the last digit. It is built full, as a uniform grid, and `split` keeps it that
way, so the blocks always tile their box: `is_full()` says so by counting base
cells, since volume alone cannot tell a gap from an overlap that cancels it.
`discretization` does two jobs, and they are the same job: it is how finely a
block is sampled in order to average it, and it is how that block splits —
each sub-block becomes a child. So the refinement ratio is the
discretization, per axis and not necessarily two, which means an axis can be
left alone (`[2, 2, 1]` refines in plan and keeps the bench height) and
sub-block `j` and child `j` are the same corner of the parent, so what a
coarse prediction already says about its sub-blocks describes the blocks a
split would make. Being the same at every level is the reason nothing
downstream had to change: a block of any size fans out into the same number of
rows, so `_aggregate` still reshapes, batches need not be sorted by level, and
the model never learns that levels exist. Splitting keeps what the blocks that were *not*
split already hold: such a block is the same block on the same support, so its
value is still the right answer for it and arriving at it again would be work
for nothing. Only the children start missing — a parent's value is never
handed down, which would manufacture children agreeing exactly, the one thing
refining is meant to find out rather than assume. `unpredicted()` names them
and `predict(..., where=...)` visits only those, which gives bit-identical
numbers to predicting the whole refined set because a location's simulated
value does not depend on what else is in its batch. Metadata *is* inherited by
the children, unlike a prediction: it describes the ground, and a child sits
on its parent's ground. Per-block sizes are `block_size` and `block_volume`, not
`step_size`: that name means one size for the whole object, and anything
reading it would take the product of the array for a volume. Saves and reopens
through `to_zarr`. The plan it comes from, and the measurements behind it, are
in `docs/variable-block-models.md`
* A predicted `ContinuousVariable` now carries a `dispersion` column: how much
the locations inside each block differ among themselves. It is the variance
over a block's sub-blocks, averaged over the realizations, and it answers a
different question from `latent_variance` — that one says how sure the model
is *of* a block, this one says how much the block varies *within itself*. A
well-drilled block can still be heterogeneous, and it is the second number,
not the first, that says whether cutting the block finer would tell anyone
anything. Nothing in the package reported change of support before this.
It is taken from the sub-blocks before they are averaged away and *after* the
warping has been undone, so it is a spread of grades rather than of the latent
field — the two are not the same thing under a warping and only the first is
reportable. Where a container does not discretize the column stays missing
rather than zero: a location has no interior, and a block the model treats as
its own centre has one it knows nothing about, whereas zero would read as
"uniform inside", which is a claim nobody made. It follows the variable
through subsetting, `as_data_frame`, the pyvista exports and `to_zarr`, and a
vector variable's components each carry their own. See
`docs/variable-block-models.md`, which is what this is the first step of

## version 0.5.6
* `geoml.inducing` builds the inducing points a network is given, which until
now had to be assembled by hand. `from_kmeans` puts them where the data is,
`from_grid` on a regular lattice, and `combine` merges sets — the usual
mixture of a regular backbone and the data's own locations is
`combine(from_grid(data, 50), from_kmeans(data, 200))`. The two `*_experts`
functions build a list, one set per expert, which is what `BasicInput` wants
when a model is divided into local experts. Both make neighbouring experts
overlap, which is what stops a prediction showing a seam where one gives way
to the next. `grid_experts` cuts space into regular blocks, each taking its own
block plus one node of margin all round: every expert holds the same number of
points and its neighbours are known in advance rather than measured — the
Moore neighbourhood, 8 in the plane and 26 in space. `experts` is the unordered
counterpart, for points that follow the data rather than a lattice, as a
drillhole survey does since it does not fill its bounding box. It clusters the
points into groups of about the same size, and each group then borrows a
further `overlap` of its own count from around it — the nearest points, in
Mahalanobis distance, among those belonging to other groups. A borrowed point
keeps its own group as well, so the experts come to share the points between
them. Counting the overlap in points rather than in distance is what keeps the
experts the same size: growing each group's radius instead lets one in a
crowded part of the survey swallow far more than one out on its own. The usual
call divides a set chosen beforehand, `experts(from_kmeans(data, 1500), 12)`.
A cluster of samples taken along one drillhole is nearly a line, whose
covariance is singular and whose Mahalanobis distance across the line would be
unbounded, so the eigenvalues are floored before the distances are measured
* A GP node no longer propagates its inducing points when nothing is built on
top of it. Every expert's set is predicted from every other, so this is the
one step in the network that is quadratic in the number of experts, and on the
last node of a network it was pure waste: nothing ever read the result. On a
single-layer model with 32 experts that alone took a prediction from 1.9 s to
0.18 s. Deeper networks keep paying it where it is genuinely needed
* The refresh that `predict` runs once per call is now traced rather than run
in eager Python. It is arithmetic over parameters that do not move during a
prediction, but run eagerly it pays Python overhead for each covariance block,
which with several experts was most of the call. The trace is kept on the
network so predicting again does not rebuild it, and it reads the parameters
live, so a model trained further still predicts from its new state
* A training step — the ELBO, its gradient and the update — is now traced as
one graph instead of being driven from eager Python. Run eagerly, Adam issues
its update variable by variable at about 1.5 ms each whatever the variable's
size, which is invisible on a small model and dominant on a large one: a GP
node holds three parameters per expert, so 40 experts spent more time in the
optimizer than in the model, 278 ms a step against 98 ms traced. The step is
built once per call to `train_full`/`train_svi` and reused. The cost is a
larger graph to build the first time, which a short run does not repay — the
mixed Jura case, five iterations, went from 30.3 s to 38.5 s — while a real
run recovers it within a few hundred iterations
* `train_svi` passes its directional data correctly. It was building each of
the four directional tensors with a trailing comma, so a one-element tuple
reached the model in place of the tensor
* `GPOptions(jit_predict=True)` compiles the prediction graph with XLA, which
is worth 3 to 5 times on a grid of any size: on a 200 000-node grid a
prediction went from 2.46 s to 0.53 s on the processor, and from 1.05 s to
0.36 s on a GPU; a block model, 16 000 blocks discretized 3x3x3, from 5.27 s to
1.06 s and from 2.26 s to 0.73 s. The gain is not in the arithmetic but in the
memory it saves: the covariance between a batch of locations and the inducing
points builds a difference tensor of one entry per pair per dimension, several
times over, and every one of those is a full pass through memory to compute
something that is only read once. XLA fuses that chain into a single loop and
the intermediates are never written down at all — which is also why the gain is
smaller on a GPU, whose memory is fast enough that the unfused version hurt
less. Two things to know. XLA compiles for the exact shape it is given, so a
grid that `prediction_batch_size` does not divide pays that compilation twice,
about half a second; and it refuses to run anything it cannot compile rather
than falling back quietly, which is why this is an option and not simply how
prediction works. It is off by default. Prediction only, and named so: the same
treatment applied to training was both slower and unstable
* A model built without an `options` argument now gets its own `GPOptions`.
The default was written as `options=GPOptions()`, which Python evaluates once,
when the module is imported, so every model that did not bring its own options
shared a single object and setting an option on one model set it on all of them
* A grade-tonnage curve no longer needs the simulations in memory. It opened
by asking for all of them as one array, which on a real block model — 280 GB
of them on disk — killed the session before any arithmetic happened. They are
now read a band of blocks at a time and reduced as they arrive, so what memory
holds is one band and the answer, which is a few numbers per cut-off per
realization however many blocks there were. The chunking never had to change:
the simulations are already split along the block axis only, so a chunk is a
band of blocks holding every realization of each — exactly what a reduction
over blocks wants. A simulated density is streamed alongside the grade rather
than materialized, since it is as large as the grade itself, and a density
given as a number is now kept as one instead of being spread over an array of
one value per block
* The same curve is also about five times faster. Each cut-off used to take
its own pass over every block, so thirty cut-offs meant thirty passes; now
each block is placed once at the highest cut-off it clears, and summing those
from the top down at the end turns them into the curve. Giving `cutoffs` as
values rather than as a count saves a further pass, the one that would
otherwise go looking for their range. On two million blocks by forty
realizations: 11.2 s and 2.7 GB of working memory, against 2.4 s and none
* `simulation_sample`, which thins the simulations down to what a scatter
matrix can draw, now strides through them while reading rather than
materializing a whole component and throwing most of it away. Which values it
takes follows from the stride alone, so two components chunked differently are
still thinned to the same locations and the pairs stay pairs
* `ArrayStore.row_bands()` is the slices to read a store in, each holding
whole chunks. This is what the above is written against, and what anything
reducing over locations should use
* Fixed: a variable with no simulations was meant to fall back on its
prediction as the only realization there is, but never could. Asked for
simulations it does not have, it hands back `asarray(None)` — a dimensionless
nan, which reads as a value right up to the point where it is asked for its
length, and the fallback was only reached when something raised
* Networks with more than one expert are now tested — building, training,
predicting in one batch and in many, propagating through a second layer, and
surviving a save and load

## version 0.5.5
* `get_contour(value, close="above")` closes a surface where it runs out of
the grid, so what comes back is a body with a volume rather than a sheet with
a hole in its side. It works by padding the cube with one cell of "well
outside" before contouring, which gives the surface somewhere to close inside
the padded volume — no capping geometry, and nothing to go wrong at a corner.
`"above"` keeps the region where the values exceed the contour, a grade shell;
`"below"` the region under it
* `DTM3D` is a terrain: a sheet that promises never to fold back over itself,
so that it stands at one height over each (x, y). That promise is what lets a
body be divided into what lies under it and what lies over it, and it is
checked where the object is made, by asking whether every triangle projects
onto the ground the same way round. Not what `mesh3d` returns — an ordinary
sheet stays a `Surface3D` until a terrain is asked for, this being a promise
to make rather than a fact to detect
* Meshes of different kinds can now be cut against each other, and the answer
keeps the caller's kind. `surface.intersection(solid)` is the part of the
sheet inside the body and `surface.difference(solid)` the part outside, both
sheets, cut where they cross the body rather than along their own triangles.
`solid.intersection(sheet)` is the part of the body below the sheet and
`solid.difference(sheet)` the part above, both bodies — worked by extruding
the sheet downwards into the ground beneath itself and letting the ordinary
body-to-body operations do the rest
* The edge cases raise rather than answer quietly, through four new errors,
all of them `ValueError`: `NotClosedError`, `InconsistentMeshError`,
`NotSingleValuedError` (a sheet that folds has no single "below" to keep) and
`MeshTypeError` (a sheet has no volume to add to a body; a sheet that does not
reach across a body would cut it at its own edge, and says so with both
extents in the message)
* Triangulated meshes are now three classes rather than one. `Mesh3D` is the
primitive — vertices, triangles, normals — and it measures itself as it is
built: its `area`, and whether it is `closed` and `consistent`, meaning its
triangles agree which way is out. `Surface3D` and `Solid3D` are siblings on
top of it, a sheet and a body, each checking its promise where the object is
made. A `Solid3D` therefore always has a `volume` worth reading, and
`assign_from_solid` can trust what it is handed instead of measuring it again
* `mesh3d(points, triangles, normals)` returns whichever of the three the
geometry calls for, and is what `get_contour` and `Mesh3D.from_dxf` now answer
with — so a contour that closes inside the grid comes back as a body, with its
volume, while one the grid cuts off comes back as a sheet
* A body wound inwards is turned round as it is built rather than refused:
nothing about it is ambiguous, only reversed. A closed mesh whose triangles
disagree with each other is a plain `Mesh3D`, being neither sheet nor body
* `Mesh3D.heal()` returns a repaired copy — vertices welded, holes up to a
size covered over, triangles made to agree and turned to face outward. That
last step is not a nicety: filling a hole leaves the new triangles wound
however they came, which would leave the mesh closed and still untestable.
What comes back is whichever class the repair earned, and an empty `Mesh3D` if
nothing survived
* `Mesh3D.split()` returns the connected pieces, each as an object of its own.
A boolean readily answers with a body in several pieces — an ore shell cut in
two — which is one legitimate mesh until you want them apart
* `Solid3D` does `union`, `intersection` and `difference`. VTK is asked first,
but it answers with nothing at all whenever the two surfaces have no face
crossing another — whether they stand apart or one contains the other, and
with no error either way — so an empty answer is not believed but worked out
from which body contains which. A difference where the other body lies wholly
inside is a body with a cavity, written as both surfaces with the inner one
turned inwards, so the volumes subtract and a location in the hollow tests as
outside
* A `Surface3D` can now be read from and written to a DXF file —
`Surface3D.from_dxf(filename)` and `surface.export_dxf(filename)`. Until now a
surface could only be *made*, by contouring a grid; a triangulation somebody
else built had no way in
* The export writes a single `MESH` entity, which holds the vertex list and the
triangles that index into it, so a surface comes back exactly as it went out.
The `POLYFACE` mesh that DXF triangulations are more often written as would
have been the obvious choice, but its vertex indices are 16-bit in most
readers — a ceiling near 32,000 vertices, which a contour off a real grid goes
through without trying
* The import is more forgiving than the export, foreign files not being ours to
choose: `MESH`, `POLYFACE` and loose `3DFACE` entities are all read. The last
two spell out the coordinates of every corner, so a vertex shared by six
triangles arrives six times; those are welded back into shared vertices, and a
face with more than three corners is split into a fan of triangles. Every mesh
in the file is read, so a file holding several bodies comes back as one surface
in several disconnected pieces
* Normals are computed on the way in — the area-weighted mean of the triangles
meeting at each vertex — since a DXF file carries none and `Surface3D` requires
them
* Only the geometry travels. A DXF file has nowhere to put the variables and
metadata a surface carries: `to_zarr` keeps a container whole, and
`as_pyvista` carries the values onto a mesh object
* `ezdxf` is now a dependency
* Surfaces can be assigned to a container's locations, which is what a
surface is usually read in for. `assign_from_surface(surface, name)` records
which side of a sheet each location falls on — above or below a topography, a
seam roof, a weathering front — by comparing it with the sheet's elevation
directly over it, interpolated across the triangle its (x, y) lands in.
`assign_from_solid(solid, name)` asks instead whether a location falls inside
a closed body, an ore envelope or a stope. Both are on every container
* The answer is a metadata column, which is what a domain code should be:
point-wise, carried through `as_data_frame()` and `to_zarr()`, and never seen
by the models. Locations the sheet does not reach are left empty rather than
guessed at
* A grid reads the sheet once for each column of cells rather than once for
each cell — the same (x, y) repeats at every level, and a sheet depends on
nothing else. A `RotatedGrid3D` is not on an axis-aligned lattice and takes
the general path
* A block model can measure the blocks a surface cuts through. The flag
follows the block centre, as a whole-block code does everywhere else, but
naming a `fraction` column as well records the share of each block below the
sheet, or inside the body, over the sub-blocks `discretization` already
defines — what a tonnage near surface needs, where counting a half-buried
block whole is the error
* The mesh arithmetic behind both — splitting faces into triangles, normals
from the triangles meeting at a vertex, counting the edges that belong to one
triangle, interpolating a sheet, testing a body — is in `geoml.geometry`,
taking arrays and returning arrays. `data.py` keeps only what touches a
container, which is the two lines that turn a `Surface3D` into either
* A sheet need not cover everything it is assigned to, and what happens where
it does not is the caller's to choose. Its flag is empty there in any case —
neither above nor below, since the surface says nothing — and the `uncovered`
argument decides the rest: `numpy.nan` by default, so an uncovered block
cannot pass for an empty one in the `fraction` column, `0.0` to count it as
nothing, or `"raise"` to refuse a surface that leaves any location out, which
is the right answer when it was meant to cover the whole model. The footprint
is the triangulation's own, not its convex hull, so a survey boundary, an
L-shaped sheet or a hole around a lake are all respected
* A surface is refused by the assignment it cannot answer: a closed body has
no single elevation above a location, and a sheet has no inside. The two are
told apart by counting the edges that belong to only one triangle — after
welding the vertices, since a mesh can be closed in space while indexing every
triangle's corners separately, as `pyvista.Cylinder` does. A cylinder with one
end open is a sheet by this reckoning, which is the right answer
* A body is also refused when its triangles disagree about which way is out,
because the inside/outside test reads a disagreement as a hole rather than as
an error — quietly, and only where the offending faces are. One wound inwards
throughout is not ambiguous, only reversed, and is turned round rather than
refused; the sign of `geometry.signed_volume` is what tells the two apart, and
its size is the volume the body encloses
* Fixed: `export_contour` raised `TypeError` on every call. It still unpacked
the four arrays `get_contour` once returned, but `get_contour` builds a
`Surface3D` now and hands back that; nothing tested either one, so nothing
noticed

## version 0.5.4
* Printing a variable now says what is on it. `repr` is unchanged — it names
which variable this is — but `str` adds the parts it is made of and the columns
that can be read off it, so they need not be looked up in the source: a
`VectorVariable` lists its components, a categorical one its categories, and
every variable its columns, its quantiles and how many simulations it holds.
Only the names are listed, not whether anything has been written into each
column: knowing that means reading the column, and a column on a large model
lives on disk, which is too much work for a print
* A new `geoml.plots` sub-package, for looking at a data set before modelling
it. `Explorer` holds a container and a choice of variables — one continuous or
vector, one categorical — and answers with figures: `histogram()`, `pairs()`,
`pca(explained=0.9)` and `scene()`. The categorical variable splits and colours
every one of them, which is the question worth asking of most geoscientific
data: does this population behave as one, or as several
* `pca()` draws the components carrying a share of the variance you name, with
the loadings as arrows over the scores. A `CompositionalVariable` is opened up
with the centred log-ratio first — proportions carry a constant sum, so their
covariance is singular and a PCA of them spends a component describing the
closure rather than the data
* `scene()` draws the data where it is, in 1D, 2D or 3D, coloured by a variable
or by one component of a vector variable (`scene(color="Zn")`). For more than a
look at a 3D data set, `as_pyvista()` remains the better road
* The arithmetic behind the figures is in `geoml.plots.prepare`, which draws
nothing and imports no plotting library, so the numbers can be had on their own
and a second way of showing them will read the same functions
* Given a model, `Explorer` reports on it too. `training_curve()` draws the
ELBO with a running mean over it — every value is an estimate, and under
`train_svi` one per *batch*, so the curve is noisy whether or not training has
settled. `transformed_pairs()` passes the measurements through the model's own
warping, already fitted, and asks the two questions a fitted model rests on:
whether the warping made each variable Gaussian, against a normal of the same
mean and spread down the diagonal, and whether what is left is independent,
with the correlation named on every panel. `prediction_scatter()` puts
predicted against measured — one variable with its two distributions along the
sides, where a bias shows that the scatter alone hides, or a panel per
component. `accuracy()` asks whether the simulated spread is the spread the
errors actually have
* `pairs(principal_components=2)` draws the components over the data in the
data's own axes — the reverse of `pca()`, which puts the data on the
components' axes. Each is a line through the mean, one standard deviation of
that component either way, so its length is in the measurements' own units:
long means that direction carries much of the spread, and flat along an axis
means that measurement moves on its own. A line is drawn rather than an arrow
because the sign of a component means nothing, and it is named only where it is
long enough to hang a name on. A `CompositionalVariable` refuses: its
components belong to the log-ratios and are not directions in the proportions
being drawn — `pca()` is the figure for those
* `pairs(upper=...)` fills the upper triangle, which was empty: `"hist2d"` or
`"density"` for where the data sits with the categories pooled, or
`"correlation"` for the coefficient alone, sized by its strength. The lower
half answers which category a point belongs to; the upper answers where the
data as a whole is, which a colour-split scatter hides behind whichever
category was drawn last
* Every figure made of points — `pairs()`, `pca()`, `transformed_pairs()` and
`prediction_scatter()` — takes `kind="hist2d"` for a block model, where the
points are past counting and a scatter is a solid mass whatever its
transparency, `alpha=` for the middling case where transparency is still
enough, and `log_counts=True` to colour the cells by the logarithm of the
count, which is worth having whenever a few cells hold most of the data. Empty
cells are left unpainted rather than drawn as the bottom of the colour scale,
which would fill the panel with a background that looks like data. Counts make
one surface, so a categorical split is pooled rather than drawn five times over
* `transformed_pairs()` numbers its axes `Variable 1`, `Variable 2`, … A
warping may rotate the data or bend it, so a column is generally a mixture of
what was measured rather than any one of it, and naming it after an element
would be wrong in a way nobody would catch
* `pca()` names the variance share to a decimal place — `PC1 (72.2%)` rather
than `PC1 (72%)`
* The figures that compare against observations say so when there is nothing to
compare against. A grid predicted onto carries values everywhere and
measurements nowhere, and `accuracy()`, `histogram()`, `pairs()`, `pca()` and
`transformed_pairs()` now all name that rather than failing somewhere inside
NumPy
* `grade_tonnage()` draws how much material clears each cut-off and how good
it is, on two scales. Without a density it is in volume — or in *area*, for a
two-dimensional grid, which the axis says rather than calling it a volume.
A density may be a number, a metadata column, or a `ContinuousVariable`, and
in that last case its simulations are matched with the grade's **one to one**:
pairing them any other way invents a correlation nobody modelled. Realizations
are carried through separately and drawn as a family with the median over them,
since the curve of the mean model is not the mean of the curves — a cut-off is
a threshold, and averaging either side of it gives different answers
* `grade_tonnage(max_uncertainty=...)` leaves out the blocks the model doubts
most, reading what `Explorer(..., uncertainty=...)` points at. Which column
that is depends on what was modelled — `latent_variance` on a continuous
variable, `uncertainty` on a vector or categorical one, or a column written
alongside — so it is named rather than guessed at. A bare name is looked for on
the variable being drawn and then on the variable *containing* it, which is the
ordinary case rather than an exotic one: grading one component of a vector
variable, the uncertainty that was written belongs to the parent. Failing that,
the metadata. `"Variable.column"` names exactly where to read it, and an array
of one value per location is taken as it comes, which is the way out of every
case a name does not reach. A column that was never filled does not count as
found, so an empty `latent_variance` on a component does not hide the parent's. A block the model cannot
speak for is not tonnage, and counting it flatters the answer at exactly the
cut-offs with least data behind them; the title says how many blocks were kept
* `simulation_pairs()` sets the measurements against the simulations: the
data fills the lower triangle and the simulations the upper, in the same form
and between the same limits, so a simulation that reproduces the data has an
upper half mirroring the lower one. The diagonal carries the measured
histogram with the simulated density drawn over it. Cells rather than points
by default — simulations arrive in location-by-realization blocks running to
millions of values, and a scatter of those is a filled rectangle whatever its
transparency. The two halves are binned according to how many values each
holds, since a few hundred measurements against a hundred thousand simulated
values would otherwise leave the sparse half as scattered single counts
* The simulations are thinned by striding through the block rather than read
whole, one component at a time, so the high-water mark is one component's
simulations and not the whole variable's. The **same stride serves every
component**: thinning them separately would pair the value simulated at one
location with the value simulated at another, and the joint shape — the thing
the figure is for — would be an artefact of the thinning
* `metrics.coverage` and `metrics.goodness` are new, and are plain numbers:
the share of true values falling inside each simulated interval, and Deutsch's
statistic summing that up. Intervals that are too wide count at half the weight
of intervals that are too narrow — claiming a precision the model does not have
is the mistake someone acts on
* The colours are the Explorer's: `palette=` takes a list, or a dict naming
the categories — `{"granite": "#d99"}`, which is what a mapping convention
wants, since a category keeps its colour wherever it lands in the order — and
`cmap=` takes any colormap for the continuous values. The default is `cividis`,
which reads the same to colour-vision-deficient eyes and keeps both its ends
visible against a white background
* Figures are drawn under `geoml.plots.style`, applied through an
`rc_context` to the figure being drawn: importing geoML does not change how
anyone else's plots look. `geoml.plots.PALETTE` is one list, so a rock type
keeps its colour from a histogram to a map; `geoml.plots.use()` takes the
settings globally if you want them
* **matplotlib and plotly are now declared dependencies.** plotly was already
used by `geoml.plotly` and had never been declared. `setup.py` also lists
`geoml.plots`, without which the sub-package would be left out of an install
* `geoml.plots.Interactive` is every one of those figures again, in plotly.
Same class, same method names, same arguments — `histogram`, `pairs`, `pca`,
`scene`, `training_curve`, `transformed_pairs`, `simulation_pairs`,
`prediction_scatter`, `accuracy`, `grade_tonnage` — differing only in taking a
size in pixels rather than in inches. `Explorer` is the one to save and print;
`Interactive` is the one to look at, and what it adds is what a printed figure
cannot do: zooming a panel of a scatter matrix takes its whole row and column
with it, so a cluster can be followed across every pair at once; clicking a
category in the legend takes it out of every panel; and a 3D scene can be
turned around
* Both classes now share `plots.base.Selection`, which holds the container,
the choice of variables and the colours, and settles what a figure is *about*
before anything is drawn. The numbers still come from `plots.prepare` — read
by both, so the two backends cannot drift into showing different things
* `geoml.plots.Dashboard` puts several figures on one page and **links their
selections**: drag a box or a lasso over any panel and the same locations light
up in every other one, which is the question no single figure answers — those
samples out on the tail of the histogram, where are they on the map? Double-
click to clear. Every trace `Interactive` draws from locations carries, in
`customdata`, the row of the container each point came from, and selections are
matched on those rows rather than on position, so a sample may be a bar in one
panel and a dot in another and still be the same sample
* What carries no rows is left alone, which is the honest answer rather than a
guess: a counted cell holds a number of points and not one of them, a simulated
value is a realization and not a place, and a 3D scene has neither a box to drag
over it nor per-point selection to show a brush made elsewhere
* `scene(clip=[0, 0.99])`, on both `Explorer` and `Interactive`, ends the
colour scale at a pair of quantiles rather than at the extremes. One value far
from the rest otherwise takes the whole scale with it and leaves every other
point in a single shade, which is the usual fate of an assay: a Cd with one
value twenty-five times the next draws as a uniformly dark map, and the same
map clipped at the 99th percentile shows the structure that was there all
along. Nothing is dropped and nothing is altered — the points past the end take
the end colour, and a hover still reports what was measured. `[0.01, 0.99]`
takes both tails; a menu clips each of its choices by its own quantiles
* A categorical variable with no category measured anywhere now says so.
Every series is drawn per category, so none of them meant no traces at all --
a blank figure and no complaint. The commonest way to arrive there is passing
the values to `add_categorical_variable` where the *categories* belong, and
the message says as much
* The dashboard's linked selection got out of its own way. Plotly redraws
every trace of a figure whatever changed, at about a millisecond each, so a
selection used to freeze the page for the sum over every panel at once. Now a
panel drawn from no locations — a training curve, a grade-tonnage — is skipped
rather than redrawn to no effect; a panel already clear is not cleared again;
the panels are done lightest first, so the map answers at once and the scatter
matrix follows; and the browser is handed back between them, so each appears
as it is finished instead of all of them after a frozen half-second. A
selection arriving mid-walk replaces the pending one rather than being dropped.
What is left is the cost of the heaviest single panel, which is plotly's to
pay: a seven-by-seven matrix split five ways is 161 traces and about 185ms of
redraw. Fewer categories, fewer components, or `kind="hist2d"` are the levers
on that
* `Interactive.scene(color=[...])` puts a menu on the figure instead of
drawing one variable, one entry per choice — and `color=["Elements"]` names
every component of a vector variable, which is the answer to the error that
says a vector is not one colour scale. The ground is drawn once and the values
are swapped over it rather than a trace being carried per choice: lighter, a
block model's coordinates being the bulk of it, and truer to what is being
asked, since the cloud stays where it is while the variable over it changes.
Only the locations measured in all of them are drawn, for that same reason. In
1D, where the value is the vertical axis and carries no colour, the menu moves
the points rather than repainting them
* 3D scenes are linked the other way about. There is no brushing them, but
there is turning them, and a page of several answers a question one of them
cannot: the same body of ground under two variables, seen from the same angle.
Turn one and the rest follow. The exchange ends by each panel ignoring a view
it already holds — plotly answers a camera move with a camera event of its own,
which arrives too late for a flag to catch, so the panels would otherwise hand
the view back and forth for ever
* The rows of a dashboard need not be equal. Nest an entry in `figures` and it
becomes a row of its own, however many panels are in it — a map across the full
width, a histogram and a training curve side by side beneath it, the scatter
matrix under those. Nest nothing and the figures are dealt out `columns` to a
row as before. A `(caption, figure)` pair is still a captioned figure and not a
row of two: both arrive as a tuple, and what tells them apart is that a caption
is a name and a figure is not
* `board.write_html("jura.html")` writes a page that carries plotly with it —
some four megabytes — so it opens anywhere, with no network and no geoML.
`plotlyjs="cdn"` fetches the library instead, for a file small enough to keep
in a repository. `eda.dashboard()` is the short way, naming the figures to
draw; `Dashboard([...])` takes figures instead of names, drawn with whatever
arguments you like and captioned where the caption is a better title
* A dashboard renders in a notebook, inside an iframe. A notebook is not
obliged to run a script it is handed and JupyterLab does not, which is how a
bare `<script>` works in one notebook and silently does nothing in the next; an
iframe is a document in its own right and runs its own, everywhere. Panels keep
the proportions they were drawn at rather than being stretched to their column
— a scatter matrix poured into half a page turns every panel into a slot
* `plots.style` grew `TEMPLATE`, the same look for plotly, as a plain dict:
reading the package's colours costs no import of plotly, the same way
`geoml.plotly` builds a figure without importing it
* `plots.prepare` gained the arithmetic both backends now share —
`counts_2d`, `density_grid`, `density_curve`, `normal_curve` and `cells` — and
`prediction_values` also returns which rows it drew, without which a
predicted-against-measured panel could not say who its outliers are

* A model can be drawn: `model.to_dot()` writes the whole thing as a Graphviz
diagram — the coordinates that go in, the latent network, the warpings on the
way out and the variables that come out — and `network.to_dot()` draws a latent
network on its own. Boxes are coloured by the part they play, a `Stack` or
`Concatenate` is the circle the hand-drawn diagrams use, and every arrow is
labelled with the number of variables travelling along it. The warpings are
drawn the way the model *generates* a value rather than the way it reads one,
so all the arrows run together. Render with `dot -Tpng network.dot -o
network.png`
* The new `geoml.graphviz` module imports nothing, the way `geoml.plotly`
builds a figure without importing plotly: Graphviz is needed to look at a
diagram, never to write one. Its `PALETTE` is a plain dict, so the colours are
yours to change
* A diagram says one thing the printed tree cannot: a node feeding several
branches is drawn once, with an arrow to each. `str` has to repeat it, which
reads as though there were two
* Latent nodes have names. Every node in `latent.py` takes an optional `name`,
and one built without it is numbered against the nodes it is connected to —
`BasicGP_1`, `BasicGP_2` — so the branches of a network can be told apart in
`str(network)` without naming anything. The numbering looks along the network
in both directions, not only upwards, because a new node's siblings are not
among its ancestors; two subnetworks built separately and joined only later are
the one case it cannot see through, and `get_node` says so if it is ever asked
for a name they share
* `network.get_node(name)` returns a node by name, among the top node and
everything feeding it. Names given by the user are recorded as constructor
arguments, so they are saved with the model; automatic ones are regenerated by
the replay, in the same order, and come back identical
* The node incompatibility errors name the nodes involved. A size mismatch
used to read `All parents must have the same size. Found [1, 2]`, and now reads
`Add_1: all parents must have the same size. Found BasicGP_1 (size 1),
BasicGP_2 (size 2)`; a GP built on a parent that cannot propagate inducing
points names both

## version 0.5.3
* Point-wise information can be attached to any container with
`obj.add_metadata(name, values)` and read back with `obj.get_metadata(name)` —
an air/solid code, a cross-validation fold, a sample weight: things known per
location that the models never see. It follows the object through subsetting,
`as_data_frame()` and now `to_zarr()`/`open()`, which used to drop it silently
* **Breaking:** `obj.metadata` is a dict of columns, not a `DataFrame`. A
column is the same `_Attribute` a variable is built from, so it spills to Zarr
when large and carries the same helpers — `grid.metadata["air"].as_cube()` and
`fill_pyvista_blocks()` work on it. Text is kept as integer codes plus labels:
as an object column a rock code on a two-million-block model costs 105 MB
against 1.9 MB as codes, and object arrays can never spill to disk. Code that
read `obj.metadata["fold"]` expecting a column of values wants
`obj.get_metadata("fold")`
* `_Attribute` is a module-level class instead of one nested inside
`_Variable`, and it is where the text-as-codes handling lives
(`_Attribute.encoded`). Two fixes came with it: an attribute built from values
now chooses its backend by size like an empty one does, instead of being pinned
in RAM whatever its length; and reopening one from disk no longer allocates a
throwaway array first
* **Breaking:** the categorical variables hold codes too.
`RockTypeVariable.predicted` / `measurements_a` / `measurements_b`,
`BinaryVariable.measurements` / `predicted` and their subclasses were arrays of
Python strings — a predicted rock type on a 27-million-block model is about
1.4 GB that cannot be spilled to disk, against 27 MB as `int8`. Read them with
`attribute.to_numpy()`, which gives the labels back; `attribute.values` is now
the codes. Anything that writes a prediction writes the position of the winning
label. -1 means "not measured here" and reads back as the empty string, as it
did before. A measurement column carries **its own** categories, not the
variable's, so an `AnomalyVariable` measured as "hit"/"none" still reports
"none" even though the variable calls that class `_dummy`. Containers saved by
an earlier version are re-encoded when they are opened
* Slicing a categorical variable now drops the categories that are no longer
present, all the way through: the components go with them, and the prediction
is re-coded to the shorter list, `update` writing the winning label's position.
Before, only `labels` was reset, leaving a variable that claimed one category
and carried three. An `OrderedRockType`'s implicit values are recomputed rather
than carried over — they are positions in the label sequence, so dropping a
category shifts every one after it, and a slice would otherwise be trained
against a scale that no longer existed. A slice with nothing measured in it
keeps the categories it was declared with
* Categories that are not text are left as they are. Deriving them stringified
them, so a variable measured as `1`/`2` compared its predictions against `'1'`
and `'2'` and every metric came out at chance. They are stringified only on the
way to disk, as the variable's own labels always have been — which also fixes a
crash, older than this release, that made a variable with integer categories
impossible to save at all
* Interval columns can be renamed with `holes.rename(table, {"Pb_pct_ICP":
"Pb"})`, or `table.rename(...)` on the table itself. The roles travel with the
columns: renaming the data frame directly left them behind, keyed by the old
name, so the column quietly stopped being a grade and printing or compositing
the table raised a `KeyError`. Renaming the frame before it is added still
works as it always did — this is for a database that was built for you, by
`datasets.macpass()` or by compositing, where the frames were never in reach.
Column names become variable names in `as_point_data()`, so it is also the last
chance to tidy them before they reach a model

## version 0.5.2
* Simulated predictions are reproducible. The likelihood noise was drawn from
TensorFlow's global generator with a hard-coded seed, so `options.seed` never
reached it and two predictions of the same model gave different simulations.
The draws are now stateless and seeded from `options.seed`, in a stream of
their own so they do not follow the latent draws
* The noise on discretized blocks is drawn per sub-block position: the `k`
sub-blocks of a block get independent values, and every block gets the same `k`
values. Averaging them is what integrates the noise over the block, and the
shared pattern means the noise shifts the map rather than roughening it, which
is what makes simulations of a block model look like the field and not like
static. Since the draw is indexed by sub-block rather than by row, simulations
no longer depend on how the prediction was batched
* `prediction_batch_size` now counts the rows the model actually evaluates. A
block with a [5, 5, 5] discretization fans out into 125 of them, so the default
20000 handed the model 2.5 million rows at once and had to be shrunk by hand to
avoid running out of memory; the setting now means the same thing for every
container
* The block fan-out is built by broadcasting instead of a Python loop over
blocks — 8x faster on a 40000-block model — and the noise is broadcast over the
blocks instead of being tiled into a second copy of the largest tensor in the
prediction
* The two `white_noise` implementations, which disagreed on what "coherent"
meant, are now one on the base likelihood

* **Breaking:** `as_pyvista()` and the `fill_pyvista_*` methods no longer export
simulations by default. Each one is a full-length array in the exported object,
so a block model with twenty of them carried twenty copies of itself into
memory whether or not they were going to be looked at. Pass `simulations=True`
for all of them, an `int` for the first n, or a sequence of indices —
`grid.as_pyvista(simulations=[0, 5])`
* The simulations that are exported are now read in a single pass. The store is
chunked along rows only, so a chunk holds every simulation of a row band and
reading one column at a time decompressed the whole array once per simulation.
On a 4 million point grid with 20 simulations the read went from 2.9 s to 1.5 s,
and the default export — which no longer touches the simulations at all — from
2.9 s to 0.02 s
* `as_data_frame()` read its simulations the same way, one column at a time,
and now takes the same single pass. Its `simulations` argument also accepts an
`int` or a sequence of indices, not only a flag, so a data frame can carry a
couple of realizations instead of all or nothing. Its defaults are unchanged
* The check that skips an empty attribute is vectorized. It used the built-in
`all()` over a NumPy array, walking it one element at a time in Python, for
every attribute of every export

## version 0.5.1
* A model can now be reproduced from a single call. Parameters are initialized
at random when an object is built, which happens before any model exists to
carry `options.seed`, so the draws now come from one generator held in the new
`random` module: call `geoml.set_seed(1234)` before building and the same
objects start from the same values, in this run or the next. Left alone, the
generator is seeded by the operating system, as before. Scripts that pinned a
build with `np.random.seed()` must call `geoml.set_seed()` instead —
initialization no longer reads NumPy's or TensorFlow's global generators
* Objects now print themselves. `repr` identifies one on a single line, as the
call that would build it — `Covariance(Gaussian(), Isotropic(range=111.0))` —
reading the arguments each object already records for persistence, and showing
the *current* value of a parameter rather than the one it was built with, since
training moves it. Objects holding many or large parameters, such as a GP node,
fall back to naming their configuration. Data containers, variables and models
keep summarizing themselves as they did. This also fixes `repr` raising
`NotImplementedError` for every kernel and every likelihood, which took
debuggers and failing assertions down with it
* `str` lays out an object's state: its parameter values, and everything
registered inside it, indented. A latent network therefore reads as its
composition, from the output node down through its parents to the input, with
each node's size. Large parameter arrays are summarized by shape and range
instead of being printed in full. The four near-identical `pretty_print`
implementations in `kernels` and `transform` are now one, inherited from
`Parametric`

* geoML no longer disturbs the generators the caller is using: building a
`RandomProjections` transform used to reset NumPy's global seed outright, and
training did the same before shuffling its batches. Both now draw from a
generator of their own, and remain reproducible from the seed they are given

## version 0.5.0
* `DrillholeData` was rewritten from scratch, in a new `drillhole` module.
It is now built from a collar and an optional survey table, and interval files
(assay, lithology, and any others) are added to it separately, each as an
`IntervalTable`. Hole paths are desurveyed by minimum curvature, so deviated
holes are positioned properly; holes with no survey are taken as straight,
along the collar attitude. Databases that record a downward hole with a
negative dip are supported through `dip_positive_down=False`
* Interval tables declare the role of each column — grade, categorical,
density, flag or ignore — which decides how it is composited. Roles can be
redeclared afterwards
* Interval data is checked on entry: overlapping intervals, non-positive
lengths, missing depths and holes with no collar are reported as errors, and
gaps and intervals running past the end of the hole as warnings, with the
policy chosen by `on_error`
* New compositing methods, all of which return a new object with every table on
one shared support: `composite()` (fixed length, honouring the boundaries of a
named categorical domain), `composite_fixed()` and `composite_to()` (onto the
intervals of another table). Numeric columns are averaged weighted by length,
or by length times density where a density column is declared, skipping
missing values; categories are decided by the greatest length in the composite
* `as_point_data()` converts the interval data to points, merging the tables
row for row. Compositional and vector variables are assembled here, with the
processing raw assays need, in order: each column is divided by its unit
("%", "ppm", "g/t", …, or a number), which has to be declared and is what
lets parts measured in different units be added together; a sample missing any
one part is marked missing entirely, since the parts only carry information
relative to each other; non-positive parts are replaced by half the smallest
positive value of their own column, the usual substitution for values below
detection, which a log-ratio transform cannot otherwise take; and a rest part
is added, holding whatever is left of the whole, so a barren sample is nearly
all rest and a rich one much less so. Where the parts leave no room, the rest
is held at the smallest part found and the sample is scaled down to fit, with
a warning — which usually means a unit was declared wrongly
* The database can be cut down before it is used: `subset_region()` keeps the
holes whose collar falls within a bounding box, `subset_holes()` those named
explicitly, and `filter_intervals()` the intervals holding a given value — or,
with `whole_holes`, every hole in which that value was logged
* Logging codes can be lumped into modelling domains with
`group_categories()`, which takes a mapping from each new category to the codes
it takes in, and reports the codes left out. Since there is no GUI to click
them together, `category_legend()` lists the distinct codes with the number of
intervals and the metreage each accounts for, sorted by length and with a
`group` column ready to be edited: write it to a spreadsheet, fill the column
in, and read it straight back into `group_categories()`. Intervals carrying no
value get a row of their own, so the legend accounts for the whole table
* `fill_unlogged()` gives a category to the ground a log does not account for,
which is what a database holds when only the intervals of interest were
logged. Intervals that exist but carry no value take the new label, and the
depths no interval covers become intervals of their own, reaching from the
collar to the bottom of the hole — so a hole nobody logged comes out labelled
end to end, and the log covers every hole continuously afterwards
* `as_classification_input()` still produces points of zero effective support,
including the contacts between rock types carrying both neighbouring classes
* New `datasets.macpass()` loader for the Macmillan Pass drillhole database,
published by Fireweed Metals Corp. The data is not distributed with geoML; see
the docstring for where to get it and the terms that apply
* Memory-efficient data storage: variable arrays are now backed by NumPy in RAM
or chunked Zarr on disk, chosen automatically by size, so large projects no
longer need to hold every array in memory
* Simulations are stored as a single `(n_data, n_sim)` array (a dedicated
dimension) rather than a list of separate arrays
* New `variable.simulation(i)` and `variable.n_sim`: a single simulation can
again be handled as an attribute, with the usual `as_image()`, `as_cube()`,
`smooth()` and contouring helpers
* Grid and block coordinates are now generated lazily: a regular grid no longer
holds its full `(n_data, n_dim)` coordinate array in memory, but produces the
requested rows on demand, so very large grids can be built and predicted into
without the coordinates dominating RAM
* Point coordinates and `GaussianData`'s input variance are stored the same way
as variable arrays (NumPy in RAM or Zarr on disk, by size), so a large point
cloud no longer has to stay in memory
* Fixed a bug where the input variance was rebuilt for the whole object on every
prediction batch, making prediction quadratic in the number of points; it is now
generated for the requested batch only
* Fixed `GaussianData`: predicting into one no longer fails, subsetting keeps the
object's class and variance instead of degrading to `PointData`, and the variance
is included in `as_data_frame()`
* Containers can be persisted to and reloaded from a single Zarr store with
`to_zarr()` / `open()`, covering all point-based containers and variable types
* Trained models can be saved and loaded whole with `model.save()` and
`Model.open()`, in a new `persistence` module: structure, trained parameters
and training data are all kept, so a reloaded model predicts exactly as it did
and can be trained further. It remembers its variables and their types, and so
creates them on any new data object it predicts on. `Model.open(path, data=...)`
rebuilds the same model around a different data set
* Quantiles and probabilities are computed lazily in a single pass over the
simulations, without materializing them
* `reset_probabilities()` is now the inverse of `reset_quantiles()`: it takes
cutoff values and returns cumulative probabilities in (0, 1)
* Fixed prediction of categorical variables, which failed with a `TypeError`
after the prediction posterior started being cached between batches
* Fixed variables being degraded to a more basic type when built from an
existing one, either by predicting on a new data object or through
`from_data_frame()`: a categorical variable became a rock type variable, an
ordered rock type became an unordered one, and an anomaly became a plain binary
variable. The same applied to data objects, where `Blocks2D.from_bounding_box()`
and its relatives returned a plain grid
* `CategoricalVariable` can now be built from a data frame with a single
measurements column, instead of the two contact columns a rock type needs
* Fixed the `n_sim` argument being ignored when predicting with the standard
`GP` model, which failed for any value other than 50
* Fixed construction of `OrderedRockType` and rock-type/binary variables from
string measurements
* Fixed a bug where a parameter shared between components (e.g. a transform
reused by several kernels) was counted more than once by `get_parameter_values`
and `save_state`
* New dependencies: `zarr`, `xarray`, `dask`

## version 0.4.1
* Support for predictions over blocks with discretization
* Delta method for change of support

## version 0.4.0
* Implemented multivariate data and likelihoods
* Warpings are now multivariate
* New warpings: `PCA`, `RobustPCA`, `Rotation`, and `ContinuousNormalizingFlow`
* Streamlined code to deal with compositional data
* Streamlined quantiles and percentiles computation, now directly from simulations
* Added option to smooth data when converting it to data to image or cube format
* Added convenience methods to compute model metrics


## version 0.3.5
* Support for rotated 3D grids
* Simulations now have the option to include the likelihood variance
* Improvements and bug fixes
* Product of Experts is now the default for GP latent variables

## version 0.3.4
* Improved pyvista integration
* Multiscale modeling did not work
* Compatibility with TensorFlow v2.11

## version 0.3.3
* Improvements and optimizations
* Heteroscedastic likelihoods
* A likelihood for conformable layers
* A likelihood for limited time-aware implicit modeling
* Ability to use a random field to move data points
* Ellipsoidal trends
* Limited support for faults
* (Experimental) multiscale modeling (refinement with increasingly denser inducing point sets)

## version 0.3.2
* Tensorized latent variable removed for now (back to the old chalkboard).
* Full deep GP implementation.
* Added Jura dataset.
* Added likelihoods for compositional variables.
* `kernels` module now has a specific object for covariance functions.
* Implemented the ability to convert data objects to `pyvista`.
* Implemented `Surface3D` data object.

## version 0.3.1
* New autoregressive latent variable.
* New tensorized latent variable.
* New Product of Experts latent variable.
* Spline warping is now centered at zero.
* Ensembles now handled in a specific model.

## version 0.3.0
* Introduced variational models.
* All training is now gradient-based.
* Changed the data manipulation system, defining variable types (continuous,
categorical, etc.) and Attributes (mean, variance, entropy, etc.) that can be
accessed and plotted directly.
* Plotly interface is now in a specific module.
* New `Section3D` data object.

## version 0.2.0
* Code updated to TensorFlow 2.0.
* Cubic convolution implemented in TensorFlow.
* Simplified kernel API.
* New auxiliary functions in `tftools` module.
* Cubic splines implemented in TensorFlow.
* Added Cerro do Andrade dataset.
* Notebooks moved to Google Colaboratory.
* Training is now based on Particle Swarm Optimization.
* Included a `GPOptions` class to control verbosity, batch size and
other model options.
* The covariance matrix for directional data is now computed with a 
finite difference method.
* Drillholes can now be segmented in roughly fixed intervals.

## version 0.1.3
* Introduced parallel sparse cubic convolution interpolation.
* Introduced the sparse GP model.
* Introduced the SPICE model for scalability.
* New auxiliary functions in `tftools` module, such as 
conjugate gradient solver and Lanczos decomposition.
* Limited support for modeling non-spatial data.

## version 0.1.2
* Introduced the `jitter` parameter in the models, for improved 
numerical stability.
* Corrected a bug where setting the value of a parameter beyond its limits
would not extend the limits.
* Implemented the `prod_n()` and `safe_logdet()` functions in the 
`tftools` module.
* Implemented the `aggregate_categorical()` method for point data methods.
* Optimized the batch prediction process.
* Implemented saving and loading for model parameters.
* Implemented the neural network transform.
* Now multiple transforms can be chained and/or shared between multiple
kernels.
* The classification algorithms now output an uncertainty metric, weighting
the entropy and predictive variance.

## version 0.1.1
* Added support for products of kernels.
* Fixed bug in `geoml.tftools.prod_n()` function.
* `geoml.kernels.Gaussian.covariance_matrix(x, y)` now
adds some jitter to the covariance matrix when x == y, to
avoid Cholesky decomposition problems.
* `geoml.warping.Softplus` now corrects non-positive values
in its input.
* Corrected a bug where the wrong nugget would be added
while making a prediction.
* Added sunspot number data and example notebook.
* Implemented cubic convolution fully in TensorFlow.
* Set the default `n_knots=5` in `geoml.warping.CubicSpline.__init__()`.
