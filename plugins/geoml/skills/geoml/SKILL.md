---
name: geoml
description: >
  Working knowledge of the geoML Python package (github.com/italo-goncalves/geoML):
  variational Gaussian processes for spatial data, implicit geological modelling,
  block models, drillhole data, compositional and categorical variables, warping and
  likelihoods, inducing points and local experts, cross-validation and calibration.
  Use this skill for any task involving geoML -- writing modelling code or notebooks,
  reading its output, choosing a kernel/warping/likelihood, or navigating the
  package. It says what to build and why; the installed package's catalogue says
  exactly what each class accepts.
---

# geoML

How to use the geoML package: the object model, the workflow, the
recommendations and the geostatistical intuitions its API takes for granted.
It says *what to build and why*. It does not list arguments: the installed
package answers that exactly, through its catalogue (§0). Where anything here
disagrees with the code, trust the code.

**Writing a notebook or example code? Read `references/notebook-style.md`
first**, for the import aliases, the workflow arc, the plotting conventions
and the tree paths. **Worked examples are the manual's chapters**, in
`references/manual/`, each run against the package at every release (§4).

---

## 0. Looking things up: the catalogue

Every class and function a model or a script may use is described by the
installed geoML itself: arguments, defaults, bounds, how a node's size
follows from its arguments, which parents it takes, and how stable it is.
Ask it rather than guessing, and before writing any constructor call:

```bash
python -m geoml.catalogue --show BoxCox          # one entry, as text
python -m geoml.catalogue --show BasicGP --json  # the same, as JSON
python -m geoml.catalogue --list                 # the categories
python -m geoml.catalogue --list warping         # one category's entries
```

A short name that means two things (`Gaussian` is a kernel and a likelihood)
lists the dotted candidates instead; pass the dotted one. The answer is for
the version installed where the command runs, which is the version the code
will run against.

**Stability.** Every entry is one of three:

- **public**: use freely.
- **experimental**: works and is tested, but its interface or its
  recommendation may still change. Say so when you use one.
- **internal**: kept so that old saved models load. Never build a new model
  with one; `--list` leaves them out.

Where geoML is not installed, the same descriptions are on the reference
pages of the documentation site, https://italo-goncalves.github.io/geoML/reference/.

---

## 1. The package

**Install:**
```bash
pip install git+https://github.com/italo-goncalves/geoML
```
**Backend:** TensorFlow 2.x + TensorFlow-Probability, GPU-accelerated. All
computation is in `float64`: geostatistical matrices are ill-conditioned and
`float32` breaks the Cholesky factorizations. One exception: where
TensorFlow sees a GPU, the large elementwise arrays of the quadrature a GP
node takes over an uncertain input run in `float32`
(`GPOptions(quadrature_precision=None)`, the default), every product and sum
after them in `float64` -- held-out scores unchanged, results moving in
about the eighth digit against a CPU run -- and so do the realizations'
random-feature products; pass `"float64"` to keep one precision everywhere.
TensorFloat-32 is switched off while a model trains or predicts (0.10.19),
so a GPU run repeats from one process to the next to about 2e-7 rather than
landing on whichever product XLA's autotuner timed fastest. Realizations are *stored* as `float32` (half the disk,
every read widened back to `float64`); `geoml.set_realization_dtype("float64")`
keeps them wide.

**License:** GPL-3 (dual-licensed; see README). **Version:** 0.12.4.

**Layout:** five subpackages (`data`, `latent`, `math`, `stats`, `viz`) plus
the older `plots`, around modules left flat on purpose: `models`,
`likelihood`, `kernels`, `transform`, `warping`, `parameter`, `datasets`,
`metrics`, `persistence`, `storage`. A saved model records the dotted path
of every class in it and imports it by that path when it loads, which is
why those modules never move.

### 1.1 The object model

- **Containers hold data and predictions.** `PointData`, the grids
  (`Grid1D`/`Grid2D`/`Grid3D`), the variable-size block model `BlockSet3D`,
  and triangulated meshes (`Surface3D`, `Solid3D`). A container holds
  *variables* (continuous, vector, compositional, categorical), and each
  variable holds *columns*: measurements, a prediction, variances,
  quantiles, realizations.
- **Everything in a container is reached by tree path.**
  `container.values("V/prediction")` is a numpy array,
  `container.get("V/quantiles/0.5")` the column itself (for `as_image()` or
  `get_contour()`), `container.tree()` the picture of what is there.
  `_metadata/...` holds per-location facts the model never reads: hole ids,
  depths, folds, filters. Paths are in `references/notebook-style.md` §0.
- **A model is a latent network plus one likelihood per variable.**
  `models.VGPNetwork` is the core. The network is built from `latent` nodes:
  an input node carrying the inducing points, GP nodes, and operations that
  combine them. Its **leaves** are where the likelihoods attach: pass one
  leaf per likelihood, or name them together with
  `variables={"Rock": likelihood, ...}`. A likelihood carries a **warping**,
  the monotone map from the data to the Gaussian scale the model works on.
- **Predictions are written into the target container, not returned.**
  `model.predict(grid)` fills the grid's columns. `grid.unpredicted()` names
  what no prediction reached yet, so a cancelled or partial prediction is
  finished with `model.predict(grid, where=grid.unpredicted())`.
  `grid.clear_predictions(where=...)` empties what was predicted at some
  locations and keeps the measurements; `grid.drop(name)` removes a
  variable whole.
- **Long calls report and can be cancelled.** Inside
  `with geoml.progress(callback):` training, prediction, refinement,
  cross-validation and mesh sets report each unit they finish; the callback
  raising cancels the call. A refinement's events carry what each pass cut
  in `detail`.
- **Everything trainable is a `Parametric`** holding `RealParameter`s,
  constrained through their transforms and trained by Adam. Bounds a
  constructor clips to are in the catalogue.

### 1.2 Worked example (Jura, categorical)

```python
import geoml
import geoml.latent as gl, geoml.transform as tr
import geoml.kernels as kr, geoml.likelihood as lk

geoml.set_seed(1234)                      # BEFORE constructing anything
jura_train, _ = geoml.datasets.jura()
labels = list(jura_train.get("Landuse").labels)

network_input = gl.BasicInput(
    inducing_points=jura_train, transform=tr.Isotropic(0.5))
network_output = gl.BasicGP(
    parent=network_input, size=len(labels), kernel=kr.Matern32(),
    fix_range=True)

model = geoml.models.VGPNetwork(
    data=jura_train, variables="Landuse", latent_network=network_output,
    likelihoods=lk.CategoricalGaussianIndicator(n_components=len(labels)),
    options=geoml.models.GPOptions(verbose=False))
model.train_full(5)

grid = geoml.data.Grid2D(start=[0, 0], end=[6, 6], n=[21, 21])
model.predict(grid)                       # writes into the container
image = grid.get("Landuse/predicted").as_image()
```

`model.to_dot()` renders the network as a diagram. The full modelling arcs
are the case-study chapters: Walker Lake (15), Jura with a non-stationary
multivariate network (16), and a folded vein in section, stationary
against `GPWalk` (17).

### 1.3 Where things live

| Module | For |
|---|---|
| `data` | the containers and variables, meshes, block models, drillholes (`DrillholeData`, converted to points and never fed to a model), Zarr storage, and `data.inducing` for building inducing points |
| `latent` | the nodes a network is built from |
| `likelihood`, `warping` | the observation model and the map to the Gaussian scale |
| `kernels`, `transform` | covariance functions, and the transforms of the input they read (anisotropy, projections, faults) |
| `models` | `VGPNetwork`, `GPOptions`, and the workflows as free functions: `refine`, `cross_validate`, `search_throw` |
| `metrics`, `plots` | scores, and figures in two backends (`Explorer` for print, `Interactive` for plotly) |
| `datasets` | the bundled data (§3) |

`python -m geoml.catalogue --list CATEGORY` gives the classes of each.

### 1.4 Recommendations

What was measured to work, as of this version. Arguments for each class are
in the catalogue.

- **Warpings.** A single positive grade: `BoxCox` then `ZScore`; where the
  data hold zeros, pass `BoxCox(..., shift=None)`, which sets each column's
  shift to its smallest positive value at `initialize` -- the default
  millionth sinks the zeros far down the logarithm and steepens the
  inverse. A variable centred on zero:
  `YeoJohnson` then `ZScore`. A vector of grades: `BoxCox`, `RobustPCA`,
  `ZScore`, `SinhArcsinh`, `ZScore`, chained with `ChainedWarping`. These
  parametric links replaced `Spline`, which stays for saved models (with
  `backbone="rq"` if you use it anyway). One marginal transform is where
  the benefit stops: stacking rotation-and-spline pairs made held-out
  scores worse. A model with a `RobustPCA` saved before 0.10.7 reopens
  with other axes than it trained with (it warns): refit and save it again.
  End a chain with `ZScore`. `BoxCox`, `Log` and `Spline` take
  `linear_tails=True` by default since 0.10.16 (a model saved before
  opens with it off): beyond the data their way back grows
  linearly, where a trained exponent of zero makes `BoxCox` an exponential
  that, compounded by a spline's steep tail and a projection, put block
  realizations at 1e7 times the data's maximum. The model warns before
  training when a chain would do that. Since 0.12.1 a prediction also warns
  where its values pass the whole their unit measures (above 100 for
  `"%"`, 1e6 for `"ppm"`), so declare a grade's unit.
- **Noise law.** For a skewed grade under a log-like link, prefer a
  Gaussian likelihood: a heavy-tailed law (`Laplace`, `EpsilonInsensitive`)
  pushed back through the link can have an unbounded variance in data units
  and over-wide intervals, though its bound may look better. `initialize`
  warns where that is the case and names the noise rate below which the
  mean or the variance has no finite value; a Student's t there has none. For data with
  gross errors, `likelihood.Mixture` (experimental) names the bad readings,
  with its warping led by `ZScore(robust=True)`.
- **Several populations.** Where one variable is drawn from populations that
  differ in level or skew, ore and waste say, use
  `likelihood.LikelihoodMixture` over continuous likelihoods, each with its
  own warping. With `shares="latent"` the shares change from place to place:
  read them from a GP node of their own, apart from the populations', and
  where a domain was logged let a `CategoricalGaussianIndicator` with
  `bias=True`, trained on every logged interval rather than the assayed ones
  alone, read the same node. On one deposit it beat a single likelihood on
  every metal out of fold, but its intervals came out narrower than the
  held-out data supported; check them.
- **Inducing points.** The data's own locations plus a regular backbone,
  divided into overlapping experts: `data.inducing.experts` over
  `data.inducing.combine`. Where the survey does not fill its box -- a fan
  of drillholes -- take the backbone from `data.inducing.from_hull`, which
  keeps the lattice inside the data's hull and a margin around it.
  `data.inducing.from_cover_tree` places points no closer than a given
  separation (with `transform=` for anisotropy), the guarantee of
  numerically stable sparse GPs; whether it scores better than k-means at
  equal counts is not yet measured. A rough kernel (exponential,
  spherical, Matérn 3/2) needs inducing points close to every location the
  model will be asked about -- a lattice as fine as the data, the data's own
  locations among the points: elsewhere the variance the points cannot
  reach, `1 - k K⁻¹ kᵀ`, stays in the prediction and the realizations, and
  on a 10-unit lattice over Walker Lake it was two-thirds of the reported
  variance at the samples, the intervals hedging and the variogram fan well
  above the data. Experts
  come out compact and share points with every neighbour once each borrows
  at least as many points as it has neighbours: keep experts large enough
  for their overlap (an overlap of 0.1 on 25-point experts cannot reach six
  neighbours). How many points a model can absorb depends on the whole
  configuration; measure it on held-out data rather than carrying a number
  across problems.
- **Structure.** One variable influencing another: `Linear` off the first's
  field, added to the second's GP through `LinearCombination`, with
  `unit_norm=False` so the model can decline the influence. A field that is
  not stationary: `GPWalk` moves the coordinates and a stationary kernel
  reads the moved space. Build the GP reading the walk with
  `isotropic=True`: a range per direction there is a second description
  of the anisotropy, which belongs in the input's transform. Left to
  train, the walk's strength stays short under the joint rule and bends
  the space without folding it; `reach=` holds it (half a transformed unit
  folded a drilled vein the way the releases before 0.9.0 did, a full unit
  tore it into pieces), so choose it on held-out data. A walk's
  memory grows with its steps and with the square of the points per
  expert; where `train_by_expert` still runs out of device memory,
  `coverage` below its default computes fewer experts a batch.
  Independent parts of a model can sit on
  independent trees, one leaf each. Chapter 16 builds the first two, one
  leaf per variable.
- **Depth.** Since 0.9.0 a GP node reading another node's uncertain output
  averages its kernel over it, the covariance between locations included
  (the expected kernel, `GPOptions(propagation="joint")`, the default); a
  model saved before keeps the old rule, which made deep networks
  overconfident (`propagation="marginal"`). Build a deep network with the
  coordinates concatenated beside the inner GP (`Concatenate(root,
  inner)`). A GP on an uncertain input takes the Gaussian, exponential,
  Matérn or rational quadratic kernel; spherical and cubic are refused
  there, and the error message says so. Since 0.10.0 a GP node whose own
  inducing points are uncertain -- a deep layer, a walk's reader -- takes
  its variance in closed form (`GPOptions(deep_moments="hinge")`, the
  default; `"blur"` and `"bound"` the other closed forms, `"quadrature"` what
  a save made before keeps). Give such a node the Gaussian kernel: it is
  one component where a Matérn or the exponential is eight, a step nearly
  three times faster under the hinge, and under `"bound"` the others are
  slower than the quadrature by far (the model warns). Since 0.9.4 the
  realizations carry the variance the prediction reports
  (`GPOptions(full_variance=True)`, the default for a new model): a GP
  reading an uncertain input takes its
  second moment with its own inducing inputs uncertain too and draws
  through its parent's realizations, and every GP node's realizations carry
  what its inducing points leave out, shallow models included -- except a
  spherical or cubic node, whose kernel has no random-feature form: it
  carries the explained part only, and the model warns. A model
  saved before keeps 0.9.3's realizations, which held only the explained
  part -- a third to three fifths of a deep model's variance. On a
  `GaussianInput` a `BasicGP` takes the mixture's moments (the variance of
  the mean over the input included); `UncertainInputGP` is deprecated. A
  location error is still better
  left untold: a noise term absorbs it. That variance costs time and
  memory in proportion to the inducing points; experts do not shorten it,
  `train_by_expert` holds a fraction of it in memory.
- **Training.** `GPOptions(training_tolerance=0.01)` stops once the bound
  has settled; the last few percent of the bound buys sharpness held-out
  data does not support.
- **Many experts.** When memory grows with their number, train and predict
  an expert at a time: `model.train_by_expert`, `model.predict_by_expert`,
  `refine(..., by_expert=True)` for a block model, and `by_expert=True` on
  `predict_measurements` and `predict_node` (`cross_validate(method=
  "by_expert")` draws its measurements so too); a prediction's
  batches are sized to the device for the experts it computes at once --
  on a GPU measured on its first batches, each group's -- so
  `prediction_batch_size` is a cap, not a size to tune. It matched or beat
  `train_svi` on CRPS and on a deposit's rock types in a third to a half of
  the device memory, a little behind on rmse on a smooth synthetic field.
  Fewer, larger experts scored better than many small ones at a fixed
  total of inducing points. A deep GP fed by another needs the coordinates
  concatenated into its input to stay local; one fed by a GP alone spreads
  every expert over the field. Five nodes are refused; the message names
  them.
- **Expert weights.** Since 0.10.6 a new model fixes each expert's weight
  by how well its inducing points cover the location, wherever the network
  allows (`GPOptions(expert_weights=None)`): a GP reading an uncertain
  input (a GP on a GP, a walk's reader) then predicts each group of
  locations with its own experts only -- five times faster at half the
  memory on a GeoScape walk network -- and it scored better held out on a
  deposit's rock types (20 experts) and on the folded vein's walk, but 4-7%
  worse rmse on two small shallow sets whose kernel range is long against
  the experts, where `expert_weights="variance"` (each expert weighted by
  its own posterior, the rule before 0.10.6) is worth comparing on held-out
  data. `expert_temperature` and `expert_blend="balanced"` exist and helped
  nowhere consistently. Look at the map past the samples before trusting
  coverage weights there: on Jura (four experts on the data plus a
  backbone) they drew a confident rock type in unsampled corners and a
  seam between experts, which no held-out site could see, and one expert
  on the data's 259 locations scored as well in half the time.
- **Validation.** `PointData.spatial_k_fold` writes folds that resemble the
  real prediction task, `models.cross_validate` scores the model out of
  fold, and `models.conformalize` recalibrates the intervals.
  `models.score_measurements` gives the same scores for a model's draws at
  any measured container -- a validation set, or the training data. In-sample
  scores flatter; only out-of-fold ones speak for the ground between samples.
- **Block models.** A `BlockSet3D` refined by `models.refine`: predict
  coarse, split only the blocks the prediction's surface runs through and
  whose realizations agree on it -- their coherence, at least 0.2 and
  above the noise floor (a block the model is merely unsure about is left
  whole, however its mean wobbles across a cut-off) -- predict what the
  split made. A block is predicted as one row through its support, its
  sub-blocks, so a network that cannot read a support (a model saved under
  the marginal rule, `UncertainInputGP`, `GradientConstrainedInput`)
  refuses a block model; a saved deep model or walk reads blocks once its
  options are switched to `propagation="joint"` and
  `expert_propagation="independent"` and it is trained a little under
  them. A categorical prediction on blocks holds each category's
  `proportion` of each block in every realization (its mean is
  `probability`) and the spread inside the block (`dispersion`), and a
  block is split where a category's contact runs through it. `MeshSet` contours a column for the prediction and every
  realization at once, with volumes measured as it goes; a limit given as
  `(other_set, key)` cuts each realization by that set's body of the same
  realization. A set built with `store=` and stopped is finished with
  `MeshSet.resume(store, blocks)`, which keeps what was made.

### 1.5 Theory → code

The papers and the code name the same things differently.

| Paper concept | In the code |
|---|---|
| Inducing points $\mathbf{T}$, $\mathbf{u}$ | the container given to `BasicInput(inducing_points=…)`, read by the GP nodes above it |
| DGP uncertainty propagation | each node hands on a mean, a variance and its covariance with the inducing points; there is no separate class |
| Expected kernel | inside the GP nodes, under `GPOptions(propagation="joint")` |
| Paciorek kernel | the propagation before 0.9.0, kept for older saves as `propagation="marginal"` |
| SDE node | `latent.GPWalk` |
| Local experts | overlapping inducing sets from `data.inducing.experts` |
| CLR transform | `warping.CenteredLogRatio` |
| PCA after CLR | `warping.PCA` / `warping.RobustPCA`, at most n − 1 components for n parts (more is refused) |
| ε-insensitive likelihood | `likelihood.EpsilonInsensitive` |
| Boundary / contact likelihood | `likelihood.CategoricalGaussianIndicator` and its hierarchical twin |
| Forbidden contacts (which rocks may touch) | `data.ContactGraph` → `category_map()` → `likelihood.CategoryMapIndicator` (experimental) |
| Structural / dip-strike field | `latent.GradientConstrainedInput` with directional data |
| Warped GP | a warping chain on the likelihood (§1.4) |
| Multivariate weight matrix $\mathbf{M}$ | `latent.LinearCombination` |

### 1.6 Gotchas

- **Reproducibility:** call `geoml.set_seed(seed)` *before constructing
  anything*. It is the only knob: parameter initialization and a model's
  simulation stream both draw from it, and a saved model keeps its seed.
  `cross_validate` draws each fold's fresh variational state from the same
  generator, so two runs in a row differ; set the seed right before each
  run that must repeat. Predictions are compiled with XLA for a new model
  (`jit_predict`, falling back where XLA refuses); compiled and plain agree
  to rounding, realizations included. A model that trains on realizations
  (a non-Gaussian leaf, a mixing warping) draws them afresh every step
  (`fresh_training_draws`, the
  default for a new model): its training log is a noisy estimate of the
  bound, still exactly repeatable, and a model saved before 0.9.3 keeps
  the fixed draws it was trained with.
- **A GP node's prior mean is zero** since 0.9.4 (`bias=False`): away from
  its data a field returns to zero, so an indicator connects its samples
  where a trained constant let it ring each with a blob. A categorical
  likelihood's class prior belongs on the likelihood:
  `CategoricalGaussianIndicator(bias=True)` gives the majority category the
  ground away from the data. `bias=True` on a GP node trains a constant per
  expert and output, for a field whose level carries meaning. A model saved
  before keeps its trained bias.
- **Every categorical likelihood trains on the probability it reports**
  (0.12.4): the observed category's probability under the rule its
  realizations follow, and a contact as a band of half width `tol` about
  the two categories' boundary. Read a categorical model's `probability`
  as the share of the realizations each category holds. A model saved
  before trains each indicator column on its own (`scoring="columns"`);
  leave new models on the default.
  A category's `simulations` are its field in each realization (positive
  where the realization puts it, zero along its contacts) for every
  categorical likelihood, so `MeshSet` reads them by the largest field
  whatever `rule=` says; the latents are `predict_node`'s, never the
  container's.
- **A category map is a geological statement, not a fit.** Build the
  contact graph from the data (`ContactGraph.from_points(data, var,
  hole="HOLEID")` or `DrillholeData.contact_graph`), show the user its
  counts and `plot()`, and let them drop or add pairs before
  `category_map()`; a complete graph forbids nothing, so the plain
  indicator is the simpler choice there. Give each latent of the
  experimental `CategoryMapIndicator` a GP of its own (their ranges differ
  widely), and
  read the fit with `Explorer.category_map()`. The builder writes box
  rules: threshold branches only, a category repeated where the graph
  needs it (the warning names it), probabilities exact, nothing about the
  map trained but how a repeated category's share is split between its
  copies. Far from the data each category takes one in N; pass
  `shares="data"` for the declustered proportions. Where the user knows
  which rocks are younger, pass `category_map(order=[oldest, ...,
  youngest])`; `contacts.priority_map(labels)` is
  `HierarchicalGaussianIndicator`'s rule as a map, through one latent
  fewer. A hand-written simplex
  branch depends on its start (the record has the spread); compare models
  by held-out scores, not the bound, which carries a simplex branch's
  share anchor. A logged class read by
  `as_point_data(classes={name: column})` is a rock type holding each
  class's share of each row (a composite split between classes, each
  contact a row of half of each of its two), for every categorical
  likelihood and the graph builder alike, on its intervals' supports or
  as points; a contact is read as one only at a point, and on a support a
  row scores its shares. `classes_as="mass_fraction"` is the old route,
  deprecated. Offer no nugget for it: the log has placed every change of
  class. The
  guarantee is about points: a long interval may hold classes that never
  touch.
- **`values()` for what you compute with, `get()` for what you draw.**
  Never `values()` a bare `simulations` path: it reads every realization
  into memory at once, fatal on a block model. Read one realization
  (`"V/simulations/7"`) or reduce in row bands.
- **Open a store you only read with `mode="r"`.** A container's `open`
  defaults to `"r+"`, and a prediction into it writes into the store.
  Read-only, a write lands in a copy held in memory (or a temporary
  store) and the store stays as it was; `to_zarr` writes the result
  elsewhere, never over the store a container reads from.
- **The stored realizations are of the ground; a measurement scatters
  around it.** Comparing a prediction with an assay needs
  `model.predict_measurements`, not the stored realizations -- and
  `simulation_pairs` draws the stored ones, so even a perfect model shows
  them narrower than the measured half.
- **A node inside the tree is predicted with `model.predict_node`**, into
  a `LatentVariable` on the latent scale: what a `GPWalk` did to the
  coordinates, what a trend adds. Points only, never a block model; its
  realizations match the leaf's through operation nodes, not across a GP.
- **Do not build models in a loop and expect the memory back.** TensorFlow
  keeps a trained model's graph machinery after the model is gone.
  `cross_validate` swaps data into one model for that reason; do the same.
- **Scripts use bare aliases** (`import geoml.latent as gl`); package source
  uses underscore-prefixed ones. Never mix the two.

---

## 2. Common intuitions

- **Kriging = GP posterior mean**, exactly. The VGP generalizes it to
  non-Gaussian likelihoods.
- **Inducing points are pseudo-data summarizing the real data.** More is a
  better approximation and slower training.
- **The ELBO's KL term is automatic regularization**: it keeps the model
  from fitting noise.
- **The ε-insensitive likelihood is the GP analogue of SVM regression.**
- **A warping maps a Gaussian latent field to a non-Gaussian marginal.** The
  GP still models a Gaussian field.
- **Non-stationarity in geology often comes from geometry** (folds,
  faults). Moving the input space makes a stationary kernel non-stationary
  in the original space.
- **In implicit modelling the sign of the potential field matters, not its
  magnitude.** A contact constrains the field to cross a threshold.
- **Compositional data live on a simplex.** A log-ratio transform maps them
  to real space; back-transforming must restore the closure. A log-ratio
  takes no zero. `warping.PowerSimplex` (experimental; Box-Cox of each
  share, back by a weighted entmax) runs from the log-ratio rule at `alpha=0` to
  `ScaledSimplex` at `alpha=1`, and its way back can return any number of
  parts at zero; zeros in the data it takes only at a fixed `alpha=1`.
  Choose the power rather than train it: under the usual likelihood a
  trained power settles toward the middle of its range. Assays that are
  exact fractions of the whole sample, with real zeros or parts not
  assayed in every sample, are a `MassFractionVariable`
  (`add_mass_fraction_variable`, or `mass_fraction=` on the drillhole
  conversion), not a composition: the zeros are kept, and a row missing
  parts keeps the ones it has. Give it `likelihood.CensoredSimplex`
  (experimental) over a `PowerSimplex` and a `ZScore`: a zero is scored as
  a probability, a missing part is integrated out, and the power can be
  trained under it, which it cannot under `Gaussian`. On synthetic data
  its measurement samples hold zeros as often as the data; on one real
  deposit whose assays held none they were zero a third of the time, so
  compare the share of zeros in `predict_measurements` with the data's
  before reading a probability below a cut-off off them. Any other likelihood trains on the
  complete rows and says how many it left out. Compare such models by
  held-out scores: the censored bound is on a different measure. To look at such
  data, `pairs(power=...)` and `pca(power=...)` open it up by the same map
  at a power above zero. Links after the simplex warping that mix the parts
  (`RobustPCA`), or that drop one direction (`PCA(D, n_components=D - 1)`,
  which loses nothing a composition holds), are allowed, but then the model
  trains only by `train_sem`; on a real deposit that was as good as the
  elementwise chain at a seventieth of its time.
- **A sample is the interval it was taken over.** Cut drillhole
  intervals into pieces with `DrillholeData.as_point_data(piece=)`
  (`"auto"`, or a length shorter than the reader's range) rather than
  compositing to one length: each row then holds its support, trains as
  the average of its points, and is predicted and measured over it. On a
  real database with mixed interval lengths, raw intervals at their
  supports tied the same samples at points and beat composites. A nugget
  (`nugget=`, `nugget_range=` on a continuous likelihood or
  `CensoredSimplex`) separates short-range ground from measurement error,
  and can only be told from it where supports of several sizes are mixed;
  expect it to take most of the short-scale variance, and check it on
  held-out holes, since on real assays it cost a few percent of the score.
- **A value below detection is a limit, never a number to substitute.**
  Give the variable its `censoring` codes (-1 below the number held, +1
  above; drillhole tables parse `<0.01` and take `detection_limits=`), and
  an elementwise chain scores them exactly with the usual trainers: on
  Walker Lake, half the samples censored, half-the-limit substitution cost
  a tenth of the CRPS and dropping them double. Under a warping that mixes
  the columns the usual trainers leave censored entries and partial rows
  out, and `model.train_sem` completes them by stochastic EM instead; the
  catalogue's `train_sem` field on each likelihood says when it applies.
  A part of a mass fraction takes the codes too, and `CensoredSimplex`
  scores them on both routes. Curate closed rows before modelling: where
  the assayed parts leave nothing the limits can hold (a lone censored part
  is the number held itself), the model warns and reads those parts as not
  assayed. Held out by hole on one deposit, censoring
  the parts earned nothing over leaving those entries out, so measure it on
  your own data before relying on it.
- **A held-out score measured at sampled locations cannot speak for the
  ground between them.** A regular backbone of inducing points is there for
  the map, and a validation set from the same campaign cannot notice it.

---

## 3. Datasets

`geoml.datasets` bundles `walker()`, `jura()`, `ararangua()`, `andrade()`,
`arctic_lake()`, `example_fold()` and `sunspot_number()` (which downloads
from sidc.be). `macpass(path)` reads a drillhole database the user
downloads themselves. The research line also used data that are not
bundled: the Passo Feio dip/strike data, a quartz-vein drillhole set, the
Zhang gold data and the Thalanga VHMS assays.

---

## 4. The manual

`references/manual/` holds the manual's chapters, copied at each release
from the repository, where every code block in them is run. Read the one a
task touches before writing code for it; the case studies are the complete
arcs.

| Chapter | Covers |
|---|---|
| `01-why-another-geostatistics.md` | what the approach offers over kriging |
| `02-the-gp-is-kriging.md` | the GP posterior as kriging |
| `03-inducing-points-and-the-elbo.md` | inducing points, experts, the bound |
| `04-warpings-likelihoods-and-the-gaussian.md` | warpings and likelihoods |
| `05-latent-networks.md` | building networks, deep models |
| `06-categories-and-boundaries.md` | categorical variables and contacts |
| `07-simulation.md` | realizations and derived variables |
| `08-change-of-support.md` | blocks and support |
| `09-from-database-to-data.md` | drillhole databases to point data |
| `10-containers-and-addressing.md` | containers and tree paths |
| `11-building-and-training.md` | constructing and training a model |
| `12-prediction-blocks-and-surfaces.md` | predicting into grids, blocks and meshes |
| `13-validation.md` | folds, cross-validation, calibration |
| `14-reporting.md` | grade-tonnage, swaths, figures |
| `15-case-study-walker-lake.md` | a positive grade in 2D |
| `16-case-study-jura.md` | a non-stationary multivariate model with rock types |
| `17-case-study-folded-vein.md` | a folded vein in section, stationary against a walked input |

Figure links point at the documentation site. Chapter 17 reads its truth, a
small raster, from `docs/manual/data/` in the repository.
