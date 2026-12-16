# geoML

Machine learning models for spatial and geoscientific data, built on
variational Gaussian processes. This file is the project's glossary: what
each word means here, and which near-synonyms to avoid. It carries no
implementation detail — that is what `CLAUDE.md`, the reference pages and
the design records under `docs/` are for.

## What is being modelled

**Ground**:
The quantity that exists at a location, independent of anyone measuring it.
What a prediction reports, with the measurement error already averaged out.
_Avoid_: truth, reality, actual value

**Measurement**:
A reading somebody took, which scatters around the ground by the
measurement error. What an assay is, and what a model must be compared
against — never against the ground it predicts.
_Avoid_: observation, sample (a sample is a piece of rock, not a number)

**Support**:
The volume a value stands for: a core length, a block, a point. Two numbers
of the same variable are only comparable on the same support.
_Avoid_: scale, resolution

**Support point**:
A small ball of ground inside a support, with a weight, used to average
over it. A support of any shape is its set of support points: a long core
is a string of them, a block a packing of them; a point is a support with
one ball of no size. The sub-blocks of a block are its support points.
_Avoid_: piece, discretisation point, sub-sample

**Location uncertainty**:
How far a sample may lie from where it is recorded to be (survey error,
a missing coordinate). It moves a whole support at once and is never
averaged over: an uncertain point is still one point.
_Avoid_: input variance, support (a support is averaged; an uncertain
location is not)

**Realization**:
One draw of a whole field, internally consistent across locations, so that
a quantity computed from several locations at once is honest. A set of them
is an *ensemble*.
_Avoid_: simulation run, sample path, scenario

**Cut-off**:
The value a decision turns on — a mining cut-off, a contaminant limit.
Declared on a variable and carried to whatever is predicted from it.
_Avoid_: threshold, grade limit

**Proportion**:
The share of a block, over its sub-blocks and its realizations, **at or
below** a cut-off; for a category, the share of the block inside it. The
share above, the part a mine would call ore, is one minus it.
_Avoid_: recoverable share (that is the complement), tonnage fraction

**Unit**:
What a variable's values are measured in — percent, ppm, g/t. A label on a
variable the model reads directly; also the divisor on a part of a
composition, whose parts must reach a common whole before they can be added
up. Not to be confused with **extent**, which is what a grade-tonnage curve
accumulates: a length, an area, a volume, or a mass.
_Avoid_: dimension, scale

## The three variances

The package distinguishes three questions that are all called "uncertainty"
elsewhere. Keeping them apart is the point.

**Latent variance**:
How sure the model is of the ground at a location.
_Avoid_: model error, kriging variance

**Dispersion**:
How much the ground varies *inside* a block. A well-known block can still be
heterogeneous, and that is what decides whether cutting it finer would tell
anyone anything.
_Avoid_: within-block variance, internal variability

**Noise variance**:
How far a fresh *measurement* of a location would fall from its ground
value. What has to be added back before comparing a prediction with an
assay. It does not shrink as the support grows: a long core is assayed no
more precisely than a short one. Averaged over the realizations, or, where
a prediction has none (`GP` and `NearestGP` at `n_sim=0`), over the latent
field's normal law by quadrature.
_Avoid_: nugget (the nugget is ground, not measurement)

**Nugget**:
Variation of the ground over distances shorter than any support the data
have, so that two locations, however close, share none of it. Part of the
ground, unlike the noise variance: it shrinks smoothly as the support
grows, and only a point carries all of it. Until 0.11.0 a likelihood held
the nugget and the measurement error as one `noise`, and a likelihood built
without a `nugget` still does: on samples of one support the two are one
sum, and nothing can tell them apart.
_Avoid_: noise, measurement error, micro-scale variance

## Containers and what they hold

**Container**:
A set of locations plus everything known or predicted at them — points, a
grid, a block model, a mesh. Addressed by **path**, never by attribute
chain: `container.get("assay/Zn/prediction")`.
_Avoid_: dataset, dataframe, object

**Variable**:
One modelled quantity on a container: continuous, vector, compositional,
categorical, binary. What a model trains on and predicts into.
_Avoid_: field, attribute, property

**Component**:
One part of a vector or compositional variable, addressed one level down —
`Elements/Zn`. A composition's components share a whole; a vector's do not.
_Avoid_: element, part (except of a composition), column

**Mass fraction**:
A part's exact share of a whole sample, by mass or by volume. A zero is a
part that is not there; a missing part is one that was not assayed, and
leaves the parts that were as they are. What sets it apart from a
composition, whose parts say something only relative to each other.
_Avoid_: share (a population's chance before anything is measured),
proportion (a share of a block below a cut-off)

**Censored**:
A value known only to lie on one side of a threshold. A zero part of a
mass fraction is censored in the model's own space: its latent value lies
anywhere below the point where the part vanishes, and the likelihood
scores the probability of that, not a density. A value below a detection
limit is censored the same way. On a support larger than a point, a zero
part is the *average* lying below detection, not the part vanishing
throughout. Not missing: a missing part says nothing
of its own, only through what the other parts leave of the whole. A
censored measurement carries its threshold as its number and the side in
its `censoring` code; that number is a limit, never a value, and nothing
that compares values with a model reads it as one.
_Avoid_: truncated (a distribution cut off, not an observation), imputed,
below detection (one side only)

**Detection limit**:
The threshold a laboratory reports instead of a value it could not
measure, below it (`<0.01`) or above it (`>10`). Held as the censored
entry's number.
_Avoid_: threshold (a cut-off is a decision, not a report), LOD

**Category**:
One class of a categorical variable, addressed like a component but
answering with probabilities and indicators rather than values.
_Avoid_: class, label (see below), domain

**Category map**:
The rule that turns latent values into a category: it divides latent space
into one region per category, and the category at a location is the region
its latent values fall in. Which categories a realization can put in contact
is decided by which regions share a boundary, so a category map built from a
contact graph cannot produce a forbidden contact.
_Avoid_: truncation map, truncation rule, rule diagram, lithotype rule

**Category branch**:
One step of a category map: a set of categories divided into groups by
latents of the branch's own, each group a category or a further branch.
Any category outside a group meets all of the group or none of it, which
is why the groups can be told apart by latents that never see each other.
_Avoid_: node, leaf, tree (the latent network's words), split (a block
model's), division

**Repeated category**:
A category the category map holds in more than one region, each a
*repetition*, so that it can meet different neighbours in different settings
(a layer beside one category and pods inside another). The category's
probability is the sum over its repetitions.
_Avoid_: unit (a unit of measure), copy, pod (one geological reason for a
repetition, not the repetition itself)

**Metadata**:
A per-location fact the models never see — the hole a sample came from, its
depth, its length, a filter naming ground worth predicting. It describes the
sample or the place, not the quantity being modelled.
_Avoid_: attribute, auxiliary variable

**Unpredicted**:
A location no prediction has reached, read off the missing values of the
column each variable class declares as its marker. Not the same as
*unmeasured*, which is a location with no assay, nor *missing*, which is
any hole in any column. `container.unpredicted()` is what a cancelled
prediction is finished with.
_Avoid_: unfilled, empty, pending

**Block**:
One cell of a block model, carrying its own origin and size. Values on it
are on block support, and a **sub-block** is one of its support points: a
position inside it used to work out what the block's value should be —
never a thing predicted in its own right.
_Avoid_: cell, voxel, panel

**Coherence**:
How far a block's realizations agree on the pattern inside it: the share
of the variation among its sub-blocks that every realization holds in
common, once each realization's shift of the whole block is set aside.
Near one where the model places a contact inside the block, sharply or
gradually; near nothing where it only does not know, each realization
running its own way. A block is cut where the prediction crosses a
cut-off inside it *and* its realizations are coherent there — never on the
crossing alone, which a few rough realizations produce wherever the data
do not reach.
_Avoid_: contrast, sharpness (how far the field changes across a block is
a different and rejected measure), crossing share (counting the
realizations that cross inside a block, whichever way, is another)

## The model

**Latent network**:
The composed graph of latent-variable nodes that produces the field a
likelihood observes. The modelling structure, as distinct from the
likelihood that connects it to data.
_Avoid_: architecture, layers

**Tree**:
A latent network read from its root — the inducing points — outward. A
model may hold several *independent trees*, each on its own root: one with
inducing points near the drillholes, say, and a gridded one for geophysics.
_Avoid_: graph, branch (a branch is part of a tree)

**Leaf**:
An output node of a tree — the node a likelihood reads. One leaf per
likelihood is the normal shape; a single leaf may serve several likelihoods
by being split by their sizes.
_Avoid_: head, output layer, terminal

**Stack** and **Concatenate** are two joins with one difference:
`Concatenate` propagates inducing points, so a node can sit on top of it,
and therefore demands that its parents share a root; `Stack` joins latent
variables from separate trees and propagates nothing, so nothing can sit on
top of it. Neither is a modelling choice — a join that exists only so a
model can be split again is bookkeeping, and belongs in the model's
constructor, not in its tree.

**Gaussian mixture** (`latent.GaussianMixture`):
A latent node whose output is its components blended by the softmax of its
weights, realization by realization — a field that follows one component
here and another there. A mixture of *fields*: not `likelihood.Mixture`,
which mixes noise laws around one field, and not an expert, which is a
tiling of inducing points and means nothing geologically.
_Avoid_: mixture of experts, regime model

**Inducing point**:
One of the locations the variational approximation is pinned at. They are
chosen, not trained, and their number is what governs cost.
_Avoid_: pseudo-input, knot, support point

**Expert**:
One subset of inducing points covering part of the domain, so that a large
model is many small ones. **Computational tiling, not a statistical
regime** — experts overlap deliberately, and no expert means anything
geologically.
_Avoid_: cluster, partition, local model

**Expert weight**:
How much an expert counts at a location where experts overlap. It is
either *variance weights*, read off each expert's own posterior there,
which move as training moves the experts, or *fixed weights*, read off how
well each expert's inducing points cover the location, a property of the
location alone. An expert of zero fixed weight at a location is not
computed there.
_Avoid_: gate, responsibility (a mixture's word), partition of unity

**Nearest-data conditioning** (`models.NearestGP`):
A Gaussian process conditioned, at each location, on the data nearest it
and on nothing else: no inducing points, no experts, no blend. The mean and
variance are simple kriging in a moving neighbourhood, a realization is one
prior draw corrected on the neighbourhood, and the kernel is trained on a
nearest-neighbour likelihood. One variable, a Gaussian likelihood; not a
network node (`site_models.SiteVGP` is the same model in `VGPNetwork`'s form,
with nodes of its own). `GP` is the same model with every datum in the
neighbourhood, and its predictions and realizations follow the same rules.
Design record `docs/subset-conditioning.md`.
_Avoid_: local model, local GP (a local model is a different thing for each
reader; here the model is one GP and only its conditioning is local),
moving-window kriging (the same rule, without the trained kernel)

**Site** (`site_models.SiteVGP`):
What stands for one datum's likelihood in the posterior of a latent variable:
the pair of a precision and a natural mean, one pair for each datum and each
latent variable it feeds. A site is state, saved with the model and tied to
the rows of its data, not a trained parameter, and it belongs to its datum;
nothing is chosen or placed. With a Gaussian likelihood the datum is its own
site (its value and noise variance) and the model keeps none; with the
probit, Laplace, Huber, epsilon-insensitive and Student-t likelihoods each
datum has a precision (at least 1e-8, except for the Student-t, which may be
negative) and a natural mean, found by damped sweeps of conditional-variational
inference over the datum's nearest sites (`train_sites`), and a prediction row
conditions on its nearest sites as Gaussian data of value natural mean over
precision and noise variance one over precision (a pseudo-observation, a word
for this one use). A categorical variable has a pair for each of its
categories' latents, one precision no smaller than 1e-8 for each, found by
sweeps that keep the precision from going negative (step V4b). A Gaussian
variable's *censored* data have a site each, found as the probit's are, from
the probability of their side of the limit; its exact data keep the Gaussian
site they are (precision one over the noise, natural mean the value over it),
computed at the parameters now and not fitted (step V4g). Step V2 of
`docs/subset-conditioning.md`.
_Avoid_: inducing point (chosen, shared, and held by the node), pseudo-datum,
master site and dense site (research terms the package does not use)

**Global site fit** (`train_sites(method="vecchia")`, step V4h):
The other way to find a one-layer `SiteVGP`'s sites: all of them at once, on
one objective, the bound of the model whose prior is the nearest-neighbour
(Vecchia) prior of the data, each datum conditioned on its `n_near` nearest
*earlier* data, a Gaussian of sparse precision. The posterior is the prior
with the sites added to its precision, so a site's precision may be negative
wherever the whole stays positive definite; the fit is a step on the bound
that is never accepted if it lowers it, and a prediction row is read off
this posterior and not off its neighbours' sites alone (the local sweeps').
The kernel is trained on the same bound (`train_full(method="vecchia")`).
In a second layer the bound is the dense one of `VGPNetwork` in Vecchia form:
the prior is built from the expected kernel over the parent's law, and each
likelihood term takes the second-moment variance of its input (the variance
beyond the Gaussian marginal, read from the datum's own neighbours' sites)
beside the marginal's. Several variables sharing a free parameter are fitted
as one objective (step V4i).
Design record `docs/subset-conditioning.md`, "The global site fit".
_Avoid_: sparse GP, local model (the prior is one Gaussian over all the data)

**Second layer** (`site_models.SiteVGP`, two variables):
A `SiteGP` whose input is `Concatenate(root, inner)`, the coordinates and the
output of another `SiteGP`, built as `VGPNetwork`'s two layers are. The inner
node is the *parent*, with a Gaussian likelihood of its own variable and so
sites that are its data; the node reading it is the *child*, with the
`Bernoulli`. Both use one neighbourhood found in the coordinates alone, and
the child's covariance in it is the expected kernel over the parent's joint law
there, from a parent solved afresh on the neighbourhood: the covariance
between two of the parent's values is part of the law, and a parent's
marginals alone do not give the same child. The parent is trained first and
held while the child is. Step V3 of `docs/subset-conditioning.md`.
_Avoid_: deep site model, stacked model, local deep GP (a local model is a
different thing for each reader)

**Independent variables** (`site_models.SiteVGP`, several variables):
Variables each with a `SiteGP` of its own on the one `SiteInput`, in the
order they are given, as `VGPNetwork` takes several leaves. Each has its
data rows (a row with no value of it has no site for it), its sites and its
neighbourhoods, and the model trains them together as the sum of their
objectives; the root's transform is shared, nothing else is. Two variables
where one leaf reads the other are a second layer instead; latents that
share nodes are not independent, and with Gaussian likelihoods are
*correlated variables* (below). Step V4a of `docs/subset-conditioning.md`.
A categorical variable is the other case of several latents: one variable, a
`CategoricalGaussianIndicator`, and a `SiteGP` of one latent a category, which
are independent a priori and mean-field in the posterior (step V4b).
_Avoid_: multi-output site model, multitask (the variables share no latent)

**Correlated variables** (`site_models.CoregionalGP`):
Several continuous variables, each with a Gaussian likelihood of one component
and its own warping and noise, that share latent fields: variable `p` is its
warping of `sum_l w[p, l] g_l`, the `g_l` independent `SiteGP` latents of
unit variance and `w` a learned weight matrix (`latent.sites.SiteMixing`, the
linear model of coregionalization). The model is conjugate, so there are no
sites: a row is cokriged on its neighbourhood, the nearest rows that carry a
value of any variable, with every value of every variable they carry, and the
row's own values are one term of the nearest-neighbour likelihood, given
jointly. A row may carry some variables and not others; a row with none is
left out. Step V4e of `docs/subset-conditioning.md`.
_Avoid_: multi-output site model, multitask (the variables here do share
latents, which `Independent variables` do not), cokriging model (the rule, not
the model), coregionalization node (it is a leaf of the tree, not a node
that coregionalizes anything else)

**Slope datum** (`NearestGP(directional_data=)`):
A directional datum read as the derivative of the field along its direction
(a dip's or a normal's), in the field's own units; the covariance of a
value with it, and of two of them, are the kernel's derivatives, as `GP`
writes them. In a neighbourhood it is one datum of the list, counted with
the values, and has no noise. Step V4f of `docs/subset-conditioning.md`.
_Avoid_: gradient datum (`GradientConstrainedInput`'s word for a field
constrained to follow a direction), orientation datum

**Neighbourhood**:
The data a location conditions on, chosen by count and optionally limited
by a search ellipsoid with a maximum per octant: the `n_near` data nearest
the location, measured in the coordinates the covariance's transform gives,
or, with a search ellipsoid, at most `n_near` of the nearest inside it, so
that it may hold fewer or none. A prediction row has one among all the data
(on a regular grid, the rows of a tile share one, of twice the data);
a datum has one among the data before it in the ordering, which is what
the training likelihood conditions on. Slope data and data with a support
(`NearestGP`) are data of the list like any other: the nearest `n_near` of
all the kinds, found at each datum's reference location.
_Avoid_: window, patch, subset (the research's word; the package says
neighbourhood)

**Search ellipsoid** (`neighbours.SearchEllipsoid`):
The optional volume that limits a neighbourhood, as a kriging plan states
it: radii in the data's own coordinates and angles stated as the
`Anisotropy` transforms state them, and a maximum number of data in each
octant of the ellipsoid's own axes (quadrants in two dimensions, halves in
one). Only data inside the ellipsoid centred on the location are
candidates; distances are the ellipsoid's, not the kernel's. A location with
no data inside takes the prior and is marked `unconditioned`. It is not the
kernel's range: the transform of the covariance says how far data are
correlated, the search ellipsoid says which data are used.
_Avoid_: search neighbourhood, search window, search radius (an ellipsoid
has three), the kernel's anisotropy

**Tile** (`NearestGP.predict` on a regular grid):
A box of grid cells, about half a range on a side in the coordinates the
covariance's transform gives, whose rows share one neighbourhood and one
factorization: the mean, variance and realizations of every row in it come
from the same Cholesky factor. A block model's block is not a tile: its
sub-points are the block's support, and they share their tile's
neighbourhood.
_Avoid_: patch, window, chunk (a storage word), cell (one location of the
grid)

**Ordering**:
The order in which the data are taken when the training likelihood
conditions each on its neighbourhood among those before it: farthest
first at the start, so that the first data are spread over the whole domain
and later ones are surrounded, then random. Fixed by the model's seed. The
order of a sequential simulation's path is the same idea; the ordering here
is of the *data*, and no realization follows it.
_Avoid_: path (a variable path addresses the container tree), permutation

**Expected kernel**:
The covariance a GP node takes when its input is another node's uncertain
output: the node's kernel averaged over that uncertainty, including how
the input's values at two locations vary together. Two locations whose
inputs move together stay correlated; two whose inputs are uncertain
independently lose correlation.
_Avoid_: inflated covariance, uncertain-input kernel

**Marginal propagation**:
The rule before the expected kernel: a node's uncertainty at each location
handed to its children as if no two locations were related. Kept for
models saved under it.
_Avoid_: moment matching (it matches moments, but so does the expected
kernel)

**Deep moments**:
The variance a GP node reports where its own inducing points are uncertain
— a deep layer, the reader of a walk. Four forms. The **quadrature**
averages over the input at nodes and clamps each node's variance at zero;
the clamp changes the answer, so it is not exact. The **hinge** is the same
clamped average without nodes. The **blur** is the unclamped residual of the
expected kernel plus the spread of the mean to first order. The **bound** is
that residual with the spread taken exactly and a divergence term that
overstates the true one, which keeps the training objective a lower bound on
the evidence for a Gaussian likelihood, two layers and one expert; anywhere
else it is a closure, as the others are. *The bound* alone still names the
training objective, which every form maximizes.
_Avoid_: exact (for the quadrature), Taylor (for the blur)

**Taper**:
A factor on a kernel's covariance, built from what another node believes at
the two locations and equal to one at a location against itself. It says
which locations may share information: positive where the node agrees about
them, near zero where it knows nothing, negative where it is confident they
differ. It changes correlation, never variance. Not a fault's taper, which
fades a displacement away from the surface, and not covariance tapering,
which sparsifies a matrix to save time.
_Avoid_: weight, gate, mask

**Offset**:
How far a basis ignores its taper. Large, and the taper is one everywhere so
the basis stays stationary; small, and the taper decides alone, with
independence where its node knows nothing.
_Avoid_: kappa, intercept, relevance

**Variational state**:
The parameters that encode the *data* in a trained model, as opposed to the
hyperparameters that encode the structure. What cross-validation
re-initializes so that a fold begins ignorant of what it must predict.
_Avoid_: weights, posterior

**Warping**:
The transformation between the latent Gaussian field and a variable's own
scale. A **chain** of them is applied in order, and whether one *mixes* —
whether one component of its input can reach another of its output —
decides how the likelihood integrates the noise.
_Avoid_: link function, transform (a transform acts on coordinates here)

**Linear tails**:
A warping's map continued along its tangent beyond the values it was
initialized on, so that a latent draw past the data comes back a linear
distance past it rather than a power or an exponential of it. The data
see the same map; only what lies beyond them changes.
_Avoid_: clipping, capping (nothing is cut off)

**Transform**:
A map applied to *coordinates* before a kernel sees them — anisotropy, a
projection, a fault's displacement. The spatial counterpart of a warping,
and never a synonym for it.
_Avoid_: warp, mapping

**Likelihood**:
What connects a latent field to measured values, holding the measurement
error and the back-transformation. It holds no data of its own.
_Avoid_: loss, observation model

**Population**:
One of the groups a mixture of likelihoods divides a variable's
measurements into — ore and waste, or the picks of two horizons — each with
its own latent field, noise and warping. A measurement comes from exactly
one population; which one is what its responsibilities estimate.
_Avoid_: component (a part of a vector variable), category (a class the
data name), cluster, regime

**Share**:
How likely a population is at a location before anything there is
measured. Fixed over the whole model, or a field of its own that changes
from place to place.
_Avoid_: weight, proportion (a share of a block below a cut-off), prior

**Responsibility**:
How likely a population is to have produced one measurement, once that
measurement is known — the share updated by the value read.
_Avoid_: posterior share, membership, assignment

**Completion**:
A value drawn, given the model, for an entry the data leave unseen -- a
censored entry within its side of the limit, a missing one anywhere --
so that a likelihood that cannot score the gap reads a whole row. Redrawn
every cycle of stochastic EM and never kept: what training saw, not data.
_Avoid_: imputation (a fixed fill-in), fill, guess

**Completed row**:
A row with its unseen entries replaced by completions for one cycle of
training.
_Avoid_: imputed row, full row (a row that held everything to begin with)

**Completion coordinates**:
The coordinates of a row in which stochastic EM draws its unseen entries:
the row as it stands just past the last step of the warping that sends
several values to one -- a composition's vanishing point, below which every
latent value reads as the same zero. Every step beyond them is one-to-one,
so a completion has a density there, and a limit is a bound on them.
_Avoid_: latent (the Gaussian process's side of the likelihood), warped
values (the end of the chain)

**Dropped direction**:
A direction of a row that a link narrowing the warping leaves out. One the
closure of a composition has already removed carries nothing; any other is
given the spread the link left in it, so a completion along it is still
drawn from a proper law.
_Avoid_: discarded direction, null space, dropped component (a component
is a part)

**Exact route**:
Training that scores a censored entry or a partial row as it is, by the
probability of the limit's side or by integrating the entries the row does
not hold, with nothing drawn. Open to a likelihood that can integrate a
row's unseen entries -- along columns its warping keeps apart, or along
the closure of a composition.
_Avoid_: Tobit (one term of it), analytic training

**Stochastic EM**:
Training that alternates completing the unseen entries from the model as
it stands with ordinary training on the completed rows; one round of the
two is a **cycle**. What `train_sem` does, for the likelihoods the exact
route cannot serve.
_Avoid_: EM (which takes an expectation, not a draw), imputation training,
MCEM (many draws a cycle, averaged)

## Long calls

**Task**:
What a long call reports itself as -- `train`, `predict`, `refine`,
`cross_validate`, `mesh_set`. A task's **unit** is what its count is in: an
iteration, a batch, a pass, a fold, a body, a realization. One call can
report several tasks, since they nest, and an event's **within** names the
enclosing ones.
_Avoid_: job, stage, phase (a *phase* is the training-stopping rule's, see
`_training_phase`)

**Cancel**:
A progress callback raising, which stops the call and travels out
untouched. Never a flag geoML sets or a value it returns: a caller must be
able to tell a cancelled run from a finished one.
_Avoid_: abort, interrupt, stop

**Resume**:
Finishing a long call that was cancelled or killed from what it left,
giving what one call that ran through gives: a prediction through
`unpredicted()`, a mesh set through `MeshSet.resume`, in the store it was
writing. Never a retry: what finished is kept as it is.
_Avoid_: restart, continue (a restart throws away what finished)

## Validation

**Fold**:
One group of locations held out together, chosen so that predicting it
resembles the real prediction task rather than being flattered by
neighbours.
_Avoid_: split, partition

**Out-of-fold**:
Predicted by a model that never saw the location. The only honest basis for
a score.
_Avoid_: test, held-out prediction

**PIT**:
Where a measurement falls in the model's predictive distribution of a
measurement, as a share from 0 to 1. Uniform over data the model did not
see if the model is calibrated; in-sample it crowds the middle. Kept as the
`pit_*` metadata `predict` and `cross_validate` write. A censored
measurement has none; its counterpart is the share of the predictive
distribution on the limit's side, kept as `plimit_*`.
_Avoid_: rank, percentile, quantile (a quantile is a value, this is a share)

**Contact**:
Where a logged class changes between touching intervals of a hole,
carrying the class above and the class below. A class meeting an unlogged
stretch or a gap makes none: the log says nothing about where it ended.
Read as mass fractions, a contact is a short support holding half of each
of its two classes and nothing else, its length taken from the two
intervals; a point is the shortest it can be, and nothing else sets the
two apart. A stretch where three or more classes mix is a gradational
zone, not a contact.
_Avoid_: boundary point, transition

**Contact graph**:
Which categories may touch: one edge per pair allowed to meet, undirected,
saying nothing of which lies above or how often. Read off the contacts the
data show and reviewed by the geologist before a model is told it.
_Avoid_: adjacency matrix, transition matrix (directed, with frequencies),
lithotype rule

**Declustering**:
Weighting locations so that a statistic describes the *field* rather than
the sampling, which is denser where the answer was already interesting.
_Avoid_: debiasing, weighting

## Describing the package

**Catalogue**:
The machine-readable description of everything a model or a script may use:
each class and function with its arguments, bounds, sizes and stability,
written by the installed geoML for itself. What a class *is* and what it
accepts; never why or when to use it.
_Avoid_: schema, registry, manifest

**Package skill** (`geoml`):
The agent-facing guide to using geoML, shipped with the repository: the
object model, the workflow and the recommendations, with the exact API left
to the catalogue. The one source of package knowledge for an agent.
_Avoid_: the geoML skill (two skills answer to that)

**Research skill** (`geoml-research`):
The agent-facing guide to the research line behind geoML: notation, the
papers, LaTeX and writing conventions. Kept outside the repository; for the
package it points to the package skill.
_Avoid_: the geoML skill
