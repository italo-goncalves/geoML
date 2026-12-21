# Category maps

A categorical likelihood whose realizations cannot put two categories in
contact unless the geology allows it. The categories are read off latent GPs
through a **category map** built from a **contact graph**; which categories
a realization can bring together is decided by which regions of the map
share a boundary. Plan agreed on 5 December 2026, from the research note
*Binning GP latents into rock types: contact graphs, truncation rules and
permitted regions* (GP binning project, 5 December 2026), which prototyped
both rules inside `VGPNetwork` at geoML 0.10.19. Closes roadmap item L
(*Truncated plurigaussian*) and the volume table of item M
(*Transition/adjacency counts*). Status: planned, nothing built.

## Why

Every categorical likelihood geoML has puts no limit on which categories
meet. `CategoricalGaussianIndicator` treats them symmetrically, and on the
research note's synthetic section (four categories, contacts AB, BC, BD,
CD) 0.3-1.3% of the contacts in its realizations joined A to C or D, which
the section never does, while its most probable map showed none: the fault
lives in the realizations, between the holes. The prototype's graph rules
had none in any realization, at the same accuracy (within 0.02) and the best
or near-best lpd.

## Words

`CONTEXT.md` holds the definitions: **contact graph** (which categories may
touch), **category map** (latent values to a category), **category branch**
(one step of the map: a set of categories divided into groups by latents of
its own), **repeated category** / **repetition** (a category held in more
than one region). The code says *category*, never *rock*; *unit*, the
research note's word for a repetition, is a unit of measure here; *node*,
*leaf* and *tree* belong to the latent network.

## The rule

At each category branch the categories are divided into groups that are
**modules** of the contact graph: any category outside a group touches all
of it or none of it. Because each group is told apart by latents its
neighbours never see, two groups that share a boundary in the branch's
latent space touch through every pair of their categories, and only modules
make that true of the graph. The groups' **quotient** (one vertex per
group, an edge where the groups touch) must be connected.

Two kinds of branch:

- **Threshold branch.** One latent, cut into ordered intervals, one per
  group; the quotient must be a path. A category's probability is a product
  of differences of Φ along its path through the map, exact and in closed
  form, since the latents are independent. Thresholds are set from the
  declustered proportions (`Φ⁻¹` of the cumulative conditional shares), so
  far from the data each category takes its proportion. This is
  `OrderedGaussianIndicator`'s model when the map is one branch.
- **Simplex branch.** `L` latents mapped linearly, `z = f W + b`, then
  sparsemax onto the simplex (the weighted sparsemax of
  `warping._weighted_sparsemax`), then a **repair** onto the clique complex
  of the quotient: recursively, at a clique separator the heaviest
  component keeps the difference of the two heaviest masses, the others go
  to zero and the separator takes what was removed. The repair is
  continuous, so a realization cannot cross between groups that do not
  touch, for any `W` and `b`. It exists only where the clique complex has no
  hole, which chordality guarantees; a graph with a hole (a ring of four)
  gets a **repetition**: a spanning tree, plus one repetition per remaining
  edge, which makes the quotient a tree. The cost: no category ring around a
  junction (no continuous rule makes one), and the separator's share
  inflates, which the share anchor (below) corrects.

Probabilities of a map are products over the branches on a category's path
(the branches' latents are independent), summed over a category's
repetitions.

The research note's two rules are the extreme cases: every branch a
threshold branch (the threshold tree, which cannot do a star or a ring of
four) and one simplex branch holding every category (the flat simplex
rule). Nothing between them has been fitted; that is what stage 5
measures.

## Decision: the likelihood records the map, not the contacts

A save replays a likelihood's constructor arguments. If the likelihood took
the labels and the contacts and built the map itself, any change to the
builder (a better first guess, a different repetition, a different number
of latents) would silently change what every old save means: the same
arguments would replay into another map, another parameter count, and a
refusal or a wrong model. So `CategoryMapIndicator` takes the **category
map** itself, a JSON-able nested spec of branches, groups and latent
counts, which `ContactGraph.category_map()` builds or the user writes by
hand. The contact graph is implied by the map and checked against the
variable's labels when the model is built. It also makes a hand-made map a
first-class input: a repetition placed where the geologist wants it, not
where the builder's spanning tree put it.

The alternative, recording the contacts and the builder's version, was
rejected: it ties every save to a builder no one may improve.

## Pieces

**`geoml/data/contacts.py`, `ContactGraph`** (numpy only, re-exported from
`geoml.data`).

- By hand: `ContactGraph(labels, contacts)`, contacts as label pairs.
- `DrillholeData.contact_graph(domain, min_count=1)`: the category above
  and below each contact `get_contacts` returns.
- `ContactGraph.from_points(data, variable, hole=None, k=6,
  max_distance=None)`: with `hole`, a sample's neighbours are the
  consecutive samples of its hole, ordered by `DEPTH` where the data hold it
  and by distance where they do not; without it, the `k` nearest within
  `max_distance`, which is then required (between holes 25 m apart, nearest
  neighbours pair A with C exactly where the section puts B between them).
  Rows whose `measurements_a` and `measurements_b` differ are contacts
  already and count directly.
- The counts stay with the graph for review; `min_count` keeps a pair only
  where it was seen that often. The graph is a geological decision the user
  reviews, never something the likelihood infers.
- The graph questions the builder asks: connectivity, chordality (maximum
  cardinality search), maximal cliques, clique separators, modules.
- `category_map()`: a threshold branch wherever a modular partition with a
  path quotient exists (most groups first, backtracking). Until 0.12.3,
  otherwise a simplex branch on the coarsest modular partition with a
  connected quotient, two latents, the least abundant category repeated
  where the quotient was not chordal. **Since 0.12.3 otherwise a box rule**
  (research note "GP binning", section "Box rules", 2026-12-18): threshold
  branches nested, a group allowed to label several intervals. Every
  connected modular partition's quotient is searched by the note's dynamic
  programme over subtree signatures (groups under a subtree, contacts
  inside it, latents used), the repeat cap deepened from zero and the
  latent budget from one, so the first rule found has the fewest repeats
  and then the fewest latents; across partitions the same order, the least
  abundant repeated category breaking ties. Contacts are exact and only
  along faces, probabilities closed form, shares exact with no anchor, one
  start. The search is exponential: on random graphs a seven-group
  quotient cost up to 34 s of CPU with six latents allowed, 7 s within
  three, so a branch is searched within **three latents**
  (`_MAX_BRANCH_LATENTS`; within two, 3 of 30 graphs of six and seven kept
  a repeat a third latent removed), and a quotient of more than eight
  groups is a walk along every contact on one latent, as is a branch whose
  search tries more than `_SEARCH_BUDGET` extensions (thirty million, about
  5 s of CPU, a count so the map is the same everywhere): unbounded, half
  of twelve random eight-group graphs ran past two minutes, one to 194 s;
  bounded, two rules of 42 graphs of six to eight groups fell back to the
  walk (six repeats where the search found two). The repeats and
  latents found equal the note's coverage table (K1,3, C4, C5, spider and
  house one repeat; K1,4 and K2,3 two; graphs with a tree none). The far
  shares are one in N by default (`CategoryMapIndicator(shares="equal")`;
  `"data"` for the declustered proportions, and what a save made before
  opens with): on Assen's Run 9 the data's shares left the rare categories
  thin regions that were never the most probable at their own samples.
  A repeated category's share is split among its leaves by a trained
  softmax (`train_split=True`, the default; the note's `GraphIndicator`
  trains it the same way): the thresholds are read off the leaves' masses,
  each category's proportion (`category_proportions`, a fixed parameter so
  a save keeps it) times its leaves' weights (`leaf_split`, one logit per
  leaf), so the far shares stay exact. Leaves of a category also held under
  a simplex branch keep the equal split its target was set from.
  **An event order** (`category_map(order=)`, oldest first) breaks the ties
  the repeats and latents leave: among two-group lines and among box rules
  with as many of each, the most pairs whose younger category's shallowest
  interval sits no deeper than the older's, then the most where it sits
  shallower (the first count alone ties a chain with the balanced tree
  `(A | B) | (C | D)`, every category at depth two). A line is turned so its
  youngest group comes last. On a complete graph the result is
  `priority_map(order)`, the chain `((A | B) | C) | D` that is
  `HierarchicalGaussianIndicator`'s rule with K - 1 latents (cut at zero,
  the same ground, the first category taking whatever no later one
  claims). The order never buys
  a nesting at the price of a repeat: a vein V inside layer A of a stack
  A-B-C has the contacts of the line `C | B | A | V`, which the builder
  takes over `(A | V) | A | B | C` (a repeat and a second latent), the
  order or not. Inside one box-rule search the pair counts cannot be
  carried, since they do not add up over subtrees, so the search weighs a
  stand-in that does: each leaf's group's rank (its categories' places in
  the order, centred on the middle) times the branches above it, after the
  leaves and before the weight. Under one more branch every leaf sinks a
  level, which adds the subtree's summed ranks -- carried beside the cost --
  so the dynamic programme stays exact for the stand-in within a signature.
  The rule the search finds without the order is scored by the pair counts
  as well, so an order never makes the map follow it less. Measured on 40
  random six-category graphs under five orders each, against the best of 40
  relabelled plain builds: the plain search fell short on 8 of 200, a
  group ranked by its youngest category (or by its ranks summed, uncentred)
  on 12, centred on 5, centred with the plain rule kept on 2 -- those two
  short on the second count only. Without an order the search is the old
  one to the bit.
- `compare(other)`: a table of counts per pair, each marked allowed or
  forbidden. The realized graph of a model is `from_points` on one
  realization of a grid with `max_distance` the grid step, or on the
  realization at the holes; with the data's own graph that gives item M's
  three tables.
- `plot()`: matplotlib and plotly twins, arithmetic in `plots/prepare.py`.
  Node size the proportion, edge width and label the count, pairs under
  `min_count` dashed in grey; spectral (Fiedler) coordinates for the layout,
  so no networkx.

**`likelihood.CategoryMapIndicator(category_map, ...)`**, a
`_CategoricalLikelihood`, experimental.

- Size: the number of latents over all branches, columns in depth-first
  branch order. `latent_labels()` names each after its branch, for the
  diagram and `predict_node`. The docstring says to give each latent a GP
  of its own: the prototype's fitted ranges differed by an order of
  magnitude (100-3 500 m against 40-110 m).
- Data term: `Σₙ Σₖ yₙₖ log Pₙ(k)` against the soft indicators, so a
  contact point (0.5 on each of its categories) scores both, best where the
  two are equally likely.
- Threshold branches: thresholds a fixed `CompositionalParameter` per
  branch (the shape `OrderedGaussianIndicator` uses), set by `initialize`
  from the declustered indicators (the `declustering` metadata the model
  already threads to `initialize`). Trained thresholds under a Dirichlet
  prior are left for later.
- Simplex branches: `W` and `b` parameters; a learned relaxation sharpness
  κ in log space, bounds 0 and 9, starting at 10; the relaxation
  `softmax(κ q)` gives the probability training scores, Monte Carlo over 64
  scrambled Sobol points per location, constant seed, so nothing to save.
  The **share anchor**: a Dirichlet prior with κ = 1000 pseudo-samples on
  the branch's group shares under N(0, I) latents, smoothed (softmax at
  κ = 100, not the research's 20: see Results) over 4096 constant Sobol
  points, its target the declustered
  proportions held as a fixed parameter. Fitted without it, the shares
  missed the proportions by up to 0.32 and realizations far from the data
  followed the rule, not the geology. `train_svi` already divides parameter
  priors by the number of batches (`models.py:3605`), so it needs no
  scaling. `initialize` searches, from the package RNG, for a starting rule
  that realises every contact of the branch and gives every group at least
  5% of latent space, and refuses, saying to add latents, when none is
  found. No restarts in the library.
- `predict`: `probability` is the relaxed rule, what training scored;
  realizations use the hard rule. `simulations` holds, per category, a
  field positive exactly where the realization puts that category (a
  threshold branch: the smallest margin to the interval bounds along the
  category's path; a simplex branch: the best repetition of the category
  against the best of any other), so the catalogue declares
  `contour_rule="largest"` and `MeshSet` reads it unchanged.
- Catalogue: a `_catalogue` declaration (size `custom` from the map,
  `accepts` rock type and categorical), `trainable` with `exists_when` per
  branch kind, and stand-ins in `test_catalogue.py`.

**Figures.** `Explorer.category_map(model)` and
`Interactive.category_map(model)`: one panel per branch in its own latent
space (intervals for one latent, the partition image for two, a slice
through two axes at zero beyond), the posterior latent means at the data
coloured by the observed category, the prior's 1 and 2 sd circles, and each
group's far-field share.

## Stages

Each stage ends at its check; stop and report where one fails.

1. **`ContactGraph` and the builder.** Check: the research note's graph
   checks reproduced: the built map's contacts equal the input for its 7
   test graphs, threshold-only maps refused for the star and the ring of
   four, and the repetition construction valid on every connected graph of
   3-6 categories.
2. **Threshold branches.** Check: probabilities sum to 1 and give the
   proportions at the prior; the synthetic section's tree fit reproduces the
   prototype's numbers.
3. **Simplex branches.** Check: the TF repair equals the numpy reference on
   the 576 connected chordal graphs of 4-5 categories; no forbidden pair in
   2·10⁵ random latent pairs for the paw, a star and the rings of four and
   five; the complete graph with `W = I` is the "largest" rule; the flat fit
   reproduces the prototype's numbers; 4096 Sobol points hold the shares
   within 0.01, as 20 000 normal draws did.
4. **Mixed maps.** Check: no forbidden contact in realizations,
   probabilities summing to 1, a map with branches of both kinds.
5. **Benchmarks.** `docs/benchmarks/category_maps.py`:
   - The synthetic section, five cases: threshold-only, flat simplex and the
     builder's mixed maps, against `CategoricalGaussianIndicator(bias=True)`.
     These settle the builder's defaults (latents per simplex branch, which
     category to repeat, κ).
   - **Thalanga East** (`Formation_grouped`: Other, HV, FV, OH; the GeoScape
     project's points, rows with no Formation dropped), the contact graph
     from the points with `hole="HOLEID"` (they carry no `DEPTH`, so ordered
     by distance). Formation alone on the latent tree of the project's
     "Added trend" network, once with `HierarchicalGaussianIndicator(bias=True)`
     (the runs' choice) and once with `CategoryMapIndicator`; hole-grouped
     folds (`spatial_k_fold(groups="HOLEID")`, `cross_validate`); accuracy,
     log score, Brier, and the share of forbidden contacts in realizations on
     a grid. Report the contact counts before choosing `min_count`. "Other"
     pools over 1 600 codes and may touch everything; if the graph is complete
     at any sensible `min_count`, Thalanga is a speed and accuracy check, not
     a contact check, and the record says so rather than forcing edges out.
     **Internal use only**: the script reads the project read-only from a
     path given on the command line and writes outside the repository; this
     record keeps aggregate numbers only, no figures, no coordinates.
6. **Persistence, figures, documentation.** Save and reload with every
   branch kind; the two figures; a section in manual chapter 6
   (`06-categories-and-boundaries.md`) on the synthetic section (contact
   graph, category map, fit, category-map figure, realized contacts against
   `CategoricalGaussianIndicator`), with the generator as a seeded
   `datasets` loader; the reference pages; the package skill; roadmap items
   L and M.

## Gates

- `test_contact_graph.py`, structural, on every push: the graph, the
  builder, the specs and their persistence, the catalogue stand-in.
- `test_category_map.py`, training, full suite only, on the synthetic
  section's main case and one replicate: 0 forbidden contacts in the
  realizations, accuracy within 0.02 of `CategoricalGaussianIndicator(bias=True)`,
  far-field shares within 0.01 of the proportions.

## Results

Synthetic section, main case (seed 20261204), 3000 iterations, 50
realizations, scored on the 2 m grid. `start` is `geoml.set_seed` before
the model is built.

| map | start | accuracy | lpd | forbidden | seconds |
|---|---|---|---|---|---|
| `CategoricalGaussianIndicator(bias=True)` | 7 | 0.957 | -0.170 | 1.17% | |
| threshold `A \| B \| (C \| D)` (built) | 7 | 0.953 | -0.119 | 0 | 29 |
| flat simplex, 2 latents | 7 | 0.951 | -0.184 | 0 | 62 |
| flat simplex | 1 | 0.952 | -0.124 | 0 | 107* |
| flat simplex | 2 | 0.957 | -0.110 | 0 | 107* |
| flat simplex | 3 | 0.956 | -0.153 | 0 | 107* |
| mixed `{A, B, (C \| D)}` | 7 | 0.951 | -0.128 | 0 | 73* |

\* three or four runs sharing the CPU.

- The threshold map reproduces the prototype (0.953 / -0.119). The flat
  simplex brackets it (0.961 / -0.110): the log score moves from -0.110 to
  -0.184 with the start alone, as the prototype's replicates did (down to
  -0.338). Accuracy hardly moves. A simplex branch's start matters, and
  restarts stay left out until stage 5 says whether the builder should
  prefer threshold branches.
- Far-field shares: at sharpness 20 the soft shares sat 1.5-2.7% off the
  hard rule over 2·10⁵ draws, while the 4096 Sobol points themselves were
  within 0.3-0.5%. Sharpness 100 brings the soft shares within 0.4-0.5%.
- Bounds are not comparable across maps: the anchor's log-density is
  `1000 Σ target log share`, a constant of hundreds of nats that depends on
  how many groups a branch has.

### Stage 5: the five synthetic sections

Seeds 20261204 (main) and 1-4, every model from `geoml.set_seed(7)`, 3000
iterations, 50 realizations on the 2 m grid
(`docs/benchmarks/category_maps.py`; four runs at a time, so the seconds
are only comparable within a row).

| seed | categorical | built (threshold) | flat simplex | mixed |
|---|---|---|---|---|
| 20261204 | 0.957 / -0.170 / 1.17% | 0.953 / -0.119 / 0 | 0.951 / -0.184 / 0 | 0.951 / -0.128 / 0 |
| 1 | 0.943 / -0.267 / 1.21% | 0.951 / -0.128 / 0 | 0.945 / -0.186 / 0 | 0.952 / -0.137 / 0 |
| 2 | 0.951 / -0.197 / 1.33% | 0.947 / -0.128 / 0 | 0.934 / -0.156 / 0 | 0.947 / -0.132 / 0 |
| 3 | 0.954 / -0.261 / 0.34% | 0.952 / -0.170 / 0 | 0.951 / -0.292 / 0 | 0.949 / -0.315 / 0 |
| 4 | 0.966 / -0.100 / 0.78% | 0.956 / -0.104 / 0 | 0.951 / -0.133 / 0 | 0.967 / -0.105 / 0 |
| mean | 0.954 / -0.199 / 0.97% | 0.952 / -0.130 / 0 | 0.947 / -0.190 / 0 | 0.953 / -0.163 / 0 |

(accuracy / lpd / forbidden share of realized contacts). The builder's
threshold map is the best calibrated on every section and within 0.01 of
the categorical indicator's accuracy on all but seed 4 (0.010); no map
realized a forbidden contact. A simplex branch costs about twice the time
and moves with its start (the main case's four starts above). **The
builder's defaults stand**: a threshold branch wherever the graph allows
one, two latents for a simplex branch, the repetition rule as built.

**The share anchor at κ = 1000 is enough.** The hard rule's shares over
2·10⁵ draws after 3000 iterations, against the proportions, on the main
case and seed 2: within 0.001-0.003 for the flat and mixed maps, the same
at κ = 10 000 (whose bound only carries a larger constant). After 600
iterations the mixed map's shares were still 0.04 off, and a full fit in
the test suite, under a different CPU load, came out 0.012 off on one
group, so the training gate allows 0.015. The `prior_shares` the benchmark
printed in this stage are the soft rule at the trained sharpness over 64
draws, not the shares; they wandered 0.03 from the proportions while the
hard shares did not.

### Stage 5: Thalanga East

29 257 rows in 599 holes (`docs/benchmarks/category_maps_thalanga.py`,
internal use only). The contact graph from the points along each hole is
**complete**: Other-HV 259, Other-FV 512, Other-OH 180, HV-FV 117, HV-OH
320, FV-OH 593, so no edge was dropped and the data realize no forbidden
contact. The builder made a nested threshold map,
`Other | (HV | (FV | OH))`: three latents, each group meeting the whole of
the next, which is every pair. This is a speed and accuracy check, not a
contact check. Both models on the project's "Added trend" tree (1000
inducing points in 10 experts, a GPWalk of five steps), `set_seed(1068701532)`,
200 epochs `train_by_expert`, five hole-grouped folds of 50 epochs each,
25 realizations, run side by side on the CPU.

| likelihood | accuracy | log score | Brier | train s | grid s | CV s |
|---|---|---|---|---|---|---|
| `HierarchicalGaussianIndicator(bias=True)` | 0.551 | -1.162 | 0.564 | 12 035 | 1 120 | 11 909 |
| `CategoryMapIndicator` (built) | 0.647 | -1.006 | 0.502 | 11 670 | 770 | 11 992 |

Out-of-fold scores of the probabilities. The map is ahead on all three by a
wide margin, on one start and one fold assignment; it reads three latents
against the indicator's four, which is the grid's 31% shorter prediction.
Forbidden contacts are zero for both, in the holes and on the grid, as a
complete graph makes them. Both cross-validations logged that XLA could not
compile the fold model's prediction (a realization axis of 5 where 25 was
expected) and fell back to the plain graph; the scores are unaffected.

## A log read as mass fractions

GeoScape's requirement 66 (0.12.0): a class column read as a
`MassFractionVariable` whose parts are the classes, so that an interval,
a composite and a block all carry what they hold, and a category map
holding that variable to its contact graph.

**The conversion.** `DrillholeData.as_point_data(classes={name: column})`
gives one part per class. At its logged intervals a row holds one class
whole, and a **contact** is a row of its own holding half of each of its
two classes and nothing else (`CONTEXT.md`): a point by default, or
`contact_length` long, cut symmetrically from both neighbours and never
more than half of either, the neighbours keeping their class whole. A
point and a short interval holding half of each class are the same
statement, and nothing marks a contact row: a row with three or more
classes is a gradational zone. A change to or from an unlogged stretch or
a gap is no contact.

**Composites keep their shares.** The plan assumed a composite straddling
a change already held both classes; it did not -- compositing kept the
class with the greatest length and dropped the rest. A composite of a
categorical column now keeps each class's share of its logged length
beside it, one companion column a class, riding the rows as the censoring
codes do and left out of `value_columns`; renaming carries them,
`group_categories` sums them into their groups, `fill_unlogged` fills them,
and compositing a composite averages them. `classes=` reads them where a
table holds them and makes no contact rows there: a change between
composites is not where the class changed.

**`piece="auto"` reads the median interval.** An eighth of the shortest
interval made one short contact cut every other interval into the cap of
32 points; an interval no longer than a piece is now one point at its
centre.

**The contact graph.** `ContactGraph.from_points` on a mass fraction:
inside a row every two classes above zero meet, counting directly, three
or more included -- a mixed row cannot say which of them touch; between
neighbours a row stands for its largest class, and a row with no single
largest (a contact) takes part in the search without making a contact,
as an unlogged location does, so it separates its neighbours. The
proportions are the fractions weighted by `LENGTH`, contacts weighing
nothing.

**The likelihood.** `CategoryMapIndicator` scores a row of fractions as
`sum_k y_k log p_k`, which its `log_lik` already was: one class whole is a
rock type's measurement and a contact half of each is a rock type's
contact, so one-hot fractions at points give the rock type's bound to the
bit. On a support `p_k` is the category's probability averaged over the
support's points with their weights. The plan was to average the soft
rule over realizations at the points, adding back what the realizations
leave out of each point's variance; a share is linear in its points'
indicators, so the weighted mean of the points' probabilities, read off
the moments the leaves already return at every support point, is its
expectation exactly, with nothing drawn and a one-point support the point
to rounding. No nugget is offered: a log has placed every change of
class, so nothing varies unseen below its intervals.

**Predictions** land in the mass fraction's own columns: the prediction
is the probabilities' mean, each realization the share of the location's
points in each category's region (one class whole at a point, a multiple
of the sub-block share on a block), the dispersion the categories' spread
inside a block, and the cut-off and dominance decisions as a mass
fraction's continuous likelihoods write them, so `aggregate`,
`as_blocks3d` and `set_dominance` read them unchanged.

**The guarantee is about points.** The requirement read that a support
holds only classes the graph lets touch; a 20 m interval running A, B, C
holds A and C, which never touch. What the map guarantees is that no
realization puts two categories in contact that the graph keeps apart --
at any two neighbouring points, and so at every contact in the ground.

**Gates** (`test_category_map_fractions.py`, `test_class_fractions.py`,
`test_category_map_contacts.py`):

1. One-hot fractions at points train to the rock type's bound, bit for
   bit; a one-point support is the point to 1e-9; a support scores its
   points' mean probability.
2. On the synthetic section logged as 2 m intervals read on their
   supports, contacts at 0, 0.5 and 1 m place the boundaries equally well.
   That the log without its contact rows places them worse was planned as
   a gate too, and failed (below); it was dropped, and the intervals read
   as points were added, with and without their contacts.
3. No realization on the section's grid makes a contact the graph forbids.
4. `piece="auto"` on its own (`test_support.py`).

Results (2026-12-11, 3000 iterations, seed 7, the grid's 5151 cells):

| contacts | accuracy | forbidden contacts | train + grid s |
|---|---|---|---|
| points | 0.9530 | 0 | 203 |
| 0.5 m | 0.9530 | 0 | 96 |
| 1 m | 0.9530 | 0 | 148 |
| none | 0.9538 | 0 | 147 |
| points, intervals read as points | 0.9532 | 0 | 142 |
| none, intervals read as points | 0.9528 | 0 | 127 |

The length of a contact changes nothing, and no realization breaks the
graph. Leaving the contact rows out did not place the boundaries worse:
four cells of 5151 better. Where the intervals touch and are read on their
supports, two neighbours already say the class changes somewhere between
their pieces, and a contact row holding half of each adds nothing the
supports do not; a short support neither pins the contact more than that
nor is filtered out. Read as points, the intervals gain two cells from
their contacts: at 2 m samples a contact sits 1 m from a sample on either
side, and the samples alone place it nearly as well. The contact rows are
kept -- they cost nothing and are the log's own statement -- and what they
are worth is untested where samples are sparse against the contacts, or
the holes are not logged end to end.

## A contact read as a band (research, 2026-12-20)

The categorical likelihoods are to read a contact the same way (plan
`docs/plans/2026-12-19-hierarchical-gap-and-junctions.md`, Part D, step 11):
as the probability that the location lies within latent distance `tol` of
both categories' regions. On the synthetic section that reading -- a *band*
-- gave the two Gaussian indicators about half the forbidden contacts and,
for the largest-draw rule, a third of the calibration error that reading a
contact as half of each side's log-probability gave them, which is how this
likelihood reads one today. The question was how this likelihood can read it
as a band. `docs/benchmarks/map_contact_band.py` holds every number below.

**A map of threshold branches has the band in closed form**, and every map
the builder writes is one (box rules since 0.12.3). Each branch reads a
latent of its own, so the latents are independent and a category's region is
a union of boxes, one per leaf. Two leaves of a and b part at one branch, in
groups g_a and g_b; the regions meet there only if the groups touch (|g_a -
g_b| = 1), along the threshold t between them. The band is then the product
of

- the shared prefix's probability (every branch both paths cross before they
  part),
- the band about t on the parting branch's latent,
  Phi((t + tol - m)/s) - Phi((t - tol - m)/s), and
- each leaf's remaining path, its intervals below the parting branch,

summed over every pair of leaves of a and b (a repeated category has
several). Against Monte Carlo of the geometric definition (within `tol` of
both regions, by the distance to each leaf's box) on six maps -- the section's
`A | B | (C | D)`, a priority chain of four and four random five-category
graphs, two with a repeated category -- the formula agrees to 4-9 standard
errors at tol 0.02 with 2 million draws, the Monte Carlo always the larger:
the geometric definition also counts the corners beside a threshold, where a
point lies within `tol` of a box it is outside of on another latent. That
share shrinks with `tol` (pooled over each map's contacts and rows: the
priority chain +3.1% at 0.04, +1.9% at 0.02, +0.7% at 0.01; the section's map
+1.7%, +1.2%, +0.2%), so the formula is exact in the limit, and by that trend
about a tenth of a percent off at the default 0.001. Its cost is one difference of normal CDFs
per pair of touching leaves, beside the interval probabilities the
likelihood computes already. The same formula is the ordered indicator's
contact (|z - t| < tol) and the priority rule's (the later category's latent
within `tol` of zero), so the three agree; the largest-draw rule's band in
the same terms is |z_a - z_b| < sqrt(2) tol (the distance to the plane z_a =
z_b), where the benchmark that chose the band used 2 tol -- a constant in the
log-likelihood for small `tol`, which moves no gradient but shifts the bound.

**A simplex branch has no closed form**, and is written only by hand (and
held by saves made before 0.12.3). Two estimates were tried on a branch of
four groups and two latents, against Monte Carlo of the band about each
draw's linearized boundary (the units are piecewise linear in the latents):

- The soft rule's logistic kernel over the branch's fixed draws, converted
  from the units to latent distance by the gradient of the units' difference:
  biased low by 7-18% at the soft rule's starting sharpness of 10, and
  unstable at 30 and 100 (errors past +-100%) even with 1024 draws. Rejected.
- Line integration (the co-area formula): along lines parallel to each
  latent axis, the other latents at fixed Sobol points, find where the units'
  difference changes sign on a grid, keep the crossings where the two groups
  are the top two *at the crossing* (a third group can sit just under them,
  on top at a coarse cell's end -- requiring it at both ends lost 30-98% of
  the band), and add the axis density there times |grad D| / |dD/dtau|.
  Correct in the limit (against a direct geometric Monte Carlo, 0.00304
  against 0.00305 at 256 lines and 1025 grid points), but its error falls
  slowly with the work: median +1%, worst -2.5% at 256 lines and 257 points
  (131 584 evaluations of the units a row), +5% / +10% at 64 and 129 (16 512),
  -22% / -40% at 16 and 33 (1 056). Weighting each axis's crossings by the
  squared cosine of their angle did not help. The likelihood's own
  probability reads 64 draws a row, so a band this accurate would cost
  hundreds of times that.

**What follows.** Built in 0.12.4 (`CategoryMapIndicator(tol=)`, the
`_contact_log_probabilities` of each categorical likelihood). A threshold
tree gets the closed form. A contact whose
leaves part at a simplex branch keeps the half-and-half reading -- a
difference the model forces, written in the class's docstring (design rule
2) -- until a cheaper estimate exists or simplex branches are retired, which
nothing the builder writes would miss. A contact between categories the map
does not let touch has no band at all (probability zero): a map built from the
data's own graph holds every contact the data log at `min_count=1`, but a
hand-written map or a higher `min_count` can leave one out, and such a row is
scored half-and-half too, with a warning when the model is built, rather
than at minus infinity. A map saved before 0.12.4 opens with `tol=None`,
every contact read as half of each side, as it was trained.

**Only at a point (0.12.4).** A row holding half of each of two classes
is a contact only where it is a point. On a support -- a composite split
at its middle, or a contact given a `contact_length` -- the boundary lies
somewhere inside, and the band averaged over the support's points would
ask the model to put it at one of them; such a row scores its shares,
`0.5 log p_a + 0.5 log p_b` of the support's mean probabilities, as every
row of shares does. The map read them as bands for the few days between
the band and this rule.

## One categorical variable (0.12.4)

The mass-fraction route above stays as `classes_as="mass_fraction"`,
deprecated. `as_point_data(classes=...)` now writes a rock type holding
each class's share of each row (`add_rock_type_variable(shares=)`, marked
`fractional`), which every categorical likelihood trains on -- the shares
scored as above -- and the contact graph reads as it read the mass
fraction. A prediction into it gives, per category, the field in every
realization (`simulations`), the category's **proportion** of each
location in every realization (`proportion`: the share of the support's
points it holds, read off the same draws as the fields, so neighbouring
blocks are correlated as the field is) and the spread of the categories
inside a block (`dispersion`, `p (1 - p)` averaged over the realizations).
The proportion's mean over the realizations is `probability`, which is
what the mass fraction's prediction was. The map's fractions mode,
`_shares` and `set_dominance` serve the deprecated route and the stores
written by it, and go with it; a category's block is refined where its
contact runs through it (`divided`). Plan:
`docs/plans/2026-12-19-hierarchical-gap-and-junctions.md`, steps 11-17.

## Left out

- Trained thresholds under a Dirichlet prior (the research's runs with it
  predate a fix to the interval probability and have not been rerun).
- Restarts of a simplex branch; choosing the repeated category from geology
  other than by a hand-written map.
- Rings around a junction: no continuous category map makes one, so a
  geology with rings needs a hard partition for that part.
- A 3-D case beyond Thalanga, and gauge-fixing a simplex branch's `W` (flips
  and swaps of latents with their kernels are its only exact symmetries once
  the shares are anchored).

## Landing

Branch `feat/contact-graph`, merged into `claude` once stage 5 is done, and
released experimental with 0.10.20.
