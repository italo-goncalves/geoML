# The hierarchical indicator's gap, label-scored training, and contours where three categories meet

2026-12-19 · Status: Part A done (lowest category takes the gap); Part B measured, label scoring
adopted for both indicators (2026-12-20); Part D (adopt, test on the category map, standardize the
categorical family, one categorical variable for contours and volumes) done; Part C measured, route
chosen (nets, its touching edges split and pinches doubled), building it a later plan

## Context

Two issues with categorical models.

1. **The hierarchical indicator leaves ground to no category.** An agent reported that
   `HierarchicalGaussianIndicator`'s categories do not add up to 100%. Seen in mesh set / contour
   volumes, and in the training scores. Checked numerically on 2026-12-19, 200 000 draws per point:
   - **The gap:** wherever every draw is negative, the priority rule gives the ground to no category.
     At zero mean that is 1/2^K of the ground (12.5% with 3 categories). At one test point
     (mu = −2, −1, −1.5) it was 77%.
   - **Contours:** a priority mesh set (`meshsets._category_fields(..., "priority")`) has a hole there,
     because every field is negative in the gap.
   - **Probabilities:** the reported probabilities sum to 1, but disagree with the model's own
     realizations. `predict` takes a softmax of a product that treats the categories as independent.
     At mu = (2, 2, −1): reported (0.004, 0.957, 0.039) against realized (0.019, 0.822, 0.159).
   - **Training:** `log_lik` scores each category's indicator column separately. Summed over the K
     labels it is not 1 (0.49–0.97 in the handoff's check). `CategoricalGaussianIndicator` scores the
     same way.

   **Your decisions:**
   - Where all draws are negative, the standard categorical rule applies: the least negative category
     wins.
   - Spurious intrusions are measured first; a cure is added only if they occur.
   - For training, design an experiment to test **option B**: both indicators score the observed
     label's probability.
2. **Bodies leave a gap where three categories meet** (roadmap, section 4, "Meshes and surfaces"). A
   categorical realization's bodies leave 0.09% of Assen's model uncovered. That is where three
   categories meet inside one cell and each marching-cubes piece cuts off only the corners it wins.
   The prediction's bodies leave 0.053%. **Your decision: measure first, decide later.**

Outcome:
- the hierarchical rule fixed so its categories cover the ground and its probabilities are its
  realizations';
- an experiment answering whether label-scored training beats per-column training;
- a measured comparison of contour routes at junctions, with the choice left to you.

## Verdict: go with caveats

- **Part A, the gap rule: go.** Under the new rule, a category's probability has an exact
  one-dimensional form: P(k) = P(z_k > 0, every later z < 0) + ∫_{−∞}^{0} φ_k(t) Π_{j≠k} Φ_j(t) dt.
  The second term is the gap's share; it is the largest-draw integral restricted to t < 0. The K terms
  sum to 1 exactly, and Gauss–Hermite or Gauss–Legendre quadrature on t costs O(K²·nodes) per row.
  - Caveat: it changes how existing draws are read, so old saves need `_CHANGED_DEFAULTS`.
  - Caveat: GeoScape pairs a rule name with each likelihood (requirement 29, `contour_rule`), so the
    new rule needs a new name and a GeoScape update.
  - Caveat: isolated "intrusion" pockets in the gap are possible. Part A measures them.
- **Part B, the training experiment: go.** It is an experiment, not a change. The risk is only in its
  design:
  - Contact samples (indicator 0.5 on two columns) need a label-scored form. Part B uses the density
    that the two categories tie as the top two, times a width. That has to be checked against the
    per-column contact term.
  - A fair comparison scores both arms with the rule's exact probabilities, not with today's softmax.
- **Part C, the junctions: go, for measurement.** Two routes are known:
  - VTK 9.5.1 is installed and has `vtkSurfaceNets3D`, which works on labels. It gives shared
    interfaces with no gap and no overlap by construction, but loses sub-cell placement unless the
    vertices are moved afterwards.
  - Multi-material marching cubes ([1], [2]) splits each cell by the argmax of trilinear fields.
  - Neither is built into geoML; both need prototypes before a choice.

## What exists

- **`geoml/likelihood.py`:**
  - `HierarchicalGaussianIndicator`: `log_lik`, `predict` and `_category_draws`, with the rule
    "priority".
  - `CategoricalGaussianIndicator`: `log_lik`, `predict`, `_category_draws` and the "largest" rule.
  - `_CategoricalLikelihood._resolve` and `entropy_and_indicators`.
  - `_shifted` (the `bias`).
  - `contour_rule`, declared in `_catalogue`.
- **`geoml/data/meshsets.py`:** `_category_fields(draws, rule)` (the numpy twin of
  `_category_draws`), `MeshSet(rule=...)` and `MeshSet.check()`, which measures crossings, overlaps
  and the gap exactly.
- **`geoml/data/blocks.py`:** `BlockSet3D._contour_fields`, `_painted_contour(fields=)`,
  `_cut_to_contour`, `_with_ghosts`, `_clip_to_box`.
- **`geoml/data/contacts.py`:** `priority_map(labels)`, the chain form of the priority rule, for
  comparison.
- **`geoml/data/variables.py`:** `RockTypeVariable.get_measurements`. Indicators are 1 inside a
  category and 0.5 on each side of a contact.
- **Data:**
  - `geoml.datasets.contact_section` (synthetic, known contacts and rule);
  - Jura's rock types (bundled);
  - the Assen 0.17 Block Set and model, copied to the scratchpad and never written in place.
- **Benchmarks:** `docs/benchmarks/category_maps.py`, a pattern for scoring a section on its grid
  (accuracy, lpd, forbidden contacts); `docs/benchmarks/closed_contours.py`, for volume truth by
  Monte Carlo.
- **Tests:**
  - `test_meshsets.py` (`test_the_priority_rule_lets_a_later_category_override`, slab categories,
    `check()` gaps);
  - `test_indicator_probability.py`;
  - `test_contact_graph.py`;
  - `test_catalogue.py`;
  - `test_model_persistence.py`.

## Plan

### Part A — the hierarchical rule: largest draw where all are negative

**Done, revised.** Step 1 measured the largest-draw rule leaving an intrusion pockets cut off from
its own body (0.7% of the map on average, up to 2.2%) and growing it by a quarter; a handicap per
priority level, fixed or integrated over a prior, came between that and giving the gap to the
lowest category (scratch scripts `gap_rules_compare.py`, `gap_handicap_integrated.py`). You chose
the lowest category. Its probabilities are closed form, so step 2's quadrature was not needed, and
the fix applies to old saves too (no argument). The steps below are the plan as first written.

1. **De-risk the spurious intrusions** (scratch script, numpy only). Draw correlated Gaussian fields
   on a 2-D grid: three categories, the highest an intrusion with a small positive zone. Classify by
   (a) today's priority rule with the gap empty and (b) priority, then largest in the gap. For (b),
   measure the share of the gap that goes to a category in a connected piece not touching that
   category's own positive zone. Do it at 3 field ranges and 20 seeds.
   — verify: a table of that share per category and range, shown to you. If the intrusion's share is
   above about 1% of the model, stop and bring the two cures already named (compete only among
   categories no later than the nearest-to-zero one, or a priority handicap) to you before step 2.
2. **The exact probability, test first.** New tests in `test_indicator_probability.py`:
   - The new `P(k)` sums to 1 to 1e-10 at random `mu`, `var`.
   - It equals the Monte Carlo share of the realizations' categories to 3 standard errors, at the five
     test points above plus random ones.
   - It reduces to today's `prob_pos` where the gap's probability is below 1e-12.

   Then implement a helper `_priority_probabilities(mu, var)` with quadrature on t. Pick the node
   count by its error against brute force.
   — verify: the tests fail before and pass after.
3. **One rule everywhere it is read:**
   - `HierarchicalGaussianIndicator._category_draws` and `meshsets._category_fields` get the new rule
     under a new name, for example `"priority_largest"`.
   - Each category's field is the max of its priority field and its gap field, the latter
     `min(draw_k − best rival, −max draw)`. That keeps the zero level continuous where the gap meets a
     priority zone.
   - `predict` reports the new probabilities, which also feed `entropy_and_indicators`.
   - The class gets an argument (`gap="largest"`; `None` keeps today's behaviour), with
     `_CHANGED_DEFAULTS = {"gap": None}`, so an old save opens unchanged.
   - `contour_rule` follows the argument, and the catalogue declares both values.

   — verify:
   - new tests: the gap is covered (`MeshSet.check()` on a three-slab priority case finds no gap past
     the box's edges); the reported probabilities match the realizations' shares; an old save keeps
     the old rule;
   - `test_meshsets.py`, `test_catalogue.py` and `test_model_persistence.py` pass.
4. **Docs:**
   - a changelog entry;
   - the class docstring (the rule, and the gap that is no longer left empty);
   - `docs/category-maps.md`, where the priority chain is compared;
   - a GeoScape note: the new `contour_rule` value, as requirement 29 pairs them.

   — verify: the docs build with `-W`; `test_skill.py` passes.

### Part B — experiment: score the label's probability (option B)

5. **Write the two scorings as a benchmark,** not in the package
   (`docs/benchmarks/label_scored_indicators.py`). Each arm subclasses the likelihood and overrides
   `log_lik`.
   - **Categorical, label-scored:** log P(observed k is the largest), from the 1-D integral
     ∫ φ_k Π_{j≠k} Φ_j.
   - **Hierarchical, label-scored:** log P(k) under Part A's rule.
   - **A contact between a and b:** log of the probability that a and b are the top two and
     |z_a − z_b| < 2·tol. That is ∫ φ_a(t) [Φ_b(t+2tol) − Φ_b(t−2tol)] Π_{others} Φ(t) dt,
     symmetrized.
   - Check each against brute-force Monte Carlo before any training.

   — verify: each analytic score is within 3 standard errors of 10⁶-draw Monte Carlo at 20 random
   rows, including contact rows.
6. **Smoke run:** `contact_section`, 30 iterations, one seed, all four arms (two likelihoods × two
   scorings). Check for NaN or infinite values, that the bound rises, and time 10 iterations.
   — verify: four finite runs, plus a time estimate for the full run, given to you before step 7.
7. **Full run, in the background with the progress helper:**
   - **Data:**
     - `contact_section` (truth known), plain and `clustered=True`;
     - Jura's rock types;
     - the Assen rock branch from the scratchpad copy, if its time estimate allows.
   - **Splits:** five folds by `spatial_k_fold` (by hole where holes exist), 3 seeds.
   - **Every arm is scored by its rule's exact probabilities:**
     - held-out accuracy, log score and Brier;
     - calibration (reliability bins);
     - each category's predicted share against its declustered share;
     - for `contact_section`: the share of forbidden contacts in the realizations, and accuracy on the
       2 m truth grid.

   — verify: one results table per data set with means and spreads over seeds, and a recommendation
   (adopt for both, one, or neither) for you to decide on. Nothing in the package changes in Part B.

**Done, measured (2026-12-20).** `docs/benchmarks/label_scored_indicators.py`, 52 runs, all finite;
every arm scored by its rule's own probabilities. Held out (section: 5 fields on the true 2 m grid,
plain and clustered; Jura: its validation set):

| data | arm | accuracy | log score | Brier | calibration error |
|---|---|---|---|---|---|
| section | largest, per column / label | 0.952 / 0.949 | −0.175 / −0.157 | 0.075 / 0.077 | 0.0092 / 0.0039 |
| section | priority, per column / label | 0.945 / 0.947 | −0.270 / −0.174 | 0.087 / 0.080 | 0.0140 / 0.0059 |
| clustered | largest, per column / label | 0.956 / 0.954 | −0.155 / −0.145 | 0.069 / 0.070 | 0.0075 / 0.0036 |
| clustered | priority, per column / label | 0.954 / 0.955 | −0.215 / −0.151 | 0.073 / 0.070 | 0.0082 / 0.0043 |
| Jura | largest, per column / label | 0.610 / 0.670 | −1.010 / −0.921 | 0.513 / 0.495 | 0.064 / 0.039 |
| Jura | priority, per column / label | 0.600 / 0.630 | −1.043 / −0.982 | 0.520 / 0.521 | 0.054 / 0.037 |

Paired over the 10 section fields, label scoring gains 0.080 in log score for the priority rule
(wins 9 of 10, worst −0.008) and 0.014 for the largest-draw rule (wins 8 of 10, worst −0.061).
Calibration error halves everywhere. It costs the largest-draw rule half again its training time
(its quadrature); the priority rule's score is closed-form. **Your decision: adopt for both, test
the same changes on `CategoryMapIndicator`, and make the categorical likelihoods as alike as their
models allow** (Part D).

### Part C — measure contour routes at junctions

**Measured (2026-12-20)**, recorded in the roadmap item with the numbers. **Your rule:** nets where its solids clean, tetrahedra otherwise, made fast; the manifold idea tried first. With the touching edges split on the lattice and each remaining pinch doubled at its midpoint, every synthetic and Assen body is a `Solid3D` with no gap or overlap, in 2.8 s a realization against 2.0 s today, so the route is nets; building it is a later plan.

8. **Truth cases with known geometry** (`docs/benchmarks/junction_contours.py`):
   - three linear fields meeting along a line through a cell, which gives a triple junction;
   - four meeting at a point, which gives a quadruple junction;
   - radial sectors;
   - categories in slabs plus one dyke.

   Each is run on a regular `BlockSet3D` at two block sizes, and on a refined one.
   - **Exact truth:** the argmax regions' volumes in closed form, or by 10⁶-point Monte Carlo.
   - **Measures for each route:**
     - the gap and the overlap, through `MeshSet.check()`;
     - each category's volume error;
     - how far each interface vertex sits from the true interface;
     - whether each body is a `Solid3D`;
     - the triangle count and the time.

   — verify: the current route (`_contour_fields`) is measured on every case, reproducing a gap of
   order 0.1% on the refined case.
9. **Prototype the two candidate routes** in that script, not in the package:
   - **Surface nets with placement.** Label the painted lattice's corners by argmax and run
     `vtkSurfaceNets3D` with no smoothing. Move each vertex to where its incident categories' fields
     tie, within its cell: the mean of the pairwise edge crossings of the cell's trilinear fields.
   - **Multi-material marching cubes** after [1]. Split each cell by the argmax of its corner values;
     each interface is drawn once and given to both sides.

   Both run on the same painted lattice that `_painted_contour` builds. Both use float64 and the
   lattice's own frame, as today.
   — verify: both routes run on every case and on one Assen realization (scratchpad copy), with the
   measures of step 8.
10. **Report** the table across routes and cases, with the Assen numbers, to you. Add the measured
    result to the roadmap item, as its "Measured" paragraph.
    — verify: the roadmap item cites the benchmark and the numbers, and you choose a route. Building
    it into the package is a later plan.

### Part D — adopt label scoring and standardize the categorical family

**The family today** (read 2026-12-20, `geoml/likelihood.py`):

| | `CategoricalGaussianIndicator` | `HierarchicalGaussianIndicator` | `OrderedGaussianIndicator` | `CategoryMapIndicator` |
|---|---|---|---|---|
| training score | each column's indicator, separately | each column, through the old priority loop (the gap given to none) | the observed level's interval: the label's | the observed category's log-probability: the label's |
| a contact sample | each side's column within ±`tol` of zero | the same | within ±`tol` of the threshold | half of each side's log-probability |
| reported probability | a softmax of a product, not the rule's | the rule's (Part A) | the rule's | the rule's (exact on thresholds, soft on a simplex branch) |
| a support (interval or block rows) | refused | refused | refused | the points' probabilities, weighted (`_SUPPORT_MOMENTS`) |
| mass fractions | not accepted | not accepted | not accepted | accepted (`_fractions`, `_shares`) |
| `mean`/`variance`/`simulations` | the latents | the latents | one latent, tiled | each category's field |
| far shares | `bias` (optional) | `bias` (optional) | thresholds (trained) | `shares=` and the anchor |

Every row the models allow to agree should agree; where one cannot, the class docstring says why
(design rule 2). The two indicators are the closest pair, and they move first.

11. **Choose the contact reading the family shares, by experiment** (extend
    `label_scored_indicators.py`). Two readings exist: the band (the probability that the two sides
    tie within ±`tol` -- Part B's, checked against Monte Carlo) and the map's half-and-half
    (½ log p_a + ½ log p_b). Arms: both indicators and `CategoryMapIndicator` built by
    `ContactGraph.category_map()`, each with both readings (the map's band through its threshold
    densities and, on a simplex branch, its draws); the same data, splits and scores as step 7,
    plus the share of contact samples whose two categories are the two most probable there.
    Smoke run and time estimate first.
    — verify: one table per data set; you pick the reading, or keep each class's if neither wins.
    **Measured (2026-12-20)**, 39 more runs (`label_scored_run2`), all finite, scored as step 7;
    Jura holds no contact rows, so its two readings tie to the digit:

    | data | arm | accuracy | log score | Brier | calibration error | forbidden contacts |
    |---|---|---|---|---|---|---|
    | section | largest, band / half | 0.949 / 0.950 | −0.157 / −0.149 | 0.077 / 0.078 | 0.0039 / 0.0112 | 0.0081 / 0.0200 |
    | section | priority, band / half | 0.947 / 0.949 | −0.174 / −0.154 | 0.080 / 0.079 | 0.0059 / 0.0046 | 0.0142 / 0.0261 |
    | section | map (half) | 0.953 | −0.127 | 0.071 | 0.0038 | 0 |
    | clustered | largest, band / half | 0.954 / 0.954 | −0.145 / −0.134 | 0.070 / 0.071 | 0.0036 / 0.0088 | 0.0140 / 0.0231 |
    | clustered | priority, band / half | 0.955 / 0.953 | −0.151 / −0.139 | 0.070 / 0.072 | 0.0043 / 0.0051 | 0.0139 / 0.0267 |
    | clustered | map (half) | 0.959 | −0.114 | 0.064 | 0.0040 | 0 |
    | Jura | map (half) | 0.650 | −0.916 | 0.479 | 0.0415 | — |

    Paired over the 10 section fields: half against band gains +0.010 in log score for the
    largest-draw rule (wins 4 of 10) and +0.016 for the priority rule (wins 8 of 10), and adds
    about one point of forbidden contacts to both; it raises the largest-draw rule's calibration
    error from 0.004 to 0.010. The map beats both indicators' band arms on every field against
    the priority rule (+0.042) and on 7 of 10 against the largest (+0.031), makes no forbidden
    contact (its graph forbids them), and trains fastest (103 s a section run, against 284 and
    189). The contact-pair share planned above was not computed; the forbidden contacts stand in
    for it.

    **Your decision (2026-12-20): the band, for every categorical likelihood**, and research how
    the category map can read a contact as one (its half-and-half reading is the one left to
    replace).

12. **Done (2026-12-20).** **Tests first** (`test_indicator_probability.py`, `test_category_map.py`): for each class, the
    training score of a row is the log of the probability `predict` reports for its label (one
    route, never two); a contact scores by the chosen reading; the categorical indicator's reported
    probability is its rule's, `E[prod Phi_j(z_k)]`, matching its realizations' shares to 4.5 SE;
    probabilities sum to one; a model saved before keeps per-column training through
    `_CHANGED_DEFAULTS` (a new argument, `scoring="label" | "columns"`).
    — verify: the new tests fail before step 13 and pass after.
13. **Done (2026-12-20).** **One route in the base class:** `_CategoricalLikelihood` gets `_category_log_probabilities`
    (each class its rule's; the map's already exists), the contact term and the `log_lik` that
    scores the label from them; `predict`'s `probability` reads the same function. The largest-draw
    rule takes Gauss–Hermite (64 nodes, as in the benchmark); the priority rule its closed form;
    the ordered its intervals. **The contact term is the band for every member** (your decision);
    researched for the map on 2026-12-20 (`docs/category-maps.md`, "A contact read as a band";
    `docs/benchmarks/map_contact_band.py`):
    - a map of threshold branches (every map the builder writes) has it in closed form: over every
      pair of leaves of the two categories that part at touching groups, the shared prefix's
      probability, the band about the threshold where they part and each remaining path's
      probability -- 0.7% off Monte Carlo at `tol` 0.01, the gap shrinking with `tol` (about a
      tenth of a percent at 0.001 by that trend); the map gains a `tol` argument;
    - a contact whose leaves part at a simplex branch (hand-written maps only) keeps the
      half-and-half reading: line integration is exact in the limit but needs about 16 000
      evaluations a row for 10%, and a kernel over the fixed draws is biased or unstable;
    - a contact the map does not let touch is scored half-and-half too, with a warning when the
      model is built, rather than at minus infinity;
    - one definition of the band for the whole family, latent distance `tol` from both regions:
      the largest-draw rule's then reads |z_a - z_b| < sqrt(2) tol (the benchmark used 2 tol);
      and one default `tol` (the indicators take 1e-3, the ordered one 1e-6).
    — verify: the tests of step 12; the map's band against `map_contact_band.py`'s Monte Carlo
    (a test at a coarse `tol`, worked against the formula written apart); `test_category_bias.py`,
    `test_meshsets.py`,
    `test_model_persistence.py`, `test_catalogue.py` and `test_real_cases.py`'s categorical cases
    pass; Part B's benchmark, rerun through the package classes, reproduces the label arms' scores.
14. **Done (2026-12-20).** **A support for every member:** with the label scored, a category's share of a support is
    linear in its points' probabilities, as the map reads it. Turn on `_SUPPORT_MOMENTS` for the
    indicators and the ordered one, and remove the refusal they no longer need
    (`VGPNetwork._check_support`). Mass fractions are not extended to them: step 16 makes the
    categorical variable carry what the mass-fraction route gives.
    — verify: an interval table with a support trains and predicts through each class; a block's
    probability is its sub-blocks' mean.
15. **Done (2026-12-20), proposal A, your choice.** **The outputs:** what `mean`, `variance` and `simulations` hold differs (latents, a tiled
    latent, category fields). Measure what reads them (mesh sets, `_category_draws`, the figures,
    GeoScape's catalogue `_COLUMNS`) and bring you a proposal before changing any stored column --
    a change there moves saved stores.
    — verify: a written proposal with every reader listed; nothing changed without your choice.

    **Measured (2026-12-20).** What each likelihood's `predict` writes under the three names,
    and the scale the catalogue publishes for it (`_Category._COLUMNS`):

    | output (column) | `CategoricalGaussianIndicator` | `HierarchicalGaussianIndicator` | `OrderedGaussianIndicator` | `CategoryMapIndicator` |
    |---|---|---|---|---|
    | `mean` (`indicator_mean`) | the category's latent mean, moved by its bias | the same | its one latent's mean plus `(L-1)/2`, the same number for every category | the expectation of the category's field (`_category_mean`, 64 Sobol points) |
    | `variance` (`indicator_variance`) | the category's latent variance | the same | its one latent's variance, the same for every category, not scaled by `L²` as its probabilities are | the mean variance of the latents along the category's paths, held to [0, 1] |
    | `simulations` | the category's latent draws, moved by its bias; on a block, their mean over the sub-blocks | the same | its one latent's draws plus `(L-1)/2`, the same for every category | the category's field (`_category_draws`); on a block, the mean of the sub-blocks' fields |
    | scale in the catalogue | `latent` | `latent` | `latent` | `latent`, though it is a field |
    | `contour_rule` | `largest` | `priority` | none declared | `largest` |

    **Who reads them** (`graft grep`, every hit outside the tests):
    - `data/meshsets.py`, `_realization_task`: every realization of a categorical mesh set is
      `_category_fields(stored simulations, rule)`, the rule passed by the caller, since a store
      does not record the likelihood.
    - `data/blocks.py`, `as_blocks3d` (`_Grouping`): averages `simulations` index by index and
      `indicator_mean`/`indicator_variance` by volume (`_BLOCK_MEANS`).
    - The exports (`to_zarr`, `as_pyvista`, `to_geoh5`): carry them as columns, and GeoScape reads
      their role and scale from the catalogue.
    - The benchmarks `rock_uncertainty_distance.py`, `label_scored_indicators.py` and
      `fold_regression/fold_quad_accuracy.py` read `indicator_mean`/`indicator_variance`.
    - The figures read none of them (they read `probability`); `uncertainty` and `divided` are
      computed inside `predict` from the moments and the draws, not from the stored columns.

    **What the measurements found** (`step15_checks.py`, `ordered_check.py` in the session's
    scratchpad):
    1. **A mesh set cannot contour the ordered indicator.** Its stored realization is one latent
       tiled over the categories, so under "largest" every category ties everywhere: on 1000
       draws no field was positive anywhere. It declares no `contour_rule` either.
    2. **The ordered indicator's probabilities are not its realizations' shares once it has two
       levels or more** (a bug older than this plan). `predict` reads the latent with its
       variance times `L²`, as `log_lik` trains it, and draws the realizations at the plain
       variance. At mean 0.3 and variance 0.5: one level, reported (0.336, 0.664) and realized the
       same; two levels, reported (0.286, 0.270, 0.444) against realized (0.129, 0.482, 0.390);
       three, (0.270, 0.174, 0.186, 0.371) against (0.034, 0.303, 0.504, 0.160).
    3. **The family reads a block two ways.** The indicators store a block's mean latent, so a
       contour of a block realization applies the rule to averaged latents; the map stores the
       mean of the sub-blocks' fields. For blocks of nine sub-blocks (latents spread 0.8 about the
       block's), the rule read off the mean latents named the category most sub-blocks hold in
       90% of blocks under "largest" and 91% under "priority".
    4. **The catalogue calls the map's realizations latents.** They are fields, positive where the
       category holds and zero on its contacts.

    **Proposal A: one meaning for each output** (recommended).
    - `simulations` is each category's field under the likelihood's own rule (`_category_draws`)
      for every member, as the map's already is; on a block, the mean of its sub-blocks' fields.
      Every mesh set then contours with one rule, the largest field, and `contour_rule` becomes
      `"largest"` for every likelihood. The ordered indicator's realizations become contourable.
    - `indicator_mean` is the expectation of that field, read off the moments as the map's
      `_category_mean` reads it, moved to the base class. `indicator_variance` is the variance of
      the latents that decide the category, as the map defines it: the category's own latent for
      the indicators (unchanged), the one latent scaled as its probabilities read it for the
      ordered one. The catalogue's scale for `simulations` and `indicator_mean` becomes a new
      `field` scale.
    - The ordered indicator's realizations are drawn at the variance its probabilities use
      (finding 2), and it joins the shared scoring route: `_category_log_probabilities` (its
      intervals), `_contact_log_probabilities` (the band about a threshold) and its implicit value
      parsed into the category it holds and the other side of a contact.
    - **What it moves:** a store written before keeps latents under `simulations`, so the variable
      records which it holds (a node fact, `realizations: "fields"`, carried by Zarr) and
      `MeshSet(rule=)` keeps its meaning for a store without it. GeoScape's Scripts that pass
      `rule=` from `contour_rule` keep working, the rule then being "largest" for new stores. The
      three benchmarks read `indicator_mean` as a latent; the latents stay reachable through
      `VGPNetwork.predict_node`. Step 16's `proportion` is read off the same fields, realization
      by realization.

    **Proposal B: keep what each stores, and write the differences down.** Fix findings 1, 2 and 4
    alone: the ordered indicator draws at its probabilities' variance and declares a contour rule
    on its own fields (a mesh set given `rule="ordered"`), and the map's columns get the `field`
    scale. The indicators keep latents, and the class docstrings say what each stores (design
    rule 2: a difference the model forces is written down). Block contours keep reading two ways.

    Nothing stored changes until you choose.
16. **Done (2026-12-20).** **One categorical variable carries everything a category is asked for** (your addition,
    2026-12-20). Today a log read as categories gives the contour and the probabilities, and the
    same log read as mass fractions (`DrillholeData.as_point_data(classes=...)`, a
    `MassFractionVariable` the category map predicts into through its `_fractions` mode) gives
    each category's volume in a block, realization by realization, with its spread and the
    `dominance` refinement. A categorical prediction should hold both, so one variable and one
    likelihood serve the contours, the volumes and the refinement:
    - **What the prediction writes, per category:** the contour field (`indicator_predicted`,
      as now); the **proportion** of the support the category holds (CONTEXT.md: "for a category,
      the share of the block inside it") as its expectation -- the mean of the support points'
      probabilities, which `probability` already is on a support -- and in every realization, read
      off the realization's categories at the support's points (drawn as points are, so
      neighbouring blocks stay correlated: design rule 1); the spread of the categories inside a
      block (`dispersion`); and the refinement's decisions.
    - **What training reads:** a categorical variable takes fractional indicators on a support
      (a composite's share of each class, a contact's half and half), scored as the category map
      scores them, `sum_k y_k log p_k` over the support's mean probability (step 14 makes that
      route the family's).
    - **What becomes redundant:** `as_point_data(classes=...)` writing a `MassFractionVariable`
      (it would write a categorical variable with a support instead), the map's `_fractions` and
      `_shares`, the `dominance` rule's mass-fraction route, and the special cases for a rock type
      read as fractions in `plots/prepare.py`. `MassFractionVariable` stays for what it is also
      used for, assays that are exact fractions of a whole (`CensoredSimplex`). The old routes
      are deprecated first and removed later: saved stores and GeoScape's scripts use them.
    - **Your decisions (2026-12-20):**
      - The per-realization store is called **`proportion`** (one per category, a
        `_REALIZATION_STORES` entry beside `simulations`). Its mean over the realizations is the
        expected proportion, which `probability` already holds on a support.
      - **`proportions[0]` is dropped**: the count of sub-blocks where a category is the most
        probable one. Its readers move to `probability` or `proportion`; among them `_resolve`,
        `_Category`'s `_DICT_FAMILIES` and `_BLOCK_MEAN_FAMILIES` (`as_blocks3d`), the
        catalogue's columns, the dashboard and the tests that read it. List every reader with
        `graft callers` before the change.
      - **One refinement rule, the contour's:** a block is cut where the category's contour runs
        through it (`divided` at zero on `indicator_predicted`, as today). The `dominance` rule
        retires with the mass-fraction route for categories.
      - **The input (2026-12-20):** `as_point_data(classes=...)` writes a rock type holding the
        shares from this release (`add_rock_type_variable(shares=)`, marked `fractional`);
        `classes_as="mass_fraction"` keeps the old route, deprecated. A half-and-half row is a
        contact's band only at a point; on a support it scores its shares.
    - **Built (2026-12-20):** `proportion` and `dispersion` per category from `_resolve` for all
      four likelihoods; `proportions` dropped (old stores load without it); the fractional rock
      type; contacts at points only; the contact graph and the swath and proportions figures read
      the shares. Left for later: the map's `_fractions` mode, `_shares` and `set_dominance` stay
      for the deprecated route and old stores, to be removed with it; GeoScape's note is in the roadmap's
      section 6, to be carried into GeoScape's requirements.
    - **Verified (2026-12-20)** in `test_category_map_fractions.py`: a rock type of shares trains
      to the mass fraction's bound (rtol 1e-12); a block's expected and per-realization proportions
      and a category's grade-tonnage are the same on both routes; neighbouring blocks' proportions
      are as correlated as point realizations counted at their sub-blocks. The grade-tonnage check
      found `prepare.realization_store` reading a category's fields; it reads `proportion` now.

    — verify: on the section and on a block model, one categorical variable gives contours equal
    to today's, expected proportions equal to the mass-fraction route's, and per-realization
    proportions whose mean is the expectation and whose neighbouring blocks correlate as the field
    does (`test_neighbouring_blocks_are_correlated_as_the_field_is`); a grade-tonnage of a
    category's volume read off the categorical variable equals the one read off the mass
    fractions; GeoScape's catalogue lists the new columns (`_COLUMNS`) and a requirements note says
    what moved.
17. **Done (2026-12-20).** **Docs:** changelog, each class docstring (training score, contact reading, support), the
    catalogue's arguments (`scoring`), `docs/category-maps.md`, the skill's paragraph.
    — verify: the docs build with `-W`; `test_skill.py` and `test_catalogue.py` pass.

## Risks and unknowns

| Risk | How we'd find out | Fallback |
|---|---|---|
| The gap's largest rule makes isolated intrusion pockets | step 1's connected-piece share | bring the two named cures to you |
| Quadrature on t is too slow for training | step 2's node count, and the time per iteration in step 6 | Gauss–Legendre on a bounded t range; cache the nodes |
| The label-scored contact term disagrees with how contacts are meant | step 5's Monte Carlo check; contact accuracy in step 7 | keep per-column scoring for contact rows only |
| GeoScape reads the old rule name | requirement 29 in GeoScape's docs | new name plus a requirements note to GeoScape |
| SurfaceNets placement folds triangles at a junction | the `Solid3D` classification in step 9 | the multi-material marching-cubes route |
| An Assen run is too long | step 6 and step 9 timings | report the synthetic cases alone |

## Sources

[1] Z. Wu and J. M. Sullivan, "Multiple material marching cubes algorithm", Int. J. Numer. Meth. Engng
57 (2003) 2047–2068. Not fetched in this session: to be read in step 9.
[2] J. Bloomenthal and K. Ferguson, "Polygonization of non-manifold implicit surfaces", SIGGRAPH 1995.
Not fetched in this session.
[3] VTK `vtkSurfaceNets3D`: present in the geoml environment, VTK 9.5.1, checked 2026-12-19.
[4] The numerical check of the reported and realized probabilities, run 2026-12-19 (5 points, 200 000
draws each); quoted in Context.
[5] Roadmap item "A categorical realization's bodies leave a gap where three meet", `docs/roadmap.md`.
[6] Handoff `C:\Users\Ítalo\AppData\Local\Temp\handoff-hierarchical-box-rules.md` (the gap and the
column scoring summing to 0.49–0.97).

## Later

- Building the chosen junction route into `_contour_fields` and the prediction's bodies.
