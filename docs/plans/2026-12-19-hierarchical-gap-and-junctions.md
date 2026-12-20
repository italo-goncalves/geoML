# The hierarchical indicator's gap, label-scored training, and contours where three categories meet

2026-12-19 · Status: Part A done (lowest category takes the gap), Parts B and C open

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

### Part C — measure contour routes at junctions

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
- Adopting label-scored training in the package, if Part B favours it.
