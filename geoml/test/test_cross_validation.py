"""Cross-validation: the folds, the driver, and the calibration.

Design record and the E1 refit measurements: docs/cross-validation.md.

A random fold on spatial data is answered by its neighbours, so the folds
here are built to mimic the prediction task instead: held-out points should
sit as far from the training data as the prediction locations do
(`spatial_k_fold`), a whole drill hole stands or falls together, and the
scores are read on data the model never saw.
"""
import numpy as np
import pandas as pd
import pytest
from scipy import spatial, stats

import geoml


def _clustered_points(seed=0, n_holes=12, per_hole=30, spread=2.0):
    """Tightly clustered samples inside a much wider box -- the drillhole
    geometry that makes random folds lie."""
    rng = np.random.default_rng(seed)
    centers = rng.uniform(10, 90, size=[n_holes, 2])
    xy = (centers[:, None, :]
          + rng.normal(scale=spread, size=[n_holes, per_hole, 2]))
    df = pd.DataFrame(xy.reshape(-1, 2), columns=["X", "Y"])
    points = geoml.data.PointData(df, ["X", "Y"])
    points.add_metadata("hole", np.repeat(np.arange(n_holes), per_hole))
    return points


def _grid():
    return geoml.data.Grid2D(start=[0, 0], n=[50, 50], step=[2, 2])


def _w_of(points, fold, target):
    """The criterion, recomputed independently of the method under test."""
    coords = np.asarray(points.coordinates)
    pooled = np.concatenate([
        spatial.cKDTree(coords[fold != f]).query(
            coords[fold == f], k=1)[0]
        for f in np.unique(fold)])
    return stats.wasserstein_distance(pooled, target)


# --------------------------------------------------------------------------- #
# the folds
# --------------------------------------------------------------------------- #
def test_the_chosen_folds_mimic_the_task_better_than_random_ones():
    points = _clustered_points()
    w, target, pooled = points.spatial_k_fold(_grid(), k=4, seed=0)

    rng = np.random.default_rng(1)
    random_w = [
        _w_of(points, rng.integers(0, 4, points.n_data), target)
        for _ in range(5)]

    assert w < min(random_w)
    assert np.isclose(w, _w_of(points, points.get_metadata("fold"), target))


def test_a_group_stands_or_falls_together():
    points = _clustered_points()
    points.spatial_k_fold(_grid(), k=4, groups="hole")

    fold = points.get_metadata("fold")
    hole = points.get_metadata("hole")
    for h in np.unique(hole):
        assert np.unique(fold[hole == h]).size == 1


def test_the_fold_column_is_written_with_every_fold_present():
    points = _clustered_points()
    points.spatial_k_fold(_grid(), k=4, groups="hole")

    fold = points.get_metadata("fold")
    assert set(np.unique(fold)) == {0, 1, 2, 3}


def test_the_fold_column_takes_the_name_it_is_given():
    points = _clustered_points()
    points.spatial_k_fold(_grid(), k=4, groups="hole", name="cv_scheme")

    assert "cv_scheme" in points.metadata
    assert "fold" not in points.metadata


def test_grouped_folds_are_deterministic():
    a = _clustered_points()
    b = _clustered_points()
    a.spatial_k_fold(_grid(), k=4, groups="hole")
    b.spatial_k_fold(_grid(), k=4, groups="hole")

    assert np.array_equal(a.get_metadata("fold"), b.get_metadata("fold"))


def test_too_few_groups_refuse():
    points = _clustered_points(n_holes=3)
    with pytest.raises(ValueError, match="3 groups"):
        points.spatial_k_fold(_grid(), k=5, groups="hole")


def test_the_match_is_reported_honestly():
    """The returned distances are what the criterion was computed on: the
    target from the prediction grid, the pooled ones from the folds."""
    points = _clustered_points()
    w, target, pooled = points.spatial_k_fold(_grid(), k=4, seed=0)

    assert target.size == _grid().n_data
    assert pooled.size == points.n_data
    assert w >= 0


# --------------------------------------------------------------------------- #
# the driver
# --------------------------------------------------------------------------- #
def _walker_model():
    geoml.set_seed(1234)
    walker, grid = geoml.datasets.walker()
    inducing = geoml.data.Grid2D(start=[1, 1], n=[10, 10], step=[28, 30])
    root = geoml.latent.BasicInput(
        inducing, transform=geoml.transform.Isotropic(50))
    gp = geoml.latent.BasicGP(root, size=1, kernel=geoml.kernels.Gaussian())
    model = geoml.models.VGPNetwork(
        walker, "V", geoml.likelihood.Gaussian(), gp,
        options=geoml.models.GPOptions(verbose=False))
    return model, walker, grid


@pytest.fixture(scope="module")
def walker_cv():
    """A small trained Walker model, spatial folds, and one cross-validation
    run shared by the assertions below."""
    model, walker, grid = _walker_model()
    model.train_full(max_iter=100)
    walker.spatial_k_fold(grid, k=3, seed=0)
    oof, scores = geoml.models.cross_validate(
        model, iterations=30, n_sim=8, n_nodes=8)
    return model, walker, oof, scores


def test_every_location_gets_an_out_of_fold_prediction(walker_cv):
    """The folds partition the data, so after the loop every row holds an
    answer from the one model that never saw it."""
    _, walker, oof, _ = walker_cv
    prediction = np.asarray(oof.variables["V"].prediction.values)
    simulations = np.asarray(oof.variables["V"].simulations)
    assert np.all(np.isfinite(prediction))
    assert np.all(np.isfinite(simulations))
    assert oof.n_data == walker.n_data


def test_the_score_table_covers_every_fold_and_pools_them(walker_cv):
    _, walker, _, scores = walker_cv
    assert set(scores["fold"]) == {0, 1, 2, "all"}
    pooled = scores[scores["fold"] == "all"]
    assert pooled["n"].item() == walker.n_data
    per_fold = scores[scores["fold"] != "all"]
    assert per_fold["n"].sum() == walker.n_data
    assert np.all(np.isfinite(per_fold[
        ["rmse", "mae", "bias", "crps", "goodness"]].to_numpy(dtype=float)))


def test_held_out_scores_are_worse_than_in_sample_ones(walker_cv):
    """The point of the whole exercise: a model scored on its own training
    data flatters itself, and the out-of-fold score should show it."""
    model, walker, _, scores = walker_cv
    samples = model.predict_measurements(walker, n_sim=8, n_nodes=8)["V"]
    y_true, has_value = walker.variables["V"].get_measurements()
    measured = np.asarray(has_value)[:, 0] == 1
    in_sample = geoml.metrics.rmse(
        np.asarray(y_true)[measured, 0], samples[measured, 0, :].mean(axis=1))

    oof_rmse = scores[scores["fold"] == "all"]["rmse"].item()
    assert oof_rmse > in_sample


def test_the_original_model_is_left_untouched(walker_cv):
    """The fold models are copies: nothing here may fix or overwrite the
    parameters of the model handed in."""
    model, _, _, _ = walker_cv
    assert not model.likelihoods[0].parameters["noise"].fixed
    assert not model.latent_network.parameters["alpha_white_0"].fixed


def test_the_fresh_state_trains_a_bias_only_where_the_model_does():
    """A bias a node holds at zero is part of the model being scored; the
    refit used to free it, so a fold scored another model."""
    geoml.set_seed(1234)
    walker, _ = geoml.datasets.walker()
    inducing = geoml.data.Grid2D(start=[1, 1], n=[4, 4], step=[70, 75])
    gp = geoml.latent.BasicGP(geoml.latent.BasicInput(
        inducing, transform=geoml.transform.Isotropic(50)), bias=True)
    model = geoml.models.VGPNetwork(
        walker, "V", geoml.likelihood.Gaussian(), gp,
        options=geoml.models.GPOptions(verbose=False))
    gp.parameters["bias_0"].set_value(1.0)

    geoml.models._fresh_variational_state(model)

    assert not gp.parameters["bias_0"].fixed
    assert np.allclose(np.asarray(gp.parameters["bias_0"].get_value()), 0.0)


def test_the_fresh_state_is_ignorant_and_everything_else_is_frozen():
    model, _, _ = _walker_model()
    trained_noise = np.asarray(
        model.likelihoods[0].parameters["noise"].get_value())

    geoml.models._fresh_variational_state(model)

    gp = model.latent_network
    assert np.abs(np.asarray(
        gp.parameters["alpha_white_0"].get_value())).max() < 0.1
    assert np.allclose(np.asarray(gp.parameters["delta_0"].get_value()), 1.0)
    assert np.allclose(np.asarray(gp.parameters["bias_0"].get_value()), 0.0)

    unfixed = model.get_unfixed_variables()
    assert len(unfixed) == 2  # alpha, delta -- nothing else trains
    assert gp.parameters["bias_0"].fixed
    assert model.likelihoods[0].parameters["noise"].fixed
    assert np.allclose(np.asarray(
        model.likelihoods[0].parameters["noise"].get_value()), trained_noise)


def test_bad_arguments_are_refused_before_any_work(walker_cv):
    model, _, _, _ = walker_cv
    with pytest.raises(ValueError, match="no metadata column"):
        geoml.models.cross_validate(model, folds="nope")
    with pytest.raises(ValueError, match="refit"):
        geoml.models.cross_validate(model, refit="bogus")
    with pytest.raises(ValueError, match="method"):
        geoml.models.cross_validate(model, method="minibatch")


# --------------------------------------------------------------------------- #
# the measurement samples are held whole, so their size is guarded
# --------------------------------------------------------------------------- #
def test_measurement_samples_cost_what_the_shapes_say(walker_cv):
    """The guard's arithmetic, against the array it is guarding: one value
    per realization per noise node per column, in float64."""
    model, walker, _, _ = walker_cv
    samples = model.predict_measurements(walker, n_sim=4, n_nodes=8)["V"]

    assert samples.shape == (walker.n_data, 1, 4 * 8)
    assert samples.nbytes == walker.n_data * 1 * 4 * 8 * 8


def test_a_request_too_large_to_hold_is_refused_before_any_work(walker_cv):
    """It returns the whole answer as one array, so a request for tens of
    gigabytes has to be refused rather than attempted -- the OOM killer
    ends the session instead of raising."""
    model, walker, _, _ = walker_cv

    # 470 rows is small; the node counts are what make it enormous
    huge = int(np.ceil(
        model.options.measurement_limit / (walker.n_data * 8))) + 1
    with pytest.raises(MemoryError, match="past the"):
        model.predict_measurements(walker, n_sim=huge, n_nodes=1)

    # and the message names the knobs that get you under it
    with pytest.raises(MemoryError, match="n_sim or n_nodes"):
        model.predict_measurements(walker, n_sim=1, n_nodes=huge)


def test_the_batches_are_the_whole_answer_in_pieces(walker_cv):
    """`measurement_batches` is what `predict_measurements` assembles, so
    the two must agree row for row -- and the rows it hands over must say
    where they came from."""
    model, walker, _, _ = walker_cv

    whole = model.predict_measurements(walker, n_sim=4, n_nodes=8)["V"]

    seen, pieces = [], []
    for rows, batch in model.measurement_batches(walker, n_sim=4, n_nodes=8):
        seen.append(np.asarray(rows))
        pieces.append(batch["V"])
    streamed = np.concatenate(pieces, axis=0)

    assert np.array_equal(np.concatenate(seen), np.arange(walker.n_data))
    np.testing.assert_array_equal(streamed, whole)


def test_more_than_one_batch_is_actually_produced(walker_cv, monkeypatch):
    """The equivalence above would be vacuous if everything arrived in one
    piece, so the batch size is cut until it does not."""
    model, walker, _, _ = walker_cv
    monkeypatch.setattr(model.options, "prediction_batch_size", 64)

    rows = [np.asarray(r) for r, _ in
            model.measurement_batches(walker, n_sim=2, n_nodes=2)]
    assert len(rows) > 1
    assert sum(r.size for r in rows) == walker.n_data


def test_the_scores_do_not_depend_on_the_batch_size(walker_cv, monkeypatch):
    """The point of the accumulators: sums and a count, never a mean of
    means, so a fold read in many small pieces scores exactly as one read
    in a few large ones.

    The seed is reset before each run because the fold models' fresh
    variational state is drawn from the package RNG, so two consecutive
    runs are otherwise not comparable at all -- which is what this test
    caught first.
    """
    model, walker, _, _ = walker_cv

    geoml.set_seed(4321)
    monkeypatch.setattr(model.options, "prediction_batch_size", 100000)
    _, wide = geoml.models.cross_validate(
        model, iterations=5, n_sim=8, n_nodes=8)

    geoml.set_seed(4321)
    monkeypatch.setattr(model.options, "prediction_batch_size", 37)
    _, narrow = geoml.models.cross_validate(
        model, iterations=5, n_sim=8, n_nodes=8)

    columns = ["rmse", "mae", "bias", "r_squared", "crps", "goodness", "n"]
    np.testing.assert_allclose(
        wide[columns].to_numpy(dtype=float),
        narrow[columns].to_numpy(dtype=float), rtol=1e-12, atol=0.0)


# --------------------------------------------------------------------------- #
# the scores of a prediction onto measurements (GeoScape's item 50)
# --------------------------------------------------------------------------- #
def _scores_by_hand(model, walker, rows):
    samples = model.predict_measurements(walker, n_sim=4, n_nodes=8)["V"]
    y_true, has_value = walker.variables["V"].get_measurements()
    keep = rows & (np.asarray(has_value)[:, 0] == 1)
    truth = np.asarray(y_true)[keep, 0]
    draw = samples[keep, 0, :]
    point = draw.mean(axis=1)
    return dict(n=int(keep.sum()), rmse=geoml.metrics.rmse(truth, point),
                mae=np.mean(np.abs(point - truth)),
                bias=np.mean(point - truth),
                r_squared=geoml.metrics.r_squared(truth, point),
                crps=geoml.metrics.crps(truth, draw))


@pytest.mark.parametrize("where", [None, "mask", "name"])
def test_the_scores_are_those_of_the_whole_samples(walker_cv, where):
    """Streamed and folded a batch at a time, the scores are the ones the
    samples returned whole give, at the locations `where` names."""
    model, walker, _, _ = walker_cv
    rows = np.ones(walker.n_data, dtype=bool)
    if where is not None:
        rows = np.arange(walker.n_data) % 3 == 0
        walker.add_metadata("scored", rows)
    argument = {None: None, "mask": rows, "name": "scored"}[where]
    scores = geoml.models.score_measurements(model, walker, n_sim=4,
                                             n_nodes=8, where=argument)
    assert list(scores.columns) == ["n", "rmse", "mae", "bias", "r_squared",
                                    "crps", "goodness", "variable",
                                    "component"]
    row = scores.iloc[0]
    assert len(scores) == 1 and row["variable"] == "V"
    for key, value in _scores_by_hand(model, walker, rows).items():
        np.testing.assert_allclose(row[key], value, rtol=1e-10)
    assert 0.0 <= row["goodness"] <= 1.0


def test_the_streamed_scores_do_not_depend_on_the_batch_size(
        walker_cv, monkeypatch):
    model, walker, _, _ = walker_cv
    monkeypatch.setattr(model.options, "prediction_batch_size", 100000)
    wide = geoml.models.score_measurements(model, walker, n_sim=4, n_nodes=8)
    monkeypatch.setattr(model.options, "prediction_batch_size", 37)
    narrow = geoml.models.score_measurements(model, walker, n_sim=4,
                                             n_nodes=8)
    columns = ["rmse", "mae", "bias", "r_squared", "crps", "goodness", "n"]
    np.testing.assert_allclose(wide[columns].to_numpy(dtype=float),
                               narrow[columns].to_numpy(dtype=float),
                               rtol=1e-12, atol=0.0)


def test_locations_with_no_measurement_score_nothing(walker_cv):
    model = walker_cv[0]
    target = geoml.data.Grid2D(start=[10, 10], n=[5, 5], step=[20, 20])
    scores = geoml.models.score_measurements(model, target, n_sim=2,
                                             n_nodes=2)
    assert scores.empty and "rmse" in scores.columns


def test_a_request_that_fits_is_left_alone(walker_cv):
    model, walker, _, _ = walker_cv
    just_under = int(
        model.options.measurement_limit / (walker.n_data * 8) * 0.5)
    assert just_under > 1
    samples = model.predict_measurements(walker, n_sim=2, n_nodes=2)
    assert samples["V"].shape == (walker.n_data, 1, 4)


# --------------------------------------------------------------------------- #
# refitting each fold in minibatches
# --------------------------------------------------------------------------- #
def test_the_folds_can_be_refitted_by_svi(walker_cv, monkeypatch):
    """`method="svi"` refits each fold in batches of the size the model's
    own options carry, and answers the same questions the full-batch run
    does: every row predicted out of fold, and the same score table."""
    model, walker, full_oof, full_scores = walker_cv
    # the fixture's model is shared, so the batch size is put back after
    monkeypatch.setattr(model.options, "training_batch_size", 200)

    oof, scores = geoml.models.cross_validate(
        model, method="svi", epochs=3, n_sim=8, n_nodes=8)

    assert np.all(np.isfinite(np.asarray(oof.values("V/prediction"))))
    assert list(scores.columns) == list(full_scores.columns)
    assert set(scores["fold"]) == set(full_scores["fold"])
    assert scores[scores["fold"] == "all"]["n"].item() == walker.n_data
    # a different route to the same kind of answer, not the same numbers
    assert np.all(np.isfinite(scores[
        ["rmse", "mae", "bias", "crps", "goodness"]].to_numpy(dtype=float)))


def test_the_epochs_are_what_svi_counts(walker_cv, monkeypatch):
    """`iterations` counts gradient steps and `epochs` counts passes over
    the data, so the two arguments are separate and only one is read."""
    model, walker, _, _ = walker_cv
    monkeypatch.setattr(model.options, "training_batch_size", 200)

    seen = []
    original = geoml.models.VGPNetwork.train_svi

    def spy(self, epochs=100):
        seen.append(epochs)
        return original(self, epochs=epochs)

    monkeypatch.setattr(geoml.models.VGPNetwork, "train_svi", spy)
    geoml.models.cross_validate(
        model, method="svi", epochs=2, iterations=999, n_sim=4, n_nodes=4)

    # one refit per fold, each given the epochs and not the iterations
    assert seen == [2, 2, 2]


# --------------------------------------------------------------------------- #
# the calibration
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# one fold model for every fold
# --------------------------------------------------------------------------- #

def test_one_fold_model_serves_every_fold(monkeypatch):
    """The fold model is rebuilt from the file once. Every later fold swaps
    its rows in, restores the file's parameters and zeroes the optimizer's
    memory in place, so it starts exactly where a reloaded model would --
    and the training step is traced once for all of them (plus at most the
    relaxed retrace the second row count asks for), which is what keeps a
    run's memory flat: a model rebuilt per fold left 2.6 GB of graph
    machinery behind each time, and TensorFlow never returns it."""
    model, walker, grid = _walker_model()
    model.train_full(max_iter=20)
    walker.spatial_k_fold(grid, k=4, seed=0)
    labels = np.asarray(walker.get_metadata("fold"))
    file_noise = float(np.asarray(
        model.likelihoods[0].parameters["noise"].get_value()).ravel()[0])

    loads = []
    real_load = geoml.persistence.load_model

    def spying_load(path, data=None):
        loaded = real_load(path, data=data)
        loads.append(loaded)
        return loaded
    monkeypatch.setattr(geoml.models._persistence, "load_model", spying_load)

    starts = []
    real_train = geoml.models.VGPNetwork.train_full

    def recording_train(self, max_iter=1000):
        starts.append(dict(
            n_data=self.data.n_data,
            noise=float(np.asarray(
                self.likelihoods[0].parameters["noise"].get_value()).ravel()[0]),
            optimizer=max([float(np.abs(v.numpy()).max())
                           for v in self.optimizer.variables] or [0.0]),
            traces=0 if self._step is None
            else self._step[3].experimental_get_tracing_count()))
        real_train(self, max_iter=max_iter)
    monkeypatch.setattr(geoml.models.VGPNetwork, "train_full", recording_train)

    # refit="all" trains the noise too, so the restore is observable
    geoml.models.cross_validate(model, refit="all", iterations=10,
                                n_sim=4, n_nodes=4)

    assert len(loads) == 1
    assert [s["n_data"] for s in starts] == \
        [int((labels != f).sum()) for f in np.unique(labels)]
    assert all(np.isclose(s["noise"], file_noise) for s in starts)
    assert all(s["optimizer"] == 0.0 for s in starts)
    # fold 1 traces the step (twice: TensorFlow traces a function that
    # creates variables -- the optimizer's slots -- once more); the first
    # fold with a different row count adds one relaxed trace, and every
    # later one, whatever its count, rides that -- never one per fold
    step = loads[0]._step[3]
    assert starts[1]["traces"] <= 2
    assert step.experimental_get_tracing_count() <= 3


def test_the_leaves_refit_frees_only_the_terminal_gp_nodes():
    """`refit="leaves"` re-initializes the GP nearest each likelihood -- found
    from the leaf down through operation nodes, here a `Linear` over the
    GP -- and leaves the interior, a `GPWalk`'s field, exactly as trained
    and fixed."""
    geoml.set_seed(1234)
    walker, grid = geoml.datasets.walker()
    root = geoml.latent.BasicInput(
        geoml.data.inducing.from_kmeans(walker, 30, seed=0),
        transform=geoml.transform.Isotropic(50))
    field = geoml.latent.BasicGP(root, size=2)
    walked = geoml.latent.GPWalk(field, n_steps=3)
    gp = geoml.latent.BasicGP(walked, size=1)
    leaf = geoml.latent.Linear(gp, size=1)
    model = geoml.models.VGPNetwork(
        walker, "V", geoml.likelihood.Gaussian(), leaf,
        options=geoml.models.GPOptions(verbose=False, training_samples=4))
    model.train_full(max_iter=5)

    terminal = geoml.models._terminal_gp_nodes(model)
    assert len(terminal) == 1 and terminal[0] is gp

    before = np.asarray(field.parameters["alpha_white_0"].get_value()).copy()
    geoml.models._fresh_variational_state(model, nodes=terminal)

    assert np.array_equal(
        np.asarray(field.parameters["alpha_white_0"].get_value()), before)
    assert field.parameters["alpha_white_0"].fixed
    assert np.abs(np.asarray(gp.parameters["alpha_white_0"].get_value())).max() < 0.1
    assert not gp.parameters["alpha_white_0"].fixed
    assert leaf.parameters["weights"].fixed if "weights" in leaf.parameters \
        else all(p.fixed for p in leaf.parameters.values())


def test_the_leaves_refit_frees_a_gradient_constrained_root():
    """A `GradientConstrainedInput` is a root conditioned on directions of
    its own: read straight by a likelihood it is the terminal node, and the
    leaves refit forgets its state rather than keeping what it learned from
    the held-out rows."""
    geoml.set_seed(1234)
    point, dirs, _ = geoml.datasets.example_fold()
    ip = geoml.data.Grid2D(start=[10, 10], n=[5, 5], step=[18, 18])
    covariance = geoml.kernels.Covariance(
        geoml.kernels.Gaussian(), geoml.transform.Isotropic(30))
    root = geoml.latent.GradientConstrainedInput(ip, dirs, covariance, size=1)
    model = geoml.models.VGPNetwork(
        point, "rock_num", geoml.likelihood.Gaussian(), root,
        options=geoml.models.GPOptions(verbose=False, training_samples=4))
    model.train_full(max_iter=5)

    terminal = geoml.models._terminal_gp_nodes(model)
    assert len(terminal) == 1 and terminal[0] is root

    trained = np.asarray(root.parameters["alpha_white_0"].get_value()).copy()
    geoml.models._fresh_variational_state(model, nodes=terminal)
    fresh = np.asarray(root.parameters["alpha_white_0"].get_value())

    assert not np.array_equal(fresh, trained)
    assert np.abs(fresh).max() < 0.1
    assert not root.parameters["alpha_white_0"].fixed


def test_the_leaves_refit_runs_and_the_bad_spelling_is_refused(walker_cv):
    model, walker, _, _ = walker_cv
    oof, scores = geoml.models.cross_validate(
        model, refit="leaves", iterations=5, n_sim=4, n_nodes=4)
    assert set(scores["fold"]) == set(walker.get_metadata("fold")) | {"all"}
    with pytest.raises(ValueError, match="refit"):
        geoml.models.cross_validate(model, refit="leafs")


def test_set_data_refuses_a_container_of_another_dimension():
    model, walker, _ = _walker_model()
    frame = walker.as_data_frame()[["X", "Y"]]
    frame["Z"] = 0.0
    other = geoml.data.PointData(frame, ["X", "Y", "Z"])
    other.add_continuous_variable("V", np.zeros(other.n_data))
    with pytest.raises(ValueError, match="dimensions"):
        model._set_data(other)


def _pit_of(truth, samples):
    return (samples < truth[:, None]).mean(axis=1) \
        + 0.5 * (samples == truth[:, None]).mean(axis=1)


def test_conformal_repairs_a_planted_overconfidence():
    """Intervals narrower than they should be, told to cut wider -- and the
    repaired coverage lands on the nominal on data the calibration never
    saw. The plant is bounded by what samples can express: an interval cut
    from an ensemble can never reach past the ensemble's own range, so a far
    harsher overconfidence saturates at `nominal == 1` instead of repairing.
    """
    rng = np.random.default_rng(7)
    truth = rng.normal(size=2000)
    narrow = rng.normal(size=(2000, 1000)) * 0.7

    calibration = geoml.models.ConformalCalibration(
        _pit_of(truth[:1000], narrow[:1000]))
    assert calibration.nominal(0.9) > 0.95

    lower, upper = calibration.interval(narrow[1000:], coverage=0.9)
    covered = np.mean((truth[1000:] >= lower) & (truth[1000:] <= upper))
    assert covered == pytest.approx(0.9, abs=0.03)


def test_conformal_narrows_a_planted_hedge():
    rng = np.random.default_rng(8)
    truth = rng.normal(size=2000)
    wide = rng.normal(size=(2000, 400)) * 3.0

    calibration = geoml.models.ConformalCalibration(
        _pit_of(truth[:1000], wide[:1000]))
    assert calibration.nominal(0.9) < 0.6

    lower, upper = calibration.interval(wide[1000:], coverage=0.9)
    covered = np.mean((truth[1000:] >= lower) & (truth[1000:] <= upper))
    assert covered == pytest.approx(0.9, abs=0.03)


def test_a_calibrated_forecast_is_left_almost_alone():
    rng = np.random.default_rng(9)
    truth = rng.normal(size=3000)
    honest = rng.normal(size=(3000, 400))

    calibration = geoml.models.ConformalCalibration(_pit_of(truth, honest))
    assert calibration.nominal(0.9) == pytest.approx(0.9, abs=0.05)
    assert calibration.nominal(0.5) == pytest.approx(0.5, abs=0.05)


def test_the_map_is_monotone_and_saturates():
    rng = np.random.default_rng(10)
    truth = rng.normal(size=500)
    samples = rng.normal(size=(500, 200))
    calibration = geoml.models.ConformalCalibration(_pit_of(truth, samples))

    levels = [calibration.nominal(q) for q in (0.3, 0.6, 0.9, 0.999)]
    assert all(a <= b for a, b in zip(levels, levels[1:]))
    assert calibration.nominal(0.9999) == 1.0


def test_cross_validate_leaves_the_pits_behind(walker_cv):
    """The OOF container carries the column `conformalize` reads, filled at
    every measured location."""
    _, _, oof, _ = walker_cv
    pit = oof.get_metadata("pit_V")
    assert np.all(np.isfinite(pit))
    assert np.all((pit >= 0) & (pit <= 1))

    calibration = geoml.models.conformalize(oof, "V")
    assert 0 < calibration.nominal(0.9) <= 1.0


def test_the_out_of_fold_container_saves_and_opens_whole(walker_cv, tmp_path):
    """A cross-validation is a result like any other: the container goes to
    a store and comes back with the predictions, the realizations, the fold
    labels and the PITs, and `conformalize` reads it as it read the
    original."""
    _, _, oof, _ = walker_cv
    path = str(tmp_path / "oof.zarr")
    oof.to_zarr(path)
    back = geoml.data.PointData.open(path)

    for attribute in ("prediction", "noise_variance"):
        np.testing.assert_array_equal(
            np.asarray(getattr(back.variables["V"], attribute).values),
            np.asarray(getattr(oof.variables["V"], attribute).values))
    np.testing.assert_array_equal(np.asarray(back.variables["V"].simulations),
                                  np.asarray(oof.variables["V"].simulations))
    for column in ("fold", "pit_V"):
        np.testing.assert_array_equal(back.get_metadata(column),
                                      oof.get_metadata(column))
    assert geoml.models.conformalize(back, "V").nominal(0.9) \
        == geoml.models.conformalize(oof, "V").nominal(0.9)


def test_a_reopened_model_cross_validates_as_the_original_does(
        walker_cv, tmp_path):
    """GeoScape's case: the fitted model saved, reopened in another process
    with its data read lazily from the store, and cross-validated there.
    The out-of-fold container is made by masking the data, and a mask of
    rows on a Zarr-backed store was refused (`VindexInvalidSelectionError`)
    until 0.8.3. The fresh variational state is drawn from the package
    generator, so both runs are seeded to the same number first; then they
    agree to the bit."""
    model = walker_cv[0]
    path = tmp_path / "model"
    model.save(str(path))
    reopened = geoml.models.VGPNetwork.open(str(path))
    runs = []
    for fitted in (model, reopened):
        geoml.set_seed(7)
        runs.append(geoml.models.cross_validate(
            fitted, iterations=30, n_sim=8, n_nodes=8))
    (oof, scores), (again, again_scores) = runs
    assert again.n_data == oof.n_data
    np.testing.assert_array_equal(
        again_scores.select_dtypes("number").to_numpy(dtype=float),
        scores.select_dtypes("number").to_numpy(dtype=float))


def test_conformalize_names_the_missing_column(walker_cv):
    _, _, oof, _ = walker_cv
    with pytest.raises(ValueError, match="no metadata column"):
        geoml.models.conformalize(oof, "V", component="nope")


@pytest.mark.parametrize("offset", [0.0, 2.8e6])
def test_r_squared_pools_batches_and_folds_exactly(offset):
    """The truth's spread is pooled by Chan's rule, so batches of any size
    and folds merged into the pooled row give the r-squared of all the
    measurements at once -- at mine coordinates too, where a raw sum of
    squares would have lost its digits."""
    rng = np.random.default_rng(6)
    truth = offset + rng.normal(size=500)
    draw = truth[:, None] + rng.normal(scale=0.4, size=[500, 6])
    point = draw.mean(axis=1)

    pooled = geoml.models._fresh_scores()
    for start, stop in [(0, 7), (7, 180), (180, 181), (181, 500)]:
        fold = geoml.models._fresh_scores()
        for a, b in [(start, (start + stop) // 2), ((start + stop) // 2, stop)]:
            if b > a:
                geoml.models._accumulate(fold, truth[a:b], draw[a:b])
        geoml.models._merge(pooled, fold)
    scores = geoml.models._scores_from(pooled)
    np.testing.assert_allclose(
        scores["r_squared"], geoml.metrics.r_squared(truth, point),
        rtol=1e-9)
