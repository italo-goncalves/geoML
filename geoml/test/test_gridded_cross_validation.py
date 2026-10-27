"""`cross_validate` on a `GriddedVGP`, and the measurement samples it is
scored on.

A fold is the model rebuilt on the fold's rows at the fitted
hyperparameters, its sites refitted from their start: the out-of-fold
prediction against a model built from scratch on each fold's rows, under
a Gaussian likelihood (closed, no sites) and a Student's t (sites refitted
by an E-step); every row predicted out of fold and the scores tabulated;
the arguments that do not apply refused; the sites restarted in their
place in the parameter list when the rows are swapped; and the
measurement samples independent of the batching, carrying the noise.
"""
import numpy as np
import pytest

import geoml
import geoml.gridded as gridded

EXTENT = [[0.0, 0.0], [10.0, 10.0]]


def _data(n=120, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 10.0, (n, 2))
    y = np.sin(x[:, 0] / 1.5) + 0.5 * np.cos(x[:, 1] / 2.0) \
        + 0.2 * rng.standard_normal(n)
    data = geoml.data.PointData.from_array(x)
    data.add_continuous_variable("V", y)
    data.add_metadata("fold", np.arange(n) % 3)
    return data


def _likelihood(kind):
    if kind == "gaussian":
        likelihood = geoml.likelihood.Gaussian(geoml.warping.Identity(1))
        likelihood.parameters["noise"].set_value(np.full([1, 1, 1], 0.04))
    else:
        likelihood = geoml.likelihood.StudentT(geoml.warping.Identity(1))
        likelihood.parameters["scale"].set_value(np.full([1, 1, 1], 0.2))
    return likelihood


def _model(data, kind):
    geoml.set_seed(5)
    # the grid fixed, so that a model built on a fold's rows has the full
    # model's grid
    node = gridded.GP(gridded.Coordinates([0.5, 0.5], extent=EXTENT),
                      kernel=geoml.kernels.Matern32())
    model = gridded.GriddedVGP(data, {"V": _likelihood(kind)}, node,
                               options=geoml.models._ModelOptions(
                                   verbose=False))
    node.parameters["ranges"].set_value([4.0, 4.0])
    if not model._closed:
        model.e_step()
    return model


def _from_scratch(model, data, kind):
    # a model built on `data` with `model`'s hyperparameters, its sites from
    # their start
    fresh = _model(data, kind)
    sites = [fresh.parameters.get(n) for n in ("site_location",
                                               "site_precision")]
    for p, q in zip(fresh._all_parameters, model._all_parameters):
        if not any(p is s for s in sites):
            p.set_value(np.array(q.get_value()))
    if not fresh._closed:
        fresh.e_step(refresh=False)
    return fresh


@pytest.mark.parametrize("kind", ["gaussian", "student"])
def test_a_fold_is_the_model_built_on_its_rows(kind):
    data = _data()
    model = _model(data, kind)
    oof, scores = geoml.models.cross_validate(model, n_sim=8)
    labels = np.asarray(data.get_metadata("fold"))
    mean = np.asarray(oof.variables["V"].latent_mean.values, float)
    assert np.all(np.isfinite(mean))
    for fold in range(3):
        held = labels == fold
        fresh = _from_scratch(model, data[~held], kind)
        target = data[held]
        fresh.predict(target, n_sim=8)
        np.testing.assert_allclose(
            mean[held],
            np.asarray(target.variables["V"].latent_mean.values, float),
            atol=1e-5)
    assert list(scores["fold"]) == [0, 1, 2, "all"]
    pooled = scores[scores["fold"] == "all"].iloc[0]
    assert pooled["n"] == data.n_data and 0.0 < pooled["rmse"] < 1.0
    assert np.all(np.isfinite(np.asarray(oof.get_metadata("pit_V"))))


def test_the_arguments_that_do_not_apply_are_refused():
    model = _model(_data(n=60), "gaussian")
    for keywords in (dict(refit="all"), dict(method="svi"),
                     dict(iterations=10), dict(epochs=5)):
        with pytest.raises(ValueError):
            geoml.models.cross_validate(model, **keywords)


def test_swapping_the_rows_restarts_the_sites_in_their_place():
    data = _data()
    model = _model(data, "student")
    names = [type(p).__name__ for p in model._all_parameters]
    at = [i for i, p in enumerate(model._all_parameters)
          if p is model.parameters["site_location"]]
    fold = data[np.asarray(data.get_metadata("fold")) != 0]
    model._set_data(fold)
    site = model.parameters["site_location"]
    assert site.shape == (fold.n_data,)
    np.testing.assert_array_equal(np.asarray(site.get_value()), 0.0)
    # a save stores the parameters by registration order
    assert [type(p).__name__ for p in model._all_parameters] == names
    assert model._all_parameters[at[0]] is site
    assert id(site) in model._param_ids
    model.e_step(refresh=False)
    target = _data(n=20, seed=3)
    model.predict(target, n_sim=4)
    assert np.all(np.isfinite(np.asarray(
        target.variables["V"].latent_mean.values, float)))


def test_the_measurement_samples_do_not_depend_on_the_batching():
    model = _model(_data(), "gaussian")
    target = _data(n=30, seed=4)
    (all_rows, whole), = list(model.measurement_batches(target, n_sim=6,
                                                         n_nodes=4))
    model.options.prediction_batch_size = 7
    parts = list(model.measurement_batches(target, n_sim=6, n_nodes=4))
    assert len(parts) > 1
    rows = np.concatenate([r for r, _ in parts])
    samples = np.concatenate([s["V"] for _, s in parts])
    np.testing.assert_array_equal(rows, all_rows)
    # the same draws; the latent reading is float32, rounded differently
    # by a batch of another shape
    np.testing.assert_allclose(samples, whole["V"], atol=1e-5)
    assert samples.shape == (30, 1, 24)
    # the noise (0.04) rides on the latent spread: on average over the
    # locations a measurement scatters by about that much more than the
    # ground
    target_ground = _data(n=30, seed=4)
    model.predict(target_ground, n_sim=6)
    ground = np.asarray(target_ground.variables["V"].latent_variance.values,
                        float)
    assert np.mean(samples.var(axis=2)[:, 0]) - np.mean(ground) > 0.02
