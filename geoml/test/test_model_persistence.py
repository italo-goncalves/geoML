"""Saving and loading trained models.

A saved model must come back complete: same structure, same trained parameters,
same variables and variable types, so that it predicts exactly as it did before
and can be trained further. The structure is rebuilt by replaying the
constructor calls recorded by ``Parametric``, so the tests below check the
things that replay can get wrong -- shared objects, post-construction state
(fixed flags, limits) and the training data itself.
"""
import os

import numpy as np
import pandas as pd
import pytest

import geoml
import geoml.persistence as persistence


COLS = ["X", "Y"]


def _points(n=40, seed=1234):
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0, 100, (n, 2))
    point = geoml.data.PointData(pd.DataFrame(coords, columns=COLS), COLS)
    point.add_continuous_variable("v", np.sin(coords[:, 0] / 25.0))
    return point, coords


def _inducing(n=6, seed=99):
    rng = np.random.default_rng(seed)
    return geoml.data.PointData(
        pd.DataFrame(rng.uniform(0, 100, (n, 2)), columns=COLS), COLS)


def _model(point=None, max_iter=5, seed=1234):
    """A small trained continuous model."""
    import tensorflow as tf
    geoml.set_seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    if point is None:
        point, _ = _points()
    root = geoml.latent.BasicInput(
        _inducing(), transform=geoml.transform.Isotropic(40))
    gp = geoml.latent.BasicGP(root, size=1, kernel=geoml.kernels.Gaussian())
    options = geoml.models.GPOptions(
        verbose=False, training_samples=8)
    model = geoml.models.VGPNetwork(
        point, "v", geoml.likelihood.Gaussian(), gp, options=options)
    model.train_full(max_iter=max_iter)
    return model


def _grid():
    return geoml.data.Grid2D(start=[0, 0], n=[8, 8], step=[10, 10])


def _predict(model, n_sim=3):
    grid = _grid()
    model.predict(grid, n_sim=n_sim)
    return np.asarray(grid.variables["v"].latent_mean.values), grid


# --------------------------------------------------------------------------- #
# round trip
# --------------------------------------------------------------------------- #
def test_loaded_model_predicts_identically(tmp_path):
    model = _model()
    before, _ = _predict(model)

    path = str(tmp_path / "model.zarr")
    model.save(path)
    loaded = geoml.models.VGPNetwork.open(path)

    assert type(loaded) is geoml.models.VGPNetwork
    after, _ = _predict(loaded)
    assert np.allclose(before, after)


def test_parameters_and_structure_survive(tmp_path):
    model = _model()
    path = str(tmp_path / "model.zarr")
    model.save(path)
    loaded = geoml.models.VGPNetwork.open(path)

    assert len(loaded.all_parameters) == len(model.all_parameters)
    for saved, restored in zip(model.all_parameters, loaded.all_parameters):
        assert np.allclose(saved.variable.numpy(), restored.variable.numpy())
        assert np.allclose(saved.min_transformed.numpy(),
                           restored.min_transformed.numpy())
        assert np.allclose(saved.max_transformed.numpy(),
                           restored.max_transformed.numpy())

    assert loaded.training_log == model.training_log
    assert loaded.options.seed == model.options.seed
    assert loaded.options.training_samples == model.options.training_samples


def test_training_data_comes_back(tmp_path):
    model = _model()
    coords = np.asarray(model.data.coordinates)
    path = str(tmp_path / "model.zarr")
    model.save(path)
    loaded = geoml.models.VGPNetwork.open(path)

    assert loaded.data.n_data == model.data.n_data
    assert np.allclose(np.asarray(loaded.data.coordinates), coords)
    assert np.allclose(loaded.y, model.y)


# --------------------------------------------------------------------------- #
# variable types
# --------------------------------------------------------------------------- #
def test_loaded_model_remembers_variable_types(tmp_path):
    """A reloaded model must create the right variable on a new container."""
    import tensorflow as tf
    geoml.set_seed(1234)
    np.random.seed(1234)
    tf.random.set_seed(1234)

    rng = np.random.default_rng(5)
    coords = rng.uniform(0, 100, (40, 2))
    point = geoml.data.PointData(pd.DataFrame(coords, columns=COLS), COLS)
    point.add_binary_variable(
        "b", labels=("waste", "ore"),
        measurements=np.where(coords[:, 0] > 50, "ore", "waste"))

    root = geoml.latent.BasicInput(
        _inducing(), transform=geoml.transform.Isotropic(40))
    gp = geoml.latent.BasicGP(root, size=1, kernel=geoml.kernels.Gaussian())
    options = geoml.models.GPOptions(
        verbose=False, training_samples=8)
    model = geoml.models.VGPNetwork(
        point, "b", geoml.likelihood.Bernoulli(), gp, options=options)
    model.train_full(max_iter=3)

    grid = _grid()
    model.predict(grid, n_sim=2)
    before = np.asarray(grid.variables["b"].probability.values).copy()

    path = str(tmp_path / "model.zarr")
    model.save(path)
    loaded = geoml.models.VGPNetwork.open(path)

    assert loaded.variables == ["b"]
    assert type(loaded.likelihoods[0]) is geoml.likelihood.Bernoulli
    assert type(loaded.data.variables["b"]) is geoml.data.BinaryVariable
    assert list(loaded.data.variables["b"].labels) == ["waste", "ore"]

    # it builds that variable on a container that has never seen it
    new_grid = _grid()
    loaded.predict(new_grid, n_sim=2)
    created = new_grid.variables["b"]
    assert type(created) is geoml.data.BinaryVariable
    assert list(created.labels) == ["waste", "ore"]
    assert np.allclose(before, np.asarray(created.probability.values))


def test_categorical_variable_definition_survives(tmp_path):
    """Labels and components of a rock type must come back with the model."""
    import tensorflow as tf
    geoml.set_seed(1234)
    np.random.seed(1234)
    tf.random.set_seed(1234)

    rng = np.random.default_rng(5)
    coords = rng.uniform(0, 100, (40, 2))
    labels = ("granite", "basalt", "shale")
    rock = np.array([labels[i % 3] for i in range(40)])

    point = geoml.data.PointData(pd.DataFrame(coords, columns=COLS), COLS)
    point.add_rock_type_variable("rt", labels=labels, measurements_a=rock)

    root = geoml.latent.BasicInput(
        _inducing(), transform=geoml.transform.Isotropic(40))
    gp = geoml.latent.BasicGP(root, size=len(labels),
                              kernel=geoml.kernels.Gaussian())
    options = geoml.models.GPOptions(
        verbose=False, training_samples=8)
    model = geoml.models.VGPNetwork(
        point, "rt",
        geoml.likelihood.CategoricalGaussianIndicator(len(labels)),
        gp, options=options)
    model.train_full(max_iter=3)

    path = str(tmp_path / "model.zarr")
    model.save(path)
    loaded = geoml.models.VGPNetwork.open(path)

    assert type(loaded.likelihoods[0]) is \
        geoml.likelihood.CategoricalGaussianIndicator
    restored = loaded.data.variables["rt"]
    assert type(restored) is geoml.data.RockTypeVariable
    assert list(restored.labels) == list(labels)
    assert list(restored.components.keys()) == list(labels)

    grid = _grid()
    loaded.predict(grid, n_sim=2)
    created = grid.variables["rt"]
    assert type(created) is geoml.data.RockTypeVariable
    assert list(created.labels) == list(labels)
    probabilities = np.stack(
        [np.asarray(created.components[lb].probability.values)
         for lb in labels], axis=1)
    assert np.all(np.isfinite(probabilities))
    assert np.allclose(probabilities.sum(axis=1), 1.0)


# --------------------------------------------------------------------------- #
# things replaying constructors can get wrong
# --------------------------------------------------------------------------- #
def test_shared_nodes_are_not_duplicated(tmp_path):
    """A node feeding two children must stay one object after loading.

    Parameters are matched by position in a flat list, so duplicating a shared
    object would shift every position after it.
    """
    import tensorflow as tf
    geoml.set_seed(1234)
    np.random.seed(1234)
    tf.random.set_seed(1234)

    point, _ = _points()
    transform = geoml.transform.Isotropic(40)
    root = geoml.latent.BasicInput(_inducing(), transform=transform)
    gp_a = geoml.latent.BasicGP(root, size=1, kernel=geoml.kernels.Gaussian())
    gp_b = geoml.latent.BasicGP(root, size=1, kernel=geoml.kernels.Matern52())
    network = geoml.latent.Add(gp_a, gp_b)
    options = geoml.models.GPOptions(
        verbose=False, training_samples=8)
    model = geoml.models.VGPNetwork(
        point, "v", geoml.likelihood.Gaussian(), network, options=options)
    model.train_full(max_iter=3)

    before, _ = _predict(model)
    path = str(tmp_path / "model.zarr")
    model.save(path)
    loaded = geoml.models.VGPNetwork.open(path)

    left, right = loaded.latent_network.parents
    assert left.parent is right.parent          # the shared root
    assert len(loaded.all_parameters) == len(model.all_parameters)
    assert np.allclose(before, _predict(loaded)[0])


def test_fixed_flags_and_limits_survive(tmp_path):
    """Both can be changed after construction, so rebuilding cannot infer them."""
    model = _model()
    parameter = model.latent_network.parameters["ranges"]
    parameter.set_limits(min_val=np.full(parameter.shape, 0.5),
                         max_val=np.full(parameter.shape, 123.0))
    parameter.set_value(np.full(parameter.shape, 50.0))
    parameter.fix()

    path = str(tmp_path / "model.zarr")
    model.save(path)
    loaded = geoml.models.VGPNetwork.open(path)

    restored = loaded.latent_network.parameters["ranges"]
    assert restored.fixed
    assert np.allclose(restored.get_value().numpy(),
                       parameter.get_value().numpy())
    assert np.allclose(restored.max_transformed.numpy(),
                       parameter.max_transformed.numpy())
    assert len(loaded.get_unfixed_variables()) == \
        len(model.get_unfixed_variables())


def test_fix_transform_flag_survives(tmp_path):
    """`BasicInput(fix_transform=True)` fixes parameters inside the transform."""
    import tensorflow as tf
    geoml.set_seed(1234)
    np.random.seed(1234)
    tf.random.set_seed(1234)

    point, _ = _points()
    root = geoml.latent.BasicInput(
        _inducing(), transform=geoml.transform.Isotropic(40),
        fix_transform=True)
    gp = geoml.latent.BasicGP(root, size=1, kernel=geoml.kernels.Gaussian())
    options = geoml.models.GPOptions(verbose=False, training_samples=8)
    model = geoml.models.VGPNetwork(
        point, "v", geoml.likelihood.Gaussian(), gp, options=options)

    path = str(tmp_path / "model.zarr")
    model.save(path)
    loaded = geoml.models.VGPNetwork.open(path)

    assert all(p.fixed for p in loaded.latent_network.parent.transform
               .all_parameters)
    assert len(loaded.get_unfixed_variables()) == \
        len(model.get_unfixed_variables())


# --------------------------------------------------------------------------- #
# using the loaded model
# --------------------------------------------------------------------------- #
def test_loaded_model_can_be_trained_further(tmp_path):
    model = _model(max_iter=5)
    path = str(tmp_path / "model.zarr")
    model.save(path)

    loaded = geoml.models.VGPNetwork.open(path)
    before = loaded.latent_network.parameters["ranges"].get_value().numpy()
    loaded.train_full(max_iter=5)

    # training continues the restored log instead of starting a new one
    assert len(loaded.training_log) == 10
    assert loaded.training_log[:5] == model.training_log
    assert np.all(np.isfinite(loaded.training_log))
    after = loaded.latent_network.parameters["ranges"].get_value().numpy()
    assert not np.allclose(before, after)      # training actually moved it


def test_load_around_new_data(tmp_path):
    model = _model()
    path = str(tmp_path / "model.zarr")
    model.save(path)

    rng = np.random.default_rng(77)
    coords = rng.uniform(0, 100, (25, 2))
    new_point = geoml.data.PointData(
        pd.DataFrame(coords, columns=COLS), COLS)
    new_point.add_continuous_variable("v", np.cos(coords[:, 1] / 20.0))

    loaded = geoml.models.VGPNetwork.open(path, data=new_point)
    assert loaded.data is new_point
    assert loaded.data.n_data == 25

    # the trained parameters are the starting point, and training works
    saved_range = model.latent_network.parameters["ranges"].get_value()
    loaded_range = loaded.latent_network.parameters["ranges"].get_value()
    assert np.allclose(saved_range.numpy(), loaded_range.numpy())

    loaded.train_full(max_iter=3)
    assert np.all(np.isfinite(loaded.training_log))


def test_saving_twice_overwrites(tmp_path):
    model = _model()
    path = str(tmp_path / "model.zarr")
    model.save(path)
    model.save(path)

    loaded = geoml.models.VGPNetwork.open(path)
    assert len(loaded.all_parameters) == len(model.all_parameters)


def test_a_transform_without_an_initializer_of_its_own_saves(tmp_path):
    """`Identity` and `Periodic` declare no `__init__`, nor does their
    base, so they recorded no arguments, and a model handed one could not
    be saved."""
    assert geoml.transform.Identity()._init_args == ()
    assert geoml.transform.Periodic()._init_args == ()

    point, _ = _points()
    root = geoml.latent.BasicInput(
        _inducing(), transform=geoml.transform.ChainedTransform(
            geoml.transform.Identity(), geoml.transform.Isotropic(40)))
    model = geoml.models.VGPNetwork(
        point, "v", geoml.likelihood.Gaussian(),
        geoml.latent.BasicGP(root, size=1),
        options=geoml.models.GPOptions(verbose=False, training_samples=8))
    path = str(tmp_path / "model.zarr")
    model.save(path)

    before, _ = _predict(model)
    after, _ = _predict(geoml.models.VGPNetwork.open(path))
    np.testing.assert_allclose(after, before)


def test_an_input_left_without_a_transform_gets_its_own_identity():
    """One built per input, where one built at import used to serve them
    all."""
    first = geoml.latent.BasicInput(_inducing())
    second = geoml.latent.BasicInput(_inducing())
    assert isinstance(first.transform, geoml.transform.Identity)
    assert first.transform is not second.transform
    assert "transform" not in first._init_kwargs


def test_saving_keeps_the_attributes_other_programs_wrote(tmp_path):
    import zarr
    model = _model()
    path = str(tmp_path / "model.zarr")
    model.save(path)
    zarr.open_group(path, mode="r+").attrs["geoscape/hash"] = "abc123"
    model.save(path)
    assert dict(zarr.open_group(path, mode="r").attrs)["geoscape/hash"] \
        == "abc123"


def test_a_loaded_model_is_never_saved_over_its_own_store(tmp_path):
    """A loaded model reads its training data from the store it came from,
    so saving it back there emptied the store before copying that data.
    Refused, and the store still opens with the data it had."""
    path = str(tmp_path / "model.zarr")
    _model().save(path)
    loaded = geoml.models.VGPNetwork.open(path)
    measured = np.asarray(loaded.data.variables["v"].measurements.values).copy()

    with pytest.raises(ValueError, match="reads its arrays"):
        loaded.save(path)

    again = geoml.models.VGPNetwork.open(path)
    np.testing.assert_array_equal(
        np.asarray(again.data.variables["v"].measurements.values), measured)
    loaded.save(str(tmp_path / "elsewhere.zarr"))


# --------------------------------------------------------------------------- #
# failure modes
# --------------------------------------------------------------------------- #
def test_only_geoml_classes_are_rebuilt():
    with pytest.raises(persistence.ModelFormatError):
        persistence._resolve("os.system")


def test_opening_something_else(tmp_path):
    point, _ = _points()
    path = str(tmp_path / "container.zarr")
    point.to_zarr(path)

    with pytest.raises(persistence.ModelFormatError):
        geoml.models.VGPNetwork.open(path)


def test_new_data_must_have_the_variables(tmp_path):
    model = _model()
    path = str(tmp_path / "model.zarr")
    model.save(path)

    rng = np.random.default_rng(3)
    empty = geoml.data.PointData(
        pd.DataFrame(rng.uniform(0, 100, (10, 2)), columns=COLS), COLS)

    with pytest.raises(KeyError):
        geoml.models.VGPNetwork.open(path, data=empty)


def test_the_tree_is_registered_before_the_likelihoods():
    """The file stores parameters by position in `all_parameters`, which
    is registration order, so the order is part of the save format: the
    tree's parameters first, then each likelihood's, as every model saved
    since the first release. The leaves refactor briefly registered the
    likelihoods first, and every older save refused to open with a shape
    mismatch at the first slot."""
    geoml.set_seed(1)
    point, coords = _points()
    point.add_continuous_variable("w", np.cos(coords[:, 1] / 25.0))
    root = geoml.latent.BasicInput(
        _inducing(), transform=geoml.transform.Isotropic(40))
    leaves = [geoml.latent.BasicGP(root, size=1),
              geoml.latent.BasicGP(root, size=1)]
    likelihoods = [geoml.likelihood.Gaussian(), geoml.likelihood.Gaussian()]
    model = geoml.models.VGPNetwork(point, ["v", "w"], likelihoods, leaves)

    expected = []
    for parametric in leaves + likelihoods:
        for parameter in parametric.all_parameters:
            if not any(parameter is seen for seen in expected):
                expected.append(parameter)
    assert len(model.all_parameters) == len(expected)
    assert all(a is b for a, b in zip(model.all_parameters, expected))


# --------------------------------------------------------------------------- #
# state a warping keeps outside its parameters
# --------------------------------------------------------------------------- #
def _vector_values(n=60, seed=7):
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0, 100, (n, 2))
    values = np.stack([np.sin(coords[:, 0] / 25), np.cos(coords[:, 1] / 30),
                       coords[:, 0] / 100], axis=1) + rng.normal(
        scale=0.05, size=[n, 3])
    # a few gross outliers, so that FastMCD's starting subsets matter
    values[:6] += rng.normal(scale=3.0, size=[6, 3])
    return coords, values


def _vector_points(n=60, seed=7):
    coords, values = _vector_values(n, seed)
    point = geoml.data.PointData(pd.DataFrame(coords, columns=COLS), COLS)
    point.add_vector_variable("w", ["a", "b", "c"], values)
    return point


def _robust_model(point=None):
    geoml.set_seed(1234)
    point = _vector_points() if point is None else point
    root = geoml.latent.BasicInput(
        _inducing(), transform=geoml.transform.Isotropic(40))
    gp = geoml.latent.BasicGP(root, size=3, kernel=geoml.kernels.Gaussian())
    warping = geoml.warping.ChainedWarping(
        geoml.warping.RobustPCA(3, support_fraction=0.5),
        geoml.warping.ZScore(3))
    model = geoml.models.VGPNetwork(
        point, "w", geoml.likelihood.Gaussian(warping), gp,
        options=geoml.models.GPOptions(verbose=False, training_samples=8))
    model.train_full(max_iter=3)
    return model


def _pca_state(model):
    pca = model.likelihoods[0].warping.warpings[0]
    return [np.asarray(getattr(pca, name))
            for name in ("mean", "eigvals", "eigvecs")]


def test_a_robust_pca_reopens_with_the_axes_it_trained_with(tmp_path):
    """FastMCD is a random search, and a rebuilt model runs it again from
    the package generator, which nothing seeds at `open`: before the axes
    were saved, every process opening a model had another basis under the
    links trained on the first."""
    model = _robust_model()
    trained = _pca_state(model)
    # the precondition: the estimate does move with the generator
    data = _vector_values()[1]
    pca = geoml.warping.RobustPCA(3, support_fraction=0.5)
    estimates = []
    for seed in (1, 2, 3, 4):
        geoml.set_seed(seed)
        pca.initialize(data)
        estimates.append(np.asarray(pca.mean))
    assert not all(np.array_equal(estimates[0], e) for e in estimates[1:])

    path = str(tmp_path / "model.zarr")
    model.save(path)
    for seed in (1, 2):
        geoml.set_seed(seed)
        loaded = geoml.models.VGPNetwork.open(path)
        for kept, saved in zip(_pca_state(loaded), trained):
            assert np.array_equal(kept, saved)


def test_the_axes_are_kept_around_new_data(tmp_path):
    """The links after the PCA were trained on its axes, and a model
    rebuilt around other data keeps their parameters as its start -- so it
    keeps the axes too, as `cross_validate`'s fold model does."""
    model = _robust_model()
    trained = _pca_state(model)
    path = str(tmp_path / "model.zarr")
    model.save(path)
    loaded = geoml.models.VGPNetwork.open(path, data=_vector_points(seed=8))
    for kept, saved in zip(_pca_state(loaded), trained):
        assert np.array_equal(kept, saved)


def test_a_save_without_the_state_opens_as_it_did(tmp_path):
    """A model saved before 0.10.7 holds no axes: it opens, its PCA
    estimated again from the data, as it always was, and says that the
    estimate is not the one it trained with."""
    import zarr

    model = _robust_model()
    path = str(tmp_path / "model.zarr")
    model.save(path)
    group = zarr.open_group(path, mode="r+")
    meta = dict(group.attrs["geoml_model"])

    def strip(node):
        if isinstance(node, dict):
            node.pop("state", None)
            for value in node.values():
                strip(value)
        elif isinstance(node, list):
            for value in node:
                strip(value)

    strip(meta["spec"])
    group.attrs["geoml_model"] = meta
    with pytest.warns(UserWarning, match="saved before geoML 0.10.7"):
        loaded = geoml.models.VGPNetwork.open(path)
    assert all(s is not None and np.all(np.isfinite(s))
               for s in _pca_state(loaded))


def _summing_to_zero(n=60, seed=7):
    """Three columns that sum to zero on every row, as log-ratios do: rank
    two, the third direction empty."""
    coords, values = _vector_values(n, seed)
    values[:, 2] = -values[:, 0] - values[:, 1]
    return coords, values


@pytest.mark.parametrize("cls", [geoml.warping.PCA, geoml.warping.RobustPCA])
def test_a_pca_refuses_more_components_than_the_data_have(cls):
    """The empty direction's variance is a zero whose sign rounding decides,
    and its scale is that zero's square root: NaN on some seeds and finite
    on others, so the same network failed or passed by chance, three links
    later. It is refused on every seed, naming the rank."""
    data = _summing_to_zero()[1]
    for seed in range(8):
        geoml.set_seed(seed)
        with pytest.raises(ValueError, match="n_components=3.*rank 2"):
            cls(3).initialize(data)
    geoml.set_seed(0)
    assert np.all(np.isfinite(cls(3, n_components=2).initialize(data)))


def test_a_save_reopens_around_data_its_pca_would_refuse(tmp_path):
    """A model rebuilt from a save initializes its PCA before the saved axes
    go back: that initialization refuses nothing, so a save whose fit
    accepted its data still opens, with the axes it trained with."""
    model = _robust_model()
    trained = _pca_state(model)
    path = str(tmp_path / "model.zarr")
    model.save(path)

    coords, values = _summing_to_zero(seed=8)
    point = geoml.data.PointData(pd.DataFrame(coords, columns=COLS), COLS)
    point.add_vector_variable("w", ["a", "b", "c"], values)
    loaded = geoml.models.VGPNetwork.open(path, data=point)
    for kept, saved in zip(_pca_state(loaded), trained):
        assert np.array_equal(kept, saved)
    assert not loaded.likelihoods[0].warping.warpings[0]._restoring
