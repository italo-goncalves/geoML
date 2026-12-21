"""Small bugs found by reading, each pinned where it was.

Directional data ignored under a variable named as a string; a 1-D
projection that could only point into the positive orthant; a GP node that
failed to build left among its parent's children; and those of the sweep
before 1.0: an exception returned or misnamed where it should be raised, a
saved model reaching a function, a refusal swallowed by a figure, a
realization store the printed tree left out, and scores of no rows.
"""
import numpy as np
import pandas as pd
import pytest

import geoml
import geoml.latent as latent
import geoml.transform as tr


def _points(n=30, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.uniform(0, 100, (n, 2)), columns=["c0", "c1"])
    point = geoml.data.PointData(df, ["c0", "c1"])
    point.add_continuous_variable("v", np.sin(df["c0"].values / 25.0))
    return point


def test_directional_data_reach_a_variable_named_as_a_string():
    """`variables="v"` used to walk the letters of the name, so the
    directional measurements of "v" were looked up under nothing they could
    match whenever the name was longer than one letter."""
    point = _points()
    point.add_continuous_variable("grade", point.get("v").measurements.values)
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"c0": rng.uniform(0, 100, 10),
                       "c1": rng.uniform(0, 100, 10),
                       "dx": np.ones(10), "dy": np.zeros(10)})
    dirs = geoml.data.DirectionalData(df, ["c0", "c1"], ["dx", "dy"])
    dirs.add_continuous_variable("grade", np.full(10, 0.5))

    def build(variables):
        geoml.set_seed(1234)
        root = latent.BasicInput(_points(6, seed=2),
                                 transform=tr.Isotropic(40))
        gp = latent.BasicGP(root, size=1)
        return geoml.models.VGPNetwork(
            point, variables, geoml.likelihood.Gaussian(), gp,
            directional_data=dirs,
            options=geoml.models.GPOptions(verbose=False))

    as_string, as_list = build("grade"), build(["grade"])
    np.testing.assert_array_equal(as_string.y_dir, as_list.y_dir)
    np.testing.assert_array_equal(as_string.y_dir, np.full([10, 1], 0.5))


def test_a_projection_to_1d_can_point_into_any_quadrant():
    projection = tr.ProjectionTo1D(2)
    projection.parameters["directions"].set_value(
        np.array([[-1.0], [1.0]]) / np.sqrt(2))
    x = np.array([[1.0, 0.0], [0.0, 1.0]])
    np.testing.assert_allclose(
        projection(x).numpy(), [[-1 / np.sqrt(2)], [1 / np.sqrt(2)]])


def test_a_gp_node_that_fails_to_build_is_not_left_a_child():
    geoml.set_seed(1234)
    root = latent.BasicInput(_points(6), transform=tr.Isotropic(40))
    product = latent.Multiply(latent.BasicGP(root, size=1),
                              latent.BasicGP(root, size=1))
    with pytest.raises(latent.BrokenPropagationError):
        latent.BasicGP(product, size=1)
    assert product.children == []


def test_an_unimplemented_method_raises_not_implemented_error():
    """Two of these returned the exception class as their answer, and four
    raised `NotImplemented`, which is a constant and so a `TypeError`."""
    import geoml.kernels as kernels
    import geoml.latent.network as network
    with pytest.raises(NotImplementedError):
        network._RootLatentVariable.get_root_inducing_points(object())
    with pytest.raises(NotImplementedError):
        kernels._Kernel.kernelize(object(), 0.0)
    with pytest.raises(NotImplementedError):
        kernels._Kernel.implicit_matmul(object(), None)
    column = _points().get("v").measurements
    with pytest.raises(NotImplementedError, match="3D"):
        column.draw_numeric()
    with pytest.raises(NotImplementedError, match="3D"):
        column.draw_categorical(colors=None)


def test_a_model_store_reaches_classes_only():
    """Rebuilding a model calls what the store names with the store's
    arguments, so a name is answered only with a class of geoml's own: not a
    function, and not something another package put in a geoml module."""
    import geoml.persistence as persistence
    assert persistence._resolve("geoml.likelihood.Gaussian") \
        is geoml.likelihood.Gaussian
    for name in ("geoml.data.io._open_for_writing",   # a function
                 "geoml.models.VGPNetwork.save",      # a method
                 "geoml.data.io._np.ndarray",         # another package's
                 "geoml.persistence._np",             # a module
                 "geoml.no_such_module.Thing",
                 "numpy.ndarray"):
        with pytest.raises(persistence.ModelFormatError):
            persistence._resolve(name)


def test_a_module_that_fails_to_import_says_why(monkeypatch):
    """A recorded class whose module is there but cannot import something
    of its own is not a class the store got wrong."""
    import importlib
    import geoml.persistence as persistence

    def broken(name):
        raise ModuleNotFoundError("No module named 'absent'", name="absent")

    monkeypatch.setattr(importlib, "import_module", broken)
    with pytest.raises(ModuleNotFoundError, match="absent"):
        persistence._resolve("geoml.likelihood.Gaussian")


def test_a_refusal_to_materialize_is_not_read_as_no_simulations():
    """`get_simulations` refuses a store too large to hold whole; a figure
    took any failure as "nothing simulated" and drew the prediction as the
    only realization there was."""
    import geoml.plots.prepare as prepare

    class TooLarge:
        name = "v"
        prediction = _points().get("v").measurements

        def get_simulations(self):
            raise MemoryError("too large to hold whole")

    with pytest.raises(MemoryError):
        prepare.realizations(TooLarge())


def test_the_tree_prints_every_realization_store(monkeypatch):
    import geoml.storage as storage
    from geoml.data.variables import ContinuousVariable
    monkeypatch.setattr(ContinuousVariable, "_REALIZATION_STORES",
                        ("simulations", "extra"))
    point = _points(6)
    variable = point.variables["v"]
    variable.allocate_simulations(3)
    variable.extra = storage.ArrayStore.from_numpy(np.zeros([6, 3]))
    printed = point.tree()
    assert "simulations" in printed and "extra" in printed


def test_the_scores_of_no_rows_are_missing():
    """A fold may hold no measurement of one variable; its scores are
    missing, where the division by its count raised."""
    scores = geoml.models._scores_from(geoml.models._fresh_scores())
    assert scores["n"] == 0
    for key in ("rmse", "mae", "bias", "r_squared", "crps", "goodness"):
        assert np.isnan(scores[key])
