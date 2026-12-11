"""The network's input bundle (`geoml.latent.inputs`, docs/support.md D8).

Every node takes one `_Inputs` -- the locations, their location
uncertainty and their supports -- and only the input nodes and the GP nodes
open it. Three guards: the bundle refuses wrong shapes when it is made, a
scan of `network.py` fails if any other class reads the uncertainty or the
support out of it, and every node class hands the very bundle it was given
to its parents.
"""
import ast
import os

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf

import geoml
import geoml.latent as latent
import geoml.latent.network as network
from geoml.latent.inputs import _Inputs, _Support, as_inputs

COLS = ["X", "Y"]


def _points(n=12, seed=3):
    rng = np.random.default_rng(seed)
    return geoml.data.PointData(
        pd.DataFrame(rng.uniform(0, 100, (n, 2)), columns=COLS), COLS)


def _x(n=5):
    return tf.constant(np.random.default_rng(0).uniform(0, 100, (n, 2)),
                       tf.float64)


def test_the_bundle_refuses_wrong_shapes():
    x = _x()
    with pytest.raises(ValueError, match="rank 2"):
        _Inputs(x[0])
    with pytest.raises(ValueError, match="uncertainty"):
        _Inputs(x, tf.zeros([5, 3], tf.float64))
    good = _Support(tf.zeros([5, 4, 2], tf.float64),
                    tf.fill([5, 4], 0.25), tf.zeros([5, 4], tf.float64))
    with pytest.raises(ValueError, match="rows"):
        _Inputs(x[:3], support=good)
    with pytest.raises(ValueError, match="extents"):
        _Support(tf.zeros([5, 4, 2], tf.float64), tf.fill([5, 4], 0.25),
                  tf.zeros([5, 3], tf.float64))
    with pytest.raises(TypeError, match="_Support"):
        _Inputs(x, support="a block")


def test_the_bundle_is_frozen_and_not_unpacked():
    inputs = _Inputs(_x())
    with pytest.raises(Exception):
        inputs.x = _x()
    with pytest.raises(TypeError):
        _, _, _ = inputs


def test_a_bundle_is_passed_on_as_it_is():
    inputs = _Inputs(_x())
    assert as_inputs(inputs) is inputs
    with pytest.raises(TypeError):
        as_inputs(inputs, _x())


# a walk reads the support too: it walks a row's centre and carries the
# row's points through the walk's Jacobian (docs/support.md, stage 13)
_OPENERS = {"BasicInput", "GaussianInput", "_GPNode",
            "GradientConstrainedInput", "GPWalk"}


def test_only_the_inputs_and_the_gp_nodes_open_the_bundle():
    path = os.path.join(os.path.dirname(network.__file__), "network.py")
    tree = ast.parse(open(path, encoding="utf-8").read())
    readers = set()
    for cls in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
        for node in ast.walk(cls):
            if isinstance(node, ast.Attribute) \
                    and node.attr in ("support", "uncertainty") \
                    and isinstance(node.value, ast.Name) \
                    and node.value.id == "inputs":
                readers.add(cls.name)
    for fn in [n for n in tree.body if isinstance(n, ast.FunctionDef)]:
        for node in ast.walk(fn):
            if isinstance(node, ast.Attribute) \
                    and node.attr in ("support", "uncertainty") \
                    and isinstance(node.value, ast.Name) \
                    and node.value.id == "inputs":
                readers.add(fn.name)
    assert readers <= _OPENERS, readers - _OPENERS


def _trees():
    """Networks with every operation class between their leaves and the
    root, each a (leaf, n_sim) pair."""
    geoml.set_seed(11)
    root = latent.BasicInput(_points(),
                             transform=geoml.transform.Isotropic(40))
    a = latent.BasicGP(root, size=2)
    b = latent.BasicGP(root, size=2)
    yield latent.LinearCombination(a, b)
    yield latent.Add(a, b)
    yield latent.Multiply(a, b)
    yield latent.ProductOfExperts(a, b)
    yield latent.Bias(latent.Scale(a))
    yield latent.Linear(a, 1)
    yield latent.SelectInput(a, [0])
    yield latent.Exponentiation(a)
    yield latent.Stack(a, b)
    yield latent.Concatenate(a, b)
    yield latent.BasicGP(latent.Linear(root, 2), size=1)
    yield latent.BasicGP(latent.SelectInput(root, [1]), size=1)


def test_every_node_hands_its_bundle_on_unchanged(monkeypatch):
    seen = []
    original = latent.BasicInput.propagate

    def recording(self, inputs, x_var=None):
        seen.append(inputs)
        return original(self, inputs, x_var)

    monkeypatch.setattr(latent.BasicInput, "propagate", recording)
    for leaf in _trees():
        leaf.refresh(1e-6)
        seen.clear()
        inputs = _Inputs(_x())
        leaf.propagate(inputs)
        assert seen and all(s is inputs for s in seen), type(leaf).__name__


def test_the_old_two_argument_call_still_works():
    geoml.set_seed(11)
    root = latent.GaussianInput(_points(),
                                transform=geoml.transform.Isotropic(40))
    gp = latent.BasicGP(root, size=1)
    gp.refresh(1e-6)
    x = _x()
    var = tf.fill(x.shape, tf.constant(4.0, tf.float64))
    old = gp.propagate(x, var)
    new = gp.propagate(_Inputs(x, var))
    np.testing.assert_array_equal(old[0].numpy(), new[0].numpy())
    np.testing.assert_array_equal(old[1].numpy(), new[1].numpy())
