"""Tests for the Parametric base class, focused on shared-parameter dedup.

A Parametric shared between two parents (e.g. one transform reused by several
kernels) must contribute its parameters exactly once to the top-level flat list,
to get_parameter_values, and to the saved state.
"""
import pickle

import numpy as np
import pytest
import tensorflow as tf

import geoml.likelihood as glik
import geoml.math.tf as gtf
import geoml.parameter as gpr


class _Leaf(gpr.Parametric):
    def __init__(self, value=1.0):
        super().__init__()
        self._add_parameter("p", gpr.RealParameter(value, 0.0, 10.0))

    def pretty_print(self, depth=0):
        return "Leaf"


class _Node(gpr.Parametric):
    """Registers whatever children it is given."""

    def __init__(self, *children):
        super().__init__()
        self.children = [self._register(c) for c in children]

    def pretty_print(self, depth=0):
        return "Node"


def test_distinct_parameters_all_counted():
    top = _Node(_Leaf(), _Leaf())
    assert len(top.all_parameters) == 2
    value, shape, position, mn, mx = top.get_parameter_values(complete=True)
    assert len(value) == 2


def test_shared_parameter_counted_once():
    leaf = _Leaf()
    a = _Node(leaf)
    b = _Node(leaf)               # same leaf shared by two parents
    top = _Node(a, b)

    assert len(a.all_parameters) == 1
    assert len(top.all_parameters) == 1     # not 2
    value, shape, position, mn, mx = top.get_parameter_values(complete=True)
    assert len(value) == 1
    assert len(top.get_unfixed_variables()) == 1


def test_add_parameter_is_idempotent_by_identity():
    node = _Node()
    p = gpr.RealParameter(2.0, 0.0, 10.0)
    node._add_parameter("x", p)
    node._add_parameter("x_again", p)       # same object, another name
    assert len(node.all_parameters) == 1
    assert len(node.parameters) == 2


def test_shared_parameter_save_load_roundtrip(tmp_path):
    leaf = _Leaf(value=3.0)
    top = _Node(_Node(leaf), _Node(leaf))

    path = str(tmp_path / "state.pkl")
    top.save_state(path)

    with open(path, "rb") as f:
        value, shape, position, mn, mx = pickle.load(f)
    assert len(value) == 1                   # saved once, not twice

    leaf.parameters["p"].set_value(7.0)
    assert np.isclose(float(leaf.parameters["p"].get_value()), 7.0)

    top.load_state(path)
    assert np.isclose(float(leaf.parameters["p"].get_value()), 3.0)


# Python floats given to a parameter after construction. `tf.cast` would take
# them through float32 first: `set_value(1.7)` stored log(1.7000000476837158),
# 3e-8 off. Each class with a nonlinear transform, at values float32 cannot
# hold.
_NONLINEAR = [
    (lambda: gpr.PositiveParameter(1.0, 0.1, 10.0), 1.7),
    (lambda: gpr.CompositionalParameter(np.array([0.5, 0.5])), [0.3, 0.7]),
    (lambda: gpr.UnitColumnSumParameter(np.full((2, 2), 0.5)),
     [[0.3, 0.1], [0.7, 0.9]]),
]


@pytest.mark.parametrize("make, value", _NONLINEAR,
                         ids=["positive", "compositional", "unit_column_sum"])
def test_set_value_keeps_python_floats_in_double(make, value):
    parameter = make()
    parameter.set_value(value)
    exact = parameter._transform(np.asarray(value, np.float64))
    # the stored variable is the transform of the double, to the bit
    np.testing.assert_array_equal(parameter.variable.numpy(), exact.numpy())
    # and comes back as the value given, to rounding
    np.testing.assert_allclose(parameter.get_value().numpy(), value,
                               rtol=1e-14, atol=0)


def test_set_limits_keeps_python_floats_in_double():
    parameter = gpr.PositiveParameter(1.0, 0.1, 10.0)
    parameter.set_limits(max_val=1.7)
    parameter.set_value(5.0)
    np.testing.assert_allclose(float(parameter.get_value()), 1.7,
                               rtol=1e-14, atol=0)


def test_as_float_skips_float32():
    assert gtf.as_float(1.7).numpy() == 1.7
    np.testing.assert_array_equal(gtf.as_float([0.3, 1.7]).numpy(),
                                  [0.3, 1.7])
    # tensors and variables are cast as they are
    variable = tf.Variable(np.float64(1.7))
    assert gtf.as_float(variable).numpy() == 1.7
    assert (gtf.as_float(tf.constant(1.7, tf.float32)).numpy()
            == np.float64(np.float32(1.7)))


def test_cutoffs_given_as_python_floats_stay_double():
    # a variable keeps its cut-offs as a list of Python floats
    cuts = glik._cutoff_matrix([0.3, 1.7], tf.float64)
    np.testing.assert_array_equal(cuts.numpy(), [[0.3, 1.7]])
