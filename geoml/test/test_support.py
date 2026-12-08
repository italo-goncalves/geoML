"""Supports of any size as weighted support points (docs/support.md).

The root lays each row's support points out as rows of their own, each a
ball whose extent goes through the transform; a GP node reading them
averages its kernel over them and returns every support point's marginal
and realizations, drawn inside the support given the support's average.
"""
import numpy as np
import pandas as pd
import pytest
import tensorflow as tf

import geoml
import geoml.latent as latent
from geoml.latent.inputs import _Inputs, _Support

COLS = ["X", "Y"]


def _points(n=12, seed=3):
    rng = np.random.default_rng(seed)
    return geoml.data.PointData(
        pd.DataFrame(rng.uniform(0, 100, (n, 2)), columns=COLS), COLS)


def _segment_support(n, m, length, angle=0.0, extent=0.0):
    """Supports of `m` points along a segment of `length`, equal weights."""
    t = (np.arange(m) + 0.5) / m - 0.5
    u = np.array([np.cos(angle), np.sin(angle)])
    offsets = np.broadcast_to(t[:, None] * length * u, (n, m, 2)).copy()
    return _Support(tf.constant(offsets, tf.float64),
                    tf.fill([n, m], tf.constant(1.0 / m, tf.float64)),
                    tf.fill([n, m], tf.constant(extent, tf.float64)))


def _x(n=4):
    return tf.constant(np.random.default_rng(0).uniform(20, 80, (n, 2)),
                       tf.float64)


def test_the_root_lays_the_support_points_out_as_rows():
    root = latent.BasicInput(_points(), transform=geoml.transform.Anisotropy2D(
        30.0, 0.5, azimuth=30.0))
    root.refresh(1e-6)
    x = _x()
    support = _segment_support(4, 3, 10.0, angle=0.7, extent=2.0)
    mean, var = root.propagate(_Inputs(x, support=support))
    points = (x[:, None, :] + support.offsets).numpy().reshape(-1, 2)
    expected = root.transform(tf.constant(points) - root.center).numpy()
    np.testing.assert_allclose(mean.numpy(), expected, rtol=1e-12)
    # a ball through a rotation and a scaling stays diagonal: its extent
    # times the squared scale along each output
    jac = root.transform(tf.eye(2, dtype=tf.float64)).numpy() \
        - root.transform(tf.zeros([1, 2], tf.float64)).numpy()
    np.testing.assert_allclose(var.numpy(),
                               2.0 * np.sum(jac ** 2, axis=0)[None, :]
                               * np.ones([12, 1]), rtol=1e-10)


def test_points_through_the_basic_input_are_untouched():
    root = latent.BasicInput(_points(),
                             transform=geoml.transform.Isotropic(40))
    root.refresh(1e-6)
    x = _x()
    mean, var = root.propagate(_Inputs(x))
    np.testing.assert_array_equal(var.numpy(), 0.0)
    # the basic input reads the coordinates alone, as it always has
    mean_u, var_u = root.propagate(_Inputs(x, tf.ones_like(x)))
    np.testing.assert_array_equal(mean_u.numpy(), mean.numpy())
    np.testing.assert_array_equal(var_u.numpy(), 0.0)


def test_a_support_with_a_location_uncertainty_is_refused_for_now():
    root = latent.GaussianInput(_points(),
                                transform=geoml.transform.Isotropic(40))
    root.refresh(1e-6)
    x = _x()
    with pytest.raises(NotImplementedError, match="location uncertainty"):
        root.propagate(_Inputs(x, tf.ones_like(x),
                               _segment_support(4, 3, 10.0)))
