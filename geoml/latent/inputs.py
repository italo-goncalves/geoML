# geoML - machine learning models for geospatial data
# Copyright (C) 2026  Ítalo Gomes Gonçalves
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR a PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""What a latent network reads at its root: the locations, their location
uncertainty, and their supports, as one bundle every node passes on.

Only the input nodes and the GP nodes open the bundle; every other node
hands it to its parents unchanged (`docs/support.md`, D8). The bundle is
made from plain tensors inside the traced call, so no traced function's
signature changes, and it is checked once, when it is made -- at trace
time, where the static shapes are known.
"""
import dataclasses as _dataclasses

import tensorflow as _tf


def _rank(name, value, rank):
    if value.shape.rank is not None and value.shape.rank != rank:
        raise ValueError("%s must have rank %d, and has shape %s"
                         % (name, rank, value.shape))


def _same(name_a, a, name_b, b):
    if a is not None and b is not None and a != b:
        raise ValueError("%s (%s) and %s (%s) disagree"
                         % (name_a, a, name_b, b))


@_dataclasses.dataclass(frozen=True, eq=False)
class _Support:
    """A row's support as weighted support points.

    Attributes
    ----------
    offsets
        `[n, m, d]`, each support point's position relative to its row's
        location, in the data's coordinates.
    weights
        `[n, m]`, each row's weights, summing to one; zero for the padding
        of a row with fewer points than the most a row has.
    extents
        `[n, m]`, each support point's own variance as a ball, in squared
        data units: the smallest axis variance of the piece it stands for,
        zero for a point.
    """
    offsets: _tf.Tensor
    weights: _tf.Tensor
    extents: _tf.Tensor

    def __post_init__(self):
        _rank("the support's offsets", self.offsets, 3)
        _rank("the support's weights", self.weights, 2)
        _rank("the support's extents", self.extents, 2)
        o, w, e = self.offsets.shape, self.weights.shape, self.extents.shape
        _same("the offsets' rows", o[0], "the weights' rows", w[0])
        _same("the offsets' points", o[1], "the weights' points", w[1])
        _same("the weights' shape", w, "the extents' shape", e)

    @property
    def size(self):
        """The most support points a row has, `m`."""
        return self.weights.shape[1]


@_dataclasses.dataclass(frozen=True, eq=False)
class _Inputs:
    """What a network's root reads.

    Attributes
    ----------
    x
        `[n, d]`, the locations, in the data's coordinates: a support's
        reference point, which its support points are offset from.
    uncertainty
        `[n, d]` or None: the location uncertainty, a variance per
        coordinate that moves a row's whole support at once.
    support
        A `_Support`, or None for points.
    """
    x: _tf.Tensor
    uncertainty: object = None
    support: object = None

    def __post_init__(self):
        if not _tf.is_tensor(self.x):
            object.__setattr__(self, "x", _tf.convert_to_tensor(
                self.x, _tf.float64))
        _rank("the locations", self.x, 2)
        if self.uncertainty is not None:
            if not _tf.is_tensor(self.uncertainty):
                object.__setattr__(self, "uncertainty", _tf.convert_to_tensor(
                    self.uncertainty, _tf.float64))
            _rank("the location uncertainty", self.uncertainty, 2)
            _same("the locations' shape", self.x.shape,
                  "the uncertainty's shape", self.uncertainty.shape)
        if self.support is not None:
            if not isinstance(self.support, _Support):
                raise TypeError("a support is a _Support, not %s"
                                % type(self.support).__name__)
            _same("the locations' rows", self.x.shape[0],
                  "the support's rows", self.support.offsets.shape[0])
            _same("the locations' width", self.x.shape[1],
                  "the support's width", self.support.offsets.shape[2])

    def key(self):
        """The identities a pass's cache keys a call by: the same tensors
        bundled twice are one input."""
        parts = [self.x, self.uncertainty]
        if self.support is not None:
            parts += [self.support.offsets, self.support.weights,
                      self.support.extents]
        return tuple(None if p is None else id(p) for p in parts)


def as_inputs(inputs, uncertainty=None, support=None):
    """`inputs` as an `_Inputs`: an `_Inputs` as it is (nothing else may
    then be given), or locations bundled with what is given beside them."""
    if isinstance(inputs, _Inputs):
        if uncertainty is not None or support is not None:
            raise TypeError("an _Inputs already carries its uncertainty and "
                            "support")
        return inputs
    return _Inputs(inputs, uncertainty, support)
