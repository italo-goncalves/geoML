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
"""
The nodes of the per-datum site model, and what it measures of a
neighbourhood.

`models`' `SiteVGP` takes a tree of these as `VGPNetwork` takes one of
`geoml.latent.network`'s, and is written to be read the same way: a root
that reads the locations, a latent node that is a Gaussian process on them.
They differ in what the Gaussian process is conditioned on. `BasicGP`
holds inducing points and a variational state for each; `SiteGP` holds
nothing of the kind: the model conditions every location on the data
nearest it (`geoml.latent.nearest`), so the node is a kernel, the ranges
that scale the coordinates to it, and nothing else. The nodes are not for
`VGPNetwork`, which would ask them for inducing points they do not have.

See `docs/subset-conditioning.md`.
"""

__all__ = ["SiteInput", "SiteGP", "neighbour_radius"]

import numpy as _np
from scipy import spatial as _spatial

import geoml.data as _data
import geoml.kernels as _kr
import geoml.parameter as _gpr
import geoml.transform as _tr
from geoml.latent import network as _network


class SiteInput(_network._RootLatentVariable):
    """
    Root of a site model: the data's coordinates, transformed.

    The role of `BasicInput`, with the data themselves where it has
    inducing points: the model conditions on the data, so there is no set
    of points to choose.
    """
    def __init__(self, data: "_data.PointData",
                 transform: "_tr._Transform | None" = None,
                 fix_transform: bool = False, name: "str | None" = None):
        """
        Initializer for SiteInput.

        Parameters
        ----------
        data
            The `PointData` object the model is built on, which sets the
            limits of the transform's parameters.
        transform
            An object from the `transform` module that carries the
            coordinates to the space the kernel reads; the identity if left
            out.
        fix_transform : bool
            Whether to fix the transform's parameters, which then stay as
            given during training.
        name : str
            A name for this node, shown in the printed network and accepted
            by `get_node`. Numbered automatically if omitted.
        """
        super().__init__(name=name)
        if transform is None:
            transform = _tr.Identity()
        self._size = transform(_np.ones([1, data.n_dim])).shape[1]
        self.transform = self._register(transform)
        if fix_transform:
            for parameter in self.transform.all_parameters:
                parameter.fix()
        self.transform.set_limits(data)


class SiteGP(_network._FunctionalLatentVariable):
    """
    Gaussian process node of a site model.

    A zero-mean field of unit variance and the covariance `kernel` of the
    distance between locations in ranges: the root's transform, then each
    coordinate divided by `ranges`. Its variance is fixed at one, as a
    `BasicGP`'s is; the scale of the data is the likelihood's warping and
    its noise. The ranges start at one and lie between 1e-6 and 10, as in
    `BasicGP`: either the root's transform brings the coordinates to a scale
    of order one, or the ranges are held (`fix_range`) and the transform,
    an `Isotropic` or an `Anisotropy`, carries the scale. Not a node of
    `VGPNetwork`.
    """
    _GAUSSIAN = True

    def __init__(self, parent: "SiteInput", size: int = 1,
                 kernel: "_kr._Kernel | None" = None,
                 fix_range: bool = False, isotropic: bool = False,
                 name: "str | None" = None):
        """
        Initializer for SiteGP.

        Parameters
        ----------
        parent
            Parent node, a `SiteInput`.
        size
            Number of output latent variables; one, until the model takes
            several (design record, step V2).
        kernel
            A `kernels` kernel that is a function of the distance alone
            (the model refuses the others). A fresh `Matern32` if omitted:
            the Gaussian kernel, `BasicGP`'s default, is not served by
            neighbourhoods.
        fix_range : bool
            Whether to hold every range at one.
        isotropic : bool
            If `True`, one range for all the input dimensions.
        name : str
            A name for this node, shown in the printed network and accepted
            by `get_node`. Numbered automatically if omitted.
        """
        if size != 1:
            raise NotImplementedError(
                "SiteGP: a node of %r latent variables; the site model "
                "serves one latent variable until step V2 of "
                "docs/subset-conditioning.md" % (size,))
        if not isinstance(parent, SiteInput):
            raise ValueError("SiteGP: the parent must be a SiteInput, got %s"
                             % type(parent).__name__)
        super().__init__(parent, name=name)
        self._size = size
        if kernel is None:
            kernel = _kr.Matern32()
        self.kernel = self._register(kernel)
        shape = [1, 1, 1] if isotropic else [1, 1, parent.size]
        self._add_parameter(
            "ranges",
            _gpr.PositiveParameter(
                _np.ones(shape), _np.ones(shape) * 1e-6,
                _np.ones(shape) * 10, fixed=fix_range))

    def in_ranges(self, x):
        """The locations `x` `[n, d]` in ranges of the kernel `[n, d']`: the
        root's transform, then each coordinate over its range."""
        return self.root.transform(x) \
            / self.parameters["ranges"].get_value()[0]


def neighbour_radius(x, n_near):
    """
    The median over the rows of the distance to the `n_near`-th nearest
    other row.

    A neighbourhood of `n_near` data reaches this far: in ranges, if `x`
    is, and so how much of the kernel's reach it covers. It is a measure of
    the data's density against the range, whatever the model.

    Parameters
    ----------
    x
        `[n, d]`, locations in ranges.
    n_near
        The neighbourhood's size; at most `n - 1` is used.

    Returns
    -------
    float
        In the units of `x`.
    """
    if int(n_near) < 1:
        raise ValueError("n_near must be at least 1, got %r" % (n_near,))
    k = min(int(n_near), len(x) - 1)
    return float(_np.median(_spatial.cKDTree(x).query(x, k=k + 1)[0][:, -1]))
