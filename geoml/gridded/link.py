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

"""What the sites read: the link from the grid values to the latent value
each site stands for.

A leaf reads ``L`` independent gridded fields, the *blocks*, each on its own
grid with its own prior, ``u_l ~ N(0, Σ_l)``, and mixes them into ``O``
outputs,

    φ_{n,o} = Σ_l M_lo w_{n,l}ᵀ u_l,

``w_{n,l}`` the interpolation row of location ``n`` on block ``l``'s grid
and ``M`` the ``[L, O]`` mixing weights -- the linear model of
coregionalization, with one *joint* site per measured pair ``(n, o)``. A
single gridded node is the case ``L = O = 1``, ``M = 1``. Every operation is
a sum over the blocks of what one block does, the prior being block
diagonal: ``W Σ Wᵀ`` between two sites is
``Σ_l M_lo M_lo' w_{n,l}ᵀ Σ_l w_{n',l}``.
"""

from typing import NamedTuple

import numpy as _np
import tensorflow as _tf

from geoml.gridded import prior as _prior


class Rows(NamedTuple):
    """Interpolation rows, ``[n, 4]`` per axis: what a prior's
    `row_quadratic_form`, `residual` and `cross_covariance` read."""
    index_by_axis: list
    weight_by_axis: list


class Link:
    """The sites' link to the blocks' grid values.

    Parameters
    ----------
    priors : list of KroneckerPrior
        One per block.
    interpolations : list of Interpolation
        One per block, each reading that block's grid at the same
        locations.
    mixing : array_like
        ``[L, O]``.
    location, output : array_like, optional
        ``[n]``: each site's location and output. By default every location
        and every output, location-major (site ``n O + o``).

    Attributes
    ----------
    rows : list of Rows
        Each block's interpolation row at each site.
    coefficients : list of Tensor
        ``[n]`` per block, ``M_lo`` at each site's output.
    matrices : list of tf.sparse.SparseTensor
        ``[n, U_l]`` per block, the rows times the coefficients.
    """

    def __init__(self, priors, interpolations, mixing, location=None,
                 output=None):
        self.priors = list(priors)
        self.interpolations = list(interpolations)
        self.mixing = _np.asarray(mixing, dtype=_np.float64).reshape(
            len(self.priors), -1)
        if len(self.interpolations) != len(self.priors):
            raise ValueError("one interpolation per block")
        n_locations = self.interpolations[0].n_rows
        n_outputs = self.mixing.shape[1]
        if location is None:
            location = _np.repeat(_np.arange(n_locations), n_outputs)
            output = _np.tile(_np.arange(n_outputs), n_locations)
        self.location = _np.asarray(location, dtype=_np.int64)
        self.output = _np.asarray(output, dtype=_np.int64)
        self.n_locations = n_locations
        self.n_outputs = n_outputs
        self.dtype = self.priors[0].dtype
        sites = _tf.constant(self.location)
        self.rows, self.coefficients, self.matrices = [], [], []
        for l, (prior, w) in enumerate(zip(self.priors, self.interpolations)):
            self.rows.append(Rows(
                [_tf.gather(i, sites) for i in w.index_by_axis],
                [_tf.gather(x, sites) for x in w.weight_by_axis]))
            coefficient = _tf.constant(self.mixing[l, self.output],
                                       self.dtype)
            self.coefficients.append(coefficient)
            index = _tf.gather(w.index, sites)
            weight = _tf.gather(w.weight, sites) * coefficient[:, None]
            n, c = int(index.shape[0]), int(index.shape[1])
            entries = _tf.stack([_tf.repeat(_tf.range(n, dtype=_tf.int64), c),
                                 _tf.reshape(index, [-1])], axis=1)
            self.matrices.append(_tf.sparse.SparseTensor(
                entries, _tf.reshape(weight, [-1]), [n, prior.size]))

    @classmethod
    def single(cls, prior, interpolation):
        """One block read as it stands: a site per location."""
        return cls([prior], [interpolation], [[1.0]])

    def at(self, interpolations):
        """The same blocks and mixing read at other locations, every output
        at each, location-major."""
        return Link(self.priors, interpolations, self.mixing)

    @property
    def n_rows(self):
        """Number of sites."""
        return len(self.location)

    @property
    def n_blocks(self):
        """``L``."""
        return len(self.priors)

    @property
    def sizes(self):
        """Each block's grid size."""
        return [p.size for p in self.priors]

    @property
    def clamped_fraction(self):
        """The largest share of locations clamped on any block's grid."""
        return max(w.clamped_fraction for w in self.interpolations)

    def _split(self, u):
        return _tf.split(u, self.sizes, axis=0)

    def prior_matvec(self, u):
        """``Σ u`` for the blocks' values stacked, ``[Σ U_l]`` or
        ``[Σ U_l, B]``."""
        return _tf.concat([p.matvec(b) for p, b in
                           zip(self.priors, self._split(u))], axis=0)

    def apply(self, u):
        """The sites' values, ``[n]`` or ``[n, B]``, from the blocks'
        stacked."""
        vector = len(u.shape) == 1
        u2 = u[:, None] if vector else u
        out = 0.0
        for matrix, b in zip(self.matrices, self._split(u2)):
            out = out + _tf.sparse.sparse_dense_matmul(matrix, b)
        return out[:, 0] if vector else out

    def apply_transpose(self, y):
        """The transpose of `apply`: ``[n]`` or ``[n, B]`` to the blocks'
        stacked values."""
        vector = len(y.shape) == 1
        y2 = y[:, None] if vector else y
        out = _tf.concat([_tf.sparse.sparse_dense_matmul(m, y2, adjoint_a=True)
                          for m in self.matrices], axis=0)
        return out[:, 0] if vector else out

    def diagonal(self):
        """``W Σ Wᵀ``'s diagonal, ``[n]``."""
        return sum(c ** 2 * p.row_quadratic_form(r) for p, r, c in
                   zip(self.priors, self.rows, self.coefficients))

    def residual(self):
        """The variance the interpolation cannot represent, per site:
        ``Σ_l M_lo² σ_l² (1 - w_{n,l}ᵀ K_l w_{n,l})``, each block's clipped
        at zero.

        Returns
        -------
        residual : Tensor
            ``[n]``.
        report : prior.ResidualReport
            Summed over the blocks.
        """
        total, reports = 0.0, []
        for p, r, c in zip(self.priors, self.rows, self.coefficients):
            residual, report = p.residual(r)
            total = total + c ** 2 * residual
            reports.append(report)
        report = _prior.ResidualReport(
            n_clipped=sum(r.n_clipped for r in reports),
            clipped_mass=sum(r.clipped_mass for r in reports),
            max_excess=max(r.max_excess for r in reports))
        return total, report

    def prior_variance(self):
        """``Σ_l M_lo² σ_l²`` per site, ``[n]``."""
        return sum(c ** 2 * p.amplitude ** 2
                   for p, c in zip(self.priors, self.coefficients))

    def blocks(self):
        """Each block's tensors for the compiled loops: the prior's factors,
        mixture weights and amplitude, the rows and the coefficients."""
        return tuple((tuple(p.factors), p.weights,
                      _tf.constant(p.amplitude, p.dtype),
                      tuple(r.index_by_axis), tuple(r.weight_by_axis), c)
                     for p, r, c in zip(self.priors, self.rows,
                                        self.coefficients))

    def cross_covariance(self, rows=None, other=None, other_rows=None):
        """``W Σ Wᵀ`` between the sites ``rows`` of this link and the sites
        ``other_rows`` of ``other`` (by default this link), which must read
        the same blocks.

        Returns
        -------
        Tensor
            ``[len(rows), len(other_rows)]``.
        """
        other = self if other is None else other
        return cross_covariance(_gathered(self.blocks(), rows),
                                _gathered(other.blocks(), other_rows))


def _gathered(blocks, rows):
    if rows is None:
        return blocks
    return tuple((factors, weights, amplitude,
                  tuple(_tf.gather(i, rows) for i in index),
                  tuple(_tf.gather(x, rows) for x in weight),
                  _tf.gather(c, rows))
                 for factors, weights, amplitude, index, weight, c in blocks)


def cross_covariance(blocks_a, blocks_b):
    """`Link.cross_covariance` as a function of tensors alone, for the
    compiled loops: ``blocks_a`` and ``blocks_b`` as `Link.blocks` gives
    them, block by block the same prior."""
    out = 0.0
    for (factors, weights, amplitude, index_a, weight_a, c_a), \
            (_, _, _, index_b, weight_b, c_b) in zip(blocks_a, blocks_b):
        out = out + c_a[:, None] * c_b[None, :] * _prior.cross_covariance(
            factors, weights, amplitude, index_a, weight_a, index_b,
            weight_b)
    return out
