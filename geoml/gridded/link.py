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

``w_{n,l}`` the reading row of location ``n`` on block ``l``'s grid and ``M``
the ``[L, O]`` mixing weights -- the linear model of coregionalization,
with one *joint* site per measured pair ``(n, o)``. A single gridded node is
the case ``L = O = 1``, ``M = 1``. Every operation is a sum over the blocks
of what one block does, the prior being block diagonal: ``W Σ Wᵀ`` between
two sites is ``Σ_l M_lo M_lo' w_{n,l}ᵀ Σ_l w_{n',l}``.

A block read through hidden axes (`interpolation.HiddenReading`) has rows
that are no Kronecker product of per-axis weights; its ``W Σ Wᵀ`` is taken
through the sparse rows and the prior's products instead (`_sparse_cross`),
and its rows' quadratic forms by `prior.KroneckerPrior.row_quadratic_form`.
"""

from typing import NamedTuple

import numpy as _np
import tensorflow as _tf

from geoml.gridded import prior as _prior
from geoml.math.linalg import kronecker as _kron

# rows of a dense cross-covariance assembled at once
_CROSS_CHUNK = 256

# the numbers a sparse block's prior is applied to at once
_SPARSE_BUDGET = 2 ** 24


class Rows(NamedTuple):
    """Reading rows gathered for the sites: ``[n, taps]`` per coordinate
    axis, ``[n, C, g]`` per hidden axis where the block has any, and a
    walk's reading's neighbours (``[n, C, 4]`` per axis and their weights,
    ``[n, C]``) -- what a prior's `row_quadratic_form` and `residual`
    read."""
    index_by_axis: list
    weight_by_axis: list
    hidden_weight: list
    neighbour_index: list = []
    neighbour_weight: list = []
    alpha: object = None


class Link:
    """The sites' link to the blocks' grid values.

    Parameters
    ----------
    priors : list of KroneckerPrior
        One per block.
    readings : list
        One per block: an `interpolation.Interpolation`, `GridPoints` or
        `HiddenReading`, each reading that block's grid.
    mixing : array_like
        ``[L, O]``.
    location, output : array_like, optional
        ``[n]``: each site's row of the readings and its output. By default
        every row and every output, row-major (site ``r O + o``).
    block_location : list of array_like, optional
        Each block's own row for each site, where the readings differ in
        their rows (a block read through hidden axes, one set of rows per
        realization, beside one that is not); `location` otherwise.

    Attributes
    ----------
    rows : list of Rows
        Each block's reading row at each site.
    coefficients : list of Tensor
        ``[n]`` per block, ``M_lo`` at each site's output.
    matrices : list of tf.sparse.SparseTensor
        ``[n, U_l]`` per block, the rows times the coefficients.
    """

    def __init__(self, priors, readings, mixing, location=None, output=None,
                 block_location=None):
        self.priors = list(priors)
        self.readings = list(readings)
        self.mixing = _np.asarray(mixing, dtype=_np.float64).reshape(
            len(self.priors), -1)
        if len(self.readings) != len(self.priors):
            raise ValueError("one reading per block")
        n_rows = self.readings[0].n_rows
        n_outputs = self.mixing.shape[1]
        if location is None:
            location = _np.repeat(_np.arange(n_rows), n_outputs)
            output = _np.tile(_np.arange(n_outputs), n_rows)
        self.location = _np.asarray(location, dtype=_np.int64)
        self.output = _np.asarray(output, dtype=_np.int64)
        self.block_location = [self.location] * len(self.priors) \
            if block_location is None \
            else [_np.asarray(b, dtype=_np.int64) for b in block_location]
        self.n_locations = n_rows
        self.n_outputs = n_outputs
        self.dtype = self.priors[0].dtype
        self.rows, self.coefficients, self.matrices = [], [], []
        self.hidden = []
        for l, (prior, w) in enumerate(zip(self.priors, self.readings)):
            sites = _tf.constant(self.block_location[l])
            hidden = getattr(w, "hidden_weight", None) or []
            walked = getattr(w, "neighbour_index", None) or []
            self.hidden.append(bool(hidden) or bool(walked))
            self.rows.append(Rows(
                [_tf.gather(i, sites) for i in w.index_by_axis],
                [_tf.gather(x, sites) for x in w.weight_by_axis],
                [_tf.gather(v, sites) for v in hidden],
                [_tf.gather(i, sites) for i in walked],
                [_tf.gather(x, sites) for x in
                 (w.neighbour_weight if walked else [])],
                _tf.gather(w.alpha, sites) if walked else None))
            coefficient = _tf.constant(self.mixing[l, self.output],
                                       self.dtype)
            self.coefficients.append(coefficient)
            index = _tf.gather(w.index, sites)
            weight = _tf.gather(w.weight, sites) * coefficient[:, None]
            n, c = int(index.shape[0]), int(index.shape[1])
            entries = _tf.stack([_tf.repeat(_tf.range(n, dtype=_tf.int64), c),
                                 _tf.reshape(index, [-1])], axis=1)
            self.matrices.append(_tf.sparse.reorder(_tf.sparse.SparseTensor(
                entries, _tf.reshape(weight, [-1]), [n, prior.size])))
        self._index = [_tf.gather(w.index, _tf.constant(b))
                       for w, b in zip(self.readings, self.block_location)]

    @classmethod
    def single(cls, prior, reading):
        """One block read as it stands: a site per row."""
        return cls([prior], [reading], [[1.0]])

    def at(self, readings, n_sim=1):
        """The same blocks and mixing read by other readings, every output
        at each of ``n`` locations: sites realization-major, then location,
        then output. A block whose reading has ``n_sim n`` rows is read at
        each realization's, any other at its ``n`` rows."""
        n = min(getattr(r, "n_coordinate_rows", r.n_rows) for r in readings)
        n_outputs = self.n_outputs
        s, i, o = _np.meshgrid(_np.arange(n_sim), _np.arange(n),
                               _np.arange(n_outputs), indexing="ij")
        s, i, o = s.ravel(), i.ravel(), o.ravel()
        blocks = [s * n + i if r.n_rows == n_sim * n and n_sim > 1 else i
                  for r in readings]
        return Link(self.priors, readings, self.mixing, location=i,
                    output=o, block_location=blocks)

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
        return max(w.clamped_fraction for w in self.readings)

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
        """The variance the reading cannot represent, per site:
        ``Σ_l M_lo² (σ_l² - w_{n,l}ᵀ Σ_l w_{n,l})``, each block's clipped at
        zero.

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
        """Each block's tensors for the compiled loops, led by its kind: a
        ``"separable"`` block's prior factors, mixture weights, amplitude,
        rows and coefficients; a ``"sparse"`` block's factors, weights,
        amplitude, sparse rows (the coefficients in their weights) and grid
        size."""
        out = []
        for l, (p, r, c) in enumerate(zip(self.priors, self.rows,
                                          self.coefficients)):
            amplitude = _tf.constant(p.amplitude, p.dtype)
            if self.hidden[l]:
                weight = _tf.gather(self.readings[l].weight,
                                    _tf.constant(self.block_location[l])) \
                    * c[:, None]
                out.append(("sparse", tuple(p.factors), p.weights, amplitude,
                            self._index[l], weight, int(p.size)))
            else:
                out.append(("separable", tuple(p.factors), p.weights,
                            amplitude, tuple(r.index_by_axis),
                            tuple(r.weight_by_axis), c))
        return tuple(out)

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
        a = _gathered(self.blocks(), rows)
        b = _gathered(other.blocks(), other_rows)
        n_a = int(_block_rows(a[0]).shape[0])
        if all(kind == "sparse" for kind, *_ in a):
            return cross_covariance(a, b)
        return _tf.concat(
            [cross_covariance(_gathered(a, _tf.range(lo, min(
                lo + _CROSS_CHUNK, n_a))), b)
             for lo in range(0, n_a, _CROSS_CHUNK)], axis=0)


def _block_rows(block):
    # a block's first per-row tensor, which says how many rows it has
    return block[4][0] if block[0] == "separable" else block[4]


def _gathered(blocks, rows):
    if rows is None:
        return blocks
    out = []
    for block in blocks:
        if block[0] == "separable":
            kind, factors, weights, amplitude, index, weight, c = block
            out.append((kind, factors, weights, amplitude,
                        tuple(_tf.gather(i, rows) for i in index),
                        tuple(_tf.gather(x, rows) for x in weight),
                        _tf.gather(c, rows)))
        else:
            kind, factors, weights, amplitude, index, weight, size = block
            out.append((kind, factors, weights, amplitude,
                        _tf.gather(index, rows), _tf.gather(weight, rows),
                        size))
    return tuple(out)


def cross_covariance(blocks_a, blocks_b):
    """`Link.cross_covariance` as a function of tensors alone, for the
    compiled loops: ``blocks_a`` and ``blocks_b`` as `Link.blocks` gives
    them, block by block the same prior."""
    out = 0.0
    for a, b in zip(blocks_a, blocks_b):
        if a[0] == "separable":
            _, factors, weights, amplitude, index_a, weight_a, c_a = a
            _, _, _, _, index_b, weight_b, c_b = b
            out = out + c_a[:, None] * c_b[None, :] * _prior.cross_covariance(
                factors, weights, amplitude, index_a, weight_a, index_b,
                weight_b)
        else:
            _, factors, weights, amplitude, index_a, weight_a, size = a
            _, _, _, _, index_b, weight_b, _ = b
            out = out + _sparse_cross(factors, weights, amplitude, size,
                                      index_a, weight_a, index_b, weight_b)
    return out


def cross_rows(blocks, chosen):
    """The rows ``chosen`` of ``W Σ Wᵀ``, ``[m, n]``, from `Link.blocks`: a
    separable block's read off its factors in the same order its diagonal
    is (a preconditioner's pivots compare the two, and float32 sums in
    another order differ by enough to break it), a sparse block's as the
    transpose of its columns, so that the prior is applied to ``m`` columns
    rather than ``n``."""
    out = 0.0
    for block in blocks:
        part = _gathered((block,), chosen)
        if block[0] == "separable":
            out = out + cross_covariance(part, (block,))
        else:
            out = out + _tf.transpose(cross_covariance((block,), part))
    return out


def _sparse_matrix(index, weight, size):
    n = _tf.shape(index, out_type=_tf.int64)[0]
    k = _tf.shape(index, out_type=_tf.int64)[1]
    entries = _tf.stack([_tf.repeat(_tf.range(n), k),
                         _tf.reshape(index, [-1])], axis=1)
    return _tf.sparse.reorder(_tf.sparse.SparseTensor(
        entries, _tf.reshape(weight, [-1]), _tf.stack([n, size])))


def _sparse_cross(factors, weights, amplitude, size, index_a, weight_a,
                  index_b, weight_b):
    # W_a Σ W_bᵀ: Σ applied to a dense W_bᵀ, as many of its columns at a
    # time as `_SPARSE_BUDGET` numbers hold, and the result read by W_a
    # a row may repeat an index (a walk's neighbours meeting on one grid
    # point): the products sum the repeats, and so does the scatter
    rows_a = _sparse_matrix(index_a, weight_a, size)
    n_b = int(index_b.shape[0])
    taps = int(index_b.shape[1])
    step = max(1, _SPARSE_BUDGET // int(size))
    parts = []
    for lo in range(0, n_b, step):
        hi = min(lo + step, n_b)
        columns = _tf.repeat(_tf.range(hi - lo, dtype=_tf.int64), taps)
        dense = _tf.scatter_nd(
            _tf.stack([_tf.reshape(index_b[lo:hi], [-1]), columns], axis=1),
            _tf.reshape(weight_b[lo:hi], [-1]),
            _tf.constant([size, hi - lo], _tf.int64))
        k = 0.0
        for q in range(int(weights.shape[0])):
            k = k + weights[q] * _kron.kron_matvec([f[q] for f in factors],
                                                   dense)
        parts.append(_tf.sparse.sparse_dense_matmul(rows_a,
                                                    amplitude ** 2 * k))
    return _tf.concat(parts, axis=1)
