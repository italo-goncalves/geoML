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
Gridded GPs: nodes whose inducing values sit on a regular grid, so that
their number can match or exceed the data's, in a model of their own,
`GriddedVGP`, fitted without gradients. Work in progress: the scalar
likelihoods; a leaf that is a `GP` node or a `Linear` mixing several into
the outputs; hidden nodes the leaf reads beside the `Coordinates`, through
`Scale`, `Bias` and `Linear` if need be; a `Walk` of the coordinates read
by the leaf. The modules: `grid` (the inducing grid), `interpolation`
(reading it off the grid, through hidden axes or a walk too), `prior` (the
Kronecker-structured prior over it), `link` (what the sites read: one grid,
or several mixed), `posterior` (the site posterior), `expectations` (what a
site update reads off a likelihood), `bo` (the Bayesian optimization),
`network` (the nodes) and `model`. Design record: `docs/gridded-gp.md`.

Saves record the nodes as ``geoml.gridded.network.Coordinates``, ``.GP``,
``.Concatenate``, ``.Scale``, ``.Bias``, ``.Linear`` and ``.Walk``, and the
model as ``geoml.gridded.model.GriddedVGP``: those paths stay importable
once released.
"""
from geoml.gridded import (bo, expectations, grid, interpolation, link,
                           posterior, prior)
from geoml.gridded.model import GriddedVGP
from geoml.gridded.network import (GP, Bias, Concatenate, Coordinates,
                                   Linear, Scale, Walk)
