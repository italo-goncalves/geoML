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
`GriddedVGP`, fitted without gradients. Work in progress: one variable, a
scalar likelihood and a single `GP` node so far. The modules: `grid` (the
inducing grid), `interpolation` (reading it off the grid), `prior` (the
Kronecker-structured prior over it), `posterior` (the site posterior),
`expectations` (what a site update reads off a likelihood), `bo` (the
Bayesian optimization), `network` (the nodes) and `model`.
Design record: `docs/gridded-gp.md`.

Saves record ``geoml.gridded.network.GP`` and
``geoml.gridded.model.GriddedVGP``: those paths stay importable once
released.
"""
from geoml.gridded import bo, expectations, grid, interpolation, posterior, prior
from geoml.gridded.model import GriddedVGP
from geoml.gridded.network import GP
