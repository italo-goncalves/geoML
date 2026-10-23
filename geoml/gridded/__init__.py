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
their number can match or exceed the data's. Work in progress, not yet a
model: `grid` (the inducing grid), `interpolation` (reading it off the
grid) and `prior` (the Kronecker-structured prior over it). Design record:
`docs/gridded-gp.md`.
"""
from geoml.gridded import grid, interpolation, prior
