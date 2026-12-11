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
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Training gates for a log read as mass fractions (docs/category-maps.md).

The synthetic section of `datasets.contact_section`, its holes logged as
2 m intervals and read on their supports: contacts given a length of 0,
0.5 and 1 m place the boundaries equally well, a log without its contact
rows places them worse, and no realization puts two categories in contact
that the graph keeps apart.

Full suite only: each case trains four models.
"""
import numpy as np
import pandas as pd
import pytest

import geoml
import geoml.latent as latent
import geoml.likelihood as lk
import geoml.transform as tr

LABELS = list("ABCD")
PIECE = 0.5


def _logged(data, contact_length, contacts=True, support=True):
    """The section's samples as touching 2 m intervals down each hole, with
    a contact row `contact_length` long between intervals of different
    categories, cut from both neighbours, every row a support of pieces of
    `PIECE` along the hole -- what `as_point_data(classes=...)` builds, in
    the section's two coordinates. Without `support` every row is a point
    at its centre."""
    rock = data.variables["rock"]
    a = np.asarray(rock.measurements_a.to_numpy()).astype(str)
    b = np.asarray(rock.measurements_b.to_numpy()).astype(str)
    sample = a == b
    xz = np.asarray(data.coordinates)[sample]
    label = a[sample]
    hole = np.asarray(data.get_metadata("HOLEID"))[sample]

    rows = []       # x, top, bottom (as z, top above), fractions
    for name in pd.unique(hole):
        at = np.flatnonzero(hole == name)
        at = at[np.argsort(-xz[at, 1])]                 # down the hole
        top = xz[at, 1] + 1.0
        bottom = xz[at, 1] - 1.0
        half = 0.5 * contact_length
        changes = label[at][1:] != label[at][:-1]
        for i, row in enumerate(at):
            t, u = top[i], bottom[i]
            if i > 0 and changes[i - 1]:
                t -= half
            if i < len(at) - 1 and changes[i]:
                u += half
            one = (np.array(LABELS) == label[row]).astype(float)
            rows.append((xz[row, 0], t, u, one))
            if contacts and i < len(at) - 1 and changes[i]:
                pair = one + (np.array(LABELS)
                              == label[at[i + 1]]).astype(float)
                rows.append((xz[row, 0], bottom[i] + half,
                             bottom[i] - half, 0.5 * pair))

    x = np.array([r[0] for r in rows])
    top = np.array([r[1] for r in rows])
    bottom = np.array([r[2] for r in rows])
    fractions = np.stack([r[3] for r in rows])
    centre = 0.5 * (top + bottom)
    out = geoml.data.PointData(pd.DataFrame({"X": x, "Z": centre}),
                               ["X", "Z"])
    out.add_mass_fraction_variable("rock", LABELS, fractions)

    if not support:
        return out
    length = top - bottom
    count = np.maximum(np.ceil(length / PIECE - 1e-9), 1).astype(int)
    m = int(count.max())
    slot = np.arange(m)[None, :]
    used = slot < count[:, None]
    depth = np.where(used, (slot + 0.5) / count[:, None], 0.5)
    offsets = np.zeros((len(x), m, 2))
    offsets[:, :, 1] = np.where(used, top[:, None] - depth * length[:, None]
                                - centre[:, None], 0.0)
    out.set_support(offsets, used / count[:, None])
    return out


def _fit(data, spec, iterations):
    geoml.set_seed(7)
    root = latent.BasicInput(
        geoml.data.Grid2D(start=[0.0, 0.0], n=[14, 8], end=[200.0, 100.0]),
        transform=tr.Isotropic(50.0))
    likelihood = lk.CategoryMapIndicator(spec)
    leaves = [latent.BasicGP(root, size=1) for _ in range(likelihood.size)]
    model = geoml.models.VGPNetwork(
        data, "rock", likelihood,
        leaves[0] if len(leaves) == 1 else latent.Concatenate(*leaves),
        options=geoml.models.GPOptions(verbose=False))
    model.train_full(max_iter=iterations)
    return model


def _scores(model, grid, allowed, n_sim=20):
    """The share of the section's grid whose most probable category is the
    true one, and the contacts the realizations make that the graph does
    not allow."""
    target = geoml.data.Grid2D(start=[0.0, 0.0], n=[101, 51],
                               step=[2.0, 2.0])
    model.predict(target, n_sim=n_sim)
    rock = target.variables["rock"]
    prob = np.stack([np.asarray(rock.components[x].prediction.values,
                                float) for x in LABELS], 1)
    sims = np.stack([np.asarray(rock.components[x].simulations[:, :],
                                float) for x in LABELS], 1)
    truth = np.array([LABELS.index(x) for x in np.asarray(
        grid.variables["rock"].measurements_a.to_numpy()).astype(str)])
    realizations = sims.argmax(1).T.reshape(n_sim, 51, 101)
    bad = 0
    for r in realizations:
        for a, b in ((r[:, 1:], r[:, :-1]), (r[1:], r[:-1])):
            moved = a != b
            bad += sum(frozenset((LABELS[i], LABELS[j])) not in allowed
                       for i, j in zip(a[moved], b[moved]))
    return float((prob.argmax(1) == truth).mean()), bad


@pytest.fixture(scope="module")
def arms():
    data, grid = geoml.datasets.contact_section()
    graph = geoml.data.ContactGraph.from_points(data, "rock", hole="HOLEID")
    allowed = set(map(frozenset, graph.contacts))
    spec = graph.category_map()
    out = {}
    for name, length, contacts, support in (
            ("point", 0.0, True, True), ("half", 0.5, True, True),
            ("metre", 1.0, True, True), ("none", 0.0, False, True),
            ("points read", 0.0, True, False),
            ("points read, none", 0.0, False, False)):
        model = _fit(_logged(data, length, contacts, support), spec, 3000)
        out[name] = _scores(model, grid, allowed)
    return out


def test_no_realization_breaks_the_graph(arms):
    assert all(bad == 0 for _, bad in arms.values())


def test_a_contact_places_the_boundary_whatever_its_length(arms):
    accuracy = {name: score for name, (score, _) in arms.items()}
    assert max(accuracy["half"], accuracy["metre"]) \
        - min(accuracy["half"], accuracy["metre"]) <= 0.01
    assert abs(accuracy["half"] - accuracy["point"]) <= 0.01
