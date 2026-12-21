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

"""`CategoryMapIndicator` reading a mass-fraction variable: the reduction
to the rock type at points, and a support read through its points'
probabilities (docs/category-maps.md)."""

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf

import geoml
import geoml.latent as latent
import geoml.likelihood as lk
import geoml.transform as tr

LABELS = list("ABCD")


def _as_fractions(data):
    """The section's rock type as a mass fraction: one class whole, a
    contact half of each of its two."""
    rock = data.variables["rock"]
    a = np.asarray(rock.measurements_a.to_numpy()).astype(str)
    b = np.asarray(rock.measurements_b.to_numpy()).astype(str)
    values = np.zeros((data.n_data, len(LABELS)))
    for i, label in enumerate(LABELS):
        values[:, i] = 0.5 * (a == label) + 0.5 * (b == label)
    coordinates = np.asarray(data.coordinates)
    out = geoml.data.PointData(
        pd.DataFrame({"X": coordinates[:, 0], "Z": coordinates[:, 1]}),
        ["X", "Z"])
    out.add_mass_fraction_variable("rock", LABELS, values)
    for name in ("HOLEID", "DEPTH"):
        out.add_metadata(name, data.get_metadata(name))
    return out


def _model(data, spec):
    geoml.set_seed(7)
    root = latent.BasicInput(
        geoml.data.Grid2D(start=[0.0, 0.0], n=[8, 5], end=[200.0, 100.0]),
        transform=tr.Isotropic(50.0))
    likelihood = lk.CategoryMapIndicator(spec)
    leaves = [latent.BasicGP(root, size=1) for _ in range(likelihood.size)]
    return geoml.models.VGPNetwork(
        data, "rock", likelihood,
        leaves[0] if len(leaves) == 1 else latent.Concatenate(*leaves),
        options=geoml.models.GPOptions(verbose=False))


@pytest.fixture(scope="module")
def section():
    data, _ = geoml.datasets.contact_section()
    graph = geoml.data.ContactGraph.from_points(data, "rock", hole="HOLEID")
    return data, graph.category_map()


def test_one_hot_fractions_at_points_give_the_rock_types_bound(section):
    data, spec = section
    rock = _model(data, spec)
    fractions = _model(_as_fractions(data), spec)
    rock.train_full(max_iter=3)
    fractions.train_full(max_iter=3)
    assert rock.training_log == fractions.training_log


def test_a_support_of_one_point_is_the_point(section):
    data, spec = section
    point = _as_fractions(data)
    supported = _as_fractions(data)
    n = supported.n_data
    supported.set_support(np.zeros((n, 1, 2)))
    a, b = _model(point, spec), _model(supported, spec)
    a.train_full(max_iter=3)
    b.train_full(max_iter=3)
    np.testing.assert_allclose(b.training_log, a.training_log, rtol=1e-9)


def test_a_support_scores_its_points_mean_probability(section):
    data, spec = section
    fractions = _as_fractions(data)
    n = fractions.n_data
    offsets = np.zeros((n, 3, 2))
    offsets[:, 0, 1], offsets[:, 2, 1] = -1.0, 1.0
    weights = np.tile([0.25, 0.5, 0.25], (n, 1))
    model = _model(fractions, spec)
    likelihood = model.likelihoods[0]
    rng = np.random.default_rng(3)
    m = 3
    mu = rng.normal(size=(n * m, likelihood.size))
    var = rng.uniform(0.1, 1.0, size=(n * m, likelihood.size))
    y, has_value = fractions.variables["rock"].get_measurements()
    support = geoml.latent.inputs._Support(
        *(tf.constant(v) for v in (offsets, weights, np.zeros((n, m)))))
    got = likelihood.log_lik(mu, var, y, has_value, support=support).numpy()
    point = np.exp(likelihood._category_log_probabilities(mu, var).numpy())
    mean = np.einsum("nm,nmk->nk", weights, point.reshape(n, m, -1))
    row = np.sum(np.where(y > 0, y * np.log(mean), 0.0), axis=1)
    # a row holding half of each of two classes on a support with extent
    # is read by its shares, as any row of fractions is: a contact's band
    # is read only where the row is a point (0.12.4)
    contact = (np.sum(y > 0, axis=1) == 2) & np.isclose(y.max(axis=1), 0.5)
    assert contact.any()
    want = np.sum(row * has_value.mean(axis=1))
    assert got == pytest.approx(want, rel=1e-12)


@pytest.fixture(scope="module")
def trained(section):
    data, spec = section
    model = _model(_as_fractions(data), spec)
    model.train_full(max_iter=300)
    return model


def _stored(variable, column):
    return np.stack([np.asarray(getattr(variable.components[x], column)
                                .values, float) for x in LABELS], axis=1)


def test_a_point_prediction_lands_in_the_fractions_columns(trained):
    target = geoml.data.Grid2D(start=[0.0, 0.0], n=[21, 11],
                               step=[10.0, 10.0])
    trained.predict(target, n_sim=8)
    rock = target.variables["rock"]
    assert type(rock).__name__ == "MassFractionVariable"
    prediction = _stored(rock, "prediction")
    assert np.allclose(prediction.sum(axis=1), 1)
    assert np.all((prediction >= 0) & (prediction <= 1))
    # at a point each realization is one category whole
    sims = np.stack([np.asarray(rock.components[x].simulations[:, :],
                                float) for x in LABELS], axis=1)
    assert set(np.unique(sims)) <= {0.0, 1.0}
    assert np.allclose(sims.sum(axis=1), 1)


def test_a_block_prediction_holds_the_share_of_its_sub_blocks(trained):
    blocks = geoml.data.Blocks2D(start=[5.0, 5.0], n=[10, 5],
                                 step=[20.0, 20.0], discretization=[4, 4])
    trained.predict(blocks, n_sim=8)
    rock = blocks.variables["rock"]
    sims = np.stack([np.asarray(rock.components[x].simulations[:, :],
                                float) for x in LABELS], axis=1)
    # sixteen sub-blocks: every share a multiple of a sixteenth
    assert np.allclose(sims * 16, np.round(sims * 16))
    assert np.allclose(sims.sum(axis=1), 1)
    prediction = _stored(rock, "prediction")
    assert np.allclose(prediction.sum(axis=1), 1)
    # somewhere a block holds more than one category
    assert np.any(np.max(sims, axis=1) < 1)
    dispersion = _stored(rock, "dispersion")
    assert np.all(np.isfinite(dispersion)) and np.all(dispersion >= 0)


# ---------------------------------------------------------------------------
# One categorical variable against the mass-fraction route (plan step 16)


def _as_shares(data):
    """The section's rock type as a rock type holding its shares: the same
    numbers `_as_fractions` gives the mass fraction."""
    fractions = _as_fractions(data)
    values = np.stack([np.asarray(fractions.variables["rock"]
                                  .components[x].measurements.values, float)
                       for x in LABELS], axis=1)
    coordinates = np.asarray(data.coordinates)
    out = geoml.data.PointData(
        pd.DataFrame({"X": coordinates[:, 0], "Z": coordinates[:, 1]}),
        ["X", "Z"])
    out.add_rock_type_variable("rock", LABELS, shares=values)
    return out


@pytest.fixture(scope="module")
def routes(section):
    data, spec = section
    shares = _model(_as_shares(data), spec)
    fractions = _model(_as_fractions(data), spec)
    shares.train_full(max_iter=100)
    fractions.train_full(max_iter=100)
    return shares, fractions


def test_a_rock_type_of_shares_trains_as_the_mass_fractions_do(routes):
    shares, fractions = routes
    np.testing.assert_allclose(shares.training_log, fractions.training_log,
                               rtol=1e-12)


def _blocks():
    return geoml.data.Blocks2D(start=[5.0, 5.0], n=[10, 5],
                               step=[20.0, 20.0], discretization=[4, 4])


def test_both_routes_give_a_block_the_same_proportions(routes):
    """A category's expected proportion of a block, its proportion in each
    realization, and the grade-tonnage of its volume read off the rock type
    are what the mass fraction gives."""
    shares, fractions = routes
    as_rock, as_fractions = _blocks(), _blocks()
    shares.predict(as_rock, n_sim=8)
    fractions.predict(as_fractions, n_sim=8)
    rock = as_rock.variables["rock"]
    mass = as_fractions.variables["rock"]
    np.testing.assert_allclose(_stored(rock, "probability"),
                               _stored(mass, "prediction"), atol=1e-10)
    for x in LABELS:
        np.testing.assert_allclose(
            np.asarray(rock.components[x].proportion[:, :], float),
            np.asarray(mass.components[x].simulations[:, :], float),
            atol=1e-12)
    # the category whose share varies most between blocks
    spread = _stored(mass, "prediction").std(axis=0)
    label = LABELS[int(np.argmax(spread))]
    cutoffs = [0.1, 0.25, 0.5, 0.75, 0.9]
    from geoml.plots import prepare
    a = prepare.grade_tonnage(as_rock, label, cutoffs=cutoffs)
    b = prepare.grade_tonnage(as_fractions, label,
                              cutoffs=cutoffs)
    assert np.any(a["tonnage"] > 0)
    np.testing.assert_allclose(a["tonnage"], b["tonnage"], atol=1e-9)
    np.testing.assert_allclose(a["grade"], b["grade"], atol=1e-9,
                               equal_nan=True)


def _neighbour_correlation(sims, nx, ny):
    """The correlation of realization residuals between face-adjacent
    blocks of an `nx x ny` lattice (x fastest), pooled over realizations."""
    r = sims - sims.mean(axis=1, keepdims=True)
    grid = r.reshape(ny, nx, -1)
    a = np.concatenate([grid[:, :-1].reshape(-1, r.shape[1]),
                        grid[:-1, :].reshape(-1, r.shape[1])])
    b = np.concatenate([grid[:, 1:].reshape(-1, r.shape[1]),
                        grid[1:, :].reshape(-1, r.shape[1])])
    return np.sum(a * b) / np.sqrt(np.sum(a ** 2) * np.sum(b ** 2))


def test_neighbouring_blocks_proportions_are_correlated_as_the_field_is(
        routes):
    """A category's proportion of a block in a realization is the share of
    the block's sub-blocks the realization gives it, so neighbouring blocks
    must be as correlated as the same shares counted from point
    realizations at their sub-blocks (design rule 1; the grade's gate is
    `test_neighbouring_blocks_are_correlated_as_the_field_is`)."""
    shares, _ = routes
    nx, ny, n_sim = 10, 5, 200
    blocks = geoml.data.Blocks2D(start=[5.0, 5.0], n=[nx, ny],
                                 step=[20.0, 20.0], discretization=[2, 2])
    shares.options.prediction_batch_size = 10 ** 9
    shares.predict(blocks, n_sim=n_sim)
    points = geoml.data.PointData.from_array(
        blocks.get_batched_coordinates(np.arange(blocks.n_data))[0])
    shares.predict(points, n_sim=n_sim)
    k = int(np.prod(blocks.discretization))
    rock, at_points = blocks.variables["rock"], points.variables["rock"]
    spread = _stored(rock, "probability").std(axis=0)
    label = LABELS[int(np.argmax(spread))]
    got = np.asarray(rock.components[label].proportion[:, :], float)
    counted = np.asarray(at_points.components[label].proportion[:, :],
                         float).reshape(blocks.n_data, k, n_sim).mean(axis=1)
    want = _neighbour_correlation(counted, nx, ny)
    assert want > 0.3          # the reference sees the field's continuity
    assert abs(_neighbour_correlation(got, nx, ny) - want) < 0.1
