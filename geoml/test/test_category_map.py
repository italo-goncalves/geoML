"""Training gates for `likelihood.CategoryMapIndicator` (docs/category-maps.md).

The synthetic section of `datasets.contact_section`, fitted as the
benchmark fits it: the built map against `CategoricalGaussianIndicator`,
which has no say over contacts, on the main case and one replicate. The map
must realize no contact its graph forbids, lose no more than 0.02 of
accuracy, and give each category its proportion of latent space. A mixed
map, briefly trained, checks persistence and the figures.

Full suite only: each case trains two models.
"""
import os

import numpy as np
import pytest

import geoml
import geoml.latent as latent
import geoml.likelihood as lk
import geoml.transform as tr

LABELS = list("ABCD")
MIXED = {"kind": "simplex", "latents": 2,
         "groups": ["A", "B", {"kind": "threshold", "groups": ["C", "D"]}],
         "contacts": [[0, 1], [1, 2]]}


def _fit(data, likelihood, iterations):
    geoml.set_seed(7)
    root = latent.BasicInput(
        geoml.data.Grid2D(start=[0.0, 0.0], n=[14, 8], end=[200.0, 100.0]),
        transform=tr.Isotropic(50.0))
    leaves = [latent.BasicGP(root, size=1) for _ in range(likelihood.size)]
    model = geoml.models.VGPNetwork(
        data, "rock", likelihood,
        leaves[0] if len(leaves) == 1 else latent.Concatenate(*leaves),
        options=geoml.models.GPOptions(verbose=False))
    model.train_full(max_iter=iterations)
    return model


def _scores(model, grid, allowed, n_sim=20):
    target = geoml.data.Grid2D(start=[0.0, 0.0], n=[101, 51],
                               step=[2.0, 2.0])
    model.predict(target, n_sim=n_sim)
    rock = target.variables["rock"]
    prob = np.stack([np.asarray(rock.components[x].probability.values,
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


@pytest.mark.parametrize("seed", [20261204, 4])
def test_the_built_map_forbids_what_its_graph_forbids(seed):
    data, grid = geoml.datasets.contact_section(seed)
    graph = geoml.data.ContactGraph.from_points(data, "rock", hole="HOLEID")
    allowed = set(map(frozenset, graph.contacts))
    mapped = _fit(data, lk.CategoryMapIndicator(graph.category_map()), 3000)
    accuracy, forbidden = _scores(mapped, grid, allowed)
    assert forbidden == 0
    plain = _fit(data, lk.CategoricalGaussianIndicator(4, bias=True), 3000)
    baseline, _ = _scores(plain, grid, allowed)
    assert accuracy >= baseline - 0.02
    likelihood = mapped.likelihoods[0]
    prior = np.exp(likelihood._category_log_probabilities(
        np.zeros((1, likelihood.size)), np.ones((1, likelihood.size)))
        .numpy())[0]
    np.testing.assert_allclose(prior, likelihood.proportions, atol=0.01)


@pytest.fixture(scope="module")
def mixed():
    data, _ = geoml.datasets.contact_section()
    return data, _fit(data, lk.CategoryMapIndicator(MIXED), 3000)


def test_a_mixed_map_holds_its_shares(mixed):
    """The anchor holds each group's share of latent space under the prior,
    read through the hard rule, at the declustered proportions."""
    _, model = mixed
    likelihood = model.likelihoods[0]
    info = likelihood._branches[0]
    weights = np.asarray(likelihood.parameters["branch_0_weights"]
                         .get_value())
    offsets = np.asarray(likelihood.parameters["branch_0_offsets"]
                         .get_value())
    f = np.random.default_rng(0).normal(size=(200_000, 2))
    hard = np.bincount(np.argmax(likelihood._units(0, f, weights, offsets),
                                 axis=1), minlength=info["n"]) / len(f)
    p = likelihood.proportions
    np.testing.assert_allclose(hard @ info["to_distinct"],
                               [p[0], p[1], p[2] + p[3]], atol=0.015)


def test_a_mixed_map_survives_a_save(mixed, tmp_path):
    data, model = mixed
    path = os.path.join(tmp_path, "model")
    model.save(path)
    again = geoml.models.VGPNetwork.open(path)
    first, second = model.likelihoods[0], again.likelihoods[0]
    assert second.category_map == MIXED
    for name, parameter in first.parameters.items():
        np.testing.assert_array_equal(
            np.asarray(parameter.get_value()),
            np.asarray(second.parameters[name].get_value()))
    anchored = [p for p in second._all_parameters
                if getattr(p, "prior", None) is not None]
    assert len(anchored) == 1
    target = geoml.data.Grid2D(start=[0.0, 0.0], n=[11, 6], step=[20.0, 20.0])
    twin = geoml.data.Grid2D(start=[0.0, 0.0], n=[11, 6], step=[20.0, 20.0])
    model.predict(target, n_sim=4)
    again.predict(twin, n_sim=4)
    for label in LABELS:
        np.testing.assert_array_equal(
            np.asarray(target.variables["rock"].components[label]
                       .probability.values),
            np.asarray(twin.variables["rock"].components[label]
                       .probability.values))


def test_the_category_map_figure_draws_every_branch(mixed):
    import matplotlib
    matplotlib.use("Agg")
    import geoml.plots.prepare as prep

    data, model = mixed
    panels = prep.category_map(model, "rock", data, resolution=41)
    assert [p["latents"] for p in panels] == [2, 1]
    assert panels[0]["region"].shape == (41, 41)
    assert set(np.unique(panels[0]["region"])) == {0, 1, 2}
    assert len(panels[0]["points"]) == np.isin(panels[0]["category"],
                                               [0, 1, 2, 3]).sum() > 0
    assert set(panels[1]["category"]) == {2, 3}
    assert list(data.variables) == ["rock"]
    figure = geoml.plots.Explorer(data, categorical="rock",
                                  model=model).category_map()
    assert len([a for a in figure.axes if a.get_visible()]) == 2
    plotly = geoml.plots.Interactive(data, categorical="rock",
                                     model=model).category_map()
    assert sum(t.type == "heatmap" for t in plotly.data) == 1
    assert len(plotly.layout.shapes) == 2


def test_category_map_refuses_another_likelihood():
    import geoml.plots.prepare as prep

    data, _ = geoml.datasets.contact_section()
    model = _fit(data, lk.CategoricalGaussianIndicator(4), 1)
    with pytest.raises(TypeError, match="CategoryMapIndicator"):
        prep.category_map(model, "rock", data)
