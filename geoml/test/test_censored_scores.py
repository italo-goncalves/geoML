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
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""Censored entries in the scores, the measurement check and the figures.

A censored entry's number is a detection limit, not a value: every score,
PIT and calibration leaves it out, the prediction writes the probability
the model gives its side of the limit instead (`plimit_*`), and the
histograms draw it apart. Design record `docs/censoring-and-em.md`.
"""
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

import geoml
import geoml.likelihood as lk
import geoml.warping as wp
from geoml.plots import prepare


@pytest.fixture(scope="module")
def walker():
    point, _ = geoml.datasets.walker()
    values = np.asarray(point.variables["V"].measurements.values, float)
    limit = float(np.quantile(values, 0.3))
    below = values < limit
    point.add_continuous_variable(
        "Vc", np.where(below, limit, values), censoring=-(below * 1.0))
    geoml.set_seed(1234)
    gp = geoml.latent.BasicGP(geoml.latent.BasicInput(
        geoml.data.inducing.from_kmeans(point, 30, seed=1),
        transform=geoml.transform.Isotropic(30.0)), size=1)
    model = geoml.models.VGPNetwork(
        point, "Vc", lk.Gaussian(wp.ChainedWarping(
            wp.BoxCox(1, shift=1.0), wp.ZScore(1))), gp,
        options=geoml.models.GPOptions(verbose=False))
    model.train_full(300)
    model.predict(point, n_sim=20)
    return point, model, limit, below


def test_a_censored_entry_is_no_measured_truth(walker):
    point, _, _, below = walker
    _, has_value, _ = geoml.models._measured_truth(point.variables["Vc"])
    np.testing.assert_array_equal(has_value[:, 0], ~below)


def test_the_prediction_writes_the_limits_side_not_a_pit(walker):
    point, model, limit, below = walker
    pit = np.asarray(point.get_metadata("pit_Vc"), float)
    assert np.all(np.isnan(pit[below]))
    assert np.all(np.isfinite(pit[~below]))
    side = np.asarray(point.get_metadata("plimit_Vc"), float)
    assert np.all(np.isnan(side[~below]))
    assert np.all((side[below] >= 0) & (side[below] <= 1))
    # the model puts more of its samples below the limit where the data
    # said the ground was below it than where a value above it was held
    samples = model.predict_measurements(point, n_sim=10, n_nodes=4)["Vc"]
    elsewhere = np.mean(samples[~below, 0, :] < limit)
    assert np.mean(side[below]) > elsewhere
    warped = np.asarray(point.get_metadata("warped_Vc_0"), float)
    assert np.all(np.isnan(warped[below]))


def test_an_entry_censored_above_reads_the_upper_side(walker):
    _, model, _, _ = walker
    point, _ = geoml.datasets.walker()
    values = np.asarray(point.variables["V"].measurements.values, float)
    high = float(np.quantile(values, 0.9))
    above = values > high
    point.add_continuous_variable(
        "Vc", np.where(above, high, values), censoring=above * 1.0)
    model.predict(point, n_sim=20)
    side = np.asarray(point.get_metadata("plimit_Vc"), float)
    assert np.all(np.isnan(side[~above]))
    # more of the samples lie above where the data said so than elsewhere
    samples = model.predict_measurements(point, n_sim=10, n_nodes=4)["Vc"]
    assert np.mean(side[above]) > np.mean(samples[~above, 0, :] > high)


def test_the_scores_count_only_values(walker):
    point, model, _, below = walker
    scores = geoml.models.score_measurements(model, point, n_sim=5,
                                             n_nodes=4)
    assert int(scores["n"].iloc[0]) == int((~below).sum())


def test_the_figures_compare_values_only(walker):
    point, _, _, below = walker
    measured = prepare.uncensored(point.variables["Vc"])
    assert np.all(np.isnan(measured[below]))
    assert np.all(np.isfinite(measured[~below]))
    panel = prepare.spread_check(point, "Vc", bins=4)[0]
    assert sum(panel["count"]) == int((~below).sum())


def test_the_histogram_draws_censored_entries_apart(walker):
    point, _, limit, below = walker
    figure = geoml.plots.Explorer(point, continuous="Vc").histogram()
    panel = figure.axes[0]
    hatched = [bar for bar in panel.patches if bar.get_hatch()]
    assert sum(bar.get_height() for bar in hatched) == below.sum()
    occupied = [bar for bar in hatched if bar.get_height() > 0]
    assert len(occupied) == 1
    assert occupied[0].get_x() - 1e-9 <= limit <= occupied[0].get_x() \
        + occupied[0].get_width()
    plain = [bar for bar in panel.patches if not bar.get_hatch()]
    assert sum(bar.get_height() for bar in plain) == (~below).sum()
    (box,) = panel.texts
    values = np.asarray(point.variables["Vc"].measurements.values, float)
    summary = prepare.summary_statistics(values[~below])
    assert box.get_text() == "\n".join(prepare.statistics_lines(summary))


def test_the_interactive_histogram_draws_censored_entries_apart(walker):
    point, _, _, below = walker
    figure = geoml.plots.Interactive(point, continuous="Vc").histogram()
    censored = [t for t in figure.data if t.name == "censored, at its limit"]
    assert len(censored) == 1
    assert len(censored[0].x) == below.sum()
    assert censored[0].marker.pattern.shape == "/"
    others = [t for t in figure.data
              if t.type == "histogram" and t not in censored]
    assert sum(len(t.x) for t in others) == (~below).sum()


def test_a_histogram_without_censoring_is_drawn_as_before():
    point, _ = geoml.datasets.walker()
    figure = geoml.plots.Explorer(point, continuous="V").histogram()
    assert not [bar for bar in figure.axes[0].patches if bar.get_hatch()]
    figure = geoml.plots.Interactive(point, continuous="V").histogram()
    assert not [t for t in figure.data if t.name == "censored, at its limit"]
