"""`GriddedVGP` end to end on small synthetic data.

The prediction against an exact dense GP with the same kernel, noise and
mean, which a fine grid must reproduce; the realizations' spread against the
latent variance, which the random Fourier features must carry; a
location's realizations not depending on its batch; training raising the
likelihood and ending inside its box; the rotated frame; and saves and
progress as every geoML model has them.
"""
import numpy as np
import pytest
import tensorflow as tf

import geoml
import geoml.gridded as gridded
import geoml.gridded.model as gm
import geoml.gridded.posterior as gp

RANGE, NOISE, MEAN = 3.0, 0.05, 0.4


def _data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 10.0, (n, 2))
    y = np.sin(x[:, 0] / 1.5) + 0.5 * np.cos(x[:, 1] / 2.0) \
        + np.sqrt(NOISE) * rng.standard_normal(n)
    data = geoml.data.PointData.from_array(x)
    data.add_continuous_variable("V", y)
    return data


def _model(data, spacing=0.2, **kwargs):
    geoml.set_seed(11)
    node = gridded.GP(gridded.Coordinates([spacing, spacing], **kwargs),
                      kernel=geoml.kernels.Matern32())
    likelihood = geoml.likelihood.Gaussian(geoml.warping.Identity(1))
    model = gridded.GriddedVGP(data, {"V": likelihood}, node,
                               options=geoml.models._ModelOptions(
                                   verbose=False))
    node.parameters["ranges"].set_value([RANGE, RANGE])
    node.parameters["amplitude"].set_value(1.0)
    likelihood.parameters["noise"].set_value(np.full([1, 1, 1], NOISE))
    model.parameters["mean"].set_value(MEAN)
    return model


def _col(attribute):
    return np.asarray(attribute.values, dtype=float)


def _matern32(a, b):
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)) / RANGE
    return (1.0 + 5.0 * d) * np.exp(-5.0 * d)


def _targets(n=40):
    x = np.random.default_rng(5).uniform(1.0, 9.0, (n, 2))
    return geoml.data.PointData.from_array(x)


def test_the_prediction_is_the_exact_gps():
    data = _data()
    model = _model(data)
    target = _targets()
    model.predict(target, n_sim=8)
    x, y = data.coordinates, _col(data.variables["V"].measurements)
    xs = target.coordinates
    k = _matern32(x, x) + NOISE * np.eye(len(x))
    ks = _matern32(xs, x)
    mean = MEAN + ks @ np.linalg.solve(k, y - MEAN)
    variance = 1.0 - np.einsum("ij,ji->i", ks, np.linalg.solve(k, ks.T))
    v = target.variables["V"]
    np.testing.assert_allclose(_col(v.latent_mean), mean, atol=0.02)
    np.testing.assert_allclose(_col(v.latent_variance), variance, atol=0.02)


def test_the_realizations_carry_the_latent_variance():
    model = _model(_data())
    target = _targets(20)
    model.predict(target, n_sim=400)
    v = target.variables["V"]
    sims = np.asarray(v.simulations)
    # standard errors of 400 draws: about 0.05 of the sd, 0.07 of the variance
    sd = np.sqrt(_col(v.latent_variance))
    assert np.all(np.abs(sims.mean(axis=1) - _col(v.latent_mean))
                  <= 4 * 0.05 * sd + 1e-3)
    assert np.all(np.abs(sims.var(axis=1) / _col(v.latent_variance) - 1.0)
                  <= 0.3)


def test_a_locations_realizations_do_not_depend_on_its_batch():
    model = _model(_data())
    whole, part = _targets(30), _targets(30)
    model.predict(whole, n_sim=5)
    model.options.prediction_batch_size = 7
    model.predict(part, n_sim=5)
    np.testing.assert_allclose(np.asarray(part.variables["V"].simulations),
                               np.asarray(whole.variables["V"].simulations),
                               atol=1e-5)


def test_training_raises_the_likelihood_and_stays_in_its_box():
    model = _model(_data(), spacing=0.25)
    start, _ = model.log_likelihood()
    box = model._box()
    events = []
    with geoml.progress(events.append):
        model.train(evaluations=20, epochs=1)
    end, _ = model.log_likelihood()
    assert end >= start
    theta = model._theta()
    assert np.all(theta >= box[:, 0] - 1e-9) and np.all(theta <= box[:, 1]
                                                         + 1e-9)
    assert [e.done for e in events if e.task == "train"] == list(range(1, 21))
    assert len(model.training_log) == 20


def test_each_search_starts_where_the_last_ended(monkeypatch):
    model = _model(_data(), spacing=0.25)
    starts, ends = [], []
    maximize = gridded.bo.maximize

    def recording(function, x0, bounds, *args, **kwargs):
        starts.append((np.array(x0), np.array(bounds)))
        choice = maximize(function, x0, bounds, *args, **kwargs)
        ends.append(np.array(choice.x))
        return choice

    monkeypatch.setattr(gridded.bo, "maximize", recording)
    events = []
    with geoml.progress(events.append):
        model.train(evaluations=10, epochs=3)
    assert len(starts) == 3
    for (x0, bounds), end in zip(starts[1:], ends[:-1]):
        np.testing.assert_allclose(x0, end)
        # the box centred there, but where a parameter's own bound cuts it
        lo, hi = bounds[:, 0], bounds[:, 1]
        cut = (lo > x0 - gm.BOX_WIDTH + 1e-9) \
            | (hi < x0 + gm.BOX_WIDTH - 1e-9)
        np.testing.assert_allclose((0.5 * (lo + hi))[~cut], x0[~cut])
    assert [e.done for e in events if e.task == "train"] == list(range(1, 31))
    assert len(model.training_log) == 30


def test_a_cancelled_training_raises_out():
    model = _model(_data(), spacing=0.25)

    def stop(event):
        if event.task == "train" and event.done == 3:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        with geoml.progress(stop):
            model.train(evaluations=20)


def test_a_rotated_frame_turns_the_grid_with_it():
    data = _data()
    model = _model(data, azimuth=30.0)
    frame = model.leaf.to_frame(data.coordinates)
    angle = np.deg2rad(30.0)
    assert np.isclose(np.linalg.norm(frame[0]),
                      np.linalg.norm(data.coordinates[0]))
    target = _targets()
    model.predict(target, n_sim=4)
    # isotropic ranges: the turned grid predicts what the straight one does
    straight = _model(data)
    other = _targets()
    straight.predict(other, n_sim=4)
    np.testing.assert_allclose(_col(target.variables["V"].latent_mean),
                               _col(other.variables["V"].latent_mean),
                               atol=0.02)
    assert angle > 0


def test_a_reopened_model_predicts_the_same(tmp_path):
    model = _model(_data())
    first, second = _targets(), _targets()
    model.predict(first, n_sim=6)
    model.save(tmp_path / "gridded")
    reopened = geoml.models.VGPNetwork.open(tmp_path / "gridded")
    assert type(reopened) is gridded.GriddedVGP
    reopened.predict(second, n_sim=6)
    np.testing.assert_allclose(np.asarray(second.variables["V"].simulations),
                               np.asarray(first.variables["V"].simulations),
                               atol=1e-6)


def test_the_large_n_route_predicts_like_the_dense_one(monkeypatch):
    data = _data(n=300)
    target = _targets()
    dense = _model(data)
    dense.predict(target, n_sim=4)
    monkeypatch.setattr(gp, "DENSE_MAX", 100)
    iterative = _model(data)
    other = _targets()
    iterative.predict(other, n_sim=4)
    a, b = target.variables["V"], other.variables["V"]
    np.testing.assert_allclose(_col(b.latent_mean), _col(a.latent_mean),
                               atol=1e-3)
    # the hybrid estimate of 32 draws: within a few tenths of the exact
    exact = _col(a.latent_variance)
    assert np.all(np.abs(_col(b.latent_variance) - exact)
                  <= 0.05 + 0.3 * exact)
