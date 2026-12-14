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
"""`CensoredSimplex` trained by stochastic EM (stage 8 of
`docs/censoring-and-em.md`).

The completion is checked against brute force: latent rows drawn from the
model, pushed through the warping, and kept where they reproduce the
observed composition -- an exact zero exactly, a positive part within a
narrow window. The completed rows must have their distribution, for a
remainder shared by missing parts, for zeros, for both, for nothing left,
and through links that mix the parts. Then the model: the links that mix
are taken and refused by the exact route, the driver trains on completed
rows and puts the compositions back, and an elementwise chain is left to
the exact route unless forced.
"""
import warnings

import numpy as np
import pytest
import tensorflow as tf

import geoml
import geoml.likelihood as lk
import geoml.warping as wp
from geoml.stats.censored_sem import SimplexCompletion

D = 3
SCALE = np.array([[0.5, 0.3, 0.2]])
SD = np.array([0.5, 0.6, 0.7])

ROWS = {
    "missing": [0.4, np.nan, np.nan],
    "zero": [0.6, 0.4, 0.0],
    "zero_missing": [0.4, 0.0, np.nan],
    "nothing_left": [1.0, np.nan, np.nan],
    # censored: the second part below 0.05, above 0.15, or the last two
    # both below limits that together hold more than is left
    "below": [0.4, 0.05, np.nan],
    "above": [0.4, 0.15, np.nan],
    "only_below": [0.6, 0.25, 0.3],
}
CODES = {
    "below": [0, -1, 0],
    "above": [0, 1, 0],
    "only_below": [0, -1, -1],
}


def _likelihood(alpha, mixing=False):
    geoml.set_seed(3)
    if alpha < 1:
        simplex = wp.PowerSimplex(D, alpha=alpha)
    else:
        simplex = wp.ScaledSimplex(D)
    simplex.scale = tf.constant(SCALE, tf.float64)
    if mixing:
        rotation = wp.Rotation(D, fixed=True)
        rotation.initialize(
            np.random.default_rng(0).standard_t(3, (300, D)))
        warping = wp.ChainedWarping(
            simplex, wp.SinhArcsinh(D, skewness=0.4, tailweight=1.3),
            rotation)
    else:
        warping = simplex
    likelihood = lk.CensoredSimplex(warping)
    likelihood.parameters["noise"].set_value((SD ** 2)[None, :, None])
    return likelihood


def _narrowing_likelihood(alpha):
    """The simplex warping and a PCA from D parts to D - 1, fitted to the
    forward values of compositions as `initialize` fits it."""
    geoml.set_seed(3)
    if alpha < 1:
        simplex = wp.PowerSimplex(D, alpha=alpha)
    else:
        simplex = wp.ScaledSimplex(D)
    simplex.scale = tf.constant(SCALE, tf.float64)
    x = np.random.default_rng(0).dirichlet(8 * SCALE.ravel(), 400)
    pca = wp.PCA(D, D - 1)
    pca.initialize(simplex.forward(tf.constant(x, tf.float64))[0].numpy())
    likelihood = lk.CensoredSimplex(wp.ChainedWarping(simplex, pca))
    likelihood.parameters["noise"].set_value(
        (SD[:D - 1] ** 2)[None, :, None])
    return likelihood


def _brute_force(likelihood, row, f, n=1_500_000, window=0.01, codes=None):
    rng = np.random.default_rng(5)
    sd = np.sqrt(likelihood.parameters["noise"].get_value().numpy().ravel())
    z = f + sd * rng.standard_normal((n, len(sd)))
    w = likelihood._links_chain.backward(tf.constant(z, tf.float64)).numpy()
    x = likelihood._simplex.backward(tf.constant(w, tf.float64)).numpy()
    keep = np.ones(n, bool)
    codes = [0] * D if codes is None else codes
    for k, v in enumerate(row):
        if np.isnan(v):
            continue
        if codes[k] < 0:
            keep &= x[:, k] < v
        elif codes[k] > 0:
            keep &= x[:, k] > v
        elif v in (0.0, 1.0):
            keep &= x[:, k] == v
        else:
            keep &= np.abs(x[:, k] - v) < window
    return w[keep], x[keep]


def _completed(likelihood, row, f, chains=3000, sweeps=300, codes=None):
    row = np.asarray(row)
    state = SimplexCompletion(
        likelihood, np.tile(np.nan_to_num(row), (chains, 1)),
        np.tile(np.isfinite(row) * 1.0, (chains, 1)),
        None if codes is None else np.tile(codes, (chains, 1)))
    w = state.complete(np.tile(f, (chains, 1)), np.random.default_rng(1),
                       sweeps=sweeps)
    x = likelihood._simplex.backward(tf.constant(w, tf.float64)).numpy()
    return w, x


@pytest.mark.parametrize("alpha, mixing, case, f", [
    (1.0, False, "missing", [0.3, -0.1, -0.4]),
    (1.0, False, "zero", [0.3, -0.1, -0.4]),
    (1.0, False, "nothing_left", [0.3, -0.1, -0.4]),
    (1.0, False, "zero_missing", [0.0, -1.0, 1.0]),
    (0.5, False, "missing", [0.3, -0.1, -0.4]),
    (0.5, False, "zero", [0.3, -0.1, -0.4]),
    (0.5, True, "missing", [0.3, -0.1, -0.4]),
    (1.0, False, "below", [0.0, -1.0, 0.5]),
    (1.0, False, "above", [0.3, -0.1, -0.4]),
    (0.5, False, "below", [0.0, -1.0, 0.5]),
    (0.5, True, "above", [0.3, -0.1, -0.4]),
    (1.0, False, "only_below", [0.3, 0.2, 0.1]),
    (0.5, True, "only_below", [0.3, 0.2, 0.1]),
])
def test_the_completed_rows_are_the_brute_force_ones(alpha, mixing, case, f):
    likelihood = _likelihood(alpha, mixing)
    row = ROWS[case]
    codes = CODES.get(case)
    # zeros are rarer at a power of one half
    w_ref, x_ref = _brute_force(likelihood, row, np.asarray(f),
                                n=5_000_000 if alpha < 1 else 1_500_000,
                                codes=codes)
    assert len(w_ref) > 2000
    w, x = _completed(likelihood, row, np.asarray(f), codes=codes)
    error = np.sqrt(w_ref.var(0) / len(w_ref) + w.var(0) / len(w))
    assert np.all(np.abs(w.mean(0) - w_ref.mean(0)) < 4 * error)
    assert np.all(np.abs(w.std(0) / w_ref.std(0) - 1) < 0.1)
    # what the parts not assayed or censored come back as, to within the
    # window the brute force keeps a positive part in
    missing = np.isnan(row) | (np.asarray(codes or [0] * D) != 0)
    error = np.sqrt(x_ref.var(0) / len(x_ref) + x.var(0) / len(x)) + 2.5e-4
    assert np.all(np.abs(x.mean(0) - x_ref.mean(0))[missing]
                  < 4 * error[missing])


@pytest.mark.parametrize("alpha, case, f", [
    # latents where the brute force keeps enough rows of each pattern
    (1.0, "missing", [0.3, -0.2]),
    (1.0, "zero", [-2.5, 0.0]),
    (1.0, "nothing_left", [-2.0, -3.0]),
    (1.0, "below", [3.0, -1.5]),
    (0.5, "missing", [0.3, -0.2]),
    (0.5, "zero_missing", [3.0, -2.5]),
])
def test_a_link_dropping_a_dimension_is_completed_exactly(alpha, case, f):
    """A PCA from D parts to D - 1 drops a direction of one sign: the
    latent rows it goes back to lie on a plane the shift crosses once, and
    the completion, pinned to it, has the brute force's distribution."""
    likelihood = _narrowing_likelihood(alpha)
    row = ROWS[case]
    codes = CODES.get(case)
    w_ref, x_ref = _brute_force(likelihood, row, np.asarray(f),
                                n=5_000_000 if alpha < 1 else 1_500_000,
                                codes=codes)
    assert len(w_ref) > 2000
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        w, x = _completed(likelihood, row, np.asarray(f), codes=codes)
    # pinned, an observed part's latent value is exact, where the brute
    # force keeps it in a window: its mean off by up to a tenth of the
    # window's reach in the latent
    error = np.sqrt(w_ref.var(0) / len(w_ref) + w.var(0) / len(w))
    assert np.all(np.abs(w.mean(0) - w_ref.mean(0)) < 4 * error + 2e-3)
    # beyond what the window alone spreads an observed part over
    spread = w_ref.std(0) > 0.05
    assert np.all(np.abs(w.std(0)[spread] / w_ref.std(0)[spread] - 1) < 0.1)
    missing = np.isnan(row) | (np.asarray(codes or [0] * D) != 0)
    error = np.sqrt(x_ref.var(0) / len(x_ref) + x.var(0) / len(x)) + 2.5e-4
    assert np.all(np.abs(x.mean(0) - x_ref.mean(0))[missing]
                  < 4 * error[missing])


def test_a_dropped_direction_of_mixed_sign_takes_the_data_spread():
    """Where the direction a narrowing link drops is not one a shift
    crosses with every part, the completion gives it the spread the data
    left there, and says so."""
    likelihood = _narrowing_likelihood(1.0)
    pca = likelihood._links[0]
    # a basis whose dropped axis is turned off the plane's normal
    turn = np.array([[0.8, -0.5, 0.33]])
    turn /= np.linalg.norm(turn)
    kept = np.linalg.svd(np.eye(D) - turn.T @ turn)[0][:, :D - 1]
    pca.eigvecs = tf.constant(kept, tf.float64)
    pca.dropped_eigvecs = turn.T
    pca.dropped_eigvals = np.array([0.04])
    y = np.array([[0.4, np.nan, np.nan]] * 50)
    state = SimplexCompletion(likelihood, np.nan_to_num(y),
                              np.isfinite(y) * 1.0)
    with pytest.warns(UserWarning, match="both signs"):
        w = state.complete(np.zeros((50, D - 1)), np.random.default_rng(0),
                           sweeps=20)
    assert np.all(np.isfinite(w))


def test_a_completed_row_reproduces_what_was_observed():
    likelihood = _likelihood(0.5)
    y = np.array([[0.4, 0.0, 0.6], [0.4, 0.0, 0.0], [0.5, 0.2, 0.0],
                  [1.0, 0.0, 0.0]])
    has_value = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 0], [1, 0, 0]],
                         dtype=float)
    state = SimplexCompletion(likelihood, y, has_value)
    w = state.complete(np.zeros((4, D)), np.random.default_rng(0),
                       sweeps=20)
    x = likelihood._simplex.backward(tf.constant(w, tf.float64)).numpy()
    held = has_value == 1
    np.testing.assert_allclose(x[held], y[held], atol=1e-8)
    # the parts not assayed take what the observed ones leave
    np.testing.assert_allclose(x.sum(1), 1.0, atol=1e-8)
    assert x[2, 1] + x[2, 2] == pytest.approx(0.5, abs=1e-8)
    assert x[3, 1] == x[3, 2] == 0.0


def test_a_censored_part_comes_back_on_its_side_of_its_limit():
    likelihood = _likelihood(0.5)
    y = np.array([[0.4, 0.05, np.nan], [0.4, 0.15, np.nan],
                  [0.6, 0.25, 0.3], [0.7, 0.3, np.nan]])
    has_value = np.isfinite(y) * 1.0
    codes = np.array([[0, -1, 0], [0, 1, 0], [0, -1, -1], [0, -1, 0]])
    state = SimplexCompletion(likelihood, np.nan_to_num(y), has_value,
                              codes)
    rng = np.random.default_rng(0)
    for _ in range(30):
        w = state.complete(rng.normal(size=(4, D)), rng, sweeps=5)
        x = likelihood._simplex.backward(tf.constant(w, tf.float64)).numpy()
        np.testing.assert_allclose(x[:, 0], y[:, 0], atol=1e-8)
        np.testing.assert_allclose(x.sum(1), 1.0, atol=1e-8)
        assert x[0, 1] < 0.05 and x[1, 1] > 0.15
        assert x[2, 1] < 0.25 and x[2, 2] < 0.3
        # under a limit above what is left, the part shares it freely
        assert 0.0 <= x[3, 1] <= 0.3


def test_rows_with_nothing_left_are_drawn_by_gibbs_where_the_links_are_affine():
    likelihood = _likelihood(1.0)
    y = np.array([[0.6, 0.4, 0.0], [1.0, 0.0, 0.0], [0.4, 0.2, np.nan]])
    state = SimplexCompletion(likelihood, np.nan_to_num(y),
                              np.isfinite(y) * 1.0)
    state.complete(np.zeros((3, D)), np.random.default_rng(0))
    # the Metropolis steps tune only where a row shares a remainder
    assert np.isnan(state.rate[0]) and np.isfinite(state.rate[3])


# --------------------------------------------------------------------------- #
# in a model
# --------------------------------------------------------------------------- #
def _fractions(n, seed):
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0.0, 100.0, (n, 2))
    d2 = ((coords[:, None] - coords[None]) ** 2).sum(-1)
    chol = np.linalg.cholesky(np.exp(-d2 / (2 * 25.0 ** 2))
                              + 1e-6 * np.eye(n))
    latent = chol @ rng.standard_normal((n, D)) \
        + 0.6 * rng.standard_normal((n, D))
    warping = wp.PowerSimplex(D, alpha=0.5)
    warping.scale = tf.constant(SCALE, tf.float64)
    x = warping.backward(tf.constant(latent, tf.float64)).numpy()
    x[x < 1e-12] = 0.0
    x[:5, 1] = np.nan
    x[5:8, 1:] = np.nan
    return coords, x


def _model(links, size=D):
    coords, x = _fractions(60, 2)
    point = geoml.data.PointData.from_array(coords, ["x", "y"])
    point.add_mass_fraction_variable("m", list("abc"), x)
    inducing = geoml.data.PointData.from_array(
        np.random.default_rng(1).uniform(0.0, 100.0, (10, 2)), ["x", "y"])
    geoml.set_seed(1234)
    gp = geoml.latent.BasicGP(geoml.latent.BasicInput(
        inducing, transform=geoml.transform.Isotropic(30.0)), size=size)
    likelihood = lk.CensoredSimplex(wp.ChainedWarping(
        wp.PowerSimplex(D, alpha=0.5), *links))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = geoml.models.VGPNetwork(
            point, "m", likelihood, gp,
            options=geoml.models.GPOptions(verbose=False,
                                           training_samples=8))
    return model


def test_links_that_mix_are_taken_and_the_exact_route_refuses_them():
    model = _model([wp.ZScore(D), wp.RobustPCA(D)])
    assert not model.likelihoods[0].em_exact()
    # every row holding a part is kept, however many it misses
    assert (model.has_value[5:8, 0] == 1).all()
    with pytest.raises(ValueError, match="train_sem"):
        model.train_full(2)


def test_stochastic_em_trains_on_completed_rows_and_puts_them_back():
    model = _model([wp.ZScore(D), wp.RobustPCA(D)])
    y, has_value = model.y.copy(), model.has_value.copy()
    seen = []

    def callback(cycle, m):
        seen.append((m.y.copy(), m.has_value.copy()))

    model._stochastic_em(3, 10, callback=callback)
    log = np.asarray(model.training_log)
    assert len(log) == 30 and np.isfinite(log).all()
    completed, weights = seen[-1]
    assert np.isfinite(completed).all()
    assert (weights[np.any(has_value > 0, axis=1)] == 1).all()
    # the compositions are back, and with them the exact route's refusal
    np.testing.assert_array_equal(model.y, y)
    np.testing.assert_array_equal(model.has_value, has_value)
    assert not model.likelihoods[0]._completed
    with pytest.raises(ValueError, match="train_sem"):
        model.train_full(1)


def test_a_link_dropping_a_dimension_trains_by_stochastic_em():
    """`PCA(D, D - 1)` after the simplex warping, the chain GeoScape's run
    was refused with: taken, trained on rows pinned to its plane, and
    predicted."""
    # the PCA first, so that the plane stays where it is while the ZScore
    # after it trains
    model = _model([wp.PCA(D, D - 1), wp.ZScore(D - 1)], size=D - 1)
    assert not model.likelihoods[0].em_exact()
    assert model.likelihoods[0].completion_coordinates() \
        == "the latent row after PowerSimplex"
    seen = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model._stochastic_em(2, 5, callback=lambda cycle, m:
                             seen.append(m.y.copy()))
    assert np.isfinite(model.training_log).all()
    pca = model.likelihoods[0]._links[0]
    # every completed row on the plane the PCA goes back to
    w = seen[-1][np.any(model.has_value > 0, axis=1)]
    u = pca.dropped_directions()[0]
    origin = np.asarray(pca.mean).ravel()
    np.testing.assert_allclose((w - origin) @ u, 0.0, atol=1e-8)
    model.predict(model.data, n_sim=4)
    m = model.data.variables["m"]
    total = sum(np.asarray(m.components[k].prediction.values)
                for k in "abc")
    np.testing.assert_allclose(total, 1.0, atol=1e-8)


def test_an_elementwise_chain_is_left_to_the_exact_route_unless_forced():
    model = _model([wp.ZScore(D)])
    assert model.likelihoods[0].em_exact()
    with pytest.raises(ValueError, match="already scores its censored"):
        model._stochastic_em(1, 2)
    model._stochastic_em(2, 3, force=True)
    model.train_full(2)
    assert np.isfinite(model.training_log).all()


def _censored_model(rows, parts="c"):
    """`_model`'s data with `parts` held below their own values at `rows`."""
    coords, x = _fractions(60, 2)
    point = geoml.data.PointData.from_array(coords, ["x", "y"])
    point.add_mass_fraction_variable("m", list("abc"), x)
    for part in parts:
        # a censored entry holds its limit: only where the part is assayed
        codes = np.zeros(60)
        codes[[r for r in rows if np.isfinite(x[r, "abc".index(part)])]] = -1
        point.variables["m"].components[part].set_censoring(codes)
    inducing = geoml.data.PointData.from_array(
        np.random.default_rng(1).uniform(0.0, 100.0, (10, 2)), ["x", "y"])
    gp = geoml.latent.BasicGP(geoml.latent.BasicInput(
        inducing, transform=geoml.transform.Isotropic(30.0)), size=D)
    return geoml.models.VGPNetwork(
        point, "m", lk.CensoredSimplex(wp.ChainedWarping(
            wp.PowerSimplex(D, alpha=0.5), wp.ZScore(D))), gp,
        options=geoml.models.GPOptions(verbose=False))


def _rows():
    # rows 0-4 miss part b, so c shares what a and b leave; from row 8 on
    # every part is assayed and the unseen parts are what a leaves
    x = _fractions(60, 2)[1]
    shared = [r for r in range(5) if x[r, 2] > 0.01]
    closed = [r for r in range(8, 60) if x[r, 1] > 0.01 and x[r, 2] > 0.01]
    return shared, closed[:3]


def test_a_limit_the_assayed_parts_allow_is_kept():
    shared, _ = _rows()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", message="(?!.*rule out)")
        model = _censored_model(shared)
    assert (model.has_value[shared, 2] == 1).all()


@pytest.mark.parametrize("parts", ["c", "bc"])
def test_limits_the_assayed_parts_rule_out_are_read_as_not_assayed(parts):
    # one part below its own value, or two below theirs: the limits hold
    # exactly what a leaves, and parts below them cannot
    shared, closed = _rows()
    with pytest.warns(UserWarning, match="3 row.* rule out"):
        model = _censored_model(shared + closed, parts)
    columns = ["abc".index(p) for p in parts]
    assert (model.has_value[np.ix_(closed, columns)] == 0).all()
    assert (model.has_value[closed, 0] == 1).all()
    assert (model.has_value[shared, 2] == 1).all()


def test_forced_stochastic_em_completes_a_limit_on_its_side():
    model = _model([wp.ZScore(D)])
    variable = model.data.variables["m"]
    held = variable.components["c"].measurements.values
    # rows missing another part: in a closed row with nothing else unseen
    # the part is what the others leave, its own value, and a limit below
    # it cannot be met
    other = variable.components["b"].measurements.values
    rows = np.flatnonzero((np.nan_to_num(held) > 0.01) & np.isnan(other))
    assert len(rows) >= 3
    codes = np.zeros(len(held))
    codes[rows] = -1
    variable.components["c"].set_censoring(codes)
    limits = held[rows]
    seen = []
    model._stochastic_em(1, 2, force=True,
                         callback=lambda cycle, m: seen.append(m.y.copy()))
    w = seen[-1][rows]
    x = model.likelihoods[0]._simplex.backward(
        tf.constant(w, tf.float64)).numpy()
    assert np.all(x[:, 2] < limits)
