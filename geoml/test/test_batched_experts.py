"""Training and predicting an expert at a time (prototype, branch
`batched-experts`).

The point of contact is `latent.expert_subset`: with every expert in it,
nothing changes. Its batched twin, `latent.network.expert_slots`, computes
the experts in a fixed number of slots so that one trace serves every set.
`VGPNetwork.train_by_expert` and `predict_by_expert` are built on them. The memory and accuracy gates are experiments
(`experiments/batched_experts/`); these tests pin the plumbing.

The models here take the variance rule (`expert_weights="variance"`),
whose weight table is a sweep over the network and whose prediction at
full coverage is the plain one bit for bit; fixed weights, the default
since 0.10.6, are tested in `test_fixed_weights.py`.
"""
import numpy as np
import tensorflow as tf
import pytest

import geoml
import geoml.latent as latent
import geoml.likelihood as lk
import geoml.transform as tr
import geoml.warping as wp


def _model(n_experts=4, deep=False, kernel=None):
    geoml.set_seed(1234)
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 100, (400, 2))
    y = np.sin(x[:, 0] / 15) + np.cos(x[:, 1] / 20) + 0.1 * rng.normal(
        size=400)
    data = geoml.data.PointData.from_array(x, ["X", "Y"])
    data.add_continuous_variable("v", y)
    ip = geoml.data.inducing.from_kmeans(data, 40 * n_experts, seed=0)
    experts = geoml.data.inducing.experts(ip, n_experts, seed=0)
    root = latent.BasicInput(experts, transform=tr.Isotropic(20.0))
    leaf = latent.BasicGP(root, size=1, kernel=kernel)
    if deep:
        leaf = latent.BasicGP(leaf, size=1)
    return geoml.models.VGPNetwork(
        data, "v", lk.Gaussian(wp.ZScore(1)), leaf,
        options=geoml.models.GPOptions(verbose=False,
                                       training_batch_size=100,
                                       expert_weights="variance"))


def _targets(n=50):
    g = np.linspace(2, 98, n)
    xx, yy = np.meshgrid(g, g)
    return np.column_stack([xx.ravel(), yy.ravel()])


@pytest.mark.parametrize("deep", [False, True])
def test_every_expert_in_the_subset_changes_nothing(deep):
    a, b = _model(deep=deep), _model(deep=deep)
    a.train_full(5)
    with latent.expert_subset(range(4)):
        b.train_full(5)
    np.testing.assert_allclose(a.training_log, b.training_log, rtol=1e-12)
    pa = geoml.data.PointData.from_array(_targets(10), ["X", "Y"])
    pb = geoml.data.PointData.from_array(_targets(10), ["X", "Y"])
    a.predict(pa, n_sim=5)
    with latent.expert_subset(range(4)):
        b.predict(pb, n_sim=5)
    np.testing.assert_allclose(pa.values("v/prediction"),
                               pb.values("v/prediction"), rtol=1e-10)


def test_the_weights_of_a_location_sum_to_one():
    m = _model()
    table = m.expert_weights()
    assert table.shape == (400, 4)
    np.testing.assert_allclose(table.sum(axis=1), 1.0)
    # each location leans on the expert whose ground it is in
    assert np.median(table.max(axis=1)) > 0.5


def test_training_by_expert_moves_every_expert_and_raises_the_bound():
    m = _model()
    leaf = m.leaves[0]
    before = [np.asarray(leaf.parameters["alpha_white_%d" % k].get_value())
              for k in range(4)]
    ranges = float(np.ravel(leaf.parameters["ranges"].get_value())[0])
    record = m.train_by_expert(6, batch_size=100)
    for k in range(4):
        after = np.asarray(leaf.parameters["alpha_white_%d" % k].get_value())
        assert not np.allclose(before[k], after)
    assert float(np.ravel(leaf.parameters["ranges"].get_value())[0]) \
        != ranges
    assert record["bound"][-1] > record["bound"][0]
    assert all(j in s for j, s in enumerate(record["subsets"]))


def test_the_shared_parameters_can_wait_for_the_epoch():
    m = _model()
    record = m.train_by_expert(4, batch_size=100, global_update="epoch")
    assert record["bound"][-1] > record["bound"][0]
    with pytest.raises(ValueError, match="'round' or 'epoch'"):
        m.train_by_expert(1, global_update="sometimes")


def test_prediction_by_expert_with_full_coverage_is_the_prediction():
    m = _model()
    m.train_full(10)
    a = geoml.data.PointData.from_array(_targets(), ["X", "Y"])
    b = geoml.data.PointData.from_array(_targets(), ["X", "Y"])
    m.predict(a, n_sim=5)
    # bit for bit by set; in slots the same to rounding
    info = m.predict_by_expert(b, n_sim=5, coverage=1.0, slots=False)
    assert len(info["subsets"]) == 1
    np.testing.assert_array_equal(a.values("v/prediction"),
                                  b.values("v/prediction"))
    np.testing.assert_array_equal(a.variables["v"].get_simulations(),
                                  b.variables["v"].get_simulations())
    c = geoml.data.PointData.from_array(_targets(), ["X", "Y"])
    m.predict_by_expert(c, n_sim=5, coverage=1.0)
    np.testing.assert_allclose(a.values("v/prediction"),
                               c.values("v/prediction"), rtol=1e-10,
                               atol=1e-12)


def test_prediction_by_expert_truncates_little_and_ignores_batching():
    m = _model()
    m.train_full(10)
    a = geoml.data.PointData.from_array(_targets(), ["X", "Y"])
    b = geoml.data.PointData.from_array(_targets(), ["X", "Y"])
    m.predict(a, n_sim=5)
    info = m.predict_by_expert(b, n_sim=5, coverage=0.99, pack=False)
    assert len(info["subsets"]) > 1
    assert np.max(info["left_out"]) < 0.02
    diff = np.abs(np.asarray(a.values("v/prediction"))
                  - np.asarray(b.values("v/prediction")))
    assert np.max(diff) < 0.05
    # a location's group is its own: half the locations alone give the
    # same answer at those locations, to rounding (the batches differ in
    # shape, and a matrix product's blocking with them)
    c = geoml.data.PointData.from_array(_targets()[::2], ["X", "Y"])
    m.predict_by_expert(c, n_sim=5, coverage=0.99, pack=False)
    np.testing.assert_allclose(c.values("v/prediction"),
                               np.asarray(b.values("v/prediction"))[::2],
                               rtol=1e-12, atol=1e-14)


def test_blocks_take_the_union_of_their_sub_blocks():
    m = _model()
    m.train_full(10)
    blocks = geoml.data.Blocks2D(start=[5.0, 5.0], n=[10, 10],
                                 step=[10.0, 10.0], discretization=[2, 2])
    info = m.predict_by_expert(blocks, n_sim=5, coverage=0.99)
    assert sum(info["sizes"]) == 100
    assert np.all(np.isfinite(blocks.values("v/prediction")))


@pytest.mark.parametrize("node", ["AdditiveGP", "UncertainInputGP"])
def test_what_has_no_path_by_expert_is_refused(node):
    data = _two_variables()
    geoml.set_seed(1234)
    leaf = getattr(latent, node)(_input(data, 2), size=1)
    m = geoml.models.VGPNetwork(
        data, "v", lk.Gaussian(), leaf,
        options=geoml.models.GPOptions(verbose=False))
    with pytest.raises(ValueError, match="does not take"):
        m.train_by_expert(1)


def _deep_model(n_experts=4, propagation="independent"):
    """A GP reading the coordinates and the GP below them."""
    geoml.set_seed(1234)
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 100, (400, 2))
    y = np.sin(x[:, 0] / 15) + np.cos(x[:, 1] / 20) + 0.1 * rng.normal(
        size=400)
    data = geoml.data.PointData.from_array(x, ["X", "Y"])
    data.add_continuous_variable("v", y)
    ip = geoml.data.inducing.from_kmeans(data, 40 * n_experts, seed=0)
    experts = geoml.data.inducing.experts(ip, n_experts, seed=0)
    root = latent.BasicInput(experts, transform=tr.Isotropic(20.0))
    first = latent.BasicGP(root, size=1)
    leaf = latent.BasicGP(latent.Concatenate(root, first), size=1)
    return geoml.models.VGPNetwork(
        data, "v", lk.Gaussian(wp.ZScore(1)), leaf,
        options=geoml.models.GPOptions(
            verbose=False, training_batch_size=100,
            expert_weights="variance",
            # float64 on a card too, whose float32 products round by the
            # batch's shape
            quadrature_precision="float64",
            expert_propagation=propagation,
            # the consensus rule is the marginal rule's; the expected
            # kernel takes the independent one
            propagation="marginal" if propagation == "consensus"
            else "joint"))


def _local_values(m):
    return np.concatenate([
        np.ravel(node.parameters["%s_%d" % (name, k)].get_value())
        for node in m.leaves[0].get_unique_parents() + [m.leaves[0]]
        if isinstance(node, latent.BasicGP)
        for k in range(node.root.n_experts)
        for name in ("alpha_white", "delta", "bias")])


@pytest.mark.parametrize("build", [_model, _deep_model])
def test_the_slots_train_as_the_sets_do(build):
    a, b = build(), build()
    # one sweep of the weights, so that both keep the sets it forms
    ra = a.train_by_expert(3, batch_size=50, visits=2, slots=False,
                           weights_every=10, sampling="replacement")
    rb = b.train_by_expert(3, batch_size=50, visits=2, slots=True,
                           weights_every=10, decay="steps",
                           sampling="replacement")
    np.testing.assert_allclose(ra["bound"], rb["bound"], rtol=1e-8)
    np.testing.assert_allclose(_local_values(a), _local_values(b),
                               rtol=1e-6, atol=1e-9)
    # every set a trace of its own on one path, one for them all on the
    # other
    assert ra["traces"] == len(set(ra["subsets"])) > 1
    assert rb["traces"] == 1


def test_a_round_steps_the_shared_parameters_once_a_round():
    for update, steps in (("batch", 12), ("round", 3), ("epoch", 1)):
        m = _model()
        m.train_by_expert(1, batch_size=50, visits=3, global_update=update,
                          sampling="replacement")
        assert int(m._by_expert["shared_optimizer"].iterations) == steps
    with pytest.raises(ValueError, match="'round'"):
        m.train_by_expert(1, global_update="sometimes")


@pytest.mark.parametrize("propagation", ["independent", "consensus"])
def test_concatenated_coordinates_predict_in_slots_as_the_model_does(
        propagation):
    m = _deep_model(propagation=propagation)
    m.train_full(10)
    a = geoml.data.PointData.from_array(_targets(20), ["X", "Y"])
    b = geoml.data.PointData.from_array(_targets(20), ["X", "Y"])
    m.predict(a, n_sim=5)
    info = m.predict_by_expert(b, n_sim=5, coverage=1.0)
    assert info["slots"] == 4 and len(info["subsets"]) == 1
    # to rounding, which near a zero prediction is absolute (6.7e-13 on a
    # card)
    np.testing.assert_allclose(a.values("v/prediction"),
                               b.values("v/prediction"), rtol=1e-9,
                               atol=1e-12)
    np.testing.assert_allclose(a.variables["v"].get_simulations(),
                               b.variables["v"].get_simulations(),
                               rtol=1e-8, atol=1e-10)


def test_concatenated_coordinates_keep_the_second_layer_local():
    m = _deep_model(n_experts=6)
    m.train_full(20)
    table = m.expert_weights()
    ordered = -np.sort(-table, axis=1)
    needed = (np.cumsum(ordered, axis=1) < 0.99).sum(axis=1) + 1
    assert needed.mean() < 4
    record = m.train_by_expert(2, batch_size=50)
    # the batches differ in size, and the second shape relaxes the trace
    assert record["traces"] <= 2
    assert np.all(np.isfinite(record["bound"]))


def test_prediction_in_slots_compiles_with_xla():
    """The slots' ids are a Variable the traced prediction reads; an int32
    one sat in host memory, which XLA on a GPU could not reach. (Only a
    GPU shows it; on a CPU this checks the compiled answer.)"""
    m = _model()
    m.train_full(10)
    a = geoml.data.PointData.from_array(_targets(20), ["X", "Y"])
    b = geoml.data.PointData.from_array(_targets(20), ["X", "Y"])
    m.predict_by_expert(a, n_sim=5)
    m.options.jit_predict = True
    m.predict_by_expert(b, n_sim=5)
    # the latent moments: XLA draws its own normals from the same seed, so
    # the realizations and what is read off them differ
    np.testing.assert_allclose(a.values("v/latent_mean"),
                               b.values("v/latent_mean"), atol=1e-8)


def test_prediction_in_slots_is_prediction_by_set():
    m = _model()
    m.train_full(10)
    a = geoml.data.PointData.from_array(_targets(), ["X", "Y"])
    b = geoml.data.PointData.from_array(_targets(), ["X", "Y"])
    ia = m.predict_by_expert(a, n_sim=5, slots=False, grouping="exact")
    ib = m.predict_by_expert(b, n_sim=5, slots=True, pack=False)
    assert ia["subsets"] == ib["subsets"]
    # an absolute floor: values near zero differ in the last bits
    np.testing.assert_allclose(a.values("v/prediction"),
                               b.values("v/prediction"), rtol=1e-10,
                               atol=1e-12)
    np.testing.assert_allclose(a.variables["v"].get_simulations(),
                               b.variables["v"].get_simulations(),
                               rtol=1e-9, atol=1e-12)
    # packed, the groups merge wherever their experts fit the slots, and
    # each location only gains experts
    c = geoml.data.PointData.from_array(_targets(), ["X", "Y"])
    ic = m.predict_by_expert(c, n_sim=5)
    assert len(ic["subsets"]) < len(ib["subsets"])
    assert all(len(s) <= ic["slots"] for s in ic["subsets"])
    diff = np.abs(np.asarray(a.values("v/prediction"))
                  - np.asarray(c.values("v/prediction")))
    assert np.max(diff) < 0.05


def test_on_a_gpu_the_quadrature_counts_the_experts_a_call_computes(
        monkeypatch):
    """The quadrature's row cost, which sizes a deep network's batches,
    counts on a GPU the experts the call computes -- the slots, or the
    subset -- as the quadrature itself does; elsewhere every expert, the
    batches there being unmeasured."""
    from geoml.latent import network as _net
    # the baseline is the every-expert branch, taken where no GPU is seen
    monkeypatch.setattr(_net, "_gpu_visible", lambda: False)
    m = _model(deep=True)
    leaf = m.leaves[0]
    with m._propagation():
        every = leaf._row_bytes()
        assert every > 0
        with _net.expert_slots(_net._Slots(2, None, None)):
            assert leaf._row_bytes() == every
        monkeypatch.setattr(_net, "_gpu_visible", lambda: True)
        assert leaf._row_bytes() == every
        with _net.expert_slots(_net._Slots(2, None, None)):
            assert leaf._row_bytes() == every * 2 // 4
        with _net.expert_subset([0]):
            assert leaf._row_bytes() == every // 4


def test_a_batch_out_of_memory_by_expert_does_not_say_predict_by_expert(
        monkeypatch):
    import tensorflow as tf
    m = _model()

    def exhausted(*args, **kwargs):
        raise tf.errors.ResourceExhaustedError(None, None, "OOM")

    monkeypatch.setattr(m, "predict_raw", exhausted)
    target = geoml.data.PointData.from_array(_targets(5), ["X", "Y"])
    with pytest.raises(MemoryError) as raised:
        m.predict_by_expert(target, n_sim=4)
    assert "prediction_batch_size" in str(raised.value)
    assert "predict by expert" not in str(raised.value)
    with pytest.raises(MemoryError, match="or predict by expert"):
        m.predict(target, n_sim=4)


def test_a_prediction_by_expert_sizes_its_batches_to_the_device(
        monkeypatch):
    """GeoScape's item 44: every GP node holds `[width, rows, m, d + size]`
    arrays for the experts it computes at once -- the slots by expert,
    every expert otherwise -- which nothing counted, so a batch took
    `prediction_batch_size` rows and ran out of a GPU. A small device makes
    small batches, and the answer is the same."""
    from geoml.latent import network as _net
    m = _model()
    m.train_full(5)
    leaf = m.leaves[0]
    n_ip = [int(n) for n in leaf.root.n_ip]
    # the covariances, `[rows, m, d + size]`, and the shared prior draw's
    # features, `[rows, J + 1]` per expert times its output and two, and the
    # blend's per output (GeoScape's item 45, by expert)
    features = max(1024, 2 * max(n_ip)) + 1

    def cost(points, experts):
        return 32 * (points * (2 + 1) + features * (experts * 3 + 3))

    with m._propagation():
        assert leaf._feature_kernel()
        assert leaf._expert_row_bytes() == cost(sum(n_ip), len(n_ip))
        assert leaf._expert_row_bytes(one_expert=True) == cost(max(n_ip), 1)
    whole = geoml.data.PointData.from_array(_targets(), ["X", "Y"])
    m.predict_by_expert(whole, n_sim=5)

    monkeypatch.setattr(_net, "_device_bytes", lambda: 1e7)
    rows = []
    sized = m._prediction_rows
    monkeypatch.setattr(m, "_prediction_rows", lambda one_expert=False: (
        rows.append(sized(one_expert)) or rows[-1]))
    small = geoml.data.PointData.from_array(_targets(), ["X", "Y"])
    info = m.predict_by_expert(small, n_sim=5)
    # under the slots the call entered, padded to the largest set
    assert int(0.4 * 1e7 // cost(info["slots"] * max(n_ip), info["slots"])
               ) in rows
    assert max(rows) < len(_targets())
    np.testing.assert_allclose(small.values("v/prediction"),
                               whole.values("v/prediction"),
                               rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(small.variables["v"].get_simulations(),
                               whole.variables["v"].get_simulations(),
                               rtol=1e-12, atol=1e-14)


def _measured(n=200):
    """The first `n` of the model's own data, measurements included."""
    m = _model()
    m.train_full(10)
    return m, m.data[np.arange(n)], m.data[np.arange(n)]


def test_prediction_by_expert_records_where_each_measurement_fell():
    """GeoScape's item 49: the columns `predict` writes, by expert too."""
    m, a, b = _measured()
    m.predict(a, n_sim=5)
    m.predict_by_expert(b, n_sim=5, coverage=1.0, slots=False)
    pit = b.get_metadata("pit_v")
    assert np.all((pit >= 0.0) & (pit <= 1.0))
    # with every expert in its one set, the prediction is predict's bit for
    # bit, and so are the samples the PITs are read from
    np.testing.assert_array_equal(pit, a.get_metadata("pit_v"))
    np.testing.assert_array_equal(b.get_metadata("warped_v_0"),
                                  a.get_metadata("warped_v_0"))


def test_prediction_by_expert_fills_the_measurement_columns_in_parts():
    m, whole, parts = _measured()
    m.predict_by_expert(whole, n_sim=5, pack=False)
    first = np.arange(parts.n_data) < 70
    m.predict_by_expert(parts, n_sim=5, where=first, pack=False)
    assert np.all(np.isnan(parts.get_metadata("pit_v")[~first]))
    assert np.all(np.isfinite(parts.get_metadata("pit_v")[first]))
    m.predict_by_expert(parts, n_sim=5, where=parts.unpredicted(),
                        pack=False)
    np.testing.assert_allclose(parts.get_metadata("pit_v"),
                               whole.get_metadata("pit_v"), atol=1e-12)
    np.testing.assert_array_equal(parts.get_metadata("warped_v_0"),
                                  whole.get_metadata("warped_v_0"))


def test_prediction_by_expert_takes_where_and_resumes():
    m = _model()
    m.train_full(10)
    whole = geoml.data.PointData.from_array(_targets(), ["X", "Y"])
    m.predict_by_expert(whole, n_sim=5, pack=False)
    parts = geoml.data.PointData.from_array(_targets(), ["X", "Y"])
    first = np.arange(parts.n_data) < parts.n_data // 3
    info = m.predict_by_expert(parts, n_sim=5, where=first, pack=False)
    assert np.all(np.isnan(info["left_out"][~first]))
    assert np.sum(parts.unpredicted()) == np.sum(~first)
    m.predict_by_expert(parts, n_sim=5, where=parts.unpredicted(),
                        pack=False)
    np.testing.assert_allclose(parts.values("v/prediction"),
                               whole.values("v/prediction"),
                               rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("sampling", ["assignment", "replacement"])
def test_training_by_expert_reports_and_can_be_cancelled(sampling):
    m = _model()
    seen = []
    with geoml.progress(seen.append):
        m.train_by_expert(2, batch_size=50, visits=2, sampling=sampling)
    batches = [e for e in seen if e.task == "train"]
    assert [e.done for e in batches] == list(range(1, len(batches) + 1))
    assert all(e.unit == "batch" for e in batches)
    if sampling == "replacement":
        assert len(batches) == 16
        assert all(e.total == 16 for e in batches)
    else:
        # an assignment's epochs hold as many batches as the experts' rows
        # make, drawn each epoch: the total is an estimate revised every
        # epoch, and the last report says it all (GeoScape's item 42)
        assert all(e.total is not None and e.total >= e.done
                   for e in batches)
        assert batches[-1].total == batches[-1].done
    assert all(np.isfinite(e.bound) for e in batches)

    class Stop(Exception):
        pass

    def stop_at_five(event):
        if event.task == "train" and event.done == 5:
            raise Stop

    m = _model()
    before = _local_values(m)
    with pytest.raises(Stop):
        with geoml.progress(stop_at_five):
            m.train_by_expert(2, batch_size=50, visits=2, sampling=sampling)
    # what the five steps did is in the parameters
    assert not np.allclose(before, _local_values(m))


def test_training_by_expert_stops_once_the_bound_settles():
    m = _model()
    m.options.training_tolerance = 0.5
    record = m.train_by_expert(40, batch_size=50)
    assert 0 < len(record["bound"]) < 40
    assert m.train_by_expert(5, batch_size=50)["bound"] == []


def test_cross_validation_by_expert(monkeypatch):
    m = _model()
    m.train_full(10)
    labels = (m.data.coordinates[:, 0] > 50).astype(int)
    m.data.add_metadata("fold", labels)
    # the folds' measurements drawn by expert too (GeoScape's item 46)
    asked = []
    batches = geoml.models.VGPNetwork.measurement_batches

    def recorded(self, *args, **kwargs):
        asked.append(kwargs.get("by_expert"))
        return batches(self, *args, **kwargs)

    monkeypatch.setattr(geoml.models.VGPNetwork, "measurement_batches",
                        recorded)
    oof, scores = geoml.models.cross_validate(
        m, method="by_expert", epochs=2,
        expert_options=dict(batch_size=50), n_sim=5)
    assert asked == [True, True]
    assert np.all(np.isfinite(oof.values("v/prediction")))
    assert np.all(np.isfinite(scores["rmse"]))


def test_the_weights_are_carried_to_the_locations_in_chunks(monkeypatch):
    """The data's expert weights reach the locations a chunk of rows at a
    time -- taken whole they held rows x neighbours x experts and took a
    GeoScape refinement past 24 GB -- and the groups are the same."""
    m = _model()
    m.train_full(5)
    target = geoml.data.PointData.from_array(_targets(12), ["X", "Y"])
    whole = m._expert_groups(target, None)
    monkeypatch.setattr(geoml.models, "_CARRIED_ROWS", 7)
    chunked = m._expert_groups(target, None)
    assert [key for key, _ in whole[0]] == [key for key, _ in chunked[0]]
    for (_, a), (_, b) in zip(whole[0], chunked[0]):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(whole[3], chunked[3])


def test_scores_by_expert_are_the_scores_at_full_coverage():
    """GeoScape's item 50, by expert: with every expert in its one set, the
    draws are the draws, and so are their scores."""
    m, data, _ = _measured(150)
    a = geoml.models.score_measurements(m, data, n_sim=5, n_nodes=4)
    b = geoml.models.score_measurements(
        m, data, n_sim=5, n_nodes=4, by_expert=True,
        expert_options=dict(coverage=1.0, slots=False))
    assert a["n"].item() == 150
    columns = ["n", "rmse", "mae", "bias", "crps", "goodness"]
    np.testing.assert_array_equal(a[columns].to_numpy(dtype=float),
                                  b[columns].to_numpy(dtype=float))


def test_measurements_by_expert_are_the_measurements_at_full_coverage():
    """GeoScape's item 46: measurement draws by expert, which with every
    expert active are the draws, bit for bit by set and to rounding in
    slots; at the default coverage close to them, each location once."""
    m = _model()
    m.train_full(10)
    target = geoml.data.PointData.from_array(_targets(12), ["X", "Y"])
    a = m.predict_measurements(target, n_sim=5, n_nodes=4)["v"]
    b = m.predict_measurements(
        target, n_sim=5, n_nodes=4, by_expert=True,
        expert_options=dict(coverage=1.0, slots=False))["v"]
    np.testing.assert_array_equal(a, b)
    c = m.predict_measurements(target, n_sim=5, n_nodes=4, by_expert=True,
                               expert_options=dict(coverage=1.0))["v"]
    # to rounding, which on a card reached 2e-11
    np.testing.assert_allclose(a, c, rtol=1e-10, atol=1e-10)

    events = []
    with geoml.progress(events.append):
        d = m.predict_measurements(target, n_sim=5, n_nodes=4,
                                   by_expert=True)["v"]
    assert d.shape == a.shape and np.all(np.isfinite(d))
    assert np.max(np.abs(d - a)) < 0.05
    groups = [e for e in events if e.task == "predict_by_expert"]
    assert groups and groups[-1].done == groups[-1].total == len(groups)

    # a subset, each location of it once, in groups of their own experts
    where = np.arange(target.n_data) % 3 == 0
    seen = []
    for rows, samples in m.measurement_batches(target, n_sim=5, n_nodes=4,
                                               where=where, by_expert=True):
        seen.append(rows)
        np.testing.assert_allclose(samples["v"], d[rows], rtol=1e-10,
                                   atol=1e-10)
    seen = np.concatenate(seen)
    assert sorted(seen.tolist()) == np.flatnonzero(where).tolist()


def test_a_node_predicted_by_expert_is_the_node_at_full_coverage():
    """GeoScape's item 46: a node's prediction by expert."""
    m = _model(deep=True)
    m.train_full(5)
    inner = m.leaves[0].parent
    a = geoml.data.PointData.from_array(_targets(12), ["X", "Y"])
    b = geoml.data.PointData.from_array(_targets(12), ["X", "Y"])
    c = geoml.data.PointData.from_array(_targets(12), ["X", "Y"])
    m.predict_node(inner, a, n_sim=5)
    m.predict_node(inner, b, n_sim=5, by_expert=True,
                   expert_options=dict(coverage=1.0, slots=False))
    m.predict_node(inner, c, n_sim=5, by_expert=True)
    name = str(inner.name)
    for path in ("0/latent_mean", "0/latent_variance"):
        np.testing.assert_array_equal(a.values(name + "/" + path),
                                      b.values(name + "/" + path))
        assert np.all(np.isfinite(c.values(name + "/" + path)))
    np.testing.assert_array_equal(_parts(a.variables[name]),
                                  _parts(b.variables[name]))
    assert np.max(np.abs(a.values(name + "/0/latent_mean")
                         - c.values(name + "/0/latent_mean"))) < 0.05
    # every expert again: the trace by expert left the plain one as it was
    d = geoml.data.PointData.from_array(_targets(12), ["X", "Y"])
    m.predict_node(inner, d, n_sim=5)
    np.testing.assert_array_equal(_parts(a.variables[name]),
                                  _parts(d.variables[name]))


def _parts(variable):
    return np.stack([np.asarray(part.simulations)
                     for part in variable.components.values()], axis=1)


def test_refinement_by_expert():
    geoml.set_seed(7)
    rng = np.random.default_rng(0)
    coords = rng.uniform(0.0, 80.0, (200, 3))
    point = geoml.data.PointData.from_array(coords)
    point.add_continuous_variable("V", coords[:, 2] / 40.0 - 1.0)
    point.variables["V"].set_cutoffs([0.0])
    ip = geoml.data.inducing.experts(
        geoml.data.inducing.from_kmeans(point, 80, seed=0), 3, seed=0)
    root = latent.BasicInput(ip, transform=tr.Isotropic(40))
    model = geoml.models.VGPNetwork(
        point, "V", lk.Gaussian(), latent.BasicGP(root, size=1),
        options=geoml.models.GPOptions(verbose=False,
                                       prediction_batch_size=200,
                                       expert_weights="variance"))
    model.train_full(max_iter=10)
    # both refinements predict the blocks through their supports
    blocks = geoml.data.BlockSet3D([0, 0, 0], [4, 4, 4], [20.0] * 3,
                                   discretization=(2, 2, 2), max_levels=2)
    a = geoml.models.refine(model, blocks, n_sim=4)
    b = geoml.models.refine(model, blocks, n_sim=4, by_expert=True)
    assert b.is_full() and not np.any(b.unpredicted())
    assert abs(a.n_data - b.n_data) <= 0.1 * a.n_data
    # with every expert in the slots, each pass is the model's prediction,
    # and so are the cuts
    c = geoml.models.refine(model, blocks, n_sim=4, by_expert=True,
                            expert_options={"coverage": 1.0})
    assert c.n_data == a.n_data
    np.testing.assert_allclose(c.values("V/prediction"),
                               a.values("V/prediction"), atol=1e-6)


def test_the_paths_take_turns_on_one_model():
    """A trace leaves its symbolic state on the nodes; the next trace of the
    other kind must not pick it up."""
    m = _deep_model()
    m.train_by_expert(1, batch_size=50)
    a = geoml.data.PointData.from_array(_targets(10), ["X", "Y"])
    m.predict(a, n_sim=3)
    m.predict_by_expert(a, n_sim=3)
    m.train_svi(1)
    m.predict_by_expert(a, n_sim=3)
    m.train_by_expert(1, batch_size=50)
    m.predict(a, n_sim=3)
    assert np.all(np.isfinite(a.values("v/prediction")))


def test_fewer_slots_keep_each_location_s_leading_experts():
    m = _model()
    m.train_full(10)
    a = geoml.data.PointData.from_array(_targets(), ["X", "Y"])
    info = m.predict_by_expert(a, n_sim=3, slots=2)
    assert info["slots"] == 2
    assert all(len(s) <= 2 for s in info["subsets"])
    # what the cap leaves out is said, location by location
    assert np.nanmax(info["left_out"]) > 0.01
    assert np.all(np.isfinite(a.values("v/prediction")))


def test_the_experts_rate_decays_on_the_epoch_clock_in_slots():
    m = _model()
    record = m.train_by_expert(2, batch_size=50, visits=2, decay="epochs")
    assert np.all(np.isfinite(record["bound"]))
    # the clock counts the batches taken, which under an assignment are as
    # many as the experts' rows make
    assert m._by_expert["batches"] == sum(
        epoch["batches"] for epoch in record["partition"])
    with pytest.raises(ValueError, match="needs slots"):
        _model().train_by_expert(1, slots=False, decay="epochs")


# --------------------------------------------------------------------------- #
# the nodes a network may hold
# --------------------------------------------------------------------------- #
def _two_variables(n=300):
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 100, (n, 2))
    data = geoml.data.PointData.from_array(x, ["X", "Y"])
    data.add_continuous_variable(
        "v", np.sin(x[:, 0] / 15) + np.cos(x[:, 1] / 20)
        + 0.1 * rng.normal(size=n))
    data.add_continuous_variable(
        "w", np.cos(x[:, 0] / 25) - np.sin(x[:, 1] / 10)
        + 0.1 * rng.normal(size=n))
    return data


def _input(data, n_experts, kind=latent.BasicInput, seed=0):
    ip = geoml.data.inducing.from_kmeans(data, 30 * n_experts, seed=seed)
    return kind(geoml.data.inducing.experts(ip, n_experts, seed=0),
                transform=tr.Isotropic(20.0))


def _gp(parent, size=1):
    return latent.BasicGP(parent, size=size)


# each builds the leaves for "v" (and "w" where there are two)
NETWORKS = {
    # below a GP node
    "linear": lambda r: _gp(latent.Linear(r, size=2)),
    "select": lambda r: _gp(latent.SelectInput(r, [0])),
    "walk": lambda r: _gp(latent.GPWalk(_gp(r, 2), n_steps=5)),
    "bias": lambda r: _gp(latent.Bias(r)),
    "add": lambda r: _gp(latent.Concatenate(r, latent.Add(_gp(r), _gp(r)))),
    "combination": lambda r: _gp(latent.Concatenate(
        r, latent.LinearCombination(_gp(r), _gp(r)))),
    "scale": lambda r: _gp(latent.Concatenate(r, latent.Scale(_gp(r)))),
    "concatenated_linear": lambda r: _gp(latent.Concatenate(
        latent.Linear(r, size=2), _gp(r))),
    "multi_structure": lambda r: latent.MultiStructureGP(
        r, size=1, n_structures=2),
    # above the GP nodes
    "add_above": lambda r: latent.Add(_gp(r), _gp(r)),
    "multiply_above": lambda r: latent.Multiply(_gp(r), _gp(r)),
    "product_above": lambda r: latent.ProductOfExperts(_gp(r), _gp(r)),
    "exponentiation_above": lambda r: latent.Exponentiation(_gp(r)),
    "combination_above": lambda r: latent.LinearCombination(_gp(r), _gp(r)),
    "linear_above": lambda r: latent.Linear(_gp(r, 2), size=1),
    "select_above": lambda r: latent.SelectInput(_gp(r, 2), [1]),
    "scale_bias_above": lambda r: latent.Bias(latent.Scale(_gp(r))),
}


def _node_model(name):
    data = _two_variables()
    geoml.set_seed(1234)
    options = geoml.models.GPOptions(verbose=False, training_batch_size=100,
                                     expert_propagation="independent",
                                     expert_weights="variance")
    if name in ("two_inputs", "stack"):
        first, second = _input(data, 2), _input(data, 3, seed=1)
        leaves = [_gp(first), _gp(second)]
        if name == "stack":
            leaves = latent.Stack(*leaves)
        return geoml.models.VGPNetwork(
            data, ["v", "w"], [lk.Gaussian(wp.ZScore(1)),
                               lk.Gaussian(wp.ZScore(1))],
            leaves, options=options)
    if name == "concatenated_product":
        # a Concatenate over a parent that hands on no inducing points, as
        # a leaf serving both variables: it has none to hand on itself
        root = _input(data, 4)
        leaf = latent.Concatenate(latent.Multiply(_gp(root), _gp(root)),
                                  _gp(root))
        return geoml.models.VGPNetwork(
            data, ["v", "w"], [lk.Gaussian(wp.ZScore(1)),
                               lk.Gaussian(wp.ZScore(1))],
            leaf, options=options)
    kind = latent.GaussianInput if name == "gaussian_input" \
        else latent.BasicInput
    root = _input(data, 4, kind)
    leaf = _gp(root) if name == "gaussian_input" else NETWORKS[name](root)
    return geoml.models.VGPNetwork(data, "v", lk.Gaussian(wp.ZScore(1)),
                                   leaf, options=options)


ALL_NETWORKS = sorted(NETWORKS) + ["gaussian_input", "two_inputs", "stack",
                                   "concatenated_product"]


@pytest.mark.parametrize("name", ALL_NETWORKS)
def test_a_network_predicts_by_expert_as_the_model_does(name):
    """Every expert in the slots is the model, whatever the nodes."""
    m = _node_model(name)
    # in double wherever it runs: a GPU's default single precision rounds
    # the realizations' feature products by the batch's shape, padded slots
    # and all (test_quadrature_precision)
    m.options.quadrature_precision = "float64"
    m.train_full(5)
    a = geoml.data.PointData.from_array(_targets(8), ["X", "Y"])
    b = geoml.data.PointData.from_array(_targets(8), ["X", "Y"])
    m.predict(a, n_sim=4)
    info = m.predict_by_expert(b, n_sim=4, coverage=1.0)
    assert len(info["subsets"]) == 1
    for v in m.variables:
        # an absolute floor of 1e-7: experts of unequal size run padded,
        # which reorders the rounding, and `SelectInput` projects the
        # points onto one coordinate, leaving covariances conditioned at
        # 1e18 that magnify it to 2e-8; a fault misses by tenths. The
        # realizations' feature residual is whitened through the same K, so
        # they take the same floor
        np.testing.assert_allclose(a.values(v + "/prediction"),
                                   b.values(v + "/prediction"),
                                   rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(a.variables[v].get_simulations(),
                                   b.variables[v].get_simulations(),
                                   rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("name", ALL_NETWORKS)
def test_a_network_trains_by_expert_in_one_trace(name):
    m = _node_model(name)
    gp = [n for n in m._nodes() if isinstance(n, latent.BasicGP)]
    before = [np.asarray(n.parameters["alpha_white_0"].get_value())
              for n in gp]
    record = m.train_by_expert(2, batch_size=50)
    assert np.all(np.isfinite(record["bound"]))
    assert record["traces"] <= 2
    for node, value in zip(gp, before):
        assert not np.allclose(
            value, np.asarray(node.parameters["alpha_white_0"].get_value()))
    c = geoml.data.PointData.from_array(_targets(8), ["X", "Y"])
    m.predict_by_expert(c, n_sim=3)
    for v in m.variables:
        assert np.all(np.isfinite(c.values(v + "/prediction")))


@pytest.mark.parametrize("name", ["walk", "add", "two_inputs"])
def test_a_network_trains_in_slots_as_by_set(name):
    a, b = _node_model(name), _node_model(name)
    ra = a.train_by_expert(2, batch_size=50, visits=2, slots=False,
                           weights_every=10)
    rb = b.train_by_expert(2, batch_size=50, visits=2, slots=True,
                           weights_every=10, decay="steps")
    np.testing.assert_allclose(ra["bound"], rb["bound"], rtol=1e-8)
    assert rb["traces"] <= 2


def test_two_inputs_keep_a_set_and_a_slot_count_each():
    m = _node_model("two_inputs")
    table = m.expert_weights()
    assert table.shape == (300, 5)
    np.testing.assert_allclose(table[:, :2].sum(axis=1), 1.0)
    np.testing.assert_allclose(table[:, 2:].sum(axis=1), 1.0)
    record = m.train_by_expert(1, batch_size=50)
    assert len(record["subsets"]) == 5
    assert all(len(sets) == 2 for sets in record["subsets"])
    c = geoml.data.PointData.from_array(_targets(8), ["X", "Y"])
    info = m.predict_by_expert(c, n_sim=3)
    assert len(info["slots"]) == 2
    assert all(len(key) == 2 for key in info["subsets"])


# --------------------------------------------------------------------------- #
# a partition of the rows: every row once an epoch, the batch's expert alone
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("quotas", ["equal", "weight"])
@pytest.mark.parametrize("name", ["one_input", "two_inputs"])
def test_a_partition_reads_every_row_once_an_epoch(name, quotas):
    m = _model() if name == "one_input" else _node_model(name)
    table = m.expert_weights()
    rows = np.arange(m.data.n_data)
    blocks = m._expert_blocks()
    order = np.random.default_rng(0).permutation(table.shape[1])
    batches = geoml.models.VGPNetwork._partition(
        table, rows, order, np.random.default_rng(1), 0.99, blocks, quotas)
    drawn = np.concatenate([b["rows"] for b in batches])
    np.testing.assert_array_equal(np.sort(drawn), rows)
    sizes = np.asarray([len(b["rows"]) for b in batches])
    if quotas == "equal":
        assert sizes.max() - sizes.min() <= 1
    else:
        mass = table.sum(axis=0)[order]
        exact = mass / mass.sum() * len(rows)
        assert np.all(np.abs(sizes - exact) < 1)
        assert sizes.max() - sizes.min() > 1
    for b in batches:
        for (_, start, count), s in zip(blocks, b["sets"]):
            if start <= b["expert"] < start + count:
                assert b["expert"] - start in s


@pytest.mark.parametrize("name", ["one_input", "two_inputs"])
def test_an_assignment_reads_every_row_once_an_epoch(name):
    m = _model() if name == "one_input" else _node_model(name)
    table = m.expert_weights()
    rows = np.arange(m.data.n_data)
    blocks = m._expert_blocks()
    target = len(rows) / (2 * table.shape[1])
    batches = geoml.models.VGPNetwork._assignment(
        table, rows, np.random.default_rng(1), 0.99, blocks, target)
    drawn = np.concatenate([b["rows"] for b in batches])
    np.testing.assert_array_equal(np.sort(drawn), rows)
    # a crowded expert's rows split into batches of about the target, its
    # KL shared out among them
    assert max(len(b["rows"]) for b in batches) <= 1.5 * target + 1
    kl = np.zeros(table.shape[1])
    for b in batches:
        kl[b["expert"]] += b["kl"]
        for (_, start, count), s in zip(blocks, b["sets"]):
            if start <= b["expert"] < start + count:
                assert b["expert"] - start in s
    np.testing.assert_allclose(kl[kl > 0], 1.0)


def test_an_assignment_lands_a_row_with_its_weight():
    rng = np.random.default_rng(0)
    table = rng.dirichlet(np.ones(4), size=30)
    rows = np.arange(30)
    seen = np.zeros_like(table)
    for _ in range(4000):
        for b in geoml.models.VGPNetwork._assignment(
                table, rows, rng, 0.99, [(None, 0, 4)], 30.0):
            seen[b["rows"], b["expert"]] += 1
    np.testing.assert_allclose(seen / 4000, table, atol=0.035)


def test_an_assignment_has_no_rounds():
    with pytest.raises(ValueError, match="no rounds"):
        _model().train_by_expert(1, sampling="assignment",
                                 global_update="round")


@pytest.mark.parametrize("sampling, quotas, stepping", [
    ("partition", "equal", "own"), ("partition", "weight", "own"),
    ("assignment", "equal", "own"), ("partition", "equal", "active"),
    ("assignment", "equal", "active")])
def test_an_epoch_of_a_partition_adds_up_to_the_bound(sampling, quotas,
                                                      stepping):
    """At fixed parameters, every expert active: each row counts once, each
    expert's KL once, the rest and the priors once. (The reference is built
    from its pieces: `_training_elbo` keeps the trace `train_full` made,
    which counts the priors of parameters unfixed at the time.)"""
    m = _model()
    m.train_full(5)
    for parameter in m._all_parameters:
        parameter.fix()
    rows = np.arange(m.data.n_data)
    # under the model's own setting, which training runs under
    with m._propagation():
        m._refresh(m.options.jitter)
        data = float(m._data_log_lik(
            tf.constant(m.data.coordinates, tf.float64),
            tf.constant(m.y, tf.float64),
            tf.constant(m.has_value, tf.float64),
            [{} for _ in m.variables],
            x_var=tf.constant(m.data.get_batched_variance(rows)[0],
                              tf.float64),
            samples=m.options.training_samples, seed=m.options.seed))
        kl = float(tf.add_n([node.kl_divergence() for node in m._nodes()]))
    full = data - kl + float(m.log_prior())
    record = m.train_by_expert(1, coverage=1.0, sampling=sampling,
                               quotas=quotas, stepping=stepping)
    np.testing.assert_allclose(record["bound"][0], full, rtol=1e-9)


@pytest.mark.parametrize("sampling", ["partition", "assignment"])
def test_a_partition_steps_only_the_batch_s_own_expert(sampling):
    m = _model()
    leaf = m.leaves[0]

    def values():
        return [np.asarray(leaf.parameters["alpha_white_%d" % k].get_value())
                for k in range(4)]

    class Stop(Exception):
        pass

    def stop(event):
        if event.task == "train" and event.done == 1:
            raise Stop

    before = values()
    with pytest.raises(Stop):
        with geoml.progress(stop):
            m.train_by_expert(1, sampling=sampling, stepping="own")
    moved = [k for k, (a, b) in enumerate(zip(before, values()))
             if not np.allclose(a, b)]
    assert len(moved) == 1


def test_an_assignment_steps_every_active_expert():
    m = _model()
    leaf = m.leaves[0]

    def values():
        return [np.asarray(leaf.parameters["alpha_white_%d" % k].get_value())
                for k in range(4)]

    class Stop(Exception):
        pass

    def stop(event):
        if event.task == "train" and event.done == 1:
            raise Stop

    before = values()
    with pytest.raises(Stop):
        with geoml.progress(stop):
            m.train_by_expert(1, coverage=1.0, sampling="assignment",
                              stepping="active")
    moved = [k for k, (a, b) in enumerate(zip(before, values()))
             if not np.allclose(a, b)]
    assert len(moved) == 4


@pytest.mark.parametrize("sampling, stepping", [
    ("partition", "own"), ("assignment", "own"), ("assignment", "active")])
def test_a_partition_trains_in_slots_as_by_set(sampling, stepping):
    a, b = _model(), _model()
    ra = a.train_by_expert(2, slots=False, weights_every=10,
                           sampling=sampling, stepping=stepping)
    rb = b.train_by_expert(2, slots=True, weights_every=10, decay="steps",
                           sampling=sampling, stepping=stepping)
    np.testing.assert_allclose(ra["bound"], rb["bound"], rtol=1e-8)
    assert rb["partition"][0]["cover_mean"] > 0.95


def _eager_weights(m):
    """The weight table as `expert_weights` computed it before 0.9.8: an
    expert at a time under `expert_subset`, every op run eagerly."""
    _, gp = m._expert_structure()
    n_rows = m.data.n_data
    bands = m.options.batch_index(n_rows, batch_size=m._prediction_rows(
        one_expert=True))
    blocks = []
    for root, _, count in m._expert_blocks():
        nodes = gp[id(root)]
        raw = np.zeros([n_rows, count, sum(n.size for n in nodes)])
        for j in range(count):
            with latent.expert_subset({root: (j,)}):
                for node in nodes:
                    node.refresh(m.options.jitter)
                for band in bands:
                    rows = np.arange(n_rows)[band]
                    x = tf.constant(m.data.get_batched_coordinates(rows)[0],
                                    tf.float64)
                    x_var = tf.constant(m.data.get_batched_variance(rows)[0],
                                        tf.float64)
                    column = 0
                    for node in nodes:
                        _, var = node.interpolate(
                            *node.parent.propagate(x, x_var))
                        var = np.asarray(var).T
                        raw[band, j, column:column + node.size] = \
                            (1 - var) / (var + 1e-6) + 1e-6
                        column += node.size
        weights = raw / raw.sum(axis=1, keepdims=True)
        blocks.append(weights.mean(axis=2))
    return np.concatenate(blocks, axis=1)


@pytest.mark.parametrize("name", ["walk", "add", "multi_structure",
                                  "gaussian_input", "two_inputs", "deep"])
def test_the_traced_weight_sweep_is_the_eager_one(name):
    # one trace serves every expert, the expert in a single slot, and
    # gives the weights the eager sweep gave, under the model's own rule
    m = _model(deep=True) if name == "deep" else _node_model(name)
    m.options.prediction_batch_size = 70
    with m._propagation():
        expected = _eager_weights(m)
        table = m.expert_weights()
        traces = sum(s.experimental_get_tracing_count()
                     for s in m._weight_sweeps.values())
        again = m.expert_weights()
    np.testing.assert_allclose(table, expected, rtol=1e-9, atol=1e-12)
    np.testing.assert_array_equal(again, table)
    # a trace per band shape, the last band shorter, whatever the experts
    assert traces <= 2 * len(m._expert_blocks())
    assert sum(s.experimental_get_tracing_count()
               for s in m._weight_sweeps.values()) == traces


def test_the_weight_table_is_held_until_what_it_reads_changes(monkeypatch):
    # the training data's table is swept once and read by every prediction,
    # refinement pass and plan after it, until a parameter, the data or the
    # setting moves
    m = _model()
    m.train_full(5)
    sweeps = []
    sweep = m._weight_table
    monkeypatch.setattr(m, "_weight_table",
                        lambda container: sweeps.append(1) or sweep(container))
    table = m.expert_weights()
    target = geoml.data.PointData.from_array(_targets(12), ["X", "Y"])
    m._expert_groups(target, None)
    m._expert_groups(target, None)
    m._expert_plan(0.99)
    assert len(sweeps) == 1
    # the caller's copy is the caller's
    table[:] = 0.0
    assert m.expert_weights().sum() > 0
    np.testing.assert_array_equal(m.expert_weights(), sweep(m.data))
    m.train_full(1)
    m.expert_weights()
    assert len(sweeps) == 2
    m._set_data(m.data[np.arange(300)])
    assert m.expert_weights().shape[0] == 300
    assert len(sweeps) == 3
    m.options.jitter *= 10
    m.expert_weights()
    assert len(sweeps) == 4


def test_a_held_weight_table_predicts_what_a_fresh_one_does():
    m = _model()
    m.train_full(5)
    a = geoml.data.PointData.from_array(_targets(), ["X", "Y"])
    b = geoml.data.PointData.from_array(_targets(), ["X", "Y"])
    m.predict_by_expert(a, n_sim=5)
    del m.__dict__["_held_weights"]
    m.predict_by_expert(b, n_sim=5)
    np.testing.assert_array_equal(a.values("v/prediction"),
                                  b.values("v/prediction"))
    np.testing.assert_array_equal(a.variables["v"].get_simulations(),
                                  b.variables["v"].get_simulations())
