"""The catalogue (`geoml.catalogue`), and every claim in it checked.

A program building models without reading geoML's code offers what the
catalogue lists and trusts what it declares: how many parents a node takes,
how its size follows from its arguments, whether inducing points pass
through it, which variables a likelihood may be bound to. A public class
without a declaration fails here, and so does a declaration that says
something its class does not do.
"""
import inspect
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf
import zarr

import geoml
import geoml.catalogue as catalogue
import geoml.kernels as kr
import geoml.latent as latent
import geoml.likelihood as lk
import geoml.persistence as persistence
import geoml.transform as tr
import geoml.warping as wp

CATEGORIES = {"input", "latent", "function", "operation", "transform",
              "kernel", "covariance", "warping", "likelihood"}
REFERENCES = {"ref:kernel", "ref:covariance", "ref:transform", "ref:warping",
              "ref:likelihood", "data:PointData", "data:DirectionalData",
              "data:BlockSet3D", "data:Mesh3D"}
PLAIN = {"int", "float", "bool", "str", "enum", "node", "json"}
NODES = [c for c in catalogue.classes()
         if c.__module__ == "geoml.latent.network"]


def _known(kind):
    base = kind[:-2] if kind.endswith("[]") else kind
    return base in PLAIN | REFERENCES


@pytest.fixture(scope="module")
def built():
    return catalogue.build()


# --------------------------------------------------------------------------- #
# what is declared
# --------------------------------------------------------------------------- #
def test_every_public_class_declares_itself():
    """Each on its own class: a subclass would otherwise inherit its
    parent's declaration and say the wrong thing without a word."""
    missing = [catalogue.path(c) for c in catalogue.classes()
               if "_catalogue" not in c.__dict__]
    assert missing == []


def test_every_entry_speaks_the_vocabulary(built):
    for name, entry in built["classes"].items():
        assert entry["category"] in CATEGORIES, name
        assert entry["stability"] in ("public", "experimental", "internal")
        for p in entry["params"]:
            assert _known(p["type"]), (name, p["name"], p["type"])
            if p["type"] == "enum":
                assert p["constraints"]["choices"], (name, p["name"])


def test_every_declared_argument_is_one_the_constructor_takes():
    for cls in catalogue.classes():
        declared = set(cls.__dict__["_catalogue"].get("params", {}))
        taken = set(inspect.signature(cls).parameters)
        assert declared <= taken, (catalogue.path(cls), declared - taken)


def test_nothing_offered_is_json_by_accident(built):
    """`json` means there is no better word; a class that is offered says
    so on purpose, in its declaration, or names a real type."""
    for cls in catalogue.classes():
        entry = built["classes"][catalogue.path(cls)]
        if entry["stability"] == "internal":
            continue
        declared = cls.__dict__["_catalogue"].get("params", {})
        for p in entry["params"]:
            if p["type"] == "json":
                assert declared.get(p["name"], {}).get("type") == "json", \
                    (catalogue.path(cls), p["name"])


def test_every_node_takes_a_name(built):
    for name, entry in built["classes"].items():
        if entry["category"] in ("input", "latent", "function",
                                 "operation") \
                and entry["stability"] != "internal":
            assert "name" in [p["name"] for p in entry["params"]], name


def test_a_likelihood_accepts_the_variable_types_there_are(built):
    for name, entry in built["classes"].items():
        if entry["category"] == "likelihood":
            assert set(entry["accepts"]) <= set(built["variable_types"])


def test_the_workflow_names_what_the_catalogue_describes(built):
    named = []
    for step in built["workflow"].values():
        for value in step.values():
            named += value if isinstance(value, list) else [value]
    assert [n for n in named if n.startswith("geoml.")
            and n not in built["functions"]] == []
    assert built["workflow"]["fit"]["load"] == "geoml.models.VGPNetwork.open"
    for name in built["functions"]:
        catalogue.resolve(name)


def test_the_workflow_names_the_folds_cross_validation_reads(built):
    """GeoScape's item 35: the spatial folds are written by the data before
    `validate` reads them, and a Script finds the call in the workflow."""
    name = built["workflow"]["fit"]["folds"]
    assert name == "geoml.data.containers.PointData.spatial_k_fold"
    params = [p["name"] for p in built["functions"][name]["params"]]
    assert params[:5] == ["test_data", "k", "groups", "seed", "name"]


def test_the_workflow_names_training_and_predicting_by_expert(built):
    """GeoScape's item 41: a network divided among experts trains and
    predicts by expert, and measured points take measurement draws; each
    call is in the workflow with its parameters and their defaults."""
    workflow = built["workflow"]
    trainer = "geoml.models.VGPNetwork.train_by_expert"
    assert trainer in workflow["fit"]["train"]
    assert workflow["predict"]["by_expert"] == \
        "geoml.models.VGPNetwork.predict_by_expert"
    assert workflow["predict"]["measurements"] == \
        "geoml.models.VGPNetwork.predict_measurements"
    params = {p["name"]: p for p in built["functions"][trainer]["params"]}
    assert params["epochs"]["default"] == 10
    params = {p["name"]: p for p in built["functions"][
        workflow["predict"]["measurements"]]["params"]}
    assert params["n_nodes"]["default"] == 32
    # item 46: measurement draws and a node's prediction by expert
    for name in (workflow["predict"]["measurements"],
                 workflow["predict"]["node"]):
        params = {p["name"]: p for p in built["functions"][name]["params"]}
        assert params["by_expert"]["default"] is False
        assert params["expert_options"]["default"] is None
    for name in (trainer, workflow["predict"]["by_expert"],
                 workflow["predict"]["measurements"]):
        assert built["functions"][name]["description"]


@pytest.mark.parametrize("name", ["geoml.data.blocks.BlockSet3D",
                                  "geoml.data.blocks.RotatedBlockSet3D"])
def test_a_block_set_lists_how_it_is_split(built, name):
    """GeoScape's item 36: a Block Set split across Surfaces and Solids as it
    is built calls these three, declared for `BlockSet3D` and inherited."""
    methods = built["containers"][name]["methods"]
    assert {"split", "crossed_by", "unbalanced"} <= set(methods)
    split = [p["name"] for p in methods["split"]["params"]]
    assert split[:2] == ["mask", "carry"]
    [mesh] = methods["crossed_by"]["params"]
    assert mesh["name"] == "mesh" and mesh["type"] == "data:Mesh3D"
    assert [p["name"] for p in methods["unbalanced"]["params"]] == ["gap"]


def test_a_mesh_does_not_list_the_block_set_s_split(built):
    """`Mesh3D.split` separates a mesh's pieces; it is not the block set's
    split and is not declared as one."""
    for name in ("geoml.data.meshes.Mesh3D", "geoml.data.meshes.Solid3D"):
        assert "split" not in built["containers"][name]["methods"]


def test_the_catalogue_says_which_versions_it_describes(built):
    assert built["catalogue_format"] == catalogue.CATALOGUE_FORMAT
    assert built["geoml_version"] == geoml.__version__
    assert built["persistence_format"] == persistence._GEOML_MODEL_FORMAT


# --------------------------------------------------------------------------- #
# looking up one entry: what the package skill tells an agent to run
# --------------------------------------------------------------------------- #
def test_a_short_name_finds_its_entry(built, capsys):
    assert catalogue.find(built, "BasicGP") == [
        "geoml.latent.network.BasicGP"]
    assert catalogue.main(["--show", "BasicGP"]) == 0
    shown = capsys.readouterr().out
    assert shown.startswith("geoml.latent.network.BasicGP\n")
    assert "range_prior" in shown


def test_an_ambiguous_or_unknown_name_lists_what_it_could_mean(capsys):
    assert catalogue.main(["--show", "Gaussian"]) == 1
    said = capsys.readouterr().out
    assert "geoml.kernels.Gaussian" in said
    assert "geoml.likelihood.Gaussian" in said
    assert catalogue.main(["--show", "NoSuchThing"]) == 1


def test_a_shown_entry_as_json_is_the_catalogue_s_own(built, capsys):
    assert catalogue.main(["--show", "cross_validate", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown == {"geoml.models.cross_validate":
                     built["functions"]["geoml.models.cross_validate"]}


def test_a_listing_leaves_the_internal_entries_out(built, capsys):
    assert catalogue.main(["--list", "latent", "--json"]) == 0
    listed = {row["name"] for row in json.loads(capsys.readouterr().out)}
    expected = {name for name, entry in built["classes"].items()
                if entry["category"] == "latent"
                and entry["stability"] != "internal"}
    assert listed == expected
    assert catalogue.main(["--list"]) == 0
    assert "operation" in capsys.readouterr().out


def test_the_same_geoml_writes_the_same_bytes(tmp_path):
    """The reading side pins a catalogue by its hash, so two builds may not
    differ in a byte -- which a set iterated into the output would make
    them do, differently under each hash seed."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(geoml.__file__)))
    written = []
    for seed in ("0", "4242"):
        target = tmp_path / ("catalogue_%s.json" % seed)
        env = dict(os.environ, PYTHONHASHSEED=seed, TF_CPP_MIN_LOG_LEVEL="3",
                   PYTHONPATH=os.pathsep.join(
                       [root] + [p for p in [os.environ.get("PYTHONPATH")]
                                 if p]))
        subprocess.run([sys.executable, "-m", "geoml.catalogue",
                        str(target)], env=env, check=True)
        written.append(target.read_bytes())
    assert written[0] == written[1]
    assert written[0].decode("utf-8") == catalogue.dumps()


# --------------------------------------------------------------------------- #
# nodes: built against their declarations
# --------------------------------------------------------------------------- #
def _points(n=12, dim=2, seed=0):
    rng = np.random.default_rng(seed)
    return geoml.data.PointData.from_array(rng.uniform(0.0, 100.0, (n, dim)))


def _root(transform=None):
    geoml.set_seed(1234)
    return latent.BasicInput(
        _points(), transform=transform or tr.Isotropic(30.0))


def _gp(parent, size):
    return latent.BasicGP(parent, size=size)


def _directions():
    frame = pd.DataFrame({"c0": [20.0, 50.0, 80.0], "c1": [30.0, 60.0, 40.0],
                          "dx": [1.0, 0.0, 1.0], "dy": [0.0, 1.0, 0.0]})
    return geoml.data.DirectionalData(frame, ["c0", "c1"], ["dx", "dy"])


def _calls(cls):
    """`(args, kwargs)` pairs building `cls` on stand-in parents, at sizes
    that differ where a size can."""
    root = _root()
    if cls in (latent.BasicInput, latent.GaussianInput):
        return [((_points(),), {"transform": tr.Isotropic(30.0)}),
                ((_points(),), {"transform": tr.ProjectionTo1D(2)})]
    if cls is latent.GradientConstrainedInput:
        return [((_points(), _directions(),
                  kr.Covariance(kr.Gaussian(), tr.Isotropic(30.0))),
                 {"size": s}) for s in (1, 2)]
    if cls in (latent.BasicGP, latent.AdditiveGP, latent.UncertainInputGP,
               latent.MultiStructureGP, latent.RadialTrend):
        return [((root,), {"size": s}) for s in (1, 3)]
    if cls is latent.Linear:
        return [((_gp(root, 3),), {"size": s}) for s in (1, 2)]
    if cls is latent.SelectInput:
        return [((_gp(root, 3), [0, 2]), {}), ((_gp(root, 3), [1]), {})]
    if cls in (latent.Bias, latent.Scale, latent.Exponentiation):
        return [((_gp(root, s),), {}) for s in (1, 3)]
    if cls is latent.GPWalk:
        # the field must be the walker's size, and the root's is 2
        return [((_gp(root, 2),), {})]
    if cls in (latent.Stack, latent.Concatenate):
        return [((_gp(root, 1), _gp(root, 2)), {}), ((_gp(root, 3),), {})]
    if cls in (latent.LinearCombination, latent.Add,
               latent.ProductOfExperts, latent.Multiply):
        return [((_gp(root, 2), _gp(root, 2)), {}),
                ((_gp(root, 3), _gp(root, 3), _gp(root, 3)), {})]
    if cls is latent.GaussianMixture:
        return [((_gp(root, 2), [_gp(root, 1), _gp(root, 1)]), {}),
                ((_gp(root, 3), [_gp(root, 2) for _ in range(3)]), {})]
    raise AssertionError("no stand-in parents for %s: add them to `_calls`"
                         % cls.__name__)


def _bound(cls, args, kwargs):
    arguments = inspect.signature(cls).bind(*args, **kwargs)
    arguments.apply_defaults()
    return arguments.arguments


def _slots(cls):
    """The parents declaration: a list of slots, empty for an input."""
    return cls._catalogue["parents"]


def _chained(cls):
    """Whether `cls` takes parents of any kind in its first slot, which is
    where the pass-through tests put a parent that passes nothing on."""
    slots = _slots(cls)
    return len(slots) > 0 and "category" not in slots[0]


def _parents(cls, arguments):
    found = []
    for slot in _slots(cls):
        given = arguments[slot["param"]]
        found += list(given) if isinstance(given, (tuple, list)) \
            else [given]
    return found


def _expected(rule, arguments, parents):
    kind = rule["rule"]
    if kind == "const":
        return rule["value"]
    if kind == "param":
        if arguments[rule["param"]] is None and "fallback" in rule:
            return _expected(rule["fallback"], arguments, parents)
        return arguments[rule["param"]]
    if kind == "len":
        return len(arguments[rule["param"]])
    if kind == "common" and "param" in rule:
        return arguments[rule["param"]][0].size
    if kind in ("same_as_parent", "common"):
        return parents[0].size
    if kind == "sum":
        return sum(p.size for p in parents)
    if kind == "input_dimension":
        points = arguments["inducing_points"]
        transform = arguments["transform"] or tr.Identity()
        return int(np.asarray(transform(np.ones([1, points.n_dim]))).shape[1])
    raise AssertionError("no reading for a %r size rule" % kind)


def _blocked(cls):
    """`cls`'s first call with a parent that passes no inducing points."""
    args, kwargs = _calls(cls)[0]
    first = args[0]
    product = latent.Multiply(_gp(first.root, first.size),
                              _gp(first.root, first.size))
    return (product,) + tuple(args[1:]), kwargs


def test_every_node_lists_its_parents_in_slots(built):
    """One form for every node: a list, one slot per parameter taking
    parents, empty for an input."""
    for cls in NODES:
        slots = built["classes"][catalogue.path(cls)]["parents"]
        assert isinstance(slots, list), cls.__name__
        for slot in slots:
            assert {"param", "min", "max"} <= set(slot), cls.__name__
            assert slot["param"] in inspect.signature(cls).parameters
        if cls._catalogue["category"] == "input":
            assert slots == []


def test_every_node_has_stand_in_parents():
    for cls in NODES:
        assert _calls(cls)


@pytest.mark.parametrize("cls", NODES, ids=lambda c: c.__name__)
def test_a_node_is_the_size_it_declares(cls):
    for args, kwargs in _calls(cls):
        node = cls(*args, **kwargs)
        arguments = _bound(cls, args, kwargs)
        assert node.size == _expected(cls._catalogue["size"], arguments,
                                      _parents(cls, arguments))


@pytest.mark.parametrize(
    "cls", [c for c in NODES if c._catalogue["size"]["rule"] == "common"
            and "param" not in c._catalogue["size"]],
    ids=lambda c: c.__name__)
def test_a_node_of_common_size_refuses_two_sizes(cls):
    root = _root()
    with pytest.raises(latent.SizeIncompatibilityError):
        cls(_gp(root, 1), _gp(root, 2))


@pytest.mark.parametrize("cls", NODES, ids=lambda c: c.__name__)
def test_inducing_points_pass_through_a_node_as_it_declares(cls):
    claim = cls._catalogue["propagates_inducing"]
    args, kwargs = _calls(cls)[0]
    node = cls(*args, **kwargs)
    if claim is False:
        with pytest.raises(latent.BrokenPropagationError):
            _gp(node, 1)
        return
    _gp(node, 1)
    if claim == "parents" and _chained(cls) \
            and not cls._catalogue["requires_propagation"]:
        # and nothing passes through where a parent passes nothing on
        args, kwargs = _blocked(cls)
        with pytest.raises(latent.BrokenPropagationError):
            _gp(cls(*args, **kwargs), 1)


@pytest.mark.parametrize(
    "cls", [c for c in NODES if c._catalogue["category"] != "input"],
    ids=lambda c: c.__name__)
def test_what_a_node_passes_on_is_its_own_size(cls):
    """The inducing points a node passes on and their variance are both one
    column per output: `RadialTrend` passed on its parent's variance, as
    wide as the coordinates, and an `Add` over it and a GP node failed to
    stack the two. (An input passes on coordinates.)"""
    for args, kwargs in _calls(cls):
        node = cls(*args, **kwargs)
        if not node.propagates_inducing_points:
            continue
        # a GP node without children builds nothing to pass on
        _gp(node, 1).refresh(1e-6)
        for ip, ip_var in zip(node.inducing_points,
                              node.inducing_points_variance):
            assert ip.shape[1] == node.size, cls.__name__
            assert ip_var.shape == ip.shape, cls.__name__


@pytest.mark.parametrize(
    "cls", [c for c in NODES if _chained(c)],
    ids=lambda c: c.__name__)
def test_a_node_needs_inducing_points_as_it_declares(cls):
    args, kwargs = _blocked(cls)
    if cls._catalogue["requires_propagation"]:
        with pytest.raises(latent.BrokenPropagationError):
            cls(*args, **kwargs)
    else:
        cls(*args, **kwargs)


@pytest.mark.parametrize("cls", NODES, ids=lambda c: c.__name__)
def test_a_node_is_gaussian_as_it_declares(cls, built):
    """`True`, `False`, or `"parents"`: Gaussian with Gaussian parents,
    and not where a parent is not."""
    claim = built["classes"][catalogue.path(cls)]["gaussian"]
    args, kwargs = _calls(cls)[0]
    node = cls(*args, **kwargs)
    assert node.gaussian is (claim is not False)
    if claim == "parents" and _chained(cls) \
            and not cls._catalogue["requires_propagation"]:
        args, kwargs = _blocked(cls)
        assert cls(*args, **kwargs).gaussian is False


# --------------------------------------------------------------------------- #
# transforms and warpings: the widths they declare
# --------------------------------------------------------------------------- #
def _line(y=50.0):
    t = np.linspace(20.0, 80.0, 13)
    return np.stack([t, np.full_like(t, y)], axis=1), \
        np.tile([0.0, -1.0], [13, 1])


def _plane():
    y, z = np.meshgrid(np.linspace(0.0, 100.0, 5), np.linspace(0.0, 100.0, 5))
    points = np.stack([np.full(y.size, 50.0), y.ravel(), z.ravel()], axis=1)
    return points, np.tile([1.0, 0.0, 0.0], [len(points), 1])


def _transform_calls(cls):
    """`(args, kwargs, width in)` building `cls`."""
    line, down = _line()
    plane, across = _plane()
    column = np.stack([np.full(13, 50.0), np.linspace(20.0, 80.0, 13)],
                      axis=1)
    return {
        tr.Identity: ((), {}, 3), tr.Isotropic: ((2.0,), {}, 3),
        tr.Anisotropy2D: ((), {}, 2), tr.Anisotropy2DMath: ((), {}, 2),
        tr.Anisotropy2DDynamic: ((), {}, 2), tr.Anisotropy3D: ((), {}, 3),
        tr.Anisotropy3DMath: ((), {}, 3), tr.Anisotropy3DDynamic: ((), {}, 3),
        tr.ProjectionTo1D: ((3,), {}, 3), tr.AnisotropyARD: ((3,), {}, 3),
        tr.ChainedTransform: ((tr.Isotropic(2.0), tr.ProjectionTo1D(3)), {},
                              3),
        tr.SelectVariables: (([0, 2],), {}, 3),
        tr.NormalizeWithBoundingBox: (
            (geoml.data.BoundingBox.from_array(np.array([[0.0, 0.0, 0.0],
                                                        [1.0, 2.0, 3.0]])),),
            {}, 3),
        tr.Periodic: ((), {}, 3),
        tr.Concatenate: ((tr.Identity(), tr.ProjectionTo1D(3)), {}, 3),
        tr.RandomProjections: ((3, 5), {}, 3),
        tr.BellFault2D: ((np.array([20.0, 50.0]), np.array([80.0, 50.0])),
                         {}, 2),
        tr.ImplicitFault: ((line, down), {"reach": 30.0}, 2),
        tr.FaultDisplacement: ((plane, across), {"throw": 5.0,
                                                 "reach": 1000.0}, 3),
        tr.FaultNetwork: (([tr.FaultDisplacement(plane, across, throw=5.0,
                                                 reach=1000.0)],), {}, 3),
        tr.ImplicitFaultBlocks: (
            ([tr.ImplicitFault(line, down, reach=30.0),
              tr.ImplicitFault(column, np.tile([1.0, 0.0], [13, 1]),
                               reach=30.0)],), {}, 2),
    }[cls]


def _width(rule, arguments, given):
    if rule is None:
        return given
    kind = rule["rule"]
    if kind == "same_as_parent":
        return given
    if kind == "sum":
        return sum(int(np.asarray(t(np.ones([1, given]))).shape[1])
                   for t in arguments["transforms"])
    return _expected(rule, arguments, [])


TRANSFORMS = [c for c in catalogue.classes()
              if c.__module__ == "geoml.transform"]
WARPINGS = [c for c in catalogue.classes() if c.__module__ == "geoml.warping"]


@pytest.mark.parametrize("cls", TRANSFORMS, ids=lambda c: c.__name__)
def test_a_transform_takes_and_gives_the_widths_it_declares(cls):
    args, kwargs, width = _transform_calls(cls)
    transform = cls(*args, **kwargs)
    arguments = _bound(cls, args, kwargs)
    size = cls._catalogue["size"]
    if size["in"] is not None:
        assert width == _width(size["in"], arguments, width)
    x = np.random.default_rng(0).uniform(0.0, 100.0, (7, width))
    out = np.asarray(transform(tf.constant(x))).shape[1]
    if size["out"]["rule"] != "custom":
        assert out == _width(size["out"], arguments, width)


def _warping_calls(cls):
    return {wp.Identity: (3,), wp.Spline: (3,), wp.ZScore: (3,),
            wp.Center: (3,), wp.Softplus: (3,), wp.Log: (3,), wp.Scale: (3,),
            wp.BoxCox: (3,), wp.YeoJohnson: (3,), wp.Arcsinh: (3,),
            wp.SinhArcsinh: (3,), wp.Sigmoid: (3,),
            wp.ContinuousNormalizingFlow: (2,), wp.TensorProductFlow: (2,),
            wp.PCA: (4, 2), wp.RobustPCA: (4, 2), wp.CenteredLogRatio: (3,),
            wp.Rotation: (3,), wp.ScaledSimplex: (3,), wp.PowerSimplex: (3,),
            wp.ChainedWarping: (wp.ZScore(3), wp.PCA(3, 2))}[cls]


@pytest.mark.parametrize("cls", WARPINGS, ids=lambda c: c.__name__)
def test_a_warping_takes_and_gives_the_widths_it_declares(cls):
    args = _warping_calls(cls)
    warping = cls(*args)
    arguments = _bound(cls, args, {})
    size = cls._catalogue["size"]
    if size["in"]["rule"] != "custom":
        assert warping.size_in == _expected(size["in"], arguments, [])
    if size["out"]["rule"] == "same_as_parent":
        assert warping.size_out == warping.size_in
    elif size["out"]["rule"] != "custom":
        assert warping.size_out == _expected(size["out"], arguments, [])


# --------------------------------------------------------------------------- #
# likelihoods: every pairing they declare, built and trained a step
# --------------------------------------------------------------------------- #
_VARIABLE_NAMES = {"continuous": "continuous", "vector": "vector",
                   "compositional": "composition",
                   "mass_fraction": "mass_fraction", "rock_type": "rock_type",
                   "categorical": "categorical",
                   "ordered_rock_type": "ordered", "binary": "binary",
                   "anomaly": "anomaly"}


@pytest.fixture(scope="module")
def every_variable():
    n = 24
    rng = np.random.default_rng(0)
    coords = rng.uniform(0.0, 100.0, (n, 2))
    point = geoml.data.PointData(pd.DataFrame(coords, columns=["X", "Y"]),
                                 ["X", "Y"])
    rock = np.where(coords[:, 0] > 50.0, "granite", "basalt")
    point.add_continuous_variable("continuous", rng.uniform(1.0, 2.0, n))
    point.add_vector_variable("vector", ["a", "b"],
                              rng.uniform(1.0, 2.0, (n, 2)))
    point.add_compositional_variable(
        "composition", ["s", "t"], rng.dirichlet([3.0, 4.0], n))
    # zeros, and a row missing a part, which the model leaves out
    fractions = rng.dirichlet([3.0, 4.0, 2.0], n)
    fractions[:4, 2] = 0.0
    fractions[:4] /= fractions[:4].sum(axis=1, keepdims=True)
    fractions[4, 1] = np.nan
    point.add_mass_fraction_variable("mass_fraction", ["u", "v", "w"],
                                     fractions)
    point.add_rock_type_variable("rock_type", labels=("granite", "basalt"),
                                 measurements_a=rock)
    point.add_categorical_variable("categorical", ("granite", "basalt"), rock)
    point.add_rock_type_variable("ordered", labels=("granite", "basalt"),
                                 measurements_a=rock, ordered=True)
    point.add_binary_variable("binary", labels=("basalt", "granite"),
                              measurements=rock)
    point.add_anomaly_variable("anomaly", "granite", measurements=rock)
    return point


# the fixture's two categories, on one branch of each kind
_SIMPLEX_MAP = {"kind": "simplex", "latents": 1,
                "groups": ["granite", "basalt"], "contacts": [[0, 1]]}
_THRESHOLD_MAP = {"kind": "threshold", "groups": ["granite", "basalt"]}
# the mass fraction's three parts as categories
_FRACTION_MAP = {"kind": "threshold", "groups": ["u", "v", "w"]}


def _likelihood(cls, length):
    """`cls` sized for a variable of `length` columns; Gamma warped by the
    identity, its data being positive and its density zero below zero."""
    if cls in (lk.MultivariateGaussian, lk.MultivariateLaplace,
               lk.MultivariateEpsilonInsensitive, lk.MultivariateHuber):
        return cls(length)
    if cls is lk.Gamma:
        return cls(wp.Identity(length))
    if cls is lk.Mixture:
        return cls(wp.ZScore(length))
    if cls is lk.CensoredSimplex:
        return cls(wp.ChainedWarping(wp.PowerSimplex(length, alpha=0.5),
                                     wp.ZScore(length)))
    if cls is lk.LikelihoodMixture:
        return cls([lk.Gaussian(wp.ZScore(length)),
                    lk.Gaussian(wp.ZScore(length))], shares="latent")
    if cls in (lk.CategoricalGaussianIndicator,
               lk.HierarchicalGaussianIndicator):
        return cls(2)
    if cls is lk.OrderedGaussianIndicator:
        return cls(1)
    if cls is lk.CategoryMapIndicator:
        return cls(_SIMPLEX_MAP if length == 2 else _FRACTION_MAP)
    if cls in (lk.Bernoulli, lk.BernoulliMaximumMargin):
        return cls()
    return cls(wp.ZScore(length))


PAIRINGS = [(cls, kind) for cls in catalogue.classes()
            if cls.__module__ == "geoml.likelihood"
            for kind in cls._catalogue["accepts"]]


@pytest.mark.parametrize("cls,kind", PAIRINGS,
                         ids=lambda v: getattr(v, "__name__", v))
def test_a_likelihood_trains_on_every_variable_type_it_accepts(
        cls, kind, every_variable):
    name = _VARIABLE_NAMES[kind]
    variable = every_variable.variables[name]
    likelihood = _likelihood(cls, variable.length)
    geoml.set_seed(1234)
    root = latent.BasicInput(_points(), transform=tr.Isotropic(30.0))
    model = geoml.models.VGPNetwork(
        every_variable, name, likelihood,
        latent.BasicGP(root, size=likelihood.size),
        options=geoml.models.GPOptions(verbose=False, training_samples=4))
    model.train_full(max_iter=1)
    assert np.isfinite(model.training_log[-1])


# --------------------------------------------------------------------------- #
# persistence: every class offered survives a save
# --------------------------------------------------------------------------- #
def _instances(cls):
    if cls in NODES:
        args, kwargs = _calls(cls)[0]
        return cls(*args, **kwargs)
    if cls in TRANSFORMS:
        args, kwargs, _ = _transform_calls(cls)
        return cls(*args, **kwargs)
    if cls in WARPINGS:
        return cls(*_warping_calls(cls))
    if cls.__module__ == "geoml.likelihood":
        return _likelihood(cls, 1)
    covariance = kr.Covariance(kr.Gaussian(), tr.Isotropic(2.0))
    return {kr.Covariance: lambda: covariance, kr.Linear: kr.Linear,
            kr.Sum: lambda: kr.Sum(covariance,
                                   kr.Covariance(kr.Cubic())),
            kr.Product: lambda: kr.Product(covariance,
                                           kr.Covariance(kr.Cubic())),
            kr.Scale: lambda: kr.Scale(covariance)}.get(cls, cls)()


OFFERED = [c for c in catalogue.classes()
           if c._catalogue.get("stability", "public") != "internal"]


@pytest.mark.parametrize("cls", OFFERED, ids=lambda c: c.__name__)
def test_every_class_offered_survives_a_save(cls, tmp_path):
    """A model is saved by replaying its constructors, so a class that
    records no arguments, or takes one no store can hold, would build in
    the editor and fail at the save."""
    obj = _instances(cls)
    store = str(tmp_path / "object.zarr")
    group = zarr.open_group(store, mode="w")
    node = persistence._encode(obj, persistence._Writer(group, store))
    back = persistence._decode(json.loads(json.dumps(node)),
                               persistence._Reader(group, store))
    assert type(back) is cls


# --------------------------------------------------------------------------- #
# what trains: every parameter a class registers, listed or left out on purpose
# --------------------------------------------------------------------------- #
EXPERT_STATE = re.compile(r"(alpha_white|delta|bias)_\d+$")


def _named(item):
    """A listed name as a pattern, `{i}` standing for a family's number."""
    return re.compile(re.escape(item["name"]).replace(r"\{i\}", r"\d+") + "$")


def _matches(item, obj):
    return [n for n in obj.parameters if _named(item).match(n)]


@pytest.mark.parametrize("cls", OFFERED, ids=lambda c: c.__name__)
def test_what_a_class_trains_is_listed(cls, built):
    """A free parameter nobody can see is one the Inspector cannot fix, and
    one listed that is not there is a box that fails the Script."""
    obj = _instances(cls)
    items = built["classes"][catalogue.path(cls)]["trainable"]
    for name, parameter in obj.parameters.items():
        if EXPERT_STATE.match(name):
            continue
        item = next((i for i in items if _named(i).match(name)), None)
        if item is None:
            assert parameter.fixed, name
        elif parameter.fixed:
            assert "fixed_when" in item, name
    for item in items:
        if "exists_when" not in item:
            assert _matches(item, obj), item


def test_an_expert_s_own_state_is_not_listed(built):
    for name, entry in built["classes"].items():
        if entry["stability"] == "internal":
            assert "trainable" not in entry
            continue
        for item in entry["trainable"]:
            assert not EXPERT_STATE.match(item["name"].replace("{i}", "0")), \
                (name, item)


def _gaussians():
    return [lk.Gaussian(wp.ZScore(1)), lk.Gaussian(wp.ZScore(1))]


def _conditioned_builds():
    """`(class, args, kwargs, facts)`: each condition a declaration states,
    built true and false. The facts are what no argument says."""
    builds = []
    for cls in (latent.BasicGP, latent.UncertainInputGP,
                latent.MultiStructureGP):
        for fixed in (True, False):
            args, kwargs = _calls(cls)[0]
            builds.append((cls, args, dict(kwargs, fix_range=fixed), {}))
    root = _root()
    for parent, size in ((1, 2), (1, 3), (2, 2)):
        builds.append((latent.Linear, (_gp(root, parent),), {"size": size},
                       {"parent_size": parent}))
    for reach in (0.5, None):
        args, kwargs = _calls(latent.GPWalk)[0]
        builds.append((latent.GPWalk, args, dict(kwargs, reach=reach), {}))
    for fixed in (True, False):
        builds.append((wp.Rotation, (3,), {"fixed": fixed}, {}))
        builds.append((wp.PowerSimplex, (3,), {"fixed": fixed}, {}))
    for points, normals in (_plane(), _line()):
        for extra in ({}, {"drag": True}, {"profile": "bell"}):
            builds.append((tr.FaultDisplacement, (points, normals),
                           dict(extra, throw=5.0, reach=1000.0),
                           {"input_dimension": points.shape[1]}))
    for shares in ("latent", "fixed"):
        builds.append((lk.LikelihoodMixture, (_gaussians(),),
                       {"shares": shares}, {}))
    for cls in (lk.CategoricalGaussianIndicator,
                lk.HierarchicalGaussianIndicator):
        for bias in (True, False):
            builds.append((cls, (2,), {"bias": bias}, {}))
    for levels in (1, 3):
        builds.append((lk.OrderedGaussianIndicator, (levels,), {}, {}))
    for cls in (lk.Gaussian, lk.Laplace, lk.Gamma, lk.StudentT,
                lk.EpsilonInsensitive, lk.Huber):
        for nugget in ({}, {"nugget": 0.1, "nugget_range": 1.0}):
            builds.append((cls, (), nugget, {}))
    simplex = wp.ChainedWarping(wp.PowerSimplex(3, alpha=0.5), wp.ZScore(3))
    for nugget in ({}, {"nugget": 0.1, "nugget_range": 1.0}):
        builds.append((lk.CensoredSimplex, (simplex,), nugget, {}))
    for spec in (_SIMPLEX_MAP, _THRESHOLD_MAP):
        for split in (True, False):
            builds.append((lk.CategoryMapIndicator, (spec,),
                           {"train_split": split},
                           {"branch_kind": {spec["kind"]}}))
    return builds


def _holds(condition, arguments, facts):
    """Every clause of a declared condition: an argument's value, and the
    facts no argument says."""
    for clause, wanted in condition.items():
        if clause in ("parent_size", "input_dimension"):
            if facts[clause] != wanted:
                return False
        if clause == "branch_kind" and wanted not in facts[clause]:
            return False
    if "argument" not in condition:
        return True
    value = arguments[condition["argument"]]
    if "equals" in condition and value != condition["equals"]:
        return False
    if "differs" in condition and value == condition["differs"]:
        return False
    return "at_least" not in condition or value >= condition["at_least"]


def test_every_condition_declared_is_what_the_class_does(built):
    """Read as a program would read them: whether a parameter exists and
    whether it starts fixed, from the arguments alone."""
    seen = set()
    for cls, args, kwargs, facts in _conditioned_builds():
        obj = cls(*args, **kwargs)
        arguments = _bound(cls, args, kwargs)
        for item in built["classes"][catalogue.path(cls)]["trainable"]:
            exists = _holds(item.get("exists_when", {}), arguments, facts)
            found = _matches(item, obj)
            assert bool(found) == exists, (cls, item, kwargs)
            if "exists_when" in item:
                seen.add((cls, item["name"], "exists_when", exists))
            if not exists:
                continue
            fixed = "fixed_when" in item and _holds(
                item["fixed_when"], arguments, facts)
            assert all(obj.parameters[n].fixed == fixed for n in found), \
                (cls, item, kwargs)
            if "fixed_when" in item:
                seen.add((cls, item["name"], "fixed_when", fixed))
    for cls in OFFERED:
        for item in built["classes"][catalogue.path(cls)]["trainable"]:
            for key in {"exists_when", "fixed_when"} & set(item):
                for outcome in (True, False):
                    assert (cls, item["name"], key, outcome) in seen, \
                        (cls.__name__, item, outcome)


def test_a_family_counts_what_it_says(built):
    args, kwargs = _calls(latent.MultiStructureGP)[0]
    kwargs = dict(kwargs, n_structures=3)
    cases = [(latent.MultiStructureGP, args, kwargs), (wp.Spline, (2,), {})]
    for cls, args, kwargs in cases:
        obj = cls(*args, **kwargs)
        arguments = _bound(cls, args, kwargs)
        items = [i for i in built["classes"][catalogue.path(cls)]["trainable"]
                 if "per" in i]
        assert items
        for item in items:
            assert len(_matches(item, obj)) == arguments[item["per"]]
    families = {cls for cls in OFFERED for item in built["classes"][
        catalogue.path(cls)]["trainable"] if "per" in item}
    assert families == {case[0] for case in cases}


@pytest.mark.parametrize("cls", [latent.BasicInput, latent.GaussianInput,
                                 latent.GradientConstrainedInput],
                         ids=lambda c: c.__name__)
def test_an_argument_fixes_what_it_says(cls, built):
    (fixes,) = built["classes"][catalogue.path(cls)]["fixes"]
    for flag in (True, False):
        args, kwargs = _calls(cls)[0]
        kwargs = dict(kwargs, **{fixes["argument"]: flag})
        cls(*args, **kwargs)
        target = _bound(cls, args, kwargs)[fixes["param"]]
        assert target.all_parameters
        assert all(p.fixed == flag for p in target.all_parameters)


def _start_calls():
    """A value for every argument a parameter starts from, `(class, args,
    kwargs)`."""
    plane, across = _plane()
    return [
        (tr.Isotropic, (), {"r": 3.0}),
        (tr.Anisotropy2D, (), {"maxrange": 3.0, "minrange_fct": 0.5,
                               "azimuth": 30.0}),
        (tr.Anisotropy2DMath, (), {"range_x": 3.0, "range_y": 2.0,
                                   "theta": 30.0}),
        (tr.Anisotropy3D, (), {"maxrange": 3.0, "midrange_fct": 0.5,
                               "minrange_fct": 0.25, "azimuth": 30.0,
                               "dip": 20.0, "rake": 10.0}),
        (tr.Anisotropy3DMath, (), {"range_x": 3.0, "range_y": 2.0,
                                   "range_z": 1.5, "theta_x": 30.0,
                                   "theta_y": 20.0, "theta_z": 10.0}),
        (tr.FaultDisplacement, (plane, across),
         {"throw": 5.0, "strike_slip": 2.0, "width": 3.0, "reach": 1000.0}),
        (wp.ZScore, (3,), {"mean": [1.0, 2.0, 3.0], "std": [1.0, 2.0, 3.0]}),
        (wp.Center, (3,), {"mean": [1.0, 2.0, 3.0]}),
        (wp.Scale, (3,), {"scale": 2.0}),
        (wp.BoxCox, (3,), {"exponent": 0.5}),
        (wp.YeoJohnson, (3,), {"exponent": 0.5}),
        (wp.Arcsinh, (3,), {"scale": 2.0}),
        (wp.SinhArcsinh, (3,), {"skewness": 0.5, "tailweight": 2.0}),
        (wp.PowerSimplex, (3,), {"alpha": 0.5}),
        (lk.Mixture, (wp.ZScore(1),), {"weights": [0.3, 0.7]}),
        (lk.LikelihoodMixture, (_gaussians(),), {"weights": [0.3, 0.7]}),
        (lk.Bernoulli, (), {"shift": 1.0}),
        (kr.RationalQuadratic, (), {"scale": 2.0})] + [
        (cls, (), {"nugget": 0.3, "nugget_range": 2.0})
        for cls in (lk.Gaussian, lk.Laplace, lk.Gamma, lk.StudentT,
                    lk.EpsilonInsensitive, lk.Huber)] + [
        (lk.CensoredSimplex, (wp.ChainedWarping(
            wp.PowerSimplex(3, alpha=0.5), wp.ZScore(3)),),
         {"nugget": 0.3, "nugget_range": 2.0})]


def test_a_parameter_starts_from_the_argument_it_names(built):
    tested = set()
    for cls, args, kwargs in _start_calls():
        obj = cls(*args, **kwargs)
        for item in built["classes"][catalogue.path(cls)]["trainable"]:
            if "start" in item:
                value = np.asarray(obj.parameters[item["name"]].get_value())
                assert np.allclose(value, kwargs[item["start"]]), (cls, item)
                tested.add((cls, item["name"]))
    declared = {(cls, item["name"]) for cls in OFFERED
                for item in built["classes"][catalogue.path(cls)]["trainable"]
                if "start" in item}
    assert declared == tested


def test_a_parameter_held_fixed_by_name_stays_there_and_says_so_when_reopened(
        tmp_path):
    geoml.set_seed(1234)
    x = np.random.default_rng(0).uniform(0.0, 100.0, (40, 2))
    data = geoml.data.PointData.from_array(x, ["X", "Y"])
    data.add_continuous_variable("V", np.sin(x[:, 0] / 20.0))
    gp = latent.BasicGP(latent.BasicInput(_points(), tr.Isotropic(30.0)))
    likelihood = lk.Gaussian()
    model = geoml.models.VGPNetwork(
        data, "V", likelihood, gp,
        options=geoml.models.GPOptions(verbose=False))
    likelihood.parameters["noise"].fix()
    gp.parameters["ranges"].fix()
    noise = np.asarray(likelihood.parameters["noise"].get_value()).copy()
    ranges = np.asarray(gp.parameters["ranges"].get_value()).copy()
    model.train_full(max_iter=3)
    assert np.array_equal(
        np.asarray(likelihood.parameters["noise"].get_value()), noise)
    assert np.array_equal(np.asarray(gp.parameters["ranges"].get_value()),
                          ranges)
    path = str(tmp_path / "model.zarr")
    model.save(path)
    back = geoml.models.VGPNetwork.open(path)
    assert back.likelihoods[0].parameters["noise"].fixed
    assert back.leaves[0].parameters["ranges"].fixed
    assert not back.leaves[0].parameters["alpha_white_0"].fixed


# --------------------------------------------------------------------------- #
# descriptions: the prose of when and how, for everything offered
# --------------------------------------------------------------------------- #
def test_everything_offered_describes_itself(built):
    """A reading program shows the description as help; one left empty is
    a class it cannot explain."""
    empty = [n for n, e in built["classes"].items()
             if e["stability"] != "internal" and not e["description"]]
    empty += [n for n, e in built["containers"].items()
              if not e["description"]]
    empty += [n for n, e in built["functions"].items()
              if not e["description"]]
    assert empty == []


def test_every_parameter_offered_has_a_doc(built):
    """A reading program shows a parameter's doc where its value is chosen.
    Wherever an entry lists parameters -- a class, a function, a method of
    a container -- each says what it is; internal classes are not offered."""
    empty = []

    def walk(entry, path):
        if isinstance(entry, dict):
            if entry.get("stability") == "internal":
                return
            for p in entry.get("params") or []:
                if not p.get("doc"):
                    empty.append("%s.%s" % (path, p["name"]))
            for key, value in entry.items():
                walk(value, "%s/%s" % (path, key))
        elif isinstance(entry, list):
            for i, value in enumerate(entry):
                walk(value, "%s[%d]" % (path, i))

    walk(built, "")
    assert empty == []


def test_a_description_is_not_its_summary(built):
    for name, entry in built["classes"].items():
        if entry["description"]:
            assert not entry["description"].startswith(entry["summary"]), \
                name


# --------------------------------------------------------------------------- #
# bounds: what a constructor clips, declared, and said when it happens
# --------------------------------------------------------------------------- #
# arguments that set a parameter of another name
ALIASES = {(tr.Isotropic, "r"): "range", (wp.Scale, "scale"): "std"}
# bounds read off the data a fault is fitted to, which no declaration holds,
# and bounds a given scale sets about itself, which cannot clip it
DATA_BOUNDED = {(tr.FaultDisplacement, "throw"),
                (tr.FaultDisplacement, "strike_slip"),
                (tr.FaultDisplacement, "width"),
                (wp.ZScore, "std"), (wp.Scale, "scale")}


def _clipped_arguments(cls, obj):
    """`{argument: (min, max)}` for every argument whose value lands in a
    parameter that clips it."""
    import geoml.parameter as gpr
    out = {}
    for argument in inspect.signature(cls).parameters:
        name = ALIASES.get((cls, argument), argument)
        p = obj.parameters.get(name)
        if type(p) not in (gpr.RealParameter, gpr.PositiveParameter) \
                or (cls, argument) in DATA_BOUNDED:
            continue
        low = np.unique(np.asarray(p._back_transform(p.min_transformed)))
        high = np.unique(np.asarray(p._back_transform(p.max_transformed)))
        assert low.size == 1 and high.size == 1, (cls, argument)
        out[argument] = (float(low[0]), float(high[0]))
    return out


@pytest.mark.parametrize("cls", OFFERED, ids=lambda c: c.__name__)
def test_every_bound_a_constructor_clips_to_is_declared(cls, built):
    obj = _instances(cls)
    params = {p["name"]: p for p in built["classes"][catalogue.path(cls)]
              ["params"]}
    for argument, (low, high) in _clipped_arguments(cls, obj).items():
        declared = params[argument].get("constraints", {})
        assert np.isclose(declared.get("min", np.nan), low), \
            (argument, declared)
        assert np.isclose(declared.get("max", np.nan), high), \
            (argument, declared)


def test_a_value_outside_its_bounds_is_clipped_with_a_warning():
    with pytest.warns(UserWarning, match=r"Anisotropy3D: dip = 120"):
        anisotropy = tr.Anisotropy3D(dip=120)
    assert float(anisotropy.parameters["dip"].get_value()) == 90.0


def test_a_value_inside_its_bounds_says_nothing(recwarn):
    tr.Anisotropy3D(dip=45, midrange_fct=0.5)
    assert not [w for w in recwarn if "clipped" in str(w.message)]


def test_an_angle_wraps_without_a_warning(recwarn):
    anisotropy = tr.Anisotropy2D(azimuth=200)
    assert not [w for w in recwarn if "clipped" in str(w.message)]
    assert float(anisotropy.parameters["azimuth"].get_value()) == 20.0


# --------------------------------------------------------------------------- #
# what a network can and cannot use
# --------------------------------------------------------------------------- #
def test_the_kernels_a_gp_node_should_not_take_say_so(built):
    refused = {n for n, e in built["classes"].items()
               if e.get("network") is False}
    assert refused == {"geoml.kernels.Constant", "geoml.kernels.Cosine",
                       "geoml.kernels.Cubic", "geoml.kernels.Spherical"}


def test_the_multivariate_likelihoods_are_not_offered(built):
    for name in ("Gaussian", "Laplace", "EpsilonInsensitive", "Huber"):
        entry = built["classes"]["geoml.likelihood.Multivariate" + name]
        assert entry["stability"] == "internal"


def test_a_categorical_likelihood_says_how_its_realizations_are_contoured(
        built):
    for name, entry in built["classes"].items():
        if entry["category"] == "likelihood" \
                and set(entry["accepts"]) & {"rock_type", "categorical"}:
            # every categorical likelihood stores its realizations as
            # category fields since 0.12.4, so one rule reads them all
            assert entry["contour_rule"] == "largest", name


def test_a_likelihood_says_what_train_sem_does_with_it(built):
    import geoml.likelihood as likelihood
    for name, entry in built["classes"].items():
        if entry["category"] != "likelihood":
            continue
        cls = getattr(likelihood, name.rsplit(".", 1)[1])
        assert entry["train_sem"] == (
            "never" if not cls._EM_COMPLETES else
            "only_when_mixing" if getattr(cls, "_SEM_ONLY_WHEN_MIXING",
                                          False) else "when_mixing"), name
    classes = built["classes"]
    assert classes["geoml.likelihood.Gaussian"]["train_sem"] == "when_mixing"
    assert classes["geoml.likelihood.CensoredSimplex"]["train_sem"]         == "only_when_mixing"
    assert classes["geoml.likelihood.Bernoulli"]["train_sem"] == "never"
    assert "geoml.models.VGPNetwork.train_sem" in built["workflow"]["fit"][
        "train"]


def test_a_pca_without_components_keeps_its_width():
    for cls in (wp.PCA, wp.RobustPCA):
        rule = cls._catalogue["size"]["out"]
        arguments = _bound(cls, (4,), {})
        assert cls(4).size_out == _expected(rule, arguments, []) == 4
        arguments = _bound(cls, (4, 2), {})
        assert cls(4, 2).size_out == _expected(rule, arguments, []) == 2


# --------------------------------------------------------------------------- #
# the columns a variable writes
# --------------------------------------------------------------------------- #
ROLES = {"measurement", "value", "uncertainty", "weight"}
SCALES = {"unit", "unit_squared", "latent", "latent_squared",
          "unit_interval", "log_odds", "classes", "flag", "ordinal",
          "dimensionless", "field"}


def _variable_classes():
    import geoml.data.variables as variables
    found = []
    for cls_name, _ in catalogue.VARIABLES.values():
        cls = getattr(variables, cls_name)
        found += [cls] + ([cls._PART] if cls._PART is not None else [])
    return list(dict.fromkeys(found))


@pytest.mark.parametrize("cls", _variable_classes(), ids=lambda c: c.__name__)
def test_every_column_a_variable_writes_says_what_it_is(cls):
    written = set(cls._ZARR_ATTRS) | set(cls._DICT_FAMILIES) \
        | ({"simulations"} if cls._ZARR_HAS_SIMS else set()) \
        | (set(cls._REALIZATION_STORES) - {"simulations"})
    assert set(cls._COLUMNS) == written
    for name, (role, scale) in cls._COLUMNS.items():
        assert role in ROLES and scale in SCALES, name
    assert set(cls._FAMILY_KEYS) == set(cls._DICT_FAMILIES)
    assert set(cls._FAMILY_KEYS.values()) <= {"cutoff", "probability",
                                              "component", "population"}


def test_the_catalogue_lists_every_variable_type_s_columns(built):
    for name, entry in built["variable_types"].items():
        # a latent variable's columns are all its parts'
        assert entry["columns"] or entry.get("part_columns"), name
    assert "part_columns" in built["variable_types"]["rock_type"]
    assert built["variable_types"]["latent"]["part_columns"][
        "latent_variance"] == {"role": "uncertainty",
                               "scale": "latent_squared"}
    assert built["variable_types"]["continuous"]["columns"]["dispersion"] \
        == {"role": "uncertainty", "scale": "unit_squared"}


# --------------------------------------------------------------------------- #
# containers: listed, built, predicted into
# --------------------------------------------------------------------------- #
def test_every_public_container_is_listed_or_left_out_with_a_reason():
    import geoml.data as data
    found = set()
    for label, cls in vars(data).items():
        if inspect.isclass(cls) and not label.startswith("_") \
                and issubclass(cls, data._SpatialData):
            found.add(catalogue.path(cls))
    listed = set(catalogue.CONTAINERS) | set(catalogue.CONTAINERS_LEFT_OUT)
    assert found == listed


def _model(n_dim):
    geoml.set_seed(1234)
    rng = np.random.default_rng(0)
    coords = rng.uniform(0.0, 100.0, (30, n_dim))
    point = geoml.data.PointData.from_array(coords)
    point.add_continuous_variable("V", coords[:, 0] / 50.0)
    model = geoml.models.VGPNetwork(
        point, "V", lk.Gaussian(),
        latent.BasicGP(latent.BasicInput(_points(8, n_dim),
                                         transform=tr.Isotropic(30.0)),
                       size=1),
        options=geoml.models.GPOptions(verbose=False))
    model.train_full(max_iter=1)
    return model


def _mesh(cls):
    points = np.array([[10.0, 10, 10], [90, 10, 10], [50, 90, 10],
                       [50, 50, 90]])
    triangles = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    if cls in (geoml.data.Surface3D, geoml.data.DTM3D):
        triangles = triangles[:1]
    normals = geoml.math.geometry.vertex_normals(points, triangles)
    return cls(points, triangles, normals)


def _container(name):
    d = geoml.data
    frame = pd.DataFrame({"X": [10.0, 50.0], "Y": [20.0, 60.0],
                          "Z": [5.0, 40.0], "vX": [1.0, 2.0],
                          "vY": [1.0, 2.0], "vZ": [1.0, 2.0]})
    cls = catalogue.resolve(name)
    return {
        d.PointData: lambda: d.PointData(frame, ["X", "Y", "Z"]),
        d.GaussianData: lambda: d.GaussianData(frame, ["X", "Y", "Z"],
                                               ["vX", "vY", "vZ"]),
        d.DirectionalData: lambda: d.DirectionalData(
            frame, ["X", "Y", "Z"], ["vX", "vY", "vZ"]),
        d.Section3D: lambda: d.Section3D([50, 50, 50], 30, 60, 40, 30, 3, 3),
        d.Grid1D: lambda: d.Grid1D(0.0, 4, 20.0),
        d.Grid2D: lambda: d.Grid2D([0, 0], [3, 3], [30, 30]),
        d.Grid3D: lambda: d.Grid3D([0, 0, 0], [2, 2, 2], [40, 40, 40]),
        d.RotatedGrid3D: lambda: d.RotatedGrid3D([0, 0, 0], [2, 2, 2],
                                                 [40, 40, 40], azimuth=30),
        d.Blocks1D: lambda: d.Blocks1D(0.0, 4, 20.0, discretization=[2]),
        d.Blocks2D: lambda: d.Blocks2D([0, 0], [3, 3], [30, 30],
                                       discretization=[2, 2]),
        d.Blocks3D: lambda: d.Blocks3D([0, 0, 0], [2, 2, 2], [40, 40, 40],
                                       discretization=[2, 2, 2]),
        d.RotatedBlocks3D: lambda: d.RotatedBlocks3D(
            [0, 0, 0], [2, 2, 2], [40, 40, 40], azimuth=30,
            discretization=[2, 2, 2]),
        d.BlockSet3D: lambda: d.BlockSet3D([0, 0, 0], [2, 2, 2],
                                           [40, 40, 40]),
        d.RotatedBlockSet3D: lambda: d.RotatedBlockSet3D(
            [0, 0, 0], [2, 2, 2], [40, 40, 40], azimuth=30),
    }.get(cls, lambda: _mesh(cls))()


@pytest.fixture(scope="module")
def models():
    return {n: _model(n) for n in (1, 2, 3)}


@pytest.mark.parametrize("name", catalogue.CONTAINERS)
def test_a_container_is_built_and_predicted_into_as_it_declares(
        name, built, models):
    entry = built["containers"][name]
    container = _container(name)
    for method in entry["methods"]:
        assert callable(getattr(container, method))
    if not entry["predict_target"]:
        return
    model = models[container.n_dim]
    model.predict(container, n_sim=2)
    assert not container.unpredicted().any()


# --------------------------------------------------------------------------- #
# what the expected kernel refuses (GeoScape's item 57)
# --------------------------------------------------------------------------- #
class _Checked:
    """The model's own check, on a network and options without a model."""
    _check_expected_kernel = geoml.models.VGPNetwork._check_expected_kernel
    _check_deep_moments = geoml.models.VGPNetwork._check_deep_moments
    _full_variance = geoml.models.VGPNetwork._full_variance

    def __init__(self, leaf, options):
        self.leaf, self.options = leaf, options

    def _nodes(self):
        return [self.leaf] + self.leaf.get_unique_parents()


def _joint(obj):
    return type(obj)._catalogue.get("joint", {})


def _category(obj):
    return type(obj)._catalogue["category"]


def _feeds_gp(node):
    for child in node.children:
        if _category(child) == "latent":
            return True
        if child.propagates_inducing_points and _feeds_gp(child):
            return True
    return False


def _declared_refusal(leaf, options):
    """Whether the declarations alone say the network is refused."""
    required = geoml.models.GPOptions._catalogue["joint"]["requires"]
    if any(getattr(options, k) != v for k, v in required.items()):
        return True
    for node in [leaf] + leaf.get_unique_parents():
        joint, below = _joint(node), node.get_unique_parents()
        random = [_joint(p).get("random", False) for p in below]
        if _category(node) == "latent":
            kernel = _joint(node.kernel)
            if kernel.get("refused"):
                return True
        rule = joint.get("random_below")
        if rule == "refused" and any(random):
            return True
        if rule == "inputs" and any(r is True for r in random):
            return True
        if rule == "kernel" and any(random) \
                and not kernel["uncertain_input"]:
            return True
        if joint.get("read_by_gp") is False and _feeds_gp(node):
            return True
        if "field_kernel" in joint \
                and not _joint(node.field.kernel)["uncertain_input"]:
            return True
        if options.full_variance \
                and options.deep_moments in joint.get(
                    "deep_moments_refused", ()) \
                and any(r is True and _category(p) != "input"
                        for p, r in zip(below, random)):
            return True
    return False


def _checked_refusal(leaf, options):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            _Checked(leaf, options)._check_expected_kernel()
        except ValueError:
            return True
    return False


KERNELS = [c for c in catalogue.classes()
           if c._catalogue["category"] == "kernel"]
GP_NODES = [latent.BasicGP, latent.AdditiveGP, latent.UncertainInputGP,
            latent.MultiStructureGP]


def _below():
    """A node to stand under the one checked, of every kind there is to
    meet: certain, a random input, random two nodes down, a walk, and the
    gradient-constrained input."""
    root = _root()
    return {
        "input": root,
        "gaussian input": latent.GaussianInput(
            _points(), transform=tr.Isotropic(30.0)),
        "gp": _gp(root, 2),
        "linear over a gp": latent.Linear(_gp(root, 3), size=2),
        "walk": latent.GPWalk(_gp(root, 2)),
        "gradient": latent.GradientConstrainedInput(
            _points(), _directions(),
            kr.Covariance(kr.Gaussian(), tr.Isotropic(30.0)), size=2)}


def _options(**kwargs):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return geoml.models.GPOptions(verbose=False, **kwargs)


def test_every_kernel_and_node_with_a_rule_is_published(built):
    for cls in KERNELS:
        assert "joint" in cls._catalogue, cls.__name__
    for name, entry in built["classes"].items():
        cls = catalogue.resolve(name)
        if "joint" in cls.__dict__.get("_catalogue", {}):
            assert entry["joint"] == cls._catalogue["joint"], name
    assert built["functions"]["geoml.models.GPOptions"]["joint"] == {
        "requires": {}}


@pytest.mark.parametrize("cls", GP_NODES, ids=lambda c: c.__name__)
def test_a_gp_node_is_refused_as_its_declarations_say(cls):
    options = _options()
    agreed = 0
    for kernel in KERNELS:
        if kernel._catalogue.get("network") is False:
            with pytest.raises(ValueError, match="a GP node takes"):
                cls(_root(), size=1, kernel=kernel())
            continue
        for kind, below in _below().items():
            for above in (False, True):
                node = cls(below, size=1, kernel=kernel())
                leaf = latent.BasicGP(node, size=1) if above else node
                declared = _declared_refusal(leaf, options)
                assert declared == _checked_refusal(leaf, options), \
                    (kernel.__name__, kind, above)
                agreed += declared
    assert agreed > 0


def test_a_walk_a_trend_and_the_inputs_are_refused_as_declared():
    options = _options()
    cases = []
    for kernel in KERNELS:
        # a walk's field is a GP node, so a kernel no node takes never
        # reaches a walk
        if kernel._catalogue.get("network") is False:
            continue
        field = latent.BasicGP(_root(), size=2, kernel=kernel())
        cases.append(latent.GPWalk(field))
    for below in _below().values():
        cases.append(latent.RadialTrend(below, size=1))
    gradient = _below()["gradient"]
    cases += [latent.BasicGP(gradient, size=1),
              latent.BasicGP(latent.Linear(gradient, size=1), size=1),
              latent.Linear(_below()["gradient"], size=1)]
    for leaf in cases:
        assert _declared_refusal(leaf, options) \
            == _checked_refusal(leaf, options), leaf.name


def test_the_options_and_the_deep_moments_are_refused_as_declared():
    for below in ("input", "gp", "gaussian input", "walk"):
        leaf = latent.AdditiveGP(_below()[below], size=1)
        for full in (False, True):
            for form in ("quadrature", "hinge", "blur", "bound"):
                options = _options(full_variance=full, deep_moments=form)
                assert _declared_refusal(leaf, options) \
                    == _checked_refusal(leaf, options), (below, full, form)
    assert not _declared_refusal(_gp(_root(), 1), _options())


def test_the_workflow_names_a_height_interpolated_over_a_grid(built):
    """GeoScape's item 60: a Script fits `HermiteRBF` to heights alone and
    evaluates it at a Grid2D's nodes, from what the catalogue says."""
    surface = built["workflow"]["surface"]
    fit = built["functions"][surface["fit"]]
    params = {p["name"]: p for p in fit["params"]}
    assert params["basis"]["type"] == "enum"
    assert params["basis"]["constraints"]["choices"] == \
        ["cubic", "thin_plate", "linear"]
    assert params["basis"]["default"] == "cubic"
    assert params["transform"]["type"] == "ref:transform"
    assert params["normals"]["default"] is None
    assert params["max_error"]["type"] == "float"
    assert fit["description"] and \
        built["functions"][surface["evaluate"]]["description"]
    assert [p["name"] for p in built["functions"][surface["evaluate"]][
        "params"]] == ["x"]

    rng = np.random.default_rng(0)
    points = rng.uniform(0, 100, (200, 2))
    heights = 50 + 10 * np.sin(points[:, 0] / 15) + 0.2 * points[:, 1]
    grid = geoml.data.Grid2D([0, 0], [51, 51], [2, 2])
    for basis in params["basis"]["constraints"]["choices"]:
        rbf = catalogue.resolve(surface["fit"])(
            points, values=heights, normals=False, basis=basis)
        at_grid = np.asarray(rbf(grid.coordinates))
        assert at_grid.shape == (grid.n_data,) and np.isfinite(at_grid).all()
        np.testing.assert_allclose(np.asarray(rbf(points)), heights,
                                   atol=1e-8)
        assert heights.min() - 15 < at_grid.min()
        assert at_grid.max() < heights.max() + 15
