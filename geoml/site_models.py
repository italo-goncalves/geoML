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
The per-datum site model: a variational model with no inducing points.

`SiteVGP` is built as `models.VGPNetwork` is -- data, variables, likelihoods
and a tree of latent nodes -- but conditions each location on the data
nearest it instead of on inducing points. See `docs/subset-conditioning.md`.
"""

__all__ = ["SiteVGP", "CoregionalGP"]

from collections.abc import Sequence

import copy as _copy
import warnings as _warnings

import numpy as _np
import scipy.optimize as _optimize
import scipy.spatial as _spatial
import tensorflow as _tf

import geoml.data as _data
import geoml.latent.nearest as _nearest
import geoml.latent.network as _network
import geoml.latent.sites as _sites
import geoml.latent.vecchia as _vecchia
import geoml.likelihood as _lk
import geoml.math.tf as _tftools
import geoml.models as _models
from geoml.data import neighbours as _neighbours


class SiteVGP(_models._NearestConditioning, _models._GPModel):
    """
    Variational Gaussian process model on the data nearest each location.

    The construction is that of `VGPNetwork`, with a tree of `geoml.latent.
    sites` nodes in place of `geoml.latent` ones: a `SiteInput` on the data's
    coordinates, a `SiteGP` on it, and a likelihood from `geoml.likelihood`
    on the variable. There are no inducing points: every location is
    conditioned on its `n_near` nearest data, its *neighbourhood*. Design
    record: `docs/subset-conditioning.md`.

    With a Gaussian likelihood and no censored data there are no sites: the
    model is `NearestGP` in the form `VGPNetwork` is built, with the
    likelihood's warping and noise, and its training objective, `predict`,
    tiles, blocks, search ellipsoid and realizations are `NearestGP`'s
    (`NearestGP.predict` describes them). The field has variance one; the
    scale of the data is the warping's and the noise's.

    With a `Bernoulli` (probit; on a binary variable), `Laplace`, `Huber`,
    `EpsilonInsensitive` or `StudentT` likelihood (on a continuous one) each
    datum has a *site*, a precision and a natural mean, found by
    `train_sites` and saved with the model. A location is then conditioned
    on its nearest sites, taken as Gaussian data of value natural mean over
    precision and noise variance one over precision, and the variable's
    fields are written by the likelihood's own `predict`. `train_full` fits
    the kernel's and the Bernoulli's parameters by cycles of `train_sites`
    and a maximization of the nearest-neighbour density of the sites' values
    ("rule S" of the design record); the other likelihoods' parameters are
    held at the values they were given.

    **A categorical variable.** A `CategoricalGaussianIndicator` on a
    categorical variable, with a leaf `SiteGP(root, size=n, ...)` of one
    latent for each of its `n` categories, as `VGPNetwork` writes it with
    `BasicGP(size=n)`: the latents are independent a priori, with one
    kernel and one set of ranges between them. A datum has a site, a
    precision and a natural mean, for each latent (`sites()` returns two
    `[n_data, n]` arrays), the posterior being mean-field across the latents
    and the likelihood a sum over them, so each latent's site moves from
    its own local marginal. The likelihood's own expected log-likelihood
    gives the targets, the precisions are held at or above `1e-8`, and the
    sweeps are accelerated (`train_sites`); the fixed point is the maximum
    of the bound over sites of non-negative precision, which is not
    `VGPNetwork`'s optimum where the data disagree with their neighbours
    (design record, "Categorical variables"). `train_full` does not fit the
    kernel of a categorical variable and says so: set the ranges and the
    transform, and call `train_sites`. `predict` writes every field
    `VGPNetwork` writes (`probability`, `entropy`, `uncertainty`,
    `indicator`, `proportions`, `divided`, the winning category, each
    category's latent mean and variance); with `n_sim` above zero the
    latents' realizations are independent, latent `l` taking the seed
    `options.seed + 1000 l`. The other categorical likelihoods
    (`HierarchicalGaussianIndicator`, `CategoryMapIndicator`,
    `OrderedGaussianIndicator`) and the compositional ones are refused.

    **A second layer.** Two variables, the parent's and the child's, make a
    deep model of two layers, built as `VGPNetwork`'s are: a `SiteGP`
    `inner` on the root, which has a Gaussian likelihood of its own variable
    (the parent), and a `SiteGP` on `geoml.latent.Concatenate(root, inner)`
    (the child), which has a `Bernoulli` likelihood. `variables` is
    `{"P": Gaussian, "B": Bernoulli}` and `latent_network` is `[inner,
    child]`, in the same order. The child reads the coordinates and the
    parent's output together, its `ranges` holding one more value than the
    root has dimensions. Neighbourhoods are found in the coordinates alone,
    in the child's ranges of them. The child's covariance between two
    locations is the expected kernel over the parent's *joint* law at the
    locations (`geoml.latent.sites.expected_gram`): for each neighbourhood
    the parent is solved afresh on the neighbourhood and the row from its
    `2 n_near` nearest data, whose sites are the data over the noise, and the
    expected kernel is the closed form of `VGPNetwork`'s joint propagation
    (the Gaussian kernel exactly, `Exponential`, `Matern32`, `Matern52` and
    `RationalQuadratic` as mixtures of Gaussians). The parent is trained
    first, by `train_parent`, and held: `train_sites` and `train_full` then
    fit the child's sites and its own parameters, the field's ranges and the
    Bernoulli's `slope` and `shift`, the parent's law fixed. The child's
    variance at a location takes the second moment of the uncertain input
    as `VGPNetwork` does with its default `deep_moments` (the `"hinge"`
    form, computed by the network's own `BasicGP._deep_moments`); the
    option itself is not read. The sites' fixed point is not the network's
    variational optimum, which the design record measures.
    `predict` writes the child's variable only, with `n_sim` zero, a
    neighbourhood to each row or block and no tiles or search ellipsoid.

    **Several variables.** Variables with a latent each, on the shared root:
    `variables={"A": likelihood, "B": likelihood, ...}` and `latent_network`
    the list of their `SiteGP` leaves, each on the one `SiteInput`, as
    `VGPNetwork`'s several leaves are written. Each variable has the sites,
    the neighbourhoods and the data rows (a row with no value of it has no
    site for it) of a model of that variable alone, held in `models`, one
    `SiteVGP` of one variable each; the model trains them together (the sum
    of their objectives; a parameter two of them share, the root's
    transform, feels both) and `predict` writes the fields of each. A
    Gaussian variable has no sites. Variable `v` (from zero) takes the seed
    `options.seed + v` for its realizations and batches. A model of two
    variables is a second layer where one leaf is the child on
    `Concatenate(root, inner)` and the other is `inner`, and of independent
    variables otherwise; correlated latents are not built.

    **Censored data.** A continuous variable of a Gaussian likelihood whose
    data carry censoring codes (`ContinuousVariable.set_censoring`: a limit
    held as the measurement, the value known to lie below it, -1, or above
    it, +1) keeps those data, where the other likelihoods leave them out
    with a warning. The exact data stay Gaussian data of precision one over
    the noise and natural mean the value on the latent scale over it, at the
    parameters now, and have no site to fit; each censored datum has a site,
    found by `train_sites` from the expected log likelihood `E log Phi((c -
    f) / s)` of its side of the limit `c` (on the latent scale, through the
    warping) at the local marginal, `s` the noise's standard deviation, by
    the likelihood's own Gauss-Hermite quadrature. A neighbourhood of exact
    and censored data is solved as one of sites (`sites()` returns both).
    `train_full` fits the noise, the warping, the transform and the kernel
    by rule S as for the sites above; `predict` writes the fields of the
    Gaussian likelihood from realizations, so `n_sim` must be at least 1.
    A model with censored data cannot be trained by `train` or scored by
    `log_likelihood`, which read every datum as a value; a second layer's
    parent takes none. Only a limit on one side is read: an interval is not
    a code the data container holds.

    Parameters
    ----------
    data
        A `PointData` object from the `data` module. Rows with no value of
        the variable are left out, and so are the censored ones unless the
        likelihood is a `Gaussian` (see "Censored data").
    variables
        The name of the variable to model, or a mapping from it to its
        likelihood, in which case `likelihoods` is left out. One variable,
        or two in a second layer, the parent's and the child's, or several
        of independent latents.
    likelihoods
        The variable's `geoml.likelihood.Gaussian` (with its warping), or
        a `CategoricalGaussianIndicator` (on a categorical variable, with
        a leaf of as many latents), or a `Bernoulli`, `Laplace`, `Huber`,
        `EpsilonInsensitive` or `StudentT` (the last four with the warping
        they were given, which scales the data), alone or in a list of one;
        a `ZScore` warping if the likelihood was made with none.
    latent_network
        The tree's leaf, a `geoml.latent.sites.SiteGP` (`size` the number
        of categories for a categorical variable), of a kernel that is
        a function of the distance alone: `Exponential`, `Matern32`,
        `Matern52`, `Gaussian`, `RationalQuadratic`, `Spherical` or `Cubic`.
        The Gaussian kernel is not served by neighbourhoods. For a second
        layer, the list of the two leaves, the parent's and the child's, one
        per likelihood and in the same order (the child's kernel is then one
        of those with an expected kernel). For independent variables, the
        list of their leaves, in the order of the variables, each directly
        on the one `SiteInput`.
    directional_data
        Not supported yet; must be left out.
    options
        Additional configurations; only `verbose`, `jitter`,
        `prediction_batch_size` and `seed` are read.
    n_near
        The size of a neighbourhood for training.
    n_near_predict
        The size of a neighbourhood for prediction, unless `predict` is
        given another. With `n_near` or `n_near_predict` at least the number
        of data, everything is exact and the cost is that of `GP`.
    search
        A `geoml.data.neighbours.SearchEllipsoid`, as in `NearestGP`: the
        model's, used by `train_full` and by every `predict`, and saved with
        it.

    Attributes
    ----------
    leaves : list
        The tree's output nodes: the one `SiteGP` (the child's, in a second
        layer).
    latent_network
        The single leaf.
    parent_model
        In a second layer, the parent as a one-layer Gaussian `SiteVGP` on
        its own variable, sharing the nodes and the likelihood; `None`
        otherwise.
    training_log : list of float
        With a Gaussian likelihood, the nearest-neighbour log likelihood at
        each training step; with sites, the objective of rule S at the end of
        each cycle of `train_full`.
    site_log : list of float
        With sites, the largest change of a site in each sweep of
        `train_sites`.
    site_clips : int
        With a Student-t likelihood, how many times negative site precisions
        were held at the floor so that a neighbourhood could be factorized.

    Raises
    ------
    NotImplementedError
        At construction, for a likelihood of more than one component or
        other than those above (the other categorical likelihoods, joint
        draws), more than the two
        variables of a second layer, or a second layer of more than one
        latent variable: the later steps of the design record; in a second layer,
        a parent that is not Gaussian, a child that is not a `Bernoulli`, or
        a `search`. From `predict` of a second layer, for `n_sim` above zero
        (realizations through layers) or `tiles=True`.
    ValueError
        For a variable of the other kind than the likelihood's (binary for
        `Bernoulli`, continuous for the rest) or fewer than two data with a
        value, data with a support or uncertain locations, directional data,
        a kernel that is not supported (in a second layer, one with no
        expected kernel), leaves that are not a second layer, a likelihood
        with a `nugget` or a
        `sharpness`, `n_near` or `n_near_predict` below 1, or a `search` that
        does not fit the data's dimension or wants more data than
        `n_near`.

    Notes
    -----
    Costs are `NearestGP`'s: a step of `train_full` is `O(N n_near^3)`, and a
    prediction row `O(n_near_predict^3)` and `O(log N)` to find its
    neighbourhood; with sites, a sweep is `O(N n_near^3)` and a step of
    `train_full` is `train_sites` and an M-step of as many such passes as
    L-BFGS-B evaluates. A second layer adds, to each neighbourhood's
    factorization, the parent's solve on `2 n_near` sites and the expected
    kernel, `O(K n_near^2 d)` exponentials for the `K` components of the
    kernel (8 for the Matern family), a few times a layer's cost (design
    record); its batches of rows are smaller to bound that memory. The
    data are read when the model is built, so the model
    cannot be cross-validated or refitted on other data
    (`cross_validate` and `open(path, data=...)` are for `VGPNetwork`).

    Examples
    --------
    >>> import geoml
    >>> geoml.set_seed(1234)
    >>> walker, grid = geoml.datasets.walker()
    >>> root = geoml.latent.sites.SiteInput(walker)
    >>> gp = geoml.latent.sites.SiteGP(root, kernel=geoml.kernels.Matern32(),
    ...                                fix_range=True)
    >>> model = geoml.site_models.SiteVGP(
    ...     walker, "V", geoml.likelihood.Gaussian(), gp)
    >>> model.train_full(max_iter=100)
    >>> model.predict(grid, n_sim=20)
    """

    # the likelihoods of one component the model takes: the Gaussian has no
    # sites, the others have one per datum
    _LIKELIHOODS = (_lk.Gaussian, _lk.Bernoulli, _lk.Laplace, _lk.Huber,
                    _lk.EpsilonInsensitive, _lk.StudentT)
    # the likelihoods of one latent per category, a sum over the categories
    # of a function of that category's latent: a site per datum and latent
    _INDICATORS = (_lk.CategoricalGaussianIndicator,)
    # latent `l` of a categorical variable takes the seed `seed + 1000 l`
    # for its realizations (its prior draw and its noise draws)
    _LATENT_SEED = 1000
    # a site's precision and natural mean are state, saved with the model
    # (`persistence` writes these, and puts them back through the setters)
    _SAVED_STATE = ("_saved_lam", "_saved_eta", "_saved_global")
    # the damping `b` of a site step (the design record)
    _DAMPING = 0.5
    # a sweep has converged when no site moves more than this
    _SITE_TOLERANCE = 1e-6
    # an indicator's sites (`train_sites`): the damping of the sweeps that
    # start them and of minibatch sweeps, the damping of the accelerated
    # sweeps, the sweeps that start from nothing before the acceleration, and
    # the sweeps the acceleration remembers
    _START_DAMPING = 0.1
    _ACCELERATED_DAMPING = 0.5
    _START_SWEEPS = 10
    # (two: longer memories converge on uniform data and not on clustered)
    _MEMORY = 2

    # a site cycle of `train_full`: sweeps, then one M-step of at most
    # these iterations, as many cycles as it is not told otherwise
    _SWEEPS = 8
    _M_STEP_ITERATIONS = 10
    _CYCLES = 10
    # the rows of a batch for the minibatch sweeps
    _SWEEP_BATCH = 256
    # a second layer's batch holds this many times fewer rows than a
    # layer's: its arrays are the expected kernel's, one per kernel
    # component and input dimension, and the parent's solve
    _DEEP_COST = 8
    # whether the sites were fitted by the global fit (`train_sites(method=
    # "vecchia")`), whose posterior prediction then reads; and the last such
    # fit's report (`site_fit`)
    _global_sites = False
    site_fit = None
    # the global fit's inner tolerance in `train_full`, held below the
    # default of `train_sites` so that the gradient of the bound is taken at
    # sites that have settled
    _PROFILE_TOLERANCE = 1e-7
    # the points of a global fit's ordering taken farthest first (the rest
    # follow in random order, `neighbours.coarse_to_fine`)
    _GLOBAL_HEAD = 32768
    # the one-variable models of a model of several variables; None of one
    models = None
    # a Gaussian variable's censored data, where it has any: their codes
    # (-1 below the limit held as the measurement, +1 above it, 0 at the
    # exact data) and which are exact, `[n_data]` each. These have sites;
    # the exact data are Gaussian data and have none
    _codes = None
    _exact = None

    def __init__(self, data: "_data.PointData",
                 variables: "str | Sequence[str] | dict",
                 likelihoods: "_lk.Gaussian | Sequence[_lk.Gaussian] | None" = None,
                 latent_network: "_sites.SiteGP | None" = None,
                 directional_data: "_data.DirectionalData | None" = None,
                 options: "_models.GPOptions | None" = None,
                 n_near: int = 64, n_near_predict: int = 128,
                 search: "_neighbours.SearchEllipsoid | None" = None):
        self._check_neighbours(n_near, search)
        if int(n_near_predict) != n_near_predict or n_near_predict < 1:
            raise ValueError("n_near_predict must be an integer of at least "
                             "1, got %r" % (n_near_predict,))
        if directional_data is not None:
            raise ValueError("SiteVGP does not take directional data; "
                             "NearestGP does (a Gaussian likelihood)")

        # `variables={"V": lik}` names the likelihood beside its variable,
        # as `VGPNetwork` accepts
        if isinstance(variables, dict):
            if likelihoods is not None:
                raise ValueError(
                    "the likelihoods were given twice: once beside each "
                    "variable and once as `likelihoods`; give one or the "
                    "other")
            names, likelihoods = list(variables.keys()), \
                list(variables.values())
        else:
            names = [variables] if isinstance(variables, str) \
                else list(variables)
            if likelihoods is None:
                raise ValueError(
                    "no likelihoods: pass one per variable, or name each "
                    "beside its variable as `variables={name: likelihood}`")
            likelihoods = [likelihoods] \
                if isinstance(likelihoods, _lk._Likelihood) \
                else list(likelihoods)
        if len(names) != len(likelihoods):
            raise ValueError(
                "%d variable(s) but %d likelihood(s); each variable takes "
                "exactly one" % (len(names), len(likelihoods)))
        given = list(likelihoods)
        if len(names) > 1 and self._independent(latent_network, len(names)):
            self._init_several(data, names, given, latent_network, options,
                               n_near, n_near_predict, search)
            return
        parent_model = None
        if len(names) == 2:
            parent_model, names, likelihoods, latent_network = \
                self._two_layers(data, names, likelihoods, latent_network,
                                 options, n_near, n_near_predict, search)
        if len(names) != 1:
            raise ValueError(
                "%d variables are independent variables, which take a list "
                "of %d SiteGP leaves on one SiteInput, one to each variable "
                "and each reading the SiteInput directly" % (
                    len(names), len(names)))
        variable, likelihood = names[0], likelihoods[0]
        indicator = type(likelihood) in self._INDICATORS
        if not indicator and (type(likelihood) not in self._LIKELIHOODS
                              or likelihood.size != 1):
            raise NotImplementedError(
                "SiteVGP takes a likelihood of one component, one of %s, or "
                "a %s, got %s of size %d: sites for the others (the other "
                "categorical likelihoods, draws that are joint) are step V4 "
                "of docs/subset-conditioning.md, not built" % (
                    ", ".join(c.__name__ for c in self._LIKELIHOODS),
                    ", ".join(c.__name__ for c in self._INDICATORS),
                    type(likelihood).__name__, likelihood.size))
        if likelihood.sharpness != 1 \
                or getattr(likelihood, "nugget_range", None) is not None:
            raise ValueError("SiteVGP reads a likelihood without a "
                             "`sharpness` or a `nugget`")

        if not isinstance(latent_network, _sites.SiteGP):
            raise ValueError(
                "latent_network must be the tree's leaf, a SiteGP; got %s"
                % ("nothing" if latent_network is None
                   else type(latent_network).__name__))
        if not isinstance(latent_network.kernel, self._KERNELS):
            raise ValueError(
                "SiteVGP takes a kernel of %s, a function of the distance "
                "alone; got %s" % (
                    ", ".join(k.__name__ for k in self._KERNELS),
                    type(latent_network.kernel).__name__))
        if latent_network.size != (likelihood.size if indicator else 1):
            raise ValueError(
                "the leaf has %d latent variables and a %s likelihood takes "
                "%d: one latent to each category of an indicator, as "
                "`BasicGP(size=)` in `VGPNetwork`, and one otherwise" % (
                    latent_network.size, type(likelihood).__name__,
                    likelihood.size if indicator else 1))
        if parent_model is not None:
            self._check_child(latent_network, likelihood, search)

        if variable not in data.variables:
            raise ValueError("%r is not a variable of the data" % variable)
        kind = _data.CategoricalVariable if indicator else (
            _data.BinaryVariable if type(likelihood) is _lk.Bernoulli
            else _data.ContinuousVariable)
        if not isinstance(data.variables[variable], kind):
            raise ValueError("SiteVGP with a %s likelihood models a %s, %r "
                             "is a %s" % (
                                 type(likelihood).__name__,
                                 {_data.CategoricalVariable:
                                  "categorical variable",
                                  _data.BinaryVariable: "binary variable",
                                  _data.ContinuousVariable:
                                  "continuous variable"}[kind], variable,
                                 type(data.variables[variable]).__name__))
        if indicator and likelihood.size != len(
                data.variables[variable].labels):
            raise ValueError(
                "the likelihood has %d categories and %r has %d" % (
                    likelihood.size, variable,
                    len(data.variables[variable].labels)))
        if isinstance(data, _data.GaussianData):
            raise ValueError("SiteVGP reads the coordinates alone, and the "
                             "data's locations are uncertain")
        if data.get_batched_support([0] if data.n_data else []) is not None:
            raise ValueError("SiteVGP models points, and the data carry a "
                             "support")
        y, has_value = data.variables[variable].get_measurements()
        held = has_value[:, 0] == 1.0
        codes = _models._censoring_codes(data.variables[variable])[:, 0]
        # a Gaussian likelihood scores a censored datum by a site of its own
        # (the uncensored data stay exact); the others leave it out
        scored = type(likelihood) is _lk.Gaussian \
            and likelihood._scores_censoring()
        keep = held if scored else held & (codes == 0)
        if held.sum() > keep.sum():
            _warnings.warn("SiteVGP leaves out the %d censored data of %r"
                           % (held.sum() - keep.sum(), variable))
        if (held & (codes == 0)).sum() < 2:
            raise ValueError("SiteVGP needs at least 2 data with a value of "
                             "%r, got %d" % (variable,
                                             (held & (codes == 0)).sum()))
        # the censored data's codes, `[n_data]`, in the order of the data kept
        censored = codes[keep] if (codes[keep] != 0).any() else None

        super().__init__(options=options)

        self.data = data
        self.variable = variable
        self.variables = [variable]
        self.likelihoods = [likelihood]
        self.leaves = [latent_network]
        self.parent_model = parent_model
        self.n_near = int(n_near)
        self.n_near_predict = int(n_near_predict)
        self._register(latent_network)
        # the likelihoods are registered after the tree, as in `VGPNetwork`:
        # a save stores the parameters by position, and a second layer's two
        # in the order they were given
        for registered in (given if parent_model is not None
                           else [likelihood]):
            self._register(registered)
        # a Bernoulli likelihood has no warping
        if likelihood.warped:
            self.warping = likelihood.warping

        likelihood._bind(data.variables[variable])
        stored = data.metadata.get("declustering")
        likelihood.initialize(
            y[keep], weights=None if stored is None
            else _np.asarray(stored.values, dtype=float).ravel()[keep],
            **({} if censored is None else {"censoring": censored[:, None]}))

        self.training_log = []
        self.optimizer = _tf.keras.optimizers.Adam(
            _tf.keras.optimizers.schedules.ExponentialDecay(1e-2, 1, 0.999),
            amsgrad=True
        )

        self._kernel = latent_network.kernel
        # the latent variables, one per category of an indicator
        self._n_lat = int(likelihood.size) if indicator else 1
        self._n_data = int(keep.sum())
        self._x = _tf.constant(data.coordinates[keep, :], _tf.float64)
        self._y = _tf.constant(y[keep], _tf.float64)
        if censored is not None:
            self._codes = _tf.constant(censored, _tf.float64)
            self._exact = _tf.constant(censored == 0)
        self._build_neighbourhoods(search)
        self._build_sites()

    @classmethod
    def _two_layers(cls, data, names, likelihoods, leaves, options, n_near,
                    n_near_predict, search):
        """Splits two variables and two leaves into the parent's one-layer
        model and the child's variable, likelihood and leaf, as
        `(parent_model, [name], [likelihood], leaf)`."""
        if not isinstance(leaves, (list, tuple)) or len(leaves) != 2 \
                or not all(isinstance(leaf, _sites.SiteGP) for leaf in leaves):
            raise ValueError(
                "two variables are a second layer: latent_network is the "
                "list of their two leaves, one per likelihood and in the "
                "same order")
        deep = [leaf.deep for leaf in leaves]
        if deep.count(True) != 1 or leaves[deep.index(True)].inner \
                is not leaves[deep.index(False)]:
            raise ValueError(
                "the two leaves are not a second layer: one must be a "
                "SiteGP on Concatenate(root, inner) and the other that "
                "inner node")
        child = deep.index(True)
        parent = 1 - child
        if type(likelihoods[parent]) is not _lk.Gaussian:
            raise NotImplementedError(
                "the parent of a second layer takes a Gaussian likelihood "
                "(its sites are then its data over the noise); got %s"
                % type(likelihoods[parent]).__name__)
        if search is not None:
            raise NotImplementedError(
                "a second layer does not take a search ellipsoid: the "
                "parent's sites are the nearest of the child's frame")
        held = data.variables[names[parent]].get_measurements()[1][:, 0] == 1
        if (held & (_models._censoring_codes(
                data.variables[names[parent]])[:, 0] != 0)).any():
            raise NotImplementedError(
                "the parent of a second layer takes no censored data: its "
                "sites are its data over the noise, and a censored datum's "
                "is fitted")
        parent_model = SiteVGP(
            data, {names[parent]: likelihoods[parent]},
            latent_network=leaves[parent], options=options,
            n_near=n_near, n_near_predict=n_near_predict)
        return (parent_model, [names[child]], [likelihoods[child]],
                leaves[child])

    def _check_child(self, leaf, likelihood, search):
        """Refuses what a second layer's child does not take."""
        if type(likelihood) is not _lk.Bernoulli:
            raise NotImplementedError(
                "the child of a second layer takes a Bernoulli likelihood: "
                "a Gaussian one is a deep Gaussian model with no sites, and "
                "the likelihoods that predict from realizations need them "
                "through the layers, which are not built (step V3 of "
                "docs/subset-conditioning.md); got %s"
                % type(likelihood).__name__)
        if not _network._expected_kernel_supported(leaf.kernel):
            raise ValueError(
                "a second layer's child takes a kernel with an expected "
                "kernel: Gaussian, Exponential, Matern32, Matern52 or "
                "RationalQuadratic; got %s" % type(leaf.kernel).__name__)

    # ------------------------------------------------------------------ #
    # several variables, each with a latent of its own
    # ------------------------------------------------------------------ #
    @staticmethod
    def _independent(leaves, n):
        """Whether `leaves` are the several variables of independent
        latents: one `SiteGP` each, none of them reading another (a second
        layer's child reads its parent, and is built by `_two_layers`)."""
        return isinstance(leaves, (list, tuple)) and len(leaves) == n \
            and all(isinstance(leaf, _sites.SiteGP) and not leaf.deep
                    for leaf in leaves)

    def _init_several(self, data, names, likelihoods, leaves, options,
                      n_near, n_near_predict, search):
        """Builds the model of several variables as one `SiteVGP` of one
        variable each, in the order given. Each reads its own rows (a row
        with no value of a variable has no site for it), has its own
        neighbourhoods and, with a likelihood that is not Gaussian, its own
        sites. The tree and likelihoods are registered here as `VGPNetwork`
        does, the tree first, so that the shared root and its transform are
        one set of parameters."""
        if len(set(names)) != len(names):
            raise ValueError("a variable is named twice: %s" % ", ".join(
                name for name in set(names) if names.count(name) > 1))
        if len({id(leaf) for leaf in leaves}) != len(leaves):
            raise ValueError("each variable takes a SiteGP of its own, and "
                             "a leaf is given twice")
        if len({id(leaf.root) for leaf in leaves}) != 1:
            raise ValueError("the leaves of several variables read one "
                             "SiteInput, and they read %d" % len(
                                 {id(leaf.root) for leaf in leaves}))
        super().__init__(options=options)
        self.data = data
        self.variables = list(names)
        self.likelihoods = list(likelihoods)
        self.leaves = list(leaves)
        self.parent_model = None
        self.n_near = int(n_near)
        self.n_near_predict = int(n_near_predict)
        for leaf in self.leaves:
            self._register(leaf)
        for likelihood in self.likelihoods:
            self._register(likelihood)
        self.training_log = []
        self.optimizer = _tf.keras.optimizers.Adam(
            _tf.keras.optimizers.schedules.ExponentialDecay(1e-2, 1, 0.999),
            amsgrad=True
        )
        # variable `v` draws its realizations and its batches from the seed
        # `options.seed + v`: the first variable's are a one-variable
        # model's, and the others' are streams of their own
        self.models = []
        for v, (name, likelihood, leaf) in enumerate(
                zip(names, likelihoods, leaves)):
            member = _copy.copy(self.options)
            member.seed = self.options.seed + v
            self.models.append(SiteVGP(
                data, {name: likelihood}, latent_network=leaf,
                options=member, n_near=n_near,
                n_near_predict=n_near_predict, search=search))
        self.search = search

    def _sited(self):
        """The one-variable models that have sites."""
        return [m for m in self.models if m._has_sites]

    def train(self, *args, **kwargs):
        if self.models:
            raise NotImplementedError(
                "a model of several variables is trained by `train_full` "
                "(or `train_sites` for the sites); each variable's own "
                "model is in `models`")
        self._refuse_censored("train")
        return super().train(*args, **kwargs)

    def log_likelihood(self, *args, **kwargs):
        if self.models:
            raise NotImplementedError(
                "a model of several variables has no single log "
                "likelihood to evaluate: ask each of `models`")
        self._refuse_censored("log_likelihood")
        return super().log_likelihood(*args, **kwargs)

    def _refuse_censored(self, name):
        """The nearest-neighbour likelihood reads every datum as a value,
        which a censored one is not: `train_full` fits a model that has
        censored data."""
        if self._codes is not None:
            raise NotImplementedError(
                "%s reads every datum as a value, and a censored datum is a "
                "limit: a model with censored data is trained by "
                "`train_full`" % name)

    def _joint_objective(self, free):
        """The training objective of a model of several variables over the
        parameters `free`, and its gradient, as a function of their values
        in one vector (`_m_step`'s): the sum over the variables of rule S's
        terms for those with sites, and of the nearest-neighbour log
        likelihood for the Gaussian ones. A parameter a variable does not
        read has no gradient from it. Returns `(variables, function)`, the
        function giving the negative objective and its gradient."""
        variables = [p.variable for p in free]
        sizes = [int(_np.prod(v.shape)) for v in variables]
        parts = []
        for member in self.models:
            member._refresh_neighbourhoods()
            if member._has_sites:
                member._refresh_site_neighbours()
                if member._fitted_at is not None:
                    member._fitted_at.assign(_tf.stack([
                        member.likelihoods[0].parameters["slope"].get_value(),
                        member.likelihoods[0].parameters["shift"].get_value()
                    ]))
                parts.append((member._site_rows(), member._n_data,
                              member._objective_function(variables)))
            else:
                parts.append((max(1, member._BLOCK // int(
                    member._earlier.shape[1]) ** 2), member._n_data,
                    member._log_likelihood_terms(variables)))

        def assign(x):
            for variable, piece in zip(variables, _np.split(
                    x, _np.cumsum(sizes)[:-1])):
                variable.assign(piece.reshape(variable.shape))

        def negative(x):
            assign(x)
            total, grad = 0.0, [_np.zeros(n) for n in sizes]
            for step, n_data, terms in parts:
                for first in range(0, n_data, step):
                    value, grads = terms(_tf.range(
                        first, min(first + step, n_data), dtype=_tf.int64))
                    total += float(value)
                    grad = [a + g.numpy().ravel()
                            for a, g in zip(grad, grads)]
            return -total, -_np.concatenate(grad)
        return variables, negative

    def _several_m_step(self, max_iter):
        """`_m_step` of a model of several variables: L-BFGS-B over the free
        parameters of every variable together, the sites held. Returns the
        objective at the end."""
        free, seen = [], set()
        for member in self.models:
            for parameter in (member._site_parameters() if member._has_sites
                              else member._all_parameters):
                if id(parameter) not in seen and not parameter.fixed:
                    seen.add(id(parameter))
                    free.append(parameter)
        if not free:
            return None
        variables, negative = self._joint_objective(free)
        start = _np.concatenate([v.numpy().ravel() for v in variables])
        low = _np.concatenate([p.min_transformed.numpy().ravel()
                               for p in free])
        high = _np.concatenate([p.max_transformed.numpy().ravel()
                                for p in free])
        result = _optimize.minimize(
            negative, start, jac=True, method="L-BFGS-B",
            bounds=list(zip(low, high)), options={"maxiter": int(max_iter)})
        negative(result.x)
        for parameter in free:
            parameter.refresh()
        return -float(result.fun)

    def _several_adam(self, max_iter, batch_size):
        """`NearestGP.train` of a model of several Gaussian variables: Adam
        on the sum of their nearest-neighbour log likelihoods, over the
        parameters of all of them. Each variable draws its batches from its
        own seed."""
        for member in self.models:
            if batch_size is not None and int(batch_size) < 1:
                raise ValueError("batch_size must be at least 1, got %r"
                                 % (batch_size,))
            member._refresh_neighbourhoods()
        free = []
        for parameter in self._all_parameters:
            if not parameter.fixed:
                free.append(parameter.variable)
        sizes = [member._n_data if batch_size is None
                 else min(int(batch_size), member._n_data)
                 for member in self.models]
        for i in range(max_iter):
            rows = []
            for member, size in zip(self.models, sizes):
                if size == member._n_data:
                    rows.append(_tf.range(size, dtype=_tf.int64))
                else:
                    rng = _np.random.Generator(_np.random.Philox(
                        [member.options.seed, len(self.training_log)]))
                    rows.append(_tf.constant(rng.choice(
                        member._n_data, size, replace=False), _tf.int64))
            seen = []

            def loss():
                seen.append(_tf.add_n([
                    member._log_likelihood(r, self.options.jitter)
                    for member, r in zip(self.models, rows)]))
                return - seen[-1]
            _tftools.training_step(self.optimizer, loss, free)
            for parameter in self._all_parameters:
                parameter.refresh()
            self.training_log.append(float(seen[-1].numpy()))
            if self.options.verbose:
                print("\rIteration %s | Log-likelihood: %s" % (
                    str(i + 1), str(self.training_log[-1])), end="")
        if self.options.verbose:
            print("\n")

    def _several_train_full(self, max_iter, batch_size, sweeps,
                            m_step_iterations):
        """`train_full` of a model of several variables. With every
        likelihood Gaussian, Adam on the sum of the variables'
        nearest-neighbour log likelihoods. Otherwise cycles of site sweeps
        for the variables that have sites and one M-step over all the
        variables together: the objective is the sum of theirs, rule S's for
        a variable with sites and the nearest-neighbour log likelihood for a
        Gaussian one, and a parameter two variables share (the root's
        transform) feels both."""
        sited = self._sited()
        if not sited:
            if sweeps is not None or m_step_iterations is not None:
                raise ValueError("sweeps and m_step_iterations are for a "
                                 "likelihood with sites; a Gaussian one has "
                                 "none")
            self._several_adam(1000 if max_iter is None else max_iter,
                               batch_size)
            return
        if batch_size is not None:
            raise ValueError("the M-step of a likelihood with sites is full "
                             "batch: batch_size must be left out")
        for member in sited:
            if type(member.likelihoods[0]) is _lk.StudentT:
                raise NotImplementedError(
                    "the parameters of a Student-t likelihood are not "
                    "trained (negative site precisions leave rule S without "
                    "its pseudo-observations): fix them and use "
                    "`train_sites`")
        for _ in range(self._CYCLES if max_iter is None else int(max_iter)):
            self.train_sites(self._SWEEPS if sweeps is None else sweeps)
            value = self._several_m_step(
                self._M_STEP_ITERATIONS if m_step_iterations is None
                else m_step_iterations)
            if value is not None:
                self.training_log.append(value)
            if self.options.verbose:
                print("\rCycle | Objective: %s" % str(value), end="")
        if self.options.verbose:
            print("\n")
        for member in sited:
            if not member.train_sites(150):
                _warnings.warn(
                    "the sites of %r have not converged (largest change "
                    "%.2e in the last sweep): the likelihood may be too "
                    "sharp for the damped iteration; see `site_log` of its "
                    "model in `models`" % (member.variable,
                                           member.site_log[-1]))

    # ------------------------------------------------------------------ #
    # sites
    # ------------------------------------------------------------------ #
    @property
    def _has_sites(self):
        if self.models is not None:
            return any(m._has_sites for m in self.models)
        return type(self.likelihoods[0]) is not _lk.Gaussian \
            or self._codes is not None

    @property
    def _deep(self):
        """Whether the model has a second layer."""
        return self.parent_model is not None

    @property
    def _multi(self):
        """Whether the variable has a latent for each category (an indicator
        likelihood): its sites are `[n_data, n_lat]`."""
        return self.models is None and self._n_lat > 1

    def _refuse_indicator_training(self):
        """`train_full` of a model with a categorical variable is refused:
        rule S, which fits the kernel of the others, does not recover it
        here (`docs/subset-conditioning.md`, "Categorical variables")."""
        if any(m._multi for m in (self.models or [self])):
            raise NotImplementedError(
                "train_full does not fit the kernel of a categorical "
                "variable (CategoricalGaussianIndicator): rule S does not "
                "recover it (`docs/subset-conditioning.md`, \"Categorical "
                "variables\"). Set the ranges and the transform (they "
                "may be held with `fix_range`) and fit the sites with "
                "`train_sites`")

    @property
    def _signed(self):
        """Whether a site's precision may be negative: a likelihood that is
        not log-concave (the Student-t). An indicator's is held at the
        floor (`site_step`'s `projected`)."""
        return not isinstance(self.likelihoods[0], _sites.LOG_CONCAVE) \
            and self._has_sites and not self._multi

    def _build_sites(self):
        """The state a likelihood that is not Gaussian adds: the sites, at
        zero (no information), the table of each datum's neighbouring sites,
        and the record of sweeps."""
        self.site_log = []
        self.site_clips = 0
        self._near_built = None
        if not self._has_sites:
            self._lam = self._eta = self._near_sites = None
            self._fitted_at = None
            return
        shape = [self._n_data, self._n_lat] if self._multi \
            else [self._n_data]
        # the data whose sites `train_sites` moves: all, or the censored
        self._swept = _np.arange(self._n_data) if self._codes is None \
            else _np.flatnonzero(self._codes.numpy() != 0)
        self._lam = _tf.Variable(_tf.zeros(shape, _tf.float64),
                                 trainable=False)
        self._eta = _tf.Variable(_tf.zeros(shape, _tf.float64),
                                 trainable=False)
        # the Bernoulli's slope and shift the sites were last fitted at, read
        # by the M-step (`_frozen_sites`)
        self._fitted_at = _tf.Variable(
            [1.0, 0.0], trainable=False, dtype=_tf.float64) \
            if type(self.likelihoods[0]) is _lk.Bernoulli else None
        self._near_sites = _tf.Variable(
            _tf.zeros([self._n_data, min(self.n_near, self._n_data)],
                      _tf.int64), trainable=False)
        # a second layer: each datum's nearest sites of the parent
        self._parent_built = None
        self._near_parent = None if not self._deep else _tf.Variable(
            _tf.zeros([self._n_data, min(2 * self.n_near,
                                         self.parent_model._n_data)],
                      _tf.int64), trainable=False)

    # the saved state: None for a model with no sites, which `persistence`
    # leaves out
    # (several variables: the sites of the variables that have them, one
    # after the other in the order of the variables)
    @property
    def _saved_lam(self):
        if self.models is not None:
            return self._saved_sites("_saved_lam")
        return None if self._lam is None else self._lam.numpy()

    @_saved_lam.setter
    def _saved_lam(self, value):
        self._set_saved_sites("_saved_lam", value)

    @property
    def _saved_eta(self):
        if self.models is not None:
            return self._saved_sites("_saved_eta")
        return None if self._eta is None else self._eta.numpy()

    @_saved_eta.setter
    def _saved_eta(self, value):
        self._set_saved_sites("_saved_eta", value)

    def _saved_sites(self, name):
        pieces = [getattr(m, name).ravel() for m in self._sited()]
        return _np.concatenate(pieces) if pieces else None

    def _set_saved_sites(self, name, value):
        value = _np.asarray(value, dtype=float)
        if self.models is None:
            (self._lam if name == "_saved_lam" else self._eta).assign(value)
            return
        first = 0
        for member in self._sited():
            size = member._n_data * member._n_lat
            setattr(member, name, value[first:first + size].reshape(
                member._lam.shape))
            first += size

    @property
    def _saved_global(self):
        if self.models is not None:
            flags = [m._global_sites for m in self._sited()]
            return _np.array(flags, dtype=float) if any(flags) else None
        return _np.ones(1) if self._global_sites else None

    @_saved_global.setter
    def _saved_global(self, value):
        value = _np.asarray(value, dtype=float).ravel()
        if self.models is None:
            self._global_sites = bool(value[0])
            return
        for member, flag in zip(self._sited(), value):
            member._global_sites = bool(flag)

    def _exact_sites(self, lam, eta):
        """`lam` and `eta` `[n_data]` with the exact data's sites put in:
        precision one over the noise and natural mean the value on the
        latent scale over it, at the parameters now (a Gaussian datum's own
        likelihood). Unchanged where no datum is censored."""
        if self._codes is None:
            return lam, eta
        self.warping.refresh()
        noise = self._noise()
        value = self.warping.forward(self._y)[0][:, 0]
        return (_tf.where(self._exact, 1.0 / noise, lam),
                _tf.where(self._exact, value / noise, eta))

    def sites(self):
        """
        The sites of a likelihood that is not Gaussian, and of a Gaussian
        one's censored data.

        A site stands for a datum's likelihood in the posterior of the
        latent variable; `train_sites` fits them, `refit_sites` starts them
        again, and they are saved with the model.

        Returns
        -------
        precision, natural_mean
            Two `[n_data]` arrays (`[n_data, n_latents]` for a categorical
            variable, a column for each category), the precision `lambda`
            and the natural mean `eta` of each datum's site, in the order of
            the data that have a value; the pseudo-observation of a datum is
            `eta / lambda`, of noise `1 / lambda`. A Gaussian variable's
            exact data are Gaussian data: their precision is one over the
            noise and their natural mean the value on the latent scale over
            it, at the parameters now, and only the censored data's are
            fitted. With several variables, a dictionary from each variable
            that has sites to its pair.

        Raises
        ------
        ValueError
            For a Gaussian likelihood, which has none.
        """
        if not self._has_sites:
            raise ValueError("a Gaussian likelihood has no sites")
        if self.models is not None:
            return {m.variable: m.sites() for m in self._sited()}
        lam, eta = self._exact_sites(self._lam, self._eta)
        return lam.numpy(), eta.numpy()

    def _refresh_site_neighbours(self):
        """Find each datum's `n_near` nearest data, itself first, in the
        transform's current coordinates, unless the table already stands for
        them (a change of scale moves no neighbour). A second layer's
        parent sites are found too."""
        if self._deep:
            self._refresh_parent_neighbours()
        x_now = self._transform(self._x).numpy()
        if self._near_built is not None:
            with _np.errstate(all="ignore"):
                scale = _np.sum(x_now * self._near_built) \
                    / _np.sum(self._near_built ** 2)
                if _np.abs(x_now - scale * self._near_built).max() \
                        <= 1e-9 * _np.abs(x_now).max():
                    return
        n = int(self._near_sites.shape[1])
        own = _np.arange(self._n_data)[:, None]
        if self.search is None:
            found = _neighbours.nearest(x_now, x_now, n,
                                        _spatial.cKDTree(x_now))
        else:
            found = _neighbours.nearest(
                self._x.numpy(), self._x.numpy(), n, self._search_tree,
                self.search)
        # the datum's own site first: where it is among the others it moves
        # to the front, and where the search or a duplicate left it out it
        # takes the last place's
        is_own = found == own
        found = _np.where(is_own.any(axis=1)[:, None],
                          found[_np.arange(len(found))[:, None],
                                _np.argsort(~is_own, axis=1, kind="stable")],
                          _np.concatenate([own, found[:, :-1]], axis=1))
        self._near_sites.assign(found)
        self._near_built = x_now

    def _refresh_parent_neighbours(self):
        """Find each datum's nearest parent sites, in the parent's
        coordinates, unless the table already stands for them."""
        parent = self.parent_model
        x_now = parent._transform(parent._x).numpy()
        if self._parent_built is not None:
            with _np.errstate(all="ignore"):
                scale = _np.sum(x_now * self._parent_built) \
                    / _np.sum(self._parent_built ** 2)
                if _np.abs(x_now - scale * self._parent_built).max() \
                        <= 1e-9 * _np.abs(x_now).max():
                    return
        self._near_parent.assign(_neighbours.nearest(
            x_now, parent._transform(self._x).numpy(),
            int(self._near_parent.shape[1]), _spatial.cKDTree(x_now)))
        self._parent_built = x_now

    def _site_rows(self):
        """How many rows a batch of site solves holds, to bound the
        `[rows, n, n]` arrays (a second layer's, several times larger)."""
        width = int(self._near_sites.shape[1])
        if self._deep:
            return max(1, self._BLOCK // (self._DEEP_COST * width ** 2))
        return max(1, self._BLOCK // width ** 2)

    def _parent_arrays(self):
        """The parent's data as the sites of its Gaussian likelihood:
        `[n, d]` coordinates in the parent's ranges, and the precision
        `1 / noise` and natural mean `value / noise` of each (the value on
        the latent scale), `[n]` each."""
        parent = self.parent_model
        parent.warping.refresh()
        noise = parent._noise()
        value = parent.warping.forward(parent._y)[0][:, 0]
        return (parent._transform(parent._x),
                _tf.fill([parent._n_data], 1.0 / noise), value / noise)

    def _parent_ratio(self):
        """The child's ranges of the coordinates over the parent's: what
        takes a location in the child's ranges to the parent's (both read
        the root's transform). `[1, d]` or `[1, 1]`."""
        return _tf.stop_gradient(
            self.leaves[0].parameters["ranges"].get_value()[0][
                :, :self.leaves[0].root.size]
            / self.parent_model.leaves[0].parameters["ranges"].get_value()[0])

    def _deep_law(self, x_points, g_index):
        """The parent's joint law at the locations `x_points` `[b, q, d]`
        (in the child's ranges), from a fresh solve of the parent on its
        sites `g_index` `[b, g]` (indices into the parent's data; `n` marks
        an empty place): the mean `[b, q]` and covariance `[b, q, q]` in the
        child's ranges of the parent's output. Held fixed: no gradient goes
        through the law."""
        parent = self.parent_model
        x_sites, lam, eta = self._parent_arrays()
        present = g_index < parent._n_data
        safe = _tf.where(present, g_index, 0)
        mean, cov = _sites.parent_law(
            parent._kernel, x_points * self._parent_ratio(),
            _tf.gather(x_sites, safe), _tf.gather(lam, safe),
            _tf.gather(eta, safe), present, 1.0, self.options.jitter)
        scale = self.leaves[0].parent_range()
        return (_tf.stop_gradient(mean) / scale,
                _tf.stop_gradient(cov) / scale ** 2)

    def _deep_gram(self, x_points, g_index):
        """The child's expected kernel `[b, q, q]` at the locations
        `x_points` `[b, q, d]` (in the child's ranges) over the parent's
        joint law there (`_deep_law`)."""
        mean, cov = self._deep_law(x_points, g_index)
        return _sites.expected_gram(self._kernel, x_points, mean, cov)

    def _deep_moments(self, x_rows, x_near, present, lam_near, eta_near,
                      g_index):
        """`site_moments` of a second layer's child: the mean and variance
        `[b, m]` at the rows `x_rows` `[b, m, d]` from their neighbours (in
        the child's ranges), under the expected kernel over the parent's law
        on the rows and the neighbours together, and the second moment of
        the kernel's uncertain input (`second_moment_rows`)."""
        x_points = _tf.concat([x_rows, x_near], axis=1)
        mean, cov = self._deep_law(x_points, g_index)
        return _sites.second_moment_rows(
            self._kernel, x_points, mean, cov, int(x_rows.shape[1]),
            present, lam_near, eta_near, self.options.jitter)

    def _marginals(self, rows, lam=None, eta=None):
        """The local marginals `(m, v)` `[b]` of the data `rows`, each from
        its neighbours' sites (itself included); the model's sites, or
        `lam` and `eta` `[n_data]` if given. An indicator's, `[b, n_lat]`:
        each latent from its own sites, `lam` and `eta` `[n_data, n_lat]`;
        the neighbours and the kernel are the latents' one."""
        if lam is None and eta is None:
            lam, eta = self._exact_sites(self._lam, self._eta)
        lam = self._lam if lam is None else lam
        eta = self._eta if eta is None else eta
        near = _tf.gather(self._near_sites, rows)
        present = near < self._n_data
        safe = _tf.where(present, near, 0)
        width = int(self._near_sites.shape[1])
        x_near = _tf.reshape(
            self._transform(_tf.reshape(
                _tf.gather(self._x, safe), [-1, self._x.shape[1]])),
            [_tf.size(rows), width, -1])
        x_rows = self._transform(_tf.gather(self._x, rows))[:, None, :]
        if self._multi:
            lam_near, eta_near = _tf.gather(lam, safe), _tf.gather(eta, safe)
            moments = [_sites.site_moments(
                self._kernel, x_near, lam_near[:, :, l], eta_near[:, :, l],
                present, x_rows, 1.0, self.options.jitter)
                for l in range(self._n_lat)]
            return (_tf.stack([m[0][:, 0] for m in moments], axis=1),
                    _tf.maximum(_tf.stack([m[1][:, 0] for m in moments],
                                          axis=1), 1e-12))
        if self._deep:
            mean, var = self._deep_moments(
                x_rows, x_near, present, _tf.gather(lam, safe),
                _tf.gather(eta, safe), _tf.gather(self._near_parent, rows))
            return mean[:, 0], _tf.maximum(var[:, 0], 1e-12)
        mean, var, _ = _sites.site_moments(
            self._kernel, x_near, _tf.gather(lam, safe),
            _tf.gather(eta, safe), present, x_rows, 1.0,
            self.options.jitter, self._signed)
        return mean[:, 0], _tf.maximum(var[:, 0], 1e-12)

    def _codes_at(self, rows):
        """The censoring codes of the data `rows`, or None where no datum is
        censored."""
        return None if self._codes is None else _tf.gather(self._codes, rows)

    @_tf.function
    def _site_proposal(self, rows, damping=_DAMPING):
        """The sites of the data `rows` after one damped step (`damping`),
        from the current sites of all."""
        mean, var = self._marginals(rows)
        if self._multi:
            g, dv = _sites.indicator_targets(
                self.likelihoods[0], _tf.gather(self._y, rows), mean, var)
        else:
            g, dv = _sites.site_targets(
                self.likelihoods[0], _tf.gather(self._y, rows), mean, var,
                self._codes_at(rows))
        return _sites.site_step(
            _tf.gather(self._lam, rows), _tf.gather(self._eta, rows), mean,
            g, dv, damping, self._signed, self._multi)

    def _proposals(self, rows, damping=_DAMPING):
        """`_site_proposal` of `rows` in batches that fit the memory, as
        NumPy arrays. Where a neighbourhood's factorization fails (a
        Student-t's negative precisions), the negative precisions of its
        sites are held at the floor, as many times as it takes, and counted
        in `site_clips`."""
        out_lam, out_eta = [], []
        step = self._site_rows()
        for first in range(0, len(rows), step):
            batch = _tf.constant(rows[first:first + step], _tf.int64)
            while True:
                lam, eta = self._site_proposal(batch, damping)
                # a factorization that fails leaves NaN
                if not self._signed or _tf.reduce_all(_tf.math.is_finite(
                        lam)) and _tf.reduce_all(_tf.math.is_finite(eta)):
                    break
                self._clip_failures(batch.numpy())
            out_lam.append(lam.numpy())
            out_eta.append(eta.numpy())
        return _np.concatenate(out_lam), _np.concatenate(out_eta)

    def _clip_failures(self, rows):
        """Hold at `SITE_FLOOR` the negative precisions of the sites of every
        neighbourhood among `rows` that cannot be factorized (the factor of
        one that cannot is NaN)."""
        lam = self._lam.numpy()
        near = self._near_sites.numpy()
        mean, _ = self._marginals(_tf.constant(rows, _tf.int64))
        failed = rows[~_np.isfinite(mean.numpy())]
        members = _np.unique(near[failed][near[failed] < self._n_data])
        negative = members[lam[members] < _sites.SITE_FLOOR]
        lam[negative] = _sites.SITE_FLOOR
        clipped = len(negative)
        if not clipped:
            raise ValueError("a neighbourhood of the sites cannot be "
                             "factorized with every precision positive")
        self.site_clips += clipped
        self._lam.assign(lam)

    def train_sites(self, max_sweeps: int = 200,
                    batch_size: "int | None" = None,
                    tolerance: float = 1e-6, method: str = "local"):
        """
        Fit the sites at the current kernel and likelihood parameters.

        With `method="local"`:
        damped Jacobi sweeps of the conditional-variational-inference
        update (`geoml.latent.sites.site_step`, damping one half; for a
        categorical variable, damping 0.1 for ten sweeps and then 0.5 with
        Anderson acceleration of memory 2, which is tuned on the layouts of
        `docs/subset-conditioning.md` and can fail to converge on others, and
        damping 0.1 with `batch_size`): in each
        sweep every datum's local marginal is taken from its `n_near`
        nearest sites, itself included, the expected log-likelihood's
        derivatives at it give the site's target, and all the sites move
        towards theirs together. It stops when no site, precision or
        natural mean, moves more than `tolerance`. No bound is evaluated
        and no step is accepted or rejected by one. A call continues from
        the sites as they are and appends the largest change of each sweep
        to `site_log`.

        Parameters
        ----------
        max_sweeps
            The most sweeps (epochs, with `batch_size`) to make.
        batch_size
            Update the sites a batch of data at a time, the batch's marginals
            taken from the sites as the batches before it left them, over
            random permutations of the data (a function of the seed and the
            number of the sweep); a sweep is then one pass over all the
            data. `None` is a full sweep, all the sites from one set of
            marginals. The fixed point is the same.
        tolerance
            The largest change of a site, in precision or natural mean,
            that counts as no change. With `method="vecchia"`, the largest
            difference between a site and its target over one plus the
            largest site (below which the bound is stationary).
        method
            `"local"`, the sweeps above, or `"vecchia"`, the global fit.

        Notes
        -----
        **The global fit (`method="vecchia"`).** The data are ordered coarse
        to fine and each is given its `n_near` nearest earlier data as
        parents, as in `train_full` of a Gaussian likelihood; the latent
        values at the data are then Gaussian with a sparse precision `Q`
        (the nearest-neighbour or Vecchia prior, `docs/subset-conditioning.
        md`, "The global site fit"). The sites are fitted to maximise *one*
        function, the bound `sum_i E_q log p(y_i | f_i) - KL(q || prior)` of
        the model with that prior, `q` having the precision `Q + diag(lam)`.
        A step of the conjugate-computation update moves every site towards
        the target at the marginals of that one `q`; it is taken only where
        the bound does not fall and the precision stays positive definite
        (halving the damping, with an Anderson extrapolation tried first),
        so the bound never decreases. A precision may be negative. The
        marginal variances come from the diagonal of the inverse of a sparse
        factorization, taken by supernodes (`geoml.latent.vecchia`). The
        sites are those of this model, not of the local sweeps' patchwork, so
        a model fitted either way predicts from what it was fitted with: see
        `predict`. `max_sweeps` is the most iterations, `batch_size` is not
        available, and a categorical variable's latents are fitted one at a
        time, each on the bound of its own. The last fit's report is in
        `site_fit`; its status "stalled" (the function returns False) means
        no step raised the bound beyond its arithmetic noise before the
        tolerance was met, and the fit is then close to the optimum. The
        sites are not refitted when a kernel or transform parameter changes:
        fit again after any change, or `predict` mixes old sites with the new
        prior. In a second layer the global fit maximizes
        ``F = sum_i E ell_i(m_i, v_i + Delta_i) - KL`` over the sites, `m`
        and `v` the marginals of the global posterior under the prior built
        from the expected kernel over the parent's law, and `Delta_i` the
        second-moment variance of datum `i` beyond its Gaussian one, read
        from its own `n_near` nearest sites: with every datum a neighbour it
        is the dense bound `VGPNetwork` maximizes; with fewer it is that
        bound's Vecchia form. It is not a bound on the model's evidence once
        `Delta` is not zero (the moment-matched likelihood is not an
        expectation under `q`), and the optimizer is L-BFGS-B on the
        sites with the exact gradient, started from the fit that ignores
        `Delta`; the parent is held (`train_parent`).

        Raises
        ------
        ValueError
            For a Gaussian likelihood with no censored data, which has no
            sites; for a `batch_size` below 1, or one with the global fit;
            for a `method` that is neither.

        Returns
        -------
        bool
            Whether the last sweep moved no site by `tolerance`. A
            likelihood with a kink (Laplace, Huber) whose scale is small
            against the latent field's uncertainty can leave the damped
            iteration oscillating. A categorical variable on clustered data
            can need more than the default 200 sweeps.
        """
        if method not in ("local", "vecchia"):
            raise ValueError("method must be 'local' or 'vecchia', got %r"
                             % (method,))
        if not self._has_sites:
            raise ValueError("a Gaussian likelihood has no sites: the model "
                             "is trained by `train_full`")
        if self.models is not None:
            return all([m.train_sites(max_sweeps, batch_size, tolerance,
                                      method) for m in self._sited()])
        if batch_size is not None and int(batch_size) < 1:
            raise ValueError("batch_size must be at least 1, got %r"
                             % (batch_size,))
        if method == "vecchia":
            return self._global_fit(int(max_sweeps), batch_size, tolerance)
        self._global_sites = False
        self._refresh_site_neighbours()
        # the sites that move: every datum's, or the censored data's
        swept = self._swept
        n_data = len(swept)
        clips = self.site_clips
        if self._multi:
            return self._indicator_sites(int(max_sweeps), batch_size,
                                         tolerance)
        for sweep in range(int(max_sweeps)):
            lam0, eta0 = self._lam.numpy(), self._eta.numpy()
            if batch_size is None or batch_size >= n_data:
                lam, eta = self._proposals(swept)
                index = _tf.constant(swept, _tf.int64)
                self._lam.scatter_update(_tf.IndexedSlices(lam, index))
                self._eta.scatter_update(_tf.IndexedSlices(eta, index))
            else:
                rng = _np.random.Generator(_np.random.Philox(
                    [self.options.seed, 5, len(self.site_log)]))
                order = swept[rng.permutation(n_data)]
                for first in range(0, n_data, int(batch_size)):
                    rows = order[first:first + int(batch_size)]
                    lam, eta = self._proposals(rows)
                    index = _tf.constant(rows, _tf.int64)
                    self._lam.scatter_update(_tf.IndexedSlices(lam, index))
                    self._eta.scatter_update(_tf.IndexedSlices(eta, index))
            change = float(max(
                _np.abs(self._lam.numpy() - lam0).max(),
                _np.abs(self._eta.numpy() - eta0).max()))
            self.site_log.append(change)
            if self.options.verbose:
                print("\rSweep %s | Largest change: %s"
                      % (str(sweep + 1), str(change)), end="")
            if change < tolerance:
                break
        if self.options.verbose:
            print("\n")
        if self.site_clips > clips:
            _warnings.warn(
                "%d site precision(s) held at %g in this call, as the "
                "design record's Student-t rule has it: a site went "
                "negative past what its neighbourhood's factor allows"
                % (self.site_clips - clips, _sites.SITE_FLOOR))
        return bool(self.site_log and self.site_log[-1] < tolerance)

    def _indicator_sites(self, max_sweeps, batch_size, tolerance):
        """`train_sites` of an indicator likelihood: full sweeps are
        accelerated (`_accelerated_sweeps`), minibatch ones damped. Returns
        whether the last sweep moved no site by `tolerance`."""
        if batch_size is None or batch_size >= self._n_data:
            return self._accelerated_sweeps(max_sweeps, tolerance)[1]
        return self._batched_sweeps(max_sweeps, int(batch_size),
                                    tolerance)[1]

    def _batched_sweeps(self, max_sweeps, batch_size, tolerance):
        """Minibatch sweeps of an indicator's sites (`train_sites`), at the
        damping that starts them: the damped iteration is not stable at the
        larger one. Returns `(sweeps, converged)`."""
        n_data = self._n_data
        for sweep in range(max_sweeps):
            lam0, eta0 = self._lam.numpy(), self._eta.numpy()
            rng = _np.random.Generator(_np.random.Philox(
                [self.options.seed, 5, len(self.site_log)]))
            order = rng.permutation(n_data)
            for first in range(0, n_data, batch_size):
                rows = order[first:first + batch_size]
                lam, eta = self._proposals(rows, self._START_DAMPING)
                index = _tf.constant(rows, _tf.int64)
                self._lam.scatter_update(_tf.IndexedSlices(lam, index))
                self._eta.scatter_update(_tf.IndexedSlices(eta, index))
            change = float(max(
                _np.abs(self._lam.numpy() - lam0).max(),
                _np.abs(self._eta.numpy() - eta0).max()))
            self.site_log.append(change)
            if self.options.verbose:
                print("\rSweep %s | Largest change: %s"
                      % (str(sweep + 1), str(change)), end="")
            if change < tolerance:
                return sweep + 1, True
        return max_sweeps, False

    def _accelerated_sweeps(self, max_sweeps, tolerance):
        """Full sweeps of an indicator's sites: the damped step is not a
        contraction there (its expected log-likelihood is not a smoothing of
        a log-density, so the precision `-2 d ell / d v` is not the mean's
        curvature), so the step of damping one half is extrapolated by
        Anderson acceleration (type II, `_MEMORY` sweeps; precisions held at
        the floor). Sites that start from nothing first
        take `_START_SWEEPS` sweeps of damping `_START_DAMPING`. The fixed
        point is the damped iteration's. The change logged is the step's of
        damping one half, as elsewhere. Returns `(sweeps, converged)`."""
        size = self._n_data * self._n_lat
        rows = _np.arange(self._n_data)
        shape = self._lam.shape

        def step(x, damping):
            self._lam.assign(x[:size].reshape(shape))
            self._eta.assign(x[size:].reshape(shape))
            lam, eta = self._proposals(rows, damping)
            return _np.concatenate([lam.ravel(), eta.ravel()])

        x = _np.concatenate([self._lam.numpy().ravel(),
                             self._eta.numpy().ravel()])
        start = self._START_SWEEPS if not x.any() else 0
        residuals, steps = [], []
        done = False
        for sweep in range(max_sweeps):
            damping = self._START_DAMPING if sweep < start \
                else self._ACCELERATED_DAMPING
            new = step(x, damping)
            residual = new - x
            change = float(_np.abs(residual).max()
                           * self._ACCELERATED_DAMPING / damping)
            if not _np.isfinite(change):
                raise FloatingPointError(
                    "the sites of %r diverged; see `site_log`"
                    % self.variable)
            self.site_log.append(change)
            if self.options.verbose:
                print("\rSweep %s | Largest change: %s"
                      % (str(sweep + 1), str(change)), end="")
            if change < tolerance:
                x, done = new, True
                break
            x = new
            if sweep >= start:
                residuals = (residuals + [residual])[-(self._MEMORY + 1):]
                steps = (steps + [new])[-(self._MEMORY + 1):]
                if len(steps) > 1:
                    # the combination of the remembered steps whose
                    # residual is smallest, the weights summing to one
                    rm = _np.stack(residuals, axis=1)
                    diff = rm[:, :-1] - rm[:, -1:]
                    gram = diff.T @ diff
                    gram += 1e-10 * _np.trace(gram) / len(gram) \
                        * _np.eye(len(gram))
                    coef = _np.linalg.solve(gram, -diff.T @ rm[:, -1])
                    x = sum(a * g for a, g in zip(
                        _np.append(coef, 1.0 - coef.sum()), steps))
                    x[:size] = _np.maximum(x[:size], _sites.SITE_FLOOR)
        self._lam.assign(x[:size].reshape(shape))
        self._eta.assign(x[size:].reshape(shape))
        if self.options.verbose:
            print("\n")
        return sweep + 1, done

    def refit_sites(self, max_sweeps: int = 200,
                    batch_size: "int | None" = None,
                    tolerance: float = 1e-6, method: str = "local"):
        """
        Fit the sites again from nothing, at the current parameters.

        What to call after the likelihood's parameters or the kernel's
        have been set by hand to something far from where the sites were
        fitted, or to start over. A model does not take another data
        container (`open(path, data=...)` and `cross_validate` are for
        `VGPNetwork`; the site root holds its data), so the sites are always
        those of the data the model was built on.

        Parameters
        ----------
        max_sweeps
            As in `train_sites`.
        batch_size
            As in `train_sites`.
        tolerance
            As in `train_sites`.
        method
            As in `train_sites`.

        Returns
        -------
        bool
            As `train_sites`.
        """
        if not self._has_sites:
            raise ValueError("a Gaussian likelihood has no sites")
        if self.models is not None:
            return all([m.refit_sites(max_sweeps, batch_size, tolerance,
                                      method) for m in self._sited()])
        self._lam.assign(_tf.zeros_like(self._lam))
        self._eta.assign(_tf.zeros_like(self._eta))
        return self.train_sites(max_sweeps, batch_size, tolerance, method)

    # ------------------------------------------------------------------ #
    # the global fit: one bound for all the sites
    # ------------------------------------------------------------------ #
    def _global_parents(self):
        """The parents of each datum in the global fit's prior: the
        `n_near` nearest data before it in a coarse-to-fine ordering, as
        `[n_data, n_near]` indices (`n_data` an empty place). The table is
        kept while the transform's coordinates are a constant times the ones
        it was found in, as the training neighbourhoods are."""
        x_now = self._transform(self._x).numpy()
        built = self.__dict__.get("_global_built")
        if built is not None:
            with _np.errstate(all="ignore"):
                scale = _np.sum(x_now * built) / _np.sum(built ** 2)
                if _np.abs(x_now - scale * built).max() \
                        <= 1e-9 * _np.abs(x_now).max():
                    return self._global_par
        order = _neighbours.coarse_to_fine(
            x_now, head=self._GLOBAL_HEAD, seed=self.options.seed)
        self._global_par = _neighbours.earlier_nearest(
            x_now if self.search is None else self._x.numpy(), order,
            min(self.n_near, self._n_data - 1), self.search)
        self._global_built = x_now
        return self._global_par

    def _global_prior(self, par=None):
        """The prior's precision `Q` (sparse) and `log det Q` at the
        parameters now, with the parents `par` or those of
        `_global_parents`."""
        par = self._global_parents() if par is None else par
        if self._deep:
            self._refresh_parent_neighbours()
            coef, cond = _vecchia.gram_coefficients(
                self._global_gram, par, self.options.jitter,
                self._BLOCK // self._DEEP_COST)
        else:
            coef, cond = _vecchia.coefficients(
                self._kernel, self._transform, self._x.numpy(), par,
                self.options.jitter, self._BLOCK)
        return _vecchia.precision(par, coef, cond)

    def _global_gram(self, rows, near):
        """The second layer's expected kernel `[b, 1 + k, 1 + k]` over the
        data `rows` and their parents `near` (`[b, k]`, `n_data` an empty
        place), the row first, as `_deep_gram` has it: the prior of the
        global fit is the nearest-neighbour prior of this covariance."""
        safe = _np.where(near < self._n_data, near, 0)
        width = int(near.shape[1])
        x_near = _tf.reshape(
            self._transform(_tf.reshape(
                _tf.gather(self._x, safe), [-1, self._x.shape[1]])),
            [len(rows), width, -1])
        x_rows = self._transform(_tf.gather(self._x, rows))
        return self._deep_gram(
            _tf.concat([x_rows[:, None, :], x_near], axis=1),
            _tf.gather(self._near_parent, rows))

    def _global_local_terms(self, lam, eta, m, v, variables=None):
        """What `vecchia.maximize` asks of a second layer's likelihood, at
        the sites `lam`, `eta` (`[n_data]`) and the posterior's means and
        variances `m`, `v` there: the sum `ell` of the expected log
        likelihoods, each taken at the mean `m_i` and the variance `v_i +
        delta_i`; its derivatives `g` and `h` in `m` and `v`; and its
        derivatives in the sites through `delta` alone, `local_lam` and
        `local_eta`, and, if `variables` are given, a sixth result, the
        derivatives of `ell` in them (through `delta` and the likelihood's
        own parameters) with the sites, `m` and `v` held. `delta_i` is the
        second moment of the child's uncertain
        input (`latent.sites.second_moment_rows`) less the variance without
        it, both from the datum's own `n_near` nearest sites (itself
        included) and the expected kernel over the parent's law there."""
        n = self._n_data
        likelihood = self.likelihoods[0]
        near_all = self._near_sites.numpy()
        ell = 0.0
        g, h = _np.zeros(n), _np.zeros(n)
        local_lam, local_eta = _np.zeros(n), _np.zeros(n)
        wanted = [] if variables is None else variables
        direct = [_np.zeros(v_.shape) for v_ in wanted]
        step = self._site_rows()
        for first in range(0, n, step):
            rows = _np.arange(first, min(first + step, n))
            near = near_all[rows]
            present = near < n
            safe = _np.where(present, near, 0)
            lam_near, eta_near = _tf.constant(lam[safe]), \
                _tf.constant(eta[safe])
            mean, var = _tf.constant(m[rows]), _tf.constant(v[rows])
            with _tf.GradientTape() as tape:
                tape.watch([lam_near, eta_near, mean, var])
                x_near = _tf.reshape(
                    self._transform(_tf.reshape(
                        _tf.gather(self._x, safe), [-1, self._x.shape[1]])),
                    [len(rows), int(near.shape[1]), -1])
                x_rows = self._transform(
                    _tf.gather(self._x, rows))[:, None, :]
                points = _tf.concat([x_rows, x_near], axis=1)
                law = self._deep_law(points,
                                     _tf.gather(self._near_parent, rows))
                _, second, plain = _sites.second_moment_rows(
                    self._kernel, points, law[0], law[1], 1, present,
                    lam_near, eta_near, self.options.jitter,
                    return_gaussian=True)
                total = _tf.reduce_sum(_sites.expected_log_lik(
                    likelihood, _tf.gather(self._y, rows), mean,
                    _tf.maximum(var + second[:, 0] - plain[:, 0], 1e-12)))
            grads = tape.gradient(
                total, [lam_near, eta_near, mean, var] + wanted,
                unconnected_gradients=_tf.UnconnectedGradients.ZERO)
            direct = [d + g_.numpy() for d, g_ in zip(direct, grads[4:])]
            ell += float(total)
            _np.add.at(local_lam, safe[present], grads[0].numpy()[present])
            _np.add.at(local_eta, safe[present], grads[1].numpy()[present])
            g[rows], h[rows] = grads[2].numpy(), grads[3].numpy()
        if variables is None:
            return ell, g, h, local_lam, local_eta
        return ell, g, h, local_lam, local_eta, direct

    @_tf.function
    def _global_graph(self, mean, var):
        """The sum of the expected log likelihoods and their derivatives in
        `mean` and `var` (`[n_data]`, or `[n_data, n_lat]` for an
        indicator) at those marginals: what the sites' targets are made of,
        traced once."""
        likelihood = self.likelihoods[0]
        if self._multi:
            ell = likelihood.log_lik(mean, var, self._y,
                                     _tf.ones_like(self._y))
            g, dv = _sites.indicator_targets(likelihood, self._y, mean, var)
        else:
            ell = _sites.expected_log_lik(likelihood, self._y, mean, var,
                                          self._codes, exact=True)
            g, dv = _sites.site_targets(likelihood, self._y, mean, var,
                                        self._codes)
        return ell, g, dv

    def _global_terms(self, latent):
        """A function of the posterior's means and variances `[n_data]` at
        the data that returns the sum of the expected log likelihoods and
        the sites' targets, for one latent variable: what `vecchia.fit` asks
        of the likelihood. A categorical variable's latents are separate
        problems; the others' terms are held where they are (at a mean of
        zero and a variance of one), which moves the value by a constant
        and no target."""
        shape = (self._n_data, self._n_lat)

        def terms(m, v):
            var = _np.maximum(v, 1e-12)
            if self._multi:
                mean, var_all = _np.zeros(shape), _np.ones(shape)
                mean[:, latent], var_all[:, latent] = m, var
                ell, g, dv = self._global_graph(_tf.constant(mean),
                                                _tf.constant(var_all))
                g, dv = g[:, latent], dv[:, latent]
            else:
                ell, g, dv = self._global_graph(_tf.constant(m),
                                                _tf.constant(var))
            h = -2.0 * dv.numpy()
            return float(ell), h, g.numpy() + h * m
        return terms

    def _global_constant(self):
        """What an indicator's terms (`_global_terms`) add to the bound of
        each latent beyond its own: the terms of the other latents held at a
        mean of zero and a variance of one, over all of them."""
        shape = (self._n_data, self._n_lat)
        return float(self.likelihoods[0].log_lik(
            _tf.zeros(shape, _tf.float64), _tf.ones(shape, _tf.float64),
            self._y, _tf.ones_like(self._y)))

    def _global_start(self, q, lam, eta):
        """The sites to start a latent's fit from: those held, where the
        precision they make with the prior is positive definite; their
        positive part, where it is not; and the prior alone (no sites)
        where the sites are all zero."""
        if _vecchia.factor(q, lam) is None:
            lam = _np.maximum(lam, 0.0)
        return lam, eta

    def _global_fits(self, q, log_det_q, max_iter, tolerance):
        """`vecchia.fit` of each latent variable's sites, from the sites
        held. Returns the fits and the bound of all of them together (an
        indicator's, the sum of its latents' less the constant they share),
        and puts the sites in the model."""
        n = self._n_data
        lam = self._lam.numpy().reshape(n, -1)
        eta = self._eta.numpy().reshape(n, -1)
        fits = []
        for latent in range(lam.shape[1]):
            start = self._global_start(q, lam[:, latent], eta[:, latent])
            fits.append(_vecchia.fit(
                q, log_det_q, self._global_terms(latent), *start,
                tolerance, max_iter))
        total = sum(f["bound"] for f in fits)
        if self._multi:
            total -= (self._n_lat - 1) * self._global_constant()
        shape = self._lam.shape
        self._lam.assign(_np.stack([f["lam"] for f in fits], axis=1)
                         .reshape(shape))
        self._eta.assign(_np.stack([f["eta"] for f in fits], axis=1)
                         .reshape(shape))
        return fits, total

    def _global_site_fits(self, q, log_det_q, max_iter, tolerance):
        """`_global_fits`; for a second layer the climb of the bound with the
        second moment of the child's input in it (`vecchia.maximize`), from
        the sites held, or from those of `_global_fits` where there are none.
        Returns the fits and the bound."""
        if not self._deep:
            return self._global_fits(q, log_det_q, max_iter, tolerance)
        lam, eta = self._lam.numpy(), self._eta.numpy()
        if not (lam.any() or eta.any()):
            # from no sites: the conjugate-computation steps solve the bound
            # with the variance of the posterior's marginal, and the second
            # moment is then put in
            fits, _ = self._global_fits(q, log_det_q, max_iter, tolerance)
            lam, eta = fits[0]["lam"], fits[0]["eta"]
        fit = _vecchia.maximize(
            q, log_det_q, self._global_local_terms, _np.maximum(lam, 0.0),
            eta, tolerance, max_iter)
        self._lam.assign(fit["lam"])
        self._eta.assign(fit["eta"])
        return [fit], fit["bound"]

    def _global_fit(self, max_iter, batch_size, tolerance):
        """`train_sites` with `method="vecchia"`; returns whether every
        latent's fit converged."""
        if batch_size is not None:
            raise ValueError("the global fit takes all the data at once: "
                             "batch_size must be left out")
        if self._deep:
            self._refresh_site_neighbours()
        q, log_det_q = self._global_prior()
        fits, total = self._global_site_fits(q, log_det_q, max_iter,
                                             tolerance)
        self._global_sites = True
        self.site_log.extend(float(r) for f in fits for r in f["residuals"])
        self.site_fit = dict(
            bound=float(total),
            history=[f["history"] for f in fits],
            status=[f["status"] for f in fits],
            residual=[float(f["residuals"][-1]) for f in fits],
            iterations=[f["n_iter"] for f in fits],
            rejected=[f["rejected"] for f in fits],
            accelerated=[f["accelerated"] for f in fits])
        return all(f["status"] == "converged" for f in fits)

    def _global_posterior(self):
        """The posterior the global fit's sites make with the prior at the
        parameters now, for prediction: for each latent variable its factor
        and its mean at the data. Kept while the parameters and the sites
        are the ones it was built from."""
        key = hash((
            tuple(p.variable.numpy().tobytes() for p in self._all_parameters),
            self._lam.numpy().tobytes(), self._eta.numpy().tobytes()))
        held = self.__dict__.get("_global_held")
        if held is not None and held[0] == key:
            return held[1]
        q, _ = self._global_prior()
        lam = self._lam.numpy().reshape(self._n_data, -1)
        eta = self._eta.numpy().reshape(self._n_data, -1)
        posterior = []
        for latent in range(lam.shape[1]):
            fac = _vecchia.factor(q, lam[:, latent])
            if fac is None:
                raise ValueError(
                    "the sites are not positive definite with the prior at "
                    "the parameters now: fit them again with `train_sites("
                    "method=\"vecchia\")`")
            posterior.append((fac, fac.solve(eta[:, latent])))
        self._global_held = (key, posterior)
        return posterior

    def _global_answers(self, x_data, safe, present, x_rows, n_here, n_rows,
                        n_sub, valid, n_sim, variance, jitter):
        """`_tile_answers` of the global fit: a row's mean and variance
        from the posterior `q` of the fit. The row is given the prior's own
        regression on its neighbours (`n_near_predict` nearest data, or
        `n_near`): `f | f_G ~ N(b f_G, d)`, so that its mean is `b m_G` and
        its variance `d + b' S_GG b`, `S_GG` the posterior's covariance among
        the neighbours, which is a solve with the posterior's factor for
        each row. The realizations are draws from these marginals, each row
        its own, a function of the row's coordinates and the seed. A second
        layer's rows are given the expected kernel's regression
        (`_global_deep_answers`)."""
        if self._deep:
            return self._global_deep_answers(
                x_data, safe, present, x_rows, n_here, n_rows, n_sub, valid,
                jitter)
        zero = _tf.zeros(safe.shape, _tf.float64)
        _, prior_var, weights = _nearest.tile_moments(
            self._kernel, _tf.constant(x_data[safe]), zero, zero,
            _tf.constant(present), x_rows, variance, jitter)
        width = safe.shape[1]
        weights = weights.numpy().reshape(-1, width)
        prior_var = _np.maximum(prior_var.numpy().reshape(-1), jitter)
        index = _np.repeat(safe, n_rows, axis=0)
        flat = _tf.reshape(x_rows, [-1, int(x_rows.shape[-1])])
        means, variances, draws = [], [], []
        for latent, (fac, m) in enumerate(self._global_held[1]):
            mean = (weights * m[index]).sum(axis=1)
            var = prior_var + fac.quadratic(index, weights)
            means.append(mean)
            variances.append(var)
            if n_sim > 0:
                normals = _network._location_normals(
                    flat, n_sim,
                    [self.options.seed + self._LATENT_SEED * latent, 11],
                    "SiteVGP.global")
                draws.append(mean[:, None] + _np.sqrt(var)[:, None]
                             * normals.numpy())
        shape = [n_here, n_rows, self._n_lat]
        mean = _tf.constant(_np.stack(means, axis=1).reshape(shape))
        var = _tf.constant(_np.stack(variances, axis=1).reshape(shape))
        sims = _tf.constant(_np.stack(draws, axis=1)) if n_sim > 0 \
            else _tf.zeros([n_here * n_rows, self._n_lat, 0], _tf.float64)
        if not self._multi:
            mean, var = mean[:, :, 0], var[:, :, 0]
        return self._write_answer(mean, var, sims, n_here, n_rows, n_sub,
                                  valid)

    def _global_regression(self, rows, near):
        """The prior's regression weights and conditional variances of the
        data `rows` on their parents `near`, for a second layer."""
        return _vecchia.gram_regression(
            self._global_gram(rows, near), near < self._n_data,
            self.options.jitter)

    def _global_deep_gradient(self, fit, par, variables):
        """The gradient of a second layer's profile (`vecchia.maximize`'s
        bound at the sites it fitted) in `variables`: the bound's partial
        derivative with the sites held. The prior's part is `vecchia.
        expected_log_prior` with the terms that the sites' not being
        stationary in the posterior adds (`shift`, `spread`), the likelihood's
        is `_global_local_terms`' sixth result (through `delta` and the
        likelihood's own parameters)."""
        fac, lam, eta, m = fit["fac"], fit["lam"], fit["eta"], fit["m"]
        n = self._n_data
        _, selected = fac.inverse(entries=True)
        _, g, h, _, _, direct = self._global_local_terms(
            lam, eta, m, fit["v"], variables)
        shift = fac.solve(g + lam * m) - m
        own = _np.concatenate([_np.arange(n)[:, None],
                               _np.where(par < n, par, 0)], axis=1)
        spread = fac.weighted_cross(own, h + 0.5 * lam)
        _, part = _vecchia.expected_log_prior(
            None, None, None, par, m, selected, fac.position,
            self.options.jitter, self._BLOCK // self._DEEP_COST, variables,
            regression=self._global_regression, shift=shift, spread=spread)
        return [a + b for a, b in zip(part, direct)]

    def _global_deep_answers(self, x_data, safe, present, x_rows, n_here,
                             n_rows, n_sub, valid, jitter):
        """`_global_answers` of a second layer: the row's regression on its
        neighbours is that of the expected kernel over the parent's joint
        law on the row and the neighbours (the parent's `2 n` sites nearest
        the tile's centre, as `_deep_tile_moments` has them), so that its
        mean is `b' m_G` and its variance `d + b' S_GG b` under the fit's
        posterior, plus the second moment of the child's input: `delta`, as
        in the fit (`_global_local_terms`), from the neighbours' own sites."""
        fac, mean_data = self._global_held[1][0]
        lam_all, eta_all = self._lam.numpy(), self._eta.numpy()
        width = int(safe.shape[1])
        centre = _np.mean(x_rows.numpy(), axis=1) \
            * self._parent_ratio().numpy()
        found = _neighbours.nearest(
            self._parent_tree.data, centre,
            min(2 * width, self.parent_model._n_data), self._parent_tree)
        chunk = max(1, self._BLOCK // (self._DEEP_COST * (n_rows + width)
                                       ** 2))
        means, variances = [], []
        for first in range(0, n_here, chunk):
            part = slice(first, first + chunk)
            there = _tf.constant(present[part], _tf.float64)
            points = _tf.concat([x_rows[part],
                                 _tf.constant(x_data[safe[part]])], axis=1)
            law = self._deep_law(points, _tf.constant(found[part], _tf.int64))
            gram = _sites.expected_gram(self._kernel, points, *law)
            cov = gram[:, n_rows:, n_rows:] * there[:, :, None] \
                * there[:, None, :] + _tf.linalg.diag(
                    there * jitter + (1.0 - there))
            cross = gram[:, :n_rows, n_rows:] * there[:, None, :]
            weights = _tf.linalg.matrix_transpose(_tf.linalg.cholesky_solve(
                _tf.linalg.cholesky(cov),
                _tf.linalg.matrix_transpose(cross))).numpy()
            prior_var = _np.maximum(
                _tf.linalg.diag_part(gram)[:, :n_rows].numpy()
                - (weights * cross.numpy()).sum(axis=2), jitter)
            here = safe[part]
            index = _np.repeat(here, n_rows, axis=0)
            quadratic = fac.quadratic(
                index, weights.reshape(-1, width)).reshape(prior_var.shape)
            _, second, plain = _sites.second_moment_rows(
                self._kernel, points, *law, n_rows, present[part],
                _tf.constant(lam_all[here]), _tf.constant(eta_all[here]),
                jitter, return_gaussian=True)
            means.append((weights * mean_data[here][:, None, :]).sum(axis=2))
            variances.append(prior_var + quadratic + second.numpy()
                             - plain.numpy())
        return self._write_answer(
            _tf.constant(_np.concatenate(means)),
            _tf.constant(_np.concatenate(variances)),
            _tf.zeros([n_here * n_rows, 1, 0], _tf.float64), n_here, n_rows,
            n_sub, valid)

    def _global_train_full(self, max_iter, batch_size, sweeps,
                           m_step_iterations):
        """`train_full` with `method="vecchia"`: the kernel's, ranges' and
        transform's parameters (and a Bernoulli's, or a censored Gaussian's
        own) by L-BFGS-B on the profile of the bound: the bound at the
        sites fitted at the parameters (`train_sites`, from the sites of the
        evaluation before), with its exact gradient. Since the sites are at
        a stationary point of the bound, the gradient is the partial one with
        the posterior held (`vecchia.expected_log_prior`), which needs the
        posterior's covariances in the prior's pattern: the selected inverse
        of the factor."""
        if self.models is not None:
            self._several_global_train_full(max_iter, batch_size, sweeps,
                                            m_step_iterations)
            return
        if not self._has_sites:
            raise ValueError("a Gaussian likelihood has no sites: the model "
                             "is trained by `train_full` with no method")
        if batch_size is not None or m_step_iterations is not None:
            raise ValueError("the global fit is full batch and has one "
                             "optimizer: batch_size and m_step_iterations "
                             "must be left out")
        iterations = self._SWEEPS * 25 if sweeps is None else int(sweeps)
        if self._deep:
            self._refresh_site_neighbours()
        free = self._site_parameters()
        if free:
            self._global_profile(free, iterations,
                                 self._CYCLES * self._M_STEP_ITERATIONS
                                 if max_iter is None else int(max_iter))
        if not self.train_sites(iterations, method="vecchia"):
            _warnings.warn(
                "the sites have not converged (status %s): see `site_fit`"
                % (self.site_fit["status"],))

    def _several_global_train_full(self, max_iter, batch_size, sweeps,
                                   m_step_iterations):
        """`_global_train_full` of a model of several variables, each with
        sites. The variables' latents are independent, so the objective is
        the sum of their profiles, and the parameters they share (the root's
        transform, where it is free) feel all of them: the variables are
        grouped by the free parameters they share, a group of one is that
        variable's own fit (bit for bit what its model alone does), and a
        group of several is one L-BFGS-B over their parameters together."""
        sited = self._sited()
        if len(sited) != len(self.models):
            raise ValueError(
                "the global fit trains variables that have sites; %s "
                "has a Gaussian likelihood with no censored data: fit it "
                "with `train_full` and no method" % ", ".join(
                    repr(m.variable) for m in self.models
                    if not m._has_sites))
        if batch_size is not None or m_step_iterations is not None:
            raise ValueError("the global fit is full batch and has one "
                             "optimizer: batch_size and m_step_iterations "
                             "must be left out")
        iterations = self._SWEEPS * 25 if sweeps is None else int(sweeps)
        steps = self._CYCLES * self._M_STEP_ITERATIONS \
            if max_iter is None else int(max_iter)
        groups = []
        for member in sited:
            ids = {id(p) for p in member._site_parameters()}
            joined = [g for g in groups if g[0] & ids]
            for g in joined:
                groups.remove(g)
            groups.append((ids.union(*[g[0] for g in joined]),
                           [m for g in joined for m in g[1]] + [member]))
        totals = []
        for _, members in groups:
            if len(members) == 1:
                logged = len(members[0].training_log)
                members[0]._global_train_full(max_iter, None, sweeps, None)
                if len(members[0].training_log) > logged:
                    totals.append(members[0].training_log[-1])
                continue
            totals.append(self._joint_profile(members, iterations, steps))
            for member in members:
                if not member.train_sites(iterations, method="vecchia"):
                    _warnings.warn(
                        "the sites of %r have not converged (status %s): "
                        "see `site_fit` of its model in `models`" % (
                            member.variable, member.site_fit["status"]))
        if totals:
            self.training_log.append(sum(totals))

    @staticmethod
    def _joint_profile(members, iterations, max_iter):
        """The L-BFGS-B of `_several_global_train_full` for variables that
        share free parameters: over the parameters of all of them (each
        once), minus the sum of their profiles. Returns the group's bound at
        the end."""
        parts = []
        free = []
        for member in members:
            own = member._site_parameters()
            variables, negative = member._global_objective(own, iterations)
            parts.append((own, negative))
            free += [p for p in own if all(p is not q for q in free)]
        where = {id(p): i for i, p in enumerate(free)}
        sizes = [int(_np.prod(p.variable.shape)) for p in free]
        edges = _np.concatenate([[0], _np.cumsum(sizes)])

        def negative(x):
            value, grad = 0.0, _np.zeros(len(x))
            for own, member_negative in parts:
                theirs = [where[id(p)] for p in own]
                v, g = member_negative(_np.concatenate(
                    [x[edges[i]:edges[i + 1]] for i in theirs]))
                value += v
                first = 0
                for i in theirs:
                    grad[edges[i]:edges[i + 1]] += g[first:first + sizes[i]]
                    first += sizes[i]
            return value, grad
        start = _np.concatenate([p.variable.numpy().ravel() for p in free])
        low = _np.concatenate([p.min_transformed.numpy().ravel()
                               for p in free])
        high = _np.concatenate([p.max_transformed.numpy().ravel()
                                for p in free])
        result = _optimize.minimize(
            negative, start, jac=True, method="L-BFGS-B",
            bounds=list(zip(low, high)), options={"maxiter": max_iter})
        negative(result.x)
        for parameter in free:
            parameter.refresh()
        return -float(result.fun)

    def _global_objective(self, free, iterations):
        """The profile of the global fit's bound over the parameters `free`
        (`_global_train_full`): `(variables, negative)`, `negative` taking
        their values in one vector (transformed, as `_m_step`'s) and giving
        minus the bound at the sites fitted there, in at most `iterations`
        iterations from those of the evaluation before, and minus its
        gradient. The parents are found once, here: the prior the profile
        is of has one structure while its parameters move."""
        variables = [p.variable for p in free]
        sizes = [int(_np.prod(v.shape)) for v in variables]
        likelihood = self.likelihoods[0]
        par = self._global_parents()
        coordinates = self._x.numpy()

        def negative(x):
            for variable, piece in zip(variables, _np.split(
                    x, _np.cumsum(sizes)[:-1])):
                variable.assign(piece.reshape(variable.shape))
            q, log_det_q = self._global_prior(par)
            fits, total = self._global_site_fits(
                q, log_det_q, iterations, self._PROFILE_TOLERANCE)
            if self._deep:
                grad = self._global_deep_gradient(fits[0], par, variables)
                return -float(total), -_np.concatenate(
                    [g.ravel() for g in grad])
            grad = [_np.zeros(v.shape) for v in variables]
            for fit in fits:
                _, selected = fit["fac"].inverse(entries=True)
                _, part = _vecchia.expected_log_prior(
                    self._kernel, self._transform, coordinates, par,
                    fit["m"], selected, fit["fac"].position,
                    self.options.jitter, self._BLOCK, variables)
                grad = [a + b for a, b in zip(grad, part)]
            mean = _np.stack([f["m"] for f in fits], axis=1)
            var = _np.stack([f["v"] for f in fits], axis=1)
            with _tf.GradientTape() as tape:
                if self._multi:
                    ell = likelihood.log_lik(
                        _tf.constant(mean), _tf.constant(var), self._y,
                        _tf.ones_like(self._y))
                else:
                    ell = _sites.expected_log_lik(
                        likelihood, self._y, _tf.constant(mean[:, 0]),
                        _tf.constant(var[:, 0]), self._codes, exact=True)
            direct = tape.gradient(
                ell, variables,
                unconnected_gradients=_tf.UnconnectedGradients.ZERO)
            grad = [a + b.numpy() for a, b in zip(grad, direct)]
            return -float(total), -_np.concatenate([g.ravel() for g in grad])
        return variables, negative

    def _global_profile(self, free, iterations, max_iter):
        """The L-BFGS-B of `_global_train_full` over the parameters `free`,
        at most `max_iter` iterations, each evaluation fitting the sites in
        at most `iterations` of theirs."""
        variables, negative = self._global_objective(free, iterations)
        start = _np.concatenate([v.numpy().ravel() for v in variables])
        low = _np.concatenate([p.min_transformed.numpy().ravel()
                               for p in free])
        high = _np.concatenate([p.max_transformed.numpy().ravel()
                                for p in free])
        result = _optimize.minimize(
            negative, start, jac=True, method="L-BFGS-B",
            bounds=list(zip(low, high)), options={"maxiter": max_iter})
        negative(result.x)
        for parameter in free:
            parameter.refresh()
        self.training_log.append(-float(result.fun))

    # ------------------------------------------------------------------ #
    # the hyperparameters of a model with sites: rule S
    # ------------------------------------------------------------------ #
    def _site_parameters(self):
        """The parameters the M-step moves: those of the tree, and a
        Bernoulli likelihood's, whose expectation is smooth in them."""
        if self._deep:
            # the parent and the root's transform are held, as the parent's
            # law is: the child's own ranges and kernel
            own = {id(p) for p in self.leaves[0].kernel.all_parameters}
            own.add(id(self.leaves[0].parameters["ranges"]))
        else:
            own = {id(p) for p in self.leaves[0].all_parameters}
        if type(self.likelihoods[0]) is _lk.Bernoulli \
                or self._codes is not None:
            own |= {id(p) for p in self.likelihoods[0].all_parameters}
        return [p for p in self._all_parameters
                if id(p) in own and not p.fixed]

    def _frozen_sites(self):
        """The sites as the M-step holds them. A Bernoulli likelihood's
        `slope` and `shift` are the field's scale and location in the
        link's own units, `u = slope (f + shift)`: the sites are held in
        those units, which do not depend on the parameters the M-step
        moves, and are read in the field's from the parameters' values now.
        With `r` the slope over the slope the sites were fitted at and `c`
        the shift: `lambda r^2` and `r (eta + lambda c0) - lambda r^2 c`.
        Any other likelihood has the sites as they are."""
        if self._fitted_at is None:
            return self._exact_sites(self._lam, self._eta)
        slope0, shift0 = self._fitted_at[0], self._fitted_at[1]
        slope = self.likelihoods[0].parameters["slope"].get_value()
        shift = self.likelihoods[0].parameters["shift"].get_value()
        ratio = slope / slope0
        lam = self._lam * ratio ** 2
        return lam, ratio * (self._eta + self._lam * shift0) - lam * shift

    def _objective_function(self, variables):
        """A traced function of a batch of rows that returns rule S's terms
        for them and their gradient in `variables`: the Vecchia terms of
        the pseudo-observations `z = eta / lam` of noise `1 / lam`, and the
        local ones, `ell_i(m_i, v_i) + log(2 pi / lam_i) / 2 + lam_i
        ((z_i - m_i)^2 + v_i) / 2`, the marginals taken at the parameters
        now. Kept by the variables it differentiates."""
        key = tuple(id(v) for v in variables)
        cached = self.__dict__.setdefault("_objectives", {})
        if key in cached:
            return cached[key]

        @_tf.function
        def terms(rows):
            with _tf.GradientTape() as tape:
                lam, eta = self._frozen_sites()
                lam = _tf.maximum(lam, _sites.SITE_FLOOR)
                z = eta / lam
                noise = 1.0 / lam
                earlier = _tf.gather(self._earlier, rows)
                present = earlier < self._n_data
                safe = _tf.where(present, earlier, 0)
                width = int(self._earlier.shape[1])
                x_near = _tf.reshape(
                    self._transform(_tf.reshape(
                        _tf.gather(self._x, safe), [-1, self._x.shape[1]])),
                    [_tf.size(rows), width, -1])
                x_rows = self._transform(_tf.gather(self._x, rows))
                if self._deep:
                    vecchia = _tf.reduce_sum(_sites.gram_log_density(
                        self._deep_gram(
                            _tf.concat([x_rows[:, None, :], x_near], axis=1),
                            _tf.gather(self._near_parent, rows)),
                        present, _tf.gather(z, safe),
                        _tf.gather(noise, safe), _tf.gather(z, rows),
                        _tf.gather(noise, rows), self.options.jitter))
                else:
                    vecchia = _tf.reduce_sum(_nearest.conditional_log_density(
                        self._kernel, x_near, _tf.gather(z, safe),
                        _tf.gather(noise, safe), present, x_rows,
                        _tf.gather(z, rows), _tf.gather(noise, rows), 1.0,
                        self.options.jitter))
                mean, var = self._marginals(rows, lam, eta)
                lam_rows = _tf.gather(lam, rows)
                local = _sites.expected_log_lik(
                    self.likelihoods[0], _tf.gather(self._y, rows), mean,
                    var, self._codes_at(rows)) + _tf.reduce_sum(
                        0.5 * _tf.math.log(2.0 * _np.pi / lam_rows)
                        + 0.5 * lam_rows
                        * ((_tf.gather(z, rows) - mean) ** 2 + var))
                total = vecchia + local
            return total, tape.gradient(
                total, variables,
                unconnected_gradients=_tf.UnconnectedGradients.ZERO)
        cached[key] = terms
        return terms

    def _log_likelihood_terms(self, variables):
        """A traced function of a batch of rows that returns their share of
        the nearest-neighbour log likelihood (a Gaussian variable's) and its
        gradient in `variables`: what `_objective_function` is for a
        variable with sites. Kept by the variables it differentiates."""
        key = tuple(id(v) for v in variables)
        cached = self.__dict__.setdefault("_likelihood_terms", {})
        if key in cached:
            return cached[key]

        @_tf.function
        def terms(rows):
            with _tf.GradientTape() as tape:
                total = self._log_likelihood(rows, self.options.jitter) \
                    * (_tf.cast(_tf.size(rows), _tf.float64) / self._n_data)
            return total, tape.gradient(
                total, variables,
                unconnected_gradients=_tf.UnconnectedGradients.ZERO)
        cached[key] = terms
        return terms

    def _m_step(self, max_iter):
        """Maximise rule S's objective over the free parameters by
        L-BFGS-B with the autodiff gradient, at most `max_iter` iterations
        (no ELBO is evaluated to accept the result). Returns the objective
        at the end."""
        free = self._site_parameters()
        if not free:
            return None
        self._refresh_neighbourhoods()
        self._refresh_site_neighbours()
        if self._fitted_at is not None:
            self._fitted_at.assign(_tf.stack([
                self.likelihoods[0].parameters["slope"].get_value(),
                self.likelihoods[0].parameters["shift"].get_value()]))
        variables = [p.variable for p in free]
        sizes = [int(_np.prod(v.shape)) for v in variables]
        start = _np.concatenate([v.numpy().ravel() for v in variables])
        low = _np.concatenate([p.min_transformed.numpy().ravel()
                               for p in free])
        high = _np.concatenate([p.max_transformed.numpy().ravel()
                                for p in free])
        step = self._site_rows()
        everything = _np.arange(self._n_data)
        terms = self._objective_function(variables)

        def assign(x):
            for variable, piece in zip(variables, _np.split(
                    x, _np.cumsum(sizes)[:-1])):
                variable.assign(piece.reshape(variable.shape))

        def negative(x):
            assign(x)
            total, grad = 0.0, [_np.zeros(n) for n in sizes]
            for first in range(0, self._n_data, step):
                value, grads = terms(
                    _tf.constant(everything[first:first + step], _tf.int64))
                total += float(value)
                grad = [a + g.numpy().ravel() for a, g in zip(grad, grads)]
            return -total, -_np.concatenate(grad)

        result = _optimize.minimize(
            negative, start, jac=True, method="L-BFGS-B",
            bounds=list(zip(low, high)), options={"maxiter": int(max_iter)})
        assign(result.x)
        for parameter in free:
            parameter.refresh()
        return -float(result.fun)

    def __repr__(self):
        if self.models is not None:
            return "Site Gaussian process model of %d variables\n\n%s" % (
                len(self.models), "\n\n".join(
                    repr(m).split("\n\n", 1)[1] for m in self.models))
        s = "Site Gaussian process model\n\n"
        s += "Variable: %s (%s)\n" % (
            self.variable, type(self.likelihoods[0]).__name__)
        s += "Neighbourhood: %d data to train, %d to predict\n" % (
            self.n_near, self.n_near_predict)
        if self.search is not None:
            s += "Search: %r\n" % (self.search,)
        if self._deep:
            s += "Parent: %s (%s), %d data\n" % (
                self.parent_model.variable,
                type(self.parent_model.likelihoods[0]).__name__,
                self.parent_model._n_data)
        s += "\nLatent layer:\n"
        s += str(self.leaves[0])
        s += "\nLikelihood:\n"
        s += str(self.likelihoods[0])
        return s

    @property
    def latent_network(self):
        """The tree's single leaf."""
        if len(self.leaves) > 1:
            raise AttributeError(
                "this model has %d leaves, one per variable; read `leaves`"
                % len(self.leaves))
        return self.leaves[0]

    def set_learning_rate(self, rate):
        self.optimizer = _tf.keras.optimizers.Adam(
            _tf.keras.optimizers.schedules.ExponentialDecay(rate, 1, 0.999),
            amsgrad=True
        )

    # what the shared algebra asks of a model, from the tree and the
    # likelihood: the coordinates in ranges, the noise, and a field of
    # variance one
    def _transform(self, x):
        return self.leaves[0].in_ranges(x)

    def _noise(self):
        return self.likelihoods[0].parameters["noise"].get_value()[0, 0, 0]

    def _field_variance(self):
        return _tf.constant(1.0, _tf.float64)

    def _predict_neighbours(self):
        return self.n_near_predict

    def neighbour_radius(self, n_near: "int | None" = None):
        """
        How far a neighbourhood reaches, in ranges.

        The median over the data of the distance to the `n_near`-th nearest
        other datum, in the coordinates the kernel reads (`SiteGP.in_ranges`,
        as trained). A neighbourhood that reaches a fraction of a range sees
        little of the field's correlation, and prediction suffers; the search
        ellipsoid is not taken into account.

        Parameters
        ----------
        n_near
            The neighbourhood's size; the model's `n_near` if left out (pass
            `n_near_predict` for prediction).

        Returns
        -------
        float
            The radius, in ranges; with several variables a dictionary from
            each to its own.
        """
        if self.models is not None:
            return {m.variable: m.neighbour_radius(n_near)
                    for m in self.models}
        return _sites.neighbour_radius(
            self._transform(self._x).numpy(),
            self.n_near if n_near is None else n_near)

    def train_parent(self, max_iter: int = 1000,
                     batch_size: "int | None" = None):
        """
        Train the parent of a second layer on its own data.

        The parent is a Gaussian likelihood on its variable, fitted as
        `SiteVGP.train_full` does it with one layer: Adam on the
        nearest-neighbour likelihood, over the root's transform, the
        parent's kernel and ranges, its warping and its noise. It comes
        first: `train_full` then fits the child with the parent held, its
        law taken from the parent's data as they are. The child's sites
        belong to the parent they were fitted with, so call `train_full`
        (or `refit_sites`) after this.

        Parameters
        ----------
        max_iter
            The number of iterations.
        batch_size
            As in the one-layer Gaussian model's `train_full`.

        Raises
        ------
        ValueError
            For a model with one layer.
        """
        if not self._deep:
            raise ValueError("train_parent is for a model with a second "
                             "layer")
        self.parent_model.train_full(max_iter, batch_size)

    def parent_sites(self):
        """
        The sites of a second layer's parent.

        Its likelihood is Gaussian, so they follow from its data and are
        not fitted (and not saved): the precision is one over the noise
        variance, the natural mean the value on the latent scale over it.

        Returns
        -------
        precision, natural_mean
            Two `[n]` arrays, one entry for each datum of the parent's
            variable that has a value.

        Raises
        ------
        ValueError
            For a model with one layer.
        """
        if not self._deep:
            raise ValueError("a model with one layer has no parent")
        _, lam, eta = self._parent_arrays()
        return lam.numpy(), eta.numpy()

    def train_full(self, max_iter: "int | None" = None,
                   batch_size: "int | None" = None,
                   sweeps: "int | None" = None,
                   m_step_iterations: "int | None" = None,
                   method: str = "local"):
        """
        Model training.

        **A Gaussian likelihood**: `NearestGP.train`. Adam on the negative
        log likelihood of the nearest-neighbour (Vecchia 1988) form, each
        datum given its `n_near` nearest earlier data in a coarse-to-fine
        ordering, over the transform's, kernel's, ranges', warping's and
        noise's parameters together. A call continues where the last
        stopped and appends to `training_log`. The ordering and the
        neighbourhoods are found at the start of the call.

        **A likelihood with sites**: cycles of `sweeps` site sweeps
        (`train_sites`) and an M-step. The M-step moves the kernel's, the
        transform's and the ranges' parameters (and a Bernoulli
        likelihood's, `shift` and `slope`, the field having variance one so
        that `slope` is the sill's square root; a Gaussian likelihood with
        censored data, its noise and warping, the exact data held as the
        Gaussian data they are) to maximise rule S: the
        nearest-neighbour log density, in the ordering above, of the
        pseudo-observations `eta / lambda` of noise `1 / lambda`, plus the
        local terms `ell_i(m_i, v_i) + log(2 pi / lambda_i) / 2 +
        lambda_i ((z_i - m_i)^2 + v_i) / 2`, the sites held and the local
        marginals `(m_i, v_i)` taken again at each parameter value; by
        L-BFGS-B with the automatic gradient. The call ends with sweeps
        until the sites stop moving (at most 150), so that they belong to the
        parameters it leaves. `training_log` gets the objective at the end of
        each M-step. A Student-t likelihood's parameters are not trained
        (use `train_sites`); neither are a Laplace, Huber or
        epsilon-insensitive likelihood's own parameters, whose expectations
        have no smooth derivative in them here.

        Parameters
        ----------
        max_iter
            With a Gaussian likelihood the number of iterations (1000 if left
            out); with sites the number of cycles (10).
        batch_size
            With a Gaussian likelihood, how many data's terms each iteration
            sums, a random set drawn without replacement and scaled by the
            number of data over `batch_size`; `None` is the full batch.
            Refused with sites: the M-step is full batch.
        sweeps
            With sites, the sweeps of a cycle (8).
        m_step_iterations
            With sites, the L-BFGS-B iterations of an M-step, at most (10).
        method
            `"local"`, the cycles above, or `"vecchia"`: the parameters that
            the M-step moves, and no other, are fitted by L-BFGS-B on the
            *profile* of the global fit's bound (`train_sites`, `method=
            "vecchia"`), each evaluation fitting the sites afresh from the
            last ones and taking the bound's exact gradient, so that the
            objective is the one the sites maximise. `max_iter` is then the
            L-BFGS-B iterations (100 if left out) and `sweeps` the most
            iterations of a site fit (200); `batch_size` and
            `m_step_iterations` are not used. This also fits the kernel of a
            categorical variable, which the cycles do not. The prior's
            ordering and parents are found at the start, with the transform's
            coordinates then, and the call ends with the sites fitted again.
            `training_log` gets the bound at the end. In a second layer the
            parent is held and the child's parameters are trained on the
            profile of its objective (see `train_sites`); several variables
            are one objective where they share a free parameter and
            separate fits where they do not.

        Raises
        ------
        ValueError
            For a `batch_size`, `sweeps` or `m_step_iterations` that the
            likelihood does not use; for `method="vecchia"` on a model of
            several variables one of which has a Gaussian likelihood and no
            censored data (it has no sites).
        NotImplementedError
            For a Student-t likelihood (with the cycles; not with
            `method="vecchia"`, where the kernel is trained and the
            likelihood's own parameters are not).
        """
        if method not in ("local", "vecchia"):
            raise ValueError("method must be 'local' or 'vecchia', got %r"
                             % (method,))
        if method == "vecchia":
            self._global_train_full(max_iter, batch_size, sweeps,
                                    m_step_iterations)
            return
        self._refuse_indicator_training()
        if self.models is not None:
            self._several_train_full(max_iter, batch_size, sweeps,
                                     m_step_iterations)
            return
        if not self._has_sites:
            if sweeps is not None or m_step_iterations is not None:
                raise ValueError("sweeps and m_step_iterations are for a "
                                 "likelihood with sites; a Gaussian one has "
                                 "none")
            self.train(1000 if max_iter is None else max_iter, batch_size)
            return
        if batch_size is not None:
            raise ValueError("the M-step of a likelihood with sites is full "
                             "batch: batch_size must be left out")
        if type(self.likelihoods[0]) is _lk.StudentT:
            raise NotImplementedError(
                "the parameters of a Student-t likelihood are not trained "
                "(negative site precisions leave rule S without its "
                "pseudo-observations): fix them and use `train_sites`")
        for _ in range(self._CYCLES if max_iter is None else int(max_iter)):
            self.train_sites(self._SWEEPS if sweeps is None else sweeps)
            value = self._m_step(self._M_STEP_ITERATIONS
                                 if m_step_iterations is None
                                 else m_step_iterations)
            if value is not None:
                self.training_log.append(value)
            if self.options.verbose:
                print("\rCycle | Objective: %s" % str(value), end="")
        if self.options.verbose:
            print("\n")
        if not self.train_sites(150):
            _warnings.warn(
                "the sites have not converged (largest change %.2e in the "
                "last sweep): the likelihood may be too sharp for the "
                "damped iteration; see `site_log`" % self.site_log[-1])

    def _prediction_inputs(self):
        if not self._has_sites:
            return super()._prediction_inputs()
        if self._deep:
            # the parent's sites, found for each row from this tree
            self._parent_tree = _spatial.cKDTree(
                self.parent_model._transform(self.parent_model._x).numpy())
        if self._global_sites:
            self._global_posterior()
        # the sites, in the place of the values: `_tile_answers` reads them
        return (_tf.stack(self._exact_sites(self._lam, self._eta), axis=-1),
                None, self._field_variance())

    def _tile_answers(self, x_data, safe, present, x_rows, n_here, n_rows,
                      n_sub, valid, n_sim, dim, y_data, noise, variance,
                      jitter, prior):
        if not self._has_sites:
            return super()._tile_answers(
                x_data, safe, present, x_rows, n_here, n_rows, n_sub, valid,
                n_sim, dim, y_data, noise, variance, jitter, prior)
        if self._global_sites:
            return self._global_answers(
                x_data, safe, present, x_rows, n_here, n_rows, n_sub, valid,
                n_sim, variance, jitter)
        sites = _tf.gather(y_data, safe)
        lam_near, eta_near = sites[..., 0], sites[..., 1]
        there = _tf.constant(present)
        x_near = _tf.constant(x_data[safe])
        if self._multi:
            return self._indicator_answers(
                x_data, safe, present, x_rows, n_here, n_rows, n_sub, valid,
                n_sim, dim, variance, jitter, prior, x_near, there,
                lam_near, eta_near)
        if self._deep:
            mean, var = self._deep_tile_moments(
                x_near, there, x_rows, lam_near, eta_near)
            return self._write_answer(
                mean, var, _tf.zeros([n_here * n_rows, 1, 0], _tf.float64),
                n_here, n_rows, n_sub, valid)
        mean, var, weights = _sites.site_moments(
            self._kernel, x_near, lam_near, eta_near, there, x_rows,
            variance, jitter, self._signed)
        if self._signed:
            # a neighbourhood that cannot be factorized has NaN for a
            # factor: its negative precisions are held at the floor, as the
            # fit holds them
            failed = ~_tf.reduce_all(_tf.math.is_finite(mean), axis=-1)
            if _tf.reduce_any(failed):
                _warnings.warn(
                    "a prediction neighbourhood's sites cannot be "
                    "factorized: its negative precisions are held at %g"
                    % _sites.SITE_FLOOR)
                held = _tf.where(failed[:, None], _tf.maximum(
                    lam_near, _sites.SITE_FLOOR), lam_near)
                mean, var, weights = _sites.site_moments(
                    self._kernel, x_near, held, eta_near, there, x_rows,
                    variance, jitter, True)
        if n_sim > 0:
            # realizations by Matheron's rule on the pseudo-observations
            # `eta / lam` of noise `1 / lam`; a negative precision is held at
            # the floor, where it has none
            lam_pos = _tf.maximum(lam_near, _sites.SITE_FLOOR)
            if self._signed:
                if _tf.reduce_any(lam_near < _sites.SITE_FLOOR):
                    _warnings.warn(
                        "the realizations hold the negative site precisions "
                        "of the neighbourhoods at %g" % _sites.SITE_FLOOR)
                weights = _sites.site_moments(
                    self._kernel, x_near, lam_pos, eta_near, there, x_rows,
                    variance, jitter)[2]
            draws = self._tile_realizations(
                x_data, safe, present, x_rows, n_here, n_rows, n_sim, dim,
                variance, prior, weights, eta_near / lam_pos, 1.0 / lam_pos)
            sims = _tf.reshape(draws, [-1, 1, n_sim])
        else:
            sims = _tf.zeros([n_here * n_rows, 1, 0], _tf.float64)
        return self._write_answer(mean, var, sims, n_here, n_rows, n_sub,
                                  valid)

    def _indicator_answers(self, x_data, safe, present, x_rows, n_here,
                           n_rows, n_sub, valid, n_sim, dim, variance,
                           jitter, prior, x_near, there, lam_near, eta_near):
        """`_tile_answers` of an indicator likelihood: each latent from its
        own sites (`lam_near`, `eta_near` `[tiles, n, n_lat]`) over the
        tile's neighbours, and the latents' realizations, each by
        Matheron's rule with a prior draw and noise draws of its own."""
        moments = [_sites.site_moments(
            self._kernel, x_near, lam_near[:, :, l], eta_near[:, :, l],
            there, x_rows, variance, jitter)
            for l in range(self._n_lat)]
        mean = _tf.stack([m[0] for m in moments], axis=-1)
        var = _tf.stack([m[1] for m in moments], axis=-1)
        if n_sim > 0:
            draws = []
            for l, (_, _, weights) in enumerate(moments):
                seed = self.options.seed + self._LATENT_SEED * l
                if l not in self._priors:
                    self._priors[l] = prior if l == 0 else _models._prior_draw(
                        _models._kernel_mixture(self._kernel), dim, n_sim,
                        seed)
                lam_pos = _tf.maximum(lam_near[:, :, l], _sites.SITE_FLOOR)
                draws.append(self._tile_realizations(
                    x_data, safe, present, x_rows, n_here, n_rows, n_sim,
                    dim, variance, self._priors[l], weights,
                    eta_near[:, :, l] / lam_pos, 1.0 / lam_pos, seed))
            sims = _tf.reshape(_tf.stack(draws, axis=2),
                               [-1, self._n_lat, n_sim])
        else:
            sims = _tf.zeros([n_here * n_rows, self._n_lat, 0], _tf.float64)
        return self._write_answer(mean, var, sims, n_here, n_rows, n_sub,
                                  valid)

    def _write_answer(self, mean, var, sims, n_here, n_rows, n_sub, valid):
        """The fields of a block of tiles, from the latent mean and variance
        `[tiles, rows]` (`[tiles, rows, n_lat]`) and the realizations
        `[tiles * rows, n_lat, n_sim]`: the likelihood writes its own, as
        `VGPNetwork` has it."""
        mean = _tf.reshape(mean, [-1, self._n_lat])
        var = _tf.reshape(var, [-1, self._n_lat])
        # a block's rows are averaged by `n_splits`, the number of blocks
        answer = self.likelihoods[0].predict(
            mean, var, sims, var, include_noise=True,
            n_splits=None if n_sub == 1 else n_here * n_rows // n_sub)
        keep = valid.ravel()
        # a one-row answer comes back from the likelihood as a scalar; the
        # shares of a cut-off are a continuous variable's, a category's
        # (`proportions`, `divided`) are written
        return {key: _tf.boolean_mask(
                    _tf.reshape(value, [-1]) if value.shape.rank == 0
                    else value, keep)
                for key, value in answer.items()
                if self._n_lat > 1 and key in ("proportions", "divided")
                or key not in ("proportions", "divided",
                               "dominance_divided")}

    def _deep_tile_moments(self, x_near, there, x_rows, lam_near, eta_near):
        """A second layer's mean and variance `[tiles, rows]` for a block
        of tiles: the rows of a tile share the neighbours `x_near`, and the
        parent's sites are its `2 n` nearest to the tile's centre. Taken a
        chunk of tiles at a time, which bounds the expected kernel's
        arrays."""
        n = int(x_near.shape[1])
        n_sites = min(2 * n, self.parent_model._n_data)
        centre = _np.mean(x_rows.numpy(), axis=1) \
            * self._parent_ratio().numpy()
        found = _neighbours.nearest(
            self._parent_tree.data, centre, n_sites, self._parent_tree)
        chunk = max(1, self._BLOCK // (self._DEEP_COST * (
            int(x_rows.shape[1]) + n) ** 2))
        means, variances = [], []
        for first in range(0, int(x_near.shape[0]), chunk):
            part = slice(first, first + chunk)
            mean, var = self._deep_moments(
                x_rows[part], x_near[part], there[part], lam_near[part],
                eta_near[part], _tf.constant(found[part], _tf.int64))
            means.append(mean)
            variances.append(var)
        return _tf.concat(means, axis=0), _tf.concat(variances, axis=0)

    def predict(self, newdata, n_sim: int = 0, n_near: "int | None" = None,
                tiles: "bool | None" = None):
        """
        Makes a prediction on the specified coordinates.

        It is `NearestGP.predict`, which describes the fields written, the
        tiles and blocks, the search ellipsoid and the realizations; the
        difference is the neighbourhood's size where `n_near` is left out.

        Parameters
        ----------
        newdata
            A spatial points object of compatible dimension. The object's
            variables will be updated.
        n_sim
            The number of realizations to store; none by default.
        n_near
            The size of a row's neighbourhood, at most; the model's
            `n_near_predict` if left out, and at most the number of data.
        tiles
            Whether a regular grid is predicted in tiles; left out, it is
            `True` for a model without a `search` and `False` for one with
            one.

        Notes
        -----
        **A likelihood with sites.** Each row conditions on its `n_near`
        nearest sites as on Gaussian pseudo-observations `eta / lambda` of
        noise `1 / lambda` (`geoml.latent.sites.site_moments`), which gives
        the latent mean and variance (`latent_mean`, `latent_variance`), and
        the likelihood's own `predict` writes the rest, as `VGPNetwork`
        does: the probability, entropy and uncertainty of a Bernoulli, the
        prediction, `dispersion` and `noise_variance` of a continuous
        likelihood, the class probabilities, most likely class, entropy and
        uncertainty of a categorical one (each latent conditioned on its own
        sites), whose prediction is the mean of the realizations, so
        that `n_sim` must be at least 1. The realizations are Matheron's
        rule with the lattice prior draw and one noise draw per datum
        scaled by `1 / lambda`, over the neighbouring sites, as
        `NearestGP`'s are; the variable's realizations are the likelihood's
        reading of them (probabilities for a Bernoulli). Tiles, blocks and
        the search ellipsoid are the shared code's. A continuous variable's
        cut-off shares (`proportions`) are not written.
        """
        if self.models is not None:
            for member in self.models:
                member.predict(newdata, n_sim, n_near, tiles)
            return
        if self._deep:
            if n_sim:
                raise NotImplementedError(
                    "realizations through layers are not built: a "
                    "two-layer model predicts with n_sim=0 (step V3 of "
                    "docs/subset-conditioning.md)")
            if tiles:
                raise NotImplementedError(
                    "a two-layer model has a neighbourhood for each row (or "
                    "block): tiles are not built for it")
            tiles = False
        # the global fit's posterior is read row by row, never in tiles
        if self._global_sites:
            tiles = False
        # the prior draws of the categories after the first, made once a call
        self._priors = {}
        if self._has_sites and n_sim == 0 and self.likelihoods[0].warped:
            raise ValueError(
                "a %s likelihood predicts from realizations: n_sim must be "
                "at least 1" % type(self.likelihoods[0]).__name__)
        super().predict(newdata, n_sim, n_near, tiles)


class CoregionalGP(_models._NearestConditioning, _models._GPModel):
    """
    Several continuous variables that share latent fields, each location
    conditioned on the data nearest it.

    The linear model of coregionalization with Gaussian noise: variable `p`
    is its warping of `sum_l w[p, l] g_l` plus noise, the `g_l` independent
    fields of unit variance with a kernel and ranges of their own and `w` a
    learned weight matrix (`geoml.latent.sites.SiteMixing`). The model is
    still conjugate, so there are no sites: a row is cokriged on its
    *neighbourhood*, the `n_near` nearest rows that carry a value of any
    variable, with all the values of all the variables those rows carry, and
    the kernels, ranges, weights, noises and warpings are trained on the
    nearest-neighbour (Vecchia 1988) likelihood in which each row's values
    are given jointly after its earlier neighbours'. A row need not carry
    every variable. Built as `SiteVGP` is, and of the same shared code
    (`models._NearestConditioning`: tiles, blocks, search ellipsoid,
    realizations). Design record: `docs/subset-conditioning.md`.

    ```python
    root = geoml.latent.sites.SiteInput(data, transform)
    g1 = geoml.latent.sites.SiteGP(root, kernel=geoml.kernels.Matern32())
    g2 = geoml.latent.sites.SiteGP(root, kernel=geoml.kernels.Matern32())
    mixing = geoml.latent.sites.SiteMixing(g1, g2, size=3)
    model = geoml.site_models.CoregionalGP(
        data, {"A": geoml.likelihood.Gaussian(),
               "B": geoml.likelihood.Gaussian(),
               "C": geoml.likelihood.Gaussian()}, mixing)
    ```

    Parameters
    ----------
    data
        A `PointData` object. Each variable's rows with no value (and its
        censored ones, with a warning) are left out of that variable.
    variables
        The names of the variables, a list, or a mapping from each name to
        its likelihood (then `likelihoods` is left out).
    likelihoods
        One `Gaussian` of one component for each variable, in order, each
        with its own warping and noise. Any other likelihood is not built.
    latent_network
        The `SiteMixing` leaf, of as many outputs as there are variables.
    options
        Only `verbose`, `jitter`, `prediction_batch_size` and `seed` are
        read. Realizations take the seed `options.seed + l` for latent `l`'s
        prior draw and `options.seed + p` for variable `p`'s noise draws,
        as `SiteVGP`'s independent variables take them.
    n_near, n_near_predict
        The neighbourhood's size in rows, to train and to predict. The
        cokriging system has `M n_near` entries, so a cost of
        `O((M n_near)^3)` a row. A row whose neighbourhood carries no value
        of variable `p` is predicted at the prior for `p`; `unconditioned`
        flags only rows with no data of any variable at all.
    search
        A `SearchEllipsoid`, as in `SiteVGP`.

    Raises
    ------
    NotImplementedError
        For a likelihood that is not a `Gaussian` of one component.
    ValueError
        For a leaf that is not a `SiteMixing` of as many outputs as
        variables, a kernel that is not a function of the distance alone,
        or a variable with fewer than two values.
    """
    def __init__(self, data: "_data.PointData",
                 variables: "Sequence[str] | dict",
                 likelihoods: "Sequence[_lk.Gaussian] | None" = None,
                 latent_network: "_sites.SiteMixing | None" = None,
                 options: "_models.GPOptions | None" = None,
                 n_near: int = 64, n_near_predict: int = 128,
                 search: "_neighbours.SearchEllipsoid | None" = None):
        self._check_neighbours(n_near, search)
        if int(n_near_predict) != n_near_predict or n_near_predict < 1:
            raise ValueError("n_near_predict must be an integer of at least "
                             "1, got %r" % (n_near_predict,))
        if isinstance(variables, dict):
            if likelihoods is not None:
                raise ValueError(
                    "the likelihoods were given twice: once beside each "
                    "variable and once as `likelihoods`; give one or the "
                    "other")
            names, likelihoods = list(variables.keys()), \
                list(variables.values())
        else:
            names = [variables] if isinstance(variables, str) \
                else list(variables)
            if likelihoods is None:
                raise ValueError(
                    "no likelihoods: pass one per variable, or name each "
                    "beside its variable as `variables={name: likelihood}`")
            likelihoods = [likelihoods] \
                if isinstance(likelihoods, _lk._Likelihood) \
                else list(likelihoods)
        if len(names) != len(likelihoods):
            raise ValueError(
                "%d variable(s) but %d likelihood(s); each variable takes "
                "exactly one" % (len(names), len(likelihoods)))
        if len(set(names)) != len(names):
            raise ValueError("a variable is named twice")
        for name, likelihood in zip(names, likelihoods):
            if type(likelihood) is not _lk.Gaussian or likelihood.size != 1:
                raise NotImplementedError(
                    "CoregionalGP takes a Gaussian likelihood of one "
                    "component for each variable: the model is conjugate "
                    "only then, and a likelihood that is not Gaussian on "
                    "mixed outputs needs sites that are joint across the "
                    "variables, which are not built; %r has %s of size %d"
                    % (name, type(likelihood).__name__, likelihood.size))
            if likelihood.sharpness != 1 \
                    or getattr(likelihood, "nugget_range", None) is not None:
                raise ValueError("CoregionalGP reads a likelihood without a "
                                 "`sharpness` or a `nugget`")
        if not isinstance(latent_network, _sites.SiteMixing):
            raise ValueError(
                "latent_network must be the tree's leaf, a SiteMixing; got "
                "%s" % ("nothing" if latent_network is None
                        else type(latent_network).__name__))
        if latent_network.size != len(names):
            raise ValueError(
                "the leaf has %d outputs and there are %d variables: one "
                "output each" % (latent_network.size, len(names)))
        for node in latent_network.parents:
            if not isinstance(node.kernel, self._KERNELS):
                raise ValueError(
                    "CoregionalGP takes kernels of %s, functions of the "
                    "distance alone; got %s" % (
                        ", ".join(k.__name__ for k in self._KERNELS),
                        type(node.kernel).__name__))
        if isinstance(data, _data.GaussianData):
            raise ValueError("CoregionalGP reads the coordinates alone, and "
                             "the data's locations are uncertain")
        if data.get_batched_support([0] if data.n_data else []) is not None:
            raise ValueError("CoregionalGP models points, and the data carry "
                             "a support")
        raw, keeps = [], []
        for name in names:
            if name not in data.variables:
                raise ValueError("%r is not a variable of the data" % name)
            variable = data.variables[name]
            if not isinstance(variable, _data.ContinuousVariable):
                raise ValueError(
                    "CoregionalGP models continuous variables, %r is a %s"
                    % (name, type(variable).__name__))
            y, has_value = variable.get_measurements()
            keep = (has_value[:, 0] == 1.0) \
                & (_models._censoring_codes(variable)[:, 0] == 0)
            if (has_value[:, 0] == 1.0).sum() > keep.sum():
                _warnings.warn("CoregionalGP leaves out the %d censored "
                               "data of %r" % (
                                   (has_value[:, 0] == 1.0).sum()
                                   - keep.sum(), name))
            if keep.sum() < 2:
                raise ValueError("CoregionalGP needs at least 2 data with a "
                                 "value of %r, got %d" % (name, keep.sum()))
            raw.append(y[:, 0])
            keeps.append(keep)

        super().__init__(options=options)

        self.data = data
        self.variables = list(names)
        self.likelihoods = list(likelihoods)
        self.leaves = [latent_network]
        self.latent_network = latent_network
        self.n_near = int(n_near)
        self.n_near_predict = int(n_near_predict)
        self._register(latent_network)
        for likelihood in self.likelihoods:
            self._register(likelihood)
        stored = data.metadata.get("declustering")
        for variable, likelihood, y, keep in zip(
                names, self.likelihoods, raw, keeps):
            likelihood._bind(data.variables[variable])
            likelihood.initialize(
                y[keep, None], weights=None if stored is None
                else _np.asarray(stored.values, dtype=float).ravel()[keep])

        self.training_log = []
        self.optimizer = _tf.keras.optimizers.Adam(
            _tf.keras.optimizers.schedules.ExponentialDecay(1e-2, 1, 0.999),
            amsgrad=True
        )

        # the rows that carry a value of some variable, and which values
        # they carry; where a variable has none the value is a placeholder
        # that the mask hides
        rows = _np.any(keeps, axis=0)
        there = _np.stack(keeps, axis=1)[rows]
        values = _np.stack([_np.where(k, y, _np.median(y[k]))
                            for y, k in zip(raw, keeps)], axis=1)[rows]
        self._kernel = [node.kernel for node in latent_network.parents]
        self._n_data = int(rows.sum())
        self._x = _tf.constant(data.coordinates[rows, :], _tf.float64)
        self._y = _tf.constant(values, _tf.float64)
        self._there = _tf.constant(there, _tf.float64)
        # an array of M outputs makes arrays M^2 as large as one variable's
        self._BLOCK = max(1, type(self)._BLOCK // len(names) ** 2)
        self._build_neighbourhoods(search)

    def __repr__(self):
        s = "Coregional Gaussian process model of %d variables\n\n" \
            % len(self.variables)
        s += "Variables: %s\n" % ", ".join(self.variables)
        s += "Neighbourhood: %d rows to train, %d to predict\n" % (
            self.n_near, self.n_near_predict)
        if self.search is not None:
            s += "Search: %r\n" % (self.search,)
        s += "\nLatent layer:\n" + str(self.leaves[0])
        for name, likelihood in zip(self.variables, self.likelihoods):
            s += "\nLikelihood of %s:\n%s" % (name, likelihood)
        return s

    def set_learning_rate(self, rate):
        self.optimizer = _tf.keras.optimizers.Adam(
            _tf.keras.optimizers.schedules.ExponentialDecay(rate, 1, 0.999),
            amsgrad=True
        )

    def _transform(self, x):
        return self.leaves[0].in_ranges(x)

    def _noise(self):
        """The noise variances of the variables, `[M]`."""
        return _tf.stack([lik.parameters["noise"].get_value()[0, 0, 0]
                          for lik in self.likelihoods])

    def _predict_neighbours(self):
        return self.n_near_predict

    def _warped(self):
        """The values on the latent scale `[n, M]` and the log-derivative
        of each variable's warping `[n, M]`, as the warpings are now."""
        values, derivatives = [], []
        for m, likelihood in enumerate(self.likelihoods):
            likelihood.warping.refresh()
            z, log_derivative = likelihood.warping.forward(
                self._y[:, m:m + 1])
            values.append(z[:, 0])
            derivatives.append(_tf.reshape(log_derivative, [-1]))
        return _tf.stack(values, axis=1), _tf.stack(derivatives, axis=1)

    @_tf.function
    def _log_likelihood(self, rows, jitter):
        """Sum over the rows of `log p(z_i | z_G(i))` plus the warpings'
        log-derivatives, times the number of rows over those summed; the
        values of a row are given jointly and the missing ones left out."""
        earlier = _tf.gather(self._earlier, rows)
        present = earlier < self._n_data
        safe = _tf.where(present, earlier, 0)
        width = int(self._earlier.shape[1])
        node = self.leaves[0]
        z, log_derivative = self._warped()
        x_near = _tf.reshape(
            self._transform(_tf.reshape(_tf.gather(self._x, safe),
                                        [-1, self._x.shape[1]])),
            [_tf.size(rows), width, -1])
        there = _tf.gather(self._there, rows)
        taken = _tf.gather(self._there, safe) \
            * _tf.cast(present, _tf.float64)[:, :, None]
        terms = _nearest.mixed_log_density(
            self._kernel, node.scales(),
            node.parameters["weights"].get_value(), x_near,
            _tf.gather(z, safe), taken, self._noise(),
            self._transform(_tf.gather(self._x, rows)),
            _tf.gather(z, rows), there, jitter)
        total = _tf.reduce_sum(terms + _tf.reduce_sum(
            _tf.gather(log_derivative, rows) * there, axis=1))
        return total * (self._n_data / _tf.cast(_tf.size(rows), _tf.float64))

    def train_full(self, max_iter: "int | None" = None,
                   batch_size: "int | None" = None):
        """
        Model training: `NearestGP.train` on the joint nearest-neighbour
        likelihood. Adam on its negative over the transform's, kernels',
        ranges', weights', warpings' and noises' parameters together; a
        call continues where the last stopped and appends to
        `training_log`. The ordering and neighbourhoods are those of the
        rows, found at the start of the call.

        A full batch builds arrays `M^2 L` times those of one variable
        (`M` variables, `L` latents) for every row at once: for many rows
        give `batch_size`.

        Parameters
        ----------
        max_iter
            The number of iterations, 1000 if left out.
        batch_size
            How many rows' terms each iteration sums, drawn without
            replacement and scaled by the number of rows over `batch_size`;
            `None` is the full batch.
        """
        self.train(1000 if max_iter is None else max_iter, batch_size)

    # ------------------------------------------------------------------ #
    # prediction: what the shared `predict` asks of a model
    # ------------------------------------------------------------------ #
    def _prediction_inputs(self):
        z, _ = self._warped()
        node = self.leaves[0]
        return ((z, self._there, node.scales(),
                 node.parameters["weights"].get_value()), self._noise(),
                None)

    def _realization_mixture(self):
        return [_models._kernel_mixture(kernel) for kernel in self._kernel]

    def _prior_draw(self, mixture, dim, n_sim):
        return [_models._prior_draw(m, dim, n_sim, self.options.seed + l)
                for l, m in enumerate(mixture)]

    def _declare_outputs(self, newdata, n_sim):
        for name in self.variables:
            if name not in newdata.variables.keys():
                self.data.variables[name].copy_to(newdata)
            newdata.variables[name].allocate_simulations(n_sim)

    def _store_outputs(self, newdata, rows, output):
        for name in self.variables:
            newdata.variables[name].update(
                rows, unconditioned=output["unconditioned"], **output[name])

    def _tile_realizations(self, x_data, safe, present, x_rows, n_here,
                           n_rows, n_sim, dim, prior, kriging, z_near, taken,
                           noise, scales, weights):
        """The realizations `[tiles, rows, M, n_sim]` of the outputs by
        Matheron's rule (`geoml.latent.nearest.mixed_draws`): one prior draw
        of every latent, mixed, and one noise draw per datum and variable,
        shared by every row that uses them."""
        used, back = _np.unique(safe, return_inverse=True)
        back = back.reshape(safe.shape)
        x_rows_flat = _tf.reshape(x_rows, [-1, dim])
        one = _tf.constant(1.0, _tf.float64)
        near = _tf.stack([_models._prior_at(
            _tf.constant(x_data[used]) * s, draw, one)
            for s, draw in zip(_tf.unstack(scales), prior)])
        rows = _tf.stack([_models._prior_at(x_rows_flat * s, draw, one)
                          for s, draw in zip(_tf.unstack(scales), prior)])
        prior_used = _tf.einsum("pl,lus->ups", weights, near)
        prior_rows = _tf.reshape(
            _tf.einsum("pl,lrs->rps", weights, rows),
            [n_here, n_rows, weights.shape[0], n_sim])
        normals_used = _tf.stack([_network._location_normals(
            _tf.constant(used[:, None], _tf.float64), n_sim,
            [self.options.seed + m, 3], _models._NOISE_KEY)
            for m in range(len(self.variables))], axis=1)
        return _nearest.mixed_draws(
            kriging, z_near, taken, noise, prior_rows,
            _tf.gather(prior_used, back), _tf.gather(normals_used, back))

    def _tile_answers(self, x_data, safe, present, x_rows, n_here, n_rows,
                      n_sub, valid, n_sim, dim, y_data, noise, variance,
                      jitter, prior):
        """The fields `predict` writes for a block of tiles, for each
        variable, as `{name: mapping for update}`: what
        `_NearestConditioning._tile_answers` writes for one variable, from
        the cokriging of all of them."""
        z, there, scales, weights = y_data
        z_near = _tf.gather(z, safe)
        taken = _tf.gather(there, safe) \
            * _tf.constant(present, _tf.float64)[:, :, None]
        mean, var, kriging = _nearest.mixed_moments(
            self._kernel, scales, weights, _tf.constant(x_data[safe]),
            z_near, taken, noise, x_rows, jitter)
        if n_sim > 0:
            draws = self._tile_realizations(
                x_data, safe, present, x_rows, n_here, n_rows, n_sim, dim,
                prior, kriging, z_near, taken, noise, scales, weights)

        def by_location(x):
            x = _tf.reshape(x, [n_here * n_rows // n_sub, n_sub, -1])
            return _tf.boolean_mask(x, valid.ravel())

        output = {}
        for m, (name, likelihood) in enumerate(
                zip(self.variables, self.likelihoods)):
            warping = likelihood.warping
            mean_flat = _tf.reshape(mean[:, :, m], [-1])
            var_flat = _tf.reshape(var[:, :, m], [-1])
            total_flat = var_flat + noise[m]
            average = _models._integrate_back(
                warping, mean_flat[:, None], _tf.sqrt(total_flat)[:, None],
                _lk._ROOTS_64, _lk._WEIGHTS_64)[0][:, 0]
            if n_sim == 0:
                spread = _models._noise_variance(
                    warping, mean_flat, _tf.sqrt(var_flat),
                    _tf.sqrt(noise[m]))
            else:
                sims, spread = _models._integrate_back(
                    warping, _tf.reshape(draws[:, :, m, :], [-1, n_sim]),
                    _tf.sqrt(noise[m]), _lk._ROOTS_8, _lk._WEIGHTS_8)
                spread = _tf.reduce_mean(spread, axis=1)
            fields = {
                "mean": _tf.reduce_mean(by_location(mean_flat),
                                        axis=1)[:, 0],
                "variance": _tf.reduce_mean(by_location(total_flat),
                                            axis=1)[:, 0],
                "average_sim": _tf.reduce_mean(by_location(average),
                                               axis=1)[:, 0],
                "noise_variance": _tf.reduce_mean(by_location(spread),
                                                  axis=1)[:, 0]}
            if n_sim > 0:
                within = by_location(sims)
                fields["simulations"] = _tf.reduce_mean(within, axis=1)
            if n_sub > 1:
                fields["dispersion"] = _tf.reduce_mean(
                    _tf.math.reduce_variance(within, axis=1), axis=1) \
                    if n_sim > 0 else _tf.fill(
                        [int(_np.sum(valid))],
                        _tf.constant(_np.nan, _tf.float64))
            output[name] = fields
        return output
