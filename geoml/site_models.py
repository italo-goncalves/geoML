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

__all__ = ["SiteVGP"]

from collections.abc import Sequence

import warnings as _warnings

import numpy as _np
import tensorflow as _tf

import geoml.data as _data
import geoml.latent.sites as _sites
import geoml.likelihood as _lk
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

    Only the Gaussian likelihood is accepted, and then there are no sites:
    the model is `NearestGP` in the form `VGPNetwork` is built, with the
    likelihood's warping and noise, and its training objective, `predict`,
    tiles, blocks, search ellipsoid and realizations are `NearestGP`'s
    (`NearestGP.predict` describes them). The field has variance one; the
    scale of the data is the warping's and the noise's.

    Parameters
    ----------
    data
        A `PointData` object from the `data` module. Rows with no value of
        the variable, or a censored one, are left out.
    variables
        The name of the variable to model, or a mapping from it to its
        likelihood, in which case `likelihoods` is left out. One variable.
    likelihoods
        The variable's `geoml.likelihood.Gaussian` (with its warping), alone
        or in a list of one; a `ZScore` warping if the likelihood was made
        with none.
    latent_network
        The tree's leaf, a `geoml.latent.sites.SiteGP`, of a kernel that is
        a function of the distance alone: `Exponential`, `Matern32`,
        `Matern52`, `Gaussian`, `RationalQuadratic`, `Spherical` or `Cubic`.
        The Gaussian kernel is not served by neighbourhoods.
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
        The tree's output nodes: the one `SiteGP`.
    latent_network
        The single leaf.
    training_log : list of float
        The nearest-neighbour log likelihood at each training step.

    Raises
    ------
    NotImplementedError
        At construction, for a likelihood other than `Gaussian`, a likelihood
        of more than one component, several variables, or a node of more
        than one latent variable: the later steps of the design record.
    ValueError
        For a variable that is not continuous or fewer than two data with a
        value, data with a support or uncertain locations, directional data,
        a kernel that is not supported, a likelihood with a `nugget` or a
        `sharpness`, `n_near` or `n_near_predict` below 1, or a `search` that
        does not fit the data's dimension or wants more data than
        `n_near`.

    Notes
    -----
    Costs are `NearestGP`'s: a step of `train_full` is `O(N n_near^3)`, and a
    prediction row `O(n_near_predict^3)` and `O(log N)` to find its
    neighbourhood. The data are read when the model is built, so the model
    cannot be cross-validated or refitted on other data (`cross_validate`
    and `open(path, data=...)` are for `VGPNetwork`).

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
            raise ValueError("SiteVGP does not take directional data")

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
        if len(names) != 1:
            raise NotImplementedError(
                "SiteVGP models one variable until step V2 of "
                "docs/subset-conditioning.md, got %d" % len(names))
        variable, likelihood = names[0], likelihoods[0]
        if type(likelihood) is not _lk.Gaussian or likelihood.size != 1:
            raise NotImplementedError(
                "SiteVGP takes a Gaussian likelihood of one component, got "
                "%s of size %d: sites for the others are step V2 of "
                "docs/subset-conditioning.md"
                % (type(likelihood).__name__, likelihood.size))
        if likelihood.sharpness != 1 or likelihood.nugget_range is not None:
            raise ValueError("SiteVGP reads a Gaussian likelihood without a "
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

        if variable not in data.variables:
            raise ValueError("%r is not a variable of the data" % variable)
        if not isinstance(data.variables[variable], _data.ContinuousVariable):
            raise ValueError("SiteVGP models a continuous variable, %r is "
                             "a %s" % (variable,
                                       type(data.variables[variable]).__name__))
        if isinstance(data, _data.GaussianData):
            raise ValueError("SiteVGP reads the coordinates alone, and the "
                             "data's locations are uncertain")
        if data.get_batched_support([0] if data.n_data else []) is not None:
            raise ValueError("SiteVGP models points, and the data carry a "
                             "support")
        y, has_value = data.variables[variable].get_measurements()
        keep = (has_value[:, 0] == 1.0) \
            & (_models._censoring_codes(data.variables[variable])[:, 0] == 0)
        if (has_value[:, 0] == 1.0).sum() > keep.sum():
            _warnings.warn("SiteVGP leaves out the %d censored data of %r"
                           % ((has_value[:, 0] == 1.0).sum() - keep.sum(),
                              variable))
        if keep.sum() < 2:
            raise ValueError("SiteVGP needs at least 2 data with a value of "
                             "%r, got %d" % (variable, keep.sum()))

        super().__init__(options=options)

        self.data = data
        self.variable = variable
        self.variables = [variable]
        self.likelihoods = [likelihood]
        self.leaves = [latent_network]
        self.n_near = int(n_near)
        self.n_near_predict = int(n_near_predict)
        self._register(latent_network)
        # the likelihoods are registered after the tree, as in `VGPNetwork`:
        # a save stores the parameters by position
        self._register(likelihood)
        self.warping = likelihood.warping

        likelihood._bind(data.variables[variable])
        stored = data.metadata.get("declustering")
        likelihood.initialize(
            y[keep], weights=None if stored is None
            else _np.asarray(stored.values, dtype=float).ravel()[keep])

        self.training_log = []
        self.optimizer = _tf.keras.optimizers.Adam(
            _tf.keras.optimizers.schedules.ExponentialDecay(1e-2, 1, 0.999),
            amsgrad=True
        )

        self._kernel = latent_network.kernel
        self._n_data = int(keep.sum())
        self._x = _tf.constant(data.coordinates[keep, :], _tf.float64)
        self._y = _tf.constant(y[keep], _tf.float64)
        self._build_neighbourhoods(search)

    def __repr__(self):
        s = "Site Gaussian process model\n\n"
        s += "Variable: %s (%s)\n" % (
            self.variable, type(self.likelihoods[0]).__name__)
        s += "Neighbourhood: %d data to train, %d to predict\n" % (
            self.n_near, self.n_near_predict)
        if self.search is not None:
            s += "Search: %r\n" % (self.search,)
        s += "\nLatent layer:\n"
        s += str(self.leaves[0])
        s += "\nLikelihood:\n"
        s += str(self.likelihoods[0])
        return s

    @property
    def latent_network(self):
        """The tree's single leaf."""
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
            The radius, in ranges.
        """
        return _sites.neighbour_radius(
            self._transform(self._x).numpy(),
            self.n_near if n_near is None else n_near)

    def train_full(self, max_iter: int = 1000,
                   batch_size: "int | None" = None):
        """
        Model training, by the nearest-neighbour likelihood: `NearestGP.train`.

        Adam on the negative log likelihood of the nearest-neighbour
        (Vecchia 1988) form, each datum given its `n_near` nearest earlier
        data in a coarse-to-fine ordering, over the transform's, kernel's,
        ranges', warping's and noise's parameters together. A call continues
        where the last stopped and appends to `training_log`. The ordering
        and the neighbourhoods are found at the start of the call.

        Parameters
        ----------
        max_iter
            The number of iterations to train.
        batch_size
            How many data's terms each iteration sums, a random set drawn
            without replacement and scaled by the number of data over
            `batch_size`; `None` is the full batch.
        """
        self.train(max_iter, batch_size)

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
        """
        super().predict(newdata, n_sim, n_near, tiles)
