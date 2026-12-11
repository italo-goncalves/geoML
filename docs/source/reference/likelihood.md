# geoml.likelihood

`CensoredSimplex` is the likelihood for a `MassFractionVariable`: a zero
part scores the probability of its latent value lying below the point
where the part vanishes, and a part not assayed is integrated over every
value it could take. Its bound is a density on a different measure for
each pattern of zeros, so compare it with another likelihood by held-out
scores, never by the bound.

A continuous likelihood scores a censored measurement -- a variable's
`censoring` code -1 below the number held, +1 above it -- by the
probability of its side, wherever its warping keeps the columns apart.
Where the warping mixes them, `VGPNetwork.train_sem` completes those
entries, and the components not assayed, by stochastic EM; each
likelihood's catalogue entry says when (`train_sem`). With links that mix
the parts, `CensoredSimplex` trains only that way.

`CategoryMapIndicator` (experimental) reads categories off latent fields
through a category map, a rule built from a contact graph so that a
realization changes category only across a contact the graph allows. The
map is usually `ContactGraph.category_map()`; see
{doc}`../internals/category-maps`.

```{eval-rst}
.. automodule:: geoml.likelihood
   :members: Gaussian, CensoredSimplex, Laplace, Gamma, StudentT,
             EpsilonInsensitive, Huber, Mixture, LikelihoodMixture, MultivariateGaussian, MultivariateLaplace,
             MultivariateEpsilonInsensitive, MultivariateHuber, Bernoulli,
             CategoricalGaussianIndicator, CategoryMapIndicator,
             GradientIndicator
   :show-inheritance:
```
