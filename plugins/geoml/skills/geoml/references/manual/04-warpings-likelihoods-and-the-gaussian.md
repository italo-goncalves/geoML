# 4. Warpings, likelihoods, and where the Gaussian sits

"Grades are not Gaussian" is true and beside the point. In this package
the Gaussian assumption lives in exactly one place, the **latent field**
$f(\mathbf{x})$, and the data reaches it through two adapters that are
part of the model and trained with it. A **warping** reshapes the
variable's distribution, and a **likelihood** describes how a measurement
scatters around the ground. This chapter is about both, and about the
doctrine that falls out of keeping them separate: a prediction and an
assay are different kinds of number.

## 4.1 Warpings: normal scores, made trainable

The normal score transform is standard practice. Rank the data, map it to
Gaussian quantiles, model, back-transform. A warping is the same idea as a
*parametric, trainable, invertible* function $g$, with the model working
on $g^{-1}(z)$ and every prediction returned through $g$. Because it is
part of the model, its parameters are fitted by the same ELBO, and because
it is a function rather than a rank table, it extrapolates beyond the
data's range in a controlled way. That is where the rank version is
weakest.

Warpings chain, and the chain is read data-side first:

- `Log`, `Softplus` for positivity: grades, thicknesses.
- `Scale` divides by the data's range, so what follows starts on
  well-behaved numbers instead of on assay units.
- `ZScore` centres and scales. `ZScore(size, robust=True)` initializes on
  winsorized data, so that one gross outlier cannot set the scale.
- `BoxCox` and `YeoJohnson` are power links with a trainable exponent,
  the logarithm at one end and the identity at the other: Box-Cox for a
  positive grade, whose inverse returns zero for whatever lies below where
  a zero lands and so can never go negative, Yeo-Johnson for a column
  that crosses zero. `Arcsinh` is the zero-tolerant logarithm, and
  `SinhArcsinh` sets skewness and tail weight on a standardized column.
  All four start where the data are most Gaussian and train from there.
  Box-Cox adds a `shift` before the power so that a zero has a logarithm,
  and where the data hold zeros it wants the order of their smallest
  positive value. At the default, a millionth, a zero sits so far down
  the logarithm that the zeros alone bend the exponent; chapter 13 shows
  what that did to Walker Lake.
- `Spline` is a monotone spline for whatever asymmetry a parametric link
  leaves. It was the trainable heart of every chain in earlier releases; the
  links were measured to replace it on Walker Lake and Jura alike, with
  exact inverses and tamer tails, so it is now the optional refinement
  behind one.
- `PCA`, `RobustPCA` and `Rotation` are the multivariate links, which
  decorrelate the columns so the latent fields can be modelled
  independently.
- `CenteredLogRatio` handles compositions, off the simplex and back.

A chain that returns only positive values is the everyday case, and it is
worth spelling out once:

```
data  ->  BoxCox  ->  ZScore  ->  latent field
```

Read backwards, the field is un-standardized and goes through the
inverse power, which returns a zero grade for anything the latent field
puts below where a zero lands and cannot be negative anywhere. No
realization can come back negative, which is exactly the defect chapter 2
left open, and the exponent that decides how hard the tail is pulled in
is trained with the model rather than chosen. Chapters 11 and 15 use this
chain as their default.

One distinction the package tracks carefully: a warping is
**elementwise** if each output component depends on its own input alone
(`Softplus`, `BoxCox`, `Spline`), and *mixing* if not (`PCA`, `Rotation`,
`CenteredLogRatio`). The flag decides how the noise integrals below are
computed, a cheap per-component quadrature for elementwise chains and a
genuinely multivariate rule for mixing ones. Every warping's declaration
is checked against a numerical Jacobian in the test suite, because a false
claim would make the model integrate the wrong thing.

## 4.2 Likelihoods: what the nugget really is

The likelihood is the measurement model, and the familiar choices line up
with familiar estimators:

- `Gaussian` gives squared error, the classical choice, and the one that
  recovers kriging exactly.
- `Laplace` and `Huber` are the absolute-error flavours, where heavy tails
  survive without dragging the fit.
- `EpsilonInsensitive` is the GP analogue of support-vector regression:
  errors smaller than $\epsilon$ cost nothing, which is a natural reading
  of assay precision.
- `Mixture` models the noise as several scales of one family sharing the
  same latent location, classically a narrow component for genuine
  readings and a wide one for bad ones. A heavy tail merely *survives* an
  outlier, while a mixture **names it**: `responsibilities` reports, per
  sample, how likely each component is to have produced that reading. Its
  docstring carries the options, and `ZScore(robust=True)` is the warping
  to lead it with.

The nugget of chapter 2 is now visible for what it is: the `noise`
parameter of the likelihood, measurement error plus sub-resolution
variability, sitting on the latent scale and *outside* the ground.

**Two things share that one number.** The measurement error is the
laboratory's, the same for a short core as for a long one; the nugget is
ground that varies over distances shorter than any sample, and averages
away as the sample grows. On samples of one size nothing can tell them
apart, and every model before 0.11.0 held them as one `noise`. A
continuous likelihood can now carry them apart: `nugget` (a latent
variance) and `nugget_range` (how far its field reaches) declare the
nugget, which trains only where the data hold samples of more than one
size (section 8.4), and is held at its start, with a warning, where they
do not. Declared, the nugget belongs to the ground: it goes into the
predicted value and a block's `dispersion`, and `noise_variance` is the
measurement error alone.

**A value below detection is a limit, not a number.** A variable can carry
a `censoring` column beside its measurements: -1 where the laboratory
reported only that the value lies below the number held (`<0.01`), +1
above it, 0 at a measurement. Nothing is substituted. Where the warping
works on each column alone, which covers every single grade, the likelihood
scores a censored entry by the probability of its side of the limit and a
component left unassayed by nothing at all: the exact route, as cheap as
ordinary training. A warping that mixes the columns, a `PCA` or a
`RobustPCA` in a vector chain, cannot score either, and
`VGPNetwork.train_sem` trains it instead by stochastic EM. Each cycle
draws the unseen entries from the model as it stands, then trains on the
completed rows, and the data's own numbers are put back at the end.
`CensoredSimplex`, the likelihood for mass fractions with zeros and parts
not assayed, does the same at the latent row behind each composition, and
with links that mix the parts it trains only that way. Substituting half
the limit was measured against the exact route on Walker Lake, half the
samples censored: it costs a tenth of the CRPS and biases the mean
upwards; dropping the censored samples costs double.

## 4.3 The doctrine: noise is integrated out, never drawn

What should a prediction report? This package's answer, everywhere and
without exception, is the **ground**: the value left once the measurement
scatter is averaged over,

$$
h(\mathbf{x}) = \mathbb{E}_\epsilon\left[\,g(f(\mathbf{x}) +
\epsilon)\,\right],
$$

computed by quadrature rather than by simulating noise. Three consequences
follow, each easy to trip over coming from classical simulation practice.

1. **The correction is deterministic and one-directional.** On a skewed
   variable $g$ is convex, so by Jensen's inequality leaving the noise out
   biases every value low. Turning `include_noise` off is not a neutral
   simplification, it is a different and usually wrong answer.
2. **Simulated realizations are of the ground too.** They carry the
   model's uncertainty, not the assay scatter, which is why comparing them
   directly to held-out assays is a category error.
3. **When an assay is the question, ask for a measurement.**
   `predict_measurements` returns the predictive distribution of a
   *sample*, the same computation stopped one step earlier, and it is what
   every honest comparison against data uses. Chapter 13 is built on it.

Three variances, three questions, one table worth memorizing:

| column | question it answers |
|---|---|
| `latent_variance` | how sure is the model about the ground here? |
| `dispersion` | how much does the ground vary *inside* this block? (chapter 8) |
| `noise_variance` | how far would an assay of this value scatter? |

## 4.4 Seeing the doctrine on Walker Lake

The model is chapter 3's, with a positivity chain in place of the plain
`ZScore`. The inducing points are the same grid of experts, so the only
thing that changed between the two chapters is the warping.

```python
import geoml
import numpy as np

geoml.set_seed(1234)
walker, walker_grid = geoml.datasets.walker()

# a power link for positivity and skew at once, its exponent trained and
# its shift one, the order of the smallest grade, for the zeros; then
# centring
warping = geoml.warping.ChainedWarping(
    geoml.warping.BoxCox(1, shift=1.0),
    geoml.warping.ZScore(1))

experts = geoml.data.inducing.grid_experts(walker_grid, 10.0, block=8)

root = geoml.latent.BasicInput(
    experts,
    transform=geoml.transform.Isotropic(50))

gp = geoml.latent.BasicGP(
    root,
    size=1,
    kernel=geoml.kernels.Exponential())

model = geoml.models.VGPNetwork(
    walker, "V",
    geoml.likelihood.Gaussian(warping),
    gp,
    options=geoml.models.GPOptions(verbose=False))

model.train_full(max_iter=250)
```

First consequence, the Jensen shift. The same locations predicted with
and without the noise integral:

```python
subset = geoml.data.PointData.from_array(
    np.asarray(walker_grid.coordinates)[::50])

model.predict(subset, n_sim=20, include_noise=True)
with_noise = subset.values("V/prediction").copy()

model.predict(subset, n_sim=20, include_noise=False)
without = subset.values("V/prediction")

print("mean shift:", round(float(np.mean(with_noise - without)), 2))
```

The shift is positive. The integrated prediction sits above the naive
back-transform, exactly as Jensen says it must on a convex $g$, and it is
not small on a variable this skewed.

Second consequence, ground versus measurement. The stored simulations
against the measurement samples, at the training locations:

```python
model.predict(walker, n_sim=20, include_noise=True)
samples = model.predict_measurements(walker, n_sim=20)["V"]

# 470 locations by 20 realizations reads whole without trouble; on a block
# model it would be read a band at a time instead (chapter 10)
ground = np.asarray(walker.get("V/simulations"))

print("ground spread:     ",
      round(float(np.mean(np.std(ground, axis=1))), 1))
print("measurement spread:",
      round(float(np.mean(np.std(samples[:, 0, :], axis=1))), 1))
```

The measurement distribution is the wider one, because it carries the
assay scatter the ground has had averaged out, and the gap between the two
numbers is the noise the model fitted. Which of them an interval should be
cut from depends only on what the interval is *for*: ground for resources,
measurements for checking against assays.

> **In the code.** Warpings live in `geoml.warping`, each declaring
> `elementwise` truthfully, and likelihoods in `geoml.likelihood`. The
> noise integral is `integrated_backward`, which also returns
> `noise_variance` for free, and `models.predict_measurements` is the
> measurement-side door. The node counts behind the integrals (eight
> Gauss–Hermite for elementwise chains, 64 Sobol for mixing ones) were set
> by measurement on real assays, and `test_noise_integration.py` owns the
> machinery.

## Further reading

The 2022 regression paper for warped variational GPs and the robust
likelihoods on real data; the 2020 sunspot paper for warping a bounded,
asymmetric series; Rasmussen & Williams (2006, §9) for warped GPs in the
classical setting.

## References

Gonçalves, Í. G. *et al.* (2020). Sunspot cycle prediction using warped
Gaussian process regression. *Advances in Space Research*.
<https://www.sciencedirect.com/science/article/pii/S0273117719308026>

Gonçalves, Í. G. *et al.* (2022). Learning spatial patterns with
variational Gaussian processes: regression. *Computers & Geosciences*.
<https://doi.org/10.1016/j.cageo.2022.105056>

Rasmussen, C. E., & Williams, C. K. I. (2006). *Gaussian Processes for
Machine Learning*. MIT Press.
