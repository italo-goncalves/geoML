<p align="center">
  <img src="/geoml/images/geoML logo horizontal.png" width="100%">
</p>


# Spatial modeling using machine learning concepts

[![tests](https://github.com/italo-goncalves/geoML/actions/workflows/tests.yml/badge.svg)](https://github.com/italo-goncalves/geoML/actions/workflows/tests.yml)
[![docs](https://github.com/italo-goncalves/geoML/actions/workflows/docs.yml/badge.svg)](https://github.com/italo-goncalves/geoML/actions/workflows/docs.yml)

📖 **[Documentation](https://italo-goncalves.github.io/geoML/)**: the manual,
the API reference and the design records, published with each release.

geoML is a Python package of machine learning models for spatial and
geoscientific data, built on **variational Gaussian processes**. Kriging's
assumptions, without kriging's limits: variables of any kind in one model,
non-Gaussian data through trained warpings, block support without a
change-of-support formula, and simulation throughout.

<p align="center">
  <img src="/geoml/images/walker_gif.gif" width="100%">
</p>

## A first model

```python
import geoml

geoml.set_seed(1234)
walker, grid = geoml.datasets.walker()

inducing = geoml.data.inducing.from_kmeans(walker, 100, seed=0)
gp = geoml.latent.BasicGP(
    geoml.latent.BasicInput(inducing,
                            transform=geoml.transform.Isotropic(50)),
    size=1, kernel=geoml.kernels.Exponential())
warping = geoml.warping.ChainedWarping(
    geoml.warping.Softplus(1), geoml.warping.ZScore(1))

model = geoml.models.VGPNetwork(
    walker, "V", geoml.likelihood.Gaussian(warping), gp)
model.train_full(max_iter=300)
model.predict(grid, n_sim=50)

grid.variables["V"].reset_quantiles([0.05, 0.5, 0.95])
```

The grid now holds the prediction, its uncertainty, fifty realizations and
the three quantiles, on the Walker Lake data that ship with the package.

## What it does

**The model**

* One model for any mix of continuous, categorical and compositional
  variables, each with its own likelihood, sharing what the ground has in
  common.
* A network of Gaussian process nodes that you compose: sums, products and
  linear combinations of fields, deep networks for non-stationary ground,
  and local experts that carry a model to large data sets.
* Trained warpings for skewed, bounded and compositional data, so the data
  are modelled in their own units without a separate normal-score step.
* Structural measurements (dips, contact normals, gradients) as constraints
  on a field, and implicit geological modelling from rock types and
  boundary points.

**Mining data**

* Drillholes: desurveying, interval tables, compositing, validation, and
  conversion to model inputs with the hole, depth and sample length kept.
* Samples and blocks of any size: a model trained on intervals of mixed
  lengths, and predicted on regular or variable-size block models that
  refine themselves where a contact or a cut-off passes.

**Results**

* Conditional simulation in every prediction, spatially continuous across
  batches, blocks and experts.
* Mesh sets: grade shells and rock bodies contoured for the prediction and
  for every realization, with exact volumes and booleans.
* Cross-validation with spatial folds, proper scores, calibration, and the
  figures to read them (matplotlib to print, plotly to explore).

**Interchange**

* Zarr for containers and whole models, [PyVista](https://github.com/pyvista/pyvista)
  for 3D scenes, geoh5 for Geoscience ANALYST, DXF for meshes.
* Back-end powered by [TensorFlow](https://www.tensorflow.org/), on CPU or GPU.

## Installation

The 1.0 release:

```
pip install git+https://github.com/italo-goncalves/geoML@v1.0.0
```

The development version:

```
pip install git+https://github.com/italo-goncalves/geoML
```

Python 3.11 or newer. The dependencies (NumPy, SciPy, pandas, scikit-learn,
scikit-image, TensorFlow, TensorFlow Probability, Zarr, xarray, dask,
PyVista, VTK, manifold3d, Matplotlib, Plotly, ezdxf and openpyxl) are
declared with their lower bounds in `pyproject.toml` and installed with the
package. Two extras are optional: `geoml[geoh5]` adds the geoh5 interchange
and needs Python 3.12, and `pip install -e .[dev]` from a clone adds what
the documentation and the type check need.

## Learning geoML

* **[The manual](https://italo-goncalves.github.io/geoML/manual/index.html)**
  teaches the model in seventeen chapters: from kriging to the variational
  Gaussian process, through the workflow (drillholes to data, building and
  training, prediction, validation, reporting), to three case studies:
  Walker Lake, the Jura data set and a folded vein. Every code block in it
  runs, and is run again at each release.
* **[The API reference](https://italo-goncalves.github.io/geoML/reference/index.html)**
  documents every public class and function, module by module.
* **[geoML short course presentation](https://1drv.ms/p/c/4a4617b38edb43d3/ERKF7Z9DUQNPon_oZGSxclwB_rneluFp9bAhep6lpbtP6g?e=stGHkW)**:
  the slides of the short course.

## Using geoML with Claude Code

This repository ships a [Claude Code](https://claude.com/claude-code) plugin
carrying the package's own working knowledge: the object model, the module
layout, the modelling workflow, and the manual. It means Claude writes geoML
code the way geoML is meant to be written, rather than guessing an API from
its name.

Install it from within Claude Code:

```
/plugin marketplace add italo-goncalves/geoML
```

```
/plugin install geoml@geoml
```

Claude then loads it by itself whenever a task involves geoML, or you can
invoke it directly with `/geoml:geoml`. It costs about 200 tokens per
session until it is used.

## Publications

The methods geoML implements, and work done with it:

* [2017 - A machine learning approach to the potential-field method for implicit modeling of geological structures](https://doi.org/10.1016/j.cageo.2017.03.015)
* [2020 - Sunspot cycle prediction using warped Gaussian process regression](https://doi.org/10.1016/j.asr.2019.11.011)
* [2021 - A machine learning model for structural trend fields](https://doi.org/10.1016/j.cageo.2021.104715)
* [2022 - Learning spatial patterns with variational Gaussian processes: Regression](https://doi.org/10.1016/j.cageo.2022.105056)
* [2023 - Variational Gaussian processes for implicit geological modeling](https://doi.org/10.1016/j.cageo.2023.105323)
* [2024 - Moho depth model of South America from a machine learning approach](https://doi.org/10.1016/j.jsames.2024.105115)
* [2025 - Uncertainty propagation in deep Gaussian process networks (open access)](https://doi.org/10.1007/s11004-025-10187-4)
* [2026 - Scalable variational Gaussian process framework for implicit geological modelling and compositional grade interpolation (open access)](https://doi.org/10.1016/j.aiig.2026.100218)
* [2026 - Nonlinear data normalisation for reliable spatial inference with variational Gaussian processes](https://doi.org/10.17159/2411-9717/3880/2026)
* [2026 - Autoencoder-assisted variational Gaussian process mineral prospectivity mapping for the Okiep Copper District, South Africa (open access)](https://doi.org/10.1016/j.aiig.2026.100285)
* [2026 - Simultaneous stochastic modeling of geology and compositional Zn–Pb–Ag grades at the Tom deposit, Macpass project, Yukon, Canada](https://doi.org/10.1007/s11053-026-10795-9)

## Citing geoML

If geoML contributes to published work, please cite the paper that describes
the framework the package is built on:

> Gonçalves, Í. G., & Nwaila, G. T. (2026). Scalable variational Gaussian
> process framework for implicit geological modelling and compositional
> grade interpolation. *Artificial Intelligence in Geosciences*, 7.
> https://doi.org/10.1016/j.aiig.2026.100218

GitHub's "Cite this repository" button gives the same reference as BibTeX,
from `CITATION.cff`.

## Notebooks for earlier versions

These Colab notebooks were written against geoML before 1.0 and have not
been updated: classes and options they use have changed or been removed.
The manual covers the same ground with code that runs on the current
version.

Examples:

* [Sunspot cycle prediction](https://colab.research.google.com/drive/1tbc7I8K0NmpCM4mOZZ1kghlXWnLamE5l)
* [3D classification](https://colab.research.google.com/drive/1oC8b-eCgrfLxMcVsxVv6EvQyeKelUUjE)
* [Potential field modeling using only directional data](https://colab.research.google.com/drive/141zuv7VH431fVt0dwHQiKCSJmYd6E9u8)
* [Gold modeling with auxiliary variables](https://colab.research.google.com/drive/16OFpI1a-V-Wfsgkw_jhlh2NXGFwuHZ0C?usp=sharing)
* [Dealing with faults (experimental)](https://colab.research.google.com/drive/1O_EsFy6bGbUIpzYySafUYrscUcbmTUHc?usp=sharing)

Short course:

* [Notebook 01 - covariance functions](https://colab.research.google.com/drive/1_LS-tem6ATRi62inKvZVOPJRJPjlzGxO?usp=sharing)
* [Notebook 02 - Gaussian process](https://colab.research.google.com/drive/1dq19BU-vgsQAlAyx2gZjiGTPM-d2Oh26?usp=sharing)
* [Notebook 03 - 2D modelling with warping](https://colab.research.google.com/drive/136aCKd9df39S4PmShZ0KIbfmQjaRWkP_?usp=sharing)
* [Notebook 04 - multivariate modelling](https://colab.research.google.com/drive/1ZqeQhbrbVHKEVJgwLQT2jY8AmZR6ENhd?usp=drive_link)
* [Notebook 05 - implicit modelling](https://colab.research.google.com/drive/1mKcRF_Kme6ac-nNzj6dON_updZk01LAS?usp=drive_link)
* [Notebook 06 - gradients](https://colab.research.google.com/drive/1SUNlzThWzg5sbj5sK878WOkgVILdRLjV?usp=drive_link)
* [Notebook 07 - deep Gaussian process](https://colab.research.google.com/drive/1kWvsTAfVMs_K4eHwImJDlPnDUt9k3kZd?usp=sharing)
* [Notebook 08 - multivariate non-stationary modelling](https://colab.research.google.com/drive/1HotYLXScQT-J-aqBMrvI_vR2UOyIWn2o?usp=drive_link)
* [Notebook 09 - compositional data](https://colab.research.google.com/drive/1oxFsdAvouiJSmsiDhs4vh-DsWGvaAUMm?usp=drive_link)

## Licensing

geoML is available under a dual license model:

### Open-Source License (GPL v3)
geoML is free and open-source software licensed under the GNU General Public License v3.0. Under this license, you may use, study, modify, and distribute geoML at no cost, provided that any software incorporating geoML is also distributed under the GPL v3. This applies to academic research, personal projects, and any open-source work.

### Commercial License
If you wish to integrate geoML into a proprietary or closed-source product — such as commercial geostatistical software, consulting workflows, or any application whose source code will not be made publicly available under the GPL — a separate commercial license is required. The commercial license grants you the right to use geoML without the copyleft obligations of the GPL.
Typical use cases for a commercial license include:

* Embedding geoML in commercial mining, oil & gas, or environmental software
* Using geoML in paid consulting deliverables distributed as closed-source tools
* Integrating geoML into a SaaS platform

To inquire about commercial licensing terms and pricing, please fill [this contact form](https://forms.gle/zh73ZUjFEFhxvxLN7).
