# geoml.site_models

The per-datum site model: `VGPNetwork`'s construction with no inducing
points, every location conditioned on its nearest data. Design record:
`docs/subset-conditioning.md`.

```{eval-rst}
.. automodule:: geoml.site_models
   :members: SiteVGP, CoregionalGP
   :show-inheritance:
```

Its tree is built of the nodes of `geoml.latent.sites`, not of
`geoml.latent`'s:

```{eval-rst}
.. automodule:: geoml.latent.sites
   :members: SiteInput, SiteGP, SiteMixing, neighbour_radius, indicator_targets
   :show-inheritance:
```
