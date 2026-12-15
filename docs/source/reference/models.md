# geoml.models

```{eval-rst}
.. automodule:: geoml.models
   :members: VGPNetwork, GPOptions, refine, cross_validate,
             score_measurements, search_throw,
             conformalize,
             ConformalCalibration, GP, StructuralField, GPEnsemble,
             ProjectedVGP, Normalizer
   :show-inheritance:

.. autoclass:: geoml.models.NearestGP
   :members:
   :inherited-members: _GPModel
   :show-inheritance:
```

## A GPU's memory

geoML sizes its own work by the memory TensorFlow says the device has --
prediction batches, the quadrature's chunks, the walk's kept steps -- and
leaves the device itself alone: it sets no limit, since a
library that did would overrule one its caller set. Left uncapped, TensorFlow
takes nearly all of a card, and a step that needs more than its pool holds can
leave the driver nothing to launch kernels with: the process then dies in a
CUDA check rather than raising. Capped a little below the card, the same
shortage raises `ResourceExhaustedError`, which a caller can catch and report.
Set the cap before anything touches the device:

```python
import tensorflow as tf

for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.set_logical_device_configuration(
        gpu, [tf.config.LogicalDeviceConfiguration(memory_limit=13_500)])  # MB

import geoml
```

geoML then reads the cap as the device's memory, and sizes its work to it.
