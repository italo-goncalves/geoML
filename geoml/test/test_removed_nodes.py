"""The nodes removed in 1.0, `AdditiveGP` and `UncertainInputGP`: their
paths stay, so that a save naming one is told what to build instead."""
import pytest

import geoml
import geoml.persistence as persistence

REMOVED = ["AdditiveGP", "UncertainInputGP"]


@pytest.mark.parametrize("name", REMOVED)
def test_a_removed_node_says_what_to_build_instead(name):
    point = geoml.data.PointData.from_array([[0.0, 0.0], [1.0, 1.0]],
                                            ["X", "Y"])
    root = geoml.latent.BasicInput(point)
    with pytest.raises(ValueError, match="was removed in geoML 1.0"):
        getattr(geoml.latent, name)(root, size=1)


@pytest.mark.parametrize("name", REMOVED)
def test_a_save_naming_a_removed_node_is_refused(name):
    # a store records the class's path, which loading resolves and calls
    cls = persistence._resolve("geoml.latent.network." + name)
    assert cls is getattr(geoml.latent, name)
    with pytest.raises(ValueError, match="was removed in geoML 1.0"):
        cls(size=1)
