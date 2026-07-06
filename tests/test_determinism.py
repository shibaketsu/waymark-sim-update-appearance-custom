import numpy as np
import pytest

from waymark_sim.core.serialization import world_to_json, world_to_yaml
from waymark_sim.gen.generate import generate_world
from waymark_sim.gen.recipes import available_recipes
from waymark_sim.maps.occupancy import OccupancyGrid


@pytest.mark.parametrize("recipe", available_recipes())
def test_same_seed_identical_world(recipe):
    assert generate_world(recipe, 7) == generate_world(recipe, 7)


@pytest.mark.parametrize("recipe", available_recipes())
def test_global_rng_pollution_does_not_matter(recipe):
    w0 = generate_world(recipe, 3)
    np.random.seed(12345)  # noqa: NPY002 -- deliberately pollute the legacy global RNG
    np.random.random(100)  # noqa: NPY002
    w1 = generate_world(recipe, 3)
    assert w0 == w1


def test_artifact_determinism_supermarket():
    w0 = generate_world("supermarket", 11)
    w1 = generate_world("supermarket", 11)
    assert world_to_yaml(w0) == world_to_yaml(w1)
    assert world_to_json(w0) == world_to_json(w1)
    g0 = OccupancyGrid.from_world(w0, 0.05)
    g1 = OccupancyGrid.from_world(w1, 0.05)
    np.testing.assert_array_equal(g0.data, g1.data)


def test_config_changes_world_id():
    w0 = generate_world("supermarket", 5)
    w1 = generate_world("supermarket", 5, config={"n_shelf_rows": 5})
    assert w0.world_id != w1.world_id
    assert w0.world_id.startswith("supermarket-000005-")
