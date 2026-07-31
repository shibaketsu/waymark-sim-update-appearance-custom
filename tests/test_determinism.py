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


@pytest.mark.parametrize("recipe", available_recipes())
def test_render_quality_never_perturbs_world_artifacts(recipe):
    """The photorealism work is render-time only.

    Building meshes at any quality must leave the serialized world and every
    derived spatial representation byte-identical -- that is what keeps
    collision, lidar, planning and the floor map independent of how the scene
    is drawn.
    """
    from waymark_sim.render.mesh import ground_mesh, world_meshes

    world = generate_world(recipe, 3)
    before_yaml = world_to_yaml(world)
    before_grid = OccupancyGrid.from_world(world, 0.05).data.copy()
    for quality in ("fast", "high"):
        world_meshes(world, "visual", quality=quality)
        ground_mesh(world, quality=quality)
    assert world_to_yaml(world) == before_yaml
    np.testing.assert_array_equal(OccupancyGrid.from_world(world, 0.05).data, before_grid)


def test_config_changes_world_id():
    w0 = generate_world("supermarket", 5)
    w1 = generate_world("supermarket", 5, config={"n_shelf_rows": 5})
    assert w0.world_id != w1.world_id
    assert w0.world_id.startswith("supermarket-000005-")
