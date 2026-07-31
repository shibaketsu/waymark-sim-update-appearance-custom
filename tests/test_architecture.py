import numpy as np
import pytest

from waymark_sim.core.serialization import world_to_yaml
from waymark_sim.gen.generate import generate_world
from waymark_sim.maps.occupancy import OccupancyGrid
from waymark_sim.render.architecture import ARCH_PREFIX, architecture_meshes
from waymark_sim.render.config import quality_preset
from waymark_sim.render.lighting import ceiling_height
from waymark_sim.render.mesh import world_meshes

RECIPES = ("supermarket", "mall", "plaza")


@pytest.mark.parametrize("recipe", RECIPES)
def test_architecture_keys_never_collide_with_entities(recipe):
    world = generate_world(recipe, 0)
    arch = architecture_meshes(world, quality_preset("high"))
    assert arch, "high quality should produce architecture for every recipe"
    assert all(key.startswith(ARCH_PREFIX) for key in arch)
    assert not set(arch) & {e.id for e in world.entities}


@pytest.mark.parametrize("recipe", RECIPES)
def test_architecture_is_visual_and_high_quality_only(recipe):
    world = generate_world(recipe, 0)
    assert architecture_meshes(world, quality_preset("fast")) == {}
    for purpose in ("collision", "lidar", "semantic"):
        keys = world_meshes(world, purpose, quality="high")
        assert not any(k.startswith(ARCH_PREFIX) for k in keys)
    assert any(k.startswith(ARCH_PREFIX) for k in world_meshes(world, "visual", quality="high"))


@pytest.mark.parametrize("recipe", RECIPES)
def test_architecture_never_claims_to_be_a_sign(recipe):
    """`test_signs_only_in_visual_purpose` keys off metadata["sign"]; architecture
    must not borrow that flag."""
    world = generate_world(recipe, 0)
    for meshes in architecture_meshes(world, quality_preset("high")).values():
        assert all(m.metadata.get("arch") and not m.metadata.get("sign") for m in meshes)


@pytest.mark.parametrize("recipe", ("supermarket", "mall"))
def test_indoor_ceiling_sits_at_wall_height(recipe):
    world = generate_world(recipe, 0)
    arch = architecture_meshes(world, quality_preset("high"))
    tiles = [m for k, v in arch.items() if k.startswith(f"{ARCH_PREFIX}ceiling") for m in v]
    assert tiles
    z = ceiling_height(world)
    for tile in tiles:
        np.testing.assert_allclose(tile.vertices[:, 2], z)
    # Normals must point down, or the room is lit through its own ceiling.
    assert all(m.face_normals[:, 2].max() < 0 for m in tiles)


def test_outdoor_recipe_gets_no_ceiling():
    arch = architecture_meshes(generate_world("plaza", 0), quality_preset("high"))
    assert not any(k.startswith(f"{ARCH_PREFIX}ceiling") for k in arch)


@pytest.mark.parametrize("recipe", RECIPES)
def test_architecture_leaves_the_world_and_grid_untouched(recipe):
    world = generate_world(recipe, 2)
    before_yaml = world_to_yaml(world)
    before_grid = OccupancyGrid.from_world(world, 0.05).data.copy()
    architecture_meshes(world, quality_preset("high"))
    assert world_to_yaml(world) == before_yaml
    np.testing.assert_array_equal(OccupancyGrid.from_world(world, 0.05).data, before_grid)


# Storefront glazing moved to `render/facade.py`; its sign-board clearance,
# primitive budget and projection bounds are covered by `tests/test_facade.py`.
