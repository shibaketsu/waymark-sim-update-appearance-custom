"""Set dressing: namespacing, isolation, and the containment argument.

The claim that dressing needs no `Entity` rests entirely on every item sitting
inside a host that already occupies that space. `test_dressing_never_leaves_its
_host_footprint` is what makes that claim checkable rather than asserted.
"""

import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from waymark_sim.core.serialization import world_to_yaml
from waymark_sim.gen.generate import generate_world
from waymark_sim.maps.occupancy import OccupancyGrid
from waymark_sim.render.architecture import ARCH_PREFIX
from waymark_sim.render.config import quality_preset
from waymark_sim.render.dressing import DRESS_PREFIX, RULES, dressing_meshes
from waymark_sim.render.mesh import world_meshes

RECIPES = ("supermarket", "mall", "plaza")
HIGH = quality_preset("high")


@pytest.mark.parametrize("recipe", RECIPES)
def test_dressing_keys_never_collide_with_entities_or_architecture(recipe):
    world = generate_world(recipe, 0)
    dress = dressing_meshes(world, HIGH)
    assert all(key.startswith(DRESS_PREFIX) for key in dress)
    assert not set(dress) & {e.id for e in world.entities}
    assert not any(key.startswith(ARCH_PREFIX) for key in dress)


def test_the_supermarket_is_actually_dressed():
    """A rule nothing triggers is decoration in the source only."""
    world = generate_world("supermarket", 0)
    dress = dressing_meshes(world, HIGH)
    hosts = {key[len(DRESS_PREFIX) :] for key in dress}
    categories = {world.entity(h).category for h in hosts}
    assert "shelf" in categories and "fridge_case" in categories


@pytest.mark.parametrize("recipe", RECIPES)
def test_dressing_is_visual_and_high_quality_only(recipe):
    world = generate_world(recipe, 0)
    assert dressing_meshes(world, quality_preset("fast")) == {}
    for purpose in ("collision", "lidar", "semantic"):
        keys = world_meshes(world, purpose, quality="high")
        assert not any(k.startswith(DRESS_PREFIX) for k in keys)


@pytest.mark.parametrize("recipe", RECIPES)
def test_dressing_never_claims_to_be_a_sign_or_architecture(recipe):
    world = generate_world(recipe, 0)
    for meshes in dressing_meshes(world, HIGH).values():
        for mesh in meshes:
            assert mesh.metadata.get("dress")
            assert not mesh.metadata.get("sign") and not mesh.metadata.get("arch")


@pytest.mark.parametrize("recipe", RECIPES)
def test_dressing_leaves_the_world_and_grid_untouched(recipe):
    world = generate_world(recipe, 5)
    before_yaml = world_to_yaml(world)
    before_grid = OccupancyGrid.from_world(world, 0.05).data.copy()
    dressing_meshes(world, HIGH)
    assert world_to_yaml(world) == before_yaml
    np.testing.assert_array_equal(OccupancyGrid.from_world(world, 0.05).data, before_grid)


@pytest.mark.parametrize("recipe", RECIPES)
def test_dressing_never_leaves_its_host_footprint(recipe):
    """The whole reason dressing does not need to be an entity: every item is
    inside space its host already occupies, so it can never intrude on the
    navigable region the planner uses."""
    world = generate_world(recipe, 0)
    for key, meshes in dressing_meshes(world, HIGH).items():
        host = world.entity(key[len(DRESS_PREFIX) :])
        allowed = Polygon(host.local_polygon("collision")).buffer(0.02)
        yaw = host.pose[2]
        rot = np.array([[np.cos(-yaw), -np.sin(-yaw)], [np.sin(-yaw), np.cos(-yaw)]])
        for mesh in meshes:
            local = (mesh.vertices[:, :2] - np.array(host.pose[:2])) @ rot.T
            assert all(allowed.covers(Point(p)) for p in local), host.id


def test_dressing_is_deterministic_and_seed_dependent():
    first = dressing_meshes(generate_world("supermarket", 0), HIGH)
    again = dressing_meshes(generate_world("supermarket", 0), HIGH)
    other = dressing_meshes(generate_world("supermarket", 1), HIGH)
    for key, meshes in first.items():
        for a, b in zip(meshes, again[key], strict=True):
            np.testing.assert_array_equal(a.vertices, b.vertices)
    shared = set(first) & set(other)
    assert shared, "seeds should still dress the same entity ids"
    assert any(
        len(first[k]) != len(other[k])
        or not np.array_equal(first[k][0].vertices, other[k][0].vertices)
        for k in shared
    ), "two seeds produced identical dressing"


def test_every_rule_targets_a_real_catalog_category():
    from waymark_sim.gen.catalog import default_catalog

    assert set(RULES) <= set(default_catalog().categories)
