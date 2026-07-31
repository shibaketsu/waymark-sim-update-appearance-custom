"""Parametric retail fixtures: budgets, isolation and footprint containment."""

import itertools

import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from waymark_sim.core.serialization import world_to_yaml
from waymark_sim.gen.generate import generate_world
from waymark_sim.maps.occupancy import OccupancyGrid
from waymark_sim.render.config import quality_preset
from waymark_sim.render.fixtures import FIXTURE_BUILDERS, fixture_meshes, shelf_board_heights
from waymark_sim.render.mesh import world_meshes
from waymark_sim.render.signs import sign_reservations

HIGH = quality_preset("high")


def _built(recipe="supermarket", seed=0):
    world = generate_world(recipe, seed)
    return world, [e for e in world.entities if e.category in FIXTURE_BUILDERS]


def test_every_builder_category_is_exercised_by_the_supermarket():
    """A builder nothing places is a builder nothing checks."""
    _, entities = _built()
    assert {e.category for e in entities} == set(FIXTURE_BUILDERS)


def test_fixture_primitive_budget():
    """One primitive per finish, not one per box: a gondola is ~40 boxes."""
    world, entities = _built()
    for entity in entities:
        meshes = fixture_meshes(entity, HIGH, world.seed)
        assert meshes and len(meshes) <= 6, f"{entity.id}: {len(meshes or [])} primitives"


def test_fixtures_are_high_quality_only():
    world, entities = _built()
    for entity in entities:
        assert fixture_meshes(entity, quality_preset("fast"), world.seed) is None


def test_fixtures_never_appear_outside_the_visual_purpose():
    """Collision, LiDAR and semantic geometry must stay the plain prism."""
    world, entities = _built()
    ids = {e.id for e in entities}
    for purpose in ("collision", "lidar", "semantic"):
        for eid, meshes in world_meshes(world, purpose, quality="high").items():
            if eid in ids:
                assert len(meshes) == 1, f"{eid} is not a single prism for {purpose}"


def test_fixtures_leave_the_world_and_grid_untouched():
    world = generate_world("supermarket", 4)
    before_yaml = world_to_yaml(world)
    before_grid = OccupancyGrid.from_world(world, 0.05).data.copy()
    world_meshes(world, "visual", quality="high")
    assert world_to_yaml(world) == before_yaml
    np.testing.assert_array_equal(OccupancyGrid.from_world(world, 0.05).data, before_grid)


def test_fixtures_stay_inside_their_own_footprint():
    """Unlike a facade, a fixture *is* the entity: nothing may stick out past
    the polygon the planner treats as solid."""
    world, entities = _built()
    for entity in entities:
        allowed = Polygon(entity.local_polygon("collision")).buffer(0.05)
        yaw = entity.pose[2]
        rot = np.array([[np.cos(-yaw), -np.sin(-yaw)], [np.sin(-yaw), np.cos(-yaw)]])
        for mesh in fixture_meshes(entity, HIGH, world.seed):
            local = (mesh.vertices[:, :2] - np.array(entity.pose[:2])) @ rot.T
            assert all(allowed.covers(Point(p)) for p in local), entity.id
            assert mesh.vertices[:, 2].max() <= entity.z_offset + entity.height + 0.05, entity.id


def test_fixtures_are_deterministic():
    world, entities = _built()
    for entity in entities:
        first = fixture_meshes(entity, HIGH, world.seed)
        second = fixture_meshes(entity, HIGH, world.seed)
        for a, b in zip(first, second, strict=True):
            np.testing.assert_array_equal(a.vertices, b.vertices)


def test_no_fixture_carries_a_metallic_roughness_texture():
    """The pyrender/glTF channel conflict `materials` documents applies here
    too: roughness and metallic stay scalar."""
    world, entities = _built()
    for entity in entities:
        for mesh in fixture_meshes(entity, HIGH, world.seed):
            assert mesh.visual.material.metallicRoughnessTexture is None


def test_emissive_panes_use_a_factor_of_one():
    """pyrender squares `emissiveFactor`, so only 1.0 leaves the authored
    interior image intact."""
    world, entities = _built()
    for entity in entities:
        for mesh in fixture_meshes(entity, HIGH, world.seed):
            material = mesh.visual.material
            if getattr(material, "emissiveTexture", None) is not None:
                np.testing.assert_allclose(material.emissiveFactor, 1.0)


def test_shelf_boards_are_spaced_and_fit_the_unit():
    world, _ = _built()
    shelf = next(e for e in world.entities if e.category == "shelf")
    heights = shelf_board_heights(shelf)
    assert len(heights) >= 3
    assert heights[0] >= 0.2 and heights[-1] < shelf.height
    assert all(b - a > 0.2 for a, b in itertools.pairwise(heights))


def test_shelf_end_uprights_clear_the_end_cap_sign():
    """Regression: an upright flush with the face swallowed the end-cap board,
    which is the sign the goal camera is pointed at."""
    world, _ = _built()
    shelf = next(e for e in world.entities if e.category == "shelf")
    xs = [p[0] for p in shelf.local_polygon("visual")]
    yaw = shelf.pose[2]
    rot = np.array([[np.cos(-yaw), -np.sin(-yaw)], [np.sin(-yaw), np.cos(-yaw)]])
    bands = sign_reservations(shelf)
    for mesh in fixture_meshes(shelf, HIGH, world.seed):
        local = (mesh.vertices[:, :2] - np.array(shelf.pose[:2])) @ rot.T
        z = mesh.vertices[:, 2]
        for b0, b1, _ in bands or ((0.45, 0.85, 0.0),):
            hit = (local[:, 0] > max(xs) + 0.015) & (z > b0) & (z < b1)
            assert not hit.any()


@pytest.mark.parametrize("category", sorted(FIXTURE_BUILDERS))
def test_a_fixture_is_never_a_single_flat_slab(category):
    """The point of building these is depth. A builder that emitted one box
    would pass every other check here."""
    world, entities = _built()
    entity = next(e for e in entities if e.category == category)
    meshes = fixture_meshes(entity, HIGH, world.seed)
    assert sum(len(m.faces) for m in meshes) > 12 * 3, category
