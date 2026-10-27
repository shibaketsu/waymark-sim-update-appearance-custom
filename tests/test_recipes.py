import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from waymark_sim.gen.generate import generate_world
from waymark_sim.gen.recipes import available_recipes

N_SEEDS = 20


def _navigable_contains(world, xy) -> bool:
    for spec in world.navigable:
        poly = Polygon(spec.exterior, holes=[list(h) for h in spec.holes])
        if poly.contains(Point(xy)):
            return True
    return False


@pytest.mark.parametrize("recipe", available_recipes())
def test_generation_success_and_invariants(recipe):
    for seed in range(N_SEEDS):
        world = generate_world(recipe, seed)

        assert world.instruction is not None
        for lang in ("en", "ja"):
            assert world.instruction.texts[lang].strip()

        assert world.goals, f"{recipe} seed={seed}: no goals"
        goal = world.goal
        assert _navigable_contains(world, goal.pose[:2]), (
            f"{recipe} seed={seed}: goal {goal.entity_id} at {goal.pose[:2]} not navigable"
        )
        assert _navigable_contains(world, world.spawn[:2])

        # Goal entity must exist and be a landmark.
        entity = world.entity(goal.entity_id)
        assert entity.is_landmark


@pytest.mark.parametrize("recipe", available_recipes())
def test_seeds_produce_different_worlds(recipe):
    w0 = generate_world(recipe, 0)
    w1 = generate_world(recipe, 1)
    assert w0.entities != w1.entities or w0.instruction != w1.instruction


@pytest.mark.slow
def test_supermarket_100_seeds():
    retries = []
    for seed in range(100):
        world = generate_world("supermarket", seed)
        retries.append(world.meta["retries"])
    assert np.mean(retries) < 1.0  # nearly all seeds succeed on the first attempt


# -- floor clutter --------------------------------------------------------------

CLUTTER_CATEGORIES = ("trash_bin", "hydrant", "wet_floor_sign")


@pytest.mark.parametrize("recipe", ("supermarket", "mall", "plaza"))
@pytest.mark.parametrize("seed", range(4))
def test_clutter_is_purely_additive(recipe, seed):
    """Clutter draws from its own `named_rng` substream, so adding it must not
    move a single existing entity, the spawn, or the goal pool. That is the
    whole reason for a dedicated stream rather than an extra draw on an
    existing one -- an extra draw would reshuffle every layout on every seed.
    """
    with_clutter = generate_world(recipe, seed)
    without = generate_world(recipe, seed, config={"n_clutter": 0})
    base = [e for e in with_clutter.entities if e.category not in CLUTTER_CATEGORIES]

    assert [e.id for e in base] == [e.id for e in without.entities]
    for a, b in zip(base, without.entities, strict=True):
        assert a.pose == b.pose and a.footprint == b.footprint and a.color_rgb == b.color_rgb
    assert with_clutter.spawn == without.spawn
    assert [g.entity_id for g in with_clutter.goals] == [g.entity_id for g in without.goals]


@pytest.mark.parametrize("recipe", ("supermarket", "mall", "plaza"))
def test_clutter_is_placed_collidable_and_never_a_goal(recipe):
    """Clutter exists so the camera and the LiDAR agree about it; it is not a
    destination, so it must stay out of the instruction vocabulary."""
    world = generate_world(recipe, 0)
    clutter = [e for e in world.entities if e.category in CLUTTER_CATEGORIES]
    assert clutter, f"{recipe} placed no clutter"
    goal_ids = {g.entity_id for g in world.goals}
    for entity in clutter:
        assert entity.flags.collidable and entity.flags.lidar_visible
        assert entity.flags.camera_visible
        assert not entity.is_landmark and entity.id not in goal_ids


def test_supermarket_closed_entrance_agrees_across_sensors_and_collision():
    from waymark_sim.core.collision import CollisionChecker
    from waymark_sim.core.lidar import Lidar
    from waymark_sim.core.world_index import WorldGeometryIndex
    from waymark_sim.maps.occupancy import OccupancyGrid
    from waymark_sim.render.mesh import entity_mesh

    world = generate_world("supermarket", 0)
    door = world.entity("entrance_door")
    assert door.flags.collidable and door.flags.lidar_visible
    assert door.flags.camera_visible and door.flags.floorplan_visible
    index = WorldGeometryIndex(world)
    pose = np.array([3.2, 1.0, -np.pi / 2])
    lidar = Lidar()
    forward = np.argmin(np.abs(lidar.config.angles()))
    assert lidar.scan(index, pose)[forward] == pytest.approx(0.8, abs=0.01)
    collision = CollisionChecker(index, world.robot_radius)
    for _ in range(100):
        pose, _ = collision.move(pose, 0.5, 0.0, dt=0.02)
    assert pose[1] >= 0.2 + world.robot_radius - 1e-6
    assert not OccupancyGrid.from_world(world).is_free_world((3.2, 0.1))
    mesh = entity_mesh(door)
    assert mesh.bounds[0, 0] == pytest.approx(2.2)
    assert mesh.bounds[1, 0] == pytest.approx(4.2)
    assert mesh.bounds[1, 2] == door.height
