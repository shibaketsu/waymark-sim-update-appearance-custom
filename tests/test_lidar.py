import numpy as np

from waymark_sim.config import LidarConfig
from waymark_sim.core.lidar import Lidar
from waymark_sim.core.types import GoalSpec, World
from waymark_sim.core.world_index import WorldGeometryIndex
from waymark_sim.gen.common import box_entity, perimeter_walls


def _bare_world(entities, bounds=(0.0, 0.0, 10.0, 10.0)) -> World:
    return World(
        schema_version=1,
        world_id="t-000000-00000000",
        recipe="test",
        seed=0,
        config={},
        bounds=bounds,
        entities=entities,
        navigable=[],
        regions=[],
        spawn=(5.0, 5.0, 0.0),
        goals=[GoalSpec(pose=(5.0, 5.0, 0.0))],
    )


def test_square_room_analytic():
    """Scan from the room center matches r(phi) = L / max(|cos|, |sin|)."""
    world = _bare_world(perimeter_walls((0.0, 0.0, 10.0, 10.0), thickness=0.2))
    index = WorldGeometryIndex(world)
    cfg = LidarConfig(num_beams=360, range_max=20.0)
    ranges = Lidar(cfg).scan(index, np.array([5.0, 5.0, 0.0]))

    half = 4.8  # inner wall faces at 0.2 / 9.8
    phi = cfg.angles()
    expected = half / np.maximum(np.abs(np.cos(phi)), np.abs(np.sin(phi)))
    np.testing.assert_allclose(ranges, expected, atol=1e-6)


def test_yaw_rotates_scan():
    world = _bare_world(perimeter_walls((0.0, 0.0, 10.0, 10.0), thickness=0.2))
    index = WorldGeometryIndex(world)
    cfg = LidarConfig(num_beams=360, range_max=20.0)
    lidar = Lidar(cfg)
    r0 = lidar.scan(index, np.array([5.0, 5.0, 0.0]))
    r90 = lidar.scan(index, np.array([5.0, 5.0, np.pi / 2]))
    # Rotating the robot by 90 deg shifts the scan by 90 beams.
    np.testing.assert_allclose(np.roll(r0, 0), np.roll(r90, -90), atol=1e-5)


def test_diagonal_wall_no_penetration():
    """Diamond (45-deg box) in an open area: beams never pass through it."""
    diamond = box_entity(
        "d0", "box", pose=(5.0, 0.0, np.pi / 4), width=np.sqrt(2), depth=np.sqrt(2), height=1.0
    )
    world = _bare_world([diamond], bounds=(-20.0, -20.0, 20.0, 20.0))
    index = WorldGeometryIndex(world)
    cfg = LidarConfig(num_beams=720, range_max=30.0)
    ranges = Lidar(cfg).scan(index, np.array([0.0, 0.0, 0.0]))
    phi = cfg.angles()

    # Beam straight at the nearest vertex (4, 0).
    i0 = np.argmin(np.abs(phi))
    np.testing.assert_allclose(ranges[i0], 4.0, atol=1e-6)

    # Analytic edge: from vertex (4,0) to (5,1) lies on x - y = 4.
    mask = (phi > 0.01) & (phi < np.arctan2(1.0, 5.0) - 0.01)
    expected = 4.0 / (np.cos(phi[mask]) - np.sin(phi[mask]))
    np.testing.assert_allclose(ranges[mask], expected, atol=1e-6)

    # No beam terminates inside the diamond: |x-5| + |y| >= 1 - eps at endpoints.
    ends = np.stack([ranges * np.cos(phi), ranges * np.sin(phi)], axis=1)
    inside = np.abs(ends[:, 0] - 5.0) + np.abs(ends[:, 1]) < 1.0 - 1e-6
    assert not inside.any()


def test_no_hit_returns_range_max():
    world = _bare_world([], bounds=(-50.0, -50.0, 50.0, 50.0))
    index = WorldGeometryIndex(world)
    cfg = LidarConfig(num_beams=8, range_max=12.0)
    ranges = Lidar(cfg).scan(index, np.array([0.0, 0.0, 0.0]))
    np.testing.assert_array_equal(ranges, np.full(8, 12.0, dtype=np.float32))


def test_lidar_invisible_entity_ignored():
    from waymark_sim.core.types import EntityFlags

    ghost = box_entity(
        "g0",
        "box",
        pose=(3.0, 0.0, 0.0),
        width=1.0,
        depth=1.0,
        height=1.0,
        flags=EntityFlags(lidar_visible=False),
    )
    world = _bare_world([ghost], bounds=(-20.0, -20.0, 20.0, 20.0))
    index = WorldGeometryIndex(world)
    cfg = LidarConfig(num_beams=4, range_max=12.0)
    ranges = Lidar(cfg).scan(index, np.array([0.0, 0.0, 0.0]))
    np.testing.assert_array_equal(ranges, np.full(4, 12.0, dtype=np.float32))


def test_metadata_consistency():
    cfg = LidarConfig()
    meta = cfg.to_laserscan_meta()
    n = cfg.num_beams
    assert meta["angle_min"] + (n - 1) * meta["angle_increment"] == meta["angle_max"]
    assert len(cfg.angles()) == n
