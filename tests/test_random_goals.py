import numpy as np
import pytest

from waymark_sim.env.random_goals import RandomGoalSampler
from waymark_sim.maps.occupancy import OccupancyGrid


def test_goals_are_reachable_clear_and_reproducible():
    data = np.zeros((12, 20), dtype=np.uint8)
    data[:, 10] = 100
    grid = OccupancyGrid(data, resolution=1.0)
    sampler = RandomGoalSampler(grid, robot_radius=0.3)
    pose = np.array([3.5, 4.5, 0.0])

    def sample_goals():
        rng = np.random.default_rng(42)
        return [sampler.sample(pose, rng, min_distance=2.0) for _ in range(20)]

    goals = sample_goals()
    assert goals == sample_goals()
    assert len(set(goals)) > 1
    for x, y, yaw in goals:
        assert x < 10
        assert sampler.grid.is_free_world((x, y))
        assert sampler.grid.astar(pose[:2], (x, y)) is not None
        assert np.linalg.norm(np.array([x, y]) - pose[:2]) >= 2.0
        assert yaw == pytest.approx(np.arctan2(y - pose[1], x - pose[0]))


def test_sampling_impossible_goal_fails_without_retry_loop():
    grid = OccupancyGrid(np.zeros((3, 3), dtype=np.uint8), resolution=1.0)
    sampler = RandomGoalSampler(grid, robot_radius=0.3)
    with pytest.raises(ValueError, match="no reachable"):
        sampler.sample(np.array([1.5, 1.5, 0.0]), np.random.default_rng(0), 10.0)
    with pytest.raises(ValueError, match="outside"):
        sampler.sample(np.array([-1.0, 1.5, 0.0]), np.random.default_rng(0))


def test_planning_anchor_cannot_cross_a_thin_wall(toy_world):
    from dataclasses import replace

    from waymark_sim.core.world_index import WorldGeometryIndex
    from waymark_sim.gen.common import box_entity
    from waymark_sim.maps.occupancy import OccupancyGrid

    wall = box_entity("thin", "wall", (0.06, 0.075, 0), 0.01, 0.15, height=1)
    world = replace(toy_world, entities=[wall], robot_radius=0.01)
    cells = np.full((3, 3), 100, dtype=np.uint8)
    cells[1, 2] = 0
    sampler = RandomGoalSampler(OccupancyGrid(cells, 0.05), 0.01, WorldGeometryIndex(world))
    with pytest.raises(ValueError, match="no nearby collision-free connector"):
        sampler.planning_pose(np.array([0.005, 0.075, 0.0]))
