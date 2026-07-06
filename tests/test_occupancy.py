import numpy as np

from waymark_sim.maps.occupancy import FREE, OCCUPIED, OccupancyGrid


def test_from_world_shapes(toy_world):
    grid = OccupancyGrid.from_world(toy_world, resolution=0.05)
    assert grid.data.shape == (200, 200)
    # Center of the room is free; box interior and walls are occupied.
    assert grid.is_free_world((5.0, 5.0))
    assert not grid.is_free_world((7.0, 7.0))  # box
    assert not grid.is_free_world((0.1, 5.0))  # west wall
    assert not grid.is_free_world((-1.0, 5.0))  # out of bounds


def test_world_grid_roundtrip(toy_world):
    grid = OccupancyGrid.from_world(toy_world, resolution=0.05)
    rng = np.random.default_rng(0)
    pts = rng.uniform(0.0, 10.0, size=(200, 2))
    back = grid.grid_to_world(grid.world_to_grid(pts))
    err = np.linalg.norm(back - pts, axis=1)
    assert err.max() <= grid.resolution  # round-trip lands in the same cell


def test_inflated(toy_world):
    grid = OccupancyGrid.from_world(toy_world, resolution=0.05)
    inflated = grid.inflated(radius=0.3)
    # A point 0.25 m from the wall face is free in the raw grid, occupied inflated.
    assert grid.is_free_world((0.45, 5.0))
    assert not inflated.is_free_world((0.45, 5.0))
    assert inflated.is_free_world((5.0, 5.0))
    assert (inflated.data == OCCUPIED).sum() > (grid.data == OCCUPIED).sum()


def test_astar_toy(toy_world):
    grid = OccupancyGrid.from_world(toy_world, resolution=0.05).inflated(0.3)
    path = grid.astar(toy_world.spawn[:2], toy_world.goals[0].pose[:2])
    assert path is not None
    np.testing.assert_allclose(path[0], toy_world.spawn[:2], atol=grid.resolution)
    np.testing.assert_allclose(path[-1], toy_world.goals[0].pose[:2], atol=grid.resolution)
    # Every waypoint is in free (inflated) space.
    assert all(grid.is_free_world(p) for p in path)


def test_astar_unreachable(toy_world):
    grid = OccupancyGrid.from_world(toy_world, resolution=0.05)
    assert grid.astar(toy_world.spawn[:2], (7.0, 7.0)) is None  # inside the box


def test_shortest_path_length(toy_world):
    grid = OccupancyGrid.from_world(toy_world, resolution=0.05).inflated(0.3)
    spl = grid.shortest_path_length(toy_world.spawn[:2], toy_world.goals[0].pose[:2])
    euclid = np.linalg.norm(np.array(toy_world.goals[0].pose[:2]) - np.array(toy_world.spawn[:2]))
    assert spl >= euclid - 0.2
    assert spl < euclid * 1.5


def test_save_load_ros_roundtrip(tmp_path, toy_world):
    grid = OccupancyGrid.from_world(toy_world, resolution=0.05)
    pgm, yml = grid.save_ros(tmp_path)
    assert pgm.exists() and yml.exists()
    loaded = OccupancyGrid.load_ros(yml)
    assert loaded.resolution == grid.resolution
    assert loaded.origin == grid.origin
    np.testing.assert_array_equal(loaded.data, grid.data)
    assert (loaded.data == FREE).any() and (loaded.data == OCCUPIED).any()
