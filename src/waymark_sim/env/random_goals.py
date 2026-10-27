"""Seeded coordinate goals sampled from robot-clear, connected free space."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from shapely.geometry import LineString

from waymark_sim.core.world_index import WorldGeometryIndex
from waymark_sim.maps.occupancy import OccupancyGrid


class RandomGoalSampler:
    """Cache free cells and components; never use the map to drive the policy."""

    def __init__(
        self,
        grid: OccupancyGrid,
        robot_radius: float,
        geometry: WorldGeometryIndex | None = None,
    ):
        self.geometry = geometry
        self.grid = grid.inflated(robot_radius)
        # Four-connected components guarantee paths without corner cutting.
        self.labels, _ = ndimage.label(self.grid.free_mask())
        self.cells = np.argwhere(self.grid.free_mask())
        self.positions = self.grid.grid_to_world(self.cells)
        self.components = self.labels[self.cells[:, 0], self.cells[:, 1]]

    def planning_pose(self, pose: np.ndarray) -> np.ndarray:
        """Resolve raster boundary disagreement without moving the robot.

        Only a short, exact-geometry collision-free swept-disc connector is
        accepted. Never snap through a wall or out of a physical collision.
        """
        pose = np.asarray(pose, dtype=np.float64).copy()
        if self.grid.is_free_world(pose[:2]):
            return pose
        geometry = self.geometry
        if geometry is None:
            raise ValueError("robot is outside the robot-clear free space")
        radius = geometry.world.robot_radius
        if geometry.collides_circle(float(pose[0]), float(pose[1]), radius):
            raise ValueError("robot is in physical collision; cannot attach to planning grid")
        distances = np.linalg.norm(self.positions - pose[:2], axis=1)
        candidates = np.flatnonzero(distances <= 3 * self.grid.resolution)
        for index in candidates[np.argsort(distances[candidates])]:
            connector = LineString([pose[:2], self.positions[index]])
            if all(connector.distance(poly) > radius for poly in geometry.collision_polygons):
                pose[:2] = self.positions[index]
                return pose
        raise ValueError("no nearby collision-free connector to the planning grid")

    def sample(
        self,
        pose: np.ndarray,
        rng: np.random.Generator,
        min_distance: float = 2.0,
        max_distance: float = np.inf,
    ) -> tuple[float, float, float]:
        """Uniform free-cell goal at least min_distance away, facing its approach."""
        if not np.isfinite(min_distance) or min_distance <= 0.5:
            raise ValueError("minimum goal distance must be finite and greater than 0.5 m")
        if np.isnan(max_distance) or max_distance < min_distance:
            raise ValueError("maximum goal distance must be >= minimum goal distance")
        planning_pose = self.planning_pose(pose)
        row, column = self.grid.world_to_grid(planning_pose[:2])
        component = self.labels[row, column]
        distances = np.linalg.norm(self.positions - pose[:2], axis=1)
        candidates = np.flatnonzero(
            (self.components == component)
            & (distances >= min_distance)
            & (distances <= max_distance)
        )
        if len(candidates) == 0:
            raise ValueError("no reachable random goal satisfies the minimum distance")
        x, y = self.positions[rng.choice(candidates)]
        yaw = np.arctan2(y - pose[1], x - pose[0])
        return float(x), float(y), float(yaw)
