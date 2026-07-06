"""Derived geometry caches for a World.

Builds, once per world:
- an STRtree of world-frame collision polygons (circle-vs-polygon queries)
- a flat (S, 4) array of world-frame segments of lidar-visible polygons

The sim step never iterates entities in Python; collision uses the STRtree
`dwithin` predicate and the LiDAR raycast is fully vectorized over segments.
"""

from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import Point, Polygon
from shapely.strtree import STRtree

from waymark_sim.core.types import Entity, World


def entity_world_polygon(entity: Entity, purpose: str = "collision") -> Polygon:
    """Entity's local polygon for `purpose`, transformed to the world frame."""
    local = np.asarray(entity.local_polygon(purpose), dtype=np.float64)
    x, y, yaw = entity.pose
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    pts = local @ rot.T + np.array([x, y])
    return Polygon(pts)


def _polygon_segments(poly: Polygon) -> np.ndarray:
    rings = [poly.exterior, *poly.interiors]
    segs = []
    for ring in rings:
        pts = np.asarray(ring.coords, dtype=np.float64)  # closed: last == first
        segs.append(np.hstack([pts[:-1], pts[1:]]))
    return np.vstack(segs)


class WorldGeometryIndex:
    def __init__(self, world: World):
        self.world = world

        self.collision_entities = [e for e in world.entities if e.flags.collidable]
        self.collision_polygons = [
            entity_world_polygon(e, "collision") for e in self.collision_entities
        ]
        self._tree = STRtree(self.collision_polygons) if self.collision_polygons else None

        lidar_polys = [
            entity_world_polygon(e, "lidar") for e in world.entities if e.flags.lidar_visible
        ]
        if lidar_polys:
            self.lidar_segments = np.vstack([_polygon_segments(p) for p in lidar_polys])
        else:
            self.lidar_segments = np.zeros((0, 4), dtype=np.float64)

    def collides_circle(self, x: float, y: float, radius: float) -> bool:
        """True if a disc at (x, y) intersects any collidable polygon."""
        if self._tree is None:
            return False
        hits = self._tree.query(Point(x, y), predicate="dwithin", distance=radius)
        return len(hits) > 0

    def clearance(self, x: float, y: float, max_dist: float = np.inf) -> float:
        """Distance from (x, y) to the nearest collidable polygon."""
        if self._tree is None:
            return float(max_dist)
        idx = self._tree.nearest(Point(x, y))
        return float(shapely.distance(self.collision_polygons[idx], Point(x, y)))
