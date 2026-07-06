"""Shared geometry builders used by recipes and test fixtures."""

from __future__ import annotations

import numpy as np
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from waymark_sim.core.types import Entity, EntityFlags, GoalSpec, PolygonSpec, Pose, Vec2
from waymark_sim.core.world_index import entity_world_polygon


def rect_footprint(width: float, depth: float) -> tuple[Vec2, ...]:
    """CCW rectangle centered at the local origin: width along x, depth along y."""
    hw, hd = width / 2.0, depth / 2.0
    return ((-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd))


def box_entity(
    entity_id: str,
    category: str,
    pose: Pose,
    width: float,
    depth: float,
    height: float,
    **kwargs,
) -> Entity:
    return Entity(
        id=entity_id,
        category=category,
        pose=pose,
        footprint=rect_footprint(width, depth),
        height=height,
        **kwargs,
    )


def perimeter_walls(
    bounds: tuple[float, float, float, float],
    thickness: float = 0.2,
    height: float = 3.0,
    id_prefix: str = "wall",
    **kwargs,
) -> list[Entity]:
    """Four wall entities just inside `bounds` (xmin, ymin, xmax, ymax).

    The wall centerlines sit half a thickness inside the bounds, so the outer
    wall faces coincide with the bounds rectangle.
    """
    xmin, ymin, xmax, ymax = bounds
    w, d = xmax - xmin, ymax - ymin
    t = thickness
    cx, cy = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
    flags = kwargs.pop("flags", EntityFlags())
    specs = [
        (f"{id_prefix}_s", (cx, ymin + t / 2, 0.0), w, t),
        (f"{id_prefix}_n", (cx, ymax - t / 2, 0.0), w, t),
        (f"{id_prefix}_w", (xmin + t / 2, cy, 0.0), t, d - 2 * t),
        (f"{id_prefix}_e", (xmax - t / 2, cy, 0.0), t, d - 2 * t),
    ]
    return [
        box_entity(eid, "wall", pose, width, depth, height, flags=flags, **kwargs)
        for eid, pose, width, depth in specs
    ]


def polygon_specs_from_shapely(geom, decimals: int = 6) -> list[PolygonSpec]:
    """Shapely (Multi)Polygon -> PolygonSpec list (open rings, rounded coords)."""

    def ring(coords) -> tuple[Vec2, ...]:
        return tuple((round(float(x), decimals), round(float(y), decimals)) for x, y in coords[:-1])

    if isinstance(geom, Polygon):
        polys = [geom]
    elif isinstance(geom, MultiPolygon):
        polys = list(geom.geoms)
    else:  # GeometryCollection etc.
        polys = [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)]
    return [
        PolygonSpec(
            exterior=ring(p.exterior.coords), holes=tuple(ring(h.coords) for h in p.interiors)
        )
        for p in polys
        if not p.is_empty
    ]


def navigable_from_entities(
    interior: Polygon, entities: list[Entity], decimals: int = 6
) -> list[PolygonSpec]:
    """Free space = interior polygon minus all collidable footprints."""
    obstacles = [entity_world_polygon(e, "collision") for e in entities if e.flags.collidable]
    free = interior.difference(unary_union(obstacles)) if obstacles else interior
    return polygon_specs_from_shapely(free, decimals)


def goal_in_front(entity: Entity, robot_radius: float, clearance: float = 0.4) -> GoalSpec:
    """Goal pose in front of an entity (convention: local +x is the front)."""
    front_extent = max(x for x, _ in entity.local_polygon("collision"))
    dist = front_extent + robot_radius + clearance
    x, y, yaw = entity.pose
    gx, gy = x + dist * np.cos(yaw), y + dist * np.sin(yaw)
    gyaw = float(np.arctan2(np.sin(yaw + np.pi), np.cos(yaw + np.pi)))  # face the entity
    return GoalSpec(pose=(float(gx), float(gy), gyaw), radius=0.5, entity_id=entity.id)
