"""Shared geometry builders used by recipes and test fixtures."""

from __future__ import annotations

import numpy as np
from shapely.geometry import MultiPolygon, Point, Polygon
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


SPAWN_MARGIN = 0.10  # extra clearance beyond robot_radius so spawn isn't wedged against a wall


def random_free_pose(
    interior: Polygon,
    entities: list[Entity],
    rng: np.random.Generator,
    robot_radius: float,
    max_attempts: int = 200,
) -> Pose:
    """Uniform-random pose in the navigable free space, eroded by the robot
    radius so the sampled point isn't wedged against a wall or obstacle.

    Call with the dedicated `named_rng(seed, "spawn", attempt)` substream, and
    *before* clutter is placed: clutter draws from its own separate stream and
    is placed with this pose in its `avoid` list, so it can never change where
    this lands (mirrors the "purely additive" guarantee `place_clutter`
    already gives goals).
    """
    obstacles = [entity_world_polygon(e, "collision") for e in entities if e.flags.collidable]
    free = interior.difference(unary_union(obstacles)) if obstacles else interior

    # Erode by robot radius (+ margin) so spawn is comfortably inside free space.
    safe = free.buffer(-(robot_radius + SPAWN_MARGIN))
    if safe.is_empty:
        safe = free.buffer(-robot_radius)
    if safe.is_empty:
        safe = free

    minx, miny, maxx, maxy = safe.bounds
    bbox_area = max(0.0, (maxx - minx) * (maxy - miny))
    ratio = float(safe.area) / bbox_area if bbox_area > 0 else 0.0
    attempts = (
        max_attempts if ratio <= 0 else min(50_000, max(max_attempts, int(np.ceil(15.0 / ratio))))
    )

    for _ in range(attempts):
        x, y = float(rng.uniform(minx, maxx)), float(rng.uniform(miny, maxy))
        if safe.contains(Point(x, y)):
            return (x, y, float(rng.uniform(-np.pi, np.pi)))
    rp = safe.representative_point()
    return (float(rp.x), float(rp.y), float(rng.uniform(-np.pi, np.pi)))


def goal_in_front(entity: Entity, robot_radius: float, clearance: float = 0.4) -> GoalSpec:
    """Goal pose in front of an entity (convention: local +x is the front)."""
    front_extent = max(x for x, _ in entity.local_polygon("collision"))
    dist = front_extent + robot_radius + clearance
    x, y, yaw = entity.pose
    gx, gy = x + dist * np.cos(yaw), y + dist * np.sin(yaw)
    gyaw = float(np.arctan2(np.sin(yaw + np.pi), np.cos(yaw + np.pi)))  # face the entity
    return GoalSpec(pose=(float(gx), float(gy), gyaw), radius=0.5, entity_id=entity.id)


# Floor clutter: bins, hydrants and wet-floor signs placed against the faces of
# things that are already there.
#
# These are real entities, not render-time dressing, because the robot can hit
# them. Anything the camera shows and the LiDAR does not is a sim-to-real
# defect, not a purity concern -- the oracle would plan straight through a bin
# a policy can plainly see.
CLUTTER_STANDOFF = 0.18  # gap between a host face and the clutter behind it
CLUTTER_MIN_COMPONENT_M2 = 0.5  # ignore slivers when counting free-space parts
CLUTTER_GOAL_CLEARANCE = 0.55  # keep-out radius around every landmark goal pose


def _free_components(free) -> int:
    """Number of navigable pieces worth calling a piece."""
    parts = free.geoms if isinstance(free, MultiPolygon) else [free]
    return sum(1 for p in parts if p.area > CLUTTER_MIN_COMPONENT_M2)


def place_clutter(
    entities: list[Entity],
    interior: Polygon,
    rng: np.random.Generator,
    robot_radius: float,
    specs: list[tuple[str, float, float, float]],
    count: int,
    host_categories: tuple[str, ...],
    avoid: list[Vec2] | None = None,
) -> list[Entity]:
    """Up to `count` clutter entities hugging the faces of existing hosts.

    Call with a *dedicated* named RNG substream (`named_rng(seed, "clutter",
    attempt)`). Using a fresh stream rather than an existing one is what keeps
    this purely additive: every draw the recipe already made is untouched, so
    adding clutter cannot move a single wall, store or goal on any seed.

    A candidate that would split the navigable region is **dropped, never
    retried**. Bumping the generation `attempt` counter would reshuffle every
    stream for that seed and change the whole layout, which is precisely what
    this is written to avoid.

    `specs` are `(category, width, depth, height)`; the caller supplies them so
    a supermarket does not sprout fire hydrants.

    `avoid` are the landmark goal poses. Without them a bin parked in front of
    a fridge makes that fridge's goal unreachable and `validate_world` quietly
    drops it from the episode pool -- measured on supermarket seed 0, which
    lost `fridge_1`. Clutter is meant to add obstacles, not delete goals.
    """
    if not specs or count <= 0:
        return []
    obstacles = [entity_world_polygon(e, "collision") for e in entities if e.flags.collidable]
    free = interior.difference(unary_union(obstacles)) if obstacles else interior
    baseline = _free_components(free)
    hosts = [e for e in entities if e.category in host_categories and e.flags.collidable]
    if not hosts:
        return []

    placed: list[Entity] = []
    for attempt in range(count * 12):
        if len(placed) >= count:
            break
        host = hosts[int(rng.integers(len(hosts)))]
        category, width, depth, height = specs[int(rng.integers(len(specs)))]
        local = host.local_polygon("collision")
        xs, ys = [p[0] for p in local], [p[1] for p in local]
        # Along the host's front face, offset outward into the open floor. A
        # face narrower than the inset (a 0.5 m pillar) collapses to its centre.
        lo, hi = min(ys) + width / 2, max(ys) - width / 2
        along = float(rng.uniform(lo, hi)) if hi > lo else float((lo + hi) / 2)
        out = max(xs) + CLUTTER_STANDOFF + width / 2
        yaw = host.pose[2]
        cx = host.pose[0] + out * np.cos(yaw) - along * np.sin(yaw)
        cy = host.pose[1] + out * np.sin(yaw) + along * np.cos(yaw)
        candidate = box_entity(
            f"clutter_{len(placed)}",
            category,
            (float(cx), float(cy), float(yaw + np.pi)),
            width,
            depth,
            height=height,
        )
        solid = entity_world_polygon(candidate, "collision")
        keep_out = robot_radius + CLUTTER_GOAL_CLEARANCE
        if any(solid.distance(Point(g)) < keep_out for g in avoid or ()):
            continue
        # Containment is tested on the footprint itself. Testing the
        # robot-inflated blob instead would reject every candidate: the whole
        # point is that clutter hugs a host, so an inflation wider than the
        # standoff always overlaps the thing it is standing against.
        if not free.contains(solid.buffer(0.05)):
            continue
        # Connectivity, though, is a question about the robot: what matters is
        # whether a robot-sized disc can still get past on both sides.
        remaining = free.difference(solid.buffer(robot_radius + 0.05))
        if _free_components(remaining) != baseline:
            continue  # this one would pinch the corridor in two
        free = free.difference(solid)
        placed.append(candidate)
        del attempt
    return placed
