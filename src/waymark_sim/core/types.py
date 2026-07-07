"""Core data model: the 2D footprint world is the single source of truth.

All dataclasses hold only plain Python scalars/tuples/dicts so that
YAML/JSON serialization and equality-based determinism tests are trivial.
Derived geometry (shapely polygons, LiDAR segment arrays) lives in
:mod:`waymark_sim.core.world_index`, never here.

Coordinate conventions follow REP-103: x forward, y left, yaw counter-clockwise,
SI units and radians throughout.
"""

from __future__ import annotations

from dataclasses import dataclass, field

Vec2 = tuple[float, float]
Pose = tuple[float, float, float]  # (x, y, yaw)

# Purposes for per-entity geometry overrides.
GEOM_PURPOSES = ("collision", "lidar", "visual", "semantic")


@dataclass(frozen=True)
class EntityFlags:
    collidable: bool = True
    lidar_visible: bool = True
    camera_visible: bool = True
    floorplan_visible: bool = True


@dataclass(frozen=True)
class Entity:
    """A static object defined by a 2D footprint extruded to `height`.

    `footprint` is a CCW polygon in the entity's local frame; `pose` places it
    in the world frame. Use `geom_overrides[purpose]` to substitute a different
    local polygon for one of GEOM_PURPOSES (default: the footprint).
    """

    id: str
    category: str
    pose: Pose
    footprint: tuple[Vec2, ...]
    height: float
    z_offset: float = 0.0
    names: dict[str, str] = field(default_factory=dict)  # lang -> display name
    color_rgb: tuple[float, float, float] | None = None
    texture: str | None = None
    mesh_asset: str | None = None  # "category/variant" ref into assets/meshes/manifest.yaml
    flags: EntityFlags = field(default_factory=EntityFlags)
    semantics: dict[str, str] = field(default_factory=dict)
    is_landmark: bool = False
    geom_overrides: dict[str, tuple[Vec2, ...]] = field(default_factory=dict)

    def local_polygon(self, purpose: str = "collision") -> tuple[Vec2, ...]:
        return self.geom_overrides.get(purpose, self.footprint)

    def name(self, lang: str = "en") -> str:
        return self.names.get(lang) or self.names.get("en") or self.id


@dataclass(frozen=True)
class PolygonSpec:
    """Polygon with holes, world frame. Used for navigable space."""

    exterior: tuple[Vec2, ...]
    holes: tuple[tuple[Vec2, ...], ...] = ()


@dataclass(frozen=True)
class Region:
    """Named area used for instructions ("near the entrance") and semantics."""

    id: str
    polygon: tuple[Vec2, ...]
    names: dict[str, str] = field(default_factory=dict)

    def name(self, lang: str = "en") -> str:
        return self.names.get(lang) or self.names.get("en") or self.id


@dataclass(frozen=True)
class GoalSpec:
    pose: Pose
    radius: float = 0.5
    entity_id: str | None = None


@dataclass(frozen=True)
class Instruction:
    text: str
    lang: str = "en"
    goal_index: int = 0
    texts: dict[str, str] = field(default_factory=dict)  # all languages, lang -> text


@dataclass(frozen=True)
class GraphNodeSpec:
    id: str
    xy: Vec2
    kind: str = "junction"  # junction | endpoint | landmark_front | region
    entity_id: str | None = None


@dataclass(frozen=True)
class GraphSpec:
    """Structural nav graph provided by a recipe (nav_graph_hint)."""

    nodes: tuple[GraphNodeSpec, ...]
    edges: tuple[tuple[str, str], ...]


@dataclass
class World:
    schema_version: int
    world_id: str
    recipe: str
    seed: int
    config: dict
    bounds: tuple[float, float, float, float]  # (xmin, ymin, xmax, ymax)
    entities: list[Entity]
    navigable: list[PolygonSpec]
    regions: list[Region]
    spawn: Pose
    goals: list[GoalSpec]
    robot_radius: float = 0.30
    instruction: Instruction | None = None
    nav_graph_hint: GraphSpec | None = None
    meta: dict = field(default_factory=dict)

    def entity(self, entity_id: str) -> Entity:
        for e in self.entities:
            if e.id == entity_id:
                return e
        raise KeyError(entity_id)

    @property
    def landmarks(self) -> list[Entity]:
        return [e for e in self.entities if e.is_landmark]

    @property
    def goal(self) -> GoalSpec:
        idx = self.instruction.goal_index if self.instruction is not None else 0
        return self.goals[idx]
