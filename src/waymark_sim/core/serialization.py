"""World <-> YAML/JSON serialization.

Explicit converters (no dataclasses.asdict magic): tuples become lists on
disk and are converted back to tuples on load, so that
`world_from_yaml(world_to_yaml(w)) == w` holds exactly. PyYAML emits floats
via repr, which round-trips exactly.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from waymark_sim.core.types import (
    Entity,
    EntityFlags,
    GoalSpec,
    GraphNodeSpec,
    GraphSpec,
    Instruction,
    PolygonSpec,
    Region,
    World,
)

SCHEMA_VERSION = 1


def _ring(points) -> list[list[float]]:
    return [[float(x), float(y)] for x, y in points]


def _ring_t(points) -> tuple[tuple[float, float], ...]:
    return tuple((float(x), float(y)) for x, y in points)


def _entity_to_dict(e: Entity) -> dict:
    d: dict = {
        "id": e.id,
        "category": e.category,
        "pose": [float(v) for v in e.pose],
        "footprint": _ring(e.footprint),
        "height": float(e.height),
    }
    if e.z_offset:
        d["z_offset"] = float(e.z_offset)
    if e.names:
        d["names"] = dict(e.names)
    if e.color_rgb is not None:
        d["color_rgb"] = [float(v) for v in e.color_rgb]
    if e.texture is not None:
        d["texture"] = e.texture
    if e.mesh_asset is not None:
        d["mesh_asset"] = e.mesh_asset
    if e.flags != EntityFlags():
        d["flags"] = {
            "collidable": e.flags.collidable,
            "lidar_visible": e.flags.lidar_visible,
            "camera_visible": e.flags.camera_visible,
            "floorplan_visible": e.flags.floorplan_visible,
        }
    if e.semantics:
        d["semantics"] = dict(e.semantics)
    if e.is_landmark:
        d["is_landmark"] = True
    if e.geom_overrides:
        d["geom_overrides"] = {k: _ring(v) for k, v in e.geom_overrides.items()}
    return d


def _entity_from_dict(d: dict) -> Entity:
    flags = EntityFlags(**d["flags"]) if "flags" in d else EntityFlags()
    return Entity(
        id=d["id"],
        category=d["category"],
        pose=tuple(float(v) for v in d["pose"]),
        footprint=_ring_t(d["footprint"]),
        height=float(d["height"]),
        z_offset=float(d.get("z_offset", 0.0)),
        names=dict(d.get("names", {})),
        color_rgb=tuple(float(v) for v in d["color_rgb"]) if "color_rgb" in d else None,
        texture=d.get("texture"),
        mesh_asset=d.get("mesh_asset"),
        flags=flags,
        semantics=dict(d.get("semantics", {})),
        is_landmark=bool(d.get("is_landmark", False)),
        geom_overrides={k: _ring_t(v) for k, v in d.get("geom_overrides", {}).items()},
    )


def world_to_dict(world: World) -> dict:
    d: dict = {
        "schema_version": world.schema_version,
        "world_id": world.world_id,
        "recipe": world.recipe,
        "seed": world.seed,
        "config": world.config,
        "bounds": [float(v) for v in world.bounds],
        "robot_radius": float(world.robot_radius),
        "spawn": [float(v) for v in world.spawn],
        "entities": [_entity_to_dict(e) for e in world.entities],
        "navigable": [
            {"exterior": _ring(p.exterior), "holes": [_ring(h) for h in p.holes]}
            for p in world.navigable
        ],
        "regions": [
            {"id": r.id, "polygon": _ring(r.polygon), "names": dict(r.names)} for r in world.regions
        ],
        "goals": [
            {
                "pose": [float(v) for v in g.pose],
                "radius": float(g.radius),
                "entity_id": g.entity_id,
            }
            for g in world.goals
        ],
        "meta": world.meta,
    }
    if world.instruction is not None:
        ins = world.instruction
        d["instruction"] = {
            "text": ins.text,
            "lang": ins.lang,
            "goal_index": ins.goal_index,
            "texts": dict(ins.texts),
        }
    if world.nav_graph_hint is not None:
        d["nav_graph_hint"] = {
            "nodes": [
                {"id": n.id, "xy": [float(n.xy[0]), float(n.xy[1])], "kind": n.kind}
                | ({"entity_id": n.entity_id} if n.entity_id else {})
                for n in world.nav_graph_hint.nodes
            ],
            "edges": [[a, b] for a, b in world.nav_graph_hint.edges],
        }
    return d


def world_from_dict(d: dict) -> World:
    instruction = None
    if "instruction" in d:
        i = d["instruction"]
        instruction = Instruction(
            text=i["text"],
            lang=i.get("lang", "en"),
            goal_index=int(i.get("goal_index", 0)),
            texts=dict(i.get("texts", {})),
        )
    hint = None
    if "nav_graph_hint" in d:
        h = d["nav_graph_hint"]
        hint = GraphSpec(
            nodes=tuple(
                GraphNodeSpec(
                    id=n["id"],
                    xy=(float(n["xy"][0]), float(n["xy"][1])),
                    kind=n.get("kind", "junction"),
                    entity_id=n.get("entity_id"),
                )
                for n in h["nodes"]
            ),
            edges=tuple((a, b) for a, b in h["edges"]),
        )
    return World(
        schema_version=int(d["schema_version"]),
        world_id=d["world_id"],
        recipe=d["recipe"],
        seed=int(d["seed"]),
        config=dict(d["config"]),
        bounds=tuple(float(v) for v in d["bounds"]),
        entities=[_entity_from_dict(e) for e in d["entities"]],
        navigable=[
            PolygonSpec(
                exterior=_ring_t(p["exterior"]),
                holes=tuple(_ring_t(h) for h in p.get("holes", [])),
            )
            for p in d["navigable"]
        ],
        regions=[
            Region(id=r["id"], polygon=_ring_t(r["polygon"]), names=dict(r.get("names", {})))
            for r in d["regions"]
        ],
        spawn=tuple(float(v) for v in d["spawn"]),
        goals=[
            GoalSpec(
                pose=tuple(float(v) for v in g["pose"]),
                radius=float(g["radius"]),
                entity_id=g.get("entity_id"),
            )
            for g in d["goals"]
        ],
        robot_radius=float(d["robot_radius"]),
        instruction=instruction,
        nav_graph_hint=hint,
        meta=dict(d.get("meta", {})),
    )


def world_to_yaml(world: World) -> str:
    return yaml.safe_dump(world_to_dict(world), sort_keys=False, allow_unicode=True)


def world_from_yaml(text: str) -> World:
    return world_from_dict(yaml.safe_load(text))


def world_to_json(world: World) -> str:
    return json.dumps(world_to_dict(world), sort_keys=True, ensure_ascii=False, indent=1)


def save_world(world: World, path: Path | str) -> None:
    Path(path).write_text(world_to_yaml(world))


def load_world(path: Path | str) -> World:
    return world_from_yaml(Path(path).read_text())
