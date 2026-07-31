"""Render-time set dressing: the stock that makes a fixture look used.

An empty supermarket is the wrong image to train on. `fixtures` builds the
gondolas and cabinets; this module puts things on them -- boxed goods along
each deck, bottles behind the fridge doors, a till and a basket stack on the
counter, flowers on a flower bed.

None of it is an `Entity`. Every rule places items **on or inside the host's
own footprint**, which the host already occupies, so collision, LiDAR, the
occupancy grid, the nav graph, the floor map and the serialized world are all
untouched and provably so -- see `tests/test_dressing.py`. That argument is
exactly why free-standing clutter does *not* belong here: something the robot
could drive into has to be a real entity with a real footprint, or the camera
shows an obstacle the planner cannot see.

Keys are namespaced under `_dress/`, mirroring `_arch/`. Entity ids never
contain a slash, so they can never collide.
"""

from __future__ import annotations

import zlib

import numpy as np
import trimesh

from waymark_sim.core.types import Entity, World
from waymark_sim.render.config import QualityPreset
from waymark_sim.render.fixtures import shelf_board_heights
from waymark_sim.render.prims import merge_shaded

DRESS_PREFIX = "_dress/"
DRESS_TAG = "dress"

PRODUCT_FINISH = (0.62, 0.0)
PRODUCT_DEPTH = 0.72  # fraction of the deck depth a product run occupies
GAP_CHANCE = 0.12  # how often a slot is left empty, so the run is not a wall

# Department palettes. Packaged goods are printed card and plastic: brighter
# than the fixtures they sit on, which is what makes the aisle read as stocked
# rather than as a showroom. Keyed by `semantics["department"]`.
DEPARTMENT_PALETTE: dict[str, tuple[tuple[float, float, float], ...]] = {
    "produce": ((0.24, 0.45, 0.18), (0.72, 0.62, 0.16), (0.55, 0.16, 0.14)),
    "bakery": ((0.68, 0.48, 0.24), (0.85, 0.74, 0.52), (0.44, 0.28, 0.16)),
    "dairy": ((0.90, 0.90, 0.88), (0.32, 0.52, 0.78), (0.86, 0.78, 0.40)),
    "frozen": ((0.30, 0.52, 0.76), (0.82, 0.86, 0.90), (0.16, 0.30, 0.52)),
    "drinks": ((0.18, 0.36, 0.24), (0.68, 0.16, 0.14), (0.90, 0.62, 0.12)),
    "snacks": ((0.86, 0.58, 0.12), (0.72, 0.18, 0.20), (0.24, 0.30, 0.60)),
    "household": ((0.28, 0.48, 0.72), (0.90, 0.88, 0.82), (0.66, 0.68, 0.70)),
    "condiments": ((0.62, 0.20, 0.14), (0.80, 0.70, 0.22), (0.34, 0.28, 0.20)),
}
DEFAULT_PALETTE = ((0.72, 0.68, 0.60), (0.48, 0.52, 0.58), (0.80, 0.76, 0.66))

FLOWER_PALETTE = {
    "red": (0.68, 0.14, 0.16),
    "yellow": (0.88, 0.76, 0.18),
    "purple": (0.46, 0.24, 0.58),
    "white": (0.92, 0.92, 0.90),
}


def _rng(world_seed: int, host_id: str, slot: int) -> np.random.Generator:
    """crc32 over (seed, host, slot), the pattern used everywhere render-time
    randomness is needed. `slot` keeps one host's several groups independent;
    the world seed keeps two worlds from being dressed identically."""
    return np.random.default_rng(zlib.crc32(f"dress:{world_seed}:{host_id}:{slot}".encode()))


def _palette(entity: Entity) -> tuple[tuple[float, float, float], ...]:
    return DEPARTMENT_PALETTE.get(entity.semantics.get("department", ""), DEFAULT_PALETTE)


def _extent(entity: Entity) -> tuple[float, float, float]:
    poly = entity.local_polygon("visual")
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return max(xs) - min(xs), max(ys) - min(ys), entity.height


def _box(cx, cy, cz, sx, sy, sz) -> trimesh.Trimesh:
    box = trimesh.creation.box(extents=[max(sx, 1e-3), max(sy, 1e-3), max(sz, 1e-3)])
    box.apply_translation([cx, cy, cz])
    return box


def _pose_transform(entity: Entity) -> np.ndarray:
    transform = trimesh.transformations.rotation_matrix(entity.pose[2], [0, 0, 1])
    transform[:3, 3] = [entity.pose[0], entity.pose[1], entity.z_offset]
    return transform


# -- rules ---------------------------------------------------------------------


def _shelf_products(entity, preset, seed) -> dict[tuple, list[trimesh.Trimesh]]:
    """A run of jittered packages along every deck, both sides of the gondola.

    Deck heights come from `fixtures.shelf_board_heights` rather than a local
    guess, so the two modules cannot drift apart and leave stock floating.
    """
    lx, ly, _ = _extent(entity)
    palette = _palette(entity)
    groups: dict[tuple, list[trimesh.Trimesh]] = {}
    for slot, z in enumerate(shelf_board_heights(entity)):
        rng = _rng(seed, entity.id, slot)
        depth = (ly / 2 - 0.05) * PRODUCT_DEPTH
        for sign in (1, -1):
            n = max(1, int((lx - 0.12) / 0.16))
            width = (lx - 0.12) / n
            for i in range(n):
                if rng.random() < GAP_CHANCE:
                    continue
                height = float(rng.uniform(0.14, 0.30))
                inset = float(rng.uniform(0.0, 0.04))
                x = -lx / 2 + 0.06 + (i + 0.5) * width
                y = sign * (ly / 2 - 0.05 - depth / 2 - inset)
                rgb = tuple(palette[int(rng.integers(len(palette)))])
                groups.setdefault(rgb, []).append(
                    _box(x, y, z + 0.015 + height / 2, width * 0.88, depth, height)
                )
    return groups


def _fridge_stock(entity, preset, seed) -> dict[tuple, list[trimesh.Trimesh]]:
    """Rows of packs on the cabinet's internal decks.

    Placed just inside the glazing so they read through it, and only on the
    front half of the depth -- the back is never visible and would be wasted
    triangles.
    """
    lx, ly, h = _extent(entity)
    rng = _rng(seed, entity.id, 0)
    palette = _palette(entity)
    groups: dict[tuple, list[trimesh.Trimesh]] = {}
    for slot, z in enumerate((0.30, 0.80, 1.30)):
        if z > h - 0.35:
            break
        n = max(1, int((ly - 0.20) / 0.14))
        width = (ly - 0.20) / n
        for i in range(n):
            if rng.random() < GAP_CHANCE:
                continue
            height = float(rng.uniform(0.16, 0.26))
            y = -ly / 2 + 0.10 + (i + 0.5) * width
            rgb = tuple(palette[int(rng.integers(len(palette)))])
            groups.setdefault(rgb, []).append(
                _box(lx / 2 - 0.16, y, z + height / 2, 0.16, width * 0.86, height)
            )
        del slot
    return groups


def _counter_items(entity, preset, seed) -> dict[tuple, list[trimesh.Trimesh]]:
    """A stack of baskets and a couple of trays on the worktop."""
    lx, ly, h = _extent(entity)
    rng = _rng(seed, entity.id, 0)
    groups: dict[tuple, list[trimesh.Trimesh]] = {}
    baskets = int(rng.integers(3, 6))
    for i in range(baskets):
        groups.setdefault((0.24, 0.34, 0.52), []).append(
            _box(-0.02, -ly / 2 + 0.30, h + 0.04 + i * 0.07, lx * 0.5, 0.34, 0.07)
        )
    for i in range(2):
        y = ly / 2 - 0.35 - i * 0.45
        groups.setdefault((0.78, 0.74, 0.66), []).append(
            _box(0.0, y, h + 0.06, lx * 0.45, 0.28, 0.06)
        )
    return groups


def _bed_flowers(entity, preset, seed) -> dict[tuple, list[trimesh.Trimesh]]:
    """A scattered field of blooms in the bed's named colour.

    This is why `flower_bed` deliberately has no photo texture slot: the
    neutralise-then-tint path would give coloured mud where the instruction
    says "the red flower bed". Small tinted volumes read as flowers instead.
    """
    lx, ly, h = _extent(entity)
    rng = _rng(seed, entity.id, 0)
    rgb = FLOWER_PALETTE.get(entity.semantics.get("color", ""), (0.72, 0.30, 0.34))
    foliage = (0.20, 0.34, 0.16)
    groups: dict[tuple, list[trimesh.Trimesh]] = {}
    for _ in range(int(lx * ly * 26)):
        x = float(rng.uniform(-lx / 2 + 0.10, lx / 2 - 0.10))
        y = float(rng.uniform(-ly / 2 + 0.10, ly / 2 - 0.10))
        stem = float(rng.uniform(0.10, 0.22))
        groups.setdefault(foliage, []).append(_box(x, y, h + stem / 2, 0.03, 0.03, stem))
        groups.setdefault(rgb, []).append(_box(x, y, h + stem, 0.07, 0.07, 0.05))
    return groups


RULES = {
    "shelf": _shelf_products,
    "fridge_case": _fridge_stock,
    "service_counter": _counter_items,
    "flower_bed": _bed_flowers,
}


def dressing_meshes(world: World, preset: QualityPreset) -> dict[str, list[trimesh.Trimesh]]:
    """Clutter for every host with a rule, keyed by `_dress/<host id>`."""
    if not preset.dressing:
        return {}
    out: dict[str, list[trimesh.Trimesh]] = {}
    for entity in world.entities:
        rule = RULES.get(entity.category)
        if rule is None or not entity.flags.camera_visible:
            continue
        groups = rule(entity, preset, world.seed)
        transform = _pose_transform(entity)
        meshes = []
        for rgb, boxes in groups.items():
            mesh = merge_shaded(boxes, rgb, *PRODUCT_FINISH, DRESS_TAG)
            if mesh is not None:
                mesh.apply_transform(transform)
                meshes.append(mesh)
        if meshes:
            out[f"{DRESS_PREFIX}{entity.id}"] = meshes
    return out
