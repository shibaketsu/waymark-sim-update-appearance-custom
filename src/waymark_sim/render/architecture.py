"""Render-time-only architecture derived from the same 2D footprints.

Extruded prisms give a world its layout but none of the cues that make a place
read as built: an indoor scene with no ceiling shows sky above the walls, a wall
with no skirting board reads as a slab, and a shop with no glazing or doorway
reads as a box with a sign on it.

Everything here is derived from footprints that already exist and is emitted for
`purpose == "visual"` only. It never becomes an `Entity`, so collision, lidar,
the occupancy grid, the nav graph, the floor map and the serialized world are
all untouched -- see `tests/test_architecture.py`.

Keys are namespaced under `_arch/`. Entity ids never contain a slash, so these
can never collide, and `renderer.set_world` and viser's `partition_world_meshes`
keep treating the mesh dict as opaque.
"""

from __future__ import annotations

import numpy as np
import trimesh
from shapely.geometry import Polygon

from waymark_sim.core.types import World
from waymark_sim.render.config import QualityPreset
from waymark_sim.render.facade import facade_meshes
from waymark_sim.render.lighting import ceiling_height, lighting_rig
from waymark_sim.render.materials import photo_material, photo_spec, procedural_material
from waymark_sim.render.prims import colored, slab
from waymark_sim.render.textures import texture_image, texture_seed, texture_tile_meters

ARCH_PREFIX = "_arch/"
ARCH_TAG = "arch"

CEILING_TILE_M = 4.0  # ceiling panel size; also keeps per-node light choice local
CEILING_COLOR = (0.88, 0.88, 0.86)
CEILING_SLOT = "arch/ceiling"
TRIM_SHADE = 0.62  # skirting/cornice darkening applied to the wall's own colour
SKIRTING_H = 0.12
CORNICE_H = 0.09


def _colored(mesh: trimesh.Trimesh, rgb) -> trimesh.Trimesh:
    return colored(mesh, rgb, ARCH_TAG)


def _slab(center_xy, extents_xy, z0: float, z1: float, rgb) -> trimesh.Trimesh:
    return slab(center_xy, extents_xy, z0, z1, rgb, ARCH_TAG)


def architecture_meshes(world: World, preset: QualityPreset) -> dict[str, list[trimesh.Trimesh]]:
    """Architecture meshes for a world, keyed by `_arch/...`."""
    if not preset.architecture:
        return {}
    out: dict[str, list[trimesh.Trimesh]] = {}
    outdoor = bool(world.config.get("outdoor", False))
    if not outdoor and preset.ceiling:
        out.update(_ceiling(world, preset))
    out.update(_wall_trim(world))
    out.update(_storefronts(world, preset))
    return out


# -- indoor ceiling ------------------------------------------------------------


def _ceiling(world: World, preset: QualityPreset) -> dict[str, list[trimesh.Trimesh]]:
    """Tiled ceiling panels plus lit fixture panels under the rig's point lights.

    Tiled rather than one quad because pyrender picks the nearest lights **per
    mesh node**: a single ceiling would resolve one lighting solution for the
    whole room, and the fixtures would stop reading as local.
    """
    z = ceiling_height(world)
    if z <= 0.1:
        return {}
    xmin, ymin, xmax, ymax = world.bounds
    out: dict[str, list[trimesh.Trimesh]] = {}
    # A photographed lay-in ceiling grid, falling back to the procedural tile
    # generator when nothing has been fetched. `arch/ceiling` is a pseudo-slot:
    # the ceiling is render-time architecture, never an entity.
    photo = photo_spec(CEILING_SLOT, "ceiling", world.seed)
    if photo is not None:
        tile_m = photo.tile_m
        material = photo_material(
            photo,
            "ceiling",
            None,
            max_px=preset.photo_texture_px,
            pbr_maps=preset.pbr_maps,
        )
    else:
        kind = "tile"
        tile_m = texture_tile_meters(kind, 0.0)
        material = procedural_material(
            texture_image(
                kind, CEILING_COLOR, texture_seed("ceiling", kind), px=preset.entity_texture_px
            ),
            "ceiling",
        )
    nx = max(1, int(np.ceil((xmax - xmin) / CEILING_TILE_M)))
    ny = max(1, int(np.ceil((ymax - ymin) / CEILING_TILE_M)))
    for i in range(nx):
        for j in range(ny):
            x0 = xmin + (xmax - xmin) * i / nx
            x1 = xmin + (xmax - xmin) * (i + 1) / nx
            y0 = ymin + (ymax - ymin) * j / ny
            y1 = ymin + (ymax - ymin) * (j + 1) / ny
            out[f"{ARCH_PREFIX}ceiling/{i}_{j}"] = [
                _ceiling_tile(x0, y0, x1, y1, z, material, tile_m)
            ]
    fixtures = lighting_rig(world, preset).fixtures
    if fixtures:
        out[f"{ARCH_PREFIX}fixtures"] = [_fixture_panel(p) for p in fixtures]
    return out


def _ceiling_tile(x0, y0, x1, y1, z, material, tile_m: float) -> trimesh.Trimesh:
    """Downward-facing textured quad (winding reversed so the normal is -z)."""
    vertices = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
    faces = np.array([[0, 2, 1], [0, 3, 2]])
    uv = np.array(
        [
            [x0 / tile_m, y0 / tile_m],
            [x1 / tile_m, y0 / tile_m],
            [x1 / tile_m, y1 / tile_m],
            [x0 / tile_m, y1 / tile_m],
        ]
    )
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    mesh.metadata[ARCH_TAG] = True
    return mesh


def _fixture_panel(position) -> trimesh.Trimesh:
    """A lit panel giving the rig's ceiling point lights a visible source.

    `emissiveFactor` is 1.0 and nothing else: pyrender's fragment shader adds
    `emissive * material.emissive_factor`, so the factor is applied twice and
    any fractional value comes out squared.
    """
    x, y, z = position
    box = trimesh.creation.box(extents=[1.2, 0.3, 0.06])
    box.apply_translation([x, y, z - 0.05])
    material = trimesh.visual.material.PBRMaterial(
        baseColorFactor=[1.0, 0.98, 0.94, 1.0],
        emissiveFactor=[1.0, 1.0, 1.0],
        roughnessFactor=0.4,
        metallicFactor=0.0,
    )
    box.visual = trimesh.visual.TextureVisuals(material=material)
    box.metadata[ARCH_TAG] = True
    return box


# -- wall trim -----------------------------------------------------------------


def _wall_trim(world: World) -> dict[str, list[trimesh.Trimesh]]:
    """Skirting board and cornice on every wall: the cheapest cue that a room is
    a room rather than a slab."""
    out: dict[str, list[trimesh.Trimesh]] = {}
    for entity in world.entities:
        if entity.category != "wall" or not entity.flags.camera_visible:
            continue
        rgb = tuple(c * TRIM_SHADE for c in (entity.color_rgb or (0.7, 0.7, 0.7)))
        poly = Polygon(entity.local_polygon("visual")).buffer(0.02, join_style=2)
        if poly.is_empty:
            continue
        bands = ((0.0, SKIRTING_H), (entity.height - CORNICE_H, entity.height))
        meshes = []
        for z0, z1 in bands:
            band = trimesh.creation.extrude_polygon(poly, height=z1 - z0)
            band.apply_translation([0.0, 0.0, z0])
            meshes.append(_colored(band, rgb))
        transform = trimesh.transformations.rotation_matrix(entity.pose[2], [0, 0, 1])
        transform[:3, 3] = [entity.pose[0], entity.pose[1], entity.z_offset]
        for mesh in meshes:
            mesh.apply_transform(transform)
        out[f"{ARCH_PREFIX}trim/{entity.id}"] = meshes
    return out


# -- storefronts ---------------------------------------------------------------


def _storefronts(world: World, preset: QualityPreset) -> dict[str, list[trimesh.Trimesh]]:
    """Dispatch to `facade`, which owns the geometry.

    The loop stays here so the `_arch/` namespacing invariant is still provable
    in one file. Recipes guarantee local +x is the front
    (`gen.common.goal_in_front`), which is what `facade` relies on.
    """
    out: dict[str, list[trimesh.Trimesh]] = {}
    for entity in world.entities:
        if entity.category not in ("store", "building") or not entity.flags.camera_visible:
            continue
        meshes = facade_meshes(entity, preset, seed=world.seed)
        if meshes:
            out[f"{ARCH_PREFIX}front/{entity.id}"] = meshes
    return out
