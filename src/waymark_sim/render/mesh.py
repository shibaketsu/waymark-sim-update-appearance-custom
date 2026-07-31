"""World -> trimesh meshes (shared by the viser viewer and the pyrender scene).

The 2D footprints are the single source of truth; 3D geometry is derived by
extruding them to the entity height.
"""

from __future__ import annotations

import numpy as np
import trimesh
from shapely.geometry import Polygon

from waymark_sim.core.types import Entity, World
from waymark_sim.render.architecture import architecture_meshes
from waymark_sim.render.assets import entity_asset_meshes
from waymark_sim.render.config import QualityPreset, quality_preset
from waymark_sim.render.dressing import dressing_meshes
from waymark_sim.render.fixtures import fixture_meshes
from waymark_sim.render.materials import photo_material, photo_spec, procedural_material
from waymark_sim.render.signs import entity_signs
from waymark_sim.render.textures import (
    checker_texture,
    floor_texture,
    floor_texture_kind,
    texture_image,
    texture_seed,
    texture_tile_meters,
)

DEFAULT_COLOR = (0.65, 0.65, 0.65)


def _prism_uv(mesh: trimesh.Trimesh, scale: float = 1.0) -> np.ndarray:
    """Box-projected UVs for an extruded prism (call after unmerge_vertices()).

    Caps get planar XY UVs; side walls get u along the horizontal tangent
    (z cross n) and v along z, so the texture neither stretches with height
    nor shears across a planar side face. `scale` is meters per texture tile.
    """
    v = mesh.vertices
    uv = np.zeros((len(v), 2))
    corners = mesh.faces.ravel()
    fn = np.repeat(mesh.face_normals, 3, axis=0)  # per-corner face normal
    top = np.abs(fn[:, 2]) > 0.5
    uv[corners[top]] = v[corners[top]][:, :2] / scale
    side = ~top
    tangent = np.stack([-fn[side, 1], fn[side, 0]], axis=1)
    sv = v[corners[side]]
    uv[corners[side], 0] = (sv[:, :2] * tangent).sum(axis=1) / scale
    uv[corners[side], 1] = sv[:, 2] / scale
    return uv


def entity_mesh(
    entity: Entity,
    purpose: str = "visual",
    *,
    preset: QualityPreset | None = None,
    seed: int = 0,
) -> trimesh.Trimesh:
    """Extruded, world-frame, colored (and optionally textured) mesh."""
    preset = preset or quality_preset("high")
    poly = Polygon(entity.local_polygon(purpose))
    mesh = trimesh.creation.extrude_polygon(poly, height=max(entity.height, 1e-3))
    x, y, yaw = entity.pose
    transform = trimesh.transformations.rotation_matrix(yaw, [0, 0, 1])
    transform[:3, 3] = [x, y, entity.z_offset]
    rgb = entity.color_rgb or DEFAULT_COLOR
    if purpose == "visual" and entity.texture:
        # UVs are computed in the local frame (before the pose transform) so
        # the texture is pose-invariant; unmerge first because extrude_polygon
        # shares vertices between caps and walls, which would conflict.
        mesh.unmerge_vertices()
        photo = photo_spec(entity.category, entity.id, seed)
        if photo is not None:
            scale = photo.tile_m
            material = photo_material(
                photo,
                entity.category,
                tuple(rgb),
                max_px=preset.photo_texture_px,
                pbr_maps=preset.pbr_maps,
            )
        else:
            # Metres per tile comes from the texture kind, so brick courses and
            # facade windows come out at their real size instead of being
            # stretched to whatever the object happens to be tall. Layout-style
            # patterns (shelf boards, machine fronts) still span the object --
            # see TEXTURE_TILE_M.
            scale = texture_tile_meters(entity.texture, entity.height)
            material = procedural_material(
                texture_image(
                    entity.texture,
                    tuple(rgb),
                    texture_seed(entity.id, entity.texture),
                    px=preset.entity_texture_px,
                ),
                entity.category,
            )
        mesh.visual = trimesh.visual.TextureVisuals(uv=_prism_uv(mesh, scale), material=material)
        mesh.apply_transform(transform)
        return mesh
    mesh.apply_transform(transform)
    rgba = np.array([*(int(c * 255) for c in rgb), 255], dtype=np.uint8)
    mesh.visual.face_colors = np.tile(rgba, (len(mesh.faces), 1))
    return mesh


def world_meshes(
    world: World, purpose: str = "visual", *, quality: str = "high"
) -> dict[str, list[trimesh.Trimesh]]:
    """Meshes for all camera-visible entities, keyed by entity id.

    Each value is a list: a textured GLB asset yields one submesh per material
    (tagged metadata["smooth"]), a parametric fixture one mesh per finish, and
    everything else a single extruded prism.
    Assets and sign boards (tagged metadata["sign"]) apply to the visual
    purpose only and assets fall back to the prism when the GLB is not
    downloaded, so collision/lidar/semantic geometry never changes.

    `quality` only ever adds render-time detail. It cannot reach the entities
    themselves, so the serialized world, the occupancy grid, the nav graph and
    the floor map are identical at every quality level.
    """
    preset = quality_preset(quality)
    out: dict[str, list[trimesh.Trimesh]] = {}
    for e in world.entities:
        if not (e.flags.camera_visible and e.height > 0.001):
            continue
        meshes = None
        if purpose == "visual":
            # A real photoscan wins; parametric fixtures are next, because they
            # know the entity's own dimensions and can be filled with stock;
            # everything else falls back to the textured prism.
            meshes = entity_asset_meshes(e) or fixture_meshes(e, preset, world.seed)
        out[e.id] = meshes if meshes else [entity_mesh(e, purpose, preset=preset, seed=world.seed)]
        if purpose == "visual":
            out[e.id] = out[e.id] + entity_signs(e)
    if purpose == "visual":
        # New keys only, never appended under an entity id, so every consumer
        # that groups meshes by entity keeps working unchanged.
        out.update(architecture_meshes(world, preset))
        out.update(dressing_meshes(world, preset))
    return out


def ground_mesh(world: World, *, quality: str = "high") -> trimesh.Trimesh:
    """Textured ground quad shared by the pyrender scene and the viser viewer:
    per-recipe floor texture, checkerboard fallback. Kept GL-free here so both
    the renderer and the browser mirror derive their floor from one place."""
    xmin, ymin, xmax, ymax = world.bounds
    pad = 2.0
    w, d = xmax - xmin + 2 * pad, ymax - ymin + 2 * pad
    vertices = np.array(
        [
            [xmin - pad, ymin - pad, 0.0],
            [xmax + pad, ymin - pad, 0.0],
            [xmax + pad, ymax + pad, 0.0],
            [xmin - pad, ymax + pad, 0.0],
        ]
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    preset = quality_preset(quality)
    outdoor = bool(world.config.get("outdoor", False))
    photo = photo_spec(f"floor/{world.recipe}", world.recipe, world.seed)
    if photo is not None:
        material = photo_material(
            photo, "path", None, max_px=preset.photo_texture_px, pbr_maps=preset.pbr_maps
        )
        return _ground_quad(vertices, faces, w, d, photo.tile_m, material)
    img = floor_texture(world.recipe, outdoor, px=preset.floor_texture_px)
    # Same metres-per-tile table the entities use, so a floor tile is the same
    # size whether it is the ground quad or a `path` decal on top of it. The
    # checker fallback is already 1 m tiles, so let it repeat every 16 m.
    kind = floor_texture_kind(world.recipe)
    repeat = texture_tile_meters(kind, 0.0) if kind is not None else 16.0
    if img is None:
        img = checker_texture(a=168, b=178) if outdoor else checker_texture()
    return _ground_quad(vertices, faces, w, d, repeat, procedural_material(img, "path"))


def _ground_quad(vertices, faces, w: float, d: float, repeat: float, material) -> trimesh.Trimesh:
    uv = np.array([[0, 0], [w / repeat, 0], [w / repeat, d / repeat], [0, d / repeat]])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    return mesh
