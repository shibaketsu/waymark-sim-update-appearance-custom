"""World -> trimesh meshes (shared by the viser viewer and the pyrender scene).

The 2D footprints are the single source of truth; 3D geometry is derived by
extruding them to the entity height.
"""

from __future__ import annotations

import numpy as np
import trimesh
from shapely.geometry import Polygon

from waymark_sim.core.types import Entity, World
from waymark_sim.render.assets import entity_asset_meshes
from waymark_sim.render.textures import texture_image, texture_seed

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


def entity_mesh(entity: Entity, purpose: str = "visual") -> trimesh.Trimesh:
    """Extruded, world-frame, colored (and optionally textured) mesh."""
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
        # One tile spans the full entity height so the pattern (shelf boards,
        # vending panel) reads as a unit rather than tiling within the object.
        scale = max(entity.height, 0.5)
        img = texture_image(entity.texture, tuple(rgb), texture_seed(entity.id, entity.texture))
        material = trimesh.visual.material.PBRMaterial(
            baseColorTexture=img, roughnessFactor=0.9, metallicFactor=0.0
        )
        mesh.visual = trimesh.visual.TextureVisuals(uv=_prism_uv(mesh, scale), material=material)
        mesh.apply_transform(transform)
        return mesh
    mesh.apply_transform(transform)
    rgba = np.array([*(int(c * 255) for c in rgb), 255], dtype=np.uint8)
    mesh.visual.face_colors = np.tile(rgba, (len(mesh.faces), 1))
    return mesh


def world_meshes(world: World, purpose: str = "visual") -> dict[str, list[trimesh.Trimesh]]:
    """Meshes for all camera-visible entities, keyed by entity id.

    Each value is a list: a textured GLB asset yields one submesh per material
    (tagged metadata["smooth"]); everything else is a single extruded prism.
    Assets apply to the visual purpose only and fall back to the prism when the
    GLB is not downloaded, so collision/lidar/semantic geometry never changes.
    """
    out: dict[str, list[trimesh.Trimesh]] = {}
    for e in world.entities:
        if not (e.flags.camera_visible and e.height > 0.001):
            continue
        meshes = entity_asset_meshes(e) if purpose == "visual" else None
        out[e.id] = meshes if meshes else [entity_mesh(e, purpose)]
    return out


def ground_mesh(world: World, color=(0.85, 0.83, 0.78)) -> trimesh.Trimesh:
    xmin, ymin, xmax, ymax = world.bounds
    mesh = trimesh.creation.box(
        extents=[xmax - xmin + 2.0, ymax - ymin + 2.0, 0.05],
        transform=trimesh.transformations.translation_matrix(
            [(xmin + xmax) / 2, (ymin + ymax) / 2, -0.025]
        ),
    )
    rgba = np.array([*(int(c * 255) for c in color), 255], dtype=np.uint8)
    mesh.visual.face_colors = np.tile(rgba, (len(mesh.faces), 1))
    return mesh


def robot_mesh(radius: float, color=(0.12, 0.35, 0.75)) -> trimesh.Trimesh:
    """Cylinder with a nose wedge marking +x (forward)."""
    body = trimesh.creation.cylinder(radius=radius, height=0.35)
    body.apply_translation([0, 0, 0.175])
    nose = trimesh.creation.box(extents=[radius * 1.2, radius * 0.35, 0.1])
    nose.apply_translation([radius * 0.7, 0, 0.4])
    mesh = trimesh.util.concatenate([body, nose])
    rgba = np.array([*(int(c * 255) for c in color), 255], dtype=np.uint8)
    mesh.visual.face_colors = np.tile(rgba, (len(mesh.faces), 1))
    return mesh
