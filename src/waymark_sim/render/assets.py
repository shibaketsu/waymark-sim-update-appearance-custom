"""Textured GLB asset loading and footprint-fitting (visual geometry only).

Collision/LiDAR/nav keep using 2D footprints; an asset mesh only ever replaces
the *visual* extruded prism. Canonical (normalized) submeshes are cached per
asset ref; per-entity work is a copy plus one transform.

No GL imports here — trimesh only — so this module works without a display.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import trimesh

from waymark_sim.core.types import Entity
from waymark_sim.gen import mesh_assets
from waymark_sim.gen.mesh_assets import AssetSpec

# Rotate +y-up (GLB convention) to sim +z-up.
_Y_UP_TO_Z_UP = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])


def _scene_submeshes(scene: trimesh.Scene | trimesh.Trimesh) -> list[trimesh.Trimesh]:
    """Flatten to world-frame Trimesh copies (one per geometry/material)."""
    if isinstance(scene, trimesh.Trimesh):
        return [scene]
    dumped = scene.dump()  # bakes node transforms into copies
    meshes = dumped if isinstance(dumped, list) else [dumped]
    return [m for m in meshes if isinstance(m, trimesh.Trimesh) and len(m.faces)]


@lru_cache(maxsize=64)
def _canonical_submeshes(ref: str) -> tuple[trimesh.Trimesh, ...] | None:
    """Load + normalize an asset: +z up, front facing +x, AABB centered in xy
    with base at z=0. None if the ref is unknown or the GLB is missing/broken.
    """
    spec = mesh_assets.asset_spec(ref)
    if spec is None or not spec.path.exists():
        return None
    try:
        loaded = trimesh.load(spec.path, force="scene")
    except Exception:
        return None
    meshes = _scene_submeshes(loaded)
    if not meshes:
        return None

    transform = trimesh.transformations.rotation_matrix(spec.yaw_offset, [0, 0, 1])
    if spec.up_axis == "+y":
        transform = transform @ _Y_UP_TO_Z_UP
    for m in meshes:
        m.apply_transform(transform)

    bounds = np.array([m.bounds for m in meshes])  # (n, 2, 3)
    lo, hi = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
    shift = [-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]]
    for m in meshes:
        m.apply_translation(shift)
        m.metadata["smooth"] = True  # real meshes want vertex normals in pyrender
    return tuple(meshes)


def _needs_reorient(extents: np.ndarray, target: np.ndarray) -> bool:
    """True when the footprint's long axis clearly disagrees with the mesh's.

    Recipes are inconsistent about whether an entity's long side runs along
    local x or y (mall benches are 1.6 x 0.5, plaza benches 0.5 x 1.6), so
    fitting is far more robust if the mesh is spun 90 deg to match than if a
    shelf gets stretched 8x front-to-back. Near-square shapes (< 1.2 aspect)
    keep the manifest orientation so fronts stay meaningful.
    """
    a_mesh = extents[0] / max(extents[1], 1e-9)
    a_target = target[0] / max(target[1], 1e-9)
    return (a_mesh > 1.2 and a_target < 1 / 1.2) or (a_mesh < 1 / 1.2 and a_target > 1.2)


def _fit_transform(entity: Entity, extents: np.ndarray, spec: AssetSpec) -> np.ndarray:
    """Scale canonical extents into the entity's footprint AABB x height,
    then apply the entity pose. Canonical frame: xy-centered, base at z=0,
    front facing +x.
    """
    poly = np.asarray(entity.local_polygon("visual"))
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    target = np.array([hi[0] - lo[0], hi[1] - lo[1], max(entity.height, 1e-3)])

    # Optional -90 deg spin to line the mesh's long axis up with the
    # footprint's (-90 rather than +90 so supermarket shelf rows keep their
    # goods facing the east aisle, matching the recipe convention).
    reorient = np.eye(4)
    if _needs_reorient(extents, target):
        reorient = trimesh.transformations.rotation_matrix(-np.pi / 2, [0, 0, 1])
        extents = extents[[1, 0, 2]]

    ratios = target / np.maximum(extents, 1e-9)

    scale = np.eye(4)
    if spec.scale_mode == "uniform":
        scale[:3, :3] *= ratios.min()
    elif spec.scale_mode == "height":
        scale[:3, :3] *= ratios[2]
    else:
        scale[np.diag_indices(3)] = ratios
    scaled_h = extents[2] * scale[2, 2]

    center = np.eye(4)
    center[:3, 3] = [
        (lo[0] + hi[0]) / 2,
        (lo[1] + hi[1]) / 2,
        (target[2] - scaled_h) / 2 if spec.z_mode == "center" else 0.0,
    ]

    x, y, yaw = entity.pose
    pose = trimesh.transformations.rotation_matrix(yaw, [0, 0, 1])
    pose[:3, 3] = [x, y, entity.z_offset]
    return pose @ center @ scale @ reorient


def entity_asset_meshes(entity: Entity) -> list[trimesh.Trimesh] | None:
    """World-frame textured submeshes for the entity's asset, or None so the
    caller falls back to the procedural prism (unset ref / missing GLB).
    """
    if not entity.mesh_asset:
        return None
    canonical = _canonical_submeshes(entity.mesh_asset)
    if canonical is None:
        return None
    spec = mesh_assets.asset_spec(entity.mesh_asset)
    bounds = np.array([m.bounds for m in canonical])
    extents = bounds[:, 1].max(axis=0) - bounds[:, 0].min(axis=0)
    transform = _fit_transform(entity, extents, spec)
    out = []
    for m in canonical:
        c = m.copy()
        c.apply_transform(transform)
        if spec.tint and entity.color_rgb is not None:
            _apply_tint(c, entity.color_rgb)
        c.metadata["smooth"] = True
        out.append(c)
    return out


def _apply_tint(mesh: trimesh.Trimesh, rgb: tuple[float, float, float]) -> None:
    """Multiply the entity color into the material (glTF baseColorFactor
    multiplies the texture), keeping color_choices semantics ("red vending
    machine") visually true on a shared asset."""
    visual = mesh.visual
    if not isinstance(visual, trimesh.visual.TextureVisuals) or visual.material is None:
        return
    material = visual.material.copy()
    if isinstance(material, trimesh.visual.material.SimpleMaterial):
        material = material.to_pbr()
    material.baseColorFactor = np.array([*rgb, 1.0], dtype=np.float64)
    mesh.visual = trimesh.visual.TextureVisuals(uv=visual.uv, material=material)
