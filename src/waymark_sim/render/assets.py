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
from waymark_sim.render.materials import finish

# Rotate +y-up (GLB convention) to sim +z-up.
_Y_UP_TO_Z_UP = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])


def _scene_submeshes(scene: trimesh.Scene | trimesh.Trimesh) -> list[trimesh.Trimesh]:
    """Flatten to world-frame Trimesh copies (one per geometry/material)."""
    if isinstance(scene, trimesh.Trimesh):
        return [scene]
    dumped = scene.dump()  # bakes node transforms into copies
    meshes = dumped if isinstance(dumped, list) else [dumped]
    return [m for m in meshes if isinstance(m, trimesh.Trimesh) and len(m.faces)]


# Above this, clustering is both unaffordable (the overlap test is O(n^2)) and
# meaningless: a foliage photoscan carries one component per leaf card
# (jacaranda_tree 123_813, pine_tree_01 36_279). The largest asset that opts in
# is modular_street_seating at 3_345, so the cap has 2.4x headroom.
_MAX_INSTANCE_COMPONENTS = 8_000

# "Stands on the ground" tolerance, and the floor under which a kept cluster is
# not treated as cantilevered at all.
_GROUND_EPS = 0.01


def _component_boxes(
    meshes: list[trimesh.Trimesh],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, np.ndarray]]]:
    """Per connected component: AABB, surface area, and (submesh, faces)."""
    lo: list[np.ndarray] = []
    hi: list[np.ndarray] = []
    area: list[float] = []
    owners: list[tuple[int, np.ndarray]] = []
    for i, m in enumerate(meshes):
        # `nodes=` is required: without it faces with no adjacency (isolated
        # triangles) are dropped and that geometry silently vanishes.
        comps = trimesh.graph.connected_components(m.face_adjacency, nodes=np.arange(len(m.faces)))
        for comp in comps:
            xyz = m.vertices[np.unique(m.faces[comp])]
            lo.append(xyz.min(axis=0))
            hi.append(xyz.max(axis=0))
            area.append(float(m.area_faces[comp].sum()))
            owners.append((i, np.asarray(comp)))
    if not owners:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), []
    return np.array(lo), np.array(hi), np.array(area), owners


def _xy_overlap_groups(lo: np.ndarray, hi: np.ndarray) -> list[np.ndarray]:
    """Component indices grouped by transitive xy-AABB overlap (union-find)."""
    lo, hi = lo[:, :2], hi[:, :2]
    n = len(lo)
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    # Row chunks rather than one n x n boolean: at the component cap that is
    # ~16 MB of peak memory instead of ~256 MB.
    for start in range(0, n, 512):
        stop = min(start + 512, n)
        rows_lo, rows_hi = lo[start:stop, None], hi[start:stop, None]
        overlap = np.all((rows_lo <= hi[None, :]) & (lo[None, :] <= rows_hi), axis=2)
        for i, j in np.argwhere(overlap):
            ri, rj = find(start + int(i)), find(int(j))
            if ri != rj:
                parent[ri] = rj
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [np.array(g) for g in groups.values()]


def _with_supports(
    groups: list[np.ndarray], keep: np.ndarray, lo: np.ndarray, hi: np.ndarray
) -> list[np.ndarray] | None:
    """`keep` plus the ground-reaching clusters holding it up, or None if it
    would still float.

    A cantilevered part is not a whole object: `modular_street_seating` is two
    seating decks sharing a set of pillars, and the deck alone clusters on its
    own because it never touches a pillar's xy box. Cropping to it and then
    re-zeroing at z=0 dropped a bench-shaped plate flat onto the floor.

    The dilation is the deck's own float height, not a tuned constant, because
    that is exactly the reach a support must have — and it separates by a wide
    margin: measured, the pillar under the deck sits 0.048 m away and the next
    ground-reaching cluster 2.368 m.
    """
    ground = float(lo[:, 2].min())
    reach = float(lo[keep, 2].min()) - ground
    if reach <= _GROUND_EPS:
        return [keep]  # already standing on the ground
    k_lo, k_hi = lo[keep].min(axis=0), hi[keep].max(axis=0)
    out = [keep]
    for group in groups:
        if group is keep:
            continue
        g_lo, g_hi = lo[group].min(axis=0), hi[group].max(axis=0)
        gap = max(float(np.max(k_lo[:2] - g_hi[:2])), float(np.max(g_lo[:2] - k_hi[:2])), 0.0)
        stands = g_lo[2] - ground <= _GROUND_EPS and g_hi[2] >= k_lo[2]
        if stands and gap <= reach:
            out.append(group)
    if float(min(lo[g, 2].min() for g in out)) - ground > _GROUND_EPS:
        return None
    return out


def _keep_one_instance(meshes: list[trimesh.Trimesh]) -> list[trimesh.Trimesh]:
    """Crop a showcase scene down to its largest object.

    Poly Haven often ships a "model" as a scene staging several copies of it,
    whose combined AABB is not the object's — fitted whole, five calatheas
    squeezed into a 0.5 m plant footprint rendered an 0.085 m smear.

    `Trimesh.split()` is unusable here: each component copy drags a full
    TextureVisuals plus its image and the process is OOM-killed. Masking faces
    in place keeps UVs and materials intact and allocates nothing.
    """
    lo, hi, area, owners = _component_boxes(meshes)
    if not owners or len(owners) > _MAX_INSTANCE_COMPONENTS:
        return meshes
    groups = _xy_overlap_groups(lo, hi)
    if len(groups) < 2:
        return meshes  # already a single object — the flag is a no-op
    # Largest by surface area. "Nearest the scene origin" measurably picks the
    # wrong copy twice (a sapling over the hero pachira, a 43%-area offcut of
    # the calathea); a showcase's origin promises nothing about which copy is
    # the subject. The index tie-break is not optional either: fire_hydrant's
    # two copies tie exactly on area, face count *and* origin distance.
    keep = max(groups, key=lambda g: (float(area[g].sum()), -int(g.min())))
    kept = _with_supports(groups, keep, lo, hi)
    if kept is None:
        return meshes  # would leave a fragment floating — not croppable

    faces_by_mesh: dict[int, list[np.ndarray]] = {}
    for k in np.concatenate(kept):
        submesh, faces = owners[k]
        faces_by_mesh.setdefault(submesh, []).append(faces)

    out = []
    for i, m in enumerate(meshes):
        comps = faces_by_mesh.get(i)
        if comps is None:
            continue
        mask = np.zeros(len(m.faces), dtype=bool)
        mask[np.concatenate(comps)] = True
        m.update_faces(mask)
        m.remove_unreferenced_vertices()
        if len(m.faces):
            out.append(m)
    return out


@lru_cache(maxsize=64)
def _canonical_submeshes(ref: str) -> tuple[trimesh.Trimesh, ...] | None:
    """Load + normalize an asset: +z up, front facing +x, AABB centered in xy
    with base at z=0. None if the ref is unknown or the GLB is missing/broken.

    A `single_instance` crop runs after the up-axis/yaw_offset fix (so it
    clusters canonical-frame boxes) and before the centring shift (so the kept
    copy, not the scene, ends up centred on the footprint).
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

    if spec.single_instance:
        meshes = _keep_one_instance(meshes)
        if not meshes:
            return None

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


def _fit_transforms(entity: Entity, extents: np.ndarray, spec: AssetSpec) -> list[np.ndarray]:
    """Transforms placing the canonical mesh into the entity's footprint.

    Usually one; `scale_mode: repeat` returns several. Canonical frame:
    xy-centered, base at z=0, front facing +x.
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
    offsets: list[np.ndarray] = [np.zeros(2)]
    if spec.scale_mode == "uniform":
        # Fit the footprint the collision checker and planner treat as solid.
        # The height ratio is deliberately *not* in the min: entity.height is
        # the catalog's semantic prism height, not a ceiling (a bench's 0.45 m
        # is its seat), and clamping to it rendered the 1.6 m mall bench at
        # 0.59 m — 37% of its own footprint.
        scale[:3, :3] *= ratios[:2].min()
    elif spec.scale_mode == "height":
        scale[:3, :3] *= ratios[2]
    elif spec.scale_mode == "repeat":
        # Keep the asset undistorted and tile it along the footprint's long
        # axis. A supermarket shelf row is 4.75 x 1.0 m and the Kenney shelf
        # unit is about 1 m, so `stretch` produced one absurd 5 m-wide shelf
        # where this produces five real ones.
        long_axis = int(np.argmax(target[:2]))
        # Same xy fit as `uniform`, for the same reason — which also makes
        # "one unit never overflows the long axis" an inequality rather than a
        # hope: unit = extents[long] * factor <= extents[long] * ratios[long]
        # = target[long]. Before it, a 2.06 m seating module slipped through
        # the max(1, floor(...)) below into a 1.6 m bench footprint.
        factor = ratios[:2].min()
        scale[:3, :3] *= factor
        unit = extents[long_axis] * factor
        count = max(1, int(np.floor(target[long_axis] / max(unit, 1e-9))))
        offsets = []
        for i in range(count):
            offset = np.zeros(2)
            offset[long_axis] = (i - (count - 1) / 2) * unit
            offsets.append(offset)
    else:
        scale[np.diag_indices(3)] = ratios
    scaled_h = extents[2] * scale[2, 2]

    x, y, yaw = entity.pose
    pose = trimesh.transformations.rotation_matrix(yaw, [0, 0, 1])
    pose[:3, 3] = [x, y, entity.z_offset]

    out = []
    for offset in offsets:
        center = np.eye(4)
        center[:3, 3] = [
            (lo[0] + hi[0]) / 2 + offset[0],
            (lo[1] + hi[1]) / 2 + offset[1],
            (target[2] - scaled_h) / 2 if spec.z_mode == "center" else 0.0,
        ]
        out.append(pose @ center @ scale @ reorient)
    return out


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
    out = []
    for transform in _fit_transforms(entity, extents, spec):
        for m in canonical:
            c = m.copy()
            c.apply_transform(transform)
            _apply_scalar_finish(c, entity.category)
            if spec.tint and entity.color_rgb is not None:
                _apply_tint(c, entity.color_rgb)
            c.metadata["smooth"] = True
            out.append(c)
    return out


def _apply_scalar_finish(mesh: trimesh.Trimesh, category: str) -> None:
    """Drop the asset's packed metallic-roughness map for the category scalars.

    Poly Haven ships the standard glTF ORM packing -- occlusion in red,
    roughness in green, metallic in blue -- but pyrender's `mesh.frag` reads
    `roughness *= mr.r; metallic *= mr.g`. Left alone, every photoscan renders
    with its occlusion map as roughness and its roughness map as metallic:
    measured on the plaza trees, bark with a green mean of 198/255 came out
    78% metallic. This is the same channel conflict `materials` documents, and
    it takes the same answer -- scalar roughness and metallic, no packed map.

    The cost is per-texel roughness in the viser mirror, where three.js would
    have read the packing correctly. That is the trade already made for every
    other surface in the renderer, and it is much cheaper than shipping a
    metal tree into the observation a policy trains on.
    """
    visual = mesh.visual
    if not isinstance(visual, trimesh.visual.TextureVisuals) or visual.material is None:
        return
    material = visual.material
    if isinstance(material, trimesh.visual.material.SimpleMaterial):
        material = material.to_pbr()
    elif material.metallicRoughnessTexture is None:
        return
    else:
        material = material.copy()
    material.metallicRoughnessTexture = None
    surface = finish(category)
    material.roughnessFactor = surface.roughness
    material.metallicFactor = surface.metallic
    mesh.visual = trimesh.visual.TextureVisuals(uv=visual.uv, material=material)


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
