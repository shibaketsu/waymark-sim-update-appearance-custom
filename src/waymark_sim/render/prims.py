"""Mesh primitives shared by every render-time geometry generator.

`architecture`, `facade`, `fixtures` and `dressing` all build the same handful
of shapes: a flat-coloured box between two heights, a run of textured quads,
and a concatenation of the lot into as few primitives as possible. Keeping them
here is what lets `architecture` import `facade` without an import cycle.

`merge` is the draw-call lever for all of them. pyrender uploads one primitive
per trimesh, and the generators below can each emit dozens of boxes per entity,
so a facade that is not merged costs ~90 primitives instead of one. The
`tag` argument threads through to `metadata`, which is how `renderer.set_world`
tells flat-shaded generated geometry from smooth-shaded GLB submeshes and how
the tests prove a generator's output never escapes its own namespace.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import trimesh

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]


def colored(mesh: trimesh.Trimesh, rgb: Sequence[float], tag: str) -> trimesh.Trimesh:
    """Paint every face one colour and tag the mesh with `metadata[tag]`."""
    rgba = np.array([*(int(c * 255) for c in rgb), 255], dtype=np.uint8)
    mesh.visual.face_colors = np.tile(rgba, (len(mesh.faces), 1))
    mesh.metadata[tag] = True
    return mesh


def slab(
    center_xy: Vec2,
    extents_xy: Vec2,
    z0: float,
    z1: float,
    rgb: Sequence[float],
    tag: str,
) -> trimesh.Trimesh:
    """Axis-aligned box spanning [z0, z1], centred on `center_xy`."""
    box = trimesh.creation.box(extents=[extents_xy[0], extents_xy[1], max(z1 - z0, 1e-3)])
    box.apply_translation([center_xy[0], center_xy[1], (z0 + z1) / 2])
    return colored(box, rgb, tag)


def merge(meshes: Sequence[trimesh.Trimesh]) -> trimesh.Trimesh | None:
    """Concatenate flat-coloured meshes into one primitive; None if empty.

    Textured meshes must never come through here: `trimesh.util.concatenate`
    routes `TextureVisuals` through `material.pack`, which builds an atlas and
    folds every UV back into [0, 1] with a modulus -- see
    `viz.viser_app.partition_world_meshes` for the smear that produced. Use
    `textured_quads` instead, which authors its own UVs in one mesh from the
    start and so never needs packing.
    """
    kept = [m for m in meshes if len(m.faces)]
    if not kept:
        return None
    textured = [m for m in kept if isinstance(m.visual, trimesh.visual.TextureVisuals)]
    if textured:
        raise ValueError(f"merge() got {len(textured)} textured meshes; use textured_quads()")
    if len(kept) == 1:
        return kept[0]
    out = trimesh.util.concatenate(kept)
    out.metadata.update(kept[0].metadata)
    return out


def merge_shaded(
    meshes: Sequence[trimesh.Trimesh],
    rgb: Sequence[float],
    roughness: float,
    metallic: float,
    tag: str,
    emissive: object | None = None,
) -> trimesh.Trimesh | None:
    """Concatenate boxes and give the result one PBR material; None if empty.

    Flat vertex colour is not enough for built fixtures: pyrender substitutes a
    fixed `metallicFactor = 0.2, roughnessFactor = 0.8` for any `ColorVisuals`
    mesh, so a stainless checkout and a painted shelf end would shade
    identically. Grouping parts by finish and attaching a real material is what
    makes `materials.FINISH_BY_CATEGORY`'s values visible at all.

    UVs are zero because none of these materials carries an image; `emissive`
    is the one exception, and it is bound with `emissiveFactor = [1, 1, 1]` for
    the reason `facade._glass_material` documents.
    """
    kept = [m for m in meshes if len(m.faces)]
    if not kept:
        return None
    out = kept[0] if len(kept) == 1 else trimesh.util.concatenate(kept)
    material = trimesh.visual.material.PBRMaterial(
        baseColorFactor=[*rgb, 1.0],
        roughnessFactor=roughness,
        metallicFactor=metallic,
        emissiveTexture=emissive,
        emissiveFactor=[1.0, 1.0, 1.0] if emissive is not None else None,
    )
    out.visual = trimesh.visual.TextureVisuals(
        uv=np.zeros((len(out.vertices), 2)), material=material
    )
    out.metadata[tag] = True
    return out


def textured_quads(
    quads: Sequence[np.ndarray],
    uvs: Sequence[np.ndarray],
    material: trimesh.visual.material.PBRMaterial,
    tag: str,
) -> trimesh.Trimesh | None:
    """One mesh from N planar quads sharing a material; None if empty.

    Each quad is (4, 3) world-frame corners wound counter-clockwise about its
    outward normal, with a matching (4, 2) of UVs. Building the buffers here
    rather than concatenating per-quad meshes is what keeps the UVs untouched:
    they are already final, so nothing repacks them.
    """
    if not quads:
        return None
    vertices = np.concatenate([np.asarray(q, dtype=np.float64) for q in quads])
    uv = np.concatenate([np.asarray(t, dtype=np.float64) for t in uvs])
    faces = np.concatenate([np.array([[0, 1, 2], [0, 2, 3]]) + 4 * i for i in range(len(quads))])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    mesh.metadata[tag] = True
    return mesh


def box_quads(
    center_xy: Vec2, extents_xy: Vec2, z0: float, z1: float
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The four vertical faces of a box as quads, plus box-projected UVs in metres.

    Callers divide the UVs by their own metres-per-tile. Only the sides are
    emitted: generated architecture is always seen from the side, and dropping
    caps halves the triangle count.
    """
    cx, cy = center_xy
    hx, hy = extents_xy[0] / 2, extents_xy[1] / 2
    x0, x1, y0, y1 = cx - hx, cx + hx, cy - hy, cy + hy
    faces = (
        ([(x0, y0), (x1, y0)], 2 * hx),  # -y
        ([(x1, y0), (x1, y1)], 2 * hy),  # +x
        ([(x1, y1), (x0, y1)], 2 * hx),  # +y
        ([(x0, y1), (x0, y0)], 2 * hy),  # -x
    )
    quads, uvs = [], []
    for (a, b), width in faces:
        quads.append(np.array([[*a, z0], [*b, z0], [*b, z1], [*a, z1]]))
        uvs.append(np.array([[0.0, 0.0], [width, 0.0], [width, z1 - z0], [0.0, z1 - z0]]))
    return quads, uvs
