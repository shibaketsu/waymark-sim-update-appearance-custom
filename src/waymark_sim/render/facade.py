"""Real facade geometry for storefronts and plaza buildings.

A `store` or `building` is an extruded prism, and a photo of concrete on a
prism still reads as a painted box: what makes architecture legible is not the
material but the depth the sun and the sky fills bite on -- a recessed window,
a sill that casts a line, a parapet that breaks the silhouette. The procedural
`facade` texture used to paint a window grid on instead, which is exactly the
"drawn, not built" look this replaces.

Everything here is render-time only. `architecture` owns the `_arch/`
namespace and calls in; nothing reaches an `Entity`, so collision, LiDAR, the
occupancy grid, the nav graph, the floor map and the serialized world are all
untouched -- see `tests/test_facade.py`.

Two budgets constrain the design and both are load-bearing:

**Draw calls.** A building carries ~90 boxes and there are 15 of them in a
plaza. Emitted one per mesh that is 1350 primitives, which would dominate a
scene that is otherwise ~150. Everything is therefore merged down to two:
flat-coloured trim, and one glazing mesh that carries its own lit interior.

**Sign boards.** `signs` mounts boards on the same face, and the storefront is
only 4 m tall. Rather than fight for the space, the facade is laid out *around*
what `sign_reservations` claims -- the high board is the fascia, the hood is
drawn immediately above it, and the doorway is pushed sideways past the waist
board's half-width.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
import trimesh

from waymark_sim.core.types import Entity
from waymark_sim.render.config import QualityPreset
from waymark_sim.render.prims import merge, slab, textured_quads
from waymark_sim.render.signs import sign_reservations
from waymark_sim.render.textures import texture_image, texture_seed

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]

FACADE_TAG = "arch"  # shares architecture's tag: same namespace, same treatment

# Dark, very smooth dielectric. With no environment map this is the only cue
# that says "glass": under the rig's four lights it produces a specular
# highlight that tracks the camera, which a painted texture can never do.
# Deliberately opaque -- pyrender sorts transparency per node and the shadow
# pass renders it solid anyway, so alphaMode BLEND would cast a slab of shadow
# and z-fight the sign boards.
GLASS_RGBA = (0.055, 0.075, 0.095, 1.0)
GLASS_ROUGHNESS = 0.06

# Glazing stands slightly PROUD of the face, never recessed into it. The entity
# is a solid extruded prism with no opening cut in it, so a pane set back from
# the face is simply inside the volume and invisible -- measured: the first
# version of this module recessed the glass 0.25 m and rendered nothing but its
# own mullions. Depth comes instead from the frame standing further forward
# than the glass, which is what a real curtain wall does anyway, and the gap is
# what lets the mullions cast a shadow across the pane.
GLASS_PROUD = 0.02
FRAME_PROUD = 0.11

MULLION_SHADE = 0.55  # trim colours, as a factor on the entity's own cladding
PLINTH_SHADE = 0.72
DOOR_SHADE = 0.30
SPANDREL_SHADE = 0.82

PLINTH_H = 0.15
PLINTH_PROUD = 0.04
PARAPET_H = 0.45
PARAPET_INSET = 0.10
COPING_H = 0.09
COPING_PROUD = 0.06
SILL_PROUD = 0.20
SILL_H = 0.10
MULLION_W = 0.09
STOREY_H = 3.3
DOOR_W = 1.6
DOOR_H = 2.2
BAND_MARGIN = 0.05  # clearance kept around every reserved sign band
MIN_GLAZING_H = 0.5

# How far any facade piece may stand outside the collision polygon. The robot
# plans against that polygon and never sees this geometry, so a canopy that
# reached further would be an obstacle the camera shows and the planner does
# not. Pinned by `tests/test_facade.py`.
MAX_PROJECTION = 0.60


@dataclass(frozen=True)
class FacadeSpec:
    """Everything the geometry needs, resolved once per entity."""

    frontage: float
    depth: float
    height: float
    bay_w: float
    storeys: int
    ground_top: float
    faces: tuple[str, ...]
    cladding: Vec3


def _facade_rng(seed: int, entity_id: str) -> np.random.Generator:
    """crc32 over (seed, entity id), the same rule as `textures.texture_seed`
    and `mesh_assets.choose_asset`: stable across processes, and it never
    consumes a recipe RNG stream, so layouts stay byte-identical."""
    return np.random.default_rng(zlib.crc32(f"facade:{seed}:{entity_id}".encode()))


def facade_spec(entity: Entity, seed: int) -> FacadeSpec | None:
    """None when the entity is too small or short to carry a facade."""
    local = entity.local_polygon("visual")
    xs = [p[0] for p in local]
    ys = [p[1] for p in local]
    frontage, depth, height = max(ys) - min(ys), max(xs) - min(xs), entity.height
    if frontage < 1.5 or height < 2.0:
        return None
    rng = _facade_rng(seed, entity.id)
    # Plaza buildings are seen from the side as often as head-on; mall stores
    # sit wall-to-wall in a terrace, so only their front is ever visible.
    faces = ("+x", "+y", "-y") if entity.category == "building" else ("+x",)
    ground_top = 3.6 if entity.category == "building" else min(3.2, height - 0.4)
    upper = height - ground_top - PARAPET_H
    return FacadeSpec(
        frontage=frontage,
        depth=depth,
        height=height,
        bay_w=float(rng.uniform(1.7, 2.4)),
        storeys=max(0, int(upper // STOREY_H)),
        ground_top=ground_top,
        faces=faces,
        cladding=tuple(entity.color_rgb or (0.7, 0.7, 0.7)),
    )


def facade_meshes(entity: Entity, preset: QualityPreset, *, seed: int) -> list[trimesh.Trimesh]:
    """At most two world-frame meshes: flat-coloured trim, and glazing."""
    spec = facade_spec(entity, seed)
    if spec is None:
        return []
    local = entity.local_polygon("visual")
    xs = [p[0] for p in local]
    ys = [p[1] for p in local]
    bounds = {"+x": max(xs), "+y": max(ys), "-y": min(ys)}
    half = {"+x": (min(ys), max(ys)), "+y": (min(xs), max(xs)), "-y": (min(xs), max(xs))}
    reserved = sign_reservations(entity)

    trim: list[trimesh.Trimesh] = []
    glass_quads: list[np.ndarray] = []

    for face in spec.faces:
        _face_geometry(face, bounds[face], half[face], spec, reserved, trim, glass_quads)
    _parapet(xs, ys, spec, trim)

    out: list[trimesh.Trimesh] = []
    merged = merge(trim)
    if merged is not None:
        out.append(merged)
    glass = textured_quads(
        glass_quads, _pane_uv(glass_quads), _glass_material(entity, preset), FACADE_TAG
    )
    if glass is not None:
        out.append(glass)

    transform = trimesh.transformations.rotation_matrix(entity.pose[2], [0, 0, 1])
    transform[:3, 3] = [entity.pose[0], entity.pose[1], entity.z_offset]
    for mesh in out:
        mesh.apply_transform(transform)
    return out


# -- per-face layout -----------------------------------------------------------


def _face_geometry(face, plane, span, spec, reserved, trim, glass_quads):
    """Ground shopfront plus upper storeys on one face of the prism."""
    u0, u1 = span
    width = u1 - u0
    if width < 1.5:
        return
    shade = spec.cladding

    # Plinth: grounds the volume so it does not look like it was dropped in.
    trim.append(
        _box(face, plane, u0, u1, 0.0, PLINTH_PROUD, 0.0, PLINTH_H, _tint(shade, PLINTH_SHADE))
    )

    band = _free_band(PLINTH_H + 0.05, spec.ground_top, reserved)
    if band is not None:
        _glazed_band(face, plane, u0 + 0.15, u1 - 0.15, band, spec, glass_quads, trim)
        # Off-centre entrance: the sign boards are centred on this face, so a
        # centred door would be buried behind the waist board. `reserved`
        # carries their half-widths, so the door is pushed clear of the widest
        # one that shares its height rather than guessing an offset. Proud of
        # the face for the same reason the glazing is -- there is no opening to
        # recess into.
        centre = (u0 + u1) / 2
        clearance = _reserved_half_width(reserved, 0.0, DOOR_H) + DOOR_W / 2 + 0.25
        door_u = centre + max(width * 0.28, clearance)
        if door_u + DOOR_W / 2 + 0.14 < u1 - 0.1:
            trim.append(
                _box(
                    face,
                    plane,
                    door_u - DOOR_W / 2,
                    door_u + DOOR_W / 2,
                    0.0,
                    GLASS_PROUD + 0.01,
                    0.0,
                    DOOR_H,
                    _tint(shade, DOOR_SHADE),
                )
            )
            # Surround, standing clear so the opening reads as a doorway.
            for du in (-DOOR_W / 2 - 0.07, DOOR_W / 2 + 0.07):
                trim.append(
                    _box(
                        face,
                        plane,
                        door_u + du - 0.07,
                        door_u + du + 0.07,
                        0.0,
                        FRAME_PROUD,
                        0.0,
                        DOOR_H + 0.14,
                        _tint(shade, MULLION_SHADE),
                    )
                )
            trim.append(
                _box(
                    face,
                    plane,
                    door_u - DOOR_W / 2 - 0.14,
                    door_u + DOOR_W / 2 + 0.14,
                    0.0,
                    FRAME_PROUD,
                    DOOR_H,
                    DOOR_H + 0.14,
                    _tint(shade, MULLION_SHADE),
                )
            )
        # Hood over the fascia: a projecting slab immediately above the top of
        # the reserved band, which is what carries the shop sign.
        hood_z = max(band[1] + 0.05, _band_top(reserved, spec.ground_top))
        if hood_z + 0.16 < spec.height:
            trim.append(
                _box(
                    face,
                    plane,
                    u0,
                    u1,
                    0.0,
                    0.34,
                    hood_z,
                    hood_z + 0.16,
                    _tint(shade, MULLION_SHADE),
                )
            )

    z = spec.ground_top + 0.10
    for _ in range(spec.storeys):
        top = z + STOREY_H
        if top + PARAPET_H > spec.height:
            break
        window = _free_band(z + 0.55, top - 0.35, reserved)
        if window is not None and window[1] - window[0] >= MIN_GLAZING_H:
            _glazed_band(face, plane, u0 + 0.35, u1 - 0.35, window, spec, glass_quads, trim)
            # Sill below and lintel above: the two lines that make a window
            # read as an opening rather than a dark rectangle.
            trim.append(
                _box(
                    face,
                    plane,
                    u0 + 0.10,
                    u1 - 0.10,
                    0.0,
                    SILL_PROUD,
                    window[0] - SILL_H,
                    window[0],
                    _tint(spec.cladding, MULLION_SHADE),
                )
            )
            trim.append(
                _box(
                    face,
                    plane,
                    u0 + 0.10,
                    u1 - 0.10,
                    0.0,
                    SILL_PROUD * 0.6,
                    window[1],
                    window[1] + 0.08,
                    _tint(spec.cladding, MULLION_SHADE),
                )
            )
        # Spandrel: the band between storeys, a shade off the cladding.
        trim.append(
            _box(
                face,
                plane,
                u0 + 0.10,
                u1 - 0.10,
                0.0,
                0.02,
                top - 0.30,
                top,
                _tint(spec.cladding, SPANDREL_SHADE),
            )
        )
        z = top


def _glazed_band(face, plane, u0, u1, band, spec, glass_quads, trim):
    """Glazing across [u0, u1] behind a frame that stands proud of it."""
    z0, z1 = band
    if z1 - z0 < MIN_GLAZING_H or u1 - u0 < 0.6:
        return
    glass_quads.append(_quad(face, plane, u0, u1, GLASS_PROUD, z0, z1))
    frame = _tint(spec.cladding, MULLION_SHADE)
    # Jambs, head and cill of the opening, all standing clear of the pane so
    # the sun casts a real line across it.
    for u in (u0, u1):
        trim.append(
            _box(face, plane, u - 0.06, u + 0.06, 0.0, FRAME_PROUD, z0 - 0.06, z1 + 0.06, frame)
        )
    for za, zb in ((z1, z1 + 0.10), (z0 - 0.10, z0)):
        trim.append(_box(face, plane, u0 - 0.06, u1 + 0.06, 0.0, FRAME_PROUD, za, zb, frame))
    bays = max(1, round((u1 - u0) / spec.bay_w))
    for i in range(1, bays):
        u = u0 + (u1 - u0) * i / bays
        trim.append(
            _box(
                face,
                plane,
                u - MULLION_W / 2,
                u + MULLION_W / 2,
                0.0,
                FRAME_PROUD,
                z0,
                z1,
                frame,
            )
        )


def _parapet(xs, ys, spec, trim):
    """Upstand and coping around the whole roof edge.

    All four sides, not just the treated faces: seen from an angle, a parapet
    on one elevation makes the building read as a stage flat.
    """
    x0, x1, y0, y1 = min(xs) + PARAPET_INSET, max(xs) - PARAPET_INSET, min(ys), max(ys)
    y0, y1 = y0 + PARAPET_INSET, y1 - PARAPET_INSET
    h = spec.height
    rgb = _tint(spec.cladding, MULLION_SHADE)
    for z0, z1, grow in (
        (h, h + PARAPET_H, 0.0),
        (h + PARAPET_H, h + PARAPET_H + COPING_H, COPING_PROUD),
    ):
        a, b, c, d = x0 - grow, x1 + grow, y0 - grow, y1 + grow
        t = 0.12 + grow
        trim.append(slab(((a + b) / 2, c + t / 2), (b - a, t), z0, z1, rgb, FACADE_TAG))
        trim.append(slab(((a + b) / 2, d - t / 2), (b - a, t), z0, z1, rgb, FACADE_TAG))
        trim.append(slab((a + t / 2, (c + d) / 2), (t, d - c), z0, z1, rgb, FACADE_TAG))
        trim.append(slab((b - t / 2, (c + d) / 2), (t, d - c), z0, z1, rgb, FACADE_TAG))


# -- face coordinate helpers ---------------------------------------------------
#
# Each face is parameterised by (u along the face, d outward from it, z). `u`
# is oriented per face so that a quad wound [u0, u1] x [z0, z1] always comes out
# with its normal pointing away from the prism.


def _local(face: str, plane: float, u: float, d: float, z: float) -> tuple[float, float, float]:
    if face == "+x":
        return (plane + d, u, z)
    if face == "+y":
        return (-u, plane + d, z)
    return (u, plane - d, z)


def _quad(face, plane, u0, u1, d, z0, z1) -> np.ndarray:
    return np.array(
        [
            _local(face, plane, u0, d, z0),
            _local(face, plane, u1, d, z0),
            _local(face, plane, u1, d, z1),
            _local(face, plane, u0, d, z1),
        ]
    )


def _box(face, plane, u0, u1, d0, d1, z0, z1, rgb) -> trimesh.Trimesh:
    """Flat-coloured box spanning [u0,u1] x [d0,d1] x [z0,z1] on a face."""
    lo = _local(face, plane, u0, d0, z0)
    hi = _local(face, plane, u1, d1, z1)
    center = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2)
    extents = (max(abs(hi[0] - lo[0]), 1e-3), max(abs(hi[1] - lo[1]), 1e-3))
    return slab(center, extents, z0, z1, rgb, FACADE_TAG)


def _reserved_half_width(reserved, z0: float, z1: float) -> float:
    """Widest sign board half-width overlapping [z0, z1]; 0 when none does."""
    return max((hw for b0, b1, hw in reserved if b0 < z1 and b1 > z0), default=0.0)


def _free_band(z0: float, z1: float, reserved) -> tuple[float, float] | None:
    """Shrink [z0, z1] clear of every reserved sign band, or drop it."""
    for b0, b1, _ in reserved:
        if b0 < z1 and b1 > z0:
            if b1 <= (z0 + z1) / 2:
                z0 = b1 + BAND_MARGIN
            else:
                z1 = b0 - BAND_MARGIN
    return (z0, z1) if z1 - z0 > MIN_GLAZING_H else None


def _band_top(reserved, default: float) -> float:
    return max((b1 for _, b1, _ in reserved), default=default)


def _tint(rgb: Vec3, factor: float) -> Vec3:
    return (rgb[0] * factor, rgb[1] * factor, rgb[2] * factor)


# -- materials -----------------------------------------------------------------


def _pane_uv(quads) -> list[np.ndarray]:
    """One tile per pane: the interior image is a view, not a repeating material."""
    return [np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]) for _ in quads]


def _glass_material(entity: Entity, preset: QualityPreset):
    """Dark specular pane that also shows what is behind it.

    The interior is the pane's own emissive map rather than a second panel
    further back: the prism is solid, so anything behind the glass is inside
    the volume and invisible. One mesh carries both -- a near-black base for
    the moving specular highlight, and an emissive image for the lit shop
    beyond it.

    `emissiveFactor` is [1, 1, 1] and nothing else. pyrender's shader computes
    `emissive = factor; emissive *= texel; color += emissive * factor`, so with
    a texture bound the result is the texel times the factor squared, and 1.0
    is the only value that leaves the authored image intact.
    """
    image = texture_image(
        "interior",
        (0.85, 0.82, 0.78),
        texture_seed(entity.id, "interior"),
        px=preset.entity_texture_px,
    )
    return trimesh.visual.material.PBRMaterial(
        baseColorFactor=list(GLASS_RGBA),
        emissiveTexture=image,
        emissiveFactor=[1.0, 1.0, 1.0],
        roughnessFactor=GLASS_ROUGHNESS,
        metallicFactor=0.0,
    )

    return trimesh.visual.material.PBRMaterial(
        baseColorFactor=[0.0, 0.0, 0.0, 1.0],
        emissiveTexture=image,
        emissiveFactor=[1.0, 1.0, 1.0],
        roughnessFactor=1.0,
        metallicFactor=0.0,
    )
