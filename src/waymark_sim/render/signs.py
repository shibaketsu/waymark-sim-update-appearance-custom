"""Camera-only sign boards that make entities identifiable in renders.

Every identity-bearing entity gets textured quads mounted just outside its
footprint: a waist-height board legible from the goal camera (~0.7 m away,
lens at z = 0.4) plus a high board legible down a corridor or across the
plaza. Signs exist only for the "visual" geometry purpose, so collision,
LiDAR, occupancy and nav never see them (footprints stay the single source
of truth). Sign text resolves from `(category, names, semantics)` at render
time; the serialized world is untouched.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from waymark_sim.core.types import Entity
from waymark_sim.gen.recipes.palettes import STORE_PALETTE
from waymark_sim.render.text import contrast_fill, draw_label

Vec3 = tuple[float, float, float]

_FACE_GAP = 0.02  # boards float this far outside the footprint face [m]
_NEUTRAL_PLATE = (0.13, 0.14, 0.16)  # for entities whose color is not identifying
_PLATE_PX_H = 128


def sign_label(entity: Entity) -> str | None:
    """Sign text for an entity, or None when it carries no visual identity."""
    if entity.category == "store":
        return entity.name("en").upper()
    if entity.category in ("building", "kiosk"):
        if "genre" not in entity.semantics:
            return None
        return entity.name("en").upper()
    if entity.category == "shelf":
        department = entity.semantics.get("department")
        return department.replace("_", " ").upper() if department else None
    if entity.category == "fridge_case":
        content = entity.semantics.get("content")
        return content.replace("_", " ").upper() if content else None
    return None


@lru_cache(maxsize=256)
def sign_image(text: str, plate_rgb: Vec3, aspect: int = 4) -> Image.Image:
    """Deterministic sign plate bitmap (no RNG): `aspect` is width/height."""
    w, h = _PLATE_PX_H * max(1, min(aspect, 10)), _PLATE_PX_H
    plate = tuple(int(np.clip(c, 0.0, 1.0) * 255) for c in plate_rgb)
    img = Image.new("RGB", (w, h), plate)
    ImageDraw.Draw(img).rectangle((0, 0, w - 1, h - 1), outline=(200, 200, 205), width=2)
    inset_x, inset_y = int(0.03 * w), int(0.07 * h)
    box = (inset_x, inset_y, w - inset_x, h - inset_y)
    draw_label(img, text, box, fill=contrast_fill(plate_rgb))
    return img


def _plate_rgb(entity: Entity) -> Vec3:
    """The genre's brand colour where there is one, else a darkened accent.

    A store's `color_rgb` is its cladding -- stone or plaster, deliberately
    low-chroma -- so darkening it would give sixteen identical grey plates. The
    brand hue lives in `STORE_PALETTE[genre].fascia`, which is exactly what a
    real sign band carries and what makes one storefront tell from another at
    corridor distance.
    """
    genre = entity.semantics.get("genre")
    if entity.category == "store" and genre in STORE_PALETTE:
        return STORE_PALETTE[genre][0]
    if entity.category == "building" or entity.color_rgb is None:
        return _NEUTRAL_PLATE
    r, g, b = entity.color_rgb
    return (r * 0.45, g * 0.45, b * 0.45)


def _board(
    text: str,
    plate_rgb: Vec3,
    center_xy: tuple[float, float],
    right_xy: tuple[float, float],
    width: float,
    z0: float,
    z1: float,
) -> trimesh.Trimesh:
    """One textured quad in the entity's local frame.

    `right_xy` (unit) is the direction text runs; the face normal is
    `right x z_up`, i.e. (right_y, -right_x), and the winding matches so
    pyrender's backface culling shows the text from the normal side only.
    """
    cx, cy = center_xy
    rx, ry = right_xy
    hx, hy = rx * width / 2, ry * width / 2
    vertices = np.array(
        [
            [cx - hx, cy - hy, z0],
            [cx + hx, cy + hy, z0],
            [cx + hx, cy + hy, z1],
            [cx - hx, cy - hy, z1],
        ]
    )
    mesh = trimesh.Trimesh(vertices=vertices, faces=np.array([[0, 1, 2], [0, 2, 3]]), process=False)
    aspect = max(1, round(width / max(z1 - z0, 1e-6)))
    img = sign_image(text, plate_rgb, aspect)
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=img, roughnessFactor=0.85, metallicFactor=0.0
    )
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    mesh.metadata["sign"] = True
    return mesh


def sign_reservations(entity: Entity) -> tuple[tuple[float, float, float], ...]:
    """`(z0, z1, half_width)` for every board `entity_signs` puts on the +x face.

    `render/facade.py` builds on the same face and needs both dimensions: the
    height range to keep glazing out of, and the width so a doorway is not
    placed where it would bury the centred waist board. Keeping the numbers
    here rather than duplicating the layout rules is what stops the two from
    drifting apart -- they are the same numbers `entity_signs` draws with.
    """
    h = entity.height
    ys = [p[1] for p in entity.local_polygon("visual")]
    face_w = max(ys) - min(ys)
    if entity.category == "store":
        zc = min(h - 0.55, 3.3)
        return (
            (0.35, 0.90, min(2.6, 0.8 * face_w) / 2),
            (zc - 0.45, zc + 0.45, min(7.0, 0.9 * face_w) / 2),
        )
    if entity.category == "building":
        zc = min(h - 1.0, 4.5)
        return (
            (0.35, 0.95, min(3.0, 0.85 * face_w) / 2),
            (zc - 0.70, zc + 0.70, min(10.0, 0.85 * face_w) / 2),
        )
    if entity.category == "kiosk":
        zc = min(h - 0.25, 1.95)
        return (
            (0.40, 0.70, min(1.4, 0.8 * face_w) / 2),
            (zc - 0.20, zc + 0.20, min(1.8, 0.9 * face_w) / 2),
        )
    return ()


def sign_bands(entity: Entity) -> tuple[tuple[float, float], ...]:
    """Height ranges on the front (+x) face that `entity_signs` occupies."""
    return tuple((z0, z1) for z0, z1, _ in sign_reservations(entity))


def entity_signs(entity: Entity) -> list[trimesh.Trimesh]:
    """World-frame sign quads for `entity` ([] when it has no identity).

    Board sizes/heights follow one rule: a waist board (z ~0.4-0.85) for the
    near goal camera plus a high board for distance, both on the front (+x)
    face; shelves/fridges hang an aisle board above the unit as the distance
    cue instead.
    """
    text = sign_label(entity)
    if text is None:
        return []
    plate = _plate_rgb(entity)
    xs = [p[0] for p in entity.local_polygon("visual")]
    ys = [p[1] for p in entity.local_polygon("visual")]
    x_face = max(xs) + _FACE_GAP
    face_w = max(ys) - min(ys)
    length = max(xs) - min(xs)
    h = entity.height
    front = ((x_face, 0.0), (0.0, 1.0))  # (center_xy, right_xy) of the +x face
    boards: list[trimesh.Trimesh] = []

    def face_board(width: float, z0: float, z1: float, at=front) -> None:
        boards.append(_board(text, plate, at[0], at[1], width, z0, z1))

    if entity.category == "store":
        face_board(min(2.6, 0.8 * face_w), 0.35, 0.90)
        zc = min(h - 0.55, 3.3)
        face_board(min(7.0, 0.9 * face_w), zc - 0.45, zc + 0.45)
    elif entity.category == "building":
        face_board(min(3.0, 0.85 * face_w), 0.35, 0.95)
        zc = min(h - 1.0, 4.5)
        face_board(min(10.0, 0.85 * face_w), zc - 0.70, zc + 0.70)
    elif entity.category == "kiosk":
        face_board(min(1.4, 0.8 * face_w), 0.40, 0.70)
        zc = min(h - 0.25, 1.95)
        face_board(min(1.8, 0.9 * face_w), zc - 0.20, zc + 0.20)
    elif entity.category == "shelf":
        # End caps on both short (+/-x) faces; the goal camera faces one cap.
        cap_w = min(0.85, 0.9 * face_w)
        face_board(cap_w, 0.45, 0.85)
        face_board(cap_w, 0.45, 0.85, at=((min(xs) - _FACE_GAP, 0.0), (0.0, -1.0)))
        hang_w = min(max(0.7 * length, 1.0), 2.6)
        _hanging(boards, text, plate, (1.0, 0.0), hang_w, h + 0.25, h + 0.60)
    elif entity.category == "fridge_case":
        face_board(min(2.4, 0.8 * face_w), 0.45, 0.85)
        hang_w = min(max(0.7 * face_w, 1.0), 2.6)
        _hanging(boards, text, plate, (0.0, 1.0), hang_w, h + 0.25, h + 0.60)

    transform = trimesh.transformations.rotation_matrix(entity.pose[2], [0, 0, 1])
    transform[:3, 3] = [entity.pose[0], entity.pose[1], entity.z_offset]
    for board in boards:
        board.apply_transform(transform)
    return boards


def _hanging(
    boards: list[trimesh.Trimesh],
    text: str,
    plate: Vec3,
    along_xy: tuple[float, float],
    width: float,
    z0: float,
    z1: float,
) -> None:
    """Double-sided board above the entity center, along a local axis.

    Both sides of the aisle see a face: two opposite-winding quads, because
    pyrender backface-culls single quads.
    """
    ax, ay = along_xy
    boards.append(_board(text, plate, (0.0, 0.0), (ax, ay), width, z0, z1))
    boards.append(_board(text, plate, (0.0, 0.0), (-ax, -ay), width, z0, z1))
