"""Parametric retail fixtures built from the entity's own footprint.

The supermarket categories are the ones with no usable CC0 photoscan: a search
of Poly Haven's whole model index returns nothing for a fridge case, a vending
machine or a supermarket gondola, and the nearest matches -- industrial pallet
racking -- are both the wrong furniture and, crucially, *empty*. "Shelves with
products on them" is most of what a supermarket looks like.

So these are built rather than downloaded. A builder reads the footprint and
lays out the real parts: uprights, a back panel, shelf boards with front lips,
a kick plate, glass doors, a lit interior. That buys three things a GLB cannot:
the unit repeats at its true 1 m pitch instead of being stretched across a
4.75 m row, shelf heights are known so `dressing` can stand products on them,
and each part gets its own finish so a stainless till and a painted shelf end
stop shading identically.

Unlike `facade`, these meshes *replace* the entity's extruded prism rather than
sitting on top of it, so the volume is genuinely hollow and a lit interior
behind glass is visible. Collision, LiDAR, occupancy and nav keep using the
2D footprint either way, so nothing about the sim changes.

Local frame convention, set by `gen.common.box_entity`: +x is the front, the
footprint's x extent is the entity's `width` and its y extent the `depth`.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable

import numpy as np
import trimesh

from waymark_sim.core.types import Entity
from waymark_sim.render.config import QualityPreset
from waymark_sim.render.materials import finish
from waymark_sim.render.prims import merge_shaded, textured_quads
from waymark_sim.render.textures import texture_image, texture_seed

FIXTURE_TAG = "fixture"

# Part finishes, as (roughness, metallic). The entity's own category finish is
# used for its dominant surface; these are for the parts that differ from it.
STEEL = (0.32, 0.88)  # bright shelf boards, rails, trolley baskets
PAINTED = (0.55, 0.10)  # carcass panels, uprights
DARK = (0.70, 0.05)  # kick plates, rubber, plinths
GLASS = (0.06, 0.0)
LAMINATE = (0.45, 0.0)  # worktops

CARCASS_RGB = (0.86, 0.86, 0.87)
STEEL_RGB = (0.72, 0.73, 0.75)
DARK_RGB = (0.16, 0.16, 0.18)
GLASS_RGB = (0.10, 0.13, 0.15)
BOARD_PITCH = 0.40
FIRST_BOARD = 0.35
KICK_H = 0.12


def _rng(seed: int, entity_id: str) -> np.random.Generator:
    """crc32 over (seed, entity id): never touches a recipe RNG stream."""
    return np.random.default_rng(zlib.crc32(f"fixture:{seed}:{entity_id}".encode()))


def _extent(entity: Entity) -> tuple[float, float, float]:
    """(x extent, y extent, height) of the visual footprint, local frame."""
    poly = entity.local_polygon("visual")
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return max(xs) - min(xs), max(ys) - min(ys), entity.height


def shelf_board_heights(entity: Entity) -> tuple[float, ...]:
    """Deck heights of a gondola, exported so `dressing` stands products on the
    same boards this module draws rather than on its own guess."""
    _, _, h = _extent(entity)
    heights = []
    z = FIRST_BOARD
    while z < h - 0.20:
        heights.append(round(z, 3))
        z += BOARD_PITCH
    return tuple(heights)


def _box(cx, cy, cz, sx, sy, sz) -> trimesh.Trimesh:
    box = trimesh.creation.box(extents=[max(sx, 1e-3), max(sy, 1e-3), max(sz, 1e-3)])
    box.apply_translation([cx, cy, cz])
    return box


def _pane(x: float, y0: float, y1: float, z0: float, z1: float) -> np.ndarray:
    """A +x-facing quad, wound so its normal points out of the fixture."""
    return np.array([[x, y0, z0], [x, y1, z0], [x, y1, z1], [x, y0, z1]])


class Parts:
    """Boxes grouped by the finish they will be merged under.

    A builder never makes a mesh; it declares parts and their finish, and
    `fixture_meshes` turns each group into exactly one primitive. That is what
    keeps a six-material fixture at six draw calls instead of forty.
    """

    def __init__(self) -> None:
        self.shaded: dict[tuple, list[trimesh.Trimesh]] = {}
        self.emissive: list[tuple[object, np.ndarray]] = []

    def add(self, finish_pair, rgb, *boxes) -> None:
        self.shaded.setdefault((*finish_pair, *rgb), []).extend(boxes)

    def add_emissive(self, image, *quads) -> None:
        """Front-facing panes carrying a lit interior. Quads, not boxes: these
        are the only fixture parts with an image on them, so they are the only
        ones that need real UVs."""
        self.emissive.extend((image, quad) for quad in quads)


# -- builders ------------------------------------------------------------------


def _shelf(entity, preset, rng, parts):
    """Double-sided gondola: back panel down the centre, decks facing +/-y.

    The row's long axis is local x (`gen.recipes.supermarket` rotates the row
    by 90 deg and passes the run length as `width`), so units repeat along x
    and shoppers stand on the +/-y sides -- which is also why `signs` puts this
    category's boards on the x end caps.
    """
    lx, ly, h = _extent(entity)
    accent = tuple(entity.color_rgb or (0.7, 0.7, 0.7))
    units = max(1, round(lx / 1.0))
    step = lx / units
    parts.add(PAINTED, CARCASS_RGB, _box(0, 0, h / 2, lx, 0.05, h))  # back panel
    parts.add(DARK, DARK_RGB, _box(0, 0, KICK_H / 2, lx, ly - 0.12, KICK_H))
    for i in range(units + 1):
        # The two end uprights are pulled inside the footprint face: `signs`
        # floats this category's end-cap board 0.02 m outside it, and a panel
        # flush with the face swallowed the board whole.
        x = np.clip(-lx / 2 + i * step, -lx / 2 + 0.04, lx / 2 - 0.04)
        parts.add(PAINTED, CARCASS_RGB, _box(x, 0, h / 2, 0.05, ly, h))  # upright
    for z in shelf_board_heights(entity):
        for sign in (1, -1):
            y0, y1 = 0.03 * sign, sign * ly / 2
            parts.add(STEEL, STEEL_RGB, _box(0, (y0 + y1) / 2, z, lx - 0.06, abs(y1 - y0), 0.03))
            # Front lip: the edge that catches the light and stops the deck
            # reading as a floating plank.
            parts.add(STEEL, STEEL_RGB, _box(0, y1, z + 0.03, lx - 0.06, 0.02, 0.05))
    # Valance across the top in the department accent -- the colour the
    # instruction generator names for this shelf.
    parts.add(PAINTED, accent, _box(0, 0, h - 0.09, lx, ly, 0.18))


def _fridge_case(entity, preset, rng, parts):
    """Glass-door cabinet with a lit interior behind the doors."""
    lx, ly, h = _extent(entity)
    parts.add(
        PAINTED,
        CARCASS_RGB,
        _box(-lx / 2 + 0.03, 0, h / 2, 0.06, ly, h),  # back
        _box(0, ly / 2 - 0.03, h / 2, lx, 0.06, h),  # sides
        _box(0, -ly / 2 + 0.03, h / 2, lx, 0.06, h),
        _box(0, 0, h - 0.07, lx, ly, 0.14),  # canopy
    )
    parts.add(DARK, DARK_RGB, _box(0, 0, KICK_H / 2, lx, ly, KICK_H))
    # The doors themselves carry the lit interior as an emissive map. A panel
    # placed further back is simply behind opaque glass and never seen -- the
    # same trap `facade` documents. Emissive because nothing in the rig reaches
    # inside a cabinet, so an unlit one renders as a black slot.
    interior = texture_image(
        "interior",
        (0.90, 0.93, 0.96),
        texture_seed(entity.id, "interior"),
        px=preset.entity_texture_px,
    )
    doors = max(1, round(ly / 0.75))
    step = ly / doors
    for i in range(doors):
        y = -ly / 2 + (i + 0.5) * step
        parts.add_emissive(
            interior,
            _pane(lx / 2 - 0.01, y - step / 2 + 0.045, y + step / 2 - 0.045, 0.22, h - 0.12),
        )
        parts.add(
            STEEL,
            STEEL_RGB,
            _box(lx / 2, y - step / 2 + 0.03, h / 2 + 0.05, 0.06, 0.06, h - 0.30),
            _box(lx / 2, y + step / 2 - 0.03, h / 2 + 0.05, 0.06, 0.06, h - 0.30),
        )


def _checkout(entity, preset, rng, parts):
    """Belt, till housing, scanner well and a card terminal."""
    lx, ly, h = _extent(entity)
    belt_x0, belt_x1 = -lx / 2, lx / 2 - 0.55
    parts.add(
        PAINTED,
        CARCASS_RGB,
        _box((belt_x0 + belt_x1) / 2, 0, (h - 0.22) / 2, belt_x1 - belt_x0, ly, h - 0.22),
    )
    parts.add(
        DARK,
        (0.10, 0.10, 0.11),
        _box((belt_x0 + belt_x1) / 2, 0, h - 0.20, belt_x1 - belt_x0 - 0.08, ly - 0.10, 0.04),
    )
    parts.add(STEEL, STEEL_RGB, _box(lx / 2 - 0.28, 0, h / 2, 0.55, ly, h))  # till housing
    parts.add(
        DARK,
        DARK_RGB,
        # Screen and terminal stay under the entity's declared height: the
        # footprint is the only thing the sim reads, but a fixture that stood
        # taller than its own entity would show the camera an object the world
        # model does not describe.
        _box(lx / 2 - 0.28, 0, h - 0.11, 0.30, 0.24, 0.22),  # screen
        _box(lx / 2 - 0.60, -ly / 2 + 0.10, h - 0.05, 0.12, 0.10, 0.10),  # card terminal
        _box(0, 0, KICK_H / 2, lx, ly, KICK_H),
    )


def _service_counter(entity, preset, rng, parts):
    """Counter with a recessed toe kick, an overhanging worktop and a gantry."""
    lx, ly, h = _extent(entity)
    parts.add(
        PAINTED,
        CARCASS_RGB,
        _box(0, 0, (h - 0.06 + KICK_H) / 2, lx - 0.06, ly, h - 0.06 - KICK_H),
        # Panelled front: recessed bays, so a 3 m run is not one blank slab.
        *(
            _box(lx / 2 - 0.05, y, (h + KICK_H) / 2 - 0.03, 0.04, ly / 5.5, h - KICK_H - 0.22)
            for y in np.linspace(-ly / 2 + ly / 6, ly / 2 - ly / 6, 3)
        ),
    )
    parts.add(DARK, DARK_RGB, _box(-0.04, 0, KICK_H / 2, lx - 0.14, ly - 0.06, KICK_H))
    parts.add(LAMINATE, (0.30, 0.28, 0.27), _box(0.0, 0, h - 0.03, lx, ly, 0.06))
    # Back gantry: uprights and a shelf on the staff side.
    parts.add(
        STEEL,
        STEEL_RGB,
        _box(-lx / 2 + 0.05, -ly / 2 + 0.06, h / 2, 0.05, 0.05, h),
        _box(-lx / 2 + 0.05, ly / 2 - 0.06, h / 2, 0.05, 0.05, h),
        _box(-lx / 2 + 0.07, 0, h - 0.10, 0.12, ly - 0.14, 0.03),
    )


def _cart_area(entity, preset, rng, parts):
    """Corral rails with a nest of trolleys inside them."""
    lx, ly, _ = _extent(entity)
    for sign in (1, -1):
        for z in (0.25, 0.75):
            parts.add(STEEL, STEEL_RGB, _box(0, sign * (ly / 2 - 0.04), z, lx, 0.05, 0.05))
        parts.add(
            STEEL, STEEL_RGB, _box(-lx / 2 + 0.05, sign * (ly / 2 - 0.04), 0.4, 0.05, 0.05, 0.8)
        )
    carts = max(2, int(lx / 0.32))
    for i in range(carts):
        x = -lx / 2 + 0.35 + i * 0.28
        if x > lx / 2 - 0.25:
            break
        parts.add(
            STEEL,
            (0.66, 0.67, 0.70),
            _box(x, 0, 0.62, 0.02, ly - 0.55, 0.34),  # basket back
            _box(x - 0.16, 0, 0.45, 0.30, ly - 0.60, 0.02),  # basket floor
            _box(x, 0, 0.95, 0.03, ly - 0.55, 0.03),  # handle
        )
        parts.add(DARK, DARK_RGB, _box(x - 0.10, 0, 0.05, 0.24, ly - 0.60, 0.06))


def _vending_machine(entity, preset, rng, parts):
    """Front glass over a lit product rack, in the machine's own colour.

    The front face is closed by a bezel around the window. Left open -- the
    first version of this builder emitted only a back, sides, header and a
    part-width pane -- the camera looks straight into an unlit box and the
    machine renders as a flat coloured slab.
    """
    lx, ly, h = _extent(entity)
    body = tuple(entity.color_rgb or (0.7, 0.7, 0.7))
    win_y0, win_y1 = -ly / 2 + 0.07, ly / 2 - 0.30  # window; the rest is keypad
    win_z0, win_z1 = 0.38, h - 0.32
    parts.add(
        PAINTED,
        body,
        _box(-lx / 2 + 0.04, 0, h / 2, 0.08, ly, h),  # back
        _box(0, ly / 2 - 0.05, h / 2, lx, 0.10, h),  # sides
        _box(0, -ly / 2 + 0.05, h / 2, lx, 0.10, h),
        # Bezel: the four strips of front panel around the window.
        _box(lx / 2 - 0.03, (win_y1 + ly / 2) / 2, h / 2, 0.06, ly / 2 - win_y1, h),
        _box(lx / 2 - 0.03, (win_y0 - ly / 2) / 2, h / 2, 0.06, win_y0 + ly / 2, h),
        _box(
            lx / 2 - 0.03,
            (win_y0 + win_y1) / 2,
            (win_z1 + h) / 2,
            0.06,
            win_y1 - win_y0,
            h - win_z1,
        ),
        _box(lx / 2 - 0.03, (win_y0 + win_y1) / 2, win_z0 / 2, 0.06, win_y1 - win_y0, win_z0),
        _box(0, 0, h - 0.14, lx, ly, 0.28),  # header
    )
    parts.add(
        DARK,
        DARK_RGB,
        _box(0, 0, 0.09, lx, ly, 0.18),  # kick
        _box(lx / 2 - 0.01, ly / 2 - 0.18, h - 0.62, 0.05, 0.16, 0.34),  # keypad
        _box(lx / 2 - 0.01, ly / 2 - 0.18, 0.55, 0.05, 0.20, 0.14),  # delivery flap
    )
    interior = texture_image(
        "interior", (0.95, 0.92, 0.86), texture_seed(entity.id, "interior"), px=256
    )
    # Emissive on the pane itself, not on a rack behind it: opaque glass hides
    # anything further back. See `_fridge_case`.
    parts.add_emissive(interior, _pane(lx / 2 - 0.005, win_y0, win_y1, win_z0, win_z1))


def _atm(entity, preset, rng, parts):
    """Recessed screen, keypad and card slot on a plain steel cabinet.

    Built rather than fetched for the same reason as the rest, plus one of its
    own: the manifest's only `atm` entry was Kenney's bottle-return machine
    under a different key and a tint, so an instruction naming the ATM pointed
    the camera at a recycling machine.
    """
    lx, ly, h = _extent(entity)
    parts.add(
        PAINTED,
        (0.62, 0.63, 0.66),
        _box(-0.02, 0, h / 2, lx - 0.04, ly, h),
        _box(0, 0, h - 0.05, lx, ly, 0.10),  # capping
    )
    parts.add(DARK, DARK_RGB, _box(0, 0, 0.07, lx, ly, 0.14))
    face = lx / 2
    parts.add(
        DARK,
        (0.08, 0.09, 0.11),
        _box(face - 0.04, 0, h - 0.42, 0.05, ly * 0.62, 0.34),  # screen
        _box(face - 0.05, 0, h - 0.72, 0.05, ly * 0.42, 0.16),  # keypad
    )
    parts.add(
        STEEL,
        STEEL_RGB,
        _box(face, ly * 0.24, h - 0.60, 0.04, 0.10, 0.03),  # card slot
        _box(face, -ly * 0.20, h - 0.95, 0.05, 0.22, 0.05),  # cash tray
        _box(face, 0, h - 0.22, 0.09, ly * 0.70, 0.05),  # screen hood
    )


FIXTURE_BUILDERS: dict[str, Callable] = {
    "shelf": _shelf,
    "atm": _atm,
    "fridge_case": _fridge_case,
    "checkout": _checkout,
    "service_counter": _service_counter,
    "cart_area": _cart_area,
    "vending_machine": _vending_machine,
}


def fixture_meshes(
    entity: Entity, preset: QualityPreset, seed: int
) -> list[trimesh.Trimesh] | None:
    """World-frame parts for `entity`, or None to fall back to the prism."""
    builder = FIXTURE_BUILDERS.get(entity.category)
    if builder is None or not preset.fixtures:
        return None
    lx, ly, h = _extent(entity)
    if lx < 0.2 or ly < 0.2 or h < 0.2:
        return None

    parts = Parts()
    builder(entity, preset, _rng(seed, entity.id), parts)

    surface = finish(entity.category)
    out: list[trimesh.Trimesh] = []
    for key, boxes in parts.shaded.items():
        roughness, metallic, *rgb = key
        # The category's own finish wins for painted carcass work, so
        # FINISH_BY_CATEGORY still decides how a fridge or a till reads.
        if (roughness, metallic) == PAINTED:
            roughness, metallic = surface.roughness, surface.metallic
        mesh = merge_shaded(boxes, tuple(rgb), roughness, metallic, FIXTURE_TAG)
        if mesh is not None:
            out.append(mesh)
    if parts.emissive:
        # Emissive panes keep the glass base colour and roughness, so they show
        # what is inside *and* still catch a specular highlight that tracks the
        # camera -- the cue that says the surface is glazed rather than a
        # lightbox. Emissive adds on top of the shaded result, so both survive.
        image = parts.emissive[0][0]
        quads = [quad for _, quad in parts.emissive]
        mesh = textured_quads(quads, [_PANE_UV] * len(quads), _pane_material(image), FIXTURE_TAG)
        if mesh is not None:
            out.append(mesh)

    transform = trimesh.transformations.rotation_matrix(entity.pose[2], [0, 0, 1])
    transform[:3, 3] = [entity.pose[0], entity.pose[1], entity.z_offset]
    for mesh in out:
        mesh.apply_transform(transform)
        mesh.metadata["smooth"] = False
    return out or None


_PANE_UV = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]])


def _pane_material(image) -> trimesh.visual.material.PBRMaterial:
    """Glazed pane showing a lit interior.

    Keeps the glass base colour and roughness so the pane still catches a
    specular highlight that tracks the camera -- the cue that says glazed
    rather than lightbox -- while `emissiveFactor = [1, 1, 1]` lets the
    interior image through untouched. Any other factor comes out squared; see
    `render.facade._glass_material`.
    """
    return trimesh.visual.material.PBRMaterial(
        baseColorFactor=[*GLASS_RGB, 1.0],
        emissiveTexture=image,
        emissiveFactor=[1.0, 1.0, 1.0],
        roughnessFactor=GLASS[0],
        metallicFactor=GLASS[1],
    )
