"""Procedural texture synthesis (numpy/PIL only, no GL imports).

Every generator modulates the entity's base color so that color variants
(red vs. blue vending machines etc.) stay distinguishable while gaining
structure. All randomness comes from the seed passed in; `texture_seed`
uses crc32 because Python's hash() is randomized per process.
"""

from __future__ import annotations

import zlib
from functools import lru_cache

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

Vec3 = tuple[float, float, float]

TEXTURE_KINDS = (
    "shelf",
    "panel",
    "wood",
    "brick",
    "plaster",
    "foliage",
    "stone",
    "metal",
    "facade",
    "tile",
    "pavement",
    "fabric",
    "interior",
)


# Metres one texture tile spans, derived from each generator's internal grid so
# the features come out at their real size: `facade` draws a 5x5 window grid, so
# 16 m gives ~3.2 m storeys and ~3.2 m bays; `brick` draws 8 courses, so 0.6 m
# gives 7.5 cm bricks.
#
# `None` means "one tile spans the whole object" -- the right answer only for
# patterns that are a layout of the object rather than a repeating material:
# `shelf` (5 boards from floor to top), `panel` (a machine's display and button
# rows) and `plaster` (whose bottom 10% is a skirting board).
#
# Getting this wrong is very visible: sizing the facade tile by building height
# rendered 2.5 m windows that read as black holes from across the plaza.
TEXTURE_TILE_M: dict[str, float | None] = {
    "shelf": None,
    "panel": None,
    "plaster": None,
    "wood": 1.0,
    "brick": 0.6,
    "foliage": 1.0,
    "stone": 1.5,
    "metal": 1.2,
    "facade": 16.0,
    "tile": 4.0,
    "pavement": 3.0,
    "fabric": 0.5,
    "interior": None,
}


def texture_tile_meters(kind: str, object_height: float) -> float:
    """Metres per texture tile for `kind` on an object of this height."""
    tile = TEXTURE_TILE_M.get(kind)
    return max(object_height, 0.5) if tile is None else tile


def texture_seed(entity_id: str, kind: str) -> int:
    """Stable per-entity seed (crc32: identical across processes)."""
    return zlib.crc32(f"{kind}:{entity_id}".encode())


def _grid(px: int, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Row/col tile indices and within-tile coordinates in [0, 1)."""
    ys, xs = np.mgrid[0:px, 0:px]
    tile = px / n
    return ys // int(tile), xs // int(tile), (ys % int(tile)) / tile, (xs % int(tile)) / tile


def _smooth_noise(rng: np.random.Generator, px: int, sigma: float) -> np.ndarray:
    """Zero-mean low-pass noise, normalized to unit peak amplitude."""
    noise = gaussian_filter(rng.standard_normal((px, px)), sigma)
    return noise / max(np.abs(noise).max(), 1e-9)


def _tex_shelf(rng, base, px):
    """Horizontal shelf boards with colored 'package' rectangles between them."""
    img = np.tile(base * 0.95, (px, px, 1))
    boards = 5
    _, _, fy, _ = _grid(px, boards)
    img[fy > 0.92] = base * 0.45  # board edge shadow line
    for r in range(boards):
        x = 0
        while x < px:
            w = int(rng.uniform(0.05, 0.14) * px)
            hue = rng.uniform(0.25, 1.0, size=3)
            h0 = int((r + 0.30 + rng.uniform(0, 0.15)) * px / boards)
            h1 = int((r + 0.90) * px / boards)
            if rng.random() < 0.85:
                img[h0:h1, x : x + w] = np.clip(hue, 0, 1)
            x += w + int(0.01 * px) + 1
    return img


def _tex_panel(rng, base, px):
    """Machine front: body in base color, dark display band, button/slot rows."""
    img = np.tile(base, (px, px, 1))
    img *= 1.0 + 0.04 * _smooth_noise(rng, px, px / 16)[..., None]
    d0, d1 = int(0.10 * px), int(0.38 * px)
    img[d0:d1, int(0.10 * px) : int(0.90 * px)] = 0.10  # display window
    for i in range(3):  # product/button rows
        y0 = int((0.48 + 0.14 * i) * px)
        for j in range(5):
            x0 = int((0.12 + 0.16 * j) * px)
            shade = 0.75 + 0.35 * rng.random()
            img[y0 : y0 + int(0.08 * px), x0 : x0 + int(0.10 * px)] = np.clip(
                base * shade + 0.15, 0, 1
            )
    img[int(0.94 * px) :, :] = base * 0.5  # kick plate
    return img


def _tex_wood(rng, base, px):
    """Vertical planks with per-plank value jitter and fine grain."""
    planks = 6
    _, col, _, fx = _grid(px, planks)
    jitter = rng.uniform(0.75, 1.1, size=planks + 1)[col]
    grain = 0.06 * _smooth_noise(rng, px, (2, px / 24))
    img = base[None, None, :] * (jitter + grain)[..., None]
    img[fx > 0.95] *= 0.55  # plank gap
    return img


def _tex_brick(rng, base, px):
    """Staggered brick courses with light mortar lines."""
    courses = 8
    row, _, fy, fx = _grid(px, courses)
    fx = (fx + 0.5 * (row % 2)) % 1.0
    jitter = rng.uniform(0.8, 1.1, size=(courses + 1, courses + 1))[
        row, ((fx * courses).astype(int) + row) % (courses + 1)
    ]
    img = base[None, None, :] * jitter[..., None]
    mortar = (fy > 0.85) | (np.abs(fx - 0.5) < 0.03)
    img[mortar] = 0.82
    return img


def _tex_plaster(rng, base, px):
    """Subtle mottled noise plus a darker baseboard at the bottom."""
    img = np.tile(base, (px, px, 1))
    img *= 1.0 + 0.05 * _smooth_noise(rng, px, px / 10)[..., None]
    img += 0.02 * _smooth_noise(rng, px, 1.5)[..., None]
    img[int(0.90 * px) :, :] = base * 0.55
    return img


def _tex_foliage(rng, base, px):
    """Leafy clumps: two octaves of low-pass noise around the base green."""
    n1 = _smooth_noise(rng, px, px / 20)
    n2 = _smooth_noise(rng, px, px / 60)
    img = base[None, None, :] * (0.85 + 0.30 * n1 + 0.15 * n2)[..., None]
    img[..., 1] *= 1.08  # keep it leaning green
    return img


def _tex_stone(rng, base, px):
    """Blotchy quantized noise resembling stone facing."""
    levels = np.digitize(_smooth_noise(rng, px, px / 14), [-0.3, 0.0, 0.3])
    shades = np.array([0.75, 0.9, 1.0, 1.1])[levels]
    img = base[None, None, :] * shades[..., None]
    img += 0.03 * _smooth_noise(rng, px, 1.0)[..., None]
    return img


def _tex_metal(rng, base, px):
    """Brushed metal: horizontal streaks with a soft vertical sheen."""
    streaks = gaussian_filter(rng.standard_normal((px, px)), (0.5, px / 6))
    streaks /= max(np.abs(streaks).max(), 1e-9)
    sheen = 0.10 * np.cos(np.linspace(0, 2 * np.pi, px))[None, :]
    img = base[None, None, :] * (0.95 + 0.10 * streaks + sheen)[..., None]
    return img


def _tex_facade(rng, base, px):
    """Building/storefront: glazed window grid with frames, on the base color.

    Glass is drawn as a sky reflection rather than a dark hole. We have no
    environment map, so an unlit window that is merely "dark blue" renders as a
    black rectangle once the wall it sits on is in shade -- which is what real
    facades never look like. Reflecting the sky keeps them readable from both
    the sunlit and the shaded side.
    """
    img = np.tile(base, (px, px, 1))
    img *= 1.0 + 0.04 * _smooth_noise(rng, px, px / 12)[..., None]
    row, col, fy, fx = _grid(px, 5)
    pane = (fx > 0.20) & (fx < 0.80) & (fy > 0.25) & (fy < 0.85) & (row > 0)
    frame = (fx > 0.16) & (fx < 0.84) & (fy > 0.21) & (fy < 0.89) & (row > 0) & ~pane
    sky = np.array([0.50, 0.60, 0.74])
    interior = np.array([0.96, 0.88, 0.70])
    lit = rng.random((6, 6)) < 0.3
    # A vertical gradient across each pane reads as the sky-to-ground reflection.
    gradient = (1.12 - 0.42 * fy)[..., None]
    glass = np.where(lit[row % 6, col % 6][..., None], interior, sky * gradient)
    img[pane] = np.clip(glass, 0.0, 1.0)[pane]
    img[frame] = base * 0.62
    return img


def _tex_tile(rng, base, px):
    """Floor tiles: grout grid with per-tile value jitter."""
    n = 8
    row, col, fy, fx = _grid(px, n)
    jitter = rng.uniform(0.92, 1.05, size=(n + 1, n + 1))[row, col]
    img = base[None, None, :] * jitter[..., None]
    img += 0.015 * _smooth_noise(rng, px, 1.5)[..., None]
    img[(fx < 0.03) | (fy < 0.03)] = base * 0.7
    return img


def _tex_pavement(rng, base, px):
    """Outdoor pavers: coarser tiles, stronger jitter, speckle."""
    n = 4
    row, col, fy, fx = _grid(px, n)
    fx = (fx + 0.5 * (row % 2)) % 1.0
    jitter = rng.uniform(0.82, 1.08, size=(n + 1, n + 2))[row, col + (row % 2)]
    img = base[None, None, :] * jitter[..., None]
    img += 0.05 * _smooth_noise(rng, px, 2.0)[..., None]
    img[(fx < 0.025) | (fy < 0.025)] = base * 0.6
    return img


def _tex_fabric(rng, base, px):
    """Woven look: fine two-direction ripple plus faint wide stripes."""
    ys, xs = np.mgrid[0:px, 0:px]
    weave = 0.05 * (np.sin(xs * 2 * np.pi / 6) + np.sin(ys * 2 * np.pi / 6))
    stripes = 0.08 * np.sin(xs * 2 * np.pi / (px / 3))
    img = base[None, None, :] * (0.95 + weave + stripes)[..., None]
    img += 0.02 * _smooth_noise(rng, px, 1.0)[..., None]
    return img


def _tex_interior(rng, base, px):
    """What is visible through a shop window, bound as an emissive map.

    Emissive, not albedo: this panel sits behind glazing and inside the volume,
    where no light in the rig reaches it, so lighting it any other way leaves a
    black hole. `render.facade` binds it with `emissiveFactor = [1, 1, 1]`, the
    only value that survives pyrender's double-apply -- with a texture bound the
    shader lands on exactly the texel, so this image is the literal output.

    The sky-to-ground gradient of `_tex_facade` is kept: it is what stops an
    unlit bay from reading as a hole, and it is still needed here because the
    top of a deep interior really is darker than the display window.
    """
    fy = np.linspace(0.0, 1.0, px)[:, None, None]
    # Values stay well under the sunlit cladding they sit next to (~0.6): the
    # brightest thing in a daylit street is not a shop window. A uniformly
    # bright pane reads as backlit frosted glass, which is what the first
    # version of this generator produced.
    ceiling = np.array([0.52, 0.47, 0.40])
    depth = np.array([0.09, 0.085, 0.09])
    column = depth + (ceiling - depth) * np.clip(1.15 - 1.5 * fy, 0.0, 1.0)  # (px, 1, 3)
    img = np.tile(column, (1, px, 1))
    img *= 1.0 + 0.18 * _smooth_noise(rng, px, px / 10)[..., None]
    # A lit ceiling line near the top and a back wall, so the eye reads depth.
    img[: int(px * 0.10)] *= 1.7
    # Fittings: shelving runs and a few bright displays.
    for _ in range(rng.integers(4, 9)):
        y0 = int(rng.integers(int(px * 0.15), int(px * 0.80)))
        x0 = int(rng.integers(0, px - px // 5))
        img[y0 : y0 + max(2, px // 22), x0 : x0 + px // 5] *= rng.uniform(1.4, 2.1)
    # A dark floor band so the pane has a bottom edge rather than glowing out.
    img[int(px * 0.88) :] *= 0.35
    return np.clip(img * (0.65 + 0.35 * float(np.asarray(base).mean())), 0.0, 1.0)


_GENERATORS = {
    "shelf": _tex_shelf,
    "panel": _tex_panel,
    "wood": _tex_wood,
    "brick": _tex_brick,
    "plaster": _tex_plaster,
    "foliage": _tex_foliage,
    "stone": _tex_stone,
    "metal": _tex_metal,
    "facade": _tex_facade,
    "tile": _tex_tile,
    "pavement": _tex_pavement,
    "fabric": _tex_fabric,
    "interior": _tex_interior,
}


@lru_cache(maxsize=256)
def texture_image(kind: str, color_rgb: Vec3, seed: int, px: int = 256) -> Image.Image:
    """Procedural texture for one entity; deterministic in (kind, color, seed, px)."""
    if kind not in _GENERATORS:
        raise KeyError(f"unknown texture kind {kind!r}; known: {TEXTURE_KINDS}")
    rng = np.random.default_rng(seed)
    base = np.asarray(color_rgb, dtype=np.float64)
    arr = _GENERATORS[kind](rng, base, px)
    return Image.fromarray((np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8))


FLOOR_BY_RECIPE = {
    "supermarket": ("tile", (0.87, 0.86, 0.83)),
    "mall": ("tile", (0.84, 0.80, 0.74)),
    "plaza": ("pavement", (0.62, 0.60, 0.57)),
}


def floor_texture_kind(recipe: str) -> str | None:
    """Texture kind for a recipe's floor; None -> checkerboard fallback."""
    spec = FLOOR_BY_RECIPE.get(recipe)
    return spec[0] if spec is not None else None


def floor_texture(recipe: str, outdoor: bool, px: int = 512) -> Image.Image | None:
    """Per-recipe floor texture; None -> caller falls back to the checkerboard."""
    spec = FLOOR_BY_RECIPE.get(recipe)
    if spec is None:
        return None
    kind, color = spec
    return texture_image(kind, color, texture_seed(recipe, kind), px=px)


def checker_texture(px: int = 512, tiles: int = 16, a: int = 200, b: int = 228) -> Image.Image:
    """Neutral checkerboard used as the floor fallback when no recipe texture."""
    tile = px // tiles
    ys, xs = np.mgrid[0:px, 0:px]
    checker = (((ys // tile) + (xs // tile)) % 2).astype(np.uint8)
    img = np.where(checker[..., None] == 0, a, b).astype(np.uint8)
    img = np.repeat(img, 3, axis=2)
    return Image.fromarray(img)
