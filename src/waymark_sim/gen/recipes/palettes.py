"""Genre colour palettes for storefronts and plaza buildings.

Pure data (no imports) so recipes can share it without coupling, the same
convention as `genres.py`.

The old colours were a spread of pastels -- every store a different high-value,
medium-saturation hue -- which is the single strongest "toy" cue in the mall
render. Real retail is not built that way. Two rules produce the difference:

1. **Cladding is a building material, not a brand.** Stone, plaster, brick and
   painted panel are low-chroma and either light or quite dark. That is what
   `cladding` is, and it is what lands on `Entity.color_rgb`.
2. **The brand colour lives on the fascia**, the sign band above the shopfront,
   where it occupies a tenth of the elevation instead of all of it. That is
   `fascia`, read at render time by `render.facade`.

Splitting the two is what lets a pharmacy read as green and a jeweller as black
without turning the concourse into a paint chart. Values are linear RGB, matching
`Entity.color_rgb`.
"""

Vec3 = tuple[float, float, float]

# genre key -> (fascia / sign band, cladding)
STORE_PALETTE: dict[str, tuple[Vec3, Vec3]] = {
    "cafe": ((0.28, 0.17, 0.11), (0.72, 0.66, 0.58)),
    "bookstore": ((0.18, 0.24, 0.35), (0.78, 0.76, 0.71)),
    "pharmacy": ((0.05, 0.42, 0.30), (0.86, 0.86, 0.84)),
    "clothing": ((0.16, 0.15, 0.16), (0.84, 0.81, 0.77)),
    "toys": ((0.82, 0.42, 0.10), (0.80, 0.78, 0.74)),
    "electronics": ((0.10, 0.16, 0.34), (0.70, 0.71, 0.73)),
    "bakery": ((0.44, 0.28, 0.14), (0.82, 0.76, 0.65)),
    "flowers": ((0.22, 0.38, 0.22), (0.83, 0.82, 0.78)),
    "shoes": ((0.24, 0.18, 0.15), (0.75, 0.72, 0.68)),
    "sports": ((0.09, 0.30, 0.45), (0.74, 0.75, 0.76)),
    "jewelry": ((0.13, 0.12, 0.13), (0.80, 0.77, 0.70)),
    "mobile": ((0.20, 0.22, 0.26), (0.82, 0.82, 0.82)),
    "pets": ((0.36, 0.26, 0.14), (0.79, 0.76, 0.70)),
    "games": ((0.26, 0.13, 0.34), (0.66, 0.65, 0.68)),
    "restaurant": ((0.40, 0.13, 0.12), (0.76, 0.72, 0.66)),
    "food": ((0.52, 0.30, 0.10), (0.81, 0.77, 0.70)),
}

# genre key -> cladding. Civic and commercial stock: limestone, render, brick,
# precast concrete, curtain wall. Saturation stays under ~0.15 throughout.
BUILDING_PALETTE: dict[str, Vec3] = {
    "hotel": (0.80, 0.76, 0.68),
    "bank": (0.78, 0.77, 0.73),
    "museum": (0.83, 0.81, 0.76),
    "cinema": (0.46, 0.44, 0.46),
    "office": (0.62, 0.65, 0.68),
    "apartment": (0.72, 0.66, 0.58),
    "library": (0.76, 0.73, 0.66),
    "post": (0.70, 0.68, 0.64),
    "cityhall": (0.82, 0.80, 0.74),
    "clinic": (0.84, 0.84, 0.82),
    "gym": (0.52, 0.53, 0.55),
    "school": (0.74, 0.70, 0.62),
    "theater": (0.44, 0.38, 0.38),
    "dept_store": (0.68, 0.66, 0.65),
    "police": (0.58, 0.62, 0.68),
    "fire": (0.58, 0.40, 0.36),
}

# For slots beyond the genre vocabulary: plain background stock.
NEUTRAL_CLADDING: tuple[Vec3, ...] = (
    (0.76, 0.74, 0.70),
    (0.68, 0.67, 0.65),
    (0.80, 0.78, 0.73),
    (0.60, 0.61, 0.63),
)

# How far the per-building `shade` draw is allowed to move a palette entry.
# Weathering and paint age, not a different building.
TONE_RANGE = (0.88, 1.10)


def toned(rgb: Vec3, shade: float, lo: float = 0.68, hi: float = 0.85) -> Vec3:
    """Modulate a palette colour by a recipe's existing `shade` draw.

    `shade` keeps its original uniform(lo, hi) distribution so the recipe's RNG
    stream is untouched; only its meaning changes, from "the whole colour" to
    "how weathered this one is".
    """
    t = (max(lo, min(hi, shade)) - lo) / (hi - lo)
    gain = TONE_RANGE[0] + (TONE_RANGE[1] - TONE_RANGE[0]) * t
    return (min(1.0, rgb[0] * gain), min(1.0, rgb[1] * gain), min(1.0, rgb[2] * gain))
