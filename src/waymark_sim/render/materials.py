"""Every PBR material in the renderer is built here (numpy/PIL/trimesh, no GL).

Two things this module owns and nothing else may duplicate:

**Surface finish.** Roughness and metallic used to be hardcoded to 0.9 / 0.0 for
every surface in the world, so a stainless checkout counter, a fridge door and a
plaster wall all shaded identically. `FINISH_BY_CATEGORY` gives each catalog
category a plausible pair.

**No metallic-roughness texture, ever.** pyrender's `mesh.frag` reads
`roughness *= mr.r; metallic *= mr.g`, while the glTF spec -- and therefore
three.js, and therefore the viser mirror -- reads green as roughness and blue as
metallic. No single packing can be right in both, and splitting the material per
consumer would fork `world_meshes` into two targets and break the "one geometry,
many derivations" principle. Per-texel roughness is the least visible of the
three maps at observation resolution, so we ship base colour + normal + AO with
scalar roughness and metallic. If per-texel roughness is ever wanted, fix the
channel read in the forked shader; do not add the texture here.

**Normal maps are for the browser.** pyrender accepts a `normalTexture` and its
shader samples it, but the sampling block ends in a literal
`return n; // TODO NORMAL MAPPING` and it needs a TANGENT vertex buffer that
trimesh never produces. Measured: adding or removing the normal map moves the
rendered plaza ground by 0.1/255. We still author it, because viser ships the
material through a GLB into three.js, which does real normal mapping — and
because whatever replaces pyrender will want it. Do not expect relief in
`front_rgb`; the occlusion map is the one that measurably changes the offscreen
render (~3/255 on the same patch).

Emissive has a matching trap: `mesh.frag` computes
`color += emissive * material.emissive_factor` where `emissive` already *is* the
factor when no emissive texture is bound, so the factor is squared and only 1.0
survives the round trip.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from waymark_sim.gen.catalog import default_catalog
from waymark_sim.gen.texture_assets import TextureSpec, choose_texture

Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class SurfaceFinish:
    roughness: float
    metallic: float


DEFAULT_FINISH = SurfaceFinish(0.90, 0.0)

FINISH_BY_CATEGORY: dict[str, SurfaceFinish] = {
    # Architecture: matte, never metallic.
    "wall": SurfaceFinish(0.92, 0.0),
    "pillar": SurfaceFinish(0.85, 0.0),
    "barrier": SurfaceFinish(0.90, 0.0),
    "path": SurfaceFinish(0.80, 0.0),
    "store": SurfaceFinish(0.55, 0.0),
    "building": SurfaceFinish(0.70, 0.0),
    # Render-time architecture, not a catalog category: a lay-in ceiling tile.
    "ceiling": SurfaceFinish(0.95, 0.0),
    # Painted or laminated fixtures.
    "shelf": SurfaceFinish(0.70, 0.0),
    "service_counter": SurfaceFinish(0.65, 0.0),
    "bench": SurfaceFinish(0.70, 0.0),
    "promo_bin": SurfaceFinish(0.80, 0.0),
    "kiosk": SurfaceFinish(0.45, 0.05),
    "info_board": SurfaceFinish(0.30, 0.10),
    "vending_machine": SurfaceFinish(0.35, 0.15),
    # Bare and brushed metal.
    "checkout": SurfaceFinish(0.35, 0.85),
    "atm": SurfaceFinish(0.30, 0.80),
    "cart_area": SurfaceFinish(0.35, 0.90),
    "street_lamp": SurfaceFinish(0.35, 0.70),
    "fridge_case": SurfaceFinish(0.25, 0.35),
    # Floor clutter.
    "trash_bin": SurfaceFinish(0.40, 0.75),
    "hydrant": SurfaceFinish(0.55, 0.20),
    "wet_floor_sign": SurfaceFinish(0.45, 0.0),
    # Stone, wet and dry.
    "fountain": SurfaceFinish(0.18, 0.0),
    "statue": SurfaceFinish(0.75, 0.0),
    # Anything organic.
    "plant": SurfaceFinish(0.85, 0.0),
    "planter": SurfaceFinish(0.85, 0.0),
    "tree": SurfaceFinish(0.85, 0.0),
    "flower_bed": SurfaceFinish(0.85, 0.0),
}


def finish(category: str) -> SurfaceFinish:
    return FINISH_BY_CATEGORY.get(category, DEFAULT_FINISH)


@lru_cache(maxsize=128)
def _load(path_str: str, max_px: int | None = None) -> Image.Image | None:
    """Load a photo map off disk; None when it has not been fetched.

    Keyed by path string rather than `Path` so the cache is shared with
    `_neutralize`, which takes the same key. `max_px` caps the longest edge:
    the shipped map sets go up to 2K, and `fast` exists to be cheap, so it
    downsamples once here rather than uploading full-resolution maps per world.
    """
    path = Path(path_str)
    if not path.exists():
        return None
    with Image.open(path) as img:
        out = img.convert("RGB")
    if max_px is not None and max(out.size) > max_px:
        out.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
    return out


@lru_cache(maxsize=64)
def _neutralize(path_str: str) -> Image.Image | None:
    """Strip a photo's own hue so a tint reads as the tint.

    A red brick photo multiplied by a blue tint gives mud. Converting to
    luminance first and rescaling to preserve the mean brightness keeps the
    structure while letting `color_rgb` decide the hue -- which matters because
    those are exactly the categories whose colour the instruction text names.
    """
    img = _load(path_str)
    if img is None:
        return None
    arr = np.asarray(img, dtype=np.float64)
    luma = arr @ np.array([0.2126, 0.7152, 0.0722])
    scale = arr.mean() / max(luma.mean(), 1e-6)
    gray = np.clip(luma * scale, 0, 255).astype(np.uint8)
    return Image.fromarray(np.repeat(gray[..., None], 3, axis=2))


def is_tinted(category: str) -> bool:
    """True for categories whose colour the instruction generator names.

    `gen/instructions.py` only ever reads `semantics["color"]`, and only
    categories with `color_choices` set it. Everything else may have its flat
    colour replaced by a photo outright.
    """
    try:
        return bool(default_catalog().spec(category).color_choices)
    except KeyError:
        return False


def photo_spec(slot: str, entity_id: str, seed: int) -> TextureSpec | None:
    """A downloaded photo variant for this slot, or None to fall back."""
    spec = choose_texture(slot, entity_id, seed)
    return spec if spec is not None and spec.downloaded() else None


def photo_material(
    spec: TextureSpec,
    category: str,
    tint_rgb: Vec3 | None,
    *,
    max_px: int | None = None,
    pbr_maps: bool = True,
) -> trimesh.visual.material.PBRMaterial:
    """PBR material from a photo map set, tinted only when identity requires it.

    `max_px` and `pbr_maps` come from the quality preset: `fast` downsamples the
    base colour and drops the normal/occlusion maps entirely, which is most of
    the cost of a map set for the one map that actually changes the offscreen
    render by ~3/255.
    """
    color_ref = spec.maps["color"]
    tint = tint_rgb if (spec.tint or is_tinted(category)) and tint_rgb else None
    base = _neutralize(str(color_ref.path)) if tint else _load(str(color_ref.path), max_px)
    if base is not None and tint and max_px is not None and max(base.size) > max_px:
        base = base.copy()
        base.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
    normal_ref, ao_ref = spec.map_ref("normal"), spec.map_ref("ao")
    surface = finish(category)
    return trimesh.visual.material.PBRMaterial(
        baseColorTexture=base,
        baseColorFactor=[*(tint or (1.0, 1.0, 1.0)), 1.0],
        normalTexture=_load(str(normal_ref.path), max_px) if normal_ref and pbr_maps else None,
        occlusionTexture=_load(str(ao_ref.path), max_px) if ao_ref and pbr_maps else None,
        roughnessFactor=surface.roughness,
        metallicFactor=surface.metallic,
    )


def procedural_material(image: Image.Image, category: str) -> trimesh.visual.material.PBRMaterial:
    """PBR material for a procedurally generated texture (no photo available)."""
    surface = finish(category)
    return trimesh.visual.material.PBRMaterial(
        baseColorTexture=image,
        roughnessFactor=surface.roughness,
        metallicFactor=surface.metallic,
    )
