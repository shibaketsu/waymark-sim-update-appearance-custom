"""Mesh-asset manifest: category -> CC0 GLB variants (assets/meshes/manifest.yaml).

Pure YAML/zlib logic so it stays importable in environments without trimesh
(e.g. the ros pipeline env). The trimesh loader that consumes AssetSpec lives
in :mod:`waymark_sim.render.assets`.

Variant selection is crc32-based (same pattern as render.textures.texture_seed)
so it never consumes recipe RNG streams: existing layouts stay byte-identical.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from waymark_sim.gen.catalog import ASSETS_DIR, default_catalog

MESHES_DIR = ASSETS_DIR / "meshes"
MANIFEST_PATH = MESHES_DIR / "manifest.yaml"

# stretch: non-uniform fit to footprint x height. uniform: isotropic fit to the
# footprint's *xy*, deliberately free to stand taller than entity.height (that
# is the catalog's semantic prism height, not a ceiling — a bench's 0.45 m is
# its seat). height: isotropic, anchored to entity height — lamps/trees/statues
# whose visual may overhang the footprint. repeat: the uniform xy fit, then
# tiled undistorted along the long axis (a footprint that is a row of units).
SCALE_MODES = ("stretch", "uniform", "height", "repeat")
Z_MODES = ("floor", "center")
UP_AXES = ("+y", "+z")


@dataclass(frozen=True)
class AssetSpec:
    """One GLB variant for a category. `file` is relative to MESHES_DIR."""

    key: str
    category: str
    file: str
    source_url: str
    license: str
    attribution: str = ""
    source_member: str | None = None  # path inside a downloaded zip archive
    # Multi-file glTF (e.g. Poly Haven): (relative path, url) pairs downloaded
    # next to the main file before loading. source_url is the main .gltf.
    source_files: tuple[tuple[str, str], ...] = ()
    source_sha256: str | None = None  # hash of the downloaded source bytes (platform-independent)
    up_axis: str = "+y"  # GLB convention; loader rotates to sim +z up
    yaw_offset: float = 0.0  # rad, applied after up-fix so the front faces local +x
    scale_mode: str = "stretch"
    z_mode: str = "floor"  # base at z=0 | centered on height/2
    # The source GLB stages several copies of the object side by side (Poly
    # Haven ships showcase scenes); keep only the largest one. Opt-in because
    # the loader's clustering is a heuristic — see render.assets.
    single_instance: bool = False
    # Multiply entity.color_rgb into the material (baseColorFactor) so
    # color_choices categories ("red vending machine") stay consistent with
    # the instruction text.
    tint: bool = False

    @property
    def ref(self) -> str:
        return f"{self.category}/{self.key}"

    @property
    def path(self) -> Path:
        return MESHES_DIR / self.file


def _parse_entry(category: str, raw: dict) -> AssetSpec:
    source = raw.get("source", {})
    spec = AssetSpec(
        key=raw["key"],
        category=category,
        file=raw["file"],
        source_url=source.get("url", ""),
        license=source.get("license", ""),
        attribution=source.get("attribution", ""),
        source_member=source.get("member"),
        source_files=tuple(sorted((source.get("files") or {}).items())),
        source_sha256=raw.get("source_sha256"),
        up_axis=raw.get("up_axis", "+y"),
        yaw_offset=float(raw.get("yaw_offset", 0.0)),
        scale_mode=raw.get("scale_mode", "stretch"),
        z_mode=raw.get("z_mode", "floor"),
        tint=bool(raw.get("tint", False)),
        single_instance=bool(raw.get("single_instance", False)),
    )
    # bool("no") is True, so a YAML typo would silently enable the crop.
    if not isinstance(raw.get("single_instance", False), bool):
        raise ValueError(f"{spec.ref}: single_instance must be true/false")
    if spec.scale_mode not in SCALE_MODES:
        raise ValueError(f"{spec.ref}: bad scale_mode {spec.scale_mode!r}")
    if spec.z_mode not in Z_MODES:
        raise ValueError(f"{spec.ref}: bad z_mode {spec.z_mode!r}")
    if spec.up_axis not in UP_AXES:
        raise ValueError(f"{spec.ref}: bad up_axis {spec.up_axis!r}")
    return spec


def load_manifest(path: Path | str | None = None) -> dict[str, tuple[AssetSpec, ...]]:
    """category -> variants. Empty dict if the manifest file is absent."""
    path = Path(path) if path else MANIFEST_PATH
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text()) or {}
    known = default_catalog().categories
    out: dict[str, tuple[AssetSpec, ...]] = {}
    for category, entries in (raw.get("categories") or {}).items():
        if category not in known:
            raise ValueError(f"manifest category {category!r} not in landmarks.yaml")
        variants = tuple(_parse_entry(category, e) for e in entries)
        keys = [v.key for v in variants]
        if len(set(keys)) != len(keys):
            raise ValueError(f"manifest category {category!r} has duplicate keys")
        out[category] = variants
    return out


@lru_cache(maxsize=1)
def asset_manifest() -> dict[str, tuple[AssetSpec, ...]]:
    return load_manifest()


def asset_spec(ref: str) -> AssetSpec | None:
    """Look up "category/key"; None if unknown (e.g. manifest changed)."""
    category, _, key = ref.partition("/")
    for spec in asset_manifest().get(category, ()):
        if spec.key == key:
            return spec
    return None


def choose_asset(category: str, entity_id: str, seed: int) -> str | None:
    """Deterministic variant ref for an entity; None if category has no assets.

    crc32 over (seed, entity_id): stable across processes, never touches
    recipe RNG streams, and varies across worlds even though entity ids repeat.
    """
    variants = asset_manifest().get(category)
    if not variants:
        return None
    idx = zlib.crc32(f"{seed}:{entity_id}".encode()) % len(variants)
    return variants[idx].ref
