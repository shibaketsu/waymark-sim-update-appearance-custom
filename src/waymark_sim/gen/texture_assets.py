"""Photo-texture manifest: slot -> CC0 PBR map sets (assets/textures/manifest.yaml).

A slot is either a catalog category name (``wall``, ``pillar``) or a
``floor/<recipe>`` pseudo-slot for the ground plane. Each variant carries a set
of maps -- base colour plus, where the source provides them, a tangent-space
normal map and an ambient-occlusion map. Those two are what turn a flat photo
into a surface with relief: the procedural generators can only fake structure by
darkening the albedo, which stays flat under any light.

Pure YAML/zlib logic so it stays importable without PIL or GL; the image loader
lives in :mod:`waymark_sim.render.textures` and the material assembly in
:mod:`waymark_sim.render.materials`.

Variant selection is crc32-based (the same pattern as
``mesh_assets.choose_asset``) so it never consumes recipe RNG streams and
existing layouts stay byte-identical.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from waymark_sim.gen.catalog import ASSETS_DIR, default_catalog

TEXTURES_DIR = ASSETS_DIR / "textures"
MANIFEST_PATH = TEXTURES_DIR / "manifest.yaml"

# `color` is required; the others are optional and simply absent for sources
# that do not publish them.
MAP_ROLES = ("color", "normal", "ao")
# Pseudo-slot prefixes that are not catalog categories: the ground plane and
# render-time architecture, neither of which is an entity.
SLOT_PREFIXES = ("floor/", "arch/")


@dataclass(frozen=True)
class MapRef:
    """One image file within a variant. `file` is relative to TEXTURES_DIR."""

    role: str
    file: str
    member: str | None = None  # path inside the downloaded zip, if any
    sha256: str | None = None  # digest of the raw bytes written by fetch_textures

    @property
    def path(self) -> Path:
        return TEXTURES_DIR / self.file


@dataclass(frozen=True)
class TextureSpec:
    """One photo variant for a slot."""

    key: str
    slot: str
    source_url: str
    license: str
    attribution: str = ""
    maps: dict[str, MapRef] = field(default_factory=dict)
    tile_m: float = 2.0  # metres per texture repeat
    # Multiply entity.color_rgb into the image so color_choices categories
    # ("the purple promo bin") stay consistent with the instruction text.
    tint: bool = False

    @property
    def ref(self) -> str:
        return f"{self.slot}/{self.key}"

    def map_ref(self, role: str) -> MapRef | None:
        return self.maps.get(role)

    def downloaded(self) -> bool:
        """True when at least the base colour is on disk."""
        color = self.maps.get("color")
        return color is not None and color.path.exists()


def _parse_entry(slot: str, slot_cfg: dict, raw: dict) -> TextureSpec:
    source = raw.get("source", {})
    maps = {}
    for role, entry in (raw.get("maps") or {}).items():
        if role not in MAP_ROLES:
            raise ValueError(f"{slot}/{raw['key']}: unknown map role {role!r}; known: {MAP_ROLES}")
        maps[role] = MapRef(
            role=role,
            file=entry["file"],
            member=entry.get("member"),
            sha256=entry.get("sha256"),
        )
    spec = TextureSpec(
        key=raw["key"],
        slot=slot,
        source_url=source.get("url", ""),
        license=source.get("license", ""),
        attribution=source.get("attribution", ""),
        maps=maps,
        # Per-variant, falling back to the slot default: physical scale is a
        # property of the photographed material, not of the slot. A polished
        # travertine slab and a 200 mm tile both belong on a mall floor and
        # cannot share one metres-per-repeat.
        tile_m=float(raw.get("tile_m", slot_cfg.get("tile_m", 2.0))),
        tint=bool(slot_cfg.get("tint", False)),
    )
    if "color" not in spec.maps:
        raise ValueError(f"{spec.ref}: a variant must at least provide a colour map")
    if spec.tile_m <= 0:
        raise ValueError(f"{spec.ref}: tile_m must be positive")
    return spec


def load_manifest(path: Path | str | None = None) -> dict[str, tuple[TextureSpec, ...]]:
    """slot -> variants. Empty dict when the manifest file is absent."""
    path = Path(path) if path else MANIFEST_PATH
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text()) or {}
    known = default_catalog().categories
    out: dict[str, tuple[TextureSpec, ...]] = {}
    for slot, cfg in (raw.get("slots") or {}).items():
        if slot not in known and not slot.startswith(SLOT_PREFIXES):
            raise ValueError(f"manifest slot {slot!r} not in landmarks.yaml or {SLOT_PREFIXES}")
        variants = tuple(_parse_entry(slot, cfg, e) for e in cfg.get("variants") or ())
        keys = [v.key for v in variants]
        if len(set(keys)) != len(keys):
            raise ValueError(f"manifest slot {slot!r} has duplicate keys")
        out[slot] = variants
    return out


@lru_cache(maxsize=1)
def texture_manifest() -> dict[str, tuple[TextureSpec, ...]]:
    return load_manifest()


def choose_texture(slot: str, entity_id: str, seed: int) -> TextureSpec | None:
    """Deterministic variant for an entity; None if the slot has no photos.

    crc32 over (seed, entity_id): stable across processes, never touches recipe
    RNG streams, and varies across worlds even though entity ids repeat.
    """
    variants = texture_manifest().get(slot)
    if not variants:
        return None
    idx = zlib.crc32(f"{seed}:{entity_id}".encode()) % len(variants)
    return variants[idx]
