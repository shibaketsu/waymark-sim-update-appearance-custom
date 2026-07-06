"""Asset catalog loader: category vocabulary from assets/catalog/landmarks.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"


@dataclass(frozen=True)
class ColorChoice:
    key: str
    rgb: tuple[float, float, float]
    names: dict[str, str]


@dataclass(frozen=True)
class CategorySpec:
    key: str
    height: float
    names: dict[str, str]
    color_rgb: tuple[float, float, float] | None = None
    landmark: bool = False
    color_choices: tuple[ColorChoice, ...] = ()
    texture: str | None = None


@dataclass(frozen=True)
class AssetCatalog:
    categories: dict[str, CategorySpec] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path | str | None = None) -> AssetCatalog:
        path = Path(path) if path else ASSETS_DIR / "catalog" / "landmarks.yaml"
        raw = yaml.safe_load(path.read_text())
        categories = {}
        for key, spec in raw["categories"].items():
            choices = tuple(
                ColorChoice(key=c["key"], rgb=tuple(c["rgb"]), names=dict(c["names"]))
                for c in spec.get("color_choices", [])
            )
            categories[key] = CategorySpec(
                key=key,
                height=float(spec["height"]),
                names=dict(spec["names"]),
                color_rgb=tuple(spec["color_rgb"]) if "color_rgb" in spec else None,
                landmark=bool(spec.get("landmark", False)),
                color_choices=choices,
                texture=spec.get("texture"),
            )
        return cls(categories=categories)

    def spec(self, key: str) -> CategorySpec:
        return self.categories[key]


@lru_cache(maxsize=1)
def default_catalog() -> AssetCatalog:
    return AssetCatalog.load()
