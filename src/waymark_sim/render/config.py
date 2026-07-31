"""Render configuration (no GL imports here; safe to import anywhere)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Quality = Literal["fast", "high"]


@dataclass(frozen=True)
class QualityPreset:
    """What a quality level turns on. Everything here is render-time only:
    no preset can change collision, lidar, occupancy, nav or the serialized world.
    """

    supersample: int  # render at NxN, box-downsample to width x height
    shadows: bool  # RenderFlags.SHADOWS_DIRECTIONAL
    fixture_lights: int  # indoor ceiling point lights; 4 is pyrender's hard cap
    entity_texture_px: int  # procedural entity textures
    floor_texture_px: int  # procedural floor texture
    photo_texture_px: int | None  # downscale photo maps; None = source resolution
    pbr_maps: bool  # attach the photo normal/occlusion maps
    fixtures: bool  # parametric retail fixtures in place of the prism
    dressing: bool  # stock and clutter on those fixtures
    architecture: bool  # ceiling, trim, facades
    ceiling: bool  # separate from `architecture`: top-down cameras need it off
    sky: bool  # composited sky gradient behind outdoor renders
    tonemap: bool  # ACES via the forked shader dir


# The two presets differ in cost, not in intent: both use the same lighting rig
# and the same materials, so a policy trained on "fast" observations sees the
# same world it would see at "high". "fast" simply drops the expensive parts --
# shadow maps, supersampling, ceiling fixtures, architecture and photo maps.
QUALITY_PRESETS: dict[str, QualityPreset] = {
    "fast": QualityPreset(
        supersample=1,
        shadows=False,
        fixture_lights=0,
        entity_texture_px=256,
        floor_texture_px=512,
        photo_texture_px=512,
        pbr_maps=False,
        fixtures=False,
        dressing=False,
        architecture=False,
        ceiling=False,
        sky=False,
        tonemap=False,
    ),
    "high": QualityPreset(
        supersample=3,
        shadows=True,
        fixture_lights=4,
        entity_texture_px=1024,
        floor_texture_px=2048,
        photo_texture_px=None,
        pbr_maps=True,
        fixtures=True,
        dressing=True,
        architecture=True,
        ceiling=True,
        sky=True,
        tonemap=True,
    ),
}

QUALITY_LEVELS = tuple(QUALITY_PRESETS)

# GL renderbuffers cap out well below this on most drivers; clamp supersampling
# so a large --width can never fail the allocation instead of just looking worse.
MAX_RENDER_EDGE_PX = 8192


def quality_preset(quality: str) -> QualityPreset:
    try:
        return QUALITY_PRESETS[quality]
    except KeyError:
        raise KeyError(f"unknown quality {quality!r}; known: {QUALITY_LEVELS}") from None


@dataclass(frozen=True)
class CameraModel:
    """Camera intrinsics for rendering.

    model: "pinhole" (also used for wide-angle via fov) or "fisheye"
    (equidistant approximation post-processed from a wide perspective render).
    """

    width: int = 320
    height: int = 240
    fov_x_deg: float = 90.0
    model: str = "pinhole"
    fisheye_fov_deg: float = 160.0  # output FOV when model == "fisheye"

    @property
    def yfov(self) -> float:
        """Vertical FOV in radians for the perspective render."""
        fov_x = np.deg2rad(self.fov_x_deg)
        fx = (self.width / 2) / np.tan(fov_x / 2)
        return float(2 * np.arctan((self.height / 2) / fx))


@dataclass(frozen=True)
class RenderConfig:
    width: int = 320
    height: int = 240
    front_fov_x_deg: float = 100.0  # wide-angle front camera
    front_model: str = "pinhole"  # or "fisheye"
    camera_height: float = 0.40
    camera_forward: float = 0.10
    third_back: float = 2.2
    third_up: float = 1.6
    third_pitch: float = 0.35  # rad, downward
    topdown_margin: float = 1.0
    quality: str = "high"
    # None means "use the lighting rig's value"; set a float only to override it.
    ambient: float | None = None
    sun_intensity: float | None = None

    def preset(self) -> QualityPreset:
        return quality_preset(self.quality)

    def effective_supersample(self) -> int:
        """Supersample factor clamped so the offscreen buffer stays allocatable."""
        ss = self.preset().supersample
        edge = max(self.width, self.height)
        return max(1, min(ss, MAX_RENDER_EDGE_PX // max(edge, 1)))

    def front_camera(self) -> CameraModel:
        return CameraModel(
            width=self.width,
            height=self.height,
            fov_x_deg=self.front_fov_x_deg,
            model=self.front_model,
        )

    def third_camera(self) -> CameraModel:
        return CameraModel(width=self.width, height=self.height, fov_x_deg=75.0)
