"""Render configuration (no GL imports here; safe to import anywhere)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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
    ambient: float = 0.42
    sun_intensity: float = 3.5

    def front_camera(self) -> CameraModel:
        return CameraModel(
            width=self.width,
            height=self.height,
            fov_x_deg=self.front_fov_x_deg,
            model=self.front_model,
        )

    def third_camera(self) -> CameraModel:
        return CameraModel(width=self.width, height=self.height, fov_x_deg=75.0)
