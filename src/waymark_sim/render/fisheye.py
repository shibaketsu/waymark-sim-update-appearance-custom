"""Equidistant fisheye approximation as a postprocess remap of a wide
perspective render (MVP approach; swap for a true fisheye projection later).

Perspective source: r_p = f_p * tan(theta). Fisheye target: r_f = f_f * theta.
The remap tables are computed once per (camera, size) and cached.
"""

from __future__ import annotations

import cv2
import numpy as np

from waymark_sim.render.config import CameraModel

_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


def _remap_tables(cam: CameraModel) -> tuple[np.ndarray, np.ndarray]:
    key = (cam.width, cam.height, cam.fov_x_deg, cam.fisheye_fov_deg)
    if key in _CACHE:
        return _CACHE[key]
    w, h = cam.width, cam.height
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0

    f_p = (w / 2) / np.tan(np.deg2rad(cam.fov_x_deg) / 2)  # perspective focal (px)
    theta_max = np.deg2rad(cam.fisheye_fov_deg) / 2
    f_f = (w / 2) / theta_max  # equidistant focal (px)

    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    dx, dy = xs - cx, ys - cy
    r_f = np.hypot(dx, dy)
    theta = r_f / f_f
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.where(r_f > 1e-9, f_p * np.tan(np.minimum(theta, np.pi / 2 - 1e-3)) / r_f, 0.0)
    map_x = (cx + dx * scale).astype(np.float32)
    map_y = (cy + dy * scale).astype(np.float32)
    # Angles beyond the fisheye FOV (corners) and beyond the perspective FOV
    # map out of bounds -> filled black by cv2.remap's border mode.
    invalid = theta > theta_max
    map_x[invalid] = -1
    map_y[invalid] = -1
    _CACHE[key] = (map_x, map_y)
    return _CACHE[key]


def fisheye_postprocess(rgb: np.ndarray, cam: CameraModel) -> np.ndarray:
    map_x, map_y = _remap_tables(cam)
    return cv2.remap(
        rgb, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
