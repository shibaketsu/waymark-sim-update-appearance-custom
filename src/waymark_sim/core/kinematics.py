"""Unicycle kinematics with exact arc integration."""

from __future__ import annotations

import numpy as np

_OMEGA_EPS = 1e-9


def wrap_angle(theta: float) -> float:
    """Wrap to (-pi, pi]."""
    wrapped = float(np.arctan2(np.sin(theta), np.cos(theta)))
    return np.pi if wrapped == -np.pi else wrapped


def unicycle_step(pose: np.ndarray, v: float, omega: float, dt: float) -> np.ndarray:
    """Integrate (v, omega) over dt from pose (x, y, yaw). Exact for constant inputs."""
    x, y, theta = float(pose[0]), float(pose[1]), float(pose[2])
    if abs(omega) < _OMEGA_EPS:
        return np.array(
            [x + v * dt * np.cos(theta), y + v * dt * np.sin(theta), theta],
            dtype=np.float64,
        )
    radius = v / omega
    theta2 = theta + omega * dt
    x2 = x + radius * (np.sin(theta2) - np.sin(theta))
    y2 = y - radius * (np.cos(theta2) - np.cos(theta))
    return np.array([x2, y2, wrap_angle(theta2)], dtype=np.float64)
