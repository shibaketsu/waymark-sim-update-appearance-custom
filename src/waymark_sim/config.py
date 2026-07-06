"""Simulator configuration dataclasses."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SimConfig:
    dt: float = 0.05  # physics substep [s]
    frame_skip: int = 4  # control period = dt * frame_skip = 0.2 s
    robot_radius: float | None = None  # None -> World.robot_radius
    max_lin_vel: float = 1.0  # [m/s], action clamp
    max_ang_vel: float = 2.0  # [rad/s], action clamp
    max_episode_steps: int = 1000

    @property
    def control_dt(self) -> float:
        return self.dt * self.frame_skip


@dataclass(frozen=True)
class ObsConfig:
    """Which keys appear in the observation dict. Key names and formats are
    fixed by the schema; this only selects the subset. Camera keys require a
    renderer (render_config is not None)."""

    lidar: bool = True
    pose: bool = True
    goal_local: bool = True
    front_rgb: bool = False
    goal_rgb: bool = False
    third_rgb: bool = False
    topdown_rgb: bool = False
    floor_map_rgb: bool = False
    floor_map_semantic: bool = False
    instruction: bool = False
    collision: bool = False

    CAMERA_KEYS = ("front_rgb", "goal_rgb", "third_rgb", "topdown_rgb")

    def camera_keys_enabled(self) -> list[str]:
        return [k for k in self.CAMERA_KEYS if getattr(self, k)]


@dataclass(frozen=True)
class LidarConfig:
    """Beam angles are angle_min + i * angle_increment for i in [0, num_beams).

    angle_max is the angle of the LAST beam (ROS LaserScan convention), so
    angle_increment == (angle_max - angle_min) / (num_beams - 1).
    angle_max=None means a full 360-degree sweep: the last beam stops one
    increment short of angle_min + 2*pi so beams never overlap.
    """

    num_beams: int = 360
    angle_min: float = -np.pi
    angle_max: float | None = None
    range_min: float = 0.05
    range_max: float = 12.0
    frame_id: str = "laser"

    def __post_init__(self):
        if self.angle_max is None:
            full = self.angle_min + 2.0 * np.pi * (self.num_beams - 1) / self.num_beams
            object.__setattr__(self, "angle_max", full)

    @property
    def angle_increment(self) -> float:
        return (self.angle_max - self.angle_min) / (self.num_beams - 1)

    def angles(self) -> np.ndarray:
        return self.angle_min + np.arange(self.num_beams) * self.angle_increment

    def to_laserscan_meta(self) -> dict:
        return {
            "angle_min": float(self.angle_min),
            "angle_max": float(self.angle_max),
            "angle_increment": float(self.angle_increment),
            "range_min": float(self.range_min),
            "range_max": float(self.range_max),
            "frame_id": self.frame_id,
        }
