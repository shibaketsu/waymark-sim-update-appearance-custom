"""Shared training/inference encoding and OmniVLA-compatible waypoint output."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from gymnasium import spaces
from PIL import Image

from waymark_sim.core.kinematics import wrap_angle
from waymark_sim.policy.omnivla_adapters import waypoints_action

WAYPOINT_COUNT = 8
ACTION_SIZE = WAYPOINT_COUNT * 2
STATE_SIZE = 10 + ACTION_SIZE


@dataclass(frozen=True)
class SACConfig:
    use_image: bool = True
    image_size: int = 64
    render_quality: str = "fast"
    continuous_goals: bool = False
    contact_recovery_steps: int = 0
    waypoint_scale: float = 0.8
    action_repeat: int = 2
    gamma: float = 0.99
    max_episode_steps: int = 500
    min_goal_distance: float = 2.0
    max_goal_distance: float = 6.0
    world_seed_offset: int = 0
    world_count: int = 16
    action_mode: str = "direct"
    residual_scale: float = 0.8
    residual_max_ratio: float | None = None
    omnivla_checkpoint: str | None = None
    rear_checkpoint: str | None = None
    front_start: bool = False
    continuous_hybrid: bool = False

    def __post_init__(self) -> None:
        if self.contact_recovery_steps < 0:
            raise ValueError("contact_recovery_steps must be nonnegative")
        if self.render_quality not in ("fast", "high"):
            raise ValueError("render_quality must be fast or high")
        if self.action_mode not in ("direct", "residual"):
            raise ValueError("action_mode must be direct or residual")
        if not np.isfinite(self.residual_scale) or self.residual_scale <= 0:
            raise ValueError("residual_scale must be finite and positive")
        if self.residual_max_ratio is not None and (
            not np.isfinite(self.residual_max_ratio) or not 0 <= self.residual_max_ratio < 1
        ):
            raise ValueError("residual_max_ratio must be finite and in [0, 1)")
        if self.image_size < 36 or self.action_repeat < 1 or self.max_episode_steps < 1:
            raise ValueError("image size must be >=36; repeat and episode steps must be positive")
        if self.world_count < 1 or self.world_seed_offset < 0:
            raise ValueError("world count must be positive and seed offset nonnegative")
        if (
            not 0 < self.gamma < 1
            or not np.isfinite(self.waypoint_scale)
            or self.waypoint_scale <= 0
        ):
            raise ValueError("gamma must be in (0,1) and waypoint scale positive and finite")
        if not 0.5 < self.min_goal_distance <= self.max_goal_distance < np.inf:
            raise ValueError("goal distances must be finite and 0.5 < min <= max")


def observation_space(config: SACConfig) -> spaces.Dict:
    entries = {"state": spaces.Box(-1.0, 1.0, (STATE_SIZE,), np.float32)}
    if config.action_mode == "residual":
        entries["base_waypoints"] = spaces.Box(-np.inf, np.inf, (ACTION_SIZE,), np.float32)
    if config.continuous_hybrid:
        entries["rear_active"] = spaces.Box(0.0, 1.0, (1,), np.float32)
    if config.use_image:
        entries["front_rgb"] = spaces.Box(
            0, 255, (3, config.image_size, config.image_size), np.uint8
        )
    return spaces.Dict(entries)


def encode_observation(
    obs: dict,
    info: dict,
    config: SACConfig,
    previous_action: np.ndarray,
    velocity: tuple[float, float] = (0.0, 0.0),
    base_waypoints: np.ndarray | None = None,
    rear_active: bool = False,
) -> dict[str, np.ndarray]:
    """No global pose, map, A* trajectory or LiDAR enters the actor observation."""
    forward, left, delta_yaw = np.asarray(obs["goal_local"], dtype=np.float64)
    distance = np.hypot(forward, left)
    bearing = np.arctan2(left, forward)
    state = np.concatenate(
        [
            [
                forward / 30.0,
                left / 30.0,
                np.cos(delta_yaw),
                np.sin(delta_yaw),
                distance / 30.0,
                np.cos(bearing),
                np.sin(bearing),
                velocity[0] / 0.5,
                velocity[1] / 2.0,
                float(info.get("collision", False)),
            ],
            previous_action,
        ]
    )
    result = {"state": np.clip(state, -1.0, 1.0).astype(np.float32)}
    if config.action_mode == "residual":
        result["base_waypoints"] = (
            validate_base_waypoints(base_waypoints).ravel() / config.waypoint_scale
        ).astype(np.float32)
    if config.continuous_hybrid:
        result["rear_active"] = np.array([float(rear_active)], dtype=np.float32)
    if config.use_image:
        frame = Image.fromarray(np.asarray(obs["front_rgb"], dtype=np.uint8))
        frame = frame.resize((config.image_size, config.image_size), Image.Resampling.BILINEAR)
        result["front_rgb"] = np.asarray(frame).transpose(2, 0, 1).copy()
    return result


def measured_velocity(previous_pose, pose, elapsed: float) -> tuple[float, float]:
    displacement = np.asarray(pose[:2]) - np.asarray(previous_pose[:2])
    heading = np.array([np.cos(previous_pose[2]), np.sin(previous_pose[2])])
    linear = float(np.dot(displacement, heading) / elapsed)
    angular = wrap_angle(float(pose[2] - previous_pose[2])) / elapsed
    return linear, angular


def validate_base_waypoints(base_waypoints: np.ndarray | None) -> np.ndarray:
    if base_waypoints is None:
        raise ValueError("residual SAC requires OmniVLA base waypoints")
    points = np.asarray(base_waypoints, dtype=np.float32)
    if points.shape != (WAYPOINT_COUNT, 2) or not np.isfinite(points).all():
        raise ValueError("OmniVLA base waypoints must be finite with shape (8, 2)")
    return points


def waypoint_action(
    action: np.ndarray, config: SACConfig, base_waypoints: np.ndarray | None = None
) -> dict:
    """Learn 16 bounded XY values; derive yaw since pursuit only consumes XY."""
    action = np.asarray(action, dtype=np.float32)
    if action.shape != (ACTION_SIZE,) or not np.isfinite(action).all():
        raise ValueError(f"action must contain {ACTION_SIZE} finite values")
    xy = np.clip(action, -1.0, 1.0).reshape(WAYPOINT_COUNT, 2) * config.waypoint_scale
    if config.action_mode == "residual":
        base = validate_base_waypoints(base_waypoints)
        correction = np.clip(action, -1.0, 1.0).reshape(WAYPOINT_COUNT, 2) * config.residual_scale
        if config.residual_max_ratio is not None:
            # Bound correction relative to each original vector. A ratio < 1
            # cannot reverse it; ratio 0.5 limits angular changes to 30 degrees.
            limit = config.residual_max_ratio * np.linalg.norm(base, axis=1, keepdims=True)
            norm = np.linalg.norm(correction, axis=1, keepdims=True)
            correction *= np.minimum(1.0, limit / np.maximum(norm, 1e-8))
        xy = base + correction
    segments = np.diff(np.vstack([np.zeros((1, 2)), xy]), axis=0)
    yaw = np.arctan2(segments[:, 1], segments[:, 0])
    chunk = np.column_stack([xy / 0.1, np.cos(yaw), np.sin(yaw)])
    return waypoints_action(chunk)
