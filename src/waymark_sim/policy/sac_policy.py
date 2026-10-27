"""Load a trained SAC waypoint policy through the simulator Policy interface."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from waymark_sim.env import WaymarkEnv
from waymark_sim.oracle.base import BasePolicy
from waymark_sim.rl.base_policy import make_base_policy, predict_base_waypoints
from waymark_sim.rl.observations import (
    ACTION_SIZE,
    SACConfig,
    encode_observation,
    measured_velocity,
    waypoint_action,
)
from waymark_sim.rl.recovery import ContactRecovery


def load_config(checkpoint: str | Path) -> SACConfig:
    metadata_path = Path(checkpoint).with_suffix(".json")
    metadata = json.loads(metadata_path.read_text())
    return SACConfig(**metadata["env"])


def select_control_mode(
    config: SACConfig,
    mode: str = "auto",
    rear_checkpoint: str | Path | None = None,
    *,
    training: bool = False,
) -> SACConfig:
    """Resolve an explicit comparison mode without mutating saved configuration."""
    if mode not in {"auto", "residual", "hybrid"}:
        raise ValueError(f"unknown control mode: {mode}")
    if mode != "auto" and config.action_mode != "residual":
        raise ValueError("residual/hybrid control modes require a residual SAC model")
    if mode == "residual":
        return replace(config, rear_checkpoint=None, front_start=False)
    rear_path = str(Path(rear_checkpoint).resolve()) if rear_checkpoint else config.rear_checkpoint
    if mode == "hybrid" and not rear_path:
        raise ValueError("hybrid mode requires --rear-checkpoint or a saved rear checkpoint")
    if rear_path and not Path(rear_path).is_file():
        raise FileNotFoundError(rear_path)
    return replace(config, rear_checkpoint=rear_path, front_start=training and bool(rear_path))


def latest_checkpoint(root: Path = Path("out/sac")) -> Path:
    """Find the latest dated run with a saved final model and metadata."""
    for directory in sorted(root.glob("20??-??-??_??-??-??*"), reverse=True):
        checkpoint = directory / "model.zip"
        if checkpoint.is_file() and checkpoint.with_suffix(".json").is_file():
            return checkpoint
    legacy = root / "model.zip"
    if legacy.is_file() and legacy.with_suffix(".json").is_file():
        return legacy
    raise FileNotFoundError(f"No completed SAC model found under {root}; specify --checkpoint")


class SACWaypointPolicy(BasePolicy):
    def __init__(
        self,
        env: WaymarkEnv,
        checkpoint: str | Path,
        device: str = "auto",
        rear_checkpoint: str | Path | None = None,
        control_mode: str = "auto",
        contact_recovery_steps: int | None = None,
    ):
        from stable_baselines3 import SAC

        self.env = env
        self.config = select_control_mode(load_config(checkpoint), control_mode, rear_checkpoint)
        self.contact_recovery = ContactRecovery(
            self.config.contact_recovery_steps
            if contact_recovery_steps is None
            else contact_recovery_steps
        )
        self.rear_policy = None
        rear_path = self.config.rear_checkpoint
        if rear_path is not None:
            from waymark_sim.rl.rear_policy import RearPolicy

            self.rear_policy = RearPolicy(rear_path)
        if (
            self.config.use_image or self.config.action_mode == "residual"
        ) and not env.obs_config.front_rgb:
            raise ValueError("this SAC checkpoint needs front_rgb; enable camera observations")
        self.base_policy = make_base_policy(self.config)
        self.model = SAC.load(checkpoint, device=device)
        self.previous_action = np.zeros(ACTION_SIZE, dtype=np.float32)
        self.previous_pose = env.true_pose
        self.calls = 0
        self.last_goal = tuple(env.goal.pose)

    def reset(self, obs: dict, info: dict) -> None:
        self.contact_recovery.remaining = 0
        if self.rear_policy is not None:
            self.rear_policy.reset()
        self.previous_action.fill(0.0)
        self.previous_pose = self.env.true_pose
        self.calls = 0
        self.last_goal = tuple(self.env.goal.pose)

    def __call__(self, obs: dict, info: dict):
        if tuple(self.env.goal.pose) != self.last_goal:
            self.reset(obs, info)
            # Interactive goal commands may precede the next env observation.
            from waymark_sim.core.frames import goal_in_robot_frame

            obs = dict(obs, goal_local=goal_in_robot_frame(self.env.true_pose, self.env.goal.pose))
        recovery = self.contact_recovery.command(bool(info.get("collision", False)))
        if recovery is not None:
            self.previous_action.fill(0)
            self.previous_pose = self.env.true_pose
            self.calls = 0
            return recovery
        if self.rear_policy is not None and self.rear_policy.select(self.env):
            self.previous_action.fill(0)
            self.previous_pose = self.env.true_pose
            self.calls = 0
            return self.rear_policy.command(self.env)
        if self.calls and self.calls % self.config.action_repeat:
            self.calls += 1
            return {"mode": "waypoints"}
        velocity = (
            (0.0, 0.0)
            if self.calls == 0
            else measured_velocity(
                self.previous_pose,
                self.env.true_pose,
                self.config.action_repeat * self.env.sim_config.control_dt,
            )
        )
        if self.base_policy is not None and "goal_rgb" not in obs:
            obs = dict(obs, goal_rgb=self.env.camera_frame("goal_rgb"))
        base = predict_base_waypoints(self.base_policy, obs, info)
        encoded = encode_observation(
            obs, info, self.config, self.previous_action, velocity, base_waypoints=base
        )
        action, _ = self.model.predict(encoded, deterministic=True)
        self.previous_action = np.asarray(action, dtype=np.float32)
        self.previous_pose = self.env.true_pose
        self.calls += 1
        return waypoint_action(self.previous_action, self.config, base)
