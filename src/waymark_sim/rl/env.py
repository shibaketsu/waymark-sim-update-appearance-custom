"""Gymnasium adapter for image/pose-conditioned SAC waypoint training."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from waymark_sim.config import ObsConfig, SimConfig
from waymark_sim.core.frames import body_to_world
from waymark_sim.core.world_index import WorldGeometryIndex
from waymark_sim.env import WaymarkEnv
from waymark_sim.env.random_goals import RandomGoalSampler
from waymark_sim.rl.base_policy import WaypointPredictor, predict_base_waypoints
from waymark_sim.rl.observations import (
    ACTION_SIZE,
    SACConfig,
    encode_observation,
    measured_velocity,
    observation_space,
    waypoint_action,
)
from waymark_sim.rl.recovery import ContactRecovery, recover_from_timeout
from waymark_sim.rl.rewards import (
    RewardWeights,
    RouteReference,
    path_bending_cost,
    path_change_cost,
    reward_terms,
)


def make_training_sim(recipe: str, config: SACConfig) -> WaymarkEnv:
    render_config = None
    needs_camera = config.use_image or config.action_mode == "residual"
    if needs_camera:
        from waymark_sim.render.config import RenderConfig

        width = 320 if config.action_mode == "residual" else config.image_size
        render_config = RenderConfig(
            quality=config.render_quality, width=width, height=width * 3 // 4
        )
    return WaymarkEnv(
        recipe=recipe,
        obs_config=ObsConfig(
            lidar=False,
            pose=False,
            front_rgb=needs_camera,
            goal_rgb=config.action_mode == "residual",
        ),
        sim_config=SimConfig(
            max_lin_vel=0.5,
            max_episode_steps=config.max_episode_steps * config.action_repeat,
        ),
        render_config=render_config,
        world_cache_size=config.world_count,
    )


class SACNavigationEnv(gym.Env):
    def __init__(
        self,
        sim: WaymarkEnv,
        config: SACConfig | None = None,
        weights: RewardWeights | None = None,
        step_observer: Callable[[dict, dict], None] | None = None,
        base_policy: WaypointPredictor | None = None,
        enable_rear: bool = False,
    ):
        self.sim = sim
        self.config = config or SACConfig()
        self.weights = weights or RewardWeights()
        self.step_observer = step_observer
        self.base_policy = base_policy
        self.base_waypoints: np.ndarray | None = None
        self.rear_policy = None
        if (enable_rear or self.config.continuous_hybrid) and self.config.rear_checkpoint:
            from waymark_sim.rl.rear_policy import RearPolicy

            self.rear_policy = RearPolicy(self.config.rear_checkpoint)
        if self.config.action_mode == "residual" and base_policy is None:
            raise ValueError("residual SAC requires a frozen OmniVLA base policy")
        self.observation_space = observation_space(self.config)
        self.action_space = spaces.Box(-1.0, 1.0, (ACTION_SIZE,), np.float32)
        self._samplers: dict[str, RandomGoalSampler] = {}
        self.previous_action = np.zeros(ACTION_SIZE, dtype=np.float32)
        self.decisions = 0
        self.travelled = 0.0
        self.reference: RouteReference | None = None
        self.remaining = 0.0
        self._timeout_pending = False
        self._contact_recovery = ContactRecovery(self.config.contact_recovery_steps)
        self._last_collision = False
        self.previous_path: np.ndarray | None = None
        self.last_controller: str | None = None
        self.switches = 0
        self.rear_decisions = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        if self.rear_policy is not None:
            self.rear_policy.reset()
        # Explicit seeded resets are independent, reproducible evaluation episodes.
        recovery = None
        continuing = (
            self.config.continuous_goals
            and self.reference is not None
            and seed is None
            and not options
        )
        if self._timeout_pending and seed is None and not options:
            recovery = recover_from_timeout(self.sim, self.step_observer)
        elif not continuing:
            world_seed = int(
                self.np_random.integers(
                    self.config.world_seed_offset,
                    self.config.world_seed_offset + self.config.world_count,
                )
            )
            if self.config.continuous_goals:
                world_seed = self.config.world_seed_offset
            self.sim.reset(seed=world_seed)
        self._timeout_pending = False
        self._contact_recovery = ContactRecovery(self.config.contact_recovery_steps)
        self._last_collision = False
        world_id = self.sim.get_world().world_id
        if world_id not in self._samplers:
            self._samplers[world_id] = RandomGoalSampler(
                self.sim.get_occupancy_grid(),
                self.sim.robot_radius + (0.0 if self.config.continuous_goals else 0.05),
                geometry=WorldGeometryIndex(self.sim.get_world()),
            )
        sampler = self._samplers[world_id]
        if (
            recovery is None
            and not continuing
            and (not self.config.continuous_goals or "start_pose" in options)
        ):
            if "start_pose" in options:
                start_pose = options["start_pose"]
            else:
                start_pose = sampler.sample(self.sim.true_pose, self.np_random, 0.51)
                start_pose = (*start_pose[:2], float(self.np_random.uniform(-np.pi, np.pi)))
            self.sim.apply_command({"type": "teleport", "pose": start_pose})
        if self.config.continuous_goals and recovery is not None:
            recovery["blocked"] = bool(recovery["collisions"] or recovery["distance"] < 0.05)
            if recovery["blocked"]:
                print(
                    "Timeout recovery was limited; continuing from the current valid pose "
                    f"without teleporting: {recovery}",
                    flush=True,
                )
        reference_start = sampler.planning_pose(self.sim.true_pose)
        if "goal_pose" in options:
            goal_pose = options["goal_pose"]
        else:
            goal_pose = sampler.sample(
                self.sim.true_pose,
                self.np_random,
                self.config.min_goal_distance,
                np.inf if self.config.continuous_goals else self.config.max_goal_distance,
            )
        if self.config.front_start and recovery is None and "start_pose" not in options:
            pose = self.sim.true_pose
            yaw = np.arctan2(goal_pose[1] - pose[1], goal_pose[0] - pose[0])
            self.sim.apply_command(
                {
                    "type": "teleport",
                    "pose": (pose[0], pose[1], yaw + self.np_random.uniform(-np.pi / 3, np.pi / 3)),
                }
            )
        obs, info = self.sim.begin_goal_episode(goal_pose)
        path = sampler.grid.astar(reference_start[:2], goal_pose[:2])
        if path is None:
            raise ValueError("episode start and goal must be connected in robot-clear space")
        path = np.vstack([self.sim.true_pose[:2], path, goal_pose[:2]])
        self.reference = RouteReference(path)
        self.remaining, _ = self.reference.distances(self.sim.true_pose[:2])
        self.initial_length = self.remaining
        self.previous_action = np.zeros(ACTION_SIZE, dtype=np.float32)
        self.decisions = 0
        self.travelled = 0.0
        self.last_controller = None
        self.switches = 0
        self.rear_decisions = 0
        info["reference_path_length"] = self.initial_length
        self.previous_path = None
        if recovery is not None:
            info["timeout_recovery"] = recovery
        self.episode_id = info["episode_id"] if seed is None else f"{world_id}-sac-{seed}"
        info["episode_id"] = self.episode_id
        self.base_waypoints = self._predict_base(obs, info)
        return encode_observation(
            obs,
            info,
            self.config,
            self.previous_action,
            base_waypoints=self.base_waypoints,
            rear_active=bool(self.rear_policy and self.rear_policy.active),
        ), info

    def _predict_base(self, obs: dict, info: dict):
        if self.rear_policy is not None and self.rear_policy.select(self.sim):
            return np.zeros((8, 2), dtype=np.float32)
        return predict_base_waypoints(self.base_policy, obs, info)

    def step(self, action: np.ndarray):
        if self.reference is None:
            raise RuntimeError("reset must be called before step")
        rear_step = self.rear_policy is not None and self.rear_policy.select(self.sim)
        if rear_step:
            action = np.zeros(ACTION_SIZE, dtype=np.float32)
            self.previous_path = None
        command = waypoint_action(action, self.config, self.base_waypoints)
        normalized = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        start_pose = self.sim.true_pose
        previous_travelled = self.travelled
        path = np.vstack([start_pose[:2], body_to_world(start_pose, command["waypoints"][:, :2])])
        path_change = path_change_cost(self.previous_path, path, self.config.waypoint_scale)
        collisions = 0
        substeps = 0
        for index in range(self.config.action_repeat):
            before_pose = self.sim.true_pose
            control: Any = command if index == 0 else {"mode": "waypoints"}
            if rear_step and self.rear_policy is not None:
                control = (
                    self.rear_policy.command(self.sim)
                    if self.rear_policy.select(self.sim)
                    else np.zeros(2, dtype=np.float32)
                )
            recovery_command = self._contact_recovery.command(self._last_collision)
            if recovery_command is not None:
                control = recovery_command
            obs, _, terminated, truncated, info = self.sim.step(control)
            self._last_collision = bool(info["collision"])
            info["contact_recovery"] = recovery_command is not None
            info["controller"] = "rear_bc" if rear_step else "sac"
            self.travelled += float(np.linalg.norm(self.sim.true_pose[:2] - before_pose[:2]))
            collisions += int(info["collision"])
            substeps += 1
            if self.step_observer is not None:
                self.step_observer(obs, info)
            if terminated or truncated:
                break
        self.decisions += 1
        truncated = truncated or self.decisions >= self.config.max_episode_steps
        success = bool(info["success"])
        front_exit = bool(self.config.front_start and obs["goal_local"][0] < 0 and not success)
        if front_exit and not self.config.continuous_hybrid:
            terminated, truncated = True, False
        if truncated and not terminated:
            self._timeout_pending = True
        remaining, deviation = self.reference.distances(self.sim.true_pose[:2])
        terms = reward_terms(
            self.remaining,
            remaining,
            deviation,
            collisions,
            float(np.mean((normalized - self.previous_action) ** 2)),
            success,
            truncated,
            self.config.gamma,
            self.weights,
            path_change=path_change,
            path_bending=path_bending_cost(path) if self.config.action_mode == "residual" else 0.0,
            residual_effort=float(np.mean(normalized**2))
            if self.config.action_mode == "residual"
            else 0.0,
            travel=self.travelled - previous_travelled
            if self.config.action_mode == "residual"
            else 0.0,
        )
        terms["front_exit"] = -2.0 if front_exit else 0.0
        if self.config.continuous_hybrid:
            # Charge time spent in recovery, including its consequences in SAC transitions.
            terms["rear_recovery"] = -0.05 if rear_step else 0.0
        controller = info["controller"]
        self.switches += int(
            self.last_controller is not None and controller != self.last_controller
        )
        self.last_controller = controller
        self.rear_decisions += int(rear_step)
        self.remaining = remaining
        self.previous_action = normalized.copy()
        self.previous_path = None if rear_step else path
        velocity = measured_velocity(
            start_pose, self.sim.true_pose, self.sim.sim_config.control_dt * substeps
        )
        info.update(
            {
                "reward_terms": terms,
                "route_deviation": deviation,
                "is_success": success,
                "timeout": bool(truncated and not success),
                "front_exit": front_exit,
                "spl": float(success)
                * self.initial_length
                / max(self.initial_length, self.travelled, 1e-6),
                "travelled": self.travelled,
                "controller_switches": self.switches,
                "rear_decisions": self.rear_decisions,
            }
        )
        info["episode_id"] = self.episode_id
        self.base_waypoints = self._predict_base(obs, info)
        encoded = encode_observation(
            obs,
            info,
            self.config,
            self.previous_action,
            velocity,
            base_waypoints=self.base_waypoints,
            rear_active=bool(self.rear_policy and self.rear_policy.active),
        )
        return encoded, float(sum(terms.values())), terminated, truncated, info

    def close(self):
        self.sim.close()
