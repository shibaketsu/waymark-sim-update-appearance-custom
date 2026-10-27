"""LiDAR-guided timeout recovery shared by training and random-goal runs."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from waymark_sim.core.kinematics import wrap_angle
from waymark_sim.env import WaymarkEnv


def corridor_clearance(
    ranges: np.ndarray, angles: np.ndarray, radius: float, directions: np.ndarray
) -> np.ndarray:
    """Available forward travel for a disk, using all LiDAR hit points."""
    if not np.all(np.isfinite(ranges)) or np.any(ranges <= 0):
        return np.zeros(len(directions))
    relative = angles[None, :] - directions[:, None]
    forward = ranges[None, :] * np.cos(relative)
    lateral = ranges[None, :] * np.sin(relative)
    blocking = (forward > 0) & (np.abs(lateral) < radius)
    contact = forward - np.sqrt(np.maximum(radius**2 - lateral**2, 0))
    distances = np.min(np.where(blocking, contact, np.inf), axis=1)
    return np.clip(distances, 0.0, max(float(np.max(ranges)) - radius, 0.0))


def recover_from_timeout(
    sim: WaymarkEnv,
    step_observer: Callable[[dict, dict], None] | None = None,
    distance: float = 1.0,
    stepper: Callable | None = None,
    step_limit: int | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> dict:
    """Turn toward an open corridor and physically drive up to one metre.

    Recheck clearance at every step, stopping on collision or blocked space.
    The collision checker remains active; no teleport or map-based steering.
    """
    start_pose = sim.true_pose.copy()
    angles = sim.lidar_config.angles()
    # Allow for the gap between adjacent sampled rays as well as body width.
    radius = sim.robot_radius + 0.05 + distance * abs(np.sin(sim.lidar_config.angle_increment))
    clearance = corridor_clearance(sim.lidar_scan(), angles, radius, angles)
    if float(np.max(clearance)) < 0.05:
        # Close to a wall, the conservative margin can enclose existing returns
        # in every direction even though backing away is physically feasible.
        # Keep the actual body radius; collision-checked steps remain mandatory.
        radius = sim.robot_radius + 0.005
        clearance = corridor_clearance(sim.lidar_scan(), angles, radius, angles)
    best = np.flatnonzero(np.isclose(clearance, np.max(clearance)))
    direction = float(angles[best[np.argmin(np.abs(angles[best]))]])
    heading = float(start_pose[2] + direction)
    target_distance = min(distance, float(np.max(clearance)))
    travelled = 0.0
    steps = 0
    collisions = 0
    dt = sim.sim_config.control_dt
    speed = min(0.25, sim.sim_config.max_lin_vel)
    angular_speed = sim.sim_config.max_ang_vel
    if speed <= 0 or angular_speed <= 0:
        return {"distance": 0.0, "steps": 0, "collisions": 0, "completed": False}
    max_steps = int(np.ceil((np.pi / angular_speed + distance / speed) / dt)) + 20
    if step_limit is not None:
        max_steps = min(max_steps, max(0, step_limit))
    step = stepper or sim.step
    sim.begin_goal_episode(sim.goal.pose)
    while travelled < target_distance - 1e-4 and steps < max_steps:
        if should_stop is not None and should_stop():
            break
        error = float(wrap_angle(heading - sim.true_pose[2]))
        if abs(error) > 0.03:
            command = [0.0, float(np.clip(2.5 * error, -angular_speed, angular_speed))]
        else:
            free_distance = float(
                corridor_clearance(sim.lidar_scan(), angles, radius, np.array([0.0]))[0]
            )
            remaining = min(target_distance - travelled, free_distance)
            if remaining <= 1e-4:
                break
            command = [min(speed, remaining / dt), 0.0]
        before = sim.true_pose.copy()
        obs, _, _, _, info = step(np.asarray(command, dtype=np.float32))
        travelled += float(np.linalg.norm(sim.true_pose[:2] - before[:2]))
        steps += 1
        collisions += int(info["collision"])
        if step_observer is not None:
            step_observer(obs, {**info, "timeout_recovery": True})
        if info["collision"]:
            break
    return {
        "distance": travelled,
        "steps": steps,
        "collisions": collisions,
        "completed": travelled >= distance - 1e-3,
    }


class ContactRecovery:
    """Scripted reverse matching standalone OmniVLA, counted in episode metrics."""

    def __init__(self, steps: int = 0):
        self.steps = steps
        self.remaining = 0

    def command(self, collided: bool) -> np.ndarray | None:
        if collided and self.remaining == 0:
            self.remaining = self.steps
        if self.remaining == 0:
            return None
        self.remaining -= 1
        return np.array([-0.3, 0.0], dtype=np.float32)
