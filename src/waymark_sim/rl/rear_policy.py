"""A*-imitated rear waypoint skill with a hysteretic turn-in-place controller."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from waymark_sim.core.frames import goal_in_robot_frame
from waymark_sim.env import WaymarkEnv

REAR_SCALE = 1.6
FEATURE_SIZE = 40


def rear_features(sim: WaymarkEnv) -> np.ndarray:
    goal = goal_in_robot_frame(sim.true_pose, sim.goal.pose)
    bearing = np.arctan2(goal[1], goal[0])
    # Conservative angular bins preserve obstacles rather than averaging them away.
    scan = sim.lidar_scan()
    lidar = np.array([np.min(part) for part in np.array_split(scan, 36)])
    return np.r_[
        np.clip(goal[:2] / 10.0, -1, 1),
        np.cos(bearing),
        np.sin(bearing),
        np.clip(lidar / sim.lidar_config.range_max, 0, 1),
    ].astype(np.float32)


def rear_network() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(FEATURE_SIZE, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, 16),
        nn.Tanh(),
    )


class RearPolicy:
    def __init__(self, checkpoint: str | Path):
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if data.get("format") != "astar-rear-bc-v1":
            raise ValueError("expected an astar-rear-bc-v1 checkpoint")
        self.model = rear_network()
        self.model.load_state_dict(data["state_dict"])
        self.model.eval()
        self.active = False
        self.direction = 0.0

    def reset(self) -> None:
        self.active = False
        self.direction = 0.0

    def select(self, sim: WaymarkEnv) -> bool:
        goal = goal_in_robot_frame(sim.true_pose, sim.goal.pose)
        bearing = float(np.arctan2(goal[1], goal[0]))
        if self.active and abs(bearing) <= np.pi / 3:
            self.reset()
        elif not self.active and abs(bearing) > np.pi / 2:
            with torch.no_grad():
                path = self.model(torch.from_numpy(rear_features(sim))).numpy().reshape(8, 2)
            lateral = float(np.mean(path[:3, 1]))
            # A nearly symmetric prediction gives no reliable turn side.
            self.direction = float(np.sign(lateral if abs(lateral) > 0.03 else bearing))
            self.active = True
            sim.clear_path()
        return self.active

    def command(self, sim: WaymarkEnv) -> np.ndarray:
        # A circular robot can rotate in place; normal simulator collision checks apply.
        return np.array(
            [0.0, self.direction * min(1.5, sim.sim_config.max_ang_vel)], dtype=np.float32
        )
