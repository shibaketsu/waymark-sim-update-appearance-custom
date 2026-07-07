"""Pure-Python oracle: A* on the inflated GT occupancy grid + pure pursuit.

Privileged policy (reads env.true_pose / env.goal / env.get_occupancy_grid()),
used as the dependency-free performance upper bound and for data collection.
Replans when the goal changes or when no progress is made for a while.
"""

from __future__ import annotations

import numpy as np

from waymark_sim.env.actions import PurePursuit
from waymark_sim.env.waymark_env import WaymarkEnv
from waymark_sim.maps.occupancy import OccupancyGrid
from waymark_sim.oracle.base import BasePolicy

STUCK_WINDOW = 25  # control steps
STUCK_DISPLACEMENT = 0.05  # meters


def shortcut_path(grid: OccupancyGrid, path: np.ndarray) -> np.ndarray:
    """Greedy line-of-sight shortcutting on the (inflated) grid."""
    if path is None or len(path) < 3:
        return path
    free = grid.free_mask()

    def line_free(a, b) -> bool:
        n = max(2, int(np.linalg.norm(b - a) / (grid.resolution * 0.5)) + 1)
        cells = grid.world_to_grid(np.linspace(a, b, n))
        iy, ix = cells[:, 0], cells[:, 1]
        if not ((iy >= 0) & (iy < grid.height) & (ix >= 0) & (ix < grid.width)).all():
            return False
        return bool(free[iy, ix].all())

    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not line_free(path[i], path[j]):
            j -= 1
        out.append(path[j])
        i = j
    return np.asarray(out)


class AStarOracle(BasePolicy):
    def __init__(
        self,
        env: WaymarkEnv,
        margin: float = 0.15,
        lookahead: float = 0.5,
        v_max: float | None = None,
        recovery_steps: int = 5,
    ):
        self.env = env
        self.margin = margin
        self.recovery_steps = recovery_steps
        v_max = v_max if v_max is not None else env.sim_config.max_lin_vel * 0.8
        self.pursuit = PurePursuit(
            lookahead=lookahead, v_max=v_max, w_max=env.sim_config.max_ang_vel
        )
        self._grid: OccupancyGrid | None = None
        self._goal_xy: tuple[float, float] | None = None
        self._history: list[np.ndarray] = []
        self._recovery = 0

    # -- Policy interface -----------------------------------------------------------

    def reset(self, obs: dict, info: dict) -> None:
        self._grid = self.env.get_occupancy_grid().inflated(self.env.robot_radius + self.margin)
        self._history = []
        self._recovery = 0
        self._replan()

    def __call__(self, obs: dict, info: dict) -> np.ndarray:
        pose = self.env.true_pose

        if self._recovery > 0:
            # Back away from whatever we hit, then replan from the new pose.
            self._recovery -= 1
            if self._recovery == 0:
                self._replan()
            return np.array([-0.3, 0.0], dtype=np.float32)

        if info.get("collision"):
            self._history = []
            self._recovery = self.recovery_steps
            return np.array([-0.3, 0.0], dtype=np.float32)

        goal_xy = tuple(self.env.goal.pose[:2])
        if goal_xy != self._goal_xy:
            self._replan()

        self._history.append(pose[:2].copy())
        if len(self._history) > STUCK_WINDOW:
            self._history.pop(0)
            moved = float(np.linalg.norm(self._history[-1] - self._history[0]))
            if moved < STUCK_DISPLACEMENT:
                self._history = []
                self._recovery = self.recovery_steps
                return np.array([-0.3, 0.0], dtype=np.float32)

        v, w = self.pursuit.command(pose)
        return np.array([v, w], dtype=np.float32)

    @property
    def planned_path(self) -> np.ndarray | None:
        return self.pursuit.path

    # -- internals ----------------------------------------------------------------------

    def _replan(self) -> None:
        pose = self.env.true_pose
        goal_xy = np.asarray(self.env.goal.pose[:2], dtype=np.float64)
        self._goal_xy = tuple(goal_xy)
        path = self._grid.astar(pose[:2], goal_xy)
        if path is None:
            # Goal cell may be inside the inflation ring (goals sit close to
            # their landmark): plan to the nearest free cell toward the robot.
            path = self._grid.astar(pose[:2], self._nudge_free(goal_xy, pose[:2]))
        if path is None:
            self.pursuit.path = None
            return
        path = shortcut_path(self._grid, path)
        # Always end exactly at the goal point.
        path = np.vstack([path, goal_xy])
        self.pursuit.set_path(path)

    def _nudge_free(self, goal_xy: np.ndarray, from_xy: np.ndarray) -> np.ndarray:
        direction = from_xy - goal_xy
        norm = np.linalg.norm(direction)
        direction = direction / norm if norm > 1e-9 else np.array([1.0, 0.0])
        for step in np.arange(0.1, 1.5, 0.1):
            candidate = goal_xy + direction * step
            if self._grid.is_free_world(candidate):
                return candidate
        return goal_xy
