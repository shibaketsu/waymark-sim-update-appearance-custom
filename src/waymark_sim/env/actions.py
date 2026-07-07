"""Action handling: cmd_vel passthrough and waypoint-following (pure pursuit).

Waypoints actions are relative to the robot frame at the moment the action is
received; they are converted to world coordinates once and then followed for
one control period per step until a new action replaces the path.
"""

from __future__ import annotations

import numpy as np

from waymark_sim.core.frames import body_to_world
from waymark_sim.core.kinematics import wrap_angle


class PurePursuit:
    def __init__(
        self,
        lookahead: float = 0.6,
        v_max: float = 0.8,
        w_max: float = 1.5,
        goal_tol: float = 0.15,
    ):
        self.lookahead = lookahead
        self.v_max = v_max
        self.w_max = w_max
        self.goal_tol = goal_tol
        self.path: np.ndarray | None = None  # (K, 2) world

    def set_path(self, path_world: np.ndarray) -> None:
        path = np.asarray(path_world, dtype=np.float64)
        self.path = path[:, :2] if path.ndim == 2 else path.reshape(-1, 2)

    def set_relative_waypoints(self, pose, waypoints: np.ndarray) -> None:
        """Waypoints (K, 3) in the robot frame [x_forward, y_left, yaw]."""
        wp = np.asarray(waypoints, dtype=np.float64).reshape(-1, 3)
        self.set_path(body_to_world(pose, wp[:, :2]))

    def done(self, pose) -> bool:
        if self.path is None or len(self.path) == 0:
            return True
        return float(np.linalg.norm(self.path[-1] - np.asarray(pose[:2]))) < self.goal_tol

    def _lookahead_point(self, xy: np.ndarray) -> np.ndarray:
        """Point one lookahead ahead of the robot's arc-length projection."""
        path = self.path
        if len(path) == 1:
            return path[0]
        a, b = path[:-1], path[1:]
        seg = b - a
        seg_len2 = (seg**2).sum(axis=1)
        t = np.clip(((xy - a) * seg).sum(axis=1) / np.maximum(seg_len2, 1e-12), 0.0, 1.0)
        proj = a + t[:, None] * seg
        i = int(np.argmin(np.linalg.norm(proj - xy, axis=1)))
        seg_len = np.sqrt(seg_len2)
        cum = np.concatenate([[0.0], np.cumsum(seg_len)])
        s_target = cum[i] + t[i] * seg_len[i] + self.lookahead
        if s_target >= cum[-1]:
            return path[-1]
        j = int(np.searchsorted(cum, s_target) - 1)
        frac = (s_target - cum[j]) / max(seg_len[j], 1e-12)
        return path[j] + frac * seg[j]

    def command(self, pose) -> tuple[float, float]:
        """(v, omega) toward the lookahead point on the current path."""
        if self.path is None or len(self.path) == 0 or self.done(pose):
            return 0.0, 0.0
        xy = np.asarray(pose[:2], dtype=np.float64)
        yaw = float(pose[2])
        target = self._lookahead_point(xy)

        dx, dy = target - xy
        heading = np.arctan2(dy, dx)
        err = wrap_angle(heading - yaw)
        if abs(err) > np.pi / 3:
            # Target far off-axis: rotate in place first.
            return 0.0, float(np.clip(2.5 * err, -self.w_max, self.w_max))
        dist_goal = float(np.linalg.norm(self.path[-1] - xy))
        v = self.v_max * max(0.2, np.cos(err)) * min(1.0, dist_goal / self.lookahead)
        curvature = 2.0 * np.sin(err) / max(self.lookahead, 1e-6)
        w = float(np.clip(v * curvature, -self.w_max, self.w_max))
        return float(np.clip(v, 0.0, self.v_max)), w


def parse_action(action, pose, pursuit: PurePursuit, max_lin: float, max_ang: float):
    """Normalize an action (cmd_vel array or waypoints dict) to (v, omega)."""
    if isinstance(action, dict):
        if action.get("mode") != "waypoints":
            raise ValueError(f"unknown action mode {action.get('mode')!r}")
        if "waypoints" in action and action["waypoints"] is not None:
            pursuit.set_relative_waypoints(pose, action["waypoints"])
        v, w = pursuit.command(pose)
    else:
        arr = np.asarray(action, dtype=np.float64).reshape(2)
        v, w = float(arr[0]), float(arr[1])
    return float(np.clip(v, -max_lin, max_lin)), float(np.clip(w, -max_ang, max_ang))
