"""Nav2PlanOracle: global path from Nav2's planner_server, followed in-sim.

Requests ComputePathToPose (with an explicit start pose, so no TF timing
dependency) and tracks the returned path with the built-in pure pursuit.
Same policy(obs, info) -> action interface as the pure-Python oracle.
"""

from __future__ import annotations

import numpy as np
from nav2_msgs.action import ComputePathToPose
from rclpy.action import ActionClient

from waymark_sim.env.actions import PurePursuit
from waymark_sim.oracle.base import BasePolicy
from waymark_sim.ros.bridge import SimBridge
from waymark_sim.ros.conversions import path_msg_to_array, pose_stamped


class Nav2PlanOracle(BasePolicy):
    def __init__(self, bridge: SimBridge, lookahead: float = 0.5, v_max: float | None = None):
        self.bridge = bridge
        self.env = bridge.env
        v_max = v_max if v_max is not None else self.env.sim_config.max_lin_vel * 0.8
        self.pursuit = PurePursuit(
            lookahead=lookahead, v_max=v_max, w_max=self.env.sim_config.max_ang_vel
        )
        self.client = ActionClient(bridge, ComputePathToPose, "compute_path_to_pose")
        self.last_path: np.ndarray | None = None
        self._goal_xy: tuple | None = None

    def _idle_step(self) -> None:
        """Advance sim time without moving the robot (keeps /clock flowing so
        Nav2's sim-time-based loops, e.g. costmap updates, can run)."""
        self.bridge.step(np.zeros(2, dtype=np.float32))
        self.bridge.spin_some(0.0)

    def warmup(self, sim_seconds: float = 3.0) -> None:
        """Let costmaps receive the map and update before the first plan."""
        import time

        n = int(sim_seconds / self.env.sim_config.control_dt)
        for _ in range(n):
            self._idle_step()
            time.sleep(0.01)  # give Nav2's wall-clock executors a slice too

    def _wait_future(self, future, timeout_s: float):
        """Wait on an action future while keeping sim time advancing."""
        import time

        deadline = time.monotonic() + timeout_s
        while not future.done() and time.monotonic() < deadline:
            self._idle_step()
            time.sleep(0.01)
        return future.result() if future.done() else None

    def request_path(self, timeout_s: float = 30.0) -> np.ndarray | None:
        if not self.client.wait_for_server(timeout_sec=timeout_s):
            raise RuntimeError("compute_path_to_pose action server not available")
        self.warmup()
        t = self.bridge.sim_time
        goal_msg = ComputePathToPose.Goal()
        goal_msg.goal = pose_stamped(self.env.goal.pose, t)
        goal_msg.start = pose_stamped(self.env.true_pose, t)
        goal_msg.use_start = True
        goal_msg.planner_id = "GridBased"

        handle = self._wait_future(self.client.send_goal_async(goal_msg), timeout_s)
        if handle is None or not handle.accepted:
            self.bridge.get_logger().error("plan goal rejected")
            return None
        result = self._wait_future(handle.get_result_async(), timeout_s)
        if result is None or len(result.result.path.poses) == 0:
            self.bridge.get_logger().error("planner returned empty path")
            return None
        return path_msg_to_array(result.result.path)

    # -- Policy interface ----------------------------------------------------------

    def reset(self, obs: dict, info: dict) -> None:
        self._plan()

    def _plan(self) -> None:
        path = self.request_path()
        self._goal_xy = tuple(self.env.goal.pose[:2])
        self.last_path = path
        if path is not None:
            path = np.vstack([path, np.asarray(self.env.goal.pose[:2])])
            self.pursuit.set_path(path)
        else:
            self.pursuit.path = None

    def __call__(self, obs: dict, info: dict) -> np.ndarray:
        if tuple(self.env.goal.pose[:2]) != self._goal_xy:
            self._plan()
        v, w = self.pursuit.command(self.env.true_pose)
        return np.array([v, w], dtype=np.float32)

    @property
    def planned_path(self) -> np.ndarray | None:
        return self.pursuit.path if self.pursuit.path is not None else self.last_path
