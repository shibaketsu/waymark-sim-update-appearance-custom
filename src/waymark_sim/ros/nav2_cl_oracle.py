"""Nav2ClosedLoopOracle: Nav2's controller_server drives the robot.

Requests a global path (ComputePathToPose), sends it to the controller via
the FollowPath action, and then simply relays the /cmd_vel that Nav2
publishes back into the sim (the bridge stores the latest command).
bt_navigator is intentionally not used: planner + controller alone give a
deterministic, minimal closed loop.

Run the bridge near real time (realtime factor ~1) so the controller's
sim-time-based control loop keeps up with the sim clock.
"""

from __future__ import annotations

import numpy as np
import rclpy
from nav2_msgs.action import FollowPath
from rclpy.action import ActionClient

from waymark_sim.ros.conversions import pose_stamped
from waymark_sim.ros.nav2_plan_oracle import Nav2PlanOracle


class Nav2ClosedLoopOracle(Nav2PlanOracle):
    def __init__(self, bridge, v_max: float | None = None):
        super().__init__(bridge, v_max=v_max)
        self.follow_client = ActionClient(bridge, FollowPath, "follow_path")
        self._follow_handle = None

    def reset(self, obs: dict, info: dict) -> None:
        path = self.request_path()
        self.last_path = path
        self._goal_xy = tuple(self.env.goal.pose[:2])
        if path is None:
            return
        if not self.follow_client.wait_for_server(timeout_sec=20.0):
            raise RuntimeError("follow_path action server not available")

        goal_msg = FollowPath.Goal()
        t = self.bridge.sim_time
        goal_msg.path.header.stamp = pose_stamped((0, 0, 0), t).header.stamp
        goal_msg.path.header.frame_id = "map"
        goal_msg.path.poses = [pose_stamped((x, y, 0.0), t) for x, y in path]
        goal_msg.controller_id = "FollowPath"
        goal_msg.goal_checker_id = "general_goal_checker"

        send_future = self.follow_client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self.bridge, send_future, timeout_sec=10.0)
        self._follow_handle = send_future.result()
        if self._follow_handle is None or not self._follow_handle.accepted:
            self.bridge.get_logger().error("follow_path goal rejected")
            self._follow_handle = None

    def __call__(self, obs: dict, info: dict) -> np.ndarray:
        # Nav2 computes /cmd_vel from /odom + /tf that the bridge publishes.
        return self.bridge.last_cmd_vel

    def cancel(self) -> None:
        if self._follow_handle is not None:
            self._follow_handle.cancel_goal_async()
            self._follow_handle = None
