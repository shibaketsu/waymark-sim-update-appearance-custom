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
from nav2_msgs.action import FollowPath
from rclpy.action import ActionClient

from waymark_sim.ros.conversions import pose_stamped
from waymark_sim.ros.nav2_plan_oracle import Nav2PlanOracle


class Nav2ClosedLoopOracle(Nav2PlanOracle):
    def __init__(self, bridge, v_max: float | None = None):
        super().__init__(bridge, v_max=v_max)
        self.follow_client = ActionClient(bridge, FollowPath, "follow_path")
        self._follow_handle = None
        self._recovery = 0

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

        # The controller_server can still be mid lifecycle-activation (its
        # local costmap waits for our TF); rejected goals are retried while
        # idle-stepping keeps sim time (and thus Nav2's loops) moving.
        for attempt in range(30):
            handle = self._wait_future(self.follow_client.send_goal_async(goal_msg), 10.0)
            if handle is not None and handle.accepted:
                self._follow_handle = handle
                return
            self.bridge.get_logger().warn(f"follow_path goal rejected (attempt {attempt})")
            for _ in range(5):
                self._idle_step()
        self.bridge.get_logger().error("follow_path goal rejected repeatedly")
        self._follow_handle = None

    def __call__(self, obs: dict, info: dict) -> np.ndarray:
        # Interactive re-goal: FollowPath tracks a fixed path, so a goal
        # change (viser click / RViz 2D Goal Pose) needs cancel + refollow.
        if tuple(self.env.goal.pose[:2]) != self._goal_xy:
            self.cancel()
            self.reset(obs, info)
            return np.zeros(2, dtype=np.float32)

        # Recovery: back away from a collision, then replan + refollow.
        if self._recovery > 0:
            self._recovery -= 1
            if self._recovery == 0:
                self.reset(obs, info)
            return np.array([-0.3, 0.0], dtype=np.float32)

        if self._follow_handle is None or self._aborted():
            # Controller gave up (e.g. progress checker) or we collided:
            # do not keep pushing the last command into the obstacle.
            if info.get("collision") or self._aborted():
                self._follow_handle = None
                self._recovery = 5
                return np.array([-0.3, 0.0], dtype=np.float32)
            return np.zeros(2, dtype=np.float32)

        if info.get("collision"):
            self.cancel()
            self._recovery = 5
            return np.array([-0.3, 0.0], dtype=np.float32)

        # Nav2 computes /cmd_vel from /odom + /tf that the bridge publishes.
        return self.bridge.last_cmd_vel

    @property
    def planned_path(self) -> np.ndarray | None:
        # The controller drives via /cmd_vel (no in-sim pursuit); show the
        # last global plan instead.
        return self.last_path

    def _aborted(self) -> bool:
        if self._follow_handle is None:
            return False
        from action_msgs.msg import GoalStatus

        return self._follow_handle.status in (
            GoalStatus.STATUS_ABORTED,
            GoalStatus.STATUS_CANCELED,
        )

    def cancel(self) -> None:
        if self._follow_handle is not None:
            self._follow_handle.cancel_goal_async()
            self._follow_handle = None
