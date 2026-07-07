"""SimBridge: expose the sim to ROS 2 (Nav2) without SLAM or localization.

Publishes  /clock /odom /scan /map /tf (+static map->odom, base_link->laser)
Subscribes /cmd_vel (latest command is used as the next step's action)
           /goal_pose (RViz "2D Goal Pose": re-goals the env interactively)

Sim time = steps * control_dt; the bridge is the /clock source, so all Nav2
nodes must run with use_sim_time: true. If the bridge stops stepping, ROS
time freezes (Nav2 timeouts will not fire).
"""

from __future__ import annotations

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid as OccupancyGridMsg
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from waymark_sim.env.waymark_env import WaymarkEnv
from waymark_sim.ros.conversions import (
    occupancy_to_msg,
    odom_to_msg,
    quat_to_yaw,
    scan_to_msg,
    tf_from_pose,
    to_time_msg,
    twist_to_action,
)


class SimBridge(Node):
    def __init__(self, env: WaymarkEnv, node_name: str = "waymark_sim_bridge"):
        super().__init__(node_name)
        self.env = env
        self._steps = 0
        # Anchor sim time to the wall clock at startup: consecutive bridge
        # runs then never move ROS time backwards, which would poison the TF
        # buffers of long-running Nav2 nodes (TF_OLD_DATA).
        import time as _time

        self._t0 = _time.time()
        self._last_cmd = np.zeros(2, dtype=np.float32)
        self._last_action = np.zeros(2, dtype=np.float32)

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_clock = self.create_publisher(Clock, "/clock", 10)
        self.pub_map = self.create_publisher(OccupancyGridMsg, "/map", latched)
        self.pub_odom = self.create_publisher(Odometry, "/odom", 10)
        self.pub_scan = self.create_publisher(LaserScan, "/scan", 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_broadcaster = StaticTransformBroadcaster(self)
        # depth=1: only the newest command matters; a deeper queue would build
        # a constant control delay (we consume via spin, not a callback thread).
        self.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 1)
        # RViz "2D Goal Pose" tool: interactive re-goaling of the env. The
        # Nav2 oracles detect the env.goal change and replan on their own.
        self.create_subscription(PoseStamped, "/goal_pose", self._on_goal_pose, 1)

        self.publish_static()
        self.publish_map()
        self.publish_state()

    # -- time ---------------------------------------------------------------------

    @property
    def sim_time(self) -> float:
        return self._t0 + self._steps * self.env.sim_config.control_dt

    # -- callbacks -------------------------------------------------------------------

    def _on_cmd_vel(self, msg: Twist) -> None:
        self._last_cmd = twist_to_action(msg)

    def _on_goal_pose(self, msg: PoseStamped) -> None:
        pose = [msg.pose.position.x, msg.pose.position.y, quat_to_yaw(msg.pose.orientation)]
        self.env.apply_command({"type": "set_goal", "pose": pose})
        self.get_logger().info(f"new goal from /goal_pose: ({pose[0]:.2f}, {pose[1]:.2f})")

    @property
    def last_cmd_vel(self) -> np.ndarray:
        return self._last_cmd.copy()

    # -- publishing --------------------------------------------------------------------

    def publish_static(self) -> None:
        t = self.sim_time
        self.static_broadcaster.sendTransform(
            [
                tf_from_pose((0.0, 0.0, 0.0), t, parent="map", child="odom"),
                tf_from_pose((0.0, 0.0, 0.0), t, parent="base_link", child="laser"),
            ]
        )

    def publish_map(self) -> None:
        self.pub_map.publish(occupancy_to_msg(self.env.get_occupancy_grid(), self.sim_time))

    def publish_state(self) -> None:
        t = self.sim_time
        pose = self.env.true_pose
        self.pub_clock.publish(Clock(clock=to_time_msg(t)))
        v, w = float(self._last_action[0]), float(self._last_action[1])
        self.pub_odom.publish(odom_to_msg(pose, v, w, t))
        self.tf_broadcaster.sendTransform(tf_from_pose(pose, t, "odom", "base_link"))
        scan = self.env.lidar.scan(self.env._index, pose)
        self.pub_scan.publish(scan_to_msg(scan, self.env.lidar_config, t))

    # -- stepping ------------------------------------------------------------------------

    def step(self, action) -> tuple:
        result = self.env.step(action)
        self._last_action = np.asarray(action, dtype=np.float32).reshape(-1)[:2]
        self._steps += 1
        self.publish_state()
        return result

    def spin_some(self, budget_s: float = 0.0, max_callbacks: int = 32) -> None:
        """Process all pending callbacks (each spin_once handles at most one)."""
        for _ in range(max_callbacks):
            rclpy.spin_once(self, timeout_sec=budget_s)
            budget_s = 0.0
