"""Pure conversion helpers between sim types and ROS 2 messages.

Import only inside the ros pixi environment (rclpy message packages needed).
"""

from __future__ import annotations

import numpy as np
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import (
    PoseStamped,
    Quaternion,
    TransformStamped,
    Twist,
)
from nav_msgs.msg import OccupancyGrid as OccupancyGridMsg
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan

from waymark_sim.config import LidarConfig
from waymark_sim.maps.occupancy import OccupancyGrid


def to_time_msg(t: float) -> TimeMsg:
    sec = int(t)
    return TimeMsg(sec=sec, nanosec=int(round((t - sec) * 1e9)))


def yaw_to_quat(yaw: float) -> Quaternion:
    return Quaternion(x=0.0, y=0.0, z=float(np.sin(yaw / 2)), w=float(np.cos(yaw / 2)))


def quat_to_yaw(q: Quaternion) -> float:
    return float(np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)))


def occupancy_to_msg(grid: OccupancyGrid, t: float) -> OccupancyGridMsg:
    msg = OccupancyGridMsg()
    msg.header.stamp = to_time_msg(t)
    msg.header.frame_id = grid.frame_id
    msg.info.resolution = float(grid.resolution)
    msg.info.width = grid.width
    msg.info.height = grid.height
    msg.info.origin.position.x = float(grid.origin[0])
    msg.info.origin.position.y = float(grid.origin[1])
    msg.info.origin.orientation = yaw_to_quat(grid.origin[2])
    # nav_msgs convention: row-major, index 0 at the grid origin -> matches data[iy, ix].
    msg.data = grid.data.astype(np.int8).flatten().tolist()
    return msg


def scan_to_msg(ranges: np.ndarray, config: LidarConfig, t: float) -> LaserScan:
    msg = LaserScan()
    msg.header.stamp = to_time_msg(t)
    msg.header.frame_id = config.frame_id
    msg.angle_min = float(config.angle_min)
    msg.angle_max = float(config.angle_max)
    msg.angle_increment = float(config.angle_increment)
    msg.range_min = float(config.range_min)
    msg.range_max = float(config.range_max)
    msg.scan_time = 0.0
    msg.time_increment = 0.0
    msg.ranges = np.asarray(ranges, dtype=np.float32).tolist()
    return msg


def odom_to_msg(pose: np.ndarray, v: float, w: float, t: float) -> Odometry:
    msg = Odometry()
    msg.header.stamp = to_time_msg(t)
    msg.header.frame_id = "odom"
    msg.child_frame_id = "base_link"
    msg.pose.pose.position.x = float(pose[0])
    msg.pose.pose.position.y = float(pose[1])
    msg.pose.pose.orientation = yaw_to_quat(float(pose[2]))
    msg.twist.twist.linear.x = float(v)
    msg.twist.twist.angular.z = float(w)
    return msg


def tf_from_pose(
    pose, t: float, parent: str = "odom", child: str = "base_link"
) -> TransformStamped:
    msg = TransformStamped()
    msg.header.stamp = to_time_msg(t)
    msg.header.frame_id = parent
    msg.child_frame_id = child
    msg.transform.translation.x = float(pose[0])
    msg.transform.translation.y = float(pose[1])
    msg.transform.rotation = yaw_to_quat(float(pose[2]))
    return msg


def pose_stamped(pose, t: float, frame_id: str = "map") -> PoseStamped:
    msg = PoseStamped()
    msg.header.stamp = to_time_msg(t)
    msg.header.frame_id = frame_id
    msg.pose.position.x = float(pose[0])
    msg.pose.position.y = float(pose[1])
    msg.pose.orientation = yaw_to_quat(float(pose[2]))
    return msg


def path_msg_to_array(path_msg) -> np.ndarray:
    """nav_msgs/Path -> (K, 2) world xy."""
    return np.array(
        [[p.pose.position.x, p.pose.position.y] for p in path_msg.poses], dtype=np.float64
    )


def twist_to_action(msg: Twist) -> np.ndarray:
    return np.array([msg.linear.x, msg.angular.z], dtype=np.float32)
