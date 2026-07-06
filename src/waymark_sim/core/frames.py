"""Frame conventions and transforms, centralized (REP-103).

Frames:
- world/map: fixed, x east-ish, y north-ish, yaw CCW
- base_link: robot body, x forward, y left
- camera_link: x forward (attached to base_link with T_BASE_CAMERA)
- camera_optical: z forward, x right, y down (ROS optical convention)
- pyrender camera: -z forward, x right, y up (OpenGL convention)

All 3D transforms are 4x4 homogeneous matrices.
"""

from __future__ import annotations

import numpy as np

# -- SE(2) ---------------------------------------------------------------------


def se2_matrix(pose) -> np.ndarray:
    """(x, y, yaw) -> 3x3 homogeneous matrix."""
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]])


def world_to_body(pose, points: np.ndarray) -> np.ndarray:
    """World points (..., 2) expressed in the body frame of `pose`."""
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    c, s = np.cos(yaw), np.sin(yaw)
    d = np.asarray(points, dtype=np.float64) - np.array([x, y])
    return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], axis=-1)


def body_to_world(pose, points: np.ndarray) -> np.ndarray:
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    c, s = np.cos(yaw), np.sin(yaw)
    p = np.asarray(points, dtype=np.float64)
    return np.stack([x + c * p[..., 0] - s * p[..., 1], y + s * p[..., 0] + c * p[..., 1]], axis=-1)


def goal_in_robot_frame(robot_pose, goal_pose) -> np.ndarray:
    """Goal (x, y, yaw) expressed in the robot frame: [x_forward, y_left, yaw]."""
    from waymark_sim.core.kinematics import wrap_angle

    xy = world_to_body(robot_pose, np.asarray(goal_pose[:2], dtype=np.float64))
    dyaw = wrap_angle(float(goal_pose[2]) - float(robot_pose[2]))
    return np.array([xy[0], xy[1], dyaw], dtype=np.float64)


# -- SE(3) ---------------------------------------------------------------------


def se3_from_se2(pose, z: float = 0.0) -> np.ndarray:
    """Robot base pose in the world as a 4x4 matrix (z up)."""
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    c, s = np.cos(yaw), np.sin(yaw)
    m = np.eye(4)
    m[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    m[:3, 3] = [x, y, z]
    return m


def transform(translation=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0)) -> np.ndarray:
    """4x4 from translation + roll/pitch/yaw (fixed-axis XYZ)."""
    roll, pitch, yaw = rpy
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rot = (
        np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    )
    m = np.eye(4)
    m[:3, :3] = rot
    m[:3, 3] = translation
    return m


# camera_link (x forward, y left, z up) -> camera_optical (z forward, x right, y down)
R_CAMLINK_OPTICAL = transform(rpy=(-np.pi / 2, 0.0, -np.pi / 2))

# camera_optical (z forward, x right, y down) -> OpenGL/pyrender cam (-z forward, x right, y up)
R_OPTICAL_GL = transform(rpy=(np.pi, 0.0, 0.0))


def camera_pose_gl(base_pose_se3: np.ndarray, t_base_camera: np.ndarray) -> np.ndarray:
    """World-frame pyrender camera pose from a base pose and base->camera_link offset."""
    return base_pose_se3 @ t_base_camera @ R_CAMLINK_OPTICAL @ R_OPTICAL_GL
