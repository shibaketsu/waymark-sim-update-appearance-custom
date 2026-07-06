import numpy as np

from waymark_sim.core.frames import (
    R_CAMLINK_OPTICAL,
    body_to_world,
    goal_in_robot_frame,
    se3_from_se2,
    world_to_body,
)


def test_world_body_roundtrip():
    pose = (2.0, -1.0, 0.7)
    pts = np.random.default_rng(0).uniform(-5, 5, size=(50, 2))
    np.testing.assert_allclose(body_to_world(pose, world_to_body(pose, pts)), pts, atol=1e-12)


def test_goal_local():
    # Robot at origin facing +y; goal 1 m ahead of it (world +y) is x_forward=1.
    g = goal_in_robot_frame((0.0, 0.0, np.pi / 2), (0.0, 1.0, np.pi / 2))
    np.testing.assert_allclose(g, [1.0, 0.0, 0.0], atol=1e-12)
    # Goal to the robot's left (world -x).
    g = goal_in_robot_frame((0.0, 0.0, np.pi / 2), (-2.0, 0.0, np.pi))
    np.testing.assert_allclose(g, [0.0, 2.0, np.pi / 2], atol=1e-12)


def test_optical_frame_convention():
    # camera_link x-forward maps to optical z-forward; optical y is down.
    fwd_link = np.array([1.0, 0.0, 0.0, 0.0])
    v = R_CAMLINK_OPTICAL @ np.array([0.0, 0.0, 1.0, 0.0])  # optical z in camera_link coords
    np.testing.assert_allclose(v, fwd_link, atol=1e-12)
    down_link = np.array([0.0, 0.0, -1.0, 0.0])  # -z in camera_link (z up)
    v = R_CAMLINK_OPTICAL @ np.array([0.0, 1.0, 0.0, 0.0])  # optical y
    np.testing.assert_allclose(v, down_link, atol=1e-12)


def test_se3_from_se2():
    m = se3_from_se2((1.0, 2.0, np.pi / 2), z=0.5)
    np.testing.assert_allclose(m[:3, 3], [1.0, 2.0, 0.5], atol=1e-12)
    np.testing.assert_allclose(m[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-12)
