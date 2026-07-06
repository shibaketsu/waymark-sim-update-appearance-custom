import numpy as np
import pytest

pytestmark = pytest.mark.ros

from waymark_sim.config import LidarConfig  # noqa: E402
from waymark_sim.maps.occupancy import OccupancyGrid  # noqa: E402
from waymark_sim.ros.conversions import (  # noqa: E402
    occupancy_to_msg,
    odom_to_msg,
    path_msg_to_array,
    pose_stamped,
    quat_to_yaw,
    scan_to_msg,
    tf_from_pose,
    to_time_msg,
    yaw_to_quat,
)


def test_time_msg():
    t = to_time_msg(3.25)
    assert t.sec == 3 and t.nanosec == 250_000_000


@pytest.mark.parametrize("yaw", [0.0, 1.0, -2.5, 3.1])
def test_quat_roundtrip(yaw):
    np.testing.assert_allclose(quat_to_yaw(yaw_to_quat(yaw)), yaw, atol=1e-12)


def test_occupancy_msg():
    data = np.zeros((4, 6), dtype=np.uint8)
    data[1, 2] = 100
    grid = OccupancyGrid(data=data, resolution=0.5, origin=(1.0, 2.0, 0.0))
    msg = occupancy_to_msg(grid, 1.0)
    assert msg.info.width == 6 and msg.info.height == 4
    assert msg.info.resolution == 0.5
    assert msg.info.origin.position.x == 1.0
    # Row-major with index 0 at the origin cell: cell (iy=1, ix=2) -> 1*6+2.
    assert msg.data[1 * 6 + 2] == 100
    assert sum(msg.data) == 100


def test_scan_msg():
    cfg = LidarConfig(num_beams=8, range_max=5.0)
    ranges = np.linspace(1.0, 5.0, 8).astype(np.float32)
    msg = scan_to_msg(ranges, cfg, 2.0)
    assert msg.angle_min == cfg.angle_min
    assert msg.angle_max == cfg.angle_max
    np.testing.assert_allclose(msg.angle_increment, cfg.angle_increment)
    assert len(msg.ranges) == 8
    assert msg.header.frame_id == "laser"


def test_odom_and_tf():
    pose = np.array([1.0, -2.0, np.pi / 2])
    odom = odom_to_msg(pose, 0.5, 0.1, 3.0)
    assert odom.pose.pose.position.x == 1.0
    np.testing.assert_allclose(quat_to_yaw(odom.pose.pose.orientation), np.pi / 2)
    tf = tf_from_pose(pose, 3.0, "odom", "base_link")
    assert tf.header.frame_id == "odom" and tf.child_frame_id == "base_link"
    assert tf.transform.translation.y == -2.0


def test_path_roundtrip():
    from nav_msgs.msg import Path

    msg = Path()
    msg.poses = [pose_stamped((float(i), float(2 * i), 0.0), 0.0) for i in range(5)]
    arr = path_msg_to_array(msg)
    np.testing.assert_allclose(arr, [[i, 2 * i] for i in range(5)])
