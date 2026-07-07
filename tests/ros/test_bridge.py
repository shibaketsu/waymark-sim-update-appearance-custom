import os

# Isolate DDS traffic per test process (must be set before rclpy.init).
os.environ.setdefault("ROS_DOMAIN_ID", str(30 + os.getpid() % 70))

import numpy as np
import pytest

pytestmark = pytest.mark.ros

import rclpy  # noqa: E402
from nav_msgs.msg import OccupancyGrid as OccupancyGridMsg  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile  # noqa: E402
from rosgraph_msgs.msg import Clock  # noqa: E402
from sensor_msgs.msg import LaserScan  # noqa: E402

from waymark_sim.env import WaymarkEnv  # noqa: E402
from waymark_sim.ros.bridge import SimBridge  # noqa: E402


class Probe(Node):
    def __init__(self):
        super().__init__("probe")
        self.received: dict[str, object] = {}
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGridMsg, "/map", self._store("map"), latched)
        self.create_subscription(Odometry, "/odom", self._store("odom"), 10)
        self.create_subscription(LaserScan, "/scan", self._store("scan"), 10)
        self.create_subscription(Clock, "/clock", self._store("clock"), 10)

    def _store(self, key):
        def cb(msg):
            self.received[key] = msg

        return cb


@pytest.fixture(scope="module")
def ros_setup():
    rclpy.init()
    env = WaymarkEnv(recipe="supermarket")
    env.reset(seed=0)
    bridge = SimBridge(env)
    probe = Probe()
    executor = SingleThreadedExecutor()
    executor.add_node(bridge)
    executor.add_node(probe)
    yield env, bridge, probe, executor
    executor.shutdown()
    bridge.destroy_node()
    probe.destroy_node()
    rclpy.shutdown()


def _drain(executor, probe, keys, min_rounds=50):
    """Spin until all keys arrived AND the queue has gone quiet (latest wins)."""
    for _ in range(min_rounds):
        executor.spin_once(timeout_sec=0.02)
    return all(k in probe.received for k in keys)


def test_topics_roundtrip(ros_setup):
    env, bridge, probe, executor = ros_setup
    for _ in range(3):
        bridge.step(np.array([0.5, 0.0], dtype=np.float32))
    assert _drain(executor, probe, ("map", "odom", "scan", "clock"))

    grid = env.get_occupancy_grid()
    m = probe.received["map"]
    assert (m.info.width, m.info.height) == (grid.width, grid.height)
    assert m.info.resolution == pytest.approx(grid.resolution)  # float32 field

    odom = probe.received["odom"]
    np.testing.assert_allclose(
        [odom.pose.pose.position.x, odom.pose.pose.position.y], env.true_pose[:2], atol=1e-9
    )

    scan = probe.received["scan"]
    assert len(scan.ranges) == env.lidar_config.num_beams

    clock = probe.received["clock"]
    t = clock.clock.sec + clock.clock.nanosec * 1e-9
    np.testing.assert_allclose(t, bridge.sim_time, atol=1e-6)


def test_cmd_vel_reaches_bridge(ros_setup):
    env, bridge, probe, executor = ros_setup
    from geometry_msgs.msg import Twist

    pub = probe.create_publisher(Twist, "/cmd_vel", 10)
    msg = Twist()
    msg.linear.x = 0.42
    msg.angular.z = -0.3
    for _ in range(100):
        pub.publish(msg)
        executor.spin_once(timeout_sec=0.02)
        if abs(bridge.last_cmd_vel[0] - 0.42) < 1e-6:
            break
    np.testing.assert_allclose(bridge.last_cmd_vel, [0.42, -0.3], atol=1e-6)

    # Passthrough: stepping with the received command moves the robot.
    before = env.true_pose.copy()
    bridge.step(bridge.last_cmd_vel)
    assert np.linalg.norm(env.true_pose[:2] - before[:2]) > 0.05


def test_goal_pose_regoals_env(ros_setup):
    env, _bridge, probe, executor = ros_setup
    from geometry_msgs.msg import PoseStamped

    from waymark_sim.ros.conversions import yaw_to_quat

    pub = probe.create_publisher(PoseStamped, "/goal_pose", 10)
    msg = PoseStamped()
    msg.header.frame_id = "map"
    msg.pose.position.x = 12.5
    msg.pose.position.y = 7.5
    msg.pose.orientation = yaw_to_quat(np.pi / 2)
    for _ in range(100):
        pub.publish(msg)
        executor.spin_once(timeout_sec=0.02)
        if abs(env.goal.pose[0] - 12.5) < 1e-6:
            break
    np.testing.assert_allclose(env.goal.pose, [12.5, 7.5, np.pi / 2], atol=1e-6)
