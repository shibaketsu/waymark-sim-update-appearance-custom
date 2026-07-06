"""Minimal Nav2 bringup for waymark-sim: map_server + planner + controller.

No amcl (the bridge publishes ground-truth TF), no bt_navigator (oracles call
ComputePathToPose / FollowPath directly).

    pixi run -e ros nav2                       # uses out/ros_demo/map.yaml
    ros2 launch scripts/ros/nav2_min.launch.py map_yaml:=out/<world_id>/map.yaml
"""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PARAMS_FILE = str(Path(__file__).resolve().parent / "nav2_params.yaml")
DEFAULT_MAP = str(Path.cwd() / "out" / "ros_demo" / "map.yaml")


def generate_launch_description():
    map_yaml = LaunchConfiguration("map_yaml")
    return LaunchDescription(
        [
            DeclareLaunchArgument("map_yaml", default_value=DEFAULT_MAP),
            Node(
                package="nav2_map_server",
                executable="map_server",
                name="map_server",
                output="screen",
                parameters=[PARAMS_FILE, {"yaml_filename": map_yaml, "use_sim_time": True}],
            ),
            Node(
                package="nav2_planner",
                executable="planner_server",
                name="planner_server",
                output="screen",
                parameters=[PARAMS_FILE],
            ),
            Node(
                package="nav2_controller",
                executable="controller_server",
                name="controller_server",
                output="screen",
                parameters=[PARAMS_FILE],
            ),
            Node(
                package="nav2_lifecycle_manager",
                executable="lifecycle_manager",
                name="lifecycle_manager",
                output="screen",
                parameters=[PARAMS_FILE],
            ),
        ]
    )
