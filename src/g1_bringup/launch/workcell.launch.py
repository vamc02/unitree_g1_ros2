"""Every node in one launch (outside Docker, or in a single container). Docker Compose runs the same nodes
one container each instead -- see compose.yaml.

    ros2 launch g1_bringup workcell.launch.py                       # robot: head camera + tripod
    ros2 launch g1_bringup workcell.launch.py tripod:=false         # no tripod webcam plugged in
    ros2 launch g1_bringup workcell.launch.py sim:=true tripod:=false   # desk test, no robot
    ros2 launch g1_bringup workcell.launch.py detection:=true       # + object detector

config_dir (default: this package's installed config) holds params.yaml, layout.yaml, tripod_intrinsics.yaml.
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _nodes(context):
    cfg = Path(LaunchConfiguration("config_dir").perform(context))
    sim = LaunchConfiguration("sim").perform(context).lower() == "true"
    params = str(cfg / "params.yaml")
    layout = {"layout_file": str(cfg / "layout.yaml")}

    def node(pkg, exe, name, extra=None, condition=None):
        return Node(package=pkg, executable=exe, name=name, output="screen", emulate_tty=True,
                    parameters=[params, extra or {}], condition=condition)

    tripod = IfCondition(LaunchConfiguration("tripod"))
    return [
        IncludeLaunchDescription(PythonLaunchDescriptionSource(
            str(Path(get_package_share_directory("g1_robot")) / "launch" / "description.launch.py"))),
        node("g1_robot", "joint_state_node", "joint_states", {"source": "none"} if sim else None),
        node("g1_robot", "odometry_node", "odometry", {"source": "none"} if sim else None),
        node("g1_cameras", "tripod_camera_node", "tripod_camera",
             {"intrinsics_file": str(cfg / "tripod_intrinsics.yaml"),
              "device": LaunchConfiguration("tripod_device").perform(context)}, tripod),
        node("g1_localization", "aruco_node", "aruco_tripod", layout, tripod),
        node("g1_localization", "aruco_node", "aruco_head", layout),
        node("g1_localization", "localizer_node", "localizer", layout),
        node("g1_localization", "synthetic_camera", "synthetic_camera", layout, IfCondition(str(sim))),
        node("g1_object_detection", "object_detector_node", "object_detector",
             {"model_path": str(cfg / "models" / "yolo26n.pt")}, IfCondition(LaunchConfiguration("detection"))),
    ]


def generate_launch_description():
    default_cfg = str(Path(get_package_share_directory("g1_bringup")) / "config")
    return LaunchDescription([
        DeclareLaunchArgument("config_dir", default_value=default_cfg),
        DeclareLaunchArgument("tripod", default_value="true", description="start the tripod webcam + its ArUco node"),
        DeclareLaunchArgument("tripod_device", default_value="/dev/video0"),
        DeclareLaunchArgument("detection", default_value="false", description="start the object detector"),
        DeclareLaunchArgument("sim", default_value="false",
                              description="desk test: synthetic head camera, joints at 0, no odometry"),
        OpaqueFunction(function=_nodes),
    ])
