"""robot_state_publisher with the G1 URDF + the head colour camera's optical frame + the lidar's frame.

The URDF ends at d435_link (the RealSense body frame: x forward, y left, z up). The colour image is in the
optical frame (x right, y down, z forward), ~15 mm to the side. That last fixed step is added here, so the
head camera's images, the ArUco fixes and later YOLO detections all live in one TF tree.

Check the colour offset on the robot (the RealSense driver publishes its own factory value):
    ros2 run tf2_ros tf2_echo camera_link camera_color_optical_frame

The robot publishes its MID-360 cloud (/utlidar/cloud_livox_mid360) in livox_frame, which nothing ties to
the URDF. It is attached to mid360_link here. The sensor is mounted upside down: in livox_frame the floor
comes out at z = +1.2 m and the cloud's centre at the origin (measured 2026-11-29), so livox_frame is
mid360_link rolled by pi. lidar_roll:=0 for a robot with the sensor the other way up.
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory("g1_robot"))
    urdf = (share / "urdf" / "g1_29dof.urdf").read_text()
    color_y = LaunchConfiguration("head_color_offset_y")
    frame = LaunchConfiguration("head_camera_frame")
    lidar_roll = LaunchConfiguration("lidar_roll")
    return LaunchDescription([
        DeclareLaunchArgument("head_color_offset_y", default_value="0.015",
                              description="colour sensor offset along d435_link y (m)"),
        DeclareLaunchArgument("head_camera_frame", default_value="head_camera_color_optical_frame"),
        DeclareLaunchArgument("lidar_roll", default_value="3.141592653589793",
                              description="livox_frame roll about mid360_link (rad); pi = mounted upside down"),
        Node(package="robot_state_publisher", executable="robot_state_publisher", name="robot_state_publisher",
             parameters=[{"robot_description": urdf, "publish_frequency": 30.0}]),
        Node(package="tf2_ros", executable="static_transform_publisher", name="head_camera_optical_tf",
             arguments=["--x", "0", "--y", color_y, "--z", "0",
                        "--roll", "-1.5707963267948966", "--pitch", "0", "--yaw", "-1.5707963267948966",
                        "--frame-id", "d435_link", "--child-frame-id", frame]),
        Node(package="tf2_ros", executable="static_transform_publisher", name="lidar_tf",
             arguments=["--x", "0", "--y", "0", "--z", "0",
                        "--roll", lidar_roll, "--pitch", "0", "--yaw", "0",
                        "--frame-id", "mid360_link", "--child-frame-id", "livox_frame"]),
    ])
