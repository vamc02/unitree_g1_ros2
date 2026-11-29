"""Percipio GigE 3D camera (e.g. GM461-E1) as the tripod camera, instead of the USB webcam.

Runs Percipio's driver (src/third_party/camport_ros2, component percipio_camera::PercipioCameraNodeDriver)
with only the colour stream on, remapped onto the topics the webcam node publishes:

    /tripod_camera/image_raw     sensor_msgs/Image
    /tripod_camera/camera_info   sensor_msgs/CameraInfo   the camera's factory intrinsics

so aruco_tripod (and anything else reading the tripod camera) works unchanged, and no
tripod_intrinsics.yaml is needed. The driver's own static TF (tripod_camera_link -> ..._color_optical_frame)
is a separate tree; aruco_tripod still places tripod_camera_optical_frame in the table frame.

    ros2 launch g1_bringup tripod_percipio.launch.py                          # first Percipio camera found
    ros2 launch g1_bringup tripod_percipio.launch.py serial_number:=207000165684
    ros2 launch g1_bringup tripod_percipio.launch.py color_resolution:=1280x960 frame_rate:=10.0

List cameras, their serials and IPs:  ros2 run percipio_camera list_devices
A GigE camera must be on the same subnet as this computer (list_devices says InvalidNetCam otherwise):
ros2 run percipio_camera network_ip_config sets its address.
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode

# ros2 launch rejects an empty `name:=`, so these stand for "not set".
UNSET = ("any", "default", "")


def _container(context):
    def arg(name: str) -> str:
        value = LaunchConfiguration(name).perform(context)
        return "" if value in UNSET else value

    # Camera settings (exposure, white balance): config/percipio_tripod.xml, mounted at /config in Docker.
    # Without it, the driver's own parameters.xml, which leaves everything as the camera has it.
    xml = Path(arg("camera_config") or "/config/percipio_tripod.xml")
    if not xml.exists():
        xml = Path(get_package_share_directory("percipio_camera")) / "launch" / "parameters.xml"
    params = {
        "camera_name": "tripod_camera",
        "serial_number": arg("serial_number"),
        "device_ip": arg("device_ip"),
        "device_workmode": "trigger_off",
        "device_auto_reconnect": True,
        "camera_parameter": xml.read_text() if xml.exists() else "",
        "color_enable": True,
        "color_resolution": arg("color_resolution"),
        "depth_enable": False,
        "depth_registration_enable": False,
        "point_cloud_enable": False,
        "color_point_cloud_enable": False,
        "left_ir_enable": False,
        "right_ir_enable": False,
    }
    frame_rate = float(arg("frame_rate") or 0)
    if frame_rate > 0:
        params.update(frame_rate_control=True, frame_rate=frame_rate)
    driver = ComposableNode(
        package="percipio_camera",
        plugin="percipio_camera::PercipioCameraNodeDriver",
        name="tripod_percipio",
        namespace="tripod_camera",
        parameters=[params],
        remappings=[("color/image_raw", "/tripod_camera/image_raw"),
                    ("color/camera_info", "/tripod_camera/camera_info")],
    )
    return [ComposableNodeContainer(
        name="tripod_percipio_container",
        namespace="tripod_camera",
        package="rclcpp_components",
        executable="component_container",
        composable_node_descriptions=[driver],
        output="screen",
        emulate_tty=True,
    )]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription([
        DeclareLaunchArgument("serial_number", default_value="any", description="any = first camera found"),
        DeclareLaunchArgument("device_ip", default_value="any", description="open by IP instead of serial"),
        DeclareLaunchArgument("color_resolution", default_value="default", description="e.g. 1280x960"),
        DeclareLaunchArgument("frame_rate", default_value="10.0", description="Hz; 0 = as fast as the camera runs"),
        DeclareLaunchArgument("camera_config", default_value="default",
                              description="XML of camera settings; default = /config/percipio_tripod.xml"),
        OpaqueFunction(function=_container),
    ])
