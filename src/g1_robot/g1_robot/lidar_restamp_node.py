"""The MID-360 cloud on the laptop's clock: <input_topic> -> <output_topic>, same points and frame_id.

The robot stamps /utlidar/cloud_livox_mid360 with PC1's clock, which is not synced (2026-11-29: 3.7 years
behind the laptop). The URDF transforms are stamped with laptop time (/joint_states), so a TF lookup at the
cloud's stamp fails across any moving joint: RViz shows nothing with fixed frame pelvis, because the lidar
sits on torso_link behind the waist joints. Here each cloud gets its receive time instead, about one scan
period (0.1 s) late: fine for display and for use with the latest robot pose.
"""

from __future__ import annotations

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2


class LidarRestampNode(Node):
    def __init__(self) -> None:
        super().__init__("lidar_restamp")
        p = self.declare_parameter
        src = p("input_topic", "/utlidar/cloud_livox_mid360").value
        dst = p("output_topic", "/lidar/points").value
        self.pub = self.create_publisher(PointCloud2, dst, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, src, self.on_cloud, qos_profile_sensor_data)
        self.get_logger().info(f"{src} -> {dst} with this computer's clock")

    def on_cloud(self, msg: PointCloud2) -> None:
        msg.header.stamp = self.get_clock().now().to_msg()
        self.pub.publish(msg)


def main() -> None:
    rclpy.init()
    node = LidarRestampNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
