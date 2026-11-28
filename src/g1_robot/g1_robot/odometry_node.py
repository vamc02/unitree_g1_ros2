"""G1 odometry -> nav_msgs/Odometry on /odom and TF odom -> pelvis.

    source: sportmodestate   the robot's own odometry (unitree_go/SportModeState). On the G1 this is published
                             by the odometry service; the topic name depends on firmware -- check on the robot
                             with `ros2 topic list | grep -i mode` (often /odommodestate or /lf/odommodestate;
                             Go2-style firmware uses /sportmodestate). Set it with odom_topic.
    source: none             odom -> pelvis stays identity (robot not walking / desk tests). Every head-camera
                             fix then places the robot directly.

Assumed SportModeState conventions (same as Go2/H1; verify on the G1):
    position   [x, y, z] of the base (pelvis) in the odom frame, metres
    velocity   [vx, vy, vz] in the odom frame
    imu_state.quaternion [w, x, y, z] base orientation in the odom frame; imu_state.gyroscope in the base frame
Stamped with this computer's clock (the robot's clock is not synchronised with it).
"""

from __future__ import annotations

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from tf2_ros import TransformBroadcaster


def R_from_wxyz(w: float, x: float, y: float, z: float) -> np.ndarray:
    n = (w * w + x * x + y * y + z * z) ** 0.5 or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class OdometryNode(Node):
    def __init__(self) -> None:
        super().__init__("odometry")
        p = self.declare_parameter
        self.source = p("source", "sportmodestate").value
        topic = p("odom_topic", "/odommodestate").value
        self.odom_frame = p("odom_frame", "odom").value
        self.base_frame = p("base_frame", "pelvis").value
        self.publish_tf = p("publish_tf", True).value
        self.pub = self.create_publisher(Odometry, "/odom", 10)
        self.tf = TransformBroadcaster(self)
        self.n_msgs = 0
        if self.source == "sportmodestate":
            from unitree_go.msg import SportModeState     # only needed with the robot
            self.create_subscription(SportModeState, topic, self.on_state, qos_profile_sensor_data)
            self.create_timer(5.0, self.check_alive)
            self.get_logger().info(f"odometry from {topic} (unitree_go/SportModeState)")
        elif self.source == "none":
            self.create_timer(1.0 / p("publish_rate", 30.0).value, self.publish_identity)
            self.get_logger().warn(f"source=none: {self.odom_frame} -> {self.base_frame} is identity")
        else:
            raise ValueError("parameter 'source' must be 'sportmodestate' or 'none'")

    def check_alive(self) -> None:
        if self.n_msgs == 0:
            self.get_logger().warn("no odometry messages in the last 5 s: wrong odom_topic, the robot's "
                                   "odometry service is off, or DDS is not reaching the robot")
        self.n_msgs = 0

    def on_state(self, m) -> None:
        self.n_msgs += 1
        q = m.imu_state.quaternion                       # w, x, y, z
        R = R_from_wxyz(*q)
        v_body = R.T @ np.array(m.velocity, float)
        self.publish(np.array(m.position, float), (q[1], q[2], q[3], q[0]), v_body,
                     np.array(m.imu_state.gyroscope, float))

    def publish_identity(self) -> None:
        self.publish(np.zeros(3), (0.0, 0.0, 0.0, 1.0), np.zeros(3), np.zeros(3))

    def publish(self, pos, quat_xyzw, v_body, w_body) -> None:
        stamp = self.get_clock().now().to_msg()
        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = stamp, self.odom_frame, self.base_frame
        o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = (float(v) for v in pos)
        (o.pose.pose.orientation.x, o.pose.pose.orientation.y,
         o.pose.pose.orientation.z, o.pose.pose.orientation.w) = (float(v) for v in quat_xyzw)
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.linear.z = (float(v) for v in v_body)
        o.twist.twist.angular.x, o.twist.twist.angular.y, o.twist.twist.angular.z = (float(v) for v in w_body)
        self.pub.publish(o)
        if self.publish_tf:
            t = TransformStamped()
            t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, self.odom_frame, self.base_frame
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = \
                o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z
            t.transform.rotation = o.pose.pose.orientation
            self.tf.sendTransform(t)


def main() -> None:
    rclpy.init()
    node = OdometryNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
