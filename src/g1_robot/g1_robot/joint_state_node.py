"""G1 motor states (unitree_hg/LowState) -> sensor_msgs/JointState, so robot_state_publisher can place every
link (torso_link through the waist joints, the head camera, the hands) in TF.

    source: lowstate   subscribe <lowstate_topic> (~500 Hz on the robot), republish the newest at publish_rate
    source: none       publish all joints at 0 rad (desk tests without the robot: nominal standing pose)

Motor order of the G1 29-DoF (unitree_sdk2 G1JointIndex) = the revolute joints of g1_29dof.urdf in file order.
"""

from __future__ import annotations

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

G1_29DOF_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]


class JointStateNode(Node):
    def __init__(self) -> None:
        super().__init__("joint_states")
        p = self.declare_parameter
        self.source = p("source", "lowstate").value
        topic = p("lowstate_topic", "/lowstate").value
        rate = p("publish_rate", 50.0).value
        self.pub = self.create_publisher(JointState, "/joint_states", 10)
        self.latest = None
        self.warned = False
        if self.source == "lowstate":
            from unitree_hg.msg import LowState          # only needed with the robot
            self.create_subscription(LowState, topic, self.on_lowstate, qos_profile_sensor_data)
            self.get_logger().info(f"joint angles from {topic}")
        elif self.source == "none":
            self.get_logger().warn("source=none: publishing every joint at 0 rad (no robot)")
        else:
            raise ValueError("parameter 'source' must be 'lowstate' or 'none'")
        self.create_timer(1.0 / rate, self.publish)

    def on_lowstate(self, msg) -> None:
        self.latest = msg

    def publish(self) -> None:
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = list(G1_29DOF_JOINTS)
        if self.source == "none":
            js.position = [0.0] * len(G1_29DOF_JOINTS)
        else:
            m = self.latest
            if m is None:
                if not self.warned:
                    self.get_logger().warn("no LowState received yet (is the robot on and DDS configured?)")
                    self.warned = True
                return
            motors = m.motor_state[:len(G1_29DOF_JOINTS)]
            js.position = [float(s.q) for s in motors]
            js.velocity = [float(s.dq) for s in motors]
            js.effort = [float(s.tau_est) for s in motors]
        self.pub.publish(js)


def main() -> None:
    rclpy.init()
    node = JointStateNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
