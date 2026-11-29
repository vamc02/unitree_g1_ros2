"""Desk test without the robot: a stand-in for the G1's arms behind Unitree's arm_sdk.

It listens where the real robot listens (unitree_hg/LowCmd on /arm_sdk) and plays /lowstate:
    target of joint i  = weight * (q_cmd_i + (tau_cmd_i - gravity_i) / kp_cmd_i) + (1 - weight) * rest_i
    q_i follows its target with a first-order lag tau_s
`weight` is motor_cmd[29].q, as on the robot. `rest` is the pose the "built-in controller" holds (arms
hanging). The gravity term is the steady-state error of a PD joint under the arm's own weight (kin.py's
gravity model), so a command without torque feed-forward hangs low here, as it should on the robot.
Joints the command gives no kp stay with the rest pose. The last command is kept if messages stop.

This is a model of the interface, not of the robot: it checks the message layout, the weight ramp, speeds
and the tracking-error stop, not Unitree's controller.

Live test hooks (ros2 param set /sim_arm ...):
    stuck true|false    the joints stop moving (an arm is blocked)
Publishes  <lowstate_topic>  unitree_hg/LowState   motor_state[i].q / dq for the 29 motors
           ~/state           std_msgs/String (JSON) weight, number of commands, peak joint speed so far
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
from rclpy.node import Node
from std_msgs.msg import String
from unitree_hg.msg import LowCmd, LowState

from . import arm_sdk
from .kin import ARM_JOINTS, G1Kin
from .plan import CMD_JOINTS


def default_urdf() -> str:
    from ament_index_python.packages import get_package_share_directory
    return get_package_share_directory("g1_robot") + "/urdf/g1_29dof.urdf"


class SimArmNode(Node):
    def __init__(self) -> None:
        super().__init__("sim_arm")
        iface = os.environ.get("DDS_INTERFACE", "lo")
        if iface != "lo":       # a fake /lowstate must never reach the real robot's network
            raise RuntimeError(f"sim_arm only runs on loopback (DDS_INTERFACE=lo), not on {iface!r}")
        p = self.declare_parameter
        rest_left = p("rest_arm", [0.25, 0.20, 0.0, 0.95, 0.0, 0.0, 0.0]).value     # left arm; the right is mirrored
        self.dt = 1.0 / p("rate", 100.0).value
        self.tau_s = p("tau_s", 0.06).value
        self.gravity = bool(p("gravity_sag", True).value)
        p("stuck", False)
        self.kin = G1Kin(p("urdf_file", "").value or default_urdf(), hand_mass_kg=p("hand_mass_kg", 0.54).value)
        self.rest = np.zeros(29)
        for side, sign in (("left", 1.0), ("right", -1.0)):
            for i, (jn, v) in enumerate(zip(ARM_JOINTS[side], rest_left)):
                self.rest[arm_sdk.JOINT_INDEX[jn]] = v * (1.0 if i in (0, 3, 5) else sign)
        self.q = self.rest.copy()
        self.dq = np.zeros(29)
        self.cmd = None
        self.weight = 0.0
        self.n_cmd = 0
        self.peak_speed = 0.0
        self.max_weight_step = 0.0
        self.idx = [arm_sdk.JOINT_INDEX[j] for j in CMD_JOINTS]
        self.create_subscription(LowCmd, p("arm_sdk_topic", arm_sdk.ARM_SDK_TOPIC).value, self.on_cmd, 10)
        self.pub = self.create_publisher(LowState, p("lowstate_topic", arm_sdk.LOWSTATE_TOPIC).value, 10)
        self.pub_state = self.create_publisher(String, "~/state", 10)
        self.create_timer(self.dt, self.tick)
        self.create_timer(0.1, self.publish_state)
        self.get_logger().info("simulated arms: following /arm_sdk, publishing /lowstate (loopback only)")

    def on_cmd(self, msg: LowCmd) -> None:
        w = float(min(1.0, max(0.0, msg.motor_cmd[arm_sdk.WEIGHT_INDEX].q)))
        self.max_weight_step = max(self.max_weight_step, abs(w - self.weight))
        self.cmd, self.weight = msg, w
        self.n_cmd += 1

    def tick(self) -> None:
        target = self.rest.copy()
        if self.cmd is not None and self.weight > 0.0:
            grav = np.zeros(29)
            if self.gravity:
                k = self.kin.fk({j: float(self.q[i]) for j, i in zip(CMD_JOINTS, self.idx)})
                grav[self.idx] = self.kin.gravity_torques(k, CMD_JOINTS)
            for i in self.idx:
                m = self.cmd.motor_cmd[i]
                if m.kp > 0.0:
                    target[i] = self.weight * (m.q + (m.tau - grav[i]) / m.kp) + (1.0 - self.weight) * self.rest[i]
        q_new = self.q + (target - self.q) * min(1.0, self.dt / max(self.tau_s, self.dt))
        if self.get_parameter("stuck").value:
            q_new = self.q
        self.dq = (q_new - self.q) / self.dt
        self.q = q_new
        self.peak_speed = max(self.peak_speed, float(np.abs(self.dq).max()))
        msg = LowState()
        for i in range(29):
            msg.motor_state[i].q, msg.motor_state[i].dq = float(self.q[i]), float(self.dq[i])
        self.pub.publish(msg)

    def publish_state(self) -> None:
        self.pub_state.publish(String(data=json.dumps(
            {"weight": round(self.weight, 4), "commands": self.n_cmd, "peak_joint_speed": round(self.peak_speed, 4),
             "max_weight_step": round(self.max_weight_step, 4), "t": time.monotonic()})))

    def on_shutdown(self) -> None:
        pass


def main() -> None:
    from .runner import run
    run(SimArmNode)


if __name__ == "__main__":
    main()
