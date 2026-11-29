"""Unitree G1 "arm_sdk" interface: the arms (and waist) are commanded while Unitree's built-in controller
keeps balancing the legs.

Taken from Unitree's own sources (read 2026-11-28):
  unitree_ros2  example/src/src/g1/high_level/g1_arm_sdk_dds_example.cpp + example/src/include/g1/g1.hpp
      publisher  /arm_sdk    unitree_hg/msg/LowCmd    (QoS depth 10), every 20 ms
      state      /lowstate   unitree_hg/msg/LowState  motor_state[i].q
      per commanded joint (G1Arm7JointIndex, 7-DoF arms + 3 waist joints):
          motor_cmd[i].q = target, .dq = 0, .tau = 0, .kp = 60, .kd = 1.5   (waist joints: kp, kd x 4)
      motor_cmd[NOT_USED_JOINT = 29].q = weight: 1.0 = the arms follow this command. To hand the arms
          back the example lowers it by 0.2 * 0.02 per message for 2 s, then sends one message with 0.
      The example moves every joint by at most 0.5 rad/s * 0.02 s per message. It sets no crc and no mode.
  xr_teleoperate  teleop/robot_control/robot_arm.py (Unitree's teleoperation, same topic "rt/arm_sdk"):
      motor_cmd[i].tau carries a gravity feed-forward torque; kp 80 / kd 3 (wrists 40 / 1.5).

Not in those sources: what the robot does when messages stop while the weight is 1, and whether it walks
while the weight is 1.
"""

from __future__ import annotations

ARM_SDK_TOPIC = "/arm_sdk"
LOWSTATE_TOPIC = "/lowstate"

# G1Arm7JointIndex of g1.hpp = motor order of the 29-DoF G1 (same list as g1_robot joint_state_node)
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
JOINT_INDEX = {name: i for i, name in enumerate(G1_29DOF_JOINTS)}
WEIGHT_INDEX = 29                       # G1Arm7JointIndex::NOT_USED_JOINT
WAIST = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
assert JOINT_INDEX["waist_yaw_joint"] == 12 and JOINT_INDEX["left_shoulder_pitch_joint"] == 15
assert JOINT_INDEX["right_shoulder_pitch_joint"] == 22 and JOINT_INDEX["right_wrist_yaw_joint"] == 28


def fill_cmd(msg, joints, q, tau, weight: float, kp: float, kd: float, waist_gain_scale: float = 4.0):
    """Fill a unitree_hg/LowCmd (or any object with the same fields) for /arm_sdk."""
    for name, qi, ti in zip(joints, q, tau):
        m = msg.motor_cmd[JOINT_INDEX[name]]
        s = waist_gain_scale if name in WAIST else 1.0
        m.q, m.dq, m.tau, m.kp, m.kd = float(qi), 0.0, float(ti), float(kp * s), float(kd * s)
    msg.motor_cmd[WEIGHT_INDEX].q = float(min(1.0, max(0.0, weight)))
    return msg
