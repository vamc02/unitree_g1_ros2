"""GR00T Decoupled-WBC lower-body policy (NVlabs/GR00T-WholeBodyControl), the walking controller of the
Isaac Sim pipeline, as plain numpy + onnxruntime. Copied from disrupt-ctrl `isaac/g1_walk.py`.

Two networks: Balance (|command| <= 0.05) and Walk. 50 Hz. They command 15 joints (12 leg + 3 waist) from a
velocity command (vx, vy [m/s], wz [rad/s]), a base height and a torso roll/pitch/yaw command.
Observation per tick (86): cmd * [2, 2, 0.5], height_cmd, rpy_cmd (3), gyro * 0.5 (3), projected gravity (3),
q - default (29), dq * 0.05 (29), previous action (15). Network input: the last 6 ticks, oldest first (516).
Output: 15 actions; joint target = action * 0.25 + default.

Checked against the real G1 (test/test_bag.py): on 12 s recorded while NVIDIA's own deployment of this policy
held the robot standing, this class reproduces the recorded leg and waist targets to about 0.001 rad.
"""
from collections import deque
from pathlib import Path

import numpy as np

# Unitree motor order of the 29-DoF G1 = policy joint order
JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
N_JOINTS, N_ACT = 29, 15
CONTROL_DT = 0.02
DEFAULT_BODY = np.array([-0.1, 0, 0, 0.3, -0.2, 0, -0.1, 0, 0, 0.3, -0.2, 0, 0, 0, 0], np.float64)
ANG_VEL_SCALE, DOF_POS_SCALE, DOF_VEL_SCALE, ACTION_SCALE = 0.5, 1.0, 0.05, 0.25
CMD_SCALE = np.array([2.0, 2.0, 0.5])
HEIGHT_CMD = 0.74
OBS_DIM, HISTORY = 86, 6

# Gains NVIDIA's real-robot config sends (decoupled_wbc/control/main/teleop/configs/g1_29dof_gear_wbc.yaml,
# MOTOR_KP / MOTOR_KD); identical to what was recorded on /lowcmd of the real G1 on 2026-11-29.
# The Isaac Sim run used the same leg and waist gains and held the arms with kp 100 / kd 0.5.
KP = np.array([150, 150, 150, 200, 40, 40, 150, 150, 150, 200, 40, 40, 250, 250, 250,
               100, 100, 40, 40, 20, 20, 20, 100, 100, 40, 40, 20, 20, 20], np.float64)
KD = np.array([2, 2, 2, 4, 2, 2, 2, 2, 2, 4, 2, 2, 5, 5, 5,
               5, 5, 2, 2, 2, 2, 2, 5, 5, 2, 2, 2, 2, 2], np.float64)


def _model_dir():
    src = Path(__file__).resolve().parents[1] / "models"            # source tree
    if src.is_dir():
        return src
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory("g1_wbc")) / "models"   # installed


def projected_gravity(q_wxyz):
    """Unit gravity direction in the frame of quaternion q (w, x, y, z)."""
    w, x, y, z = q_wxyz
    return np.array([-2 * (x * z - w * y), -2 * (y * z + w * x), -(1 - 2 * (x * x + y * y))])


class GearWbcPolicy:
    def __init__(self, model_dir=None):
        import onnxruntime as ort

        d = Path(model_dir) if model_dir else _model_dir()
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        mk = lambda n: ort.InferenceSession(str(d / n), so, providers=["CPUExecutionProvider"])  # noqa: E731
        self.balance = mk("GR00T-WholeBodyControl-Balance.onnx")
        self.walk = mk("GR00T-WholeBodyControl-Walk.onnx")
        self.height_cmd = HEIGHT_CMD
        self.rpy_cmd = np.zeros(3)
        self.reset()

    def reset(self):
        self.action = np.zeros(N_ACT, np.float32)
        self.hist = deque([np.zeros(OBS_DIM, np.float32)] * HISTORY, maxlen=HISTORY)
        self.target = DEFAULT_BODY.copy()

    def act(self, cmd, quat_wxyz, gyro_body, q, dq):
        """cmd (vx, vy, wz); pelvis IMU quaternion and gyro; 29 joint positions / velocities.
        Returns the 15 leg + waist position targets [rad]. Call once per 20 ms."""
        cmd = np.asarray(cmd, np.float64)
        o = np.zeros(OBS_DIM, np.float32)
        o[0:3] = cmd * CMD_SCALE
        o[3] = self.height_cmd
        o[4:7] = self.rpy_cmd
        o[7:10] = np.asarray(gyro_body) * ANG_VEL_SCALE
        o[10:13] = projected_gravity(quat_wxyz)
        qd = np.zeros(N_JOINTS)
        qd[:N_ACT] = DEFAULT_BODY
        o[13:42] = (np.asarray(q) - qd) * DOF_POS_SCALE
        o[42:71] = np.asarray(dq) * DOF_VEL_SCALE
        o[71:86] = self.action
        self.hist.append(o)
        x = np.concatenate(self.hist)[None].astype(np.float32)
        net = self.balance if np.linalg.norm(cmd) <= 0.05 else self.walk
        self.action = net.run(None, {"input": x})[0][0].astype(np.float32)
        self.target = self.action * ACTION_SCALE + DEFAULT_BODY
        return self.target
