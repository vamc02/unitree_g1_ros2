"""The joint list must match the URDF's revolute joints, in order (= the G1 motor order)."""

import re
from pathlib import Path

import numpy as np

from g1_robot.joint_state_node import G1_29DOF_JOINTS
from g1_robot.odometry_node import R_from_wxyz

URDF = Path(__file__).resolve().parent.parent / "urdf" / "g1_29dof.urdf"


def test_joint_order_matches_urdf():
    revolute = re.findall(r'<joint name="([^"]+)" type="revolute"', URDF.read_text())
    assert revolute == G1_29DOF_JOINTS


def test_quaternion_wxyz():
    # 90 deg about z
    R = R_from_wxyz(np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4))
    assert np.allclose(R, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)
