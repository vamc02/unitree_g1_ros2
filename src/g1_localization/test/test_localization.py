"""Unit tests for the pieces that do not need a running ROS graph.

    colcon test --packages-select g1_localization && colcon test-result --verbose
"""

from __future__ import annotations

import numpy as np
import pytest

from g1_localization.conversions import R_from_quat, matrix_to_pose, pose_to_matrix, quat_from_R
from g1_localization.fusion import TableOdomEstimator, blend
from g1_localization.markers.common import R_from_rpy_deg, T_from, inv, rot_angle_deg

rng = np.random.default_rng(1)


def random_T(scale: float = 1.0) -> np.ndarray:
    return T_from(R_from_rpy_deg(*rng.uniform(-180, 180, 3)), rng.uniform(-scale, scale, 3))


def test_quaternion_round_trip():
    for _ in range(200):
        R = random_T()[:3, :3]
        x, y, z, w = quat_from_R(R)
        assert np.allclose(R_from_quat(x, y, z, w), R, atol=1e-9)


def test_pose_round_trip():
    for _ in range(50):
        T = random_T(3.0)
        assert np.allclose(pose_to_matrix(matrix_to_pose(T)), T, atol=1e-9)


def test_blend_endpoints_and_midpoint():
    A, B = random_T(), random_T()
    assert np.allclose(blend(A, B, 0.0), A, atol=1e-9)
    assert np.allclose(blend(A, B, 1.0), B, atol=1e-9)
    M = blend(A, B, 0.5)
    assert rot_angle_deg(M[:3, :3], A[:3, :3]) == pytest.approx(rot_angle_deg(M[:3, :3], B[:3, :3]), abs=1e-6)


def test_estimator_converges_and_rejects_outliers():
    truth = T_from(R_from_rpy_deg(0, 0, 30), [1.0, 2.0, 0.0])
    est = TableOdomEstimator(alpha=0.3, max_jump_m=0.1, max_jump_deg=10, jump_after=5)
    for _ in range(40):
        noisy = T_from(truth[:3, :3] @ R_from_rpy_deg(*rng.normal(0, 0.2, 3)), truth[:3, 3] + rng.normal(0, 0.002, 3))
        est.update(noisy)
    assert np.linalg.norm(est.T[:3, 3] - truth[:3, 3]) < 0.003
    assert rot_angle_deg(est.T[:3, :3], truth[:3, :3]) < 0.3

    wrong = truth.copy()
    wrong[0, 3] += 0.5
    r = est.update(wrong)
    assert not r.accepted and r.reason == "outlier"
    assert np.linalg.norm(est.T[:3, 3] - truth[:3, 3]) < 0.003       # unchanged by one bad fix


def test_estimator_jumps_when_fixes_keep_disagreeing():
    est = TableOdomEstimator(jump_after=3)
    est.update(np.eye(4))
    moved = T_from(np.eye(3), [0.5, 0, 0])
    results = [est.update(moved).reason for _ in range(3)]
    assert results == ["outlier", "outlier", "jump"]
    assert np.allclose(est.T, moved)


def test_odometry_chain_recovers_robot_pose():
    """table->odom from one fix, then the robot walks: robot pose = table->odom @ odom->robot."""
    T_table_robot0 = T_from(R_from_rpy_deg(0, 0, -90), [1.0, 2.2, -0.05])
    T_robot_cam = T_from(R_from_rpy_deg(-90, 0, -90 - 47.6), [0.06, 0.03, 0.42])    # any fixed mount
    T_odom_robot0 = T_from(R_from_rpy_deg(0, 0, 12), [0.3, -0.1, 0.8])               # odometry's own origin
    T_table_cam = T_table_robot0 @ T_robot_cam
    T_odom_cam = T_odom_robot0 @ T_robot_cam
    est = TableOdomEstimator()
    est.update(T_table_cam @ inv(T_odom_cam))
    step = T_from(R_from_rpy_deg(0, 0, 20), [0.4, 0.1, 0])                            # walk, in robot frame
    T_odom_robot1 = T_odom_robot0 @ step
    assert np.allclose(est.T @ T_odom_robot1, T_table_robot0 @ step, atol=1e-9)


def test_single_marker_far_from_the_origin_solves():
    """One flat marker well away from the table origin (the floor marker: 0.8 m out, 0.556 m below the table
    top) seen by the head camera. OpenCV's IPPE fails on such off-origin points (85 px on the robot); the
    solver must still return the true camera pose with sub-pixel error."""
    import cv2
    from g1_localization.markers.common import Intrinsics, T_from_rvec, rvec_tvec
    from g1_localization.markers.layout import Layout, flat_corners
    from g1_localization.markers.pose import Detection, solve_table

    corners = flat_corners([0.750, -0.290, -0.556], 0.0, 0.144)
    lay = Layout("DICT_4X4_50", 1.0, 0.81, table={6: corners}, table_names={6: "floor"}, table_cams={6: ["head"]})
    intr = Intrinsics(np.array([[912.0, 0, 647.0], [0, 912.0, 371.0], [0, 0, 1]]), np.zeros(5), 1280, 720)
    # camera 1.4 m from the marker, looking down at it: optical z toward the marker, tilted 50 deg
    R_table_cam = R_from_rpy_deg(-140.0, 0.0, 0.0)
    T_table_cam = T_from(R_table_cam, [0.75, -1.2, 0.5])
    T_cam_table = inv(T_table_cam)
    rvec, tvec = rvec_tvec(T_cam_table)
    img = cv2.projectPoints(corners, rvec, tvec, intr.K, intr.dist)[0].reshape(4, 2)
    res = solve_table(Detection({6: img}), lay, intr)
    assert res is not None and res.rms_px < 0.5
    assert np.allclose(inv(res.T_cam_obj)[:3, 3], T_table_cam[:3, 3], atol=0.01)
