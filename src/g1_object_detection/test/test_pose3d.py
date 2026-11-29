"""Box and batt poses from synthetic projections (no torch, no weights, no ROS)."""

import math

import cv2
import numpy as np

from g1_object_detection import pose3d as P

K = np.array([[1440.0, 0, 989.0], [0, 1434.0, 595.0], [0, 0, 1.0]])     # the tripod camera, roughly
SHAPE = (1080, 1920)


def look_at(eye, target):
    """T_ref_cam (OpenCV optical frame) for a camera at eye looking at target, ref z up."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(z, (0, 0, 1.0))
    x /= np.linalg.norm(x)
    return P.T_from(np.stack([x, np.cross(z, x), z], 1), eye)


# box frame top centre at (0.8, 1.2, 0.83) in the reference ("table") frame, turned 20 deg
T_REF_BOX = P.T_from(P.Rz(20.0), (0.8, 1.2, 0.83))
T_REF_CAM = look_at((0.2, -0.6, 1.9), (0.8, 1.2, 0.83))
T_CAM_BOX = P.inv(T_REF_CAM) @ T_REF_BOX


def yaw90(a):
    return (a + 45) % 90 - 45


def test_quaternion_round_trip():
    R = P.Rz(33.0) @ cv2.Rodrigues(np.array([0.2, -0.1, 0.05]))[0]
    assert np.allclose(P.quat_to_R(*P.quat_xyzw(R)), R, atol=1e-9)


def test_box_from_exact_slot_corners():
    quad = P.project(P.RIM, T_CAM_BOX, K)[[2, 0, 3, 1]]                 # any corner order
    box = P.box_from_slot(quad, K)
    assert box is not None and box["reproj_px"] < 0.5
    T = T_REF_CAM @ box["T_cam_box"]
    assert np.linalg.norm(T[:3, 3] - T_REF_BOX[:3, 3]) < 0.005
    assert P.tilt_deg(T[:3, :3]) < 0.5
    assert abs(yaw90(P.yaw_deg(T[:3, :3]) - 20.0)) < 0.5                # yaw is only defined modulo 90 deg


def test_box_with_noisy_corners_stays_within_a_few_cm():
    rng = np.random.default_rng(0)
    quad = P.project(P.RIM, T_CAM_BOX, K) + rng.normal(0, 2.0, (4, 2))
    T = T_REF_CAM @ P.box_from_slot(quad, K)["T_cam_box"]
    assert np.linalg.norm(T[:3, 3] - T_REF_BOX[:3, 3]) < 0.03


def test_box_with_distortion():
    D = np.array([0.139, -0.716, 0.0001, 0.0001, 0.925])
    quad = P.project(P.RIM, T_CAM_BOX, K, D)
    T = T_REF_CAM @ P.box_from_slot(quad, K, D)["T_cam_box"]
    assert np.linalg.norm(T[:3, 3] - T_REF_BOX[:3, 3]) < 0.005


def test_long_box_is_rejected_by_relative_residual():
    long_rim = P._rect(1.20 / 2, 0.505 / 2, 0.0)                          # the old 120 cm box
    quad = P.project(long_rim, T_CAM_BOX, K)
    box = P.box_from_slot(quad, K)
    assert box is None or box["reproj_rel"] > 0.035


def test_canonical_yaw_and_level():
    T = P.T_from(P.Rz(130.0), (1, 2, 3))
    C = P.canonical_yaw(T)
    assert abs(P.yaw_deg(C[:3, :3]) - 40.0) < 1e-6 and np.allclose(C[:3, 3], (1, 2, 3))
    tilted = T @ P.T_from(cv2.Rodrigues(np.array([0.05, 0.0, 0.0]))[0], np.zeros(3))
    L = P.level(tilted)
    assert P.tilt_deg(L[:3, :3]) < 1e-6


def render_batt(x, y, yaw, zc):
    m = np.zeros(SHAPE, np.uint8)
    uv = P.project(P.batt_corners_box(x, y, yaw, zc), T_CAM_BOX, K)
    cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.int32)), 1)
    return m > 0


def test_fit_batt_lying_across_the_box():
    truth = (0.10, -0.04, 12.0, P.BATT_ON_RIM_Z)
    fit = P.fit_batt(render_batt(*truth), T_CAM_BOX, K)
    assert fit["iou"] > 0.9
    assert math.hypot(fit["x"] - truth[0], fit["y"] - truth[1]) < 0.02
    assert abs(fit["zc"] - truth[3]) < 0.02 and abs(yaw90(fit["yaw_deg"] - truth[2])) < 3.0


def test_fit_batt_seated():
    truth = (0.0, 0.0, 0.0, P.BATT_SEATED_Z)
    fit = P.fit_batt(render_batt(*truth), T_CAM_BOX, K)
    assert fit["iou"] > 0.9 and fit["zc"] < 0.0
    assert math.hypot(fit["x"], fit["y"]) < 0.02


def test_crop_and_region_contain_the_box():
    x0, y0, side = P.crop_around_box(T_CAM_BOX, K, None, SHAPE)
    uv = P.project(P.OUTER, T_CAM_BOX, K)
    assert (uv[:, 0] >= x0).all() and (uv[:, 0] <= x0 + side).all()
    assert (uv[:, 1] >= y0).all() and (uv[:, 1] <= y0 + side).all()
    region = P.box_region_mask(T_CAM_BOX, K, None, SHAPE)
    c = P.project(np.zeros((1, 3)), T_CAM_BOX, K)[0].astype(int)
    assert region[c[1], c[0]]


def test_fit_batt_on_the_floor_beside_the_box():
    truth = (0.0, 0.62, 5.0, P.BATT_ON_FLOOR_Z)                       # next to the box, on its standing surface
    fit = P.fit_batt(render_batt(*truth), T_CAM_BOX, K)
    assert fit["iou"] > 0.9
    assert math.hypot(fit["x"] - truth[0], fit["y"] - truth[1]) < 0.03 and abs(fit["zc"] - truth[3]) < 0.01
