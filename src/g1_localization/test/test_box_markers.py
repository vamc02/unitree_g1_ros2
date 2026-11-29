"""The box from its rim stickers (markers/box.py). No ROS needed: runs with plain pytest too."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from g1_localization.markers import box as boxlib
from g1_localization.markers.common import Intrinsics, R_from_rpy_deg, T_from, inv, rot_angle_deg, rvec_tvec
from g1_localization.markers.layout import load_layout
from g1_localization.markers.pose import Detection

LAYOUT = Path(__file__).resolve().parents[2] / "g1_bringup" / "config" / "layout.yaml"
INTR = Intrinsics(np.array([[912.0, 0, 647.0], [0, 912.0, 371.0], [0, 0, 1]]), np.zeros(5), 1280, 720)
RIM_IDS = [0, 30, 31, 32, 33, 34]


@pytest.fixture(scope="module")
def box():
    if not LAYOUT.exists():
        pytest.skip(f"{LAYOUT} not found")
    return boxlib.load_box(LAYOUT)


def camera_above(box_xy=(0.0, 0.0), yaw=0.0):
    """T_cam_box for a camera 0.9 m up and 0.5 m toward -y of the box, looking down at it."""
    T_world_box = T_from(R_from_rpy_deg(0.0, 0.0, yaw), [box_xy[0], box_xy[1], 0.0])
    T_world_cam = T_from(R_from_rpy_deg(-150.0, 0.0, 0.0), [0.05, -0.5, 0.9])
    return inv(T_world_cam) @ T_world_box, T_world_cam, T_world_box


def see(box, T_cam_box, ids, noise_px=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rvec, tvec = rvec_tvec(T_cam_box)
    out = {}
    for i in ids:
        px = cv2.projectPoints(box.markers[i], rvec, tvec, INTR.K, INTR.dist)[0].reshape(4, 2)
        out[i] = px + rng.normal(0.0, noise_px, px.shape)
    return Detection(out)


def test_layout_lists_the_rim_stickers_under_box_only(box):
    assert sorted(box.markers) == RIM_IDS
    lay = load_layout(LAYOUT)
    assert not set(lay.table) & set(RIM_IDS), "a rim sticker is still a table marker: the box can move"
    assert box.outer == pytest.approx((0.620, 0.500)) and box.opening == pytest.approx((0.516, 0.396))
    for c in box.markers.values():                       # 40 mm squares on the frame top, on the timber rim
        assert np.linalg.norm(c[0] - c[1]) == pytest.approx(0.040)
        assert np.allclose(c[:, 2], 0.0)
        m = np.abs(c.mean(axis=0)[:2])
        assert (m < np.array(box.outer) / 2).all() and (m > np.array(box.opening) / 2).any()


def test_box_pose_is_recovered_from_all_and_from_two(box):
    T_true, _, _ = camera_above()
    for ids in (RIM_IDS, [30, 32], [31, 0]):
        res = boxlib.solve_box(see(box, T_true, ids), box, INTR)
        assert res is not None and sorted(res.used) == sorted(ids)
        assert res.rms_px < 0.05
        assert np.linalg.norm(res.T_cam_obj[:3, 3] - T_true[:3, 3]) < 1e-3
        assert rot_angle_deg(res.T_cam_obj[:3, :3], T_true[:3, :3]) < 0.1


def test_one_sticker_is_refused_unless_allowed(box):
    T_true, _, _ = camera_above()
    det = see(box, T_true, [31])
    assert boxlib.solve_box(det, box, INTR) is None
    res = boxlib.solve_box(det, box, INTR, prev=T_true, min_markers=1)
    assert res is not None and np.linalg.norm(res.T_cam_obj[:3, 3] - T_true[:3, 3]) < 2e-3
    assert boxlib.solve_box(Detection({6: det.corners[31]}), box, INTR, min_markers=1) is None   # not a rim id


def test_boundary_follows_a_moved_box(box):
    """Push the box 12 cm, 5 cm and turn it 20 deg: the opening and the outer outline come out there."""
    T_cam_box, T_world_cam, T_world_box = camera_above(box_xy=(0.12, 0.05), yaw=20.0)
    res = boxlib.solve_box(see(box, T_cam_box, RIM_IDS, noise_px=0.3), box, INTR)
    T = boxlib.level(T_world_cam @ res.T_cam_obj)
    assert np.linalg.norm(T[:2, 3] - [0.12, 0.05]) < 3e-3
    assert abs(boxlib.yaw_deg(T) - 20.0) < 0.5
    opening = boxlib.transform_points(T, boxlib.opening_corners(box))
    outer = boxlib.transform_points(T, boxlib.outer_corners(box))
    assert np.abs(opening - boxlib.transform_points(T_world_box, boxlib.opening_corners(box))).max() < 4e-3
    assert np.linalg.norm(opening[1] - opening[0]) == pytest.approx(0.516)
    assert np.linalg.norm(opening[2] - opening[1]) == pytest.approx(0.396)
    assert np.linalg.norm(outer[1] - outer[0]) == pytest.approx(0.620)
    assert np.allclose(outer.mean(axis=0), opening.mean(axis=0))


def test_level_keeps_the_origin_and_removes_tilt():
    T = T_from(R_from_rpy_deg(3.0, -2.0, 40.0), [0.3, 0.2, 0.134])
    L = boxlib.level(T)
    assert np.allclose(L[:3, 3], T[:3, 3]) and boxlib.tilt_deg(L) < 1e-6
    assert abs(boxlib.yaw_deg(L) - 40.0) < 0.2
    assert 3.0 < boxlib.tilt_deg(T) < 4.0


def test_a_marker_cannot_be_on_the_table_and_on_the_box(tmp_path):
    f = tmp_path / "layout.yaml"
    f.write_text("table:\n  width_mm: 1000\n  depth_mm: 800\n  markers:\n"
                 "    - {id: 0, face: flat, size_mm: 40.0, centre_mm: [100, 100, 0]}\n"
                 "box:\n  outer_mm: [620, 500]\n  opening_mm: [516, 396]\n  markers:\n"
                 "    - {id: 0, size_mm: 40.0, centre_mm: [284, 225]}\n")
    with pytest.raises(ValueError, match="table and under box"):
        boxlib.load_box(f)
