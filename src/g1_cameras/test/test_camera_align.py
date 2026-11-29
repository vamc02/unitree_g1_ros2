"""Unit tests for camera_align_core (geometry, sign conventions, presets, overlays)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from g1_cameras import camera_align_core as core


REPO_ROOT = Path(__file__).resolve().parents[3]
TRIPOD_INTR = REPO_ROOT / "src" / "g1_bringup" / "config" / "tripod_intrinsics.yaml"


def _project_marker(T_cam_marker: np.ndarray, size_mm: float, intr: core.CameraIntrinsics) -> np.ndarray:
    obj = core.marker_square_points(size_mm / 1000.0)
    rvec, _ = cv2.Rodrigues(T_cam_marker[:3, :3])
    tvec = T_cam_marker[:3, 3].reshape(3, 1)
    pts, _ = cv2.projectPoints(obj, rvec, tvec, intr.K, intr.dist)
    return pts.reshape(4, 2)


def _make_ref_scene(intr: core.CameraIntrinsics):
    """Two markers in front of the reference camera: ID 0 (144 mm) and ID 2 (60 mm)."""
    # Marker faces the camera: marker +Z points toward camera (-Z_cam), marker +Y points up (-Y_cam),
    # marker +X points right (+X_cam) -> diag(1, -1, -1) has det = +1.
    R_face_cam = np.diag([1.0, -1.0, -1.0])
    T_ref_m0 = core.T_from(R_face_cam, [-0.18, 0.04, 1.35])
    R_tilted = R_face_cam @ core.R_from_camera_angles(12.0, -8.0, 4.0)
    T_ref_m2 = core.T_from(R_tilted, [0.22, -0.06, 1.50])
    return {0: (144.0, T_ref_m0), 2: (60.0, T_ref_m2)}


def test_load_and_scale_tripod_intrinsics():
    intr = core.load_intrinsics_yaml(TRIPOD_INTR)
    assert (intr.width, intr.height) == (1920, 1080)
    assert intr.K[0, 0] == pytest.approx(1440.204516, rel=1e-5)

    scaled = core.scale_intrinsics(intr, 1280, 720)
    assert (scaled.width, scaled.height) == (1280, 720)
    assert scaled.K[0, 0] == pytest.approx(intr.K[0, 0] * (1280 / 1920), rel=1e-6)
    assert scaled.K[1, 2] == pytest.approx(intr.K[1, 2] * (720 / 1080), rel=1e-6)


def test_camera_angle_round_trip():
    for pan, tilt, roll in [(0, 0, 0), (15, -8, 4), (-25, 12, -9), (3, 1, -2)]:
        R = core.R_from_camera_angles(pan, tilt, roll)
        p2, t2, r2 = core.camera_angles_from_R(R)
        assert p2 == pytest.approx(pan, abs=1e-6)
        assert t2 == pytest.approx(tilt, abs=1e-6)
        assert r2 == pytest.approx(roll, abs=1e-6)


@pytest.mark.parametrize("use_two_markers", [False, True])
def test_alignment_sign_conventions(use_two_markers: bool):
    """Verify exact sign and magnitude of Left/Right, Closer/Back, Up/Down, Pan/Tilt/Roll cues."""
    intr = core.load_intrinsics_yaml(TRIPOD_INTR)
    scene = _make_ref_scene(intr)
    ids = [0, 2] if use_two_markers else [0]

    ref_corners = {mid: _project_marker(scene[mid][1], scene[mid][0], intr) for mid in ids}
    preset = core.build_preset_from_samples(
        name="vla_front",
        dictionary=core.DEFAULT_DICT,
        selected_sizes_mm={mid: scene[mid][0] for mid in ids},
        corner_samples=[ref_corners, ref_corners],
        intr=intr,
    )

    # 1. At exact reference pose -> aligned, zero error
    st0 = core.compute_alignment(preset, ref_corners, intr)
    assert st0.pose_valid and st0.aligned
    assert st0.pos_err_cm < 0.1
    assert st0.rot_err_deg < 0.1
    assert st0.corner_err_px < 0.1

    # 2. Move current camera relative to reference:
    #    Let target camera C_ref be at (move_right, move_down, move_closer) and rotated by (pan_r, tilt_u, roll_cw)
    #    relative to current camera C_cur. Then T_cur_M = T_cur_ref @ T_ref_M.
    cases = [
        # (move_right_cm, move_down_cm, move_closer_cm, pan_r_deg, tilt_u_deg, roll_cw_deg)
        (+15.0, 0.0, 0.0, 0.0, 0.0, 0.0),   # camera too far left -> move RIGHT 15 cm
        (-12.0, 0.0, 0.0, 0.0, 0.0, 0.0),   # camera too far right -> move LEFT 12 cm
        (0.0, 0.0, +20.0, 0.0, 0.0, 0.0),   # camera too far back -> move CLOSER 20 cm
        (0.0, 0.0, -10.0, 0.0, 0.0, 0.0),   # camera too close -> move BACK 10 cm
        (0.0, +8.0, 0.0, 0.0, 0.0, 0.0),    # camera too high -> move DOWN 8 cm
        (0.0, -7.0, 0.0, 0.0, 0.0, 0.0),    # camera too low -> move UP 7 cm
        (0.0, 0.0, 0.0, +8.0, 0.0, 0.0),    # camera panned left -> PAN RIGHT 8 deg
        (0.0, 0.0, 0.0, 0.0, +6.0, 0.0),    # camera tilted down -> TILT UP 6 deg
        (0.0, 0.0, 0.0, 0.0, 0.0, +5.0),    # camera rolled CCW -> ROLL CW 5 deg
        (+9.0, -4.0, +14.0, -5.0, +3.0, -2.5),  # combined 6-DoF offset
    ]

    for dr, dd, dc, pan, tilt, roll in cases:
        T_cur_ref = core.T_from(
            core.R_from_camera_angles(pan, tilt, roll),
            [dr / 100.0, dd / 100.0, dc / 100.0],
        )
        live_corners = {mid: _project_marker(T_cur_ref @ scene[mid][1], scene[mid][0], intr) for mid in ids}
        st = core.compute_alignment(preset, live_corners, intr)
        assert st.pose_valid
        assert not st.aligned
        assert st.move_right_cm == pytest.approx(dr, abs=0.4)
        assert st.move_down_cm == pytest.approx(dd, abs=0.4)
        assert st.move_closer_cm == pytest.approx(dc, abs=0.5)
        assert st.pan_right_deg == pytest.approx(pan, abs=0.4)
        assert st.tilt_up_deg == pytest.approx(tilt, abs=0.4)
        assert st.roll_cw_deg == pytest.approx(roll, abs=0.4)


def test_preset_json_round_trip_and_resolution_scaling(tmp_path: Path):
    intr = core.load_intrinsics_yaml(TRIPOD_INTR)
    scene = _make_ref_scene(intr)
    corners = {mid: _project_marker(scene[mid][1], scene[mid][0], intr) for mid in [0, 2]}
    preset = core.build_preset_from_samples(
        name="cell_top_left",
        dictionary=core.DEFAULT_DICT,
        selected_sizes_mm={0: 144.0, 2: 60.0},
        corner_samples=[corners],
        intr=intr,
    )
    path = tmp_path / "camera_positions.json"
    core.save_presets(path, {preset.name: preset})
    loaded = core.load_presets(path)
    assert list(loaded) == ["cell_top_left"]
    p2 = loaded["cell_top_left"]
    assert p2.image_size == (1920, 1080)
    assert sorted(p2.markers) == [0, 2]
    assert p2.markers[0].size_mm == pytest.approx(144.0)
    assert np.allclose(p2.markers[0].T_cam_marker, preset.markers[0].T_cam_marker, atol=1e-5)

    # Target boxes scale cleanly when opened at 1280x720
    boxes_720 = core.scaled_target_boxes(p2, 1280, 720)
    assert np.allclose(boxes_720[0][:, 0], p2.markers[0].corners_px[:, 0] * (1280 / 1920), atol=1e-3)


def test_click_hit_testing_and_overlays():
    intr = core.load_intrinsics_yaml(TRIPOD_INTR)
    scene = _make_ref_scene(intr)
    corners = {mid: _project_marker(scene[mid][1], scene[mid][0], intr) for mid in [0, 2]}

    c0 = np.mean(corners[0], axis=0)
    assert core.marker_at_point(corners, c0[0], c0[1]) == 0
    assert core.marker_at_point(corners, 5.0, 5.0) is None

    preset = core.build_preset_from_samples("test", core.DEFAULT_DICT, {0: 144.0}, [corners], intr)
    T_shift = core.T_from(core.R_from_camera_angles(4.0, -2.0, 1.0), [0.10, -0.05, 0.15])
    live = {0: _project_marker(T_shift @ scene[0][1], 144.0, intr)}
    st = core.compute_alignment(preset, live, intr)

    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    rec_img = core.draw_record_overlay(blank, corners, {0}, {0: 144.0, 2: 60.0})
    aln_img = core.draw_align_overlay(blank, live, st)
    assert rec_img.shape == blank.shape and rec_img.sum() > 0
    assert aln_img.shape == blank.shape and aln_img.sum() > 0
