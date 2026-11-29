"""Core ArUco camera-alignment geometry, preset persistence, and HUD rendering.

Pure Python + OpenCV + NumPy + PyYAML (no ROS 2, no Tkinter), so it can run standalone on Windows
or Linux and be unit-tested without camera hardware.

Coordinate conventions
----------------------
- Camera optical frame C (OpenCV): +X right, +Y down, +Z forward into the scene.
- Marker frame M (OpenCV IPPE square): origin at marker centre, +X right, +Y up, +Z out of marker
  toward the camera. Corners in OpenCV order [TL, TR, BR, BL]:
      (-h, +h, 0), (+h, +h, 0), (+h, -h, 0), (-h, -h, 0),  where h = size_m / 2.
- T_a_b is a 4x4 homogeneous transform mapping a point in frame b into frame a: p_a = T_a_b @ p_b.
- During alignment, T_cur_ref = T_cur_M @ inv(T_ref_M) is the pose of the saved reference camera
  frame expressed in the live camera frame:
      t = T_cur_ref[:3, 3]  ->  (move_right_m, move_down_m, move_closer_m)
      R = T_cur_ref[:3, :3] ->  R_y(pan_right) @ R_x(tilt_up) @ R_z(roll_cw)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

DEFAULT_DICT = "DICT_4X4_50"
SUPPORTED_DICTS: tuple[str, ...] = (
    "DICT_4X4_50",
    "DICT_4X4_100",
    "DICT_5X5_100",
    "DICT_6X6_250",
    "DICT_APRILTAG_36h11",
)

# Set8 printed markers from disrupt-ctrl: nominal 150 mm printed at 144 mm (measured),
# nominal 60 mm for IDs 2-5 (editable per marker in the UI).
# Workcell of 2026-11-29: ID 6 (144 mm) on the floor, ID 1 (144 mm) on the table, IDs 0 and 30-34 = the
# 40 mm stickers on the top of the wooden box rim (config/workcell_markers.json has their measured poses).
DEFAULT_MARKER_SIZES_MM: dict[int, float] = {
    0: 40.0,
    30: 40.0,
    31: 40.0,
    32: 40.0,
    33: 40.0,
    34: 40.0,
    1: 144.0,
    6: 144.0,
    7: 144.0,
    2: 60.0,
    3: 60.0,
    4: 60.0,
    5: 60.0,
}
FALLBACK_MARKER_SIZE_MM = 144.0


def default_size_mm(marker_id: int) -> float:
    return DEFAULT_MARKER_SIZES_MM.get(int(marker_id), FALLBACK_MARKER_SIZE_MM)


# ------------------------------------------------------------------ intrinsics


@dataclass
class CameraIntrinsics:
    K: np.ndarray
    dist: np.ndarray
    width: int
    height: int
    source: str = "approx"


def load_intrinsics_yaml(path: str | Path) -> CameraIntrinsics:
    p = Path(path)
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    K = np.array(d["camera_matrix"]["data"], dtype=np.float64).reshape(3, 3)
    dist = np.array(d["distortion_coefficients"]["data"], dtype=np.float64).ravel()
    return CameraIntrinsics(K=K, dist=dist, width=int(d["image_width"]), height=int(d["image_height"]), source=p.name)


def scale_intrinsics(intr: CameraIntrinsics, width: int, height: int) -> CameraIntrinsics:
    if (intr.width, intr.height) == (width, height):
        return intr
    sx = width / float(intr.width)
    sy = height / float(intr.height)
    K = intr.K.copy()
    K[0, 0] *= sx
    K[0, 2] *= sx
    K[1, 1] *= sy
    K[1, 2] *= sy
    return CameraIntrinsics(
        K=K,
        dist=intr.dist.copy(),
        width=width,
        height=height,
        source=f"{intr.source} (scaled {intr.width}x{intr.height}->{width}x{height})",
    )


def approx_intrinsics(width: int, height: int, hfov_deg: float = 68.0) -> CameraIntrinsics:
    f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    K = np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return CameraIntrinsics(K=K, dist=np.zeros(5, dtype=np.float64), width=width, height=height, source="approx")


# ------------------------------------------------------------------ SE(3) helpers


def T_from(R: np.ndarray, t: Any) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64)
    T[:3, 3] = np.asarray(t, dtype=np.float64).ravel()
    return T


def T_from_rvec(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
    return T_from(R, tvec)


def inv_T(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    return T_from(R.T, -R.T @ t)


def rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (float(np.trace(Ra.T @ Rb)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def mean_pose(Ts: list[np.ndarray]) -> np.ndarray:
    if len(Ts) == 1:
        return Ts[0].copy()
    t = np.mean([T[:3, 3] for T in Ts], axis=0)
    U, _, Vt = np.linalg.svd(np.sum([T[:3, :3] for T in Ts], axis=0))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return T_from(R, t)


def camera_angles_from_R(R_cur_ref: np.ndarray) -> tuple[float, float, float]:
    """Decompose R_cur_ref = R_y(pan_right) @ R_x(tilt_up) @ R_z(roll_cw) into degrees.

    Returns (pan_right_deg, tilt_up_deg, roll_cw_deg):
      - pan_right_deg > 0: turn camera RIGHT
      - tilt_up_deg   > 0: tilt camera UP
      - roll_cw_deg   > 0: roll camera CLOCKWISE (right side down, looking from behind camera)
    """
    R = np.asarray(R_cur_ref, dtype=np.float64)
    tilt_up = math.degrees(math.asin(max(-1.0, min(1.0, -float(R[1, 2])))))
    pan_right = math.degrees(math.atan2(float(R[0, 2]), float(R[2, 2])))
    roll_cw = math.degrees(math.atan2(float(R[1, 0]), float(R[1, 1])))
    return pan_right, tilt_up, roll_cw


def R_from_camera_angles(pan_right_deg: float, tilt_up_deg: float, roll_cw_deg: float) -> np.ndarray:
    """Inverse of camera_angles_from_R: R_y(pan_right) @ R_x(tilt_up) @ R_z(roll_cw)."""
    a = math.radians(pan_right_deg)
    b = math.radians(tilt_up_deg)
    g = math.radians(roll_cw_deg)
    Ry = np.array([[math.cos(a), 0.0, math.sin(a)], [0.0, 1.0, 0.0], [-math.sin(a), 0.0, math.cos(a)]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(b), -math.sin(b)], [0.0, math.sin(b), math.cos(b)]])
    Rz = np.array([[math.cos(g), -math.sin(g), 0.0], [math.sin(g), math.cos(g), 0.0], [0.0, 0.0, 1.0]])
    return Ry @ Rx @ Rz


# ------------------------------------------------------------------ ArUco detection & PnP


def make_detector(dictionary_name: str = DEFAULT_DICT) -> cv2.aruco.ArucoDetector:
    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 5
    return cv2.aruco.ArucoDetector(aruco_dict, params)


def detect_markers(detector: cv2.aruco.ArucoDetector, image_bgr_or_gray: np.ndarray) -> dict[int, np.ndarray]:
    if image_bgr_or_gray.ndim == 3:
        gray = cv2.cvtColor(image_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_bgr_or_gray
    corners, ids, _ = detector.detectMarkers(gray)
    out: dict[int, np.ndarray] = {}
    if ids is not None:
        for c, mid in zip(corners, ids.ravel()):
            out.setdefault(int(mid), c.reshape(4, 2).astype(np.float64))
    return out


def marker_square_points(size_m: float) -> np.ndarray:
    h = float(size_m) / 2.0
    return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]], dtype=np.float64)


def _pick_ippe_candidate(
    rvecs: list[np.ndarray],
    tvecs: list[np.ndarray],
    errs: np.ndarray,
    prior_T: np.ndarray | None,
) -> int:
    err_arr = np.ravel(errs)
    order = np.argsort(err_arr)
    if len(order) == 1 or prior_T is None or err_arr[order[1]] > 2.5 * err_arr[order[0]] + 0.5:
        return int(order[0])
    angles = [rot_angle_deg(cv2.Rodrigues(np.asarray(r, dtype=np.float64))[0], prior_T[:3, :3]) for r in rvecs]
    return int(np.argmin(angles))


def solve_single_marker(
    corners_px: np.ndarray,
    size_mm: float,
    intr: CameraIntrinsics,
    prior_T: np.ndarray | None = None,
) -> tuple[np.ndarray, float] | None:
    """Estimate T_cam_marker and reprojection RMS (px) for one square ArUco marker."""
    if size_mm <= 0:
        return None
    obj = marker_square_points(size_mm / 1000.0)
    img = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, img, intr.K, intr.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if n == 0:
        return None
    k = _pick_ippe_candidate(list(rvecs), list(tvecs), errs, prior_T)
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, intr.K, intr.dist, rvecs[k], tvecs[k])
    if float(tvec[2, 0]) <= 0.0:
        return None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, intr.K, intr.dist)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(4, 2) - img) ** 2, axis=1))))
    return T_from_rvec(rvec, tvec), rms


# ------------------------------------------------------------------ Presets


@dataclass
class SavedMarker:
    id: int
    size_mm: float
    corners_px: np.ndarray          # (4, 2) float64
    T_cam_marker: np.ndarray        # (4, 4) float64

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": int(self.id),
            "size_mm": round(float(self.size_mm), 3),
            "corners_px": np.round(self.corners_px, 2).tolist(),
            "T_cam_marker": np.round(self.T_cam_marker, 6).tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SavedMarker:
        return cls(
            id=int(d["id"]),
            size_mm=float(d["size_mm"]),
            corners_px=np.asarray(d["corners_px"], dtype=np.float64).reshape(4, 2),
            T_cam_marker=np.asarray(d["T_cam_marker"], dtype=np.float64).reshape(4, 4),
        )


@dataclass
class CameraPreset:
    name: str
    dictionary: str
    image_size: tuple[int, int]                 # (width, height)
    markers: dict[int, SavedMarker]
    created_utc: str = ""
    intrinsics_source: str = ""
    ghost_image: str = ""                       # optional filename relative to preset file dir

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dictionary": self.dictionary,
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "created_utc": self.created_utc,
            "intrinsics_source": self.intrinsics_source,
            "ghost_image": self.ghost_image,
            "markers": [self.markers[k].to_dict() for k in sorted(self.markers)],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CameraPreset:
        markers = {int(m["id"]): SavedMarker.from_dict(m) for m in d["markers"]}
        w, h = d["image_size"]
        return cls(
            name=str(d["name"]),
            dictionary=str(d.get("dictionary", DEFAULT_DICT)),
            image_size=(int(w), int(h)),
            markers=markers,
            created_utc=str(d.get("created_utc", "")),
            intrinsics_source=str(d.get("intrinsics_source", "")),
            ghost_image=str(d.get("ghost_image", "")),
        )


def build_preset_from_samples(
    name: str,
    dictionary: str,
    selected_sizes_mm: dict[int, float],
    corner_samples: list[dict[int, np.ndarray]],
    intr: CameraIntrinsics,
    ghost_image: str = "",
) -> CameraPreset:
    """Average marker corners and PnP poses across multiple sampled frames to build a preset."""
    if not name.strip():
        raise ValueError("Preset name cannot be empty")
    if not selected_sizes_mm:
        raise ValueError("Select at least one ArUco marker before recording")

    saved: dict[int, SavedMarker] = {}
    for mid, size_mm in sorted(selected_sizes_mm.items()):
        c_list = [sample[mid] for sample in corner_samples if mid in sample]
        if not c_list:
            continue
        Ts: list[np.ndarray] = []
        prev_T: np.ndarray | None = None
        for c in c_list:
            res = solve_single_marker(c, size_mm, intr, prior_T=prev_T)
            if res is not None:
                prev_T = res[0]
                Ts.append(res[0])
        if not Ts:
            continue
        mean_corners = np.mean(c_list, axis=0)
        saved[int(mid)] = SavedMarker(
            id=int(mid),
            size_mm=float(size_mm),
            corners_px=mean_corners,
            T_cam_marker=mean_pose(Ts),
        )

    if not saved:
        raise ValueError("None of the selected markers were detected in the recorded frames")

    return CameraPreset(
        name=name.strip(),
        dictionary=dictionary,
        image_size=(intr.width, intr.height),
        markers=saved,
        created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        intrinsics_source=intr.source,
        ghost_image=ghost_image,
    )


def load_presets(path: str | Path) -> dict[str, CameraPreset]:
    p = Path(path)
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    items = raw.get("presets", raw) if isinstance(raw, dict) else raw
    out: dict[str, CameraPreset] = {}
    if isinstance(items, dict):
        for name, d in items.items():
            d2 = dict(d)
            d2.setdefault("name", name)
            preset = CameraPreset.from_dict(d2)
            out[preset.name] = preset
    elif isinstance(items, list):
        for d in items:
            preset = CameraPreset.from_dict(d)
            out[preset.name] = preset
    return out


def save_presets(path: str | Path, presets: dict[str, CameraPreset]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "presets": {name: presets[name].to_dict() for name in sorted(presets)},
    }
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ Alignment computation


@dataclass
class AlignmentTolerances:
    pos_cm: float = 2.5         # total 3D position error or per-axis threshold
    ang_deg: float = 2.0        # total rotation error threshold
    corner_px: float = 18.0     # mean corner pixel error (at 1080p equivalent)


@dataclass
class AlignmentStatus:
    preset_name: str
    visible_ids: list[int]
    missing_ids: list[int]
    target_boxes_px: dict[int, np.ndarray]      # scaled to current frame size
    per_marker_px: dict[int, float] = field(default_factory=dict)
    corner_err_px: float = math.inf
    # Move commands in current camera frame (how the user should move the camera):
    move_right_cm: float = 0.0                  # >0 move RIGHT, <0 move LEFT
    move_down_cm: float = 0.0                   # >0 move DOWN,  <0 move UP
    move_closer_cm: float = 0.0                 # >0 move CLOSER, <0 move BACK
    pan_right_deg: float = 0.0                  # >0 turn RIGHT, <0 turn LEFT
    tilt_up_deg: float = 0.0                    # >0 tilt UP,    <0 tilt DOWN
    roll_cw_deg: float = 0.0                    # >0 roll CW,    <0 roll CCW
    pos_err_cm: float = math.inf
    rot_err_deg: float = math.inf
    aligned: bool = False
    pose_valid: bool = False
    T_cur_ref: np.ndarray | None = None
    marker_Ts: dict[int, np.ndarray] = field(default_factory=dict)


def scaled_target_boxes(preset: CameraPreset, width: int, height: int) -> dict[int, np.ndarray]:
    sx = width / float(preset.image_size[0])
    sy = height / float(preset.image_size[1])
    out: dict[int, np.ndarray] = {}
    for mid, m in preset.markers.items():
        c = m.corners_px.copy()
        c[:, 0] *= sx
        c[:, 1] *= sy
        out[mid] = c
    return out


def compute_alignment(
    preset: CameraPreset,
    live_corners: dict[int, np.ndarray],
    intr: CameraIntrinsics,
    tolerances: AlignmentTolerances | None = None,
    prev_marker_Ts: dict[int, np.ndarray] | None = None,
) -> AlignmentStatus:
    """Compare live marker detections against a saved preset and return move guidance."""
    tol = tolerances or AlignmentTolerances()
    target_boxes = scaled_target_boxes(preset, intr.width, intr.height)
    visible_ids = [mid for mid in sorted(preset.markers) if mid in live_corners]
    missing_ids = [mid for mid in sorted(preset.markers) if mid not in live_corners]

    status = AlignmentStatus(
        preset_name=preset.name,
        visible_ids=visible_ids,
        missing_ids=missing_ids,
        target_boxes_px=target_boxes,
    )
    if not visible_ids:
        return status

    # 2D pixel corner error
    all_corner_errs: list[float] = []
    for mid in visible_ids:
        diffs = np.linalg.norm(live_corners[mid] - target_boxes[mid], axis=1)
        status.per_marker_px[mid] = float(np.mean(diffs))
        all_corner_errs.extend(diffs.tolist())
    status.corner_err_px = float(np.mean(all_corner_errs))

    # Solve per-marker single poses (for temporal tracking and single-marker mode)
    per_marker_T_cur_ref: list[np.ndarray] = []
    for mid in visible_ids:
        saved_m = preset.markers[mid]
        prior = (prev_marker_Ts or {}).get(mid, saved_m.T_cam_marker)
        res = solve_single_marker(live_corners[mid], saved_m.size_mm, intr, prior_T=prior)
        if res is not None:
            T_cur_m, _ = res
            status.marker_Ts[mid] = T_cur_m
            per_marker_T_cur_ref.append(T_cur_m @ inv_T(saved_m.T_cam_marker))

    T_cur_ref: np.ndarray | None = None
    if len(visible_ids) >= 2:
        # Joint multi-marker PnP directly in the saved reference camera frame C_ref
        obj_pts = []
        img_pts = []
        for mid in visible_ids:
            saved_m = preset.markers[mid]
            sq = marker_square_points(saved_m.size_mm / 1000.0)
            R_ref_m = saved_m.T_cam_marker[:3, :3]
            t_ref_m = saved_m.T_cam_marker[:3, 3]
            pts_in_ref = (sq @ R_ref_m.T) + t_ref_m
            obj_pts.append(pts_in_ref)
            img_pts.append(live_corners[mid])
        obj_all = np.vstack(obj_pts).astype(np.float64)
        img_all = np.vstack(img_pts).astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj_all, img_all, intr.K, intr.dist, flags=cv2.SOLVEPNP_SQPNP)
        if ok:
            rvec, tvec = cv2.solvePnPRefineLM(obj_all, img_all, intr.K, intr.dist, rvec, tvec)
            T_cand = T_from_rvec(rvec, tvec)
            # Sanity check: markers must remain in front of live camera
            pts_live = (obj_all @ T_cand[:3, :3].T) + T_cand[:3, 3]
            if np.all(pts_live[:, 2] > 0.05):
                T_cur_ref = T_cand

    if T_cur_ref is None and per_marker_T_cur_ref:
        T_cur_ref = mean_pose(per_marker_T_cur_ref)

    if T_cur_ref is None:
        return status

    t_cm = T_cur_ref[:3, 3] * 100.0
    pan_r, tilt_u, roll_cw = camera_angles_from_R(T_cur_ref[:3, :3])
    pos_err_cm = float(np.linalg.norm(t_cm))
    rot_err_deg = rot_angle_deg(T_cur_ref[:3, :3], np.eye(3))

    # Scale pixel tolerance linearly with image width relative to 1920px
    px_tol_scaled = tol.corner_px * (intr.width / 1920.0)
    aligned = (pos_err_cm <= tol.pos_cm) and (rot_err_deg <= tol.ang_deg) and (status.corner_err_px <= px_tol_scaled)

    status.move_right_cm = float(t_cm[0])
    status.move_down_cm = float(t_cm[1])
    status.move_closer_cm = float(t_cm[2])
    status.pan_right_deg = float(pan_r)
    status.tilt_up_deg = float(tilt_u)
    status.roll_cw_deg = float(roll_cw)
    status.pos_err_cm = pos_err_cm
    status.rot_err_deg = rot_err_deg
    status.aligned = aligned
    status.pose_valid = True
    status.T_cur_ref = T_cur_ref
    return status


# ------------------------------------------------------------------ Hit testing & HUD drawing


def marker_at_point(corners_map: dict[int, np.ndarray], x: float, y: float, pad_px: float = 12.0) -> int | None:
    """Return marker ID whose polygon (with optional padding) contains image pixel (x, y)."""
    pt = (float(x), float(y))
    best_id: int | None = None
    best_dist = -1e9
    for mid, c in corners_map.items():
        poly = c.astype(np.float32).reshape(-1, 1, 2)
        d = float(cv2.pointPolygonTest(poly, pt, True))
        if d >= -pad_px and d > best_dist:
            best_dist = d
            best_id = mid
    return best_id


def _draw_dashed_poly(
    img: np.ndarray,
    pts: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 3,
    dash_px: int = 14,
) -> None:
    n = len(pts)
    for i in range(n):
        p0 = pts[i].astype(np.float64)
        p1 = pts[(i + 1) % n].astype(np.float64)
        length = float(np.linalg.norm(p1 - p0))
        if length < 1.0:
            continue
        direction = (p1 - p0) / length
        pos = 0.0
        draw = True
        while pos < length:
            nxt = min(length, pos + dash_px)
            if draw:
                a = tuple(np.round(p0 + direction * pos).astype(int))
                b = tuple(np.round(p0 + direction * nxt).astype(int))
                cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
            pos = nxt
            draw = not draw


def _draw_corner_brackets(
    img: np.ndarray,
    pts: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 4,
    frac: float = 0.22,
) -> None:
    n = len(pts)
    for i in range(n):
        p = pts[i]
        p_prev = pts[(i - 1) % n]
        p_next = pts[(i + 1) % n]
        a = tuple(np.round(p + (p_prev - p) * frac).astype(int))
        b = tuple(np.round(p + (p_next - p) * frac).astype(int))
        c = tuple(np.round(p).astype(int))
        cv2.line(img, c, a, color, thickness, cv2.LINE_AA)
        cv2.line(img, c, b, color, thickness, cv2.LINE_AA)


def format_axis_cue(value: float, pos_label: str, neg_label: str, unit: str, deadband: float) -> tuple[str, bool]:
    if abs(value) <= deadband:
        return f"OK ({value:+.1f}{unit})", True
    if value > 0:
        return f"{pos_label} {abs(value):.1f} {unit}", False
    return f"{neg_label} {abs(value):.1f} {unit}", False


def draw_record_overlay(
    frame_bgr: np.ndarray,
    detected: dict[int, np.ndarray],
    selected_ids: set[int],
    sizes_mm: dict[int, float],
    recording_progress: tuple[int, int] | None = None,
) -> np.ndarray:
    """Draw detected ArUco markers and selection states for Record/Setup mode."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    scale = max(0.55, w / 1280.0)
    thick = max(2, int(round(2.5 * scale)))

    for mid, c in sorted(detected.items()):
        pts = np.round(c).astype(np.int32)
        is_sel = mid in selected_ids
        color = (60, 230, 80) if is_sel else (0, 195, 255)
        cv2.polylines(out, [pts], True, color, thick + (1 if is_sel else 0), cv2.LINE_AA)
        # Highlight top-left corner so orientation is clear
        cv2.circle(out, tuple(pts[0]), max(5, int(6 * scale)), (255, 100, 255), -1, cv2.LINE_AA)
        sz = sizes_mm.get(mid, default_size_mm(mid))
        tag = f"ID {mid} ({sz:.0f}mm)" + (" [SELECTED]" if is_sel else " [click]")
        org = (int(pts[:, 0].min()), max(int(26 * scale), int(pts[:, 1].min()) - 10))
        _put_badge(out, tag, org, color, scale * 0.72)

    # Top helper bar
    bar_h = int(46 * scale)
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (24, 26, 32), -1)
    cv2.addWeighted(overlay, 0.78, out, 0.22, 0.0, out)
    if recording_progress is not None:
        cur, total = recording_progress
        msg = f"RECORDING POSITION... ({cur}/{total} frames) - HOLD CAMERA STILL"
        col = (60, 230, 255)
    else:
        msg = f"RECORD MODE  |  Detected: {len(detected)}   Selected: {len(selected_ids)}   (Click markers in video to toggle)"
        col = (235, 240, 245)
    cv2.putText(out, msg, (int(16 * scale), int(30 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.68 * scale, col, max(1, int(2 * scale)), cv2.LINE_AA)
    return out


def draw_align_overlay(
    frame_bgr: np.ndarray,
    detected: dict[int, np.ndarray],
    status: AlignmentStatus,
    tolerances: AlignmentTolerances | None = None,
    ghost_bgr: np.ndarray | None = None,
    ghost_alpha: float = 0.0,
) -> np.ndarray:
    """Draw target boxes, live boxes, directional arrows, and a large alignment HUD."""
    tol = tolerances or AlignmentTolerances()
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    if ghost_bgr is not None and ghost_alpha > 0.01:
        g = ghost_bgr if ghost_bgr.shape[:2] == (h, w) else cv2.resize(ghost_bgr, (w, h))
        cv2.addWeighted(g, float(ghost_alpha), out, 1.0 - float(ghost_alpha), 0.0, out)

    scale = max(0.55, w / 1280.0)
    thick = max(2, int(round(2.5 * scale)))

    # 1. Draw target boxes for every marker in the preset
    px_tol_scaled = tol.corner_px * (w / 1920.0)
    for mid, tgt in sorted(status.target_boxes_px.items()):
        m_aligned = mid in status.per_marker_px and status.per_marker_px[mid] <= px_tol_scaled
        tgt_color = (50, 235, 80) if (status.aligned or m_aligned) else (255, 225, 40)
        _draw_dashed_poly(out, tgt, tgt_color, thickness=thick, dash_px=int(14 * scale))
        _draw_corner_brackets(out, tgt, tgt_color, thickness=thick + 2)
        tc = np.mean(tgt, axis=0)
        cx, cy = int(round(tc[0])), int(round(tc[1]))
        r = int(10 * scale)
        cv2.line(out, (cx - r, cy), (cx + r, cy), tgt_color, max(1, thick - 1), cv2.LINE_AA)
        cv2.line(out, (cx, cy - r), (cx, cy + r), tgt_color, max(1, thick - 1), cv2.LINE_AA)
        org = (int(tgt[:, 0].min()), max(int(96 * scale), int(tgt[:, 1].min()) - 10))
        _put_badge(out, f"TARGET ID {mid}", org, tgt_color, scale * 0.65)

    # 2. Draw live markers + guide arrows to target boxes
    for mid, c in sorted(detected.items()):
        pts = np.round(c).astype(np.int32)
        if mid in status.target_boxes_px:
            m_ok = status.per_marker_px.get(mid, 999.0) <= px_tol_scaled
            live_col = (50, 240, 90) if (status.aligned or m_ok) else (50, 120, 255)
            cv2.polylines(out, [pts], True, live_col, thick, cv2.LINE_AA)
            tgt = status.target_boxes_px[mid]
            # Thin corner match lines
            for k in range(4):
                p_live = tuple(np.round(c[k]).astype(int))
                p_tgt = tuple(np.round(tgt[k]).astype(int))
                cv2.line(out, p_live, p_tgt, (180, 180, 255), max(1, int(scale)), cv2.LINE_AA)
            # Centre arrow from live to target
            lc = tuple(np.round(np.mean(c, axis=0)).astype(int))
            tc = tuple(np.round(np.mean(tgt, axis=0)).astype(int))
            if np.hypot(tc[0] - lc[0], tc[1] - lc[1]) > 8.0:
                cv2.arrowedLine(out, lc, tc, (60, 180, 255), thick + 1, cv2.LINE_AA, tipLength=0.22)
        else:
            # Non-preset marker visible in scene
            cv2.polylines(out, [pts], True, (130, 130, 130), max(1, thick - 1), cv2.LINE_AA)

    # 3. Top HUD banner
    bar_h = int(112 * scale)
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (20, 22, 28), -1)
    cv2.addWeighted(overlay, 0.82, out, 0.18, 0.0, out)

    font = cv2.FONT_HERSHEY_SIMPLEX
    if not status.pose_valid:
        pill_col = (60, 70, 235)
        pill_txt = f"ALIGN [{status.preset_name}] : MARKER NOT IN VIEW"
        sub_txt = f"Aim camera so marker(s) {status.missing_ids} enter the cyan TARGET box(es)."
        cv2.putText(out, pill_txt, (int(16 * scale), int(40 * scale)), font, 0.92 * scale, pill_col, max(2, int(2.5 * scale)), cv2.LINE_AA)
        cv2.putText(out, sub_txt, (int(16 * scale), int(84 * scale)), font, 0.65 * scale, (220, 225, 230), max(1, int(2 * scale)), cv2.LINE_AA)
        return out

    if status.aligned:
        head_col = (65, 240, 95)
        head_txt = f"ALIGNED  [{status.preset_name}]   pos {status.pos_err_cm:.1f} cm  |  ang {status.rot_err_deg:.1f} deg  |  box {status.corner_err_px:.1f} px"
    else:
        head_col = (50, 195, 255)
        head_txt = f"ADJUST CAMERA  [{status.preset_name}]   pos {status.pos_err_cm:.1f} cm  |  ang {status.rot_err_deg:.1f} deg  |  box {status.corner_err_px:.1f} px"
    cv2.putText(out, head_txt, (int(16 * scale), int(34 * scale)), font, 0.78 * scale, head_col, max(2, int(2.2 * scale)), cv2.LINE_AA)

    # Line 2: primary translation guidance (LEFT/RIGHT, CLOSER/BACK, UP/DOWN)
    axis_dead = max(0.8, tol.pos_cm * 0.5)
    lr_txt, lr_ok = format_axis_cue(status.move_right_cm, "RIGHT >>", "<< LEFT", "cm", axis_dead)
    fb_txt, fb_ok = format_axis_cue(status.move_closer_cm, "CLOSER ^", "BACK v", "cm", axis_dead)
    ud_txt, ud_ok = format_axis_cue(status.move_down_cm, "DOWN v", "UP ^", "cm", axis_dead)

    x_cursor = int(16 * scale)
    y_line2 = int(72 * scale)
    for label, txt, ok in [("L/R:", lr_txt, lr_ok), ("DIST:", fb_txt, fb_ok), ("H:", ud_txt, ud_ok)]:
        col = (70, 235, 100) if ok else (60, 185, 255)
        piece = f"{label} {txt}    "
        cv2.putText(out, piece, (x_cursor, y_line2), font, 0.72 * scale, col, max(2, int(2.0 * scale)), cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(piece, font, 0.72 * scale, max(2, int(2.0 * scale)))
        x_cursor += tw

    # Line 3: rotation guidance (PAN, TILT, ROLL)
    ang_dead = max(0.6, tol.ang_deg * 0.5)
    pan_txt, pan_ok = format_axis_cue(status.pan_right_deg, "RIGHT", "LEFT", "deg", ang_dead)
    tilt_txt, tilt_ok = format_axis_cue(status.tilt_up_deg, "UP", "DOWN", "deg", ang_dead)
    roll_txt, roll_ok = format_axis_cue(status.roll_cw_deg, "CW", "CCW", "deg", ang_dead)
    x_cursor = int(16 * scale)
    y_line3 = int(102 * scale)
    for label, txt, ok in [("PAN:", pan_txt, pan_ok), ("TILT:", tilt_txt, tilt_ok), ("ROLL:", roll_txt, roll_ok)]:
        col = (70, 235, 100) if ok else (210, 220, 235)
        piece = f"{label} {txt}    "
        cv2.putText(out, piece, (x_cursor, y_line3), font, 0.56 * scale, col, max(1, int(1.6 * scale)), cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(piece, font, 0.56 * scale, max(1, int(1.6 * scale)))
        x_cursor += tw

    return out


def _put_badge(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    color: tuple[int, int, int],
    font_scale: float,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    thick = max(1, int(round(font_scale * 2.2)))
    (tw, th), bl = cv2.getTextSize(text, font, font_scale, thick)
    x, y = org
    pad = 4
    x = max(4, min(img.shape[1] - tw - 8, x))
    y = max(th + 6, min(img.shape[0] - 6, y))
    cv2.rectangle(img, (x - pad, y - th - pad), (x + tw + pad, y + bl + pad), (20, 22, 28), -1)
    cv2.putText(img, text, (x, y), font, font_scale, color, thick, cv2.LINE_AA)
