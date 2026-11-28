"""Shared helpers: dictionaries, intrinsics I/O, camera opening and 4x4 transforms."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

# Tracking markers (table + robot) and the intrinsics ChArUco board use DIFFERENT dictionaries,
# so the calibration board can never be mistaken for a table/robot marker.
TRACK_DICT = "DICT_4X4_50"
CALIB_DICT = "DICT_5X5_100"

# Intrinsics ChArUco board (fits A4 landscape): 7 x 5 squares, 36 mm squares, 27 mm markers.
CALIB_SQUARES = (7, 5)
CALIB_SQUARE_M = 0.036
CALIB_MARKER_M = 0.027


def aruco_dict(name: str):
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def calib_board(square_m: float = CALIB_SQUARE_M) -> cv2.aruco.CharucoBoard:
    marker_m = CALIB_MARKER_M * square_m / CALIB_SQUARE_M
    return cv2.aruco.CharucoBoard(CALIB_SQUARES, square_m, marker_m, aruco_dict(CALIB_DICT))


def marker_detector(dictionary: str = TRACK_DICT) -> cv2.aruco.ArucoDetector:
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX   # sub-pixel corners -> better pose
    p.cornerRefinementWinSize = 5
    return cv2.aruco.ArucoDetector(aruco_dict(dictionary), p)


# ---------------------------------------------------------------- intrinsics (ROS camera_info YAML)

@dataclass
class Intrinsics:
    K: np.ndarray
    dist: np.ndarray
    width: int
    height: int


def load_intrinsics(path: str | Path) -> Intrinsics:
    d = yaml.safe_load(Path(path).read_text())
    K = np.array(d["camera_matrix"]["data"], float).reshape(3, 3)
    dist = np.array(d["distortion_coefficients"]["data"], float)
    return Intrinsics(K, dist, int(d["image_width"]), int(d["image_height"]))


def save_intrinsics(path: str | Path, K: np.ndarray, dist: np.ndarray, size: tuple[int, int],
                    rms: float, n_views: int, name: str = "webcam") -> None:
    def fmt(a):
        return "[" + ", ".join(f"{v:.6f}" for v in np.ravel(a)) + "]"

    P = np.hstack([K, np.zeros((3, 1))])
    Path(path).write_text(
        f"# Intrinsic calibration: {n_views} views, RMS reprojection error {rms:.3f} px\n"
        f"image_width: {size[0]}\nimage_height: {size[1]}\ncamera_name: {name}\n"
        f"camera_matrix:\n  rows: 3\n  cols: 3\n  data: {fmt(K)}\n"
        f"distortion_model: plumb_bob\n"
        f"distortion_coefficients:\n  rows: 1\n  cols: {np.size(dist)}\n  data: {fmt(dist)}\n"
        f"rectification_matrix:\n  rows: 3\n  cols: 3\n  data: {fmt(np.eye(3))}\n"
        f"projection_matrix:\n  rows: 3\n  cols: 4\n  data: {fmt(P)}\n")


# ---------------------------------------------------------------- camera

def open_camera(device: str, width: int, height: int, autofocus_off: bool = True) -> cv2.VideoCapture:
    """device: an index ("0") or a path ("/dev/video4")."""
    dev = int(device) if str(device).isdigit() else device
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # needed for 720p/1080p at 30 fps
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)                             # always the newest frame
    if autofocus_off:
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)                          # focus change = intrinsics change
    if not cap.isOpened():
        raise RuntimeError(f"cannot open camera {device} (wrong index, or another program uses it?)")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (w, h) != (width, height):
        raise RuntimeError(f"camera gives {w}x{h}, asked for {width}x{height}")
    return cap


# ---------------------------------------------------------------- transforms

def T_from(R: np.ndarray, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.ravel(t)
    return T


def T_from_rvec(rvec, tvec) -> np.ndarray:
    return T_from(cv2.Rodrigues(np.asarray(rvec, float))[0], tvec)


def rvec_tvec(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return cv2.Rodrigues(T[:3, :3])[0], T[:3, 3].reshape(3, 1).copy()


def inv(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return T_from(R.T, -R.T @ t)


def rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def rpy_deg(R: np.ndarray) -> tuple[float, float, float]:
    """Roll, pitch, yaw (ROS convention, R = Rz(yaw) Ry(pitch) Rx(roll)) in degrees."""
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    roll = math.atan2(R[2, 1], R[2, 2])
    yaw = math.atan2(R[1, 0], R[0, 0])
    return tuple(math.degrees(a) for a in (roll, pitch, yaw))


def R_from_rpy_deg(roll: float, pitch: float, yaw: float) -> np.ndarray:
    r, p, y = (math.radians(a) for a in (roll, pitch, yaw))
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def mean_pose(Ts: list[np.ndarray]) -> np.ndarray:
    """Average of nearby poses: mean translation, rotation = closest rotation to the mean matrix."""
    t = np.mean([T[:3, 3] for T in Ts], axis=0)
    U, _, Vt = np.linalg.svd(np.sum([T[:3, :3] for T in Ts], axis=0))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return T_from(R, t)
