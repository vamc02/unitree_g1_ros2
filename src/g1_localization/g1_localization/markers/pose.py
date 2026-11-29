"""Pose solving: table (all table markers as one rigid board) and robot chest marker(s)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .common import Intrinsics, T_from_rvec, inv, mean_pose, rot_angle_deg, rvec_tvec
from .layout import Layout, square_object_points


@dataclass
class Detection:
    corners: dict[int, np.ndarray]          # id -> 4x2 image corners


def detect(detector: cv2.aruco.ArucoDetector, gray: np.ndarray) -> Detection:
    corners, ids, _ = detector.detectMarkers(gray)
    out = {}
    if ids is not None:
        for c, i in zip(corners, ids.ravel()):
            out.setdefault(int(i), c.reshape(4, 2).astype(np.float64))   # ignore duplicate ids
    return Detection(out)


@dataclass
class PoseResult:
    T_cam_obj: np.ndarray                   # x_cam = T @ x_obj
    rms_px: float
    used: list[int]
    per_marker_px: dict[int, float] = field(default_factory=dict)


def _pick(rvecs, tvecs, errs, prev: np.ndarray | None) -> int:
    """IPPE gives two candidate poses for a planar target. Take the clearly better one, else the one
    closest to the previous pose (avoids the classic single-marker 'flip')."""
    errs = np.ravel(errs)
    order = np.argsort(errs)
    if len(order) == 1 or prev is None or errs[order[1]] > 2.0 * errs[order[0]] + 0.3:
        return int(order[0])
    angles = [rot_angle_deg(cv2.Rodrigues(r)[0], prev[:3, :3]) for r in rvecs]
    return int(np.argmin(angles))


def _reproj(obj, img, rvec, tvec, intr: Intrinsics) -> np.ndarray:
    p, _ = cv2.projectPoints(obj, rvec, tvec, intr.K, intr.dist)
    return np.linalg.norm(p.reshape(-1, 2) - img, axis=1)


def solve_table(det: Detection, lay: Layout, intr: Intrinsics,
                prev: np.ndarray | None = None) -> PoseResult | None:
    used = sorted(i for i in det.corners if i in lay.table)
    if not used:
        return None
    obj = np.vstack([lay.table[i] for i in used]).astype(np.float64)
    img = np.vstack([det.corners[i] for i in used])

    if len(used) == 1:
        # IPPE fails for a plane far from the origin (marker 6 lies at z -0.556 m, 0.8 m out: 85 px instead of
        # 0.3 px on the robot, 2026-11-29), so solve about the marker's own centre and shift back:
        # R (X - c) + t' = R X + (t' - R c).
        c = obj.mean(axis=0)
        n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj - c, img, intr.K, intr.dist, flags=cv2.SOLVEPNP_IPPE)
        if n == 0:
            return None
        tvecs = [t - cv2.Rodrigues(r)[0] @ c.reshape(3, 1) for r, t in zip(rvecs, tvecs)]
        k = _pick(rvecs, tvecs, errs, prev)
        rvec, tvec = rvecs[k], tvecs[k]
    else:
        ok, rvec, tvec = cv2.solvePnP(obj, img, intr.K, intr.dist, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, intr.K, intr.dist, rvec, tvec)
    if tvec[2, 0] <= 0:
        return None
    e = _reproj(obj, img, rvec, tvec, intr)
    per = {i: float(np.sqrt(np.mean(e[4 * k:4 * k + 4] ** 2))) for k, i in enumerate(used)}
    return PoseResult(T_from_rvec(rvec, tvec), float(np.sqrt(np.mean(e ** 2))), used, per)


def solve_marker(corners: np.ndarray, size: float, intr: Intrinsics,
                 prev: np.ndarray | None = None) -> PoseResult | None:
    """Pose of one square marker (its own frame: centre, x right, y up, z toward the camera)."""
    obj = square_object_points(size)
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, corners, intr.K, intr.dist,
                                                flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if n == 0:
        return None
    k = _pick(rvecs, tvecs, errs, prev)
    rvec, tvec = cv2.solvePnPRefineLM(obj, corners, intr.K, intr.dist, rvecs[k], tvecs[k])
    e = _reproj(obj, corners, rvec, tvec, intr)
    return PoseResult(T_from_rvec(rvec, tvec), float(np.sqrt(np.mean(e ** 2))), [])


class StaticPoseFilter:
    """The table does not move, so average its pose over many frames (noise drops ~1/sqrt(N)).

    A frame that disagrees with the average is ignored; if `reset_after` frames in a row disagree,
    the camera (or table) was moved and the average restarts from the new pose.
    """

    def __init__(self, n: int = 90, jump_m: float = 0.01, jump_deg: float = 1.0, reset_after: int = 20):
        self.buf: deque[np.ndarray] = deque(maxlen=n)
        self.jump_m, self.jump_deg, self.reset_after = jump_m, jump_deg, reset_after
        self.bad = 0
        self.locked = False
        self.avg: np.ndarray | None = None
        self.moved = False                  # True for one update after a reset

    def update(self, T: np.ndarray) -> np.ndarray:
        self.moved = False
        if self.locked and self.avg is not None:
            return self.avg
        if self.avg is not None:
            d = np.linalg.norm(T[:3, 3] - self.avg[:3, 3])
            a = rot_angle_deg(T[:3, :3], self.avg[:3, :3])
            if d > self.jump_m or a > self.jump_deg:
                self.bad += 1
                if self.bad < self.reset_after:
                    return self.avg
                self.buf.clear()
                self.moved = True
        self.bad = 0
        self.buf.append(T)
        self.avg = mean_pose(list(self.buf))
        return self.avg

    def reset(self) -> None:
        self.buf.clear()
        self.avg, self.bad, self.locked = None, 0, False


def table_T_torso(T_cam_table: np.ndarray, T_cam_marker: np.ndarray, T_marker_torso: np.ndarray) -> np.ndarray:
    return inv(T_cam_table) @ T_cam_marker @ T_marker_torso


__all__ = ["Detection", "PoseResult", "StaticPoseFilter", "detect", "solve_marker", "solve_table",
           "table_T_torso", "rvec_tvec"]
