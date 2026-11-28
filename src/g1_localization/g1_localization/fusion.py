"""Marker fixes + odometry -> the table->odom correction (no ROS in here, so it can be unit tested).

Between marker sightings the robot moves by its own odometry (odom -> pelvis). Odometry drifts, so each
time the head camera sees the table markers we know where the camera really is in the table frame and
can work out the table -> odom transform that makes the odometry agree with it:

    T_table_odom = T_table_camera (markers) @ inv(T_odom_camera (odometry + URDF + joint angles))

T_table_odom changes only as fast as the odometry drifts, so it is smoothed and outliers (a wrong marker
pose, a glitch) are rejected. If several fixes in a row all disagree with the current estimate, the robot
really was moved (or its odometry was reset) and the estimate jumps to the new value.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .markers.common import T_from, rot_angle_deg


@dataclass
class FixResult:
    accepted: bool
    reason: str           # "first", "blended", "outlier", "jump"
    d_m: float = 0.0      # distance of this fix from the previous estimate
    d_deg: float = 0.0


def blend(T_a: np.ndarray, T_b: np.ndarray, alpha: float) -> np.ndarray:
    """Move T_a toward T_b by fraction alpha (translation lerp, rotation along the geodesic)."""
    t = (1 - alpha) * T_a[:3, 3] + alpha * T_b[:3, 3]
    R_delta = T_a[:3, :3].T @ T_b[:3, :3]
    rvec = cv2.Rodrigues(R_delta)[0] * alpha
    R = T_a[:3, :3] @ cv2.Rodrigues(rvec)[0]
    return T_from(R, t)


class TableOdomEstimator:
    def __init__(self, alpha: float = 0.3, max_jump_m: float = 0.10, max_jump_deg: float = 10.0,
                 jump_after: int = 5) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha, self.max_jump_m, self.max_jump_deg, self.jump_after = alpha, max_jump_m, max_jump_deg, jump_after
        self.T: np.ndarray | None = None
        self.n_outliers = 0                # consecutive
        self.n_accepted = 0
        self.n_rejected = 0

    def update(self, T_meas: np.ndarray) -> FixResult:
        if self.T is None:
            self.T = T_meas.copy()
            self.n_accepted += 1
            return FixResult(True, "first")
        d = float(np.linalg.norm(T_meas[:3, 3] - self.T[:3, 3]))
        a = rot_angle_deg(T_meas[:3, :3], self.T[:3, :3])
        if d > self.max_jump_m or a > self.max_jump_deg:
            self.n_outliers += 1
            if self.n_outliers < self.jump_after:
                self.n_rejected += 1
                return FixResult(False, "outlier", d, a)
            self.T = T_meas.copy()            # it keeps disagreeing -> the robot/odom really moved
            self.n_outliers = 0
            self.n_accepted += 1
            return FixResult(True, "jump", d, a)
        self.n_outliers = 0
        self.T = blend(self.T, T_meas, self.alpha)
        self.n_accepted += 1
        return FixResult(True, "blended", d, a)

    def reset(self) -> None:
        self.T = None
        self.n_outliers = self.n_accepted = self.n_rejected = 0
