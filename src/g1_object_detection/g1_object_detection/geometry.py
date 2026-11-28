"""Mask -> 4 corners and in-image pose. The batt and the slot opening are flat rectangles seen in perspective,
so the segmentation mask is reduced to 4 corners and a long axis. numpy + OpenCV only (no ROS, no torch).

Pose dict (image pixels):
    center     (cx, cy)
    length     long side, width = short side
    angle_deg  direction of the LONG axis from the image +x axis, positive = counter-clockwise on screen,
               range (-90, 90]. 0 = lies left-right, 90 = up-down.
    grasp_deg  the direction across the long axis (angle_deg +/- 90)
    corners    the 4 corners; "axis" = the centre line joining the midpoints of the two short sides

These are angles IN THE IMAGE. For the angle on the table, project the corners with TF / the table plane.
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def polygon_mask(shape, poly: np.ndarray) -> np.ndarray:
    """(N, 2) outline in pixels -> HxW bool mask."""
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.asarray(poly).astype(np.int32)], 1)
    return m > 0


def fit_quad(mask: np.ndarray) -> list[list[float]] | None:
    """Fit a 4-corner polygon to a mask (convex hull simplified until 4 corners remain)."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    quad = None
    for eps in np.linspace(0.005, 0.15, 60):
        q = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
        if len(q) == 4:
            quad = q.reshape(4, 2)
            break
        if len(q) < 4:
            break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(hull))
    return np.asarray(quad, float).round(1).tolist()


def _fold(angle_deg: float) -> tuple[float, float]:
    """A line has no direction: fold to (-90, 90]. Returns (angle, grasp angle)."""
    a = (angle_deg + 90) % 180 - 90
    if a == -90:
        a = 90.0
    return a, (a + 90 if a <= 0 else a - 90)


def quad_pose(corners) -> dict:
    """4 corners of a rectangle seen in perspective (any order) -> pose dict.

    The box IS the 4 corners (a trapezoid under perspective), not a right-angled box around them.
    """
    q = np.asarray(corners, np.float64).reshape(4, 2)
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]      # in order around the outline
    e = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    s = 1 if e[0] + e[2] >= e[1] + e[3] else 0                         # index of one short side
    a0, a1 = (q[s] + q[(s + 1) % 4]) / 2, (q[(s + 2) % 4] + q[(s + 3) % 4]) / 2
    d = a1 - a0
    ang, grasp = _fold(math.degrees(math.atan2(-d[1], d[0])))          # image y points down
    return {"center": [round(float(c[0]), 1), round(float(c[1]), 1)],
            "length": round(float(np.linalg.norm(d)), 1),
            "width": round(float((e[s] + e[(s + 2) % 4]) / 2), 1),
            "angle_deg": round(ang, 1), "grasp_deg": round(grasp, 1),
            "axis": [a0.round(1).tolist(), a1.round(1).tolist()],
            "corners": q.round(1).tolist()}


def polygon_pose(poly: np.ndarray) -> dict:
    """Fallback when no quad fits: minimum-area rotated rectangle around the outline."""
    rect = cv2.minAreaRect(np.asarray(poly, np.float32))
    (cx, cy), (w, h), _ = rect
    corners = cv2.boxPoints(rect)
    e1, e2 = corners[1] - corners[0], corners[2] - corners[1]
    long_edge = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
    ang, grasp = _fold(math.degrees(math.atan2(-long_edge[1], long_edge[0])))
    return {"center": [round(float(cx), 1), round(float(cy), 1)],
            "length": round(float(max(w, h)), 1), "width": round(float(min(w, h)), 1),
            "angle_deg": round(ang, 1), "grasp_deg": round(grasp, 1),
            "corners": corners.round(1).tolist()}
