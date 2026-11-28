"""Mask -> corners -> pose, without the model (no torch, no weights)."""

import cv2
import numpy as np

from g1_object_detection.geometry import fit_quad, polygon_mask, polygon_pose, quad_pose


def test_quad_pose_axis_aligned():
    pose = quad_pose([[100, 100], [500, 100], [500, 200], [100, 200]])
    assert pose["center"] == [300.0, 150.0]
    assert pose["length"] == 400.0 and pose["width"] == 100.0
    assert pose["angle_deg"] == 0.0 and pose["grasp_deg"] == 90.0


def test_quad_pose_corner_order_does_not_matter():
    a = quad_pose([[100, 100], [500, 100], [500, 200], [100, 200]])
    b = quad_pose([[500, 200], [100, 100], [100, 200], [500, 100]])
    assert a["angle_deg"] == b["angle_deg"] and a["length"] == b["length"]


def test_angle_is_counter_clockwise_on_screen():
    # long axis rising to the right on screen (image y points down) -> positive angle
    rect = cv2.boxPoints(((300, 300), (400, 100), -30.0))
    assert abs(quad_pose(rect)["angle_deg"] - 30.0) < 0.5


def test_fit_quad_recovers_a_trapezoid():
    corners = np.array([[200, 100], [600, 120], [700, 400], [120, 380]], float)
    quad = fit_quad(polygon_mask((480, 800), corners))
    assert quad is not None and len(quad) == 4
    for c in corners:                                   # every true corner has a fitted corner within 3 px
        assert min(np.linalg.norm(np.array(q) - c) for q in quad) < 3.0


def test_fit_quad_empty_mask():
    assert fit_quad(np.zeros((50, 50), bool)) is None


def test_polygon_pose_vertical():
    pose = polygon_pose(np.array([[100, 100], [150, 100], [150, 400], [100, 400]], float))
    assert pose["angle_deg"] == 90.0 and pose["length"] == 300.0 and pose["width"] == 50.0
