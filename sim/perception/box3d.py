"""3D box from one slot detection: the slot's 4 image corners + the known box size -> pose (PnP) -> wireframe.

The slot model returns the opening (inner rim of the walls). That is a flat 52.5 x 50.5 cm rectangle, so
its 4 corners fix the box pose for a pinhole camera. Sub-millisecond per focal length, no extra model.

    box = box_from_slot(quad, image.shape, focal=None)   # quad: 4 x 2 pixels, any order
    box["corners"]   8 x 2 pixels: outer box, 4 bottom corners then the 4 top ones above them
    box["rim"]       4 x 2 pixels: the opening as re-projected from the pose
    box["rvec"], box["tvec"]  pose of the box in the camera (OpenCV), origin = centre of the opening at rim height
    box["focal"], box["reproj_px"]

focal=None: the focal length is not known (phone videos), so a few values are tried and the one whose
re-projected rectangle fits the 4 corners best is kept. Pass the real one (e.g. RealSense fx) when known.
The opening is nearly square, so the pose is only defined up to 90 degree turns about the vertical.
Only valid for the short box (52.5 x 50.5 cm opening).
"""
from __future__ import annotations

import cv2
import numpy as np

OPENING = (0.525, 0.505)   # inner opening [m]
WALL = 0.05
HEIGHT = 0.13              # rim above the ground: 12 cm cavity + 1 cm base board
FOCAL_FRACTIONS = (0.38, 0.5, 0.65, 0.8, 0.95, 1.15, 1.4)   # x image width, tried when focal is None
EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))


def _rect(hx: float, hy: float, z: float) -> np.ndarray:
    return np.array([[-hx, -hy, z], [hx, -hy, z], [hx, hy, z], [-hx, hy, z]], float)


RIM = _rect(OPENING[0] / 2, OPENING[1] / 2, 0.0)
OUTER = np.vstack([_rect(OPENING[0] / 2 + WALL, OPENING[1] / 2 + WALL, -HEIGHT),
                   _rect(OPENING[0] / 2 + WALL, OPENING[1] / 2 + WALL, 0.0)])


def _solve(quad: np.ndarray, K: np.ndarray):
    """Best pose over the corner orderings: (reprojection error [px], rvec, tvec) or None."""
    best = None
    for q0 in (quad, quad[::-1]):
        for s in range(4):
            q = np.ascontiguousarray(np.roll(q0, s, axis=0))
            try:
                n, rvs, tvs, errs = cv2.solvePnPGeneric(RIM, q, K, None, flags=cv2.SOLVEPNP_IPPE)
            except cv2.error:
                continue
            for rv, tv, e in zip(rvs, tvs, np.ravel(errs)):
                R = cv2.Rodrigues(rv)[0]
                if tv[2, 0] <= 0 or (-R.T @ tv)[2, 0] <= 0:   # box in front of the camera, camera above the rim
                    continue
                if best is None or e < best[0]:
                    best = (float(e), rv, tv)
    return best


def box_from_slot(quad, shape, focal: float | None = None) -> dict | None:
    quad = np.asarray(quad, float).reshape(4, 2)
    h, w = shape[:2]
    best = None
    for f in ([focal] if focal else [w * k for k in FOCAL_FRACTIONS]):
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
        r = _solve(quad, K)
        if r is not None and (best is None or r[0] < best[0]):
            best = (*r, f, K)
    if best is None:
        return None
    err, rv, tv, f, K = best
    corners = cv2.projectPoints(OUTER, rv, tv, K, None)[0].reshape(-1, 2)
    rim = cv2.projectPoints(RIM, rv, tv, K, None)[0].reshape(-1, 2)
    return {"corners": corners.round(1).tolist(), "rim": rim.round(1).tolist(),
            "rvec": np.ravel(rv).round(5).tolist(), "tvec": np.ravel(tv).round(4).tolist(),
            "focal": round(float(f), 1), "reproj_px": round(err, 2)}


def draw_box(img: np.ndarray, box: dict, colour=(0, 255, 255), thickness: int = 2) -> None:
    c = np.asarray(box["corners"]).astype(int)
    for a, b in EDGES:
        cv2.line(img, tuple(int(v) for v in c[a]), tuple(int(v) for v in c[b]), colour, thickness, cv2.LINE_AA)
