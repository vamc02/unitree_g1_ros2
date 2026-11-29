"""The wooden box from the ArUco stickers on its rim.

The box can be moved; the stickers on top of its timber rim move with it. layout.yaml lists them in the
`box:` section, in the BOX frame, so a camera that sees some of them gives the box pose and, with the box
size, its boundary (the opening and the outer outline). No ROS in this file.

Box frame: origin = centre of the frame top (top of the timber walls), z up out of the box, x along the
long side, y along the short side. This is the frame of /object_detector/box_pose, except that here the
markers fix which edge is x and which way it points.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .common import TRACK_DICT, Intrinsics
from .layout import Layout, flat_corners
from .pose import Detection, PoseResult, solve_table


@dataclass
class BoxModel:
    dictionary: str
    outer: tuple[float, float]              # outer size along box x, y (m)
    opening: tuple[float, float]            # clear opening along box x, y (m)
    height: float                           # frame top above what the box stands on (m)
    markers: dict[int, np.ndarray] = field(default_factory=dict)   # id -> 4x3 corners (m, box frame)
    names: dict[int, str] = field(default_factory=dict)

    def as_layout(self) -> Layout:
        """The rim markers as one rigid board, for solve_table()."""
        return Layout(self.dictionary, 0.0, 0.0, table=self.markers, table_names=self.names)


def load_box(path: str | Path) -> BoxModel:
    """Read the `box:` section of layout.yaml. Raises KeyError if the file has none."""
    d = yaml.safe_load(Path(path).read_text())
    b = d["box"]
    box = BoxModel(d.get("dictionary", TRACK_DICT),
                   (b["outer_mm"][0] / 1000, b["outer_mm"][1] / 1000),
                   (b["opening_mm"][0] / 1000, b["opening_mm"][1] / 1000),
                   float(b.get("height_mm", 0.0)) / 1000)
    static = {int(m["id"]) for m in d.get("table", {}).get("markers", [])}
    for m in b["markers"]:
        mid = int(m["id"])
        if mid in box.markers:
            raise ValueError(f"box marker id {mid} listed twice")
        if mid in static:
            raise ValueError(f"marker id {mid} is listed under table and under box: it cannot be fixed to both")
        c = m["centre_mm"]
        z = (c[2] if len(c) > 2 else 0.0) / 1000          # rim stickers lie on the frame top: z = 0
        box.markers[mid] = flat_corners([c[0] / 1000, c[1] / 1000, z], float(m.get("yaw_deg", 0.0)),
                                        m["size_mm"] / 1000)
        box.names[mid] = m.get("name", f"B{mid}")
    if not box.markers:
        raise ValueError("box section has no markers")
    return box


def solve_box(det: Detection, box: BoxModel, intr: Intrinsics, prev: np.ndarray | None = None,
              min_markers: int = 2) -> PoseResult | None:
    """Box pose in the camera frame (x_cam = T @ x_box) from the rim markers in `det`.

    One 40 mm sticker alone gives the position well but its tilt can flip, so by default at least two are
    required; with min_markers=1, `prev` (the last pose) picks between the two single-marker solutions.
    """
    used = [i for i in det.corners if i in box.markers]
    if len(used) < max(1, min_markers):
        return None
    return solve_table(det, box.as_layout(), intr, prev)


def _rect(hx: float, hy: float, z: float = 0.0) -> np.ndarray:
    return np.array([[-hx, -hy, z], [hx, -hy, z], [hx, hy, z], [-hx, hy, z]])


def opening_corners(box: BoxModel) -> np.ndarray:
    """4x3, box frame: the clear opening at the frame top, counter-clockwise seen from above, from (-x, -y)."""
    return _rect(box.opening[0] / 2, box.opening[1] / 2)


def outer_corners(box: BoxModel) -> np.ndarray:
    """4x3, box frame: the outer outline at the frame top, same order as opening_corners()."""
    return _rect(box.outer[0] / 2, box.outer[1] / 2)


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


def tilt_deg(T: np.ndarray) -> float:
    """Angle between the box's z axis and the frame's z axis."""
    return math.degrees(math.acos(max(-1.0, min(1.0, float(T[2, 2])))))


def level(T: np.ndarray) -> np.ndarray:
    """Same origin, rotation replaced by the pure yaw closest to it (the box stands on a level table)."""
    yaw = math.atan2(T[1, 0] - T[0, 1], T[0, 0] + T[1, 1])
    c, s = math.cos(yaw), math.sin(yaw)
    out = np.eye(4)
    out[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    out[:3, 3] = T[:3, 3]
    return out


def yaw_deg(T: np.ndarray) -> float:
    return math.degrees(math.atan2(T[1, 0], T[0, 0]))
