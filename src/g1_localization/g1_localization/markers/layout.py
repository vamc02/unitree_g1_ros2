"""Where the markers are: reads layout.yaml and turns tape measurements into 3D marker corners.

Table frame (all table markers are given in it):
    origin = top-front-left corner of the LEFT wooden frame
    X      = to the right, along the front top edge
    Y      = to the back (toward the robot), along the LEFT edge
    Z      = up
So the table's left edge is the segment (0,0,0) -> (0,depth,0).

Corner order is OpenCV's: top-left, top-right, bottom-right, bottom-left of the marker as printed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import yaml

from .common import R_from_rpy_deg, T_from, TRACK_DICT

# Chest-marker frame (OpenCV convention): x = right as you look at it, y = up, z = out of the marker
# (toward the camera). Robot torso frame (ROS/Unitree): x = forward, y = robot's left, z = up.
# For an upright marker facing straight forward: torso x = marker z, torso y = marker x, torso z = marker y.
R_MARKER_TORSO = np.array([[0.0, 1.0, 0.0],
                           [0.0, 0.0, 1.0],
                           [1.0, 0.0, 0.0]])


def front_corners(left: float, y: float, top: float, s: float) -> np.ndarray:
    """Upright marker on a vertical face that looks toward the camera (-Y).

    left: X of the marker's left black edge, y: Y of the marker surface, top: Z of its top black edge.
    """
    return np.array([[left, y, top], [left + s, y, top], [left + s, y, top - s], [left, y, top - s]])


def top_corners(left: float, front: float, z: float, s: float) -> np.ndarray:
    """Marker lying flat on the table top, its printed 'up' side pointing to the back (+Y)."""
    return np.array([[left, front + s, z], [left + s, front + s, z], [left + s, front, z], [left, front, z]])


def flat_corners(centre, yaw_deg: float, s: float) -> np.ndarray:
    """Marker lying flat (facing up) anywhere: centre (x, y, z) and the direction of its printed 'up' side,
    yaw_deg counter-clockwise from +Y seen from above (0 = up side toward +Y, as top_corners)."""
    h = s / 2
    c, sn = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    sq = np.array([[-h, h], [h, h], [h, -h], [-h, -h]])
    xy = sq @ np.array([[c, sn], [-sn, c]])
    return np.column_stack([xy + np.asarray(centre[:2], float), np.full(4, float(centre[2]))])


@dataclass
class RobotMarker:
    id: int
    name: str
    size: float                   # m
    T_marker_torso: np.ndarray    # 4x4, torso frame expressed in the marker frame


# camera_link (RealSense / ROS body frame: x forward, y left, z up) -> optical frame
# (OpenCV: x right, y down, z forward). Columns = optical axes written in camera_link axes.
R_LINK_OPTICAL = np.array([[0.0, 0.0, 1.0],
                           [-1.0, 0.0, 0.0],
                           [0.0, -1.0, 0.0]])


def head_camera_T(d: dict) -> np.ndarray:
    """torso_link -> head colour camera optical frame, from the URDF mount + colour-sensor offset."""
    rpy = [math.degrees(a) for a in d.get("torso_to_camera_link_rpy_rad", [0.0, 0.8307767239493009, 0.0])]
    T_torso_link = T_from(R_from_rpy_deg(*rpy), d.get("torso_to_camera_link_xyz_m", [0.0576235, 0.01753, 0.41987]))
    T_link_color = T_from(R_LINK_OPTICAL, d.get("link_to_color_xyz_m", [0.0, 0.015, 0.0]))
    return T_torso_link @ T_link_color


@dataclass
class Layout:
    dictionary: str
    table_width: float            # m
    table_depth: float            # m
    table: dict[int, np.ndarray] = field(default_factory=dict)   # id -> 4x3 corners (m, table frame)
    table_names: dict[int, str] = field(default_factory=dict)
    robot: dict[int, RobotMarker] = field(default_factory=dict)
    table_cams: dict[int, list[str]] = field(default_factory=dict)  # id -> cameras that use it
    T_torso_headcam: np.ndarray | None = None                       # 4x4, optical frame in torso

    def for_camera(self, camera: str) -> "Layout":
        """Only the table markers this camera should use (e.g. the tripod ignores the flat H markers
        it sees almost edge-on)."""
        keep = [i for i in self.table if camera in self.table_cams[i]]
        return replace(self, table={i: self.table[i] for i in keep},
                       table_names={i: self.table_names[i] for i in keep})


def load_layout(path: str | Path) -> Layout:
    d = yaml.safe_load(Path(path).read_text())
    t = d["table"]
    lay = Layout(d.get("dictionary", TRACK_DICT), t["width_mm"] / 1000, t["depth_mm"] / 1000)

    for m in t["markers"]:
        mid, s = int(m["id"]), m["size_mm"] / 1000
        if mid in lay.table:
            raise ValueError(f"table marker id {mid} listed twice")
        face = m.get("face", "front")
        if face == "front":
            c = front_corners(m["left_mm"] / 1000, m.get("y_mm", 0.0) / 1000, m["top_mm"] / 1000, s)
        elif face == "top":
            c = top_corners(m["left_mm"] / 1000, m["front_mm"] / 1000, m.get("z_mm", 0.0) / 1000, s)
        elif face == "flat":
            c = flat_corners([v / 1000 for v in m["centre_mm"]], float(m.get("yaw_deg", 0.0)), s)
        else:
            raise ValueError(f"marker {mid}: face must be 'front', 'top' or 'flat', not {face!r}")
        lay.table[mid] = c
        lay.table_names[mid] = m.get("name", f"T{mid}")
        lay.table_cams[mid] = list(m.get("cameras", ["tripod", "head"]))

    for m in d.get("robot", {}).get("markers", []):
        mid = int(m["id"])
        if mid in lay.table or mid in lay.robot:
            raise ValueError(f"robot marker id {mid} is already used")
        R = R_MARKER_TORSO @ R_from_rpy_deg(*m.get("tilt_rpy_deg", [0, 0, 0]))
        d_torso = np.array(m.get("torso_from_marker_mm", [0, 0, 0]), float) / 1000
        T = T_from(R, R @ d_torso)                # offset is given in torso axes
        lay.robot[mid] = RobotMarker(mid, m.get("name", f"R{mid}"), m["size_mm"] / 1000, T)

    if "head_camera" in d:
        lay.T_torso_headcam = head_camera_T(d["head_camera"] or {})
    return lay


def square_object_points(s: float) -> np.ndarray:
    """Single-marker corners in its own frame (what SOLVEPNP_IPPE_SQUARE expects)."""
    h = s / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)
