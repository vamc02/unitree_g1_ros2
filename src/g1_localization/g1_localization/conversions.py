"""4x4 matrices <-> ROS messages, and sensor_msgs/Image -> numpy without cv_bridge.

cv_bridge is avoided on purpose: it links the system OpenCV 4.5, while the marker code needs
cv2.aruco.ArucoDetector (OpenCV >= 4.7, installed with pip in the image).
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from geometry_msgs.msg import Pose, Transform
from sensor_msgs.msg import CameraInfo, Image

from .markers.common import Intrinsics


def quat_from_R(R: np.ndarray) -> tuple[float, float, float, float]:
    """Rotation matrix -> quaternion (x, y, z, w), w >= 0."""
    m = np.asarray(R, float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    q /= np.linalg.norm(q)
    if q[3] < 0:
        q = -q
    return tuple(float(v) for v in q)


def R_from_quat(x: float, y: float, z: float, w: float) -> np.ndarray:
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_pose(T: np.ndarray) -> Pose:
    p = Pose()
    p.position.x, p.position.y, p.position.z = (float(v) for v in T[:3, 3])
    (p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w) = quat_from_R(T[:3, :3])
    return p


def pose_to_matrix(p: Pose) -> np.ndarray:
    T = np.eye(4)
    o = p.orientation
    T[:3, :3] = R_from_quat(o.x, o.y, o.z, o.w)
    T[:3, 3] = [p.position.x, p.position.y, p.position.z]
    return T


def matrix_to_transform(T: np.ndarray) -> Transform:
    t = Transform()
    t.translation.x, t.translation.y, t.translation.z = (float(v) for v in T[:3, 3])
    (t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w) = quat_from_R(T[:3, :3])
    return t


def transform_to_matrix(t: Transform) -> np.ndarray:
    T = np.eye(4)
    r = t.rotation
    T[:3, :3] = R_from_quat(r.x, r.y, r.z, r.w)
    T[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
    return T


_CHANNELS = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4, "mono8": 1}


def image_to_bgr(msg: Image) -> np.ndarray:
    """sensor_msgs/Image (8-bit colour or mono) -> BGR uint8 array."""
    ch = _CHANNELS.get(msg.encoding)
    if ch is None:
        raise ValueError(f"unsupported image encoding {msg.encoding!r} (need one of {sorted(_CHANNELS)})")
    a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * ch]
    a = a.reshape(msg.height, msg.width, ch) if ch > 1 else a.reshape(msg.height, msg.width)
    if msg.encoding == "rgb8":
        return cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    if msg.encoding == "bgra8":
        return cv2.cvtColor(a, cv2.COLOR_BGRA2BGR)
    if msg.encoding == "rgba8":
        return cv2.cvtColor(a, cv2.COLOR_RGBA2BGR)
    if msg.encoding == "mono8":
        return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    return a.copy()


def bgr_to_image(img: np.ndarray, header) -> Image:
    m = Image()
    m.header = header
    m.height, m.width = img.shape[:2]
    m.encoding = "bgr8"
    m.step = m.width * 3
    m.data = np.ascontiguousarray(img, np.uint8).tobytes()
    return m


def intrinsics_from_camera_info(msg: CameraInfo) -> Intrinsics:
    if msg.distortion_model not in ("", "plumb_bob", "rational_polynomial"):
        raise ValueError(f"distortion model {msg.distortion_model!r} is not supported by OpenCV solvePnP")
    K = np.array(msg.k, float).reshape(3, 3)
    D = np.array(msg.d, float) if len(msg.d) else np.zeros(5)
    return Intrinsics(K, D, int(msg.width), int(msg.height))
