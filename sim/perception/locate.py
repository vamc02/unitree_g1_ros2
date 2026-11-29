"""Image -> position geometry for the G1 batt station: ArUco markers on the box, the wide webcam and the
robot's head camera. Plain numpy + OpenCV (cv2.aruco), no Isaac and no torch at import time, so this
module runs both in .venv-perception (OpenCV 5.1) and inside the Isaac Sim python (OpenCV 4.14).

Frames (all metres, right-handed, z up)
    world  z up, robot starts near the origin facing +x, box length along y (isaac/scene.py, sim/config.py)
    box    origin = centre of the box's top (frame top, 0.83 m), axes parallel to world.
           world = box + BOX_IN_WORLD (the box is not rotated in the sim)
    camera OpenCV optical frame: x right, y down, z forward. T_a_b maps b-coordinates into a (p_a = T_a_b p_b).

Markers (DICT_4X4_50, the team's tracking dictionary in unitree_g1_ros2 g1_localization/markers/common.py)
    id 0  "box"        200 mm on a 267 mm white plate fixed to the box's near face (faces the robot, -x), plate
                       top flush with the frame top, hanging down over the support; marker centre 135 mm below
                       the frame top, 3 mm proud of the timber
    id 1  "floor"      300 mm on a 400 mm plate flat on the floor, centre at world (-0.05, 0), 0.215 m in front
                       of the box's near face, printed top towards the box. Needed
                       because the head camera (47.6 deg down) only sees the box marker in the last ~0.9 m.
    rim stickers       six 40 mm markers (black square, measured on the real box) on 50 mm white stickers, flat
                       on the top of the 50 mm spruce rim, 1 mm above it. Corner stickers have their centre
                       25 mm in from both outer faces, the two mid stickers 25 mm in from the outer face of
                       the near / far wall at y = 0. Seen from the robot (it faces +x, +y is its left);
                       yaw 0 = printed top towards +x (away from the robot):
                           sim id   real id   place         box frame x, y [m]     yaw
                           32       32        near-right    -0.2875, -0.2775         0 deg
                           31       31        near-mid      -0.2875,  0              0 deg
                           30       30        near-left     -0.2875, +0.2775       180 deg
                            2        0        far-right     +0.2875, -0.2775         0 deg
                           34       34        far-mid       +0.2875,  0            180 deg
                           33       33        far-left      +0.2875, +0.2775        90 deg
                       The real far-right sticker is ID 0. In the sim ID 0 is the 200 mm face marker, so
                       sim ID 2 stands in for it (until 2026-11-29 sim ID 2 was a 37 mm stand-in at the
                       near-right corner; that corner is now ID 32). RIM_IDS holds the six sim ids. The
                       stickers are not covered by wool inside the slot, but a batt lying on the rim or
                       carried over the box covers them.

Calls
    camera_pose(bgr, cam)                -> T_box_cam from any visible markers
    locate_batt(bgr, cam, detections)    -> batt centre / yaw / height in box + world frame (webcam)
    locate_robot(bgr)                    -> head camera -> torso_link / pelvis pose in world (x, y, yaw)

CLI (one-shot, JSON on stdout):
    .venv-perception\\Scripts\\python -m perception.locate batt  IMG [--cam webcam]
    <isaac python> -m perception.locate robot IMG [IMG ...]        # no detector needed for this one
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# ------------------------------------------------------------------ frames and fixed geometry

BOX_IN_WORLD = np.array([0.44, 0.0, 0.83])        # isaac/scene.py Cfg: box_x, 0, rim_z
BOX_OUTER = (0.625, 0.605)                        # outer x, y of the frame (opening 0.525 x 0.505 + 2 x 5 cm)
BATT_SIZE = (0.52, 0.50, 0.12)
BATT_ON_RIM_Z = 0.0025 + BATT_SIZE[2] / 2          # batt centre height above the frame top when lying on it
ARUCO_DICT = "DICT_4X4_50"


def T_from(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.ravel(t)
    return T


def inv(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return T_from(R.T, -R.T @ t)


def Rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def R_rpy(roll, pitch, yaw):  # radians, URDF / ROS convention R = Rz Ry Rx
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch),
                              math.cos(yaw), math.sin(yaw))
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz_ = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz_ @ Ry @ Rx


def rpy_deg(R) -> tuple[float, float, float]:
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    return math.degrees(math.atan2(R[2, 1], R[2, 2])), math.degrees(pitch), math.degrees(math.atan2(R[1, 0], R[0, 0]))


@dataclass
class Marker:
    id: int
    name: str
    size: float                  # black square edge [m]
    plate: float                 # white plate edge [m] (marker + quiet zone), for the scene
    corners: np.ndarray          # 4x3, box frame, OpenCV order: printed TL, TR, BR, BL


def _upright_on_near_face(x, zc, s):     # faces -x; seen from the robot, printed right = -y
    h = s / 2
    return np.array([[x, h, zc + h], [x, -h, zc + h], [x, -h, zc - h], [x, h, zc - h]])


def _flat_on_floor(xc, yc, z, s, yaw_deg: float = 0.0):   # lying flat; yaw_deg=0: printed top towards +x (the box)
    h = s / 2
    P = np.array([[h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0], [-h, h, 0.0]]) @ Rz(yaw_deg).T
    return P + np.array([xc, yc, z])


# White quiet zone of one marker module (size / 6) on each side: with a narrower margin the detector
# latched onto the white plate's outline against the dark brick floor (13 % too large, 150 mm errors).
MARKERS = {
    0: Marker(0, "box", 0.200, 0.267, _upright_on_near_face(-BOX_OUTER[0] / 2 - 0.003, -0.135, 0.200)),
    1: Marker(1, "floor", 0.300, 0.400, _flat_on_floor(-0.05 - BOX_IN_WORLD[0], 0.0, 0.001 - BOX_IN_WORLD[2], 0.300)),
}

# Rim stickers (see the module docstring). sim id: (name, x, y in the box frame, yaw deg).
RIM_SIZE, RIM_PLATE, RIM_INSET = 0.040, 0.050, 0.025
_RIM_X, _RIM_Y = BOX_OUTER[0] / 2 - RIM_INSET, BOX_OUTER[1] / 2 - RIM_INSET
RIM_LAYOUT = {
    32: ("rim_near_right", -_RIM_X, -_RIM_Y, 0.0),
    31: ("rim_near_mid", -_RIM_X, 0.0, 0.0),
    30: ("rim_near_left", -_RIM_X, _RIM_Y, 180.0),
    2: ("rim_far_right", _RIM_X, -_RIM_Y, 0.0),          # real ID 0 (sim ID 0 is the face marker)
    34: ("rim_far_mid", _RIM_X, 0.0, 180.0),
    33: ("rim_far_left", _RIM_X, _RIM_Y, 90.0),
}
RIM_IDS = frozenset(RIM_LAYOUT)
for _i, (_n, _x, _y, _yaw) in RIM_LAYOUT.items():
    MARKERS[_i] = Marker(_i, _n, RIM_SIZE, RIM_PLATE, _flat_on_floor(_x, _y, 0.001, RIM_SIZE, yaw_deg=_yaw))

# ------------------------------------------------------------------ cameras


@dataclass
class Camera:
    K: np.ndarray
    size: tuple                                   # (width, height) px
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))

    @property
    def hfov_deg(self):
        return math.degrees(2 * math.atan(self.size[0] / 2 / self.K[0, 0]))


def pinhole(hfov_deg: float, w: int, h: int) -> Camera:
    """Square pixels, principal point at the image centre: what isaac/scene.add_camera renders."""
    f = w / 2 / math.tan(math.radians(hfov_deg) / 2)
    return Camera(np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]]), (w, h))


def look_at_cv(eye, target, up=(0, 0, 1)) -> np.ndarray:
    """T_world_cam (OpenCV optical frame) for a camera at eye looking at target."""
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    return T_from(np.stack([x, np.cross(z, x), z], 1), eye)


# Wide webcam on a 2.4 m stand to the robot's right of the approach, seeing the box and the floor from
# x = -2.6 m to the box. The batt is only ~300 px wide in it, so the detector runs on a crop (locate_batt).
WEBCAM = dict(eye=(-1.8, -2.2, 2.4), target=(-1.0, 0.0, 0.5), hfov_deg=75.0, res=(1920, 1080))
WEBCAM_CAM = pinhole(WEBCAM["hfov_deg"], *WEBCAM["res"])
T_WORLD_WEBCAM = look_at_cv(WEBCAM["eye"], WEBCAM["target"])

# Head camera: RealSense D435i colour stream. Mount = d435_joint of the repo URDF
# (assets/g1_inspire_dfq/g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf; the team's ROS URDF has z 0.41987),
# plus the colour sensor 15 mm to the left of camera_link (team layout.yaml link_to_color_xyz_m).
HEAD_LINK = "torso_link"
D435_XYZ = (0.0576235, 0.01753, 0.42987)
D435_RPY = (0.0, 0.8307767239493009, 0.0)                    # 47.6 deg pitched down
R_LINK_OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
T_TORSO_HEADCAM = T_from(R_rpy(*D435_RPY), D435_XYZ) @ T_from(R_LINK_OPTICAL, [0.0, 0.015, 0.0])
HEAD_CAM = pinhole(69.4, 1280, 720)                           # D435 colour HFOV 69.4 deg (same FOV at 1080p)
T_PELVIS_TORSO = T_from(np.eye(3), (-0.0039635, 0.0, 0.044))  # waist joints at zero
PELVIS_Z = 0.78                                               # standing pelvis height assumed for the tests


def T_world_pelvis(x, y, yaw_deg, z=PELVIS_Z) -> np.ndarray:
    return T_from(Rz(yaw_deg), (x, y, z))


def T_world_headcam(x, y, yaw_deg, z=PELVIS_Z) -> np.ndarray:
    """Head colour camera (OpenCV frame) in world for an upright robot with the pelvis at (x, y, z)."""
    return T_world_pelvis(x, y, yaw_deg, z) @ T_PELVIS_TORSO @ T_TORSO_HEADCAM


def box_to_world(p) -> np.ndarray:
    return np.asarray(p, float) + BOX_IN_WORLD


# ------------------------------------------------------------------ markers -> camera pose


def _detector():
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ARUCO_DICT))
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.cornerRefinementWinSize = 5
    return cv2.aruco.ArucoDetector(d, p)


_DET = None


def detect_markers(bgr, min_edge_px: float = 18.0) -> dict[int, np.ndarray]:
    """id -> 4x2 image corners (TL, TR, BR, BL) for the known markers in the image."""
    global _DET
    _DET = _DET or _detector()
    gray = bgr if bgr.ndim == 2 else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = _DET.detectMarkers(gray)
    out = {}
    if ids is not None:
        for c, i in zip(corners, ids.ravel()):
            if int(i) in MARKERS:
                pts = c.reshape(4, 2).astype(np.float64)
                if min(np.linalg.norm(pts[(k + 1) % 4] - pts[k]) for k in range(4)) >= min_edge_px:
                    out[int(i)] = pts
    return out


@dataclass
class CamPose:
    T_box_cam: np.ndarray
    ids: list
    reproj_px: float
    corners: dict

    @property
    def T_world_cam(self):
        return T_from(np.eye(3), BOX_IN_WORLD) @ self.T_box_cam


def _reproj(obj, img, rvec, tvec, cam):
    p, _ = cv2.projectPoints(obj, rvec, tvec, cam.K, cam.dist)
    return float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - img) ** 2, 1))))


def camera_pose(bgr_or_corners, cam: Camera, down_in_cam=None, ids=None) -> CamPose | None:
    """Camera pose in the box frame from the visible markers (all corners in one PnP).

    down_in_cam: expected direction of world -z in the camera frame (unit 3-vector). With a single
    marker, IPPE gives two poses; when their reprojection errors are close, the one whose gravity
    direction agrees with this prior is taken. None: lowest reprojection error wins.
    """
    corners = bgr_or_corners if isinstance(bgr_or_corners, dict) else detect_markers(bgr_or_corners)
    use = [i for i in sorted(corners) if ids is None or i in ids]
    if not use:
        return None
    obj = np.concatenate([MARKERS[i].corners for i in use])
    img = np.concatenate([corners[i] for i in use])
    cands = []
    if len(use) == 1:
        s = MARKERS[use[0]].size
        h = s / 2
        sq = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)
        n, rv, tv, _ = cv2.solvePnPGeneric(sq, img, cam.K, cam.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        # marker-local -> box: fit the rigid transform once from the 4 corner pairs
        T_box_m = _rigid(sq, MARKERS[use[0]].corners)
        for r, t in zip(rv, tv):
            r, t = cv2.solvePnPRefineLM(sq, img, cam.K, cam.dist, r, t)
            T_cam_m = T_from(cv2.Rodrigues(r)[0], t)
            T_cam_box = T_cam_m @ inv(T_box_m)
            rb, _ = cv2.Rodrigues(T_cam_box[:3, :3])
            cands.append((_reproj(obj, img, rb, T_cam_box[:3, 3], cam), T_cam_box))
    else:
        ok, r, t = cv2.solvePnP(obj, img, cam.K, cam.dist, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return None
        r, t = cv2.solvePnPRefineLM(obj, img, cam.K, cam.dist, r, t)
        cands.append((_reproj(obj, img, r, t, cam), T_from(cv2.Rodrigues(r)[0], t)))
    cands.sort(key=lambda c: c[0])
    err, T_cam_box = cands[0]
    if down_in_cam is not None and len(cands) > 1 and cands[1][0] < 2 * cands[0][0] + 1.0:
        def gerr(T):  # angle between the estimated and the expected world-down in the camera frame
            return math.acos(np.clip(T[:3, :3] @ np.array([0, 0, -1.0]) @ np.asarray(down_in_cam), -1, 1))
        err, T_cam_box = min(cands[:2], key=lambda c: gerr(c[1]))
    return CamPose(inv(T_cam_box), use, err, {i: corners[i] for i in use})


def _rigid(A, B):
    """T with B = T A (Kabsch), A, B: Nx3."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return T_from(R, cb - R @ ca)


def project(P_box, T_box_cam, cam: Camera):
    T = inv(T_box_cam)
    r, _ = cv2.Rodrigues(T[:3, :3])
    p, _ = cv2.projectPoints(np.asarray(P_box, float).reshape(-1, 3), r, T[:3, 3], cam.K, cam.dist)
    return p.reshape(-1, 2)


# ------------------------------------------------------------------ robot from the head camera

_DOWN_HEAD = (inv(T_TORSO_HEADCAM)[:3, :3] @ np.array([0, 0, -1.0]))   # upright torso -> world down in cam


def locate_robot(bgr, cam: Camera = HEAD_CAM, T_link_cam=T_TORSO_HEADCAM, T_pelvis_link=T_PELVIS_TORSO) -> dict | None:
    """Head-camera image -> robot pose in world. Returns None if no marker is seen.

    Result: x, y [m], yaw [deg] of the pelvis (waist joints assumed at zero; pass T_pelvis_link from the
    current joint state otherwise), the full 4x4 T_world_link of the camera's parent link (torso_link)
    and of the pelvis, the marker ids used and the reprojection error [px].
    """
    cp = camera_pose(bgr, cam, down_in_cam=_DOWN_HEAD)
    if cp is None:
        return None
    T_wl = cp.T_world_cam @ inv(T_link_cam)
    T_wp = T_wl @ inv(T_pelvis_link)
    r, p, y = rpy_deg(T_wp[:3, :3])
    return dict(x=float(T_wp[0, 3]), y=float(T_wp[1, 3]), yaw_deg=y, z=float(T_wp[2, 3]), roll_deg=r, pitch_deg=p,
                T_world_link=T_wl.tolist(), T_world_pelvis=T_wp.tolist(), link=HEAD_LINK,
                ids=cp.ids, reproj_px=cp.reproj_px, corners={k: v.tolist() for k, v in cp.corners.items()})


# ------------------------------------------------------------------ batt from the webcam

BATT_CORNERS = np.array([[sx * BATT_SIZE[0] / 2, sy * BATT_SIZE[1] / 2, sz * BATT_SIZE[2] / 2]
                         for sz in (-1, 1) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def batt_corners_box(x, y, yaw_deg, zc):
    return BATT_CORNERS @ Rz(yaw_deg).T + np.array([x, y, zc])


def _region_mask(T_box_cam, cam, shape, margin=0.12, aside=False, carried=False, near_box=False):
    """Image region where a batt lying on / in (aside next to, carried in front of, or hovering over) the box appears."""
    xlo = -1.90 if carried else (-0.80 if near_box else -(BOX_OUTER[0] / 2 + margin))
    xhi = -0.32 if carried else (0.40 if near_box else (BOX_OUTER[0] / 2 + margin))
    ylo = -0.55 if (carried or near_box) else -(BOX_OUTER[1] / 2 + margin)
    yhi = 1.20 if aside else (0.75 if carried else (0.55 if near_box else BOX_OUTER[1] / 2 + margin))
    zlo = -0.18 if aside else (0.01 if (carried or near_box) else -0.12)
    zhi = 0.38 if (carried or near_box) else 0.25
    P = np.array([[x, y, z] for x in (xlo, xhi) for y in (ylo, yhi) for z in (zlo, zhi)])
    uv = project(P, T_box_cam, cam)
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.int32)), 1)
    return m > 0


def select_batt_mask(detections, shape, T_box_cam, cam, min_inside=0.5, aside=False, carried=False, near_box=False):
    """Union of the batt detections that lie mostly over the box (as located by the markers).
    Filters the false batts the detector finds on the OSB panel and elsewhere in the room."""
    region = _region_mask(T_box_cam, cam, shape, aside=aside, carried=carried, near_box=near_box)
    mask = np.zeros(shape[:2], bool)
    used = []
    for k, d in enumerate(detections):
        if d["class"] != "batt":
            continue
        m = np.zeros(shape[:2], np.uint8)
        cv2.fillPoly(m, [np.asarray(d["polygon"], np.int32)], 1)
        m = m > 0
        inside = (m & region).sum() / max(1, m.sum())
        if inside >= min_inside:
            mask |= m
            used.append(k)
    return mask, used, region


def fit_batt(mask, T_box_cam, cam: Camera, fit_z=True, scale=0.25, z0=BATT_ON_RIM_Z, fixed_yaw: float | None = None,
             occ_mask: np.ndarray | None = None):
    """Batt cuboid pose (x, y, yaw, zc in the box frame) whose projected silhouette best overlaps `mask`.

    Pattern search on IoU, image downscaled by `scale`. Yaw is limited to [-45, 45] deg (the 52 x 50 cm
    batt is nearly square: 90 deg turns cannot be told apart from the silhouette), or held at `fixed_yaw`.
    When `occ_mask` is supplied (foreground robot pixels changed since the static t=0 background frame),
    occluded cuboid pixels are excluded from the mismatch penalty.
    """
    h, w = mask.shape
    sw, sh = max(1, int(w * scale)), max(1, int(h * scale))
    M = cv2.resize(mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_AREA) > 0
    OCC = None
    if occ_mask is not None:
        OCC = (cv2.resize(occ_mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_AREA) > 0) & (~M)
    ys, xs = np.nonzero(M)
    if len(xs) < 20:
        return None
    Ms = M.sum()
    T_cam_box = inv(T_box_cam)
    r, _ = cv2.Rodrigues(T_cam_box[:3, :3])
    t = T_cam_box[:3, 3]
    K = cam.K.copy()
    K[:2] *= scale
    buf = np.zeros((sh, sw), np.uint8)

    def iou(p):
        x, y, yaw, zc = p
        uv, _ = cv2.projectPoints(batt_corners_box(x, y, yaw, zc), r, t, K, cam.dist)
        buf[:] = 0
        cv2.fillConvexPoly(buf, cv2.convexHull(np.round(uv.reshape(-1, 2) * 8).astype(np.int32)), 1, shift=3)
        S = buf > 0
        if OCC is None:
            inter = (S & M).sum()
            return inter / (Ms + S.sum() - inter)
        vis_S = S & (~OCC)
        inter = (vis_S & M).sum()
        union = Ms + vis_S.sum() - inter
        vis_frac = vis_S.sum() / max(1, S.sum())
        return (inter / max(1, union)) * min(1.0, vis_frac / 0.55)

    # start: mask centroid back-projected onto the plane of the batt centre
    c = np.array([xs.mean() / scale, ys.mean() / scale, 1.0])
    ray = T_box_cam[:3, :3] @ (np.linalg.inv(cam.K) @ c)
    o = T_box_cam[:3, 3]
    s = (z0 - o[2]) / ray[2]
    x0, y0 = (o + s * ray)[:2]
    best_p, best = None, -1
    yaws = (float(fixed_yaw),) if fixed_yaw is not None else (-30.0, 0.0, 30.0)
    yaw_step = 0.0 if fixed_yaw is not None else 10.0
    for yaw0 in yaws:
        p = np.array([x0, y0, yaw0, z0])
        step = np.array([0.05, 0.05, yaw_step, 0.03 if fit_z else 0.0])
        f = iou(p)
        while step[0] > 0.0015:
            improved = False
            for i in range(4):
                if step[i] == 0:
                    continue
                for sgn in (1, -1):
                    q = p.copy()
                    q[i] += sgn * step[i]
                    q[2] = min(45.0, max(-45.0, q[2]))
                    fq = iou(q)
                    if fq > f:
                        p, f, improved = q, fq, True
                        break
            if not improved:
                step = step / 2
        if f > best:
            best_p, best = p, f
    x, y, yaw, zc = best_p
    return dict(x=float(x), y=float(y), yaw_deg=float(yaw), zc=float(zc), iou=float(best))


def detect_on_crop(bgr, detector, T_box_cam, cam, min_side=640, grow=1.5, aside=False, carried=False, near_box=False):
    """Run the detector on a square crop around the box (located by the markers) instead of the whole
    frame: YOLO shrinks its input to 640 px, which would leave a far batt ~100 px wide. Polygons come
    back in full-image pixels. Returns (detections, [x0, y0, side])."""
    x_bounds = (-1.85, -0.35) if carried else ((-0.75, 0.38) if near_box else (-BOX_OUTER[0] / 2, BOX_OUTER[0] / 2))
    y_bounds = (-BOX_OUTER[1] / 2, 1.12) if aside else ((-0.45, 0.65) if carried else ((-0.48, 0.48) if near_box else (-BOX_OUTER[1] / 2, BOX_OUTER[1] / 2)))
    z_bounds = (0.04, 0.34) if carried else ((0.02, 0.35) if near_box else ((-0.05, 0.22) if aside else (0.0, 0.2)))
    uv = project(np.array([[x, y, z] for x in x_bounds for y in y_bounds
                           for z in z_bounds]), T_box_cam, cam)
    c = (uv.min(0) + uv.max(0)) / 2
    side = int(max(min_side, (1.35 if (aside or carried or near_box) else grow) * np.ptp(uv, 0).max()))
    H, W = bgr.shape[:2]
    side = min(side, W, H)
    x0 = int(np.clip(c[0] - side / 2, 0, W - side))
    y0 = int(np.clip(c[1] - side / 2, 0, H - side))
    dets = detector(np.ascontiguousarray(bgr[y0:y0 + side, x0:x0 + side]))
    for d in dets:
        d["polygon"] = (np.asarray(d["polygon"]) + [x0, y0]).tolist()
    return dets, [x0, y0, side]


def locate_batt(bgr, cam: Camera = WEBCAM_CAM, detections=None, detector=None, fit_z=True, cam_pose=None,
                aside=False, carried=False, near_box=False, fixed_yaw: float | None = None,
                occ_mask: np.ndarray | None = None) -> dict:
    """Webcam image -> batt pose. The marker(s) give the camera pose, the detector the batt mask; the
    batt is then found as the 52 x 50 x 12 cm cuboid whose silhouette matches the mask.

    detections: output of perception.detect.Detector()(bgr); if None, a Detector is created (slow, ~5 s
    the first time). Returns centre x, y, z and yaw in the box frame and in the world frame (metres, deg),
    the silhouette IoU, and the camera pose. Keys 'ok' False + 'why' when something is missing.
    """
    cp = cam_pose or camera_pose(bgr, cam)
    if cp is None:
        return dict(ok=False, why="no marker")
    crop = None
    if detections is None:
        if detector is None:
            from .detect import Detector
            detector = Detector()
        detections, crop = detect_on_crop(bgr, detector, cp.T_box_cam, cam, aside=aside, carried=carried, near_box=near_box)
    mask, used, _ = select_batt_mask(detections, bgr.shape, cp.T_box_cam, cam, aside=aside, carried=carried, near_box=near_box)
    res = dict(ok=False, why="no batt detection over the box", marker_ids=cp.ids, reproj_px=cp.reproj_px,
               T_world_cam=cp.T_world_cam.tolist(), detections_used=used, crop=crop, n_batt_detections=sum(
                   d["class"] == "batt" for d in detections))
    if not mask.any():
        return res
    z0 = 0.16 if (carried or near_box) else BATT_ON_RIM_Z
    fit_scale = 0.25 if fixed_yaw is not None else 0.5
    fit = fit_batt(mask, cp.T_box_cam, cam, fit_z=fit_z, scale=fit_scale, z0=z0, fixed_yaw=fixed_yaw, occ_mask=occ_mask)
    if fit is None:
        return res
    wc = box_to_world([fit["x"], fit["y"], fit["zc"]])
    res.update(ok=True, why="", box=dict(x=fit["x"], y=fit["y"], z=fit["zc"], yaw_deg=fit["yaw_deg"]),
               world=dict(x=float(wc[0]), y=float(wc[1]), z=float(wc[2]), yaw_deg=fit["yaw_deg"]), iou=fit["iou"])
    res["_mask"] = mask
    return res


# ------------------------------------------------------------------ drawing / CLI


def draw(bgr, corners=None, batt=None, mask=None, T_box_cam=None, cam=None, text=None, fs=1.1):
    img = bgr.copy()
    if mask is not None and mask.any():
        ov = img.copy()
        ov[mask] = (255, 120, 40)
        img = cv2.addWeighted(ov, 0.4, img, 0.6, 0)
    for i, c in (corners or {}).items():
        c = np.asarray(c)
        cv2.polylines(img, [c.astype(np.int32)], True, (0, 255, 0), 3)
        cv2.circle(img, tuple(c[0].astype(int)), 6, (0, 0, 255), -1)
        cv2.putText(img, f"id{i}", tuple(c[0].astype(int) + np.array([5, -8])), 0, 0.9, (0, 255, 0), 2)
    if batt is not None and T_box_cam is not None:
        uv = project(batt_corners_box(batt["x"], batt["y"], batt["yaw_deg"], batt["z"]), T_box_cam, cam).astype(int)
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)):
            cv2.line(img, tuple(uv[a]), tuple(uv[b]), (0, 255, 255), 2)
    if text:
        for k, line in enumerate(text.split("\n")):
            org = (15, int(40 * fs + 38 * fs * k))
            cv2.putText(img, line, org, 0, fs, (0, 0, 0), int(6 * fs))
            cv2.putText(img, line, org, 0, fs, (255, 255, 255), max(2, int(2.5 * fs)))
    return img


def main():
    import argparse
    import time
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["batt", "robot"])
    ap.add_argument("images", nargs="+")
    ap.add_argument("--fixed-z", action="store_true", help="batt: assume it lies on the frame top")
    ap.add_argument("--aside", action="store_true", help="batt: search the aside pickup zone next to the box")
    ap.add_argument("--carried", action="store_true", help="batt: search the carried zone in front of the box")
    ap.add_argument("--near-box", action="store_true", help="batt: search hovering/carried zone right at the box")
    ap.add_argument("--cam-pose", type=str, default="", help="batt: JSON file with locked static T_box_cam")
    ap.add_argument("--bg-img", type=str, default="", help="batt: static t=0 webcam frame to mask foreground robot occlusion")
    ap.add_argument("--no-rot", action="store_true", help="batt: assume yaw = 0 deg (not rotated)")
    a = ap.parse_args()
    det = None
    locked_cp = None
    bg_bgr = None
    if a.what == "batt":
        from .detect import Detector
        det = Detector()
        if a.cam_pose:
            cd = json.loads(Path(a.cam_pose).read_text())
            locked_cp = CamPose(np.array(cd["T_box_cam"], float), cd.get("ids", ["locked_t0"]),
                                float(cd.get("reproj_px", 0.0)), {})
        if a.bg_img and Path(a.bg_img).exists():
            bg_bgr = cv2.imread(a.bg_img)
    out = {}
    for p in a.images:
        bgr = cv2.imread(p)
        t0 = time.perf_counter()
        if a.what == "batt":
            occ = None
            if bg_bgr is not None and bg_bgr.shape == bgr.shape:
                occ = np.abs(bgr.astype(np.int16) - bg_bgr.astype(np.int16)).max(2) > 22
            r = locate_batt(bgr, WEBCAM_CAM, detector=det, fit_z=not a.fixed_z, cam_pose=locked_cp,
                            aside=a.aside, carried=a.carried, near_box=a.near_box,
                            fixed_yaw=0.0 if a.no_rot else None, occ_mask=occ)
            r.pop("_mask", None)
        else:
            r = locate_robot(bgr) or dict(ok=False, why="no marker")
        r["ms"] = round(1000 * (time.perf_counter() - t0), 1)
        out[p] = r
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
