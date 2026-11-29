"""3D poses of the short box and the batt from one camera image. numpy + OpenCV only (no ROS, no torch).

Ported from the development repo (perception/box3d.py and perception/locate.py), without its simulation
marker table: the camera pose comes from TF in the ROS node, and the batt is fitted in the box frame.

Frames (metres, right-handed). T_a_b maps b-coordinates into a (p_a = T_a_b @ p_b).
    camera  OpenCV optical frame: x right, y down, z forward (= the ROS *_optical_frame)
    box     origin = centre of the opening at the height of the frame top (top of the timber walls),
            z up out of the box, x and y along the edges of the opening
    batt    origin = centre of the batt cuboid, z up, x and y along its edges

Box (short box only): the slot model segments the clear opening, a flat 51.6 x 39.6 cm rectangle at the
frame top. Its 4 image corners fix the box pose by PnP (IPPE). The opening is nearly square, so which edge
is x cannot be told from the image: the pose is only defined up to 90 degree turns about z. canonical_yaw()
picks one of the four in a reproducible way.

Batt: a 52 x 50 x 12 cm cuboid whose projected silhouette best overlaps the batt mask (pattern search on
IoU), in the box frame. Yaw is limited to [-45, 45] deg relative to the box for the same reason.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

OPENING = (0.516, 0.396)          # clear opening of the short box [m], tape-measured 2026-11-29 (outer 0.62 x 0.50)
WALL = 0.052                      # timber wall thickness
HEIGHT = 0.13                     # frame top above the floor: 12 cm cavity + 1 cm base board
BOX_OUTER = (OPENING[0] + 2 * WALL, OPENING[1] + 2 * WALL)
BATT_SIZE = (0.49, 0.39, 0.13)    # along the box's x (long side), y, z [m]; tape-measured by the team
                                  # 2026-11-29 (39 x 49 x 13 cm). Was 0.52 x 0.50 x 0.12, never re-measured
                                  # after the cut. 13 cm in a 12 cm cavity: a seated batt stands 1 cm proud.
BATT_ON_RIM_Z = 0.0025 + BATT_SIZE[2] / 2       # batt centre above the frame top when lying on it
BATT_SEATED_Z = -0.12 + BATT_SIZE[2] / 2        # batt centre when pressed in onto the base board
BATT_ON_FLOOR_Z = -HEIGHT + BATT_SIZE[2] / 2     # batt centre when lying on the surface the box stands on
FOCAL_FRACTIONS = (0.38, 0.5, 0.65, 0.8, 0.95, 1.15, 1.4)   # x image width, tried when K is unknown
EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))


def _rect(hx: float, hy: float, z: float) -> np.ndarray:
    return np.array([[-hx, -hy, z], [hx, -hy, z], [hx, hy, z], [-hx, hy, z]], float)


RIM = _rect(OPENING[0] / 2, OPENING[1] / 2, 0.0)
OUTER = np.vstack([_rect(BOX_OUTER[0] / 2, BOX_OUTER[1] / 2, -HEIGHT),     # 4 bottom corners
                   _rect(BOX_OUTER[0] / 2, BOX_OUTER[1] / 2, 0.0)])        # 4 top corners above them
BATT_CORNERS = np.array([[sx * BATT_SIZE[0] / 2, sy * BATT_SIZE[1] / 2, sz * BATT_SIZE[2] / 2]
                         for sz in (-1, 1) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


# ------------------------------------------------------------------ small transform helpers

def T_from(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.ravel(t)
    return T


def inv(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return T_from(R.T, -R.T @ t)


def Rz(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def quat_xyzw(R: np.ndarray) -> list[float]:
    """Rotation matrix -> quaternion (x, y, z, w)."""
    q = np.empty(4)
    tr = np.trace(R)
    if tr > 0:
        s = 2 * math.sqrt(tr + 1)
        q[:] = ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4)
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * math.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        q[i], q[j], q[k] = s / 4, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s
        q[3] = (R[k, j] - R[j, k]) / s
    return (q / np.linalg.norm(q)).tolist()


def quat_to_R(x, y, z, w) -> np.ndarray:
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def yaw_deg(R: np.ndarray) -> float:
    return math.degrees(math.atan2(R[1, 0], R[0, 0]))


def tilt_deg(R: np.ndarray, up=(0.0, 0.0, 1.0)) -> float:
    """Angle between the object's z axis and `up` (both in the reference frame)."""
    return math.degrees(math.acos(float(np.clip(R[:, 2] @ np.asarray(up, float), -1, 1))))


def canonical_yaw(T_ref_obj: np.ndarray, ref_x=(1.0, 0.0, 0.0)) -> np.ndarray:
    """Turn the object about its own z by a multiple of 90 deg so that its x axis is the one closest to the
    reference direction ref_x (given in the ref frame). For a near-square box or batt the image cannot tell
    the edges apart; this makes the published x axis reproducible: within +-45 deg of ref_x."""
    best, out = -2.0, T_ref_obj
    for k in range(4):
        T = T_ref_obj @ T_from(Rz(90.0 * k), np.zeros(3))
        c = float(T[:3, 0] @ np.asarray(ref_x, float))
        if c > best:
            best, out = c, T
    return out


def level(T_ref_obj: np.ndarray) -> np.ndarray:
    """Same position, orientation replaced by the pure yaw about the reference z (object stands flat)."""
    return T_from(Rz(yaw_deg(T_ref_obj[:3, :3])), T_ref_obj[:3, 3])


def intrinsics_guess(shape, focal: float | None = None) -> list[np.ndarray]:
    """Candidate K matrices for a camera without calibration (principal point at the image centre)."""
    h, w = shape[:2]
    fs = [focal] if focal else [w * k for k in FOCAL_FRACTIONS]
    return [np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]]) for f in fs]


def project(P_obj, T_cam_obj, K, dist=None) -> np.ndarray:
    r, _ = cv2.Rodrigues(np.ascontiguousarray(T_cam_obj[:3, :3]))
    p, _ = cv2.projectPoints(np.asarray(P_obj, float).reshape(-1, 3), r, T_cam_obj[:3, 3].copy(), K, dist)
    return p.reshape(-1, 2)


# ------------------------------------------------------------------ box from the slot's 4 corners

def _solve(quad: np.ndarray, K: np.ndarray, dist):
    """Best pose over the corner orderings: (reprojection error [px], T_cam_box) or None."""
    best = None
    for q0 in (quad, quad[::-1]):
        for s in range(4):
            q = np.ascontiguousarray(np.roll(q0, s, axis=0))
            try:
                _, rvs, tvs, errs = cv2.solvePnPGeneric(RIM, q, K, dist, flags=cv2.SOLVEPNP_IPPE)
            except cv2.error:
                continue
            for rv, tv, e in zip(rvs, tvs, np.ravel(errs)):
                R = cv2.Rodrigues(rv)[0]
                if tv[2, 0] <= 0 or (-R.T @ tv)[2, 0] <= 0:   # box in front of the camera, camera above the rim
                    continue
                if best is None or e < best[0]:
                    best = (float(e), T_from(R, tv))
    return best


def box_from_slot(quad, K: np.ndarray | None = None, dist=None, shape=None, focal: float | None = None) -> dict | None:
    """Slot (opening) corners in pixels, any order -> box pose in the camera.

    K, dist: camera_info intrinsics. Without K (uncalibrated images), `shape` is needed and focal lengths
    are tried (or `focal` used); the best-fitting one is kept and returned.
    Returns {"T_cam_box" 4x4, "reproj_px", "K", "corners" (8 outer corners re-projected, px), "rim" (px)}
    with T_cam_box already turned by canonical_yaw towards the image x axis.
    """
    quad = np.asarray(quad, float).reshape(4, 2)
    c = quad.mean(0)                                   # put the corners in order around the outline
    quad = np.ascontiguousarray(quad[np.argsort(np.arctan2(quad[:, 1] - c[1], quad[:, 0] - c[0]))])
    Ks =[np.asarray(K, float)] if K is not None else intrinsics_guess(shape, focal)
    d = None if dist is None or not np.any(dist) else np.asarray(dist, float)
    best = None
    for k in Ks:
        r = _solve(quad, k, d)
        if r is not None and (best is None or r[0] < best[0]):
            best = (*r, k)
    if best is None:
        return None
    err, T, k = best
    T = canonical_yaw(T, ref_x=(1.0, 0.0, 0.0))
    rim = project(RIM, T, k, d)
    size = math.sqrt(max(1.0, abs(cv2.contourArea(rim.astype(np.float32)))))
    return {"T_cam_box": T, "reproj_px": round(err, 2), "reproj_rel": round(err / size, 4), "K": k,
            "corners": project(OUTER, T, k, d).round(1).tolist(), "rim": rim.round(1).tolist()}


def box_region_mask(T_cam_box, K, dist, shape, margin=0.12, z=(-0.12, 0.25)) -> np.ndarray:
    """Image region where a batt lying on / in / just above the box can appear."""
    hx, hy = BOX_OUTER[0] / 2 + margin, BOX_OUTER[1] / 2 + margin
    P = np.array([[sx * hx, sy * hy, zz] for sx in (-1, 1) for sy in (-1, 1) for zz in z])
    uv = project(P, T_cam_box, K, dist)
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.clip(uv, -1e5, 1e5).astype(np.int32)), 1)
    return m > 0


def crop_around_box(T_cam_box, K, dist, shape, min_side=640, grow=1.5) -> list[int]:
    """Square crop [x0, y0, side] around the box and the space just above it (batt lying on it)."""
    P = np.array([[sx * BOX_OUTER[0] / 2, sy * BOX_OUTER[1] / 2, z] for sx in (-1, 1) for sy in (-1, 1)
                  for z in (-HEIGHT, 0.0, 0.2)])
    uv = project(P, T_cam_box, K, dist)
    c = (uv.min(0) + uv.max(0)) / 2
    H, W = shape[:2]
    side = min(int(max(min_side, grow * np.ptp(uv, 0).max())), W, H)
    x0 = int(np.clip(c[0] - side / 2, 0, W - side))
    y0 = int(np.clip(c[1] - side / 2, 0, H - side))
    return [x0, y0, side]


# ------------------------------------------------------------------ batt cuboid fit

def batt_corners_box(x, y, yaw, zc) -> np.ndarray:
    return BATT_CORNERS @ Rz(yaw).T + np.array([x, y, zc])


def fit_batt(mask: np.ndarray, T_cam_box: np.ndarray, K, dist=None, fit_z=True, scale=0.25) -> dict | None:
    """Batt cuboid pose in the box frame whose projected silhouette best overlaps `mask` (HxW bool).

    Pattern search on IoU on a downscaled image. Starts: batt lying on the frame top, batt seated in the
    box, batt beside the box. The batt is not square (49 x 39 cm), so a batt that is not in the box is
    searched over yaw [-90, 90] deg (starts every 30 deg); seated it only fits one way: [-45, 45], starts
    -30 / 0 / +30. Returns {x, y, zc, yaw_deg, iou, where, T_box_batt}; where = on_rim | seated | beside.
    """
    h, w = mask.shape
    sw, sh = max(1, int(w * scale)), max(1, int(h * scale))
    M = cv2.resize(mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_AREA) > 0
    ys, xs = np.nonzero(M)
    if len(xs) < 20:
        return None
    Ms = M.sum()
    r, _ = cv2.Rodrigues(np.ascontiguousarray(T_cam_box[:3, :3]))
    t = T_cam_box[:3, 3].copy()
    Ks = np.asarray(K, float).copy()
    Ks[:2] *= scale
    d = None if dist is None or not np.any(dist) else np.asarray(dist, float)
    buf = np.zeros((sh, sw), np.uint8)

    def iou(p):
        uv, _ = cv2.projectPoints(batt_corners_box(*p[:2], p[2], p[3]), r, t, Ks, d)
        uv = np.clip(uv.reshape(-1, 2) * 8, -1e7, 1e7)
        buf[:] = 0
        cv2.fillConvexPoly(buf, cv2.convexHull(np.round(uv).astype(np.int32)), 1, shift=3)
        S = buf > 0
        inter = (S & M).sum()
        return inter / (Ms + S.sum() - inter)

    T_box_cam = inv(T_cam_box)
    c = np.array([xs.mean() / scale, ys.mean() / scale])
    if d is not None:
        c = cv2.undistortPoints(c.reshape(1, 1, 2), np.asarray(K, float), d, P=np.asarray(K, float)).ravel()
    ray = T_box_cam[:3, :3] @ (np.linalg.inv(np.asarray(K, float)) @ np.array([c[0], c[1], 1.0]))
    o = T_box_cam[:3, 3]
    # Two hypotheses, because a silhouette alone cannot tell "on top, shifted" from "lower, centred" along the
    # viewing ray: (a) on or above the frame top, x / y free, z >= -2 cm; (b) inside the box: it then fits the
    # opening (0.5 cm play), so x = y = 0 and only yaw and the depth are searched.
    # (c) lying on the surface the box stands on, beside the box (not overlapping its footprint).
    starts = [((BATT_ON_RIM_Z,), (-0.02, 1.0), True, False)]
    names = ["on_rim", "seated", "beside"]
    if fit_z:
        starts.append(((BATT_SEATED_Z, -0.01), (BATT_SEATED_Z, 0.0), False, False))
        starts.append(((BATT_ON_FLOOR_Z,), (BATT_ON_FLOOR_Z, BATT_ON_FLOOR_Z), True, True))
    best_p, best, where = None, -1.0, names[0]
    for name, (z0s, (zlo, zhi), free_xy, beside) in zip(names, starts):
        yaw_max = 90.0 if free_xy else 45.0
        yaw_starts = (-60.0, -30.0, 0.0, 30.0, 60.0, 90.0) if free_xy else (-30.0, 0.0, 30.0)
        def score(p):
            # beside the box: the centres must be at least about half a batt + half a box apart along x or y
            if beside and max(abs(p[0]) - (BOX_OUTER[0] + BATT_SIZE[0]) / 2,
                              abs(p[1]) - (BOX_OUTER[1] + BATT_SIZE[1]) / 2) < -0.05:
                return 0.0
            return iou(p)

        for z0 in z0s:
            if free_xy:
                s = (z0 - o[2]) / ray[2] if abs(ray[2]) > 1e-9 else 0.0
                x0, y0 = (o + s * ray)[:2] if s > 0 else (0.0, 0.0)
                if beside:                        # start outside the footprint, in the direction of the mask
                    lim = np.array([(BOX_OUTER[0] + BATT_SIZE[0]) / 2, (BOX_OUTER[1] + BATT_SIZE[1]) / 2])
                    k = int(np.argmax(np.abs([x0, y0]) / lim))
                    if abs((x0, y0)[k]) < lim[k]:
                        x0, y0 = [(v if i != k else math.copysign(lim[k], v if v else 1.0)) for i, v in enumerate((x0, y0))]
            else:
                x0 = y0 = 0.0
            for yaw0 in yaw_starts:
                p = np.array([x0, y0, yaw0, z0])
                step = np.array([0.05 * free_xy, 0.05 * free_xy, 10.0, 0.03 if fit_z else 0.0])
                f = score(p)
                while step[2] > 0.3:
                    improved = False
                    for i in range(4):
                        if step[i] == 0:
                            continue
                        for sgn in (1, -1):
                            q = p.copy()
                            q[i] += sgn * step[i]
                            q[2] = min(yaw_max, max(-yaw_max, q[2]))
                            q[3] = min(zhi, max(zlo, q[3]))
                            fq = score(q)
                            if fq > f:
                                p, f, improved = q, fq, True
                                break
                    if not improved:
                        step = step / 2
                if f > best:
                    best_p, best, where = p, f, name
    x, y, yaw, zc = (float(v) for v in best_p)
    return {"x": x, "y": y, "zc": zc, "yaw_deg": yaw, "iou": float(best), "where": where,
            "T_box_batt": T_from(Rz(yaw), (x, y, zc))}


def draw_box(img: np.ndarray, corners, colour=(0, 255, 255), thickness: int = 2) -> None:
    """8 projected corners (bottom 4, then top 4) -> wireframe."""
    c = np.asarray(corners, float)
    if not np.all(np.isfinite(c)) or np.abs(c).max() > 1e5:
        return
    c = c.astype(int)
    for a, b in EDGES:
        cv2.line(img, tuple(int(v) for v in c[a]), tuple(int(v) for v in c[b]), colour, thickness, cv2.LINE_AA)
