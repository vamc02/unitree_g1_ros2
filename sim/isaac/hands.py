"""Pre-grasp hand poses over the batt for the plain G1 of the Isaac walk pipeline (numpy only, no Kit).

The Isaac robot (g1_29dof_rev_1_0) has rubber hands fixed to the wrist-yaw links, no Inspire hands.
The controlled point is the PALM CENTRE on the palm surface of the rubber hand:
    left_wrist_yaw_link  + (0.11, -0.010, 0)      right_wrist_yaw_link + (0.11, +0.010, 0)
In that link frame the fingers point along +x, the thumb side is +z and the palm faces -y (left hand) /
+y (right hand); numbers read from the rubber-hand STL of the same URDF.

    targets_from_batt(batt_xyz, yaw, ...)   side-edge midpoints of the batt + clearance -> palm targets
    HandIK.solve(q, targets, T_root)        damped least squares, 7 joints per arm, joint limits
    HandIK.servo_step(q_meas, targets, T_root)   one resolved-rate step from MEASURED joint angles

Reach table (the number that decides the stand-off):
    .venv\\Scripts\\python -m isaac.hands
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim.g1_kin import ARM_JOINTS, G1Kin  # noqa: E402

URDF = (ROOT / "third_party" / "GR00T-WholeBodyControl" / "decoupled_wbc" / "control" / "robot_model"
        / "model_data" / "g1" / "g1_29dof.urdf")
HAND_LINK = {"left": "left_wrist_yaw_link", "right": "right_wrist_yaw_link"}
PALM_POINT = {"left": np.array([0.11, -0.010, 0.0]), "right": np.array([0.11, 0.010, 0.0])}
PALM_NORMAL = {"left": np.array([0.0, -1.0, 0.0]), "right": np.array([0.0, 1.0, 0.0])}   # out of the palm, link frame
FOOT_LINK = {"left": "left_ankle_roll_link", "right": "right_ankle_roll_link"}
SOLE_BELOW_ANKLE = 0.0354            # lowest point of the foot mesh below the ankle-roll origin [m]
BATT_SIZE = (0.52, 0.50, 0.12)
LIMIT_MARGIN = 0.03                  # stay this far inside the URDF joint limits [rad]


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def Rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_err(R_cur, R_des):
    """Rotation vector (world frame) that turns R_cur into R_des."""
    R = R_des @ R_cur.T
    c = float(np.clip((np.trace(R) - 1) / 2, -1, 1))
    ang = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = float(np.linalg.norm(v))
    return np.zeros(3) if n < 1e-9 else v / n * ang


def hand_rotation(side, palms, yaw):
    """World orientation of the wrist-yaw link. Fingers along the batt's long side (yaw).
    'facing': thumbs up, palms facing each other (left palm towards -y, right towards +y).
    'down':   palms down, thumbs towards each other."""
    if palms == "facing":
        return Rz(yaw)
    if palms == "down":
        return Rz(yaw) @ Rx(math.pi / 2 if side == "left" else -math.pi / 2)
    raise ValueError(palms)


def side_midpoints(batt_xyz, yaw, size=BATT_SIZE):
    """Midpoints of the batt's two side edges (left = +y side seen from the robot) on the batt's top face."""
    c = np.asarray(batt_xyz, float)
    lat = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    top = c + np.array([0.0, 0.0, size[2] / 2])
    return {"left": top + lat * size[1] / 2, "right": top - lat * size[1] / 2}


def targets_from_batt(batt_xyz, yaw, clearance=0.10, palms="facing", outset=0.0, size=BATT_SIZE):
    """{side: (palm position, link rotation)}: palm centre `clearance` above each side-edge midpoint,
    `outset` metres outside the edge."""
    mid = side_midpoints(batt_xyz, yaw, size)
    lat = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    out = {}
    for s, sign in (("left", 1.0), ("right", -1.0)):
        out[s] = (mid[s] + np.array([0.0, 0.0, clearance]) + sign * outset * lat, hand_rotation(s, palms, yaw))
    return out


def grasp_targets(centre_xyz, yaw, outset=0.10, dz=0.0, splay_deg=None, pitch_deg=0.0, size=BATT_SIZE):
    """Symmetric inward-facing palm targets around `centre_xyz` at `yaw` [rad]:
    outset [m] outside each +/-y side edge of the batt (0.10 = 10 cm gap on each side),
    dz [m] vertical offset from `centre_xyz[2]`, optional natural forearm splay / finger pitch."""
    c = np.asarray(centre_xyz, float)
    lat = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    if splay_deg is None:
        splay_deg = max(0.0, 60.0 * outset)
    hw = size[1] / 2 + outset
    out = {}
    for s, sign in (("left", 1.0), ("right", -1.0)):
        R = Rz(yaw + sign * math.radians(splay_deg)) @ Ry(math.radians(pitch_deg))
        out[s] = (c + np.array([0.0, 0.0, dz]) + sign * hw * lat, R)
    return out


def T_pelvis(x, y, z, yaw, roll=0.0, pitch=0.0):
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    T = np.eye(4)
    T[:3, :3] = Rz(yaw) @ Ry @ np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    T[:3, 3] = (x, y, z)
    return T


def roll_pitch_from_gravity(g_body):
    """IMU projected gravity (unit, body frame) -> roll, pitch of the pelvis."""
    gx, gy, gz = g_body
    return math.atan2(-gy, -gz), math.atan2(gx, math.hypot(gy, gz))


class HandIK:
    def __init__(self, urdf=URDF):
        self.kin = G1Kin(urdf)
        self.joints = {s: list(ARM_JOINTS[s]) for s in ("left", "right")}
        self.lim = {jn: (self.kin.limits(jn)[0] + LIMIT_MARGIN, self.kin.limits(jn)[1] - LIMIT_MARGIN)
                    for s in self.joints for jn in self.joints[s]}

    def fk(self, q, T_root=None):
        return self.kin.fk(q, T_root)

    def palm(self, k, side):
        R = k["R"][HAND_LINK[side]]
        return k["p"][HAND_LINK[side]] + R @ PALM_POINT[side], R

    def jac(self, k, side):
        pt = self.palm(k, side)[0]
        J = np.zeros((6, 7))
        for i, jn in enumerate(self.joints[side]):
            J[:3, i] = np.cross(k["ja"][jn], pt - k["jp"][jn])
            J[3:, i] = k["ja"][jn]
        return J

    def pelvis_height(self, q, roll, pitch):
        """Pelvis height above the floor from the leg joint angles and the IMU tilt (lower foot flat on z = 0)."""
        k = self.kin.fk(q, T_pelvis(0, 0, 0, 0, roll, pitch))
        return -min(k["p"][FOOT_LINK[s]][2] for s in FOOT_LINK) + SOLE_BELOW_ANKLE

    def _dq(self, k, side, tgt, w_rot, damp, rest=None, q=None, rest_gain=0.0):
        p, R = self.palm(k, side)
        e = np.concatenate([tgt[0] - p, w_rot * rot_err(R, tgt[1])])
        J = self.jac(k, side)
        J[3:] *= w_rot
        Jp = J.T @ np.linalg.inv(J @ J.T + damp ** 2 * np.eye(6))
        dq = Jp @ e
        if rest is not None and rest_gain:
            d0 = np.array([rest_gain * (rest.get(jn, 0.0) - q.get(jn, 0.0)) for jn in self.joints[side]])
            dq += (np.eye(7) - Jp @ J) @ d0
        return dq

    def errors(self, q, targets, T_root=None):
        k = self.kin.fk(q, T_root)
        out = {}
        for s, tgt in targets.items():
            p, R = self.palm(k, s)
            out[s] = dict(pos=tgt[0] - p, pos_mm=float(1000 * np.linalg.norm(tgt[0] - p)),
                          rot_deg=float(np.degrees(np.linalg.norm(rot_err(R, tgt[1])))))
        return out

    def solve(self, q, targets, T_root=None, iters=300, w_rot=0.25, damp=0.03, max_step=0.15, rest=None):
        """Arm joint angles that put the palms on `targets`. Only the 14 arm joints change.
        Returns (q, errors)."""
        q = dict(q)
        for _ in range(iters):
            k = self.kin.fk(q, T_root)
            for s, tgt in targets.items():
                dq = self._dq(k, s, tgt, w_rot, damp, rest, q, 0.05)
                m = float(np.abs(dq).max())
                if m > max_step:
                    dq *= max_step / m
                for jn, d in zip(self.joints[s], dq):
                    q[jn] = float(np.clip(q.get(jn, 0.0) + d, *self.lim[jn]))
        return q, self.errors(q, targets, T_root)

    def solve_best(self, q, targets, T_root=None, seeds=None, **kw):
        """solve() from several seeds; the best result by position error, then rotation error."""
        best = None
        for seed in ([{}] + (seeds if seeds is not None else SEEDS)):
            qs = dict(q)
            qs.update(seed)
            qq, e = self.solve(qs, targets, T_root, **kw)
            score = sum(v["pos_mm"] + 0.5 * v["rot_deg"] for v in e.values())
            if best is None or score < best[0]:
                best = (score, qq, e)
        return best[1], best[2]

    def servo_step(self, q_meas, targets, T_root=None, gain=1.0, w_rot=0.25, damp=0.05):
        """One resolved-rate step from MEASURED joint angles: {joint: dq} that moves the measured palms
        towards the targets (the caller scales by dt and limits the speed)."""
        k = self.kin.fk(q_meas, T_root)
        out = {}
        for s, tgt in targets.items():
            for jn, d in zip(self.joints[s], gain * self._dq(k, s, tgt, w_rot, damp)):
                out[jn] = float(d)
        return out


def _seed(sp, sr, sy, el):
    return {"left_shoulder_pitch_joint": sp, "left_shoulder_roll_joint": sr, "left_shoulder_yaw_joint": sy,
            "left_elbow_joint": el, "right_shoulder_pitch_joint": sp, "right_shoulder_roll_joint": -sr,
            "right_shoulder_yaw_joint": -sy, "right_elbow_joint": el}


SEEDS = [_seed(-1.0, 0.2, 0.0, 0.3), _seed(-1.3, 0.4, -0.3, -0.5), _seed(-0.6, 0.3, 0.3, 0.8)]


def reach_table(ik=None, dz=0.3075, half_width=0.25, palms=("facing", "down"), leans=(0.0, 0.2, 0.4),
                dists=None, tol_mm=5.0, tol_deg=5.0):
    """Largest forward distance pelvis origin -> hand target at which both palms reach (within tol).
    dz: target height above the pelvis origin; lean: waist pitch joint angle [rad]."""
    ik = ik or HandIK()
    dists = dists if dists is not None else np.arange(0.30, 0.801, 0.02)
    rows = []
    for p in palms:
        for lean in leans:
            ok_max, detail = None, []
            for d in dists:
                tg = {s: (np.array([d, sgn * half_width, dz]), hand_rotation(s, p, 0.0))
                      for s, sgn in (("left", 1.0), ("right", -1.0))}
                q, e = ik.solve_best({"waist_pitch_joint": lean}, tg)
                pos = max(v["pos_mm"] for v in e.values())
                rot = max(v["rot_deg"] for v in e.values())
                detail.append((round(float(d), 2), round(pos, 1), round(rot, 1)))
                if pos <= tol_mm and rot <= tol_deg:
                    ok_max = float(d)
            rows.append(dict(palms=p, lean_rad=lean, reach_m=ok_max, detail=detail))
    return rows


if __name__ == "__main__":
    import time

    ik = HandIK()
    t0 = time.time()
    k = ik.fk({})
    for s in ("left", "right"):
        p, R = ik.palm(k, s)
        print(f"zero pose, {s} palm in the pelvis frame: {p.round(3).tolist()}  fingers {R[:, 0].round(2).tolist()} "
              f"palm normal {(R @ PALM_NORMAL[s]).round(2).tolist()}")
    print("shoulder pitch joint in the pelvis frame:", k["jp"]["left_shoulder_pitch_joint"].round(3).tolist())
    print("pelvis height from the default leg pose:", round(ik.pelvis_height(
        {"left_hip_pitch_joint": -0.1, "left_knee_joint": 0.3, "left_ankle_pitch_joint": -0.2,
         "right_hip_pitch_joint": -0.1, "right_knee_joint": 0.3, "right_ankle_pitch_joint": -0.2}, 0, 0), 3))
    for dz in (0.3075,):
        for r in reach_table(ik, dz=dz):
            print(f"palms {r['palms']:<6s} waist pitch {r['lean_rad']:.1f} rad, target {dz:.3f} m above the pelvis, "
                  f"+-0.25 m wide: reach {r['reach_m']} m")
            print("   (distance, pos err mm, rot err deg):", r["detail"])
    print(f"{time.time() - t0:.1f} s")
