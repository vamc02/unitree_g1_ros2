"""Kinematics of the G1 upper body from its URDF: forward kinematics, palm Jacobian, damped-least-squares IK
and gravity torques. numpy only (no ROS, no simulator).

Ported from the development repo (sim/g1_kin.py), where it drove the G1 press episode in Genesis. Changes:
the Inspire hand base is added when the URDF ends at the wrist (g1_robot/urdf/g1_29dof.urdf has the rubber
hand), only the torso / arm chain is evaluated, the IK runs to convergence with tolerances and joint-limit
margins, and it reports the remaining errors.

Frames: everything is expressed in the frame in which the URDF root (pelvis) has pose `T_root` (identity =
pelvis frame). Hand-base frame (the Inspire URDF's `L_hand_base_link` / `R_hand_base_link`): fingers along
-y, the palm surface faces -x. So "palm down" means hand x axis = up.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

SIDES = ("left", "right")
ARM_JOINTS = {s: [f"{s}_{j}_joint" for j in (
    "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
    for s in SIDES}
WAIST_JOINTS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
TORSO_LINK = "torso_link"
HAND_LINK = {"left": "L_hand_base_link", "right": "R_hand_base_link"}
WRIST_LINK = {"left": "left_wrist_yaw_link", "right": "right_wrist_yaw_link"}
# Inspire RH56DFQ mount on the wrist, from g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf
# (joints L_base_link_joint / R_base_link_joint): xyz, rpy relative to <side>_wrist_yaw_link.
HAND_MOUNT = {"left": ((0.0415, 0.0, 0.0), (0.0, 0.0, math.pi / 2)),
              "right": ((0.0415, 0.0, 0.0), (math.pi, 0.0, -math.pi / 2))}
RUBBER_HAND_LINKS = ("left_rubber_hand", "right_rubber_hand")
# Points in the hand-base frame. The palm point is the one the press episode used (centre of the palm surface).
PALM_POINT = np.array([-0.025, -0.075, 0.0])
FINGERTIP_POINT = np.array([-0.005, -0.215, 0.0])      # tip of the stretched middle finger (Inspire URDF)
HAND_COM = np.array([0.0, -0.085, 0.0])                # Inspire URDF: 0.128 m along the forearm from the wrist yaw joint
G = 9.81


def rpy_matrix(r, p, y) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_rot(a, q) -> np.ndarray:
    x, y, z = a
    c, s = np.cos(q), np.sin(q)
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


class G1Kin:
    def __init__(self, urdf: str | Path, hand_mass_kg: float = 0.54) -> None:
        """hand_mass_kg: mass of one Inspire hand for the gravity model (replaces the URDF's rubber hand)."""
        root = ET.parse(str(urdf)).getroot()
        self.mass, self.com = {}, {}
        for link in root.findall("link"):
            i = link.find("inertial")
            if i is not None and link.get("name") not in RUBBER_HAND_LINKS:
                o = i.find("origin")
                self.mass[link.get("name")] = float(i.find("mass").get("value"))
                self.com[link.get("name")] = np.array(
                    [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
        self.joints = {}
        for j in root.findall("joint"):
            if j.get("type") == "floating":
                continue
            o = j.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            ax, lim = j.find("axis"), j.find("limit")
            self.joints[j.get("name")] = dict(
                name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"),
                child=j.find("child").get("link"), R0=rpy_matrix(*rpy), p0=np.array(xyz),
                axis=np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else None,
                lo=float(lim.get("lower")) if lim is not None and lim.get("lower") else -np.inf,
                hi=float(lim.get("upper")) if lim is not None and lim.get("upper") else np.inf)
        links = {d["child"] for d in self.joints.values()}
        for side in SIDES:                                    # URDF without the Inspire hand: add its base link
            if HAND_LINK[side] not in links:
                xyz, rpy = HAND_MOUNT[side]
                self.joints[f"{side}_inspire_mount"] = dict(
                    name=f"{side}_inspire_mount", type="fixed", parent=WRIST_LINK[side], child=HAND_LINK[side],
                    R0=rpy_matrix(*rpy), p0=np.array(xyz), axis=None, lo=-np.inf, hi=np.inf)
                self.mass[HAND_LINK[side]] = float(hand_mass_kg)
                self.com[HAND_LINK[side]] = HAND_COM.copy()
        self.parent_joint = {d["child"]: n for n, d in self.joints.items()}
        child_links = set(self.parent_joint)
        self.root_link = next(d["parent"] for d in self.joints.values() if d["parent"] not in child_links
                              and self._is_ancestor(d["parent"], HAND_LINK["left"]))
        # only the chain root -> hands (and what hangs on it rigidly) is evaluated; the legs are skipped
        keep = set()
        for side in SIDES:
            link = HAND_LINK[side]
            while link in self.parent_joint:
                keep.add(self.parent_joint[link])
                link = self.joints[self.parent_joint[link]]["parent"]
        self.order = []
        stack = [self.root_link]
        children = {}
        for n, d in self.joints.items():
            children.setdefault(d["parent"], []).append(n)
        while stack:
            for jn in children.get(stack.pop(), []):
                if jn in keep:
                    self.order.append(jn)
                    stack.append(self.joints[jn]["child"])
        self.subtree = {}                                     # joint -> links moved by it (within the kept chain)
        for jn in reversed(self.order):
            out = [self.joints[jn]["child"]]
            for cj in children.get(self.joints[jn]["child"], []):
                if cj in keep:
                    out += self.subtree[cj]
            self.subtree[jn] = out

    def _is_ancestor(self, link: str, of: str) -> bool:
        while of in self.parent_joint:
            of = self.joints[self.parent_joint[of]]["parent"]
            if of == link:
                return True
        return False

    def limits(self, name: str, margin: float = 0.0) -> tuple[float, float]:
        return self.joints[name]["lo"] + margin, self.joints[name]["hi"] - margin

    def ancestors(self, link: str) -> list[str]:
        out = []
        while link in self.parent_joint:
            j = self.joints[self.parent_joint[link]]
            if j["type"] != "fixed":
                out.append(j["name"])
            link = j["parent"]
        return out[::-1]

    # ------------------------------------------------------------------ forward kinematics

    def fk(self, q: dict, T_root=None) -> dict:
        """q: joint name -> angle [rad] (missing = 0).
        Returns {'R': link -> 3x3, 'p': link -> 3, 'jp': joint -> origin, 'ja': joint -> axis}."""
        T_root = np.eye(4) if T_root is None else np.asarray(T_root, float)
        R, p, jp, ja = {self.root_link: T_root[:3, :3]}, {self.root_link: T_root[:3, 3]}, {}, {}
        for jn in self.order:
            j = self.joints[jn]
            Rp, pp = R[j["parent"]], p[j["parent"]]
            Rj = Rp @ j["R0"]
            pj = pp + Rp @ j["p0"]
            if j["type"] == "fixed" or j["axis"] is None:
                R[j["child"]], p[j["child"]] = Rj, pj
                continue
            jp[jn], ja[jn] = pj, Rj @ j["axis"]
            R[j["child"]], p[j["child"]] = Rj @ axis_rot(j["axis"], q.get(jn, 0.0)), pj
        return {"R": R, "p": p, "jp": jp, "ja": ja}

    def link_pose(self, k: dict, link: str) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = k["R"][link], k["p"][link]
        return T

    def hand_point(self, k: dict, side: str, point=PALM_POINT) -> np.ndarray:
        return k["p"][HAND_LINK[side]] + k["R"][HAND_LINK[side]] @ np.asarray(point, float)

    def palm(self, k: dict, side: str, point=PALM_POINT):
        """Palm point, the direction the back of the hand faces (hand x axis; up = palm down) and the
        finger direction (hand -y axis)."""
        R = k["R"][HAND_LINK[side]]
        return k["p"][HAND_LINK[side]] + R @ point, R[:, 0], -R[:, 1]

    def jacobian(self, k: dict, side: str, joints: list[str], point=PALM_POINT) -> np.ndarray:
        """6 x n geometric Jacobian of the palm point for `joints` (zero column if not an ancestor)."""
        pt = self.palm(k, side, point)[0]
        anc = set(self.ancestors(HAND_LINK[side]))
        J = np.zeros((6, len(joints)))
        for i, jn in enumerate(joints):
            if jn in anc:
                J[:3, i] = np.cross(k["ja"][jn], pt - k["jp"][jn])
                J[3:, i] = k["ja"][jn]
        return J

    def gravity_torques(self, k: dict, joints: list[str], g_dir=(0.0, 0.0, -1.0)) -> np.ndarray:
        """Torque each joint's motor must supply to hold the pose against gravity [N m].
        g_dir: direction of gravity in the frame of T_root."""
        g = G * np.asarray(g_dir, float)
        out = np.zeros(len(joints))
        for i, jn in enumerate(joints):
            a, pj = k["ja"][jn], k["jp"][jn]
            for link in self.subtree[jn]:
                m = self.mass.get(link)
                if m:
                    c = k["p"][link] + k["R"][link] @ self.com[link]
                    out[i] -= m * g @ np.cross(a, c - pj)
        return out

    # ------------------------------------------------------------------ inverse kinematics

    def palm_errors(self, k: dict, targets: dict, normal, heading, point=PALM_POINT) -> dict:
        """Per side: position error [m], palm tilt off `normal` [rad], finger direction off `heading` [rad]
        (measured about the normal)."""
        normal, heading = np.asarray(normal, float), np.asarray(heading, float)
        out = {}
        for s, tgt in targets.items():
            pt, nx, fing = self.palm(k, s, point)
            f = fing - normal * (fing @ normal)
            yaw = math.atan2(float(normal @ np.cross(f, heading)), float(f @ heading))
            out[s] = (float(np.linalg.norm(np.asarray(tgt, float) - pt)),
                      math.acos(float(np.clip(nx @ normal, -1.0, 1.0))), abs(yaw))
        return out

    def solve_palms(self, q: dict, targets: dict, joints: list[str], normal, heading, T_root=None,
                    iters: int = 300, tol_pos: float = 0.001, tol_tilt: float = 0.01, tol_yaw: float = 0.03,
                    damp: float = 0.03, yaw_weight: float = 0.3, max_step: float = 0.10, margin: float = 0.0,
                    point=PALM_POINT, rest: dict | None = None, rest_gain: float = 0.1,
                    limits: dict | None = None) -> tuple[dict, dict]:
        """Move the palm points to `targets` {side: xyz}, hand x axis along `normal` (palm facing against it)
        and the fingers along `heading`. Damped least squares from the seed `q`; only `joints` move, inside
        their URDF limits minus `margin` (or inside `limits` {joint: (lo, hi)} where given). `rest`
        {joint: angle} is pulled towards in the null space of the palm task (it decides the elbow position,
        which the task leaves free).
        Returns (q, info): info = {'ok', 'iterations', 'errors': {side: (pos m, tilt rad, yaw rad)}}."""
        q = dict(q)
        normal = np.asarray(normal, float)
        heading = np.asarray(heading, float)
        P = np.eye(3) - np.outer(normal, normal)
        lim = [(limits or {}).get(jn) or self.limits(jn, margin) for jn in joints]
        for jn, (lo, hi) in zip(joints, lim):
            q[jn] = float(np.clip(q.get(jn, 0.0), lo, hi))
        it, errs, ok = 0, {}, False
        for it in range(iters + 1):
            k = self.fk(q, T_root)
            errs = self.palm_errors(k, targets, normal, heading, point)
            ok = all(e[0] <= tol_pos and e[1] <= tol_tilt and e[2] <= tol_yaw for e in errs.values())
            if ok or it == iters:
                break
            rows, es = [], []
            for s, tgt in targets.items():
                pt, nx, fing = self.palm(k, s, point)
                J = self.jacobian(k, s, joints, point)
                rows += [J[:3], P @ J[3:], yaw_weight * (normal @ J[3:])[None]]
                es += [np.asarray(tgt, float) - pt, P @ np.cross(nx, normal),
                       [yaw_weight * float(normal @ np.cross(fing, heading))]]
            J_all, e = np.vstack(rows), np.concatenate(es)
            qv = np.array([q[jn] for jn in joints])
            free = np.ones(len(joints), bool)
            for _ in range(4):      # a joint that sits on its limit and is pushed further out is taken out of the step
                J = J_all * free
                dq = J.T @ np.linalg.inv(J @ J.T + damp ** 2 * np.eye(len(e))) @ e
                if rest:            # exact null-space projector: the damped one leaks the pull into the palm task
                    d0 = np.array([rest_gain * (rest[jn] - q[jn]) if jn in rest else 0.0 for jn in joints]) * free
                    dq += ((np.eye(len(joints)) - np.linalg.pinv(J, rcond=1e-3) @ J) @ d0) * free
                m = np.abs(dq).max()
                if m > max_step:
                    dq *= max_step / m
                out = np.array([(qi <= lo + 1e-9 and d < 0.0) or (qi >= hi - 1e-9 and d > 0.0)
                                for qi, d, (lo, hi) in zip(qv, dq, lim)]) & free
                if not out.any():
                    break
                free &= ~out
            for jn, d, (lo, hi) in zip(joints, dq, lim):
                q[jn] = float(np.clip(q[jn] + d, lo, hi))
        return q, {"ok": ok, "iterations": it, "errors": errs}

    def ik_palms(self, q: dict, targets: dict, joints: list[str], normal, heading, T_root=None,
                 iters: int = 4, damp: float = 0.02, yaw_weight: float = 0.15, max_step: float = 0.06,
                 point=PALM_POINT, rest: dict | None = None, rest_gain: float = 0.2) -> tuple[dict, float]:
        """Incremental damped-least-squares palm IK used by `level_press` and `force_map`.
        Returns (new q, largest palm position error [m])."""
        q = dict(q)
        normal = np.asarray(normal, float)
        heading = np.asarray(heading, float)
        P = np.eye(3) - np.outer(normal, normal)
        err = 0.0
        for it in range(iters + 1):
            k = self.fk(q, T_root)
            rows, es = [], []
            err = 0.0
            for s, tgt in targets.items():
                pt, nx, fing = self.palm(k, s, point)
                J = self.jacobian(k, s, joints, point)
                e_p = np.asarray(tgt, float) - pt
                err = max(err, float(np.linalg.norm(e_p)))
                rows += [J[:3], P @ J[3:], yaw_weight * (normal @ J[3:])[None]]
                es += [e_p, P @ np.cross(nx, normal), [yaw_weight * float(normal @ np.cross(fing, heading))]]
            if it == iters:
                break
            J, e = np.vstack(rows), np.concatenate(es)
            Jp = J.T @ np.linalg.inv(J @ J.T + damp ** 2 * np.eye(len(e)))
            dq = Jp @ e
            if rest:
                d0 = np.array([rest_gain * (rest[jn] - q.get(jn, 0.0)) if jn in rest else 0.0 for jn in joints])
                dq += (np.eye(len(joints)) - Jp @ J) @ d0
            m = np.abs(dq).max()
            if m > max_step:
                dq *= max_step / m
            for jn, d in zip(joints, dq):
                lo, hi = self.limits(jn)
                q[jn] = float(np.clip(q.get(jn, 0.0) + d, lo, hi))
        return q, err
