"""Plan of the move "both hands above the batt": hand targets, reach, IK, joint limits, clearance over the
box, and the speed-limited joint trajectory. numpy only (no ROS), so it is unit-tested without a robot.

Frames: the plan is made in the table frame. The robot enters as the pose of torso_link in the table frame
(what the localizer reports) plus the measured joint angles; the pelvis pose follows from the waist angles.

Hand pose at the target: palm down (hand x axis up), fingers along the robot's heading (or along the batt
edge nearest to it), the two palm centres `hand_spacing_m` apart, left and right of the batt centre,
`height_above_batt_m` above the batt top.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .kin import ARM_JOINTS, FINGERTIP_POINT, PALM_POINT, SIDES, TORSO_LINK, WAIST_JOINTS, G1Kin

UP = np.array([0.0, 0.0, 1.0])
# joints commanded on /arm_sdk, in the order of Unitree's example: left arm, right arm, waist
CMD_JOINTS = ARM_JOINTS["left"] + ARM_JOINTS["right"] + WAIST_JOINTS
# IK seed and rest posture: upper arm forward, forearm level, palm turned down (left arm; the right is mirrored)
_SEED_LEFT = (-0.9, 0.25, 0.0, 0.9, 1.2, 0.0, 0.0)
SEED = {j: v * (1.0 if s == "left" or i in (0, 3, 5) else -1.0)
        for s in SIDES for i, (j, v) in enumerate(zip(ARM_JOINTS[s], _SEED_LEFT))}
HAND_POINTS = {"palm": PALM_POINT, "fingertip": FINGERTIP_POINT, "wrist": np.zeros(3)}


class Refused(Exception):
    """The move is not made; str(e) is the reason for the operator."""


@dataclass
class PlanParams:
    height_above_batt_m: float = 0.12      # palm centres this far above the batt top
    batt_thickness_m: float = 0.12         # batt pose = its centre; top = centre + half of this
    hand_spacing_m: float = 0.24           # distance between the two palm centres
    forward_offset_m: float = 0.0          # shift of the hand centre along the fingers (negative = nearer to the robot)
    align_with_batt: bool = False          # fingers along the batt edge nearest to the robot's heading
    out_of_reach: str = "refuse"           # refuse | shorten (same height, as far towards the batt as the arms reach)
    reach_margin_m: float = 0.03           # "shorten": stay this far inside the reach limit
    limit_margin_rad: float = 0.05         # stay this far inside every URDF joint limit
    ik_tol_m: float = 0.003                # IK must bring each palm this close
    ik_tol_deg: float = 2.0                # ... and the palm this level / the fingers this straight
    max_joint_speed: float = 0.4           # rad/s, peak of every joint on the trajectory
    min_move_s: float = 2.0                # shortest duration of one trajectory segment
    max_waist_pitch_rad: float = 0.0       # > 0: the waist may lean forward up to this if the arms alone do not reach
    check_clearance: bool = True           # refuse if a hand would pass too low over the box
    box_half_m: float = 0.32               # outer half-size of the box (the keep-out footprint)
    footprint_margin_m: float = 0.02       # the keep-out footprint is this much wider than the box
    clearance_m: float = 0.03              # hands at least this far above the batt top while over the box
    via_forward_m: float = 0.25            # raise-first waypoint: palms this far ahead of torso_link
    via_spread_rad: float = 0.8            # around-the-sides path: shoulder roll while the hands are raised
    max_tilt_deg: float = 15.0             # torso_link further off upright than this in the table frame: refuse


@dataclass
class Scene:
    T_table_torso: np.ndarray              # torso_link in the table frame
    centre: np.ndarray                     # batt centre (or its stand-in) in the table frame
    top_z: float                           # batt top in the table frame
    yaw: float = 0.0                       # yaw of the batt / box edges in the table frame
    source: str = "batt"


@dataclass
class Plan:
    joints: list
    q_start: np.ndarray
    q_goal: np.ndarray
    waypoints: list
    traj: "Trajectory"
    targets: dict                          # side -> palm target in the table frame
    heading: np.ndarray
    T_root: np.ndarray                     # pelvis in the table frame
    ahead_m: float                         # torso_link -> wanted hand centre, along the heading
    reach_m: float | None                  # largest such distance the IK reaches at this height
    short_m: float                         # hands end this far short of the wanted centre (0 unless shortened)
    ik_err_mm: dict
    clearance_m: float | None              # lowest hand point above the batt top while over the box
    waist_pitch: float | None              # commanded waist pitch if the waist leans, else None
    tau_goal: np.ndarray                   # gravity torques of `joints` at the goal [N m]
    notes: list = field(default_factory=list)


# ------------------------------------------------------------------ small helpers

def T_from_pose(pos, quat_xyzw) -> np.ndarray:
    x, y, z, w = quat_xyzw
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = pos
    return T


def inv(T: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def yaw_of(T: np.ndarray) -> float:
    return math.atan2(T[1, 0], T[0, 0])


def min_jerk(s: float) -> float:
    s = min(1.0, max(0.0, s))
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def step_weight(weight: float, target: float, dt: float, ramp_s: float) -> float:
    """One tick of the /arm_sdk blend weight towards `target`: at most dt / ramp_s per tick, inside [0, 1]."""
    step = dt / max(ramp_s, dt)
    return float(min(1.0, max(0.0, weight + min(step, max(-step, target - weight)))))


class Trajectory:
    """Rest-to-rest minimum-jerk segments through joint waypoints. Each segment lasts long enough that no
    joint is faster than v_max at its peak (1.875 x the mean speed), and at least min_segment_s."""

    def __init__(self, waypoints, v_max: float, min_segment_s: float = 2.0) -> None:
        self.wp = [np.asarray(w, float) for w in waypoints]
        self.v_max, self.min_segment_s = float(v_max), float(min_segment_s)
        self.T = []
        for a, b in zip(self.wp[:-1], self.wp[1:]):
            d = float(np.abs(b - a).max())
            self.T.append(0.0 if d < 1e-6 else max(self.min_segment_s, 1.875 * d / self.v_max))
        self.duration = float(sum(self.T))

    def sample(self, t: float) -> np.ndarray:
        t = min(max(t, 0.0), self.duration)
        for a, b, T in zip(self.wp[:-1], self.wp[1:], self.T):
            if T > 0.0 and t <= T:
                return a + min_jerk(t / T) * (b - a)
            t -= T
        return self.wp[-1].copy()

    def peak_speed(self, dt: float = 0.005) -> float:
        ts = np.arange(0.0, self.duration + dt, dt)
        q = np.array([self.sample(t) for t in ts])
        return float(np.abs(np.diff(q, axis=0)).max() / dt) if len(q) > 1 else 0.0


def feed_forward(tau_gravity, scale: float, max_tau: float = 15.0, max_tau_waist: float = 0.0) -> np.ndarray:
    """Torque feed-forward for CMD_JOINTS: scale x their gravity torques, clamped to max_tau (arm joints)
    and max_tau_waist (waist joints; 0 = none on the waist)."""
    cap = np.array([max_tau_waist if j in WAIST_JOINTS else max_tau for j in CMD_JOINTS])
    return np.clip(scale * np.asarray(tau_gravity, float), -cap, cap)


def passed_waypoints(traj: "Trajectory", t: float) -> list:
    """The waypoints of traj already reached at time t, newest first: the way back from where it is now."""
    out, t = [traj.wp[0]], min(max(t, 0.0), traj.duration)
    for w, T in zip(traj.wp[1:], traj.T):
        if t < T - 1e-9:
            break
        t -= T
        out.append(w)
    return out[::-1]


def limit_violations(kin: G1Kin, joints, q, margin: float, limits: dict | None = None) -> list[str]:
    out = []
    for jn, v in zip(joints, q):
        lo, hi = (limits or {}).get(jn) or kin.limits(jn, margin)
        if v < lo - 1e-9 or v > hi + 1e-9:
            out.append(f"{jn} {v:+.2f} rad outside [{lo:+.2f}, {hi:+.2f}]")
    return out


def hand_targets(centre_xy, z: float, heading, spacing: float) -> dict:
    """Palm targets left and right of `centre_xy`, `spacing` apart, across the finger direction `heading`."""
    left = np.array([-heading[1], heading[0]])
    return {"left": np.array([*(np.asarray(centre_xy) + 0.5 * spacing * left), z]),
            "right": np.array([*(np.asarray(centre_xy) - 0.5 * spacing * left), z])}


def pelvis_in_table(kin: G1Kin, q: dict, T_table_torso: np.ndarray) -> np.ndarray:
    return np.asarray(T_table_torso, float) @ inv(kin.link_pose(kin.fk(q), TORSO_LINK))


def path_clearance(kin: G1Kin, traj: Trajectory, joints, q_all: dict, T_root, centre_xy, yaw: float,
                   half: float, top_z: float, samples: int = 60):
    """Lowest height above top_z of a hand point (palm centre, fingertip, wrist) while it is over the
    square footprint (`half` around centre_xy, turned by yaw). Returns (height, text) or (None, "")."""
    c, s = math.cos(yaw), math.sin(yaw)
    best, where = None, ""
    for i in range(samples + 1):
        t = traj.duration * i / samples
        k = kin.fk({**q_all, **dict(zip(joints, traj.sample(t)))}, T_root)
        for side in SIDES:
            for name, pt in HAND_POINTS.items():
                p = kin.hand_point(k, side, pt)
                dx, dy = p[0] - centre_xy[0], p[1] - centre_xy[1]
                if abs(c * dx + s * dy) <= half and abs(-s * dx + c * dy) <= half:
                    h = float(p[2] - top_z)
                    if best is None or h < best:
                        best, where = h, f"{side} {name} at {t:.1f} s"
    return best, where


def reach_limit(solve, known_ok: float | None = None, hi: float = 0.9, steps: int = 8) -> float | None:
    """Largest forward distance d for which solve(d) succeeds (bisection, a few mm). None: none found."""
    lo = known_ok
    if lo is None:
        lo = next((d for d in (0.42, 0.36, 0.30, 0.24) if solve(d)), None)
        if lo is None:
            return None
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if solve(mid):
            lo = mid
        else:
            hi = mid
    return lo


# ------------------------------------------------------------------ the plan

def make_plan(kin: G1Kin, q_meas: dict, scene: Scene, p: PlanParams, kp: float = 60.0,
              waist_gain_scale: float = 4.0, gravity_ff_scale: float = 0.0, max_tau: float = 15.0,
              max_tau_waist: float = 0.0) -> Plan:
    """q_meas: measured angle of every joint in CMD_JOINTS [rad]. Raises Refused with the reason.
    kp ... max_tau_waist: the command's gains and feed-forward, only for the note on how low the hands hang."""
    if p.out_of_reach not in ("refuse", "shorten"):
        raise Refused("parameter out_of_reach must be 'refuse' or 'shorten'")
    T_tt = np.asarray(scene.T_table_torso, float)
    tilt = math.degrees(math.acos(float(np.clip(T_tt[2, 2], -1.0, 1.0))))
    if tilt > p.max_tilt_deg:
        raise Refused(f"torso_link is {tilt:.0f} deg off upright in the table frame (limit {p.max_tilt_deg:.0f}): "
                      f"the localizer pose looks wrong")
    heading = np.array([T_tt[0, 0], T_tt[1, 0]])
    heading /= np.linalg.norm(heading)
    if p.align_with_batt:
        cands = [scene.yaw + k * math.pi / 2 for k in range(4)]
        a = max(cands, key=lambda a: math.cos(a) * heading[0] + math.sin(a) * heading[1])
        heading = np.array([math.cos(a), math.sin(a)])
    heading3 = np.array([heading[0], heading[1], 0.0])
    left = np.array([-heading[1], heading[0]])
    torso_xy = T_tt[:2, 3]
    z = float(scene.top_z + p.height_above_batt_m)
    rel = np.asarray(scene.centre[:2], float) + p.forward_offset_m * heading - torso_xy
    ahead, lateral = float(rel @ heading), float(rel @ left)

    q_meas = {j: float(q_meas[j]) for j in CMD_JOINTS}
    for jn in WAIST_JOINTS:
        if abs(q_meas[jn]) > 0.5:
            raise Refused(f"{jn} is at {q_meas[jn]:+.2f} rad: straighten the waist first")
    T_root = pelvis_in_table(kin, q_meas, T_tt)
    arm_joints = ARM_JOINTS["left"] + ARM_JOINTS["right"]
    seed = {**q_meas, **SEED}
    tol = dict(tol_pos=0.5 * p.ik_tol_m, tol_tilt=math.radians(0.5 * p.ik_tol_deg), tol_yaw=math.radians(p.ik_tol_deg))

    def targets_at(d: float) -> dict:
        return hand_targets(torso_xy + d * heading + lateral * left, z, heading, p.hand_spacing_m)

    def solve(d: float, waist: bool = False, iters: int = 300):
        joints, limits, rest = arm_joints, None, SEED
        if waist:
            joints = arm_joints + ["waist_pitch_joint"]
            limits = {"waist_pitch_joint": (min(q_meas["waist_pitch_joint"], 0.0), p.max_waist_pitch_rad)}
            rest = {**SEED, "waist_pitch_joint": q_meas["waist_pitch_joint"]}
        return kin.solve_palms(seed, targets_at(d), joints, UP, heading3, T_root, iters=iters,
                               margin=p.limit_margin_rad, rest=rest, limits=limits, **tol)

    waist_ok = p.max_waist_pitch_rad > 0.0

    def solve_any(d: float, iters: int = 300):
        """Arms only; the waist leans only if that fails and it is allowed."""
        q, info = solve(d, iters=iters)
        if not info["ok"] and waist_ok:
            q2, info2 = solve(d, True, iters)
            if info2["ok"]:
                return q2, info2
        return q, info

    notes, short = [], 0.0
    q, info = solve_any(ahead)
    reach = reach_limit(lambda d: solve_any(d, 150)[1]["ok"], ahead if info["ok"] else None)
    where = (f"{scene.source} centre is {ahead:.2f} m ahead of torso_link"
             + (f" and {abs(lateral):.2f} m to the {'left' if lateral > 0 else 'right'}" if abs(lateral) > 0.02 else ""))
    if not info["ok"]:
        errs = ", ".join(f"{s} palm {e[0] * 1000:.0f} mm off" for s, e in info["errors"].items())
        if reach is None:
            raise Refused(f"no IK solution for palms-down hands at this height in front of the robot ({where}, "
                          f"palms {z - T_tt[2, 3]:+.2f} m relative to torso_link; {errs})")
        if ahead <= reach:
            at_limit = [jn for jn in arm_joints
                        if min(q[jn] - kin.limits(jn, p.limit_margin_rad)[0],
                               kin.limits(jn, p.limit_margin_rad)[1] - q[jn]) < 1e-3]
            raise Refused(f"IK did not converge inside the joint limits ({where}; {errs}"
                          + (f"; at their limit: {', '.join(at_limit)}" if at_limit else "") + ")")
        need = ahead - reach + p.reach_margin_m
        if p.out_of_reach != "shorten":
            raise Refused(f"out of reach: {where}, the palms reach {reach:.2f} m at this height"
                          f"{' with the waist leaning' if waist_ok else ''}: move {need:.2f} m closer "
                          f"(or set out_of_reach: shorten to stop the hands {need:.2f} m short)")
        d = reach - p.reach_margin_m
        q, info = solve_any(d)
        if not info["ok"]:
            raise Refused(f"IK did not converge {p.reach_margin_m:.2f} m inside the reach limit ({where})")
        short = ahead - d
        notes.append(f"out of reach ({where}, reach {reach:.2f} m): the hands stop {short:.2f} m short of the "
                     f"{scene.source} centre, at the same height")

    used_waist = abs(q["waist_pitch_joint"] - q_meas["waist_pitch_joint"]) > 1e-3
    q_start = np.array([q_meas[j] for j in CMD_JOINTS])
    q_goal = np.array([q.get(j, q_meas[j]) for j in CMD_JOINTS])
    limits = {jn: (-0.52, 0.52) for jn in WAIST_JOINTS}          # the waist stays where it is (or leans as planned)
    bad = limit_violations(kin, CMD_JOINTS, q_goal, p.limit_margin_rad, limits)
    if bad:
        raise Refused("joint limit: " + "; ".join(bad))

    targets = targets_at(ahead - short)

    def as_q(sol: dict) -> np.ndarray:
        return np.array([sol.get(j, q_meas[j]) for j in CMD_JOINTS])

    def via_raise_first():
        """Raise the hands close to the body, then move them forward at the target height."""
        t = hand_targets(torso_xy + p.via_forward_m * heading + lateral * left, z, heading, p.hand_spacing_m)
        qv, iv = kin.solve_palms(seed, t, arm_joints, UP, heading3, T_root, margin=p.limit_margin_rad, rest=SEED, **tol)
        return [q_start, as_q(qv), q_goal] if iv["ok"] else None

    def via_around_the_sides(extra: float):
        """Spread the arms where they are, raise them spread (the goal pose with more shoulder roll, so the
        hands are outside the box outline), then bring the hands in over the box."""
        spread, wide = dict(q_meas), dict(zip(CMD_JOINTS, q_goal))
        for s, sign in (("left", 1.0), ("right", -1.0)):
            jn = f"{s}_shoulder_roll_joint"
            lo, hi = kin.limits(jn, p.limit_margin_rad)
            spread[jn] = float(np.clip(sign * max(sign * q_meas[jn], p.via_spread_rad + extra), lo, hi))
            wide[jn] = float(np.clip(wide[jn] + sign * (p.via_spread_rad + 2.0 * extra), lo, hi))
        return [q_start, as_q(spread), as_q(wide), q_goal]

    candidates = [("raise-first", via_raise_first)] + [
        (f"around-the-sides (shoulder roll {p.via_spread_rad + e:.1f} rad)", lambda e=e: via_around_the_sides(e))
        for e in (0.0, 0.1, 0.2)]
    waypoints = [q_start, q_goal]
    traj = Trajectory(waypoints, p.max_joint_speed, p.min_move_s)
    clearance = None
    if p.check_clearance:
        args = (scene.centre[:2], scene.yaw, p.box_half_m + p.footprint_margin_m, scene.top_z)
        clearance, at = path_clearance(kin, traj, CMD_JOINTS, q_meas, T_root, *args)
        if clearance is not None and clearance < p.clearance_m:
            direct, found = (clearance, at), False
            for name, make in candidates:
                wp = make()
                if wp is None:
                    continue
                t2 = Trajectory(wp, p.max_joint_speed, p.min_move_s)
                c2, at2 = path_clearance(kin, t2, CMD_JOINTS, q_meas, T_root, *args)
                if c2 is None or c2 >= p.clearance_m:
                    waypoints, traj, clearance, at, found = wp, t2, c2, at2, True
                    notes.append(f"path: {name}, {len(wp) - 2} waypoint(s); the direct path would pass "
                                 f"{direct[0] * 1000:+.0f} mm relative to the {scene.source} top inside the box outline")
                    break
            if not found:
                raise Refused(f"no clear path over the box edge: on the direct path the {direct[1]} is "
                              f"{direct[0] * 1000:+.0f} mm relative to the {scene.source} top inside the box outline "
                              f"(need {p.clearance_m * 1000:.0f} mm above it), and neither raising the hands first "
                              f"nor going around the sides clears it. Are the hands already in or under the box?")

    k_goal = kin.fk({**q_meas, **dict(zip(CMD_JOINTS, q_goal))}, T_root)
    tau = kin.gravity_torques(k_goal, CMD_JOINTS)
    gains = np.array([kp * (waist_gain_scale if j in WAIST_JOINTS else 1.0) for j in CMD_JOINTS])
    q_sag = q_goal - (tau - feed_forward(tau, gravity_ff_scale, max_tau, max_tau_waist)) / gains
    k_sag = kin.fk({**q_meas, **dict(zip(CMD_JOINTS, q_sag))}, T_root)
    droop = max(float(kin.hand_point(k_goal, s)[2] - kin.hand_point(k_sag, s)[2]) for s in SIDES)
    i_waist = CMD_JOINTS.index("waist_pitch_joint")
    notes.append(f"gravity model: each shoulder pitch holds {abs(tau[0]):.1f} N m, the waist pitch {abs(tau[i_waist]):.1f} N m; "
                 f"with kp {kp:.0f} (waist {kp * waist_gain_scale:.0f}) and {gravity_ff_scale * 100:.0f} % torque "
                 f"feed-forward the palms are expected to hang {droop * 1000:.0f} mm below the commanded height")
    errs = {s: round(e[0] * 1000, 2) for s, e in kin.palm_errors(k_goal, targets, UP, heading3).items()}
    return Plan(joints=list(CMD_JOINTS), q_start=q_start, q_goal=q_goal, waypoints=waypoints, traj=traj,
                targets=targets, heading=heading3, T_root=T_root, ahead_m=ahead, reach_m=reach, short_m=short,
                ik_err_mm=errs, clearance_m=clearance,
                waist_pitch=float(q["waist_pitch_joint"]) if used_waist else None, tau_goal=tau, notes=notes)
