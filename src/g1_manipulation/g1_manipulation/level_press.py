"""Levelling press: press a batt that already lies in the box, but not level, down to the frame-top plane.

No simulator in here (numpy + g1_manipulation/kin.py only). The robot is reached through `RobotIO`, which
both a simulation adapter and a real-robot ROS 2 adapter implement.

What it does
  1. Press points: a grid over the box opening (default 3 rows x 2 side columns + the centre = 7), each
     assigned to the hand on its side. Two points of one row are pressed together, one per hand.
  2. Per press: move above the point, stand still, tare the force signals, then descend along the plane
     normal under supervision. Contact = the finger force sensors (or the arm force estimate) rise.
     The descent stops when the MEASURED palm (forward kinematics of measured joint angles, not the
     command) is `depth` below the plane, or a force reaches its stop threshold. Hold, back off if a
     force keeps rising, retract.
  3. Passes: a point is finished when the hand finds its surface level on arrival (palm height at first
     contact minus `touch_offset`, within `level_tol` of the plane) and reaches depth. A point that stood
     proud is visited again in the next pass; if it has sprung back it is pressed `depth_step` deeper.
     A point that stopped on force is left for the next pass, after its neighbours were pressed; after
     `max_force_stops` it is reported as blocked instead of pushing harder.

Signals
  * depth:   palm point from measured waist + arm joint angles.
  * force:   arm force along the plane normal from measured arm joint torques (tau_est on the G1) minus
             the gravity model, tared at standstill above every point. This is the limit that binds.
  * fingers: Inspire per-actuator force [g], tared. Used for contact detection and as an overload trip.
             A flat hand puts only a small part of the load through the finger actuators.

Frames: one "work frame" for the plane, the outline and the pelvis pose (RobotIO.base_pose()).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable, Protocol

import numpy as np

from .kin import ARM_JOINTS, PALM_POINT, SIDES, G1Kin

FINGERS = ("pinky", "ring", "middle", "index", "thumb_bend", "thumb_rotate")   # Inspire register order
FINGERTIP = (0.0, -0.11, 0.0)    # from the palm centre to the fingertips of the flat hand, hand-base frame [m]


class RobotIO(Protocol):
    """What the algorithm needs from a robot. Joint names are the G1 URDF's."""
    dt: float                                         # control period [s]

    def base_pose(self) -> np.ndarray: ...            # 4x4 pelvis pose in the work frame
    def read_joints(self) -> dict: ...                # measured waist + arm joint angles [rad]
    def read_joint_torques(self) -> dict: ...         # measured / estimated motor torques [N m], same joints
    def read_finger_forces(self) -> dict: ...         # {side: 6 values [g]} in FINGERS order
    def command_joints(self, q: dict) -> None: ...    # position targets for the joints in q
    def set_hand_angles(self, side: str, angles) -> None: ...   # Inspire angles 0..1000, 1000 = open
    def tick(self) -> None: ...                       # wait one control period


@dataclass
class LevelPressCfg:
    # --- task ---
    depth: float = 0.005            # palm must reach this far below the plane [m]
    depth_step: float = 0.010       # added when a point is found proud again on a later pass
    depth_max: float = 0.030        # never press deeper than this below the plane
    level_tol: float = 0.004        # surface height above the plane that counts as level [m]
    touch_offset: float = 0.0025    # height of the hand's reference (lower of palm centre and fingertips) above a
    #                                 flat surface at first touch [m]: curled fingertips and the thumb reach below
    #                                 the palm plane. Calibrate per hand posture by lowering the hand onto a flat
    #                                 board (simulation: 2.4 mm on level wool at the box centre).
    max_passes: int = 3
    max_force_stops: int = 2        # force stops at one point before it is reported as blocked
    # --- force limits (parameters) ---
    arm_force_limit: float = 30.0   # N per hand along the plane normal: never exceed -> abort the press
    arm_force_stop: float = 24.0    # N: stop descending here (margin for overshoot)
    finger_limit_g: float = 800.0   # g per finger actuator (tared): never exceed
    finger_stop_g: float = 600.0    # g: stop descending here
    arm_contact: float = 3.0        # N: contact seen by the arm (e.g. the wrist touches first)
    finger_contact_g: float = 20.0  # g, sum over the six actuators (tared): contact seen by the fingers
    contact_ticks: int = 2          # consecutive ticks above the finger contact threshold
    arm_contact_ticks: int = 4      # ... above the arm contact threshold (slower signal, more disturbance)
    # --- motion ---
    transit_height: float = 0.09    # palm height above the plane for moves between points [m]
    v_transit: float = 0.25         # m/s between points
    w_transit: float = 1.2          # rad/s: joint speed limit for moves between points
    max_ik_err: float = 0.02        # m: stop a descent if the commanded pose cannot be reached
    v_approach: float = 0.06        # m/s descending before contact
    v_press: float = 0.03           # m/s after contact
    accel: float = 0.4              # m/s^2 ramp of the descent speed
    settle_time: float = 0.25       # s standing still before the tare
    tare_ticks: int = 5
    hold_time: float = 0.3          # s at the stop depth
    backoff_step: float = 0.001     # m per tick the command is raised while a force is above its stop value
    max_cmd_lead: float = 0.06      # m the command may run ahead of the measured palm (arm sag under load)
    # --- press points ---
    rows: int = 3
    centre: bool = True
    inset_near: float = 0.17        # palm centre from the near wall (keeps wrists clear of the near timber)
    inset_far: float = 0.12         # ... from the far wall (fingers reach ~0.11 m beyond the palm centre)
    inset_side: float = 0.07
    reach_max: float = 0.52         # max forward distance of a palm centre from the pelvis [m]
    centre_hand: str = "right"
    # --- hand ---
    hand_angles: tuple = (910, 910, 910, 910, 0, 1000)   # slightly curled fingers, thumb folded away
    use_waist: bool = True          # waist pitch helps the far row (null-space pull back to upright)


@dataclass
class Point:
    name: str
    uv: tuple                       # plane coordinates [m]: u away from the robot, v to its left
    pos: np.ndarray                 # on the plane, work frame
    side: str
    row: int
    moved_mm: float = 0.0           # pulled back by this much to stay in reach
    depth: float = 0.0              # current target depth
    status: str = "open"            # open | done | blocked
    force_stops: int = 0
    records: list = field(default_factory=list)


class LevelPress:
    def __init__(self, io: RobotIO, kin: G1Kin, plane_point, plane_normal, outline, cfg: LevelPressCfg | None = None,
                 observer: Callable | None = None):
        self.io, self.kin, self.cfg = io, kin, cfg or LevelPressCfg()
        self.p0 = np.asarray(plane_point, float)
        self.n = np.asarray(plane_normal, float) / np.linalg.norm(plane_normal)
        self.observer = observer or (lambda event, data: None)
        self.T = np.asarray(io.base_pose(), float)
        fwd = self.T[:3, 0] - self.n * (self.n @ self.T[:3, 0])          # robot forward, in the plane
        self.e1 = fwd / np.linalg.norm(fwd)
        self.e2 = np.cross(self.n, self.e1)                               # robot left, in the plane
        self.joints = ARM_JOINTS["left"] + ARM_JOINTS["right"] + (["waist_pitch_joint"] if self.cfg.use_waist else [])
        self.rest = {"waist_pitch_joint": 0.0} if self.cfg.use_waist else None
        self.points = self._plan(np.asarray(outline, float))
        self.records, self.status = [], {"phase": "idle"}
        self.q_cmd, self.cmd = {}, {}
        self.r0 = {s: np.zeros(4) for s in SIDES}
        self.f0 = {s: np.zeros(6) for s in SIDES}
        self.max_ik_err = 0.0
        self._solved = {}
        self.n_ticks, self.trace = 0, []       # trace rows: t, pass, point, state, h, h_cmd [mm], F [N], fingers [g]
        self.sag = {s: 0.0 for s in SIDES}     # command height minus measured height at the last standstill

    # ------------------------------------------------------------------ press points
    def _plan(self, outline) -> list[Point]:
        c = self.cfg
        rel = outline - self.p0
        u, v = rel @ self.e1, rel @ self.e2
        u0, u1, v0, v1 = u.min(), u.max(), v.min(), v.max()
        self.outline_uv = (float(u0), float(u1), float(v0), float(v1))
        fwd = self.T[:3, 0]
        u_far = u1 - c.inset_far
        over = (self.p0 + u_far * self.e1 - self.T[:3, 3]) @ fwd - c.reach_max
        self.far_row_moved = max(0.0, float(over / (self.e1 @ fwd)))       # far row pulled back to stay in reach
        u_far -= self.far_row_moved
        us = np.linspace(u_far, u0 + c.inset_near, c.rows) if c.rows > 1 else [(u0 + u_far) / 2]
        names = ["far", "mid", "near"] if c.rows == 3 else [f"row{i}" for i in range(c.rows)]
        pts = []

        def add(name, uu, vv, side, row):
            pos = self.p0 + uu * self.e1 + vv * self.e2
            pts.append(Point(name, (round(float(uu), 4), round(float(vv), 4)), pos, side, row,
                             moved_mm=round(1000 * self.far_row_moved, 1) if row == 0 and c.rows > 1 else 0.0,
                             depth=c.depth))

        for i, uu in enumerate(us):
            add(f"{names[i]}_left", uu, v1 - c.inset_side, "left", i)
            add(f"{names[i]}_right", uu, v0 + c.inset_side, "right", i)
        if c.centre:
            add("centre", min((u0 + u1) / 2, u_far), (v0 + v1) / 2, c.centre_hand, c.rows)
        return pts

    def _moves(self, pts: list[Point]) -> list[dict]:
        """Group points into moves: the two points of one row are pressed together, one per hand."""
        rows = {}
        for p in pts:
            rows.setdefault(p.row, []).append(p)
        moves = []
        for group in rows.values():
            m = {}
            for p in group:
                if p.side in m:
                    moves.append(m)
                    m = {}
                m[p.side] = p
            moves.append(m)
        return moves

    # ------------------------------------------------------------------ measurement
    def _measure(self):
        q, tau = self.io.read_joints(), self.io.read_joint_torques()
        k = self.kin.fk(q, self.T)
        fing = self.io.read_finger_forces()
        out = {}
        for s in SIDES:
            pos = self.kin.palm(k, s)[0]
            j4 = ARM_JOINTS[s][:4]                                    # shoulder x3 + elbow
            resid = np.array([tau[j] for j in j4]) - self.kin.gravity_torques(k, j4, self._g_dir())
            jn = self.n @ self.kin.jacobian(k, s, j4)[:3]             # d(height)/d(joint)
            d = resid - self.r0[s]
            tip = self.kin.palm(k, s, PALM_POINT + FINGERTIP)[0]      # same palm plane, at the fingertips
            out[s] = {"pos": pos, "h": float(self.n @ (pos - self.p0)), "h_tip": float(self.n @ (tip - self.p0)),
                      "resid": resid, "F": float(-(jn @ d) / (jn @ jn)),   # N the hand pushes into the plane
                      "fing_raw": np.asarray(fing[s], float), "fing": np.asarray(fing[s], float) - self.f0[s]}
        self._k, self._tau = k, tau
        return out

    def _g_dir(self):
        return (0.0, 0.0, -1.0)      # work frame z is up (sim: world; robot: level pelvis frame, or use the IMU)

    def _force_check(self, side) -> float:
        """Cross-check for the log: a 3D force at the palm point fitted to all 7 arm joints, its normal
        component [N]. (The estimate used for control assumes a force along the normal and 4 joints.)"""
        j7 = ARM_JOINTS[side]
        resid = np.array([self._tau[j] for j in j7]) - self.kin.gravity_torques(self._k, j7, self._g_dir())
        r0 = getattr(self, "_r07", {}).get(side, np.zeros(7))
        f = -np.linalg.lstsq(self.kin.jacobian(self._k, side, j7)[:3].T, resid - r0, rcond=None)[0]
        return float(self.n @ f)

    def _tare(self, sides):
        c = self.cfg                 # the caller has let the arm come to rest
        acc = {s: [np.zeros(4), np.zeros(6), np.zeros(7)] for s in sides}
        self.r0.update({s: np.zeros(4) for s in sides})
        for _ in range(c.tare_ticks):
            self._tick()
            m = self._measure()
            for s in sides:
                acc[s][0] += m[s]["resid"] / c.tare_ticks
                acc[s][1] += m[s]["fing_raw"] / c.tare_ticks
                j7 = ARM_JOINTS[s]
                acc[s][2] += (np.array([self._tau[j] for j in j7])
                              - self.kin.gravity_torques(self._k, j7, self._g_dir())) / c.tare_ticks
        self._r07 = getattr(self, "_r07", {})
        for s in sides:
            self.r0[s], self.f0[s], self._r07[s] = acc[s]

    # ------------------------------------------------------------------ motion
    def _tick(self):
        self.io.tick()
        self.n_ticks += 1

    def _send(self, seed: dict | None = None):
        """IK the commanded palm positions and send the joint targets. Seeded from the last command
        (continuous path), or from `seed`."""
        self.q_cmd, err = self.kin.ik_palms(seed or self.q_cmd, self.cmd, self.joints, self.n, self.e1, self.T,
                                            rest=self.rest)
        self.max_ik_err = max(self.max_ik_err, err)
        self.io.command_joints({j: self.q_cmd[j] for j in self.joints})
        return err

    def _solve(self, cmd: dict) -> tuple[dict, float]:
        """Joint configuration for palm positions `cmd`, solved from one fixed seed posture. Every pose
        between presses comes from here, so the arm always takes the same branch for the same point."""
        key = tuple(round(float(v), 4) for s in SIDES for v in cmd[s])
        if key not in self._solved:
            q = dict(self.q_cmd)
            q.update(self.seed)
            err = np.inf
            for _ in range(60):          # until the posture stops moving, null space included
                q_new, err = self.kin.ik_palms(q, cmd, self.joints, self.n, self.e1, self.T, rest=self.rest)
                step = max(abs(q_new[j] - q[j]) for j in self.joints)
                q = q_new
                if step < 1e-4:
                    break
            self._solved[key] = (q, err)
        q, err = self._solved[key]
        return dict(q), err

    def _goto(self, targets: dict, speed: float, phase: str):
        """Straight palm path to `targets` (hands not named stay put). The IK of each tick is seeded from a
        blend between the configuration we are in and the freshly solved end configuration."""
        start = {s: self.cmd[s].copy() for s in targets}
        end = dict(self.cmd)
        end.update({s: np.asarray(targets[s], float) for s in targets})
        q0, (q1, err1) = dict(self.q_cmd), self._solve(end)
        self.max_ik_err = max(self.max_ik_err, err1)
        dist = max(np.linalg.norm(end[s] - start[s]) for s in targets)
        dq = max(abs(q1[j] - q0[j]) for j in self.joints)
        n = max(3, int(np.ceil(1.5 * max(dist / speed, dq / self.cfg.w_transit) / self.io.dt)))   # cosine profile
        self.status = {"phase": phase}
        for i in range(1, n + 1):
            a = 0.5 - 0.5 * np.cos(np.pi * i / n)
            for s in targets:
                self.cmd[s] = (1 - a) * start[s] + a * end[s]
            seed = dict(self.q_cmd)
            seed.update({j: (1 - a) * q0[j] + a * q1[j] for j in self.joints})
            self._send(seed)
            self._tick()
        return err1

    def _cmd_height(self, side: str) -> float:
        """Height of the palm in the commanded joint configuration (not the Cartesian target)."""
        return float(self.n @ (self.kin.palm(self.kin.fk(self.q_cmd, self.T), side)[0] - self.p0))

    def _at(self, p: Point, height: float) -> np.ndarray:
        return p.pos + height * self.n

    def _transit(self, side: str) -> float:
        return self.cfg.transit_height + self.sag[side]

    def start(self):
        """Read the robot, set the hand posture, take over from the measured pose."""
        for s in SIDES:
            self.io.set_hand_angles(s, self.cfg.hand_angles)
        self.q_cmd = dict(self.io.read_joints())
        self.seed = {f"{s}_{j}_joint": (-v if s == "right" and j == "shoulder_roll" else v) for s in SIDES
                     for j, v in (("shoulder_pitch", -0.4), ("shoulder_roll", 0.2), ("shoulder_yaw", 0.0),
                                  ("elbow", 1.0), ("wrist_roll", 0.0), ("wrist_pitch", 0.0), ("wrist_yaw", 0.0))}
        self.seed["waist_pitch_joint"] = 0.0
        k = self.kin.fk(self.q_cmd, self.T)
        self.cmd = {s: self.kin.palm(k, s)[0].copy() for s in SIDES}

    def start_targets(self) -> dict:
        """Palm positions above the first move (for a test that has to place the robot somewhere)."""
        m = self._moves(self.points)[0]
        h = self.cfg.transit_height
        tg = {s: self._at(p, h) for s, p in m.items()}
        for s in SIDES:
            if s not in tg:
                other = next(iter(m.values()))
                tg[s] = self._at(other, h) + (0.3 if s == "left" else -0.3) * self.e2
        return tg

    # ------------------------------------------------------------------ one press move
    def _press(self, move: dict, n_pass: int) -> list[dict]:
        c, dt = self.cfg, self.io.dt
        sides = list(move)
        # 1. above the points: up to transit height where we are, then across.
        up = {s: self.cmd[s] + (self._transit(s) - self.n @ (self.cmd[s] - self.p0)) * self.n for s in SIDES}
        if max(np.linalg.norm(up[s] - self.cmd[s]) for s in SIDES) > 1e-3:
            self._goto(up, c.v_transit, "lift")
        self._goto({s: self._at(move[s], self._transit(s)) for s in sides}, c.v_transit, "move")
        for _ in range(2):
            for _ in range(max(1, int(c.settle_time / dt))):
                self._tick()
            m = self._measure()
            for s in sides:
                self.sag[s] = float(np.clip(self._cmd_height(s) - m[s]["h"], 0.0, c.max_cmd_lead))
            if max(abs(m[s]["h"] - c.transit_height) for s in sides) < 0.005:
                break
            self._goto({s: self._at(move[s], self._transit(s)) for s in sides}, 0.1, "move")
        # 2. tare at standstill
        self.status = {"phase": "tare"}
        self._tare(sides)
        st = {s: dict(point=move[s], phase="free", v=0.0, hits={}, contact_h=None, contact_by=None, surface_h=None,
                      stop=None, stop_by=None, h_stop=None, h_min=np.inf, F_max=-np.inf, fing_max=np.zeros(6),
                      limit_exceeded=False, ik_err=0.0, target=move[s].depth,
                      h_cmd=float(self.n @ (self.cmd[s] - self.p0)),
                      cmd_lead=0.0, t0=None) for s in sides}
        for s in sides:
            self.observer("press_start", {"point": move[s].name, "side": s, "pass": n_pass, "pos": move[s].pos})
        # 3. guarded descent, 4. hold
        hold_left = None
        abort = False
        while True:
            m = self._measure()
            for s in sides:
                a, x = st[s], m[s]
                h, F, fg = x["h"], x["F"], x["fing"]
                a["h_min"], a["F_max"] = min(a["h_min"], h), max(a["F_max"], F)
                a["fing_max"] = np.maximum(a["fing_max"], fg)
                if F > c.arm_force_limit or fg.max() > c.finger_limit_g:
                    a["limit_exceeded"] = abort = True
                over = F >= c.arm_force_stop or fg.max() >= c.finger_stop_g
                if a["phase"] in ("free", "contact"):
                    if a["phase"] == "free":
                        for sig, on, ticks in (("fingers", fg.sum() >= c.finger_contact_g, c.contact_ticks),
                                               ("arm", F >= c.arm_contact, c.arm_contact_ticks)):
                            h_touch = min(h, x["h_tip"])
                            n_on, h_first = a["hits"].get(sig, (0, h_touch))
                            a["hits"][sig] = (n_on + 1, h_first if n_on else h_touch) if on else (0, h_touch)
                            if on and n_on + 1 >= ticks and a["phase"] == "free":
                                p = a["point"]
                                a.update(phase="contact", contact_h=a["hits"][sig][1], contact_by=sig)
                                a["surface_h"] = a["contact_h"] - c.touch_offset
                                # found proud again after an earlier press to depth: it sprang back -> go deeper
                                if p.records and p.records[-1]["stop"] == "depth" and a["surface_h"] > c.level_tol:
                                    p.depth = min(p.depth + c.depth_step, c.depth_max)
                                a["target"] = p.depth
                    if h <= -a["target"]:
                        a.update(phase="hold", stop="depth", h_stop=h)
                    elif over:
                        a.update(phase="hold", stop="force", h_stop=h,
                                 stop_by="arm" if F >= c.arm_force_stop else FINGERS[int(fg.argmax())])
                    elif a["h_cmd"] <= -(c.depth_max + c.max_cmd_lead) or a["h_cmd"] - h < -c.max_cmd_lead:
                        a.update(phase="hold", stop="travel", h_stop=h)
                    elif a["ik_err"] > c.max_ik_err:
                        a.update(phase="hold", stop="reach", h_stop=h)
                    else:
                        v_des = c.v_press if a["phase"] == "contact" else c.v_approach
                        a["v"] = min(v_des, a["v"] + c.accel * dt)
                        a["h_cmd"] -= a["v"] * dt
                    if a["phase"] == "hold":
                        a["v"], a["cmd_lead"] = 0.0, h - a["h_cmd"]
                elif over:                                           # holding: give way while a force is too high
                    a["h_cmd"] += c.backoff_step
                self.cmd[s] = self._at(a["point"], a["h_cmd"])
                self.trace.append((round(self.io.dt * self.n_ticks, 3), n_pass, a["point"].name, a["phase"],
                                   round(1000 * h, 2), round(1000 * a["h_cmd"], 2), round(F, 2),
                                   round(float(fg.sum()), 1), *(round(float(v), 1) for v in fg)))
            self.status = {"phase": "press", "pass": n_pass, "sides": {
                s: dict(point=st[s]["point"].name, state=st[s]["phase"], h_mm=1000 * m[s]["h"], F=m[s]["F"],
                        fing=float(m[s]["fing"].max()), stop=st[s]["stop"], target_mm=1000 * st[s]["target"])
                for s in sides}}
            if abort:
                break
            if all(st[s]["phase"] == "hold" for s in sides):
                if hold_left is None:
                    hold_left = max(1, int(c.hold_time / dt))
                hold_left -= 1
                if hold_left <= 0:
                    break
            err = self._send()
            for s in sides:
                st[s]["ik_err"] = max(st[s]["ik_err"], err)
            self._tick()
        m = self._measure()
        recs = []
        for s in sides:
            a, p = st[s], move[s]
            rec = {
                "pass": n_pass, "point": p.name, "side": s, "uv_m": p.uv,
                "target_depth_mm": round(1000 * a["target"], 1),
                "contact_height_mm": None if a["contact_h"] is None else round(1000 * a["contact_h"], 1),
                "fingertips_vs_palm_mm": round(1000 * (m[s]["h_tip"] - m[s]["h"]), 1),
                "surface_height_mm": None if a["surface_h"] is None else round(1000 * a["surface_h"], 1),
                "contact_by": a["contact_by"],
                "stop": "abort_limit" if a["limit_exceeded"] else a["stop"] or "other_hand_abort",
                "stop_by": a["stop_by"],
                "depth_at_stop_mm": None if a["h_stop"] is None else round(-1000 * a["h_stop"], 1),
                "depth_max_mm": round(-1000 * a["h_min"], 1),
                "depth_end_of_hold_mm": round(-1000 * m[s]["h"], 1),
                "peak_arm_force_N": round(a["F_max"], 1),
                "peak_finger_g": [round(float(v)) for v in a["fing_max"]],
                "force_end_of_hold_N": round(m[s]["F"], 1),
                "force_check_7joint_N": round(self._force_check(s), 1),
                "cmd_lead_mm": round(1000 * a["cmd_lead"], 1),
                "ik_err_mm": round(1000 * a["ik_err"], 1),
                "palm_end_of_hold": [round(float(v), 4) for v in m[s]["pos"]],
            }
            self.observer("press_end", rec)
            p.records.append(rec)
            recs.append(rec)
        # 5. retract
        self._goto({s: self._at(move[s], self._transit(s)) for s in sides}, c.v_transit, "retract")
        return recs

    def _judge(self, p: Point):
        r, c = p.records[-1], self.cfg
        if r["stop"] == "depth":
            sh = r["surface_height_mm"]
            p.status = "done" if sh is None or sh <= 1000 * c.level_tol else "open"
        elif r["stop"] == "force":
            p.force_stops += 1
            p.status = "blocked" if p.force_stops >= c.max_force_stops else "open"
        else:
            p.status = "blocked"

    # ------------------------------------------------------------------ the whole job
    def run(self) -> dict:
        c = self.cfg
        self.start()
        n_pass = 0
        for n_pass in range(1, c.max_passes + 1):
            todo = [p for p in self.points if p.status == "open"]
            if not todo:
                n_pass -= 1
                break
            if n_pass > 1:
                todo.sort(key=lambda p: (p.records[-1]["stop"] == "force", -(p.records[-1]["surface_height_mm"] or 0)))
                order = {p.row: i for i, p in reversed(list(enumerate(todo)))}
                todo.sort(key=lambda p: order[p.row])
            for move in self._moves(todo):
                recs = self._press(move, n_pass)
                self.records += recs
                for p in move.values():
                    self._judge(p)
        up = {s: self.cmd[s] + (self._transit(s) - self.n @ (self.cmd[s] - self.p0)) * self.n for s in SIDES}
        self._goto(up, c.v_transit, "park")
        self.status = {"phase": "done"}
        pts = [{"point": p.name, "side": p.side, "uv_m": p.uv, "moved_for_reach_mm": p.moved_mm, "status": p.status,
                "presses": len(p.records), "final_target_depth_mm": round(1000 * p.depth, 1),
                "last_surface_height_mm": p.records[-1]["surface_height_mm"] if p.records else None,
                "last_stop": p.records[-1]["stop"] if p.records else None} for p in self.points]
        peak_F = max((r["peak_arm_force_N"] for r in self.records), default=0.0)
        peak_g = max((max(r["peak_finger_g"]) for r in self.records), default=0.0)
        return {
            "passes": n_pass, "presses": self.records, "points": pts,
            "all_points_done": all(p.status == "done" for p in self.points),
            "peak_arm_force_N": peak_F, "peak_finger_g": peak_g,
            "limits": {"arm_force_limit_N": c.arm_force_limit, "arm_force_stop_N": c.arm_force_stop,
                       "finger_limit_g": c.finger_limit_g, "finger_stop_g": c.finger_stop_g},
            "limit_exceeded": bool(peak_F > c.arm_force_limit or peak_g > c.finger_limit_g
                                   or any(r["stop"] == "abort_limit" for r in self.records)),
            "max_ik_err_mm": round(1000 * self.max_ik_err, 1),
            "far_row_moved_for_reach_mm": round(1000 * self.far_row_moved, 1),
            "cfg": asdict(c),
        }
