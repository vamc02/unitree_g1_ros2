"""Walk-to-box logic: goal pose, P controller, limits and every stop rule (no ROS in here, so it is unit tested).

Everything is planar and in the table frame (the localizer's world frame): a pose is (x, y, yaw), metres and
radians. The robot pose is the localizer's ~/robot_pose (torso_link). The command is (vx, vy, wz) in the
robot's own heading frame: x forward, y to the robot's left, wz counter-clockwise, m/s and rad/s.

Goal: the robot stands `standoff_m` in front of one outer face of the box and looks at the box centre.
The box is nearly square, so its detected yaw is only trusted modulo 90 deg: the four faces are the
candidates and `approach` picks one (auto = the face nearest to the robot when the walk starts).

State machine:  IDLE --start()--> WALKING --in tolerance--> SETTLING --still in tolerance--> ARRIVED
                                     ^-- worse than the redo tolerance, retries left --'
                any state --stop() / a failed check--> STOPPED (reason)        start() is needed to walk again
The command is zero in every state except WALKING.

Second goal kind, "stance" (used by g1_manipulation's pick_place_batt): an explicit pose (x, y, yaw) given
with set_stance() and walked to with start(stance=True). Same controller, limits, keep-out zones and stop
rules; the robot keeps the goal heading all the way (no face_box turn), and the checks that belong to the
detected box (its age, its shift) are skipped. A stance goal inside a keep-out zone is refused.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

IDLE, WALKING, SETTLING, ARRIVED, STOPPED = "IDLE", "WALKING", "SETTLING", "ARRIVED", "STOPPED"
ZERO = (0.0, 0.0, 0.0)
APPROACH_DIRS = {"+x": 0.0, "+y": math.pi / 2, "-x": math.pi, "-y": -math.pi / 2}


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


@dataclass
class Params:
    # ---- goal
    box_half_m: float = 0.32            # outer half-size of the box (52.5 x 50.5 cm opening + 5 cm walls)
    standoff_m: float = 0.50            # goal: robot origin this far from the box's outer face
    keepout_m: float = 0.35             # the robot origin is never commanded closer to the box face than this
    table_keepout_m: float = 0.20       # same for the table outline (layout.yaml); negative = no table keep-out
    approach: str = "auto"              # auto | +x | -x | +y | -y : side of the box to stand at (table axes)
    heading_mode: str = "face_box"      # face_box: look at the box while far away | goal_yaw: goal heading always
    face_box_beyond_m: float = 0.40     # face_box only: nearer to the goal than this, turn to the goal heading
    # ---- controller (the gains and the 25 deg rule are the ones used in the Isaac Sim demo)
    kp_pos: float = 1.0                 # 1/s
    kp_yaw: float = 1.5                 # 1/s
    vx_max: float = 0.25                # m/s forward
    vx_back_max: float = 0.15           # m/s backward
    vy_max: float = 0.15                # m/s sideways
    wz_max: float = 0.40                # rad/s
    v_floor: float = 0.05               # m/s: smallest translation command while outside the tolerance
    acc_max: float = 0.5                # m/s^2 command slew
    wacc_max: float = 1.5               # rad/s^2 command slew
    turn_first_deg: float = 25.0        # heading error above this: translation x 0.3
    pos_tol_m: float = 0.05             # arrival
    yaw_tol_deg: float = 5.0
    pos_redo_m: float = 0.08            # walk again if worse than this after settling
    yaw_redo_deg: float = 6.0
    settle_s: float = 1.5
    max_retries: int = 2
    # ---- stop rules
    pose_timeout_s: float = 0.5         # no robot pose for this long
    max_pose_jump_m: float = 0.08       # step between two poses (the localizer blends at most 3 cm / 3 deg)
    max_pose_jump_deg: float = 8.0
    fix_slow_after_s: float = 2.5       # marker fix older than this: speed x fix_slow_scale
    fix_slow_scale: float = 0.5
    fix_stop_after_s: float = 10.0      # marker fix older than this: stop
    diag_timeout_s: float = 3.0         # no localizer diagnostics for this long: fix age unknown, stop
    max_blind_travel_m: float = 1.0     # commanded path without a fresh fix
    frozen_check_m: float = 0.30        # commanded path without a fix after which the pose must have moved
    frozen_min_ratio: float = 0.3       # ... by at least this share of it (catches missing odometry)
    goal_max_age_s: float = 5.0         # a detected box pose must be this fresh to start (or while tracking)
    track_goal: bool = False            # False: the goal is fixed when the walk starts
    goal_shift_stop_m: float = 0.15     # a new detection this far from the box the walk started with: stop
    max_goal_distance_m: float = 3.0    # goal further away than this is not believed
    walk_timeout_s: float = 60.0
    diverge_m: float = 0.30             # stop when this much further from the goal than the closest so far

    def effective_standoff(self) -> float:
        """The goal keeps a margin to the keep-out line so the robot can settle without crossing it."""
        return max(self.standoff_m, self.keepout_m + 0.10)


@dataclass
class Rect:
    """A keep-out rectangle in the table frame (centre, yaw, half extents)."""
    cx: float
    cy: float
    yaw: float
    hx: float
    hy: float

    def distance(self, x: float, y: float) -> tuple[float, float, float]:
        """Signed distance to the outline (negative inside) and the outward unit normal there (table axes)."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = x - self.cx, y - self.cy
        px, py = c * dx + s * dy, -s * dx + c * dy
        qx, qy = abs(px) - self.hx, abs(py) - self.hy
        sx, sy = (1.0 if px >= 0 else -1.0), (1.0 if py >= 0 else -1.0)
        ox, oy = max(qx, 0.0), max(qy, 0.0)
        out = math.hypot(ox, oy)
        if out > 1e-9:
            d, nx, ny = out, sx * ox / out, sy * oy / out
        elif qx > qy:
            d, nx, ny = qx, sx, 0.0
        else:
            d, nx, ny = qy, 0.0, sy
        return d, c * nx - s * ny, s * nx + c * ny


def choose_side(box: tuple[float, float, float], robot_xy: tuple[float, float], approach: str) -> float:
    """Direction (table frame) of the outward normal of the box face the robot should stand at."""
    if approach in APPROACH_DIRS:
        want = APPROACH_DIRS[approach]
    elif approach == "auto":
        want = math.atan2(robot_xy[1] - box[1], robot_xy[0] - box[0])
    else:
        raise ValueError(f"approach must be auto, +x, -x, +y or -y, not {approach!r}")
    sides = [wrap(box[2] + k * math.pi / 2) for k in range(4)]
    return min(sides, key=lambda a: abs(wrap(a - want)))


def make_goal(box: tuple[float, float, float], side: float, p: Params,
              zones: list[tuple[Rect, float]] = ()) -> tuple[float, float, float] | None:
    """Stand-off pose in front of the face with outward normal `side`, looking at the box centre.
    Moved straight back until it clears every other keep-out zone (the table). None if that fails."""
    d = p.box_half_m + p.effective_standoff()
    for _ in range(200):
        gx, gy = box[0] + d * math.cos(side), box[1] + d * math.sin(side)
        if all(z.distance(gx, gy)[0] >= keep + 0.10 for z, keep in zones):
            return gx, gy, wrap(side + math.pi)
        d += 0.01
    return None


@dataclass
class Output:
    cmd: tuple[float, float, float] = ZERO          # what goes to the robot (zero unless WALKING)
    intended: tuple[float, float, float] = ZERO     # what the controller would command now (for inspection)
    state: str = IDLE
    reason: str = ""                                # why STOPPED
    not_ready: str = ""                             # the check that fails right now ("" = all pass)
    goal: tuple[float, float, float] | None = None
    dist: float | None = None                       # m to the goal
    yaw_err: float | None = None                    # rad to the goal heading
    fix_age: float | None = None                    # s since the localizer's last marker fix (None = unknown)
    clearance: float | None = None                  # m from the robot origin to the box's outer face
    retries: int = 0
    mode: str = "box"                               # box (stand-off in front of the box) | stance (explicit pose)


class WalkToBox:
    def __init__(self, params: Params | None = None, table: Rect | None = None) -> None:
        self.p = params or Params()
        self.table = table
        self.pose: tuple[float, float, float] | None = None
        self.t_pose = -1e9
        self.jump = ""
        self.fix_reported: float | None = None
        self.t_fix_report = -1e9
        self.box: tuple[float, float, float] | None = None
        self.t_box = -1e9
        self.box_fixed = False
        self.stance: tuple[float, float, float] | None = None     # explicit goal pose, see set_stance()
        self.t_stance = -1e9
        self.mode = "box"             # goal kind of the walk in progress / of the last walk
        self.state, self.reason = IDLE, ""
        self.goal: tuple[float, float, float] | None = None       # latched while WALKING / SETTLING
        self.goal_box: tuple[float, float, float] | None = None
        self.side: float | None = None
        self.cmd = ZERO
        self.t_step: float | None = None
        self.blind_cmd = 0.0          # commanded path since the last fresh fix
        self.blind_pose = 0.0         # path of the pose estimate since the last fresh fix
        self.t_start = 0.0
        self.t_settle = 0.0
        self.dist_min = 0.0
        self.retries = 0

    # ------------------------------------------------------------------ inputs

    def set_pose(self, t: float, x: float, y: float, yaw: float) -> None:
        p = self.p
        if self.pose is not None and t - self.t_pose <= p.pose_timeout_s:
            dt = max(0.0, t - self.t_pose)
            d = math.hypot(x - self.pose[0], y - self.pose[1])
            a = abs(wrap(yaw - self.pose[2]))
            if (d > p.max_pose_jump_m + 1.5 * math.hypot(p.vx_max, p.vy_max) * dt
                    or a > math.radians(p.max_pose_jump_deg) + 1.5 * p.wz_max * dt):
                self.jump = f"pose jumped {d * 1000:.0f} mm / {math.degrees(a):.1f} deg in {dt * 1000:.0f} ms"
            else:
                self.blind_pose += d
        self.pose, self.t_pose = (x, y, yaw), t

    def set_fix_age(self, t: float, age_s: float | None) -> None:
        """The localizer's `seconds_since_fix` (None = it never had a fix), as reported at time t."""
        self.fix_reported, self.t_fix_report = age_s, t

    def set_box(self, t: float, x: float, y: float, yaw: float, fixed: bool = False) -> None:
        """Box centre and yaw in the table frame. fixed=True: from configuration, never stale."""
        self.box, self.t_box, self.box_fixed = (x, y, yaw), t, fixed

    def set_stance(self, t: float, x: float, y: float, yaw: float) -> None:
        """An explicit goal pose in the table frame; walked to by start(t, stance=True) while it is fresh."""
        self.stance, self.t_stance = (x, y, wrap(yaw)), t

    def fix_age(self, t: float) -> float | None:
        if self.fix_reported is None or t - self.t_fix_report > self.p.diag_timeout_s:
            return None
        return self.fix_reported + (t - self.t_fix_report)

    # ------------------------------------------------------------------ commands from the operator

    def start(self, t: float, stance: bool = False) -> tuple[bool, str]:
        mode = "stance" if stance else "box"
        if self.state in (WALKING, SETTLING):
            if mode != self.mode:
                return False, f"not started: busy walking to a {self.mode} goal (stop first)"
            return True, "already walking"
        if stance:
            if self.stance is None or t - self.t_stance > self.p.goal_max_age_s:
                age = "none received" if self.stance is None else f"last one {t - self.t_stance:.1f} s ago"
                return False, f"not started: no_goal: no fresh stance goal ({age}, limit {self.p.goal_max_age_s:.1f} s)"
            goal, side = self.stance, None
        else:
            goal, side = self._plan()
        why = self._problem(t, goal, starting=True, mode=mode)
        if why:
            return False, f"not started: {why}"
        self.mode = mode
        self.goal, self.side, self.goal_box = goal, side, self.box
        self.state, self.reason = WALKING, ""
        self.t_start, self.retries, self.cmd = t, 0, ZERO
        self.dist_min = math.hypot(goal[0] - self.pose[0], goal[1] - self.pose[1])
        self.jump = ""
        return True, (f"walking to x {goal[0]:.3f} y {goal[1]:.3f} yaw {math.degrees(goal[2]):.1f} deg "
                      f"({self.dist_min:.2f} m away)")

    def stop(self, reason: str = "operator") -> None:
        """Always wins: zero command from the next step on, until start() is called again."""
        self.state, self.reason, self.cmd = STOPPED, reason, ZERO
        self.goal = self.goal_box = self.side = None

    # ------------------------------------------------------------------ one control tick

    def step(self, t: float) -> Output:
        p = self.p
        dt = 0.0 if self.t_step is None else clip(t - self.t_step, 0.0, 0.2)
        self.t_step = t
        fa = self.fix_age(t)
        if fa is not None and fa <= p.fix_slow_after_s:
            self.blind_cmd = self.blind_pose = 0.0
        else:
            self.blind_cmd += math.hypot(self.cmd[0], self.cmd[1]) * dt

        active = self.state in (WALKING, SETTLING)
        if active and p.track_goal and self.mode == "box" and self.box is not None and self.side is not None:
            self.goal = make_goal(self.box, choose_side_near(self.box, self.side), p, self._other_zones())
        goal = self.goal if active else self._plan()[0]
        why = self._problem(t, goal, starting=False)
        out = Output(state=self.state, reason=self.reason, not_ready=why, goal=goal, fix_age=fa,
                     retries=self.retries, mode=self.mode if active or self.state == ARRIVED else "box")
        pose_ok = self.pose is not None and t - self.t_pose <= p.pose_timeout_s
        raw = ZERO
        gyaw_err = 0.0
        if pose_ok and self.box is not None:
            out.clearance = self._box_rect(self.box).distance(self.pose[0], self.pose[1])[0]
        if pose_ok and goal is not None:
            raw, out.dist, gyaw_err = self._p_control(goal, fa)
            out.yaw_err = gyaw_err
            out.intended = self._envelope(raw)

        if not active:
            self.cmd = ZERO
            self.jump = ""
        elif why:
            self.stop(why)
        else:
            self.dist_min = min(self.dist_min, out.dist)
            in_tol = out.dist < p.pos_tol_m and abs(gyaw_err) < math.radians(p.yaw_tol_deg)
            if self.state == WALKING:
                if in_tol:
                    self.state, self.t_settle, self.cmd = SETTLING, t, ZERO
                else:
                    lim = (p.acc_max * dt, p.acc_max * dt, p.wacc_max * dt)
                    slewed = tuple(c + clip(r - c, -m, m) for c, r, m in zip(self.cmd, raw, lim))
                    self.cmd = self._envelope(slewed)
            else:   # SETTLING: stand still, then check where the robot ended up
                self.cmd = ZERO
                if t - self.t_settle >= p.settle_s:
                    redo = out.dist > p.pos_redo_m or abs(gyaw_err) > math.radians(p.yaw_redo_deg)
                    if redo and self.retries < p.max_retries:
                        self.state, self.retries = WALKING, self.retries + 1
                    else:
                        self.state = ARRIVED
        out.cmd, out.state, out.reason, out.retries = self.cmd, self.state, self.reason, self.retries
        return out

    # ------------------------------------------------------------------ internals

    def _box_rect(self, box) -> Rect:
        return Rect(box[0], box[1], box[2], self.p.box_half_m, self.p.box_half_m)

    def _other_zones(self) -> list[tuple[Rect, float]]:
        return [(self.table, self.p.table_keepout_m)] if self.table is not None and self.p.table_keepout_m >= 0 else []

    def _zones(self) -> list[tuple[Rect, float]]:
        box = self.goal_box or self.box
        return ([(self._box_rect(box), self.p.keepout_m)] if box is not None else []) + self._other_zones()

    def _plan(self):
        """Goal for the latest box pose and the current robot position (None, None if either is missing)."""
        if self.box is None or self.pose is None:
            return None, None
        side = choose_side(self.box, self.pose[:2], self.p.approach)
        return make_goal(self.box, side, self.p, self._other_zones()), side

    def _problem(self, t: float, goal, starting: bool, mode: str | None = None) -> str:
        """The first failed check, as a short word plus detail; "" if the robot may walk."""
        p = self.p
        active = self.state in (WALKING, SETTLING)
        if mode is None:
            mode = self.mode if active else "box"
        stance = mode == "stance"
        if self.pose is None or t - self.t_pose > p.pose_timeout_s:
            return "pose_stale: no robot pose from the localizer"
        if self.jump and active:
            return f"pose_jump: {self.jump}"
        fa = self.fix_age(t)
        if fa is None:
            return "fix_unknown: the localizer reports no marker fix (or its diagnostics are missing)"
        if fa > p.fix_stop_after_s:
            return f"fix_stale: last marker fix {fa:.1f} s ago (limit {p.fix_stop_after_s:.1f} s)"
        if self.box is None and not stance:
            return "no_goal: no box pose yet"
        if not stance and not self.box_fixed and (starting or p.track_goal) and t - self.t_box > p.goal_max_age_s:
            return f"goal_stale: last box pose {t - self.t_box:.1f} s ago (limit {p.goal_max_age_s:.1f} s)"
        if goal is None:
            return "no_goal: no stand-off pose outside the keep-out zones"
        if stance and starting:
            box_zone = [(self._box_rect(self.box), p.keepout_m)] if self.box is not None else []
            names = ("box", "table") if box_zone else ("table",)
            for (zone, keep), name in zip(box_zone + self._other_zones(), names):
                d = zone.distance(goal[0], goal[1])[0]
                if d < keep:
                    return f"stance_in_keepout: the stance goal is {d:.2f} m from the {name} (limit {keep:.2f} m)"
        if active and not stance and self.goal_box is not None and not p.track_goal:
            shift = math.hypot(self.box[0] - self.goal_box[0], self.box[1] - self.goal_box[1])
            if shift > p.goal_shift_stop_m:
                return f"goal_moved: the box is now detected {shift:.2f} m from where the walk started with"
        dist = math.hypot(goal[0] - self.pose[0], goal[1] - self.pose[1])
        if dist > p.max_goal_distance_m:
            return f"goal_too_far: {dist:.2f} m (limit {p.max_goal_distance_m:.2f} m)"
        for (zone, keep), name in zip(self._zones(), ("box", "table") if (self.goal_box or self.box) else ("table",)):
            d = zone.distance(self.pose[0], self.pose[1])[0]
            if d < keep - 0.03:
                return f"keepout: robot {d:.2f} m from the {name} (limit {keep:.2f} m)"
        if not active:
            return ""
        if t - self.t_start > p.walk_timeout_s:
            return f"timeout: not at the goal after {p.walk_timeout_s:.0f} s"
        if self.blind_cmd > p.max_blind_travel_m:
            return f"blind_travel: {self.blind_cmd:.2f} m commanded without a fresh marker fix"
        if self.blind_cmd > p.frozen_check_m and self.blind_pose < p.frozen_min_ratio * self.blind_cmd:
            return (f"pose_frozen: {self.blind_cmd:.2f} m commanded without a fix but the pose moved "
                    f"{self.blind_pose:.2f} m (is the odometry running?)")
        if dist > self.dist_min + p.diverge_m:
            return f"diverging: {dist:.2f} m from the goal, was {self.dist_min:.2f} m"
        return ""

    def _p_control(self, goal, fix_age):
        """P controller of the Isaac Sim demo. Returns (vx, vy, wz), distance, error to the goal heading."""
        p = self.p
        x, y, yaw = self.pose
        ex, ey = goal[0] - x, goal[1] - y
        dist = math.hypot(ex, ey)
        box = self.goal_box or self.box
        stance = self.state in (WALKING, SETTLING) and self.mode == "stance"
        if not stance and p.heading_mode == "face_box" and dist >= p.face_box_beyond_m and box is not None:
            yaw_des = math.atan2(box[1] - y, box[0] - x)
        else:
            yaw_des = goal[2]
        yerr = wrap(yaw_des - yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        vx, vy = p.kp_pos * (c * ex + s * ey), p.kp_pos * (-s * ex + c * ey)
        n = math.hypot(vx, vy)
        if 1e-6 < n < p.v_floor and dist > p.pos_tol_m:
            vx, vy = vx * p.v_floor / n, vy * p.v_floor / n
        if abs(yerr) > math.radians(p.turn_first_deg):
            vx, vy = 0.3 * vx, 0.3 * vy
        scale = p.fix_slow_scale if (fix_age is None or fix_age > p.fix_slow_after_s) else 1.0
        vx = clip(vx, -p.vx_back_max * scale, p.vx_max * scale)
        vy = clip(vy, -p.vy_max * scale, p.vy_max * scale)
        wz = clip(p.kp_yaw * yerr, -p.wz_max * scale, p.wz_max * scale)
        return (vx, vy, wz), dist, wrap(goal[2] - yaw)

    def _envelope(self, cmd):
        """Final clamp: speed limits, and no faster toward a keep-out zone than (distance to it) per second,
        so the commanded speed into the zone reaches zero at its edge."""
        p = self.p
        vx, vy = clip(cmd[0], -p.vx_back_max, p.vx_max), clip(cmd[1], -p.vy_max, p.vy_max)
        wz = clip(cmd[2], -p.wz_max, p.wz_max)
        x, y, yaw = self.pose
        c, s = math.cos(yaw), math.sin(yaw)
        tx, ty = c * vx - s * vy, s * vx + c * vy              # table frame
        for zone, keep in self._zones():
            d, nx, ny = zone.distance(x, y)
            inward = -(tx * nx + ty * ny)
            allowed = max(0.0, d - keep)
            if inward > allowed:
                tx, ty = tx + (inward - allowed) * nx, ty + (inward - allowed) * ny
        vx, vy = c * tx + s * ty, -s * tx + c * ty
        k = min(1.0, p.vx_max / vx if vx > p.vx_max else 1.0, p.vx_back_max / -vx if -vx > p.vx_back_max else 1.0,
                p.vy_max / abs(vy) if abs(vy) > p.vy_max else 1.0)       # the push-out may not break a speed limit
        return k * vx, k * vy, wz


def choose_side_near(box: tuple[float, float, float], side: float) -> float:
    """The face of a re-detected box closest to the side the walk started with (track_goal)."""
    sides = [wrap(box[2] + k * math.pi / 2) for k in range(4)]
    return min(sides, key=lambda a: abs(wrap(a - side)))
