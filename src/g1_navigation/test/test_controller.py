"""Unit tests for the walk-to-box logic (no ROS graph needed).

    colcon test --packages-select g1_navigation && colcon test-result --verbose
"""

from __future__ import annotations

import json
import math

import pytest

from g1_navigation import unitree_loco as loco
from g1_navigation.controller import (ARRIVED, IDLE, SETTLING, STOPPED, WALKING, Params, Rect, WalkToBox,
                                      choose_side, make_goal, wrap)

DT = 0.05
BOX = (0.95, 1.55, 0.0)                       # the desk-test box: inside the table, near its back edge
TABLE = Rect(0.625, 0.975, 0.0, 0.625, 0.975)   # layout.yaml: 1.25 x 1.95 m


class Sim:
    """A sluggish robot (speed factors + first-order lag) driven by the controller at 20 Hz.
    The pose the controller sees is the true pose; the fix age is whatever `fix_age(t)` says."""

    def __init__(self, start, box=BOX, params=None, table=TABLE, scale=(0.8, 0.65, 0.95), tau=0.25, fixed=True):
        self.c = WalkToBox(params or Params(), table)
        self.pose = list(start)
        self.vel = [0.0, 0.0, 0.0]
        self.scale, self.tau = scale, tau
        self.t = 0.0
        self.fix_age = lambda t: 0.3
        self.feed_pose = True
        self.box, self.fixed = box, fixed
        self.log = []
        self.min_clear = 9.0
        self.tick()

    def tick(self):
        if self.feed_pose:
            self.c.set_pose(self.t, *self.pose)
        self.c.set_fix_age(self.t, self.fix_age(self.t))
        if self.box is not None and self.fixed:
            self.c.set_box(self.t, *self.box, fixed=True)
        out = self.c.step(self.t)
        k = DT / self.tau
        self.vel = [v + k * (s * c - v) for v, s, c in zip(self.vel, self.scale, out.cmd)]
        c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
        self.pose[0] += (c * self.vel[0] - s * self.vel[1]) * DT
        self.pose[1] += (s * self.vel[0] + c * self.vel[1]) * DT
        self.pose[2] += self.vel[2] * DT
        self.t += DT
        self.log.append(out)
        if self.box is not None:
            self.min_clear = min(self.min_clear, Rect(*self.box[:3], 0.32, 0.32).distance(*self.pose[:2])[0])
        return out

    def run(self, seconds):
        out = None
        for _ in range(int(round(seconds / DT))):
            out = self.tick()
        return out

    def run_until(self, states, seconds=90.0):
        for _ in range(int(round(seconds / DT))):
            out = self.tick()
            if out.state in states:
                return out
        return out


# ---------------------------------------------------------------- geometry

def test_rect_distance():
    r = Rect(1.0, 2.0, math.radians(90), 0.5, 0.2)          # long side along table y
    d, nx, ny = r.distance(1.0, 3.0)
    assert d == pytest.approx(0.5) and (nx, ny) == pytest.approx((0.0, 1.0), abs=1e-9)
    d, nx, ny = r.distance(1.5, 2.0)
    assert d == pytest.approx(0.3) and (nx, ny) == pytest.approx((1.0, 0.0), abs=1e-9)
    assert r.distance(1.0, 2.0)[0] == pytest.approx(-0.2)
    assert r.distance(1.2 + 0.3, 2.5 + 0.4)[0] == pytest.approx(0.5)     # corner


def test_side_does_not_depend_on_the_90_deg_ambiguity():
    robot = (0.9, 3.0)
    goals = []
    for k in range(4):
        box = (0.95, 1.55, math.radians(7) + k * math.pi / 2)
        goals.append(make_goal(box, choose_side(box, robot, "auto"), Params()))
    for g in goals[1:]:
        assert g == pytest.approx(goals[0], abs=1e-9)
    assert goals[0][1] > 1.55                                # on the robot's side of the box


def test_goal_geometry_and_fixed_approach():
    p = Params()
    for approach, direction in (("+x", 0.0), ("-x", math.pi), ("+y", math.pi / 2), ("-y", -math.pi / 2)):
        side = choose_side(BOX, (9.0, 9.0), approach)
        assert abs(wrap(side - direction)) < 1e-9
        gx, gy, gyaw = make_goal(BOX, side, p)
        assert math.hypot(gx - BOX[0], gy - BOX[1]) == pytest.approx(p.box_half_m + p.standoff_m)
        assert abs(wrap(gyaw - math.atan2(BOX[1] - gy, BOX[0] - gx))) < 1e-9      # looks at the box centre
    with pytest.raises(ValueError):
        choose_side(BOX, (0.0, 0.0), "north")


def test_goal_is_pushed_out_of_the_table_keepout():
    p = Params()
    box = (0.6, 1.0, 0.0)                                    # deep inside the table
    g = make_goal(box, math.pi / 2, p, [(TABLE, p.table_keepout_m)])
    assert g[1] >= 1.95 + p.table_keepout_m + 0.10 - 1e-6 and g[0] == pytest.approx(0.6)
    assert make_goal(box, math.pi / 2, p)[1] == pytest.approx(1.0 + 0.32 + 0.5)   # without the table: inside it


def test_standoff_never_inside_keepout():
    p = Params(standoff_m=0.1, keepout_m=0.35)
    g = make_goal(BOX, math.pi / 2, p)
    assert g[1] - BOX[1] - p.box_half_m >= p.keepout_m + 0.10 - 1e-9


# ---------------------------------------------------------------- closed loop

@pytest.mark.parametrize("start", [
    (0.95, 3.6, math.radians(-90)),      # in front, 1.2 m back
    (1.05, 2.25, math.radians(-85)),     # the desk-test default pose: 15 cm off
    (2.3, 2.6, math.radians(180)),       # right of the box, facing along the table's back edge
    (-0.5, 2.8, math.radians(-20)),      # left of the box, turned away
    (0.2, 3.9, math.radians(60)),        # far, facing the wrong way
])
def test_converges_and_respects_limits(start):
    sim = Sim(start, params=Params(approach="+y"))           # the side is configured: the box's back face
    p = sim.c.p
    assert sim.run(1.0).cmd == (0.0, 0.0, 0.0)               # nothing before start()
    ok, msg = sim.c.start(sim.t)
    assert ok, msg
    out = sim.run_until((ARRIVED, STOPPED))
    assert out.state == ARRIVED, out.reason
    goal = out.goal
    assert math.hypot(sim.pose[0] - goal[0], sim.pose[1] - goal[1]) < p.pos_redo_m
    assert abs(wrap(sim.pose[2] - goal[2])) < math.radians(p.yaw_redo_deg)
    assert abs(wrap(goal[2] - math.radians(-90))) < 1e-6     # stands at the +y face, looking along -y
    assert sim.min_clear > p.keepout_m
    prev = (0.0, 0.0, 0.0)
    for o in sim.log:
        vx, vy, wz = o.cmd
        assert -p.vx_back_max - 1e-9 <= vx <= p.vx_max + 1e-9 and abs(vy) <= p.vy_max + 1e-9
        assert abs(wz) <= p.wz_max + 1e-9
        if o.state == WALKING and prev != (0.0, 0.0, 0.0):
            assert vx - prev[0] <= p.acc_max * DT + 1e-9 and vy - prev[1] <= p.acc_max * DT + 1e-9   # speeding up
        if o.state != WALKING:
            assert o.cmd == (0.0, 0.0, 0.0)
        prev = o.cmd
    assert sim.run(3.0).cmd == (0.0, 0.0, 0.0)               # stays stopped at the goal


def test_perfect_robot_also_converges():
    sim = Sim((0.2, 3.2, math.radians(-120)), scale=(1.0, 1.0, 1.0), tau=0.05)
    assert sim.c.start(sim.t)[0]
    assert sim.run_until((ARRIVED, STOPPED)).state == ARRIVED


def test_auto_side_is_the_face_nearest_to_the_robot_and_is_latched_at_start():
    sim = Sim((2.3, 2.0, math.radians(180)))                 # right of the box
    sim.c.start(sim.t)
    g0 = sim.tick().goal
    assert abs(wrap(g0[2] - math.pi)) < 1e-9 and g0[0] > BOX[0] and g0[1] == pytest.approx(BOX[1])
    assert TABLE.distance(g0[0], g0[1])[0] >= sim.c.p.table_keepout_m + 0.10 - 1e-6     # moved out of the table
    out = sim.run_until((ARRIVED, STOPPED))
    assert out.state == ARRIVED and out.goal == g0           # did not flip to another face on the way


# ---------------------------------------------------------------- stop rules

def walking(start=(0.95, 3.6, math.radians(-90)), **kw):
    sim = Sim(start, **kw)
    ok, msg = sim.c.start(sim.t)
    assert ok, msg
    sim.run(2.0)
    assert sim.log[-1].state == WALKING and sim.log[-1].cmd != (0.0, 0.0, 0.0)
    return sim


def stopped_with(sim, word, within=20.0):
    out = sim.run_until((STOPPED, ARRIVED), within)
    assert out.state == STOPPED and out.reason.startswith(word), (out.state, out.reason)
    assert out.cmd == (0.0, 0.0, 0.0)
    assert sim.run(2.0).cmd == (0.0, 0.0, 0.0)               # and it stays zero
    return out


def test_operator_stop_wins_and_needs_a_new_start():
    sim = walking()
    sim.c.stop()
    out = sim.tick()
    assert out.state == STOPPED and out.reason == "operator" and out.cmd == (0.0, 0.0, 0.0)
    assert sim.run(5.0).cmd == (0.0, 0.0, 0.0)
    assert out.intended != (0.0, 0.0, 0.0)                   # the intended command is still shown
    assert sim.c.start(sim.t)[0]
    assert sim.run_until((ARRIVED, STOPPED)).state == ARRIVED


def test_stop_on_missing_pose():
    sim = walking()
    sim.feed_pose = False
    stopped_with(sim, "pose_stale", within=1.0)


def test_stop_on_pose_jump():
    sim = walking()
    sim.pose[0] += 0.20
    stopped_with(sim, "pose_jump", within=0.2)
    sim = walking()
    sim.pose[2] += math.radians(15)
    stopped_with(sim, "pose_jump", within=0.2)


def test_normal_motion_is_not_a_jump():
    sim = walking()
    sim.c.set_pose(sim.t - DT + 0.3, sim.pose[0] + 0.05, sim.pose[1], sim.pose[2])   # 5 cm after a 0.3 s gap
    assert sim.c.jump == ""


def test_stop_on_stale_fix_and_slow_before():
    sim = walking(start=(0.95, 5.2, math.radians(-90)))
    t0 = sim.t
    sim.fix_age = lambda t: 0.3 + (t - t0)
    p = sim.c.p
    sim.run(p.fix_slow_after_s + 1.5)
    out = sim.log[-1]
    assert out.state == WALKING
    assert math.hypot(out.cmd[0], out.cmd[1]) <= p.fix_slow_scale * math.hypot(p.vx_max, p.vy_max) + 1e-9
    assert abs(out.cmd[0]) <= p.fix_slow_scale * p.vx_max + 1e-9
    out = sim.run_until((STOPPED, ARRIVED), 20.0)
    assert out.state == STOPPED and out.reason.startswith("fix_stale") and out.cmd == (0.0, 0.0, 0.0)
    assert sim.t - t0 == pytest.approx(p.fix_stop_after_s, abs=0.5)


def test_stop_on_blind_travel():
    sim = walking(params=Params(fix_stop_after_s=1e3, max_blind_travel_m=0.4, fix_slow_scale=1.0))
    t0 = sim.t
    sim.fix_age = lambda t: 5.0 + (t - t0)
    stopped_with(sim, "blind_travel")


def test_stop_when_pose_does_not_follow_the_command():
    sim = walking(params=Params(fix_stop_after_s=1e3))
    t0 = sim.t
    sim.fix_age = lambda t: 5.0 + (t - t0)
    sim.scale = (0.0, 0.0, 0.0)                              # odometry missing: the estimate stands still
    stopped_with(sim, "pose_frozen")


def test_stop_when_localizer_diagnostics_go_silent():
    sim = walking()
    sim.c.set_fix_age = lambda *a: None                      # no more reports
    stopped_with(sim, "fix_unknown", within=sim.c.p.diag_timeout_s + 0.5)


def test_start_refused_without_fix_pose_or_goal():
    sim = Sim((0.95, 3.6, math.radians(-90)))
    sim.fix_age = lambda t: None                             # localizer: seconds_since_fix = never
    sim.run(0.5)
    ok, msg = sim.c.start(sim.t)
    assert not ok and "fix_unknown" in msg and sim.tick().state == IDLE

    sim = Sim((0.95, 3.6, math.radians(-90)), box=None)
    ok, msg = sim.c.start(sim.t)
    assert not ok and "no_goal" in msg

    c = WalkToBox()
    ok, msg = c.start(0.0)
    assert not ok and "pose_stale" in msg
    assert c.step(0.0).cmd == (0.0, 0.0, 0.0)


def test_detected_goal_must_be_fresh_to_start_and_may_not_move():
    sim = Sim((0.95, 3.6, math.radians(-90)), fixed=False)
    sim.c.set_box(sim.t, *BOX)
    sim.run(sim.c.p.goal_max_age_s + 1.0)
    ok, msg = sim.c.start(sim.t)
    assert not ok and "goal_stale" in msg
    sim.c.set_box(sim.t, *BOX)
    assert sim.c.start(sim.t)[0]
    sim.run(sim.c.p.goal_max_age_s + 1.0)                    # the goal is latched: an old detection is fine now
    assert sim.log[-1].state == WALKING
    sim.c.set_box(sim.t, BOX[0] + 0.03, BOX[1], BOX[2])      # detection noise: fine
    assert sim.run(0.5).state == WALKING
    sim.c.set_box(sim.t, BOX[0] + 0.30, BOX[1], BOX[2])      # the box moved or the detection is wrong
    stopped_with(sim, "goal_moved", within=0.2)


def test_tracked_goal_stops_when_detections_end():
    sim = Sim((0.95, 3.6, math.radians(-90)), fixed=False, params=Params(track_goal=True))
    sim.c.set_box(sim.t, *BOX)
    assert sim.c.start(sim.t)[0]
    stopped_with(sim, "goal_stale", within=sim.c.p.goal_max_age_s + 1.0)


def test_goal_too_far():
    sim = Sim((0.95, 6.5, math.radians(-90)))
    ok, msg = sim.c.start(sim.t)
    assert not ok and "goal_too_far" in msg


def test_keepout_refuses_start_and_limits_inward_speed():
    p = Params()
    sim = Sim((0.95, 1.55 + 0.32 + 0.20, math.radians(-90)), table=None)      # 0.20 m from the face
    ok, msg = sim.c.start(sim.t)
    assert not ok and "keepout" in msg
    # at the keep-out line the command has no component toward the box, whatever the P term wants
    c = WalkToBox(p)
    c.set_pose(0.0, 0.95, 1.55 + 0.32 + p.keepout_m, math.radians(-90))
    c.set_box(0.0, *BOX, fixed=True)
    vx, vy, _ = c._envelope((0.25, 0.1, 0.0))
    assert vx == pytest.approx(0.0, abs=1e-9) and vy == pytest.approx(0.1)
    c.set_pose(0.01, 0.95, 1.55 + 0.32 + p.keepout_m + 0.10, math.radians(-90))
    assert c._envelope((0.25, 0.0, 0.0))[0] == pytest.approx(0.10)


def test_robot_never_enters_keepout_even_with_a_goal_behind_the_box():
    # the operator forces the far side: the straight line to that goal crosses the box
    sim = Sim((0.95, 2.6, math.radians(-90)), table=None, params=Params(approach="-y", walk_timeout_s=30.0))
    assert sim.c.start(sim.t)[0]
    out = sim.run_until((ARRIVED, STOPPED), 60.0)
    assert out.state == STOPPED and out.reason.startswith("timeout")
    assert sim.min_clear > sim.c.p.keepout_m - 0.03


def test_timeout_and_diverging():
    sim = walking(scale=(0.0, 0.0, 0.0), params=Params(walk_timeout_s=8.0))
    stopped_with(sim, "timeout")
    sim = Sim((0.95, 3.6, math.radians(-90)), scale=(-1.0, -1.0, 0.0))    # the robot walks the opposite way
    assert sim.c.start(sim.t)[0]
    stopped_with(sim, "diverging")


def test_settling_retries_then_gives_up():
    sim = Sim((0.95, 2.9, math.radians(-90)), tau=0.05)
    assert sim.c.start(sim.t)[0]
    out = sim.run_until((SETTLING,))
    assert out.state == SETTLING
    sim.pose[1] += 0.10                                      # pushed 10 cm off while settling (below the jump limit? no:
    sim.c.pose = tuple(sim.pose)                             # ...so move the estimate with it, as odometry would)
    out = sim.run_until((WALKING, ARRIVED, STOPPED), 5.0)
    assert out.state == WALKING and out.retries == 1
    assert sim.run_until((ARRIVED, STOPPED)).state == ARRIVED


# ---------------------------------------------------------------- Unitree request format

def test_set_velocity_parameter_matches_unitree_format():
    s = loco.velocity_parameter(0.2, -0.1, 0.3, 1.0)
    d = json.loads(s)
    assert set(d) == {"velocity", "duration"} and d["velocity"] == [0.2, -0.1, 0.3] and d["duration"] == 1.0
    assert loco.parse_velocity_parameter(s) == (0.2, -0.1, 0.3, 1.0)
    assert loco.API_SET_VELOCITY == 7105 and loco.REQUEST_TOPIC == "/api/sport/request"
    with pytest.raises(ValueError):
        loco.parse_velocity_parameter('{"data": 1}')


def test_sender_clamp():
    assert loco.clamp_velocity(1.0, -1.0, 2.0, 0.3, 0.2, 0.5) == (0.3, -0.2, 0.5)
    assert loco.clamp_velocity(float("nan"), 0.1, 0.0, 0.3, 0.2, 0.5) == (0.0, 0.0, 0.0)
    assert loco.clamp_velocity(0.1, float("inf"), 0.0, 0.3, 0.2, 0.5) == (0.0, 0.0, 0.0)


# ---------------------------------------------------------------- stance goals (pick_place_batt)

def test_stance_goal_is_reached_with_the_goal_heading_all_the_way():
    sim = Sim((1.85, 2.75, math.radians(-85)), table=None)
    goal = (1.92, 2.07, math.radians(-77.5))                     # beside the box, not a stand-off in front of it
    sim.c.set_stance(sim.t, *goal)
    ok, msg = sim.c.start(sim.t, stance=True)
    assert ok, msg
    worst_yaw = 0.0
    for _ in range(int(40 / DT)):
        out = sim.tick()
        worst_yaw = max(worst_yaw, abs(wrap(sim.pose[2] - goal[2])))
        if out.state in (ARRIVED, STOPPED):
            break
    assert out.state == ARRIVED and out.mode == "stance", out
    assert math.hypot(sim.pose[0] - goal[0], sim.pose[1] - goal[1]) < 0.08
    assert abs(wrap(sim.pose[2] - goal[2])) < math.radians(6.0)
    assert worst_yaw < math.radians(9.0)                          # never turned to face the box on the way


def test_stance_goal_needs_no_box_pose_but_must_be_fresh():
    sim = Sim((1.85, 2.75, math.radians(-85)), box=None, table=None)
    ok, msg = sim.c.start(sim.t, stance=True)
    assert not ok and "no fresh stance goal" in msg
    sim.c.set_stance(sim.t, 1.85, 2.40, math.radians(-85))
    sim.run(sim.c.p.goal_max_age_s + 1.0)
    ok, msg = sim.c.start(sim.t, stance=True)
    assert not ok and "no fresh stance goal" in msg
    sim.c.set_stance(sim.t, 1.85, 2.40, math.radians(-85))
    assert sim.c.start(sim.t, stance=True)[0]
    assert sim.run_until((ARRIVED, STOPPED), 40.0).state == ARRIVED
    assert sim.c.start(sim.t)[0] is False                         # the box walk still needs its box pose


def test_stance_goal_inside_the_keepout_is_refused_and_stop_rules_still_apply():
    sim = Sim((0.95, 2.6, math.radians(-90)), table=None)
    sim.c.set_stance(sim.t, 0.95, 1.55 + 0.32 + 0.20, math.radians(-90))     # 0.20 m from the face, keep-out 0.35
    ok, msg = sim.c.start(sim.t, stance=True)
    assert not ok and "stance_in_keepout" in msg
    sim.c.set_stance(sim.t, 0.95, 2.30, math.radians(-90))
    assert sim.c.start(sim.t, stance=True)[0]
    sim.run(0.5)
    assert sim.c.start(sim.t)[0] is False                         # a box walk is not started over a stance walk
    sim.feed_pose = False                                         # the localizer goes silent
    out = sim.run_until((STOPPED,), 5.0)
    assert out.state == STOPPED and out.reason.startswith("pose_stale") and out.cmd == (0.0, 0.0, 0.0)
