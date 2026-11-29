"""Unit tests of the kinematics and the plan (numpy only, no ROS, no robot)."""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from g1_manipulation import arm_sdk
from g1_manipulation import plan as P
from g1_manipulation.kin import ARM_JOINTS, FINGERTIP_POINT, SIDES, G1Kin


def urdf_path() -> str:
    src = Path(__file__).resolve().parents[2] / "g1_robot" / "urdf" / "g1_29dof.urdf"
    if src.exists():
        return str(src)
    from ament_index_python.packages import get_package_share_directory
    return get_package_share_directory("g1_robot") + "/urdf/g1_29dof.urdf"


@pytest.fixture(scope="module")
def kin():
    return G1Kin(urdf_path())


# arms hanging, roughly as the G1 stands in its walking mode
HANG = {j: 0.0 for j in P.CMD_JOINTS}
for _s, _sign in (("left", 1.0), ("right", -1.0)):
    for _j, _v in zip(ARM_JOINTS[_s], (0.25, 0.2 * _sign, 0.0, 0.95, 0.0, 0.0, 0.0)):
        HANG[_j] = _v

# the desk-test scene: box centre in the table frame, frame top 0.13 m above the table, batt lying on the rim
BOX, HALF = np.array([0.95, 1.55]), 0.32
BATT_Z = 0.13 + 0.0625
BATT_TOP = BATT_Z + 0.06
TORSO_Z = 0.144                     # torso_link 0.844 m above the floor, table top at 0.70 m


def scene(standoff: float, yaw_deg: float = -90.0) -> P.Scene:
    yaw = math.radians(yaw_deg)
    T = np.eye(4)
    T[:3, :3] = [[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]]
    T[:3, 3] = [BOX[0], BOX[1] + HALF + standoff, TORSO_Z]
    return P.Scene(T, np.array([BOX[0], BOX[1], BATT_Z]), BATT_TOP, 0.0, "batt")


def test_zero_pose_is_symmetric_and_palms_face_each_other(kin):
    k = kin.fk({})
    (pl, nl, fl), (pr, nr, fr) = kin.palm(k, "left"), kin.palm(k, "right")
    assert np.allclose(pl * [1, -1, 1], pr, atol=1e-3)
    assert np.allclose(fl, [1, 0, 0], atol=1e-3) and np.allclose(fr, [1, 0, 0], atol=1e-3)     # fingers forward
    assert nl[1] > 0.99 and nr[1] < -0.99                  # backs of the hands point outwards
    assert pl[1] > 0.1 and 0.25 < pl[0] < 0.40             # left palm on the left, in front of the pelvis


def test_fk_ik_round_trip(kin):
    arm = ARM_JOINTS["left"] + ARM_JOINTS["right"]
    rng = np.random.default_rng(1)
    for _ in range(6):
        x, half, z = rng.uniform(0.30, 0.44), rng.uniform(0.08, 0.16), rng.uniform(0.15, 0.35)
        yaw = rng.uniform(-0.2, 0.2)
        heading = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        tg = {"left": np.array([x, half, z]), "right": np.array([x, -half, z])}
        q, info = kin.solve_palms(P.SEED, tg, arm, P.UP, heading, margin=0.05, rest=P.SEED)
        assert info["ok"], (x, half, z, info)
        k = kin.fk(q)
        for s in SIDES:
            pt, up, fingers = kin.palm(k, s)
            assert np.linalg.norm(pt - tg[s]) < 0.0015
            assert up[2] > math.cos(math.radians(1.0))             # palm down
            assert fingers @ heading > math.cos(math.radians(2.5))
            for jn in ARM_JOINTS[s]:
                lo, hi = kin.limits(jn, 0.05)
                assert lo - 1e-9 <= q[jn] <= hi + 1e-9


def test_default_standoff_is_out_of_reach_with_numbers(kin):
    with pytest.raises(P.Refused) as e:
        P.make_plan(kin, HANG, scene(0.50), P.PlanParams())
    text = str(e.value)
    assert "out of reach" in text and "0.82 m ahead" in text and "closer" in text
    reach = float(text.split("palms reach ")[1].split(" m")[0])
    assert 0.45 < reach < 0.55


def test_reach_limit_from_the_ik(kin):
    pl = P.make_plan(kin, HANG, scene(0.50), P.PlanParams(out_of_reach="shorten"))
    assert 0.47 < pl.reach_m < 0.53                                 # palm centres ahead of torso_link, arms only
    assert pl.short_m == pytest.approx(pl.ahead_m - pl.reach_m + 0.03, abs=1e-6)
    lean = P.make_plan(kin, HANG, scene(0.50), P.PlanParams(out_of_reach="shorten", max_waist_pitch_rad=0.35))
    assert lean.reach_m > pl.reach_m + 0.04 and 0.0 < lean.waist_pitch <= 0.35 + 1e-6


def test_close_standoff_plan_reaches_the_target_and_clears_the_box(kin):
    p = P.PlanParams()
    pl = P.make_plan(kin, HANG, scene(0.15), p)
    assert pl.short_m == 0.0 and max(pl.ik_err_mm.values()) < 3.0
    k = kin.fk(dict(zip(pl.joints, pl.q_goal)), pl.T_root)
    for s, sign in (("left", 1.0), ("right", -1.0)):
        want = np.array([BOX[0] + sign * 0.5 * p.hand_spacing_m, BOX[1], BATT_TOP + p.height_above_batt_m])
        # the robot looks along -y of the table, so its left is +x
        assert np.linalg.norm(kin.hand_point(k, s) - want) < 0.003
        assert kin.palm(k, s)[1][2] > math.cos(math.radians(2.0))
    assert len(pl.waypoints) > 2                                    # arms hanging next to the box: not the direct path
    assert pl.clearance_m >= p.clearance_m
    assert np.allclose(pl.q_start, [HANG[j] for j in pl.joints])    # starts from the measured angles
    assert np.allclose(pl.q_goal[-3:], 0.0)                         # waist stays where it was
    assert not P.limit_violations(kin, pl.joints[:14], pl.q_goal[:14], p.limit_margin_rad)


def test_refused_when_no_path_clears_the_box(kin):
    q = dict(HANG)                      # hands already stretched forward, low: they would be inside the box
    for s in SIDES:
        q[f"{s}_shoulder_pitch_joint"], q[f"{s}_elbow_joint"] = -0.6, 0.6
    with pytest.raises(P.Refused) as e:
        P.make_plan(kin, q, scene(0.15), P.PlanParams())
    assert "no clear path" in str(e.value)


def test_refused_when_ik_cannot_converge_inside_the_limits(kin):
    sc = scene(0.15)
    sc.top_z += 0.60                    # palms 0.7 m above the shoulders, palm down: beyond the joints
    with pytest.raises(P.Refused) as e:
        P.make_plan(kin, HANG, sc, P.PlanParams(check_clearance=False))
    assert "IK" in str(e.value)


def test_refused_on_tilted_torso_and_bent_waist(kin):
    sc = scene(0.15)
    a = math.radians(30)
    sc.T_table_torso[:3, :3] = sc.T_table_torso[:3, :3] @ np.array(
        [[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    with pytest.raises(P.Refused, match="off upright"):
        P.make_plan(kin, HANG, sc, P.PlanParams())
    with pytest.raises(P.Refused, match="waist"):
        P.make_plan(kin, {**HANG, "waist_yaw_joint": 0.8}, scene(0.15), P.PlanParams())


def test_limit_violations(kin):
    j = ["left_elbow_joint", "left_wrist_roll_joint"]
    assert not P.limit_violations(kin, j, [0.5, 0.0], 0.05)
    bad = P.limit_violations(kin, j, [2.08, -1.96], 0.05)            # inside the URDF limit, inside the margin
    assert len(bad) == 2 and "left_elbow_joint" in bad[0]
    assert not P.limit_violations(kin, j, [2.08, -1.96], 0.0)


def test_trajectory_speed_cap_and_shape():
    a, b, c = np.zeros(3), np.array([1.5, -0.3, 0.0]), np.array([1.5, 0.4, 0.2])
    tr = P.Trajectory([a, b, c], v_max=0.4, min_segment_s=2.0)
    assert tr.T[0] == pytest.approx(1.875 * 1.5 / 0.4) and tr.T[1] == pytest.approx(1.875 * 0.7 / 0.4)
    assert tr.peak_speed() <= 0.4 * 1.001
    assert tr.peak_speed() > 0.39                                    # the cap is used, not undercut by much
    assert np.allclose(tr.sample(0.0), a) and np.allclose(tr.sample(tr.T[0]), b)
    assert np.allclose(tr.sample(tr.duration + 5.0), c)
    v0 = np.abs(tr.sample(0.02) - tr.sample(0.0)).max() / 0.02       # starts and ends at rest
    v1 = np.abs(tr.sample(tr.duration) - tr.sample(tr.duration - 0.02)).max() / 0.02
    assert v0 < 0.01 and v1 < 0.01
    short = P.Trajectory([a, np.array([0.01, 0, 0])], v_max=0.4, min_segment_s=2.0)
    assert short.duration == 2.0                                     # never shorter than min_segment_s
    assert P.Trajectory([a, a], 0.4).duration == 0.0


def test_plan_trajectory_respects_the_speed_cap(kin):
    for v in (0.4, 0.2):
        pl = P.make_plan(kin, HANG, scene(0.15), P.PlanParams(max_joint_speed=v))
        assert pl.traj.peak_speed() <= v * 1.001
        back = P.Trajectory([pl.q_goal] + P.passed_waypoints(pl.traj, pl.traj.duration), v, 2.0)
        assert back.peak_speed() <= v * 1.001 and np.allclose(back.sample(back.duration), pl.q_start)


def test_passed_waypoints():
    w = [np.array([float(i)]) for i in range(4)]
    tr = P.Trajectory(w, v_max=1.0, min_segment_s=2.0)                # 3 segments of 2 s
    assert [float(x[0]) for x in P.passed_waypoints(tr, 0.5)] == [0.0]
    assert [float(x[0]) for x in P.passed_waypoints(tr, 2.5)] == [1.0, 0.0]
    assert [float(x[0]) for x in P.passed_waypoints(tr, 99.0)] == [3.0, 2.0, 1.0, 0.0]


def test_weight_ramp():
    dt, w, seq = 0.02, 1.0, []
    for _ in range(200):
        w = P.step_weight(w, 0.0, dt, 2.0)
        seq.append(w)
    steps = -np.diff([1.0] + seq)
    assert steps.max() <= dt / 2.0 + 1e-9                             # never more than 1 % per 20 ms message
    assert seq[98] > 0.0 and seq[100] == 0.0 and min(seq) == 0.0      # 2 s, then exactly 0, never below
    w = 0.0
    for _ in range(60):
        w = P.step_weight(w, 1.0, dt, 1.0)
    assert w == 1.0
    assert P.step_weight(0.5, 0.0, 0.5, 0.0) == 0.0                   # a zero ramp time cannot make it negative


def test_gravity_feed_forward(kin):
    pl = P.make_plan(kin, HANG, scene(0.15), P.PlanParams())
    i = pl.joints.index("left_shoulder_pitch_joint")
    j = pl.joints.index("right_shoulder_pitch_joint")
    assert -12.0 < pl.tau_goal[i] < -4.0                              # lifting the arm forward = negative pitch torque
    assert pl.tau_goal[i] == pytest.approx(pl.tau_goal[j], abs=0.05)
    ff = P.feed_forward(pl.tau_goal, 1.0, max_tau=5.0)
    assert ff[i] == -5.0 and np.all(ff[-3:] == 0.0)                   # clamped; nothing on the waist by default
    waist = P.feed_forward(pl.tau_goal, 1.0, 12.0, 25.0)
    assert -25.0 < waist[-1] < -8.0 and waist[i] == pytest.approx(pl.tau_goal[i])   # the waist pitch holds both arms up
    assert np.all(P.feed_forward(pl.tau_goal, 0.0) == 0.0)


def test_arm_sdk_message_layout():
    msg = SimpleNamespace(motor_cmd=[SimpleNamespace(q=0.0, dq=0.0, tau=0.0, kp=0.0, kd=0.0) for _ in range(35)])
    q = np.arange(17) * 0.01
    arm_sdk.fill_cmd(msg, P.CMD_JOINTS, q, np.ones(17), 0.4, 60.0, 1.5, 4.0)
    assert arm_sdk.WEIGHT_INDEX == 29 and msg.motor_cmd[29].q == pytest.approx(0.4)
    assert [arm_sdk.JOINT_INDEX[j] for j in P.CMD_JOINTS] == list(range(15, 29)) + [12, 13, 14]
    assert msg.motor_cmd[15].kp == 60.0 and msg.motor_cmd[15].kd == 1.5 and msg.motor_cmd[15].dq == 0.0
    assert msg.motor_cmd[12].kp == 240.0 and msg.motor_cmd[14].kd == 6.0          # waist x 4
    assert msg.motor_cmd[28].q == pytest.approx(0.13) and msg.motor_cmd[12].q == pytest.approx(0.14)
    assert all(m.kp == 0.0 and m.q == 0.0 for m in msg.motor_cmd[:12])            # the legs are never touched
    assert arm_sdk.fill_cmd(msg, [], [], [], 7.0, 60.0, 1.5).motor_cmd[29].q == 1.0   # weight clamped


def test_fingertip_reaches_further_than_the_palm(kin):
    k = kin.fk({})
    assert kin.hand_point(k, "left", FINGERTIP_POINT)[0] > kin.hand_point(k, "left")[0] + 0.12
