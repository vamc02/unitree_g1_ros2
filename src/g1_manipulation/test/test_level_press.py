"""Unit tests for the force-limited levelling press algorithm (numpy only, no ROS, no simulator)."""
from pathlib import Path

import numpy as np

from g1_manipulation.kin import ARM_JOINTS, SIDES, WAIST_JOINTS, G1Kin
from g1_manipulation.level_press import LevelPress, LevelPressCfg

TOP = 0.83


def _urdf_path() -> str:
    src = Path(__file__).resolve().parents[2] / "g1_robot" / "urdf" / "g1_29dof.urdf"
    if src.exists():
        return str(src)
    from ament_index_python.packages import get_package_share_directory
    return get_package_share_directory("g1_robot") + "/urdf/g1_29dof.urdf"


class FakeIO:
    dt = 0.02

    def __init__(self, kin, surface, stiffness=1500.0, friction=5.0):
        self.kin, self.k_spring, self.friction = kin, stiffness, friction
        self.surface = dict(surface)
        self.names = WAIST_JOINTS + ARM_JOINTS["left"] + ARM_JOINTS["right"]
        self.q = {n: 0.0 for n in self.names}
        self.force = {s: 0.0 for s in SIDES}
        self.ticks = 0

    def base_pose(self):
        T = np.eye(4)
        T[2, 3] = 0.793
        return T

    def read_joints(self):
        return dict(self.q)

    def read_joint_torques(self):
        k = self.kin.fk(self.q, self.base_pose())
        tau = dict(zip(self.names, self.kin.gravity_torques(k, self.names)))
        for s in SIDES:
            J = self.kin.jacobian(k, s, self.names)[:3]
            for n, t in zip(self.names, J.T @ np.array([0.0, 0.0, self.force[s]])):
                tau[n] -= t
        return tau

    def read_finger_forces(self):
        return {s: np.full(6, 0.1 * self.force[s] / 9.81 * 1000 / 6) for s in SIDES}

    def command_joints(self, q):
        self.q.update(q)

    def set_hand_angles(self, side, angles):
        pass

    def tick(self):
        self.ticks += 1
        k = self.kin.fk(self.q, self.base_pose())
        for s in SIDES:
            h = self.kin.palm(k, s)[0][2] - TOP
            if h < self.surface[s]:
                self.surface[s] = max(h, 0.0)
            pen = self.surface[s] - h
            self.force[s] = 0.0 if pen < 0 else (self.friction if self.surface[s] > 0 else 0.0) + self.k_spring * pen


def _run(surface, **cfg):
    kin = G1Kin(_urdf_path())
    io = FakeIO(kin, surface)
    q = {f"{s}_{j}_joint": (-v if s == "right" and j == "shoulder_roll" else v) for s in SIDES
         for j, v in {"shoulder_pitch": -0.4, "shoulder_roll": 0.2, "elbow": 1.0}.items()}
    outline = np.array([[0.18, -0.2525, TOP], [0.705, -0.2525, TOP], [0.705, 0.2525, TOP], [0.18, 0.2525, TOP]])
    algo = LevelPress(io, kin, (0.44, 0.0, TOP), (0, 0, 1), outline,
                      LevelPressCfg(rows=1, centre=False, touch_offset=0.0, **cfg))
    for _ in range(60):
        q, _ = kin.ik_palms(q, algo.start_targets(), algo.joints, algo.n, algo.e1, algo.T, rest=algo.rest)
    io.q.update(q)
    return algo.run(), io


def test_proud_point_is_pressed_then_verified():
    res, _ = _run({"left": 0.030, "right": 0.0})
    first = {r["side"]: r for r in res["presses"] if r["pass"] == 1}
    assert first["left"]["stop"] == first["right"]["stop"] == "depth"
    assert 20 < first["left"]["contact_height_mm"] < 31 and abs(first["right"]["contact_height_mm"]) < 3
    assert all(4.9 <= r["depth_max_mm"] < 9 for r in res["presses"])
    assert [r["side"] for r in res["presses"] if r["pass"] == 2] == ["left"]
    assert res["all_points_done"] and not res["limit_exceeded"]
    assert abs(first["right"]["peak_arm_force_N"] - 1500 * first["right"]["depth_max_mm"] / 1000) < 1.5


def test_force_stop_before_depth_is_reported_blocked():
    res, _ = _run({"left": 0.0, "right": 0.0}, arm_force_limit=5.0, arm_force_stop=4.0)
    assert all(r["stop"] == "force" and r["stop_by"] == "arm" for r in res["presses"])
    assert all(r["depth_max_mm"] < 5 for r in res["presses"])
    assert all(p["status"] == "blocked" for p in res["points"]) and not res["all_points_done"]
    assert res["peak_arm_force_N"] <= 5.0 and not res["limit_exceeded"]
