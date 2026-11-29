"""Desk test of hands-above-batt, run against hands_above_batt + sim_arm (see README, "Hands above the batt").

    ros2 run g1_manipulation arm_desk_test            # group `chain`; exit code 1 if a scenario fails
    ros2 run g1_manipulation arm_desk_test dry        # needs hands_above_batt started with enable_motion false
    ros2 run g1_manipulation arm_desk_test watch      # holds the hands up and logs the weight while you stop the node

It plays everything the node listens to except the arms: the walking state (/walk_to_box/state), the
localizer (/localizer/robot_pose), and the detector (/object_detector/batt_pose and box_pose). It triggers
the node through its services and scores the result from /lowstate (sim_arm) with its own forward
kinematics and its own idea of where the palms belong, and from the messages on /arm_sdk.

Scene (table frame): box centre at (0.95, 1.55), frame top 0.13 m above the table, batt lying on the rim.
The robot faces the box's +y face, torso_link 0.144 m above the table top (0.844 m above the floor, table
top at 0.70 m). DEFAULT_STANDOFF is where walk_to_box stops by default, CLOSE_STANDOFF is close_standoff.env.
"""

from __future__ import annotations

import json
import math
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger
from unitree_hg.msg import LowCmd, LowState

from . import arm_sdk
from .kin import SIDES, G1Kin
from .plan import CMD_JOINTS, UP, pelvis_in_table
from .sim_arm_node import default_urdf

BOX = (0.95, 1.55)
BOX_HALF = 0.32
BOX_TOP_Z = 0.13
BATT_Z = BOX_TOP_Z + 0.0625                 # batt centre: lying on the rim (pose3d.BATT_ON_RIM_Z)
BATT_TOP_Z = BATT_Z + 0.06
TORSO_Z = 0.144
DEFAULT_STANDOFF = 0.50
CLOSE_STANDOFF = 0.15
NODE = "hands_above_batt"
HEIGHT, SPACING = 0.12, 0.24                # the node's defaults (params.yaml)


class DeskTest(Node):
    def __init__(self) -> None:
        super().__init__("arm_desk_test")
        self.kin = G1Kin(default_urdf())
        self.standoff = DEFAULT_STANDOFF
        self.walk_state = "ARRIVED"
        self.send_pose = self.send_batt = self.send_box = True
        self.state, self.t_state = {}, 0.0
        self.sim = {}
        self.q = None                       # CMD_JOINTS from /lowstate
        self.q_log = []                     # (t, q)
        self.cmds = []                      # (t, weight, q of CMD_JOINTS, max |tau|) of every /arm_sdk message
        self.n_intended = 0
        self.results = []
        self.clients_ = {}
        self.idx = [arm_sdk.JOINT_INDEX[j] for j in CMD_JOINTS]
        self.create_subscription(String, f"/{NODE}/state", self.on_state, 10)
        self.create_subscription(String, "/sim_arm/state", lambda m: setattr(self, "sim", json.loads(m.data)), 10)
        self.create_subscription(LowState, "/lowstate", self.on_lowstate, 50)
        self.create_subscription(LowCmd, "/arm_sdk", self.on_cmd, 100)
        self.create_subscription(LowCmd, f"/{NODE}/arm_sdk_intended", self.on_intended, 100)
        self.pub_walk = self.create_publisher(String, "/walk_to_box/state", 10)
        self.pub_pose = self.create_publisher(PoseStamped, "/localizer/robot_pose", 10)
        self.pub_batt = self.create_publisher(PoseStamped, "/object_detector/batt_pose", 10)
        self.pub_box = self.create_publisher(PoseStamped, "/object_detector/box_pose", 10)
        self.create_timer(0.05, self.play_robot)
        self.create_timer(0.2, self.play_detector)

    # ------------------------------------------------------------------ the stand-ins

    def torso(self) -> tuple[float, float, float, float]:
        """torso_link in the table frame: x, y, z, yaw. In front of the box's +y face, looking at it."""
        return BOX[0], BOX[1] + BOX_HALF + self.standoff, TORSO_Z, -math.pi / 2

    def play_robot(self) -> None:
        moving = self.walk_state in ("WALKING", "SETTLING")
        self.pub_walk.publish(String(data=json.dumps(
            {"state": self.walk_state, "reason": "", "not_ready": "", "cmd": [0.2, 0.0, 0.0] if moving else [0.0, 0.0, 0.0],
             "dist_m": 0.6 if moving else 0.02, "box_clearance_m": round(self.standoff, 3)})))
        if self.send_pose:
            x, y, z, yaw = self.torso()
            self.pub_pose.publish(self.pose(x, y, z, yaw))

    def play_detector(self) -> None:
        if self.send_batt:
            self.pub_batt.publish(self.pose(BOX[0], BOX[1], BATT_Z, math.radians(90.0)))     # yaw is 90 deg-ambiguous
        if self.send_box:
            self.pub_box.publish(self.pose(BOX[0], BOX[1], BOX_TOP_Z, 0.0))

    def pose(self, x, y, z, yaw) -> PoseStamped:
        m = PoseStamped()
        m.header.stamp, m.header.frame_id = self.get_clock().now().to_msg(), "table"
        m.pose.position.x, m.pose.position.y, m.pose.position.z = float(x), float(y), float(z)
        m.pose.orientation.z, m.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return m

    # ------------------------------------------------------------------ plumbing

    def on_state(self, m: String) -> None:
        self.state, self.t_state = json.loads(m.data), time.monotonic()

    def on_lowstate(self, m: LowState) -> None:
        self.q = np.array([m.motor_state[i].q for i in self.idx])
        self.q_log.append((time.monotonic(), self.q))

    def on_cmd(self, m: LowCmd) -> None:
        self.cmds.append((time.monotonic(), float(m.motor_cmd[arm_sdk.WEIGHT_INDEX].q),
                          np.array([m.motor_cmd[i].q for i in self.idx]), max(abs(m.motor_cmd[i].tau) for i in self.idx)))

    def on_intended(self, _m: LowCmd) -> None:
        self.n_intended += 1

    def spin(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.01)

    def wait(self, cond, timeout: float) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.01)
            if cond():
                return True
        return False

    def call(self, name: str, srv_type=Trigger, request=None):
        if name not in self.clients_:
            self.clients_[name] = self.create_client(srv_type, name)
        cli = self.clients_[name]
        if not cli.wait_for_service(timeout_sec=15.0):
            raise RuntimeError(f"service {name} is not there")
        fut = cli.call_async(request or srv_type.Request())
        if not self.wait(fut.done, 20.0):
            raise RuntimeError(f"service {name} did not answer")
        return fut.result()

    def set_param(self, node: str, name: str, value) -> None:
        pv = ParameterValue()
        if isinstance(value, bool):
            pv.type, pv.bool_value = ParameterType.PARAMETER_BOOL, value
        elif isinstance(value, str):
            pv.type, pv.string_value = ParameterType.PARAMETER_STRING, value
        else:
            pv.type, pv.double_value = ParameterType.PARAMETER_DOUBLE, float(value)
        res = self.call(f"/{node}/set_parameters", SetParameters,
                        SetParameters.Request(parameters=[Parameter(name=name, value=pv)]))
        if not res.results[0].successful:
            raise RuntimeError(f"{node}.{name} = {value}: {res.results[0].reason}")

    def record(self, group: str, name: str, ok: bool, detail: str) -> None:
        self.results.append((group, name, ok, detail))
        self.get_logger().info(f"[{'PASS' if ok else 'FAIL'}] {group} / {name}: {detail}")

    # ------------------------------------------------------------------ helpers

    def st(self) -> str:
        return self.state.get("state", "?") if time.monotonic() - self.t_state < 1.0 else "?"

    def move(self) -> tuple[bool, str]:
        r = self.call(f"/{NODE}/move")
        return r.success, r.message

    def back(self) -> tuple[bool, str]:
        r = self.call(f"/{NODE}/return")
        return r.success, r.message

    def ready(self, timeout: float = 15.0) -> bool:
        """Node idle, weight 0, fresh inputs."""
        self.spin(0.5)
        return self.wait(lambda: self.st() == "IDLE" and self.state.get("not_ready") == "" and self.q is not None, timeout)

    def place(self, standoff: float, walk_state: str = "ARRIVED") -> None:
        self.standoff, self.walk_state = standoff, walk_state
        self.send_pose = self.send_batt = self.send_box = True
        self.spin(0.6)

    def palms(self, forward_short: float = 0.0) -> dict:
        """Where the palms are (FK of /lowstate) against where this test wants them. The robot looks along
        -y of the table, so its left is +x. Per side: (distance mm, horizontal mm, height mm, tilt deg)."""
        x, y, z, yaw = self.torso()
        T = np.eye(4)
        T[:3, :3] = [[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]]
        T[:3, 3] = [x, y, z]
        # the pelvis stands still: it is where the (constant) torso pose puts it with a straight waist. So a
        # waist that gives way under the raised arms shows up here as hands that hang low.
        k = self.kin.fk(dict(zip(CMD_JOINTS, self.q)), pelvis_in_table(self.kin, {}, T))
        out = {}
        for s, sign in (("left", 1.0), ("right", -1.0)):
            want = np.array([BOX[0] + sign * SPACING / 2, BOX[1] + forward_short, BATT_TOP_Z + HEIGHT])
            pt, up, _ = self.kin.palm(k, s)
            d = pt - want
            out[s] = (float(np.linalg.norm(d)) * 1000, float(np.hypot(d[0], d[1])) * 1000, float(d[2]) * 1000,
                      math.degrees(math.acos(float(np.clip(up @ UP, -1, 1)))))
        return out

    def speeds(self, since: float) -> tuple[float, float]:
        """Peak joint speed [rad/s] since `since`: of the simulated joints, and of the command on /arm_sdk."""
        log = [(t, q) for t, q in self.q_log if t >= since]
        meas = max((float(np.abs(b[1] - a[1]).max()) / max(b[0] - a[0], 1e-3) for a, b in zip(log[:-10], log[10:])),
                   default=0.0)
        cm = [(t, q) for t, w, q, _ in self.cmds if t >= since]
        cmd = max((float(np.abs(b[1] - a[1]).max()) / max(b[0] - a[0], 1e-3) for a, b in zip(cm[:-10], cm[10:])),
                  default=0.0)
        return meas, cmd

    def weight_steps(self, since: float) -> tuple[float, float, float]:
        """Largest rise and largest drop of the weight between two /arm_sdk messages, and the last weight."""
        w = [c[1] for c in self.cmds if c[0] >= since]
        if not w:
            return 0.0, 0.0, 0.0
        d = np.diff([0.0] + w)
        return float(d.max()), float(-d.min()), w[-1]

    def fmt(self, palms: dict) -> str:
        return ", ".join(f"{s} palm {v[0]:.1f} mm off ({v[1]:.1f} horizontal, {v[2]:+.1f} height), {v[3]:.1f} deg off level"
                         for s, v in palms.items())

    def go_and_score(self, group: str, name: str, max_mm: float = 10.0, short: float = 0.0, expect_source: str = "batt",
                     speed_cap: float = 0.4, min_mm: float = 0.0, max_tilt: float = 2.0) -> None:
        """move -> HOLDING -> score with FK -> return -> IDLE with weight 0."""
        if not self.ready():
            self.record(group, name, False, f"node not ready: {self.state.get('not_ready')!r}, state {self.st()}")
            return
        q0, t0 = self.q.copy(), time.monotonic()
        ok, msg = self.move()
        if not ok:
            self.record(group, name, False, f"move refused: {msg}")
            return
        if not self.wait(lambda: self.st() in ("HOLDING", "FAULT"), 60.0) or self.st() != "HOLDING":
            self.record(group, name, False, f"did not reach HOLDING: state {self.st()}, {self.state.get('reason')}")
            self.back()
            self.wait(lambda: self.st() == "IDLE", 60.0)
            return
        t_move = time.monotonic() - t0
        self.spin(2.5)                                           # settle; the node measures after settle_s too
        st = dict(self.state)
        short_m = st.get("short_m", 0.0) if short else 0.0
        palms = self.palms(forward_short=short_m)               # the robot looks along -y: short = towards +y
        v_meas, v_cmd = self.speeds(t0)
        up, _, w_hold = self.weight_steps(t0)
        tau = max((c[3] for c in self.cmds if c[0] >= t0), default=0.0)
        t1 = time.monotonic()
        self.back()
        done = self.wait(lambda: self.st() == "IDLE", 60.0)
        self.spin(1.5)
        _, down, w_end = self.weight_steps(t1)
        v_back, v_back_cmd = self.speeds(t1)
        home = float(np.abs(self.q - q0).max())
        worst = max(v[0] for v in palms.values())
        tilt = max(v[3] for v in palms.values())
        good = (min_mm <= worst <= max_mm and tilt <= max_tilt and max(v_cmd, v_back_cmd) <= speed_cap * 1.08
                and max(v_meas, v_back) <= speed_cap * 1.25 and w_hold == 1.0 and up <= 0.045 and down <= 0.025
                and done and w_end == 0.0 and home < 0.02 and st.get("target_source") == expect_source
                and (abs(short_m - short) < 0.03))
        self.record(group, name, good,
                    f"{self.fmt(palms)}; target {st.get('target_source')}, {st.get('waypoints')} waypoint(s), "
                    f"hands short of the centre {st.get('short_m')} m, reach {st.get('reach_m')} m; out in {t_move:.1f} s; "
                    f"peak joint speed out {v_meas:.3f} (command {v_cmd:.3f}), back {v_back:.3f} (command {v_back_cmd:.3f}) rad/s; "
                    f"weight: largest rise {up:.3f}, largest drop {down:.3f} per message, at the target {w_hold:.2f}, "
                    f"at the end {w_end:.2f}; largest feed-forward torque {tau:.1f} N m; joints back within {home:.4f} rad; "
                    f"node's own palm check {st.get('palm_err')}")

    def refused(self, group: str, name: str, words: tuple, setup=None) -> None:
        if setup:
            setup()
        n0 = len(self.cmds)
        ok, msg = self.move()
        self.spin(0.5)
        good = (not ok) and all(w in msg for w in words) and len(self.cmds) == n0 and self.st() == "IDLE"
        self.record(group, name, good, f"{msg} | /arm_sdk messages caused: {len(self.cmds) - n0}")

    # ------------------------------------------------------------------ scenario groups

    def group_chain(self) -> None:
        g = "chain"
        if not self.wait(lambda: self.state.get("enable_motion") is True, 15.0):
            self.record(g, "node runs with motion enabled", False, f"state {self.state}: start it with sim_arm.env")
            return
        self.place(DEFAULT_STANDOFF, "WALKING")
        self.refused(g, "refused while the robot walks", ("still walking",))
        self.place(DEFAULT_STANDOFF, "STOPPED")
        self.refused(g, "refused when the walk stopped before arriving", ("has not arrived",))
        self.place(DEFAULT_STANDOFF)
        self.ready()
        self.refused(g, "default stand-off 0.50 m: refused, out of reach, with numbers",
                     ("out of reach", "0.82 m ahead", "closer"))
        self.place(CLOSE_STANDOFF)
        self.ready()
        self.refused(g, "refused when the robot pose is stale", ("robot pose is stale",),
                     setup=lambda: (setattr(self, "send_pose", False), self.spin(1.6)))
        self.place(CLOSE_STANDOFF)
        nothing_yet = len(self.cmds) == 0
        self.record(g, "nothing was sent on /arm_sdk by any refusal", nothing_yet, f"{len(self.cmds)} messages so far")

        self.go_and_score(g, f"close stand-off {CLOSE_STANDOFF} m: hands above the batt centre, then return and release")

        self.set_param(NODE, "gravity_ff_scale", 0.0)
        self.go_and_score(g, "the same without torque feed-forward (tau 0 as in Unitree's basic example): the hands hang low",
                          max_mm=160.0, min_mm=60.0, max_tilt=20.0)
        self.set_param(NODE, "gravity_ff_scale", 1.0)

        self.place(DEFAULT_STANDOFF)
        self.set_param(NODE, "out_of_reach", "shorten")
        self.go_and_score(g, "default stand-off with out_of_reach: shorten: approach height, short of the centre",
                          short=0.35)
        self.place(CLOSE_STANDOFF + 0.05)
        self.go_and_score(g, "close stand-off, stopped at the far end of the walk tolerance (0.20 m), shorten: 5 cm short",
                          short=0.05)
        self.set_param(NODE, "out_of_reach", "refuse")

        # batt pose gone: box centre instead; Enter (return) in the middle of the move
        self.place(CLOSE_STANDOFF)
        self.set_param(NODE, "target_max_age_s", 2.0)
        self.send_batt = False
        self.spin(2.6)
        if self.ready():
            t0 = time.monotonic()
            ok, msg = self.move()
            self.spin(5.0)
            mid = self.st()
            src = self.state.get("target_source")
            self.back()
            done = self.wait(lambda: self.st() == "IDLE", 60.0)
            self.spin(1.0)
            _, down, w_end = self.weight_steps(t0)
            v_meas, v_cmd = self.speeds(t0)
            self.record(g, "no batt pose: the box centre is used; return in the middle of the move",
                        ok and "box" in msg.lower() + str(src) and src == "box" and mid == "MOVING" and done
                        and w_end == 0.0 and down <= 0.025 and v_cmd <= 0.42,
                        f"{msg}; target {src}; state when stopped {mid}; weight at the end {w_end:.2f}, largest drop "
                        f"{down:.3f}; peak joint speed {v_meas:.3f} (command {v_cmd:.3f}) rad/s")
        else:
            self.record(g, "no batt pose: the box centre is used", False, f"not ready: {self.state.get('not_ready')}")
        self.send_box = False
        self.spin(2.6)
        self.refused(g, "refused when neither batt nor box pose is fresh", ("no fresh target pose",))
        self.send_batt = self.send_box = True
        self.set_param(NODE, "target_max_age_s", 10.0)

        # an arm is blocked: the node must stop, hold the measured angles, and still return and release
        self.place(CLOSE_STANDOFF)
        if self.ready():
            t0 = time.monotonic()
            self.move()
            self.wait(lambda: self.st() == "MOVING", 5.0)
            self.spin(3.0)
            self.set_param("sim_arm", "stuck", True)
            fault = self.wait(lambda: self.st() == "FAULT", 15.0)
            t_fault = time.monotonic()
            reason = self.state.get("reason")
            self.spin(1.0)
            hold = [c for c in self.cmds if c[0] >= t_fault + 0.5]
            hold_err = float(np.abs(hold[-1][2] - self.q).max()) if hold else 9.0
            w_fault = hold[-1][1] if hold else -1.0
            self.set_param("sim_arm", "stuck", False)
            self.back()
            done = self.wait(lambda: self.st() == "IDLE", 60.0)
            self.spin(1.0)
            _, down, w_end = self.weight_steps(t0)
            self.record(g, "blocked arm: tracking error stops the move, holds the measured angles, then returns",
                        fault and "tracking error" in str(reason) and hold_err < 0.02 and w_fault == 1.0 and done
                        and w_end == 0.0 and down <= 0.025,
                        f"FAULT: {reason}; held command within {hold_err:.3f} rad of the measured angles at weight "
                        f"{w_fault:.2f}; weight at the end {w_end:.2f}, largest drop {down:.3f}")
        self.set_param("sim_arm", "stuck", False)

    def group_dry(self) -> None:
        g = "dry"
        self.wait(lambda: "enable_motion" in self.state, 15.0)
        if self.state.get("enable_motion") is not False:
            self.record(g, "node runs as a dry run", False, "start hands_above_batt with ARM_ENABLE_MOTION=false")
            return
        self.place(CLOSE_STANDOFF)
        if not self.ready():
            self.record(g, "dry run", False, f"not ready: {self.state.get('not_ready')}")
            return
        q0, n0 = self.q.copy(), self.n_intended
        ok, msg = self.move()
        hold = self.wait(lambda: self.st() == "HOLDING", 60.0)
        self.back()
        done = self.wait(lambda: self.st() == "IDLE", 60.0)
        self.spin(1.0)
        moved = float(np.abs(self.q - q0).max())
        self.record(g, "dry run: the plan is played on ~/arm_sdk_intended, nothing on /arm_sdk, the arms stay",
                    ok and hold and done and len(self.cmds) == 0 and self.n_intended > n0 + 100 and moved < 1e-3,
                    f"{msg}; /arm_sdk messages {len(self.cmds)}, intended messages {self.n_intended - n0}, "
                    f"simulated joints moved {moved:.4f} rad")

    def group_play(self) -> None:
        """Only play the robot's side (arrived at the close stand-off, batt and box seen) for 10 minutes, so
        that the operator terminal can be tried at the desk: docker compose ... run --rm hands_above_batt."""
        self.place(CLOSE_STANDOFF)
        self.get_logger().info("playing: robot ARRIVED at the close stand-off, batt and box poses. Ctrl-C to end.")
        try:
            self.spin(600.0)
        except KeyboardInterrupt:
            pass
        self.record("play", "stand-ins played", True, f"last node state {self.st()}, simulated weight {self.sim.get('weight')}")

    def group_watch(self) -> None:
        """Raise the hands and hold. Stop the node from outside (docker compose stop, Ctrl-C): the weight must
        ramp down, not drop."""
        g = "watch"
        self.place(CLOSE_STANDOFF)
        if not self.ready():
            self.record(g, "shutdown release", False, f"not ready: {self.state.get('not_ready')}")
            return
        self.move()
        if not self.wait(lambda: self.st() == "HOLDING", 60.0):
            self.record(g, "shutdown release", False, f"state {self.st()}")
            return
        self.get_logger().info("HOLDING: stop the hands_above_batt container now (30 s) ...")
        t0 = time.monotonic()
        gone = self.wait(lambda: time.monotonic() - self.t_state > 1.5, 30.0)
        self.wait(lambda: self.cmds[-1][1] <= 0.0, 15.0)             # the ramp runs while the node shuts down
        self.spin(1.0)
        w = [(t, c) for t, c, _, _ in self.cmds if t >= t0]
        ws = [c for _, c in w]
        first = next((t for t, c in w if c < 1.0), None)
        last = next((t for t, c in w if c <= 0.0), None)
        drop = float(-np.diff(ws).min()) if len(ws) > 1 else 9.0
        self.record(g, "node stopped from outside while the hands are up: the weight ramps to 0",
                    gone and ws and ws[-1] == 0.0 and drop <= 0.025 and first is not None and last is not None,
                    f"node gone: {gone}; last weight {ws[-1] if ws else None}; largest drop per message {drop:.4f}; "
                    f"ramp took {(last - first) if first and last else float('nan'):.2f} s; simulated weight now "
                    f"{self.sim.get('weight')}")


def main() -> None:
    rclpy.init()
    node = DeskTest()
    groups = sys.argv[1:] or ["chain"]
    try:
        for name in groups:
            getattr(node, f"group_{name}")()
    finally:
        fails = [r for r in node.results if not r[2]]
        print(f"\n{len(node.results) - len(fails)} passed, {len(fails)} failed", flush=True)
        for g, n, ok, detail in node.results:
            print(f"  [{'PASS' if ok else 'FAIL'}] {g} / {n}\n         {detail}", flush=True)
        node.destroy_node()
        rclpy.try_shutdown()
    sys.exit(1 if fails or not node.results else 0)


if __name__ == "__main__":
    main()
