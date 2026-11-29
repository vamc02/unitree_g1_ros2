"""Closed-loop desk test of walk-to-box, run against the sim stack (see README, "Walk to the box").

    ros2 run g1_navigation walk_desk_test                 # every scenario; exit code 1 if one fails
    ros2 run g1_navigation walk_desk_test converge stops  # only these groups (converge | stops | fixed)

It plays the operator and the detector:
  - publishes the box pose on /object_detector/box_pose (like the detector will), alternately in the table
    frame and in a made-up camera frame it broadcasts on TF, with the yaw turned by a random multiple of
    90 deg in every message;
  - moves the simulated robot (sim_robot) to a start pose, waits until the localizer has found it, calls
    /walk_to_box/start and scores the result against sim_robot's ground truth;
  - triggers each stop rule while the robot walks and checks the state, the reason and that the simulated
    robot really stands still afterwards.
Group `fixed` expects walk_to_box to run with goal_source:=fixed and publishes no box pose.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist, Vector3
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster
from unitree_api.msg import Request

from . import unitree_loco as loco
from .controller import Rect, wrap

BOX = (0.95, 1.55, 0.0)             # x, y (m), yaw (rad) in the table frame; the same as fixed_box_pose
FAR_BOX = (0.35, 1.55, 0.0)         # for the stop tests: a 1.2 m walk, long enough to interrupt
BOX_HALF = 0.32
STARTS = {                          # torso x, y (m), yaw (deg): places where the head camera sees table markers
    "default desk pose": (1.05, 2.25, -85.0),
    "right of the box, turned 60 deg": (1.60, 2.25, -150.0),
    "left of the box, turned 50 deg": (0.40, 2.30, -40.0),
}
CAM = ((2.0, 4.0, 1.5), (0.0, 0.0, math.radians(200)))      # made-up camera frame: xyz, then yaw only


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class DeskTest(Node):
    def __init__(self) -> None:
        super().__init__("walk_desk_test")
        self.truth = None
        self.state = {}
        self.t_state = 0.0
        self.requests = []                  # (t, vx, vy, wz) of every SetVelocity on the robot's request topic
        self.publish_box = True
        self.box = BOX
        self.n_box = 0
        self.rng = random.Random(0)
        self.results = []
        self.create_subscription(PoseStamped, "/sim_robot/true_pose", self.on_truth, 10)
        self.create_subscription(String, "/walk_to_box/state", self.on_state, 10)
        self.create_subscription(Request, loco.REQUEST_TOPIC, self.on_request, 50)
        self.pub_box = self.create_publisher(PoseStamped, "/object_detector/box_pose", 10)
        self.pub_teleop = self.create_publisher(Twist, "/sim_robot/teleop", 10)
        self.static_tf = StaticTransformBroadcaster(self)
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = self.get_clock().now().to_msg(), "table", "fake_camera"
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = CAM[0]
        t.transform.rotation.z, t.transform.rotation.w = math.sin(CAM[1][2] / 2), math.cos(CAM[1][2] / 2)
        self.static_tf.sendTransform(t)
        self.clients_ = {}
        self.create_timer(0.2, self.send_box)

    # ------------------------------------------------------------------ plumbing

    def on_truth(self, m: PoseStamped) -> None:
        self.truth = (m.pose.position.x, m.pose.position.y, yaw_of(m.pose.orientation))

    def on_state(self, m: String) -> None:
        self.state, self.t_state = json.loads(m.data), time.monotonic()

    def on_request(self, m: Request) -> None:
        if m.header.identity.api_id == loco.API_SET_VELOCITY:
            self.requests.append((time.monotonic(), *loco.parse_velocity_parameter(m.parameter)[:3]))

    def send_box(self) -> None:
        """The stand-in detector: box pose with a 90 deg-ambiguous yaw, in the table or the fake camera frame."""
        if not self.publish_box:
            return
        self.n_box += 1
        x, y, yaw = self.box
        yaw += self.rng.randrange(4) * math.pi / 2
        m = PoseStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        if self.n_box % 2:
            m.header.frame_id = "table"
            m.pose.position.x, m.pose.position.y, m.pose.position.z = x, y, 0.0
        else:                               # the same pose expressed in the camera frame (yaw-only transform)
            m.header.frame_id = "fake_camera"
            c, s = math.cos(-CAM[1][2]), math.sin(-CAM[1][2])
            dx, dy = x - CAM[0][0], y - CAM[0][1]
            m.pose.position.x, m.pose.position.y, m.pose.position.z = c * dx - s * dy, s * dx + c * dy, -CAM[0][2]
            yaw -= CAM[1][2]
        m.pose.orientation.z, m.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.pub_box.publish(m)

    def spin(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.02)

    def wait(self, cond, timeout: float) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.02)
            if cond():
                return True
        return False

    def call(self, name: str, srv_type=Trigger, request=None):
        if name not in self.clients_:
            self.clients_[name] = self.create_client(srv_type, name)
        cli = self.clients_[name]
        if not cli.wait_for_service(timeout_sec=10.0):
            raise RuntimeError(f"service {name} is not there")
        fut = cli.call_async(request or srv_type.Request())
        if not self.wait(fut.done, 10.0):
            raise RuntimeError(f"service {name} did not answer")
        return fut.result()

    def set_param(self, node: str, name: str, value) -> None:
        pv = ParameterValue()
        if isinstance(value, bool):
            pv.type, pv.bool_value = ParameterType.PARAMETER_BOOL, value
        elif isinstance(value, str):
            pv.type, pv.string_value = ParameterType.PARAMETER_STRING, value
        elif isinstance(value, (list, tuple)):
            pv.type, pv.double_array_value = ParameterType.PARAMETER_DOUBLE_ARRAY, [float(v) for v in value]
        else:
            pv.type, pv.double_value = ParameterType.PARAMETER_DOUBLE, float(value)
        res = self.call(f"/{node}/set_parameters", SetParameters,
                        SetParameters.Request(parameters=[Parameter(name=name, value=pv)]))
        if not res.results[0].successful:
            raise RuntimeError(f"{node}.{name} = {value}: {res.results[0].reason}")

    # ------------------------------------------------------------------ helpers

    def est_error(self) -> float:
        p = self.state.get("pose")
        if p is None or self.truth is None or time.monotonic() - self.t_state > 1.0:
            return 9.0
        return math.hypot(p[0] - self.truth[0], p[1] - self.truth[1])

    def place(self, pose, timeout: float = 25.0) -> bool:
        """Put the simulated robot at `pose` and wait until the localizer agrees and the controller is ready."""
        self.call("/walk_to_box/stop")
        self.call("/loco_sender/resume")
        self.set_param("sim_robot", "camera_blind", False)
        self.set_param("sim_robot", "odom_frozen", False)
        self.set_param("sim_robot", "teleport", pose)
        self.spin(0.5)
        self.call("/localizer/reset")
        return self.wait(lambda: self.est_error() < 0.03 and self.state.get("not_ready") == ""
                         and (self.state.get("fix_age_s") or 9) < 2.0, timeout)

    def start(self) -> tuple[bool, str]:
        r = self.call("/walk_to_box/start")
        return r.success, r.message

    def robot_speed(self, over: float = 1.0) -> float:
        a = self.truth
        self.spin(over)
        b = self.truth
        return math.hypot(b[0] - a[0], b[1] - a[1]) / over + abs(wrap(b[2] - a[2])) / over

    def moving_requests(self, since: float) -> int:
        return sum(1 for t, vx, vy, wz in self.requests if t >= since and (abs(vx) + abs(vy) + abs(wz)) > 1e-4)

    def record(self, group: str, name: str, ok: bool, detail: str) -> None:
        self.results.append((group, name, ok, detail))
        self.get_logger().info(f"[{'PASS' if ok else 'FAIL'}] {group} / {name}: {detail}")

    def walk_and_score(self, group: str, name: str, timeout: float = 90.0) -> None:
        """Start, wait for the end of the walk, score against the ground truth."""
        est0 = self.est_error()
        t0 = time.monotonic()
        d0 = self.state.get("dist_m")
        ok, msg = self.start()
        if not ok:
            self.record(group, name, False, msg)
            return
        min_clear = [9.0]
        box = Rect(self.box[0], self.box[1], self.box[2], BOX_HALF, BOX_HALF)

        def done():
            min_clear[0] = min(min_clear[0], box.distance(self.truth[0], self.truth[1])[0])
            return self.state.get("state") in ("ARRIVED", "STOPPED")
        self.wait(lambda: self.state.get("state") in ("WALKING", "SETTLING"), 2.0)   # the state topic catches up
        self.wait(done, timeout)
        t_walk = time.monotonic() - t0
        self.spin(2.5)                                         # let the simulated robot coast to a stop
        st, goal = self.state, self.state.get("goal")
        if st.get("state") != "ARRIVED" or goal is None:
            self.record(group, name, False, f"ended in {st.get('state')} ({st.get('reason')}) after {t_walk:.1f} s")
            return
        err = math.hypot(self.truth[0] - goal[0], self.truth[1] - goal[1])
        yaw_err = math.degrees(wrap(self.truth[2] - math.radians(goal[2])))
        speed = self.robot_speed(1.0)
        ok = err < 0.10 and abs(yaw_err) < 8.0 and speed < 0.005 and min_clear[0] > 0.35
        self.record(group, name, ok,
                    f"start {d0} m from the goal -> true final error {err * 1000:.0f} mm, {yaw_err:+.1f} deg; "
                    f"{t_walk:.1f} s; retries {st.get('retries')}; closest to the box face {min_clear[0]:.2f} m; "
                    f"localizer error at start {est0 * 1000:.0f} mm, at the end {self.est_error() * 1000:.0f} mm; "
                    f"goal {goal}")

    # ------------------------------------------------------------------ scenario groups

    def group_converge(self) -> None:
        g = "converge"
        self.set_param("walk_to_box", "approach", "+y")
        # nothing moves before start(): the controller shows an intended command but sends zero
        self.place(STARTS["right of the box, turned 60 deg"])
        t0 = time.monotonic()
        self.spin(3.0)
        st = self.state
        idle_ok = (st.get("state") in ("IDLE", "STOPPED") and st.get("cmd") == [0.0, 0.0, 0.0]
                   and any(abs(v) > 0.01 for v in st.get("intended", [0])) and self.moving_requests(t0) == 0)
        self.record(g, "no motion before start", idle_ok,
                    f"state {st.get('state')}, cmd {st.get('cmd')}, intended {st.get('intended')}, "
                    f"non-zero requests to the robot: {self.moving_requests(t0)}")
        for name, pose in STARTS.items():
            if not self.place(pose):
                self.record(g, name, False, f"localizer did not find the robot at {pose} "
                                            f"(error {self.est_error():.2f} m, {self.state.get('not_ready')})")
                continue
            self.walk_and_score(g, name)
        # auto side: from the right the nearest face is the +x one, and that goal must be moved out of the table
        self.set_param("walk_to_box", "approach", "auto")
        if self.place((1.75, 1.95, 180.0)):
            self.walk_and_score(g, "approach auto from the right (stands at the +x face)")
        else:
            self.record(g, "approach auto from the right", False, "robot not localized there")
        self.set_param("walk_to_box", "approach", "+y")
        # far start: walk the robot 1.0 m back with the "remote" (odometry only, no marker in view), then start
        self.place(STARTS["default desk pose"])
        end = time.monotonic() + 5.0
        while time.monotonic() < end:
            self.pub_teleop.publish(Twist(linear=Vector3(x=-0.2)))
            self.spin(0.1)
        self.spin(8.0)
        ok, msg = self.start()
        self.record(g, "far start refused while the marker fix is old", (not ok) and "fix_stale" in msg, msg)
        self.set_param("walk_to_box", "fix_stop_after_s", 120.0)
        self.set_param("walk_to_box", "max_blind_travel_m", 2.0)
        self.walk_and_score(g, "1 m back, start on odometry only (limits raised by the operator)")
        self.set_param("walk_to_box", "fix_stop_after_s", 10.0)
        self.set_param("walk_to_box", "max_blind_travel_m", 1.0)

    def expect_stop(self, name: str, word: str, trigger, timeout: float = 20.0, setup=None, cleanup=None) -> None:
        g = "stops"
        if setup:
            setup()
        if not self.place(STARTS["right of the box, turned 60 deg"]):
            self.record(g, name, False, "robot not localized at the start pose")
            return
        ok, msg = self.start()
        t0 = time.monotonic()
        self.spin(1.2)
        was_moving = self.state.get("state") == "WALKING" and self.moving_requests(t0) > 0
        trigger()
        t1 = time.monotonic()
        self.wait(lambda: self.state.get("state") == "STOPPED", timeout)
        t_stop = time.monotonic() - t1
        st = dict(self.state)
        self.spin(1.5)
        t2 = time.monotonic()
        speed = self.robot_speed(1.0)
        good = (ok and was_moving and st.get("state") == "STOPPED" and str(st.get("reason", "")).startswith(word)
                and speed < 0.005 and self.moving_requests(t2) == 0)
        self.record(g, name, good, f"walking before: {was_moving}; {st.get('state')} after {t_stop:.1f} s: "
                                   f"{st.get('reason')!r}; robot speed afterwards {speed:.3f}")
        if cleanup:
            cleanup()

    def group_stops(self) -> None:
        g = "stops"
        sp = self.set_param
        self.set_param("walk_to_box", "approach", "+y")
        self.box = FAR_BOX
        self.expect_stop("operator stop (/walk_to_box/stop)", "operator", lambda: self.call("/walk_to_box/stop"))
        self.expect_stop("pose jump (robot moved 0.4 m by hand)", "pose_jump",
                         lambda: sp("sim_robot", "teleport", STARTS["default desk pose"]))
        self.expect_stop("marker fix stale (camera blind)", "fix_stale", lambda: sp("sim_robot", "camera_blind", True),
                         setup=lambda: sp("walk_to_box", "fix_stop_after_s", 4.0),
                         cleanup=lambda: sp("walk_to_box", "fix_stop_after_s", 10.0))
        self.expect_stop("blind travel limit (camera blind)", "blind_travel", lambda: sp("sim_robot", "camera_blind", True),
                         setup=lambda: sp("walk_to_box", "max_blind_travel_m", 0.10),
                         cleanup=lambda: sp("walk_to_box", "max_blind_travel_m", 1.0))

        def blind_and_freeze():
            sp("sim_robot", "camera_blind", True)
            sp("sim_robot", "odom_frozen", True)
        self.expect_stop("pose frozen (camera blind + odometry dead)", "pose_frozen", blind_and_freeze,
                         setup=lambda: sp("walk_to_box", "frozen_check_m", 0.08),
                         cleanup=lambda: sp("walk_to_box", "frozen_check_m", 0.30))
        self.expect_stop("walk timeout", "timeout", lambda: None,
                         setup=lambda: sp("walk_to_box", "walk_timeout_s", 2.0),
                         cleanup=lambda: sp("walk_to_box", "walk_timeout_s", 60.0))

        def move_box():
            self.box = (FAR_BOX[0] + 0.30, FAR_BOX[1], FAR_BOX[2])
        self.expect_stop("box detection moved 0.3 m during the walk", "goal_moved", move_box,
                         cleanup=lambda: setattr(self, "box", FAR_BOX))

        def no_box():
            self.publish_box = False
        self.expect_stop("tracked goal: detections end", "goal_stale", no_box,
                         setup=lambda: sp("walk_to_box", "track_goal", True),
                         cleanup=lambda: (sp("walk_to_box", "track_goal", False), setattr(self, "publish_box", True)))

        # the sender's own stop: the controller keeps asking, the robot gets zero
        if self.place(STARTS["right of the box, turned 60 deg"]):
            self.start()
            self.spin(1.2)
            self.call("/loco_sender/stop")
            self.spin(1.5)
            t0 = time.monotonic()
            speed = self.robot_speed(1.0)
            ctrl_cmd = self.state.get("cmd")
            self.record(g, "sender stop (/loco_sender/stop) overrides a walking controller",
                        speed < 0.005 and self.moving_requests(t0) == 0 and self.state.get("state") == "WALKING",
                        f"controller still {self.state.get('state')} with cmd {ctrl_cmd}; non-zero requests "
                        f"{self.moving_requests(t0)}; robot speed {speed:.3f}")
            self.call("/walk_to_box/stop")
            self.call("/loco_sender/resume")

        # starts that must be refused
        self.box = BOX

        def refused(name, word, setup, cleanup, pose=STARTS["default desk pose"], need_place=True):
            placed = self.place(pose, 25.0 if need_place else 4.0)
            setup()
            self.spin(1.0)
            t0 = time.monotonic()
            ok, msg = self.start()
            self.spin(1.0)
            self.record(g, name, (placed or not need_place) and not ok and word in msg and self.moving_requests(t0) == 0, msg)
            cleanup()

        refused("start refused: box detection stale", "goal_stale",
                lambda: (setattr(self, "publish_box", False), self.spin(6.0)), lambda: setattr(self, "publish_box", True))
        refused("start refused: goal implausibly far", "goal_too_far",
                lambda: setattr(self, "box", (0.95, -3.0, 0.0)), lambda: setattr(self, "box", BOX))
        refused("start refused: robot inside the box keep-out", "keepout",
                lambda: setattr(self, "box", (1.05, 1.75, 0.0)), lambda: setattr(self, "box", BOX))
        refused("start refused: not localized (no marker in view)", "pose_stale", lambda: None, lambda: None,
                pose=(3.5, 4.5, 0.0), need_place=False)
        self.spin(1.0)

    def group_fixed(self) -> None:
        self.publish_box = False
        self.set_param("walk_to_box", "approach", "+y")
        for name in ("right of the box, turned 60 deg",):
            if self.place(STARTS[name]):
                self.walk_and_score("fixed", f"fixed_box_pose, no detector; {name}")
            else:
                self.record("fixed", name, False, f"not ready: {self.state.get('not_ready')}")


    def group_watch(self) -> None:
        """Start a 1.2 m walk and log what happens for 12 s. Run it while a container is stopped or killed
        from outside (localizer, walk_to_box, loco_sender) to see that the simulated robot stops."""
        self.box = FAR_BOX
        self.set_param("walk_to_box", "approach", "+y")
        self.set_param("walk_to_box", "fixed_box_pose", (FAR_BOX[0], FAR_BOX[1], 0.0))
        if not self.place(STARTS["right of the box, turned 60 deg"]):
            self.record("watch", "walk", False, "robot not localized at the start pose")
            return
        ok, msg = self.start()
        print(f"WATCH started: {ok} {msg}", flush=True)
        t0 = time.monotonic()
        rows, moved_after_stop = [], 0.0
        for _ in range(24):
            t1 = time.monotonic()
            speed = self.robot_speed(0.5)
            age = time.monotonic() - self.t_state
            nz = self.moving_requests(t1)
            zeros = sum(1 for r in self.requests if r[0] >= t1) - nz
            row = (f"t {time.monotonic() - t0:4.1f} s  robot speed {speed:.3f}  requests non-zero {nz} zero {zeros}  "
                   f"controller {self.state.get('state')} {self.state.get('reason')!r} (state msg {age:.1f} s old)")
            rows.append(row)
            print("WATCH " + row, flush=True)
        self.record("watch", "walk interrupted from outside", self.robot_speed(0.5) < 0.005, " | ".join(rows[-2:]))
        self.set_param("walk_to_box", "fixed_box_pose", (BOX[0], BOX[1], 0.0))

def main() -> None:
    groups = [a for a in sys.argv[1:] if not a.startswith("-")] or ["converge", "stops"]
    rclpy.init()
    node = DeskTest()
    try:
        if not node.wait(lambda: node.truth is not None and node.state, 60.0):
            raise RuntimeError("sim_robot or walk_to_box is not running")
        for g in groups:
            getattr(node, f"group_{g}")()
        try:
            node.call("/walk_to_box/stop")
        except RuntimeError:
            pass
    finally:
        print("\n==== walk-to-box desk test ====")
        for g, name, ok, detail in node.results:
            print(f"{'PASS' if ok else 'FAIL'}  {g:9s} {name}\n      {detail}")
        n_fail = sum(1 for r in node.results if not r[2])
        print(f"==== {len(node.results) - n_fail} passed, {n_fail} failed ====", flush=True)
        node.destroy_node()
        rclpy.try_shutdown()
    sys.exit(1 if n_fail or not node.results else 0)


if __name__ == "__main__":
    main()
