"""Operator node: once the robot stands at the box, Enter moves both hands to an approach pose above the
batt (palms down, a set height over the batt top). Nothing more: no descent, no grasp, no press.
A second Enter brings the arms back to where they were and hands them back to Unitree's controller.

Run it in an interactive terminal (docker compose run, see the README). Without a terminal the same
triggers are the services ~/move and ~/return.

enable_motion is read once at start-up and is false by default. While it is false this node has no
publisher on the robot's /arm_sdk topic at all: it prints the plan and plays the command on
~/arm_sdk_intended instead.

With enable_motion true the arms are commanded through Unitree's arm_sdk (see arm_sdk.py): a joint
position command at `rate` Hz with a blend weight. The weight is ramped up while the measured joint angles
are commanded, the trajectory starts from those measured angles, and the weight is only ever ramped down
(after the return, on Ctrl-C and on SIGTERM), never dropped in one step.

The move is refused, with the reason, if: the robot has not arrived / is still walking, /lowstate, the
robot pose or the batt (box) pose is missing or stale, the target is out of reach, the IK does not converge
inside the joint limits, or no path clears the box edge (plan.py). During the move a tracking error
above max_tracking_error_rad stops it: the arms then hold the measured angles until Enter (return).

Subscribes
    <walk_state_topic>   std_msgs/String (JSON)        /walk_to_box/state: state, cmd, box_clearance_m
    <robot_pose_topic>   geometry_msgs/PoseStamped     torso_link in the table frame (localizer)
    <batt_pose_topic>    geometry_msgs/PoseStamped     batt centre, z up (any frame TF brings into the table frame)
    <box_pose_topic>     geometry_msgs/PoseStamped     centre of the box's frame top (fallback target)
    <lowstate_topic>     unitree_hg/LowState           measured joint angles
Publishes
    <arm_sdk_topic>      unitree_hg/LowCmd             only with enable_motion
    ~/arm_sdk_intended   unitree_hg/LowCmd             only without enable_motion
    ~/state              std_msgs/String (JSON)        state, weight, target, errors, last refusal
    ~/targets            geometry_msgs/PoseArray       the two palm targets in the table frame (left, right)
Services
    ~/move     std_srvs/Trigger   plan and move the hands above the batt (the first Enter)
    ~/return   std_srvs/Trigger   arms back to where they were, then weight to 0 (the second Enter)
"""

from __future__ import annotations

import json
import math
import sys
import threading
import time
from dataclasses import fields

import numpy as np
from geometry_msgs.msg import Pose, PoseArray, PoseStamped
from rcl_interfaces.msg import SetParametersResult
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from unitree_hg.msg import LowCmd, LowState

from . import arm_sdk
from .kin import SIDES, G1Kin
from .plan import (CMD_JOINTS, UP, PlanParams, Refused, Scene, T_from_pose, Trajectory, feed_forward, make_plan,
                   passed_waypoints, step_weight, yaw_of)
from .runner import run

IDLE, ENGAGE, MOVE, HOLD, RETURN, RELEASE, FAULT = "IDLE", "ENGAGE", "MOVING", "HOLDING", "RETURNING", "RELEASING", "FAULT"


def default_urdf() -> str:
    from ament_index_python.packages import get_package_share_directory
    return get_package_share_directory("g1_robot") + "/urdf/g1_29dof.urdf"


class HandsAboveBattNode(Node):
    def __init__(self) -> None:
        super().__init__("hands_above_batt")
        p = self.declare_parameter
        self.enabled = bool(p("enable_motion", False).value)
        self.require_arrived = bool(p("require_arrived", True).value)
        self.table_frame = p("table_frame", "table").value
        walk_topic = p("walk_state_topic", "/walk_to_box/state").value
        pose_topic = p("robot_pose_topic", "/localizer/robot_pose").value
        batt_topic = p("batt_pose_topic", "/object_detector/batt_pose").value
        box_topic = p("box_pose_topic", "/object_detector/box_pose").value
        lowstate_topic = p("lowstate_topic", arm_sdk.LOWSTATE_TOPIC).value
        self.cmd_topic = p("arm_sdk_topic", arm_sdk.ARM_SDK_TOPIC).value
        self.dt = 1.0 / p("rate", 50.0).value
        self.kp = p("kp", 60.0).value
        self.kd = p("kd", 1.5).value
        self.waist_gain_scale = p("waist_gain_scale", 4.0).value
        p("gravity_ff_scale", 1.0)                 # 0 = tau 0 as in Unitree's basic example
        p("max_tau_ff", 12.0)                      # N m clamp on the feed-forward torque of an arm joint
        p("max_tau_ff_waist", 25.0)                # ... and of a waist joint; 0 = no feed-forward on the waist
        p("use_box_fallback", True)
        p("box_top_offset_m", 0.1325)              # batt top above the box's frame top when only the box is known
        p("walk_state_max_age_s", 1.5)
        p("pose_max_age_s", 1.0)
        p("target_max_age_s", 10.0)
        p("lowstate_max_age_s", 0.5)
        p("max_box_tilt_deg", 25.0)
        p("engage_s", 1.0)                         # weight 0 -> 1 while the measured angles are commanded
        p("release_s", 2.0)                        # weight 1 -> 0 after the return
        p("shutdown_release_s", 5.0)               # weight -> 0 on Ctrl-C / SIGTERM, wherever the arms are
        p("max_tracking_error_rad", 0.30)
        p("tracking_error_hold_s", 0.3)
        p("settle_s", 1.5)
        self.params = PlanParams()
        for f in fields(PlanParams):
            setattr(self.params, f.name, p(f.name, getattr(self.params, f.name)).value)
        self.kin = G1Kin(p("urdf_file", "").value or default_urdf(), hand_mass_kg=p("hand_mass_kg", 0.54).value)
        self.add_on_set_parameters_callback(self.on_params)

        self.walk, self.t_walk = None, -1e9
        self.T_torso, self.t_pose = None, -1e9
        self.objects = {}                           # "batt" / "box" -> (xyz, yaw, t)
        self.q_meas, self.t_low = None, -1e9
        self.state, self.reason = IDLE, ""
        self.weight = 0.0
        self.plan = None
        self.target_name = "batt"
        self.back = []
        self.traj: Trajectory | None = None
        self.t_traj = 0.0
        self.q_cmd = None
        self.t_tick = self.t_planned = time.monotonic()
        self.t_bad = None
        self.t_hold = None
        self.palm_err = None
        self.prompted = False
        self.last_wait = ""
        self.t_wait = -1e9
        self.n_sent = 0
        self.enter = threading.Event()

        self.tf_buffer = Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(String, walk_topic, self.on_walk, 10)
        self.create_subscription(PoseStamped, pose_topic, self.on_pose, 10)
        self.create_subscription(PoseStamped, batt_topic, lambda m: self.on_object("batt", m), 10)
        self.create_subscription(PoseStamped, box_topic, lambda m: self.on_object("box", m), 10)
        self.create_subscription(LowState, lowstate_topic, self.on_lowstate, qos_profile_sensor_data)
        if self.enabled:
            self.pub = self.create_publisher(LowCmd, self.cmd_topic, 10)
        else:
            self.pub = self.create_publisher(LowCmd, "~/arm_sdk_intended", 10)
        self.pub_state = self.create_publisher(String, "~/state", 10)
        self.pub_targets = self.create_publisher(PoseArray, "~/targets", 10)
        self.create_service(Trigger, "~/move", self.on_move)
        self.create_service(Trigger, "~/return", self.on_return)
        self.create_timer(self.dt, self.on_timer)
        self.create_timer(0.1, self.publish_state)
        threading.Thread(target=self.read_keys, daemon=True).start()
        if self.enabled:
            self.say(f"MOTION ENABLED: the arms will be commanded on {self.cmd_topic} "
                     f"(at most {self.params.max_joint_speed} rad/s per joint).")
        else:
            self.say(f"DRY RUN: nothing is sent to the robot. The plan is printed and the command is played on "
                     f"{self.get_name()}/arm_sdk_intended. Start with enable_motion:=true to move the arms.")

    # ------------------------------------------------------------------ operator I/O

    def say(self, text: str) -> None:
        print(text, flush=True)

    def read_keys(self) -> None:
        while True:
            try:
                line = sys.stdin.readline()
            except (OSError, ValueError):
                line = ""
            if line == "":                 # no terminal attached (docker compose up -d without a tty)
                self.say("No terminal attached: use the services ~/move and ~/return.")
                return
            self.enter.set()

    def on_params(self, params) -> SetParametersResult:
        names = {f.name for f in fields(PlanParams)}
        for prm in params:
            if prm.name == "out_of_reach" and prm.value not in ("refuse", "shorten"):
                return SetParametersResult(successful=False, reason="out_of_reach: refuse | shorten")
            if prm.name == "max_joint_speed" and not 0.02 <= prm.value <= 1.0:
                return SetParametersResult(successful=False, reason="max_joint_speed: 0.02 ... 1.0 rad/s")
            if prm.name == "max_waist_pitch_rad" and not 0.0 <= prm.value <= 0.45:
                return SetParametersResult(successful=False, reason="max_waist_pitch_rad: 0 ... 0.45")
            if prm.name in names:
                setattr(self.params, prm.name, prm.value)
        return SetParametersResult(successful=True)

    def val(self, name: str):
        return self.get_parameter(name).value

    # ------------------------------------------------------------------ inputs

    def on_walk(self, msg: String) -> None:
        try:
            self.walk, self.t_walk = json.loads(msg.data), time.monotonic()
        except ValueError:
            pass

    def on_pose(self, msg: PoseStamped) -> None:
        if msg.header.frame_id != self.table_frame:
            self.get_logger().error(f"robot pose is in {msg.header.frame_id!r}, expected {self.table_frame!r}",
                                    throttle_duration_sec=5.0)
            return
        o, q = msg.pose.position, msg.pose.orientation
        self.T_torso, self.t_pose = T_from_pose((o.x, o.y, o.z), (q.x, q.y, q.z, q.w)), time.monotonic()

    def on_object(self, name: str, msg: PoseStamped) -> None:
        o, q = msg.pose.position, msg.pose.orientation
        T = T_from_pose((o.x, o.y, o.z), (q.x, q.y, q.z, q.w))
        frame = msg.header.frame_id
        if frame != self.table_frame:
            try:
                tf = self.tf_buffer.lookup_transform(self.table_frame, frame, Time()).transform
            except TransformException as e:
                self.get_logger().warn(f"{name} pose is in {frame!r} and TF to {self.table_frame!r} is missing: {e}",
                                       throttle_duration_sec=5.0)
                return
            t, r = tf.translation, tf.rotation
            T = T_from_pose((t.x, t.y, t.z), (r.x, r.y, r.z, r.w)) @ T
        if T[2, 2] < math.cos(math.radians(self.val("max_box_tilt_deg"))):
            self.get_logger().warn(f"ignored a {name} pose whose z axis is not up in the table frame",
                                   throttle_duration_sec=5.0)
            return
        self.objects[name] = (T[:3, 3].copy(), yaw_of(T), time.monotonic())

    def on_lowstate(self, msg: LowState) -> None:
        self.q_meas = np.array([msg.motor_state[arm_sdk.JOINT_INDEX[j]].q for j in CMD_JOINTS], float)
        self.t_low = time.monotonic()

    # ------------------------------------------------------------------ checks

    def walk_check(self, now: float) -> tuple[str, str]:
        """(reason the walk state forbids arm motion or "", text about where the robot stands)."""
        fresh = self.walk is not None and now - self.t_walk <= self.val("walk_state_max_age_s")
        if not fresh:
            return ("no walking state on the walk_to_box state topic (is walk_to_box running?)"
                    if self.require_arrived else ""), ""
        st, cmd = self.walk.get("state"), self.walk.get("cmd") or [0.0, 0.0, 0.0]
        clear = self.walk.get("box_clearance_m")
        where = f"{clear:.2f} m from the face" if isinstance(clear, (int, float)) else "distance to the box unknown"
        if st in ("WALKING", "SETTLING") or any(abs(float(c)) > 1e-4 for c in cmd):
            d = self.walk.get("dist_m")
            return f"the robot is still walking (state {st}" + (f", {d:.2f} m from its goal)" if d is not None else ")"), where
        if self.require_arrived and st != "ARRIVED":
            why = self.walk.get("reason") or self.walk.get("not_ready") or ""
            return f"the robot has not arrived at the box (walking state {st}" + (f": {why})" if why else ")"), where
        return "", where

    def target(self, now: float):
        """(name, xyz, yaw, top z, note) of the object the hands go to, or raise Refused."""
        max_age = self.val("target_max_age_s")
        ages = {n: now - o[2] for n, o in self.objects.items()}
        if "batt" in ages and ages["batt"] <= max_age:
            xyz, yaw, _ = self.objects["batt"]
            return "batt", xyz, yaw, float(xyz[2] + 0.5 * self.params.batt_thickness_m), "batt pose from the detector"
        why = f"last batt pose is {ages['batt']:.0f} s old" if "batt" in ages else "no batt pose received"
        if self.val("use_box_fallback") and "box" in ages and ages["box"] <= max_age:
            xyz, yaw, _ = self.objects["box"]
            off = self.val("box_top_offset_m")
            return "box", xyz, yaw, float(xyz[2] + off), (f"{why}: using the BOX centre instead, batt top assumed "
                                                           f"{off * 1000:.0f} mm above the frame top")
        box = (f"last box pose is {ages['box']:.0f} s old" if "box" in ages else "no box pose received")
        raise Refused(f"no fresh target pose ({why}; {box}; limit {max_age:.0f} s)")

    def not_ready(self, now: float) -> str:
        if self.q_meas is None:
            return "no /lowstate received (is the robot on, is DDS configured?)"
        if now - self.t_low > self.val("lowstate_max_age_s"):
            return f"/lowstate is stale ({now - self.t_low:.1f} s old)"
        reason, _ = self.walk_check(now)
        if reason:
            return reason
        if self.T_torso is None:
            return "no robot pose from the localizer"
        if now - self.t_pose > self.val("pose_max_age_s"):
            return f"the robot pose is stale ({now - self.t_pose:.1f} s old; limit {self.val('pose_max_age_s')} s)"
        return ""

    # ------------------------------------------------------------------ triggers

    def on_move(self, _req, res):
        res.success, res.message = self.start_move()
        return res

    def on_return(self, _req, res):
        res.success, res.message = self.start_return()
        return res

    def on_enter(self) -> None:
        if self.state == IDLE:
            ok, text = self.start_move()
        elif self.state in (RETURN, RELEASE):
            ok, text = False, f"the arms are {self.state.lower()}; wait"
        else:
            ok, text = self.start_return()
        if not ok:
            self.say(text)

    def start_move(self) -> tuple[bool, str]:
        now = time.monotonic()
        if self.state != IDLE:
            return False, f"busy: state {self.state}"
        try:
            reason = self.not_ready(now)
            if reason:
                raise Refused(reason)
            name, xyz, yaw, top_z, note = self.target(now)
            scene = Scene(self.T_torso.copy(), np.asarray(xyz, float), top_z, yaw, name)
            q = dict(zip(CMD_JOINTS, self.q_meas))
            plan = make_plan(self.kin, q, scene, self.params, self.kp, self.waist_gain_scale,
                             self.val("gravity_ff_scale"), self.val("max_tau_ff"), self.val("max_tau_ff_waist"))
        except Refused as e:
            self.reason = str(e)
            self.say(f"NOT MOVING: {e}")
            return False, str(e)
        self.plan, self.traj, self.t_traj, self.target_name = plan, plan.traj, 0.0, name
        self.q_cmd = plan.q_start.copy()
        self.reason, self.palm_err, self.t_bad, self.t_hold = "", None, None, None
        self.publish_targets()
        self.say(f"Target: {note}.")
        for s in SIDES:
            t = plan.targets[s]
            self.say(f"  {s} palm -> x {t[0]:.3f} y {t[1]:.3f} z {t[2]:.3f} m in the {self.table_frame} frame "
                     f"({self.params.height_above_batt_m * 1000:.0f} mm above the {name} top), IK error {plan.ik_err_mm[s]:.1f} mm")
        self.say(f"  {name} centre {plan.ahead_m:.2f} m ahead of torso_link, reach "
                 + (f"{plan.reach_m:.2f} m" if plan.reach_m else "unknown")
                 + (f", waist leans to {plan.waist_pitch:+.2f} rad" if plan.waist_pitch is not None else "")
                 + f"; {plan.traj.duration:.1f} s, peak joint speed {plan.traj.peak_speed():.2f} rad/s"
                 + (f"; lowest hand point over the box {plan.clearance_m * 1000:.0f} mm above the {name} top"
                    if plan.clearance_m is not None else ""))
        for n in plan.notes:
            self.say(f"  {n}")
        self.say("  joint targets [rad]: " + " ".join(f"{v:+.2f}" for v in plan.q_goal))
        self.state = ENGAGE
        # planning took a moment, in which no message was handled: the first tick must not count it as a
        # late tick, and /lowstate gets lowstate_max_age_s from now to show up again
        self.t_tick = self.t_planned = time.monotonic()
        text = (f"moving the hands above the {name}" + ("" if self.enabled else " (DRY RUN, the robot does not move)")
                + (f"; they stop {plan.short_m:.2f} m short of its centre" if plan.short_m > 0 else ""))
        self.say(text[0].upper() + text[1:] + ". Press Enter to stop and return the arms.")
        return True, text

    def start_return(self) -> tuple[bool, str]:
        if self.state in (IDLE, RETURN, RELEASE):
            return False, f"nothing to return: state {self.state}"
        back = [self.q_cmd.copy()] + self.way_back()
        self.traj, self.t_traj = Trajectory(back, self.params.max_joint_speed, self.params.min_move_s), 0.0
        self.state, self.t_bad = RETURN, None
        text = f"returning the arms to where they were ({self.traj.duration:.1f} s), then releasing them"
        self.say(text[0].upper() + text[1:] + ".")
        return True, text

    def way_back(self) -> list:
        """Waypoints from where the command is now back to the start pose, along the path it came."""
        if self.state == FAULT:
            return self.back
        if self.state == RETURN:           # what is left of the return path
            return self.traj.wp[len(passed_waypoints(self.traj, self.t_traj)):]
        t = {ENGAGE: 0.0, MOVE: self.t_traj}.get(self.state, self.plan.traj.duration)
        return passed_waypoints(self.plan.traj, t)

    # ------------------------------------------------------------------ control tick

    def on_timer(self) -> None:
        now = time.monotonic()
        dt = min(max(now - self.t_tick, 0.0), 2.0 * self.dt)       # a late tick must not make the command jump
        self.t_tick = now
        if self.enter.is_set():
            self.enter.clear()
            self.on_enter()
        if self.state == IDLE:
            self.idle_prompt(now)
            return
        q_new = self.q_cmd
        if self.state == ENGAGE:
            self.weight = step_weight(self.weight, 1.0, dt, self.val("engage_s"))
            if self.weight >= 1.0:
                self.state, self.t_traj = MOVE, 0.0
        elif self.state == MOVE:
            self.t_traj += dt
            q_new = self.traj.sample(self.t_traj)
            if self.t_traj >= self.traj.duration:
                self.state, self.t_hold = HOLD, now
        elif self.state == HOLD:
            if self.t_hold is not None and now - self.t_hold >= self.val("settle_s"):
                self.t_hold = None
                self.report_hold()
        elif self.state == RETURN:
            self.t_traj += dt
            q_new = self.traj.sample(self.t_traj)
            if self.t_traj >= self.traj.duration:
                self.state = RELEASE
        elif self.state == RELEASE:
            self.weight = step_weight(self.weight, 0.0, dt, self.val("release_s"))
        # hard cap on the command's step, whatever the trajectory asked for
        step = 1.25 * self.params.max_joint_speed * max(dt, 1e-3)
        self.q_cmd = self.q_cmd + np.clip(q_new - self.q_cmd, -step, step)
        if self.state in (ENGAGE, MOVE, HOLD, RETURN):
            self.watch_tracking(now)
        self.send(self.q_cmd, self.weight)
        if self.state == RELEASE and self.weight <= 0.0:
            for _ in range(2):
                self.send(self.q_cmd, 0.0)
            self.state, self.prompted = IDLE, False
            self.say("Arms released: weight 0, Unitree's controller has them again."
                     + ("" if self.enabled else " (dry run)"))

    def watch_tracking(self, now: float) -> None:
        if not self.enabled or self.q_meas is None:
            return
        age = now - max(self.t_low, self.t_planned)
        if age > self.val("lowstate_max_age_s"):
            self.fault(f"/lowstate stopped ({age:.1f} s): holding the last command", hold_measured=False)
            return
        if self.t_low < self.t_planned:    # nothing measured since the plan yet
            return
        err = np.abs(self.q_cmd - self.q_meas)
        i = int(np.argmax(err))
        if err[i] <= self.val("max_tracking_error_rad"):
            self.t_bad = None
        elif self.t_bad is None:
            self.t_bad = now
        elif now - self.t_bad >= self.val("tracking_error_hold_s"):
            self.fault(f"tracking error: {CMD_JOINTS[i]} is {err[i]:.2f} rad from its command "
                       f"(limit {self.val('max_tracking_error_rad'):.2f}): holding the measured angles")

    def fault(self, reason: str, hold_measured: bool = True) -> None:
        self.back = self.way_back()
        if hold_measured:
            self.q_cmd = self.q_meas.copy()
        self.state, self.reason, self.t_bad = FAULT, reason, None
        self.say(f"STOPPED: {reason}. Press Enter to return the arms and release them, or Ctrl-C to release them here.")

    def report_hold(self) -> None:
        text = f"Hands are above the {self.target_name}"
        if self.enabled and self.q_meas is not None:
            k = self.kin.fk(dict(zip(CMD_JOINTS, self.q_meas)), self.plan.T_root)
            errs = self.kin.palm_errors(k, self.plan.targets, UP, self.plan.heading)
            self.palm_err = {s: [round(e[0] * 1000, 1), round(math.degrees(e[1]), 1),
                                 round(float(self.kin.hand_point(k, s)[2] - self.plan.targets[s][2]) * 1000, 1)]
                             for s, e in errs.items()}
            text += " (measured joints: " + ", ".join(
                f"{s} palm {v[0]:.0f} mm from its target, {v[2]:+.0f} mm in height, {v[1]:.1f} deg off level"
                for s, v in self.palm_err.items()) + ")"
        else:
            text += " in the plan (DRY RUN: the robot did not move)"
        if self.plan.short_m > 0:
            text += f"; they are {self.plan.short_m:.2f} m short of its centre"
        self.say(text + ". Press Enter to return the arms.")

    def idle_prompt(self, now: float) -> None:
        reason = self.not_ready(now)
        if not reason:
            if not self.prompted:
                self.prompted = True
                _, where = self.walk_check(now)
                head = f"Robot is near the box ({where})." if where else "Bench mode: not waiting for the walk."
                self.say(f"{head} Press Enter to move the hands above the batt."
                         + ("" if self.enabled else " (DRY RUN)"))
            return
        self.prompted = False
        if reason != self.last_wait or now - self.t_wait > 10.0:
            self.last_wait, self.t_wait = reason, now
            self.say(f"Waiting: {reason}.")

    # ------------------------------------------------------------------ outputs

    def send(self, q, weight: float) -> None:
        tau = np.zeros(len(CMD_JOINTS))
        scale = self.val("gravity_ff_scale")
        if scale > 0.0 and self.plan is not None:
            k = self.kin.fk(dict(zip(CMD_JOINTS, q)), self.plan.T_root)
            tau = feed_forward(self.kin.gravity_torques(k, CMD_JOINTS), scale, self.val("max_tau_ff"),
                               self.val("max_tau_ff_waist"))
        self.pub.publish(arm_sdk.fill_cmd(LowCmd(), CMD_JOINTS, q, tau, weight, self.kp, self.kd, self.waist_gain_scale))
        self.n_sent += 1

    def publish_targets(self) -> None:
        arr = PoseArray()
        arr.header.stamp, arr.header.frame_id = self.get_clock().now().to_msg(), self.table_frame
        yaw = math.atan2(self.plan.heading[1], self.plan.heading[0])
        for s in SIDES:
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = (float(v) for v in self.plan.targets[s])
            pose.orientation.z, pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            arr.poses.append(pose)
        self.pub_targets.publish(arr)

    def publish_state(self) -> None:
        now = time.monotonic()
        pl = self.plan
        d = {"state": self.state, "enable_motion": self.enabled, "weight": round(self.weight, 3),
             "reason": self.reason, "not_ready": self.not_ready(now) if self.state == IDLE else "",
             "commands_sent": self.n_sent}
        if pl is not None:
            d.update(target_source=self.target_name, ahead_m=round(pl.ahead_m, 3),
                     reach_m=None if pl.reach_m is None else round(pl.reach_m, 3), short_m=round(pl.short_m, 3),
                     targets={s: [round(float(v), 4) for v in pl.targets[s]] for s in SIDES},
                     duration_s=round(pl.traj.duration, 2), waypoints=len(pl.waypoints) - 2,
                     clearance_m=None if pl.clearance_m is None else round(pl.clearance_m, 3),
                     waist_pitch=pl.waist_pitch, palm_err=self.palm_err, notes=pl.notes)
        self.pub_state.publish(String(data=json.dumps(d)))

    def on_shutdown(self) -> None:
        """Ctrl-C / SIGTERM: ramp the weight to 0 where the arms are. Never one step."""
        if self.weight <= 0.0 or self.q_cmd is None:
            return
        ramp = self.val("shutdown_release_s")
        self.say(f"Shutting down: releasing the arms over {ramp:.1f} s ...")
        while self.weight > 0.0:
            self.weight = step_weight(self.weight, 0.0, self.dt, ramp)
            self.send(self.q_cmd, self.weight)
            time.sleep(self.dt)
        for _ in range(2):
            self.send(self.q_cmd, 0.0)
            time.sleep(self.dt)
        self.say("Arms released: weight 0.")


def main() -> None:
    run(HandsAboveBattNode)


if __name__ == "__main__":
    main()
