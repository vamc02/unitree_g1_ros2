"""Walk to a stand-off pose in front of the box: localizer pose + box pose -> velocity command.

wbc_node walks the robot on whatever arrives on /cmd_vel, so this node has its own motion switch: with
enable_motion false (default) the command goes to ~/cmd_vel_dry_run instead of <cmd_vel_topic>, and nothing
moves. The command is zero until the operator calls ~/start, and zero again after any stop rule (controller.py).

Subscribes
    <robot_pose_topic>   geometry_msgs/PoseStamped   robot (torso_link) in the table frame, from the localizer
    /diagnostics         the localizer's `seconds_since_fix` (age of the last marker fix)
    <goal_topic>         geometry_msgs/PoseStamped   box pose: origin at the centre of the frame top, z up,
                         x / y along the box edges; any frame TF can bring into the table frame
                         (only with goal_source: detection)
    ~/stance_goal        geometry_msgs/PoseStamped   an explicit goal pose of the robot (torso_link) in the table
                         frame, for ~/start_stance (pick_place_batt publishes it while it wants to walk)
Publishes
    <cmd_vel_topic>      geometry_msgs/Twist   linear.x forward, linear.y to the robot's left [m/s],
                         angular.z counter-clockwise [rad/s], in the robot's own heading frame.
                         Zero unless the state is WALKING. Sent every tick, so a sender can watch for silence.
                         Only with enable_motion true; otherwise on ~/cmd_vel_dry_run.
    ~/cmd_vel_intended   geometry_msgs/Twist   what would be commanded right now (also while IDLE / STOPPED)
    ~/goal_pose          geometry_msgs/PoseStamped   the stand-off pose in the table frame
    ~/state              std_msgs/String (JSON)      state, stop reason, distance, fix age, ...
    /diagnostics
Services
    ~/start   std_srvs/Trigger   begin walking (refused with the reason if a check fails)
    ~/start_stance  std_srvs/Trigger   begin walking to the latest ~/stance_goal (same checks and stop rules;
                                       refused if that goal is stale or inside a keep-out zone)
    ~/stop    std_srvs/Trigger   zero command now; always accepted
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import fields

import yaml
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import PoseStamped, Twist
from rcl_interfaces.msg import SetParametersResult
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from .controller import ARRIVED, IDLE, SETTLING, STOPPED, WALKING, Output, Params, Rect, WalkToBox
from .runner import run


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def z_axis_z(q) -> float:
    """z component of the frame's z axis: 1 = upright."""
    return 1 - 2 * (q.x * q.x + q.y * q.y)


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def rotate(q, v):
    x, y, z, w = q
    vx, vy, vz = v
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return (vx + w * tx + y * tz - z * ty, vy + w * ty + z * tx - x * tz, vz + w * tz + x * ty - y * tx)


class WalkToBoxNode(Node):
    def __init__(self) -> None:
        super().__init__("walk_to_box")
        p = self.declare_parameter
        self.table_frame = p("table_frame", "table").value
        pose_topic = p("robot_pose_topic", "/localizer/robot_pose").value
        self.goal_source = p("goal_source", "detection").value
        goal_topic = p("goal_topic", "/object_detector/box_pose").value
        p("fixed_box_pose", [0.95, 1.55, 0.0])                    # x, y (m), yaw (deg) in the table frame
        self.enable = bool(p("enable_motion", False).value)
        cmd_topic = p("cmd_vel_topic", "/cmd_vel").value if self.enable else "~/cmd_vel_dry_run"
        rate = p("rate", 20.0).value
        self.diag_name = p("localizer_diagnostic_name", "localizer").value
        self.max_tilt = math.radians(p("max_box_tilt_deg", 25.0).value)
        layout_file = p("layout_file", "").value
        if self.goal_source not in ("detection", "fixed"):
            raise ValueError("parameter 'goal_source' must be 'detection' or 'fixed'")

        self.params = Params()
        for f in fields(Params):
            setattr(self.params, f.name, p(f.name, getattr(self.params, f.name)).value)
        table = None
        if layout_file:
            t = yaml.safe_load(open(layout_file))["table"]
            w, d = t["width_mm"] / 1000.0, t["depth_mm"] / 1000.0
            table = Rect(w / 2, d / 2, 0.0, w / 2, d / 2)
        self.ctrl = WalkToBox(self.params, table)
        self.add_on_set_parameters_callback(self.on_params)

        self.tf_buffer = Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(PoseStamped, pose_topic, self.on_pose, 10)
        self.create_subscription(DiagnosticArray, "/diagnostics", self.on_diag, 10)
        if self.goal_source == "detection":
            self.create_subscription(PoseStamped, goal_topic, self.on_box, 10)
        self.create_subscription(PoseStamped, "~/stance_goal", self.on_stance, 10)
        self.pub_cmd = self.create_publisher(Twist, cmd_topic, 10)
        self.pub_intended = self.create_publisher(Twist, "~/cmd_vel_intended", 10)
        self.pub_goal = self.create_publisher(PoseStamped, "~/goal_pose", 10)
        self.pub_state = self.create_publisher(String, "~/state", 10)
        self.pub_diag = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.create_service(Trigger, "~/start", self.on_start)
        self.create_service(Trigger, "~/start_stance", self.on_start_stance)
        self.create_service(Trigger, "~/stop", self.on_stop)
        self.create_timer(1.0 / rate, self.on_timer)
        self.create_timer(1.0, self.publish_diagnostics)
        self.out = Output()
        self.last_state = (IDLE, "")
        src = f"box pose from {goal_topic}" if self.goal_source == "detection" else "fixed_box_pose"
        self.get_logger().info(f"{src}; robot pose from {pose_topic}; commands on {cmd_topic}. "
                               f"Zero command until ~/start is called.")

    # ------------------------------------------------------------------ inputs

    def on_params(self, params) -> SetParametersResult:
        names = {f.name: f.type for f in fields(Params)}
        for prm in params:
            if prm.name in names:
                if prm.name == "approach" and prm.value not in ("auto", "+x", "-x", "+y", "-y"):
                    return SetParametersResult(successful=False, reason="approach: auto | +x | -x | +y | -y")
                if prm.name == "heading_mode" and prm.value not in ("face_box", "goal_yaw"):
                    return SetParametersResult(successful=False, reason="heading_mode: face_box | goal_yaw")
                setattr(self.params, prm.name, prm.value)
        return SetParametersResult(successful=True)

    def on_pose(self, msg: PoseStamped) -> None:
        if msg.header.frame_id != self.table_frame:
            self.get_logger().error(f"robot pose is in {msg.header.frame_id!r}, expected {self.table_frame!r}",
                                    throttle_duration_sec=5.0)
            return
        self.ctrl.set_pose(time.monotonic(), msg.pose.position.x, msg.pose.position.y, yaw_of(msg.pose.orientation))

    def on_stance(self, msg: PoseStamped) -> None:
        if msg.header.frame_id != self.table_frame:
            self.get_logger().error(f"stance goal is in {msg.header.frame_id!r}, expected {self.table_frame!r}",
                                    throttle_duration_sec=5.0)
            return
        self.ctrl.set_stance(time.monotonic(), msg.pose.position.x, msg.pose.position.y, yaw_of(msg.pose.orientation))

    def on_diag(self, msg: DiagnosticArray) -> None:
        for st in msg.status:
            if st.name != self.diag_name:
                continue
            for kv in st.values:
                if kv.key == "seconds_since_fix":
                    try:
                        age = float(kv.value)
                    except ValueError:
                        age = None                       # "never"
                    self.ctrl.set_fix_age(time.monotonic(), age)

    def on_box(self, msg: PoseStamped) -> None:
        pos = (msg.pose.position.x, msg.pose.position.y, msg.pose.position.z)
        o = msg.pose.orientation
        q = (o.x, o.y, o.z, o.w)
        frame = msg.header.frame_id
        if frame != self.table_frame:
            try:
                tf = self.tf_buffer.lookup_transform(self.table_frame, frame, Time()).transform
            except TransformException as e:
                self.get_logger().warn(f"box pose is in {frame!r} and TF to {self.table_frame!r} is missing: {e}",
                                       throttle_duration_sec=5.0)
                return
            r = tf.rotation
            tq = (r.x, r.y, r.z, r.w)
            pos = tuple(a + b for a, b in zip(rotate(tq, pos), (tf.translation.x, tf.translation.y, tf.translation.z)))
            q = quat_mul(tq, q)

        class Q:
            x, y, z, w = q
        if z_axis_z(Q) < math.cos(self.max_tilt):
            self.get_logger().warn("ignored a box pose whose z axis is not up in the table frame",
                                   throttle_duration_sec=5.0)
            return
        self.ctrl.set_box(time.monotonic(), pos[0], pos[1], yaw_of(Q))

    # ------------------------------------------------------------------ services

    def on_start(self, _req, res):
        self._fixed_box()
        res.success, res.message = self.ctrl.start(time.monotonic())
        if res.success:
            self.get_logger().info(res.message)
        else:
            self.get_logger().warn(res.message)
        return res

    def on_start_stance(self, _req, res):
        self._fixed_box()
        res.success, res.message = self.ctrl.start(time.monotonic(), stance=True)
        if res.success:
            self.get_logger().info("stance goal: " + res.message)
        else:
            self.get_logger().warn(res.message)
        return res

    def on_stop(self, _req, res):
        self.ctrl.stop("operator")
        self.pub_cmd.publish(Twist())
        res.success, res.message = True, "stopped; call ~/start to walk again"
        self.get_logger().warn("stop requested")
        return res

    # ------------------------------------------------------------------ control tick

    def _fixed_box(self) -> None:
        if self.goal_source == "fixed":
            x, y, yaw = self.get_parameter("fixed_box_pose").value
            self.ctrl.set_box(time.monotonic(), x, y, math.radians(yaw), fixed=True)

    def on_timer(self) -> None:
        try:
            self._tick()
        except Exception as e:          # a bug here must end in a zero command, not in a silent node
            self.ctrl.stop(f"internal_error: {e!r}")
            self.pub_cmd.publish(Twist())
            self.get_logger().error(f"control tick failed, stopped: {e!r}", throttle_duration_sec=2.0)

    def _tick(self) -> None:
        self._fixed_box()
        out = self.out = self.ctrl.step(time.monotonic())
        self.pub_cmd.publish(self._twist(out.cmd))
        self.pub_intended.publish(self._twist(out.intended))
        if out.goal is not None:
            g = PoseStamped()
            g.header.stamp, g.header.frame_id = self.get_clock().now().to_msg(), self.table_frame
            g.pose.position.x, g.pose.position.y = out.goal[0], out.goal[1]
            g.pose.orientation.z, g.pose.orientation.w = math.sin(out.goal[2] / 2), math.cos(out.goal[2] / 2)
            self.pub_goal.publish(g)
        self.pub_state.publish(String(data=json.dumps(self._summary(out))))
        if (out.state, out.reason) != self.last_state:
            self.last_state = (out.state, out.reason)
            text = f"state {out.state}" + (f": {out.reason}" if out.reason else "")
            if out.dist is not None:
                text += f" ({out.dist * 1000:.0f} mm, {math.degrees(out.yaw_err):.1f} deg from the goal)"
            if out.state == STOPPED:
                self.get_logger().warn(text)
            else:
                self.get_logger().info(text)

    @staticmethod
    def _twist(v) -> Twist:
        m = Twist()
        m.linear.x, m.linear.y, m.angular.z = float(v[0]), float(v[1]), float(v[2])
        return m

    def _summary(self, out: Output) -> dict:
        r3 = lambda v: None if v is None else round(v, 3)      # noqa: E731
        pose = self.ctrl.pose
        return {"state": out.state, "mode": out.mode, "reason": out.reason, "not_ready": out.not_ready,
                "cmd": [round(v, 3) for v in out.cmd], "intended": [round(v, 3) for v in out.intended],
                "pose": None if pose is None else [round(pose[0], 3), round(pose[1], 3), round(math.degrees(pose[2]), 1)],
                "goal": None if out.goal is None else [round(out.goal[0], 3), round(out.goal[1], 3),
                                                       round(math.degrees(out.goal[2]), 1)],
                "dist_m": r3(out.dist), "yaw_err_deg": None if out.yaw_err is None else round(math.degrees(out.yaw_err), 1),
                "fix_age_s": None if out.fix_age is None else round(out.fix_age, 1),
                "box_clearance_m": r3(out.clearance), "retries": out.retries}

    def publish_diagnostics(self) -> None:
        out = self.out
        st = DiagnosticStatus(name="walk_to_box", hardware_id="walk_to_box")
        if out.state == STOPPED:
            st.level, st.message = DiagnosticStatus.ERROR, f"stopped: {out.reason}"
        elif out.state in (WALKING, SETTLING):
            st.level, st.message = DiagnosticStatus.OK, out.state.lower()
        elif out.state == ARRIVED:
            st.level, st.message = DiagnosticStatus.OK, "arrived"
        elif out.not_ready:
            st.level, st.message = DiagnosticStatus.WARN, f"idle, not ready: {out.not_ready}"
        else:
            st.level, st.message = DiagnosticStatus.OK, "idle, ready: call ~/start"
        st.values = [KeyValue(key=k, value=json.dumps(v)) for k, v in self._summary(out).items()]
        arr = DiagnosticArray()
        arr.header.stamp = self.get_clock().now().to_msg()
        arr.status = [st]
        self.pub_diag.publish(arr)

    def on_shutdown(self) -> None:
        self.ctrl.stop("shutdown")
        for _ in range(3):
            self.pub_cmd.publish(Twist())
            time.sleep(0.02)


def main() -> None:
    run(WalkToBoxNode)


if __name__ == "__main__":
    main()
