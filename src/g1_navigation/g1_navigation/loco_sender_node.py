"""geometry_msgs/Twist -> Unitree G1 built-in walking (loco client SetVelocity). The only node that can move
the robot. See unitree_loco.py for the request format and where it was taken from.

enable_motion is read once at start-up and is false by default. While it is false this node has no
publisher on the robot's request topic at all: it only shows what it would send on ~/dry_run_request.

With enable_motion true:
    - a fresh, non-zero Twist is sent as SetVelocity(vx, vy, wz, duration_s) at `rate` Hz, after the hard
      clamps max_vx / max_vy / max_wz;
    - a zero Twist, no Twist for cmd_timeout_s, or ~/stop: SetVelocity(0, 0, 0) is sent `stop_repeats` times,
      then nothing more (so the operator's remote is not fought while the robot stands);
    - shutdown (SIGINT / SIGTERM): the same zero command before the node exits;
    - if this node dies without that, the robot is expected to stop by itself after duration_s (default
      1.0 s, the SDK's default; never the SDK's "continuous" 864000 s).

Subscribes   <cmd_vel_topic>  geometry_msgs/Twist   x forward, y left [m/s], angular.z ccw [rad/s]
             <response_topic> unitree_api/Response  (only with enable_motion; error codes are logged)
Publishes    <request_topic>  unitree_api/Request   (only with enable_motion)
             ~/dry_run_request unitree_api/Request  (only without enable_motion)
             /diagnostics
Services     ~/stop    std_srvs/Trigger   zero now and ignore the Twist topic until ~/resume
             ~/resume  std_srvs/Trigger
"""

from __future__ import annotations

import json
import time

from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_srvs.srv import Trigger
from unitree_api.msg import Request, Response

from . import unitree_loco as loco
from .runner import run


class LocoSenderNode(Node):
    def __init__(self) -> None:
        super().__init__("loco_sender")
        p = self.declare_parameter
        self.enabled = bool(p("enable_motion", False).value)
        cmd_topic = p("cmd_vel_topic", "/cmd_vel").value
        req_topic = p("request_topic", loco.REQUEST_TOPIC).value
        res_topic = p("response_topic", loco.RESPONSE_TOPIC).value
        self.rate = p("rate", 10.0).value
        self.duration = min(float(p("duration_s", 1.0).value), 2.0)       # never the "continuous" mode
        self.cmd_timeout = p("cmd_timeout_s", 0.5).value
        self.limits = (p("max_vx", 0.30).value, p("max_vy", 0.20).value, p("max_wz", 0.50).value)
        self.stop_repeats = p("stop_repeats", 3).value
        self.query_fsm = p("query_fsm", True).value

        self.cmd = (0.0, 0.0, 0.0)
        self.t_cmd = -1e9
        self.blocked = False
        self.zeros_left = 0
        self.last_sent = (0.0, 0.0, 0.0)
        self.n_sent = 0
        self.fsm_id = None
        self.fsm_req_id = None
        self.last_error = None

        self.create_subscription(Twist, cmd_topic, self.on_cmd, 10)
        if self.enabled:
            self.pub = self.create_publisher(Request, req_topic, 1)
            self.create_subscription(Response, res_topic, self.on_response, 10)
            if self.query_fsm:
                self.create_timer(2.0, self.ask_fsm)
            self.get_logger().warn(f"MOTION ENABLED: {cmd_topic} goes to the robot on {req_topic} "
                                   f"(limits {self.limits[0]} / {self.limits[1]} m/s, {self.limits[2]} rad/s)")
        else:
            self.pub = None
            self.pub_dry = self.create_publisher(Request, "~/dry_run_request", 10)
            self.get_logger().info(f"dry run: nothing is sent to the robot. What would go to {req_topic} is on "
                                   f"~/dry_run_request. Start with enable_motion:=true to move the robot.")
        self.pub_diag = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.create_service(Trigger, "~/stop", self.on_stop)
        self.create_service(Trigger, "~/resume", self.on_resume)
        self.create_timer(1.0 / self.rate, self.on_timer)
        self.create_timer(1.0, self.publish_diagnostics)

    # ------------------------------------------------------------------ inputs

    def on_cmd(self, msg: Twist) -> None:
        self.cmd = loco.clamp_velocity(msg.linear.x, msg.linear.y, msg.angular.z, *self.limits)
        self.t_cmd = time.monotonic()

    def on_stop(self, _req, res):
        self.blocked = True
        self.send_zero_now()
        res.success, res.message = True, "zero velocity sent; Twist commands are ignored until ~/resume"
        self.get_logger().warn("stop requested: " + res.message)
        return res

    def on_resume(self, _req, res):
        self.blocked = False
        res.success, res.message = True, "Twist commands are followed again" + ("" if self.enabled else " (dry run)")
        return res

    def on_response(self, msg: Response) -> None:
        if msg.header.identity.id == self.fsm_req_id:
            try:
                self.fsm_id = json.loads(msg.data).get("data")
            except (ValueError, AttributeError):
                pass
            return
        code = msg.header.status.code
        if code != 0 and msg.header.identity.api_id == loco.API_SET_VELOCITY:
            self.last_error = code
            self.get_logger().error(f"the robot answered SetVelocity with error code {code} "
                                    f"(is it in its walking mode?)", throttle_duration_sec=2.0)

    # ------------------------------------------------------------------ outputs

    def request(self, api_id: int, parameter: str = "") -> Request:
        req = Request()
        req.header.identity.id = time.monotonic_ns()
        req.header.identity.api_id = api_id
        req.parameter = parameter
        return req

    def send_velocity(self, v) -> None:
        req = self.request(loco.API_SET_VELOCITY, loco.velocity_parameter(*v, self.duration))
        if self.pub is not None:
            self.pub.publish(req)
        else:
            self.pub_dry.publish(req)
        self.last_sent = tuple(v)
        self.n_sent += 1

    def send_zero_now(self) -> None:
        self.send_velocity((0.0, 0.0, 0.0))
        self.zeros_left = max(0, self.stop_repeats - 1)

    def ask_fsm(self) -> None:
        req = self.request(loco.API_GET_FSM_ID)
        self.fsm_req_id = req.header.identity.id
        self.pub.publish(req)

    def on_timer(self) -> None:
        fresh = time.monotonic() - self.t_cmd <= self.cmd_timeout
        v = self.cmd if (fresh and not self.blocked) else (0.0, 0.0, 0.0)
        if any(abs(c) > 1e-4 for c in v):
            self.send_velocity(v)
            self.zeros_left = self.stop_repeats
        elif self.zeros_left > 0:
            if not fresh and not self.blocked and self.zeros_left == self.stop_repeats:
                self.get_logger().warn(f"no Twist for {self.cmd_timeout} s while moving: sending zero velocity")
            self.send_velocity((0.0, 0.0, 0.0))
            self.zeros_left -= 1

    def publish_diagnostics(self) -> None:
        st = DiagnosticStatus(name="loco_sender", hardware_id="unitree_loco")
        if not self.enabled:
            st.level, st.message = DiagnosticStatus.OK, "dry run: nothing is sent to the robot"
        elif self.blocked:
            st.level, st.message = DiagnosticStatus.WARN, "stopped by ~/stop; ~/resume to follow commands again"
        else:
            st.level, st.message = DiagnosticStatus.OK, "motion enabled"
        st.values = [KeyValue(key="enable_motion", value=str(self.enabled)),
                     KeyValue(key="last_sent", value=json.dumps([round(c, 3) for c in self.last_sent])),
                     KeyValue(key="requests_sent", value=str(self.n_sent)),
                     KeyValue(key="robot_fsm_id", value=str(self.fsm_id)),
                     KeyValue(key="last_error_code", value=str(self.last_error))]
        arr = DiagnosticArray()
        arr.header.stamp = self.get_clock().now().to_msg()
        arr.status = [st]
        self.pub_diag.publish(arr)

    def on_shutdown(self) -> None:
        if self.pub is None or self.n_sent == 0:      # never commanded anything: leave the robot alone
            return
        for _ in range(max(1, self.stop_repeats)):
            self.pub.publish(self.request(loco.API_SET_VELOCITY, loco.velocity_parameter(0.0, 0.0, 0.0, self.duration)))
            time.sleep(0.05)


def main() -> None:
    run(LocoSenderNode)


if __name__ == "__main__":
    main()
