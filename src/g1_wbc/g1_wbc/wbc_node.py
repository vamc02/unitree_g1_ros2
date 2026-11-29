"""wbc_node: the Isaac Sim walking controller (GR00T Decoupled-WBC) on the real G1.

    /lowstate (unitree_hg/LowState)  ->  policy at 50 Hz  ->  /lowcmd (unitree_hg/LowCmd, all 29 motors)
    /cmd_vel  (geometry_msgs/Twist)      velocity command: x forward, y left [m/s], angular.z [rad/s]
    ~/teleop_cmd_vel (geometry_msgs/Twist)  the operator's velocity command (keyboard: compose service teleop).
                                         Takes precedence: the first message stops every service in
                                         teleop_stop_services (walk_to_box) and blocks /cmd_vel. /cmd_vel counts
                                         again only after teleop has been quiet for teleop_holdoff_s AND the
                                         command that was running has ended (a zero message, or silence for
                                         cmd_timeout_s), so an earlier command never resumes by itself.
                                         Arm targets (/arm_sdk) are not touched.
    /arm_sdk  (unitree_hg/LowCmd)        arm targets in Unitree's arm_sdk format (weight in motor slot 29),
                                         so hands_above_batt works unchanged; waist entries are ignored
    ~/posture (Float64MultiArray)        optional [height m, torso roll, pitch, yaw rad] (default 0.74, 0, 0, 0)
    ~/start    (std_srvs/Trigger)        ramp from the measured pose to the policy's stance in ramp_s, then
                                         HOLD it with the policy off: the state for a robot hanging on the
                                         gantry (a balancing policy with the feet in the air kicks)
    ~/activate (std_srvs/Trigger)        HOLD -> the policy balances and walks; only from HOLD, refused when
                                         the pelvis tilts more than activate_tilt_deg. Feet flat on the ground
    ~/hold     (std_srvs/Trigger)        policy -> ramp back to the stance and HOLD (raise the gantry first)
    ~/stop     (std_srvs/Trigger)        damping (kp 0)

The same HOLD -> ACTIVE sequence as g1-ctrl-kit's tools/g1_wbc_real.py, which has run on this robot.
This node takes low-level control of every motor. Unitree's built-in controller must be released first
(debug mode: L2+R2 on the remote; NVIDIA's deployment does it through the motion switcher), and no other
program may publish /lowcmd: the node refuses to start if it sees another publisher.
enable_motion false (default): commands go to ~/lowcmd_intended only.
It goes to damping by itself when /lowstate is older than 0.1 s or the pelvis tilts more than max_tilt_deg.

STATE 2026-11-29: the policy and the checksum are checked against data recorded from the real robot
(test/test_bag.py). This node itself has NOT run on the robot and not in a simulator. First run: robot
hanging on the gantry, feet off the ground.
"""
import math

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Float64MultiArray
from std_srvs.srv import Trigger
from unitree_hg.msg import LowCmd, LowState

from . import lowcmd
from .policy import CONTROL_DT, KD, KP, N_ACT, GearWbcPolicy, projected_gravity

IDLE, RAMP, HOLD, RUN, DAMP = "IDLE", "RAMP", "HOLD", "RUN", "DAMP"
ARM = slice(15, 29)


class WbcNode(Node):
    def __init__(self):
        super().__init__("wbc")

        def p(name, default):
            return self.declare_parameter(name, default).value

        self.enable = bool(p("enable_motion", False))
        self.ramp_s = float(p("ramp_s", 3.0))
        self.max_tilt = math.radians(float(p("max_tilt_deg", 40.0)))
        self.activate_tilt = math.radians(float(p("activate_tilt_deg", 15.0)))
        self.vmax = np.array([float(p("max_vx", 0.4)), float(p("max_vy", 0.25)), float(p("max_wz", 0.6))])
        self.cmd_timeout = float(p("cmd_timeout_s", 0.5))
        self.teleop_holdoff = float(p("teleop_holdoff_s", 2.0))
        self.teleop_stops = [s for s in p("teleop_stop_services", ["/walk_to_box/stop"]) if s]
        self.max_arm_tau = float(p("max_arm_tau", 12.0))
        self.damp_kd = float(p("damp_kd", 8.0))
        self.policy = GearWbcPolicy(p("model_dir", "") or None)
        self.state, self.ls, self.t_ls = IDLE, None, -1e9
        self.cmd, self.t_cmd = np.zeros(3), -1e9
        self.tele, self.t_tele, self.t_released, self.cmd_blocked = np.zeros(3), -1e9, -1e9, False
        self.arm_q, self.arm_tau, self.arm_w, self.t_arm = np.zeros(14), np.zeros(14), 0.0, -1e9
        self.q_start, self.t_ramp = None, 0.0
        self.create_subscription(LowState, "/lowstate", self.on_lowstate, qos_profile_sensor_data)
        self.create_subscription(Twist, p("cmd_vel_topic", "/cmd_vel"), self.on_cmd, 10)
        self.create_subscription(Twist, "~/teleop_cmd_vel", self.on_teleop, 10)
        self.stop_clients = {s: self.create_client(Trigger, s) for s in self.teleop_stops}
        self.create_subscription(LowCmd, p("arm_sdk_topic", "/arm_sdk"), self.on_arm, 10)
        self.create_subscription(Float64MultiArray, "~/posture", self.on_posture, 10)
        self.topic = "/lowcmd" if self.enable else "~/lowcmd_intended"
        self.pub = self.create_publisher(LowCmd, self.topic, 10)
        self.create_service(Trigger, "~/start", self.on_start)
        self.create_service(Trigger, "~/activate", self.on_activate)
        self.create_service(Trigger, "~/hold", self.on_hold)
        self.create_service(Trigger, "~/stop", self.on_stop)
        self.create_timer(CONTROL_DT, self.tick)
        self.get_logger().info(f"wbc: enable_motion={self.enable}, publishing {self.topic}; call ~/start")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_lowstate(self, m):
        self.ls, self.t_ls = m, self.now()

    def on_cmd(self, m):
        self.cmd = np.clip([m.linear.x, m.linear.y, m.angular.z], -self.vmax, self.vmax)
        self.t_cmd = self.now()
        if self.cmd_blocked and not self.cmd.any():                 # the earlier command has ended
            self.cmd_blocked = False

    def on_teleop(self, m):
        t = self.now()
        if t - self.t_tele > self.teleop_holdoff:                    # teleop takes over
            self.cmd_blocked = True
            stopped = []
            for name, cli in self.stop_clients.items():
                if cli.service_is_ready():
                    cli.call_async(Trigger.Request())                # fire and forget: never block the loop
                    stopped.append(name)
            self.get_logger().info("teleop took over: /cmd_vel ignored" +
                                   (f", called {', '.join(stopped)}" if stopped else ""))
        self.tele = np.clip([m.linear.x, m.linear.y, m.angular.z], -self.vmax, self.vmax)
        self.t_tele = t

    def velocity(self, t):
        """The command to walk with now: teleop while it is active, else a fresh /cmd_vel that is not blocked."""
        if t - self.t_tele < self.teleop_holdoff:
            return self.tele if t - self.t_tele < self.cmd_timeout else np.zeros(3)
        if self.t_tele > 0 and self.t_tele + self.teleop_holdoff > self.t_released:
            self.t_released = t
            self.get_logger().info("teleop quiet: /cmd_vel accepted again once the earlier command has ended")
        if t - self.t_cmd >= self.cmd_timeout:
            self.cmd_blocked = False                                 # silence also ends the earlier command
            return np.zeros(3)
        return np.zeros(3) if self.cmd_blocked else self.cmd

    def on_arm(self, m):
        self.arm_q = np.array([m.motor_cmd[i].q for i in range(15, 29)])
        self.arm_tau = np.clip([m.motor_cmd[i].tau for i in range(15, 29)], -self.max_arm_tau, self.max_arm_tau)
        self.arm_w, self.t_arm = float(min(1.0, max(0.0, m.motor_cmd[29].q))), self.now()

    def on_posture(self, m):
        if len(m.data) == 4:
            self.policy.height_cmd = float(np.clip(m.data[0], 0.55, 0.78))
            self.policy.rpy_cmd = np.clip(m.data[1:4], -0.4, 0.4)

    def on_start(self, _, res):
        others = self.count_publishers("/lowcmd") - (1 if self.enable else 0)
        if self.state in (RAMP, HOLD, RUN):
            res.success, res.message = False, f"already {self.state}"
        elif not self.fresh():
            res.success, res.message = False, "no fresh /lowstate"
        elif others > 0:
            res.success, res.message = False, f"{others} other publisher(s) on /lowcmd: stop that controller first"
        elif self.tilt() > self.max_tilt:
            res.success, res.message = False, "pelvis is tilted too far"
        else:
            self.ramp_to_stance()
            res.success, res.message = True, f"ramping to the stance in {self.ramp_s:.0f} s, then HOLD (policy off)"
        self.get_logger().info(f"start: {res.message}")
        return res

    def on_activate(self, _, res):
        if self.state != HOLD:
            res.success, res.message = False, f"only from HOLD (now {self.state})"
        elif not self.fresh():
            res.success, res.message = False, "no fresh /lowstate"
        elif self.tilt() > self.activate_tilt:
            res.success, res.message = False, (f"pelvis tilted {math.degrees(self.tilt()):.0f} deg "
                                               f"> {math.degrees(self.activate_tilt):.0f}")
        else:
            self.policy.reset()
            self.state = RUN
            res.success, res.message = True, "policy on: balancing, /cmd_vel walks"
        self.get_logger().info(f"activate: {res.message}")
        return res

    def on_hold(self, _, res):
        if self.state != RUN:
            res.success, res.message = False, f"only from the policy (now {self.state})"
        else:
            self.ramp_to_stance()
            res.success, res.message = True, "policy off: ramping back to the stance, then HOLD"
        self.get_logger().info(f"hold: {res.message}")
        return res

    def on_stop(self, _, res):
        self.state = DAMP
        res.success, res.message = True, "damping"
        self.get_logger().info("stop: damping")
        return res

    def fresh(self):
        return self.ls is not None and self.now() - self.t_ls <= 0.1

    def ramp_to_stance(self):
        self.q_start = np.array([m.q for m in self.ls.motor_state[:29]])
        self.policy.reset()                                     # target = the policy's stance
        self.state, self.t_ramp = RAMP, self.now()

    def tilt(self):
        return math.acos(max(-1.0, min(1.0, -projected_gravity(self.ls.imu_state.quaternion)[2])))

    def tick(self):
        if self.state == IDLE or self.ls is None:
            return
        t = self.now()
        if self.state != DAMP and (t - self.t_ls > 0.1 or self.tilt() > self.max_tilt):
            self.get_logger().error("lowstate stale or pelvis tilted: DAMPING")
            self.state = DAMP
        q = np.array([m.q for m in self.ls.motor_state[:29]])
        dq = np.array([m.dq for m in self.ls.motor_state[:29]])
        tau = np.zeros(29)
        if self.state == DAMP:
            tgt, kp, kd = q, np.zeros(29), np.full(29, self.damp_kd)
        else:
            cmd = self.velocity(t)
            arm_w = self.arm_w if t - self.t_arm < 0.5 else 0.0
            tgt = np.zeros(29)
            tgt[ARM] = arm_w * self.arm_q                       # weight 0 = arms at the zero pose, as in Isaac
            tau[ARM] = arm_w * self.arm_tau
            kp, kd = KP, KD
            if self.state == RAMP:
                a = min(1.0, (t - self.t_ramp) / self.ramp_s)
                full = np.concatenate([self.policy.target, tgt[ARM]])
                tgt = (1 - a) * self.q_start + a * full
                if a >= 1.0:
                    self.state = HOLD
                    self.get_logger().info("stance reached: HOLD (policy off); ~/activate with the feet down")
            elif self.state == HOLD:
                tgt[:N_ACT] = self.policy.target                # the stance, no policy
            else:
                ls = self.ls
                tgt[:N_ACT] = self.policy.act(cmd, ls.imu_state.quaternion, ls.imu_state.gyroscope, q, dq)
        self.pub.publish(lowcmd.fill(LowCmd(), self.ls.mode_machine, tgt, tau, kp, kd))


def main():
    rclpy.init()
    node = WbcNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok() and node.state in (RAMP, HOLD, RUN) and node.ls is not None:   # leave the robot in damping
            node.state = DAMP
            for _ in range(25):
                node.tick()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
