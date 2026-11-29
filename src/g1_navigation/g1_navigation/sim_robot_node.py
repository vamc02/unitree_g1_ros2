"""Desk test without the robot: a stand-in for the G1's walking controller and odometry.

It listens where the real robot listens (unitree_api/Request on /api/sport/request, SetVelocity = api 7105),
moves a planar "true" pose with a simple response model, and gives the rest of the stack what the robot
would give it:
    <odom_topic>         unitree_go/SportModeState   odometry in its own odom frame (starts at 0, drifts)
    <camera_pose_topic>  geometry_msgs/PoseStamped   the true torso pose for synthetic_camera, which renders
                                                     the markers the head camera would see from there
    /api/sport/response  unitree_api/Response        code 0 to every request (FSM id 500 to GetFsmId)
    ~/true_pose          geometry_msgs/PoseStamped   ground truth (torso_link in the table frame), for scoring
So the whole chain runs closed loop: sender -> this node -> odometry + camera -> localizer -> controller.

Response model: the achieved velocity follows speed_scale * commanded with a first-order lag tau_s; a
command is dropped `duration` seconds after it arrived (as the real SetVelocity is assumed to do).
The defaults are close to what was measured for the GR00T policy in Isaac Sim (slower than commanded,
coasts about 6 cm), not the real G1.

Live test hooks (ros2 param set /sim_robot ...):
    teleport [x, y, yaw_deg]   move the true pose without telling the odometry (someone carried the robot)
    camera_blind true|false    no marker in the head camera's view
    odom_frozen true|false     the odometry stops updating
~/teleop (geometry_msgs/Twist) drives the robot directly, like the operator's remote.
"""

from __future__ import annotations

import json
import math
import os
import time

from geometry_msgs.msg import PoseStamped, Twist
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from unitree_api.msg import Request, Response
from unitree_go.msg import SportModeState

from . import unitree_loco as loco
from .runner import run

PELVIS_TO_TORSO_X = -0.0039635      # URDF waist joints, all at 0 rad


class SimRobotNode(Node):
    def __init__(self) -> None:
        super().__init__("sim_robot")
        iface = os.environ.get("DDS_INTERFACE", "lo")
        if iface != "lo":       # fake odometry and fake "robot" answers must never reach the real robot's network
            raise RuntimeError(f"sim_robot only runs on loopback (DDS_INTERFACE=lo), not on {iface!r}")
        p = self.declare_parameter
        x, y, yaw = p("start_pose", [1.05, 2.25, -85.0]).value          # torso in the table frame, yaw in deg
        self.torso_z = p("torso_z", -0.05).value
        self.scale = list(p("speed_scale", [0.8, 0.65, 0.95]).value)
        self.tau = p("tau_s", 0.25).value
        self.odom_scale = p("odom_scale", 1.02).value                   # odometry over-reports distance by 2 %
        self.odom_yaw_drift = math.radians(p("odom_yaw_drift_dps", 0.05).value)
        self.dt = 1.0 / p("rate", 50.0).value
        p("teleport", [0.0, 0.0, 0.0])
        p("camera_blind", False)
        p("odom_frozen", False)
        self.pose = [x - PELVIS_TO_TORSO_X * math.cos(math.radians(yaw)),
                     y - PELVIS_TO_TORSO_X * math.sin(math.radians(yaw)), math.radians(yaw)]   # pelvis, table frame
        self.odom = [0.0, 0.0, 0.0]                                     # pelvis in the odom frame
        self.vel = [0.0, 0.0, 0.0]                                      # achieved, body frame
        self.target = (0.0, 0.0, 0.0)
        self.t_expire = 0.0
        self.teleop = (0.0, 0.0, 0.0)
        self.t_teleop = -1e9
        self.n_tick = 0

        self.create_subscription(Request, p("request_topic", loco.REQUEST_TOPIC).value, self.on_request, 10)
        self.create_subscription(Twist, "~/teleop", self.on_teleop, 10)
        self.pub_res = self.create_publisher(Response, p("response_topic", loco.RESPONSE_TOPIC).value, 10)
        self.pub_odom = self.create_publisher(SportModeState, p("odom_topic", "/odommodestate").value,
                                              qos_profile_sensor_data)
        self.pub_cam = self.create_publisher(PoseStamped, p("camera_pose_topic", "/synthetic_camera/set_torso_pose").value, 10)
        self.pub_true = self.create_publisher(PoseStamped, "~/true_pose", 10)
        self.add_on_set_parameters_callback(self.on_params)
        self.create_timer(self.dt, self.tick)
        self.get_logger().info(f"simulated robot at torso x {x:.2f} y {y:.2f} yaw {yaw:.0f} deg in the table frame")

    def on_params(self, params) -> SetParametersResult:
        for prm in params:
            if prm.name == "teleport":
                x, y, yaw = prm.value
                a = math.radians(yaw)
                self.pose = [x - PELVIS_TO_TORSO_X * math.cos(a), y - PELVIS_TO_TORSO_X * math.sin(a), a]
            elif prm.name == "speed_scale":
                self.scale = list(prm.value)
        return SetParametersResult(successful=True)

    def on_request(self, msg: Request) -> None:
        res = Response()
        res.header.identity = msg.header.identity
        if msg.header.identity.api_id == loco.API_SET_VELOCITY:
            try:
                vx, vy, wz, duration = loco.parse_velocity_parameter(msg.parameter)
                self.target, self.t_expire = (vx, vy, wz), time.monotonic() + duration
            except ValueError as e:
                self.get_logger().error(str(e))
                res.header.status.code = 3203
        elif msg.header.identity.api_id == loco.API_GET_FSM_ID:
            res.data = json.dumps({"data": 500})
        self.pub_res.publish(res)

    def on_teleop(self, msg: Twist) -> None:
        self.teleop, self.t_teleop = (msg.linear.x, msg.linear.y, msg.angular.z), time.monotonic()

    def tick(self) -> None:
        now = time.monotonic()
        if now - self.t_teleop < 0.5:
            want = self.teleop
        elif now < self.t_expire:
            want = tuple(s * c for s, c in zip(self.scale, self.target))
        else:
            want = (0.0, 0.0, 0.0)
        k = self.dt / max(self.tau, self.dt)
        self.vel = [v + k * (w - v) for v, w in zip(self.vel, want)]
        vx, vy, wz = self.vel
        for state, s_lin, yaw_bias in ((self.pose, 1.0, 0.0), (self.odom, self.odom_scale, self.odom_yaw_drift)):
            if state is self.odom and self.get_parameter("odom_frozen").value:
                continue
            c, s = math.cos(state[2]), math.sin(state[2])
            state[0] += (c * vx - s * vy) * s_lin * self.dt
            state[1] += (s * vx + c * vy) * s_lin * self.dt
            state[2] += (wz + yaw_bias) * self.dt

        ox, oy, oyaw = self.odom
        m = SportModeState()
        m.position = [float(ox), float(oy), 0.79]
        c, s = math.cos(oyaw), math.sin(oyaw)
        m.velocity = [float(c * vx - s * vy), float(s * vx + c * vy), 0.0]
        m.imu_state.quaternion = [math.cos(oyaw / 2), 0.0, 0.0, math.sin(oyaw / 2)]      # w, x, y, z
        m.imu_state.gyroscope = [0.0, 0.0, float(wz)]
        m.yaw_speed = float(wz)
        self.pub_odom.publish(m)

        self.n_tick += 1
        if self.n_tick % 3 == 0:
            px, py, yaw = self.pose
            t = PoseStamped()
            t.header.stamp, t.header.frame_id = self.get_clock().now().to_msg(), "table"
            t.pose.position.x = px + PELVIS_TO_TORSO_X * math.cos(yaw)
            t.pose.position.y = py + PELVIS_TO_TORSO_X * math.sin(yaw)
            t.pose.position.z = float(self.torso_z)
            t.pose.orientation.z, t.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            self.pub_true.publish(t)
            if self.get_parameter("camera_blind").value:
                t.pose.position.x += 100.0
            self.pub_cam.publish(t)

    def on_shutdown(self) -> None:
        pass


def main() -> None:
    run(SimRobotNode)


if __name__ == "__main__":
    main()
