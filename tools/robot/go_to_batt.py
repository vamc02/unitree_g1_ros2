#!/usr/bin/env python3
"""Walk onto the floor marker, then stand square in front of the middle of the batt edge nearest to the robot.

    python3 /ws/tools/robot/go_to_batt.py                        # marker 6, then 0.35 m before the batt edge
    python3 /ws/tools/robot/go_to_batt.py --no-floor --dry-goal  # only print the batt edge goal, walk nothing

Frames: everything is in the table frame. The tripod places itself in it from table marker 1 (aruco_tripod,
TF table -> tripod_camera_optical_frame), object_detector turns its batt detection into that frame, and the
robot is placed in it from floor marker 6 seen by the head camera (localizer, /localizer/robot_pose).

1. Stance goal on marker 6 (--floor-id, --floor-standoff), /walk_to_box/start_stance, wait for ARRIVED.
2. Batt from /object_detector/details: --samples fresh fits in the table frame, median centre, each within
   --max-spread of it. The published ~/batt_pose is turned by 90 deg steps so its x points along the table's
   +x, so it does not say which side is the 49 cm one; the un-turned camera-frame pose in ~/details does
   (the fit's x is BATT_SIZE[0], the long side), brought into the table frame through TF.
3. Of the four edge middles, the one nearest to the robot. Goal: --standoff back from it along the edge's
   outward normal, heading = facing the batt across that edge (square to it). start_stance, wait for ARRIVED.

Moves the robot only if walk_to_box runs with WALK_ENABLE_MOTION=true and wbc is balancing. Any walk_to_box
stop ends the script; Ctrl+C calls /walk_to_box/stop; a teleop key stops the walk too.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.time import Time
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stance_at_marker import flat_marker, stance  # noqa: E402

BATT_SIZE = (0.49, 0.39)          # along the fit's x (long side) and y [m]; g1_object_detection pose3d.BATT_SIZE


def quat_R(x, y, z, w) -> np.ndarray:
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def edge_goal(centre_xy, long_dir_xy, robot_xy, standoff: float, size=BATT_SIZE):
    """Batt centre and the unit direction of its long side (table xy) -> (x, y, heading) of a goal `standoff`
    in front of the middle of the edge nearest to the robot, facing the batt; plus that edge's name."""
    c = np.asarray(centre_xy, float)
    u = np.asarray(long_dir_xy, float) / np.linalg.norm(long_dir_xy)
    v = np.array([-u[1], u[0]])
    edges = {"short +x": c + u * size[0] / 2, "short -x": c - u * size[0] / 2,
             "long +y": c + v * size[1] / 2, "long -y": c - v * size[1] / 2}
    name, mid = min(edges.items(), key=lambda kv: np.linalg.norm(kv[1] - np.asarray(robot_xy, float)))
    inward = (c - mid) / np.linalg.norm(c - mid)
    goal = mid - standoff * inward
    return float(goal[0]), float(goal[1]), math.atan2(inward[1], inward[0]), name, mid


class GoToBatt:
    def __init__(self, node, args):
        self.n, self.a = node, args
        self.state, self.moving, self.pose, self.goal, self.last_err = {}, False, None, None, (None, None)
        self.details = []
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, node)
        node.create_subscription(String, "/walk_to_box/state", self.on_state, 10)
        node.create_subscription(PoseStamped, "/localizer/robot_pose", lambda m: setattr(self, "pose", m), 10)
        node.create_subscription(String, "/object_detector/details", self.on_details, 10)
        self.pub = node.create_publisher(PoseStamped, "/walk_to_box/stance_goal", 10)
        self.start_cli = node.create_client(Trigger, "/walk_to_box/start_stance")
        self.stop_cli = node.create_client(Trigger, "/walk_to_box/stop")
        node.create_timer(0.5, self.send_goal)

    # ---------------------------------------------------------------- inputs
    def on_state(self, m):
        self.state = json.loads(m.data)
        if self.state.get("state") in ("WALKING", "SETTLING") and self.state.get("mode") == "stance":
            self.moving = True
            # after ARRIVED walk_to_box reports distances to its box plan, so keep the stance-goal ones
            self.last_err = (self.state.get("dist_m"), self.state.get("yaw_err_deg"))

    def on_details(self, m):
        d = json.loads(m.data)
        b = d.get("batt_pose")
        if not b or not b.get("published") or d.get("pose_frame") != "table":
            return
        try:
            tf = self.tf.lookup_transform("table", d["frame_id"], Time())
        except TransformException:
            return
        q, t = tf.transform.rotation, tf.transform.translation
        R_table_cam = quat_R(q.x, q.y, q.z, q.w)
        long_dir = R_table_cam @ quat_R(*b["camera"]["quaternion"])[:, 0]          # the fit's x = 49 cm side
        self.details.append((time.monotonic(), np.array(b["position"][:2]), long_dir[:2], b.get("where", "?")))

    # ---------------------------------------------------------------- helpers
    def spin(self, seconds):
        t = time.monotonic()
        while time.monotonic() - t < seconds:
            rclpy.spin_once(self.n, timeout_sec=0.05)

    def call(self, cli, name):
        if not cli.wait_for_service(timeout_sec=5.0):
            raise SystemExit(f"{name} not available: is walk_to_box running?")
        f = cli.call_async(Trigger.Request())
        while not f.done():
            rclpy.spin_once(self.n, timeout_sec=0.05)
        return f.result()

    def send_goal(self):
        if self.goal is None:
            return
        x, y, yaw = self.goal
        g = PoseStamped()
        g.header.stamp, g.header.frame_id = self.n.get_clock().now().to_msg(), "table"
        g.pose.position.x, g.pose.position.y = x, y
        g.pose.orientation.z, g.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.pub.publish(g)

    def walk(self, label, goal):
        self.goal = goal
        self.n.get_logger().info(f"{label}: goal x {goal[0]:.3f} y {goal[1]:.3f} m, yaw {math.degrees(goal[2]):.1f} deg")
        self.spin(1.0)                                            # the goal reaches walk_to_box first
        r = self.call(self.start_cli, "/walk_to_box/start_stance")
        if not r.success:
            raise SystemExit(f"{label}: start refused: {r.message}")
        self.state, self.moving = {}, False
        t0 = time.monotonic()
        while True:
            self.spin(0.2)
            s = self.state
            if self.moving and s.get("state") == "ARRIVED":
                self.n.get_logger().info(f"{label}: arrived, {self.last_err[0]} m / {self.last_err[1]} deg from the goal")
                return
            if self.moving and s.get("state") in ("STOPPED", "IDLE"):
                raise SystemExit(f"{label}: walk ended without arriving: {s.get('state')} {s.get('reason')}")
            if not self.moving and time.monotonic() - t0 > 3.0:
                raise SystemExit(f"{label}: walk_to_box did not start walking ({s.get('state')} {s.get('reason')})")

    def batt(self):
        """Median centre and long-side direction of the last fresh batt fits; refuses a scattered set."""
        self.details.clear()
        t0 = time.monotonic()
        while len(self.details) < self.a.samples:
            self.spin(0.2)
            if time.monotonic() - t0 > self.a.batt_wait_s:
                raise SystemExit(f"{len(self.details)} of {self.a.samples} batt fits in the table frame after "
                                 f"{self.a.batt_wait_s:.0f} s: is object_detector running, and does aruco_tripod "
                                 f"see marker 1 (TF table -> tripod camera)?")
        fits = self.details[-self.a.samples:]
        centres = np.array([f[1] for f in fits])
        centre = np.median(centres, axis=0)
        spread = float(np.max(np.linalg.norm(centres - centre, axis=1)))
        if spread > self.a.max_spread:
            raise SystemExit(f"batt fits scatter {spread * 100:.1f} cm (limit {self.a.max_spread * 100:.0f} cm): not walking")
        ref = fits[-1][2] / np.linalg.norm(fits[-1][2])
        dirs = [d / np.linalg.norm(d) * (1 if d @ ref >= 0 else -1) for d in (f[2] for f in fits)]   # same sign
        return centre, np.median(dirs, axis=0), fits[-1][3], spread

    def run(self):
        if not self.a.no_floor:
            cx, cy, up = flat_marker(self.a.layout, self.a.floor_id)
            self.walk(f"marker {self.a.floor_id}", stance(cx, cy, up, self.a.floor_standoff))
        while self.pose is None:
            self.n.get_logger().info("waiting for /localizer/robot_pose", throttle_duration_sec=5.0)
            self.spin(0.2)
        centre, long_dir, where, spread = self.batt()
        p = self.pose.pose.position
        x, y, yaw, edge, mid = edge_goal(centre, long_dir, (p.x, p.y), self.a.standoff)
        self.n.get_logger().info(
            f"batt ({where}) centre x {centre[0]:.3f} y {centre[1]:.3f} m, long side at "
            f"{math.degrees(math.atan2(long_dir[1], long_dir[0])):.1f} deg, fits within {spread * 100:.1f} cm; "
            f"nearest edge: {edge}, middle at x {mid[0]:.3f} y {mid[1]:.3f} m")
        if self.a.dry_goal:
            self.n.get_logger().info(f"--dry-goal: would walk to x {x:.3f} y {y:.3f} m, yaw {math.degrees(yaw):.1f} deg")
            return
        self.walk(f"batt edge ({edge})", (x, y, yaw))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--floor-id", type=int, default=6)
    ap.add_argument("--floor-standoff", type=float, default=0.0)
    ap.add_argument("--no-floor", action="store_true", help="skip the walk onto the floor marker")
    ap.add_argument("--standoff", type=float, default=0.35, help="torso_link to the batt edge middle (m)")
    ap.add_argument("--samples", type=int, default=5, help="batt fits to take the median of")
    ap.add_argument("--max-spread", type=float, default=0.03, help="largest fit distance from the median (m)")
    ap.add_argument("--batt-wait-s", type=float, default=15.0)
    ap.add_argument("--dry-goal", action="store_true", help="print the batt edge goal, do not walk to it")
    ap.add_argument("--layout", default="/config/layout.yaml")
    args = ap.parse_args()
    rclpy.init()
    node = rclpy.create_node("go_to_batt")
    g = GoToBatt(node, args)
    try:
        g.run()
    except KeyboardInterrupt:
        g.call(g.stop_cli, "/walk_to_box/stop")
        node.get_logger().warn("interrupted: walk_to_box stopped")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
