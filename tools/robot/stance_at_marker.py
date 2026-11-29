#!/usr/bin/env python3
"""Publish a walk_to_box stance goal in front of a floor marker of layout.yaml, facing the marker's printed up.

    ros2 run ... (inside the shell container):
    python3 /ws/tools/robot/stance_at_marker.py --id 6 --standoff 0.6        # keeps publishing at 2 Hz
    ros2 service call /walk_to_box/start_stance std_srvs/srv/Trigger          # then walk (dry run unless enabled)

Goal (torso_link in the table frame): the marker centre moved back by --standoff along the marker's printed
"up" direction, heading = that direction. With marker 6 (yaw 0, printed up = +Y = toward the box) the robot
ends up standoff metres in front of the marker, facing it and the box. The head camera (47.6 deg down) sees
the floor from about 0.5 m ahead, so a standoff of 0.6 m keeps the marker in view at the goal.
The goal is re-published so walk_to_box always has a fresh one (it refuses goals older than 5 s).
"""
import argparse
import math

import rclpy
import yaml
from geometry_msgs.msg import PoseStamped


def stance(layout_file: str, marker_id: int, standoff: float) -> tuple[float, float, float]:
    markers = yaml.safe_load(open(layout_file))["table"]["markers"]
    m = next((m for m in markers if m["id"] == marker_id), None)
    if m is None:
        raise SystemExit(f"marker {marker_id} is not in {layout_file}")
    if m.get("face") != "flat":
        raise SystemExit(f"marker {marker_id} is not a flat (floor/table) marker")
    cx, cy = m["centre_mm"][0] / 1000.0, m["centre_mm"][1] / 1000.0
    heading = math.pi / 2 + math.radians(m.get("yaw_deg", 0.0))   # printed up; yaw 0 = +Y
    return cx - standoff * math.cos(heading), cy - standoff * math.sin(heading), heading


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--id", type=int, default=6)
    ap.add_argument("--standoff", type=float, default=0.6, help="m between torso_link and the marker centre")
    ap.add_argument("--layout", default="/config/layout.yaml")
    ap.add_argument("--topic", default="/walk_to_box/stance_goal")
    ap.add_argument("--frame", default="table")
    args = ap.parse_args()
    x, y, yaw = stance(args.layout, args.id, args.standoff)

    rclpy.init()
    node = rclpy.create_node("stance_at_marker")
    pub = node.create_publisher(PoseStamped, args.topic, 10)
    node.get_logger().info(f"stance goal {args.standoff:.2f} m before marker {args.id}: "
                           f"x {x:.3f} y {y:.3f} m, yaw {math.degrees(yaw):.1f} deg ({args.frame}) on {args.topic}")

    def send():
        g = PoseStamped()
        g.header.stamp, g.header.frame_id = node.get_clock().now().to_msg(), args.frame
        g.pose.position.x, g.pose.position.y = x, y
        g.pose.orientation.z, g.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        pub.publish(g)

    node.create_timer(0.5, send)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
