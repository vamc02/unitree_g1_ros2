#!/usr/bin/env python3
"""Publish a walk_to_box stance goal at a flat marker of layout.yaml.

    python3 /ws/tools/robot/stance_at_marker.py --id 6 --standoff 0.0              # on marker 6, facing its up
    ros2 service call /walk_to_box/start_stance std_srvs/srv/Trigger              # then walk

Heading = the marker's printed "up" direction, goal = the marker centre moved back by --standoff along it.
The goal is re-published at 2 Hz, because walk_to_box refuses goals older than 5 s.
"""
import argparse
import math

import rclpy
import yaml
from geometry_msgs.msg import PoseStamped


def flat_marker(layout_file: str, marker_id: int) -> tuple[float, float, float]:
    """(x, y) of the centre (m) and the printed-up heading (rad, table frame) of a flat layout marker."""
    markers = yaml.safe_load(open(layout_file))["table"]["markers"]
    m = next((m for m in markers if m["id"] == marker_id), None)
    if m is None:
        raise SystemExit(f"marker {marker_id} is not in {layout_file}")
    if m.get("face") != "flat":
        raise SystemExit(f"marker {marker_id} is not a flat (floor/table) marker")
    return m["centre_mm"][0] / 1000.0, m["centre_mm"][1] / 1000.0, math.pi / 2 + math.radians(m.get("yaw_deg", 0.0))


def stance(cx: float, cy: float, heading: float, standoff: float) -> tuple[float, float, float]:
    return cx - standoff * math.cos(heading), cy - standoff * math.sin(heading), heading


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--id", type=int, default=6)
    ap.add_argument("--standoff", type=float, default=0.6, help="m between torso_link and the marker centre")
    ap.add_argument("--layout", default="/config/layout.yaml")
    ap.add_argument("--topic", default="/walk_to_box/stance_goal")
    ap.add_argument("--frame", default="table")
    args = ap.parse_args()
    cx, cy, up = flat_marker(args.layout, args.id)

    rclpy.init()
    node = rclpy.create_node("stance_at_marker")
    x, y, yaw = stance(cx, cy, up, args.standoff)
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
