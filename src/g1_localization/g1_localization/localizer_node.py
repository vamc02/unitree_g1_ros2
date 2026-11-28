"""Robot localization in the table frame: head-camera marker fixes + the robot's own odometry.

TF tree (who publishes what):

    table ──(this node)──> odom ──(g1_robot odometry_node)──> pelvis ──(robot_state_publisher, URDF +
      │                                                                 /joint_states)──> torso_link
      │                                                                 ──> d435_link ──> head_camera_color_optical_frame
      └──(aruco_tripod, broadcast_tf)──> tripod_camera_optical_frame

When the robot walks, odom -> pelvis moves and the robot's pose in the table frame follows immediately.
Odometry drifts, so every head-camera fix (aruco_head ~/camera_pose: the head camera in the table frame)
corrects table -> odom (see fusion.py). Without fixes the pose keeps following odometry.

Subscribes
    <fix_topic>     geometry_msgs/PoseWithCovarianceStamped   head camera optical frame in the table frame
    TF              odom -> head camera (odometry + URDF + joint angles)
Publishes
    TF table -> odom                                   (after the first fix)
    ~/robot_pose    geometry_msgs/PoseStamped          robot_frame (torso_link) in the table frame
    ~/table_pose    geometry_msgs/PoseStamped          the table frame in robot_frame (for planning)
    ~/left_edge     geometry_msgs/PolygonStamped       table left edge, front end -> back end, in robot_frame
    ~/table_markers visualization_msgs/MarkerArray     table outline for RViz
    /diagnostics
Services
    ~/reset         std_srvs/Trigger                   forget the table -> odom estimate
"""

from __future__ import annotations

import time

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import Point, Point32, PolygonStamped, PoseStamped, PoseWithCovarianceStamped, TransformStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .conversions import matrix_to_pose, matrix_to_transform, pose_to_matrix, transform_to_matrix
from .fusion import TableOdomEstimator
from .markers.common import inv
from .markers.layout import load_layout


class LocalizerNode(Node):
    def __init__(self) -> None:
        super().__init__("localizer")
        p = self.declare_parameter
        self.table_frame = p("table_frame", "table").value
        self.odom_frame = p("odom_frame", "odom").value
        self.robot_frame = p("robot_frame", "torso_link").value
        self.camera_frame = p("head_camera_frame", "head_camera_color_optical_frame").value
        fix_topic = p("fix_topic", "/aruco_head/camera_pose").value
        rate = p("publish_rate", 30.0).value
        self.fix_timeout = p("fix_timeout_s", 2.0).value
        layout_file = p("layout_file", "").value
        self.est = TableOdomEstimator(alpha=p("smoothing_alpha", 0.3).value,
                                      max_jump_m=p("max_jump_m", 0.10).value,
                                      max_jump_deg=p("max_jump_deg", 10.0).value,
                                      jump_after=p("jump_after_fixes", 5).value)
        self.lay = load_layout(layout_file) if layout_file else None

        self.tf_buffer = Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_pub = TransformBroadcaster(self)
        self.create_subscription(PoseWithCovarianceStamped, fix_topic, self.on_fix, 10)
        self.pub_robot = self.create_publisher(PoseStamped, "~/robot_pose", 10)
        self.pub_table = self.create_publisher(PoseStamped, "~/table_pose", 10)
        self.pub_edge = self.create_publisher(PolygonStamped, "~/left_edge", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_viz = self.create_publisher(MarkerArray, "~/table_markers", latched)
        self.pub_diag = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.create_service(Trigger, "~/reset", self.on_reset)
        self.create_timer(1.0 / rate, self.on_timer)
        self.create_timer(1.0, self.publish_diagnostics)
        self.last_fix_wall = 0.0
        self.last_result = None
        self.last_tf_error = ""
        if self.lay is not None:
            self.pub_viz.publish(self.table_markers())
        self.get_logger().info(f"fixes from {fix_topic}; publishing {self.table_frame} -> {self.odom_frame}")

    # ------------------------------------------------------------------ fixes

    def on_fix(self, msg: PoseWithCovarianceStamped) -> None:
        if msg.header.frame_id != self.table_frame:
            self.get_logger().error(f"fix is in {msg.header.frame_id!r}, expected {self.table_frame!r}",
                                    throttle_duration_sec=5.0)
            return
        try:
            # latest odom -> camera: robot and laptop clocks differ, so the image stamp can't be trusted
            tf = self.tf_buffer.lookup_transform(self.odom_frame, self.camera_frame, Time())
        except TransformException as e:
            self.last_tf_error = str(e)
            self.get_logger().warn(f"no TF {self.odom_frame} -> {self.camera_frame} yet: {e}",
                                   throttle_duration_sec=5.0)
            return
        self.last_tf_error = ""
        T_table_cam = pose_to_matrix(msg.pose.pose)
        T_odom_cam = transform_to_matrix(tf.transform)
        res = self.est.update(T_table_cam @ inv(T_odom_cam))
        self.last_result = res
        if res.accepted:
            self.last_fix_wall = time.time()
        if res.reason == "outlier":
            self.get_logger().warn(f"ignored a fix {res.d_m * 1000:.0f} mm / {res.d_deg:.1f} deg away from the "
                                   f"current estimate", throttle_duration_sec=2.0)
        elif res.reason == "jump":
            self.get_logger().warn(f"fixes kept disagreeing ({res.d_m * 1000:.0f} mm / {res.d_deg:.1f} deg): "
                                   f"robot or odometry was moved, estimate reset")

    def on_reset(self, _req, res):
        self.est.reset()
        res.success, res.message = True, "table -> odom estimate cleared; waiting for the next fix"
        return res

    # ------------------------------------------------------------------ outputs

    def on_timer(self) -> None:
        T_table_odom = self.est.T
        if T_table_odom is None:
            return
        now = self.get_clock().now()
        t = TransformStamped()
        t.header.stamp = now.to_msg()
        t.header.frame_id = self.table_frame
        t.child_frame_id = self.odom_frame
        t.transform = matrix_to_transform(T_table_odom)
        self.tf_pub.sendTransform(t)

        try:
            tf = self.tf_buffer.lookup_transform(self.odom_frame, self.robot_frame, Time())
        except TransformException:
            return
        T_table_robot = T_table_odom @ transform_to_matrix(tf.transform)
        T_robot_table = inv(T_table_robot)
        stamp = now.to_msg()
        self.pub_robot.publish(self._pose(T_table_robot, self.table_frame, stamp))
        self.pub_table.publish(self._pose(T_robot_table, self.robot_frame, stamp))
        if self.lay is not None:
            edge = PolygonStamped()
            edge.header.stamp, edge.header.frame_id = stamp, self.robot_frame
            for q in (np.array([0, 0, 0, 1.0]), np.array([0, self.lay.table_depth, 0, 1.0])):
                x, y, z = (T_robot_table @ q)[:3]
                edge.polygon.points.append(Point32(x=float(x), y=float(y), z=float(z)))
            self.pub_edge.publish(edge)

    @staticmethod
    def _pose(T, frame, stamp) -> PoseStamped:
        m = PoseStamped()
        m.header.stamp, m.header.frame_id = stamp, frame
        m.pose = matrix_to_pose(T)
        return m

    def table_markers(self) -> MarkerArray:
        W, D = self.lay.table_width, self.lay.table_depth
        outline = Marker(ns="table", id=0, type=Marker.LINE_STRIP, action=Marker.ADD)
        outline.header.frame_id = self.table_frame
        outline.scale.x = 0.01
        outline.color.r, outline.color.g, outline.color.b, outline.color.a = 0.3, 0.85, 0.3, 1.0
        outline.points = [Point(x=float(x), y=float(y), z=0.0) for x, y in ((0, 0), (W, 0), (W, D), (0, D), (0, 0))]
        outline.pose.orientation.w = 1.0
        edge = Marker(ns="table", id=1, type=Marker.LINE_STRIP, action=Marker.ADD)
        edge.header.frame_id = self.table_frame
        edge.scale.x = 0.02
        edge.color.r, edge.color.g, edge.color.b, edge.color.a = 1.0, 0.0, 1.0, 1.0
        edge.points = [Point(x=0.0, y=0.0, z=0.0), Point(x=0.0, y=D, z=0.0)]
        edge.pose.orientation.w = 1.0
        return MarkerArray(markers=[outline, edge])

    def publish_diagnostics(self) -> None:
        st = DiagnosticStatus(name="localizer", hardware_id=self.robot_frame)
        age = time.time() - self.last_fix_wall if self.last_fix_wall else None
        if self.est.T is None:
            st.level = DiagnosticStatus.WARN
            st.message = ("waiting for the first head-camera fix" if not self.last_tf_error
                          else f"fix received but TF missing: {self.last_tf_error}")
        elif age is not None and age > self.fix_timeout:
            st.level, st.message = DiagnosticStatus.WARN, f"no fix for {age:.0f} s, following odometry only"
        else:
            st.level, st.message = DiagnosticStatus.OK, "localized"
        st.values = [KeyValue(key="fixes_accepted", value=str(self.est.n_accepted)),
                     KeyValue(key="fixes_rejected", value=str(self.est.n_rejected)),
                     KeyValue(key="seconds_since_fix", value="never" if age is None else f"{age:.1f}")]
        arr = DiagnosticArray()
        arr.header.stamp = self.get_clock().now().to_msg()
        arr.status = [st]
        self.pub_diag.publish(arr)


def main() -> None:
    rclpy.init()
    node = LocalizerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
