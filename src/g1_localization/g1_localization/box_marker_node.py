"""ArUco stickers on the box rim -> where the box is, and its boundary.

The box can be moved; its rim stickers (layout.yaml, section `box:`) move with it. This node solves the
visible ones as one rigid board. It publishes the same kind of pose as the object detector's ~/box_pose,
so walk_to_box (`goal_topic`) and hands_above_batt (`box_pose_topic`) can be pointed at it.

Subscribes
    <image_topic>         sensor_msgs/Image
    <camera_info_topic>   sensor_msgs/CameraInfo
    TF                    <table_frame> -> the camera's optical frame (optional)
Publishes
    ~/box_pose      geometry_msgs/PoseStamped      origin = centre of the frame top, z up out of the box,
                                                   x along the long side, y along the short side
    ~/opening       geometry_msgs/PolygonStamped   the 4 corners of the clear opening at the frame top
    ~/outer         geometry_msgs/PolygonStamped   the 4 outer corners at the frame top
    ~/debug_image   sensor_msgs/Image              only if publish_debug_image
    /diagnostics    markers seen, reprojection error
Frames: header.frame_id = table_frame if TF table_frame -> camera is available (at the image stamp, else the
latest if tf_fallback_latest); there the pose is levelled (pure yaw) unless level_in_table is false.
Otherwise the camera's optical frame. Nothing is published while fewer than min_markers are seen
(or, with hold_last_pose, the last pose in the table frame is repeated).
"""

from __future__ import annotations

import time

import cv2
import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import Point32, PolygonStamped, PoseStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener

from .conversions import bgr_to_image, image_to_bgr, intrinsics_from_camera_info, matrix_to_pose, transform_to_matrix
from .markers import box as boxlib
from .markers.common import marker_detector, rvec_tvec
from .markers.pose import detect


class BoxMarkerNode(Node):
    def __init__(self) -> None:
        super().__init__("box_markers")
        p = self.declare_parameter
        layout_file = p("layout_file", "").value
        image_topic = p("image_topic", "/camera/color/image_raw").value
        info_topic = p("camera_info_topic", "/camera/color/camera_info").value
        self.camera_frame = p("camera_frame", "").value          # '' -> the image's header.frame_id
        self.table_frame = p("table_frame", "table").value
        self.min_markers = int(p("min_markers", 2).value)
        self.max_rms = p("max_reprojection_px", 3.0).value   # soft images shrink the squares: ~1.5 px at a good pose
        self.max_tilt = p("max_tilt_deg", 15.0).value            # in the table frame: more = a flipped solution
        self.level = p("level_in_table", True).value
        self.tf_fallback_latest = p("tf_fallback_latest", True).value
        self.hold_last = p("hold_last_pose", False).value
        self.use_image_stamp = p("use_image_stamp", False).value  # False: robot and laptop clocks may differ
        self.publish_debug = p("publish_debug_image", False).value
        if not layout_file:
            raise ValueError("parameter 'layout_file' is required")
        self.box = boxlib.load_box(layout_file)
        self.detector = marker_detector(self.box.dictionary)

        self.intr = None
        self.prev = None                  # last raw camera-frame pose (single-marker ambiguity)
        self.held = None                  # last pose published in the table frame
        self.last_res, self.last_frame, self.last_seen = None, "", 0.0
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(CameraInfo, info_topic, self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, image_topic, self.on_image, qos_profile_sensor_data)
        self.pub_pose = self.create_publisher(PoseStamped, "~/box_pose", 10)
        self.pub_opening = self.create_publisher(PolygonStamped, "~/opening", 10)
        self.pub_outer = self.create_publisher(PolygonStamped, "~/outer", 10)
        self.pub_debug = self.create_publisher(Image, "~/debug_image", qos_profile_sensor_data) \
            if self.publish_debug else None
        self.pub_diag = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.create_timer(1.0, self.publish_diagnostics)
        self.get_logger().info(
            f"box from rim markers {sorted(self.box.markers)} on {image_topic}; "
            f"needs {self.min_markers} of them in view")

    # ------------------------------------------------------------------ callbacks

    def on_info(self, msg: CameraInfo) -> None:
        try:
            self.intr = intrinsics_from_camera_info(msg)
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=10.0)

    def table_T_camera(self, cam_frame: str, stamp):
        if not self.table_frame or not cam_frame:
            return None
        try:
            tf = self.tf_buffer.lookup_transform(self.table_frame, cam_frame, Time.from_msg(stamp),
                                                 timeout=Duration(seconds=0.05))
            return transform_to_matrix(tf.transform)
        except TransformException:
            pass
        if self.tf_fallback_latest:
            try:
                return transform_to_matrix(self.tf_buffer.lookup_transform(self.table_frame, cam_frame, Time()).transform)
            except TransformException:
                pass
        return None

    def on_image(self, msg: Image) -> None:
        if self.intr is None:
            self.get_logger().warn("waiting for camera_info", throttle_duration_sec=5.0)
            return
        if (msg.width, msg.height) != (self.intr.width, self.intr.height):
            self.get_logger().error(f"image is {msg.width}x{msg.height} but camera_info is for "
                                    f"{self.intr.width}x{self.intr.height}", throttle_duration_sec=5.0)
            return
        try:
            frame = image_to_bgr(msg)
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=10.0)
            return
        det = detect(self.detector, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        res = boxlib.solve_box(det, self.box, self.intr, self.prev, self.min_markers)
        if res is not None and res.rms_px > self.max_rms:
            self.get_logger().warn(f"rejected box pose: reprojection {res.rms_px:.2f}px > {self.max_rms}px "
                                   f"(markers {res.used})", throttle_duration_sec=2.0)
            res = None

        cam_frame = self.camera_frame or msg.header.frame_id
        stamp = msg.header.stamp if self.use_image_stamp else self.get_clock().now().to_msg()
        T, frame_id = None, cam_frame
        if res is not None:
            T = res.T_cam_obj
            T_table_cam = self.table_T_camera(cam_frame, msg.header.stamp)
            if T_table_cam is not None:
                T, frame_id = T_table_cam @ T, self.table_frame
                tilt = boxlib.tilt_deg(T)
                if tilt > self.max_tilt:
                    self.get_logger().warn(f"rejected box pose: tilted {tilt:.0f} deg in {self.table_frame} "
                                           f"(markers {res.used})", throttle_duration_sec=2.0)
                    res, T = None, None
                elif self.level:
                    T = boxlib.level(T)
        if res is not None:
            self.prev, self.last_seen = res.T_cam_obj, time.time()
            if frame_id == self.table_frame:
                self.held = T
        elif self.hold_last and self.held is not None:
            T, frame_id = self.held, self.table_frame
        self.last_res, self.last_frame = res, frame_id

        if T is not None:
            self.publish(T, frame_id, stamp)
        if self.pub_debug is not None:
            self.pub_debug.publish(bgr_to_image(self.draw(frame, det, res), msg.header))

    # ------------------------------------------------------------------ outputs

    def publish(self, T: np.ndarray, frame_id: str, stamp) -> None:
        out = PoseStamped()
        out.header.stamp, out.header.frame_id = stamp, frame_id
        out.pose = matrix_to_pose(T)
        self.pub_pose.publish(out)
        for pub, pts in ((self.pub_opening, boxlib.opening_corners(self.box)),
                         (self.pub_outer, boxlib.outer_corners(self.box))):
            poly = PolygonStamped()
            poly.header = out.header
            poly.polygon.points = [Point32(x=float(q[0]), y=float(q[1]), z=float(q[2]))
                                   for q in boxlib.transform_points(T, pts)]
            pub.publish(poly)

    def publish_diagnostics(self) -> None:
        st = DiagnosticStatus(name="box_markers", hardware_id=self.camera_frame or "camera")
        res = self.last_res
        vals = {"seconds_since_box_seen": f"{time.time() - self.last_seen:.1f}" if self.last_seen else "never"}
        if self.intr is None:
            st.level, st.message = DiagnosticStatus.WARN, "no camera_info yet"
        elif res is None:
            st.level = DiagnosticStatus.WARN
            st.message = f"fewer than {self.min_markers} rim markers visible"
        else:
            vals.update({"markers_seen": ", ".join(self.box.names[i] for i in res.used),
                         "reprojection_px": f"{res.rms_px:.2f}", "frame": self.last_frame})
            vals.update({f"reprojection_px/{self.box.names[i]}": f"{e:.2f}" for i, e in res.per_marker_px.items()})
            if self.last_frame != self.table_frame:
                st.level, st.message = DiagnosticStatus.WARN, f"no TF {self.table_frame} -> camera: pose in the camera frame"
            else:
                st.level, st.message = DiagnosticStatus.OK, f"{len(res.used)} rim markers"
        st.values = [KeyValue(key=k, value=v) for k, v in vals.items()]
        arr = DiagnosticArray()
        arr.header.stamp = self.get_clock().now().to_msg()
        arr.status = [st]
        self.pub_diag.publish(arr)

    def draw(self, frame: np.ndarray, det, res) -> np.ndarray:
        view = frame.copy()
        if det.corners:
            ids = np.array(list(det.corners), np.int32).reshape(-1, 1)
            cv2.aruco.drawDetectedMarkers(view, [c.reshape(1, 4, 2).astype(np.float32) for c in det.corners.values()], ids)
        if res is not None:
            rvec, tvec = rvec_tvec(res.T_cam_obj)
            for pts, color in ((boxlib.opening_corners(self.box), (0, 255, 255)),
                               (boxlib.outer_corners(self.box), (80, 220, 80))):
                px = cv2.projectPoints(pts, rvec, tvec, self.intr.K, self.intr.dist)[0].reshape(-1, 2)
                cv2.polylines(view, [np.round(px).astype(np.int32)], True, color, 2, cv2.LINE_AA)
        text = f"box: {len(res.used)} markers, {res.rms_px:.2f}px" if res else "box: not enough rim markers"
        cv2.putText(view, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(view, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        return view


def main() -> None:
    rclpy.init()
    node = BoxMarkerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
