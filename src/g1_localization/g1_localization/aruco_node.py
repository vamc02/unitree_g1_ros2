"""ArUco table markers -> where this camera is in the table frame.

Run one instance per camera (the tripod webcam and the robot head camera). Each uses only the markers that
layout.yaml lists for it (`cameras: [tripod]` / `[head]`) and solves them together as one rigid board.

Subscribes
    <image_topic>         sensor_msgs/Image        (bgr8 / rgb8 / mono8 ...)
    <camera_info_topic>   sensor_msgs/CameraInfo   (intrinsics; the RealSense driver sends factory values)
Publishes
    ~/camera_pose         geometry_msgs/PoseWithCovarianceStamped   camera optical frame in the table frame
                          (header.frame_id = table_frame). Only when markers are seen (or held, see below).
    ~/debug_image         sensor_msgs/Image   detections + table outline (only if publish_debug_image)
    /diagnostics          markers seen, reprojection error, markers whose layout.yaml entry looks wrong
    TF table_frame -> camera_frame   only if broadcast_tf (the tripod: it is not part of the robot's tree).
                          Never for the head camera: the URDF already places it on the robot, and a second
                          parent would break the TF tree. The localizer node uses the head fixes instead.
Services
    ~/reset               std_srvs/Trigger    restart the pose average (after moving the tripod)
"""

from __future__ import annotations

import time

import cv2
import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster

from .conversions import bgr_to_image, image_to_bgr, intrinsics_from_camera_info, matrix_to_pose, matrix_to_transform
from .markers.common import inv, marker_detector, rvec_tvec
from .markers.layout import load_layout
from .markers.pose import StaticPoseFilter, detect, solve_table

BAD_MARKER_PX = 1.0     # per-marker reprojection error that means its layout.yaml entry is wrong (normal 0.1-0.5)


class ArucoNode(Node):
    def __init__(self) -> None:
        super().__init__("aruco_node")
        p = self.declare_parameter
        self.camera = p("camera", "tripod").value
        if self.camera not in ("tripod", "head"):
            raise ValueError("parameter 'camera' must be 'tripod' or 'head'")
        tripod = self.camera == "tripod"
        layout_file = p("layout_file", "").value
        image_topic = p("image_topic", "image_raw").value
        info_topic = p("camera_info_topic", "camera_info").value
        self.camera_frame = p("camera_frame", "").value           # '' -> the image's header.frame_id
        self.table_frame = p("table_frame", "table").value
        n_avg = p("average_frames", 90 if tripod else 1).value
        reset_after = p("reset_after", 20 if tripod else 3).value
        self.hold_last = p("hold_last_pose", tripod).value         # keep publishing when markers are hidden
        self.broadcast_tf = p("broadcast_tf", tripod).value
        self.publish_debug = p("publish_debug_image", False).value
        self.max_rms = p("max_reprojection_px", 2.0).value
        self.use_image_stamp = p("use_image_stamp", False).value   # False: robot and laptop clocks may differ
        self.pos_sigma = p("position_sigma_m", 0.005).value
        self.rot_sigma = np.radians(p("rotation_sigma_deg", 0.5).value)

        if not layout_file:
            raise ValueError("parameter 'layout_file' is required")
        full = load_layout(layout_file)
        self.lay = full.for_camera(self.camera)
        if not self.lay.table:
            raise ValueError(f"{layout_file} has no table markers with cameras: [{self.camera}]")
        if self.broadcast_tf and not tripod:
            self.get_logger().warn("broadcast_tf for the head camera gives its frame a second parent "
                                   "(the URDF already has one); the TF tree will be inconsistent")
        self.detector = marker_detector(self.lay.dictionary)
        self.filt = StaticPoseFilter(n=n_avg, reset_after=reset_after) if n_avg > 1 else None

        self.intr = None
        self.prev = None                  # last raw pose (resolves the single-marker ambiguity)
        self.T_cam_table = None           # last published (averaged) pose
        self.last_seen = 0.0
        self.last_tab = None
        self.n_frames, self.t_fps, self.fps = 0, time.time(), 0.0

        self.create_subscription(CameraInfo, info_topic, self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, image_topic, self.on_image, qos_profile_sensor_data)
        self.pub_pose = self.create_publisher(PoseWithCovarianceStamped, "~/camera_pose", 10)
        self.pub_debug = self.create_publisher(Image, "~/debug_image", qos_profile_sensor_data) \
            if self.publish_debug else None
        self.pub_diag = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.tf = TransformBroadcaster(self) if self.broadcast_tf else None
        self.create_service(Trigger, "~/reset", self.on_reset)
        self.create_timer(1.0, self.publish_diagnostics)
        self.get_logger().info(
            f"{self.camera}: markers {', '.join(self.lay.table_names[i] for i in sorted(self.lay.table))} "
            f"on {image_topic}; averaging {n_avg} frame(s)")

    # ------------------------------------------------------------------ callbacks

    def on_info(self, msg: CameraInfo) -> None:
        try:
            self.intr = intrinsics_from_camera_info(msg)
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=10.0)
        if not self.camera_frame and msg.header.frame_id:
            self.camera_frame = msg.header.frame_id

    def on_reset(self, _req, res):
        if self.filt:
            self.filt.reset()
        self.prev, self.T_cam_table = None, None
        res.success, res.message = True, "pose average restarted"
        return res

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
        self._count_fps()
        det = detect(self.detector, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        tab = solve_table(det, self.lay, self.intr, self.prev)
        if tab is not None and tab.rms_px > self.max_rms:
            self.get_logger().warn(f"rejected pose: reprojection {tab.rms_px:.2f}px > {self.max_rms}px "
                                   f"(markers {tab.used})", throttle_duration_sec=2.0)
            tab = None
        self.last_tab = tab

        if tab is not None:
            self.prev = tab.T_cam_obj
            self.last_seen = time.time()
            self.T_cam_table = self.filt.update(tab.T_cam_obj) if self.filt else tab.T_cam_obj
        elif not self.hold_last:
            self.T_cam_table = None

        stamp = msg.header.stamp if self.use_image_stamp else self.get_clock().now().to_msg()
        if self.T_cam_table is not None:
            self.publish_pose(self.T_cam_table, stamp, n_markers=len(tab.used) if tab else 0)
        if self.pub_debug is not None:
            self.pub_debug.publish(bgr_to_image(self.draw(frame, det, tab), msg.header))

    # ------------------------------------------------------------------ outputs

    def publish_pose(self, T_cam_table: np.ndarray, stamp, n_markers: int) -> None:
        T_table_cam = inv(T_cam_table)
        out = PoseWithCovarianceStamped()
        out.header.stamp = stamp
        out.header.frame_id = self.table_frame
        out.pose.pose = matrix_to_pose(T_table_cam)
        # Heuristic: fewer markers -> less certain; a held (unseen) pose gets a large covariance.
        k = 1.0 if n_markers >= 3 else (2.0 if n_markers == 2 else 4.0)
        if n_markers == 0:
            k = 20.0
        cov = np.zeros(36)
        cov[[0, 7, 14]] = (self.pos_sigma * k) ** 2
        cov[[21, 28, 35]] = (self.rot_sigma * k) ** 2
        out.pose.covariance = cov.tolist()
        self.pub_pose.publish(out)
        if self.tf is not None and self.camera_frame:
            t = TransformStamped()
            t.header.stamp = stamp
            t.header.frame_id = self.table_frame
            t.child_frame_id = self.camera_frame
            t.transform = matrix_to_transform(T_table_cam)
            self.tf.sendTransform(t)

    def publish_diagnostics(self) -> None:
        st = DiagnosticStatus(name=f"aruco/{self.camera}", hardware_id=self.camera_frame or self.camera)
        tab = self.last_tab
        vals = {"fps": f"{self.fps:.1f}",
                "seconds_since_markers_seen": f"{time.time() - self.last_seen:.1f}" if self.last_seen else "never"}
        if self.intr is None:
            st.level, st.message = DiagnosticStatus.WARN, "no camera_info yet"
        elif tab is None:
            st.level = DiagnosticStatus.WARN
            st.message = "no table marker visible" + (", holding last pose" if self.T_cam_table is not None else "")
        else:
            bad = {i: e for i, e in tab.per_marker_px.items() if e > BAD_MARKER_PX}
            vals.update({"markers_seen": ", ".join(self.lay.table_names[i] for i in tab.used),
                         "reprojection_px": f"{tab.rms_px:.2f}"})
            vals.update({f"reprojection_px/{self.lay.table_names[i]}": f"{e:.2f}" for i, e in tab.per_marker_px.items()})
            if bad:
                st.level = DiagnosticStatus.ERROR
                st.message = "check layout.yaml for " + ", ".join(self.lay.table_names[i] for i in bad)
            elif len(tab.used) == 1:
                st.level, st.message = DiagnosticStatus.WARN, "only one table marker -> less accurate"
            else:
                st.level, st.message = DiagnosticStatus.OK, f"{len(tab.used)} markers"
        if self.filt is not None:
            vals["frames_averaged"] = str(len(self.filt.buf))
        st.values = [KeyValue(key=k, value=v) for k, v in vals.items()]
        arr = DiagnosticArray()
        arr.header.stamp = self.get_clock().now().to_msg()
        arr.status = [st]
        self.pub_diag.publish(arr)

    def _count_fps(self) -> None:
        self.n_frames += 1
        now = time.time()
        if now - self.t_fps >= 2.0:
            self.fps, self.t_fps, self.n_frames = self.n_frames / (now - self.t_fps), now, 0

    # ------------------------------------------------------------------ debug overlay

    def draw(self, frame: np.ndarray, det, tab) -> np.ndarray:
        view = frame.copy()
        if det.corners:
            ids = np.array(list(det.corners), np.int32).reshape(-1, 1)
            cv2.aruco.drawDetectedMarkers(view, [c.reshape(1, 4, 2).astype(np.float32) for c in det.corners.values()], ids)
        T = self.T_cam_table
        if T is not None:
            W, D = self.lay.table_width, self.lay.table_depth
            rect = np.array([[0, 0, 0], [W, 0, 0], [W, D, 0], [0, D, 0], [0, 0, 0]], float)
            self._polyline(view, T, rect, (80, 220, 80), 2)
            self._polyline(view, T, np.array([[0, 0, 0], [0, D, 0]], float), (255, 0, 255), 3)   # left edge
            for c in self.lay.table.values():
                self._polyline(view, T, np.vstack([c, c[:1]]), (255, 220, 0), 1)
        text = (f"{self.camera}: " + (f"{len(tab.used)} markers, {tab.rms_px:.2f}px" if tab else "no table marker"))
        cv2.putText(view, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(view, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        return view

    def _polyline(self, img, T, pts, color, thick) -> None:
        dense = np.array([a + (b - a) * s for a, b in zip(pts[:-1], pts[1:]) for s in np.linspace(0, 1, 40)])
        z = (T[:3, :3] @ dense.T + T[:3, 3:4])[2]
        rvec, tvec = rvec_tvec(T)
        p = cv2.projectPoints(dense, rvec, tvec, self.intr.K, self.intr.dist)[0].reshape(-1, 2)
        h, w = img.shape[:2]
        ok = (z > 0.05) & (np.abs(p[:, 0]) < 4 * w) & (np.abs(p[:, 1]) < 4 * h)
        run = []
        for good, q in zip(list(ok) + [False], list(p) + [None]):
            if good:
                run.append(q)
            elif len(run) > 1:
                cv2.polylines(img, [np.round(run).astype(np.int32)], False, color, thick, cv2.LINE_AA)
                run = []
            else:
                run = []


def main() -> None:
    rclpy.init()
    node = ArucoNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
