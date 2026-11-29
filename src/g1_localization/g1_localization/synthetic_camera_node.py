"""Desk test without the robot: render the table markers as the head camera would see them.

You give the torso pose in the table frame; the node looks up torso_link -> head camera in TF (the same URDF
chain the localizer uses), renders every layout.yaml marker into a 1280x720 image and publishes it with a
matching camera_info. The localizer's ~/robot_pose must then come out equal to `torso_in_table`.

    ros2 run g1_localization synthetic_camera --ros-args -p layout_file:=/config/layout.yaml
    ros2 param set /synthetic_camera torso_in_table "[1.0, 2.25, -0.05, -90.0]"    # x y z (m) yaw (deg)

Publishes <image_topic> and <camera_info_topic> (defaults: the RealSense driver's colour topics).
Subscribes ~/set_torso_pose (geometry_msgs/PoseStamped, table frame): sets `torso_in_table` from a topic, so
a simulated robot can move the camera (g1_navigation sim_robot_node, closed-loop walking desk test).
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformException, TransformListener

from .conversions import bgr_to_image, transform_to_matrix
from .markers.common import R_from_rpy_deg, T_from, aruco_dict, inv, rvec_tvec
from .markers.layout import load_layout

SS = 2      # render at 2x and downsample -> anti-aliased marker edges


class SyntheticCamera(Node):
    def __init__(self) -> None:
        super().__init__("synthetic_camera")
        p = self.declare_parameter
        self.lay = load_layout(p("layout_file", "").value)
        self.camera_frame = p("camera_frame", "head_camera_color_optical_frame").value
        self.torso_frame = p("torso_frame", "torso_link").value
        p("torso_in_table", [1.05, self.lay.table_depth + 0.30, -0.05, -85.0])
        self.W, self.H = p("width", 1280).value, p("height", 720).value
        f = p("focal_px", 920.0).value
        self.noise = p("noise", 2.0).value
        self.K = np.array([[f, 0, self.W / 2], [0, f, self.H / 2], [0, 0, 1]])
        self.pub_img = self.create_publisher(Image, p("image_topic", "/camera/color/image_raw").value,
                                             qos_profile_sensor_data)
        self.pub_info = self.create_publisher(CameraInfo, p("camera_info_topic", "/camera/color/camera_info").value,
                                              qos_profile_sensor_data)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.rng = np.random.default_rng(0)
        self.tex = {mid: self.marker_tex(mid) for mid in self.lay.table}
        self.create_subscription(PoseStamped, "~/set_torso_pose", self.on_set_pose, 10)
        self.create_timer(1.0 / p("rate", 3.0).value, self.tick)

    def on_set_pose(self, msg: PoseStamped) -> None:
        q, t = msg.pose.orientation, msg.pose.position
        yaw = math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        self.set_parameters([Parameter("torso_in_table", value=[float(t.x), float(t.y), float(t.z), yaw])])

    def marker_tex(self, mid: int, px: int = 30):
        d = aruco_dict(self.lay.dictionary)
        cells = d.markerSize + 2
        m = d.generateImageMarker(mid, cells * px)
        m = cv2.copyMakeBorder(m, px, px, px, px, cv2.BORDER_CONSTANT, value=255)   # white quiet zone
        return m, 1.0 / cells

    def tick(self) -> None:
        try:
            tf = self.tf_buffer.lookup_transform(self.torso_frame, self.camera_frame, Time())
        except TransformException as e:
            self.get_logger().warn(f"waiting for TF {self.torso_frame} -> {self.camera_frame}: {e}",
                                   throttle_duration_sec=5.0)
            return
        x, y, z, yaw = self.get_parameter("torso_in_table").value
        T_table_torso = T_from(R_from_rpy_deg(0, 0, yaw), [x, y, z])
        T_cam_table = inv(T_table_torso @ transform_to_matrix(tf.transform))
        img = self.render(T_cam_table)

        header = Header(stamp=self.get_clock().now().to_msg(), frame_id=self.camera_frame)
        m = bgr_to_image(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), header)
        info = CameraInfo()
        info.header = m.header
        info.width, info.height = self.W, self.H
        info.distortion_model = "plumb_bob"
        info.d = [0.0] * 5
        info.k = self.K.ravel().tolist()
        info.r = np.eye(3).ravel().tolist()
        info.p = np.hstack([self.K, np.zeros((3, 1))]).ravel().tolist()
        self.pub_info.publish(info)
        self.pub_img.publish(m)

    def render(self, T_cam_table: np.ndarray) -> np.ndarray:
        canvas = np.full((self.H * SS, self.W * SS), 110, np.uint8)
        K_ss = np.array([[self.K[0, 0] * SS, 0, self.K[0, 2] * SS + (SS - 1) / 2],
                         [0, self.K[1, 1] * SS, self.K[1, 2] * SS + (SS - 1) / 2], [0, 0, 1]])
        rvec, tvec = rvec_tvec(T_cam_table)
        for mid, c in self.lay.table.items():
            tex, f = self.tex[mid]
            ctr = c.mean(0)
            quad = ctr + (c - ctr) * (1 + 2 * f)
            cam = T_cam_table[:3, :3] @ quad.T + T_cam_table[:3, 3:4]
            if np.any(cam[2] < 0.05):
                continue
            normal_cam = T_cam_table[:3, :3] @ np.cross(quad[1] - quad[0], quad[3] - quad[0])
            if normal_cam @ cam[:, 0] < 0:
                continue                      # seen from the back: a real marker would be invisible
            dst = cv2.projectPoints(quad, rvec, tvec, K_ss, None)[0].reshape(4, 2).astype(np.float32)
            if np.any(np.abs(dst) > 1e5):
                continue
            h, w = tex.shape[:2]
            src = np.float32([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])
            Hm = cv2.getPerspectiveTransform(src, dst)
            size = (canvas.shape[1], canvas.shape[0])
            warped = cv2.warpPerspective(tex, Hm, size, flags=cv2.INTER_LINEAR)
            mask = cv2.warpPerspective(np.full_like(tex, 255), Hm, size)
            canvas[mask > 127] = warped[mask > 127]
        img = cv2.resize(canvas, (self.W, self.H), interpolation=cv2.INTER_AREA).astype(float)
        return np.clip(img + self.rng.normal(0, self.noise, img.shape), 0, 255).astype(np.uint8)


def main() -> None:
    rclpy.init()
    node = SyntheticCamera()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
