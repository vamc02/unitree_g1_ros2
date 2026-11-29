"""Object detection on a camera image -> 2D detections + box and batt poses.

The model is in detector.py: two fine-tuned YOLO26s-seg networks, "batt" (the wool batt) and "slot" (the
opening of the timber box); the 3D step is in pose3d.py. This file is the ROS side only.

Subscribes
    <image_topic>        sensor_msgs/Image        default /tripod_camera/image_raw; head camera /camera/color/image_raw
    <camera_info_topic>  sensor_msgs/CameraInfo   default: <image_topic's namespace>/camera_info. Needed for poses.
    TF                   <table_frame> -> the image's frame_id (optical frame)
Publishes
    ~/detections   vision_msgs/Detection2DArray   header = the image's header; bbox in pixels, class_id + score
    ~/details      std_msgs/String (JSON)         per detection: polygon, obb, filled, box3d; plus box_pose / batt_pose
    ~/box_pose     geometry_msgs/PoseStamped      short box: origin = centre of the frame top (top of the timber
                                                  walls), z up out of the box, x / y along its edges
    ~/batt_pose    geometry_msgs/PoseStamped      batt: origin = its centre, z up, x / y along its edges
    ~/debug_image  sensor_msgs/Image              only if publish_debug_image
Pose frames: header.frame_id = table_frame if TF table_frame -> camera is available (at the image stamp, else the
latest if tf_fallback_latest), otherwise the camera's optical frame. header.stamp = the image's stamp.
In the table frame the pose is levelled (pure yaw); x is the box / batt edge closest to the table's +x.
In the camera frame x is the edge closest to the image's +x. The 90 deg choice of edge is arbitrary: both
objects are nearly square (see README).

Parameters: see README.md (image_topic, camera_info_topic, model_path, classes, confidence, confidences, device,
max_rate, publish_debug_image, publish_poses, table_frame, tf_fallback_latest, crop_pass, max_reproj_rel,
batt_min_iou, max_tilt_deg, box_pose_topic, box_pose_max_age).
box_pose_topic (default '' = off): take the box pose from this PoseStamped topic (the rim stickers:
/box_markers/box_pose) instead of the slot mask; ~/box_pose then repeats that pose. The batt is fitted in 3D
when it lies on, in or beside the box; ~/details says which (batt_pose.where).
"""

from __future__ import annotations

import json
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from . import pose3d
from .detector import Box, Detector, draw, pose_dict, to_dict  # noqa: F401  (Box re-exported: the interface type)


def image_to_bgr(msg: Image) -> np.ndarray:
    ch = {"bgr8": 3, "rgb8": 3, "mono8": 1}.get(msg.encoding)
    if ch is None:
        raise ValueError(f"unsupported encoding {msg.encoding!r}")
    a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * ch]
    a = a.reshape(msg.height, msg.width, ch) if ch > 1 else a.reshape(msg.height, msg.width)
    if msg.encoding == "rgb8":
        return cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    if msg.encoding == "mono8":
        return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    return a.copy()


def transform_to_T(tf) -> np.ndarray:
    """geometry_msgs/TransformStamped -> 4x4 (maps child coordinates into the header frame)."""
    q, t = tf.transform.rotation, tf.transform.translation
    return pose3d.T_from(pose3d.quat_to_R(q.x, q.y, q.z, q.w), (t.x, t.y, t.z))


def to_pose_msg(T: np.ndarray, header) -> PoseStamped:
    m = PoseStamped(header=header)
    m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in T[:3, 3])
    q = pose3d.quat_xyzw(T[:3, :3])
    m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = q
    return m


def express(T_cam_obj: np.ndarray, T_ref_cam: np.ndarray | None) -> tuple[np.ndarray, dict]:
    """Object pose in the reference frame (levelled, canonical yaw), or in the camera frame if no TF."""
    if T_ref_cam is None:
        return T_cam_obj, {}
    T = T_ref_cam @ T_cam_obj
    tilt = pose3d.tilt_deg(T[:3, :3])
    T = pose3d.canonical_yaw(pose3d.level(T), ref_x=(1.0, 0.0, 0.0))
    return T, {"tilt_deg": round(tilt, 2)}


class ObjectDetectorNode(Node):
    def __init__(self) -> None:
        super().__init__("object_detector")
        p = self.declare_parameter
        image_topic = p("image_topic", "/tripod_camera/image_raw").value
        info_topic = p("camera_info_topic", "").value or image_topic.rsplit("/", 1)[0] + "/camera_info"
        self.min_period = 1.0 / p("max_rate", 5.0).value
        self.publish_debug = p("publish_debug_image", False).value
        self.publish_poses = p("publish_poses", True).value
        self.table_frame = p("table_frame", "table").value
        self.tf_fallback_latest = p("tf_fallback_latest", True).value
        self.max_tilt_deg = p("max_tilt_deg", 15.0).value
        classes = list(p("classes", ["batt", "slot"]).value)
        confidence = p("confidence", 0.4).value
        per_class = list(p("confidences", [0.4, 0.5]).value)
        if len(per_class) != len(classes):
            self.get_logger().warn(f"confidences has {len(per_class)} entries for {len(classes)} classes: "
                                   f"using confidence={confidence} for all")
            per_class = [confidence] * len(classes)
        self.detector = Detector(p("model_path", "/config/models").value, classes, confidence,
                                 p("device", "cuda:0").value, self.get_logger(), dict(zip(classes, per_class)),
                                 pose=self.publish_poses and {"batt", "slot"} <= set(classes),
                                 crop=p("crop_pass", False).value,
                                 batt_min_iou=p("batt_min_iou", 0.5).value,
                                 max_reproj_rel=p("max_reproj_rel", 0.035).value)
        self.K = self.D = None
        # Box pose from elsewhere (g1_localization box_markers: /box_markers/box_pose) instead of the slot mask.
        # '' = off. Used while it is younger than box_pose_max_age; given in the image's frame or in table_frame.
        self.ext_topic = p("box_pose_topic", "").value
        self.ext_max_age = p("box_pose_max_age", 1.0).value
        self.ext = None                                  # (PoseStamped, time.monotonic())
        if self.ext_topic:
            self.create_subscription(PoseStamped, self.ext_topic, self.on_box_pose, 10)
        self.create_subscription(CameraInfo, info_topic, self.on_info, qos_profile_sensor_data)
        # image_compressed: take JPEG frames from <image_topic>/compressed (sensor_msgs/CompressedImage)
        # instead of raw ones. A raw 1080p frame is 6 MB; across the robot network (about 100 Mbit/s were
        # measured) such frames never arrive whole.
        if p("image_compressed", False).value:
            image_topic = image_topic.rstrip("/") + "/compressed"
            self.create_subscription(CompressedImage, image_topic, self.on_compressed, qos_profile_sensor_data)
        else:
            self.create_subscription(Image, image_topic, self.on_image, qos_profile_sensor_data)
        self.pub = self.create_publisher(Detection2DArray, "~/detections", 10)
        self.pub_details = self.create_publisher(String, "~/details", 10)
        self.pub_box = self.create_publisher(PoseStamped, "~/box_pose", 10)
        self.pub_batt = self.create_publisher(PoseStamped, "~/batt_pose", 10)
        self.pub_debug = self.create_publisher(Image, "~/debug_image", qos_profile_sensor_data) \
            if self.publish_debug else None
        self.tf_buffer = None
        if self.publish_poses:
            from tf2_ros import Buffer, TransformListener
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
        self.last = 0.0
        self.warned_info = False
        self.n_images = 0
        self.get_logger().info(f"detecting on {image_topic} (intrinsics from {info_topic})")

    def on_info(self, msg: CameraInfo) -> None:
        if msg.k[0] > 0:
            self.K = np.array(msg.k, float).reshape(3, 3)
            self.D = np.array(msg.d, float) if len(msg.d) else None

    def on_box_pose(self, msg: PoseStamped) -> None:
        self.ext = (msg, time.monotonic())

    def external_box(self, cam_frame: str, stamp) -> np.ndarray | None:
        """The external box pose in the camera frame, or None (off, stale, or no TF for its frame)."""
        if self.ext is None or time.monotonic() - self.ext[1] > self.ext_max_age:
            return None
        m = self.ext[0]
        q, t = m.pose.orientation, m.pose.position
        T = pose3d.T_from(pose3d.quat_to_R(q.x, q.y, q.z, q.w), (t.x, t.y, t.z))
        if m.header.frame_id == cam_frame:
            return T
        if m.header.frame_id == self.table_frame:
            T_table_cam, _ = self.lookup_table_cam(cam_frame, stamp)
            if T_table_cam is not None:
                return np.linalg.inv(T_table_cam) @ T
        return None

    def lookup_table_cam(self, cam_frame: str, stamp) -> tuple[np.ndarray | None, str]:
        if self.tf_buffer is None or not cam_frame:
            return None, "none"
        from tf2_ros import TransformException
        try:
            tf = self.tf_buffer.lookup_transform(self.table_frame, cam_frame, Time.from_msg(stamp),
                                                 timeout=Duration(seconds=0.05))
            return transform_to_T(tf), "image"
        except TransformException:
            pass
        if self.tf_fallback_latest:
            try:
                return transform_to_T(self.tf_buffer.lookup_transform(self.table_frame, cam_frame, Time())), "latest"
            except TransformException:
                pass
        return None, "none"

    def on_compressed(self, msg: CompressedImage) -> None:
        if time.monotonic() - self.last < self.min_period:      # do not decode frames that would be skipped
            return
        bgr = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            self.get_logger().warn(f"could not decode a {msg.format!r} frame", throttle_duration_sec=5.0)
            return
        self.on_image(Image(header=msg.header, height=bgr.shape[0], width=bgr.shape[1], encoding="bgr8",
                            step=bgr.shape[1] * 3, data=bgr.tobytes()))

    def on_image(self, msg: Image) -> None:
        now = time.monotonic()
        if now - self.last < self.min_period:
            return
        self.last = now
        if self.n_images == 0:
            self.get_logger().info(f"first image: {msg.width}x{msg.height} {msg.encoding}, frame {msg.header.frame_id!r}")
        self.n_images += 1
        bgr = image_to_bgr(msg)
        if self.detector.pose and self.K is None and not self.warned_info:
            self.get_logger().warn("no camera_info yet: no box / batt poses until it arrives")
            self.warned_info = True
        res = self.detector.run(bgr, self.K, self.D, T_cam_box=self.external_box(msg.header.frame_id, msg.header.stamp)) \
            if self.K is not None else None
        boxes = res.boxes if res is not None else self.detector.detect(bgr)
        out = Detection2DArray(header=msg.header)
        for b in boxes:
            x1, y1, x2, y2 = b.xyxy
            d = Detection2D(header=msg.header)
            d.bbox.center.position.x, d.bbox.center.position.y = (x1 + x2) / 2, (y1 + y2) / 2
            d.bbox.size_x, d.bbox.size_y = x2 - x1, y2 - y1
            h = ObjectHypothesisWithPose()
            h.hypothesis.class_id, h.hypothesis.score = b.class_id, b.score
            d.results.append(h)
            out.detections.append(d)
        self.pub.publish(out)
        details = {"stamp": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, "frame_id": msg.header.frame_id,
                   "detections": [to_dict(b) for b in boxes]}
        if res is not None and (res.box is not None or res.batt is not None):
            T_ref_cam, tf_time = self.lookup_table_cam(msg.header.frame_id, msg.header.stamp)
            header = PoseStamped().header
            header.stamp = msg.header.stamp
            header.frame_id = self.table_frame if T_ref_cam is not None else msg.header.frame_id
            details.update(pose_frame=header.frame_id, tf_time=tf_time, crop=res.crop)
            for name, T_cam, pub, extra in (
                    ("box", res.box and res.box["T_cam_box"], self.pub_box,
                     res.box and {"reproj_px": res.box["reproj_px"], "reproj_rel": res.box["reproj_rel"]}),
                    ("batt", res.batt and res.batt["T_cam_batt"], self.pub_batt,
                     res.batt and {"silhouette_iou": round(res.batt["iou"], 3),
                                   "in_box": {k: round(res.batt[k], 4) for k in ("x", "y", "zc", "yaw_deg")},
                                   "where": res.batt["where"]})):
                if T_cam is None:
                    continue
                T, info = express(T_cam, T_ref_cam)
                # the batt is fitted in the box frame, so it has the box's tilt: a box pose more than
                # max_tilt_deg off level in the table is a bad fit (or a bad TF) and neither is published
                ok = info.get("tilt_deg", 0.0) <= self.max_tilt_deg
                details[f"{name}_pose"] = {**pose_dict(T), **info, **extra, "published": ok,
                                           "camera": pose_dict(T_cam)}
                if ok:
                    pub.publish(to_pose_msg(T, header))
        self.pub_details.publish(String(data=json.dumps(details)))
        if self.pub_debug is not None:
            view = draw(bgr, boxes, res)
            dbg = Image(header=msg.header, height=view.shape[0], width=view.shape[1], encoding="bgr8",
                        step=view.shape[1] * 3, data=view.tobytes())
            self.pub_debug.publish(dbg)


def main() -> None:
    rclpy.init()
    node = ObjectDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
