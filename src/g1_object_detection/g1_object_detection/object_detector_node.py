"""Object detection on a camera image -> vision_msgs/Detection2DArray.

The model is in detector.py: two fine-tuned YOLO26s-seg networks, "batt" (the wool batt) and "slot" (the
opening of the timber box). This file is the ROS side only.

Subscribes
    <image_topic>      sensor_msgs/Image   default /tripod_camera/image_raw; the head camera is
                                           /camera/color/image_raw
Publishes
    ~/detections       vision_msgs/Detection2DArray
                       header = the image's header (frame_id = the camera's optical frame, so a later node can
                       turn a detection into a 3D pose with TF: table -> tripod/head camera is already in TF)
                       per detection: bbox (centre x/y + size, pixels, axis-aligned),
                       results[0].hypothesis.class_id ("batt" / "slot") and .score
    ~/details          std_msgs/String, JSON, same order as ~/detections:
                       {"stamp": sec, "frame_id": ..., "detections": [{"class", "score", "xyxy", "polygon",
                       "obb": {"center", "length", "width", "angle_deg", "grasp_deg", "axis", "corners"},
                       "filled" (slots only: share of the opening covered by a batt, 0-1)}]}
    ~/debug_image      sensor_msgs/Image   masks, corners and labels drawn on the image (only if
                                           publish_debug_image)
Parameters
    model_path   folder with <class>.pt per entry of `classes` (batt.pt, slot.pt), or a single .pt file
    classes      which models of that folder to run, e.g. ["batt", "slot"]
    confidence   threshold for every class; confidences = one threshold per entry of `classes` (overrides it)
    device       "cuda:0" / "cpu"
    max_rate     Hz; frames arriving faster are skipped
"""

from __future__ import annotations

import json
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from .detector import Box, Detector, draw, to_dict  # noqa: F401  (Box re-exported: it is the interface type)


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


class ObjectDetectorNode(Node):
    def __init__(self) -> None:
        super().__init__("object_detector")
        p = self.declare_parameter
        image_topic = p("image_topic", "/tripod_camera/image_raw").value
        self.min_period = 1.0 / p("max_rate", 5.0).value
        self.publish_debug = p("publish_debug_image", False).value
        classes = list(p("classes", ["batt", "slot"]).value)
        confidence = p("confidence", 0.4).value
        per_class = list(p("confidences", [0.4, 0.5]).value)
        if len(per_class) != len(classes):
            self.get_logger().warn(f"confidences has {len(per_class)} entries for {len(classes)} classes: "
                                   f"using confidence={confidence} for all")
            per_class = [confidence] * len(classes)
        self.detector = Detector(p("model_path", "/config/models").value, classes, confidence,
                                 p("device", "cuda:0").value, self.get_logger(), dict(zip(classes, per_class)))
        self.create_subscription(Image, image_topic, self.on_image, qos_profile_sensor_data)
        self.pub = self.create_publisher(Detection2DArray, "~/detections", 10)
        self.pub_details = self.create_publisher(String, "~/details", 10)
        self.pub_debug = self.create_publisher(Image, "~/debug_image", qos_profile_sensor_data) \
            if self.publish_debug else None
        self.last = 0.0
        self.get_logger().info(f"detecting on {image_topic}")

    def on_image(self, msg: Image) -> None:
        now = time.monotonic()
        if now - self.last < self.min_period:
            return
        self.last = now
        bgr = image_to_bgr(msg)
        boxes = self.detector.detect(bgr)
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
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.pub_details.publish(String(data=json.dumps(
            {"stamp": stamp, "frame_id": msg.header.frame_id, "detections": [to_dict(b) for b in boxes]})))
        if self.pub_debug is not None:
            view = draw(bgr, boxes)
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
