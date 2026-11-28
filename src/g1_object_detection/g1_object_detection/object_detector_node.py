"""Object detection on a camera image -> vision_msgs/Detection2DArray.

PLACEHOLDER: the ROS side (topics, messages, parameters) is done; the model is not. Put the YOLO26 code in
`Detector.detect()` (or replace this file, keeping the interface below so the rest of the pipeline and the
later pose/planning nodes don't change).

Subscribes
    <image_topic>      sensor_msgs/Image   default /tripod_camera/image_raw; the head camera is
                                           /camera/color/image_raw
Publishes
    ~/detections       vision_msgs/Detection2DArray
                       header = the image's header (frame_id = the camera's optical frame, so a later node can
                       turn a detection into a 3D pose with TF: table -> tripod/head camera is already in TF)
                       per detection: bbox (centre x/y + size, pixels), results[0].hypothesis.class_id / score
    ~/debug_image      sensor_msgs/Image   boxes drawn on the image (only if publish_debug_image)
Parameters
    model_path, confidence, classes (text prompts for open-vocabulary models, e.g. ["wool insulation"]),
    device ("cuda:0" / "cpu"), max_rate (Hz; frames arriving faster are skipped)
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose


@dataclass
class Box:
    class_id: str
    score: float
    xyxy: tuple[float, float, float, float]          # pixels
    mask: np.ndarray | None = None                   # optional HxW bool (segmentation models)


class Detector:
    """Replace the body of detect() with the YOLO26 model."""

    def __init__(self, model_path: str, classes: list[str], confidence: float, device: str, logger) -> None:
        self.confidence = confidence
        self.logger = logger
        logger.warn("object detector is a PLACEHOLDER: publishing empty detections until the model is added")
        # e.g.
        #   from ultralytics import YOLO
        #   self.model = YOLO(model_path)
        #   self.model.to(device)

    def detect(self, bgr: np.ndarray) -> list[Box]:
        # e.g.
        #   r = self.model.predict(bgr, conf=self.confidence, verbose=False)[0]
        #   return [Box(r.names[int(c)], float(s), tuple(b)) for c, s, b in
        #           zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]
        return []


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
        self.detector = Detector(p("model_path", "yolo26n.pt").value, list(p("classes", ["object"]).value),
                                 p("confidence", 0.4).value, p("device", "cuda:0").value, self.get_logger())
        self.create_subscription(Image, image_topic, self.on_image, qos_profile_sensor_data)
        self.pub = self.create_publisher(Detection2DArray, "~/detections", 10)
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
        if self.pub_debug is not None:
            view = bgr.copy()
            for b in boxes:
                x1, y1, x2, y2 = (int(v) for v in b.xyxy)
                cv2.rectangle(view, (x1, y1), (x2, y2), (255, 220, 25), 3)
                cv2.putText(view, f"{b.class_id} {b.score:.2f}", (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 220, 25), 2, cv2.LINE_AA)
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
