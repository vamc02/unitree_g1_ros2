#!/usr/bin/env python3
"""Republish a camera image as JPEG so it fits through the robot network.

    python3 /ws/tools/robot/image_compress.py                       # /tripod_camera/image_raw -> .../compressed
    python3 /ws/tools/robot/image_compress.py --rate 5 --quality 85 --topic /tripod_camera/image_raw

Run it on the computer that has the camera (the master laptop). A raw 1080p bgr8 frame is 6 MB; at 10 Hz that
is 60 MB/s, and about 15 MB/s is what reached the second laptop on 2026-11-29, so not one whole frame arrived.
A JPEG of the same frame is roughly 0.3-0.5 MB.

Subscribes  <topic>             sensor_msgs/Image (bgr8, rgb8 or mono8)
Publishes   <topic>/compressed  sensor_msgs/CompressedImage (format "jpeg"), same header, at most --rate Hz
The second laptop's object_detector reads it with image_compressed:=true (compose.slave.yaml, the default there).
Nobody on this computer should subscribe to the raw topic from another machine.
"""
import argparse
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image

CHANNELS = {"bgr8": 3, "rgb8": 3, "mono8": 1}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", default="/tripod_camera/image_raw")
    ap.add_argument("--rate", type=float, default=5.0, help="at most this many frames per second")
    ap.add_argument("--quality", type=int, default=85, help="JPEG quality 1-100")
    a = ap.parse_args()

    rclpy.init()
    node = Node("image_compress")
    pub = node.create_publisher(CompressedImage, a.topic.rstrip("/") + "/compressed", qos_profile_sensor_data)
    state = {"last": 0.0, "n": 0, "bytes": 0, "t0": time.monotonic()}

    def on_image(msg: Image) -> None:
        now = time.monotonic()
        if now - state["last"] < 1.0 / a.rate:
            return
        ch = CHANNELS.get(msg.encoding)
        if ch is None:
            node.get_logger().error(f"unsupported encoding {msg.encoding!r}", throttle_duration_sec=10.0)
            return
        state["last"] = now
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * ch]
        img = img.reshape(msg.height, msg.width, ch) if ch > 1 else img.reshape(msg.height, msg.width)
        if msg.encoding == "rgb8":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
        if not ok:
            return
        out = CompressedImage(header=msg.header, format="jpeg", data=buf.tobytes())
        pub.publish(out)
        state["n"] += 1
        state["bytes"] += len(out.data)
        if now - state["t0"] >= 10.0:
            node.get_logger().info(f"{state['n'] / (now - state['t0']):.1f} Hz, "
                                   f"{state['bytes'] / max(1, state['n']) / 1e3:.0f} kB per frame, "
                                   f"{state['bytes'] / (now - state['t0']) / 1e6:.2f} MB/s")
            state.update(n=0, bytes=0, t0=now)

    node.create_subscription(Image, a.topic, on_image, qos_profile_sensor_data)
    node.get_logger().info(f"{a.topic} -> {a.topic.rstrip('/')}/compressed, at most {a.rate} Hz, JPEG {a.quality}")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
