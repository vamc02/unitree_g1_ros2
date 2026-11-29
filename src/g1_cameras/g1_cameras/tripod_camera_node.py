"""Tripod USB webcam (V4L2) -> sensor_msgs/Image + CameraInfo.

The camera is read as fast as it delivers (so the newest frame is always fresh) and published at `fps`.
Autofocus is switched off: a focus change changes the intrinsics measured in the calibration file.

Publishes (relative names, so a namespace like /tripod_camera applies):
    image_raw     sensor_msgs/Image       bgr8, full resolution
    camera_info   sensor_msgs/CameraInfo  from intrinsics_file (ROS camera_info YAML, e.g. workcell_markers'
                                          intrinsics.yaml); must match width x height

The camera is `device_name` when set (the V4L2 name, e.g. "Lenovo 500 RGB Camera"), so it is the same
camera on every computer and in every USB port; otherwise `device` (a path or an index).
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

V4L2_SYSFS = Path("/sys/class/video4linux")


def find_camera(name: str) -> str:
    """The /dev/videoN of the camera whose V4L2 name contains `name` (case-insensitive).

    A UVC webcam registers several nodes under one name: each video interface gets a capture node
    (index 0) and a metadata node (index 1). The Lenovo 500 has two video interfaces, colour (USB
    interface 0, MJPG/YUYV) and infrared (interface 2, GREY), and udev gives both the same
    /dev/v4l/by-id link, which then points at whichever came last — the infrared one. So the
    capture node of the lowest-numbered USB interface is taken, which is the colour stream.
    """
    found = []
    for node in V4L2_SYSFS.glob("video*"):
        try:
            if name.lower() not in (node / "name").read_text().lower():
                continue
            if (node / "index").read_text().strip() != "0":
                continue
            interface = (node / "device" / "bInterfaceNumber").read_text().strip()
        except OSError:
            continue
        found.append((int(interface, 16), int(node.name.removeprefix("video")), f"/dev/{node.name}"))
    if not found:
        names = sorted({(n / "name").read_text().strip() for n in V4L2_SYSFS.glob("video*")})
        raise RuntimeError(f"no camera named {name!r}; connected: {names or 'none'}")
    return min(found)[2]


def load_camera_info(path: str, frame_id: str) -> CameraInfo:
    d = yaml.safe_load(Path(path).read_text())
    m = CameraInfo()
    m.header.frame_id = frame_id
    m.width, m.height = int(d["image_width"]), int(d["image_height"])
    m.distortion_model = d.get("distortion_model", "plumb_bob")
    m.k = [float(v) for v in d["camera_matrix"]["data"]]
    m.d = [float(v) for v in d["distortion_coefficients"]["data"]]
    m.r = [float(v) for v in d.get("rectification_matrix", {}).get("data", np.eye(3).ravel())]
    P = d.get("projection_matrix", {}).get("data")
    m.p = [float(v) for v in P] if P else [*m.k[0:3], 0.0, *m.k[3:6], 0.0, *m.k[6:9], 0.0]
    return m


class TripodCamera(Node):
    def __init__(self) -> None:
        super().__init__("tripod_camera")
        p = self.declare_parameter
        device = p("device", "/dev/video0").value
        device_name = p("device_name", "").value
        if device_name:
            device = find_camera(device_name)
            self.get_logger().info(f"camera {device_name!r} is {device}")
        self.width, self.height = p("width", 1920).value, p("height", 1080).value
        fps = p("fps", 10.0).value
        self.frame_id = p("frame_id", "tripod_camera_optical_frame").value
        intrinsics = p("intrinsics_file", "").value
        autofocus_off = p("autofocus_off", True).value
        focus = p("focus", -1).value                      # fixed focus value; -1 = leave as is
        # Exposure and white balance do not change the intrinsics, so they may adapt to the light.
        # UVC has no automatic brightness: auto exposure (aperture priority) is what keeps the image bright.
        auto_exposure = p("auto_exposure", True).value
        auto_white_balance = p("auto_white_balance", True).value

        self.info = None
        if intrinsics:
            self.info = load_camera_info(intrinsics, self.frame_id)
            if (self.info.width, self.info.height) != (self.width, self.height):
                raise ValueError(f"{intrinsics} is for {self.info.width}x{self.info.height}, "
                                 f"camera set to {self.width}x{self.height}")
        else:
            self.get_logger().warn("no intrinsics_file: publishing images without camera_info "
                                   "(the ArUco node needs it)")

        dev = int(device) if str(device).isdigit() else device
        self.cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # needed for 1080p at 30 fps
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if autofocus_off:
            self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        if focus >= 0:
            self.cap.set(cv2.CAP_PROP_FOCUS, focus)
        # V4L2 auto_exposure menu: 3 = aperture priority (auto), 1 = manual
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3 if auto_exposure else 1)
        self.cap.set(cv2.CAP_PROP_AUTO_WB, 1 if auto_white_balance else 0)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {device} (wrong device, not passed into the container, "
                               f"or another program uses it?)")
        w, h = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (w, h) != (self.width, self.height):
            raise RuntimeError(f"camera gives {w}x{h}, asked for {self.width}x{self.height}")

        self.pub_img = self.create_publisher(Image, "image_raw", qos_profile_sensor_data)
        self.pub_info = self.create_publisher(CameraInfo, "camera_info", qos_profile_sensor_data)
        self.lock = threading.Lock()
        self.frame, self.seq, self.sent_seq = None, 0, 0
        self.running = True
        self.grabber = threading.Thread(target=self.grab, daemon=True)
        self.grabber.start()
        self.create_timer(1.0 / fps, self.publish)
        self.get_logger().info(f"{device}: {w}x{h}, publishing at {fps:.1f} Hz as {self.frame_id}; "
                               f"auto_exposure={self.cap.get(cv2.CAP_PROP_AUTO_EXPOSURE):.0f} (3 = auto), "
                               f"auto_white_balance={self.cap.get(cv2.CAP_PROP_AUTO_WB):.0f}")

    def grab(self) -> None:
        fails = 0
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                fails += 1
                if fails % 50 == 1:
                    self.get_logger().warn("camera read failed")
                time.sleep(0.02)
                continue
            fails = 0
            with self.lock:
                self.frame, self.seq = f, self.seq + 1

    def publish(self) -> None:
        with self.lock:
            if self.frame is None or self.seq == self.sent_seq:
                return
            f, self.sent_seq = self.frame, self.seq
        stamp = self.get_clock().now().to_msg()
        m = Image()
        m.header.stamp, m.header.frame_id = stamp, self.frame_id
        m.height, m.width = f.shape[:2]
        m.encoding, m.step = "bgr8", f.shape[1] * 3
        m.data = f.tobytes()
        if self.info is not None:
            self.info.header.stamp = stamp
            self.pub_info.publish(self.info)
        self.pub_img.publish(m)

    def destroy_node(self) -> None:
        self.running = False
        self.grabber.join(timeout=1.0)
        self.cap.release()
        super().destroy_node()


def main() -> None:
    rclpy.init()
    node = TripodCamera()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
