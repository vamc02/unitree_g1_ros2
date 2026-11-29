"""Spin a node until SIGINT / SIGTERM, then let it send its last (zero) command before ROS shuts down.

rclpy's own signal handler shuts the context down first, and nothing can be published after that. So the
handlers are ours, and node.on_shutdown() runs while the publishers still work.
"""

from __future__ import annotations

import signal
import threading

import rclpy
from rclpy.signals import SignalHandlerOptions


def run(node_class) -> None:
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    node = node_class()
    try:
        while rclpy.ok() and not stop.is_set():
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        try:
            node.on_shutdown()
        except Exception as e:      # the stop must not be lost to a secondary error
            print(f"on_shutdown failed: {e}", flush=True)
        node.destroy_node()
        rclpy.try_shutdown()
