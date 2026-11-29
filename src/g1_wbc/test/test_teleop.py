"""Teleop precedence in wbc_node: teleop overrides /cmd_vel, stops the walk, and the earlier command never
resumes by itself."""
import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import Twist
from std_srvs.srv import Trigger

from g1_wbc.wbc_node import WbcNode


def twist(vx=0.0, vy=0.0, wz=0.0):
    m = Twist()
    m.linear.x, m.linear.y, m.angular.z = vx, vy, wz
    return m


@pytest.fixture
def node():
    rclpy.init()
    n = WbcNode()
    n.clock_t = 100.0
    n.now = lambda: n.clock_t
    yield n
    n.destroy_node()
    rclpy.shutdown()


def at(n, t, msg=None, teleop=False):
    n.clock_t = t
    if msg is not None:
        (n.on_teleop if teleop else n.on_cmd)(msg)
    return n.velocity(t)


def test_teleop_overrides_a_running_walk_and_the_walk_does_not_resume(node):
    assert np.allclose(at(node, 100.0, twist(0.2)), [0.2, 0, 0])               # walk_to_box walking
    assert np.allclose(at(node, 100.1, twist(0, 0, 0.4), teleop=True), [0, 0, 0.4])
    assert np.allclose(at(node, 100.2, twist(0.2)), [0, 0, 0.4])                 # walk still sending: ignored
    assert np.allclose(at(node, 100.8), [0, 0, 0])                               # key released: stop
    for t in np.arange(101.0, 104.0, 0.05):                                      # walk keeps sending past holdoff
        assert np.allclose(at(node, t, twist(0.2)), 0)


def test_a_new_command_after_the_old_one_ended_is_accepted(node):
    at(node, 100.0, twist(0.2))
    at(node, 100.1, twist(0.3), teleop=True)
    at(node, 100.2, twist())                                                     # walk_to_box stopped: zeros
    assert np.allclose(at(node, 102.0, twist()), 0)                              # still zero after holdoff
    assert np.allclose(at(node, 102.5, twist(0.15)), [0.15, 0, 0])               # walk started again


def test_silence_ends_the_earlier_command(node):
    at(node, 100.0, twist(0.2))
    at(node, 100.1, twist(0.3), teleop=True)
    assert np.allclose(at(node, 103.0), 0)                                       # no /cmd_vel for 3 s
    assert np.allclose(at(node, 103.1, twist(0.1)), [0.1, 0, 0])


def test_takeover_calls_the_stop_services(node):
    calls = []
    srv = node.create_service(Trigger, "/walk_to_box/stop",
                              lambda _req, res: calls.append(1) or res)
    for _ in range(50):
        if node.stop_clients["/walk_to_box/stop"].service_is_ready():
            break
        rclpy.spin_once(node, timeout_sec=0.05)
    at(node, 100.0, twist(0.1), teleop=True)
    for _ in range(50):
        rclpy.spin_once(node, timeout_sec=0.05)
        if calls:
            break
    assert calls == [1]
    at(node, 100.5, twist(0.1), teleop=True)                                     # same takeover: no second call
    for _ in range(10):
        rclpy.spin_once(node, timeout_sec=0.02)
    assert calls == [1]
    node.destroy_service(srv)
