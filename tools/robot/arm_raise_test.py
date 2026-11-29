"""First hardware check of /arm_sdk: raise the right arm a little, hold, lower, hand the arms back.

Read-only without --go (prints the arm joint angles from /lowstate). With --go:
  1 s  weight 0 -> 1 while holding the measured pose (no jump)
  3 s  right shoulder pitch moves by --delta rad (default -0.4 = forward/up), <= 0.15 rad/s
  2 s  hold, 3 s back, 2 s weight 1 -> 0, one final message with weight 0.
Arms and waist hold their measured angles otherwise. kp 60 / kd 1.5 (waist x4), tau 0, 50 Hz
(Unitree's g1_arm_sdk_dds_example). Ctrl-C ramps the weight down too.
"""
import argparse
import sys
import time

import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from unitree_hg.msg import LowCmd, LowState

ap = argparse.ArgumentParser()
ap.add_argument("--go", action="store_true")
ap.add_argument("--delta", type=float, default=-0.4)
ap.add_argument("--topic", default="/arm_sdk")
a = ap.parse_args()
assert abs(a.delta) <= 0.6

WAIST, ARMS, W = range(12, 15), range(15, 29), 29
RSP = 22                                             # right_shoulder_pitch_joint
rclpy.init()
node = rclpy.create_node("arm_raise_test")
state = {}
node.create_subscription(LowState, "/lowstate", lambda m: state.update(m=m),
                         QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
t0 = time.time()
while "m" not in state and time.time() - t0 < 5:
    rclpy.spin_once(node, timeout_sec=0.1)
if "m" not in state:
    sys.exit("no /lowstate")
q0 = [state["m"].motor_state[i].q for i in range(29)]
print("mode_machine", state["m"].mode_machine, flush=True)
print("waist", [round(q0[i], 3) for i in WAIST], flush=True)
print("left arm ", [round(q0[i], 3) for i in range(15, 22)], flush=True)
print("right arm", [round(q0[i], 3) for i in range(22, 29)], flush=True)
if not a.go:
    sys.exit(0)

pub = node.create_publisher(LowCmd, a.topic, 10)


def send(q_rsp, weight):
    msg = LowCmd()
    for i in list(WAIST) + list(ARMS):
        m = msg.motor_cmd[i]
        s = 4.0 if i in WAIST else 1.0
        m.q, m.dq, m.tau, m.kp, m.kd = float(q_rsp if i == RSP else q0[i]), 0.0, 0.0, 60.0 * s, 1.5 * s
    msg.motor_cmd[W].q = float(min(1.0, max(0.0, weight)))
    pub.publish(msg)


def smooth(x):
    return 3 * x * x - 2 * x * x * x


DT, T_MOVE = 0.02, max(3.0, abs(a.delta) / 0.15 * 1.5)
phases = [("engage", 1.0), ("raise", T_MOVE), ("hold", 2.0), ("lower", T_MOVE), ("release", 2.0)]
w = 0.0
try:
    for name, T in phases:
        print("PHASE", name, flush=True)
        n = int(T / DT)
        for k in range(n):
            x = (k + 1) / n
            if name == "engage":
                w, q = x, q0[RSP]
            elif name == "raise":
                q = q0[RSP] + a.delta * smooth(x)
            elif name == "hold":
                q = q0[RSP] + a.delta
            elif name == "lower":
                q = q0[RSP] + a.delta * (1 - smooth(x))
            else:
                w, q = 1.0 - x, q0[RSP]
            send(q, w)
            rclpy.spin_once(node, timeout_sec=0.0)
            time.sleep(DT)
        print("  right_shoulder_pitch measured", round(state["m"].motor_state[RSP].q, 3),
              "start", round(q0[RSP], 3), flush=True)
except KeyboardInterrupt:
    print("interrupted: releasing", flush=True)
    qn = state["m"].motor_state[RSP].q
    for k in range(100):
        send(qn, w * (1 - (k + 1) / 100))
        time.sleep(DT)
finally:
    send(q0[RSP], 0.0)
    time.sleep(0.1)
    send(q0[RSP], 0.0)
print("done", flush=True)
