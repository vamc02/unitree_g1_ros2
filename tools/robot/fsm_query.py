"""Ask the G1 loco service for its FSM id (7001), FSM mode (7002) and balance mode (7003). Read-only requests."""
import time, rclpy
from unitree_api.msg import Request, Response
rclpy.init(); n = rclpy.create_node("fsm_query")
got = []
n.create_subscription(Response, "/api/sport/response", lambda m: got.append(m), 10)
pub = n.create_publisher(Request, "/api/sport/request", 10)
t0 = time.time()
while time.time() - t0 < 2.0: rclpy.spin_once(n, timeout_sec=0.1)
for api in (7001, 7002, 7003):
    r = Request(); r.header.identity.id = int(time.time() * 1e6) % 2**31 + api; r.header.identity.api_id = api
    pub.publish(r)
    t0 = time.time()
    while time.time() - t0 < 1.5: rclpy.spin_once(n, timeout_sec=0.1)
for m in got:
    print("api", m.header.identity.api_id, "status", m.header.status.code, "data", m.data)
if not got: print("no response")
