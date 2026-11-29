"""Unitree G1 built-in locomotion service ("loco client"): the request a velocity command becomes.

Taken from Unitree's own sources (read 2026-11-28):
  unitree_ros2  example/src/include/g1/g1_loco_client.hpp + common/base_client.hpp
      publisher  /api/sport/request   unitree_api/msg/Request   (QoS depth 1)
      responses  /api/sport/response  unitree_api/msg/Response  (matched by header.identity.id)
      SetVelocity(vx, vy, omega, duration = 1.0):
          req.header.identity.api_id = 7105
          req.header.identity.id     = a unique number (they use the system uptime in ns)
          req.parameter              = {"velocity": [vx, vy, omega], "duration": duration}
      StopMove() = SetVelocity(0, 0, 0);  Move(..., continuous) uses duration 864000 instead of 1.0
      GetFsmId: api_id 7001, the response's data is {"data": <id>}
  unitree_sdk2  include/unitree/robot/g1/loco/g1_loco_api.hpp: service name "sport", the same API ids.

Not in those sources, so assumed: vx / vy in m/s along the robot's forward / left axes, omega in rad/s
counter-clockwise, and that the robot stops by itself once `duration` seconds have passed.
"""

from __future__ import annotations

import json

REQUEST_TOPIC = "/api/sport/request"
RESPONSE_TOPIC = "/api/sport/response"
API_GET_FSM_ID = 7001
API_SET_VELOCITY = 7105


def clamp_velocity(vx: float, vy: float, wz: float, max_vx: float, max_vy: float, max_wz: float):
    """Hard limits of the sender, applied whatever the controller asked for. NaN / inf -> zero."""
    vals = []
    for v, m in ((vx, max_vx), (vy, max_vy), (wz, max_wz)):
        v = float(v)
        if v != v or v in (float("inf"), float("-inf")):
            return 0.0, 0.0, 0.0
        vals.append(max(-m, min(m, v)))
    return tuple(vals)


def velocity_parameter(vx: float, vy: float, wz: float, duration_s: float) -> str:
    """The JSON string for Request.parameter of a SetVelocity call."""
    return json.dumps({"velocity": [round(float(vx), 4), round(float(vy), 4), round(float(wz), 4)],
                       "duration": round(float(duration_s), 3)})


def parse_velocity_parameter(parameter: str):
    """Inverse of velocity_parameter: (vx, vy, wz, duration_s). Raises ValueError on anything else."""
    try:
        d = json.loads(parameter)
        vx, vy, wz = (float(v) for v in d["velocity"])
        return vx, vy, wz, float(d.get("duration", 1.0))
    except (KeyError, TypeError, json.JSONDecodeError) as e:
        raise ValueError(f"not a SetVelocity parameter: {parameter!r}") from e
