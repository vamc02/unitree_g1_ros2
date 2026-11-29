"""Bag -> npz: every /lowcmd with the latest /lowstate before it (for offline checks of the WBC port)."""
import sys, numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from unitree_hg.msg import LowCmd, LowState
r = rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=sys.argv[1], storage_id="sqlite3"), rosbag2_py.ConverterOptions("", ""))
last, rows = None, []
while r.has_next():
    t, d, ts = r.read_next()
    if t == "/lowstate":
        last = (ts, deserialize_message(d, LowState))
    elif t == "/lowcmd" and last is not None:
        rows.append((ts, deserialize_message(d, LowCmd), last))
def mc(c, f, n=35): return [getattr(m, f) for m in c.motor_cmd[:n]]
out = dict(
    t_cmd=np.array([r[0] for r in rows]), t_state=np.array([r[2][0] for r in rows]),
    cmd_mode=np.array([mc(r[1], "mode") for r in rows], np.uint8),
    cmd_q=np.array([mc(r[1], "q") for r in rows], np.float32), cmd_dq=np.array([mc(r[1], "dq") for r in rows], np.float32),
    cmd_tau=np.array([mc(r[1], "tau") for r in rows], np.float32), cmd_kp=np.array([mc(r[1], "kp") for r in rows], np.float32),
    cmd_kd=np.array([mc(r[1], "kd") for r in rows], np.float32), cmd_mreserve=np.array([mc(r[1], "reserve") for r in rows], np.uint32),
    cmd_mode_pr=np.array([r[1].mode_pr for r in rows], np.uint8), cmd_mode_machine=np.array([r[1].mode_machine for r in rows], np.uint8),
    cmd_reserve=np.array([list(r[1].reserve) for r in rows], np.uint32), cmd_crc=np.array([r[1].crc for r in rows], np.uint32),
    st_q=np.array([[m.q for m in r[2][1].motor_state[:29]] for r in rows], np.float32),
    st_dq=np.array([[m.dq for m in r[2][1].motor_state[:29]] for r in rows], np.float32),
    st_tau=np.array([[m.tau_est for m in r[2][1].motor_state[:29]] for r in rows], np.float32),
    st_quat=np.array([list(r[2][1].imu_state.quaternion) for r in rows], np.float32),
    st_gyro=np.array([list(r[2][1].imu_state.gyroscope) for r in rows], np.float32),
    st_mode_machine=np.array([r[2][1].mode_machine for r in rows], np.uint8),
)
np.savez_compressed(sys.argv[2], **out)
print(len(rows), "rows; modes", sorted(set(out["cmd_mode"][0].tolist())), out["cmd_mode"][0].tolist(), "crc0", out["cmd_crc"][0], "reserve", out["cmd_reserve"][0], "mres", out["cmd_mreserve"][0][:5])
