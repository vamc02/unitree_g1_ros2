"""unitree_hg/LowCmd for /lowcmd: the checksum (as unitree_sdk2py utils/crc.py) and a fill helper.
The checksum is checked against messages recorded from the real G1 (test/test_bag.py)."""
import struct

_FMT = "<2B2x" + "B3x5fI" * 35 + "5I"


def _crc32(words):
    crc, poly = 0xFFFFFFFF, 0x04C11DB7
    for cur in words:
        bit = 1 << 31
        for _ in range(32):
            if crc & 0x80000000:
                crc = ((crc << 1) & 0xFFFFFFFF) ^ poly
            else:
                crc = (crc << 1) & 0xFFFFFFFF
            if cur & bit:
                crc ^= poly
            bit >>= 1
    return crc


def crc_fields(mode_pr, mode_machine, motors, reserve=(0, 0, 0, 0)):
    """motors: 35 x (mode, q, dq, tau, kp, kd, reserve)."""
    vals = [int(mode_pr), int(mode_machine)]
    for m in motors:
        vals += [int(m[0]), float(m[1]), float(m[2]), float(m[3]), float(m[4]), float(m[5]), int(m[6])]
    vals += [int(v) for v in reserve] + [0]
    b = struct.pack(_FMT, *vals)
    return _crc32(struct.unpack("<%dI" % (len(b) // 4), b)[:-1])


def crc_msg(msg):
    return crc_fields(msg.mode_pr, msg.mode_machine,
                      [(m.mode, m.q, m.dq, m.tau, m.kp, m.kd, m.reserve) for m in msg.motor_cmd], msg.reserve)


def fill(msg, mode_machine, q, tau, kp, kd):
    """29 motors enabled (mode 1) with position targets; dq 0; mode_pr 0 (pitch/roll ankles); crc set."""
    msg.mode_pr, msg.mode_machine = 0, int(mode_machine)
    for i in range(29):
        m = msg.motor_cmd[i]
        m.mode, m.q, m.dq, m.tau, m.kp, m.kd = 1, float(q[i]), 0.0, float(tau[i]), float(kp[i]), float(kd[i])
    msg.crc = crc_msg(msg)
    return msg
