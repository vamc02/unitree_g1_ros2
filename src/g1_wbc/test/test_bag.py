"""The port against the real robot: 597 /lowcmd messages (12 s) recorded on 2026-11-29 while NVIDIA's
GR00T Decoupled-WBC deployment held the G1 standing, each with the /lowstate just before it."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g1_wbc import lowcmd  # noqa: E402
from g1_wbc.policy import KD, KP, GearWbcPolicy  # noqa: E402

D = np.load(Path(__file__).parent / "g1_wbc_bag.npz")


def test_crc_matches_the_robot():
    for i in range(0, len(D["cmd_crc"]), 20):
        motors = [(D["cmd_mode"][i, m], D["cmd_q"][i, m], D["cmd_dq"][i, m], D["cmd_tau"][i, m], D["cmd_kp"][i, m],
                   D["cmd_kd"][i, m], D["cmd_mreserve"][i, m]) for m in range(35)]
        assert lowcmd.crc_fields(D["cmd_mode_pr"][i], D["cmd_mode_machine"][i], motors, D["cmd_reserve"][i]) \
            == int(D["cmd_crc"][i])


def test_gains_and_modes_match_the_robot():
    assert np.allclose(D["cmd_kp"][0, :29], KP) and np.allclose(D["cmd_kd"][0, :29], KD)
    assert set(D["cmd_mode"][0, :29].tolist()) == {1} and int(D["cmd_mode_pr"][0]) == 0
    assert int(D["cmd_mode_machine"][0]) == int(D["st_mode_machine"][0])


def test_policy_reproduces_the_recorded_leg_targets():
    pytest.importorskip("onnxruntime")
    p = GearWbcPolicy()
    err = []
    for i in range(len(D["cmd_crc"])):
        tgt = p.act((0, 0, 0), D["st_quat"][i], D["st_gyro"][i], D["st_q"][i], D["st_dq"][i])
        err.append(np.abs(tgt - D["cmd_q"][i, :15]))
    assert np.max(err[50:]) < 0.01          # measured: mean 0.001 rad
