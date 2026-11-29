"""Unit tests for force-map metrics, flagging, grids, and GridPress (numpy only, no ROS, no simulator)."""
from pathlib import Path

import numpy as np
import pytest

from g1_manipulation.force_map import (
    GridPress,
    MapCfg,
    flag_cells,
    g1_grid,
    g1_press_cfg,
    g1_records,
    grid_8,
    grid_points,
    press_metrics,
    score,
)
from g1_manipulation.kin import SIDES, G1Kin
from test_level_press import TOP, FakeIO


def _urdf_path() -> str:
    src = Path(__file__).resolve().parents[2] / "g1_robot" / "urdf" / "g1_29dof.urdf"
    if src.exists():
        return str(src)
    from ament_index_python.packages import get_package_share_directory
    return get_package_share_directory("g1_robot") + "/urdf/g1_29dof.urdf"


def test_press_metrics_linear_spring():
    z = np.linspace(15, -35, 501)
    F = np.clip(-z, 0, None) * 0.5
    m = press_metrics(z, F, MapCfg(contact_N=0.3))
    assert m["contact_mm"] == pytest.approx(-0.6, abs=0.15)
    assert m["F10_N"] == pytest.approx(5.0, abs=0.05) and m["F25_N"] == pytest.approx(12.5, abs=0.05)
    assert m["k_N_per_mm"] == pytest.approx(0.5, abs=0.01)


def test_press_metrics_ignores_start_transient_and_no_contact():
    z = np.linspace(15, -80, 600)
    F = np.zeros_like(z)
    F[:20] = 0.45
    m = press_metrics(z, F)
    assert np.isnan(m["contact_mm"]) and m["F25_N"] == pytest.approx(0.0)


def test_flags_and_score():
    P = np.ones((4, 4))
    P[1, 1] = 0.2
    contact = np.zeros((4, 4))
    contact[2, 2] = -40
    flags, med = flag_cells(P, contact, MapCfg())
    assert flags[1, 1] and flags[2, 2] and flags.sum() == 2 and med == 1.0
    miss = np.zeros((4, 4))
    miss[1, 1] = 0.5
    miss[2, 2] = 0.1
    s = score(flags, miss, MapCfg())
    assert (s["found"], s["missed"], s["false_alarms"], s["edge_flags"]) == (1, 0, 0, 1)


def test_grid_keeps_footprint_inside():
    x_bounds, y_bounds = (0.18, 0.705), (-0.2525, 0.2525)
    xs, ys = grid_points(x_bounds, y_bounds, "palm", 5, 5)
    assert xs.min() - 0.05 >= x_bounds[0] and xs.max() + 0.05 <= x_bounds[1]
    assert ys.min() - 0.045 >= y_bounds[0] and ys.max() + 0.045 <= y_bounds[1]
    pts8 = grid_8(x_bounds, y_bounds, "palm")
    assert len(pts8) == 8


def test_grid_press_records_all_points():
    kin = G1Kin(_urdf_path())
    io = FakeIO(kin, {"left": 0.0, "right": 0.0}, stiffness=600.0, friction=0.0)
    q = {f"{s}_{j}_joint": (-v if s == "right" and j == "shoulder_roll" else v) for s in SIDES
         for j, v in {"shoulder_pitch": -0.4, "shoulder_roll": 0.2, "elbow": 1.0}.items()}
    outline = np.array([[0.18, -0.2525, TOP], [0.705, -0.2525, TOP], [0.705, 0.2525, TOP], [0.18, 0.2525, TOP]])
    pts = g1_grid()[:4]
    algo = GridPress(io, kin, (0.44, 0.0, TOP), (0, 0, 1), outline, pts, g1_press_cfg(depth=0.022))
    for _ in range(60):
        q, _ = kin.ik_palms(q, algo.start_targets(), algo.joints, algo.n, algo.e1, algo.T, rest=algo.rest)
    io.q.update(q)
    res = algo.run()
    assert res["all_points_done"] and not res["limit_exceeded"]
    recs = g1_records(algo.trace, algo.points, MapCfg(depths_mm=(10.0, 20.0), ref_depth_mm=20.0))
    assert len(recs) == 4
    assert all(np.isfinite(r["F20_N"]) and r["F20_N"] > 5.0 for r in recs)
