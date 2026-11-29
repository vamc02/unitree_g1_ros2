"""Not a test: prints how long a plan and one control tick's gravity feed-forward take on this machine.
    python3 src/g1_manipulation/test/timing_check.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from g1_manipulation import plan as P          # noqa: E402  (sets the BLAS thread count before numpy loads)
from g1_manipulation.kin import G1Kin          # noqa: E402
import test_plan as T                          # noqa: E402

kin = G1Kin(T.urdf_path())
for name, standoff, kw in (("close stand-off", 0.15, {}), ("default stand-off, shorten", 0.50, {"out_of_reach": "shorten"})):
    t0 = time.perf_counter()
    pl = P.make_plan(kin, T.HANG, T.scene(standoff), P.PlanParams(**kw))
    print(f"plan ({name}): {time.perf_counter() - t0:.2f} s")
t0 = time.perf_counter()
for _ in range(200):
    k = kin.fk(dict(zip(pl.joints, pl.q_goal)), pl.T_root)
    P.feed_forward(kin.gravity_torques(k, pl.joints), 1.0)
print(f"gravity feed-forward per tick: {(time.perf_counter() - t0) / 200 * 1000:.2f} ms (the tick is 20 ms)")
