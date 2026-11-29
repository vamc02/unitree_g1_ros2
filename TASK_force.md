# Task for a Claude instance: force-limited hold of the batt (branch `force`)

This file is the whole brief. Nothing is implemented on this branch yet: it is `sim-controllers` at
`04180de` plus this file. An earlier agent was started on it and stopped before it changed anything.
Do the work on this branch, commit in small clear commits, push the branch, do not merge it.

## Read first
1. `HANDOFF.md`, then `README.md` section "Hands above the batt".
2. `src/g1_manipulation/g1_manipulation/`: `hands_above_batt_node.py`, `plan.py`, `kin.py`,
   `arm_sdk.py`, `level_press.py`, `force_map.py`, `sim_arm_node.py`, `desk_test.py`, and `test/`.

## Hard safety rules
- Send nothing to the robot or onto its network while developing: no `docker compose up`, no publishers
  on the host network, no ping / SSH / scan of `192.168.123.x`. Tests run offline.
- Arm motion stays off unless `ARM_ENABLE_MOTION=true`, exactly as the existing node does. The new
  behaviour is off by default and must not change the existing `hands_above_batt` flow when it is not
  selected.
- Keep the existing limits: joint speed cap, reach checks, weight ramp on `/arm_sdk`.

## What the user asked for
"A force limited hold of the batt. Maybe max force is 15 N. Try to use the plane of the table as a
limit, and maybe a force limit in that direction, so it does not go inside the table."

## The situation
- The glass-wool batt is 49 x 39 x 13 cm (tape-measured 2026-11-29, `pose3d.BATT_SIZE`), soft. It lies
  flat on the black table beside the wooden box. The robot stands in front of it with both palms beside
  the batt, left and right.
- The table top is a known plane: table frame z = 0 in `src/g1_bringup/config/layout.yaml`. The box's
  frame top is 134 mm above it. The batt's underside is on that plane.
- The batt pose comes from `/object_detector/batt_pose` (3D fit, also for a batt beside the box since
  `04180de`; `where` in `~/details` says on_rim / seated / beside). The box pose can come from the rim
  stickers: `/box_markers/box_pose`.
- The hands have no usable force read-out on this robot: Unitree's hand service publishes finger
  positions only. The repo's existing force estimate is in `level_press.py`: shoulder and elbow
  `tau_est` from `/lowstate` minus a URDF gravity model, tared before contact. In simulation it read
  6-22 N presses plausibly; its error on the real robot at 15 N is unmeasured.

## What to build
1. **Hold with a squeeze limit.** Close both palms onto the batt's sides and hold. Limit: 15 N per hand
   (parameter, default 15.0). Closing stops when the measured squeeze force reaches a hold target below
   the limit (parameter; choose and justify a default). Exceeding the limit stops the motion and backs
   off or aborts cleanly.
2. **Force estimate.** Reuse the arm-torque estimate from `level_press.py`; extend it to give the force
   component along a chosen direction (the squeeze axis and the table normal). Do not write a second
   estimator.
3. **The table plane is a limit, in two ways, both required.**
   - Geometric: no commanded palm or finger point goes below the table plane plus a clearance
     (parameter, about 15 mm). Clamp or refuse such targets.
   - Force: limit the force along the table normal. If the measured downward force exceeds its limit
     (parameter, default 15 N), stop and lift off slightly instead of pushing into the table.
   - Say in the code and the README how the table plane gets into the robot's frame (robot pose in the
     table frame, or relative to the batt / box pose) and refuse to move when that pose is missing.
4. **Operator flow** in the style of the existing node: print what will happen, wait for Enter or a
   service call, dry run when motion is disabled. After the hold is reached, hold position and report
   the measured forces; Enter releases (open, retract, hand the arms back).
5. **Structure** like `level_press.py`: the algorithm in a ROS-free module with a small robot interface,
   the ROS node thin.
6. **Unit tests** with a fake robot that models a soft batt (spring) and a hard table: hold reached at
   the target force; the 15 N limit trips; table-plane clamp; table normal-force trip; missing table
   pose refused; force noise at rest causes no false stop.
7. **Wiring and docs:** compose profile and env switch like the existing arm node; a short README
   section; a paragraph in `HANDOFF.md` saying what exists, what is tested and what is not.

## Tests
- Baseline on this branch: 23 `g1_manipulation` tests pass
  (`cd src/g1_manipulation && python3 -m pytest -q test` with ROS 2 Humble sourced, or in the repo's
  Docker image with the source mounted and `--network none`).
- Modules that do not import ROS also run with plain `pytest` in any Python with numpy.

## Report when done
Files and what each does; parameters and defaults; exactly how the 15 N limit and the two table
protections work; test results with numbers; and what is NOT verified. Be explicit that nothing ran on
the robot and how far the arm-torque force estimate can be trusted at 15 N.

## Related branch
`displacement` holds the sibling task: closing and opening the hands in 5 cm steps from the keyboard,
with no force sensing. The two should end up as alternative ways to grip in the same sequence, so keep
the stage names and the node's operator flow compatible if that branch already has code.
