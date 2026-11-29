# Task for a Claude instance: 5 cm hand steps from the keyboard (branch `displacement`)

This file is the whole brief. Nothing is implemented on this branch yet: it is `sim-controllers` at
`04180de` plus this file. An earlier agent was started on it and stopped before it changed anything.
Do the work on this branch, commit in small clear commits, push the branch, do not merge it.

## Read first
1. `HANDOFF.md`, then `README.md` section "Hands above the batt".
2. `src/g1_manipulation/g1_manipulation/`: `hands_above_batt_node.py`, `plan.py`, `kin.py`,
   `arm_sdk.py`, `runner.py`, `sim_arm_node.py`, `desk_test.py`, and `test/`.
3. How the two-palm pick was scripted in simulation: `sim/isaac/pick_place.py` and `grasp_targets` in
   `sim/isaac/hands.py`.

## Hard safety rules
- Send nothing to the robot or onto its network while developing: no `docker compose up`, no publishers
  on the host network, no ping / SSH / scan of `192.168.123.x`. Tests run offline.
- Arm motion stays off unless `ARM_ENABLE_MOTION=true`, exactly as the existing node does. The new
  behaviour is off by default and must not change the existing `hands_above_batt` flow when it is not
  selected.
- Keep the existing limits: joint speed cap, reach checks, weight ramp on `/arm_sdk`.

## What the user asked for (their words, 2026-11-29)
- "The hand moves 5 cm inside every press of 5 in the terminal. Pressing Enter breaks this loop and
  goes to the next step. This 5 cm thing should be to pick up and drop the batt."
- Added later: "Before reaching the sides of the batt it has an approach point on top where the hands
  move apart. I want to have the 5 cm option for that as well."

## The situation
- The glass-wool batt is 49 x 39 x 13 cm (tape-measured 2026-11-29, `pose3d.BATT_SIZE`), soft. It lies
  flat on the black table beside the wooden box. The robot stands in front of it.
- Batt pose: `/object_detector/batt_pose`. Box pose: `/object_detector/box_pose` or, from the rim
  stickers, `/box_markers/box_pose`.
- No force sensing is used here; the operator decides by eye when the grip is enough.

## What to build
An operator-stepped sequence with three key loops. In every loop the key `5` makes one 5 cm step and
Enter leaves the loop and goes to the next stage.

| Stage | What happens | Key loop |
|---|---|---|
| 1 | Hands go to the approach point above the batt | |
| 2 | **Spread:** hands move apart | `5` = 5 cm apart, Enter = go on |
| 3 | Hands lower beside the batt | |
| 4 | **Close:** hands move inward onto the batt's sides | `5` = 5 cm inward, Enter = go on |
| 5 | Lift | |
| 6 | Bring the batt over the box with whatever the existing node can already do; add no walking | |
| 7 | Lower | |
| 8 | **Open:** hands move outward to let go | `5` = 5 cm outward, Enter = go on |
| 9 | Retract and hand the arms back | |

Requirements:
- **Step size** is a parameter, default 0.05 m. "The hand moves 5 cm" is read as 5 cm per hand, so the
  gap between the palms changes by 10 cm per press. Document this where the parameter is defined; if
  you think the gap reading is the better default, say so in your report but keep per hand.
- **Zero presses** followed by Enter works in every loop and keeps the planned pose.
- **Keys:** one press of `5` without Enter is the goal (raw terminal). It must also work when stdin is
  line-buffered (`5` + Enter = one step, an empty line = leave the loop) and under
  `docker compose run` with a TTY. Stay consistent with how the existing node reads Enter. Offer the
  same two actions as ROS services (for example `~/step` and `~/next`).
- **Limits that hold whatever is pressed:**
  - a minimum palm gap (parameter; default a little under the batt's width, so the wool is squeezed but
    the hands never meet);
  - a maximum palm gap for the spread and open loops (parameter);
  - a reach / IK check before every step: a step that cannot be reached is refused with a message and
    the loop continues;
  - leaving the spread loop is refused, with a message, while the gap is not wider than the batt plus a
    clearance, so the hands are never lowered onto the batt;
  - the joint speed cap;
  - a step must finish before the next key is accepted: keys pressed during motion are dropped, not
    queued.
- Every stage prints what it will do and the current palm gap. Dry run prints the same without moving.
- **Structure:** the stage machine and the step maths in a ROS-free module (fake robot and fake key
  source in tests), the ROS node thin.
- **Unit tests:** N presses close the gap by N steps down to the minimum, then refuse; Enter leaves a
  loop at any count including zero; the open and spread loops mirror this up to the maximum gap; the
  spread loop does not let go until the batt is cleared; an unreachable step is refused without moving;
  keys during motion are dropped; line-buffered input behaves as specified.
- **Wiring and docs:** compose profile and env switch like the existing arm node; a short README
  section with the exact keys; a paragraph in `HANDOFF.md` saying what exists, what is tested and what
  is not.

## Tests
- Baseline on this branch: 23 `g1_manipulation` tests pass
  (`cd src/g1_manipulation && python3 -m pytest -q test` with ROS 2 Humble sourced, or in the repo's
  Docker image with the source mounted and `--network none`).
- Modules that do not import ROS also run with plain `pytest` in any Python with numpy.

## Report when done
Files and what each does; the exact keys and services; parameters and defaults; the stage sequence as
built; test results with numbers; and what is NOT verified. Be explicit that nothing ran on the robot
and whether raw key reading was actually tried in a TTY.

## Related branch
`force` holds the sibling task: the same grip closed under a 15 N force limit, with the table plane as
a limit. The two should end up as alternative ways to grip in the same sequence, so keep the stage
names and the node's operator flow compatible if that branch already has code.
