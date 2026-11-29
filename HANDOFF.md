# Hand-off: make the real G1 do what the simulation does

Paste this file into your coding agent as the task, with this repo (branch `sim-controllers`) checked out.
Written 2026-11-29 from the session that built the simulation and made the first connection to the robot.

## Goal

The real Unitree G1 (29 DoF, Inspire RH56DFQ hands) should run the sequence the Isaac Sim pipeline runs
(`sim/isaac/pipeline.py --place`, picture in `sim/pick_place_sheet.jpg`):

1. Find the batt and the box with the tripod webcam, and its own pose from the ArUco markers.
2. Walk to the batt (it lies on the table next to the box).
3. Arms wide above the batt, lower them beside it, close in on both sides.
4. Lift the batt, carry it to the box, check its angle with the camera and correct it.
5. Lower the batt onto the box rim, retract the arms. (Pressing it in is a later stage: `level_press.py`.)

Work in this order and stop after each step until a person has watched it on the robot:
**stand, two steps, arm move, walk to the box, hands above the batt, then pick and place.**

## Safety rules (do not relax them)

- Every node that moves the robot is off by default (`WBC_ENABLE_MOTION`, `ARM_ENABLE_MOTION`,
  `WALK_ENABLE_MOTION`). Run each new thing as a dry run first and read what it would send.
- First run of anything that commands the legs: robot hanging on the gantry, feet off the ground.
- One person at the remote / emergency stop, nobody within arm's reach of the robot.
- Only ONE program may publish `/lowcmd`. Check with `ros2 topic info /lowcmd` before starting a controller.
- Low speeds first: 0.2 m/s walking, 0.4 rad/s joint speed for the arms.

## What is true about the robot (measured 2026-11-29)

- Network: robot PC1 `192.168.123.161` (motors), PC2 `192.168.123.164` (user `unitree`, has the head
  RealSense D435i). Laptop address `192.168.123.99/24`. ROS 2 Humble, CycloneDDS, domain 0.
- State topics that arrive: `/lowstate` (unitree_hg/LowState, ~900 Hz), `/odommodestate`
  (unitree_go/SportModeState, 500 Hz, also while the WBC controller runs), `/inspire/state`
  (unitree_go/MotorStates, ~52 Hz), `/secondary_imu`. Full list: `tools/robot/robot_topics_2026-11-29.txt`.
- The walking controller that runs on this robot is **NVIDIA GR00T Decoupled-WBC**, the same policy the
  simulation uses. While it runs: `/lowcmd` at ~52 Hz with the gains of NVIDIA's `g1_29dof_gear_wbc.yaml`,
  `/inspire/cmd` at ~52 Hz, and Unitree's built-in controller is released, so **`/arm_sdk` and
  `/api/sport/request` have no listener** (an `/arm_sdk` arm raise was sent twice and did nothing).
- How that running controller takes targets is NOT known. NVIDIA's stock loop
  (`decoupled_wbc/control/main/teleop/run_g1_control_loop.py`) listens on the ROS topic
  `ControlPolicy/upper_body_pose` (std_msgs/ByteMultiArray, msgpack dict with `navigate_cmd` [vx, vy, wz],
  `base_height_command`, `target_upper_body_pose`, `wrist_pose`), but that topic did not exist on the
  network. **Ask the person who launched it for the exact command and how they send targets.**
- No ROS camera topic comes from the robot by itself. On PC2: `~/pc2_cam_server.py` (TCP frame server),
  a conda env `teleimager` with pyrealsense2, and `ros-foxy-realsense2-camera` 4.51.1.
  `tools/robot/head_camera.sh start` (run on the laptop) starts the RealSense ROS node there.
  The head camera shows the robot's own hands and the floor marker from the standing position.

## What is in this repo and how far each part is

| Part | Where | State |
|---|---|---|
| Walking controller (GR00T WBC) as our own node | `src/g1_wbc` (`wbc_node`) | **Ran on the robot 2026-11-29** (operator-run): `/wbc/start` (ramp, HOLD with the policy off, robot on the gantry), `/wbc/activate` (policy balancing, feet down), walking from the keyboard (`teleop_twist_keyboard` on `/cmd_vel`). The HOLD/activate/hold states were added in that session, as in g1-ctrl-kit's `g1_wbc_real.py` |
| Walk to a pose in front of the box | `src/g1_navigation` (`walk_to_box`) | Unit tests pass. Now has its own motion switch (`WALK_ENABLE_MOTION`; off = `/walk_to_box/cmd_vel_dry_run`), because `wbc` walks on any `/cmd_vel`. Stance goal at marker 6 (`tools/robot/stance_at_marker.py`): dry run against the live robot pose correct; the walk itself was not reported back as watched |
| Hands above the batt | `src/g1_manipulation` (`hands_above_batt`) | Desk-tested. Sends `/arm_sdk`; `wbc_node` accepts that format and blends it in. Never run on the robot |
| Levelling press, force map | `src/g1_manipulation` (`level_press.py`, `force_map.py`) | Algorithms and unit tests only, no robot adapter |
| Localisation from markers | `src/g1_localization`, `src/g1_bringup/config/layout.yaml` | Real workcell layout measured from 4 tripod photos (see below). Live with the robot 2026-11-29: head camera + floor marker 6 + odometry give `/localizer/robot_pose` at 30 Hz. Fixed: a single marker far from the table origin was rejected (85 px; OpenCV IPPE), now 0.2 px |
| Box and batt detection | `src/g1_object_detection` | Box size updated to the tape-measured one. Batt pose was 20 cm off in the one real case tried |
| Camera re-positioning helper | `src/g1_cameras/g1_cameras/camera_align.py` | Works on the photos; positions `view1`..`view4` saved |
| The simulation itself | `sim/` (`sim/README.md`) | Reference only. `sim/isaac/pick_place.py` is the 6-step sequence that is NOT ported |

## The workcell as measured (layout.yaml)

- Markers (DICT_4X4_50): ID 6 (144 mm) on the floor, ID 1 (144 mm) on the black table, IDs 0 and 30-34 (40 mm,
  six stickers on the box rim: four corners and both long-side middles; 30-34 placed from phone photos).
  The box can be moved, so the rim stickers are in the `box:` section of `layout.yaml` (box frame) and no
  longer table markers; `box_markers` (`g1_localization`, compose profile `box_markers`) turns them into
  `/box_markers/box_pose`, `~/opening` and `~/outer`. Checked on phone photos and unit tests only, not on the
  robot. `BOX_POSE_TOPIC=/box_markers/box_pose` with `WALK_GOAL_SOURCE=detection` makes `walk_to_box` use it.
  Joint fit over 4 photos: 0.34 px rms; the repo's own solver gives the camera pose
  within 1 cm of the fit on each photo.
- Table top 0.556 m above the floor; box top 0.134 m above the table.
- Box, tape-measured: opening 51.6 x 39.6 cm, outer long side 62 cm (outer short side about 50 cm).
  The long side faces the floor marker and the robot. Box centre in the table frame: x 0.681, y 0.241 m
  (`fixed_box_pose` in `params.yaml`; `.env` sets `WALK_GOAL_SOURCE=fixed`).
- The table outline in `layout.yaml` is only read off the photos (about 10 cm): measure it.
- Earlier documents say the opening is 52.5 x 50.5 cm and the batt 52 x 50 x 12 cm. The opening figure
  was wrong. **The batt size is not re-measured**; `BATT_SIZE` in `pose3d.py` and the simulation still
  use 52 x 50. Measure the batt.

## Known problems, in the order you will meet them

1. `wbc_node` is untested as a node. Read `src/g1_wbc/g1_wbc/wbc_node.py` fully first. Decide with the
   team: use it (their controller must be stopped) or keep their running controller and write a small
   sender for its interface instead. If you keep theirs, `walk_to_box` and `hands_above_batt` need an
   adapter from `/cmd_vel` and `/arm_sdk` to that interface.
2. The walking desk test (`sim_walk.env`, `walk_desk_test`) currently fails: 1 of 19, "no robot pose".
   The simulated head camera publishes no images in that set-up. Cause not found (it appeared after this
   laptop's WSL was switched to mirrored networking and after `layout.yaml` was replaced; the desk tests
   use `layout_desk.yaml` through `LAYOUT_FILE`). Unit tests: localisation 6, navigation 33,
   manipulation 23, wbc 3, detection 16 pass; `g1_cameras` 5 of 6 in Docker (6 of 6 on Windows).
3. Head camera into ROS: solved by `tools/robot/head_camera.sh start` (the realsense2_camera node on PC2,
   `/camera/color/image_raw` at 15 Hz on the laptop, checked 2026-11-29). Without it the robot localises
   only through the tripod camera plus odometry.
4. Reach: the palms reach 0.50 m ahead of `torso_link`; the robot has to stand about 0.15 m from the box
   face (`close_standoff.env`). In simulation the knees touched a solid stand at that distance.
5. Gravity feed-forward of the arm node is unverified: set `gravity_ff_scale: 0.0` for the first arm move.
6. Pick and place: in the simulation the batt is not gripped (it moves with the hands; palms 10 cm off
   each side). A real clamp between the palms with a force limit has to be designed. The arm force estimate
   to build on is in `level_press.py` (joint torque minus a gravity model). Walking while holding a load was
   never tried. The simulated placement ended 56 mm and 2 degrees off.
7. `docker/windows/check-robot.sh` reports 0 `/lowstate` messages although they arrive (its count is
   wrong; use `ros2 topic hz /lowstate`).

## First session on the robot (suggested)

```
docker compose build
docker compose run --rm shell            # ros2 topic hz /lowstate ; ros2 topic info /lowcmd
# dry run of our controller (publishes /wbc/lowcmd_intended only)
docker compose --profile wbc up wbc
ros2 service call /wbc/start std_srvs/srv/Trigger
# with motion, robot on the gantry, no other /lowcmd publisher:
WBC_ENABLE_MOTION=true docker compose --profile wbc up wbc
ros2 service call /wbc/start std_srvs/srv/Trigger       # ramp to the stance, HOLD (policy off)
# lower the gantry until the feet are flat, then:
ros2 service call /wbc/activate std_srvs/srv/Trigger    # policy on (refused > 15 deg tilt)
ros2 topic pub -r 10 -t 20 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.2}}"     # two steps
ros2 service call /wbc/hold std_srvs/srv/Trigger        # policy off, back to the stance
ros2 service call /wbc/stop std_srvs/srv/Trigger                                     # damping
```

Details: `README.md` sections "Simulation controllers on the real robot", "Walk to the box", "Hands above
the batt"; on Windows `docker/windows/WINDOWS.md` (`wsl-docker` instead of `docker`).

## Rules for the agent

- Say plainly what was run on the robot, what only in a desk test, and what not at all.
- Do not change gains, speed limits or the motion-off defaults without the person at the robot agreeing.
- Do not commit or push unless asked.
