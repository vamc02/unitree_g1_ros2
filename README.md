# unitree_g1_ros2

ROS 2 Humble pipeline for the G1 at the insulation table, run with Docker Compose (one container per node):

- **Localization:** ArUco markers seen by the tripod webcam and the G1 head camera, plus the G1's own odometry.
  The result is the robot's pose and the table's pose in one TF tree.
- **Object detection:** two fine-tuned YOLO26s-seg models find the wool batt and the opening of the timber box, and the node turns them into the box and batt poses in the table frame (short box only).
- **Navigation & manipulation:** `g1_navigation` walks the G1 to a stand-off pose in front of the box; `g1_manipulation` positions both hands above the batt (`hands_above_batt_node`) and provides simulator-free force-limited levelling press (`level_press.py`) and 8-point force-map defect detection (`force_map.py`) modules.

## TF tree

```
table ──(localizer)──> odom ──(odometry)──> pelvis ──(robot_state_publisher: URDF + /joint_states)──> … torso_link
  │                                                                     … torso_link ──> d435_link ──> head_camera_color_optical_frame
  └──(aruco_tripod)──> tripod_camera_optical_frame
```

- **`table`** is the world frame. Its origin is the top-front-left corner of the left wooden frame: X to the right, Y toward the robot, Z up (same as `workcell_markers`).
- **Walking:** when the robot walks, `odom → pelvis` moves and the robot's pose in the table frame follows straight away.
- **Drift correction:** each time the head camera sees H0–H3, the localizer corrects `table → odom` for odometry drift. It smooths the fixes and ignores outliers.
- **Tripod:** the tripod sees T0–T2 and fixes where the tripod camera sits in the table frame.
- **Detections:** with both cameras in TF, a detection from either camera can be transformed into `table` or `torso_link`.

## Packages (`src/`)

| Package | Nodes | What it does |
|---|---|---|
| `g1_robot` | `joint_state_node`, `odometry_node`, `lidar_restamp_node`, `description.launch.py` | `/lowstate` → `/joint_states`, the G1 odometry → `/odom` + TF `odom → pelvis`, the MID-360 cloud on the laptop's clock → `/lidar/points` (the robot's clock is not synced), URDF via robot_state_publisher, head camera optical frame and `livox_frame` |
| `g1_cameras` | `tripod_camera_node`, `camera_align` | Tripod USB webcam, found by its V4L2 name, with auto exposure and white balance → `/tripod_camera/image_raw` + `camera_info`; standalone ArUco camera re-alignment GUI (`camera_align`) |
| `g1_localization` | `aruco_node` (×2: `aruco_tripod`, `aruco_head`), `localizer_node`, `synthetic_camera` | Marker poses, `table → odom`, robot/table poses. `synthetic_camera` is for desk tests |
| `g1_object_detection` | `object_detector_node` | Wool batt and box opening (YOLO26s-seg) → `/object_detector/detections`, `/object_detector/box_pose`, `/object_detector/batt_pose`: see its [README](src/g1_object_detection/README.md) |
| `g1_navigation` | `walk_to_box_node`, `loco_sender_node`, `sim_robot_node`, `walk_desk_test` | Walks the G1 to a stand-off pose in front of the box: see [Walk to the box](#walk-to-the-box). Motion is off by default |
| `g1_manipulation` | `hands_above_batt_node`, `sim_arm_node`, `arm_desk_test`, `level_press`, `force_map` | After the walk: Enter moves both hands to an approach pose above the batt (`hands_above_batt`, motion off by default), plus force-limited levelling press (`level_press.py`) and 8-point force-map inspection (`force_map.py`) |
| `g1_wbc` | `wbc_node` | The walking controller of the Isaac Sim pipeline (NVIDIA GR00T Decoupled-WBC policy) for the real G1: `/cmd_vel` + `/arm_sdk` in, `/lowcmd` out. See [Simulation controllers on the real robot](#simulation-controllers-on-the-real-robot). Motion is off by default |
| `g1_bringup` | `workcell.launch.py`, `tripod_percipio.launch.py` | `config/params.yaml` (every node's parameters), `layout.yaml`, `tripod_intrinsics.yaml`, `percipio_tripod.xml` (Percipio exposure), RViz views `driver.rviz` and `localization.rviz`; the Percipio camera as the tripod camera |
| `third_party/unitree_msgs` | | `unitree_go`, `unitree_hg`, `unitree_api` messages, copied from `~/code/unitree_ros2` (BSD-3) |
| `third_party/camport_ros2` | `percipio_camera` | Percipio's ROS 2 driver (`percipioxyz/camport_ros2`, with its Camport4 SDK binaries), for the GM461-E1 tripod option |

`layout.yaml` and `tripod_intrinsics.yaml` are copies from `~/code/workcell_markers`. The marker maths in `g1_localization/markers/` is copied unchanged from there.

## Run on the robot

1. Start the head camera on the robot's PC2, from the laptop (ssh to `unitree@192.168.123.164`):
   ```
   tools/robot/head_camera.sh start      # stop | status | log; optional WxHxFPS, default 1280x720x15
   ```
   It runs PC2's `realsense2_camera` (ROS 2 Foxy), colour only, publishing `/camera/color/image_raw` and `camera_info`. Nothing on the robot publishes the head camera until this runs.
2. Check `.env`:
   - `DDS_INTERFACE`: the laptop's G1-network address, `192.168.123.99` on `enp2s0`.
   - `TRIPOD_DEVICE_NAME`: the tripod webcam's V4L2 name (`cat /sys/class/video4linux/video*/name`), `Lenovo 500 RGB Camera`. It is found by name on any computer and in any USB port; the colour node is picked, not the infrared one the `/dev/v4l/by-id` link points at. Clear it to use `TRIPOD_DEVICE`, a host device path.
   - `COMPOSE_PROFILES=tripod`: starts the tripod nodes with the USB webcam. Clear it to run without a tripod camera.
   - `COMPOSE_PROFILES=tripod_percipio`: the tripod camera is a Percipio GigE 3D camera (GM461-E1) instead, driven by Percipio's `camport_ros2` (vendored in `src/third_party/camport_ros2`). It publishes the same `/tripod_camera/image_raw` and `camera_info` (the camera's factory intrinsics, so `tripod_intrinsics.yaml` is not used). `TRIPOD_PERCIPIO_SERIAL` picks the camera (empty = first found), `TRIPOD_PERCIPIO_RESOLUTION` and `TRIPOD_PERCIPIO_FPS` set the colour stream. The camera must be on the computer's subnet: `ros2 run percipio_camera list_devices` lists it, and says `InvalidNetCam` when it is not; `ros2 run percipio_camera network_ip_config` sets its address.
3. Build and start:
   ```
   docker compose build
   docker compose up -d
   docker compose logs -f localizer aruco_head
   ```
4. Look at the result. The `shell` service is a container with the workspace sourced:
   ```
   docker compose run --rm shell
   ros2 topic echo /localizer/robot_pose            # torso_link in the table frame
   ros2 topic echo /localizer/left_edge             # the table's left edge in torso_link coordinates
   ros2 topic echo /diagnostics                     # per-node status: markers seen, reprojection error, fix age
   ros2 run tf2_ros tf2_echo table torso_link
   ```
   The debug images (`/aruco_head/debug_image` and `/aruco_tripod/debug_image`) draw the table outline over the camera image. The outline must sit on the wood. View them from any ROS 2 install that has a display, for example `ros2 run rqt_image_view rqt_image_view`.

**Before the first real run, check these on the robot:**
- **Odometry topic.** `odometry_node` reads `unitree_go/SportModeState` from `/odommodestate`, and the name depends on the G1 firmware. Run `ros2 topic list | grep -i mode` and set `odometry.odom_topic` in `params.yaml`. Its field conventions are also assumed (they're listed in the node's docstring). Check that `/odom` moves the right way when the robot walks. If the robot has no odometry running, set `ODOM_SOURCE=none`: the robot is then placed only when the head camera sees markers.
- **Head image topics.** Newer RealSense drivers publish `/camera/camera/color/...`. Set `aruco_head.image_topic` and `camera_info_topic` to match.
- **Colour camera offset.** Check it against the driver: `ros2 run tf2_ros tf2_echo camera_link camera_color_optical_frame`. If it differs from 15 mm along y, set `head_color_offset_y` in `g1_robot/launch/description.launch.py`.

## Without building an image: the existing ROS 2 Jazzy image

`compose.jazzy.yaml` runs every service in an image that is already on the machine (`avatar-moveit:jazzy`) instead of building `docker/Dockerfile` (Humble). Nothing is installed into that image: the checkout is mounted at `/ws`, and what the image lacks lives in `.deps/` (not in git):

- `.deps/root`: Jazzy debs unpacked with `dpkg -x`: `rmw_cyclonedds_cpp`, `cyclonedds`, `iceoryx`, `rosidl_generator_dds_idl`, `camera_info_manager`, `camera_calibration_parsers`, `image_publisher`, and a `g1_description` package with the G1 meshes (for the RViz robot model)
- `.deps/python`: `opencv-contrib-python-headless==4.10.0.84`, `onnxruntime==1.19.2` (+ `flatbuffers`, `coloredlogs`, `humanfriendly`), installed with `pip install --target`

`docker/entrypoint.jazzy.sh` puts both on the paths, sources `/ws/install` and sets up CycloneDDS like `entrypoint.sh`.

```
R=(docker compose -f compose.yaml -f compose.jazzy.yaml)                 # zsh array; bash: R="docker compose ..."
$R run --rm shell bash -c 'cd /ws && colcon build && rm -rf build log'  # build into ./install (same image)
$R up -d                                                                 # as `docker compose up -d` above
$R up -d --no-deps tripod_camera                                         # ALWAYS name the service on the same line
```

- Every service of `compose.yaml` must be listed in `compose.jazzy.yaml`: one that is not keeps the image `unitree_g1_ros2` and `up` starts building the Humble image.
- `up` without a service name recreates every service of the active profiles. With `--profile walk` that includes `wbc`, which goes to damping when it is stopped: the robot goes limp. Name the service, on one line.
- `DDS_INTERFACE` in `.env` must be an address of this computer on the G1 network (it was `192.168.123.222` on the computer used on 2026-11-29). An address that does not exist makes every node fail at start.

## Tripod camera: USB webcam or Percipio GigE camera

Both publish `/tripod_camera/image_raw` and `/tripod_camera/camera_info`; run one of them.

| | USB webcam (default, `COMPOSE_PROFILES=tripod`) | Percipio GM461-E1 (`COMPOSE_PROFILES=tripod_percipio`) |
|---|---|---|
| Service | `tripod_camera` (`g1_cameras`) | `tripod_percipio` (`g1_bringup/launch/tripod_percipio.launch.py`, driver in `src/third_party/camport_ros2`) |
| Which camera | `TRIPOD_DEVICE_NAME` (V4L2 name, any USB port) | `TRIPOD_PERCIPIO_SERIAL`; camera IP `192.168.123.20/24`, stored in the camera |
| Image | 1920x1080, 10 Hz, intrinsics from `tripod_intrinsics.yaml` | `TRIPOD_PERCIPIO_RESOLUTION` (1280x960, 640x480, 320x240), the camera's own intrinsics |
| Exposure | `auto_exposure`, `auto_white_balance` in `params.yaml` (both on; UVC has no automatic brightness, auto exposure is it) | `config/percipio_tripod.xml` at start; at runtime publish the same XML on `/tripod_camera/dynamic_config` (`ExposureTime` in microseconds) |

Switch while running: `$R stop tripod_percipio; $R up -d --no-deps tripod_camera` (and the other way round).

Percipio frame rate, measured 2026-11-29: on its own cable 33.7 fps at 1280x960. Through the switch it shares with the robot: 12.8 fps at 640x480 and 3.2 fps at 1280x960, already in the driver, unchanged by exposure time or a larger DDS receive buffer. Cause not found. `.env` keeps 640x480 (the camera remembers its last mode, so keep it explicit). The camera ignores `TRIPOD_PERCIPIO_FPS`.

## GUI (RViz, rqt)

```
xhost +local:                                              # once per desktop login
$R run --rm gui                                            # shell with the display; then rviz2 or rqt
$R run --rm gui rviz2 -d /config/driver.rviz               # robot model, odometry, lidar, head + tripod camera
$R run --rm gui rviz2 -d /config/localization.rviz         # table frame: table outline, camera poses, debug images
```

The `gui` service (in `compose.jazzy.yaml`) uses X11 (Xwayland too) with software OpenGL; `LIBGL_ALWAYS_SOFTWARE=0` tries the GPU.

## Walking with the keyboard

With `wbc` balancing (`/wbc/activate`), from any terminal, also while `walk_to_box` or anything else publishes `/cmd_vel`:

```
$R run --rm teleop                      # TELEOP_SPEED (0.2 m/s), TELEOP_TURN (0.4 rad/s) override the start speeds
```

`i` / `,` forward / back, `j` / `l` turn, Shift+`J` / `L` sideways, `k` stop, `q` / `z` faster / slower. Hold the key: `wbc` stops when no teleop message arrives for 0.5 s. `wbc` caps the speeds at 0.4 m/s forward, 0.25 m/s sideways, 0.6 rad/s.

Teleop publishes `/wbc/teleop_cmd_vel`, which `wbc` puts above `/cmd_vel`:

- The first key (any key, `k` included) calls `/walk_to_box/stop` (parameter `teleop_stop_services`) and blocks `/cmd_vel`.
- `/cmd_vel` counts again only when teleop has been quiet for 2 s (`teleop_holdoff_s`) and the command that was running has ended (a zero message, or 0.5 s of silence). A stopped walk or a still-running `ros2 topic pub` therefore never resumes by itself; a walk started afterwards works.
- Arm targets (`/arm_sdk`, `hands_above_batt`) are not touched.

## Desk test (no robot, no webcam)

```
docker compose --env-file sim.env up -d
docker compose --env-file sim.env run --rm shell ros2 topic echo /localizer/robot_pose --once
docker compose --env-file sim.env run --rm shell \
    ros2 param set /synthetic_camera torso_in_table "[0.9, 2.3, -0.05, -95.0]"   # "move" the robot
docker compose --env-file sim.env down
```

`synthetic_camera` renders the markers as the head camera would see them from `torso_in_table`. The pose must come back out on `/localizer/robot_pose`: there the orientation is a quaternion, and `torso_in_table` gives yaw in degrees. It runs on loopback (`DDS_INTERFACE=lo`, `ROS_DOMAIN_ID=42`), so it can't reach the robot.

## Simulation controllers on the real robot

The Isaac Sim pipeline (`sim/`, see [sim/README.md](sim/README.md)) walks the G1 with NVIDIA's **GR00T Decoupled-WBC** policy and sets the arm joints directly. This is now the controller of this repo too; Unitree's built-in walking (`loco_sender`) is kept only as an alternative (compose profile `builtin_loco`).

| In the simulation | Here | State |
|---|---|---|
| GR00T Decoupled-WBC policy (`isaac/g1_walk.py`), legs + waist at 50 Hz | `g1_wbc` `wbc_node`: `/lowstate` → policy → `/lowcmd` | policy and checksum checked against real-robot data; node never run on the robot |
| velocity command from the walk controller | `/cmd_vel` from `walk_to_box` → `wbc_node` | desk-tested with the old sender only |
| arm joint targets (`set_arm_targets`) | `/arm_sdk` messages (from `hands_above_batt`) → `wbc_node` blends them in by their weight | not tested |
| torso lean / height command | `/wbc/posture` `[height, roll, pitch, yaw]` | not tested |
| pick, carry and place sequence (`isaac/pick_place.py`) | not ported; the source is in `sim/isaac/` | to do |

**What was checked on the real G1 (2026-11-29).** While NVIDIA's own deployment of this policy held the robot standing, 12 s of `/lowstate` and `/lowcmd` were recorded (`src/g1_wbc/test/g1_wbc_bag.npz`). `src/g1_wbc/test/test_bag.py` shows that:
- the policy in `g1_wbc/policy.py` reproduces the recorded leg and waist targets to about 0.001 rad,
- the gains and motor modes are the recorded ones,
- the `/lowcmd` checksum in `g1_wbc/lowcmd.py` equals the robot's on every checked message.

**What was not checked.** `wbc_node` itself (start ramp, timing, arm blending, damping on a fault) has not run on the robot or in a physics simulator, and nothing walked: the recording is standing only.

**Running it** (first time: robot hanging on the gantry, feet off the ground, one person at the remote):

1. Nothing else may command the motors. Stop NVIDIA's deployment if it runs, and release Unitree's built-in controller (debug mode, L2+R2 on the remote). In this state `/arm_sdk` and `/api/sport/request` have no listener on the robot.
2. Dry run: `docker compose --profile wbc up wbc`, then `ros2 service call /wbc/start std_srvs/srv/Trigger` and look at `/wbc/lowcmd_intended`.
3. Stand, robot hanging: `WBC_ENABLE_MOTION=true docker compose --profile wbc up wbc`, then `/wbc/start`. The node ramps from the measured pose to the policy's stance in 3 s and HOLDs it with the policy off (a balancing policy with the feet in the air kicks). It refuses to start while another publisher is on `/lowcmd`.
4. Lower the gantry until both feet are flat, harness still on, then `ros2 service call /wbc/activate std_srvs/srv/Trigger`: the policy balances. Refused unless in HOLD, or with the pelvis tilted more than 15°. `/wbc/hold` turns the policy off again and ramps back to the stance (raise the gantry first). This is the HOLD → ACTIVE sequence of g1-ctrl-kit's `tools/g1_wbc_real.py`.
5. Two steps forward (policy on): `ros2 topic pub -r 10 -t 20 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.2}}"`. No `/cmd_vel` for 0.5 s means zero velocity.
6. `ros2 service call /wbc/stop std_srvs/srv/Trigger` puts every joint in damping. The node does the same by itself when `/lowstate` is older than 0.1 s or the pelvis tilts more than 40°.

`tools/robot/` has the scripts used on 2026-11-29 (topic list of the robot, bag extraction, an `/arm_sdk` raise test). The model files in `src/g1_wbc/models/` are under the NVIDIA Open Model License (text next to them).

## Walk to the box

With `wbc_node` as the walking controller, `walk_to_box` is unchanged and `wbc` takes the place of `loco_sender` in everything below (`docker compose --profile walk up -d walk_to_box wbc`). `wbc` walks on whatever arrives on `/cmd_vel`, so `walk_to_box` has its own motion switch: without `WALK_ENABLE_MOTION=true` it sends its command to `/walk_to_box/cmd_vel_dry_run` instead of `/cmd_vel`. To walk to a floor marker instead of the box: `python3 /ws/tools/robot/stance_at_marker.py --id 6 --standoff 0.6` (in the shell container) publishes a stance goal in front of the marker, then `ros2 service call /walk_to_box/start_stance std_srvs/srv/Trigger`. The `loco_sender` text describes the alternative with Unitree's built-in walking.

### Floor marker, then the near edge of the batt

All in the table frame: the tripod places itself from table marker 1 (`aruco_tripod`, TF `table → tripod_camera_optical_frame`), `object_detector` fits the batt in that frame, and the robot is placed from floor marker 6 by the head camera (`localizer`).

```
$R up -d --no-deps tripod_camera aruco_tripod aruco_head localizer       # plus object_detector (GPU image, see below)
$R run --rm shell python3 /ws/tools/robot/go_to_batt.py --no-floor --dry-goal   # print the goal only
$R run --rm shell python3 /ws/tools/robot/go_to_batt.py                          # walk (wbc + walk_to_box running)
```

1. Stance goal on marker 6 (`--floor-standoff 0.0`), `start_stance`, wait for ARRIVED. `--no-floor` skips it.
2. The batt: 5 fresh fits from `/object_detector/details` (`--samples`), median centre, every fit within 3 cm (`--max-spread`) or no walk. The published `/object_detector/batt_pose` is turned in 90° steps so its x points along the table's +x and does not say which side is the 49 cm one; the script takes the long side from the un-turned camera-frame pose in `~/details` (the fit's x is `BATT_SIZE[0]`) through TF.
3. Of the four edge middles, the one nearest to the robot. Goal: 0.35 m (`--standoff`) out from it along the edge's normal, facing the batt square to that edge. `start_stance`, wait for ARRIVED.

Moves only with `WALK_ENABLE_MOTION=true` on `walk_to_box` and `wbc` balancing. Any `walk_to_box` stop ends the script; Ctrl+C calls `/walk_to_box/stop`; a teleop key stops the walk. `walk_to_box` refuses a goal inside its keep-out zones (box at `fixed_box_pose` + `keepout_m`, table outline + `table_keepout_m`) and the script prints why. The table outline in `layout.yaml` is an estimate from photos.

`object_detector` needs torch and a GPU: the compose service builds `docker/Dockerfile` target `detection`, and `compose.jazzy.yaml` does not cover it (the Jazzy image has no torch). For the box pose from the rim stickers, run it with `box_pose_topic: /box_markers/box_pose` and start `box_markers` on the tripod (`BOX_MARKERS_ARGS`, see compose.yaml).

`g1_navigation` brings the robot to a stand-off pose in front of the box, using `/localizer/robot_pose` and the detector's box pose. **It has never run on the real robot.** It was tested only in the closed-loop desk test below.

Two nodes, both in the compose profile `walk` (a plain `docker compose up` doesn't start them):

- **`walk_to_box`** computes the goal and a velocity command. It never talks to the robot.
  - **Goal:** `torso_link` stands `standoff_m` (0.50 m) from one outer face of the box and looks at the box centre. The box is nearly square, so its yaw is used only modulo 90°. `approach` picks the face: `auto` (the face nearest to the robot when the walk starts) or `+x`, `-x`, `+y`, `-y` in table axes. If that pose is inside the table's keep-out zone, it is moved straight back until it is clear.
  - **Box pose:** `goal_source: detection` reads `/object_detector/box_pose` (`PoseStamped`, any frame TF can bring into `table`) and fixes the goal when the walk starts. `goal_source: fixed` uses `fixed_box_pose` from `params.yaml`, which is a placeholder until someone measures the box.
  - **Controller:** a P controller on position and heading (the one from the Isaac Sim demo). It stops inside 5 cm and 5°, and walks again at most twice if the robot settled worse than 8 cm or 6°.
  - **Output:** `/cmd_vel` (`geometry_msgs/Twist`, robot frame: `linear.x` forward and `linear.y` left in m/s, `angular.z` counter-clockwise in rad/s). It is zero unless the state is `WALKING`. `/walk_to_box/cmd_vel_intended` shows what it would command, also while idle.
  - **Limits:** 0.25 m/s forward, 0.15 m/s backward and sideways, 0.40 rad/s, 0.5 m/s² and 1.5 rad/s² (all in `params.yaml`).
- **`loco_sender`** turns `/cmd_vel` into requests for Unitree's built-in walking controller. It is the only node that can move the robot, and it is a dry run unless it was started with `WALK_ENABLE_MOTION=true`. As a dry run it has no publisher on the robot's topic and shows the request on `/loco_sender/dry_run_request` instead.
  - **Request:** `unitree_api/Request` on `/api/sport/request`, `header.identity.api_id = 7105` (SetVelocity), `parameter = {"velocity": [vx, vy, wz], "duration": 1.0}`, sent at 10 Hz. This is what `LocoClient::SetVelocity` does in Unitree's `unitree_ros2` (`example/src/include/g1/g1_loco_client.hpp`). The API id and the service name `sport` are the same in `unitree_sdk2`.
  - **Other walking controllers:** replace this node and keep `/cmd_vel`. NVIDIA's GR00T Decoupled WBC, for example, takes `navigate_cmd = [vx, vy, wz]` inside its msgpack goal message on `ControlPolicy/upper_body_pose`. No sender for it exists here.

**The command goes to zero when** (the reason is in `/walk_to_box/state` and `/diagnostics`):

| Reason | Rule (defaults) |
|---|---|
| goal reached | inside 5 cm and 5° |
| `operator` | `/walk_to_box/stop` was called. `/loco_sender/stop` also blocks the sender until `/loco_sender/resume` |
| `pose_stale` | no `/localizer/robot_pose` for 0.5 s |
| `pose_jump` | the pose stepped by more than 8 cm or 8° between two messages (the localizer re-anchored) |
| `fix_stale`, `fix_unknown` | no marker fix for 10 s, or no localizer diagnostics for 3 s. Half speed after 2.5 s without a fix |
| `blind_travel` | more than 1.0 m commanded without a fresh marker fix |
| `pose_frozen` | 0.3 m commanded without a fix and the pose did not follow (odometry missing) |
| `goal_stale`, `goal_moved` | the box pose was older than 5 s at the start, or a later detection is 15 cm away from the first |
| `goal_too_far` | the goal is more than 3 m away |
| `keepout` | `torso_link` is closer than 0.35 m to the box's outer face or 0.20 m to the table outline. The speed toward both is also limited so that it reaches zero at that line |
| `timeout`, `diverging` | not there after 60 s, or 0.3 m further from the goal than it already was |
| shutdown | `docker compose stop` of either node sends a zero command first |
| silence | no `/cmd_vel` for 0.5 s: the sender sends zero. If the sender dies, the robot should stop when the 1 s `duration` of the last request runs out (not checked on hardware) |

After any stop the robot stays stopped until `/walk_to_box/start` is called again.

### On the robot

Before enabling motion:

1. Clear 2 m around the robot. One person holds the remote, ready to take over or to put the robot in damping mode, and one stands at the laptop.
2. The robot stands in its normal walking mode and walks with the remote. Otherwise the request is rejected, and `loco_sender` logs the error code.
3. Localization is good: `ros2 topic echo /diagnostics` shows `localizer` as `localized`, and `/localizer/robot_pose` moves the right way when the robot is walked a step with the remote (this checks the odometry topic, see above).
4. Start it as a dry run and look at the goal and the command:
   ```
   docker compose --profile walk up -d walk_to_box loco_sender
   docker compose run --rm shell
   ros2 topic echo /walk_to_box/state                 # not_ready must be empty, goal and dist_m plausible
   ros2 topic echo /walk_to_box/goal_pose --once      # the stand-off pose in the table frame
   ros2 topic echo /walk_to_box/cmd_vel_intended      # direction and size of the first command
   ```
   Without the detector, measure `fixed_box_pose` and use `WALK_GOAL_SOURCE=fixed docker compose --profile walk up -d walk_to_box`.
5. Still as a dry run, call `ros2 service call /walk_to_box/start std_srvs/srv/Trigger` and check `/loco_sender/dry_run_request`. Then call `ros2 service call /walk_to_box/stop std_srvs/srv/Trigger`.
6. Enable motion and walk. For the first runs lower `vx_max`, `vy_max` and `wz_max` in `params.yaml`:
   ```
   WALK_ENABLE_MOTION=true docker compose --profile walk up -d loco_sender
   ros2 service call /walk_to_box/start std_srvs/srv/Trigger
   ros2 service call /walk_to_box/stop std_srvs/srv/Trigger      # stop at any time
   ```
   `docker compose --profile walk stop loco_sender walk_to_box` also stops the robot.

Never tested on hardware. Check in this order:

- **Request format on this firmware.** Does the robot accept SetVelocity on `/api/sport/request` in its walking mode, and are the axes and units as assumed (x forward, y left, rad/s counter-clockwise)? Try 0.1 m/s forward first.
- **`duration`.** Does the robot stop by itself 1 s after the last request? Kill `loco_sender` with `docker kill` while the robot turns on the spot to see.
- **Remote priority.** Whether the remote's sticks override API velocity requests is not known.
- **Tracking.** How well the built-in controller follows small commands (`v_floor` is 0.05 m/s), how far it coasts, and whether it steps in place at zero. The tolerances come from simulation.
- **Markers in view.** The head camera looks 47.6° down and sees table-top markers only from about 0.2 to 0.8 m in front of the robot. Further away the pose runs on odometry, and the walk stops after 10 s or 1 m without a fix.
- **Waist.** The heading is `torso_link`'s. The pelvis applies the velocity, so the waist yaw joint must stay near zero.
- **Body size.** The keep-out distances are for the `torso_link` origin. Arms held forward reach further.

### Closed-loop desk test

`sim_walk.env` adds `sim_robot`. It listens to the same requests as the real robot, moves a simulated pose (slower than commanded, with lag), and feeds the odometry and the synthetic head camera. So localizer, controller and sender run in a loop without a robot.

```
docker compose build
docker compose --env-file sim_walk.env up -d
docker compose --env-file sim_walk.env run --rm shell ros2 run g1_navigation walk_desk_test
docker compose --env-file sim_walk.env down
```

`walk_desk_test` plays the detector and the operator. It walks from several start poses, triggers each stop rule, and prints PASS or FAIL per scenario. Its groups are `converge` and `stops` (the default), `fixed` (needs `WALK_GOAL_SOURCE=fixed`) and `watch` (logs one walk while you stop or kill a container). Unit tests: `colcon test --packages-select g1_navigation`.

## Hands above the batt

`g1_manipulation` has one operator node, `hands_above_batt` (compose profile `arm`, not started by a plain `docker compose up`). When `walk_to_box` reports `ARRIVED`, its terminal says `Robot is near the box (0.52 m from the face). Press Enter to move the hands above the batt.` Enter moves both hands to an approach pose: palms down, fingers forward, the palm centres 0.24 m apart left and right of the batt centre, 0.12 m above the batt top. A second Enter brings the arms back the way they came and hands them back to Unitree's controller. Nothing else: no descent, no grasp, no press. **It has never run on the real robot.** It was tested only in the desk test below.

- **Method:** numeric IK for both 7-DoF arms (`kin.py`: numpy forward kinematics, Jacobian and damped least squares from the URDF, ported from the development repo), then a minimum-jerk joint trajectory sent on Unitree's `arm_sdk`. No MoveIt.
- **Target:** the latest `/object_detector/batt_pose`. If none is fresh, the box centre from `/object_detector/box_pose`, and the terminal says so. Both are brought into the robot frame with `/localizer/robot_pose` and the measured waist angles.
- **Command:** `unitree_hg/LowCmd` on `/arm_sdk` at 50 Hz, 14 arm joints and 3 waist joints: `q`, `dq 0`, `kp 60`, `kd 1.5` (waist × 4), and `motor_cmd[29].q` as the blend weight. This is Unitree's `g1_arm_sdk_dds_example.cpp`. The waist is held at its measured angles. `tau` carries a gravity feed-forward from the URDF masses (as Unitree's `xr_teleoperate` does); `gravity_ff_scale: 0.0` gives the example's `tau 0`, and then the model says the palms hang about 0.10 m low.
- **Path:** if the straight joint-space path would take a hand through the box, the hands are raised close to the body first, or the arms are spread, raised outside the box outline and brought in over the box. With the arms hanging at the close stand-off it is the second: the fingertips swing about 0.55 m out to each side of the robot's centre line, so keep that space free.

**The move is refused, with the reason in the terminal, if:**

| Check | Rule (defaults) |
|---|---|
| walking | the walking state is not `ARRIVED`, or its command is not zero (`ARM_REQUIRE_ARRIVED=false` skips the wait for bench tests, but never moves while the robot walks) |
| data | no `/lowstate` for 0.5 s, robot pose older than 1 s, batt and box pose both older than 10 s |
| reach | the IK does not bring both palms within 3 mm and 2°: `out of reach: batt centre is 0.82 m ahead of torso_link, the palms reach 0.50 m at this height: move 0.35 m closer` |
| joint limits | a joint would come closer than 0.05 rad to its URDF limit |
| clearance | no path keeps the hands 3 cm above the batt top while they are over the box |
| posture | `torso_link` more than 15° off upright, a waist joint beyond 0.5 rad |

While it moves: every joint stays at or below 0.4 rad/s, the trajectory starts from the measured angles, and the weight ramps 0 → 1 in 1 s. A joint more than 0.30 rad from its command for 0.3 s stops the move and holds the measured angles until Enter; if `/lowstate` stops, the last command is held. Ctrl-C and `docker compose stop` ramp the weight to 0 over 5 s wherever the arms are (they sink to their rest pose meanwhile).

### Reach

Measured with the IK (`test_plan.py`): the palm centres reach **0.50 m** ahead of `torso_link` at the approach height, 0.59 m with the waist leaning 0.35 rad. The batt centre is 0.32 m behind the box's outer face, so:

| `torso_link` to the box face | Result |
|---|---|
| 0.50 m (the walk's default) | batt centre 0.82 m ahead: refused, 0.35 m too far |
| up to 0.18 m | hands above the batt centre |
| up to 0.27 m | only with `max_waist_pitch_rad: 0.35` (the waist leans as far as needed; balance not tested) |

So the default stand-off does not work. Three opt-in ways, none tested on the robot:

- **`close_standoff.env`**: the walk stops 0.15 m from the face (± 5 cm) and the hands stop short of the centre instead of refusing if that was a few cm too far. At 0.15 m the toes are 0 to 8 cm from the face, the walk's box keep-out is as good as off, the head camera sees no marker for the last 0.25 m (odometry only), and the hanging hands are next to the box face.
- **`out_of_reach: shorten`** (`ARM_OUT_OF_REACH=shorten`) at the default stand-off: the hands go to the approach height, 0.35 m short of the batt centre. The robot would then have to walk the rest with its arms raised, which nothing here does.
- **`forward_offset_m`** (negative) or **`max_waist_pitch_rad`** in `params.yaml` to trade the centre or the upright waist for distance.

### On the robot

1. The robot stands in its walking mode, `walk_to_box` has arrived, and nobody stands within arm's length. One person holds the remote.
2. Dry run first. It prints the targets, the reach, the path and the joint targets, and plays the command on `/hands_above_batt/arm_sdk_intended`. Nothing goes to the robot:
   ```
   docker compose --profile arm run --rm hands_above_batt
   ```
3. Enable motion. Enter moves, Enter returns, Ctrl-C releases the arms where they are:
   ```
   ARM_ENABLE_MOTION=true docker compose --profile arm run --rm hands_above_batt
   ```
   With the close stand-off, name the env files for both the walk and the arms:
   ```
   docker compose --env-file .env --env-file close_standoff.env --profile walk up -d walk_to_box loco_sender
   ARM_ENABLE_MOTION=true docker compose --env-file .env --env-file close_standoff.env --profile arm run --rm hands_above_batt
   ```
   Without a terminal: `docker compose --profile arm up -d hands_above_batt`, then `ros2 service call /hands_above_batt/move std_srvs/srv/Trigger` and `/hands_above_batt/return`. `/hands_above_batt/state` has the state, the weight and the last refusal.

Never tested on hardware. Check in this order:

- **Does `arm_sdk` take the command at all** in the robot's current mode, and with these joint indices? Start with `max_joint_speed: 0.2` and `ARM_REQUIRE_ARRIVED=false` away from the box.
- **Feed-forward sign and size.** With `gravity_ff_scale: 0.0` the hands should end about 0.10 m low; with `1.0` close to the target. If they end lower with `1.0`, the sign is wrong on this firmware: set it to `0.0`. `hand_mass_kg` is 0.54 (the Inspire URDF says 0.19).
- **Waist.** The waist joints are commanded with `kp 240` and a feed-forward of about 16 N m. If the waist is locked or the balance suffers, set `max_tau_ff_waist: 0.0`.
- **Release.** What the robot does while the weight ramps down with the arms raised, and what it does if this node is killed with the weight at 1 (`docker kill`): not known.
- **Walking with the weight at 1**, and whether `arm_sdk` needs a particular mode, are community claims that were not checked.
- **Localizer height.** The hand height comes from the z of `/localizer/robot_pose` and of the batt pose in the table frame. Compare the printed palm targets with a tape measure before the first move.

### Desk test

`sim_arm.env` runs two services on loopback in their own ROS domain: `sim_arm` (follows `/arm_sdk`, plays `/lowstate`, a PD joint under gravity) and `hands_above_batt`. `arm_desk_test` plays the walking state, the localizer and the detector, triggers the node through its services and checks the hands with its own forward kinematics.

```
docker compose build
docker compose --env-file sim_arm.env up -d sim_arm hands_above_batt
docker compose --env-file sim_arm.env run --rm shell ros2 run g1_manipulation arm_desk_test
docker compose --env-file sim_arm.env down
```

Name the two services: a plain `up` would also start the localizer, whose pose the test replaces. Other groups: `arm_desk_test dry` (start the node with `ARM_ENABLE_MOTION=false` first), `watch` (holds the hands up while you `docker compose stop hands_above_batt`) and `play` (only plays the robot's side, so the terminal can be tried: start only `sim_arm`, then `docker compose --env-file sim_arm.env run --rm hands_above_batt` in a second terminal). Unit tests: `colcon test --packages-select g1_manipulation`.

## Force-limited levelling press & force map (`g1_manipulation`)

Pure-numpy control and inspection modules ported from the simulation repo (`disrupt-ctrl`), ready to bind to a hardware `RobotIO` adapter (via `/arm_sdk`, `/lowstate` `tau_est`, and Inspire hand force read-outs):

- **`g1_manipulation/level_press.py`** (`LevelPress`, `LevelPressCfg`, `RobotIO`): presses an uneven/proud batt across a 7-point grid (3 left/right rows + centre) to ≥ 5 mm below the box plane without exceeding arm-force (`tau_est` minus URDF gravity model, tared per point; defaults 24 N stop / 30 N abort) or curled-finger overload limits (600 / 800 of 1000).
- **`g1_manipulation/force_map.py`** (`GridPress`, `MapCfg`, `press_metrics`, `flag_cells`, `g1_grid`, `g1_records`): probes the seated batt across an 8-point reachable grid (like a 3D printer's bed-levelling mesh) and flags cells with low force or low contact height compared to a saved sound-batt reference map.

Unit tests (no robot / no simulator): `colcon test --packages-select g1_manipulation` (`test_plan.py`, `test_level_press.py`, `test_force_map.py`).

## Camera alignment helper (standalone)

To put the shared USB tripod webcam back in the same repeatable position and angle before VLA training or inference (without needing ROS 2 or Docker):

```bash
python3 src/g1_cameras/g1_cameras/camera_align.py --camera /dev/video0
# or inside ROS 2: ros2 run g1_cameras camera_align
```

- **Record:** Pick your webcam (`0` or `1`), click any visible ArUco markers directly in the video feed (default `DICT_4X4_50`, editable per-marker size in mm — defaults to measured `144 mm` for IDs `0, 1, 6, 7` and `60 mm` for `2–5`), enter a preset name, and click **Record Position**. Saved to `src/g1_bringup/config/camera_positions.json` (plus optional ghost snapshots in `camera_positions_refs/`).
- **Align:** Select a saved name in the dropdown. The display draws the saved target boxes on the live feed and shows live **Left/Right**, **Closer/Back**, **Up/Down** (cm) and **Pan/Tilt/Roll** (deg) cues plus a toggleable ghost overlay until the HUD turns green. Uses `src/g1_bringup/config/tripod_intrinsics.yaml` automatically.

## Tests

```
docker compose run --rm shell bash -c "cd /ws && colcon test --packages-select g1_localization g1_robot && colcon test-result --verbose"
```

## Notes

- **Image bandwidth.** 1080p bgr8 is 6 MB per frame and goes between containers over DDS. `tripod_camera.fps` is 10 by default. If images drop, raise the kernel socket buffers on the host (`sudo sysctl -w net.core.rmem_max=33554432`) or lower the fps.
- **Clocks.** The robot's and the laptop's clocks aren't synchronised, so nodes stamp with the laptop's clock and use the latest TF rather than image timestamps.
- **Config changes.** `src/g1_bringup/config/` is mounted at `/config`. Edit it, then `docker compose restart <service>`. Code changes need `docker compose build`.
- **Unicast discovery.** If multicast discovery doesn't reach the robot, set `DDS_PEERS=192.168.123.161,192.168.123.164` in `.env` (CycloneDDS unicast peers, see `docker/entrypoint.sh`).
