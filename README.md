# unitree_g1_ros2

ROS 2 Humble pipeline for the G1 at the insulation table, run with Docker Compose (one container per node):

- **Localization:** ArUco markers seen by the tripod webcam and the G1 head camera, plus the G1's own odometry.
  The result is the robot's pose and the table's pose in one TF tree.
- **Object detection:** two fine-tuned YOLO26s-seg models find the wool batt and the opening of the timber box.
- **Later (not in this repo yet):** a detection becomes a goal pose and the robot plans a hand motion to it.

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
| `g1_robot` | `joint_state_node`, `odometry_node`, `description.launch.py` | `/lowstate` → `/joint_states`, the G1 odometry → `/odom` + TF `odom → pelvis`, URDF via robot_state_publisher, head camera optical frame |
| `g1_cameras` | `tripod_camera_node` | Tripod USB webcam → `/tripod_camera/image_raw` + `camera_info` |
| `g1_localization` | `aruco_node` (×2: `aruco_tripod`, `aruco_head`), `localizer_node`, `synthetic_camera` | Marker poses, `table → odom`, robot/table poses. `synthetic_camera` is for desk tests |
| `g1_object_detection` | `object_detector_node` | Wool batt and box opening (YOLO26s-seg) → `/object_detector/detections`: see its [README](src/g1_object_detection/README.md) |
| `g1_bringup` | `workcell.launch.py` | `config/params.yaml` (every node's parameters), `layout.yaml`, `tripod_intrinsics.yaml` |
| `third_party/unitree_msgs` | | `unitree_go`, `unitree_hg`, `unitree_api` messages, copied from `~/code/unitree_ros2` (BSD-3) |

`layout.yaml` and `tripod_intrinsics.yaml` are copies from `~/code/workcell_markers`. The marker maths in `g1_localization/markers/` is copied unchanged from there.

## Run on the robot

1. Start the head camera on the robot's PC2:
   ```
   cd ~/code/unitree_ros2 && ./g1_camera.sh start-hd
   ```
2. Check `.env`:
   - `DDS_INTERFACE`: the laptop's G1-network address, `192.168.123.99` on `enp2s0`.
   - `TRIPOD_DEVICE`: the tripod webcam's device path.
   - `COMPOSE_PROFILES=tripod`: starts the tripod nodes. Clear it to run without the webcam.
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

## Desk test (no robot, no webcam)

```
docker compose --env-file sim.env up -d
docker compose --env-file sim.env run --rm shell ros2 topic echo /localizer/robot_pose --once
docker compose --env-file sim.env run --rm shell \
    ros2 param set /synthetic_camera torso_in_table "[0.9, 2.3, -0.05, -95.0]"   # "move" the robot
docker compose --env-file sim.env down
```

`synthetic_camera` renders the markers as the head camera would see them from `torso_in_table`. The pose must come back out on `/localizer/robot_pose`: there the orientation is a quaternion, and `torso_in_table` gives yaw in degrees. It runs on loopback (`DDS_INTERFACE=lo`, `ROS_DOMAIN_ID=42`), so it can't reach the robot.

## Tests

```
docker compose run --rm shell bash -c "cd /ws && colcon test --packages-select g1_localization g1_robot && colcon test-result --verbose"
```

## Notes

- **Image bandwidth.** 1080p bgr8 is 6 MB per frame and goes between containers over DDS. `tripod_camera.fps` is 10 by default. If images drop, raise the kernel socket buffers on the host (`sudo sysctl -w net.core.rmem_max=33554432`) or lower the fps.
- **Clocks.** The robot's and the laptop's clocks aren't synchronised, so nodes stamp with the laptop's clock and use the latest TF rather than image timestamps.
- **Config changes.** `src/g1_bringup/config/` is mounted at `/config`. Edit it, then `docker compose restart <service>`. Code changes need `docker compose build`.
