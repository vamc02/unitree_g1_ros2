# displacement_master: the friend's laptop (no PyTorch)

Branch of `displacement`. This laptop runs everything except the YOLO object detector. The detector
runs on the second laptop (branch `displacement_slave`) and its topics arrive over the network.

Not run yet in this split: nothing here has been tried with two laptops on the robot network.

## What runs where

| Runs here (master) | Runs on the other laptop (slave) |
|---|---|
| robot description, joint states, odometry | `object_detector` only (GPU image with PyTorch) |
| tripod camera -> `/tripod_camera/image_raw`, `/tripod_camera/camera_info` | |
| `aruco_tripod` (TF `table` -> tripod camera), `aruco_head`, `localizer` | |
| `box_markers` -> `/box_markers/box_pose`, `~/opening`, `~/outer` (rim stickers, OpenCV only) | |
| `walk_to_box`, `wbc`, `hands_above_batt`, the displacement steps | |

## What the slave needs from here, and what it sends back

- It subscribes to `/tripod_camera/image_raw`, `/tripod_camera/camera_info`, `/box_markers/box_pose`
  and TF (`table` -> `tripod_camera_optical_frame`).
- It publishes `/object_detector/batt_pose` (PoseStamped, the batt centre; table frame when TF exists),
  `/object_detector/box_pose`, `/object_detector/detections` and `/object_detector/details` (JSON;
  `batt_pose.where` is `on_rim`, `seated` or `beside`).
- `hands_above_batt` already reads `/object_detector/batt_pose` (`batt_pose_topic` in `params.yaml`).

## Start (one command)

```
tools/robot/real_pipeline.sh
```

`.env` sets `COMPOSE_FILE=compose.yaml:compose.jazzy.yaml`, `COMPOSE_PROFILES=tripod,box_markers`,
`BOX_MARKERS_ARGS`, `WALK_KEEPOUT_M=0.15`, and `DDS_INTERFACE=192.168.123.222`, so plain `docker compose`
uses the Jazzy overlay automatically without `-f` flags (e.g. `docker compose run --rm teleop`,
`docker compose run --rm gui rviz2 -d /config/driver.rviz`).

`tools/robot/real_pipeline.sh` runs stages 0–3 automatically (preflight, head camera on PC2, cameras +
`tripod_compress` JPEG publisher + markers + localiser + box from rim stickers, parallel topic check), then
prompts `yes` before each physical motion step (gantry stand `/wbc/start`, balance `/wbc/activate`, walk to
batt `go_to_batt.py`, `hands_above_batt`). Add `--plan` to print the commands without running anything.

It names every service it starts with `--no-deps` so a running live `wbc` is never recreated. If `wbc` was
left running in dry-run mode (`enable_motion=false`), the script detects it and offers to stop and recreate
it with motion enabled. Stage 7 (pick / carry / place) is not ported yet; the script says so and stops there.

## Check that the split works

```
ros2 topic hz /box_markers/box_pose          # from this laptop: the stickers are read (needs 2 in view)
ros2 topic hz /object_detector/batt_pose     # from the slave: about 3 Hz when a batt is in view
ros2 topic echo /object_detector/batt_pose --once
```

If `batt_pose` does not arrive: both laptops need the same `ROS_DOMAIN_ID` (0), an address on
192.168.123.x, and the compressed tripod images must reach the slave
(`ros2 topic hz /tripod_camera/image_raw/compressed` there). `tripod_compress` is started automatically
under the `tripod` profile (and in `real_pipeline.sh` stage 2) to publish JPEG frames at up to 5 Hz
(~0.25 MB/frame instead of 6 MB raw).

## Known limits

- The rim stickers need about 40 px in the tripod image: camera 1.3-1.5 m from the box, looking down.
- With no table marker in view there is no TF `table` -> camera and both poses come in the camera frame.
- The 5 cm keyboard steps themselves are still only a brief (`TASK_displacement.md`).
