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

## Start (same commands as before; `.env` on this branch adds the box_markers profile)

```
docker compose -f compose.yaml -f compose.jazzy.yaml up        # or plain `docker compose up` with the Humble image
```

`.env` here differs from `displacement` in two lines: `COMPOSE_PROFILES=tripod,box_markers` and
`BOX_MARKERS_ARGS` (points `box_markers` at the tripod camera). `DDS_INTERFACE` is still this laptop's
address, 192.168.123.222.

## Check that the split works

```
ros2 topic hz /box_markers/box_pose          # from this laptop: the stickers are read (needs 2 in view)
ros2 topic hz /object_detector/batt_pose     # from the slave: about 3 Hz when a batt is in view
ros2 topic echo /object_detector/batt_pose --once
```

If `batt_pose` does not arrive: both laptops need the same `ROS_DOMAIN_ID` (0), an address on
192.168.123.x, and the tripod images must reach the slave (`ros2 topic hz /tripod_camera/image_raw`
there). A 1080p frame is about 6 MB; the tripod camera publishes at 10 Hz and the detector takes at
most 5 per second.

## Known limits

- The rim stickers need about 40 px in the tripod image: camera 1.3-1.5 m from the box, looking down.
- With no table marker in view there is no TF `table` -> camera and both poses come in the camera frame.
- The 5 cm keyboard steps themselves are still only a brief (`TASK_displacement.md`).

## The whole sequence, stage by stage: `tools/robot/real_pipeline.sh`

```
tools/robot/real_pipeline.sh                 # print the plan, run nothing
tools/robot/real_pipeline.sh --go            # stage by stage, DRY RUN: nothing moves the robot
tools/robot/real_pipeline.sh --go --motion   # the same with the walking and arm motion switches on
```

Enter runs a stage, `s` skips it, `q` quits; everything that starts a controller or moves the robot asks
for a typed `yes` first. Stages: 0 preflight, 1 head camera, 2 cameras + markers + localiser + box from the
rim stickers, 3 topic check (including `/object_detector/batt_pose` from the other laptop), 4 `wbc` stand
and balance, 5 walk to the batt (`go_to_batt.py`), 6 hands above the batt, 7 pick / carry / place, which is
NOT ported: the script says so and stops there.

It names every service it starts and never recreates a running `wbc`. Checked: syntax and the printed
plan. Not checked: any `--go` run, on or off the robot.

## JPEG copy of the tripod image for the second laptop

The raw 1080p image (6 MB a frame) does not get through the robot network to the second laptop: on
2026-11-29 no whole frame arrived. Run this here, next to the camera (stage 2 of `real_pipeline.sh` does it):

```
docker compose -f compose.yaml -f compose.jazzy.yaml run -d --rm --name tripod_compress shell python3 /ws/tools/robot/image_compress.py
```

It publishes `/tripod_camera/image_raw/compressed` (JPEG, about 0.25 MB a frame, at most 5 Hz), which the
detector on the second laptop reads. Stop it with `docker stop tripod_compress`.
