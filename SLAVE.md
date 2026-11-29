# displacement_slave: this laptop runs only the object detector

Branch of `displacement`. The other laptop (branch `displacement_master`, no PyTorch) runs the robot
nodes, the tripod camera and the ArUco nodes. This laptop takes the camera images from the network, runs
the YOLO batt and slot models on its GPU and publishes the batt pose back.

Not run yet in this split: this laptop has so far only listened on the robot network, never published.

## Topics

| Direction | Topic | From / to |
|---|---|---|
| in | `/tripod_camera/image_raw`, `/tripod_camera/camera_info` | tripod camera node on the master |
| in | `/box_markers/box_pose` | box from the rim stickers, on the master (`box_pose_topic` in `params.yaml`) |
| in | TF `table` -> `tripod_camera_optical_frame` | `aruco_tripod` on the master |
| out | `/object_detector/batt_pose` | batt centre, PoseStamped; table frame when TF exists, else camera frame |
| out | `/object_detector/box_pose` | repeats the sticker box pose while it is fresh, else the slot-mask pose |
| out | `/object_detector/detections`, `/object_detector/details` | 2D detections; JSON with `batt_pose.where` = `on_rim` / `seated` / `beside` |

The debug image is switched off on this branch (`publish_debug_image: false`): it is 6 MB a frame.

## Start (Windows laptop: Docker runs inside WSL, so `wsl-docker`)

```
cd /mnt/c/Users/Roman/Repositories/<this checkout>
wsl-docker compose up -d
wsl-docker compose logs -f
```

No build is needed: `compose.slave.yaml` mounts the `g1_object_detection` sources over the copy in the
existing `unitree_g1_ros2:detection` image (a full rebuild needs internet for apt and failed on
2026-11-29 while this laptop was on the robot network). Checked offline: the node starts with the new
code and loads both models. The camera topic names can be set in `.env` (`IMAGE_TOPIC`,
`CAMERA_INFO_TOPIC`; defaults `/tripod_camera/image_raw` and `/tripod_camera/camera_info`).

Subscribing to the 1080p image pulls about 60 MB/s (10 frames of 6 MB) across the robot network. Agree
with the master first, or have the master lower the tripod camera rate.

`.env` sets `COMPOSE_FILE=compose.slave.yaml`, so these commands can only start the detector. Do NOT
run `compose.yaml` from this laptop while the master runs: it would publish a second `/tf`,
`/joint_states` and `/odom`.

Before starting, check the address of this laptop on the robot network and put it in `.env`
(`DDS_INTERFACE`, 192.168.123.99 on 2026-11-29).

## Check

```
wsl-docker compose exec object_detector bash -lc "source /ws/install/setup.bash; ros2 topic hz /tripod_camera/image_raw"
wsl-docker compose exec object_detector bash -lc "source /ws/install/setup.bash; ros2 topic echo /object_detector/batt_pose --once"
```

The node logs `first image: 1920x1080 ...` when images arrive. No images: same `ROS_DOMAIN_ID` on both
laptops, both on 192.168.123.x, and try `DDS_PEERS=192.168.123.222` in `.env`.

## Known limits

- About 0.28 s per frame on this GPU with the crop pass; `max_rate` is 5 Hz.
- 1080p frames are 6 MB each over the network; if they drop, lower the tripod camera rate or resolution
  on the master.
- The batt pose needs a box pose first. Without fresh stickers (`box_pose_max_age` 1 s) it falls back to
  the slot-mask box pose, which was several cm off in the tripod pictures.
- `box_pose_topic` was checked for syntax and in an offline run on three pictures, not under ROS.
- The 5 cm keyboard steps themselves are still only a brief (`TASK_displacement.md`); they run on the master.

## Images arrive compressed (added 2026-11-29)

The raw 1080p image never arrived whole on this laptop: 6 MB a frame, 60 MB/s, and only about 15 MB/s got
through the robot network. The detector therefore reads JPEG frames from `<IMAGE_TOPIC>/compressed`
(`IMAGE_COMPRESSED=true` is the default in `compose.slave.yaml`; set it to `false` for raw). The master
must run `python3 /ws/tools/robot/image_compress.py` (about 0.25 MB a frame, at most 5 Hz).

`compose.slave.yaml` also sets a 32 MB DDS receive buffer. For that to take effect in WSL, once per boot:

```
wsl -u root sysctl -w net.core.rmem_max=134217728 net.ipv4.ipfrag_high_thresh=268435456
```

Checked offline in Docker (fake camera -> image_compress.py -> detector): the detector logs `first image`
and publishes `~/details`. Not yet seen working across the two laptops.
