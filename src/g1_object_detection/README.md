# g1_object_detection: wool batt and box opening (YOLO26s-seg) + box and batt poses

`object_detector_node` finds the wool batt and the opening of the timber box in a camera image. It also publishes where the box and the batt are, in the table frame, for walking to the box.

## The model

Two fine-tuned YOLO26s-seg networks, one class each. The weights are in `src/g1_bringup/config/models/` (23 MB each, mounted at `/config/models` in Docker).

| Class | Weights | What it finds | Default threshold |
|---|---|---|---|
| `batt` | `batt.pt` = `batt_rs_yolo26s` (sha256 `e1665fd9…`) | the glass-wool batt: lying on the box, carried, or seated in it | 0.40 |
| `slot` | `slot.pt` = `slot_short_yolo26s` (sha256 `4b35a018…`) | the clear opening of the box (the inner rim, also under a batt), filled or empty | 0.50 |

- Trained on labelled 1920 × 1080 frames of the tripod camera and of a phone, at `imgsz` 640, with ultralytics 8.4.220.
- **`slot.pt` was replaced on 2026-11-28** by `slot_short_yolo26s`: `slot_yolo26s` fine-tuned on two phone videos of the real **short** box (52.5 × 50.5 cm opening). On 16 held-out frames of those videos:
  - slot found: old 11/16, new 16/16
  - mean slot mask IoU: old 0.62, new 0.94
  - false slots: old 5, new 0
  - On the old slot validation images, mask mAP50-95 went from 0.92 to 0.90.
- The old weights (sha256 `5f4185f9…`) are in git history.
- `batt.pt` is unchanged. A retrained `batt_short_yolo26s` exists, but on the old validation images it scored lower (mask mAP50-95 0.86 → 0.80).
- Not tested yet on the head camera (`/camera/color/image_raw`), and not on a tripod view of the short box.

Code (none of it imports ROS except the node):
- `detector.py`: loads the models and runs them. `Detector.run()` adds the 3D step.
- `geometry.py`: mask → 4 corners → pose in the image.
- `pose3d.py`: the box pose from the slot corners (PnP), and the batt cuboid fit.
- `object_detector_node.py`: the ROS side.

## How the poses are found

1. **Box.** The opening is a flat 52.5 × 50.5 cm rectangle at the frame top. The 4 corners fitted to the best slot mask give the box pose in the camera by PnP (IPPE), using the intrinsics from `camera_info`.
   - A slot whose corners don't fit a rectangle of that shape is rejected (`max_reproj_rel`). That rejects the old 120 cm box (0 of 20 tripod frames gave a pose) and badly cut masks.
2. **Batt.** A 52 × 50 × 12 cm cuboid is fitted in the box frame, so that its outline matches the union of the batt masks over the box (pattern search on IoU). Three cases are tried:
   - lying on or above the frame top (x and y free)
   - seated in the opening (centred)
   - lying beside the box, on the surface the box stands on
3. **Into the table frame.** Both poses go into `table` through TF (`table → tripod_camera_optical_frame`, or the robot chain for the head camera). They are then levelled to a pure yaw.
4. **Crop pass (optional, `crop_pass`).** The models run again on a square crop around the box. This was meant for a small box in a wide view, where YOLO shrinks the whole frame to 640 px. It is off by default: it made results worse on the real 848 px phone frames, and in simulation it was mixed.

## Interface

| | Topic | Type | Notes |
|---|---|---|---|
| in | `image_topic` (default `/tripod_camera/image_raw`) | `sensor_msgs/Image` | Head camera: `/camera/color/image_raw` |
| in | `camera_info_topic` (default `<image ns>/camera_info`) | `sensor_msgs/CameraInfo` | Needed for poses. Until it arrives, only 2D is published (with a warning) |
| in | TF `table` → the image's `frame_id` | | Optional. Without it the poses are in the camera frame |
| out | `/object_detector/detections` | `vision_msgs/Detection2DArray` | As before. `header` = the image's header |
| out | `/object_detector/box_pose` | `geometry_msgs/PoseStamped` | Short box. Origin = centre of the frame top (the top of the timber walls). z up out of the box, x and y along its edges |
| out | `/object_detector/batt_pose` | `geometry_msgs/PoseStamped` | Origin = centre of the batt. z up, x and y along its edges |
| out | `/object_detector/details` | `std_msgs/String` (JSON) | Per detection, plus the two poses with quality numbers |
| out | `/object_detector/debug_image` | `sensor_msgs/Image` | Only if `publish_debug_image`. 3D box in yellow, batt cuboid in magenta |

**Frames and stamps of the two poses**
- `header.stamp` is the image's stamp.
- `header.frame_id` is `table` if TF `table → camera` was found:
  - first at the image stamp
  - then, if `tf_fallback_latest`, the latest transform (the robot's and the laptop's clocks differ)
- Otherwise it is the camera's optical frame. The consumer can transform it with TF either way.
- In `table` the pose is levelled: only yaw, z exactly up.
- A box more than `max_tilt_deg` off level in the table is treated as a bad fit or a bad TF. Then neither pose is published, and the JSON has `"published": false`.

**What is defined and what is not**
- **Position:** well defined for both.
- **Yaw:** defined only modulo 90°. The opening (52.5 × 50.5) and the batt (52 × 50) are nearly square, so which edge is x cannot be told from the image.
  - The published x axis is the edge closest to the table's +x (yaw in −45…45°).
  - In the camera frame it is the edge closest to the image's +x.
  - Don't use the published x to choose a side of the box. Choose the side yourself, for example the one facing the robot.
- **Batt height:** the batt z comes from the silhouette alone, so it is less certain than x and y. See "Accuracy".

**`details` JSON**: `{"stamp", "frame_id", "detections": [...]}`. Each detection has `class`, `score`, `xyxy`, `polygon`, `obb` (see below) and, for slots, `filled`. When a pose was computed, these are added:
- per detection:
  - the slot used: `box3d: {corners (8 px: 4 bottom, 4 top), rim (4 px), reproj_px, reproj_rel}`
  - each batt used: `batt3d_used: true`
- top level:
  - `pose_frame`
  - `tf_time` (`image` | `latest` | `none`)
  - `crop` (`[x0, y0, side]` or `null`)
  - `box_pose`: `{position, quaternion [x,y,z,w], yaw_deg, tilt_deg (table only), reproj_px, reproj_rel, published, camera: {pose in the camera frame}}`
  - `batt_pose`: `{position, quaternion, yaw_deg, tilt_deg, silhouette_iou, in_box: {x, y, zc, yaw_deg}, published, camera}`

`obb` (unchanged): `corners` (the 4 corners fitted to the mask), `center`, `length`, `width`, `axis` (the long centre line), `angle_deg` (direction of the long axis in the image, 0 = left-right, positive = counter-clockwise on screen) and `grasp_deg` (across it).

## Parameters (`config/params.yaml`, node `object_detector`)

| Parameter | Default | |
|---|---|---|
| `image_topic` | `/tripod_camera/image_raw` | |
| `camera_info_topic` | `""` | `""` = `<image_topic namespace>/camera_info` |
| `model_path` | `/config/models` | folder with `<class>.pt` per entry of `classes`, or a single `.pt` |
| `classes` | `["batt", "slot"]` | poses need both |
| `confidence` / `confidences` | 0.4 / `[0.4, 0.5]` | `confidences` = one threshold per class, replaces `confidence` when the lengths match |
| `device` | `cuda:0` | falls back to the CPU with a warning |
| `max_rate` | 5.0 | frames per second processed |
| `publish_debug_image` | false (params.yaml: true) | |
| `publish_poses` | true | false = 2D only, as in the first version |
| `table_frame` | `table` | |
| `tf_fallback_latest` | true | |
| `max_reproj_rel` | 0.035 | PnP residual / √(opening area in px). Real short-box frames: 0.005–0.027 |
| `max_tilt_deg` | 15.0 | |
| `batt_min_iou` | 0.5 | minimum silhouette IoU of the batt cuboid |
| `crop_pass` | false | |

## Run

```
docker compose --profile detection build object_detector
docker compose --profile detection up object_detector
docker compose run --rm shell ros2 topic echo /object_detector/box_pose
```

Or without Docker: `ros2 launch g1_bringup workcell.launch.py detection:=true`.

**Without ROS**, on a folder of images. It writes annotated copies and `detections.json`, with the box and batt pose in the camera frame:

```
cd src/g1_object_detection
python -m g1_object_detection.detector IMAGES_DIR --models ../g1_bringup/config/models \
    --intrinsics ../g1_bringup/config/tripod_intrinsics.yaml      # or --focal PX, or neither (guessed)
```

Use `--no-pose` for 2D only and `--no-crop` to skip the crop pass.

## Tests

The tests use no weights and no torch: synthetic projections check the box PnP, rejection of the long box, the batt fit (on the box, seated, beside it), yaw handling and the crop.

```
docker compose run --rm shell bash -c "cd /ws && colcon test --packages-select g1_object_detection && colcon test-result --verbose"
# or anywhere with numpy + opencv + pytest:
cd src/g1_object_detection && python -m pytest test
```

## Accuracy (2026-11-28)

- **Box on real images.** Data: the 16 held-out phone frames of the short box, 0.74–2.26 m away. Each video's focal length came from the label fit; the reference is a box model fitted to SAM masks, not a measurement.
  - box centre error: median 24 mm, worst 42 mm
  - yaw (mod 90°): median 2.5°, worst 3.1°
  - pose found in 16/16 frames; with the old `slot.pt`, 3/16
- **Batt in simulation.** Data: two Isaac renders of a wide webcam, with the true box pose given in place of the slot (the slot is not detected in those renders).
  - batt centre: 7–26 mm
  - height: within 6 mm
  - yaw: within 2.5°
- **Not verified on real images:** the batt pose. In the phone video where the batt lies on the floor next to the box, it comes out about 0.8 m from the box centre. Touching the box, it would be about 0.57 m, so that may be about 20 cm off.
- **Simulated short-box renders:** the slot model often segments only the visible floor of the box instead of the rim, so the box pose there is poor (7/24 accepted, median 65 mm off). Real frames don't show this, but nothing has been tested on a tripod or head-camera view of the short box yet.

## Known limits

- **Short box only.** The long (120 cm) box gives no box pose: the residual check rejects it.
- **Yaw** is defined only modulo 90° (see above).
- **No camera_info** means no poses. **No TF** means poses in the camera frame.
- **Images over DDS.** Large best-effort images over DDS can be dropped. Desk tests in Docker Desktop delivered the 848 × 478 test frame only sometimes. See the image-bandwidth note in the main README.
- **"filled"** compares the batt mask with the slot mask in the image. A batt lying on top of the box also counts as filling it.
- **False batts.** The chipboard panel behind the table can be detected as a batt. For the batt pose, only batt masks that lie at least half over the box region are used.
- **Building inside the detection image.** If you colcon-build there and setuptools fails with `canonicalize_version() got an unexpected keyword argument`, run `pip3 install "packaging>=24.2"`. The shared Dockerfile builds before the detection packages are installed, so this does not affect it.
