# g1_object_detection: wool batt and box opening (YOLO26s-seg)

`object_detector_node` finds the wool batt and the opening of the timber box in a camera image.

## The model

Two fine-tuned YOLO26s-seg networks, one class each. The weights are in `src/g1_bringup/config/models/` (23 MB each, mounted at `/config/models` in Docker).

| Class | Weights | What it finds | Default threshold |
|---|---|---|---|
| `batt` | `batt.pt` | the glass-wool batt: lying on the box, carried, or seated in it | 0.40 |
| `slot` | `slot.pt` | the clear opening of the box, filled or empty | 0.50 |

- Trained on labelled 1920 × 1080 frames of the tripod camera and of a phone, at `imgsz` 640, with ultralytics 8.4.220.
- On the 20 tripod frames of capture `20261128_085628` the batts score 0.92–0.96 and the slots 0.93–0.95. Some of these frames were in the training data, so this shows the port works, not how well the model generalises.
- Not tested yet on the head camera (`/camera/color/image_raw`).

Code:
- `detector.py`: loads the models and runs them. No ROS imports.
- `geometry.py`: mask → 4 corners → pose in the image.
- `object_detector_node.py`: the ROS side.

## Run

```
docker compose --profile detection build object_detector
docker compose --profile detection up object_detector
```

Or without Docker: `ros2 launch g1_bringup workcell.launch.py detection:=true`.

Without ROS, on a folder of images (writes annotated copies and `detections.json`):

```
cd src/g1_object_detection
python -m g1_object_detection.detector IMAGES_DIR --models ../g1_bringup/config/models
```

## Interface

| | Topic | Type | Notes |
|---|---|---|---|
| in | `image_topic` (default `/tripod_camera/image_raw`) | `sensor_msgs/Image` | Head camera: `/camera/color/image_raw` |
| out | `/object_detector/detections` | `vision_msgs/Detection2DArray` | `header` = the image's header (its `frame_id` is the camera's optical frame) |
| out | `/object_detector/details` | `std_msgs/String` (JSON) | Mask outline, corners, angle and fill level per detection, in the same order as `detections` |
| out | `/object_detector/debug_image` | `sensor_msgs/Image` | Only if `publish_debug_image` |

Each `Detection2D` holds:
- `bbox.center.position.x/y` and `bbox.size_x/y`, in pixels (axis-aligned box around the mask).
- `results[0].hypothesis.class_id` (`batt` or `slot`) and `.score`.

`details` is `{"stamp", "frame_id", "detections": [...]}`. Each detection has:
- `class`, `score`, `xyxy`.
- `polygon`: the mask outline in pixels.
- `obb`: `corners` (the 4 corners fitted to the mask), `center`, `length`, `width`, `axis` (the long centre line), `angle_deg` (direction of the long axis, 0 = left-right, positive = counter-clockwise on screen) and `grasp_deg` (across it).
- `filled` (slots only): the share of the opening covered by a batt, 0–1.

Angles and lengths are in the image. Both cameras are in TF (`table → tripod_camera_optical_frame`, and `table → … → head_camera_color_optical_frame`), so a later node can turn the 4 corners into a pose in `table` or `torso_link` by intersecting the pixel rays with the table plane, or by using depth.

## Parameters (`config/params.yaml`, node `object_detector`)
- `model_path`: folder with `<class>.pt` for every entry of `classes`, or a single `.pt` file.
- `classes`: which models of that folder to run. Default `["batt", "slot"]`.
- `confidence`: threshold for every class.
- `confidences`: one threshold per entry of `classes`; replaces `confidence` when the lengths match.
- `device`: `cuda:0` or `cpu`. Falls back to the CPU with a warning if CUDA is not available.
- `max_rate`: frames per second processed; faster frames are skipped.
- `publish_debug_image`

## Known limits
- "filled" compares the batt mask with the slot mask in the image. A batt lying on top of the box also counts as filling it.
- The chipboard panel behind the table can be detected as a batt. Keep only detections inside the table area if that happens.
