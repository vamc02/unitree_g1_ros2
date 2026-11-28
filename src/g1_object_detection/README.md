# g1_object_detection: where the YOLO26 node goes

The ROS side is finished: topics, messages, parameters, the Docker image with the GPU, and the compose service. The model is not. `object_detector_node.py` publishes empty detections until the model is added.

## What to add
1. Put the model code in `Detector` in `g1_object_detection/object_detector_node.py`:
   - `__init__`: load the model.
   - `detect(bgr)`: return a list of `Box(class_id, score, (x1, y1, x2, y2), mask=None)` in pixels.
   You can also replace the whole file, as long as the interface below stays the same.
2. Add Python dependencies to `requirements.txt`. They're installed only in the `detection` image.
3. Put the weights in `src/g1_bringup/config/models/`. That folder is mounted at `/config/models`, and `object_detector.model_path` in `config/params.yaml` points there.
4. Build and run:
   ```
   docker compose --profile detection build object_detector
   docker compose --profile detection up object_detector
   ```

## Interface (please keep it)

| | Topic | Type | Notes |
|---|---|---|---|
| in | `image_topic` (default `/tripod_camera/image_raw`) | `sensor_msgs/Image` | Head camera: `/camera/color/image_raw` |
| out | `/object_detector/detections` | `vision_msgs/Detection2DArray` | `header` = the image's header (its `frame_id` is the camera's optical frame) |
| out | `/object_detector/debug_image` | `sensor_msgs/Image` | Only if `publish_debug_image` |

Each `Detection2D` holds:
- `bbox.center.position.x/y` and `bbox.size_x/y`, in pixels.
- `results[0].hypothesis.class_id` and `.score`.

Both cameras are in TF (`table → tripod_camera_optical_frame`, and `table → … → head_camera_color_optical_frame`). A later node can therefore turn a detection into a 3D pose in `table` or `torso_link` by intersecting the pixel ray with the table plane, or by using depth. That pose becomes the robot's goal.

## Parameters (`config/params.yaml`, node `object_detector`)
- `model_path`
- `classes`: text prompts for open-vocabulary models such as YOLOE-26, e.g. `["wool insulation"]`.
- `confidence`
- `device`: `cuda:0` or `cpu`.
- `max_rate`: frames per second processed; faster frames are skipped.
- `publish_debug_image`

A zero-shot test of YOLOE-26 on the 20 tripod frames in `~/code/workcell_markers/captures/20261128_085628` found the batts at 0.4–0.73 confidence. It also scored the chipboard panel behind the table up to 0.74, so expect to fine-tune on labelled frames, or to keep only detections inside the table area.
