# The Isaac Sim pipeline (source of the controllers)

Copied on 2026-11-29 from the simulation project (`disrupt-ctrl`). It is the reference for what the real
robot should do; it does not run inside this repo's Docker image.

![the six steps](pick_place_sheet.jpg)

| File | What it is |
|---|---|
| `isaac/g1_walk.py` | The G1 under NVIDIA's GR00T Decoupled-WBC policy in Isaac Sim (PhysX). `GearWbcPolicy` is the part that is now `src/g1_wbc/g1_wbc/policy.py` |
| `isaac/pipeline.py` | One run: webcam finds the batt, the robot finds itself from ArUco markers, walks, then the hand stages. The P controller here is the one in `g1_navigation` |
| `isaac/hands.py` | Palm-centre kinematics, IK and the resolved-rate servo for both arms |
| `isaac/pick_place.py` | The six-step sequence: arms wide above the batt, lower, close in, lift (with a scripted grip slip), camera re-check and walk to the box, place on the rim |
| `isaac/scene.py`, `textures.py`, `real_textures.py`, `assets/` | The USD scene: box, batt, stands, markers, cameras |
| `perception/locate.py`, `detect.py`, `box3d.py` | Batt and robot pose from the webcam and head camera images |

Run (Isaac Sim 6.2 Python, from a folder that holds `isaac/`, `perception/` and
`third_party/GR00T-WholeBodyControl`, a git-lfs clone of NVlabs/GR00T-WholeBodyControl):

```
set OMNI_KIT_ACCEPT_EULA=YES
python -m isaac.pipeline --place            # headless, writes a video
python -m isaac.pipeline --place --gui      # window; Enter in the terminal runs each step
```

`perception/locate.py batt` needs the detector models (`src/g1_bringup/config/models/`) and ultralytics.

## What the simulation does that the real-robot code does not yet do

- **Pick, carry and place** (`isaac/pick_place.py`) is not ported to a ROS node. In the simulation the batt
  is not gripped: the palms stay 10 cm off each side and the batt moves with the hands. A real clamp with a
  force limit is still to be designed.
- **Walking while the arms carry something** was not tried on the robot.
- The simulated run placed the batt 56 mm from the box centre and 2° off; the camera correction before
  lowering is limited to 55 mm in `hover_trim_from_camera`.
- The marker sizes and positions in `perception/locate.py` are the simulated ones.
