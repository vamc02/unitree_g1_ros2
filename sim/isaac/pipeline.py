"""Walk-to-batt pipeline in Isaac Sim: webcam -> batt position, head camera + ArUco -> robot pose,
GR00T WBC walking -> the G1 stops in front of the batt. No arm motion, no pressing.

    set OMNI_KIT_ACCEPT_EULA=YES
    .venv\\Scripts\\python scripts\\gpu_run.py --tag pipe --timeout 900 -- ^
        C:\\Users\\Roman\\anaconda3\\envs\\isaacsim\\python.exe -m isaac.pipeline [--out isaac/out/pipeline]
        [--start=-1.95,0.45,12] [--standoff 0.95] [--cam-every 4] [--max-time 0] [--blind 4,7]

One run:
  1. scene.build(aruco, collision, wide_webcam) + PhysicsScene + G1 (isaac/g1_walk.py) at --start (x, y, yaw deg).
  2. The robot stands 2 s. One 1920x1080 frame of the wide webcam is saved and sent to
     `.venv-perception\\Scripts\\python -m perception.locate batt` (the team's detector + marker geometry).
     Physics is paused while that process runs.
  3. Goal = pelvis --standoff metres in front of the DETECTED batt centre (along -x of the box frame),
     laterally centred on the batt, facing the box; never closer than MIN_FACE_DIST to the box's near face
     (known from the marker map). Default 0.95 m puts the pelvis 0.50 m from the near face, where marker 0
     is still in the head camera's view.
  4. Walk: P controller on the estimated pose -> (vx, vy, wz) for the policy, 50 Hz.
     Pose estimate: marker fix from the head camera every --cam-every ticks (default 12.5 Hz), in between
     dead reckoning (commanded velocity x measured tracking factors, heading change from the IMU yaw).
  5. Stops inside the tolerance, stands 2 s, writes the outputs.

The controller uses: the webcam image (once), the head-camera image, the IMU quaternion (yaw increments
and gravity direction), the three waist joint angles, and its own commands. Simulator ground truth is used
only for the log, the overlays, the fall / contact check and to end the run after a fall.

Outputs in --out: pipeline.mp4 (H.264: third-person view | webcam | head camera), pipeline_sheet.jpg
(6 moments), pipeline_log.json (summary + one row per 50 Hz tick), webcam_detect.png / .jpg, scene.usda.
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=None, help="default isaac/out/pipeline, with --hands isaac/out/pipeline_hands")
ap.add_argument("--start", default="-1.95,0.45,12", help="spawn pelvis x, y [m] and yaw [deg]")
ap.add_argument("--standoff", type=float, default=0.95, help="goal: pelvis this far in front of the batt centre [m]")
ap.add_argument("--cam-every", type=int, default=4, help="render the cameras every N control ticks (4 = 12.5 Hz)")
ap.add_argument("--subframes", type=int, default=2)
ap.add_argument("--renderer", default="RaytracedLighting")
ap.add_argument("--max-walk", type=float, default=40.0, help="give up walking after this many simulated seconds")
ap.add_argument("--max-time", type=float, default=0.0, help="stop after this many simulated seconds (debug)")
ap.add_argument("--blind", default="", help="t0,t1 [s]: ignore head-camera fixes in this window (tests dead reckoning)")
# --- hand stage (off by default: without --hands / --place the run is the walk-to-batt pipeline as before)
ap.add_argument("--hands", action="store_true", help="after arrival: step close to the box, then bring both hands "
                "over the midpoints of the batt's side edges (pre-grasp only)")
ap.add_argument("--place", action="store_true", help="full 6-step rotated-aside pick, 10 cm side-gap close, "
                "faulty-grip rotation slip, camera re-alignment, and placement onto the wooden box")
ap.add_argument("--batt-aside", action="store_true", help="place the batt flat on a side table next to the wooden box (+y)")
ap.add_argument("--batt-yaw", type=float, default=None, help="batt yaw [deg] (default 12.5 with --place, 0 with --batt-aside, 2 otherwise)")
ap.add_argument("--grip-slip-deg", type=float, default=-14.0, help="--place: faulty-grip yaw rotation slip during lift [deg]")
ap.add_argument("--no-rot", action="store_true", help="assume batt yaw = 0 deg in webcam detection")
ap.add_argument("--wait-enter", action="store_true", help="wait for Enter on stdin at each terminal step gate")
ap.add_argument("--gui", action="store_true", help="open the Isaac Sim window (implies --wait-enter); the window stays "
                "responsive while a step waits for Enter, and the app stays open at the end until Enter")
ap.add_argument("--close", type=float, default=None, help="--hands: pelvis to near-face distance of the close-in step [m]; "
                "0 = stay at the walking stand-off")
ap.add_argument("--palms", default="facing", choices=["facing", "down"], help="--hands: palms facing each other "
                "(thumbs up) or palms down; fingers forward in both")
ap.add_argument("--clearance", type=float, default=0.10, help="--hands: palm centre this far above the batt top [m]")
ap.add_argument("--arm-speed", type=float, default=0.5, help="joint speed cap of the arm moves [rad/s]")
ap.add_argument("--lean", type=float, default=None, help="--hands: torso pitch command to the walking policy before the reach [rad]")
ap.add_argument("--hand-outset", type=float, default=0.0, help="--hands: palm centre this far outside the batt's side edge [m]")
args = ap.parse_args()
if args.place:
    args.batt_aside = True
if args.batt_yaw is None:
    args.batt_yaw = 12.5 if args.place else (0.0 if args.batt_aside else 2.0)
if args.close is None:
    args.close = 0.16 if args.batt_aside else 0.20
if args.lean is None:
    args.lean = 0.15 if args.batt_aside else 0.0
if args.out is None:
    if args.place:
        args.out = "isaac/out/pipeline_place"
    elif args.hands:
        args.out = "isaac/out/pipeline_hands_aside" if args.batt_aside else "isaac/out/pipeline_hands"
    else:
        args.out = "isaac/out/pipeline"
PREFIX = "pipeline_place" if args.place else ("pipeline_hands" if args.hands else "pipeline")

from isaacsim import SimulationApp  # noqa: E402

if args.gui:
    args.wait_enter = True
app = SimulationApp({"headless": not args.gui, "renderer": args.renderer, "width": 1280, "height": 720})


def read_terminal_line() -> str:
    """One line from the terminal. With --gui the window keeps rendering while we wait (physics is stepped
    manually by G1Walker, so app.update() never advances it). Closing the window counts as 'q'."""
    if not args.gui:
        return sys.stdin.readline()
    import threading
    got = []
    th = threading.Thread(target=lambda: got.append(sys.stdin.readline()), daemon=True)
    th.start()
    while th.is_alive() and app.is_running():
        app.update()
    return got[0] if got else "q"


args.read_line = read_terminal_line

import carb  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402

from isaac import g1_walk as W  # noqa: E402
from isaac import scene  # noqa: E402
from perception import locate as L  # noqa: E402

# ------------------------------------------------------------------ constants
DT = W.CONTROL_DT
SETTLE_S = 2.0                      # stand after the spawn before the webcam frame is taken
HOLD_S = 2.0                        # stand at the goal before the run ends
MIN_FACE_DIST = 0.45                # goal never closer than this to the box's near face [m] (pelvis)
POS_TOL, YAW_TOL = 0.05, math.radians(5)          # arrival
POS_REDO, YAW_REDO = 0.08, math.radians(6)        # walk again if the pose is worse than this after settling
KP_POS, KP_YAW = 1.0, 1.5
VX_MAX, VX_MIN, VY_MAX, WZ_MAX = 0.40, -0.25, 0.25, 0.6
V_FLOOR = 0.10                      # smallest translation command while walking (policy: |cmd| <= 0.05 = balance net)
ACC, WACC = 1.0, 3.0                # command slew limits [m/s^2], [rad/s^2]
FACE_BATT_BEYOND = 0.40             # farther than this from the goal the robot faces the batt, nearer the goal yaw
DR_SCALE = np.array([0.75, 0.65])   # achieved / commanded speed (vx, vy), measured in isaac/out/g1_walk
FIX_GAIN = 0.6                      # share of a marker fix taken per camera frame
FIX_MAX_REPROJ, FIX_MAX_TILT = 3.0, 8.0           # px, deg (PnP tilt vs IMU gravity)
TP_EYE, TP_TGT, TP_HFOV, TP_RES = (-1.6, -3.5, 1.7), (-0.7, 0.1, 0.6), 58.0, (1280, 720)

out = Path(args.out).resolve()
out.mkdir(parents=True, exist_ok=True)
sx, sy, syaw_deg = (float(v) for v in args.start.split(","))
BLIND = [float(v) for v in args.blind.split(",")] if args.blind else None
t_wall0 = time.time()


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def rot2(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def pelvis_torso(q_yaw, q_roll, q_pitch):
    """pelvis -> torso_link from the three waist joints (URDF: yaw about z at the pelvis origin, then the
    roll joint at (-0.0039635, 0, 0.044), then pitch at the same point)."""
    Rz = L.R_rpy(0, 0, q_yaw)
    Rx = L.R_rpy(q_roll, 0, 0)
    Ry = L.R_rpy(0, q_pitch, 0)
    return L.T_from(Rz, (0, 0, 0)) @ L.T_from(Rx, L.T_PELVIS_TORSO[:3, 3]) @ L.T_from(Ry, (0, 0, 0))


def project(P_world, T_world_cam, cam):
    T = L.inv(np.asarray(T_world_cam))
    Pc = (T[:3, :3] @ np.asarray(P_world, float).reshape(-1, 3).T).T + T[:3, 3]
    uv = (cam.K @ Pc.T).T
    return uv[:, :2] / uv[:, 2:3], Pc[:, 2]


# ------------------------------------------------------------------ stage: scene, physics, robot, cameras
cfg = replace(scene.Cfg(), aruco=True, collision=True, wide_webcam=True, batt_yaw_deg=float(args.batt_yaw))
if args.batt_aside:
    _aside_y = 0.78 if args.place else 0.72
    cfg = replace(cfg, batt_aside=True, batt_collider=not args.place,
                  batt_shift=(0.0, _aside_y), batt_yaw_deg=float(args.batt_yaw), batt_droop=0.0)
usd = scene.build(out / "scene.usda", tex_dir=out / "textures", cfg=cfg)     # all USD written before a stage opens
print("ENGINE", W.use_physx(), flush=True)
omni.usd.get_context().open_stage(str(usd))
for _ in range(30):
    app.update()
stage = omni.usd.get_context().get_stage()
W.setup_physics(stage, ground=False)            # the scene's own floor (top at z = 0) is the ground collider

T_tp = L.look_at_cv(TP_EYE, TP_TGT)
TP_CAM = L.pinhole(TP_HFOV, *TP_RES)
scene.add_camera_cv(stage, "/World/Cameras/third_person", T_tp, TP_HFOV, TP_RES)
g1 = W.G1Walker(stage, prim_path="/World/G1", position=(sx, sy), yaw=math.radians(syaw_deg))
for _ in range(10):
    app.update()
torso = stage.GetPrimAtPath("/World/G1/robot/" + L.HEAD_LINK)
if not torso.IsValid():
    raise RuntimeError("robot USD has no torso_link prim")
HEAD_PATH = f"/World/G1/robot/{L.HEAD_LINK}/head_cam"
scene.add_camera_cv(stage, HEAD_PATH, L.T_TORSO_HEADCAM, L.HEAD_CAM.hfov_deg, L.HEAD_CAM.size)

CAMS = {"tp": ("/World/Cameras/third_person", TP_RES), "web": ("/World/Cameras/webcam_wide", L.WEBCAM["res"]),
        "head": (HEAD_PATH, L.HEAD_CAM.size)}
HCAM = {}                    # --hands: extra views name -> (T_world_cam, Camera)
if args.hands or args.place:
    if args.place:
        hdefs = {"close": ((-1.05, -0.85, 1.85), (0.28, 0.38, 0.88), (0, 0, 1), 56.0, (1280, 720)),
                 "side": ((0.25, -1.85, 1.12), (0.25, 0.05, 0.90), (0, 0, 1), 52.0, (1280, 720)),
                 "top": ((0.32, 0.39, 2.75), (0.32, 0.39, 0.85), (1, 0, 0), 62.0, (1280, 720))}
    elif args.batt_aside:
        hdefs = {"close": ((-0.90, -0.55, 1.75), (0.32, 0.52, 0.85), (0, 0, 1), 52.0, (1280, 720)),
                 "side": ((0.25, 2.35, 1.05), (0.25, 0.72, 0.85), (0, 0, 1), 50.0, (1280, 720)),
                 "top": ((0.32, 0.42, 2.65), (0.32, 0.42, 0.83), (1, 0, 0), 60.0, (1280, 720))}
    else:
        hdefs = {"close": ((-0.95, -1.25, 1.80), (0.33, 0.06, 0.95), (0, 0, 1), 50.0, (1280, 720)),
                 "side": ((0.25, -1.75, 1.12), (0.25, 0.06, 0.93), (0, 0, 1), 50.0, (1280, 720)),
                 "top": ((0.32, 0.06, 2.65), (0.32, 0.06, 0.90), (1, 0, 0), 60.0, (1280, 720))}
    for n, (eye, tgt, up, hfov, res) in hdefs.items():
        T_c = L.look_at_cv(eye, tgt, up)
        scene.add_camera_cv(stage, f"/World/Cameras/hands_{n}", T_c, hfov, res)
        CAMS[n] = (f"/World/Cameras/hands_{n}", res)
        HCAM[n] = (T_c, L.pinhole(hfov, *res))
if args.gui:                                  # point the window's free camera at the scene (orbit it with Alt+mouse)
    try:
        from omni.kit.viewport.utility import get_active_viewport
        from omni.kit.viewport.utility.camera_state import ViewportCameraState
        from pxr import Gf
        _eye, _tgt = (hdefs["close"][:2] if HCAM else (TP_EYE, TP_TGT))
        _cs = ViewportCameraState("/OmniverseKit_Persp", get_active_viewport())
        _cs.set_position_world(Gf.Vec3d(*map(float, _eye)), True)
        _cs.set_target_world(Gf.Vec3d(*map(float, _tgt)), True)
    except Exception as e:                    # noqa: BLE001 - cosmetic only
        print("GUI: could not set the viewport camera:", e, flush=True)
ann, rps = {}, {}
STILL_ONLY = {"side", "top"}
for n, (path, res) in CAMS.items():
    a = rep.AnnotatorRegistry.get_annotator("rgb")
    rp = rep.create.render_product(path, res)
    a.attach(rp)
    ann[n], rps[n] = a, rp


def _set_still_cams(enabled: bool):
    for n in STILL_ONLY:
        if n in rps and hasattr(rps[n], "hydra_texture") and rps[n].hydra_texture is not None:
            rps[n].hydra_texture.set_updates_enabled(enabled)


omni.timeline.get_timeline_interface().play()
app.update()
g1.initialize(manual_stepping=True)


def grab(subframes=None, first=False, include_stills=False):
    """Render active cameras once (no physics). Returns name -> BGR image."""
    active = list(ann) if (first or include_stills) else [n for n in ann if n not in STILL_ONLY]
    for attempt in range(60):                    # the first steps can fail while RTX shaders compile
        rep.orchestrator.step(rt_subframes=32 if first else (subframes or args.subframes), delta_time=0.0)
        ims = {}
        for n in active:
            d = ann[n].get_data()
            if getattr(d, "size", 0) == 0:
                break
            ims[n] = np.ascontiguousarray(np.asarray(d)[..., :3][..., ::-1])
        else:
            if first:
                _set_still_cams(False)
            return ims
        print(f"  waiting for the renderer (attempt {attempt})", flush=True)
    raise RuntimeError("renderer produced no frame")


# ------------------------------------------------------------------ evaluation helpers (ground truth)
from omni.physx import get_physx_scene_query_interface  # noqa: E402

_sq = get_physx_scene_query_interface()
ox, oy = cfg.outer
NEAR_FACE_GT = (cfg.box_x + cfg.batt_shift[0] - cfg.batt_size[0] / 2) if args.batt_aside else (cfg.box_x - ox / 2)
# station volumes (pedestal, support, box + batt), grown by 3 mm: any robot collider inside = contact
STATION = [((cfg.box_x - cfg.pedestal[0] / 2, -cfg.pedestal[1] / 2, 0.0), (cfg.box_x + cfg.pedestal[0] / 2, cfg.pedestal[1] / 2, cfg.support_top - 0.10)),
           ((cfg.box_x - ox / 2 + 0.02, -oy / 2 + 0.02, cfg.support_top - 0.10), (cfg.box_x + ox / 2 - 0.02, oy / 2 - 0.02, cfg.support_top)),
           ((cfg.box_x - ox / 2, -oy / 2, cfg.support_top), (cfg.box_x + ox / 2, oy / 2, cfg.rim_z + (0.01 if args.batt_aside else 0.16)))]
if args.batt_aside:
    _ax, _ay = cfg.box_x + cfg.batt_shift[0], cfg.batt_shift[1]
    _bsx, _bsy, _bsz = cfg.batt_size
    STATION += [((_ax - 0.06, _ay - 0.14, 0.0), (_ax + 0.16, _ay + 0.14, cfg.rim_z - 0.03)),
                ((_ax - (_bsx / 2 - 0.02), _ay - (_bsy / 2 - 0.02), cfg.rim_z - 0.03), (_ax + (_bsx / 2 - 0.02), _ay + (_bsy / 2 - 0.02), cfg.rim_z))]
    if not args.place:
        STATION.append(((_ax - _bsx / 2, _ay - _bsy / 2, cfg.rim_z), (_ax + _bsx / 2, _ay + _bsy / 2, cfg.rim_z + _bsz + 0.005)))


def robot_links_in(lo, hi, grow=0.003):
    lo, hi = np.asarray(lo, float) - grow, np.asarray(hi, float) + grow
    hits = set()

    def report(hit):
        if str(hit.rigid_body).startswith("/World/G1"):
            hits.add(str(hit.rigid_body).rsplit("/", 1)[-1])
        return True

    h, c = (hi - lo) / 2, (hi + lo) / 2
    _sq.overlap_box(carb.Float3(*h.tolist()), carb.Float3(*c.tolist()), carb.Float4(0.0, 0.0, 0.0, 1.0), report, False)
    return hits


def station_contacts():
    s = set()
    for lo, hi in STATION:
        s |= robot_links_in(lo, hi)
    return s


T_bw = scene.batt_to_world(cfg)
BATT_GT = dict(x=float(T_bw[0, 3]), y=float(T_bw[1, 3]), z=float(T_bw[2, 3]), yaw_deg=cfg.batt_yaw_deg)

# ------------------------------------------------------------------ perception wrappers


def head_fix(bgr, imu, q):
    """Head-camera image -> pelvis (x, y, yaw) in world from the markers. Uses the waist joint angles for the
    pelvis -> camera transform and the IMU gravity direction to pick between the two single-marker poses."""
    T_pc = pelvis_torso(q[12], q[13], q[14]) @ L.T_TORSO_HEADCAM
    g_b = np.asarray(imu["projected_gravity"], float)
    cp = L.camera_pose(bgr, L.HEAD_CAM, down_in_cam=T_pc[:3, :3].T @ g_b)
    if cp is None:
        return None
    T_wp = cp.T_world_cam @ L.inv(T_pc)
    tilt = math.degrees(math.acos(float(np.clip((T_wp[:3, :3].T @ np.array([0, 0, -1.0])) @ g_b, -1, 1))))
    ok = cp.reproj_px <= FIX_MAX_REPROJ and tilt <= FIX_MAX_TILT
    return dict(x=float(T_wp[0, 3]), y=float(T_wp[1, 3]), z=float(T_wp[2, 3]),
                yaw=math.atan2(T_wp[1, 0], T_wp[0, 0]), ids=list(cp.ids), reproj_px=float(cp.reproj_px),
                tilt_deg=tilt, ok=bool(ok), corners=cp.corners)


def detect_batt(web_bgr):
    """Run the team's detector in .venv-perception on the saved webcam frame (JSON on stdout)."""
    img = out / "webcam_detect.png"
    cv2.imwrite(str(img), web_bgr)
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("PYTHON")}
    t0 = time.time()
    cmd_args = [str(ROOT / ".venv-perception" / "Scripts" / "python.exe"), "-m", "perception.locate", "batt", str(img)]
    if args.batt_aside:
        cmd_args.append("--aside")
        if args.no_rot or (not args.place and abs(args.batt_yaw) < 1e-6):
            cmd_args.append("--no-rot")
    p = subprocess.run(cmd_args, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=300)
    txt = p.stdout
    if p.returncode != 0 or "{" not in txt:
        raise RuntimeError(f"perception.locate failed ({p.returncode}): {p.stderr[-2000:]}")
    res = list(json.loads(txt[txt.index("{"):]).values())[0]
    res["subprocess_s"] = round(time.time() - t0, 1)
    return res


# ------------------------------------------------------------------ state estimate + controller
class Estimate:
    """Pelvis (x, y, yaw) in world. Dead reckoning between marker fixes."""

    def __init__(self):
        self.p, self.off, self.ready = np.zeros(2), 0.0, False
        self.yaw = 0.0
        self.t_fix = None
        self.scale = DR_SCALE

    def predict(self, cmd, yaw_imu):
        if not self.ready:
            return
        self.yaw = wrap(yaw_imu + self.off)
        sx_scale = 1.14 if cmd[0] < 0.0 else self.scale[0]
        self.p = self.p + rot2(self.yaw) @ np.array([sx_scale * cmd[0], self.scale[1] * cmd[1]]) * DT

    def update(self, fix, yaw_imu, t):
        if not self.ready:
            self.p, self.off, self.ready = np.array([fix["x"], fix["y"]]), wrap(fix["yaw"] - yaw_imu), True
        else:
            self.p = self.p + FIX_GAIN * (np.array([fix["x"], fix["y"]]) - self.p)
            self.off = wrap(self.off + FIX_GAIN * wrap(fix["yaw"] - wrap(yaw_imu + self.off)))
        self.yaw = wrap(yaw_imu + self.off)
        self.t_fix = t


def controller(est, goal, batt_xy, prev):
    """P controller on the estimated pose -> (vx, vy, wz) in the robot's heading frame."""
    e = goal["xy"] - est.p
    dist = float(np.linalg.norm(e))
    yaw_des = goal["yaw"] if dist < FACE_BATT_BEYOND else math.atan2(batt_xy[1] - est.p[1], batt_xy[0] - est.p[0])
    yerr = wrap(yaw_des - est.yaw)
    v = KP_POS * (rot2(-est.yaw) @ e)
    n = float(np.linalg.norm(v))
    if 1e-6 < n < V_FLOOR and dist > POS_TOL:
        v *= V_FLOOR / n
    if abs(yerr) > math.radians(25):
        v *= 0.3
    v = np.array([np.clip(v[0], VX_MIN, VX_MAX), np.clip(v[1], -VY_MAX, VY_MAX)])
    wz = float(np.clip(KP_YAW * yerr, -WZ_MAX, WZ_MAX))
    cmd = np.array([v[0], v[1], wz])
    lim = np.array([ACC * DT, ACC * DT, WACC * DT])
    return prev + np.clip(cmd - prev, -lim, lim), dist, yerr


# ------------------------------------------------------------------ hand stage (--hands)
# After the walk: raise the arms to a carry pose (hands at target height, close to the body; at the walking
# stand-off the zero-pose hands would hit the box's near wall on the way in), walk to the close stand-off
# (the last part without a marker = dead reckoning), say so on the terminal, then IK -> speed-limited
# joint-space move -> closed-loop trim from the measured joint angles -> hold.
# Inputs: the batt estimate of the webcam detection, the pose estimate, IMU tilt, measured joint angles.
HAND_MODES = ("raise", "closein", "settle2", "prompt", "lean", "reach", "trim", "handhold")
PRE_X = 0.28                         # carry pose: palm centres this far ahead of the pelvis [m]
CLOSE_V, CLOSE_VMAX, CLOSE_STOP, CLOSE_MAX_S = 0.12, 0.15, 0.03, 20.0   # close-in walk: cmd floor / cap [m/s], stop this early [m]
DR_SCALE_CLOSE = np.array([0.75, 0.65])           # achieved / commanded speed in the slow close-in walk
SETTLE2_S, PROMPT_PAUSE_S, LEAN_S, TRIM_S, HAND_HOLD_S = 1.5, 1.0, 2.0, 3.0, 2.0
SERVO_GAIN = 2.0                     # closed-loop trim [1/s]
IK_OK_MM, IK_OK_DEG = 3.0, 3.0       # a target counts as reachable inside these IK errors
REACH_MARGIN = 0.015                 # pull an unreachable target this much further back than the IK limit [m]


def quat_R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class HandStage:
    def __init__(self):
        from isaac import hands as H
        self.H = H
        self.ik = H.HandIK()
        self.names = W.JOINT_NAMES[15:]
        self.lim = np.array([self.ik.lim[n] for n in self.names])
        self.arm_cmd = np.zeros(14)
        self.mode, self.t0 = None, 0.0
        self.anchor = None               # leg odometry: world xy of the mid-point between the ankles
        self.targets = None              # commanded palm targets {side: (xyz, R)}, from the estimates
        self.final = None                # the same before any pull-back along the batt edge
        self.shift = 0.0
        self.peak_cmd_speed = 0.0
        self.msg = ""
        self.prev = np.zeros(3)
        self.info = {}
        self.T_root, self.z_est = np.eye(4), 0.0
        self.near_face = L.BOX_IN_WORLD[0] - L.BOX_OUTER[0] / 2

    # --- what the controller knows about the pelvis: estimate xy + yaw, IMU tilt, height from the legs
    def state(self, imu, q):
        H = self.H
        qd = dict(zip(W.JOINT_NAMES, (float(v) for v in q)))
        roll, pitch = H.roll_pitch_from_gravity(imu["projected_gravity"])
        k = self.ik.fk(qd, H.T_pelvis(0, 0, 0, est.yaw, roll, pitch))
        feet = np.array([k["p"][H.FOOT_LINK[s]] for s in ("left", "right")])
        z = float(-feet[:, 2].min() + H.SOLE_BELOW_ANKLE)
        fxy = feet[:, :2].mean(0)
        if self.anchor is not None:      # standing: the feet do not move, the pelvis does
            est.p = self.anchor - fxy
        self.T_root, self.z_est = H.T_pelvis(est.p[0], est.p[1], z, est.yaw, roll, pitch), z
        return qd, self.T_root, fxy

    def set_cmd(self, new):
        self.peak_cmd_speed = max(self.peak_cmd_speed, float(np.abs(new - self.arm_cmd).max() / DT))
        self.arm_cmd = np.asarray(new, float).copy()

    def start_move(self, qs, t):
        q1 = np.array([qs[n] for n in self.names])
        d = float(np.abs(q1 - self.arm_cmd).max())
        self.mv = dict(q0=self.arm_cmd.copy(), q1=q1, t0=t, T=max(1.0, 1.875 * d / args.arm_speed))   # min-jerk peak = 1.875 d / T
        return self.mv["T"]

    def move_at(self, t):
        s = float(np.clip((t - self.mv["t0"]) / self.mv["T"], 0.0, 1.0))
        return self.mv["q0"] + (self.mv["q1"] - self.mv["q0"]) * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)

    def solve_reach(self, qd, T):
        """IK for the final targets. If they are out of reach, pull both back along the batt's side edges
        (towards the robot) until the IK closes: the hands stay over the edges at the right height."""
        edge = np.array([math.cos(self.batt_yaw), math.sin(self.batt_yaw), 0.0])

        def attempt(shift, seed):
            tg = {s: (p - shift * edge, R) for s, (p, R) in self.final.items()}
            qq, e = self.ik.solve_best(seed, tg, T)
            ok = all(v["pos_mm"] <= IK_OK_MM and v["rot_deg"] <= IK_OK_DEG for v in e.values())
            return ok, qq, e, tg

        ok, qq, e, tg = attempt(0.0, qd)
        e0 = e
        if ok:
            return 0.0, qq, e, tg, e0
        lo, hi = 0.0, 0.45
        best = attempt(hi, qd)
        for _ in range(6):
            mid = (lo + hi) / 2
            r = attempt(mid, qd)
            if r[0]:
                hi, best = mid, r
            else:
                lo = mid
        shift = hi + REACH_MARGIN
        ok, qq, e, tg = attempt(shift, best[1])
        return shift, qq, e, tg, e0

    def servo(self, qd, T):
        dq = self.ik.servo_step(qd, self.targets, T, gain=SERVO_GAIN)
        step = np.clip(np.array([dq[n] for n in self.names]) * DT, -args.arm_speed * DT, args.arm_speed * DT)
        q_meas = np.array([qd[n] for n in self.names])
        new = np.clip(self.arm_cmd + step, self.lim[:, 0], self.lim[:, 1])
        self.set_cmd(np.clip(new, q_meas - 0.35, q_meas + 0.35))

    def enter(self, mode, t, imu, q):
        H = self.H
        qd, T, fxy = self.state(imu, q)
        self.mode, self.t0 = mode, t
        if mode == "raise":
            w = batt["world"]
            self.batt_c, self.batt_yaw = np.array([w["x"], w["y"], w["z"]]), math.radians(w["yaw_deg"])
            if args.batt_aside:
                self.near_face = float(self.batt_c[0] - L.BATT_SIZE[0] / 2)
            self.final = H.targets_from_batt(self.batt_c, self.batt_yaw, args.clearance, args.palms, args.hand_outset)
            Rh = rot2(est.yaw)
            pre = {}
            for s, (p, R) in self.final.items():
                lat = float((Rh.T @ (p[:2] - est.p))[1])
                xy = est.p + Rh @ np.array([PRE_X, lat])
                pre[s] = (np.array([xy[0], xy[1], p[2]]), R)
            tw = time.time()
            qs, e = self.ik.solve_best(qd, pre, T)
            T_mv = self.start_move(qs, t)
            self.info["carry"] = dict(ik_err_mm={s: round(v["pos_mm"], 1) for s, v in e.items()},
                                      ik_rot_err_deg={s: round(v["rot_deg"], 1) for s, v in e.items()},
                                      move_s=round(T_mv, 2), pelvis_z_est=round(self.z_est, 3))
            print(f"HANDS carry pose: IK {self.info['carry']} in {time.time() - tw:.1f} s wall", flush=True)
            self.goal2 = np.array([self.near_face - args.close, goal["xy"][1]]) if args.close > 0 else est.p.copy()
        elif mode == "closein":
            est.scale = DR_SCALE_CLOSE
            self.info["closein_start_est_x"] = float(est.p[0])
        elif mode == "settle2":
            self.prev = np.zeros(3)
        elif mode == "prompt":
            self.anchor = est.p + fxy                                    # leg odometry from here on
            d = self.near_face - est.p[0]
            self.info["prompt"] = dict(t=round(t, 2), pelvis_to_near_face_est_m=round(float(d), 3))
            where_lbl = "aside batt" if args.batt_aside else "box"
            self.msg = f"Robot is near the {where_lbl} ({d:.2f} m from the near face). Press Enter to move the hands over the batt sides."
            print("\n" + self.msg, flush=True)
            if args.wait_enter:
                read_terminal_line()
                print("Enter received: moving the hands.", flush=True)
            else:
                print(f"(no --wait-enter: continuing after {PROMPT_PAUSE_S:.0f} s)", flush=True)
        elif mode == "reach":
            tw = time.time()
            shift, qs, e, tg, e0 = self.solve_reach(qd, T)
            self.targets, self.shift = tg, shift
            T_mv = self.start_move(qs, t)
            Rh = rot2(est.yaw)
            need = {s: float((Rh.T @ (p[:2] - est.p))[0]) for s, (p, _) in self.final.items()}
            self.info["reach"] = dict(
                t=round(t, 2), pelvis_est=[round(float(v), 4) for v in (est.p[0], est.p[1], self.z_est, est.yaw)],
                forward_distance_pelvis_to_full_target_m={s: round(v, 3) for s, v in need.items()},
                ik_err_at_full_target_mm={s: round(v["pos_mm"], 1) for s, v in e0.items()},
                pulled_back_along_edge_m=round(float(shift), 3),
                forward_distance_pelvis_to_commanded_target_m={s: round(v - shift, 3) for s, v in need.items()},
                ik_err_mm={s: round(v["pos_mm"], 1) for s, v in e.items()},
                ik_rot_err_deg={s: round(v["rot_deg"], 1) for s, v in e.items()},
                joint_targets={n: round(float(qs[n]), 3) for n in self.names}, move_s=round(T_mv, 2))
            print(f"HANDS reach: {json.dumps({k: v for k, v in self.info['reach'].items() if k != 'joint_targets'})} "
                  f"in {time.time() - tw:.1f} s wall", flush=True)

    def tick(self, t, imu, q):
        """One control tick of the hand stage -> (vx, vy, wz), or None when the stage is finished."""
        qd, T, fxy = self.state(imu, q)
        cmd = np.zeros(3)
        m = self.mode
        if m in ("raise", "reach"):
            self.set_cmd(self.move_at(t))
            if t >= self.mv["t0"] + self.mv["T"] + 0.3:
                if m == "reach":
                    self.enter("trim", t, imu, q)
                else:
                    self.enter("closein" if self.goal2[0] - est.p[0] > CLOSE_STOP else "settle2", t, imu, q)
        elif m == "closein":
            ex, ey = self.goal2 - est.p
            if ex <= CLOSE_STOP or t - self.t0 > CLOSE_MAX_S:
                self.enter("settle2", t, imu, q)
            else:
                v = rot2(-est.yaw) @ np.array([ex, ey])
                want = np.array([np.clip(KP_POS * v[0], CLOSE_V, CLOSE_VMAX), np.clip(KP_POS * v[1], -0.08, 0.08),
                                 np.clip(KP_YAW * wrap(0.0 - est.yaw), -0.3, 0.3)])
                lim = np.array([ACC * DT, ACC * DT, WACC * DT])
                cmd = self.prev + np.clip(want - self.prev, -lim, lim)
                self.prev = cmd
        elif m == "settle2":
            if t - self.t0 >= SETTLE2_S:
                self.enter("prompt", t, imu, q)
        elif m == "prompt":
            if t - self.t0 >= PROMPT_PAUSE_S:
                self.enter("lean" if args.lean else "reach", t, imu, q)
        elif m == "lean":
            g1.rpy_cmd = [0.0, args.lean * min(1.0, (t - self.t0) / LEAN_S), 0.0]
            if t - self.t0 >= LEAN_S + 1.0:
                self.enter("reach", t, imu, q)
        elif m == "trim":
            self.servo(qd, T)
            if t - self.t0 >= TRIM_S:
                self.enter("handhold", t, imu, q)
        elif m == "handhold":
            self.servo(qd, T)
            if t - self.t0 >= HAND_HOLD_S:
                return None
        return cmd


from isaac import hands as _H_mod  # noqa: E402
from isaac.pick_place import PLACE_MODES, PickPlaceStage  # noqa: E402

hs = HandStage() if (args.hands and not args.place) else None
pp = None                   # created once `est` exists below when args.place is True
_ik_ref = hs.ik if hs is not None else _H_mod.HandIK()
TRUE_MIDS = _H_mod.side_midpoints((BATT_GT["x"], BATT_GT["y"], BATT_GT["z"]), math.radians(BATT_GT["yaw_deg"])) if (hs or args.place) else None
hand_true = None            # ground truth palm centres {side: (xyz, R)}: log and overlays only
_link_src = "physx"


def link_pose_true(name, gt=None, q=None):
    """Simulator truth for a robot link (evaluation only)."""
    global _link_src
    if _link_src == "physx":
        try:
            from omni.physx import get_physx_interface
            tr = get_physx_interface().get_rigidbody_transformation(f"/World/G1/robot/{name}")
            if tr["ret_val"]:
                p, r = tr["position"], tr["rotation"]
                return np.array([p[0], p[1], p[2]], float), quat_R(r[3], r[0], r[1], r[2])
        except Exception as e:  # noqa: BLE001
            print(f"[hands] physx link pose not available ({e}); using FK from the true pelvis pose", flush=True)
        _link_src = "fk"
    gt = gt or g1.ground_truth_base()
    q = g1.joint_state()["q"] if q is None else q
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = quat_R(*gt["quat_wxyz"]), gt["pos"]
    k = _ik_ref.fk(dict(zip(W.JOINT_NAMES, (float(v) for v in q))), T)
    return k["p"][name], k["R"][name]


def true_palms():
    out = {}
    for s in ("left", "right"):
        p, R = link_pose_true(_H_mod.HAND_LINK[s])
        out[s] = (p + R @ _H_mod.PALM_POINT[s], R)
    return out


def model_check():
    """URDF model against the simulator: palm centre from FK (true pelvis pose, measured joints) vs. the sim link pose."""
    gt_, q_ = g1.ground_truth_base(), g1.joint_state()["q"]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = quat_R(*gt_["quat_wxyz"]), gt_["pos"]
    k = _ik_ref.fk(dict(zip(W.JOINT_NAMES, (float(v) for v in q_))), T)
    tp_ = true_palms()
    return {s: round(float(1000 * np.linalg.norm(_ik_ref.palm(k, s)[0] - tp_[s][0])), 1) for s in tp_}, _link_src


def front_clearances(gt):
    """Forward-most robot collider in three height bands against the station face of that band [m]."""
    res = {}
    if args.batt_aside:
        ax = cfg.box_x + cfg.batt_shift[0]
        bsx = cfg.batt_size[0]
        bands = (("legs_vs_pedestal", 0.02, cfg.support_top, ax - (bsx / 2 - 0.03)),
                 ("hips_vs_plank", cfg.support_top, cfg.floor_z, ax - (bsx / 2 - 0.02)),
                 ("pelvis_vs_batt", cfg.floor_z, cfg.floor_z + cfg.batt_size[2] + 0.02, NEAR_FACE_GT))
    else:
        bands = (("legs_vs_pedestal", 0.02, cfg.support_top - 0.10, cfg.box_x - cfg.pedestal[0] / 2),
                 ("hips_vs_support", cfg.support_top - 0.10, cfg.support_top, cfg.box_x - ox / 2 + 0.02),
                 ("pelvis_vs_box", cfg.support_top, cfg.rim_z + 0.16, NEAR_FACE_GT))
    for name, z0, z1, face in bands:
        front = None
        for i in range(70):
            xa = gt["pos"][0] - 0.05 + 0.01 * i
            if robot_links_in((xa, gt["pos"][1] - 0.45, z0), (xa + 0.01, gt["pos"][1] + 0.45, z1), grow=0.0):
                front = xa + 0.01
        res[name] = None if front is None else dict(front_ahead_of_pelvis_m=round(float(front - gt["pos"][0]), 3),
                                                    clearance_m=round(float(face - front), 3))
    return res


def draw_hands(im, T_wc, cam, palms=None, r=1.0):
    """Overlay: true side midpoints + the points `clearance` above them (magenta), commanded targets (yellow),
    true palm centres (green)."""
    def uv(P):
        p, z = project(P, T_wc, cam)
        return tuple(np.round(p[0]).astype(int)) if z[0] > 0.05 else None

    for s in ("left", "right"):
        a, b = uv(TRUE_MIDS[s]), uv(TRUE_MIDS[s] + np.array([0, 0, args.clearance]))
        if a and b:
            cv2.line(im, a, b, (255, 0, 255), 1, cv2.LINE_AA)
            cv2.circle(im, a, int(5 * r), (255, 0, 255), -1, cv2.LINE_AA)
            cv2.drawMarker(im, b, (255, 0, 255), cv2.MARKER_CROSS, int(22 * r), 2, cv2.LINE_AA)
        if hs.targets is not None:
            c = uv(hs.targets[s][0])
            if c:
                cv2.circle(im, c, int(10 * r), (0, 255, 255), 2, cv2.LINE_AA)
        if palms is not None:
            c = uv(palms[s][0])
            if c:
                cv2.circle(im, c, int(5 * r), (0, 230, 0), -1, cv2.LINE_AA)
                cv2.circle(im, c, int(5 * r), (0, 0, 0), 1, cv2.LINE_AA)
    return im


def hand_errors(palms):
    """True palm centre minus (true side midpoint + clearance), world axes [mm]."""
    return {s: (1000 * (palms[s][0] - TRUE_MIDS[s] - np.array([0, 0, args.clearance]))) for s in palms}


# ------------------------------------------------------------------ video frame
web_overlay = None          # filled after the detection: batt cuboid, markers, goal in webcam pixels (640 x 360)
trail = []                  # (est xy or None, gt xy, had_fix)
SMALL = (640, 360)
WEB_S = L.pinhole(L.WEBCAM["hfov_deg"], *SMALL)


def label(im, text, org=(8, 22), fs=0.55, col=(255, 255, 255)):
    cv2.putText(im, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(im, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, col, 1, cv2.LINE_AA)


def floor_poly(im, pts_xy, T_wc, cam, col, closed=False, th=2):
    P = np.c_[np.asarray(pts_xy, float).reshape(-1, 2), np.full(len(pts_xy), 0.003)]
    uv, z = project(P, T_wc, cam)
    if (z > 0.1).all():
        cv2.polylines(im, [np.round(uv).astype(np.int32)], closed, col, th, cv2.LINE_AA)


def draw_place_overlay(im, T_wc, cam, palms=None, r=1.0):
    """Overlay for --place: cyan box-rim cross + box outline, yellow commanded hand targets, green true palms."""
    def uv(P):
        p, z = project(P, T_wc, cam)
        return tuple(np.round(p[0]).astype(int)) if z[0] > 0.05 else None

    # Wooden box centre & inner rim outline (cyan)
    bc = uv([cfg.box_x, 0.0, cfg.rim_z])
    if bc:
        cv2.drawMarker(im, bc, (255, 255, 0), cv2.MARKER_CROSS, int(24 * r), 2, cv2.LINE_AA)
    rim_pts = [[cfg.box_x + sx * cfg.inner[0] / 2, sy * cfg.inner[1] / 2, cfg.rim_z]
               for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    ruv, rz = project(rim_pts, T_wc, cam)
    if (rz > 0.05).all():
        cv2.polylines(im, [np.round(ruv).astype(np.int32)], True, (255, 255, 0), 2, cv2.LINE_AA)
    # Batt true centre dot (magenta)
    btc = uv(pp.batt_true_xyz)
    if btc:
        cv2.circle(im, btc, int(6 * r), (255, 0, 255), -1, cv2.LINE_AA)
    if pp.targets is not None:
        for s in ("left", "right"):
            c = uv(pp.targets[s][0])
            if c:
                cv2.circle(im, c, int(10 * r), (0, 255, 255), 2, cv2.LINE_AA)
    if palms is not None:
        for s in ("left", "right"):
            c = uv(palms[s][0])
            if c:
                cv2.circle(im, c, int(5 * r), (0, 230, 0), -1, cv2.LINE_AA)
                cv2.circle(im, c, int(5 * r), (0, 0, 0), 1, cv2.LINE_AA)
    return im


def compose(ims, t, mode, cmd, est, gt, fix, goal, batt):
    hand_view = hs is not None and mode in HAND_MODES
    place_view = pp is not None and mode in PLACE_MODES
    close_view = hand_view or place_view
    tp = ims["close" if close_view else "tp"].copy()
    if hand_view:
        draw_hands(tp, *HCAM["close"], palms=hand_true)
        label(tp, "third person (close)   magenta: true side midpoints and the points above them   "
                  "yellow: commanded hand targets   green: palm centres", fs=0.5)
        if mode == "prompt":
            label(tp, hs.msg, org=(40, 80), fs=0.72, col=(120, 255, 255))
        if mode in ("trim", "handhold") and hs.shift > 0:
            label(tp, f"full target out of reach: hands {100 * hs.shift:.0f} cm short of the midpoints along the edges",
                  org=(40, 80), fs=0.72, col=(80, 170, 255))
    elif place_view:
        draw_place_overlay(tp, *HCAM["close"], palms=hand_true)
        label(tp, "close view   cyan: wooden box centre & rim   magenta: batt centre   "
                  "yellow: commanded palms   green: true palms", fs=0.5)
        if pp.msg:
            label(tp, pp.msg, org=(22, 62), fs=0.58, col=(120, 255, 255))
    if goal is not None and not close_view:
        g, a = goal["xy"], goal["yaw"]
        circ = [g + 0.12 * np.array([math.cos(k), math.sin(k)]) for k in np.linspace(0, 2 * math.pi, 25)]
        floor_poly(tp, circ, T_tp, TP_CAM, (0, 255, 255), True)
        floor_poly(tp, [g, g + 0.3 * np.array([math.cos(a), math.sin(a)])], T_tp, TP_CAM, (0, 255, 255))
    if batt is not None and not close_view:
        uv, _ = project(L.box_to_world(L.batt_corners_box(batt["box"]["x"], batt["box"]["y"], batt["box"]["yaw_deg"], batt["box"]["z"])), T_tp, TP_CAM)
        uv = np.round(uv).astype(int)
        for i, j in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)):
            cv2.line(tp, tuple(uv[i]), tuple(uv[j]), (0, 255, 255), 1, cv2.LINE_AA)
    if len(trail) > 1 and not close_view:
        floor_poly(tp, [g_ for _, g_, _ in trail], T_tp, TP_CAM, (255, 255, 255), th=1)
        seg = [(e_, f_) for e_, _, f_ in trail if e_ is not None]
        for (a_, fa), (b_, _) in zip(seg[:-1], seg[1:]):
            floor_poly(tp, [a_, b_], T_tp, TP_CAM, (0, 220, 0) if fa else (0, 140, 255))
    if not close_view:
        label(tp, "third person   yellow: goal + detected batt   white: true path   green / orange: estimate with marker fix / dead reckoning", fs=0.5)

    web = cv2.resize(ims["web"], SMALL, interpolation=cv2.INTER_AREA)
    if pp is not None and pp.redetect_vis is not None:
        rv = pp.redetect_vis
        web = L.draw(web, rv["corners"], rv["batt"], None, rv["T_box_cam"], WEB_S)
        label(web, f"webcam re-detect: carried batt ({rv['world']['x']:.2f}, {rv['world']['y']:.2f}) yaw {rv['world']['yaw_deg']:+.1f} deg",
              col=(120, 255, 255))
    elif web_overlay is not None:
        web = L.draw(web, web_overlay["corners"], web_overlay["batt"], None, web_overlay["T_box_cam"], WEB_S)
        cv2.circle(web, tuple(web_overlay["goal_uv"]), 5, (0, 255, 255), -1)
        if est.ready:
            uv, _ = project([[est.p[0], est.p[1], 0.0]], web_overlay["T_world_cam"], WEB_S)
            cv2.circle(web, tuple(np.round(uv[0]).astype(int)), 4, (0, 220, 0), -1)
        label(web, f"webcam: batt at ({batt['world']['x']:.2f}, {batt['world']['y']:.2f}) yaw {batt['world']['yaw_deg']:+.1f} deg")
    else:
        label(web, "webcam (wide): waiting for the batt detection")

    head = cv2.resize(ims["head"], SMALL, interpolation=cv2.INTER_AREA)
    if fix is not None:
        for i, c in fix["corners"].items():
            cv2.polylines(head, [np.round(np.asarray(c) / 2).astype(np.int32)], True, (0, 255, 0) if fix["ok"] else (0, 0, 255), 2)
        label(head, f"head cam: marker {fix['ids']} -> x {fix['x']:+.2f} y {fix['y']:+.2f} yaw {math.degrees(fix['yaw']):+.0f} deg"
              + ("" if fix["ok"] else "  REJECTED"), col=(120, 255, 120))
    else:
        label(head, "head cam: no marker -> dead reckoning", col=(80, 170, 255))

    frame = np.concatenate([tp, np.concatenate([web, head], 0)], 1)
    bar = np.full((48, frame.shape[1], 3), 25, np.uint8)
    e_txt = "est  --" if not est.ready else (f"est x {est.p[0]:+.2f} y {est.p[1]:+.2f} yaw {math.degrees(est.yaw):+4.0f}   "
                                             f"est err {1000 * np.linalg.norm(est.p - gt['pos'][:2]):3.0f} mm")
    g_txt = "" if goal is None else f"   to goal (true) {np.linalg.norm(goal['xy'] - gt['pos'][:2]):.2f} m"
    if hand_view:
        g_txt = f"   pelvis to near face (true) {NEAR_FACE_GT - gt['pos'][0]:.2f} m"
    if place_view:
        bx_err = 1000.0 * (pp.batt_true_xyz[:2] - np.array([cfg.box_x, 0.0]))
        cv2.putText(bar, f"t {t:5.2f} s  {mode:<13s} batt true ({pp.batt_true_xyz[0]:+.2f}, {pp.batt_true_xyz[1]:+.2f}, {pp.batt_true_xyz[2]:.2f}) "
                         f"yaw {pp.batt_true_yaw_deg:+5.1f} deg   batt - box xy [{bx_err[0]:+4.0f}, {bx_err[1]:+4.0f}] mm   "
                         f"robot true yaw {math.degrees(gt['yaw']):+5.1f} deg",
                    (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        return np.concatenate([frame, bar], 0)
    if hand_view and hand_true is not None and mode in ("reach", "trim", "handhold"):
        he = hand_errors(hand_true)
        cv2.putText(bar, f"t {t:5.2f} s  {mode:<8s} pelvis to near face (true) {NEAR_FACE_GT - gt['pos'][0]:.2f} m    "
                         "palm - (true side midpoint + clearance) x y z [mm]:   left {:+4.0f} {:+4.0f} {:+4.0f}    "
                         "right {:+4.0f} {:+4.0f} {:+4.0f}".format(*he["left"], *he["right"]),
                    (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
        return np.concatenate([frame, bar], 0)
    cv2.putText(bar, f"t {t:5.2f} s  {mode:<7s} cmd vx {cmd[0]:+.2f} vy {cmd[1]:+.2f} wz {cmd[2]:+.2f}   {e_txt}   "
                     f"true x {gt['pos'][0]:+.2f} y {gt['pos'][1]:+.2f} yaw {math.degrees(gt['yaw']):+4.0f}{g_txt}",
                (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate([frame, bar], 0)


# ------------------------------------------------------------------ run
frames_dir = out / "frames"
frames_dir.mkdir(exist_ok=True)
for f in frames_dir.glob("*.jpg"):
    f.unlink()

est = Estimate()
if args.place:
    pp = PickPlaceStage(args, cfg, stage, g1, est, out, grab, true_palms, BATT_GT)
log, frame_ticks = [], []
t, tick, mode = 0.0, 0, "settle"
cmd = np.zeros(3)
goal = batt = None
batt_xy = None
fix = None
fell = False
touched = set()
hold_since, walk_since, retries, n_fix_ok, n_fix_bad, n_cam = None, None, 0, 0, 0, 0
min_face_clear = 9.0
t_detect_wall = 0.0
walk_done, hands_done, final_walk = False, False, None
stills, extents, arm_speed_peak, model_err = {}, {}, {}, {}

ims = grab(first=True)
print(f"FIRST FRAME after {time.time() - t_wall0:.0f} s wall", flush=True)
gt = g1.ground_truth_base()
probe = robot_links_in((gt["pos"][0] - 0.4, gt["pos"][1] - 0.4, -0.05), (gt["pos"][0] + 0.4, gt["pos"][1] + 0.4, 1.6))
print(f"CONTACT-QUERY self test: {len(probe)} robot links found in a box around the robot", flush=True)
t_loop = time.time()

while True:
    # --- control (uses only the estimate)
    if mode == "walk":
        cmd, dist, yerr = controller(est, goal, batt_xy, cmd)
        if dist < POS_TOL and abs(wrap(goal["yaw"] - est.yaw)) < YAW_TOL:
            mode, hold_since, cmd = "hold", t, np.zeros(3)
        elif t - walk_since > args.max_walk:
            mode, hold_since, cmd, retries = "hold", t, np.zeros(3), 99
            print("WALK TIMEOUT", flush=True)
    elif mode == "hold":
        cmd = np.zeros(3)
        d = float(np.linalg.norm(goal["xy"] - est.p))
        if t - hold_since >= 1.0 and retries < 3 and (d > POS_REDO or abs(wrap(goal["yaw"] - est.yaw)) > YAW_REDO):
            mode, retries = "walk", retries + 1
        elif t - hold_since >= HOLD_S:
            walk_done = True
            final_walk = (g1.ground_truth_base(), est.p.copy(), est.yaw)
            if retries >= 99:
                break
            if pp is not None:
                pp.enter("pp_raise", t, imu, g1.joint_state()["q"], batt1=batt)
                mode = pp.mode
            elif hs is not None:
                hs.enter("raise", t, imu, g1.joint_state()["q"])
                mode = hs.mode
            else:
                break
    elif mode in HAND_MODES:
        cmd = hs.tick(t, imu, g1.joint_state()["q"])
        mode = hs.mode
        if cmd is None:
            hands_done = True
            break
        g1.set_arm_targets(hs.arm_cmd)
    elif mode in PLACE_MODES:
        cmd = pp.tick(t, imu, g1.joint_state()["q"])
        mode = pp.mode
        if cmd is None:
            hands_done = True
            break
        g1.set_arm_targets(pp.arm_cmd)
    if args.gui and not app.is_running():
        print("GUI window closed: stopping.", flush=True)
        break
    g1.step(*cmd)
    if pp is not None and pp.carrying_batt:
        pp.update_carried_batt()
    t += DT
    tick += 1

    # --- sensors
    imu = g1.imu()
    yaw_imu = W.yaw_of(imu["quat_wxyz"])
    est.predict(cmd, yaw_imu)
    cam_tick = tick % args.cam_every == 0
    if cam_tick:
        ims = grab()
        n_cam += 1
        fix = head_fix(ims["head"], imu, g1.joint_state()["q"])
        if pp is not None and pp.carrying_batt and fix is not None:
            # While the batt is carried only a fix made from the 40 mm rim stickers alone
            # (perception.locate.RIM_IDS) is taken, with tighter gates; before 2026-11-29 this was sim ID 2
            # alone. Fixes that contain marker 0 or 1 are still rejected here, as before. In the run
            # isaac/out/pipeline_place_rim40 those were [0] and [0, 31] seen under the hovering batt, 0-5 mm
            # from truth; taking them would not move the hands, because PickPlaceStage.state() overwrites
            # est.p from the ankle anchor every tick at the box.
            if not (set(fix["ids"]) <= L.RIM_IDS and fix["reproj_px"] <= 1.2 and fix["tilt_deg"] <= 3.5):
                fix["ok"] = False
        if fix is not None and fix["ok"] and est.ready and np.hypot(fix["x"] - est.p[0], fix["y"] - est.p[1]) > 0.6:
            fix["ok"] = False                               # jump gate
        if fix is not None and BLIND and BLIND[0] <= t <= BLIND[1]:
            fix["ok"] = False                               # --blind test window
        if fix is not None and fix["ok"]:
            est.update(fix, yaw_imu, t)
            n_fix_ok += 1
        elif fix is not None:
            n_fix_bad += 1

    # --- ground truth: log, fall, contact (never fed to the controller)
    gt = g1.ground_truth_base()
    hits = station_contacts()
    touched |= hits
    min_face_clear = min(min_face_clear, NEAR_FACE_GT - gt["pos"][0])
    row = dict(t=round(t, 3), mode=mode, cmd=[round(float(v), 3) for v in cmd],
               gt=[round(float(gt["pos"][0]), 4), round(float(gt["pos"][1]), 4), round(float(gt["yaw"]), 4), round(float(gt["pos"][2]), 3)],
               est=[round(float(est.p[0]), 4), round(float(est.p[1]), 4), round(float(est.yaw), 4)] if est.ready else None,
               fix_age=None if est.t_fix is None else round(t - est.t_fix, 3))
    if cam_tick:
        row["cam"] = None if fix is None else dict(x=round(fix["x"], 4), y=round(fix["y"], 4), yaw=round(fix["yaw"], 4),
                                                   ids=fix["ids"], reproj_px=round(fix["reproj_px"], 2),
                                                   tilt_deg=round(fix["tilt_deg"], 2), used=fix["ok"])
    if hits:
        row["contact"] = sorted(hits)
    if pp is not None and mode in PLACE_MODES:
        hand_true = true_palms()
        row["batt_true"] = [round(float(v), 4) for v in (*pp.batt_true_xyz, pp.batt_true_yaw_deg)]
    if hs is not None and mode in HAND_MODES:
        js = g1.joint_state()
        hand_true = true_palms()
        he = hand_errors(hand_true)
        sp = float(np.abs(js["dq"][15:]).max())
        arm_speed_peak[mode] = max(arm_speed_peak.get(mode, 0.0), sp)
        row["hand"] = dict(err_mm={s: [round(float(v), 1) for v in he[s]] for s in he}, arm_dq_max=round(sp, 3),
                           pelvis_z_est=round(hs.z_est, 3), pitch_deg=round(math.degrees(
                               hs.H.roll_pitch_from_gravity(imu["projected_gravity"])[1]), 2),
                           waist_pitch=round(float(js["q"][14]), 3))
        if mode not in model_err:
            model_err[mode] = model_check()
        if mode == "prompt" and "prompt" not in extents:
            extents["prompt"] = front_clearances(gt)
    log.append(row)
    if gt["pos"][2] < 0.45:
        fell = True
        print(f"FELL at t = {t:.2f} s", flush=True)

    # --- webcam -> batt -> goal, once, after the settle time
    if mode == "settle" and t >= SETTLE_S - 1e-9:
        t0 = time.time()
        web = grab(subframes=8)["web"]
        batt = detect_batt(web)
        t_detect_wall = time.time() - t0
        print("BATT", json.dumps({k: batt.get(k) for k in ("ok", "why", "world", "iou", "marker_ids", "n_batt_detections", "subprocess_s")}), flush=True)
        if not batt.get("ok"):
            print("no batt found: stopping", flush=True)
            mode = "failed"
        elif not est.ready:
            print("no marker fix from the head camera at the start: stopping", flush=True)
            mode = "failed"
        else:
            batt_xy = np.array([batt["world"]["x"], batt["world"]["y"]])
            if args.batt_aside:
                byaw = math.radians(float(batt["world"]["yaw_deg"]))
                u_b = np.array([math.cos(byaw), math.sin(byaw)])
                gxy = batt_xy - args.standoff * u_b
                gx, gy = float(gxy[0]), float(gxy[1])
                goal = dict(xy=np.array([gx, gy]), yaw=byaw)
            else:
                near_face = L.BOX_IN_WORLD[0] - L.BOX_OUTER[0] / 2             # marker map: marker 0 sits on this face
                gx = min(batt_xy[0] - args.standoff, near_face - MIN_FACE_DIST)
                gy = float(np.clip(batt_xy[1], -L.BOX_OUTER[1] / 2, L.BOX_OUTER[1] / 2))
                goal = dict(xy=np.array([gx, gy]), yaw=0.0)
            T_wc = np.array(batt["T_world_cam"])
            T_box_cam = L.T_from(np.eye(3), -L.BOX_IN_WORLD) @ T_wc
            mk = L.detect_markers(web)
            guv, _ = project([[gx, gy, 0.0]], T_wc, WEB_S)
            web_overlay = dict(corners={i: c / 3.0 for i, c in mk.items()}, batt=batt["box"], T_box_cam=T_box_cam,
                               T_world_cam=T_wc, goal_uv=np.round(guv[0]).astype(int), webcam_marker_ids=sorted(mk))
            vis = L.draw(web, mk, batt["box"], None, T_box_cam, L.WEBCAM_CAM,
                         f"batt world x {batt['world']['x']:.3f} y {batt['world']['y']:.3f} z {batt['world']['z']:.3f} yaw {batt['world']['yaw_deg']:.1f}")
            cv2.imwrite(str(out / "webcam_detect.jpg"), vis)
            print(f"GOAL x {gx:.3f} y {gy:.3f} yaw 0   start estimate {est.p.round(3).tolist()} {math.degrees(est.yaw):.1f} deg", flush=True)
            mode, walk_since = "walk", t

    if cam_tick:
        trail.append((est.p.copy() if est.ready else None, gt["pos"][:2].copy(), est.t_fix is not None and t - est.t_fix < 1e-6))
        im = compose(ims, t, mode, cmd, est, gt, fix, goal, batt)
        if pp is not None and mode in PLACE_MODES:
            for _mk, _act in (("s1_wide_above", ("pp_wide_above",)), ("s2_wide_down", ("pp_wide_down",)),
                              ("s3_close_10cm", ("pp_close_10cm",)), ("s4_lifted_slip", ("pp_lift",)),
                              ("s5_aligned_box", ("pp_hover_trim",))):
                if mode in _act:
                    pp.milestones[_mk] = im.copy()
            pp.milestones["s6_placed"] = im.copy()
        if hs is not None and mode in HAND_MODES:
            snap = dict(ims={n: ims[n].copy() for n in ("close", "head")}, palms=hand_true, t=t, mode=mode,
                        targets=hs.targets)
            stills["last"] = snap
            if mode == "prompt" and "prompt" not in stills:
                stills["prompt"] = snap
        cv2.imwrite(str(frames_dir / f"{len(frame_ticks):04d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        frame_ticks.append(tick)
        if len(frame_ticks) % 25 == 0:
            print(f"FRAME {len(frame_ticks)} t={t:.2f} mode={mode} est={None if not est.ready else est.p.round(2).tolist()} "
                  f"gt={gt['pos'][:2].round(2).tolist()} wall={time.time() - t_wall0:.0f}s", flush=True)
    if fell or mode == "failed" or (args.max_time and t >= args.max_time):
        break

wall_loop = time.time() - t_loop

# ------------------------------------------------------------------ summary
gt = g1.ground_truth_base()
G = np.array([r["gt"] for r in log])
rows_e = [r for r in log if r["est"] is not None]
E = np.array([r["est"] for r in rows_e]) if rows_e else np.zeros((0, 3))
GE = np.array([r["gt"] for r in rows_e]) if rows_e else np.zeros((0, 4))
pos_err = np.linalg.norm(E[:, :2] - GE[:, :2], axis=1) if len(E) else np.zeros(0)
yaw_err = np.abs([wrap(a - b) for a, b in zip(E[:, 2], GE[:, 2])]) if len(E) else np.zeros(0)
age = np.array([r["fix_age"] if r["fix_age"] is not None else 99 for r in rows_e])
cam_dt = args.cam_every * DT
fresh = age < cam_dt + 1e-6                      # a marker fix arrived with the latest camera frame
# intervals of camera frames with / without a used fix
intervals, cur = [], None
for r in log:
    if "cam" not in r:
        continue
    k = "fix" if (r["cam"] is not None and r["cam"]["used"]) else "dead_reckoning"
    ids = r["cam"]["ids"] if k == "fix" else []
    if cur is None or cur["source"] != k or cur["ids"] != ids:
        cur = dict(source=k, ids=ids, t0=r["t"], t1=r["t"])
        intervals.append(cur)
    cur["t1"] = r["t"]


def stats(mask):
    if not mask.any():
        return None
    return dict(ticks=int(mask.sum()), pos_err_mm_mean=round(float(1000 * pos_err[mask].mean()), 1),
                pos_err_mm_max=round(float(1000 * pos_err[mask].max()), 1),
                yaw_err_deg_mean=round(float(np.degrees(yaw_err[mask].mean())), 2),
                yaw_err_deg_max=round(float(np.degrees(yaw_err[mask].max())), 2))


summary = dict(
    completed=bool(goal is not None and not fell and walk_done and retries < 99),
    fell=fell, touched_station=sorted(touched), min_pelvis_to_near_face_m=round(float(min_face_clear), 3),
    sim_time_s=round(t, 2), wall_time_total_s=round(time.time() - t_wall0, 1), wall_time_loop_s=round(wall_loop, 1),
    wall_time_batt_detection_s=round(t_detect_wall, 1),
    start=dict(x=sx, y=sy, yaw_deg=syaw_deg), camera_rate_hz=round(1 / cam_dt, 2),
    batt_ground_truth=BATT_GT, batt_estimate=None, goal=None, final=None,
    head_camera=dict(frames=n_cam, fix_used=n_fix_ok, fix_rejected=n_fix_bad, no_marker=n_cam - n_fix_ok - n_fix_bad),
    estimate_error=dict(all=stats(np.ones(len(E), bool)) if len(E) else None, with_fix=stats(fresh) if len(E) else None,
                        dead_reckoned=stats(~fresh) if len(E) else None),
    fix_intervals=intervals, retries=retries if retries < 99 else "walk timeout",
    ground_truth_use="log, overlays, fall and contact check, ending the run after a fall; not in the controller")
if batt is not None:
    b = {k: v for k, v in batt.items() if k not in ("T_world_cam",)}
    summary["batt_estimate"] = b
    if batt.get("ok"):
        w = batt["world"]
        summary["batt_error"] = dict(dx_mm=round(1000 * (w["x"] - BATT_GT["x"]), 1), dy_mm=round(1000 * (w["y"] - BATT_GT["y"]), 1),
                                     dxy_mm=round(1000 * math.hypot(w["x"] - BATT_GT["x"], w["y"] - BATT_GT["y"]), 1),
                                     dz_mm=round(1000 * (w["z"] - BATT_GT["z"]), 1),
                                     dyaw_deg=round((w["yaw_deg"] - BATT_GT["yaw_deg"] + 90) % 180 - 90, 2))
        summary["webcam_marker_ids"] = web_overlay["webcam_marker_ids"] if web_overlay else None
if goal is not None:
    summary["goal"] = dict(x=round(float(goal["xy"][0]), 4), y=round(float(goal["xy"][1]), 4), yaw_deg=0.0,
                           rule=f"pelvis {args.standoff} m in front of the detected batt centre, y = batt y, facing +x; "
                                f"x capped at near face - {MIN_FACE_DIST} m")
    ideal = np.array([min(BATT_GT["x"] - args.standoff, NEAR_FACE_GT - MIN_FACE_DIST), BATT_GT["y"]])
    gtf, ep, eyaw = final_walk if final_walk is not None else (gt, est.p, est.yaw)      # at the end of the walk
    summary["final"] = dict(
        true_pose=dict(x=round(float(gtf["pos"][0]), 4), y=round(float(gtf["pos"][1]), 4), yaw_deg=round(math.degrees(gtf["yaw"]), 2),
                       z=round(float(gtf["pos"][2]), 3)),
        estimated_pose=dict(x=round(float(ep[0]), 4), y=round(float(ep[1]), 4), yaw_deg=round(math.degrees(eyaw), 2)),
        pos_error_to_goal_mm=round(float(1000 * np.linalg.norm(gtf["pos"][:2] - goal["xy"])), 1),
        dx_mm=round(float(1000 * (gtf["pos"][0] - goal["xy"][0])), 1), dy_mm=round(float(1000 * (gtf["pos"][1] - goal["xy"][1])), 1),
        yaw_error_to_goal_deg=round(math.degrees(wrap(gtf["yaw"] - goal["yaw"])), 2),
        pos_error_to_goal_from_true_batt_mm=round(float(1000 * np.linalg.norm(gtf["pos"][:2] - ideal)), 1),
        pelvis_to_near_face_m=round(float(NEAR_FACE_GT - gtf["pos"][0]), 3),
        estimate_pos_error_mm=round(float(1000 * np.linalg.norm(ep - gtf["pos"][:2])), 1),
        estimate_yaw_error_deg=round(math.degrees(wrap(eyaw - gtf["yaw"])), 2))

if hs is not None and hs.mode is not None:
    H = hs.H
    hand_rows = [r for r in log if "hand" in r]
    palms = true_palms()
    he = hand_errors(palms)
    per_hand = {}
    for s in ("left", "right"):
        R_des = H.hand_rotation(s, args.palms, math.radians(BATT_GT["yaw_deg"]))
        per_hand[s] = dict(
            true_side_midpoint_m=[round(float(v), 4) for v in TRUE_MIDS[s]],
            palm_centre_true_m=[round(float(v), 4) for v in palms[s][0]],
            error_vs_true_midpoint_plus_clearance_mm=dict(x=round(float(he[s][0]), 1), y=round(float(he[s][1]), 1),
                                                          z=round(float(he[s][2]), 1)),
            height_above_true_batt_top_mm=round(float(1000 * (palms[s][0][2] - TRUE_MIDS[s][2])), 1),
            orientation_error_deg=round(float(np.degrees(np.linalg.norm(H.rot_err(palms[s][1], R_des)))), 1),
            commanded_target_m=None if hs.targets is None else [round(float(v), 4) for v in hs.targets[s][0]],
            error_vs_commanded_target_mm=None if hs.targets is None else
            [round(float(v), 1) for v in 1000 * (palms[s][0] - hs.targets[s][0])])
    ci = [r for r in log if r["mode"] == "closein"]
    ci_dist = ci_dr = 0.0
    for a, b in zip(ci[:-1], ci[1:]):
        d = math.hypot(b["gt"][0] - a["gt"][0], b["gt"][1] - a["gt"][1])
        ci_dist += d
        if b["fix_age"] is None or b["fix_age"] > cam_dt + 1e-6:
            ci_dr += d
    st = [r for r in log if r["mode"] in ("settle2", "prompt")]
    extents["final"] = front_clearances(gt)
    stand = [r for r in log if r["mode"] in ("prompt", "lean", "reach", "trim", "handhold")]
    summary["hands"] = dict(
        completed=bool(hands_done and not fell), reached_mode=hs.mode, palms=args.palms, clearance_m=args.clearance,
        hand_point="palm centre on the rubber hand: wrist_yaw_link + (0.11, -/+0.010, 0) m (left / right)",
        sides="left = +y side of the batt, right = -y side (robot faces +x)",
        full_target_reachable=bool(hs.shift == 0.0 and hs.targets is not None),
        shortfall_along_edge_commanded_m=round(float(hs.shift), 3),
        final=per_hand,
        pelvis=dict(to_near_face_true_m=round(float(NEAR_FACE_GT - gt["pos"][0]), 3),
                    to_near_face_estimated_m=round(float(hs.near_face - est.p[0]), 3),
                    close_in_goal_m=args.close, min_to_near_face_true_m=round(float(min_face_clear), 3),
                    estimate_error_mm=[round(float(v), 1) for v in 1000 * (est.p - gt["pos"][:2])],
                    height_true_m=round(float(gt["pos"][2]), 3), height_estimated_m=round(hs.z_est, 3),
                    yaw_true_deg=round(math.degrees(gt["yaw"]), 2),
                    drift_while_standing_true_mm=None if not stand else
                    [round(1000 * (stand[-1]["gt"][i] - stand[0]["gt"][i]), 1) for i in (0, 1)]),
        close_in=dict(walked_true_m=round(ci_dist, 3), dead_reckoned_m=round(ci_dr, 3),
                      sim_s=round(len(ci) * DT, 2),
                      true_per_estimated_distance=None if len(ci) < 2 or abs(ci[-1]["est"][0] - ci[0]["est"][0]) < 1e-3 else
                      round((ci[-1]["gt"][0] - ci[0]["gt"][0]) / (ci[-1]["est"][0] - ci[0]["est"][0]), 3),
                      coast_after_stop_true_m=None if not st or not ci else round(st[-1]["gt"][0] - ci[-1]["gt"][0], 3)),
        arm_joint_speed_peak_measured_rad_s={k: round(v, 3) for k, v in arm_speed_peak.items()},
        arm_joint_speed_peak_commanded_rad_s=round(hs.peak_cmd_speed, 3), arm_speed_cap_rad_s=args.arm_speed,
        hand_err_mm_last_2s=None if not hand_rows else {
            s: dict(mean=[round(float(v), 1) for v in np.mean([r["hand"]["err_mm"][s] for r in hand_rows[-100:]], 0)],
                    max_abs=[round(float(v), 1) for v in np.abs([r["hand"]["err_mm"][s] for r in hand_rows[-100:]]).max(0)])
            for s in ("left", "right")},
        station_front_clearance=extents, model_vs_sim_palm_mm=model_err, ik=hs.info,
        touched_station=sorted(touched), fell=fell,
        contacts_by_mode={m: sorted({c for r in log if r["mode"] == m for c in r.get("contact", [])})
                          for m in HAND_MODES if any(r["mode"] == m and "contact" in r for r in log)},
        lean_cmd_rad=args.lean)
    print("HANDS", json.dumps(summary["hands"], indent=1, default=float), flush=True)
if pp is not None and pp.mode is not None:
    def _marker_rows(mid):          # head-camera frames whose fix contains marker `mid` (alone or with others)
        rows = [r for r in log if r.get("cam") and mid in r["cam"]["ids"]]
        return dict(
            size_m=float(L.MARKERS[mid].size), name=L.MARKERS[mid].name,
            seen_frames=len(rows),
            used_frames=sum(1 for r in rows if r["cam"]["used"]),
            seen_alone_frames=sum(1 for r in rows if r["cam"]["ids"] == [mid]),
            xy_err_mm_median=None if not rows else round(float(np.median([
                1000 * math.hypot(r["cam"]["x"] - r["gt"][0], r["cam"]["y"] - r["gt"][1]) for r in rows
            ])), 1),
        )

    # sim ID 2 = the far-right rim sticker (real ID 0); until 2026-11-29 it was the near-right corner
    summary["corner_marker_id2"] = _marker_rows(2)
    summary["rim_markers"] = {str(i): _marker_rows(i) for i in sorted(L.RIM_IDS)}
    rim_rows = [r for r in log if r.get("cam") and set(r["cam"]["ids"]) & L.RIM_IDS]
    summary["rim_markers"]["any"] = dict(
        seen_frames=len(rim_rows), used_frames=sum(1 for r in rim_rows if r["cam"]["used"]),
        rim_only_frames=sum(1 for r in rim_rows if set(r["cam"]["ids"]) <= L.RIM_IDS))
    summary["pick_place"] = pp.summary_dict()
    print("PICK_PLACE", json.dumps(summary["pick_place"], indent=1, default=float), flush=True)
(out / f"{PREFIX}_log.json").write_text(json.dumps(dict(summary=summary, ticks=log), default=float))
print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k not in ("fix_intervals", "hands")}, indent=1, default=float), flush=True)
print("FIX INTERVALS", json.dumps(intervals), flush=True)

# ------------------------------------------------------------------ video + contact sheet
n_frames = len(frame_ticks)
if n_frames:
    fps = 1.0 / cam_dt
    ff = sorted(glob.glob(str(ROOT / ".venv" / "Lib" / "site-packages" / "imageio_ffmpeg" / "binaries" / "ffmpeg*.exe")))
    if ff:
        mp4 = out / f"{PREFIX}.mp4"
        subprocess.run([ff[0], "-y", "-loglevel", "error", "-framerate", f"{fps:g}", "-i", str(frames_dir / "%04d.jpg"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-r", "25", "-movflags", "+faststart", str(mp4)],
                       check=True)
        print(f"VIDEO {mp4} {n_frames} frames {mp4.stat().st_size / 1e6:.1f} MB", flush=True)
    else:
        print("no ffmpeg found in .venv (imageio-ffmpeg); frames are in", frames_dir, flush=True)
    k_walk = next((i for i, tk in enumerate(frame_ticks) if log[tk - 1]["mode"] == "walk"), 0)
    k_hold = next((i for i, tk in enumerate(frame_ticks) if log[tk - 1]["mode"] == "hold"), n_frames - 1)
    pick = [0, k_walk] + [int(round(k_walk + f * (k_hold - k_walk))) for f in (0.3, 0.6, 0.85)] + [n_frames - 1]
    tiles = [cv2.resize(cv2.imread(str(frames_dir / f"{min(n_frames - 1, max(0, k)):04d}.jpg")), (1440, 576), interpolation=cv2.INTER_AREA)
             for k in pick]
    sheet = np.concatenate([np.concatenate(tiles[i:i + 2], 1) for i in range(0, 6, 2)], 0)
    cv2.imwrite(str(out / "pipeline_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("SHEET", out / "pipeline_sheet.jpg", flush=True)
if hs is not None and "last" in stills:
    _set_still_cams(True)
    extra_ims = grab(subframes=8, include_stills=True)
    for _vn in ("side", "top"):
        stills["last"]["ims"][_vn] = extra_ims[_vn]

    def still(snap, view, text):
        im = snap["ims"][view].copy()
        if view in HCAM:
            keep, hs.targets = hs.targets, snap["targets"]
            draw_hands(im, *HCAM[view], palms=snap["palms"], r=1.0 if view == "close" else 1.3)
            hs.targets = keep
        im = cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)
        label(im, text, fs=0.6)
        return im

    last, first = stills["last"], stills.get("prompt", stills["last"])
    he = hand_errors(last["palms"])
    e_txt = "palm - (true midpoint + clearance) x y z mm: L {:+.0f} {:+.0f} {:+.0f}  R {:+.0f} {:+.0f} {:+.0f}".format(*he["left"], *he["right"])
    sheet = np.concatenate([
        np.concatenate([still(last, "side", f"side view, final pose (t = {last['t']:.1f} s, {last['mode']})"),
                        still(last, "top", "top view, final pose (robot at the bottom, +y to the left)")], 1),
        np.concatenate([still(first, "close", f"at the prompt (t = {first['t']:.1f} s): arms in the carry pose"),
                        still(last, "close", "final pose")], 1),
        np.concatenate([still(last, "head", "head camera, final pose"),
                        np.full((540, 960, 3), 25, np.uint8)], 1)], 0)
    for k, line in enumerate([e_txt, f"palms {args.palms}, clearance {args.clearance:.2f} m, pelvis {NEAR_FACE_GT - gt['pos'][0]:.3f} m from the near face (true)",
                              f"pulled back along the batt edges: {100 * hs.shift:.1f} cm" if hs.shift > 0 else "full target reachable",
                              "magenta: true side midpoints (dot) and the points above them (cross)",
                              "yellow circle: commanded target (from the estimates)   green: true palm centres",
                              f"touched: {sorted(touched) or 'nothing'}   fell: {fell}"]):
        cv2.putText(sheet, line, (980, 1080 + 60 + 44 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / "pipeline_hands_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("HANDS SHEET", out / "pipeline_hands_sheet.jpg", flush=True)
if pp is not None and pp.milestones:
    _set_still_cams(True)
    extra_ims = grab(subframes=8, include_stills=True)
    keys = ["s1_wide_above", "s2_wide_down", "s3_close_10cm", "s4_lifted_slip", "s5_aligned_box", "s6_placed"]
    titles = [
        "1. Matched batt rot + wide arms above (15 cm gap)",
        "2. Arms lowered alongside batt (15 cm gap)",
        "3. Arms closed to 10 cm gap on each side",
        "4. Lifted + faulty grip rotated batt",
        "5. Camera re-detected angle -> aligned over box",
        "6. Placed centre-to-centre & angle-matched on box",
    ]
    tiles = []
    for k, ttl in zip(keys, titles):
        src = pp.milestones.get(k, pp.milestones.get("s6_placed"))
        if src is None:
            continue
        tile = cv2.resize(src, (960, 405), interpolation=cv2.INTER_AREA)
        label(tile, ttl, org=(12, 28), fs=0.62, col=(120, 255, 255))
        tiles.append(tile)
    while len(tiles) < 6:
        tiles.append(np.zeros((405, 960, 3), np.uint8))
    top_im = extra_ims["top"].copy()
    draw_place_overlay(top_im, *HCAM["top"], palms=hand_true, r=1.2)
    top_im = cv2.resize(top_im, (960, 540), interpolation=cv2.INTER_AREA)
    label(top_im, "Final top view: placed batt on wooden box (cyan = box rim & centre)", org=(12, 28), fs=0.62)
    side_im = extra_ims["side"].copy()
    draw_place_overlay(side_im, *HCAM["side"], palms=hand_true, r=1.2)
    side_im = cv2.resize(side_im, (960, 540), interpolation=cv2.INTER_AREA)
    label(side_im, "Final side view: batt resting on wooden box rim", org=(12, 28), fs=0.62)
    grid = np.concatenate([
        np.concatenate(tiles[0:2], 1),
        np.concatenate(tiles[2:4], 1),
        np.concatenate(tiles[4:6], 1),
        np.concatenate([top_im, side_im], 1),
    ], 0)
    cv2.imwrite(str(out / "pick_place_sheet.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("PICK_PLACE SHEET", out / "pick_place_sheet.jpg", flush=True)
if args.gui and app.is_running():
    print("\nDone. Look around in the window; press Enter here (or close the window) to quit.", flush=True)
    read_terminal_line()
omni.timeline.get_timeline_interface().stop()
app.close()
