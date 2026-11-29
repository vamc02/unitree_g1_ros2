"""6-step interactive pick, faulty-grip slip, camera re-alignment, and box placement in Isaac Sim.

Stages (each preceded by a terminal Enter gate when --wait-enter is set, or a 0.9 s pause headless):
  Step 1/6: Walk to rotated aside batt (10-15 deg), match its rotation, spread arms wide above it (15 cm side gap).
  Step 2/6: Lower arms alongside the batt (keeping the 15 cm side gap).
  Step 3/6: Close arms inward to a 10 cm gap on each side (not to actual batt dimensions).
  Step 4/6: Lift the batt; faulty hand grips let the batt rotate/slip in the grasp.
  Step 5/6: Carry to wooden box, measure new batt angle & centre from the camera, rotate/align centre-to-centre over box.
  Step 6/6: Lower & place the aligned batt onto the wooden box (ready for pressing down later), then retract arms.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from isaac import g1_walk as W
from isaac import hands as H
from isaac import scene as S
from perception import locate as L

DT = W.CONTROL_DT
PLACE_MODES = (
    "pp_raise",
    "pp_closein",
    "pp_lean1",
    "pp_prompt1", "pp_wide_above",
    "pp_prompt2", "pp_wide_down",
    "pp_prompt3", "pp_close_10cm",
    "pp_prompt4", "pp_lift",
    "pp_prompt5", "pp_backup", "pp_walk_insp", "pp_walk_box", "pp_lean_box", "pp_align_box", "pp_hover_trim",
    "pp_prompt6", "pp_place_down", "pp_retract",
)

WIDE_OUTSET = 0.15          # Step 1 & 2: 15 cm gap on each side ("arms a bit farther away from the batt")
CLOSE_OUTSET = 0.10         # Step 3+:    10 cm gap on each side ("not to actual dimensions, 10 cm gap each side")
ABOVE_CLEAR = 0.10          # Step 1:     10 cm above the batt's top face
LIFT_Z = 1.02               # Step 4:     palm z when lifted (batt bottom ~0.96 m, 13 cm clear of 0.83 m box walls)
CARRY_D = 0.36              # Step 4-5:   palm midpoint forward distance while carrying
GRASP_D = 0.34              # Step 1-3:   pelvis -> batt centre distance along batt heading at aside table
PLACE_D = 0.39              # Step 5-6:   pelvis -> palm midpoint distance along placement heading at box
BOX_HOVER_Z = 0.98          # Step 5:     batt centre z when aligned above the wooden box (bottom at 0.92 m, 9 cm clear)
PROMPT_S = 0.9              # headless pause at each Enter prompt so the banner is readable in the video
TRIM_S = 0.7                # closed-loop resolved-rate trim after each arm trajectory
SERVO_GAIN = 2.2
INSPECT_XY = np.array([-0.55, 0.22])    # unobstructed webcam view of Marker 0, Marker 1, and carried batt


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def rot2(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def min_jerk(s: float) -> float:
    s = float(np.clip(s, 0.0, 1.0))
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


class PickPlaceStage:
    def __init__(self, args, cfg, stage, g1, est, out_dir: Path, grab_fn, true_palms_fn, batt_gt_init: dict):
        self.args = args
        self.cfg = cfg
        self.stage = stage
        self.g1 = g1
        self.est = est
        self.out = out_dir
        self.grab = grab_fn
        self.true_palms = true_palms_fn
        self.H = H
        self.ik = H.HandIK()
        self.names = W.JOINT_NAMES[15:]
        self.lim = np.array([self.ik.lim[n] for n in self.names])
        self.arm_cmd = np.zeros(14)
        self.peak_cmd_speed = 0.0
        self.mode: str | None = None
        self.t0 = 0.0
        self.mv = None
        self.targets = None
        self.anchor = None
        self.prev_vel = np.zeros(3)
        self.msg = ""
        self.T_root = np.eye(4)
        self.z_est = 0.75

        # True batt state (updated every tick while carried; ground truth is NEVER read by the controller)
        self.batt_true_xyz = np.array([batt_gt_init["x"], batt_gt_init["y"], batt_gt_init["z"]], float)
        self.batt_true_yaw_deg = float(batt_gt_init["yaw_deg"])
        self.carrying_batt = False
        self.grasp_dxy0 = np.zeros(2)
        self.grasp_dz0 = 0.0
        self.grasp_dyaw0 = 0.0
        self.slip_frac = 0.0
        self.slip_yaw_rad = math.radians(float(args.grip_slip_deg))
        self.slip_xy = np.array([0.015, -0.010])     # 1.5 cm forward, 1.0 cm lateral faulty-grip slip

        # Controller-side estimates (only from webcam, head-cam ArUco, IMU, and joint encoders)
        self.batt1_c = np.zeros(3)
        self.batt1_yaw = 0.0
        self.close_goal_xy = np.zeros(2)
        self.close_goal_yaw = 0.0
        self.batt2_cam = None
        self.redetect_vis = None
        self.place_yaw = 0.0
        self.M_place_body_xy = np.array([PLACE_D, 0.0])
        self.M_place_hand_yaw_off = 0.0
        self.M_place_z_above = BOX_HOVER_Z
        self.M_place_z_down = cfg.rim_z + 0.0025 + cfg.batt_size[2] / 2
        self.dz_in_hands_est = 0.0
        self.pelvis_place_xy = np.zeros(2)
        self.static_cam_json = out_dir / "static_T_box_cam.json"
        self.box_walk_settled_t = None
        self.box_walk_checked = False
        self.lean_start = 0.0
        self.lean_target = 0.0
        self.milestones = {}
        self.info = {}
        self.aborted = False

    # ------------------------------------------------------------------ kinematics & state
    def state(self, imu, q):
        qd = dict(zip(W.JOINT_NAMES, (float(v) for v in q)))
        roll, pitch = H.roll_pitch_from_gravity(imu["projected_gravity"])
        k = self.ik.fk(qd, H.T_pelvis(0, 0, 0, self.est.yaw, roll, pitch))
        feet = np.array([k["p"][H.FOOT_LINK[s]] for s in ("left", "right")])
        z = float(-feet[:, 2].min() + H.SOLE_BELOW_ANKLE)
        fxy = feet[:, :2].mean(0)
        if self.anchor is not None:
            self.est.p = self.anchor - fxy
        self.T_root, self.z_est = H.T_pelvis(self.est.p[0], self.est.p[1], z, self.est.yaw, roll, pitch), z
        return qd, self.T_root, fxy

    def est_palm_frame_body(self, qd, imu):
        """Palm-midpoint in the robot's heading-aligned pelvis frame (independent of est.p!)."""
        roll, pitch = H.roll_pitch_from_gravity(imu["projected_gravity"])
        k = self.ik.fk(qd, H.T_pelvis(0, 0, self.z_est, 0.0, roll, pitch))
        pL = self.ik.palm(k, "left")[0]
        pR = self.ik.palm(k, "right")[0]
        M_b = 0.5 * (pL + pR)
        u = pL - pR
        yaw_b = math.atan2(-u[0], u[1])
        return M_b, yaw_b

    def true_palm_frame(self):
        tp = self.true_palms()
        pL, pR = tp["left"][0], tp["right"][0]
        M = 0.5 * (pL + pR)
        u = pL - pR
        yaw_h = math.atan2(-u[0], u[1])
        return M, yaw_h, tp

    def update_carried_batt(self):
        if not self.carrying_batt:
            return
        M, yaw_h, _ = self.true_palm_frame()
        dxy = self.grasp_dxy0 + self.slip_frac * self.slip_xy
        dyaw = self.grasp_dyaw0 + self.slip_frac * self.slip_yaw_rad
        bxy = M[:2] + rot2(yaw_h) @ dxy
        bz = float(M[2] + self.grasp_dz0)
        if abs(bxy[0] - self.cfg.box_x) < 0.30 and abs(bxy[1]) < 0.30:
            bz = max(bz, self.cfg.rim_z + 0.0025 + self.cfg.batt_size[2] / 2)
        byaw_deg = math.degrees(wrap(yaw_h + dyaw))
        self.batt_true_xyz = np.array([float(bxy[0]), float(bxy[1]), bz])
        self.batt_true_yaw_deg = byaw_deg
        S.set_batt_pose(self.stage, self.batt_true_xyz, self.batt_true_yaw_deg)

    # ------------------------------------------------------------------ arm trajectory & servo
    def set_cmd(self, new):
        self.peak_cmd_speed = max(self.peak_cmd_speed, float(np.abs(new - self.arm_cmd).max() / DT))
        self.arm_cmd = np.asarray(new, float).copy()

    def plan_arm_move(self, qd, T_root, targets, t, w_rot=0.15):
        self.targets = targets
        qs, e = self.ik.solve_best(qd, targets, T_root, iters=180, w_rot=w_rot)
        q1 = np.array([qs[n] for n in self.names])
        d = float(np.abs(q1 - self.arm_cmd).max())
        dur = max(1.0, 1.875 * d / self.args.arm_speed)
        self.mv = dict(q0=self.arm_cmd.copy(), q1=q1, t0=t, T=dur)
        return dur, e

    def eval_move(self, t):
        s = min_jerk((t - self.mv["t0"]) / self.mv["T"])
        return self.mv["q0"] + (self.mv["q1"] - self.mv["q0"]) * s

    def servo(self, qd, T_root, w_rot=0.15):
        if self.targets is None:
            return
        dq = self.ik.servo_step(qd, self.targets, T_root, gain=SERVO_GAIN, w_rot=w_rot)
        step = np.clip(np.array([dq[n] for n in self.names]) * DT, -self.args.arm_speed * DT, self.args.arm_speed * DT)
        q_meas = np.array([qd[n] for n in self.names])
        new = np.clip(self.arm_cmd + step, self.lim[:, 0], self.lim[:, 1])
        self.set_cmd(np.clip(new, q_meas - 0.35, q_meas + 0.35))

    def body_grasp_targets(self, body_xy, z_world, outset, yaw_off=0.0, pitch_deg=6.0):
        """Palm targets expressed in the robot's current estimated pelvis heading frame (drift-immune!)."""
        c_xy = self.est.p + rot2(self.est.yaw) @ np.asarray(body_xy, float)
        c = np.array([c_xy[0], c_xy[1], float(z_world)])
        return H.grasp_targets(c, wrap(self.est.yaw + yaw_off), outset=outset, dz=0.0, pitch_deg=pitch_deg)

    # ------------------------------------------------------------------ walking helper
    def walk_step(self, goal_xy, goal_yaw, pos_tol=0.035, yaw_tol_deg=3.0, vx_lim=(-0.20, 0.22), vy_lim=0.16, wz_lim=0.38):
        e = np.asarray(goal_xy, float) - self.est.p
        dist = float(np.linalg.norm(e))
        yerr = wrap(goal_yaw - self.est.yaw)
        done = dist <= pos_tol and abs(yerr) <= math.radians(yaw_tol_deg)
        if done:
            return np.zeros(3), True, dist, yerr
        v = 1.0 * (rot2(-self.est.yaw) @ e)
        n = float(np.linalg.norm(v))
        if 1e-6 < n < 0.10 and dist > pos_tol:
            v *= 0.10 / n
        elif dist <= pos_tol:
            v[:] = 0.0
        v = np.array([np.clip(v[0], vx_lim[0], vx_lim[1]), np.clip(v[1], -vy_lim, vy_lim)])
        wz = float(np.clip(1.4 * yerr, -wz_lim, wz_lim))
        if dist <= pos_tol and 0.0 < abs(wz) < 0.12:
            wz = math.copysign(0.12, wz)
        lim = np.array([1.0 * DT, 1.0 * DT, 3.0 * DT])
        cmd = self.prev_vel + np.clip(np.array([v[0], v[1], wz]) - self.prev_vel, -lim, lim)
        self.prev_vel = cmd
        return cmd, False, dist, yerr

    # ------------------------------------------------------------------ interactive prompt
    def prompt_gate(self, step_num: int, text: str):
        self.msg = f"[Step {step_num}/6] {text}"
        print("\n" + self.msg, flush=True)
        if self.args.wait_enter:
            ans = getattr(self.args, "read_line", sys.stdin.readline)()
            if ans and ans.strip().lower() in ("q", "quit", "exit"):
                print("Quit requested from terminal: stopping.", flush=True)
                self.aborted = True
            else:
                print(f"Enter received -> executing Step {step_num}/6.", flush=True)
        else:
            print(f"(headless: auto-continuing after {PROMPT_S:.1f} s)", flush=True)

    # ------------------------------------------------------------------ webcam detection helper
    def _run_webcam_locate(self, png_name: str, extra_flags: list[str]):
        web_bgr = self.grab(subframes=8)["web"]
        img = self.out / png_name
        cv2.imwrite(str(img), web_bgr)
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("PYTHON")}
        t0 = time.time()
        root = Path(__file__).resolve().parents[1]
        cmd = [str(root / ".venv-perception" / "Scripts" / "python.exe"),
               "-m", "perception.locate", "batt", *extra_flags, str(img)]
        p = subprocess.run(cmd, cwd=str(root), env=env, capture_output=True, text=True, timeout=300)
        if p.returncode != 0 or "{" not in p.stdout:
            raise RuntimeError(f"perception.locate failed ({p.returncode}): {p.stderr[-1500:]}")
        res = list(json.loads(p.stdout[p.stdout.index("{"):]).values())[0]
        res["subprocess_s"] = round(time.time() - t0, 1)
        return web_bgr, res

    def redetect_carried_batt(self, qd, imu):
        web_bgr, res = self._run_webcam_locate("webcam_redetect.png", ["--carried"])
        print("BATT_REDETECT", json.dumps({k: res.get(k) for k in ("ok", "why", "world", "iou", "marker_ids", "subprocess_s")}), flush=True)
        if not res.get("ok"):
            raise RuntimeError(f"Carried batt not detected by webcam: {res.get('why')}")

        self.batt2_cam = res
        w = res["world"]
        b_cam_xy = np.array([w["x"], w["y"]], float)
        b_cam_z = float(w["z"])
        b_cam_yaw = math.radians(float(w["yaw_deg"]))

        T_wc = np.array(res["T_world_cam"])
        T_box_cam = L.T_from(np.eye(3), -L.BOX_IN_WORLD) @ T_wc
        mk = L.detect_markers(web_bgr)
        vis = L.draw(web_bgr, mk, res["box"], None, T_box_cam, L.WEBCAM_CAM,
                     f"carried batt x {w['x']:.3f} y {w['y']:.3f} z {w['z']:.3f} yaw {w['yaw_deg']:+.1f} deg")
        cv2.imwrite(str(self.out / "webcam_redetect.jpg"), vis)
        self.redetect_vis = dict(corners={i: c / 3.0 for i, c in mk.items()}, batt=res["box"],
                                 T_box_cam=T_box_cam, T_world_cam=T_wc, world=w)

        # Body-frame palm midpoint from measured joints + IMU (100% independent of any prior est.p drift!)
        M_body, yaw_h_body = self.est_palm_frame_body(qd, imu)
        yaw_h_world = wrap(self.est.yaw + yaw_h_body)
        dyaw_in_h = wrap(b_cam_yaw - yaw_h_world)
        self.dz_in_hands_est = b_cam_z - float(M_body[2])

        # Also update est.p from camera batt pose minus body-frame palm midpoint (~1.5 cm accurate!)
        self.est.p = b_cam_xy - rot2(self.est.yaw) @ M_body[:2]

        # Required body yaw to make batt world yaw == 0.0 deg:
        self.place_yaw = wrap(0.0 - dyaw_in_h)
        self.M_place_body_xy = np.array([PLACE_D, 0.0])
        self.M_place_hand_yaw_off = 0.0
        self.M_place_z_above = BOX_HOVER_Z - self.dz_in_hands_est
        self.M_place_z_down = (self.cfg.rim_z + 0.0025 + self.cfg.batt_size[2] / 2) - self.dz_in_hands_est

        # Relative pelvis walk needed: move batt from b_cam_xy to BOX_IN_WORLD[:2], accounting for body turn + arm extension!
        box_xy = L.BOX_IN_WORLD[:2].copy()
        delta_b_from_turn_and_arms = rot2(self.place_yaw) @ self.M_place_body_xy - rot2(self.est.yaw) @ M_body[:2]
        delta_pelvis = (box_xy - b_cam_xy) - delta_b_from_turn_and_arms
        self.pelvis_place_xy = self.est.p + delta_pelvis

        self.info["camera_realign"] = dict(
            batt_cam_world=dict(x=round(float(w["x"]), 4), y=round(float(w["y"]), 4),
                                z=round(float(w["z"]), 4), yaw_deg=round(float(w["yaw_deg"]), 2)),
            batt_true_at_redetect=dict(x=round(float(self.batt_true_xyz[0]), 4), y=round(float(self.batt_true_xyz[1]), 4),
                                       z=round(float(self.batt_true_xyz[2]), 4), yaw_deg=round(float(self.batt_true_yaw_deg), 2)),
            measured_slip_in_hands_deg=round(math.degrees(dyaw_in_h), 2),
            compensated_robot_yaw_deg=round(math.degrees(self.place_yaw), 2),
            pelvis_place_goal_xy=[round(float(v), 4) for v in self.pelvis_place_xy],
        )
        print("CAMERA_REALIGN", json.dumps(self.info["camera_realign"]), flush=True)

    def _box_cam_flags(self) -> list[str]:
        flags = ["--near-box", "--no-rot"]
        if self.static_cam_json.exists():
            flags += ["--cam-pose", str(self.static_cam_json)]
        bg = self.out / "webcam_detect.png"
        if bg.exists():
            flags += ["--bg-img", str(bg)]
        return flags

    def verify_box_stance(self, qd, imu):
        """At the end of pp_walk_box (when the robot's body blocks the front/floor ArUco markers from the tripod
        webcam), use the static t=0 box-camera calibration + background frame to check carried batt xy."""
        web_bgr, res = self._run_webcam_locate("webcam_box_stance.png", self._box_cam_flags())
        print("BATT_BOX_STANCE", json.dumps({k: res.get(k) for k in ("ok", "why", "world", "iou", "subprocess_s")}), flush=True)
        if not res.get("ok"):
            return 0.0, 0.0
        w = res["world"]
        b_cam_xy = np.array([w["x"], w["y"]], float)
        M_body, _ = self.est_palm_frame_body(qd, imu)
        self.est.p = b_cam_xy - rot2(self.est.yaw) @ M_body[:2]
        box_xy = L.BOX_IN_WORLD[:2].copy()
        delta_b = rot2(self.place_yaw) @ self.M_place_body_xy - rot2(self.est.yaw) @ M_body[:2]
        self.pelvis_place_xy = self.est.p + ((box_xy - b_cam_xy) - delta_b)
        rem_d = float(np.linalg.norm(self.pelvis_place_xy - self.est.p))
        rem_y = abs(wrap(self.place_yaw - self.est.yaw))
        self.info["box_stance_check"] = dict(
            batt_cam_world=dict(x=round(float(w["x"]), 4), y=round(float(w["y"]), 4), z=round(float(w["z"]), 4)),
            updated_est_pelvis_xy=[round(float(v), 4) for v in self.est.p],
            remaining_walk_m=round(rem_d, 4),
            remaining_yaw_deg=round(math.degrees(rem_y), 2),
        )
        return rem_d, rem_y

    def hover_trim_from_camera(self, qd, T_root, t):
        """Once hovering 10 cm above the wooden box, take one more camera fix of the batt over the box (using the
        locked static t=0 box-to-camera pose) and trim the arm xy targets before lowering onto the box."""
        web_bgr, res = self._run_webcam_locate("webcam_hover.png", self._box_cam_flags())
        print("BATT_HOVER_TRIM", json.dumps({k: res.get(k) for k in ("ok", "why", "world", "iou", "subprocess_s")}), flush=True)
        if not res.get("ok"):
            self.mv = dict(q0=self.arm_cmd.copy(), q1=self.arm_cmd.copy(), t0=t, T=0.3)
            return
        w = res["world"]
        T_wc = np.array(res["T_world_cam"])
        T_box_cam = L.T_from(np.eye(3), -L.BOX_IN_WORLD) @ T_wc
        mk = L.detect_markers(web_bgr)
        vis = L.draw(web_bgr, mk, res["box"], None, T_box_cam, L.WEBCAM_CAM,
                     f"hover over box x {w['x']:.3f} y {w['y']:.3f} yaw {w['yaw_deg']:+.1f} deg")
        cv2.imwrite(str(self.out / "webcam_hover.jpg"), vis)
        self.redetect_vis = dict(corners={i: c / 3.0 for i, c in mk.items()}, batt=res["box"],
                                 T_box_cam=T_box_cam, T_world_cam=T_wc, world=w)

        # Residual world xy error of hovering batt vs box centre (0.44, 0.0) -> convert to body-frame arm trim!
        err_world_xy = np.array([w["x"], w["y"]], float) - L.BOX_IN_WORLD[:2]
        err_body_xy = np.clip(rot2(-self.est.yaw) @ err_world_xy, -0.055, 0.055)
        self.M_place_body_xy = np.clip(self.M_place_body_xy - err_body_xy, [0.32, -0.055], [0.43, 0.055])
        tg = self.body_grasp_targets(self.M_place_body_xy, self.M_place_z_above, outset=CLOSE_OUTSET,
                                     yaw_off=self.M_place_hand_yaw_off, pitch_deg=6.0)
        self.plan_arm_move(qd, T_root, tg, t)
        self.info["hover_camera_trim"] = dict(
            hover_cam_world=dict(x=round(float(w["x"]), 4), y=round(float(w["y"]), 4), z=round(float(w["z"]), 4)),
            applied_body_trim_mm=[round(float(-1000 * v), 1) for v in err_body_xy],
        )

    # ------------------------------------------------------------------ state machine transitions
    def enter(self, mode: str, t: float, imu, q, batt1=None):
        qd, T_root, fxy = self.state(imu, q)
        self.mode, self.t0 = mode, t
        self.prev_vel = np.zeros(3)

        if mode == "pp_raise":
            w = batt1["world"]
            T_box_cam0 = L.T_from(np.eye(3), -L.BOX_IN_WORLD) @ np.array(batt1["T_world_cam"], float)
            self.static_cam_json.write_text(json.dumps(dict(
                T_box_cam=T_box_cam0.tolist(), ids=batt1.get("marker_ids", [0, 1]),
                reproj_px=float(batt1.get("reproj_px", 0.0)),
            )))
            self.batt1_c = np.array([w["x"], w["y"], w["z"]], float)
            self.batt1_yaw = math.radians(float(w["yaw_deg"]))
            tg = self.body_grasp_targets([0.26, 0.0], self.z_est + 0.25, outset=0.05, pitch_deg=0.0)
            self.plan_arm_move(qd, T_root, tg, t)
            u_b = np.array([math.cos(self.batt1_yaw), math.sin(self.batt1_yaw)])
            self.close_goal_xy = self.batt1_c[:2] - GRASP_D * u_b
            self.close_goal_yaw = self.batt1_yaw
            self.info["batt1_detected"] = dict(x=round(float(w["x"]), 4), y=round(float(w["y"]), 4),
                                               z=round(float(w["z"]), 4), yaw_deg=round(float(w["yaw_deg"]), 2))
            print(f"PP raise: close_goal={self.close_goal_xy.round(3).tolist()} yaw={math.degrees(self.close_goal_yaw):+.1f} deg", flush=True)

        elif mode == "pp_closein":
            self.est.scale = np.array([0.75, 0.65])

        elif mode == "pp_lean1":
            self.anchor = self.est.p + fxy
            self.lean_start = float(self.g1.rpy_cmd[1])
            self.lean_target = 0.20

        elif mode == "pp_prompt1":
            self.prompt_gate(1, f"Robot aligned to aside batt ({math.degrees(self.est.yaw):+.1f} deg). "
                                f"Press Enter to spread arms wide above batt ({int(100*WIDE_OUTSET)} cm side gap)...")

        elif mode == "pp_wide_above":
            dz = self.cfg.batt_size[2] / 2 + ABOVE_CLEAR
            tg = H.grasp_targets(self.batt1_c, self.batt1_yaw, outset=WIDE_OUTSET, dz=dz, pitch_deg=0.0)
            dur, e = self.plan_arm_move(qd, T_root, tg, t)
            self.info["step1_wide_above_ik_mm"] = {s: round(v["pos_mm"], 1) for s, v in e.items()}

        elif mode == "pp_prompt2":
            self.prompt_gate(2, f"Arms wide above batt ({int(100*WIDE_OUTSET)} cm side gap). "
                                "Press Enter to lower arms alongside the batt...")

        elif mode == "pp_wide_down":
            tg = H.grasp_targets(self.batt1_c, self.batt1_yaw, outset=WIDE_OUTSET, dz=0.0, pitch_deg=12.0)
            dur, e = self.plan_arm_move(qd, T_root, tg, t)
            self.info["step2_wide_down_ik_mm"] = {s: round(v["pos_mm"], 1) for s, v in e.items()}

        elif mode == "pp_prompt3":
            self.prompt_gate(3, f"Arms alongside batt. Press Enter to close arms to {int(100*CLOSE_OUTSET)} cm gap on each side...")

        elif mode == "pp_close_10cm":
            tg = H.grasp_targets(self.batt1_c, self.batt1_yaw, outset=CLOSE_OUTSET, dz=0.0, pitch_deg=10.0)
            dur, e = self.plan_arm_move(qd, T_root, tg, t)
            self.info["step3_close_10cm_ik_mm"] = {s: round(v["pos_mm"], 1) for s, v in e.items()}

        elif mode == "pp_prompt4":
            M, yaw_h, _ = self.true_palm_frame()
            self.grasp_dxy0 = rot2(-yaw_h) @ (self.batt_true_xyz[:2] - M[:2])
            self.grasp_dz0 = float(self.batt_true_xyz[2] - M[2])
            self.grasp_dyaw0 = wrap(math.radians(self.batt_true_yaw_deg) - yaw_h)
            self.carrying_batt = True
            self.slip_frac = 0.0
            self.prompt_gate(4, f"Arms closed ({int(100*CLOSE_OUTSET)} cm side gap). "
                                f"Press Enter to lift batt (faulty grip rotates batt {self.args.grip_slip_deg:+.1f} deg)...")

        elif mode == "pp_lift":
            self.lean_start = float(self.g1.rpy_cmd[1])
            self.lean_target = 0.04
            T_up = H.T_pelvis(self.est.p[0], self.est.p[1], self.z_est, self.est.yaw, 0.0, 0.0)
            tg = self.body_grasp_targets([CARRY_D, 0.0], LIFT_Z, outset=CLOSE_OUTSET, pitch_deg=2.0)
            qd_up = dict(qd)
            qd_up["waist_pitch_joint"] = 0.05
            dur, e = self.plan_arm_move(qd_up, T_up, tg, t)
            self.info["step4_lift_ik_mm"] = {s: round(v["pos_mm"], 1) for s, v in e.items()}

        elif mode == "pp_prompt5":
            self.prompt_gate(5, "Batt lifted (rotated by faulty grip). Press Enter to carry to box, "
                                "measure new batt angle from camera, and align centre-to-centre...")

        elif mode == "pp_backup":
            self.anchor = None
            self.est.scale = np.array([0.75, 0.65])
            self.backup_goal_xy = np.array([-0.52, self.est.p[1]])
            self.backup_goal_yaw = self.est.yaw

        elif mode == "pp_walk_insp":
            self.insp_arrived_t = None

        elif mode == "pp_walk_box":
            self.est.scale = np.array([0.48, 0.85])
            self.box_walk_settled_t = None
            self.box_walk_checked = False

        elif mode == "pp_lean_box":
            self.anchor = self.est.p + fxy
            self.lean_start = float(self.g1.rpy_cmd[1])
            self.lean_target = 0.27

        elif mode == "pp_align_box":
            tg = self.body_grasp_targets(self.M_place_body_xy, self.M_place_z_above, outset=CLOSE_OUTSET,
                                         yaw_off=self.M_place_hand_yaw_off, pitch_deg=6.0)
            dur, e = self.plan_arm_move(qd, T_root, tg, t)
            self.info["step5_align_box_ik_mm"] = {s: round(v["pos_mm"], 1) for s, v in e.items()}

        elif mode == "pp_hover_trim":
            self.hover_trim_from_camera(qd, T_root, t)

        elif mode == "pp_prompt6":
            self.prompt_gate(6, "Batt aligned over wooden box (centre & angle matched from camera). "
                                "Press Enter to place the batt onto the box...")

        elif mode == "pp_place_down":
            tg = self.body_grasp_targets(self.M_place_body_xy, self.M_place_z_down, outset=CLOSE_OUTSET,
                                         yaw_off=self.M_place_hand_yaw_off, pitch_deg=10.0)
            dur, e = self.plan_arm_move(qd, T_root, tg, t)
            self.info["step6_place_down_ik_mm"] = {s: round(v["pos_mm"], 1) for s, v in e.items()}

        elif mode == "pp_retract":
            self.carrying_batt = False
            tg = self.body_grasp_targets(self.M_place_body_xy, self.M_place_z_down + 0.08, outset=WIDE_OUTSET,
                                         yaw_off=self.M_place_hand_yaw_off, pitch_deg=4.0)
            self.plan_arm_move(qd, T_root, tg, t)

    # ------------------------------------------------------------------ per-tick execution
    def tick(self, t: float, imu, q):
        if self.aborted:
            return None
        qd, T_root, _ = self.state(imu, q)
        cmd = np.zeros(3)
        m = self.mode

        if m == "pp_raise":
            self.set_cmd(self.eval_move(t))
            if t >= self.mv["t0"] + self.mv["T"] + 0.2:
                self.enter("pp_closein", t, imu, q)

        elif m == "pp_closein":
            cmd, done, _, _ = self.walk_step(self.close_goal_xy, self.close_goal_yaw, pos_tol=0.03, yaw_tol_deg=2.0,
                                             vx_lim=(-0.15, 0.16), vy_lim=0.12, wz_lim=0.35)
            if done or t - self.t0 > 18.0:
                self.enter("pp_lean1", t, imu, q)

        elif m == "pp_lean1":
            s = min(1.0, (t - self.t0) / 1.0)
            self.g1.rpy_cmd = [0.0, self.lean_start + (self.lean_target - self.lean_start) * s, 0.0]
            if t - self.t0 >= 1.4:
                self.enter("pp_prompt1", t, imu, q)

        elif m in ("pp_prompt1", "pp_prompt2", "pp_prompt3", "pp_prompt4", "pp_prompt5", "pp_prompt6"):
            nxt = {"pp_prompt1": "pp_wide_above", "pp_prompt2": "pp_wide_down",
                   "pp_prompt3": "pp_close_10cm", "pp_prompt4": "pp_lift",
                   "pp_prompt5": "pp_backup", "pp_prompt6": "pp_place_down"}[m]
            if self.args.wait_enter or (t - self.t0 >= PROMPT_S):
                self.msg = ""
                self.enter(nxt, t, imu, q)

        elif m in ("pp_wide_above", "pp_wide_down", "pp_close_10cm", "pp_align_box", "pp_hover_trim", "pp_place_down"):
            end_mv = self.mv["t0"] + self.mv["T"]
            # Refresh body-relative targets for box modes so leg-odometry sway is tracked smoothly
            if m in ("pp_align_box", "pp_hover_trim"):
                self.targets = self.body_grasp_targets(self.M_place_body_xy, self.M_place_z_above, outset=CLOSE_OUTSET,
                                                       yaw_off=self.M_place_hand_yaw_off, pitch_deg=6.0)
            elif m == "pp_place_down":
                self.targets = self.body_grasp_targets(self.M_place_body_xy, self.M_place_z_down, outset=CLOSE_OUTSET,
                                                       yaw_off=self.M_place_hand_yaw_off, pitch_deg=10.0)
            if t <= end_mv:
                self.set_cmd(self.eval_move(t))
            else:
                self.servo(qd, T_root)
            if t >= end_mv + TRIM_S:
                nxt = {"pp_wide_above": "pp_prompt2", "pp_wide_down": "pp_prompt3",
                       "pp_close_10cm": "pp_prompt4", "pp_align_box": "pp_hover_trim",
                       "pp_hover_trim": "pp_prompt6", "pp_place_down": "pp_retract"}[m]
                self.enter(nxt, t, imu, q)

        elif m == "pp_lift":
            end_mv = self.mv["t0"] + self.mv["T"]
            s = min(1.0, (t - self.mv["t0"]) / max(0.01, self.mv["T"]))
            self.slip_frac = min_jerk(s)
            self.g1.rpy_cmd = [0.0, self.lean_start + (self.lean_target - self.lean_start) * min_jerk(s), 0.0]
            if t <= end_mv:
                self.set_cmd(self.eval_move(t))
            if t >= end_mv + 0.5:
                self.slip_frac = 1.0
                self.enter("pp_prompt5", t, imu, q)

        elif m == "pp_backup":
            cmd, done, _, _ = self.walk_step(self.backup_goal_xy, self.backup_goal_yaw, pos_tol=0.05, yaw_tol_deg=5.0,
                                             vx_lim=(-0.20, 0.15), vy_lim=0.12, wz_lim=0.30)
            if self.est.p[0] <= -0.48 or done or t - self.t0 > 10.0:
                self.enter("pp_walk_insp", t, imu, q)

        elif m == "pp_walk_insp":
            if self.insp_arrived_t is None:
                cmd, done, _, _ = self.walk_step(INSPECT_XY, 0.0, pos_tol=0.045, yaw_tol_deg=3.0,
                                                 vx_lim=(-0.18, 0.20), vy_lim=0.15, wz_lim=0.35)
                if done or t - self.t0 > 14.0:
                    self.insp_arrived_t = t
            else:
                cmd = np.zeros(3)
                if t - self.insp_arrived_t >= 1.2:
                    self.redetect_carried_batt(qd, imu)
                    self.enter("pp_walk_box", t, imu, q)

        elif m == "pp_walk_box":
            if self.box_walk_settled_t is None:
                cmd, done, _, _ = self.walk_step(self.pelvis_place_xy, self.place_yaw, pos_tol=0.03, yaw_tol_deg=2.0,
                                                 vx_lim=(-0.15, 0.18), vy_lim=0.14, wz_lim=0.35)
                if done or t - self.t0 > 18.0:
                    self.box_walk_settled_t = t
            else:
                cmd = np.zeros(3)
                if t - self.box_walk_settled_t >= 0.8:
                    if not self.box_walk_checked:
                        self.box_walk_checked = True
                        rem_d, rem_y = self.verify_box_stance(qd, imu)
                        if rem_d > 0.038 or rem_y > math.radians(3.0):
                            self.box_walk_settled_t = None
                            self.t0 = t
                        else:
                            self.enter("pp_lean_box", t, imu, q)
                    else:
                        self.enter("pp_lean_box", t, imu, q)

        elif m == "pp_lean_box":
            s = min(1.0, (t - self.t0) / 1.2)
            self.g1.rpy_cmd = [0.0, self.lean_start + (self.lean_target - self.lean_start) * s, 0.0]
            if t - self.t0 >= 1.6:
                self.enter("pp_align_box", t, imu, q)

        elif m == "pp_retract":
            end_mv = self.mv["t0"] + self.mv["T"]
            if t <= end_mv:
                self.set_cmd(self.eval_move(t))
            if t >= end_mv + 1.5:
                return None

        self.update_carried_batt()
        return cmd

    def summary_dict(self):
        box_xy = L.BOX_IN_WORLD[:2]
        err_xy_mm = 1000.0 * (self.batt_true_xyz[:2] - box_xy)
        yaw_err_deg = float((self.batt_true_yaw_deg + 90.0) % 180.0 - 90.0)
        return dict(
            completed=bool(not self.aborted and self.mode == "pp_retract"),
            initial_aside_batt_yaw_deg=float(self.args.batt_yaw),
            faulty_grip_slip_yaw_deg=float(self.args.grip_slip_deg),
            faulty_grip_slip_xy_mm=[round(1000 * float(v), 1) for v in self.slip_xy],
            wide_side_gap_m=WIDE_OUTSET,
            close_side_gap_m=CLOSE_OUTSET,
            placed_batt_true_world=dict(
                x=round(float(self.batt_true_xyz[0]), 4),
                y=round(float(self.batt_true_xyz[1]), 4),
                z=round(float(self.batt_true_xyz[2]), 4),
                yaw_deg=round(float(self.batt_true_yaw_deg), 2),
            ),
            box_target_world=dict(x=float(box_xy[0]), y=float(box_xy[1]), rim_z=float(self.cfg.rim_z), yaw_deg=0.0),
            placement_error_vs_box=dict(
                dx_mm=round(float(err_xy_mm[0]), 1),
                dy_mm=round(float(err_xy_mm[1]), 1),
                dxy_mm=round(float(np.linalg.norm(err_xy_mm)), 1),
                yaw_deg=round(yaw_err_deg, 2),
            ),
            details=self.info,
        )
