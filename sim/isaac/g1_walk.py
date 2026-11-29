"""Unitree G1 walking in Isaac Sim (PhysX) under NVIDIA's GR00T Decoupled-WBC locomotion policy.

Policy: NVlabs/GR00T-WholeBodyControl, `decoupled_wbc/sim2mujoco/resources/robots/g1/policy/`
`GR00T-WholeBodyControl-Balance.onnx` (used when |command| <= 0.05) and `...-Walk.onnx` (otherwise).
It commands 15 joints (12 leg + 3 waist) at 50 Hz from velocity commands; the arms are held by plain PD.
All numbers (gains, default pose, scales, observation layout, rates) are copied from that repo's
`g1_gear_wbc.yaml` and `scripts/run_mujoco_gear_wbc.py`; see `GearWbcPolicy` below.
Robot model: the same repo's Isaac Lab asset `gear_sonic/data/robots/g1/g1_29dof_rev_1_0/g1_29dof_rev_1_0.usd`
(G1 29 DoF rev 1.0, no dexterous hands, 33.3 kg). Its drive gains are overwritten at `initialize()`.
Needs `third_party/GR00T-WholeBodyControl` (git clone of NVlabs/GR00T-WholeBodyControl, with git-lfs).

Usage (inside a running SimulationApp, PhysX engine, stage z up in metres):

    from isaac.g1_walk import G1Walker, setup_physics, use_physx
    use_physx()                                # Isaac Sim 6 may default to Newton
    setup_physics(stage, ground=True)          # PhysicsScene at 200 Hz, gravity 9.81 along -z, TGS, CPU;
                                               # ground=True adds an invisible collider with its top at z = 0
    g1 = G1Walker(stage, prim_path="/World/G1", position=(x, y), yaw=0.0)     # before play
    omni.timeline.get_timeline_interface().play(); app.update()
    g1.initialize()                            # after play: gains, limits, start pose
    while ...:
        g1.step(vx, vy, wz)                    # ONE call = one 50 Hz control tick = 4 physics steps of 5 ms
        imu = g1.imu()                         # what the real robot has
        gt = g1.ground_truth_base()            # evaluation only

What the stage must contain: one UsdPhysics.Scene with 200 steps per second (the policy assumes 5 ms x 4;
`setup_physics` authors it) and a static collider under the robot with its surface at z = 0 and friction
around 1. Spawn the robot with the pelvis 0.80 m above that surface (the default of `position`).

Stepping: `step()` advances PhysX itself with `SimulationManager.step(steps=4)` and does not render.
`initialize()` switches `/app/player/playSimulations` off, so `app.update()` and
`rep.orchestrator.step(delta_time=0.0)` only render and never advance physics behind the walker's back.
Render whenever a camera frame is needed (see `isaac/g1_walk_demo.py`, 25 fps = every 2nd tick).
Other dynamic bodies in the stage are simulated by the same steps.

Frames and units: world z up; robot x forward, y left, z up (pelvis frame). `vx`, `vy` [m/s] in the
robot's heading frame, `wz` [rad/s] positive = turn left (counter-clockwise seen from above).
Quaternions are (w, x, y, z). Joint arrays are in POLICY order (`JOINT_NAMES`, 29 entries), not in
PhysX order.

    use_physx() -> str
    setup_physics(stage, ground=False, scene_path="/World/PhysicsScene", ground_size=40.0, friction=1.0)
    G1Walker(stage, prim_path="/World/G1", position=(0, 0), yaw=0.0, policy_dir=None, usd_path=None)
        position (x, y) or (x, y, z) of the pelvis [m, world]; yaw [rad]. The articulation is at
        `<prim_path>/robot`, its links at `<prim_path>/robot/<link_name>` (pelvis, torso_link, ...).
        .initialize(manual_stepping=True)      after the timeline is playing
        .reset(position=None, yaw=None)        back to the spawn pose (or a new one), at rest
        .step(vx, vy, wz, render=False, advance=True) -> None
        .imu() -> dict(quat_wxyz, gyro [rad/s, body frame], projected_gravity [unit, body frame])
        .joint_state() -> dict(names, q [rad], dq [rad/s])           policy order, 29 joints
        .ground_truth_base() -> dict(pos [m, world], quat_wxyz, yaw [rad], lin_vel_world, lin_vel_body,
                                     ang_vel_body)                   pelvis link; EVALUATION ONLY
        .set_arm_targets(q14)                  14 arm joint targets [rad], order JOINT_NAMES[15:]; default zeros
        .height_cmd / .rpy_cmd                 policy's base-height [m] and torso roll/pitch/yaw commands
        .art                                   isaacsim.core.experimental.prims.Articulation (after initialize)

Behaviour measured in PhysX (see the demo log): forward speed is about 0.8 x the command, sideways about
0.65 x, yaw rate about 0.95 x; tested up to vx 0.8 m/s and wz 1.0 rad/s. Close the loop on a pose
estimate rather than on time. With a zero command the Balance network takes over. After a spawn or reset
the robot moves up to 14 cm backwards and comes to rest about 9 cm behind the spawn point within a few
seconds; after that it drifts 2 cm in 30 s. After a walk it coasts about 6 cm when the command goes to
zero. It walks with bent knees, pelvis at 0.745 m (the policy's height command is 0.74 m).
"""
from __future__ import annotations

import os
from collections import deque
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
WBC_G1 = REPO / "third_party" / "GR00T-WholeBodyControl" / "decoupled_wbc" / "sim2mujoco" / "resources" / "robots" / "g1"

# Policy joint order = MuJoCo qpos order of g1_gear_wbc.xml = Unitree motor order.
JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
N_JOINTS, N_ACT = 29, 15

# --- g1_gear_wbc.yaml (sim2mujoco/resources/robots/g1) ---------------------------------------------------
SIM_DT = 0.005
DECIMATION = 4                                  # policy at 50 Hz
CONTROL_DT = SIM_DT * DECIMATION
KP_BODY = np.array([150, 150, 150, 200, 40, 40, 150, 150, 150, 200, 40, 40, 250, 250, 250], np.float64)
KD_BODY = np.array([2, 2, 2, 4, 2, 2, 2, 2, 2, 4, 2, 2, 5, 5, 5], np.float64)
DEFAULT_BODY = np.array([-0.1, 0, 0, 0.3, -0.2, 0, -0.1, 0, 0, 0.3, -0.2, 0, 0, 0, 0], np.float64)
ANG_VEL_SCALE, DOF_POS_SCALE, DOF_VEL_SCALE, ACTION_SCALE = 0.5, 1.0, 0.05, 0.25
CMD_SCALE = np.array([2.0, 2.0, 0.5])
HEIGHT_CMD = 0.74
OBS_DIM, HISTORY = 86, 6
# arms: run_mujoco_gear_wbc.py holds them at zero with kp 100, kd 0.5
KP_ARM, KD_ARM = 100.0, 0.5
# joint torque limits of the MJCF / URDF (actuatorfrcrange); the MuJoCo joints clamp the PD torque to these
EFFORT = np.array([88, 139, 88, 139, 50, 50, 88, 139, 88, 139, 50, 50, 88, 50, 50,
                   25, 25, 25, 25, 25, 5, 5, 25, 25, 25, 25, 25, 5, 5], np.float64)
# MJCF joint defaults
ARMATURE, JOINT_DAMPING, JOINT_FRICTION = 0.01, 0.001, 0.1
PELVIS_Z0 = 0.793                               # initial pelvis height in the MJCF


def quat_rotate_inverse(q_wxyz, v):
    """Rotate world vector v into the frame of q (w, x, y, z)."""
    w, x, y, z = q_wxyz
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R.T @ np.asarray(v, np.float64)


def yaw_of(q_wxyz):
    w, x, y, z = q_wxyz
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class GearWbcPolicy:
    """The GR00T Decoupled-WBC lower-body policy, simulator independent (numpy + onnxruntime).

    Observation per tick (86): cmd * [2, 2, 0.5] (3), height_cmd (1), rpy_cmd (3), gyro * 0.5 (3),
    projected gravity (3), q - default (29), dq * 0.05 (29), previous action (15).
    The network input is the last 6 ticks, oldest first (516). Output: 15 actions;
    target = action * 0.25 + default, for the 12 leg + 3 waist joints.
    """

    def __init__(self, policy_dir=None):
        import onnxruntime as ort

        d = Path(policy_dir) if policy_dir else WBC_G1 / "policy"
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        mk = lambda n: ort.InferenceSession(str(d / n), so, providers=["CPUExecutionProvider"])
        self.balance = mk("GR00T-WholeBodyControl-Balance.onnx")
        self.walk = mk("GR00T-WholeBodyControl-Walk.onnx")
        self.height_cmd = HEIGHT_CMD
        self.rpy_cmd = np.zeros(3)
        self.reset()

    def reset(self):
        self.action = np.zeros(N_ACT, np.float32)
        self.hist = deque([np.zeros(OBS_DIM, np.float32)] * HISTORY, maxlen=HISTORY)
        self.target = DEFAULT_BODY.copy()

    def act(self, cmd, quat_wxyz, gyro_body, q, dq):
        """cmd (vx, vy, wz); pelvis orientation; body-frame angular velocity; 29 joint pos / vel.
        Returns the 15 joint position targets [rad]."""
        cmd = np.asarray(cmd, np.float64)
        o = np.zeros(OBS_DIM, np.float32)
        o[0:3] = cmd * CMD_SCALE
        o[3] = self.height_cmd
        o[4:7] = self.rpy_cmd
        o[7:10] = np.asarray(gyro_body) * ANG_VEL_SCALE
        o[10:13] = quat_rotate_inverse(quat_wxyz, (0.0, 0.0, -1.0))
        qd = np.zeros(N_JOINTS)
        qd[:N_ACT] = DEFAULT_BODY
        o[13:42] = (np.asarray(q) - qd) * DOF_POS_SCALE
        o[42:71] = np.asarray(dq) * DOF_VEL_SCALE
        o[71:86] = self.action
        self.hist.append(o)
        x = np.concatenate(self.hist)[None].astype(np.float32)
        net = self.balance if np.linalg.norm(cmd) <= 0.05 else self.walk
        self.action = net.run(None, {"input": x})[0][0].astype(np.float32)
        self.target = self.action * ACTION_SCALE + DEFAULT_BODY
        return self.target


# ======================================================================================================
# Isaac Sim side. Everything below imports Kit modules lazily, so the policy above also runs in MuJoCo.
# ======================================================================================================
DEFAULT_USD = (REPO / "third_party" / "GR00T-WholeBodyControl" / "gear_sonic" / "data" / "robots" / "g1"
               / "g1_29dof_rev_1_0" / "g1_29dof_rev_1_0.usd")
SPAWN_Z = 0.80                                  # pelvis height at spawn [m]; settles to about 0.75
ARM_DEFAULT = np.zeros(14)                      # arm pose held while walking (the MuJoCo reference holds zeros)


def use_physx():
    """Isaac Sim 6 can start with Newton as the active engine; this module is tuned for PhysX."""
    from isaacsim.core.simulation_manager import SimulationManager

    if SimulationManager.get_active_physics_engine() != "physx":
        SimulationManager.switch_physics_engine("physx")
    return SimulationManager.get_active_physics_engine()


def setup_physics(stage, ground=False, scene_path="/World/PhysicsScene", ground_size=40.0, friction=1.0):
    """Author the physics scene the walker expects: 200 Hz, gravity 9.81 along -z, TGS, CPU PhysX.
    ground=True also adds an invisible static box collider with its top face at z = 0."""
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

    ps = UsdPhysics.Scene.Define(stage, scene_path)
    ps.CreateGravityDirectionAttr().Set(Gf.Vec3f(0, 0, -1))
    ps.CreateGravityMagnitudeAttr().Set(9.81)
    px = PhysxSchema.PhysxSceneAPI.Apply(ps.GetPrim())
    px.CreateTimeStepsPerSecondAttr().Set(int(round(1.0 / SIM_DT)))
    px.CreateSolverTypeAttr().Set("TGS")
    px.CreateEnableGPUDynamicsAttr().Set(False)
    px.CreateBroadphaseTypeAttr().Set("MBP")
    if ground:
        g = UsdGeom.Cube.Define(stage, "/World/Ground/collider")
        g.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(g.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.25))
        xf.AddScaleOp().Set(Gf.Vec3f(ground_size, ground_size, 0.5))
        UsdPhysics.CollisionAPI.Apply(g.GetPrim())
        g.CreatePurposeAttr().Set("guide")                  # collider only, not rendered
        mat = UsdShade.Material.Define(stage, "/World/Ground/material")
        pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        pm.CreateStaticFrictionAttr().Set(friction)
        pm.CreateDynamicFrictionAttr().Set(friction)
        pm.CreateRestitutionAttr().Set(0.0)
        UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    return ps


class G1Walker:
    """A G1 in the stage, walking under the GR00T Decoupled-WBC policy. See the module docstring."""

    def __init__(self, stage, prim_path="/World/G1", position=(0.0, 0.0), yaw=0.0, policy_dir=None, usd_path=None):
        from pxr import Gf, UsdGeom

        self.stage = stage
        self.prim_path = prim_path
        self.usd_path = Path(usd_path) if usd_path else DEFAULT_USD
        self.spawn_pos = np.array([position[0], position[1], position[2] if len(position) > 2 else SPAWN_Z], float)
        self.spawn_yaw = float(yaw)
        self.policy = GearWbcPolicy(policy_dir)
        self.arm_target = ARM_DEFAULT.copy()
        self.art = None
        self.ticks = 0
        root = UsdGeom.Xform.Define(stage, prim_path)
        root.ClearXformOpOrder()
        root.AddTranslateOp().Set(Gf.Vec3d(*self.spawn_pos))
        root.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
            Gf.Quatd(float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))))
        stage.DefinePrim(prim_path + "/robot").GetReferences().AddReference(self.usd_path.as_posix())

    # --- properties forwarded to the policy -----------------------------------------------------------
    @property
    def height_cmd(self):
        return self.policy.height_cmd

    @height_cmd.setter
    def height_cmd(self, v):
        self.policy.height_cmd = float(v)

    @property
    def rpy_cmd(self):
        return self.policy.rpy_cmd

    @rpy_cmd.setter
    def rpy_cmd(self, v):
        self.policy.rpy_cmd = np.asarray(v, float)

    # --- life cycle -----------------------------------------------------------------------------------
    def initialize(self, manual_stepping=True):
        """Call once after the timeline is playing. Sets gains, limits and the start pose.
        manual_stepping=True turns /app/player/playSimulations off, so that app.update() only renders
        and physics advances only inside step()."""
        import carb.settings
        from isaacsim.core.experimental.prims import Articulation
        from isaacsim.core.simulation_manager import SimulationManager

        self._sm = SimulationManager
        if manual_stepping:
            carb.settings.get_settings().set_bool("/app/player/playSimulations", False)
        self.art = Articulation(self.prim_path + "/robot")
        names = list(self.art.dof_names)
        missing = [n for n in JOINT_NAMES if n not in names]
        if missing:
            raise RuntimeError(f"robot USD lacks joints {missing}; has {names}")
        self.idx = np.array([names.index(n) for n in JOINT_NAMES])         # policy order -> articulation order
        self.extra = np.array([i for i in range(len(names)) if i not in set(self.idx)], int)   # e.g. fingers
        n = len(names)
        kp, kd, eff = np.full(n, 20.0), np.full(n, 1.0), np.full(n, 5.0)
        kp[self.idx] = np.concatenate([KP_BODY, np.full(14, KP_ARM)])
        kd[self.idx] = np.concatenate([KD_BODY, np.full(14, KD_ARM)])
        eff[self.idx] = EFFORT
        self.art.set_dof_gains(kp[None], kd[None])
        self.art.set_dof_max_efforts(eff[None])
        self.art.set_dof_armatures(np.full((1, n), ARMATURE))
        try:
            self.art.set_dof_friction_properties(np.full((1, n), JOINT_FRICTION), np.full((1, n), JOINT_FRICTION),
                                                 np.full((1, n), JOINT_DAMPING))
        except Exception as e:                                             # not essential
            print(f"[g1_walk] joint friction not set: {e}")
        self.reset()

    def reset(self, position=None, yaw=None):
        """Put the robot back at the spawn pose (or a new one) in the default joint pose, at rest."""
        if position is not None:
            self.spawn_pos[: len(position)] = position
        if yaw is not None:
            self.spawn_yaw = float(yaw)
        n = len(self.art.dof_names)
        q = np.zeros(n)
        q[self.idx[:N_ACT]] = DEFAULT_BODY
        q[self.idx[N_ACT:]] = self.arm_target
        self.art.set_world_poses(self.spawn_pos[None], np.array(
            [[np.cos(self.spawn_yaw / 2), 0.0, 0.0, np.sin(self.spawn_yaw / 2)]]))
        self.art.set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))
        self.art.set_dof_positions(q[None])
        self.art.set_dof_velocities(np.zeros((1, n)))
        self.art.set_dof_position_targets(q[None])
        self.policy.reset()
        self.ticks = 0

    # --- control ----------------------------------------------------------------------------------------
    def set_arm_targets(self, q14):
        self.arm_target = np.asarray(q14, float).copy()

    def step(self, vx, vy, wz, render=False, advance=True):
        """One 50 Hz control tick: observe, run the policy, set joint targets, then (advance=True)
        advance PhysX by DECIMATION steps of SIM_DT. render=True also calls app.update() once."""
        st = self._state()
        target = self.policy.act((vx, vy, wz), st["quat"], st["gyro"], st["q"], st["dq"])
        tq = np.concatenate([target, self.arm_target])
        self.art.set_dof_position_targets(tq[None], dof_indices=self.idx)
        self.cmd = np.array([vx, vy, wz], float)
        self.ticks += 1
        if advance:
            self._sm.step(steps=DECIMATION)
            if render:
                import omni.kit.app

                omni.kit.app.get_app().update()

    # --- read-backs -------------------------------------------------------------------------------------
    def _state(self):
        pos, quat = self.art.get_world_poses()
        lin, ang = self.art.get_velocities()
        quat = quat.numpy()[0].astype(float)
        quat /= np.linalg.norm(quat)
        return dict(pos=pos.numpy()[0].astype(float), quat=quat, lin_w=lin.numpy()[0].astype(float),
                    gyro=quat_rotate_inverse(quat, ang.numpy()[0]),
                    q=self.art.get_dof_positions().numpy()[0][self.idx].astype(float),
                    dq=self.art.get_dof_velocities().numpy()[0][self.idx].astype(float))

    def imu(self):
        """Pelvis IMU as on the real robot: orientation (w, x, y, z), gyro [rad/s] and unit gravity
        direction, both in the body frame. (The real IMU sits 4.5 cm ahead of and 8 cm below the pelvis
        origin; that offset does not change these three quantities.)"""
        s = self._state()
        return dict(quat_wxyz=s["quat"], gyro=s["gyro"], projected_gravity=quat_rotate_inverse(s["quat"], (0, 0, -1.0)))

    def joint_state(self):
        s = self._state()
        return dict(names=list(JOINT_NAMES), q=s["q"], dq=s["dq"])

    def ground_truth_base(self):
        """Simulator truth for the pelvis link. EVALUATION ONLY: the real robot has no such signal."""
        s = self._state()
        return dict(pos=s["pos"], quat_wxyz=s["quat"], yaw=yaw_of(s["quat"]), lin_vel_world=s["lin_w"],
                    lin_vel_body=quat_rotate_inverse(s["quat"], s["lin_w"]), ang_vel_body=s["gyro"])
