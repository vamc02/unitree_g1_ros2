"""Isaac Sim (USD) model of the real batt-insertion station.

World frame matches sim/config.py: z up, robot at x=0 facing +x, long axis of the box along y.

  * wooden box   inner 52.5 x 50.5 x 12 cm (cut down from 120 cm on 2026-11-28: the G1 could not handle the
                 long batt), 5 cm spruce walls, 1 cm OSB bottom plank
  * batt         52 x 50 x 12 cm glass-wool, rounded + fibrous mesh, resting half on the rim and
                 drooping over the bay (as in the 2026-11-28 photos)
  * surroundings black pedestal + spruce support frame (support top 0.70 m), brick floor, OSB panel
  * cameras      "webcam" (1080p, ~70 deg HFOV, fixed), "top", "closeup"
  * robot set-up (Cfg flags, off by default): `aruco` (marker 0 on the box's near face, marker 1 on the
                 floor, six 40 mm stickers on the rim top; layout in perception/locate.py MARKERS), `collision` (static colliders),
                 `wide_webcam` (/World/Cameras/webcam_wide). `add_camera_cv` places a camera from an
                 OpenCV-frame pose, e.g. the head camera from perception.locate.T_world_headcam.

Everything is written with plain pxr so the resulting .usda opens directly in the Isaac Sim GUI.
`build(path)` must run where `pxr` is importable (inside Isaac Sim's python).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------ parameters (metres)


@dataclass
class Cfg:
    inner: tuple = (0.525, 0.505, 0.12)   # box clear opening (x, y, z): batt + 0.5 cm each way
    wall: float = 0.05
    plank: float = 0.01
    box_x: float = 0.44                    # box centre (x); near outer edge at 0.13 like sim/config.py
    support_top: float = 0.70              # top of the timber support = underside of the box
    pedestal: tuple = (0.55, 0.50)
    batt_size: tuple = (0.52, 0.50, 0.12)
    batt_shift: tuple = (0.14, 0.06)       # batt centre offset from box centre (x towards far wall, y)
    batt_yaw_deg: float = 2.0
    batt_droop: float = 0.022              # sag of the unsupported (near) edge [m]
    batt_round: float = 0.015              # edge rounding radius [m]
    cell: float = 0.01                     # batt mesh resolution
    batt_present: bool = True              # False: empty box
    batt_seated: bool = False              # True: batt pressed into the box (resting on the plank)
    batt_aside: bool = False               # True: batt kept flat aside next to the box on a side table
    batt_collider: bool = True             # False when a kinematic pick-and-place run moves /World/Batt
    # --- robot pipeline (off by default so the existing renders do not change)
    aruco: bool = False                    # ArUco markers of perception/locate.py MARKERS (box face, floor, 6 rim stickers)
    collision: bool = False                # static PhysX colliders on floor, panel, pedestal, support, box, batt
    wide_webcam: bool = False              # camera /World/Cameras/webcam_wide (perception/locate.py WEBCAM)

    @property
    def batt_z(self):                      # batt centre height
        if self.batt_aside:
            base = self.rim_z + 0.001
        else:
            base = self.floor_z + 0.001 if self.batt_seated else self.rim_z + 0.0025
        return base + self.batt_size[2] / 2

    @property
    def outer(self):
        return (self.inner[0] + 2 * self.wall, self.inner[1] + 2 * self.wall)

    @property
    def floor_z(self):                     # top of the bottom plank
        return self.support_top + self.plank

    @property
    def rim_z(self):                       # top of the walls
        return self.floor_z + self.inner[2]


CFG = Cfg()
TOP_TILE = [0.6, 0.6]      # metres per copy of the batt-top texture; build() switches to the real-photo tile

# ------------------------------------------------------------------ mesh helpers


def _face_grids(half, cell):
    faces = []
    for axis in range(3):
        ua, va = (axis + 1) % 3, (axis + 2) % 3            # (ua, va, axis) is right-handed
        for s in (1, -1):
            nu = max(1, round(2 * half[ua] / cell))
            nv = max(1, round(2 * half[va] / cell))
            U, V = np.meshgrid(np.linspace(-half[ua], half[ua], nu + 1),
                               np.linspace(-half[va], half[va], nv + 1))
            P = np.zeros(U.shape + (3,))
            P[..., ua], P[..., va], P[..., axis] = U, V, s * half[axis]
            faces.append(dict(axis=axis, sign=s, ua=ua, va=va, nu=nu, nv=nv, P=P.reshape(-1, 3)))
    return faces


def _make_mesh(stage, path, half, cell, uv_fn, group_fn=None, warp=None):
    """Closed box mesh with per-face grids. Returns (mesh prim, face-group indices)."""
    from pxr import Gf, Sdf, UsdGeom, Vt

    pts, nrm_face, uvs, idx, groups = [], [], [], [], []
    base = 0
    for f in _face_grids(np.asarray(half, float), cell):
        P = f["P"]
        nu, nv = f["nu"], f["nv"]
        nf = np.zeros_like(P)
        nf[:, f["axis"]] = f["sign"]
        uvs.append(uv_fn(f, P))
        pts.append(P)
        nrm_face.append(nf)
        for i in range(nv):
            for j in range(nu):
                a = base + i * (nu + 1) + j
                b, c, d = a + 1, a + (nu + 1) + 1, a + (nu + 1)
                idx.append((a, b, c, d) if f["sign"] > 0 else (a, d, c, b))
                groups.append(group_fn(f) if group_fn else 0)
        base += P.shape[0]
    P = np.concatenate(pts)
    NF = np.concatenate(nrm_face)
    UV = np.concatenate(uvs)
    quads = np.asarray(idx, np.int64)
    if warp is not None:
        P = warp(P, NF)

    # smooth vertex normals from the (warped) quads
    n = np.zeros_like(P)
    qn = np.cross(P[quads[:, 2]] - P[quads[:, 0]], P[quads[:, 3]] - P[quads[:, 1]])
    for k in range(4):
        np.add.at(n, quads[:, k], qn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    if np.mean(np.einsum("ij,ij->i", n, P - P.mean(0))) < 0:      # winding sanity check
        quads = quads[:, ::-1]
        n = -n

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(quads), 4, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(quads.reshape(-1).astype(np.int32)))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(n.astype(np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(False)
    lo, hi = P.min(0), P.max(0)
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*lo), Gf.Vec3f(*hi)]))
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec2fArray.FromNumpy(UV.astype(np.float32)))
    return mesh, np.asarray(groups)


def _xform(prim, translate=(0, 0, 0), yaw_deg=0.0, roll_deg=0.0):
    from pxr import Gf, UsdGeom
    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*translate))
    if roll_deg:
        x.AddRotateXOp().Set(roll_deg)
    if yaw_deg:
        x.AddRotateZOp().Set(yaw_deg)


# ------------------------------------------------------------------ materials


def _material(stage, path, albedo, normal=None, roughness=0.6, metallic=0.0, color=(1, 1, 1)):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    pbr = UsdShade.Shader.Define(stage, f"{path}/PBR")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    pbr.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.45)

    st = UsdShade.Shader.Define(stage, f"{path}/st")
    st.CreateIdAttr("UsdPrimvarReader_float2")
    st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    st_out = st.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    def tex(name, file, raw):
        t = UsdShade.Shader.Define(stage, f"{path}/{name}")
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(file))
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
        t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw" if raw else "sRGB")
        if raw:
            t.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            t.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        return t.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)

    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex("albedo", albedo, False))
    if normal:
        pbr.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(tex("normal", normal, True))
    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    return mat


def _bind(prim, mat):
    from pxr import UsdShade
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


# ------------------------------------------------------------------ geometry


def _board(stage, path, lo, hi, mat, grain=None, tile=1.0, offset=(0.0, 0.0)):
    """Axis-aligned box from corner lo to corner hi. `grain` = world axis the wood grain runs along."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    half, centre = (hi - lo) / 2, (hi + lo) / 2

    def uv(f, P):
        ua, va = f["ua"], f["va"]
        if grain is not None and grain == va:
            ua, va = va, ua
        return np.stack([P[:, ua] / tile + offset[0], P[:, va] / tile + offset[1]], 1)

    mesh, _ = _make_mesh(stage, path, half, 1e9, uv)
    _xform(mesh.GetPrim(), centre)
    _bind(mesh.GetPrim(), mat)
    return mesh


def _smooth_fields(seed, n=14):
    rng = np.random.default_rng(seed)
    out = []
    for lam_lo, lam_hi, amp in ((0.10, 0.45, 0.0012), (0.025, 0.07, 0.0007), (0.008, 0.02, 0.0004)):
        k = rng.normal(size=(n, 3))
        k /= np.linalg.norm(k, axis=1, keepdims=True)
        k *= (2 * np.pi / rng.uniform(lam_lo, lam_hi, (n, 1)))
        out.append((k, rng.uniform(0, 2 * np.pi, n), amp / np.sqrt(n)))
    return out


def _batt_mesh(stage, path, cfg: Cfg, mats):
    sx, sy, sz = cfg.batt_size
    half = np.array([sx, sy, sz]) / 2
    r = cfg.batt_round
    fields = _smooth_fields(7)
    edge_fields = _smooth_fields(11, 10)
    far_wall_local_x = cfg.inner[0] / 2 - cfg.batt_shift[0]        # where the far wall's inner face is, in batt coords

    def uv(f, P):
        a = f["axis"]
        if a == 2:                                                  # top / bottom faces
            return np.stack([P[:, 1] / TOP_TILE[0] + 0.5, P[:, 0] / TOP_TILE[1] + 0.5], 1)
        if a == 0:                                                  # long cut faces (1.2 x 0.12)
            s = 1 if f["sign"] > 0 else -1
            return np.stack([(s * P[:, 1] + sy / 2) / sy, (P[:, 2] + sz / 2) / sz], 1)
        return np.stack([(P[:, 0] + sx / 2) / sy * 1.0, (P[:, 2] + sz / 2) / sz], 1)  # end faces

    def warp(P, NF):
        c = np.clip(P, -half + r, half - r)                         # rounded-box projection
        d = P - c
        L = np.linalg.norm(d, axis=1, keepdims=True)
        nrm = d / np.maximum(L, 1e-9)
        Q = c + r * nrm
        # fibrous relief along the surface normal, stronger towards edges (ragged cut)
        h = np.zeros(len(Q))
        for k, ph, a in fields:
            h += a * np.sum(np.sin(Q @ k.T + ph), 1)
        edge = np.clip(1 - (half - np.abs(Q)).min(1) / 0.03, 0, 1)            # 1 at the edge, 0 inside
        for k, ph, a in edge_fields:
            h += (edge * 2.6) * a * np.sum(np.sin(Q @ k.T + ph), 1)
        Q = Q + nrm * h[:, None]
        # near edge hangs over the bay: smooth cantilever droop
        t = np.clip((far_wall_local_x - Q[:, 0]) / (sx - 0.14), 0, 1)
        if not cfg.batt_seated and not cfg.batt_aside:
            Q[:, 2] -= cfg.batt_droop * t ** 2
        return Q

    mesh, groups = _make_mesh(stage, path, half, cfg.cell, uv,
                              group_fn=lambda f: 0 if f["axis"] == 2 else 1, warp=warp)
    from pxr import UsdGeom, UsdShade
    for gi, (name, mat) in enumerate((("top", mats["batt_top"]), ("side", mats["batt_side"]))):
        sub = UsdGeom.Subset.CreateGeomSubset(mesh, name, UsdGeom.Tokens.face,
                                              np.flatnonzero(groups == gi).astype(int).tolist(), "materialBind")
        UsdShade.MaterialBindingAPI.Apply(sub.GetPrim()).Bind(mat)
    _bind(mesh.GetPrim(), mats["batt_top"])
    bx, by = cfg.batt_shift
    _xform(mesh.GetPrim(), (cfg.box_x + bx, by, cfg.batt_z), yaw_deg=cfg.batt_yaw_deg)
    return mesh


# ------------------------------------------------------------------ cameras / lights


def look_at(eye, target, up=(0, 0, 1)):
    """camera->world 4x4 (row-vector USD convention); camera looks down -Z, +Y up."""
    from pxr import Gf
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(*up))
    return view.GetInverse(), view


def add_camera(stage, path, eye, target, hfov_deg=70.0, res=(1920, 1080), up=(0, 0, 1)):
    from pxr import Gf, UsdGeom
    cam = UsdGeom.Camera.Define(stage, path)
    aperture = 20.955
    focal = aperture / (2 * np.tan(np.radians(hfov_deg) / 2))
    cam.CreateFocalLengthAttr(float(focal))
    cam.CreateHorizontalApertureAttr(aperture)
    cam.CreateVerticalApertureAttr(aperture * res[1] / res[0])
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 50.0))
    c2w, _ = look_at(eye, target, up)
    x = UsdGeom.Xformable(cam)
    x.ClearXformOpOrder()
    x.AddTransformOp().Set(c2w)
    return cam


def add_camera_cv(stage, path, T_world_cam, hfov_deg, res):
    """Camera from a 4x4 OpenCV-frame pose (x right, y down, z forward; column-vector convention), e.g.
    perception.locate.T_world_headcam(...). Square pixels, principal point at the image centre."""
    from pxr import Gf, UsdGeom
    cam = add_camera(stage, path, (0, 0, 0), (1, 0, 0), hfov_deg, res)
    M = np.asarray(T_world_cam, float) @ np.diag([1.0, -1.0, -1.0, 1.0])     # OpenCV -> USD camera axes
    UsdGeom.Xformable(cam).GetOrderedXformOps()[0].Set(Gf.Matrix4d(M.T.tolist()))
    return cam


def _aruco_marker(stage, path, corners_world, size, plate, tex_file, mat_path):
    """Printed marker on a white plate: one double-sided quad, texture = marker + white quiet zone."""
    from pxr import Gf, Sdf, UsdGeom, Vt
    c = np.asarray(corners_world, float)
    ctr = c.mean(0)
    P = ctr + (c - ctr) * plate / size                       # TL, TR, BR, BL of the plate
    n = np.cross(P[3] - P[0], P[1] - P[0])
    n /= np.linalg.norm(n)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in P]))
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 3, 2, 1])           # wound so the normal faces the viewer
    mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*n)] * 4))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*P.min(0)), Gf.Vec3f(*P.max(0))]))
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec2fArray([Gf.Vec2f(0, 1), Gf.Vec2f(1, 1), Gf.Vec2f(1, 0), Gf.Vec2f(0, 0)]))
    _bind(mesh.GetPrim(), _material(stage, mat_path, tex_file, None, 0.8))
    return mesh


def _aruco_textures(tex_dir):
    """PNG per marker id (marker + quiet zone, sized as the plate). Needs cv2.aruco (Isaac's OpenCV has it)."""
    import cv2
    from perception.locate import ARUCO_DICT, MARKERS
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ARUCO_DICT))
    files = {}
    for mid, m in MARKERS.items():
        px = 600
        img = cv2.aruco.generateImageMarker(d, mid, px)
        pad = int(round(px * (m.plate / m.size - 1.0) / 2.0))
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        f = Path(tex_dir) / f"aruco_{mid}.png"
        cv2.imwrite(str(f), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
        files[mid] = f.name
    return files


def _add_colliders(stage, paths, friction=1.0):
    """Static colliders (no rigid body): convex hull per prim; all the parts are boxes or batt-like."""
    from pxr import UsdPhysics, UsdShade
    pm = UsdShade.Material.Define(stage, "/World/Looks/PhysicsGround")
    api = UsdPhysics.MaterialAPI.Apply(pm.GetPrim())
    api.CreateStaticFrictionAttr(friction)
    api.CreateDynamicFrictionAttr(friction)
    api.CreateRestitutionAttr(0.0)
    for p in paths:
        prim = stage.GetPrimAtPath(p)
        if not prim.IsValid():
            continue
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(pm, UsdShade.Tokens.weakerThanDescendants, "physics")


CAMERAS = {
    # name: (eye, target, hfov, res, up)
    "webcam": ((-0.25, -0.62, 1.50), (0.48, 0.02, 0.80), 70.0, (1920, 1080), (0, 0, 1)),
    "top": ((CFG.box_x, 0.0, 2.05), (CFG.box_x, 0.0, 0.80), 60.0, (1920, 1080), (1, 0, 0)),
    "closeup": ((1.38, -0.80, 1.18), (CFG.box_x + 0.40, 0.05, 0.86), 55.0, (1920, 1080), (0, 0, 1)),
}


def set_batt_pose(stage, xyz, yaw_deg: float, path="/World/Batt"):
    """Update /World/Batt's world translation and yaw [deg] in place."""
    from pxr import Gf, UsdGeom
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        return
    xf = UsdGeom.Xformable(prim)
    ops = xf.GetOrderedXformOps()
    if len(ops) == 2 and ops[0].GetOpType() == UsdGeom.XformOp.TypeTranslate and ops[1].GetOpType() == UsdGeom.XformOp.TypeRotateZ:
        ops[0].Set(Gf.Vec3d(*[float(v) for v in xyz]))
        ops[1].Set(float(yaw_deg))
    else:
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in xyz]))
        xf.AddRotateZOp().Set(float(yaw_deg))


def batt_to_world(cfg: Cfg = CFG):
    """4x4 (column-vector) transform batt-local -> world for the nominal (undeformed) cuboid."""
    th = np.radians(cfg.batt_yaw_deg)
    c, s = np.cos(th), np.sin(th)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = (cfg.box_x + cfg.batt_shift[0], cfg.batt_shift[1], cfg.batt_z)
    return T


# ------------------------------------------------------------------ the scene


def build(path, tex_dir=None, cfg: Cfg = CFG):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tex_dir = Path(tex_dir) if tex_dir else path.parent / "textures"
    from .textures import generate
    generate(tex_dir)
    from . import real_textures                                 # textures cut from a real photo, colour-matched
    if real_textures.install(tex_dir):
        TOP_TILE[:] = real_textures.TOP_TILE
    rel = lambda n: "./" + Path(tex_dir).relative_to(path.parent).as_posix() + "/" + n

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    M = "/World/Looks/"
    mats = dict(
        spruce=_material(stage, M + "Spruce", rel("spruce.png"), rel("spruce_n.png"), 0.55),
        osb=_material(stage, M + "OSB", rel("osb.png"), rel("osb_n.png"), 0.7),
        brick=_material(stage, M + "Brick", rel("brick.png"), rel("brick_n.png"), 0.65),
        granite=_material(stage, M + "Granite", rel("granite.png"), None, 0.35),
        batt_top=_material(stage, M + "BattTop", rel("batt_top.png"), rel("batt_top_n.png"), 0.95),
        batt_side=_material(stage, M + "BattSide", rel("batt_side.png"), rel("batt_side_n.png"), 0.95),
    )

    # floor + background panel
    _board(stage, "/World/Floor", (-4, -5, -0.02), (6, 5, 0.0), mats["brick"], tile=0.96)
    panel = _board(stage, "/World/BackPanel", (-0.625, -0.009, 0.0), (0.625, 0.009, 2.40), mats["osb"], tile=1.25)
    _xform(panel.GetPrim(), (1.95, 0.55, 1.20), yaw_deg=100.0)

    # pedestal -> timber support -> box
    ox, oy = cfg.outer
    cx = cfg.box_x
    px, py = cfg.pedestal
    _board(stage, "/World/Pedestal", (cx - px / 2, -py / 2, 0.0), (cx + px / 2, py / 2, cfg.support_top - 0.10),
           mats["granite"], tile=0.75)
    _board(stage, "/World/Support", (cx - ox / 2 + 0.02, -oy / 2 + 0.02, cfg.support_top - 0.10),
           (cx + ox / 2 - 0.02, oy / 2 - 0.02, cfg.support_top), mats["spruce"], grain=1)

    z0, z1 = cfg.support_top, cfg.floor_z
    z2 = cfg.rim_z
    w = cfg.wall
    xo, yo = ox / 2, oy / 2
    _board(stage, "/World/Box/Plank", (cx - xo, -yo, z0), (cx + xo, yo, z1), mats["osb"], tile=1.25)
    _board(stage, "/World/Box/WallNear", (cx - xo, -yo, z1), (cx - xo + w, yo, z2), mats["spruce"], grain=1,
           offset=(0.0, 0.0))
    _board(stage, "/World/Box/WallFar", (cx + xo - w, -yo, z1), (cx + xo, yo, z2), mats["spruce"], grain=1,
           offset=(0.31, 0.5))
    _board(stage, "/World/Box/WallEndL", (cx - xo + w, -yo, z1), (cx + xo - w, -yo + w, z2), mats["spruce"], grain=0,
           offset=(0.6, 0.2))
    _board(stage, "/World/Box/WallEndR", (cx - xo + w, yo - w, z1), (cx + xo - w, yo, z2), mats["spruce"], grain=0,
           offset=(0.13, 0.8))

    if cfg.batt_aside:
        ax, ay = cx + cfg.batt_shift[0], cfg.batt_shift[1]
        ahx, ahy = cfg.batt_size[0] / 2 - 0.02, cfg.batt_size[1] / 2 - 0.02
        # Recessed T-column gives ~20 cm open knee clearance under the front overhang
        _board(stage, "/World/AsidePedestal", (ax - 0.06, ay - 0.14, 0.0), (ax + 0.16, ay + 0.14, cfg.rim_z - 0.03),
               mats["granite"], tile=0.75)
        _board(stage, "/World/AsidePlank", (ax - ahx, ay - ahy, cfg.rim_z - 0.03),
               (ax + ahx, ay + ahy, cfg.rim_z), mats["spruce"], grain=1)

    if cfg.batt_present:
        _batt_mesh(stage, "/World/Batt", cfg, mats)

    if cfg.aruco:       # marker corners are defined in the box frame (centre of the frame top)
        from perception.locate import MARKERS
        files = _aruco_textures(tex_dir)
        origin = np.array([cfg.box_x, 0.0, cfg.rim_z])
        for mid, m in MARKERS.items():
            _aruco_marker(stage, f"/World/Markers/aruco_{mid}_{m.name}", m.corners + origin, m.size, m.plate,
                          rel(files[mid]), M + f"Aruco{mid}")
    if cfg.collision:
        col_paths = ["/World/Floor", "/World/BackPanel", "/World/Pedestal", "/World/Support",
                     "/World/Box/Plank", "/World/Box/WallNear", "/World/Box/WallFar",
                     "/World/Box/WallEndL", "/World/Box/WallEndR"]
        if cfg.batt_collider:
            col_paths.append("/World/Batt")
        if cfg.batt_aside:
            col_paths += ["/World/AsidePedestal", "/World/AsidePlank"]
        _add_colliders(stage, col_paths)
    if cfg.wide_webcam:
        from perception.locate import T_WORLD_WEBCAM, WEBCAM
        add_camera_cv(stage, "/World/Cameras/webcam_wide", T_WORLD_WEBCAM, WEBCAM["hfov_deg"], WEBCAM["res"])

    # lights: cool daylight dome + warm hall panels
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
    dome.CreateIntensityAttr(600)
    dome.CreateColorAttr(Gf.Vec3f(0.78, 0.86, 1.0))
    for i, (lx, ly) in enumerate(((0.2, -0.8), (0.9, 0.7))):
        r = UsdLux.RectLight.Define(stage, f"/World/Lights/Panel{i}")
        r.CreateWidthAttr(2.2)
        r.CreateHeightAttr(0.7)
        r.CreateIntensityAttr(6000)
        r.CreateColorAttr(Gf.Vec3f(1.0, 0.95, 0.88))
        _xform(r.GetPrim(), (lx, ly, 3.4))
    sun = UsdLux.DistantLight.Define(stage, "/World/Lights/Window")
    sun.CreateIntensityAttr(1300)
    sun.CreateAngleAttr(1.2)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.9))
    x = UsdGeom.Xformable(sun)
    x.AddRotateXYZOp().Set(Gf.Vec3f(35, 25, 60))

    for name, (eye, tgt, fov, res, up) in CAMERAS.items():
        add_camera(stage, f"/World/Cameras/{name}", eye, tgt, fov, res, up)

    stage.GetRootLayer().Save()
    return path
