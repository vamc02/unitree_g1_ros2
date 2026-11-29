"""The detection model: two fine-tuned YOLO26s-seg networks, one per class, plus the 3D step.

    batt   the glass-wool insulation batt (lying on the box, carried, or seated in it)
    slot   the clear opening of the timber box, filled or empty

Each detection carries the mask outline, the 4 corners fitted to it and the in-image pose (see geometry.py).
A slot also gets "filled": the share of the opening covered by a batt, 0-1.

3D (pose3d.py, short box only): the best slot's 4 corners give the box pose in the camera by PnP. The models
then run a second time on a square crop around the box (YOLO shrinks its input to 640 px, so a box that is
small in a wide frame loses detail), and a 52 x 50 x 12 cm cuboid is fitted to the batt mask in the box frame.

No ROS imports here, so it also runs standalone on a folder of images:

    python -m g1_object_detection.detector IMAGES_DIR --models src/g1_bringup/config/models [--out DIR]
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import pose3d
from .geometry import fit_quad, polygon_mask, polygon_pose, quad_pose

# ultralytics must not pip-install missing packages on its own: that once replaced a CUDA torch with a CPU one.
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

COLOURS = {"batt": (255, 120, 40), "slot": (40, 160, 255)}        # BGR, for the debug image


@dataclass
class Box:
    class_id: str
    score: float
    xyxy: tuple[float, float, float, float]          # pixels
    mask: np.ndarray | None = None                   # HxW bool
    info: dict = field(default_factory=dict)         # polygon, obb (geometry pose dict), filled (slots)


@dataclass
class Result:
    boxes: list[Box]
    box: dict | None = None        # pose3d.box_from_slot result (+ "slot_index"), camera frame; with an
                                   # external box pose: that pose, "source": "external", slot_index None
    batt: dict | None = None       # pose3d.fit_batt result (+ "T_cam_batt", "used"), or None
    crop: list[int] | None = None  # [x0, y0, side] of the second pass, if it ran


class Detector:
    """model_path: a folder holding <class>.pt for every name in `classes` (batt.pt, slot.pt), or one .pt file.

    confidence is the threshold for every class; confidences (class -> threshold) overrides it per class.
    pose: compute the box and batt poses (needs both classes). crop: second pass on a crop around the box
    when it is at least crop_min_gain times smaller than the frame (off by default: on the real 848 px phone
    frames it made the slot worse; it helped in the dev repo's simulated wide-webcam view).
    max_reproj_rel: a box pose is only kept if the PnP residual / sqrt(opening area in px) is below this.
    """

    def __init__(self, model_path: str, classes: list[str], confidence: float, device: str, logger,
                 confidences: dict[str, float] | None = None, pose: bool = True, crop: bool = False,
                 crop_min_gain: float = 2.0, batt_min_iou: float = 0.5, max_reproj_rel: float = 0.035,
                 max_beside: int = 3) -> None:
        import torch
        from ultralytics import YOLO

        self.logger = logger
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            logger.warn(f"device {device} requested but CUDA is not available: running on the CPU")
            device = "cpu"
        self.device = device
        path = Path(model_path)
        files = {c: path / f"{c}.pt" for c in classes} if path.is_dir() else {path.stem: path}
        missing = [str(f) for f in files.values() if not f.is_file()]
        if missing:
            raise FileNotFoundError(f"model weights not found: {', '.join(missing)}")
        self.models = {name: YOLO(str(f)) for name, f in files.items()}
        self.conf = {name: (confidences or {}).get(name, confidence) for name in files}
        self.pose, self.crop, self.crop_min_gain = pose, crop, crop_min_gain
        self.batt_min_iou, self.max_reproj_rel = batt_min_iou, max_reproj_rel
        self.max_beside = max_beside                 # batt masks away from the box that get a 3D fit
        logger.info("models: " + ", ".join(f"{n} ({files[n].name}, conf {self.conf[n]})" for n in files)
                    + f" on {device}")

    # ------------------------------------------------------------------ 2D
    def _predict(self, bgr: np.ndarray, offset=(0, 0), full_shape=None) -> list[Box]:
        """Both models on one image; masks and polygons in the coordinates of the full image."""
        shape = full_shape or bgr.shape
        ox, oy = offset
        boxes: list[Box] = []
        for name, model in self.models.items():
            r = model.predict(bgr, conf=self.conf[name], device=self.device, verbose=False, retina_masks=True)[0]
            if r.masks is None:
                continue
            single = len(r.names) == 1                # our models: one class each, named after the file
            dets = sorted(zip(r.masks.xy, r.boxes.conf.tolist(), r.boxes.cls.tolist()), key=lambda t: -t[1])
            kept: list[Box] = []                      # YOLO26 is NMS-free: drop duplicates whose masks overlap
            for poly, score, cls in dets:
                if len(poly) < 3:
                    continue
                poly = np.asarray(poly, np.float64) + (ox, oy)
                m = polygon_mask(shape, poly)
                if any((m & k.mask).sum() > 0.5 * min(m.sum(), k.mask.sum()) for k in kept):
                    continue
                x1, y1 = poly.min(0)
                x2, y2 = poly.max(0)
                kept.append(Box(name if single else r.names[int(cls)], float(score),
                                (float(x1), float(y1), float(x2), float(y2)), m, {"polygon": poly.round(1).tolist()}))
            boxes += kept
        return boxes

    @staticmethod
    def _finish(boxes: list[Box]) -> None:
        """Corners / in-image pose per detection, and "filled" per slot."""
        for b in boxes:
            if "obb" not in b.info:
                quad = fit_quad(b.mask)
                b.info["obb"] = quad_pose(quad) if quad else polygon_pose(np.array(b.info["polygon"]))
        batt = np.zeros(boxes[0].mask.shape, bool) if boxes else None
        for b in boxes:
            if b.class_id == "batt":
                batt |= b.mask
        for b in boxes:
            if b.class_id == "slot":                  # share of the opening covered by a batt
                b.info["filled"] = round(float((b.mask & batt).sum() / max(1, b.mask.sum())), 2)

    def detect(self, bgr: np.ndarray) -> list[Box]:
        """2D only, full frame (the behaviour of the first version)."""
        boxes = self._predict(bgr)
        self._finish(boxes)
        return boxes

    # ------------------------------------------------------------------ 2D + 3D
    def _box_pose(self, boxes, K, dist, shape, focal):
        best = None
        for i, b in enumerate(boxes):
            if b.class_id != "slot":
                continue
            quad = fit_quad(b.mask)
            if not quad:
                continue
            bx = pose3d.box_from_slot(quad, K, dist, shape, focal)
            # PnP residual relative to the opening's size in the image: a mask that is not the 52.5 x 50.5 cm
            # opening (long box, visible floor only, half hidden) does not fit a rectangle of that shape
            if bx is None or bx["reproj_rel"] > self.max_reproj_rel:
                continue
            if best is None or b.score > boxes[best[0]].score:
                best = (i, bx)
        if best is None:
            return None
        best[1]["slot_index"] = best[0]
        return best[1]

    def run(self, bgr: np.ndarray, K=None, dist=None, focal: float | None = None,
            T_cam_box: np.ndarray | None = None) -> Result:
        """Detections plus, if `pose`, the box and batt poses in the camera frame.

        K, dist: intrinsics from camera_info. Without K a focal length is guessed per image (phone photos).
        T_cam_box: a box pose from elsewhere (the rim stickers, g1_localization box_markers). It replaces the
        pose from the slot mask, which is several cm off from a flat view. Needs K.
        """
        boxes = self._predict(bgr)
        res = Result(boxes)
        if not self.pose:
            self._finish(boxes)
            return res
        external = None
        if T_cam_box is not None and K is not None:
            Kx = np.asarray(K, float)
            external = {"T_cam_box": np.asarray(T_cam_box, float), "K": Kx, "reproj_px": 0.0, "reproj_rel": 0.0,
                        "corners": pose3d.project(pose3d.OUTER, T_cam_box, Kx, dist).round(1).tolist(),
                        "rim": pose3d.project(pose3d.RIM, T_cam_box, Kx, dist).round(1).tolist(),
                        "slot_index": None, "source": "external"}
        box = external or self._box_pose(boxes, K, dist, bgr.shape, focal)
        if box is not None and self.crop:
            Kc = box["K"]
            x0, y0, side = pose3d.crop_around_box(box["T_cam_box"], Kc, dist, bgr.shape)
            if max(bgr.shape[:2]) / side >= self.crop_min_gain:
                crop = self._predict(np.ascontiguousarray(bgr[y0:y0 + side, x0:x0 + side]), (x0, y0), bgr.shape)
                # keep the full-frame detections that the crop pass did not see again (e.g. outside the crop)
                rest = [b for b in boxes if not any(c.class_id == b.class_id and (c.mask & b.mask).sum() >
                                                    0.5 * min(c.mask.sum(), b.mask.sum()) for c in crop)]
                outside = [b for b in rest if not (x0 <= (b.xyxy[0] + b.xyxy[2]) / 2 < x0 + side
                                                   and y0 <= (b.xyxy[1] + b.xyxy[3]) / 2 < y0 + side)]
                boxes = crop + outside
                res.boxes, res.crop = boxes, [x0, y0, side]
                if external is None:
                    box2 = self._box_pose(boxes, K, dist, bgr.shape, focal or Kc[0, 0])
                    if box2 is None:                   # crop pass lost the slot: keep the first pose
                        box["slot_index"] = None
                    box = box2 or box
        self._finish(boxes)
        res.box = box
        if box is None:
            return res
        slot = boxes[box["slot_index"]] if box["slot_index"] is not None else None
        if slot is not None:
            slot.info["box3d"] = {"corners": box["corners"], "rim": box["rim"], "reproj_px": box["reproj_px"],
                                  "reproj_rel": box["reproj_rel"]}
        # batt: union of the batt masks that lie mostly over the box
        Kb = box["K"]
        region = pose3d.box_region_mask(box["T_cam_box"], Kb, dist, bgr.shape)
        mask = np.zeros(bgr.shape[:2], bool)
        used = []
        for i, b in enumerate(boxes):
            if b.class_id == "batt" and (b.mask & region).sum() >= 0.5 * max(1, b.mask.sum()):
                mask |= b.mask
                used.append(i)
        fit = pose3d.fit_batt(mask, box["T_cam_box"], Kb, dist) if used else None
        if fit is None or fit["iou"] < self.batt_min_iou:
            # no batt on / in the box: a batt lying beside it (before the pick). Each of the best-scored batt
            # masks elsewhere is fitted on its own and the best silhouette match is kept; a mask that is
            # not the 49 x 39 x 13 cm batt (the long wool strip) scores below batt_min_iou.
            fit, used = None, []
            others = sorted((i for i, b in enumerate(boxes) if b.class_id == "batt"
                             and (b.mask & region).sum() < 0.5 * max(1, b.mask.sum())),
                            key=lambda i: -boxes[i].score)[:self.max_beside]
            for i in others:
                f = pose3d.fit_batt(boxes[i].mask, box["T_cam_box"], Kb, dist)
                if f is not None and f["iou"] >= self.batt_min_iou and (fit is None or f["iou"] > fit["iou"]):
                    fit, used = f, [i]
        if fit is not None:
            fit["T_cam_batt"] = box["T_cam_box"] @ fit["T_box_batt"]
            fit["used"] = used
            fit["corners"] = pose3d.project(pose3d.batt_corners_box(fit["x"], fit["y"], fit["yaw_deg"], fit["zc"]),
                                            box["T_cam_box"], Kb, dist).round(1).tolist()
            res.batt = fit
            for i in used:
                boxes[i].info["batt3d_used"] = True
        return res


def to_dict(b: Box) -> dict:
    """JSON-ready form of one detection (published on ~/details)."""
    return {"class": b.class_id, "score": round(b.score, 3), "xyxy": [round(v, 1) for v in b.xyxy], **b.info}


def pose_dict(T: np.ndarray) -> dict:
    """4x4 -> {"position": [x, y, z], "quaternion": [x, y, z, w], "yaw_deg"} (metres)."""
    return {"position": [round(float(v), 4) for v in T[:3, 3]],
            "quaternion": [round(v, 5) for v in pose3d.quat_xyzw(T[:3, :3])],
            "yaw_deg": round(pose3d.yaw_deg(T[:3, :3]), 2)}


def draw(bgr: np.ndarray, boxes: list[Box], result: Result | None = None) -> np.ndarray:
    """Masks, fitted corners, long axis (red), label per detection; 3D box (yellow) and batt (magenta)."""
    img = bgr.copy()
    s = max(img.shape[:2]) / 1000
    for b in boxes:
        col = COLOURS.get(b.class_id, (255, 220, 25))
        if "polygon" in b.info:
            poly = np.array(b.info["polygon"], np.int32)
            ov = img.copy()
            cv2.fillPoly(ov, [poly], col)
            img = cv2.addWeighted(ov, 0.3, img, 0.7, 0)
            cv2.polylines(img, [poly], True, col, max(2, int(3 * s)))
        o = b.info.get("obb")
        if o is None:
            x1, y1, x2, y2 = (int(v) for v in b.xyxy)
            cv2.rectangle(img, (x1, y1), (x2, y2), col, max(2, int(3 * s)))
            cx, cy, angle = (x1 + x2) / 2, (y1 + y2) / 2, ""
        else:
            cv2.polylines(img, [np.array(o["corners"], np.int32)], True, (0, 255, 255), max(1, int(2 * s)))
            if "axis" in o:
                (x0, y0), (x1, y1) = o["axis"]
                cv2.line(img, (int(x0), int(y0)), (int(x1), int(y1)), (0, 0, 255), max(2, int(3 * s)))
            for p in o["corners"]:
                cv2.circle(img, (int(p[0]), int(p[1])), max(4, int(7 * s)), (0, 255, 0), -1)
            (cx, cy), angle = o["center"], f" {o['angle_deg']:+.0f}deg"
        filled = f" filled {b.info['filled']:.0%}" if "filled" in b.info else ""
        txt = f"{b.class_id} {b.score:.2f}{angle}{filled}"
        org = (int(cx - 150 * s), int(cy + (35 * s if b.class_id == "batt" else -10 * s)))
        cv2.putText(img, txt, org, 0, 0.8 * s, (0, 0, 0), max(3, int(6 * s)))
        cv2.putText(img, txt, org, 0, 0.8 * s, (255, 255, 255), max(1, int(2 * s)))
    if result is not None:
        th = max(1, int(2 * s))
        if result.box is not None and (result.box.get("slot_index") is not None
                                       or result.box.get("source") == "external"):
            pose3d.draw_box(img, result.box["corners"], (0, 255, 255), th)
        if result.batt is not None:
            pose3d.draw_box(img, result.batt["corners"], (255, 0, 255), th)
        if result.crop is not None:
            x0, y0, side = result.crop
            cv2.rectangle(img, (x0, y0), (x0 + side, y0 + side), (255, 255, 255), th)
    return img


class _PrintLogger:
    def info(self, msg):
        print(msg)

    warn = error = info


def main() -> None:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Run the batt + slot models on a folder of images (no ROS).")
    ap.add_argument("images", type=Path, help="one image or a folder of .png/.jpg")
    ap.add_argument("--models", type=Path, required=True, help="folder with batt.pt and slot.pt")
    ap.add_argument("--out", type=Path, default=None, help="default: <images>_detect next to the input")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--conf-batt", type=float, default=0.40)
    ap.add_argument("--conf-slot", type=float, default=0.50)
    ap.add_argument("--no-pose", action="store_true", help="2D only (no box / batt pose, no crop pass)")
    ap.add_argument("--no-crop", action="store_true", help="no second pass on a crop around the box")
    ap.add_argument("--intrinsics", type=Path, default=None,
                    help="camera calibration YAML (ROS camera_info format, e.g. tripod_intrinsics.yaml)")
    ap.add_argument("--focal", type=float, default=None, help="focal length [px] if no --intrinsics; else guessed")
    a = ap.parse_args()

    det = Detector(str(a.models), ["batt", "slot"], 0.4, a.device, _PrintLogger(),
                   {"batt": a.conf_batt, "slot": a.conf_slot}, pose=not a.no_pose, crop=not a.no_crop)
    K = dist = None
    if a.intrinsics:
        import yaml
        cal = yaml.safe_load(a.intrinsics.read_text())
        K = np.array(cal["camera_matrix"]["data"], float).reshape(3, 3)
        dist = np.array(cal["distortion_coefficients"]["data"], float)
    imgs = [a.images] if a.images.is_file() else \
        sorted(x for x in a.images.iterdir() if x.suffix.lower() in {".png", ".jpg", ".jpeg"})
    out = a.out or a.images.parent / f"{a.images.stem}_detect"
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for x in imgs:
        bgr = cv2.imread(str(x))
        r = det.run(bgr, K, dist, a.focal)
        entry = {"detections": [to_dict(b) for b in r.boxes], "crop": r.crop}
        if r.box is not None:
            entry["box_pose_camera"] = {**pose_dict(r.box["T_cam_box"]), "reproj_px": r.box["reproj_px"],
                                        "focal_px": round(float(r.box["K"][0, 0]), 1)}
        if r.batt is not None:
            entry["batt_pose_camera"] = {**pose_dict(r.batt["T_cam_batt"]), "silhouette_iou": round(r.batt["iou"], 3),
                                         "in_box": {k: round(r.batt[k], 4) for k in ("x", "y", "zc", "yaw_deg")},
                                         "where": r.batt["where"]}
        results[x.name] = entry
        cv2.imwrite(str(out / f"{x.stem}.jpg"), draw(bgr, r.boxes, r))
    (out / "detections.json").write_text(json.dumps(results, indent=1))
    print(f"{len(imgs)} images -> {out}")


if __name__ == "__main__":
    main()
