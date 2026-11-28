"""The detection model: two fine-tuned YOLO26s-seg networks, one per class.

    batt   the glass-wool insulation batt (lying on the box, carried, or seated in it)
    slot   the clear opening of the timber box, filled or empty

Both were trained on labelled frames of the tripod camera and of a phone (1920x1080, imgsz 640). Each
detection carries the mask outline, the 4 corners fitted to it and the in-image pose (see geometry.py).
A slot also gets "filled": the share of the opening covered by a batt, 0-1.

No ROS imports here, so it also runs standalone on a folder of images:

    python -m g1_object_detection.detector IMAGES_DIR --models src/g1_bringup/config/models [--out DIR]
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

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


class Detector:
    """model_path: a folder holding <class>.pt for every name in `classes` (batt.pt, slot.pt), or one .pt file.

    confidence is the threshold for every class; confidences (class -> threshold) overrides it per class.
    """

    def __init__(self, model_path: str, classes: list[str], confidence: float, device: str, logger,
                 confidences: dict[str, float] | None = None) -> None:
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
        logger.info("models: " + ", ".join(f"{n} ({files[n].name}, conf {self.conf[n]})" for n in files)
                    + f" on {device}")

    def detect(self, bgr: np.ndarray) -> list[Box]:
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
                m = polygon_mask(bgr.shape, poly)
                if any((m & k.mask).sum() > 0.5 * min(m.sum(), k.mask.sum()) for k in kept):
                    continue
                quad = fit_quad(m)
                x1, y1 = poly.min(0)
                x2, y2 = poly.max(0)
                kept.append(Box(name if single else r.names[int(cls)], float(score),
                                (float(x1), float(y1), float(x2), float(y2)), m,
                                {"polygon": poly.round(1).tolist(),
                                 "obb": quad_pose(quad) if quad else polygon_pose(poly)}))
            boxes += kept
        batt = np.zeros(bgr.shape[:2], bool)
        for b in boxes:
            if b.class_id == "batt":
                batt |= b.mask
        for b in boxes:
            if b.class_id == "slot":                  # share of the opening covered by a batt
                b.info["filled"] = round(float((b.mask & batt).sum() / max(1, b.mask.sum())), 2)
        return boxes


def to_dict(b: Box) -> dict:
    """JSON-ready form of one detection (published on ~/details)."""
    return {"class": b.class_id, "score": round(b.score, 3), "xyxy": [round(v, 1) for v in b.xyxy], **b.info}


def draw(bgr: np.ndarray, boxes: list[Box]) -> np.ndarray:
    """Masks, fitted corners, long axis (red) and a label per detection."""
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
    a = ap.parse_args()

    det = Detector(str(a.models), ["batt", "slot"], 0.4, a.device, _PrintLogger(),
                   {"batt": a.conf_batt, "slot": a.conf_slot})
    imgs = [a.images] if a.images.is_file() else \
        sorted(x for x in a.images.iterdir() if x.suffix.lower() in {".png", ".jpg", ".jpeg"})
    out = a.out or a.images.parent / f"{a.images.stem}_detect"
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for x in imgs:
        bgr = cv2.imread(str(x))
        boxes = det.detect(bgr)
        results[x.name] = [to_dict(b) for b in boxes]
        cv2.imwrite(str(out / f"{x.stem}.jpg"), draw(bgr, boxes))
    (out / "detections.json").write_text(json.dumps(results, indent=1))
    print(f"{len(imgs)} images -> {out}")


if __name__ == "__main__":
    main()
