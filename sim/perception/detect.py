"""Run the trained models: batt + slot, with oriented boxes, on images, a video or a live webcam.

    # folder of images (or one image) -> annotated copies + detections.json
    python -m perception.detect data/realsense/20261128_085628
    # video file -> annotated video
    python -m perception.detect clip.mp4
    # live webcam (index 0); press q to quit, s to save a frame
    python -m perception.detect 0

Each detection: class, score, polygon (mask outline, pixels) and "obb" = the 4 corners fitted
to the mask (a rectangle seen in perspective), center, length, width, angle_deg of the long
axis, grasp_deg across it, axis = the centre line (see obb.quad_pose). Slots also get "filled"
(share of the opening covered by a batt, 0-1).
Angles are in the IMAGE; converting to the table needs camera calibration + markers.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import ROOT
from .autolabel import fit_quad
from .box3d import box_from_slot, draw_box
from .obb import polygon_to_obb, quad_pose

MODELS = {  # class name -> (weights, default confidence threshold, BGR colour)
    "batt": (ROOT / "runs" / "batt_rs_yolo26s" / "weights" / "best.pt", 0.40, (255, 120, 40)),
    # slot_short_yolo26s = slot_yolo26s fine-tuned 2026-11-28 on the short-box phone videos (short_labels_v1);
    # the previous weights are still in runs/slot_yolo26s. batt_short_yolo26s exists too but scored lower
    # on the old validation images than batt_rs_yolo26s, so the batt model is unchanged.
    "slot": (ROOT / "runs" / "slot_short_yolo26s" / "weights" / "best.pt", 0.50, (40, 160, 255)),
}


def _mask(shape, poly):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [poly.astype(np.int32)], 1)
    return m > 0


class Detector:
    def __init__(self, conf: dict[str, float] | None = None, device=None, box3d: bool = False,
                 focal: float | None = None):
        """box3d: add "box3d" to every slot (short box only, see box3d.py); focal [px] if known."""
        import torch
        from ultralytics import YOLO
        self.box3d, self.focal = box3d, focal
        self.device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
        self.models = {n: YOLO(str(w)) for n, (w, _, _) in MODELS.items()}
        self.conf = {n: (conf or {}).get(n, c) for n, (_, c, _) in MODELS.items()}

    def __call__(self, bgr: np.ndarray) -> list[dict]:
        out = []
        for name, model in self.models.items():
            r = model.predict(bgr, conf=self.conf[name], device=self.device, verbose=False, retina_masks=True)[0]
            if r.masks is None:
                continue
            dets = sorted(zip(r.masks.xy, r.boxes.conf.tolist()), key=lambda t: -t[1])
            kept = []  # the model is NMS-free; drop same-class duplicates whose masks overlap
            for poly, score in dets:
                if len(poly) < 3:
                    continue
                m = _mask(bgr.shape, poly)
                if any((m & k).sum() > 0.5 * min(m.sum(), k.sum()) for _, _, k in kept):
                    continue
                kept.append((poly, score, m))
            for poly, score, m in kept:
                quad = fit_quad(m)[0]  # flat rectangle in perspective -> 4 corners in the image
                obb = quad_pose(quad) if quad else polygon_to_obb(poly)
                out.append({"class": name, "score": round(score, 3),
                            "polygon": poly.round(1).tolist(), "obb": obb, "_mask": m})
                if self.box3d and name == "slot" and quad:
                    box = box_from_slot(quad, bgr.shape, self.focal)
                    if box:
                        out[-1]["box3d"] = box
        batt = np.zeros(bgr.shape[:2], bool)
        for d in out:
            if d["class"] == "batt":
                batt |= d["_mask"]
        for d in out:
            if d["class"] == "slot":  # share of the opening covered by a batt
                d["filled"] = round(float((d["_mask"] & batt).sum() / max(1, d["_mask"].sum())), 2)
        for d in out:
            del d["_mask"]
        return out


def draw(bgr: np.ndarray, dets: list[dict]) -> np.ndarray:
    img = bgr.copy()
    s = max(img.shape[:2]) / 1000
    for d in dets:
        col = MODELS[d["class"]][2]
        poly = np.array(d["polygon"], np.int32)
        ov = img.copy()
        cv2.fillPoly(ov, [poly], col)
        img = cv2.addWeighted(ov, 0.3, img, 0.7, 0)
        cv2.polylines(img, [poly], True, col, max(2, int(3 * s)))
        if "box3d" in d:
            draw_box(img, d["box3d"], thickness=max(1, int(2 * s)))
        o = d["obb"]
        cv2.polylines(img, [np.array(o["corners"], np.int32)], True, (0, 255, 255), max(1, int(2 * s)))
        if "axis" in o:  # long centre line (red) = the angle that is reported
            (x0, y0), (x1, y1) = o["axis"]
            cv2.line(img, (int(x0), int(y0)), (int(x1), int(y1)), (0, 0, 255), max(2, int(3 * s)))
        for p in o["corners"]:
            cv2.circle(img, (int(p[0]), int(p[1])), max(4, int(7 * s)), (0, 255, 0), -1)
        cx, cy = o["center"]
        extra = f" filled {d['filled']:.0%}" if "filled" in d else ""
        txt = f"{d['class']} {d['score']:.2f} {o['angle_deg']:+.0f}deg{extra}"
        org = (int(cx - 150 * s), int(cy + (35 * s if d["class"] == "batt" else -10 * s)))
        cv2.putText(img, txt, org, 0, 0.8 * s, (0, 0, 0), max(3, int(6 * s)))
        cv2.putText(img, txt, org, 0, 0.8 * s, (255, 255, 255), max(1, int(2 * s)))
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="image, folder of images, video file, or webcam index (0, 1, ...)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--conf-batt", type=float, default=MODELS["batt"][1])
    ap.add_argument("--conf-slot", type=float, default=MODELS["slot"][1])
    ap.add_argument("--box3d", action="store_true", help="draw the 3D box of each slot (short box only)")
    ap.add_argument("--focal", type=float, default=None, help="focal length in pixels for --box3d, if known")
    a = ap.parse_args()
    det = Detector({"batt": a.conf_batt, "slot": a.conf_slot}, box3d=a.box3d, focal=a.focal)
    print(f"models on {'GPU' if det.device == 0 else 'CPU'}")

    src = a.source
    if src.isdigit() or Path(src).suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
        cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
        live = src.isdigit()
        writer, out = None, a.out or Path(f"{Path(src).stem if not live else 'webcam'}_detect.mp4")
        t0, n = time.time(), 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            vis = draw(frame, det(frame))
            n += 1
            if live:
                cv2.putText(vis, f"{n / (time.time() - t0):.1f} fps", (10, 30), 0, 1, (0, 255, 0), 2)
                cv2.imshow("batt / slot (q quit, s save)", vis)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord("s"):
                    cv2.imwrite(f"webcam_{n:05d}.jpg", frame)
            else:
                if writer is None:
                    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"),
                                             cap.get(cv2.CAP_PROP_FPS) or 30, vis.shape[1::-1])
                writer.write(vis)
        cap.release()
        if writer:
            writer.release()
            print(f"{n} frames -> {out}")
        cv2.destroyAllWindows()
        return

    p = Path(src)
    imgs = [p] if p.is_file() else sorted(x for x in p.iterdir() if x.suffix.lower() in {".png", ".jpg", ".jpeg"})
    out = a.out or (p.parent / f"{p.stem}_detect")
    out.mkdir(parents=True, exist_ok=True)
    allres = {}
    for x in imgs:
        bgr = cv2.imread(str(x))
        dets = det(bgr)
        allres[x.name] = dets
        cv2.imwrite(str(out / f"{x.stem}.jpg"), draw(bgr, dets))
    (out / "detections.json").write_text(json.dumps(allres, indent=1))
    print(f"{len(imgs)} images -> {out}")


if __name__ == "__main__":
    main()
