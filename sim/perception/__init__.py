"""Perception: SAM auto-labelling -> human review -> YOLO26-seg training.

    python -m perception.extract  VIDEO [VIDEO ...]     # frames -> data/batt_yolo/frames
    python -m perception.autolabel                      # Grounding DINO + SAM 2.1 -> auto/*.json + review.html
    (open data/batt_yolo/review.html, fix, "Export review.json")
    python -m perception.build_dataset --review PATH    # -> data/batt_yolo/dataset (YOLO-seg)
    python -m perception.train                          # YOLO26-seg
"""
import os
from pathlib import Path

# Never let ultralytics pip-install missing packages on its own: its auto-install of
# `clip` (for YOLOE text prompts) pulled a CPU-only torch from PyPI over the CUDA build.
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

ROOT = Path(__file__).resolve().parents[1] / "data" / "batt_yolo"

# class id -> (name, Grounding DINO phrases). Class 0 "slot" is the 52 x 120 cm opening
# inside the 5 cm timber walls: DINO finds the whole module ("wooden frame"), then
# autolabel.slot_from_module cuts out the opening as a 4-corner polygon.
CLASSES = {
    0: ("slot", ["wooden frame"]),  # full 52 x 120 inner opening, filled or empty (slot_labels.py)
    1: ("batt", ["insulation mat", "wood fiber insulation board"]),
}
# minimum Grounding DINO score per class (the carried batt scores lower than the frame)
CLASS_THR = {0: 0.30, 1: 0.25}
