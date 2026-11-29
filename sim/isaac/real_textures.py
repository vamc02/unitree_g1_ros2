"""Batt textures cut from a real photo of the batt (instead of the procedural ones in textures.py).

    python -m isaac.real_textures <photo.jpg> [--box x0,y0,x1,y1] [--out isaac/assets]

The default crop box fits the close-up of the batt top in the 2026-11-28 photo (2048 x 1152, batt
surface filling the lower half). Writes batt_top.png / batt_top_n.png (maps to TOP_TILE metres,
mirror-repeated) and batt_side.png / batt_side_n.png (cut face: the same fibres squashed into
layers, darker, with seams).
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from . import textures

TOP_TILE = (0.90, 0.52)      # metres covered by one copy of the top texture (along the batt, across it)
ASSETS = Path(__file__).resolve().parent / "assets"
FILES = ("batt_top.png", "batt_top_n.png", "batt_side.png", "batt_side_n.png")

# Colour match to the real cameras (2026-11-28, scratch/color_match): per-channel gains in linear RGB
# applied to the albedo when it is copied into a render's texture folder. The files in assets/ stay
# untouched. Measured: the sim top rendered cream (L 81) where RealSense / phone show grey-brown (L ~61).
ALBEDO_GAIN = {"batt_top.png": (0.33, 0.38, 0.48), "batt_side.png": (0.74, 0.79, 0.94)}


def _gain(src, dst, gain):
    c = np.asarray(Image.open(src).convert("RGB"), np.float32) / 255
    lin = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92) * np.asarray(gain, np.float32)
    s = np.where(lin > 0.0031308, 1.055 * np.clip(lin, 0, 1) ** (1 / 2.4) - 0.055, 12.92 * lin)
    Image.fromarray((np.clip(s, 0, 1) * 255 + 0.5).astype(np.uint8)).save(dst)


def install(tex_dir):
    """Copy the real-photo batt textures into tex_dir, colour-matched. Returns False if they are missing.
    Shared by scene.build() and render_deform.py so both renders get the same look."""
    import shutil
    tex_dir = Path(tex_dir)
    if not (ASSETS / "batt_top.png").exists():
        return False
    for f in FILES:
        if f in ALBEDO_GAIN:
            _gain(ASSETS / f, tex_dir / f, ALBEDO_GAIN[f])
        else:
            shutil.copy(ASSETS / f, tex_dir / f)
    return True


def build(photo, out, box=(80, 745, 1960, 1140)):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    im = np.asarray(Image.open(photo).convert("RGB").crop(box), np.float32) / 255
    # flat-field: remove the lighting gradient of the photo, keep the fibre contrast
    lum = im.mean(-1)
    low = gaussian_filter(lum, 60)
    im = im / np.maximum(low, 1e-3)[..., None] * lum.mean()
    im = np.clip(im, 0, 1)
    top = Image.fromarray((im * 255).astype(np.uint8)).resize((1800, 1040), Image.LANCZOS)
    top.save(out / "batt_top.png")
    g = np.asarray(top.convert("L"), np.float32) / 255
    h = gaussian_filter(g, 1.2) - gaussian_filter(g, 14)
    textures._save_normal(h / (h.std() + 1e-6), out / "batt_top_n.png", 0.55)

    # cut face: squash the fibres into horizontal layers and add the laminate seams
    with tempfile.TemporaryDirectory() as tmp:
        textures.batt_side(Path(tmp))
        seam = np.asarray(Image.open(Path(tmp) / "batt_side.png").convert("L"), np.float32) / 255
        Image.open(Path(tmp) / "batt_side_n.png").save(out / "batt_side_n.png")
    tall = np.concatenate([np.asarray(top, np.float32) / 255] * 2, 0)          # 1800 x 2080
    tall = np.asarray(Image.fromarray((tall * 255).astype(np.uint8)).resize((2048, 256), Image.LANCZOS),
                      np.float32) / 255
    fine = np.asarray(top.resize((2048, 1183)).crop((0, 300, 2048, 556)), np.float32) / 255   # unsquashed fibres
    side = 0.6 * tall + 0.4 * fine
    side = side * (0.50 + 0.55 * seam / seam.mean())[..., None] * 0.86
    Image.fromarray((np.clip(side, 0, 1) * 255).astype(np.uint8)).save(out / "batt_side.png")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("--box", default="80,745,1960,1140")
    ap.add_argument("--out", default="isaac/assets")
    a = ap.parse_args()
    print(build(a.photo, a.out, tuple(int(v) for v in a.box.split(","))))
