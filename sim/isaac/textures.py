"""Procedural PBR textures (albedo + normal map) for the batt / wooden-box scene.

Everything is generated with numpy/PIL so the scene has no external asset dependency and
works offline. Run `python -m isaac.textures <outdir>` (any python with numpy, scipy, Pillow).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter


def _noise(shape, sigma, rng, mode="wrap"):
    n = gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma, mode=mode)
    return n / (n.std() + 1e-6)


def _mix(c0, c1, t):
    c0, c1 = np.asarray(c0, np.float32), np.asarray(c1, np.float32)
    t = np.clip(t, 0, 1)[..., None]
    return c0 * (1 - t) + c1 * t


def _save_rgb(img, path):
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(path)


def _save_normal(height, path, strength=2.0):
    """Tangent-space normal map (OpenGL, +Y up) from a height field."""
    h = height.astype(np.float32)
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5
    dy = (np.roll(h, 1, 0) - np.roll(h, -1, 0)) * 0.5        # image row 0 is "up"
    n = np.stack([-dx * strength, -dy * strength, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    _save_rgb(n * 0.5 + 0.5, path)


def _linear_gain(img, gain):
    """Scale an sRGB image per channel in linear light (keeps the texture's relative contrast)."""
    lin = np.where(img > 0.04045, ((np.clip(img, 0, 1) + 0.055) / 1.055) ** 2.4, img / 12.92)
    lin = lin * np.asarray(gain, np.float32)
    return np.where(lin > 0.0031308, 1.055 * np.clip(lin, 0, 1) ** (1 / 2.4) - 0.055, 12.92 * lin)


# Colour match to the real cameras (2026-11-28, scratch/color_match): the real spruce is pale, even and
# little saturated (rim top L ~90, b -4 RealSense / +17 phone; side faces L ~72). The original rendered the
# rim top at L 89 b 18 and the side faces at L 49 b 27, so: bluer gain, lighter late wood (less contrast).
SPRUCE_GAIN = (0.95, 1.05, 1.37)
SPRUCE_LIGHT, SPRUCE_DARK = (0.90, 0.78, 0.58), (0.82, 0.70, 0.52)     # dark was (0.72, 0.54, 0.33)


def spruce(out: Path, N=1024, seed=1):
    rng = np.random.default_rng(seed)
    grain = _noise((N, N), (1.2, 45), rng)
    fine = _noise((N, N), (0.6, 8), rng)
    rows = np.arange(N, dtype=np.float32)[:, None] / N
    rings = np.sin(2 * np.pi * (14 * rows + 0.12 * _noise((N, N), (25, 90), rng)))
    t = 0.45 + 0.13 * grain + 0.06 * fine + 0.20 * rings
    img = _mix(SPRUCE_LIGHT, SPRUCE_DARK, t)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    for _ in range(4):                                   # knots
        cy, cx = rng.uniform(0, N, 2)
        a, b = rng.uniform(18, 34), rng.uniform(40, 80)
        d = ((yy - cy) / a) ** 2 + ((xx - cx) / b) ** 2
        k = np.exp(-d)[..., None]
        img = img * (1 - 0.55 * k) + np.array([0.42, 0.27, 0.15], np.float32) * 0.55 * k
    _save_rgb(_linear_gain(img, SPRUCE_GAIN), out / "spruce.png")
    _save_normal(0.5 * fine + 0.8 * grain + 0.3 * rings, out / "spruce_n.png", 0.35)


def osb(out: Path, N=1024, seed=2):
    rng = np.random.default_rng(seed)
    base = np.array([0.74, 0.58, 0.41])
    im = Image.new("RGB", (N, N), tuple((base * 255 * 0.9).astype(int)))
    d = ImageDraw.Draw(im)
    hm = Image.new("L", (N, N), 128)
    hd = ImageDraw.Draw(hm)
    for _ in range(6500):
        cx, cy = rng.uniform(0, N, 2)
        L, W = rng.uniform(22, 80), rng.uniform(7, 20)
        th = rng.uniform(0, np.pi)
        c, s = np.cos(th), np.sin(th)
        pts = [(cx + c * x - s * y, cy + s * x + c * y)
               for x, y in [(-L / 2, -W / 2), (L / 2, -W / 2), (L / 2, W / 2), (-L / 2, W / 2)]]
        j = rng.uniform(0.80, 1.14)
        tint = base * j * np.array([1.0, rng.uniform(0.97, 1.03), rng.uniform(0.95, 1.05)])
        d.polygon(pts, fill=tuple(np.clip(tint * 255, 0, 255).astype(int)))
        hd.polygon(pts, fill=int(rng.uniform(60, 200)))
    arr = np.asarray(im, np.float32) / 255
    arr *= (1 + 0.04 * _noise((N, N), 0.8, rng))[..., None]
    for _ in range(260):                                  # dark specks (resin / voids)
        x, y = rng.integers(0, N, 2)
        arr[max(0, y - 1):y + 2, max(0, x - 2):x + 3] *= 0.55
    _save_rgb(arr, out / "osb.png")
    h = gaussian_filter(np.asarray(hm, np.float32) / 255, 1.0)
    _save_normal(h, out / "osb_n.png", 6.0)


def brick_floor(out: Path, N=1024, seed=3):
    """0.96 x 0.96 m tile: 24 x 12 cm clinker bricks in running bond, ~1 cm grout."""
    rng = np.random.default_rng(seed)
    img = np.zeros((N, N, 3), np.float32) + np.array([0.30, 0.27, 0.24], np.float32)
    height = np.zeros((N, N), np.float32)
    px = N / 0.96
    bw, bh, g = int(0.24 * px), int(0.12 * px), max(2, int(0.008 * px))
    for r in range(8):
        off = (bw // 2) if r % 2 else 0
        for c in range(-1, 5):
            x0, y0 = c * bw + off, r * bh
            col = np.array([0.36, 0.15, 0.11]) * rng.uniform(0.75, 1.15) * np.array(
                [1, rng.uniform(0.92, 1.1), rng.uniform(0.9, 1.12)])
            xs, xe = max(0, x0 + g), min(N, x0 + bw - g)
            ys, ye = y0 + g, y0 + bh - g
            if xe > xs:
                img[ys:ye, xs:xe] = col
                height[ys:ye, xs:xe] = 1.0
    img *= (1 + 0.09 * _noise((N, N), 2.0, rng) + 0.05 * _noise((N, N), 18, rng))[..., None]
    _save_rgb(img, out / "brick.png")
    _save_normal(gaussian_filter(height, 1.2) + 0.1 * _noise((N, N), 1.5, rng), out / "brick_n.png", 2.5)


def granite(out: Path, N=1024, seed=4):
    rng = np.random.default_rng(seed)
    base = 0.045 + 0.012 * _noise((N, N), 6, rng)
    spk = (rng.random((N, N)) > 0.985).astype(np.float32)
    spk = gaussian_filter(spk, 0.9) * rng.uniform(0.5, 1.5, (N, N))
    v = base + 0.35 * np.clip(spk, 0, 1)
    _save_rgb(np.repeat(v[..., None], 3, -1), out / "granite.png")


def batt_top(out: Path, N=1024, seed=5):
    """Brown glass-wool surface: clumpy, fibrous, a few pale flecks."""
    rng = np.random.default_rng(seed)
    fib = (_noise((N, N), (0.7, 12), rng) + _noise((N, N), (12, 0.7), rng) +
           _noise((N, N), (0.7, 5), rng) + 0.7 * _noise((N, N), (0.5, 0.5), rng)) / 2.2
    clump = _noise((N, N), 14, rng)
    mid = _noise((N, N), 4, rng)
    t = 0.50 + 0.12 * fib + 0.11 * clump + 0.05 * mid
    img = _mix((0.24, 0.185, 0.13), (0.60, 0.50, 0.38), t)
    flecks = np.clip(_noise((N, N), (0.6, 3.5), rng) - 1.9, 0, 1)[..., None]
    img = img + flecks * 0.35
    _save_rgb(img, out / "batt_top.png")
    _save_normal(0.6 * fib + 0.5 * clump + 0.4 * mid, out / "batt_top_n.png", 0.8)


def batt_side(out: Path, W=2048, H=256, seed=6):
    """Cut face of a laminated batt: ~12 compressed fibre layers with dark seams.
    Maps to 1.2 m (u) x 0.12 m (v)."""
    rng = np.random.default_rng(seed)
    layer = np.zeros(H, np.float32)
    seam = np.zeros(H, np.float32)
    ys = np.sort(np.concatenate([[0], rng.uniform(8, H - 8, 10), [H]]))
    for a, b in zip(ys[:-1], ys[1:]):
        layer[int(a):int(b)] = rng.uniform(-0.5, 0.5)
        seam[max(0, int(b) - 2):int(b) + 2] = 1.0
    wob = _noise((H, W), (6, 150), rng, mode="nearest") * 3.0     # wavy layer boundaries
    rows = np.arange(H, dtype=np.float32)[:, None] + wob
    idx = np.clip(rows.astype(int), 0, H - 1)
    L = layer[idx]
    S = gaussian_filter(seam[idx], 1.0)
    fib = (_noise((H, W), (0.6, 22), rng) + 0.6 * _noise((H, W), (0.5, 0.5), rng)) / 1.4
    clump = _noise((H, W), (4, 18), rng)
    t = 0.42 + 0.13 * L + 0.14 * fib + 0.10 * clump - 0.34 * S
    img = _mix((0.19, 0.14, 0.095), (0.55, 0.44, 0.31), t)
    _save_rgb(img, out / "batt_side.png")
    _save_normal(0.5 * fib + 0.3 * clump - 1.2 * S, out / "batt_side_n.png", 1.3)


def generate(out: str | Path):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in (spruce, osb, brick_floor, granite, batt_top, batt_side):
        f(out)
    return out


if __name__ == "__main__":
    print(generate(sys.argv[1] if len(sys.argv) > 1 else "isaac/out/textures"))
