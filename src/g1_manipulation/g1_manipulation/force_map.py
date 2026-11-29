"""Force map ("bed-levelling mesh") of a seated batt: press it at a grid of points, record the force response,
and flag areas with too little wool. Pure numpy (no simulator, no ROS).

Ported from the development repo (sim/force_map.py + sim/force_map_g1.py):
  * `MapCfg`, `press_metrics`, `flag_cells`, `score`, `grid_points`, `grid_8`
  * `GridPress` (subclass of `LevelPress` that probes a fixed grid once per point using G1 arm-torque force
    estimates and forward-kinematics palm height)
  * `curves_from_trace`, `g1_records`, `noisy_records`
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .level_press import LevelPress, LevelPressCfg, Point

# footprint x (away from the robot) by y [m]
PROBES = {"palm": (0.10, 0.09), "pad": (0.04, 0.04)}

# default 8-press G1 grid in pelvis/work-frame coordinates (palm rows 10 cm apart cover x 0.345..0.545)
G1_ROWS_X = (0.395, 0.495)
G1_COLS_Y = (-0.17, -0.07, 0.07, 0.17)


@dataclass
class MapCfg:
    contact_N: float = 0.3          # first contact [N]
    depths_mm: tuple = (10.0, 25.0)  # force read-out depths below the frame plane
    ref_depth_mm: float = 25.0      # depth used by the flagging rule
    frac: float = 0.65              # flag: pressure < frac x reference (sound-batt map at that point, or median)
    low_mm: float = -15.0           # flag: wool surface lower than this vs the frame plane
    gt_min_frac: float = 0.5        # ground-truth defect share of footprint for offline scoring


def grid_points(x_bounds: tuple[float, float], y_bounds: tuple[float, float],
                probe: str, nx: int, ny: int, margin: float = 0.005):
    """Probe centres on a regular nx x ny grid over the opening, footprint inside the opening."""
    x0, x1 = x_bounds
    y0, y1 = y_bounds
    sx, sy = PROBES[probe]
    xs = np.linspace(x0 + sx / 2 + margin, x1 - sx / 2 - margin, nx)
    ys = np.linspace(y0 + sy / 2 + margin, y1 - sy / 2 - margin, ny)
    return xs, ys


def grid_8(x_bounds: tuple[float, float], y_bounds: tuple[float, float],
           probe: str = "palm", margin: float = 0.005) -> list[tuple[float, float]]:
    """Staggered 8-press layout (rows of 3, 2, 3 palm presses) with footprint inside the opening."""
    x0, x1 = x_bounds
    y0, y1 = y_bounds
    sx, sy = PROBES[probe]
    xa, xb = x0 + sx / 2 + margin, x1 - sx / 2 - margin
    ya, yb = y0 + sy / 2 + margin, y1 - sy / 2 - margin
    xm, ym = (xa + xb) / 2, (ya + yb) / 2
    return ([(xa, y) for y in (ya, ym, yb)]
            + [(xm, (ya + ym) / 2), (xm, (ym + yb) / 2)]
            + [(xb, y) for y in (ya, ym, yb)])


def g1_grid() -> list[tuple[float, float]]:
    """Default 8-press G1 grid (2 rows x 4 columns within arm reach)."""
    return [(x, y) for x in G1_ROWS_X for y in G1_COLS_Y]


def g1_press_cfg(depth: float = 0.022, arm_limit: float = 30.0) -> LevelPressCfg:
    return LevelPressCfg(depth=depth, depth_max=depth + 0.005, max_passes=1, centre=False,
                         arm_force_limit=arm_limit, arm_force_stop=0.8 * arm_limit)


def press_metrics(z_mm, F, mc: MapCfg | None = None) -> dict:
    """Metrics of one press from the descending part of the curve (z_mm: probe bottom vs the frame plane)."""
    mc = mc or MapCfg()
    z = np.asarray(z_mm, float)
    F = np.asarray(F, float)
    out = {"z_min_mm": float(z.min()) if len(z) else np.nan, "F_max_N": float(F.max()) if len(F) else np.nan}
    # contact = 3 samples in a row above the threshold, ignoring the first 6 mm of the descent
    above = (F >= mc.contact_N) & (z <= (z[0] if len(z) else 0.0) - 6.0)
    run = above[:len(F) - 2] & above[1:len(F) - 1] & above[2:] if len(F) > 2 else np.zeros(0, bool)
    on = np.flatnonzero(run)
    if len(on):
        i = on[0]
        if i > 0 and F[i] > F[i - 1]:
            a = (mc.contact_N - F[i - 1]) / (F[i] - F[i - 1])
            out["contact_mm"] = float(z[i - 1] + a * (z[i] - z[i - 1]))
        else:
            out["contact_mm"] = float(z[i])
    else:
        out["contact_mm"] = np.nan
    zr = np.minimum.accumulate(z)
    keep = np.r_[True, np.diff(zr) < 0]
    zz, ff = zr[keep][::-1], F[keep][::-1]                # increasing z for np.interp
    for d in mc.depths_mm:
        out[f"F{int(d)}_N"] = float(np.interp(-d, zz, ff)) if len(zz) and zz[0] <= -d else np.nan
    d1, d2 = mc.depths_mm[0], mc.depths_mm[-1]
    f1, f2 = out[f"F{int(d1)}_N"], out[f"F{int(d2)}_N"]
    if np.isfinite(f1) and np.isfinite(f2):
        out["k_N_per_mm"] = (f2 - f1) / (d2 - d1)
    elif len(zz) > 3:
        m = zz <= zz[0] + 10.0
        out["k_N_per_mm"] = float(-np.polyfit(zz[m], ff[m], 1)[0]) if m.sum() > 3 else np.nan
    else:
        out["k_N_per_mm"] = np.nan
    return out


def flag_cells(P: np.ndarray, contact: np.ndarray, mc: MapCfg | None = None,
               ref: float | np.ndarray | None = None):
    """P: pressure/force grid at the reference depth (NaN = force stop, treated as high),
    contact: contact height grid [mm] (NaN = no contact),
    ref: saved sound-batt reference map (array) or scalar median; defaults to median of P.
    Returns (bool flags, reference used)."""
    mc = mc or MapCfg()
    ref_val = float(np.nanmedian(P)) if ref is None else ref
    low_p = np.where(np.isfinite(P), P < mc.frac * ref_val, False)
    low_s = np.where(np.isfinite(contact), contact < mc.low_mm, True)
    return low_p | low_s, ref_val


def score(flags: np.ndarray, frac_missing: np.ndarray, mc: MapCfg | None = None) -> dict:
    mc = mc or MapCfg()
    gt = frac_missing >= mc.gt_min_frac
    clear = frac_missing <= 0.0
    return {"defect_cells": int(gt.sum()), "found": int((flags & gt).sum()), "missed": int((~flags & gt).sum()),
            "false_alarms": int((flags & clear).sum()), "edge_flags": int((flags & ~gt & ~clear).sum()),
            "clear_cells": int(clear.sum()), "defect_found": bool((flags & gt).any()) if gt.any() else None}


class GridPress(LevelPress):
    """One press per grid point, no revisits. `grid_xy`: palm-centre points in the work frame (on the plane)."""

    def __init__(self, io, kin, plane_point, plane_normal, outline, grid_xy, cfg=None, observer=None):
        self._grid_xy = [tuple(p) for p in grid_xy]
        super().__init__(io, kin, plane_point, plane_normal, outline, cfg or g1_press_cfg(), observer)

    def _plan(self, outline):
        rel = outline - self.p0
        u, v = rel @ self.e1, rel @ self.e2
        self.outline_uv = (float(u.min()), float(u.max()), float(v.min()), float(v.max()))
        self.far_row_moved = 0.0
        rows = sorted({round(x, 4) for x, _ in self._grid_xy}, reverse=True)
        pts = []
        for x, y in self._grid_xy:
            pos = self.p0 + (np.array([x, y, self.p0[2]]) - self.p0)
            pos = pos - self.n * (self.n @ (pos - self.p0))                       # onto the plane
            uu, vv = float((pos - self.p0) @ self.e1), float((pos - self.p0) @ self.e2)
            pts.append(Point(f"x{x:.3f}_y{y:+.3f}", (round(uu, 4), round(vv, 4)), pos,
                             "left" if vv > 0 else "right", rows.index(round(x, 4)), depth=self.cfg.depth))
        pts.sort(key=lambda p: (p.row, -abs(p.uv[1]), p.side))
        return pts

    def _judge(self, p: Point):
        p.status = "done"


def curves_from_trace(trace, n_ticks_min: int = 5) -> dict:
    """{point name: (h_mm array, F_N array)} of the descent (states free / contact) of each press."""
    out = {}
    for row in trace:
        _, _, name, state, h, _, F = row[:7]
        if state in ("free", "contact"):
            out.setdefault(name, ([], []))
            out[name][0].append(h)
            out[name][1].append(F)
    return {k: (np.array(a), np.array(b)) for k, (a, b) in out.items() if len(a) >= n_ticks_min}


def g1_records(trace, points, mc: MapCfg, noise_N: float = 0.0, bias_N: float = 0.0, rng=None) -> list[dict]:
    """Per-point metrics from a GridPress trace; optional white noise and constant tare bias."""
    rng = rng or np.random.default_rng(0)
    cur = curves_from_trace(trace)
    recs = []
    for p in points:
        if p.name not in cur:
            continue
        h, F = cur[p.name]
        Fn = F + bias_N + (rng.normal(0, noise_N, len(F)) if noise_N > 0 else 0.0)
        m = press_metrics(h, Fn, mc)
        recs.append({"probe": "g1", "x": float(p.pos[0]), "y": float(p.pos[1]), "side": p.side, **m})
    return recs


def noisy_records(trace, points, mc: MapCfg, sigma: float, bias_sigma: float, rng, window: int = 5) -> list[dict]:
    """Records with simulated white noise `sigma` [N] and per-press bias `bias_sigma` [N], smoothed over `window`."""
    cur = curves_from_trace(trace)
    k = np.ones(window) / window
    thr = max(mc.contact_N, 3 * sigma / np.sqrt(window))
    mcn = MapCfg(**{**vars(mc), "contact_N": thr})
    out = []
    for p in points:
        if p.name not in cur:
            continue
        h, F = cur[p.name]
        Fn = F + rng.normal(0, sigma, len(F)) + rng.normal(0, bias_sigma)
        if window > 1 and len(Fn) > window:
            Fn = np.convolve(Fn, k, mode="same")
        out.append({"probe": "g1", "x": float(p.pos[0]), "y": float(p.pos[1]), **press_metrics(h, Fn, mcn)})
    return out
