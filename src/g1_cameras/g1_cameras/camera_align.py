"""Standalone ArUco webcam position recorder & alignment helper (Windows & Linux, no ROS needed).

Typical use before VLA training or inference:
  1. Launch this script and pick your USB webcam (e.g. Lenovo 500 RGB Camera).
  2. Click one or more visible ArUco markers in the video feed (and adjust their size in mm if needed,
     e.g. 144 mm for the measured printed 150 mm markers).
  3. Enter a name (e.g. "vla_front") and click "Record Position".
  4. Next time you set up the tripod, pick "vla_front" from Saved Positions and follow the live
     target boxes + Left/Right, Closer/Back, Up/Down, and angle cues until the HUD turns GREEN.

Run directly on Windows (from disrupt-ctrl or unitree_g1_ros2):
    python C:\\Users\\Roman\\Repositories\\unitree_g1_ros2\\src\\g1_cameras\\g1_cameras\\camera_align.py
Or as a ROS 2 console script:
    ros2 run g1_cameras camera_align
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

try:
    from g1_cameras import camera_align_core as core
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import camera_align_core as core  # type: ignore[no-redef]


# ------------------------------------------------------------------ Default paths & camera probing


def _find_config_dir() -> Path:
    """Find g1_bringup/config in the source tree (or fallback to current working dir)."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "src" / "g1_bringup" / "config"
        if cand.is_dir():
            return cand
        cand2 = parent / "g1_bringup" / "config"
        if cand2.is_dir():
            return cand2
    return Path.cwd()


def list_windows_usb_cameras() -> list[str]:
    """Return friendly names of connected RGB/UVC cameras on Windows (best effort, never raises)."""
    if platform.system() != "Windows":
        return []
    try:
        cmd = [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-PnpDevice -Class Camera -Status OK | Select-Object -ExpandProperty FriendlyName",
        ]
        out = subprocess.check_output(cmd, text=True, timeout=10, stderr=subprocess.DEVNULL)
        names = [line.strip() for line in out.splitlines() if line.strip()]
        # Put RGB/FHD webcams first and filter out pure IR sensors from the hint list
        rgb = [n for n in names if " IR " not in f" {n} "]
        return rgb or names
    except Exception:
        return []


def probe_cameras(max_index: int = 4) -> list[str]:
    """Return list of openable camera identifiers ('0', '1', ... on Windows; '/dev/videoX' or indices on Linux)."""
    found: list[str] = []
    is_win = platform.system() == "Windows"
    backend = cv2.CAP_DSHOW if is_win else cv2.CAP_V4L2
    if not is_win:
        devs = sorted(Path("/dev").glob("video*"))
        for d in devs[:8]:
            cap = cv2.VideoCapture(str(d), backend)
            if cap.isOpened():
                ok, _ = cap.read()
                cap.release()
                if ok:
                    found.append(str(d))
        if found:
            return found

    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            ok, _ = cap.read()
            cap.release()
            if ok:
                found.append(str(idx))
    return found or ["0"]


# ------------------------------------------------------------------ Threaded camera grabber


class CameraStream:
    """Continuously grabs the latest frame from an OpenCV VideoCapture in a background thread."""

    def __init__(self) -> None:
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._running = False
        self._frame: np.ndarray | None = None
        self._seq = 0
        self.device: str = ""
        self.width: int = 0
        self.height: int = 0

    def open(self, device: str, width: int, height: int, autofocus_off: bool = True) -> tuple[int, int]:
        self.close()
        dev: int | str = int(device) if str(device).isdigit() else str(device)
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_V4L2
        cap = cv2.VideoCapture(dev, backend)
        if not cap.isOpened():
            cap = cv2.VideoCapture(dev)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera '{device}'. Is it plugged in or used by another app?")

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if autofocus_off:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)

        # Grab one warm-up frame to read true resolution
        ok, frame = False, None
        for _ in range(10):
            ok, frame = cap.read()
            if ok and frame is not None:
                break
            time.sleep(0.03)
        if not ok or frame is None:
            cap.release()
            raise RuntimeError(f"Camera '{device}' opened but returned no frames.")

        actual_h, actual_w = frame.shape[:2]
        self._cap = cap
        self.device = str(device)
        self.width, self.height = actual_w, actual_h
        with self._lock:
            self._frame = frame
            self._seq += 1
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return actual_w, actual_h

    def _loop(self) -> None:
        while self._running and self._cap is not None:
            ok, frame = self._cap.read()
            if ok and frame is not None:
                with self._lock:
                    self._frame = frame
                    self._seq += 1
            else:
                time.sleep(0.02)

    def latest(self) -> tuple[np.ndarray | None, int]:
        with self._lock:
            if self._frame is None:
                return None, self._seq
            return self._frame.copy(), self._seq

    def close(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None


# ------------------------------------------------------------------ GUI Application


DARK_BG = "#161920"
PANEL_BG = "#1E222B"
CARD_BG = "#262B36"
FG_MAIN = "#EEF2F7"
FG_MUTED = "#9AA4B2"
ACCENT = "#38BDF8"
GREEN = "#22C55E"
AMBER = "#F59E0B"
RED = "#EF4444"


def _safe_filename(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip()).strip("_")
    return slug or "preset"


class CameraAlignApp:
    RECORD_FRAMES = 10

    def __init__(
        self,
        root: tk.Tk,
        camera_device: str | None,
        width: int,
        height: int,
        presets_path: Path,
        intrinsics_path: Path | None,
        dictionary: str,
        initial_align: str | None = None,
    ) -> None:
        self.root = root
        self.root.title("G1 Camera Alignment Helper (ArUco)")
        self.root.configure(bg=DARK_BG)
        self.root.geometry("1420x840")
        self.root.minsize(1060, 680)

        self.presets_path = presets_path
        self.intrinsics_path = intrinsics_path
        self.base_intrinsics: core.CameraIntrinsics | None = None
        if intrinsics_path is not None and intrinsics_path.exists():
            try:
                self.base_intrinsics = core.load_intrinsics_yaml(intrinsics_path)
            except Exception as exc:
                print(f"[warn] failed to load intrinsics {intrinsics_path}: {exc}")

        self.stream = CameraStream()
        self.intrinsics: core.CameraIntrinsics = core.approx_intrinsics(width, height)
        self.dict_var = tk.StringVar(value=dictionary)
        self.detector = core.make_detector(dictionary)

        self.presets: dict[str, core.CameraPreset] = core.load_presets(self.presets_path)
        self.mode: str = "record"  # "record" | "align"
        self.active_preset_name: str | None = None
        self.active_ghost_bgr: np.ndarray | None = None
        self.prev_marker_Ts: dict[int, np.ndarray] = {}

        # Live detection & selection state
        self.last_frame_bgr: np.ndarray | None = None
        self.last_detected: dict[int, np.ndarray] = {}
        self.selected_ids: set[int] = set()
        self.marker_sizes_mm: dict[int, float] = {}
        self.marker_row_widgets: dict[int, tuple[tk.Frame, tk.BooleanVar, tk.StringVar, tk.Label]] = {}

        # Recording burst buffer
        self._recording_name: str | None = None
        self._recording_samples: list[dict[int, np.ndarray]] = []
        self._recording_ghost: np.ndarray | None = None

        # Canvas display transform (for mapping clicks from canvas -> full-res image)
        self._display_scale = 1.0
        self._display_offset = (0, 0)
        self._photo_ref: ImageTk.PhotoImage | None = None

        # Tk variables (avoid slow blocking USB/camera probing on startup; user can click Scan anytime)
        self.cameras_found = ["0", "1"] if platform.system() == "Windows" else ["/dev/video0", "/dev/video2", "0", "1"]
        self.usb_hint_names: list[str] = []
        initial_cam = camera_device if camera_device is not None else self.cameras_found[0]
        if initial_cam not in self.cameras_found:
            self.cameras_found.insert(0, initial_cam)

        self.cam_var = tk.StringVar(value=initial_cam)
        self.res_var = tk.StringVar(value=f"{width}x{height}")
        self.af_off_var = tk.BooleanVar(value=True)
        self.use_calib_var = tk.BooleanVar(value=self.base_intrinsics is not None)
        self.preset_name_var = tk.StringVar(value="")
        self.saved_select_var = tk.StringVar(value="")
        self.ghost_alpha_var = tk.DoubleVar(value=0.0)
        self.tol_pos_var = tk.StringVar(value="2.5")
        self.tol_ang_var = tk.StringVar(value="2.0")
        self.tol_px_var = tk.StringVar(value="18")
        self.quick_id_var = tk.StringVar(value="-")
        self.quick_size_var = tk.StringVar(value="144")

        self._build_ui()
        self._refresh_saved_list()
        self._connect_camera()

        if initial_align and initial_align in self.presets:
            self.saved_select_var.set(initial_align)
            self._start_align(initial_align)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._tick()

    # ------------------------------------------------------------------ UI construction

    def _build_ui(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TCombobox", fieldbackground=CARD_BG, background=CARD_BG, foreground=FG_MAIN)

        main = tk.Frame(self.root, bg=DARK_BG)
        main.pack(fill=tk.BOTH, expand=True)

        # Left: live video canvas
        left = tk.Frame(main, bg=DARK_BG)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 6), pady=10)

        self.canvas = tk.Canvas(left, bg="#0E1015", highlightthickness=1, highlightbackground="#2E3440", cursor="crosshair")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        self.status_bar = tk.Label(
            left,
            text="Starting camera...",
            bg=PANEL_BG,
            fg=FG_MUTED,
            anchor="w",
            padx=10,
            pady=5,
            font=("Segoe UI", 9),
        )
        self.status_bar.pack(fill=tk.X, pady=(6, 0))

        # Right: scrollable control sidebar
        right_outer = tk.Frame(main, bg=PANEL_BG, width=390)
        right_outer.pack(side=tk.RIGHT, fill=tk.Y, padx=(4, 10), pady=10)
        right_outer.pack_propagate(False)

        sb_canvas = tk.Canvas(right_outer, bg=PANEL_BG, highlightthickness=0)
        scrollbar = ttk.Scrollbar(right_outer, orient="vertical", command=sb_canvas.yview)
        self.sidebar = tk.Frame(sb_canvas, bg=PANEL_BG)
        self.sidebar.bind("<Configure>", lambda _e: sb_canvas.configure(scrollregion=sb_canvas.bbox("all")))
        sb_win = sb_canvas.create_window((0, 0), window=self.sidebar, anchor="nw")
        sb_canvas.bind("<Configure>", lambda e: sb_canvas.itemconfigure(sb_win, width=e.width))
        sb_canvas.configure(yscrollcommand=scrollbar.set)
        sb_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self._build_camera_card(self.sidebar)
        self._build_align_card(self.sidebar)
        self._build_record_card(self.sidebar)

    def _card(self, parent: tk.Widget, title: str) -> tk.Frame:
        outer = tk.Frame(parent, bg=CARD_BG, padx=10, pady=8)
        outer.pack(fill=tk.X, padx=8, pady=(0, 10))
        tk.Label(outer, text=title, bg=CARD_BG, fg=ACCENT, font=("Segoe UI", 10, "bold"), anchor="w").pack(
            fill=tk.X, pady=(0, 6)
        )
        return outer

    def _build_camera_card(self, parent: tk.Widget) -> None:
        c = self._card(parent, "1. Camera & ArUco")

        row1 = tk.Frame(c, bg=CARD_BG)
        row1.pack(fill=tk.X, pady=2)
        tk.Label(row1, text="Camera:", bg=CARD_BG, fg=FG_MAIN, width=8, anchor="w").pack(side=tk.LEFT)
        self.cam_combo = ttk.Combobox(row1, textvariable=self.cam_var, values=self.cameras_found, width=10)
        self.cam_combo.pack(side=tk.LEFT, padx=(0, 6))
        self.cam_combo.bind("<<ComboboxSelected>>", lambda _e: self._connect_camera())
        tk.Button(row1, text="Open", command=self._connect_camera, bg="#334155", fg=FG_MAIN, relief=tk.FLAT, padx=8).pack(side=tk.LEFT, padx=2)
        tk.Button(row1, text="Scan", command=self._rescan_cameras, bg="#334155", fg=FG_MAIN, relief=tk.FLAT, padx=8).pack(side=tk.LEFT, padx=2)

        self.usb_hint_label = tk.Label(
            c,
            text="USB cameras: detecting..." if platform.system() == "Windows" else "",
            bg=CARD_BG,
            fg=FG_MUTED,
            font=("Segoe UI", 8),
            wraplength=340,
            justify="left",
            anchor="w",
        )
        if platform.system() == "Windows":
            self.usb_hint_label.pack(fill=tk.X, pady=(2, 4))
            threading.Thread(target=self._load_usb_hint_async, daemon=True).start()

        row2 = tk.Frame(c, bg=CARD_BG)
        row2.pack(fill=tk.X, pady=2)
        tk.Label(row2, text="Res:", bg=CARD_BG, fg=FG_MAIN, width=8, anchor="w").pack(side=tk.LEFT)
        res_combo = ttk.Combobox(row2, textvariable=self.res_var, values=["1920x1080", "1280x720", "640x480"], width=11, state="readonly")
        res_combo.pack(side=tk.LEFT, padx=(0, 8))
        res_combo.bind("<<ComboboxSelected>>", lambda _e: self._connect_camera())
        tk.Checkbutton(
            row2,
            text="AF off",
            variable=self.af_off_var,
            command=self._connect_camera,
            bg=CARD_BG,
            fg=FG_MAIN,
            selectcolor=DARK_BG,
            activebackground=CARD_BG,
            activeforeground=FG_MAIN,
        ).pack(side=tk.LEFT)

        row3 = tk.Frame(c, bg=CARD_BG)
        row3.pack(fill=tk.X, pady=2)
        tk.Label(row3, text="Dict:", bg=CARD_BG, fg=FG_MAIN, width=8, anchor="w").pack(side=tk.LEFT)
        dict_combo = ttk.Combobox(row3, textvariable=self.dict_var, values=list(core.SUPPORTED_DICTS), width=18, state="readonly")
        dict_combo.pack(side=tk.LEFT)
        dict_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_dict_change())

        row4 = tk.Frame(c, bg=CARD_BG)
        row4.pack(fill=tk.X, pady=(4, 0))
        tk.Checkbutton(
            row4,
            text="Use tripod_intrinsics.yaml",
            variable=self.use_calib_var,
            command=self._update_intrinsics,
            bg=CARD_BG,
            fg=FG_MAIN,
            selectcolor=DARK_BG,
            activebackground=CARD_BG,
            activeforeground=FG_MAIN,
        ).pack(side=tk.LEFT)
        self.intr_label = tk.Label(c, text="", bg=CARD_BG, fg=FG_MUTED, font=("Segoe UI", 8), anchor="w")
        self.intr_label.pack(fill=tk.X)

    def _build_align_card(self, parent: tk.Widget) -> None:
        c = self._card(parent, "2. Align to Saved Position")

        row1 = tk.Frame(c, bg=CARD_BG)
        row1.pack(fill=tk.X, pady=2)
        self.saved_combo = ttk.Combobox(row1, textvariable=self.saved_select_var, state="readonly", width=22)
        self.saved_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self.saved_combo.bind("<<ComboboxSelected>>", lambda _e: self._start_align(self.saved_select_var.get()))
        tk.Button(row1, text="Align", command=lambda: self._start_align(self.saved_select_var.get()), bg="#0284C7", fg="white", relief=tk.FLAT, padx=10).pack(side=tk.LEFT)

        row2 = tk.Frame(c, bg=CARD_BG)
        row2.pack(fill=tk.X, pady=(4, 4))
        tk.Button(row2, text="Record Mode", command=self._stop_align, bg="#334155", fg=FG_MAIN, relief=tk.FLAT, padx=8).pack(side=tk.LEFT, padx=(0, 6))
        tk.Button(row2, text="Delete Saved", command=self._delete_selected_preset, bg="#7F1D1D", fg="#FEE2E2", relief=tk.FLAT, padx=8).pack(side=tk.LEFT)

        # Ghost image blend slider
        row_g = tk.Frame(c, bg=CARD_BG)
        row_g.pack(fill=tk.X, pady=(2, 4))
        tk.Label(row_g, text="Ghost:", bg=CARD_BG, fg=FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        tk.Scale(
            row_g,
            from_=0.0,
            to=0.5,
            resolution=0.05,
            orient=tk.HORIZONTAL,
            variable=self.ghost_alpha_var,
            bg=CARD_BG,
            fg=FG_MAIN,
            highlightthickness=0,
            troughcolor=DARK_BG,
            showvalue=True,
            length=180,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)

        # Live alignment readout panel
        readout = tk.Frame(c, bg=DARK_BG, padx=8, pady=8)
        readout.pack(fill=tk.X, pady=(4, 4))
        self.align_banner = tk.Label(readout, text="IDLE (Record Mode)", bg=DARK_BG, fg=FG_MUTED, font=("Segoe UI", 11, "bold"), anchor="w")
        self.align_banner.pack(fill=tk.X, pady=(0, 4))

        self.cue_lr = tk.Label(readout, text="Left / Right:  --", bg=DARK_BG, fg=FG_MAIN, font=("Consolas", 11, "bold"), anchor="w")
        self.cue_lr.pack(fill=tk.X, pady=1)
        self.cue_fb = tk.Label(readout, text="Closer / Back: --", bg=DARK_BG, fg=FG_MAIN, font=("Consolas", 11, "bold"), anchor="w")
        self.cue_fb.pack(fill=tk.X, pady=1)
        self.cue_ud = tk.Label(readout, text="Up / Down:     --", bg=DARK_BG, fg=FG_MAIN, font=("Consolas", 10), anchor="w")
        self.cue_ud.pack(fill=tk.X, pady=1)
        self.cue_ang = tk.Label(readout, text="Angles:        --", bg=DARK_BG, fg=FG_MUTED, font=("Consolas", 9), anchor="w")
        self.cue_ang.pack(fill=tk.X, pady=(3, 1))
        self.cue_err = tk.Label(readout, text="Error:         --", bg=DARK_BG, fg=FG_MUTED, font=("Consolas", 9), anchor="w")
        self.cue_err.pack(fill=tk.X, pady=1)

        # Tolerances row
        tol_row = tk.Frame(c, bg=CARD_BG)
        tol_row.pack(fill=tk.X, pady=(4, 0))
        tk.Label(tol_row, text="Tol:", bg=CARD_BG, fg=FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        for lbl, var in [("cm", self.tol_pos_var), ("deg", self.tol_ang_var), ("px", self.tol_px_var)]:
            tk.Entry(tol_row, textvariable=var, width=5, bg=DARK_BG, fg=FG_MAIN, insertbackground=FG_MAIN, relief=tk.FLAT, justify="center").pack(side=tk.LEFT, padx=(4, 2))
            tk.Label(tol_row, text=lbl, bg=CARD_BG, fg=FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT, padx=(0, 4))

    def _build_record_card(self, parent: tk.Widget) -> None:
        c = self._card(parent, "3. Select Markers & Record Position")
        tk.Label(
            c,
            text="Click visible ArUco markers on the video (or toggle below) and check each marker's black-square size in mm.",
            bg=CARD_BG,
            fg=FG_MUTED,
            font=("Segoe UI", 8),
            wraplength=345,
            justify="left",
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 6))

        # Quick size editor for the last clicked marker
        qrow = tk.Frame(c, bg=DARK_BG, padx=6, pady=5)
        qrow.pack(fill=tk.X, pady=(0, 6))
        tk.Label(qrow, text="Last clicked ID:", bg=DARK_BG, fg=FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        tk.Label(qrow, textvariable=self.quick_id_var, bg=DARK_BG, fg=ACCENT, font=("Segoe UI", 9, "bold"), width=4).pack(side=tk.LEFT)
        tk.Label(qrow, text="Size (mm):", bg=DARK_BG, fg=FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT, padx=(6, 2))
        q_entry = tk.Entry(qrow, textvariable=self.quick_size_var, width=7, bg=CARD_BG, fg=FG_MAIN, insertbackground=FG_MAIN, relief=tk.FLAT, justify="center")
        q_entry.pack(side=tk.LEFT, padx=(0, 4))
        q_entry.bind("<Return>", lambda _e: self._apply_quick_size())
        tk.Button(qrow, text="Set", command=self._apply_quick_size, bg="#334155", fg=FG_MAIN, relief=tk.FLAT, padx=6).pack(side=tk.LEFT)

        btn_row = tk.Frame(c, bg=CARD_BG)
        btn_row.pack(fill=tk.X, pady=(0, 4))
        tk.Button(btn_row, text="Select All Visible", command=self._select_all_visible, bg="#334155", fg=FG_MAIN, relief=tk.FLAT, padx=8).pack(side=tk.LEFT, padx=(0, 6))
        tk.Button(btn_row, text="Clear", command=self._clear_selection, bg="#334155", fg=FG_MAIN, relief=tk.FLAT, padx=8).pack(side=tk.LEFT)

        # Dynamic marker table
        self.markers_frame = tk.Frame(c, bg=DARK_BG, padx=6, pady=6)
        self.markers_frame.pack(fill=tk.X, pady=(2, 8))
        self.no_markers_lbl = tk.Label(self.markers_frame, text="No ArUco markers visible yet.", bg=DARK_BG, fg=FG_MUTED, font=("Segoe UI", 8))
        self.no_markers_lbl.pack(anchor="w")

        # Save preset controls
        srow = tk.Frame(c, bg=CARD_BG)
        srow.pack(fill=tk.X, pady=(2, 4))
        tk.Label(srow, text="Name:", bg=CARD_BG, fg=FG_MAIN, width=6, anchor="w").pack(side=tk.LEFT)
        name_entry = tk.Entry(srow, textvariable=self.preset_name_var, bg=DARK_BG, fg=FG_MAIN, insertbackground=FG_MAIN, relief=tk.FLAT)
        name_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4, padx=(0, 6))
        name_entry.bind("<Return>", lambda _e: self._begin_record())

        self.record_btn = tk.Button(
            c,
            text="Record Position",
            command=self._begin_record,
            bg="#16A34A",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT,
            pady=7,
        )
        self.record_btn.pack(fill=tk.X, pady=(2, 2))

        tk.Label(
            c,
            text=f"Presets file: {self.presets_path}",
            bg=CARD_BG,
            fg=FG_MUTED,
            font=("Segoe UI", 7),
            wraplength=345,
            justify="left",
            anchor="w",
        ).pack(fill=tk.X, pady=(4, 0))

    # ------------------------------------------------------------------ Camera & Intrinsics

    def _load_usb_hint_async(self) -> None:
        names = list_windows_usb_cameras()
        text = ("USB cameras: " + ", ".join(names)) if names else "USB cameras: switch between 0 and 1"
        try:
            self.root.after(0, lambda: self.usb_hint_label.config(text=text))
        except Exception:
            pass

    def _rescan_cameras(self) -> None:
        self.stream.close()
        self.cameras_found = probe_cameras()
        self.cam_combo["values"] = self.cameras_found
        if self.cam_var.get() not in self.cameras_found:
            self.cam_var.set(self.cameras_found[0])
        self._connect_camera()

    def _connect_camera(self) -> None:
        dev = self.cam_var.get().strip()
        try:
            w_req, h_req = (int(v) for v in self.res_var.get().lower().split("x"))
        except Exception:
            w_req, h_req = 1920, 1080
        try:
            w, h = self.stream.open(dev, w_req, h_req, autofocus_off=self.af_off_var.get())
            self._update_intrinsics()
            self.status_bar.config(text=f"Camera '{dev}' live at {w}x{h}  |  Dict: {self.dict_var.get()}  |  Presets: {len(self.presets)}")
        except Exception as exc:
            self.status_bar.config(text=f"Camera error: {exc}")
            messagebox.showerror("Camera Error", str(exc))

    def _update_intrinsics(self) -> None:
        w = self.stream.width or 1920
        h = self.stream.height or 1080
        if self.use_calib_var.get() and self.base_intrinsics is not None:
            self.intrinsics = core.scale_intrinsics(self.base_intrinsics, w, h)
        else:
            self.intrinsics = core.approx_intrinsics(w, h)
        self.intr_label.config(text=f"Intrinsics: {self.intrinsics.source}")

    def _on_dict_change(self) -> None:
        self.detector = core.make_detector(self.dict_var.get())
        self.prev_marker_Ts.clear()

    # ------------------------------------------------------------------ Marker selection & sizes

    def _get_size_mm(self, mid: int) -> float:
        if mid in self.marker_row_widgets:
            try:
                val = float(self.marker_row_widgets[mid][2].get())
                if val > 0:
                    self.marker_sizes_mm[mid] = val
                    return val
            except ValueError:
                pass
        return self.marker_sizes_mm.get(mid, core.default_size_mm(mid))

    def _sync_marker_rows(self, detected_ids: set[int]) -> None:
        shown_ids = sorted(detected_ids | self.selected_ids)
        if not shown_ids:
            if not self.no_markers_lbl.winfo_ismapped():
                self.no_markers_lbl.pack(anchor="w")
        else:
            if self.no_markers_lbl.winfo_ismapped():
                self.no_markers_lbl.pack_forget()

        # Remove rows for markers no longer visible or selected
        for mid in list(self.marker_row_widgets):
            if mid not in shown_ids:
                frame, _, _, _ = self.marker_row_widgets.pop(mid)
                frame.destroy()

        # Add / update rows
        for mid in shown_ids:
            is_vis = mid in detected_ids
            if mid not in self.marker_row_widgets:
                row = tk.Frame(self.markers_frame, bg=DARK_BG)
                row.pack(fill=tk.X, pady=2)
                bvar = tk.BooleanVar(value=mid in self.selected_ids)
                svar = tk.StringVar(value=f"{self.marker_sizes_mm.get(mid, core.default_size_mm(mid)):.1f}".rstrip("0").rstrip("."))
                cb = tk.Checkbutton(
                    row,
                    text=f"ID {mid}",
                    variable=bvar,
                    command=lambda m=mid, v=bvar: self._toggle_marker(m, v.get()),
                    bg=DARK_BG,
                    fg=FG_MAIN,
                    selectcolor=CARD_BG,
                    activebackground=DARK_BG,
                    activeforeground=FG_MAIN,
                    font=("Consolas", 9, "bold"),
                    width=7,
                    anchor="w",
                )
                cb.pack(side=tk.LEFT)
                vis_lbl = tk.Label(row, text="visible", bg=DARK_BG, fg=GREEN, font=("Segoe UI", 8), width=8, anchor="w")
                vis_lbl.pack(side=tk.LEFT)
                tk.Label(row, text="mm:", bg=DARK_BG, fg=FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT)
                ent = tk.Entry(row, textvariable=svar, width=7, bg=CARD_BG, fg=FG_MAIN, insertbackground=FG_MAIN, relief=tk.FLAT, justify="center")
                ent.pack(side=tk.LEFT, padx=(4, 0))
                ent.bind("<FocusOut>", lambda _e, m=mid: self._commit_row_size(m))
                ent.bind("<Return>", lambda _e, m=mid: self._commit_row_size(m))
                self.marker_row_widgets[mid] = (row, bvar, svar, vis_lbl)
            else:
                _, bvar, _, vis_lbl = self.marker_row_widgets[mid]
                bvar.set(mid in self.selected_ids)
                vis_lbl.config(text="visible" if is_vis else "hidden", fg=GREEN if is_vis else AMBER)

    def _commit_row_size(self, mid: int) -> None:
        if mid not in self.marker_row_widgets:
            return
        svar = self.marker_row_widgets[mid][2]
        try:
            val = float(svar.get())
            if val <= 0:
                raise ValueError
            self.marker_sizes_mm[mid] = val
            if self.quick_id_var.get() == str(mid):
                self.quick_size_var.set(svar.get())
        except ValueError:
            svar.set(str(self.marker_sizes_mm.get(mid, core.default_size_mm(mid))))

    def _toggle_marker(self, mid: int, state: bool | None = None) -> None:
        if state is None:
            state = mid not in self.selected_ids
        if state:
            self.selected_ids.add(mid)
            self.marker_sizes_mm.setdefault(mid, core.default_size_mm(mid))
        else:
            self.selected_ids.discard(mid)
        self.quick_id_var.set(str(mid))
        self.quick_size_var.set(f"{self._get_size_mm(mid):.1f}".rstrip("0").rstrip("."))
        self._sync_marker_rows(set(self.last_detected))

    def _apply_quick_size(self) -> None:
        try:
            mid = int(self.quick_id_var.get())
            val = float(self.quick_size_var.get())
            if val <= 0:
                raise ValueError
        except ValueError:
            messagebox.showwarning("Invalid Size", "Click a marker first and enter a positive size in mm (e.g. 144).")
            return
        self.marker_sizes_mm[mid] = val
        if mid in self.marker_row_widgets:
            self.marker_row_widgets[mid][2].set(f"{val:.1f}".rstrip("0").rstrip("."))

    def _select_all_visible(self) -> None:
        for mid in self.last_detected:
            self.selected_ids.add(mid)
            self.marker_sizes_mm.setdefault(mid, core.default_size_mm(mid))
        self._sync_marker_rows(set(self.last_detected))

    def _clear_selection(self) -> None:
        self.selected_ids.clear()
        self._sync_marker_rows(set(self.last_detected))

    def _on_canvas_click(self, event: tk.Event) -> None:
        if self.mode != "record" or not self.last_detected:
            return
        ox, oy = self._display_offset
        scale = self._display_scale
        if scale <= 0:
            return
        img_x = (event.x - ox) / scale
        img_y = (event.y - oy) / scale
        hit = core.marker_at_point(self.last_detected, img_x, img_y, pad_px=max(14.0, 14.0 / scale))
        if hit is not None:
            self._toggle_marker(hit)

    # ------------------------------------------------------------------ Record & Align actions

    def _begin_record(self) -> None:
        if self.mode != "record":
            self._stop_align()
        name = self.preset_name_var.get().strip()
        if not name:
            messagebox.showwarning("Name Required", "Enter a name for this camera position (e.g. 'vla_front').")
            return
        if not self.selected_ids:
            messagebox.showwarning("No Markers Selected", "Click at least one visible ArUco marker in the video first.")
            return
        visible_sel = self.selected_ids & set(self.last_detected)
        if not visible_sel:
            messagebox.showwarning("Markers Not Visible", "None of your selected markers are currently visible.")
            return
        if name in self.presets:
            if not messagebox.askyesno("Overwrite Position?", f"Position '{name}' already exists. Overwrite it?"):
                return
        # Commit any edited sizes
        for mid in list(self.selected_ids):
            self._commit_row_size(mid)
        self._recording_name = name
        self._recording_samples = []
        self._recording_ghost = self.last_frame_bgr.copy() if self.last_frame_bgr is not None else None
        self.record_btn.config(state=tk.DISABLED, text="Recording...")

    def _finish_record(self) -> None:
        name = self._recording_name
        samples = self._recording_samples
        ghost_frame = self._recording_ghost
        self._recording_name = None
        self._recording_samples = []
        self._recording_ghost = None
        self.record_btn.config(state=tk.NORMAL, text="Record Position")
        if not name:
            return

        selected_sizes = {mid: self._get_size_mm(mid) for mid in sorted(self.selected_ids)}
        ghost_rel = ""
        if ghost_frame is not None:
            try:
                refs_dir = self.presets_path.parent / "camera_positions_refs"
                refs_dir.mkdir(parents=True, exist_ok=True)
                fname = f"{_safe_filename(name)}.jpg"
                cv2.imwrite(str(refs_dir / fname), ghost_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                ghost_rel = f"camera_positions_refs/{fname}"
            except Exception:
                ghost_rel = ""

        try:
            preset = core.build_preset_from_samples(
                name=name,
                dictionary=self.dict_var.get(),
                selected_sizes_mm=selected_sizes,
                corner_samples=samples,
                intr=self.intrinsics,
                ghost_image=ghost_rel,
            )
            self.presets[preset.name] = preset
            core.save_presets(self.presets_path, self.presets)
            self._refresh_saved_list(select_name=preset.name)
            self.status_bar.config(
                text=f"Saved position '{preset.name}' with marker(s) {sorted(preset.markers)} -> {self.presets_path.name}"
            )
            self._start_align(preset.name)
        except Exception as exc:
            messagebox.showerror("Record Failed", str(exc))

    def _refresh_saved_list(self, select_name: str | None = None) -> None:
        names = sorted(self.presets)
        self.saved_combo["values"] = names
        if select_name and select_name in names:
            self.saved_select_var.set(select_name)
        elif self.saved_select_var.get() not in names:
            self.saved_select_var.set(names[0] if names else "")

    def _start_align(self, name: str) -> None:
        name = name.strip()
        if not name or name not in self.presets:
            messagebox.showinfo("No Saved Position", "Select a saved position name first (or record one below).")
            return
        preset = self.presets[name]
        if preset.dictionary != self.dict_var.get():
            self.dict_var.set(preset.dictionary)
            self._on_dict_change()
        self.active_preset_name = name
        self.mode = "align"
        self.prev_marker_Ts.clear()
        self.active_ghost_bgr = None
        if preset.ghost_image:
            gpath = self.presets_path.parent / preset.ghost_image
            if gpath.exists():
                self.active_ghost_bgr = cv2.imread(str(gpath))
        self.status_bar.config(
            text=f"ALIGN MODE: '{name}' (markers {sorted(preset.markers)})  |  Adjust tripod until HUD turns GREEN."
        )

    def _stop_align(self) -> None:
        self.mode = "record"
        self.active_preset_name = None
        self.active_ghost_bgr = None
        self.prev_marker_Ts.clear()
        self.align_banner.config(text="IDLE (Record Mode)", fg=FG_MUTED)
        self.cue_lr.config(text="Left / Right:  --", fg=FG_MAIN)
        self.cue_fb.config(text="Closer / Back: --", fg=FG_MAIN)
        self.cue_ud.config(text="Up / Down:     --", fg=FG_MAIN)
        self.cue_ang.config(text="Angles:        --", fg=FG_MUTED)
        self.cue_err.config(text="Error:         --", fg=FG_MUTED)

    def _delete_selected_preset(self) -> None:
        name = self.saved_select_var.get().strip()
        if not name or name not in self.presets:
            return
        if not messagebox.askyesno("Delete Position?", f"Delete saved position '{name}'?"):
            return
        if self.active_preset_name == name:
            self._stop_align()
        self.presets.pop(name, None)
        core.save_presets(self.presets_path, self.presets)
        self._refresh_saved_list()

    def _read_tolerances(self) -> core.AlignmentTolerances:
        def _f(var: tk.StringVar, default: float) -> float:
            try:
                v = float(var.get())
                return v if v > 0 else default
            except ValueError:
                return default

        return core.AlignmentTolerances(
            pos_cm=_f(self.tol_pos_var, 2.5),
            ang_deg=_f(self.tol_ang_var, 2.0),
            corner_px=_f(self.tol_px_var, 18.0),
        )

    # ------------------------------------------------------------------ Frame loop

    def _update_align_readout(self, status: core.AlignmentStatus, tol: core.AlignmentTolerances) -> None:
        if not status.pose_valid:
            self.align_banner.config(text=f"MARKER NOT IN VIEW ({status.missing_ids})", fg=RED)
            self.cue_lr.config(text="Left / Right:  aim at cyan box", fg=FG_MUTED)
            self.cue_fb.config(text="Closer / Back: --", fg=FG_MUTED)
            self.cue_ud.config(text="Up / Down:     --", fg=FG_MUTED)
            self.cue_ang.config(text="Angles:        --", fg=FG_MUTED)
            self.cue_err.config(text=f"Visible: 0/{len(status.target_boxes_px)}", fg=FG_MUTED)
            return

        if status.aligned:
            self.align_banner.config(text=f"ALIGNED  [{status.preset_name}]", fg=GREEN)
        else:
            self.align_banner.config(text=f"ADJUST CAMERA  [{status.preset_name}]", fg=AMBER)

        axis_dead = max(0.8, tol.pos_cm * 0.5)
        lr_txt, lr_ok = core.format_axis_cue(status.move_right_cm, "MOVE RIGHT >>", "<< MOVE LEFT", "cm", axis_dead)
        fb_txt, fb_ok = core.format_axis_cue(status.move_closer_cm, "MOVE CLOSER ^", "MOVE BACK v", "cm", axis_dead)
        ud_txt, ud_ok = core.format_axis_cue(status.move_down_cm, "MOVE DOWN v", "MOVE UP ^", "cm", axis_dead)

        self.cue_lr.config(text=f"L/R:  {lr_txt}", fg=GREEN if lr_ok else ACCENT)
        self.cue_fb.config(text=f"DIST: {fb_txt}", fg=GREEN if fb_ok else ACCENT)
        self.cue_ud.config(text=f"H:    {ud_txt}", fg=GREEN if ud_ok else FG_MAIN)

        ang_dead = max(0.6, tol.ang_deg * 0.5)
        pan_t, _ = core.format_axis_cue(status.pan_right_deg, "R", "L", "deg", ang_dead)
        tilt_t, _ = core.format_axis_cue(status.tilt_up_deg, "U", "D", "deg", ang_dead)
        roll_t, _ = core.format_axis_cue(status.roll_cw_deg, "CW", "CCW", "deg", ang_dead)
        self.cue_ang.config(text=f"Pan {pan_t} | Tilt {tilt_t} | Roll {roll_t}", fg=GREEN if status.rot_err_deg <= tol.ang_deg else FG_MAIN)
        self.cue_err.config(
            text=f"3D: {status.pos_err_cm:.1f} cm  |  Ang: {status.rot_err_deg:.1f} deg  |  Box: {status.corner_err_px:.1f} px",
            fg=GREEN if status.aligned else FG_MUTED,
        )

    def _tick(self) -> None:
        frame, _ = self.stream.latest()
        if frame is not None:
            self.last_frame_bgr = frame
            detected = core.detect_markers(self.detector, frame)
            self.last_detected = detected

            if self.mode == "record":
                self._sync_marker_rows(set(detected))
                rec_prog = None
                if self._recording_name is not None:
                    self._recording_samples.append(detected)
                    rec_prog = (len(self._recording_samples), self.RECORD_FRAMES)
                    if len(self._recording_samples) >= self.RECORD_FRAMES:
                        self._finish_record()
                vis = core.draw_record_overlay(
                    frame,
                    detected,
                    self.selected_ids,
                    {m: self._get_size_mm(m) for m in set(detected) | self.selected_ids},
                    recording_progress=rec_prog,
                )
            else:
                preset = self.presets.get(self.active_preset_name or "")
                if preset is None:
                    self._stop_align()
                    vis = frame
                else:
                    tol = self._read_tolerances()
                    status = core.compute_alignment(
                        preset,
                        detected,
                        self.intrinsics,
                        tolerances=tol,
                        prev_marker_Ts=self.prev_marker_Ts,
                    )
                    if status.marker_Ts:
                        self.prev_marker_Ts.update(status.marker_Ts)
                    self._update_align_readout(status, tol)
                    vis = core.draw_align_overlay(
                        frame,
                        detected,
                        status,
                        tolerances=tol,
                        ghost_bgr=self.active_ghost_bgr,
                        ghost_alpha=float(self.ghost_alpha_var.get()),
                    )

            self._render_to_canvas(vis)

        self.root.after(30, self._tick)

    def _render_to_canvas(self, bgr: np.ndarray) -> None:
        cw = max(2, self.canvas.winfo_width())
        ch = max(2, self.canvas.winfo_height())
        ih, iw = bgr.shape[:2]
        scale = min(cw / iw, ch / ih)
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))
        ox = (cw - nw) // 2
        oy = (ch - nh) // 2
        self._display_scale = scale
        self._display_offset = (ox, oy)

        rgb = cv2.cvtColor(cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        self._photo_ref = photo
        self.canvas.delete("all")
        self.canvas.create_image(ox, oy, anchor="nw", image=photo)

    def _on_close(self) -> None:
        self.stream.close()
        self.root.destroy()


# ------------------------------------------------------------------ CLI entry point


def main(argv: list[str] | None = None) -> None:
    cfg_dir = _find_config_dir()
    default_intr = cfg_dir / "tripod_intrinsics.yaml"
    default_presets = cfg_dir / "camera_positions.json"

    ap = argparse.ArgumentParser(description="Record and re-align USB webcam position using ArUco markers.")
    ap.add_argument("--camera", default=None, help="Camera index (e.g. 0, 1) or device path (/dev/video0)")
    ap.add_argument("--width", type=int, default=1920, help="Requested capture width (default: 1920)")
    ap.add_argument("--height", type=int, default=1080, help="Requested capture height (default: 1080)")
    ap.add_argument("--presets", type=Path, default=default_presets, help=f"Presets JSON file (default: {default_presets})")
    ap.add_argument("--intrinsics", type=Path, default=default_intr if default_intr.exists() else None, help="Camera intrinsics YAML")
    ap.add_argument("--dict", default=core.DEFAULT_DICT, choices=core.SUPPORTED_DICTS, help="ArUco dictionary")
    ap.add_argument("--align", default=None, help="Immediately start aligning to a saved preset name")
    ap.add_argument("--import-image", type=Path, default=None, metavar="JPG",
                    help="Save a camera position from a photo taken with this camera (every marker found, "
                         "default sizes), then exit. Use with --name")
    ap.add_argument("--name", default=None, help="Position name for --import-image (default: the file name)")
    args = ap.parse_args(argv)

    if args.import_image is not None:
        img = cv2.imread(str(args.import_image))
        if img is None:
            raise SystemExit(f"cannot read {args.import_image}")
        h, w = img.shape[:2]
        intr = (core.scale_intrinsics(core.load_intrinsics_yaml(args.intrinsics), w, h) if args.intrinsics
                else core.approx_intrinsics(w, h))
        found = core.detect_markers(core.make_detector(args.dict), img)
        if not found:
            raise SystemExit("no ArUco marker found in the picture")
        name = args.name or args.import_image.stem
        refs = args.presets.parent / "camera_positions_refs"
        refs.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(refs / f"{name}.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        presets = core.load_presets(args.presets)
        presets[name] = core.build_preset_from_samples(
            name, args.dict, {i: core.default_size_mm(i) for i in found}, [found], intr,
            ghost_image=f"camera_positions_refs/{name}.jpg")
        core.save_presets(args.presets, presets)
        print(f"saved position '{name}' with markers {sorted(presets[name].markers)} to {args.presets}")
        return

    root = tk.Tk()
    CameraAlignApp(
        root=root,
        camera_device=args.camera,
        width=args.width,
        height=args.height,
        presets_path=args.presets,
        intrinsics_path=args.intrinsics,
        dictionary=args.dict,
        initial_align=args.align,
    )
    root.mainloop()


if __name__ == "__main__":
    main()
