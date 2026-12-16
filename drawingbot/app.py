"""Tkinter interface for Auto Paint Robot."""

from .dpi import enable_dpi_awareness

enable_dpi_awareness()

import queue
import threading
import tkinter as tk
from tkinter import filedialog, ttk

from PIL import Image, ImageOps, ImageTk

from .config import QUALITY, SPEEDS, STYLES
from .planning import plan_drawing, render_preview
from .robot import Robot
from .windows import focus_paint


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Auto Sketch Robot")
        self.geometry("620x790")
        self.minsize(540, 660)

        self.q = queue.Queue()
        self.robot = None
        self.image_path = None
        self.strokes = None
        self.stroke_dim = None
        self._closing = False
        self._plan_seq = 0
        self._plan_busy = False
        self._plan_pending = None
        self._replan_after_id = None
        self._last_planned_key = None
        self._orig_photo = None
        self._plan_photo = None
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        padding = dict(padx=12, pady=5)

        ttk.Button(
            self, text="Upload Image (JPG / PNG / BMP / WebP)",
            command=self._pick).pack(fill="x", **padding)

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, **padding)
        self.tab_preview = ttk.Frame(self.notebook)
        self.tab_original = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_preview, text="Planned Drawing Preview")
        self.notebook.add(self.tab_original, text="Original Image")

        self.preview = ttk.Label(
            self.tab_preview, text="No image loaded", anchor="center")
        self.preview.pack(fill="both", expand=True)

        self.original_view = ttk.Label(
            self.tab_original, text="No image loaded", anchor="center")
        self.original_view.pack(fill="both", expand=True)

        self.info_l = ttk.Label(self, text="")
        self.info_l.pack(anchor="w", padx=12)

        options = ttk.Frame(self)
        options.pack(fill="x", **padding)
        self.style_v = tk.StringVar(value="Color Painting")
        self.speed_v = tk.StringVar(value="Normal")
        self.quality_v = tk.StringVar(value="Standard")
        for row, (label, variable, values) in enumerate([
            ("Style", self.style_v, list(STYLES)),
            ("Speed", self.speed_v, list(SPEEDS)),
            ("Quality", self.quality_v, list(QUALITY)),
        ]):
            ttk.Label(options, text=label, width=8).grid(
                row=row, column=0, sticky="w", pady=2)
            combo = ttk.Combobox(
                options, textvariable=variable, values=values,
                state="readonly")
            combo.grid(row=row, column=1, sticky="ew")
            # Speed only affects live drawing, not planning — skip replan lag
            if label in ("Style", "Quality"):
                combo.bind(
                    "<<ComboboxSelected>>",
                    lambda event: self._schedule_replan())
        options.columnconfigure(1, weight=1)

        buttons = ttk.Frame(self)
        buttons.pack(fill="x", **padding)
        self.b_start = ttk.Button(
            buttons, text="▶  Start Drawing", command=self._start)
        self.b_pause = ttk.Button(
            buttons, text="⏸  Pause", command=self._pause, state="disabled")
        self.b_resume = ttk.Button(
            buttons, text="⏵  Resume", command=self._resume, state="disabled")
        self.b_stop = ttk.Button(
            buttons, text="⏹  STOP (ESC)", command=self._stop,
            state="disabled")
        for button in (
                self.b_start, self.b_pause, self.b_resume, self.b_stop):
            button.pack(side="left", expand=True, fill="x", padx=2)

        self.bar = ttk.Progressbar(self, maximum=1.0)
        self.bar.pack(fill="x", **padding)
        self.stage_l = ttk.Label(self, text="Stage: —")
        self.stage_l.pack(anchor="w", padx=12)
        self.eta_l = ttk.Label(self, text="Remaining: —")
        self.eta_l.pack(anchor="w", padx=12)
        self.status_l = ttk.Label(
            self,
            text="Upload a photo, then click Start Drawing.\n"
            "The robot will open Paint, pick colors, and draw automatically.",
            wraplength=580)
        self.status_l.pack(anchor="w", padx=12, pady=(0, 10))

        self.after(80, self._poll)
