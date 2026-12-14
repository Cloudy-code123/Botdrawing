"""Background Paint-control thread."""

import math
import os
import random
import threading
import time

import cv2
import numpy as np
import pyautogui

from .config import SPEEDS, STAGES
from .planning import adaptive_line_width
from .windows import (
    VK_ESCAPE,
    VK_SPACE,
    _u32,
    create_blank_canvas,
    focus_paint,
    key_down,
    launch_paint,
    mouse_down,
    mouse_move,
    mouse_up,
    paint_canvas_box,
    prepare_paint_canvas,
    set_paint_brush_size,
)


class Stopped(Exception):
    """Raised when the user requests that the drawing stop."""


def _curvature_at(points, index):
    """Simple discrete curvature estimate at a point index."""
    n = len(points)
    if n < 3 or index <= 0 or index >= n - 1:
        return 0.0
    a = points[index] - points[index - 1]
    b = points[index + 1] - points[index]
    la = np.linalg.norm(a)
    lb = np.linalg.norm(b)
    if la < 1e-6 or lb < 1e-6:
        return 0.0
    # Angle change
    cos_theta = np.clip(np.dot(a, b) / (la * lb), -1.0, 1.0)
    angle = math.acos(cos_theta)
    return angle / max(la + lb, 1e-6)


def _densify_with_human_feel(mapped, base_step):
    """Create denser points with easing and micro-tremor."""
    if len(mapped) < 2:
        return list(mapped)

    dense = [mapped[0].copy()]
    for i in range(len(mapped) - 1):
        start = mapped[i]
        end = mapped[i + 1]
        dist = float(np.linalg.norm(end - start))
        if dist < 0.5:
            continue

        # More points on longer / curvier segments
        count = max(1, int(dist / max(base_step, 0.8)))
        # Look at local curvature to slow down (more samples)
        curv = _curvature_at(mapped, i)
        if curv > 0.04:
            count = max(count, int(count * (1.0 + min(curv * 8, 2.5))))

        for j in range(1, count + 1):
            t = j / count
            # Slight ease-in / ease-out (smoothstep)
            te = t * t * (3.0 - 2.0 * t)
            point = start + (end - start) * te

            # Micro hand tremor (very small)
            if 0.05 < t < 0.95:
                tremor = random.uniform(0.12, 0.38)
                # Perpendicular jitter
                dx, dy = end - start
                length = math.hypot(dx, dy) or 1.0
                nx, ny = -dy / length, dx / length
                point = point + np.array([
                    nx * random.uniform(-tremor, tremor),
                    ny * random.uniform(-tremor, tremor),
                ])
            dense.append(point)
    return dense


class Robot(threading.Thread):
    daemon = True

    def __init__(self, cfg, q):
        super().__init__()
        self.cfg = cfg
        self.q = q
        self.running = threading.Event()
        self.running.set()
        self.stopping = threading.Event()
        self._space_was_down = False
        self.paint_hwnd = None

    def msg(self, *args):
        self.q.put(args)

    def pause(self):
        self.running.clear()

    def resume(self):
        self.running.set()

    def stop(self):
        self.stopping.set()
        self.running.set()

    def _check(self, pen=False):
        while True:
            if key_down(VK_ESCAPE):
                self.stopping.set()
            space_down = key_down(VK_SPACE)
            if space_down and not self._space_was_down:
                if self.running.is_set():
                    self.pause()
                    self.msg(
                        "paused", "Paused. Press Space or Resume to continue.")
                else:
                    self.resume()
                    self.msg("resumed", "Resumed.")
            self._space_was_down = space_down

            if (self.paint_hwnd and self.running.is_set()
                    and _u32.GetForegroundWindow() != self.paint_hwnd):
                self.pause()
                self.msg(
                    "paused",
                    "Paint lost focus. Return to Paint, then Resume.")

            if self.stopping.is_set():
                if pen:
                    mouse_up()
                raise Stopped
            if self.running.is_set():
                return
            if pen:
                mouse_up()
            time.sleep(0.05)

    def run(self):
        try:
            strokes = self.cfg["strokes"]
            image_width, image_height = self.cfg["dim"]
            speed = self.cfg["speed"]

            self.msg("status", "Opening a blank Paint canvas for drawing…")
            canvas_path, canvas_size = create_blank_canvas(
                (image_width, image_height))
            try:
                hwnd = launch_paint(canvas_path)
                if not hwnd:
                    raise RuntimeError(
                        "Could not open the blank drawing canvas in Paint.")
                if not focus_paint(hwnd, maximize=False):
                    raise RuntimeError(
                        "Paint opened, but could not be brought to the "
                        "foreground."
                    )
                self.paint_hwnd = hwnd
                prepare_paint_canvas(hwnd)
                box = paint_canvas_box(canvas_size)
            finally:
                os.remove(canvas_path)

            box_left, box_top, box_right, box_bottom = box
            canvas_width = box_right - box_left
            canvas_height = box_bottom - box_top

            scale = min(
                canvas_width / image_width,
                canvas_height / image_height) * 0.95
            offset_x = box_left + (canvas_width - image_width * scale) / 2
            offset_y = box_top + (canvas_height - image_height * scale) / 2

            self.msg(
                "status",
                f"Drawing {len(strokes)} strokes. "
                "Press ESC to stop, Space to pause.")

            self._draw(
                strokes, scale, offset_x, offset_y, box, speed)

            self.msg("done", "Drawing finished!")
        except Stopped:
            self.msg("done", "Stopped by user.")
        except pyautogui.FailSafeException:
            self.msg("done", "Emergency stop (mouse hit corner).")
        except Exception as exc:
            self.msg("error", str(exc))
        finally:
            try:
                mouse_up()
                pyautogui.mouseUp()
            except Exception:
                pass

    def _draw(self, strokes, scale, offset_x, offset_y, box, speed_name):
        step, (delay_min, delay_max), (pause_min, pause_max) = (
            SPEEDS[speed_name])
        box_left, box_top, box_right, box_bottom = box
        image_width, image_height = self.cfg["dim"]
        preview_scale = min(
            500 / image_width, 320 / image_height, 1.0)
        preview_width = max(1, int(image_width * preview_scale))
        preview_height = max(1, int(image_height * preview_scale))
        preview_canvas = np.full(
            (preview_height, preview_width, 3), 255, np.uint8)
        total = sum(len(stroke[-1]) for stroke in strokes)
        done = 0
        start_time = time.time()
        last_preview = 0.0
        last_stage = -1
        last_brush_size = 1

        def clamp(x, y):
            return (
                min(max(x, box_left), box_right),
                min(max(y, box_top), box_bottom),
            )

        for stroke in strokes:
            stage, points = stroke

            self._check()

            if stage != last_stage:
                last_stage = stage
                self.msg("stage", STAGES[stage])

            brush_size = adaptive_line_width(
                stage, points, image_width, image_height)
            if brush_size != last_brush_size:
                set_paint_brush_size(
                    self.paint_hwnd, brush_size, last_brush_size)
                last_brush_size = brush_size

            mapped = points * scale + np.array([offset_x, offset_y])

            dense = _densify_with_human_feel(mapped, step)
            dense = [clamp(*point) for point in dense]

            if len(dense) < 2:
                continue

            start_x, start_y = dense[0]
            mouse_move(start_x, start_y)
            # Tiny hesitation before starting a stroke (human)
            time.sleep(random.uniform(0.008, 0.022))
            mouse_down(start_x, start_y)

            try:
                prev = dense[0]
                for idx, (x, y) in enumerate(dense[1:]):
                    self._check(pen=True)
                    mouse_move(x, y)

                    # Speed depends on local step length and curvature
                    dist = math.hypot(x - prev[0], y - prev[1])
                    # Base delay from config
                    delay = random.uniform(delay_min, delay_max)

                    # Slow down on sharp turns / short segments
                    if dist < step * 0.7:
                        delay *= random.uniform(1.15, 1.45)
                    elif dist > step * 1.8:
                        delay *= random.uniform(0.75, 0.95)

                    # Occasional micro-pause (thinking / adjusting)
                    if random.random() < 0.012:
                        delay += random.uniform(0.015, 0.04)

                    time.sleep(max(delay, 0.004))
                    prev = (x, y)
            finally:
                mouse_up()

            # Natural pause between strokes
            if pause_max > 0:
                time.sleep(random.uniform(pause_min, pause_max))

            preview_points = np.rint(
                points * preview_scale).astype(np.int32)
            preview_color = (40, 40, 40)
            preview_thickness = max(
                1,
                int(round(adaptive_line_width(
                    stage, points, image_width, image_height)
                    * preview_scale)),
            )
            cv2.polylines(
                preview_canvas, [preview_points], False,
                preview_color, preview_thickness, cv2.LINE_AA)
            done += len(points)
            elapsed = time.time() - start_time
            now = time.time()
            if done > 0 and (now - last_preview >= 0.1 or done >= total):
                eta = elapsed / done * (total - done)
                self.msg(
                    "progress", done / total, eta, preview_canvas.copy())
                last_preview = now
