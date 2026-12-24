"""Background Paint-control thread with real color and tool switching."""

import math
import os
import random
import threading
import time

import cv2
import numpy as np
import pyautogui

from .config import PAINT_PALETTE_BY_NAME, SPEEDS, STAGES
from .planning import adaptive_line_width
from .uia import find_paint_controls
from .windows import (
    VK_ESCAPE,
    VK_SPACE,
    create_blank_canvas,
    focus_paint,
    high_resolution_timer,
    is_paint_foreground,
    key_down,
    launch_paint,
    mouse_down,
    mouse_move,
    mouse_up,
    paint_canvas_box,
    prepare_paint_canvas,
    reset_paint_brush_size,
    select_paint_color,
    select_paint_tool,
    set_paint_brush_size,
    sleep_precise,
)


class Stopped(Exception):
    """Raised when the user requests that the drawing stop."""


def _curvature_at(points, index):
    n = len(points)
    if n < 3 or index <= 0 or index >= n - 1:
        return 0.0
    a = points[index] - points[index - 1]
    b = points[index + 1] - points[index]
    la = np.linalg.norm(a)
    lb = np.linalg.norm(b)
    if la < 1e-6 or lb < 1e-6:
        return 0.0
    cos_theta = np.clip(np.dot(a, b) / (la * lb), -1.0, 1.0)
    angle = math.acos(cos_theta)
    return angle / max(la + lb, 1e-6)


def _densify_with_human_feel(mapped, base_step, tremor_scale=1.0):
    if len(mapped) < 2:
        return list(mapped)

    dense = [mapped[0].copy()]
    for i in range(len(mapped) - 1):
        start = mapped[i]
        end = mapped[i + 1]
        dist = float(np.linalg.norm(end - start))
        if dist < 0.5:
            continue

        count = max(1, int(dist / max(base_step, 0.8)))
        curv = _curvature_at(mapped, i)
        if curv > 0.04:
            count = max(count, int(count * (1.0 + min(curv * 6, 2.0))))

        for j in range(1, count + 1):
            t = j / count
            te = t * t * (3.0 - 2.0 * t)
            point = start + (end - start) * te

            if tremor_scale > 0 and 0.08 < t < 0.92:
                tremor = random.uniform(0.05, 0.18) * tremor_scale
                dx, dy = end - start
                length = math.hypot(dx, dy) or 1.0
                nx, ny = -dy / length, dx / length
                point = point + np.array([
                    nx * random.uniform(-tremor, tremor),
                    ny * random.uniform(-tremor, tremor),
                ])
            dense.append(point)
    return dense


def _unpack_stroke(stroke):
    """Support (stage, points) or (stage, points, color_name)."""
    if len(stroke) == 3:
        stage, points, color_name = stroke
        return stage, points, color_name or "Black"
    stage, points = stroke
    return stage, points, "Black"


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
        self._lost_focus_since = None

    def msg(self, *args):
        self.q.put(args)

    def pause(self):
        self.running.clear()

    def resume(self):
        self._lost_focus_since = None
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

            if self.paint_hwnd and self.running.is_set():
                if is_paint_foreground(self.paint_hwnd):
                    self._lost_focus_since = None
                else:
                    now = time.monotonic()
                    if self._lost_focus_since is None:
                        self._lost_focus_since = now
                    elif now - self._lost_focus_since > 0.35:
                        if pen:
                            mouse_up()
                        self.pause()
                        self.msg(
                            "paused",
                            "Paint lost focus. Return to Paint, then Resume.")
            else:
                self._lost_focus_since = None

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
                if not focus_paint(hwnd, maximize=True):
                    raise RuntimeError(
                        "Paint opened, but could not be brought to the "
                        "foreground."
                    )
                self.paint_hwnd = hwnd
                prepare_paint_canvas(hwnd)
                controls = find_paint_controls(hwnd)
                box = paint_canvas_box(canvas_size, hwnd=hwnd, controls=controls)
            finally:
                try:
                    os.remove(canvas_path)
                except OSError:
                    pass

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

            with high_resolution_timer():
                self._draw(
                    strokes, scale, offset_x, offset_y, box, speed, controls)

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

    def _draw(self, strokes, scale, offset_x, offset_y, box, speed_name, controls):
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

        total = sum(len(_unpack_stroke(s)[1]) for s in strokes)
        done = 0
        start_time = time.time()
        last_preview = 0.0
        last_stage = -1
        last_tool = None
        last_color = None
        last_brush_size = 1

        # Start with Pencil / Brush at clean baseline 1px
        if select_paint_tool(controls, "brush"):
            last_tool = "brush"
        reset_paint_brush_size(self.paint_hwnd)
        if select_paint_color(controls, "Black"):
            last_color = "Black"

        def clamp(x, y):
            return (
                min(max(x, box_left), box_right),
                min(max(y, box_top), box_bottom),
            )

        for stroke in strokes:
            stage, points, color_name = _unpack_stroke(stroke)

            self._check()

            if stage != last_stage:
                last_stage = stage
                stage_name = STAGES[stage] if stage < len(STAGES) else f"Stage {stage}"
                self.msg("stage", stage_name)

            # Use Brush for broad color underpainting/shading; Pencil for crisp details
            desired_tool = "brush" if stage in (0, 1, 6, 7) else "pencil"
            if desired_tool != last_tool:
                if select_paint_tool(controls, desired_tool):
                    last_tool = desired_tool
                    reset_paint_brush_size(self.paint_hwnd)
                    last_brush_size = 1

            # Switch Paint color swatch when needed
            if color_name != last_color:
                if select_paint_color(controls, color_name):
                    last_color = color_name

            planned_brush_size = adaptive_line_width(
                stage, points, image_width, image_height)
            brush_size = max(
                1, int(round(1 + (planned_brush_size - 1) * scale)))
            if brush_size != last_brush_size:
                set_paint_brush_size(
                    self.paint_hwnd, brush_size, last_brush_size)
                last_brush_size = brush_size

            mapped = points * scale + np.array([offset_x, offset_y])
            # Structural and color strokes stay on the planned path.
            tremor_scale = 0.0 if stage in (0, 1, 2, 3, 4, 8) else 0.22
            dense = _densify_with_human_feel(
                mapped, step, tremor_scale=tremor_scale)
            dense = [clamp(*point) for point in dense]

            if len(dense) < 2:
                done += len(points)
                continue

            start_x, start_y = dense[0]
            mouse_move(start_x, start_y)
            sleep_precise(random.uniform(0.004, 0.012))
            mouse_down(start_x, start_y)

            try:
                prev = dense[0]
                for x, y in dense[1:]:
                    self._check(pen=True)
                    mouse_move(x, y)

                    dist = math.hypot(x - prev[0], y - prev[1])
                    delay = random.uniform(delay_min, delay_max)
                    if dist < step * 0.7:
                        delay *= 1.15
                    elif dist > step * 1.8:
                        delay *= 0.8

                    sleep_precise(delay)
                    prev = (x, y)
            finally:
                mouse_up()

            if pause_max > 0:
                sleep_precise(random.uniform(pause_min, pause_max))

            preview_points = np.rint(
                points * preview_scale).astype(np.int32)
            bgr = PAINT_PALETTE_BY_NAME.get(color_name, (40, 40, 40))
            preview_color = (int(bgr[2]), int(bgr[1]), int(bgr[0]))
            preview_thickness = max(
                1,
                int(round(brush_size * preview_scale)),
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
