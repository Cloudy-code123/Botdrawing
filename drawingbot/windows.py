"""Windows Paint discovery, UI automation control, and mouse/keyboard input."""

import contextlib
import ctypes
import ctypes.wintypes as wt
import os
import shutil
import subprocess
import tempfile
import time

from .dpi import enable_dpi_awareness

enable_dpi_awareness()

import cv2
import numpy as np
import pyautogui
from PIL import Image

from .uia import find_paint_controls

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0
pyautogui.MINIMUM_DURATION = 0
pyautogui.MINIMUM_SLEEP = 0

_u32 = ctypes.windll.user32
try:
    _winmm = ctypes.windll.winmm
except Exception:
    _winmm = None

INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_ABSOLUTE = 0x8000
VK_ESCAPE = 0x1B
VK_SPACE = 0x20


class _MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wt.LONG),
        ("dy", wt.LONG),
        ("mouseData", wt.DWORD),
        ("dwFlags", wt.DWORD),
        ("time", wt.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _InputData(ctypes.Union):
    _fields_ = [("mi", _MouseInput)]


class _Input(ctypes.Structure):
    _fields_ = [("type", wt.DWORD), ("data", _InputData)]


_u32.GetWindowThreadProcessId.argtypes = [
    wt.HWND, ctypes.POINTER(wt.DWORD)]
_u32.GetWindowThreadProcessId.restype = wt.DWORD
_u32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
_u32.GetWindowTextW.restype = ctypes.c_int
_u32.IsWindowVisible.argtypes = [wt.HWND]
_u32.IsWindowVisible.restype = wt.BOOL
_u32.IsWindow.argtypes = [wt.HWND]
_u32.IsWindow.restype = wt.BOOL
_u32.IsIconic.argtypes = [wt.HWND]
_u32.IsIconic.restype = wt.BOOL
_u32.GetWindowRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
_u32.GetWindowRect.restype = wt.BOOL
_u32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]
_u32.ShowWindow.restype = wt.BOOL
_u32.SetForegroundWindow.argtypes = [wt.HWND]
_u32.SetForegroundWindow.restype = wt.BOOL
_u32.GetForegroundWindow.restype = wt.HWND
_u32.GetAncestor.argtypes = [wt.HWND, wt.UINT]
_u32.GetAncestor.restype = wt.HWND
_u32.SetWindowPos.argtypes = [
    wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wt.UINT,
]
_u32.SetWindowPos.restype = wt.BOOL
_u32.SendMessageW.argtypes = [
    wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM,
]
_u32.SendMessageW.restype = wt.LPARAM
_u32.SendInput.argtypes = [
    wt.UINT, ctypes.POINTER(_Input), ctypes.c_int,
]
_u32.SendInput.restype = wt.UINT

GA_ROOT = 2
SW_MAXIMIZE = 3
SW_RESTORE = 9
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
WM_HSCROLL = 0x0114
WM_VSCROLL = 0x0115
SB_LEFT = 6
SB_TOP = 6


def screen_size():
    return _u32.GetSystemMetrics(0), _u32.GetSystemMetrics(1)


@contextlib.contextmanager
def high_resolution_timer():
    """Request 1ms Windows timer resolution while drawing."""
    if _winmm is not None:
        try:
            _winmm.timeBeginPeriod(1)
        except Exception:
            pass
    try:
        yield
    finally:
        if _winmm is not None:
            try:
                _winmm.timeEndPeriod(1)
            except Exception:
                pass


def sleep_precise(seconds):
    """Sleep with sub-millisecond accuracy on short delays."""
    if seconds <= 0:
        return
    if seconds >= 0.004:
        time.sleep(seconds - 0.001)
    deadline = time.perf_counter() + min(seconds, 0.002)
    while time.perf_counter() < deadline:
        pass


def _send_mouse_input(flags, dx=0, dy=0):
    event = _Input(
        type=INPUT_MOUSE,
        data=_InputData(mi=_MouseInput(dx, dy, 0, flags, 0, 0)),
    )
    if _u32.SendInput(
            1, ctypes.byref(event), ctypes.sizeof(_Input)) != 1:
        raise ctypes.WinError()


def mouse_move(x, y):
    pyautogui.failSafeCheck()
    screen_width, screen_height = screen_size()
    ix = int(round(x))
    iy = int(round(y))
    _u32.SetCursorPos(ix, iy)
    dx = round(65535 * ix / max(screen_width - 1, 1))
    dy = round(65535 * iy / max(screen_height - 1, 1))
    _send_mouse_input(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, dx, dy)


def mouse_down(x, y):
    mouse_move(x, y)
    time.sleep(0.004)
    _send_mouse_input(MOUSEEVENTF_LEFTDOWN)
    time.sleep(0.008)


def mouse_up():
    time.sleep(0.004)
    _send_mouse_input(MOUSEEVENTF_LEFTUP)


def click_ui_point(x, y):
    """Click a Paint toolbar button/swatch cleanly and wait briefly for UI update."""
    mouse_move(x, y)
    time.sleep(0.025)
    _send_mouse_input(MOUSEEVENTF_LEFTDOWN)
    time.sleep(0.025)
    _send_mouse_input(MOUSEEVENTF_LEFTUP)
    time.sleep(0.06)


def select_paint_tool(controls, tool_name):
    """Select 'pencil' or 'brush' in Paint's toolbar if located."""
    if not controls:
        return False
    pos = controls.get("pencil_pos" if tool_name == "pencil" else "brush_pos")
    if not pos:
        return False
    click_ui_point(pos[0], pos[1])
    return True


def select_paint_color(controls, color_name):
    """Click a named color swatch in Paint's ribbon palette."""
    if not controls:
        return False
    colors = controls.get("colors") or {}
    pos = colors.get(color_name)
    if not pos:
        return False
    click_ui_point(pos[0], pos[1])
    return True


def reset_paint_brush_size(hwnd):
    """Reset active tool size to minimum (1px) before drawing."""
    if not hwnd or not _u32.IsWindow(hwnd):
        return
    if not is_paint_foreground(hwnd):
        focus_paint(hwnd, maximize=False)
    for _ in range(10):
        pyautogui.hotkey("ctrl", "subtract")
        time.sleep(0.015)
    time.sleep(0.04)


def set_paint_brush_size(hwnd, size, current_size):
    if not hwnd or not _u32.IsWindow(hwnd):
        raise RuntimeError("Paint is not available for brush-size selection.")
    if size < 1 or current_size < 1:
        raise ValueError("Paint brush sizes must be positive.")
    if size == current_size:
        return
    if not is_paint_foreground(hwnd) and not focus_paint(hwnd, maximize=False):
        raise RuntimeError(
            "Paint could not be brought to the foreground to change line size."
        )

    key = "add" if size > current_size else "subtract"
    for _ in range(abs(size - current_size)):
        pyautogui.hotkey("ctrl", key)
        time.sleep(0.03)
    time.sleep(0.05)


def key_down(virtual_key):
    return bool(_u32.GetAsyncKeyState(virtual_key) & 0x8000)


def is_paint_foreground(hwnd):
    if not hwnd:
        return False
    fg = _u32.GetForegroundWindow()
    if not fg:
        return False
    root = _u32.GetAncestor(fg, GA_ROOT) or fg
    return fg == hwnd or root == hwnd


def _is_paint_window(title, window_pid):
    title = title.lower()
    return window_pid != os.getpid() and bool(
        title and ("paint" in title or "画图" in title))


def _matches_image_window(title, image_path):
    if not image_path:
        return True
    expected_name = os.path.splitext(os.path.basename(image_path))[0].lower()
    return bool(expected_name and expected_name in title.lower())


def _enum_paint_windows():
    result = []
    window_proc = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)

    def callback(hwnd, _lp):
        if _u32.IsWindowVisible(hwnd):
            title_buffer = ctypes.create_unicode_buffer(300)
            _u32.GetWindowTextW(hwnd, title_buffer, 300)
            pid = wt.DWORD()
            _u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if _is_paint_window(title_buffer.value, pid.value):
                result.append((hwnd, pid.value, title_buffer.value))
        return True

    _u32.EnumWindows(window_proc(callback), 0)
    return result


def find_paint_hwnd(image_path=None, process_id=None):
    """Return the HWND of MS Paint, or None."""
    windows = _enum_paint_windows()
    for hwnd, pid, title in windows:
        if process_id is not None and pid == process_id:
            return hwnd
    for hwnd, _pid, title in windows:
        if _matches_image_window(title, image_path):
            return hwnd
    if not image_path and windows:
        return windows[0][0]
    return None


def _resolve_paint_executables():
    candidates = []
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        candidates.append(
            os.path.join(local_app, "Microsoft", "WindowsApps", "mspaint.exe")
        )
    windows_dir = os.environ.get("WINDIR", r"C:\Windows")
    candidates.append(os.path.join(windows_dir, "System32", "mspaint.exe"))
    which_paint = shutil.which("mspaint")
    if which_paint:
        candidates.append(which_paint)
    return [c for c in candidates if c and os.path.isfile(c)]


def launch_paint(image_path=None):
    """Open Paint on a document, maximize it for full palette access, and return its HWND."""
    existing_hwnds = {hwnd for hwnd, _, _ in _enum_paint_windows()}
    process = None
    abs_image = os.path.abspath(image_path) if image_path else None

    launched = False
    for exe in _resolve_paint_executables():
        try:
            args = [exe, abs_image] if abs_image else [exe]
            process = subprocess.Popen(args)
            launched = True
            break
        except OSError:
            continue

    if not launched:
        try:
            if abs_image:
                subprocess.Popen(["cmd", "/c", "start", "", "mspaint", abs_image])
            else:
                os.startfile("mspaint")
            launched = True
        except OSError as exc:
            raise RuntimeError(
                f"Could not open Microsoft Paint: {exc}"
            ) from exc

    for _ in range(80):
        time.sleep(0.2)
        hwnd = find_paint_hwnd(
            abs_image, process.pid if process is not None else None
        )
        if not hwnd:
            # Handle single-instance Win11 Paint where existing window took the tab
            current_windows = _enum_paint_windows()
            new_hwnds = [h for h, _, _ in current_windows if h not in existing_hwnds]
            if new_hwnds:
                hwnd = new_hwnds[0]
            elif len(current_windows) == 1 and abs_image:
                hwnd = current_windows[0][0]
        if hwnd:
            if image_path:
                _size_paint_window_for_image(hwnd, image_path)
            else:
                _u32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE
            time.sleep(0.9)
            _u32.SetForegroundWindow(hwnd)
            time.sleep(0.45)
            return hwnd
    return None


def focus_paint(hwnd, maximize=True):
    if hwnd and _u32.IsWindow(hwnd):
        if _u32.IsIconic(hwnd):
            _u32.ShowWindow(hwnd, SW_RESTORE)
            time.sleep(0.2)
        if maximize:
            _u32.ShowWindow(hwnd, SW_MAXIMIZE)
        _u32.SetForegroundWindow(hwnd)
        time.sleep(0.35)
        return _u32.GetForegroundWindow() == hwnd
    return False


def prepare_paint_canvas(hwnd):
    """Maximize Paint, reset scrollbars and zoom before locating the canvas."""
    if not hwnd or not _u32.IsWindow(hwnd):
        raise RuntimeError("Paint is not available for canvas preparation.")

    if not focus_paint(hwnd, maximize=True):
        raise RuntimeError(
            "Paint could not be brought to the foreground for canvas setup."
        )

    _u32.SendMessageW(hwnd, WM_HSCROLL, SB_LEFT, 0)
    _u32.SendMessageW(hwnd, WM_VSCROLL, SB_TOP, 0)

    # Reset zoom to 100%
    pyautogui.hotkey("ctrl", "1")
    time.sleep(0.55)

    _u32.SendMessageW(hwnd, WM_HSCROLL, SB_LEFT, 0)
    _u32.SendMessageW(hwnd, WM_VSCROLL, SB_TOP, 0)
    time.sleep(0.15)


def create_blank_canvas(size):
    """Create a white PNG sized comfortably inside a maximized Paint viewport."""
    width, height = size
    screen_width, screen_height = screen_size()
    # Reserve space for maximized Paint's top ribbon (~270px) and status bar (~60px)
    avail_w = max(300, int(screen_width * 0.88))
    avail_h = max(250, screen_height - 340)
    scale = min(avail_w / max(width, 1), avail_h / max(height, 1), 1.0)
    canvas_size = (
        max(100, int(width * scale)),
        max(100, int(height * scale)),
    )

    with tempfile.NamedTemporaryFile(
            prefix="drawingbot_canvas_", suffix=".png", delete=False) as temp:
        path = temp.name
    try:
        Image.new("RGB", canvas_size, "white").save(path, format="PNG")
    except Exception:
        os.remove(path)
        raise
    return path, canvas_size


def paint_canvas_box(expected_size):
    """Locate the white drawing area inside Paint more robustly."""
    time.sleep(0.25)
    screenshot = np.asarray(pyautogui.screenshot().convert("RGB"))

    # Accept near-white pixels (handles slight UI tint / anti-alias)
    white = cv2.inRange(
        screenshot,
        np.array((242, 242, 242), dtype=np.uint8),
        np.array((255, 255, 255), dtype=np.uint8),
    )
    # Clean small noise
    kernel = np.ones((5, 5), np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, kernel)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(
        white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    expected_ratio = expected_size[0] / max(expected_size[1], 1)
    minimum_area = max(
        2500, int(screenshot.shape[0] * screenshot.shape[1] * 0.0025))
    candidates = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if height < 40 or width < 40:
            continue
        area = width * height
        ratio = width / height
        ratio_error = abs(ratio - expected_ratio) / max(expected_ratio, 0.01)
        if area >= minimum_area and ratio_error <= 0.12:
            candidates.append((area, (x, y, x + width, y + height)))

    if not candidates:
        # Fallback: largest near-white rectangle
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            area = width * height
            if area >= minimum_area:
                candidates.append((area, (x, y, x + width, y + height)))

    if not candidates:
        raise RuntimeError(
            "Could not locate Paint's blank canvas. Make sure Paint is visible "
            "and not covered by another window."
        )
        # Ignore top ribbon area so light-mode toolbar never masquerades as canvas
        ribbon_cut = min(240, screenshot.shape[0] // 4)
        white[:ribbon_cut, :] = 0
        contours, _ = cv2.findContours(
            white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        expected_ratio = expected_size[0] / max(expected_size[1], 1)
        minimum_area = max(
            3000, int(screenshot.shape[0] * screenshot.shape[1] * 0.003))
        candidates = []
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            if height == 0:
                continue
            area = width * height
            ratio = width / height
            ratio_error = abs(ratio - expected_ratio) / max(expected_ratio, 0.01)
            if area >= minimum_area and ratio_error <= 0.12:
                candidates.append((area, (x, y, x + width, y + height)))
        if candidates:
            return max(candidates, key=lambda candidate: candidate[0])[1]
    except Exception:
        pass

    # Final fallback: centered area inside Paint window
    if hwnd and _u32.IsWindow(hwnd):
        rect = wt.RECT()
        if _u32.GetWindowRect(hwnd, ctypes.byref(rect)):
            wl, wt_, wr, wb = rect.left, rect.top, rect.right, rect.bottom
            if wr - wl > 300 and wb - wt_ > 400:
                return (
                    max(0, wl + 40),
                    max(0, wt_ + 260),
                    wr - 40,
                    wb - 60,
                )

    raise RuntimeError(
        "Could not locate Paint's blank canvas. Make sure Paint is visible "
        "and not covered by another window."
    )
