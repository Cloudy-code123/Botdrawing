"""Image analysis, perceptual color matching, and stroke-preview generation."""

import math
import random

import cv2
import numpy as np
from PIL import Image, ImageOps

from .config import (
    AUTO_LINE_WIDTHS,
    LINE_WIDTH_RANGES,
    PAINT_PALETTE,
    PAINT_PALETTE_BY_NAME,
    QUALITY,
    STYLES,
)

# Precompute CIELAB coordinates for every MS Paint toolbar swatch
_PALETTE_NAMES = [name for name, _ in PAINT_PALETTE]
_PALETTE_BGR = np.array([bgr for _, bgr in PAINT_PALETTE], dtype=np.uint8)
_PALETTE_LAB = cv2.cvtColor(
    _PALETTE_BGR.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB
).reshape(-1, 3).astype(np.float32)


def adaptive_line_width(stage, points, image_width, image_height):
    """Choose a Paint brush-size step from stroke scale and geometric detail."""
    if points is None or len(points) < 2:
        return AUTO_LINE_WIDTHS.get(stage, 1)

    points = np.asarray(points, dtype=np.float32)
    segments = np.diff(points, axis=0)
    segment_lengths = np.linalg.norm(segments, axis=1)
    path_length = float(np.sum(segment_lengths))
    if path_length <= 0:
        return AUTO_LINE_WIDTHS.get(stage, 1)

    diagonal = math.hypot(image_width, image_height)
    normalized_length = path_length / max(diagonal, 1.0)
    median_segment = float(np.median(segment_lengths))
    normalized_segment = median_segment / max(diagonal, 1.0)
    bounds = np.ptp(points, axis=0)
    bounding_span = max(float(np.linalg.norm(bounds)), 1.0)
    complexity = path_length / bounding_span
    valid_segments = segments[segment_lengths > 1e-6]
    if len(valid_segments) > 1:
        directions = valid_segments / np.linalg.norm(
            valid_segments, axis=1, keepdims=True)
        turns = np.arccos(np.clip(
            np.sum(directions[:-1] * directions[1:], axis=1), -1.0, 1.0))
        mean_turn = float(np.mean(turns))
    else:
        mean_turn = 0.0

    needs_detail = (
        normalized_length < 0.035
        or normalized_segment < 0.003
        or complexity > 1.8
        or mean_turn > math.radians(22)
    )
    broad_stroke = (
        normalized_length > 0.12
        and complexity < 1.4
        and mean_turn < math.radians(8)
    )
    adjustment = -1 if needs_detail else 1 if broad_stroke else 0

    minimum, maximum = LINE_WIDTH_RANGES.get(stage, (1, 3))
    return min(maximum, max(minimum, AUTO_LINE_WIDTHS.get(stage, 1) + adjustment))


def _path_direction(path):
    if len(path) < 2:
        return np.array([1.0, 0.0])
    vec = path[-1] - path[0]
    norm = np.linalg.norm(vec)
    if norm < 1e-6:
        return np.array([1.0, 0.0])
    return vec / norm


def _order_paths(paths, limit=4500):
    """Order paths for fewer long jumps and more continuous flow."""
    paths = sorted(paths, key=len, reverse=True)[:limit]
    if not paths:
        return []
    cleaned = []
    for path in paths:
        path = np.asarray(path, dtype=np.float64)
        if len(path) >= 2:
            keep = np.r_[True, np.linalg.norm(
                np.diff(path, axis=0), axis=1) >= 0.55]
            path = path[keep]
            if len(path) >= 2:
                cleaned.append(path)
    paths = cleaned
    if not paths:
        return []

    starts = np.array([p[0] for p in paths], float)
    ends = np.array([p[-1] for p in paths], float)
    dirs = np.array([_path_direction(p) for p in paths], float)
    used = np.zeros(len(paths), bool)
    cur = np.array([0.0, 0.0])
    cur_dir = np.array([1.0, 0.0])
    out = []

    for _ in range(len(paths)):
        ds = np.linalg.norm(starts - cur, axis=1)
        de = np.linalg.norm(ends - cur, axis=1)
        dir_cost_s = 1.0 - np.clip(np.sum(dirs * cur_dir, axis=1), -1, 1)
        dir_cost_e = 1.0 - np.clip(np.sum(-dirs * cur_dir, axis=1), -1, 1)
        cost_s = ds + 22.0 * dir_cost_s
        cost_e = de + 22.0 * dir_cost_e
        cost_s[used] = cost_e[used] = 1e18
        i = int(np.argmin(np.minimum(cost_s, cost_e)))
        if cost_s[i] <= cost_e[i]:
            path = paths[i]
            cur_dir = dirs[i]
        else:
            path = paths[i][::-1]
            cur_dir = -dirs[i]
        used[i] = True
        cur = path[-1].astype(float)
        out.append(path.astype(float))
    return out


def _smooth_path(points, iterations=2, strength=0.2):
    """Gentle smoothing that preserves important shape."""
    points = np.asarray(points, dtype=np.float32)
    if len(points) < 3:
        return points.astype(np.float64)

    points = cv2.approxPolyDP(
        points.reshape(-1, 1, 2), 0.45, False
    ).reshape(-1, 2)
    if len(points) < 3:
        return points.astype(np.float64)

    for _ in range(iterations):
        if len(points) < 3:
            break
        smoothed = [points[0]]
        for start, end in zip(points[:-1], points[1:]):
            smoothed.append(start * (1 - strength) + end * strength)
            smoothed.append(start * strength + end * (1 - strength))
        smoothed.append(points[-1])
        points = np.asarray(smoothed, dtype=np.float32)
    return points.astype(np.float64)


def _add_hand_wobble(points, amplitude=0.25):
    """Subtle continuous hand wobble (kept small for accuracy)."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 4 or amplitude <= 0:
        return points
    segments = np.diff(points, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    normals = np.zeros_like(segments)
    for i, (dx, dy) in enumerate(segments):
        length = lengths[i]
        if length > 1e-6:
            normals[i] = (-dy / length, dx / length)

    n = len(points)
    noise = np.zeros(n)
    noise[1:-1] = np.random.normal(0, amplitude, n - 2)
    for _ in range(2):
        noise[1:-1] = 0.25 * noise[:-2] + 0.5 * noise[1:-1] + 0.25 * noise[2:]

    result = points.copy()
    for i in range(1, n - 1):
        nrm = normals[i - 1] if i - 1 < len(normals) else normals[-1]
        if i < len(normals):
            nrm = 0.5 * nrm + 0.5 * normals[i]
        result[i] += nrm * noise[i]
    return result


def _contour_paths(edges, min_len, eps, wobble=0.22):
    contours, _ = cv2.findContours(
        edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    result = []
    for contour in contours:
        if len(contour) >= min_len:
            approx = cv2.approxPolyDP(
                contour, max(0.6, eps * 0.55), False).reshape(-1, 2)
            if len(approx) >= 2:
                smoothed = _smooth_path(approx, iterations=2, strength=0.18)
                if len(smoothed) >= 5 and wobble > 0:
                    smoothed = _add_hand_wobble(smoothed, amplitude=wobble)
                # Drop extremely short noisy strokes
                if len(smoothed) >= 2:
                    length = np.sum(np.linalg.norm(
                        np.diff(smoothed, axis=0), axis=1))
                    if length >= 4.0:
                        result.append(smoothed)
    return _order_paths(result)


def _adaptive_canny(gray, sigma=0.33):
    """Auto Canny thresholds based on image median (works better on anime + photos)."""
    v = float(np.median(gray))
    lower = int(max(0, (1.0 - sigma) * v))
    upper = int(min(255, (1.0 + sigma) * v))
    lower = max(12, lower)
    upper = max(lower + 30, upper)
    return lower, upper


def _hatch_mask(mask, angle, spacing, min_seg=4, continuous=False, jitter=0.35):
    """Fill a binary mask with parallel hatch strokes."""
    height, width = mask.shape
    spacing = max(spacing, 1.0)
    radians = math.radians(angle)
    direction = np.array([math.cos(radians), math.sin(radians)])
    normal = np.array([-direction[1], direction[0]])
    diagonal = int(math.hypot(height, width))
    ts = np.arange(-diagonal / 2, diagonal / 2, 1.0)
    centre = np.array([width / 2, height / 2])
    strokes = []
    offset = -diagonal / 2
    flip = False

    while offset < diagonal / 2:
        local_angle = radians + random.uniform(-0.035, 0.035)
        local_dir = np.array([math.cos(local_angle), math.sin(local_angle)])
        points = centre + normal * offset + ts[:, None] * local_dir
        xi = points[:, 0].round().astype(int)
        yi = points[:, 1].round().astype(int)
        inside = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
        active = np.zeros(len(ts), np.int8)
        active[inside] = mask[yi[inside], xi[inside]]
        indices = np.flatnonzero(np.diff(np.concatenate(([0], active, [0]))))

        for start, end in zip(indices[::2], indices[1::2]):
            current = start
            while current < end:
                if continuous:
                    next_point = end
                else:
                    next_point = min(end, current + random.randint(16, 44))
                if next_point - current >= min_seg:
                    segment = points[[current, next_point - 1]].copy()
                    wobble = normal * random.uniform(-jitter, jitter)
                    segment[0] += wobble * 0.25
                    segment[1] -= wobble * 0.25
                    strokes.append(segment[::-1] if flip else segment)
                if next_point >= end:
                    break
                current = next_point - random.randint(1, 3)
        flip = not flip
        offset += spacing * random.uniform(0.78, 1.22)
    return strokes


def _hatch(gray, angle, spacing, threshold):
    mask = (gray < threshold).astype(np.int8)
    return _hatch_mask(
        mask, angle, spacing, min_seg=4, continuous=False, jitter=0.35)


def _hair_strokes(gray, threshold, step):
    blurred = np.float32(cv2.GaussianBlur(gray, (0, 0), 1.8))
    gx = cv2.GaussianBlur(cv2.Sobel(blurred, cv2.CV_32F, 1, 0), (0, 0), 3.5)
    gy = cv2.GaussianBlur(cv2.Sobel(blurred, cv2.CV_32F, 0, 1), (0, 0), 3.5)
    mag = np.hypot(gx, gy)
    height, width = gray.shape
    result = []

    for y in range(0, height, step):
        for x in range(0, width, step):
            if gray[y, x] >= threshold or mag[y, x] < 8.0:
                continue
            px = x + random.uniform(-0.7, 0.7) * step / 2
            py = y + random.uniform(-0.7, 0.7) * step / 2
            points = [(px, py)]
            length = random.randint(4, 7)
            for _ in range(length):
                xi = int(min(max(px, 0), width - 1))
                yi = int(min(max(py, 0), height - 1))
                if gray[yi, xi] > threshold + 25 or mag[yi, xi] < 4.0:
                    break
                angle = math.atan2(gy[yi, xi], gx[yi, xi]) + math.pi / 2
                angle += random.uniform(-0.2, 0.2)
                step_len = random.uniform(2.4, 3.6)
                px += step_len * math.cos(angle)
                py += step_len * math.sin(angle)
                points.append((px, py))
            arr = np.array(points, dtype=np.float64)
            if len(arr) >= 3:
                arr = _add_hand_wobble(arr, amplitude=0.3)
            result.append(arr)
    random.shuffle(result)
    return result


def _center_detail_mask(gray):
    """Fallback detail region when face detection fails (common on anime)."""
    h, w = gray.shape
    mask = np.zeros_like(gray)
    # Focus on upper-central area where face/eyes usually are
    y1, y2 = int(h * 0.12), int(h * 0.62)
    x1, x2 = int(w * 0.18), int(w * 0.82)
    mask[y1:y2, x1:x2] = 255
    return mask


def plan_drawing(path, style, quality):
    """Return the planned strokes and the analysis image dimensions."""
    max_dimension, spacing_factor = QUALITY[quality]
    image = cv2.imread(path)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    height, width = image.shape[:2]
    scale = max_dimension / max(height, width)
    image = cv2.resize(
        image, (int(width * scale), int(height * scale)),
        interpolation=cv2.INTER_AREA)
    gray = cv2.createCLAHE(2.2, (8, 8)).apply(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    height, width = gray.shape
    soft = cv2.GaussianBlur(gray, (0, 0), 1.1)
    enabled_stages = STYLES[style]
    is_color_painting = style == "Color Painting"
    is_pencil_portrait = style == "Realistic Pencil Portrait"

    plan = {}
    is_anime_style = "Anime" in style or "Illustration" in style

    # Adaptive edges for composition
    low, high = _adaptive_canny(gray, sigma=0.30)
    clean_edges = cv2.morphologyEx(
        cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 4.5), low, high),
        cv2.MORPH_CLOSE,
        np.ones((3, 3), dtype=np.uint8),
    )
    plan[2] = _contour_paths(clean_edges, 42, 3.6, wobble=0.18)

    # Outlines
    low2, high2 = _adaptive_canny(soft, sigma=0.28)
    plan[3] = _contour_paths(
        cv2.Canny(soft, max(20, low2), high2), 16, 1.4, wobble=0.2)

    # Facial / central detail
    face_edges = []
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(
        gray, 1.08, 4, minSize=(max(24, width // 10), max(24, height // 10)))
    mask = np.zeros_like(gray)
    if len(faces):
        for (fx, fy, fw, fh) in faces:
            pad_x = int(fw * 0.12)
            pad_y = int(fh * 0.14)
            y1 = max(0, fy - pad_y)
            y2 = min(height, fy + fh + pad_y)
            x1 = max(0, fx - pad_x)
            x2 = min(width, fx + fw + pad_x)
            mask[y1:y2, x1:x2] = 255
    else:
        # Anime faces often fail Haar — use central region fallback
        mask = _center_detail_mask(gray)

    fine = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 25, 80)
    face_edges = _contour_paths(
        cv2.bitwise_and(fine, mask), 6, 0.75, wobble=0.15)
    plan[4] = face_edges

    # Hair / texture (lighter on anime style)
    if is_anime_style:
        plan[5] = _hair_strokes(
            gray, 115, max(7, int(8 * spacing_factor)))
    else:
        plan[5] = _hair_strokes(
            gray, 105, max(5, int(6.2 * spacing_factor)))

    # Shading — reduced for anime/illustration (flat colors)
    if is_anime_style:
        plan[6] = _hatch(soft, 45, 11 * spacing_factor, 190)
        plan[7] = _hatch(soft, 135, 9 * spacing_factor, 100)
    else:
        plan[6] = (
            _hatch(soft, 45, 8.2 * spacing_factor, 195)
            + _hatch(soft, 135, 10.2 * spacing_factor, 155)
        )
        plan[7] = (
            _hatch(soft, 135, 6.3 * spacing_factor, 115)
            + _hatch(soft, 20, 5.6 * spacing_factor, 65)
        )

    # Final fine details
    plan[8] = _contour_paths(
        cv2.Canny(gray, 70, 160), 14, 1.1, wobble=0.16)

    # Color fills: one hatch layer per palette swatch present in the image
    if is_color_painting:
        labels = _palette_labels(image)
        plan[0] = _color_fills(labels, 50, 6.0 * spacing_factor)
        plan[1] = _color_fills(labels, 135, 9.0 * spacing_factor, dark_only=gray)

    strokes = []
    for stage in enabled_stages:
        for item in plan.get(stage, []):
            if is_color_painting and stage in (0, 1):
                points, color_name = item
            else:
                points = item
                color_name = (
                    _sample_color_name(image, points)
                    if is_color_painting and stage != 8 else "Black")
            if len(points) >= 2:
                strokes.append((stage, points, color_name))

    return strokes, (width, height)


def _palette_labels(image):
    """Index of the closest Paint swatch (CIELAB) for every pixel."""
    small = cv2.GaussianBlur(image, (0, 0), 1.5)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    dist = np.linalg.norm(
        lab[:, :, None, :] - _PALETTE_LAB[None, None, :, :], axis=3)
    return np.argmin(dist, axis=2)


def _color_fills(labels, angle, spacing, dark_only=None):
    """Hatch every non-white palette region in its own swatch color."""
    white = _PALETTE_NAMES.index("White")
    result = []
    for index, name in enumerate(_PALETTE_NAMES):
        if index == white:
            continue
        mask = (labels == index)
        if dark_only is not None:
            mask &= dark_only < 140
        mask = cv2.morphologyEx(
            mask.astype(np.uint8), cv2.MORPH_OPEN,
            np.ones((3, 3), np.uint8)).astype(np.int8)
        if mask.sum() < 40:
            continue
        for stroke in _hatch_mask(
                mask, angle, spacing, min_seg=3, continuous=False, jitter=0.2):
            result.append((stroke, name))
    return result


def _sample_color_name(image, points):
    """Closest Paint swatch to the image color under a stroke's midpoint."""
    height, width = image.shape[:2]
    x, y = points[len(points) // 2]
    x = int(min(max(x, 0), width - 1))
    y = int(min(max(y, 0), height - 1))
    pixel = image[y:y + 1, x:x + 1]
    lab = cv2.cvtColor(pixel, cv2.COLOR_BGR2LAB).reshape(3).astype(np.float32)
    return _PALETTE_NAMES[int(np.argmin(
        np.linalg.norm(_PALETTE_LAB - lab, axis=1)))]


def render_preview(strokes, width, height, max_size=(500, 320)):
    """Render strokes onto a white digital preview using actual Paint palette colors."""
    scale = min(max_size[0] / width, max_size[1] / height, 1.0)
    display_width = max(1, int(width * scale))
    display_height = max(1, int(height * scale))
    canvas = np.full((display_height, display_width, 3), 255, np.uint8)

    for stroke in strokes:
        if len(stroke) == 3:
            stage, points, color_name = stroke
            bgr = PAINT_PALETTE_BY_NAME.get(color_name, (30, 30, 30))
            preview_color = (int(bgr[2]), int(bgr[1]), int(bgr[0]))
        else:
            stage, points = stroke
            preview_color = (30, 30, 30)

        thickness = max(
            1,
            int(round(adaptive_line_width(stage, points, width, height) * scale)),
        )
        preview_points = np.rint(points * scale).astype(np.int32)
        cv2.polylines(
            canvas, [preview_points], False,
            preview_color, thickness, cv2.LINE_AA)

    return Image.fromarray(canvas)
