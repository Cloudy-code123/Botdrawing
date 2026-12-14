"""Image analysis and stroke-preview generation."""

import math
import random

import cv2
import numpy as np
from PIL import Image

from .config import (
    AUTO_LINE_WIDTHS,
    COLOR_PALETTE_SIZE,
    LINE_WIDTH_RANGES,
    QUALITY,
    STYLES,
)


def adaptive_line_width(stage, points, image_width, image_height):
    """Estimate a Paint brush size from the stroke length and drawing stage."""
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

    if (normalized_length < 0.018
            or normalized_segment < 0.002
            or complexity < 1.08):
        adjustment = -1
    elif (normalized_length > 0.12
            or normalized_segment > 0.018
            or complexity > 2.5):
        adjustment = 1
    else:
        adjustment = 0

    minimum, maximum = LINE_WIDTH_RANGES.get(stage, (1, 3))
    width = min(maximum, max(
        minimum, AUTO_LINE_WIDTHS.get(stage, 1) + adjustment))
    return width


def _path_direction(path):
    if len(path) < 2:
        return np.array([1.0, 0.0])
    vec = path[-1] - path[0]
    norm = np.linalg.norm(vec)
    if norm < 1e-6:
        return np.array([1.0, 0.0])
    return vec / norm


def _order_paths(paths, limit=4000):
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
        cost_s = ds + 20.0 * dir_cost_s
        cost_e = de + 20.0 * dir_cost_e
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
    points = np.asarray(points, dtype=np.float32)
    if len(points) < 3:
        return points.astype(np.float64)
    points = cv2.approxPolyDP(
        points.reshape(-1, 1, 2), 0.45, False).reshape(-1, 2)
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
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 3 or amplitude <= 0:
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
                if len(smoothed) >= 2:
                    length = np.sum(np.linalg.norm(
                        np.diff(smoothed, axis=0), axis=1))
                    if length >= 4.0:
                        result.append(smoothed)
    return _order_paths(result)


def _adaptive_canny(gray, sigma=0.33):
    v = float(np.median(gray))
    lower = int(max(0, (1.0 - sigma) * v))
    upper = int(min(255, (1.0 + sigma) * v))
    lower = max(12, lower)
    upper = max(lower + 30, upper)
    return lower, upper


def _hatch(gray, angle, spacing, threshold):
    height, width = gray.shape
    radians = math.radians(angle)
    direction = np.array([math.cos(radians), math.sin(radians)])
    normal = np.array([-direction[1], direction[0]])
    diagonal = int(math.hypot(height, width))
    ts = np.arange(-diagonal / 2, diagonal / 2, 1.0)
    centre = np.array([width / 2, height / 2])
    strokes, offset, flip = [], -diagonal / 2, False
    while offset < diagonal / 2:
        local_angle = radians + random.uniform(-0.035, 0.035)
        local_dir = np.array([math.cos(local_angle), math.sin(local_angle)])
        points = centre + normal * offset + ts[:, None] * local_dir
        xi = points[:, 0].round().astype(int)
        yi = points[:, 1].round().astype(int)
        inside = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
        dark = np.zeros(len(ts), np.int8)
        dark[inside] = gray[yi[inside], xi[inside]] < threshold
        indices = np.flatnonzero(
            np.diff(np.concatenate(([0], dark, [0]))))
        for start, end in zip(indices[::2], indices[1::2]):
            current = start
            while current < end:
                next_point = min(end, current + random.randint(16, 44))
                if next_point - current >= 4:
                    segment = points[[current, next_point - 1]].copy()
                    mid = 0.5 * (segment[0] + segment[1])
                    wobble = normal * random.uniform(-0.45, 0.45)
                    segment[0] = segment[0] * 0.98 + mid * 0.02 + wobble * 0.25
                    segment[1] = segment[1] * 0.98 + mid * 0.02 - wobble * 0.25
                    strokes.append(segment[::-1] if flip else segment)
                if next_point >= end:
                    break
                current = next_point - random.randint(1, 3)
        flip = not flip
        offset += spacing * random.uniform(0.78, 1.22)
    return strokes


def _hair_strokes(gray, threshold, step):
    blurred = np.float32(cv2.GaussianBlur(gray, (0, 0), 1.8))
    gx = cv2.GaussianBlur(cv2.Sobel(blurred, cv2.CV_32F, 1, 0), (0, 0), 3.5)
    gy = cv2.GaussianBlur(cv2.Sobel(blurred, cv2.CV_32F, 0, 1), (0, 0), 3.5)
    height, width = gray.shape
    result = []
    for y in range(0, height, step):
        for x in range(0, width, step):
            if gray[y, x] >= threshold:
                continue
            px = x + random.uniform(-1, 1) * step / 2
            py = y + random.uniform(-1, 1) * step / 2
            points = [(px, py)]
            length = random.randint(4, 7)
            for _ in range(length):
                xi = int(min(max(px, 0), width - 1))
                yi = int(min(max(py, 0), height - 1))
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


def _quantize_colors(bgr, k=COLOR_PALETTE_SIZE):
    """Reduce image to a small palette for color drawing."""
    data = bgr.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(
        data, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    centers = np.uint8(centers)
    quantized = centers[labels.flatten()].reshape(bgr.shape)
    return quantized, centers


def _color_region_strokes(quantized, palette, min_area=80):
    """Create fill-like strokes for each major color region."""
    strokes = []
    h, w = quantized.shape[:2]
    for color in palette:
        # Mask for this color
        diff = np.abs(quantized.astype(np.int16) - color.astype(np.int16))
        mask = (diff.sum(axis=2) < 30).astype(np.uint8) * 255
        if cv2.countNonZero(mask) < min_area:
            continue
        # Find contours of the color region
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            # Outline of the region
            approx = cv2.approxPolyDP(cnt, 1.5, True).reshape(-1, 2)
            if len(approx) >= 3:
                smoothed = _smooth_path(approx.astype(np.float32), 1, 0.15)
                if len(smoothed) >= 2:
                    # Store as (points, color_bgr)
                    strokes.append((smoothed, tuple(int(c) for c in color)))
            # Simple internal hatch for larger regions
            if area > 400:
                x, y, bw, bh = cv2.boundingRect(cnt)
                step = max(6, int(min(bw, bh) * 0.08))
                for yy in range(y, y + bh, step):
                    row = []
                    for xx in range(x, x + bw, 2):
                        if 0 <= yy < h and 0 <= xx < w and mask[yy, xx]:
                            row.append([xx, yy])
                    if len(row) >= 4:
                        pts = np.array(row, dtype=np.float64)
                        strokes.append((pts, tuple(int(c) for c in color)))
    return strokes


def plan_drawing(path, style, quality):
    """Return the planned strokes and the analysis image dimensions.

    Each stroke is (stage, points) or (stage, points, color_bgr) for color mode.
    """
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
    plan = {}
    is_color = "Color" in style
    is_anime = "Anime" in style or "Illustration" in style

    low, high = _adaptive_canny(gray, sigma=0.30)
    clean_edges = cv2.morphologyEx(
        cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 4.5), low, high),
        cv2.MORPH_CLOSE,
        np.ones((3, 3), dtype=np.uint8),
    )
    plan[0] = _contour_paths(clean_edges, 42, 3.6, wobble=0.18)

    low2, high2 = _adaptive_canny(soft, sigma=0.28)
    plan[1] = _contour_paths(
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
            pad_x, pad_y = int(fw * 0.12), int(fh * 0.14)
            y1, y2 = max(0, fy - pad_y), min(height, fy + fh + pad_y)
            x1, x2 = max(0, fx - pad_x), min(width, fx + fw + pad_x)
            mask[y1:y2, x1:x2] = 255
    else:
        y1, y2 = int(height * 0.12), int(height * 0.62)
        x1, x2 = int(width * 0.18), int(width * 0.82)
        mask[y1:y2, x1:x2] = 255
    fine = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 25, 80)
    plan[2] = _contour_paths(
        cv2.bitwise_and(fine, mask), 6, 0.75, wobble=0.15)

    plan[3] = _hair_strokes(
        gray, 110 if is_anime else 105,
        max(6 if is_anime else 5, int((7 if is_anime else 6.2) * spacing_factor)))

    if is_anime:
        plan[4] = _hatch(soft, 45, 11 * spacing_factor, 190)
        plan[5] = _hatch(soft, 135, 9 * spacing_factor, 100)
    else:
        plan[4] = (
            _hatch(soft, 45, 8.2 * spacing_factor, 195)
            + _hatch(soft, 135, 10.2 * spacing_factor, 155)
        )
        plan[5] = (
            _hatch(soft, 135, 6.3 * spacing_factor, 115)
            + _hatch(soft, 20, 5.6 * spacing_factor, 65)
        )

    plan[6] = _contour_paths(
        cv2.Canny(gray, 70, 160), 14, 1.1, wobble=0.16)

    # Color fills stage
    color_strokes = []
    if is_color and 7 in enabled_stages:
        quantized, palette = _quantize_colors(image, k=COLOR_PALETTE_SIZE)
        color_strokes = _color_region_strokes(quantized, palette)

    strokes = []
    for stage in range(7):
        if stage not in enabled_stages:
            continue
        for points in plan.get(stage, []):
            if len(points) >= 2:
                strokes.append((stage, points))  # black / default

    if is_color:
        for points, color in color_strokes:
            if len(points) >= 2:
                strokes.append((7, points, color))

    return strokes, (width, height)


def render_preview(strokes, width, height, max_size=(500, 320)):
    scale = min(max_size[0] / width, max_size[1] / height, 1.0)
    display_width = max(1, int(width * scale))
    display_height = max(1, int(height * scale))
    canvas = np.full((display_height, display_width, 3), 255, np.uint8)
    for stroke in strokes:
        if len(stroke) == 3:
            stage, points, color = stroke
            # BGR -> RGB for preview
            preview_color = (int(color[2]), int(color[1]), int(color[0]))
        else:
            stage, points = stroke
            preview_color = (40, 40, 40)
        thickness = max(
            1,
            int(round(adaptive_line_width(
                stage, points, width, height) * scale)),
        )
        preview_points = np.rint(points * scale).astype(np.int32)
        cv2.polylines(
            canvas, [preview_points], False,
            preview_color, thickness, cv2.LINE_AA)
    return Image.fromarray(canvas)
