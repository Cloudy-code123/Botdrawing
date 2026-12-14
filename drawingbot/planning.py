"""Image analysis and stroke-preview generation."""

import math
import random

import cv2
import numpy as np
from PIL import Image

from .config import (
    AUTO_LINE_WIDTHS,
    LINE_WIDTH_RANGES,
    QUALITY,
    STYLES,
)


def adaptive_line_width(stage, points, image_width, image_height):
    """Estimate a Paint brush size from the stroke length and drawing stage."""
    if points is None or len(points) < 2:
        return AUTO_LINE_WIDTHS[stage]

    points = np.asarray(points, dtype=np.float32)
    segments = np.diff(points, axis=0)
    segment_lengths = np.linalg.norm(segments, axis=1)
    path_length = float(np.sum(segment_lengths))
    if path_length <= 0:
        return AUTO_LINE_WIDTHS[stage]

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

    minimum, maximum = LINE_WIDTH_RANGES[stage]
    width = min(maximum, max(
        minimum, AUTO_LINE_WIDTHS[stage] + adjustment))
    return width


def _path_direction(path):
    """Average direction vector of a path (for better ordering)."""
    if len(path) < 2:
        return np.array([1.0, 0.0])
    vec = path[-1] - path[0]
    norm = np.linalg.norm(vec)
    if norm < 1e-6:
        return np.array([1.0, 0.0])
    return vec / norm


def _order_paths(paths, limit=4000):
    """Order paths for fewer long jumps and more continuous flow."""
    paths = sorted(paths, key=len, reverse=True)[:limit]
    if not paths:
        return []
    cleaned = []
    for path in paths:
        path = np.asarray(path, dtype=np.float64)
        if len(path) >= 2:
            keep = np.r_[True, np.linalg.norm(
                np.diff(path, axis=0), axis=1) >= 0.6]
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
        # Prefer continuing in a similar direction (pen-lift cost)
        dir_cost_s = 1.0 - np.clip(np.sum(dirs * cur_dir, axis=1), -1, 1)
        dir_cost_e = 1.0 - np.clip(np.sum(-dirs * cur_dir, axis=1), -1, 1)
        cost_s = ds + 18.0 * dir_cost_s
        cost_e = de + 18.0 * dir_cost_e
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


def _smooth_path(points, iterations=2, strength=0.25):
    """Gentle Chaikin-style smoothing that preserves overall shape."""
    points = np.asarray(points, dtype=np.float32)
    if len(points) < 3:
        return points.astype(np.float64)

    # Light simplification first to remove pure noise
    points = cv2.approxPolyDP(
        points.reshape(-1, 1, 2), 0.55, False
    ).reshape(-1, 2)
    if len(points) < 3:
        return points.astype(np.float64)

    for _ in range(iterations):
        if len(points) < 3:
            break
        smoothed = [points[0]]
        for start, end in zip(points[:-1], points[1:]):
            # Weighted toward the endpoints so detail is not lost
            smoothed.append(start * (1 - strength) + end * strength)
            smoothed.append(start * strength + end * (1 - strength))
        smoothed.append(points[-1])
        points = np.asarray(smoothed, dtype=np.float32)
    return points.astype(np.float64)


def _add_hand_wobble(points, amplitude=0.35):
    """Add subtle human-like micro-wobble along the path."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 3 or amplitude <= 0:
        return points

    segments = np.diff(points, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    # Perpendicular unit vectors
    normals = np.zeros_like(segments)
    for i, (dx, dy) in enumerate(segments):
        length = lengths[i]
        if length > 1e-6:
            normals[i] = (-dy / length, dx / length)

    # Smooth random offsets so wobble is continuous, not pure noise
    n = len(points)
    noise = np.zeros(n)
    noise[1:-1] = np.random.normal(0, amplitude, n - 2)
    # Light blur of the noise itself
    for _ in range(2):
        noise[1:-1] = 0.25 * noise[:-2] + 0.5 * noise[1:-1] + 0.25 * noise[2:]

    result = points.copy()
    for i in range(1, n - 1):
        # Blend normals of neighboring segments
        nrm = normals[i - 1] if i - 1 < len(normals) else normals[-1]
        if i < len(normals):
            nrm = 0.5 * nrm + 0.5 * normals[i]
        result[i] += nrm * noise[i]
    return result


def _contour_paths(edges, min_len, eps):
    contours, _ = cv2.findContours(
        edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    result = []
    for contour in contours:
        if len(contour) >= min_len:
            # Milder approximation keeps more accurate shape
            approx = cv2.approxPolyDP(
                contour, max(0.8, eps * 0.65), False).reshape(-1, 2)
            if len(approx) >= 2:
                smoothed = _smooth_path(approx, iterations=2, strength=0.22)
                # Small hand wobble only on longer strokes
                if len(smoothed) >= 6:
                    smoothed = _add_hand_wobble(smoothed, amplitude=0.28)
                result.append(smoothed)
    return _order_paths(result)


def _hatch(gray, angle, spacing, threshold):
    """Organic hatching with slight length and angle variation."""
    height, width = gray.shape
    radians = math.radians(angle)
    direction = np.array([math.cos(radians), math.sin(radians)])
    normal = np.array([-direction[1], direction[0]])
    diagonal = int(math.hypot(height, width))
    ts = np.arange(-diagonal / 2, diagonal / 2, 1.0)
    centre = np.array([width / 2, height / 2])
    strokes, offset, flip = [], -diagonal / 2, False
    while offset < diagonal / 2:
        # Slight angle jitter per hatch line
        local_angle = radians + random.uniform(-0.04, 0.04)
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
                # More varied segment lengths (human-like)
                next_point = min(end, current + random.randint(14, 48))
                if next_point - current >= 4:
                    segment = points[[current, next_point - 1]].copy()
                    # Tiny perpendicular wobble so lines are not perfectly straight
                    mid = 0.5 * (segment[0] + segment[1])
                    wobble = normal * random.uniform(-0.6, 0.6)
                    segment[0] = segment[0] * 0.97 + mid * 0.03 + wobble * 0.3
                    segment[1] = segment[1] * 0.97 + mid * 0.03 - wobble * 0.3
                    strokes.append(segment[::-1] if flip else segment)
                if next_point >= end:
                    break
                current = next_point - random.randint(1, 3)
        flip = not flip
        offset += spacing * random.uniform(0.75, 1.25)
    return strokes


def _hair_strokes(gray, threshold, step):
    """Flow-field guided short strokes for hair / texture."""
    blurred = np.float32(cv2.GaussianBlur(gray, (0, 0), 2))
    gx = cv2.GaussianBlur(
        cv2.Sobel(blurred, cv2.CV_32F, 1, 0), (0, 0), 4)
    gy = cv2.GaussianBlur(
        cv2.Sobel(blurred, cv2.CV_32F, 0, 1), (0, 0), 4)
    height, width = gray.shape
    result = []
    for y in range(0, height, step):
        for x in range(0, width, step):
            if gray[y, x] >= threshold:
                continue
            px = x + random.uniform(-1, 1) * step / 2
            py = y + random.uniform(-1, 1) * step / 2
            points = [(px, py)]
            length = random.randint(4, 8)
            for _ in range(length):
                xi = int(min(max(px, 0), width - 1))
                yi = int(min(max(py, 0), height - 1))
                angle = math.atan2(gy[yi, xi], gx[yi, xi]) + math.pi / 2
                # Slight random walk so strokes are not rigid
                angle += random.uniform(-0.25, 0.25)
                step_len = random.uniform(2.2, 3.8)
                px += step_len * math.cos(angle)
                py += step_len * math.sin(angle)
                points.append((px, py))
            arr = np.array(points, dtype=np.float64)
            if len(arr) >= 3:
                arr = _add_hand_wobble(arr, amplitude=0.4)
            result.append(arr)
    random.shuffle(result)
    return result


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
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    height, width = gray.shape
    soft = cv2.GaussianBlur(gray, (0, 0), 1.2)
    enabled_stages = STYLES[style]
    plan = {}

    # Stronger, cleaner composition edges
    clean_edges = cv2.morphologyEx(
        cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 5.5), 18, 50),
        cv2.MORPH_CLOSE,
        np.ones((3, 3), dtype=np.uint8),
    )
    plan[0] = _contour_paths(clean_edges, 48, 4.2)
    plan[1] = _contour_paths(cv2.Canny(soft, 45, 120), 20, 1.7)

    face_edges = []
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(
        gray, 1.1, 5, minSize=(width // 8, height // 8))
    if len(faces):
        mask = np.zeros_like(gray)
        for (face_x, face_y, face_width, face_height) in faces:
            # Slightly expand face region for better detail capture
            pad_x = int(face_width * 0.08)
            pad_y = int(face_height * 0.08)
            y1 = max(0, face_y - pad_y)
            y2 = min(height, face_y + face_height + pad_y)
            x1 = max(0, face_x - pad_x)
            x2 = min(width, face_x + face_width + pad_x)
            mask[y1:y2, x1:x2] = 255
        fine = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 30, 90)
        face_edges = _contour_paths(cv2.bitwise_and(fine, mask), 7, 0.9)
    plan[2] = face_edges

    plan[3] = _hair_strokes(
        gray, 105, max(5, int(6.5 * spacing_factor)))
    plan[4] = (
        _hatch(soft, 45, 8.5 * spacing_factor, 195)
        + _hatch(soft, 135, 10.5 * spacing_factor, 155)
    )
    plan[5] = (
        _hatch(soft, 135, 6.5 * spacing_factor, 115)
        + _hatch(soft, 20, 5.8 * spacing_factor, 65)
    )
    plan[6] = _contour_paths(cv2.Canny(gray, 85, 180), 20, 1.3)

    strokes = [
        (stage, points)
        for stage in range(7)
        if stage in enabled_stages
        for points in plan.get(stage, [])
        if len(points) >= 2
    ]
    return strokes, (width, height)


def render_preview(strokes, width, height, max_size=(500, 320)):
    scale = min(max_size[0] / width, max_size[1] / height, 1.0)
    display_width = max(1, int(width * scale))
    display_height = max(1, int(height * scale))
    canvas = np.full((display_height, display_width, 3), 255, np.uint8)
    for stroke in strokes:
        stage, points = stroke
        thickness = max(
            1,
            int(round(adaptive_line_width(
                stage, points, width, height) * scale)),
        )
        preview_points = np.rint(points * scale).astype(np.int32)
        cv2.polylines(
            canvas, [preview_points], False,
            (40, 40, 40), thickness, cv2.LINE_AA)
    return Image.fromarray(canvas)
