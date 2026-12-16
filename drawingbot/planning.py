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
    """Order paths greedily by nearest endpoint and compatible direction."""
    paths = sorted(paths, key=len, reverse=True)[:limit]
    if not paths:
        return []
    cleaned = []
    for path in paths:
        path = np.asarray(path, dtype=np.float64)
        if len(path) >= 2:
            keep = np.r_[True, np.linalg.norm(
                np.diff(path, axis=0), axis=1) >= 0.5]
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
        cost_s = ds + 16.0 * dir_cost_s
        cost_e = de + 16.0 * dir_cost_e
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


def _smooth_path(points, iterations=1, strength=0.16):
    points = np.asarray(points, dtype=np.float32)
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


def _add_hand_wobble(points, amplitude=0.12):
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
    noise[1:-1] = 0.25 * noise[:-2] + 0.5 * noise[1:-1] + 0.25 * noise[2:]
    result = points.copy()
    for i in range(1, n - 1):
        nrm = normals[i - 1] if i - 1 < len(normals) else normals[-1]
        if i < len(normals):
            nrm = 0.5 * nrm + 0.5 * normals[i]
        result[i] += nrm * noise[i]
    return result


def _contour_paths(edges, min_len, eps, wobble=0.10, smooth_iters=1):
    contours, _ = cv2.findContours(
        edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    result = []
    for contour in contours:
        if len(contour) >= min_len:
            approx = cv2.approxPolyDP(
                contour, max(0.45, eps), False).reshape(-1, 2)
            if len(approx) >= 2:
                smoothed = _smooth_path(
                    approx, iterations=smooth_iters, strength=0.15)
                if len(smoothed) >= 5 and wobble > 0:
                    smoothed = _add_hand_wobble(smoothed, amplitude=wobble)
                length = np.sum(np.linalg.norm(
                    np.diff(smoothed, axis=0), axis=1))
                if length >= 3.5:
                    result.append(smoothed)
    return _order_paths(result)


def _adaptive_canny(gray, sigma=0.33):
    v = float(np.median(gray))
    lower = int(max(12, (1.0 - sigma) * v))
    upper = int(min(255, max(lower + 32, (1.0 + sigma) * v)))
    return lower, upper


def _hatch_mask(mask, angle, spacing, min_seg=4, continuous=True, jitter=0.25):
    """Generate angled fill/hatching strokes inside a boolean 2D mask."""
    height, width = mask.shape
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
        local_angle = radians + (random.uniform(-0.02, 0.02) if jitter else 0.0)
        local_dir = np.array([math.cos(local_angle), math.sin(local_angle)])
        points = centre + normal * offset + ts[:, None] * local_dir
        xi = points[:, 0].round().astype(int)
        yi = points[:, 1].round().astype(int)
        inside = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
        active = np.zeros(len(ts), np.int8)
        active[inside] = mask[yi[inside], xi[inside]]
        indices = np.flatnonzero(np.diff(np.concatenate(([0], active, [0]))))

        for start, end in zip(indices[::2], indices[1::2]):
            if end - start < min_seg:
                continue
            if continuous:
                segment = points[[start, end - 1]].copy()
                if jitter:
                    segment += normal * random.uniform(-jitter, jitter)
                strokes.append(segment[::-1] if flip else segment)
            else:
                current = start
                while current < end:
                    next_pt = min(end, current + random.randint(18, 42))
                    if next_pt - current >= min_seg:
                        segment = points[[current, next_pt - 1]].copy()
                        if jitter:
                            segment += normal * random.uniform(-jitter, jitter)
                        strokes.append(segment[::-1] if flip else segment)
                    if next_pt >= end:
                        break
                    current = next_pt - random.randint(1, 3)

        flip = not flip
        offset += spacing * (random.uniform(0.88, 1.12) if jitter else 1.0)
    return strokes


def _hatch(gray, angle, spacing, threshold):
    mask = (gray < threshold).astype(np.int8)
    return _hatch_mask(
        mask, angle, spacing, min_seg=4, continuous=False, jitter=0.35)


def _hair_strokes(gray, threshold, step):
    """Trace smooth directional flow lines along image edge tangents."""
    blurred = np.float32(cv2.GaussianBlur(gray, (0, 0), 1.6))
    gx = cv2.GaussianBlur(cv2.Sobel(blurred, cv2.CV_32F, 1, 0), (0, 0), 3.0)
    gy = cv2.GaussianBlur(cv2.Sobel(blurred, cv2.CV_32F, 0, 1), (0, 0), 3.0)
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
            for _ in range(random.randint(4, 7)):
                xi = int(min(max(px, 0), width - 1))
                yi = int(min(max(py, 0), height - 1))
                if gray[yi, xi] > threshold + 25 or mag[yi, xi] < 4.0:
                    break
                angle = math.atan2(gy[yi, xi], gx[yi, xi]) + math.pi / 2
                angle += random.uniform(-0.12, 0.12)
                step_len = random.uniform(2.5, 3.5)
                px = min(max(px + step_len * math.cos(angle), 0), width - 1)
                py = min(max(py + step_len * math.sin(angle), 0), height - 1)
                points.append((px, py))
            if len(points) >= 2:
                result.append(np.array(points, dtype=np.float64))
    random.shuffle(result)
    return result


def _load_rgb_image(path, max_dimension):
    """Load image honoring EXIF orientation and flattening alpha on white."""
    try:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source)
            image.thumbnail(
                (max_dimension, max_dimension), Image.Resampling.LANCZOS)
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, "white")
            background.alpha_composite(rgba)
            rgb = np.asarray(background.convert("RGB"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not open image: {exc}") from exc

    height, width = rgb.shape[:2]
    if width < 4 or height < 4:
        raise ValueError("The selected image is too small to draw.")
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _match_paint_color(lab_color):
    """Find best primary MS Paint swatch and optional optical-blend secondary swatch.

    Returns (primary_name, secondary_name_or_None, blend_ratio).
    """
    diffs = np.linalg.norm(_PALETTE_LAB - lab_color, axis=1)
    primary_idx = int(np.argmin(diffs))
    primary_dist = float(diffs[primary_idx])
    primary_name = _PALETTE_NAMES[primary_idx]

    # If the closest Paint swatch is already very accurate, no blending needed
    if primary_dist <= 13.0:
        return primary_name, None, 0.0

    # Find a secondary swatch that optically blends toward the true LAB color
    p1 = _PALETTE_LAB[primary_idx]
    best_err = primary_dist
    best_idx = None
    best_alpha = 0.0
    for idx in range(len(_PALETTE_LAB)):
        if idx == primary_idx:
            continue
        # Avoid mixing pure white over dark colors unless needed for soft tint
        p2 = _PALETTE_LAB[idx]
        for alpha in (0.22, 0.34, 0.45):
            blended = (1.0 - alpha) * p1 + alpha * p2
            err = float(np.linalg.norm(blended - lab_color))
            if err < best_err - 2.0:
                best_err = err
                best_idx = idx
                best_alpha = alpha

    if best_idx is not None:
        return primary_name, _PALETTE_NAMES[best_idx], best_alpha
    return primary_name, None, 0.0


def _plan_color_layers(bgr_image, spacing_factor, max_colors):
    """Segment the image into clean perceptual LAB regions and generate color strokes.

    Returns (underpainting_strokes, blend_strokes) where each element is
    (points, color_name).
    """
    height, width = bgr_image.shape[:2]
    smooth_bgr = cv2.bilateralFilter(bgr_image, 9, 55, 55)
    hsv = cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = np.clip(
        hsv[:, :, 1].astype(np.float32) * 1.2, 0, 255).astype(np.uint8)
    smooth_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    lab = cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2LAB)

    data = lab.reshape((-1, 3)).astype(np.float32)
    k = min(max_colors, len(data))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1.0)
    _, labels, centers = cv2.kmeans(
        data, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    label_map = labels.reshape((height, width))

    # Sort clusters from lightest (background / sky) to darkest (foreground accents)
    cluster_order = sorted(
        range(k), key=lambda idx: float(centers[idx][0]), reverse=True)

    # Group strokes by color name while keeping light-to-dark painter's order
    base_by_color = {}
    blend_by_color = {}
    min_area = max(16, int((width * height) * 0.0001))
    fill_spacing = max(2.0, 3.0 * spacing_factor)

    for cluster_idx in cluster_order:
        center_lab = centers[cluster_idx]
        l_val, a_val, b_val = center_lab
        chroma = math.hypot(float(a_val) - 128.0, float(b_val) - 128.0)
        # Skip near-white background since the Paint canvas is already white
        if l_val > 243.0 and chroma < 12.0:
            continue

        mask = (label_map == cluster_idx).astype(np.uint8) * 255
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
        if cv2.countNonZero(mask) < min_area:
            continue

        primary_name, secondary_name, alpha = _match_paint_color(center_lab)
        if primary_name == "White" and secondary_name is None:
            continue

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_mask = np.zeros_like(mask)
        region_outlines = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            cv2.drawContours(valid_mask, [cnt], -1, 255, thickness=-1)
            approx = cv2.approxPolyDP(cnt, 1.2, True).reshape(-1, 2)
            if len(approx) >= 3:
                closed = np.vstack([approx, approx[0:1]]).astype(np.float64)
                region_outlines.append(closed)

        if cv2.countNonZero(valid_mask) < min_area:
            continue

        bool_mask = (valid_mask > 0).astype(np.int8)

        if primary_name != "White":
            angle = 45 if (cluster_idx % 2 == 0) else 135
            dark_fill = primary_name == "Black"
            fill_angles = (angle, angle + 90) if dark_fill else (angle,)
            fills = []
            for fill_angle in fill_angles:
                fills.extend(_hatch_mask(
                    bool_mask, fill_angle,
                    fill_spacing * (0.68 if dark_fill else 1.0),
                    min_seg=4, continuous=True,
                    jitter=0.08 if dark_fill else 0.15,
                ))
            bucket = base_by_color.setdefault(primary_name, [])
            bucket.extend(_order_paths(region_outlines + fills, limit=2000))

        # Optical blending pass in secondary color
        if secondary_name and secondary_name != "White" and alpha > 0.1:
            blend_sp = fill_spacing / max(alpha, 0.2)
            blend_angle = 135 if (cluster_idx % 2 == 0) else 45
            blend_fills = _hatch_mask(
                bool_mask, blend_angle, blend_sp,
                min_seg=4, continuous=True, jitter=0.25,
            )
            if blend_fills:
                bucket = blend_by_color.setdefault(secondary_name, [])
                bucket.extend(_order_paths(blend_fills, limit=1500))

    # Flatten grouped by swatch color (ordered by palette brightness)
    lightness_rank = {
        name: float(_PALETTE_LAB[i][0])
        for i, name in enumerate(_PALETTE_NAMES)
    }

    underpainting = []
    for color_name in sorted(
            base_by_color, key=lambda n: lightness_rank.get(n, 0), reverse=True):
        for pts in base_by_color[color_name]:
            underpainting.append((pts, color_name))

    shading = []
    for color_name in sorted(
            blend_by_color, key=lambda n: lightness_rank.get(n, 0), reverse=True):
        for pts in blend_by_color[color_name]:
            shading.append((pts, color_name))

    return underpainting, shading


def _saliency_detail_mask(gray, detect_fallback=True):
    """Detect faces or high-contrast focal regions for crisp fine detailing."""
    height, width = gray.shape
    mask = np.zeros_like(gray)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if not cascade.empty():
        faces = cascade.detectMultiScale(
            gray, 1.08, 4,
            minSize=(max(24, width // 10), max(24, height // 10)))
        if len(faces):
            for fx, fy, fw, fh in faces:
                pad_x, pad_y = int(fw * 0.14), int(fh * 0.16)
                y1, y2 = max(0, fy - pad_y), min(height, fy + fh + pad_y)
                x1, x2 = max(0, fx - pad_x), min(width, fx + fw + pad_x)
                mask[y1:y2, x1:x2] = 255
            return mask

    if not detect_fallback:
        return mask

    # General fallback: focus on highest-edge-density subject region
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    energy = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), max(width, height) * 0.04)
    thresh = float(np.percentile(energy, 55))
    mask[energy >= thresh] = 255
    return mask


def plan_drawing(path, style, quality):
    """Plan ordered strokes for the requested style and quality.

    Each stroke is a 3-tuple: (stage_index, Nx2_points, color_name).
    """
    max_dimension, spacing_factor, max_colors = QUALITY[quality]
    bgr = _load_rgb_image(path, max_dimension)
    height, width = bgr.shape[:2]

    # Bilateral filter keeps edges crisp while smoothing skin/background noise
    clean_bgr = cv2.bilateralFilter(bgr, 7, 45, 45)
    raw_gray = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(raw_gray)
    soft = cv2.GaussianBlur(gray, (0, 0), 1.0)
    enabled_stages = STYLES[style]
    is_color_painting = style == "Color Painting"
    is_pencil_portrait = style == "Realistic Pencil Portrait"

    plan = {}

    # Stage 0 & 1: Color layers
    if is_color_painting:
        underpaint, color_shade = _plan_color_layers(
            bgr, spacing_factor, max_colors)
        plan[0] = underpaint
        plan[1] = color_shade
    else:
        plan[0] = []
        plan[1] = []

    # Stage 2: Composition contours (broad structural lines)
    low, high = _adaptive_canny(gray, sigma=0.30)
    comp_edges = cv2.morphologyEx(
        cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 3.2), low, high),
        cv2.MORPH_CLOSE,
        np.ones((3, 3), dtype=np.uint8),
    )
    plan[2] = [
        (p, "Black")
        for p in _contour_paths(
            comp_edges,
            18 if is_pencil_portrait else 32,
            1.0 if is_pencil_portrait else 2.0,
            wobble=0.04 if is_pencil_portrait else 0.06,
            smooth_iters=1,
        )
    ]

    # Stage 3: Medium outlines (skip edges already drawn in Stage 2)
    low2, high2 = _adaptive_canny(soft, sigma=0.28)
    fine_edges = cv2.Canny(soft, max(18, low2), high2)
    dilated_comp = cv2.dilate(comp_edges, np.ones((5, 5), dtype=np.uint8))
    unique_edges = cv2.bitwise_and(fine_edges, cv2.bitwise_not(dilated_comp))
    plan[3] = [
        (p, "Black")
        for p in _contour_paths(
            unique_edges,
            8 if is_pencil_portrait else 14,
            0.7 if is_pencil_portrait else 1.0,
            wobble=0.04 if is_pencil_portrait else 0.08,
            smooth_iters=1,
        )
    ]

    # Stage 4: Facial & focal high-precision details (zero wobble for accuracy)
    focal_mask = _saliency_detail_mask(
        gray, detect_fallback=not is_color_painting)
    focal_edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 25, 80)
    focal_paths = _contour_paths(
        cv2.bitwise_and(focal_edges, focal_mask),
        6, 0.55, wobble=0.0, smooth_iters=1,
    )
    # Also fill very dark focal features (pupils, eyelashes, deep shadows in focal area)
    dark_focal = ((raw_gray < 42) & (focal_mask > 0)).astype(np.int8)
    dark_focal_fills = _hatch_mask(
        dark_focal, 45, max(2.2, 2.6 * spacing_factor),
        min_seg=3, continuous=True, jitter=0.0,
    )
    plan[4] = [(p, "Black") for p in focal_paths + _order_paths(dark_focal_fills, 800)]

    # Stage 5: Hair & texture flow
    plan[5] = [
        (p, "Black")
        for p in _hair_strokes(gray, 108, max(5, int(6.0 * spacing_factor)))
    ]

    # Stage 6 & 7: Graphite tonal shading
    smooth_luma = cv2.bilateralFilter(raw_gray, 9, 60, 60)
    plan[6] = [
        (p, "Gray")
        for p in (
            _hatch(smooth_luma, 45, 7.6 * spacing_factor, 195)
            + _hatch(smooth_luma, 135, 9.6 * spacing_factor, 155)
        )
    ]
    plan[7] = [
        (p, "Black")
        for p in (
            _hatch(smooth_luma, 135, 5.8 * spacing_factor, 110)
            + _hatch(smooth_luma, 20, 5.0 * spacing_factor, 62)
        )
    ]

    # Stage 8: Final crisp high-contrast accents
    accent_edges = cv2.Canny(gray, 75, 165)
    plan[8] = [
        (p, "Black")
        for p in _contour_paths(accent_edges, 14, 0.9, wobble=0.06, smooth_iters=1)
    ]

    # Assemble in exact style stage order
    strokes = []
    for stage in enabled_stages:
        for points, color_name in plan.get(stage, []):
            if len(points) >= 2:
                strokes.append((stage, points, color_name))

    return strokes, (width, height)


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
