"""Image analysis, perceptual color matching, and stroke-preview generation."""

import math
import random
import zlib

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
        normalized_length < 0.055
        or normalized_segment < 0.005
        or complexity > 1.45
        or mean_turn > math.radians(14)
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


def _resample_polyline(points, step):
    """Evenly sample a polyline so short corners are not simplified away."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        return points
    deltas = np.diff(points, axis=0)
    lengths = np.linalg.norm(deltas, axis=1)
    total = float(lengths.sum())
    if total <= step:
        return points
    distances = np.concatenate(([0.0], np.cumsum(lengths)))
    targets = np.arange(0.0, total, step)
    if targets.size == 0 or total - targets[-1] > 1e-3:
        targets = np.concatenate((targets, [total]))
    sampled = []
    segment = 0
    for target in targets:
        while segment < len(lengths) - 1 and distances[segment + 1] < target:
            segment += 1
        span = lengths[segment]
        alpha = 0.0 if span < 1e-9 else (target - distances[segment]) / span
        alpha = min(max(alpha, 0.0), 1.0)
        sampled.append(points[segment] * (1.0 - alpha) + points[segment + 1] * alpha)
    return np.asarray(sampled, dtype=np.float64)


def _contour_paths(edges, min_len, eps, wobble=0.10, smooth_iters=1,
                   resample_step=None):
    contours, _ = cv2.findContours(
        edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    result = []
    for contour in contours:
        if len(contour) < min_len:
            continue
        raw = contour.reshape(-1, 2)
        if resample_step:
            approx = _resample_polyline(raw, resample_step)
            close_gap = resample_step * 2.2
        else:
            approx = cv2.approxPolyDP(
                contour, max(0.35, eps), False).reshape(-1, 2)
            approx = _resample_polyline(approx, max(1.15, eps))
            close_gap = max(2.4, eps * 2.0)
        if len(approx) >= 3 and np.linalg.norm(approx[0] - approx[-1]) <= close_gap:
            approx = np.vstack([approx, approx[0]])
        if len(approx) < 2:
            continue
        smoothed = _smooth_path(
            approx, iterations=smooth_iters, strength=0.1)
        if len(smoothed) >= 5 and wobble > 0:
            smoothed = _add_hand_wobble(smoothed, amplitude=wobble)
        length = np.sum(np.linalg.norm(np.diff(smoothed, axis=0), axis=1))
        if length >= 2.5:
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


def _hair_strokes(gray, threshold, step, limit_mask=None):
    """Trace directional texture along the structure-tensor tangent field."""
    if limit_mask is not None and cv2.countNonZero(limit_mask) == 0:
        return []

    blurred = np.float32(cv2.GaussianBlur(gray, (0, 0), 1.15))
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), 1.8)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), 1.8)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), 1.8)
    coherence = np.hypot(jxx - jyy, 2.0 * jxy) / (jxx + jyy + 1e-6)
    tangent = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy) + math.pi / 2.0
    magnitude = np.hypot(gx, gy)
    height, width = gray.shape
    step = max(4, int(step))
    result = []

    for y in range(0, height, step):
        row_mask = None if limit_mask is None else limit_mask[y]
        for x in range(0, width, step):
            if row_mask is not None and row_mask[x] == 0:
                continue
            if (gray[y, x] >= threshold or coherence[y, x] < 0.24
                    or magnitude[y, x] < 5.0):
                continue
            px = x + random.uniform(-0.35, 0.35) * step / 3.0
            py = y + random.uniform(-0.35, 0.35) * step / 3.0
            points = [(px, py)]
            for _ in range(random.randint(7, 14)):
                xi = int(min(max(px, 0), width - 1))
                yi = int(min(max(py, 0), height - 1))
                if (gray[yi, xi] > threshold + 18 or coherence[yi, xi] < 0.16
                        or magnitude[yi, xi] < 3.0):
                    break
                if limit_mask is not None and limit_mask[yi, xi] == 0:
                    break
                angle = float(tangent[yi, xi]) + random.uniform(-0.06, 0.06)
                step_len = random.uniform(1.45, 2.25)
                px = min(max(px + step_len * math.cos(angle), 0), width - 1)
                py = min(max(py + step_len * math.sin(angle), 0), height - 1)
                points.append((px, py))
            if len(points) >= 2:
                result.append(np.array(points, dtype=np.float64))
    random.shuffle(result)
    return _order_paths(result, limit=2800)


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


def _match_paint_color(lab_color, primary_name=None):
    """Find a Paint swatch and an optional second swatch that optically mixes closer.

    Returns (primary_name, secondary_name_or_None, blend_ratio).
    """
    if primary_name is None:
        diffs = np.linalg.norm(_PALETTE_LAB - lab_color, axis=1)
        primary_idx = int(np.argmin(diffs))
        primary_dist = float(diffs[primary_idx])
        primary_name = _PALETTE_NAMES[primary_idx]
    else:
        primary_idx = _PALETTE_NAMES.index(primary_name)
        primary_dist = float(np.linalg.norm(_PALETTE_LAB[primary_idx] - lab_color))

    if primary_dist <= 11.0:
        return primary_name, None, 0.0

    primary = _PALETTE_LAB[primary_idx]
    best_err = primary_dist
    best_idx = None
    best_alpha = 0.0
    for idx, swatch in enumerate(_PALETTE_LAB):
        if idx == primary_idx:
            continue
        for alpha in (0.18, 0.28, 0.38, 0.5):
            blended = (1.0 - alpha) * primary + alpha * swatch
            err = float(np.linalg.norm(blended - lab_color))
            if err < best_err - 1.5:
                best_err = err
                best_idx = idx
                best_alpha = alpha

    if best_idx is not None:
        return primary_name, _PALETTE_NAMES[best_idx], best_alpha
    return primary_name, None, 0.0


def _nearest_palette_labels(lab):
    """Assign every pixel to the closest MS Paint swatch in OpenCV LAB."""
    flat = np.ascontiguousarray(lab.reshape(-1, 3), dtype=np.float32)
    labels = np.empty(flat.shape[0], np.int16)
    palette = _PALETTE_LAB
    for start in range(0, flat.shape[0], 50000):
        block = flat[start:start + 50000]
        distance = np.sum((block[:, None, :] - palette[None, :, :]) ** 2, axis=2)
        labels[start:start + 50000] = np.argmin(distance, axis=1).astype(np.int16)
    return labels.reshape(lab.shape[:2])


def _limit_labels(labels, max_colors):
    """Keep the most common drawable swatches. White does not spend a slot."""
    swatch_count = len(_PALETTE_NAMES)
    counts = np.bincount(labels.ravel(), minlength=swatch_count)
    white_idx = _PALETTE_NAMES.index("White")
    ranked = [
        int(idx) for idx in np.argsort(counts)[::-1]
        if counts[idx] > 0 and idx != white_idx
    ]
    keep = ranked[:max_colors]
    keep_set = set(keep)
    keep_set.add(white_idx)
    if all(counts[idx] == 0 or idx in keep_set for idx in range(swatch_count)):
        return labels

    kept_lab = _PALETTE_LAB[keep] if keep else _PALETTE_LAB[[white_idx]]
    kept_ids = keep if keep else [white_idx]
    remap = np.arange(swatch_count, dtype=np.int16)
    for idx in range(swatch_count):
        if counts[idx] == 0 or idx in keep_set:
            continue
        distance = np.sum((_PALETTE_LAB[idx] - kept_lab) ** 2, axis=1)
        remap[idx] = np.int16(kept_ids[int(np.argmin(distance))])
    return remap[labels]


def _cleanup_labels(labels, edge_mask):
    """Majority-filter speckle without pulling colors across strong edges."""
    height, width = labels.shape
    padded = np.pad(labels, 1, mode="edge")
    counts = np.zeros((len(_PALETTE_NAMES), height, width), np.uint8)
    rows = np.arange(height)[:, None]
    cols = np.arange(width)[None, :]
    for dy in range(3):
        for dx in range(3):
            shifted = padded[dy:dy + height, dx:dx + width]
            np.add.at(counts, (shifted, rows, cols), 1)
    cleaned = np.argmax(counts, axis=0).astype(np.int16)
    if edge_mask is not None:
        strong = edge_mask > 0
        cleaned = cleaned.copy()
        cleaned[strong] = labels[strong]
    return cleaned


def _darker_swatch(name):
    """Pick a nearby darker palette color for shading inside a region."""
    source = _PALETTE_LAB[_PALETTE_NAMES.index(name)]
    best_idx = None
    best_score = 1e9
    for idx, swatch in enumerate(_PALETTE_LAB):
        if float(swatch[0]) > float(source[0]) - 12.0:
            continue
        hue_gap = math.hypot(
            float(swatch[1] - source[1]), float(swatch[2] - source[2]))
        darkening = float(source[0] - swatch[0])
        score = hue_gap + max(0.0, darkening - 42.0) * 0.35
        if score < best_score:
            best_score = score
            best_idx = idx
    if best_idx is None or best_score > 78.0:
        return None
    return _PALETTE_NAMES[best_idx]


def _component_mask(mask, min_area, detail_keep):
    """Remove speckle, but retain small components that sit on real edges."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    kept = np.zeros_like(mask)
    tiny = max(4, min_area // 6)
    for idx in range(1, count):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        component = labels == idx
        if area >= min_area:
            kept[component] = 255
        elif area >= tiny and detail_keep is not None:
            if np.count_nonzero(detail_keep[component]) >= max(2, area // 3):
                kept[component] = 255
    return kept


def _mask_outlines(mask, min_area):
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outlines = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area and len(contour) < 18:
            continue
        resampled = _resample_polyline(contour.reshape(-1, 2), 1.55)
        if len(resampled) >= 3:
            outlines.append(np.vstack([resampled, resampled[0:1]]))
    return outlines


def _plan_color_layers(bgr_image, spacing_factor, max_colors):
    """Quantize to Paint's real swatches and hatch each region from light to dark.

    Returns (underpainting, blend_strokes, boundary_edges). Each stroke list
    contains (points, color_name). Boundary edges are a uint8 mask of color
    changes, which preserves small shapes that a global cluster would average away.
    """
    height, width = bgr_image.shape[:2]
    smooth_bgr = cv2.bilateralFilter(bgr_image, 5, 36, 36)
    lab = cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.dilate(
        cv2.Canny(gray, 24, 80), np.ones((3, 3), np.uint8), iterations=1)

    labels = _cleanup_labels(_nearest_palette_labels(lab), edges)
    labels = _cleanup_labels(_limit_labels(labels, max_colors), edges)

    boundary = np.zeros((height, width), np.uint8)
    boundary[:-1, :][labels[:-1, :] != labels[1:, :]] = 255
    boundary[:, :-1][labels[:, :-1] != labels[:, 1:]] = 255

    base_by_color = {}
    blend_by_color = {}
    min_area = max(8, int(width * height * 0.00004))
    fill_floor = 1.55 if spacing_factor < 0.55 else 2.0
    fill_spacing = max(fill_floor, 2.8 * spacing_factor)
    lightness_rank = {
        name: float(_PALETTE_LAB[i][0]) for i, name in enumerate(_PALETTE_NAMES)
    }

    for color_idx, color_name in enumerate(_PALETTE_NAMES):
        if color_name == "White":
            continue
        raw = np.where(labels == color_idx, 255, 0).astype(np.uint8)
        if cv2.countNonZero(raw) < 4:
            continue
        mask = _component_mask(raw, min_area, edges)
        if cv2.countNonZero(mask) < 4:
            continue

        region = mask > 0
        median_lab = np.median(lab[region], axis=0)
        _, secondary_name, alpha = _match_paint_color(
            median_lab, primary_name=color_name)
        outlines = _mask_outlines(mask, min_area)
        bool_mask = region.astype(np.int8)
        lightness = float(np.median(lab[:, :, 0][region]))
        dark_body = lightness < 170.0
        fills = []
        for fill_angle in ((40, 128) if dark_body else (52,)):
            fills.extend(_hatch_mask(
                bool_mask, fill_angle,
                fill_spacing * (0.8 if dark_body else 1.0),
                min_seg=3, continuous=True, jitter=0.04,
            ))
        bucket = base_by_color.setdefault(color_name, [])
        bucket.extend(_order_paths(outlines, limit=900))
        bucket.extend(_order_paths(fills, limit=1800))

        if secondary_name and secondary_name not in (color_name, "White") and alpha > 0.16:
            blend_fills = _hatch_mask(
                bool_mask, 116, fill_spacing / max(alpha, 0.22),
                min_seg=4, continuous=True, jitter=0.08,
            )
            if blend_fills:
                blend_by_color.setdefault(secondary_name, []).extend(
                    _order_paths(blend_fills, limit=1000))

        darker = _darker_swatch(color_name)
        if darker and darker != color_name and int(region.sum()) > 36:
            luma = lab[:, :, 0]
            values = luma[region]
            if float(np.percentile(values, 85) - np.percentile(values, 20)) > 14.0:
                cut = float(np.percentile(values, 30))
                dark_mask = (region & (luma <= cut)).astype(np.int8)
                if int(dark_mask.sum()) >= max(10, min_area // 2):
                    shade = _hatch_mask(
                        dark_mask, 22, fill_spacing * 1.3,
                        min_seg=3, continuous=True, jitter=0.0,
                    )
                    if shade:
                        blend_by_color.setdefault(darker, []).extend(
                            _order_paths(shade, limit=1000))

    def _flatten(grouped):
        strokes = []
        for name in sorted(
                grouped, key=lambda item: lightness_rank.get(item, 0), reverse=True):
            for points in grouped[name]:
                strokes.append((points, name))
        return strokes

    return _flatten(base_by_color), _flatten(blend_by_color), boundary


_CASCADE_CACHE = {}


def _cascade(filename):
    cascade = _CASCADE_CACHE.get(filename)
    if cascade is None:
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + filename)
        _CASCADE_CACHE[filename] = cascade
    return cascade


def _feature_masks(gray):
    """Return (detail_mask, face_mask).

    Faces, profiles, eyes, and smiles are detected on a smaller copy so fine
    features stay local. High local contrast is unioned in, so detail outside
    a face is not discarded.
    """
    height, width = gray.shape
    detect_scale = min(1.0, 760.0 / max(height, width))
    if detect_scale < 1.0:
        small = cv2.resize(
            gray,
            (max(1, int(round(width * detect_scale))),
             max(1, int(round(height * detect_scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = gray
    small_height, small_width = small.shape
    faces = np.zeros_like(small)
    detectors = (
        ("haarcascade_frontalface_default.xml", 1.1, 4, 12, 0.16, False),
        ("haarcascade_profileface.xml", 1.1, 4, 12, 0.14, True),
        ("haarcascade_eye.xml", 1.07, 3, 18, 0.55, False),
        ("haarcascade_smile.xml", 1.15, 6, 14, 0.3, False),
    )
    for filename, scale, neighbors, min_div, pad, also_flip in detectors:
        cascade = _cascade(filename)
        if cascade.empty():
            continue
        views = (small, cv2.flip(small, 1)) if also_flip else (small,)
        min_size = (
            max(8, small_width // min_div), max(8, small_height // min_div))
        for view_index, view in enumerate(views):
            rects = cascade.detectMultiScale(
                view, scale, neighbors, minSize=min_size)
            for x, y, rect_w, rect_h in rects:
                if view_index == 1:
                    x = small_width - (x + rect_w)
                pad_x, pad_y = int(rect_w * pad), int(rect_h * pad)
                y1 = max(0, y - pad_y)
                y2 = min(small_height, y + rect_h + pad_y)
                x1 = max(0, x - pad_x)
                x2 = min(small_width, x + rect_w + pad_x)
                if "face" in filename:
                    y1 = max(0, y1 - int(rect_h * 0.5))
                faces[y1:y2, x1:x2] = 255

    if detect_scale < 1.0:
        faces = cv2.resize(
            faces, (width, height), interpolation=cv2.INTER_NEAREST)

    blur = cv2.GaussianBlur(gray, (0, 0), 1.8)
    contrast = cv2.absdiff(gray, blur)
    gradient = cv2.GaussianBlur(cv2.magnitude(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
    ), (0, 0), 1.0)
    contrast_detail = (contrast >= np.percentile(contrast, 79)) & (
        gradient >= np.percentile(gradient, 72))
    detail = faces.copy()
    detail[contrast_detail] = 255
    kernel = np.ones((3, 3), np.uint8)
    return cv2.dilate(detail, kernel, iterations=1), cv2.dilate(faces, kernel, iterations=1)


def _line_mask(gray):
    """Extract thin strokes with two difference-of-Gaussians scales."""
    source = gray.astype(np.float32) / 255.0
    found = np.zeros(gray.shape, dtype=bool)
    for sigma, tau, epsilon in ((0.65, 0.97, 0.008), (1.25, 0.98, 0.015)):
        narrow = cv2.GaussianBlur(source, (0, 0), sigma)
        wide = cv2.GaussianBlur(source, (0, 0), sigma * 1.6)
        found |= (narrow - tau * wide) < -epsilon
    lines = np.zeros(gray.shape, np.uint8)
    lines[found] = 255
    return lines


def plan_drawing(path, style, quality):
    """Plan ordered strokes for the requested style and quality.

    Each stroke is a 3-tuple: (stage_index, Nx2_points, color_name).
    """
    max_dimension, spacing_factor, max_colors = QUALITY[quality]
    bgr = _load_rgb_image(path, max_dimension)
    height, width = bgr.shape[:2]

    # A light bilateral filter keeps edges while calming sensor noise.
    clean_bgr = cv2.bilateralFilter(bgr, 5, 32, 32)
    raw_gray = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)
    sample = np.ascontiguousarray(raw_gray[::8, ::8])
    random.seed(zlib.adler32(sample.tobytes()) & 0xFFFFFFFF)
    gray = cv2.createCLAHE(2.2, (8, 8)).apply(raw_gray)
    enabled_stages = STYLES[style]
    is_color_painting = style == "Color Painting"
    is_pencil_portrait = style == "Realistic Pencil Portrait"

    plan = {}

    # Stage 0 & 1: Color layers
    color_edges = None
    if is_color_painting:
        underpaint, color_shade, color_edges = _plan_color_layers(
            bgr, spacing_factor, max_colors)
        plan[0] = underpaint
        plan[1] = color_shade
    else:
        plan[0] = []
        plan[1] = []

    low, high = _adaptive_canny(gray, sigma=0.33)
    broad_edges = cv2.morphologyEx(
        cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 2.6), low, high),
        cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    mid_edges = cv2.Canny(
        cv2.GaussianBlur(gray, (0, 0), 1.35),
        max(8, int(low * 0.7)), high)
    fine_edges = cv2.Canny(
        cv2.GaussianBlur(gray, (0, 0), 0.75),
        max(6, int(low * 0.4)), max(24, int(high * 0.72)))
    thin_lines = _line_mask(gray)
    if color_edges is not None:
        thin_lines = cv2.bitwise_or(thin_lines, color_edges)

    # Stage 2: broad structure, kept thin so it does not bury later detail.
    plan[2] = [
        (p, "Black")
        for p in _contour_paths(
            broad_edges,
            14 if is_pencil_portrait else 22,
            0.85 if is_pencil_portrait else 1.2,
            wobble=0.0,
            smooth_iters=1,
            resample_step=1.7,
        )
    ]

    # Stage 3: edges the broad pass smoothed away.
    covered = cv2.dilate(broad_edges, np.ones((3, 3), np.uint8))
    plan[3] = [
        (p, "Black")
        for p in _contour_paths(
            cv2.bitwise_and(mid_edges, cv2.bitwise_not(covered)),
            6 if is_pencil_portrait else 8,
            0.55,
            wobble=0.0,
            smooth_iters=1,
            resample_step=1.35,
        )
    ]

    # Stage 4: facial features plus any other high-contrast detail.
    detail_mask, face_mask = _feature_masks(gray)
    already = cv2.dilate(
        cv2.bitwise_or(broad_edges, mid_edges), np.ones((3, 3), np.uint8))
    fine_detail = cv2.bitwise_and(
        cv2.bitwise_or(fine_edges, thin_lines), detail_mask)
    fine_detail = cv2.bitwise_and(fine_detail, cv2.bitwise_not(already))
    focal_paths = _contour_paths(
        fine_detail, 4, 0.4, wobble=0.0, smooth_iters=0, resample_step=1.1)
    dark_focal = ((raw_gray < 58) & (detail_mask > 0)).astype(np.int8)
    dark_focal_fills = _hatch_mask(
        dark_focal, 36, max(1.6, 2.05 * spacing_factor),
        min_seg=3, continuous=True, jitter=0.0,
    )
    plan[4] = [
        (p, "Black")
        for p in focal_paths + _order_paths(dark_focal_fills, 1400)
    ]

    # Stage 5: coherent texture. Color mode limits this to detected faces
    # so landscapes are not overwritten with ink.
    texture_step = max(4, int(round(4.5 * spacing_factor)))
    texture_mask = face_mask if is_color_painting else None
    plan[5] = [
        (p, "Black")
        for p in _hair_strokes(gray, 124, texture_step, texture_mask)
    ]

    # Stage 6 & 7: Graphite tonal shading
    smooth_luma = cv2.bilateralFilter(raw_gray, 7, 48, 48)
    plan[6] = [
        (p, "Gray")
        for p in (
            _hatch(smooth_luma, 40, 6.4 * spacing_factor, 188)
            + _hatch(smooth_luma, 128, 8.2 * spacing_factor, 145)
        )
    ]
    plan[7] = [
        (p, "Black")
        for p in (
            _hatch(smooth_luma, 132, 4.8 * spacing_factor, 102)
            + _hatch(smooth_luma, 18, 4.2 * spacing_factor, 58)
        )
    ]

    # Stage 8: crisp accents, including thin lines the coarse pass missed.
    accent_edges = cv2.Canny(
        gray, max(32, int(high * 0.8)), min(210, max(high + 20, 110)))
    near_accent = cv2.dilate(accent_edges, np.ones((3, 3), np.uint8))
    accent_edges = cv2.bitwise_or(
        accent_edges, cv2.bitwise_and(thin_lines, near_accent))
    plan[8] = [
        (p, "Black")
        for p in _contour_paths(
            accent_edges, 6, 0.5, wobble=0.0, smooth_iters=0, resample_step=1.2)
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
