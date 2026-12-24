"""Shared drawing settings, palettes, and style definitions."""

STAGES = [
    "Color Underpainting",
    "Color Shading",
    "Composition",
    "Outlines",
    "Facial Details",
    "Hair & Texture",
    "Light Shading",
    "Dark Shading",
    "Final Details",
]

# Stage indices used as defaults for adaptive line width
AUTO_LINE_WIDTHS = {
    0: 2,  # Color Underpainting (broad fills)
    1: 1,  # Color Shading / Blending
    2: 1,  # Composition
    3: 1,  # Outlines
    4: 1,  # Facial Details
    5: 1,  # Hair & Texture
    6: 1,  # Light Shading
    7: 1,  # Dark Shading
    8: 1,  # Final Details
}

LINE_WIDTH_RANGES = {
    0: (1, 3),
    1: (1, 2),
    2: (1, 2),
    3: (1, 2),
    4: (1, 1),
    5: (1, 1),
    6: (1, 2),
    7: (1, 2),
    8: (1, 1),
}

# Stage execution order per style (painter's order: fills first, crisp details last)
STYLES = {
    "Color Painting": [0, 1, 2, 3, 4, 5, 8],
    "Realistic Pencil Portrait": [2, 3, 4, 5, 6, 7, 8],
    "Light Sketch": [2, 3, 4, 6, 8],
    "Contour Drawing": [2, 3, 4, 8],
}

# step (pixels), (delay_min, delay_max), (pause_min, pause_max)
SPEEDS = {
    "Fast": (4.0, (0.001, 0.003), (0.0, 0.008)),
    "Normal": (2.8, (0.002, 0.006), (0.004, 0.02)),
    "Slow": (1.6, (0.008, 0.018), (0.02, 0.08)),
}

QUALITY = {
    # (maximum image dimension, stroke spacing, maximum color regions)
    "Draft": (640, 1.2, 12),
    "Standard": (1024, 0.85, 16),
    "High": (1600, 0.58, 20),
    "Ultra": (2560, 0.42, 20),
}

# Standard Windows 11 MS Paint 20-swatch toolbar palette (name, BGR tuple)
# Row 1: Black -> Purple, Row 2: White -> Lavender
PAINT_PALETTE = [
    ("Black", (0, 0, 0)),
    ("Gray", (127, 127, 127)),
    ("Dark red", (21, 0, 136)),
    ("Red", (36, 28, 237)),
    ("Orange", (39, 127, 255)),
    ("Yellow", (0, 242, 255)),
    ("Green", (76, 177, 34)),
    ("Turquoise", (232, 162, 0)),
    ("Indigo", (204, 72, 63)),
    ("Purple", (164, 73, 163)),
    ("White", (255, 255, 255)),
    ("Light gray", (195, 195, 195)),
    ("Brown", (87, 122, 185)),
    ("Rose", (201, 174, 255)),
    ("Gold", (14, 201, 255)),
    ("Light yellow", (176, 228, 239)),
    ("Lime", (29, 230, 181)),
    ("Light turquoise", (234, 217, 153)),
    ("Blue-gray", (190, 146, 112)),
    ("Lavender", (231, 191, 200)),
]

PAINT_PALETTE_BY_NAME = dict(PAINT_PALETTE)
