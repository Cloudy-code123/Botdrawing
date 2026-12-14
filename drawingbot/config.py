"""Shared drawing settings and labels."""

STAGES = [
    "Composition",
    "Outlines",
    "Facial Details",
    "Hair & Texture",
    "Light Shading",
    "Dark Shading",
    "Final Details",
]

AUTO_LINE_WIDTHS = {
    0: 3,
    1: 2,
    2: 1,
    3: 1,
    4: 2,
    5: 2,
    6: 1,
}

LINE_WIDTH_RANGES = {
    0: (2, 4),
    1: (1, 3),
    2: (1, 2),
    3: (1, 2),
    4: (1, 3),
    5: (2, 4),
    6: (1, 2),
}

STYLES = {
    "Realistic Pencil Portrait": [0, 1, 2, 3, 4, 5, 6],
    "Light Sketch":              [0, 1, 2, 4, 6],
    "Contour Drawing":           [0, 1, 2, 6],
}

# step (pixels), (delay_min, delay_max), (pause_min, pause_max)
# Human profile uses smaller steps + more variable delays for natural feel.
SPEEDS = {
    "Normal":  (2.5, (0.005, 0.014), (0.008, 0.045)),
    "Fast":    (3.5, (0.003, 0.009), (0.0,  0.015)),
    "Slow":    (1.8, (0.010, 0.022), (0.025, 0.11)),
    "Human":   (2.0, (0.006, 0.018), (0.015, 0.07)),
}

QUALITY = {
    "Draft":    (420, 1.6),
    "Standard": (600, 1.2),
    "High":     (800, 1.0),
}
