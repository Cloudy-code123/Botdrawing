"""Planning checks for detail retention and stable color detection."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from drawingbot.config import PAINT_PALETTE_BY_NAME
from drawingbot.planning import plan_drawing


def _save(array):
    handle = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    handle.close()
    Image.fromarray(array).save(handle.name)
    return handle.name


def _rgb(name):
    blue, green, red = PAINT_PALETTE_BY_NAME[name]
    return (int(red), int(green), int(blue))


def _colors(strokes):
    return {stroke[2] for stroke in strokes}


class PlanningAccuracyTests(unittest.TestCase):
    def test_small_palette_regions_survive_at_higher_quality(self):
        image = np.full((360, 480, 3), 255, np.uint8)
        large = (
            "Gray", "Dark red", "Red", "Orange", "Yellow", "Green",
            "Turquoise", "Indigo", "Brown", "Rose", "Gold", "Blue-gray",
        )
        for index, name in enumerate(large):
            column, row = index % 4, index // 4
            x, y = 16 + column * 112, 16 + row * 78
            image[y:y + 52, x:x + 52] = _rgb(name)
        small = ("Lime", "Purple", "Lavender")
        for index, name in enumerate(small):
            x = 24 + index * 42
            image[250:268, x:x + 18] = _rgb(name)

        path = _save(image)
        try:
            draft, _ = plan_drawing(path, "Color Painting", "Draft")
            high, _ = plan_drawing(path, "Color Painting", "High")
        finally:
            Path(path).unlink(missing_ok=True)

        draft_colors = _colors(draft)
        high_colors = _colors(high)
        self.assertTrue(set(small).issubset(high_colors), high_colors)
        self.assertTrue(any(name not in draft_colors for name in small), draft_colors)
        self.assertIn("Red", high_colors)
        self.assertGreater(sum(len(stroke[1]) for stroke in high),
                           sum(len(stroke[1]) for stroke in draft))

    def test_thin_separate_marks_are_traced(self):
        image = np.full((220, 220, 3), 255, np.uint8)
        for offset in range(16, 200):
            image[offset, offset] = (0, 0, 0)
            image[offset, min(offset + 1, 219)] = (0, 0, 0)
        image[30:92, 150:152] = (0, 0, 0)
        image[30:32, 150:210] = (0, 0, 0)
        image[90:92, 150:210] = (0, 0, 0)
        image[30:92, 208:210] = (0, 0, 0)
        image[160:166, 40:46] = (0, 0, 0)

        path = _save(image)
        try:
            strokes, dimensions = plan_drawing(path, "Contour Drawing", "Standard")
        finally:
            Path(path).unlink(missing_ok=True)

        self.assertEqual(dimensions, (220, 220))
        self.assertGreaterEqual(len(strokes), 3)
        points = np.vstack([stroke[1] for stroke in strokes])
        self.assertTrue(np.any(points[:, 0] > 140))
        self.assertTrue(np.any((points[:, 0] < 60) & (points[:, 1] > 150)))

    def test_same_image_plans_the_same_strokes(self):
        image = np.full((160, 180, 3), 255, np.uint8)
        image[40:100, 30:90] = _rgb("Red")
        image[50:110, 100:150] = _rgb("Green")
        image[20:140, 80:82] = (0, 0, 0)
        path = _save(image)
        try:
            first, _ = plan_drawing(path, "Color Painting", "Draft")
            second, _ = plan_drawing(path, "Color Painting", "Draft")
        finally:
            Path(path).unlink(missing_ok=True)

        self.assertEqual(len(first), len(second))
        for left, right in zip(first, second):
            self.assertEqual(left[0], right[0])
            self.assertEqual(left[2], right[2])
            np.testing.assert_allclose(left[1], right[1])


if __name__ == "__main__":
    unittest.main()
