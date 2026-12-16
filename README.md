# Auto Paint Robot

Automatically opens Microsoft Paint, detects the drawing canvas and toolbar controls, switches brush/pencil tools and colors, and draws your image stroke-by-stroke while you watch.

## Drawing Styles

- **Color Painting (Default)** – Segments the image in perceptual CIELAB color space, matches Paint's 20-color palette with two-tone optical cross-hatch blending (for skin tones, soft gradients, and natural hues), paints underpainting fills from light to dark, and draws crisp ink outlines & focal details on top.
- **Realistic Pencil Portrait** – Multi-stage monochrome graphite sketch with smooth bilateral tonal shading, tangent-flow hair/texture strokes, and zero-wobble focal details.
- **Light Sketch** – Clean contours with subtle tonal shading.
- **Contour Drawing** – Crisp structural and focal line art.

## Key Features

- **Automatic Paint Integration**: Locates `mspaint.exe` (including Windows 11 Store Paint), maximizes the window for full palette access, and discovers the exact canvas and toolbar coordinates via Windows UI Automation (with screenshot/window fallbacks).
- **Real Color & Tool Switching**: Automatically selects `Brushes` for broad color fills, `Pencil` for sharp line work, adjusts brush thickness per stroke, and clicks Paint's color swatches in painter's order.
- **High-Accuracy Planning**: Honors EXIF orientation and PNG transparency, uses bilateral filtering to keep edges crisp without background noise, and keeps focal/facial details sharp.
- **Live Progress Preview**: Displays both the **Planned Drawing Preview** and **Original Image** tabs, updating live as strokes are drawn.

## Requirements

- Windows 10 / 11 with Microsoft Paint installed
- Python 3.10 or later
- Packages listed in `requirements.txt`

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python bot.py
```

## Controls and Safety

- **Pause / Resume**: App buttons or **Space** bar.
- **Stop**: **Esc** key or app **STOP** button.
- **Emergency Stop**: Move the mouse to any screen corner (PyAutoGUI fail-safe).
- **Focus Protection**: Drawing automatically pauses if Paint loses focus so strokes are never sent to another window.
