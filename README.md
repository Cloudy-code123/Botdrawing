# Auto Paint Robot.

Automatically opens Microsoft Paint, detects the drawing canvas and toolbar controls, switches brush/pencil tools and colors, and draws your image stroke-by-stroke while you watch.

## Drawing Styles

- **Color Painting (Default)** – Creates a vivid, high-contrast illustration with cross-hatched color fills, dark-area texture, and crisp ink contours.
- **Realistic Pencil Portrait** – Creates a detailed monochrome portrait with fine contours, directional hair strokes, and dense multi-angle cross-hatching.
- **Light Sketch** – Clean contours with subtle tonal shading.
- **Contour Drawing** – Crisp structural and focal line art

## Key Features

- **Automatic Paint Integration**: Locates `mspaint.exe` (including Windows 11 Store Paint), maximizes the window for full palette access, and discovers the exact canvas and toolbar coordinates via Windows UI Automation (with screenshot/window fallbacks).
- **Real Color & Tool Switching**: Automatically selects `Brushes` for broad color fills, `Pencil` for sharp line work, adjusts brush thickness per stroke, and clicks Paint's color swatches in painter's order.
- **Higher-Fidelity Drawing**: Defaults to High planning quality and finer color strokes. The result is still an approximation because Paint uses a limited palette and stroke-based drawing.
- **High-Resolution Analysis**: High analyzes images up to 1280 px; Ultra supports up to 2560 px, denser strokes, and up to 24 color regions for finer detail, at the cost of longer planning and drawing time.
- **Adaptive Brush Sizing**: Stroke length, curvature, and path complexity guide brush size, and the selected size is scaled to fit the physical Paint canvas.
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
- **Focus Protection**: Drawing automatically pauses if Paint loses focus so strokes are never sent to another window
