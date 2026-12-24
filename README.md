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
- **Higher-Fidelity Drawing**: Defaults to High planning quality. Each pixel is matched to a real Paint swatch, then small regions keep their own color instead of being averaged into a few blobs. Dark parts of a region get a second, darker swatch so form stays visible.
- **High-Resolution Analysis**: Draft, Standard, High, and Ultra analyze up to 640, 1024, 1600, and 2560 px. Higher settings use tighter hatch spacing and the full 20-swatch palette. Ultra is the slowest and the most detailed.
- **Adaptive Brush Sizing**: Stroke length, curvature, and path complexity guide brush size. Outlines, facial detail, and final accents stay at one pixel so thin structure is not painted over.
- **High-Accuracy Planning**: Honors EXIF orientation and PNG transparency. Edges are taken from several blur scales plus a difference-of-Gaussians line pass, so thin contours survive. Faces, profiles, eyes, and other high-contrast areas all receive a detail pass. The same image always plans the same strokes.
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
