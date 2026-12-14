# Auto Paint Robot

The app offers a pencil-sketch drawing mode:

- **Pencil Sketch (Approximate)** draws the original monochrome pencil-style
  sketch on a blank Paint canvas.

Line width adjusts automatically: broad composition and fill strokes are
thicker, while fine details are thinner. Brush thickness is also estimated
from each stroke's length and complexity before it is sent to Paint.

## Recent improvements (human-like drawing)

The drawing engine now aims for a more natural, hand-drawn look:

- **Better contour accuracy** – milder simplification + gentle smoothing so
  important edges and facial features are preserved.
- **Smarter stroke ordering** – paths are ordered with direction awareness to
  reduce long pen lifts and create more continuous flow.
- **Organic hatching & hair** – slight angle/length variation and micro-wobble
  instead of perfectly straight mechanical lines.
- **Human-like mouse movement**:
  - Curvature-aware speed (slows on sharp turns)
  - Subtle hand tremor / micro-jitter
  - Ease-in / ease-out on stroke segments
  - Occasional micro-pauses
- New **Human** speed profile (default) tuned for natural timing.

## Requirements

- Windows with Microsoft Paint installed
- Python 3.10 or later
- The packages listed in `requirements.txt`

Install the dependencies and start the app from this folder:

```powershell
python -m venv .venv
.\ .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python bot.py
```

The code is organized in the `drawingbot` package: `app.py` contains the GUI,
`planning.py` analyzes images and creates strokes, `robot.py` manages drawing,
`windows.py` handles Paint and Windows input, and `config.py` holds shared
drawing settings. `bot.py` remains the app entry point.

## Using the app

The application window is named **Auto Sketch Robot** so it cannot be
mistaken for Microsoft Paint during window detection.

1. Upload a JPG, JPEG, PNG, BMP, or WebP image.
2. Choose Style, Speed (try **Human**), and Quality.
3. The **Pencil Sketch (Approximate)** mode creates a blank Paint canvas sized
   to fit the drawing and traces contours, details, texture, and tonal
   hatching.
4. Click **Start Drawing** and confirm.

Sketch mode detects the blank canvas in Paint and traces the planned strokes
inside it. Appearance is approximate and the process is algorithmic, not AI
generated. Sketches are not automatically saved.

## Controls and safety
- **Pause / Resume**: use the app buttons or press **Space** while sketching.
- **Stop**: press **Esc** or use the app's STOP button.
- **Emergency stop**: move the mouse to a screen corner to trigger PyAutoGUI's
  fail-safe. The mouse button is released when the drawing thread exits.
- If Paint loses focus during sketch mode, drawing pauses to avoid sending
  strokes to another window. If you inspect the app preview, use **Resume** to
  bring Paint back and continue, or switch to Paint and press **Space**.
- Closing the app requests a safe stop and waits for the drawing thread to
  release the mouse before exiting.
- Keep Paint unobstructed while a sketch is being drawn.
