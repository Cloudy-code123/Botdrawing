# Auto Paint Robot.

The app offers a pencil-sketch drawing mode that automatically draws in Microsoft Paint.

## What’s improved

- **Higher accuracy** – adaptive Canny edges, milder simplification, cleaner stroke filtering
- **Anime / Illustration style** – tuned for clean line art and flat-color images (less noisy hatching)
- **Human-like movement** – curvature-aware speed, micro-tremor, easing, natural pauses
- **Better face/detail capture** – Haar face detection + central-region fallback (works better on anime)
- **More reliable Paint control** – improved canvas detection and window handling
- New default: **Anime / Illustration** style + **Human** speed

## Requirements

- Windows 10 / 11 with Microsoft Paint installed
- Python 3.10 or later
- Packages in `requirements.txt`

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python bot.py
```

## Using the app

1. Upload a JPG, JPEG, PNG, BMP, or WebP image.
2. Choose:
   - **Style**: `Anime / Illustration` (recommended for anime/art), `Realistic Pencil Portrait`, etc.
   - **Speed**: `Human` (recommended)
   - **Quality**: `Standard` or `High`
3. Click **Start Drawing** and confirm.

The robot opens a blank canvas in Paint and draws the planned strokes. Results are approximate (algorithmic, not AI).

## Controls and safety

- **Pause / Resume**: buttons or **Space**
- **Stop**: **Esc** or STOP button
- **Emergency stop**: move mouse to a screen corner (PyAutoGUI failsafe)
- If Paint loses focus, drawing pauses automatically
- Keep Paint visible and unobstructed while drawing

## Code layout

- `bot.py` – entry point
- `drawingbot/app.py` – GUI
- `drawingbot/planning.py` – image analysis & stroke planning
- `drawingbot/robot.py` – mouse drawing control
- `drawingbot/windows.py` – Paint / Windows interaction
- `drawingbot/config.py` – styles, speeds, quality settings
