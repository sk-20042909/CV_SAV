# Copilot Instructions for SpringCheck CV

## Project Overview

SpringCheck CV is an industrial computer vision system for automated spring inspection. It captures live camera frames, uses YOLO object detection to locate springs, and validates their outer diameter (OD) and height against per-type tolerances defined in `config/springs.yaml`. The stack is Python + OpenCV + Ultralytics (YOLO) + PyTorch + NumPy/SciPy.

## Running the Application

```bash
# Activate venv first
.venv\Scripts\activate

# Run the application (camera index 1 is the inspection camera)
python -m app.main
```

## Architecture

```
app/main.py              # Entry point — calls core.camera.run_webcam(camera_index)
core/camera.py           # Camera loop using OpenCV VideoCapture
config/springs.yaml      # Per-spring-type tolerance specs (od_range, height_range in mm)
models/yolo/             # YOLO model weights (.pt files go here)
vision/                  # Computer vision logic (detection, measurement, calibration)
gui/                     # Display / overlay rendering
data/
  calibration/           # Camera calibration files (pixel-to-mm mapping)
  samples/               # Reference images
  failed_inspections/    # Saved frames of rejected springs
  logs/                  # Inspection result logs
tests/                   # Test suite
```

**Data flow (intended):** `camera.py` → `vision/` (detect spring, measure OD & height) → compare against `config/springs.yaml` tolerances → `gui/` overlay result → log to `data/`.

## Configuration

Spring tolerances live in `config/springs.yaml`. Each entry defines `od_range` and `height_range` as `[min, max]` in millimetres:

```yaml
spring_1:
  od_range: [24.60, 25.00]
  height_range: [10.25, 10.75]
```

Add new spring types by appending a new key (`spring_N`) following this pattern. The vision layer is expected to load this file with PyYAML and pass the active spring type's ranges to the measurement validator.

## Key Conventions

- **Camera index**: `run_webcam(1)` — index `1` targets the inspection camera; `0` is typically the built-in webcam.
- **Modules are imported by package**: `from core.camera import run_webcam` — run everything from the repo root so relative imports resolve correctly.
- **Units**: all physical measurements are in **millimetres**.
- **YOLO models** belong in `models/yolo/` as `.pt` files; load them via `ultralytics.YOLO("models/yolo/<name>.pt")`.
- **Pixel-to-mm calibration** artefacts (e.g., `calibration_matrix.npy`) belong in `data/calibration/`.
- Failed inspections should be saved as images to `data/failed_inspections/` with a timestamp filename.
- Logs go to `data/logs/`.

## Dependencies

Install with:

```bash
pip install -r requirements.txt
```

Key libraries: `opencv-contrib-python`, `ultralytics`, `torch`, `torchvision`, `numpy`, `scipy`, `polars`, `matplotlib`, `PyYAML`.
