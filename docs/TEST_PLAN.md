# Test Plan

## Automated tests

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
```

| File | What it checks |
| --- | --- |
| `tests/test_dataset.py` | Every image has a label, every label line is a valid YOLO box (class 0–4, values 0–1), and no image is in two splits |
| `tests/test_project_paths.py` | Relative paths resolve from the repo root and dataset YAML paths are made absolute |
| `tests/test_cli.py` | Every command-line script runs `--help` without errors |
| `tests/test_model_smoke.py` | The project model loads and finds people in `bus.jpg` |
| `tests/test_import_roboflow.py` | The Roboflow importer remaps classes, converts polygons to boxes, and assigns splits |
| `tests/test_scrape_images.py` | The image scraper detects duplicates and logs sources (network calls are faked) |

The dataset tests found one bad label while this plan was written: a lightsaber polygon mixed with boxes in a training label. It was converted to a box.

## Model evaluation

```powershell
.\.venv\Scripts\python.exe scripts/evaluate.py --model results/yolo11n-freeze10/weights/best.pt --split test
```

A new model replaces the current one only if its test-split mAP50-95 is at least as high overall and for person. Current model `yolo11n-freeze10`: overall mAP50-95 0.542, person mAP50-95 0.410.

## Manual tests

| Test | Steps | Expected |
| --- | --- | --- |
| Local webcam | `scripts/live_detect.py --model <best.pt> --camera 0` | Boxes follow objects in view; Q or Esc closes |
| Remote camera | Laptop runs `serve_camera.py`, PC runs `live_detect.py --url <printed url>` | Annotated feed appears on the PC |
| Video file | `scripts/detect_video.py input.mp4 output.mp4 --model <best.pt>` | `output.mp4` plays with boxes drawn |
| Each class | Show a person, cat, dog, Dalek, and lightsaber | Each gets the right label |
| Empty scene | Point the camera at a blank wall | Few or no detections |

## Pass criteria

All automated tests pass and every manual test gives the expected result.
