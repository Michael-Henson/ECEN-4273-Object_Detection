# ECEN 4273 Object Detection

This project uses Ultralytics YOLO11 to detect people, cats, dogs, Daleks, and
lightsabers. It supports live detection from a local or remote webcam, video
file annotation, custom training, and evaluation of pretrained nano and small
models.

## Setup

On the PC that will run inference or training, create a Python 3.11 virtual
environment from the repository root.

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS or Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For commands below that start with `python`, use the activated environment or
substitute `.\.venv\Scripts\python.exe` on Windows. GPU inference requires a
compatible PyTorch installation. The project scripts default to CPU and accept
`--device 0` for the first CUDA GPU where a device option is available.

## Live detection

### Laptop webcam on a different Wi-Fi network

The laptop captures and shares camera frames. The inference PC runs YOLO and
displays the annotated feed.

1. Install Tailscale on **both machines** and sign them into the same tailnet.
   On the laptop, run `tailscale ip -4` or copy the laptop's IPv4 address from
   the Tailscale app. [Tailscale installation](https://tailscale.com/docs/install)
2. Copy [scripts/serve_camera.py](scripts/serve_camera.py) to the laptop. Open
   PowerShell in the folder containing that copy, replace the example IP with
   the laptop's Tailscale IP, and run:

   ```powershell
   python -m pip install opencv-python
   python serve_camera.py --bind 100.101.102.103
   ```

   Leave the laptop terminal open and copy the full URL printed after
   `Camera feed:`. The laptop needs Python and OpenCV.
3. On the inference PC, run this from the repository root. Replace the example
   URL with the one printed by the laptop.

   ```powershell
   .\.venv\Scripts\python.exe scripts/live_detect.py --model results/yolo11n-freeze10/weights/best.pt --url http://100.101.102.103:8765/frame.jpg --device 0
   ```

   Change `--model` to select another local checkpoint. The example checkpoint
   contains all five project classes. Remove `--device 0` to run on CPU.
   Press **Q** or **Esc** to close the preview. Press **Ctrl+C** on the laptop
   to stop sharing the camera.

| Symptom | What to check |
| --- | --- |
| The PC keeps waiting for the camera | Open the printed camera URL in a browser on the PC. It should display a JPEG. If it times out, check that both devices are online in Tailscale, the laptop server is running, and the laptop firewall and tailnet policy allow the PC to reach TCP port 8765. |
| The request returns HTTP 404 | Use the full printed URL, including `/frame.jpg`. |
| The laptop cannot open its webcam | Close other apps using the webcam, check camera permissions, or try `--camera 1` on the laptop. |

Bind the camera server to the laptop's Tailscale IP. Devices permitted to
reach the camera port on the tailnet can view the feed while it is running.

### Local webcam

```powershell
.\.venv\Scripts\python.exe scripts/live_detect.py --model results/yolo11n-freeze10/weights/best.pt --camera 0
```

Use `--conf` to adjust the detection threshold or `--imgsz 416` to try a
smaller inference size.

## Annotate a video file

```powershell
.\.venv\Scripts\python.exe scripts/detect_video.py input.mp4 output.mp4 --model results/yolo11n-freeze10/weights/best.pt
```

The script writes each frame of `input.mp4` to `output.mp4` with labeled
bounding boxes. The output video has no audio. Add `--device 0` to use CUDA.
Use `--conf` to adjust the detection threshold.

## Train and evaluate custom models

The prepared dataset uses [data/dataset.yaml](data/dataset.yaml) and matching
`images/{train,val,test}/` and `labels/{train,val,test}/` folders under `data/`.
Its class IDs are `0 person`, `1 cat`, `2 dog`, `3 dalek`, and `4 lightsaber`.
Keep duplicate images and related frames within the same split.

```bash
python scripts/train.py --model yolo11n.pt --epochs 50 --batch 8
python scripts/train.py --model yolo11s.pt --epochs 50 --batch 8
python scripts/evaluate.py --model results/yolo11n-freeze10/weights/best.pt --split test

.\.venv\Scripts\python scripts/train.py --model yolo11n.pt --epochs 50 --batch 8 --device 0 --freeze 10
.\.venv\Scripts\python scripts/train.py --model yolo11s.pt --epochs 50 --batch 8 --device 0 --freeze 10
.\.venv\Scripts\python scripts/evaluate.py --model results/yolo11n-freeze10/weights/best.pt --split test --device 0
```

Add `--device 0` to use CUDA. Add `--freeze 10` to keep the pretrained
backbone (layers 0–9) fixed during training, and `--name` to name the run.
Training writes checkpoints to `results/<run-name>/weights/`. To evaluate a new run, set `--model` to the
`best.pt` path printed by training. Run either script with `--help` for
available options. Evaluation reports precision, recall, mAP50, and mAP50–95,
overall and per class, and writes artifacts to `results/evaluation/` or a
numbered directory.

### Dataset provenance

The November 26, 2026 dataset audit counted 1,995 training, 306 validation, and
466 test images. It verified matching label files, decodable images, valid
normalized boxes, and no exact file or decoded-image duplicates across splits.

To add a Roboflow export, preview the class mapping and grouped split plan:

```bash
python scripts/import_roboflow.py <export-folder> --sources-csv <export-sources.csv>
```

Use the source CSV for that export. The importer maps classes by name and
converts polygons to boxes. Add `--apply` after reviewing the preview.

## Compare pretrained models

For a quick smoke test, run `python scripts/test_yolo.py`. It downloads a
sample image and saves the annotated result under `results/test_detection/`.

For a visual comparison, place images under
`data/pretrained_test/<category>/images/`, using `cats`, `dogs`, `people`,
or `mixed` as the category, and run `python scripts/test_pretrained.py`.
The script saves person, cat, and dog predictions under
`results/pretrained_comparison/<model>/<category>/`.

For quantitative evaluation, put each image's matching YOLO annotation file
under its category's `labels/` folder. The format is
`class_id x_center y_center width height` with normalized coordinates. Verify
`SOURCE_MAPPINGS` in [scripts/prepare_evaluation.py](scripts/prepare_evaluation.py)
against the source dataset's IDs when adding data.

```bash
python scripts/prepare_evaluation.py
python scripts/evaluate.py --model yolo11n.pt --data data/evaluation/dataset.yaml --split val
python scripts/evaluate.py --model yolo11s.pt --data data/evaluation/dataset.yaml --split val
```

Preparation rebuilds the generated validation images and labels in
`data/evaluation/` from the source data in `data/pretrained_test/`. The
pretrained checkpoints use COCO classes. Use a custom checkpoint for Dalek and
lightsaber detection.

## Testing

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
```

See [docs/TEST_PLAN.md](docs/TEST_PLAN.md) for what is tested and the manual tests.

## Documentation

```powershell
.\.venv\Scripts\python.exe scripts/build_docs.py
```

This generates HTML docs from the code's docstrings with pydoc. Open
`docs/api/index.html` to browse them. CI also publishes them to GitHub Pages
on every push to `main`.

## CI/CD

GitHub Actions runs the tests and builds the docs on every push and pull
request. See [docs/CI_CD_PLAN.md](docs/CI_CD_PLAN.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `data/` | Custom dataset, source contributions, and pretrained evaluation data |
| `scripts/` | Training, evaluation, dataset preparation, and live and video detection |
| `tests/` | Automated pytest suite |
| `docs/` | Test plan, CI/CD plan, results, and generated API docs |
| `.github/workflows/` | GitHub Actions CI/CD pipeline |
| `results/` | Model checkpoints and generated outputs |
| `runs/` | Historical Ultralytics run outputs |
| `yolo11n.pt`, `yolo11s.pt` | Pretrained YOLO11 weights |

Project scripts resolve relative model and config paths from the repository
root. Dataset split paths are resolved from the dataset YAML.
