# ECEN 4273 Object Detection

YOLO11 object detection project comparing pretrained nano (`yolo11n.pt`) and
small (`yolo11s.pt`) models, with scripts for custom training.

The prepared custom dataset uses five classes: person, cat, dog, dalek, and
lightsaber. It includes 158 new Dalek-source images from Darion. Original
incoming files and source metadata are preserved.
Existing two-epoch `coco8.yaml` training results are setup checks, not results
for the custom dataset.

## Setup on a new computer

Install Python (3.11 is the version used by the original environment), then open
a terminal in this project folder. Create a fresh environment on each computer;
do not copy or share `.venv`. If an old copied `.venv` exists, rename it before
creating the new one.

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If the `py` launcher is unavailable, check `python --version` and use
`python -m venv .venv` with an installed Python 3.11 interpreter instead.

macOS/Linux (with Python 3.11 installed):

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Commands below use `python`. On Windows, substitute
`.\.venv\Scripts\python.exe`, or activate the environment first with
`.\.venv\Scripts\Activate.ps1` if your PowerShell policy permits it.
Dependencies are version ranges rather than a fully locked environment.

CPU is the default for portability. Training and evaluation accept `--device 0`
for a supported CUDA GPU or `--device mps` for supported Apple hardware. GPU use
requires a compatible PyTorch installation; CPU commands work without a GPU.

## Folder layout

```text
data/
  dataset.yaml             Custom dataset class names and split paths
  images/{train,val,test}/ Prepared custom images
  labels/{train,val,test}/ Remapped custom annotations
  incoming/                Team contributions awaiting preparation
  pretrained_test/         Source images and annotations grouped by category
  evaluation/              Generated COCO-mapped evaluation images and labels
scripts/                   Preparation, prediction, training, evaluation
configs/                   Reserved for future experiment configurations
results/                   Outputs from the project scripts
runs/                      Historical outputs
yolo11n.pt, yolo11s.pt      Pretrained model weights
```

Scripts resolve relative model and config arguments from the project root,
independently of the terminal's working directory. Absolute input paths also
work. Dataset split paths are resolved relative to their YAML file; an optional
`path` field is also resolved relative to that file. The scripts generate a
temporary absolute-path YAML for Ultralytics without changing the shared config.
Use the project scripts with these configs rather than passing them directly to
the `yolo` CLI, which can apply different relative-path rules.

## Run a detection smoke test

```bash
python scripts/test_yolo.py
```

Downloads the sample bus image, runs the nano model on CPU, prints detections,
and saves annotated images under `results/test_detection/`. Internet is required
for the sample image and any missing pretrained weights.

## Compare pretrained predictions

Place images under `data/pretrained_test/<category>/images/`, where category is
`cats`, `dogs`, `people`, or `mixed`, then run:

```bash
python scripts/test_pretrained.py
```

Runs both pretrained models on CPU and detects person, cat, and dog. Annotated
images are saved under `results/pretrained_comparison/<model>/<category>/`.
Missing categories are skipped. Detection counts are not accuracy metrics;
use annotated evaluation data for precision, recall, and mAP. Reruns reuse these
prediction output directories.

## Evaluate pretrained models against annotations

Each source image needs a matching YOLO `.txt` file in the category's `labels/`
folder. Each annotation line is `class_id x_center y_center width height`, with
normalized coordinates. Check `SOURCE_MAPPINGS` in `scripts/prepare_evaluation.py`
against the original dataset class definitions before adding a new download.
Current mappings are cats `1 -> 15`, dogs `0 -> 16`, people `0 -> 0`, and mixed
`0 -> 0`, `1 -> 15`, `2 -> 16` (source IDs to COCO IDs).

```bash
python scripts/prepare_evaluation.py
python scripts/evaluate.py --model yolo11n.pt --data data/evaluation/dataset.yaml --split val --device 0
python scripts/evaluate.py --model yolo11s.pt --data data/evaluation/dataset.yaml --split val --device 0
```

Preparation clears and rebuilds files in `data/evaluation/images/val/` and
`data/evaluation/labels/val/`; keep original data in `pretrained_test/`.
Missing categories are skipped. Regenerate evaluation data after changing source
images or labels. The `train` entry in this evaluation config exists for schema
compatibility only; do not train on the evaluation set.

Evaluation prints precision, recall, mAP50, and mAP50-95 and saves output under
`results/evaluation/` (or a numbered directory for subsequent runs). Pretrained
models use COCO classes, so they cannot evaluate custom lightsaber/dalek classes.

## Custom training

The prepared dataset is already in `data/images/{train,val,test}` and matching
`data/labels/{train,val,test}` folders. No import is needed before training.
`scripts/prepare_custom.py` is a legacy six-class preparation script; its class
mapping and expected source layout do not match the current dataset.

Use the class IDs in `data/dataset.yaml`: `0 person`, `1 cat`, `2 dog`,
`3 dalek`, `4 lightsaber`. These differ from COCO IDs. Keep train, validation,
and test sets separate, including duplicate images and related video frames.

The November 26, 2026 audit found 1,995 training, 306 validation, and 466 test
images, each with a matching label file. All images decoded, all annotations
were valid normalized boxes with class IDs 0 through 4, and no identical files
or decoded images crossed splits. Visual annotation review was a spot check.

Darion's contribution contains 111 training, 31 validation, and 16 test images,
with 126, 42, and 19 Dalek boxes respectively, plus nine person boxes. All 158
images match `data/incoming/Darion/darion_dalek_sources.csv`, and its recorded
source groups do not cross splits. Two images contain only people; filenames
identify the source contribution, not necessarily every object's class.

For future Roboflow exports, preview the class mapping and grouped split plan:

```bash
python scripts/import_roboflow.py <export-folder> --sources-csv data/incoming/Darion/darion_dalek_sources.csv
```

Use the sources CSV belonging to that export. The importer maps classes by name
and converts polygons to boxes; add `--apply` after reviewing the dry run.

```bash
python scripts/train.py --model yolo11n.pt --epochs 50 --batch 8 --device 0
python scripts/train.py --model yolo11s.pt --epochs 50 --batch 8 --device 0
python scripts/evaluate.py --model results/yolo11n/weights/best.pt --split test
```

Training defaults to 640-pixel input and CPU. Adjust `--imgsz`, `--batch`,
`--epochs`, `--device`, or `--data` as needed. Outputs go to
`results/<model-name>/`; existing directories may cause a numbered suffix.
Use the `weights/best.pt` from the actual training output directory for evaluation,
not the historical COCO smoke-test weights. Run `python scripts/train.py --help`
or `python scripts/evaluate.py --help` to see available options.

## Sharing the project

Share source code, configs, and the README. Each computer creates its own `.venv`.
Decide as a team whether large datasets, model weights, and generated results
belong in Git or separate storage; their ignore patterns are currently commented
out in `.gitignore`. Historical `args.yaml` files can contain the original
machine's paths; they are run records, not portable input configs.
