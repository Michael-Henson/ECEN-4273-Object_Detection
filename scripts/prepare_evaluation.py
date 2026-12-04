"""Build data/evaluation/ from data/pretrained_test/ with COCO class IDs."""

from pathlib import Path
import shutil
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data" / "pretrained_test"
DEST = ROOT / "data" / "evaluation"

# IMPORTANT:
# These are examples of the ORIGINAL class IDs in
# each Roboflow download, mapped to COCO class IDs.
#
# Check each downloaded data.yaml before running.
# Include EVERY class present in its label files.
SOURCE_MAPPINGS = {
    "cats": {1: 15},
    "dogs": {0: 16},
    "people": {0: 0},
    "mixed": {0: 0, 1: 15, 2: 16},
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

def main():
    image_dest = DEST / "images" / "val"
    label_dest = DEST / "labels" / "val"

    # Create directories if they don't exist
    image_dest.mkdir(parents=True, exist_ok=True)
    label_dest.mkdir(parents=True, exist_ok=True)

    # Remove previously generated images and labels
    for folder in [image_dest, label_dest]:
        for file in folder.iterdir():
            if file.is_file():
                file.unlink()

    total = 0

    for category, mapping in SOURCE_MAPPINGS.items():
        image_dir = SOURCE / category / "images"
        label_dir = SOURCE / category / "labels"

        if not image_dir.exists() or not label_dir.exists():
            print(f"Skipping {category}: images or labels folder missing")
            continue

        images = sorted(
            p for p in image_dir.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        )

        for image in images:
            label = label_dir / f"{image.stem}.txt"

            if not label.exists():
                raise FileNotFoundError(
                    f"Missing annotation: {label}"
                )

            converted = []

            for line in label.read_text().splitlines():
                if not line.strip():
                    continue

                parts = line.split()

                if len(parts) != 5:
                    raise ValueError(
                        f"Invalid YOLO annotation in {label}"
                    )

                old_id = int(parts[0])

                if old_id not in mapping:
                    raise ValueError(
                        f"Unknown class {old_id} in {label}. "
                        "Check SOURCE_MAPPINGS."
                    )

                coords = [float(x) for x in parts[1:]]

                if not all(0 <= x <= 1 for x in coords):
                    raise ValueError(
                        f"Invalid coordinates in {label}"
                    )

                new_id = mapping[old_id]

                converted.append(
                    " ".join([str(new_id)] + parts[1:])
                )

            # Prefix filenames to prevent collisions
            new_name = f"{category}_{image.stem}"

            shutil.copy2(
                image,
                image_dest / f"{new_name}{image.suffix}"
            )

            (label_dest / f"{new_name}.txt").write_text(
                "\n".join(converted) +
                ("\n" if converted else "")
            )

            total += 1

    # Pretrained YOLO11 uses all 80 COCO classes
    model = YOLO(str(ROOT / "yolo11n.pt"))

    config = {
        "train": "images/val",  # Required by Ultralytics; this dataset is for evaluation only.
        "val": "images/val",
        "names": dict(model.names),
    }

    with open(DEST / "dataset.yaml", "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    print(f"Prepared {total} evaluation images")
    print(f"Dataset: {DEST / 'dataset.yaml'}")

if __name__ == "__main__":
    main()
