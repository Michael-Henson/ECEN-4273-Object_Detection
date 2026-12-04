"""Compare pretrained yolo11n and yolo11s on data/pretrained_test/."""

from pathlib import Path
from collections import Counter
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "data" / "pretrained_test"
RESULTS_DIR = ROOT / "results" / "pretrained_comparison"

MODELS = ["yolo11n.pt", "yolo11s.pt"]
CATEGORIES = ["cats", "dogs", "people", "mixed"]

# Classes we want to detect
TARGET_CLASSES = ["person", "cat", "dog"]


def main():
    for model_name in MODELS:
        print(f"\n{'=' * 50}")
        print(f"Testing {model_name}")
        print(f"{'=' * 50}")

        model = YOLO(str(ROOT / model_name))

        # Automatically get the correct class IDs
        class_ids = [
            class_id
            for class_id, name in model.names.items()
            if name.lower() in TARGET_CLASSES
        ]

        print(f"Detecting classes: {class_ids}")

        total_images = 0
        detections = Counter()

        for category in CATEGORIES:
            folder = TEST_DIR / category / "images"

            if not folder.exists():
                print(f"Skipping {category}: folder not found")
                continue

            images = sorted([
                p for p in folder.iterdir()
                if p.suffix.lower() in
                [".jpg", ".jpeg", ".png"]
            ])

            if not images:
                print(f"Skipping {category}: no images found")
                continue

            print(f"\nProcessing {len(images)} {category} images")

            results = model.predict(
                source=[str(p) for p in images],
                classes=class_ids,
                conf=0.25,
                imgsz=640,
                device="cpu",
                save=True,
                project=str(
                    RESULTS_DIR / model_name.replace(".pt", "")
                ),
                name=category,
                exist_ok=True
            )

            for result in results:
                total_images += 1

                print(f"\n{Path(result.path).name}")

                if len(result.boxes) == 0:
                    print("  No objects detected")

                for box in result.boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    class_name = result.names[class_id]

                    detections[class_name] += 1

                    print(
                        f"  {class_name}: {confidence:.1%}"
                    )

        print(f"\n{'=' * 50}")
        print(f"SUMMARY: {model_name}")
        print(f"{'=' * 50}")

        print(f"Images processed: {total_images}")

        for name in TARGET_CLASSES:
            print(f"{name}: {detections[name]} detections")

    print("\nAll pretrained model tests complete!")


if __name__ == "__main__":
    main()
