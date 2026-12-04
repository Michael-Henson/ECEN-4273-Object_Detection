"""Quick smoke test: run pretrained yolo11n on the Ultralytics bus image."""

from pathlib import Path
from ultralytics import YOLO

# Find project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    # Load pretrained model
    model = YOLO(str(PROJECT_ROOT / "yolo11n.pt"))

    # Run detection
    results = model.predict(
        source="https://ultralytics.com/images/bus.jpg",
        device="cpu",
        save=True,
        project=str(PROJECT_ROOT / "results"),
        name="test_detection",
        exist_ok=True
    )

    # Print detections
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            print(
                f"{result.names[class_id]}: "
                f"{confidence:.2%}"
            )


if __name__ == "__main__":
    main()
