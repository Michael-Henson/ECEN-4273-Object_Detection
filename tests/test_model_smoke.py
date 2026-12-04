"""The trained model loads and finds people in a sample image."""

from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def test_model_detects_people():
    model = YOLO(str(ROOT / "results" / "yolo11n-freeze10" / "weights" / "best.pt"))
    result = model.predict(str(ROOT / "bus.jpg"), device="cpu", verbose=False)[0]
    people = [c for c in result.boxes.cls if model.names[int(c)] == "person"]
    assert len(people) >= 2
