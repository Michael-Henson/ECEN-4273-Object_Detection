import argparse
from ultralytics import YOLO
from pathlib import Path
from project_paths import dataset_config, project_path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt"
    )

    parser.add_argument(
        "--data",
        type=str,
        default="data/dataset.yaml"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=8
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cpu"
    )

    parser.add_argument(  # Required for me to get the GPU to work
        "--workers",
        type=int,
        default=0
    )

    args = parser.parse_args()

    model = YOLO(str(project_path(args.model)))

    with dataset_config(args.data) as data:
        model.train(
            data=data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device, 
            workers=args.workers, # add here
            project=str(PROJECT_ROOT / "results"),
            name=Path(args.model).stem
        )

if __name__ == "__main__":
    main()
