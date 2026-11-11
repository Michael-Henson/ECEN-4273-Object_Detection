import argparse
from ultralytics import YOLO
from project_paths import ROOT, dataset_config, project_path

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument(
        "--data",
        default="data/dataset.yaml"
    )
    parser.add_argument(
        "--device",
        default="cpu"
    )

    args = parser.parse_args()

    model = YOLO(str(project_path(args.model)))

    with dataset_config(args.data) as data:
        metrics = model.val(
            data=data,
            split=args.split,
            device=args.device,
            project=str(ROOT / "results"),
            name="evaluation"
        )

    print("\nEvaluation Results")
    print("------------------")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall:    {metrics.box.mr:.4f}")
    print(f"mAP50:     {metrics.box.map50:.4f}")
    print(f"mAP50-95:  {metrics.box.map:.4f}")

if __name__ == "__main__":
    main()
