import argparse
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--data",
        default="data/dataset.yaml"
    )
    parser.add_argument(
        "--device",
        default="cpu"
    )

    args = parser.parse_args()

    model = YOLO(args.model)

    metrics = model.val(
        data=args.data,
        split="test",
        device=args.device,
        project="results",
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