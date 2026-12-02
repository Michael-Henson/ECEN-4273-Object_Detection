"""Draw YOLO detections on every frame of an .mp4 and save a new .mp4."""

import argparse

import cv2
from ultralytics import YOLO

from project_paths import project_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Input video, such as clip.mp4")
    parser.add_argument("output", help="Output video, such as clip_detected.mp4")
    parser.add_argument("--model", default="results/yolo11n-11/weights/best.pt")
    parser.add_argument("--device", default="cpu", help="Inference device, such as cpu or 0")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    model = YOLO(str(project_path(args.model)))
    video = cv2.VideoCapture(args.input)
    if not video.isOpened():
        raise SystemExit(f"Could not open video: {args.input}")

    fps = video.get(cv2.CAP_PROP_FPS) or 30
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    frames = 0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        result = model.predict(frame, device=args.device, conf=args.conf, verbose=False)[0]
        writer.write(result.plot())
        frames += 1

    video.release()
    writer.release()
    print(f"Wrote {frames} frames to {args.output}")


if __name__ == "__main__":
    main()
