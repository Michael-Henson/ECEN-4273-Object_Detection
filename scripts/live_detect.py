"""Run a trained YOLO model on a local camera or the laptop camera feed."""

import argparse
from contextlib import ExitStack
from http.client import HTTPException
from time import monotonic
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener

from project_paths import project_path


WINDOW = "Live object detection"
MAX_JPEG_BYTES = 4 * 1024 * 1024


def camera_url(value):
    url = urlsplit(value)
    if url.scheme not in ("http", "https") or not url.hostname:
        raise ValueError("--url must be an HTTP or HTTPS camera URL")
    if url.path in ("", "/", "/frame.jpg", "/frame.jpg/"):
        url = url._replace(path="/frame.jpg", query="", fragment="")
    return url.geturl()


def fetch_frame(opener, url, timeout):
    import cv2
    import numpy as np

    with opener.open(url, timeout=timeout) as response:
        if response.headers.get_content_type() != "image/jpeg":
            raise ValueError("Expected a JPEG camera frame")
        payload = response.read(MAX_JPEG_BYTES + 1)
    if not payload or len(payload) > MAX_JPEG_BYTES:
        raise ValueError("Invalid camera frame size")
    frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not decode camera frame")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path to the trained .pt checkpoint")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--url", help="Laptop camera URL, such as http://100.101.102.103:8765")
    source.add_argument("--camera", type=int, default=0, help="Local camera index (default: 0)")
    parser.add_argument("--device", default="cpu", help="Inference device, such as cpu or 0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    checkpoint = project_path(args.model)
    if not checkpoint.is_file():
        parser.error(f"Model checkpoint does not exist: {checkpoint}")
    if args.url:
        try:
            args.url = camera_url(args.url)
        except ValueError as error:
            parser.error(str(error))

    import cv2
    import numpy as np
    from ultralytics import YOLO

    model = YOLO(str(checkpoint))
    with ExitStack() as cleanup:
        if args.url:
            opener = build_opener(ProxyHandler({}))
            print(f"Connecting to laptop camera at {args.url}", flush=True)
        else:
            camera = cv2.VideoCapture(args.camera)
            cleanup.callback(camera.release)
            if not camera.isOpened():
                raise SystemExit(f"Could not open local camera {args.camera}.")

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cleanup.callback(cv2.destroyAllWindows)
        waiting = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(waiting, "Waiting for laptop camera...", (25, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        retry_at = 0
        disconnected = False

        try:
            while True:
                frame = None
                if not args.url:
                    success, frame = camera.read()
                    if not success:
                        raise SystemExit("Could not read from the local camera.")
                elif monotonic() >= retry_at:
                    try:
                        frame = fetch_frame(opener, args.url, timeout=2)
                    except (OSError, HTTPException, ValueError, cv2.error) as error:
                        if isinstance(error, HTTPError):
                            error.close()
                            if error.code == 404:
                                raise SystemExit(
                                    f"Camera URL returned 404: {args.url}\n"
                                    "Set --url to the full Camera feed URL printed on the laptop."
                                ) from None
                        if not disconnected:
                            print(f"Camera unavailable, retrying: {error}", flush=True)
                        disconnected = True
                        retry_at = monotonic() + 1
                    else:
                        if disconnected:
                            print("Camera connection restored.", flush=True)
                        disconnected = False

                if frame is None:
                    cv2.imshow(WINDOW, waiting)
                else:
                    result = model.predict(
                        frame, device=args.device, imgsz=args.imgsz, conf=args.conf, verbose=False
                    )[0]
                    cv2.imshow(WINDOW, result.plot())

                key = cv2.waitKey(30 if frame is None else 1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
