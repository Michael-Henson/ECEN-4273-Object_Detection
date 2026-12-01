"""Serve the laptop camera's latest JPEG over a private network."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread


class CameraServer(ThreadingHTTPServer):
    frame = None


class FrameHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/frame.jpg":
            self.send_error(404)
            return

        frame = self.server.frame
        if frame is None:
            self.send_error(503, "Camera frame unavailable")
            return

        try:
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(frame)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(frame)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_request(self, code="-", size="-"):
        if str(code) != "200":
            super().log_request(code, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", required=True, help="Laptop's Tailscale IPv4 address")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    import cv2

    camera = cv2.VideoCapture(args.camera)
    try:
        if not camera.isOpened():
            raise SystemExit(f"Could not open camera {args.camera}.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        try:
            server = CameraServer((args.bind, args.port), FrameHandler)
        except OSError as error:
            raise SystemExit(f"Could not start camera server: {error}") from error

        with server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                print(f"Camera feed: http://{args.bind}:{server.server_port}/frame.jpg", flush=True)
                while True:
                    success, frame = camera.read()
                    if not success:
                        raise SystemExit("Could not read from the camera. Restart after checking it.")
                    encoded, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    server.frame = jpeg.tobytes() if encoded else None
            except KeyboardInterrupt:
                pass
            finally:
                server.shutdown()
                worker.join()
    finally:
        camera.release()


if __name__ == "__main__":
    main()
