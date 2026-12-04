"""Local camera preview and controls; HTTP threads never own acquisition devices."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import urlsplit

import cv2


class CameraWeb:
    def __init__(self, camera, host, port):
        self.stop = threading.Event()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def respond(self, code, payload, mime="application/json"):
                body = (
                    payload
                    if isinstance(payload, bytes)
                    else json.dumps(payload, allow_nan=False).encode()
                )
                self.send_response(code)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = urlsplit(self.path).path
                try:
                    if path == "/":
                        self.respond(
                            200,
                            files("industry_cv").joinpath("profiles/ros/camera.html").read_bytes(),
                            "text/html; charset=utf-8",
                        )
                    elif path == "/status":
                        self.respond(200, camera.status())
                    elif path == "/ros_image_publish":
                        self.respond(
                            200,
                            {"status": "success", "enabled": camera.config["publish_ros_image"]},
                        )
                    elif path == "/download_snapshot" and camera.latest_snapshot:
                        self.respond(200, camera.latest_snapshot.read_bytes(), "image/jpeg")
                    elif path == "/video_feed":
                        self.video()
                    else:
                        self.respond(404, {"status": "error", "message": "Resource unavailable"})
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def video(self):
                if camera.session.latest() is None:
                    self.respond(503, {"status": "error", "message": "No fresh camera frame"})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                sequence = 0
                next_send = 0.0
                while not owner.stop.is_set():
                    if owner.stop.wait(max(0.0, next_send - time.monotonic())):
                        break
                    current = camera.session.wait_latest(sequence)
                    started = time.monotonic()
                    if current:
                        sequence, frame = current
                        pixels = frame.image
                        max_width = camera.config["max_width"]
                        if max_width and pixels.shape[1] > max_width:
                            pixels = cv2.resize(
                                pixels,
                                (
                                    max_width,
                                    max(1, round(pixels.shape[0] * max_width / pixels.shape[1])),
                                ),
                            )
                        ok, jpeg = cv2.imencode(
                            ".jpg",
                            pixels,
                            [cv2.IMWRITE_JPEG_QUALITY, camera.config["jpeg_quality"]],
                        )
                        if ok:
                            data = jpeg.tobytes()
                            self.wfile.write(
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(data)).encode()
                                + b"\r\n\r\n"
                                + data
                                + b"\r\n"
                            )
                            self.wfile.flush()
                        next_send = started + 1 / camera.config["stream_fps"]

            def do_POST(self):
                origin = self.headers.get("Origin")
                if (
                    origin and origin != "http://" + self.headers.get("Host", "")
                ) or self.headers.get("Sec-Fetch-Site") == "cross-site":
                    self.respond(403, {"status": "error", "message": "Cross-origin write rejected"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 <= length <= 4096:
                        raise ValueError("Invalid request length")
                    data = json.loads(self.rfile.read(length) or b"{}")
                    path = urlsplit(self.path).path
                    if path in {"/start", "/stop", "/restart"}:
                        camera.session.command(path[1:])
                        self.respond(
                            202, {"status": "accepted", "message": "Check /status for completion"}
                        )
                    elif path == "/snapshot":
                        self.respond(200, camera.snapshot())
                    elif path == "/ros_image_publish":
                        enabled = data.get("enable", not camera.config["publish_ros_image"])
                        camera.set_publish(enabled)
                        self.respond(200, {"status": "success", "enabled": enabled})
                    else:
                        self.respond(404, {"status": "error", "message": "Unknown endpoint"})
                except (ValueError, RuntimeError, OSError, TypeError):
                    self.respond(
                        409,
                        {
                            "status": "error",
                            "message": "Request rejected or no fresh frame available",
                        },
                    )

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
