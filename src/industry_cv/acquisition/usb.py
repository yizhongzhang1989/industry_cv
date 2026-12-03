"""USB latest-frame acquisition isolated from potentially blocking camera drivers."""

import multiprocessing
import queue
import time
from dataclasses import dataclass

import cv2
import numpy as np

from ..core.frame import Frame


@dataclass(frozen=True)
class USBCameraConfig:
    device: str | int
    width: int | None = None
    height: int | None = None
    fps: float | None = None

    def __post_init__(self):
        if not (
            (type(self.device) is int and self.device >= 0)
            or (isinstance(self.device, str) and self.device.strip())
        ):
            raise ValueError("USB device must be a nonnegative index or nonempty device name")
        for value in (self.width, self.height):
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError("USB dimensions must be positive integers")
        if self.fps is not None and (
            type(self.fps) not in (int, float) or not np.isfinite(self.fps) or self.fps <= 0
        ):
            raise ValueError("USB fps must be finite and positive")


def _offer(channel, value):
    try:
        channel.put_nowait(value)
    except queue.Full:
        try:
            channel.get_nowait()
        except queue.Empty:
            pass
        try:
            channel.put_nowait(value)
        except queue.Full:
            pass


def _capture(config, channel, stop):
    """Only this child owns VideoCapture, including its release operation."""
    camera = None
    try:
        camera = cv2.VideoCapture(config.device)
        if not camera.isOpened():
            raise RuntimeError("USB camera could not be opened")
        for key, value in (
            (cv2.CAP_PROP_FRAME_WIDTH, config.width),
            (cv2.CAP_PROP_FRAME_HEIGHT, config.height),
            (cv2.CAP_PROP_FPS, config.fps),
        ):
            if value is not None and not camera.set(key, value):
                raise RuntimeError("USB camera rejected requested capture format")
        sequence = 0
        while not stop.is_set():
            ok, image = camera.read()
            if not ok or image is None:
                raise RuntimeError("USB frame read failed")
            height, width = image.shape[:2]
            if (config.width is not None and width != config.width) or (
                config.height is not None and height != config.height
            ):
                raise RuntimeError("USB image size differs from requested capture format")
            sequence += 1
            _offer(channel, Frame(image, sequence, time.time(), time.monotonic(), 1))
    except Exception:
        _offer(channel, "USB capture failed; check device and requested format")
    finally:
        if camera is not None:
            camera.release()
        # A stopped parent may no longer drain the queue. Do not retain the device
        # just to finish serializing a final frame that nobody will consume.
        if hasattr(channel, "cancel_join_thread"):
            channel.cancel_join_thread()


class USBCamera:
    """Single-consumer fresh-frame reader; construction has no device side effects.

    Does not configure focus or exposure. Close terminates an unresponsive worker
    after the grace period so driver read() cannot hang the robot's cleanup path.
    """

    def __init__(self, config: USBCameraConfig):
        self.config = config
        self._process = None
        self._channel = None
        self._stop = None
        self._frame = None
        self.last_error = None
        self.forced_shutdown = False

    def start(self):
        if self._process is not None:
            raise RuntimeError("USB camera is already started")
        context = multiprocessing.get_context("spawn")
        self._stop = context.Event()
        self._channel = context.Queue(maxsize=2)
        self._process = context.Process(
            target=_capture, args=(self.config, self._channel, self._stop), daemon=True
        )
        self._frame = None
        self.last_error = None
        self.forced_shutdown = False
        self._process.start()
        return self

    def read(self, *, after_sequence=0, timeout_s=8.0, max_age_s=0.5):
        if not all(np.isfinite(v) and v > 0 for v in (timeout_s, max_age_s)):
            raise ValueError("timeout and max age must be finite and positive")
        deadline = time.monotonic() + timeout_s
        while True:
            if self._process is None or self._channel is None:
                raise RuntimeError("USB camera is not started")
            while True:
                try:
                    value = self._channel.get_nowait()
                except queue.Empty:
                    break
                if isinstance(value, str):
                    self._frame = None
                    self.last_error = value
                    raise RuntimeError(value)
                self._frame = value
            if not self._process.is_alive():
                self._frame = None
                raise RuntimeError(self.last_error or "USB capture process exited")
            frame = self._frame
            if (
                frame is not None
                and frame.sequence > after_sequence
                and 0 <= time.monotonic() - frame.received_monotonic <= max_age_s
            ):
                return Frame(
                    frame.image.copy(),
                    frame.sequence,
                    frame.received_at_unix,
                    frame.received_monotonic,
                    frame.connection_id,
                )
            if time.monotonic() >= deadline:
                raise TimeoutError("No fresh USB frame before deadline")
            time.sleep(min(0.01, max(0, deadline - time.monotonic())))

    def close(self):
        process, channel = self._process, self._channel
        self._process = self._channel = self._frame = None
        if process is not None:
            self._stop.set()
            process.join(timeout=1)
            if process.is_alive():
                self.forced_shutdown = True
                process.terminate()
                process.join(timeout=1)
            if process.is_alive():
                process.kill()
                process.join(timeout=1)
            if process.is_alive():
                raise RuntimeError("USB capture worker could not be stopped")
            process.close()
        if channel is not None:
            channel.cancel_join_thread()
            channel.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *args):
        self.close()
