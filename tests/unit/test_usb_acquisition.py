import queue
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from industry_cv import Frame, USBCamera, USBCameraConfig
from industry_cv.acquisition import usb


@pytest.mark.parametrize(
    "options",
    [
        {"device": -1},
        {"device": True},
        {"device": ""},
        {"device": 0, "width": 0},
        {"device": 0, "fps": float("nan")},
    ],
)
def test_invalid_usb_configuration(options):
    with pytest.raises(ValueError):
        USBCameraConfig(**options)


def test_construction_and_close_do_not_open_device(monkeypatch):
    monkeypatch.setattr(usb.cv2, "VideoCapture", lambda *_: pytest.fail("unexpected device open"))
    camera = USBCamera(USBCameraConfig(0))
    camera.close()
    with pytest.raises(RuntimeError, match="not started"):
        camera.read()


def test_worker_releases_camera_on_format_mismatch(monkeypatch):
    calls = []
    backend = SimpleNamespace(
        isOpened=lambda: True,
        set=lambda *_: True,
        read=lambda: (True, np.zeros((2, 2, 3), np.uint8)),
        release=lambda: calls.append("released"),
    )
    monkeypatch.setattr(usb.cv2, "VideoCapture", lambda *_: backend)
    messages = queue.Queue()
    usb._capture(USBCameraConfig(0, width=8), messages, threading.Event())
    assert calls == ["released"]
    assert isinstance(messages.get_nowait(), str)


def test_stale_frames_do_not_satisfy_read_and_images_are_copied():
    camera = USBCamera(USBCameraConfig(0))
    camera._process = SimpleNamespace(is_alive=lambda: True)
    camera._channel = queue.Queue()
    stale = Frame(np.zeros((2, 2, 3), np.uint8), 1, time.time(), time.monotonic() - 3, 1)
    camera._channel.put(stale)
    with pytest.raises(TimeoutError):
        camera.read(timeout_s=0.02, max_age_s=0.1)
    fresh = Frame(np.zeros((2, 2, 3), np.uint8), 2, time.time(), time.monotonic(), 1)
    camera._channel.put(fresh)
    received = camera.read(timeout_s=0.1, max_age_s=0.5)
    received.image[:] = 255
    assert not np.any(fresh.image)
    with pytest.raises(TimeoutError):
        camera.read(after_sequence=2, timeout_s=0.02, max_age_s=0.1)


def test_dead_worker_does_not_return_last_good_frame():
    camera = USBCamera(USBCameraConfig(0))
    camera._process = SimpleNamespace(is_alive=lambda: False)
    camera._channel = queue.Queue()
    camera._channel.put(Frame(np.zeros((2, 2, 3), np.uint8), 1, time.time(), time.monotonic(), 1))
    with pytest.raises(RuntimeError, match="exited"):
        camera.read()


def test_close_terminates_only_its_unresponsive_worker():
    calls = []
    alive = [True]
    worker = SimpleNamespace(
        join=lambda **_: calls.append("join"),
        is_alive=lambda: alive[0],
        terminate=lambda: (calls.append("terminate"), alive.__setitem__(0, False)),
        close=lambda: calls.append("close"),
    )
    camera = USBCamera(USBCameraConfig(0))
    camera._process, camera._stop = worker, threading.Event()
    camera.close()
    assert calls == ["join", "terminate", "join", "close"]
    assert camera.forced_shutdown
