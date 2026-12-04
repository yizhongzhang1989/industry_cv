import time
import uuid

import pytest
from industry_cv_ros.cameras.session import CameraSession
from industry_cv_ros.cameras.sources import (
    rtsp_source,
    rtsp_specs,
    usb_source,
    usb_specs,
)


def test_rtsp_credentials_stay_in_environment(monkeypatch):
    values = {name: spec.default for name, spec in rtsp_specs().items()}
    values["rtsp_url_main"] = "rtsp://name:private-password@camera.local/stream"
    with pytest.raises(ValueError) as error:
        rtsp_source(values)
    assert "private-password" not in str(error.value)
    values["rtsp_url_main"] = ""
    values["rtsp_url_env"] = "TEST_CAMERA_PRIVATE_URL"
    monkeypatch.setenv(
        "TEST_CAMERA_PRIVATE_URL", "rtsp://name:private-password@camera.local/stream?channel=1"
    )
    camera, identity = rtsp_source(values)
    assert camera.config.decoder_threads == 1
    assert camera.config.password == "private-password"
    assert camera.config.path == "/stream?channel=1"
    assert "private-password" not in identity
    assert "private-password" not in repr(camera.config)


def test_missing_usb_device_does_not_open_default_camera(monkeypatch):
    values = {name: spec.default for name, spec in usb_specs().items()}
    monkeypatch.delenv(values["device_env"], raising=False)
    with pytest.raises(ValueError, match="Select USB device"):
        usb_source(values)


def test_camera_failure_has_no_frames_and_exclusive_owner_remains_until_close():
    class NoFrames:
        def start(self):
            pass

        def read(self, **kwargs):
            time.sleep(0.01)
            raise TimeoutError("Camera absent")

        def close(self):
            pass

    identity = "test-failure:" + uuid.uuid4().hex

    def factory():
        return NoFrames(), identity

    first = CameraSession(factory, freshness_s=0.1, startup_timeout_s=0.05)
    second = CameraSession(factory, freshness_s=0.1, startup_timeout_s=0.05)
    first.start()
    try:
        with pytest.raises(RuntimeError, match="already owned"):
            second.start()
        deadline = time.monotonic() + 2
        while not first.failed_startup and time.monotonic() < deadline:
            time.sleep(0.01)
        assert first.failed_startup
        assert first.latest() is None
        assert not first.status()["ready"]
    finally:
        first.close()
    second.start()
    second.close()


def test_decoder_threads_apply_to_environment_and_url_sources(monkeypatch):
    values = {name: spec.default for name, spec in rtsp_specs().items()}
    values.update(env_prefix="TEST_LOW_LATENCY", decoder_threads=2)
    monkeypatch.setenv("TEST_LOW_LATENCY_HOST", "camera.local")
    camera, _ = rtsp_source(values)
    assert camera.config.decoder_threads == 2
    values["rtsp_url_main"] = "rtsp://camera.local/stream"
    camera, _ = rtsp_source(values)
    assert camera.config.decoder_threads == 2


def test_preview_waits_for_new_frame_and_skips_backlog():
    import threading

    import numpy as np
    from industry_cv import Frame

    session = CameraSession(None, freshness_s=0.5, startup_timeout_s=1)
    assert session.wait_latest(timeout_s=0.01) is None
    result = []
    waiter = threading.Thread(target=lambda: result.append(session.wait_latest(timeout_s=1)))
    waiter.start()
    pixels = np.zeros((2, 2, 3), dtype=np.uint8)
    with session.condition:
        session.sequence = 4
        session._frame = Frame(pixels, 4, time.time(), time.monotonic(), 1)
        session.condition.notify_all()
    waiter.join(timeout=1)
    assert not waiter.is_alive() and result[0][0] == 4
    assert session.wait_latest(after_sequence=4, timeout_s=0.01) is None
    # Several frames arrived while a slow HTTP viewer was sending. Only the
    # newest one should be returned, never an intervening frame from a queue.
    with session.condition:
        session.sequence = 9
        session._frame = Frame(pixels, 9, time.time(), time.monotonic(), 1)
        session.condition.notify_all()
    assert session.wait_latest(after_sequence=4)[0] == 9
    session.close()
    assert session.wait_latest() is None
