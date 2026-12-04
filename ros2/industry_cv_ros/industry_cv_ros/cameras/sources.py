"""Resolve public parameters and private environment into acquisition adapters."""

import os
import time
from urllib.parse import unquote, urlsplit

from robot_runtime_common.parameters import ParameterSpec


def rtsp_specs():
    return {
        "rtsp_url_main": ParameterSpec(
            "", description="Credential-free URL; use rtsp_url_env for secrets"
        ),
        "rtsp_url_env": ParameterSpec(""),
        "env_prefix": ParameterSpec("INDUSTRY_CV_CAMERA"),
        "camera_ip": ParameterSpec(""),
        "rtsp_port": ParameterSpec(0, minimum=0, maximum=65535),
        "rtsp_path": ParameterSpec(""),
        "decoder_threads": ParameterSpec(
            1,
            minimum=1,
            maximum=64,
            description="FFmpeg decoder threads; 1 avoids frame-thread buffering; requires restart",
        ),
    }


def usb_specs():
    return {
        "device": ParameterSpec(""),
        "device_env": ParameterSpec("INDUSTRY_CV_USB_DEVICE"),
        "device_index": ParameterSpec(-1, minimum=-1),
        "capture_width": ParameterSpec(0, minimum=0),
        "capture_height": ParameterSpec(0, minimum=0),
        "capture_fps": ParameterSpec(0.0, minimum=0.0),
    }


def rtsp_source(config):
    from industry_cv import CameraConfig, RTSPCamera

    public_url = config["rtsp_url_main"]
    if public_url:
        parsed = urlsplit(public_url)
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("Credentials must use rtsp_url_env, not ROS parameters")
    variable = config["rtsp_url_env"]
    url = public_url or (os.environ.get(variable, "") if variable else "")
    if variable and not url:
        raise ValueError("Configured RTSP URL environment variable is missing")
    if url:
        parsed = urlsplit(url)
        if parsed.scheme != "rtsp" or not parsed.hostname or parsed.fragment:
            raise ValueError("Invalid RTSP URL")
        path = (parsed.path or "/") + (("?" + parsed.query) if parsed.query else "")
        settings = CameraConfig(
            parsed.hostname,
            unquote(parsed.username or ""),
            unquote(parsed.password or ""),
            parsed.port or 554,
            path,
            decoder_threads=config["decoder_threads"],
        )
    else:
        prefix = config["env_prefix"]
        settings = CameraConfig(
            host=config["camera_ip"] or os.environ.get(prefix + "_HOST", ""),
            username=os.getenv(prefix + "_USERNAME", ""),
            password=os.getenv(prefix + "_PASSWORD", ""),
            port=config["rtsp_port"] or int(os.getenv(prefix + "_PORT", "554")),
            path=config["rtsp_path"] or os.getenv(prefix + "_PATH", "/"),
            decoder_threads=config["decoder_threads"],
        )
    identity = f"rtsp:{settings.host}:{settings.port}:{settings.path}"
    return RTSPCamera(settings), identity


def usb_source(config):
    from industry_cv import USBCamera, USBCameraConfig

    device = config["device"] or os.getenv(config["device_env"], "")
    if not device and config["device_index"] >= 0:
        device = config["device_index"]
    if device == "":
        raise ValueError("Select USB device by device/device_env, or explicit device_index")
    settings = USBCameraConfig(
        device,
        width=config["capture_width"] or None,
        height=config["capture_height"] or None,
        fps=config["capture_fps"] or None,
    )
    return USBCamera(settings), "usb:" + str(device)


class SimulationSource:
    """Explicit labelled simulation only; never fallback from failed hardware."""

    def __init__(self, name):
        self.name, self.sequence = name, 0

    def start(self):
        return self

    def read(self, **_):
        import cv2
        import numpy as np
        from industry_cv.core.frame import Frame

        time.sleep(1 / 30)
        self.sequence += 1
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(
            image,
            "SIMULATED " + self.name,
            (20, 220),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 220, 255),
            2,
        )
        cv2.putText(
            image, str(self.sequence), (20, 270), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2
        )
        return Frame(image, self.sequence, time.time(), time.monotonic(), 1)

    def close(self):
        pass
