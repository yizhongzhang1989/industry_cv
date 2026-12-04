"""Shared ROS image publisher; camera-specific modules only choose source/specs."""

import json
import os
import tempfile
import time
import uuid
from array import array
from pathlib import Path

import cv2
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from robot_runtime_common.parameters import ParameterSpec
from robot_status_redis.mirror import create_mirror
from robot_status_redis.parameters import configure
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String
from std_srvs.srv import Trigger

from .session import CameraSession
from .sources import SimulationSource
from .web import CameraWeb


def common_specs(kind):
    return {
        "camera_name": ParameterSpec("camera_" + kind),
        "mode": ParameterSpec("hardware", choices=("hardware", "sim")),
        "frame_id": ParameterSpec("camera_optical"),
        "ros_topic_name": ParameterSpec("image_raw"),
        "health_topic": ParameterSpec("health"),
        "freshness_s": ParameterSpec(1.0, minimum=0.01),
        "startup_timeout_s": ParameterSpec(30.0, minimum=0.1),
        "publish_hz": ParameterSpec(
            0.0,
            mutable=True,
            persist=True,
            minimum=0.0,
            maximum=120.0,
            description="0 publishes each fresh frame; otherwise an upper rate limit",
        ),
        "publish_ros_image": ParameterSpec(True, mutable=True, persist=True),
        "image_reliability": ParameterSpec("best_effort", choices=("best_effort", "reliable")),
        "stream_fps": ParameterSpec(25.0, mutable=True, persist=True, minimum=1.0, maximum=120.0),
        "jpeg_quality": ParameterSpec(75, mutable=True, persist=True, minimum=1, maximum=100),
        "max_width": ParameterSpec(800, mutable=True, persist=True, minimum=0, maximum=16384),
        "server_host": ParameterSpec("127.0.0.1"),
        "server_port": ParameterSpec(0, minimum=0, maximum=65535),
        "snapshots_dir": ParameterSpec(""),
    }


class CameraNode(Node):
    def __init__(self, kind, source_factory, source_specs):
        super().__init__("camera_node_" + kind)
        self.config = configure(self, {**common_specs(kind), **source_specs})
        self.session = self.web = self.latest_snapshot = None
        self.mirror = None
        self._published_sequence = 0
        self._next_publish = 0.0
        self._fatal_error = False
        try:
            self.mirror = create_mirror(self, self.config, ttl_s=self.config["freshness_s"])

            def factory():
                if self.config["mode"] == "sim":
                    identity = (
                        "sim:"
                        + os.getenv("ROS_DOMAIN_ID", "0")
                        + ":"
                        + self.get_fully_qualified_name()
                    )
                    return SimulationSource(self.config["camera_name"]), identity
                return source_factory(self.config)

            self.session = CameraSession(
                factory,
                freshness_s=self.config["freshness_s"],
                startup_timeout_s=self.config["startup_timeout_s"],
            )
            reliability = (
                ReliabilityPolicy.RELIABLE
                if self.config["image_reliability"] == "reliable"
                else ReliabilityPolicy.BEST_EFFORT
            )
            qos = QoSProfile(depth=1, reliability=reliability)
            self.raw = self.create_publisher(Image, self.config["ros_topic_name"], qos)
            self.jpeg = self.create_publisher(
                CompressedImage, self.config["ros_topic_name"] + "/compressed", qos
            )
            self.health = self.create_publisher(String, self.config["health_topic"], 1)
            self.create_service(Trigger, "~/take_snapshot", self._snapshot_service)
            self.create_service(Trigger, "~/restart", self._restart_service)
            self.create_service(Trigger, "~/start", self._start_service)
            self.create_service(Trigger, "~/stop", self._stop_service)
            self.session.start()
            if self.config["server_port"]:
                self.web = CameraWeb(self, self.config["server_host"], self.config["server_port"])
            self.create_timer(0.005, self._publish)
            self.create_timer(0.2, self._health)
        except Exception:
            self.close()
            self.destroy_node()
            raise

    def status(self):
        return {
            **self.session.status(),
            "id": self.config["camera_name"],
            "mode": self.config["mode"],
            "parameter_store_error": self.config.last_store_error,
        }

    def _health(self):
        status = self.status()
        status["state_store_error"] = self.mirror.error if self.mirror else None
        self.health.publish(String(data=json.dumps(status, allow_nan=False)))
        if self.mirror:
            self.mirror.publish(status)
        if self.session.failed_startup:
            self._fatal_error = True
            self.get_logger().error("Camera did not provide a fresh frame before its deadline")
            rclpy.try_shutdown(context=self.context)

    def _publish(self):
        started = time.monotonic()
        if not self.config["publish_ros_image"] or started < self._next_publish:
            return
        latest = self.session.latest(self._published_sequence)
        if latest is None:
            return
        sequence, frame = latest
        pixels = frame.image
        message = Image()
        message.header.frame_id = self.config["frame_id"]
        seconds, nanoseconds = divmod(int(frame.received_at_unix * 1_000_000_000), 1_000_000_000)
        message.header.stamp.sec, message.header.stamp.nanosec = seconds, nanoseconds
        message.height, message.width = pixels.shape[:2]
        message.encoding, message.is_bigendian = "bgr8", 0
        message.step = message.width * 3
        message.data = array("B", pixels.tobytes())
        self.raw.publish(message)
        ok, encoded = cv2.imencode(
            ".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, self.config["jpeg_quality"]]
        )
        if ok:
            self.jpeg.publish(
                CompressedImage(header=message.header, format="jpeg", data=encoded.tobytes())
            )
        self._published_sequence = sequence
        hz = self.config["publish_hz"]
        self._next_publish = started + (1 / hz if hz else 0)

    def set_publish(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("enable must be boolean")
        result = self.set_parameters_atomically([Parameter("publish_ros_image", value=enabled)])
        if not result.successful:
            raise ValueError("Parameter change rejected")

    def snapshot(self):
        latest = self.session.latest()
        if latest is None:
            raise RuntimeError("No fresh camera frame available")
        sequence, frame = latest
        directory = self.config["snapshots_dir"] or str(
            Path(tempfile.gettempdir()) / f"industry-cv-snapshots-{os.getuid()}"
        )
        root = Path(directory).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        name = f"snapshot_{time.time_ns()}_{uuid.uuid4().hex[:8]}.jpg"
        ok, jpeg = cv2.imencode(
            ".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, self.config["jpeg_quality"]]
        )
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        path = root / name
        with path.open("xb") as output:
            output.write(jpeg.tobytes())
        path.with_suffix(".json").write_text(
            json.dumps(
                {
                    "camera": self.get_fully_qualified_name(),
                    "mode": self.config["mode"],
                    "sequence": sequence,
                    "received_unix": frame.received_at_unix,
                    "frame_id": self.config["frame_id"],
                    "width": frame.image.shape[1],
                    "height": frame.image.shape[0],
                    "timestamp_semantics": "host image receipt, not exposure",
                }
            ),
            encoding="utf-8",
        )
        self.latest_snapshot = path
        return {"status": "success", "filename": name, "path": str(path), "sequence": sequence}

    def _snapshot_service(self, request, response):
        try:
            response.message = json.dumps(self.snapshot())
            response.success = True
        except (RuntimeError, OSError):
            response.success, response.message = False, "Snapshot unavailable"
        return response

    def _command(self, command, response):
        self.session.command(command)
        response.success, response.message = True, "Accepted; check health for completion"
        return response

    def _restart_service(self, request, response):
        return self._command("restart", response)

    def _start_service(self, request, response):
        return self._command("start", response)

    def _stop_service(self, request, response):
        return self._command("stop", response)

    def close(self):
        if self.web:
            self.web.close()
        if self.session:
            self.session.close()
        if self.mirror:
            self.mirror.close()
        if self.config:
            self.config.close()
            if self.config.store:
                self.config.store.backend.close()


def run(kind, source_factory, source_specs, args=None):
    rclpy.init(args=args)
    node = None
    failed = False
    try:
        node = CameraNode(kind, source_factory, source_specs)
        rclpy.spin(node)
        failed = node._fatal_error
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node:
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()
    if failed:
        raise SystemExit(1)
