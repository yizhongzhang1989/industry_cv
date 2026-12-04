"""Real DDS and HTTP lifecycle; explicit simulation is not hardware evidence."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import uuid

import pytest

if os.getenv("ROBOT_TEST_ROS") != "1":
    pytest.skip("Set ROBOT_TEST_ROS=1 in an isolated DDS domain", allow_module_level=True)

import cv2
import numpy as np
import rclpy
from rcl_interfaces.msg import Parameter, ParameterValue
from rcl_interfaces.srv import SetParametersAtomically
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String
from std_srvs.srv import Trigger


@pytest.mark.parametrize("kind", ["rtsp", "usb"])
def test_camera_nodes_publish_configure_preview_and_recover(kind, tmp_path):
    assert os.getenv("ROS_LOCALHOST_ONLY") == "1"
    assert int(os.getenv("ROS_DOMAIN_ID", "0")) not in (0, 42)
    namespace = "/cv_" + uuid.uuid4().hex[:8]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = tmp_path / "camera.json"
    config.write_text(
        json.dumps(
            {
                "nodes": {
                    namespace + "/camera": {
                        "mode": "sim",
                        "camera_name": kind,
                        "publish_hz": 5.0,
                        "server_port": port,
                        "max_width": 320,
                        "snapshots_dir": str(tmp_path / "snapshots"),
                    }
                }
            }
        )
    )
    rclpy.init()
    probe = rclpy.create_node("camera_probe_" + uuid.uuid4().hex[:8])
    images, states = [], []
    probe.create_subscription(
        Image, namespace + "/image_raw", images.append, qos_profile_sensor_data
    )
    probe.create_subscription(
        String, namespace + "/health", lambda msg: states.append(json.loads(msg.data)), 1
    )
    log = (tmp_path / "node.log").open("w+")
    child = subprocess.Popen(
        [
            "ros2",
            "launch",
            "industry_cv_ros",
            "camera_node_" + kind + ".launch.py",
            "config_file:=" + str(config),
            "name:=camera",
            "namespace:=" + namespace,
            "python:=" + sys.executable,
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
    )

    def wait(predicate, seconds=5):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if predicate():
                return
            if child.poll() is not None:
                log.seek(0)
                raise AssertionError(log.read())
            rclpy.spin_once(probe, timeout_sec=0.02)
        raise AssertionError("Condition timed out")

    def service(name, service_type, request):
        client = probe.create_client(service_type, namespace + "/camera/" + name)
        assert client.wait_for_service(timeout_sec=3)
        future = client.call_async(request)
        wait(future.done)
        result = future.result()
        probe.destroy_client(client)
        return result

    def http(path, data=None):
        body = json.dumps(data).encode() if data is not None else None
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}" + path,
            data=body,
            headers={"Content-Type": "application/json"},
        )
        return urllib.request.urlopen(req, timeout=3)

    try:
        wait(lambda: len(images) >= 8 and states and states[-1]["ready"])
        stamps = [msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9 for msg in images]
        assert all(b - a > 0.15 for a, b in zip(stamps, stamps[1:]))
        assert images[-1].width == 640 and images[-1].encoding == "bgr8"
        assert states[-1]["mode"] == "sim"
        with http("/video_feed") as response:
            assert response.readline().strip() == b"--frame"
            response.readline()
            length = int(response.readline().split(b":")[1])
            response.readline()
            preview = cv2.imdecode(
                np.frombuffer(response.read(length), dtype=np.uint8), cv2.IMREAD_COLOR
            )
            assert preview.shape[1] == 320
        snapshot = service("take_snapshot", Trigger, Trigger.Request())
        assert snapshot.success
        metadata = list((tmp_path / "snapshots").glob("*.json"))
        assert json.loads(metadata[0].read_text())["mode"] == "sim"
        rejected = service(
            "set_parameters_atomically",
            SetParametersAtomically,
            SetParametersAtomically.Request(
                parameters=[
                    Parameter(name="publish_hz", value=ParameterValue(type=3, double_value=-1.0))
                ]
            ),
        )
        assert not rejected.result.successful
        stopped = service("stop", Trigger, Trigger.Request())
        assert stopped.success
        wait(lambda: states and not states[-1]["ready"])
        assert not service("take_snapshot", Trigger, Trigger.Request()).success
        assert service("restart", Trigger, Trigger.Request()).success
        wait(lambda: states[-1]["ready"])
        with http("/ros_image_publish", {"enable": False}) as response:
            assert not json.load(response)["enabled"]
        # Drain samples that were already in flight before disabling publishing.
        deadline = time.monotonic() + 0.3
        while time.monotonic() < deadline:
            rclpy.spin_once(probe, timeout_sec=0.02)
        count = len(images)
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            rclpy.spin_once(probe, timeout_sec=0.02)
        assert len(images) == count
        with http("/ros_image_publish", {"enable": True}) as response:
            assert json.load(response)["enabled"]
        wait(lambda: len(images) > count)
    finally:
        child.send_signal(signal.SIGINT)
        child.wait(timeout=15)
        probe.destroy_node()
        rclpy.shutdown()
        log.close()
