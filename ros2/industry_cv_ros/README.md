# industry_cv_ros

Optional ROS 2 package for reusable cameras. The `industry_cv` core remains ROS-free.
`camera_node_rtsp` and `camera_node_usb` are directly launchable executables; neither
depends on the station repository. Acquisition uses `industry_cv.acquisition` and
the common `Frame` contract. `cameras/base.py` owns publishing/services, `session.py`
owns exclusive acquisition, `web.py` serves preview, and `sources.py` resolves each
camera type. Add a new source factory/specs and a thin entry point for future types.

Install the core `industry-cv` Python package and toolkit's `robot_runtime_common`
and `robot_status_redis` packages in the node's Python environment. Build these ROS
packages and `robot_status_interfaces` with colcon, then source the install overlay.

```bash
ros2 launch industry_cv_ros camera_node_rtsp.launch.py \
  config_file:=/path/to/cameras.yaml name:=wrist namespace:=/cell
# If Python dependencies are in a venv, add python:=/path/to/venv/bin/python.
ros2 run industry_cv_ros camera_node_usb --ros-args \
  -p device:=/dev/v4l/by-id/your-camera -p server_port:=8011
```

```yaml
nodes:
  /cell/wrist:
    camera_name: wrist
    mode: hardware
    frame_id: wrist_optical
    env_prefix: WRIST_CAMERA
    rtsp_path: /stream0
    server_port: 8010
    publish_hz: 5.0
    parameter_store: none
```

RTSP supports a credential-free `rtsp_url_main`, or `rtsp_url_env` naming an
environment variable containing the full private URL. Otherwise use `env_prefix`
(default `INDUSTRY_CV_CAMERA`) with `_HOST`, `_USERNAME`, `_PASSWORD`, `_PORT`,
`_PATH`. Explicit `camera_ip`, nonzero `rtsp_port` and nonempty `rtsp_path` override
those environment fields. Credentials in public ROS URL parameters are rejected.
RTSP uses FFmpeg TCP with `fflags=nobuffer`, `flags=low_delay`, and
`decoder_threads=1` by default, matching the reference's low-delay intent without
the CPU-dependent frame-thread queue. Threads are set at open and verified by
readback; `decoder_threads` (1–64) requires restart. A larger value may trade
latency for throughput. This does not change camera encoding, resolution or
exposure. A fresh host receipt timestamp is not an end-to-end latency measurement.
USB accepts `device`, `device_env` (default `INDUSTRY_CV_USB_DEVICE`) or explicit
`device_index`; stable `/dev/v4l/by-id/` paths are recommended. Optional
`capture_width`, `capture_height`, `capture_fps` are validated by acquisition.
Nothing opens hardware on import. Explicit `mode: sim` publishes visibly labelled
simulation images and never falls back to hardware. Hardware failure never creates
synthetic successful images.

All configuration uses `robot_runtime_common` (`config_file`, `config_key`,
`config_root`, ROS overrides). Mutable/persistable parameters are `publish_hz`
(0 means every new frame), `publish_ros_image`, `stream_fps`, `jpeg_quality` and
`max_width`. Identity, source, topics, capture format and server address require
restart. Redis persistence is opt-in via `parameter_store: redis`; explicit file
and ROS values take precedence over saved values. Read with `ros2 param get`, set
with `ros2 param set`, export accepted parameters with `ros2 param dump`.

Relative `image_raw` (`sensor_msgs/Image`, bgr8), `image_raw/compressed` and `health`
topics default to the node namespace. Set `ros_topic_name`/`health_topic` or remap
them per camera. Image QoS is volatile, depth 1, best effort by default; select
`image_reliability: reliable` for reference-compatible reliable subscribers.
Only new, fresh frames are published. Publish rate uses a monotonic deadline;
ROS discovery wakeups cannot increase it. Timestamps mean host image receipt,
not exposure. `freshness_s` bounds frame age; `startup_timeout_s` bounds first
frame wait. Health distinguishes connected acquisition from fresh images.

Private Trigger services `~/take_snapshot`, `~/start`, `~/stop`, `~/restart` avoid
global service-name collisions when adding devices. Remap to the reference
`/<camera_name>/take_snapshot` and `/restart_<camera_name>_node` if needed. Start/
restart acknowledge acceptance; use health for actual readiness. Snapshots save
full-resolution JPEG and a JSON sidecar with mode, sequence, frame and timestamp
into `snapshots_dir` or a user-specific temporary directory. Stale/stopped frames
cannot be saved. Stop/restart clear cached frames immediately.

Set `server_port` to enable the bundled local web page (default 0, disabled to
avoid multi-camera port conflicts). `server_host` defaults to 127.0.0.1. Preserved
reference routes: `/video_feed`, `/status`, POST `/start`, `/stop`, `/restart`,
`/snapshot`, `/download_snapshot`, GET/POST `/ros_image_publish` (`enable: bool`).
Preview waits for frame notifications and skips intermediate frames for slow
viewers; `stream_fps` is an upper limit, not a periodic polling delay.
`stream_fps`, `jpeg_quality`, `max_width` bound preview cost; raw ROS image size
remains unchanged. The page labels unavailable frames rather than recycling an
old image. Web controls never instantiate a second acquisition source.

Reference: `robot_dc/camera_node`, commit `94d4030db170edaa986b8d1243fd8ae27d45cffd`.
The actual referenced code uses a single main RTSP stream; unused README claims
about main/sub stream switching are not implemented there. This package preserves
the implemented preview, stream controls, snapshots, restart and ROS publish
toggle. Necessary changes remove embedded/logged credentials, guessed fallback
resolutions, unbounded camera threads and stale-image success; service names and
HTTP defaults support multiple independently added cameras.
