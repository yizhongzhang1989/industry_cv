"""One exclusive camera owner with a bounded fresh-frame cache and command queue."""

import fcntl
import hashlib
import os
import tempfile
import threading
import time
from pathlib import Path


class CameraSession:
    def __init__(self, factory, *, freshness_s, startup_timeout_s):
        self.factory = factory
        self.freshness_s, self.startup_timeout_s = freshness_s, startup_timeout_s
        self.condition = threading.Condition()
        self._stop = threading.Event()
        self._thread = None
        self._source = self._frame = self._lock_file = None
        self._desired = "start"
        self.sequence = 0
        self.error = None
        self.failed_startup = False
        self.running = False
        self._identity = None

    def start(self):
        if self._thread is not None:
            raise RuntimeError("Camera session already started")
        self._source, self._identity = self.factory()
        # Match the existing station lock convention during migration. The identity
        # is hashed; URLs and credentials are never written to lock files.
        root = Path(tempfile.gettempdir()) / f"station-runtime-{os.getuid()}"
        root.mkdir(mode=0o700, exist_ok=True)
        if root.is_symlink() or root.stat().st_uid != os.getuid():
            raise RuntimeError("Invalid camera lock directory")
        path = root / (hashlib.sha256(self._identity.encode()).hexdigest() + ".lock")
        self._lock_file = path.open("a+")
        try:
            fcntl.flock(self._lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock_file.close()
            self._lock_file = None
            raise RuntimeError("Camera already owned by another process") from None
        self._thread = threading.Thread(target=self._run, name="camera-session", daemon=True)
        self._thread.start()

    def command(self, command):
        if command not in {"start", "stop", "restart"}:
            raise ValueError("Unsupported camera command")
        with self.condition:
            if command == "start" and self.running:
                return
            self._desired = command
            # Immediately make stopped/restarting data unavailable to all consumers.
            self._frame = None
            self.condition.notify_all()

    def latest(self, after_sequence=0):
        with self.condition:
            frame = self._frame
            if (
                frame is None
                or self.sequence <= after_sequence
                or not 0 <= time.monotonic() - frame.received_monotonic < self.freshness_s
            ):
                return None
            return self.sequence, frame

    def status(self):
        with self.condition:
            frame = self._frame
            age = time.monotonic() - frame.received_monotonic if frame else None
            return {
                "ready": self.running and age is not None and 0 <= age < self.freshness_s,
                "is_running": self.running,
                "sequence": self.sequence,
                "received_unix": frame.received_at_unix if frame else 0.0,
                "age_s": age,
                "error": self.error,
                "timestamp_semantics": "host image receipt, not exposure",
            }

    def wait_latest(self, after_sequence=0, timeout_s=0.2):
        """Wake on a new frame without a polling interval or per-viewer queue."""
        with self.condition:
            self.condition.wait_for(
                lambda: self._stop.is_set() or self.latest(after_sequence) is not None,
                timeout=timeout_s,
            )
            return None if self._stop.is_set() else self.latest(after_sequence)

    def _run(self):
        deadline = time.monotonic() + self.startup_timeout_s
        ever_received = False
        source_sequence = 0
        try:
            while not self._stop.is_set():
                with self.condition:
                    command, self._desired = self._desired, None
                if command in {"restart", "stop"} and self.running:
                    self._source.close()
                    self.running = False
                    self._frame = None
                if command in {"start", "restart"} and not self.running:
                    self._source.start()
                    self.running = True
                    source_sequence = 0
                    deadline = time.monotonic() + self.startup_timeout_s
                    ever_received = False
                if not self.running:
                    self._stop.wait(0.05)
                    continue
                try:
                    frame = self._source.read(
                        after_sequence=source_sequence, timeout_s=0.15, max_age_s=self.freshness_s
                    )
                    source_sequence = frame.sequence
                    with self.condition:
                        if self._desired is None:
                            self.sequence += 1
                            self._frame = frame
                            self.error = None
                            self.condition.notify_all()
                    ever_received = True
                except TimeoutError:
                    self.error = "Waiting for fresh camera frame"
                except RuntimeError:
                    self._frame = None
                    self.error = "Camera unavailable; reconnecting"
                    self._source.close()
                    self.running = False
                    if not self._stop.wait(0.5):
                        self._source.start()
                        self.running = True
                        source_sequence = 0
                if not ever_received and time.monotonic() > deadline:
                    self.failed_startup = True
                    break
        except Exception:
            # Acquisition exceptions may include private URLs. Do not expose text.
            self.error = "Camera acquisition failed"
            self.failed_startup = True
        finally:
            try:
                if self._source:
                    self._source.close()
            except Exception:
                self.error = "Camera backend did not stop cleanly"
            self.running = False
            self._frame = None
            with self.condition:
                self.condition.notify_all()

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=12)
            if self._thread.is_alive():
                raise RuntimeError("Camera worker failed to stop")
        if self._lock_file:
            self._lock_file.close()
            self._lock_file = None
