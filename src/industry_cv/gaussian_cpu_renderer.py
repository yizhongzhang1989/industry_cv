"""Deterministic CPU reference rendering of standard SH0–SH3 Gaussian PLYs."""

import hashlib
from numbers import Integral, Real
from pathlib import Path
import time

import numpy as np

from .gaussian_camera_renderer import _camera_parameters

_C0 = 0.2820947917738781


def _positive(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _load(path, maximum):
    """Read one vertex-only PLY, retaining its byte identity and named field order."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        lines = []
        for _ in range(256):
            raw = stream.readline(4096)
            digest.update(raw)
            lines.append(raw.decode("ascii").strip())
            if lines[-1] == "end_header":
                break
        else:
            raise ValueError("Gaussian PLY header missing or too long")
        if lines[0] != "ply":
            raise ValueError("not a PLY file")
        elements = [s.split() for s in lines if s.startswith("element ")]
        if len(elements) != 1 or len(elements[0]) != 3 or elements[0][1] != "vertex":
            raise ValueError("renderer requires a vertex-only Gaussian PLY")
        count = int(elements[0][2])
        if not 0 < count <= maximum:
            raise ValueError("Gaussian count exceeds max_gaussians or is empty")
        properties = [s.split() for s in lines if s.startswith("property ")]
        if any(len(p) != 3 or p[1] not in ("float", "float32") for p in properties):
            raise ValueError("Gaussian properties must be scalar float32")
        names = [p[2] for p in properties]
        required = {"x", "y", "z", "opacity"} | {
            f"{prefix}_{i}"
            for prefix, size in [("f_dc", 3), ("scale", 3), ("rot", 4)]
            for i in range(size)
        }
        if len(names) != len(set(names)) or not required <= set(names):
            raise ValueError("duplicate or missing Gaussian fields")
        rest = {s for s in names if s.startswith("f_rest_")}
        if len(rest) not in (0, 9, 24, 45) or rest != {f"f_rest_{i}" for i in range(len(rest))}:
            raise ValueError("Gaussian SH fields must describe complete degrees 0 through 3")
        formats = [s for s in lines if s.startswith("format ")]
        if formats == ["format binary_little_endian 1.0"]:
            raw = stream.read(count * len(names) * 4)
            digest.update(raw)
            if len(raw) != count * len(names) * 4:
                raise ValueError("truncated Gaussian data")
            values = np.frombuffer(raw, dtype="<f4").reshape(count, len(names))
        elif formats == ["format ascii 1.0"]:
            values = np.empty((count, len(names)), dtype=np.float64)
            for row in range(count):
                raw = stream.readline(16384)
                digest.update(raw)
                fields = raw.split()
                if len(fields) != len(names):
                    raise ValueError("incomplete Gaussian data")
                values[row] = [float(x) for x in fields]
        else:
            raise ValueError("unsupported Gaussian PLY format")
        trailing = stream.read(1)
        if trailing:
            raise ValueError("unexpected trailing Gaussian data")
    if not np.isfinite(values).all():
        raise ValueError("nonfinite Gaussian data")
    return (
        {name: values[:, i].astype(float) for i, name in enumerate(names)},
        digest.hexdigest(),
        len(rest),
    )


def _basis(direction, degree):
    x, y, z = direction.T
    z2, fc, fs = z * z, x * x - y * y, 2 * x * y
    terms = [np.full(len(x), _C0)]
    if degree >= 1:
        terms += [-0.48860251190292 * y, 0.48860251190292 * z, -0.48860251190292 * x]
    if degree >= 2:
        terms += [
            0.5462742152960395 * fs,
            -1.092548430592079 * z * y,
            0.9461746957575601 * z2 - 0.3153915652525201,
            -1.092548430592079 * z * x,
            0.5462742152960395 * fc,
        ]
    if degree >= 3:
        terms += [
            -0.5900435899266435 * (x * fs + y * fc),
            1.445305721320277 * z * fs,
            (-2.285228997322329 * z2 + 0.4570457994644658) * y,
            z * (1.865881662950577 * z2 - 1.119528997770346),
            (-2.285228997322329 * z2 + 0.4570457994644658) * x,
            1.445305721320277 * z * fc,
            -0.5900435899266435 * (x * fc - y * fs),
        ]
    return np.stack(terms, axis=1)


class GaussianCPURenderer:
    """Cache a vertex-only float32 Gaussian PLY for explicit offline camera renders.

    Supports ASCII or little-endian PLY, log scales/opacities, wxyz quaternions,
    and channel-major ``f_rest_*`` SH0–SH3. No threads, network, device access,
    training or persistent outputs. Model units and supplied camera geometry are
    not calibrated here. This reference renderer does not simulate physics.
    """

    def __init__(self, model, *, max_gaussians=500_000):
        if (
            isinstance(max_gaussians, bool)
            or not isinstance(max_gaussians, Integral)
            or max_gaussians < 1
        ):
            raise ValueError("max_gaussians must be a positive integer")
        fields, self.model_sha256, rest_count = _load(model, max_gaussians)
        self.degree = {0: 0, 9: 1, 24: 2, 45: 3}[rest_count]

        def columns(names):
            return np.stack([fields[n] for n in names], axis=1)

        self._means = columns(["x", "y", "z"])
        q = columns([f"rot_{i}" for i in range(4)])
        with np.errstate(over="ignore", invalid="ignore"):
            norms = np.linalg.norm(q, axis=1)
        if not np.isfinite(norms).all() or np.any(norms < 1e-3):
            raise ValueError("Gaussian quaternion norm must be at least 0.001")
        q /= norms[:, None]
        w, x, y, z = q.T
        rotation = np.stack(
            [
                1 - 2 * (y * y + z * z),
                2 * (x * y - w * z),
                2 * (x * z + w * y),
                2 * (x * y + w * z),
                1 - 2 * (x * x + z * z),
                2 * (y * z - w * x),
                2 * (x * z - w * y),
                2 * (y * z + w * x),
                1 - 2 * (x * x + y * y),
            ],
            axis=1,
        ).reshape(-1, 3, 3)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            scales = np.exp(columns([f"scale_{i}" for i in range(3)]))
            factor = rotation * scales[:, None, :]
            self._covariance = factor @ factor.transpose(0, 2, 1)
        if not np.isfinite(self._covariance).all() or np.any(scales <= 0):
            raise ValueError("Gaussian scales are outside representable range")
        raw_opacity = fields["opacity"]
        self._opacity = np.exp(-np.logaddexp(0, -raw_opacity))
        dc = columns([f"f_dc_{i}" for i in range(3)])[:, :, None]
        rest = (
            columns([f"f_rest_{i}" for i in range(rest_count)]).reshape(-1, 3, rest_count // 3)
            if rest_count
            else np.empty((len(dc), 3, 0))
        )
        self._coefficients = np.concatenate([dc, rest], axis=2)

    def render(
        self,
        *,
        camera_matrix,
        camera_to_world,
        image_size,
        spherical_harmonics_degree=None,
        near=0.01,
        far=1e10,
        timeout_s=30.0,
    ):
        """Return ``rgb`` float32, ``alpha`` float32 and JSON-safe ``metadata``.

        OpenCV integer pixel centers; right/down/forward camera-to-world pose.
        RGB is premultiplied over black and may exceed 1. Convert to RGB8 with
        ``np.rint(np.clip(frame['rgb'], 0, 1) * 255).astype(np.uint8)`` only after
        composition. Opacity is not a depth/confidence map. Degree defaults to
        all model coefficients. The finite timeout is checked between splats;
        it cannot preempt an individual NumPy operation. No partial result on
        timeout. Calls do not alter the loaded model or global thread settings.
        """
        started = time.monotonic()
        timeout = _positive(timeout_s, "timeout_s")
        intrinsic, pose = _camera_parameters(camera_matrix, camera_to_world)
        size = list(image_size)
        if len(size) != 2 or any(
            isinstance(x, bool) or not isinstance(x, Integral) or not 1 <= x <= 4096 for x in size
        ):
            raise ValueError("image_size must contain integer width and height in [1, 4096]")
        near, far = _positive(near, "near"), _positive(far, "far")
        if near >= far:
            raise ValueError("near must be smaller than far")
        degree = self.degree if spherical_harmonics_degree is None else spherical_harmonics_degree
        if (
            isinstance(degree, bool)
            or not isinstance(degree, Integral)
            or not 0 <= degree <= self.degree
        ):
            raise ValueError("spherical_harmonics_degree must be an integer supported by the model")

        def deadline():
            if time.monotonic() - started >= timeout:
                raise TimeoutError("Gaussian CPU render exceeded timeout_s")

        K, C = np.asarray(intrinsic), np.asarray(pose)
        width, height = map(int, size)
        R = C[:3, :3].T
        cam = (self._means - C[:3, 3]) @ R.T
        ids = np.flatnonzero((cam[:, 2] >= near) & (cam[:, 2] <= far) & (self._opacity >= 1 / 255))
        cam = cam[ids]
        focal, center = np.array([K[0, 0], K[1, 1]]), K[:2, 2] + 0.5
        uv = cam[:, :2] / cam[:, 2, None]
        clipped = np.clip(
            uv, (-0.15 * np.array(size) - center) / focal, (1.15 * np.array(size) - center) / focal
        )
        J = np.zeros((len(ids), 2, 3))
        J[:, 0, 0], J[:, 1, 1] = focal[0] / cam[:, 2], focal[1] / cam[:, 2]
        J[:, :, 2] = -clipped * focal / cam[:, 2, None]
        with np.errstate(over="ignore", invalid="ignore"):
            covariance = J @ (R @ self._covariance[ids] @ R.T) @ J.transpose(
                0, 2, 1
            ) + 0.3 * np.eye(2)
        if not np.isfinite(covariance).all():
            raise ValueError("projected covariance is not finite")
        conic = np.linalg.inv(covariance)
        screen = uv * focal + center
        opacity = self._opacity[ids]
        extent = np.sqrt(
            np.maximum(
                0, 2 * np.log(255 * opacity)[:, None] * np.diagonal(covariance, axis1=1, axis2=2)
            )
        )
        direction = self._means[ids] - C[:3, 3]
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        colors = np.maximum(
            0,
            np.sum(
                self._coefficients[ids, :, : (degree + 1) ** 2]
                * _basis(direction, degree)[:, None, :],
                axis=2,
            )
            + 0.5,
        )
        if (
            not np.isfinite(colors).all()
            or not np.isfinite(screen).all()
            or not np.isfinite(extent).all()
        ):
            raise ValueError("projected Gaussian is not finite")
        visible = np.flatnonzero(
            (screen[:, 0] + extent[:, 0] > 0)
            & (screen[:, 0] - extent[:, 0] < width)
            & (screen[:, 1] + extent[:, 1] > 0)
            & (screen[:, 1] - extent[:, 1] < height)
        )
        order = visible[np.argsort(cam[visible, 2], kind="stable")]
        rgb = np.zeros((height, width, 3))
        transmittance = np.ones((height, width))
        done = np.zeros((height, width), dtype=bool)
        deadline()
        for i in order:
            deadline()
            lo = np.clip(np.floor(screen[i] - extent[i] - 0.5), [0, 0], [width, height]).astype(int)
            hi = np.clip(np.ceil(screen[i] + extent[i] + 0.5), [0, 0], [width, height]).astype(int)
            x0, y0 = lo
            x1, y1 = hi
            if x1 <= x0 or y1 <= y0:
                continue
            T, stopped = transmittance[y0:y1, x0:x1], done[y0:y1, x0:x1]
            if stopped.all():
                continue
            dx = screen[i, 0] - (np.arange(x0, x1) + 0.5)
            dy = screen[i, 1] - (np.arange(y0, y1) + 0.5)
            sigma = (
                0.5 * (conic[i, 0, 0] * dx[None, :] ** 2 + conic[i, 1, 1] * dy[:, None] ** 2)
                + conic[i, 0, 1] * dx[None, :] * dy[:, None]
            )
            alpha = np.minimum(0.999, opacity[i] * np.exp(-sigma))
            active = (sigma >= 0) & (alpha >= 1 / 255) & ~stopped
            next_T = T * (1 - alpha)
            stopped |= active & (next_T <= 1e-4)
            active &= ~stopped
            weight = np.where(active, alpha * T, 0)
            rgb[y0:y1, x0:x1] += weight[:, :, None] * colors[i]
            T[active] = next_T[active]
        deadline()
        if np.any(rgb > np.finfo(np.float32).max):
            raise ValueError("composited colors exceed float32 range")
        return {
            "rgb": rgb.astype(np.float32),
            "alpha": (1 - transmittance).astype(np.float32),
            "metadata": {
                "schema_version": 1,
                "renderer": "numpy_gaussian_cpu_v1",
                "model_sha256": self.model_sha256,
                "gaussians": len(self._means),
                "visible_gaussians": len(order),
                "camera_matrix": intrinsic,
                "camera_to_world": pose,
                "image_size": [width, height],
                "spherical_harmonics_degree": int(degree),
                "near": near,
                "far": far,
                "covariance_blur_px2": 0.3,
                "alpha_min": 1 / 255,
                "alpha_max": 0.999,
                "transmittance_stop": 1e-4,
                "background_rgb": [0, 0, 0],
                "elapsed_s": time.monotonic() - started,
                "scope": "Visual Gaussian projection only; no calibration, metric scale, collision or physics acceptance",
                "physical_twin_accepted": False,
            },
        }
