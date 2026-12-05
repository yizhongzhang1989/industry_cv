"""Stage a manually driven Gaussian renderer with an explicit pinhole camera."""

import hashlib
from importlib.resources import files
import json
from numbers import Integral
from pathlib import Path
import shutil

import numpy as np

from .pipelines.gaussian_splatting import inspect_gaussian_ply


def _camera_parameters(camera_matrix, camera_to_world):
    intrinsic = np.asarray(camera_matrix, dtype=float)
    pose = np.asarray(camera_to_world, dtype=float)
    if intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all():
        raise ValueError("camera_matrix must be a finite 3x3 matrix")
    if (
        intrinsic[0, 0] <= 0
        or intrinsic[1, 1] <= 0
        or not np.allclose(intrinsic[2], [0, 0, 1], atol=1e-10, rtol=0)
        or abs(intrinsic[0, 1]) > 1e-10
        or abs(intrinsic[1, 0]) > 1e-10
    ):
        raise ValueError(
            "camera_matrix must be a zero-skew pinhole matrix with positive focal lengths"
        )
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("camera_to_world must be a finite 4x4 matrix")
    rotation = pose[:3, :3]
    if (
        not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)
        or abs(np.linalg.det(rotation) - 1) > 1e-6
    ):
        raise ValueError("camera_to_world must be a rigid right-handed transform without scale")
    return intrinsic.tolist(), pose.tolist()


def export_gaussian_camera_renderer(
    model,
    output,
    *,
    assets,
    camera_matrix,
    camera_to_world,
    image_size,
    spherical_harmonics_degree=2,
    antialiased=False,
    near=0.001,
    far=1000.0,
):
    """Export a page for sequential camera-controlled rendering; return its path.

    ``camera_matrix`` uses OpenCV integer pixel centers, without distortion/skew.
    ``camera_to_world`` maps camera xyz (right, down, forward) into the PLY world;
    translations and clipping distances use that world's units. ``image_size``
    is (width, height), each an integer in [1, 4096], fixed for this page.
    The caller supplies Three.js / GaussianSplats3D module files in ``assets``.
    No browser, network server, training, physics or hardware is started here.

    After explicitly serving the page, wait for
    ``window.gaussianCameraRenderer.status === 'ready'`` (or 'failed'). Then
    await its ``render({camera_matrix, camera_to_world})`` method for one PNG
    data URL and the applied camera. Calls must be sequential; the renderer
    completes a full depth sort before rendering and never animates itself.
    See the reconstruction guide for browser API and renderer limitations.
    """
    intrinsic, pose = _camera_parameters(camera_matrix, camera_to_world)
    size = list(image_size)
    if len(size) != 2 or any(
        isinstance(v, bool) or not isinstance(v, Integral) or not 1 <= v <= 4096 for v in size
    ):
        raise ValueError("image_size must contain integer width and height in [1, 4096]")
    if (
        isinstance(spherical_harmonics_degree, bool)
        or not isinstance(spherical_harmonics_degree, Integral)
        or spherical_harmonics_degree not in (0, 1, 2)
    ):
        raise ValueError("spherical_harmonics_degree must be 0, 1 or 2")
    if not isinstance(antialiased, bool):
        raise ValueError("antialiased must be a boolean")
    if (
        isinstance(near, bool)
        or isinstance(far, bool)
        or not np.isfinite([near, far]).all()
        or not 0 < near < far
    ):
        raise ValueError("clipping distances must be finite and satisfy 0 < near < far")
    assets = Path(assets).resolve()
    names = ("three.module.js", "gaussian-splats-3d.module.js")
    for name in names:
        if not (assets / name).is_file():
            raise FileNotFoundError(assets / name)
    information = inspect_gaussian_ply(model)
    page = (
        files("industry_cv")
        .joinpath("profiles/reconstruction/gaussian_camera.html")
        .read_text(encoding="utf-8")
    )
    record = {
        "schema_version": 1,
        "status": "exporting",
        "model": information,
        "assets_sha256": {},
        "camera_matrix": intrinsic,
        "camera_to_world": pose,
        "image_size": [int(v) for v in size],
        "camera_convention": "OpenCV: x right, y down, z forward; integer pixel centers",
        "world_units": "same as caller-provided PLY; metric scale not inferred",
        "spherical_harmonics_degree": int(spherical_harmonics_degree),
        "antialiased": antialiased,
        "splat_alpha_removal_threshold": 1,
        "background_rgb": [0, 0, 0],
        "png_alpha": "opaque",
        "near": float(near),
        "far": float(far),
        "metric_scale_verified": False,
        "camera_calibration_accepted": False,
        "coverage_verified": False,
        "robot_collision_geometry_accepted": False,
    }
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    try:
        for name in names:
            shutil.copyfile(assets / name, output / name)
            record["assets_sha256"][name] = hashlib.sha256((output / name).read_bytes()).hexdigest()
        shutil.copyfile(model, output / "model.ply")
        if hashlib.sha256((output / "model.ply").read_bytes()).hexdigest() != information["sha256"]:
            raise ValueError("Gaussian model changed during export")
        (output / "index.html").write_text(page, encoding="utf-8")
        record["status"] = "exported"
    except BaseException as exc:
        record.update(status="failed", error=str(exc))
        raise
    finally:
        (output / "camera.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return output / "index.html"
