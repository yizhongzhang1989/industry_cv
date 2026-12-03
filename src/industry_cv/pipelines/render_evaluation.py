"""Compare explicitly identified rendered views without inferring capture independence."""

import hashlib
from pathlib import Path

import cv2
import numpy as np


def _identity(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _metrics(reference, rendered, mask):
    # Full Gaussian windows must lie in the declared valid region. Excluded
    # pixels must not influence SSIM through neighbourhood statistics.
    windows = cv2.erode(
        mask.astype(np.uint8),
        np.ones((11, 11), dtype=np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    if not mask.any() or not windows.any():
        raise ValueError("mask needs valid pixels and complete 11x11 SSIM windows")
    a, b = reference.astype(np.float64), rendered.astype(np.float64)
    difference = a[mask] - b[mask]
    squared_sum = float(np.sum(difference**2))
    count = int(difference.size)
    mse = squared_sum / count

    def blur(value):
        return cv2.GaussianBlur(value, (11, 11), 1.5)

    mu_a, mu_b = blur(a), blur(b)
    var_a, var_b = np.maximum(blur(a * a) - mu_a**2, 0), np.maximum(blur(b * b) - mu_b**2, 0)
    covariance = blur(a * b) - mu_a * mu_b
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = ((2 * mu_a * mu_b + c1) * (2 * covariance + c2)) / (
        (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    )
    values = ssim[windows]
    return {
        "valid_pixels": int(mask.sum()),
        "valid_fraction": float(mask.mean()),
        "squared_error_sum": squared_sum,
        "rgb_values": count,
        "mse": mse,
        "perfect_match": mse == 0,
        # JSON cannot represent infinity; exact matches are explicit.
        "psnr_db": None if mse == 0 else float(10 * np.log10(255**2 / mse)),
        "ssim": float(values.mean()),
        "ssim_sum": float(values.sum()),
        "ssim_rgb_windows": int(values.size),
    }


def evaluate_rendered_views(reference_directory, rendered_directory, image_names, *, masks=None):
    """Evaluate every declared RGB view, preserving missing and invalid entries.

    Names and split provenance belong to the caller; enumerating only the
    renderer's successful files would hide failed views. Images must share the
    exact pixel grid (no implicit resizing). Optional masks have the same names
    as the exported RGB images, use grayscale uint8 and explicitly allow 255.
    No hardware, files or acceptance state are changed by this function.
    """
    if isinstance(image_names, (str, bytes)):
        raise ValueError("a sequence of explicit image names required")
    names = list(image_names)
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("explicit nonempty image names required")
    normalized = [Path(name).as_posix() for name in names]
    if len(set(normalized)) != len(names) or any(
        Path(name).is_absolute() or ".." in Path(name).parts or "\\" in name for name in names
    ):
        raise ValueError("unique relative image paths without traversal required")
    references, renders = Path(reference_directory).resolve(), Path(rendered_directory).resolve()
    masks = None if masks is None else Path(masks).resolve()
    rows = []
    for name in names:
        paths = {"reference": references / name, "render": renders / name}
        if masks is not None:
            paths["mask"] = masks / name
        row = {
            "name": name,
            "status": "pending",
            "sha256": {label: _identity(path) for label, path in paths.items() if path.is_file()},
        }
        rows.append(row)
        missing = [label for label, path in paths.items() if not path.is_file()]
        if missing:
            row.update(status="missing", missing=missing)
            continue
        images = {
            label: cv2.imread(str(path), cv2.IMREAD_UNCHANGED) for label, path in paths.items()
        }
        a, b = images["reference"], images["render"]
        if (
            a is None
            or b is None
            or a.dtype != np.uint8
            or b.dtype != np.uint8
            or a.ndim != 3
            or a.shape[2] != 3
            or a.shape != b.shape
        ):
            row.update(status="invalid", error="matching uint8 three-channel RGB images required")
            continue
        mask = images.get("mask")
        if masks is not None and (
            mask is None
            or mask.dtype != np.uint8
            or mask.shape != a.shape[:2]
            or not np.isin(mask, [0, 255]).all()
        ):
            row.update(
                status="invalid",
                error="binary 0/255 grayscale mask matching RGB dimensions required",
            )
            continue
        mask = np.ones(a.shape[:2], dtype=bool) if mask is None else mask == 255
        try:
            row.update(_metrics(a, b, mask), status="measured", image_size=[a.shape[1], a.shape[0]])
        except ValueError as exc:
            row.update(status="invalid", error=str(exc))
    measured = [row for row in rows if row["status"] == "measured"]
    aggregate = None
    if measured:
        count = sum(row["rgb_values"] for row in measured)
        mse = sum(row["squared_error_sum"] for row in measured) / count
        aggregate = {
            "views": len(measured),
            "rgb_values": count,
            "mse": mse,
            "psnr_db": None if mse == 0 else float(10 * np.log10(255**2 / mse)),
            "perfect_match": mse == 0,
            "ssim": sum(row["ssim_sum"] for row in measured)
            / sum(row["ssim_rgb_windows"] for row in measured),
            "scope": "pooled valid pixels/windows of measured views; missing views excluded and listed",
        }
    return {
        "status": "evaluated" if len(measured) == len(rows) else "incomplete",
        "expected_views": len(rows),
        "measured_views": len(measured),
        "views": rows,
        "aggregate": aggregate,
        "definition": "8-bit RGB PSNR; Gaussian 11x11 sigma=1.5 population SSIM, K1=.01 K2=.03; complete masked windows only",
        "scope": "rendered RGB prediction; split independence, metric scale, coverage and physical geometry not established",
        "quality_accepted": False,
    }
