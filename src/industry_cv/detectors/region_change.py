"""Measure changes inside a caller-selected image region without adapting the reference."""

import math

import cv2
import numpy as np


def inspect_region_change(reference, image, roi, *, pixel_threshold):
    """Measure RGB8/grayscale differences in integer half-open [x0,y0,x1,y1].

    A pixel changes when any channel's absolute difference is strictly greater
    than ``pixel_threshold`` (finite, 0..255). Components use 8-connectivity;
    their boxes use the original image coordinates. No registration, filtering,
    illumination normalization or reference update is performed. Callers own
    source identity, frame freshness, region selection and result interpretation.
    Small differences do not establish an empty scene or classify objects.
    """
    if (
        not isinstance(reference, np.ndarray)
        or not isinstance(image, np.ndarray)
        or reference.shape != image.shape
        or reference.dtype != np.uint8
        or image.dtype != np.uint8
        or image.ndim not in (2, 3)
        or (image.ndim == 3 and image.shape[2] != 3)
        or min(image.shape[:2]) == 0
    ):
        raise ValueError("matching nonempty uint8 grayscale or BGR images required")
    if (
        type(pixel_threshold) not in (int, float)
        or not math.isfinite(pixel_threshold)
        or not 0 <= pixel_threshold <= 255
    ):
        raise ValueError("pixel_threshold must be finite within 0..255")
    raw_bounds = np.asarray(roi)
    if raw_bounds.dtype.kind not in "iuf":
        raise ValueError("numeric integer half-open ROI bounds required")
    bounds = raw_bounds.astype(float)
    if bounds.shape != (4,) or not np.isfinite(bounds).all() or (bounds != np.rint(bounds)).any():
        raise ValueError("integer half-open ROI bounds required")
    height, width = image.shape[:2]
    if not (0 <= bounds[0] < bounds[2] <= width and 0 <= bounds[1] < bounds[3] <= height):
        raise ValueError("nonempty ROI must be inside the image")
    x0, y0, x1, y1 = map(int, bounds)
    difference = cv2.absdiff(reference[y0:y1, x0:x1], image[y0:y1, x0:x1])
    magnitude = difference.max(axis=2) if difference.ndim == 3 else difference
    changed = (magnitude > pixel_threshold).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(changed, connectivity=8)
    box, largest = None, 0
    if count > 1:
        component = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
        x, y, w, h, largest = map(int, component)
        box = [x0 + x, y0 + y, x0 + x + w, y0 + y + h]
    changed_count = int(changed.sum())
    return {
        "status": "measured",
        "image_size": [width, height],
        "roi_xyxy": [x0, y0, x1, y1],
        "pixel_threshold": float(pixel_threshold),
        "region_pixels": int(changed.size),
        "changed_pixels": changed_count,
        "changed_fraction": changed_count / changed.size,
        "changed_components": count - 1,
        "largest_component_area_px": largest,
        "largest_component_box_xyxy": box,
        "maximum_channel_difference": int(magnitude.max()),
        "scope": "pixel changes only; not object classification, scene clearance or physical safety",
    }
