"""Local translation measurements; ROI choice and contact interpretation are external."""

import cv2
import numpy as np


def track_patch_translation(reference, image, roi, shifts):
    """Correlate a patch inside integer displacement bounds [xmin,ymin,xmax,ymax]."""
    if (
        not isinstance(reference, np.ndarray)
        or not isinstance(image, np.ndarray)
        or reference.shape != image.shape
        or image.dtype != np.uint8
        or reference.dtype != np.uint8
        or image.ndim not in (2, 3)
        or (image.ndim == 3 and image.shape[2] != 3)
    ):
        raise ValueError("matching uint8 grayscale or BGR images required")
    bounds = np.asarray([roi, shifts], dtype=float)
    if bounds.shape != (2, 4) or not np.isfinite(bounds).all() or (bounds != np.rint(bounds)).any():
        raise ValueError("integer ROI and shift bounds required")
    x0, y0, x1, y1 = bounds[0].astype(int)
    dx0, dy0, dx1, dy1 = bounds[1].astype(int)
    height, width = image.shape[:2]
    if (
        not 0 <= x0 < x1 <= width
        or not 0 <= y0 < y1 <= height
        or dx0 >= dx1
        or dy0 >= dy1
        or x0 + dx0 < 0
        or y0 + dy0 < 0
        or x1 + dx1 > width
        or y1 + dy1 > height
    ):
        raise ValueError("patch and complete search bounds must be inside the image")

    def to_gray(a):
        return a if a.ndim == 2 else cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)

    patch = to_gray(reference[y0:y1, x0:x1])
    if min(patch.shape) < 3 or float(patch.std()) < 1e-6:
        raise ValueError("patch needs size and texture")
    search = to_gray(image[y0 + dy0 : y1 + dy1, x0 + dx0 : x1 + dx1])
    scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
    if not np.isfinite(scores).all():
        raise ValueError("invalid patch correlation")
    y, x = np.unravel_index(np.argmax(scores), scores.shape)
    score = float(scores[y, x])
    yy, xx = np.indices(scores.shape)
    separated = scores[(abs(yy - y) > 3) | (abs(xx - x) > 3)]
    gap = score - float(separated.max()) if separated.size else 0.0
    boundary = y in (0, scores.shape[0] - 1) or x in (0, scores.shape[1] - 1)
    delta = np.array([x + dx0, y + dy0], dtype=float)
    if not boundary:
        for axis, values in enumerate((scores[y, x - 1 : x + 2], scores[y - 1 : y + 2, x])):
            left, peak, right = map(float, values)
            curvature = left + right - 2 * peak
            if curvature < -1e-6:
                delta[axis] += np.clip((left - right) / (2 * curvature), -0.5, 0.5)
    return {
        "translation_px": delta.tolist(),
        "score": score,
        "peak_gap": gap,
        "at_search_boundary": bool(boundary),
        "scope": "local image translation; physical travel and contact are not measured",
    }
