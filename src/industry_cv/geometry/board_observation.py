"""Board pose measurements from native toolkit correspondences, independent of robots."""

import copy

import cv2
import numpy as np

from .rigid import rigid_transform


def _correspondences(observation):
    objects = np.asarray(observation["object_points_m"], dtype=np.float64)
    pixels = np.asarray(observation["image_points"], dtype=np.float64)
    if (
        objects.ndim != 2
        or objects.shape[1] != 3
        or pixels.shape != (len(objects), 2)
        or not np.isfinite(objects).all()
        or not np.isfinite(pixels).all()
        or observation["count"] != len(objects)
    ):
        raise ValueError("finite matching 3D/2D board correspondences required")
    return objects, pixels


def filter_board_observation(observation, valid_mask):
    """Keep identified native corners allowed by an explicit image mask.

    Masks are supplied independently of the fitted residual. Input is immutable;
    indices keep their identity in the full board, including partial detections.
    """
    mask = np.asarray(valid_mask)
    if mask.dtype not in (np.dtype("bool"), np.dtype("uint8")) or (
        list(mask.shape) != list(reversed(observation["image_size"]))
    ):
        raise ValueError("board mask must match image dimensions and use bool/uint8")
    result = copy.deepcopy(observation)
    if not observation["found"]:
        return result
    objects, pixels = _correspondences(observation)
    ids = observation["corner_indices"]
    if (
        len(ids) != len(objects)
        or len(set(ids)) != len(ids)
        or any(
            isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or i < 0
            for i in ids
        )
    ):
        raise ValueError("unique native corner identities required")
    rounded = np.rint(pixels).astype(np.int64)
    keep = (
        (rounded >= 0).all(axis=1)
        & (rounded[:, 0] < mask.shape[1])
        & (rounded[:, 1] < mask.shape[0])
    )
    inside = np.flatnonzero(keep)
    keep[inside] &= mask[rounded[inside, 1], rounded[inside, 0]] != 0
    result.update(
        found=bool(keep.any()),
        count=int(keep.sum()),
        corner_indices=np.asarray(ids)[keep].tolist(),
        excluded_corner_indices=np.asarray(ids)[~keep].tolist(),
        object_points_m=objects[keep].tolist(),
        image_points=pixels[keep].tolist(),
    )
    return result


def estimate_board_pose(observation, camera_matrix, distortion, *, minimum_corners=4):
    """PnP using all supplied observations; no residual-based point selection.

    Returns optical pose residuals, not an independent tool or robot measurement.
    The caller owns intrinsics provenance, ambiguity limits and frame freshness.
    """
    if type(minimum_corners) is not int or minimum_corners < 4:
        raise ValueError("minimum_corners must be an integer >=4")
    if not observation["found"] or observation["count"] < minimum_corners:
        raise ValueError("insufficient board corners")
    objects, pixels = _correspondences(observation)
    if np.linalg.matrix_rank(objects - objects.mean(axis=0)) < 2:
        raise ValueError("board correspondences must not be collinear")
    k, d = np.asarray(camera_matrix, dtype=float), np.asarray(distortion, dtype=float)
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.isfinite(d).all()
    ):
        raise ValueError("invalid camera intrinsics")
    ok, r, t = cv2.solvePnP(objects, pixels, k, d, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("board pose fit failed")
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = cv2.Rodrigues(r)[0], t.reshape(3)
    rigid_transform(pose)
    if np.any((objects @ pose[:3, :3].T + pose[:3, 3])[:, 2] <= 0):
        raise ValueError("board pose is behind camera")
    projected = cv2.projectPoints(objects, r, t, k, d)[0].reshape(-1, 2)
    errors = np.linalg.norm(projected - pixels, axis=1)
    return {
        "board_to_camera": pose.tolist(),
        "reprojection_rms_px": float(np.sqrt(np.mean(errors**2))),
        "point_errors_px": errors.tolist(),
    }


def bounded_camera_correction(
    board_to_camera,
    target_board_to_camera,
    camera_to_tcp,
    *,
    translation_limit_m,
    rotation_limit_rad,
    gain=1.0,
    correct_rotation=True,
):
    """Compute an explicitly bounded local rigid correction, without executing it.

    Right-multiply current TCP-to-reference by tcp_delta. Translational limits
    are applied after conjugation by the mount, so its lever arm is respected.
    Translation-only mode brings the camera centre toward the desired centre.
    """
    current, target, mount = map(
        rigid_transform, (board_to_camera, target_board_to_camera, camera_to_tcp)
    )
    if (
        type(correct_rotation) is not bool
        or not np.isfinite([gain, translation_limit_m, rotation_limit_rad]).all()
        or not 0 < gain <= 1
        or min(translation_limit_m, rotation_limit_rad) <= 0
    ):
        raise ValueError("finite positive correction limits and gain within (0,1] required")
    full = mount @ current @ np.linalg.inv(target) @ np.linalg.inv(mount)
    vector = cv2.Rodrigues(full[:3, :3])[0].reshape(3)
    angle = float(np.linalg.norm(vector))
    if not correct_rotation:
        full[:3, 3] = (
            mount[:3, :3]
            @ current[:3, :3]
            @ (np.linalg.inv(target)[:3, 3] - np.linalg.inv(current)[:3, 3])
        )
        vector[:] = 0
    distance = float(np.linalg.norm(full[:3, 3]))
    fraction = min(
        gain,
        translation_limit_m / max(distance, 1e-15),
        rotation_limit_rad / max(float(np.linalg.norm(vector)), 1e-15),
    )
    delta = np.eye(4)
    delta[:3, :3] = cv2.Rodrigues(vector * fraction)[0]
    delta[:3, 3] = full[:3, 3] * fraction
    return {
        "tcp_delta": delta.tolist(),
        "fraction": fraction,
        "unscaled_translation_m": distance,
        "unscaled_rotation_rad": angle,
        "rotation_correction_enabled": correct_rotation,
        "scope": "optical rigid correction; motion and physical contact not authorized",
    }


def pose_scatter(transforms):
    """Summarize observed rigid poses without claiming independent repetitions."""
    poses = np.asarray([rigid_transform(t) for t in transforms])
    if len(poses) < 2:
        raise ValueError("at least two observed poses required")
    positions = poses[:, :3, 3]
    center = positions.mean(axis=0)
    u, _, vt = np.linalg.svd(poses[:, :3, :3].mean(axis=0))
    average = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    angles = np.array([np.linalg.norm(cv2.Rodrigues(average.T @ p[:3, :3])[0]) for p in poses])
    distances = np.linalg.norm(positions - center, axis=1)
    diameter = max(
        float(np.linalg.norm(positions[i + 1 :] - p, axis=1).max())
        for i, p in enumerate(positions[:-1])
    )
    return {
        "count": len(poses),
        "translation_mean_m": center.tolist(),
        "translation_std_m": positions.std(axis=0, ddof=1).tolist(),
        "translation_rms_m": float(np.sqrt(np.mean(distances**2))),
        "translation_radius_max_m": float(distances.max()),
        "translation_pairwise_max_m": diameter,
        "rotation_mean": average.tolist(),
        "rotation_rms_rad": float(np.sqrt(np.mean(angles**2))),
        "rotation_radius_max_rad": float(angles.max()),
        "scope": "pose distribution; independence and absolute accuracy not established",
    }
