"""Export explicit camera/landmark observations without inferring an SfM solution."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from ..geometry.rigid import rigid_transform


def export_known_scene(
    images, output, views, landmarks, *, provenance, max_error_px=2.0, color_view_names=None
):
    """Write COLMAP input from externally supplied optical models and landmarks.

    ``views`` contain name, camera_model, camera_params, image_size,
    world_to_camera and observations ({landmark_id, pixel}). ``landmarks`` maps
    string IDs to 3D positions in metres. Cameras are separate for every view.
    No bundle adjustment or triangulation is performed. Small reprojection
    residuals do not validate camera models, physical scale or scene geometry.
    ``color_view_names`` limits initial point colors to explicitly selected views;
    use training views to exclude evaluation pixels from color initialization.
    """
    import pycolmap

    if not isinstance(provenance, dict) or not provenance:
        raise ValueError("explicit camera and landmark provenance required")
    if not np.isfinite(max_error_px) or max_error_px <= 0:
        raise ValueError("positive finite reprojection limit required")
    views = list(views)
    if len(views) < 3 or len({v["name"] for v in views}) != len(views):
        raise ValueError("at least three uniquely named views required")
    if color_view_names is None:
        color_names = {v["name"] for v in views}
    else:
        if isinstance(color_view_names, (str, bytes)):
            raise ValueError("color_view_names must contain unique known view names")
        color_view_names = list(color_view_names)
        if (
            not color_view_names
            or any(not isinstance(name, str) for name in color_view_names)
            or len(set(color_view_names)) != len(color_view_names)
            or not set(color_view_names) <= {v["name"] for v in views}
        ):
            raise ValueError("color_view_names must contain unique known view names")
        color_names = set(color_view_names)
    if not isinstance(landmarks, dict) or not landmarks:
        raise ValueError("named landmarks required")
    points = {}
    for key, value in landmarks.items():
        point = np.asarray(value, dtype=float)
        if (
            not isinstance(key, str)
            or not key
            or point.shape != (3,)
            or not np.isfinite(point).all()
        ):
            raise ValueError("landmarks require nonempty string IDs and finite 3D points")
        points[key] = point
    images, output = Path(images).resolve(), Path(output).resolve()
    model = pycolmap.Reconstruction()
    tracks, colors, digests, residuals = {}, {}, {}, {}
    for image_id, view in enumerate(views, 1):
        name = Path(view["name"])
        path = (images / name).resolve()
        if name.is_absolute() or ".." in name.parts or not path.is_relative_to(images):
            raise ValueError("unsafe image path")
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest in digests.values():
            raise ValueError("duplicate images are not independent views")
        digests[view["name"]] = digest
        pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if pixels is None or list(pixels.shape[1::-1]) != view["image_size"]:
            raise ValueError("image size mismatch")
        camera = pycolmap.Camera(
            camera_id=image_id,
            model=view["camera_model"],
            width=pixels.shape[1],
            height=pixels.shape[0],
            params=np.asarray(view["camera_params"], dtype=float),
        )
        if (
            not camera.verify_params()
            or not np.isfinite(camera.params).all()
            or camera.focal_length_x <= 0
            or camera.focal_length_y <= 0
        ):
            raise ValueError("invalid camera parameters")
        transform = rigid_transform(view["world_to_camera"])
        observations = view["observations"]
        ids = [row["landmark_id"] for row in observations]
        if len(ids) < 4 or len(set(ids)) != len(ids) or any(key not in points for key in ids):
            raise ValueError("at least four unique known landmarks per view required")
        measured = np.asarray([row["pixel"] for row in observations], dtype=float)
        if (
            measured.shape != (len(ids), 2)
            or not np.isfinite(measured).all()
            or (measured < 0).any()
            or (measured >= view["image_size"]).any()
        ):
            raise ValueError("finite image observations within image bounds required")
        xyz = np.asarray([points[key] for key in ids])
        if (
            len(np.unique(xyz, axis=0)) != len(xyz)
            or len(np.unique(measured, axis=0)) != len(measured)
            or np.linalg.matrix_rank(xyz - xyz.mean(axis=0)) < 2
        ):
            raise ValueError("distinct noncollinear landmark correspondences required")
        camera_xyz = xyz @ transform[:3, :3].T + transform[:3, 3]
        if (camera_xyz[:, 2] <= 0).any():
            raise ValueError("landmark behind camera")
        errors = np.linalg.norm(camera.img_from_cam(camera_xyz) - measured, axis=1)
        if not np.isfinite(errors).all() or errors.max() > max_error_px:
            raise ValueError("provided camera/landmark reprojection exceeds limit")
        residuals[view["name"]] = {
            "rms_px": float(np.sqrt(np.mean(errors**2))),
            "max_px": float(errors.max()),
            "corners": len(ids),
        }
        model.add_camera_with_trivial_rig(camera)
        image = pycolmap.Image(
            name=view["name"], keypoints=measured, camera_id=image_id, image_id=image_id
        )
        model.add_image_with_trivial_frame(image, pycolmap.Rigid3d(transform[:3]))
        for index, key in enumerate(ids):
            tracks.setdefault(key, pycolmap.Track()).add_element(image_id, index)
            if view["name"] in color_names:
                x, y = measured[index].astype(int)
                colors.setdefault(key, []).append(pixels[y, x, ::-1])
    included = []
    for key, track in tracks.items():
        if track.length() < 2:
            continue
        if key not in colors:
            raise ValueError("shared landmark has no selected color observation")
        model.add_point3D(
            points[key], track, np.rint(np.mean(colors[key], axis=0)).astype(np.uint8)
        )
        included.append(key)
    if not included:
        raise ValueError("no landmarks shared between views")
    record = {
        "schema_version": 1,
        "status": "provided_geometry",
        "geometry_method": "supplied landmarks and camera poses; no SfM or triangulation",
        "units": "m",
        "metric_scale_verified": False,
        "camera_calibration_accepted": False,
        "coverage_verified": False,
        "robot_collision_geometry_accepted": False,
        "gaussian_trained": False,
        "provenance": provenance,
        "image_sha256": digests,
        "color_view_names": sorted(color_names),
        "color_observation_counts": {key: len(colors[key]) for key in included},
        "views": views,
        "landmarks": {key: value.tolist() for key, value in points.items()},
        "included_landmarks": sorted(included),
        "excluded_landmarks": sorted(set(points) - set(included)),
        "reprojection": residuals,
        "max_error_px": max_error_px,
        "pycolmap_version": pycolmap.__version__,
    }
    # Validate report serialization before creating the destination.
    serialized = json.dumps(record, indent=2, allow_nan=False)
    output.mkdir(parents=True, exist_ok=False)
    try:
        model.write(output)
        model.export_PLY(output / "sparse.ply")
        (output / "known-scene.json").write_text(serialized)
    except BaseException as exc:
        record.update(status="failed", error=str(exc))
        (output / "known-scene.json").write_text(json.dumps(record, indent=2, allow_nan=False))
        raise
    return record
