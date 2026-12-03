"""CPU SfM and undistorted Gaussian input, independent of acquisition devices."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


def _mask(directory, name, shape):
    if directory is None:
        return None
    path = Path(directory) / (name + ".png")
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != shape or not np.any(mask):
        raise ValueError(f"missing, empty or wrong-sized mask for {name}")
    return mask


def _image_names(directory):
    names = sorted(
        str(p.relative_to(directory))
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    if len(names) < 3:
        raise ValueError("at least three distinct overlapping scene images are required")
    return names


def reconstruct_scene(
    images,
    output,
    *,
    masks=None,
    camera_mode="SINGLE",
    camera_model="SIMPLE_RADIAL",
    camera_params=None,
    refine_intrinsics=True,
    max_image_size=1600,
    threads=4,
):
    """Estimate camera poses and sparse geometry on CPU; scale remains arbitrary.

    SINGLE is for one fixed-focus camera. PER_FOLDER groups different cameras by
    source subdirectory. AUTO leaves grouping to COLMAP. Mask files are named
    image.ext.png; callers provide exclusions for moving tools or people.
    """
    import pycolmap

    if camera_mode not in ("SINGLE", "PER_FOLDER", "AUTO"):
        raise ValueError("unsupported camera grouping")
    if type(threads) is not int or not 1 <= threads <= 64:
        raise ValueError("threads must be 1..64")
    if type(max_image_size) is not int or max_image_size < 64:
        raise ValueError("invalid maximum image dimension")
    if not refine_intrinsics and camera_params is None:
        raise ValueError("fixed intrinsics require camera parameters")
    images, output = Path(images).resolve(), Path(output).resolve()
    names = _image_names(images)
    digests = {}
    for name in names:
        image = cv2.imread(str(images / name))
        if image is None:
            raise ValueError(f"cannot decode {name}")
        _mask(masks, name, image.shape[:2])
        digests[name] = hashlib.sha256((images / name).read_bytes()).hexdigest()
    if len(set(digests.values())) != len(names):
        raise ValueError("duplicate images are not independent views")
    reader = pycolmap.ImageReaderOptions(camera_model=camera_model)
    if camera_params is not None:
        values = np.asarray(camera_params, dtype=float)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError("invalid camera parameter vector")
        reader.camera_params = ",".join(map(str, values))
    if masks is not None:
        reader.mask_path = Path(masks).resolve()
    output.mkdir(parents=True, exist_ok=False)
    record = {
        "status": "running",
        "image_sha256": digests,
        "pycolmap_version": pycolmap.__version__,
        "metric_scale_verified": False,
        "gaussian_trained": False,
        "device": "cpu",
    }
    try:
        extraction = pycolmap.FeatureExtractionOptions(
            num_threads=threads, max_image_size=max_image_size, use_gpu=False
        )
        matching = pycolmap.FeatureMatchingOptions(num_threads=threads, use_gpu=False)
        database = output / "database.db"
        pycolmap.extract_features(
            database,
            images,
            image_names=names,
            camera_mode=getattr(pycolmap.CameraMode, camera_mode),
            reader_options=reader,
            extraction_options=extraction,
            device=pycolmap.Device.cpu,
        )
        pycolmap.match_exhaustive(database, matching_options=matching, device=pycolmap.Device.cpu)
        options = pycolmap.IncrementalPipelineOptions(num_threads=threads, random_seed=0)
        options.min_model_size = 3
        options.ba_use_gpu = False
        options.ba_refine_focal_length = refine_intrinsics
        options.ba_refine_extra_params = refine_intrinsics
        options.mapper.abs_pose_refine_focal_length = refine_intrinsics
        options.mapper.abs_pose_refine_extra_params = refine_intrinsics
        models = pycolmap.incremental_mapping(database, images, output / "models", options)
        if not models:
            record.update(status="no_model", reason="no consistent multi-view reconstruction")
            return record
        selected = max(models, key=lambda key: models[key].num_reg_images())
        model = models[selected]
        registered = sorted(model.images[i].name for i in model.reg_image_ids())
        model.export_PLY(output / "sparse.ply")
        record.update(
            status="reconstructed",
            model=f"models/{selected}",
            registered=registered,
            unregistered=sorted(set(names) - set(registered)),
            points3d=model.num_points3D(),
            reprojection_error_px=model.compute_mean_reprojection_error(),
            coverage_verified=False,
        )
    except BaseException as exc:
        record.update(status="failed", error=str(exc))
        raise
    finally:
        (output / "reconstruction.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    return record


def export_gaussian_dataset(
    model_path, images, output, *, masks=None, max_image_size=1600, threads=4
):
    """Undistort images, geometry and optional masks into a portable COLMAP dataset.

    Masked observations are removed before exporting initialization points. Masks
    are warped with the same camera models as RGB, using COLMAP pixel centres.
    """
    import pycolmap

    if type(max_image_size) is not int or max_image_size < 64:
        raise ValueError("invalid maximum image dimension")
    images, output = Path(images).resolve(), Path(output).resolve()
    model = pycolmap.Reconstruction(model_path)
    if model.num_reg_images() < 3 or model.num_points3D() == 0:
        raise ValueError("registered views and nonempty sparse geometry are required")
    loaded_masks, removals = {}, []
    for image_id in model.reg_image_ids():
        image = model.images[image_id]
        name = Path(image.name)
        if name.is_absolute() or ".." in name.parts or not (images / name).is_file():
            raise ValueError("model references unsafe or unavailable image")
        camera = model.cameras[image.camera_id]
        mask = _mask(masks, image.name, (camera.height, camera.width))
        if mask is not None:
            loaded_masks[image.name] = mask
            for index, point in enumerate(image.points2D):
                if point.has_point3D():
                    x, y = point.xy
                    if (
                        not (0 <= x < camera.width and 0 <= y < camera.height)
                        or not mask[int(y), int(x)]
                    ):
                        removals.append((image_id, index))
    for image_id, index in removals:
        if model.images[image_id].points2D[index].has_point3D():
            model.delete_observation(image_id, index)
    if model.num_points3D() == 0:
        raise ValueError("masks removed all sparse geometry")
    output.mkdir(parents=True, exist_ok=False)
    record = {"status": "exporting", "metric_scale_verified": False, "gaussian_trained": False}
    try:
        with TemporaryDirectory(prefix="industry-cv-sparse-") as temporary:
            model.write(temporary)
            pycolmap.undistort_images(
                output,
                temporary,
                images,
                undistort_options=pycolmap.UndistortCameraOptions(max_image_size=max_image_size),
                num_threads=threads,
            )
        exported = pycolmap.Reconstruction(output / "sparse")
        for image_id in exported.reg_image_ids():
            image = exported.images[image_id]
            if image.name not in loaded_masks:
                continue
            source = model.cameras[model.images[image_id].camera_id]
            target = exported.cameras[image.camera_id]
            yy, xx = np.indices((target.height, target.width), dtype=float)
            pixels = np.column_stack((xx.ravel() + 0.5, yy.ravel() + 0.5))
            rays = target.cam_from_img(pixels)
            mapped = source.img_from_cam(np.column_stack((rays, np.ones(len(rays))))) - 0.5
            mapped = mapped.reshape(target.height, target.width, 2).astype(np.float32)
            mask = cv2.remap(
                loaded_masks[image.name],
                mapped[:, :, 0],
                mapped[:, :, 1],
                cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            # Brush uses identical image/mask names. Encode masks losslessly and
            # rename corresponding exported RGB/model entries when input was JPEG.
            name = image.name
            if Path(name).suffix.lower() != ".png":
                original = output / "images" / name
                name = image.name + ".png"
                target_rgb = output / "images" / name
                if target_rgb.exists():
                    raise ValueError("PNG export name collides with another image")
                if not cv2.imwrite(str(target_rgb), cv2.imread(str(original))):
                    raise OSError("cannot write lossless RGB export")
                original.unlink()
                image.name = name
            destination = output / "masks" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(destination), mask):
                raise OSError("cannot write undistorted mask")
        exported.write(output / "sparse")
        record.update(
            status="exported",
            images=sorted(exported.images[i].name for i in exported.reg_image_ids()),
            points3d=exported.num_points3D(),
            masked=bool(loaded_masks),
            removed_observations=len(removals),
            max_image_size=max_image_size,
        )
    except BaseException as exc:
        record.update(status="failed", error=str(exc))
        raise
    finally:
        (output / "dataset.json").write_text(json.dumps(record, indent=2))
    return record
