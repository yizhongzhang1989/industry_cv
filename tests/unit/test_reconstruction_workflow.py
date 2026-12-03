import json
import cv2
import numpy as np
import pytest

from industry_cv import export_gaussian_dataset, train_gaussian_splats
from industry_cv.pipelines.gaussian_splatting import inspect_gaussian_ply


def small_model(tmp_path, suffix="png"):
    import pycolmap

    model_dir, images, masks = (tmp_path / name for name in ("model", "images", "masks"))
    for path in (model_dir, images, masks):
        path.mkdir()
    (model_dir / "cameras.txt").write_text("1 PINHOLE 64 64 60 60 32 32\n")
    poses, points = [], []
    for i, x in enumerate((-0.1, 0, 0.1), 1):
        name = f"view-{i}.{suffix}"
        poses.append(f"{i} 1 0 0 0 {-x} 0 0 1 {name}\n")
        poses.append(
            " ".join(f"{32 + 60 * (px - x) / 2} 32 {j}" for j, px in enumerate((-0.2, 0, 0.2), 1))
            + "\n"
        )
        assert cv2.imwrite(str(images / name), np.full((64, 64, 3), 60 * i, np.uint8))
        assert cv2.imwrite(str(masks / (name + ".png")), np.full((64, 64), 255, np.uint8))
    for j, x in enumerate((-0.2, 0, 0.2), 1):
        points.append(f"{j} {x} 0 2 128 128 128 0 1 {j - 1} 2 {j - 1} 3 {j - 1}\n")
    (model_dir / "images.txt").write_text("".join(poses))
    (model_dir / "points3D.txt").write_text("".join(points))
    model = pycolmap.Reconstruction(model_dir)
    assert model.num_points3D() == 3
    return model_dir, images, masks


@pytest.mark.parametrize("suffix", ["png", "jpg"])
def test_export_preserves_mask_geometry_and_camera_names(tmp_path, suffix):
    import pycolmap

    model_dir, images, masks = small_model(tmp_path, suffix)
    record = export_gaussian_dataset(
        model_dir, images, tmp_path / "dataset", masks=masks, max_image_size=64
    )
    assert record["status"] == "exported"
    model = pycolmap.Reconstruction(tmp_path / "dataset/sparse")
    assert model.num_reg_images() == 3
    for image_id in model.reg_image_ids():
        name = model.images[image_id].name
        assert name.endswith(".png")
        rgb = cv2.imread(str(tmp_path / "dataset/images" / name))
        mask = cv2.imread(str(tmp_path / "dataset/masks" / name), cv2.IMREAD_GRAYSCALE)
        assert rgb.shape[:2] == mask.shape
        assert set(np.unique(mask)) <= {0, 255}


def test_missing_masks_fail_before_export(tmp_path):
    model, images, masks = small_model(tmp_path)
    (masks / "view-2.png.png").unlink()
    with pytest.raises(ValueError, match="mask"):
        export_gaussian_dataset(model, images, tmp_path / "dataset", masks=masks)
    assert not (tmp_path / "dataset").exists()


def test_plain_point_cloud_and_truncated_gaussian_rejected(tmp_path):
    path = tmp_path / "bad.ply"
    path.write_bytes(
        b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nend_header\n0000"
    )
    with pytest.raises(ValueError, match="Gaussian"):
        inspect_gaussian_ply(path)
    fields = [
        "x",
        "y",
        "z",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    ]
    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 10\n"
        + "".join(f"property float {f}\n" for f in fields)
        + "end_header\n"
    )
    path.write_bytes(header.encode() + b"0")
    with pytest.raises(ValueError, match="truncated"):
        inspect_gaussian_ply(path)


def test_failed_training_keeps_exit_status(tmp_path):
    model, images, _ = small_model(tmp_path)
    dataset = tmp_path / "dataset"
    export_gaussian_dataset(model, images, dataset)
    executable = tmp_path / "failed-trainer"
    executable.write_text("#!/bin/sh\nexit 7\n")
    executable.chmod(0o755)
    with pytest.raises(RuntimeError, match="exited with 7"):
        train_gaussian_splats(
            dataset, tmp_path / "run", executable=executable, steps=2, eval_split_every=2
        )
    result = json.loads((tmp_path / "run/training.json").read_text())
    assert result["status"] == "failed" and result["exit_code"] == 7
    assert "artifact" not in result
