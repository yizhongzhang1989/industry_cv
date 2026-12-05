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


@pytest.mark.parametrize(
    "steps,filename",
    [(500, "export_500.ply"), (4000, "export_4000.ply"), (10000, "export_10000.ply")],
)
def test_final_checkpoint_uses_actual_brush_digit_width(tmp_path, monkeypatch, steps, filename):
    model, images, _ = small_model(tmp_path)
    dataset = tmp_path / "dataset"
    export_gaussian_dataset(model, images, dataset)
    executable = tmp_path / "trainer"
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)

    class CompletedTrainer:
        pid = 123

        def __init__(self, command, **kwargs):
            from pathlib import Path

            export = Path(command[command.index("--export-path") + 1])
            export.mkdir()
            fields = "x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()
            (export / filename).write_text(
                "ply\nformat ascii 1.0\nelement vertex 1\n"
                + "".join(f"property float {field}\n" for field in fields)
                + "end_header\n0 0 0 0 0 0 0 -5 -5 -5 1 0 0 0\n"
            )

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr(
        "industry_cv.pipelines.gaussian_splatting.subprocess.Popen", CompletedTrainer
    )
    result = train_gaussian_splats(
        dataset, tmp_path / "run", executable=executable, steps=steps, eval_split_every=2
    )
    assert result["status"] == "trained" and result["exit_code"] == 0
    assert result["artifact"] == f"exports/{filename}" and result["gaussians"] == 1


def nested_dataset(tmp_path):
    import pycolmap

    model_dir, images, masks = small_model(tmp_path)
    dataset = tmp_path / "dataset"
    export_gaussian_dataset(model_dir, images, dataset, masks=masks)
    model = pycolmap.Reconstruction(dataset / "sparse")
    for image_id in model.reg_image_ids():
        image = model.images[image_id]
        name = f"camera-{image_id}/frame.png"
        for folder in ("images", "masks"):
            path = dataset / folder / name
            path.parent.mkdir()
            (dataset / folder / image.name).rename(path)
        image.name = name
    model.write(dataset / "sparse")
    executable = tmp_path / "trainer"
    executable.write_text("#!/bin/sh\nexit 7\n")
    executable.chmod(0o755)
    return dataset, executable


def test_training_flattens_nested_names_and_preserves_geometry_and_masks(tmp_path):
    import hashlib
    import pycolmap

    dataset, executable = nested_dataset(tmp_path)
    original = pycolmap.Reconstruction(dataset / "sparse")
    with pytest.raises(RuntimeError, match="exited with 7"):
        train_gaussian_splats(
            dataset, tmp_path / "run", executable=executable, steps=2, eval_split_every=2
        )
    record = json.loads((tmp_path / "run/training.json").read_text())
    staged = tmp_path / "run" / record["renderer_dataset"]
    assert record["command"][1] == str(staged)
    model = pycolmap.Reconstruction(staged / "sparse")
    assert len({row["renderer"] for row in record["renderer_views"]}) == 3
    assert [row["split"] for row in record["renderer_views"]] == [
        "evaluation",
        "train",
        "evaluation",
    ]
    for row in record["renderer_views"]:
        assert "/" not in row["renderer"]
        assert row["render"] == row["renderer"]  # This exported masked input uses PNG.
        for folder in ("images", "masks"):
            data = (dataset / folder / row["source"]).read_bytes()
            assert (staged / folder / row["renderer"]).read_bytes() == data
            assert row[folder + "_sha256"] == hashlib.sha256(data).hexdigest()
    for image_id in original.reg_image_ids():
        np.testing.assert_array_equal(
            model.images[image_id].cam_from_world().matrix(),
            original.images[image_id].cam_from_world().matrix(),
        )
        np.testing.assert_array_equal(
            model.images[image_id].points2D[0].xy, original.images[image_id].points2D[0].xy
        )
    unchanged = pycolmap.Reconstruction(dataset / "sparse")
    assert all("/" in image.name for image in unchanged.images.values())


@pytest.mark.parametrize("bad", ["missing", "size", "gray", "escape"])
def test_invalid_training_mask_fails_before_process_start(tmp_path, bad):
    dataset, executable = nested_dataset(tmp_path)
    mask = dataset / "masks/camera-1/frame.png"
    if bad == "missing":
        mask.unlink()
    if bad in {"size", "gray"}:
        shape, value = ((32, 32), 255) if bad == "size" else ((64, 64), 100)
        assert cv2.imwrite(str(mask), np.full(shape, value, np.uint8))
    if bad == "escape":
        outside = tmp_path / "outside.png"
        mask.rename(outside)
        mask.symlink_to(outside)
    with pytest.raises(ValueError, match="mask"):
        train_gaussian_splats(
            dataset, tmp_path / "run", executable=executable, steps=2, eval_split_every=2
        )
    record = json.loads((tmp_path / "run/training.json").read_text())
    assert record["status"] == "failed"
    assert "pid" not in record and "exit_code" not in record


def test_unmasked_jpeg_mapping_names_png_render(tmp_path):
    model, images, _ = small_model(tmp_path, suffix="jpg")
    dataset = tmp_path / "dataset"
    export_gaussian_dataset(model, images, dataset)
    executable = tmp_path / "trainer"
    executable.write_text("#!/bin/sh\nexit 7\n")
    executable.chmod(0o755)
    with pytest.raises(RuntimeError, match="exited with 7"):
        train_gaussian_splats(
            dataset, tmp_path / "run", executable=executable, steps=2, eval_split_every=2
        )
    record = json.loads((tmp_path / "run/training.json").read_text())
    for row in record["renderer_views"]:
        assert row["renderer"].endswith(".jpg")
        assert row["render"] == row["renderer"].removesuffix(".jpg") + ".png"
        assert "masks_sha256" not in row


def gaussian_seed(path):
    fields = (
        "x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()
    )
    path.write_text(
        "ply\nformat ascii 1.0\nelement vertex 1\n"
        + "".join(f"property float {field}\n" for field in fields)
        + "end_header\n0 0 2 0 0 0 0 -5 -5 -5 1 0 0 0\n"
    )
    return path


def test_explicit_gaussian_seed_is_copied_with_identity_and_fresh_optimizer(tmp_path, monkeypatch):
    import hashlib
    from pathlib import Path

    model, images, _ = small_model(tmp_path)
    dataset = tmp_path / "dataset"
    export_gaussian_dataset(model, images, dataset)
    seed = gaussian_seed(tmp_path / "previous.ply")
    original = seed.read_bytes()
    executable = tmp_path / "trainer"
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)

    class SeededTrainer:
        pid = 123

        def __init__(self, command, **kwargs):
            assert command[command.index("--start-iter") + 1] == "500"
            assert command[command.index("--total-steps") + 1] == "800"
            staged = Path(command[1]) / "init.ply"
            assert staged.read_bytes() == original
            assert staged.resolve() != seed.resolve()
            export = Path(command[command.index("--export-path") + 1])
            export.mkdir()
            (export / "export_800.ply").write_bytes(staged.read_bytes())

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr("industry_cv.pipelines.gaussian_splatting.subprocess.Popen", SeededTrainer)
    record = train_gaussian_splats(
        dataset,
        tmp_path / "run",
        executable=executable,
        steps=800,
        start_step=500,
        eval_split_every=2,
        initial_gaussians=seed,
        initialization_provenance={"previous_run": "caller-reviewed-record"},
    )
    assert seed.read_bytes() == original and not (dataset / "init.ply").exists()
    assert record["status"] == "trained" and record["updates_requested"] == 300
    assert record["regularization"] == {}
    assert record["learning_rates"] == {}
    assert not any(arg.startswith("--lr-") for arg in record["command"])
    assert not {"--opac-loss-weight", "--scale-loss-weight", "--aux-loss-time"}.intersection(
        record["command"]
    )
    init = record["initialization"]
    assert init["sha256"] == hashlib.sha256(original).hexdigest()
    assert init["gaussians"] == 1 and not init["optimizer_state_restored"]
    assert not init["random_state_restored"]
    assert init["provenance"] == {"previous_run": "caller-reviewed-record"}


@pytest.mark.parametrize(
    "bad",
    ["negative", "end", "boolean", "no-seed", "no-provenance", "nan", "plain-ply", "implicit"],
)
def test_invalid_gaussian_initialization_never_starts_training(tmp_path, monkeypatch, bad):
    model, images, _ = small_model(tmp_path)
    dataset = tmp_path / "dataset"
    export_gaussian_dataset(model, images, dataset)
    seed = gaussian_seed(tmp_path / "previous.ply")
    executable = tmp_path / "trainer"
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)
    options = dict(
        initial_gaussians=seed, start_step=1, initialization_provenance={"source": "test"}
    )
    if bad in {"negative", "end", "boolean"}:
        options["start_step"] = {"negative": -1, "end": 2, "boolean": True}[bad]
    elif bad == "no-seed":
        options["initial_gaussians"] = None
    elif bad == "no-provenance":
        options["initialization_provenance"] = {}
    elif bad == "nan":
        options["initialization_provenance"] = {"source": float("nan")}
    elif bad == "plain-ply":
        seed.write_text(
            "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n0\n"
        )
    elif bad == "implicit":
        (dataset / "init.ply").write_bytes(seed.read_bytes())

    def forbidden(*args, **kwargs):
        pytest.fail("invalid initialization started training")

    monkeypatch.setattr("industry_cv.pipelines.gaussian_splatting.subprocess.Popen", forbidden)
    with pytest.raises(ValueError):
        train_gaussian_splats(
            dataset, tmp_path / "run", executable=executable, steps=2, eval_split_every=2, **options
        )
    assert not (tmp_path / "run").exists()


def test_regularization_overrides_are_recorded_even_when_trainer_fails(tmp_path):
    dataset, executable = nested_dataset(tmp_path)
    seed = gaussian_seed(tmp_path / "previous.ply")
    options = {"scale_loss_weight": 1e-6, "opac_loss_weight": 0, "aux_loss_time": 2}
    with pytest.raises(RuntimeError, match="exited with 7"):
        train_gaussian_splats(
            dataset,
            tmp_path / "run",
            executable=executable,
            steps=100,
            start_step=95,
            initial_gaussians=seed,
            initialization_provenance={"source": "test"},
            regularization=options,
            eval_split_every=2,
        )
    record = json.loads((tmp_path / "run/training.json").read_text())
    assert record["regularization"] == options
    assert record["updates_requested"] == 5 and record["status"] == "failed"
    command = record["command"]
    for key, value in options.items():
        flag = "--" + key.replace("_", "-")
        assert command.count(flag) == 1 and float(command[command.index(flag) + 1]) == value
    assert options == {"scale_loss_weight": 1e-6, "opac_loss_weight": 0, "aux_loss_time": 2}


@pytest.mark.parametrize(
    "options",
    [
        [],
        {"unknown": 1},
        {"scale_loss_weight": True},
        {"opac_loss_weight": "0"},
        {"scale_loss_weight": float("nan")},
        {"scale_loss_weight": 10**1000},
        {"opac_loss_weight": float("inf")},
        {"scale_loss_weight": -1e-6},
        {"scale_loss_weight": 1.1},
        {"aux_loss_time": -0.1},
        {"aux_loss_time": 2.1},
    ],
)
def test_invalid_regularization_never_creates_output_or_starts_process(
    tmp_path, monkeypatch, options
):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid regularization started training")

    monkeypatch.setattr("industry_cv.pipelines.gaussian_splatting.subprocess.Popen", forbidden)
    with pytest.raises(ValueError, match="regularization"):
        train_gaussian_splats(
            tmp_path / "absent-dataset",
            tmp_path / "run",
            executable=tmp_path / "absent-trainer",
            regularization=options,
        )
    assert not (tmp_path / "run").exists()


def test_learning_rates_are_explicit_and_retained_on_failure(tmp_path):
    dataset, executable = nested_dataset(tmp_path)
    seed = gaussian_seed(tmp_path / "previous.ply")
    rates = {
        "lr_mean": 2e-6,
        "lr_mean_end": 1e-6,
        "lr_coeffs_dc": 1e-3,
        "lr_opac": 2e-3,
        "lr_scale": 3e-3,
        "lr_scale_end": 2e-3,
        "lr_rotation": 2e-4,
    }
    original = dict(rates)
    with pytest.raises(RuntimeError, match="exited with 7"):
        train_gaussian_splats(
            dataset,
            tmp_path / "run",
            executable=executable,
            steps=100,
            start_step=95,
            initial_gaussians=seed,
            initialization_provenance={"source": "test"},
            learning_rates=rates,
            eval_split_every=2,
        )
    record = json.loads((tmp_path / "run/training.json").read_text())
    assert record["status"] == "failed" and record["updates_requested"] == 5
    assert record["learning_rates"] == rates == original
    for key, value in rates.items():
        flag = "--" + key.replace("_", "-")
        assert record["command"].count(flag) == 1
        assert float(record["command"][record["command"].index(flag) + 1]) == value
    assert not record["initialization"]["optimizer_state_restored"]


@pytest.mark.parametrize(
    "rates",
    [
        [],
        {"unknown": 1},
        {"lr_mean": True},
        {"lr_mean": "0.001"},
        {"lr_mean": 0},
        {"lr_mean": -1e-6},
        {"lr_mean": float("nan")},
        {"lr_scale": float("inf")},
        {"lr_opac": 10**1000},
        {"lr_rotation": 1.1},
    ],
)
def test_invalid_learning_rates_fail_before_output_or_process(tmp_path, monkeypatch, rates):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid learning rate started training")

    monkeypatch.setattr("industry_cv.pipelines.gaussian_splatting.subprocess.Popen", forbidden)
    with pytest.raises(ValueError, match="learning_rates"):
        train_gaussian_splats(
            tmp_path / "absent-dataset",
            tmp_path / "run",
            executable=tmp_path / "absent-trainer",
            learning_rates=rates,
        )
    assert not (tmp_path / "run").exists()
