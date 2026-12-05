import hashlib
import json

import numpy as np
import pytest

from industry_cv import export_gaussian_camera_renderer


@pytest.fixture
def inputs(tmp_path):
    fields = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"]
    fields += [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    model = tmp_path / "input.ply"
    model.write_text(
        "ply\nformat ascii 1.0\nelement vertex 1\n"
        + "".join(f"property float {name}\n" for name in fields)
        + "end_header\n0 0 2 0 0 0 1 -4 -4 -4 1 0 0 0\n"
    )
    assets = tmp_path / "assets"
    assets.mkdir()
    for name in ("three.module.js", "gaussian-splats-3d.module.js"):
        (assets / name).write_text("// Staging-only fixture, not a renderer.\n")
    return dict(
        model=model,
        output=tmp_path / "page",
        assets=assets,
        camera_matrix=[[400, 0, 319.5], [0, 405, 239.5], [0, 0, 1]],
        camera_to_world=np.eye(4),
        image_size=(640, 480),
    )


def test_export_preserves_camera_and_asset_identity_without_acceptance(inputs):
    pose = np.eye(4)
    pose[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    pose[:3, 3] = [0.1, -0.4, 3]
    inputs["camera_to_world"] = pose
    page = export_gaussian_camera_renderer(**inputs)
    record = json.loads((page.parent / "camera.json").read_text())
    assert record["status"] == "exported"
    np.testing.assert_array_equal(record["camera_to_world"], pose)
    assert record["camera_matrix"] == inputs["camera_matrix"]
    assert record["image_size"] == [640, 480]
    assert not record["antialiased"] and record["spherical_harmonics_degree"] == 2
    assert record["model"]["sha256"] == hashlib.sha256(inputs["model"].read_bytes()).hexdigest()
    for name, digest in record["assets_sha256"].items():
        assert (page.parent / name).read_bytes() == (inputs["assets"] / name).read_bytes()
        assert digest == hashlib.sha256((page.parent / name).read_bytes()).hexdigest()
    for key in (
        "metric_scale_verified",
        "camera_calibration_accepted",
        "coverage_verified",
        "robot_collision_geometry_accepted",
    ):
        assert record[key] is False
    assert "gaussianCameraRenderer" in page.read_text()
    with pytest.raises(FileExistsError):
        export_gaussian_camera_renderer(**inputs)
    assert json.loads((page.parent / "camera.json").read_text()) == record


@pytest.mark.parametrize(
    "field,value",
    [
        ("camera_matrix", [[400, 1, 319], [0, 400, 239], [0, 0, 1]]),
        ("camera_matrix", [[0, 0, 319], [0, 400, 239], [0, 0, 1]]),
        ("camera_matrix", [[400, 0, np.nan], [0, 400, 239], [0, 0, 1]]),
        ("camera_matrix", np.eye(4)),
        ("camera_to_world", np.diag([2, 2, 2, 1])),
        ("camera_to_world", np.diag([1, -1, 1, 1])),
        ("camera_to_world", np.diag([1, 1, 1, 2])),
        ("camera_to_world", np.eye(3)),
        ("image_size", (640.0, 480)),
        ("image_size", (True, 480)),
        ("image_size", (640, 0)),
        ("image_size", (4097, 480)),
        ("spherical_harmonics_degree", 3),
        ("spherical_harmonics_degree", True),
        ("antialiased", 1),
        ("near", 0),
        ("far", np.inf),
        ("far", 0.0001),
    ],
)
def test_invalid_camera_or_renderer_options_leave_no_output(inputs, field, value):
    inputs[field] = value
    with pytest.raises(ValueError):
        export_gaussian_camera_renderer(**inputs)
    assert not inputs["output"].exists()


def test_missing_asset_leaves_no_output(inputs):
    (inputs["assets"] / "three.module.js").unlink()
    with pytest.raises(FileNotFoundError):
        export_gaussian_camera_renderer(**inputs)
    assert not inputs["output"].exists()


def test_copy_failure_preserves_failed_manifest(inputs, monkeypatch):
    def fail(*args):
        raise OSError("disk failure")

    monkeypatch.setattr("industry_cv.gaussian_camera_renderer.shutil.copyfile", fail)
    with pytest.raises(OSError, match="disk failure"):
        export_gaussian_camera_renderer(**inputs)
    record = json.loads((inputs["output"] / "camera.json").read_text())
    assert record["status"] == "failed" and record["error"] == "disk failure"
    assert not (inputs["output"] / "index.html").exists()
