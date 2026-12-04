import copy

import cv2
import numpy as np
import pytest

from industry_cv import export_known_scene, export_gaussian_dataset

pycolmap = pytest.importorskip("pycolmap")


def scene(tmp_path):
    points = {
        "a": [-0.05, -0.05, 0],
        "b": [0.05, -0.05, 0],
        "c": [0.05, 0.05, 0],
        "d": [-0.05, 0.05, 0],
    }
    views = []
    for i, x in enumerate([-0.1, 0, 0.1]):
        image = np.full((100, 160, 3), 40 * i, np.uint8)
        name = f"{i}.png"
        assert cv2.imwrite(str(tmp_path / name), image)
        transform = np.eye(4)
        transform[:3, 3] = [x, 0, 0.5]
        camera = pycolmap.Camera(model="PINHOLE", width=160, height=100, params=[100, 100, 80, 50])
        pixels = camera.img_from_cam(np.array(list(points.values())) + transform[:3, 3])
        views.append(
            {
                "name": name,
                "image_size": [160, 100],
                "camera_model": "PINHOLE",
                "camera_params": [100, 100, 80, 50],
                "world_to_camera": transform.tolist(),
                "observations": [
                    {"landmark_id": key, "pixel": p.tolist()} for key, p in zip(points, pixels)
                ],
            }
        )
    return views, points


def test_known_geometry_survives_colmap_export_and_gaussian_undistortion(tmp_path):
    views, points = scene(tmp_path)
    output = tmp_path / "model"
    result = export_known_scene(
        tmp_path, output, views, points, provenance={"source": "synthetic analytical geometry"}
    )
    assert result["status"] == "provided_geometry"
    assert not result["metric_scale_verified"] and not result["camera_calibration_accepted"]
    model = pycolmap.Reconstruction(output)
    assert model.num_reg_images() == 3 and model.num_points3D() == 4
    for point in model.points3D.values():
        assert point.track.length() == 3
    for i, view in enumerate(views, 1):
        np.testing.assert_allclose(
            model.images[i].cam_from_world().matrix(), np.array(view["world_to_camera"])[:3]
        )
    exported = export_gaussian_dataset(output, tmp_path, tmp_path / "dataset", max_image_size=160)
    assert exported["status"] == "exported" and exported["points3d"] == 4
    with pytest.raises(FileExistsError):
        export_known_scene(tmp_path, output, views, points, provenance={"source": "test"})


@pytest.mark.parametrize("bad", ["pose", "id", "duplicate", "size", "path", "nan", "behind"])
def test_bad_observations_never_write_a_model(tmp_path, bad):
    views, points = scene(tmp_path)
    if bad == "pose":
        views[0]["world_to_camera"][0][3] += 0.02
    if bad == "id":
        views[0]["observations"][0]["landmark_id"] = "unknown"
    if bad == "duplicate":
        views[0]["observations"][0] = copy.deepcopy(views[0]["observations"][1])
    if bad == "size":
        views[0]["image_size"] = [20, 20]
    if bad == "path":
        views[0]["name"] = "../outside.png"
    if bad == "nan":
        views[0]["camera_params"][0] = float("nan")
    if bad == "behind":
        views[0]["world_to_camera"][2][3] = -0.5
    with pytest.raises(ValueError):
        export_known_scene(
            tmp_path, tmp_path / "model", views, points, provenance={"source": "test"}
        )
    assert not (tmp_path / "model").exists()


def test_repeated_images_and_absent_provenance_rejected(tmp_path):
    views, points = scene(tmp_path)
    with pytest.raises(ValueError, match="provenance"):
        export_known_scene(tmp_path, tmp_path / "model", views, points, provenance={})
    (tmp_path / "1.png").write_bytes((tmp_path / "0.png").read_bytes())
    with pytest.raises(ValueError, match="duplicate images"):
        export_known_scene(
            tmp_path, tmp_path / "model", views, points, provenance={"source": "test"}
        )


def test_coincident_landmarks_with_different_ids_are_not_independent_points(tmp_path):
    views, points = scene(tmp_path)
    points["d"] = points["a"]
    with pytest.raises(ValueError, match="noncollinear"):
        export_known_scene(
            tmp_path, tmp_path / "model", views, points, provenance={"source": "test"}
        )
    assert not (tmp_path / "model").exists()


def test_evaluation_pixels_do_not_contribute_to_initial_colors(tmp_path):
    views, points = scene(tmp_path)
    output = tmp_path / "model"
    result = export_known_scene(
        tmp_path,
        output,
        views,
        points,
        provenance={"source": "synthetic training/evaluation split"},
        color_view_names=["0.png", "1.png"],
    )
    assert result["color_view_names"] == ["0.png", "1.png"]
    assert set(result["color_observation_counts"].values()) == {2}
    model = pycolmap.Reconstruction(output)
    for point in model.points3D.values():
        np.testing.assert_array_equal(point.color, [20, 20, 20])
        assert point.track.length() == 3
    # Alter only held-out pixels: geometry and initial colors must remain identical.
    assert cv2.imwrite(str(tmp_path / "2.png"), np.full((100, 160, 3), 255, np.uint8))
    export_known_scene(
        tmp_path,
        tmp_path / "changed",
        views,
        points,
        provenance={"source": "changed held-out pixels"},
        color_view_names=["0.png", "1.png"],
    )
    changed = pycolmap.Reconstruction(tmp_path / "changed")
    for key, point in model.points3D.items():
        np.testing.assert_array_equal(changed.points3D[key].color, point.color)
        np.testing.assert_array_equal(changed.points3D[key].xyz, point.xyz)


@pytest.mark.parametrize("names", [[], ["unknown"], ["0.png", "0.png"], "0.png", [None]])
def test_invalid_color_selection_never_writes_model(tmp_path, names):
    views, points = scene(tmp_path)
    with pytest.raises(ValueError, match="color_view_names"):
        export_known_scene(
            tmp_path,
            tmp_path / "model",
            views,
            points,
            provenance={"source": "test"},
            color_view_names=names,
        )
    assert not (tmp_path / "model").exists()


def test_no_fallback_to_evaluation_color_for_unseen_training_landmark(tmp_path):
    views, points = scene(tmp_path)
    points["e"] = [0, 0, 0]
    for i in (1, 2):
        views[i]["observations"].append({"landmark_id": "e", "pixel": [80 + 20 * (i - 1), 50]})
    with pytest.raises(ValueError, match="no selected color observation"):
        export_known_scene(
            tmp_path,
            tmp_path / "model",
            views,
            points,
            provenance={"source": "test"},
            color_view_names=["0.png"],
        )
    assert not (tmp_path / "model").exists()
