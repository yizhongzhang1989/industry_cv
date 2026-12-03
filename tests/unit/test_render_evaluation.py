import json

import cv2
import numpy as np
import pytest

from industry_cv import evaluate_rendered_views


def images(tmp_path, reference, rendered, mask=None):
    for label, value in [("reference", reference), ("render", rendered), ("mask", mask)]:
        directory = tmp_path / label
        directory.mkdir()
        if value is not None:
            assert cv2.imwrite(str(directory / "view.png"), value)
    return tmp_path / "reference", tmp_path / "render", tmp_path / "mask"


def test_constant_offset_has_analytic_psnr_and_ssim(tmp_path):
    a = np.full((32, 40, 3), 100, np.uint8)
    reference, render, _ = images(tmp_path, a, a + 10)
    result = evaluate_rendered_views(reference, render, ["view.png"])
    row = result["views"][0]
    assert result["status"] == "evaluated"
    assert not result["quality_accepted"]
    assert row["mse"] == 100
    assert row["psnr_db"] == pytest.approx(20 * np.log10(255 / 10))
    c1 = (0.01 * 255) ** 2
    assert row["ssim"] == pytest.approx((2 * 100 * 110 + c1) / (100**2 + 110**2 + c1))
    assert row["ssim_rgb_windows"] == (32 - 10) * (40 - 10) * 3
    assert len(row["sha256"]["render"]) == 64
    json.dumps(result, allow_nan=False)


def test_mask_excludes_error_and_its_ssim_neighbourhood(tmp_path):
    rng = np.random.default_rng(42)
    a = rng.integers(0, 256, (40, 60, 3), dtype=np.uint8)
    b = a.copy()
    b[:, :20] = 255 - b[:, :20]
    mask = np.full(a.shape[:2], 255, np.uint8)
    mask[:, :20] = 0
    reference, render, masks = images(tmp_path, a, b, mask)
    result = evaluate_rendered_views(reference, render, ["view.png"], masks=masks)
    row = result["views"][0]
    assert row["mse"] == 0
    assert row["ssim"] == pytest.approx(1)
    assert row["perfect_match"] and row["psnr_db"] is None
    assert row["valid_pixels"] == 40 * 40
    assert row["ssim_rgb_windows"] == 30 * 30 * 3
    assert result["aggregate"]["perfect_match"]
    json.dumps(result, allow_nan=False)


def test_missing_declared_views_stay_in_result(tmp_path):
    a = np.full((32, 32, 3), 100, np.uint8)
    reference, render, _ = images(tmp_path, a, a + 10)
    assert cv2.imwrite(str(reference / "missing.png"), a)
    result = evaluate_rendered_views(reference, render, ["missing.png", "view.png"])
    assert result["status"] == "incomplete"
    assert result["expected_views"] == 2 and result["measured_views"] == 1
    assert [row["name"] for row in result["views"]] == ["missing.png", "view.png"]
    assert result["views"][0]["missing"] == ["render"]
    assert set(result["views"][0]["sha256"]) == {"reference"}
    assert result["aggregate"]["views"] == 1


@pytest.mark.parametrize("invalid", ["shape", "tiny_mask", "soft_mask", "missing_mask", "corrupt"])
def test_invalid_pixel_grids_or_masks_cannot_be_scored(tmp_path, invalid):
    a = np.full((32, 32, 3), 100, np.uint8)
    b = a[:16] if invalid == "shape" else a.copy()
    mask = np.full(a.shape[:2], 255, np.uint8)
    if invalid == "tiny_mask":
        mask[:] = 0
        mask[2:10, 2:10] = 255
    elif invalid == "soft_mask":
        mask[3, 5] = 128
    elif invalid == "missing_mask":
        mask = None
    reference, render, masks = images(tmp_path, a, b, mask)
    if invalid == "corrupt":
        (render / "view.png").write_bytes(b"not an image")
    result = evaluate_rendered_views(reference, render, ["view.png"], masks=masks)
    assert result["status"] == "incomplete" and result["measured_views"] == 0
    assert result["aggregate"] is None
    assert result["views"][0]["status"] in {"invalid", "missing"}


@pytest.mark.parametrize(
    "names", [[], ["../view.png"], ["/view.png"], ["view.png", "./view.png"], "view.png"]
)
def test_explicit_unique_relative_identities_required(tmp_path, names):
    with pytest.raises(ValueError):
        evaluate_rendered_views(tmp_path, tmp_path, names)


def test_aggregate_uses_every_pixel_instead_of_mean_decibels(tmp_path):
    a = np.full((32, 32, 3), 100, np.uint8)
    reference, render, _ = images(tmp_path, a, a + 10)
    assert cv2.imwrite(str(reference / "larger.png"), np.tile(a, (2, 1, 1)))
    assert cv2.imwrite(str(render / "larger.png"), np.tile(a + 20, (2, 1, 1)))
    result = evaluate_rendered_views(reference, render, ["view.png", "larger.png"])
    assert result["aggregate"]["mse"] == 300
    assert result["aggregate"]["psnr_db"] == pytest.approx(10 * np.log10(255**2 / 300))
