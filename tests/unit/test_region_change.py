import json

import numpy as np
import pytest

from industry_cv import inspect_region_change


def test_fixed_region_counts_changes_and_reports_original_image_coordinates():
    reference = np.full((30, 40, 3), 100, np.uint8)
    current = reference.copy()
    current[12:15, 17:21, 2] = 170
    current[:5, :5] = 255  # Outside the chosen region.
    before = current.copy()
    result = inspect_region_change(reference, current, [10, 10, 30, 25], pixel_threshold=40)
    assert result["changed_pixels"] == result["largest_component_area_px"] == 12
    assert result["changed_fraction"] == 12 / 300
    assert result["largest_component_box_xyxy"] == [17, 12, 21, 15]
    assert result["maximum_channel_difference"] == 70
    assert np.array_equal(current, before)
    assert np.all(reference == 100)
    json.dumps(result, allow_nan=False)


def test_strict_threshold_and_unsigned_difference_do_not_hide_darkening():
    reference = np.full((4, 5), 200, np.uint8)
    current = reference.copy()
    current[1, 1] = 160
    current[2, 2] = 159
    result = inspect_region_change(reference, current, [0, 0, 5, 4], pixel_threshold=40)
    assert result["changed_pixels"] == 1
    assert result["largest_component_box_xyxy"] == [2, 2, 3, 3]


def test_diagonal_pixels_form_one_component_without_removing_small_changes():
    reference = np.zeros((8, 8), np.uint8)
    current = reference.copy()
    current[1, 1] = current[2, 2] = current[3, 3] = 255
    current[6, 6] = 255
    result = inspect_region_change(reference, current, [0, 0, 8, 8], pixel_threshold=0)
    assert result["changed_components"] == 2
    assert result["changed_pixels"] == 4
    assert result["largest_component_area_px"] == 3
    assert result["largest_component_box_xyxy"] == [1, 1, 4, 4]


def test_lighting_change_is_measured_without_normalization_or_background_adaptation():
    reference = np.full((10, 12, 3), 90, np.uint8)
    current = np.full_like(reference, 140)
    first = inspect_region_change(reference, current, [2, 3, 9, 8], pixel_threshold=40)
    second = inspect_region_change(reference, current, [2, 3, 9, 8], pixel_threshold=40)
    assert first == second
    assert first["changed_fraction"] == 1
    assert first["largest_component_area_px"] == 35
    assert first["largest_component_box_xyxy"] == [2, 3, 9, 8]


def test_unchanged_noncontiguous_input_is_valid_without_a_clearance_claim():
    image = np.full((8, 12, 3), 100, np.uint8)[:, ::2]
    result = inspect_region_change(image, image.copy(), [0, 0, 6, 8], pixel_threshold=0)
    assert result["changed_pixels"] == result["changed_components"] == 0
    assert result["largest_component_box_xyxy"] is None
    assert result["largest_component_area_px"] == 0
    assert "scene clearance" in result["scope"]


@pytest.mark.parametrize("threshold", [True, -1, 256, float("nan"), float("inf"), "40"])
def test_invalid_threshold_fails(threshold):
    image = np.zeros((10, 12, 3), np.uint8)
    with pytest.raises(ValueError, match="pixel_threshold"):
        inspect_region_change(image, image, [0, 0, 12, 10], pixel_threshold=threshold)


@pytest.mark.parametrize(
    "roi",
    [
        [0, 0, 0, 5],
        [-1, 0, 5, 5],
        [0, 0, 13, 5],
        [0, 0, 5, 11],
        [0, 0, 4.5, 5],
        [0, 0, 5],
        [False, False, True, True],
        ["0", "0", "5", "5"],
        [0, 0, float("nan"), 5],
    ],
)
def test_invalid_region_fails(roi):
    image = np.zeros((10, 12, 3), np.uint8)
    with pytest.raises(ValueError, match="ROI"):
        inspect_region_change(image, image, roi, pixel_threshold=40)


@pytest.mark.parametrize(
    "current",
    [
        np.zeros((11, 12, 3), np.uint8),
        np.zeros((10, 12, 3), np.float32),
        np.zeros((10, 12, 4), np.uint8),
        np.zeros((0, 12, 3), np.uint8),
        None,
    ],
)
def test_incompatible_images_fail_instead_of_resizing_or_converting(current):
    reference = np.zeros((10, 12, 3), np.uint8)
    with pytest.raises(ValueError, match="matching nonempty"):
        inspect_region_change(reference, current, [0, 0, 12, 10], pixel_threshold=40)
