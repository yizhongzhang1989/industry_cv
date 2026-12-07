"""Smoke-check an installed wheel outside the checkout (after installing the wheel).

Run with the target environment's Python: python scripts/check_installation.py
No camera/network access. Test images/config are explicit caller inputs, not library resources.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--calibration",
        action="store_true",
        help="also require calibration extra and initialized toolkit",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    with tempfile.TemporaryDirectory(prefix="industry-cv-install-") as folder:
        verify = """
import json
from pathlib import Path
import industry_cv
from industry_cv import BatteryDetector, DetectorConfig, Frame, ButtonBatteryPipeline, VisionPipeline
from industry_cv import load_profile
from industry_cv import inspect_region_change
import numpy as np
reference = np.zeros((12, 16, 3), np.uint8)
changed = reference.copy()
changed[3:7, 5:9, 0] = 255
inspection = inspect_region_change(reference, changed, [2, 2, 12, 10], pixel_threshold=40)
assert inspection["largest_component_box_xyxy"] == [5, 3, 9, 7]
assert inspection["changed_pixels"] == 16
from industry_cv import CalibrationView, CameraCalibration, evaluate_corner_visits
from industry_cv import reconstruct_scene, export_gaussian_dataset, train_gaussian_splats
from industry_cv import export_gaussian_viewer, export_known_scene
from industry_cv import export_gaussian_camera_renderer
from importlib.resources import files
assert callable(export_gaussian_camera_renderer)
assert files("industry_cv").joinpath("profiles/reconstruction/gaussian_camera.html").is_file()
assert callable(export_known_scene)
from industry_cv import evaluate_rendered_views
assert callable(evaluate_rendered_views)
from industry_cv import estimate_board_pose, filter_board_observation, bounded_camera_correction
from industry_cv import track_patch_translation, pose_scatter, plane_from_board_pose
from industry_cv import contact_axis_target, fit_spring_contact_tip, assess_spring_contact_tip
from industry_cv import USBCamera, USBCameraConfig, restore_calibration_report
assert callable(restore_calibration_report)
assert hasattr(CameraCalibration, "observe")
assert hasattr(CameraCalibration, "observe_marker_centers")
assert hasattr(CameraCalibration, "inspect_marker_region_codes")
assert hasattr(CameraCalibration, "propose_marker_region")
camera = USBCamera(USBCameraConfig(0))
camera.close()  # Construction/closing an unopened source must not open a device.
assert "site-packages" in Path(industry_cv.__file__).parts, industry_cv.__file__
assert VisionPipeline is ButtonBatteryPipeline
assert "roi" not in load_profile("button_battery/default")
assert load_profile("parts/lr41")["nominal_diameter_mm"] == 7.9
BatteryDetector(DetectorConfig(**load_profile("button_battery/default")))
print(industry_cv.__file__)
"""
        subprocess.run([sys.executable, "-I", "-c", verify], cwd=folder, env=env, check=True)
        toolkit = root / "third_party/camera_calibration_toolkit"
        if args.calibration:
            geometry_check = """
import sys
from industry_cv import CameraCalibration
pattern = {'pattern_id': 'grid_board', 'parameters': {
    'width': 3, 'height': 2, 'marker_size': .02, 'marker_spacing': .005}}
sequence = CameraCalibration(sys.argv[1], pattern).ordered_corners()
assert len(sequence['corners']) == 24
assert not sequence['motion_authorized']
"""
            subprocess.run(
                [sys.executable, "-I", "-c", geometry_check, str(toolkit)],
                cwd=folder,
                env=env,
                check=True,
            )
        result = subprocess.run(
            [sys.executable, "-I", "-m", "industry_cv", "profiles"],
            cwd=folder,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        assert "parts/lr41" in json.loads(result.stdout)["profiles"]
        output = Path(folder) / "result.json"
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-m",
                "industry_cv",
                "detect",
                str(root / "tests/data/button_battery/button_cells_side_light.jpg"),
                "--config",
                str(root / "examples/button_battery/configs/vision.json"),
                "--part-profile",
                "parts/lr41",
                "--output",
                str(output),
            ],
            cwd=folder,
            env=env,
            check=True,
        )
        data = json.loads(output.read_text())
        assert len(data["targets"]) == 100
        assert data["calibration"]["source"] == "estimated"
        assert all(t["position"]["z_mm"] == 3.6 for t in data["targets"])
    print("Installed package, packaged presets and CLI passed outside checkout.")


if __name__ == "__main__":
    main()
