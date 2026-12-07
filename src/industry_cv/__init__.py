"""Stable public API for reusable industrial vision; no robot orchestration."""

from .acquisition.rtsp import CameraConfig, RTSPCamera
from .acquisition.usb import USBCamera, USBCameraConfig
from .core.frame import Frame
from .detectors.button_battery import BatteryDetector, Detection, DetectorConfig
from .detectors.region_change import inspect_region_change
from .geometry.planar import PlanarCalibration
from .geometry.contact_geometry import (
    plane_from_board_pose,
    contact_axis_target,
    fit_spring_contact_tip,
    assess_spring_contact_tip,
)
from .geometry.board_observation import (
    estimate_board_pose,
    filter_board_observation,
    bounded_camera_correction,
    pose_scatter,
)
from .geometry.patch_tracking import track_patch_translation
from .pipelines.button_battery import ButtonBatteryPipeline
from .pipelines.camera_calibration import (
    CalibrationView,
    CameraCalibration,
    evaluate_corner_visits,
    restore_calibration_report,
)
from .profiles import list_profiles, load_profile
from .pipelines.scene_reconstruction import reconstruct_scene, export_gaussian_dataset
from .pipelines.known_scene import export_known_scene
from .pipelines.gaussian_splatting import train_gaussian_splats
from .pipelines.render_evaluation import evaluate_rendered_views
from .scene_viewer import export_gaussian_viewer
from .gaussian_camera_renderer import export_gaussian_camera_renderer
from .gaussian_cpu_renderer import GaussianCPURenderer

# Preserve the original public name; the canonical name now states the pipeline's scope.
VisionPipeline = ButtonBatteryPipeline

__all__ = [
    "inspect_region_change",
    "estimate_board_pose",
    "filter_board_observation",
    "bounded_camera_correction",
    "pose_scatter",
    "track_patch_translation",
    "plane_from_board_pose",
    "contact_axis_target",
    "fit_spring_contact_tip",
    "assess_spring_contact_tip",
    "BatteryDetector",
    "ButtonBatteryPipeline",
    "CalibrationView",
    "CameraCalibration",
    "CameraConfig",
    "Detection",
    "DetectorConfig",
    "Frame",
    "PlanarCalibration",
    "RTSPCamera",
    "USBCamera",
    "USBCameraConfig",
    "VisionPipeline",
    "evaluate_corner_visits",
    "restore_calibration_report",
    "reconstruct_scene",
    "export_known_scene",
    "export_gaussian_dataset",
    "train_gaussian_splats",
    "evaluate_rendered_views",
    "export_gaussian_viewer",
    "export_gaussian_camera_renderer",
    "GaussianCPURenderer",
    "list_profiles",
    "load_profile",
]
