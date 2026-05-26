# New file for: Chapter5_MultiCCD_PINN scaffold
"""Configuration helpers for Chapter 5 thermal cases and CCD presets."""

from .camera_presets import CAMERA_PRESETS, CameraPreset, get_camera_preset
from .detector_presets import (
    DETECTOR_PRESETS,
    BoundaryDetectorPreset,
    DEFAULT_DETECTOR_PRESETS,
    DEFAULT_HIGH_DETECTOR_PRESET,
    DEFAULT_LOW_DETECTOR_PRESET,
    DEFAULT_MID_DETECTOR_PRESET,
    get_detector_preset,
)
from .forward_quality import (
    FORWARD_QUALITY_PRESETS,
    ForwardQualityPreset,
    get_forward_quality_preset,
)
from .thermal_cases import THERMAL_CASES, ThermalCaseConfig, get_thermal_case

__all__ = [
    "CAMERA_PRESETS",
    "CameraPreset",
    "DETECTOR_PRESETS",
    "BoundaryDetectorPreset",
    "DEFAULT_DETECTOR_PRESETS",
    "DEFAULT_HIGH_DETECTOR_PRESET",
    "DEFAULT_LOW_DETECTOR_PRESET",
    "DEFAULT_MID_DETECTOR_PRESET",
    "FORWARD_QUALITY_PRESETS",
    "ForwardQualityPreset",
    "THERMAL_CASES",
    "ThermalCaseConfig",
    "get_camera_preset",
    "get_detector_preset",
    "get_forward_quality_preset",
    "get_thermal_case",
]
