# New file for: Chapter5_MultiCCD_PINN scaffold
"""Configuration helpers for Chapter 5 thermal cases and CCD presets."""

from .camera_presets import CAMERA_PRESETS, CameraPreset, get_camera_preset
from .forward_quality import (
    FORWARD_QUALITY_PRESETS,
    ForwardQualityPreset,
    get_forward_quality_preset,
)
from .thermal_cases import THERMAL_CASES, ThermalCaseConfig, get_thermal_case

__all__ = [
    "CAMERA_PRESETS",
    "CameraPreset",
    "FORWARD_QUALITY_PRESETS",
    "ForwardQualityPreset",
    "THERMAL_CASES",
    "ThermalCaseConfig",
    "get_camera_preset",
    "get_forward_quality_preset",
    "get_thermal_case",
]
