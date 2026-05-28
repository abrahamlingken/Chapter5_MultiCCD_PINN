# New file for: Chapter5_MultiCCD_PINN scaffold
"""Import smoke tests for the curated Chapter 5 thesis-facing path."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_module_imports() -> None:
    modules = [
        "Current.Models.ModelClassTorch2",
        "Current.Models.joint_inverse_fields",
        "Current.Configs.detector_presets",
        "Current.Configs.inverse_quality",
        "Current.Configs.thermal_cases",
        "Current.EquationModels.RadTrans3D_ThermalSingleBand",
        "Current.EquationModels.RadTrans3D_ThermalInverseJoint",
        "Current.Observation.boundary_detector_geometry",
        "Current.Observation.noise_models",
        "Current.Evaluation.generate_ccd_synthetic_dataset",
        "Current.Evaluation.build_engineering15_six_config_gao_noise0to10_summary",
        "Current.Evaluation.build_engineering15_six_config_gao_noise0to10_fig65",
        "Current.Training.formal_forward_helpers",
        "Current.Training.inverse_joint_helpers",
        "Current.Training.train_3d_thermal_inverse_joint",
        "Current.Utils.inverse_measurement_io",
        "Current.Solvers.Inverse.temperature_recovery_single_band",
    ]
    for module_name in modules:
        importlib.import_module(module_name)
