# New file for: Chapter5_MultiCCD_PINN scaffold
"""Import smoke tests for the Chapter 5 scaffold."""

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
        "Current.Configs.thermal_cases",
        "Current.Configs.camera_presets",
        "Current.Configs.forward_quality",
        "Current.EquationModels.RadTrans3D_Complex",
        "Current.EquationModels._baseline_RadTrans3D_Complex",
        "Current.EquationModels.RadTrans3D_ThermalSingleBand",
        "Current.Training._baseline_train_3d_multicase",
        "Current.Training.train_3d_thermal_forward",
        "Current.Observation.ccd_geometry",
        "Current.Observation.noise_models",
        "Current.Utils.paths",
        "Current.Utils.io_formats",
        "Current.Utils.infer_intensity_points",
        "Current.Evaluation.generate_ccd_synthetic_dataset",
        "Current.Evaluation.stage1c_firstpass_information_sweep",
        "Current.Evaluation.validate_directional_pure_absorption_reference",
        "Current.Evaluation.validate_thermal_forward_smoke",
        "Current.Evaluation.reference_generate_chapter4_thesis_figures",
        "Current.Evaluation.reference_validate_3d_pure_absorption",
        "Current.Evaluation.reference_validate_pinn_vs_fmc_fixed",
    ]
    for module_name in modules:
        importlib.import_module(module_name)
