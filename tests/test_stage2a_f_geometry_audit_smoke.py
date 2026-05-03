from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Current.Evaluation.stage2a_f_forward_mismatch_diagnosis import (
    build_augmented_diagnostics,
    load_reference_comparison_inputs,
)


def test_stage2a_f_geometry_audit_smoke():
    inputs = load_reference_comparison_inputs(
        case_name="TH_A_PureAbsorption",
        preset_name="GI_LOW_INFO_4CAM_16x16",
        reference_name="REF_PURE_ABS_UNIT_CUBE_CONSTANT",
    )
    rows, geometry_summary, _ = build_augmented_diagnostics(inputs)
    assert len(rows) == geometry_summary["number_of_rays"]
    assert geometry_summary["outgoing_pass_fraction"] == 1.0
    assert geometry_summary["path_length_max_abs_diff"] <= 1.0e-12
    assert geometry_summary["theta_phi_direction_max_l2_diff"] <= 1.0e-8
