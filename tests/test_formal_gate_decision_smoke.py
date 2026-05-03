from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Current.Evaluation.stage2a_formal_forward_validation import compute_gate_decision


def _summary_template():
    return {
        "boundary_audit": {"overall": {"rmse": 0.15, "q95": 0.30, "mean": 0.08}},
        "micro_ray": {"overall": {"short_path_mean_abs_diff": 0.08}},
        "preset_rows": [
            {
                "preset_name": "GI_LOW_INFO_4CAM_16x16",
                "relative_l2": 0.09,
                "baseline_raw_relative_l2": 0.20,
                "mean_abs_diff": 0.07,
                "baseline_raw_mean_abs_diff": 0.10,
            },
            {
                "preset_name": "GI_MID_INFO_8CAM_24x24",
                "relative_l2": 0.09,
                "baseline_raw_relative_l2": 0.25,
                "mean_abs_diff": 0.07,
                "baseline_raw_mean_abs_diff": 0.12,
            },
            {
                "preset_name": "GI_HIGH_INFO_12CAM_32x32",
                "relative_l2": 0.09,
                "baseline_raw_relative_l2": 0.22,
                "mean_abs_diff": 0.07,
                "baseline_raw_mean_abs_diff": 0.08,
            },
        ],
        "boundedness_audit": {
            "aggregate": {
                "mean_negative_fraction": 0.01,
                "mean_above_1_fraction": 0.02,
            }
        },
        "fixbc_v2_boundedness": {
            "aggregate": {
                "mean_negative_fraction": 0.05,
                "mean_above_1_fraction": 0.08,
            }
        },
    }


def test_gate_decision_passes_minimum_but_not_thesis_by_default():
    decision = compute_gate_decision(_summary_template())
    assert decision["minimum_formal_candidate_gate"]["status"] == "PASS"
    assert decision["thesis_grade_forward_gate"]["status"] == "FAIL"


def test_gate_decision_fails_when_boundary_is_bad():
    summary = _summary_template()
    summary["boundary_audit"]["overall"]["rmse"] = 0.35
    decision = compute_gate_decision(summary)
    assert decision["minimum_formal_candidate_gate"]["status"] == "FAIL"
