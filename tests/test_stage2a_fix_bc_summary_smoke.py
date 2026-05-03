from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Current.Utils.io_formats import load_json


SUMMARY_PATH = (
    PROJECT_ROOT
    / "Artifacts"
    / "Forward_BC_Fix_Study"
    / "TH_A_PureAbsorption"
    / "stage2a_fix_bc_summary.json"
)


def test_stage2a_fix_bc_summary_fields_exist() -> None:
    assert SUMMARY_PATH.exists()
    summary = load_json(SUMMARY_PATH)
    assert summary["stage"] == "Stage 2A.Fix-BC"
    assert "meets_minimum_effective_standard" in summary
    assert "meets_ideal_standard" in summary
    assert summary["preset_rows"]
    for row in summary["preset_rows"]:
        for key in (
            "baseline_raw_relative_l2",
            "fixbc_raw_relative_l2",
            "relative_l2_improvement",
            "baseline_raw_mean_abs_diff",
            "fixbc_raw_mean_abs_diff",
            "mean_abs_diff_improvement",
        ):
            assert key in row
        assert not str(row["comparison_summary_raw_fixbc_vs_ref_path"]).startswith("C:")
