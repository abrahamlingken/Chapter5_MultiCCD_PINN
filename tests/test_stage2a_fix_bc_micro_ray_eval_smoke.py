from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Current.Utils.io_formats import load_json


SUMMARY_PATH = (
    PROJECT_ROOT / "Artifacts" / "Forward_BC_Fix_Study" / "TH_A_PureAbsorption" / "stage2a_fix_bc_summary.json"
)


def _selected_run_root() -> Path:
    if SUMMARY_PATH.exists():
        summary = load_json(SUMMARY_PATH)
        run_name = summary["run_name"]
    else:
        run_name = "fix_bc_v1_weighted"
    return (
        PROJECT_ROOT
        / "Artifacts"
        / "Forward_BC_Fix_Study"
        / "TH_A_PureAbsorption"
        / str(run_name)
    )


def test_stage2a_fix_bc_micro_ray_summary_fields_exist() -> None:
    summary_path = _selected_run_root() / "micro_ray_comparison.json"
    assert summary_path.exists()
    summary = load_json(summary_path)
    overall = summary["overall"]
    for key in (
        "short_path_mean_signed_diff",
        "short_path_mean_abs_diff",
        "long_axial_path_mean_signed_diff",
        "near_tangent_path_mean_signed_diff",
    ):
        assert key in overall
    categories = {row["category"] for row in summary["by_category"]}
    assert {"short_path", "near_tangent_path", "long_axial_path", "oblique_path"} <= categories
    assert not str(summary["model_artifact"]).startswith("C:")
