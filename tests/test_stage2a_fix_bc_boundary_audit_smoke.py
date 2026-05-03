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


def test_stage2a_fix_bc_boundary_audit_fields_exist() -> None:
    summary_path = _selected_run_root() / "boundary_audit_summary.json"
    assert summary_path.exists()
    summary = load_json(summary_path)
    overall = summary["overall"]
    for key in ("mean", "std", "rmse", "q50", "q90", "q95", "max", "positive_fraction"):
        assert key in overall
    assert summary["by_surface"]
    assert "boundary_inflow_prediction_histogram" in summary["figure_paths"]
    assert not str(summary["checkpoint_path"]).startswith("C:")
