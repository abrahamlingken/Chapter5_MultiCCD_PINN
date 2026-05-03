"""Lightweight artifact checker for Stage 2A.Fix-BC."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Utils.io_formats import load_json  # noqa: E402
    from Current.Utils.paths import get_artifacts_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Utils.io_formats import load_json  # noqa: E402
    from Current.Utils.paths import get_artifacts_dir  # noqa: E402


DEFAULT_CASE = "TH_A_PureAbsorption"
DEFAULT_RUNS = ("fix_bc_v1_weighted", "fix_bc_v2_weighted_balanced")
DEFAULT_PRESETS = (
    "GI_LOW_INFO_4CAM_16x16",
    "GI_MID_INFO_8CAM_24x24",
    "GI_HIGH_INFO_12CAM_32x32",
)


def _require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(str(path))


def run_check(case_name: str, run_names: tuple[str, ...]) -> dict[str, object]:
    root = get_artifacts_dir() / "Forward_BC_Fix_Study" / case_name
    _require(root / "stage2a_fix_bc_summary.json")
    _require(root / "stage2a_fix_bc_summary.csv")
    _require(root / "stage2a_fix_bc_decision_report.md")
    for run_name in run_names:
        run_root = root / run_name
        for relative in (
            "boundary_audit_summary.json",
            "boundary_audit_by_surface.csv",
            "boundary_audit_by_sdotn.csv",
            "micro_ray_comparison.json",
            "micro_ray_comparison.csv",
        ):
            _require(run_root / relative)
        for preset_name in DEFAULT_PRESETS:
            _require(run_root / preset_name / "comparison_summary_raw_fixbc_vs_ref.json")
            _require(run_root / preset_name / "per_ray_comparison_raw_fixbc_vs_ref.csv")
    summary = load_json(root / "stage2a_fix_bc_summary.json")
    return {
        "stage2a_fix_bc_artifact_check": "PASS",
        "case_name": case_name,
        "run_names": list(run_names),
        "summary_path": str(root / "stage2a_fix_bc_summary.json"),
        "minimum_standard": summary["meets_minimum_effective_standard"],
        "ideal_standard": summary["meets_ideal_standard"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Stage 2A.Fix-BC artifacts.")
    parser.add_argument("--case", default=DEFAULT_CASE)
    parser.add_argument("--runs", nargs="*", default=list(DEFAULT_RUNS))
    args = parser.parse_args()
    result = run_check(str(args.case), tuple(str(item) for item in args.runs))
    print(result["stage2a_fix_bc_artifact_check"])
    print(f"minimum_standard={result['minimum_standard']}")
    print(f"ideal_standard={result['ideal_standard']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
