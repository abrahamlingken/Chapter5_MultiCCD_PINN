"""Lightweight artifact checker for Stage 2A.Forward-Formalization."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Utils.io_formats import load_json  # noqa: E402
    from Current.Utils.paths import get_artifacts_dir, get_results_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Utils.io_formats import load_json  # noqa: E402
    from Current.Utils.paths import get_artifacts_dir, get_results_dir  # noqa: E402


DEFAULT_CASE = "TH_A_PureAbsorption"
DEFAULT_RUN_NAME = "formal_fixbc2_v1"
DEFAULT_SEED_DIR = "seed_000"
DEFAULT_PRESETS = (
    "GI_LOW_INFO_4CAM_16x16",
    "GI_MID_INFO_8CAM_24x24",
    "GI_HIGH_INFO_12CAM_32x32",
)


def _require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(str(path))


def run_check(case_name: str, run_name: str, seed_dir: str) -> dict[str, object]:
    results_root = get_results_dir() / "Chapter5_Forward_Formal" / case_name / run_name / seed_dir
    artifact_root = get_artifacts_dir() / "Forward_Formal_Validation" / case_name / run_name
    for relative in (
        "model_init.pt",
        "model_final.pt",
        "model_state_dict.pt",
        "model_best_by_validation.pt",
        "model_best_by_validation_state_dict.pt",
        "case_config.json",
        "physics_config.json",
        "formal_forward_config.json",
        "training_info.json",
        "training_monitor_history.json",
        "training_monitor_summary.json",
        "checkpoint_selection_summary.json",
        "boundary_sampling_summary.json",
        "quality_summary.json",
        "artifact_manifest.json",
    ):
        _require(results_root / relative)
    for relative in (
        "formal_forward_validation_summary.json",
        "formal_forward_validation_summary.csv",
        "gate_decision.json",
        "gate_decision_report.md",
        "boundary_audit_summary.json",
        "boundary_audit_by_surface.csv",
        "boundary_audit_by_sdotn.csv",
        "micro_ray_comparison.json",
        "micro_ray_comparison.csv",
        "random_ray_validation_summary.json",
        "random_ray_validation.csv",
        "boundedness_audit_summary.json",
        "seed_stability_summary.json",
        "formal_forward_figure_manifest.json",
    ):
        _require(artifact_root / relative)
    for preset_name in DEFAULT_PRESETS:
        _require(artifact_root / preset_name / "comparison_summary_raw_formal_vs_ref.json")
        _require(artifact_root / preset_name / "per_ray_comparison_raw_formal_vs_ref.csv")
    summary = load_json(artifact_root / "formal_forward_validation_summary.json")
    return {
        "stage2a_formal_forward_artifact_check": "PASS",
        "case_name": case_name,
        "run_name": run_name,
        "seed_dir": seed_dir,
        "minimum_gate": summary["gate_decision"]["minimum_formal_candidate_gate"]["status"],
        "thesis_gate": summary["gate_decision"]["thesis_grade_forward_gate"]["status"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Stage 2A formal forward artifacts.")
    parser.add_argument("--case", default=DEFAULT_CASE)
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--seed-dir", default=DEFAULT_SEED_DIR)
    args = parser.parse_args()
    result = run_check(str(args.case), str(args.run_name), str(args.seed_dir))
    print(result["stage2a_formal_forward_artifact_check"])
    print(f"minimum_gate={result['minimum_gate']}")
    print(f"thesis_gate={result['thesis_gate']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
