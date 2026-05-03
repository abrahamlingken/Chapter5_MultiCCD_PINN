"""Promote Stage 1D.C bridge guardrails into explicit continue/stop criteria."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Utils.io_formats import load_json, save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Utils.io_formats import load_json, save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402


DEFAULT_BRIDGE_GUARDRAIL_SUMMARY = (
    PROJECT_ROOT
    / "Artifacts"
    / "CCD_Synthetic"
    / "stage1d_c_bridge_guardrail"
    / "bridge_guardrail_summary.json"
)


def _write_csv(row: dict[str, object], out_path: Path) -> Path:
    fieldnames = [
        "bridge_dataset_dir",
        "selected_normalized_source_array",
        "scientific_bridge_source_array",
        "bridge_active_scale_ratio_mean",
        "bridge_active_scale_ratio_max",
        "bridge_active_extreme_amplification_present",
        "bridge_active_negative_prediction_count",
        "bridge_active_count_above_1",
        "all_bridge_active_values_above_1",
        "continue_max_scale_ratio_mean_threshold",
        "continue_requires_no_extreme_amplification",
        "continue_requires_not_all_values_above_1",
        "continue_requires_no_negative_predictions",
        "continue_to_higher_fidelity_bridge_pilot",
        "recommended_status",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Translate the Stage 1D.C bridge-risk probe into explicit continue/stop criteria."
    )
    parser.add_argument(
        "--bridge-guardrail-summary",
        default=str(DEFAULT_BRIDGE_GUARDRAIL_SUMMARY),
    )
    parser.add_argument(
        "--outdir",
        default=str(
            get_artifacts_dir()
            / "CCD_Synthetic"
            / "stage1d_d_bridge_criteria"
        ),
    )
    return parser


def run_bridge_criteria(args: argparse.Namespace) -> dict[str, object]:
    summary = load_json(Path(args.bridge_guardrail_summary))
    outdir = ensure_dir(Path(args.outdir))
    guard = summary["bridge_guardrail"]

    criteria = {
        "continue_max_scale_ratio_mean_threshold": 1000.0,
        "continue_requires_no_extreme_amplification": True,
        "continue_requires_not_all_values_above_1": True,
        "continue_requires_no_negative_predictions": True,
    }

    continue_to_higher_fidelity_bridge_pilot = bool(
        guard["bridge_active_scale_ratio_mean"] is not None
        and float(guard["bridge_active_scale_ratio_mean"])
        <= float(criteria["continue_max_scale_ratio_mean_threshold"])
        and not bool(guard["bridge_active_extreme_amplification_present"])
        and not bool(guard["all_bridge_active_values_above_1"])
        and int(guard["bridge_active_negative_prediction_count"]) == 0
    )

    if continue_to_higher_fidelity_bridge_pilot:
        recommended_status = "continue_restricted_bridge_hardening"
        stop_reasons: list[str] = []
    else:
        recommended_status = "stop_higher_fidelity_bridge_pilot"
        stop_reasons = list(guard["primary_blockers"])

    row = {
        "bridge_dataset_dir": summary["bridge_dataset_dir"],
        "selected_normalized_source_array": guard["selected_normalized_source_array"],
        "scientific_bridge_source_array": guard["scientific_bridge_source_array"],
        "bridge_active_scale_ratio_mean": guard["bridge_active_scale_ratio_mean"],
        "bridge_active_scale_ratio_max": guard["bridge_active_scale_ratio_max"],
        "bridge_active_extreme_amplification_present": guard[
            "bridge_active_extreme_amplification_present"
        ],
        "bridge_active_negative_prediction_count": guard[
            "bridge_active_negative_prediction_count"
        ],
        "bridge_active_count_above_1": guard["bridge_active_count_above_1"],
        "all_bridge_active_values_above_1": guard["all_bridge_active_values_above_1"],
        "continue_max_scale_ratio_mean_threshold": criteria[
            "continue_max_scale_ratio_mean_threshold"
        ],
        "continue_requires_no_extreme_amplification": criteria[
            "continue_requires_no_extreme_amplification"
        ],
        "continue_requires_not_all_values_above_1": criteria[
            "continue_requires_not_all_values_above_1"
        ],
        "continue_requires_no_negative_predictions": criteria[
            "continue_requires_no_negative_predictions"
        ],
        "continue_to_higher_fidelity_bridge_pilot": continue_to_higher_fidelity_bridge_pilot,
        "recommended_status": recommended_status,
    }

    payload = {
        "evaluation_kind": "stage1d_d_bridge_criteria",
        "bridge_dataset_dir": summary["bridge_dataset_dir"],
        "current_bridge_guardrail": guard,
        "criteria": criteria,
        "continue_to_higher_fidelity_bridge_pilot": continue_to_higher_fidelity_bridge_pilot,
        "recommended_status": recommended_status,
        "stop_reasons": stop_reasons,
        "notes": [
            "Stage 1D.D does not try to stabilize the bridge numerically; it turns the existing risk summary into explicit continue/stop guardrails.",
            "Passing these criteria would only justify a higher-fidelity restricted bridge pilot, not scientific production.",
        ],
    }
    json_path = save_json(payload, outdir / "bridge_criteria_summary.json")
    csv_path = _write_csv(row, outdir / "bridge_criteria_summary.csv")
    return {
        "payload": payload,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }


def main() -> int:
    args = build_parser().parse_args()
    result = run_bridge_criteria(args)
    print(json.dumps(result["payload"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
