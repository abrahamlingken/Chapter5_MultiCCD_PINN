"""Assemble the Stage 1D.C review summary across raw/contracted/noise/bridge."""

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


DEFAULT_BOUNDED_OUTPUT_SUMMARY = (
    PROJECT_ROOT
    / "Artifacts"
    / "CCD_Synthetic"
    / "stage1d_b_evaluation"
    / "bounded_output_summary.json"
)
DEFAULT_NOISE_SOURCE_SUMMARY = (
    PROJECT_ROOT
    / "Artifacts"
    / "CCD_Synthetic"
    / "stage1d_c_noise_source_sensitivity"
    / "noise_source_sensitivity_summary.json"
)
DEFAULT_BRIDGE_GUARDRAIL_SUMMARY = (
    PROJECT_ROOT
    / "Artifacts"
    / "CCD_Synthetic"
    / "stage1d_c_bridge_guardrail"
    / "bridge_guardrail_summary.json"
)


def _write_csv(rows: list[dict[str, object]], out_path: Path) -> Path:
    fieldnames = [
        "object_name",
        "dataset_dir",
        "value_role",
        "source_array_role",
        "contract_mode",
        "noise_level",
        "min",
        "max",
        "mean",
        "negative_prediction_count",
        "count_above_1",
        "key_diff_metrics",
        "notes",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            if not isinstance(csv_row.get("key_diff_metrics"), str):
                csv_row["key_diff_metrics"] = json.dumps(
                    csv_row.get("key_diff_metrics", {}),
                    ensure_ascii=False,
                )
            if isinstance(csv_row.get("notes"), list):
                csv_row["notes"] = " | ".join(str(item) for item in csv_row["notes"])
            writer.writerow(csv_row)
    return out_path


def _from_bounded_row(row: dict[str, object]) -> dict[str, object]:
    if row["value_role"] == "raw":
        source_array_role = "raw"
    elif row["value_role"] == "contracted":
        source_array_role = "contracted"
    else:
        source_array_role = row.get("source_array_role", row.get("source_intensity_array"))
    key_diff_metrics = {
        "comparison_base_role": row.get("comparison_base_role"),
        "mean_abs_diff": row.get("mean_abs_diff"),
        "max_abs_diff": row.get("max_abs_diff"),
        "relative_l2": row.get("relative_l2"),
        "fraction_changed": row.get("fraction_changed"),
        "number_of_changed_points": row.get("number_of_changed_points"),
        "number_of_clipped_points": row.get("number_of_clipped_points"),
    }
    return {
        "object_name": f"{row['preset_name']} {row['value_role']}",
        "dataset_dir": row["dataset_dir"],
        "value_role": row["value_role"],
        "source_array_role": source_array_role,
        "contract_mode": row["contract_mode"],
        "noise_level": None,
        "min": row["min"],
        "max": row["max"],
        "mean": row["mean"],
        "negative_prediction_count": row["negative_prediction_count"],
        "count_above_1": row["count_above_1"],
        "key_diff_metrics": key_diff_metrics,
        "notes": ["Stage 1D.B bounded-output baseline row."],
    }


def _from_noise_row(row: dict[str, object]) -> dict[str, object]:
    return {
        "object_name": row["object_name"],
        "dataset_dir": row["dataset_dir"],
        "value_role": row["value_role"],
        "source_array_role": row["source_array_role"],
        "contract_mode": row["contract_mode"],
        "noise_level": row["noise_level"],
        "min": row["min"],
        "max": row["max"],
        "mean": row["mean"],
        "negative_prediction_count": row["negative_prediction_count"],
        "count_above_1": row["count_above_1"],
        "key_diff_metrics": {
            "mean_abs_diff_vs_source": row.get("mean_abs_diff_vs_source"),
            "max_abs_diff_vs_source": row.get("max_abs_diff_vs_source"),
            "relative_l2_vs_source": row.get("relative_l2_vs_source"),
            "fraction_changed": row.get("fraction_changed"),
            "number_of_changed_points": row.get("number_of_changed_points"),
        },
        "notes": ["Stage 1D.C noise-source sensitivity row."],
    }


def _from_bridge_row(row: dict[str, object]) -> dict[str, object]:
    return {
        "object_name": f"{row['preset_name']} {row['value_role']}",
        "dataset_dir": row["dataset_dir"],
        "value_role": row["value_role"],
        "source_array_role": row["source_array_role"],
        "contract_mode": row["contract_mode"],
        "noise_level": None,
        "min": row["min"],
        "max": row["max"],
        "mean": row["mean"],
        "negative_prediction_count": row["negative_prediction_count"],
        "count_above_1": row["count_above_1"],
        "key_diff_metrics": {
            "mean_abs_diff": row.get("mean_abs_diff"),
            "max_abs_diff": row.get("max_abs_diff"),
            "relative_l2": row.get("relative_l2"),
            "scale_ratio_mean": row.get("scale_ratio_mean"),
            "scale_ratio_max": row.get("scale_ratio_max"),
            "extreme_amplification_present": row.get("extreme_amplification_present"),
        },
        "notes": ["Stage 1D.C bridge guardrail row."],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Assemble the Stage 1D.C review summary across bounded-output, noise-source, and bridge studies."
    )
    parser.add_argument("--bounded-output-summary", default=str(DEFAULT_BOUNDED_OUTPUT_SUMMARY))
    parser.add_argument("--noise-source-summary", default=str(DEFAULT_NOISE_SOURCE_SUMMARY))
    parser.add_argument("--bridge-guardrail-summary", default=str(DEFAULT_BRIDGE_GUARDRAIL_SUMMARY))
    parser.add_argument(
        "--outdir",
        default=str(get_artifacts_dir() / "CCD_Synthetic" / "stage1d_c_review"),
    )
    return parser


def run_review_summary(args: argparse.Namespace) -> dict[str, object]:
    bounded = load_json(Path(args.bounded_output_summary))
    noise = load_json(Path(args.noise_source_summary))
    bridge = load_json(Path(args.bridge_guardrail_summary))
    outdir = ensure_dir(Path(args.outdir))

    rows: list[dict[str, object]] = []
    for bounded_row in bounded["rows"]:
        if bounded_row["preset_name"].startswith("GI_") and bounded_row["value_role"] in {
            "raw",
            "contracted",
        }:
            rows.append(_from_bounded_row(bounded_row))
    for noise_row in noise["rows"]:
        rows.append(_from_noise_row(noise_row))
    for bridge_row in bridge["rows"]:
        rows.append(_from_bridge_row(bridge_row))

    payload = {
        "review_kind": "stage1d_c_review_summary",
        "rows": rows,
        "preferred_noise_source_role": noise["default_recommended_noise_source_role"],
        "bridge_guardrail_status": bridge["bridge_guardrail"]["recommended_status"],
        "bridge_guardrail_blockers": bridge["bridge_guardrail"]["primary_blockers"],
        "stage_boundary": "stage1d_c_only",
        "readiness_summary": {
            "go_for_further_restricted_protocol_hardening": True,
            "go_for_thesis_grade_scientific_production": False,
            "go_for_inverse": False,
        },
        "notes": [
            "This review summary merges Stage 1D.B bounded-output baselines with the Stage 1D.C noise-source and bridge-guardrail studies.",
            "The goal is reviewer-facing readiness clarification, not a new scientific claim.",
        ],
    }
    json_path = save_json(payload, outdir / "stage1d_c_review_summary.json")
    csv_path = _write_csv(rows, outdir / "stage1d_c_review_summary.csv")
    return {
        "payload": payload,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }


def main() -> int:
    args = build_parser().parse_args()
    result = run_review_summary(args)
    print(json.dumps(result["payload"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
