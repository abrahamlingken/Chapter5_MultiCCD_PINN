"""Assemble the Stage 1D.D review summary."""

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


DEFAULT_NOISE_POLICY_SUMMARY = (
    PROJECT_ROOT
    / "Artifacts"
    / "CCD_Synthetic"
    / "stage1d_d_noise_policy_sweep"
    / "noise_policy_summary.json"
)
DEFAULT_BRIDGE_CRITERIA_SUMMARY = (
    PROJECT_ROOT
    / "Artifacts"
    / "CCD_Synthetic"
    / "stage1d_d_bridge_criteria"
    / "bridge_criteria_summary.json"
)


def _write_csv(rows: list[dict[str, object]], out_path: Path) -> Path:
    fieldnames = [
        "category",
        "preset_name",
        "source_array_role",
        "contract_mode",
        "noise_level",
        "key_metrics",
        "recommended_status",
        "notes",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            if not isinstance(csv_row.get("key_metrics"), str):
                csv_row["key_metrics"] = json.dumps(csv_row.get("key_metrics", {}), ensure_ascii=False)
            if isinstance(csv_row.get("notes"), list):
                csv_row["notes"] = " | ".join(str(item) for item in csv_row["notes"])
            writer.writerow(csv_row)
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Assemble the Stage 1D.D review summary."
    )
    parser.add_argument("--noise-policy-summary", default=str(DEFAULT_NOISE_POLICY_SUMMARY))
    parser.add_argument("--bridge-criteria-summary", default=str(DEFAULT_BRIDGE_CRITERIA_SUMMARY))
    parser.add_argument(
        "--outdir",
        default=str(get_artifacts_dir() / "CCD_Synthetic" / "stage1d_d_review"),
    )
    return parser


def run_review_summary(args: argparse.Namespace) -> dict[str, object]:
    noise_policy = load_json(Path(args.noise_policy_summary))
    bridge_criteria = load_json(Path(args.bridge_criteria_summary))
    outdir = ensure_dir(Path(args.outdir))

    rows: list[dict[str, object]] = []
    for preset_summary in noise_policy["per_preset"]:
        rows.append(
            {
                "category": "noise_policy",
                "preset_name": preset_summary["preset_name"],
                "source_array_role": preset_summary["recommended_noise_source_role"],
                "contract_mode": "clip_01_firstpass",
                "noise_level": noise_policy["noise_level"],
                "key_metrics": {
                    "contracted_source_reduces_above_1_after_noise": preset_summary[
                        "contracted_source_reduces_above_1_after_noise"
                    ],
                    "delta_count_above_1_raw_minus_contracted": preset_summary[
                        "delta_count_above_1_raw_minus_contracted"
                    ],
                    "delta_fraction_above_1_raw_minus_contracted": preset_summary[
                        "delta_fraction_above_1_raw_minus_contracted"
                    ],
                    "delta_mean_abs_diff_vs_source_contracted_minus_raw": preset_summary[
                        "delta_mean_abs_diff_vs_source_contracted_minus_raw"
                    ],
                },
                "recommended_status": preset_summary["recommended_noise_source_role"],
                "notes": [
                    "Cross-preset first-pass noise-source comparison row."
                ],
            }
        )

    rows.append(
        {
            "category": "bridge_guardrail",
            "preset_name": "GI_BRIDGE_PILOT_2CAM_8x8",
            "source_array_role": "scientific_bridge",
            "contract_mode": "report_only",
            "noise_level": None,
            "key_metrics": {
                "bridge_active_scale_ratio_mean": bridge_criteria["current_bridge_guardrail"][
                    "bridge_active_scale_ratio_mean"
                ],
                "bridge_active_scale_ratio_max": bridge_criteria["current_bridge_guardrail"][
                    "bridge_active_scale_ratio_max"
                ],
                "bridge_active_extreme_amplification_present": bridge_criteria[
                    "current_bridge_guardrail"
                ]["bridge_active_extreme_amplification_present"],
                "all_bridge_active_values_above_1": bridge_criteria[
                    "current_bridge_guardrail"
                ]["all_bridge_active_values_above_1"],
            },
            "recommended_status": bridge_criteria["recommended_status"],
            "notes": [
                "Bridge guardrail criteria row."
            ],
        }
    )

    rows.append(
        {
            "category": "overall",
            "preset_name": "stage1d_d_overall",
            "source_array_role": noise_policy["default_recommended_noise_source_role"],
            "contract_mode": "clip_01_firstpass",
            "noise_level": noise_policy["noise_level"],
            "key_metrics": {
                "default_noise_source_role_frozen": noise_policy["default_noise_source_role_frozen"],
                "contracted_source_reduces_above_1_after_noise_on_all_presets": noise_policy[
                    "contracted_source_reduces_above_1_after_noise_on_all_presets"
                ],
                "bridge_continue_to_higher_fidelity_bridge_pilot": bridge_criteria[
                    "continue_to_higher_fidelity_bridge_pilot"
                ],
            },
            "recommended_status": "stage1d_d_only",
            "notes": [
                "Stage-level summary row that combines the default first-pass noise policy and bridge stop/continue guardrails."
            ],
        }
    )

    payload = {
        "review_kind": "stage1d_d_review_summary",
        "rows": rows,
        "default_recommended_noise_source_role": noise_policy[
            "default_recommended_noise_source_role"
        ],
        "default_noise_source_role_frozen": noise_policy[
            "default_noise_source_role_frozen"
        ],
        "bridge_recommended_status": bridge_criteria["recommended_status"],
        "bridge_continue_to_higher_fidelity_bridge_pilot": bridge_criteria[
            "continue_to_higher_fidelity_bridge_pilot"
        ],
        "stage_boundary": "stage1d_d_only",
        "readiness_summary": {
            "go_for_further_restricted_protocol_hardening": True,
            "go_for_thesis_grade_scientific_production": False,
            "go_for_inverse": False,
        },
        "notes": [
            "Stage 1D.D freezes the first-pass default noise source role while keeping raw-source comparisons as explicit research controls.",
            "Bridge guardrails remain stop/continue criteria for restricted pilots only, not scientific production approval.",
        ],
    }
    json_path = save_json(payload, outdir / "stage1d_d_review_summary.json")
    csv_path = _write_csv(rows, outdir / "stage1d_d_review_summary.csv")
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
