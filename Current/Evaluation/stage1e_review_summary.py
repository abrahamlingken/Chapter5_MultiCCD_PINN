"""Assemble a Stage 1E review summary from stability, noise, and bridge outputs."""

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


DEFAULT_OUTPUT_STABILITY_SUMMARY = (
    PROJECT_ROOT
    / "Artifacts"
    / "CCD_Synthetic"
    / "stage1e_output_stability"
    / "output_stability_summary.json"
)
DEFAULT_NOISE_STRATEGY_SUMMARY = (
    PROJECT_ROOT
    / "Artifacts"
    / "CCD_Synthetic"
    / "stage1e_noise_strategy_review"
    / "noise_strategy_summary.json"
)
DEFAULT_BRIDGE_POLICY_SUMMARY = (
    PROJECT_ROOT
    / "Artifacts"
    / "CCD_Synthetic"
    / "stage1e_bridge_policy"
    / "bridge_policy_summary.json"
)


def _write_csv(rows: list[dict[str, object]], out_path: Path) -> Path:
    fieldnames = [
        "category",
        "object_name",
        "recommended_status",
        "notes",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Assemble the Stage 1E review summary.")
    parser.add_argument("--output-stability-summary", default=str(DEFAULT_OUTPUT_STABILITY_SUMMARY))
    parser.add_argument("--noise-strategy-summary", default=str(DEFAULT_NOISE_STRATEGY_SUMMARY))
    parser.add_argument("--bridge-policy-summary", default=str(DEFAULT_BRIDGE_POLICY_SUMMARY))
    parser.add_argument(
        "--outdir",
        default=str(get_artifacts_dir() / "CCD_Synthetic" / "stage1e_review"),
    )
    return parser


def run_review_summary(args: argparse.Namespace) -> dict[str, object]:
    output_stability = load_json(Path(args.output_stability_summary))
    noise_strategy = load_json(Path(args.noise_strategy_summary))
    bridge_policy = load_json(Path(args.bridge_policy_summary))
    outdir = ensure_dir(Path(args.outdir))

    recommended_output_stability_strategy = output_stability[
        "overall_recommended_output_stability_strategy"
    ]
    recommended_default_noise_source_role = noise_strategy[
        "recommended_default_noise_source_role"
    ]
    bridge_status = bridge_policy["recommended_status"]
    continue_to_next_stage = bool(
        bridge_policy["continue_to_higher_fidelity_scientific_pilot"]
    )
    blockers = list(bridge_policy["blockers"])
    if not continue_to_next_stage:
        blockers.append("bridge_policy_gate_not_satisfied")

    rows = [
        {
            "category": "output_stability",
            "object_name": "overall_recommended_output_stability_strategy",
            "recommended_status": recommended_output_stability_strategy,
            "notes": "Selected from the controlled Stage 1E stability comparison.",
        },
        {
            "category": "noise_policy",
            "object_name": "recommended_default_noise_source_role",
            "recommended_status": recommended_default_noise_source_role,
            "notes": "Derived from cross-preset raw-source vs contracted-source noise review.",
        },
        {
            "category": "bridge_policy",
            "object_name": "bridge_status",
            "recommended_status": bridge_status,
            "notes": "Policy gate for any later restricted scientific pilot.",
        },
        {
            "category": "overall",
            "object_name": "stage1e_overall",
            "recommended_status": "restricted_phase_only",
            "notes": "Stage 1E remains a restricted protocol-hardening phase.",
        },
    ]

    payload = {
        "review_kind": "stage1e_review_summary",
        "recommended_output_stability_strategy": recommended_output_stability_strategy,
        "recommended_default_noise_source_role": recommended_default_noise_source_role,
        "bridge_status": bridge_status,
        "continue_to_next_stage": continue_to_next_stage,
        "next_stage_name_if_any": (
            "later_constrained_scientific_pilot" if continue_to_next_stage else None
        ),
        "blockers": blockers,
        "rows": rows,
        "notes": [
            "Stage 1E identifies the best current working policy under controlled normalized-mode comparisons.",
            "Bridge remains a gating policy, not a production approval path.",
        ],
    }
    json_path = save_json(payload, outdir / "stage1e_review_summary.json")
    csv_path = _write_csv(rows, outdir / "stage1e_review_summary.csv")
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
