"""Evaluate Stage 1D.C scientific-bridge guardrails."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Observation.value_contracts import (  # noqa: E402
        compute_array_stats,
        compute_pairwise_change_stats,
        compute_scale_ratio_summary,
    )
    from Current.Utils.io_formats import load_json, save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Observation.value_contracts import (  # noqa: E402
        compute_array_stats,
        compute_pairwise_change_stats,
        compute_scale_ratio_summary,
    )
    from Current.Utils.io_formats import load_json, save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402


DEFAULT_BRIDGE_DIR = (
    PROJECT_ROOT
    / "Artifacts"
    / "CCD_Synthetic"
    / "TH_A_PureAbsorption"
    / "GI_BRIDGE_PILOT_2CAM_8x8_scientific"
)


def _path_relative_to_project(path_like) -> str:
    path = Path(path_like).resolve()
    try:
        return path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _stats_fields(stats: dict[str, float | int]) -> dict[str, object]:
    return {
        "min": stats["min"],
        "max": stats["max"],
        "mean": stats["mean"],
        "negative_prediction_count": stats["negative_prediction_count"],
        "negative_prediction_fraction": stats["negative_prediction_fraction"],
        "count_above_1": stats["count_above_1"],
        "fraction_above_1": stats["fraction_above_1"],
    }


def _comparison_fields(stats: dict[str, object] | None) -> dict[str, object]:
    if stats is None:
        return {
            "mean_abs_diff": None,
            "max_abs_diff": None,
            "relative_l2": None,
            "fraction_changed": None,
            "number_of_changed_points": None,
        }
    return {
        "mean_abs_diff": stats["mean_abs_diff"],
        "max_abs_diff": stats["max_abs_diff"],
        "relative_l2": stats["relative_l2"],
        "fraction_changed": stats["fraction_changed"],
        "number_of_changed_points": stats["number_of_changed_points"],
    }


def _scale_fields(stats: dict[str, object] | None) -> dict[str, object]:
    if stats is None:
        return {
            "scale_ratio_min": None,
            "scale_ratio_max": None,
            "scale_ratio_mean": None,
            "scale_ratio_median": None,
            "scale_ratio_finite_fraction": None,
            "scale_ratio_finite_count": None,
            "extreme_amplification_threshold": None,
            "extreme_amplification_present": None,
        }
    return {
        "scale_ratio_min": stats["scale_ratio_min"],
        "scale_ratio_max": stats["scale_ratio_max"],
        "scale_ratio_mean": stats["scale_ratio_mean"],
        "scale_ratio_median": stats["scale_ratio_median"],
        "scale_ratio_finite_fraction": stats["scale_ratio_finite_fraction"],
        "scale_ratio_finite_count": stats["scale_ratio_finite_count"],
        "extreme_amplification_threshold": stats["extreme_amplification_threshold"],
        "extreme_amplification_present": stats["extreme_amplification_present"],
    }


def _row(
    *,
    dataset_dir: Path,
    metadata: dict[str, object],
    value_role: str,
    source_array_role: str,
    values,
    comparison: dict[str, object] | None = None,
    scale_ratio: dict[str, object] | None = None,
) -> dict[str, object]:
    stats = compute_array_stats(values)
    row = {
        "dataset_dir": _path_relative_to_project(dataset_dir),
        "preset_name": metadata["preset_name"],
        "value_role": value_role,
        "source_array_role": source_array_role,
        "contract_mode": metadata["contract_mode"],
        "number_of_rays": metadata["number_of_rays"],
        "number_of_cameras": metadata["number_of_cameras"],
        "resolution": metadata["resolution"],
    }
    row.update(_stats_fields(stats))
    row.update(_comparison_fields(comparison))
    row.update(_scale_fields(scale_ratio))
    return row


def _write_csv(rows: list[dict[str, object]], out_path: Path) -> Path:
    fieldnames = [
        "dataset_dir",
        "preset_name",
        "value_role",
        "source_array_role",
        "contract_mode",
        "number_of_rays",
        "number_of_cameras",
        "resolution",
        "min",
        "max",
        "mean",
        "negative_prediction_count",
        "negative_prediction_fraction",
        "count_above_1",
        "fraction_above_1",
        "mean_abs_diff",
        "max_abs_diff",
        "relative_l2",
        "fraction_changed",
        "number_of_changed_points",
        "scale_ratio_min",
        "scale_ratio_max",
        "scale_ratio_mean",
        "scale_ratio_median",
        "scale_ratio_finite_fraction",
        "scale_ratio_finite_count",
        "extreme_amplification_threshold",
        "extreme_amplification_present",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            if isinstance(csv_row.get("resolution"), list):
                csv_row["resolution"] = "x".join(str(v) for v in csv_row["resolution"])
            writer.writerow(csv_row)
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Stage 1D.C scientific-bridge guardrail evaluation."
    )
    parser.add_argument("--bridge-dir", default=str(DEFAULT_BRIDGE_DIR))
    parser.add_argument(
        "--outdir",
        default=str(
            get_artifacts_dir() / "CCD_Synthetic" / "stage1d_c_bridge_guardrail"
        ),
    )
    return parser


def run_bridge_guardrail(args: argparse.Namespace) -> dict[str, object]:
    bridge_dir = Path(args.bridge_dir)
    outdir = ensure_dir(Path(args.outdir))

    metadata = load_json(bridge_dir / "metadata.json")
    raw = np.load(bridge_dir / "I_exa_raw.npy")
    normalized_source = np.load(bridge_dir / "I_exa_normalized_source.npy")
    active = np.load(bridge_dir / "I_exa.npy")

    active_vs_raw = compute_pairwise_change_stats(active, raw)
    active_vs_normalized_source = compute_pairwise_change_stats(active, normalized_source)
    active_vs_raw_scale = compute_scale_ratio_summary(active, raw)
    active_vs_normalized_scale = compute_scale_ratio_summary(active, normalized_source)

    rows = [
        _row(
            dataset_dir=bridge_dir,
            metadata=metadata,
            value_role="bridge_raw",
            source_array_role="raw",
            values=raw,
        ),
        _row(
            dataset_dir=bridge_dir,
            metadata=metadata,
            value_role="bridge_normalized_source",
            source_array_role=str(metadata["scientific_bridge_source_array"]),
            values=normalized_source,
        ),
        _row(
            dataset_dir=bridge_dir,
            metadata=metadata,
            value_role="bridge_active",
            source_array_role="scientific_bridge",
            values=active,
            comparison=active_vs_normalized_source,
            scale_ratio=active_vs_normalized_scale,
        ),
    ]

    active_stats = compute_array_stats(active)
    extreme_amplification_present = bool(
        active_vs_normalized_scale["extreme_amplification_present"]
    )
    all_active_values_above_one = bool(active_stats["count_above_1"] == active.size)
    recommended_status = (
        "risk_probe_only"
        if extreme_amplification_present or all_active_values_above_one
        else "candidate_for_higher_fidelity_bridge_pilot"
    )
    blockers: list[str] = []
    if extreme_amplification_present:
        blockers.append("extreme_scale_amplification")
    if all_active_values_above_one:
        blockers.append("all_bridge_active_values_exceed_normalized_contract")
    if active_stats["negative_prediction_count"] > 0:
        blockers.append("negative_bridge_active_values_present")

    payload = {
        "evaluation_kind": "stage1d_c_bridge_guardrail",
        "bridge_dataset_dir": _path_relative_to_project(bridge_dir),
        "rows": rows,
        "comparisons": {
            "bridge_active_vs_raw": active_vs_raw,
            "bridge_active_vs_normalized_source": active_vs_normalized_source,
            "bridge_active_vs_raw_scale_ratio_summary": active_vs_raw_scale,
            "bridge_active_vs_normalized_source_scale_ratio_summary": active_vs_normalized_scale,
        },
        "bridge_guardrail": {
            "selected_normalized_source_array": metadata["selected_normalized_source_array"],
            "scientific_bridge_source_array": metadata["scientific_bridge_source_array"],
            "bridge_active_scale_ratio_mean": active_vs_normalized_scale["scale_ratio_mean"],
            "bridge_active_scale_ratio_max": active_vs_normalized_scale["scale_ratio_max"],
            "bridge_active_extreme_amplification_present": active_vs_normalized_scale[
                "extreme_amplification_present"
            ],
            "bridge_active_negative_prediction_count": active_stats[
                "negative_prediction_count"
            ],
            "bridge_active_count_above_1": active_stats["count_above_1"],
            "all_bridge_active_values_above_1": all_active_values_above_one,
            "recommended_status": recommended_status,
            "primary_blockers": blockers,
        },
        "notes": [
            "The bridge pilot is still treated as a risk probe, not a scientific production dataset.",
            "Guardrails are computed against both the raw normalized source and the selected normalized source companion.",
            "The current aim is to quantify amplification risk, not to certify scientific-mode readiness.",
        ],
    }
    json_path = save_json(payload, outdir / "bridge_guardrail_summary.json")
    csv_path = _write_csv(rows, outdir / "bridge_guardrail_summary.csv")
    return {
        "payload": payload,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }


def main() -> int:
    args = build_parser().parse_args()
    result = run_bridge_guardrail(args)
    print(json.dumps(result["payload"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
