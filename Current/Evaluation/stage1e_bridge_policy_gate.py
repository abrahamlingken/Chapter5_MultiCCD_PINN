"""Convert the bridge risk probe into an explicit Stage 1E policy gate."""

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


def _write_csv(row: dict[str, object], out_path: Path) -> Path:
    fieldnames = list(row.keys())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate the Stage 1E bridge policy gate."
    )
    parser.add_argument("--bridge-dir", default=str(DEFAULT_BRIDGE_DIR))
    parser.add_argument(
        "--outdir",
        default=str(get_artifacts_dir() / "CCD_Synthetic" / "stage1e_bridge_policy"),
    )
    return parser


def run_bridge_policy_gate(args: argparse.Namespace) -> dict[str, object]:
    bridge_dir = Path(args.bridge_dir)
    outdir = ensure_dir(Path(args.outdir))

    metadata = load_json(bridge_dir / "metadata.json")
    active = np.load(bridge_dir / "I_exa.npy")
    raw = np.load(bridge_dir / "I_exa_raw.npy")
    normalized_source = np.load(bridge_dir / "I_exa_normalized_source.npy")

    active_stats = compute_array_stats(active)
    scale_stats = compute_scale_ratio_summary(active, normalized_source)

    blockers: list[str] = []
    if scale_stats["scale_ratio_mean"] is not None and float(scale_stats["scale_ratio_mean"]) > 1000.0:
        blockers.append("extreme_scale_amplification")
    if bool(scale_stats["extreme_amplification_present"]):
        blockers.append("extreme_amplification_flag")
    if int(active_stats["count_above_1"]) == int(active.size):
        blockers.append("all_bridge_active_values_above_1")
    if int(active_stats["negative_prediction_count"]) > 0:
        blockers.append("negative_bridge_predictions")

    continue_to_higher_fidelity_scientific_pilot = len(blockers) == 0
    recommended_status = (
        "continue_restricted_scientific_bridge_pilot"
        if continue_to_higher_fidelity_scientific_pilot
        else "risk_probe_only_stop"
    )

    payload = {
        "evaluation_kind": "stage1e_bridge_policy_gate",
        "bridge_dataset_dir": _path_relative_to_project(bridge_dir),
        "source_intensity_array": metadata["source_intensity_array"],
        "selected_normalized_source_array": metadata["selected_normalized_source_array"],
        "scientific_bridge_source_array": metadata["scientific_bridge_source_array"],
        "bridge_active_scale_ratio_mean": scale_stats["scale_ratio_mean"],
        "bridge_active_scale_ratio_max": scale_stats["scale_ratio_max"],
        "extreme_amplification_present": scale_stats["extreme_amplification_present"],
        "all_bridge_active_values_above_1": int(active_stats["count_above_1"]) == int(active.size),
        "negative_prediction_count": active_stats["negative_prediction_count"],
        "count_above_1": active_stats["count_above_1"],
        "bridge_active_min": active_stats["min"],
        "bridge_active_max": active_stats["max"],
        "bridge_active_mean": active_stats["mean"],
        "recommended_status": recommended_status,
        "blockers": blockers,
        "continue_to_higher_fidelity_scientific_pilot": continue_to_higher_fidelity_scientific_pilot,
        "notes": [
            "Stage 1E keeps the bridge as a policy gate, not a scientific production pathway.",
            "The bridge is only allowed to continue if amplification and out-of-contract behavior are no longer extreme.",
        ],
    }
    json_path = save_json(payload, outdir / "bridge_policy_summary.json")
    csv_path = _write_csv(payload, outdir / "bridge_policy_summary.csv")
    return {
        "payload": payload,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }


def main() -> int:
    args = build_parser().parse_args()
    result = run_bridge_policy_gate(args)
    print(json.dumps(result["payload"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
