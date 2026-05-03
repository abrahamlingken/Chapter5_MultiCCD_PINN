"""Run controlled Stage 1E output-stability strategy experiments."""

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
    from Current.Configs.output_stability_presets import (  # noqa: E402
        OUTPUT_STABILITY_STRATEGY_NAMES,
        get_output_stability_preset,
    )
    from Current.Evaluation.generate_ccd_synthetic_dataset import (  # noqa: E402
        DEFAULT_MODEL_RUN,
        generate_dataset,
    )
    from Current.Observation.value_contracts import (  # noqa: E402
        compute_array_stats,
        compute_pairwise_change_stats,
    )
    from Current.Utils.io_formats import load_json, save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Configs.output_stability_presets import (  # noqa: E402
        OUTPUT_STABILITY_STRATEGY_NAMES,
        get_output_stability_preset,
    )
    from Current.Evaluation.generate_ccd_synthetic_dataset import (  # noqa: E402
        DEFAULT_MODEL_RUN,
        generate_dataset,
    )
    from Current.Observation.value_contracts import (  # noqa: E402
        compute_array_stats,
        compute_pairwise_change_stats,
    )
    from Current.Utils.io_formats import load_json, save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402


DEFAULT_PRESETS = (
    "GI_LOW_INFO_4CAM_16x16",
    "GI_MID_INFO_8CAM_24x24",
)
DEFAULT_STRATEGIES = (
    "raw_only_baseline",
    "current_contracted_policy",
    "sigmoid_export_candidate",
)


def _path_relative_to_project(path_like) -> str:
    path = Path(path_like).resolve()
    try:
        return path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _dataset_namespace(
    *,
    preset_name: str,
    case_name: str,
    model_path: str,
    model_load_preference: str,
    output_stability_strategy: str,
    outdir: Path,
) -> argparse.Namespace:
    return argparse.Namespace(
        camera_preset=preset_name,
        case=case_name,
        model_path=model_path,
        model_load_preference=model_load_preference,
        output_mode="normalized_firstpass",
        contract_mode="report_only",
        source_intensity_array="auto",
        output_stability_strategy=output_stability_strategy,
        noise_source_array="contracted",
        outdir=str(outdir),
        allow_firstpass_noise=False,
        noise_level=0.01,
        sigma_percent=None,
        noise_seed=321,
    )


def _load_array(path: Path) -> np.ndarray:
    return np.load(path)


def _write_csv(rows: list[dict[str, object]], out_path: Path) -> Path:
    fieldnames = [
        "preset_name",
        "strategy_name",
        "dataset_dir",
        "active_array_role",
        "min",
        "max",
        "mean",
        "negative_prediction_count",
        "negative_prediction_fraction",
        "count_above_1",
        "fraction_above_1",
        "mean_abs_diff_vs_raw",
        "max_abs_diff_vs_raw",
        "relative_l2_vs_raw",
        "fraction_changed_vs_raw",
        "number_of_modified_points",
        "contract_mode",
        "whether_active_array_differs_from_raw",
        "notes",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return out_path


def _select_recommended_strategy(rows: list[dict[str, object]]) -> dict[str, object]:
    def ranking_key(row: dict[str, object]) -> tuple[object, ...]:
        return (
            int(row["negative_prediction_count"]),
            int(row["count_above_1"]),
            float(row["mean_abs_diff_vs_raw"]),
            float(row["fraction_changed_vs_raw"]),
        )

    recommended = min(rows, key=ranking_key)
    return {
        "preset_name": recommended["preset_name"],
        "recommended_output_stability_strategy": recommended["strategy_name"],
        "recommended_active_array_role": recommended["active_array_role"],
        "recommended_dataset_dir": recommended["dataset_dir"],
        "recommended_notes": (
            "Selected by minimizing overshoot first, then change magnitude versus raw."
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run controlled Stage 1E output-stability strategy experiments."
    )
    parser.add_argument("--presets", nargs="+", default=list(DEFAULT_PRESETS))
    parser.add_argument("--case", default="TH_A_PureAbsorption")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_RUN))
    parser.add_argument(
        "--model-load-preference",
        choices=("state_dict", "full_module"),
        default="state_dict",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=list(DEFAULT_STRATEGIES),
        choices=OUTPUT_STABILITY_STRATEGY_NAMES,
    )
    parser.add_argument(
        "--dataset-root",
        default=str(get_artifacts_dir() / "CCD_Synthetic" / "stage1e_output_stability"),
    )
    parser.add_argument(
        "--outdir",
        default=str(get_artifacts_dir() / "CCD_Synthetic" / "stage1e_output_stability"),
    )
    return parser


def run_output_stability_experiments(args: argparse.Namespace) -> dict[str, object]:
    dataset_root = ensure_dir(Path(args.dataset_root))
    outdir = ensure_dir(Path(args.outdir))

    rows: list[dict[str, object]] = []
    per_preset: list[dict[str, object]] = []

    for preset_name in args.presets:
        preset_rows: list[dict[str, object]] = []
        for strategy_name in args.strategies:
            strategy = get_output_stability_preset(strategy_name)
            dataset_dir = dataset_root / str(preset_name) / strategy_name
            generate_dataset(
                _dataset_namespace(
                    preset_name=str(preset_name),
                    case_name=args.case,
                    model_path=args.model_path,
                    model_load_preference=args.model_load_preference,
                    output_stability_strategy=strategy_name,
                    outdir=dataset_dir,
                )
            )

            metadata = load_json(dataset_dir / "metadata.json")
            dataset_summary = load_json(dataset_dir / "dataset_summary.json")
            active_array = _load_array(dataset_dir / "I_exa.npy")
            raw_array = _load_array(dataset_dir / "I_exa_raw.npy")
            active_stats = compute_array_stats(active_array)
            active_vs_raw = compute_pairwise_change_stats(active_array, raw_array)

            row = {
                "preset_name": str(preset_name),
                "strategy_name": strategy_name,
                "dataset_dir": _path_relative_to_project(dataset_dir),
                "active_array_role": str(metadata["active_array_role"]),
                "min": active_stats["min"],
                "max": active_stats["max"],
                "mean": active_stats["mean"],
                "negative_prediction_count": active_stats["negative_prediction_count"],
                "negative_prediction_fraction": active_stats["negative_prediction_fraction"],
                "count_above_1": active_stats["count_above_1"],
                "fraction_above_1": active_stats["fraction_above_1"],
                "mean_abs_diff_vs_raw": active_vs_raw["mean_abs_diff"],
                "max_abs_diff_vs_raw": active_vs_raw["max_abs_diff"],
                "relative_l2_vs_raw": active_vs_raw["relative_l2"],
                "fraction_changed_vs_raw": active_vs_raw["fraction_changed"],
                "number_of_modified_points": active_vs_raw["number_of_changed_points"],
                "contract_mode": str(metadata["contract_mode"]),
                "whether_active_array_differs_from_raw": bool(
                    metadata["whether_active_array_differs_from_raw"]
                ),
                "notes": strategy.notes,
            }
            rows.append(row)
            preset_rows.append(row)

            dataset_summary["stage1e_active_vs_raw"] = active_vs_raw
            dataset_summary["stage1e_output_stability_strategy_notes"] = strategy.notes
            save_json(dataset_summary, dataset_dir / "dataset_summary.json")

        per_preset.append(_select_recommended_strategy(preset_rows))

    recommended_counts: dict[str, int] = {}
    for item in per_preset:
        strategy_name = str(item["recommended_output_stability_strategy"])
        recommended_counts[strategy_name] = recommended_counts.get(strategy_name, 0) + 1
    overall_recommended_strategy = max(
        recommended_counts.items(),
        key=lambda pair: (pair[1], -list(recommended_counts.keys()).index(pair[0])),
    )[0]

    payload = {
        "evaluation_kind": "stage1e_output_stability_experiments",
        "presets": list(args.presets),
        "strategies": list(args.strategies),
        "rows": rows,
        "per_preset_recommendations": per_preset,
        "overall_recommended_output_stability_strategy": overall_recommended_strategy,
        "notes": [
            "Stage 1E keeps the preset, case, model, and observation geometry fixed while changing only the output-stability strategy.",
            "The extra candidate is a bounded sigmoid export transform applied at dataset-export stage. It is a protocol-level candidate, not a model retraining result.",
        ],
    }
    json_path = save_json(payload, outdir / "output_stability_summary.json")
    csv_path = _write_csv(rows, outdir / "output_stability_summary.csv")
    return {
        "payload": payload,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }


def main() -> int:
    args = build_parser().parse_args()
    result = run_output_stability_experiments(args)
    print(json.dumps(result["payload"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
