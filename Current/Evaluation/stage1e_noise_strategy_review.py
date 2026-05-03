"""Review noise behavior under the Stage 1E working output strategies."""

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
    from Current.Evaluation.generate_ccd_synthetic_dataset import (  # noqa: E402
        DEFAULT_FIRSTPASS_NOISE_SOURCE_ROLE,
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
    from Current.Evaluation.generate_ccd_synthetic_dataset import (  # noqa: E402
        DEFAULT_FIRSTPASS_NOISE_SOURCE_ROLE,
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
    strategy_name: str,
    noise_source_array: str,
    noise_level: float,
    noise_seed: int,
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
        output_stability_strategy=strategy_name,
        noise_source_array=noise_source_array,
        outdir=str(outdir),
        allow_firstpass_noise=True,
        noise_level=float(noise_level),
        sigma_percent=None,
        noise_seed=int(noise_seed),
    )


def _load_array(path: Path) -> np.ndarray:
    return np.load(path)


def _write_csv(rows: list[dict[str, object]], out_path: Path) -> Path:
    fieldnames = [
        "preset_name",
        "dataset_dir",
        "output_stability_strategy",
        "active_array_role",
        "source_array_role_for_noise",
        "noise_level",
        "min",
        "max",
        "mean",
        "negative_prediction_count",
        "negative_prediction_fraction",
        "count_above_1",
        "fraction_above_1",
        "mean_abs_diff_vs_source",
        "max_abs_diff_vs_source",
        "relative_l2_vs_source",
        "fraction_changed",
        "number_of_changed_points",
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
    parser = argparse.ArgumentParser(
        description="Compare Stage 1E noise behavior under raw-source and contracted-source working strategies."
    )
    parser.add_argument("--presets", nargs="+", default=list(DEFAULT_PRESETS))
    parser.add_argument("--case", default="TH_A_PureAbsorption")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_RUN))
    parser.add_argument(
        "--model-load-preference",
        choices=("state_dict", "full_module"),
        default="state_dict",
    )
    parser.add_argument("--noise-level", type=float, default=0.01)
    parser.add_argument("--noise-seed", type=int, default=321)
    parser.add_argument(
        "--dataset-root",
        default=str(get_artifacts_dir() / "CCD_Synthetic" / "TH_A_PureAbsorption"),
    )
    parser.add_argument(
        "--outdir",
        default=str(get_artifacts_dir() / "CCD_Synthetic" / "stage1e_noise_strategy_review"),
    )
    return parser


def run_noise_strategy_review(args: argparse.Namespace) -> dict[str, object]:
    dataset_root = ensure_dir(Path(args.dataset_root))
    outdir = ensure_dir(Path(args.outdir))

    rows: list[dict[str, object]] = []
    per_preset: list[dict[str, object]] = []

    for preset_name in args.presets:
        preset_rows: list[dict[str, object]] = []
        for strategy_name, noise_source_role, suffix in (
            ("raw_only_baseline", "raw", "from_raw"),
            ("current_contracted_policy", "contracted", "from_contracted"),
        ):
            dataset_dir = dataset_root / f"{preset_name}_noise01_stage1e_{suffix}"
            generate_dataset(
                _dataset_namespace(
                    preset_name=str(preset_name),
                    case_name=args.case,
                    model_path=args.model_path,
                    model_load_preference=args.model_load_preference,
                    strategy_name=strategy_name,
                    noise_source_array=noise_source_role,
                    noise_level=args.noise_level,
                    noise_seed=args.noise_seed,
                    outdir=dataset_dir,
                )
            )
            metadata = load_json(dataset_dir / "metadata.json")
            summary = load_json(dataset_dir / "dataset_summary.json")
            noise = _load_array(dataset_dir / "I_mea_firstpass.npy")
            if noise_source_role == "raw":
                source = _load_array(dataset_dir / "I_exa_raw.npy")
            else:
                source = _load_array(dataset_dir / "I_exa_contracted.npy")
            stats = compute_array_stats(noise)
            diff = compute_pairwise_change_stats(noise, source)
            row = {
                "preset_name": str(preset_name),
                "dataset_dir": _path_relative_to_project(dataset_dir),
                "output_stability_strategy": strategy_name,
                "active_array_role": metadata["active_array_role"],
                "source_array_role_for_noise": noise_source_role,
                "noise_level": float(args.noise_level),
                "min": stats["min"],
                "max": stats["max"],
                "mean": stats["mean"],
                "negative_prediction_count": stats["negative_prediction_count"],
                "negative_prediction_fraction": stats["negative_prediction_fraction"],
                "count_above_1": stats["count_above_1"],
                "fraction_above_1": stats["fraction_above_1"],
                "mean_abs_diff_vs_source": diff["mean_abs_diff"],
                "max_abs_diff_vs_source": diff["max_abs_diff"],
                "relative_l2_vs_source": diff["relative_l2"],
                "fraction_changed": diff["fraction_changed"],
                "number_of_changed_points": diff["number_of_changed_points"],
                "notes": summary.get("notes", []),
            }
            rows.append(row)
            preset_rows.append(row)

        raw_row = next(row for row in preset_rows if row["source_array_role_for_noise"] == "raw")
        contracted_row = next(
            row for row in preset_rows if row["source_array_role_for_noise"] == "contracted"
        )
        per_preset.append(
            {
                "preset_name": str(preset_name),
                "contracted_source_reduces_above_1_after_noise": contracted_row["count_above_1"]
                < raw_row["count_above_1"],
                "delta_count_above_1_raw_minus_contracted": int(
                    raw_row["count_above_1"] - contracted_row["count_above_1"]
                ),
                "delta_fraction_above_1_raw_minus_contracted": float(
                    raw_row["fraction_above_1"] - contracted_row["fraction_above_1"]
                ),
                "delta_mean_abs_diff_vs_source_contracted_minus_raw": float(
                    contracted_row["mean_abs_diff_vs_source"] - raw_row["mean_abs_diff_vs_source"]
                ),
                "recommended_noise_source_role": (
                    "contracted"
                    if contracted_row["count_above_1"] < raw_row["count_above_1"]
                    and contracted_row["mean_abs_diff_vs_source"]
                    <= raw_row["mean_abs_diff_vs_source"] * 1.05
                    else "raw"
                ),
            }
        )

    default_role = (
        DEFAULT_FIRSTPASS_NOISE_SOURCE_ROLE
        if all(item["recommended_noise_source_role"] == DEFAULT_FIRSTPASS_NOISE_SOURCE_ROLE for item in per_preset)
        else "mixed"
    )
    payload = {
        "evaluation_kind": "stage1e_noise_strategy_review",
        "presets": list(args.presets),
        "noise_level": float(args.noise_level),
        "noise_seed": int(args.noise_seed),
        "rows": rows,
        "per_preset": per_preset,
        "recommended_default_noise_source_role": default_role,
        "notes": [
            "Stage 1E re-checks the raw-source vs contracted-source noise comparison in the context of explicit output-stability strategies.",
            "Only the source array role for noise and the matching strategy are changed; the preset, model, and noise seed stay fixed.",
        ],
    }
    json_path = save_json(payload, outdir / "noise_strategy_summary.json")
    csv_path = _write_csv(rows, outdir / "noise_strategy_summary.csv")
    return {
        "payload": payload,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }


def main() -> int:
    args = build_parser().parse_args()
    result = run_noise_strategy_review(args)
    print(json.dumps(result["payload"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
