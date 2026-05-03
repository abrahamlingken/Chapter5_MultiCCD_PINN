"""Run the Stage 1D.D cross-preset noise-policy sweep."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Evaluation.generate_ccd_synthetic_dataset import (  # noqa: E402
        DEFAULT_FIRSTPASS_NOISE_SOURCE_ROLE,
        DEFAULT_MODEL_RUN,
    )
    from Current.Evaluation.stage1d_c_noise_source_sensitivity import (  # noqa: E402
        run_noise_source_sensitivity,
    )
    from Current.Utils.io_formats import save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Evaluation.generate_ccd_synthetic_dataset import (  # noqa: E402
        DEFAULT_FIRSTPASS_NOISE_SOURCE_ROLE,
        DEFAULT_MODEL_RUN,
    )
    from Current.Evaluation.stage1d_c_noise_source_sensitivity import (  # noqa: E402
        run_noise_source_sensitivity,
    )
    from Current.Utils.io_formats import save_json  # noqa: E402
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


def _write_csv(rows: list[dict[str, object]], out_path: Path) -> Path:
    fieldnames = [
        "preset_name",
        "dataset_dir",
        "value_role",
        "source_array_role_for_noise",
        "noise_level",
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
        "mean_abs_diff_vs_source",
        "max_abs_diff_vs_source",
        "relative_l2_vs_source",
        "fraction_changed",
        "number_of_changed_points",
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
        description="Run the Stage 1D.D cross-preset first-pass noise-policy sweep."
    )
    parser.add_argument(
        "--presets",
        nargs="+",
        default=list(DEFAULT_PRESETS),
        help="GI preset names to include in the noise-policy sweep.",
    )
    parser.add_argument("--case", default="TH_A_PureAbsorption")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_RUN))
    parser.add_argument(
        "--model-load-preference",
        choices=("state_dict", "full_module"),
        default="state_dict",
    )
    parser.add_argument(
        "--contract-mode",
        choices=("raw", "report_only", "clip_01_firstpass"),
        default="clip_01_firstpass",
    )
    parser.add_argument(
        "--source-intensity-array",
        choices=("auto", "raw", "contracted"),
        default="auto",
    )
    parser.add_argument("--noise-level", type=float, default=0.01)
    parser.add_argument("--noise-seed", type=int, default=321)
    parser.add_argument(
        "--dataset-root",
        default=None,
        help="Optional override for the case artifact root used to place base and noise branch datasets.",
    )
    parser.add_argument(
        "--outdir",
        default=str(
            get_artifacts_dir()
            / "CCD_Synthetic"
            / "stage1d_d_noise_policy_sweep"
        ),
    )
    return parser


def _build_namespace(
    *,
    preset_name: str,
    case_name: str,
    model_path: str,
    model_load_preference: str,
    contract_mode: str,
    source_intensity_array: str,
    noise_level: float,
    noise_seed: int,
    outdir: Path,
    dataset_root: Path | None,
) -> argparse.Namespace:
    case_root = (
        dataset_root
        if dataset_root is not None
        else get_artifacts_dir() / "CCD_Synthetic" / case_name
    )
    return argparse.Namespace(
        camera_preset=preset_name,
        case=case_name,
        model_path=model_path,
        model_load_preference=model_load_preference,
        contract_mode=contract_mode,
        source_intensity_array=source_intensity_array,
        noise_level=float(noise_level),
        noise_seed=int(noise_seed),
        base_dataset_dir=str(case_root / preset_name),
        contracted_noise_dir=str(case_root / f"{preset_name}_noise01_from_contracted"),
        raw_noise_dir=str(case_root / f"{preset_name}_noise01_from_raw"),
        outdir=str(outdir / preset_name),
    )


def run_noise_policy_sweep(args: argparse.Namespace) -> dict[str, object]:
    outdir = ensure_dir(Path(args.outdir))
    rows: list[dict[str, object]] = []
    per_preset: list[dict[str, object]] = []

    overall_recommended_role = DEFAULT_FIRSTPASS_NOISE_SOURCE_ROLE
    contracted_win_all = True

    for preset_name in args.presets:
        result = run_noise_source_sensitivity(
            _build_namespace(
                preset_name=str(preset_name),
                case_name=args.case,
                model_path=args.model_path,
                model_load_preference=args.model_load_preference,
                contract_mode=args.contract_mode,
                source_intensity_array=args.source_intensity_array,
                noise_level=args.noise_level,
                noise_seed=args.noise_seed,
                outdir=outdir,
                dataset_root=(
                    Path(args.dataset_root) if args.dataset_root is not None else None
                ),
            )
        )
        payload = result["payload"]
        preset_rows = [
            row
            for row in payload["rows"]
            if row["value_role"] in {"noise_from_raw", "noise_from_contracted"}
        ]
        for row in preset_rows:
            rows.append(
                {
                    "preset_name": row["preset_name"],
                    "dataset_dir": row["dataset_dir"],
                    "value_role": row["value_role"],
                    "source_array_role_for_noise": row["source_array_role"],
                    "noise_level": row["noise_level"],
                    "number_of_rays": row["number_of_rays"],
                    "number_of_cameras": row["number_of_cameras"],
                    "resolution": row["resolution"],
                    "min": row["min"],
                    "max": row["max"],
                    "mean": row["mean"],
                    "negative_prediction_count": row["negative_prediction_count"],
                    "negative_prediction_fraction": row["negative_prediction_fraction"],
                    "count_above_1": row["count_above_1"],
                    "fraction_above_1": row["fraction_above_1"],
                    "mean_abs_diff_vs_source": row["mean_abs_diff_vs_source"],
                    "max_abs_diff_vs_source": row["max_abs_diff_vs_source"],
                    "relative_l2_vs_source": row["relative_l2_vs_source"],
                    "fraction_changed": row["fraction_changed"],
                    "number_of_changed_points": row["number_of_changed_points"],
                }
            )

        preset_summary = {
            "preset_name": str(preset_name),
            "summary_dir": _path_relative_to_project(Path(result["json_path"]).parent),
            "contracted_source_reduces_above_1_after_noise": payload["comparisons"][
                "contracted_source_reduces_above_1_after_noise"
            ],
            "contracted_source_increases_mean_abs_diff_vs_source": payload["comparisons"][
                "contracted_source_increases_mean_abs_diff_vs_source"
            ],
            "delta_count_above_1_raw_minus_contracted": payload["comparisons"][
                "delta_count_above_1_raw_minus_contracted"
            ],
            "delta_fraction_above_1_raw_minus_contracted": payload["comparisons"][
                "delta_fraction_above_1_raw_minus_contracted"
            ],
            "delta_mean_abs_diff_vs_source_contracted_minus_raw": payload["comparisons"][
                "delta_mean_abs_diff_vs_source_contracted_minus_raw"
            ],
            "delta_relative_l2_vs_source_contracted_minus_raw": payload["comparisons"][
                "delta_relative_l2_vs_source_contracted_minus_raw"
            ],
            "recommended_noise_source_role": payload["default_recommended_noise_source_role"],
        }
        per_preset.append(preset_summary)
        if payload["default_recommended_noise_source_role"] != DEFAULT_FIRSTPASS_NOISE_SOURCE_ROLE:
            overall_recommended_role = payload["default_recommended_noise_source_role"]
        contracted_win_all &= bool(
            payload["comparisons"]["contracted_source_reduces_above_1_after_noise"]
        )

    payload = {
        "evaluation_kind": "stage1d_d_noise_policy_sweep",
        "presets": list(args.presets),
        "noise_level": float(args.noise_level),
        "noise_seed": int(args.noise_seed),
        "rows": rows,
        "per_preset": per_preset,
        "contracted_source_reduces_above_1_after_noise_on_all_presets": contracted_win_all,
        "default_recommended_noise_source_role": overall_recommended_role,
        "default_noise_source_role_frozen": overall_recommended_role
        == DEFAULT_FIRSTPASS_NOISE_SOURCE_ROLE,
        "notes": [
            "Stage 1D.D expands the Stage 1D.C noise-source sensitivity study from GI_LOW to at least one higher information preset.",
            "The goal is to decide whether the first-pass default noise source role can be frozen across more than one geometry-isolated preset.",
            "This remains a first-pass perturbation study, not thesis-grade CCD measurement emulation.",
        ],
    }
    json_path = save_json(payload, outdir / "noise_policy_summary.json")
    csv_path = _write_csv(rows, outdir / "noise_policy_summary.csv")
    return {
        "payload": payload,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }


def main() -> int:
    args = build_parser().parse_args()
    result = run_noise_policy_sweep(args)
    print(json.dumps(result["payload"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
