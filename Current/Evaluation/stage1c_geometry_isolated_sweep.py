"""Run the geometry-isolated restricted Stage 1D.A sweep."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Configs.camera_presets import CAMERA_PRESETS, get_camera_preset  # noqa: E402
    from Current.Evaluation.generate_ccd_synthetic_dataset import (  # noqa: E402
        DEFAULT_MODEL_RUN,
        generate_dataset,
    )
    from Current.Utils.io_formats import save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Configs.camera_presets import CAMERA_PRESETS, get_camera_preset  # noqa: E402
    from Current.Evaluation.generate_ccd_synthetic_dataset import (  # noqa: E402
        DEFAULT_MODEL_RUN,
        generate_dataset,
    )
    from Current.Utils.io_formats import save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402


GEOMETRY_ISOLATED_PRESETS = (
    "GI_LOW_INFO_4CAM_16x16",
    "GI_MID_INFO_8CAM_24x24",
    "GI_HIGH_INFO_12CAM_32x32",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a geometry-isolated restricted Stage 1D.A sweep."
    )
    parser.add_argument(
        "--presets",
        nargs="*",
        default=list(GEOMETRY_ISOLATED_PRESETS),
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
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--sweep-outdir", default=None)
    parser.add_argument("--noise-trial-preset", default="GI_LOW_INFO_4CAM_16x16")
    parser.add_argument("--noise-level", type=float, default=0.01)
    parser.add_argument("--noise-seed", type=int, default=321)
    parser.add_argument("--include-noise-trial", action="store_true")
    return parser


def _write_csv(rows: list[dict[str, object]], out_path: Path) -> Path:
    fieldnames = [
        "preset_name",
        "source_intensity_array",
        "information_tier",
        "geometry_family",
        "surface_coverage_policy",
        "dataset_dir",
        "contract_mode",
        "number_of_cameras",
        "resolution",
        "number_of_rays",
        "whether_noise_was_applied",
        "I_exa_mean",
        "I_exa_raw_mean",
        "I_exa_contracted_mean",
        "negative_prediction_count",
        "negative_prediction_fraction",
        "count_above_1",
        "fraction_above_1",
        "raw_count_above_1",
        "raw_fraction_above_1",
        "contracted_count_above_1",
        "contracted_fraction_above_1",
        "count_outside_contract_after_processing",
        "fraction_outside_contract_after_processing",
        "source_model_artifact",
        "source_model_artifact_type",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "preset_name": row["preset_name"],
                    "source_intensity_array": row["source_intensity_array"],
                    "information_tier": row["information_tier"],
                    "geometry_family": row["geometry_family"],
                    "surface_coverage_policy": row["surface_coverage_policy"],
                    "dataset_dir": row["dataset_dir"],
                    "contract_mode": row["contract_mode"],
                    "number_of_cameras": row["number_of_cameras"],
                    "resolution": "x".join(str(v) for v in row["resolution"]),
                    "number_of_rays": row["number_of_rays"],
                    "whether_noise_was_applied": row["whether_noise_was_applied"],
                    "I_exa_mean": row["I_exa_mean"],
                    "I_exa_raw_mean": row["I_exa_raw_mean"],
                    "I_exa_contracted_mean": row.get("I_exa_contracted_mean"),
                    "negative_prediction_count": row["negative_prediction_count"],
                    "negative_prediction_fraction": row["negative_prediction_fraction"],
                    "count_above_1": row["count_above_1"],
                    "fraction_above_1": row["fraction_above_1"],
                    "raw_count_above_1": row["raw_count_above_1"],
                    "raw_fraction_above_1": row["raw_fraction_above_1"],
                    "contracted_count_above_1": row.get("contracted_count_above_1"),
                    "contracted_fraction_above_1": row.get("contracted_fraction_above_1"),
                    "count_outside_contract_after_processing": row["count_outside_contract_after_processing"],
                    "fraction_outside_contract_after_processing": row["fraction_outside_contract_after_processing"],
                    "source_model_artifact": row["source_model_artifact"],
                    "source_model_artifact_type": row["source_model_artifact_type"],
                }
            )
    return out_path


def run_geometry_isolated_sweep(args: argparse.Namespace) -> dict[str, object]:
    output_root = (
        Path(args.output_root)
        if args.output_root is not None
        else get_artifacts_dir() / "CCD_Synthetic"
    )
    output_root = ensure_dir(output_root)
    sweep_outdir = (
        Path(args.sweep_outdir)
        if args.sweep_outdir is not None
        else output_root / "stage1d_a_sweep"
    )
    sweep_outdir = ensure_dir(sweep_outdir)

    rows: list[dict[str, object]] = []
    for preset_name in args.presets:
        preset = get_camera_preset(preset_name)
        dataset_args = argparse.Namespace(
            camera_preset=preset_name,
            case=args.case,
            model_path=args.model_path,
            model_load_preference=args.model_load_preference,
            output_mode="normalized_firstpass",
            contract_mode=args.contract_mode,
            source_intensity_array=args.source_intensity_array,
            outdir=str(output_root / args.case / preset_name),
            allow_firstpass_noise=False,
            noise_level=float(args.noise_level),
            sigma_percent=None,
            noise_seed=int(args.noise_seed),
        )
        result = generate_dataset(dataset_args)
        summary = dict(result["dataset_summary"])
        summary["stage_scope"] = preset.stage_scope
        rows.append(summary)

    noise_rows: list[dict[str, object]] = []
    if args.include_noise_trial:
        noise_args = argparse.Namespace(
            camera_preset=args.noise_trial_preset,
            case=args.case,
            model_path=args.model_path,
            model_load_preference=args.model_load_preference,
            output_mode="normalized_firstpass",
            contract_mode=args.contract_mode,
            source_intensity_array=args.source_intensity_array,
            outdir=str(output_root / args.case / f"{args.noise_trial_preset}_noise01"),
            allow_firstpass_noise=True,
            noise_level=float(args.noise_level),
            sigma_percent=None,
            noise_seed=int(args.noise_seed),
        )
        noise_result = generate_dataset(noise_args)
        noise_rows.append(dict(noise_result["dataset_summary"]))

    payload = {
        "sweep_kind": "stage1d_a_geometry_isolated_hardening_sweep",
        "case_name": args.case,
        "included_presets": list(args.presets),
        "known_camera_presets": sorted(CAMERA_PRESETS),
        "contract_mode": args.contract_mode,
        "source_intensity_array": args.source_intensity_array,
        "noise_trial_included": bool(args.include_noise_trial),
        "noise_level": float(args.noise_level) if args.include_noise_trial else None,
        "geometry_policy": "fixed_equatorial_ring_side_coverage",
        "rows": rows,
        "noise_rows": noise_rows,
        "notes": [
            "This sweep isolates information density from top/bottom-view coverage changes.",
            "It is still a restricted Stage 1D.A study, not a thesis-grade sensitivity conclusion.",
            "The organization remains matrix-inspired and row-major rather than an explicit full response matrix.",
        ],
    }
    json_path = save_json(payload, sweep_outdir / "sweep_summary.json")
    csv_path = _write_csv(rows, sweep_outdir / "sweep_summary.csv")
    return {
        "payload": payload,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }


def main() -> int:
    args = build_parser().parse_args()
    result = run_geometry_isolated_sweep(args)
    print(json.dumps(result["payload"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
