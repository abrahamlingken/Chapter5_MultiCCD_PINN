"""Run the Stage 2A.R forward-reference review across presets and references."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Evaluation.compare_pinn_vs_reference import compare_dataset_vs_reference  # noqa: E402
    from Current.Evaluation.cross_validate_forward_references import (  # noqa: E402
        cross_validate_forward_references,
    )
    from Current.Evaluation.generate_forward_reference_dataset import (  # noqa: E402
        generate_reference_dataset,
    )
    from Current.Utils.io_formats import save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Evaluation.compare_pinn_vs_reference import compare_dataset_vs_reference  # noqa: E402
    from Current.Evaluation.cross_validate_forward_references import (  # noqa: E402
        cross_validate_forward_references,
    )
    from Current.Evaluation.generate_forward_reference_dataset import (  # noqa: E402
        generate_reference_dataset,
    )
    from Current.Utils.io_formats import save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402


DEFAULT_PRESETS = [
    "GI_LOW_INFO_4CAM_16x16",
    "GI_MID_INFO_8CAM_24x24",
    "GI_HIGH_INFO_12CAM_32x32",
]
DEFAULT_REFERENCE_NAMES = [
    "REF_PURE_ABS_UNIT_CUBE_CONSTANT",
    "REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL",
]


def _path_relative_to_project(path_like) -> str:
    path = Path(path_like).resolve()
    try:
        return path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Stage 2A.R forward-reference review over multiple presets."
    )
    parser.add_argument("--case", default="TH_A_PureAbsorption")
    parser.add_argument("--presets", nargs="*", default=DEFAULT_PRESETS)
    parser.add_argument("--reference-names", nargs="*", default=DEFAULT_REFERENCE_NAMES)
    parser.add_argument("--radiance-mode", choices=("normalized", "scientific"), default="normalized")
    parser.add_argument("--num-steps", type=int, default=256)
    parser.add_argument("--allow-direction-mismatch", action="store_true")
    parser.add_argument("--direction-mismatch-atol", type=float, default=1.0e-8)
    parser.add_argument("--make-figures", action="store_true")
    return parser


def run_stage2a_r_reference_review(args: argparse.Namespace) -> dict[str, object]:
    case_name = str(args.case)
    presets = [str(preset) for preset in args.presets]
    reference_names = [str(name) for name in args.reference_names]
    case_reference_root = ensure_dir(get_artifacts_dir() / "Forward_Reference" / case_name)

    preset_rows: list[dict[str, object]] = []
    csv_rows: list[dict[str, object]] = []
    crosscheck_rows: list[dict[str, object]] = []

    for preset_name in presets:
        dataset_dir = get_artifacts_dir() / "CCD_Synthetic" / case_name / preset_name
        if not dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
        print(f"preset={preset_name}")
        print(f"dataset_dir={_path_relative_to_project(dataset_dir)}")

        reference_dirs: dict[str, Path] = {}
        preset_summary: dict[str, object] = {
            "case_name": case_name,
            "preset_name": preset_name,
            "dataset_dir": _path_relative_to_project(dataset_dir),
            "references": [],
        }

        for reference_name in reference_names:
            reference_dir = (
                case_reference_root
                / preset_name
                / reference_name
            )
            generate_reference_dataset(
                SimpleNamespace(
                    reference_name=reference_name,
                    case=case_name,
                    camera_preset=preset_name,
                    source_dataset_dir=str(dataset_dir),
                    ray_table_path=None,
                    radiance_mode=str(args.radiance_mode),
                    num_steps=int(args.num_steps),
                    allow_direction_mismatch=bool(args.allow_direction_mismatch),
                    direction_mismatch_atol=float(args.direction_mismatch_atol),
                    outdir=str(reference_dir),
                )
            )
            comparison = compare_dataset_vs_reference(
                SimpleNamespace(
                    dataset_dir=str(dataset_dir),
                    reference_dir=str(reference_dir),
                    outdir=str(reference_dir),
                )
            )
            print(
                "generated_reference="
                f"{_path_relative_to_project(reference_dir)} "
                f"reference_name={reference_name} "
                f"raw_mean_abs_diff={comparison['raw_vs_ref']['mean_abs_diff']:.12f} "
                f"active_mean_abs_diff={comparison['active_vs_ref']['mean_abs_diff']:.12f}"
            )
            reference_dirs[reference_name] = reference_dir
            preset_summary["references"].append(
                {
                    "reference_name": reference_name,
                    "reference_dir": _path_relative_to_project(reference_dir),
                    "raw_vs_ref_summary_path": _path_relative_to_project(
                        reference_dir / "comparison_summary_raw_vs_ref.json"
                    ),
                    "active_vs_ref_summary_path": _path_relative_to_project(
                        reference_dir / "comparison_summary_active_vs_ref.json"
                    ),
                    "raw_vs_ref": comparison["raw_vs_ref"],
                    "active_vs_ref": comparison["active_vs_ref"],
                }
            )
            for comparison_kind, summary in comparison.items():
                csv_rows.append(
                    {
                        "case_name": case_name,
                        "preset_name": preset_name,
                        "reference_name": reference_name,
                        "reference_type": summary["reference_type"],
                        "comparison_kind": comparison_kind,
                        "number_of_rays": summary["number_of_rays"],
                        "mean_abs_diff": summary["mean_abs_diff"],
                        "max_abs_diff": summary["max_abs_diff"],
                        "rmse": summary["rmse"],
                        "relative_l2": summary["relative_l2"],
                        "mean_signed_diff": summary["mean_signed_diff"],
                        "count_above_1": summary["count_above_1"],
                        "fraction_above_1": summary["fraction_above_1"],
                        "negative_prediction_count": summary["negative_prediction_count"],
                        "per_ray_csv_path": summary["per_ray_csv_path"],
                    }
                )

        if all(name in reference_dirs for name in DEFAULT_REFERENCE_NAMES):
            crosscheck_summary = cross_validate_forward_references(
                SimpleNamespace(
                    analytic_dir=str(reference_dirs["REF_PURE_ABS_UNIT_CUBE_CONSTANT"]),
                    ray_integral_dir=str(reference_dirs["REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL"]),
                    outdir=str(case_reference_root / preset_name),
                    tolerance_mean_abs_diff=1.0e-5,
                    tolerance_max_abs_diff=1.0e-4,
                )
            )
            print(
                "crosscheck="
                f"{preset_name} "
                f"mean_abs_diff={crosscheck_summary['mean_abs_diff']:.12e} "
                f"max_abs_diff={crosscheck_summary['max_abs_diff']:.12e} "
                f"pass_tolerance={crosscheck_summary['pass_tolerance']}"
            )
            preset_summary["reference_crosscheck_path"] = _path_relative_to_project(
                case_reference_root / preset_name / "reference_crosscheck_analytic_vs_ray_integral.json"
            )
            preset_summary["reference_crosscheck"] = crosscheck_summary
            crosscheck_rows.append(crosscheck_summary)
        preset_rows.append(preset_summary)

    review_summary = {
        "stage_label": "Stage 2A.R",
        "case_name": case_name,
        "presets": presets,
        "reference_names": reference_names,
        "preset_rows": preset_rows,
        "crosscheck_rows": crosscheck_rows,
        "notes": [
            "Stage 2A.R keeps raw-vs-ref and active-vs-ref explicitly separate.",
            "This review remains restricted to pure absorption and does not promote the dataset to thesis-grade exact measurement.",
        ],
    }
    summary_json_path = case_reference_root / "stage2a_r_review_summary.json"
    summary_csv_path = case_reference_root / "stage2a_r_review_summary.csv"
    save_json(review_summary, summary_json_path)
    with summary_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case_name",
                "preset_name",
                "reference_name",
                "reference_type",
                "comparison_kind",
                "number_of_rays",
                "mean_abs_diff",
                "max_abs_diff",
                "rmse",
                "relative_l2",
                "mean_signed_diff",
                "count_above_1",
                "fraction_above_1",
                "negative_prediction_count",
                "per_ray_csv_path",
            ],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    if bool(getattr(args, "make_figures", False)):
        from Current.Evaluation.plot_stage2a_r_forward_reference import (  # noqa: E402
            generate_stage2a_r_figures,
        )

        figure_manifest = generate_stage2a_r_figures(
            case_name=case_name,
            presets=presets,
        )
        review_summary["figure_manifest_path"] = figure_manifest["figure_manifest_path"]
        save_json(review_summary, summary_json_path)
        print(f"figure_manifest={figure_manifest['figure_manifest_path']}")

    print(f"stage2a_r_review_summary={_path_relative_to_project(summary_json_path)}")
    print(f"stage2a_r_review_csv={_path_relative_to_project(summary_csv_path)}")

    return review_summary


def main() -> int:
    args = build_parser().parse_args()
    run_stage2a_r_reference_review(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
