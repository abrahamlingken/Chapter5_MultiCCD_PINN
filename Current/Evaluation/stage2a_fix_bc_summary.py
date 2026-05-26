"""Stage 2A.Fix-BC controlled summary and reference re-evaluation."""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Training.formal_forward_helpers import DEFAULT_PRESETS  # noqa: E402
    from Current.Utils.io_formats import load_json, save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir, get_results_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Training.formal_forward_helpers import DEFAULT_PRESETS  # noqa: E402
    from Current.Utils.io_formats import load_json, save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir, get_results_dir  # noqa: E402


DEFAULT_CASE = "TH_A_PureAbsorption"
DEFAULT_RUN_NAME = "fix_bc_v1_weighted"
DEFAULT_BASELINE_RUN_NAME = "baseline_slightly_stronger"
REFERENCE_NAME = "REF_PURE_ABS_UNIT_CUBE_CONSTANT"
DATASET_SCRIPT = PROJECT_ROOT / "Current" / "Evaluation" / "generate_ccd_synthetic_dataset.py"
COMPARE_SCRIPT = PROJECT_ROOT / "Current" / "Evaluation" / "compare_pinn_vs_reference.py"


def _path_relative_to_project(path_like) -> str:
    path = Path(path_like).resolve()
    try:
        return path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _run(command: list[str]) -> None:
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def _looks_like_boundary_detector_preset(preset_name: str) -> bool:
    name = str(preset_name).upper()
    return "DET" in name or "BOUNDARY" in name


def _default_dataset_dir(case_name: str, preset_name: str) -> Path:
    return get_artifacts_dir() / "CCD_Synthetic" / case_name / preset_name


def _reference_dir(case_name: str, preset_name: str) -> Path:
    return (
        get_artifacts_dir()
        / "Forward_Reference"
        / case_name
        / preset_name
        / REFERENCE_NAME
    )


def _baseline_model_run() -> Path:
    return get_results_dir() / "Chapter5_Forward_SlightlyStronger" / "TH_A" / "smoke"


def _fixbc_model_run(run_name: str) -> Path:
    return get_results_dir() / "Chapter5_Forward_FixBC" / "TH_A" / run_name / "smoke"


def _generate_fixbc_dataset(
    *,
    python_executable: str,
    case_name: str,
    preset_name: str,
    model_run_dir: Path,
    outdir: Path,
) -> None:
    source_dataset_dir = _default_dataset_dir(case_name, preset_name)
    ray_table_path = source_dataset_dir / "ray_table.npz"
    command = [
        python_executable,
        str(DATASET_SCRIPT),
        "--case",
        case_name,
        "--model-path",
        str(model_run_dir),
        "--model-load-preference",
        "state_dict",
        "--reuse-ray-table",
        str(ray_table_path),
        "--output-stability-strategy",
        "raw_only_baseline",
        "--outdir",
        str(outdir),
    ]
    if _looks_like_boundary_detector_preset(preset_name):
        command[2:2] = [
            "--observation-backend",
            "boundary_detector",
            "--detector-preset",
            preset_name,
        ]
    else:
        command[2:2] = [
            "--observation-backend",
            "camera_pinhole",
            "--camera-preset",
            preset_name,
        ]
    _run(command)


def _compare_fixbc_dataset(
    *,
    python_executable: str,
    dataset_dir: Path,
    reference_dir: Path,
    outdir: Path,
) -> None:
    command = [
        python_executable,
        str(COMPARE_SCRIPT),
        "--dataset-dir",
        str(dataset_dir),
        "--reference-dir",
        str(reference_dir),
        "--outdir",
        str(outdir),
    ]
    _run(command)


def _copy_fixbc_outputs(outdir: Path) -> tuple[Path, Path]:
    raw_summary_src = outdir / "comparison_summary_raw_vs_ref.json"
    raw_csv_src = outdir / "per_ray_comparison_raw_vs_ref.csv"
    raw_summary_dst = outdir / "comparison_summary_raw_fixbc_vs_ref.json"
    raw_csv_dst = outdir / "per_ray_comparison_raw_fixbc_vs_ref.csv"
    shutil.copy2(raw_summary_src, raw_summary_dst)
    shutil.copy2(raw_csv_src, raw_csv_dst)
    return raw_summary_dst, raw_csv_dst


def _metric_improvement(baseline: float, fixbc: float) -> float:
    return float(baseline - fixbc)


def _build_hyperparameter_record(
    *,
    baseline_run_dir: Path,
    fixbc_run_dir: Path,
) -> dict[str, object]:
    baseline_quality = load_json(baseline_run_dir / "quality_summary.json")
    fixbc_quality = load_json(fixbc_run_dir / "quality_summary.json")
    baseline_runtime = baseline_quality["resolved_runtime"]
    fixbc_runtime = fixbc_quality["resolved_runtime"]
    tracked_keys = [
        "hidden_layers",
        "neurons",
        "activation",
        "n_theta",
        "n_phi",
        "n_coll",
        "n_boundary",
        "adam_iters",
        "adam_lr",
        "lbfgs_max_iter",
        "lbfgs_lr",
        "residual_chunk_size",
        "radiance_mode",
    ]
    changed: dict[str, object] = {}
    unchanged: dict[str, object] = {}
    for key in tracked_keys:
        baseline_value = baseline_runtime.get(key)
        fixbc_value = fixbc_runtime.get(key)
        payload = {"baseline": baseline_value, "fixbc": fixbc_value}
        if baseline_value == fixbc_value:
            unchanged[key] = payload
        else:
            changed[key] = payload
    for key in ["lambda_bc", "lambda_rte_adam", "lambda_rte_lbfgs"]:
        baseline_value = baseline_runtime["residual_weighting"][key]
        fixbc_value = fixbc_runtime["residual_weighting"][key]
        payload = {"baseline": baseline_value, "fixbc": fixbc_value}
        if baseline_value == fixbc_value:
            unchanged[key] = payload
        else:
            changed[key] = payload
    record = {
        "baseline_checkpoint_path": _path_relative_to_project(baseline_run_dir / "model_state_dict.pt"),
        "new_checkpoint_path": _path_relative_to_project(fixbc_run_dir / "model_state_dict.pt"),
        "changed_hyperparameters": changed,
        "unchanged_hyperparameters": unchanged,
    }
    save_json(record, fixbc_run_dir / "fixbc_hyperparameter_record.json")
    return record


def _plot_improvement(rows: list[dict[str, object]], figure_dir: Path) -> Path:
    ensure_dir(figure_dir)
    presets = [str(row["preset_name"]) for row in rows]
    baseline_rel = [float(row["baseline_raw_relative_l2"]) for row in rows]
    fixbc_rel = [float(row["fixbc_raw_relative_l2"]) for row in rows]
    baseline_mad = [float(row["baseline_raw_mean_abs_diff"]) for row in rows]
    fixbc_mad = [float(row["fixbc_raw_mean_abs_diff"]) for row in rows]

    x = np.arange(len(rows))
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(x - width / 2, baseline_rel, width, label="baseline raw")
    axes[0].bar(x + width / 2, fixbc_rel, width, label="fixbc raw")
    axes[0].set_xticks(x, presets, rotation=15)
    axes[0].set_ylabel("relative_l2")
    axes[0].set_title("Raw-vs-reference relative_l2")
    axes[0].legend()

    axes[1].bar(x - width / 2, baseline_mad, width, label="baseline raw")
    axes[1].bar(x + width / 2, fixbc_mad, width, label="fixbc raw")
    axes[1].set_xticks(x, presets, rotation=15)
    axes[1].set_ylabel("mean_abs_diff")
    axes[1].set_title("Raw-vs-reference mean_abs_diff")
    axes[1].legend()

    fig.suptitle("Stage 2A.Fix-BC raw-vs-reference improvement overview")
    png_path = figure_dir / "raw_vs_ref_metric_improvement.png"
    fig.tight_layout()
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return png_path


def _decision_report_markdown(
    *,
    run_name: str,
    boundary_baseline: dict[str, object],
    boundary_fixbc: dict[str, object],
    micro_baseline: dict[str, object],
    micro_fixbc: dict[str, object],
    preset_rows: list[dict[str, object]],
    meets_minimum: bool,
    meets_ideal: bool,
) -> str:
    lines = [
        "# Stage 2A.Fix-BC decision report",
        "",
        "This is a first-pass / restricted forward correction study.",
        "",
        f"- run_name: `{run_name}`",
        f"- baseline inflow rmse: `{boundary_baseline['overall']['rmse']:.6f}`",
        f"- fixbc inflow rmse: `{boundary_fixbc['overall']['rmse']:.6f}`",
        f"- baseline short-path mean_abs_diff: `{micro_baseline['overall']['short_path_mean_abs_diff']:.6f}`",
        f"- fixbc short-path mean_abs_diff: `{micro_fixbc['overall']['short_path_mean_abs_diff']:.6f}`",
        f"- meets_minimum_effective_standard: `{meets_minimum}`",
        f"- meets_ideal_standard: `{meets_ideal}`",
        "",
        "## LOW / MID / HIGH",
        "",
        "| preset | baseline relative_l2 | fixbc relative_l2 | improvement | baseline mean_abs_diff | fixbc mean_abs_diff | improvement | baseline above_1 | fixbc above_1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in preset_rows:
        lines.append(
            "| "
            + f"{row['preset_name']} | "
            + f"{row['baseline_raw_relative_l2']:.6f} | "
            + f"{row['fixbc_raw_relative_l2']:.6f} | "
            + f"{row['relative_l2_improvement']:.6f} | "
            + f"{row['baseline_raw_mean_abs_diff']:.6f} | "
            + f"{row['fixbc_raw_mean_abs_diff']:.6f} | "
            + f"{row['mean_abs_diff_improvement']:.6f} | "
            + f"{row['baseline_count_above_1']} | "
            + f"{row['fixbc_count_above_1']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Improvement is judged only on raw-vs-reference metrics.",
            "- contracted / clip / bridge are not used to claim raw correctness here.",
            "- Even if Fix-BC improves the checkpoint, this stage does not upgrade the dataset to thesis-grade measurement.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Stage 2A.Fix-BC raw-vs-reference re-evaluation and summary."
    )
    parser.add_argument("--python-executable", default=sys.executable)
    parser.add_argument("--case", default=DEFAULT_CASE)
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--baseline-run-name", default=DEFAULT_BASELINE_RUN_NAME)
    parser.add_argument("--presets", nargs="*", default=DEFAULT_PRESETS)
    parser.add_argument(
        "--artifact-root",
        default=str(
            get_artifacts_dir() / "Forward_BC_Fix_Study" / DEFAULT_CASE
        ),
    )
    parser.add_argument("--skip-regenerate", action="store_true")
    return parser


def run_summary(args: argparse.Namespace) -> dict[str, object]:
    artifact_root = ensure_dir(Path(args.artifact_root))
    run_root = ensure_dir(artifact_root / str(args.run_name))
    dataset_root = ensure_dir(run_root / "datasets")
    figure_dir = ensure_dir(run_root / "figures")

    baseline_run_dir = _baseline_model_run()
    fixbc_run_dir = _fixbc_model_run(str(args.run_name))
    hyperparameter_record = _build_hyperparameter_record(
        baseline_run_dir=baseline_run_dir,
        fixbc_run_dir=fixbc_run_dir,
    )

    baseline_boundary = load_json(artifact_root / str(args.baseline_run_name) / "boundary_audit_summary.json")
    fixbc_boundary = load_json(run_root / "boundary_audit_summary.json")
    baseline_micro = load_json(artifact_root / str(args.baseline_run_name) / "micro_ray_comparison.json")
    fixbc_micro = load_json(run_root / "micro_ray_comparison.json")

    preset_rows: list[dict[str, object]] = []
    for preset_name in args.presets:
        dataset_dir = dataset_root / str(preset_name)
        reference_dir = _reference_dir(str(args.case), str(preset_name))
        comparison_dir = ensure_dir(run_root / str(preset_name))
        if not bool(args.skip_regenerate):
            _generate_fixbc_dataset(
                python_executable=str(args.python_executable),
                case_name=str(args.case),
                preset_name=str(preset_name),
                model_run_dir=fixbc_run_dir,
                outdir=dataset_dir,
            )
            _compare_fixbc_dataset(
                python_executable=str(args.python_executable),
                dataset_dir=dataset_dir,
                reference_dir=reference_dir,
                outdir=comparison_dir,
            )
        raw_summary_alias_path, raw_csv_alias_path = _copy_fixbc_outputs(comparison_dir)
        baseline_raw = load_json(reference_dir / "comparison_summary_raw_vs_ref.json")
        fixbc_raw = load_json(comparison_dir / "comparison_summary_raw_vs_ref.json")
        augmented = {
            **fixbc_raw,
            "comparison_kind": "raw_fixbc_vs_ref",
            "baseline_raw_relative_l2": baseline_raw["relative_l2"],
            "fixbc_raw_relative_l2": fixbc_raw["relative_l2"],
            "relative_l2_improvement": _metric_improvement(
                baseline_raw["relative_l2"],
                fixbc_raw["relative_l2"],
            ),
            "baseline_raw_mean_abs_diff": baseline_raw["mean_abs_diff"],
            "fixbc_raw_mean_abs_diff": fixbc_raw["mean_abs_diff"],
            "mean_abs_diff_improvement": _metric_improvement(
                baseline_raw["mean_abs_diff"],
                fixbc_raw["mean_abs_diff"],
            ),
            "baseline_count_above_1": baseline_raw["count_above_1"],
            "fixbc_count_above_1": fixbc_raw["count_above_1"],
            "baseline_negative_prediction_count": baseline_raw["negative_prediction_count"],
            "fixbc_negative_prediction_count": fixbc_raw["negative_prediction_count"],
            "source_dataset_dir": _path_relative_to_project(dataset_dir),
            "per_ray_fixbc_csv_path": _path_relative_to_project(raw_csv_alias_path),
        }
        save_json(augmented, raw_summary_alias_path)
        preset_rows.append(
            {
                "preset_name": str(preset_name),
                **{key: augmented[key] for key in [
                    "baseline_raw_relative_l2",
                    "fixbc_raw_relative_l2",
                    "relative_l2_improvement",
                    "baseline_raw_mean_abs_diff",
                    "fixbc_raw_mean_abs_diff",
                    "mean_abs_diff_improvement",
                    "baseline_count_above_1",
                    "fixbc_count_above_1",
                    "baseline_negative_prediction_count",
                    "fixbc_negative_prediction_count",
                ]},
                "comparison_summary_raw_fixbc_vs_ref_path": _path_relative_to_project(raw_summary_alias_path),
                "per_ray_comparison_raw_fixbc_vs_ref_path": _path_relative_to_project(raw_csv_alias_path),
            }
        )

    boundary_meets = (
        float(fixbc_boundary["overall"]["rmse"]) < float(baseline_boundary["overall"]["rmse"])
        and float(fixbc_boundary["overall"]["mean"]) < float(baseline_boundary["overall"]["mean"])
    )
    short_path_meets = (
        float(fixbc_micro["overall"]["short_path_mean_abs_diff"])
        < float(baseline_micro["overall"]["short_path_mean_abs_diff"])
    )
    preset_improvement_meets = any(float(row["relative_l2_improvement"]) > 0.0 for row in preset_rows)
    meets_minimum = bool(boundary_meets and short_path_meets and preset_improvement_meets)
    meets_ideal = bool(
        float(fixbc_boundary["overall"]["rmse"]) < 0.10
        and float(fixbc_boundary["overall"]["q95"]) < 0.20
        and all(float(row["relative_l2_improvement"]) > 0.0 for row in preset_rows)
        and all(int(row["fixbc_count_above_1"]) < int(row["baseline_count_above_1"]) for row in preset_rows)
    )

    improvement_png = _plot_improvement(preset_rows, figure_dir)
    decision_report = _decision_report_markdown(
        run_name=str(args.run_name),
        boundary_baseline=baseline_boundary,
        boundary_fixbc=fixbc_boundary,
        micro_baseline=baseline_micro,
        micro_fixbc=fixbc_micro,
        preset_rows=preset_rows,
        meets_minimum=meets_minimum,
        meets_ideal=meets_ideal,
    )
    decision_report_path = artifact_root / "stage2a_fix_bc_decision_report.md"
    decision_report_path.write_text(decision_report, encoding="utf-8")

    summary = {
        "stage": "Stage 2A.Fix-BC",
        "case_name": str(args.case),
        "run_name": str(args.run_name),
        "baseline_run_name": str(args.baseline_run_name),
        "baseline_checkpoint_path": _path_relative_to_project(baseline_run_dir / "model_state_dict.pt"),
        "fixbc_checkpoint_path": _path_relative_to_project(fixbc_run_dir / "model_state_dict.pt"),
        "hyperparameter_record_path": _path_relative_to_project(
            fixbc_run_dir / "fixbc_hyperparameter_record.json"
        ),
        "boundary_audit": {
            "baseline": baseline_boundary,
            "fixbc": fixbc_boundary,
        },
        "micro_ray": {
            "baseline": baseline_micro,
            "fixbc": fixbc_micro,
        },
        "preset_rows": preset_rows,
        "meets_minimum_effective_standard": meets_minimum,
        "meets_ideal_standard": meets_ideal,
        "figure_paths": {
            "raw_vs_ref_metric_improvement": _path_relative_to_project(improvement_png),
            "baseline_boundary_histogram": baseline_boundary["figure_paths"]["boundary_inflow_prediction_histogram"],
            "fixbc_boundary_histogram": fixbc_boundary["figure_paths"]["boundary_inflow_prediction_histogram"],
            "baseline_micro_raw_vs_ref": baseline_micro["figure_paths"]["raw_vs_ref"],
            "fixbc_micro_raw_vs_ref": fixbc_micro["figure_paths"]["raw_vs_ref"],
        },
        "decision_report_path": _path_relative_to_project(decision_report_path),
        "notes": [
            "This summary is raw-only: contracted output is not used to claim physical correctness.",
            "The independent reference and path-length logic are reused without modification.",
            "Stage 2A.Fix-BC remains a restricted forward correction study.",
        ],
    }
    save_json(summary, artifact_root / "stage2a_fix_bc_summary.json")

    csv_rows = []
    for row in preset_rows:
        csv_rows.append(row)
    _write_csv(artifact_root / "stage2a_fix_bc_summary.csv", csv_rows)
    return summary


def main() -> int:
    args = build_parser().parse_args()
    summary = run_summary(args)
    print(f"meets_minimum_effective_standard={summary['meets_minimum_effective_standard']}")
    print(f"meets_ideal_standard={summary['meets_ideal_standard']}")
    print(
        "stage2a_fix_bc_summary="
        + _path_relative_to_project(
            Path(args.artifact_root) / "stage2a_fix_bc_summary.json"
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
