"""Controlled loss-weight sweep for forward mismatch diagnosis.

This script keeps the physics, preset ray tables, and network architecture fixed
while varying only BC/PDE loss weights. It is meant to answer whether the
current raw-vs-reference mismatch is mainly due to insufficient training budget
or due to the training objective itself.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Utils.io_formats import load_json, save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir, get_results_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Utils.io_formats import load_json, save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir, get_results_dir  # noqa: E402


TRAIN_SCRIPT = PROJECT_ROOT / "Current" / "Training" / "train_3d_thermal_forward.py"
DATASET_SCRIPT = PROJECT_ROOT / "Current" / "Evaluation" / "generate_ccd_synthetic_dataset.py"
COMPARE_SCRIPT = PROJECT_ROOT / "Current" / "Evaluation" / "compare_pinn_vs_reference.py"
DEFAULT_CASE = "TH_A_PureAbsorption"
DEFAULT_QUALITY = "smoke"
DEFAULT_PRESETS = ["GI_LOW_INFO_4CAM_16x16", "GI_MID_INFO_8CAM_24x24"]
REFERENCE_NAME = "REF_PURE_ABS_UNIT_CUBE_CONSTANT"


@dataclass(frozen=True)
class StrategySpec:
    strategy_name: str
    label: str
    lambda_bc: float
    lambda_rte_adam: float
    lambda_rte_lbfgs: float
    adam_iters: int
    lbfgs_max_iter: int
    train_new_model: bool
    notes: tuple[str, ...]


def _path_relative_to_project(path_like) -> str:
    path = Path(path_like).resolve()
    try:
        return path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _default_dataset_dir(case_name: str, preset_name: str) -> Path:
    return (
        get_artifacts_dir()
        / "CCD_Synthetic"
        / case_name
        / preset_name
    )


def _reference_dir(case_name: str, preset_name: str) -> Path:
    return (
        get_artifacts_dir()
        / "Forward_Reference"
        / case_name
        / preset_name
        / REFERENCE_NAME
    )


def default_strategy_specs() -> list[StrategySpec]:
    return [
        StrategySpec(
            strategy_name="existing_smoke_40x40",
            label="Existing smoke 40/40",
            lambda_bc=1.0,
            lambda_rte_adam=0.05,
            lambda_rte_lbfgs=0.25,
            adam_iters=40,
            lbfgs_max_iter=40,
            train_new_model=False,
            notes=(
                "Context baseline using the existing slightly-stronger smoke artifact.",
                "Not part of the fixed-budget weight sweep, but included for reviewer calibration.",
            ),
        ),
        StrategySpec(
            strategy_name="default_400x400",
            label="Default weights 400/400",
            lambda_bc=1.0,
            lambda_rte_adam=0.05,
            lambda_rte_lbfgs=0.25,
            adam_iters=400,
            lbfgs_max_iter=400,
            train_new_model=True,
            notes=(
                "Same smoke weighting as the existing model, but with a longer budget.",
                "Used to test whether more epochs alone improve raw-vs-reference behavior.",
            ),
        ),
        StrategySpec(
            strategy_name="balanced_400x400",
            label="Balanced PDE 400/400",
            lambda_bc=1.0,
            lambda_rte_adam=0.25,
            lambda_rte_lbfgs=1.0,
            adam_iters=400,
            lbfgs_max_iter=400,
            train_new_model=True,
            notes=(
                "Raises PDE weight toward the current main preset while keeping smoke architecture.",
                "Tests whether better PDE enforcement improves raw-vs-reference mismatch.",
            ),
        ),
        StrategySpec(
            strategy_name="pde_heavy_400x400",
            label="PDE-heavy 400/400",
            lambda_bc=1.0,
            lambda_rte_adam=0.5,
            lambda_rte_lbfgs=2.0,
            adam_iters=400,
            lbfgs_max_iter=400,
            train_new_model=True,
            notes=(
                "Further increases PDE weight without changing physics or architecture.",
                "Tests whether the mismatch is objective-weighting dominated.",
            ),
        ),
    ]


def _run_subprocess(command: list[str]) -> None:
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write("")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _load_per_ray_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _load_training_history(path: Path | None) -> list[dict[str, object]]:
    if path is None or not path.exists():
        return []
    return load_json(path)


def _build_model_run_dir(case_name: str, quality_name: str, strategy: StrategySpec) -> Path:
    if not strategy.train_new_model:
        return get_results_dir() / "Chapter5_Forward_SlightlyStronger" / "TH_A" / quality_name
    return (
        get_results_dir()
        / "Chapter5_Forward_LossWeightSweep"
        / strategy.strategy_name
        / "TH_A"
        / quality_name
    )


def _train_strategy(
    *,
    python_executable: str,
    case_name: str,
    quality_name: str,
    strategy: StrategySpec,
) -> Path:
    run_dir = _build_model_run_dir(case_name, quality_name, strategy)
    if not strategy.train_new_model:
        return run_dir
    results_root = get_results_dir() / "Chapter5_Forward_LossWeightSweep" / strategy.strategy_name
    command = [
        python_executable,
        str(TRAIN_SCRIPT),
        "--case",
        case_name,
        "--quality",
        quality_name,
        "--execute-training",
        "--adam-iters",
        str(strategy.adam_iters),
        "--lbfgs-max-iter",
        str(strategy.lbfgs_max_iter),
        "--lambda-bc",
        str(strategy.lambda_bc),
        "--lambda-rte-adam",
        str(strategy.lambda_rte_adam),
        "--lambda-rte-lbfgs",
        str(strategy.lambda_rte_lbfgs),
        "--results-root",
        str(results_root),
    ]
    _run_subprocess(command)
    return run_dir


def _generate_dataset(
    *,
    python_executable: str,
    case_name: str,
    preset_name: str,
    model_run_dir: Path,
    dataset_dir: Path,
) -> Path:
    source_dataset_dir = _default_dataset_dir(case_name, preset_name)
    ray_table_path = source_dataset_dir / "ray_table.npz"
    command = [
        python_executable,
        str(DATASET_SCRIPT),
        "--camera-preset",
        preset_name,
        "--case",
        case_name,
        "--model-path",
        str(model_run_dir),
        "--model-load-preference",
        "state_dict",
        "--reuse-ray-table",
        str(ray_table_path),
        "--outdir",
        str(dataset_dir),
    ]
    _run_subprocess(command)
    return dataset_dir


def _compare_dataset(
    *,
    python_executable: str,
    dataset_dir: Path,
    reference_dir: Path,
    outdir: Path,
) -> Path:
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
    _run_subprocess(command)
    return outdir


def _score_summary_row(row: dict[str, object]) -> float:
    raw = row["raw_vs_ref"]
    score = float(raw["mean_abs_diff"])
    score += 0.25 * float(raw["relative_l2"] if raw["relative_l2"] is not None else 1.0)
    score += 0.02 * float(raw["fraction_above_1"])
    score += 0.02 * float(raw["negative_prediction_fraction"])
    return score


def select_recommended_trained_strategy(summary_rows: list[dict[str, object]]) -> str | None:
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in summary_rows:
        if not bool(row["train_new_model"]):
            continue
        grouped.setdefault(str(row["strategy_name"]), []).append(row)
    if not grouped:
        return None
    best_name: str | None = None
    best_score: float | None = None
    for strategy_name, rows in grouped.items():
        score = float(np.mean([_score_summary_row(row) for row in rows]))
        if best_score is None or score < best_score:
            best_name = strategy_name
            best_score = score
    return best_name


def _plot_training_curves(
    *,
    strategy_records: list[dict[str, object]],
    figure_dir: Path,
) -> list[dict[str, object]]:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for record in strategy_records:
        history = record["training_history"]
        if not history:
            continue
        steps = np.array([float(row["step"]) for row in history], dtype=np.float64)
        axes[0].plot(steps, [float(row["loss_total"]) for row in history], label=record["strategy_label"])
        axes[1].plot(steps, [float(row["loss_bc_raw"]) for row in history], label=record["strategy_label"])
        axes[2].plot(steps, [float(row["loss_rte_raw"]) for row in history], label=record["strategy_label"])
    axes[0].set_title("loss_total")
    axes[1].set_title("loss_bc_raw")
    axes[2].set_title("loss_rte_raw")
    for ax in axes:
        ax.set_xlabel("training step")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)
    fig.suptitle("Stage 2A.G training curves under fixed physics")
    png_path = figure_dir / "stage2a_g_training_curves.png"
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return [
        {
            "figure_name": "stage2a_g_training_curves",
            "figure_path": _path_relative_to_project(png_path),
            "recommended_caption": "Training loss trajectories for each loss-weight strategy under the same physics and network.",
        }
    ]


def _plot_metric_overview(
    *,
    summary_rows: list[dict[str, object]],
    figure_dir: Path,
) -> list[dict[str, object]]:
    presets = sorted({str(row["preset_name"]) for row in summary_rows})
    strategies = [str(row["strategy_name"]) for row in summary_rows if str(row["preset_name"]) == presets[0]]
    strategy_labels = {
        str(row["strategy_name"]): str(row["strategy_label"])
        for row in summary_rows
    }
    fig, axes = plt.subplots(2, len(presets), figsize=(5.5 * len(presets), 8.0))
    if len(presets) == 1:
        axes = np.array([[axes[0]], [axes[1]]], dtype=object)
    for col, preset_name in enumerate(presets):
        preset_rows = [row for row in summary_rows if str(row["preset_name"]) == preset_name]
        x = np.arange(len(preset_rows))
        raw_mad = [float(row["raw_vs_ref"]["mean_abs_diff"]) for row in preset_rows]
        raw_l2 = [float(row["raw_vs_ref"]["relative_l2"] or 0.0) for row in preset_rows]
        raw_above = [int(row["raw_vs_ref"]["count_above_1"]) for row in preset_rows]
        raw_negative = [int(row["raw_vs_ref"]["negative_prediction_count"]) for row in preset_rows]
        labels = [strategy_labels[str(row["strategy_name"])] for row in preset_rows]
        axes[0, col].bar(x, raw_mad, color="tab:blue")
        axes[0, col].plot(x, raw_l2, color="tab:orange", marker="o", linewidth=1.5)
        axes[0, col].set_xticks(x, labels, rotation=20, ha="right")
        axes[0, col].set_title(f"{preset_name}: MAD + relL2")
        axes[0, col].set_ylabel("mean_abs_diff / relative_l2")
        axes[1, col].bar(x - 0.18, raw_above, width=0.36, label="count_above_1")
        axes[1, col].bar(x + 0.18, raw_negative, width=0.36, label="negative_count")
        axes[1, col].set_xticks(x, labels, rotation=20, ha="right")
        axes[1, col].set_title(f"{preset_name}: range violations")
        axes[1, col].legend(fontsize=8)
    fig.suptitle("Stage 2A.G raw-vs-reference metric overview")
    png_path = figure_dir / "stage2a_g_raw_metric_overview.png"
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return [
        {
            "figure_name": "stage2a_g_raw_metric_overview",
            "figure_path": _path_relative_to_project(png_path),
            "recommended_caption": "Raw-vs-reference metric overview across presets and loss-weight strategies.",
        }
    ]


def _plot_path_profiles(
    *,
    summary_rows: list[dict[str, object]],
    figure_dir: Path,
) -> list[dict[str, object]]:
    manifest_entries: list[dict[str, object]] = []
    for preset_name in sorted({str(row["preset_name"]) for row in summary_rows}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        preset_rows = [row for row in summary_rows if str(row["preset_name"]) == preset_name]
        for row in preset_rows:
            per_ray_path = PROJECT_ROOT / str(row["raw_vs_ref"]["per_ray_csv_path"])
            per_ray_rows = _load_per_ray_csv(per_ray_path)
            path_length = np.array([float(item["path_length"]) for item in per_ray_rows], dtype=np.float64)
            i_ref = np.array([float(item["I_ref"]) for item in per_ray_rows], dtype=np.float64)
            i_raw = np.array([float(item["I_pred"]) for item in per_ray_rows], dtype=np.float64)
            abs_diff = np.array([float(item["abs_diff"]) for item in per_ray_rows], dtype=np.float64)
            order = np.argsort(path_length)
            path_sorted = path_length[order]
            ref_sorted = i_ref[order]
            raw_sorted = i_raw[order]
            abs_sorted = abs_diff[order]
            sample_idx = np.linspace(0, max(0, path_sorted.size - 1), min(200, path_sorted.size), dtype=int)
            label = str(row["strategy_label"])
            axes[0].scatter(path_sorted[sample_idx], raw_sorted[sample_idx], s=9, alpha=0.35, label=f"{label} raw")
            axes[1].scatter(path_sorted[sample_idx], abs_sorted[sample_idx], s=9, alpha=0.35, label=label)
            if label == str(preset_rows[0]["strategy_label"]):
                axes[0].plot(path_sorted[sample_idx], ref_sorted[sample_idx], color="black", linewidth=1.0, label="reference sample")
        axes[0].set_title(f"{preset_name}: path_length vs intensity")
        axes[0].set_xlabel("path_length")
        axes[0].set_ylabel("I_raw / I_ref")
        axes[0].legend(fontsize=7)
        axes[1].set_title(f"{preset_name}: path_length vs abs error")
        axes[1].set_xlabel("path_length")
        axes[1].set_ylabel("abs(I_raw - I_ref)")
        axes[1].legend(fontsize=7)
        fig.suptitle(f"Stage 2A.G path-profile diagnostics: {preset_name}")
        png_path = figure_dir / f"stage2a_g_path_profile_{preset_name}.png"
        fig.savefig(png_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        manifest_entries.append(
            {
                "figure_name": f"stage2a_g_path_profile_{preset_name}",
                "figure_path": _path_relative_to_project(png_path),
                "recommended_caption": f"{preset_name} path-length profile showing raw predictions against the independent reference and absolute error.",
            }
        )
    return manifest_entries


def _plot_scatter(
    *,
    summary_rows: list[dict[str, object]],
    figure_dir: Path,
) -> list[dict[str, object]]:
    manifest_entries: list[dict[str, object]] = []
    for preset_name in sorted({str(row["preset_name"]) for row in summary_rows}):
        preset_rows = [row for row in summary_rows if str(row["preset_name"]) == preset_name]
        fig, axes = plt.subplots(2, 2, figsize=(10, 9))
        axes_flat = list(axes.reshape(-1))
        for ax, row in zip(axes_flat, preset_rows):
            per_ray_rows = _load_per_ray_csv(PROJECT_ROOT / str(row["raw_vs_ref"]["per_ray_csv_path"]))
            i_ref = np.array([float(item["I_ref"]) for item in per_ray_rows], dtype=np.float64)
            i_raw = np.array([float(item["I_pred"]) for item in per_ray_rows], dtype=np.float64)
            ax.scatter(i_ref, i_raw, s=8, alpha=0.5)
            low = min(float(np.min(i_ref)), float(np.min(i_raw)))
            high = max(float(np.max(i_ref)), float(np.max(i_raw)))
            ax.plot([low, high], [low, high], "k--", linewidth=1.0)
            ax.set_title(str(row["strategy_label"]))
            ax.set_xlabel("I_ref")
            ax.set_ylabel("I_raw")
        for ax in axes_flat[len(preset_rows):]:
            ax.axis("off")
        fig.suptitle(f"Stage 2A.G raw-vs-reference scatter: {preset_name}")
        png_path = figure_dir / f"stage2a_g_scatter_{preset_name}.png"
        fig.savefig(png_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        manifest_entries.append(
            {
                "figure_name": f"stage2a_g_scatter_{preset_name}",
                "figure_path": _path_relative_to_project(png_path),
                "recommended_caption": f"{preset_name} raw-vs-reference scatter comparison across loss-weight strategies.",
            }
        )
    return manifest_entries


def generate_figures(
    *,
    summary_rows: list[dict[str, object]],
    strategy_records: list[dict[str, object]],
    figure_dir: Path,
) -> dict[str, object]:
    ensure_dir(figure_dir)
    entries: list[dict[str, object]] = []
    entries.extend(_plot_training_curves(strategy_records=strategy_records, figure_dir=figure_dir))
    entries.extend(_plot_metric_overview(summary_rows=summary_rows, figure_dir=figure_dir))
    entries.extend(_plot_path_profiles(summary_rows=summary_rows, figure_dir=figure_dir))
    entries.extend(_plot_scatter(summary_rows=summary_rows, figure_dir=figure_dir))
    manifest = {
        "stage": "Stage 2A.G",
        "figure_dir": _path_relative_to_project(figure_dir),
        "figures": entries,
        "notes": [
            "All figures keep the same physics, source model family, and observation rays.",
            "Only BC/PDE loss weights differ between trained sweep strategies.",
        ],
    }
    save_json(manifest, figure_dir / "stage2a_g_figure_manifest.json")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run a controlled loss-weight sweep under fixed forward physics and compare raw PINN output against the independent reference."
        )
    )
    parser.add_argument("--python-executable", default=sys.executable)
    parser.add_argument("--case", default=DEFAULT_CASE)
    parser.add_argument("--quality", default=DEFAULT_QUALITY)
    parser.add_argument("--presets", nargs="*", default=DEFAULT_PRESETS)
    parser.add_argument(
        "--artifact-root",
        default=str(
            get_artifacts_dir()
            / "Forward_Mismatch_Diagnosis"
            / DEFAULT_CASE
            / "stage2a_g_loss_weight_sweep"
        ),
    )
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-figures", action="store_true")
    return parser


def run_loss_weight_sweep(args: argparse.Namespace) -> dict[str, object]:
    artifact_root = ensure_dir(Path(args.artifact_root))
    dataset_root = ensure_dir(artifact_root / "datasets")
    comparison_root = ensure_dir(artifact_root / "comparisons")
    figure_dir = ensure_dir(artifact_root / "figures")

    strategy_specs = default_strategy_specs()
    strategy_records: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for strategy in strategy_specs:
        model_run_dir = _build_model_run_dir(str(args.case), str(args.quality), strategy)
        if strategy.train_new_model and not bool(args.skip_training):
            model_run_dir = _train_strategy(
                python_executable=str(args.python_executable),
                case_name=str(args.case),
                quality_name=str(args.quality),
                strategy=strategy,
            )
        training_info = load_json(model_run_dir / "training_info.json")
        history = _load_training_history(model_run_dir / "training_history.json")
        strategy_records.append(
            {
                "strategy_name": strategy.strategy_name,
                "strategy_label": strategy.label,
                "model_run_dir": _path_relative_to_project(model_run_dir),
                "training_info": training_info,
                "training_history": history,
            }
        )

        for preset_name in args.presets:
            if strategy.train_new_model:
                dataset_dir = dataset_root / strategy.strategy_name / str(preset_name)
                _generate_dataset(
                    python_executable=str(args.python_executable),
                    case_name=str(args.case),
                    preset_name=str(preset_name),
                    model_run_dir=model_run_dir,
                    dataset_dir=dataset_dir,
                )
            else:
                dataset_dir = _default_dataset_dir(str(args.case), str(preset_name))
            reference_dir = _reference_dir(str(args.case), str(preset_name))
            outdir = comparison_root / strategy.strategy_name / str(preset_name)
            _compare_dataset(
                python_executable=str(args.python_executable),
                dataset_dir=dataset_dir,
                reference_dir=reference_dir,
                outdir=outdir,
            )
            raw_summary = load_json(outdir / "comparison_summary_raw_vs_ref.json")
            active_summary = load_json(outdir / "comparison_summary_active_vs_ref.json")
            summary_rows.append(
                {
                    "strategy_name": strategy.strategy_name,
                    "strategy_label": strategy.label,
                    "preset_name": str(preset_name),
                    "train_new_model": strategy.train_new_model,
                    "model_run_dir": _path_relative_to_project(model_run_dir),
                    "dataset_dir": _path_relative_to_project(dataset_dir),
                    "comparison_dir": _path_relative_to_project(outdir),
                    "lambda_bc": strategy.lambda_bc,
                    "lambda_rte_adam": strategy.lambda_rte_adam,
                    "lambda_rte_lbfgs": strategy.lambda_rte_lbfgs,
                    "adam_iters": strategy.adam_iters,
                    "lbfgs_max_iter": strategy.lbfgs_max_iter,
                    "raw_vs_ref": raw_summary,
                    "active_vs_ref": active_summary,
                    "notes": list(strategy.notes),
                }
            )

    recommended_strategy = select_recommended_trained_strategy(summary_rows)
    figure_manifest = None
    if not bool(args.skip_figures):
        figure_manifest = generate_figures(
            summary_rows=summary_rows,
            strategy_records=strategy_records,
            figure_dir=figure_dir,
        )
    grouped_scores: dict[str, float] = {}
    for strategy_name in {str(row["strategy_name"]) for row in summary_rows if bool(row["train_new_model"])}:
        rows = [row for row in summary_rows if str(row["strategy_name"]) == strategy_name]
        grouped_scores[strategy_name] = float(np.mean([_score_summary_row(row) for row in rows]))
    summary = {
        "stage": "Stage 2A.G",
        "case_name": str(args.case),
        "quality_name": str(args.quality),
        "presets": list(args.presets),
        "physics_fixed": True,
        "observation_rays_reused": True,
        "recommended_strategy": recommended_strategy,
        "recommended_strategy_scores": grouped_scores,
        "strategies": [
            {
                "strategy_name": row["strategy_name"],
                "strategy_label": row["strategy_label"],
                "preset_name": row["preset_name"],
                "train_new_model": row["train_new_model"],
                "model_run_dir": row["model_run_dir"],
                "dataset_dir": row["dataset_dir"],
                "comparison_dir": row["comparison_dir"],
                "lambda_bc": row["lambda_bc"],
                "lambda_rte_adam": row["lambda_rte_adam"],
                "lambda_rte_lbfgs": row["lambda_rte_lbfgs"],
                "adam_iters": row["adam_iters"],
                "lbfgs_max_iter": row["lbfgs_max_iter"],
                "raw_vs_ref": row["raw_vs_ref"],
                "active_vs_ref": row["active_vs_ref"],
                "notes": row["notes"],
            }
            for row in summary_rows
        ],
        "figure_manifest_path": (
            _path_relative_to_project(figure_dir / "stage2a_g_figure_manifest.json")
            if figure_manifest is not None
            else None
        ),
        "notes": [
            "This is a diagnosis-only sweep: same physics, same rays, same smoke architecture.",
            "Only BC/PDE loss weights differ between the trained strategies.",
            "The existing_smoke_40x40 row is contextual baseline, not part of the fixed 400/400 sweep.",
        ],
    }
    save_json(summary, artifact_root / "stage2a_g_loss_weight_sweep_summary.json")
    csv_rows = []
    for row in summary_rows:
        raw = row["raw_vs_ref"]
        active = row["active_vs_ref"]
        csv_rows.append(
            {
                "strategy_name": row["strategy_name"],
                "strategy_label": row["strategy_label"],
                "preset_name": row["preset_name"],
                "train_new_model": row["train_new_model"],
                "lambda_bc": row["lambda_bc"],
                "lambda_rte_adam": row["lambda_rte_adam"],
                "lambda_rte_lbfgs": row["lambda_rte_lbfgs"],
                "raw_mean_abs_diff": raw["mean_abs_diff"],
                "raw_relative_l2": raw["relative_l2"],
                "raw_negative_prediction_count": raw["negative_prediction_count"],
                "raw_count_above_1": raw["count_above_1"],
                "active_mean_abs_diff": active["mean_abs_diff"],
                "active_relative_l2": active["relative_l2"],
                "active_negative_prediction_count": active["negative_prediction_count"],
                "active_count_above_1": active["count_above_1"],
            }
        )
    _write_csv(artifact_root / "stage2a_g_loss_weight_sweep_summary.csv", csv_rows)
    return summary


def main() -> int:
    args = build_parser().parse_args()
    summary = run_loss_weight_sweep(args)
    print(f"recommended_strategy={summary['recommended_strategy']}")
    print(
        "stage2a_g_summary="
        + _path_relative_to_project(
            Path(args.artifact_root) / "stage2a_g_loss_weight_sweep_summary.json"
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
