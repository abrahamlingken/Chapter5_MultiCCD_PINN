"""Stage 2A formal forward validation runner."""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Configs.reference_benchmarks import get_reference_benchmark  # noqa: E402
    from Current.Configs.thermal_cases import get_thermal_case  # noqa: E402
    from Current.Evaluation.generate_ccd_synthetic_dataset import _load_model  # noqa: E402
    from Current.Evaluation.stage2a_fix_bc_boundary_audit import audit_boundary_only  # noqa: E402
    from Current.Evaluation.stage2a_fix_bc_micro_ray_eval import evaluate_micro_rays  # noqa: E402
    from Current.Solvers.Reference.pure_absorption_reference import build_reference_from_ray_table  # noqa: E402
    from Current.Training.formal_forward_helpers import (  # noqa: E402
        DEFAULT_PRESETS,
        REFERENCE_NAME,
        build_random_validation_ray_table,
    )
    from Current.Utils.error_metrics import relative_error_statistics  # noqa: E402
    from Current.Utils.infer_intensity_points import infer_intensity_points  # noqa: E402
    from Current.Utils.io_formats import load_json, load_ray_table_npz, save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Configs.reference_benchmarks import get_reference_benchmark  # noqa: E402
    from Current.Configs.thermal_cases import get_thermal_case  # noqa: E402
    from Current.Evaluation.generate_ccd_synthetic_dataset import _load_model  # noqa: E402
    from Current.Evaluation.stage2a_fix_bc_boundary_audit import audit_boundary_only  # noqa: E402
    from Current.Evaluation.stage2a_fix_bc_micro_ray_eval import evaluate_micro_rays  # noqa: E402
    from Current.Solvers.Reference.pure_absorption_reference import build_reference_from_ray_table  # noqa: E402
    from Current.Training.formal_forward_helpers import (  # noqa: E402
        DEFAULT_PRESETS,
        REFERENCE_NAME,
        build_random_validation_ray_table,
    )
    from Current.Utils.error_metrics import relative_error_statistics  # noqa: E402
    from Current.Utils.infer_intensity_points import infer_intensity_points  # noqa: E402
    from Current.Utils.io_formats import load_json, load_ray_table_npz, save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402


DEFAULT_CASE = "TH_A_PureAbsorption"
DEFAULT_RUN_NAME = "formal_fixbc2_v1"
DEFAULT_FIXBC_V2_RUN = "fix_bc_v2_weighted_balanced"
DEFAULT_OUTPUT_DIR = (
    get_artifacts_dir() / "Forward_Formal_Validation" / DEFAULT_CASE / DEFAULT_RUN_NAME
)


def _is_high_information_preset(preset_name: str) -> bool:
    return "HIGH" in str(preset_name).upper()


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


def _reference_dir(case_name: str, preset_name: str) -> Path:
    return get_artifacts_dir() / "Forward_Reference" / case_name / preset_name / REFERENCE_NAME


def _fixbc_root(case_name: str) -> Path:
    return get_artifacts_dir() / "Forward_BC_Fix_Study" / case_name / DEFAULT_FIXBC_V2_RUN


def _default_output_dir(case_name: str, run_name: str) -> Path:
    return get_artifacts_dir() / "Forward_Formal_Validation" / case_name / run_name


def _same_ray_metrics(predicted: np.ndarray, reference: np.ndarray) -> dict[str, float | int]:
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1)
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    diff = predicted - reference
    abs_diff = np.abs(diff)
    ref_norm = float(np.linalg.norm(reference))
    negative_count = int(np.count_nonzero(predicted < 0.0))
    above_one_count = int(np.count_nonzero(predicted > 1.0))
    size = max(1, int(predicted.size))
    summary = {
        "number_of_rays": int(predicted.size),
        "mean_abs_diff": float(np.mean(abs_diff)),
        "max_abs_diff": float(np.max(abs_diff)),
        "relative_l2": None if ref_norm <= 1.0e-12 else float(np.linalg.norm(diff) / ref_norm),
        "rmse": float(np.sqrt(np.mean(np.square(diff)))),
        "mean_signed_diff": float(np.mean(diff)),
        "q95_abs_diff": float(np.quantile(abs_diff, 0.95)),
        "negative_count": negative_count,
        "negative_fraction": float(negative_count / size),
        "count_above_1": above_one_count,
        "fraction_above_1": float(above_one_count / size),
        "min_prediction": float(np.min(predicted)),
        "max_prediction": float(np.max(predicted)),
    }
    summary.update(relative_error_statistics(predicted, reference))
    return summary


def compute_gate_decision(summary: dict[str, object]) -> dict[str, object]:
    boundary = summary["boundary_audit"]["overall"]
    micro = summary["micro_ray"]["overall"]
    preset_rows = summary["preset_rows"]
    boundedness = summary["boundedness_audit"]["aggregate"]
    fixbc_boundedness = summary["fixbc_v2_boundedness"]["aggregate"]

    minimum_conditions = {
        "inflow_boundary_rmse_lt_0p20": float(boundary["rmse"]) < 0.20,
        "inflow_boundary_q95_lt_0p40": float(boundary["q95"]) < 0.40,
        "short_path_mean_abs_diff_lt_0p10": float(micro["short_path_mean_abs_diff"]) < 0.10,
        "all_presets_relative_l2_below_baseline": all(
            float(row["relative_l2"]) < float(row["baseline_raw_relative_l2"]) for row in preset_rows
        ),
        "high_mean_abs_diff_not_worse_than_baseline_plus_5pct": all(
            (
                not _is_high_information_preset(str(row["preset_name"]))
                or float(row["mean_abs_diff"]) <= float(row["baseline_raw_mean_abs_diff"]) * 1.05
            )
            for row in preset_rows
        ),
        "negative_fraction_below_fixbc_v2": float(boundedness["mean_negative_fraction"])
        < float(fixbc_boundedness["mean_negative_fraction"]),
        "above_1_fraction_below_fixbc_v2": float(boundedness["mean_above_1_fraction"])
        < float(fixbc_boundedness["mean_above_1_fraction"]),
    }
    minimum_pass = all(minimum_conditions.values())

    thesis_conditions = {
        "inflow_boundary_rmse_lt_0p10": float(boundary["rmse"]) < 0.10,
        "inflow_boundary_q95_lt_0p20": float(boundary["q95"]) < 0.20,
        "inflow_boundary_mean_lt_0p05": float(boundary["mean"]) < 0.05,
        "short_path_mean_abs_diff_lt_0p05": float(micro["short_path_mean_abs_diff"]) < 0.05,
        "all_presets_relative_l2_lt_0p10": all(float(row["relative_l2"]) < 0.10 for row in preset_rows),
        "all_presets_mean_abs_diff_lt_0p08": all(float(row["mean_abs_diff"]) < 0.08 for row in preset_rows),
        "high_mean_abs_diff_not_worse_than_baseline": all(
            (
                not _is_high_information_preset(str(row["preset_name"]))
                or float(row["mean_abs_diff"]) <= float(row["baseline_raw_mean_abs_diff"])
            )
            for row in preset_rows
        ),
        "negative_fraction_near_zero": float(boundedness["mean_negative_fraction"]) <= 0.001,
        "above_1_fraction_near_zero": float(boundedness["mean_above_1_fraction"]) <= 0.001,
        "seed_stability_available": False,
    }
    thesis_pass = all(thesis_conditions.values())
    return {
        "minimum_formal_candidate_gate": {
            "status": "PASS" if minimum_pass else "FAIL",
            "conditions": minimum_conditions,
        },
        "thesis_grade_forward_gate": {
            "status": "PASS" if thesis_pass else "FAIL",
            "conditions": thesis_conditions,
        },
        "seed_stability": "unavailable_single_seed",
    }


def _write_per_ray_csv(
    path: Path,
    *,
    ray_table: dict[str, np.ndarray],
    path_length: np.ndarray,
    i_ref: np.ndarray,
    i_raw: np.ndarray,
) -> None:
    rows: list[dict[str, object]] = []
    for idx in range(int(i_ref.size)):
        diff = float(i_raw[idx] - i_ref[idx])
        rows.append(
            {
                "index": idx,
                "camera_id": int(ray_table["camera_id"][idx]),
                "pixel_id": int(ray_table["pixel_id"][idx]),
                "ray_id": int(ray_table["ray_id"][idx]),
                "surface_id": int(ray_table["surface_id"][idx]),
                "rb_x": float(ray_table["rb_x"][idx]),
                "rb_y": float(ray_table["rb_y"][idx]),
                "rb_z": float(ray_table["rb_z"][idx]),
                "dir_x": float(ray_table["dir_x"][idx]),
                "dir_y": float(ray_table["dir_y"][idx]),
                "dir_z": float(ray_table["dir_z"][idx]),
                "theta": float(ray_table["theta"][idx]),
                "phi": float(ray_table["phi"][idx]),
                "path_length": float(path_length[idx]),
                "I_ref": float(i_ref[idx]),
                "I_raw_formal": float(i_raw[idx]),
                "signed_diff": diff,
                "abs_diff": abs(diff),
            }
        )
    _write_csv(path, rows)


def _evaluate_same_ray_preset(
    *,
    model,
    device: torch.device,
    case_name: str,
    preset_name: str,
    outdir: Path,
) -> tuple[dict[str, object], np.ndarray]:
    reference_dir = _reference_dir(case_name, preset_name)
    ray_table = load_ray_table_npz(
        get_artifacts_dir() / "CCD_Synthetic" / case_name / preset_name / "ray_table.npz"
    )
    coords = np.column_stack(
        [
            np.asarray(ray_table["rb_x"], dtype=np.float64),
            np.asarray(ray_table["rb_y"], dtype=np.float64),
            np.asarray(ray_table["rb_z"], dtype=np.float64),
            np.asarray(ray_table["theta"], dtype=np.float64),
            np.asarray(ray_table["phi"], dtype=np.float64),
        ]
    )
    i_ref = np.asarray(np.load(reference_dir / "I_ref.npy"), dtype=np.float64).reshape(-1)
    path_length = np.asarray(
        np.load(reference_dir / "path_length.npy"), dtype=np.float64
    ).reshape(-1)
    i_raw = infer_intensity_points(model, coords, device=device, batch_size=4096)
    summary = _same_ray_metrics(i_raw, i_ref)
    baseline_raw = load_json(reference_dir / "comparison_summary_raw_vs_ref.json")
    fixbc_summary = load_json(
        _fixbc_root(case_name)
        / preset_name
        / "comparison_summary_raw_fixbc_vs_ref.json"
    )
    summary.update(
        {
            "comparison_kind": "raw_formal_vs_ref",
            "case_name": case_name,
            "preset_name": preset_name,
            "reference_dir": _path_relative_to_project(reference_dir),
            "baseline_raw_relative_l2": baseline_raw["relative_l2"],
            "fixbc_v2_raw_relative_l2": fixbc_summary["fixbc_raw_relative_l2"],
            "relative_l2_improvement_vs_baseline": float(
                baseline_raw["relative_l2"] - summary["relative_l2"]
            ),
            "relative_l2_improvement_vs_fixbc_v2": float(
                fixbc_summary["fixbc_raw_relative_l2"] - summary["relative_l2"]
            ),
            "baseline_raw_mean_abs_diff": baseline_raw["mean_abs_diff"],
            "fixbc_v2_raw_mean_abs_diff": fixbc_summary["fixbc_raw_mean_abs_diff"],
            "mean_abs_diff_improvement_vs_baseline": float(
                baseline_raw["mean_abs_diff"] - summary["mean_abs_diff"]
            ),
            "mean_abs_diff_improvement_vs_fixbc_v2": float(
                fixbc_summary["fixbc_raw_mean_abs_diff"] - summary["mean_abs_diff"]
            ),
            "baseline_count_above_1": baseline_raw["count_above_1"],
            "fixbc_v2_count_above_1": fixbc_summary["fixbc_count_above_1"],
            "baseline_negative_count": baseline_raw["negative_prediction_count"],
            "fixbc_v2_negative_count": fixbc_summary["fixbc_negative_prediction_count"],
        }
    )
    csv_path = outdir / preset_name / "per_ray_comparison_raw_formal_vs_ref.csv"
    json_path = outdir / preset_name / "comparison_summary_raw_formal_vs_ref.json"
    _write_per_ray_csv(
        csv_path,
        ray_table=ray_table,
        path_length=path_length,
        i_ref=i_ref,
        i_raw=i_raw,
    )
    save_json(summary, json_path)
    summary["per_ray_csv_path"] = _path_relative_to_project(csv_path)
    summary["summary_json_path"] = _path_relative_to_project(json_path)
    return summary, i_raw


def _evaluate_random_validation(
    *,
    model,
    device: torch.device,
    case_name: str,
    wavelength_nm: float,
    radiance_mode: str,
    n_rays: int,
    seed: int,
    outdir: Path,
) -> tuple[dict[str, object], np.ndarray]:
    case_config = get_thermal_case(case_name)
    benchmark_config = get_reference_benchmark(REFERENCE_NAME)
    ray_table = build_random_validation_ray_table(
        n_rays=n_rays, seed=seed, case_name=case_name
    )
    reference_result = build_reference_from_ray_table(
        ray_table,
        benchmark_config=benchmark_config,
        case_config=case_config,
        wavelength_nm=float(wavelength_nm),
        radiance_mode=str(radiance_mode),
    )
    coords = np.column_stack(
        [
            np.asarray(ray_table["rb_x"], dtype=np.float64),
            np.asarray(ray_table["rb_y"], dtype=np.float64),
            np.asarray(ray_table["rb_z"], dtype=np.float64),
            np.asarray(ray_table["theta"], dtype=np.float64),
            np.asarray(ray_table["phi"], dtype=np.float64),
        ]
    )
    i_ref = np.asarray(reference_result.values, dtype=np.float64).reshape(-1)
    i_raw = infer_intensity_points(model, coords, device=device, batch_size=4096)
    path_length = np.asarray(reference_result.path_length, dtype=np.float64).reshape(-1)
    summary = _same_ray_metrics(i_raw, i_ref)
    summary.update(
        {
            "comparison_kind": "random_validation_rays",
            "case_name": case_name,
            "path_length_mean": float(np.mean(path_length)),
            "path_length_q95": float(np.quantile(path_length, 0.95)),
        }
    )
    csv_path = outdir / "random_ray_validation.csv"
    _write_per_ray_csv(
        csv_path,
        ray_table=ray_table,
        path_length=path_length,
        i_ref=i_ref,
        i_raw=i_raw,
    )
    save_json(summary, outdir / "random_ray_validation_summary.json")
    return summary, i_raw


def _save_figure(
    fig,
    stem: Path,
    *,
    manifest: list[dict[str, object]],
    data_source: str,
    caption_zh: str,
    caption_en: str,
) -> None:
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    fig.tight_layout()
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    manifest.append(
        {
            "figure_name": png_path.name,
            "png_path": _path_relative_to_project(png_path),
            "pdf_path": _path_relative_to_project(pdf_path),
            "data_source": data_source,
            "caption_zh": caption_zh,
            "caption_en": caption_en,
            "stage_status": "formal_forward_candidate_only",
            "interpretation_warning": "Raw validation figure only. Passing one metric does not imply thesis-grade measurement.",
        }
    )


def _build_figures(
    *,
    outdir: Path,
    summary: dict[str, object],
    training_monitor_history: list[dict[str, object]],
) -> list[dict[str, object]]:
    figure_dir = ensure_dir(outdir / "figures")
    docs_figure_dir = ensure_dir(PROJECT_ROOT / "docs" / "figures" / "stage2a_formal_forward")
    manifest: list[dict[str, object]] = []
    boundary = summary["boundary_audit"]["overall"]
    preset_rows = summary["preset_rows"]
    micro = summary["micro_ray"]["by_category"]
    boundedness_rows = summary["boundedness_audit"]["rows"]
    gate = summary["gate_decision"]

    fig = plt.figure(figsize=(8, 4.5))
    plt.bar(["mean", "rmse", "q95"], [boundary["mean"], boundary["rmse"], boundary["q95"]], color=["#2b7", "#58a", "#d86"])
    plt.axhline(0.20, color="black", linestyle="--", linewidth=1.0)
    plt.title("Formal boundary inflow metrics")
    _save_figure(fig, figure_dir / "formal_boundary_inflow_histogram", manifest=manifest, data_source="boundary_audit_summary.json", caption_zh="Formal candidate inflow boundary metrics.", caption_en="Formal candidate inflow boundary metrics.")

    fig = plt.figure(figsize=(9, 4.5))
    surface_rows = summary["boundary_audit"]["by_surface"]
    plt.bar([row["surface"] for row in surface_rows], [row["mean"] for row in surface_rows], color="#5b8ff9")
    plt.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    plt.title("Formal inflow prediction by surface")
    _save_figure(fig, figure_dir / "formal_boundary_by_surface", manifest=manifest, data_source="boundary_audit_by_surface.csv", caption_zh="Formal candidate inflow mean by surface.", caption_en="Formal candidate inflow mean by surface.")

    fig = plt.figure(figsize=(10, 4.5))
    plt.bar([row["category"] for row in micro], [row["mean_abs_diff"] for row in micro], color="#73c0de")
    plt.axhline(0.10, color="black", linestyle="--", linewidth=1.0)
    plt.xticks(rotation=15)
    plt.title("Formal micro-ray mean_abs_diff")
    _save_figure(fig, figure_dir / "formal_micro_ray_raw_vs_ref", manifest=manifest, data_source="micro_ray_comparison.json", caption_zh="Formal candidate micro-ray mean absolute difference by category.", caption_en="Formal candidate micro-ray mean absolute difference by category.")

    short_path = next(row for row in micro if row["category"] == "short_path")
    fig = plt.figure(figsize=(6.5, 4.5))
    plt.bar(["mean_raw", "mean_ref", "mean_abs_diff"], [short_path["mean_raw"], short_path["mean_ref"], short_path["mean_abs_diff"]], color=["#ee6666", "#91cc75", "#fac858"])
    plt.title("Formal short-path focus")
    _save_figure(fig, figure_dir / "formal_short_path_focus", manifest=manifest, data_source="micro_ray_comparison.json", caption_zh="Formal candidate short-path focus.", caption_en="Formal candidate short-path focus.")

    fig = plt.figure(figsize=(8, 4.5))
    plt.bar([row["preset_name"] for row in preset_rows], [row["relative_l2"] for row in preset_rows], color="#5470c6")
    plt.axhline(0.10, color="black", linestyle="--", linewidth=1.0)
    plt.xticks(rotation=15)
    plt.title("Formal raw-vs-reference relative_l2")
    _save_figure(fig, figure_dir / "formal_low_mid_high_relative_l2", manifest=manifest, data_source="comparison_summary_raw_formal_vs_ref.json", caption_zh="Formal candidate relative L2 across LOW/MID/HIGH.", caption_en="Formal candidate relative L2 across LOW/MID/HIGH.")

    fig = plt.figure(figsize=(8, 4.5))
    plt.bar([row["preset_name"] for row in preset_rows], [row["mean_abs_diff"] for row in preset_rows], color="#91cc75")
    plt.axhline(0.08, color="black", linestyle="--", linewidth=1.0)
    plt.xticks(rotation=15)
    plt.title("Formal raw-vs-reference mean_abs_diff")
    _save_figure(fig, figure_dir / "formal_mean_abs_diff_overview", manifest=manifest, data_source="comparison_summary_raw_formal_vs_ref.json", caption_zh="Formal candidate mean absolute difference across LOW/MID/HIGH.", caption_en="Formal candidate mean absolute difference across LOW/MID/HIGH.")

    fig = plt.figure(figsize=(8, 4.5))
    plt.bar([row["name"] for row in boundedness_rows], [row["fraction_above_1"] + row["negative_fraction"] for row in boundedness_rows], color="#fc8452")
    plt.xticks(rotation=15)
    plt.title("Formal boundedness violations")
    _save_figure(fig, figure_dir / "formal_boundedness_violation", manifest=manifest, data_source="boundedness_audit_summary.json", caption_zh="Formal candidate boundedness violations.", caption_en="Formal candidate boundedness violations.")

    fig = plt.figure(figsize=(7, 4.5))
    values = [
        1.0 if gate["minimum_formal_candidate_gate"]["status"] == "PASS" else 0.0,
        1.0 if gate["thesis_grade_forward_gate"]["status"] == "PASS" else 0.0,
    ]
    plt.bar(["minimum_gate", "thesis_gate"], values, color=["#91cc75", "#ee6666"])
    plt.ylim(0.0, 1.2)
    plt.title("Formal gate dashboard")
    _save_figure(fig, figure_dir / "formal_gate_dashboard", manifest=manifest, data_source="gate_decision.json", caption_zh="Formal candidate gate dashboard.", caption_en="Formal candidate gate dashboard.")

    if training_monitor_history:
        labels = [str(item["label"]) for item in training_monitor_history]
        fig = plt.figure(figsize=(8, 4.5))
        plt.plot(labels, [float(item["boundary_monitor"]["overall"]["rmse"]) for item in training_monitor_history], marker="o", label="inflow_rmse")
        plt.plot(labels, [float(item["short_path_monitor"]["mean_abs_diff"]) for item in training_monitor_history], marker="s", label="short_path_abs")
        plt.xticks(rotation=15)
        plt.legend()
        plt.title("Training monitor validation metrics")
        _save_figure(fig, figure_dir / "training_monitor_validation_metrics", manifest=manifest, data_source="training_monitor_history.json", caption_zh="Training monitor snapshots over the formal run.", caption_en="Training monitor snapshots over the formal run.")

    for item in manifest:
        shutil.copy2(PROJECT_ROOT / item["png_path"], docs_figure_dir / Path(str(item["png_path"])).name)
        shutil.copy2(PROJECT_ROOT / item["pdf_path"], docs_figure_dir / Path(str(item["pdf_path"])).name)
    return manifest


def _review_report(summary: dict[str, object]) -> str:
    gate = summary["gate_decision"]
    lines = [
        "# Stage 2A formal forward candidate gate report",
        "",
        "## 1. Current stage",
        "",
        "This result is a formal forward candidate study, not a thesis-grade final forward solution and not formal inverse.",
        "",
        "## 2. Boundary audit",
        "",
        f"- inflow mean: `{summary['boundary_audit']['overall']['mean']:.6f}`",
        f"- inflow rmse: `{summary['boundary_audit']['overall']['rmse']:.6f}`",
        f"- inflow q95: `{summary['boundary_audit']['overall']['q95']:.6f}`",
        "",
        "## 3. Micro-ray audit",
        "",
        f"- short_path mean_abs_diff: `{summary['micro_ray']['overall']['short_path_mean_abs_diff']:.6f}`",
        f"- near_tangent mean_signed_diff: `{summary['micro_ray']['overall']['near_tangent_path_mean_signed_diff']:.6f}`",
        "",
        "## 4. LOW / MID / HIGH",
        "",
        "| preset | formal mean_relative_error | formal max_relative_error | formal relative_rmse | formal relative_l2 | baseline relative_l2 | fixbc_v2 relative_l2 | formal mean_abs_diff | baseline mean_abs_diff | fixbc_v2 mean_abs_diff |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["preset_rows"]:
        lines.append(
            f"| {row['preset_name']} | {row['mean_relative_error']:.6f} | {row['max_relative_error']:.6f} | {row['relative_rmse']:.6f} | {row['relative_l2']:.6f} | {row['baseline_raw_relative_l2']:.6f} | {row['fixbc_v2_raw_relative_l2']:.6f} | {row['mean_abs_diff']:.6f} | {row['baseline_raw_mean_abs_diff']:.6f} | {row['fixbc_v2_raw_mean_abs_diff']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## 5. Gate decision",
            "",
            f"- minimum formal-candidate gate: `{gate['minimum_formal_candidate_gate']['status']}`",
            f"- thesis-grade forward gate: `{gate['thesis_grade_forward_gate']['status']}`",
            "",
            "## 6. Current limits",
            "",
            "- All validation remains raw-only; contracted / clip / bridge are excluded from success criteria.",
            "- Single-seed evidence can at most support a single-seed formal candidate.",
            "- If the thesis-grade forward gate fails, the project must not generate thesis-grade I_mea or enter formal inverse.",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Stage 2A formal forward validation.")
    parser.add_argument("--case", default=DEFAULT_CASE)
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--presets", nargs="*", default=list(DEFAULT_PRESETS))
    parser.add_argument("--outdir", default=None)
    parser.add_argument("--random-rays", type=int, default=2048)
    parser.add_argument("--random-seed", type=int, default=57)
    parser.add_argument("--make-figures", action="store_true")
    return parser


def run_formal_forward_validation(args: argparse.Namespace) -> dict[str, object]:
    case_name = str(args.case)
    outdir = ensure_dir(
        Path(args.outdir) if args.outdir else _default_output_dir(case_name, str(args.run_name))
    )
    checkpoint_path = Path(args.checkpoint)
    run_dir = checkpoint_path.parent
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, model_artifact_type = _load_model(checkpoint_path, device)
    physics_config = load_json(run_dir / "physics_config.json")
    training_monitor_history = []
    monitor_path = run_dir / "training_monitor_history.json"
    if monitor_path.exists():
        training_monitor_history = load_json(monitor_path)

    boundary_summary = audit_boundary_only(
        checkpoint_path=checkpoint_path,
        case_name=case_name,
        outdir=outdir,
        n_boundary_samples=120000,
        sampling_seed=48,
    )
    micro_summary = evaluate_micro_rays(
        checkpoint_path=checkpoint_path,
        case_name=case_name,
        reference_name=REFERENCE_NAME,
        outdir=outdir,
    )

    preset_rows: list[dict[str, object]] = []
    for preset_name in args.presets:
        summary, _ = _evaluate_same_ray_preset(
            model=model,
            device=device,
            case_name=case_name,
            preset_name=str(preset_name),
            outdir=outdir,
        )
        preset_rows.append(summary)

    random_summary, _ = _evaluate_random_validation(
        model=model,
        device=device,
        case_name=case_name,
        wavelength_nm=float(physics_config["wavelength_nm"]),
        radiance_mode=str(physics_config["radiance_mode"]),
        n_rays=int(args.random_rays),
        seed=int(args.random_seed),
        outdir=outdir,
    )

    boundedness_rows = [
        {
            "name": "boundary_inflow",
            "negative_fraction": float(boundary_summary["overall"]["negative_fraction"]),
            "fraction_above_1": float(boundary_summary["overall"]["fraction_above_1"]),
        },
        {
            "name": "micro_rays",
            "negative_fraction": float(micro_summary["overall"]["negative_fraction"]),
            "fraction_above_1": float(micro_summary["overall"]["fraction_above_1"]),
        },
        {
            "name": "random_validation_rays",
            "negative_fraction": float(random_summary["negative_fraction"]),
            "fraction_above_1": float(random_summary["fraction_above_1"]),
        },
    ]
    for row in preset_rows:
        boundedness_rows.append(
            {
                "name": str(row["preset_name"]),
                "negative_fraction": float(row["negative_fraction"]),
                "fraction_above_1": float(row["fraction_above_1"]),
            }
        )
    boundedness_summary = {
        "rows": boundedness_rows,
        "aggregate": {
            "mean_negative_fraction": float(np.mean([row["negative_fraction"] for row in boundedness_rows])),
            "mean_above_1_fraction": float(np.mean([row["fraction_above_1"] for row in boundedness_rows])),
        },
    }
    save_json(boundedness_summary, outdir / "boundedness_audit_summary.json")

    fixbc_summary = load_json(
        get_artifacts_dir() / "Forward_BC_Fix_Study" / case_name / "stage2a_fix_bc_summary.json"
    )
    fixbc_negative_fractions: list[float] = []
    fixbc_above_one_fractions: list[float] = []
    for row in fixbc_summary["preset_rows"]:
        fixbc_row = load_json(
            _fixbc_root(case_name)
            / row["preset_name"]
            / "comparison_summary_raw_fixbc_vs_ref.json"
        )
        fixbc_negative_fractions.append(float(fixbc_row["negative_prediction_count"]) / max(1, int(fixbc_row["number_of_rays"])))
        fixbc_above_one_fractions.append(float(fixbc_row["fraction_above_1"]))
    fixbc_v2_boundedness = {
        "aggregate": {
            "mean_negative_fraction": float(np.mean(fixbc_negative_fractions)),
            "mean_above_1_fraction": float(np.mean(fixbc_above_one_fractions)),
        }
    }

    seed_stability = {
        "status": "unavailable_single_seed",
        "notes": ["Only one formal seed was executed in this reduced formal candidate run."],
    }
    save_json(seed_stability, outdir / "seed_stability_summary.json")

    summary = {
        "stage": "Stage 2A.Forward-Formalization",
        "case_name": case_name,
        "run_name": str(args.run_name),
        "checkpoint_path": _path_relative_to_project(checkpoint_path),
        "model_artifact_type": model_artifact_type,
        "boundary_audit": boundary_summary,
        "micro_ray": micro_summary,
        "preset_rows": preset_rows,
        "random_validation": random_summary,
        "boundedness_audit": boundedness_summary,
        "fixbc_v2_boundedness": fixbc_v2_boundedness,
        "seed_stability": seed_stability,
        "notes": [
            "All validation uses raw output only.",
            "Independent reference and path-length logic are reused without modification.",
            "If only the minimum gate passes, this remains a formal forward candidate rather than a thesis-grade final forward solution.",
        ],
    }
    gate = compute_gate_decision(summary)
    summary["gate_decision"] = gate
    save_json(gate, outdir / "gate_decision.json")
    report_path = outdir / "gate_decision_report.md"
    report_path.write_text(_review_report(summary), encoding="utf-8")

    csv_rows = []
    for row in preset_rows:
        csv_rows.append(
            {
                "preset_name": row["preset_name"],
                "mean_relative_error": row["mean_relative_error"],
                "max_relative_error": row["max_relative_error"],
                "relative_rmse": row["relative_rmse"],
                "relative_error_valid_count": row["relative_error_valid_count"],
                "relative_error_valid_fraction": row["relative_error_valid_fraction"],
                "relative_l2": row["relative_l2"],
                "mean_abs_diff": row["mean_abs_diff"],
                "baseline_raw_relative_l2": row["baseline_raw_relative_l2"],
                "fixbc_v2_raw_relative_l2": row["fixbc_v2_raw_relative_l2"],
                "baseline_raw_mean_abs_diff": row["baseline_raw_mean_abs_diff"],
                "fixbc_v2_raw_mean_abs_diff": row["fixbc_v2_raw_mean_abs_diff"],
                "count_above_1": row["count_above_1"],
                "negative_count": row["negative_count"],
            }
        )
    _write_csv(outdir / "formal_forward_validation_summary.csv", csv_rows)
    save_json(summary, outdir / "formal_forward_validation_summary.json")

    if args.make_figures:
        figure_manifest = _build_figures(
            outdir=outdir,
            summary=summary,
            training_monitor_history=training_monitor_history,
        )
    else:
        figure_manifest = []
    save_json(figure_manifest, outdir / "formal_forward_figure_manifest.json")
    return summary


def main() -> int:
    args = build_parser().parse_args()
    summary = run_formal_forward_validation(args)
    print(
        "minimum_formal_candidate_gate="
        + summary["gate_decision"]["minimum_formal_candidate_gate"]["status"]
    )
    print(
        "thesis_grade_forward_gate="
        + summary["gate_decision"]["thesis_grade_forward_gate"]["status"]
    )
    target_dir = (
        Path(args.outdir)
        if args.outdir
        else _default_output_dir(str(args.case), str(args.run_name))
    )
    print(
        "formal_forward_validation="
        + _path_relative_to_project(target_dir / "formal_forward_validation_summary.json")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
