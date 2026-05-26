"""Build a Chapter 5 forward-review figure pack in a Chapter 4-like style."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]
ARTIFACT_ROOT = PROJECT_ROOT / "Artifacts" / "Forward_Formal_Validation" / "TH_A_PureAbsorption"
RESULT_ROOT = PROJECT_ROOT / "Results" / "Chapter5_Forward_Formal" / "TH_A_PureAbsorption"
DOC_FIGURE_ROOT = PROJECT_ROOT / "docs" / "figures" / "chapter5_forward_review"
DEFAULT_CASE = "TH_A_PureAbsorption"
DEFAULT_REPRESENTATIVE_PRESETS = [
    "GI_LOW_INFO_4CAM_16x16",
    "GI_MID_INFO_8CAM_24x24",
    "GI_HIGH_INFO_12CAM_32x32",
]


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def ensure_clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _path_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _load_csv_rows(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows: list[dict[str, object]] = []
        for row in reader:
            parsed: dict[str, object] = {}
            for key, value in row.items():
                if value is None:
                    parsed[key] = value
                    continue
                if key in {"preset_name", "comparison_kind", "case_name", "reference_dir", "summary_json_path", "per_ray_csv_path"}:
                    parsed[key] = value
                    continue
                try:
                    if key in {"index", "camera_id", "pixel_id", "ray_id", "surface_id", "negative_count", "count_above_1", "number_of_rays"}:
                        parsed[key] = int(value)
                    else:
                        parsed[key] = float(value)
                except ValueError:
                    parsed[key] = value
            rows.append(parsed)
    return rows


def _completed_runs() -> list[tuple[str, Path, Path]]:
    runs: list[tuple[str, Path, Path]] = []
    if not ARTIFACT_ROOT.exists():
        return runs
    for run_dir in sorted(ARTIFACT_ROOT.iterdir()):
        if not run_dir.is_dir():
            continue
        summary_path = run_dir / "formal_forward_validation_summary.json"
        result_dir = RESULT_ROOT / run_dir.name / "seed_000"
        if not summary_path.exists():
            continue
        if not (result_dir / "training_info.json").exists():
            continue
        if not (result_dir / "checkpoint_selection_summary.json").exists():
            continue
        runs.append((run_dir.name, run_dir, result_dir))
    return runs


def _run_score(summary: dict) -> float:
    preset_rows = summary.get("preset_rows", [])
    if not preset_rows:
        return math.inf
    mean_relative_l2 = float(np.mean([float(row["relative_l2"]) for row in preset_rows]))
    mean_abs_diff = float(np.mean([float(row["mean_abs_diff"]) for row in preset_rows]))
    boundary_rmse = float(summary["boundary_audit"]["overall"]["rmse"])
    short_path = float(summary["micro_ray"]["overall"]["short_path_mean_abs_diff"])
    random_relative_l2 = float(summary["random_validation"]["relative_l2"])
    return mean_relative_l2 + 0.20 * mean_abs_diff + 0.10 * boundary_rmse + 0.10 * short_path + 0.05 * random_relative_l2


def select_run(run_name: str | None) -> tuple[str, Path, Path, dict]:
    runs = _completed_runs()
    if not runs:
        raise FileNotFoundError("No completed formal forward validation runs were found.")
    if run_name and run_name.lower() not in {"auto", "best"}:
        for name, artifact_dir, result_dir in runs:
            if name == run_name:
                return name, artifact_dir, result_dir, read_json(artifact_dir / "formal_forward_validation_summary.json")
        raise FileNotFoundError(f"Requested run {run_name!r} was not found among completed formal runs.")

    scored: list[tuple[float, str, Path, Path, dict]] = []
    for name, artifact_dir, result_dir in runs:
        summary = read_json(artifact_dir / "formal_forward_validation_summary.json")
        scored.append((_run_score(summary), name, artifact_dir, result_dir, summary))
    scored.sort(key=lambda item: (item[0], item[1]))
    _, name, artifact_dir, result_dir, summary = scored[0]
    return name, artifact_dir, result_dir, summary


def _representative_camera(rows: list[dict[str, object]]) -> int:
    camera_ids = sorted({int(row["camera_id"]) for row in rows})
    if not camera_ids:
        raise ValueError("No camera rows available.")
    if 0 in camera_ids:
        return 0
    return camera_ids[0]


def _build_sparse_panel(rows: list[dict[str, object]], height: int, width: int, key: str) -> np.ndarray:
    panel = np.full((height, width), np.nan, dtype=np.float64)
    for row in rows:
        pixel_id = int(row["pixel_id"])
        rr = pixel_id // width
        cc = pixel_id % width
        if 0 <= rr < height and 0 <= cc < width:
            panel[rr, cc] = float(row[key])
    return panel


def _masked_cmap(name: str, bad_color: str = "#d9d9d9"):
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad(color=bad_color)
    return cmap


def _save_figure(fig: plt.Figure, base_path: Path, manifest: list[dict[str, object]], caption_zh: str, data_source: str) -> None:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    png_path = base_path.with_suffix(".png")
    pdf_path = base_path.with_suffix(".pdf")
    fig.savefig(png_path, bbox_inches="tight", facecolor="white", dpi=300)
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    manifest.append(
        {
            "figure_name": base_path.name,
            "png_path": _path_relative(png_path),
            "pdf_path": _path_relative(pdf_path),
            "data_source": data_source,
            "caption_zh": caption_zh,
            "caption_en": "",
            "stage_status": "review_only",
            "interpretation_warning": "Sparse panels reflect the geometry-isolated observation contract rather than full dense CCD fill.",
        }
    )


def _plot_representative_panels(
    run_name: str,
    artifact_dir: Path,
    outdir: Path,
    manifest: list[dict[str, object]],
) -> dict[str, int]:
    figure_dir = outdir / "figures"
    representative_cameras: dict[str, int] = {}
    rows_meta: list[tuple[str, int, np.ndarray, np.ndarray, np.ndarray, int]] = []
    value_min = math.inf
    value_max = -math.inf
    err_max = 0.0

    for preset_name in DEFAULT_REPRESENTATIVE_PRESETS:
        csv_path = artifact_dir / preset_name / "per_ray_comparison_raw_formal_vs_ref.csv"
        dataset_summary = read_json(
            PROJECT_ROOT / "Artifacts" / "CCD_Synthetic" / DEFAULT_CASE / preset_name / "dataset_summary.json"
        )
        height, width = [int(v) for v in dataset_summary["resolution"]]
        rows = _load_csv_rows(csv_path)
        camera_id = _representative_camera(rows)
        representative_cameras[preset_name] = camera_id
        camera_rows = [row for row in rows if int(row["camera_id"]) == camera_id]
        ref_panel = _build_sparse_panel(camera_rows, height, width, "I_ref")
        pred_panel = _build_sparse_panel(camera_rows, height, width, "I_raw_formal")
        err_panel = np.abs(pred_panel - ref_panel)
        finite_values = np.concatenate(
            [np.asarray(ref_panel[np.isfinite(ref_panel)]), np.asarray(pred_panel[np.isfinite(pred_panel)])]
        )
        if finite_values.size:
            value_min = min(value_min, float(np.min(finite_values)))
            value_max = max(value_max, float(np.max(finite_values)))
        finite_err = err_panel[np.isfinite(err_panel)]
        if finite_err.size:
            err_max = max(err_max, float(np.max(finite_err)))
        rows_meta.append((preset_name, camera_id, ref_panel, pred_panel, err_panel, len(camera_rows)))

    fig, axes = plt.subplots(3, 3, figsize=(10.8, 9.8), constrained_layout=True)
    cmap_field = _masked_cmap("inferno")
    cmap_err = _masked_cmap("Reds")
    for row_idx, (preset_name, camera_id, ref_panel, pred_panel, err_panel, ray_count) in enumerate(rows_meta):
        panels = [
            ("Reference", ref_panel, cmap_field, value_min, value_max),
            ("PINN Raw", pred_panel, cmap_field, value_min, value_max),
            ("Absolute Error", err_panel, cmap_err, 0.0, err_max if err_max > 0.0 else 1.0),
        ]
        for col_idx, (title, data, cmap, low, high) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            im = ax.imshow(np.ma.masked_invalid(data), origin="lower", cmap=cmap, vmin=low, vmax=high)
            if row_idx == 0:
                ax.set_title(title)
            if col_idx == 0:
                ax.text(
                    0.03,
                    0.03,
                    f"{preset_name}\ncamera {camera_id}\nvalid rays={ray_count}",
                    transform=ax.transAxes,
                    color="white",
                    fontsize=9,
                    va="bottom",
                    ha="left",
                    bbox={"facecolor": "black", "alpha": 0.25, "pad": 4},
                )
            ax.set_xlabel("pixel col")
            ax.set_ylabel("pixel row")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    _save_figure(
        fig,
        figure_dir / "chapter5_forward_representative_panels",
        manifest=manifest,
        caption_zh=f"Representative sparse CCD panels for {run_name}, shown as reference / raw PINN / absolute error.",
        data_source="per_ray_comparison_raw_formal_vs_ref.csv + dataset_summary.json",
    )
    return representative_cameras


def _plot_pathlength_profiles(
    artifact_dir: Path,
    outdir: Path,
    manifest: list[dict[str, object]],
    representative_cameras: dict[str, int],
) -> None:
    figure_dir = outdir / "figures"
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), constrained_layout=True)
    for ax, preset_name in zip(axes, DEFAULT_REPRESENTATIVE_PRESETS):
        rows = _load_csv_rows(artifact_dir / preset_name / "per_ray_comparison_raw_formal_vs_ref.csv")
        camera_id = representative_cameras[preset_name]
        camera_rows = [row for row in rows if int(row["camera_id"]) == camera_id]
        camera_rows.sort(key=lambda row: float(row["path_length"]))
        path = np.asarray([float(row["path_length"]) for row in camera_rows], dtype=np.float64)
        ref = np.asarray([float(row["I_ref"]) for row in camera_rows], dtype=np.float64)
        pred = np.asarray([float(row["I_raw_formal"]) for row in camera_rows], dtype=np.float64)
        ax.plot(path, ref, "--", linewidth=2.0, label="Reference")
        ax.plot(path, pred, linewidth=2.0, label="PINN Raw")
        ax.set_title(f"{preset_name}\ncamera {camera_id}")
        ax.set_xlabel("Path length")
        ax.set_ylabel("Normalized radiance")
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False)
    _save_figure(
        fig,
        figure_dir / "chapter5_forward_pathlength_profiles",
        manifest=manifest,
        caption_zh="Reference and PINN raw curves sorted by path length for representative cameras.",
        data_source="per_ray_comparison_raw_formal_vs_ref.csv",
    )


def _plot_gi_mid_error_grid(
    artifact_dir: Path,
    outdir: Path,
    manifest: list[dict[str, object]],
) -> None:
    figure_dir = outdir / "figures"
    preset_name = "GI_MID_INFO_8CAM_24x24"
    rows = _load_csv_rows(artifact_dir / preset_name / "per_ray_comparison_raw_formal_vs_ref.csv")
    dataset_summary = read_json(
        PROJECT_ROOT / "Artifacts" / "CCD_Synthetic" / DEFAULT_CASE / preset_name / "dataset_summary.json"
    )
    height, width = [int(v) for v in dataset_summary["resolution"]]
    camera_ids = sorted({int(row["camera_id"]) for row in rows})
    err_panels: list[np.ndarray] = []
    err_max = 0.0
    for camera_id in camera_ids:
        camera_rows = [row for row in rows if int(row["camera_id"]) == camera_id]
        err_panel = _build_sparse_panel(camera_rows, height, width, "abs_diff")
        err_panels.append(err_panel)
        finite_err = err_panel[np.isfinite(err_panel)]
        if finite_err.size:
            err_max = max(err_max, float(np.max(finite_err)))

    ncols = 4
    nrows = int(math.ceil(len(camera_ids) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11.2, 2.8 * nrows), constrained_layout=True)
    axes_array = np.atleast_1d(axes).ravel()
    cmap_err = _masked_cmap("Reds")
    for ax, camera_id, err_panel in zip(axes_array, camera_ids, err_panels):
        im = ax.imshow(np.ma.masked_invalid(err_panel), origin="lower", cmap=cmap_err, vmin=0.0, vmax=err_max if err_max > 0 else 1.0)
        ax.set_title(f"camera {camera_id}")
        ax.set_xlabel("pixel col")
        ax.set_ylabel("pixel row")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    for ax in axes_array[len(camera_ids):]:
        ax.axis("off")
    _save_figure(
        fig,
        figure_dir / "chapter5_forward_gi_mid_error_grid",
        manifest=manifest,
        caption_zh="All-camera absolute-error heatmaps for the GI_MID preset.",
        data_source="GI_MID_INFO_8CAM_24x24/per_ray_comparison_raw_formal_vs_ref.csv",
    )


def _stage_progression_metrics(formal_summary: dict) -> dict[str, dict[str, float]]:
    baseline_boundary = read_json(
        PROJECT_ROOT
        / "Artifacts"
        / "Forward_Mismatch_Diagnosis"
        / DEFAULT_CASE
        / "stage2a_f_readonly_supplement"
        / "boundary_audit_summary.json"
    )
    baseline_micro = read_json(
        PROJECT_ROOT
        / "Artifacts"
        / "Forward_Mismatch_Diagnosis"
        / DEFAULT_CASE
        / "stage2a_f_readonly_supplement"
        / "micro_ray_comparison.json"
    )
    fixbc_boundary = read_json(
        PROJECT_ROOT
        / "Artifacts"
        / "Forward_BC_Fix_Study"
        / DEFAULT_CASE
        / "fix_bc_v2_weighted_balanced"
        / "boundary_audit_summary.json"
    )
    fixbc_micro = read_json(
        PROJECT_ROOT
        / "Artifacts"
        / "Forward_BC_Fix_Study"
        / DEFAULT_CASE
        / "fix_bc_v2_weighted_balanced"
        / "micro_ray_comparison.json"
    )
    baseline_preset_rows = []
    fixbc_preset_rows = []
    for preset_name in DEFAULT_REPRESENTATIVE_PRESETS:
        reference_dir = (
            PROJECT_ROOT
            / "Artifacts"
            / "Forward_Reference"
            / DEFAULT_CASE
            / preset_name
            / "REF_PURE_ABS_UNIT_CUBE_CONSTANT"
        )
        baseline_preset_rows.append(read_json(reference_dir / "comparison_summary_raw_vs_ref.json"))
        fixbc_preset_rows.append(
            read_json(
                PROJECT_ROOT
                / "Artifacts"
                / "Forward_BC_Fix_Study"
                / DEFAULT_CASE
                / "fix_bc_v2_weighted_balanced"
                / preset_name
                / "comparison_summary_raw_fixbc_vs_ref.json"
            )
        )

    baseline_short_path = next(
        float(row["mean_abs_diff"])
        for row in baseline_micro["by_category"]
        if row["category"] == "short_path"
    )

    def mean_metric(rows: list[dict], key: str) -> float:
        return float(np.mean([float(row[key]) for row in rows]))

    def mean_fixbc_metric(rows: list[dict], key: str) -> float:
        return float(np.mean([float(row[f"fixbc_{key}"]) for row in rows]))

    return {
        "baseline_raw": {
            "boundary_rmse": float(baseline_boundary["overall"]["rmse"]),
            "short_path_abs": baseline_short_path,
            "mean_relative_l2": mean_metric(baseline_preset_rows, "relative_l2"),
            "mean_mean_abs_diff": mean_metric(baseline_preset_rows, "mean_abs_diff"),
            "mean_above_one_fraction": mean_metric(baseline_preset_rows, "fraction_above_1"),
        },
        "fix_bc_v2": {
            "boundary_rmse": float(fixbc_boundary["overall"]["rmse"]),
            "short_path_abs": float(fixbc_micro["overall"]["short_path_mean_abs_diff"]),
            "mean_relative_l2": mean_fixbc_metric(fixbc_preset_rows, "raw_relative_l2"),
            "mean_mean_abs_diff": mean_fixbc_metric(fixbc_preset_rows, "raw_mean_abs_diff"),
            "mean_above_one_fraction": float(
                np.mean(
                    [
                        float(row["fixbc_count_above_1"]) / max(1.0, float(row["number_of_rays"]))
                        for row in fixbc_preset_rows
                    ]
                )
            ),
        },
        "formal_current": {
            "boundary_rmse": float(formal_summary["boundary_audit"]["overall"]["rmse"]),
            "short_path_abs": float(formal_summary["micro_ray"]["overall"]["short_path_mean_abs_diff"]),
            "mean_relative_l2": float(np.mean([float(row["relative_l2"]) for row in formal_summary["preset_rows"]])),
            "mean_mean_abs_diff": float(np.mean([float(row["mean_abs_diff"]) for row in formal_summary["preset_rows"]])),
            "mean_above_one_fraction": float(
                np.mean([float(row["fraction_above_1"]) for row in formal_summary["preset_rows"]])
            ),
        },
    }


def _plot_stage_progression(
    run_name: str,
    formal_summary: dict,
    outdir: Path,
    manifest: list[dict[str, object]],
) -> dict[str, dict[str, float]]:
    figure_dir = outdir / "figures"
    metrics = _stage_progression_metrics(formal_summary)
    stage_names = ["baseline_raw", "fix_bc_v2", run_name]
    stage_labels = ["Baseline Raw", "Fix-BC v2", run_name]
    field_specs = [
        ("boundary_rmse", "Boundary inflow RMSE"),
        ("short_path_abs", "Short-path mean abs diff"),
        ("mean_relative_l2", "Mean relative L2"),
        ("mean_mean_abs_diff", "Mean absolute diff"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.0), constrained_layout=True)
    axes_flat = axes.ravel()
    colors = ["#9e9e9e", "#5b8ff9", "#d9485f"]
    for ax, (field, title) in zip(axes_flat, field_specs):
        values = [metrics["baseline_raw"][field], metrics["fix_bc_v2"][field], metrics["formal_current"][field]]
        ax.bar(stage_labels, values, color=colors)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        for idx, value in enumerate(values):
            ax.text(idx, value, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    _save_figure(
        fig,
        figure_dir / "chapter5_forward_stage_progression",
        manifest=manifest,
        caption_zh="Stage progression from baseline raw to Fix-BC v2 and the current formal candidate.",
        data_source="baseline/fixbc/formal summary JSON files",
    )
    return metrics


def _copy_figures_to_docs(outdir: Path) -> list[str]:
    DOC_FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for image_path in sorted((outdir / "figures").glob("*")):
        target = DOC_FIGURE_ROOT / image_path.name
        shutil.copy2(image_path, target)
        copied.append(_path_relative(target))
    return copied


def build_review_pack(run_name: str | None, copy_to_docs: bool = True) -> dict[str, object]:
    selected_run_name, artifact_dir, result_dir, formal_summary = select_run(run_name)
    outdir = artifact_dir / "chapter5_forward_visual_review"
    ensure_clean_dir(outdir)
    ensure_clean_dir(outdir / "figures")

    manifest: list[dict[str, object]] = []
    representative_cameras = _plot_representative_panels(selected_run_name, artifact_dir, outdir, manifest)
    _plot_pathlength_profiles(artifact_dir, outdir, manifest, representative_cameras)
    _plot_gi_mid_error_grid(artifact_dir, outdir, manifest)
    stage_metrics = _plot_stage_progression(selected_run_name, formal_summary, outdir, manifest)

    docs_figures = _copy_figures_to_docs(outdir) if copy_to_docs else []
    summary = {
        "case_name": DEFAULT_CASE,
        "selected_run_name": selected_run_name,
        "selected_run_artifact_dir": _path_relative(artifact_dir),
        "selected_run_result_dir": _path_relative(result_dir),
        "selection_score": _run_score(formal_summary),
        "representative_cameras": representative_cameras,
        "preset_rows": formal_summary["preset_rows"],
        "boundary_audit": formal_summary["boundary_audit"]["overall"],
        "micro_ray": formal_summary["micro_ray"]["overall"],
        "random_validation": formal_summary["random_validation"],
        "boundedness_audit": formal_summary["boundedness_audit"]["aggregate"],
        "stage_progression_metrics": stage_metrics,
        "generated_figures": manifest,
        "docs_figure_copies": docs_figures,
        "notes": [
            "Panels are sparse because the geometry-isolated observation contract stores only active rays rather than dense full CCD fills.",
            "Reference accuracy is evaluated using the same ray table and the independent pure-absorption reference branch.",
        ],
    }
    write_json(outdir / "chapter5_forward_visual_review_summary.json", summary)
    write_json(outdir / "chapter5_forward_visual_review_manifest.json", {"figures": manifest})
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Chapter 5 forward-review figures in a Chapter 4-like style.")
    parser.add_argument("--run-name", type=str, default="auto", help="Formal validation run name, or 'auto' to select the best completed run.")
    parser.add_argument("--no-copy-to-docs", action="store_true", help="Do not copy generated figures into docs/figures.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_review_pack(args.run_name, copy_to_docs=not args.no_copy_to_docs)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
