"""Plot Stage 2A.R forward-reference review figures."""

from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Utils.io_formats import load_json, save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Utils.io_formats import load_json, save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402


def _path_relative_to_project(path_like) -> str:
    path = Path(path_like).resolve()
    try:
        return path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _load_per_ray_csv(path_like: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with Path(path_like).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(row)
    return rows


def _save_figure(fig, path_png: Path, *, path_pdf: Path | None = None) -> None:
    path_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_png, dpi=200, bbox_inches="tight")
    if path_pdf is not None:
        fig.savefig(path_pdf, bbox_inches="tight")
    plt.close(fig)


def _copy_to_docs(paths: list[Path], docs_dir: Path) -> list[str]:
    copied: list[str] = []
    ensure_dir(docs_dir)
    for source in paths:
        target = docs_dir / source.name
        shutil.copy2(source, target)
        copied.append(_path_relative_to_project(target))
    return copied


def generate_stage2a_r_figures(*, case_name: str, presets: list[str]) -> dict[str, object]:
    case_root = get_artifacts_dir() / "Forward_Reference" / case_name
    figure_dir = ensure_dir(get_artifacts_dir() / "Forward_Reference" / "Stage2A_R_Figures")
    docs_figure_dir = ensure_dir(PROJECT_ROOT / "docs" / "figures" / "stage2a_r")
    review_summary = load_json(case_root / "stage2a_r_review_summary.json")

    analytic_rows: list[dict[str, object]] = []
    crosscheck_rows: list[dict[str, object]] = []
    for preset_row in review_summary["preset_rows"]:
        preset_name = str(preset_row["preset_name"])
        for ref_row in preset_row["references"]:
            if ref_row["reference_name"] != "REF_PURE_ABS_UNIT_CUBE_CONSTANT":
                continue
            analytic_rows.append(
                {
                    "preset_name": preset_name,
                    "raw": ref_row["raw_vs_ref"],
                    "active": ref_row["active_vs_ref"],
                }
            )
        if "reference_crosscheck" in preset_row:
            crosscheck_rows.append(preset_row["reference_crosscheck"])

    manifest_entries: list[dict[str, object]] = []

    # Metric overview
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(analytic_rows))
    width = 0.35
    raw_means = [row["raw"]["mean_abs_diff"] for row in analytic_rows]
    active_means = [row["active"]["mean_abs_diff"] for row in analytic_rows]
    raw_l2 = [row["raw"]["relative_l2"] for row in analytic_rows]
    active_l2 = [row["active"]["relative_l2"] for row in analytic_rows]
    labels = [row["preset_name"].replace("_INFO_", "\n") for row in analytic_rows]
    axes[0].bar(x - width / 2, raw_means, width, label="raw vs ref")
    axes[0].bar(x + width / 2, active_means, width, label="active vs ref")
    axes[0].set_title("Mean abs diff")
    axes[0].set_xticks(x, labels, rotation=0)
    axes[0].legend()
    axes[1].bar(x - width / 2, raw_l2, width, label="raw vs ref")
    axes[1].bar(x + width / 2, active_l2, width, label="active vs ref")
    axes[1].set_title("Relative L2")
    axes[1].set_xticks(x, labels, rotation=0)
    axes[1].legend()
    fig.suptitle("Stage 2A.R metric overview (analytic reference)")
    metric_png = figure_dir / "stage2a_r_metric_overview.png"
    metric_pdf = figure_dir / "stage2a_r_metric_overview.pdf"
    _save_figure(fig, metric_png, path_pdf=metric_pdf)
    copied_metric = _copy_to_docs([metric_png, metric_pdf], docs_figure_dir)
    manifest_entries.append(
        {
            "figure_name": "stage2a_r_metric_overview",
            "figure_path": _path_relative_to_project(metric_png),
            "copied_doc_paths": copied_metric,
            "data_source": _path_relative_to_project(case_root / "stage2a_r_review_summary.json"),
            "recommended_caption": "LOW/MID/HIGH raw-vs-ref and active-vs-ref mean abs diff and relative L2 overview.",
            "restricted_phase": True,
        }
    )

    # Scatter plots per preset
    for row in analytic_rows:
        preset_name = row["preset_name"]
        reference_dir = case_root / preset_name / "REF_PURE_ABS_UNIT_CUBE_CONSTANT"
        raw_rows = _load_per_ray_csv(reference_dir / "per_ray_comparison_raw_vs_ref.csv")
        active_rows = _load_per_ray_csv(reference_dir / "per_ray_comparison_active_vs_ref.csv")
        ref_values = np.array([float(item["I_ref"]) for item in raw_rows], dtype=np.float64)
        raw_values = np.array([float(item["I_pred"]) for item in raw_rows], dtype=np.float64)
        active_values = np.array([float(item["I_pred"]) for item in active_rows], dtype=np.float64)

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
        axes[0].scatter(ref_values, raw_values, s=8, alpha=0.6)
        axes[0].plot([ref_values.min(), ref_values.max()], [ref_values.min(), ref_values.max()], "k--", linewidth=1.0)
        axes[0].set_title(f"{preset_name} raw vs ref")
        axes[0].set_xlabel("I_ref")
        axes[0].set_ylabel("I_raw")
        axes[1].scatter(ref_values, active_values, s=8, alpha=0.6, color="tab:orange")
        axes[1].plot([ref_values.min(), ref_values.max()], [ref_values.min(), ref_values.max()], "k--", linewidth=1.0)
        axes[1].set_title(f"{preset_name} active vs ref")
        axes[1].set_xlabel("I_ref")
        axes[1].set_ylabel("I_active")
        fig.suptitle(f"Stage 2A.R scatter comparison: {preset_name}")
        scatter_png = figure_dir / f"stage2a_r_scatter_ref_vs_pred_{preset_name}.png"
        _save_figure(fig, scatter_png)
        copied_scatter = _copy_to_docs([scatter_png], docs_figure_dir)
        manifest_entries.append(
            {
                "figure_name": f"stage2a_r_scatter_ref_vs_pred_{preset_name}",
                "figure_path": _path_relative_to_project(scatter_png),
                "copied_doc_paths": copied_scatter,
                "data_source": _path_relative_to_project(reference_dir / "per_ray_comparison_raw_vs_ref.csv"),
                "recommended_caption": f"{preset_name} reference vs raw/active prediction scatter comparison.",
                "restricted_phase": True,
            }
        )

    # Abs error vs path length
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = {"raw": "tab:blue", "active": "tab:orange"}
    for row in analytic_rows:
        preset_name = row["preset_name"]
        reference_dir = case_root / preset_name / "REF_PURE_ABS_UNIT_CUBE_CONSTANT"
        for kind in ("raw", "active"):
            csv_name = (
                "per_ray_comparison_raw_vs_ref.csv"
                if kind == "raw"
                else "per_ray_comparison_active_vs_ref.csv"
            )
            per_ray_rows = _load_per_ray_csv(reference_dir / csv_name)
            path_length = np.array([float(item["path_length"]) for item in per_ray_rows], dtype=np.float64)
            abs_diff = np.array([float(item["abs_diff"]) for item in per_ray_rows], dtype=np.float64)
            ax.scatter(
                path_length,
                abs_diff,
                s=6,
                alpha=0.35,
                color=colors[kind],
                label=f"{preset_name} {kind}" if preset_name == analytic_rows[0]["preset_name"] else None,
            )
    ax.set_xlabel("path length")
    ax.set_ylabel("abs error")
    ax.set_title("Absolute error vs path length (analytic reference)")
    ax.legend()
    abs_png = figure_dir / "stage2a_r_abs_error_vs_path_length.png"
    abs_pdf = figure_dir / "stage2a_r_abs_error_vs_path_length.pdf"
    _save_figure(fig, abs_png, path_pdf=abs_pdf)
    copied_abs = _copy_to_docs([abs_png, abs_pdf], docs_figure_dir)
    manifest_entries.append(
        {
            "figure_name": "stage2a_r_abs_error_vs_path_length",
            "figure_path": _path_relative_to_project(abs_png),
            "copied_doc_paths": copied_abs,
            "data_source": _path_relative_to_project(case_root / "stage2a_r_review_summary.json"),
            "recommended_caption": "Absolute error versus backward path length under the analytic reference.",
            "restricted_phase": True,
        }
    )

    # Crosscheck
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = [row["preset_name"] for row in crosscheck_rows]
    x = np.arange(len(labels))
    ax.bar(x - 0.15, [row["mean_abs_diff"] for row in crosscheck_rows], 0.3, label="mean abs diff")
    ax.bar(x + 0.15, [row["max_abs_diff"] for row in crosscheck_rows], 0.3, label="max abs diff")
    ax.set_xticks(x, labels, rotation=0)
    ax.set_title("Analytic vs ray-integral crosscheck")
    ax.legend()
    cross_png = figure_dir / "stage2a_r_reference_crosscheck.png"
    cross_pdf = figure_dir / "stage2a_r_reference_crosscheck.pdf"
    _save_figure(fig, cross_png, path_pdf=cross_pdf)
    copied_cross = _copy_to_docs([cross_png, cross_pdf], docs_figure_dir)
    manifest_entries.append(
        {
            "figure_name": "stage2a_r_reference_crosscheck",
            "figure_path": _path_relative_to_project(cross_png),
            "copied_doc_paths": copied_cross,
            "data_source": _path_relative_to_project(case_root / "stage2a_r_review_summary.json"),
            "recommended_caption": "Analytic versus ray-integral reference self-consistency crosscheck.",
            "restricted_phase": True,
        }
    )

    # By-camera mean abs error
    fig, ax = plt.subplots(figsize=(10, 4.5))
    positions: list[str] = []
    values_raw: list[float] = []
    values_active: list[float] = []
    for row in analytic_rows:
        preset_name = row["preset_name"]
        raw_by_camera = row["raw"]["by_camera_summary"] or []
        active_by_camera = row["active"]["by_camera_summary"] or []
        active_lookup = {entry["camera_id"]: entry for entry in active_by_camera}
        for raw_entry in raw_by_camera:
            cam_id = raw_entry["camera_id"]
            positions.append(f"{preset_name}\ncam{cam_id}")
            values_raw.append(raw_entry["mean_abs_diff"])
            values_active.append(active_lookup[cam_id]["mean_abs_diff"])
    x = np.arange(len(positions))
    ax.bar(x - 0.18, values_raw, 0.36, label="raw vs ref")
    ax.bar(x + 0.18, values_active, 0.36, label="active vs ref")
    ax.set_xticks(x, positions, rotation=0)
    ax.set_title("By-camera mean abs error (analytic reference)")
    ax.legend()
    by_camera_png = figure_dir / "stage2a_r_by_camera_mean_abs_error.png"
    by_camera_pdf = figure_dir / "stage2a_r_by_camera_mean_abs_error.pdf"
    _save_figure(fig, by_camera_png, path_pdf=by_camera_pdf)
    copied_by_camera = _copy_to_docs([by_camera_png, by_camera_pdf], docs_figure_dir)
    manifest_entries.append(
        {
            "figure_name": "stage2a_r_by_camera_mean_abs_error",
            "figure_path": _path_relative_to_project(by_camera_png),
            "copied_doc_paths": copied_by_camera,
            "data_source": _path_relative_to_project(case_root / "stage2a_r_review_summary.json"),
            "recommended_caption": "Per-camera mean abs error comparison under the analytic reference.",
            "restricted_phase": True,
        }
    )

    manifest = {
        "stage_label": "Stage 2A.R",
        "case_name": case_name,
        "figure_dir": _path_relative_to_project(figure_dir),
        "docs_figure_dir": _path_relative_to_project(docs_figure_dir),
        "figures": manifest_entries,
    }
    manifest_path = figure_dir / "stage2a_r_figure_manifest.json"
    save_json(manifest, manifest_path)
    return {
        "figure_manifest_path": _path_relative_to_project(manifest_path),
        "figure_dir": _path_relative_to_project(figure_dir),
        "docs_figure_dir": _path_relative_to_project(docs_figure_dir),
    }


if __name__ == "__main__":
    raise SystemExit("Use generate_stage2a_r_figures(...) from the Stage 2A.R runner.")
