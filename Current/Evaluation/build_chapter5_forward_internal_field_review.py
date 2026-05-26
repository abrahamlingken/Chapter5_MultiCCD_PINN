"""Build Chapter 5 internal-field forward review figures in a Chapter 4-like style.

This review intentionally avoids the CCD observation layer and instead probes the
forward PINN on interior points:

1. directional intensity ``I(x, 0.5, 0.5, s)`` along the cube centerline
2. directional intensity ``I(x, y, 0.5, s)`` on the mid-plane
3. angularly integrated incident radiation ``G(x, 0.5, 0.5)``
4. angularly integrated incident radiation ``G(x, y, 0.5)``

The ``G`` figures are the closest Chapter 5 analogue to the Chapter 4 centerline
and mid-plane plots, while the directional-``I`` figures show the native state
predicted by the Chapter 5 forward PINN.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from Current.Configs.thermal_cases import get_thermal_case
from Current.EquationModels.RadTrans3D_ThermalSingleBand import (
    RadTrans3D_ThermalSingleBandPhysics,
)
from Current.Models.ModelClassTorch2 import Pinns
from Current.Solvers.Reference.pure_absorption_reference import (
    evaluate_directional_reference_analytic,
)
from Current.Utils.infer_intensity_points import infer_intensity_points


SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]
ARTIFACT_ROOT = PROJECT_ROOT / "Artifacts" / "Forward_Formal_Validation" / "TH_A_PureAbsorption"
RESULT_ROOT = PROJECT_ROOT / "Results" / "Chapter5_Forward_Formal" / "TH_A_PureAbsorption"
DOC_FIGURE_ROOT = PROJECT_ROOT / "docs" / "figures" / "chapter5_forward_internal_review"

DEFAULT_CASE = "TH_A_PureAbsorption"
DEFAULT_RUN_NAME = "best"
DEFAULT_LINE_POINTS = 101
DEFAULT_SLICE_RESOLUTION = 51
DEFAULT_G_CHUNK_POINTS = 128
DEFAULT_PINN_BATCH = 4096

DIRECTION_SPECS = {
    "axial_x": {
        "vector": np.array([1.0, 0.0, 0.0], dtype=np.float64),
        "label": r"$s=(1,0,0)$",
        "title_suffix": "Axial +x direction",
    },
    "oblique_xyz": {
        "vector": np.array([1.0, 1.0, 1.0], dtype=np.float64) / np.sqrt(3.0),
        "label": r"$s=(1,1,1)/\sqrt{3}$",
        "title_suffix": "Oblique diagonal direction",
    },
}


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


def _safe_relative_l2(diff: np.ndarray, ref: np.ndarray) -> float:
    denominator = float(np.linalg.norm(ref.reshape(-1)))
    if denominator <= 1.0e-14:
        return 0.0
    return float(np.linalg.norm(diff.reshape(-1)) / denominator)


def _summary_metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    pred = np.asarray(pred, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    diff = pred - ref
    abs_diff = np.abs(diff)
    return {
        "mean_abs_diff": float(np.mean(abs_diff)),
        "max_abs_diff": float(np.max(abs_diff)),
        "rmse": float(np.sqrt(np.mean(np.square(diff)))),
        "relative_l2": _safe_relative_l2(diff, ref),
        "mean_signed_diff": float(np.mean(diff)),
        "q95_abs_diff": float(np.quantile(abs_diff, 0.95)),
        "pred_min": float(np.min(pred)),
        "pred_max": float(np.max(pred)),
        "ref_min": float(np.min(ref)),
        "ref_max": float(np.max(ref)),
    }


def _network_properties(
    hidden_layers: int,
    neurons: int,
    activation: str,
    batch_size: int,
    output_transform: str = "identity",
    output_softplus_beta: float = 4.0,
    output_offset: float = 0.0,
) -> dict[str, object]:
    return {
        "hidden_layers": hidden_layers,
        "neurons": neurons,
        "residual_parameter": 0.1,
        "kernel_regularizer": 2,
        "regularization_parameter": 0.0,
        "batch_size": batch_size,
        "epochs": 1,
        "activation": activation,
        "output_transform": output_transform,
        "output_softplus_beta": float(output_softplus_beta),
        "output_offset": float(output_offset),
    }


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


def _build_model_from_state_dict(run_dir: Path, model_path: Path, device: torch.device) -> torch.nn.Module:
    config_path = run_dir / "formal_forward_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing formal_forward_config.json: {config_path}")
    config = read_json(config_path)
    runtime = config["runtime"]
    batch_size = int(runtime["n_coll"]) + int(runtime["n_boundary"])
    model = Pinns(
        5,
        1,
        _network_properties(
            hidden_layers=int(runtime["hidden_layers"]),
            neurons=int(runtime["neurons"]),
            activation=str(runtime["activation"]),
            batch_size=max(1, batch_size),
            output_transform=str(runtime.get("output_transform", "identity")),
            output_softplus_beta=float(runtime.get("output_softplus_beta", 4.0)),
            output_offset=float(runtime.get("output_offset", 0.0)),
        ),
    )
    state_dict = torch.load(model_path, map_location=device, weights_only=False)
    if not isinstance(state_dict, dict):
        raise TypeError(f"Expected state_dict artifact, got {type(state_dict)!r}: {model_path}")
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


def _build_physics(run_dir: Path, device: torch.device) -> tuple[RadTrans3D_ThermalSingleBandPhysics, dict]:
    case_config = get_thermal_case(DEFAULT_CASE)
    config = read_json(run_dir / "formal_forward_config.json")
    runtime = config["runtime"]
    residual_weighting = runtime["residual_weighting"]
    physics = RadTrans3D_ThermalSingleBandPhysics(
        kappa_lambda_default=case_config.kappa_default,
        sigma_s_lambda_default=case_config.sigma_s_default,
        g_default=case_config.g_default,
        wavelength_nm=float(runtime["wavelength_nm"]),
        temperature_default_k=case_config.temperature_default_k,
        n_theta=int(runtime["n_theta"]),
        n_phi=int(runtime["n_phi"]),
        dev=device,
        radiance_mode=str(runtime["radiance_mode"]),
        normalized_reference_temperature_k=float(
            residual_weighting.get("reference_temperature_k", case_config.temperature_default_k)
        ),
        radiance_scale_mode=str(residual_weighting.get("radiance_scale_mode", "none")),
        source_scale_mode=str(residual_weighting.get("source_scale_mode", "none")),
        residual_scale_mode=str(residual_weighting.get("residual_scale_mode", "none")),
        reference_radiance_temperature_k=float(
            residual_weighting.get("reference_temperature_k", case_config.temperature_default_k)
        ),
        explicit_radiance_scale=residual_weighting.get("explicit_radiance_scale"),
        explicit_source_scale=residual_weighting.get("explicit_source_scale"),
        explicit_residual_scale=residual_weighting.get("explicit_residual_scale"),
    )
    return physics, runtime


def _direction_to_angles(vector: np.ndarray) -> tuple[float, float]:
    vec = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = np.linalg.norm(vec)
    if norm <= 1.0e-14:
        raise ValueError("Direction vector cannot be zero.")
    vec = vec / norm
    theta = float(np.arccos(np.clip(vec[2], -1.0, 1.0)))
    phi = float(np.mod(np.arctan2(vec[1], vec[0]), 2.0 * np.pi))
    return theta, phi


def _centerline_points(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(0.0, 1.0, int(n_points), dtype=np.float64)
    points = np.column_stack(
        [
            x,
            np.full_like(x, 0.5),
            np.full_like(x, 0.5),
        ]
    )
    return x, points


def _midplane_points(resolution: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coords = np.linspace(0.0, 1.0, int(resolution), dtype=np.float64)
    x_grid, y_grid = np.meshgrid(coords, coords, indexing="xy")
    points = np.column_stack(
        [
            x_grid.reshape(-1),
            y_grid.reshape(-1),
            np.full(x_grid.size, 0.5, dtype=np.float64),
        ]
    )
    return coords, x_grid, y_grid, points


def _predict_directional_intensity(
    model: torch.nn.Module,
    device: torch.device,
    points_xyz: np.ndarray,
    direction_vec: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    theta, phi = _direction_to_angles(direction_vec)
    coords = np.column_stack(
        [
            np.asarray(points_xyz, dtype=np.float64),
            np.full(points_xyz.shape[0], theta, dtype=np.float64),
            np.full(points_xyz.shape[0], phi, dtype=np.float64),
        ]
    )
    return infer_intensity_points(model, coords, device=device, batch_size=batch_size)


def _reference_directional_intensity(
    points_xyz: np.ndarray,
    direction_vec: np.ndarray,
    *,
    physics: RadTrans3D_ThermalSingleBandPhysics,
    kappa: float,
) -> np.ndarray:
    dirs = np.tile(np.asarray(direction_vec, dtype=np.float64).reshape(1, 3), (points_xyz.shape[0], 1))
    values, _ = evaluate_directional_reference_analytic(
        np.asarray(points_xyz, dtype=np.float64),
        dirs,
        physics=physics,
        kappa=float(kappa),
        boundary_inflow_value=0.0,
    )
    return values


def _predict_g_field(
    model: torch.nn.Module,
    physics: RadTrans3D_ThermalSingleBandPhysics,
    points_xyz: np.ndarray,
    *,
    chunk_points: int,
) -> np.ndarray:
    out = np.empty(points_xyz.shape[0], dtype=np.float64)
    for start in range(0, points_xyz.shape[0], chunk_points):
        end = min(start + chunk_points, points_xyz.shape[0])
        pts = points_xyz[start:end]
        x_t = torch.tensor(pts[:, 0], dtype=torch.float32, device=physics.dev)
        y_t = torch.tensor(pts[:, 1], dtype=torch.float32, device=physics.dev)
        z_t = torch.tensor(pts[:, 2], dtype=torch.float32, device=physics.dev)
        with torch.no_grad():
            g_t = physics.compute_incident_radiation(x_t, y_t, z_t, model)
        out[start:end] = g_t.detach().cpu().numpy().reshape(-1)
    return out


def _reference_g_field(
    physics: RadTrans3D_ThermalSingleBandPhysics,
    points_xyz: np.ndarray,
    *,
    kappa: float,
    chunk_points: int,
) -> np.ndarray:
    dirs = physics.dir_vectors.detach().cpu().numpy().astype(np.float64)
    weights = physics.solid_angle_weights.detach().cpu().numpy().astype(np.float64)
    n_dir = dirs.shape[0]
    out = np.empty(points_xyz.shape[0], dtype=np.float64)
    for start in range(0, points_xyz.shape[0], chunk_points):
        end = min(start + chunk_points, points_xyz.shape[0])
        pts = np.asarray(points_xyz[start:end], dtype=np.float64)
        pts_rep = np.repeat(pts, n_dir, axis=0)
        dirs_rep = np.tile(dirs, (pts.shape[0], 1))
        values, _ = evaluate_directional_reference_analytic(
            pts_rep,
            dirs_rep,
            physics=physics,
            kappa=float(kappa),
            boundary_inflow_value=0.0,
        )
        out[start:end] = values.reshape(pts.shape[0], n_dir) @ weights
    return out


def _masked_cmap(name: str, bad_color: str = "#d9d9d9"):
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad(color=bad_color)
    return cmap


def _save_figure(
    fig: plt.Figure,
    base_path: Path,
    *,
    figure_manifest: list[dict[str, object]],
    caption_zh: str,
    data_source: str,
) -> None:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    png_path = base_path.with_suffix(".png")
    pdf_path = base_path.with_suffix(".pdf")
    fig.savefig(png_path, bbox_inches="tight", facecolor="white", dpi=300)
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    figure_manifest.append(
        {
            "figure_name": base_path.name,
            "png_path": _path_relative(png_path),
            "pdf_path": _path_relative(pdf_path),
            "data_source": data_source,
            "caption_zh": caption_zh,
        }
    )


def _plot_line_comparison(
    coord: np.ndarray,
    ref: np.ndarray,
    pred: np.ndarray,
    *,
    title: str,
    ylabel: str,
    out_path: Path,
    figure_manifest: list[dict[str, object]],
    caption_zh: str,
    data_source: str,
) -> dict[str, float]:
    metrics = _summary_metrics(pred, ref)
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.plot(coord, ref, "--", linewidth=2.2, color="#D62728", label="Reference")
    ax.plot(coord, pred, linewidth=2.2, color="#1F77B4", label="PINN Prediction")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="best")
    ax.text(
        0.02,
        0.98,
        (
            f"rel L2 = {metrics['relative_l2']:.4f}\n"
            f"mean |err| = {metrics['mean_abs_diff']:.4f}\n"
            f"max |err| = {metrics['max_abs_diff']:.4f}"
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.75, "pad": 4},
    )
    _save_figure(fig, out_path, figure_manifest=figure_manifest, caption_zh=caption_zh, data_source=data_source)
    return metrics


def _plot_plane_panels(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    ref: np.ndarray,
    pred: np.ndarray,
    *,
    title_prefix: str,
    out_path: Path,
    figure_manifest: list[dict[str, object]],
    caption_zh: str,
    data_source: str,
) -> dict[str, float]:
    ref = np.asarray(ref, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    err = np.abs(pred - ref)
    metrics = _summary_metrics(pred, ref)
    vmin = float(min(np.min(ref), np.min(pred)))
    vmax = float(max(np.max(ref), np.max(pred)))
    err_max = float(max(np.max(err), 1.0e-12))

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.0), constrained_layout=True)
    field_cmap = _masked_cmap("inferno")
    err_cmap = _masked_cmap("Reds")
    panels = [
        ("Reference", ref, field_cmap, vmin, vmax),
        ("PINN Prediction", pred, field_cmap, vmin, vmax),
        ("Absolute Error", err, err_cmap, 0.0, err_max),
    ]
    for ax, (panel_title, data, cmap, low, high) in zip(axes, panels):
        im = ax.imshow(
            np.ma.masked_invalid(data),
            origin="lower",
            extent=[0.0, 1.0, 0.0, 1.0],
            cmap=cmap,
            vmin=low,
            vmax=high,
            aspect="equal",
        )
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")
        ax.set_title(f"{title_prefix}\n{panel_title}")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    axes[2].text(
        0.02,
        0.98,
        (
            f"rel L2 = {metrics['relative_l2']:.4f}\n"
            f"mean |err| = {metrics['mean_abs_diff']:.4f}\n"
            f"max |err| = {metrics['max_abs_diff']:.4f}"
        ),
        transform=axes[2].transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.75, "pad": 4},
    )
    _save_figure(fig, out_path, figure_manifest=figure_manifest, caption_zh=caption_zh, data_source=data_source)
    return metrics


def _copy_figures_to_docs(src_dir: Path, dst_dir: Path) -> None:
    ensure_clean_dir(dst_dir)
    for file_path in src_dir.glob("*"):
        if file_path.is_file():
            shutil.copy2(file_path, dst_dir / file_path.name)


def build_internal_field_review(
    run_name: str | None = DEFAULT_RUN_NAME,
    *,
    line_points: int = DEFAULT_LINE_POINTS,
    slice_resolution: int = DEFAULT_SLICE_RESOLUTION,
    g_chunk_points: int = DEFAULT_G_CHUNK_POINTS,
    pinn_batch: int = DEFAULT_PINN_BATCH,
    copy_to_docs: bool = True,
) -> dict[str, object]:
    selected_run_name, artifact_dir, result_dir, formal_summary = select_run(run_name)
    review_dir = artifact_dir / "chapter5_forward_internal_field_review"
    figure_dir = review_dir / "figures"
    ensure_clean_dir(review_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = result_dir / "model_best_by_validation_state_dict.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
    model = _build_model_from_state_dict(result_dir, checkpoint_path, device=device)
    physics, runtime = _build_physics(result_dir, device=device)
    case_config = get_thermal_case(DEFAULT_CASE)

    x_line, line_points_xyz = _centerline_points(line_points)
    _, x_grid, y_grid, slice_points_xyz = _midplane_points(slice_resolution)

    figure_manifest: list[dict[str, object]] = []
    metrics_summary: dict[str, object] = {}

    g_ref_line = _reference_g_field(
        physics,
        line_points_xyz,
        kappa=case_config.kappa_default,
        chunk_points=g_chunk_points,
    )
    g_pred_line = _predict_g_field(
        model,
        physics,
        line_points_xyz,
        chunk_points=g_chunk_points,
    )
    metrics_summary["g_centerline"] = _plot_line_comparison(
        x_line,
        g_ref_line,
        g_pred_line,
        title=r"Chapter 5 $G(x,0.5,0.5)$ centerline",
        ylabel=r"$G(x,0.5,0.5)$",
        out_path=figure_dir / "chapter5_forward_g_centerline",
        figure_manifest=figure_manifest,
        caption_zh="Chapter 5 angularly integrated incident-radiation centerline, plotted in the Chapter 4 comparison style.",
        data_source="formal checkpoint + spatial-temperature directional reference integrated on the same quadrature",
    )

    g_ref_slice = _reference_g_field(
        physics,
        slice_points_xyz,
        kappa=case_config.kappa_default,
        chunk_points=g_chunk_points,
    ).reshape(slice_resolution, slice_resolution)
    g_pred_slice = _predict_g_field(
        model,
        physics,
        slice_points_xyz,
        chunk_points=g_chunk_points,
    ).reshape(slice_resolution, slice_resolution)
    metrics_summary["g_midplane"] = _plot_plane_panels(
        x_grid,
        y_grid,
        g_ref_slice,
        g_pred_slice,
        title_prefix=r"$G(x,y,0.5)$",
        out_path=figure_dir / "chapter5_forward_g_midplane",
        figure_manifest=figure_manifest,
        caption_zh="Chapter 5 angularly integrated incident-radiation mid-plane, shown as reference / PINN / absolute error.",
        data_source="formal checkpoint + spatial-temperature directional reference integrated on the same quadrature",
    )

    directional_metrics: dict[str, dict[str, dict[str, float]]] = {}
    for direction_name, direction_spec in DIRECTION_SPECS.items():
        direction_vec = np.asarray(direction_spec["vector"], dtype=np.float64)
        ref_line = _reference_directional_intensity(
            line_points_xyz,
            direction_vec,
            physics=physics,
            kappa=case_config.kappa_default,
        )
        pred_line = _predict_directional_intensity(
            model,
            device,
            line_points_xyz,
            direction_vec,
            batch_size=pinn_batch,
        )
        line_metrics = _plot_line_comparison(
            x_line,
            ref_line,
            pred_line,
            title=rf"Chapter 5 $I(x,0.5,0.5,{direction_spec['label']})$",
            ylabel=r"$I$",
            out_path=figure_dir / f"chapter5_forward_i_centerline_{direction_name}",
            figure_manifest=figure_manifest,
            caption_zh=f"Directional-intensity centerline for {direction_name}, using the Chapter 5 native state variable.",
            data_source="formal checkpoint + spatial-temperature directional reference on the same interior query points",
        )

        ref_slice = _reference_directional_intensity(
            slice_points_xyz,
            direction_vec,
            physics=physics,
            kappa=case_config.kappa_default,
        ).reshape(slice_resolution, slice_resolution)
        pred_slice = _predict_directional_intensity(
            model,
            device,
            slice_points_xyz,
            direction_vec,
            batch_size=pinn_batch,
        ).reshape(slice_resolution, slice_resolution)
        plane_metrics = _plot_plane_panels(
            x_grid,
            y_grid,
            ref_slice,
            pred_slice,
            title_prefix=rf"$I(x,y,0.5,{direction_spec['label']})$",
            out_path=figure_dir / f"chapter5_forward_i_midplane_{direction_name}",
            figure_manifest=figure_manifest,
            caption_zh=f"Directional-intensity mid-plane for {direction_name}, shown as reference / PINN / absolute error.",
            data_source="formal checkpoint + spatial-temperature directional reference on the same interior query points",
        )
        directional_metrics[direction_name] = {
            "centerline": line_metrics,
            "midplane": plane_metrics,
            "direction_vector": [float(v) for v in direction_vec],
            "theta_phi": list(_direction_to_angles(direction_vec)),
        }

    metrics_summary["directional_intensity"] = directional_metrics

    summary = {
        "selected_run_name": selected_run_name,
        "selected_run_artifact_dir": _path_relative(artifact_dir),
        "selected_run_result_dir": _path_relative(result_dir),
        "checkpoint_path": _path_relative(checkpoint_path),
        "device_used": str(device),
        "case_name": DEFAULT_CASE,
        "radiance_mode": str(runtime["radiance_mode"]),
        "reference_temperature_field": {
            "formula": "T(x,y,z)=1800-600*((x-0.5)^2+(y-0.5)^2+(z-0.5)^2)",
            "temperature_center_k": float(case_config.temperature_default_k),
            "temperature_corner_k": float(case_config.temperature_default_k - 600.0 * 0.75),
        },
        "line_points": int(line_points),
        "slice_resolution": int(slice_resolution),
        "g_chunk_points": int(g_chunk_points),
        "pinn_batch": int(pinn_batch),
        "formal_same_ray_reference": {
            "boundary_rmse": float(formal_summary["boundary_audit"]["overall"]["rmse"]),
            "short_path_mean_abs_diff": float(formal_summary["micro_ray"]["overall"]["short_path_mean_abs_diff"]),
            "low_relative_l2": float(formal_summary["preset_rows"][0]["relative_l2"]),
            "mid_relative_l2": float(formal_summary["preset_rows"][1]["relative_l2"]),
            "high_relative_l2": float(formal_summary["preset_rows"][2]["relative_l2"]),
        },
        "metrics": metrics_summary,
        "generated_figures": figure_manifest,
        "notes": [
            "The G figures are the closest direct analogue to the Chapter 4 centerline and mid-plane visuals.",
            "The directional-I figures use the native Chapter 5 state variable I(x,y,z,theta,phi).",
            "Reference G is computed by integrating the spatial-temperature pure-absorption reference on the same quadrature used by the PINN-side G helper.",
        ],
    }

    write_json(review_dir / "chapter5_forward_internal_field_review_summary.json", summary)
    write_json(
        review_dir / "chapter5_forward_internal_field_review_manifest.json",
        {
            "figures": figure_manifest,
            "summary_json": _path_relative(review_dir / "chapter5_forward_internal_field_review_summary.json"),
        },
    )

    if copy_to_docs:
        _copy_figures_to_docs(figure_dir, DOC_FIGURE_ROOT)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Chapter 5 internal-field forward review figures."
    )
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--line-points", type=int, default=DEFAULT_LINE_POINTS)
    parser.add_argument("--slice-resolution", type=int, default=DEFAULT_SLICE_RESOLUTION)
    parser.add_argument("--g-chunk-points", type=int, default=DEFAULT_G_CHUNK_POINTS)
    parser.add_argument("--pinn-batch", type=int, default=DEFAULT_PINN_BATCH)
    parser.add_argument("--no-copy-to-docs", action="store_true")
    args = parser.parse_args()

    summary = build_internal_field_review(
        args.run_name,
        line_points=args.line_points,
        slice_resolution=args.slice_resolution,
        g_chunk_points=args.g_chunk_points,
        pinn_batch=args.pinn_batch,
        copy_to_docs=not args.no_copy_to_docs,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
