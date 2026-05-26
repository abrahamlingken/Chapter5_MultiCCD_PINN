"""Evaluate forward directional-intensity errors against a ray-integral reference.

This script compares the trained Chapter 5 forward PINN state variable
I(x, y, z, theta, phi) with the independent pure-absorption characteristic
reference. It reports both full-volume and center-slice metrics over the
model's angular quadrature directions, plus representative slice figures.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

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
RESULT_ROOT = PROJECT_ROOT / "Results" / "Chapter5_Forward_Formal" / "TH_A_PureAbsorption"
OUTPUT_ROOT = PROJECT_ROOT / "Artifacts" / "Forward_Directional_Field_Comparison" / "TH_A_PureAbsorption"

DEFAULT_CASE_NAME = "TH_A_PureAbsorption"
DEFAULT_RUN_NAME = "formal_fixbc2_v17_adamwider_chunk1024"
DEFAULT_SEED_DIR = "seed_000"

REPRESENTATIVE_DIRECTIONS = {
    "axial_x": {
        "vector": np.array([1.0, 0.0, 0.0], dtype=np.float64),
        "label": "s=(1,0,0)",
    },
    "oblique_xyz": {
        "vector": np.array([1.0, 1.0, 1.0], dtype=np.float64) / np.sqrt(3.0),
        "label": "s=(1,1,1)/sqrt(3)",
    },
}


def _read_json(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def _path_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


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
        "hidden_layers": int(hidden_layers),
        "neurons": int(neurons),
        "residual_parameter": 0.1,
        "kernel_regularizer": 2,
        "regularization_parameter": 0.0,
        "batch_size": int(max(1, batch_size)),
        "epochs": 1,
        "activation": str(activation),
        "output_transform": str(output_transform),
        "output_softplus_beta": float(output_softplus_beta),
        "output_offset": float(output_offset),
    }


def _build_model(run_dir: Path, checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    config = _read_json(run_dir / "formal_forward_config.json")
    runtime = config["runtime"]
    if not isinstance(runtime, dict):
        raise TypeError("formal_forward_config.json has invalid runtime payload.")
    batch_size = int(runtime["n_coll"]) + int(runtime["n_boundary"])
    model = Pinns(
        5,
        1,
        _network_properties(
            hidden_layers=int(runtime["hidden_layers"]),
            neurons=int(runtime["neurons"]),
            activation=str(runtime["activation"]),
            batch_size=batch_size,
            output_transform=str(runtime.get("output_transform", "identity")),
            output_softplus_beta=float(runtime.get("output_softplus_beta", 4.0)),
            output_offset=float(runtime.get("output_offset", 0.0)),
        ),
    )
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(state_dict, dict):
        raise TypeError(f"Expected a state_dict checkpoint, got {type(state_dict)!r}")
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def _build_physics(run_dir: Path, device: torch.device) -> tuple[RadTrans3D_ThermalSingleBandPhysics, dict[str, object]]:
    case_config = get_thermal_case(DEFAULT_CASE_NAME)
    config = _read_json(run_dir / "formal_forward_config.json")
    runtime = config["runtime"]
    if not isinstance(runtime, dict):
        raise TypeError("formal_forward_config.json has invalid runtime payload.")
    residual_weighting = runtime.get("residual_weighting", {})
    if not isinstance(residual_weighting, dict):
        residual_weighting = {}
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
    vector = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(vector))
    if norm <= 1.0e-14:
        raise ValueError("Direction vector cannot be zero.")
    vector = vector / norm
    theta = float(np.arccos(np.clip(vector[2], -1.0, 1.0)))
    phi = float(np.mod(np.arctan2(vector[1], vector[0]), 2.0 * np.pi))
    return theta, phi


def _interior_coords(resolution: int, margin: float) -> np.ndarray:
    if resolution < 2:
        raise ValueError("resolution must be at least 2.")
    if not (0.0 <= margin < 0.5):
        raise ValueError("margin must be in [0, 0.5).")
    return np.linspace(float(margin), 1.0 - float(margin), int(resolution), dtype=np.float64)


def _volume_points(resolution: int, margin: float) -> tuple[np.ndarray, np.ndarray]:
    coords = _interior_coords(resolution, margin)
    x_grid, y_grid, z_grid = np.meshgrid(coords, coords, coords, indexing="xy")
    points = np.column_stack(
        [x_grid.reshape(-1), y_grid.reshape(-1), z_grid.reshape(-1)]
    )
    return coords, points


def _center_slice_points(resolution: int, margin: float, z_value: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coords = _interior_coords(resolution, margin)
    x_grid, y_grid = np.meshgrid(coords, coords, indexing="xy")
    points = np.column_stack(
        [
            x_grid.reshape(-1),
            y_grid.reshape(-1),
            np.full(x_grid.size, float(z_value), dtype=np.float64),
        ]
    )
    return coords, x_grid, y_grid, points


def _expand_spatial_angular(
    points_xyz: np.ndarray,
    theta: np.ndarray,
    phi: np.ndarray,
    directions_xyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points_xyz = np.asarray(points_xyz, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64).reshape(-1)
    phi = np.asarray(phi, dtype=np.float64).reshape(-1)
    directions_xyz = np.asarray(directions_xyz, dtype=np.float64).reshape(-1, 3)
    n_points = points_xyz.shape[0]
    n_dir = theta.size
    points_rep = np.repeat(points_xyz, n_dir, axis=0)
    theta_tile = np.tile(theta, n_points)
    phi_tile = np.tile(phi, n_points)
    dirs_tile = np.tile(directions_xyz, (n_points, 1))
    coords_5d = np.column_stack([points_rep, theta_tile, phi_tile])
    return coords_5d, points_rep, dirs_tile


def _predict_field(
    model: torch.nn.Module,
    device: torch.device,
    coords_5d: np.ndarray,
    *,
    batch_size: int,
) -> np.ndarray:
    return infer_intensity_points(model, coords_5d, device=device, batch_size=int(batch_size))


def _reference_field(
    points_rep: np.ndarray,
    dirs_rep: np.ndarray,
    *,
    physics: RadTrans3D_ThermalSingleBandPhysics,
    kappa: float,
    quadrature_order: int,
    chunk_size: int,
) -> np.ndarray:
    values, _ = evaluate_directional_reference_analytic(
        points_rep,
        dirs_rep,
        physics=physics,
        kappa=float(kappa),
        boundary_inflow_value=0.0,
        quadrature_order=int(quadrature_order),
        chunk_size=int(chunk_size),
    )
    return np.asarray(values, dtype=np.float64)


def _safe_metric(value: float) -> float:
    if np.isfinite(value):
        return float(value)
    return float("nan")


def _metrics(pred: np.ndarray, ref: np.ndarray, *, relative_floor: float) -> dict[str, float | int]:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    ref = np.asarray(ref, dtype=np.float64).reshape(-1)
    if pred.shape != ref.shape:
        raise ValueError(f"Prediction/reference shape mismatch: {pred.shape} vs {ref.shape}")
    diff = pred - ref
    abs_diff = np.abs(diff)
    ref_abs = np.abs(ref)
    valid = ref_abs > float(relative_floor)
    rel_pointwise = np.full_like(abs_diff, np.nan, dtype=np.float64)
    rel_pointwise[valid] = abs_diff[valid] / ref_abs[valid]
    ref_norm = float(np.linalg.norm(ref))
    rms_ref = float(np.sqrt(np.mean(np.square(ref))))
    rmse = float(np.sqrt(np.mean(np.square(diff))))
    return {
        "count": int(pred.size),
        "mean_abs_diff": float(np.mean(abs_diff)),
        "max_abs_diff": float(np.max(abs_diff)),
        "rmse": rmse,
        "q95_abs_diff": float(np.quantile(abs_diff, 0.95)),
        "q99_abs_diff": float(np.quantile(abs_diff, 0.99)),
        "relative_l2": _safe_metric(float(np.linalg.norm(diff) / ref_norm)) if ref_norm > 0 else float("nan"),
        "relative_rmse": _safe_metric(rmse / rms_ref) if rms_ref > 0 else float("nan"),
        "mean_relative_error": float(np.nanmean(rel_pointwise)) if np.any(valid) else float("nan"),
        "max_relative_error": float(np.nanmax(rel_pointwise)) if np.any(valid) else float("nan"),
        "q95_relative_error": float(np.nanquantile(rel_pointwise, 0.95)) if np.any(valid) else float("nan"),
        "relative_error_valid_count": int(np.sum(valid)),
        "relative_error_valid_fraction": float(np.mean(valid)),
        "mean_signed_diff": float(np.mean(diff)),
        "pred_min": float(np.min(pred)),
        "pred_max": float(np.max(pred)),
        "ref_min": float(np.min(ref)),
        "ref_max": float(np.max(ref)),
        "negative_prediction_count": int(np.sum(pred < 0.0)),
        "negative_prediction_fraction": float(np.mean(pred < 0.0)),
    }


def _write_metric_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _representative_slice_arrays(
    model: torch.nn.Module,
    device: torch.device,
    points_xyz: np.ndarray,
    direction_vec: np.ndarray,
    *,
    physics: RadTrans3D_ThermalSingleBandPhysics,
    kappa: float,
    quadrature_order: int,
    reference_chunk_size: int,
    pinn_batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    theta, phi = _direction_to_angles(direction_vec)
    coords = np.column_stack(
        [
            points_xyz,
            np.full(points_xyz.shape[0], theta, dtype=np.float64),
            np.full(points_xyz.shape[0], phi, dtype=np.float64),
        ]
    )
    dirs = np.tile(np.asarray(direction_vec, dtype=np.float64).reshape(1, 3), (points_xyz.shape[0], 1))
    pred = _predict_field(model, device, coords, batch_size=pinn_batch_size)
    ref = _reference_field(
        points_xyz,
        dirs,
        physics=physics,
        kappa=kappa,
        quadrature_order=quadrature_order,
        chunk_size=reference_chunk_size,
    )
    return pred, ref


def _plot_representative_slice(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    pred: np.ndarray,
    ref: np.ndarray,
    *,
    direction_name: str,
    direction_label: str,
    output_path: Path,
    relative_floor: float,
) -> dict[str, float | int]:
    pred_2d = np.asarray(pred, dtype=np.float64).reshape(x_grid.shape)
    ref_2d = np.asarray(ref, dtype=np.float64).reshape(x_grid.shape)
    abs_err = np.abs(pred_2d - ref_2d)
    rel_err = np.full_like(abs_err, np.nan, dtype=np.float64)
    valid = np.abs(ref_2d) > float(relative_floor)
    rel_err[valid] = abs_err[valid] / np.abs(ref_2d[valid])
    metrics = _metrics(pred_2d, ref_2d, relative_floor=relative_floor)

    field_min = float(min(np.min(pred_2d), np.min(ref_2d)))
    field_max = float(max(np.max(pred_2d), np.max(ref_2d)))
    abs_max = float(max(np.max(abs_err), 1.0e-12))
    rel_max = float(np.nanquantile(rel_err, 0.99)) if np.any(valid) else 1.0

    fig, axes = plt.subplots(1, 4, figsize=(16.4, 4.0), constrained_layout=True)
    panels = [
        ("Reference", ref_2d, "inferno", field_min, field_max, "I_ref"),
        ("PINN", pred_2d, "inferno", field_min, field_max, "I_PINN"),
        ("Absolute error", abs_err, "magma", 0.0, abs_max, "|err|"),
        ("Relative error", np.ma.masked_invalid(rel_err), "viridis", 0.0, max(rel_max, 1.0e-12), "|err|/|ref|"),
    ]
    for ax, (title, data, cmap, vmin, vmax, label) in zip(axes, panels):
        im = ax.imshow(
            data,
            origin="lower",
            extent=[float(np.min(x_grid)), float(np.max(x_grid)), float(np.min(y_grid)), float(np.max(y_grid))],
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            aspect="equal",
        )
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label=label)
    axes[2].text(
        0.02,
        0.98,
        (
            f"Rel-L2={metrics['relative_l2']:.3%}\n"
            f"MAE={metrics['mean_abs_diff']:.4f}\n"
            f"Max={metrics['max_abs_diff']:.4f}"
        ),
        transform=axes[2].transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.75, "pad": 4},
    )
    fig.suptitle(f"Forward directional intensity on center slice z=0.5: {direction_name} ({direction_label})")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return metrics


def evaluate_forward_directional_field(
    *,
    run_name: str,
    seed_dir: str,
    checkpoint_name: str,
    volume_resolution: int,
    slice_resolution: int,
    representative_slice_resolution: int,
    margin: float,
    center_z: float,
    quadrature_order: int,
    pinn_batch_size: int,
    reference_chunk_size: int,
    relative_floor: float,
    output_dir: Path | None,
) -> dict[str, object]:
    run_dir = RESULT_ROOT / run_name / seed_dir
    checkpoint_path = run_dir / checkpoint_name
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    output_dir = output_dir or OUTPUT_ROOT / run_name / seed_dir
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    case_config = get_thermal_case(DEFAULT_CASE_NAME)
    model = _build_model(run_dir, checkpoint_path, device=device)
    physics, runtime = _build_physics(run_dir, device=device)

    theta = physics.theta_flat.detach().cpu().numpy().astype(np.float64)
    phi = physics.phi_flat.detach().cpu().numpy().astype(np.float64)
    directions = physics.dir_vectors.detach().cpu().numpy().astype(np.float64)
    n_dir = int(theta.size)

    _, volume_spatial_points = _volume_points(volume_resolution, margin)
    _, slice_x_grid, slice_y_grid, slice_spatial_points = _center_slice_points(
        slice_resolution,
        margin,
        center_z,
    )

    volume_coords, volume_points_rep, volume_dirs_rep = _expand_spatial_angular(
        volume_spatial_points,
        theta,
        phi,
        directions,
    )
    slice_coords, slice_points_rep, slice_dirs_rep = _expand_spatial_angular(
        slice_spatial_points,
        theta,
        phi,
        directions,
    )

    volume_pred = _predict_field(model, device, volume_coords, batch_size=pinn_batch_size)
    volume_ref = _reference_field(
        volume_points_rep,
        volume_dirs_rep,
        physics=physics,
        kappa=case_config.kappa_default,
        quadrature_order=quadrature_order,
        chunk_size=reference_chunk_size,
    )
    slice_pred = _predict_field(model, device, slice_coords, batch_size=pinn_batch_size)
    slice_ref = _reference_field(
        slice_points_rep,
        slice_dirs_rep,
        physics=physics,
        kappa=case_config.kappa_default,
        quadrature_order=quadrature_order,
        chunk_size=reference_chunk_size,
    )

    volume_metrics = _metrics(volume_pred, volume_ref, relative_floor=relative_floor)
    center_slice_metrics = _metrics(slice_pred, slice_ref, relative_floor=relative_floor)

    representative_metrics: dict[str, object] = {}
    _, rep_x_grid, rep_y_grid, rep_points = _center_slice_points(
        representative_slice_resolution,
        margin,
        center_z,
    )
    for direction_name, spec in REPRESENTATIVE_DIRECTIONS.items():
        vector = np.asarray(spec["vector"], dtype=np.float64)
        pred, ref = _representative_slice_arrays(
            model,
            device,
            rep_points,
            vector,
            physics=physics,
            kappa=case_config.kappa_default,
            quadrature_order=quadrature_order,
            reference_chunk_size=reference_chunk_size,
            pinn_batch_size=pinn_batch_size,
        )
        figure_path = figures_dir / f"forward_directional_center_slice_{direction_name}.png"
        metrics = _plot_representative_slice(
            rep_x_grid,
            rep_y_grid,
            pred,
            ref,
            direction_name=direction_name,
            direction_label=str(spec["label"]),
            output_path=figure_path,
            relative_floor=relative_floor,
        )
        representative_metrics[direction_name] = {
            "direction_vector": [float(v) for v in vector],
            "label": spec["label"],
            "metrics": metrics,
            "figure_path": _path_relative(figure_path),
        }

    rows = [
        {"scope": "full_volume_all_quadrature_directions", **volume_metrics},
        {"scope": "center_slice_z0.5_all_quadrature_directions", **center_slice_metrics},
    ]
    for direction_name, payload in representative_metrics.items():
        metrics = payload["metrics"]
        rows.append({"scope": f"center_slice_z0.5_representative_{direction_name}", **metrics})

    csv_path = output_dir / "forward_directional_field_error_table.csv"
    _write_metric_csv(csv_path, rows)

    summary = {
        "case_name": DEFAULT_CASE_NAME,
        "run_name": run_name,
        "seed_dir": seed_dir,
        "run_dir": _path_relative(run_dir),
        "checkpoint_name": checkpoint_name,
        "checkpoint_path": _path_relative(checkpoint_path),
        "device_used": str(device),
        "radiance_mode": str(runtime["radiance_mode"]),
        "temperature_field": "T(x,y,z)=1800-600*((x-0.5)^2+(y-0.5)^2+(z-0.5)^2)",
        "reference_method": {
            "type": "pure_absorption_characteristic_integral",
            "quadrature": "Gauss-Legendre",
            "quadrature_order": int(quadrature_order),
            "kappa": float(case_config.kappa_default),
            "boundary_inflow_value": 0.0,
        },
        "grid": {
            "volume_resolution": int(volume_resolution),
            "slice_resolution": int(slice_resolution),
            "representative_slice_resolution": int(representative_slice_resolution),
            "margin": float(margin),
            "center_z": float(center_z),
            "spatial_volume_points": int(volume_spatial_points.shape[0]),
            "spatial_center_slice_points": int(slice_spatial_points.shape[0]),
            "quadrature_directions": n_dir,
            "volume_query_count": int(volume_pred.size),
            "center_slice_query_count": int(slice_pred.size),
            "relative_error_floor": float(relative_floor),
        },
        "metrics": {
            "full_volume_all_quadrature_directions": volume_metrics,
            "center_slice_z0.5_all_quadrature_directions": center_slice_metrics,
            "representative_center_slices": representative_metrics,
        },
        "outputs": {
            "summary_json": _path_relative(output_dir / "forward_directional_field_error_summary.json"),
            "metric_csv": _path_relative(csv_path),
            "figure_dir": _path_relative(figures_dir),
        },
        "notes": [
            "The full-volume and center-slice metrics aggregate over the model's angular quadrature directions.",
            "The spatial grid intentionally avoids the exact boundary by margin to keep pointwise relative error meaningful near cold/vacuum inflow boundaries.",
            "Relative-L2 is the most stable relative metric; pointwise relative errors are reported only where |I_ref| exceeds relative_error_floor.",
        ],
    }
    _write_json(output_dir / "forward_directional_field_error_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare the forward PINN directional intensity field with a pure-absorption reference."
    )
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--seed-dir", default=DEFAULT_SEED_DIR)
    parser.add_argument("--checkpoint-name", default="model_best_by_validation_state_dict.pt")
    parser.add_argument("--volume-resolution", type=int, default=9)
    parser.add_argument("--slice-resolution", type=int, default=25)
    parser.add_argument("--representative-slice-resolution", type=int, default=51)
    parser.add_argument("--margin", type=float, default=0.02)
    parser.add_argument("--center-z", type=float, default=0.5)
    parser.add_argument("--quadrature-order", type=int, default=64)
    parser.add_argument("--pinn-batch-size", type=int, default=8192)
    parser.add_argument("--reference-chunk-size", type=int, default=2048)
    parser.add_argument("--relative-floor", type=float, default=1.0e-8)
    parser.add_argument("--output-dir", default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    summary = evaluate_forward_directional_field(
        run_name=args.run_name,
        seed_dir=args.seed_dir,
        checkpoint_name=args.checkpoint_name,
        volume_resolution=args.volume_resolution,
        slice_resolution=args.slice_resolution,
        representative_slice_resolution=args.representative_slice_resolution,
        margin=args.margin,
        center_z=args.center_z,
        quadrature_order=args.quadrature_order,
        pinn_batch_size=args.pinn_batch_size,
        reference_chunk_size=args.reference_chunk_size,
        relative_floor=args.relative_floor,
        output_dir=Path(args.output_dir) if args.output_dir else None,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
