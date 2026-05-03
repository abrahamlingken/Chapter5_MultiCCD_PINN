"""Boundary-only audit for Stage 2A.Fix-BC."""

from __future__ import annotations

import argparse
import csv
import json
import math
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
    from Current.Configs.thermal_cases import get_thermal_case  # noqa: E402
    from Current.Evaluation.generate_ccd_synthetic_dataset import _load_model  # noqa: E402
    from Current.EquationModels.RadTrans3D_ThermalSingleBand import (  # noqa: E402
        RadTrans3D_ThermalSingleBandPhysics,
    )
    from Current.Utils.io_formats import load_json, save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Configs.thermal_cases import get_thermal_case  # noqa: E402
    from Current.Evaluation.generate_ccd_synthetic_dataset import _load_model  # noqa: E402
    from Current.EquationModels.RadTrans3D_ThermalSingleBand import (  # noqa: E402
        RadTrans3D_ThermalSingleBandPhysics,
    )
    from Current.Utils.io_formats import load_json, save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir  # noqa: E402


DEFAULT_CASE = "TH_A_PureAbsorption"
DEFAULT_MODEL_RUN = (
    PROJECT_ROOT / "Results" / "Chapter5_Forward_SlightlyStronger" / "TH_A" / "smoke"
)
SDOTN_BINS = np.array([-1.001, -0.8, -0.6, -0.4, -0.2, 0.0], dtype=np.float64)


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


def _stats(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    negative_count = int(np.count_nonzero(values < 0.0))
    above_one_count = int(np.count_nonzero(values > 1.0))
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "rmse": float(np.sqrt(np.mean(np.square(values)))),
        "q50": float(np.quantile(values, 0.50)),
        "q90": float(np.quantile(values, 0.90)),
        "q95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
        "min": float(np.min(values)),
        "positive_fraction": float(np.count_nonzero(values > 0.0) / max(1, values.size)),
        "negative_count": negative_count,
        "negative_fraction": float(negative_count / max(1, values.size)),
        "count_above_1": above_one_count,
        "fraction_above_1": float(above_one_count / max(1, values.size)),
    }


def _normals_from_points(points_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points_xyz, dtype=np.float64)
    normals = np.zeros_like(points)
    names: list[str] = []
    for idx, (x, y, z) in enumerate(points):
        if x < 0.01:
            normals[idx] = (-1.0, 0.0, 0.0)
            names.append("x_minus")
        elif x > 0.99:
            normals[idx] = (1.0, 0.0, 0.0)
            names.append("x_plus")
        elif y < 0.01:
            normals[idx] = (0.0, -1.0, 0.0)
            names.append("y_minus")
        elif y > 0.99:
            normals[idx] = (0.0, 1.0, 0.0)
            names.append("y_plus")
        elif z < 0.01:
            normals[idx] = (0.0, 0.0, -1.0)
            names.append("z_minus")
        elif z > 0.99:
            normals[idx] = (0.0, 0.0, 1.0)
            names.append("z_plus")
        else:
            raise ValueError("Boundary point is not on a recognized unit-cube face.")
    return normals, np.asarray(names, dtype=object)


def _build_physics_from_run_dir(
    run_dir: Path,
    *,
    case_name: str,
    device: torch.device,
) -> RadTrans3D_ThermalSingleBandPhysics:
    case_config = get_thermal_case(case_name)
    physics_config = load_json(run_dir / "physics_config.json")
    return RadTrans3D_ThermalSingleBandPhysics(
        kappa_lambda_default=float(case_config.kappa_default),
        sigma_s_lambda_default=float(case_config.sigma_s_default),
        g_default=float(case_config.g_default),
        wavelength_nm=float(physics_config["wavelength_nm"]),
        temperature_default_k=float(case_config.temperature_default_k),
        n_theta=int(physics_config["n_theta"]),
        n_phi=int(physics_config["n_phi"]),
        dev=device,
        radiance_mode=str(physics_config["radiance_mode"]),
        normalized_reference_temperature_k=float(
            physics_config["normalized_reference_temperature_k"]
        ),
        radiance_scale_mode=str(physics_config["radiance_scale_mode"]),
        source_scale_mode=str(physics_config["source_scale_mode"]),
        residual_scale_mode=str(physics_config["residual_scale_mode"]),
        reference_radiance_temperature_k=float(
            physics_config["reference_radiance_temperature_k"]
        ),
        explicit_radiance_scale=physics_config.get("explicit_radiance_scale"),
        explicit_source_scale=physics_config.get("explicit_source_scale"),
        explicit_residual_scale=physics_config.get("explicit_residual_scale"),
        boundary_mode=str(physics_config["boundary_mode"]),
    )


def audit_boundary_only(
    *,
    checkpoint_path: Path,
    case_name: str,
    outdir: Path,
    n_boundary_samples: int,
    sampling_seed: int,
) -> dict[str, object]:
    outdir = ensure_dir(outdir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, model_artifact_type = _load_model(checkpoint_path, device)
    physics = _build_physics_from_run_dir(
        checkpoint_path.parent,
        case_name=case_name,
        device=device,
    )
    boundary_inputs, _ = physics.generate_boundary_points(
        int(n_boundary_samples),
        sampling_seed=int(sampling_seed),
    )
    coords = boundary_inputs.detach().cpu().numpy().astype(np.float64)
    points_xyz = coords[:, :3]
    theta = coords[:, 3]
    phi = coords[:, 4]
    directions = np.column_stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    )
    normals, surface_names = _normals_from_points(points_xyz)
    s_dot_n = np.sum(normals * directions, axis=1)
    inflow_mask = s_dot_n < 0.0

    inflow_coords = coords[inflow_mask]
    inflow_surface_names = surface_names[inflow_mask]
    inflow_s_dot_n = s_dot_n[inflow_mask]
    predictions = np.asarray(
        model(torch.tensor(inflow_coords, dtype=torch.float32, device=device))
        .detach()
        .cpu()
        .numpy(),
        dtype=np.float64,
    ).reshape(-1)

    overall = _stats(predictions)
    overall.update(
        {
            "target_value": 0.0,
            "sampled_boundary_points": int(coords.shape[0]),
            "sampled_inflow_points": int(inflow_coords.shape[0]),
            "mean_signed_prediction": float(np.mean(predictions)),
            "baseline_present": bool(
                abs(float(np.mean(predictions))) > 1.0e-3
                or float(np.quantile(predictions, 0.95)) > 1.0e-2
            ),
        }
    )

    by_surface_rows: list[dict[str, object]] = []
    for surface_name in sorted(np.unique(inflow_surface_names).tolist()):
        mask = inflow_surface_names == surface_name
        row = {"surface": surface_name}
        row.update(_stats(predictions[mask]))
        row["s_dot_n_mean"] = float(np.mean(inflow_s_dot_n[mask]))
        by_surface_rows.append(row)

    by_sdotn_rows: list[dict[str, object]] = []
    for left, right in zip(SDOTN_BINS[:-1], SDOTN_BINS[1:]):
        if right == 0.0:
            mask = (inflow_s_dot_n >= left) & (inflow_s_dot_n <= right)
        else:
            mask = (inflow_s_dot_n >= left) & (inflow_s_dot_n < right)
        if not np.any(mask):
            continue
        row = {"s_dot_n_bin": f"[{left:.1f}, {right:.1f}{']' if right == 0.0 else ')'}"}
        row["left"] = float(left)
        row["right"] = float(right)
        row.update(_stats(predictions[mask]))
        by_sdotn_rows.append(row)

    inflow_rows: list[dict[str, object]] = []
    for idx in range(int(predictions.size)):
        inflow_rows.append(
            {
                "index": idx,
                "surface": str(inflow_surface_names[idx]),
                "rb_x": float(inflow_coords[idx, 0]),
                "rb_y": float(inflow_coords[idx, 1]),
                "rb_z": float(inflow_coords[idx, 2]),
                "theta": float(inflow_coords[idx, 3]),
                "phi": float(inflow_coords[idx, 4]),
                "s_dot_n": float(inflow_s_dot_n[idx]),
                "prediction": float(predictions[idx]),
            }
        )

    figure_dir = ensure_dir(outdir / "figures")
    hist_path = figure_dir / "boundary_inflow_prediction_histogram.png"
    plt.figure(figsize=(8, 5))
    plt.hist(predictions, bins=80, color="#275dad", edgecolor="white")
    plt.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    plt.title("Stage 2A.Fix-BC inflow boundary predictions")
    plt.xlabel("Predicted inflow radiance (target = 0)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(hist_path, dpi=180)
    plt.close()

    surface_plot_path = figure_dir / "boundary_inflow_prediction_by_surface.png"
    surface_order = [row["surface"] for row in by_surface_rows]
    surface_data = [predictions[inflow_surface_names == name] for name in surface_order]
    plt.figure(figsize=(9, 5))
    plt.boxplot(surface_data, tick_labels=surface_order, showfliers=False)
    plt.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    plt.title("Stage 2A.Fix-BC inflow predictions by surface")
    plt.ylabel("Predicted inflow radiance")
    plt.tight_layout()
    plt.savefig(surface_plot_path, dpi=180)
    plt.close()

    inflow_csv_path = outdir / "boundary_inflow_predictions.csv"
    _write_csv(inflow_csv_path, inflow_rows)

    summary = {
        "audit_kind": "boundary_only_inflow",
        "case_name": case_name,
        "checkpoint_path": _path_relative_to_project(checkpoint_path),
        "model_artifact_type": model_artifact_type,
        "device": str(device),
        "overall": overall,
        "by_surface": by_surface_rows,
        "by_sdotn_bin": by_sdotn_rows,
        "s_dot_n_bins": [float(item) for item in SDOTN_BINS.tolist()],
        "figure_paths": {
            "boundary_inflow_prediction_histogram": _path_relative_to_project(hist_path),
            "boundary_inflow_prediction_by_surface": _path_relative_to_project(surface_plot_path),
        },
        "inflow_csv_path": _path_relative_to_project(inflow_csv_path),
        "notes": [
            "Only inflow rays with s·n < 0 are included; their theoretical target is 0 under cold/vacuum inflow.",
            "This audit is for raw PINN checkpoints only and does not use contracted outputs.",
        ],
    }
    save_json(summary, outdir / "boundary_audit_summary.json")
    _write_csv(outdir / "boundary_audit_by_surface.csv", by_surface_rows)
    _write_csv(outdir / "boundary_audit_by_sdotn.csv", by_sdotn_rows)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a boundary-only inflow audit for a Chapter 5 forward checkpoint."
    )
    parser.add_argument("--checkpoint-path", default=str(DEFAULT_MODEL_RUN / "model_state_dict.pt"))
    parser.add_argument("--case", default=DEFAULT_CASE)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--n-boundary-samples", type=int, default=120000)
    parser.add_argument("--sampling-seed", type=int, default=48)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    summary = audit_boundary_only(
        checkpoint_path=Path(args.checkpoint_path),
        case_name=str(args.case),
        outdir=Path(args.outdir),
        n_boundary_samples=int(args.n_boundary_samples),
        sampling_seed=int(args.sampling_seed),
    )
    print(json.dumps(summary["overall"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
