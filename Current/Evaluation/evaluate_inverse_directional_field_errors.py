"""Evaluate joint-inverse directional intensity over space and angle.

This script adds the missing inverse-side analogue of
``evaluate_forward_directional_field_errors.py``: it loads a trained joint
inverse run, evaluates the recovered intensity network
``I(x, y, z, theta, phi)`` on a full spatial grid and all discrete-ordinates
directions, and compares it with either

* an independent pure-absorption characteristic integral, or
* the forward PINN model that generated the synthetic CCD measurements.

The first option is appropriate for TH_A/PureAbsorption comparison with
literature-style exact/reference errors. The second option is the only honest
full-field reference for the current scattering inverse experiments because no
closed-form scattering solution is available in this project.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from Current.Configs.thermal_cases import get_thermal_case
from Current.EquationModels.RadTrans3D_ThermalSingleBand import (
    RadTrans3D_ThermalSingleBandPhysics,
)
from Current.Models.ModelClassTorch2 import Pinns
from Current.Models.joint_inverse_fields import JointInverseFields
from Current.Solvers.Reference.pure_absorption_reference import (
    evaluate_directional_reference_analytic,
)
from Current.Training.inverse_joint_helpers import build_forward_physics_for_inverse
from Current.Utils.error_metrics import relative_error_statistics, safe_relative_l2
from Current.Utils.infer_intensity_points import infer_intensity_points


SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]
SHORT_RETURN_ROOT = Path("C:/Chapter5")
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "Artifacts" / "Inverse_Directional_Field_Comparison"

PAPER_BASELINE = {
    "paper": "Mishra & Molinaro, Physics informed neural networks for simulating radiative transfer",
    "section": "Inverse problems, 3D steady-state RTE example, Table 6",
    "u_relative_l2_percent": 0.65,
    "k_relative_l2_percent": 2.8,
    "G_relative_l2_percent": 0.073,
    "notes": [
        "The paper reports u, k, and G relative L2 errors for a manufactured inverse problem.",
        "Its inverse target is the absorption coefficient k(x), not temperature or blackbody radiance.",
    ],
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


def _load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    if not isinstance(state, dict):
        raise TypeError(f"Expected a state_dict at {path}, got {type(state)!r}.")
    return state


def _resolve_existing_path(raw_path: str | Path, *, summary_path: Path | None = None) -> Path:
    raw = Path(str(raw_path))
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.extend([PROJECT_ROOT / raw, SHORT_RETURN_ROOT / raw])
        if summary_path is not None:
            candidates.append(summary_path.parent / raw)

    raw_text = str(raw_path).replace("\\", "/")
    marker = "Chapter5_MultiCCD_PINN/"
    if marker in raw_text:
        tail = raw_text.split(marker, 1)[1]
        candidates.extend([PROJECT_ROOT / tail, SHORT_RETURN_ROOT / tail])

    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not resolve path. Tried: "
        + "; ".join(str(candidate) for candidate in candidates)
    )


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


def _build_inverse_intensity_model(summary: dict[str, object], run_dir: Path, device: torch.device):
    preset = summary.get("quality_preset")
    if not isinstance(preset, dict):
        raise KeyError("joint_inverse_summary.json does not contain quality_preset.")

    ib_grid_shape = summary.get("ib_grid_shape")
    if ib_grid_shape is not None:
        ib_grid_shape = tuple(int(v) for v in ib_grid_shape)

    fields = JointInverseFields(
        intensity_hidden_layers=int(preset["intensity_hidden_layers"]),
        intensity_neurons=int(preset["intensity_neurons"]),
        ib_hidden_layers=int(summary.get("ib_hidden_layers", preset.get("ib_hidden_layers", 3))),
        ib_neurons=int(summary.get("ib_neurons", preset.get("ib_neurons", 32))),
        activation=str(preset["activation"]),
        ib_representation=str(summary.get("ib_representation", preset.get("ib_representation", "grid"))),
        ib_grid_shape=ib_grid_shape,
    )
    intensity_path = run_dir / "intensity_model_state_dict.pt"
    fields.intensity_model.load_state_dict(_load_state_dict(intensity_path))
    fields.intensity_model.to(device)
    fields.intensity_model.eval()
    return fields.intensity_model


def _build_forward_model_from_state_dict(checkpoint_path: Path, device: torch.device):
    run_dir = checkpoint_path.parent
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
    model.load_state_dict(_load_state_dict(checkpoint_path))
    model.to(device)
    model.eval()
    return model


def _build_physics_from_summary(summary: dict[str, object], device: torch.device) -> RadTrans3D_ThermalSingleBandPhysics:
    case_config = get_thermal_case(str(summary["case_name"]))
    preset = summary.get("quality_preset")
    if not isinstance(preset, dict):
        raise KeyError("joint_inverse_summary.json does not contain quality_preset.")
    return build_forward_physics_for_inverse(
        case_config=case_config,
        wavelength_nm=float(case_config.wavelength_nm),
        n_theta=int(preset["n_theta"]),
        n_phi=int(preset["n_phi"]),
        radiance_mode=str(summary.get("radiance_mode", preset["radiance_mode"])),
        reference_temperature_k=float(summary.get("reference_temperature_k", preset["reference_temperature_k"])),
        device=device,
    )


def _uniform_cell_center_grid(grid_shape: Iterable[int]) -> np.ndarray:
    nx, ny, nz = (int(v) for v in grid_shape)
    xs = (np.arange(nx, dtype=np.float64) + 0.5) / float(nx)
    ys = (np.arange(ny, dtype=np.float64) + 0.5) / float(ny)
    zs = (np.arange(nz, dtype=np.float64) + 0.5) / float(nz)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="xy")
    return np.column_stack([xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)])


def _expand_spatial_angular(
    points_xyz: np.ndarray,
    physics: RadTrans3D_ThermalSingleBandPhysics,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    theta = physics.theta_flat.detach().cpu().numpy().astype(np.float64)
    phi = physics.phi_flat.detach().cpu().numpy().astype(np.float64)
    directions = physics.dir_vectors.detach().cpu().numpy().astype(np.float64)
    n_points = int(points_xyz.shape[0])
    points_rep = np.repeat(np.asarray(points_xyz, dtype=np.float64), theta.size, axis=0)
    theta_tile = np.tile(theta, n_points)
    phi_tile = np.tile(phi, n_points)
    dirs_tile = np.tile(directions, (n_points, 1))
    coords_5d = np.column_stack([points_rep, theta_tile, phi_tile])
    weights = np.tile(
        physics.solid_angle_weights.detach().cpu().numpy().astype(np.float64),
        n_points,
    )
    return coords_5d, points_rep, dirs_tile, weights


def _weighted_relative_l2(delta: np.ndarray, reference: np.ndarray, weights: np.ndarray) -> float | None:
    delta = np.asarray(delta, dtype=np.float64).reshape(-1)
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    numerator = float(np.sum(weights * np.square(delta)))
    denominator = float(np.sum(weights * np.square(reference)))
    if denominator > 1.0e-24:
        return float(np.sqrt(numerator / denominator))
    if numerator <= 1.0e-24:
        return 0.0
    return None


def _metrics(pred: np.ndarray, ref: np.ndarray, weights: np.ndarray) -> dict[str, float | int | None]:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    ref = np.asarray(ref, dtype=np.float64).reshape(-1)
    diff = pred - ref
    abs_diff = np.abs(diff)
    return {
        "count": int(pred.size),
        "mean_abs_diff": float(np.mean(abs_diff)),
        "max_abs_diff": float(np.max(abs_diff)),
        "rmse": float(np.sqrt(np.mean(np.square(diff)))),
        "q95_abs_diff": float(np.quantile(abs_diff, 0.95)),
        "q99_abs_diff": float(np.quantile(abs_diff, 0.99)),
        "relative_l2": safe_relative_l2(diff, ref),
        "relative_l2_percent": None if safe_relative_l2(diff, ref) is None else 100.0 * float(safe_relative_l2(diff, ref)),
        "solid_angle_weighted_relative_l2": _weighted_relative_l2(diff, ref, weights),
        "solid_angle_weighted_relative_l2_percent": (
            None
            if _weighted_relative_l2(diff, ref, weights) is None
            else 100.0 * float(_weighted_relative_l2(diff, ref, weights))
        ),
        **relative_error_statistics(pred, ref, atol=1.0e-8),
        "mean_signed_diff": float(np.mean(diff)),
        "pred_min": float(np.min(pred)),
        "pred_max": float(np.max(pred)),
        "ref_min": float(np.min(ref)),
        "ref_max": float(np.max(ref)),
        "negative_prediction_count": int(np.count_nonzero(pred < 0.0)),
        "negative_prediction_fraction": float(np.mean(pred < 0.0)),
    }


def _reference_values(
    *,
    reference_mode: str,
    summary: dict[str, object],
    summary_path: Path,
    physics: RadTrans3D_ThermalSingleBandPhysics,
    points_rep: np.ndarray,
    dirs_rep: np.ndarray,
    coords_5d: np.ndarray,
    device: torch.device,
    batch_size: int,
    quadrature_order: int,
    reference_chunk_size: int,
) -> tuple[np.ndarray, dict[str, object]]:
    mode = str(reference_mode)
    if mode == "auto":
        mode = "pure_absorption_exact" if abs(float(summary.get("sigma_s", 0.0))) < 1.0e-12 else "forward_pinn"

    if mode == "pure_absorption_exact":
        values, _ = evaluate_directional_reference_analytic(
            points_rep,
            dirs_rep,
            physics=physics,
            kappa=float(summary.get("kappa", get_thermal_case(str(summary["case_name"])).kappa_default)),
            boundary_inflow_value=0.0,
            quadrature_order=int(quadrature_order),
            chunk_size=int(reference_chunk_size),
        )
        return np.asarray(values, dtype=np.float64), {
            "mode": mode,
            "type": "independent_characteristic_integral",
            "quadrature_order": int(quadrature_order),
            "chunk_size": int(reference_chunk_size),
        }

    if mode == "forward_pinn":
        metadata = summary.get("measurement_metadata")
        if not isinstance(metadata, dict):
            raise KeyError("summary has no measurement_metadata for forward_pinn reference.")
        source_artifact = metadata.get("source_model_artifact")
        if not source_artifact:
            raise KeyError("measurement_metadata has no source_model_artifact.")
        checkpoint = _resolve_existing_path(str(source_artifact), summary_path=summary_path)
        forward_model = _build_forward_model_from_state_dict(checkpoint, device=device)
        values = infer_intensity_points(forward_model, coords_5d, device=device, batch_size=int(batch_size))
        return np.asarray(values, dtype=np.float64), {
            "mode": mode,
            "type": "source_forward_pinn_pseudo_reference",
            "source_model_artifact": _path_relative(checkpoint),
            "warning": (
                "This is not an independent exact scattering solution; it is the forward PINN "
                "used to generate the synthetic CCD measurement field."
            ),
        }

    raise ValueError("reference_mode must be auto, pure_absorption_exact, or forward_pinn.")


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_summary(
    *,
    summary_path: Path,
    reference_mode: str,
    grid_shape: tuple[int, int, int] | None,
    batch_size: int,
    quadrature_order: int,
    reference_chunk_size: int,
    output_root: Path,
) -> dict[str, object]:
    summary_path = _resolve_existing_path(summary_path)
    summary = _read_json(summary_path)
    run_dir = summary_path.parent
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    physics = _build_physics_from_summary(summary, device=device)
    model = _build_inverse_intensity_model(summary, run_dir, device=device)
    resolved_grid_shape = (
        tuple(int(v) for v in grid_shape)
        if grid_shape is not None
        else tuple(int(v) for v in summary.get("evaluation", {}).get("grid_shape", summary.get("ib_grid_shape", [12, 12, 12])))
    )

    spatial_points = _uniform_cell_center_grid(resolved_grid_shape)
    coords_5d, points_rep, dirs_rep, angle_weights = _expand_spatial_angular(spatial_points, physics)
    pred = infer_intensity_points(model, coords_5d, device=device, batch_size=int(batch_size))
    ref, reference_info = _reference_values(
        reference_mode=reference_mode,
        summary=summary,
        summary_path=summary_path,
        physics=physics,
        points_rep=points_rep,
        dirs_rep=dirs_rep,
        coords_5d=coords_5d,
        device=device,
        batch_size=int(batch_size),
        quadrature_order=int(quadrature_order),
        reference_chunk_size=int(reference_chunk_size),
    )
    metric = _metrics(pred, ref, angle_weights)

    case_name = str(summary["case_name"])
    run_name = str(summary["run_name"])
    seed_name = run_dir.name
    out_dir = output_root / case_name / run_name / seed_name
    out_dir.mkdir(parents=True, exist_ok=True)

    comparison = {
        "paper_u_relative_l2_percent": PAPER_BASELINE["u_relative_l2_percent"],
        "this_run_relative_l2_percent": metric["relative_l2_percent"],
        "this_run_solid_angle_weighted_relative_l2_percent": metric[
            "solid_angle_weighted_relative_l2_percent"
        ],
        "ratio_to_paper_u_unweighted": (
            None
            if metric["relative_l2_percent"] is None
            else float(metric["relative_l2_percent"]) / float(PAPER_BASELINE["u_relative_l2_percent"])
        ),
        "ratio_to_paper_u_solid_angle_weighted": (
            None
            if metric["solid_angle_weighted_relative_l2_percent"] is None
            else float(metric["solid_angle_weighted_relative_l2_percent"]) / float(PAPER_BASELINE["u_relative_l2_percent"])
        ),
    }
    payload = {
        "case_name": case_name,
        "run_name": run_name,
        "seed_dir": seed_name,
        "summary_path": _path_relative(summary_path),
        "device_used": str(device),
        "grid": {
            "spatial_grid_shape": [int(v) for v in resolved_grid_shape],
            "spatial_points": int(spatial_points.shape[0]),
            "angular_directions": int(physics.n_dir),
            "n_theta": int(physics.n_theta),
            "n_phi": int(physics.n_phi),
            "query_count": int(coords_5d.shape[0]),
            "coordinate_order": "(x, y, z, theta, phi)",
        },
        "reference": reference_info,
        "metrics": metric,
        "paper_baseline": PAPER_BASELINE,
        "paper_comparison": comparison,
        "source_inverse_metrics": {
            "measurement_relative_l2_percent": 100.0
            * float(summary["evaluation"]["measurement_fit"]["relative_l2"]),
            "ib_relative_l2_percent": 100.0
            * float(summary["evaluation"]["ib_reconstruction"]["relative_l2"]),
            "temperature_relative_l2_percent": 100.0
            * float(summary["evaluation"]["temperature_reconstruction"]["relative_l2"]),
            "temperature_rmse_k": float(summary["evaluation"]["temperature_reconstruction"]["rmse_k"]),
        },
        "notes": [
            "relative_l2 is the direct discrete norm over all generated space-angle query rows.",
            "solid_angle_weighted_relative_l2 additionally weights each direction by the discrete-ordinates solid-angle quadrature weight.",
            "For scattering cases, forward_pinn reference is a pseudo-reference rather than an independent exact solution.",
        ],
    }
    _write_json(out_dir / "inverse_directional_field_error_summary.json", payload)
    _write_csv(
        out_dir / "inverse_directional_field_error_table.csv",
        [
            {
                "case_name": case_name,
                "run_name": run_name,
                "seed_dir": seed_name,
                "reference_mode": reference_info["mode"],
                **metric,
                **comparison,
            }
        ],
    )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate joint-inverse I(x,omega) over full spatial grid and all angular quadrature directions."
    )
    parser.add_argument("--summary", action="append", required=True, help="Path to joint_inverse_summary.json. May be repeated.")
    parser.add_argument("--reference-mode", default="auto", choices=["auto", "pure_absorption_exact", "forward_pinn"])
    parser.add_argument("--grid-shape", type=int, nargs=3, default=None)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--quadrature-order", type=int, default=64)
    parser.add_argument("--reference-chunk-size", type=int, default=2048)
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--aggregate-name", default="inverse_directional_field_error_comparison")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output_root = Path(args.output_root)
    rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    for raw_summary in args.summary:
        payload = evaluate_summary(
            summary_path=Path(raw_summary),
            reference_mode=str(args.reference_mode),
            grid_shape=tuple(args.grid_shape) if args.grid_shape is not None else None,
            batch_size=int(args.batch_size),
            quadrature_order=int(args.quadrature_order),
            reference_chunk_size=int(args.reference_chunk_size),
            output_root=output_root,
        )
        summaries.append(payload)
        metrics = payload["metrics"]
        comparison = payload["paper_comparison"]
        rows.append(
            {
                "case_name": payload["case_name"],
                "run_name": payload["run_name"],
                "seed_dir": payload["seed_dir"],
                "reference_mode": payload["reference"]["mode"],
                "query_count": payload["grid"]["query_count"],
                "relative_l2_percent": metrics["relative_l2_percent"],
                "solid_angle_weighted_relative_l2_percent": metrics[
                    "solid_angle_weighted_relative_l2_percent"
                ],
                "paper_u_relative_l2_percent": PAPER_BASELINE["u_relative_l2_percent"],
                "ratio_to_paper_u_unweighted": comparison["ratio_to_paper_u_unweighted"],
                "ratio_to_paper_u_solid_angle_weighted": comparison[
                    "ratio_to_paper_u_solid_angle_weighted"
                ],
                "mean_abs_diff": metrics["mean_abs_diff"],
                "rmse": metrics["rmse"],
                "negative_prediction_fraction": metrics["negative_prediction_fraction"],
                "temperature_relative_l2_percent": payload["source_inverse_metrics"][
                    "temperature_relative_l2_percent"
                ],
                "temperature_rmse_k": payload["source_inverse_metrics"]["temperature_rmse_k"],
            }
        )
    output_root.mkdir(parents=True, exist_ok=True)
    aggregate_json = output_root / f"{args.aggregate_name}.json"
    aggregate_csv = output_root / f"{args.aggregate_name}.csv"
    _write_json(
        aggregate_json,
        {
            "paper_baseline": PAPER_BASELINE,
            "rows": rows,
            "summaries": summaries,
        },
    )
    _write_csv(aggregate_csv, rows)
    print(json.dumps({"aggregate_json": _path_relative(aggregate_json), "rows": rows}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
