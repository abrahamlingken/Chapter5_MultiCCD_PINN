#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 1B.2 single-band thermal forward training scaffold for Chapter 5.

This script does not claim thesis-grade ``I_exa`` generation. Its role in
Stage 1B.2 is narrower and explicit:

1. keep the Chapter 5 forward state variable as directional radiance
   ``I(x, y, z, theta, phi)``
2. expose the quality preset -> radiance mode -> residual scaling mapping
3. restore Chapter 4-style residual weighting and residual chunking in a
   project-local, lightweight form
4. produce unambiguous run artifacts and metadata for later Stage 1C tooling

By default the script performs a dry-run/scaffold pass. Training happens only
when ``--execute-training`` is requested.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Configs.forward_quality import (  # noqa: E402
        get_forward_quality_preset,
        list_forward_quality_preset_names,
    )
    from Current.Configs.reference_benchmarks import get_reference_benchmark  # noqa: E402
    from Current.Configs.thermal_cases import (  # noqa: E402
        THERMAL_CASES,
        get_thermal_case,
    )
    from Current.EquationModels.RadTrans3D_ThermalSingleBand import (  # noqa: E402
        RadTrans3D_ThermalSingleBandPhysics,
    )
    from Current.Models.ModelClassTorch2 import Pinns, init_xavier  # noqa: E402
    from Current.Solvers.Reference.pure_absorption_reference import (  # noqa: E402
        build_reference_from_ray_table,
    )
    from Current.Training.formal_forward_helpers import (  # noqa: E402
        boundedness_stats,
        build_formal_micro_ray_table,
        build_random_validation_ray_table,
        build_boundary_sampling_summary,
        evaluate_micro_ray_monitor,
        evaluate_reference_suite_from_model,
        load_reference_validation_suite,
        sample_surface_sdotn_balanced_boundary_batch,
    )
    from Current.Utils.infer_intensity_points import infer_intensity_points  # noqa: E402
    from Current.Utils.io_formats import save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir, get_results_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Configs.forward_quality import (  # noqa: E402
        get_forward_quality_preset,
        list_forward_quality_preset_names,
    )
    from Current.Configs.reference_benchmarks import get_reference_benchmark  # noqa: E402
    from Current.Configs.thermal_cases import (  # noqa: E402
        THERMAL_CASES,
        get_thermal_case,
    )
    from Current.EquationModels.RadTrans3D_ThermalSingleBand import (  # noqa: E402
        RadTrans3D_ThermalSingleBandPhysics,
    )
    from Current.Models.ModelClassTorch2 import Pinns, init_xavier  # noqa: E402
    from Current.Solvers.Reference.pure_absorption_reference import (  # noqa: E402
        build_reference_from_ray_table,
    )
    from Current.Training.formal_forward_helpers import (  # noqa: E402
        boundedness_stats,
        build_formal_micro_ray_table,
        build_random_validation_ray_table,
        build_boundary_sampling_summary,
        evaluate_micro_ray_monitor,
        evaluate_reference_suite_from_model,
        load_reference_validation_suite,
        sample_surface_sdotn_balanced_boundary_batch,
    )
    from Current.Utils.infer_intensity_points import infer_intensity_points  # noqa: E402
    from Current.Utils.io_formats import save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir, get_results_dir  # noqa: E402


CASE_ORDER = tuple(THERMAL_CASES.keys())
QUALITY_ORDER = list_forward_quality_preset_names()
SHORT_PATH_REFERENCE_NAME = "REF_PURE_ABS_UNIT_CUBE_CONSTANT"
BOUNDARY_MONITOR_SDON_BINS = np.array([-1.001, -0.8, -0.6, -0.4, -0.2, 0.0], dtype=np.float64)


def _set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch before model/data construction."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _network_properties(
    hidden_layers: int, neurons: int, activation: str, batch_size: int
) -> dict[str, object]:
    """Return the legacy-compatible network configuration structure."""
    return {
        "hidden_layers": hidden_layers,
        "neurons": neurons,
        "residual_parameter": 0.1,
        "kernel_regularizer": 2,
        "regularization_parameter": 0.0,
        "batch_size": batch_size,
        "epochs": 1,
        "activation": activation,
    }


def _resolved_value(value, default):
    """Return a CLI override when provided, otherwise the preset default."""
    return default if value is None else value


def _resolved_stage_value(
    explicit_value,
    fallback_value,
) -> float:
    """Resolve a stage-specific weight, falling back to the shared stage default."""
    resolved = fallback_value if explicit_value is None else explicit_value
    return float(resolved)


def _loss_scaling_controls(
    residual_weighting: dict[str, object],
) -> dict[str, object]:
    """Return the fields that actually control Stage 1B.2 loss scaling."""
    return {
        "lambda_bc": residual_weighting["lambda_bc"],
        "lambda_rte_adam": residual_weighting["lambda_rte_adam"],
        "lambda_rte_lbfgs": residual_weighting["lambda_rte_lbfgs"],
        "lambda_bound": residual_weighting.get("lambda_bound", 0.0),
        "lambda_bc_adam": residual_weighting.get("lambda_bc_adam"),
        "lambda_bc_lbfgs": residual_weighting.get("lambda_bc_lbfgs"),
        "lambda_bound_adam": residual_weighting.get("lambda_bound_adam"),
        "lambda_bound_lbfgs": residual_weighting.get("lambda_bound_lbfgs"),
        "radiance_scale_mode": residual_weighting["radiance_scale_mode"],
        "source_scale_mode": residual_weighting["source_scale_mode"],
        "residual_scale_mode": residual_weighting["residual_scale_mode"],
        "reference_temperature_k": residual_weighting["reference_temperature_k"],
        "explicit_radiance_scale": residual_weighting["explicit_radiance_scale"],
        "explicit_source_scale": residual_weighting["explicit_source_scale"],
        "explicit_residual_scale": residual_weighting["explicit_residual_scale"],
    }


def _resolve_runtime_config(
    args: argparse.Namespace, case_config, quality_preset
) -> dict[str, object]:
    """Flatten case + quality + CLI overrides into one runtime config."""
    optimizer = quality_preset.optimizer
    residual_weighting = quality_preset.residual_weighting.to_dict()
    if getattr(args, "lambda_bc", None) is not None:
        residual_weighting["lambda_bc"] = float(args.lambda_bc)
    if getattr(args, "lambda_rte_adam", None) is not None:
        residual_weighting["lambda_rte_adam"] = float(args.lambda_rte_adam)
    if getattr(args, "lambda_rte_lbfgs", None) is not None:
        residual_weighting["lambda_rte_lbfgs"] = float(args.lambda_rte_lbfgs)
    if getattr(args, "lambda_bound", None) is not None:
        residual_weighting["lambda_bound"] = float(args.lambda_bound)
    if getattr(args, "lambda_bc_adam", None) is not None:
        residual_weighting["lambda_bc_adam"] = float(args.lambda_bc_adam)
    if getattr(args, "lambda_bc_lbfgs", None) is not None:
        residual_weighting["lambda_bc_lbfgs"] = float(args.lambda_bc_lbfgs)
    if getattr(args, "lambda_bound_adam", None) is not None:
        residual_weighting["lambda_bound_adam"] = float(args.lambda_bound_adam)
    if getattr(args, "lambda_bound_lbfgs", None) is not None:
        residual_weighting["lambda_bound_lbfgs"] = float(args.lambda_bound_lbfgs)
    runtime = {
        "quality": quality_preset.name,
        "case": case_config.name,
        "case_id": case_config.case_id,
        "run_name": (
            None
            if getattr(args, "run_name", None) in {None, ""}
            else str(args.run_name)
        ),
        "hidden_layers": quality_preset.hidden_layers,
        "neurons": quality_preset.neurons,
        "activation": quality_preset.activation,
        "n_theta": quality_preset.n_theta,
        "n_phi": quality_preset.n_phi,
        "n_coll": _resolved_value(args.n_coll, quality_preset.n_coll),
        "n_boundary": _resolved_value(args.n_boundary, quality_preset.n_boundary),
        "seed": _resolved_value(args.seed, quality_preset.seed),
        "wavelength_nm": _resolved_value(
            args.wavelength_nm, quality_preset.wavelength_nm
        ),
        "adam_iters": _resolved_value(args.adam_iters, optimizer.adam_iters),
        "adam_lr": _resolved_value(args.adam_lr, optimizer.adam_lr),
        "lbfgs_max_iter": _resolved_value(
            args.lbfgs_max_iter, optimizer.lbfgs_max_iter
        ),
        "lbfgs_lr": _resolved_value(args.lbfgs_lr, optimizer.lbfgs_lr),
        "lbfgs_history_size": optimizer.lbfgs_history_size,
        "lbfgs_tolerance_grad": optimizer.lbfgs_tolerance_grad,
        "lbfgs_tolerance_change": optimizer.lbfgs_tolerance_change,
        "residual_chunk_size": _resolved_value(
            args.residual_chunk_size, optimizer.residual_chunk_size
        ),
        "gradient_accumulation": optimizer.gradient_accumulation,
        "radiance_mode": quality_preset.radiance_mode,
        "residual_weighting": residual_weighting,
        "loss_scaling_controls": _loss_scaling_controls(residual_weighting),
        "sampling_strategy": quality_preset.sampling_strategy,
        "boundary_sampling_mode": quality_preset.boundary_sampling_mode,
        "boundary_sampling_oversample_factor": int(
            quality_preset.boundary_sampling_oversample_factor
        ),
        "boundary_sdotn_bin_edges": list(quality_preset.boundary_sdotn_bin_edges),
        "validation_presets": list(quality_preset.validation_presets),
        "validation_random_rays": int(
            _resolved_value(
                getattr(args, "validation_random_rays", None),
                quality_preset.validation_random_rays,
            )
        ),
        "checkpoint_selection_mode": quality_preset.checkpoint_selection_mode,
        "output_layout": (
            str(args.output_layout)
            if getattr(args, "output_layout", None) not in {None, ""}
            else str(quality_preset.output_layout)
        ),
        "seed_index": int(getattr(args, "seed_index", 0)),
        "quality_notes": list(quality_preset.notes),
        "quality_description": quality_preset.description,
        "optimizer_notes": list(optimizer.notes),
        "run_mode": "execute_training" if args.execute_training else "dry_run",
        "execute_training": bool(args.execute_training),
        "run_tag": None if getattr(args, "run_tag", None) in {None, ""} else str(args.run_tag),
        "save_stage_checkpoints": bool(getattr(args, "save_stage_checkpoints", False)),
    }
    return runtime


def _save_model_artifact(model: torch.nn.Module, path: Path) -> Path:
    """Save a full model object for later inference convenience."""
    torch.save(model, path)
    return path


def _save_state_dict(model: torch.nn.Module, path: Path) -> Path:
    """Save a state_dict artifact alongside the full-model checkpoint."""
    torch.save(model.state_dict(), path)
    return path


def _summary_stats(values: np.ndarray) -> dict[str, float]:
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


def _resolve_run_dir(results_root: Path, case_config, runtime: dict[str, object]) -> Path:
    """Resolve the output directory while preserving legacy behavior by default."""
    output_layout = str(runtime.get("output_layout", "legacy"))
    if output_layout == "formal_candidate":
        run_name = runtime.get("run_name") or runtime.get("run_tag") or runtime["quality"]
        seed_index = int(runtime.get("seed_index", 0))
        return ensure_dir(
            Path(results_root)
            / case_config.name
            / str(run_name)
            / f"seed_{seed_index:03d}"
        )

    run_dir = Path(results_root) / case_config.case_id
    if runtime["run_tag"] is not None:
        run_dir = run_dir / str(runtime["run_tag"])
    return ensure_dir(run_dir / runtime["quality"])


def _surface_names_from_points(points_xyz: np.ndarray) -> np.ndarray:
    names: list[str] = []
    for x, y, z in np.asarray(points_xyz, dtype=np.float64):
        if x < 0.01:
            names.append("x_minus")
        elif x > 0.99:
            names.append("x_plus")
        elif y < 0.01:
            names.append("y_minus")
        elif y > 0.99:
            names.append("y_plus")
        elif z < 0.01:
            names.append("z_minus")
        elif z > 0.99:
            names.append("z_plus")
        else:
            names.append("unknown")
    return np.asarray(names, dtype=object)


def _generate_training_boundary_batch(
    *,
    physics: RadTrans3D_ThermalSingleBandPhysics,
    runtime: dict[str, object],
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    """Build the boundary batch and a reproducible sampling audit summary."""
    n_boundary = int(runtime["n_boundary"])
    seed = int(runtime["seed"]) + 16
    mode = str(runtime.get("boundary_sampling_mode", "legacy"))
    bin_edges = runtime.get("boundary_sdotn_bin_edges") or BOUNDARY_MONITOR_SDON_BINS.tolist()
    oversample_factor = int(runtime.get("boundary_sampling_oversample_factor", 1))

    if mode == "surface_sdotn_balanced":
        x_b, y_b, summary = sample_surface_sdotn_balanced_boundary_batch(
            physics=physics,
            n_boundary=n_boundary,
            sampling_seed=seed,
            sdotn_bin_edges=tuple(float(item) for item in bin_edges),
            oversample_factor=oversample_factor,
        )
        return x_b, y_b, summary

    x_b, y_b = physics.generate_boundary_points(n_boundary, sampling_seed=seed)
    summary = build_boundary_sampling_summary(
        x_b.detach().cpu().numpy().astype(np.float64),
        sdotn_bin_edges=tuple(float(item) for item in bin_edges),
        sampling_mode="legacy",
        seed=seed,
        oversample_factor=1,
        pool_size=n_boundary,
    )
    return x_b, y_b, summary


def _boundedness_penalty_terms(
    *,
    model: torch.nn.Module,
    physics: RadTrans3D_ThermalSingleBandPhysics,
    x_coll: torch.Tensor,
    x_b: torch.Tensor,
    y_b: torch.Tensor,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Return targeted soft penalties for negative and above-one raw predictions."""
    def _zero_scalar() -> torch.Tensor:
        return torch.zeros((), dtype=torch.float32, device=device)

    def _mean_square_violation(violation: torch.Tensor) -> torch.Tensor:
        if violation.numel() == 0:
            return _zero_scalar()
        squared = violation**2
        active_count = torch.count_nonzero(violation > 0.0).to(
            dtype=squared.dtype,
            device=squared.device,
        )
        denominator = torch.clamp(active_count, min=1.0)
        return torch.sum(squared) / denominator

    if x_coll.shape[0] <= 2048:
        coll_subset = x_coll
    else:
        coll_subset = x_coll[:2048]
    penalty_inputs = torch.cat([x_b, coll_subset], dim=0)
    if penalty_inputs.shape[0] > 0:
        predictions = model(penalty_inputs).reshape(-1)
    else:
        predictions = torch.empty((0,), dtype=torch.float32, device=device)

    negative_violation = torch.relu(-predictions)
    above_one_violation = torch.relu(predictions - 1.0)
    loss_negative_global = _mean_square_violation(negative_violation)
    loss_above_one_global = _mean_square_violation(above_one_violation)

    boundary_predictions = model(x_b).reshape(-1) if x_b.shape[0] > 0 else torch.empty((0,), dtype=torch.float32, device=device)
    boundary_above_one_violation = torch.relu(boundary_predictions - 1.0)
    loss_above_one_boundary = _mean_square_violation(boundary_above_one_violation)

    inflow_predictions, _ = physics.apply_bc(x_b, y_b, model)
    inflow_negative_violation = torch.relu(-inflow_predictions)
    loss_negative_inflow = _mean_square_violation(inflow_negative_violation)

    # Keep the regularizer gentle overall, but explicitly resist negative inflow
    # baseline drift and the persistent >1 same-ray / random-ray overshoot seen
    # in the formal-candidate audits.
    loss_negative = loss_negative_global + 3.0 * loss_negative_inflow
    loss_above_one = 1.35 * loss_above_one_global + 0.85 * loss_above_one_boundary
    loss_total = loss_negative + loss_above_one
    return {
        "loss_negative_global": loss_negative_global,
        "loss_negative_inflow": loss_negative_inflow,
        "loss_negative_total": loss_negative,
        "loss_above_one_global": loss_above_one_global,
        "loss_above_one_boundary": loss_above_one_boundary,
        "loss_above_one_total": loss_above_one,
        "loss_total": loss_total,
    }


def _build_short_path_ray_table() -> dict[str, np.ndarray]:
    points = np.array(
        [
            [0.0, 0.02, 0.5],
            [1.0, 0.02, 0.5],
            [0.5, 0.0, 0.02],
            [0.5, 1.0, 0.02],
            [0.02, 0.5, 0.0],
            [0.02, 0.5, 1.0],
        ],
        dtype=np.float64,
    )
    directions = np.array(
        [
            [-0.6, 0.8, 0.0],
            [0.6, 0.8, 0.0],
            [0.0, -0.6, 0.8],
            [0.0, 0.6, 0.8],
            [0.8, 0.0, -0.6],
            [0.8, 0.0, 0.6],
        ],
        dtype=np.float64,
    )
    theta = np.arccos(np.clip(directions[:, 2], -1.0, 1.0))
    phi = np.mod(np.arctan2(directions[:, 1], directions[:, 0]), 2.0 * math.pi)
    surface_id = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    ray_id = np.arange(points.shape[0], dtype=np.int64)
    return {
        "rb_x": points[:, 0],
        "rb_y": points[:, 1],
        "rb_z": points[:, 2],
        "dir_x": directions[:, 0],
        "dir_y": directions[:, 1],
        "dir_z": directions[:, 2],
        "theta": theta,
        "phi": phi,
        "camera_id": np.zeros(points.shape[0], dtype=np.int64),
        "pixel_id": np.zeros(points.shape[0], dtype=np.int64),
        "ray_id": ray_id,
        "surface_id": surface_id,
        "preset_name": np.full(points.shape[0], "FIX_BC_SHORT_PATH_MONITOR", dtype=object),
        "case_name": np.full(points.shape[0], "TH_A_PureAbsorption", dtype=object),
    }


def _compute_boundary_monitor_snapshot(
    *,
    model: torch.nn.Module,
    physics: RadTrans3D_ThermalSingleBandPhysics,
    n_boundary_samples: int,
    sampling_seed: int,
) -> dict[str, object]:
    x_b, _ = physics.generate_boundary_points(int(n_boundary_samples), sampling_seed=int(sampling_seed))
    coords = x_b.detach().cpu().numpy().astype(np.float64)
    theta = coords[:, 3]
    phi = coords[:, 4]
    directions = np.column_stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    )
    normals = np.zeros((coords.shape[0], 3), dtype=np.float64)
    normals[:, 0] = np.where(coords[:, 0] < 0.01, -1.0, np.where(coords[:, 0] > 0.99, 1.0, 0.0))
    normals[:, 1] = np.where(coords[:, 1] < 0.01, -1.0, np.where(coords[:, 1] > 0.99, 1.0, 0.0))
    normals[:, 2] = np.where(coords[:, 2] < 0.01, -1.0, np.where(coords[:, 2] > 0.99, 1.0, 0.0))
    s_dot_n = np.sum(normals * directions, axis=1)
    inflow_mask = s_dot_n < 0.0
    inflow_coords = coords[inflow_mask]
    inflow_predictions = infer_intensity_points(
        model,
        inflow_coords,
        device=physics.dev,
        batch_size=4096,
    )
    inflow_s_dot_n = s_dot_n[inflow_mask]
    inflow_surface_names = _surface_names_from_points(inflow_coords[:, :3])
    by_surface = {}
    for surface_name in sorted(np.unique(inflow_surface_names).tolist()):
        mask = inflow_surface_names == surface_name
        by_surface[surface_name] = float(np.mean(inflow_predictions[mask]))
    by_sdotn = []
    for left, right in zip(BOUNDARY_MONITOR_SDON_BINS[:-1], BOUNDARY_MONITOR_SDON_BINS[1:]):
        if right == 0.0:
            mask = (inflow_s_dot_n >= left) & (inflow_s_dot_n <= right)
        else:
            mask = (inflow_s_dot_n >= left) & (inflow_s_dot_n < right)
        if not np.any(mask):
            continue
        by_sdotn.append(
            {
                "bin_left": float(left),
                "bin_right": float(right),
                "mean": float(np.mean(inflow_predictions[mask])),
                "count": int(np.count_nonzero(mask)),
            }
        )
    overall = _summary_stats(inflow_predictions)
    overall.update(
        {
            "sampled_boundary_points": int(coords.shape[0]),
            "sampled_inflow_points": int(inflow_coords.shape[0]),
            "target_value": 0.0,
        }
    )
    return {
        "overall": overall,
        "by_surface_mean": by_surface,
        "by_sdotn_mean": by_sdotn,
    }


def _compute_short_path_monitor_snapshot(
    *,
    model: torch.nn.Module,
    case_config,
    physics: RadTrans3D_ThermalSingleBandPhysics,
    wavelength_nm: float,
    radiance_mode: str,
) -> dict[str, object]:
    ray_table = _build_short_path_ray_table()
    benchmark_config = get_reference_benchmark(SHORT_PATH_REFERENCE_NAME)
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
    i_raw = infer_intensity_points(model, coords, device=physics.dev, batch_size=1024)
    i_ref = np.asarray(reference_result.values, dtype=np.float64).reshape(-1)
    diff = i_raw - i_ref
    abs_diff = np.abs(diff)
    return {
        "number_of_rays": int(i_ref.size),
        "mean_signed_diff": float(np.mean(diff)),
        "mean_abs_diff": float(np.mean(abs_diff)),
        "rmse": float(np.sqrt(np.mean(np.square(diff)))),
        "mean_raw": float(np.mean(i_raw)),
        "mean_ref": float(np.mean(i_ref)),
        "count_above_1": int(np.count_nonzero(i_raw > 1.0)),
    }


def _compute_formal_micro_monitor_snapshot(
    *,
    model: torch.nn.Module,
    case_name: str,
    device: torch.device,
    wavelength_nm: float,
    radiance_mode: str,
) -> dict[str, object]:
    """Return the richer formal micro-ray summary grouped by ray type."""
    return evaluate_micro_ray_monitor(
        model=model,
        device=device,
        case_name=case_name,
        wavelength_nm=float(wavelength_nm),
        radiance_mode=str(radiance_mode),
    )


def _compute_reference_validation_snapshot(
    *,
    model: torch.nn.Module,
    device: torch.device,
    reference_suite: dict[str, dict[str, np.ndarray]] | None,
) -> dict[str, object] | None:
    if not reference_suite:
        return None
    return evaluate_reference_suite_from_model(
        model=model,
        device=device,
        suite=reference_suite,
    )


def _compute_random_validation_snapshot(
    *,
    model: torch.nn.Module,
    device: torch.device,
    case_name: str,
    wavelength_nm: float,
    radiance_mode: str,
    n_rays: int,
    seed: int,
) -> dict[str, object] | None:
    if int(n_rays) <= 0:
        return None
    case_config = get_thermal_case(case_name)
    benchmark_config = get_reference_benchmark(SHORT_PATH_REFERENCE_NAME)
    ray_table = build_random_validation_ray_table(
        n_rays=int(n_rays),
        seed=int(seed),
        case_name=case_name,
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
    i_raw = infer_intensity_points(model, coords, device=device, batch_size=4096)
    i_ref = np.asarray(reference_result.values, dtype=np.float64).reshape(-1)
    diff = i_raw - i_ref
    abs_diff = np.abs(diff)
    boundedness = boundedness_stats(i_raw)
    return {
        "number_of_rays": int(i_raw.size),
        "mean_abs_diff": float(np.mean(abs_diff)),
        "rmse": float(np.sqrt(np.mean(np.square(diff)))),
        "mean_signed_diff": float(np.mean(diff)),
        "relative_l2": float(np.linalg.norm(diff) / max(1.0e-12, np.linalg.norm(i_ref))),
        "boundedness": boundedness,
    }


def _build_validation_score(snapshot: dict[str, object]) -> float | None:
    boundary_monitor = snapshot.get("boundary_monitor")
    micro_monitor = snapshot.get("micro_ray_monitor")
    reference_validation = snapshot.get("reference_validation")
    boundedness_monitor = snapshot.get("boundedness_monitor")
    if boundary_monitor is None or micro_monitor is None or reference_validation is None:
        return None
    short_path = float(
        micro_monitor["per_category"]["short_path"]["mean_abs_diff"]
    )
    near_tangent = float(
        micro_monitor["per_category"]["near_tangent_path"]["mean_abs_diff"]
    )
    inflow_rmse = float(boundary_monitor["overall"]["rmse"])
    boundary_negative_fraction = float(boundary_monitor["overall"].get("negative_fraction", 0.0))
    boundary_above_one_fraction = float(boundary_monitor["overall"].get("fraction_above_1", 0.0))
    mean_relative_l2 = reference_validation["aggregate"]["mean_relative_l2"]
    if mean_relative_l2 is None:
        return None
    mean_negative_fraction = 0.0
    mean_above_one_fraction = 0.0
    if boundedness_monitor is not None:
        mean_negative_fraction = float(
            boundedness_monitor["aggregate"]["mean_negative_fraction"]
        )
        mean_above_one_fraction = float(
            boundedness_monitor["aggregate"]["mean_above_1_fraction"]
        )
    return float(
        3.0 * inflow_rmse
        + 2.0 * short_path
        + 2.5 * float(mean_relative_l2)
        + 1.0 * near_tangent
        + 1.5 * mean_negative_fraction
        + 3.0 * mean_above_one_fraction
        + 1.25 * boundary_negative_fraction
        + 0.75 * boundary_above_one_fraction
    )


def _build_boundedness_monitor(
    *,
    boundary_monitor: dict[str, object],
    micro_ray_monitor: dict[str, object] | None,
    reference_validation: dict[str, object] | None,
    random_validation: dict[str, object] | None,
) -> dict[str, object]:
    """Aggregate boundedness diagnostics across validation subsets."""
    rows: list[dict[str, object]] = []
    boundary_overall = boundary_monitor["overall"]
    rows.append(
        {
            "name": "boundary_inflow",
            "negative_fraction": float(boundary_overall["negative_fraction"]),
            "fraction_above_1": float(boundary_overall["fraction_above_1"]),
        }
    )
    if micro_ray_monitor is not None:
        micro_bound = micro_ray_monitor["boundedness"]
        rows.append(
            {
                "name": "micro_rays",
                "negative_fraction": float(micro_bound["negative_fraction"]),
                "fraction_above_1": float(micro_bound["fraction_above_1"]),
            }
        )
    if reference_validation is not None:
        rows.append(
            {
                "name": "same_ray_reference_suite",
                "negative_fraction": float(
                    reference_validation["aggregate"]["mean_negative_fraction"]
                ),
                "fraction_above_1": float(
                    reference_validation["aggregate"]["mean_above_1_fraction"]
                ),
            }
        )
    if random_validation is not None:
        rand_bound = random_validation["boundedness"]
        rows.append(
            {
                "name": "random_validation_rays",
                "negative_fraction": float(rand_bound["negative_fraction"]),
                "fraction_above_1": float(rand_bound["fraction_above_1"]),
            }
        )
    return {
        "rows": rows,
        "aggregate": {
            "mean_negative_fraction": float(
                np.mean([float(row["negative_fraction"]) for row in rows])
            ),
            "mean_above_1_fraction": float(
                np.mean([float(row["fraction_above_1"]) for row in rows])
            ),
        },
    }


def _collect_training_monitor_snapshot(
    *,
    label: str,
    model: torch.nn.Module,
    physics: RadTrans3D_ThermalSingleBandPhysics,
    case_config,
    n_boundary_samples: int,
    sampling_seed: int,
    reference_suite: dict[str, dict[str, np.ndarray]] | None = None,
    validation_random_rays: int = 0,
) -> dict[str, object]:
    boundary_snapshot = _compute_boundary_monitor_snapshot(
        model=model,
        physics=physics,
        n_boundary_samples=n_boundary_samples,
        sampling_seed=sampling_seed,
    )
    short_path_snapshot = _compute_short_path_monitor_snapshot(
        model=model,
        case_config=case_config,
        physics=physics,
        wavelength_nm=float(physics.wavelength_nm),
        radiance_mode=str(physics.radiance_mode),
    )
    micro_ray_monitor = _compute_formal_micro_monitor_snapshot(
        model=model,
        case_name=case_config.name,
        device=physics.dev,
        wavelength_nm=float(physics.wavelength_nm),
        radiance_mode=str(physics.radiance_mode),
    )
    reference_validation = _compute_reference_validation_snapshot(
        model=model,
        device=physics.dev,
        reference_suite=reference_suite,
    )
    random_validation = _compute_random_validation_snapshot(
        model=model,
        device=physics.dev,
        case_name=case_config.name,
        wavelength_nm=float(physics.wavelength_nm),
        radiance_mode=str(physics.radiance_mode),
        n_rays=int(validation_random_rays),
        seed=int(sampling_seed) + 77,
    )
    boundedness_monitor = _build_boundedness_monitor(
        boundary_monitor=boundary_snapshot,
        micro_ray_monitor=micro_ray_monitor,
        reference_validation=reference_validation,
        random_validation=random_validation,
    )
    snapshot = {
        "label": label,
        "boundary_monitor": boundary_snapshot,
        "short_path_monitor": short_path_snapshot,
        "micro_ray_monitor": micro_ray_monitor,
        "reference_validation": reference_validation,
        "random_validation": random_validation,
        "boundedness_monitor": boundedness_monitor,
    }
    snapshot["validation_score"] = _build_validation_score(snapshot)
    return snapshot


def _compute_loss_and_backward(
    *,
    model: torch.nn.Module,
    physics: RadTrans3D_ThermalSingleBandPhysics,
    x_coll: torch.Tensor,
    x_b: torch.Tensor,
    y_b: torch.Tensor,
    optimizer,
    lambda_bc: float,
    lambda_rte: float,
    lambda_bound: float,
    residual_chunk_size: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute weighted BC + residual losses and backprop chunk-by-chunk.

    This intentionally mirrors the Chapter 4 training semantics more closely
    than a naive ``L = L_bc + L_rte`` implementation:
    - boundary loss is applied first
    - the transport residual is chunked to control memory and gradient scale
    - ``lambda_rte`` changes between Adam warm-up and L-BFGS stages
    """
    optimizer.zero_grad()
    device = x_coll.device

    bc_loss = torch.zeros((), dtype=torch.float32, device=device)
    residual_loss = torch.zeros((), dtype=torch.float32, device=device)
    bound_negative_loss = torch.zeros((), dtype=torch.float32, device=device)
    bound_above_one_loss = torch.zeros((), dtype=torch.float32, device=device)
    bound_total_loss = torch.zeros((), dtype=torch.float32, device=device)
    total_loss = torch.zeros((), dtype=torch.float32, device=device)

    u_pred_b, u_train_b = physics.apply_bc(x_b, y_b, model)
    if u_pred_b.numel() > 0:
        bc_loss = torch.mean((u_pred_b - u_train_b) ** 2)
        weighted_bc = lambda_bc * bc_loss
        weighted_bc.backward()
        total_loss = total_loss + weighted_bc.detach()

    if lambda_bound > 0.0:
        bound_losses = _boundedness_penalty_terms(
            model=model,
            physics=physics,
            x_coll=x_coll,
            x_b=x_b,
            y_b=y_b,
            device=device,
        )
        bound_negative_loss = bound_losses["loss_negative_total"]
        bound_above_one_loss = bound_losses["loss_above_one_total"]
        bound_total_loss = bound_losses["loss_total"]
        weighted_bound = lambda_bound * bound_total_loss
        if weighted_bound.requires_grad:
            weighted_bound.backward()
        total_loss = total_loss + weighted_bound.detach()

    n_coll = int(x_coll.shape[0])
    chunk_size = max(1, min(int(residual_chunk_size), n_coll)) if n_coll > 0 else 1
    for start in range(0, n_coll, chunk_size):
        end = min(start + chunk_size, n_coll)
        x_chunk = x_coll[start:end]
        chunk_weight = float(end - start) / float(n_coll)
        residual_chunk = physics.compute_res_thermal(
            model,
            x_chunk,
            scaled_residual=True,
        )
        chunk_mse = torch.mean(residual_chunk**2)
        residual_loss = residual_loss + chunk_mse.detach() * chunk_weight
        weighted_chunk = lambda_rte * chunk_mse * chunk_weight
        weighted_chunk.backward()
        total_loss = total_loss + weighted_chunk.detach()

    metrics = {
        "loss_total": float(total_loss.item()),
        "loss_bc_raw": float(bc_loss.detach().item()),
        "loss_rte_raw": float(residual_loss.detach().item()),
        "loss_bc_weighted": float(lambda_bc * bc_loss.detach().item()),
        "loss_rte_weighted": float(lambda_rte * residual_loss.detach().item()),
        "loss_bound_negative": float(bound_negative_loss.detach().item()),
        "loss_bound_above_1": float(bound_above_one_loss.detach().item()),
        "loss_bound_total": float(bound_total_loss.detach().item()),
        "loss_bound_negative_global": float(
            bound_losses["loss_negative_global"].detach().item()
        ) if lambda_bound > 0.0 else 0.0,
        "loss_bound_negative_inflow": float(
            bound_losses["loss_negative_inflow"].detach().item()
        ) if lambda_bound > 0.0 else 0.0,
        "loss_bound_above_1_global": float(
            bound_losses["loss_above_one_global"].detach().item()
        ) if lambda_bound > 0.0 else 0.0,
        "loss_bound_above_1_boundary": float(
            bound_losses["loss_above_one_boundary"].detach().item()
        ) if lambda_bound > 0.0 else 0.0,
        "loss_bound_weighted": float(lambda_bound * bound_total_loss.detach().item()),
        "lambda_bc": float(lambda_bc),
        "lambda_rte": float(lambda_rte),
        "lambda_bound": float(lambda_bound),
        "residual_chunk_size": int(chunk_size),
    }
    return total_loss, metrics


def _progress_interval(total_steps: int) -> int:
    """Choose a lightweight terminal logging cadence for long-running stages."""
    if total_steps <= 20:
        return 1
    if total_steps <= 100:
        return 5
    if total_steps <= 300:
        return 10
    return 25


def _print_training_progress(
    *,
    stage: str,
    step: int,
    total_steps: int,
    metrics: dict[str, float],
    stage_started_at: float,
    training_started_at: float,
) -> None:
    """Emit a concise progress line so remote training stays observable."""
    elapsed_stage = time.time() - stage_started_at
    elapsed_total = time.time() - training_started_at
    print(
        (
            f"[train][{stage}] step={step}/{total_steps} "
            f"elapsed_stage={elapsed_stage:.1f}s elapsed_total={elapsed_total:.1f}s "
            f"loss_total={metrics['loss_total']:.6f} "
            f"loss_bc={metrics['loss_bc_raw']:.6f} "
            f"loss_rte={metrics['loss_rte_raw']:.6f} "
            f"loss_bound={metrics['loss_bound_total']:.6f}"
        ),
        flush=True,
    )


def _run_adam_stage(
    *,
    model: torch.nn.Module,
    physics: RadTrans3D_ThermalSingleBandPhysics,
    x_coll: torch.Tensor,
    x_b: torch.Tensor,
    y_b: torch.Tensor,
    runtime: dict[str, object],
    training_started_at: float,
) -> list[dict[str, float]]:
    """Run the Adam warm-up stage with reduced PDE residual weight."""
    history: list[dict[str, float]] = []
    adam_iters = int(runtime["adam_iters"])
    if adam_iters <= 0:
        return history

    weighting = runtime["residual_weighting"]
    lambda_bc_adam = _resolved_stage_value(
        weighting.get("lambda_bc_adam"),
        weighting["lambda_bc"],
    )
    lambda_bound_adam = _resolved_stage_value(
        weighting.get("lambda_bound_adam"),
        weighting.get("lambda_bound", 0.0),
    )
    print_interval = _progress_interval(adam_iters)
    stage_started_at = time.time()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(runtime["adam_lr"]))
    for step in range(1, adam_iters + 1):
        _, metrics = _compute_loss_and_backward(
            model=model,
            physics=physics,
            x_coll=x_coll,
            x_b=x_b,
            y_b=y_b,
            optimizer=optimizer,
            lambda_bc=lambda_bc_adam,
            lambda_rte=float(weighting["lambda_rte_adam"]),
            lambda_bound=lambda_bound_adam,
            residual_chunk_size=int(runtime["residual_chunk_size"]),
        )
        optimizer.step()
        metrics["stage"] = "adam"
        metrics["step"] = step
        history.append(metrics)
        if step == 1 or step == adam_iters or step % print_interval == 0:
            _print_training_progress(
                stage="adam",
                step=step,
                total_steps=adam_iters,
                metrics=metrics,
                stage_started_at=stage_started_at,
                training_started_at=training_started_at,
            )
    return history


def _run_lbfgs_stage(
    *,
    model: torch.nn.Module,
    physics: RadTrans3D_ThermalSingleBandPhysics,
    x_coll: torch.Tensor,
    x_b: torch.Tensor,
    y_b: torch.Tensor,
    runtime: dict[str, object],
    training_started_at: float,
) -> list[dict[str, float]]:
    """Run the L-BFGS stage with the fully restored residual weight."""
    history: list[dict[str, float]] = []
    lbfgs_max_iter = int(runtime["lbfgs_max_iter"])
    if lbfgs_max_iter <= 0:
        return history

    weighting = runtime["residual_weighting"]
    lambda_bc_lbfgs = _resolved_stage_value(
        weighting.get("lambda_bc_lbfgs"),
        weighting["lambda_bc"],
    )
    lambda_bound_lbfgs = _resolved_stage_value(
        weighting.get("lambda_bound_lbfgs"),
        weighting.get("lambda_bound", 0.0),
    )
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=float(runtime["lbfgs_lr"]),
        max_iter=lbfgs_max_iter,
        max_eval=lbfgs_max_iter,
        tolerance_grad=float(runtime["lbfgs_tolerance_grad"]),
        tolerance_change=float(runtime["lbfgs_tolerance_change"]),
        history_size=int(runtime["lbfgs_history_size"]),
        line_search_fn="strong_wolfe",
    )

    iteration_counter = {"count": 0}
    print_interval = _progress_interval(lbfgs_max_iter)
    stage_started_at = time.time()

    def closure() -> torch.Tensor:
        total_loss, metrics = _compute_loss_and_backward(
            model=model,
            physics=physics,
            x_coll=x_coll,
            x_b=x_b,
            y_b=y_b,
            optimizer=optimizer,
            lambda_bc=lambda_bc_lbfgs,
            lambda_rte=float(weighting["lambda_rte_lbfgs"]),
            lambda_bound=lambda_bound_lbfgs,
            residual_chunk_size=int(runtime["residual_chunk_size"]),
        )
        iteration_counter["count"] += 1
        metrics["stage"] = "lbfgs"
        metrics["step"] = iteration_counter["count"]
        history.append(metrics)
        current_step = iteration_counter["count"]
        if (
            current_step == 1
            or current_step == lbfgs_max_iter
            or current_step % print_interval == 0
        ):
            _print_training_progress(
                stage="lbfgs",
                step=current_step,
                total_steps=lbfgs_max_iter,
                metrics=metrics,
                stage_started_at=stage_started_at,
                training_started_at=training_started_at,
            )
        return total_loss

    optimizer.step(closure)
    return history


def train_single_case(
    *,
    case_name: str,
    quality_name: str,
    execute_training: bool,
    results_root: Path,
    args: argparse.Namespace,
) -> dict[str, object]:
    """Run a Stage 1B.2 dry-run or lightweight forward-training pass."""
    case_config = get_thermal_case(case_name)
    quality_preset = get_forward_quality_preset(quality_name)
    runtime = _resolve_runtime_config(args, case_config, quality_preset)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = _resolve_run_dir(Path(results_root), case_config, runtime)
    _set_global_seed(int(runtime["seed"]))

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
            runtime["residual_weighting"]["reference_temperature_k"]
        ),
        radiance_scale_mode=str(runtime["residual_weighting"]["radiance_scale_mode"]),
        source_scale_mode=str(runtime["residual_weighting"]["source_scale_mode"]),
        residual_scale_mode=str(runtime["residual_weighting"]["residual_scale_mode"]),
        reference_radiance_temperature_k=float(
            runtime["residual_weighting"]["reference_temperature_k"]
        ),
        explicit_radiance_scale=runtime["residual_weighting"]["explicit_radiance_scale"],
        explicit_source_scale=runtime["residual_weighting"]["explicit_source_scale"],
        explicit_residual_scale=runtime["residual_weighting"]["explicit_residual_scale"],
    )

    x_coll, _ = physics.generate_collocation_points(
        int(runtime["n_coll"]),
        sampling_seed=int(runtime["seed"]),
    )
    x_b, y_b, boundary_sampling_summary = _generate_training_boundary_batch(
        physics=physics,
        runtime=runtime,
    )

    model = Pinns(
        5,
        1,
        _network_properties(
            hidden_layers=int(runtime["hidden_layers"]),
            neurons=int(runtime["neurons"]),
            activation=str(runtime["activation"]),
            batch_size=int(runtime["n_coll"]) + int(runtime["n_boundary"]),
        ),
    )
    _set_global_seed(int(runtime["seed"]))
    init_xavier(model)
    model = model.to(device)

    x_coll = x_coll.to(device)
    x_b = x_b.to(device)
    y_b = y_b.to(device)
    reference_suite = None
    if runtime["validation_presets"]:
        reference_suite = load_reference_validation_suite(
            case_name=case_name,
            preset_names=tuple(str(item) for item in runtime["validation_presets"]),
        )

    save_json(case_config.to_dict(), run_dir / "case_config.json")
    save_json(
        {
            **quality_preset.to_dict(),
            "resolved_runtime": runtime,
        },
        run_dir / "quality_summary.json",
    )
    save_json(
        {
            **physics.describe(),
            "quality": quality_name,
            "case": case_name,
            "residual_weighting_policy": runtime["residual_weighting"],
            "loss_scaling_controls": runtime["loss_scaling_controls"],
        },
        run_dir / "physics_config.json",
    )
    save_json(boundary_sampling_summary, run_dir / "boundary_sampling_summary.json")
    save_json(
        {
            "stage": "Stage 2A.Forward-Formalization",
            "runtime": runtime,
            "validation_presets": runtime["validation_presets"],
            "validation_random_rays": runtime["validation_random_rays"],
            "checkpoint_selection_mode": runtime["checkpoint_selection_mode"],
            "notes": [
                "This config records the formal forward candidate setup, not an automatic thesis-grade declaration.",
                "If output_layout=formal_candidate, the checkpoint path is organized by case_name/run_name/seed_xxx.",
            ],
        },
        run_dir / "formal_forward_config.json",
    )

    model_init_path = _save_model_artifact(model, run_dir / "model_init.pt")
    model_state_path = _save_state_dict(model, run_dir / "model_state_dict.pt")

    history: list[dict[str, float]] = []
    monitor_history: list[dict[str, object]] = []
    checkpoint_selection_rows: list[dict[str, object]] = []
    training_started_at = time.time()
    training_performed = False
    model_after_adam_path: Path | None = None
    model_after_adam_state_path: Path | None = None
    model_best_by_validation_path: Path | None = None
    model_best_by_validation_state_path: Path | None = None
    best_validation_score: float | None = None
    best_validation_label: str | None = None
    best_validation_snapshot: dict[str, object] | None = None
    monitor_sample_count = int(getattr(args, "boundary_monitor_samples", 12000))

    if execute_training:
        surface_counts = boundary_sampling_summary.get("surface_counts", {})
        inflow_counts = boundary_sampling_summary.get("inflow_counts_by_surface", {})
        print(
            (
                f"[train][setup] case={case_name} quality={quality_name} device={device} "
                f"n_coll={runtime['n_coll']} n_boundary={runtime['n_boundary']} "
                f"adam_iters={runtime['adam_iters']} lbfgs_max_iter={runtime['lbfgs_max_iter']} "
                f"boundary_mode={runtime['boundary_sampling_mode']} "
                f"oversample={runtime['boundary_sampling_oversample_factor']}"
            ),
            flush=True,
        )
        print(
            f"[train][setup] boundary_surface_counts={surface_counts} inflow_counts={inflow_counts}",
            flush=True,
        )

    def _record_monitor(label: str, sampling_seed: int) -> dict[str, object]:
        nonlocal best_validation_score
        nonlocal best_validation_label
        nonlocal best_validation_snapshot
        nonlocal model_best_by_validation_path
        nonlocal model_best_by_validation_state_path

        snapshot = _collect_training_monitor_snapshot(
            label=label,
            model=model,
            physics=physics,
            case_config=case_config,
            n_boundary_samples=monitor_sample_count,
            sampling_seed=sampling_seed,
            reference_suite=reference_suite,
            validation_random_rays=int(runtime["validation_random_rays"]),
        )
        monitor_history.append(snapshot)
        selection_row = {
            "label": label,
            "validation_score": snapshot.get("validation_score"),
            "inflow_boundary_rmse": snapshot["boundary_monitor"]["overall"]["rmse"],
            "inflow_boundary_mean": snapshot["boundary_monitor"]["overall"]["mean"],
            "short_path_mean_abs_diff": snapshot["short_path_monitor"]["mean_abs_diff"],
            "micro_short_path_mean_abs_diff": snapshot["micro_ray_monitor"]["per_category"]["short_path"]["mean_abs_diff"],
            "micro_near_tangent_mean_abs_diff": snapshot["micro_ray_monitor"]["per_category"]["near_tangent_path"]["mean_abs_diff"],
            "reference_mean_relative_l2": (
                None
                if snapshot["reference_validation"] is None
                else snapshot["reference_validation"]["aggregate"]["mean_relative_l2"]
            ),
            "mean_negative_fraction": snapshot["boundedness_monitor"]["aggregate"]["mean_negative_fraction"],
            "mean_above_1_fraction": snapshot["boundedness_monitor"]["aggregate"]["mean_above_1_fraction"],
        }
        checkpoint_selection_rows.append(selection_row)

        print(
            (
                f"[monitor][{label}] score={snapshot.get('validation_score'):.6f} "
                f"inflow_rmse={snapshot['boundary_monitor']['overall']['rmse']:.6f} "
                f"inflow_mean={snapshot['boundary_monitor']['overall']['mean']:.6f} "
                f"short_path={snapshot['short_path_monitor']['mean_abs_diff']:.6f} "
                f"micro_above1={snapshot['micro_ray_monitor']['boundedness']['fraction_above_1']:.6f} "
                f"random_above1={snapshot['random_validation']['boundedness']['fraction_above_1']:.6f} "
                f"ref_rel_l2={selection_row['reference_mean_relative_l2'] if selection_row['reference_mean_relative_l2'] is not None else float('nan'):.6f}"
            ),
            flush=True,
        )

        if runtime["checkpoint_selection_mode"] == "validation_score":
            score = snapshot.get("validation_score")
            if score is not None and (
                best_validation_score is None or float(score) < float(best_validation_score)
            ):
                best_validation_score = float(score)
                best_validation_label = label
                best_validation_snapshot = snapshot
                model_best_by_validation_path = _save_model_artifact(
                    model,
                    run_dir / "model_best_by_validation.pt",
                )
                model_best_by_validation_state_path = _save_state_dict(
                    model,
                    run_dir / "model_best_by_validation_state_dict.pt",
                )
        return snapshot

    if execute_training and (
        int(runtime["adam_iters"]) > 0 or int(runtime["lbfgs_max_iter"]) > 0
    ):
        _record_monitor("before_training", int(runtime["seed"]) + 1000)
        adam_history = _run_adam_stage(
            model=model,
            physics=physics,
            x_coll=x_coll,
            x_b=x_b,
            y_b=y_b,
            runtime=runtime,
            training_started_at=training_started_at,
        )
        history.extend(adam_history)
        if adam_history and bool(runtime["save_stage_checkpoints"]):
            model_after_adam_path = _save_model_artifact(
                model,
                run_dir / "model_after_adam.pt",
            )
            model_after_adam_state_path = _save_state_dict(
                model,
                run_dir / "model_after_adam_state_dict.pt",
            )
        if adam_history:
            _record_monitor("after_adam", int(runtime["seed"]) + 1001)
        history.extend(
            _run_lbfgs_stage(
                model=model,
                physics=physics,
                x_coll=x_coll,
                x_b=x_b,
                y_b=y_b,
                runtime=runtime,
                training_started_at=training_started_at,
            )
        )
        if history:
            _record_monitor("after_lbfgs", int(runtime["seed"]) + 1002)
        training_performed = bool(history)

    training_seconds = time.time() - training_started_at
    model_final_path: Path | None = None
    model_latest = model_init_path.name
    if training_performed:
        model_final_path = _save_model_artifact(model, run_dir / "model_final.pt")
        model_state_path = _save_state_dict(model, run_dir / "model_state_dict.pt")
        model_latest = model_final_path.name

    if training_performed:
        final_snapshot = _record_monitor("final_checkpoint", int(runtime["seed"]) + 1003)
        if runtime["checkpoint_selection_mode"] != "validation_score":
            model_best_by_validation_path = _save_model_artifact(
                model,
                run_dir / "model_best_by_validation.pt",
            )
            model_best_by_validation_state_path = _save_state_dict(
                model,
                run_dir / "model_best_by_validation_state_dict.pt",
            )
            best_validation_label = "final_checkpoint"
            best_validation_snapshot = final_snapshot
            best_validation_score = final_snapshot.get("validation_score")

    if history:
        save_json(history, run_dir / "training_history.json")

    if monitor_history:
        save_json(monitor_history, run_dir / "training_monitor_history.json")
        save_json(
            {
                "history_length": len(monitor_history),
                "labels": [str(item["label"]) for item in monitor_history],
                "best_validation_label": best_validation_label,
                "best_validation_score": best_validation_score,
                "latest_label": str(monitor_history[-1]["label"]),
            },
            run_dir / "training_monitor_summary.json",
        )
        save_json(
            {
                "selection_mode": runtime["checkpoint_selection_mode"],
                "rows": checkpoint_selection_rows,
                "best_validation_label": best_validation_label,
                "best_validation_score": best_validation_score,
                "best_checkpoint_path": (
                    None
                    if model_best_by_validation_state_path is None
                    else model_best_by_validation_state_path.name
                ),
            },
            run_dir / "checkpoint_selection_summary.json",
        )

    last_metrics = history[-1] if history else None
    latest_monitor = monitor_history[-1] if monitor_history else None
    training_info = {
        "case": case_name,
        "case_id": case_config.case_id,
        "quality": quality_name,
        "run_mode": runtime["run_mode"],
        "execute_training": bool(execute_training),
        "training_performed": bool(training_performed),
        "seed": int(runtime["seed"]),
        "seed_index": int(runtime["seed_index"]),
        "run_name": runtime.get("run_name"),
        "output_layout": runtime.get("output_layout"),
        "device": str(device),
        "radiance_mode": runtime["radiance_mode"],
        "residual_weighting": runtime["residual_weighting"],
        "loss_scaling_controls": runtime["loss_scaling_controls"],
        "physics_model": physics.describe()["physics_model"],
        "n_coll": int(runtime["n_coll"]),
        "n_boundary": int(runtime["n_boundary"]),
        "training_seconds": training_seconds,
        "history_length": len(history),
        "last_metrics": last_metrics,
        "training_monitor_history_length": len(monitor_history),
        "latest_boundary_monitor": (
            None if latest_monitor is None else latest_monitor["boundary_monitor"]
        ),
        "latest_short_path_monitor": (
            None if latest_monitor is None else latest_monitor["short_path_monitor"]
        ),
        "latest_micro_ray_monitor": (
            None if latest_monitor is None else latest_monitor.get("micro_ray_monitor")
        ),
        "latest_reference_validation": (
            None if latest_monitor is None else latest_monitor.get("reference_validation")
        ),
        "latest_random_validation": (
            None if latest_monitor is None else latest_monitor.get("random_validation")
        ),
        "latest_boundedness_monitor": (
            None if latest_monitor is None else latest_monitor.get("boundedness_monitor")
        ),
        "best_validation_label": best_validation_label,
        "best_validation_score": best_validation_score,
        "best_validation_snapshot": best_validation_snapshot,
        "artifact_summary": {
            "model_init": model_init_path.name,
            "model_after_adam": (
                None if model_after_adam_path is None else model_after_adam_path.name
            ),
            "model_after_adam_state_dict": (
                None
                if model_after_adam_state_path is None
                else model_after_adam_state_path.name
            ),
            "model_final": None if model_final_path is None else model_final_path.name,
            "model_state_dict": model_state_path.name,
            "model_best_by_validation": (
                None
                if model_best_by_validation_path is None
                else model_best_by_validation_path.name
            ),
            "model_best_by_validation_state_dict": (
                None
                if model_best_by_validation_state_path is None
                else model_best_by_validation_state_path.name
            ),
            "model_latest": model_latest,
        },
    }
    save_json(training_info, run_dir / "training_info.json")

    artifact_manifest = {
        "case": case_name,
        "quality": quality_name,
        "run_dir": str(run_dir),
        "run_mode": runtime["run_mode"],
        "model_init": model_init_path.name,
        "model_after_adam": (
            None if model_after_adam_path is None else model_after_adam_path.name
        ),
        "model_after_adam_state_dict": (
            None
            if model_after_adam_state_path is None
            else model_after_adam_state_path.name
        ),
        "model_final": None if model_final_path is None else model_final_path.name,
        "model_state_dict": model_state_path.name,
        "model_best_by_validation": (
            None if model_best_by_validation_path is None else model_best_by_validation_path.name
        ),
        "model_best_by_validation_state_dict": (
            None
            if model_best_by_validation_state_path is None
            else model_best_by_validation_state_path.name
        ),
        "model_latest": model_latest,
        "case_config": "case_config.json",
        "physics_config": "physics_config.json",
        "quality_summary": "quality_summary.json",
        "formal_forward_config": "formal_forward_config.json",
        "boundary_sampling_summary": "boundary_sampling_summary.json",
        "training_info": "training_info.json",
        "training_history": "training_history.json" if history else None,
        "training_monitor_history": (
            "training_monitor_history.json" if monitor_history else None
        ),
        "training_monitor_summary": (
            "training_monitor_summary.json" if monitor_history else None
        ),
        "checkpoint_selection_summary": (
            "checkpoint_selection_summary.json" if monitor_history else None
        ),
    }
    save_json(artifact_manifest, run_dir / "artifact_manifest.json")

    return {
        "run_dir": str(run_dir),
        "runtime": runtime,
        "training_info": training_info,
        "artifact_manifest": artifact_manifest,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the Stage 1B.2 CLI parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Stage 1B.2 single-band thermal forward scaffold. "
            "Default behavior is a dry-run/scaffold pass that writes metadata "
            "and model_init artifacts without claiming a trained final model."
        )
    )
    parser.add_argument(
        "--case",
        default="TH_A_PureAbsorption",
        choices=CASE_ORDER,
        help="Thermal forward case to instantiate.",
    )
    parser.add_argument(
        "--quality",
        default="smoke",
        choices=QUALITY_ORDER,
        help="Forward quality preset controlling network, quadrature, and loss scaling.",
    )
    run_mode = parser.add_mutually_exclusive_group()
    run_mode.add_argument(
        "--execute-training",
        action="store_true",
        help="Actually run the lightweight optimizer stages after scaffold setup.",
    )
    run_mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Force the explicit dry-run/scaffold mode (this is also the default).",
    )
    parser.add_argument(
        "--results-root",
        default=str(get_results_dir() / "Chapter5_Forward"),
        help="Root directory that will receive case/quality run folders.",
    )
    parser.add_argument(
        "--run-tag",
        default=None,
        help=(
            "Optional extra directory level inserted between case_id and quality "
            "so controlled experiments can coexist without overwriting baseline runs."
        ),
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help=(
            "Optional formal-candidate run name. When output_layout=formal_candidate, "
            "this becomes the directory name under case_name/."
        ),
    )
    parser.add_argument(
        "--output-layout",
        default=None,
        choices=("legacy", "formal_candidate"),
        help=(
            "Optional output-directory layout override. "
            "Default follows the selected quality preset."
        ),
    )
    parser.add_argument(
        "--seed-index",
        type=int,
        default=0,
        help=(
            "Seed directory index used by formal_candidate layout "
            "(for example seed_000, seed_001)."
        ),
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    parser.add_argument(
        "--wavelength-nm",
        type=float,
        default=None,
        help="Optional single-band wavelength override in nm.",
    )
    parser.add_argument(
        "--n-boundary",
        type=int,
        default=None,
        help="Optional boundary sample-count override.",
    )
    parser.add_argument(
        "--n-coll",
        type=int,
        default=None,
        help="Optional interior collocation sample-count override.",
    )
    parser.add_argument(
        "--adam-iters",
        type=int,
        default=None,
        help="Optional Adam iteration override.",
    )
    parser.add_argument(
        "--adam-lr",
        type=float,
        default=None,
        help="Optional Adam learning-rate override.",
    )
    parser.add_argument(
        "--lbfgs-max-iter",
        type=int,
        default=None,
        help="Optional L-BFGS iteration override.",
    )
    parser.add_argument(
        "--lbfgs-lr",
        type=float,
        default=None,
        help="Optional L-BFGS learning-rate override.",
    )
    parser.add_argument(
        "--residual-chunk-size",
        type=int,
        default=None,
        help="Optional residual chunk size override for gradient accumulation.",
    )
    parser.add_argument(
        "--lambda-bc",
        type=float,
        default=None,
        help="Optional boundary-condition loss weight override.",
    )
    parser.add_argument(
        "--lambda-rte-adam",
        type=float,
        default=None,
        help="Optional transport-residual loss weight override for the Adam stage.",
    )
    parser.add_argument(
        "--lambda-rte-lbfgs",
        type=float,
        default=None,
        help="Optional transport-residual loss weight override for the L-BFGS stage.",
    )
    parser.add_argument(
        "--lambda-bc-adam",
        type=float,
        default=None,
        help="Optional Adam-stage boundary-condition loss weight override.",
    )
    parser.add_argument(
        "--lambda-bc-lbfgs",
        type=float,
        default=None,
        help="Optional L-BFGS-stage boundary-condition loss weight override.",
    )
    parser.add_argument(
        "--lambda-bound",
        type=float,
        default=None,
        help="Optional soft boundedness-penalty weight override.",
    )
    parser.add_argument(
        "--lambda-bound-adam",
        type=float,
        default=None,
        help="Optional Adam-stage boundedness-penalty weight override.",
    )
    parser.add_argument(
        "--lambda-bound-lbfgs",
        type=float,
        default=None,
        help="Optional L-BFGS-stage boundedness-penalty weight override.",
    )
    parser.add_argument(
        "--save-stage-checkpoints",
        action="store_true",
        help=(
            "Save additional checkpoints after the Adam stage. This is intended "
            "for stage-audit experiments such as Fix-BC and does not alter the training objective."
        ),
    )
    parser.add_argument(
        "--boundary-monitor-samples",
        type=int,
        default=12000,
        help=(
            "Number of boundary samples used for stage-level inflow monitoring "
            "snapshots before/after training stages."
        ),
    )
    parser.add_argument(
        "--validation-random-rays",
        type=int,
        default=None,
        help="Optional random-validation ray-count override for monitor snapshots.",
    )
    return parser


def main() -> int:
    """CLI entry point for Stage 1B.2 forward scaffolding."""
    parser = build_parser()
    args = parser.parse_args()
    if args.dry_run:
        args.execute_training = False

    result = train_single_case(
        case_name=args.case,
        quality_name=args.quality,
        execute_training=bool(args.execute_training),
        results_root=Path(args.results_root),
        args=args,
    )
    print(json.dumps(result["training_info"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
