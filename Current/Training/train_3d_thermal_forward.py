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
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from scipy.stats import qmc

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
    from Current.Training.adaptive_forward_sampling import (  # noqa: E402
        refresh_collocation_with_residual_adaptive_points,
    )
    from Current.Utils.error_metrics import relative_error_statistics  # noqa: E402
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
    from Current.Training.adaptive_forward_sampling import (  # noqa: E402
        refresh_collocation_with_residual_adaptive_points,
    )
    from Current.Utils.error_metrics import relative_error_statistics  # noqa: E402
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


def _configure_torch_backend(matmul_precision: str | None) -> dict[str, object]:
    """Apply optional CUDA matmul settings and return a reproducibility record."""
    requested_precision = None if matmul_precision in {None, ""} else str(matmul_precision)
    if requested_precision is not None:
        torch.set_float32_matmul_precision(requested_precision)
        if torch.cuda.is_available() and requested_precision in {"high", "medium"}:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    return {
        "requested_matmul_precision": requested_precision,
        "active_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": (
            bool(torch.backends.cuda.matmul.allow_tf32)
            if torch.cuda.is_available()
            else None
        ),
        "cudnn_allow_tf32": (
            bool(torch.backends.cudnn.allow_tf32)
            if torch.cuda.is_available()
            else None
        ),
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
        "output_transform": output_transform,
        "output_softplus_beta": float(output_softplus_beta),
        "output_offset": float(output_offset),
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
        "bc_weight_mode": residual_weighting.get("bc_weight_mode", "uniform"),
        "bc_near_tangent_threshold": residual_weighting.get(
            "bc_near_tangent_threshold"
        ),
        "bc_near_tangent_factor": residual_weighting.get("bc_near_tangent_factor"),
        "radiance_scale_mode": residual_weighting["radiance_scale_mode"],
        "source_scale_mode": residual_weighting["source_scale_mode"],
        "residual_scale_mode": residual_weighting["residual_scale_mode"],
        "reference_temperature_k": residual_weighting["reference_temperature_k"],
        "explicit_radiance_scale": residual_weighting["explicit_radiance_scale"],
        "explicit_source_scale": residual_weighting["explicit_source_scale"],
        "explicit_residual_scale": residual_weighting["explicit_residual_scale"],
        "quadrature_weight_mode": residual_weighting.get(
            "quadrature_weight_mode",
            "sample_mean",
        ),
        "quadrature_use_solid_angle_measure": residual_weighting.get(
            "quadrature_use_solid_angle_measure",
            False,
        ),
        "quadrature_center_density_correction": residual_weighting.get(
            "quadrature_center_density_correction",
            False,
        ),
        "boundedness_penalty_mode": residual_weighting.get(
            "boundedness_penalty_mode",
            "negative_and_above_one",
        ),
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
    if getattr(args, "boundedness_penalty_mode", None) is not None:
        residual_weighting["boundedness_penalty_mode"] = str(
            args.boundedness_penalty_mode
        )
    if getattr(args, "quadrature_weight_mode", None) is not None:
        residual_weighting["quadrature_weight_mode"] = str(args.quadrature_weight_mode)
    if bool(getattr(args, "quadrature_solid_angle", False)):
        residual_weighting["quadrature_use_solid_angle_measure"] = True
    if bool(getattr(args, "disable_quadrature_solid_angle", False)):
        residual_weighting["quadrature_use_solid_angle_measure"] = False
    if bool(getattr(args, "quadrature_center_density_correction", False)):
        residual_weighting["quadrature_center_density_correction"] = True
    if bool(getattr(args, "disable_quadrature_center_density_correction", False)):
        residual_weighting["quadrature_center_density_correction"] = False

    second_stage_enabled = bool(
        getattr(quality_preset, "second_stage_enabled", False)
    )
    if bool(getattr(args, "enable_second_stage", False)):
        second_stage_enabled = True
    if bool(getattr(args, "disable_second_stage", False)):
        second_stage_enabled = False

    runtime = {
        "quality": quality_preset.name,
        "case": case_config.name,
        "case_id": case_config.case_id,
        "run_name": (
            None
            if getattr(args, "run_name", None) in {None, ""}
            else str(args.run_name)
        ),
        "hidden_layers": _resolved_value(
            getattr(args, "hidden_layers", None), quality_preset.hidden_layers
        ),
        "neurons": _resolved_value(getattr(args, "neurons", None), quality_preset.neurons),
        "activation": quality_preset.activation,
        "output_transform": str(
            _resolved_value(
                getattr(args, "output_transform", None),
                quality_preset.output_transform,
            )
        ),
        "output_softplus_beta": float(
            _resolved_value(
                getattr(args, "output_softplus_beta", None),
                quality_preset.output_softplus_beta,
            )
        ),
        "output_offset": float(
            _resolved_value(
                getattr(args, "output_offset", None),
                quality_preset.output_offset,
            )
        ),
        "second_stage_enabled": bool(second_stage_enabled),
        "second_stage_output_transform": str(
            _resolved_value(
                getattr(args, "second_stage_output_transform", None),
                getattr(quality_preset, "second_stage_output_transform", "softplus"),
            )
        ),
        "second_stage_output_softplus_beta": float(
            _resolved_value(
                getattr(args, "second_stage_output_softplus_beta", None),
                getattr(
                    quality_preset,
                    "second_stage_output_softplus_beta",
                    quality_preset.output_softplus_beta,
                ),
            )
        ),
        "second_stage_output_offset": float(
            _resolved_value(
                getattr(args, "second_stage_output_offset", None),
                getattr(
                    quality_preset,
                    "second_stage_output_offset",
                    quality_preset.output_offset,
                ),
            )
        ),
        "second_stage_adam_iters": int(
            _resolved_value(
                getattr(args, "second_stage_adam_iters", None),
                getattr(quality_preset, "second_stage_adam_iters", 0),
            )
        ),
        "second_stage_adam_lr": _resolved_value(
            getattr(args, "second_stage_adam_lr", None),
            getattr(quality_preset, "second_stage_adam_lr", None),
        ),
        "second_stage_lbfgs_max_iter": int(
            _resolved_value(
                getattr(args, "second_stage_lbfgs_max_iter", None),
                getattr(quality_preset, "second_stage_lbfgs_max_iter", 0),
            )
        ),
        "second_stage_lbfgs_lr": _resolved_value(
            getattr(args, "second_stage_lbfgs_lr", None),
            getattr(quality_preset, "second_stage_lbfgs_lr", None),
        ),
        "second_stage_boundedness_penalty_mode": _resolved_value(
            getattr(args, "second_stage_boundedness_penalty_mode", None),
            getattr(quality_preset, "second_stage_boundedness_penalty_mode", None),
        ),
        "second_stage_notes": list(
            getattr(quality_preset, "second_stage_notes", ())
        ),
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
        "adam_early_stop_patience": int(
            _resolved_value(
                getattr(args, "adam_early_stop_patience", None),
                optimizer.adam_early_stop_patience,
            )
        ),
        "adam_early_stop_warmup": int(
            _resolved_value(
                getattr(args, "adam_early_stop_warmup", None),
                optimizer.adam_early_stop_warmup,
            )
        ),
        "adam_early_stop_min_delta": float(
            _resolved_value(
                getattr(args, "adam_early_stop_min_delta", None),
                optimizer.adam_early_stop_min_delta,
            )
        ),
        "lbfgs_max_iter": _resolved_value(
            args.lbfgs_max_iter, optimizer.lbfgs_max_iter
        ),
        "lbfgs_lr": _resolved_value(args.lbfgs_lr, optimizer.lbfgs_lr),
        "lbfgs_history_size": optimizer.lbfgs_history_size,
        "lbfgs_tolerance_grad": optimizer.lbfgs_tolerance_grad,
        "lbfgs_tolerance_change": optimizer.lbfgs_tolerance_change,
        "lbfgs_boundary_relax_monitor_interval": int(
            getattr(optimizer, "lbfgs_boundary_relax_monitor_interval", 0)
        ),
        "lbfgs_boundary_relax_min_iter": int(
            getattr(optimizer, "lbfgs_boundary_relax_min_iter", 0)
        ),
        "lbfgs_boundary_relax_rmse_threshold": getattr(
            optimizer, "lbfgs_boundary_relax_rmse_threshold", None
        ),
        "lbfgs_boundary_relax_q95_threshold": getattr(
            optimizer, "lbfgs_boundary_relax_q95_threshold", None
        ),
        "lbfgs_boundary_relax_lambda_bc": getattr(
            optimizer, "lbfgs_boundary_relax_lambda_bc", None
        ),
        "residual_chunk_size": _resolved_value(
            args.residual_chunk_size, optimizer.residual_chunk_size
        ),
        "gradient_accumulation": optimizer.gradient_accumulation,
        "radiance_mode": quality_preset.radiance_mode,
        "residual_weighting": residual_weighting,
        "loss_scaling_controls": _loss_scaling_controls(residual_weighting),
        "sampling_strategy": quality_preset.sampling_strategy,
        "collocation_sampling_mode": quality_preset.collocation_sampling_mode,
        "collocation_center_fraction": float(
            quality_preset.collocation_center_fraction
        ),
        "collocation_boundary_shell_fraction": float(
            quality_preset.collocation_boundary_shell_fraction
        ),
        "collocation_boundary_shell_thickness": float(
            quality_preset.collocation_boundary_shell_thickness
        ),
        "collocation_resample_interval": int(
            _resolved_value(
                getattr(args, "collocation_resample_interval", None),
                0,
            )
        ),
        "collocation_resample_warmup_steps": int(
            _resolved_value(
                getattr(args, "collocation_resample_warmup_steps", None),
                0,
            )
        ),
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
        "monitor_interval_adam": int(quality_preset.monitor_interval_adam),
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
        "torch_backend": dict(getattr(args, "torch_backend_config", {})),
        "run_tag": None if getattr(args, "run_tag", None) in {None, ""} else str(args.run_tag),
        "save_stage_checkpoints": bool(getattr(args, "save_stage_checkpoints", False)),
        "adaptive_sampling_enabled": bool(
            quality_preset.adaptive_sampling_enabled
        ) and not bool(getattr(args, "disable_adaptive_sampling", False)),
        "adaptive_warmup_steps": int(
            _resolved_value(
                getattr(args, "adaptive_warmup_steps", None),
                quality_preset.adaptive_warmup_steps,
            )
        ),
        "adaptive_refresh_interval": int(
            _resolved_value(
                getattr(args, "adaptive_refresh_interval", None),
                quality_preset.adaptive_refresh_interval,
            )
        ),
        "adaptive_candidate_count": int(
            _resolved_value(
                getattr(args, "adaptive_candidate_count", None),
                quality_preset.adaptive_candidate_count,
            )
        ),
        "adaptive_fraction": float(
            _resolved_value(
                getattr(args, "adaptive_fraction", None),
                quality_preset.adaptive_fraction,
            )
        ),
        "adaptive_topk_fraction": float(
            _resolved_value(
                getattr(args, "adaptive_topk_fraction", None),
                quality_preset.adaptive_topk_fraction,
            )
        ),
        "adaptive_score_chunk_size": int(
            _resolved_value(
                getattr(args, "adaptive_score_chunk_size", None),
                quality_preset.adaptive_score_chunk_size,
            )
        ),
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


def _set_model_output_transform(
    model: torch.nn.Module,
    *,
    output_transform: str,
    output_softplus_beta: float,
    output_offset: float,
) -> dict[str, object]:
    """Switch the legacy PINN output transform in-place for stage-two correction."""
    before = {
        "output_transform": str(getattr(model, "output_transform", "identity")),
        "output_softplus_beta": float(
            getattr(model, "output_softplus_beta", 4.0)
        ),
        "output_offset": float(getattr(model, "output_offset", 0.0)),
    }
    model.output_transform = str(output_transform).lower()
    model.output_softplus_beta = float(output_softplus_beta)
    model.output_offset = float(output_offset)
    after = {
        "output_transform": str(getattr(model, "output_transform", "identity")),
        "output_softplus_beta": float(
            getattr(model, "output_softplus_beta", 4.0)
        ),
        "output_offset": float(getattr(model, "output_offset", 0.0)),
    }
    return {"before": before, "after": after}


def _build_second_stage_runtime(runtime: dict[str, object]) -> dict[str, object]:
    """Create a runtime clone for the optional output-constraint correction stage."""
    second_stage_runtime = deepcopy(runtime)
    second_stage_runtime["output_transform"] = str(
        runtime["second_stage_output_transform"]
    )
    second_stage_runtime["output_softplus_beta"] = float(
        runtime["second_stage_output_softplus_beta"]
    )
    second_stage_runtime["output_offset"] = float(
        runtime["second_stage_output_offset"]
    )
    second_stage_runtime["adam_iters"] = int(runtime["second_stage_adam_iters"])
    second_stage_runtime["adam_lr"] = float(
        runtime["adam_lr"]
        if runtime.get("second_stage_adam_lr") is None
        else runtime["second_stage_adam_lr"]
    )
    second_stage_runtime["lbfgs_max_iter"] = int(
        runtime["second_stage_lbfgs_max_iter"]
    )
    second_stage_runtime["lbfgs_lr"] = float(
        runtime["lbfgs_lr"]
        if runtime.get("second_stage_lbfgs_lr") is None
        else runtime["second_stage_lbfgs_lr"]
    )
    second_stage_runtime["adaptive_sampling_enabled"] = False
    second_stage_runtime["collocation_resample_interval"] = 0
    second_stage_runtime["collocation_resample_warmup_steps"] = 0

    residual_weighting = deepcopy(runtime["residual_weighting"])
    penalty_mode = runtime.get("second_stage_boundedness_penalty_mode")
    if penalty_mode not in {None, ""}:
        residual_weighting["boundedness_penalty_mode"] = str(penalty_mode)
    second_stage_runtime["residual_weighting"] = residual_weighting
    second_stage_runtime["loss_scaling_controls"] = _loss_scaling_controls(
        residual_weighting
    )
    return second_stage_runtime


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


def _generate_training_collocation_batch(
    *,
    physics: RadTrans3D_ThermalSingleBandPhysics,
    runtime: dict[str, object],
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    """Build collocation points and a reproducible sampling audit summary."""
    n_coll = int(runtime["n_coll"])
    seed = int(runtime["seed"])
    mode = str(runtime.get("collocation_sampling_mode", "uniform_center"))
    center_fraction = float(runtime.get("collocation_center_fraction", 0.5))
    shell_fraction = float(runtime.get("collocation_boundary_shell_fraction", 0.0))
    shell_thickness = float(runtime.get("collocation_boundary_shell_thickness", 0.10))
    sobol_skip = int(runtime.get("collocation_sobol_skip", 0))

    if mode == "uniform_center":
        x_coll, y_coll = physics.generate_collocation_points(
            n_coll, sampling_seed=seed, sobol_skip=sobol_skip
        )
        summary = {
            "sampling_mode": "uniform_center",
            "seed": seed,
            "sobol_skip": sobol_skip,
            "n_collocation": n_coll,
            "uniform_count": int(n_coll // 2),
            "center_count": int(n_coll - (n_coll // 2)),
            "boundary_shell_count": 0,
            "boundary_shell_fraction": 0.0,
            "boundary_shell_thickness": 0.0,
            "shell_face_counts": {},
        }
        return x_coll, y_coll, summary

    if mode == "uniform_sobol":
        center_fraction = 0.0
        shell_fraction = 0.0
    elif mode == "uniform_center_mixed":
        shell_fraction = 0.0
    elif mode != "uniform_center_boundary_shell":
        raise ValueError(
            "Unknown collocation_sampling_mode="
            f"{mode!r}. Expected one of uniform_center, uniform_sobol, "
            "uniform_center_mixed, uniform_center_boundary_shell."
        )

    if not 0.0 <= center_fraction <= 1.0:
        raise ValueError("collocation_center_fraction must lie in [0, 1].")
    if not 0.0 <= shell_fraction <= 1.0:
        raise ValueError("collocation_boundary_shell_fraction must lie in [0, 1].")
    if center_fraction + shell_fraction >= 1.0:
        raise ValueError(
            "collocation_center_fraction + collocation_boundary_shell_fraction must stay below 1."
        )
    if not 0.0 < shell_thickness < 0.5:
        raise ValueError("collocation_boundary_shell_thickness must lie in (0, 0.5).")

    center_count = int(round(n_coll * center_fraction))
    shell_count = int(round(n_coll * shell_fraction))
    uniform_count = int(n_coll - center_count - shell_count)
    if uniform_count < 0:
        raise ValueError("Resolved uniform collocation count became negative.")

    tensors: list[torch.Tensor] = []
    if uniform_count > 0:
        sampler_uniform = qmc.Sobol(d=5, scramble=False)
        uniform_skip = seed + sobol_skip
        if uniform_skip > 0:
            sampler_uniform.fast_forward(uniform_skip)
        points_uniform = sampler_uniform.random(n=uniform_count)
        xyz_uniform = points_uniform[:, :3]
        theta_uniform = np.pi * points_uniform[:, 3]
        phi_uniform = 2.0 * np.pi * points_uniform[:, 4]
        coords_uniform = np.stack(
            [
                xyz_uniform[:, 0],
                xyz_uniform[:, 1],
                xyz_uniform[:, 2],
                theta_uniform,
                phi_uniform,
            ],
            axis=1,
        )
        tensors.append(
            torch.tensor(coords_uniform, dtype=torch.float32, device=physics.dev)
        )

    if center_count > 0:
        sampler_center = qmc.Sobol(d=5, scramble=False)
        center_skip = seed + 1 + sobol_skip
        if center_skip > 0:
            sampler_center.fast_forward(center_skip)
        points_center = sampler_center.random(n=center_count)
        xyz_center = 0.3 + 0.4 * points_center[:, :3]
        theta_center = np.pi * points_center[:, 3]
        phi_center = 2.0 * np.pi * points_center[:, 4]
        coords_center = np.stack(
            [
                xyz_center[:, 0],
                xyz_center[:, 1],
                xyz_center[:, 2],
                theta_center,
                phi_center,
            ],
            axis=1,
        )
        tensors.append(
            torch.tensor(coords_center, dtype=torch.float32, device=physics.dev)
        )

    shell_face_counts = {
        "x_minus": 0,
        "x_plus": 0,
        "y_minus": 0,
        "y_plus": 0,
        "z_minus": 0,
        "z_plus": 0,
    }
    if shell_count > 0:
        sampler_shell = qmc.Sobol(d=5, scramble=False)
        shell_skip = seed + 2 + sobol_skip
        if shell_skip > 0:
            sampler_shell.fast_forward(shell_skip)
        points_shell = sampler_shell.random(n=shell_count)

        face_ids = np.minimum((points_shell[:, 0] * 6.0).astype(np.int64), 5)
        shell_xyz = np.zeros((shell_count, 3), dtype=np.float64)
        shell_xyz[:, 0] = points_shell[:, 1]
        shell_xyz[:, 1] = points_shell[:, 2]
        shell_xyz[:, 2] = points_shell[:, 3]
        depth = shell_thickness * points_shell[:, 4]

        mask = face_ids == 0
        shell_xyz[mask, 0] = depth[mask]
        shell_face_counts["x_minus"] = int(np.count_nonzero(mask))

        mask = face_ids == 1
        shell_xyz[mask, 0] = 1.0 - depth[mask]
        shell_face_counts["x_plus"] = int(np.count_nonzero(mask))

        mask = face_ids == 2
        shell_xyz[mask, 1] = depth[mask]
        shell_face_counts["y_minus"] = int(np.count_nonzero(mask))

        mask = face_ids == 3
        shell_xyz[mask, 1] = 1.0 - depth[mask]
        shell_face_counts["y_plus"] = int(np.count_nonzero(mask))

        mask = face_ids == 4
        shell_xyz[mask, 2] = depth[mask]
        shell_face_counts["z_minus"] = int(np.count_nonzero(mask))

        mask = face_ids == 5
        shell_xyz[mask, 2] = 1.0 - depth[mask]
        shell_face_counts["z_plus"] = int(np.count_nonzero(mask))

        theta_shell = np.pi * points_shell[:, 1]
        phi_shell = 2.0 * np.pi * points_shell[:, 2]
        coords_shell = np.stack(
            [
                shell_xyz[:, 0],
                shell_xyz[:, 1],
                shell_xyz[:, 2],
                theta_shell,
                phi_shell,
            ],
            axis=1,
        )
        tensors.append(
            torch.tensor(coords_shell, dtype=torch.float32, device=physics.dev)
        )

    x_coll = torch.cat(tensors, dim=0)
    if x_coll.shape[0] != n_coll:
        raise RuntimeError(
            f"Resolved collocation batch has {x_coll.shape[0]} samples, expected {n_coll}."
        )
    y_coll = torch.full(
        (n_coll, 1), float("nan"), dtype=torch.float32, device=physics.dev
    )
    summary = {
        "sampling_mode": mode,
        "seed": seed,
        "sobol_skip": sobol_skip,
        "n_collocation": n_coll,
        "uniform_count": uniform_count,
        "center_count": center_count,
        "boundary_shell_count": shell_count,
        "boundary_shell_fraction": shell_count / max(1, n_coll),
        "boundary_shell_thickness": shell_thickness,
        "shell_face_counts": shell_face_counts,
    }
    return x_coll, y_coll, summary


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


def _resample_training_collocation_batch(
    *,
    physics: RadTrans3D_ThermalSingleBandPhysics,
    runtime: dict[str, object],
    step: int,
    resample_index: int,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Rebuild collocation points during Adam without changing other runtime knobs."""
    runtime_for_resample = dict(runtime)
    # Use non-overlapping Sobol blocks while keeping the run deterministic.
    runtime_for_resample["collocation_sobol_skip"] = int(resample_index) * max(
        1, int(runtime["n_coll"])
    )
    x_coll, _, summary = _generate_training_collocation_batch(
        physics=physics,
        runtime=runtime_for_resample,
    )
    summary["stage"] = "adam"
    summary["step"] = int(step)
    summary["resample_index"] = int(resample_index)
    return x_coll, summary


def _boundedness_penalty_terms(
    *,
    model: torch.nn.Module,
    physics: RadTrans3D_ThermalSingleBandPhysics,
    x_coll: torch.Tensor,
    x_b: torch.Tensor,
    y_b: torch.Tensor,
    device: torch.device,
    penalty_mode: str = "negative_and_above_one",
) -> dict[str, torch.Tensor]:
    """Return targeted soft penalties for negative and above-one raw predictions."""
    mode = str(penalty_mode)
    if mode not in {"negative_and_above_one", "negative_only"}:
        raise ValueError(f"Unknown boundedness penalty mode: {mode!r}.")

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
    n_boundary = int(x_b.shape[0])
    boundary_predictions = (
        predictions[:n_boundary]
        if n_boundary > 0
        else torch.empty((0,), dtype=torch.float32, device=device)
    )

    negative_violation = torch.relu(-predictions)
    above_one_violation = torch.relu(predictions - 1.0)
    loss_negative_global = _mean_square_violation(negative_violation)
    loss_above_one_global = _mean_square_violation(above_one_violation)

    boundary_above_one_violation = torch.relu(boundary_predictions - 1.0)
    loss_above_one_boundary = _mean_square_violation(boundary_above_one_violation)

    if n_boundary > 0 and hasattr(physics, "boundary_inflow_mask_and_sdotn"):
        _, inflow_mask = physics.boundary_inflow_mask_and_sdotn(x_b)
        inflow_predictions = boundary_predictions[inflow_mask]
    elif n_boundary > 0:
        inflow_predictions, _ = physics.apply_bc(x_b, y_b, model)
    else:
        inflow_predictions = torch.empty((0,), dtype=torch.float32, device=device)
    inflow_negative_violation = torch.relu(-inflow_predictions)
    loss_negative_inflow = _mean_square_violation(inflow_negative_violation)

    # Keep the regularizer gentle overall, but explicitly resist negative inflow
    # baseline drift and the persistent >1 same-ray / random-ray overshoot seen
    # in the formal-candidate audits.
    loss_negative = loss_negative_global + 3.0 * loss_negative_inflow
    if mode == "negative_only":
        loss_above_one = _zero_scalar()
    else:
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


def _normalise_positive_weights(weights: torch.Tensor) -> torch.Tensor:
    """Normalise quadrature weights to mean one without changing positivity."""
    if weights.numel() == 0:
        return weights
    weights = torch.clamp(weights, min=1.0e-8)
    return weights / torch.clamp(weights.mean(), min=1.0e-8)


def _quadrature_weight_stats(prefix: str, weights: torch.Tensor) -> dict[str, float]:
    """Return compact diagnostics for loss quadrature weights."""
    if weights.numel() == 0:
        return {
            f"{prefix}_weight_mean": 0.0,
            f"{prefix}_weight_max": 0.0,
            f"{prefix}_weight_min": 0.0,
            f"{prefix}_weight_q95": 0.0,
        }
    detached = weights.detach()
    return {
        f"{prefix}_weight_mean": float(detached.mean().item()),
        f"{prefix}_weight_max": float(detached.max().item()),
        f"{prefix}_weight_min": float(detached.min().item()),
        f"{prefix}_weight_q95": float(
            torch.quantile(detached, 0.95).item()
        ),
    }


def _build_collocation_quadrature_weights(
    *,
    x_coll: torch.Tensor,
    runtime: dict[str, object],
) -> tuple[torch.Tensor | None, dict[str, float]]:
    """Build PINN-style quadrature weights for interior residual samples.

    The legacy objective treats every sampled point equally. The standard PINN
    integral objective treats points as quadrature nodes, so intentionally
    over-sampled regions such as the center cube should not automatically
    receive proportional influence in the RTE loss.
    """
    weighting = runtime["residual_weighting"]
    mode = str(weighting.get("quadrature_weight_mode", "sample_mean"))
    if mode == "sample_mean":
        return None, {
            "quadrature_weight_mode_sample_mean": 1.0,
            "quadrature_weight_mode_standard_pinn_integral": 0.0,
            "collocation_solid_angle_weighting": 0.0,
            "collocation_center_density_correction": 0.0,
        }
    if mode != "standard_pinn_integral":
        raise ValueError(f"Unknown quadrature_weight_mode={mode!r}.")

    weights = torch.ones((x_coll.shape[0],), dtype=torch.float32, device=x_coll.device)
    use_solid_angle = bool(weighting.get("quadrature_use_solid_angle_measure", False))
    if use_solid_angle and x_coll.shape[1] >= 4:
        theta = x_coll[:, 3]
        weights = weights * torch.clamp(torch.sin(theta), min=1.0e-6)

    use_center_correction = bool(
        weighting.get("quadrature_center_density_correction", False)
    )
    center_correction_applied = False
    mode_name = str(runtime.get("collocation_sampling_mode", "uniform_center"))
    shell_fraction = float(runtime.get("collocation_boundary_shell_fraction", 0.0))
    if use_center_correction and mode_name.startswith("uniform_center") and shell_fraction <= 0.0:
        center_fraction = float(runtime.get("collocation_center_fraction", 0.5))
        center_fraction = min(max(center_fraction, 0.0), 1.0)
        uniform_fraction = max(1.0e-6, 1.0 - center_fraction)
        center_volume = 0.4**3
        xyz = x_coll[:, :3]
        in_center = torch.all((xyz >= 0.3) & (xyz <= 0.7), dim=1)
        sampling_density = torch.full_like(weights, uniform_fraction)
        if center_fraction > 0.0:
            sampling_density = sampling_density + in_center.to(weights.dtype) * (
                center_fraction / center_volume
            )
        weights = weights / torch.clamp(sampling_density, min=1.0e-6)
        center_correction_applied = True

    weights = _normalise_positive_weights(weights)
    stats = {
        "quadrature_weight_mode_sample_mean": 0.0,
        "quadrature_weight_mode_standard_pinn_integral": 1.0,
        "collocation_solid_angle_weighting": 1.0 if use_solid_angle else 0.0,
        "collocation_center_density_correction": (
            1.0 if center_correction_applied else 0.0
        ),
    }
    stats.update(_quadrature_weight_stats("collocation_quadrature", weights))
    return weights, stats


def _build_inflow_bc_weights(
    *,
    physics: RadTrans3D_ThermalSingleBandPhysics,
    x_b: torch.Tensor,
    bc_weight_mode: str,
    bc_near_tangent_threshold: float | None,
    bc_near_tangent_factor: float | None,
    quadrature_weight_mode: str = "sample_mean",
    quadrature_use_solid_angle_measure: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Build optional inflow BC weights without changing the target itself."""
    s_dot_n, inflow_mask = physics.boundary_inflow_mask_and_sdotn(x_b)
    inflow_sdotn = s_dot_n[inflow_mask]
    if inflow_sdotn.numel() == 0:
        empty = torch.empty((0,), dtype=torch.float32, device=x_b.device)
        return empty, {
            "bc_weight_mean": 0.0,
            "bc_weight_max": 0.0,
            "bc_weight_boosted_fraction": 0.0,
        }

    weights = torch.ones_like(inflow_sdotn, dtype=torch.float32)
    if (
        str(quadrature_weight_mode) == "standard_pinn_integral"
        and bool(quadrature_use_solid_angle_measure)
        and x_b.shape[1] >= 4
    ):
        theta_inflow = x_b[inflow_mask, 3]
        weights = weights * torch.clamp(torch.sin(theta_inflow), min=1.0e-6)
    if str(bc_weight_mode) == "inflow_sdotn":
        threshold = (
            -0.25 if bc_near_tangent_threshold is None else float(bc_near_tangent_threshold)
        )
        factor = 1.0 if bc_near_tangent_factor is None else float(bc_near_tangent_factor)
        if factor > 1.0 and threshold < 0.0:
            closeness = torch.clamp(
                (inflow_sdotn - float(threshold)) / max(1.0e-6, -float(threshold)),
                min=0.0,
                max=1.0,
            )
            weights = 1.0 + (factor - 1.0) * closeness

    if str(quadrature_weight_mode) == "standard_pinn_integral":
        weights = _normalise_positive_weights(weights)
    boosted_fraction = float(torch.count_nonzero(weights > 1.0).item()) / max(
        1, int(weights.numel())
    )
    stats = {
        "bc_weight_mean": float(weights.mean().detach().item()),
        "bc_weight_max": float(weights.max().detach().item()),
        "bc_weight_boosted_fraction": boosted_fraction,
        "bc_solid_angle_weighting": (
            1.0
            if str(quadrature_weight_mode) == "standard_pinn_integral"
            and bool(quadrature_use_solid_angle_measure)
            else 0.0
        ),
    }
    stats.update(_quadrature_weight_stats("bc_quadrature", weights))
    return weights, stats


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
    summary = {
        "number_of_rays": int(i_ref.size),
        "mean_signed_diff": float(np.mean(diff)),
        "mean_abs_diff": float(np.mean(abs_diff)),
        "rmse": float(np.sqrt(np.mean(np.square(diff)))),
        "mean_raw": float(np.mean(i_raw)),
        "mean_ref": float(np.mean(i_ref)),
        "count_above_1": int(np.count_nonzero(i_raw > 1.0)),
    }
    summary.update(relative_error_statistics(i_raw, i_ref))
    return summary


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
    summary = {
        "number_of_rays": int(i_raw.size),
        "mean_abs_diff": float(np.mean(abs_diff)),
        "rmse": float(np.sqrt(np.mean(np.square(diff)))),
        "mean_signed_diff": float(np.mean(diff)),
        "relative_l2": float(np.linalg.norm(diff) / max(1.0e-12, np.linalg.norm(i_ref))),
        "boundedness": boundedness,
    }
    summary.update(relative_error_statistics(i_raw, i_ref))
    return summary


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
    can_use_pure_absorption_reference = (
        abs(float(getattr(case_config, "sigma_s_default", 0.0))) <= 1.0e-12
    )
    boundary_snapshot = _compute_boundary_monitor_snapshot(
        model=model,
        physics=physics,
        n_boundary_samples=n_boundary_samples,
        sampling_seed=sampling_seed,
    )
    short_path_snapshot = (
        _compute_short_path_monitor_snapshot(
            model=model,
            case_config=case_config,
            physics=physics,
            wavelength_nm=float(physics.wavelength_nm),
            radiance_mode=str(physics.radiance_mode),
        )
        if can_use_pure_absorption_reference
        else None
    )
    micro_ray_monitor = (
        _compute_formal_micro_monitor_snapshot(
            model=model,
            case_name=case_config.name,
            device=physics.dev,
            wavelength_nm=float(physics.wavelength_nm),
            radiance_mode=str(physics.radiance_mode),
        )
        if can_use_pure_absorption_reference
        else None
    )
    reference_validation = _compute_reference_validation_snapshot(
        model=model,
        device=physics.dev,
        reference_suite=reference_suite,
    )
    random_validation = (
        _compute_random_validation_snapshot(
            model=model,
            device=physics.dev,
            case_name=case_config.name,
            wavelength_nm=float(physics.wavelength_nm),
            radiance_mode=str(physics.radiance_mode),
            n_rays=int(validation_random_rays),
            seed=int(sampling_seed) + 77,
        )
        if can_use_pure_absorption_reference
        else None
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
        "pure_absorption_reference_monitors_enabled": can_use_pure_absorption_reference,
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
    runtime: dict[str, object],
    lambda_bc: float,
    lambda_rte: float,
    lambda_bound: float,
    residual_chunk_size: int,
    bc_weight_mode: str,
    bc_near_tangent_threshold: float | None,
    bc_near_tangent_factor: float | None,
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
    bc_weight_stats = {
        "bc_weight_mean": 1.0,
        "bc_weight_max": 1.0,
        "bc_weight_boosted_fraction": 0.0,
    }

    weighting = runtime["residual_weighting"]
    quadrature_mode = str(weighting.get("quadrature_weight_mode", "sample_mean"))
    quadrature_use_solid_angle = bool(
        weighting.get("quadrature_use_solid_angle_measure", False)
    )

    u_pred_b, u_train_b = physics.apply_bc(x_b, y_b, model)
    if u_pred_b.numel() > 0:
        bc_weights, bc_weight_stats = _build_inflow_bc_weights(
            physics=physics,
            x_b=x_b,
            bc_weight_mode=bc_weight_mode,
            bc_near_tangent_threshold=bc_near_tangent_threshold,
            bc_near_tangent_factor=bc_near_tangent_factor,
            quadrature_weight_mode=quadrature_mode,
            quadrature_use_solid_angle_measure=quadrature_use_solid_angle,
        )
        bc_sq = (u_pred_b - u_train_b) ** 2
        if bc_weights.numel() == bc_sq.numel():
            bc_loss = torch.sum(bc_sq * bc_weights) / torch.clamp(
                torch.sum(bc_weights),
                min=1.0,
            )
        else:
            bc_loss = torch.mean(bc_sq)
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
            penalty_mode=str(
                weighting.get(
                    "boundedness_penalty_mode",
                    "negative_and_above_one",
                )
            ),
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
    collocation_weights, collocation_weight_stats = _build_collocation_quadrature_weights(
        x_coll=x_coll,
        runtime=runtime,
    )
    collocation_weight_sum = (
        None
        if collocation_weights is None
        else torch.clamp(torch.sum(collocation_weights), min=1.0e-8)
    )
    for start in range(0, n_coll, chunk_size):
        end = min(start + chunk_size, n_coll)
        x_chunk = x_coll[start:end]
        residual_chunk = physics.compute_res_thermal(
            model,
            x_chunk,
            scaled_residual=True,
        )
        residual_sq = residual_chunk**2
        if collocation_weights is None:
            chunk_weight = float(end - start) / float(n_coll)
            chunk_mse = torch.mean(residual_sq)
            residual_loss = residual_loss + chunk_mse.detach() * chunk_weight
            weighted_chunk = lambda_rte * chunk_mse * chunk_weight
        else:
            weight_chunk = collocation_weights[start:end]
            weighted_chunk_mse = torch.sum(residual_sq * weight_chunk) / collocation_weight_sum
            residual_loss = residual_loss + weighted_chunk_mse.detach()
            weighted_chunk = lambda_rte * weighted_chunk_mse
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
        "boundedness_penalty_mode_negative_only": float(
            str(
                weighting.get(
                    "boundedness_penalty_mode",
                    "negative_and_above_one",
                )
            )
            == "negative_only"
        ),
        "residual_chunk_size": int(chunk_size),
        "bc_weight_mean": float(bc_weight_stats["bc_weight_mean"]),
        "bc_weight_max": float(bc_weight_stats["bc_weight_max"]),
        "bc_weight_boosted_fraction": float(
            bc_weight_stats["bc_weight_boosted_fraction"]
        ),
        "quadrature_weight_mode_standard_pinn_integral": float(
            collocation_weight_stats["quadrature_weight_mode_standard_pinn_integral"]
        ),
        "collocation_solid_angle_weighting": float(
            collocation_weight_stats["collocation_solid_angle_weighting"]
        ),
        "collocation_center_density_correction": float(
            collocation_weight_stats["collocation_center_density_correction"]
        ),
    }
    for key, value in collocation_weight_stats.items():
        if key not in metrics:
            metrics[key] = float(value)
    for key, value in bc_weight_stats.items():
        if key not in metrics:
            metrics[key] = float(value)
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


def _update_adam_early_stop_state(
    *,
    step: int,
    loss_total: float,
    state: dict[str, object],
) -> bool:
    """Track Adam loss-plateau state and report whether early stop should trigger."""
    if not bool(state.get("enabled", False)):
        return False

    warmup = int(state.get("warmup", 0))
    patience = int(state.get("patience", 0))
    min_delta = float(state.get("min_delta", 0.0))
    best_loss = state.get("best_loss")

    if best_loss is None:
        state["best_loss"] = float(loss_total)
        state["best_step"] = int(step)
        state["stale_steps"] = 0
        return False

    best_loss_value = float(best_loss)
    improvement_threshold = best_loss_value * (1.0 - min_delta)
    if float(loss_total) < improvement_threshold:
        state["best_loss"] = float(loss_total)
        state["best_step"] = int(step)
        state["stale_steps"] = 0
        return False

    if step <= warmup:
        return False

    state["stale_steps"] = int(state.get("stale_steps", 0)) + 1
    if patience > 0 and int(state["stale_steps"]) >= patience:
        state["triggered"] = True
        state["stop_step"] = int(step)
        return True
    return False


def _build_lbfgs_boundary_relax_state(
    *,
    runtime: dict[str, object],
    initial_lambda_bc: float,
) -> dict[str, object]:
    """Create mutable state for optional late-LBFGS BC-weight relaxation."""
    relaxed_lambda_bc = runtime.get("lbfgs_boundary_relax_lambda_bc")
    rmse_threshold = runtime.get("lbfgs_boundary_relax_rmse_threshold")
    q95_threshold = runtime.get("lbfgs_boundary_relax_q95_threshold")
    monitor_interval = int(runtime.get("lbfgs_boundary_relax_monitor_interval", 0))
    enabled = (
        monitor_interval > 0
        and relaxed_lambda_bc is not None
        and rmse_threshold is not None
        and q95_threshold is not None
    )
    return {
        "enabled": bool(enabled),
        "monitor_interval": monitor_interval,
        "min_iter": int(runtime.get("lbfgs_boundary_relax_min_iter", 0)),
        "rmse_threshold": None if rmse_threshold is None else float(rmse_threshold),
        "q95_threshold": None if q95_threshold is None else float(q95_threshold),
        "initial_lambda_bc": float(initial_lambda_bc),
        "relaxed_lambda_bc": (
            None if relaxed_lambda_bc is None else float(relaxed_lambda_bc)
        ),
        "current_lambda_bc": float(initial_lambda_bc),
        "triggered": False,
        "trigger_step": None,
        "trigger_rmse": None,
        "trigger_q95": None,
        "checks": [],
    }


def _update_lbfgs_boundary_relax_state(
    *,
    step: int,
    boundary_snapshot: dict[str, object],
    state: dict[str, object],
) -> bool:
    """Update late-LBFGS BC relaxation state from a boundary-only snapshot."""
    if not bool(state.get("enabled", False)):
        return False

    overall = boundary_snapshot.get("overall", {})
    rmse = float(overall.get("rmse", float("inf")))
    q95 = float(overall.get("q95", float("inf")))
    state["checks"].append(
        {
            "step": int(step),
            "rmse": rmse,
            "q95": q95,
            "lambda_bc_before": float(state["current_lambda_bc"]),
        }
    )

    if bool(state.get("triggered", False)):
        return False
    if int(step) < int(state.get("min_iter", 0)):
        return False
    if rmse > float(state["rmse_threshold"]) or q95 > float(state["q95_threshold"]):
        return False

    state["triggered"] = True
    state["trigger_step"] = int(step)
    state["trigger_rmse"] = rmse
    state["trigger_q95"] = q95
    state["current_lambda_bc"] = float(state["relaxed_lambda_bc"])
    return True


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
    monitor_callback: Callable[[str, int], dict[str, object]] | None = None,
    monitor_seed_base: int = 0,
    stage_label: str = "adam",
) -> tuple[
    list[dict[str, float]],
    dict[str, object],
    torch.Tensor,
    dict[str, object],
    dict[str, object],
]:
    """Run the Adam warm-up stage with reduced PDE residual weight."""
    history: list[dict[str, float]] = []
    adam_iters = int(runtime["adam_iters"])
    adaptive_state: dict[str, object] = {
        "enabled": bool(runtime.get("adaptive_sampling_enabled", False)),
        "warmup_steps": int(runtime.get("adaptive_warmup_steps", 0)),
        "refresh_interval": int(runtime.get("adaptive_refresh_interval", 0)),
        "candidate_count": int(runtime.get("adaptive_candidate_count", 0)),
        "adaptive_fraction": float(runtime.get("adaptive_fraction", 0.0)),
        "topk_fraction": float(runtime.get("adaptive_topk_fraction", 0.5)),
        "score_chunk_size": int(runtime.get("adaptive_score_chunk_size", 256)),
        "refresh_count": 0,
        "refreshes": [],
        "disabled_after_error": False,
        "last_error": None,
    }
    resample_state: dict[str, object] = {
        "enabled": int(runtime.get("collocation_resample_interval", 0)) > 0,
        "interval": int(runtime.get("collocation_resample_interval", 0)),
        "warmup_steps": int(runtime.get("collocation_resample_warmup_steps", 0)),
        "resample_count": 0,
        "resamples": [],
    }
    if adam_iters <= 0:
        return history, {
            "enabled": False,
            "warmup": 0,
            "patience": 0,
            "min_delta": 0.0,
            "triggered": False,
            "stop_step": None,
            "best_step": None,
            "best_loss": None,
            "stale_steps": 0,
            "completed_steps": 0,
        }, x_coll, adaptive_state, resample_state

    weighting = runtime["residual_weighting"]
    lambda_bc_adam = _resolved_stage_value(
        weighting.get("lambda_bc_adam"),
        weighting["lambda_bc"],
    )
    lambda_bound_adam = _resolved_stage_value(
        weighting.get("lambda_bound_adam"),
        weighting.get("lambda_bound", 0.0),
    )
    bc_weight_mode = str(weighting.get("bc_weight_mode", "uniform"))
    bc_near_tangent_threshold = weighting.get("bc_near_tangent_threshold")
    bc_near_tangent_factor = weighting.get("bc_near_tangent_factor")
    monitor_interval = int(runtime.get("monitor_interval_adam", 0))
    early_stop_state: dict[str, object] = {
        "enabled": int(runtime.get("adam_early_stop_patience", 0)) > 0,
        "warmup": int(runtime.get("adam_early_stop_warmup", 0)),
        "patience": int(runtime.get("adam_early_stop_patience", 0)),
        "min_delta": float(runtime.get("adam_early_stop_min_delta", 0.0)),
        "triggered": False,
        "stop_step": None,
        "best_step": None,
        "best_loss": None,
        "stale_steps": 0,
        "completed_steps": 0,
    }
    print_interval = _progress_interval(adam_iters)
    stage_started_at = time.time()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(runtime["adam_lr"]))
    adaptive_enabled = bool(adaptive_state["enabled"])
    adaptive_enabled = adaptive_enabled and float(adaptive_state["adaptive_fraction"]) > 0.0
    adaptive_enabled = adaptive_enabled and int(adaptive_state["refresh_interval"]) > 0
    adaptive_enabled = adaptive_enabled and int(adaptive_state["candidate_count"]) > 0
    adaptive_state["enabled"] = bool(adaptive_enabled)
    resample_enabled = bool(resample_state["enabled"])
    resample_enabled = resample_enabled and int(resample_state["interval"]) > 0
    resample_state["enabled"] = bool(resample_enabled)
    base_collocation = x_coll.detach().clone()
    for step in range(1, adam_iters + 1):
        if (
            resample_enabled
            and step > 1
            and step > int(resample_state["warmup_steps"])
            and (step - 1) % int(resample_state["interval"]) == 0
        ):
            resample_index = int(resample_state["resample_count"]) + 1
            x_coll, resample_summary = _resample_training_collocation_batch(
                physics=physics,
                runtime=runtime,
                step=step - 1,
                resample_index=resample_index,
            )
            base_collocation = x_coll.detach().clone()
            resample_state["resample_count"] = resample_index
            resample_state["resamples"].append(resample_summary)
            print(
                (
                    f"[train][{stage_label}][resample] "
                    f"after_step={step - 1}/{adam_iters} "
                    f"resample_index={resample_index} "
                    f"seed={resample_summary['seed']} "
                    f"sobol_skip={resample_summary.get('sobol_skip', 0)} "
                    f"n_coll={resample_summary['n_collocation']}"
                ),
                flush=True,
            )
        _, metrics = _compute_loss_and_backward(
            model=model,
            physics=physics,
            x_coll=x_coll,
            x_b=x_b,
            y_b=y_b,
            optimizer=optimizer,
            runtime=runtime,
            lambda_bc=lambda_bc_adam,
            lambda_rte=float(weighting["lambda_rte_adam"]),
            lambda_bound=lambda_bound_adam,
            residual_chunk_size=int(runtime["residual_chunk_size"]),
            bc_weight_mode=bc_weight_mode,
            bc_near_tangent_threshold=bc_near_tangent_threshold,
            bc_near_tangent_factor=bc_near_tangent_factor,
        )
        optimizer.step()
        metrics["stage"] = stage_label
        metrics["step"] = step
        metrics["adaptive_refreshed"] = 0.0
        metrics["collocation_resampled_count"] = float(
            resample_state["resample_count"]
        )
        history.append(metrics)
        early_stop_state["completed_steps"] = len(history)
        if step == 1 or step == adam_iters or step % print_interval == 0:
            _print_training_progress(
                stage=stage_label,
                step=step,
                total_steps=adam_iters,
                metrics=metrics,
                stage_started_at=stage_started_at,
                training_started_at=training_started_at,
            )
        if (
            monitor_callback is not None
            and monitor_interval > 0
            and step != adam_iters
            and step % monitor_interval == 0
        ):
            monitor_callback(
                f"{stage_label}_step_{step:04d}",
                int(monitor_seed_base) + step,
            )
        if (
            adaptive_enabled
            and step >= int(adaptive_state["warmup_steps"])
            and step != adam_iters
            and step % int(adaptive_state["refresh_interval"]) == 0
        ):
            refresh_seed = int(runtime["seed"]) + 100000 + step
            try:
                x_coll, refresh_summary = refresh_collocation_with_residual_adaptive_points(
                    model=model,
                    physics=physics,
                    base_collocation=base_collocation,
                    n_collocation=int(runtime["n_coll"]),
                    adaptive_fraction=float(adaptive_state["adaptive_fraction"]),
                    candidate_count=int(adaptive_state["candidate_count"]),
                    topk_fraction=float(adaptive_state["topk_fraction"]),
                    score_chunk_size=int(adaptive_state["score_chunk_size"]),
                    seed=refresh_seed,
                )
            except torch.cuda.OutOfMemoryError as exc:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                adaptive_enabled = False
                adaptive_state["disabled_after_error"] = True
                adaptive_state["last_error"] = str(exc)
                print(
                    (
                        f"[train][{stage_label}][adaptive] disabled_after_oom "
                        f"step={step}/{adam_iters} error={exc}"
                    ),
                    flush=True,
                )
            else:
                refresh_summary["stage"] = "adam"
                refresh_summary["step"] = int(step)
                adaptive_state["refresh_count"] = int(adaptive_state["refresh_count"]) + 1
                adaptive_state["refreshes"].append(refresh_summary)
                metrics["adaptive_refreshed"] = 1.0
                metrics["adaptive_candidate_q95"] = float(
                    refresh_summary["candidate_score_stats"]["q95"]
                )
                metrics["adaptive_selected_mean"] = float(
                    refresh_summary["selected_score_stats"]["mean"]
                )
                print(
                    (
                        f"[train][{stage_label}][adaptive] "
                        f"step={step}/{adam_iters} "
                        f"candidate_q95={float(refresh_summary['candidate_score_stats']['q95']):.6f} "
                        f"selected_mean={float(refresh_summary['selected_score_stats']['mean']):.6f} "
                        f"adaptive_count={refresh_summary['adaptive_count']} "
                        f"base_count={refresh_summary['base_count']}"
                    ),
                    flush=True,
                )
        if _update_adam_early_stop_state(
            step=step,
            loss_total=float(metrics["loss_total"]),
            state=early_stop_state,
        ):
            print(
                (
                    f"[train][{stage_label}] early_stop step={step}/{adam_iters} "
                    f"best_step={early_stop_state['best_step']} "
                    f"best_loss={float(early_stop_state['best_loss']):.6f} "
                    f"warmup={early_stop_state['warmup']} "
                    f"patience={early_stop_state['patience']} "
                    f"min_delta={float(early_stop_state['min_delta']):.6g}"
                ),
                flush=True,
            )
            break
    return history, early_stop_state, x_coll, adaptive_state, resample_state


def _run_lbfgs_stage(
    *,
    model: torch.nn.Module,
    physics: RadTrans3D_ThermalSingleBandPhysics,
    x_coll: torch.Tensor,
    x_b: torch.Tensor,
    y_b: torch.Tensor,
    runtime: dict[str, object],
    training_started_at: float,
    boundary_monitor_sample_count: int,
    boundary_monitor_seed_base: int,
    stage_label: str = "lbfgs",
) -> tuple[list[dict[str, float]], dict[str, object]]:
    """Run the L-BFGS stage with the fully restored residual weight."""
    history: list[dict[str, float]] = []
    lbfgs_max_iter = int(runtime["lbfgs_max_iter"])
    if lbfgs_max_iter <= 0:
        return history, _build_lbfgs_boundary_relax_state(
            runtime=runtime,
            initial_lambda_bc=0.0,
        )

    weighting = runtime["residual_weighting"]
    lambda_bc_lbfgs = _resolved_stage_value(
        weighting.get("lambda_bc_lbfgs"),
        weighting["lambda_bc"],
    )
    lambda_bound_lbfgs = _resolved_stage_value(
        weighting.get("lambda_bound_lbfgs"),
        weighting.get("lambda_bound", 0.0),
    )
    bc_weight_mode = str(weighting.get("bc_weight_mode", "uniform"))
    bc_near_tangent_threshold = weighting.get("bc_near_tangent_threshold")
    bc_near_tangent_factor = weighting.get("bc_near_tangent_factor")
    bc_relax_state = _build_lbfgs_boundary_relax_state(
        runtime=runtime,
        initial_lambda_bc=lambda_bc_lbfgs,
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
            runtime=runtime,
            lambda_bc=float(bc_relax_state["current_lambda_bc"]),
            lambda_rte=float(weighting["lambda_rte_lbfgs"]),
            lambda_bound=lambda_bound_lbfgs,
            residual_chunk_size=int(runtime["residual_chunk_size"]),
            bc_weight_mode=bc_weight_mode,
            bc_near_tangent_threshold=bc_near_tangent_threshold,
            bc_near_tangent_factor=bc_near_tangent_factor,
        )
        iteration_counter["count"] += 1
        metrics["stage"] = stage_label
        metrics["step"] = iteration_counter["count"]
        history.append(metrics)
        current_step = iteration_counter["count"]
        if (
            current_step == 1
            or current_step == lbfgs_max_iter
            or current_step % print_interval == 0
        ):
            _print_training_progress(
                stage=stage_label,
                step=current_step,
                total_steps=lbfgs_max_iter,
                metrics=metrics,
                stage_started_at=stage_started_at,
                training_started_at=training_started_at,
            )
        relax_interval = int(bc_relax_state.get("monitor_interval", 0))
        if (
            bool(bc_relax_state.get("enabled", False))
            and relax_interval > 0
            and current_step % relax_interval == 0
        ):
            boundary_snapshot = _compute_boundary_monitor_snapshot(
                model=model,
                physics=physics,
                n_boundary_samples=int(boundary_monitor_sample_count),
                sampling_seed=int(boundary_monitor_seed_base) + current_step,
            )
            if _update_lbfgs_boundary_relax_state(
                step=current_step,
                boundary_snapshot=boundary_snapshot,
                state=bc_relax_state,
            ):
                print(
                    (
                        f"[train][{stage_label}] boundary_relax step={current_step}/{lbfgs_max_iter} "
                        f"rmse={float(boundary_snapshot['overall']['rmse']):.6f} "
                        f"q95={float(boundary_snapshot['overall']['q95']):.6f} "
                        f"lambda_bc={lambda_bc_lbfgs:.3f}->{float(bc_relax_state['current_lambda_bc']):.3f}"
                    ),
                    flush=True,
                )
        return total_loss

    optimizer.step(closure)
    return history, bc_relax_state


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

    x_coll, _, collocation_sampling_summary = _generate_training_collocation_batch(
        physics=physics,
        runtime=runtime,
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
            output_transform=str(runtime["output_transform"]),
            output_softplus_beta=float(runtime["output_softplus_beta"]),
            output_offset=float(runtime["output_offset"]),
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
    save_json(collocation_sampling_summary, run_dir / "collocation_sampling_summary.json")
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
    adam_early_stop_info: dict[str, object] | None = None
    adaptive_sampling_info: dict[str, object] | None = None
    collocation_resampling_info: dict[str, object] | None = None
    lbfgs_boundary_relax_info: dict[str, object] | None = None
    second_stage_info: dict[str, object] | None = None
    model_after_adam_path: Path | None = None
    model_after_adam_state_path: Path | None = None
    model_after_second_stage_path: Path | None = None
    model_after_second_stage_state_path: Path | None = None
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
                f"output_transform={runtime['output_transform']} "
                f"output_softplus_beta={runtime['output_softplus_beta']} "
                f"second_stage_enabled={runtime['second_stage_enabled']} "
                f"second_stage_output={runtime['second_stage_output_transform']} "
                f"second_stage_adam={runtime['second_stage_adam_iters']} "
                f"second_stage_lbfgs={runtime['second_stage_lbfgs_max_iter']} "
                f"adam_iters={runtime['adam_iters']} lbfgs_max_iter={runtime['lbfgs_max_iter']} "
                f"adam_early_stop_patience={runtime['adam_early_stop_patience']} "
                f"adam_early_stop_warmup={runtime['adam_early_stop_warmup']} "
                f"adam_early_stop_min_delta={runtime['adam_early_stop_min_delta']:.6g} "
                f"lbfgs_boundary_relax_interval={runtime['lbfgs_boundary_relax_monitor_interval']} "
                f"lbfgs_boundary_relax_min_iter={runtime['lbfgs_boundary_relax_min_iter']} "
                f"lbfgs_boundary_relax_rmse={runtime['lbfgs_boundary_relax_rmse_threshold']} "
                f"lbfgs_boundary_relax_q95={runtime['lbfgs_boundary_relax_q95_threshold']} "
                f"lbfgs_boundary_relax_lambda_bc={runtime['lbfgs_boundary_relax_lambda_bc']} "
                f"collocation_mode={runtime['collocation_sampling_mode']} "
                f"shell_fraction={runtime['collocation_boundary_shell_fraction']:.3f} "
                f"shell_thickness={runtime['collocation_boundary_shell_thickness']:.3f} "
                f"collocation_resample_interval={runtime['collocation_resample_interval']} "
                f"collocation_resample_warmup={runtime['collocation_resample_warmup_steps']} "
                f"boundary_mode={runtime['boundary_sampling_mode']} "
                f"oversample={runtime['boundary_sampling_oversample_factor']} "
                f"monitor_interval_adam={runtime['monitor_interval_adam']} "
                f"adaptive_sampling={runtime['adaptive_sampling_enabled']} "
                f"adaptive_fraction={runtime['adaptive_fraction']:.3f} "
                f"adaptive_refresh={runtime['adaptive_refresh_interval']} "
                f"adaptive_candidates={runtime['adaptive_candidate_count']} "
                f"bc_weight_mode={runtime['residual_weighting'].get('bc_weight_mode', 'uniform')} "
                f"bc_weight_threshold={runtime['residual_weighting'].get('bc_near_tangent_threshold')} "
                f"bc_weight_factor={runtime['residual_weighting'].get('bc_near_tangent_factor')}"
            ),
            flush=True,
        )
        print(
            f"[train][setup] boundary_surface_counts={surface_counts} inflow_counts={inflow_counts}",
            flush=True,
        )
        print(
            f"[train][setup] collocation_summary={collocation_sampling_summary}",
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
        short_path_monitor = snapshot.get("short_path_monitor")
        micro_ray_monitor = snapshot.get("micro_ray_monitor")
        short_path_mean_abs = (
            float("nan")
            if short_path_monitor is None
            else float(short_path_monitor["mean_abs_diff"])
        )
        micro_short_path_mean_abs = (
            float("nan")
            if micro_ray_monitor is None
            else float(micro_ray_monitor["per_category"]["short_path"]["mean_abs_diff"])
        )
        micro_near_tangent_mean_abs = (
            float("nan")
            if micro_ray_monitor is None
            else float(micro_ray_monitor["per_category"]["near_tangent_path"]["mean_abs_diff"])
        )
        micro_above_one = (
            float("nan")
            if micro_ray_monitor is None
            else float(micro_ray_monitor["boundedness"]["fraction_above_1"])
        )
        selection_row = {
            "label": label,
            "validation_score": snapshot.get("validation_score"),
            "inflow_boundary_rmse": snapshot["boundary_monitor"]["overall"]["rmse"],
            "inflow_boundary_mean": snapshot["boundary_monitor"]["overall"]["mean"],
            "short_path_mean_abs_diff": short_path_mean_abs,
            "micro_short_path_mean_abs_diff": micro_short_path_mean_abs,
            "micro_near_tangent_mean_abs_diff": micro_near_tangent_mean_abs,
            "reference_mean_relative_l2": (
                None
                if snapshot["reference_validation"] is None
                else snapshot["reference_validation"]["aggregate"]["mean_relative_l2"]
            ),
            "mean_negative_fraction": snapshot["boundedness_monitor"]["aggregate"]["mean_negative_fraction"],
            "mean_above_1_fraction": snapshot["boundedness_monitor"]["aggregate"]["mean_above_1_fraction"],
        }
        checkpoint_selection_rows.append(selection_row)
        random_above_one = (
            float("nan")
            if snapshot["random_validation"] is None
            else snapshot["random_validation"]["boundedness"]["fraction_above_1"]
        )
        validation_score = (
            float("nan")
            if snapshot.get("validation_score") is None
            else float(snapshot["validation_score"])
        )

        print(
            (
                f"[monitor][{label}] score={validation_score:.6f} "
                f"inflow_rmse={snapshot['boundary_monitor']['overall']['rmse']:.6f} "
                f"inflow_mean={snapshot['boundary_monitor']['overall']['mean']:.6f} "
                f"short_path={short_path_mean_abs:.6f} "
                f"micro_above1={micro_above_one:.6f} "
                f"random_above1={random_above_one:.6f} "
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
        (
            adam_history,
            adam_early_stop_info,
            x_coll,
            adaptive_sampling_info,
            collocation_resampling_info,
        ) = _run_adam_stage(
            model=model,
            physics=physics,
            x_coll=x_coll,
            x_b=x_b,
            y_b=y_b,
            runtime=runtime,
            training_started_at=training_started_at,
            monitor_callback=_record_monitor,
            monitor_seed_base=int(runtime["seed"]) + 2000,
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
        lbfgs_history, lbfgs_boundary_relax_info = _run_lbfgs_stage(
            model=model,
            physics=physics,
            x_coll=x_coll,
            x_b=x_b,
            y_b=y_b,
            runtime=runtime,
            training_started_at=training_started_at,
            boundary_monitor_sample_count=monitor_sample_count,
            boundary_monitor_seed_base=int(runtime["seed"]) + 3000,
        )
        history.extend(lbfgs_history)
        if history:
            _record_monitor("after_lbfgs", int(runtime["seed"]) + 1002)

        if bool(runtime["second_stage_enabled"]) and history:
            second_stage_runtime = _build_second_stage_runtime(runtime)
            transform_change = _set_model_output_transform(
                model,
                output_transform=str(second_stage_runtime["output_transform"]),
                output_softplus_beta=float(
                    second_stage_runtime["output_softplus_beta"]
                ),
                output_offset=float(second_stage_runtime["output_offset"]),
            )
            second_stage_info = {
                "enabled": True,
                "stage": "output_constraint_correction",
                "transform_change": transform_change,
                "runtime": {
                    "output_transform": second_stage_runtime["output_transform"],
                    "output_softplus_beta": second_stage_runtime[
                        "output_softplus_beta"
                    ],
                    "output_offset": second_stage_runtime["output_offset"],
                    "adam_iters": int(second_stage_runtime["adam_iters"]),
                    "adam_lr": float(second_stage_runtime["adam_lr"]),
                    "lbfgs_max_iter": int(
                        second_stage_runtime["lbfgs_max_iter"]
                    ),
                    "lbfgs_lr": float(second_stage_runtime["lbfgs_lr"]),
                    "boundedness_penalty_mode": second_stage_runtime[
                        "residual_weighting"
                    ].get("boundedness_penalty_mode"),
                    "notes": list(runtime.get("second_stage_notes", [])),
                },
                "history_start_index": len(history),
            }
            print(
                (
                    "[train][stage2] switch_output "
                    f"{transform_change['before']['output_transform']}->"
                    f"{transform_change['after']['output_transform']} "
                    f"beta={transform_change['after']['output_softplus_beta']:.3f} "
                    f"adam_iters={second_stage_runtime['adam_iters']} "
                    f"lbfgs_max_iter={second_stage_runtime['lbfgs_max_iter']} "
                    f"boundedness_mode="
                    f"{second_stage_runtime['residual_weighting'].get('boundedness_penalty_mode')}"
                ),
                flush=True,
            )
            before_stage2_snapshot = _record_monitor(
                "before_stage2_softplus",
                int(runtime["seed"]) + 1004,
            )
            second_stage_info["before_stage2_validation_score"] = (
                before_stage2_snapshot.get("validation_score")
            )

            if int(second_stage_runtime["adam_iters"]) > 0:
                (
                    stage2_adam_history,
                    stage2_adam_early_stop_info,
                    x_coll,
                    stage2_adaptive_sampling_info,
                    stage2_collocation_resampling_info,
                ) = _run_adam_stage(
                    model=model,
                    physics=physics,
                    x_coll=x_coll,
                    x_b=x_b,
                    y_b=y_b,
                    runtime=second_stage_runtime,
                    training_started_at=training_started_at,
                    monitor_callback=_record_monitor,
                    monitor_seed_base=int(runtime["seed"]) + 4000,
                    stage_label="stage2_adam",
                )
                history.extend(stage2_adam_history)
                second_stage_info["adam_early_stop"] = stage2_adam_early_stop_info
                second_stage_info["adaptive_sampling"] = stage2_adaptive_sampling_info
                second_stage_info["collocation_resampling"] = (
                    stage2_collocation_resampling_info
                )
                if stage2_adam_history:
                    _record_monitor(
                        "after_stage2_softplus_adam",
                        int(runtime["seed"]) + 1005,
                    )
            else:
                second_stage_info["adam_early_stop"] = None
                second_stage_info["adaptive_sampling"] = None
                second_stage_info["collocation_resampling"] = None

            stage2_lbfgs_history, stage2_lbfgs_boundary_relax_info = (
                _run_lbfgs_stage(
                    model=model,
                    physics=physics,
                    x_coll=x_coll,
                    x_b=x_b,
                    y_b=y_b,
                    runtime=second_stage_runtime,
                    training_started_at=training_started_at,
                    boundary_monitor_sample_count=monitor_sample_count,
                    boundary_monitor_seed_base=int(runtime["seed"]) + 5000,
                    stage_label="stage2_lbfgs",
                )
            )
            history.extend(stage2_lbfgs_history)
            second_stage_info["lbfgs_boundary_relaxation"] = (
                stage2_lbfgs_boundary_relax_info
            )
            second_stage_info["history_end_index"] = len(history)
            second_stage_info["completed_steps"] = (
                len(history) - int(second_stage_info["history_start_index"])
            )
            after_stage2_snapshot = _record_monitor(
                "after_stage2_softplus",
                int(runtime["seed"]) + 1006,
            )
            second_stage_info["after_stage2_validation_score"] = (
                after_stage2_snapshot.get("validation_score")
            )
            if bool(runtime["save_stage_checkpoints"]):
                model_after_second_stage_path = _save_model_artifact(
                    model,
                    run_dir / "model_after_second_stage.pt",
                )
                model_after_second_stage_state_path = _save_state_dict(
                    model,
                    run_dir / "model_after_second_stage_state_dict.pt",
                )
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
    if adaptive_sampling_info is not None:
        save_json(adaptive_sampling_info, run_dir / "adaptive_sampling_history.json")
    if collocation_resampling_info is not None:
        save_json(
            collocation_resampling_info,
            run_dir / "collocation_resampling_history.json",
        )
    if second_stage_info is not None:
        save_json(second_stage_info, run_dir / "second_stage_correction.json")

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
        "torch_backend": runtime.get("torch_backend", {}),
        "radiance_mode": runtime["radiance_mode"],
        "output_transform": runtime["output_transform"],
        "output_softplus_beta": runtime["output_softplus_beta"],
        "output_offset": runtime["output_offset"],
        "residual_weighting": runtime["residual_weighting"],
        "loss_scaling_controls": runtime["loss_scaling_controls"],
        "physics_model": physics.describe()["physics_model"],
        "n_coll": int(runtime["n_coll"]),
        "n_boundary": int(runtime["n_boundary"]),
        "training_seconds": training_seconds,
        "history_length": len(history),
        "last_metrics": last_metrics,
        "adam_early_stop": adam_early_stop_info,
        "adaptive_sampling": adaptive_sampling_info,
        "collocation_resampling": collocation_resampling_info,
        "lbfgs_boundary_relaxation": lbfgs_boundary_relax_info,
        "second_stage_correction": second_stage_info,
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
            "model_after_second_stage": (
                None
                if model_after_second_stage_path is None
                else model_after_second_stage_path.name
            ),
            "model_after_second_stage_state_dict": (
                None
                if model_after_second_stage_state_path is None
                else model_after_second_stage_state_path.name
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
        "model_after_second_stage": (
            None
            if model_after_second_stage_path is None
            else model_after_second_stage_path.name
        ),
        "model_after_second_stage_state_dict": (
            None
            if model_after_second_stage_state_path is None
            else model_after_second_stage_state_path.name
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
        "adaptive_sampling_history": (
            "adaptive_sampling_history.json"
            if adaptive_sampling_info is not None
            else None
        ),
        "collocation_resampling_history": (
            "collocation_resampling_history.json"
            if collocation_resampling_info is not None
            else None
        ),
        "second_stage_correction": (
            "second_stage_correction.json" if second_stage_info is not None else None
        ),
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
        "--hidden-layers",
        type=int,
        default=None,
        help=(
            "Optional hidden-layer count override for architecture sweeps. "
            "Leave unset to use the selected quality preset."
        ),
    )
    parser.add_argument(
        "--neurons",
        type=int,
        default=None,
        help=(
            "Optional neurons-per-hidden-layer override for architecture sweeps. "
            "Leave unset to use the selected quality preset."
        ),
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
        "--adam-early-stop-patience",
        type=int,
        default=None,
        help=(
            "Optional Adam plateau early-stop patience override. "
            "Use 0 to disable Adam early stopping."
        ),
    )
    parser.add_argument(
        "--adam-early-stop-warmup",
        type=int,
        default=None,
        help="Optional Adam early-stop warmup step-count override.",
    )
    parser.add_argument(
        "--adam-early-stop-min-delta",
        type=float,
        default=None,
        help=(
            "Optional relative improvement threshold for Adam plateau early stop. "
            "For example 5e-4 requires about 0.05%% improvement in best loss to reset patience."
        ),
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
        "--collocation-resample-interval",
        type=int,
        default=None,
        help=(
            "Optional Adam-stage interval for rebuilding the interior collocation "
            "batch from the configured Sobol sampling policy. Use 0 or omit to keep "
            "the original fixed-collocation behavior. L-BFGS always uses the final "
            "Adam collocation batch."
        ),
    )
    parser.add_argument(
        "--collocation-resample-warmup-steps",
        type=int,
        default=None,
        help=(
            "Optional number of Adam steps to complete before dynamic collocation "
            "resampling may start."
        ),
    )
    parser.add_argument(
        "--matmul-precision",
        default=None,
        choices=("highest", "high", "medium"),
        help=(
            "Optional torch float32 matmul precision setting. "
            "Use high on RTX 4090-class GPUs to enable TF32 acceleration for large linear layers."
        ),
    )
    parser.add_argument(
        "--output-transform",
        default=None,
        choices=("identity", "linear", "none", "softplus", "nonnegative_softplus", "square", "squared"),
        help=(
            "Optional model-output transform override. "
            "Use softplus/nonnegative_softplus to enforce nonnegative radiance."
        ),
    )
    parser.add_argument(
        "--output-softplus-beta",
        type=float,
        default=None,
        help="Optional beta parameter for the softplus output transform.",
    )
    parser.add_argument(
        "--output-offset",
        type=float,
        default=None,
        help="Optional additive offset after the output transform.",
    )
    second_stage_group = parser.add_mutually_exclusive_group()
    second_stage_group.add_argument(
        "--enable-second-stage",
        action="store_true",
        help=(
            "Enable the optional second-stage output-constraint correction even "
            "when the selected preset disables it."
        ),
    )
    second_stage_group.add_argument(
        "--disable-second-stage",
        action="store_true",
        help=(
            "Disable the optional second-stage output-constraint correction even "
            "when the selected preset enables it."
        ),
    )
    parser.add_argument(
        "--second-stage-output-transform",
        default=None,
        choices=("identity", "linear", "none", "softplus", "nonnegative_softplus", "square", "squared"),
        help=(
            "Output transform used after the primary Adam/L-BFGS training stages "
            "when second-stage correction is enabled."
        ),
    )
    parser.add_argument(
        "--second-stage-output-softplus-beta",
        type=float,
        default=None,
        help="Softplus beta used only by the optional second-stage correction.",
    )
    parser.add_argument(
        "--second-stage-output-offset",
        type=float,
        default=None,
        help="Output offset used only by the optional second-stage correction.",
    )
    parser.add_argument(
        "--second-stage-adam-iters",
        type=int,
        default=None,
        help="Adam iterations for the optional second-stage correction.",
    )
    parser.add_argument(
        "--second-stage-adam-lr",
        type=float,
        default=None,
        help="Adam learning rate for the optional second-stage correction.",
    )
    parser.add_argument(
        "--second-stage-lbfgs-max-iter",
        type=int,
        default=None,
        help="L-BFGS iterations for the optional second-stage correction.",
    )
    parser.add_argument(
        "--second-stage-lbfgs-lr",
        type=float,
        default=None,
        help="L-BFGS learning rate for the optional second-stage correction.",
    )
    parser.add_argument(
        "--second-stage-boundedness-penalty-mode",
        default=None,
        choices=("negative_and_above_one", "negative_only"),
        help=(
            "Boundedness-penalty mode used only during the optional second-stage "
            "correction. For softplus this mainly controls whether above-one "
            "overshoot remains penalized."
        ),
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
        "--boundedness-penalty-mode",
        default=None,
        choices=("negative_and_above_one", "negative_only"),
        help=(
            "Optional boundedness-penalty mode. negative_only is useful for "
            "identity-output experiments that should discourage negative "
            "radiance without adding an upper-bound penalty."
        ),
    )
    parser.add_argument(
        "--quadrature-weight-mode",
        default=None,
        choices=("sample_mean", "standard_pinn_integral"),
        help=(
            "Optional loss quadrature mode. sample_mean keeps the legacy plain "
            "sample averages; standard_pinn_integral applies PINN-style "
            "quadrature weights to BC/RTE residuals."
        ),
    )
    parser.add_argument(
        "--quadrature-solid-angle",
        action="store_true",
        help="Enable sin(theta) angular-measure weights for standard PINN integral losses.",
    )
    parser.add_argument(
        "--disable-quadrature-solid-angle",
        action="store_true",
        help="Disable sin(theta) angular-measure weights even if the selected preset enables them.",
    )
    parser.add_argument(
        "--quadrature-center-density-correction",
        action="store_true",
        help="Enable importance correction for center-enriched collocation batches.",
    )
    parser.add_argument(
        "--disable-quadrature-center-density-correction",
        action="store_true",
        help="Disable center-density correction even if the selected preset enables it.",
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
    parser.add_argument(
        "--disable-adaptive-sampling",
        action="store_true",
        help=(
            "Disable residual-adaptive collocation even when the selected quality "
            "preset enables it. This gives a precise baseline rollback switch."
        ),
    )
    parser.add_argument(
        "--adaptive-warmup-steps",
        type=int,
        default=None,
        help="Optional Adam warmup steps before residual-adaptive refresh starts.",
    )
    parser.add_argument(
        "--adaptive-refresh-interval",
        type=int,
        default=None,
        help="Optional Adam step interval between adaptive collocation refreshes.",
    )
    parser.add_argument(
        "--adaptive-candidate-count",
        type=int,
        default=None,
        help="Optional number of Sobol candidate points scored per adaptive refresh.",
    )
    parser.add_argument(
        "--adaptive-fraction",
        type=float,
        default=None,
        help="Optional fraction of collocation points replaced by adaptive points.",
    )
    parser.add_argument(
        "--adaptive-topk-fraction",
        type=float,
        default=None,
        help="Optional share of adaptive points selected by strict top-k residual.",
    )
    parser.add_argument(
        "--adaptive-score-chunk-size",
        type=int,
        default=None,
        help="Optional chunk size used only while scoring adaptive candidates.",
    )
    return parser


def main() -> int:
    """CLI entry point for Stage 1B.2 forward scaffolding."""
    parser = build_parser()
    args = parser.parse_args()
    if args.dry_run:
        args.execute_training = False
    args.torch_backend_config = _configure_torch_backend(
        getattr(args, "matmul_precision", None)
    )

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
