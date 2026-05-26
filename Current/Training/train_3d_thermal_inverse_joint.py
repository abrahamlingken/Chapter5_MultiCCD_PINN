"""Train a joint inverse PINN for Chapter 5 thermal radiative-transfer data."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]


class _InverseLbfgsEarlyStop(RuntimeError):
    """Internal control-flow exception used to stop L-BFGS on plateau."""

try:
    from Current.Configs.inverse_quality import (  # noqa: E402
        get_joint_inverse_quality_preset,
        list_joint_inverse_quality_preset_names,
    )
    from Current.Configs.thermal_cases import get_thermal_case  # noqa: E402
    from Current.EquationModels.RadTrans3D_ThermalInverseJoint import (  # noqa: E402
        RadTrans3D_ThermalInverseJointPhysics,
    )
    from Current.Models.joint_inverse_fields import JointInverseFields  # noqa: E402
    from Current.Training.formal_forward_helpers import (  # noqa: E402
        sample_surface_sdotn_balanced_boundary_batch,
    )
    from Current.Training.inverse_joint_helpers import (  # noqa: E402
        build_forward_physics_for_inverse,
        compute_joint_inverse_losses_and_backward,
        evaluate_joint_inverse_reconstruction,
        json_ready_reconstruction_summary,
        sample_measurement_batch,
        sample_inverse_collocation_batch,
    )
    from Current.Utils.inverse_measurement_io import (  # noqa: E402
        load_inverse_measurement_bundle,
    )
    from Current.Utils.io_formats import save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_results_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Configs.inverse_quality import (  # noqa: E402
        get_joint_inverse_quality_preset,
        list_joint_inverse_quality_preset_names,
    )
    from Current.Configs.thermal_cases import get_thermal_case  # noqa: E402
    from Current.EquationModels.RadTrans3D_ThermalInverseJoint import (  # noqa: E402
        RadTrans3D_ThermalInverseJointPhysics,
    )
    from Current.Models.joint_inverse_fields import JointInverseFields  # noqa: E402
    from Current.Training.formal_forward_helpers import (  # noqa: E402
        sample_surface_sdotn_balanced_boundary_batch,
    )
    from Current.Training.inverse_joint_helpers import (  # noqa: E402
        build_forward_physics_for_inverse,
        compute_joint_inverse_losses_and_backward,
        evaluate_joint_inverse_reconstruction,
        json_ready_reconstruction_summary,
        sample_measurement_batch,
        sample_inverse_collocation_batch,
    )
    from Current.Utils.inverse_measurement_io import (  # noqa: E402
        load_inverse_measurement_bundle,
    )
    from Current.Utils.io_formats import save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_results_dir  # noqa: E402


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train a dual-network joint inverse PINN that reconstructs detector-fitting "
            "directional intensity I(x,s) and a continuous blackbody-radiance field I_b(x)."
        )
    )
    parser.add_argument("--case", default="TH_A_PureAbsorption")
    parser.add_argument(
        "--quality",
        default="joint_baseline",
        choices=list_joint_inverse_quality_preset_names(),
    )
    parser.add_argument("--detector-preset", default=None)
    parser.add_argument("--reference-name", default=None)
    parser.add_argument("--noise-level", type=float, default=0.0)
    parser.add_argument(
        "--noise-model",
        choices=(
            "relative_gaussian",
            "gao_multiplicative",
            "iid_multiplicative_gaussian",
            "single_camera_gain",
            "multi_camera_gain",
            "all_camera_gain",
        ),
        default="relative_gaussian",
        help=(
            "Measurement-noise convention. 'relative_gaussian' preserves the "
            "legacy I*(1+N(0, noise_level)) behavior. 'gao_multiplicative' "
            "uses I*(1+mu*sigma/2.576) and accepts noise-level as percent "
            "when the value is greater than 1. 'iid_multiplicative_gaussian' "
            "uses independent zero-mean I*(1+N(0,sigma)) ray noise and accepts "
            "noise-level as percent when the value is greater than 1. "
            "'single_camera_gain' applies "
            "a deterministic gain factor to one zero-based camera_id only. "
            "'multi_camera_gain' samples one Gao-scaled gain per camera_id. "
            "'all_camera_gain' applies one deterministic gain to all rays."
        ),
    )
    parser.add_argument("--noise-seed", type=int, default=123)
    parser.add_argument(
        "--single-camera-gain-camera-index",
        type=int,
        default=0,
        help=(
            "Zero-based ray-table camera_id to perturb when "
            "--noise-model single_camera_gain is used. With --noise-level 20, "
            "all rays from this camera are multiplied by 1.20."
        ),
    )
    parser.add_argument("--results-root", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--seed-index", type=int, default=0)
    parser.add_argument("--intensity-hidden-layers", type=int, default=None)
    parser.add_argument("--intensity-neurons", type=int, default=None)
    parser.add_argument("--ib-representation", choices=("grid", "mlp"), default=None)
    parser.add_argument("--ib-grid-shape", type=int, nargs=3, default=None)
    parser.add_argument("--ib-hidden-layers", type=int, default=None)
    parser.add_argument("--ib-neurons", type=int, default=None)
    parser.add_argument("--n-coll", type=int, default=None)
    parser.add_argument("--n-boundary", type=int, default=None)
    parser.add_argument("--measurement-batch-size", type=int, default=None)
    parser.add_argument(
        "--inverse-residual-chunk-size",
        type=int,
        default=None,
        help=(
            "Optional PDE residual chunk size for inverse training. "
            "Use this to split scattering residual backward passes and reduce CUDA memory."
        ),
    )
    parser.add_argument(
        "--scattering-eval-chunk-size",
        type=int,
        default=None,
        help=(
            "Optional network-evaluation chunk size inside the angular scattering integral. "
            "This is separate from the PDE residual chunk size."
        ),
    )
    parser.add_argument(
        "--collocation-sampling-mode",
        default=None,
        choices=(
            "uniform_center",
            "uniform_sobol",
            "uniform_center_mixed",
            "uniform_center_boundary_shell",
        ),
    )
    parser.add_argument("--collocation-resample-interval", type=int, default=None)
    parser.add_argument("--boundary-resample-interval", type=int, default=None)
    parser.add_argument(
        "--quadrature-weight-mode",
        default=None,
        choices=("sample_mean", "standard_pinn_integral"),
    )
    parser.add_argument("--quadrature-solid-angle", action="store_true")
    parser.add_argument("--disable-quadrature-solid-angle", action="store_true")
    parser.add_argument("--lambda-measurement", type=float, default=None)
    parser.add_argument("--lambda-pde", type=float, default=None)
    parser.add_argument("--lambda-bc", type=float, default=None)
    parser.add_argument("--lambda-i-negative", type=float, default=None)
    parser.add_argument("--adam-iters", type=int, default=None)
    parser.add_argument("--adam-early-stop-patience", type=int, default=None)
    parser.add_argument("--adam-early-stop-warmup", type=int, default=None)
    parser.add_argument("--adam-early-stop-min-delta", type=float, default=None)
    parser.add_argument("--lbfgs-max-iter", type=int, default=None)
    parser.add_argument("--lbfgs-early-stop-patience", type=int, default=None)
    parser.add_argument("--lbfgs-early-stop-warmup", type=int, default=None)
    parser.add_argument("--lbfgs-early-stop-min-delta", type=float, default=None)
    parser.add_argument("--monitor-eval-interval-adam", type=int, default=0)
    parser.add_argument("--monitor-eval-interval-lbfgs", type=int, default=0)
    parser.add_argument("--monitor-eval-grid-shape", type=int, nargs=3, default=None)
    parser.add_argument("--execute-training", action="store_true")
    return parser


def _run_dir(results_root: Path, case_name: str, run_name: str, seed_index: int) -> Path:
    return ensure_dir(results_root / case_name / run_name / f"seed_{seed_index:03d}")


def _save_models(run_dir: Path, models: JointInverseFields) -> None:
    torch.save(models.intensity_model.state_dict(), run_dir / "intensity_model_state_dict.pt")
    torch.save(models.ib_model.state_dict(), run_dir / "ib_model_state_dict.pt")


def _update_loss_plateau_state(
    *,
    step: int,
    loss_total: float,
    state: dict[str, object],
) -> bool:
    """Track stage loss-plateau state and report whether early stop should trigger."""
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

def train_joint_inverse(args: argparse.Namespace) -> dict[str, object]:
    preset = get_joint_inverse_quality_preset(str(args.quality))
    case_config = get_thermal_case(str(args.case))
    detector_preset = str(args.detector_preset or preset.detector_preset)
    reference_name = str(args.reference_name or preset.reference_name)
    ib_representation = str(
        preset.ib_representation
        if getattr(args, "ib_representation", None) is None
        else args.ib_representation
    )
    ib_grid_shape = (
        tuple(int(v) for v in args.ib_grid_shape)
        if getattr(args, "ib_grid_shape", None) is not None
        else (
            tuple(int(v) for v in preset.ib_grid_shape)
            if preset.ib_grid_shape is not None
            else None
        )
    )
    if ib_representation == "mlp":
        ib_grid_shape = None
    ib_hidden_layers = int(
        preset.ib_hidden_layers
        if getattr(args, "ib_hidden_layers", None) is None
        else args.ib_hidden_layers
    )
    ib_neurons = int(
        preset.ib_neurons
        if getattr(args, "ib_neurons", None) is None
        else args.ib_neurons
    )
    intensity_hidden_layers = int(
        preset.intensity_hidden_layers
        if getattr(args, "intensity_hidden_layers", None) is None
        else args.intensity_hidden_layers
    )
    intensity_neurons = int(
        preset.intensity_neurons
        if getattr(args, "intensity_neurons", None) is None
        else args.intensity_neurons
    )
    n_coll = int(args.n_coll or preset.n_coll)
    n_boundary = int(args.n_boundary or preset.n_boundary)
    measurement_batch_size = int(
        preset.measurement_batch_size
        if getattr(args, "measurement_batch_size", None) is None
        else args.measurement_batch_size
    )
    inverse_residual_chunk_size = int(
        0
        if getattr(args, "inverse_residual_chunk_size", None) is None
        else args.inverse_residual_chunk_size
    )
    scattering_eval_chunk_size = (
        None
        if getattr(args, "scattering_eval_chunk_size", None) is None
        else int(args.scattering_eval_chunk_size)
    )
    if inverse_residual_chunk_size < 0:
        raise ValueError("--inverse-residual-chunk-size must be nonnegative.")
    if scattering_eval_chunk_size is not None and scattering_eval_chunk_size <= 0:
        scattering_eval_chunk_size = None
    collocation_sampling_mode = str(
        getattr(args, "collocation_sampling_mode", None) or preset.collocation_sampling_mode
    )
    collocation_resample_interval = int(
        preset.collocation_resample_interval
        if getattr(args, "collocation_resample_interval", None) is None
        else args.collocation_resample_interval
    )
    boundary_resample_interval = int(
        preset.boundary_resample_interval
        if getattr(args, "boundary_resample_interval", None) is None
        else args.boundary_resample_interval
    )
    quadrature_weight_mode = str(
        getattr(args, "quadrature_weight_mode", None) or preset.quadrature_weight_mode
    )
    quadrature_use_solid_angle = bool(preset.quadrature_use_solid_angle_measure)
    if bool(getattr(args, "quadrature_solid_angle", False)):
        quadrature_use_solid_angle = True
    if bool(getattr(args, "disable_quadrature_solid_angle", False)):
        quadrature_use_solid_angle = False
    adam_iters = int(
        preset.optimizer.adam_iters
        if getattr(args, "adam_iters", None) is None
        else args.adam_iters
    )
    lbfgs_max_iter = int(
        preset.optimizer.lbfgs_max_iter
        if getattr(args, "lbfgs_max_iter", None) is None
        else args.lbfgs_max_iter
    )
    adam_early_stop_patience_arg = getattr(args, "adam_early_stop_patience", None)
    adam_early_stop_warmup_arg = getattr(args, "adam_early_stop_warmup", None)
    adam_early_stop_min_delta_arg = getattr(args, "adam_early_stop_min_delta", None)
    lbfgs_early_stop_patience_arg = getattr(args, "lbfgs_early_stop_patience", None)
    lbfgs_early_stop_warmup_arg = getattr(args, "lbfgs_early_stop_warmup", None)
    lbfgs_early_stop_min_delta_arg = getattr(args, "lbfgs_early_stop_min_delta", None)
    adam_early_stop_patience = int(
        preset.optimizer.adam_early_stop_patience
        if adam_early_stop_patience_arg is None
        else adam_early_stop_patience_arg
    )
    adam_early_stop_warmup = int(
        preset.optimizer.adam_early_stop_warmup
        if adam_early_stop_warmup_arg is None
        else adam_early_stop_warmup_arg
    )
    adam_early_stop_min_delta = float(
        preset.optimizer.adam_early_stop_min_delta
        if adam_early_stop_min_delta_arg is None
        else adam_early_stop_min_delta_arg
    )
    lbfgs_early_stop_patience = int(
        preset.optimizer.lbfgs_early_stop_patience
        if lbfgs_early_stop_patience_arg is None
        else lbfgs_early_stop_patience_arg
    )
    lbfgs_early_stop_warmup = int(
        preset.optimizer.lbfgs_early_stop_warmup
        if lbfgs_early_stop_warmup_arg is None
        else lbfgs_early_stop_warmup_arg
    )
    lbfgs_early_stop_min_delta = float(
        preset.optimizer.lbfgs_early_stop_min_delta
        if lbfgs_early_stop_min_delta_arg is None
        else lbfgs_early_stop_min_delta_arg
    )
    loss_weights = preset.loss_weights
    loss_override_names = (
        ("lambda_measurement", "lambda_measurement"),
        ("lambda_pde", "lambda_pde"),
        ("lambda_bc", "lambda_bc"),
        ("lambda_i_negative", "lambda_i_negative"),
    )
    loss_overrides = {
        field_name: float(getattr(args, arg_name))
        for arg_name, field_name in loss_override_names
        if getattr(args, arg_name, None) is not None
    }
    if loss_overrides:
        loss_weights = replace(loss_weights, **loss_overrides)
    run_name = str(args.run_name or f"{preset.name}_{detector_preset.lower()}")
    results_root = (
        Path(args.results_root)
        if args.results_root is not None
        else get_results_dir() / "Chapter5_Inverse_Joint"
    )
    run_dir = _run_dir(results_root, case_config.name, run_name, int(args.seed_index))
    seed = int(preset.measurement_seed + int(args.seed_index))
    _set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    measurement_bundle = load_inverse_measurement_bundle(
        case_name=case_config.name,
        preset_name=detector_preset,
        reference_name=reference_name,
        noise_level=float(args.noise_level),
        noise_seed=int(args.noise_seed),
        noise_model=str(args.noise_model),
        single_camera_gain_camera_index=int(args.single_camera_gain_camera_index),
    )
    forward_physics = build_forward_physics_for_inverse(
        case_config=case_config,
        wavelength_nm=float(case_config.wavelength_nm),
        n_theta=int(preset.n_theta),
        n_phi=int(preset.n_phi),
        radiance_mode=str(preset.radiance_mode),
        reference_temperature_k=float(preset.reference_temperature_k),
        device=device,
    )
    if scattering_eval_chunk_size is not None and scattering_eval_chunk_size > 0:
        forward_physics.scattering_eval_chunk_size = int(scattering_eval_chunk_size)
    inverse_physics = RadTrans3D_ThermalInverseJointPhysics(forward_physics)
    models = JointInverseFields(
        intensity_hidden_layers=intensity_hidden_layers,
        intensity_neurons=intensity_neurons,
        ib_hidden_layers=ib_hidden_layers,
        ib_neurons=ib_neurons,
        ib_representation=ib_representation,
        ib_grid_shape=ib_grid_shape,
        activation=str(preset.activation),
    ).to(device)
    models.initialize()

    effective_quality_preset = preset.to_dict()
    effective_quality_preset["detector_preset"] = detector_preset
    effective_quality_preset["reference_name"] = reference_name
    effective_quality_preset["ib_representation"] = ib_representation
    effective_quality_preset["ib_grid_shape"] = list(ib_grid_shape) if ib_grid_shape is not None else None
    effective_quality_preset["ib_hidden_layers"] = ib_hidden_layers
    effective_quality_preset["ib_neurons"] = ib_neurons
    effective_quality_preset["intensity_hidden_layers"] = intensity_hidden_layers
    effective_quality_preset["intensity_neurons"] = intensity_neurons
    effective_quality_preset["n_coll"] = n_coll
    effective_quality_preset["n_boundary"] = n_boundary
    effective_quality_preset["measurement_batch_size"] = measurement_batch_size
    effective_quality_preset["inverse_residual_chunk_size"] = inverse_residual_chunk_size
    effective_quality_preset["scattering_eval_chunk_size"] = scattering_eval_chunk_size
    effective_quality_preset["optimizer"]["adam_iters"] = adam_iters
    effective_quality_preset["optimizer"]["lbfgs_max_iter"] = lbfgs_max_iter
    effective_quality_preset["optimizer"]["adam_early_stop_patience"] = adam_early_stop_patience
    effective_quality_preset["optimizer"]["adam_early_stop_warmup"] = adam_early_stop_warmup
    effective_quality_preset["optimizer"]["adam_early_stop_min_delta"] = adam_early_stop_min_delta
    effective_quality_preset["optimizer"]["lbfgs_early_stop_patience"] = lbfgs_early_stop_patience
    effective_quality_preset["optimizer"]["lbfgs_early_stop_warmup"] = lbfgs_early_stop_warmup
    effective_quality_preset["optimizer"]["lbfgs_early_stop_min_delta"] = lbfgs_early_stop_min_delta
    effective_quality_preset["loss_weights"] = loss_weights.to_dict()
    effective_quality_preset["collocation_sampling_mode"] = collocation_sampling_mode
    effective_quality_preset["collocation_resample_interval"] = collocation_resample_interval
    effective_quality_preset["boundary_resample_interval"] = boundary_resample_interval
    effective_quality_preset["quadrature_weight_mode"] = quadrature_weight_mode
    effective_quality_preset["quadrature_use_solid_angle_measure"] = quadrature_use_solid_angle

    runtime_summary = {
        "case_name": case_config.name,
        "case_config": case_config.to_dict(),
        "quality_name": preset.name,
        "detector_preset": detector_preset,
        "reference_name": reference_name,
        "run_name": run_name,
        "seed": seed,
        "intensity_hidden_layers": intensity_hidden_layers,
        "intensity_neurons": intensity_neurons,
        "ib_representation": ib_representation,
        "ib_grid_shape": list(ib_grid_shape) if ib_grid_shape is not None else None,
        "ib_hidden_layers": ib_hidden_layers,
        "ib_neurons": ib_neurons,
        "n_coll": n_coll,
        "n_boundary": n_boundary,
        "measurement_batch_size": measurement_batch_size,
        "inverse_residual_chunk_size": inverse_residual_chunk_size,
        "scattering_eval_chunk_size": scattering_eval_chunk_size,
        "collocation_sampling_mode": collocation_sampling_mode,
        "collocation_center_fraction": float(preset.collocation_center_fraction),
        "collocation_boundary_shell_fraction": float(preset.collocation_boundary_shell_fraction),
        "collocation_boundary_shell_thickness": float(preset.collocation_boundary_shell_thickness),
        "collocation_sobol_skip": int(preset.collocation_sobol_skip),
        "collocation_resample_interval": collocation_resample_interval,
        "boundary_resample_interval": boundary_resample_interval,
        "quadrature_weight_mode": quadrature_weight_mode,
        "quadrature_use_solid_angle_measure": quadrature_use_solid_angle,
        "loss_weights": loss_weights.to_dict(),
        "adam_iters": adam_iters,
        "lbfgs_max_iter": lbfgs_max_iter,
        "adam_early_stop_patience": adam_early_stop_patience,
        "adam_early_stop_warmup": adam_early_stop_warmup,
        "adam_early_stop_min_delta": adam_early_stop_min_delta,
        "lbfgs_early_stop_patience": lbfgs_early_stop_patience,
        "lbfgs_early_stop_warmup": lbfgs_early_stop_warmup,
        "lbfgs_early_stop_min_delta": lbfgs_early_stop_min_delta,
        "radiance_mode": preset.radiance_mode,
        "reference_temperature_k": float(preset.reference_temperature_k),
        "device": str(device),
        "noise_level": float(args.noise_level),
        "noise_model": str(args.noise_model),
        "noise_seed": int(args.noise_seed),
        "single_camera_gain_camera_index": int(args.single_camera_gain_camera_index),
        "measurement_count": int(measurement_bundle.measurements_used.size),
        "measurement_dir": str(measurement_bundle.measurement_dir),
        "residual_mode": inverse_physics.residual_mode,
        "kappa": float(case_config.kappa_default),
        "sigma_s": float(case_config.sigma_s_default),
        "g": float(case_config.g_default),
        "scattering_enabled": bool(inverse_physics.has_scattering_term),
        "monitor_eval_interval_adam": int(getattr(args, "monitor_eval_interval_adam", 0)),
        "monitor_eval_interval_lbfgs": int(getattr(args, "monitor_eval_interval_lbfgs", 0)),
        "monitor_eval_grid_shape": (
            [int(v) for v in args.monitor_eval_grid_shape]
            if getattr(args, "monitor_eval_grid_shape", None) is not None
            else [int(v) for v in preset.reconstruction_grid_shape]
        ),
        "execute_training": bool(args.execute_training),
    }
    save_json(runtime_summary, run_dir / "inverse_runtime_config.json")
    if not bool(args.execute_training):
        return runtime_summary

    history: list[dict[str, float | int | str]] = []
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(
        list(models.intensity_model.parameters()) + list(models.ib_model.parameters()),
        lr=float(preset.optimizer.adam_lr),
    )
    adam_early_stop_state: dict[str, object] = {
        "enabled": adam_early_stop_patience > 0,
        "warmup": adam_early_stop_warmup,
        "patience": adam_early_stop_patience,
        "min_delta": adam_early_stop_min_delta,
        "best_loss": None,
        "best_step": None,
        "stale_steps": 0,
        "triggered": False,
        "stop_step": None,
        "completed_steps": 0,
    }
    lbfgs_early_stop_state: dict[str, object] | None = None

    def _sample_collocation(sampling_seed: int, sobol_skip: int = 0):
        return sample_inverse_collocation_batch(
            physics=forward_physics,
            n_collocation=int(n_coll),
            sampling_seed=int(sampling_seed),
            sampling_mode=collocation_sampling_mode,
            center_fraction=float(preset.collocation_center_fraction),
            boundary_shell_fraction=float(preset.collocation_boundary_shell_fraction),
            boundary_shell_thickness=float(preset.collocation_boundary_shell_thickness),
            sobol_skip=int(preset.collocation_sobol_skip) + int(sobol_skip),
        )

    def _sample_boundary(sampling_seed: int):
        return sample_surface_sdotn_balanced_boundary_batch(
            physics=forward_physics,
            n_boundary=int(n_boundary),
            sampling_seed=int(sampling_seed),
            sdotn_bin_edges=preset.boundary_sdotn_bin_edges,
            oversample_factor=int(preset.boundary_sampling_oversample_factor),
        )

    fixed_collocation = None
    fixed_collocation_summary = None
    if collocation_resample_interval <= 0:
        fixed_collocation, _, fixed_collocation_summary = _sample_collocation(seed)

    fixed_boundary = None
    fixed_boundary_summary = None
    if boundary_resample_interval <= 0:
        fixed_boundary, _, fixed_boundary_summary = _sample_boundary(seed + 10_000)

    latest_collocation_summary = fixed_collocation_summary
    latest_boundary_summary = fixed_boundary_summary

    start_time = time.time()
    monitor_eval_interval_adam = int(max(0, getattr(args, "monitor_eval_interval_adam", 0)))
    monitor_eval_interval_lbfgs = int(max(0, getattr(args, "monitor_eval_interval_lbfgs", 0)))
    monitor_eval_grid_shape = (
        tuple(int(v) for v in args.monitor_eval_grid_shape)
        if getattr(args, "monitor_eval_grid_shape", None) is not None
        else tuple(int(v) for v in preset.reconstruction_grid_shape)
    )
    reconstruction_monitor_history: list[dict[str, object]] = []

    def _append_reconstruction_monitor(
        *,
        stage: str,
        step: int,
        loss_metrics: dict[str, float | int | str] | None = None,
    ) -> None:
        evaluation_snapshot = evaluate_joint_inverse_reconstruction(
            inverse_physics=inverse_physics,
            intensity_model=models.intensity_model,
            ib_model=models.ib_model,
            measurement_coords_5d=measurement_bundle.query_coords,
            measurement_reference=measurement_bundle.measurements_used,
            grid_shape=monitor_eval_grid_shape,
            radiance_mode=str(preset.radiance_mode),
            wavelength_nm=float(case_config.wavelength_nm),
            reference_temperature_k=float(preset.reference_temperature_k),
            device=device,
        )
        record: dict[str, object] = {
            "stage": str(stage),
            "step": int(step),
            "elapsed_seconds": float(time.time() - start_time),
            "loss_metrics": dict(loss_metrics or {}),
            "evaluation": json_ready_reconstruction_summary(evaluation_snapshot),
        }
        reconstruction_monitor_history.append(record)
        save_json(reconstruction_monitor_history, run_dir / "joint_inverse_reconstruction_monitor.json")

    if monitor_eval_interval_adam > 0 or monitor_eval_interval_lbfgs > 0:
        _append_reconstruction_monitor(stage="initial", step=0)

    for step in range(1, adam_iters + 1):
        if fixed_collocation is not None:
            collocation_coords = fixed_collocation
            collocation_summary = fixed_collocation_summary
        elif step == 1 or (step - 1) % max(1, collocation_resample_interval) == 0:
            collocation_coords, _, collocation_summary = _sample_collocation(
                seed + step,
                sobol_skip=(step - 1) * int(n_coll),
            )
        if fixed_boundary is not None:
            boundary_coords = fixed_boundary
            boundary_summary = fixed_boundary_summary
        elif step == 1 or (step - 1) % max(1, boundary_resample_interval) == 0:
            boundary_coords, _, boundary_summary = _sample_boundary(seed + 10_000 + step)
        latest_collocation_summary = collocation_summary
        latest_boundary_summary = boundary_summary
        measurement_batch = sample_measurement_batch(
            all_coords_5d=measurement_bundle.query_coords,
            all_values=measurement_bundle.measurements_used,
            batch_size=int(measurement_batch_size),
            rng=rng,
            device=device,
        )
        optimizer.zero_grad(set_to_none=True)
        total_loss, metrics = compute_joint_inverse_losses_and_backward(
            inverse_physics=inverse_physics,
            intensity_model=models.intensity_model,
            ib_model=models.ib_model,
            collocation_coords=collocation_coords,
            boundary_coords=boundary_coords,
            measurement_batch=measurement_batch,
            loss_weights=loss_weights,
            quadrature_weight_mode=quadrature_weight_mode,
            quadrature_use_solid_angle_measure=quadrature_use_solid_angle,
            inverse_residual_chunk_size=inverse_residual_chunk_size,
            scattering_eval_chunk_size=scattering_eval_chunk_size,
        )
        optimizer.step()
        metrics.update(
            {
                "stage": "adam",
                "step": int(step),
                "collocation_sobol_skip": int(collocation_summary["sobol_skip"]),
                "boundary_selected_count": int(boundary_summary["selected_count"]),
            }
        )
        history.append(metrics)
        if monitor_eval_interval_adam > 0 and (
            step == 1 or step % monitor_eval_interval_adam == 0
        ):
            _append_reconstruction_monitor(stage="adam", step=step, loss_metrics=metrics)
        adam_early_stop_state["completed_steps"] = int(step)
        if _update_loss_plateau_state(
            step=step,
            loss_total=float(metrics["loss_total"]),
            state=adam_early_stop_state,
        ):
            print(
                (
                    f"[inverse][adam] early_stop step={step}/{adam_iters} "
                    f"best_step={adam_early_stop_state['best_step']} "
                    f"best_loss={float(adam_early_stop_state['best_loss']):.6f} "
                    f"warmup={adam_early_stop_state['warmup']} "
                    f"patience={adam_early_stop_state['patience']} "
                    f"min_delta={float(adam_early_stop_state['min_delta']):.6g}"
                ),
                flush=True,
            )
            break

    if lbfgs_max_iter > 0:
        collocation_coords_lbfgs, _, collocation_summary_lbfgs = _sample_collocation(
            seed + 90_001,
            sobol_skip=int(n_coll),
        )
        boundary_coords_lbfgs, _, boundary_summary_lbfgs = _sample_boundary(seed + 90_002)
        latest_collocation_summary = collocation_summary_lbfgs
        latest_boundary_summary = boundary_summary_lbfgs
        measurement_batch_lbfgs = sample_measurement_batch(
            all_coords_5d=measurement_bundle.query_coords,
            all_values=measurement_bundle.measurements_used,
            batch_size=0,
            rng=rng,
            device=device,
        )
        lbfgs_optimizer = torch.optim.LBFGS(
            list(models.intensity_model.parameters()) + list(models.ib_model.parameters()),
            lr=float(preset.optimizer.lbfgs_lr),
            max_iter=int(lbfgs_max_iter),
            history_size=int(preset.optimizer.lbfgs_history_size),
            tolerance_grad=float(preset.optimizer.lbfgs_tolerance_grad),
            tolerance_change=float(preset.optimizer.lbfgs_tolerance_change),
            line_search_fn="strong_wolfe",
        )
        lbfgs_step = {"count": 0}
        lbfgs_early_stop_state = {
            "enabled": lbfgs_early_stop_patience > 0,
            "warmup": lbfgs_early_stop_warmup,
            "patience": lbfgs_early_stop_patience,
            "min_delta": lbfgs_early_stop_min_delta,
            "best_loss": None,
            "best_step": None,
            "stale_steps": 0,
            "triggered": False,
            "stop_step": None,
            "completed_steps": 0,
        }

        def closure():
            lbfgs_optimizer.zero_grad(set_to_none=True)
            total_loss, metrics = compute_joint_inverse_losses_and_backward(
                inverse_physics=inverse_physics,
                intensity_model=models.intensity_model,
                ib_model=models.ib_model,
                collocation_coords=collocation_coords_lbfgs,
                boundary_coords=boundary_coords_lbfgs,
                measurement_batch=measurement_batch_lbfgs,
                loss_weights=loss_weights,
                quadrature_weight_mode=quadrature_weight_mode,
                quadrature_use_solid_angle_measure=quadrature_use_solid_angle,
                inverse_residual_chunk_size=inverse_residual_chunk_size,
                scattering_eval_chunk_size=scattering_eval_chunk_size,
            )
            lbfgs_step["count"] += 1
            metrics.update(
                {
                    "stage": "lbfgs",
                    "step": int(lbfgs_step["count"]),
                    "collocation_sobol_skip": int(collocation_summary_lbfgs["sobol_skip"]),
                    "boundary_selected_count": int(boundary_summary_lbfgs["selected_count"]),
                }
            )
            history.append(metrics)
            if monitor_eval_interval_lbfgs > 0 and (
                lbfgs_step["count"] == 1
                or lbfgs_step["count"] % monitor_eval_interval_lbfgs == 0
            ):
                _append_reconstruction_monitor(
                    stage="lbfgs",
                    step=int(lbfgs_step["count"]),
                    loss_metrics=metrics,
                )
            lbfgs_early_stop_state["completed_steps"] = int(lbfgs_step["count"])
            if _update_loss_plateau_state(
                step=int(lbfgs_step["count"]),
                loss_total=float(metrics["loss_total"]),
                state=lbfgs_early_stop_state,
            ):
                print(
                    (
                        f"[inverse][lbfgs] early_stop step={lbfgs_step['count']}/{lbfgs_max_iter} "
                        f"best_step={lbfgs_early_stop_state['best_step']} "
                        f"best_loss={float(lbfgs_early_stop_state['best_loss']):.6f} "
                        f"warmup={lbfgs_early_stop_state['warmup']} "
                        f"patience={lbfgs_early_stop_state['patience']} "
                        f"min_delta={float(lbfgs_early_stop_state['min_delta']):.6g}"
                    ),
                    flush=True,
                )
                raise _InverseLbfgsEarlyStop()
            return total_loss

        try:
            lbfgs_optimizer.step(closure)
        except _InverseLbfgsEarlyStop:
            pass

    elapsed = float(time.time() - start_time)
    evaluation = evaluate_joint_inverse_reconstruction(
        inverse_physics=inverse_physics,
        intensity_model=models.intensity_model,
        ib_model=models.ib_model,
        measurement_coords_5d=measurement_bundle.query_coords,
        measurement_reference=measurement_bundle.measurements_used,
        grid_shape=tuple(int(v) for v in preset.reconstruction_grid_shape),
        radiance_mode=str(preset.radiance_mode),
        wavelength_nm=float(case_config.wavelength_nm),
        reference_temperature_k=float(preset.reference_temperature_k),
        device=device,
    )

    _save_models(run_dir, models)
    np.save(run_dir / "grid_xyz.npy", evaluation["grid_xyz"])
    np.save(run_dir / "ib_true.npy", evaluation["ib_true"])
    np.save(run_dir / "ib_reconstructed.npy", evaluation["ib_reconstructed"])
    np.save(run_dir / "temperature_true_k.npy", evaluation["temperature_true_k"])
    np.save(run_dir / "temperature_reconstructed_k.npy", evaluation["temperature_reconstructed_k"])

    final_summary = {
        **runtime_summary,
        "training_seconds": elapsed,
        "history_length": int(len(history)),
        "adam_steps_completed": int(sum(1 for item in history if item.get("stage") == "adam")),
        "lbfgs_logged_steps": int(sum(1 for item in history if item.get("stage") == "lbfgs")),
        "adam_early_stop": adam_early_stop_state,
        "lbfgs_early_stop": lbfgs_early_stop_state,
        "latest_collocation_summary": latest_collocation_summary,
        "latest_boundary_summary": latest_boundary_summary,
        "measurement_metadata": measurement_bundle.metadata,
        "quality_preset": effective_quality_preset,
        "reconstruction_monitor_history_length": int(len(reconstruction_monitor_history)),
        "latest_reconstruction_monitor": (
            reconstruction_monitor_history[-1] if reconstruction_monitor_history else None
        ),
        "evaluation": json_ready_reconstruction_summary(evaluation),
    }
    save_json(final_summary, run_dir / "joint_inverse_summary.json")
    save_json(history, run_dir / "joint_inverse_training_history.json")
    if reconstruction_monitor_history:
        save_json(reconstruction_monitor_history, run_dir / "joint_inverse_reconstruction_monitor.json")
    return final_summary


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    result = train_joint_inverse(args)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
