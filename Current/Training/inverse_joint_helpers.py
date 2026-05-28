"""Shared helpers for Chapter 5 joint inverse PINN training and review."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.stats import qmc

from Current.Configs.thermal_cases import ThermalCaseConfig
from Current.EquationModels.RadTrans3D_ThermalSingleBand import (
    RadTrans3D_ThermalSingleBandPhysics,
)
from Current.EquationModels.RadTrans3D_ThermalInverseJoint import (
    RadTrans3D_ThermalInverseJointPhysics,
)
from Current.Solvers.Inverse.temperature_recovery_single_band import ib_to_temperature
from Current.Training.formal_forward_helpers import (
    boundedness_stats,
)
from Current.Utils.error_metrics import relative_error_statistics, safe_relative_l2
from Current.Utils.infer_intensity_points import infer_intensity_points


@dataclass(frozen=True)
class MeasurementBatch:
    coords_5d: torch.Tensor
    values: torch.Tensor
    indices: np.ndarray


def _normalise_positive_weights(weights: torch.Tensor) -> torch.Tensor:
    """Normalise quadrature weights to mean one while preserving positivity."""
    if weights.numel() == 0:
        return weights
    return weights / torch.clamp(torch.mean(weights), min=1.0e-8)


def _quadrature_weight_stats(prefix: str, weights: torch.Tensor) -> dict[str, float]:
    if weights.numel() == 0:
        return {
            f"{prefix}_weight_mean": 0.0,
            f"{prefix}_weight_min": 0.0,
            f"{prefix}_weight_max": 0.0,
        }
    detached = weights.detach()
    return {
        f"{prefix}_weight_mean": float(torch.mean(detached).cpu().item()),
        f"{prefix}_weight_min": float(torch.min(detached).cpu().item()),
        f"{prefix}_weight_max": float(torch.max(detached).cpu().item()),
    }


def _sobol_unit_points(*, n_points: int, dimension: int, skip: int) -> np.ndarray:
    sampler = qmc.Sobol(d=int(dimension), scramble=False)
    if int(skip) > 0:
        sampler.fast_forward(int(skip))
    return sampler.random(n=int(n_points))


def _coords_from_unit_points(points: np.ndarray) -> np.ndarray:
    xyz = np.asarray(points[:, :3], dtype=np.float64)
    theta = np.pi * points[:, 3]
    phi = 2.0 * np.pi * points[:, 4]
    return np.stack([xyz[:, 0], xyz[:, 1], xyz[:, 2], theta, phi], axis=1)


def sample_inverse_collocation_batch(
    *,
    physics: RadTrans3D_ThermalSingleBandPhysics,
    n_collocation: int,
    sampling_seed: int,
    sampling_mode: str,
    center_fraction: float = 0.5,
    boundary_shell_fraction: float = 0.0,
    boundary_shell_thickness: float = 0.10,
    sobol_skip: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    """Sample inverse collocation points with the same policy vocabulary as the forward trainer."""
    n_coll = int(n_collocation)
    if n_coll <= 0:
        raise ValueError("n_collocation must be positive.")
    mode = str(sampling_mode)
    seed_skip = int(max(0, sampling_seed)) + int(max(0, sobol_skip))

    if mode == "uniform_center":
        center_count = int(n_coll - n_coll // 2)
        uniform_count = int(n_coll // 2)
        shell_count = 0
        resolved_center_fraction = center_count / float(n_coll)
    elif mode == "uniform_sobol":
        center_count = 0
        shell_count = 0
        uniform_count = n_coll
        resolved_center_fraction = 0.0
    elif mode == "uniform_center_mixed":
        resolved_center_fraction = float(center_fraction)
        shell_count = 0
        center_count = int(round(n_coll * resolved_center_fraction))
        uniform_count = int(n_coll - center_count)
    elif mode == "uniform_center_boundary_shell":
        resolved_center_fraction = float(center_fraction)
        shell_fraction = float(boundary_shell_fraction)
        center_count = int(round(n_coll * resolved_center_fraction))
        shell_count = int(round(n_coll * shell_fraction))
        uniform_count = int(n_coll - center_count - shell_count)
    else:
        raise ValueError(
            f"Unknown inverse collocation sampling_mode={mode!r}. "
            "Expected uniform_center, uniform_sobol, uniform_center_mixed, "
            "or uniform_center_boundary_shell."
        )

    if not 0.0 <= resolved_center_fraction <= 1.0:
        raise ValueError("center_fraction must lie in [0, 1].")
    if not 0.0 <= float(boundary_shell_fraction) <= 1.0:
        raise ValueError("boundary_shell_fraction must lie in [0, 1].")
    if uniform_count < 0:
        raise ValueError("Resolved uniform collocation count became negative.")

    tensors: list[torch.Tensor] = []
    if uniform_count > 0:
        points_uniform = _sobol_unit_points(
            n_points=uniform_count,
            dimension=5,
            skip=seed_skip,
        )
        tensors.append(
            torch.tensor(
                _coords_from_unit_points(points_uniform),
                dtype=torch.float32,
                device=physics.dev,
            )
        )

    if center_count > 0:
        points_center = _sobol_unit_points(
            n_points=center_count,
            dimension=5,
            skip=seed_skip + 1,
        )
        coords_center = _coords_from_unit_points(points_center)
        coords_center[:, :3] = 0.3 + 0.4 * points_center[:, :3]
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
        if not 0.0 < float(boundary_shell_thickness) < 0.5:
            raise ValueError("boundary_shell_thickness must lie in (0, 0.5).")
        points_shell = _sobol_unit_points(
            n_points=shell_count,
            dimension=5,
            skip=seed_skip + 2,
        )
        face_ids = np.minimum((points_shell[:, 0] * 6.0).astype(np.int64), 5)
        shell_xyz = np.zeros((shell_count, 3), dtype=np.float64)
        shell_xyz[:, 0] = points_shell[:, 1]
        shell_xyz[:, 1] = points_shell[:, 2]
        shell_xyz[:, 2] = points_shell[:, 3]
        depth = float(boundary_shell_thickness) * points_shell[:, 4]

        masks = {
            "x_minus": face_ids == 0,
            "x_plus": face_ids == 1,
            "y_minus": face_ids == 2,
            "y_plus": face_ids == 3,
            "z_minus": face_ids == 4,
            "z_plus": face_ids == 5,
        }
        shell_xyz[masks["x_minus"], 0] = depth[masks["x_minus"]]
        shell_xyz[masks["x_plus"], 0] = 1.0 - depth[masks["x_plus"]]
        shell_xyz[masks["y_minus"], 1] = depth[masks["y_minus"]]
        shell_xyz[masks["y_plus"], 1] = 1.0 - depth[masks["y_plus"]]
        shell_xyz[masks["z_minus"], 2] = depth[masks["z_minus"]]
        shell_xyz[masks["z_plus"], 2] = 1.0 - depth[masks["z_plus"]]
        for name, mask in masks.items():
            shell_face_counts[name] = int(np.count_nonzero(mask))

        coords_shell = _coords_from_unit_points(points_shell)
        coords_shell[:, :3] = shell_xyz
        tensors.append(
            torch.tensor(coords_shell, dtype=torch.float32, device=physics.dev)
        )

    coords = torch.cat(tensors, dim=0)
    if coords.shape[0] != n_coll:
        raise RuntimeError(
            f"Resolved collocation batch has {coords.shape[0]} samples, expected {n_coll}."
        )
    targets = torch.full((n_coll, 1), float("nan"), dtype=torch.float32, device=physics.dev)
    summary = {
        "sampling_mode": mode,
        "seed": int(sampling_seed),
        "sobol_skip": int(sobol_skip),
        "n_collocation": n_coll,
        "uniform_count": int(uniform_count),
        "center_count": int(center_count),
        "boundary_shell_count": int(shell_count),
        "boundary_shell_fraction": float(shell_count / max(1, n_coll)),
        "boundary_shell_thickness": float(boundary_shell_thickness if shell_count > 0 else 0.0),
        "shell_face_counts": shell_face_counts,
    }
    return coords, targets, summary


def build_inverse_quadrature_weights(
    *,
    coords_5d: torch.Tensor,
    quadrature_weight_mode: str,
    use_solid_angle_measure: bool,
    stats_prefix: str,
) -> tuple[torch.Tensor | None, dict[str, float]]:
    """Build quadrature weights for inverse PDE and boundary residual losses."""
    mode = str(quadrature_weight_mode)
    if mode == "sample_mean":
        return None, {
            f"{stats_prefix}_quadrature_sample_mean": 1.0,
            f"{stats_prefix}_quadrature_standard_pinn_integral": 0.0,
            f"{stats_prefix}_solid_angle_weighting": 0.0,
        }
    if mode != "standard_pinn_integral":
        raise ValueError(f"Unknown quadrature_weight_mode={mode!r}.")

    weights = torch.ones((coords_5d.shape[0],), dtype=torch.float32, device=coords_5d.device)
    if bool(use_solid_angle_measure) and coords_5d.shape[1] >= 4:
        weights = weights * torch.clamp(torch.sin(coords_5d[:, 3]), min=1.0e-6)
    weights = _normalise_positive_weights(weights)
    stats = {
        f"{stats_prefix}_quadrature_sample_mean": 0.0,
        f"{stats_prefix}_quadrature_standard_pinn_integral": 1.0,
        f"{stats_prefix}_solid_angle_weighting": 1.0 if use_solid_angle_measure else 0.0,
    }
    stats.update(_quadrature_weight_stats(stats_prefix, weights))
    return weights, stats


def _weighted_mean_square(values: torch.Tensor, weights: torch.Tensor | None) -> torch.Tensor:
    squared = torch.square(values)
    if weights is None:
        return torch.mean(squared)
    return torch.sum(squared * weights.reshape(-1)) / torch.clamp(torch.sum(weights), min=1.0e-8)


def _weighted_square_numerator_denominator(
    values: torch.Tensor,
    weights: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    squared = torch.square(values)
    if weights is None:
        numerator = torch.sum(squared)
        denominator = torch.tensor(
            max(1, int(values.numel())),
            dtype=values.dtype,
            device=values.device,
        )
        return numerator, denominator
    reshaped = weights.reshape(-1)
    return torch.sum(squared * reshaped), torch.clamp(torch.sum(reshaped), min=1.0e-8)


def build_forward_physics_for_inverse(
    *,
    case_config: ThermalCaseConfig,
    wavelength_nm: float,
    n_theta: int,
    n_phi: int,
    radiance_mode: str,
    reference_temperature_k: float,
    device: torch.device,
) -> RadTrans3D_ThermalSingleBandPhysics:
    return RadTrans3D_ThermalSingleBandPhysics(
        kappa_lambda_default=float(case_config.kappa_default),
        sigma_s_lambda_default=float(case_config.sigma_s_default),
        g_default=float(case_config.g_default),
        wavelength_nm=float(wavelength_nm),
        temperature_default_k=float(case_config.temperature_default_k),
        n_theta=int(n_theta),
        n_phi=int(n_phi),
        dev=device,
        radiance_mode=str(radiance_mode),
        normalized_reference_temperature_k=float(reference_temperature_k),
        reference_radiance_temperature_k=float(reference_temperature_k),
        radiance_scale_mode="implicit_normalized"
        if radiance_mode == "normalized"
        else "reference_blackbody",
        source_scale_mode="implicit_normalized"
        if radiance_mode == "normalized"
        else "reference_source",
        residual_scale_mode="implicit_normalized"
        if radiance_mode == "normalized"
        else "reference_source",
    )


def sample_measurement_batch(
    *,
    all_coords_5d: np.ndarray,
    all_values: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
    device: torch.device,
) -> MeasurementBatch:
    total = int(all_coords_5d.shape[0])
    if batch_size <= 0 or batch_size >= total:
        indices = np.arange(total, dtype=np.int64)
    else:
        indices = np.sort(rng.choice(total, size=int(batch_size), replace=False).astype(np.int64))
    coords = torch.tensor(all_coords_5d[indices], dtype=torch.float32, device=device)
    values = torch.tensor(all_values[indices], dtype=torch.float32, device=device).reshape(-1)
    return MeasurementBatch(coords_5d=coords, values=values, indices=indices)


def compute_joint_inverse_losses(
    *,
    inverse_physics: RadTrans3D_ThermalInverseJointPhysics,
    intensity_model,
    ib_model,
    collocation_coords: torch.Tensor,
    boundary_coords: torch.Tensor,
    measurement_batch: MeasurementBatch,
    loss_weights,
    quadrature_weight_mode: str = "sample_mean",
    quadrature_use_solid_angle_measure: bool = False,
    scattering_eval_chunk_size: int | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    residual = inverse_physics.compute_residual(
        intensity_model,
        ib_model,
        collocation_coords,
        scattering_eval_chunk_size=scattering_eval_chunk_size,
    )
    pde_weights, pde_weight_stats = build_inverse_quadrature_weights(
        coords_5d=collocation_coords,
        quadrature_weight_mode=str(quadrature_weight_mode),
        use_solid_angle_measure=bool(quadrature_use_solid_angle_measure),
        stats_prefix="pde",
    )
    loss_pde = _weighted_mean_square(residual, pde_weights)

    boundary_pred = intensity_model(boundary_coords).reshape(-1)
    bc_weights, bc_weight_stats = build_inverse_quadrature_weights(
        coords_5d=boundary_coords,
        quadrature_weight_mode=str(quadrature_weight_mode),
        use_solid_angle_measure=bool(quadrature_use_solid_angle_measure),
        stats_prefix="bc",
    )
    loss_bc = _weighted_mean_square(boundary_pred, bc_weights)

    measurement_pred = intensity_model(measurement_batch.coords_5d).reshape(-1)
    loss_measurement = torch.mean(torch.square(measurement_pred - measurement_batch.values))

    negative_probe = torch.cat([measurement_pred, boundary_pred, intensity_model(collocation_coords).reshape(-1)])
    loss_i_negative = torch.mean(torch.square(torch.relu(-negative_probe)))
    total = (
        float(loss_weights.lambda_measurement) * loss_measurement
        + float(loss_weights.lambda_pde) * loss_pde
        + float(loss_weights.lambda_bc) * loss_bc
        + float(getattr(loss_weights, "lambda_i_negative", 0.0)) * loss_i_negative
    )
    metrics = {
        "loss_total": float(total.detach().cpu().item()),
        "loss_measurement": float(loss_measurement.detach().cpu().item()),
        "loss_pde": float(loss_pde.detach().cpu().item()),
        "loss_bc": float(loss_bc.detach().cpu().item()),
        "loss_i_negative": float(loss_i_negative.detach().cpu().item()),
        "lambda_i_negative": float(getattr(loss_weights, "lambda_i_negative", 0.0)),
        "sigma_s": float(inverse_physics.base.sigma_s_lambda_default),
        "g": float(inverse_physics.base.g_default),
        "residual_is_scattering": 1.0 if inverse_physics.has_scattering_term else 0.0,
        "measurement_rmse": float(
            torch.sqrt(torch.mean(torch.square(measurement_pred - measurement_batch.values)))
            .detach()
            .cpu()
            .item()
        ),
        "boundary_abs_mean": float(torch.mean(torch.abs(boundary_pred)).detach().cpu().item()),
        "i_negative_fraction_probe": float(
            torch.mean((negative_probe < 0.0).to(torch.float32)).detach().cpu().item()
        ),
    }
    metrics.update(pde_weight_stats)
    metrics.update(bc_weight_stats)
    return total, metrics


def compute_joint_inverse_losses_and_backward(
    *,
    inverse_physics: RadTrans3D_ThermalInverseJointPhysics,
    intensity_model,
    ib_model,
    collocation_coords: torch.Tensor,
    boundary_coords: torch.Tensor,
    measurement_batch: MeasurementBatch,
    loss_weights,
    quadrature_weight_mode: str = "sample_mean",
    quadrature_use_solid_angle_measure: bool = False,
    inverse_residual_chunk_size: int = 0,
    scattering_eval_chunk_size: int | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the inverse objective and immediately backpropagate it.

    This keeps the objective equivalent to ``compute_joint_inverse_losses`` but
    releases each PDE residual chunk's autograd graph after its backward pass.
    The chunk path is mainly needed for scattering inverse runs where each
    collocation point expands over the full angular quadrature set.
    """
    n_coll = int(collocation_coords.shape[0])
    chunk_size = int(inverse_residual_chunk_size)
    use_chunked_pde = chunk_size > 0 and chunk_size < n_coll
    if not use_chunked_pde:
        total, metrics = compute_joint_inverse_losses(
            inverse_physics=inverse_physics,
            intensity_model=intensity_model,
            ib_model=ib_model,
            collocation_coords=collocation_coords,
            boundary_coords=boundary_coords,
            measurement_batch=measurement_batch,
            loss_weights=loss_weights,
            quadrature_weight_mode=quadrature_weight_mode,
            quadrature_use_solid_angle_measure=quadrature_use_solid_angle_measure,
            scattering_eval_chunk_size=scattering_eval_chunk_size,
        )
        total.backward()
        metrics["inverse_residual_chunk_size"] = 0
        metrics["inverse_residual_chunk_count"] = 1
        metrics["scattering_eval_chunk_size"] = float(scattering_eval_chunk_size or 0)
        return total.detach(), metrics

    pde_weights, pde_weight_stats = build_inverse_quadrature_weights(
        coords_5d=collocation_coords,
        quadrature_weight_mode=str(quadrature_weight_mode),
        use_solid_angle_measure=bool(quadrature_use_solid_angle_measure),
        stats_prefix="pde",
    )
    pde_denominator = (
        torch.tensor(float(n_coll), dtype=torch.float32, device=collocation_coords.device)
        if pde_weights is None
        else torch.clamp(torch.sum(pde_weights.reshape(-1)), min=1.0e-8)
    )

    pde_loss_value = 0.0
    pde_abs_sum = 0.0
    pde_max_abs = 0.0
    chunk_count = 0
    lambda_pde = float(loss_weights.lambda_pde)
    for start in range(0, n_coll, chunk_size):
        end = min(start + chunk_size, n_coll)
        residual_chunk = inverse_physics.compute_residual(
            intensity_model,
            ib_model,
            collocation_coords[start:end],
            scattering_eval_chunk_size=scattering_eval_chunk_size,
        )
        weight_chunk = None if pde_weights is None else pde_weights[start:end]
        numerator, _ = _weighted_square_numerator_denominator(
            residual_chunk,
            weight_chunk,
        )
        chunk_loss = numerator / pde_denominator
        (lambda_pde * chunk_loss).backward()
        pde_loss_value += float(chunk_loss.detach().cpu().item())
        abs_chunk = torch.abs(residual_chunk.detach())
        pde_abs_sum += float(torch.sum(abs_chunk).cpu().item())
        pde_max_abs = max(pde_max_abs, float(torch.max(abs_chunk).cpu().item()))
        chunk_count += 1

    boundary_pred = intensity_model(boundary_coords).reshape(-1)
    bc_weights, bc_weight_stats = build_inverse_quadrature_weights(
        coords_5d=boundary_coords,
        quadrature_weight_mode=str(quadrature_weight_mode),
        use_solid_angle_measure=bool(quadrature_use_solid_angle_measure),
        stats_prefix="bc",
    )
    loss_bc = _weighted_mean_square(boundary_pred, bc_weights)

    measurement_pred = intensity_model(measurement_batch.coords_5d).reshape(-1)
    measurement_diff = measurement_pred - measurement_batch.values
    loss_measurement = torch.mean(torch.square(measurement_diff))

    negative_probe = torch.cat(
        [
            measurement_pred,
            boundary_pred,
            intensity_model(collocation_coords).reshape(-1),
        ]
    )
    loss_i_negative = torch.mean(torch.square(torch.relu(-negative_probe)))
    non_pde_total = (
        float(loss_weights.lambda_measurement) * loss_measurement
        + float(loss_weights.lambda_bc) * loss_bc
        + float(getattr(loss_weights, "lambda_i_negative", 0.0)) * loss_i_negative
    )
    non_pde_total.backward()

    total_value = float(non_pde_total.detach().cpu().item()) + lambda_pde * pde_loss_value
    total = torch.tensor(total_value, dtype=torch.float32, device=collocation_coords.device)
    metrics = {
        "loss_total": total_value,
        "loss_measurement": float(loss_measurement.detach().cpu().item()),
        "loss_pde": float(pde_loss_value),
        "loss_bc": float(loss_bc.detach().cpu().item()),
        "loss_i_negative": float(loss_i_negative.detach().cpu().item()),
        "lambda_i_negative": float(getattr(loss_weights, "lambda_i_negative", 0.0)),
        "sigma_s": float(inverse_physics.base.sigma_s_lambda_default),
        "g": float(inverse_physics.base.g_default),
        "residual_is_scattering": 1.0 if inverse_physics.has_scattering_term else 0.0,
        "measurement_rmse": float(torch.sqrt(torch.mean(torch.square(measurement_diff))).detach().cpu().item()),
        "boundary_abs_mean": float(torch.mean(torch.abs(boundary_pred)).detach().cpu().item()),
        "i_negative_fraction_probe": float(
            torch.mean((negative_probe < 0.0).to(torch.float32)).detach().cpu().item()
        ),
        "pde_residual_abs_mean": float(pde_abs_sum / max(1, n_coll)),
        "pde_residual_abs_max": float(pde_max_abs),
        "inverse_residual_chunk_size": int(chunk_size),
        "inverse_residual_chunk_count": int(chunk_count),
        "scattering_eval_chunk_size": float(scattering_eval_chunk_size or 0),
    }
    metrics.update(pde_weight_stats)
    metrics.update(bc_weight_stats)
    return total.detach(), metrics


def build_uniform_reconstruction_grid(nx: int, ny: int, nz: int) -> np.ndarray:
    xs = (np.arange(int(nx), dtype=np.float64) + 0.5) / float(nx)
    ys = (np.arange(int(ny), dtype=np.float64) + 0.5) / float(ny)
    zs = (np.arange(int(nz), dtype=np.float64) + 0.5) / float(nz)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="xy")
    return np.column_stack([xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)])


def evaluate_joint_inverse_reconstruction(
    *,
    inverse_physics: RadTrans3D_ThermalInverseJointPhysics,
    intensity_model,
    ib_model,
    measurement_coords_5d: np.ndarray,
    measurement_reference: np.ndarray,
    grid_shape: tuple[int, int, int],
    radiance_mode: str,
    wavelength_nm: float,
    reference_temperature_k: float,
    device: torch.device,
) -> dict[str, object]:
    coords = np.asarray(measurement_coords_5d, dtype=np.float32)
    i_pred = infer_intensity_points(
        intensity_model,
        coords,
        device=device,
        batch_size=4096,
    )
    i_ref = np.asarray(measurement_reference, dtype=np.float64).reshape(-1)
    delta_mea = i_pred - i_ref
    measurement_summary = {
        "count": int(i_ref.size),
        "mean_abs_diff": float(np.mean(np.abs(delta_mea))),
        "max_abs_diff": float(np.max(np.abs(delta_mea))),
        "rmse": float(np.sqrt(np.mean(np.square(delta_mea)))),
        "relative_l2": safe_relative_l2(delta_mea, i_ref),
        **relative_error_statistics(i_pred, i_ref),
        **boundedness_stats(i_pred),
    }

    grid_xyz = build_uniform_reconstruction_grid(*grid_shape)
    ib_coords_t = torch.tensor(grid_xyz, dtype=torch.float32, device=device)
    with torch.no_grad():
        ib_recon = ib_model(ib_coords_t).detach().cpu().numpy().reshape(-1).astype(np.float64)
    ib_true = inverse_physics.evaluate_true_ib(grid_xyz).reshape(-1)
    temperature_true = inverse_physics.evaluate_true_temperature(grid_xyz).reshape(-1)
    temperature_recon = ib_to_temperature(
        ib_recon,
        wavelength_nm=float(wavelength_nm),
        radiance_mode=str(radiance_mode),
        reference_temperature_k=float(reference_temperature_k),
    )

    ib_delta = ib_recon - ib_true
    temp_delta = temperature_recon - temperature_true
    ib_summary = {
        "count": int(ib_true.size),
        "mean_abs_diff": float(np.mean(np.abs(ib_delta))),
        "max_abs_diff": float(np.max(np.abs(ib_delta))),
        "rmse": float(np.sqrt(np.mean(np.square(ib_delta)))),
        "relative_l2": safe_relative_l2(ib_delta, ib_true),
        **relative_error_statistics(ib_recon, ib_true),
        **boundedness_stats(ib_recon),
    }
    temperature_summary = {
        "count": int(temperature_true.size),
        "mean_abs_diff_k": float(np.mean(np.abs(temp_delta))),
        "max_abs_diff_k": float(np.max(np.abs(temp_delta))),
        "rmse_k": float(np.sqrt(np.mean(np.square(temp_delta)))),
        "relative_l2": safe_relative_l2(temp_delta, temperature_true),
        **relative_error_statistics(temperature_recon, temperature_true),
        "temperature_true_min_k": float(np.min(temperature_true)),
        "temperature_true_max_k": float(np.max(temperature_true)),
        "temperature_recon_min_k": float(np.min(temperature_recon)),
        "temperature_recon_max_k": float(np.max(temperature_recon)),
    }

    return {
        "measurement_fit": measurement_summary,
        "ib_reconstruction": ib_summary,
        "temperature_reconstruction": temperature_summary,
        "grid_shape": [int(v) for v in grid_shape],
        "grid_xyz": grid_xyz,
        "ib_true": ib_true,
        "ib_reconstructed": ib_recon,
        "temperature_true_k": temperature_true,
        "temperature_reconstructed_k": temperature_recon,
    }


def json_ready_reconstruction_summary(evaluation: dict[str, object]) -> dict[str, object]:
    return {
        "measurement_fit": evaluation["measurement_fit"],
        "ib_reconstruction": evaluation["ib_reconstruction"],
        "temperature_reconstruction": evaluation["temperature_reconstruction"],
        "grid_shape": evaluation["grid_shape"],
    }
