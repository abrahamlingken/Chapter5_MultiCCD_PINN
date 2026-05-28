"""Independent pure-absorption forward references for Stage 2A / 2A.R."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from Current.Configs.reference_benchmarks import ReferenceBenchmarkConfig
from Current.Configs.thermal_cases import ThermalCaseConfig
from Current.EquationModels.RadTrans3D_ThermalSingleBand import (
    RadTrans3D_ThermalSingleBandPhysics,
)
from Current.Utils.path_length_geometry import backward_path_length_unit_cube


@dataclass(frozen=True)
class ReferenceBuildResult:
    """Container for reference arrays and audit metadata."""

    values: np.ndarray
    path_length: np.ndarray
    reference_type: str
    reference_name: str
    ib_value: float
    source_term_value: float
    temperature_min_k: float
    temperature_max_k: float
    temperature_mean_k: float
    reference_radiance_min: float
    reference_radiance_max: float
    reference_radiance_mean: float
    source_term_min: float
    source_term_max: float
    source_term_mean: float
    direction_source: str
    direction_consistency: dict[str, object]
    notes: list[str]


@dataclass
class _FieldSampleAccumulator:
    """Accumulate sampled field statistics during line integration."""

    temperature_min_k: float = np.inf
    temperature_max_k: float = -np.inf
    temperature_sum: float = 0.0
    reference_radiance_min: float = np.inf
    reference_radiance_max: float = -np.inf
    reference_radiance_sum: float = 0.0
    source_term_min: float = np.inf
    source_term_max: float = -np.inf
    source_term_sum: float = 0.0
    sample_count: int = 0

    def update(
        self,
        temperature_k: np.ndarray,
        reference_radiance: np.ndarray,
        source_term: np.ndarray,
    ) -> None:
        temp = np.asarray(temperature_k, dtype=np.float64).reshape(-1)
        ib = np.asarray(reference_radiance, dtype=np.float64).reshape(-1)
        source = np.asarray(source_term, dtype=np.float64).reshape(-1)
        if temp.size == 0:
            return
        self.temperature_min_k = float(min(self.temperature_min_k, float(np.min(temp))))
        self.temperature_max_k = float(max(self.temperature_max_k, float(np.max(temp))))
        self.temperature_sum += float(np.sum(temp))
        self.reference_radiance_min = float(min(self.reference_radiance_min, float(np.min(ib))))
        self.reference_radiance_max = float(max(self.reference_radiance_max, float(np.max(ib))))
        self.reference_radiance_sum += float(np.sum(ib))
        self.source_term_min = float(min(self.source_term_min, float(np.min(source))))
        self.source_term_max = float(max(self.source_term_max, float(np.max(source))))
        self.source_term_sum += float(np.sum(source))
        self.sample_count += int(temp.size)

    def finalize(self) -> dict[str, float]:
        if self.sample_count <= 0:
            raise ValueError("Field-sample statistics cannot be finalized with zero samples.")
        inv_count = 1.0 / float(self.sample_count)
        return {
            "temperature_min_k": float(self.temperature_min_k),
            "temperature_max_k": float(self.temperature_max_k),
            "temperature_mean_k": float(self.temperature_sum * inv_count),
            "reference_radiance_min": float(self.reference_radiance_min),
            "reference_radiance_max": float(self.reference_radiance_max),
            "reference_radiance_mean": float(self.reference_radiance_sum * inv_count),
            "source_term_min": float(self.source_term_min),
            "source_term_max": float(self.source_term_max),
            "source_term_mean": float(self.source_term_sum * inv_count),
        }


def _normalize_directions(directions_xyz: np.ndarray) -> np.ndarray:
    directions = np.asarray(directions_xyz, dtype=np.float64)
    if directions.ndim != 2 or directions.shape[1] != 3:
        raise ValueError("directions_xyz must have shape [N, 3].")
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    if np.any(norms <= 1.0e-14):
        raise ValueError("Encountered a zero-length direction vector.")
    return directions / norms


def _directions_from_theta_phi(theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    theta = np.asarray(theta, dtype=np.float64).reshape(-1)
    phi = np.asarray(phi, dtype=np.float64).reshape(-1)
    if theta.shape != phi.shape:
        raise ValueError("theta and phi must have the same flattened shape.")
    sin_theta = np.sin(theta)
    return np.column_stack(
        [
            sin_theta * np.cos(phi),
            sin_theta * np.sin(phi),
            np.cos(theta),
        ]
    )


def _directions_from_explicit_xyz(
    dir_x: np.ndarray,
    dir_y: np.ndarray,
    dir_z: np.ndarray,
) -> np.ndarray:
    return _normalize_directions(
        np.column_stack(
            [
                np.asarray(dir_x, dtype=np.float64).reshape(-1),
                np.asarray(dir_y, dtype=np.float64).reshape(-1),
                np.asarray(dir_z, dtype=np.float64).reshape(-1),
            ]
        )
    )


def _direction_audit_from_ray_table(
    ray_table: dict[str, np.ndarray],
    *,
    allow_direction_mismatch: bool = False,
    direction_mismatch_atol: float = 1.0e-8,
) -> tuple[np.ndarray, str, dict[str, object]]:
    explicit_available = all(key in ray_table for key in ("dir_x", "dir_y", "dir_z"))
    angle_available = all(key in ray_table for key in ("theta", "phi"))
    if not explicit_available and not angle_available:
        raise KeyError("Ray table must provide either dir_x/y/z or theta/phi.")

    explicit_directions = None
    theta_phi_directions = None
    if explicit_available:
        explicit_directions = _directions_from_explicit_xyz(
            ray_table["dir_x"],
            ray_table["dir_y"],
            ray_table["dir_z"],
        )
    if angle_available:
        theta_phi_directions = _normalize_directions(
            _directions_from_theta_phi(ray_table["theta"], ray_table["phi"])
        )

    if explicit_directions is not None:
        chosen = explicit_directions
        direction_source = "dir_xyz"
    else:
        chosen = theta_phi_directions
        direction_source = "theta_phi"

    if explicit_directions is not None and theta_phi_directions is not None:
        component_abs_diff = np.abs(explicit_directions - theta_phi_directions)
        vector_l2_diff = np.linalg.norm(explicit_directions - theta_phi_directions, axis=1)
        mismatch_count = int(np.count_nonzero(vector_l2_diff > float(direction_mismatch_atol)))
        max_vector_l2_diff = float(np.max(vector_l2_diff))
        mean_vector_l2_diff = float(np.mean(vector_l2_diff))
        max_component_abs_diff = float(np.max(component_abs_diff))
    else:
        mismatch_count = 0
        max_vector_l2_diff = 0.0
        mean_vector_l2_diff = 0.0
        max_component_abs_diff = 0.0

    consistency = {
        "explicit_direction_available": bool(explicit_available),
        "theta_phi_direction_available": bool(angle_available),
        "used_direction_source": direction_source,
        "direction_mismatch_tolerance": float(direction_mismatch_atol),
        "direction_mismatch_allowed": bool(allow_direction_mismatch),
        "mismatch_count": mismatch_count,
        "mismatch_fraction": float(mismatch_count / max(1, int(chosen.shape[0]))),
        "max_vector_l2_diff": max_vector_l2_diff,
        "mean_vector_l2_diff": mean_vector_l2_diff,
        "max_component_abs_diff": max_component_abs_diff,
        "direction_consistency_passed": bool(mismatch_count == 0 or allow_direction_mismatch),
    }

    if mismatch_count > 0 and not allow_direction_mismatch:
        raise ValueError(
            "Explicit dir_x/y/z and theta/phi directions disagree beyond tolerance "
            f"{direction_mismatch_atol}. max_vector_l2_diff={max_vector_l2_diff}"
        )
    return chosen, direction_source, consistency


def _build_reference_physics(
    *,
    case_config: ThermalCaseConfig,
    wavelength_nm: float,
    radiance_mode: str,
) -> RadTrans3D_ThermalSingleBandPhysics:
    return RadTrans3D_ThermalSingleBandPhysics(
        kappa_lambda_default=case_config.kappa_default,
        sigma_s_lambda_default=case_config.sigma_s_default,
        g_default=case_config.g_default,
        wavelength_nm=wavelength_nm,
        temperature_default_k=case_config.temperature_default_k,
        radiance_mode=radiance_mode,
        normalized_reference_temperature_k=case_config.temperature_default_k,
        n_theta=4,
        n_phi=8,
        dev=torch.device("cpu"),
    )


def _evaluate_temperature_and_radiance(
    physics: RadTrans3D_ThermalSingleBandPhysics,
    sample_points_xyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    sample_points_xyz = np.asarray(sample_points_xyz, dtype=np.float64)
    with torch.no_grad():
        x_t = torch.tensor(sample_points_xyz[:, 0], dtype=torch.float32, device=physics.dev)
        y_t = torch.tensor(sample_points_xyz[:, 1], dtype=torch.float32, device=physics.dev)
        z_t = torch.tensor(sample_points_xyz[:, 2], dtype=torch.float32, device=physics.dev)
        temperature_t = physics.T_field(x_t, y_t, z_t)
        radiance_t = physics.blackbody_radiance_lambda(
            temperature_t,
            wavelength_nm=physics.wavelength_nm,
            unit_mode=physics.radiance_mode,
        )
    return (
        temperature_t.detach().cpu().numpy().astype(np.float64, copy=False),
        radiance_t.detach().cpu().numpy().astype(np.float64, copy=False),
    )


def _gauss_legendre_rule(order: int) -> tuple[np.ndarray, np.ndarray]:
    if order <= 0:
        raise ValueError("quadrature_order must be positive.")
    xi, weights = np.polynomial.legendre.leggauss(int(order))
    tau_unit = 0.5 * (xi + 1.0)
    weight_unit = 0.5 * weights
    return tau_unit.astype(np.float64), weight_unit.astype(np.float64)


def _midpoint_rule(num_steps: int) -> tuple[np.ndarray, np.ndarray]:
    if num_steps <= 0:
        raise ValueError("num_steps must be positive.")
    tau_unit = (np.arange(int(num_steps), dtype=np.float64) + 0.5) / float(num_steps)
    weight_unit = np.full(int(num_steps), 1.0 / float(num_steps), dtype=np.float64)
    return tau_unit, weight_unit


def _integrate_variable_temperature_reference(
    points_xyz: np.ndarray,
    directions_xyz: np.ndarray,
    *,
    physics: RadTrans3D_ThermalSingleBandPhysics,
    kappa: float,
    boundary_inflow_value: float = 0.0,
    quadrature_tau_unit: np.ndarray,
    quadrature_weight_unit: np.ndarray,
    chunk_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    points_xyz = np.asarray(points_xyz, dtype=np.float64)
    directions_xyz = _normalize_directions(directions_xyz)
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError("points_xyz must have shape [N, 3].")
    if points_xyz.shape != directions_xyz.shape:
        raise ValueError("points_xyz and directions_xyz must have matching shapes.")

    path_length = backward_path_length_unit_cube(points_xyz, directions_xyz)
    values = np.full(points_xyz.shape[0], float(boundary_inflow_value), dtype=np.float64)
    stats_acc = _FieldSampleAccumulator()
    kappa_value = float(kappa)
    tau_unit = np.asarray(quadrature_tau_unit, dtype=np.float64).reshape(1, -1)
    weight_unit = np.asarray(quadrature_weight_unit, dtype=np.float64).reshape(1, -1)

    for start in range(0, points_xyz.shape[0], int(chunk_size)):
        end = min(start + int(chunk_size), points_xyz.shape[0])
        pts_chunk = points_xyz[start:end]
        dirs_chunk = directions_xyz[start:end]
        length_chunk = path_length[start:end]

        positive_mask = length_chunk > 0.0
        if not np.any(positive_mask):
            continue

        pts_pos = pts_chunk[positive_mask]
        dirs_pos = dirs_chunk[positive_mask]
        lengths_pos = length_chunk[positive_mask].reshape(-1, 1)

        tau = lengths_pos * tau_unit
        weights = lengths_pos * weight_unit
        sample_points = pts_pos[:, None, :] - tau[:, :, None] * dirs_pos[:, None, :]
        sample_points_flat = sample_points.reshape(-1, 3)
        temperature_flat, radiance_flat = _evaluate_temperature_and_radiance(
            physics,
            sample_points_flat,
        )
        radiance = radiance_flat.reshape(tau.shape)
        source_term = kappa_value * radiance
        attenuation = np.exp(-kappa_value * tau)
        integral = np.sum(source_term * attenuation * weights, axis=1)
        chunk_values = float(boundary_inflow_value) * np.exp(-kappa_value * lengths_pos.reshape(-1)) + integral
        values_chunk = values[start:end]
        values_chunk[positive_mask] = chunk_values
        stats_acc.update(
            temperature_flat,
            radiance_flat,
            kappa_value * radiance_flat,
        )

    if stats_acc.sample_count == 0:
        boundary_temperature, boundary_radiance = _evaluate_temperature_and_radiance(
            physics,
            points_xyz,
        )
        stats_acc.update(
            boundary_temperature,
            boundary_radiance,
            kappa_value * boundary_radiance,
        )

    return values, np.asarray(path_length, dtype=np.float64), stats_acc.finalize()


def evaluate_directional_reference_analytic(
    points_xyz: np.ndarray,
    directions_xyz: np.ndarray,
    *,
    physics: RadTrans3D_ThermalSingleBandPhysics,
    kappa: float,
    boundary_inflow_value: float = 0.0,
    quadrature_order: int = 64,
    chunk_size: int = 2048,
    return_field_stats: bool = False,
):
    """Evaluate the pure-absorption reference with high-order line quadrature.

    The benchmark name keeps the historic ``analytic`` label for compatibility,
    but under the new spatially varying Chapter 5 temperature field the reference
    is evaluated by a high-order Gauss-Legendre characteristic integral rather
    than the old constant-temperature closed form.
    """
    tau_unit, weight_unit = _gauss_legendre_rule(int(quadrature_order))
    values, path_length, field_stats = _integrate_variable_temperature_reference(
        points_xyz,
        directions_xyz,
        physics=physics,
        kappa=float(kappa),
        boundary_inflow_value=float(boundary_inflow_value),
        quadrature_tau_unit=tau_unit,
        quadrature_weight_unit=weight_unit,
        chunk_size=int(chunk_size),
    )
    if return_field_stats:
        return values, path_length, field_stats
    return values, path_length


def evaluate_directional_reference_ray_integral(
    points_xyz: np.ndarray,
    directions_xyz: np.ndarray,
    *,
    physics: RadTrans3D_ThermalSingleBandPhysics,
    kappa: float,
    boundary_inflow_value: float = 0.0,
    num_steps: int = 256,
    chunk_size: int = 2048,
    return_field_stats: bool = False,
):
    """Evaluate the pure-absorption reference by midpoint line integration."""
    tau_unit, weight_unit = _midpoint_rule(int(num_steps))
    values, path_length, field_stats = _integrate_variable_temperature_reference(
        points_xyz,
        directions_xyz,
        physics=physics,
        kappa=float(kappa),
        boundary_inflow_value=float(boundary_inflow_value),
        quadrature_tau_unit=tau_unit,
        quadrature_weight_unit=weight_unit,
        chunk_size=int(chunk_size),
    )
    if return_field_stats:
        return values, path_length, field_stats
    return values, path_length


def build_reference_from_ray_table(
    ray_table: dict[str, np.ndarray],
    *,
    benchmark_config: ReferenceBenchmarkConfig,
    case_config: ThermalCaseConfig,
    wavelength_nm: float,
    radiance_mode: str = "normalized",
    num_steps: int = 256,
    allow_direction_mismatch: bool = False,
    direction_mismatch_atol: float = 1.0e-8,
) -> ReferenceBuildResult:
    """Build a reference array on the same observation rays as the dataset."""
    if benchmark_config.reference_type == "placeholder":
        raise NotImplementedError(
            f"Reference benchmark '{benchmark_config.reference_name}' is only a placeholder."
        )
    if abs(float(benchmark_config.sigma_s)) > 1.0e-12:
        raise NotImplementedError("Stage 2A only implements pure-absorption references.")
    if case_config.name != benchmark_config.case_name:
        raise ValueError(
            f"Case mismatch: ray-table/dataset case '{case_config.name}' does not match "
            f"benchmark case '{benchmark_config.case_name}'."
        )

    points_xyz = np.column_stack(
        [
            np.asarray(ray_table["rb_x"], dtype=np.float64),
            np.asarray(ray_table["rb_y"], dtype=np.float64),
            np.asarray(ray_table["rb_z"], dtype=np.float64),
        ]
    )
    directions_xyz, direction_source, direction_consistency = _direction_audit_from_ray_table(
        ray_table,
        allow_direction_mismatch=allow_direction_mismatch,
        direction_mismatch_atol=direction_mismatch_atol,
    )
    physics = _build_reference_physics(
        case_config=case_config,
        wavelength_nm=float(wavelength_nm),
        radiance_mode=str(radiance_mode),
    )

    if benchmark_config.reference_type == "analytic":
        values, path_length, field_stats = evaluate_directional_reference_analytic(
            points_xyz,
            directions_xyz,
            physics=physics,
            kappa=float(benchmark_config.kappa),
            boundary_inflow_value=0.0,
            return_field_stats=True,
        )
    elif benchmark_config.reference_type == "ray_integral":
        values, path_length, field_stats = evaluate_directional_reference_ray_integral(
            points_xyz,
            directions_xyz,
            physics=physics,
            kappa=float(benchmark_config.kappa),
            boundary_inflow_value=0.0,
            num_steps=int(num_steps),
            return_field_stats=True,
        )
    else:
        raise ValueError(
            f"Unsupported reference_type '{benchmark_config.reference_type}' for Stage 2A."
        )

    notes = [
        "Independent reference does not use the PINN inference path.",
        "Stage 2A scope is restricted to pure absorption, known constant kappa, sigma_s = 0, and cold/vacuum inflow.",
        "The Chapter 5 case-default spatial temperature field is integrated along characteristics.",
        "Reference directions prefer explicit dir_x/dir_y/dir_z and use theta/phi only as a consistency audit.",
    ]
    if benchmark_config.reference_type == "analytic":
        notes.append(
            "The historic analytic benchmark now uses a high-order Gauss-Legendre line integral because the updated temperature field is spatially varying."
        )
    else:
        notes.append(
            f"Ray-integral benchmark uses midpoint integration with num_steps={int(num_steps)} on the same spatially varying temperature field."
        )
    if direction_source == "theta_phi":
        notes.append("Explicit dir_x/dir_y/dir_z were unavailable; theta/phi directions were used directly.")

    return ReferenceBuildResult(
        values=np.asarray(values, dtype=np.float64),
        path_length=np.asarray(path_length, dtype=np.float64),
        reference_type=str(benchmark_config.reference_type),
        reference_name=str(benchmark_config.reference_name),
        ib_value=float(field_stats["reference_radiance_mean"]),
        source_term_value=float(field_stats["source_term_mean"]),
        temperature_min_k=float(field_stats["temperature_min_k"]),
        temperature_max_k=float(field_stats["temperature_max_k"]),
        temperature_mean_k=float(field_stats["temperature_mean_k"]),
        reference_radiance_min=float(field_stats["reference_radiance_min"]),
        reference_radiance_max=float(field_stats["reference_radiance_max"]),
        reference_radiance_mean=float(field_stats["reference_radiance_mean"]),
        source_term_min=float(field_stats["source_term_min"]),
        source_term_max=float(field_stats["source_term_max"]),
        source_term_mean=float(field_stats["source_term_mean"]),
        direction_source=direction_source,
        direction_consistency=direction_consistency,
        notes=notes,
    )
