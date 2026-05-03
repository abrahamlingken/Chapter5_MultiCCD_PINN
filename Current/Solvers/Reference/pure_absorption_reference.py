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
    direction_source: str
    direction_consistency: dict[str, object]
    notes: list[str]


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
        "mismatch_fraction": float(
            mismatch_count / max(1, int(chosen.shape[0]))
        ),
        "max_vector_l2_diff": max_vector_l2_diff,
        "mean_vector_l2_diff": mean_vector_l2_diff,
        "max_component_abs_diff": max_component_abs_diff,
        "direction_consistency_passed": bool(
            mismatch_count == 0 or allow_direction_mismatch
        ),
    }

    if mismatch_count > 0 and not allow_direction_mismatch:
        raise ValueError(
            "Explicit dir_x/y/z and theta/phi directions disagree beyond tolerance "
            f"{direction_mismatch_atol}. max_vector_l2_diff={max_vector_l2_diff}"
        )
    return chosen, direction_source, consistency


def _blackbody_value(
    *,
    case_config: ThermalCaseConfig,
    wavelength_nm: float,
    radiance_mode: str,
) -> float:
    physics = RadTrans3D_ThermalSingleBandPhysics(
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
    ib_value = physics.blackbody_radiance_lambda(
        torch.tensor([case_config.temperature_default_k], dtype=torch.float32),
        wavelength_nm=wavelength_nm,
        unit_mode="normalized" if radiance_mode == "normalized" else "scientific",
    )[0].item()
    return float(ib_value)


def evaluate_directional_reference_analytic(
    points_xyz: np.ndarray,
    directions_xyz: np.ndarray,
    *,
    kappa: float,
    ib_value: float,
    boundary_inflow_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the constant-medium pure-absorption reference analytically."""
    path_length = backward_path_length_unit_cube(points_xyz, directions_xyz)
    attenuation = np.exp(-float(kappa) * path_length)
    values = float(boundary_inflow_value) * attenuation + float(ib_value) * (1.0 - attenuation)
    return np.asarray(values, dtype=np.float64), np.asarray(path_length, dtype=np.float64)


def evaluate_directional_reference_ray_integral(
    points_xyz: np.ndarray,
    directions_xyz: np.ndarray,
    *,
    kappa: float,
    ib_value: float,
    boundary_inflow_value: float = 0.0,
    num_steps: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the constant-medium pure-absorption reference by line integral."""
    if num_steps <= 0:
        raise ValueError("num_steps must be positive.")
    path_length = backward_path_length_unit_cube(points_xyz, directions_xyz)
    values = np.empty_like(path_length, dtype=np.float64)
    source_term = float(kappa) * float(ib_value)
    boundary_inflow = float(boundary_inflow_value)
    for idx, length in enumerate(path_length):
        if length <= 0.0:
            values[idx] = boundary_inflow
            continue
        dtau = float(length) / float(num_steps)
        tau = (np.arange(num_steps, dtype=np.float64) + 0.5) * dtau
        integrand = source_term * np.exp(-float(kappa) * tau)
        values[idx] = boundary_inflow * np.exp(-float(kappa) * float(length)) + np.sum(
            integrand * dtau
        )
    return values, np.asarray(path_length, dtype=np.float64)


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
    ib_value = _blackbody_value(
        case_config=case_config,
        wavelength_nm=float(wavelength_nm),
        radiance_mode=str(radiance_mode),
    )
    source_term_value = float(benchmark_config.kappa) * float(ib_value)

    if benchmark_config.reference_type == "analytic":
        values, path_length = evaluate_directional_reference_analytic(
            points_xyz,
            directions_xyz,
            kappa=float(benchmark_config.kappa),
            ib_value=ib_value,
            boundary_inflow_value=0.0,
        )
    elif benchmark_config.reference_type == "ray_integral":
        values, path_length = evaluate_directional_reference_ray_integral(
            points_xyz,
            directions_xyz,
            kappa=float(benchmark_config.kappa),
            ib_value=ib_value,
            boundary_inflow_value=0.0,
            num_steps=int(num_steps),
        )
    else:
        raise ValueError(
            f"Unsupported reference_type '{benchmark_config.reference_type}' for Stage 2A."
        )

    notes = [
        "Independent reference does not use the PINN inference path.",
        "Stage 2A scope is restricted to pure absorption, known constant kappa, sigma_s = 0, and cold/vacuum inflow.",
        "Reference directions prefer explicit dir_x/dir_y/dir_z and use theta/phi only as a consistency audit.",
    ]
    if direction_source == "theta_phi":
        notes.append("Explicit dir_x/dir_y/dir_z were unavailable; theta/phi directions were used directly.")

    return ReferenceBuildResult(
        values=np.asarray(values, dtype=np.float64),
        path_length=np.asarray(path_length, dtype=np.float64),
        reference_type=str(benchmark_config.reference_type),
        reference_name=str(benchmark_config.reference_name),
        ib_value=float(ib_value),
        source_term_value=float(source_term_value),
        direction_source=direction_source,
        direction_consistency=direction_consistency,
        notes=notes,
    )
