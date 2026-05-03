from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Current.Configs.forward_quality import get_forward_quality_preset
from Current.Configs.thermal_cases import get_thermal_case
from Current.EquationModels.RadTrans3D_ThermalSingleBand import (
    RadTrans3D_ThermalSingleBandPhysics,
)
from Current.Training.formal_forward_helpers import (
    SURFACE_ORDER,
    compute_boundary_normals_and_names,
    sample_surface_sdotn_balanced_boundary_batch,
)


def _build_physics():
    case_config = get_thermal_case("TH_A_PureAbsorption")
    preset = get_forward_quality_preset("formal_fixbc2")
    weighting = preset.residual_weighting
    return RadTrans3D_ThermalSingleBandPhysics(
        kappa_lambda_default=float(case_config.kappa_default),
        sigma_s_lambda_default=float(case_config.sigma_s_default),
        g_default=float(case_config.g_default),
        wavelength_nm=float(preset.wavelength_nm),
        temperature_default_k=float(case_config.temperature_default_k),
        n_theta=int(preset.n_theta),
        n_phi=int(preset.n_phi),
        dev=torch.device("cpu"),
        radiance_mode=str(preset.radiance_mode),
        normalized_reference_temperature_k=float(weighting.reference_temperature_k),
        radiance_scale_mode=str(weighting.radiance_scale_mode),
        source_scale_mode=str(weighting.source_scale_mode),
        residual_scale_mode=str(weighting.residual_scale_mode),
        reference_radiance_temperature_k=float(weighting.reference_temperature_k),
        explicit_radiance_scale=weighting.explicit_radiance_scale,
        explicit_source_scale=weighting.explicit_source_scale,
        explicit_residual_scale=weighting.explicit_residual_scale,
    )


def test_surface_sdotn_balanced_sampler_covers_all_faces():
    physics = _build_physics()
    preset = get_forward_quality_preset("formal_fixbc2")
    x_b, y_b, summary = sample_surface_sdotn_balanced_boundary_batch(
        physics=physics,
        n_boundary=120,
        sampling_seed=123,
        sdotn_bin_edges=preset.boundary_sdotn_bin_edges,
        oversample_factor=preset.boundary_sampling_oversample_factor,
    )
    assert x_b.shape[0] == 120
    assert y_b.shape[0] == 120
    assert set(summary["surface_counts"].keys()) == set(SURFACE_ORDER)
    assert all(summary["surface_counts"][name] > 0 for name in SURFACE_ORDER)
    assert sum(row["count"] for row in summary["s_dot_n_bin_counts"]) == 120


def test_generate_boundary_points_handles_counts_not_divisible_by_six():
    physics = _build_physics()
    x_b, y_b = physics.generate_boundary_points(131072, sampling_seed=123)
    assert x_b.shape[0] == 131072
    assert y_b.shape[0] == 131072
    normals, surface_names = compute_boundary_normals_and_names(
        x_b.detach().cpu().numpy()[:, :3]
    )
    assert normals.shape[0] == 131072
    assert set(surface_names.tolist()) == set(SURFACE_ORDER)
