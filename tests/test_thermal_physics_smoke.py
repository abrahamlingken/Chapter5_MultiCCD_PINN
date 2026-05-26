# New file for: Chapter5_MultiCCD_PINN Stage 1B
"""Stage 1B thermal-physics smoke tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Current.EquationModels.RadTrans3D_ThermalSingleBand import (  # noqa: E402
    RadTrans3D_ThermalSingleBandPhysics,
)
from Current.Configs.forward_quality import get_forward_quality_preset  # noqa: E402


class AffineModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(5, 1)
        with torch.no_grad():
            self.linear.weight.fill_(0.1)
            self.linear.bias.fill_(0.05)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.linear(inputs)


def test_blackbody_radiance_lambda_is_monotonic() -> None:
    physics = RadTrans3D_ThermalSingleBandPhysics(
        wavelength_nm=560.0,
        temperature_default_k=1200.0,
        n_theta=4,
        n_phi=8,
        dev=torch.device("cpu"),
    )
    temperatures = torch.tensor([300.0, 600.0, 900.0], dtype=torch.float32)
    radiance = physics.blackbody_radiance_lambda(temperatures, unit_mode="scientific")
    assert torch.isfinite(radiance).all()
    assert bool(torch.all(radiance[1:] > radiance[:-1]))


def test_default_temperature_field_matches_single_peak_parabolic_profile() -> None:
    physics = RadTrans3D_ThermalSingleBandPhysics(
        wavelength_nm=560.0,
        temperature_default_k=1800.0,
        n_theta=4,
        n_phi=8,
        dev=torch.device("cpu"),
    )
    x = torch.tensor([0.5, 0.0], dtype=torch.float32)
    y = torch.tensor([0.5, 0.0], dtype=torch.float32)
    z = torch.tensor([0.5, 0.0], dtype=torch.float32)
    temperature = physics.T_field(x, y, z)
    assert temperature[0].item() == pytest.approx(1800.0, rel=1.0e-6)
    assert temperature[1].item() == pytest.approx(1350.0, rel=1.0e-6)


def test_collocation_sobol_skip_changes_deterministic_block() -> None:
    physics = RadTrans3D_ThermalSingleBandPhysics(
        wavelength_nm=560.0,
        temperature_default_k=1800.0,
        n_theta=4,
        n_phi=8,
        dev=torch.device("cpu"),
    )
    base, _ = physics.generate_collocation_points(32, sampling_seed=42)
    same_seed, _ = physics.generate_collocation_points(32, sampling_seed=8210)
    shifted, _ = physics.generate_collocation_points(
        32, sampling_seed=42, sobol_skip=32
    )

    assert torch.equal(base, same_seed)
    assert not torch.equal(base, shifted)
    assert torch.max(torch.abs(base - shifted)).item() > 0.0


def test_scientific_and_normalized_radiance_modes_are_callable() -> None:
    physics = RadTrans3D_ThermalSingleBandPhysics(
        wavelength_nm=560.0,
        temperature_default_k=1200.0,
        radiance_mode="scientific",
        normalized_reference_temperature_k=1200.0,
        n_theta=4,
        n_phi=8,
        dev=torch.device("cpu"),
    )
    temperatures = torch.tensor([900.0, 1200.0], dtype=torch.float32)
    scientific = physics.blackbody_radiance_lambda(temperatures, unit_mode="scientific")
    normalized = physics.blackbody_radiance_lambda(temperatures, unit_mode="normalized")
    assert torch.isfinite(scientific).all()
    assert torch.isfinite(normalized).all()
    assert scientific.shape == normalized.shape
    assert normalized[1].item() == pytest.approx(1.0, rel=1.0e-6)


def test_forward_quality_preset_exposes_residual_weighting_policy() -> None:
    preset = get_forward_quality_preset("teacher")
    policy = preset.residual_weighting
    assert preset.radiance_mode == "scientific"
    assert policy.lambda_rte_lbfgs >= policy.lambda_rte_adam
    assert policy.residual_scale_mode == "reference_source"
    assert not hasattr(policy, "training_scale_mode")


def test_compute_res_thermal_small_batch_returns_finite_values() -> None:
    physics = RadTrans3D_ThermalSingleBandPhysics(
        kappa_lambda_default=1.5,
        sigma_s_lambda_default=0.2,
        g_default=0.0,
        wavelength_nm=560.0,
        temperature_default_k=1200.0,
        n_theta=4,
        n_phi=8,
        dev=torch.device("cpu"),
    )
    model = AffineModel()
    coords = torch.tensor(
        [
            [0.25, 0.25, 0.25, 0.50, 0.20],
            [0.75, 0.30, 0.40, 1.10, 2.40],
        ],
        dtype=torch.float32,
    )
    residual = physics.compute_res_thermal(model, coords)
    assert residual.shape == (2,)
    assert torch.isfinite(residual).all()


def test_pure_absorption_residual_skips_scattering_integral() -> None:
    class NoScatteringPhysics(RadTrans3D_ThermalSingleBandPhysics):
        def compute_scattering_3d(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            raise AssertionError("Pure absorption residual should not evaluate scattering.")

    physics = NoScatteringPhysics(
        kappa_lambda_default=1.5,
        sigma_s_lambda_default=0.0,
        wavelength_nm=560.0,
        temperature_default_k=1200.0,
        n_theta=4,
        n_phi=8,
        dev=torch.device("cpu"),
    )
    model = AffineModel()
    coords = torch.tensor(
        [
            [0.25, 0.25, 0.25, 0.50, 0.20],
            [0.75, 0.30, 0.40, 1.10, 2.40],
        ],
        dtype=torch.float32,
    )
    residual = physics.compute_res_thermal(model, coords)
    assert residual.shape == (2,)
    assert torch.isfinite(residual).all()
