from __future__ import annotations

import numpy as np
import pytest
import sys
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Current.EquationModels.RadTrans3D_ThermalSingleBand import (
    RadTrans3D_ThermalSingleBandPhysics,
)
from Current.Solvers.Inverse.temperature_recovery_single_band import ib_to_temperature


def test_inverse_planck_round_trip_for_normalized_radiance() -> None:
    physics = RadTrans3D_ThermalSingleBandPhysics(
        wavelength_nm=560.0,
        temperature_default_k=1800.0,
        sigma_s_lambda_default=0.0,
        radiance_mode="normalized",
        normalized_reference_temperature_k=1800.0,
        dev=torch.device("cpu"),
    )
    temperatures = torch.tensor([1450.0, 1600.0, 1750.0], dtype=torch.float32)
    ib_normalized = physics.blackbody_radiance_lambda(temperatures, unit_mode="normalized")
    recovered = ib_to_temperature(
        ib_normalized.detach().cpu().numpy(),
        wavelength_nm=560.0,
        radiance_mode="normalized",
        reference_temperature_k=1800.0,
    )
    np.testing.assert_allclose(recovered, temperatures.numpy(), rtol=1.0e-5, atol=1.0e-3)


def test_inverse_planck_rejects_unsupported_mode() -> None:
    with pytest.raises(ValueError):
        ib_to_temperature(
            np.array([0.1], dtype=np.float64),
            wavelength_nm=560.0,
            radiance_mode="bad_mode",
            reference_temperature_k=1800.0,
        )
