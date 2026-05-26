"""Single-band blackbody-radiance to temperature recovery helpers."""

from __future__ import annotations

import numpy as np

from Current.EquationModels.RadTrans3D_ThermalSingleBand import (
    RadTrans3D_ThermalSingleBandPhysics,
)


def blackbody_reference_scale(
    *,
    wavelength_nm: float,
    reference_temperature_k: float,
) -> float:
    physics = RadTrans3D_ThermalSingleBandPhysics(
        wavelength_nm=float(wavelength_nm),
        temperature_default_k=float(reference_temperature_k),
        sigma_s_lambda_default=0.0,
        radiance_mode="scientific",
        dev=None,
    )
    scale = physics.blackbody_radiance_lambda(
        reference_temperature_k,
        wavelength_nm=float(wavelength_nm),
        unit_mode="scientific",
    )
    return float(scale.detach().cpu().item())


def physical_ib_to_temperature(
    ib_values: np.ndarray,
    *,
    wavelength_nm: float,
    clip_min: float = 1.0e-18,
) -> np.ndarray:
    values = np.asarray(ib_values, dtype=np.float64)
    wavelength_m = float(wavelength_nm) * 1.0e-9
    clipped = np.clip(values, clip_min, None)
    numerator = RadTrans3D_ThermalSingleBandPhysics.PLANCK_C1 / (wavelength_m**5)
    denom = np.log1p(numerator / clipped)
    temperature = RadTrans3D_ThermalSingleBandPhysics.PLANCK_C2 / (wavelength_m * denom)
    return temperature.astype(np.float64, copy=False)


def ib_to_temperature(
    ib_values: np.ndarray,
    *,
    wavelength_nm: float,
    radiance_mode: str,
    reference_temperature_k: float,
    clip_min: float = 1.0e-18,
) -> np.ndarray:
    values = np.asarray(ib_values, dtype=np.float64)
    if radiance_mode == "scientific":
        physical = values
    elif radiance_mode == "normalized":
        reference_scale = blackbody_reference_scale(
            wavelength_nm=float(wavelength_nm),
            reference_temperature_k=float(reference_temperature_k),
        )
        physical = values * reference_scale
    else:
        raise ValueError("radiance_mode must be 'scientific' or 'normalized'.")
    return physical_ib_to_temperature(
        physical,
        wavelength_nm=float(wavelength_nm),
        clip_min=float(clip_min),
    )
