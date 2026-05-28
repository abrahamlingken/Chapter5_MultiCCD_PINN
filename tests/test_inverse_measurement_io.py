from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Current.Utils.inverse_measurement_io import (
    _apply_inverse_noise,
    load_inverse_measurement_bundle,
)


def test_load_inverse_measurement_bundle_for_detector_high() -> None:
    bundle = load_inverse_measurement_bundle(
        case_name="TH_A_PureAbsorption",
        preset_name="GI_HIGH_INFO_12DET_40x40_FOV120_BOUNDARY",
        reference_name="REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL",
        noise_level=0.0,
        noise_seed=123,
    )
    assert bundle.measurements_clean.shape[0] == bundle.query_coords.shape[0]
    assert bundle.query_coords.shape[1] == 5
    assert bundle.metadata["reference_type"] == "ray_integral"


def test_noise_injection_changes_measurements_when_enabled() -> None:
    clean = load_inverse_measurement_bundle(
        case_name="TH_A_PureAbsorption",
        preset_name="GI_LOW_INFO_4DET_20x20_FOV120",
        reference_name="REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL",
        noise_level=0.0,
        noise_seed=123,
    )
    noisy = load_inverse_measurement_bundle(
        case_name="TH_A_PureAbsorption",
        preset_name="GI_LOW_INFO_4DET_20x20_FOV120",
        reference_name="REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL",
        noise_level=0.01,
        noise_seed=123,
    )
    assert clean.measurements_clean.shape == noisy.measurements_used.shape
    assert not (clean.measurements_clean == noisy.measurements_used).all()


def test_iid_multiplicative_gaussian_is_random_and_unbiased_in_expectation() -> None:
    values = np.ones(20_000, dtype=float)
    noisy, metadata = _apply_inverse_noise(
        values,
        ray_table={},
        noise_level=10,
        noise_seed=123,
        noise_model="iid_multiplicative_gaussian",
    )
    perturbation = noisy - values
    assert noisy.shape == values.shape
    assert abs(float(perturbation.mean())) < 0.003
    assert 0.09 < float(perturbation.std()) < 0.11
    assert metadata["iid_multiplicative_gaussian_sigma_fraction"] == 0.10
