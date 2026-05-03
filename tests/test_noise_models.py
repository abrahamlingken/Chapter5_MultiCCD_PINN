# New file for: Chapter5_MultiCCD_PINN scaffold
"""Noise-model tests for the Chapter 5 scaffold."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Current.Observation.noise_models import (
    add_multiplicative_gaussian_noise,
    save_measurement_pair,
)


def test_noise_shape_and_save() -> None:
    I_exa = np.array([1.0, 0.5, 0.25], dtype=np.float64)
    rng = np.random.default_rng(123)
    I_mea = add_multiplicative_gaussian_noise(I_exa, sigma_percent=5.0, rng=rng)
    assert I_mea.shape == I_exa.shape
    temp_root = ROOT / ".pytest_tmp_io"
    temp_root.mkdir(parents=True, exist_ok=True)
    out_path = save_measurement_pair(
        I_exa,
        I_mea,
        temp_root / "measurement_pair.npz",
        meta={"sigma_percent": 5.0},
    )
    payload = np.load(out_path)
    assert np.allclose(payload["I_exa"], I_exa)
    assert payload["I_mea"].shape == I_exa.shape
