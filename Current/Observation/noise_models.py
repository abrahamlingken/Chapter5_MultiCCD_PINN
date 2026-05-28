# New file for: Chapter5_MultiCCD_PINN scaffold
"""Noise models and lightweight measurement serialization for Chapter 5."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def add_multiplicative_gaussian_noise(
    I_exa, sigma_percent: float, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Apply multiplicative Gaussian noise to an exact intensity array.

    The implemented form follows the requested scaffold equation:

        I_mea = I_exa * (1 + mu * sigma_percent / 2.576)

    Practical convention:
        If ``sigma_percent >= 1``, it is interpreted as a percentage value
        (for example ``5`` means 5%) and converted to ``0.05`` internally.
    """
    I_exa = np.asarray(I_exa, dtype=np.float64)
    if I_exa.ndim == 0:
        raise ValueError("I_exa must be an array-like object with at least one element.")
    if sigma_percent < 0:
        raise ValueError("sigma_percent must be non-negative.")

    sigma_fraction = float(sigma_percent)
    if sigma_fraction >= 1.0:
        sigma_fraction /= 100.0
    if rng is None:
        rng = np.random.default_rng()
    mu = rng.standard_normal(size=I_exa.shape)
    return I_exa * (1.0 + mu * sigma_fraction / 2.576)


def save_measurement_pair(I_exa, I_mea, out_path, meta: dict | None = None) -> Path:
    """Save an exact/noisy intensity pair to a compressed NPZ file."""
    I_exa = np.asarray(I_exa, dtype=np.float64)
    I_mea = np.asarray(I_mea, dtype=np.float64)
    if I_exa.shape != I_mea.shape:
        raise ValueError("I_exa and I_mea must share the same shape.")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_json = json.dumps(meta or {}, ensure_ascii=False)
    np.savez_compressed(out_path, I_exa=I_exa, I_mea=I_mea, meta_json=meta_json)
    return out_path
