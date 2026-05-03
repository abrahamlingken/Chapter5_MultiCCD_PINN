# Derived from: Chapter4_Implementation_Archive/Current/Evaluation/generate_chapter4_thesis_figures.py::infer_intensity_points
"""Reusable explicit intensity-point inference helper for Chapter 5.

This function is the public query entry point for directional intensity
evaluation in Stage 1B/1B.1 and later Stage 1C CCD work. The expected coordinate
order is always ``(x, y, z, theta, phi)``.
"""

from __future__ import annotations

import numpy as np
import torch


def infer_intensity_points(
    model, coords: np.ndarray, device: torch.device, batch_size: int = 4096
) -> np.ndarray:
    """Infer intensity values at explicit ``(x, y, z, theta, phi)`` coordinates.

    Args:
        model: Torch model mapping ``[N, 5]`` inputs to scalar intensity outputs.
        coords: Array with shape ``[N, 5]`` in the order
            ``(x, y, z, theta, phi)``.
        device: Torch device used for evaluation.
        batch_size: Maximum batch size for forward inference.

    Returns:
        A one-dimensional ``numpy.ndarray`` with shape ``[N]`` corresponding to
        the input row order ``(x, y, z, theta, phi)``.
    """
    coords = np.ascontiguousarray(coords, dtype=np.float32)
    if coords.ndim != 2 or coords.shape[1] != 5:
        raise ValueError("coords must have shape [N, 5] for (x, y, z, theta, phi).")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    was_training = bool(getattr(model, "training", False))
    model = model.to(device)
    model.eval()
    output = np.empty(coords.shape[0], dtype=np.float64)
    try:
        with torch.no_grad():
            for start in range(0, coords.shape[0], batch_size):
                end = min(start + batch_size, coords.shape[0])
                batch = torch.tensor(coords[start:end], dtype=torch.float32, device=device)
                output[start:end] = model(batch).detach().cpu().numpy().reshape(-1)
    finally:
        if was_training:
            model.train()
    return output
