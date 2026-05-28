from __future__ import annotations

import numpy as np


def safe_relative_l2(
    delta: np.ndarray,
    reference: np.ndarray,
    *,
    atol: float = 1.0e-12,
) -> float | None:
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    delta = np.asarray(delta, dtype=np.float64).reshape(-1)
    reference_norm = float(np.linalg.norm(reference))
    delta_norm = float(np.linalg.norm(delta))
    if reference_norm > float(atol):
        return float(delta_norm / reference_norm)
    if delta_norm <= float(atol):
        return 0.0
    return None


def relative_error_statistics(
    predicted: np.ndarray,
    reference: np.ndarray,
    *,
    atol: float = 1.0e-12,
) -> dict[str, float | int | None]:
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1)
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    if predicted.shape != reference.shape:
        raise ValueError("predicted and reference must have the same shape.")
    diff = predicted - reference
    valid_mask = np.abs(reference) > float(atol)
    valid_count = int(np.count_nonzero(valid_mask))
    valid_fraction = float(valid_count / max(1, int(reference.size)))

    if valid_count > 0:
        valid_diff = diff[valid_mask]
        valid_ref = reference[valid_mask]
        relative_error = np.abs(valid_diff) / np.abs(valid_ref)
        relative_square = np.square(valid_diff / valid_ref)
        mean_relative_error: float | None = float(np.mean(relative_error))
        max_relative_error: float | None = float(np.max(relative_error))
        relative_rmse: float | None = float(np.sqrt(np.mean(relative_square)))
    elif float(np.linalg.norm(diff)) <= float(atol):
        mean_relative_error = 0.0
        max_relative_error = 0.0
        relative_rmse = 0.0
    else:
        mean_relative_error = None
        max_relative_error = None
        relative_rmse = None

    return {
        "mean_relative_error": mean_relative_error,
        "max_relative_error": max_relative_error,
        "relative_rmse": relative_rmse,
        "relative_error_valid_count": valid_count,
        "relative_error_valid_fraction": valid_fraction,
    }
