"""Minimal unit-cube path-length geometry helpers for Stage 2A."""

from __future__ import annotations

import numpy as np


def _normalize_directions(directions_xyz: np.ndarray) -> np.ndarray:
    directions = np.asarray(directions_xyz, dtype=np.float64)
    if directions.ndim != 2 or directions.shape[1] != 3:
        raise ValueError("directions_xyz must have shape [N, 3].")
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    if np.any(norms <= 1.0e-14):
        raise ValueError("Encountered a zero-length direction vector.")
    return directions / norms


def ray_box_exit_distance_unit_cube(
    points_xyz: np.ndarray,
    directions_xyz: np.ndarray,
    *,
    eps: float = 1.0e-14,
) -> np.ndarray:
    """Return forward exit distance from ``points_xyz`` along ``directions_xyz``.

    The geometry is the unit cube ``[0, 1]^3``. Points may lie inside the cube
    or on its boundary. Directions are normalized internally.
    """
    points = np.asarray(points_xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_xyz must have shape [N, 3].")
    directions = _normalize_directions(directions_xyz)
    if directions.shape != points.shape:
        raise ValueError("points_xyz and directions_xyz must share the same shape.")

    positive = directions > eps
    negative = directions < -eps

    candidates = np.full_like(directions, np.inf, dtype=np.float64)
    candidates[positive] = (1.0 - points[positive]) / directions[positive]
    candidates[negative] = (0.0 - points[negative]) / directions[negative]

    distance = np.min(candidates, axis=1)
    distance = np.where(np.isfinite(distance), distance, 0.0)
    return np.maximum(distance, 0.0)


def backward_path_length_unit_cube(
    points_xyz: np.ndarray,
    directions_xyz: np.ndarray,
    *,
    eps: float = 1.0e-14,
) -> np.ndarray:
    """Return backward path length to the upstream boundary in the unit cube.

    For a point ``r`` and outgoing direction ``s``, this function returns the
    distance traveled when following ``-s`` until the ray reaches the upstream
    boundary of ``[0, 1]^3``.
    """
    return ray_box_exit_distance_unit_cube(
        np.asarray(points_xyz, dtype=np.float64),
        -_normalize_directions(directions_xyz),
        eps=eps,
    )
