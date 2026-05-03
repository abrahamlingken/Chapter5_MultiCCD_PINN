"""Stage 2A path-length geometry smoke tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Current.Utils.path_length_geometry import (  # noqa: E402
    backward_path_length_unit_cube,
    ray_box_exit_distance_unit_cube,
)


def test_backward_path_length_matches_axis_aligned_cases() -> None:
    points = np.array([[0.6, 0.3, 0.4], [0.6, 0.3, 0.4]], dtype=np.float64)
    directions = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    length = backward_path_length_unit_cube(points, directions)
    assert length[0] == pytest.approx(0.6)
    assert length[1] == pytest.approx(0.4)


def test_forward_exit_distance_matches_axis_aligned_cases() -> None:
    points = np.array([[0.6, 0.3, 0.4], [0.6, 0.3, 0.4]], dtype=np.float64)
    directions = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    length = ray_box_exit_distance_unit_cube(points, directions)
    assert length[0] == pytest.approx(0.4)
    assert length[1] == pytest.approx(0.6)


def test_path_length_helpers_return_finite_values_for_oblique_direction() -> None:
    points = np.array([[1.0, 0.5, 0.5]], dtype=np.float64)
    directions = np.array([[1.0, 1.0, 0.0]], dtype=np.float64)
    backward = backward_path_length_unit_cube(points, directions)
    forward = ray_box_exit_distance_unit_cube(points, directions)
    assert np.isfinite(backward).all()
    assert np.isfinite(forward).all()
    assert backward[0] > 0.0
    assert forward[0] == pytest.approx(0.0, abs=1.0e-12)
