# New file for: Chapter5_MultiCCD_PINN Stage 1B.1
"""Directional pure-absorption reference smoke tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import shutil
import json
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Current.Evaluation.validate_directional_pure_absorption_reference import (  # noqa: E402
    compute_directional_reference_intensity,
    directions_from_angles,
    run_validation,
    unit_cube_backward_path_length,
)


def test_unit_cube_backward_path_length_matches_simple_axis_cases() -> None:
    points = np.array([[0.6, 0.3, 0.4], [0.6, 0.3, 0.4]], dtype=np.float64)
    directions = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    path_length = unit_cube_backward_path_length(points, directions)
    assert path_length[0] == pytest.approx(0.6)
    assert path_length[1] == pytest.approx(0.4)


def test_directions_from_angles_returns_expected_cartesian_direction() -> None:
    theta = np.array([0.5 * np.pi], dtype=np.float64)
    phi = np.array([0.0], dtype=np.float64)
    directions = directions_from_angles(theta, phi)
    assert directions.shape == (1, 3)
    assert directions[0, 0] == pytest.approx(1.0, abs=1.0e-12)
    assert directions[0, 1] == pytest.approx(0.0, abs=1.0e-12)
    assert directions[0, 2] == pytest.approx(0.0, abs=1.0e-12)


def test_directional_reference_analytic_matches_fine_ray_integral_in_normalized_mode() -> None:
    query = np.array([[0.6, 0.3, 0.4, 0.5 * np.pi, 0.0]], dtype=np.float64)
    analytic = compute_directional_reference_intensity(
        query,
        kappa_lambda=2.0,
        temperature_k=1800.0,
        wavelength_nm=560.0,
        radiance_mode="normalized",
        reference_method="analytic",
    )
    ray_integral = compute_directional_reference_intensity(
        query,
        kappa_lambda=2.0,
        temperature_k=1800.0,
        wavelength_nm=560.0,
        radiance_mode="normalized",
        reference_method="ray_integral",
        num_steps=4096,
    )
    assert analytic.shape == (1,)
    assert ray_integral.shape == (1,)
    assert analytic[0] == pytest.approx(ray_integral[0], rel=5.0e-5, abs=5.0e-6)


def test_run_validation_writes_reference_artifacts_without_model() -> None:
    tmp_path = ROOT / ".pytest_tmp_directional_reference"
    shutil.rmtree(tmp_path, ignore_errors=True)
    tmp_path.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(
        case_name="TH_A_PureAbsorption",
        num_points=4,
        seed=7,
        margin=0.15,
        kappa=5.0,
        sigma_s=0.0,
        temperature_k=1800.0,
        wavelength_nm=560.0,
        radiance_mode="normalized",
        reference_method="analytic",
        num_steps=256,
        model_path=None,
        outdir=str(tmp_path),
    )
    try:
        summary = run_validation(args)
        assert summary["whether_model_comparison_was_run"] is False
        assert summary["case_name"] == "TH_A_PureAbsorption"
        assert summary["sigma_s"] == pytest.approx(0.0)
        assert summary["whether_query_points_reused"] is False
        assert summary["whether_reference_reused"] is False
        assert (tmp_path / "query_points.npy").exists()
        assert (tmp_path / "reference_I.npy").exists()
        assert (tmp_path / "validation_summary.json").exists()
        assert (tmp_path / "model_comparison_status.json").exists()
        status = json.loads((tmp_path / "model_comparison_status.json").read_text("utf-8"))
        assert status["comparison_attempted"] is False
        assert status["comparison_completed"] is False
        assert status["blocker_present"] is False
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)
