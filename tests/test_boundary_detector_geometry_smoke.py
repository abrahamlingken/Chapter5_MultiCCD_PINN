# New file for: Chapter5_MultiCCD_PINN boundary-detector scaffold
"""Boundary detector geometry smoke tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Current.Configs.detector_presets import get_detector_preset
from Current.Observation.boundary_detector_geometry import (
    BoundaryDetectorConfig,
    build_boundary_detector_observation_set,
)


def _configs_from_preset(preset):
    return [
        BoundaryDetectorConfig(
            detector_id=index,
            point=tuple(point),
            outward_normal=tuple(normal),
            directions_nx=int(preset.directions_nx),
            directions_ny=int(preset.directions_ny),
            fov_deg=float(preset.fov_deg),
        )
        for index, (point, normal) in enumerate(zip(preset.detector_points, preset.outward_normals))
    ]


def test_build_boundary_detector_observation_set_smoke() -> None:
    preset = get_detector_preset("BD_LOW_INFO_4DET_20x20_FOV120")
    observation = build_boundary_detector_observation_set(
        _configs_from_preset(preset),
        wavelength_nm=preset.wavelength_nm,
        preset_name=preset.preset_name,
        case_name="TH_A_PureAbsorption",
    )
    assert observation["query_coords"].shape[1] == 5
    assert observation["query_coords"].shape[0] > 0
    assert np.all(observation["detector_id"] >= 0)
    assert np.all(observation["direction_id"] >= 0)
    assert np.allclose(
        observation["rb_x"][observation["surface_id"] == 0],
        0.0,
        atol=1.0e-12,
    )
    normals = np.column_stack(
        [observation["normal_x"], observation["normal_y"], observation["normal_z"]]
    )
    dirs = np.column_stack([observation["dir_x"], observation["dir_y"], observation["dir_z"]])
    assert np.all(np.einsum("ij,ij->i", normals, dirs) > 0.0)


def test_high_detector_preset_uses_three_z_levels() -> None:
    preset = get_detector_preset("GI_HIGH_INFO_12DET_40x40_FOV120_BOUNDARY")
    points = np.asarray(preset.detector_points, dtype=np.float64)
    assert points.shape == (12, 3)
    assert preset.n_detectors == 12
    assert np.allclose(np.unique(points[:, 2]), np.array([0.2, 0.5, 0.8], dtype=np.float64))


def test_high_detector_direction_sweep_changes_only_direction_resolution() -> None:
    base = get_detector_preset("GI_HIGH_INFO_12DET_40x40_FOV120_BOUNDARY")
    for direction_n in (20, 30, 50):
        preset = get_detector_preset(
            f"GI_HIGH_INFO_12DET_{direction_n}x{direction_n}_FOV120_BOUNDARY"
        )
        assert preset.n_detectors == base.n_detectors == 12
        assert preset.detector_points == base.detector_points
        assert preset.outward_normals == base.outward_normals
        assert preset.wavelength_nm == base.wavelength_nm
        assert preset.fov_deg == base.fov_deg
        assert preset.directions_nx == direction_n
        assert preset.directions_ny == direction_n

        observation = build_boundary_detector_observation_set(
            _configs_from_preset(preset),
            wavelength_nm=preset.wavelength_nm,
            preset_name=preset.preset_name,
            case_name="TH_A_PureAbsorption",
        )
        assert observation["query_coords"].shape[0] == 12 * direction_n * direction_n


def test_high_detector_count_sweep_changes_only_detector_count() -> None:
    base = get_detector_preset("GI_HIGH_INFO_12DET_20x20_FOV120_BOUNDARY")
    base_points = set(base.detector_points)
    base_normals = set(base.outward_normals)
    for detector_count in (8, 4):
        preset = get_detector_preset(
            f"GI_HIGH_INFO_{detector_count}DET_20x20_FOV120_BOUNDARY"
        )
        assert preset.n_detectors == detector_count
        assert preset.directions_nx == base.directions_nx == 20
        assert preset.directions_ny == base.directions_ny == 20
        assert preset.wavelength_nm == base.wavelength_nm
        assert preset.fov_deg == base.fov_deg
        assert set(preset.detector_points).issubset(base_points)
        assert set(preset.outward_normals).issubset(base_normals)

        observation = build_boundary_detector_observation_set(
            _configs_from_preset(preset),
            wavelength_nm=preset.wavelength_nm,
            preset_name=preset.preset_name,
            case_name="TH_A_PureAbsorption",
        )
        assert observation["query_coords"].shape[0] == detector_count * 20 * 20


def test_gao_fig65_numbered_combinations_match_thesis_groups() -> None:
    expected_counts = {
        "GAO_FIG65_CCD123_40x40_FOV120_BOUNDARY": 3,
        "GAO_FIG65_CCD25_40x40_FOV120_BOUNDARY": 2,
        "GAO_FIG65_CCD1346_40x40_FOV120_BOUNDARY": 4,
        "GAO_FIG65_CCD25811_40x40_FOV120_BOUNDARY": 4,
        "GAO_FIG65_CCD1346791012_40x40_FOV120_BOUNDARY": 8,
        "GAO_FIG65_CCDALL12_40x40_FOV120_BOUNDARY": 12,
    }
    for preset_name, expected_count in expected_counts.items():
        preset = get_detector_preset(preset_name)
        assert preset.n_detectors == expected_count
        assert preset.directions_nx == preset.directions_ny == 40
        observation = build_boundary_detector_observation_set(
            _configs_from_preset(preset),
            wavelength_nm=preset.wavelength_nm,
            preset_name=preset.preset_name,
            case_name="TH_A_PureAbsorption",
        )
        assert observation["query_coords"].shape[0] == expected_count * 40 * 40

    center = get_detector_preset("GAO_FIG65_CCD25811_40x40_FOV120_BOUNDARY")
    center_points = np.asarray(center.detector_points, dtype=np.float64)
    assert np.allclose(center_points[:, 2], 0.5)

    dynamic = get_detector_preset("GAO_FIG65_CCD1346791012_30x30_FOV120_BOUNDARY")
    assert dynamic.n_detectors == 8
    assert dynamic.directions_nx == dynamic.directions_ny == 30
