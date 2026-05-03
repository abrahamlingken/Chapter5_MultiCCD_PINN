# New file for: Chapter5_MultiCCD_PINN Stage 1C.A
"""Stage 1C observation-contract tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Current.Configs.camera_presets import get_camera_preset  # noqa: E402
from Current.Evaluation.generate_ccd_synthetic_dataset import _camera_configs_from_preset  # noqa: E402
from Current.Observation.ccd_geometry import build_ccd_observation_set  # noqa: E402
from Current.Utils.io_formats import STAGE1C_OBSERVATION_FIELDS  # noqa: E402


def test_camera_preset_information_ladder_loads() -> None:
    low = get_camera_preset("FP_LOW_INFO_4CAM_16x16")
    mid = get_camera_preset("FP_MID_INFO_8CAM_24x24")
    high = get_camera_preset("FP_HIGH_INFO_12CAM_32x32")
    assert low.information_tier == "low"
    assert mid.information_tier == "mid"
    assert high.information_tier == "high"
    assert mid.n_cameras > low.n_cameras
    assert high.n_cameras > mid.n_cameras
    assert high.resolution_nx > mid.resolution_nx > low.resolution_nx


def test_geometry_isolated_camera_preset_family_loads() -> None:
    low = get_camera_preset("GI_LOW_INFO_4CAM_16x16")
    mid = get_camera_preset("GI_MID_INFO_8CAM_24x24")
    high = get_camera_preset("GI_HIGH_INFO_12CAM_32x32")
    assert low.geometry_family == "gi_fixed_equatorial_ring"
    assert mid.geometry_family == low.geometry_family
    assert high.geometry_family == low.geometry_family
    assert low.surface_coverage_policy == mid.surface_coverage_policy == high.surface_coverage_policy
    assert low.fov_deg == mid.fov_deg == high.fov_deg
    assert low.n_cameras < mid.n_cameras < high.n_cameras
    assert low.resolution_nx < mid.resolution_nx < high.resolution_nx


def test_stage1c_observation_rows_are_complete_and_outgoing() -> None:
    preset = get_camera_preset("FP_LOW_INFO_4CAM_16x16")
    observation = build_ccd_observation_set(
        _camera_configs_from_preset(preset),
        wavelength_nm=preset.wavelength_nm,
        preset_name=preset.preset_name,
        case_name="TH_A_PureAbsorption",
    )
    for field in STAGE1C_OBSERVATION_FIELDS:
        assert field in observation
    assert observation["query_coords"].shape[1] == 5
    assert observation["query_coords"].shape[0] == observation["ray_id"].shape[0]
    assert np.array_equal(observation["ray_id"], np.arange(observation["ray_id"].shape[0]))

    dot_outward = (
        observation["dir_x"] * observation["normal_x"]
        + observation["dir_y"] * observation["normal_y"]
        + observation["dir_z"] * observation["normal_z"]
    )
    assert np.all(dot_outward > 0.0)
    assert np.all(observation["preset_name"] == preset.preset_name)
    assert np.all(observation["case_name"] == "TH_A_PureAbsorption")
