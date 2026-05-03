# New file for: Chapter5_MultiCCD_PINN scaffold
"""CCD geometry smoke tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Current.Observation.ccd_geometry import CameraConfig, build_ccd_observation_set


def test_build_ccd_observation_set_hits_unit_cube() -> None:
    camera = CameraConfig(
        camera_id=1,
        position=(1.8, 0.5, 0.5),
        look_dir=(-1.3, 0.0, 0.0),
        resolution_nx=6,
        resolution_ny=4,
        fov_deg=90.0,
    )
    observation = build_ccd_observation_set([camera])
    assert observation["query_coords"].shape[1] == 5
    assert observation["query_coords"].shape[0] > 0
    assert np.all(observation["rb_x"] >= -1.0e-12)
    assert np.all(observation["rb_x"] <= 1.0 + 1.0e-12)
    assert np.all(observation["rb_y"] >= -1.0e-12)
    assert np.all(observation["rb_y"] <= 1.0 + 1.0e-12)
    assert np.all(observation["rb_z"] >= -1.0e-12)
    assert np.all(observation["rb_z"] <= 1.0 + 1.0e-12)
