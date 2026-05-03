# New file for: Chapter5_MultiCCD_PINN scaffold
"""Lightweight smoke validation for the Chapter 5 thermal forward scaffold."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Configs.camera_presets import get_camera_preset  # noqa: E402
    from Current.Observation.ccd_geometry import (  # noqa: E402
        CameraConfig,
        build_ccd_observation_set,
    )
    from Current.Observation.noise_models import (  # noqa: E402
        add_multiplicative_gaussian_noise,
    )
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Configs.camera_presets import get_camera_preset  # noqa: E402
    from Current.Observation.ccd_geometry import (  # noqa: E402
        CameraConfig,
        build_ccd_observation_set,
    )
    from Current.Observation.noise_models import (  # noqa: E402
        add_multiplicative_gaussian_noise,
    )


def run_smoke() -> dict[str, object]:
    """Run a minimal smoke check without training or heavy solves."""
    preset = get_camera_preset("CCD560_8CAM_40x40_FOV120")
    camera = CameraConfig(
        camera_id=0,
        position=tuple(preset.camera_positions[0]),
        look_dir=tuple(preset.camera_look_dirs[0]),
        resolution_nx=4,
        resolution_ny=4,
        fov_deg=preset.fov_deg,
        notes="Smoke-test camera derived from preset.",
    )
    observation = build_ccd_observation_set([camera])
    noise_demo = add_multiplicative_gaussian_noise(
        np.array([1.0, 0.5, 0.25], dtype=np.float64),
        sigma_percent=5.0,
        rng=np.random.default_rng(0),
    )
    return {
        "camera_preset": preset.preset_name,
        "n_rays": int(observation["query_coords"].shape[0]),
        "noise_preview": noise_demo.tolist(),
    }


def main() -> int:
    """CLI entry point for the smoke validation."""
    print(json.dumps(run_smoke(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
