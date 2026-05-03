"""Stage 2A.R reference crosscheck smoke tests."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Current.Evaluation.cross_validate_forward_references import (  # noqa: E402
    cross_validate_forward_references,
)
from Current.Utils.io_formats import save_json  # noqa: E402


def test_cross_validate_forward_references_writes_outputs() -> None:
    tmp_root = ROOT / ".pytest_tmp_stage2a_r_crosscheck"
    shutil.rmtree(tmp_root, ignore_errors=True)
    tmp_root.mkdir(parents=True, exist_ok=True)
    try:
        analytic_dir = tmp_root / "analytic"
        ray_dir = tmp_root / "ray"
        analytic_dir.mkdir(parents=True, exist_ok=True)
        ray_dir.mkdir(parents=True, exist_ok=True)
        np.save(analytic_dir / "I_ref.npy", np.array([0.8, 0.7], dtype=np.float64))
        np.save(ray_dir / "I_ref.npy", np.array([0.800001, 0.699999], dtype=np.float64))
        np.save(analytic_dir / "path_length.npy", np.array([0.3, 0.6], dtype=np.float64))
        np.save(ray_dir / "path_length.npy", np.array([0.3, 0.6], dtype=np.float64))
        save_json(
            {
                "case_name": "TH_A_PureAbsorption",
                "preset_name": "GI_LOW_INFO_4CAM_16x16",
                "reference_name": "REF_PURE_ABS_UNIT_CUBE_CONSTANT",
            },
            analytic_dir / "reference_metadata.json",
        )
        save_json(
            {
                "case_name": "TH_A_PureAbsorption",
                "preset_name": "GI_LOW_INFO_4CAM_16x16",
                "reference_name": "REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL",
                "num_steps": 64,
            },
            ray_dir / "reference_metadata.json",
        )
        outdir = tmp_root / "out"
        summary = cross_validate_forward_references(
            SimpleNamespace(
                analytic_dir=str(analytic_dir),
                ray_integral_dir=str(ray_dir),
                outdir=str(outdir),
                tolerance_mean_abs_diff=1.0e-4,
                tolerance_max_abs_diff=1.0e-3,
            )
        )
        assert summary["pass_tolerance"] is True
        assert (outdir / "reference_crosscheck_analytic_vs_ray_integral.json").exists()
        assert (outdir / "reference_crosscheck_analytic_vs_ray_integral.csv").exists()
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
