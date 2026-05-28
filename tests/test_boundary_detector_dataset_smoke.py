# New file for: Chapter5_MultiCCD_PINN boundary-detector scaffold
"""Boundary detector dataset-generation smoke test."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "Current" / "Evaluation" / "generate_ccd_synthetic_dataset.py"
MODEL_RUN = ROOT / "Results" / "Chapter5_Forward_SlightlyStronger" / "TH_A" / "smoke"


def test_boundary_detector_dataset_generation_smoke() -> None:
    if not MODEL_RUN.exists():
        pytest.skip(
            "local forward PINN checkpoint is not part of the curated GitHub context"
        )

    outdir = ROOT / ".pytest_tmp_boundary_detector_dataset"
    shutil.rmtree(outdir, ignore_errors=True)
    try:
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--observation-backend",
                "boundary_detector",
                "--detector-preset",
                "BD_LOW_INFO_4DET_20x20_FOV120",
                "--case",
                "TH_A_PureAbsorption",
                "--model-path",
                str(MODEL_RUN),
                "--model-load-preference",
                "state_dict",
                "--outdir",
                str(outdir),
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        metadata = json.loads((outdir / "metadata.json").read_text("utf-8"))
        summary = json.loads((outdir / "dataset_summary.json").read_text("utf-8"))
        assert metadata["observation_backend"] == "boundary_detector"
        assert metadata["sensor_kind"] == "boundary_detector"
        assert metadata["number_of_detectors"] == 4
        assert metadata["camera_preset"] is None
        assert metadata["detector_preset"]["preset_name"] == "BD_LOW_INFO_4DET_20x20_FOV120"
        assert summary["number_of_detectors"] == 4
        assert summary["number_of_rays"] > 0
    finally:
        shutil.rmtree(outdir, ignore_errors=True)
