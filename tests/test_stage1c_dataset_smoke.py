# New file for: Chapter5_MultiCCD_PINN Stage 1C.A
"""Stage 1C restricted first-pass dataset smoke tests."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "Current" / "Evaluation" / "generate_ccd_synthetic_dataset.py"
MODEL_RUN = ROOT / "Results" / "Chapter5_Forward_SlightlyStronger" / "TH_A" / "smoke"


def test_stage1c_dataset_cli_help() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "--camera-preset" in result.stdout
    assert "--allow-firstpass-noise" in result.stdout


def test_stage1c_dataset_generation_smoke() -> None:
    outdir = ROOT / ".pytest_tmp_stage1c_dataset"
    shutil.rmtree(outdir, ignore_errors=True)
    try:
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--camera-preset",
                "FP_LOW_INFO_4CAM_16x16",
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
        assert (outdir / "ray_table.npz").exists()
        assert (outdir / "I_exa.npy").exists()
        assert (outdir / "I_exa_raw.npy").exists()
        assert (outdir / "metadata.json").exists()
        assert (outdir / "dataset_summary.json").exists()
        assert not (outdir / "I_mea_firstpass.npy").exists()

        metadata = json.loads((outdir / "metadata.json").read_text("utf-8"))
        summary = json.loads((outdir / "dataset_summary.json").read_text("utf-8"))
        ray_table = np.load(outdir / "ray_table.npz")
        I_exa = np.load(outdir / "I_exa.npy")

        assert metadata["source_model_artifact_type"] == "state_dict"
        assert metadata["case_name"] == "TH_A_PureAbsorption"
        assert metadata["preset_name"] == "FP_LOW_INFO_4CAM_16x16"
        assert metadata["radiance_mode"] == "normalized"
        assert metadata["dataset_kind"] == "stage1d_a_restricted_firstpass_i_exa"
        assert metadata["source_model_artifact"].startswith("Results/")
        assert metadata["contract_mode"] == "report_only"
        assert metadata["source_intensity_array"] == "raw"
        assert summary["number_of_rays"] == int(I_exa.shape[0])
        assert ray_table["ray_id"].shape[0] == I_exa.shape[0]
        assert summary["whether_noise_was_applied"] is False
        assert summary["noise_kind"] is None
        assert summary["noise_level"] is None
        assert "count_above_1" in summary
        assert "negative_prediction_fraction" in summary
        assert np.allclose(I_exa, np.load(outdir / "I_exa_raw.npy"))
    finally:
        shutil.rmtree(outdir, ignore_errors=True)


def test_stage1c_gi_low_info_dataset_generation_smoke() -> None:
    outdir = ROOT / ".pytest_tmp_stage1c_dataset_gi_low"
    shutil.rmtree(outdir, ignore_errors=True)
    try:
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--camera-preset",
                "GI_LOW_INFO_4CAM_16x16",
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
        summary = json.loads((outdir / "dataset_summary.json").read_text("utf-8"))
        assert summary["preset_name"] == "GI_LOW_INFO_4CAM_16x16"
        assert summary["geometry_family"] == "gi_fixed_equatorial_ring"
        assert summary["surface_coverage_policy"] == "fixed_equatorial_ring_side_coverage"
        assert summary["number_of_cameras"] == 4
        assert summary["number_of_rays"] > 0
        assert summary["contract_mode"] == "report_only"
        assert summary["source_intensity_array"] == "raw"
    finally:
        shutil.rmtree(outdir, ignore_errors=True)
