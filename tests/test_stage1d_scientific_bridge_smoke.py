"""Stage 1D.A scientific-bridge smoke tests."""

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


def test_stage1d_scientific_bridge_pilot_smoke() -> None:
    outdir = ROOT / ".pytest_tmp_stage1d_bridge"
    shutil.rmtree(outdir, ignore_errors=True)
    try:
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--camera-preset",
                "GI_BRIDGE_PILOT_2CAM_8x8",
                "--case",
                "TH_A_PureAbsorption",
                "--model-path",
                str(MODEL_RUN),
                "--model-load-preference",
                "state_dict",
                "--output-mode",
                "scientific_bridge_firstpass",
                "--contract-mode",
                "report_only",
                "--source-intensity-array",
                "raw",
                "--outdir",
                str(outdir),
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        for name in (
            "ray_table.npz",
            "I_exa.npy",
            "I_exa_raw.npy",
            "I_exa_normalized_source.npy",
            "metadata.json",
            "dataset_summary.json",
        ):
            assert (outdir / name).exists()
        metadata = json.loads((outdir / "metadata.json").read_text("utf-8"))
        summary = json.loads((outdir / "dataset_summary.json").read_text("utf-8"))
        i_exa = np.load(outdir / "I_exa.npy")
        i_exa_raw = np.load(outdir / "I_exa_raw.npy")
        normalized_source = np.load(outdir / "I_exa_normalized_source.npy")
        assert metadata["dataset_kind"] == "stage1d_a_scientific_bridge_pilot"
        assert metadata["preset_name"] == "GI_BRIDGE_PILOT_2CAM_8x8"
        assert metadata["radiance_mode"] == "scientific_bridge_firstpass"
        assert metadata["whether_noise_was_applied"] is False
        assert metadata["contract_mode"] == "report_only"
        assert metadata["source_intensity_array"] == "scientific_bridge"
        assert metadata["scientific_bridge_source_array"] == "raw"
        assert summary["dataset_kind"] == "stage1d_a_scientific_bridge_pilot"
        assert "scientific_bridge_min" in summary
        assert summary["number_of_cameras"] == 2
        assert summary["number_of_rays"] > 0
        assert np.allclose(normalized_source, i_exa_raw)
        assert np.allclose(i_exa, normalized_source * float(metadata["scientific_bridge_scale"]))
        assert np.isclose(summary["I_exa_mean"], float(np.mean(i_exa)))
    finally:
        shutil.rmtree(outdir, ignore_errors=True)
