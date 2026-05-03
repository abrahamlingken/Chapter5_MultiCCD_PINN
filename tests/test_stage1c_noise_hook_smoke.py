"""Stage 1C.C first-pass noise-hook smoke tests."""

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


def test_stage1c_noise_hook_generates_i_mea_firstpass() -> None:
    outdir = ROOT / ".pytest_tmp_stage1c_noise_hook"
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
                "--allow-firstpass-noise",
                "--noise-level",
                "0.01",
                "--noise-seed",
                "123",
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert (outdir / "I_mea_firstpass.npy").exists()

        metadata = json.loads((outdir / "metadata.json").read_text("utf-8"))
        summary = json.loads((outdir / "dataset_summary.json").read_text("utf-8"))
        i_exa = np.load(outdir / "I_exa.npy")
        i_mea = np.load(outdir / "I_mea_firstpass.npy")

        assert metadata["whether_noise_was_applied"] is True
        assert metadata["noise_kind"] == "multiplicative_gaussian_scaled_by_2.576"
        assert metadata["noise_level"] == 0.01
        assert metadata["i_mea_firstpass_path"].endswith("I_mea_firstpass.npy")
        assert summary["whether_noise_was_applied"] is True
        assert summary["noise_kind"] == "multiplicative_gaussian_scaled_by_2.576"
        assert summary["noise_level"] == 0.01
        assert i_exa.shape == i_mea.shape
    finally:
        shutil.rmtree(outdir, ignore_errors=True)
