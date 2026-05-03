"""Stage 1D.A noise-branch smoke tests."""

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


def test_stage1d_noise_branch_is_self_contained() -> None:
    outdir = ROOT / ".pytest_tmp_stage1d_noise_branch"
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
                "--contract-mode",
                "clip_01_firstpass",
                "--source-intensity-array",
                "auto",
                "--outdir",
                str(outdir),
                "--allow-firstpass-noise",
                "--noise-level",
                "0.01",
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
            "I_exa_contracted.npy",
            "I_mea_firstpass.npy",
            "metadata.json",
            "dataset_summary.json",
        ):
            assert (outdir / name).exists()
        metadata = json.loads((outdir / "metadata.json").read_text("utf-8"))
        summary = json.loads((outdir / "dataset_summary.json").read_text("utf-8"))
        i_exa = np.load(outdir / "I_exa.npy")
        i_exa_raw = np.load(outdir / "I_exa_raw.npy")
        i_exa_contracted = np.load(outdir / "I_exa_contracted.npy")
        assert metadata["whether_noise_was_applied"] is True
        assert metadata["source_intensity_array"] == "contracted"
        assert metadata["source_intensity_array_for_noise"] == "contracted"
        assert summary["whether_contracted_array_was_generated"] is True
        assert summary["noise_level"] == 0.01
        assert np.allclose(i_exa, i_exa_contracted)
        assert not np.allclose(i_exa, i_exa_raw)
    finally:
        shutil.rmtree(outdir, ignore_errors=True)
