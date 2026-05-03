"""Stage 1D.A semantic-consistency smoke tests."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GEN_SCRIPT = ROOT / "Current" / "Evaluation" / "generate_ccd_synthetic_dataset.py"
CHECK_SCRIPT = ROOT / "Current" / "Evaluation" / "check_stage1d_a_artifacts.py"
MODEL_RUN = ROOT / "Results" / "Chapter5_Forward_SlightlyStronger" / "TH_A" / "smoke"


def test_stage1d_i_exa_matches_declared_active_array() -> None:
    outdir = ROOT / ".pytest_tmp_stage1d_semantic"
    sweep_dir = ROOT / ".pytest_tmp_stage1d_semantic_sweep"
    shutil.rmtree(outdir, ignore_errors=True)
    shutil.rmtree(sweep_dir, ignore_errors=True)
    try:
        result = subprocess.run(
            [
                sys.executable,
                str(GEN_SCRIPT),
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
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        metadata = json.loads((outdir / "metadata.json").read_text("utf-8"))
        summary = json.loads((outdir / "dataset_summary.json").read_text("utf-8"))
        i_exa = np.load(outdir / "I_exa.npy")
        i_exa_contracted = np.load(outdir / "I_exa_contracted.npy")
        assert metadata["source_intensity_array"] == "contracted"
        assert summary["source_intensity_array"] == "contracted"
        assert np.allclose(i_exa, i_exa_contracted)

        sweep_payload = {
            "rows": [summary],
            "noise_rows": [],
        }
        sweep_dir.mkdir(parents=True, exist_ok=True)
        (sweep_dir / "sweep_summary.json").write_text(
            json.dumps(sweep_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        check = subprocess.run(
            [
                sys.executable,
                str(CHECK_SCRIPT),
                "--dataset-dirs",
                str(outdir.relative_to(ROOT)).replace("\\", "/"),
                "--sweep-summary",
                str((sweep_dir / "sweep_summary.json").relative_to(ROOT)).replace("\\", "/"),
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert check.returncode == 0, check.stderr + "\n" + check.stdout
        assert "semantic_consistency_check = PASS" in check.stdout
    finally:
        shutil.rmtree(outdir, ignore_errors=True)
        shutil.rmtree(sweep_dir, ignore_errors=True)
