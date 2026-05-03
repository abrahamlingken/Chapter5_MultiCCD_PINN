# New file for: Chapter5_MultiCCD_PINN Stage 1C.B
"""Stage 1C restricted information-sweep smoke tests."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "Current" / "Evaluation" / "stage1c_firstpass_information_sweep.py"
MODEL_RUN = ROOT / "Results" / "Chapter5_Forward_SlightlyStronger" / "TH_A" / "smoke"


def test_stage1c_information_sweep_smoke() -> None:
    output_root = ROOT / ".pytest_tmp_stage1c_sweep_datasets"
    sweep_outdir = ROOT / ".pytest_tmp_stage1c_sweep"
    shutil.rmtree(output_root, ignore_errors=True)
    shutil.rmtree(sweep_outdir, ignore_errors=True)
    try:
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--presets",
                "FP_LOW_INFO_4CAM_16x16",
                "FP_MID_INFO_8CAM_24x24",
                "--model-path",
                str(MODEL_RUN),
                "--model-load-preference",
                "state_dict",
                "--output-root",
                str(output_root),
                "--sweep-outdir",
                str(sweep_outdir),
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert (sweep_outdir / "sweep_summary.json").exists()
        assert (sweep_outdir / "sweep_summary.csv").exists()
        summary = json.loads((sweep_outdir / "sweep_summary.json").read_text("utf-8"))
        assert summary["sweep_kind"] == "stage1c_b_restricted_firstpass_information_sweep"
        assert len(summary["rows"]) == 2
        assert summary["rows"][0]["source_model_artifact_type"] == "state_dict"
    finally:
        shutil.rmtree(output_root, ignore_errors=True)
        shutil.rmtree(sweep_outdir, ignore_errors=True)
