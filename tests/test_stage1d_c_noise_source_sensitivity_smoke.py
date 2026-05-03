"""Stage 1D.C noise-source sensitivity smoke test."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "Current" / "Evaluation" / "stage1d_c_noise_source_sensitivity.py"
MODEL_RUN = ROOT / "Results" / "Chapter5_Forward_SlightlyStronger" / "TH_A" / "smoke"


def test_stage1d_c_noise_source_sensitivity_emits_both_noise_roles() -> None:
    tmp_root = ROOT / ".pytest_tmp_stage1d_c_noise_source"
    shutil.rmtree(tmp_root, ignore_errors=True)
    try:
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--model-path",
                str(MODEL_RUN),
                "--base-dataset-dir",
                str(tmp_root / "GI_LOW_INFO_4CAM_16x16"),
                "--contracted-noise-dir",
                str(tmp_root / "GI_LOW_INFO_4CAM_16x16_noise01_from_contracted"),
                "--raw-noise-dir",
                str(tmp_root / "GI_LOW_INFO_4CAM_16x16_noise01_from_raw"),
                "--outdir",
                str(tmp_root / "summary"),
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        summary_path = tmp_root / "summary" / "noise_source_sensitivity_summary.json"
        assert summary_path.exists()
        payload = json.loads(summary_path.read_text("utf-8"))
        roles = {(row["value_role"], row["source_array_role"]) for row in payload["rows"]}
        assert ("noise_from_raw", "raw") in roles
        assert ("noise_from_contracted", "contracted") in roles
        assert payload["default_recommended_noise_source_role"] in {"raw", "contracted"}
        for row in payload["rows"]:
            assert ":" not in str(row["dataset_dir"])
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
