"""Stage 1D.B bounded-output evaluation smoke test."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "Current" / "Evaluation" / "stage1d_bounded_output_evaluation.py"


def test_stage1d_bounded_output_evaluation_emits_expected_rows() -> None:
    outdir = ROOT / ".pytest_tmp_stage1d_b_eval"
    shutil.rmtree(outdir, ignore_errors=True)
    try:
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--outdir",
                str(outdir),
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        json_path = outdir / "bounded_output_summary.json"
        csv_path = outdir / "bounded_output_summary.csv"
        assert json_path.exists()
        assert csv_path.exists()
        payload = json.loads(json_path.read_text("utf-8"))
        rows = payload["rows"]
        value_roles = {(row["preset_name"], row["value_role"]) for row in rows}
        assert ("GI_LOW_INFO_4CAM_16x16", "raw") in value_roles
        assert ("GI_LOW_INFO_4CAM_16x16", "contracted") in value_roles
        assert ("GI_BRIDGE_PILOT_2CAM_8x8", "bridge_active") in value_roles
        assert any(row["value_role"] == "noise" for row in rows)
        bridge_row = next(row for row in rows if row["value_role"] == "bridge_active")
        assert "scale_ratio_mean" in bridge_row
        assert "extreme_amplification_present" in bridge_row
    finally:
        shutil.rmtree(outdir, ignore_errors=True)
