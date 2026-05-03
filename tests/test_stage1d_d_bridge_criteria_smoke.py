"""Stage 1D.D bridge criteria smoke test."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "Current" / "Evaluation" / "stage1d_d_bridge_criteria.py"
BRIDGE_GUARDRAIL_SUMMARY = (
    ROOT
    / "Artifacts"
    / "CCD_Synthetic"
    / "stage1d_c_bridge_guardrail"
    / "bridge_guardrail_summary.json"
)


def test_stage1d_d_bridge_criteria_emits_expected_fields() -> None:
    outdir = ROOT / ".pytest_tmp_stage1d_d_bridge_criteria"
    shutil.rmtree(outdir, ignore_errors=True)
    try:
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--bridge-guardrail-summary",
                str(BRIDGE_GUARDRAIL_SUMMARY),
                "--outdir",
                str(outdir),
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        summary_path = outdir / "bridge_criteria_summary.json"
        assert summary_path.exists()
        payload = json.loads(summary_path.read_text("utf-8"))
        assert payload["recommended_status"] in {
            "continue_restricted_bridge_hardening",
            "stop_higher_fidelity_bridge_pilot",
        }
        assert payload["criteria"]["continue_max_scale_ratio_mean_threshold"] == 1000.0
        assert "continue_to_higher_fidelity_bridge_pilot" in payload
    finally:
        shutil.rmtree(outdir, ignore_errors=True)
