"""Stage 1D.C bridge-guardrail smoke test."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "Current" / "Evaluation" / "stage1d_c_bridge_guardrail.py"
BRIDGE_DIR = (
    ROOT
    / "Artifacts"
    / "CCD_Synthetic"
    / "TH_A_PureAbsorption"
    / "GI_BRIDGE_PILOT_2CAM_8x8_scientific"
)


def test_stage1d_c_bridge_guardrail_emits_expected_fields() -> None:
    outdir = ROOT / ".pytest_tmp_stage1d_c_bridge_guardrail"
    shutil.rmtree(outdir, ignore_errors=True)
    try:
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--bridge-dir",
                str(BRIDGE_DIR),
                "--outdir",
                str(outdir),
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        summary_path = outdir / "bridge_guardrail_summary.json"
        assert summary_path.exists()
        payload = json.loads(summary_path.read_text("utf-8"))
        assert payload["bridge_guardrail"]["recommended_status"] in {
            "risk_probe_only",
            "candidate_for_higher_fidelity_bridge_pilot",
        }
        assert payload["bridge_guardrail"]["bridge_active_scale_ratio_mean"] is not None
        roles = {row["value_role"] for row in payload["rows"]}
        assert roles == {"bridge_raw", "bridge_normalized_source", "bridge_active"}
    finally:
        shutil.rmtree(outdir, ignore_errors=True)
