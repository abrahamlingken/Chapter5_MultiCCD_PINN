"""Stage 1E bridge policy gate smoke test."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "Current" / "Evaluation" / "stage1e_bridge_policy_gate.py"
BRIDGE_DIR = (
    ROOT
    / "Artifacts"
    / "CCD_Synthetic"
    / "TH_A_PureAbsorption"
    / "GI_BRIDGE_PILOT_2CAM_8x8_scientific"
)


def test_stage1e_bridge_policy_gate_emits_expected_fields() -> None:
    outdir = ROOT / ".pytest_tmp_stage1e_bridge_policy"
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
        summary_path = outdir / "bridge_policy_summary.json"
        assert summary_path.exists()
        payload = json.loads(summary_path.read_text("utf-8"))
        assert "bridge_active_scale_ratio_mean" in payload
        assert "bridge_active_scale_ratio_max" in payload
        assert "extreme_amplification_present" in payload
        assert "continue_to_higher_fidelity_scientific_pilot" in payload
        assert "blockers" in payload
        assert not Path(payload["bridge_dataset_dir"]).is_absolute()
    finally:
        shutil.rmtree(outdir, ignore_errors=True)
