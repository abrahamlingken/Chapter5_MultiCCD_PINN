"""Stage 1D.C review-summary smoke test."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOISE_SCRIPT = ROOT / "Current" / "Evaluation" / "stage1d_c_noise_source_sensitivity.py"
BRIDGE_SCRIPT = ROOT / "Current" / "Evaluation" / "stage1d_c_bridge_guardrail.py"
REVIEW_SCRIPT = ROOT / "Current" / "Evaluation" / "stage1d_c_review_summary.py"
MODEL_RUN = ROOT / "Results" / "Chapter5_Forward_SlightlyStronger" / "TH_A" / "smoke"
BOUNDED_SUMMARY = (
    ROOT
    / "Artifacts"
    / "CCD_Synthetic"
    / "stage1d_b_evaluation"
    / "bounded_output_summary.json"
)
BRIDGE_DIR = (
    ROOT
    / "Artifacts"
    / "CCD_Synthetic"
    / "TH_A_PureAbsorption"
    / "GI_BRIDGE_PILOT_2CAM_8x8_scientific"
)


def test_stage1d_c_review_summary_emits_expected_fields() -> None:
    tmp_root = ROOT / ".pytest_tmp_stage1d_c_review_summary"
    shutil.rmtree(tmp_root, ignore_errors=True)
    try:
        noise_outdir = tmp_root / "noise_summary"
        bridge_outdir = tmp_root / "bridge_summary"
        review_outdir = tmp_root / "review_summary"
        base_dir = tmp_root / "GI_LOW_INFO_4CAM_16x16"
        raw_dir = tmp_root / "GI_LOW_INFO_4CAM_16x16_noise01_from_raw"
        contracted_dir = tmp_root / "GI_LOW_INFO_4CAM_16x16_noise01_from_contracted"

        noise_result = subprocess.run(
            [
                sys.executable,
                str(NOISE_SCRIPT),
                "--model-path",
                str(MODEL_RUN),
                "--base-dataset-dir",
                str(base_dir),
                "--contracted-noise-dir",
                str(contracted_dir),
                "--raw-noise-dir",
                str(raw_dir),
                "--outdir",
                str(noise_outdir),
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert noise_result.returncode == 0, noise_result.stderr

        bridge_result = subprocess.run(
            [
                sys.executable,
                str(BRIDGE_SCRIPT),
                "--bridge-dir",
                str(BRIDGE_DIR),
                "--outdir",
                str(bridge_outdir),
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert bridge_result.returncode == 0, bridge_result.stderr

        review_result = subprocess.run(
            [
                sys.executable,
                str(REVIEW_SCRIPT),
                "--bounded-output-summary",
                str(BOUNDED_SUMMARY),
                "--noise-source-summary",
                str(noise_outdir / "noise_source_sensitivity_summary.json"),
                "--bridge-guardrail-summary",
                str(bridge_outdir / "bridge_guardrail_summary.json"),
                "--outdir",
                str(review_outdir),
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert review_result.returncode == 0, review_result.stderr
        summary_path = review_outdir / "stage1d_c_review_summary.json"
        assert summary_path.exists()
        payload = json.loads(summary_path.read_text("utf-8"))
        assert payload["preferred_noise_source_role"] in {"raw", "contracted"}
        assert payload["bridge_guardrail_status"] in {
            "risk_probe_only",
            "candidate_for_higher_fidelity_bridge_pilot",
        }
        assert payload["stage_boundary"] == "stage1d_c_only"
        assert any(row["value_role"] == "noise_from_raw" for row in payload["rows"])
        assert any(row["value_role"] == "bridge_active" for row in payload["rows"])
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
