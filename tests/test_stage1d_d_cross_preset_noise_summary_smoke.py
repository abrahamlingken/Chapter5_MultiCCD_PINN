"""Stage 1D.D cross-preset noise summary smoke test."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOISE_POLICY_SCRIPT = ROOT / "Current" / "Evaluation" / "stage1d_d_noise_policy_sweep.py"
BRIDGE_CRITERIA_SCRIPT = ROOT / "Current" / "Evaluation" / "stage1d_d_bridge_criteria.py"
REVIEW_SCRIPT = ROOT / "Current" / "Evaluation" / "stage1d_d_review_summary.py"
MODEL_RUN = ROOT / "Results" / "Chapter5_Forward_SlightlyStronger" / "TH_A" / "smoke"
BRIDGE_GUARDRAIL_SUMMARY = (
    ROOT
    / "Artifacts"
    / "CCD_Synthetic"
    / "stage1d_c_bridge_guardrail"
    / "bridge_guardrail_summary.json"
)


def test_stage1d_d_cross_preset_noise_summary_and_review_emit_expected_fields() -> None:
    tmp_root = ROOT / ".pytest_tmp_stage1d_d_noise_policy"
    shutil.rmtree(tmp_root, ignore_errors=True)
    try:
        dataset_root = tmp_root / "TH_A_PureAbsorption"
        noise_outdir = tmp_root / "noise_policy_summary"
        bridge_outdir = tmp_root / "bridge_criteria_summary"
        review_outdir = tmp_root / "review_summary"

        noise_result = subprocess.run(
            [
                sys.executable,
                str(NOISE_POLICY_SCRIPT),
                "--model-path",
                str(MODEL_RUN),
                "--presets",
                "GI_LOW_INFO_4CAM_16x16",
                "GI_MID_INFO_8CAM_24x24",
                "--dataset-root",
                str(dataset_root),
                "--outdir",
                str(noise_outdir),
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert noise_result.returncode == 0, noise_result.stderr
        noise_summary_path = noise_outdir / "noise_policy_summary.json"
        assert noise_summary_path.exists()
        noise_payload = json.loads(noise_summary_path.read_text("utf-8"))
        role_pairs = {
            (row["preset_name"], row["source_array_role_for_noise"])
            for row in noise_payload["rows"]
        }
        assert ("GI_LOW_INFO_4CAM_16x16", "raw") in role_pairs
        assert ("GI_LOW_INFO_4CAM_16x16", "contracted") in role_pairs
        assert ("GI_MID_INFO_8CAM_24x24", "raw") in role_pairs
        assert ("GI_MID_INFO_8CAM_24x24", "contracted") in role_pairs
        assert noise_payload["default_noise_source_role_frozen"] is True

        bridge_result = subprocess.run(
            [
                sys.executable,
                str(BRIDGE_CRITERIA_SCRIPT),
                "--bridge-guardrail-summary",
                str(BRIDGE_GUARDRAIL_SUMMARY),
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
                "--noise-policy-summary",
                str(noise_summary_path),
                "--bridge-criteria-summary",
                str(bridge_outdir / "bridge_criteria_summary.json"),
                "--outdir",
                str(review_outdir),
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert review_result.returncode == 0, review_result.stderr
        review_summary_path = review_outdir / "stage1d_d_review_summary.json"
        assert review_summary_path.exists()
        review_payload = json.loads(review_summary_path.read_text("utf-8"))
        assert review_payload["default_recommended_noise_source_role"] == "contracted"
        assert review_payload["stage_boundary"] == "stage1d_d_only"
        assert any(row["category"] == "overall" for row in review_payload["rows"])
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
