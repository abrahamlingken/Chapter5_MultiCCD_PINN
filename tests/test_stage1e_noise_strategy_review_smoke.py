"""Stage 1E noise-strategy review smoke test."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOISE_SCRIPT = ROOT / "Current" / "Evaluation" / "stage1e_noise_strategy_review.py"
OUTPUT_SCRIPT = ROOT / "Current" / "Evaluation" / "stage1e_output_stability_experiments.py"
BRIDGE_SCRIPT = ROOT / "Current" / "Evaluation" / "stage1e_bridge_policy_gate.py"
REVIEW_SCRIPT = ROOT / "Current" / "Evaluation" / "stage1e_review_summary.py"
MODEL_RUN = ROOT / "Results" / "Chapter5_Forward_SlightlyStronger" / "TH_A" / "smoke"
BRIDGE_DIR = (
    ROOT
    / "Artifacts"
    / "CCD_Synthetic"
    / "TH_A_PureAbsorption"
    / "GI_BRIDGE_PILOT_2CAM_8x8_scientific"
)


def test_stage1e_noise_strategy_review_and_review_summary_emit_expected_fields() -> None:
    tmp_root = ROOT / ".pytest_tmp_stage1e_noise_strategy"
    shutil.rmtree(tmp_root, ignore_errors=True)
    try:
        dataset_root = tmp_root / "datasets"
        output_outdir = tmp_root / "output_stability"
        outdir = tmp_root / "noise_strategy"
        output_result = subprocess.run(
            [
                sys.executable,
                str(OUTPUT_SCRIPT),
                "--model-path",
                str(MODEL_RUN),
                "--presets",
                "GI_LOW_INFO_4CAM_16x16",
                "--dataset-root",
                str(dataset_root / "output"),
                "--outdir",
                str(output_outdir),
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert output_result.returncode == 0, output_result.stderr
        result = subprocess.run(
            [
                sys.executable,
                str(NOISE_SCRIPT),
                "--model-path",
                str(MODEL_RUN),
                "--presets",
                "GI_LOW_INFO_4CAM_16x16",
                "--dataset-root",
                str(dataset_root),
                "--outdir",
                str(outdir),
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        summary_path = outdir / "noise_strategy_summary.json"
        assert summary_path.exists()
        payload = json.loads(summary_path.read_text("utf-8"))
        assert payload["recommended_default_noise_source_role"] in {"contracted", "mixed", "raw"}
        for row in payload["rows"]:
            assert "source_array_role_for_noise" in row
            assert "mean_abs_diff_vs_source" in row
            assert not Path(row["dataset_dir"]).is_absolute()

        bridge_outdir = tmp_root / "bridge"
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

        review_outdir = tmp_root / "review"
        review_result = subprocess.run(
            [
                sys.executable,
                str(REVIEW_SCRIPT),
                "--output-stability-summary",
                str(output_outdir / "output_stability_summary.json"),
                "--noise-strategy-summary",
                str(summary_path),
                "--bridge-policy-summary",
                str(bridge_outdir / "bridge_policy_summary.json"),
                "--outdir",
                str(review_outdir),
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert review_result.returncode == 0, review_result.stderr
        review_path = review_outdir / "stage1e_review_summary.json"
        assert review_path.exists()
        review_payload = json.loads(review_path.read_text("utf-8"))
        assert "recommended_output_stability_strategy" in review_payload
        assert "recommended_default_noise_source_role" in review_payload
        assert "bridge_status" in review_payload
        assert "continue_to_next_stage" in review_payload
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
