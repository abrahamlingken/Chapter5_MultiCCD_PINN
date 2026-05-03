"""Stage 1E output-stability strategy smoke test."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from Current.Configs.output_stability_presets import OUTPUT_STABILITY_STRATEGY_NAMES

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "Current" / "Evaluation" / "stage1e_output_stability_experiments.py"
MODEL_RUN = ROOT / "Results" / "Chapter5_Forward_SlightlyStronger" / "TH_A" / "smoke"


def test_stage1e_output_stability_strategies_load_and_emit_summary() -> None:
    assert {
        "raw_only_baseline",
        "current_contracted_policy",
        "sigmoid_export_candidate",
    }.issubset(set(OUTPUT_STABILITY_STRATEGY_NAMES))

    tmp_root = ROOT / ".pytest_tmp_stage1e_output_stability"
    shutil.rmtree(tmp_root, ignore_errors=True)
    try:
        dataset_root = tmp_root / "datasets"
        outdir = tmp_root / "summary"
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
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
        summary_path = outdir / "output_stability_summary.json"
        assert summary_path.exists()
        payload = json.loads(summary_path.read_text("utf-8"))
        rows = payload["rows"]
        strategy_names = {row["strategy_name"] for row in rows}
        assert {
            "raw_only_baseline",
            "current_contracted_policy",
            "sigmoid_export_candidate",
        }.issubset(strategy_names)
        for row in rows:
            assert "active_array_role" in row
            assert "mean_abs_diff_vs_raw" in row
            assert not Path(row["dataset_dir"]).is_absolute()
        assert payload["overall_recommended_output_stability_strategy"] in strategy_names
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
