# New file for: Chapter5_MultiCCD_PINN Stage 1B
"""Stage 1B training CLI smoke tests."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "Current" / "Training" / "train_3d_thermal_forward.py"


def test_training_cli_help() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "--quality" in result.stdout
    assert "--dry-run" in result.stdout
    assert "--execute-training" in result.stdout
    assert "--lambda-bc" in result.stdout
    assert "--lambda-rte-adam" in result.stdout
    assert "--lambda-rte-lbfgs" in result.stdout
    assert "--adam-early-stop-patience" in result.stdout
    assert "--collocation-resample-interval" in result.stdout
    assert "--disable-adaptive-sampling" in result.stdout
    assert "--adaptive-candidate-count" in result.stdout
    assert "--quadrature-weight-mode" in result.stdout
    assert "--boundedness-penalty-mode" in result.stdout
    assert "--enable-second-stage" in result.stdout
    assert "--second-stage-output-transform" in result.stdout
    assert "--second-stage-lbfgs-max-iter" in result.stdout


def test_training_cli_dry_run_writes_stage1b_artifacts() -> None:
    results_root = ROOT / ".stage1b_pytest_run"
    shutil.rmtree(results_root, ignore_errors=True)
    try:
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--case",
                "TH_A_PureAbsorption",
                "--quality",
                "smoke",
                "--results-root",
                str(results_root),
                "--lambda-bc",
                "0.8",
                "--lambda-rte-adam",
                "0.2",
                "--lambda-rte-lbfgs",
                "0.9",
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr

        run_dir = results_root / "TH_A" / "smoke"
        assert (run_dir / "model_init.pt").exists()
        assert (run_dir / "model_state_dict.pt").exists()
        assert (run_dir / "physics_config.json").exists()
        assert (run_dir / "quality_summary.json").exists()
        assert not (run_dir / "model_final.pt").exists()

        training_info = json.loads((run_dir / "training_info.json").read_text("utf-8"))
        assert training_info["quality"] == "smoke"
        assert training_info["run_mode"] == "dry_run"
        assert training_info["execute_training"] is False
        assert training_info["training_performed"] is False
        assert training_info["artifact_summary"]["model_latest"] == "model_init.pt"
        assert "training_scale_mode" not in training_info["residual_weighting"]
        assert training_info["residual_weighting"]["lambda_bc"] == 0.8
        assert training_info["residual_weighting"]["lambda_rte_adam"] == 0.2
        assert training_info["residual_weighting"]["lambda_rte_lbfgs"] == 0.9
        assert training_info["loss_scaling_controls"]["residual_scale_mode"] == "implicit_normalized"
    finally:
        shutil.rmtree(results_root, ignore_errors=True)


def test_training_cli_execute_writes_dynamic_collocation_resampling_history() -> None:
    results_root = ROOT / ".stage1b_resample_pytest_run"
    shutil.rmtree(results_root, ignore_errors=True)
    try:
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--case",
                "TH_A_PureAbsorption",
                "--quality",
                "smoke",
                "--execute-training",
                "--results-root",
                str(results_root),
                "--n-coll",
                "32",
                "--n-boundary",
                "24",
                "--adam-iters",
                "3",
                "--lbfgs-max-iter",
                "0",
                "--residual-chunk-size",
                "16",
                "--collocation-resample-interval",
                "1",
                "--validation-random-rays",
                "0",
                "--boundary-monitor-samples",
                "24",
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr

        run_dir = results_root / "TH_A" / "smoke"
        training_info = json.loads((run_dir / "training_info.json").read_text("utf-8"))
        resampling = training_info["collocation_resampling"]
        assert resampling["enabled"] is True
        assert resampling["interval"] == 1
        assert resampling["resample_count"] == 2
        assert resampling["resamples"][0]["sobol_skip"] == 32
        assert resampling["resamples"][1]["sobol_skip"] == 64
        assert (run_dir / "collocation_resampling_history.json").exists()
        assert training_info["adaptive_sampling"]["enabled"] is False
    finally:
        shutil.rmtree(results_root, ignore_errors=True)
