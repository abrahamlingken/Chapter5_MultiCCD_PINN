"""Stage 2A.G loss-weight sweep smoke tests."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Current.Evaluation.stage2a_g_loss_weight_sweep import (  # noqa: E402
    default_strategy_specs,
    select_recommended_trained_strategy,
)


def test_stage2a_g_default_strategy_specs_include_weight_sweep() -> None:
    specs = default_strategy_specs()
    names = [spec.strategy_name for spec in specs]
    assert names == [
        "existing_smoke_40x40",
        "default_400x400",
        "balanced_400x400",
        "pde_heavy_400x400",
    ]
    assert specs[1].lambda_rte_lbfgs == 0.25
    assert specs[2].lambda_rte_lbfgs == 1.0
    assert specs[3].lambda_rte_lbfgs == 2.0


def test_stage2a_g_select_recommended_trained_strategy_prefers_lower_error() -> None:
    rows = [
        {
            "strategy_name": "default_400x400",
            "train_new_model": True,
            "raw_vs_ref": {
                "mean_abs_diff": 0.30,
                "relative_l2": 0.50,
                "fraction_above_1": 0.20,
                "negative_prediction_fraction": 0.10,
            },
        },
        {
            "strategy_name": "default_400x400",
            "train_new_model": True,
            "raw_vs_ref": {
                "mean_abs_diff": 0.28,
                "relative_l2": 0.48,
                "fraction_above_1": 0.18,
                "negative_prediction_fraction": 0.08,
            },
        },
        {
            "strategy_name": "balanced_400x400",
            "train_new_model": True,
            "raw_vs_ref": {
                "mean_abs_diff": 0.18,
                "relative_l2": 0.30,
                "fraction_above_1": 0.03,
                "negative_prediction_fraction": 0.00,
            },
        },
        {
            "strategy_name": "balanced_400x400",
            "train_new_model": True,
            "raw_vs_ref": {
                "mean_abs_diff": 0.20,
                "relative_l2": 0.32,
                "fraction_above_1": 0.04,
                "negative_prediction_fraction": 0.00,
            },
        },
        {
            "strategy_name": "existing_smoke_40x40",
            "train_new_model": False,
            "raw_vs_ref": {
                "mean_abs_diff": 0.10,
                "relative_l2": 0.20,
                "fraction_above_1": 0.01,
                "negative_prediction_fraction": 0.00,
            },
        },
    ]
    assert select_recommended_trained_strategy(rows) == "balanced_400x400"
