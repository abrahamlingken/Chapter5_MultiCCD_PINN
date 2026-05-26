from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Current.Evaluation.stage2a_formal_forward_validation import _same_ray_metrics


def test_same_ray_metrics_reports_expected_fields():
    predicted = np.array([0.1, 0.3, 1.2, -0.2], dtype=np.float64)
    reference = np.array([0.0, 0.2, 1.0, 0.1], dtype=np.float64)
    summary = _same_ray_metrics(predicted, reference)
    assert summary["number_of_rays"] == 4
    assert summary["mean_abs_diff"] > 0.0
    assert summary["relative_l2"] is not None
    assert summary["mean_relative_error"] is not None
    assert summary["max_relative_error"] is not None
    assert summary["relative_rmse"] is not None
    assert summary["relative_error_valid_count"] == 3
    assert summary["negative_count"] == 1
    assert summary["count_above_1"] == 1
